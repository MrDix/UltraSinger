"""QThread-based runner for UltraSinger CLI subprocess."""

import logging
import os
import subprocess
import sys
import threading
from pathlib import Path

from PySide6.QtCore import QObject, QThread, Signal

from .config import (
    _DEFAULTS, LIMIT_SETTINGS, clean_title_note, limit_setting, octave_consistency_choice, remote_stt_provider_choice,
)
from .cookie_file import copy_cookie_file, remove_cookie_file
from .own_lyrics import own_lyrics_path, write_own_lyrics
from .uv_locator import find_uv
from .venv_python import venv_python, with_venv

logger = logging.getLogger(__name__)

PITCH_CONTEXT_DEFAULT = _DEFAULTS["pitch_context"]
# (as modules.note_models.choice.NOTE_MODEL_CHOICES)
NOTE_MODEL_DEFAULT = _DEFAULTS["note_model"]
NOTE_MODEL_CHOICES = ("auto", "own", "repository", "sheetsage2", "none")

_IS_WINDOWS = sys.platform == "win32"


def _find_project_root() -> Path:
    """Find the UltraSinger project root (contains pyproject.toml)."""
    # Start from this file's location and walk up
    current = Path(__file__).resolve().parent
    for _ in range(5):
        if (current / "pyproject.toml").exists():
            return current
        current = current.parent
    return Path.cwd()


SECRET_OPTIONS = ("--llm_api_key", "--remote_stt_api_key", "--remote_stt_gemini_api_key",
                  "--segmentation_model_token",
                  "--yt_po_token")

# The CLI reads a model repository token from this environment variable
# (modules.repository.TOKEN_ENV). The GUI passes the token this
# way so that it never appears in the child's command line, which other local
# processes can read.
MODEL_TOKEN_ENV = "ULTRASINGER_MODEL_TOKEN"
# Likewise the API keys and the PO token: the CLI falls back to these
# environment variables when --llm_api_key / --remote_stt_api_key /
# --yt_po_token are not given (UltraSinger.py).
LLM_KEY_ENV = "LLM_API_KEY"
REMOTE_STT_KEY_ENV = "ULTRASINGER_REMOTE_STT_API_KEY"
REMOTE_STT_GEMINI_KEY_ENV = "ULTRASINGER_REMOTE_STT_GEMINI_API_KEY"
PO_TOKEN_ENV = "ULTRASINGER_YT_PO_TOKEN"


def redact_secrets(cmd: list[str]) -> list[str]:
    """Copy of ``cmd`` with the values of secret options replaced by ``***`` (for logs)."""
    shown = list(cmd)
    for i, token in enumerate(shown[:-1]):
        if token in SECRET_OPTIONS:
            shown[i + 1] = "***"
    return shown


def _build_command(project_root: Path) -> list[str]:
    """Determine the best way to invoke UltraSinger.

    The Python of the project's ``.venv`` first (see ``venv_python``), then
    ``uv run`` (which creates the environment if there is none yet), then the
    Python running the GUI.
    """
    entry = project_root / "src" / "UltraSinger.py"
    python = venv_python(project_root)
    if python is not None:
        return [str(python), str(entry)]
    uv = find_uv()
    if uv:
        return [uv, "run", "python", str(entry)]
    return [sys.executable, str(entry)]


def child_env(project_root: Path) -> dict[str, str]:
    """Environment for a tool run by the GUI: the GUI's own, unbuffered, and with the
    project's ``.venv`` activated when the tool runs with its Python."""
    env = os.environ.copy()
    env["PYTHONUNBUFFERED"] = "1"
    python = venv_python(project_root)
    if python is not None:
        with_venv(env, python)
    return env


def _with_private_cookie_copy(args: list[str]) -> tuple[list[str], Path | None]:
    """``args`` with the ``--cookiefile`` replaced by a private copy for one run.

    yt-dlp writes its cookies back into its cookie file when it ends (see
    ``cookie_file``). Returns the new arguments and the copy to remove after
    the run; without a copy (e.g. the file was deleted after a bot check) the
    conversion runs without cookies.
    """
    if "--cookiefile" not in args[:-1]:
        return args, None
    i = args.index("--cookiefile")
    try:
        copy = copy_cookie_file(args[i + 1])
    except OSError as exc:
        logger.warning("Cookie file not used: %s", exc)
        return args[:i] + args[i + 2:], None
    return args[:i + 1] + [str(copy)] + args[i + 2:], copy


class ConversionWorker(QObject):
    """Worker that runs UltraSinger in a subprocess and emits log lines."""

    line_output = Signal(str)
    finished = Signal(int)  # exit code
    stage_changed = Signal(str)  # high-level stage description

    def __init__(self, args: list[str], parent=None, proxy_config: dict | None = None,
                 extra_env: dict[str, str] | None = None):
        super().__init__(parent)
        self._args = args
        self._proxy_config = proxy_config
        self._extra_env = extra_env
        self._process: subprocess.Popen | None = None
        self._cancelled = False
        self._terminated_by_cancel = False

    def run(self):
        """Execute UltraSinger and stream output."""
        args, cookie_copy = _with_private_cookie_copy(self._args)
        try:
            self._run(args)
        finally:
            if cookie_copy is not None:
                remove_cookie_file(cookie_copy)

    def _run(self, args: list[str]):
        if self._cancelled:
            self.finished.emit(-2)
            return

        project_root = _find_project_root()
        cmd = _build_command(project_root) + args

        self.line_output.emit(f"[GUI] Running: {' '.join(redact_secrets(cmd))}")
        self.line_output.emit("")

        try:
            # On Windows, create a new process group so we can kill the
            # entire tree (Python + yt-dlp + ffmpeg children) on cancel.
            # On Unix, use a new session via os.setsid.
            kwargs: dict = {}
            if _IS_WINDOWS:
                kwargs["creationflags"] = subprocess.CREATE_NEW_PROCESS_GROUP
            else:
                kwargs["start_new_session"] = True

            # Force unbuffered stdout so every print() in the child
            # process is immediately visible in the GUI — without this,
            # Python block-buffers piped stdout and the user sees nothing
            # until the buffer fills (e.g. silence after demucs 100%).
            env = child_env(project_root)
            # Apply the GUI's current proxy settings to the child's env.
            # This is deliberately re-applied here (not just relying on the
            # app's own os.environ, set once at startup) so that proxy
            # changes saved in the Settings tab take effect on the very
            # next conversion without restarting the GUI. Also covers the
            # case where no proxy_config was passed (e.g. tests): the
            # local PO-token provider must still be reachable directly
            # (loopback bypass) regardless.
            try:
                from modules.proxy_setup import apply_proxy_config, ensure_localhost_no_proxy
                if self._proxy_config is not None:
                    apply_proxy_config(self._proxy_config, env)
                else:
                    ensure_localhost_no_proxy(env)
            except ImportError:
                pass
            if self._extra_env:
                env.update(self._extra_env)

            self._process = subprocess.Popen(
                cmd,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                bufsize=1,
                cwd=str(project_root),
                encoding="utf-8",
                errors="replace",
                env=env,
                **kwargs,
            )

            # Re-check cancellation after process started
            if self._cancelled:
                self._process.terminate()
                self._terminated_by_cancel = True
                self.line_output.emit("[GUI] Conversion cancelled by user.")
                self.finished.emit(-2)
                return

            for line in self._process.stdout:
                line = line.rstrip("\n\r")
                self.line_output.emit(line)
                self._detect_stage(line)

            self._process.wait()
            exit_code = self._process.returncode

        except FileNotFoundError as e:
            self.line_output.emit(f"[Error] Command not found: {e}")
            exit_code = -1
        except Exception as e:
            self.line_output.emit(f"[Error] {e}")
            exit_code = -1

        if self._terminated_by_cancel:
            self.line_output.emit("[GUI] Conversion cancelled by user.")
            exit_code = -2

        self.finished.emit(exit_code)

    def cancel(self):
        """Terminate the subprocess and all its children (non-blocking)."""
        self._cancelled = True
        self._terminated_by_cancel = True
        if self._process and self._process.poll() is None:
            self._kill_tree(self._process)
            threading.Thread(
                target=self._wait_and_kill, daemon=True
            ).start()

    @staticmethod
    def _kill_tree(proc: subprocess.Popen):
        """Kill the process and its entire child tree.

        On Windows, ``taskkill /F /T`` kills the tree.
        On Unix, ``os.killpg`` sends SIGTERM to the process group.
        """
        pid = proc.pid
        try:
            if _IS_WINDOWS:
                subprocess.run(
                    ["taskkill", "/F", "/T", "/PID", str(pid)],
                    capture_output=True, timeout=10,
                )
            else:
                os.killpg(os.getpgid(pid), 15)  # SIGTERM
        except (OSError, subprocess.SubprocessError):
            # Fallback: just terminate the main process
            try:
                proc.terminate()
            except OSError:
                pass

    def force_kill(self):
        """Kill the whole process tree outright, after a cancel() that did not end it.

        E.g. a child that ignores SIGTERM keeps the output pipe open, so run()
        would read on forever.
        """
        proc = self._process
        if proc is None:
            return
        try:
            if _IS_WINDOWS:
                subprocess.run(
                    ["taskkill", "/F", "/T", "/PID", str(proc.pid)],
                    capture_output=True, timeout=10,
                )
            else:
                # The group outlives its leader: start_new_session made the pid its id
                os.killpg(proc.pid, 9)  # SIGKILL
        except (OSError, subprocess.SubprocessError):
            pass
        try:
            proc.kill()
        except OSError:
            pass

    def _wait_and_kill(self):
        """Wait for process to terminate; force-kill if it doesn't."""
        proc = self._process
        if not proc:
            return
        try:
            proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            if proc.poll() is None:
                try:
                    proc.kill()
                except OSError:
                    pass

    _STAGE_KEYWORDS = [
        ("Separating vocals", "Separating Vocals..."),
        ("Transcribing", "Transcribing Audio..."),
        ("Pitch detection", "Detecting Pitch..."),
        ("BPM", "Detecting BPM..."),
        ("Creating UltraStar", "Creating UltraStar File..."),
        ("Onset correction", "Onset Correction..."),
        ("LLM", "LLM Lyric Correction..."),
        ("Score:", "Scoring..."),
        ("Done", "Completed!"),
    ]

    def _detect_stage(self, line: str):
        for keyword, stage_name in self._STAGE_KEYWORDS:
            if keyword.lower() in line.lower():
                self.stage_changed.emit(stage_name)
                return


class UltraSingerRunner(QObject):
    """Manages UltraSinger conversion runs in background threads."""

    line_output = Signal(str)
    finished = Signal(int)
    stage_changed = Signal(str)

    def __init__(self, parent=None):
        super().__init__(parent)
        self._thread: QThread | None = None
        self._worker: ConversionWorker | None = None

    @property
    def is_running(self) -> bool:
        return self._thread is not None and self._thread.isRunning()

    def start(self, args: list[str], proxy_config: dict | None = None,
              extra_env: dict[str, str] | None = None):
        """Start a conversion with the given CLI arguments.

        ``proxy_config`` — optional dict with the ``proxy_mode`` /
        ``proxy_url`` / ``proxy_no_proxy`` keys from the current GUI config,
        applied to the subprocess environment right before launch.
        ``extra_env`` — optional variables added to the subprocess
        environment (see ``build_env``).
        """
        if self.is_running:
            logger.warning("A conversion is already running")
            return

        self._thread = QThread()
        self._worker = ConversionWorker(args, proxy_config=proxy_config, extra_env=extra_env)
        self._worker.moveToThread(self._thread)

        self._thread.started.connect(self._worker.run)
        self._worker.line_output.connect(self.line_output.emit)
        self._worker.stage_changed.connect(self.stage_changed.emit)
        self._worker.finished.connect(self._on_finished)

        self._thread.start()

    def cancel(self):
        """Cancel the current conversion."""
        if self._worker:
            self._worker.cancel()

    # How long a cancelled conversion may take to end before its processes are killed outright
    _SHUTDOWN_GRACE_MS = 10_000

    def shutdown(self):
        """Cancel a running conversion and wait for its thread (the window is closing).

        A QThread destroyed while it runs aborts the application.
        """
        thread = self._thread
        if thread is None:
            return
        worker = self._worker
        if worker:
            worker.cancel()
        thread.quit()
        if not thread.wait(self._SHUTDOWN_GRACE_MS) and worker:
            logger.warning("The conversion did not end after the cancel; killing its processes")
            worker.force_kill()
        # No timeout: the processes whose output run() reads are gone now
        thread.wait()
        self._thread = None
        self._worker = None

    def _on_finished(self, exit_code: int):
        # Clean up the thread BEFORE emitting finished, so that
        # is_running returns False when the QueueManager calls start()
        # for the next item in the slot connected to finished.
        if self._thread:
            self._thread.quit()
            self._thread.wait(3000)
            self._thread = None
        self._worker = None
        self.finished.emit(exit_code)

    @staticmethod
    def _pitch_context_strength(config: dict) -> str:
        return config.get("pitch_context") or PITCH_CONTEXT_DEFAULT

    @classmethod
    def _repository_used(cls, config: dict) -> bool:
        """Whether the conversion takes something from the model repository:
        the segmentation model (no local file is set, or the repository's is
        chosen, and the notes do not follow the words), the pitch context
        model or the chart confidence model (the step is on and no local
        file is set), the alignment models for singing (switched on; a local
        folder need not have every language) or the plugins."""
        if not config.get("segmentation_model_repo"):
            return False
        local_pitch_model = config.get("pitch_context_model")
        pitch_model = (cls._pitch_context_strength(config) in ("balanced", "strong")
                       and not (isinstance(local_pitch_model, str) and local_pitch_model.strip()))
        confidence_model = (not config.get("disable_chart_confidence")
                            and not cls._chart_confidence_model(config))
        note_model = cls._note_model(config)
        segmentation = (note_model != "none"
                        and (note_model == "repository" or not config.get("segmentation_model")))
        return bool(segmentation or pitch_model or confidence_model
                    or config.get("repository_plugins")
                    or not (config.get("disable_singing_aligner") or config.get("whisper_align_model")))

    @staticmethod
    def _note_model(config: dict) -> str:
        """The chosen source of the notes ("auto" for a value that is none)."""
        choice = config.get("note_model")
        return choice if choice in NOTE_MODEL_CHOICES else NOTE_MODEL_DEFAULT

    @staticmethod
    def _chart_confidence_model(config: dict) -> str:
        """The local chart confidence model file of the configuration ("" for none)."""
        model_file = config.get("chart_confidence_model")
        return model_file.strip() if isinstance(model_file, str) else ""

    def build_env(self, config: dict) -> dict[str, str]:
        """Environment variables for the CLI subprocess, built from the configuration.

        Holds secrets the CLI can read from its environment, so that they are
        not passed as command-line arguments.
        """
        env = {}
        if self._repository_used(config) and config.get("segmentation_model_token"):
            env[MODEL_TOKEN_ENV] = config["segmentation_model_token"]
        if config.get("llm_correct"):
            _url, api_key, _model = self._llm_settings(config)
            if api_key:
                env[LLM_KEY_ENV] = api_key
        # Only the key of the chosen provider: it goes to that provider's host
        if config.get("remote_stt"):
            if remote_stt_provider_choice(config.get("remote_stt_provider")) == "gemini":
                if config.get("remote_stt_gemini_api_key"):
                    env[REMOTE_STT_GEMINI_KEY_ENV] = config["remote_stt_gemini_api_key"]
            elif config.get("remote_stt_api_key"):
                env[REMOTE_STT_KEY_ENV] = config["remote_stt_api_key"]
        # Browser-captured GVS PO token (full yt-dlp format list)
        if config.get("yt_po_token"):
            env[PO_TOKEN_ENV] = config["yt_po_token"]
        return env

    @staticmethod
    def _llm_settings(config: dict) -> tuple[str, str, str]:
        """Base URL, API key and model of the selected LLM provider.

        The provider is looked up by its ID; without one the flat config keys
        apply (legacy / no provider selected).
        """
        provider_id = config.get("llm_provider_id", "")
        providers = config.get("llm_providers", [])
        provider = None
        if provider_id and providers:
            provider = next(
                (p for p in providers
                 if (p.get("id") if isinstance(p, dict) else getattr(p, "id", "")) == provider_id),
                None,
            )
        if provider:
            p = provider if isinstance(provider, dict) else provider.__dict__
            return (p.get("api_base_url", ""), config.get(f"llm_api_key_{provider_id}", ""),
                    p.get("default_model", ""))
        return (config.get("llm_api_base_url", ""), config.get("llm_api_key", ""),
                config.get("llm_model", ""))

    def build_args(self, config: dict, input_source: str) -> list[str]:
        """Build CLI argument list from configuration dictionary."""
        args = ["-i", input_source]

        if config.get("output_folder"):
            args.extend(["-o", config["output_folder"]])

        # Cookie file: only while signing in to the video platform is allowed.
        # Downloads with an account's cookies can get that account restricted
        # or locked, and they work without cookies.
        if (config.get("allow_platform_signin") is True and config.get("cookie_file")
                and Path(config["cookie_file"]).exists()):
            args.extend(["--cookiefile", config["cookie_file"]])

        # Download limits of a video link (0 = no limit). Always passed, so
        # the GUI selection wins regardless of the CLI default; a stored value
        # that is no limit gets the default, as the settings show it
        for key in LIMIT_SETTINGS:
            args.extend([f"--{key}", str(limit_setting(config, key))])

        # Transcriber; it wins over the transcriber that --whisper alone selects
        args.extend(["--transcriber", config.get("transcriber") or "auto"])
        # Whisper settings
        if config.get("whisper_model"):
            args.extend(["--whisper", config["whisper_model"]])
        if config.get("whisper_batch_size"):
            args.extend(["--whisper_batch_size", str(config["whisper_batch_size"])])
        if config.get("whisper_compute_type"):
            args.extend(["--whisper_compute_type", config["whisper_compute_type"]])
        if config.get("whisper_align_model"):
            args.extend(["--whisper_align_model", config["whisper_align_model"]])
        # Alignment models for singing (on by default; nothing happens without one)
        aligner_model = config.get("singing_aligner_model")
        if config.get("disable_singing_aligner"):
            args.append("--disable_singing_aligner")
        elif isinstance(aligner_model, str) and aligner_model.strip():
            args.extend(["--singing_aligner_model", aligner_model.strip()])

        # VAD / ASR thresholds
        vad_onset = config.get("vad_onset", 0.35)
        if vad_onset != 0.35:
            args.extend(["--vad_onset", str(vad_onset)])
        vad_offset = config.get("vad_offset", 0.20)
        if vad_offset != 0.20:
            args.extend(["--vad_offset", str(vad_offset)])
        no_speech = config.get("no_speech_threshold", 0.4)
        if no_speech != 0.4:
            args.extend(["--no_speech_threshold", str(no_speech)])

        # Language
        if config.get("language_mode") == "manual" and config.get("language"):
            args.extend(["--language", config["language"]])

        # Format version
        if config.get("format_version"):
            args.extend(["--format_version", config["format_version"]])
        if config.get("linebreak_timing"):
            args.extend(["--linebreak_timing", config["linebreak_timing"]])
        if config.get("disable_line_splitting"):
            args.append("--disable_line_splitting")

        # Vocal separation backend — only forward backend-relevant model arg
        separator = config.get("separator_backend", "audio_separator")
        if separator:
            args.extend(["--separator", separator])
        if separator == "audio_separator" and config.get("audio_separator_model"):
            args.extend(["--audio_separator_model", config["audio_separator_model"]])
        elif separator == "demucs" and config.get("demucs_model"):
            args.extend(["--demucs", config["demucs_model"]])

        # BPM override (the CLI reads a decimal point; older versions could save a comma)
        bpm = str(config.get("bpm_override", "")).strip().replace(",", ".")
        if bpm:
            args.extend(["--bpm", bpm])

        # Octave shift
        octave = config.get("octave_shift", "")
        if octave:
            args.extend(["--octave", str(octave)])

        # Denoise
        if config.get("denoise_nr") is not None:
            args.extend(["--denoise_nr", str(config["denoise_nr"])])
        if config.get("denoise_nf") is not None:
            args.extend(["--denoise_nf", str(config["denoise_nf"])])

        # Boolean flags (disabled by default in CLI)
        if config.get("disable_separation"):
            args.append("--disable_separation")
        if config.get("disable_quantization"):
            args.append("--disable_quantization")
        if config.get("disable_vocal_center"):
            args.append("--disable_vocal_center")
        if config.get("octave_snap"):
            args.append("--octave_snap")
        octave_consistency = octave_consistency_choice(config.get("octave_consistency"))
        if octave_consistency == "all":
            args.append("--octave_consistency")
        elif octave_consistency == "off":
            args.append("--disable_octave_consistency")
        if config.get("disable_lyrics_lookup"):
            args.append("--disable_lyrics_lookup")
        # The user's own lyrics of the song (per-song setting), as a file
        lyrics_text = config.get("lyrics_text")
        if isinstance(lyrics_text, str) and lyrics_text.strip():
            try:
                lyrics_path = write_own_lyrics(lyrics_text)
            except OSError as exc:
                # The conversion is told the file all the same: without it, it ends at once
                # with an error instead of making the chart from other lyrics than the user's
                logger.warning("Own lyrics not written: %s", exc)
                lyrics_path = own_lyrics_path(lyrics_text)
            args.extend(["--lyrics_file", str(lyrics_path)])
        # The note after the song's title (per-song setting): folder name and #TITLE only
        title_note = clean_title_note(config.get("title_note"))
        if title_note:
            args.extend(["--title_note", title_note])
        if config.get("disable_reference_lyrics"):
            args.append("--disable_reference_lyrics")
        if config.get("disable_synced_lyrics_check"):
            args.append("--disable_synced_lyrics_check")
        # Freestyle detection (enabled by default; the toggle sends the disable)
        if not config.get("freestyle_detection", True):
            args.append("--disable_freestyle_detection")
        elif config.get("unpitched_as_rap"):
            args.append("--unpitched_as_rap")
        if config.get("disable_onset_correction"):
            args.append("--disable_onset_correction")
        if config.get("disable_phoneme_word_starts"):
            args.append("--disable_phoneme_word_starts")
        if config.get("disable_heard_word_starts"):
            args.append("--disable_heard_word_starts")
        if config.get("disable_notes_without_lyrics"):
            args.append("--disable_notes_without_lyrics")
        if config.get("disable_held_note_joining"):
            args.append("--disable_held_note_joining")
        if config.get("disable_denoise_track_noise"):
            args.append("--disable_denoise_track_noise")
        if not config.get("hyphenation", True):
            args.append("--disable_hyphenation")
        if not config.get("create_karaoke", True):
            args.append("--disable_karaoke")
        if not config.get("create_midi", True):
            args.append("--disable_midi")
        if not config.get("write_metadata_tags", True):
            args.append("--no_metadata_tags")

        # Boolean flags (enabled by CLI flag)
        if config.get("keep_cache"):
            args.append("--keep_cache")
        if config.get("cache_folder", "").strip():
            args.extend(["--cache_folder", config["cache_folder"].strip()])
        if config.get("create_plot"):
            args.append("--plot")
        if config.get("create_audio_chunks"):
            args.append("--create_audio_chunks")
        if config.get("keep_numbers"):
            args.append("--keep_numbers")
        if config.get("keep_audio_in_video"):
            args.append("--keep_audio_in_video")
        if config.get("write_settings_info"):
            args.append("--write_settings_info")
        if config.get("force_cpu"):
            args.append("--force_cpu")
        if config.get("force_whisper_cpu"):
            args.append("--force_whisper_cpu")

        # Pitcher backend
        # Always pass the pitcher explicitly so the GUI selection wins
        # regardless of the CLI default
        pitcher = config.get("pitcher", "swiftf0")
        if pitcher:
            args.extend(["--pitcher", pitcher])

        # Experimental features
        if config.get("syllable_split"):
            args.append("--syllable_split")
        if config.get("vocal_gap_fill"):
            args.append("--vocal_gap_fill")
        if config.get("pitch_change_split", True):
            args.append("--pitch_change_split")
        else:
            args.append("--no_pitch_change_split")
        if config.get("pitch_notes"):
            args.append("--pitch_notes")
        if self._note_model(config) != NOTE_MODEL_DEFAULT:
            args.extend(["--note_model", self._note_model(config)])
        if config.get("disable_second_pitch"):
            args.append("--disable_second_pitch")
        if config.get("segmentation_model"):
            args.extend(["--segmentation_model", config["segmentation_model"]])
        if self._repository_used(config):
            # The repository token goes through the environment (build_env). With a local
            # segmentation model the repository still serves the pitch context model and
            # the plugins (the local model file wins in the conversion).
            args.extend(["--segmentation_model_repo", config["segmentation_model_repo"]])
            if config.get("repository_plugins"):
                args.append("--repository_plugins")
        if not config.get("lead_vocal_pitch", True):
            args.append("--disable_lead_vocal_pitch")
        # Note pitches from their musical context (balanced by default). The default
        # is not passed on: without a model file the conversion takes the model of the
        # repository, or goes on without the step and without a message. For another
        # strength it says when the model is missing. (A saved configuration holds
        # "balanced" for everyone, so it cannot tell who chose it; the settings info file
        # names the reason when the step did not run.)
        pitch_context = self._pitch_context_strength(config)
        if pitch_context in ("balanced", "strong"):
            if pitch_context != PITCH_CONTEXT_DEFAULT:
                args.extend(["--pitch_context", pitch_context])
            model_file = config.get("pitch_context_model")
            if isinstance(model_file, str) and model_file.strip():
                args.extend(["--pitch_context_model", model_file.strip()])
        else:
            if pitch_context != "off":
                # e.g. from a hand-edited queue file: the CLI would stop instead of converting
                logger.warning("Pitch context %r is not off, balanced or strong; using off", pitch_context)
            args.extend(["--pitch_context", "off"])
        # Chart confidence (on by default): without a model file the conversion takes
        # the model of the repository, or says in one line that there is none
        if config.get("disable_chart_confidence"):
            args.append("--disable_chart_confidence")
        elif self._chart_confidence_model(config):
            args.extend(["--chart_confidence_model", self._chart_confidence_model(config)])
        if config.get("golden_notes"):
            args.append("--golden_notes")
        if config.get("vocal_runs_as_notes"):
            args.append("--vocal_runs_as_notes")
            threshold = config.get("vocal_runs_threshold", 1.0)
            if not isinstance(threshold, (int, float)) or not 0.3 <= threshold <= 4.0:
                # e.g. from a queue file: the CLI would stop instead of converting
                logger.warning("Vocal runs threshold %r is not 0.3 to 4.0 semitones; using 1.0", threshold)
            elif threshold != 1.0:
                args.extend(["--vocal_runs_threshold", str(threshold)])

        # LLM correction
        if config.get("llm_correct"):
            args.append("--llm_correct")

            # The API key goes through the environment (build_env)
            url, _api_key, model = self._llm_settings(config)
            if url:
                args.extend(["--llm_api_base_url", url])
            if model:
                args.extend(["--llm_model", model])

            # Retry settings
            if not config.get("llm_retry_on_rate_limit", True):
                args.append("--llm_no_retry")
            else:
                retry_wait = config.get("llm_retry_wait", 60)
                if retry_wait != 60:
                    args.extend(["--llm_retry_wait", str(retry_wait)])
                retry_max = config.get("llm_retry_max", 3)
                if retry_max != 3:
                    args.extend(["--llm_retry_max", str(retry_max)])

        # Remote speech-to-text (Whisper alternative)
        if config.get("remote_stt"):
            args.append("--remote_stt")
            # Always named (the settings and the command line may differ in their default),
            # as the settings show it and build_env sends its key
            if remote_stt_provider_choice(config.get("remote_stt_provider")) == "gemini":
                args.extend(["--remote_stt_provider", "gemini"])
                if config.get("remote_stt_gemini_model"):
                    args.extend(["--remote_stt_gemini_model", config["remote_stt_gemini_model"]])
            else:
                args.extend(["--remote_stt_provider", "openai-compatible"])
            if config.get("remote_stt_api_base_url"):
                args.extend(["--remote_stt_api_base_url", config["remote_stt_api_base_url"]])
            # The API key goes through the environment (build_env)
            if config.get("remote_stt_model"):
                args.extend(["--remote_stt_model", config["remote_stt_model"]])
            timeout = config.get("remote_stt_timeout", 120)
            if timeout != 120:
                args.extend(["--remote_stt_timeout", str(timeout)])

            # Retry settings
            if not config.get("remote_stt_retry_on_rate_limit", True):
                args.append("--remote_stt_no_retry")
            else:
                remote_retry_wait = config.get("remote_stt_retry_wait", 60)
                if remote_retry_wait != 60:
                    args.extend(["--remote_stt_retry_wait", str(remote_retry_wait)])
                remote_retry_max = config.get("remote_stt_retry_max", 3)
                if remote_retry_max != 3:
                    args.extend(["--remote_stt_retry_max", str(remote_retry_max)])

        # Refinement (on by default in the CLI, so "off" must be passed)
        if not config.get("refine_from_vocal", True):
            args.append("--disable_refine")
        else:
            args.append("--refine_from_vocal")
            if not config.get("refine_pitch", True):
                args.append("--disable_refine_pitch")
            if not config.get("refine_timing", True):
                args.append("--disable_refine_timing")
            if not config.get("refine_gap", True):
                args.append("--disable_refine_gap")
            hit_ratio = config.get("refine_hit_ratio", 0.4)
            if hit_ratio != 0.4:
                args.extend(["--refine_hit_ratio", str(hit_ratio)])
            timing_thr = config.get("refine_timing_threshold", 30.0)
            if timing_thr != 30.0:
                args.extend(["--refine_timing_threshold", str(timing_thr)])

        # Chart style drives the ptAKF refit (singable = off, score = on).
        chart_style = config.get("chart_style", "singable")
        args.extend(["--chart_style", chart_style])
        if chart_style == "score":
            # Advanced refit sub-settings only apply in the score style.
            refit_min_ms = config.get("ptakf_refit_min_note_ms", 100.0)
            if refit_min_ms != 100.0:
                args.extend(["--ptakf_refit_min_note_ms", str(refit_min_ms)])
            if config.get("ptakf_refit_fill", True):
                fill_min_ms = config.get("ptakf_refit_fill_min_ms", 300.0)
                if fill_min_ms != 300.0:
                    args.extend(["--ptakf_refit_fill_min_ms", str(fill_min_ms)])
            else:
                args.append("--disable_ptakf_refit_fill")

        # Scoring (enabled by default; the toggle sends the disable)
        if not config.get("calculate_score", True):
            args.append("--disable_score")

        # Video platform metadata URL (when input is pre-downloaded audio)
        if config.get("video_url"):
            args.extend(["--video_url", config["video_url"]])

        # The browser-captured GVS PO token goes through the environment (build_env)

        # Paths
        if config.get("musescore_path"):
            args.extend(["--musescore_path", config["musescore_path"]])
        if config.get("ffmpeg_path"):
            args.extend(["--ffmpeg", config["ffmpeg_path"]])

        return args
