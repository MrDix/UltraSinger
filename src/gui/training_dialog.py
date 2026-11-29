"""Training window: train models on the user's own song library.

Opened with "Train..." next to the Segmentation Model setting. "Start
Training" runs ``tools/train_segmentation.py extract`` and then ``train`` in
a background process and sets the finished model as Segmentation Model in the
settings. "Train Pitch Context Model" runs ``tools/train_pitch_context.py`` on
the extracted training data of the same work folder and sets the finished
model as Pitch Context Model. Both show progress and the log.
"""

from __future__ import annotations

import json
import logging
import os
import re
import subprocess
import sys
import threading
from pathlib import Path

from PySide6.QtCore import QObject, QThread, Signal
from PySide6.QtWidgets import (
    QDialog,
    QFileDialog,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QProgressBar,
    QPushButton,
    QSpinBox,
    QVBoxLayout,
    QWidget,
)

from .ultrasinger_runner import ConversionWorker, _build_command, _find_project_root
from .widgets.log_viewer import LogViewer
from .widgets.settings_card import SettingsCard

logger = logging.getLogger(__name__)

_IS_WINDOWS = sys.platform == "win32"
_EXTRACT_RE = re.compile(r"^\[(\d+)/(\d+)\]")
_EPOCH_RE = re.compile(r"\bepoch (\d+)/(\d+)\b")
_OUTPUT_RE = re.compile(r"\boutput (\d+)/(\d+) trained\b")
# The two passes of the pitch context training: on most songs to measure the model, then on all
_MEASURE_RE = re.compile(r"^measuring: training on \d+ songs")
_FINAL_RE = re.compile(r"^training on all \d+ songs")

# What a run trains
SEGMENTATION = "segmentation"
PITCH_CONTEXT = "pitch_context"


def build_training_commands(project_root: Path, library: str, workdir: str, model_out: str,
                            exclude: str = "", epochs: int = 30) -> list[list[str]]:
    """The two tool invocations (extract, then train) for the given inputs."""
    tool = str(Path(project_root) / "tools" / "train_segmentation.py")
    base = _build_command(Path(project_root))[:-1]  # interpreter part, without UltraSinger.py
    extract = base + [tool, "extract", library, workdir]
    if exclude:
        extract += ["--exclude", exclude]
    train = base + [tool, "train", workdir, "--out", model_out, "--epochs", str(int(epochs))]
    return [extract, train]


def build_pitch_context_commands(project_root: Path, workdir: str, model_out: str,
                                 exclude_ids: list[str] | None = None) -> list[list[str]]:
    """The tool invocation that trains a pitch context model on the extracted data of
    ``workdir``, leaving out the examples ``exclude_ids`` (see ``excluded_example_ids``)."""
    tool = str(Path(project_root) / "tools" / "train_pitch_context.py")
    base = _build_command(Path(project_root))[:-1]  # interpreter part, without UltraSinger.py
    command = base + [tool, "--data", workdir, "--out", model_out]
    if exclude_ids:
        command += ["--exclude", *exclude_ids]
    return [command]


def _folder_key(folder: str, base: Path) -> str:
    """Comparable form of a song folder path, as tools/train_segmentation.py compares them.
    A relative folder is taken from ``base``: the folder the tool ran in (the training
    window runs it in the project folder, as the documented commands do)."""
    return os.path.normcase(str((Path(base) / folder).resolve()))


def excluded_example_ids(workdir: str, exclude_file: str, base: Path | None = None) -> list[str]:
    """The names of the extracted examples in ``workdir`` whose songs ``exclude_file`` lists.

    ``exclude_file`` is the songs.json of a chart benchmark sample (entries with a
    ``folder``), as for the extraction; the work folder's own songs.json says which
    example was made from which song folder. The extraction removes these examples
    only when it runs with the list, so the pitch context training leaves them out
    itself. Relative folders in the files are taken from ``base`` (the project folder
    by default). Raises ValueError when a file cannot be read."""
    if not exclude_file:
        return []
    base = Path(base) if base is not None else _find_project_root()
    try:
        listed = json.loads(Path(exclude_file).read_text(encoding="utf-8"))
        excluded = {_folder_key(song["folder"], base) for song in listed}
    except (OSError, ValueError, TypeError, KeyError) as e:
        raise ValueError(f"the Exclude Songs file cannot be read ({e})") from None
    if not excluded:
        return []
    songs_path = Path(workdir) / "songs.json"
    try:
        songs = json.loads(songs_path.read_text(encoding="utf-8"))
        return sorted(str(song["id"]) for song in songs if _folder_key(song["folder"], base) in excluded)
    except (OSError, ValueError, TypeError, KeyError) as e:
        raise ValueError(f"the work folder's songs.json cannot be read ({e}), so the songs to "
                         f"exclude cannot be found (choose the work folder itself, not its data "
                         f"folder)") from None


def parse_progress(line: str) -> tuple[str, int, int] | None:
    """``(stage, current, total)`` for a progress line of the tools, else ``None``:
    "extract" (songs) and "train" (epochs) of the segmentation model; "read"
    (examples) and "fit" (model parts) of the pitch context model, whose passes
    begin with "measure" and "final" (``0, 0``)."""
    stripped = line.strip()
    if _MEASURE_RE.match(stripped):
        return "measure", 0, 0
    if _FINAL_RE.match(stripped):
        return "final", 0, 0
    m = _EXTRACT_RE.match(stripped)
    if m:
        stage = "read" if stripped.endswith("reading the examples") else "extract"
        return stage, int(m.group(1)), int(m.group(2))
    m = _EPOCH_RE.search(line)
    if m:
        return "train", int(m.group(1)), int(m.group(2))
    m = _OUTPUT_RE.search(line)
    if m:
        return "fit", int(m.group(1)), int(m.group(2))
    return None


def has_training_data(workdir: str, model_out: str = "") -> bool:
    """Whether ``workdir`` holds extracted training examples: in its ``data`` folder,
    or else in itself, as tools/train_pitch_context.py looks for them (never counting
    the model file ``model_out``, which the documented command writes there)."""
    skip = os.path.normcase(str(Path(model_out).resolve())) if model_out else None

    def examples(folder: Path) -> bool:
        try:
            return folder.is_dir() and any(os.path.normcase(str(f.resolve())) != skip for f in folder.glob("*.npz"))
        except OSError:
            return False

    return examples(Path(workdir) / "data") or examples(Path(workdir))


def validate_inputs(library: str, workdir: str, model_out: str, project_root: Path) -> str | None:
    """Error message for invalid inputs, or ``None`` when they can be used."""
    if not library or not os.path.isdir(library):
        return "Choose an existing song library folder."
    if not workdir:
        return "Choose a work folder for the extracted training data."
    if not model_out:
        return "Choose where to save the model file."
    root = Path(project_root).resolve()
    for label, p in (("work folder", workdir), ("model file", model_out)):
        try:
            Path(p).resolve().relative_to(root)
        except ValueError:
            continue
        return f"The {label} must be outside the UltraSinger folder (it holds data derived from your library)."
    return None


def validate_pitch_context_inputs(workdir: str, model_out: str, project_root: Path) -> str | None:
    """Error message for invalid inputs of the pitch context training, or ``None``."""
    if not workdir or not os.path.isdir(workdir):
        return "Choose the work folder of a segmentation model training."
    if not model_out:
        return "Choose where to save the pitch context model file."
    if os.path.isdir(model_out):
        return "The model file is a folder: choose a file name for the pitch context model."
    if not has_training_data(workdir, model_out):
        return ("The work folder holds no extracted training data yet. Run Start Training once "
                "(the extraction can be stopped once the songs are extracted).")
    root = Path(project_root).resolve()
    try:
        Path(model_out).resolve().relative_to(root)
    except ValueError:
        return None
    return "The model file must be outside the UltraSinger folder (it holds data derived from your library)."


class TrainingWorker(QObject):
    """Runs the training commands one after another and streams their output."""

    line_output = Signal(str)
    progress = Signal(str, int, int)  # stage, current, total
    finished = Signal(int)  # exit code (0 ok, -2 cancelled)

    def __init__(self, commands: list[list[str]], cwd: str, parent=None):
        super().__init__(parent)
        self._commands = commands
        self._cwd = cwd
        self._process: subprocess.Popen | None = None
        self._cancelled = False

    def run(self):
        exit_code = 0
        for cmd in self._commands:
            if self._cancelled:
                exit_code = -2
                break
            self.line_output.emit(f"[GUI] Running: {' '.join(cmd)}")
            kwargs: dict = {}
            if _IS_WINDOWS:
                kwargs["creationflags"] = subprocess.CREATE_NEW_PROCESS_GROUP
            else:
                kwargs["start_new_session"] = True
            env = os.environ.copy()
            env["PYTHONUNBUFFERED"] = "1"
            try:
                self._process = subprocess.Popen(
                    cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1,
                    cwd=self._cwd, encoding="utf-8", errors="replace", env=env, **kwargs,
                )
                if self._cancelled:
                    # cancel() ran before the new process was stored and found nothing to stop
                    ConversionWorker._kill_tree(self._process)
                    self._process.wait()
                    exit_code = -2
                    break
                for line in self._process.stdout:
                    line = line.rstrip("\n\r")
                    self.line_output.emit(line)
                    parsed = parse_progress(line)
                    if parsed:
                        self.progress.emit(*parsed)
                self._process.wait()
                exit_code = self._process.returncode
            except (OSError, subprocess.SubprocessError) as e:
                self.line_output.emit(f"[Error] {e}")
                exit_code = -1
            if self._cancelled:
                exit_code = -2
            if exit_code != 0:
                break
        if exit_code == -2:
            self.line_output.emit("[GUI] Training cancelled by user.")
        self.finished.emit(exit_code)

    def cancel(self):
        self._cancelled = True
        if self._process and self._process.poll() is None:
            ConversionWorker._kill_tree(self._process)
            threading.Thread(target=self._process.wait, daemon=True).start()


class TrainingDialog(QDialog):
    """Window with inputs, progress and log for training a segmentation model and
    a pitch context model.

    Not modal: a training runs for a long time and the main window stays usable.
    Closing the window only hides it; a running training continues, and the
    finished model is handed to the settings through ``model_ready`` or
    ``pitch_context_model_ready``. One training runs at a time.
    """

    model_ready = Signal(str)  # path of a segmentation model that has just been trained
    pitch_context_model_ready = Signal(str)  # path of a pitch context model that has just been trained
    running_changed = Signal(bool)
    ended = Signal(str)  # status message when a training run has ended

    def __init__(self, config: dict, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Train Models")
        self.setModal(False)
        self.setMinimumSize(760, 640)
        self.resize(900, 840)  # (two cards of inputs above the log)
        self._config = config
        self._thread: QThread | None = None
        self._worker: TrainingWorker | None = None
        self._model_in_training = ""
        self._kind = SEGMENTATION  # what the current or last run trains
        self._last_line = ""  # the last output line of the current run (shown when it fails)
        self._phase = ""  # the pass of a pitch context training ("Measuring", "Final model")
        self._project_root = _find_project_root()
        self._input_rows: list[QWidget] = []

        layout = QVBoxLayout(self)

        card = SettingsCard("Train a Segmentation Model (experimental)")
        card.add_info(
            "Learns from the hand-made charts in your song library where notes start, how long "
            "they are and which passages are charted at all. Every song is separated once (GPU "
            "recommended, about 20-40 s per song), then the model is trained (about 30 minutes "
            "for 1000 songs on a GPU). Use several hundred well-timed charts made by people: "
            "the model learns their style. Charts that UltraSinger made are skipped (a model "
            "would learn the conversion's mistakes), and fewer than 100 usable songs are "
            "refused. The "
            "work folder and the model are derived from your library - keep them private. "
            "You can close this window while the training runs; it continues in the background, "
            "and the finished model is set as Segmentation Model in the settings."
        )
        self._library = self._path_row(
            card, "Song Library", "training_library", folder=True,
            tooltip="Folder with your UltraStar songs (searched recursively). Hand-made "
                    "solo charts with at least 100 notes and their audio are used; charts that "
                    "UltraSinger made are skipped.",
            browse_tooltip="Pick the folder with your UltraStar songs.")
        self._workdir = self._path_row(
            card, "Work Folder", "training_workdir", folder=True,
            tooltip="Where the extracted training data is stored (several GB for 1000 songs), "
                    "outside the UltraSinger folder. An interrupted extraction continues here.",
            browse_tooltip="Pick a folder for the extracted training data.")
        self._exclude = self._path_row(
            card, "Exclude Songs", "training_exclude", folder=False,
            file_filter="Song list (songs.json)",
            tooltip="Optional: songs.json of a chart benchmark sample - these songs are never "
                    "trained on, so the benchmark stays meaningful.",
            browse_tooltip="Pick the songs.json of a chart benchmark sample.")
        self._model_out = self._path_row(
            card, "Model File", "training_model", folder=False, save=True,
            file_filter="Segmentation model (*.pt)",
            tooltip="Where the trained model is written, outside the UltraSinger folder. When the "
                    "training has finished, this file is set as Segmentation Model in the settings.",
            browse_tooltip="Choose where to save the trained model.")
        self._epochs = QSpinBox()
        self._epochs.setRange(1, 200)
        self._epochs.setValue(int(config.get("training_epochs", 30)))
        card.add_row("Epochs", self._epochs, "Training passes over the extracted songs; the model "
                     "of the pass that does best on held-out songs is kept.")
        self._input_rows.append(self._epochs)
        layout.addWidget(card)

        pitch_card = SettingsCard("Train a Pitch Context Model (experimental)")
        pitch_card.add_info(
            "Learns from the same extracted training data which pitch the hand-made charts write "
            "for a note sung beside it, for the Pitch Context setting. It needs the Work Folder "
            "above with extracted songs (Start Training extracts them), no GPU and only a few "
            "minutes, and at least 50 usable songs (charts that UltraSinger made are left "
            "out, when the work folder has its songs.json). The finished model is set as Pitch Context Model in the settings; the "
            "step itself stays off until you choose a strength there."
        )
        self._pitch_model_out = self._path_row(
            pitch_card, "Model File", "training_pitch_context_model", folder=False, save=True,
            file_filter="Pitch context model (*.npz)",
            tooltip="Where the trained pitch context model is written, outside the UltraSinger "
                    "folder. When the training has finished, this file is set as Pitch Context "
                    "Model in the settings. The songs of Exclude Songs are left out here as well.",
            browse_tooltip="Choose where to save the trained pitch context model.")
        layout.addWidget(pitch_card)

        buttons = QHBoxLayout()
        self._start = QPushButton("Start Training")
        self._start.setToolTip("Extract the training data from the song library (an interrupted "
                               "extraction continues), then train the model and save it as Model File.")
        self._start.clicked.connect(self._on_start)
        self._stop = QPushButton("Stop Training")
        self._stop.setToolTip("Stop the extraction or training. Starting again continues the "
                              "extraction where it stopped; the training itself starts over.")
        self._stop.setEnabled(False)
        self._stop.clicked.connect(self._on_stop)
        self._start_pitch = QPushButton("Train Pitch Context Model")
        self._start_pitch.setToolTip("Train a pitch context model on the extracted training data "
                                     "of the Work Folder and save it as its Model File.")
        self._start_pitch.clicked.connect(self._on_start_pitch_context)
        buttons.addWidget(self._start)
        buttons.addWidget(self._start_pitch)
        buttons.addWidget(self._stop)
        buttons.addStretch(1)
        layout.addLayout(buttons)

        self._status = QLabel("")
        self._status.setWordWrap(True)
        self._progress = QProgressBar()
        self._progress.setVisible(False)
        layout.addWidget(self._status)
        layout.addWidget(self._progress)
        self._log = LogViewer()
        layout.addWidget(self._log, 1)

        bottom = QHBoxLayout()
        bottom.addStretch(1)
        self._close = QPushButton("Close")
        self._close.setToolTip("Close this window. A running training continues in the background.")
        self._close.clicked.connect(self.close)
        bottom.addWidget(self._close)
        layout.addLayout(bottom)

        for button in self.findChildren(QPushButton):
            button.setAutoDefault(False)  # Enter in a path field must not press a button

    # ── helpers ─────────────────────────────────────────────────────────

    def _path_row(self, card, label, key, folder, save=False, file_filter="", tooltip="",
                  browse_tooltip=""):
        edit = QLineEdit(self._config.get(key, ""))
        row = QHBoxLayout()
        row.setContentsMargins(0, 0, 0, 0)
        row.addWidget(edit, 1)
        browse = QPushButton("Browse")
        browse.setToolTip(browse_tooltip)

        def pick():
            if folder:
                path = QFileDialog.getExistingDirectory(self, label, edit.text())
            elif save:
                path, _ = QFileDialog.getSaveFileName(self, label, edit.text(), file_filter)
            else:
                path, _ = QFileDialog.getOpenFileName(self, label, edit.text(), file_filter)
            if path:
                edit.setText(path)

        browse.clicked.connect(pick)
        row.addWidget(browse)
        container = QWidget()
        container.setLayout(row)
        card.add_row(label, container, tooltip)
        self._input_rows.append(container)
        return edit

    def _set_inputs_enabled(self, enabled: bool):
        for row in self._input_rows:
            row.setEnabled(enabled)

    def values(self) -> dict:
        return {
            "training_library": self._library.text().strip(),
            "training_workdir": self._workdir.text().strip(),
            "training_exclude": self._exclude.text().strip(),
            "training_model": self._model_out.text().strip(),
            "training_epochs": self._epochs.value(),
            "training_pitch_context_model": self._pitch_model_out.text().strip(),
        }

    @property
    def is_running(self) -> bool:
        return self._thread is not None and self._thread.isRunning()

    # ── actions ─────────────────────────────────────────────────────────

    def _on_start(self):
        v = self.values()
        error = validate_inputs(v["training_library"], v["training_workdir"], v["training_model"],
                                self._project_root)
        if error:
            self._status.setText(error)
            return
        commands = build_training_commands(self._project_root, v["training_library"], v["training_workdir"],
                                           v["training_model"], v["training_exclude"], v["training_epochs"])
        self._run(SEGMENTATION, commands, v["training_model"])

    def _on_start_pitch_context(self):
        v = self.values()
        # (absolute: the tool runs in the project folder, the dialog checks from where the GUI runs)
        workdir = os.path.abspath(v["training_workdir"]) if v["training_workdir"] else ""
        model = os.path.abspath(v["training_pitch_context_model"]) if v["training_pitch_context_model"] else ""
        error = validate_pitch_context_inputs(workdir, model, self._project_root)
        if not error:
            try:
                exclude_ids = excluded_example_ids(workdir, v["training_exclude"], self._project_root)
            except ValueError as e:
                error = f"Cannot leave out the songs of Exclude Songs: {e}."
        if error:
            self._status.setText(error)
            return
        commands = build_pitch_context_commands(self._project_root, workdir, model, exclude_ids)
        self._run(PITCH_CONTEXT, commands, model)

    def _set_start_buttons_enabled(self, enabled: bool):
        self._start.setEnabled(enabled)
        self._start_pitch.setEnabled(enabled)

    def _run(self, kind: str, commands: list[list[str]], model: str):
        """Remember the inputs and run ``commands`` in the background; ``model`` is the file they write."""
        self._config.update(self.values())
        try:
            from .config import save_config
            save_config(self._config)
        except Exception:  # noqa: BLE001 - remembering the inputs is a convenience only
            logger.debug("could not save training settings", exc_info=True)
        self._kind = kind
        self._model_in_training = model
        self._last_line = ""
        self._phase = ""
        self._log.clear_log()
        self._set_inputs_enabled(False)
        self._set_start_buttons_enabled(False)
        self._stop.setEnabled(True)
        self._progress.setVisible(True)
        self._progress.setRange(0, 0)
        self._status.setText("Preparing...")
        self._thread = QThread()
        self._worker = TrainingWorker(commands, str(self._project_root))
        self._worker.moveToThread(self._thread)
        self._thread.started.connect(self._worker.run)
        self._worker.line_output.connect(self._log.append_line)
        self._worker.line_output.connect(self._remember_line)
        self._worker.progress.connect(self._on_progress)
        self._worker.finished.connect(self._on_finished)
        self._thread.start()
        self.running_changed.emit(True)

    def _on_stop(self):
        if self._worker:
            self._worker.cancel()
        self._stop.setEnabled(False)

    def shutdown(self):
        """Stop a running training (called when the main window closes)."""
        if self._worker:
            self._worker.cancel()  # stops the process tree, so the worker's run() returns
        if self._thread:
            self._thread.quit()
            # No timeout: a QThread destroyed while still running aborts the
            # application, and cancel() has already stopped what run() waits for.
            self._thread.wait()

    def _on_progress(self, stage: str, current: int, total: int):
        if stage in ("measure", "final"):
            # the pitch context training first trains on most songs to measure the model
            # on the others, then the model it writes on all of them
            self._phase = "Measuring on held-out songs" if stage == "measure" else "Final model"
            self._progress.setRange(0, 0)
            self._status.setText(f"{self._phase}...")
            return
        self._progress.setRange(0, max(total, 1))
        self._progress.setValue(current)
        if stage == "fit":
            self._status.setText(f"{self._phase or 'Training'}: model part {current} / {total}")
            return
        name = {"extract": "Extracting songs", "train": "Training epoch",
                "read": "Reading examples"}.get(stage, "Step")
        self._status.setText(f"{name} {current} / {total}")

    def _remember_line(self, line: str):
        """Keep the last output line of the running tool: what went wrong when it fails."""
        line = line.strip()
        if line.startswith("[GUI] Running:"):
            self._last_line = ""  # the next tool starts: an earlier one's output is no reason
        elif line and not line.startswith("[GUI]"):
            self._last_line = line

    def _on_finished(self, code: int):
        self._set_start_buttons_enabled(True)
        self._stop.setEnabled(False)
        self._set_inputs_enabled(True)
        self._progress.setVisible(False)
        model = self._model_in_training
        pitch_context = self._kind == PITCH_CONTEXT
        trained = code == 0 and os.path.isfile(model)
        if trained and pitch_context:
            self._status.setText("Pitch context model trained and set as Pitch Context Model in the "
                                 "settings. Choose a strength under Pitch Context to use it.")
        elif trained:
            self._status.setText("Model trained and set as Segmentation Model in the settings. "
                                 "Measure it with the chart benchmark before relying on it.")
        elif code == 0:
            self._status.setText("The training ended without writing the model file - see the training log.")
        elif code == -2 and pitch_context:
            self._status.setText("Stopped. Starting again trains the pitch context model from the start.")
        elif code == -2:
            self._status.setText("Stopped. Starting again continues the extraction where it stopped.")
        else:
            # the tools end with what went wrong, e.g. too few usable songs
            reason = self._last_line
            reason = f": {reason[:300]}" if reason else f" (exit code {code})"
            self._status.setText(f"Training failed{reason} - see the training log.")
        if self._thread:
            self._thread.quit()
            self._thread.wait()
            self._thread = None
        self._worker = None
        self.running_changed.emit(False)
        if trained:
            (self.pitch_context_model_ready if pitch_context else self.model_ready).emit(model)
        self.ended.emit(self._status.text())
