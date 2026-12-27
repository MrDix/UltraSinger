"""Reusable conversion settings form.

``ConversionSettingsForm`` is embedded both in the unified Settings tab
and in the per-song override dialog.  The old standalone ``SettingsTab``
is replaced by this form.
"""

from __future__ import annotations

import logging

from PySide6.QtCore import QLocale, Qt, QUrl, Signal
from PySide6.QtGui import QDesktopServices, QDoubleValidator, QIntValidator, QValidator
from PySide6.QtWidgets import (
    QButtonGroup,
    QComboBox,
    QDoubleSpinBox,
    QFileDialog,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QPlainTextEdit,
    QPushButton,
    QRadioButton,
    QSpinBox,
    QVBoxLayout,
    QWidget,
)

import importlib.metadata
from pathlib import Path

from modules.note_models import choice as note_model_choice

from .config import (
    _DEFAULTS, clean_title_note, limit_setting, octave_consistency_choice, remote_stt_provider_choice,
)
from .models import LLMProvider
from .own_lyrics import lyrics_sources_folder, read_lyrics_text
from .widgets import SettingsCard, ToggleSwitch
from .widgets.help_button import HelpButton
from .widgets.llm_provider_list import _ModelFetcher, filter_stt_models, start_model_fetch

logger = logging.getLogger(__name__)


def _is_package_available(name: str) -> bool:
    """Check if an optional package is installed."""
    try:
        importlib.metadata.version(name)
        return True
    except importlib.metadata.PackageNotFoundError:
        return False


# ── Scroll-safe spin boxes ───────────────────────────────────────────────
# Prevent accidental value changes when scrolling the settings page.

class _NoScrollSpinBox(QSpinBox):
    """QSpinBox that ignores wheel events unless explicitly focused."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)

    def wheelEvent(self, event):
        if self.hasFocus():
            super().wheelEvent(event)
        else:
            event.ignore()


class _NoScrollDoubleSpinBox(QDoubleSpinBox):
    """QDoubleSpinBox that ignores wheel events unless explicitly focused."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)

    def wheelEvent(self, event):
        if self.hasFocus():
            super().wheelEvent(event)
        else:
            event.ignore()


class _NoScrollComboBox(QComboBox):
    """QComboBox that never reacts to mouse wheel.

    Prevents accidental value changes when scrolling a settings page.
    """

    def wheelEvent(self, event):
        event.ignore()


# "Transcriber" choices: (shown text, config value)
_TRANSCRIBER_CHOICES = (
    ("Auto (Qwen3-ASR on a GPU, else Whisper)", "auto"),
    ("Qwen3-ASR", "qwen3"),
    ("Whisper", "whisper"),
)

# "Line Break Timing" choices: (shown text, config value)
_LINEBREAK_TIMING_CHOICES = (
    ("YASS style", "yass"),
    ("USDX style", "usdx"),
    ("After last note", "after_last_note"),
)

# "Octave Consistency" choices: (shown text, config value)
_OCTAVE_CONSISTENCY_CHOICES = (
    ("Segmentation-model notes", "model"),
    ("All notes", "all"),
    ("Off", "off"),
)

# "Remote Speech-to-Text" providers: (shown text, config value)
_REMOTE_STT_PROVIDER_CHOICES = (
    ("Hosted multimodal model (gemini)", "gemini"),
    ("OpenAI-compatible endpoint", "openai-compatible"),
)

# The explanation behind the "?" of the Remote Speech-to-Text card
REMOTE_STT_HELP = (
    "<h3>Remote speech-to-text</h3>"
    "<p>Remote speech-to-text lets a service on the internet write down the sung lyrics. "
    "When synced lyrics (found or your own) align at the first attempt, it is not asked and "
    "no audio is sent. When they do not, the two kinds of provider differ (below): the "
    "hosted model is only asked when no found lyrics could be aligned, the OpenAI-compatible "
    "endpoint also when plain lyrics then make the notes. Synced lyrics that align only "
    "later (after the local transcription corrected the song's language) still make the "
    "notes, but the audio may already have been sent then. The notes are always timed on "
    "this computer.</p>"
    "<p>When it is asked, the separated vocal track of the song is sent to the provider (the "
    "whole song when the vocals are not separated). A provider charges "
    "per use (depending on your plan there) and needs an API key, which is stored in the "
    "system keyring, never in the settings file.</p>"
    "<h3>The two kinds of provider</h3>"
    "<ul>"
    "<li><b>Hosted multimodal model</b> (default): a hosted model that hears the vocals and "
    "writes the sung lines. It gives no times, so the local transcription still runs and "
    "places the lines; the model is only asked when no found lyrics could be aligned, and "
    "its text then replaces the text of the local transcription.</li>"
    "<li><b>OpenAI-compatible endpoint</b>: a speech-to-text service with the OpenAI-style "
    "interface (API Base URL and Model below). It replaces the local transcription and gives "
    "rough word times that place its lines, also those of plain lyrics: so it is asked "
    "whenever no synced lyrics make the notes. Useful on a computer without a capable "
    "GPU.</li>"
    "</ul>"
    "<h3>What we measured</h3>"
    "<p>The hosted multimodal model gave the best results in our tests. Word error rate "
    "against the lyrics of hand-made reference charts: <b>21.3 %</b> against 26.9 % for the "
    "local transcription over all test songs, and <b>12.6 %</b> against 31.3 % on German "
    "songs. On the chart benchmark of 100 songs with Lyrics Lookup switched off, the lyrics "
    "agreed 5.3 points better and 6.0 points more words were found, word starts were 2 points "
    "better, and the notes stayed the same.</p>"
    "<p>So the hosted multimodal model is the recommended first choice.</p>"
    "<h3>Getting started</h3>"
    "<ol>"
    "<li>Switch on <b>Enable Remote Speech-to-Text</b>. The default provider is the "
    "<b>Hosted multimodal model (gemini)</b>; if another provider is shown under "
    "<b>Provider</b> (e.g. one you chose before), choose it there.</li>"
    "<li>Enter its <b>API Key</b>: an API key for the provider's Generative Language API, "
    "which you create in the provider's developer console.</li>"
    "<li>Save the settings.</li>"
    "</ol>"
)

# The key of each remote speech-to-text provider (its own secret in the keyring)
_REMOTE_STT_KEY_SETTINGS = {
    "openai-compatible": "remote_stt_api_key",
    "gemini": "remote_stt_gemini_api_key",
}

# "Pitch Context" choices: (shown text, config value)
_PITCH_CONTEXT_CHOICES = (
    ("Off", "off"),
    ("Balanced", "balanced"),
    ("Strong", "strong"),
)

# The shown texts of the "Notes From" choices
_NOTE_MODEL_TEXTS = {
    note_model_choice.AUTO: "Automatic",
    note_model_choice.OWN: "Segmentation Model file",
    note_model_choice.REPOSITORY: "Model Repository",
    note_model_choice.DOWNLOADED: "SheetSage2",
    note_model_choice.NONE: "None (notes without a model)",
}

# Download limits of a video link: (shown text, config value), 0 = no limit
_DOWNLOAD_RATE_LIMIT_CHOICES = (
    ("500 KiB/s (about 4 Mbit/s)", 500),
    ("1000 KiB/s (about 8 Mbit/s)", 1000),
    ("2000 KiB/s (about 16 Mbit/s)", 2000),
    ("4000 KiB/s (about 33 Mbit/s)", 4000),
    ("8000 KiB/s (about 66 Mbit/s)", 8000),
    ("No limit", 0),
)
_MAX_VIDEO_RESOLUTION_CHOICES = (
    ("360p", 360),
    ("480p", 480),
    ("720p", 720),
    ("1080p", 1080),
    ("1440p", 1440),
    ("2160p (4K)", 2160),
    ("No limit", 0),
)
_MAX_VIDEO_FPS_CHOICES = (
    ("30 fps", 30),
    ("60 fps", 60),
    ("No limit", 0),
)
# How another value of a download limit is shown, e.g. "900p"
_LIMIT_UNITS = {"download_rate_limit": " KiB/s", "max_video_resolution": "p", "max_video_fps": " fps"}


class _MaxCharsValidator(QValidator):
    """Keeps input to ``max_chars`` characters (Unicode code points): longer input,
    e.g. a paste, is cut at the limit."""

    def __init__(self, max_chars: int, parent=None):
        super().__init__(parent)
        self._max_chars = max_chars

    def validate(self, text: str, pos: int):
        if len(text) > self._max_chars:
            text, pos = text[:self._max_chars], min(pos, self._max_chars)
        return QValidator.State.Acceptable, text, pos


class ConversionSettingsForm(QWidget):
    """Reusable conversion settings form.

    Used both inline in the unified Settings tab and inside the
    per-song override dialog.
    """

    # Emitted when the user clicks "Manage..." next to the LLM provider
    # selector; the host (PreferencesTab) scrolls to its provider section.
    manage_providers_requested = Signal()
    # Emitted by "Train..." next to the Segmentation Model, the Pitch Context
    # Model, the Chart Confidence Model and the Singing Aligner Models, with what
    # to train ("segmentation", "pitch_context", "chart_confidence" or
    # "singing_aligner"). Only shown with allow_training,
    # i.e. on the Settings page, not in per-song dialogs.
    training_requested = Signal(str)
    # Emitted by "Manage..." in the Note Models card (also only with allow_training)
    note_models_requested = Signal()

    def __init__(self, config: dict, parent=None, *, allow_training: bool = False, per_song: bool = False):
        super().__init__(parent)
        self._config = config
        self._allow_training = allow_training
        # In the settings of one song: with the field for its own lyrics
        self._per_song = per_song

        self._main_layout = QVBoxLayout(self)
        self._main_layout.setContentsMargins(0, 0, 0, 0)
        self._main_layout.setSpacing(4)

        # "Train..." buttons by what they train (only on the Settings page)
        self._train_buttons: dict[str, QPushButton] = {}
        self._title_note: QLineEdit | None = None
        if self._per_song:
            self._build_song_section()
        self._build_transcription_section()
        self._build_pipeline_section()
        self._build_note_models_section()
        self._build_language_section()
        self._build_postprocessing_section()
        self._build_output_section()
        self._build_device_section()
        self._build_paths_section()

    # ─── This song (only in the settings of one song) ─────────────────────

    # The longest title note (queue_file allows no longer one in an imported file)
    TITLE_NOTE_MAX = 120

    def _build_song_section(self):
        card = SettingsCard("This Song")
        tooltip = (
            "Text added after the title of this song, with one space between: in the name of "
            "its song folder, the names of the files in it and the chart's #TITLE. So the same "
            "song converted several times with other settings can be told apart in the game's "
            "song selection, e.g. \"[confidence on]\", or details of a live performance noted. "
            "Nothing else changes: the song database and cover lookup, the lyrics lookups and "
            "sources, the LLM correction and the audio file tags use the title without it. "
            "Line breaks are removed. In the folder and file names the note takes at most "
            "30 characters (a longer one is cut there; #TITLE keeps all of it). Empty: the "
            "title stays as it is. For an UltraStar txt the chart's title is kept as it is: "
            "when converting an earlier output again, clear or change the note."
        )
        self._title_note = QLineEdit(clean_title_note(self._config.get("title_note")))
        # (counted in characters, as the queue file's import counts them: a maximum
        # length would count UTF-16 units and cut a note with emoji when the form opens)
        self._title_note.setValidator(_MaxCharsValidator(self.TITLE_NOTE_MAX, self._title_note))
        self._title_note.setPlaceholderText("Optional, e.g. [confidence on] or (live, 1999 tour)")
        card.add_row("Title Note", self._title_note, tooltip,
                     reset_callback=lambda: self._title_note.setText(_DEFAULTS["title_note"]))
        self._main_layout.addWidget(card)

    # ─── Transcription ────────────────────────────────────────────────────

    def _build_transcription_section(self):
        card = SettingsCard("Transcription")

        self._transcriber = _NoScrollComboBox()
        for text, value in _TRANSCRIBER_CHOICES:
            self._transcriber.addItem(text, value)
        self._set_transcriber(self._config.get("transcriber"))
        card.add_row("Transcriber", self._transcriber,
                     "Which AI writes down the sung lyrics. Qwen3-ASR recognizes singing better than "
                     "Whisper (on 100 test songs about 27 % word errors against 30 %), needs a GPU "
                     "with 5 GB of free memory and knows 30 languages. 'Auto' uses it when the GPU and "
                     "the song's language allow, else Whisper; 'Qwen3-ASR' does the same with a note when "
                     "Whisper has to take over. The model (about 4.4 GB) is downloaded on the first use. "
                     "The Whisper settings below apply when Whisper transcribes.",
                     reset_callback=lambda: self._set_transcriber(_DEFAULTS["transcriber"]))

        self._whisper_model = _NoScrollComboBox()
        models = ["tiny", "base", "small", "medium", "large-v1", "large-v2", "large-v3",
                  "tiny.en", "base.en", "small.en", "medium.en"]
        self._whisper_model.addItems(models)
        self._select_text(self._whisper_model, "whisper_model")
        card.add_row("Whisper Model", self._whisper_model,
                     "The AI model used for speech-to-text. "
                     "Larger models produce more accurate lyrics but take longer. "
                     "'large-v2' is recommended for best quality. "
                     "Models ending in '.en' are English-only but slightly faster.",
                     reset_callback=lambda: self._whisper_model.setCurrentText(
                         _DEFAULTS["whisper_model"]))

        self._whisper_batch_size = _NoScrollSpinBox()
        self._whisper_batch_size.setRange(0, 64)
        self._whisper_batch_size.setSpecialValueText("Auto")
        self._whisper_batch_size.setValue(
            self._config.get("whisper_batch_size", 0))
        card.add_row("Batch Size", self._whisper_batch_size,
                     "How many audio segments Whisper processes at once. "
                     "'Auto' (recommended) scales to your GPU memory: "
                     "16 on ~8 GB and larger, 8 on 5-7 GB, 4 on smaller "
                     "cards. "
                     "Higher values are faster but use more GPU memory. "
                     "Set a low value (4, or 2/1) if you still get "
                     "out-of-memory errors: this only makes transcription "
                     "slower — the result is unchanged, so it is the safe "
                     "lever to try first (before switching Compute Type to "
                     "int8).",
                     reset_callback=lambda: self._whisper_batch_size.setValue(
                         _DEFAULTS["whisper_batch_size"]))

        self._whisper_compute = _NoScrollComboBox()
        self._whisper_compute.addItems(["auto", "float32", "float16", "int8"])
        self._select_text(self._whisper_compute, "whisper_compute_type",
                          self._config.get("whisper_compute_type") or "auto", default="auto")
        card.add_row("Compute Type", self._whisper_compute,
                     "Numeric precision for Whisper inference. "
                     "'auto' picks float16 on GPU (fast) or int8 on CPU (memory-efficient). "
                     "float32 is most accurate but slowest. "
                     "int8 uses least memory at a small accuracy trade-off — "
                     "reach for it only if lowering the Batch Size alone does "
                     "not free enough VRAM.",
                     reset_callback=lambda: self._whisper_compute.setCurrentText("auto"))

        self._align_model = QLineEdit()
        self._align_model.setPlaceholderText("e.g., gigant/romanian-wav2vec2")
        self._align_model.setText(self._config.get("whisper_align_model", ""))
        self._align_model.editingFinished.connect(self._validate_align_model)
        card.add_row("Custom Align Model", self._align_model,
                     "Override the default forced-alignment model (wav2vec2). "
                     "Useful for languages where the default model performs poorly. "
                     "Enter a HuggingFace model ID. Leave empty to use the built-in model.",
                     reset_callback=lambda: self._align_model.setText(
                         _DEFAULTS["whisper_align_model"]))

        self._singing_aligner = ToggleSwitch(
            checked=not self._config.get("disable_singing_aligner", False)
        )
        card.add_toggle_row("Singing Aligner", self._singing_aligner,
                            "Place the words with an alignment model that was trained further on "
                            "singing, for the languages there is one for (see Singing Aligner Models "
                            "below). The built-in model knows only speech and misplaces some held or "
                            "slurred words. On by default; without a model for the song's language the "
                            "built-in model is used. A Custom Align Model is used in its place.",
                            reset_callback=lambda: self._singing_aligner.setChecked(
                                not _DEFAULTS["disable_singing_aligner"]))
        self._singing_aligner_model = QLineEdit()
        self._singing_aligner_model.setPlaceholderText(
            "Optional: folder with trained models; empty = from the Model Repository")
        self._singing_aligner_model.setText(self._config.get("singing_aligner_model", ""))
        aligner_row = QHBoxLayout()
        aligner_row.setContentsMargins(0, 0, 0, 0)
        aligner_row.addWidget(self._singing_aligner_model, 1)
        aligner_browse = QPushButton("Browse")
        aligner_browse.setToolTip("Pick the folder with the trained alignment models.")
        aligner_browse.clicked.connect(lambda: self._browse_folder(self._singing_aligner_model))
        aligner_row.addWidget(aligner_browse)
        self._add_train_button(aligner_row, "singing_aligner")
        aligner_container = QWidget()
        aligner_container.setLayout(aligner_row)
        card.add_row("Singing Aligner Models", aligner_container,
                     "Folder with the trained models, one file per language "
                     "(singing_aligner_en.npz, singing_aligner_de.npz, ...). No model is shipped: "
                     "train your own on your UltraStar song library with Train... next to this field "
                     "on the Settings page or with tools/train_singing_aligner.py (see "
                     "docs/singing-aligner.md). For a language without a file here, the file in the "
                     "root of the Model Repository is used, if one is set.",
                     reset_callback=lambda: self._singing_aligner_model.setText(
                         _DEFAULTS["singing_aligner_model"]))

        # VAD / ASR thresholds (tuned for singing)
        self._vad_onset = _NoScrollDoubleSpinBox()
        self._vad_onset.setRange(0.01, 1.0)
        self._vad_onset.setSingleStep(0.05)
        self._vad_onset.setDecimals(2)
        self._vad_onset.setValue(self._config.get("vad_onset", 0.35))
        card.add_row("VAD Onset", self._vad_onset,
                     "Voice activity detection activation threshold. "
                     "Lower values capture more vocal segments including "
                     "soft or breathy singing. Default is 0.35 (WhisperX default: 0.50).",
                     reset_callback=lambda: self._vad_onset.setValue(
                         _DEFAULTS["vad_onset"]))

        self._vad_offset = _NoScrollDoubleSpinBox()
        self._vad_offset.setRange(0.01, 1.0)
        self._vad_offset.setSingleStep(0.05)
        self._vad_offset.setDecimals(2)
        self._vad_offset.setValue(self._config.get("vad_offset", 0.20))
        card.add_row("VAD Offset", self._vad_offset,
                     "Voice activity detection deactivation threshold. "
                     "Lower values keep segments active longer during "
                     "vocal dips. Default is 0.20 (WhisperX default: 0.363).",
                     reset_callback=lambda: self._vad_offset.setValue(
                         _DEFAULTS["vad_offset"]))

        self._no_speech_threshold = _NoScrollDoubleSpinBox()
        self._no_speech_threshold.setRange(0.01, 1.0)
        self._no_speech_threshold.setSingleStep(0.05)
        self._no_speech_threshold.setDecimals(2)
        self._no_speech_threshold.setValue(self._config.get("no_speech_threshold", 0.4))
        card.add_row("No-Speech Threshold", self._no_speech_threshold,
                     "Segments with no-speech probability above this value may be "
                     "skipped. Lower values prevent Whisper from classifying singing "
                     "as silence. Default is 0.40 (WhisperX default: 0.60).",
                     reset_callback=lambda: self._no_speech_threshold.setValue(
                         _DEFAULTS["no_speech_threshold"]))

        self._main_layout.addWidget(card)

    # ─── Audio Pipeline (Pitch Detection & Separation) ────────────────────

    def _build_pipeline_section(self):
        card = SettingsCard("Audio Pipeline")

        # Pitcher backend
        self._pitcher = _NoScrollComboBox()
        self._pitcher.addItems(["swiftf0", "fcpe"])
        self._select_text(self._pitcher, "pitcher")
        card.add_row("Pitch Detection", self._pitcher,
                     "Pitch detection backend. 'swiftf0' (default) is ONNX-based and CPU-only, "
                     "fast and lightweight. 'fcpe' (torchfcpe) is GPU-accelerated with "
                     "more stable pitch contours and fewer outlier jumps; best on CUDA, "
                     "falls back to CPU if unavailable.",
                     reset_callback=lambda: self._pitcher.setCurrentText(
                         _DEFAULTS.get("pitcher", "swiftf0")))

        card.add_separator()

        # Separator backend
        self._separator_backend = _NoScrollComboBox()
        self._separator_backend.addItems(["audio_separator", "demucs"])
        self._select_text(self._separator_backend, "separator_backend")
        card.add_row("Separation Backend", self._separator_backend,
                     "Which library to use for vocal isolation. "
                     "'audio_separator' (default) runs deterministic Roformer-based models "
                     "(same result every run), Mel-Band-Roformer by default. "
                     "'demucs' uses Hybrid Transformer Demucs (non-deterministic).",
                     reset_callback=lambda: self._separator_backend.setCurrentText(
                         _DEFAULTS["separator_backend"]))

        self._audio_separator_model = _NoScrollComboBox()
        audio_sep_models = [
            "model_bs_roformer_ep_317_sdr_12.9755.ckpt",
            "model_mel_band_roformer_ep_3005_sdr_11.4360.ckpt",
        ]
        self._audio_separator_model.addItems(audio_sep_models)
        self._select_text(self._audio_separator_model, "audio_separator_model")
        card.add_row("Audio-Separator Model", self._audio_separator_model,
                     "The model for audio-separator backend. "
                     "'Mel-Band Roformer' (default) gives better real-world results in "
                     "UltraSinger's pipeline despite a slightly lower raw separation score "
                     "(SDR — a technical separation-quality metric). "
                     "'BS-Roformer' scores higher on that raw metric but performed worse "
                     "in practice here — kept as an alternative.",
                     reset_callback=lambda: self._audio_separator_model.setCurrentText(
                         _DEFAULTS.get("audio_separator_model",
                                       "model_mel_band_roformer_ep_3005_sdr_11.4360.ckpt")))

        self._demucs_model = _NoScrollComboBox()
        demucs_models = ["htdemucs", "htdemucs_ft", "htdemucs_6s", "hdemucs_mmi",
                        "mdx", "mdx_extra", "mdx_q", "mdx_extra_q", "SIG"]
        self._demucs_model.addItems(demucs_models)
        self._select_text(self._demucs_model, "demucs_model")
        card.add_row("Demucs Model", self._demucs_model,
                     "The Demucs model (only used when backend is 'demucs'). "
                     "'htdemucs' is the default and works well for most songs. "
                     "'htdemucs_ft' is fine-tuned and may be slightly better.",
                     reset_callback=lambda: self._demucs_model.setCurrentText(
                         _DEFAULTS["demucs_model"]))

        # Show/hide model combos based on selected backend
        def _update_model_visibility(backend_text: str):
            is_audio_sep = backend_text == "audio_separator"
            self._audio_separator_model.setEnabled(is_audio_sep)
            self._demucs_model.setEnabled(not is_audio_sep)

        self._separator_backend.currentTextChanged.connect(_update_model_visibility)
        _update_model_visibility(self._separator_backend.currentText())

        self._main_layout.addWidget(card)

    # ─── Language ─────────────────────────────────────────────────────────

    def _build_language_section(self):
        card = SettingsCard("Language")

        mode_row = QHBoxLayout()
        mode_row.setSpacing(12)
        self._lang_mode_group = QButtonGroup(self)
        self._lang_auto = QRadioButton("Auto-detect")
        self._lang_auto.setToolTip(
            "Detect the language from the singing: the transcription detects it, or a "
            "quick detection when the transcription is skipped. Only when found synced "
            "lyrics let the transcription be skipped (without remote speech-to-text), "
            "the video platform's language of a video URL is used.")
        self._lang_manual = QRadioButton("Manual selection")
        self._lang_manual.setToolTip(
            "Always use the language chosen below (useful when the detection picks "
            "the wrong language).")
        self._lang_mode_group.addButton(self._lang_auto, 0)
        self._lang_mode_group.addButton(self._lang_manual, 1)
        is_manual = self._config.get("language_mode") == "manual"
        self._lang_auto.setChecked(not is_manual)
        self._lang_manual.setChecked(is_manual)
        mode_row.addWidget(self._lang_auto)
        mode_row.addWidget(self._lang_manual)
        mode_row.addStretch()
        card.add_widget(card._wrap_row(mode_row))

        self._language_combo = _NoScrollComboBox()
        languages = [
            "en", "fr", "de", "es", "it", "ja", "zh", "nl", "uk", "pt",
            "ru", "ko", "ar", "hi", "pl", "sv", "tr", "fi", "da", "no",
            "cs", "ro", "hu", "el", "he", "th", "id", "vi", "ms", "tl",
        ]
        self._language_combo.addItems(languages)
        self._select_text(self._language_combo, "language")
        self._language_combo.setEnabled(is_manual)
        card.add_row("Language", self._language_combo,
                     "The language of the song lyrics. "
                     "Only used when 'Manual selection' is chosen above.",
                     reset_callback=lambda: self._language_combo.setCurrentText(
                         _DEFAULTS["language"]))

        self._lang_mode_group.idClicked.connect(
            lambda mid: self._language_combo.setEnabled(mid == 1)
        )

        card.add_info(
            "Manual selection always wins. With Auto-detect the language detected from "
            "the singing is used. The video platform's language of a video URL is only "
            "used when found synced lyrics let the transcription be skipped (without "
            "remote speech-to-text)."
        )

        self._main_layout.addWidget(card)

    # ─── Post-processing ──────────────────────────────────────────────────

    def _build_postprocessing_section(self):
        card = SettingsCard("Post-Processing")

        # Chart style (singable vs score-maximising)
        self._chart_style = _NoScrollComboBox()
        self._chart_style.addItems(["singable", "score"])
        self._select_text(self._chart_style, "chart_style")
        card.add_row("Chart Style", self._chart_style,
                     "'singable' (recommended): natural, held notes like a "
                     "professional karaoke chart — the best result to actually "
                     "sing. 'score': rebuilds every note onto the game's exact "
                     "per-beat tones for a higher in-game score number, but "
                     "produces many short notes that trace vibrato and "
                     "ornaments (harder to sing). Note: singable charts report "
                     "a lower game score (~the level professional charts reach) "
                     "— that is expected, not a defect. To keep a singable chart "
                     "but follow a singer's quick flips between two notes, turn on "
                     "'Vocal runs, riffs and acrobatics as notes' below.",
                     reset_callback=lambda: self._chart_style.setCurrentText(
                         _DEFAULTS.get("chart_style", "singable")))

        # Vocal runs, riffs and acrobatics as notes (opt-in, harder)
        self._vocal_runs_as_notes = ToggleSwitch(
            checked=self._config.get("vocal_runs_as_notes", False)
        )
        card.add_toggle_row("Vocal runs, riffs and acrobatics as notes (harder)",
                           self._vocal_runs_as_notes,
                           "Split a note where the singer goes to another pitch within the "
                           "syllable - a step that is held, a run over several pitches, or a "
                           "quick flip to another pitch and back (mordents, turns, grace "
                           "notes, neighbour notes, trills) - and chart each sung pitch as a "
                           "note of its own. Makes the song noticeably harder to sing. "
                           "Professional charts rarely notate singing this finely and mostly "
                           "keep the one held note. Unlike the 'score' chart style, every "
                           "other note stays as it is.",
                           reset_callback=lambda: self._vocal_runs_as_notes.setChecked(
                               _DEFAULTS["vocal_runs_as_notes"]))

        self._vocal_runs_threshold = _NoScrollDoubleSpinBox()
        self._vocal_runs_threshold.setRange(0.3, 4.0)
        self._vocal_runs_threshold.setSingleStep(0.1)
        self._vocal_runs_threshold.setDecimals(1)
        self._vocal_runs_threshold.setSuffix(" st")
        self._vocal_runs_threshold.setValue(self._config.get("vocal_runs_threshold", 1.0))
        card.add_row("Vocal Runs Threshold", self._vocal_runs_threshold,
                     "How far (in semitones) the singing has to leave a held note to "
                     "count as a flip, and with it how clearly it has to settle on "
                     "another pitch to count as a step. Lower finds more, also smaller "
                     "and less certain ones; higher only clear ones.",
                     reset_callback=lambda: self._vocal_runs_threshold.setValue(
                         _DEFAULTS.get("vocal_runs_threshold", 1.0)))
        self._vocal_runs_threshold.setEnabled(self._vocal_runs_as_notes.isChecked())
        self._vocal_runs_as_notes.toggled.connect(self._vocal_runs_threshold.setEnabled)

        # Hyphenation
        self._hyphenation = ToggleSwitch(checked=self._config.get("hyphenation", True))
        card.add_toggle_row("Hyphenation", self._hyphenation,
                           "Split words into syllables (e.g., 'beautiful' → 'beau-ti-ful'). "
                           "Required by most karaoke games for proper syllable highlighting. "
                           "With a segmentation model, a word sung on several notes shows the "
                           "syllables it is spoken with ('on' 'ly' instead of 'only' '~'). "
                           "Disable only if you want whole-word notes.",
                           reset_callback=lambda: self._hyphenation.setChecked(
                               _DEFAULTS["hyphenation"]))

        # Quantize to key
        self._quantize = ToggleSwitch(
            checked=not self._config.get("disable_quantization", False)
        )
        card.add_toggle_row("Quantize to Key", self._quantize,
                           "Snap detected pitches to the song's musical key. "
                           "Reduces off-key notes and makes scoring more forgiving. "
                           "Disable for songs with unusual scales or heavy chromaticism.",
                           reset_callback=lambda: self._quantize.setChecked(
                               not _DEFAULTS["disable_quantization"]))

        # Vocal center correction
        self._vocal_center = ToggleSwitch(
            checked=not self._config.get("disable_vocal_center", False)
        )
        card.add_toggle_row("Vocal Center Correction", self._vocal_center,
                           "Fixes notes that are consistently shifted by one octave. "
                           "Compares detected pitches against the typical vocal range "
                           "(roughly C3–C6) and corrects ±12 semitone errors.",
                           reset_callback=lambda: self._vocal_center.setChecked(
                               not _DEFAULTS["disable_vocal_center"]))

        # Isolated octave-spike snap
        self._octave_snap = ToggleSwitch(
            checked=self._config.get("octave_snap", False))
        card.add_toggle_row("Octave Spike Snap", self._octave_snap,
                           "Fold isolated single-note octave jumps back onto the "
                           "melody — removes the occasional lone note the pitch "
                           "tracker lifts or drops by an octave (jarring to sing). "
                           "Conservative: it only touches clear, isolated spikes, "
                           "never genuine leaps or wide-range songs, and never "
                           "changes the game score. Does not fix whole passages "
                           "that are an octave off. Off by default.",
                           reset_callback=lambda: self._octave_snap.setChecked(
                               _DEFAULTS.get("octave_snap", False)))

        # Viterbi octave consistency
        self._octave_consistency = _NoScrollComboBox()
        for text, value in _OCTAVE_CONSISTENCY_CHOICES:
            self._octave_consistency.addItem(text, value)
        self._set_octave_consistency(self._config.get("octave_consistency"))
        card.add_row("Octave Consistency", self._octave_consistency,
                     "Pick each note's octave so the melody line is "
                     "consistent to sing. Pitch trackers scatter notes and "
                     "short runs into the wrong octave (measured: ~10x more "
                     "jarring octave-size jumps than professional charts); "
                     "this keeps every note's pitch class and re-chooses "
                     "only the octave via dynamic programming. Genuine "
                     "octave passages and wide-range songs are preserved, "
                     "and the game score is unaffected (scoring folds "
                     "octaves). 'Segmentation-model notes' (default): only "
                     "for the notes of a Segmentation Model. 'All notes': "
                     "for word-based notes as well. 'Off': for no notes — "
                     "it can flatten a sung leap of a note or two.",
                     reset_callback=lambda: self._set_octave_consistency(
                         _DEFAULTS["octave_consistency"]))

        # Onset correction
        self._onset_correction = ToggleSwitch(
            checked=not self._config.get("disable_onset_correction", False)
        )
        card.add_toggle_row("Onset Timing Correction", self._onset_correction,
                           "Detects the exact moment each syllable starts in the audio "
                           "and adjusts note start times accordingly. "
                           "Improves timing accuracy, especially for fast-paced songs.",
                           reset_callback=lambda: self._onset_correction.setChecked(
                               not _DEFAULTS["disable_onset_correction"]))

        # Phoneme word starts
        self._phoneme_word_starts = ToggleSwitch(
            checked=not self._config.get("disable_phoneme_word_starts", False)
        )
        card.add_toggle_row("Phoneme Word Starts", self._phoneme_word_starts,
                           "A singer often changes the word on a held note: \"your\" "
                           "for a moment, then \"eyes\" held on the same vowel. "
                           "A phoneme recognizer hears where the sounds of the "
                           "next word begin, and the word starts there instead of "
                           "at the end of the held note. Works with found lyrics "
                           "and the separated vocal; downloads a phoneme model "
                           "(about 1.3 GB) on first use.",
                           reset_callback=lambda: self._phoneme_word_starts.setChecked(
                               not _DEFAULTS["disable_phoneme_word_starts"]))

        # Heard word starts
        self._heard_word_starts = ToggleSwitch(
            checked=not self._config.get("disable_heard_word_starts", False)
        )
        card.add_toggle_row("Heard Word Starts", self._heard_word_starts,
                           "The lyrics are placed by matching their letters to the "
                           "singing, which often starts a word late on a held note. "
                           "Where a word was placed at a time at which no note of the "
                           "segmentation model begins, and the transcription heard it "
                           "start at a time at which one does, the word starts there. "
                           "Works with a segmentation model and found lyrics.",
                           reset_callback=lambda: self._heard_word_starts.setChecked(
                               not _DEFAULTS["disable_heard_word_starts"]))

        # Notes without lyrics
        self._notes_without_lyrics = ToggleSwitch(
            checked=not self._config.get("disable_notes_without_lyrics", False)
        )
        card.add_toggle_row("Notes Without Lyrics", self._notes_without_lyrics,
                           "The segmentation model also finds notes that the lyrics have no "
                           "words for: an intro vocalise, an ad-lib, a hook of the backing "
                           "vocals. Without this, the next word is pulled onto them, seconds "
                           "early, and held on as \"~\". With it, such notes in a gap of the "
                           "lyrics stay without lyrics, as freestyle \"~\" notes in lines of "
                           "their own, which the game does not score. Works with a "
                           "segmentation model.",
                           reset_callback=lambda: self._notes_without_lyrics.setChecked(
                               not _DEFAULTS["disable_notes_without_lyrics"]))

        # Joining same-pitch holds
        self._held_note_joining = ToggleSwitch(
            checked=not self._config.get("disable_held_note_joining", False)
        )
        card.add_toggle_row("Join Same-Pitch Holds", self._held_note_joining,
                           "A \"~\" note that repeats the pitch of the note before it without "
                           "a rest only cuts one sung tone in two. Such notes are joined to "
                           "the note before. Hand-made charts almost never have them. Turn "
                           "off to keep every note as it was found.",
                           reset_callback=lambda: self._held_note_joining.setChecked(
                               not _DEFAULTS["disable_held_note_joining"]))

        # Lyrics lookup
        self._lyrics_lookup = ToggleSwitch(
            checked=not self._config.get("disable_lyrics_lookup", False)
        )
        card.add_toggle_row("Lyrics Lookup", self._lyrics_lookup,
                           "Fetch verified reference lyrics from LRCLIB and use them to correct "
                           "Whisper transcription errors. No API key needed. When LRCLIB has no "
                           "lyrics of the song, far too few, only plain ones, or ones with few of the "
                           "transcribed words, the lyrics database of music.163.com is asked too. "
                           "This runs before LLM correction and improves word accuracy for known songs.",
                           reset_callback=lambda: self._lyrics_lookup.setChecked(
                               not _DEFAULTS["disable_lyrics_lookup"]))

        # Own lyrics of this song (only in the settings of one song)
        self._lyrics_text: QPlainTextEdit | None = None
        if self._per_song:
            lyrics_tooltip = (
                "Your own lyrics of this song: paste them here, or load a text file. Plain "
                "lines, or LRC lines with times ([01:23.45] line). They are used instead of "
                "a lookup - for a song no lyrics database knows, or one whose found lyrics "
                "are wrong. For a file on your disk it is enough to put the lyrics next to "
                "it under its name (Song.mp3: Song.lrc or Song.txt)."
            )
            self._lyrics_text = QPlainTextEdit()
            self._lyrics_text.setPlaceholderText(
                "Optional: paste the lyrics of this song (plain lines or LRC). Used instead of a lookup.")
            self._lyrics_text.setPlainText(self._config.get("lyrics_text") or "")
            self._lyrics_text.setMinimumHeight(110)
            self._lyrics_text.setMaximumHeight(220)
            self._lyrics_text.setTabChangesFocus(True)
            self._lyrics_text.setToolTip(lyrics_tooltip)
            lyrics_buttons = QVBoxLayout()
            lyrics_buttons.setContentsMargins(0, 0, 0, 0)
            lyrics_load = QPushButton("Load File...")
            lyrics_load.setToolTip("Load the lyrics from a text or LRC file.")
            lyrics_load.clicked.connect(self._load_lyrics_file)
            lyrics_buttons.addWidget(lyrics_load)
            lyrics_buttons.addStretch(1)
            lyrics_row = QHBoxLayout()
            lyrics_row.setContentsMargins(0, 0, 0, 0)
            lyrics_row.addWidget(self._lyrics_text, 1)
            lyrics_row.addLayout(lyrics_buttons)
            lyrics_container = QWidget()
            lyrics_container.setLayout(lyrics_row)
            card.add_row("Own Lyrics", lyrics_container, lyrics_tooltip,
                         reset_callback=lambda: self._lyrics_text.setPlainText(_DEFAULTS["lyrics_text"]))

        # Lyrics sources of the user (a folder of Python files)
        sources_tooltip = (
            "Lyrics sources of your own: Python files in this folder, each with a function "
            "find_lyrics(artist, title, duration) that returns the lyrics as text (plain or "
            "LRC) or None. They are asked for lyrics the lyrics databases do not have, or "
            "before them with BEFORE_DATABASES = True in the file (see the README). A source "
            "is a program that runs with your rights: only put files there that you trust. "
            "With Repository Plugins switched on, the lyrics sources of the Model Repository "
            "(plugins/name.lyrics.py) are asked as well; a file of the same name in this folder "
            "is used in the place of the one of the repository. "
            "Not asked while Lyrics Lookup is off."
        )
        sources_folder = QLabel(str(lyrics_sources_folder()))
        sources_folder.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        sources_folder.setToolTip(sources_tooltip)
        sources_open = QPushButton("Open Folder")
        sources_open.setToolTip("Open the folder of your lyrics sources (it is made when it is missing).")
        sources_open.clicked.connect(self._open_lyrics_sources_folder)
        sources_row = QHBoxLayout()
        sources_row.setContentsMargins(0, 0, 0, 0)
        sources_row.addWidget(sources_folder, 1)
        sources_row.addWidget(sources_open)
        sources_container = QWidget()
        sources_container.setLayout(sources_row)
        card.add_row("Lyrics Sources", sources_container, sources_tooltip)

        # Reference-lyrics-first pipeline
        self._reference_lyrics = ToggleSwitch(
            checked=not self._config.get("disable_reference_lyrics", False)
        )
        card.add_toggle_row("Reference Lyrics Alignment", self._reference_lyrics,
                           "When synced (timestamped) lyrics are available from LRCLIB, use them with "
                           "wav2vec2 forced alignment for precise word-level timing. Dramatically improves "
                           "lyrics coverage and timing accuracy. Falls back to standard Whisper pipeline "
                           "when disabled or when no synced lyrics are available.",
                           reset_callback=lambda: self._reference_lyrics.setChecked(
                               not _DEFAULTS["disable_reference_lyrics"]))

        # Synced lyrics checked by a transcription
        self._synced_lyrics_check = ToggleSwitch(
            checked=not self._config.get("disable_synced_lyrics_check", False)
        )
        card.add_toggle_row("Check Synced Lyrics", self._synced_lyrics_check,
                           "Synced lyrics can be wrong: lines at the wrong time, lines that are "
                           "not sung where they stand, or whole parts of the song missing. The song "
                           "is transcribed too, and its words check the lines: a line sung elsewhere "
                           "moves there, a sung part the lyrics lack gets the transcribed words, and a "
                           "line squeezed in where none of its words is heard is left out. "
                           "Takes the time of a transcription (on a GPU about half a minute, on the "
                           "CPU several minutes).",
                           reset_callback=lambda: self._synced_lyrics_check.setChecked(
                               not _DEFAULTS["disable_synced_lyrics_check"]))

        # Freestyle detection (notes sung without a pitch)
        self._freestyle_detection = ToggleSwitch(
            checked=self._config.get("freestyle_detection", _DEFAULTS["freestyle_detection"])
        )
        card.add_toggle_row("Freestyle Detection", self._freestyle_detection,
                           "Notes that are sung without a pitch become freestyle notes (displayed "
                           "but not scored): screams, growls and other harsh vocals, shouted or "
                           "whispered lines. They are charted on one pitch instead of the arbitrary "
                           "ones the pitch detection gives them. Harsh vocals sung on a pitch, "
                           "harmonies and choirs keep their notes. Turn it off to chart every note "
                           "with a pitch. Needs the vocal separation.",
                           reset_callback=lambda: self._freestyle_detection.setChecked(
                               _DEFAULTS["freestyle_detection"]))

        # The notes found without a pitch as rap notes (scored by rhythm only)
        self._unpitched_as_rap = ToggleSwitch(
            checked=self._config.get("unpitched_as_rap", _DEFAULTS["unpitched_as_rap"])
        )
        card.add_toggle_row("Pitch-less Notes as Rap", self._unpitched_as_rap,
                           "The notes the freestyle detection finds to be sung without a pitch "
                           "become rap notes instead of freestyle notes: the games score them by "
                           "rhythm only, so any sound at the right time counts and the pitch is "
                           "ignored (a game that does not know rap notes treats them as freestyle). "
                           "Backing vocals and other notes that are freestyle already stay "
                           "freestyle notes. Only with the freestyle detection.",
                           reset_callback=lambda: self._unpitched_as_rap.setChecked(
                               _DEFAULTS["unpitched_as_rap"]))
        self._unpitched_as_rap.setEnabled(self._freestyle_detection.isChecked())
        self._freestyle_detection.toggled.connect(self._unpitched_as_rap.setEnabled)

        # Vocal separation
        self._separation = ToggleSwitch(
            checked=not self._config.get("disable_separation", False)
        )
        card.add_toggle_row("Vocal Separation", self._separation,
                           "Use AI (Demucs) to isolate the vocal track from the full mix. "
                           "Dramatically improves transcription and pitch accuracy. "
                           "Only disable if your input is already an isolated vocal track.",
                           reset_callback=lambda: self._separation.setChecked(
                               not _DEFAULTS["disable_separation"]))

        # Denoise
        self._denoise = ToggleSwitch(
            checked=not self._config.get("disable_denoise_track_noise", False)
        )
        card.add_toggle_row("Noise Reduction", self._denoise,
                           "Remove background noise from the vocal track before analysis. "
                           "Uses adaptive noise-floor tracking to reduce hiss and hum. "
                           "Usually improves results but may remove quiet vocal nuances.",
                           reset_callback=lambda: self._denoise.setChecked(
                               not _DEFAULTS["disable_denoise_track_noise"]))

        card.add_separator()

        # Denoise parameters
        self._denoise_nr = _NoScrollDoubleSpinBox()
        self._denoise_nr.setRange(0.01, 97.0)
        self._denoise_nr.setValue(self._config.get("denoise_nr", 20))
        self._denoise_nr.setSuffix(" dB")
        card.add_row("Noise Reduction Level", self._denoise_nr,
                     "How aggressively noise is removed (in dB). "
                     "Higher values remove more noise but risk distorting the vocals. "
                     "Default (20 dB) is a safe balance.",
                     reset_callback=lambda: self._denoise_nr.setValue(
                         _DEFAULTS["denoise_nr"]))

        self._denoise_nf = _NoScrollSpinBox()
        self._denoise_nf.setRange(-80, -20)
        self._denoise_nf.setValue(self._config.get("denoise_nf", -80))
        self._denoise_nf.setSuffix(" dB")
        card.add_row("Noise Floor", self._denoise_nf,
                     "The threshold below which audio is considered noise (in dB). "
                     "Lower values (-80 dB) only treat very quiet sounds as noise. "
                     "Raise towards -40 dB for recordings with louder background noise.",
                     reset_callback=lambda: self._denoise_nf.setValue(
                         _DEFAULTS["denoise_nf"]))

        self._main_layout.addWidget(card)

        self._build_experimental_section()
        self._build_refinement_section()
        self._build_llm_section()
        self._build_remote_stt_section()
        self._build_scoring_section()

    # ─── Experimental Features ────────────────────────────────────────────

    def _build_experimental_section(self):
        card = SettingsCard("Experimental Features")

        card.add_info(
            "These features may improve results for specific songs but can "
            "reduce overall quality on average. Use them selectively — "
            "try them on individual songs via per-song settings before "
            "enabling them globally."
        )

        self._syllable_split = ToggleSwitch(
            checked=self._config.get("syllable_split", False)
        )
        card.add_toggle_row("Syllable-Level Splitting", self._syllable_split,
                           "Keep each syllable as a separate note, even when adjacent "
                           "syllables have the same pitch. Without this, same-pitch "
                           "syllables get merged into one long note. "
                           "Recommended for karaoke games that highlight per syllable.",
                           reset_callback=lambda: self._syllable_split.setChecked(
                               _DEFAULTS["syllable_split"]))

        self._pitch_change_split = ToggleSwitch(
            checked=self._config.get("pitch_change_split", True)
        )
        card.add_toggle_row("Pitch-Change Split", self._pitch_change_split,
                           "Split notes at pitch change boundaries within a syllable "
                           "(melismas, runs, ornaments). Each pitch gets its own note "
                           "instead of averaging to a single flat note. Uses vibrato-aware "
                           "detection to avoid false splits from vocal vibrato. A word-based "
                           "note is also split where the singing clearly settles on another "
                           "pitch in the separated vocal.",
                           reset_callback=lambda: self._pitch_change_split.setChecked(
                               _DEFAULTS["pitch_change_split"]))

        self._pitch_notes = ToggleSwitch(
            checked=self._config.get("pitch_notes", False)
        )
        card.add_toggle_row("Pitch-Based Notes", self._pitch_notes,
                           "Generate notes from the pitch contour instead of word timing. "
                           "Best for melismatic songs with runs, slides, and ornaments "
                           "where word-level timing produces flat, unusable notes. "
                           "Whisper lyrics are overlaid by time alignment.",
                           reset_callback=lambda: self._pitch_notes.setChecked(
                               _DEFAULTS["pitch_notes"]))

        seg_tooltip = (
            "Trained note segmentation model (.pt). When set, the model predicts "
            "where notes start, how long they are and which passages are charted "
            "at all, directly from the separated vocal; the lyrics are then placed "
            "onto these notes. Train your own model on your UltraStar song library "
            "with Train... next to this field on the Settings page or with "
            "tools/train_segmentation.py (see docs/segmentation-model.md). "
            "Leave empty for notes made without a model of your own."
        )
        self._segmentation_model = QLineEdit()
        self._segmentation_model.setPlaceholderText("Optional: trained model file (.pt)")
        self._segmentation_model.setText(self._config.get("segmentation_model", ""))
        seg_row = QHBoxLayout()
        seg_row.setContentsMargins(0, 0, 0, 0)
        seg_row.addWidget(self._segmentation_model, 1)
        seg_browse = QPushButton("Browse")
        seg_browse.setToolTip("Pick a trained segmentation model file (.pt).")
        seg_browse.clicked.connect(
            lambda: self._browse_file(self._segmentation_model, "Segmentation model (*.pt)")
        )
        seg_row.addWidget(seg_browse)
        self._add_train_button(seg_row, "segmentation")
        seg_container = QWidget()
        seg_container.setLayout(seg_row)
        card.add_row("Segmentation Model", seg_container, seg_tooltip,
                     reset_callback=lambda: self._segmentation_model.setText(
                         _DEFAULTS["segmentation_model"]))

        repo_tooltip = (
            "Download the segmentation model from a GitHub repository instead of "
            "picking a local file. Enter the account and repository name, e.g. "
            "my-account/my-models (uses the file segmentation.pt in the repository "
            "root), or add the path of another file, e.g. "
            "my-account/my-models/models/v2.pt. The repository's or the file's "
            "github.com address from the browser works as well (the branch in it "
            "is ignored, the file always comes from the default branch); a raw "
            "download link does not. The model is cached on this computer and only "
            "downloaded again when the repository has a newer version; without "
            "network access the cached copy is used. A local Segmentation Model "
            "file is used in the place of the one of the repository. The same "
            "repository serves the pitch context model (the file pitch_context.npz "
            "in its root, when no local Pitch Context Model file is set), the singing "
            "aligner models (singing_aligner_en.npz and so on) and, with "
            "Repository Plugins switched on, the plugins in its folder plugins."
        )
        self._segmentation_model_repo = QLineEdit()
        self._segmentation_model_repo.setPlaceholderText(
            "Optional, e.g. my-account/my-models or my-account/my-models/models/v2.pt")
        self._segmentation_model_repo.setText(self._config.get("segmentation_model_repo", ""))
        card.add_row("Model Repository", self._segmentation_model_repo, repo_tooltip,
                     reset_callback=lambda: self._segmentation_model_repo.setText(
                         _DEFAULTS["segmentation_model_repo"]))

        token_tooltip = (
            "Access token for a private model repository (a GitHub token with read "
            "access to the repository's contents). Stored in the system keyring, "
            "never in the settings file. Not needed for public repositories."
        )
        self._segmentation_model_token = QLineEdit(self._config.get("segmentation_model_token", ""))
        self._segmentation_model_token.setEchoMode(QLineEdit.EchoMode.Password)
        self._segmentation_model_token.setPlaceholderText("Only for private repositories")
        card.add_row("Repository Token", self._segmentation_model_token, token_tooltip)
        self._repository_plugins = ToggleSwitch(
            checked=bool(self._config.get("repository_plugins", False))
        )
        card.add_toggle_row("Repository Plugins", self._repository_plugins,
                            "Download the folder plugins of the Model Repository and load the plugins in "
                            "it. The kind of a plugin is the ending of its file name: name.lyrics.py is a "
                            "lyrics source, asked like the files of your Lyrics Sources folder (a local "
                            "file of the same name is used in its place; a name that starts with _ "
                            "switches a plugin off). The folder is cached on this computer and only "
                            "changed files are downloaded again; without network access the cached copy "
                            "is used. Warning: plugins are programs that run on this computer with your "
                            "rights, and everyone who can write to the repository can change them. "
                            "Only switch this on for a repository that you control. Off by default; "
                            "without a Model Repository it does nothing.",
                            reset_callback=lambda: self._repository_plugins.setChecked(
                                _DEFAULTS["repository_plugins"]))
        self._lead_vocal_pitch = ToggleSwitch(
            checked=self._config.get("lead_vocal_pitch", True)
        )
        card.add_toggle_row("Lead Vocal Pitch", self._lead_vocal_pitch,
                            "Only with a Segmentation Model: split the vocal stem once more into lead "
                            "and backing vocals and take the note pitches from the lead vocal, so "
                            "harmonies and backing singers are not charted. Used only when the lead "
                            "stem kept at least 80% of the singing. Costs one extra separation "
                            "(a few seconds on a GPU, noticeably longer on a CPU). Skipped when "
                            "the GPU has less than about 2.5 GB free, since it would then run in "
                            "shared system memory and take very long.",
                            reset_callback=lambda: self._lead_vocal_pitch.setChecked(
                                _DEFAULTS["lead_vocal_pitch"]))

        pitch_context_model_tooltip = (
            "Trained pitch context model (.npz) for the Pitch Context setting below. "
            "No model is shipped: train your own on your UltraStar song library with "
            "Train... next to this field on the Settings page or with "
            "tools/train_pitch_context.py, from the examples a segmentation model "
            "training has extracted to its work folder (see "
            "docs/pitch-context-model.md). Leave empty to use the file "
            "pitch_context.npz of the Model Repository, if one is set. Not used when "
            "Pitch Context is Off."
        )
        self._pitch_context_model = QLineEdit()
        self._pitch_context_model.setPlaceholderText(
            "Optional: trained model file (.npz); empty = from the Model Repository")
        self._pitch_context_model.setText(self._config.get("pitch_context_model", ""))
        pitch_context_row = QHBoxLayout()
        pitch_context_row.setContentsMargins(0, 0, 0, 0)
        pitch_context_row.addWidget(self._pitch_context_model, 1)
        pitch_context_browse = QPushButton("Browse")
        pitch_context_browse.setToolTip("Pick a trained pitch context model file (.npz).")
        pitch_context_browse.clicked.connect(
            lambda: self._browse_file(self._pitch_context_model, "Pitch context model (*.npz)")
        )
        pitch_context_row.addWidget(pitch_context_browse)
        self._add_train_button(pitch_context_row, "pitch_context")
        pitch_context_container = QWidget()
        pitch_context_container.setLayout(pitch_context_row)
        card.add_row("Pitch Context Model", pitch_context_container, pitch_context_model_tooltip,
                     reset_callback=lambda: self._pitch_context_model.setText(
                         _DEFAULTS["pitch_context_model"]))

        self._pitch_context = _NoScrollComboBox()
        for text, value in _PITCH_CONTEXT_CHOICES:
            self._pitch_context.addItem(text, value)
        self._set_pitch_context(self._config.get("pitch_context"))
        card.add_row("Pitch Context", self._pitch_context,
                     "Only with a Segmentation Model and a Pitch Context Model: move single "
                     "notes by up to two semitones, from the pitch that was sung to the pitch "
                     "a hand-made chart would write. A note sung flat, scooped into or left "
                     "early still is the note of the scale it belongs to; the model judges "
                     "that from the note's pitch frames, the notes around it and the song's "
                     "key. 'Off': the notes keep the sung pitch. 'Balanced' (default): moves "
                     "about one note in eighteen; more notes are exactly on the pitch of a "
                     "hand-made chart, as many as before within one semitone of it. 'Strong': "
                     "moves about one note in nine; the most notes exactly on the charted "
                     "pitch, a few less within one semitone (the tolerance of the games on "
                     "Medium). The singer's own game score drops a little with both, more "
                     "with 'Strong'. A note keeps its octave; freestyle notes are never "
                     "touched, nor the notes the pitch refinement moved to the tone the "
                     "games' pitch detection hears. Without a Segmentation Model or a "
                     "Pitch Context Model, 'Balanced' does nothing; 'Strong' says "
                     "that the model is missing.",
                     reset_callback=lambda: self._set_pitch_context(_DEFAULTS["pitch_context"]))

        self._chart_confidence = ToggleSwitch(
            checked=not self._config.get("disable_chart_confidence", False)
        )
        card.add_toggle_row("Chart Confidence", self._chart_confidence,
                            "Only with a Segmentation Model and a Chart Confidence Model: rate the "
                            "finished chart without any reference. The conversion tells how much "
                            "agreement with a hand-made chart it expects (in percent, with a traffic "
                            "light: red for the charts it expects among the worst fifth) and which "
                            "chart lines are doubtful, by line number and first words. The same is "
                            "written to a small file next to the chart (\"<song> [Confidence].json\"). "
                            "The chart itself is never changed. On by default; without a model the "
                            "conversion says so in one line and goes on.",
                            reset_callback=lambda: self._chart_confidence.setChecked(
                                not _DEFAULTS["disable_chart_confidence"]))
        chart_confidence_model_tooltip = (
            "Trained chart confidence model (.npz) for the Chart Confidence setting above. "
            "No model is shipped: it is trained with tools/train_chart_confidence.py from "
            "charts generated for songs that have a hand-made chart (Train... next to this "
            "field on the Settings page tells how; see docs/chart-confidence.md). Leave "
            "empty to use the file chart_confidence.npz of the Model Repository, if one is set."
        )
        self._chart_confidence_model = QLineEdit()
        self._chart_confidence_model.setPlaceholderText(
            "Optional: trained model file (.npz); empty = from the Model Repository")
        self._chart_confidence_model.setText(self._config.get("chart_confidence_model", ""))
        chart_confidence_row = QHBoxLayout()
        chart_confidence_row.setContentsMargins(0, 0, 0, 0)
        chart_confidence_row.addWidget(self._chart_confidence_model, 1)
        chart_confidence_browse = QPushButton("Browse")
        chart_confidence_browse.setToolTip("Pick a trained chart confidence model file (.npz).")
        chart_confidence_browse.clicked.connect(
            lambda: self._browse_file(self._chart_confidence_model, "Chart confidence model (*.npz)")
        )
        chart_confidence_row.addWidget(chart_confidence_browse)
        self._add_train_button(chart_confidence_row, "chart_confidence")
        chart_confidence_container = QWidget()
        chart_confidence_container.setLayout(chart_confidence_row)
        card.add_row("Chart Confidence Model", chart_confidence_container, chart_confidence_model_tooltip,
                     reset_callback=lambda: self._chart_confidence_model.setText(
                         _DEFAULTS["chart_confidence_model"]))

        self._vocal_gap_fill = ToggleSwitch(
            checked=self._config.get("vocal_gap_fill", False)
        )
        card.add_toggle_row("Vocal Gap Fill", self._vocal_gap_fill,
                           "Detect vocal segments that Whisper couldn't transcribe "
                           "(e.g., ad-libs, melismas, humming) and insert placeholder "
                           "notes marked with '~'. Helps cover the full vocal performance.",
                           reset_callback=lambda: self._vocal_gap_fill.setChecked(
                               _DEFAULTS["vocal_gap_fill"]))

        self._golden_notes = ToggleSwitch(
            checked=self._config.get("golden_notes", False)
        )
        card.add_toggle_row("Golden Notes", self._golden_notes,
                           "Mark 10 held notes per song as golden bonus notes, worth "
                           "double score in-game, like hand-made charts do. Prefers long "
                           "notes the singing stays on pitch with; at most 15% of all "
                           "notes and at most 3 in each tenth of the song. Changes the "
                           "in-game score distribution.",
                           reset_callback=lambda: self._golden_notes.setChecked(
                               _DEFAULTS["golden_notes"]))

        self._keep_numbers = ToggleSwitch(
            checked=self._config.get("keep_numbers", False)
        )
        card.add_toggle_row("Keep Numbers as Digits", self._keep_numbers,
                           "Show numbers as digits (1, 2, 3) instead of words "
                           "(one, two, three). Useful for songs that prominently "
                           "feature counting or number sequences.",
                           reset_callback=lambda: self._keep_numbers.setChecked(
                               _DEFAULTS["keep_numbers"]))

        self._main_layout.addWidget(card)

    # ─── Refinement ────────────────────────────────────────────────────

    def _build_refinement_section(self):
        card = SettingsCard("Refinement (experimental)")

        card.add_info(
            "Re-analyses the vocal audio after initial note generation "
            "to correct pitch values and note timings. This is a second "
            "pass that fixes deviations the initial detection missed."
        )

        self._refine_from_vocal = ToggleSwitch(
            checked=self._config.get("refine_from_vocal", False)
        )
        card.add_toggle_row("Enable Refinement", self._refine_from_vocal,
                           "Run a reverse-scoring refinement pass after note generation.",
                           reset_callback=lambda: self._refine_from_vocal.setChecked(
                               _DEFAULTS.get("refine_from_vocal", False)))

        self._refine_pitch = ToggleSwitch(
            checked=self._config.get("refine_pitch", True)
        )
        card.add_toggle_row("Refine Pitch", self._refine_pitch,
                           "Correct note pitches by comparing against the vocal audio. "
                           "A note keeps its octave; only its pitch class is corrected. "
                           "Notes from a segmentation model keep a well-tracked pitch "
                           "unless a second pitch track confirms the correction. A "
                           "word-based note charted beside the pitch the singing clearly "
                           "stays on takes the sung pitch.",
                           reset_callback=lambda: self._refine_pitch.setChecked(
                               _DEFAULTS.get("refine_pitch", True)))

        self._refine_timing = ToggleSwitch(
            checked=self._config.get("refine_timing", True)
        )
        card.add_toggle_row("Refine Timing", self._refine_timing,
                           "Correct note start/end times using detected audio onsets. "
                           "Skipped for notes from a segmentation model.",
                           reset_callback=lambda: self._refine_timing.setChecked(
                               _DEFAULTS.get("refine_timing", True)))

        self._refine_gap = ToggleSwitch(
            checked=self._config.get("refine_gap", True)
        )
        card.add_toggle_row("Refine GAP", self._refine_gap,
                           "Shift all notes together by up to 70 ms to where the game "
                           "scores them best. Skipped for notes from a segmentation model.",
                           reset_callback=lambda: self._refine_gap.setChecked(
                               _DEFAULTS.get("refine_gap", True)))

        # Hit ratio threshold
        self._refine_hit_ratio = _NoScrollDoubleSpinBox()
        self._refine_hit_ratio.setRange(0.0, 1.0)
        self._refine_hit_ratio.setSingleStep(0.05)
        self._refine_hit_ratio.setDecimals(2)
        self._refine_hit_ratio.setValue(
            self._config.get("refine_hit_ratio", 0.4))
        card.add_row("Hit Ratio Threshold", self._refine_hit_ratio,
                     "Notes scoring below this hit ratio (0.0-1.0) are pitch-corrected by the game engine.",
                     reset_callback=lambda: self._refine_hit_ratio.setValue(
                         _DEFAULTS.get("refine_hit_ratio", 0.4)))

        # Timing threshold
        self._refine_timing_threshold = _NoScrollDoubleSpinBox()
        self._refine_timing_threshold.setRange(5.0, 200.0)
        self._refine_timing_threshold.setSingleStep(5.0)
        self._refine_timing_threshold.setSuffix(" ms")
        self._refine_timing_threshold.setValue(
            self._config.get("refine_timing_threshold", 30.0))
        card.add_row("Timing Threshold", self._refine_timing_threshold,
                     "Milliseconds deviation before correcting note start/end times.",
                     reset_callback=lambda: self._refine_timing_threshold.setValue(
                         _DEFAULTS.get("refine_timing_threshold", 30.0)))

        # ptAKF chart refit — on/off is controlled by "Chart Style" above
        # (singable = off, score = on). These are its advanced sub-settings,
        # only meaningful in the "score" style.
        self._ptakf_refit_min_note_ms = _NoScrollDoubleSpinBox()
        self._ptakf_refit_min_note_ms.setRange(0.0, 500.0)
        self._ptakf_refit_min_note_ms.setSingleStep(10.0)
        self._ptakf_refit_min_note_ms.setSuffix(" ms")
        self._ptakf_refit_min_note_ms.setValue(
            self._config.get("ptakf_refit_min_note_ms", 100.0))
        card.add_row("Refit Min Note Length", self._ptakf_refit_min_note_ms,
                     "Refit notes shorter than this are merged back into a neighbour "
                     "when no beat is lost on Medium (a tone that flutters between two "
                     "semitones becomes one note); a short note that is left is left out, "
                     "but for the first note of a syllable. 0 keeps every note.",
                     reset_callback=lambda: self._ptakf_refit_min_note_ms.setValue(
                         _DEFAULTS.get("ptakf_refit_min_note_ms", 100.0)))

        self._ptakf_refit_fill = ToggleSwitch(
            checked=self._config.get("ptakf_refit_fill", True)
        )
        card.add_toggle_row("Refit Fill Uncharted Vocals", self._ptakf_refit_fill,
                           "Also chart sung regions outside all existing notes "
                           "(ad-libs, vocalises, melisma tails) as \"~\" notes. "
                           "Requires ptAKF Chart Refit.",
                           reset_callback=lambda: self._ptakf_refit_fill.setChecked(
                               _DEFAULTS.get("ptakf_refit_fill", True)))

        self._ptakf_refit_fill_min_ms = _NoScrollDoubleSpinBox()
        self._ptakf_refit_fill_min_ms.setRange(50.0, 2000.0)
        self._ptakf_refit_fill_min_ms.setSingleStep(50.0)
        self._ptakf_refit_fill_min_ms.setSuffix(" ms")
        self._ptakf_refit_fill_min_ms.setValue(
            self._config.get("ptakf_refit_fill_min_ms", 300.0))
        card.add_row("Fill Min Run Length", self._ptakf_refit_fill_min_ms,
                     "Minimum length of an uncharted sung passage before it gets "
                     "fill notes (guards against separation bleed and noise).",
                     reset_callback=lambda: self._ptakf_refit_fill_min_ms.setValue(
                         _DEFAULTS.get("ptakf_refit_fill_min_ms", 300.0)))

        # Toggle sub-settings with main switch
        def _toggle_refine(on):
            self._refine_pitch.setEnabled(on)
            self._refine_timing.setEnabled(on)
            self._refine_gap.setEnabled(on)
            self._refine_hit_ratio.setEnabled(on)
            self._refine_timing_threshold.setEnabled(on)

        self._refine_from_vocal.toggled.connect(_toggle_refine)

        def _toggle_ptakf_refit(refit_on):
            self._ptakf_refit_min_note_ms.setEnabled(refit_on)
            self._ptakf_refit_fill.setEnabled(refit_on)
            self._ptakf_refit_fill_min_ms.setEnabled(
                refit_on and self._ptakf_refit_fill.isChecked())

        def _toggle_ptakf_fill(on):
            self._ptakf_refit_fill_min_ms.setEnabled(
                on and self._chart_style.currentText() == "score")

        self._chart_style.currentTextChanged.connect(
            lambda t: _toggle_ptakf_refit(t == "score"))
        self._ptakf_refit_fill.toggled.connect(_toggle_ptakf_fill)
        _toggle_ptakf_refit(self._chart_style.currentText() == "score")
        _toggle_refine(self._refine_from_vocal.isChecked())

        self._main_layout.addWidget(card)

    # ─── LLM Lyric Correction ────────────────────────────────────────────

    def _build_llm_section(self):
        card = SettingsCard("LLM Lyric Correction")

        self._llm_correct = ToggleSwitch(
            checked=self._config.get("llm_correct", False)
        )
        card.add_toggle_row("Enable LLM Correction", self._llm_correct,
                           "Send transcribed lyrics to a Large Language Model (AI) "
                           "for grammar and spelling correction. "
                           "Requires an LLM provider configured in Settings. "
                           "Models with 32B+ parameters recommended (e.g., Qwen3-32b via Groq).",
                           reset_callback=lambda: self._llm_correct.setChecked(
                               _DEFAULTS["llm_correct"]))

        # Provider selector (populated externally via set_llm_providers).
        # The provider *list* is managed in the "LLM Providers" section further
        # down the Settings page; that section is easy to miss below this long
        # form, so a "Manage..." button jumps straight to it.
        provider_tooltip = (
            "Which LLM service to use for lyric correction. "
            "Use 'Manage...' to add or edit providers (the 'LLM "
            "Providers' section further down this page). "
            "Groq offers free API access with rate limits."
        )
        self._llm_provider = _NoScrollComboBox()
        self._llm_provider.setEnabled(self._llm_correct.isChecked())
        # Qt does not inherit tooltips from parent containers, so the combo
        # needs its own copy — add_row() only sets it on the row container.
        self._llm_provider.setToolTip(provider_tooltip)
        provider_row = QWidget()
        provider_layout = QHBoxLayout(provider_row)
        provider_layout.setContentsMargins(0, 0, 0, 0)
        provider_layout.setSpacing(8)
        provider_layout.addWidget(self._llm_provider, 1)
        self._manage_providers_btn = QPushButton("Manage...")
        self._manage_providers_btn.setToolTip(
            "Jump to the 'LLM Providers' section below to add, edit or "
            "remove providers (URL, API key, model)."
        )
        self._manage_providers_btn.clicked.connect(
            self.manage_providers_requested.emit
        )
        provider_layout.addWidget(self._manage_providers_btn)
        card.add_row("LLM Provider", provider_row, provider_tooltip)

        # Retry settings
        self._llm_retry = ToggleSwitch(
            checked=self._config.get("llm_retry_on_rate_limit", True)
        )
        card.add_toggle_row("Retry on rate limit (429)", self._llm_retry,
                           "Automatically retry when the LLM provider returns "
                           "HTTP 429 (Too Many Requests). Common with free tier APIs like Groq.",
                           reset_callback=lambda: self._llm_retry.setChecked(
                               _DEFAULTS["llm_retry_on_rate_limit"]))

        self._llm_retry_wait = _NoScrollSpinBox()
        self._llm_retry_wait.setRange(5, 300)
        self._llm_retry_wait.setSuffix(" s")
        self._llm_retry_wait.setValue(self._config.get("llm_retry_wait", 60))
        card.add_row("Retry wait time", self._llm_retry_wait,
                     "How many seconds to wait before retrying after a rate limit error.",
                     reset_callback=lambda: self._llm_retry_wait.setValue(
                         _DEFAULTS["llm_retry_wait"]))

        self._llm_retry_max = _NoScrollSpinBox()
        self._llm_retry_max.setRange(1, 10)
        self._llm_retry_max.setValue(self._config.get("llm_retry_max", 3))
        card.add_row("Max retries per chunk", self._llm_retry_max,
                     "Maximum number of retries per text chunk before giving up.",
                     reset_callback=lambda: self._llm_retry_max.setValue(
                         _DEFAULTS["llm_retry_max"]))

        # Enable/disable LLM sub-settings together
        def _toggle_llm(on):
            self._llm_provider.setEnabled(on)
            self._llm_retry.setEnabled(on)
            self._llm_retry_wait.setEnabled(on)
            self._llm_retry_max.setEnabled(on)

        self._llm_correct.toggled_signal.connect(_toggle_llm)
        _toggle_llm(self._llm_correct.isChecked())

        self._main_layout.addWidget(card)

    # ─── Remote Speech-to-Text ───────────────────────────────────────────

    def _build_remote_stt_section(self):
        """Minimal toggle + fields for remote (cloud) speech-to-text.

        Deliberately kept simple (a single flat base URL / model / key set)
        rather than reusing the multi-provider LLM list — remote STT is a
        single-purpose GPU-less fallback, not a multi-provider feature. The
        Model field is an editable combobox with a Fetch button that reuses
        the LLM provider list's ``_ModelFetcher`` to query the provider's
        ``/models`` endpoint, filtered down to speech-to-text models via
        ``filter_stt_models``.
        """
        card = SettingsCard("Remote Speech-to-Text")
        self._remote_stt_help = HelpButton(
            "Remote Speech-to-Text", REMOTE_STT_HELP,
            "What remote speech-to-text does, which provider to choose and how to start.")
        card.add_header_widget(self._remote_stt_help)

        self._remote_stt = ToggleSwitch(
            checked=self._config.get("remote_stt", False)
        )
        card.add_toggle_row("Enable Remote Speech-to-Text", self._remote_stt,
                           "Let a speech-to-text service on the internet write down the sung "
                           "lyrics. Off by default. The "
                           "default provider is the hosted multimodal model: with it chosen under "
                           "Provider, switching this on and entering its API Key is enough (if "
                           "another provider is shown there, choose it). The notes are always "
                           "timed locally. Your audio (the vocal track) leaves this machine when "
                           "the service is asked: not when synced lyrics align at the first "
                           "attempt; the hosted model only when no found lyrics could be "
                           "aligned, the OpenAI-compatible endpoint whenever synced lyrics do "
                           "not align at the first attempt (also when plain lyrics then make the "
                           "notes, or synced lyrics align later after a language correction). "
                           "The ? at the top "
                           "right explains the providers.",
                           reset_callback=lambda: self._remote_stt.setChecked(
                               _DEFAULTS["remote_stt"]))

        self._remote_stt_provider = _NoScrollComboBox()
        for text, value in _REMOTE_STT_PROVIDER_CHOICES:
            self._remote_stt_provider.addItem(text, value)
        self._set_remote_stt_provider(self._config.get("remote_stt_provider"))
        card.add_row("Provider", self._remote_stt_provider,
                     "'Hosted multimodal model' (default): the vocals go to a hosted "
                     "multimodal model (generativelanguage.googleapis.com), which "
                     "heard sung lyrics clearly better than the local transcriber on "
                     "a benchmark. It gives no times, so the local transcription still "
                     "runs and its words place the lines; the model is only asked when "
                     "no found lyrics could be aligned, and its text then replaces the "
                     "local transcription's. It has its own API Key (below, while it is chosen). "
                     "'OpenAI-compatible endpoint': the API Base URL and Model below; it "
                     "replaces the local transcription. Your audio leaves this machine when "
                     "the service is asked.",
                     reset_callback=lambda: self._set_remote_stt_provider(
                         _DEFAULTS["remote_stt_provider"]))

        self._remote_stt_gemini_model = QLineEdit(
            self._config.get("remote_stt_gemini_model", _DEFAULTS["remote_stt_gemini_model"])
        )
        self._remote_stt_gemini_model.setPlaceholderText(_DEFAULTS["remote_stt_gemini_model"])
        card.add_row("Multimodal Model", self._remote_stt_gemini_model,
                     "Model id of the hosted multimodal model (Provider 'Hosted "
                     "multimodal model' only).",
                     reset_callback=lambda: self._remote_stt_gemini_model.setText(
                         _DEFAULTS["remote_stt_gemini_model"]))

        self._remote_stt_api_base_url = QLineEdit(
            self._config.get("remote_stt_api_base_url", _DEFAULTS["remote_stt_api_base_url"])
        )
        card.add_row("API Base URL", self._remote_stt_api_base_url,
                     "OpenAI-compatible base URL of the remote speech-to-text service.",
                     reset_callback=lambda: self._remote_stt_api_base_url.setText(
                         _DEFAULTS["remote_stt_api_base_url"]))

        # One field shows and edits the key of the chosen provider; each
        # provider keeps its own key, so that switching the provider never
        # sends one provider's key to the other's host
        self._remote_stt_keys = {setting: self._config.get(setting, "") or ""
                                 for setting in _REMOTE_STT_KEY_SETTINGS.values()}
        self._remote_stt_key_setting = self._remote_stt_key_setting_of_choice()
        self._remote_stt_api_key = QLineEdit(self._remote_stt_keys[self._remote_stt_key_setting])
        self._remote_stt_api_key.setEchoMode(QLineEdit.EchoMode.Password)
        card.add_row("API Key", self._remote_stt_api_key,
                     "API key of the chosen provider (each provider keeps its own key). "
                     "Stored in the system keyring, never in config.json.")

        self._remote_stt_model = _NoScrollComboBox()
        self._remote_stt_model.setEditable(True)
        self._remote_stt_model.setInsertPolicy(QComboBox.InsertPolicy.NoInsert)
        self._remote_stt_model.lineEdit().setPlaceholderText(
            _DEFAULTS["remote_stt_model"])
        initial_model = self._config.get(
            "remote_stt_model", _DEFAULTS["remote_stt_model"])
        if initial_model:
            self._remote_stt_model.addItem(initial_model)
            self._remote_stt_model.setCurrentText(initial_model)

        model_container = QWidget()
        model_row = QHBoxLayout(model_container)
        model_row.setContentsMargins(0, 0, 0, 0)
        model_row.setSpacing(8)
        model_row.addWidget(self._remote_stt_model, 1)

        self._remote_stt_model_fetch_btn = QPushButton("Fetch")
        self._remote_stt_model_fetch_btn.setToolTip(
            "Fetch available speech-to-text models from the API Base URL above."
        )
        self._remote_stt_model_fetch_btn.clicked.connect(
            self._fetch_remote_stt_models)
        model_row.addWidget(self._remote_stt_model_fetch_btn)

        self._remote_stt_fetching = False

        card.add_row("Model", model_container,
                     "Model name to request from the remote speech-to-text "
                     "service. Use Fetch to list available speech-to-text "
                     "models from the provider (filtered from its full "
                     "model catalog).",
                     reset_callback=lambda: self._remote_stt_model.setCurrentText(
                         _DEFAULTS["remote_stt_model"]))

        self._remote_stt_timeout = _NoScrollSpinBox()
        self._remote_stt_timeout.setRange(1, 3600)
        self._remote_stt_timeout.setSuffix(" s")
        self._remote_stt_timeout.setValue(
            self._config.get("remote_stt_timeout", _DEFAULTS["remote_stt_timeout"]))
        card.add_row("Timeout", self._remote_stt_timeout,
                     "How long to wait for the remote speech-to-text response before "
                     "falling back to local Whisper.",
                     reset_callback=lambda: self._remote_stt_timeout.setValue(
                         _DEFAULTS["remote_stt_timeout"]))

        # Retry settings (mirrors the LLM Lyric Correction retry card)
        self._remote_stt_retry = ToggleSwitch(
            checked=self._config.get("remote_stt_retry_on_rate_limit", True)
        )
        card.add_toggle_row("Retry on rate limit (429)", self._remote_stt_retry,
                           "Automatically retry when the remote speech-to-text "
                           "provider returns HTTP 429 (Too Many Requests), and for the "
                           "hosted multimodal model also 503 (overloaded). Common "
                           "with free tier APIs like Groq.",
                           reset_callback=lambda: self._remote_stt_retry.setChecked(
                               _DEFAULTS["remote_stt_retry_on_rate_limit"]))

        self._remote_stt_retry_wait = _NoScrollSpinBox()
        self._remote_stt_retry_wait.setRange(5, 300)
        self._remote_stt_retry_wait.setSuffix(" s")
        self._remote_stt_retry_wait.setValue(
            self._config.get("remote_stt_retry_wait", 60))
        card.add_row("Retry wait time", self._remote_stt_retry_wait,
                     "How many seconds to wait before retrying after a rate limit error.",
                     reset_callback=lambda: self._remote_stt_retry_wait.setValue(
                         _DEFAULTS["remote_stt_retry_wait"]))

        self._remote_stt_retry_max = _NoScrollSpinBox()
        self._remote_stt_retry_max.setRange(1, 10)
        self._remote_stt_retry_max.setValue(
            self._config.get("remote_stt_retry_max", 3))
        card.add_row("Max retries", self._remote_stt_retry_max,
                     "Maximum number of retries before giving up.",
                     reset_callback=lambda: self._remote_stt_retry_max.setValue(
                         _DEFAULTS["remote_stt_retry_max"]))

        def _toggle_remote_stt(on):
            multimodal = self._remote_stt_provider.currentData() == "gemini"
            self._remote_stt_provider.setEnabled(on)
            self._remote_stt_gemini_model.setEnabled(on and multimodal)
            self._remote_stt_api_base_url.setEnabled(on and not multimodal)
            self._remote_stt_api_key.setEnabled(on)
            self._remote_stt_model.setEnabled(on and not multimodal)
            self._remote_stt_model_fetch_btn.setEnabled(on and not multimodal and not self._remote_stt_fetching)
            self._remote_stt_timeout.setEnabled(on)
            self._remote_stt_retry.setEnabled(on)
            self._remote_stt_retry_wait.setEnabled(on)
            self._remote_stt_retry_max.setEnabled(on)

        self._remote_stt.toggled_signal.connect(_toggle_remote_stt)
        def _provider_changed(_index):
            self._switch_remote_stt_key()
            _toggle_remote_stt(self._remote_stt.isChecked())

        self._remote_stt_provider.currentIndexChanged.connect(_provider_changed)
        _toggle_remote_stt(self._remote_stt.isChecked())

        self._main_layout.addWidget(card)

    def _fetch_remote_stt_models(self):
        """Fetch models from the remote STT provider's API and filter them
        down to speech-to-text-capable models (see ``filter_stt_models``)."""
        url = self._remote_stt_api_base_url.text().strip()
        if not url or self._remote_stt_fetching:
            return

        fetcher = _ModelFetcher(url, self._remote_stt_api_key.text())
        fetcher.finished_raw.connect(self._on_remote_stt_models_fetched)
        fetcher.error.connect(self._on_remote_stt_fetch_error)
        fetcher.done.connect(self._cleanup_remote_stt_fetch)
        if not start_model_fetch(fetcher):
            return  # the application is quitting
        self._remote_stt_fetching = True
        self._remote_stt_model_fetch_btn.setEnabled(False)
        self._remote_stt_model_fetch_btn.setToolTip("Fetching models...")

    def _on_remote_stt_models_fetched(self, raw_models: list[dict]):
        """Populate the model combobox with the filtered speech-to-text models."""
        models = filter_stt_models(raw_models)
        previous = self._remote_stt_model.currentText()
        self._remote_stt_model.clear()
        self._remote_stt_model.addItems(models)

        idx = self._remote_stt_model.findText(previous)
        if idx >= 0:
            self._remote_stt_model.setCurrentIndex(idx)
        elif previous:
            # Keep whatever the user had typed, even if it wasn't fetched.
            self._remote_stt_model.setEditText(previous)

        self._remote_stt_model_fetch_btn.setToolTip(
            f"Fetch available speech-to-text models from the API "
            f"({len(models)} found)"
        )

    def _on_remote_stt_fetch_error(self, error: str):
        logger.warning("Failed to fetch remote speech-to-text models: %s", error)
        self._remote_stt_model_fetch_btn.setToolTip(f"Fetch failed: {error}")

    def _cleanup_remote_stt_fetch(self):
        self._remote_stt_fetching = False
        self._remote_stt_model_fetch_btn.setEnabled(
            self._remote_stt.isChecked() and self._remote_stt_provider.currentData() != "gemini")

    # ─── Scoring ─────────────────────────────────────────────────────────

    def _build_scoring_section(self):
        card = SettingsCard("Scoring")

        scoring_available = _is_package_available("ultrastar-score")
        self._calculate_score = ToggleSwitch(
            checked=self._config.get("calculate_score", True)
            and scoring_available
        )
        card.add_toggle_row("Calculate Score", self._calculate_score,
                           "After conversion, play back the generated notes against the audio "
                           "and calculate a karaoke score. Helps evaluate conversion quality.",
                           reset_callback=lambda: self._calculate_score.setChecked(
                               _DEFAULTS["calculate_score"]))
        if not scoring_available:
            self._calculate_score.setEnabled(False)
            app_dir = Path(__file__).resolve().parent.parent.parent
            import sys
            if sys.platform == "win32":
                cd_cmd = f"cd /D {app_dir}"
            else:
                cd_cmd = f"cd {app_dir}"
            card.add_info(
                "ultrastar-score package not installed. To install:<br>"
                "1. Close UltraSinger<br>"
                f"2. Open a terminal and run:&nbsp; <b>{cd_cmd}</b><br>"
                "3. Run:&nbsp; <b>uv sync --extra scoring</b><br>"
                "4. Restart UltraSinger"
            )

        self._main_layout.addWidget(card)

    # ─── Output ───────────────────────────────────────────────────────────

    def _build_output_section(self):
        card = SettingsCard("Output")

        self._format_version = _NoScrollComboBox()
        self._format_version.addItems(["0.3.0", "1.0.0", "1.1.0", "1.2.0"])
        self._select_text(self._format_version, "format_version")
        card.add_row("Format Version", self._format_version,
                     "UltraStar TXT format version. "
                     "1.2.0 is the latest standard with full metadata support. "
                     "Use older versions only for compatibility with legacy software.",
                     reset_callback=lambda: self._format_version.setCurrentText(
                         _DEFAULTS["format_version"]))

        self._linebreak_timing = _NoScrollComboBox()
        for text, value in _LINEBREAK_TIMING_CHOICES:
            self._linebreak_timing.addItem(text, value)
        self._set_linebreak_timing(self._config.get("linebreak_timing"))
        card.add_row("Line Break Timing", self._linebreak_timing,
                     "When the view changes to the next line; which words make up a "
                     "line does not change. 'YASS style' (default): in a pause of 2 s "
                     "or more the sung line stays 1-2 s after its last note, so you "
                     "can still see how well you hit its notes; in shorter pauses the "
                     "next line appears 2-4 beats before it starts (10 beats after the "
                     "line in pauses of more than 16 beats). 'USDX style': 2 beats after "
                     "the line (1 beat in a pause of 2 beats, at the next line's start "
                     "in shorter pauses). 'After last note': right after the line's last "
                     "note, so the next line is shown as early as possible.",
                     reset_callback=lambda: self._set_linebreak_timing(
                         _DEFAULTS["linebreak_timing"]))

        self._line_splitting = ToggleSwitch(
            checked=not self._config.get("disable_line_splitting", False)
        )
        card.add_toggle_row("Line Splitting", self._line_splitting,
                           "Lines of found lyrics are lines of a lyrics sheet, longer than "
                           "the lines of hand-made charts. Lines are split where the singer "
                           "pauses (0.25 s or more), lines longer than 3 s at their best "
                           "pause, and repeated lines (a chorus) are split alike. Turn off "
                           "to keep the lines as the lyrics or the pauses found give them.",
                           reset_callback=lambda: self._line_splitting.setChecked(
                               not _DEFAULTS["disable_line_splitting"]))

        self._create_plot = ToggleSwitch(
            checked=self._config.get("create_plot", False)
        )
        card.add_toggle_row("Generate Plots", self._create_plot,
                           "Create visual charts showing detected pitches and note timing. "
                           "Useful for debugging conversion quality. "
                           "Saved as PNG images in the output folder.",
                           reset_callback=lambda: self._create_plot.setChecked(
                               _DEFAULTS["create_plot"]))

        self._create_midi = ToggleSwitch(
            checked=self._config.get("create_midi", True)
        )
        card.add_toggle_row("Generate MIDI", self._create_midi,
                           "Export the detected melody as a MIDI file. "
                           "Can be opened in music editors like MuseScore or FL Studio "
                           "for manual fine-tuning.",
                           reset_callback=lambda: self._create_midi.setChecked(
                               _DEFAULTS["create_midi"]))

        self._create_chunks = ToggleSwitch(
            checked=self._config.get("create_audio_chunks", False)
        )
        card.add_toggle_row("Create Audio Chunks", self._create_chunks,
                           "Save each detected note as a separate audio file. "
                           "Useful for debugging which audio segment maps to which note.",
                           reset_callback=lambda: self._create_chunks.setChecked(
                               _DEFAULTS["create_audio_chunks"]))

        self._create_karaoke = ToggleSwitch(
            checked=self._config.get("create_karaoke", True)
        )
        card.add_toggle_row("Create Karaoke File", self._create_karaoke,
                           "Generate an instrumental-only audio file (vocals removed). "
                           "Used as background music during karaoke playback.",
                           reset_callback=lambda: self._create_karaoke.setChecked(
                               _DEFAULTS["create_karaoke"]))

        self._write_metadata_tags = ToggleSwitch(
            checked=self._config.get("write_metadata_tags", True)
        )
        card.add_toggle_row("Write Metadata Tags", self._write_metadata_tags,
                           "Write ID3/Vorbis tags (title, artist, year, genre, cover art) "
                           "to the output audio file. Disable if your karaoke player is "
                           "sensitive to embedded tags.",
                           reset_callback=lambda: self._write_metadata_tags.setChecked(
                               _DEFAULTS["write_metadata_tags"]))

        self._keep_audio_in_video = ToggleSwitch(
            checked=self._config.get("keep_audio_in_video", False)
        )
        card.add_toggle_row("Keep Audio in Video", self._keep_audio_in_video,
                           "Keep the full audio track (vocals + instrumental) embedded "
                           "in the output video file. Makes the video self-contained so "
                           "it can be re-imported into UltraSinger with different settings "
                           "without downloading again. Increases file size.",
                           reset_callback=lambda: self._keep_audio_in_video.setChecked(
                               _DEFAULTS["keep_audio_in_video"]))

        # The download of a video link, kept gentle by default
        self._download_rate_limit = self._limit_combo(
            _DOWNLOAD_RATE_LIMIT_CHOICES, "download_rate_limit")
        card.add_row("Download Rate Limit", self._download_rate_limit,
                     "The highest speed at which the video of a video link is downloaded. "
                     "The video platform can slow down or block a connection that downloads "
                     "a lot, and then also for watching videos on the other devices of your "
                     "network: a limited speed keeps the downloads gentle. 'No limit' "
                     "downloads at full speed.",
                     reset_callback=lambda: self._set_limit(
                         self._download_rate_limit, "download_rate_limit",
                         _DEFAULTS["download_rate_limit"]))

        self._max_video_resolution = self._limit_combo(
            _MAX_VIDEO_RESOLUTION_CHOICES, "max_video_resolution")
        card.add_row("Max Video Resolution", self._max_video_resolution,
                     "The highest resolution of the downloaded video: 1080p is up to "
                     "1920x1080, or 1080x1920 for a portrait video. 4K videos are large "
                     "(often over 100 MB for a song) and take long to download. A soft "
                     "limit: the best format at or below it is taken, else the smallest one "
                     "above, so that no video fails for it. 'No limit' takes the best "
                     "resolution.",
                     reset_callback=lambda: self._set_limit(
                         self._max_video_resolution, "max_video_resolution",
                         _DEFAULTS["max_video_resolution"]))

        self._max_video_fps = self._limit_combo(_MAX_VIDEO_FPS_CHOICES, "max_video_fps")
        card.add_row("Max Video Frame Rate", self._max_video_fps,
                     "The highest frame rate of the downloaded video. The resolution comes "
                     "first: when a video has that resolution only at a higher frame rate, "
                     "that one is taken. 'No limit' takes the highest frame rate.",
                     reset_callback=lambda: self._set_limit(
                         self._max_video_fps, "max_video_fps", _DEFAULTS["max_video_fps"]))

        self._write_settings_info = ToggleSwitch(
            checked=self._config.get("write_settings_info", False)
        )
        card.add_toggle_row("Write Settings Info", self._write_settings_info,
                           "Save a 'ultrasinger_parameter.info' file in the output folder "
                           "documenting all conversion settings used. If scoring is enabled, "
                           "score results are included. Useful for comparing results across "
                           "multiple conversion runs with different settings.",
                           reset_callback=lambda: self._write_settings_info.setChecked(
                               _DEFAULTS["write_settings_info"]))

        self._keep_cache = ToggleSwitch(
            checked=self._config.get("keep_cache", False)
        )
        card.add_toggle_row("Keep Cache", self._keep_cache,
                           "Keep the intermediate files of a conversion (separated audio, "
                           "transcription and pitch data): the cache folder is moved into "
                           "the song folder as 'cache' when the conversion is done, instead "
                           "of being deleted. Useful for inspecting them; uses more disk space.",
                           reset_callback=lambda: self._keep_cache.setChecked(
                               _DEFAULTS["keep_cache"]))

        self._cache_folder = QLineEdit()
        self._cache_folder.setPlaceholderText("Automatic (local app data folder)")
        self._cache_folder.setText(self._config.get("cache_folder", ""))
        card.add_row("Cache Folder",
                     self._path_field(self._cache_folder, "", "Pick the folder for the cache folders.",
                                      folder=True),
                     "Where the intermediate files of a conversion are kept while it runs "
                     "(several hundred MB per song, deleted at the end). Leave empty for a "
                     "folder in your local app data, which no file-sync client watches. "
                     "Choose another local folder, for example on a drive with more free "
                     "space; never a synced folder.",
                     reset_callback=lambda: self._cache_folder.setText(_DEFAULTS["cache_folder"]))

        self._main_layout.addWidget(card)

    # ─── Device / Performance ─────────────────────────────────────────────

    def _build_device_section(self):
        card = SettingsCard("Device / Performance")

        self._force_cpu = ToggleSwitch(
            checked=self._config.get("force_cpu", False)
        )
        card.add_toggle_row("Force CPU Only", self._force_cpu,
                           "Run all processing on the CPU, ignoring any NVIDIA GPU "
                           "(or AMD GPU with the ROCm build on Linux). "
                           "Slower but works on systems without CUDA support. "
                           "Enable this if you get CUDA errors.",
                           reset_callback=lambda: self._force_cpu.setChecked(
                               _DEFAULTS["force_cpu"]))

        self._force_whisper_cpu = ToggleSwitch(
            checked=self._config.get("force_whisper_cpu", False)
        )
        card.add_toggle_row("Force Whisper CPU", self._force_whisper_cpu,
                           "Run only the transcription on CPU while keeping "
                           "other stages (vocal separation, pitch detection) on GPU. "
                           "Whisper transcribes then, as Qwen3-ASR needs the GPU. "
                           "Useful when the transcription alone exceeds your GPU memory.",
                           reset_callback=lambda: self._force_whisper_cpu.setChecked(
                               _DEFAULTS["force_whisper_cpu"]))

        # BPM override
        self._bpm_override = QLineEdit()
        self._bpm_override.setPlaceholderText("Auto-detect")
        bpm_validator = QDoubleValidator(1.0, 500.0, 2, self)
        bpm_validator.setNotation(QDoubleValidator.Notation.StandardNotation)
        # The CLI reads the BPM with a decimal point; in the user's locale the
        # validator would accept a decimal comma (e.g. "120,5" in German).
        c_locale = QLocale.c()
        c_locale.setNumberOptions(QLocale.NumberOption.RejectGroupSeparator)
        bpm_validator.setLocale(c_locale)
        self._bpm_override.setValidator(bpm_validator)
        bpm_val = self._config.get("bpm_override", "")
        if bpm_val:
            self._bpm_override.setText(str(bpm_val))
        card.add_row("BPM Override", self._bpm_override,
                     "Manually set the song's tempo in beats per minute "
                     "(decimals with a point, e.g. 120.5). "
                     "Leave empty to auto-detect the BPM. "
                     "Use this when auto-detection picks the wrong tempo "
                     "(common with very slow or very fast songs).",
                     reset_callback=lambda: self._bpm_override.setText(
                         str(_DEFAULTS["bpm_override"])))

        # Octave shift
        self._octave_shift = QLineEdit()
        self._octave_shift.setPlaceholderText("None")
        self._octave_shift.setValidator(QIntValidator(-10, 10, self))
        oct_val = self._config.get("octave_shift", "")
        if oct_val:
            self._octave_shift.setText(str(oct_val))
        card.add_row("Octave Shift", self._octave_shift,
                     "Shift all detected notes up or down by this many octaves. "
                     "Use +1 if notes appear too low, -1 if too high. "
                     "Leave empty for automatic octave detection.",
                     reset_callback=lambda: self._octave_shift.setText(
                         str(_DEFAULTS["octave_shift"])))

        self._main_layout.addWidget(card)

    # ─── Paths ────────────────────────────────────────────────────────────

    def _build_paths_section(self):
        card = SettingsCard("Paths")

        # MuseScore
        self._musescore_path = QLineEdit()
        self._musescore_path.setPlaceholderText("Optional: Path to MuseScore")
        self._musescore_path.setText(self._config.get("musescore_path", ""))
        card.add_row("MuseScore Path",
                     self._path_field(self._musescore_path, "MuseScore Executable (*)",
                                      "Pick the MuseScore executable."),
                     "Path to the MuseScore executable. "
                     "Used to convert generated MIDI files into sheet music (PDF). "
                     "Leave empty if MuseScore is not installed.")

        # FFmpeg
        self._ffmpeg_path = QLineEdit()
        self._ffmpeg_path.setPlaceholderText("Optional: Custom FFmpeg path")
        self._ffmpeg_path.setText(self._config.get("ffmpeg_path", ""))
        card.add_row("FFmpeg Path",
                     self._path_field(self._ffmpeg_path, "FFmpeg (*)",
                                      "Pick the FFmpeg executable."),
                     "Custom path to FFmpeg. "
                     "FFmpeg handles audio/video format conversion. "
                     "Leave empty to use the system-installed version.")

        self._main_layout.addWidget(card)

    def _path_field(self, line_edit: QLineEdit, filter_text: str, browse_tooltip: str,
                    folder: bool = False) -> QWidget:
        """A path field with a Browse button (for a file, or with ``folder`` a folder), as one row widget."""
        container = QWidget()
        row = QHBoxLayout(container)
        row.setContentsMargins(0, 0, 0, 0)
        row.addWidget(line_edit, 1)
        browse = QPushButton("Browse")
        browse.setToolTip(browse_tooltip)
        if folder:
            browse.clicked.connect(lambda: self._browse_folder(line_edit))
        else:
            browse.clicked.connect(lambda: self._browse_file(line_edit, filter_text))
        row.addWidget(browse)
        return container

    def _browse_file(self, line_edit: QLineEdit, filter_text: str):
        path, _ = QFileDialog.getOpenFileName(self, "Select File", "", filter_text)
        if path:
            line_edit.setText(path)

    def _browse_folder(self, line_edit: QLineEdit):
        path = QFileDialog.getExistingDirectory(self, "Select Folder", line_edit.text())
        if path:
            line_edit.setText(path)

    # ─── LLM Provider API ────────────────────────────────────────────────

    def set_llm_providers(self, providers: list[LLMProvider],
                          selected_id: str = ""):
        """Populate the LLM provider combobox.

        Args:
            providers: Available LLM providers.
            selected_id: ID of the provider to pre-select.  If empty or
                         no longer listed, the default provider is selected.
        """
        self._llm_provider.clear()
        for p in providers:
            label = f"{p.name} ({p.default_model})" if p.name else p.default_model
            self._llm_provider.addItem(label, userData=p.id)
        index = self._llm_provider.findData(selected_id) if selected_id else -1
        if index < 0:
            index = next((i for i, p in enumerate(providers) if p.is_default), 0)
        if self._llm_provider.count() > 0:
            self._llm_provider.setCurrentIndex(index)

    def get_selected_provider_id(self) -> str:
        """Return the ID of the currently selected LLM provider."""
        return self._llm_provider.currentData() or ""

    # ─── Validation ──────────────────────────────────────────────────────

    def _validate_align_model(self):
        """Validate the custom alignment model ID against HuggingFace.

        Runs a lightweight HEAD request to the HuggingFace API on
        editingFinished.  Clears the field border on success or adds
        a red border + tooltip on failure.
        """
        model_id = self._align_model.text().strip()
        if not model_id:
            self._align_model.setStyleSheet("")
            self._align_model.setToolTip("")
            return

        # Quick format check: must be "owner/model"
        if "/" not in model_id or model_id.count("/") != 1:
            self._align_model.setStyleSheet("border: 1px solid #ef5350;")
            self._align_model.setToolTip(
                "Invalid format. Expected 'owner/model' "
                "(e.g., 'gigant/romanian-wav2vec2')."
            )
            return

        # Non-blocking HuggingFace API check
        import threading

        def _check():
            try:
                import urllib.request
                import urllib.parse
                url = f"https://huggingface.co/api/models/{model_id}"
                # SSRF guard: ensure the final URL still uses https
                if not urllib.parse.urlparse(url).scheme == "https":
                    raise ValueError("URL scheme must be https")
                req = urllib.request.Request(url, method="HEAD")
                req.add_header("User-Agent", "UltraSinger")
                with urllib.request.urlopen(req, timeout=5) as resp:
                    exists = resp.status == 200
            except Exception:
                exists = False

            # Schedule UI update on main thread
            from PySide6.QtCore import QMetaObject, Q_ARG
            if exists:
                QMetaObject.invokeMethod(
                    self._align_model, "setStyleSheet",
                    Qt.ConnectionType.QueuedConnection,
                    Q_ARG(str, "border: 1px solid #4caf50;"),
                )
                QMetaObject.invokeMethod(
                    self._align_model, "setToolTip",
                    Qt.ConnectionType.QueuedConnection,
                    Q_ARG(str, f"Model found on HuggingFace: {model_id}"),
                )
            else:
                QMetaObject.invokeMethod(
                    self._align_model, "setStyleSheet",
                    Qt.ConnectionType.QueuedConnection,
                    Q_ARG(str, "border: 1px solid #ef5350;"),
                )
                QMetaObject.invokeMethod(
                    self._align_model, "setToolTip",
                    Qt.ConnectionType.QueuedConnection,
                    Q_ARG(str, f"Model not found on HuggingFace: {model_id}"),
                )

        threading.Thread(target=_check, daemon=True).start()

    # ─── Public API ───────────────────────────────────────────────────────

    def set_read_only(self) -> None:
        """Disable every input of the form, but not the help buttons: a form shown
        read-only (the settings a conversion used) can still explain its settings."""
        from PySide6.QtWidgets import QAbstractButton, QAbstractSlider, QAbstractSpinBox, QTextEdit
        inputs = (QAbstractButton, QLineEdit, QComboBox, QAbstractSpinBox, QPlainTextEdit, QTextEdit,
                  QAbstractSlider)
        for widget in self.findChildren(QWidget):
            if isinstance(widget, inputs) and not isinstance(widget, HelpButton):
                widget.setEnabled(False)

    # ─── Note models ──────────────────────────────────────────────────────

    def _build_note_models_section(self):
        from modules.note_models import entry

        card = SettingsCard("Note Models")
        self._note_model = _NoScrollComboBox()
        for value in note_model_choice.NOTE_MODEL_CHOICES:
            self._note_model.addItem(_NOTE_MODEL_TEXTS[value], value)
        self._set_note_model(self._config.get("note_model"))
        card.add_row(
            "Notes From", self._note_model,
            "Which model finds the notes in the separated vocal. 'Automatic' (default) takes your own "
            "Segmentation Model file, else the model of the Model Repository, else SheetSage2 once it is "
            "downloaded, else none: the notes made without a model, from the word timing (or with "
            "'Pitch-Based Notes', from the pitch). Another choice wins over that order; "
            "when it is not set or not downloaded, the conversion says so and goes on as with 'Automatic'. "
            "When a model that is set cannot be loaded, the conversion keeps the notes it has. "
            "SheetSage2 is a third-party model that writes down the melody of the whole song; a model "
            "trained on your own library finds the note starts better.",
            reset_callback=lambda: self._set_note_model(_DEFAULTS["note_model"]))
        self._second_pitch = ToggleSwitch(checked=not self._config.get("disable_second_pitch", False))
        card.add_toggle_row(
            "Second Opinion on Pitch", self._second_pitch,
            "Only with a segmentation model (your file or the repository's) and SheetSage2 downloaded: "
            "SheetSage2 writes down the melody as well, and each note takes the pitch it has there, in the "
            "octave the note already has. In our tests on 100 songs, 80 % of the charted time was exactly on "
            "the pitch of the hand-made chart, without it 71 %. When the two melodies disagree for most "
            "of the song, nothing is changed. Costs about half a minute per song on a GPU with 4 GB of free "
            "memory, one to two minutes on a CPU. Without SheetSage2 the switch does nothing.",
            reset_callback=lambda: self._second_pitch.setChecked(not _DEFAULTS["disable_second_pitch"]))
        self._note_model_state = QLabel()
        self._note_model_state.setObjectName("caption")
        self._note_model_state.setWordWrap(True)
        if self._allow_training:
            row = QHBoxLayout()
            row.setContentsMargins(0, 0, 0, 0)
            row.addWidget(self._note_model_state, 1)
            manage = QPushButton("Manage...")
            manage.clicked.connect(self.note_models_requested.emit)
            row.addWidget(manage)
            container = QWidget()
            container.setLayout(row)
            card.add_row(
                entry.TITLE, container,
                f"Download {entry.TITLE} ({entry.size_text(entry.TOTAL_BYTES)}), see its licence and authors, "
                f"or delete it. Nothing is downloaded before you agree to the licence, and a conversion never "
                f"downloads it.")
        self.refresh_note_models()
        self._main_layout.addWidget(card)

    def _set_note_model(self, value) -> None:
        # (a value the setting does not offer shows as the default, as the conversion takes it)
        index = self._note_model.findData(value or _DEFAULTS["note_model"])
        self._note_model.setCurrentIndex(index if index >= 0 else 0)

    def refresh_note_models(self) -> None:
        """Show whether the downloadable note model can be used."""
        from modules.note_models import store

        now = store.state()
        self._note_model_state.setText({
            store.MISSING: "Not downloaded",
            store.UNFINISHED: "The download is not finished",
            store.NO_CONSENT: "Downloaded, but the licence is not accepted",
            store.READY: "Downloaded and ready",
        }[now])
        index = self._note_model.findData(note_model_choice.DOWNLOADED)
        ready = now == store.READY
        self._note_model.setItemText(index, "SheetSage2" if ready else "SheetSage2 (not downloaded)"
                                     if now == store.MISSING else "SheetSage2 (not ready)")
        self._note_model.model().item(index).setEnabled(ready)

    def set_segmentation_model(self, path: str):
        """Set the Segmentation Model file (e.g. after training one)."""
        self._segmentation_model.setText(path or "")

    def set_pitch_context_model(self, path: str):
        """Set the Pitch Context Model file (e.g. after training one)."""
        self._pitch_context_model.setText(path or "")

    def set_singing_aligner_model(self, path: str):
        """Set the folder of the Singing Aligner Models (e.g. after training one)."""
        self._singing_aligner_model.setText(path or "")

    # The tooltip of each "Train..." button while nothing of its kind is trained
    _TRAIN_TOOLTIPS = {
        "segmentation": "Train a segmentation model on your own UltraStar song library. The "
                        "finished model is set as Segmentation Model automatically.",
        "pitch_context": "Train a pitch context model from the examples a segmentation model "
                         "training has extracted to its work folder. The finished model is set "
                         "as Pitch Context Model automatically.",
        "singing_aligner": "Train a word alignment model for singing from the songs a segmentation "
                           "model training has extracted to its work folder. The folder of the "
                           "finished model is set here automatically, unless that would "
                           "change the model of another language. A model that is already there "
                           "is only replaced by a better one.",
        "chart_confidence": "How a chart confidence model is trained, and why the app has no "
                            "training for it.",
    }

    def _add_train_button(self, row: QHBoxLayout, kind: str) -> None:
        """Add the "Train..." button of ``kind`` to ``row`` (only on the Settings page)."""
        if not self._allow_training:
            return
        button = QPushButton("Train...")
        button.clicked.connect(lambda: self.training_requested.emit(kind))
        row.addWidget(button)
        self._train_buttons[kind] = button
        self.set_training_running(kind, False)

    def train_button(self, kind: str) -> QPushButton | None:
        """The "Train..." button of ``kind``, or ``None`` (not on the Settings page)."""
        return self._train_buttons.get(kind)

    def set_training_running(self, kind: str, running: bool):
        """Show on the Train button of ``kind`` whether a training of that kind is running."""
        button = self._train_buttons.get(kind)
        if button is None:
            return
        if running:
            button.setText("Training...")
            button.setToolTip(
                "A model is being trained. Click to show its progress; "
                "the finished model is set in the settings automatically.")
        else:
            button.setText("Train...")
            button.setToolTip(self._TRAIN_TOOLTIPS[kind])

    def _select_text(self, combo: QComboBox, key: str, value=None, *, default=None) -> None:
        """Select the configured value of ``key`` (or ``value``) in ``combo``.

        A value the combo does not offer, e.g. from a hand-edited config,
        selects the default rather than the first entry.
        """
        if value is None:
            value = self._config.get(key, _DEFAULTS[key])
        if default is None:
            default = _DEFAULTS[key]
        if combo.findText(str(value)) < 0:
            logger.warning("Unknown value %r for the setting '%s', using %r", value, key, default)
            value = default
        combo.setCurrentText(str(value))

    def _limit_combo(self, choices, key: str) -> QComboBox:
        """A combo of the download limit ``key``: its ``choices`` (shown text,
        value), with the configured value selected."""
        combo = _NoScrollComboBox()
        for text, value in choices:
            combo.addItem(text, value)
        # A value that is no limit (e.g. -1) shows the default, which the conversion gets too
        self._set_limit(combo, key, limit_setting(self._config, key))
        return combo

    def _set_limit(self, combo: QComboBox, key: str, value: int) -> None:
        """Select the download limit ``value`` in its ``combo``. A value that is
        none of the choices, e.g. of a hand-edited config or a queue file, is
        added to them: it is shown as the conversion uses it."""
        index = combo.findData(value)
        if index < 0:
            # Before the first larger choice, or before "No limit" (0), the last
            index = next((i for i in range(combo.count())
                          if not combo.itemData(i) or combo.itemData(i) > value), combo.count())
            combo.insertItem(index, f"{value}{_LIMIT_UNITS[key]}", value)
        combo.setCurrentIndex(index)

    def _set_transcriber(self, value) -> None:
        index = self._transcriber.findData(value)
        self._transcriber.setCurrentIndex(index if index >= 0 else 0)

    def _set_linebreak_timing(self, value) -> None:
        index = self._linebreak_timing.findData(value)
        self._linebreak_timing.setCurrentIndex(index if index >= 0 else 0)

    def _set_octave_consistency(self, value) -> None:
        self._octave_consistency.setCurrentIndex(
            self._octave_consistency.findData(octave_consistency_choice(value)))

    def _remote_stt_key_setting_of_choice(self) -> str:
        """The setting of the key of the provider chosen in the dropdown."""
        return _REMOTE_STT_KEY_SETTINGS.get(self._remote_stt_provider.currentData(), "remote_stt_api_key")

    def _switch_remote_stt_key(self) -> None:
        """Keep the key in the field for its provider and show the key of the
        provider now chosen."""
        setting = self._remote_stt_key_setting_of_choice()
        if setting == self._remote_stt_key_setting:
            return
        self._remote_stt_keys[self._remote_stt_key_setting] = self._remote_stt_api_key.text()
        self._remote_stt_key_setting = setting
        self._remote_stt_api_key.setText(self._remote_stt_keys[setting])

    def _set_remote_stt_provider(self, value) -> None:
        # A value the setting does not offer (e.g. from a hand-edited config) shows the
        # default, which a conversion uses for it as well (remote_stt_provider_choice)
        self._remote_stt_provider.setCurrentIndex(
            self._remote_stt_provider.findData(remote_stt_provider_choice(value)))

    def _set_pitch_context(self, value) -> None:
        # A value the setting does not offer (e.g. from a hand-edited config) shows as Off,
        # none as the default, as the conversion takes them (UltraSingerRunner)
        index = self._pitch_context.findData(value or _DEFAULTS["pitch_context"])
        self._pitch_context.setCurrentIndex(index if index >= 0 else 0)

    def _load_lyrics_file(self):
        """Put the text of a lyrics file into the field of the song's own lyrics."""
        path, _ = QFileDialog.getOpenFileName(
            self, "Lyrics of this song", "", "Lyrics (*.lrc *.txt);;All files (*)")
        if not path or self._lyrics_text is None:
            return
        try:
            self._lyrics_text.setPlainText(read_lyrics_text(path))
        except OSError as error:
            logger.warning("Lyrics file not loaded: %s", error)

    def _open_lyrics_sources_folder(self):
        folder = lyrics_sources_folder()
        try:
            folder.mkdir(parents=True, exist_ok=True)
        except OSError as error:
            logger.warning("Lyrics sources folder not made: %s", error)
            return
        QDesktopServices.openUrl(QUrl.fromLocalFile(str(folder)))

    def _remote_stt_key_values(self) -> dict:
        """The key of each remote speech-to-text provider (the field holds the chosen one's)."""
        self._remote_stt_keys[self._remote_stt_key_setting] = self._remote_stt_api_key.text()
        return dict(self._remote_stt_keys)

    def collect_config(self) -> dict:
        """Collect all conversion settings into a config dictionary."""
        return {
            # (the lyrics of one song: only its own settings have the field)
            "lyrics_text": (self._lyrics_text.toPlainText().strip() if self._lyrics_text is not None
                            else self._config.get("lyrics_text") or ""),
            # (the note after the title of one song: only its own settings have the field)
            "title_note": (clean_title_note(self._title_note.text()) if self._title_note is not None
                           else self._config.get("title_note") or ""),
            "whisper_model": self._whisper_model.currentText(),
            "whisper_batch_size": self._whisper_batch_size.value(),
            "whisper_compute_type": "" if self._whisper_compute.currentText() == "auto"
                                     else self._whisper_compute.currentText(),
            "whisper_align_model": self._align_model.text(),
            "disable_singing_aligner": not self._singing_aligner.isChecked(),
            "singing_aligner_model": self._singing_aligner_model.text().strip(),
            "vad_onset": self._vad_onset.value(),
            "vad_offset": self._vad_offset.value(),
            "no_speech_threshold": self._no_speech_threshold.value(),
            "pitcher": self._pitcher.currentText(),
            "separator_backend": self._separator_backend.currentText(),
            "audio_separator_model": self._audio_separator_model.currentText(),
            "demucs_model": self._demucs_model.currentText(),
            "language_mode": "manual" if self._lang_manual.isChecked() else "auto",
            "language": self._language_combo.currentText(),
            "chart_style": self._chart_style.currentText(),
            "hyphenation": self._hyphenation.isChecked(),
            "disable_separation": not self._separation.isChecked(),
            "disable_quantization": not self._quantize.isChecked(),
            "disable_vocal_center": not self._vocal_center.isChecked(),
            "octave_snap": self._octave_snap.isChecked(),
            "octave_consistency": self._octave_consistency.currentData(),
            "disable_onset_correction": not self._onset_correction.isChecked(),
            "disable_phoneme_word_starts": not self._phoneme_word_starts.isChecked(),
            "disable_heard_word_starts": not self._heard_word_starts.isChecked(),
            "disable_notes_without_lyrics": not self._notes_without_lyrics.isChecked(),
            "disable_held_note_joining": not self._held_note_joining.isChecked(),
            "disable_denoise_track_noise": not self._denoise.isChecked(),
            "denoise_nr": self._denoise_nr.value(),
            "denoise_nf": self._denoise_nf.value(),
            "syllable_split": self._syllable_split.isChecked(),
            "vocal_gap_fill": self._vocal_gap_fill.isChecked(),
            "golden_notes": self._golden_notes.isChecked(),
            "vocal_runs_as_notes": self._vocal_runs_as_notes.isChecked(),
            "vocal_runs_threshold": self._vocal_runs_threshold.value(),
            "pitch_change_split": self._pitch_change_split.isChecked(),
            "pitch_notes": self._pitch_notes.isChecked(),
            "note_model": self._note_model.currentData(),
            "disable_second_pitch": not self._second_pitch.isChecked(),
            "segmentation_model": self._segmentation_model.text().strip(),
            "segmentation_model_repo": self._segmentation_model_repo.text().strip(),
            "segmentation_model_token": self._segmentation_model_token.text().strip(),
            "repository_plugins": self._repository_plugins.isChecked(),
            "lead_vocal_pitch": self._lead_vocal_pitch.isChecked(),
            "pitch_context": self._pitch_context.currentData(),
            "pitch_context_model": self._pitch_context_model.text().strip(),
            "disable_chart_confidence": not self._chart_confidence.isChecked(),
            "chart_confidence_model": self._chart_confidence_model.text().strip(),
            "keep_numbers": self._keep_numbers.isChecked(),
            "disable_lyrics_lookup": not self._lyrics_lookup.isChecked(),
            "disable_reference_lyrics": not self._reference_lyrics.isChecked(),
            "disable_synced_lyrics_check": not self._synced_lyrics_check.isChecked(),
            "freestyle_detection": self._freestyle_detection.isChecked(),
            "unpitched_as_rap": self._unpitched_as_rap.isChecked(),
            "llm_correct": self._llm_correct.isChecked(),
            "llm_provider_id": self.get_selected_provider_id(),
            "llm_retry_on_rate_limit": self._llm_retry.isChecked(),
            "llm_retry_wait": self._llm_retry_wait.value(),
            "llm_retry_max": self._llm_retry_max.value(),
            "remote_stt": self._remote_stt.isChecked(),
            "remote_stt_provider": self._remote_stt_provider.currentData(),
            "remote_stt_gemini_model": self._remote_stt_gemini_model.text().strip(),
            "remote_stt_api_base_url": self._remote_stt_api_base_url.text(),
            **self._remote_stt_key_values(),
            "remote_stt_model": self._remote_stt_model.currentText(),
            "remote_stt_timeout": self._remote_stt_timeout.value(),
            "remote_stt_retry_on_rate_limit": self._remote_stt_retry.isChecked(),
            "remote_stt_retry_wait": self._remote_stt_retry_wait.value(),
            "remote_stt_retry_max": self._remote_stt_retry_max.value(),
            "calculate_score": self._calculate_score.isChecked(),
            "format_version": self._format_version.currentText(),
            "linebreak_timing": self._linebreak_timing.currentData(),
            "disable_line_splitting": not self._line_splitting.isChecked(),
            "transcriber": self._transcriber.currentData(),
            "create_plot": self._create_plot.isChecked(),
            "create_midi": self._create_midi.isChecked(),
            "create_audio_chunks": self._create_chunks.isChecked(),
            "create_karaoke": self._create_karaoke.isChecked(),
            "write_metadata_tags": self._write_metadata_tags.isChecked(),
            "keep_audio_in_video": self._keep_audio_in_video.isChecked(),
            "download_rate_limit": self._download_rate_limit.currentData(),
            "max_video_resolution": self._max_video_resolution.currentData(),
            "max_video_fps": self._max_video_fps.currentData(),
            "write_settings_info": self._write_settings_info.isChecked(),
            "keep_cache": self._keep_cache.isChecked(),
            "cache_folder": self._cache_folder.text().strip(),
            "force_cpu": self._force_cpu.isChecked(),
            "force_whisper_cpu": self._force_whisper_cpu.isChecked(),
            "bpm_override": self._bpm_override.text(),
            "octave_shift": self._octave_shift.text(),
            "musescore_path": self._musescore_path.text(),
            "ffmpeg_path": self._ffmpeg_path.text(),
            "refine_from_vocal": self._refine_from_vocal.isChecked(),
            "refine_pitch": self._refine_pitch.isChecked(),
            "refine_timing": self._refine_timing.isChecked(),
            "refine_gap": self._refine_gap.isChecked(),
            "refine_hit_ratio": self._refine_hit_ratio.value(),
            "refine_timing_threshold": self._refine_timing_threshold.value(),
            "ptakf_refit_min_note_ms": self._ptakf_refit_min_note_ms.value(),
            "ptakf_refit_fill": self._ptakf_refit_fill.isChecked(),
            "ptakf_refit_fill_min_ms": self._ptakf_refit_fill_min_ms.value(),
        }
