"""Training windows: train models on the user's own song library.

Each model has its own window, opened with "Train..." next to its setting:

- Segmentation Model: "Start Training" runs ``tools/train_segmentation.py
  extract`` and then ``train`` in a background process and sets the finished
  model as Segmentation Model in the settings.
- Pitch Context Model: "Train Pitch Context Model" runs
  ``tools/train_pitch_context.py`` on the examples a segmentation training has
  extracted to its work folder and sets the finished model as Pitch Context
  Model.
- Singing Aligner Models: "Train Singing Aligner" runs
  ``tools/train_singing_aligner.py`` on the songs of such a work folder for one
  language and sets the folder of the finished model in the settings.

All show progress and the log; one training runs at a time
(``TrainingWindows``). "Train..." next to the Chart Confidence Model only
explains how that model is trained (``ChartConfidenceTrainingInfo``): the app
cannot make its training data.
"""

from __future__ import annotations

import json
import logging
import os
import re
import shlex
import subprocess
import sys
import threading
from pathlib import Path

from PySide6.QtCore import QObject, Qt, QThread, Signal
from PySide6.QtWidgets import (
    QComboBox,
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

from .ultrasinger_runner import ConversionWorker, _build_command, _find_project_root, child_env
from .widgets.log_viewer import LogViewer
from .widgets.settings_card import SettingsCard

logger = logging.getLogger(__name__)

_IS_WINDOWS = sys.platform == "win32"
_EXTRACT_RE = re.compile(r"^\[(\d+)/(\d+)\]")
_EPOCH_RE = re.compile(r"\bepoch (\d+)/(\d+)\b")
_STEP_RE = re.compile(r"^step (\d+)/(\d+)\b")
_OUTPUT_RE = re.compile(r"\boutput (\d+)/(\d+) trained\b")
# The two passes of the pitch context training: on most songs to measure the model, then on all
_MEASURE_RE = re.compile(r"^measuring: training on \d+ songs")
_FINAL_RE = re.compile(r"^training on all \d+ songs")

# What a run trains
SEGMENTATION = "segmentation"
PITCH_CONTEXT = "pitch_context"
SINGING_ALIGNER = "singing_aligner"
# Exit code of tools/train_singing_aligner.py: the model already in place is better and was kept
ALIGNER_KEPT = 3

# The languages of a singing aligner model (those of tools/train_singing_aligner.py)
ALIGNER_LANGUAGES = (("English", "en"), ("German", "de"), ("French", "fr"), ("Spanish", "es"), ("Italian", "it"))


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


def build_singing_aligner_commands(project_root: Path, workdir: str, language: str, folder: str,
                                   exclude_ids: list[str] | None = None) -> list[list[str]]:
    """The tool invocation that trains the singing aligner model of ``language`` on the
    songs of ``workdir`` and writes it to ``folder`` (as the file the conversion looks for:
    the tool would take a folder named ``*.npz`` for the file)."""
    tool = str(Path(project_root) / "tools" / "train_singing_aligner.py")
    command = _build_command(Path(project_root))[:-1] + [
        tool, workdir, "--language", language,
        "--out", os.path.join(folder, f"singing_aligner_{language}.npz")]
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
    begin with "measure" and "final" (``0, 0``); "extract" (vocals) and "steps"
    of the singing aligner."""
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
    m = _STEP_RE.match(stripped)
    if m:
        return "steps", int(m.group(1)), int(m.group(2))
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
        return ("The work folder holds no extracted training data yet. Run Start Training once in "
                "the window of Train... next to the Segmentation Model (the extraction can be "
                "stopped once the songs are extracted).")
    root = Path(project_root).resolve()
    try:
        Path(model_out).resolve().relative_to(root)
    except ValueError:
        return None
    return "The model file must be outside the UltraSinger folder (it holds data derived from your library)."


def validate_singing_aligner_inputs(workdir: str, folder: str, project_root: Path) -> str | None:
    """Error message for invalid inputs of the singing aligner training, or ``None``."""
    if not workdir or not os.path.isdir(workdir):
        return "Choose the work folder of a segmentation model training."
    if not (Path(workdir) / "songs.json").is_file() or not has_training_data(workdir):
        return ("The work folder holds no extracted songs yet. Run Start Training once in the window "
                "of Train... next to the Segmentation Model (the extraction can be stopped once the "
                "songs are extracted).")
    if not folder:
        return "Choose the folder to save the model in."
    if os.path.isfile(folder):
        return "The model folder is a file: choose a folder."
    root = Path(project_root).resolve()
    for label, path in (("work folder", workdir), ("model folder", folder)):
        if Path(path).resolve().is_relative_to(root):
            return f"The {label} must be outside the UltraSinger folder (it holds data derived from your library)."
    return None


def _state_of_file(path: str) -> tuple | None:
    """What tells a file from the one that replaced it; None when there is none."""
    try:
        found = os.stat(path)
    except OSError:
        return None
    return found.st_mtime_ns, found.st_size, found.st_ino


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
            env = child_env(Path(self._cwd))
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
            if self._cancelled and not (exit_code in (0, ALIGNER_KEPT) and cmd is self._commands[-1]):
                exit_code = -2  # (a stop that came after the last command had done its work stops nothing)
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
    """Window with inputs, progress and log for training one kind of model:
    ``SEGMENTATION`` (extraction and training of a segmentation model),
    ``PITCH_CONTEXT`` (a pitch context model from the extracted examples of a
    segmentation training) or ``SINGING_ALIGNER`` (a word alignment model for one
    language from the songs of a segmentation training). It shows only the inputs and buttons of its kind.

    Not modal: a training runs for a long time and the main window stays usable.
    Closing the window only hides it; a running training continues, and the
    finished model is handed to the settings through ``model_ready``,
    ``pitch_context_model_ready`` or ``singing_aligner_model_ready``. One training runs at a time: while the window
    of the other kind trains, ``set_blocked`` keeps this one from starting.

    The inputs are written to the settings (``config``) as they are typed, so the
    window of the other kind, which shares the Work Folder and Exclude Songs,
    shows the same values (``refresh_from_config`` when it is shown).
    """

    model_ready = Signal(str)  # path of a segmentation model that has just been trained
    pitch_context_model_ready = Signal(str)  # path of a pitch context model that has just been trained
    singing_aligner_model_ready = Signal(str)  # path of a singing aligner model that has just been trained
    singing_aligner_model_kept = Signal(str)  # path of an existing one that is better than the one trained
    running_changed = Signal(bool)
    ended = Signal(str)  # status message when a training run has ended
    value_edited = Signal(str)  # config key of an input the user has just changed

    def __init__(self, config: dict, parent=None, kind: str = SEGMENTATION):
        super().__init__(parent)
        if kind not in _WINDOW_TITLES:
            raise ValueError(f"unknown kind of training: {kind}")
        self._kind = kind  # what this window trains
        self.setWindowTitle(_WINDOW_TITLES[kind])
        self.setModal(False)
        if kind == SEGMENTATION:
            self.setMinimumSize(760, 600)
            self.resize(900, 780)
        else:
            self.setMinimumSize(720, 520)
            self.resize(860, 660)
        self._config = config
        self._thread: QThread | None = None
        self._worker: TrainingWorker | None = None
        self._model_in_training = ""
        self._model_before: tuple | None = None  # what the file was when the training started
        self._last_line = ""  # the last output line of the current run (shown when it fails)
        self._phase = ""  # the pass of a pitch context training ("Measuring", "Final model")
        self._blocked = ""  # why this window cannot start now (the other kind trains), or ""
        self._project_root = _find_project_root()
        self._input_rows: list[QWidget] = []
        self._fields: dict[str, QLineEdit] = {}  # config key -> path field
        self._refreshing = False  # the fields are set from the settings (no edit of the user)
        # Widgets of the other kind are not built: these stay None
        self._library: QLineEdit | None = None
        self._model_out: QLineEdit | None = None
        self._epochs: QSpinBox | None = None
        self._start: QPushButton | None = None
        self._pitch_model_out: QLineEdit | None = None
        self._start_pitch: QPushButton | None = None
        self._language: QComboBox | None = None
        self._start_aligner: QPushButton | None = None

        layout = QVBoxLayout(self)
        if kind == SEGMENTATION:
            self._build_segmentation_card(layout)
        elif kind == PITCH_CONTEXT:
            self._build_pitch_context_card(layout)
        else:
            self._build_singing_aligner_card(layout)

        buttons = QHBoxLayout()
        if kind == SEGMENTATION:
            self._start = QPushButton("Start Training")
            self._start.setToolTip("Extract the training data from the song library (an interrupted "
                                   "extraction continues), then train the model and save it as Model File.")
            self._start.clicked.connect(self._on_start)
            buttons.addWidget(self._start)
        elif kind == SINGING_ALIGNER:
            self._start_aligner = QPushButton("Train Singing Aligner")
            self._start_aligner.setToolTip("Separate the vocals of the songs in the chosen language (those "
                                           "of an earlier run are used again), train the model and save it "
                                           "in the Model Folder.")
            self._start_aligner.clicked.connect(self._on_start_singing_aligner)
            buttons.addWidget(self._start_aligner)
        else:
            self._start_pitch = QPushButton("Train Pitch Context Model")
            self._start_pitch.setToolTip("Train a pitch context model on the extracted training data "
                                         "of the Work Folder and save it as its Model File.")
            self._start_pitch.clicked.connect(self._on_start_pitch_context)
            buttons.addWidget(self._start_pitch)
        self._stop = QPushButton("Stop Training")
        if kind == SEGMENTATION:
            self._stop.setToolTip("Stop the extraction or training. Starting again continues the "
                                  "extraction where it stopped; the training itself starts over.")
        elif kind == SINGING_ALIGNER:
            self._stop.setToolTip("Stop the training. Starting again uses the vocals that are already "
                                  "separated; the training itself starts over.")
        else:
            self._stop.setToolTip("Stop the training of the pitch context model. Starting again "
                                  "trains it from the start.")
        self._stop.setEnabled(False)
        self._stop.clicked.connect(self._on_stop)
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

    def _build_segmentation_card(self, layout):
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
            "The extracted examples in the work folder are also what a pitch context model is "
            "trained from (Train... next to the Pitch Context Model). "
            "You can close this window while the training runs; it continues in the background, "
            "and the finished model is set as Segmentation Model in the settings."
        )
        self._library = self._path_row(
            card, "Song Library", "training_library", folder=True,
            tooltip="Folder with your UltraStar songs (searched recursively). Hand-made "
                    "solo charts with at least 100 notes and their audio are used; charts that "
                    "UltraSinger made are skipped.",
            browse_tooltip="Pick the folder with your UltraStar songs.")
        self._path_row(
            card, "Work Folder", "training_workdir", folder=True,
            tooltip="Where the extracted training data is stored (several GB for 1000 songs), "
                    "outside the UltraSinger folder. An interrupted extraction continues here. "
                    "The pitch context model is trained from the same folder.",
            browse_tooltip="Pick a folder for the extracted training data.")
        self._exclude_row(card)
        self._model_out = self._path_row(
            card, "Model File", "training_model", folder=False, save=True,
            file_filter="Segmentation model (*.pt)",
            tooltip="Where the trained model is written, outside the UltraSinger folder. When the "
                    "training has finished, this file is set as Segmentation Model in the settings.",
            browse_tooltip="Choose where to save the trained model.")
        self._epochs = QSpinBox()
        self._epochs.setRange(1, 200)
        self._epochs.setValue(int(self._config.get("training_epochs", 30)))
        self._epochs.valueChanged.connect(self._on_epochs_edited)
        card.add_row("Epochs", self._epochs, "Training passes over the extracted songs; the model "
                     "of the pass that does best on held-out songs is kept.")
        self._input_rows.append(self._epochs)
        layout.addWidget(card)

    def _build_pitch_context_card(self, layout):
        card = SettingsCard("Train a Pitch Context Model (experimental)")
        card.add_info(
            "Learns which pitch the hand-made charts write for a note sung beside it, for the "
            "Pitch Context setting. It learns from the songs a segmentation model training has "
            "extracted: choose the Work Folder of such a training. Without one, first click "
            "Train... next to the Segmentation Model and run Start Training there (it extracts "
            "the songs; the extraction can be stopped once they are extracted). This training "
            "needs no GPU, only a few minutes, and at least 50 usable songs (charts that "
            "UltraSinger made are left out, when the work folder has its songs.json). The "
            "finished model is set as Pitch Context Model in the settings and used from "
            "the next conversion on, unless Pitch Context is Off there."
        )
        self._path_row(
            card, "Work Folder", "training_workdir", folder=True,
            tooltip="The work folder of a segmentation model training, with the songs its Start "
                    "Training extracted (the same Work Folder as in the window of Train... next "
                    "to the Segmentation Model).",
            browse_tooltip="Pick the work folder of a segmentation model training.")
        self._exclude_row(card, pitch_context=True)
        self._pitch_model_out = self._path_row(
            card, "Model File", "training_pitch_context_model", folder=False, save=True,
            file_filter="Pitch context model (*.npz)",
            tooltip="Where the trained pitch context model is written, outside the UltraSinger "
                    "folder. When the training has finished, this file is set as Pitch Context "
                    "Model in the settings.",
            browse_tooltip="Choose where to save the trained pitch context model.")
        layout.addWidget(card)

    def _build_singing_aligner_card(self, layout):
        card = SettingsCard("Train a Singing Aligner (experimental)")
        card.add_info(
            "Teaches the model that gives the words their times how words are sung, from the "
            "word times of your hand-made charts. One model serves one language. It learns from "
            "the songs a segmentation model training has extracted: choose the Work Folder of "
            "such a training. The vocals of the songs in the language are separated once and "
            "kept there (GPU recommended, about 20-40 s and 4 MB per song); the training then "
            "takes about 15 minutes on a GPU. At least 100 usable songs in the language are "
            "needed. A model that places the words of held-out songs no better than the "
            "built-in one is not saved, and a model that is already in the folder is only "
            "replaced by a better one. The finished model is used from the next conversion on."
        )
        self._path_row(
            card, "Work Folder", "training_workdir", folder=True,
            tooltip="The work folder of a segmentation model training, with the songs its Start "
                    "Training extracted (the same Work Folder as in the window of Train... next "
                    "to the Segmentation Model).",
            browse_tooltip="Pick the work folder of a segmentation model training.")
        self._exclude_row(card, pitch_context=True)
        self._language = QComboBox()
        for text, value in ALIGNER_LANGUAGES:
            self._language.addItem(text, value)
        self._language.setCurrentIndex(
            max(self._language.findData(self._config.get("training_aligner_language", "en")), 0))
        self._language.currentIndexChanged.connect(
            lambda _index: self._config.update(training_aligner_language=self._language.currentData()))
        card.add_row("Language", self._language,
                     "The language of the model. Songs in other languages are left out. So far only "
                     "English and German have been measured.")
        self._input_rows.append(self._language)
        self._path_row(
            card, "Model Folder", "training_aligner_folder", folder=True,
            tooltip="Where the model is saved, outside the UltraSinger folder. The models of all "
                    "languages belong in one folder: each has its own file name, and a model of the "
                    "same language is replaced. When the training has finished, this folder is set "
                    "as Singing Aligner Models in the settings, unless that would change the "
                    "model of another language.",
            browse_tooltip="Choose the folder to save the model in.")
        layout.addWidget(card)

    def _exclude_row(self, card, pitch_context: bool = False):
        tooltip = ("Optional: songs.json of a chart benchmark sample - these songs are never "
                   "trained on, so the benchmark stays meaningful.")
        if pitch_context:
            tooltip += " Their examples in the work folder are left out of the training."
        self._path_row(
            card, "Exclude Songs", "training_exclude", folder=False,
            file_filter="Song list (songs.json)", tooltip=tooltip,
            browse_tooltip="Pick the songs.json of a chart benchmark sample.")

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
        self._fields[key] = edit
        # (any change of the user, typed or picked with Browse)
        edit.textChanged.connect(lambda _text, k=key: self._remember_field(k))
        return edit

    @property
    def _workdir(self) -> QLineEdit:
        return self._fields["training_workdir"]

    @property
    def _exclude(self) -> QLineEdit:
        return self._fields["training_exclude"]

    def _remember_field(self, key: str):
        """Keep what a field holds in the settings, then tell the other window (which
        shows it from there) about a change the user made."""
        self._config[key] = self._fields[key].text().strip()
        if not self._refreshing:
            self.value_edited.emit(key)

    def _on_epochs_edited(self, value: int):
        self._config["training_epochs"] = int(value)

    def refresh_from_config(self, key: str | None = None):
        """Show the values of the settings in the fields (all, or the one of ``key``),
        unless a training of this window runs: its fields show what it trains with."""
        if self.is_running:
            return
        for k, edit in self._fields.items():
            if key is not None and k != key:
                continue
            value = str(self._config.get(k, "") or "")
            if edit.text().strip() != value:
                self._refreshing = True
                try:
                    edit.setText(value)
                finally:
                    self._refreshing = False

    def showEvent(self, event):  # noqa: N802 - Qt override
        self.refresh_from_config()
        super().showEvent(event)

    def _set_inputs_enabled(self, enabled: bool):
        for row in self._input_rows:
            row.setEnabled(enabled)

    @property
    def kind(self) -> str:
        """What this window trains: ``SEGMENTATION``, ``PITCH_CONTEXT`` or ``SINGING_ALIGNER``."""
        return self._kind

    def values(self) -> dict:
        """The inputs of this window, by their config keys."""
        result = {key: edit.text().strip() for key, edit in self._fields.items()}
        if self._epochs is not None:
            result["training_epochs"] = self._epochs.value()
        if self._language is not None:
            result["training_aligner_language"] = self._language.currentData()
        return result

    @property
    def is_running(self) -> bool:
        return self._thread is not None and self._thread.isRunning()

    def set_blocked(self, reason: str):
        """Keep this window from starting while the other kind of model trains
        (``reason`` says so in the status line); ``""`` allows starting again."""
        was_blocked = self._blocked
        self._blocked = reason
        if self.is_running:
            return
        self._set_start_buttons_enabled(not reason)
        if reason:
            self._status.setText(reason)
        elif was_blocked and self._status.text() == was_blocked:
            self._status.setText("")

    def show_status(self, message: str):
        """Tell ``message`` in the status line."""
        self._status.setText(message)

    # ── actions ─────────────────────────────────────────────────────────

    def _refused(self) -> bool:
        if self._blocked:
            self._status.setText(self._blocked)
            return True
        return self.is_running

    def _on_start(self):
        if self._kind != SEGMENTATION or self._refused():
            return
        v = self.values()
        error = validate_inputs(v["training_library"], v["training_workdir"], v["training_model"],
                                self._project_root)
        if error:
            self._status.setText(error)
            return
        commands = build_training_commands(self._project_root, v["training_library"], v["training_workdir"],
                                           v["training_model"], v["training_exclude"], v["training_epochs"])
        self._run(commands, v["training_model"])

    def _on_start_pitch_context(self):
        if self._kind != PITCH_CONTEXT or self._refused():
            return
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
        self._run(commands, model)

    def _on_start_singing_aligner(self):
        if self._kind != SINGING_ALIGNER or self._refused():
            return
        v = self.values()
        # (absolute: the tool runs in the project folder, the dialog checks from where the GUI runs)
        workdir = os.path.abspath(v["training_workdir"]) if v["training_workdir"] else ""
        folder = os.path.abspath(v["training_aligner_folder"]) if v["training_aligner_folder"] else ""
        error = validate_singing_aligner_inputs(workdir, folder, self._project_root)
        if not error:
            try:
                exclude_ids = excluded_example_ids(workdir, v["training_exclude"], self._project_root)
            except ValueError as e:
                error = f"Cannot leave out the songs of Exclude Songs: {e}."
        if error:
            self._status.setText(error)
            return
        language = v["training_aligner_language"]
        commands = build_singing_aligner_commands(self._project_root, workdir, language, folder, exclude_ids)
        self._run(commands, os.path.join(folder, f"singing_aligner_{language}.npz"))

    def _set_start_buttons_enabled(self, enabled: bool):
        for button in (self._start, self._start_pitch, self._start_aligner):
            if button is not None:
                button.setEnabled(enabled)

    def _run(self, commands: list[list[str]], model: str):
        """Remember the inputs and run ``commands`` in the background; ``model`` is the file they write."""
        self._config.update(self.values())
        try:
            from .config import save_config
            save_config(self._config)
        except Exception:  # noqa: BLE001 - remembering the inputs is a convenience only
            logger.debug("could not save training settings", exc_info=True)
        self._model_in_training = model
        self._model_before = _state_of_file(model)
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
        name = {"extract": "Separating vocals" if self._kind == SINGING_ALIGNER else "Extracting songs",
                "steps": "Training step", "train": "Training epoch",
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
        self._set_start_buttons_enabled(not self._blocked)
        self._stop.setEnabled(False)
        self._set_inputs_enabled(True)
        self._progress.setVisible(False)
        model = self._model_in_training
        pitch_context = self._kind == PITCH_CONTEXT
        aligner = self._kind == SINGING_ALIGNER
        trained = code == 0 and os.path.isfile(model)
        kept = aligner and code == ALIGNER_KEPT and os.path.isfile(model)
        if trained and pitch_context:
            self._status.setText("Pitch context model trained and set as Pitch Context Model in the "
                                 "settings. It is used unless Pitch Context is Off there.")
        elif trained and aligner:
            self._status.setText("Singing aligner trained; its folder is set as Singing Aligner Models in "
                                 "the settings. The training log tells how well it places the words of "
                                 "songs it has not seen.")
        elif kept:
            self._status.setText("The singing aligner in the Model Folder was kept: it places the words of "
                                 "held-out songs at least as well as the newly trained one, which was not "
                                 "saved. The training log has the numbers.")
        elif trained:
            self._status.setText("Model trained and set as Segmentation Model in the settings. "
                                 "Measure it with the chart benchmark before relying on it.")
        elif code == 0:
            self._status.setText("The training ended without writing the model file - see the training log.")
        elif code == -2 and pitch_context:
            self._status.setText("Stopped. Starting again trains the pitch context model from the start.")
        elif code == -2 and aligner and _state_of_file(model) not in (None, self._model_before):
            # stopped between the replacement of the file and the end of the tool
            self._status.setText(f"Stopped, but the training had already saved the new model: {model}. The "
                                 "settings were not changed; if this folder is set there, the new model is used.")
        elif code == -2 and aligner:
            self._status.setText("Stopped. Starting again uses the vocals that are already separated.")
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
        if trained and aligner:
            self.singing_aligner_model_ready.emit(model)
        elif kept:
            self.singing_aligner_model_kept.emit(model)
        elif trained:
            (self.pitch_context_model_ready if pitch_context else self.model_ready).emit(model)
        self.ended.emit(self._status.text())


_WINDOW_TITLES = {
    SEGMENTATION: "Train Segmentation Model",
    PITCH_CONTEXT: "Train Pitch Context Model",
    SINGING_ALIGNER: "Train Singing Aligner",
}

# Why a window cannot start while another kind of model trains
_BLOCKED_BY = {
    SEGMENTATION: ("A segmentation model is being trained (Train... next to the Segmentation Model). "
                   "One training runs at a time: start this one when it has finished or was stopped."),
    PITCH_CONTEXT: ("A pitch context model is being trained (Train... next to the Pitch Context Model). "
                    "One training runs at a time: start this one when it has finished or was stopped."),
    SINGING_ALIGNER: ("A singing aligner is being trained (Train... next to the Singing Aligner Models). "
                      "One training runs at a time: start this one when it has finished or was stopped."),
}


class TrainingWindows(QObject):
    """The training windows of the app: one per kind of model, made when it is
    first opened and kept while the app runs.

    Lets only one training run at a time (the other window says why it cannot
    start), keeps the inputs both windows share (Work Folder, Exclude Songs) the
    same in both, and passes on what the windows report.
    """

    model_ready = Signal(str)
    pitch_context_model_ready = Signal(str)
    singing_aligner_model_ready = Signal(str)
    singing_aligner_model_kept = Signal(str)
    running_changed = Signal(str, bool)  # kind, whether a training of that kind runs
    ended = Signal(str)  # status message when a training run has ended

    def __init__(self, config: dict, parent_widget=None):
        super().__init__(parent_widget)
        self._config = config
        self._parent_widget = parent_widget
        self._dialogs: dict[str, TrainingDialog] = {}

    def dialog(self, kind: str) -> TrainingDialog:
        """The window of ``kind`` (made on first use)."""
        if kind not in self._dialogs:
            dialog = TrainingDialog(self._config, self._parent_widget, kind=kind)
            dialog.model_ready.connect(self.model_ready.emit)
            dialog.pitch_context_model_ready.connect(self.pitch_context_model_ready.emit)
            dialog.singing_aligner_model_ready.connect(self.singing_aligner_model_ready.emit)
            dialog.singing_aligner_model_kept.connect(self.singing_aligner_model_kept.emit)
            dialog.ended.connect(self.ended.emit)
            dialog.running_changed.connect(lambda running, k=kind: self._on_running_changed(k, running))
            dialog.value_edited.connect(lambda key, k=kind: self._on_value_edited(k, key))
            running = self.running_kind()
            if running is not None:
                dialog.set_blocked(_BLOCKED_BY[running])
            self._dialogs[kind] = dialog
        return self._dialogs[kind]

    def open(self, kind: str) -> TrainingDialog:
        """Show the window of ``kind``; a running training keeps going while it is closed."""
        dialog = self.dialog(kind)
        dialog.show()
        dialog.raise_()
        dialog.activateWindow()
        return dialog

    def show_status(self, kind: str, message: str):
        """Tell ``message`` in the status line of the window of ``kind``."""
        self.dialog(kind).show_status(message)

    def running_kind(self) -> str | None:
        """The kind of model being trained, or ``None``."""
        return next((kind for kind, d in self._dialogs.items() if d.is_running), None)

    @property
    def is_running(self) -> bool:
        return self.running_kind() is not None

    def values(self) -> dict:
        """The inputs of the windows that were opened (as they were last typed)."""
        result: dict = {}
        for dialog in self._dialogs.values():
            result.update(dialog.values())
        # A shared input: the last edit in either window (each edit is written to the settings)
        for key in ("training_workdir", "training_exclude"):
            if key in result and key in self._config:
                result[key] = self._config[key]
        return result

    def shutdown(self):
        """Stop a running training (called when the main window closes)."""
        for dialog in self._dialogs.values():
            dialog.shutdown()

    def _on_running_changed(self, kind: str, running: bool):
        for other_kind, other in self._dialogs.items():
            if other_kind != kind:
                other.set_blocked(_BLOCKED_BY[kind] if running else "")
            if not running:
                # (also the window that trained: the other one may have changed a shared input)
                other.refresh_from_config()
        self.running_changed.emit(kind, running)

    def _on_value_edited(self, kind: str, key: str):
        for other_kind, other in self._dialogs.items():
            if other_kind != kind:
                other.refresh_from_config(key)


class ChartConfidenceTrainingInfo(QDialog):
    """Read-only window that tells how a chart confidence model is trained and why
    the app has no button that does it (Train... next to the Chart Confidence Model)."""

    ARGUMENTS = ('tools/train_chart_confidence.py --songs songs.npz --lines lines.npz'
                 + (r' --out "D:\Models\chart_confidence.npz"' if _IS_WINDOWS
                    else ' --out ~/models/chart_confidence.npz'))

    @classmethod
    def command(cls, project_root: Path | None = None) -> str:
        """The command line to show, run in the UltraSinger folder: with the Python
        that the training window would use (see ``_build_command``), written short."""
        root = Path(project_root) if project_root is not None else _find_project_root()
        interpreter = _build_command(root)[:-1]
        if len(interpreter) > 1:  # uv run python
            prefix = "uv run python"
        elif Path(interpreter[0]).parent.parent == root / ".venv":
            prefix = os.path.join(".venv", "Scripts" if _IS_WINDOWS else "bin", Path(interpreter[0]).name)
        else:  # the Python running the GUI: named in full, as another one may lack the packages
            prefix = subprocess.list2cmdline(interpreter) if _IS_WINDOWS else shlex.join(interpreter)
        return f"{prefix} {cls.ARGUMENTS}"

    TEXT = (
        "<p>A chart confidence model is trained with <b>tools/train_chart_confidence.py</b> from "
        "two tables of features: one for the songs and one for their chart lines. The tool itself "
        "needs no audio and no GPU and takes about half a minute.</p>"
        "<p>Making the tables is the large part. They describe charts that UltraSinger generated "
        "for songs that have a hand-made chart, and how far each generated chart agrees with the "
        "hand-made one:</p>"
        "<ul>"
        "<li>Every chart must come from a conversion whose segmentation model never saw the song; "
        "otherwise the estimator learns what the chart of a known song looks like and is far too "
        "confident on new ones. So several segmentation models are trained, each without a part "
        "of the library, and every song is converted with a model that did not have it.</li>"
        "<li>Every song of the library is converted (on a GPU, typically days for a whole "
        "library), and each generated chart is compared with its hand-made chart by the chart "
        "benchmark, also line by line.</li>"
        "<li>No tool in this repository builds these tables yet.</li>"
        "</ul>"
        "<p>That is why the app offers no button that trains this model. The model meant for "
        "everyone is the file <b>chart_confidence.npz</b> of the Model Repository: leave the "
        "Chart Confidence Model field empty and it is used from there.</p>"
        "<p>To train one yourself, once you have the two tables:</p>"
    )

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setWindowTitle("Train Chart Confidence Model")
        self.setMinimumWidth(620)
        layout = QVBoxLayout(self)

        self._text = QLabel(self.TEXT)
        self._text.setWordWrap(True)
        self._text.setTextFormat(Qt.TextFormat.RichText)
        self._text.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        layout.addWidget(self._text)

        self._command = QLineEdit(self.command())
        self._command.setReadOnly(True)
        self._command.setToolTip("The command line of the training (run in the UltraSinger folder). "
                                 "Select it to copy it.")
        layout.addWidget(self._command)

        self._docs = QLabel("The tables, their columns and all options are described in "
                            "<b>docs/chart-confidence.md</b>, section Training.")
        self._docs.setWordWrap(True)
        self._docs.setTextFormat(Qt.TextFormat.RichText)
        self._docs.setTextInteractionFlags(Qt.TextInteractionFlag.TextSelectableByMouse)
        layout.addWidget(self._docs)

        bottom = QHBoxLayout()
        bottom.addStretch(1)
        close = QPushButton("Close")
        close.setToolTip("Close this window.")
        close.setAutoDefault(False)
        close.clicked.connect(self.accept)
        bottom.addWidget(close)
        layout.addLayout(bottom)
