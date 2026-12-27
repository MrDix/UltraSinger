"""The window of the downloadable note model: download it after agreeing to its
licence, see whose work it is, delete it (opened with "Manage..." in the Note
Models card of the settings)."""

from __future__ import annotations

import html
import logging
import threading
import time
from typing import Callable

from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import (
    QCheckBox,
    QDialog,
    QHBoxLayout,
    QLabel,
    QMessageBox,
    QProgressBar,
    QPushButton,
    QVBoxLayout,
)

from modules import proxy_setup
from modules.note_models import entry, store

from .widgets.settings_card import SettingsCard

logger = logging.getLogger(__name__)

_PROGRESS_EVERY_S = 0.1


def _link(url: str, text: str = "") -> str:
    return f'<a href="{url}" style="color: #00d4d4;">{text or url}</a>'


def _label(text: str, name: str = "") -> QLabel:
    label = QLabel(text)
    label.setWordWrap(True)
    label.setOpenExternalLinks(True)
    label.setTextInteractionFlags(Qt.TextInteractionFlag.TextBrowserInteraction)
    if name:
        label.setObjectName(name)
    return label


def _add_parts(layout) -> None:
    """The two works with their authors, links and licence."""
    for part in entry.PARTS:
        card = SettingsCard(part.name)
        card.add_widget(_label(
            f"{part.what[0].upper()}{part.what[1:]}. By {part.authors}.<br>{_link(part.url)}<br>"
            f"Licence: {_link(entry.LICENCE_URL, entry.LICENCE)}. Changes: {entry.CHANGES}."))
        layout.addWidget(card)


def proxies_of(config: dict) -> dict[str, str] | None:
    """The proxies of a download for the proxy settings and, under "no", the
    exceptions from them; None takes the user's own or the system's. The exceptions are
    the user's own and those the settings show now, not those they showed when the GUI started."""
    mode, url = config.get("proxy_mode"), config.get("proxy_url")
    if mode == "none":
        return {}
    if mode != "manual" or not url:
        return None
    env = proxy_setup.apply_proxy_config(config, {"no_proxy": proxy_setup.USER_PROXIES.get("no", "")})
    return {"http": env["http_proxy"], "https": env["https_proxy"], "no": env["no_proxy"]}


class ConsentDialog(QDialog):
    """Asks to agree to the licence. Accepted only with the box ticked."""

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setWindowTitle(f"Licence of {entry.TITLE}")
        self.setMinimumWidth(620)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(20, 16, 20, 16)
        layout.setSpacing(12)
        layout.addWidget(_label(
            f"{entry.TITLE} is not a part of UltraSinger. It consists of two works, which are downloaded "
            f"from their authors' pages ({entry.size_text(entry.TOTAL_BYTES)}):"))
        _add_parts(layout)
        layout.addWidget(_label(
            f"{entry.CONDITIONS} {_link(entry.LICENCE_URL + 'legalcode', 'Read the full licence')}"))
        # (a check box does not wrap its text, so the text is a label beside it)
        self._agree = QCheckBox()
        self._agree.setAccessibleName(entry.CONSENT)
        text = _label(entry.CONSENT)
        text.setTextInteractionFlags(Qt.TextInteractionFlag.NoTextInteraction)
        text.mousePressEvent = lambda event: self._agree.toggle()
        agree_row = QHBoxLayout()
        agree_row.setSpacing(10)
        agree_row.addWidget(self._agree, 0, Qt.AlignmentFlag.AlignTop)
        agree_row.addWidget(text, 1)
        layout.addLayout(agree_row)
        layout.addStretch(1)

        buttons = QHBoxLayout()
        buttons.addStretch(1)
        cancel = QPushButton("Cancel")
        cancel.setAutoDefault(False)
        cancel.clicked.connect(self.reject)
        buttons.addWidget(cancel)
        self._download = QPushButton("Agree and Download")
        self._download.setObjectName("primaryButton")
        self._download.setEnabled(False)
        self._download.clicked.connect(self.accept)
        self._agree.toggled.connect(self._download.setEnabled)
        buttons.addWidget(self._download)
        layout.addLayout(buttons)

    def accept(self):
        if self._agree.isChecked():
            super().accept()


class NoteModelsWindow(QDialog):
    """Download, state, credits and removal of the note model. Not modal; closing
    it only hides it, a download goes on."""

    changed = Signal()  # there is another state of the model now
    ended = Signal(str)  # how a download ended, for the log
    _progress = Signal(object)  # bytes that are there (more than a C int holds)
    _done = Signal(str, bool)  # what went wrong ("" for nothing), whether the user stopped it

    def __init__(self, proxy_config: Callable[[], dict] = dict, parent=None):
        super().__init__(parent)
        self._proxy_config = proxy_config
        # A daemon thread, not a QThread: closing the app need not wait for a server
        # that no longer answers, and what arrived so far is complete on the disk
        self._thread: threading.Thread | None = None
        self._stop = threading.Event()

        self.setWindowTitle("Note Models")
        self.setMinimumWidth(640)
        layout = QVBoxLayout(self)
        layout.setContentsMargins(20, 16, 20, 16)
        layout.setSpacing(12)
        layout.addWidget(_label(
            f"{entry.TITLE} listens to the whole song and writes down its vocal melody. UltraSinger uses it for "
            f"the notes when there is no segmentation model, and as a second opinion on their pitch when there "
            f"is one. It runs on this computer; no audio is sent anywhere."))
        _add_parts(layout)
        self._status = _label("")
        self._status.setToolTip(f"The files are in {store.model_dir()}")
        layout.addWidget(self._status)
        self._bar = QProgressBar()
        self._bar.setRange(0, 1000)
        self._bar.setTextVisible(False)
        layout.addWidget(self._bar)
        layout.addStretch(1)

        buttons = QHBoxLayout()
        self._delete = QPushButton("Delete")
        self._delete.setObjectName("dangerButton")
        self._delete.setToolTip("Delete the downloaded files from this computer.")
        self._delete.clicked.connect(self._on_delete)
        buttons.addWidget(self._delete)
        buttons.addStretch(1)
        self._cancel = QPushButton("Stop")
        self._cancel.setToolTip("Stop the download. What arrived is kept, and the next download goes on from there.")
        self._cancel.clicked.connect(self._on_cancel)
        buttons.addWidget(self._cancel)
        self._start = QPushButton()
        self._start.setObjectName("primaryButton")
        self._start.clicked.connect(self._on_start)
        buttons.addWidget(self._start)
        close = QPushButton("Close")
        close.setToolTip("Close this window. A running download goes on.")
        close.clicked.connect(self.close)
        buttons.addWidget(close)
        for button in (self._delete, self._cancel, self._start, close):
            button.setAutoDefault(False)
        layout.addLayout(buttons)

        self._progress.connect(self._on_progress)
        self._done.connect(self._on_done)
        self.refresh()

    @property
    def is_running(self) -> bool:
        return self._thread is not None

    def refresh(self, message: str = "") -> None:
        """Show the state of the model, after ``message``."""
        running = self.is_running
        self._bar.setVisible(running)
        self._cancel.setVisible(running)
        self._cancel.setEnabled(True)
        now = store.state()
        self._start.setVisible(not running and now != store.READY)
        self._delete.setVisible(not running and now != store.MISSING)
        if running:
            return
        self._start.setText({store.MISSING: "Download...", store.UNFINISHED: "Continue Download",
                             store.NO_CONSENT: "Agree to the Licence..."}.get(now, ""))
        state = {
            store.MISSING: f"Not downloaded. The download has {entry.size_text(entry.TOTAL_BYTES)}.",
            store.UNFINISHED: "The download is not finished.",
            store.NO_CONSENT: "Downloaded, but it is not used before you agree to the licence.",
            store.READY: f"Downloaded and ready ({entry.size_text(entry.TOTAL_BYTES)}).",
        }[now]
        self._status.setText(f"{html.escape(message)}<br>{state}" if message else state)

    def _on_start(self):
        if self.is_running:
            return
        if not store.has_consent():
            dialog = ConsentDialog(self)
            agreed = dialog.exec() == QDialog.DialogCode.Accepted
            dialog.deleteLater()
            if not agreed:
                return
            try:
                store.give_consent()
            except store.StoreError as e:
                self.refresh(f"Nothing was downloaded: {e}.")
                return
        if store.state() == store.READY:  # the files were there already
            self.refresh()
            self.changed.emit()
            return
        self._stop.clear()
        self._thread = threading.Thread(target=self._run, args=(proxies_of(self._proxy_config()),),
                                        name="note-model-download", daemon=True)
        self._bar.setValue(0)
        self._status.setText("Connecting...")
        self.refresh()
        self._thread.start()

    def _run(self, proxies):
        told = 0.0

        def progress(done: int):
            nonlocal told
            if time.monotonic() - told >= _PROGRESS_EVERY_S:
                told = time.monotonic()
                self._progress.emit(done)

        problem, stopped = "", False
        try:
            store.download(progress, self._stop.is_set, proxies)
        except store.Cancelled:
            stopped = True
        except store.StoreError as e:
            problem = str(e)
        except Exception as e:  # noqa: BLE001 - told in the window
            logger.exception("The note model could not be downloaded")
            problem = repr(e)
        try:
            self._done.emit(problem, stopped)
        except RuntimeError:  # the app has closed meanwhile
            pass

    def _on_progress(self, done: int):
        if not self.is_running or self._stop.is_set():
            return
        self._bar.setValue(done * 1000 // entry.TOTAL_BYTES)
        self._status.setText(f"Downloading: {entry.size_text(done)} of {entry.size_text(entry.TOTAL_BYTES)}")

    def _on_done(self, problem: str, stopped: bool):
        self._thread = None
        if stopped:
            message = "The download was stopped; what arrived is kept."
        elif problem:
            message = f"The download failed: {problem}."
        else:
            message = f"{entry.TITLE} is downloaded."
        self.refresh("" if not problem and not stopped else message)
        self.ended.emit(message)
        self.changed.emit()

    def _on_cancel(self):
        self._stop.set()
        self._cancel.setEnabled(False)
        self._status.setText("Stopping...")

    def _on_delete(self):
        answer = QMessageBox.question(
            self, "Note Models",
            f"Delete {entry.TITLE} from this computer?\n\nTo use it again, it has to be downloaded again "
            f"({entry.size_text(entry.TOTAL_BYTES)}).",
            QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No, QMessageBox.StandardButton.No)
        if answer != QMessageBox.StandardButton.Yes:
            return
        problem = ""
        try:
            store.remove()
        except store.StoreError as e:
            problem = str(e)
        self.refresh(problem)
        self.changed.emit()

    def shutdown(self):
        """Stop a download because the app closes."""
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=3)
