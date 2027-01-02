"""Main application window with sidebar navigation and conversion queue."""

import importlib.metadata
import logging
from contextlib import contextmanager
from pathlib import Path

from PySide6.QtCore import QObject, Qt, QThread, QTimer, Signal
from PySide6.QtWidgets import (
    QApplication,
    QFileDialog,
    QFrame,
    QHBoxLayout,
    QMainWindow,
    QMessageBox,
    QPushButton,
    QSizePolicy,
    QSplitter,
    QStackedWidget,
    QWidget,
)

from .browser_tab import BrowserTab
from .config import config_dir, load_config, save_config
from .cookie_file import remove_cookie_file, remove_stale_copies
from .models import LLMProvider
from .preferences_tab import PreferencesTab
from .queue_file import (
    keep_unread_queue,
    load_saved_queue,
    queue_file_path,
    read_queue_file,
    save_queue,
    without_duplicates,
    write_queue_file,
)
from .queue_manager import QueueManager
from .queue_tab import QueueTab
from .settings_dialog import PerSongSettingsDialog, ReadOnlySettingsDialog
from .note_models_dialog import NoteModelsWindow
from .training_dialog import SINGING_ALIGNER, ChartConfidenceTrainingInfo, TrainingWindows
from .widgets.llm_provider_list import shut_down_model_fetches
from .widgets.sidebar import Sidebar

logger = logging.getLogger(__name__)


class _PotokenWorker(QObject):
    """Ensures the bgutil PO-token provider is available (off the GUI thread).

    Starting the provider server can take several seconds, so this runs in
    a QThread and reports the result via ``finished``.  ``result_status``
    is also stored directly so the close handler can read it even if the
    queued ``finished`` signal has not been delivered yet.
    """

    finished = Signal(object)  # ProviderStatus | None
    progress = Signal(str)     # human-readable note on long-running steps

    def __init__(self, base_url: str, auto_start_node: bool,
                 auto_start_docker: bool, cancel):
        super().__init__()
        self._base_url = base_url
        self._auto_start_node = auto_start_node
        self._auto_start_docker = auto_start_docker
        self._cancel = cancel
        self.result_status = None

    def run(self):
        try:
            from .potoken_provider import ensure_provider

            status = ensure_provider(
                self._base_url,
                auto_start_node=self._auto_start_node,
                auto_start_docker=self._auto_start_docker,
                cancel=self._cancel,
                on_progress=self.progress.emit,
            )
        except Exception as e:  # noqa: BLE001 — fail open, never crash startup
            logger.warning("PO-token provider check failed: %s", e)
            status = None
        self.result_status = status
        self.finished.emit(status)


class _YtdlpUpdateCheckWorker(QObject):
    """Checks PyPI for a newer yt-dlp release (off the GUI thread).

    Mirrors ``_PotokenWorker``: the network round-trip can take a couple
    of seconds, so this runs in a QThread and reports the result via
    ``finished``.  ``result`` is also stored directly so the close handler
    can read it even if the queued ``finished`` signal has not been
    delivered yet.  Never raises — fails open with empty version strings.
    """

    finished = Signal(str, str)  # installed, latest ("" on lookup failure)

    def __init__(self, cancel):
        super().__init__()
        self._cancel = cancel
        self.result = ("", "")

    def run(self):
        from .ytdlp_updater import get_installed_version, get_latest_version

        installed = get_installed_version()
        latest = ""
        if not (self._cancel is not None and self._cancel.is_set()):
            try:
                latest = get_latest_version()
            except Exception as e:  # noqa: BLE001 — fail open, never crash startup
                logger.debug("yt-dlp update check failed: %s", e)
                latest = ""
        self.result = (installed, latest)
        self.finished.emit(installed, latest)


class _AppUpdateCheckWorker(QObject):
    """Looks for a newer UltraSinger version (off the GUI thread).

    The fetch can take seconds; ``cancel`` ends it when the window closes.
    Never raises — no result (None) when there is no update or no check.
    """

    finished = Signal(object)  # UpdateInfo | None

    def __init__(self, cancel):
        super().__init__()
        self._cancel = cancel

    def run(self):
        from .app_updater import check_for_update

        try:
            info = check_for_update(cancel=self._cancel)
        except Exception as e:  # noqa: BLE001 — fail open, never crash startup
            logger.debug("UltraSinger update check failed: %s", e)
            info = None
        self.finished.emit(info)


class MainWindow(QMainWindow):
    """Main UltraSinger GUI window with sidebar navigation.

    Three-tab layout:
      - Video: embedded browser for video platform navigation
      - Console: log output and batch progress
      - Settings: unified conversion defaults, LLM providers, cookies
    """

    # Tab indices
    _TAB_VIDEO = 0
    _TAB_CONSOLE = 1
    _TAB_SETTINGS = 2

    # The queue is saved this long after a change, so a burst of changes is saved once
    _QUEUE_SAVE_DELAY_MS = 500

    def __init__(self, config: dict | None = None):
        super().__init__()
        try:
            _version = importlib.metadata.version("ultrasinger")
        except importlib.metadata.PackageNotFoundError:
            _version = "dev"
        self.setWindowTitle(f"UltraSinger v{_version}")
        self.setMinimumSize(1200, 800)
        self.resize(1400, 900)

        # Load config. gui_main.py loads it earlier (to apply proxy settings
        # before any network activity) and passes it in here so it isn't read
        # from disk twice; standalone instantiation (e.g. tests) still works.
        self._config = config if config is not None else load_config()

        # Central widget
        central = QWidget()
        self.setCentralWidget(central)
        main_layout = QHBoxLayout(central)
        main_layout.setContentsMargins(0, 0, 0, 0)
        main_layout.setSpacing(0)

        # Sidebar (with drop zone and queue list)
        self._sidebar = Sidebar()
        self._sidebar.add_section("\U0001F310", "Video")
        self._sidebar.add_section("\U0001F4BB", "Console")
        self._sidebar.add_section("\u2699\uFE0F", "Settings")
        self._sidebar.finalize()
        # The sidebar can be dragged wider (long song titles in the queue);
        # every start begins with its default width
        self._splitter = QSplitter(Qt.Orientation.Horizontal)
        self._splitter.setObjectName("sidebarSplitter")
        self._splitter.setChildrenCollapsible(False)
        self._splitter.setHandleWidth(4)  # wide enough to grab
        self._splitter.addWidget(self._sidebar)
        main_layout.addWidget(self._splitter)

        # Content stack
        self._stack = QStackedWidget()
        self._stack.setObjectName("contentArea")
        self._stack.setFrameShape(QFrame.Shape.NoFrame)
        # The pages do not limit the drag: the console's button row alone
        # would leave the sidebar hardly any room in a window of default size
        self._stack.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Ignored)
        self._splitter.addWidget(self._stack)
        self._splitter.setStretchFactor(0, 0)
        self._splitter.setStretchFactor(1, 1)
        self._splitter.setSizes([Sidebar.DEFAULT_WIDTH, self.width() - Sidebar.DEFAULT_WIDTH])

        # Create tabs (Video, Console, Settings). While signing in to the video
        # platform is not allowed, the browser deletes its account cookies and
        # an exported cookie file is deleted (it may hold them).
        signin_allowed = self._config.get("allow_platform_signin", False) is True
        self._browser_tab = BrowserTab(signin_allowed=signin_allowed)
        self._browser_tab.probe_cookie_file = self._config.get("cookie_file", "")
        # The settings as saved (updated in place): the badge's download limits
        self._browser_tab.probe_config = self._config
        if not signin_allowed:
            self._delete_cookie_file()
        # Private cookie copies and yt-dlp option files of yt-dlp runs that a
        # crash left behind
        stale_dirs = {config_dir()}
        if self._browser_tab.probe_cookie_file:
            stale_dirs.add(Path(self._browser_tab.probe_cookie_file).parent)
        for directory in stale_dirs:
            remove_stale_copies(directory)
        self._queue_tab = QueueTab()
        self._settings_tab = PreferencesTab(
            self._config, self._browser_tab.cookie_manager
        )
        self._settings_tab.log_message.connect(self._queue_tab.append_log)
        self._settings_tab.signin_allowed_changed.connect(self._on_signin_allowed_changed)
        self._settings_tab.settings_saved.connect(self._on_settings_saved)
        self._browser_tab.settings_requested.connect(self._show_signin_setting)

        self._stack.addWidget(self._browser_tab)
        self._stack.addWidget(self._queue_tab)
        self._stack.addWidget(self._settings_tab)

        # Training windows, opened with "Train..." next to a model setting; each
        # is created on first use and kept while the app runs.
        self._training = TrainingWindows(self._config, self)
        self._training.model_ready.connect(self._settings_tab.set_segmentation_model)
        self._training.pitch_context_model_ready.connect(self._settings_tab.set_pitch_context_model)
        self._training.singing_aligner_model_ready.connect(self._settings_tab.set_singing_aligner_model)
        self._training.singing_aligner_model_kept.connect(self._settings_tab.offer_singing_aligner_model)
        self._settings_tab.singing_aligner_not_set.connect(
            lambda message: self._training.show_status(SINGING_ALIGNER, message))
        self._training.running_changed.connect(self._settings_tab.set_training_running)
        self._training.ended.connect(lambda message: self._queue_tab.append_log(f"[Training] {message}"))
        self._settings_tab.training_requested.connect(self._open_training)
        # The window of the downloadable note model, made when it is first opened;
        # a download goes on while it is closed
        self._note_models: NoteModelsWindow | None = None
        self._settings_tab.note_models_requested.connect(self._open_note_models)

        # Queue manager (owns the runner, drives batch execution)
        self._queue_mgr = QueueManager(self)
        self._queue_mgr.set_media_interceptor(
            self._browser_tab.media_interceptor
        )

        # Wire sidebar navigation
        self._sidebar.section_changed.connect(self._stack.setCurrentIndex)

        # Wire queue add flows
        self._browser_tab.convert_requested.connect(self._on_add_from_browser)
        self._sidebar.file_dropped.connect(self._on_add_from_file)

        # Wire queue list ↔ queue manager
        self._queue_mgr.item_added.connect(self._sidebar.queue_list.add_item)
        self._queue_mgr.item_removed.connect(self._sidebar.queue_list.remove_item)
        self._queue_mgr.item_status_changed.connect(
            self._sidebar.queue_list.update_status
        )
        self._sidebar.queue_list.remove_requested.connect(
            self._on_remove_from_queue
        )
        # Wire per-song settings gear icon
        self._sidebar.queue_list.settings_requested.connect(
            self._on_per_song_settings
        )
        # Wire re-queue button
        self._sidebar.queue_list.requeue_requested.connect(
            self._on_requeue_item
        )
        # Wire retry button (failed and cancelled songs)
        self._sidebar.queue_list.retry_requested.connect(
            self._on_retry_item
        )
        self._sidebar.retry_all_requested.connect(self._on_retry_all)
        # Wire clone button
        self._sidebar.queue_list.clone_requested.connect(
            self._on_clone_item
        )

        # Wire Start All / Clear buttons
        self._sidebar.start_all_requested.connect(self._on_start_all)
        self._sidebar.clear_button.clicked.connect(self._on_clear_queue)

        # Wire queue manager → console tab
        self._queue_mgr.line_output.connect(self._queue_tab.append_log)
        self._queue_mgr.line_output.connect(self._check_for_bot_detection)
        self._queue_mgr.line_output.connect(self._check_for_pot_failure)
        self._queue_mgr.stage_changed.connect(self._queue_tab.on_stage_changed)
        self._queue_mgr.queue_started.connect(self._on_queue_started)
        self._queue_mgr.queue_finished.connect(self._on_queue_finished)
        self._queue_mgr.item_status_changed.connect(self._on_item_status_changed)
        self._queue_mgr.item_result_info.connect(
            self._sidebar.queue_list.set_result_info
        )

        # Wire console cancel → queue manager
        self._queue_tab.cancel_requested.connect(self._queue_mgr.cancel_all)

        # Keep the queue between sessions: every change is saved shortly after
        # it happens, and the queue of the last session comes back (it never
        # starts by itself). The file is fixed now, so a save always goes to
        # the settings directory the window started with.
        self._queue_file = queue_file_path()
        self._queue_saving = True
        # True while the saved queue did not come back completely and could not
        # be copied aside: no save may replace it before (_keep_unread_queue)
        self._queue_unread = False
        self._queue_save_timer = QTimer(self)
        self._queue_save_timer.setSingleShot(True)
        self._queue_save_timer.setInterval(self._QUEUE_SAVE_DELAY_MS)
        self._queue_save_timer.timeout.connect(self._save_queue)
        self._queue_mgr.item_added.connect(self._schedule_queue_save)
        self._queue_mgr.item_removed.connect(self._schedule_queue_save)
        self._queue_mgr.item_status_changed.connect(self._schedule_queue_save)
        self._restore_queue()

        # Wire queue export / import
        self._sidebar.export_queue_requested.connect(self._on_export_queue)
        self._sidebar.import_queue_requested.connect(self._on_import_queue)

        # Initial button state
        self._update_queue_buttons()

        # Start / detect the PO-token provider in the background so video
        # downloads get full-quality formats (SABR delivery otherwise limits
        # us to 360p / HTTP 403).
        self._potoken_status = None
        self._potoken_thread = None
        self._potoken_worker = None
        self._potoken_cancel = None
        self._closing = False
        self._start_potoken_provider()

        # Check PyPI for a newer yt-dlp release in the background. This is
        # a check only — never an automatic update — the user updates via
        # the "Update yt-dlp" button in the Settings tab.
        self._ytdlp_check_thread = None
        self._ytdlp_check_worker = None
        self._ytdlp_check_cancel = None
        self._start_ytdlp_update_check()

        # Look for a newer UltraSinger version in the background and ask
        # whether to update (never updates by itself)
        self._app_update_thread = None
        self._app_update_cancel = None
        self._app_update_pending = None  # found during a conversion or queue file: asked after it
        self._queue_file_busy = False  # a queue file is being exported or imported
        self._update_on_close = False
        self._start_app_update_check()

        # Second line of defence besides closeEvent: model list fetches are
        # joined before the application ends, however it quits
        app = QApplication.instance()
        if app is not None:
            app.aboutToQuit.connect(shut_down_model_fetches)

    # ── PO-token provider ─────────────────────────────────────────────

    def _start_potoken_provider(self):
        """Ensure the bgutil PO-token provider is running (background)."""
        if not self._config.get("potoken_auto_start", True):
            return
        import threading

        from .potoken_provider import DEFAULT_BASE_URL

        base_url = self._config.get("potoken_base_url") or DEFAULT_BASE_URL
        self._potoken_cancel = threading.Event()
        self._potoken_thread = QThread(self)
        self._potoken_worker = _PotokenWorker(
            base_url,
            self._config.get("potoken_auto_start_node", True),
            self._config.get("potoken_auto_start_docker", True),
            self._potoken_cancel,
        )
        self._potoken_worker.moveToThread(self._potoken_thread)
        self._potoken_thread.started.connect(self._potoken_worker.run)
        self._potoken_worker.progress.connect(self._on_potoken_progress)
        self._potoken_worker.finished.connect(self._on_potoken_ready)
        self._potoken_worker.finished.connect(self._potoken_thread.quit)
        self._potoken_thread.start()

    def _on_potoken_progress(self, message: str):
        """Surface provider-setup progress (e.g. first-launch build)."""
        if not self._closing:
            self._queue_tab.append_log("[PO-Token] " + message)

    def _on_potoken_ready(self, status):
        """Report PO-token provider status and unlock the Queue button."""
        self._potoken_status = status
        if status is None or self._closing:
            return
        prefix = "[PO-Token] " if status.running else "[PO-Token] WARNING: "
        self._queue_tab.append_log(prefix + status.detail)
        if status.running:
            # With the provider up, yt-dlp downloads any video in full
            # quality — enable the browser Queue button globally.
            self._browser_tab.set_provider_ready(True)
            self._queue_mgr.set_potoken_available(True)

    def _shutdown_potoken_provider(self):
        """Cancel a pending provider start and stop one we launched."""
        self._closing = True
        thread = self._potoken_thread
        if thread is not None and thread.isRunning():
            # Signal the worker to abort its wait/start loop, then join it
            # so the QThread is never destroyed while still running (that
            # aborts the application). No timeout: every step the worker can
            # be in ends after the cancel or its own timeout.
            if self._potoken_cancel is not None:
                self._potoken_cancel.set()
            thread.quit()
            if not thread.wait(8000):
                logger.info("Waiting for the PO-token provider start to stop ...")
                thread.wait()

        # Prefer the status delivered via signal; fall back to the value the
        # worker stored directly (the queued signal may not have run yet).
        status = self._potoken_status
        if status is None and self._potoken_worker is not None:
            status = self._potoken_worker.result_status
        if status is not None:
            try:
                from .potoken_provider import stop_provider_if_started

                stop_provider_if_started(status)
            except Exception:  # noqa: BLE001 — never block shutdown
                logger.debug("PO-token provider cleanup failed", exc_info=True)

    # ── yt-dlp update check ───────────────────────────────────────────

    def _start_ytdlp_update_check(self):
        """Check PyPI for a newer yt-dlp release (background, non-blocking)."""
        import threading

        self._ytdlp_check_cancel = threading.Event()
        self._ytdlp_check_thread = QThread(self)
        self._ytdlp_check_worker = _YtdlpUpdateCheckWorker(self._ytdlp_check_cancel)
        self._ytdlp_check_worker.moveToThread(self._ytdlp_check_thread)
        self._ytdlp_check_thread.started.connect(self._ytdlp_check_worker.run)
        self._ytdlp_check_worker.finished.connect(self._on_ytdlp_update_checked)
        self._ytdlp_check_worker.finished.connect(self._ytdlp_check_thread.quit)
        self._ytdlp_check_thread.start()

    def _on_ytdlp_update_checked(self, installed: str, latest: str):
        """Report the yt-dlp update check result."""
        if self._closing:
            return
        from .ytdlp_updater import is_outdated

        if hasattr(self, "_settings_tab"):
            self._settings_tab.set_ytdlp_update_info(installed, latest)

        if is_outdated(installed, latest):
            self._queue_tab.append_log(
                f"[yt-dlp] Update verfügbar: {installed} -> {latest}. "
                "Klicke 'Update yt-dlp' im Settings-Tab."
            )
        else:
            logger.debug(
                "yt-dlp is up to date (installed=%r, latest=%r)", installed, latest
            )

    def _shutdown_ytdlp_update_check(self):
        """Cancel a pending update-check start and join its thread."""
        thread = self._ytdlp_check_thread
        if thread is not None and thread.isRunning():
            if self._ytdlp_check_cancel is not None:
                self._ytdlp_check_cancel.set()
            thread.quit()
            # No timeout (a QThread destroyed while running aborts the
            # application): the version lookup has its own timeout
            thread.wait()

    # ── UltraSinger update check ──────────────────────────────────────

    def _start_app_update_check(self):
        """Look for a newer UltraSinger version (background, non-blocking)."""
        if not self._config.get("check_for_updates", True):
            return
        import threading

        self._app_update_cancel = threading.Event()
        self._app_update_thread = QThread(self)
        self._app_update_worker = _AppUpdateCheckWorker(self._app_update_cancel)
        self._app_update_worker.moveToThread(self._app_update_thread)
        self._app_update_thread.started.connect(self._app_update_worker.run)
        self._app_update_worker.finished.connect(self._on_app_update_checked)
        self._app_update_worker.finished.connect(self._app_update_thread.quit)
        self._app_update_thread.start()

    def _on_app_update_checked(self, info):
        """Report a newer version and ask whether to update (after a running conversion)."""
        if info is None or self._closing:
            return
        changes = "1 change" if info.count == 1 else f"{info.count} changes"
        self._queue_tab.append_log(f"[Update] A new version of UltraSinger is available ({changes}).")
        if info.upstream_commit and info.upstream_commit == self._config.get("update_skipped_commit"):
            logger.info("Not asking to update: the user skipped this version")
            return
        if self._queue_mgr.is_running or self._queue_file_busy:
            self._app_update_pending = info
            return
        self._ask_to_update(info)

    def _ask_to_update(self, info):
        """The question whether to update now."""
        from .app_updater import can_start_update, restarts_after_update

        changes = "1 new change" if info.count == 1 else f"{info.count} new changes"
        box = QMessageBox(self)
        box.setIcon(QMessageBox.Icon.Information)
        box.setWindowTitle("UltraSinger Update")
        lines = "\n".join(f"- {subject}" for subject in info.subjects)
        if info.count > len(info.subjects):
            lines += f"\n- ... and {info.count - len(info.subjects)} more"
        if lines:
            box.setDetailedText(lines)
        if can_start_update():
            box.setText(f"A new version of UltraSinger is available ({changes}). Update now?")
            box.setInformativeText(
                "UltraSinger closes for the update and starts again when it is done. "
                "The queue is kept."
                if restarts_after_update() else
                "UltraSinger closes for the update. Start it again when the update "
                "has finished. The queue is kept."
            )
            update = box.addButton("Update Now", QMessageBox.ButtonRole.AcceptRole)
        else:
            box.setText(f"A new version of UltraSinger is available ({changes}).")
            box.setInformativeText(
                "To update, close UltraSinger and run install/update.sh."
            )
            update = None
        later = box.addButton("Later", QMessageBox.ButtonRole.RejectRole)
        skip = box.addButton("Skip This Version", QMessageBox.ButtonRole.DestructiveRole)
        box.setDefaultButton(update or later)
        # A message box keeps to a maximum width and squeezes its buttons below
        # the width their text and the style's padding need; with a minimum
        # width each the box grows instead
        for button in box.findChildren(QPushButton):
            button.ensurePolished()
            button.setMinimumWidth(button.sizeHint().width())
        box.exec()
        clicked = box.clickedButton()
        if clicked is skip:
            self._config["update_skipped_commit"] = info.upstream_commit
            try:
                save_config(self._config)
            except (OSError, ValueError, TypeError):
                logger.warning("Failed to save the skipped version", exc_info=True)
        elif update is not None and clicked is update:
            self._update_now()

    def _update_now(self):
        """Close the window and start the update script (asked first if work is running)."""
        self._update_on_close = True
        if not self.close():
            # Closing was cancelled (a conversion or training goes on)
            self._update_on_close = False

    def _shutdown_app_update_check(self):
        """Stop a running update check and join its thread."""
        thread = self._app_update_thread
        if thread is not None and thread.isRunning():
            if self._app_update_cancel is not None:
                self._app_update_cancel.set()
            thread.quit()
            # No timeout (a QThread destroyed while running aborts the
            # application): the cancelled check ends its git command
            thread.wait()

    # ── Model training ────────────────────────────────────────────────

    def _open_training(self, kind: str):
        """Show the training window of ``kind`` (a running training keeps going while
        it is closed); for the chart confidence model, how it is trained."""
        if kind == "chart_confidence":
            info = ChartConfidenceTrainingInfo(self)
            info.exec()
            info.deleteLater()  # a new window per click: none is kept
            return
        self._training.open(kind)

    def _open_note_models(self):
        """Show the window of the downloadable note model."""
        if self._note_models is None:
            self._note_models = NoteModelsWindow(self._settings_tab.proxy_config, self)
            self._note_models.changed.connect(self._settings_tab.refresh_note_models)
            self._note_models.ended.connect(lambda message: self._queue_tab.append_log(f"[Note model] {message}"))
        self._note_models.refresh()
        self._note_models.show()
        self._note_models.raise_()
        self._note_models.activateWindow()

    # ── Queue operations ───────────────────────────────────────────────

    def _on_add_from_browser(self, url: str, title: str):
        """Add a video URL to the queue (from browser Convert button)."""
        logger.info("Add to queue from browser: %s", url)
        self._auto_export_cookies()
        item = self._queue_mgr.add_item(url, "url", title)

        # Extract video ID for interceptor lookup
        from urllib.parse import parse_qs, urlparse
        params = parse_qs(urlparse(url).query)
        video_id = params.get("v", [""])[0]

        if video_id:
            item.video_id = video_id
            # Check if we already have an intercepted stream and tell the
            # user right away — otherwise the queue will silently fall back
            # to yt-dlp (bot-detection risk) when the item starts.
            stream = self._browser_tab.media_interceptor.get_stream(video_id)
            if stream:
                logger.info(
                    "Intercepted audio available for %s (expires in %.0fs)",
                    video_id, stream.seconds_until_expiry,
                )
                self._queue_tab.append_log(
                    f"[Queue] Added: {title} - browser audio stream captured "
                    f"(expires in {stream.seconds_until_expiry:.0f}s)"
                )
            elif self._potoken_status is not None and self._potoken_status.running:
                # With the PO-token provider up, yt-dlp IS the intended
                # full-quality path — a missing browser capture is fine.
                self._queue_tab.append_log(
                    f"[Queue] Added: {title} - no browser stream captured; "
                    f"will download via yt-dlp with PO token (full quality)."
                )
            else:
                self._queue_tab.append_log(
                    f"[Queue] Added: {title} - WARNING: no browser audio "
                    f"stream captured yet and the PO-token provider is not "
                    f"running. Play the video for a few seconds in the "
                    f"browser tab, otherwise the download will use plain "
                    f"yt-dlp (bot-detection risk)."
                )
        else:
            self._queue_tab.append_log(
                f"[Queue] Added: {title} - no video ID found in URL, "
                f"download will use yt-dlp"
            )

        self._update_queue_buttons()

    def _on_add_from_file(self, path: str):
        """Add a local file to the queue (from drop zone).

        For UltraStar .txt files, validates that the referenced media
        file exists before queueing.
        """
        p = Path(path)
        if p.suffix.lower() == ".txt":
            title, error = _validate_ultrastar_txt(p)
            if error:
                self._queue_tab.append_log(f"[Error] {error}")
                self._sidebar.set_active(self._TAB_CONSOLE)
                return
        else:
            # Try to read metadata from audio/video file
            try:
                from modules.Audio.metadata_reader import read_media_metadata, format_display_title
                metadata = read_media_metadata(str(p))
                title = format_display_title(metadata, fallback=p.stem)
            except Exception as e:
                logger.debug("Failed to read metadata from %s: %s", p, e)
                title = p.stem

        logger.info("Add to queue from file: %s", title)
        self._queue_mgr.add_item(path, "file", title)
        self._update_queue_buttons()

    def _on_remove_from_queue(self, item_id: str):
        """Remove a pending, failed or cancelled item from the queue."""
        self._queue_mgr.remove_item(item_id)
        self._update_queue_buttons()

    def _on_clone_item(self, item_id: str):
        """Clone a pending item — duplicate it with same settings."""
        self._queue_mgr.clone_item(item_id)
        self._update_queue_buttons()

    def _on_clear_queue(self):
        """Clear completed and pending items from the queue."""
        self._queue_mgr.clear_completed()
        self._queue_mgr.clear_pending()
        self._update_queue_buttons()

    def _on_per_song_settings(self, item_id: str):
        """Open per-song settings (editable for pending, read-only otherwise)."""
        item = next(
            (it for it in self._queue_mgr.items if it.id == item_id), None
        )
        if item is None:
            return

        providers = self._settings_tab.get_llm_providers()

        # Non-pending items: read-only view of the resolved config
        if item.status != "pending":
            resolved = item.resolved_config
            if not resolved:
                # Fallback: show global config + overrides
                resolved = {**self._config, **item.settings_overrides}
            ReadOnlySettingsDialog(
                resolved_config=resolved,
                llm_providers=providers,
                title=item.title,
                parent=self,
            ).exec()
            return

        # Pending items: editable override dialog
        global_config = {**self._config, **self._settings_tab.collect_all()}

        dialog = PerSongSettingsDialog(
            global_config=global_config,
            overrides=item.settings_overrides,
            llm_providers=providers,
            title=item.title,
            parent=self,
        )

        if dialog.exec():
            item.settings_overrides = dialog.get_overrides()
            self._schedule_queue_save()
            # Visual indicator: mark items with overrides
            has_overrides = bool(item.settings_overrides)
            self._sidebar.queue_list.set_has_overrides(item_id, has_overrides)
            logger.info(
                "Per-song overrides for '%s': %d keys",
                item.title, len(item.settings_overrides),
            )

    def _on_requeue_item(self, item_id: str):
        """Re-queue a completed item for re-conversion.

        Creates a new pending queue item with the same source, then opens
        the per-song settings dialog so the user can set overrides
        (e.g. manual language) before starting.
        """
        old_item = next(
            (it for it in self._queue_mgr.items if it.id == item_id), None
        )
        if old_item is None:
            return

        # Create a new pending item with the same source
        new_item = self._queue_mgr.add_item(
            old_item.input_source, old_item.input_type, old_item.title,
        )
        if old_item.video_id:
            new_item.video_id = old_item.video_id

        self._update_queue_buttons()

        # Auto-open per-song settings so the user can adjust language etc.
        self._on_per_song_settings(new_item.id)

    def _on_retry_item(self, item_id: str):
        """Let a failed or cancelled item wait again (Start All converts it)."""
        self._queue_mgr.retry_item(item_id)
        self._update_queue_buttons()

    def _on_retry_all(self):
        """Let all failed and cancelled items wait again, in queue order, as \u21BB does for each."""
        for item in list(self._queue_mgr.items):
            if item.status in ("failed", "cancelled"):
                self._on_retry_item(item.id)

    def _on_start_all(self):
        """Start processing all pending queue items."""
        if self._queue_mgr.pending_count() == 0:
            self._queue_tab.append_log(
                "[Error] No items in queue. "
                "Drop a file or select a video first."
            )
            self._sidebar.set_active(self._TAB_CONSOLE)
            return

        # Collect and save current config from unified settings tab
        all_settings = self._settings_tab.collect_all()
        self._config.update(all_settings)
        save_config(self._config)
        self._on_settings_saved()

        # Auto-export cookies
        self._auto_export_cookies()

        # Set global config on queue manager and start
        self._queue_mgr.set_global_config(self._config)

        # Set output folder for the Open Folder button
        self._queue_tab.set_output_folder(self._config.get("output_folder", ""))

        # Switch to console tab
        self._sidebar.set_active(self._TAB_CONSOLE)
        self._queue_tab.on_queue_started()
        self._queue_mgr.start_all()

    def _on_queue_started(self):
        """Handle queue batch start."""
        self._bot_detection_handled = False
        self._pot_failure_handled = False
        self._update_queue_buttons()

    def _on_queue_finished(self, failed_count: int, cancelled: bool):
        """Handle queue batch completion."""
        self._queue_tab.on_queue_finished(failed_count, cancelled)
        self._update_queue_buttons()
        if self._queue_file_busy:
            return  # asked after the export or import (see _holding_update_prompt)
        pending, self._app_update_pending = self._app_update_pending, None
        if pending is not None and not self._closing:
            self._ask_to_update(pending)

    def _on_item_status_changed(self, item_id: str, status: str):
        """Update queue buttons when item status changes."""
        self._update_queue_buttons()

    def _update_queue_buttons(self):
        """Sync Start All / Clear button states with queue state."""
        has_pending = self._queue_mgr.pending_count() > 0
        is_running = self._queue_mgr.is_running
        has_retryable = any(item.status in ("failed", "cancelled")
                            for item in self._queue_mgr.items)
        self._sidebar.update_queue_buttons(has_pending, is_running, has_retryable)

    # ── Queue file (kept between sessions, export / import) ───────────

    def _restore_queue(self):
        """Bring back the queue of the last session; it waits for Start All."""
        items, problems, may_save = load_saved_queue(self._queue_file)
        # When the file could neither be read completely nor copied aside, a
        # save would replace what did not come back
        self._queue_saving = may_save
        self._queue_unread = not may_save
        for problem in problems:
            self._queue_tab.append_log(f"[Queue] Saved queue: {problem}")
        if not may_save:
            QMessageBox.warning(
                self,
                "UltraSinger",
                "The queue of the last session could not be restored completely, and its "
                f"file could not be copied aside:\n{self._queue_file}\n\n"
                "So that nothing in it is lost, the queue is saved only once that copy "
                "works (UltraSinger tries again with every change and when it closes). "
                "The songs that did not come back can then be added from the copy with "
                "\u2630 \u2192 Import Queue\u2026 (see the Console tab).",
            )
        if not items:
            return
        self._queue_mgr.add_items(items)
        failed = sum(1 for item in items if item.status == "failed")
        self._queue_tab.append_log(
            f"[Queue] Restored {len(items)} song(s) from the last session"
            + (f" ({failed} of them failed; \u21BB lets a failed song wait again)" if failed else "")
            + ". The queue does not start by itself - press Start All."
        )

    def _schedule_queue_save(self, *_args):
        """Save the queue shortly (a burst of changes, e.g. Clear, is saved once)."""
        if self._queue_unread:
            self._keep_unread_queue()
        if self._queue_saving:
            self._queue_save_timer.start()

    def _keep_unread_queue(self):
        """Copy aside the saved queue that did not come back completely (it could
        not be copied at start); then the queue is saved again."""
        note = keep_unread_queue(self._queue_file)
        if note is None:
            return
        self._queue_unread = False
        self._queue_saving = True
        self._queue_tab.append_log(f"[Queue] {note}")

    def _save_queue(self):
        save_queue(self._queue_file, self._queue_mgr.items)

    def _queue_files_folder(self) -> Path:
        """The folder of the last queue export or import (the home folder at first or when it is gone)."""
        folder = self._config.get("queue_files_folder", "")
        try:
            if folder and Path(folder).is_dir():
                return Path(folder)
        except OSError:
            pass
        return Path.home()

    def _remember_queue_files_folder(self, path: str):
        """The next export or import dialog opens in the folder of ``path``."""
        folder = str(Path(path).parent)
        if folder == self._config.get("queue_files_folder"):
            return
        self._config["queue_files_folder"] = folder
        try:
            save_config(self._config)
        except (OSError, ValueError, TypeError):  # kept for this session; saved on close
            logger.warning("Failed to save the queue files folder", exc_info=True)

    @contextmanager
    def _holding_update_prompt(self):
        """Ask about an update found meanwhile only after the queue file is done.

        The file dialogs and messages run their own event loop; updating from
        there would close the window in the middle of an export or import.
        """
        self._queue_file_busy = True
        try:
            yield
        finally:
            self._queue_file_busy = False
            if not self._queue_mgr.is_running and not self._closing:
                pending, self._app_update_pending = self._app_update_pending, None
                if pending is not None:
                    self._ask_to_update(pending)

    def _on_export_queue(self):
        """Write the songs of the queue that are not finished to a file the user picks."""
        with self._holding_update_prompt():
            self._export_queue()

    def _export_queue(self):
        dialog = QFileDialog(
            self, "Export Queue", str(self._queue_files_folder() / "ultrasinger-queue.json"),
            "Queue Files (*.json);;All Files (*)",
        )
        dialog.setAcceptMode(QFileDialog.AcceptMode.AcceptSave)
        # A name typed without it gets it, and the dialog asks before replacing that file
        dialog.setDefaultSuffix("json")
        path = dialog.selectedFiles()[0] if dialog.exec() and dialog.selectedFiles() else ""
        dialog.deleteLater()
        if not path:
            return
        self._remember_queue_files_folder(path)
        try:
            count = write_queue_file(Path(path), self._queue_mgr.items)
        except (OSError, ValueError, TypeError) as exc:
            logger.warning("Failed to export the queue to %s", path, exc_info=True)
            QMessageBox.warning(
                self, "UltraSinger", f"The queue could not be exported to {path}:\n\n{exc}"
            )
            return
        self._queue_tab.append_log(f"[Queue] Exported {count} song(s) to {path}")

    def _on_import_queue(self):
        """Add the songs of a queue file the user picks (see ``_import_queue``)."""
        with self._holding_update_prompt():
            self._import_queue()

    def _import_queue(self):
        """Add the songs of a queue file the user picks as waiting songs.

        Songs already waiting in the queue with the same settings are skipped;
        the queue does not start by itself.
        """
        path, _ = QFileDialog.getOpenFileName(
            self, "Import Queue", str(self._queue_files_folder()), "Queue Files (*.json);;All Files (*)",
        )
        if not path:
            return
        self._remember_queue_files_folder(path)
        try:
            items, problems = read_queue_file(Path(path), imported=True)
        except (OSError, ValueError) as exc:
            logger.warning("Failed to import the queue from %s: %s", path, exc)
            QMessageBox.warning(
                self, "UltraSinger", f"{path} could not be imported:\n\n{exc}"
            )
            return
        for problem in problems:
            self._queue_tab.append_log(f"[Queue] Import: {problem}")
        added, duplicates = without_duplicates(items, self._queue_mgr.items)
        self._queue_mgr.add_items(added)
        self._queue_tab.append_log(
            f"[Queue] Imported {len(added)} song(s) from {path}"
            + (f"; skipped {duplicates} already waiting in the queue" if duplicates else "")
            + (f"; {len(problems)} note(s) above" if problems else "")
        )
        self._update_queue_buttons()

    # ── Bot detection workaround ──────────────────────────────────────

    _bot_detection_handled = False
    _pot_failure_handled = False

    def _check_for_pot_failure(self, line: str):
        """Translate cryptic PO-token generation failures into actionable advice.

        The provider server can be up (ping OK) while token *generation*
        fails — e.g. a corporate proxy or DNS filter blocking one of the
        Google endpoints the BotGuard flow needs (observed in the field:
        www.google.com/js/th/... answered with 502 by the proxy). yt-dlp
        then prints a warning pointing at the provider's issue tracker,
        which sends users in the wrong direction.

        A provider of another major version than the plugin is refused
        outright (e.g. an outdated build that the update could not rebuild);
        that gets its own advice.
        """
        if "major versions are mismatched" in line:
            if self._pot_failure_handled:
                return
            self._pot_failure_handled = True
            self._queue_tab.append_log(
                "[PO-Token] WARNING: The PO-token provider and the yt-dlp plugin have "
                "different major versions, so the plugin does not use the "
                "provider and downloads fall back to reduced quality. Run "
                "install\\update.bat (Windows) or install/update.sh "
                "(Linux/macOS) - it needs Node.js 22 or newer - and restart "
                "UltraSinger. A provider you start yourself needs the plugin's "
                "version (see the README)."
            )
            return
        if 'Error fetching PO Token from "bgutil' not in line:
            return
        if self._pot_failure_handled:
            return
        self._pot_failure_handled = True
        self._queue_tab.append_log(
            "[PO-Token] WARNING: Token generation is failing even though the provider "
            "server is running. This is usually a network filter blocking "
            "one of the required Google endpoints (jnn-pa.googleapis.com, "
            "www.youtube.com, www.google.com) - common behind corporate "
            "proxies and DNS filters. Downloads fall back to reduced "
            "quality. See the 'Corporate proxy / firewall' section in the "
            "README for the per-host check and whitelist advice; the "
            "server's own log is .potoken/provider.log."
        )

    _BOT_CHECK = (
        "The video platform asked to confirm that this is not a bot. This usually "
        "happens after many downloads from one connection."
    )
    _BOT_CHECK_ADVICE = (
        "Wait a while (some hours) before you convert more videos, or use another "
        "network. Signing in is not needed for downloads."
    )
    _ACCOUNT_RISK = (
        "Downloads with an account's cookies can get that account restricted or "
        "locked: if you sign in again, use at most a throwaway account, never your "
        "main account."
    )

    def _check_for_bot_detection(self, line: str):
        """Explain the platform's bot check (once per queue run).

        The platform asks to confirm that this is not a bot, usually after
        many downloads from one connection; signing in does not help the
        downloads. While signing in is allowed, the browser's cookies and the
        exported cookie file are deleted as well (they are used for the
        downloads), and the browser is reloaded signed out.

        We match on "not a bot" which is the stable, apostrophe-free
        tail of the platform's error message.
        """
        if "not a bot" not in line:
            return
        if self._bot_detection_handled:
            return
        self._bot_detection_handled = True

        signin_allowed = self._config.get("allow_platform_signin", False) is True
        if not signin_allowed:
            logger.warning("Bot check of the video platform (no cookies are used)")
            self._queue_tab.append_log(
                f"[Queue] WARNING: {self._BOT_CHECK} {self._BOT_CHECK_ADVICE}"
            )
            QMessageBox.information(
                self, "UltraSinger", f"{self._BOT_CHECK}\n\n{self._BOT_CHECK_ADVICE}"
            )
            return

        logger.warning("Bot check of the video platform — clearing cookies")

        # 1. Clear in-memory cookies (also wipes the QWebEngine cookie DB)
        self._browser_tab.cookie_manager.clear_all()

        # 2. Delete the exported Netscape cookie file. Conversions and format
        # probes use private copies of it, so their yt-dlp cannot write it back.
        cookie_path = self._config.get("cookie_file", "")
        if cookie_path and remove_cookie_file(cookie_path):
            logger.info("Deleted cookie file: %s", cookie_path)

        # 3. Reload the browser so the user sees a signed-out state
        self._browser_tab._view.reload()

        # 4. Switch to browser tab and inform the user
        self._sidebar.set_active(self._TAB_VIDEO)
        self._queue_tab.append_log(
            f"[Queue] WARNING: {self._BOT_CHECK} The browser's cookies and the cookie "
            f"file were deleted. {self._BOT_CHECK_ADVICE} {self._ACCOUNT_RISK}"
        )
        QMessageBox.information(
            self,
            "UltraSinger",
            f"{self._BOT_CHECK}\n\n"
            "The browser's cookies and the exported cookie file were deleted.\n\n"
            f"{self._BOT_CHECK_ADVICE}\n\n{self._ACCOUNT_RISK}",
        )

    # ── Signing in to the video platform ──────────────────────────────

    def _delete_cookie_file(self):
        """Delete the exported cookie file: it may hold account cookies."""
        cookie_path = self._config.get("cookie_file", "")
        if not cookie_path:
            return
        try:
            exists = Path(cookie_path).exists()
        except OSError:
            exists = True  # let the removal report it
        if exists and remove_cookie_file(cookie_path):
            logger.info("Deleted cookie file (signing in is off): %s", cookie_path)

    def _on_settings_saved(self):
        """The saved settings may have new download limits: the quality badge
        of the video shown names the resolution that is downloaded now."""
        self._browser_tab.refresh_quality_badge()

    def _on_signin_allowed_changed(self, allowed: bool):
        """Apply "Allow signing in to the video platform" at once (the settings
        tab has saved it)."""
        self._config["allow_platform_signin"] = allowed
        self._browser_tab.set_signin_allowed(allowed)
        self._queue_mgr.set_signin_allowed(allowed)
        if allowed:
            self._queue_tab.append_log(
                "[GUI] Signing in to the video platform is allowed: the browser's "
                "cookies go to the downloads. Use at most a throwaway account."
            )
            return
        self._delete_cookie_file()
        self._queue_tab.append_log(
            "[GUI] Signing in to the video platform is off: the account cookies were "
            "deleted from the browser, and downloads get no cookies."
            + (" The conversion that runs now keeps the cookies it started with."
               if self._queue_mgr.is_running else "")
        )

    def _show_signin_setting(self):
        """Show the setting that allows signing in (the browser's notice links to it)."""
        self._sidebar.set_active(self._TAB_SETTINGS)
        self._settings_tab.show_signin_switch()

    def _auto_export_cookies(self):
        """Export browser cookies to file if available (only while signing in is allowed)."""
        if self._config.get("allow_platform_signin", False) is not True:
            return
        cookie_path = self._config.get("cookie_file", "")
        if cookie_path and self._browser_tab.cookie_manager.has_video_cookies:
            try:
                self._browser_tab.cookie_manager.export_netscape(cookie_path)
                logger.info("Cookies exported to %s", cookie_path)
            except OSError:
                logger.warning(
                    "Failed to export cookies to %s", cookie_path,
                    exc_info=True,
                )

    def closeEvent(self, event):
        """Save configuration and queue and shut down the browser cleanly on close.

        The browser must be shut down explicitly so Chromium's renderer
        subprocess can flush cookies and persistent storage to disk
        before the process exits.  Without this, the subprocess stays
        alive and locks the database files, preventing persistence.

        Running work is cancelled and its threads are joined before the
        window goes: a QThread destroyed while it runs aborts the application.
        """
        if self._settings_tab.is_ytdlp_update_running:
            # Stopping 'uv lock' / 'uv sync' halfway can break the installation
            QMessageBox.information(
                self,
                "UltraSinger",
                "yt-dlp is being updated. Please close UltraSinger when the update "
                "has finished (1-2 minutes).",
            )
            event.ignore()
            return

        if self._queue_mgr.is_running:
            answer = QMessageBox.question(
                self,
                "UltraSinger",
                "A conversion is still running. Quit anyway and cancel it?\n\n"
                "The song it is working on is not finished.",
                QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
                QMessageBox.StandardButton.No,
            )
            if answer != QMessageBox.StandardButton.Yes:
                event.ignore()
                return

        training = self._training
        if training.is_running:
            answer = QMessageBox.question(
                self,
                "UltraSinger",
                "A model is still being trained. Quit anyway and stop the training?\n\n"
                "Starting it again later continues an extraction where it stopped; the "
                "training itself starts over.",
                QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
                QMessageBox.StandardButton.No,
            )
            if answer != QMessageBox.StandardButton.Yes:
                event.ignore()
                return

        try:
            all_settings = self._settings_tab.collect_all()
            all_settings.update(training.values())
            self._config.update(all_settings)
            save_config(self._config)
        except (OSError, ValueError, TypeError):
            logger.warning("Failed to save config on close", exc_info=True)

        # Keep the queue for the next start. Saved now, before the shutdown
        # below cancels its songs, and not again: they come back waiting.
        self._queue_save_timer.stop()
        if self._queue_unread:
            self._keep_unread_queue()
        saving = self._queue_saving
        self._queue_saving = self._queue_unread = False
        if saving:
            self._save_queue()
        else:
            logger.warning("The queue is not saved: %s could not be copied aside", self._queue_file)

        # Cancel the conversion queue (runner and pre-download) and join its threads
        self._queue_mgr.shutdown()

        # Let model list fetches end (they time out after a few seconds) and
        # start no new ones, e.g. when the hiding window ends a field edit
        shut_down_model_fetches()

        # Stop a pending provider start / the server we launched
        self._shutdown_potoken_provider()

        # Stop a pending yt-dlp update check
        self._shutdown_ytdlp_update_check()

        # Stop a running UltraSinger update check
        self._shutdown_app_update_check()

        # Stop a running model training (its subprocess tree)
        training.shutdown()

        # Stop a running download of the note model (what arrived is kept)
        if self._note_models is not None:
            self._note_models.shutdown()

        # Shut down the browser engine so Chromium can flush cookies
        self._browser_tab.shutdown()

        # "Update Now": the update script starts once everything is saved and
        # stopped; it stops what is left of this instance and starts it again
        if self._update_on_close:
            from .app_updater import start_update, update_script, repo_root

            if not start_update():
                QMessageBox.warning(
                    self,
                    "UltraSinger Update",
                    "The update could not be started. Please run "
                    f"{update_script(repo_root())} yourself.",
                )

        super().closeEvent(event)


def _validate_ultrastar_txt(txt_path: Path) -> tuple[str, str]:
    """Validate an UltraStar TXT file and extract its title.

    Returns (title, error_message).  If error_message is non-empty,
    the file should not be queued.
    """
    try:
        # Try UTF-8 first, fall back to latin-1
        try:
            lines = txt_path.read_text(encoding="utf-8").splitlines()
        except UnicodeDecodeError:
            lines = txt_path.read_text(encoding="latin-1").splitlines()
    except OSError as e:
        return "", f"Cannot read {txt_path.name}: {e}"

    # Check it looks like an UltraStar file (has # tags)
    tags = {}
    for line in lines:
        if not line.startswith("#"):
            break
        if ":" in line:
            key, _, value = line[1:].partition(":")
            tags[key.strip().upper()] = value.strip()

    if not tags:
        return "", f"{txt_path.name} does not appear to be an UltraStar TXT file."

    # Extract title
    title = tags.get("TITLE", txt_path.stem)
    artist = tags.get("ARTIST", "")
    display_title = f"{artist} - {title}" if artist else title

    # Check for referenced media files relative to the TXT
    txt_dir = txt_path.parent
    media_keys = ["MP3", "AUDIO", "VIDEO"]
    found_media = False
    for key in media_keys:
        if key in tags:
            media_path = txt_dir / tags[key]
            if media_path.exists():
                found_media = True
            else:
                return "", (
                    f"{txt_path.name}: referenced {key} file "
                    f"'{tags[key]}' not found in {txt_dir}"
                )

    if not found_media:
        return "", (
            f"{txt_path.name}: no #MP3, #AUDIO, or #VIDEO tag found. "
            "UltraSinger needs a media file reference."
        )

    return display_title, ""
