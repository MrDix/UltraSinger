"""The Note Models card, the window of the downloadable model and its consent, the runner and the queue file."""

import json
import os
import subprocess
import sys
import threading
import time
from pathlib import Path
from unittest.mock import ANY

import pytest

pytest.importorskip("PySide6.QtWidgets", exc_type=ImportError)

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtWidgets import QApplication, QDialog, QLabel, QMessageBox, QPushButton

from modules import proxy_setup
from modules.note_models import choice, entry, melody, store
from src.gui import note_models_dialog, queue_file
from src.gui.config import _DEFAULTS
from src.gui.note_models_dialog import ConsentDialog, NoteModelsWindow, proxies_of
from src.gui.settings_dialog import PerSongSettingsDialog, ReadOnlySettingsDialog
from src.gui.settings_tab import ConversionSettingsForm
from src.gui import ultrasinger_runner
from src.gui.ultrasinger_runner import UltraSingerRunner
from src.UltraSinger import init_settings

_app = QApplication.instance() or QApplication([])


@pytest.fixture
def state(monkeypatch):
    current = {"state": store.MISSING}
    monkeypatch.setattr(store, "state", lambda: current["state"])
    return lambda value: current.update(state=value)


def _until(condition, seconds=10):
    end = time.monotonic() + seconds
    while not condition():
        assert time.monotonic() < end, "did not happen"
        _app.processEvents()
        time.sleep(0.005)


def _args(config):
    return UltraSingerRunner().build_args(ConversionSettingsForm(config).collect_config(), "test.mp3")


# ── Settings ─────────────────────────────────────────────────────────────


def test_by_default_no_argument():
    assert (_DEFAULTS["note_model"], _DEFAULTS["disable_second_pitch"]) == ("auto", False)
    args = _args({})
    assert not [arg for arg in args if "note_model" in arg or "second_pitch" in arg]


@pytest.mark.parametrize("value", choice.NOTE_MODEL_CHOICES)
def test_round_trip_to_the_conversion(state, value):
    state(store.READY)
    args = _args({"note_model": value, "disable_second_pitch": True})
    try:
        settings = init_settings(args[args.index("-i"):])
        assert (settings.note_model, settings.second_pitch) == (value, False)
    finally:
        init_settings(["-i", "test.mp3"])


def test_an_unknown_value_is_the_default():
    assert ConversionSettingsForm({"note_model": "x"}).collect_config()["note_model"] == "auto"
    assert "--note_model" not in UltraSingerRunner().build_args({**_DEFAULTS, "note_model": "--x"}, "test.mp3")


def test_the_repository_is_only_asked_when_something_is_taken_from_it():
    config = {**_DEFAULTS, "segmentation_model_repo": "a/b", "pitch_context": "off",
              "disable_chart_confidence": True, "disable_singing_aligner": True}

    def used(**values):
        return "--segmentation_model_repo" in UltraSingerRunner().build_args({**config, **values}, "test.mp3")

    assert used() and used(note_model="sheetsage2")
    assert not used(segmentation_model="m.pt")
    assert used(segmentation_model="m.pt", note_model="repository")
    assert not used(note_model="none")
    assert used(note_model="none", repository_plugins=True)


def test_the_card_shows_the_state(state):
    form = ConversionSettingsForm({}, allow_training=True)
    index = form._note_model.findData("sheetsage2")
    for now, text, item, enabled in (
            (store.MISSING, "Not downloaded", "SheetSage2 (not downloaded)", False),
            (store.UNFINISHED, "The download is not finished", "SheetSage2 (not ready)", False),
            (store.NO_CONSENT, "Downloaded, but the licence is not accepted", "SheetSage2 (not ready)", False),
            (store.READY, "Downloaded and ready", "SheetSage2", True)):
        state(now)
        form.refresh_note_models()
        assert form._note_model_state.text() == text
        assert form._note_model.itemText(index) == item
        assert form._note_model.model().item(index).isEnabled() is enabled


def test_manage_only_on_the_settings_page():
    def buttons(form):
        return [button for button in form.findChildren(QPushButton)
                if button.text() == "Manage..." and "licence" in button.toolTip()]
    form = ConversionSettingsForm({}, allow_training=True)
    asked = []
    form.note_models_requested.connect(lambda: asked.append(True))
    button, = buttons(form)
    button.click()
    assert asked == [True]
    dialog = PerSongSettingsDialog(dict(_DEFAULTS), {}, [])
    assert buttons(dialog) == []


def test_the_settings_of_one_song():
    dialog = PerSongSettingsDialog({**_DEFAULTS, "llm_provider_id": ""}, {}, [])
    assert dialog.get_overrides() == {}
    dialog._form._set_note_model("none")
    dialog._form._second_pitch.setChecked(False)
    assert dialog.get_overrides() == {"note_model": "none", "disable_second_pitch": True}
    shown = ReadOnlySettingsDialog({**_DEFAULTS, "note_model": "none"}, [])
    form = shown.findChild(ConversionSettingsForm)
    assert form._note_model.currentData() == "none" and not form._note_model.isEnabled()


def test_tooltips_explain_the_settings():
    form = ConversionSettingsForm({}, allow_training=True)
    assert "word timing" in form._note_model.toolTip() and "Automatic" in form._note_model.toolTip()
    assert "takes the pitch" in form._second_pitch.toolTip()


# ── Queue files ──────────────────────────────────────────────────────────


def test_an_own_queue_file_keeps_the_settings():
    settings = {"note_model": "sheetsage2", "disable_second_pitch": True}
    assert queue_file._stored_settings(settings) == settings


def test_an_imported_queue_file_can_only_switch_the_models_off():
    check = queue_file._checked_setting
    for value in ("auto", "own", "repository", "sheetsage2", "../x", 1, True):
        assert check("note_model", value, imported=True) == (None, ANY)
    assert check("note_model", "none", imported=True) == ("none", None)
    assert check("disable_second_pitch", True, imported=True) == (True, None)
    assert check("disable_second_pitch", False, imported=True) == (None, ANY)
    for key in ("download_note_model", "accept_note_model_license", "model_consents"):
        assert check(key, "CC BY-NC 4.0", imported=True) == (None, ANY)


# ── Consent ──────────────────────────────────────────────────────────────


def _texts(widget):
    return " ".join(label.text() for label in widget.findChildren(QLabel))


def test_the_consent_names_both_works_and_the_terms():
    dialog = ConsentDialog()
    text = _texts(dialog)
    for part in entry.PARTS:
        assert part.name in text and part.url in text and part.authors in text
    assert entry.LICENCE_URL in text and entry.CONSENT in text and entry.CONDITIONS in text
    assert "private" not in text


def test_the_consent_needs_the_tick():
    dialog = ConsentDialog()
    assert not dialog._download.isEnabled() and not dialog._agree.isChecked()
    dialog.accept()
    assert dialog.result() != QDialog.DialogCode.Accepted
    dialog._agree.setChecked(True)
    assert dialog._download.isEnabled()
    dialog._download.click()
    assert dialog.result() == QDialog.DialogCode.Accepted


# ── The window ───────────────────────────────────────────────────────────


@pytest.fixture
def window(state, monkeypatch):
    windows = []

    def make(answer=None, download=None, config=None):
        monkeypatch.setattr(ConsentDialog, "exec", lambda self: (
            QDialog.DialogCode.Accepted if answer else QDialog.DialogCode.Rejected))
        monkeypatch.setattr(store, "download", download or (lambda *args: pytest.fail("downloaded")))
        made = NoteModelsWindow(lambda: config or {})
        made.show()
        windows.append(made)
        return made
    yield make
    for made in windows:
        made.shutdown()


def test_without_the_consent_nothing_is_downloaded(window):
    shown = window(answer=False)
    shown._start.click()
    assert not shown.is_running and not store.has_consent()


def test_a_download_with_progress(window, state, monkeypatch):
    monkeypatch.setattr(proxy_setup, "USER_PROXIES", {"http": "http://own:1", "no": ".own"})
    go, called = threading.Event(), []

    def download(progress, cancelled, proxies):
        called.append(proxies)
        progress(entry.TOTAL_BYTES // 2)
        go.wait(10)
        state(store.READY)

    shown = window(answer=True, download=download, config={"proxy_mode": "manual", "proxy_url": "http://p:1",
                                                                "proxy_no_proxy": ".hub"})
    changed, ended = [], []
    shown.changed.connect(lambda: changed.append(True))
    shown.ended.connect(ended.append)
    assert shown._start.text() == "Download..." and not shown._delete.isVisible()
    shown._start.click()
    assert store.has_consent() and shown.is_running
    _until(lambda: shown._bar.value() == 500)
    assert "1.4 GB of 2.8 GB" in shown._status.text()
    assert shown._cancel.isVisible() and not shown._start.isVisible()
    shown.close()  # goes on
    assert shown.is_running
    go.set()
    _until(lambda: not shown.is_running)
    assert called == [{"http": "http://p:1", "https": "http://p:1", "no": ".own,.hub,localhost,127.0.0.1,::1"}]
    assert changed == [True] and ended == ["SheetSage2 is downloaded."]
    assert shown._status.text().startswith("Downloaded and ready")


def test_stop_and_go_on(window, state):
    def download(progress, cancelled, proxies):
        while not cancelled():
            time.sleep(0.005)
        raise store.Cancelled("stopped")

    store.give_consent()
    shown = window(download=download)
    shown._start.click()
    state(store.UNFINISHED)
    shown._cancel.click()
    _until(lambda: not shown.is_running)
    assert "what arrived is kept" in shown._status.text() and shown._start.text() == "Continue Download"
    shown._start.click()
    assert shown.is_running
    shown.shutdown()  # the app closes
    _until(lambda: not shown.is_running)


@pytest.mark.parametrize("problem, told", [(store.StoreError("a <b>bad</b> file"), "a &lt;b&gt;bad"),
                                           (RuntimeError("unexpected"), "unexpected")])
def test_a_failure_is_shown(window, problem, told):
    def download(*args):
        raise problem

    store.give_consent()
    shown = window(download=download)
    shown._start.click()
    _until(lambda: not shown.is_running)
    assert told in shown._status.text() and shown._start.isVisible()


def test_files_that_are_there_only_need_the_consent(window, state):
    state(store.NO_CONSENT)
    shown = window(answer=True)
    assert shown._start.text() == "Agree to the Licence..."
    give = store.give_consent
    store.give_consent = lambda: (give(), state(store.READY))
    try:
        shown._start.click()
    finally:
        store.give_consent = give
    assert not shown.is_running and not shown._start.isVisible()


def test_delete_asks_first(window, state, monkeypatch):
    state(store.READY)
    removed = []
    monkeypatch.setattr(store, "remove", lambda: (removed.append(True), state(store.MISSING)))
    shown = window()
    monkeypatch.setattr(note_models_dialog.QMessageBox, "question",
                        lambda *args: QMessageBox.StandardButton.No)
    shown._delete.click()
    assert removed == []
    monkeypatch.setattr(note_models_dialog.QMessageBox, "question",
                        lambda *args: QMessageBox.StandardButton.Yes)
    shown._delete.click()
    assert removed == [True] and shown._start.isVisible() and not shown._delete.isVisible()


def test_proxies():
    assert proxies_of({"proxy_mode": "system", "proxy_url": "http://p:1"}) is None
    assert proxies_of({"proxy_mode": "manual", "proxy_url": ""}) is None
    assert proxies_of({"proxy_mode": "none"}) == {}


def test_the_exceptions_are_the_users_own_and_those_shown_now(monkeypatch):
    # (what the GUI wrote into its environment when it started is neither)
    for name in ("no_proxy", "NO_PROXY"):
        monkeypatch.setenv(name, ".own,.removed-since")
    monkeypatch.setattr(proxy_setup, "USER_PROXIES", {"http": "http://own:1", "no": ".own"})
    config = {"proxy_mode": "manual", "proxy_url": "http://p:1"}
    assert proxies_of(config)["no"] == ".own,localhost,127.0.0.1,::1"
    assert proxies_of({**config, "proxy_no_proxy": ".new, .own"})["no"] == ".own,.new,localhost,127.0.0.1,::1"


OWN = {"http": "http://me:pw@own:1", "no": ".own"}


@pytest.mark.parametrize("before, own", [
    ({"HTTP_PROXY": OWN["http"], "NO_PROXY": ".own"}, OWN),
    ({}, {}),
    # A GUI that the update started again inherits what the one before wrote
    ({"HTTP_PROXY": "http://gui:1", "NO_PROXY": ".gui", "ULTRASINGER_USER_PROXIES": json.dumps(OWN)}, OWN),
    ({"HTTP_PROXY": "http://gui:1", "NO_PROXY": ".gui", "ULTRASINGER_USER_PROXIES": "{}"}, {}),
    ({"NO_PROXY": ".own", "ULTRASINGER_USER_PROXIES": "damaged"}, {"no": ".own"})])
def test_the_users_own_proxies_are_read_before_the_gui_writes_its_own(before, own):
    code = ("import json, os; from pathlib import Path; from modules import proxy_setup\n"
            "proxy_setup.apply_proxy_config({'proxy_mode': 'manual', 'proxy_url': 'http://p:1', 'proxy_no_proxy': '.gui'})\n"
            "from gui.ultrasinger_runner import child_env\n"
            "assert os.environ['HTTP_PROXY'] == 'http://p:1' and '.gui' in os.environ['NO_PROXY']\n"
            "assert proxy_setup.USER_PROXIES_ENV not in child_env(Path('.'))\n"
            "print(json.dumps(proxy_setup.USER_PROXIES))")
    env = {name: value for name, value in os.environ.items() if not name.lower().endswith("_proxy")}
    out = subprocess.run([sys.executable, "-c", code], cwd=Path(__file__).resolve().parents[2] / "src", env=env | before,
                         capture_output=True, text=True, timeout=60)
    assert out.returncode == 0 and json.loads(out.stdout) == own, out.stderr


def test_a_consent_that_cannot_be_saved_starts_no_download(window, monkeypatch):
    def fails():
        raise store.StoreError("the disk is full")
    monkeypatch.setattr(store, "give_consent", fails)
    shown = window(answer=True)
    shown._start.click()
    assert not shown.is_running and "the disk is full" in shown._status.text()


def test_the_secrets_the_gui_hands_to_a_conversion_do_not_reach_the_model(monkeypatch):
    names = [value for name, value in vars(ultrasinger_runner).items()
             if name.endswith("_ENV") and isinstance(value, str)]
    assert len(names) >= 5
    for name in names:
        monkeypatch.setenv(name, "hidden-value")
    assert "hidden-value" not in melody._environment().values()
