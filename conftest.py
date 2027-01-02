# Suppress noisy third-party warnings at import time.
import threading
import warnings

import musicbrainzngs
import pytest

warnings.filterwarnings("ignore", module="requests")
warnings.filterwarnings("ignore", module="pyannote")
warnings.filterwarnings("ignore", message="In 2\\.9.*torchaudio")

# Keep every test away from the user's own settings.
#
# The GUI saves its settings to ~/.ultrasinger/config.json and its secrets to the
# system keyring. A test that saves without redirecting both (e.g. one that only
# moves the settings folder) would overwrite the settings of whoever runs the
# tests and delete their stored API keys. Each test gets its own settings folder
# and an in-memory keyring; tests that redirect them themselves still do.


class _MemoryKeyring:
    """The part of the keyring module the GUI uses, kept in memory."""

    def __init__(self):
        self._store = {}

    def get_password(self, service, key):
        return self._store.get((service, key))

    def set_password(self, service, key, value):
        self._store[(service, key)] = value

    def delete_password(self, service, key):
        self._store.pop((service, key), None)

    def get_keyring(self):
        return self


class _NoSongDatabase:
    """No test asks the real song database or its cover archive: a request
    that no test stands in for fails at once (instead of waiting minutes for a
    busy server), and fails the test also where the code goes on without an
    answer. For the whole run, so that a lookup that a test left running in
    the background (the GUI's) cannot ask it either."""

    def open(self, request, *args, **kwargs):
        # (with the thread: a lookup that an earlier test left running is told apart)
        _ASKED_SONG_DATABASE.append((threading.current_thread().name, getattr(request, "full_url", request)))
        raise AssertionError("a test asked the real song database")


_ASKED_SONG_DATABASE = []
musicbrainzngs.compat.build_opener = lambda *args, **kwargs: _NoSongDatabase()


@pytest.fixture(autouse=True)
def _private_settings(tmp_path_factory, monkeypatch):
    import importlib

    folder = tmp_path_factory.mktemp("settings")
    keyring = _MemoryKeyring()
    # Tests import the GUI both as src.gui and (src is on the path) as gui:
    # two copies of each module, both get redirected
    for package in ("src.gui", "gui"):
        try:
            config_module = importlib.import_module(f"{package}.config")
            secrets_module = importlib.import_module(f"{package}.secrets")
        except ImportError:  # without the GUI dependencies
            continue
        monkeypatch.setattr(config_module, "_CONFIG_DIR", folder)
        monkeypatch.setattr(config_module, "_CONFIG_FILE", folder / "config.json")
        # The window deletes an exported cookie file while signing in is off
        monkeypatch.setitem(config_module._DEFAULTS, "cookie_file", str(folder / "cookies.txt"))
        monkeypatch.setattr(secrets_module, "_keyring_mod", keyring)
        monkeypatch.setattr(secrets_module, "_keyring_available", True)
    # The lyrics sources of the user are programs in the settings folder: no test runs them
    for package in ("src.modules", "modules"):
        try:
            sources_module = importlib.import_module(f"{package}.lyrics_sources")
        except ImportError:
            continue
        monkeypatch.setattr(sources_module, "_SETTINGS_DIR", folder)
        monkeypatch.setattr(sources_module, "_loaded_sources", {})
    # The turn file of the song database's requests, the song names found for
    # videos, the locks of their lookups and the id of the installation lie in
    # the settings folder as well; no test waits for a turn, and each test has
    # an id of its own
    for package in ("src.modules", "modules"):
        for name in ("song_database_limit", "song_name_memory", "song_lookup", "instance_id"):
            try:
                module = importlib.import_module(f"{package}.{name}")
            except ImportError:
                continue
            monkeypatch.setattr(module, "settings_dir", lambda: folder)
            if name == "instance_id":
                monkeypatch.setattr(module, "_id", None)
            if name == "song_database_limit":
                monkeypatch.setattr(module.song_database, "interval", 0.0)
    # The downloadable note model of the user, the consent to its licence, and its server
    for package in ("src.modules", "modules"):
        try:
            store_module = importlib.import_module(f"{package}.note_models.store")
        except ImportError:
            continue
        monkeypatch.setattr(store_module, "settings_dir", lambda: folder)
        monkeypatch.setattr(store_module, "cache_root", lambda: folder / "cache")
        monkeypatch.setattr(store_module, "HUB_URL", "http://127.0.0.1:9")
    # No test asks the real song database (see _NoSongDatabase)
    del _ASKED_SONG_DATABASE[:]
    yield
    assert not _ASKED_SONG_DATABASE, f"the test asked the real song database: {_ASKED_SONG_DATABASE}"
