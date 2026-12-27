"""The download, the consent and the check of the note model's files, against a server on this computer."""

import errno
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import threading
import urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest

from modules import proxy_setup
from modules.note_models import entry, store

SRC = Path(__file__).resolve().parents[3] / "src"
CONTENT = {
    "sheetsage2/code.py": b"answer = 42\n",
    "sheetsage2/LICENSE": b"licence text",
    "mert2/weights.safetensors": bytes(range(256)) * 90,  # 23 kB: several chunks
}


class _Server(ThreadingHTTPServer):
    """Serves CONTENT; ``mode`` makes it misbehave, ``asked`` keeps (path, Range)."""
    daemon_threads = True

    def __init__(self):
        super().__init__(("127.0.0.1", 0), _Handler)
        self.mode, self.asked, self.failures = "", [], 0


class _Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"  # (the client closes first: no reset of the connection cuts the answer)

    def do_GET(self):
        server, wanted = self.server, self.headers.get("Range")
        name = self.path.rsplit("/", 1)[1]
        server.asked.append((self.path, wanted))
        data = next(content for target, content in CONTENT.items() if target.endswith("/" + name))
        mode = server.mode if name == "weights.safetensors" else ""
        if mode == "error":
            return self.send_error(503)
        if mode == "missing":
            return self.send_error(404)
        if mode == "range refused" and wanted:
            return self.send_error(416)
        if mode == "wrong":
            data = b"x" + data[1:]
        if mode == "larger":
            data += b"more"
        start = int(re.match(r"bytes=(\d+)-", wanted)[1]) if wanted and mode != "no range" else 0
        self.send_response(206 if start else 200)
        self.send_header("Content-Length", str(len(data) - start))
        if start:
            told = start + 1 if mode == "other part" else start
            self.send_header("Content-Range", f"bytes {told}-{len(data) - 1}/{len(data)}")
        self.end_headers()
        end = len(data)
        if server.failures:  # the connection breaks off on the way
            server.failures -= name == "weights.safetensors"
            end = start + 7_000 if name == "weights.safetensors" else end
        self.wfile.write(data[start:end])

    def log_message(self, *args):
        pass


@pytest.fixture
def server(monkeypatch):
    files = tuple(entry.ModelFile(f"owner/{target.split('/')[0]}", "rev1", target.split("/")[1], target,
                                  len(content), hashlib.sha256(content).hexdigest())
                  for target, content in CONTENT.items())
    monkeypatch.setattr(entry, "FILES", files)
    monkeypatch.setattr(entry, "TOTAL_BYTES", sum(file.size for file in files))
    monkeypatch.setattr(store, "RETRY_PAUSE_S", 0)
    monkeypatch.setattr(store, "CHUNK", 1000)
    monkeypatch.setattr(proxy_setup, "USER_PROXIES", {"no": "127.0.0.1"})
    server = _Server()
    threading.Thread(target=server.serve_forever, daemon=True).start()
    monkeypatch.setattr(store, "HUB_URL", f"http://127.0.0.1:{server.server_port}")
    yield server
    server.shutdown()
    server.server_close()


@pytest.fixture
def consent():
    store.give_consent()


def _part():
    return store.model_dir() / "mert2" / "weights.safetensors.part"


def _downloaded():
    return {target: (store.model_dir() / target).read_bytes() for target in CONTENT} == CONTENT


def _stop_after(size):
    done = []
    return done.append, lambda: bool(done) and done[-1] >= size


# ── Consent ──────────────────────────────────────────────────────────────


def test_no_request_without_consent(server):
    with pytest.raises(store.NoConsent):
        store.download()
    assert server.asked == []
    assert store.state() == store.MISSING


def test_consent_is_kept_and_asked_again_when_the_terms_change(monkeypatch):
    assert not store.has_consent()
    store.give_consent()
    assert store.has_consent()
    monkeypatch.setattr(entry, "CONSENT_VERSION", entry.CONSENT_VERSION + 1)
    assert not store.has_consent()
    store.give_consent()
    assert store.has_consent()
    monkeypatch.setattr(entry, "LICENCE_SHA256", "other")
    assert not store.has_consent()


@pytest.mark.parametrize("text", ["", "[]", "{", '{"sheetsage2": true}', '{"sheetsage2": {"version": 1}}'])
def test_a_damaged_consent_file_is_no_consent(text):
    store.give_consent()
    (store.settings_dir() / store.CONSENT_FILE_NAME).write_text(text, encoding="utf-8")
    assert not store.has_consent()


def test_a_consent_that_cannot_be_saved_is_an_error_and_no_consent(monkeypatch):
    def full(*args):
        raise OSError(errno.ENOSPC, "No space left on device")
    monkeypatch.setattr(store.os, "replace", full)
    with pytest.raises(store.StoreError, match="could not be saved .*No space left"):
        store.give_consent()
    assert not store.has_consent() and list(store.settings_dir().glob("model_consents*")) == []


def test_files_without_consent_are_not_used(server, consent):
    store.download()
    (store.settings_dir() / store.CONSENT_FILE_NAME).unlink()
    assert store.state() == store.NO_CONSENT
    with pytest.raises(store.NoConsent):
        store.read_checked()


# ── Download ─────────────────────────────────────────────────────────────


def test_download_from_the_pinned_revisions(server, consent):
    progress = []
    store.download(progress.append)
    assert _downloaded()
    assert store.state() == store.READY
    assert progress == sorted(progress) and progress[-1] == entry.TOTAL_BYTES
    assert [path for path, _ in server.asked] == [
        "/owner/sheetsage2/resolve/rev1/code.py", "/owner/sheetsage2/resolve/rev1/LICENSE",
        "/owner/mert2/resolve/rev1/weights.safetensors"]
    assert json.loads((store.model_dir() / "installed.json").read_text())["revision"] == entry.REVISION


def test_a_complete_model_is_not_requested_again(server, consent):
    store.download()
    server.asked.clear()
    store.download()
    assert server.asked == []
    assert store.state() == store.READY


def test_a_stopped_download_goes_on_where_it_was(server, consent):
    progress, cancelled = _stop_after(10_000)
    with pytest.raises(store.Cancelled):
        store.download(progress, cancelled)
    size = _part().stat().st_size
    assert 0 < size < len(CONTENT["mert2/weights.safetensors"])
    assert store.state() == store.UNFINISHED
    server.asked.clear()
    store.download()
    assert server.asked == [("/owner/mert2/resolve/rev1/weights.safetensors", f"bytes={size}-")]
    assert _downloaded() and not _part().exists()


@pytest.mark.parametrize("mode", ["no range", "range refused"])
def test_a_server_that_cannot_go_on_sends_the_file_again(server, consent, mode):
    progress, cancelled = _stop_after(10_000)
    with pytest.raises(store.Cancelled):
        store.download(progress, cancelled)
    server.mode = mode
    store.download()
    assert _downloaded()


def test_a_broken_connection_is_taken_up_again(server, consent):
    server.failures = 2
    store.download()
    assert _downloaded()
    assert [wanted for path, wanted in server.asked if "weights" in path] == [None, "bytes=7000-", "bytes=14000-"]


def test_a_connection_that_keeps_breaking_is_an_error_and_keeps_what_arrived(server, consent, monkeypatch):
    monkeypatch.setattr(store, "TRIES", 2)
    server.failures = 2
    with pytest.raises(store.StoreError, match="what arrived is kept"):
        store.download()
    assert _part().stat().st_size == 14_000
    store.download()
    assert _downloaded()


@pytest.mark.parametrize("mode, message, requests", [
    ("error", "HTTP 503", store.TRIES), ("missing", "HTTP 404", 1)])
def test_an_error_of_the_server(server, consent, mode, message, requests):
    server.mode = mode
    with pytest.raises(store.StoreError, match=message):
        store.download()
    assert len([path for path, _ in server.asked if "weights" in path]) == requests
    assert store.state() == store.UNFINISHED


@pytest.mark.parametrize("mode, message", [("wrong", "checksum is wrong"), ("larger", "larger than it should be")])
def test_another_file_than_the_listed_one_is_deleted(server, consent, mode, message):
    server.mode = mode
    with pytest.raises(store.StoreError, match=message):
        store.download()
    assert not _part().exists() and not (store.model_dir() / "mert2/weights.safetensors").exists()
    assert store.state() == store.UNFINISHED


def test_another_part_than_the_one_asked_for_is_not_joined(server, consent):
    progress, cancelled = _stop_after(10_000)
    with pytest.raises(store.Cancelled):
        store.download(progress, cancelled)
    server.mode = "other part"
    with pytest.raises(store.StoreError, match="another part"):
        store.download()
    server.mode = ""
    store.download()
    assert _downloaded()


def test_no_connection(consent, monkeypatch):
    monkeypatch.setattr(store, "RETRY_PAUSE_S", 0)
    monkeypatch.setattr(store, "TRIES", 1)
    with pytest.raises(store.StoreError, match="the connection failed"):
        store.download(proxies={})


def test_too_little_space_is_told_before_any_request(server, consent, monkeypatch):
    monkeypatch.setattr(shutil, "disk_usage", lambda path: shutil._ntuple_diskusage(10**9, 10**9, 1000))
    with pytest.raises(store.StoreError, match="not enough free space"):
        store.download()
    assert server.asked == []


def test_a_disk_that_gets_full(server, consent, monkeypatch):
    class Full:
        def __init__(self, file):
            self.file = file

        def __enter__(self):
            return self

        def __exit__(self, *args):
            self.file.close()

        def write(self, data):
            raise OSError(errno.ENOSPC, "No space left on device")

    monkeypatch.setattr(store, "open", lambda path, mode="r": Full(open(path, mode)) if "r" not in mode
                        else open(path, mode), raising=False)
    with pytest.raises(store.StoreError, match="is full"):
        store.download()


def test_a_second_process_does_not_download_at_the_same_time(server, consent):
    lock = store._root().with_suffix(".lock")
    lock.parent.mkdir(parents=True)
    code = ("import sys; from modules.file_lock import locked_file\n"
            "with locked_file(sys.argv[1], timeout=5):\n    print('locked', flush=True); sys.stdin.readline()\n")
    other = subprocess.Popen([sys.executable, "-c", code, str(lock)], cwd=SRC, stdin=subprocess.PIPE,
                             stdout=subprocess.PIPE, text=True, env={**os.environ, "PYTHONPATH": str(SRC)})
    try:
        assert other.stdout.readline().strip() == "locked"
        for action in (store.download, store.remove):
            with pytest.raises(store.StoreError, match="already"):
                action()
        assert server.asked == []
    finally:
        other.communicate("\n", timeout=30)
    store.download()
    assert _downloaded()


# ── Check and removal ────────────────────────────────────────────────────


def test_the_code_is_handed_out_as_it_was_checked(server, consent):
    store.download()
    assert store.read_checked() == {"code": CONTENT["sheetsage2/code.py"]}


@pytest.mark.parametrize("target", list(CONTENT))
def test_a_changed_file_is_not_used(server, consent, target):
    store.download()
    path = store.model_dir() / target
    path.write_bytes(b"#" + path.read_bytes()[1:])  # (as long as before)
    assert store.state() == store.READY  # only the contents tell
    with pytest.raises(store.StoreError, match="checksum"):
        store.read_checked()
    store.download()  # brings the listed file again
    assert store.read_checked()


def test_a_missing_file_is_an_unfinished_download(server, consent):
    store.download()
    (store.model_dir() / "sheetsage2/LICENSE").unlink()
    assert store.state() == store.UNFINISHED
    with pytest.raises(store.StoreError, match="not downloaded"):
        store.read_checked()


def test_remove_deletes_every_revision_and_keeps_the_consent(server, consent):
    store.download()
    old = store.model_dir().with_name("older") / "file"
    old.parent.mkdir()
    old.write_bytes(b"x")
    store.remove()
    assert store.state() == store.MISSING and not old.exists()
    assert store.has_consent()
    store.remove()  # nothing there: no error


def test_a_new_revision_replaces_the_old_one(server, consent, monkeypatch, tmp_path):
    store.download()
    old = store.model_dir()
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    (elsewhere / "file").write_bytes(b"x")
    link = old.with_name("link")
    if sys.platform == "win32":  # (a junction needs no special rights)
        import _winapi
        _winapi.CreateJunction(str(elsewhere), str(link))
    else:
        link.symlink_to(elsewhere, target_is_directory=True)
    monkeypatch.setattr(entry, "REVISION", "next")
    assert store.state() == store.MISSING  # not "unfinished"
    server.mode = "missing"
    with pytest.raises(store.StoreError):
        store.download()
    assert old.is_dir() and store.state() == store.UNFINISHED  # only a complete download replaces it
    server.mode = ""
    store.download()
    assert store.state() == store.READY and _downloaded() and not old.exists()
    assert (elsewhere / "file").read_bytes() == b"x" and link.exists()


# ── Conversions of users without the model ───────────────────────────────


def _raises(error):
    def fail(*args, **kwargs):
        raise error
    return fail


@pytest.mark.parametrize("error", [PermissionError("denied"), OSError("no such device"),
                                   RuntimeError("Could not determine home directory."), ValueError("null byte")])
def test_a_folder_that_cannot_be_used_holds_no_model(monkeypatch, error):
    from modules.note_models import choice
    monkeypatch.setattr(store, "cache_root", _raises(error))
    assert store.state() == store.MISSING
    assert choice.choose("auto", None, None) == (choice.NONE, "")
    monkeypatch.undo()
    for name in ("is_file", "is_dir"):  # a folder that cannot be searched
        with monkeypatch.context() as patched:
            patched.setattr(Path, name, _raises(error))
            assert store.state() == store.MISSING


def test_without_the_model_the_consent_is_not_even_read(monkeypatch):
    monkeypatch.setattr(store, "settings_dir", lambda: pytest.fail("asked"))
    assert store.state() == store.MISSING


@pytest.mark.parametrize("error", [PermissionError("denied"), RuntimeError("no home")])
def test_a_consent_that_cannot_be_read_is_none(server, consent, monkeypatch, error):
    store.download()
    monkeypatch.setattr(store, "settings_dir", _raises(error))
    assert store.state() == store.NO_CONSENT


# ── Proxies ──────────────────────────────────────────────────────────────


LOGIN = "Basic dXNlcjpwYS9zcw=="  # user:pa/ss


@pytest.fixture
def proxy(consent, monkeypatch):
    """A server that notes what it is asked for and with which login, and refuses. As a
    proxy for hub.invalid, it sends the client on to ``proxy.leads_to``."""
    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            self.server.asked.append((self.path, self.headers.get("Proxy-Authorization")))
            if not self.path.startswith("http://hub.invalid/"):
                return self.send_error(403)
            self.send_response(302)
            self.send_header("Location", self.server.leads_to)
            self.send_header("Content-Length", "0")
            self.end_headers()

        do_CONNECT = do_GET

        def log_message(self, *args):
            pass

    listening = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    listening.asked, listening.here = [], f"127.0.0.1:{listening.server_port}"
    threading.Thread(target=listening.serve_forever, daemon=True).start()
    monkeypatch.setattr(store, "HUB_URL", "http://hub.invalid")
    monkeypatch.setattr(store, "RETRY_PAUSE_S", 0)
    monkeypatch.setattr(store, "TRIES", 1)
    # (what the GUI wrote there when it started counts in no mode)
    for name in ("http_proxy", "https_proxy", "HTTP_PROXY", "HTTPS_PROXY"):
        monkeypatch.setenv(name, "http://127.0.0.1:9")
    for name in ("no_proxy", "NO_PROXY"):
        monkeypatch.setenv(name, "hub.invalid,other.invalid")
    yield listening
    listening.shutdown()
    listening.server_close()


@pytest.fixture(params=["given", "environment", "system settings"])
def proxied(request, proxy, monkeypatch):
    """The ``proxies`` of a download through ``proxy``, but for 127.0.0.1."""
    address = f"http://user:pa%2Fss@{proxy.here}"
    proxies = {"http": address, "https": address, "no": "127.0.0.1"}
    if request.param == "given":
        monkeypatch.setattr(proxy_setup, "USER_PROXIES", {"http": "http://127.0.0.1:9", "no": "hub.invalid"})
        return proxies
    monkeypatch.setattr(proxy_setup, "USER_PROXIES", proxies if request.param == "environment" else {})
    if request.param == "system settings":
        names = {"win32": ("getproxies_registry", "proxy_bypass_registry"),
                 "darwin": ("getproxies_macosx_sysconf", "proxy_bypass_macosx_sysconf")}.get(sys.platform)
        if not names:
            pytest.skip("this system has no proxy settings but the environment")
        monkeypatch.setattr(urllib.request, names[0], lambda: {"http": address, "https": address})
        monkeypatch.setattr(urllib.request, names[1], lambda host: host.startswith("127.0.0.1"))
    return None


def test_a_redirect_past_the_proxy_does_not_get_its_password(proxy, proxied):
    proxy.leads_to = f"http://{proxy.here}/direct"
    with pytest.raises(store.StoreError, match="HTTP 403"):
        store.download(proxies=proxied)
    (through, login), direct = proxy.asked
    assert through.startswith("http://hub.invalid/") and login == LOGIN
    assert direct == ("/direct", None)


def test_a_redirect_through_the_proxy_logs_in_there_again(proxy, proxied):
    proxy.leads_to = "http://other.invalid/file"
    with pytest.raises(store.StoreError, match="HTTP 403"):
        store.download(proxies=proxied)
    assert proxy.asked[1:] == [("http://other.invalid/file", LOGIN)]


def test_https_goes_through_a_tunnel_of_the_proxy(proxy, proxied, monkeypatch):
    monkeypatch.setattr(store, "HUB_URL", "https://hub.invalid")
    with pytest.raises(store.StoreError, match="Tunnel connection failed: 403") as error:
        store.download(proxies=proxied)
    assert proxy.asked == [("hub.invalid:443", LOGIN)] and "ss@" not in str(error.value)


def test_no_proxy_is_used_when_none_is_wanted(proxy, server, monkeypatch):
    monkeypatch.setattr(proxy_setup, "USER_PROXIES", {"http": f"http://{proxy.here}"})
    store.download(proxies={})
    assert proxy.asked == [] and _downloaded()


@pytest.mark.parametrize("address, login", [
    ("{}", None), ("http://{}/", None), ("user@{}", None), ("user:a/b#c@{}/", "Basic dXNlcjphL2IjYw==")])
def test_the_forms_of_a_proxy_address(proxy, address, login):
    proxy.leads_to = "http://other.invalid/file"
    with pytest.raises(store.StoreError, match="HTTP 403"):
        store.download(proxies={"http": address.format(proxy.here)})
    assert {found for _, found in proxy.asked} == {login}


# ── The list of files ────────────────────────────────────────────────────


def test_every_file_is_pinned_and_stays_in_its_folder():
    targets = [file.target for file in entry.FILES]
    assert len(set(targets)) == len(targets)
    for file in entry.FILES:
        assert re.fullmatch(r"[0-9a-f]{40}", file.revision)
        assert re.fullmatch(r"[0-9a-f]{64}", file.sha256)
        assert re.fullmatch(r"(sheetsage2|mert2)/[\w.]+", file.target)
        assert file.size > 0
        # weights only in the format that holds nothing but numbers
        assert file.target.endswith((".py", ".json", ".md", "LICENSE", ".safetensors"))


def test_the_attribution_names_both_works():
    lines = "\n".join(entry.credit_lines())
    for text in ("SheetSage2", "MERT-v2-FullSong", "https://huggingface.co/m-a-p/SheetSage2",
                 "https://huggingface.co/m-a-p/MERT-v2-FullSong", "CC BY-NC 4.0", entry.LICENCE_URL):
        assert text in lines
    assert "non-commercial" in entry.CONDITIONS and "attribution" in entry.CONDITIONS
    assert "private" not in (entry.CONDITIONS + entry.CONSENT)
