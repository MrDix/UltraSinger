"""Tests for downloading segmentation models from a GitHub repository (model_source).

GitHub is simulated: urllib.request.urlopen is replaced by a fake that serves
file metadata (with a SHA) and raw content.
"""

from __future__ import annotations

import base64
import hashlib
import io
import json
import sys
import urllib.error
from pathlib import Path

import pytest

from modules.Segmentation import model_source as ms

_real_check_loads = ms._check_loads  # the fixture below replaces it


def blob_sha(content: bytes) -> str:
    """The SHA the repository reports for a file: the SHA-1 of its git blob."""
    return hashlib.sha1(b"blob %d\0" % len(content) + content).hexdigest()


class _Resp(io.BytesIO):
    def __enter__(self):
        return self

    def __exit__(self, *a):
        self.close()


class FakeGitHub:
    def __init__(self, content=b"MODEL-1", fail=None):
        self.content, self.fail = content, fail
        self.served = None  # raw content actually sent, e.g. cut short (default: content)
        self.requests = []

    def urlopen(self, req, timeout=None):
        self.requests.append(req)
        if self.fail:
            raise self.fail
        accept = req.get_header("Accept")
        if accept == ms.RAW_MEDIA_TYPE:
            return _Resp(self.content if self.served is None else self.served)
        large = len(self.content) > 1 << 20
        if large and accept != ms.OBJECT_MEDIA_TYPE:
            # documented: files over 1 MB only through the raw or object media type
            raise urllib.error.HTTPError(req.full_url, 403, "Forbidden", {}, None)
        meta = {"type": "file", "sha": blob_sha(self.content), "size": len(self.content),
                "encoding": "none" if large else "base64",
                "content": "" if large else base64.b64encode(self.content).decode()}
        return _Resp(json.dumps(meta).encode())

    def downloads(self):
        return sum(1 for r in self.requests if r.get_header("Accept") == ms.RAW_MEDIA_TYPE)


@pytest.fixture
def github(monkeypatch):
    fake = FakeGitHub()
    monkeypatch.setattr(ms.urllib.request, "urlopen", fake.urlopen)
    monkeypatch.delenv(ms.TOKEN_ENV, raising=False)
    # The fake files are no real models; the load check has tests of its own
    monkeypatch.setattr(ms, "_check_loads", lambda file: None)
    # The downloads the runs of a test make for themselves are removed with the test
    downloads = []
    monkeypatch.setattr(ms.repository, "_own_downloads", downloads)
    try:
        yield fake
    finally:
        ms.repository._remove_own_downloads(downloads)


def staged_notes(model: Path) -> list[Path]:
    """The staged SHA notes next to a cached model."""
    return sorted(model.parent.glob(model.name + ".sha.new*"))


class FakeClock:
    """The clock of the lock: waiting takes no time, and is counted."""

    def __init__(self, monkeypatch):
        from modules import repository

        self.now, self.slept = 1000.0, 0.0
        monkeypatch.setattr(repository.time, "monotonic", lambda: self.now)
        monkeypatch.setattr(repository.time, "sleep", self.sleep)

    def sleep(self, seconds):
        self.now += seconds
        self.slept += seconds


def cached_files(model: Path) -> dict[str, bytes]:
    """The files of the cache next to a cached model (not what runs keep there for themselves)."""
    return {file.name: file.read_bytes() for file in model.parent.iterdir()
            if file.is_file() and not file.name.startswith("run.")}


def model_bytes(tmp_path) -> bytes:
    """The content of a small, real segmentation model file."""
    from modules.Segmentation.model import SegNet, save_model

    path = tmp_path / "tiny.pt"
    save_model(path, SegNet(hidden=4))
    return path.read_bytes()


class TestParseSpec:
    @pytest.mark.parametrize("spec, expected", [
        ("owner/repo", ("owner", "repo", "segmentation.pt")),
        ("owner/repo/models/v2.pt", ("owner", "repo", "models/v2.pt")),
        ("https://github.com/owner/repo", ("owner", "repo", "segmentation.pt")),
        ("https://github.com/owner/repo/blob/main/models/v2.pt", ("owner", "repo", "models/v2.pt")),
        ("https://github.com/owner/repo/tree/main", ("owner", "repo", "segmentation.pt")),
        (" owner/repo.git ", ("owner", "repo", "segmentation.pt")),
        # literal repository paths keep folders named like browser URL parts
        ("owner/repo/raw/v1/model.pt", ("owner", "repo", "raw/v1/model.pt")),
        ("owner/repo/blob/model.pt", ("owner", "repo", "blob/model.pt")),
    ])
    def test_valid(self, spec, expected):
        assert ms.parse_repo_spec(spec) == expected

    @pytest.mark.parametrize("spec, expected", [
        # the address as the browser shows it writes a space as %20
        ("https://github.com/owner/repo/blob/main/models/my%20model.pt", ("owner", "repo", "models/my model.pt")),
        ("https://github.com/owner/repo/blob/main/models/100%25.pt", ("owner", "repo", "models/100%.pt")),
        # a plain reference is taken letter by letter
        ("owner/repo/models/my%20model.pt", ("owner", "repo", "models/my%20model.pt")),
    ])
    def test_percent_signs(self, spec, expected):
        assert ms.parse_repo_spec(spec) == expected

    @pytest.mark.parametrize("spec", ["https://github.com/owner/repo/blob/main/models/%2e%2e/x.pt",
                                      "https://github.com/owner/repo/blob/main/a%2F..%2Fx.pt",
                                      "https://github.com/owner/repo/blob/main/a%2F%2Fx.pt",
                                      "https://github.com/owner/repo/blob/main/a%00.pt"])
    def test_invalid_after_decoding(self, spec):
        with pytest.raises(ValueError):
            ms.parse_repo_spec(spec)

    # a backslash is a folder and a colon a drive on Windows: the cached copy would leave the cache.
    # Such a path is refused on every system (a reference means the same everywhere)
    OUT_OF_THE_CACHE = [
        "owner/repo/..\\..\\..\\evil.npz",
        "owner/repo/models\\evil.npz",
        "owner/repo/D:evil.npz",
        "owner/repo/models/D:\\evil.npz",
        "owner/repo/model.pt:stream",
        "https://github.com/owner/repo/blob/main/..%5C..%5Cevil.npz",
        "https://github.com/owner/repo/blob/main/D%3Aevil.npz",
        "https://github.com/owner/repo/blob/main/models/..%5cevil.npz",
    ]

    @pytest.mark.parametrize("spec", OUT_OF_THE_CACHE)
    def test_a_path_of_this_system_is_no_file_of_the_repository(self, spec):
        with pytest.raises(ValueError):
            ms.parse_repo_spec(spec)

    @pytest.mark.parametrize("spec", OUT_OF_THE_CACHE)
    def test_nothing_is_fetched_or_written_for_it(self, spec, tmp_path, monkeypatch, capsys):
        from modules.Pitcher import pitch_context_source

        requests = []
        monkeypatch.setattr(ms.urllib.request, "urlopen", lambda req, timeout=None: requests.append(req))
        cache = tmp_path / "deep" / "in" / "the" / "cache"
        assert ms.fetch_model(spec, cache=cache) is None
        assert pitch_context_source.fetch_pitch_context_model(spec, cache=cache) is None
        assert "not a file path in the repository" in capsys.readouterr().out
        assert requests == []
        assert not list(tmp_path.rglob("*.npz")) and not list(tmp_path.rglob("*.pt*"))

    @pytest.mark.parametrize("name", ["..\\..\\evil.npz", "D:evil.npz", "sub\\evil.npz", ".."])
    def test_the_cache_location_stays_in_its_folder(self, name, tmp_path):
        # (also for a path that did not come through parse_repo_spec)
        with pytest.raises(ValueError):
            ms.cache_path(tmp_path, "owner", "repo", f"models/{name}")
        inside = ms.cache_path(tmp_path, "owner", "repo", "models/v2.pt")
        assert inside.name == "v2.pt" and inside.is_relative_to(tmp_path)

    def test_the_signs_are_refused_on_every_system(self):
        from modules import repository

        # (not left to what the file system of this computer takes for a folder or a drive)
        assert repository._names_a_local_path("sub\\evil.npz")
        assert repository._names_a_local_path("D:evil.npz")
        assert not repository._names_a_local_path("models/v2 final (1).pt")

    @pytest.mark.parametrize("spec", ["", "noslash", "a b/c", "owner/repo/../x.pt",
                                      "owner/repo/models/..", "owner/repo/a//b.pt",
                                      # the help texts say raw download links are not accepted
                                      "https://raw.githubusercontent.com/owner/repo/main/models/v2.pt"])
    def test_invalid(self, spec):
        with pytest.raises(ValueError):
            ms.parse_repo_spec(spec)


class TestFetch:
    def test_downloads_and_caches(self, github, tmp_path):
        path = ms.fetch_model("owner/repo", cache=tmp_path)
        assert open(path, "rb").read() == b"MODEL-1"
        assert github.downloads() == 1
        # second call: same SHA -> no new download
        assert ms.fetch_model("owner/repo", cache=tmp_path) == path
        assert github.downloads() == 1

    def test_new_version_is_downloaded(self, github, tmp_path):
        path = ms.fetch_model("owner/repo", cache=tmp_path)
        github.content = b"MODEL-2"
        assert ms.fetch_model("owner/repo", cache=tmp_path) == path
        assert open(path, "rb").read() == b"MODEL-2"
        assert github.downloads() == 2

    def test_download_cut_short_is_not_kept(self, github, tmp_path, capsys):
        # http.client's read() ends without an error when the connection breaks off
        github.served = github.content[:3]
        assert ms.fetch_model("owner/repo", cache=tmp_path) is None
        assert "incomplete download (3 of 7 bytes)" in capsys.readouterr().out
        assert not [p for p in tmp_path.rglob("*") if p.is_file()]
        # the next run downloads it again
        github.served = None
        path = ms.fetch_model("owner/repo", cache=tmp_path)
        assert Path(path).read_bytes() == b"MODEL-1"
        assert github.downloads() == 2

    def test_download_with_other_content_is_not_kept(self, github, tmp_path, capsys):
        path = ms.fetch_model("owner/repo", cache=tmp_path)
        github.content, github.served = b"MODEL-2", b"MODEL-X"  # same size, other bytes
        assert ms.fetch_model("owner/repo", cache=tmp_path) == path
        out = capsys.readouterr().out
        assert "does not match its SHA" in out and "using the cached copy" in out
        assert Path(path).read_bytes() == b"MODEL-1"

    def test_cached_copy_cut_short_is_downloaded_again(self, github, tmp_path, capsys):
        # as an earlier version left a download that broke off: marker written, file short
        path = Path(ms.fetch_model("owner/repo", cache=tmp_path))
        path.write_bytes(b"MOD")
        assert ms.fetch_model("owner/repo", cache=tmp_path) == str(path)
        assert path.read_bytes() == b"MODEL-1"
        assert github.downloads() == 2
        assert "incomplete or damaged" in capsys.readouterr().out
        # offline, a damaged copy is not used
        path.write_bytes(b"MOD")
        github.fail = urllib.error.URLError("no network")
        assert ms.fetch_model("owner/repo", cache=tmp_path) is None

    def test_download_that_does_not_load_is_not_kept(self, github, tmp_path, monkeypatch, capsys):
        monkeypatch.setattr(ms, "_check_loads", _real_check_loads)
        assert ms.fetch_model("owner/repo", cache=tmp_path) is None
        assert "not a segmentation model" in capsys.readouterr().out
        assert not [p for p in tmp_path.rglob("*") if p.is_file()]

    def test_real_model_is_kept(self, github, tmp_path, monkeypatch):
        monkeypatch.setattr(ms, "_check_loads", _real_check_loads)
        github.content = model_bytes(tmp_path)
        cache = tmp_path / "cache"
        path = Path(ms.fetch_model("owner/repo", cache=cache))
        assert path.read_bytes() == github.content
        assert path.with_name(path.name + ".sha").read_text(encoding="utf-8") == blob_sha(github.content)

    def test_a_file_named_in_a_browser_address_is_asked_for_once_encoded(self, github, tmp_path):
        path = ms.fetch_model("https://github.com/owner/repo/blob/main/models/my%20model.pt", cache=tmp_path)
        assert Path(path).name == "my model.pt"
        assert all(r.full_url.endswith("/contents/models/my%20model.pt") for r in github.requests)

    def test_a_sha_note_that_cannot_be_read_is_a_miss(self, github, tmp_path, capsys):
        path = Path(ms.fetch_model("owner/repo", cache=tmp_path))
        sha_file = path.with_name(path.name + ".sha")
        sha_file.write_bytes(b"\xff\xfe\xff not text")
        assert ms.fetch_model("owner/repo", cache=tmp_path) == str(path)
        assert github.downloads() == 2
        assert "incomplete or damaged" in capsys.readouterr().out
        assert sha_file.read_text(encoding="utf-8") == blob_sha(b"MODEL-1")
        # offline, a copy whose note cannot be read is not used, and nothing is raised
        sha_file.write_bytes(b"\xff\xfe\xff not text")
        github.fail = urllib.error.URLError("no network")
        assert ms.fetch_model("owner/repo", cache=tmp_path) is None

    def test_a_cached_copy_that_cannot_be_read_is_a_miss(self, github, tmp_path, monkeypatch):
        from modules import repository

        path = ms.fetch_model("owner/repo", cache=tmp_path)

        def unreadable(file, sha, name=None):
            if file == Path(path):
                raise PermissionError("the cached copy cannot be read")
            return True

        monkeypatch.setattr(repository, "matches_sha", unreadable)
        assert ms.fetch_model("owner/repo", cache=tmp_path) == path
        assert github.downloads() == 2
        github.fail = urllib.error.URLError("no network")
        assert ms.fetch_model("owner/repo", cache=tmp_path) is None

    def test_an_update_broken_off_after_the_copy_was_replaced(self, github, tmp_path, monkeypatch):
        from modules import repository

        path = Path(ms.fetch_model("owner/repo", cache=tmp_path))
        github.content = b"MODEL-2"
        real_replace = repository.os.replace

        def stops_before_the_sha_is_noted(src, dst):
            if str(dst).endswith(".sha"):
                raise OSError("broken off")
            return real_replace(src, dst)

        monkeypatch.setattr(repository.os, "replace", stops_before_the_sha_is_noted)
        ms.fetch_model("owner/repo", cache=tmp_path)
        assert path.read_bytes() == b"MODEL-2"
        assert path.with_name(path.name + ".sha").read_text(encoding="utf-8") == blob_sha(b"MODEL-1")
        monkeypatch.setattr(repository.os, "replace", real_replace)
        # the next run without network access uses the new copy: it was complete and checked
        github.fail = urllib.error.URLError("no network")
        assert ms.fetch_model("owner/repo", cache=tmp_path) == str(path)
        assert path.read_bytes() == b"MODEL-2"
        assert path.with_name(path.name + ".sha").read_text(encoding="utf-8") == blob_sha(b"MODEL-2")
        # and with network access nothing is downloaded again
        github.fail = None
        downloads = github.downloads()
        assert ms.fetch_model("owner/repo", cache=tmp_path) == str(path)
        assert github.downloads() == downloads

    def test_a_recovered_copy_whose_sha_cannot_be_noted_is_kept_through_a_failed_update(
            self, github, tmp_path, monkeypatch, capsys):
        from modules import repository

        path = Path(ms.fetch_model("owner/repo", cache=tmp_path))
        sha_file = path.with_name(path.name + ".sha")
        real_replace = repository.os.replace

        def the_sha_cannot_be_noted(src, dst):
            if str(dst).endswith(".sha"):
                raise OSError("the note cannot be written")
            return real_replace(src, dst)

        monkeypatch.setattr(repository.os, "replace", the_sha_cannot_be_noted)
        # the update to MODEL-2 is broken off after the copy was replaced: its SHA is only staged
        github.content = b"MODEL-2"
        ms.fetch_model("owner/repo", cache=tmp_path)
        staged, = staged_notes(path)  # (under a name of the run's own)
        assert path.read_bytes() == b"MODEL-2" and staged.read_text(encoding="utf-8") == blob_sha(b"MODEL-2")
        # the repository has a MODEL-3 whose download fails: no update is started over the only note
        github.content, github.served = b"MODEL-3", b"MOD"
        downloads = github.downloads()
        capsys.readouterr()
        assert ms.fetch_model("owner/repo", cache=tmp_path) == str(path)
        assert "without looking for a newer one" in capsys.readouterr().out
        assert github.downloads() == downloads
        assert path.read_bytes() == b"MODEL-2" and staged.read_text(encoding="utf-8") == blob_sha(b"MODEL-2")
        # so the next run without network access still has MODEL-2
        github.fail = urllib.error.URLError("no network")
        assert ms.fetch_model("owner/repo", cache=tmp_path) == str(path)
        # once the SHA can be noted, the update goes on as ever
        monkeypatch.setattr(repository.os, "replace", real_replace)
        github.fail, github.served = None, None
        assert ms.fetch_model("owner/repo", cache=tmp_path) == str(path)
        assert path.read_bytes() == b"MODEL-3"
        assert sha_file.read_text(encoding="utf-8") == blob_sha(b"MODEL-3") and not staged_notes(path)

    @pytest.mark.parametrize("note", ["abc", blob_sha(b"MODEL-1")[:39], blob_sha(b"MODEL-1") + "0", "g" * 40, ""])
    def test_a_sha_note_cut_short_notes_nothing(self, github, tmp_path, capsys, note):
        path = Path(ms.fetch_model("owner/repo", cache=tmp_path))
        sha_file = path.with_name(path.name + ".sha")
        sha_file.write_text(note, encoding="utf-8")
        path.write_bytes(b"something else")
        # without network access the copy is not used: nothing says it is the model
        github.fail = urllib.error.URLError("no network")
        assert ms.fetch_model("owner/repo", cache=tmp_path) is None
        out = capsys.readouterr().out
        assert "incomplete or damaged" in out and "is not checked" not in out
        # with it, the model is downloaded again
        github.fail = None
        assert ms.fetch_model("owner/repo", cache=tmp_path) == str(path)
        assert path.read_bytes() == b"MODEL-1"
        assert sha_file.read_text(encoding="utf-8") == blob_sha(b"MODEL-1")

    def test_a_sha_note_in_upper_case_is_one(self, github, tmp_path):
        path = Path(ms.fetch_model("owner/repo", cache=tmp_path))
        path.with_name(path.name + ".sha").write_text(blob_sha(b"MODEL-1").upper() + "\n", encoding="utf-8")
        github.fail = urllib.error.URLError("no network")
        assert ms.fetch_model("owner/repo", cache=tmp_path) == str(path)

    def test_an_update_broken_off_before_the_copy_was_replaced(self, github, tmp_path, capsys):
        path = Path(ms.fetch_model("owner/repo", cache=tmp_path))
        # as a run that was ended while it downloaded leaves it: the new SHA noted, the copy the old one
        path.with_name(path.name + ".sha.new").write_text(blob_sha(b"MODEL-2"), encoding="utf-8")
        github.fail = urllib.error.URLError("no network")
        assert ms.fetch_model("owner/repo", cache=tmp_path) == str(path)
        assert path.read_bytes() == b"MODEL-1"
        assert "damaged" not in capsys.readouterr().out

    def test_a_failed_update_leaves_the_copy_and_no_staged_sha(self, github, tmp_path):
        path = Path(ms.fetch_model("owner/repo", cache=tmp_path))
        github.content, github.served = b"MODEL-2", b"MOD"
        assert ms.fetch_model("owner/repo", cache=tmp_path) == str(path)
        assert path.read_bytes() == b"MODEL-1"
        assert sorted(p.name for p in path.parent.iterdir()) == ["segmentation.pt", "segmentation.pt.sha"]

    def test_offline_uses_cache(self, github, tmp_path, capsys):
        path = ms.fetch_model("owner/repo", cache=tmp_path)
        github.fail = urllib.error.URLError("no network")
        assert ms.fetch_model("owner/repo", cache=tmp_path) == path
        assert "using the cached copy" in capsys.readouterr().out

    def test_error_without_cache_returns_none(self, github, tmp_path, capsys):
        github.fail = urllib.error.HTTPError("u", 404, "Not Found", {}, None)
        assert ms.fetch_model("owner/repo", cache=tmp_path) is None
        assert "access token" in capsys.readouterr().out

    def test_token_sent_as_bearer(self, github, tmp_path):
        ms.fetch_model("owner/repo", token="secret-token", cache=tmp_path)
        assert all(r.get_header("Authorization") == "Bearer secret-token" for r in github.requests)

    def test_token_from_environment(self, github, tmp_path, monkeypatch):
        monkeypatch.setenv(ms.TOKEN_ENV, "env-token")
        ms.fetch_model("owner/repo", cache=tmp_path)
        assert github.requests[0].get_header("Authorization") == "Bearer env-token"

    def test_no_token_no_header(self, github, tmp_path):
        ms.fetch_model("owner/repo", cache=tmp_path)
        assert github.requests[0].get_header("Authorization") is None

    def test_model_over_1mb(self, github, tmp_path):
        github.content = bytes(range(256)) * 6000  # 1.5 MB
        path = ms.fetch_model("owner/repo", cache=tmp_path)
        assert Path(path).read_bytes() == github.content
        assert github.requests[0].get_header("Accept") == ms.OBJECT_MEDIA_TYPE

    def test_distinct_paths_have_distinct_cache_entries(self, github, tmp_path):
        first = ms.fetch_model("owner/repo/models/a__b.pt", cache=tmp_path)
        github.content = b"MODEL-2"
        second = ms.fetch_model("owner/repo/models__a/b.pt", cache=tmp_path)
        assert first != second
        github.fail = urllib.error.URLError("no network")
        assert Path(ms.fetch_model("owner/repo/models/a__b.pt", cache=tmp_path)).read_bytes() == b"MODEL-1"
        assert Path(ms.fetch_model("owner/repo/models__a/b.pt", cache=tmp_path)).read_bytes() == b"MODEL-2"

    def test_cached_file_keeps_its_name(self, github, tmp_path):
        path = Path(ms.fetch_model("owner/repo/models/v2.pt", cache=tmp_path))
        assert path.name == "v2.pt"
        assert path.is_relative_to(tmp_path)

    def test_failed_download_leaves_no_partial_file(self, github, tmp_path, monkeypatch):
        def broken(req, timeout=None):
            if req.get_header("Accept") == ms.RAW_MEDIA_TYPE:
                raise urllib.error.URLError("connection reset")
            return _Resp(json.dumps({"type": "file", "sha": "s"}).encode())
        monkeypatch.setattr(ms.urllib.request, "urlopen", broken)
        assert ms.fetch_model("owner/repo", cache=tmp_path) is None
        assert not [p for p in tmp_path.rglob("*") if p.is_file()]

    def test_directory_instead_of_file(self, github, tmp_path, monkeypatch):
        monkeypatch.setattr(ms.urllib.request, "urlopen",
                            lambda req, timeout=None: _Resp(json.dumps([{"name": "x"}]).encode()))
        assert ms.fetch_model("owner/repo/models", cache=tmp_path) is None

    def test_invalid_spec(self, tmp_path):
        assert ms.fetch_model("not a repo", cache=tmp_path) is None

    def test_cache_dir_is_per_user(self):
        assert ms.cache_dir().name == "models"


class TestMatchesSha:
    def test_sha_in_upper_case_is_checked(self, tmp_path):
        file = tmp_path / "model.pt"
        file.write_bytes(b"weights")
        assert ms._matches_sha(file, blob_sha(b"weights").upper())
        assert not ms._matches_sha(file, blob_sha(b"other").upper())

    def test_unknown_sha_is_not_checked_with_a_warning(self, tmp_path, capsys):
        file = tmp_path / "model.pt"
        file.write_bytes(b"weights")
        assert ms._matches_sha(file, "abc123")
        assert "for model.pt, so its content is not checked" in capsys.readouterr().out
        # a download is checked in a temporary file: the warning names the model
        assert ms._matches_sha(file, "abc123", name="segmentation.pt")
        assert "for segmentation.pt," in capsys.readouterr().out


HOLDER = """
import sys
from pathlib import Path
sys.path.insert(0, sys.argv[1])
from modules import repository
held = repository._acquire_lock(Path(sys.argv[2]))
print("held" if held is not None else "not held", flush=True)
sys.stdin.read()  # until it is ended
"""


class TestCacheLock:
    """The lock is one of the operating system on the open lock file. A
    second open handle of the same process is another holder for it, so two
    runs are told apart without a second process."""

    def test_held_and_given_back(self, tmp_path):
        from modules import repository

        lock = tmp_path / "deep" / "model.pt.lock"
        with repository.cache_lock(lock, "model") as held:
            assert held and lock.is_file()
        assert not lock.exists()

    def test_given_back_when_the_update_fails(self, tmp_path):
        from modules import repository

        lock = tmp_path / "model.pt.lock"
        with pytest.raises(RuntimeError):
            with repository.cache_lock(lock, "model"):
                raise RuntimeError("the update failed")
        with repository.cache_lock(lock, "model") as held:
            assert held

    def test_a_second_run_waits_and_then_goes_on_without_it(self, tmp_path, monkeypatch, capsys):
        from modules import repository

        clock = FakeClock(monkeypatch)
        lock = tmp_path / "model.pt.lock"
        with repository.cache_lock(lock, "model") as first:
            with repository.cache_lock(lock, "model") as second:
                assert first and not second
                assert clock.slept == pytest.approx(repository.LOCK_WAIT_S)
                assert "could not be locked for the update" in capsys.readouterr().out
            # the run that went on without the lock did not give it back: it is still held
            assert repository._acquire_lock(lock) is None
        with repository.cache_lock(lock, "model") as third:
            assert third

    def test_a_second_run_gets_it_once_it_is_given_back(self, tmp_path, monkeypatch):
        from modules import repository

        clock = FakeClock(monkeypatch)
        lock = tmp_path / "model.pt.lock"
        first = repository._acquire_lock(lock)
        assert first is not None

        def given_back_while_waiting(seconds):
            clock.now += seconds
            repository._release_lock(lock, first)

        monkeypatch.setattr(repository.time, "sleep", given_back_while_waiting)
        with repository.cache_lock(lock, "model") as held:
            assert held
        assert clock.now == pytest.approx(1000.0 + repository.LOCK_POLL_S)

    def test_a_lock_file_that_was_left_behind_locks_nothing(self, tmp_path, monkeypatch):
        import os
        import time
        from modules import repository

        clock = FakeClock(monkeypatch)
        lock = tmp_path / "model.pt.lock"
        lock.write_text("left by a run that was ended", encoding="utf-8")
        long_ago = time.time() - 30 * 24 * 3600
        os.utime(lock, (long_ago, long_ago))
        for _ in range(2):  # (however old or new the file is)
            with repository.cache_lock(lock, "model") as held:
                assert held and clock.slept == 0
            tmp_path.mkdir(exist_ok=True)  # (the folder goes with the lock when it is empty)
            lock.write_text("left again", encoding="utf-8")

    def test_a_folder_that_was_made_for_the_lock_is_not_left_behind_empty(self, tmp_path, monkeypatch):
        from modules import repository

        folder = tmp_path / "cache" / "entry"
        with repository.cache_lock(folder / "model.pt.lock", "model") as held:
            assert held and folder.is_dir()
        assert not folder.exists() and (tmp_path / "cache").is_dir()  # (only the folder of the lock)
        # a folder that holds something stays
        folder.mkdir()
        (folder / "model.pt").write_bytes(b"MODEL")
        with repository.cache_lock(folder / "model.pt.lock", "model"):
            pass
        assert [p.name for p in folder.iterdir()] == ["model.pt"]
        # also when the lock could not be taken (the folder was made for the try)
        (folder / "model.pt").unlink()
        monkeypatch.setattr(repository, "_os_lock", lambda fd: (_ for _ in ()).throw(OSError("no locking")))
        with repository.cache_lock(folder / "model.pt.lock", "model") as held:
            assert not held
        monkeypatch.undo()
        assert not folder.exists() or [p.name for p in folder.iterdir()] == ["model.pt.lock"]

    def test_a_folder_removed_while_the_lock_is_taken_is_made_again(self, tmp_path, monkeypatch):
        from modules import repository

        # (the run that gave the lock back removed the empty folder between the two steps)
        folder = tmp_path / "entry"
        real_open, state = repository.os.open, {"calls": 0}

        def the_folder_is_gone_the_first_time(path, flags, *args, **kwargs):
            state["calls"] += 1
            if state["calls"] == 1:
                folder.rmdir()
            return real_open(path, flags, *args, **kwargs)

        monkeypatch.setattr(repository.os, "open", the_folder_is_gone_the_first_time)
        with repository.cache_lock(folder / "model.pt.lock", "model") as held:
            assert held and state["calls"] == 2

    def test_the_lock_of_a_run_that_was_killed_is_free_at_once(self, tmp_path, monkeypatch):
        import subprocess
        import sys
        from modules import repository

        lock = tmp_path / "model.pt.lock"
        source_folder = str(Path(repository.__file__).resolve().parent.parent)
        holder = subprocess.Popen([sys.executable, "-B", "-c", HOLDER, source_folder, str(lock)],
                                  stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True)
        try:
            assert holder.stdout.readline().strip() == "held"
            # while the other process lives, the lock is its own
            monkeypatch.setattr(repository, "LOCK_WAIT_S", 0.0)
            assert repository._acquire_lock(lock) is None
            # it is ended as the GUI ends a conversion that is cancelled: nothing of it is run any more
            holder.kill()
            holder.wait(timeout=30)
            assert lock.exists()  # the file is left behind,
            monkeypatch.setattr(repository, "LOCK_WAIT_S", 10.0)  # (no waiting, if all is as it should be)
            with repository.cache_lock(lock, "model") as held:  # and locks nothing
                assert held
        finally:
            holder.kill()
            holder.wait(timeout=30)
            holder.stdout.close()
            holder.stdin.close()

    def test_a_lock_file_that_cannot_be_opened_is_no_error(self, tmp_path, monkeypatch, capsys):
        from modules import repository

        def no_file(*args, **kwargs):
            raise PermissionError("the cache folder cannot be written")

        clock = FakeClock(monkeypatch)
        monkeypatch.setattr(repository.os, "open", no_file)
        with repository.cache_lock(tmp_path / "model.pt.lock", "model") as held:
            assert not held
            # (tried for a moment, as for a folder that is just being removed: not for as long
            # as for a lock another run holds)
            assert clock.slept == pytest.approx(repository._LOCK_FOLDER_WAIT_S, abs=2 * repository._LOCK_FOLDER_POLL_S)
            assert repository._LOCK_FOLDER_WAIT_S < repository.LOCK_WAIT_S / 10
        assert "going on without the lock" in capsys.readouterr().out

    @pytest.mark.parametrize("error", [
        FileExistsError(17, "Cannot create a file when that file already exists"),  # (WinError 183 of mkdir)
        PermissionError(13, "Access is denied"),
        FileNotFoundError(2, "No such file or directory"),
    ])
    @pytest.mark.parametrize("step", ["mkdir", "open"])
    def test_a_folder_that_is_just_being_removed_is_tried_again(self, tmp_path, monkeypatch, error, step):
        from modules import repository

        # The run that gave the lock back removes the empty folder. On Windows it is still
        # there for a moment, but nothing can be made in it and it cannot be made anew: this
        # run must not go on without the lock for that, beside the run that takes it next
        clock = FakeClock(monkeypatch)
        folder = tmp_path / "entry"
        lock = folder / "model.pt.lock"
        failures = {"left": 3}
        real_mkdir, real_open = Path.mkdir, repository.os.open

        def mkdir(self, *args, **kwargs):
            if step == "mkdir" and self == folder and failures["left"] > 0:
                failures["left"] -= 1
                raise error
            return real_mkdir(self, *args, **kwargs)

        def open_(path, flags, *args, **kwargs):
            if step == "open" and Path(path) == lock and failures["left"] > 0:
                failures["left"] -= 1
                raise error
            return real_open(path, flags, *args, **kwargs)

        monkeypatch.setattr(Path, "mkdir", mkdir)
        monkeypatch.setattr(repository.os, "open", open_)
        with repository.cache_lock(lock, "model") as held:
            assert held and failures["left"] == 0
            assert clock.slept == pytest.approx(3 * repository._LOCK_FOLDER_POLL_S)
            assert is_locked(lock)

    def test_the_wait_for_the_folder_starts_anew_after_the_file_could_be_opened(self, tmp_path, monkeypatch):
        from modules import repository

        # (the folder is removed twice while this run waits for the lock of another one)
        clock = FakeClock(monkeypatch)
        lock = tmp_path / "entry" / "model.pt.lock"
        other = repository._acquire_lock(lock)
        polls_per_wait = round(repository._LOCK_FOLDER_WAIT_S / repository._LOCK_FOLDER_POLL_S)
        real_open, state = repository.os.open, {"calls": 0}

        def open_(path, flags, *args, **kwargs):
            state["calls"] += 1
            # most of the wait for the folder, then the file opens (and is held by the other run), twice
            if state["calls"] % polls_per_wait != 0 and state["calls"] < 2 * polls_per_wait:
                raise PermissionError(13, "Access is denied")
            if state["calls"] == 2 * polls_per_wait + 1:
                repository._release_lock(lock, other)
            return real_open(path, flags, *args, **kwargs)

        monkeypatch.setattr(repository.os, "open", open_)
        held = repository._acquire_lock(lock)
        assert held is not None  # (it did not give up after the first wait for the folder was used up)
        assert clock.slept > repository._LOCK_FOLDER_WAIT_S
        repository._release_lock(lock, held)

    def test_a_system_without_file_locking_is_no_error(self, tmp_path, monkeypatch, capsys):
        from modules import repository

        def no_locking(fd):
            raise OSError("no file locking on this system")

        clock = FakeClock(monkeypatch)
        monkeypatch.setattr(repository, "_os_lock", no_locking)
        lock = tmp_path / "model.pt.lock"
        with repository.cache_lock(lock, "model") as held:
            assert not held and clock.slept == 0
        assert "going on without the lock" in capsys.readouterr().out
        lock.unlink()  # (the file is not left open)

    def test_the_two_primitives(self, tmp_path):
        import os
        from modules import repository

        lock = tmp_path / "model.pt.lock"
        first = os.open(lock, os.O_RDWR | os.O_CREAT)
        second = os.open(lock, os.O_RDWR | os.O_CREAT)
        try:
            assert repository._os_lock(first) is True
            assert repository._os_lock(second) is False
            repository._os_unlock(first)
            assert repository._os_lock(second) is True
            assert repository._os_lock(first) is False
            repository._os_unlock(second)
        finally:
            os.close(first)
            os.close(second)

    def test_closing_the_file_gives_the_lock_back(self, tmp_path):
        import os
        from modules import repository

        # (what the system does for a process that ends)
        lock = tmp_path / "model.pt.lock"
        first = os.open(lock, os.O_RDWR | os.O_CREAT)
        assert repository._os_lock(first) is True
        os.close(first)
        second = os.open(lock, os.O_RDWR | os.O_CREAT)
        try:
            assert repository._os_lock(second) is True
        finally:
            os.close(second)

    @pytest.mark.skipif(sys.platform == "win32", reason="an open file is not removed on Windows")
    def test_a_lock_on_a_file_that_was_removed_meanwhile_is_not_taken(self, tmp_path, monkeypatch):
        from modules import repository

        # The run that held the lock removed its file while this one had it open, and a third
        # run made a new one: the lock this run got on the old file locks nothing
        lock = tmp_path / "model.pt.lock"
        real_lock, state = repository._os_lock, {"calls": 0}

        def removed_and_made_anew_before_it_is_locked(fd):
            state["calls"] += 1
            if state["calls"] == 1:
                lock.unlink()
                lock.write_text("", encoding="utf-8")
            return real_lock(fd)

        monkeypatch.setattr(repository, "_os_lock", removed_and_made_anew_before_it_is_locked)
        held = repository._acquire_lock(lock)
        assert held is not None and state["calls"] == 2
        assert repository._is_file_at(held, lock)
        repository._release_lock(lock, held)
        assert not lock.exists()

    def test_the_names_of_two_runs_differ(self):
        from modules import repository

        assert repository.run_id() != repository.run_id()

    def test_a_lock_that_cannot_be_told_to_be_the_one_of_its_file_is_not_taken(self, tmp_path, monkeypatch):
        import os
        from modules import repository

        # (as on a disk where the lock file is replaced again and again while it is taken)
        clock = FakeClock(monkeypatch)
        lock = tmp_path / "model.pt.lock"
        checks = []
        monkeypatch.setattr(repository, "_is_file_at", lambda fd, path: checks.append(fd) or False)
        assert repository._acquire_lock(lock) is None
        assert len(checks) == repository._LOCK_RETRIES + 1 and clock.slept == 0
        with repository.cache_lock(lock, "model") as held:
            assert not held  # the run goes on without the lock, and says so
        # no lock was left held on the way: the file can be locked
        monkeypatch.undo()
        other = os.open(lock, os.O_RDWR | os.O_CREAT)
        try:
            assert repository._os_lock(other) is True
        finally:
            os.close(other)


def is_locked(lock: Path) -> bool:
    """Whether a run holds the lock of this file right now (seen through another open handle)."""
    import os
    from modules import repository

    if not lock.exists():
        return False
    handle = os.open(lock, os.O_RDWR)
    try:
        if repository._os_lock(handle):
            repository._os_unlock(handle)
            return False
        return True
    finally:
        os.close(handle)


class TestFetchUnderTheLock:
    def test_the_cache_is_read_and_the_repository_asked_under_the_lock(self, github, tmp_path, monkeypatch):
        from modules import repository

        # (the spy is put in place by the test: fetch_model cannot leave it out)
        taken, asked_under_the_lock, read_under_the_lock = [], [], []
        real_acquire, real_urlopen, real_cached = repository._acquire_lock, github.urlopen, repository._cached_sha

        def acquire(lock_file):
            taken.append(lock_file)
            return real_acquire(lock_file)

        def urlopen(req, timeout=None):
            asked_under_the_lock.append(is_locked(taken[-1]))
            return real_urlopen(req, timeout)

        def cached_sha(target, sha_file, what):
            read_under_the_lock.append(is_locked(taken[-1]))
            return real_cached(target, sha_file, what)

        monkeypatch.setattr(repository, "_acquire_lock", acquire)
        monkeypatch.setattr(repository, "_cached_sha", cached_sha)
        monkeypatch.setattr(ms.urllib.request, "urlopen", urlopen)
        path = Path(ms.fetch_model("owner/repo", cache=tmp_path))  # a download
        ms.fetch_model("owner/repo", cache=tmp_path)  # nothing new
        github.content = b"MODEL-2"
        ms.fetch_model("owner/repo", cache=tmp_path)  # an update
        assert taken == [path.with_name("segmentation.pt.lock")] * 3
        assert len(asked_under_the_lock) == 5 and all(asked_under_the_lock)  # (3 times asked, 2 downloads)
        assert read_under_the_lock == [True] * 3
        # without network access as well: the notes of the copy are read under the lock
        def no_network(req, timeout=None):
            asked_under_the_lock.append(is_locked(taken[-1]))
            raise urllib.error.URLError("no network")

        monkeypatch.setattr(ms.urllib.request, "urlopen", no_network)
        asked_before = len(asked_under_the_lock)
        assert ms.fetch_model("owner/repo", cache=tmp_path) == str(path)
        assert len(taken) == 4 and read_under_the_lock == [True] * 4
        # (this fetch asked the repository once, and did so under the lock)
        assert asked_under_the_lock[asked_before:] == [True]
        # and it is given back every time
        assert not is_locked(taken[-1])

    def test_a_run_that_waited_asks_the_repository_only_then(self, github, tmp_path, monkeypatch):
        from modules import repository

        # While this run waits for the lock, the repository gets a newer model and the other run
        # fetches it: this run must not go by a SHA it asked for before it waited
        path = Path(ms.fetch_model("owner/repo", cache=tmp_path))
        real_acquire, state = repository._acquire_lock, {"waited": False}

        def the_other_run_updates_while_this_one_waits(lock_file):
            if not state["waited"]:
                state["waited"] = True
                assert github.requests == []  # (nothing was asked before the lock)
                github.content = b"MODEL-2"
                ms.fetch_model("owner/repo", cache=tmp_path)
            return real_acquire(lock_file)

        github.requests.clear()
        monkeypatch.setattr(repository, "_acquire_lock", the_other_run_updates_while_this_one_waits)
        assert ms.fetch_model("owner/repo", cache=tmp_path) == str(path)
        assert path.read_bytes() == b"MODEL-2" and github.downloads() == 1

    def test_without_the_lock_nothing_in_the_cache_is_changed(self, github, tmp_path, monkeypatch, capsys):
        from modules import repository

        path = Path(ms.fetch_model("owner/repo", cache=tmp_path))
        # (what an update that was broken off left: only the run that holds the lock removes it)
        path.with_name(path.name + ".sha.new.4242-0123456789ab").write_text(blob_sha(b"MODEL-0"), encoding="utf-8")
        path.with_name(path.name + ".4242-0123456789ab.part").write_bytes(b"MOD")
        before = cached_files(path)
        monkeypatch.setattr(repository, "_acquire_lock", lambda lock_file: None)
        # the cached copy is the file of the repository: it is used as it is
        capsys.readouterr()
        assert ms.fetch_model("owner/repo", cache=tmp_path) == str(path)
        assert "going on without the lock" in capsys.readouterr().out
        assert github.downloads() == 1 and cached_files(path) == before
        # the repository has a newer file: it is downloaded for this run alone, checked as ever
        github.content = b"MODEL-2"
        own = Path(ms.fetch_model("owner/repo", cache=tmp_path))
        assert own != path and own.name == path.name and own.read_bytes() == b"MODEL-2"
        assert own.parent.parent == path.parent and own.parent.name.startswith("run.")
        assert repository.lock_is_held(repository.lock_of(own.parent))  # (the run's own, while it lives)
        assert cached_files(path) == before
        # a download that is not the file of the repository is not handed out: the cached copy is
        github.content, github.served = b"MODEL-3", b"MODEL-X"
        assert ms.fetch_model("owner/repo", cache=tmp_path) == str(path)
        github.served = None
        # without network access the cached copy is used
        github.fail = urllib.error.URLError("no network")
        assert ms.fetch_model("owner/repo", cache=tmp_path) == str(path)
        assert cached_files(path) == before
        assert [p.name for p in path.parent.iterdir() if p.is_dir()] == [own.parent.name]
        # the run's own download goes when the run ends
        repository._remove_own_downloads()
        assert not own.parent.exists() and not repository.lock_of(own.parent).exists()
        assert cached_files(path) == before

    def test_a_download_of_the_run_that_cannot_be_removed_keeps_its_lock_file_for_a_later_run(
            self, github, tmp_path, monkeypatch):
        import os
        import time
        from modules import repository

        path = Path(ms.fetch_model("owner/repo", cache=tmp_path))
        github.content = b"MODEL-2"
        with monkeypatch.context() as patched:
            patched.setattr(repository, "_acquire_lock", lambda lock_file: None)
            own = Path(ms.fetch_model("owner/repo", cache=tmp_path))
            # (the model file is still open when the program ends: the folder cannot be removed)
            patched.setattr(repository.shutil, "rmtree", lambda folder, ignore_errors=False: None)
            repository._remove_own_downloads()
        lock = repository.lock_of(own.parent)
        assert own.exists() and lock.exists() and repository.lock_state(lock) is False
        # a later run that holds the lock of the cache removes both, once they are old
        ms.fetch_model("owner/repo", cache=tmp_path)
        assert own.exists()
        old = time.time() - repository.LEFTOVER_AGE_S - 60
        for file in (own.parent, lock):
            os.utime(file, (old, old))
        ms.fetch_model("owner/repo", cache=tmp_path)
        assert not own.parent.exists() and not lock.exists()
        assert sorted(p.name for p in path.parent.iterdir()) == ["segmentation.pt", "segmentation.pt.sha"]

    def test_a_folder_of_a_run_is_removed_with_its_lock_file(self, tmp_path, monkeypatch):
        from modules import repository

        folder = tmp_path / "run.1-abcdef012345"
        held = repository.hold_lock(repository.lock_of(folder))
        folder.mkdir()
        (folder / "model.pt").write_bytes(b"MODEL")
        repository.remove_own_folder(folder, held)
        assert not folder.exists() and not repository.lock_of(folder).exists()
        # where files cannot be locked (no lock is held), a folder that stays has no lock file
        folder.mkdir()
        monkeypatch.setattr(repository.shutil, "rmtree", lambda folder, ignore_errors=False: None)
        repository.remove_own_folder(folder, None)
        assert folder.is_dir() and not repository.lock_of(folder).exists()

    def test_without_the_lock_and_without_a_cached_copy_the_model_is_the_runs_own(
            self, github, tmp_path, monkeypatch):
        from modules import repository

        monkeypatch.setattr(repository, "_acquire_lock", lambda lock_file: None)
        own = Path(ms.fetch_model("owner/repo", cache=tmp_path))
        assert own.read_bytes() == b"MODEL-1" and own.parent.name.startswith("run.")
        assert [p.name for p in own.parent.parent.iterdir() if not p.name.startswith("run.")] == []
        # a download that breaks off leaves nothing, and the run has no model
        github.content, github.served = b"MODEL-2", b"MOD"
        assert ms.fetch_model("owner/repo", cache=tmp_path) is None
        assert sorted(p.name for p in own.parent.parent.iterdir()) == sorted(
            [own.parent.name, repository.lock_of(own.parent).name])
        # when the run ends, nothing is left in the cache
        repository._remove_own_downloads()
        assert list(tmp_path.iterdir()) == []

    def test_a_first_download_whose_sha_cannot_be_noted_is_used(self, github, tmp_path, monkeypatch, capsys):
        from modules import repository

        real_replace = repository.os.replace

        def the_sha_cannot_be_noted(src, dst):
            if str(dst).endswith(".sha"):
                raise OSError("the note cannot be written")
            return real_replace(src, dst)

        monkeypatch.setattr(repository.os, "replace", the_sha_cannot_be_noted)
        # the model was downloaded complete and checked: it is the model, noted or not
        fetched = ms.fetch_model("owner/repo", cache=tmp_path)
        assert fetched is not None and Path(fetched).read_bytes() == b"MODEL-1"
        assert "could not be noted in segmentation.pt.sha - it is noted the next time" in capsys.readouterr().out
        staged, = staged_notes(Path(fetched))
        assert staged.read_text(encoding="utf-8") == blob_sha(b"MODEL-1")
        # the next run finds it by its staged note, also without network access
        monkeypatch.setattr(repository.os, "replace", real_replace)
        github.fail = urllib.error.URLError("no network")
        assert ms.fetch_model("owner/repo", cache=tmp_path) == fetched
        assert Path(fetched + ".sha").read_text(encoding="utf-8") == blob_sha(b"MODEL-1")
        assert not staged_notes(Path(fetched))

    @staticmethod
    def _the_staged_note_is_lost(monkeypatch, times=None):
        """The staged note is gone when it is moved into place: every time, or the first
        ``times`` times (``state["left"]``); after that, moving a note fails and leaves it."""
        from modules import repository

        real_replace, state = repository.os.replace, {"left": times, "moved": []}

        def the_note_is_lost(src, dst):
            if str(dst).endswith(".sha"):
                state["moved"].append(Path(src).name)
                if state["left"] is None or state["left"] > 0:
                    if state["left"] is not None:
                        state["left"] -= 1
                    Path(src).unlink()
                    raise OSError("the note is gone")
                if state.get("then") == "fails":
                    raise OSError("the note cannot be moved")
            return real_replace(src, dst)

        monkeypatch.setattr(repository.os, "replace", the_note_is_lost)
        return state

    @staticmethod
    def _no_note_can_be_written(monkeypatch):
        from modules import repository

        def no_note(sha_file, sha):
            raise OSError("the note cannot be written")

        monkeypatch.setattr(repository, "_write_note", no_note)

    def test_a_download_whose_staged_note_is_lost_gets_its_note_anew(self, github, tmp_path, monkeypatch):
        state = self._the_staged_note_is_lost(monkeypatch, times=1)
        for content in (b"MODEL-1", b"MODEL-2"):  # a first download, and an update over a cached copy
            github.content, state["left"] = content, 1
            state["moved"].clear()
            fetched = ms.fetch_model("owner/repo", cache=tmp_path)
            assert fetched is not None and Path(fetched).read_bytes() == content
            assert Path(fetched + ".sha").read_text(encoding="utf-8") == blob_sha(content)
            # the note was written under a name of its own and moved into place: never a part of it
            assert len(state["moved"]) == 2 and state["moved"][0] != state["moved"][1]
            assert all(name.startswith("segmentation.pt.sha.new.") for name in state["moved"])
            assert sorted(p.name for p in Path(fetched).parent.iterdir()) == ["segmentation.pt",
                                                                             "segmentation.pt.sha"]
        github.fail = urllib.error.URLError("no network")
        assert ms.fetch_model("owner/repo", cache=tmp_path) == fetched

    def test_a_note_written_anew_that_cannot_be_moved_into_place_is_left_staged(
            self, github, tmp_path, monkeypatch, capsys):
        state = self._the_staged_note_is_lost(monkeypatch, times=1)
        state["then"] = "fails"
        fetched = ms.fetch_model("owner/repo", cache=tmp_path)
        assert fetched is not None and Path(fetched).read_bytes() == b"MODEL-1"
        assert "it is noted the next time" in capsys.readouterr().out
        assert not Path(fetched + ".sha").exists()  # (no part of a note in its place)
        staged, = staged_notes(Path(fetched))
        assert staged.read_text(encoding="utf-8") == blob_sha(b"MODEL-1")
        # the next run finds the model by it, also without network access
        monkeypatch.undo()
        monkeypatch.setattr(ms.urllib.request, "urlopen", github.urlopen)
        github.fail = urllib.error.URLError("no network")
        assert ms.fetch_model("owner/repo", cache=tmp_path) == fetched
        assert Path(fetched + ".sha").read_text(encoding="utf-8") == blob_sha(b"MODEL-1")

    def test_no_note_is_written_anew_for_a_copy_that_is_another_file(self, github, tmp_path, monkeypatch):
        from modules import repository

        # (the staged note is lost, and the copy is not the file that was downloaded any more)
        self._the_staged_note_is_lost(monkeypatch, times=1)
        real_download = repository.download

        def replaced_by_another_run_after(url, token, target, sha, size, **kwargs):
            real_download(url, token, target, sha, size, **kwargs)
            target.write_bytes(b"MODEL-X")

        monkeypatch.setattr(repository, "download", replaced_by_another_run_after)
        written = []
        real_write = repository._write_note
        monkeypatch.setattr(repository, "_write_note", lambda *a: written.append(a) or real_write(*a))
        assert ms.fetch_model("owner/repo", cache=tmp_path) is None
        assert written == [] and not list(tmp_path.rglob("*.sha*"))

    def test_without_the_lock_a_staged_note_is_read_but_not_moved_into_place(self, github, tmp_path, monkeypatch):
        from modules import repository

        # An update was broken off after the copy was replaced: the copy is MODEL-2, its SHA is
        # only staged, the note in its place is the one of MODEL-1
        path = Path(ms.fetch_model("owner/repo", cache=tmp_path))
        sha_file = path.with_name(path.name + ".sha")
        path.write_bytes(b"MODEL-2")
        staged = path.with_name(path.name + ".sha.new.4242-0123456789ab")
        staged.write_text(blob_sha(b"MODEL-2"), encoding="utf-8")
        github.content = b"MODEL-2"
        before = cached_files(path)
        with monkeypatch.context() as patched:
            patched.setattr(repository, "_acquire_lock", lambda lock_file: None)
            moved = []
            real_replace = repository.os.replace
            patched.setattr(repository.os, "replace", lambda src, dst: moved.append(dst) or real_replace(src, dst))
            # the run without the lock uses the copy (it is the file of the repository) ...
            assert ms.fetch_model("owner/repo", cache=tmp_path) == str(path)
            github.fail = urllib.error.URLError("no network")
            assert ms.fetch_model("owner/repo", cache=tmp_path) == str(path)
            github.fail = None
            # ... and moves no note: the cache is as it was
            assert moved == [] and cached_files(path) == before
            assert repository._cached_sha(path, sha_file, "model", promote=False) == (blob_sha(b"MODEL-2"), False)
            assert cached_files(path) == before
        # the run that holds the lock notes the SHA in its place
        downloads = github.downloads()
        assert ms.fetch_model("owner/repo", cache=tmp_path) == str(path)
        assert sha_file.read_text(encoding="utf-8") == blob_sha(b"MODEL-2") and not staged.exists()
        assert github.downloads() == downloads

    def test_without_the_lock_the_copy_is_checked_again_before_it_is_handed_out_offline(
            self, github, tmp_path, monkeypatch, capsys):
        from modules import repository

        path = Path(ms.fetch_model("owner/repo", cache=tmp_path))
        monkeypatch.setattr(repository, "_acquire_lock", lambda lock_file: None)
        # the copy is as it was noted: it is used without network access
        github.fail = urllib.error.URLError("no network")
        assert ms.fetch_model("owner/repo", cache=tmp_path) == str(path)
        assert "using the cached copy" in capsys.readouterr().out

        # While this run asks the repository, another run puts a new model in the place of the
        # copy and has not noted its SHA yet: the file is not the model this run read the note of
        def replaced_by_another_run_meanwhile(req, timeout=None):
            path.write_bytes(b"MODEL-2")
            raise urllib.error.URLError("no network")

        monkeypatch.setattr(ms.urllib.request, "urlopen", replaced_by_another_run_meanwhile)
        assert ms.fetch_model("owner/repo", cache=tmp_path) is None
        out = capsys.readouterr().out
        assert "using the cached copy" not in out and "could not download the segmentation model" in out

    def test_without_the_lock_an_unchanged_copy_is_checked_again_before_it_is_handed_out(
            self, github, tmp_path, monkeypatch, capsys):
        from modules import repository

        path = Path(ms.fetch_model("owner/repo", cache=tmp_path))
        checked = []
        real_matches = repository.matches_sha
        monkeypatch.setattr(repository, "matches_sha",
                            lambda file, sha, name=None: checked.append(Path(file).name) or real_matches(file, sha, name))
        updates = []
        real_update = repository._update
        monkeypatch.setattr(repository, "_update", lambda *a, **k: updates.append(a) or real_update(*a, **k))
        # under the lock the copy is read once (no other run changes it meanwhile)
        assert ms.fetch_model("owner/repo", cache=tmp_path) == str(path)
        assert checked == [path.name]
        # without it, once more after the repository was asked: the copy is still the model
        monkeypatch.setattr(repository, "_acquire_lock", lambda lock_file: None)
        checked.clear()
        assert ms.fetch_model("owner/repo", cache=tmp_path) == str(path)
        assert checked == [path.name] * 2 and updates == []

        # While this run asks the repository, another run puts a file in the place of the copy
        # and has not noted its SHA yet: the repository has the SHA this run read, the copy has not
        real_urlopen = github.urlopen

        def replaced_by_another_run_meanwhile(req, timeout=None):
            if req.get_header("Accept") != ms.RAW_MEDIA_TYPE:
                path.write_bytes(b"MODEL-X")
            return real_urlopen(req, timeout)

        monkeypatch.setattr(ms.urllib.request, "urlopen", replaced_by_another_run_meanwhile)
        # the copy is not handed out for the model: the run downloads the model for itself
        own = Path(ms.fetch_model("owner/repo", cache=tmp_path))
        assert own != path and own.read_bytes() == b"MODEL-1"
        assert path.read_bytes() == b"MODEL-X" and updates == []  # (the cache is not this run's to change)

    def test_without_the_lock_no_leftover_of_a_model_is_removed(self, github, tmp_path, monkeypatch):
        import os
        import time
        from modules import repository

        path = Path(ms.fetch_model("owner/repo", cache=tmp_path))
        old = time.time() - repository.LEFTOVER_AGE_S - 60
        leftovers = [path.with_name(path.name + ".sha.new.4242-0123456789ab"),
                     path.with_name(path.name + ".4242-0123456789ab.part")]
        for leftover in leftovers:
            leftover.write_bytes(b"left by an update that was broken off")
            os.utime(leftover, (old, old))
        ended = path.with_name("run.17-ba9876543210")  # (the download of a run that was ended at once)
        ended.mkdir()
        repository.lock_of(ended).write_bytes(b"")
        for file in (ended, repository.lock_of(ended)):
            os.utime(file, (old, old))
        with monkeypatch.context() as patched:
            patched.setattr(repository, "_acquire_lock", lambda lock_file: None)
            github.content = b"MODEL-2"
            own = Path(ms.fetch_model("owner/repo", cache=tmp_path))
            assert own.read_bytes() == b"MODEL-2" and path.read_bytes() == b"MODEL-1"
            assert all(leftover.exists() for leftover in leftovers) and ended.exists()
        # the run that holds the lock removes them
        assert ms.fetch_model("owner/repo", cache=tmp_path) == str(path)
        assert not any(leftover.exists() for leftover in leftovers)
        assert not ended.exists() and not repository.lock_of(ended).exists()
        assert own.exists()  # (the download of the run that still lives is its own)

    def test_the_lock_is_held_or_it_is_not(self, tmp_path, monkeypatch):
        from modules import repository

        FakeClock(monkeypatch)
        lock = tmp_path / "entry" / "model.pt.lock"
        with repository.cache_lock(lock, "model") as first:
            assert first is True
            with repository.cache_lock(lock, "model") as second:
                assert second is False  # (another run holds it)
        monkeypatch.setattr(repository, "_os_lock", lambda fd: (_ for _ in ()).throw(OSError("no locking")))
        with repository.cache_lock(lock, "model") as third:
            assert third is False  # (files cannot be locked here)

    def test_whether_a_lock_is_held_can_be_told_or_not(self, tmp_path, monkeypatch):
        from modules import repository

        lock = tmp_path / "plugins.run.1-a.lock"
        assert repository.lock_state(lock) is None  # no such file
        held = repository.hold_lock(lock)
        assert held is not None and repository.lock_state(lock) is True
        repository._os_unlock(held)
        assert repository.lock_state(lock) is False  # it could be taken
        assert repository.lock_state(lock) is False  # (and was given back)
        monkeypatch.setattr(repository, "_os_lock", lambda fd: (_ for _ in ()).throw(OSError("no locking")))
        assert repository.lock_state(lock) is None  # files cannot be locked here
        assert repository.lock_is_held(lock) is False and repository.hold_lock(lock) is None
        monkeypatch.undo()
        repository.drop_lock(lock, held)
        assert not lock.exists()

    def test_a_staged_note_that_is_gone_when_it_is_looked_at_does_not_hide_the_others(
            self, github, tmp_path, monkeypatch):
        import os
        import time
        from modules import repository

        # An update was broken off after the copy was replaced: its staged note is the only one
        # that fits. Another staged note, listed with it, is moved away by its run meanwhile
        path = Path(ms.fetch_model("owner/repo", cache=tmp_path))
        sha_file = path.with_name(path.name + ".sha")
        path.write_bytes(b"MODEL-2")
        older = path.with_name(path.name + ".sha.new.17-ba9876543210")
        older.write_text(blob_sha(b"MODEL-2"), encoding="utf-8")
        before = time.time() - 60
        os.utime(older, (before, before))
        newest = path.with_name(path.name + ".sha.new.99-ffffffffffff")
        newest.write_text(blob_sha(b"MODEL-3"), encoding="utf-8")
        gone = path.with_name(path.name + ".sha.new.4242-0123456789ab")
        real_glob = Path.glob

        def listed_with_one_that_is_gone(self, pattern, *args, **kwargs):
            found = list(real_glob(self, pattern, *args, **kwargs))
            return [found[0], gone, *found[1:]] if self == path.parent and ".new" in pattern else found

        monkeypatch.setattr(Path, "glob", listed_with_one_that_is_gone)
        assert repository._staged_notes(sha_file) == [newest, older]  # the newest first, as ever
        assert repository._cached_sha(path, sha_file, "model") == (blob_sha(b"MODEL-2"), True)

    def test_under_the_lock_the_copy_is_not_read_a_second_time_for_its_note(self, github, tmp_path, monkeypatch):
        from modules import repository

        checked = []
        real_matches = repository.matches_sha
        monkeypatch.setattr(repository, "matches_sha",
                            lambda file, sha, name=None: checked.append(Path(file).name) or real_matches(file, sha, name))
        path = Path(ms.fetch_model("owner/repo", cache=tmp_path))
        assert path.name not in checked  # (only the download was checked, before it took its place)
        github.content = b"MODEL-2"
        checked.clear()
        ms.fetch_model("owner/repo", cache=tmp_path)
        assert checked.count(path.name) == 1  # (the cached copy before; the new one as the download)

    def test_no_empty_folder_is_left_in_the_cache(self, github, tmp_path, monkeypatch):
        from modules import repository

        cache = tmp_path / "cache"
        cache.mkdir()
        github.served = b"MOD"  # the download breaks off
        assert ms.fetch_model("owner/repo", cache=cache) is None
        assert list(cache.iterdir()) == []  # (right after it, not only after a later fetch)
        github.served, github.fail = None, urllib.error.URLError("no network")
        assert ms.fetch_model("owner/repo", cache=cache) is None
        assert list(cache.iterdir()) == []
        # also for a run that went on without the lock
        monkeypatch.setattr(repository, "_os_lock", lambda fd: False)
        monkeypatch.setattr(repository, "LOCK_WAIT_S", 0.0)
        assert ms.fetch_model("owner/repo", cache=cache) is None
        monkeypatch.undo()
        leftover = [p.relative_to(cache).as_posix() for p in cache.rglob("*") if p.is_dir()]
        assert [p for p in cache.rglob("*") if p.is_file() and p.suffix != ".lock"] == [] and len(leftover) <= 2
        # a model that was fetched keeps its folder
        monkeypatch.setattr(ms.urllib.request, "urlopen", github.urlopen)
        monkeypatch.setattr(ms, "_check_loads", lambda file: None)
        github.fail = None
        path = Path(ms.fetch_model("owner/repo", cache=cache))
        assert path.is_file() and path.parent.parent.parent == cache

    def test_a_first_download_without_any_note_is_not_used(self, github, tmp_path, monkeypatch, capsys):
        # (nothing says which model the copy is: the next run could not use it either)
        self._the_staged_note_is_lost(monkeypatch)
        self._no_note_can_be_written(monkeypatch)
        assert ms.fetch_model("owner/repo", cache=tmp_path) is None
        assert "could not download the segmentation model" in capsys.readouterr().out

    def test_an_update_without_any_note_is_not_handed_out_as_the_copy_from_before(
            self, github, tmp_path, monkeypatch, capsys):
        path = Path(ms.fetch_model("owner/repo", cache=tmp_path))
        self._the_staged_note_is_lost(monkeypatch)
        self._no_note_can_be_written(monkeypatch)
        github.content = b"MODEL-2"
        capsys.readouterr()
        # MODEL-2 took the place of the copy, but the only note is the one of MODEL-1
        assert ms.fetch_model("owner/repo", cache=tmp_path) is None
        out = capsys.readouterr().out
        assert "using the cached copy" not in out and "could not download the segmentation model" in out
        assert path.read_bytes() == b"MODEL-2"
        assert path.with_name(path.name + ".sha").read_text(encoding="utf-8") == blob_sha(b"MODEL-1")
        # the next run fetches it again, and notes it
        monkeypatch.undo()
        monkeypatch.setattr(ms.urllib.request, "urlopen", github.urlopen)
        monkeypatch.setattr(ms, "_check_loads", lambda file: None)
        assert ms.fetch_model("owner/repo", cache=tmp_path) == str(path)
        assert path.with_name(path.name + ".sha").read_text(encoding="utf-8") == blob_sha(b"MODEL-2")

    def test_an_update_that_fails_before_the_copy_is_replaced_hands_out_the_copy_checked_again(
            self, github, tmp_path, monkeypatch, capsys):
        from modules import repository

        path = Path(ms.fetch_model("owner/repo", cache=tmp_path))
        checked = []
        real_matches = repository.matches_sha

        def matches(file, sha, name=None):
            checked.append((Path(file).name, sha))
            return real_matches(file, sha, name)

        monkeypatch.setattr(repository, "matches_sha", matches)
        github.content, github.served = b"MODEL-2", b"MOD"  # the download breaks off
        assert ms.fetch_model("owner/repo", cache=tmp_path) == str(path)
        assert "using the cached copy" in capsys.readouterr().out
        assert path.read_bytes() == b"MODEL-1"
        # (before the update, and after it failed: the copy that is there then)
        assert checked.count(("segmentation.pt", blob_sha(b"MODEL-1"))) == 2

    def test_a_copy_that_is_not_updated_is_checked_once(self, github, tmp_path, monkeypatch):
        from modules import repository

        path = Path(ms.fetch_model("owner/repo", cache=tmp_path))
        checked = []
        real_matches = repository.matches_sha
        monkeypatch.setattr(repository, "matches_sha",
                            lambda file, sha, name=None: checked.append(sha) or real_matches(file, sha, name))
        github.fail = urllib.error.URLError("no network")
        assert ms.fetch_model("owner/repo", cache=tmp_path) == str(path)
        assert checked == [blob_sha(b"MODEL-1")]

    def test_a_note_in_its_place_that_cannot_be_read_does_not_hide_the_staged_one(
            self, github, tmp_path, capsys):
        from modules import repository

        # an update was broken off after the copy was replaced; the note in its place is no text
        path = Path(ms.fetch_model("owner/repo", cache=tmp_path))
        sha_file = path.with_name(path.name + ".sha")
        path.write_bytes(b"MODEL-2")
        sha_file.write_bytes(b"\xff\xfe\xff not text")
        staged = path.with_name(path.name + ".sha.new.4242-0123456789ab")
        staged.write_text(blob_sha(b"MODEL-2"), encoding="utf-8")
        capsys.readouterr()
        assert repository._cached_sha(path, sha_file, "model") == (blob_sha(b"MODEL-2"), True)
        assert "damaged" not in capsys.readouterr().out
        assert sha_file.read_text(encoding="utf-8") == blob_sha(b"MODEL-2") and not staged.exists()

    def test_a_staged_note_that_cannot_be_read_does_not_hide_the_next_one(self, github, tmp_path):
        import os
        import time
        from modules import repository

        path = Path(ms.fetch_model("owner/repo", cache=tmp_path))
        sha_file = path.with_name(path.name + ".sha")
        path.write_bytes(b"MODEL-2")
        good = path.with_name(path.name + ".sha.new.17-ba9876543210")
        good.write_text(blob_sha(b"MODEL-2"), encoding="utf-8")
        bad = path.with_name(path.name + ".sha.new.4242-0123456789ab")
        bad.write_bytes(b"\xff\xfe\xff not text")
        newer = time.time() + 60
        os.utime(bad, (newer, newer))  # (the newest staged note is read first)
        assert repository._staged_notes(sha_file)[0] == bad
        assert repository._cached_sha(path, sha_file, "model") == (blob_sha(b"MODEL-2"), True)

    def test_the_note_in_its_place_is_compared_once_more_at_the_end(self, github, tmp_path, monkeypatch):
        from modules import repository

        # A run without the lock reads beside an update: the note in its place is the new SHA
        # already while the copy is still the old file, and the copy is replaced right after.
        # The same SHA must be compared again with the copy that is there at the end
        path = Path(ms.fetch_model("owner/repo", cache=tmp_path))
        sha_file = path.with_name(path.name + ".sha")
        sha_file.write_text(blob_sha(b"MODEL-2"), encoding="utf-8")
        real_staged = repository._staged_notes

        def the_copy_is_replaced_meanwhile(noted_in):
            path.write_bytes(b"MODEL-2")
            return real_staged(noted_in)

        monkeypatch.setattr(repository, "_staged_notes", the_copy_is_replaced_meanwhile)
        assert repository._cached_sha(path, sha_file, "model") == (blob_sha(b"MODEL-2"), True)

    def test_a_staged_note_that_is_moved_while_the_notes_are_read(self, github, tmp_path, monkeypatch, capsys):
        from modules import repository

        # A run without the lock reads the notes while the run that updates the copy moves its
        # staged note into place: the old SHA was read, and the staged note is gone when it is read
        path = Path(ms.fetch_model("owner/repo", cache=tmp_path))
        sha_file = path.with_name(path.name + ".sha")
        path.write_bytes(b"MODEL-2")  # (the copy is replaced already)
        real_staged = repository._staged_notes

        def moved_into_place_meanwhile(noted_in):
            assert real_staged(noted_in) == []
            sha_file.write_text(blob_sha(b"MODEL-2"), encoding="utf-8")
            return [path.with_name(path.name + ".sha.new.4242-0123456789ab")]  # listed, then gone

        monkeypatch.setattr(repository, "_staged_notes", moved_into_place_meanwhile)
        capsys.readouterr()
        assert repository._cached_sha(path, sha_file, "model") == (blob_sha(b"MODEL-2"), True)
        assert "damaged" not in capsys.readouterr().out

    def test_a_copy_without_any_note_that_fits_is_a_miss_once(self, github, tmp_path, capsys):
        from modules import repository

        path = Path(ms.fetch_model("owner/repo", cache=tmp_path))
        path.write_bytes(b"something else")
        capsys.readouterr()
        assert repository._cached_sha(path, path.with_name(path.name + ".sha"), "model") == (None, True)
        assert capsys.readouterr().out.count("incomplete or damaged") == 1
        assert repository._cached_sha(path, path.with_name(path.name + ".sha"), "model", tell=False) == (None, True)
        assert capsys.readouterr().out == ""


class TestTwoRunsAtOnce:
    """Two runs update the same cached model at the same moment. The second
    run is started from inside the first one's download, so the two are
    interleaved the same way every time."""

    @staticmethod
    def _second_run_inside_the_download_of_the_first(github, monkeypatch, second):
        """``second()`` runs once, when the first run asks for the content."""
        real, state = github.urlopen, {"started": False}

        def urlopen(req, timeout=None):
            if req.get_header("Accept") == ms.RAW_MEDIA_TYPE and not state["started"]:
                state["started"] = True
                second()
            return real(req, timeout)

        monkeypatch.setattr(ms.urllib.request, "urlopen", urlopen)

    def test_one_download_fails_and_the_copy_of_the_other_is_used_offline(self, github, tmp_path, monkeypatch):
        clock = FakeClock(monkeypatch)
        path = Path(ms.fetch_model("owner/repo", cache=tmp_path))
        github.content = b"MODEL-2"
        results = {}

        def failing_run():
            # it waited for the lock of the first run, went on without it, and its download broke off
            github.served = b"MOD"
            results["second"] = ms.fetch_model("owner/repo", cache=tmp_path)
            github.served = None

        self._second_run_inside_the_download_of_the_first(github, monkeypatch, failing_run)
        assert ms.fetch_model("owner/repo", cache=tmp_path) == str(path)
        assert results["second"] == str(path)  # (it fell back to the copy that was cached then)
        assert clock.slept == pytest.approx(ms.repository.LOCK_WAIT_S)
        # the run that failed removed only what was its own: the copy of the other is whole
        assert path.read_bytes() == b"MODEL-2"
        assert path.with_name(path.name + ".sha").read_text(encoding="utf-8") == blob_sha(b"MODEL-2")
        assert sorted(p.name for p in path.parent.iterdir()) == ["segmentation.pt", "segmentation.pt.sha"]
        github.fail = urllib.error.URLError("no network")
        assert ms.fetch_model("owner/repo", cache=tmp_path) == str(path)
        assert path.read_bytes() == b"MODEL-2"

    def test_both_downloads_succeed(self, github, tmp_path, monkeypatch):
        FakeClock(monkeypatch)
        path = Path(ms.fetch_model("owner/repo", cache=tmp_path))
        github.content = b"MODEL-2"
        results = {}
        self._second_run_inside_the_download_of_the_first(
            github, monkeypatch, lambda: results.update(second=ms.fetch_model("owner/repo", cache=tmp_path)))
        assert ms.fetch_model("owner/repo", cache=tmp_path) == str(path)
        assert path.read_bytes() == b"MODEL-2"
        # the run that did not get the lock downloaded the model for itself, and published nothing
        own = Path(results["second"])
        assert own != path and own.read_bytes() == b"MODEL-2"
        assert cached_files(path) == {"segmentation.pt": b"MODEL-2",
                                      "segmentation.pt.sha": blob_sha(b"MODEL-2").encode()}
        github.fail = urllib.error.URLError("no network")
        assert ms.fetch_model("owner/repo", cache=tmp_path) == str(path)

    def test_a_run_that_waited_for_the_lock_downloads_nothing(self, github, tmp_path, monkeypatch):
        from modules import repository

        path = Path(ms.fetch_model("owner/repo", cache=tmp_path))
        github.content = b"MODEL-2"
        real_acquire, state = repository._acquire_lock, {"waited": False}

        def the_other_run_updates_while_this_one_waits(lock_file):
            if not state["waited"]:
                state["waited"] = True
                ms.fetch_model("owner/repo", cache=tmp_path)  # the other run, from asking to noting the SHA
            return real_acquire(lock_file)

        monkeypatch.setattr(repository, "_acquire_lock", the_other_run_updates_while_this_one_waits)
        downloads = github.downloads()
        assert ms.fetch_model("owner/repo", cache=tmp_path) == str(path)
        assert github.downloads() == downloads + 1  # the one of the other run
        assert path.read_bytes() == b"MODEL-2"

    def test_staged_notes_are_removed_once_the_note_in_its_place_is_the_one_of_the_copy(self, github, tmp_path):
        # (under the lock no update is at work beside this run: such files are what earlier ones left)
        path = Path(ms.fetch_model("owner/repo", cache=tmp_path))
        fits_nothing = path.with_name(path.name + ".sha.new.4242-0123456789ab")
        fits_nothing.write_text(blob_sha(b"MODEL-3"), encoding="utf-8")
        fits_the_copy = path.with_name(path.name + ".sha.new.17-ba9876543210")
        fits_the_copy.write_text(blob_sha(b"MODEL-1"), encoding="utf-8")
        part = path.with_name(path.name + ".4242-0123456789ab.part")
        part.write_bytes(b"MOD")
        other = path.with_name("tmpabc123.part")  # (no file of an update of this copy)
        other.write_bytes(b"MOD")
        github.fail = urllib.error.URLError("no network")
        assert ms.fetch_model("owner/repo", cache=tmp_path) == str(path)
        assert cached_files(path) == {"segmentation.pt": b"MODEL-1", "tmpabc123.part": b"MOD",
                                      "segmentation.pt.sha": blob_sha(b"MODEL-1").encode()}

    def test_a_staged_note_is_kept_while_it_may_be_the_only_note_of_the_copy(self, github, tmp_path, capsys):
        from modules import repository

        # The note in its place cannot be read, and the staged one does not fit the copy as it is
        # read now: nothing says which model the copy is, and no note is removed for that
        path = Path(ms.fetch_model("owner/repo", cache=tmp_path))
        sha_file = path.with_name(path.name + ".sha")
        sha_file.write_bytes(b"\xff\xfe\xff not text")
        staged = path.with_name(path.name + ".sha.new.4242-0123456789ab")
        staged.write_text(blob_sha(b"MODEL-2"), encoding="utf-8")
        github.fail = urllib.error.URLError("no network")
        assert ms.fetch_model("owner/repo", cache=tmp_path) is None
        assert staged.exists()
        # with the copy the staged note is of, the note is moved into place (and no other is left)
        path.write_bytes(b"MODEL-2")
        assert ms.fetch_model("owner/repo", cache=tmp_path) == str(path)
        assert sha_file.read_text(encoding="utf-8") == blob_sha(b"MODEL-2") and not staged_notes(path)
        # after an update that is done, the notes of earlier ones are removed with it
        staged.write_text(blob_sha(b"MODEL-0"), encoding="utf-8")
        sha_file.write_bytes(b"\xff\xfe\xff not text")
        github.fail, github.content = None, b"MODEL-3"
        assert ms.fetch_model("owner/repo", cache=tmp_path) == str(path)
        assert cached_files(path) == {"segmentation.pt": b"MODEL-3",
                                      "segmentation.pt.sha": blob_sha(b"MODEL-3").encode()}

    def test_the_download_of_a_run_that_was_ended_is_removed_by_the_run_that_holds_the_lock(
            self, github, tmp_path):
        import os
        import time
        from modules import repository

        path = Path(ms.fetch_model("owner/repo", cache=tmp_path))
        old = time.time() - repository.LEFTOVER_AGE_S - 60

        def own_download(run, age=old, lock=True):
            folder = path.with_name(f"run.{run}")
            folder.mkdir()
            (folder / path.name).write_bytes(b"MODEL-9")
            files = [folder] + ([repository.lock_of(folder)] if lock else [])
            if lock:
                repository.lock_of(folder).write_bytes(b"")
            for file in files:
                os.utime(file, (age, age))
            return files

        ended = own_download("4242-0123456789ab")  # its lock is there, and no run holds it
        still_alive = own_download("17-ba9876543210")  # a conversion that takes more than an hour
        holder = os.open(still_alive[-1], os.O_RDWR)
        assert repository._os_lock(holder)
        young = own_download("5-aaaaaaaaaaaa", age=time.time())
        unknown = own_download("6-bbbbbbbbbbbb", lock=False)  # (whether its run lives cannot be told)
        try:
            ms.fetch_model("owner/repo", cache=tmp_path)
            assert not any(file.exists() for file in ended)
            assert all(file.exists() for file in still_alive + young + unknown)
        finally:
            repository._os_unlock(holder)
            os.close(holder)
        # once its run has ended, its download goes as well
        ms.fetch_model("owner/repo", cache=tmp_path)
        assert not any(file.exists() for file in still_alive)
        assert all(file.exists() for file in young + unknown)

    def test_the_files_of_an_update_are_only_there_under_the_lock_of_the_cache(
            self, github, tmp_path, monkeypatch):
        from modules import repository

        path = Path(ms.fetch_model("owner/repo", cache=tmp_path))
        lock = path.with_name(path.name + ".lock")
        seen = []
        real_urlopen, real_note = github.urlopen, repository._note_sha

        def in_the_making():
            return (sorted(p.name[len(path.name):].split(".")[1] for p in staged_notes(path)) != [],
                    list(path.parent.glob(path.name + ".*.part")) != [])

        def urlopen(req, timeout=None):
            if req.get_header("Accept") == ms.RAW_MEDIA_TYPE:  # the download begins
                seen.append(("download", is_locked(lock), *in_the_making()))
            return real_urlopen(req, timeout)

        def note_sha(staged, sha_file, sha):  # the copy is replaced, its SHA is about to be noted
            seen.append(("note", is_locked(lock), *in_the_making()))
            return real_note(staged, sha_file, sha)

        monkeypatch.setattr(ms.urllib.request, "urlopen", urlopen)
        monkeypatch.setattr(repository, "_note_sha", note_sha)
        github.content = b"MODEL-2"
        ms.fetch_model("owner/repo", cache=tmp_path)
        assert seen == [("download", True, True, True), ("note", True, True, False)]
        # and nothing of the update is left: also not of one that fails
        assert sorted(p.name for p in path.parent.iterdir()) == ["segmentation.pt", "segmentation.pt.sha"]
        monkeypatch.setattr(repository, "_note_sha", real_note)
        github.content, github.served = b"MODEL-3", b"MOD"
        ms.fetch_model("owner/repo", cache=tmp_path)
        assert sorted(p.name for p in path.parent.iterdir()) == ["segmentation.pt", "segmentation.pt.sha"]

    def test_the_only_writer_of_the_cached_copy_puts_whole_checked_files_there(
            self, github, tmp_path, monkeypatch, capsys):
        from modules import repository

        # (what the caller of fetch_model opens is a whole model, whichever run put it there)
        path = Path(ms.fetch_model("owner/repo", cache=tmp_path))
        writes = []
        real_replace, real_open = repository.os.replace, repository.os.open

        def replace(src, dst):
            if Path(dst) == path:
                source = Path(src).read_bytes()
                writes.append(("replace", source, repository.matches_sha(Path(src), blob_sha(github.content))))
            return real_replace(src, dst)

        def open_(file, flags, *args, **kwargs):
            if Path(file) == path and flags & (repository.os.O_WRONLY | repository.os.O_RDWR):
                writes.append(("opened for writing",))
            return real_open(file, flags, *args, **kwargs)

        monkeypatch.setattr(repository.os, "replace", replace)
        monkeypatch.setattr(repository.os, "open", open_)
        github.content = b"MODEL-2"
        ms.fetch_model("owner/repo", cache=tmp_path)
        github.content, github.served = b"MODEL-3", b"MOD"  # a download that breaks off
        ms.fetch_model("owner/repo", cache=tmp_path)
        assert writes == [("replace", b"MODEL-2", True)]
        assert path.read_bytes() == b"MODEL-2"
        # a download of the length the repository names, but of another content
        github.served = b"MODEL-X"
        capsys.readouterr()
        assert ms.fetch_model("owner/repo", cache=tmp_path) == str(path)
        out = capsys.readouterr().out
        assert "does not match its SHA" in out and "using the cached copy" in out
        assert writes == [("replace", b"MODEL-2", True)]  # (nothing took the place of the copy)
        assert cached_files(path) == {"segmentation.pt": b"MODEL-2",
                                      "segmentation.pt.sha": blob_sha(b"MODEL-2").encode()}
