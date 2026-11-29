"""Tests for downloading segmentation models from a GitHub repository (model_source).

GitHub is simulated: urllib.request.urlopen is replaced by a fake that serves
file metadata (with a SHA) and raw content.
"""

from __future__ import annotations

import base64
import hashlib
import io
import json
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
    return fake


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


class TestCacheLock:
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
        assert not lock.exists()

    def test_a_second_run_waits_and_then_goes_on_without_it(self, tmp_path, monkeypatch, capsys):
        from modules import repository

        clock = FakeClock(monkeypatch)
        lock = tmp_path / "model.pt.lock"
        with repository.cache_lock(lock, "model") as first:
            with repository.cache_lock(lock, "model") as second:
                assert first and not second
                assert clock.slept == pytest.approx(repository.LOCK_WAIT_S)
                assert "could not be locked for the update" in capsys.readouterr().out
            assert lock.is_file()  # the run that went on without the lock does not give it back
        assert not lock.exists()

    def test_a_second_run_gets_it_once_it_is_given_back(self, tmp_path, monkeypatch):
        from modules import repository

        clock = FakeClock(monkeypatch)
        lock = tmp_path / "model.pt.lock"
        mark = repository._acquire_lock(lock)

        def given_back_while_waiting(seconds):
            clock.now += seconds
            repository._release_lock(lock, mark)

        monkeypatch.setattr(repository.time, "sleep", given_back_while_waiting)
        with repository.cache_lock(lock, "model") as held:
            assert held
        assert not lock.exists()

    def test_the_lock_of_a_run_that_was_ended_is_taken_over(self, tmp_path, monkeypatch):
        import os
        import time
        from modules import repository

        clock = FakeClock(monkeypatch)
        lock = tmp_path / "model.pt.lock"
        ended = repository._acquire_lock(lock)
        old = time.time() - repository.LOCK_STALE_S - 60
        os.utime(lock, (old, old))
        with repository.cache_lock(lock, "model") as held:
            assert held and clock.slept == 0
            # the run that was taken for ended does not give back the lock of the other
            repository._release_lock(lock, ended)
            assert lock.is_file()
        assert not lock.exists()

    def test_a_lock_that_is_not_old_is_not_taken_over(self, tmp_path, monkeypatch):
        import os
        import time
        from modules import repository

        FakeClock(monkeypatch)
        lock = tmp_path / "model.pt.lock"
        repository._acquire_lock(lock)
        recent = time.time() - repository.LOCK_STALE_S + 60
        os.utime(lock, (recent, recent))
        assert repository._acquire_lock(lock) is None

    def test_a_lock_that_cannot_be_written_is_no_error(self, tmp_path, monkeypatch, capsys):
        from modules import repository

        def no_file(*args, **kwargs):
            raise PermissionError("the cache folder cannot be written")

        monkeypatch.setattr(repository.os, "open", no_file)
        with repository.cache_lock(tmp_path / "model.pt.lock", "model") as held:
            assert not held
        assert "going on without the lock" in capsys.readouterr().out

    def test_the_names_of_two_runs_differ(self):
        from modules import repository

        assert repository.run_id() != repository.run_id()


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
        self._second_run_inside_the_download_of_the_first(
            github, monkeypatch, lambda: ms.fetch_model("owner/repo", cache=tmp_path))
        assert ms.fetch_model("owner/repo", cache=tmp_path) == str(path)
        assert path.read_bytes() == b"MODEL-2"
        assert sorted(p.name for p in path.parent.iterdir()) == ["segmentation.pt", "segmentation.pt.sha"]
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

    def test_a_staged_sha_another_run_moved_into_place_is_as_good(self, github, tmp_path, monkeypatch):
        from modules import repository

        path = Path(ms.fetch_model("owner/repo", cache=tmp_path))
        sha_file = path.with_name(path.name + ".sha")
        github.content = b"MODEL-2"
        real_note, state = repository._note_sha, {"read": False}

        def a_reader_was_faster(staged, target, sha):
            if not state["read"]:
                state["read"] = True
                # another run found the new copy with its staged SHA and noted it (see _cached_sha)
                assert repository._cached_sha(path, sha_file, "model") == (blob_sha(b"MODEL-2"), True)
                assert not staged.exists()
            return real_note(staged, target, sha)

        monkeypatch.setattr(repository, "_note_sha", a_reader_was_faster)
        assert ms.fetch_model("owner/repo", cache=tmp_path) == str(path)
        assert sha_file.read_text(encoding="utf-8") == blob_sha(b"MODEL-2")
        assert sorted(p.name for p in path.parent.iterdir()) == ["segmentation.pt", "segmentation.pt.sha"]

    def test_the_staged_sha_of_another_run_at_work_is_left_alone(self, github, tmp_path):
        path = Path(ms.fetch_model("owner/repo", cache=tmp_path))
        other = path.with_name(path.name + ".sha.new.4242-0123456789ab")
        other.write_text(blob_sha(b"MODEL-3"), encoding="utf-8")
        part = path.with_name("tmpabc123.part")
        part.write_bytes(b"MOD")
        # an update that fails, and one that is done: neither removes what is another run's
        github.content, github.served = b"MODEL-2", b"MOD"
        ms.fetch_model("owner/repo", cache=tmp_path)
        github.served = None
        ms.fetch_model("owner/repo", cache=tmp_path)
        assert path.read_bytes() == b"MODEL-2"
        assert other.read_text(encoding="utf-8") == blob_sha(b"MODEL-3") and part.exists()

    def test_what_a_run_that_was_ended_left_is_removed_with_the_next_update(self, github, tmp_path):
        import os
        import time
        from modules import repository

        path = Path(ms.fetch_model("owner/repo", cache=tmp_path))
        leftovers = [path.with_name(path.name + ".sha.new.4242-0123456789ab"), path.with_name("tmpabc123.part"),
                     path.with_name(path.name + ".sha.new")]
        old = time.time() - repository.LEFTOVER_AGE_S - 60
        for leftover in leftovers:
            leftover.write_bytes(b"left")
            os.utime(leftover, (old, old))
        ms.fetch_model("owner/repo", cache=tmp_path)  # nothing new: nothing is touched
        assert all(leftover.exists() for leftover in leftovers)
        github.content = b"MODEL-2"
        ms.fetch_model("owner/repo", cache=tmp_path)
        assert sorted(p.name for p in path.parent.iterdir()) == ["segmentation.pt", "segmentation.pt.sha"]
