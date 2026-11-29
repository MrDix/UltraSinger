"""Tests for what comes from a model repository besides the segmentation
model: the pitch context model (pitch_context_source) and the plugins folder
(repository_plugins), and for the lyrics sources among the plugins.

The repository is simulated: urllib.request.urlopen is replaced by a fake that
serves file metadata, folder listings and raw content. No request leaves the
computer.
"""

from __future__ import annotations

import hashlib
import io
import json
import urllib.error
import urllib.parse
from pathlib import Path

import pytest

from modules import lyrics_sources, repository, repository_plugins as rp
from modules.Pitcher import pitch_context_source as pcs


def blob_sha(content: bytes) -> str:
    """The SHA the repository reports for a file: the SHA-1 of its git blob."""
    return hashlib.sha1(b"blob %d\0" % len(content) + content).hexdigest()


class _Resp(io.BytesIO):
    def __enter__(self):
        return self

    def __exit__(self, *a):
        self.close()


class FakeRepository:
    """The repository ``owner/repo`` with the files ``files`` (path: content)."""

    def __init__(self, files=None):
        self.files: dict[str, bytes] = dict(files or {})
        self.fail = None  # raised for every request (no network)
        self.links: set[str] = set()  # paths listed as symbolic links
        self.extra_entries: list[dict] = []  # entries added to every folder listing as they are
        self.reported_sizes: dict[str, int] = {}  # sizes listed for paths, other than the real ones
        self.truncated = False
        self.requests = []

    def _not_found(self, req):
        return urllib.error.HTTPError(req.full_url, 404, "Not Found", {}, None)

    def _tree(self, folder: str) -> dict:
        entries, folders = [], set()
        for path, content in sorted(self.files.items()):
            if not path.startswith(folder + "/"):
                continue
            relative = path[len(folder) + 1:]
            parts = relative.split("/")
            for depth in range(1, len(parts)):
                folders.add("/".join(parts[:depth]))
            entries.append({"path": relative, "type": "blob", "sha": blob_sha(content),
                            "mode": "120000" if relative in self.links else "100644",
                            "size": self.reported_sizes.get(relative, len(content))})
        entries += [{"path": name, "type": "tree", "mode": "040000", "sha": "t" * 40} for name in sorted(folders)]
        return {"sha": "tree-" + folder, "tree": entries + self.extra_entries, "truncated": self.truncated}

    def urlopen(self, req, timeout=None):
        self.requests.append(req)
        if self.fail:
            raise self.fail
        url = urllib.parse.urlsplit(req.full_url)
        path = urllib.parse.unquote(url.path)
        assert url.netloc == "api.github.com" and path.startswith("/repos/owner/repo"), req.full_url
        path = path[len("/repos/owner/repo"):]
        raw = req.get_header("Accept") == repository.RAW_MEDIA_TYPE
        if path == "":
            return _Resp(json.dumps({"full_name": "owner/repo"}).encode())
        if path.startswith("/git/blobs/"):
            for content in self.files.values():
                if blob_sha(content) == path[len("/git/blobs/"):]:
                    return _Resp(content)
            raise self._not_found(req)
        if path.startswith("/git/trees/tree-"):
            return _Resp(json.dumps(self._tree(path[len("/git/trees/tree-"):])).encode())
        assert path.startswith("/contents/"), req.full_url
        path = path[len("/contents/"):]
        if path in self.files:
            content = self.files[path]
            if raw:
                return _Resp(content)
            return _Resp(json.dumps({"type": "file", "sha": blob_sha(content), "size": len(content)}).encode())
        if any(name.startswith(path + "/") for name in self.files):
            return _Resp(json.dumps({"type": "dir", "sha": "tree-" + path, "entries": []}).encode())
        raise self._not_found(req)

    def downloads(self) -> int:
        return sum(1 for r in self.requests if r.get_header("Accept") == repository.RAW_MEDIA_TYPE)


@pytest.fixture
def repo(monkeypatch):
    fake = FakeRepository()
    monkeypatch.setattr(repository.urllib.request, "urlopen", fake.urlopen)
    monkeypatch.delenv(repository.TOKEN_ENV, raising=False)
    monkeypatch.setattr(rp, "_synced", {})
    monkeypatch.setattr(lyrics_sources, "_loaded_sources", {})
    # The copies of the plugins the runs of a test make for themselves are removed with the
    # test, also when it fails: those in this list, which is the test's own through its end (a
    # test undoes patches of its own in a monkeypatch.context(), not all of them)
    copies = []
    monkeypatch.setattr(rp, "_own_copies", copies)
    try:
        yield fake
    finally:
        assert rp._own_copies is copies, "a test put the list of the program back before its end"
        rp._remove_own_copies(copies)


def pitch_model_bytes(tmp_path, value=0.5) -> bytes:
    """The content of a small, real pitch context model file."""
    import numpy as np
    from modules.Pitcher.pitch_context import N_OUTPUTS, PitchContextModel

    path = tmp_path / "tiny.npz"
    PitchContextModel(feature=[-1] * N_OUTPUTS, threshold=[0.0] * N_OUTPUTS, left=[0] * N_OUTPUTS,
                      right=[0] * N_OUTPUTS, missing_left=[False] * N_OUTPUTS, value=[value] * N_OUTPUTS,
                      tree_root=list(range(N_OUTPUTS)), tree_output=list(range(N_OUTPUTS)),
                      baseline=np.zeros(N_OUTPUTS)).save(path)
    return path.read_bytes()


class TestPitchContextModelSpec:
    def test_the_default_file_of_the_repository_of_the_segmentation_model(self):
        assert pcs.repo_spec(None, "owner/repo") == "owner/repo"
        # (the path of the segmentation model is not the one of the pitch context model)
        assert pcs.repo_spec("", "owner/repo/models/v2.pt") == "owner/repo"
        assert pcs.repo_spec(None, "https://github.com/owner/repo/blob/main/models/v2.pt") == "owner/repo"
        assert pcs.describe("owner/repo") == "owner/repo/pitch_context.npz"

    def test_a_reference_of_its_own_wins(self):
        assert pcs.repo_spec(" other/models/pc/v3.npz ", "owner/repo") == "other/models/pc/v3.npz"
        assert pcs.describe("other/models/pc/v3.npz") == "other/models/pc/v3.npz"

    def test_no_repository(self):
        assert pcs.repo_spec(None, None) is None
        assert pcs.repo_spec("", "not a repository") is None


class TestFetchPitchContextModel:
    def test_downloads_and_caches(self, repo, tmp_path):
        content = pitch_model_bytes(tmp_path)
        repo.files = {"pitch_context.npz": content, "segmentation.pt": b"SEG"}
        cache = tmp_path / "cache"
        path = pcs.fetch_pitch_context_model("owner/repo", cache=cache)
        assert Path(path).read_bytes() == content
        assert Path(path).name == "pitch_context.npz"
        assert repo.downloads() == 1
        # second call: same SHA -> no new download
        assert pcs.fetch_pitch_context_model("owner/repo", cache=cache) == path
        assert repo.downloads() == 1

    def test_new_version_is_downloaded(self, repo, tmp_path):
        repo.files = {"pitch_context.npz": pitch_model_bytes(tmp_path)}
        cache = tmp_path / "cache"
        path = pcs.fetch_pitch_context_model("owner/repo", cache=cache)
        newer = pitch_model_bytes(tmp_path, value=0.25)
        assert newer != repo.files["pitch_context.npz"]
        repo.files["pitch_context.npz"] = newer
        assert pcs.fetch_pitch_context_model("owner/repo", cache=cache) == path
        assert Path(path).read_bytes() == newer
        assert repo.downloads() == 2

    def test_offline_uses_cache(self, repo, tmp_path, capsys):
        repo.files = {"pitch_context.npz": pitch_model_bytes(tmp_path)}
        cache = tmp_path / "cache"
        path = pcs.fetch_pitch_context_model("owner/repo", cache=cache)
        repo.fail = urllib.error.URLError("no network")
        assert pcs.fetch_pitch_context_model("owner/repo", cache=cache) == path
        assert "newer pitch context model" in capsys.readouterr().out

    def test_offline_without_cache(self, repo, tmp_path, capsys):
        repo.fail = urllib.error.URLError("no network")
        assert pcs.fetch_pitch_context_model("owner/repo", cache=tmp_path) is None
        assert "could not download the pitch context model" in capsys.readouterr().out

    def test_a_file_that_is_no_model_is_not_kept(self, repo, tmp_path, capsys):
        repo.files = {"pitch_context.npz": b"not a model"}
        cache = tmp_path / "cache"
        assert pcs.fetch_pitch_context_model("owner/repo", cache=cache) is None
        assert "not a pitch context model" in capsys.readouterr().out
        assert not [p for p in cache.rglob("*") if p.is_file()]

    def test_a_damaged_cached_copy_is_downloaded_again(self, repo, tmp_path, capsys):
        content = pitch_model_bytes(tmp_path)
        repo.files = {"pitch_context.npz": content}
        cache = tmp_path / "cache"
        path = Path(pcs.fetch_pitch_context_model("owner/repo", cache=cache))
        path.write_bytes(content[:10])
        assert pcs.fetch_pitch_context_model("owner/repo", cache=cache) == str(path)
        assert path.read_bytes() == content
        assert "cached pitch context model is incomplete or damaged" in capsys.readouterr().out

    def test_no_such_file_in_the_repository(self, repo, tmp_path):
        repo.files = {"segmentation.pt": b"SEG"}
        assert pcs.fetch_pitch_context_model("owner/repo", cache=tmp_path) is None

    def test_another_path_and_the_token(self, repo, tmp_path):
        content = pitch_model_bytes(tmp_path)
        repo.files = {"pc/v3.npz": content}
        path = pcs.fetch_pitch_context_model("owner/repo/pc/v3.npz", token="secret-token", cache=tmp_path / "cache")
        assert Path(path).read_bytes() == content
        assert all(r.get_header("Authorization") == "Bearer secret-token" for r in repo.requests)

    def test_token_from_environment(self, repo, tmp_path, monkeypatch):
        monkeypatch.setenv(repository.TOKEN_ENV, "env-token")
        repo.files = {"pitch_context.npz": pitch_model_bytes(tmp_path)}
        pcs.fetch_pitch_context_model("owner/repo", cache=tmp_path / "cache")
        assert repo.requests[0].get_header("Authorization") == "Bearer env-token"

    def test_a_file_fetched_as_a_segmentation_model_is_not_handed_out(self, repo, tmp_path, monkeypatch, capsys):
        from modules.Segmentation import model_source

        # one file of the repository named for both models; it is a segmentation model
        monkeypatch.setattr(model_source, "_check_loads", lambda file: None)
        repo.files = {"models/model.bin": b"a segmentation model"}
        cache = tmp_path / "cache"
        segmentation = model_source.fetch_model("owner/repo/models/model.bin", cache=cache)
        assert Path(segmentation).read_bytes() == b"a segmentation model"
        assert pcs.fetch_pitch_context_model("owner/repo/models/model.bin", cache=cache) is None
        assert "not a pitch context model" in capsys.readouterr().out
        # the copy of the segmentation model is still the one of its kind
        downloads = repo.downloads()
        assert model_source.fetch_model("owner/repo/models/model.bin", cache=cache) == segmentation
        assert repo.downloads() == downloads

    def test_the_same_kind_shares_its_copy(self, repo, tmp_path):
        repo.files = {"pitch_context.npz": pitch_model_bytes(tmp_path)}
        cache = tmp_path / "cache"
        first = pcs.fetch_pitch_context_model("owner/repo", cache=cache)
        assert pcs.fetch_pitch_context_model("owner/repo/pitch_context.npz", cache=cache) == first
        assert repo.downloads() == 1
        assert repository.cache_path(cache, "owner", "repo", "pitch_context.npz", pcs.CACHE_KIND) == Path(first)
        assert repository.cache_path(cache, "owner", "repo", "pitch_context.npz") != Path(first)

    def test_a_cache_that_cannot_be_read_is_a_miss(self, repo, tmp_path, capsys):
        content = pitch_model_bytes(tmp_path)
        repo.files = {"pitch_context.npz": content}
        cache = tmp_path / "cache"
        path = Path(pcs.fetch_pitch_context_model("owner/repo", cache=cache))
        path.with_name(path.name + ".sha").write_bytes(b"\xff\xfe\xff not text")
        assert pcs.fetch_pitch_context_model("owner/repo", cache=cache) == str(path)
        assert repo.downloads() == 2
        assert "incomplete or damaged" in capsys.readouterr().out

    def test_the_models_share_the_cache_without_meeting(self, repo, tmp_path):
        from modules.Segmentation import model_source

        assert model_source.TOKEN_ENV == repository.TOKEN_ENV
        assert repository.cache_path(tmp_path, "owner", "repo", "pitch_context.npz") != \
            repository.cache_path(tmp_path, "owner", "repo", "segmentation.pt")


SOURCE = "def find_lyrics(artist, title, duration):\n    return {text!r}\n"


def source(text: str = "la la") -> bytes:
    return SOURCE.format(text=text).encode()


def cached_folder(cache: Path) -> Path:
    """The cached plugins folder of owner/repo: the generation its list of files names (a
    folder that is not there when there is none)."""
    root = cache / "owner__repo"
    current = rp._current(root)
    return current[0] if current else root / "plugins.gen.none"


def cache_entries(cache: Path) -> list[str]:
    """What lies in the cache of owner/repo, but for what runs keep there for themselves:
    "cached" for the cached folder, the names of the others."""
    root, cached = cache / "owner__repo", cached_folder(cache)
    return sorted("cached" if path == cached else path.name for path in root.iterdir()
                  if not path.name.startswith("plugins.run."))


def synced(cache: Path, same: bool = True) -> Path | None:
    """Bring the plugins of owner/repo up to date as ``sync_plugins`` does. Returns the
    cached folder (None when the run got no plugins): the run got a copy of its own of it,
    with the same files (``same``; not what Python wrote next to plugins it loaded)."""
    own = rp.sync_plugins("owner/repo", cache=cache)
    if own is None:
        return None
    cached = cached_folder(cache)
    assert cached.is_dir() and own.parent == cached.parent and own.name.startswith("plugins.run."), own
    if same:
        assert files_in(own) == {path: content for path, content in files_in(cached).items()
                                 if "__pycache__" not in path}
    return cached


def files_in(folder: Path) -> dict[str, bytes]:
    return {path.relative_to(folder).as_posix(): path.read_bytes()
            for path in folder.rglob("*") if path.is_file()}


class TestPluginKinds:
    def test_the_kind_is_the_ending_of_the_file_name(self):
        assert set(rp.PLUGIN_KINDS) == {".lyrics.py"}
        assert rp.kind_of("my_source.lyrics.py") is rp.PLUGIN_KINDS[".lyrics.py"]
        assert rp.kind_of("my_source.py") is None
        assert rp.kind_of("words.lyrics.json") is None
        assert rp.kind_of(".lyrics.py") is None  # a plugin has a name
        assert rp.kind_of("my_source.LYRICS.PY") is None

    def test_the_name_of_a_plugin(self):
        assert rp.plugin_name("my_source.lyrics.py") == "my_source"
        assert rp.plugin_name("my.source.lyrics.py") == "my.source"
        assert rp.plugin_name("my_source.py") == "my_source"
        assert rp.plugin_name("_off.lyrics.py") == "_off"

    def test_a_new_kind_is_an_entry_of_the_list(self, tmp_path, monkeypatch):
        kind = rp.PluginKind(".words.json", "word list", "a loader of its own")
        monkeypatch.setitem(rp.PLUGIN_KINDS, kind.extension, kind)
        for name in ("a.lyrics.py", "b.words.json", "c.words.json", "d.txt"):
            (tmp_path / name).write_text("", encoding="utf-8")
        (tmp_path / "sub").mkdir()
        (tmp_path / "sub" / "e.words.json").write_text("", encoding="utf-8")
        assert rp.kind_of("b.words.json") is kind
        assert [p.name for p in rp.plugin_files(tmp_path, ".words.json")] == ["b.words.json", "c.words.json"]
        assert [p.name for p in rp.plugin_files(tmp_path, ".lyrics.py")] == ["a.lyrics.py"]
        assert rp.plugin_files(tmp_path / "none", ".lyrics.py") == []
        assert rp.plugin_files(None, ".lyrics.py") == []


class TestSyncPlugins:
    FILES = {
        "segmentation.pt": b"SEG",
        "README.md": b"about",
        "plugins/README.md": b"about the plugins",
        "plugins/first.lyrics.py": source("first"),
        "plugins/second.lyrics.py": source("second"),
        "plugins/first/words.json": b'{"a": 1}',
        "plugins/first/deep/more.txt": b"more",
    }
    PLUGINS = {path[len("plugins/"):]: content for path, content in FILES.items() if path.startswith("plugins/")}

    def test_the_folder_is_mirrored_with_its_subfolders(self, repo, tmp_path, capsys):
        repo.files = dict(self.FILES)
        folder = synced(tmp_path)
        assert folder == cached_folder(tmp_path)
        assert files_in(folder) == self.PLUGINS
        assert repo.downloads() == len(self.PLUGINS)
        out = capsys.readouterr().out
        assert "Downloaded 5 plugin file(s)" in out
        assert "README" not in out  # passed over without a word
        assert [p.name for p in rp.plugin_files(folder, ".lyrics.py")] == ["first.lyrics.py", "second.lyrics.py"]

    def test_a_path_in_the_reference_is_ignored(self, repo, tmp_path):
        repo.files = dict(self.FILES)
        folder = rp.sync_plugins("owner/repo/models/v2.pt", cache=tmp_path)
        assert files_in(folder) == self.PLUGINS

    def test_nothing_is_downloaded_again_while_nothing_changed(self, repo, tmp_path):
        repo.files = dict(self.FILES)
        rp.sync_plugins("owner/repo", cache=tmp_path)
        downloads = repo.downloads()
        assert rp.sync_plugins("owner/repo", cache=tmp_path) is not None
        assert repo.downloads() == downloads

    def test_new_changed_and_deleted_files(self, repo, tmp_path):
        repo.files = dict(self.FILES)
        folder = synced(tmp_path)
        downloads = repo.downloads()
        repo.files["plugins/second.lyrics.py"] = source("second, changed")
        repo.files["plugins/third.lyrics.py"] = source("third")
        del repo.files["plugins/first.lyrics.py"]
        del repo.files["plugins/first/deep/more.txt"]
        folder = synced(tmp_path)
        assert repo.downloads() == downloads + 2
        assert files_in(folder) == {path[len("plugins/"):]: content for path, content in repo.files.items()
                                    if path.startswith("plugins/")}
        assert not (folder / "first" / "deep").exists()  # the emptied subfolder went with its file

    def test_a_file_changed_in_the_cache_is_downloaded_again(self, repo, tmp_path):
        repo.files = dict(self.FILES)
        before = synced(tmp_path)
        (before / "first.lyrics.py").write_bytes(b"import os  # changed on this computer\n")
        (before / "added.lyrics.py").write_bytes(b"# put here on this computer\n")
        downloads = repo.downloads()
        folder = synced(tmp_path)
        assert files_in(folder) == self.PLUGINS
        # the cached folder is a new one: the file that was changed was downloaded, the others
        # were copied, and the folder from before is gone with what was put into it
        assert folder != before and not before.exists() and repo.downloads() == downloads + 1
        assert cache_entries(tmp_path) == ["cached", "plugins.json"]

    def test_what_is_put_into_the_cached_folder_does_not_stay(self, repo, tmp_path):
        # (no run loads the plugins from the cached folder: nothing is written there but by an update)
        repo.files = dict(self.FILES)
        before = synced(tmp_path)
        (before / "__pycache__").mkdir()
        (before / "__pycache__" / "first.lyrics.cpython-312.pyc").write_bytes(b"compiled")
        downloads = repo.downloads()
        folder = synced(tmp_path)
        assert files_in(folder) == self.PLUGINS and not (folder / "__pycache__").exists()
        assert repo.downloads() == downloads and not before.exists()

    def test_a_file_in_the_place_of_a_folder_and_subfolders_that_go(self, repo, tmp_path):
        repo.files = {"plugins/a.lyrics.py": source(), "plugins/helpers/tools.py": b"X = 1\n",
                      "plugins/kept/tools.py": b"Y = 2\n", "plugins/gone/deep/tools.py": b"Z = 3\n"}
        synced(tmp_path)
        repo.files = {"plugins/a.lyrics.py": source(), "plugins/helpers": b"now a file",
                      "plugins/kept/tools.py": b"Y = 2\n"}
        downloads = repo.downloads()
        folder = synced(tmp_path)
        assert files_in(folder) == {"a.lyrics.py": source(), "helpers": b"now a file", "kept/tools.py": b"Y = 2\n"}
        assert not (folder / "gone").exists() and repo.downloads() == downloads + 1
        # the copy is whole: nothing is downloaded again, and it is used without network access
        assert synced(tmp_path) == folder and repo.downloads() == downloads + 1
        repo.fail = urllib.error.URLError("no network")
        assert synced(tmp_path) == folder

    @pytest.mark.parametrize("note", ["abc", "g" * 40, ""])
    def test_offline_a_sha_note_cut_short_notes_nothing(self, repo, tmp_path, note):
        repo.files = dict(self.FILES)
        folder = synced(tmp_path)
        manifest = tmp_path / "owner__repo" / "plugins.json"
        noted = json.loads(manifest.read_text(encoding="utf-8"))
        noted["files"]["first.lyrics.py"] = note  # (the list names the cached folder as before)
        manifest.write_text(json.dumps(noted), encoding="utf-8")
        assert rp._current(tmp_path / "owner__repo") == (folder, noted["files"])
        (folder / "first.lyrics.py").write_bytes(b"import os  # changed on this computer\n")
        repo.fail = urllib.error.URLError("no network")
        assert rp.sync_plugins("owner/repo", cache=tmp_path) is None
        # (with the SHA of the file that is there noted in full, the copy is made: it is the
        # note that is not taken, not the folder)
        noted["files"]["first.lyrics.py"] = blob_sha(b"import os  # changed on this computer\n")
        manifest.write_text(json.dumps(noted), encoding="utf-8")
        assert rp.sync_plugins("owner/repo", cache=tmp_path) is not None

    def test_a_folder_in_the_place_of_a_file_and_the_other_way(self, repo, tmp_path):
        repo.files = {"plugins/a.lyrics.py": source(), "plugins/b/data.txt": b"data"}
        folder = synced(tmp_path)
        repo.files = {"plugins/a.lyrics.py/inner.txt": b"inner", "plugins/b": b"now a file"}
        folder = synced(tmp_path)
        assert files_in(folder) == {"a.lyrics.py/inner.txt": b"inner", "b": b"now a file"}

    def test_a_file_renamed_in_other_case(self, repo, tmp_path):
        # on a disk that ignores case the old name is found for the new one
        repo.files = {"plugins/Foo.lyrics.py": source("foo"), "plugins/Data/Words.json": b"{}",
                      "plugins/b.lyrics.py": source("b")}
        folder = synced(tmp_path)
        repo.files = {"plugins/foo.lyrics.py": source("foo"), "plugins/data/Words.json": b"{}",
                      "plugins/b.lyrics.py": source("b")}
        folder = synced(tmp_path)
        assert files_in(folder) == {"foo.lyrics.py": source("foo"), "data/Words.json": b"{}",
                                    "b.lyrics.py": source("b")}
        assert sorted(p.name for p in folder.iterdir()) == ["b.lyrics.py", "data", "foo.lyrics.py"]
        assert [rp.plugin_name(p.name) for p in rp.plugin_files(folder, ".lyrics.py")] == ["b", "foo"]
        # the copy is whole: it is used without network access, and nothing is downloaded again
        downloads = repo.downloads()
        folder = synced(tmp_path)
        assert repo.downloads() == downloads
        repo.fail = urllib.error.URLError("no network")
        folder = synced(tmp_path)
        assert sorted(p.name for p in folder.iterdir()) == ["b.lyrics.py", "data", "foo.lyrics.py"]

    def test_files_of_no_kind_are_told_and_not_used(self, repo, tmp_path, capsys):
        repo.files = {"plugins/a.lyrics.py": source(), "plugins/helper.py": b"X = 1\n",
                      "plugins/b.themes.json": b"{}", "plugins/LICENSE": b"text", "plugins/.gitignore": b"*.pyc",
                      "plugins/data/helper.py": b"Y = 2\n"}
        folder = synced(tmp_path)
        out = capsys.readouterr().out
        assert "plugins/helper.py is no plugin of a kind this version knows (*.lyrics.py): not used" in out
        assert "plugins/b.themes.json is no plugin" in out
        assert "LICENSE" not in out and ".gitignore" not in out and "data/helper.py" not in out
        assert [p.name for p in rp.plugin_files(folder, ".lyrics.py")] == ["a.lyrics.py"]

    def test_a_repository_without_plugins_folder(self, repo, tmp_path, capsys):
        repo.files = dict(self.FILES)
        folder = synced(tmp_path)
        repo.files = {"segmentation.pt": b"SEG"}
        assert rp.sync_plugins("owner/repo", cache=tmp_path) is None
        assert "has no folder plugins" in capsys.readouterr().out
        assert not folder.exists()  # the plugins that are gone from the repository are gone here

    def test_plugins_that_is_a_file(self, repo, tmp_path, capsys):
        repo.files = {"plugins": b"a file"}
        assert rp.sync_plugins("owner/repo", cache=tmp_path) is None
        assert "plugins is not a folder" in capsys.readouterr().out

    def test_offline_uses_the_cached_copy(self, repo, tmp_path, capsys):
        repo.files = dict(self.FILES)
        folder = synced(tmp_path)
        repo.fail = urllib.error.URLError("no network")
        folder = synced(tmp_path)
        assert "using the cached copy" in capsys.readouterr().out
        assert files_in(folder) == self.PLUGINS

    def test_offline_without_a_cached_copy(self, repo, tmp_path, capsys):
        repo.fail = urllib.error.URLError("no network")
        assert rp.sync_plugins("owner/repo", cache=tmp_path) is None
        assert "could not download the plugins" in capsys.readouterr().out

    def test_no_access_is_not_taken_for_no_plugins(self, repo, tmp_path, capsys):
        # a private repository answers 404 to a wrong token, for the folder and for itself
        repo.files = dict(self.FILES)
        folder = synced(tmp_path)
        repo.fail = urllib.error.HTTPError("u", 404, "Not Found", {}, None)
        folder = synced(tmp_path)
        assert files_in(folder) == self.PLUGINS

    def test_offline_a_changed_cached_copy_is_not_used(self, repo, tmp_path):
        repo.files = dict(self.FILES)
        folder = synced(tmp_path)
        (folder / "first.lyrics.py").write_bytes(b"import os  # changed on this computer\n")
        repo.fail = urllib.error.URLError("no network")
        assert rp.sync_plugins("owner/repo", cache=tmp_path) is None

    def test_offline_a_file_put_into_the_cached_copy_is_not_loaded(self, repo, tmp_path):
        repo.files = dict(self.FILES)
        folder = synced(tmp_path)
        (folder / "added.lyrics.py").write_bytes(b"# put here on this computer\n")
        repo.fail = urllib.error.URLError("no network")
        # the run gets the files that were downloaded, and no other
        own = rp.sync_plugins("owner/repo", cache=tmp_path)
        assert files_in(own) == self.PLUGINS and own != folder
        # (with network access again, the file goes from the cached folder)
        repo.fail = None
        folder = synced(tmp_path)
        assert files_in(folder) == self.PLUGINS

    def test_a_download_that_fails_changes_nothing(self, repo, tmp_path, monkeypatch, capsys):
        repo.files = dict(self.FILES)
        before = synced(tmp_path)
        manifest = (tmp_path / "owner__repo" / "plugins.json").read_bytes()
        repo.files["plugins/first.lyrics.py"] = source("first, changed")
        repo.files["plugins/second.lyrics.py"] = source("second, changed")
        real = repo.urlopen

        def second_blob_fails(req, timeout=None):
            if "/git/blobs/" in req.full_url and blob_sha(source("second, changed")) in req.full_url:
                raise urllib.error.URLError("connection reset")
            return real(req, timeout)

        monkeypatch.setattr(repository.urllib.request, "urlopen", second_blob_fails)
        folder = synced(tmp_path)
        assert "using the cached copy" in capsys.readouterr().out
        # the cached folder and its list are the ones from before; the new one that was in the
        # making (with the first file, which was downloaded) is gone
        assert folder == before and files_in(folder) == self.PLUGINS
        assert (tmp_path / "owner__repo" / "plugins.json").read_bytes() == manifest
        assert cache_entries(tmp_path) == ["cached", "plugins.json"]

    def test_a_download_with_other_content_is_not_kept(self, repo, tmp_path, monkeypatch):
        repo.files = {"plugins/a.lyrics.py": source("as listed")}
        real = repo.urlopen

        def other_content(req, timeout=None):
            if "/git/blobs/" in req.full_url:
                return _Resp(source("as served"))
            return real(req, timeout)

        monkeypatch.setattr(repository.urllib.request, "urlopen", other_content)
        assert rp.sync_plugins("owner/repo", cache=tmp_path) is None
        assert not [p for p in tmp_path.rglob("*") if p.is_file()]

    @pytest.mark.parametrize("path", ["../evil.lyrics.py", "a/../../evil.py", "/etc/evil.py", "C:/evil.py",
                                      "a\\evil.py", "a//evil.py", "./evil.py", "evil.py.", "a /evil.py", ""])
    def test_a_path_out_of_the_folder_is_not_taken(self, repo, tmp_path, capsys, path):
        repo.files = {"plugins/a.lyrics.py": source()}
        repo.extra_entries = [{"path": path, "type": "blob", "mode": "100644", "sha": blob_sha(b"x"), "size": 1}]
        assert rp.sync_plugins("owner/repo", cache=tmp_path) is None
        assert "is not used: it holds a file with a path that is not taken" in capsys.readouterr().out
        assert repo.downloads() == 0
        assert not [p for p in tmp_path.rglob("*") if p.is_file()]

    def test_the_same_path_in_other_case_is_not_taken(self, repo, tmp_path, capsys):
        repo.files = {"plugins/a.lyrics.py": source(), "plugins/A.lyrics.py": source("other")}
        assert rp.sync_plugins("owner/repo", cache=tmp_path) is None
        assert "twice" in capsys.readouterr().out

    @pytest.mark.parametrize("files", [
        {"plugins/Data/b.json": b"{}", "plugins/data/a.json": b"[]"},
        {"plugins/a/Deep/x.txt": b"x", "plugins/a/deep/more/y.txt": b"y"},
        {"plugins/Data": b"a file", "plugins/data/a.json": b"[]"},
    ])
    def test_the_same_subfolder_in_other_case_is_not_taken(self, repo, tmp_path, capsys, files):
        # (on a disk that ignores case the two would be one folder, and the copy never whole)
        repo.files = {"plugins/a.lyrics.py": source(), **files}
        assert rp.sync_plugins("owner/repo", cache=tmp_path) is None
        assert "is not used: it holds" in capsys.readouterr().out
        assert repo.downloads() == 0
        assert not [p for p in tmp_path.rglob("*") if p.is_file()]

    def test_subfolders_that_differ_in_more_than_case_are_taken(self, repo, tmp_path):
        repo.files = {"plugins/a.lyrics.py": source(), "plugins/data/a.json": b"[]", "plugins/data/b.json": b"{}",
                      "plugins/data2/a.json": b"[]", "plugins/Other/data/a.json": b"[]"}
        folder = synced(tmp_path)
        assert set(files_in(folder)) == {path[len("plugins/"):] for path in repo.files}
        downloads = repo.downloads()
        folder = synced(tmp_path)
        assert repo.downloads() == downloads

    def test_links_are_not_downloaded(self, repo, tmp_path, capsys):
        repo.files = {"plugins/a.lyrics.py": source(), "plugins/link.lyrics.py": b"../../elsewhere.py"}
        repo.links = {"link.lyrics.py"}
        repo.extra_entries = [{"path": "module", "type": "commit", "mode": "160000", "sha": "c" * 40}]
        folder = synced(tmp_path)
        assert files_in(folder) == {"a.lyrics.py": source()}
        out = capsys.readouterr().out
        assert "plugins/link.lyrics.py is a link" in out and "plugins/module is a link" in out

    def test_too_many_files(self, repo, tmp_path, monkeypatch, capsys):
        monkeypatch.setattr(rp, "MAX_PLUGIN_FILES", 3)
        repo.files = {f"plugins/s{i}.lyrics.py": source(str(i)) for i in range(4)}
        assert rp.sync_plugins("owner/repo", cache=tmp_path) is None
        assert "it holds 4 files, more than 3" in capsys.readouterr().out
        assert repo.downloads() == 0
        del repo.files["plugins/s3.lyrics.py"]
        assert rp.sync_plugins("owner/repo", cache=tmp_path) is not None

    def test_too_large_files(self, repo, tmp_path, monkeypatch, capsys):
        monkeypatch.setattr(rp, "MAX_PLUGIN_BYTES", 100)
        repo.files = {"plugins/a.lyrics.py": b"#" * 60, "plugins/data/b.bin": b"#" * 41}
        assert rp.sync_plugins("owner/repo", cache=tmp_path) is None
        assert "101 bytes together, more than 100" in capsys.readouterr().out
        assert repo.downloads() == 0

    def test_a_file_larger_than_listed_is_broken_off(self, repo, tmp_path, monkeypatch):
        monkeypatch.setattr(rp, "MAX_PLUGIN_BYTES", 100)
        repo.files = {"plugins/a.lyrics.py": b"#" * 500}
        repo.reported_sizes = {"a.lyrics.py": 50}
        assert rp.sync_plugins("owner/repo", cache=tmp_path) is None
        assert not [p for p in tmp_path.rglob("*") if p.is_file()]

    def test_a_listing_cut_short_is_not_taken(self, repo, tmp_path, capsys):
        repo.files = dict(self.FILES)
        repo.truncated = True
        assert rp.sync_plugins("owner/repo", cache=tmp_path) is None
        assert "more files than the repository lists at once" in capsys.readouterr().out

    def test_not_a_repository(self, repo, tmp_path, capsys):
        assert rp.sync_plugins("not a repository", cache=tmp_path) is None
        assert repo.requests == []

    def test_the_token(self, repo, tmp_path, monkeypatch):
        repo.files = dict(self.FILES)
        rp.sync_plugins("owner/repo", token="secret-token", cache=tmp_path)
        assert all(r.get_header("Authorization") == "Bearer secret-token" for r in repo.requests)
        repo.requests.clear()
        monkeypatch.setenv(repository.TOKEN_ENV, "env-token")
        rp.sync_plugins("owner/repo", cache=tmp_path)
        assert repo.requests and all(r.get_header("Authorization") == "Bearer env-token" for r in repo.requests)

    def test_once_in_a_run(self, repo, tmp_path, monkeypatch):
        monkeypatch.setattr(rp, "plugins_cache_dir", lambda: tmp_path)
        repo.files = dict(self.FILES)
        folder = rp.repository_plugins_folder("owner/repo/models/v2.pt")
        requests = len(repo.requests)
        assert rp.repository_plugins_folder("owner/repo") == folder
        assert len(repo.requests) == requests
        assert rp.repository_plugins_folder(None) is None
        assert rp.repository_plugins_folder("not a repository") is None

    def test_a_sync_that_fails_is_told_and_not_tried_again(self, repo, tmp_path, monkeypatch, capsys):
        calls = []

        def fails(spec, token=None, cache=None):
            calls.append(spec)
            raise PermissionError("the cache folder cannot be written")

        monkeypatch.setattr(rp, "sync_plugins", fails)
        assert rp.repository_plugins_folder("owner/repo") is None
        assert "the plugins of owner/repo are not used (PermissionError" in capsys.readouterr().out
        assert rp.repository_plugins_folder("owner/repo") is None
        assert calls == ["owner/repo"]

    def test_cache_dir_is_per_user(self):
        assert rp.plugins_cache_dir().name == "plugins"

    # ---- two runs bring the folder up to date at the same moment. The second run is started
    # from inside a download of the first one, so the two are interleaved the same way every time

    @staticmethod
    def _second_run_inside_a_download_of_the_first(repo, monkeypatch, second, at_download=2):
        real, state = repo.urlopen, {"downloads": 0}

        def urlopen(req, timeout=None):
            if "/git/blobs/" in req.full_url:
                state["downloads"] += 1
                if state["downloads"] == at_download:
                    second()
            return real(req, timeout)

        monkeypatch.setattr(repository.urllib.request, "urlopen", urlopen)

    @staticmethod
    def _no_waiting(monkeypatch):
        clock = {"now": 1000.0}
        monkeypatch.setattr(repository.time, "monotonic", lambda: clock["now"])
        monkeypatch.setattr(repository.time, "sleep", lambda s: clock.__setitem__("now", clock["now"] + s))

    def _whole(self, repo, tmp_path, folder):
        """The cached copy is whole: it is the folder of the repository, nothing of a run in
        the making is left, and it is used without network access."""
        root = tmp_path / "owner__repo"
        assert files_in(folder) == {path[len("plugins/"):]: content for path, content in repo.files.items()
                                    if path.startswith("plugins/")}
        # (a run that could not take the lock keeps the copy of its own: it is not in the making)
        assert folder == cached_folder(tmp_path) and root.is_dir()
        assert cache_entries(tmp_path) == ["cached", "plugins.json"]
        repo.fail = urllib.error.URLError("no network")
        assert synced(tmp_path) == folder
        repo.fail = None

    def test_two_runs_at_once_and_one_download_fails(self, repo, tmp_path, monkeypatch):
        self._no_waiting(monkeypatch)
        repo.files = dict(self.FILES)
        results = {}

        def failing_run():
            # it waited for the lock of the first run, went on without it, and a download broke off
            repo.reported_sizes = {"second.lyrics.py": 1}
            results["second"] = rp.sync_plugins("owner/repo", cache=tmp_path)
            repo.reported_sizes = {}

        self._second_run_inside_a_download_of_the_first(repo, monkeypatch, failing_run)
        folder = synced(tmp_path)
        assert results["second"] is None  # (nothing was cached yet that it could fall back to)
        # the run that failed removed only its own downloads: those of the other are all there
        self._whole(repo, tmp_path, folder)

    def test_two_runs_at_once_over_a_cached_copy(self, repo, tmp_path, monkeypatch):
        self._no_waiting(monkeypatch)
        repo.files = dict(self.FILES)
        folder = synced(tmp_path)
        repo.files["plugins/first.lyrics.py"] = source("first, changed")
        repo.files["plugins/second.lyrics.py"] = source("second, changed")
        repo.files["plugins/third.lyrics.py"] = source("third")
        results = {}

        def failing_run():
            repo.reported_sizes = {"third.lyrics.py": 1}
            results["second"] = rp.sync_plugins("owner/repo", cache=tmp_path)
            repo.reported_sizes = {}

        self._second_run_inside_a_download_of_the_first(repo, monkeypatch, failing_run)
        folder = synced(tmp_path)
        # the copy from before, which was whole then: in a folder of its own, which the run that
        # holds the lock does not change (the cached folder has the new files by now)
        assert results["second"] != folder and results["second"].parent == folder.parent
        assert files_in(results["second"]) == self.PLUGINS
        self._whole(repo, tmp_path, folder)
        assert files_in(folder) != self.PLUGINS

    def test_two_runs_at_once_that_both_succeed(self, repo, tmp_path, monkeypatch):
        self._no_waiting(monkeypatch)
        repo.files = dict(self.FILES)
        results = {}
        self._second_run_inside_a_download_of_the_first(
            repo, monkeypatch, lambda: results.update(second=rp.sync_plugins("owner/repo", cache=tmp_path)))
        folder = synced(tmp_path)
        assert results["second"] != folder and files_in(results["second"]) == self.PLUGINS
        self._whole(repo, tmp_path, folder)

    def test_a_run_that_waited_for_the_lock_downloads_nothing(self, repo, tmp_path, monkeypatch):
        repo.files = dict(self.FILES)
        real_acquire, state = repository._acquire_lock, {"waited": False}

        def the_other_run_syncs_while_this_one_waits(lock_file):
            if not state["waited"]:
                state["waited"] = True
                rp.sync_plugins("owner/repo", cache=tmp_path)  # the other run, from the first to the last step
            return real_acquire(lock_file)

        monkeypatch.setattr(repository, "_acquire_lock", the_other_run_syncs_while_this_one_waits)
        folder = synced(tmp_path)
        assert repo.downloads() == len(self.PLUGINS)  # each file once, by the other run
        self._whole(repo, tmp_path, folder)

    def test_what_earlier_updates_left_is_removed_by_the_run_that_holds_the_lock(self, repo, tmp_path, monkeypatch):
        # (under the lock no other run has an update in the making: such folders are leftovers)
        repo.files = dict(self.FILES)
        root = tmp_path / "owner__repo"
        cached = synced(tmp_path)

        def leftovers():
            for name in ("plugins.gen.17-ba9876543210", "plugins.gen.4242-0123456789ab"):
                (root / name).mkdir(exist_ok=True)
                (root / name / "first.lyrics.py").write_bytes(b"of an update that was broken off")
            (root / "plugins.json.17-ba9876543210.part").write_text("{}", encoding="utf-8")

        leftovers()
        with monkeypatch.context() as patched:  # a run without the lock leaves them where they are
            patched.setattr(repository, "_acquire_lock", lambda lock_file: None)
            rp.sync_plugins("owner/repo", cache=tmp_path)
            assert len(cache_entries(tmp_path)) == 5
        assert synced(tmp_path) == cached  # nothing to update
        assert cache_entries(tmp_path) == ["cached", "plugins.json"]
        leftovers()
        repo.fail = urllib.error.URLError("no network")  # (only the run that could ask the repository)
        assert synced(tmp_path) == cached
        assert len(cache_entries(tmp_path)) == 5
        repo.fail = None
        repo.files["plugins/third.lyrics.py"] = source("third")  # an update
        folder = synced(tmp_path)
        assert folder != cached and cache_entries(tmp_path) == ["cached", "plugins.json"]

    def test_an_update_takes_the_place_of_the_cached_folder_in_one_step(self, repo, tmp_path, monkeypatch):
        repo.files = dict(self.FILES)
        root = tmp_path / "owner__repo"
        lock, manifest = root / "plugins.lock", root / "plugins.json"
        before = synced(tmp_path)
        repo.files["plugins/first.lyrics.py"] = source("first, changed")
        repo.files["plugins/third.lyrics.py"] = source("third")
        del repo.files["plugins/second.lyrics.py"]
        new = {path[len("plugins/"):]: content for path, content in repo.files.items() if path.startswith("plugins/")}
        seen = []
        real_urlopen, real_replace = repo.urlopen, repository.os.replace

        def urlopen(req, timeout=None):
            if "/git/blobs/" in req.full_url:  # while the new folder is written
                seen.append(("download", self._is_locked(lock), cached_folder(tmp_path) == before,
                             files_in(before) == self.PLUGINS))
            return real_urlopen(req, timeout)

        def replace(src, dst):
            if Path(dst) == manifest:  # the one step: the new folder is whole, the cached one is the old one
                generation = root / json.loads(Path(src).read_text(encoding="utf-8"))["generation"]
                seen.append(("switch", self._is_locked(lock), cached_folder(tmp_path) == before,
                             files_in(before) == self.PLUGINS, files_in(generation) == new))
            return real_replace(src, dst)

        monkeypatch.setattr(repository.urllib.request, "urlopen", urlopen)
        monkeypatch.setattr(repository.os, "replace", replace)
        folder = synced(tmp_path)
        assert seen == [("download", True, True, True)] * 2 + [("switch", True, True, True, True)]
        assert folder != before and files_in(folder) == new
        assert not before.exists() and cache_entries(tmp_path) == ["cached", "plugins.json"]

    def test_an_update_whose_list_cannot_be_put_in_place_leaves_the_cached_folder(
            self, repo, tmp_path, monkeypatch, capsys):
        repo.files = dict(self.FILES)
        root = tmp_path / "owner__repo"
        before = synced(tmp_path)
        manifest = (root / "plugins.json").read_bytes()
        repo.files["plugins/first.lyrics.py"] = source("first, changed")
        real_replace = repository.os.replace

        def the_list_cannot_be_put_in_place(src, dst):
            if Path(dst) == root / "plugins.json":
                raise PermissionError("the list cannot be written")
            return real_replace(src, dst)

        with monkeypatch.context() as patched:
            patched.setattr(repository.os, "replace", the_list_cannot_be_put_in_place)
            capsys.readouterr()
            own = rp.sync_plugins("owner/repo", cache=tmp_path)
            # the run gets the plugins from before, from the cached folder as it was
            assert "using the cached copy" in capsys.readouterr().out
            assert files_in(own) == self.PLUGINS
            assert cached_folder(tmp_path) == before and files_in(before) == self.PLUGINS
            assert (root / "plugins.json").read_bytes() == manifest
            # The new folder and its list are left where they are: once the step that names the
            # folder was tried, the update removes neither (it cannot tell that it was not done)
            left = [name for name in cache_entries(tmp_path) if name not in ("cached", "plugins.json")]
            assert len(left) == 2 and sorted(name.split(".")[1] for name in left) == ["gen", "json"]
            repo.fail = urllib.error.URLError("no network")
            assert files_in(rp.sync_plugins("owner/repo", cache=tmp_path)) == self.PLUGINS
            repo.fail = None
        # the next update is done as ever, and removes what the one that failed left
        folder = synced(tmp_path)
        assert folder != before and files_in(folder)["first.lyrics.py"] == source("first, changed")
        assert cache_entries(tmp_path) == ["cached", "plugins.json"]

    def test_a_folder_that_was_named_as_the_cached_one_is_not_removed_by_its_update(
            self, repo, tmp_path, monkeypatch):
        # The step that names the new folder is done, and the update is broken off right then
        # (the program is ended): the folder the list names must be there
        repo.files = dict(self.FILES)
        root = tmp_path / "owner__repo"
        real_replace = repository.os.replace

        def ended_right_after(src, dst):
            real_replace(src, dst)
            if Path(dst) == root / "plugins.json":
                raise KeyboardInterrupt

        with monkeypatch.context() as patched:
            patched.setattr(repository.os, "replace", ended_right_after)
            with pytest.raises(KeyboardInterrupt):
                rp.sync_plugins("owner/repo", cache=tmp_path)
        folder = cached_folder(tmp_path)
        assert files_in(folder) == self.PLUGINS
        repo.fail = urllib.error.URLError("no network")
        assert files_in(rp.sync_plugins("owner/repo", cache=tmp_path)) == self.PLUGINS

    def test_the_list_names_the_cached_folder(self, repo, tmp_path):
        repo.files = dict(self.FILES)
        root = tmp_path / "owner__repo"
        folder = synced(tmp_path)
        noted = json.loads((root / "plugins.json").read_text(encoding="utf-8"))
        assert root / noted["generation"] == folder and folder.name.startswith("plugins.gen.")
        assert noted["files"] == {path: blob_sha(content) for path, content in self.PLUGINS.items()}
        # a list that names no folder of the cache is none
        for generation in ("../elsewhere", "plugins.run.4242-0123456789ab", "plugins.gen.", 7, None):
            (root / "plugins.json").write_text(json.dumps({**noted, "generation": generation}), encoding="utf-8")
            assert rp._current(root) is None
        (root / "plugins.json").write_text(json.dumps({"files": noted["files"]}), encoding="utf-8")
        assert rp._current(root) is None
        repo.fail = urllib.error.URLError("no network")
        assert rp.sync_plugins("owner/repo", cache=tmp_path) is None

    def test_where_files_cannot_be_locked_no_folder_is_removed_for_its_age(self, repo, tmp_path, monkeypatch):
        import os
        import time

        # (the age alone does not say that a run was ended: such folders stay, also over this run)
        repo.files = dict(self.FILES)
        root = tmp_path / "owner__repo"
        old_folders = [root / "plugins.run.17-ba9876543210", root / "plugins.run.4242-0123456789ab",
                       root / "plugins.run.5-aaaaaaaaaaaa"]
        old = time.time() - repository.LEFTOVER_AGE_S - 3600
        for folder in old_folders:
            folder.mkdir(parents=True)
            (folder / "first.lyrics.py").write_bytes(b"of another run")
        rp._lock_of(old_folders[1]).write_bytes(b"")
        for path in (*old_folders, rp._lock_of(old_folders[1])):
            os.utime(path, (old, old))
        monkeypatch.setattr(repository, "_os_lock", lambda fd: (_ for _ in ()).throw(OSError("no locking")))
        own = rp.sync_plugins("owner/repo", cache=tmp_path)
        assert files_in(own) == self.PLUGINS
        assert all((folder / "first.lyrics.py").exists() for folder in old_folders)
        # (no run can hold the lock there, so none brings a cached folder about: the plugins are
        # downloaded for each run, and without network access there are none)
        assert not cached_folder(root.parent).exists() and not (root / "plugins.json").exists()
        repo.fail = urllib.error.URLError("no network")
        assert rp.sync_plugins("owner/repo", cache=tmp_path) is None

    @staticmethod
    def _is_locked(lock: Path) -> bool:
        """Whether a run holds the lock of this file right now (seen through another open handle)."""
        import os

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

    def test_everything_is_done_under_the_lock(self, repo, tmp_path, monkeypatch):
        # (the spies are put in place by the test: sync_plugins cannot leave them out)
        lock = tmp_path / "owner__repo" / "plugins.lock"
        taken, asked_under_the_lock = [], []
        real_acquire, real_urlopen = repository._acquire_lock, repo.urlopen

        def acquire(lock_file):
            taken.append(lock_file)
            return real_acquire(lock_file)

        def urlopen(req, timeout=None):
            asked_under_the_lock.append(self._is_locked(lock))
            return real_urlopen(req, timeout)

        monkeypatch.setattr(repository, "_acquire_lock", acquire)
        monkeypatch.setattr(repository.urllib.request, "urlopen", urlopen)
        repo.files = dict(self.FILES)
        folder = synced(tmp_path)  # all files are downloaded
        downloads = repo.downloads()
        folder = synced(tmp_path)  # nothing to change: no download
        assert repo.downloads() == downloads
        repo.files["plugins/third.lyrics.py"] = source("third")
        folder = synced(tmp_path)  # a new file
        repo.fail = urllib.error.URLError("no network")
        asked_before = len(asked_under_the_lock)
        folder = synced(tmp_path)  # the cached copy
        assert asked_under_the_lock[asked_before:] == [True]  # (asked once, under the lock)
        repo.fail = None
        repo.files = {"segmentation.pt": b"SEG"}
        asked_before = len(asked_under_the_lock)
        assert rp.sync_plugins("owner/repo", cache=tmp_path) is None  # no plugins folder any more
        assert asked_under_the_lock[asked_before:] == [True, True]  # (the folder, then the repository)
        assert taken == [lock] * 5
        assert len(asked_under_the_lock) > 5 and all(asked_under_the_lock)
        assert not self._is_locked(lock)  # and it is given back every time

    def test_the_cached_folder_is_only_read_and_changed_under_the_lock(self, repo, tmp_path, monkeypatch):
        lock = tmp_path / "owner__repo" / "plugins.lock"
        seen = []
        for name in ("_is_up_to_date", "_publish", "_own_copy", "_cached_copy", "_remove_cache"):
            real = getattr(rp, name)
            monkeypatch.setattr(rp, name, lambda *args, _real=real, _name=name, **kwargs: (
                seen.append((_name, self._is_locked(lock))), _real(*args, **kwargs))[1])
        repo.files = dict(self.FILES)
        rp.sync_plugins("owner/repo", cache=tmp_path)
        rp.sync_plugins("owner/repo", cache=tmp_path)
        repo.fail = urllib.error.URLError("no network")
        rp.sync_plugins("owner/repo", cache=tmp_path)
        repo.fail = None
        repo.files = {"segmentation.pt": b"SEG"}
        rp.sync_plugins("owner/repo", cache=tmp_path)
        assert {name for name, _ in seen} == {"_is_up_to_date", "_publish", "_own_copy", "_cached_copy",
                                              "_remove_cache"}
        assert all(locked for _, locked in seen)

    def test_a_run_that_waited_lists_the_folder_only_then(self, repo, tmp_path, monkeypatch):
        # While this run waits for the lock, the repository gets a new file and the other run
        # fetches it: this run must not go by a list it asked for before it waited (and remove it)
        repo.files = dict(self.FILES)
        folder = synced(tmp_path)
        real_acquire, state = repository._acquire_lock, {"waited": False}

        def the_other_run_syncs_while_this_one_waits(lock_file):
            if not state["waited"]:
                state["waited"] = True
                assert repo.requests == []  # (nothing was asked before the lock)
                repo.files["plugins/third.lyrics.py"] = source("third")
                rp.sync_plugins("owner/repo", cache=tmp_path)
            return real_acquire(lock_file)

        repo.requests.clear()
        monkeypatch.setattr(repository, "_acquire_lock", the_other_run_syncs_while_this_one_waits)
        folder = synced(tmp_path)
        assert (folder / "third.lyrics.py").read_bytes() == source("third")
        assert repo.downloads() == 1
        self._whole(repo, tmp_path, folder)

    def test_a_file_that_is_not_found_when_it_is_downloaded_does_not_remove_the_cache(
            self, repo, tmp_path, monkeypatch, capsys):
        # (only the list of the folder says that the folder is gone; the repository answers here)
        repo.files = dict(self.FILES)
        folder = synced(tmp_path)
        repo.files["plugins/first.lyrics.py"] = source("first, changed")
        real = repo.urlopen

        def the_file_is_not_found(req, timeout=None):
            if "/git/blobs/" in req.full_url:
                raise urllib.error.HTTPError(req.full_url, 404, "Not Found", {}, None)
            return real(req, timeout)

        monkeypatch.setattr(repository.urllib.request, "urlopen", the_file_is_not_found)
        capsys.readouterr()
        folder = synced(tmp_path)
        out = capsys.readouterr().out
        assert "using the cached copy" in out and "has no folder" not in out
        assert files_in(folder) == self.PLUGINS  # the copy from before, whole
        monkeypatch.setattr(repository.urllib.request, "urlopen", real)
        repo.fail = urllib.error.URLError("no network")
        folder = synced(tmp_path)

    def test_a_list_of_the_files_that_is_not_found_does_not_remove_the_cache(
            self, repo, tmp_path, monkeypatch, capsys):
        # The folder is there (the repository says so), but the list of its files is not found
        # right after: that is an error of this moment, not a folder that is gone
        repo.files = dict(self.FILES)
        folder = synced(tmp_path)
        real = repo.urlopen

        def the_list_is_not_found(req, timeout=None):
            if "/git/trees/" in req.full_url:
                raise urllib.error.HTTPError(req.full_url, 404, "Not Found", {}, None)
            return real(req, timeout)

        monkeypatch.setattr(repository.urllib.request, "urlopen", the_list_is_not_found)
        capsys.readouterr()
        folder = synced(tmp_path)
        out = capsys.readouterr().out
        assert "using the cached copy" in out and "has no folder" not in out
        assert files_in(folder) == self.PLUGINS
        assert (tmp_path / "owner__repo" / "plugins.json").exists()

    def test_only_the_request_for_the_folder_says_that_it_is_missing(self, repo, monkeypatch):
        repo.files = {"segmentation.pt": b"SEG"}
        with pytest.raises(repository.MissingFolder) as missing:
            repository.remote_folder("owner", "repo", "plugins", None)
        assert isinstance(missing.value.__cause__, urllib.error.HTTPError)
        repo.files = dict(self.FILES)
        real = repo.urlopen

        def the_list_is_not_found(req, timeout=None):
            if "/git/trees/" in req.full_url:
                raise urllib.error.HTTPError(req.full_url, 404, "Not Found", {}, None)
            return real(req, timeout)

        monkeypatch.setattr(repository.urllib.request, "urlopen", the_list_is_not_found)
        with pytest.raises(urllib.error.HTTPError):
            repository.remote_folder("owner", "repo", "plugins", None)

    def test_a_repository_that_may_not_be_read_is_told_as_that(self, repo, tmp_path, capsys):
        # (it answers 404 for the folder and for itself: the message is the one of the answer)
        repo.fail = urllib.error.HTTPError("u", 404, "Not Found", {}, None)
        assert rp.sync_plugins("owner/repo", cache=tmp_path) is None
        out = capsys.readouterr().out
        assert "HTTP 404" in out and "access token" in out and "has no folder" not in out

    def test_no_empty_folder_is_left_in_the_cache(self, repo, tmp_path):
        cache = tmp_path / "cache"
        cache.mkdir()
        repo.files = {"segmentation.pt": b"SEG"}  # a repository without plugins folder
        assert rp.sync_plugins("owner/repo", cache=cache) is None
        assert list(cache.iterdir()) == []
        repo.fail = urllib.error.URLError("no network")  # nothing cached, and no network
        assert rp.sync_plugins("owner/repo", cache=cache) is None
        assert list(cache.iterdir()) == []
        repo.fail = None
        repo.files = {"plugins/a.lyrics.py": b"#" * 500}  # a first download that breaks off
        repo.reported_sizes = {"a.lyrics.py": 50}
        assert rp.sync_plugins("owner/repo", cache=cache) is None
        assert list(cache.iterdir()) == []
        # a folder that was cached and is gone from the repository goes whole
        repo.reported_sizes = {}
        repo.files = dict(self.FILES)
        folder = synced(cache)
        assert folder.is_dir()
        repo.files = {"segmentation.pt": b"SEG"}
        assert rp.sync_plugins("owner/repo", cache=cache) is None
        # (but for the copy the run before made for itself, which goes when that run ends)
        assert [p.name for p in (cache / "owner__repo").iterdir() if not p.name.startswith("plugins.run.")] == []
        rp._remove_own_copies()
        assert list(cache.iterdir()) == []

    def test_the_list_of_the_files_is_not_written_for_a_folder_that_does_not_hold_them(
            self, repo, tmp_path, monkeypatch, capsys):
        # (a file is changed on this computer right after the update put it into the new folder)
        repo.files = dict(self.FILES)
        root = tmp_path / "owner__repo"
        real_replace = repository.os.replace

        def changed_after(src, dst):
            real_replace(src, dst)
            if Path(dst).name == "first.lyrics.py" and Path(dst).parent.name.startswith("plugins.gen."):
                Path(dst).write_bytes(b"# changed\n")

        with monkeypatch.context() as patched:
            patched.setattr(repository.os, "replace", changed_after)
            assert rp.sync_plugins("owner/repo", cache=tmp_path) is None
            assert "could not download the plugins" in capsys.readouterr().out
            assert not root.exists() or cache_entries(tmp_path) == []
        # the next run brings the folder up to date and notes it
        folder = synced(tmp_path)
        assert files_in(folder) == self.PLUGINS

    @staticmethod
    def _cache(root: Path) -> dict[str, bytes]:
        """The files of the cache of a repository (not what runs keep there for themselves)."""
        return {path.relative_to(root).as_posix(): path.read_bytes() for path in root.rglob("*")
                if path.is_file() and not path.relative_to(root).parts[0].startswith("plugins.run.")}

    def test_without_the_lock_nothing_in_the_cache_is_changed(self, repo, tmp_path, monkeypatch, capsys):
        import os
        import time

        repo.files = dict(self.FILES)
        root = tmp_path / "owner__repo"
        cached = synced(tmp_path)
        # (what runs that were ended left: only the run that holds the lock removes it)
        old = time.time() - repository.LEFTOVER_AGE_S - 60
        for name in ("plugins.gen.17-ba9876543210", "plugins.run.4242-0123456789ab"):
            (root / name).mkdir()
            rp._lock_of(root / name).write_bytes(b"")
            for path in (root / name, rp._lock_of(root / name)):
                os.utime(path, (old, old))
        (cached / "added.lyrics.py").write_bytes(b"# put here on this computer")
        before = self._cache(root)
        monkeypatch.setattr(repository, "_acquire_lock", lambda lock_file: None)
        capsys.readouterr()
        # the repository has other files by now: the run gets them in a copy of its own
        repo.files["plugins/first.lyrics.py"] = source("first, changed")
        repo.files["plugins/third.lyrics.py"] = source("third")
        del repo.files["plugins/second.lyrics.py"]
        own = rp.sync_plugins("owner/repo", cache=tmp_path)
        assert "going on without the lock" in capsys.readouterr().out
        assert files_in(own) == {path[len("plugins/"):]: content for path, content in repo.files.items()
                                 if path.startswith("plugins/")}
        assert self._cache(root) == before
        # without network access it gets the files that were downloaded into the cached folder
        repo.fail = urllib.error.URLError("no network")
        assert files_in(rp.sync_plugins("owner/repo", cache=tmp_path)) == self.PLUGINS
        assert self._cache(root) == before
        # and a plugins folder that is gone from the repository leaves the cached one where it is
        repo.fail, repo.files = None, {"segmentation.pt": b"SEG"}
        assert rp.sync_plugins("owner/repo", cache=tmp_path) is None
        assert self._cache(root) == before
        # (the folder of an update that was broken off, the copy of a run that was ended, and the
        # lock file that says so: all still there)
        assert (root / "plugins.gen.17-ba9876543210").is_dir() and (root / "plugins.run.4242-0123456789ab").is_dir()
        assert rp._lock_of(root / "plugins.run.4242-0123456789ab").exists()

    def test_without_the_lock_and_without_a_cached_folder_the_plugins_are_the_runs_own(
            self, repo, tmp_path, monkeypatch):
        monkeypatch.setattr(repository, "_acquire_lock", lambda lock_file: None)
        repo.files = dict(self.FILES)
        root = tmp_path / "owner__repo"
        own = rp.sync_plugins("owner/repo", cache=tmp_path)
        assert files_in(own) == self.PLUGINS and repo.downloads() == len(self.PLUGINS)
        assert self._cache(root) == {} and not cached_folder(root.parent).exists()
        repo.fail = urllib.error.URLError("no network")
        assert rp.sync_plugins("owner/repo", cache=tmp_path) is None
        rp._remove_own_copies()
        assert list(tmp_path.iterdir()) == []

    def test_a_run_without_the_lock_never_gets_files_of_two_states(self, repo, tmp_path, monkeypatch):
        # The run that holds the lock brings the cached folder from one state of the repository
        # to the next while the run without the lock collects its files: each file it takes
        # from the cached folder is compared with the one list it goes by
        repo.files = dict(self.FILES)
        cached = synced(tmp_path)
        old = dict(self.PLUGINS)
        new = {"first.lyrics.py": source("first, changed"), "second.lyrics.py": source("second, changed")}
        for name, content in new.items():
            repo.files["plugins/" + name] = content
        monkeypatch.setattr(repository, "_acquire_lock", lambda lock_file: None)
        real_copy = rp._copy_capped

        def changed_by_the_holder_meanwhile(src, dst, limit):
            # (after this run listed the old state offline, or the new one online)
            (cached / "second.lyrics.py").write_bytes(
                old["second.lyrics.py"] if online else new["second.lyrics.py"])
            return real_copy(src, dst, limit)

        monkeypatch.setattr(rp, "_copy_capped", changed_by_the_holder_meanwhile)
        # with network access: the list is the new one; what is cached of the old one is downloaded
        online = True
        folder = rp.sync_plugins("owner/repo", cache=tmp_path)
        assert files_in(folder) == {**old, **new} and folder != cached
        # without: the list is the one of the cached folder; a file that is another one by now
        # cannot be had, and the run gets no plugins rather than files of two states
        online = False
        (cached / "second.lyrics.py").write_bytes(old["second.lyrics.py"])
        repo.fail = urllib.error.URLError("no network")
        assert rp.sync_plugins("owner/repo", cache=tmp_path) is None
        # the cached folder was not changed by the run without the lock (another run holds it)
        assert (cached / "first.lyrics.py").read_bytes() == old["first.lyrics.py"]

    def test_while_another_run_holds_the_lock_the_cached_folder_is_left_alone(self, repo, tmp_path, monkeypatch):
        root = tmp_path / "owner__repo"
        repo.files = dict(self.FILES)
        with monkeypatch.context() as patched:
            patched.setattr(repository, "_acquire_lock", lambda lock_file: None)
            folder = rp.sync_plugins("owner/repo", cache=tmp_path)
            assert files_in(folder) == self.PLUGINS and folder.name.startswith("plugins.run.")
            assert not cached_folder(root.parent).exists() and not (root / "plugins.json").exists()
        # nor is a cached folder removed for a repository that has none any more
        cached = synced(tmp_path)
        with monkeypatch.context() as patched:
            patched.setattr(repository, "_acquire_lock", lambda lock_file: None)
            repo.files = {"segmentation.pt": b"SEG"}
            assert rp.sync_plugins("owner/repo", cache=tmp_path) is None
        assert files_in(cached) == self.PLUGINS

    def test_every_run_gets_a_copy_of_its_own(self, repo, tmp_path):
        repo.files = dict(self.FILES)
        first = rp.sync_plugins("owner/repo", cache=tmp_path)
        second = rp.sync_plugins("owner/repo", cache=tmp_path)
        cached = cached_folder(tmp_path)
        assert first != second and cached not in (first, second)
        assert first.parent == second.parent == cached.parent
        assert files_in(first) == files_in(second) == files_in(cached) == self.PLUGINS
        assert repo.downloads() == len(self.PLUGINS)  # (the copies are made from the cached folder)
        # a later run updates the cached folder: the run before still has the files it was given
        repo.files["plugins/first.lyrics.py"] = source("first, changed")
        del repo.files["plugins/second.lyrics.py"]
        third = rp.sync_plugins("owner/repo", cache=tmp_path)
        assert files_in(first) == files_in(second) == self.PLUGINS
        assert not cached.exists()  # (the cached folder is a new one; no run read the old one in its place)
        cached = cached_folder(tmp_path)
        assert files_in(third) == files_in(cached) != self.PLUGINS
        # and what Python writes next to the plugins it loaded is the run's own as well
        (first / "__pycache__").mkdir()
        (first / "__pycache__" / "first.lyrics.cpython-312.pyc").write_bytes(b"compiled")
        fourth = rp.sync_plugins("owner/repo", cache=tmp_path)
        assert not (fourth / "__pycache__").exists() and not (cached / "__pycache__").exists()

    def test_the_copy_is_made_under_the_lock_from_files_that_are_compared(self, repo, tmp_path, monkeypatch):
        repo.files = dict(self.FILES)
        cached = synced(tmp_path)
        lock = tmp_path / "owner__repo" / "plugins.lock"
        copied_under_the_lock = []
        real_copy = rp._copy_capped

        def copy(src, dst, limit):
            copied_under_the_lock.append(self._is_locked(lock))
            return real_copy(src, dst, limit)

        monkeypatch.setattr(rp, "_copy_capped", copy)
        own = rp.sync_plugins("owner/repo", cache=tmp_path)
        assert copied_under_the_lock == [True] * len(self.PLUGINS)
        assert files_in(own) == self.PLUGINS
        # a cached file that is not the one of the list (changed on this computer) is not handed on:
        # offline the run gets no plugins, with network access the file is fetched again
        monkeypatch.setattr(rp, "_copy_capped", real_copy)
        (cached / "first.lyrics.py").write_bytes(b"import os  # changed on this computer\n")
        repo.fail = urllib.error.URLError("no network")
        assert rp.sync_plugins("owner/repo", cache=tmp_path) is None
        repo.fail = None
        assert files_in(rp.sync_plugins("owner/repo", cache=tmp_path)) == self.PLUGINS

    def test_the_copies_of_a_run_are_removed_when_it_ends(self, repo, tmp_path, monkeypatch):
        repo.files = dict(self.FILES)
        root = tmp_path / "owner__repo"
        first = rp.sync_plugins("owner/repo", cache=tmp_path)
        second = rp.sync_plugins("owner/repo", cache=tmp_path)
        other = root / "plugins.run.4242-0123456789ab"  # (the copy of another run)
        other.mkdir()
        assert [folder for folder, _held in rp._own_copies] == [first, second]
        assert all(repository.lock_is_held(rp._lock_of(folder)) for folder in (first, second))
        rp._remove_own_copies()  # (registered to run when the program ends)
        assert not first.exists() and not second.exists() and other.exists()
        assert rp._own_copies == [] and cached_folder(root.parent).is_dir()
        # nothing is left for it of a run that got no plugins
        (cached_folder(root.parent) / "first.lyrics.py").write_bytes(b"import os  # changed on this computer")
        repo.fail = urllib.error.URLError("no network")
        assert rp.sync_plugins("owner/repo", cache=tmp_path) is None
        assert rp._own_copies == []
        assert cache_entries(tmp_path) == ["cached", "plugins.json"] and other.exists()
        assert [p.name for p in root.glob("plugins.run.*")] == [other.name]

    def test_a_copy_that_cannot_be_removed_keeps_its_lock_file_for_a_later_run(
            self, repo, tmp_path, monkeypatch):
        import os
        import time

        # (a plugin keeps a file of its own open until the program ends: the folder cannot be removed)
        repo.files = dict(self.FILES)
        root = tmp_path / "owner__repo"
        own = rp.sync_plugins("owner/repo", cache=tmp_path)
        lock = rp._lock_of(own)
        with monkeypatch.context() as patched:
            patched.setattr(repository.shutil, "rmtree", lambda folder, ignore_errors=False: None)
            rp._remove_own_copies()
        # the lock is given back, and its file is left with the folder
        assert own.is_dir() and lock.exists() and repository.lock_state(lock) is False
        # a later run that holds the lock of the cache removes both, once they are old
        rp.sync_plugins("owner/repo", cache=tmp_path)
        assert own.is_dir()  # (not yet: it may be in the making)
        old = time.time() - repository.LEFTOVER_AGE_S - 60
        for path in (own, lock):
            os.utime(path, (old, old))
        rp.sync_plugins("owner/repo", cache=tmp_path)
        assert not own.exists() and not lock.exists()
        rp._remove_own_copies()
        assert cache_entries(tmp_path) == ["cached", "plugins.json"] and not list(root.glob("plugins.run.*"))

    def test_a_copy_in_the_making_that_cannot_be_removed_keeps_its_lock_file(self, repo, tmp_path, monkeypatch):
        repo.files = dict(self.FILES)
        cached = synced(tmp_path)
        rp._remove_own_copies()
        (cached / "first.lyrics.py").write_bytes(b"import os  # changed on this computer")
        repo.fail = urllib.error.URLError("no network")
        monkeypatch.setattr(repository.shutil, "rmtree", lambda folder, ignore_errors=False: None)
        assert rp.sync_plugins("owner/repo", cache=tmp_path) is None
        left, = [p for p in (tmp_path / "owner__repo").glob("plugins.run.*") if p.is_dir()]
        assert rp._lock_of(left).exists() and repository.lock_state(rp._lock_of(left)) is False

    def test_the_copies_are_removed_when_the_program_ends(self, tmp_path):
        import subprocess
        import sys

        # (a program of its own: the cleanup is the one the module registers for its end)
        program = (
            "import sys\n"
            "from pathlib import Path\n"
            "sys.path.insert(0, sys.argv[1])\n"
            "from modules import repository, repository_plugins as rp\n"
            "folder = Path(sys.argv[2])\n"
            "held = repository.hold_lock(rp._lock_of(folder))\n"
            "folder.mkdir(parents=True)\n"
            "(folder / 'first.lyrics.py').write_text('X = 1')\n"
            "rp._own_copies.append((folder, held))\n"
            "print('made' if folder.is_dir() and rp._lock_of(folder).exists() else 'not made')\n")
        folder = tmp_path / "owner__repo" / "plugins.run.1-abcdef012345"
        source_folder = str(Path(repository.__file__).resolve().parent.parent)
        done = subprocess.run([sys.executable, "-B", "-c", program, source_folder, str(folder)],
                              capture_output=True, text=True, timeout=120)
        assert done.returncode == 0 and done.stdout.strip() == "made", done.stderr
        assert not folder.exists() and not rp._lock_of(folder).exists()
        assert not folder.parent.exists()  # (nothing else was cached there)

    def test_the_copy_of_a_run_that_still_lives_is_not_removed_however_old(self, repo, tmp_path):
        import os
        import time

        # A conversion can take longer than the age after which leftovers are removed: its run
        # holds the lock of its copy, and a later run leaves the copy alone
        repo.files = dict(self.FILES)
        root = tmp_path / "owner__repo"
        long_ago = time.time() - repository.LEFTOVER_AGE_S - 3600

        def a_copy(name, held):
            folder = root / name
            folder.mkdir(parents=True)
            (folder / "first.lyrics.py").write_bytes(b"a copy")
            lock = rp._lock_of(folder)
            lock.write_bytes(b"")
            handle = os.open(lock, os.O_RDWR)
            if held:
                assert repository._os_lock(handle)  # (as the run that lives holds it)
            else:
                os.close(handle)
            for path in (folder, lock):
                os.utime(path, (long_ago, long_ago))
            return folder, handle

        in_use, handle = a_copy("plugins.run.4242-0123456789ab", held=True)
        ended, _ = a_copy("plugins.run.17-ba9876543210", held=False)
        no_lock = root / "plugins.run.5-aaaaaaaaaaaa"  # (of a run that could not lock: it may still live)
        no_lock.mkdir()
        orphan = root / "plugins.run.6-bbbbbbbbbbbb.lock"  # (its folder is gone already)
        orphan.write_bytes(b"")
        for path in (no_lock, orphan):
            os.utime(path, (long_ago, long_ago))
        try:
            rp.sync_plugins("owner/repo", cache=tmp_path)
            assert (in_use / "first.lyrics.py").read_bytes() == b"a copy" and rp._lock_of(in_use).exists()
            assert not ended.exists() and not rp._lock_of(ended).exists()
            assert not orphan.exists()
            assert no_lock.exists()  # (whether its run lives cannot be told: it stays)
            # (also when the cached folder goes, with the plugins folder of the repository)
            repo.files = {"segmentation.pt": b"SEG"}
            assert rp.sync_plugins("owner/repo", cache=tmp_path) is None
            assert (in_use / "first.lyrics.py").exists()
        finally:
            repository._os_unlock(handle)
            os.close(handle)
        # once its run has ended, it is removed like the others
        repo.files = dict(self.FILES)
        rp.sync_plugins("owner/repo", cache=tmp_path)
        assert not in_use.exists() and not rp._lock_of(in_use).exists()

    def test_the_copy_of_this_run_outlives_the_age_of_leftovers(self, repo, tmp_path, monkeypatch):
        import os
        import time

        # (the same run looks lyrics up a second time, more than an hour into its conversion)
        repo.files = dict(self.FILES)
        first = rp.sync_plugins("owner/repo", cache=tmp_path)
        long_ago = time.time() - repository.LEFTOVER_AGE_S - 3600
        for path in (first, rp._lock_of(first)):
            os.utime(path, (long_ago, long_ago))
        second = rp.sync_plugins("owner/repo", cache=tmp_path)  # (as another run would)
        assert files_in(first) == files_in(second) == self.PLUGINS
        rp._remove_own_copies()
        assert not first.exists() and not second.exists()
        assert not list((tmp_path / "owner__repo").glob("plugins.run.*"))

    def test_no_more_of_a_cached_file_is_copied_than_the_file_of_the_list_has(
            self, repo, tmp_path, monkeypatch):
        # (the cached file was replaced on this computer by a far larger one)
        repo.files = dict(self.FILES)
        cached = synced(tmp_path)
        rp._remove_own_copies()
        large = b"#" * 100_000
        (cached / "first" / "words.json").write_bytes(large)
        written = []
        real_copy = rp._copy_capped

        def copy(source, target, limit):
            done = real_copy(source, target, limit)
            written.append((source.name, limit, done, target.exists()))
            return done

        monkeypatch.setattr(rp, "_copy_capped", copy)
        # A run that does not bring the cached folder up to date itself (another run holds the
        # lock) goes by the list of the repository: no more is copied than the file has there,
        # no part of the large file is left, and the file of the list is downloaded in its place
        monkeypatch.setattr(repository, "_acquire_lock", lambda lock_file: None)
        downloads = repo.downloads()
        own = rp.sync_plugins("owner/repo", cache=tmp_path)
        assert ("words.json", len(self.PLUGINS["first/words.json"]), False, False) in written
        assert files_in(own) == self.PLUGINS and repo.downloads() == downloads + 1
        assert (cached / "first" / "words.json").read_bytes() == large  # (the cached folder is not its to change)
        # without network access the size of the file is not known, only the limit of all files
        # together: the copy is compared with its SHA, removed, and the run gets no plugins
        rp._remove_own_copies()
        written.clear()
        repo.fail = urllib.error.URLError("no network")
        assert rp.sync_plugins("owner/repo", cache=tmp_path) is None
        assert [(name, done) for name, _limit, done, _there in written if name == "words.json"] == [
            ("words.json", True)]
        assert not list((tmp_path / "owner__repo").glob("plugins.run.*"))

    def test_a_copy_is_cut_off_at_its_limit(self, tmp_path):
        source_file, target = tmp_path / "source.bin", tmp_path / "target.bin"
        source_file.write_bytes(b"0123456789")
        assert rp._copy_capped(source_file, target, 10) is True and target.read_bytes() == b"0123456789"
        assert rp._copy_capped(source_file, target, 9) is False and not target.exists()
        assert rp._copy_capped(source_file, target, 0) is False and not target.exists()
        source_file.write_bytes(b"")
        assert rp._copy_capped(source_file, target, 0) is True and target.read_bytes() == b""

    def test_the_copies_together_stay_within_the_limit(self, repo, tmp_path, monkeypatch):
        repo.files = {"plugins/a.lyrics.py": b"#" * 60, "plugins/data/b.bin": b"#" * 40}
        synced(tmp_path)
        rp._remove_own_copies()
        # (the limit is smaller by now than what is cached: no copy of more than it is made)
        monkeypatch.setattr(rp, "MAX_PLUGIN_BYTES", 99)
        repo.fail = urllib.error.URLError("no network")
        assert rp.sync_plugins("owner/repo", cache=tmp_path) is None
        assert not list((tmp_path / "owner__repo").glob("plugins.run.*"))

    def test_a_copy_that_could_not_be_made_leaves_no_lock(self, repo, tmp_path):
        repo.files = dict(self.FILES)
        cached = synced(tmp_path)
        rp._remove_own_copies()
        (cached / "first.lyrics.py").write_bytes(b"import os  # changed on this computer")
        repo.fail = urllib.error.URLError("no network")
        assert rp.sync_plugins("owner/repo", cache=tmp_path) is None
        assert not list((tmp_path / "owner__repo").glob("plugins.run.*"))

    def test_the_lock_file_of_a_copy_that_could_not_be_removed_stays_with_it(self, repo, tmp_path, monkeypatch):
        import os
        import time

        repo.files = dict(self.FILES)
        root = tmp_path / "owner__repo"
        stays, gone = root / "plugins.run.17-ba9876543210", root / "plugins.run.4242-0123456789ab"
        old = time.time() - repository.LEFTOVER_AGE_S - 60
        stays.mkdir(parents=True)
        (stays / "first.lyrics.py").write_bytes(b"still open in another program")
        for lock in (rp._lock_of(stays), rp._lock_of(gone)):  # (the folder of the second is gone already)
            lock.write_bytes(b"")
        for path in (stays, rp._lock_of(stays), rp._lock_of(gone)):
            os.utime(path, (old, old))
        real_rmtree = repository.shutil.rmtree
        with monkeypatch.context() as patched:
            patched.setattr(repository.shutil, "rmtree", lambda folder, ignore_errors=False: (
                None if Path(folder) == stays else real_rmtree(folder, ignore_errors=ignore_errors)))
            synced(tmp_path)
            # the lock file of the folder that is still there stays, so that it is tried again
            assert stays.is_dir() and rp._lock_of(stays).exists()
            assert not rp._lock_of(gone).exists()
        os.utime(stays, (old, old))
        synced(tmp_path)
        assert not stays.exists() and not rp._lock_of(stays).exists()

    @staticmethod
    def _left_lock_file(root: Path, name: str) -> Path:
        """The lock file of a run that was ended long ago, whose folder is gone."""
        import os
        import time

        lock = root / name
        root.mkdir(parents=True, exist_ok=True)
        lock.write_bytes(b"")
        old = time.time() - repository.LEFTOVER_AGE_S - 60
        os.utime(lock, (old, old))
        return lock

    def test_a_lock_file_is_held_from_the_look_at_its_folder_to_its_removal(self, tmp_path, monkeypatch):
        # A run comes for the lock file between the two steps of the run that removes what was
        # left: it does not get it, so it makes no folder whose lock file is removed under it
        root = tmp_path / "owner__repo"
        lock = self._left_lock_file(root, "plugins.run.4242-0123456789ab.lock")
        seen = []
        real_release = repository._release_lock

        def a_run_comes_for_it(lock_file, fd):  # (the folder was looked at; the lock file is about to go)
            seen.append((repository.lock_state(lock_file), repository.hold_lock(lock_file)))
            return real_release(lock_file, fd)

        monkeypatch.setattr(repository, "_release_lock", a_run_comes_for_it)
        repository.remove_abandoned(root, "plugins.run")
        assert seen == [(True, None)] and not lock.exists()
        # after, the run takes a lock file of its own making
        monkeypatch.setattr(repository, "_release_lock", real_release)
        held = repository.hold_lock(lock)
        assert held is not None and repository._is_file_at(held, lock) and repository.lock_state(lock) is True
        repository.remove_abandoned(root, "plugins.run")  # (not removed while it is held)
        assert lock.exists()
        repository.drop_lock(lock, held)

    def test_a_run_whose_lock_file_is_removed_before_it_is_locked_takes_a_new_one(self, tmp_path, monkeypatch):
        # A run opened its lock file and has not locked it yet when the run that removes what was
        # left takes the file for one that was left: the run does not make its folder without a
        # lock file that is there and held
        root = tmp_path / "owner__repo"
        lock = self._left_lock_file(root, "plugins.run.4242-0123456789ab.lock")
        real_lock, state = repository._os_lock, {"swept": False}

        def swept_before_it_is_locked(fd):
            if not state["swept"]:
                state["swept"] = True
                repository.remove_abandoned(root, "plugins.run")
            return real_lock(fd)

        monkeypatch.setattr(repository, "_os_lock", swept_before_it_is_locked)
        held = repository.hold_lock(lock)
        assert state["swept"] and held is not None
        # the lock the run holds is the one of the file at the path: a later run sees it held
        assert lock.exists() and repository._is_file_at(held, lock)
        monkeypatch.setattr(repository, "_os_lock", real_lock)
        assert repository.lock_state(lock) is True
        folder = root / "plugins.run.4242-0123456789ab"
        folder.mkdir()
        repository.remove_abandoned(root, "plugins.run")
        assert folder.is_dir() and lock.exists()
        repository.remove_own_folder(folder, held)
        assert not folder.exists() and not lock.exists()

    def test_a_lock_file_that_is_replaced_again_and_again_is_not_taken_for_held(self, tmp_path, monkeypatch):
        lock = tmp_path / "plugins.run.4242-0123456789ab.lock"
        checks = []
        monkeypatch.setattr(repository, "_is_file_at", lambda fd, path: checks.append(fd) or False)
        assert repository.hold_lock(lock) is None
        assert len(checks) == repository._LOCK_RETRIES + 1
        monkeypatch.undo()
        held = repository.hold_lock(lock)  # (no lock was left held on the way)
        assert held is not None
        repository.drop_lock(lock, held)

    def test_no_lock_file_is_made_for_a_folder_that_has_none(self, tmp_path):
        import os
        import time

        root = tmp_path / "owner__repo"
        folder = root / "plugins.run.4242-0123456789ab"
        folder.mkdir(parents=True)
        old = time.time() - repository.LEFTOVER_AGE_S - 60
        os.utime(folder, (old, old))
        repository.remove_abandoned(root, "plugins.run")
        assert folder.is_dir() and not repository.lock_of(folder).exists()

    def test_the_copies_of_runs_of_long_ago_are_removed(self, repo, tmp_path, monkeypatch):
        import os
        import time

        repo.files = dict(self.FILES)
        root = tmp_path / "owner__repo"
        long_ago, at_work = root / "plugins.run.17-ba9876543210", root / "plugins.run.4242-0123456789ab"
        for folder in (long_ago, at_work):
            folder.mkdir(parents=True)
            (folder / "first.lyrics.py").write_bytes(b"a copy")
            rp._lock_of(folder).write_bytes(b"")  # (of a run that has ended: no run holds it)
        old = time.time() - repository.LEFTOVER_AGE_S - 60
        os.utime(long_ago, (old, old))
        rp.sync_plugins("owner/repo", cache=tmp_path)
        assert not long_ago.exists() and at_work.exists()

    def test_a_folder_without_its_list_of_files_is_not_the_cached_one(self, repo, tmp_path):
        # (the list names the cached folder: without it there is none, and what is there is removed)
        repo.files = dict(self.FILES)
        before = synced(tmp_path)
        (tmp_path / "owner__repo" / "plugins.json").unlink()
        repo.fail = urllib.error.URLError("no network")
        assert rp.sync_plugins("owner/repo", cache=tmp_path) is None
        repo.fail = None
        downloads = repo.downloads()
        folder = synced(tmp_path)
        assert folder != before and not before.exists()
        assert repo.downloads() == downloads + len(self.PLUGINS)
        self._whole(repo, tmp_path, folder)

    def test_a_lock_file_left_by_a_run_that_was_ended_costs_no_waiting(self, repo, tmp_path, monkeypatch):
        slept = []
        monkeypatch.setattr(repository.time, "sleep", slept.append)
        repo.files = dict(self.FILES)
        root = tmp_path / "owner__repo"
        root.mkdir(parents=True)
        (root / "plugins.lock").write_text("left behind", encoding="utf-8")
        folder = synced(tmp_path)
        assert files_in(folder) == self.PLUGINS and slept == []
        assert not (root / "plugins.lock").exists()

    def test_the_lock_is_given_back_whatever_happens(self, repo, tmp_path):
        root = tmp_path / "owner__repo"
        repo.files = dict(self.FILES)
        rp.sync_plugins("owner/repo", cache=tmp_path)
        repo.fail = urllib.error.URLError("no network")
        rp.sync_plugins("owner/repo", cache=tmp_path)
        repo.fail = None
        repo.files = {"segmentation.pt": b"SEG"}
        rp.sync_plugins("owner/repo", cache=tmp_path)  # no plugins folder any more
        assert not (root / "plugins.lock").exists()
        held = repository._acquire_lock(root / "plugins.lock")
        assert held is not None
        repository._release_lock(root / "plugins.lock", held)
        assert rp.plugins_cache_dir().parent == repository.cache_root()


def _names(sources):
    return [s.name for s in sources]


def _texts(sources):
    return {s.name: s.find("Artist", "Song", None) for s in sources}


class TestLyricsSourcesOfTheRepository:
    @staticmethod
    def _folders(tmp_path, local: dict, plugins: dict):
        local_dir, plugins_dir = tmp_path / "lyrics_sources", tmp_path / "plugins"
        for folder, files in ((local_dir, local), (plugins_dir, plugins)):
            for name, content in files.items():
                (folder / name).parent.mkdir(parents=True, exist_ok=True)
                (folder / name).write_bytes(content)
        return local_dir, plugins_dir

    def test_several_plugins_side_by_side_with_the_local_ones(self, tmp_path):
        local, plugins = self._folders(
            tmp_path, {"mine.py": source("local")},
            {"zebra.lyrics.py": source("zebra"), "alpha.lyrics.py": source("alpha")})
        sources = lyrics_sources.load_lyrics_sources(local, plugins)
        assert _texts(sources) == {"alpha": "alpha", "mine": "local", "zebra": "zebra"}
        assert _names(sources) == ["alpha", "mine", "zebra"]  # in the order of their names

    def test_only_the_lyrics_plugins_directly_in_the_folder(self, tmp_path):
        local, plugins = self._folders(tmp_path, {}, {
            "a.lyrics.py": source("a"), "plain.py": source("plain"), "b.words.json": b"{}",
            "README.md": b"about", "a/helper.lyrics.py": source("helper")})
        assert _names(lyrics_sources.load_lyrics_sources(local, plugins)) == ["a"]

    def test_a_local_file_of_the_same_name_wins(self, tmp_path, capsys):
        local, plugins = self._folders(
            tmp_path, {"both.py": source("local"), "also.lyrics.py": source("local too")},
            {"both.lyrics.py": source("repository"), "also.lyrics.py": source("repository"),
             "other.lyrics.py": source("other")})
        sources = lyrics_sources.load_lyrics_sources(local, plugins)
        assert _texts(sources) == {"also": "local too", "both": "local", "other": "other"}
        assert all(Path(s.path).parent == local for s in sources if s.name != "other")
        assert "of the repository is not used: your local file of that name is" in capsys.readouterr().out

    def test_the_prefix_switches_off_in_either_place(self, tmp_path):
        local, plugins = self._folders(
            tmp_path, {"_mine.py": source("local, off"), "_shared.py": source("local, off")},
            {"_off.lyrics.py": source("repository, off"), "shared.lyrics.py": source("repository"),
             "on.lyrics.py": source("on")})
        sources = lyrics_sources.load_lyrics_sources(local, plugins)
        # (a local file that is switched off switches the one of the repository off with it)
        assert _texts(sources) == {"on": "on"}

    def test_the_prefix_switches_a_local_file_of_the_same_name_off(self, tmp_path):
        # (the same source under two file names in the local folder: the one with _ decides)
        local, plugins = self._folders(
            tmp_path, {"name.py": source("local"), "_name.lyrics.py": source("local, off"),
                       "_other.py": source("local, off"), "other.lyrics.py": source("local"),
                       "kept.py": source("kept")},
            {"name.lyrics.py": source("repository"), "other.lyrics.py": source("repository")})
        assert _texts(lyrics_sources.load_lyrics_sources(local, plugins)) == {"kept": "kept"}
        assert _texts(lyrics_sources.load_lyrics_sources(local)) == {"kept": "kept"}
        assert [p.name for p in lyrics_sources.source_files(local, plugins)] == ["kept.py"]

    def test_the_local_folder_as_before(self, tmp_path):
        local, _ = self._folders(tmp_path, {"plain.py": source("plain"), "named.lyrics.py": source("named"),
                                            "_off.py": source("off"), "notes.txt": b"no source"}, {})
        assert _texts(lyrics_sources.load_lyrics_sources(local)) == {"named": "named", "plain": "plain"}
        assert _texts(lyrics_sources.load_lyrics_sources(local, None)) == {"named": "named", "plain": "plain"}

    def test_a_plugin_reads_its_own_files_and_names_itself(self, tmp_path):
        body = (b"from pathlib import Path\nNAME = 'My collection'\nBEFORE_DATABASES = True\n"
                b"def find_lyrics(artist, title, duration):\n"
                b"    return (Path(__file__).parent / 'mine' / 'words.txt').read_text(encoding='utf-8')\n")
        local, plugins = self._folders(tmp_path, {}, {"mine.lyrics.py": body, "mine/words.txt": b"from the file"})
        loaded, = lyrics_sources.load_lyrics_sources(local, plugins)
        assert (loaded.name, loaded.before_databases) == ("My collection", True)
        assert loaded.find("Artist", "Song", None) == "from the file"

    def test_a_dataclass_in_a_plugin(self, tmp_path):
        # (dataclasses look their module up by its name: the dotted file name must not break that)
        body = (b"from __future__ import annotations\nfrom dataclasses import dataclass\n"
                b"@dataclass\nclass Found:\n    text: str\n"
                b"def find_lyrics(artist, title, duration):\n    return Found('found').text\n")
        local, plugins = self._folders(tmp_path, {}, {"with.dots.lyrics.py": body})
        loaded, = lyrics_sources.load_lyrics_sources(local, plugins)
        assert loaded.name == "with.dots" and loaded.find("Artist", "Song", None) == "found"

    def test_a_broken_plugin_is_left_out(self, tmp_path, capsys):
        local, plugins = self._folders(tmp_path, {}, {"broken.lyrics.py": b"raise RuntimeError('broken')\n",
                                                      "nothing.lyrics.py": b"X = 1\n",
                                                      "good.lyrics.py": source("good")})
        assert _names(lyrics_sources.load_lyrics_sources(local, plugins)) == ["good"]
        out = capsys.readouterr().out
        assert "broken.lyrics.py" in out and "has no find_lyrics function" in out

    def test_loaded_once_for_the_two_folders(self, tmp_path):
        local, plugins = self._folders(tmp_path, {"mine.py": source("local")}, {"a.lyrics.py": source("a")})
        first = lyrics_sources.lyrics_sources(local, plugins)
        assert lyrics_sources.lyrics_sources(local, plugins) is first
        assert _names(first) == ["a", "mine"]
        assert _names(lyrics_sources.lyrics_sources(local)) == ["mine"]

    def test_the_lookup_asks_the_plugins_of_the_repository(self, repo, tmp_path, monkeypatch):
        repo.files = {"plugins/found.lyrics.py": source("la la la\nfrom the repository")}
        plugins = rp.sync_plugins("owner/repo", cache=tmp_path / "cache")
        monkeypatch.setattr(lyrics_sources.lrclib_client, "search_lyrics", lambda *a, **k: None)
        monkeypatch.setattr(lyrics_sources.lrclib_client, "report_found_lyrics", lambda *a, **k: None)
        found = lyrics_sources.find_song_lyrics("Artist", "Song", 200.0, sources_dir=tmp_path / "none",
                                                repository_plugins_dir=plugins)
        assert (found.plain_lyrics, found.source) == ("la la la\nfrom the repository", "found")
