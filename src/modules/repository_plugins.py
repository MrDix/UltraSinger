"""Plugins from the folder ``plugins`` of a repository (see ``modules.repository``).

The folder holds the plugins of all kinds side by side. The kind of a plugin
is the ending of its file name::

    plugins/my_source.lyrics.py      a lyrics source (see modules.lyrics_sources)
    plugins/my_source/words.json     a file a plugin ships for itself

``PLUGIN_KINDS`` lists the kinds. A new kind is an entry there and a loader
that takes its files (``plugin_files``) from the downloaded folder. Only the
files directly in ``plugins`` are plugins; the subfolders are downloaded with
them, so a plugin finds its own files next to itself. A file there whose
ending no kind claims is told and not used.

The folder is mirrored as a whole into the cache: a file is only downloaded
when its content (git blob SHA) is not the cached one, and a file that is
gone from the repository goes from the cache. Without network access the
cached copy is used, when its files still have the content that was
downloaded.

The cached folder is never changed in its place. An update writes all files
into a new folder (a generation, see ``_publish``) and names it as the
cached one in one step, with the list of its files, once it is whole: an
update that fails or is broken off leaves the cached folder and its list as
they were.

A run does not load the plugins from the cached folder, which another run
may change beside it, but from a copy of its own (see ``_own_copy``): the
files of one list, each compared with its SHA. The copy is removed when the
run ends.

Plugins are programs that run with the user's rights. They are only
downloaded when the user asked for it (``--repository_plugins``), from the
repository the user named.
"""

from __future__ import annotations

import atexit
import json
import os
import re
import shutil
from dataclasses import dataclass
from pathlib import Path

from modules import repository
from modules.console_colors import ULTRASINGER_HEAD, blue_highlighted, gold_highlighted
from modules.repository import RemoteFile, UnusableFolder

PLUGINS_FOLDER = "plugins"
# More than a folder of plugins ever needs; a repository with more is not taken
MAX_PLUGIN_FILES = 200
MAX_PLUGIN_BYTES = 20 * 1024 * 1024  # of all files together


@dataclass(frozen=True)
class PluginKind:
    """A kind of plugin: the ending of its file names, what it is called and
    where its files are loaded."""
    extension: str
    name: str
    loaded_by: str


LYRICS_SOURCE_EXTENSION = ".lyrics.py"

# The one list of plugin kinds, by the ending of their file names
PLUGIN_KINDS: dict[str, PluginKind] = {
    kind.extension: kind for kind in (
        PluginKind(LYRICS_SOURCE_EXTENSION, "lyrics source", "modules.lyrics_sources.load_lyrics_sources"),
    )
}

# The cached folder of the plugins is a generation: plugins.gen.<run of the update that wrote
# it>. The list of its files (plugins.json) names the generation that is the cached one
_GENERATION = "plugins.gen"
_MANIFEST = "plugins.json"
# The folder of a run: its own copy of the plugins, which no other run changes
# (plugins.run.<run>). It is removed when the run ends. While the run lives, it holds a lock
# of the operating system on a file next to the folder (plugins.run.<run>.lock): a later run
# tells by it that the copy is still in use, however long the conversion takes
_OWN_COPY = "plugins.run"
_own_copies: list[tuple[Path, int | None]] = []


_lock_of = repository.lock_of


def _remove_own_copies(copies: list[tuple[Path, int | None]] | None = None) -> None:
    """Remove the copies of the plugins this run made for itself (at its
    end; one that is ended at once leaves them to a later run, see
    ``modules.repository.remove_abandoned``). ``copies``: these, not the
    ones of the run."""
    copies = _own_copies if copies is None else copies
    while copies:
        folder, held = copies.pop()
        repository.remove_own_folder(folder, held)
        repository.remove_empty_folder(folder.parent)


atexit.register(_remove_own_copies)
# Files in the plugins folder that are no plugins and need no telling
_SILENT_NAMES = ("readme", "license", "licence", "changelog", "notice")


def kind_of(file_name: str) -> PluginKind | None:
    """The kind of the plugin with this file name, None when no kind claims it."""
    for extension, kind in PLUGIN_KINDS.items():
        if file_name.endswith(extension) and len(file_name) > len(extension):
            return kind
    return None


def plugin_name(file_name: str) -> str:
    """The name of a plugin: its file name without the ending of its kind
    (without ``.py`` for a file of no kind)."""
    kind = kind_of(file_name)
    if kind is not None:
        return file_name[:-len(kind.extension)]
    return file_name[:-3] if file_name.endswith(".py") else file_name


def plugin_files(folder: str | os.PathLike | None, extension: str) -> list[Path]:
    """The plugins of a kind in a folder of plugins, by name: the files
    directly in it with the ending of the kind (also those switched off with
    ``_``: the loader of the kind leaves them out)."""
    if not folder or not os.path.isdir(folder):
        return []
    return sorted(path for path in Path(folder).iterdir()
                  if path.is_file() and kind_of(path.name) is PLUGIN_KINDS.get(extension))


def _is_silent(name: str) -> bool:
    return name.startswith(".") or name.lower().split(".")[0] in _SILENT_NAMES


def _checked_path(path: str) -> str:
    """The path of a file below the plugins folder, when it stays inside it."""
    parts = path.split("/")
    if (not path or "\\" in path or ":" in path or "\0" in path or path.startswith("/")
            or any(part in ("", ".", "..") or part != part.strip() or part.endswith(".") for part in parts)):
        raise UnusableFolder(f"it holds a file with a path that is not taken ({path!r})")
    return path


def _checked_files(files: list[RemoteFile]) -> list[RemoteFile]:
    """The files of the plugins folder that are downloaded.

    Raises:
        UnusableFolder: A path leaves the folder, two paths are the same file
            or lie in the same subfolder on a disk that ignores case, or there
            are too many or too large files.
    """
    kept, spelled = [], {}  # each file and subfolder as it is spelled, by its name in lower case
    listed = set()
    for file in files:
        _checked_path(file.path)
        if file.link:
            print(f"{ULTRASINGER_HEAD} {gold_highlighted('Note:')} {PLUGINS_FOLDER}/{file.path} is a link "
                  f"and not downloaded")
            continue
        parts = file.path.split("/")
        for depth in range(1, len(parts) + 1):
            name = "/".join(parts[:depth])
            # (the whole path twice is the same file twice, also in the same case)
            if spelled.setdefault(name.lower(), name) != name or depth == len(parts) and file.path in listed:
                raise UnusableFolder(f"it holds {name!r} twice, in other upper and lower case")
        listed.add(file.path)
        kept.append(file)
    if len(kept) > MAX_PLUGIN_FILES:
        raise UnusableFolder(f"it holds {len(kept)} files, more than {MAX_PLUGIN_FILES}")
    total = sum(file.size or 0 for file in kept)
    if total > MAX_PLUGIN_BYTES:
        raise UnusableFolder(f"its files have {total} bytes together, more than {MAX_PLUGIN_BYTES}")
    return kept


def _inside(folder: Path, path: str) -> Path:
    target = folder.joinpath(*path.split("/"))
    if not target.resolve().is_relative_to(folder.resolve()):
        raise UnusableFolder(f"it holds a file with a path that is not taken ({path!r})")
    return target


def _is_cached_file(folder: Path, path: str) -> bool:
    """Whether the folder holds the file ``path`` under exactly this name. On
    a disk that ignores case a file is also found under a name in other upper
    and lower case: that is another file of the repository (one that was
    renamed there), not this one."""
    current = folder
    for part in path.split("/"):
        try:
            if part not in os.listdir(current):
                return False
        except OSError:
            return False
        current = current / part
    return current.is_file() and not current.is_symlink()


def _generations(root: Path) -> list[Path]:
    try:
        return [path for path in root.glob(_GENERATION + ".*") if path.is_dir()]
    except OSError:
        return []


def _remove_leftovers(root: Path) -> None:
    """Remove what earlier runs left, for the run that holds the lock of the
    cache: the generations that are not the cached one (those of updates
    that failed or were broken off, and those a later update took the place
    of: under the lock no other run has one in the making), the lists of
    files that were not put in place, and the own copies of runs that were
    ended at once (see ``modules.repository.remove_abandoned``)."""
    current = _current(root)
    for generation in _generations(root):
        if current is None or generation != current[0]:
            shutil.rmtree(generation, ignore_errors=True)
    try:
        parts = list(root.glob(_MANIFEST + ".*.part"))
    except OSError:
        parts = []
    for part in parts:
        part.unlink(missing_ok=True)
    repository.remove_abandoned(root, _OWN_COPY)


def _remove_cache(root: Path) -> None:
    """Remove the cached plugins of a repository that has none any more: the
    list first (from then on there is no cached folder), its generation after."""
    (root / _MANIFEST).unlink(missing_ok=True)
    _remove_leftovers(root)


def _current(root: Path) -> tuple[Path, dict[str, str]] | None:
    """The cached plugins folder (a generation) and its files with their
    SHAs, as the list that was put in place with it notes them. None when
    there is none that can be read."""
    try:
        noted = json.loads((root / _MANIFEST).read_text(encoding="utf-8"))
        generation, files = noted["generation"], noted["files"]
    except (OSError, ValueError, KeyError, TypeError):
        return None
    if (not isinstance(generation, str) or not re.fullmatch(re.escape(_GENERATION) + r"\.[0-9a-f-]+", generation)
            or not isinstance(files, dict)
            or not all(isinstance(path, str) and isinstance(sha, str) for path, sha in files.items())):
        return None
    return root / generation, files


def _holds(folder: Path, files: dict[str, str], noted: bool) -> bool:
    """Whether the folder holds the files ``files`` (path: SHA) with this
    content. ``noted``: the SHAs are those of the list on this computer; one
    that cannot be checked (cut short) notes nothing."""
    try:
        for path, sha in files.items():
            target = _inside(folder, _checked_path(path))
            if (not _is_cached_file(folder, path) or (noted and not repository.is_sha(sha))
                    or not repository.matches_sha(target, sha)):
                return False
    except (OSError, ValueError):
        return False
    return True


def _has_others(folder: Path, paths: set[str]) -> bool:
    """Whether a file lies in the folder that is not one of the files ``paths``."""
    try:
        for found in folder.rglob("*"):
            if found.is_dir() and not found.is_symlink():
                continue
            if found.relative_to(folder).as_posix() not in paths:
                return True
    except OSError:
        return True
    return False


def _is_up_to_date(root: Path, files: dict[str, str], noted: bool) -> bool:
    """Whether the cached plugins folder is whole and holds exactly
    ``files``: nothing is to be changed."""
    current = _current(root)
    return (current is not None and current[1] == files and current[0].is_dir()
            and _holds(current[0], files, noted) and not _has_others(current[0], set(files)))


def _tell_unclaimed(files: list[RemoteFile]) -> None:
    for file in files:
        if "/" not in file.path and kind_of(file.path) is None and not _is_silent(file.path):
            print(f"{ULTRASINGER_HEAD} {gold_highlighted('Note:')} {PLUGINS_FOLDER}/{file.path} is no plugin "
                  f"of a kind this version knows ({', '.join('*' + extension for extension in PLUGIN_KINDS)}): "
                  f"not used")


def _fill(folder: Path, files: dict[str, tuple[str, int | None]], cached: Path | None,
          source: tuple[str, str, str | None] | None, noted: bool) -> int:
    """Put the plugin files ``files`` (path: SHA and size) into ``folder``.
    Each file is copied from the cached folder ``cached`` and the copy
    compared with its SHA; a file that is not cached with this content is
    downloaded from ``source`` (owner, repository, token). So the folder
    gets the files of one list, whatever happens to the cached folder
    meanwhile. Returns the number of files that were downloaded.

    ``noted``: the SHAs are those of the list on this computer; one that
    cannot be checked notes nothing.

    Raises:
        OSError, ValueError: A file is neither cached with its content nor
            could it be downloaded, or the files are too large together.
    """
    budget = MAX_PLUGIN_BYTES
    downloaded = 0
    for path, (sha, size) in files.items():
        target = _inside(folder, _checked_path(path))
        target.parent.mkdir(parents=True, exist_ok=True)
        copied = False
        limit = min(budget, size) if size is not None else budget
        if cached is not None and (not noted or repository.is_sha(sha)) and _is_cached_file(cached, path):
            # (the cached file may be another one by now, of any size: no more of it is
            # copied than the file of the list may have)
            try:
                copied = (_copy_capped(_inside(cached, path), target, limit)
                          and repository.matches_sha(target, sha))
            except OSError:
                copied = False
            if not copied:
                target.unlink(missing_ok=True)
        if not copied:
            if source is None:
                raise ValueError(f"{path} is not cached with the content that was downloaded")
            owner, repo, token = source
            repository.download(repository.blob_url(owner, repo, sha), token, target, sha, size, max_bytes=limit)
            downloaded += 1
        budget -= target.stat().st_size
        if budget < 0:
            raise ValueError(f"the plugin files have more than {MAX_PLUGIN_BYTES} bytes together")
    return downloaded


def _publish(owner: str, repo: str, token: str | None, root: Path, files: list[RemoteFile]) -> Path:
    """Make the cached plugins folder hold exactly ``files``: write them
    into a new generation (the files the cached one has already are copied,
    the others downloaded), and name it as the cached folder in one step,
    with the list of its files, once it is whole and each file was compared
    with its SHA. Until then, and when the update fails, the cached folder
    and its list are as they were. The generation before is removed after.
    For the run that holds the lock of the cache (see ``sync_plugins``)."""
    listed = {file.path: file.sha for file in files}
    current = _current(root)
    folder = root / f"{_GENERATION}.{repository.run_id()}"
    manifest = root / _MANIFEST
    tmp = manifest.with_name(f"{manifest.name}.{repository.run_id()}.part")
    try:
        folder.mkdir(parents=True)
        downloaded = _fill(folder, {file.path: (file.sha, file.size) for file in files},
                           current[0] if current else None, (owner, repo, token), noted=False)
        if downloaded:
            print(f"{ULTRASINGER_HEAD} Downloaded {downloaded} plugin file(s) from "
                  f"{blue_highlighted(f'{owner}/{repo}/{PLUGINS_FOLDER}')}")
        if not _holds(folder, listed, noted=False):
            raise ValueError("a plugin file is not the one that was downloaded")
        tmp.write_text(json.dumps({"generation": folder.name, "files": listed}), encoding="utf-8")
    except BaseException:
        shutil.rmtree(folder, ignore_errors=True)
        tmp.unlink(missing_ok=True)
        raise
    # From here on this generation may be the cached folder: it is not removed by this update
    # any more, whatever happens (also when the step is broken off: it may be done all the
    # same). What is left of a step that failed is removed by a later run (see _remove_leftovers)
    os.replace(tmp, manifest)
    _remove_leftovers(root)
    return folder


def plugins_cache_dir() -> Path:
    """Per-user cache folder for downloaded plugins."""
    return repository.cache_root() / "plugins"


def sync_plugins(spec: str, token: str | None = None, cache: Path | None = None) -> Path | None:
    """The local copy of the plugins folder of the repository ``spec``
    (``owner/repo``; a path in it is ignored), brought up to date: a folder
    of this run's own with the files of the cached one (see below). None when
    the repository has none, or one that is not taken (see ``_checked_files``).
    On any network or access error the cached copy is used if there is a
    whole one.

    One run at a time does this (see ``modules.repository.cache_lock``):
    the list of the files in the repository, the comparison with the cached
    folder, the downloads and the changes are of one moment under the lock.
    A folder that is up to date is used as it is, so a run that waited for
    another downloads nothing.

    The run is given a copy of the plugins of its own (see ``_own_copy``),
    made under the lock, so that it never loads files of two states of the
    folder: the cached folder may be changed by another run while this one
    still reads its plugins. A run that could not take the lock makes its
    copy all the same, each file compared with the list it goes by, and
    changes nothing in the cache: only the run that holds the lock does. So
    where files cannot be locked at all, nothing is cached: the plugins are
    downloaded for each run."""
    token = token or os.environ.get(repository.TOKEN_ENV) or None
    name = repository.repository_of(spec)
    if name is None:
        print(f"{ULTRASINGER_HEAD} {gold_highlighted('Warning:')} not a repository reference: {spec!r} "
              f"- no plugins are downloaded")
        return None
    owner, repo = name.split("/")
    root = (cache or plugins_cache_dir()) / f"{owner}__{repo}"
    with repository.cache_lock(root / "plugins.lock", "plugins") as locked:
        return _sync(owner, repo, token, root, cached=locked)


def _copy_capped(source: Path, target: Path, limit: int) -> bool:
    """Copy a file, but no more than ``limit`` bytes of it. False when it has
    more: the part that was copied is removed."""
    copied = 0
    with open(source, "rb") as read, open(target, "wb") as write:
        while chunk := read.read(min(1 << 20, limit - copied + 1)):
            copied += len(chunk)
            if copied > limit:
                break
            write.write(chunk)
    if copied > limit:
        target.unlink(missing_ok=True)
        return False
    return True


def _own_copy(owner: str, repo: str, token: str | None, root: Path, files: dict[str, tuple[str, int | None]],
              download: bool, noted: bool) -> Path:
    """A folder of this run's own with the plugin files ``files`` (path: SHA
    and size; see ``_fill``: copied from the cached folder, or downloaded
    with ``download``). So the folder holds the files of one list,
    whatever happens to the cached folder meanwhile, and no other run
    changes it. It is removed when the run ends (see
    ``_remove_own_copies``), or by a later run when its run was ended at
    once (see ``_remove_leftovers``).

    ``noted``: the SHAs are those of the list on this computer; one that
    cannot be checked notes nothing.

    Raises:
        OSError, ValueError: A file is neither cached with its content nor
            could it be downloaded.
    """
    current = _current(root)
    folder = root / f"{_OWN_COPY}.{repository.run_id()}"
    # (the lock first: from the moment the folder is there, it is told to be in use)
    held = repository.hold_lock(_lock_of(folder))
    try:
        folder.mkdir(parents=True)
        _fill(folder, files, current[0] if current else None, (owner, repo, token) if download else None, noted)
    except BaseException:
        repository.remove_own_folder(folder, held)
        raise
    _own_copies.append((folder, held))
    return folder


def _sync(owner: str, repo: str, token: str | None, root: Path, cached: bool = True) -> Path | None:
    """``sync_plugins`` for the cache folder ``root`` of a repository.

    ``cached``: the run holds the lock, and the cached folder is brought up
    to date; what earlier runs left is removed. Without the lock nothing in
    the cache is changed. The run is given a copy of its own in either case
    (see ``_own_copy``).
    """
    name = f"{owner}/{repo}"
    try:
        try:
            files = repository.remote_folder(owner, repo, PLUGINS_FOLDER, token)
        except repository.MissingFolder as e:
            # Only the answer to the request for the folder itself says that the folder is gone,
            # and only of a repository that answers (one that may not be read answers 404 too).
            # The list of its files, or one of them, that is not found after says nothing of it.
            if repository.repository_reachable(owner, repo, token):
                print(f"{ULTRASINGER_HEAD} {gold_highlighted('Note:')} the repository {name} has no folder "
                      f"{PLUGINS_FOLDER}: no plugins from it")
                if cached:
                    _remove_cache(root)
                return None
            raise e.__cause__ or e
        files = _checked_files(files)
        _tell_unclaimed(files)
        if cached:
            _remove_leftovers(root)
            if not _is_up_to_date(root, {file.path: file.sha for file in files}, noted=False):
                _publish(owner, repo, token, root, files)
        return _own_copy(owner, repo, token, root, {file.path: (file.sha, file.size) for file in files},
                         download=True, noted=False)
    except UnusableFolder as e:
        print(f"{ULTRASINGER_HEAD} {gold_highlighted('Warning:')} the plugins folder of {name} is not used: {e}")
        return None
    except Exception as e:  # noqa: BLE001 - fall back to the cache, never abort the conversion
        folder = _cached_copy(owner, repo, root)
        if folder is not None:
            print(f"{ULTRASINGER_HEAD} {gold_highlighted('Warning:')} could not check {name} for newer plugins "
                  f"({repository.describe_error(e)}) - using the cached copy")
            return folder
        print(f"{ULTRASINGER_HEAD} {gold_highlighted('Warning:')} could not download the plugins from {name} "
              f"({repository.describe_error(e)})")
        return None


def _cached_copy(owner: str, repo: str, root: Path) -> Path | None:
    """A copy of this run's own of the cached plugins folder (see
    ``_own_copy``), when the cached folder is whole: all its files have the
    content that was downloaded. The cached folder is not changed (a file
    in it that was not downloaded is not copied)."""
    current = _current(root)
    if current is None:
        return None
    try:
        return _own_copy(owner, repo, None, root, {path: (sha, None) for path, sha in current[1].items()},
                         download=False, noted=True)
    except Exception:  # noqa: BLE001 - no copy that can be used
        return None


_synced: dict[str, Path | None] = {}


def repository_plugins_folder(spec: str | None, token: str | None = None) -> Path | None:
    """The plugins folder of a repository, brought up to date once in a run
    (see ``sync_plugins``). None without a repository, and when the folder
    could not be brought up to date (e.g. a cache folder that cannot be
    written): that is told, and not tried again in this run."""
    name = repository.repository_of(spec)
    if name is None:
        return None
    if name not in _synced:
        try:
            _synced[name] = sync_plugins(name, token)
        except Exception as e:  # noqa: BLE001 - plugins are an extra, never a reason to stop
            print(f"{ULTRASINGER_HEAD} {gold_highlighted('Warning:')} the plugins of {name} are not used "
                  f"({e!r})")
            _synced[name] = None
    return _synced[name]
