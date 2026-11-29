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
import shutil
import time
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

# The folder a run downloads into before the cached folder is changed: each run has one
# of its own name (plugins.staging.<run>), so two runs at once do not empty each other's
_STAGING = "plugins.staging"
# The folder of a run: its own copy of the plugins, which no other run changes
# (plugins.run.<run>). It is removed when the run ends. While the run lives, it holds a lock
# of the operating system on a file next to the folder (plugins.run.<run>.lock): a later run
# tells by it that the copy is still in use, however long the conversion takes
_OWN_COPY = "plugins.run"
_own_copies: list[tuple[Path, int | None]] = []


def _lock_of(folder: Path) -> Path:
    """The lock file of a folder of a run (its own copy, its downloads in the making)."""
    return folder.with_name(folder.name + ".lock")


def _remove_own_copies(copies: list[tuple[Path, int | None]] | None = None) -> None:
    """Remove the copies of the plugins this run made for itself (at its
    end; one that is ended at once leaves them to a later run, see
    ``_remove_abandoned``). ``copies``: these, not the ones of the run."""
    copies = _own_copies if copies is None else copies
    while copies:
        folder, held = copies.pop()
        shutil.rmtree(folder, ignore_errors=True)
        repository.drop_lock(_lock_of(folder), held)
        repository.remove_empty_folder(folder.parent)


def _remove_abandoned(root: Path, prefix: str) -> None:
    """Remove the folders ``<prefix>.<run>`` of runs that were ended at once
    (their own copies of the plugins, their downloads in the making): those
    older than ``modules.repository.LEFTOVER_AGE_S`` whose lock
    (``<prefix>.<run>.lock``) no run holds any more.

    The age alone does not say that a run was ended (a conversion can take
    longer). So a folder is only removed when its lock could be taken: not
    one whose lock is held, and not one of which that cannot be told (it has
    no lock file, or files cannot be locked here). Where files cannot be
    locked, such folders stay until a run that can lock removes them. (A
    young one may be in the making, before its lock is taken.)"""
    try:
        found = list(root.glob(prefix + ".*"))
    except OSError:
        return
    for path in found:
        is_lock = path.name.endswith(".lock")
        lock = path if is_lock else _lock_of(path)
        try:
            if is_lock and path.with_name(path.name[:-len(".lock")]).exists():
                continue  # (it goes with its folder)
            if time.time() - path.stat().st_mtime <= repository.LEFTOVER_AGE_S:
                continue
            if repository.lock_state(lock) is not False:
                continue
            if not is_lock:
                shutil.rmtree(path, ignore_errors=True)
            lock.unlink(missing_ok=True)
        except OSError:
            pass


atexit.register(_remove_own_copies)
# The folder Python writes next to the modules it loaded
_PYTHON_CACHE = "__pycache__"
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


def _staying_folders(paths: set[str]) -> set[str]:
    """The folders that stay with the files ``paths``: the one of the plugins
    ("") and those of its files."""
    staying = {""}
    for path in paths:
        parts = path.split("/")
        staying.update("/".join(parts[:depth]) for depth in range(1, len(parts)))
    return staying


def _remove_others(folder: Path, paths: set[str]) -> None:
    """Remove what lies in the folder and is not one of the files ``paths``.
    What Python wrote next to a plugin it loaded (``__pycache__``) stays in
    the folder and in the subfolders that stay; in a subfolder that goes
    (also one a file takes the place of), it goes with it."""
    if not folder.is_dir():
        return
    staying = _staying_folders(paths)
    for found in sorted(folder.rglob("*"), reverse=True):
        relative = found.relative_to(folder)
        if _PYTHON_CACHE in relative.parts:
            holder = "/".join(relative.parts[:relative.parts.index(_PYTHON_CACHE)])
            if holder in staying:
                continue
            if found.is_dir() and not found.is_symlink():
                found.rmdir()  # (emptied before: what lies in it comes first)
            else:
                found.unlink()
            continue
        if found.is_dir() and not found.is_symlink():
            if not any(found.iterdir()):
                found.rmdir()
        elif relative.as_posix() not in paths:
            found.unlink()


def _remove_leftovers(root: Path) -> None:
    """Remove what runs that were ended at once left: their downloads in the
    making and their own copies (see ``_remove_abandoned``)."""
    _remove_abandoned(root, _STAGING)
    _remove_abandoned(root, _OWN_COPY)


def _remove_cache(root: Path) -> None:
    shutil.rmtree(root / PLUGINS_FOLDER, ignore_errors=True)
    (root / "plugins.json").unlink(missing_ok=True)
    _remove_leftovers(root)


def _noted_files(root: Path) -> dict[str, str] | None:
    """The files of the cached plugins folder and their SHAs, as the list
    that was written after the last download notes them. None when there is
    none that can be read."""
    try:
        files = json.loads((root / "plugins.json").read_text(encoding="utf-8"))["files"]
    except (OSError, ValueError, KeyError, TypeError):
        return None
    if not isinstance(files, dict) or not all(isinstance(path, str) and isinstance(sha, str)
                                               for path, sha in files.items()):
        return None
    return files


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
    """Whether a file lies in the folder that ``_remove_others`` would remove
    (one that is not of the list of its files)."""
    staying = _staying_folders(paths)
    try:
        for found in folder.rglob("*"):
            relative = found.relative_to(folder)
            if found.is_dir() and not found.is_symlink():
                continue
            if _PYTHON_CACHE in relative.parts:
                if "/".join(relative.parts[:relative.parts.index(_PYTHON_CACHE)]) not in staying:
                    return True
            elif relative.as_posix() not in paths:
                return True
    except OSError:
        return True
    return False


def _is_up_to_date(root: Path, files: dict[str, str], noted: bool) -> bool:
    """Whether the cached plugins folder is whole and holds exactly
    ``files``: nothing is to be changed."""
    folder = root / PLUGINS_FOLDER
    return (_noted_files(root) == files and folder.is_dir() and _holds(folder, files, noted)
            and not _has_others(folder, set(files)))


def _tell_unclaimed(files: list[RemoteFile]) -> None:
    for file in files:
        if "/" not in file.path and kind_of(file.path) is None and not _is_silent(file.path):
            print(f"{ULTRASINGER_HEAD} {gold_highlighted('Note:')} {PLUGINS_FOLDER}/{file.path} is no plugin "
                  f"of a kind this version knows ({', '.join('*' + extension for extension in PLUGIN_KINDS)}): "
                  f"not used")


def _mirror(owner: str, repo: str, token: str | None, root: Path, files: list[RemoteFile]) -> Path:
    """Make the cached plugins folder hold exactly ``files``. Nothing of it is
    changed before all files that are new or changed are downloaded, into a
    folder that only this run uses. (One run at a time does this, see
    ``sync_plugins``; a run that went on without the lock still has its
    downloads to itself.)"""
    folder, manifest = root / PLUGINS_FOLDER, root / "plugins.json"
    staging = root / f"{_STAGING}.{repository.run_id()}"
    _remove_leftovers(root)
    budget = MAX_PLUGIN_BYTES
    staged = []
    # (held for the whole update: the folder is told to be in use, however long it takes)
    held = repository.hold_lock(_lock_of(staging))
    try:
        for file in files:
            target = _inside(folder, file.path)
            if _is_cached_file(folder, file.path) and repository.matches_sha(target, file.sha):
                budget -= target.stat().st_size
                continue
            part = _inside(staging, file.path)
            repository.download(repository.blob_url(owner, repo, file.sha), token, part, file.sha, file.size,
                                max_bytes=min(budget, file.size) if file.size is not None else budget)
            budget -= part.stat().st_size
            staged.append((part, target))
        if staged:
            print(f"{ULTRASINGER_HEAD} Downloaded {len(staged)} plugin file(s) from "
                  f"{blue_highlighted(f'{owner}/{repo}/{PLUGINS_FOLDER}')}")
        # From here to the new list of files the folder counts as not whole
        manifest.unlink(missing_ok=True)
        _remove_others(folder, {file.path for file in files})
        for part, target in staged:
            target.parent.mkdir(parents=True, exist_ok=True)
            if target.is_dir() and not target.is_symlink():
                shutil.rmtree(target)  # (a folder that was left where the file belongs)
            os.replace(part, target)
        root.mkdir(parents=True, exist_ok=True)
        folder.mkdir(exist_ok=True)
        # The list is only written for a folder that holds its files (a run that went on
        # without the lock may have changed them beside this one)
        if not _holds(folder, {file.path: file.sha for file in files}, noted=False):
            raise ValueError("the cached plugins were changed by another run meanwhile")
        tmp = manifest.with_name(f"{manifest.name}.{repository.run_id()}.part")
        tmp.write_text(json.dumps({"files": {file.path: file.sha for file in files}}), encoding="utf-8")
        os.replace(tmp, manifest)
    finally:
        shutil.rmtree(staging, ignore_errors=True)
        repository.drop_lock(_lock_of(staging), held)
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
    copy all the same, each file compared with the list it goes by; while
    another run holds the lock, it does not change the cached folder
    itself."""
    token = token or os.environ.get(repository.TOKEN_ENV) or None
    name = repository.repository_of(spec)
    if name is None:
        print(f"{ULTRASINGER_HEAD} {gold_highlighted('Warning:')} not a repository reference: {spec!r} "
              f"- no plugins are downloaded")
        return None
    owner, repo = name.split("/")
    root = (cache or plugins_cache_dir()) / f"{owner}__{repo}"
    with repository.cache_lock(root / "plugins.lock", "plugins") as locked:
        # Without the lock: the cached folder is still brought up to date where files cannot be
        # locked at all (there is no run that holds a lock to disturb, and no cache otherwise)
        return _sync(owner, repo, token, root, cached=bool(locked) or not locked.busy)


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
    and size). Each file is copied from the cached folder and the copy
    compared with its SHA; a file that is not cached with this content is
    downloaded (``download``). So the folder holds the files of one list,
    whatever happens to the cached folder meanwhile, and no other run
    changes it. It is removed when the run ends (see
    ``_remove_own_copies``), or by a later run when its run was ended at
    once (see ``_remove_abandoned``).

    ``noted``: the SHAs are those of the list on this computer; one that
    cannot be checked notes nothing.

    Raises:
        OSError, ValueError: A file is neither cached with its content nor
            could it be downloaded.
    """
    cached, folder = root / PLUGINS_FOLDER, root / f"{_OWN_COPY}.{repository.run_id()}"
    _remove_abandoned(root, _OWN_COPY)
    budget = MAX_PLUGIN_BYTES
    # (the lock first: from the moment the folder is there, it is told to be in use)
    held = repository.hold_lock(_lock_of(folder))
    try:
        folder.mkdir(parents=True)
        for path, (sha, size) in files.items():
            target = _inside(folder, _checked_path(path))
            target.parent.mkdir(parents=True, exist_ok=True)
            copied = False
            limit = min(budget, size) if size is not None else budget
            if (not noted or repository.is_sha(sha)) and _is_cached_file(cached, path):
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
                if not download:
                    raise ValueError(f"{path} is not cached with the content that was downloaded")
                repository.download(repository.blob_url(owner, repo, sha), token, target, sha, size,
                                    max_bytes=limit)
            budget -= target.stat().st_size
            if budget < 0:
                raise ValueError(f"the plugin files have more than {MAX_PLUGIN_BYTES} bytes together")
    except BaseException:
        shutil.rmtree(folder, ignore_errors=True)
        repository.drop_lock(_lock_of(folder), held)
        raise
    _own_copies.append((folder, held))
    return folder


def _sync(owner: str, repo: str, token: str | None, root: Path, cached: bool = True) -> Path | None:
    """``sync_plugins`` for the cache folder ``root`` of a repository.

    ``cached``: the cached folder is brought up to date (under the lock, or
    where there is none to be had). The run is given a copy of its own in
    either case (see ``_own_copy``).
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
        if cached and not _is_up_to_date(root, {file.path: file.sha for file in files}, noted=False):
            _mirror(owner, repo, token, root, files)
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
    files = _noted_files(root)
    if files is None:
        return None
    try:
        return _own_copy(owner, repo, None, root, {path: (sha, None) for path, sha in files.items()},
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
