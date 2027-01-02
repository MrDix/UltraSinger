"""Files from a GitHub repository (public or private), cached locally.

A file is named as ``owner/repo`` or ``owner/repo/path/to/file`` (without a
path: a default file). It is downloaded through the GitHub REST API - with an
access token for private repositories - and cached locally; it is only
downloaded again when its content (git blob SHA) changed. A download is only
kept when its content matches that SHA and it passes the check of its kind
(a model has to load); a cached copy that no longer matches its SHA is
downloaded again. Without network access the cached copy is used.

The models (``modules.Segmentation.model_source``,
``modules.Pitcher.pitch_context_source``) and the plugins
(``modules.repository_plugins``) of a repository are fetched with this.
"""

from __future__ import annotations

import atexit
import errno
import glob
import hashlib
import json
import os
import re
import shutil
import sys
import tempfile
import time
import urllib.error
import urllib.parse
import urllib.request
import uuid
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import Callable

from modules.console_colors import ULTRASINGER_HEAD, blue_highlighted, gold_highlighted

API_ROOT = "https://api.github.com"
TIMEOUT_S = 60
TOKEN_ENV = "ULTRASINGER_MODEL_TOKEN"
OBJECT_MEDIA_TYPE = "application/vnd.github.object+json"
RAW_MEDIA_TYPE = "application/vnd.github.raw"
JSON_MEDIA_TYPE = "application/vnd.github+json"

# Two runs at once (two conversions of the GUI queue, a command line beside it) update the
# same cached files. One run at a time does: the others wait this long for it, then go on
# without the lock (as if they were alone; their files in the making have names of their own)
LOCK_WAIT_S = 120.0
LOCK_POLL_S = 0.25
_LOCK_RETRIES = 5  # times a lock file may be found replaced while it is taken
# The folder of a lock is removed when it is left empty, and made again by the next run. For
# a moment in between it can neither be made nor a file be made in it (on Windows a folder
# that is being removed is still there, but taken for none; the lock file likewise). That
# passes within this time; a folder that still cannot be written then is one that never can
_LOCK_FOLDER_WAIT_S = 2.0
_LOCK_FOLDER_POLL_S = 0.05
# What is a run's own (see lock_of) is only taken for left by a run that was ended when it
# is this old (and its lock is free)
LEFTOVER_AGE_S = 3600.0

_SPEC_RE = re.compile(r"^(?:https?://github\.com/)?([\w.-]+)/([\w.-]+?)(?:\.git)?(?:/(.+))?/?$")


def parse_repo_spec(spec: str, default_file: str) -> tuple[str, str, str]:
    """``owner/repo[/path]`` (or a github.com URL) -> ``(owner, repo, path)``;
    without a path, the path is ``default_file``.

    In a pasted browser URL the ``blob/<branch>/`` part (also ``tree``/``raw``)
    is dropped; the file is always taken from the default branch. Its path is
    written as the browser writes it (``my%20model.pt``) and is decoded; the
    path of a plain ``owner/repo/path`` is taken letter by letter.
    """
    spec = (spec or "").strip()
    m = _SPEC_RE.match(spec)
    if not m:
        raise ValueError(f"not a repository reference: {spec!r} (expected owner/repo[/path])")
    owner, repo, path = m.group(1), m.group(2), (m.group(3) or "").strip("/")
    if re.match(r"https?://", spec):
        path = urllib.parse.unquote(re.sub(r"^(?:blob|tree|raw)/[^/]+(?:/|$)", "", path)).strip("/")
    path = path or default_file
    if _names_a_local_path(path) or any(part in ("", ".", "..") for part in path.split("/")):
        raise ValueError(f"not a file path in the repository: {path!r}")
    return owner, repo, path


def _names_a_local_path(path: str) -> bool:
    """Whether a path of a repository has a sign that is a folder or a drive
    on Windows (a backslash, a colon): the cached copy, which keeps the name
    of the file, would lie outside the cache folder there. Such a path is
    taken on no system, so that a reference means the same everywhere."""
    return any(sign in path for sign in ("\0", "\\", ":"))


def repository_of(spec: str | None) -> str | None:
    """The ``owner/repo`` of a repository reference (see ``parse_repo_spec``),
    None when it is none."""
    try:
        owner, repo, _path = parse_repo_spec(spec or "", "file")
    except ValueError:
        return None
    return f"{owner}/{repo}"


def cache_root() -> Path:
    """Per-user cache folder of this program."""
    if sys.platform == "win32" and os.environ.get("LOCALAPPDATA"):
        return Path(os.environ["LOCALAPPDATA"]) / "UltraSinger"
    return Path(os.environ.get("XDG_CACHE_HOME") or Path.home() / ".cache") / "ultrasinger"


def cache_path(cache: Path, owner: str, repo: str, path: str, kind: str = "") -> Path:
    """Cache location of a repository file: a folder per repository path (named
    by a hash of it), so that distinct paths never share a cache entry. The
    file keeps its name. Files of another ``kind`` (see ``fetch_file``) have
    entries of their own: a file that was checked as one kind of file is not
    handed out as another.

    Raises:
        ValueError: The location would lie outside its folder of the cache
            (a name that is a path on this system).
    """
    key = hashlib.sha256(f"{kind}:{owner}/{repo}/{path}".encode("utf-8") if kind
                         else f"{owner}/{repo}/{path}".encode("utf-8")).hexdigest()[:16]
    folder = cache / f"{owner}__{repo}" / key
    name = PurePosixPath(path).name
    if name in ("", ".", "..") or _names_a_local_path(name):
        raise ValueError(f"not a file path in the repository: {path!r}")
    target = folder / name
    if target.resolve().parent != folder.resolve():
        raise ValueError(f"not a file path in the repository: {path!r}")
    return target


def request(url: str, token: str | None, accept: str) -> urllib.request.Request:
    headers = {"Accept": accept, "User-Agent": "UltraSinger", "X-GitHub-Api-Version": "2022-11-28"}
    if token:
        headers["Authorization"] = f"Bearer {token}"
    return urllib.request.Request(url, headers=headers)


def _json(url: str, token: str | None, accept: str):
    with urllib.request.urlopen(request(url, token, accept), timeout=TIMEOUT_S) as r:
        return json.loads(r.read().decode("utf-8"))


def contents_url(owner: str, repo: str, path: str) -> str:
    return f"{API_ROOT}/repos/{owner}/{repo}/contents/{urllib.parse.quote(path)}"


def blob_url(owner: str, repo: str, sha: str) -> str:
    return f"{API_ROOT}/repos/{owner}/{repo}/git/blobs/{urllib.parse.quote(sha, safe='')}"


def remote_file(owner: str, repo: str, path: str, token: str | None) -> tuple[str, int | None]:
    """SHA and size in bytes (None when not reported) of the file in the repository."""
    # The object media type is documented for files up to 100 MB (the default
    # one only up to 1 MB). Above 1 MB the content is left out, which is fine
    # as only the SHA and the size are needed here.
    meta = _json(contents_url(owner, repo, path), token, OBJECT_MEDIA_TYPE)
    if not isinstance(meta, dict) or meta.get("type") != "file":
        raise ValueError(f"{path} is not a file in {owner}/{repo}")
    size = meta.get("size")
    return str(meta["sha"]), size if isinstance(size, int) else None


class UnusableFolder(ValueError):
    """A folder of the repository that cannot be taken as it is (it is none,
    or holds something that is not taken); the network is not the reason."""


class MissingFolder(LookupError):
    """The repository answered that it has no such folder (HTTP 404 to the
    request for the folder itself; the answer is its cause). A repository
    that may not be read answers the same."""


@dataclass(frozen=True)
class RemoteFile:
    """A file below a folder of the repository: its path in the folder, the
    SHA of its content and its size in bytes (None when not reported).
    ``link`` is set for a symbolic link or a submodule (it has no content of
    its own)."""
    path: str
    sha: str
    size: int | None
    link: bool = False


def remote_folder(owner: str, repo: str, path: str, token: str | None) -> list[RemoteFile]:
    """The files in a folder of the repository and in its subfolders.

    Raises:
        UnusableFolder: ``path`` is no folder, or it has more files than the
            repository lists at once.
        MissingFolder: The repository has no ``path`` (or may not be read).
            Only for the request for the folder itself: when the list of
            its files is not found after, that is an error like any other.
    """
    try:
        meta = _json(contents_url(owner, repo, path), token, OBJECT_MEDIA_TYPE)
    except urllib.error.HTTPError as e:
        if e.code == 404:
            raise MissingFolder(f"{path} is not found in {owner}/{repo}") from e
        raise
    if not isinstance(meta, dict) or meta.get("type") != "dir" or not meta.get("sha"):
        raise UnusableFolder(f"{path} is not a folder in {owner}/{repo}")
    tree_url = (f"{API_ROOT}/repos/{owner}/{repo}/git/trees/"
                f"{urllib.parse.quote(str(meta['sha']), safe='')}?recursive=1")
    tree = _json(tree_url, token, JSON_MEDIA_TYPE)
    if not isinstance(tree, dict) or not isinstance(tree.get("tree"), list):
        raise ValueError(f"the repository did not list the files of {path}")
    if tree.get("truncated"):
        raise UnusableFolder(f"{path} has more files than the repository lists at once")
    files = []
    for entry in tree["tree"]:
        if not isinstance(entry, dict) or entry.get("type") == "tree":
            continue
        size = entry.get("size")
        files.append(RemoteFile(
            path=str(entry.get("path") or ""), sha=str(entry.get("sha") or ""),
            size=size if isinstance(size, int) else None,
            link=entry.get("type") != "blob" or str(entry.get("mode")) == "120000"))
    return files


def repository_reachable(owner: str, repo: str, token: str | None) -> bool:
    """Whether the repository answers (it is there, and the token may read it)."""
    try:
        return isinstance(_json(f"{API_ROOT}/repos/{owner}/{repo}", token, JSON_MEDIA_TYPE), dict)
    except Exception:  # noqa: BLE001 - any failure: it is not known to be there
        return False


def is_sha(sha: str) -> bool:
    """Whether a text is a SHA that can be checked: a SHA-1 or a SHA-256 in
    hexadecimal digits."""
    return len(sha) in (40, 64) and re.fullmatch(r"[0-9A-Fa-f]+", sha) is not None


def matches_sha(file: Path, sha: str, name: str | None = None) -> bool:
    """Whether the file's content has the git blob SHA ``sha`` (the SHA the
    repository reports for it). A SHA that is neither SHA-1 nor SHA-256 cannot
    be checked and counts as matching, with a warning that names the file
    ``name`` (default: the file's name). (A SHA that was noted on this
    computer is only taken when it can be checked, see ``is_sha``.)"""
    sha = sha.lower()
    hash_type = {40: hashlib.sha1, 64: hashlib.sha256}.get(len(sha))
    if hash_type is None or not is_sha(sha):
        print(f"{ULTRASINGER_HEAD} {gold_highlighted('Warning:')} the repository reports no SHA-1 or SHA-256 "
              f"for {name or file.name}, so its content is not checked")
        return True
    digest = hash_type(f"blob {file.stat().st_size}\0".encode("ascii"))
    with open(file, "rb") as f:
        while chunk := f.read(1 << 20):
            digest.update(chunk)
    return digest.hexdigest() == sha


def download(url: str, token: str | None, target: Path, sha: str, size: int | None,
             check: Callable[[Path], None] | None = None, max_bytes: int | None = None,
             part: Path | None = None) -> None:
    """Download the raw content at ``url`` to ``target``. Only a complete copy
    with the SHA ``sha`` that passes ``check`` (it raises ``ValueError`` for a
    file that is not what it should be) replaces it, in one step (see
    ``os.replace``): at ``target`` there is never a file in the making. A
    download of more than ``max_bytes`` is broken off.

    ``part``: the file the download is written to before (next to
    ``target``; by default one of a name of its own)."""
    target.parent.mkdir(parents=True, exist_ok=True)
    if part is None:
        fd, tmp = tempfile.mkstemp(dir=str(target.parent), suffix=".part")
    else:
        fd, tmp = os.open(part, os.O_WRONLY | os.O_CREAT | os.O_TRUNC | getattr(os, "O_BINARY", 0), 0o600), str(part)
    try:
        received = 0
        with os.fdopen(fd, "wb") as out, \
                urllib.request.urlopen(request(url, token, RAW_MEDIA_TYPE), timeout=TIMEOUT_S) as r:
            while chunk := r.read(1 << 20):
                received += len(chunk)
                if max_bytes is not None and received > max_bytes:
                    raise ValueError(f"the download is larger than {max_bytes} bytes")
                out.write(chunk)
        # read() also just ends when the connection breaks off: check what arrived
        received = os.path.getsize(tmp)
        if size is not None and received != size:
            raise ValueError(f"incomplete download ({received} of {size} bytes)")
        if not matches_sha(Path(tmp), sha, name=target.name):
            raise ValueError("the downloaded file does not match its SHA")
        if check is not None:
            check(Path(tmp))
        os.replace(tmp, target)  # atomic: never leave a half-written file behind
    finally:
        if os.path.exists(tmp):
            os.remove(tmp)


def describe_error(e: Exception) -> str:
    if isinstance(e, urllib.error.HTTPError):
        if e.code in (401, 403):
            return f"HTTP {e.code} - access denied (check the access token)"
        if e.code == 404:
            return "HTTP 404 - repository or file not found (private repositories need an access token)"
        return f"HTTP {e.code}"
    return str(e) or type(e).__name__


def _remove(file: Path) -> None:
    try:
        file.unlink(missing_ok=True)
    except OSError:
        pass


def run_id() -> str:
    """A name part for the files a run has in the making: no other run, of
    this or another process, has the same."""
    return f"{os.getpid()}-{uuid.uuid4().hex[:12]}"


def _os_lock(fd: int) -> bool:
    """Lock the open file ``fd`` for this run alone, without waiting: False
    when another holder has it (another process, or another open handle of
    this one). The system gives such a lock back by itself when the process
    that holds it ends, however it ends.

    Raises:
        OSError: The file cannot be locked here (no file locking on this
            system or this disk).
    """
    try:
        if os.name == "nt":
            import msvcrt

            os.lseek(fd, 0, os.SEEK_SET)
            msvcrt.locking(fd, msvcrt.LK_NBLCK, 1)
        else:
            import fcntl

            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except ImportError as e:
        raise OSError("no file locking on this system") from e
    except OSError as e:
        if isinstance(e, BlockingIOError) or e.errno in (errno.EACCES, errno.EAGAIN, errno.EDEADLK):
            return False
        raise
    return True


def _os_unlock(fd: int) -> None:
    try:
        if os.name == "nt":
            import msvcrt

            os.lseek(fd, 0, os.SEEK_SET)
            msvcrt.locking(fd, msvcrt.LK_UNLCK, 1)
        else:
            import fcntl

            fcntl.flock(fd, fcntl.LOCK_UN)
    except (ImportError, OSError):
        pass  # (closing the file gives the lock back as well)


def _is_file_at(fd: int, path: Path) -> bool:
    """Whether the open file ``fd`` is the one that lies at ``path`` now (the
    holder before may have removed the lock file, and another run made a new
    one: the lock on the old file locks nothing then)."""
    try:
        opened, there = os.fstat(fd), os.stat(path)
    except OSError:
        return False
    if not opened.st_ino or not there.st_ino:
        return True  # (a disk that does not tell files apart: taken at its word)
    return (opened.st_dev, opened.st_ino) == (there.st_dev, there.st_ino)


def _acquire_lock(lock_file: Path) -> int | None:
    """Take the lock ``lock_file``, waiting up to ``LOCK_WAIT_S`` for another
    run to give it back. Returns the open lock file, which holds the lock
    until ``_release_lock``; None when the lock could not be taken: another
    run still holds it, or the file cannot be opened or locked here (a
    folder that cannot be written is told from one that is just being
    removed by trying for ``_LOCK_FOLDER_WAIT_S``).

    The lock is one of the operating system on the open file (see
    ``_os_lock``): when the run that holds it is ended (the conversion is
    cancelled, the process killed), it is free at once, and the file that is
    left behind locks nothing."""
    deadline = time.monotonic() + LOCK_WAIT_S
    replaced = 0
    folder_deadline = None
    while True:
        try:
            lock_file.parent.mkdir(parents=True, exist_ok=True)
            fd = os.open(lock_file, os.O_RDWR | os.O_CREAT)
        except (FileNotFoundError, FileExistsError, PermissionError):
            # The folder, or the lock file in it, is being removed by a run that gave the lock
            # back just now: it is tried again in a moment, so that this run does not go on
            # without the lock beside the next holder (see _LOCK_FOLDER_WAIT_S)
            now = time.monotonic()
            if folder_deadline is None:
                folder_deadline = now + _LOCK_FOLDER_WAIT_S
            if now >= min(folder_deadline, deadline):
                return None
            time.sleep(_LOCK_FOLDER_POLL_S)
            continue
        except OSError:
            return None
        folder_deadline = None
        try:
            locked = _os_lock(fd)
        except OSError:
            _close(fd)
            return None
        if locked:
            if _is_file_at(fd, lock_file):
                return fd
            # The file was removed by the run that gave the lock back: the lock on it locks
            # nothing, and the file that is there now is tried. (Not without end: a lock that
            # cannot be told to be the one of the file is not taken for held.)
            _os_unlock(fd)
            _close(fd)
            replaced += 1
            if replaced > _LOCK_RETRIES:
                return None
            continue
        _close(fd)
        if time.monotonic() >= deadline:
            return None
        time.sleep(LOCK_POLL_S)


def _close(fd: int) -> None:
    try:
        os.close(fd)
    except OSError:
        pass


def _release_lock(lock_file: Path, fd: int) -> None:
    """Give the lock back and remove its file, where no other run can be
    misled by that: before the lock is given back where a file that is open
    can be removed (a run that waits for it sees that its file is gone, see
    ``_is_file_at``), after it on Windows (where a file another run has
    open, to lock it, is not removed)."""
    if os.name != "nt":
        _remove(lock_file)
    _os_unlock(fd)
    _close(fd)
    if os.name == "nt":
        _remove(lock_file)


def lock_state(lock_file: Path) -> bool | None:
    """Whether a holder has the lock ``lock_file`` right now: True, or False
    when it has none (the lock could be taken, and was given back). None
    when that cannot be told: there is no such file, it cannot be opened,
    or files cannot be locked here."""
    try:
        fd = os.open(lock_file, os.O_RDWR)
    except OSError:
        return None
    try:
        if _os_lock(fd):
            _os_unlock(fd)
            return False
        return True
    except OSError:
        return None
    finally:
        _close(fd)


def hold_lock(lock_file: Path) -> int | None:
    """Take the lock ``lock_file`` for as long as this run lives, without
    waiting. Returns the open lock file (see ``drop_lock``), None when it
    cannot be locked. The system gives the lock back when the run ends,
    however it ends (see ``_os_lock``).

    As for the lock of the cache (see ``_acquire_lock``), the lock only
    counts when the file that was locked is still the one at its path: a
    run that removes lock files that were left (see ``remove_abandoned``)
    may have removed it between the two steps. It is taken again then, so
    the caller makes what the lock guards only once its lock file is there
    and held."""
    for _ in range(_LOCK_RETRIES + 1):
        try:
            lock_file.parent.mkdir(parents=True, exist_ok=True)
            fd = os.open(lock_file, os.O_RDWR | os.O_CREAT)
        except OSError:
            return None
        try:
            locked = _os_lock(fd)
        except OSError:
            locked = False
        if not locked:
            _close(fd)
            return None
        if _is_file_at(fd, lock_file):
            return fd
        _os_unlock(fd)
        _close(fd)
    return None


def _take_left_lock(lock_file: Path) -> int | None:
    """Take a lock file that a run left, without waiting and without making
    one: the open lock file, None when there is none, a run holds it, or it
    cannot be told (files cannot be locked here). While it is held, no run
    takes this lock file for its own (see ``hold_lock``)."""
    try:
        fd = os.open(lock_file, os.O_RDWR)
    except OSError:
        return None
    try:
        if _os_lock(fd):
            if _is_file_at(fd, lock_file):
                return fd
            _os_unlock(fd)
    except OSError:
        pass
    _close(fd)
    return None


def drop_lock(lock_file: Path, fd: int | None) -> None:
    """Give a lock of ``hold_lock`` back and remove its file."""
    if fd is not None:
        _os_unlock(fd)
        _close(fd)
    _remove(lock_file)


def remove_own_folder(folder: Path, held: int | None) -> None:
    """Remove a folder that is a run's own and give its lock back (``held``,
    see ``hold_lock`` and ``lock_of``). The lock file is only removed with
    the folder: when the folder cannot be removed (a file in it is still
    open), the lock is given back and its file left, so that a later run
    that holds the lock of the cache can tell that the folder is no longer
    in use, and remove it (see ``remove_abandoned``)."""
    shutil.rmtree(folder, ignore_errors=True)
    if folder.exists():
        if held is not None:
            _os_unlock(held)
            _close(held)
        return
    drop_lock(lock_of(folder), held)


def lock_is_held(lock_file: Path) -> bool:
    """Whether a run holds the lock ``lock_file`` right now (this one, through
    another open file, or another one)."""
    return lock_state(lock_file) is True


@contextmanager
def cache_lock(lock_file: Path, what: str):
    """Hold the lock ``lock_file`` while cached files are changed, so that
    one run at a time changes them. Fails open: when the lock cannot be
    taken (see ``_acquire_lock``), that is told and the run goes on without
    it, and without changing anything in the cache. Yields whether the lock
    is held."""
    fd = _acquire_lock(lock_file)
    if fd is None:
        print(f"{ULTRASINGER_HEAD} {gold_highlighted('Note:')} the cached {what} could not be locked for the "
              f"update (another run may be updating it) - going on without the lock")
    try:
        yield fd is not None
    finally:
        if fd is not None:
            _release_lock(lock_file, fd)
        # (the folder was made for the lock, if it was not there: it is not left behind empty)
        remove_empty_folder(lock_file.parent)


def remove_empty_folder(folder: Path) -> None:
    """Remove the folder when nothing lies in it (a folder with files, or
    one that is not there, is left as it is)."""
    try:
        folder.rmdir()
    except OSError:
        pass


def lock_of(folder: Path) -> Path:
    """The lock file of a folder that is a run's own (its copy of the plugins,
    its download of a model, its downloads in the making)."""
    return folder.with_name(folder.name + ".lock")


def remove_abandoned(root: Path, prefix: str) -> None:
    """Remove the folders ``<prefix>.<run>`` in ``root`` of runs that were
    ended at once (what is a run's own, see ``lock_of``): those older than
    ``LEFTOVER_AGE_S`` whose lock (``<prefix>.<run>.lock``) no run holds any
    more.

    The age alone does not say that a run was ended (a conversion can take
    longer). So a folder is only removed when its lock could be taken: not
    one whose lock is held, and not one of which that cannot be told (it has
    no lock file, or files cannot be locked here). Where files cannot be
    locked, such folders stay. (A young one may be in the making, before its
    lock is taken.) A lock file is only removed when its folder is gone: of a
    folder that could not be removed it stays, and of one that is gone
    already it is removed alone. The lock is held while the folder and the
    lock file are removed. For the run that holds the lock of the cache."""
    try:
        found = list(root.glob(glob.escape(prefix) + ".*"))
    except OSError:
        return
    for path in found:
        is_lock = path.name.endswith(".lock")
        lock = path if is_lock else lock_of(path)
        folder = path.with_name(path.name[:-len(".lock")]) if is_lock else path
        try:
            if is_lock and folder.exists():
                continue  # (it goes with its folder)
            if time.time() - path.stat().st_mtime <= LEFTOVER_AGE_S:
                continue
        except OSError:
            continue
        # The lock is taken, and held from the look at the folder to the removal of the lock
        # file: a run cannot take the lock file for its own in between (and one that opened
        # it before sees that it is no longer the file at its path, see hold_lock)
        held = _take_left_lock(lock)
        if held is None:
            continue
        shutil.rmtree(folder, ignore_errors=True)
        if folder.exists():
            _os_unlock(held)  # (its lock file stays with it: it is tried again by a later run)
            _close(held)
        else:
            _release_lock(lock, held)


def _staged_notes(sha_file: Path) -> list[Path]:
    """The staged SHA notes next to a cached copy (see ``_cached_sha``), the
    newest first. Each update stages a note of its own name
    (``<file>.sha.new.<run>``)."""
    try:
        found = list(sha_file.parent.glob(glob.escape(sha_file.name) + ".new*"))
    except OSError:
        found = []
    notes = []
    for note in found:
        try:
            notes.append((note.stat().st_mtime, note.name, note))
        except OSError:
            continue  # (gone since it was listed, moved into place by its run: the others are still read)
    return [note for _mtime, _name, note in sorted(notes, reverse=True)]


def _cached_sha(target: Path, sha_file: Path, what: str, tell: bool = True,
                promote: bool = True) -> tuple[str | None, bool]:
    """The SHA of the cached copy ``target``, None when there is no copy that
    can be used: none at all, one that does not have the SHA noted next to
    it (cut short, damaged), or one that cannot be read. A note that is no
    SHA that can be checked (cut short, see ``is_sha``) notes nothing.

    The SHA is noted in ``sha_file``. An update notes the new SHA in a
    staged note of its own before it replaces the copy, and moves it to
    ``sha_file`` after (see ``_update``): a copy that has a staged SHA is
    the one of an update that was broken off between the two, and is used.

    ``promote``: a staged note that fits is moved to ``sha_file``. Only for
    the run that holds the lock of the cache: a run without it reads the
    notes and changes none. (It reads beside the run that holds the lock: a
    staged note that is gone when it is read was moved to ``sha_file``
    meanwhile, which is therefore read once more at the end.)

    Also returns whether the SHA is noted in ``sha_file``. It is not when
    the staged note was not, or could not be, moved there.

    ``tell``: a copy that cannot be used is told.
    """
    told = False
    try:
        if not target.is_file():
            return None, True

        def notes():  # (the staged notes are only listed once the note in its place was read)
            yield sha_file
            yield from _staged_notes(sha_file)
            yield sha_file

        for noted in notes():
            # Each note for itself: one that is gone or cannot be read (no text, no file) notes
            # nothing, and the next one is tried. The note in its place is compared with the
            # copy once more at the end, whatever it noted before: both may be other ones by then.
            try:
                sha = noted.read_text(encoding="utf-8").strip()
            except FileNotFoundError:
                continue
            except (OSError, ValueError):  # (a note that is no text is a ValueError)
                told = True
                continue
            told = True
            if is_sha(sha) and matches_sha(target, sha):
                if noted == sha_file:
                    return sha, True
                if not promote:
                    return sha, False
                try:
                    _note_sha(noted, sha_file, sha)
                except OSError:
                    return sha, False  # it is found there again the next time
                return sha, True
    except OSError:  # (the copy cannot be read)
        told = True
    if told and tell:
        print(f"{ULTRASINGER_HEAD} {gold_highlighted('Warning:')} the cached {what} is incomplete "
              f"or damaged - downloading it again")
    return None, True


def _note_sha(staged: Path, sha_file: Path, sha: str) -> None:
    """Move the staged note of the SHA ``sha`` to ``sha_file`` (under the
    lock of the cache: no other run moves or removes notes).

    Raises:
        OSError: The SHA is not noted in ``sha_file``.
    """
    os.replace(staged, sha_file)


def _tidy(target: Path, sha_file: Path) -> None:
    """Remove what earlier updates of the cached copy left, for the run that
    holds the lock of the cache and has seen that the note in its place is
    the one of the copy: the staged notes (none of them is needed, whether
    it fits the copy or not), the files of downloads that were broken off,
    and the downloads runs without the lock made for themselves and did not
    remove (see ``remove_abandoned``). Under the lock no other run has such
    files in the making."""
    for note in _staged_notes(sha_file):
        _remove(note)
    try:
        parts = list(target.parent.glob(glob.escape(target.name) + ".*.part"))
    except OSError:
        parts = []
    for part in parts:
        _remove(part)
    remove_abandoned(target.parent, _OWN_DOWNLOAD)


def fetch_file(spec: str, default_file: str, what: str, check: Callable[[Path], None] | None = None,
               token: str | None = None, cache: Path | None = None, kind: str = "") -> str | None:
    """Local path of the file from repository ``spec``, or ``None``.

    ``what`` names the file in the messages ("segmentation model"). The file
    is cached: it is downloaded when it is not cached yet, its SHA changed or
    the cached copy does not match its SHA (cut short, damaged) or cannot be
    read. A download only replaces the copy once it was complete and passed
    ``check``; the copy and the SHA noted next to it change together (see
    ``_cached_sha``), so an update that was broken off leaves a copy that
    can be used. On any network or access error the cached copy is used if
    there is one. Never raises.

    Only the run that holds the lock of the cached copy changes anything in
    the cache (see ``cache_lock``): the copy, its notes, what earlier runs
    left. A run that waited for another finds the copy up to date and
    downloads nothing. A run that could not take the lock changes nothing:
    it uses the cached copy when that is the file of the repository, and
    otherwise downloads the file for itself, checked like any download, into
    a folder of its own that is removed when the run ends (see ``_fetch_own``).
    So where files cannot be locked at all (no run can hold the lock there),
    nothing is cached: the file is downloaded for each run.

    ``kind`` keeps the cached files of one kind apart from those of another
    (each kind has a ``check`` of its own); without it, the entries are the
    ones of the segmentation model.
    """
    token = token or os.environ.get(TOKEN_ENV) or None
    try:
        owner, repo, path = parse_repo_spec(spec, default_file)
        target = cache_path(cache or cache_root() / "models", owner, repo, path, kind)
    except (ValueError, OSError) as e:
        print(f"{ULTRASINGER_HEAD} {gold_highlighted('Warning:')} {e}")
        return None
    # One run at a time looks at a cached copy and updates it: the notes of the copy, the SHA
    # of the repository and the download belong together, and are of one moment under the lock
    try:
        with cache_lock(target.with_name(target.name + ".lock"), what) as locked:
            if locked:
                return _fetch(owner, repo, path, token, target, what, check)
            return _fetch_own(owner, repo, path, token, target, what, check)
    finally:
        # (the folder of the repository in the cache, when nothing was cached in it)
        remove_empty_folder(target.parent.parent)


def _fetch(owner: str, repo: str, path: str, token: str | None, target: Path, what: str,
           check: Callable[[Path], None] | None) -> str | None:
    """``fetch_file`` for the cache location ``target``, for the run that
    holds its lock."""
    sha_file = target.with_name(target.name + ".sha")
    cached_sha, noted = _cached_sha(target, sha_file, what)
    updating = False
    try:
        if cached_sha is not None and not noted:
            return _unnoted(target, sha_file, what)
        if cached_sha is not None:
            _tidy(target, sha_file)
        sha, size = remote_file(owner, repo, path, token)
        if sha != cached_sha:
            updating = True
            _update(contents_url(owner, repo, path), token, target, sha_file, sha, size, check,
                    f"{what} {blue_highlighted(f'{owner}/{repo}/{path}')}", what)
        # The path is handed out, not an open file: another run may replace the copy before the
        # caller opens it. That is no harm: the only writer of this path is download(), which puts
        # a file there in one step (os.replace) and only one that arrived complete, has the SHA
        # of the repository and passed the check of its kind. So whichever file the caller
        # opens, it is a whole model of this kind, never one in the making.
        return str(target)
    except Exception as e:  # noqa: BLE001 - fall back to the cache, never abort the conversion
        if updating:
            # The update may have failed before or after the copy was replaced: the file that
            # is there now is only used when a note says which one it is
            try:
                cached_sha = _cached_sha(target, sha_file, what, tell=False)[0]
            except Exception:  # noqa: BLE001
                cached_sha = None
        if cached_sha is not None:
            print(f"{ULTRASINGER_HEAD} {gold_highlighted('Warning:')} could not check {owner}/{repo} for a newer "
                  f"{what} ({describe_error(e)}) - using the cached copy")
            return str(target)
        print(f"{ULTRASINGER_HEAD} {gold_highlighted('Warning:')} could not download the {what} "
              f"from {owner}/{repo} ({describe_error(e)})")
        return None


# The note next to a cache location that the repository has no such file, and how long (s) it counts
MISSING_SUFFIX = ".missing"
MISSING_TTL_S = 3600


def _token_tag(token: str | None) -> str:
    """Which token a 404 was seen with, without keeping the token (a private
    repository answers 404 to a request without a valid one)."""
    return hashlib.sha256(token.encode("utf-8")).hexdigest()[:16] if token else "none"


def _missing_remembered(marker: Path, token: str | None) -> bool:
    try:
        age = time.time() - marker.stat().st_mtime
        # a few seconds ahead is the file system's clock or its time stamp resolution, not a marker from the future
        return -60 <= age < MISSING_TTL_S and marker.read_text(encoding="utf-8").strip() == _token_tag(token)
    except (OSError, ValueError):
        return False


def _note_missing(marker: Path | None, token: str | None) -> None:
    """Remember that the repository has no such file (best effort)."""
    if marker is None:
        return
    try:
        marker.parent.mkdir(parents=True, exist_ok=True)
        marker.write_text(_token_tag(token), encoding="utf-8")
    except OSError:
        pass


def _forget_missing(marker: Path) -> None:
    try:
        marker.unlink(missing_ok=True)
    except OSError:
        pass


def fetch_optional_file(spec: str, default_file: str, what: str, check: Callable[[Path], None] | None = None,
                        token: str | None = None, cache: Path | None = None, kind: str = "",
                        reasons: list[str] | None = None) -> str | None:
    """``fetch_file`` for a model that is used by default when the repository
    has it: many repositories of a segmentation model have no such file.

    While no copy is cached, that is asked first and is no warning (the caller
    tells in one line, or not at all). The answer "no such file" is remembered
    for an hour together with the token it was given to (a marker next to the
    cache location), so that conversions do not ask the repository each time;
    another token asks again. Without a network and without a cached copy there
    is nothing to fall back to either: ``None`` without a warning of its own.
    For a ``None`` of this function itself, the reason is appended to
    ``reasons``. Everything else is left to ``fetch_file``, which warns and
    uses the cached copy if there is one.
    """
    token = token or os.environ.get(TOKEN_ENV) or None
    missing = None
    told = reasons if reasons is not None else []
    try:
        owner, name, path = parse_repo_spec(spec, default_file)
        cached = cache_path(cache or cache_root() / "models", owner, name, path, kind)
        marker = cached.with_name(cached.name + MISSING_SUFFIX)
        if cached.is_file():
            _forget_missing(marker)
        else:
            missing = marker
            if _missing_remembered(marker, token):
                told.append(f"it had no {path} when asked less than an hour ago")
                return None
            remote_file(owner, name, path, token)
            _forget_missing(marker)
    except urllib.error.HTTPError as e:
        if e.code == 404:
            _note_missing(missing, token)
            told.append(f"it has no {path} "
                        + ("(or may not be read with this access token)" if token
                           else "(a private repository needs an access token)"))
            return None
    except (urllib.error.URLError, OSError) as e:
        if missing is not None:  # no network and no cached copy: nothing fetch_file could fall back to
            told.append(f"it could not be reached ({describe_error(e)})")
            return None
    except Exception:  # noqa: BLE001 - a reference that is none and the like: fetch_file tells
        pass
    return fetch_file(spec, default_file, what, check=check, token=token, cache=cache, kind=kind)


# The folder of a run without the lock of the cache: its own download of a file (run.<run>,
# next to the cached copy). It is removed when the run ends. While the run lives, it holds a
# lock of the operating system on a file next to the folder (run.<run>.lock, see lock_of)
_OWN_DOWNLOAD = "run"
_own_downloads: list[tuple[Path, int | None]] = []


def _remove_own_downloads(downloads: list[tuple[Path, int | None]] | None = None) -> None:
    """Remove the downloads this run made for itself (at its end; one that
    is ended at once leaves them to a later run, see ``remove_abandoned``).
    ``downloads``: these, not the ones of the run."""
    downloads = _own_downloads if downloads is None else downloads
    while downloads:
        folder, held = downloads.pop()
        remove_own_folder(folder, held)
        remove_empty_folder(folder.parent)
        remove_empty_folder(folder.parent.parent)


atexit.register(_remove_own_downloads)


def _fetch_own(owner: str, repo: str, path: str, token: str | None, target: Path, what: str,
               check: Callable[[Path], None] | None) -> str | None:
    """``fetch_file`` for a run that could not take the lock of the cache
    location ``target``. It changes nothing there: no copy, no note, nothing
    that was left. It reads the cached copy (another run may replace it and
    its notes meanwhile, so the copy is compared with a note of it again
    right before it is handed out), and when that is not the file of the
    repository, downloads the file into a folder of the run's own."""
    sha_file = target.with_name(target.name + ".sha")

    def cached() -> str | None:
        return _cached_sha(target, sha_file, what, tell=False, promote=False)[0]

    before = cached()
    try:
        sha, size = remote_file(owner, repo, path, token)
        if before == sha and cached() == sha:  # (read before the repository was asked, and after)
            return str(target)
        print(f"{ULTRASINGER_HEAD} Downloading {what} {blue_highlighted(f'{owner}/{repo}/{path}')} "
              f"for this run (the cached copy is not changed without its lock)")
        return str(_own_download(contents_url(owner, repo, path), token, target, sha, size, check))
    except Exception as e:  # noqa: BLE001 - fall back to the cache, never abort the conversion
        if cached() is not None:
            print(f"{ULTRASINGER_HEAD} {gold_highlighted('Warning:')} could not check {owner}/{repo} for a newer "
                  f"{what} ({describe_error(e)}) - using the cached copy")
            return str(target)
        print(f"{ULTRASINGER_HEAD} {gold_highlighted('Warning:')} could not download the {what} "
              f"from {owner}/{repo} ({describe_error(e)})")
        return None


def _own_download(url: str, token: str | None, target: Path, sha: str, size: int | None,
                  check: Callable[[Path], None] | None) -> Path:
    """Download the file with the SHA ``sha`` for this run alone (see
    ``download``): into a folder of the run's own next to the cached copy
    ``target``, under the name of the copy. The folder is removed when the
    run ends (see ``_remove_own_downloads``)."""
    folder = target.with_name(f"{_OWN_DOWNLOAD}.{run_id()}")
    # (the lock first: from the moment the folder is there, it is told to be in use)
    held = hold_lock(lock_of(folder))
    try:
        folder.mkdir(parents=True)
        own = folder / target.name
        download(url, token, own, sha, size, check=check)
    except BaseException:
        remove_own_folder(folder, held)
        raise
    _own_downloads.append((folder, held))
    return own


def _write_note(sha_file: Path, sha: str) -> bool:
    """Note the SHA ``sha`` in ``sha_file``, whole or not at all: it is
    written into a staged note of this run's own name and moved into place.
    Returns whether it is noted in its place. When it is not, the staged
    note is left (a copy with its SHA is found by it the next time, see
    ``_cached_sha``).

    Raises:
        OSError: The SHA could not be noted at all.
    """
    staged = sha_file.with_name(f"{sha_file.name}.new.{run_id()}")
    staged.write_text(sha, encoding="utf-8")
    try:
        os.replace(staged, sha_file)
    except OSError:
        if not staged.is_file():
            raise
        return False
    return True


def _is_noted_copy(target: Path, note: Path, sha: str) -> bool:
    """Whether ``note`` notes the SHA ``sha``, one that can be checked, and
    the copy ``target`` has it."""
    try:
        return (is_sha(sha) and note.read_text(encoding="utf-8").strip() == sha
                and target.is_file() and matches_sha(target, sha))
    except (OSError, ValueError):
        return False


def _unnoted(target: Path, sha_file: Path, what: str) -> str:
    print(f"{ULTRASINGER_HEAD} {gold_highlighted('Warning:')} the SHA of the cached {what} could not be "
          f"noted in {sha_file.name} - using the cached copy without looking for a newer one")
    return str(target)


def _staged_note_of(sha_file: Path, update: str) -> Path:
    return sha_file.with_name(f"{sha_file.name}.new.{update}")


def _part_of(target: Path, update: str) -> Path:
    return target.with_name(f"{target.name}.{update}.part")


def _update(url: str, token: str | None, target: Path, sha_file: Path, sha: str, size: int | None,
            check: Callable[[Path], None] | None, named: str, what: str) -> None:
    """Replace the cached copy ``target`` by the file at ``url`` with the SHA
    ``sha`` (see ``download``). For the run that holds the lock of the cache:
    no other run changes the copy or its notes meanwhile.

    The new SHA is noted first, in a staged note, the copy replaced then and
    the note moved to ``sha_file`` last: whichever of the two SHAs the copy
    has after an update that was broken off, it is one that was checked.

    When the copy was replaced and only the note cannot be moved, the copy
    is the new file all the same: it is used when it has the SHA of the note
    that is left, and the note is moved the next time. When the staged note
    is lost as well, the SHA is noted anew (see ``_write_note``); a note is
    only written for a copy that has its SHA.

    Raises:
        OSError, ValueError: The copy was not replaced, or it was and no
            note says so (the caller looks at what is there, see ``_fetch``).
    """
    print(f"{ULTRASINGER_HEAD} Downloading {named}")
    target.parent.mkdir(parents=True, exist_ok=True)
    update = run_id()
    staged, part = _staged_note_of(sha_file, update), _part_of(target, update)
    staged.write_text(sha, encoding="utf-8")
    try:
        download(url, token, target, sha, size, check=check, part=part)
    except BaseException:
        _remove(staged)
        raise
    try:
        _note_sha(staged, sha_file, sha)
        noted = True
    except OSError:
        noted = False
        if not _is_noted_copy(target, staged, sha):
            # The staged note is lost: the copy gets its note anew, when it is the file with this SHA
            if not is_sha(sha) or not matches_sha(target, sha):
                raise
            noted = _write_note(sha_file, sha)
    if not noted:
        print(f"{ULTRASINGER_HEAD} {gold_highlighted('Warning:')} the SHA of the downloaded {what} could "
              f"not be noted in {sha_file.name} - it is noted the next time")
        return
    _tidy(target, sha_file)
