"""Cache folder for the intermediate files of one conversion.

The intermediate files (separated stems, denoised and mono audio, transcription
and pitch data - several hundred MB per song) are written to a folder of their
own outside the song folder. In a song folder that a file-sync client watches,
the client would upload them while the conversion still uses them. Each
conversion gets a new cache folder, as it gets a new song folder. When the
conversion is done, the folder is deleted, or moved into the song folder when
the cache is to be kept.
"""

from __future__ import annotations

import hashlib
import os
import secrets
import shutil
import sys
import time
from contextlib import suppress
from pathlib import Path

from modules.console_colors import ULTRASINGER_HEAD, gold_highlighted
from modules.os_helper import utf16_prefix

# Name ending of the cache folders
FOLDER_SUFFIX = ".ultrasinger"
# File in every cache folder made here: only folders with it are ever removed
# as leftovers, also in a folder chosen with --cache_folder. A kept cache loses it.
MARKER = ".ultrasinger-cache"
# A conversion that was cancelled or crashed leaves its cache folder behind. It
# is removed when nothing in it has changed for longer than a conversion takes.
STALE_AFTER_S = 24 * 3600
# Characters of the song name in a folder name, counted as Windows counts them
# (see os_helper.utf16_len): short paths stay below the Windows path length limit.
NAME_CHARS = 40
# Hex characters of a content key (see content_key): 64 bits, so two different
# inputs never share a key. The longest path in a cache folder stays that of the
# separated stems, which have no key in their path.
KEY_CHARS = 16
# How often a cache file that another program has open is tried to be replaced (5 s in all)
REPLACE_TRIES, REPLACE_PAUSE_S = 21, 0.25


def default_root() -> Path:
    """Per-user folder for the cache folders, outside any synced folder."""
    if sys.platform == "win32" and os.environ.get("LOCALAPPDATA"):
        return Path(os.environ["LOCALAPPDATA"]) / "UltraSinger" / "cache"
    return Path(os.environ.get("XDG_CACHE_HOME") or Path.home() / ".cache") / "ultrasinger" / "cache"


def create(song_name: str, root: str | None = None) -> str:
    """A new, empty cache folder for one conversion of ``song_name`` in ``root``
    (default: :func:`default_root`). Leftovers of earlier conversions there are
    removed first (see :func:`remove_stale_folders`)."""
    base = Path(root) if root else default_root()
    base.mkdir(parents=True, exist_ok=True)
    remove_stale_folders(base)
    name = utf16_prefix(song_name, NAME_CHARS).strip(" .")
    prefix = f"{name} " if name else ""
    for _ in range(100):
        folder = base / f"{prefix}{secrets.token_hex(4)}{FOLDER_SUFFIX}"
        try:
            folder.mkdir()
        except FileExistsError:
            continue
        (folder / MARKER).touch()
        return str(folder)
    raise FileExistsError(f"no unused cache folder name in {base}")


def content_key(path: str) -> str:
    """Short key of the content of the file ``path``. A cached step result
    carries the key of the audio it was made from, so a cache folder that is
    used again (``cache_override_path``) never hands out a result of other
    audio: of another song, separation, or denoising."""
    with open(path, "rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()[:KEY_CHARS]


def write_result(path: str, result) -> None:
    """Keep the result of a step (a ``dataclass_json`` object) in the file
    ``path``. The file is replaced in one step: a conversion that is cancelled
    meanwhile leaves the old one or none, never half of the new one.

    The conversion goes on without the file when it cannot be written (the
    disk is full, another program keeps the old one open): that is only a
    warning. An old file then stays; it is still what its name and its content
    say (made from the audio of that key, aligned with the model it names)."""
    # (a short name: the path must not get longer than that of the file)
    part = os.path.join(os.path.dirname(path), f"{secrets.token_hex(4)}.part")
    try:
        with open(part, "w", encoding="utf-8") as file:
            file.write(result.to_json())
        for tries_left in reversed(range(REPLACE_TRIES)):
            try:
                os.replace(part, path)
                break
            except PermissionError:  # on Windows while e.g. a virus scanner reads the old file
                if not tries_left:
                    raise
                time.sleep(REPLACE_PAUSE_S)
    except OSError as e:
        print(f"{ULTRASINGER_HEAD} {gold_highlighted('Warning:')} the cache file {os.path.basename(path)} "
              f"cannot be written ({e.strerror or type(e).__name__}): the conversion goes on without it")
    finally:
        with suppress(OSError):
            os.remove(part)  # (only there when it did not become the file)


def read_result(path: str, result_type):
    """The result of a step that :func:`write_result` kept in ``path``. None,
    with a message, when the file cannot be read: the step is then done again."""
    try:
        with open(path, encoding="utf-8") as file:
            return result_type.from_json(file.read())
    except (OSError, ValueError, KeyError, TypeError, AttributeError) as e:
        print(f"{ULTRASINGER_HEAD} {gold_highlighted('Warning:')} the cache file {os.path.basename(path)} "
              f"cannot be read ({type(e).__name__}): this step is done again")
        return None


def create_in_song_folder(song_folder: str) -> str:
    """A new cache folder in the song folder (``cache``, or ``cache (1)`` ...
    when that exists), for when no cache folder can be made elsewhere."""
    folder = _unused_path(os.path.join(song_folder, "cache"))
    os.makedirs(folder)
    return folder


def remove_stale_folders(base: Path, now: float | None = None) -> int:
    """Remove the cache folders in ``base`` that conversions left behind: those
    with the marker in which nothing changed for longer than ``STALE_AFTER_S``.
    Returns how many were removed."""
    now = time.time() if now is None else now
    removed = 0
    try:
        children = list(base.iterdir())
    except OSError:
        return 0
    for child in children:
        try:
            if (child.name.endswith(FOLDER_SUFFIX) and child.is_dir() and not _is_link(child)
                    and (child / MARKER).is_file()
                    and now - _last_change(child) > STALE_AFTER_S):
                _remove(child)
                removed += 1
        except OSError:
            pass  # in use or gone: the next conversion tries again
    return removed


def finish(folder: str, song_folder: str, keep: bool) -> str | None:
    """End of a conversion: delete the cache ``folder``, or with ``keep`` move it
    into ``song_folder`` as ``cache`` (``cache (1)`` ... when that exists).
    Returns where a kept cache is: in the song folder, or still in ``folder``
    when the move failed. A cache folder made in the song folder (see
    :func:`create_in_song_folder`) stays where it is when it is kept."""
    if not keep:
        try:
            _remove(Path(folder))
        except OSError:
            pass  # what is left keeps its marker and is removed as a leftover later
        return None
    marker = Path(folder) / MARKER
    if not marker.exists() and os.path.dirname(os.path.abspath(folder)) == os.path.abspath(song_folder):
        return folder  # a fallback cache (no marker) is in the song folder already
    # A kept cache is no leftover: without the marker it is never removed
    try:
        marker.unlink(missing_ok=True)
    except OSError:
        pass
    target = _unused_path(os.path.join(song_folder, "cache"))
    try:
        shutil.move(folder, target)
    except OSError:
        return folder
    return target


def _is_link(path: Path) -> bool:
    """A symbolic link or a Windows junction: never followed, only removed itself."""
    return path.is_symlink() or os.path.isjunction(path)


def _remove_link(path: Path) -> None:
    try:
        path.unlink()
    except (IsADirectoryError, PermissionError):
        os.rmdir(path)  # a link to a folder on Windows (symbolic link or junction)


def _last_change(folder: Path) -> float:
    """Newest modification time of the folder and anything in it (links are not followed)."""
    newest = folder.stat().st_mtime
    for dirpath, dirnames, filenames in os.walk(folder):
        dirnames[:] = [d for d in dirnames if not _is_link(Path(dirpath, d))]
        for name in dirnames + filenames:
            try:
                newest = max(newest, os.stat(os.path.join(dirpath, name), follow_symlinks=False).st_mtime)
            except OSError:
                pass
    return newest


def _remove(folder: Path) -> None:
    """Delete a cache folder, its marker last: a folder that could not be deleted
    completely is still recognised as a leftover by a later conversion."""
    if _is_link(folder):
        raise IsADirectoryError(f"not removing a linked folder: {folder}")
    for child in folder.iterdir():
        if child.name == MARKER:
            continue
        if _is_link(child):
            _remove_link(child)
        elif child.is_dir():
            shutil.rmtree(child)
        else:
            child.unlink()
    shutil.rmtree(folder)


def _unused_path(path: str) -> str:
    """``path``, or ``path (1)``, ``path (2)`` ... when it exists."""
    candidate, number = path, 1
    while os.path.exists(candidate):
        candidate = f"{path} ({number})"
        number += 1
    return candidate
