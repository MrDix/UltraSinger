"""A random id of this installation, for the user agent of the song database
requests ("UltraSinger/<version>+<id>").

The song database asks each program to name itself in its requests, and may
slow down or refuse a user agent that many installations share. The id tells
the installations apart; it says nothing about the user (8 random hex
digits). It is kept in the settings folder (~/.ultrasinger). A process that
finds no id there makes one under a lock that all UltraSinger processes
share (see ``file_lock``), after looking again under it: of processes that
start together, the first makes the id and the others read it. The file is
written in full and then put in place at once, so that no process reads half
of it. Without a usable settings folder, or when the file cannot be read, the
process gets an id of its own and leaves the file alone.
"""

import os
import re
import secrets
import tempfile
import threading
from pathlib import Path
from typing import Optional

from modules.file_lock import locked_file
from modules.song_database_limit import settings_dir

ID_FILE_NAME = "instance_id"
LOCK_FILE_NAME = "instance_id.lock"
# Seconds a process waits for another one to make the id
LOCK_WAIT_SECONDS = 10.0
# 8 hex digits: enough to tell installations apart, too few to track anyone
_ID_RE = re.compile(r"^[0-9a-f]{8}$")

_lock = threading.Lock()
_id: Optional[str] = None


def _read(path: Path) -> Optional[str]:
    """The id in the file at ``path``; None without a file, or when it holds
    no id. Raises OSError when the file cannot be read."""
    try:
        data = path.read_bytes()
    except FileNotFoundError:
        return None
    text = data.decode("ascii", errors="replace").strip()
    return text if _ID_RE.match(text) else None


def _new_id() -> str:
    return secrets.token_hex(4)


def _write(path: Path, new: str) -> None:
    """Writes ``new`` to a new file that then takes the place of ``path``."""
    fd, tmp = tempfile.mkstemp(prefix=f".{ID_FILE_NAME}.", suffix=".tmp", dir=path.parent)
    try:
        with os.fdopen(fd, "w", encoding="ascii") as f:
            f.write(new + "\n")
        os.replace(tmp, path)
    except BaseException:
        try:
            os.unlink(tmp)
        except OSError:
            pass
        raise


def _installation_id() -> str:
    """The id in the settings folder, made when there is none (or the file
    holds none). Raises OSError when the folder or the file cannot be used."""
    folder = settings_dir()
    path = folder / ID_FILE_NAME
    found = _read(path)
    if found is not None:
        return found
    with locked_file(folder / LOCK_FILE_NAME, LOCK_WAIT_SECONDS):
        # (another process may have made it in the meantime)
        found = _read(path)
        if found is None:
            found = _new_id()
            _write(path, found)
        return found


def instance_id() -> str:
    """The id of this installation (made when there is none yet, or when the
    file holds no id); for this process alone when the settings folder or
    the file cannot be used."""
    global _id
    with _lock:
        if _id is None:
            try:
                _id = _installation_id()
            except OSError:
                _id = _new_id()
        return _id
