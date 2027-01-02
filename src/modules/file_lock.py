"""A lock that all UltraSinger processes on this computer share: one of the
operating system on an open file (``msvcrt`` on Windows, ``fcntl``
elsewhere).

The system gives such a lock back by itself when the process that holds it
ends, however it ends (cancelled, killed, crashed): a holder that is gone
never blocks the others. The lock files stay where they are; nothing
removes them, so a waiting process never locks a file that another one has
just replaced.
"""

import errno
import os
import threading
import time
from contextlib import contextmanager
from pathlib import Path

# Seconds between two tries to take a lock that another holder has
POLL_SECONDS = 0.02


class LockTimeout(OSError):
    """The lock was not free within the time given."""


def try_lock(fd: int) -> bool:
    """Lock the open file ``fd`` without waiting: False when another holder
    has it (another process, or another open handle of this one).

    Raises:
        OSError: The file cannot be locked here (no file locking on this
            system or this disk).
    """
    try:
        if os.name == "nt":
            import msvcrt

            # msvcrt locks the bytes from the current position on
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


def unlock(fd: int) -> None:
    """Give the lock on ``fd`` back (closing the file gives it back as well)."""
    try:
        if os.name == "nt":
            import msvcrt

            os.lseek(fd, 0, os.SEEK_SET)
            msvcrt.locking(fd, msvcrt.LK_UNLCK, 1)
        else:
            import fcntl

            fcntl.flock(fd, fcntl.LOCK_UN)
    except (ImportError, OSError):
        pass


# Threads of this process take a lock one after the other: on Windows, a
# second handle of the same process could not tell its own waiting from a
# foreign holder, and every thread would poll the file
_thread_locks: dict[str, threading.Lock] = {}
_thread_locks_guard = threading.Lock()


def _thread_lock(path: Path) -> threading.Lock:
    key = os.path.normcase(os.path.abspath(path))
    with _thread_locks_guard:
        return _thread_locks.setdefault(key, threading.Lock())


@contextmanager
def locked_file(path: Path, timeout: float):
    """Hold the lock of the file ``path`` (made when missing), waiting up to
    ``timeout`` seconds for it. Yields the open file (an ``os.open``
    descriptor, read and write), which the holder may use for a small state
    of its own: only a holder of the lock reads or writes the file (on
    Windows, the lock on its first byte keeps other handles from it).

    Raises:
        LockTimeout: Another holder kept the lock for ``timeout`` seconds.
        OSError: The file cannot be made, opened or locked here.
    """
    deadline = time.monotonic() + max(0.0, timeout)
    thread_lock = _thread_lock(path)
    if not thread_lock.acquire(timeout=max(0.0, timeout)):
        raise LockTimeout(f"{path} is locked by another thread")
    try:
        # (binary: no newline translation of the small state on Windows)
        fd = os.open(path, os.O_RDWR | os.O_CREAT | getattr(os, "O_BINARY", 0), 0o600)
        try:
            while not try_lock(fd):
                if time.monotonic() >= deadline:
                    raise LockTimeout(f"{path} is locked by another process")
                time.sleep(POLL_SECONDS)
            try:
                yield fd
            finally:
                unlock(fd)
        finally:
            os.close(fd)
    finally:
        thread_lock.release()
