"""One request at a time to the song database and its cover archive, for all
UltraSinger processes on this computer together.

The song database answers at most one request per second from one address
(more get "HTTP 503"). musicbrainzngs keeps to that within one process, but
the GUI (whose lyrics badge looks up every video that is browsed or queued),
each conversion and each training run are processes of their own: together
they asked more often, and lookups failed. Every request now first waits its
turn here.

The turn is kept in a small file in the settings folder (~/.ultrasinger):
under the lock of that file (see ``file_lock``), a process reads when the last
request of any process was made (its own last one counts as well), waits until ``MIN_INTERVAL_SECONDS`` have
passed since, writes the time of its own request and gives the lock back.

What can go wrong:

- A file that cannot be read as a time (missing, empty, garbage): there was no
  request before.
- A holder that crashed: the system gives its lock back.
- A clock set back: the last request seems to lie in the future. No process
  waits more than ``MIN_INTERVAL_SECONDS`` for its turn (the one before wrote
  its time just before its request), whatever the file says.
- A lock that is not free within ``LOCK_WAIT_SECONDS``, or a settings folder
  or file that cannot be used: the turn is kept within this process only (as
  musicbrainzngs does in any case), and that is reported once.
"""

import os
import threading
import time
from pathlib import Path
from typing import Callable

from modules.console_colors import ULTRASINGER_HEAD, gold_highlighted
from modules.file_lock import LockTimeout, locked_file

# Seconds from one request to the next, of all processes together: the song
# database allows one per second, and a little more keeps the requests of two
# processes whose clocks tick apart from coming too close
MIN_INTERVAL_SECONDS = 1.1
# Seconds a process waits for the lock of the turn file. A holder keeps it for
# at most MIN_INTERVAL_SECONDS, so this is a queue of many requests at once.
LOCK_WAIT_SECONDS = 30.0
# The turn file in the settings folder
TURN_FILE_NAME = "song_database_turn.lock"


def settings_dir() -> Path:
    """The settings folder of the user (the GUI's, ~/.ultrasinger), made when
    missing, as private as the GUI makes it."""
    try:
        from gui import config as gui_config
    except ImportError:  # (a tool without the GUI package)
        folder = Path.home() / ".ultrasinger"
        folder.mkdir(mode=0o700, parents=True, exist_ok=True)
        return folder
    folder = gui_config.config_dir()
    if not folder.is_dir():
        gui_config.ensure_config_dir()
    return folder


class SharedRateLimit:
    """Turns for requests, at least ``interval`` seconds apart, for all
    processes that use the turn file at ``path()`` (a function: the
    settings folder can change, e.g. in tests). ``clock`` and ``sleep`` are
    the wall clock (shared by all processes, unlike ``time.monotonic``) and
    the wait."""

    def __init__(self, path: Callable[[], Path], interval: float = MIN_INTERVAL_SECONDS,
                 lock_wait: float = LOCK_WAIT_SECONDS,
                 clock: Callable[[], float] = time.time, sleep: Callable[[float], None] = time.sleep):
        self._path = path
        self.interval = interval
        self.lock_wait = lock_wait
        self._clock = clock
        self._sleep = sleep
        # The requests of this process wait their turns one after the other;
        # the time of its last one is its turn when the turn file cannot be used
        self._local_lock = threading.Lock()
        self._local_last = None
        self._reported = False

    def wait(self) -> float:
        """Wait for the turn of a request; the seconds waited."""
        if not self._local_lock.acquire(timeout=max(0.0, self.lock_wait)):
            # (other requests of this process have waited for that long: musicbrainzngs
            # still keeps its own pace)
            self._report(LockTimeout("other requests of this process wait for it"))
            return 0.0
        try:
            try:
                with locked_file(self._path(), self.lock_wait) as fd:
                    # (a time that cannot be written is reported, see _take_turn: the turn was had)
                    return self._take_turn(_later(_read_time(fd), self._local_last),
                                           lambda now: _write_time(fd, now))
            except OSError as e:  # the turn file cannot be used (LockTimeout included)
                self._report(e)
            return self._take_turn(self._local_last, lambda now: None)
        finally:
            self._local_lock.release()

    def _take_turn(self, last: float | None, write: Callable[[float], None]) -> float:
        """Wait until ``interval`` seconds after the request at ``last`` (at
        most ``interval`` seconds), then ``write`` the time of this one."""
        waited = 0.0
        if last is not None:
            waited = min(max(0.0, last + self.interval - self._clock()), self.interval)
            if waited > 0:
                self._sleep(waited)
        now = self._clock()
        self._local_last = now
        try:
            write(now)
        except OSError as e:
            self._report(e)
        return waited

    def _report(self, error: Exception) -> None:
        if self._reported:
            return
        self._reported = True
        why = "it is in use for too long" if isinstance(error, LockTimeout) else f"{error}"
        print(f"{ULTRASINGER_HEAD} {gold_highlighted('Warning:')} the requests to the song database cannot be "
              f"spaced out with other UltraSinger processes ({why}) - this process keeps its own pace")


def _read_time(fd: int) -> float | None:
    """The time in the turn file, or None when it holds none."""
    os.lseek(fd, 0, os.SEEK_SET)
    data = os.read(fd, 64)
    try:
        value = float(data.decode("ascii").strip())
    except (UnicodeDecodeError, ValueError):
        return None
    return value if value == value and value not in (float("inf"), float("-inf")) else None


def _later(a: float | None, b: float | None) -> float | None:
    """The later of two request times, either of which may be unknown."""
    return b if a is None else a if b is None else max(a, b)


def _write_time(fd: int, now: float) -> None:
    os.lseek(fd, 0, os.SEEK_SET)
    os.ftruncate(fd, 0)
    os.write(fd, f"{now:.6f}".encode("ascii"))


def _turn_file() -> Path:
    return settings_dir() / TURN_FILE_NAME


# The turns of all requests to the song database and its cover archive
song_database = SharedRateLimit(_turn_file)


def wait_for_turn() -> float:
    """Wait for the turn of the next request to the song database or its
    cover archive (see ``SharedRateLimit``); the seconds waited."""
    return song_database.wait()
