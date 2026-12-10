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
request of any process was made (its own last one counts as well), waits
until ``MIN_INTERVAL_SECONDS`` have passed since, writes the time of its own
request and gives the lock back.

What can go wrong:

- A file that cannot be read as a time (missing, empty, garbage): there was no
  request before.
- A holder that crashed: the system gives its lock back.
- A clock set back: the last request seems to lie in the future. No process
  waits more than ``MIN_INTERVAL_SECONDS`` for its turn (the one before wrote
  its time just before its request), whatever the file says.
- A lock that is not free for long enough to show a stuck holder (two
  intervals and ``STUCK_MARGIN_SECONDS``, at most ``LOCK_WAIT_SECONDS``), or
  a settings folder or file that cannot be used: the turn is kept within this
  process only, and that is reported once. The file is not tried again for
  ``FILE_PAUSE_SECONDS``: a lock that stays taken (a frozen holder) does not
  hold up every request for the whole wait.
- A request that asks for a shorter wait (the GUI's quick lookup) and does not
  get the lock within it: it does not get its turn (``NoTurn``); the file
  stays in use, since a holder that just waits its turn looks the same.
  Only when every try has failed for ``STUCK_SECONDS`` is the holder taken
  for stuck, as after one long wait.
- Requests of this process that wait for each other longer than that wait: the
  request does not get its turn and is not made (``NoTurn``, a failed request
  for the caller).
"""

import os
import threading
import time
from pathlib import Path
from typing import Callable

from modules import lookup_budget
from modules.console_colors import ULTRASINGER_HEAD, gold_highlighted
from modules.file_lock import LockTimeout, locked_file

# Seconds from one request to the next, of all processes together: the song
# database allows one per second, and a little more keeps the requests of two
# processes whose clocks tick apart from coming too close
MIN_INTERVAL_SECONDS = 1.1
# Seconds a process waits for the lock of the turn file. A holder keeps it for
# at most MIN_INTERVAL_SECONDS, so this is a queue of many requests at once.
LOCK_WAIT_SECONDS = 30.0
# Seconds the turn file is not tried again after it could not be used
FILE_PAUSE_SECONDS = 60.0
# Seconds beyond two intervals that a wait for the turn file's lock must last
# before its holder counts as stuck (see SharedRateLimit._stuck_after)
STUCK_MARGIN_SECONDS = 1.0
# Seconds for which all tries for the turn file's lock, however short, must
# have failed before its holder counts as stuck
STUCK_SECONDS = 10.0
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


class NoTurn(OSError):
    """A request did not get its turn in time (other requests of this process
    waited before it): it is not to be made."""


class SharedRateLimit:
    """Turns for requests, at least ``interval`` seconds apart, for all
    processes that use the turn file at ``path()`` (a function: the
    settings folder can change, e.g. in tests). ``clock`` and ``sleep`` are
    the wall clock (shared by all processes, unlike ``time.monotonic``) and
    the wait; ``monotonic`` times the pause of an unusable turn file."""

    def __init__(self, path: Callable[[], Path], interval: float = MIN_INTERVAL_SECONDS,
                 lock_wait: float = LOCK_WAIT_SECONDS,
                 clock: Callable[[], float] = time.time, sleep: Callable[[float], None] = time.sleep,
                 monotonic: Callable[[], float] = time.monotonic):
        self._path = path
        self.interval = interval
        self.lock_wait = lock_wait
        self._clock = clock
        self._sleep = sleep
        self._monotonic = monotonic
        # Until when (by ``monotonic``) the turn file is not tried, after it could not be used
        self._file_unusable_until = None
        # Since when (by ``monotonic``) every try for the turn file's lock has
        # failed: None once one succeeds (see _missed_lock)
        self._lock_missed_since = None
        # The requests of this process wait their turns one after the other;
        # the time of its last one is its turn when the turn file cannot be used
        self._local_lock = threading.Lock()
        self._local_last = None
        self._reported = False

    def wait(self, lock_wait: float | None = None) -> float:
        """Wait for the turn of a request; the seconds waited. The locks are
        waited for up to ``lock_wait`` seconds (at most ``self.lock_wait``):
        the turn file's, after which the turn is kept within this process,
        and that of the other requests of this process.

        Within a lookup with a deadline (see ``lookup_budget``), the locks are
        waited for no longer than it has left, and a turn whose wait for the
        pace does not fit in what is left then is not taken.

        Raises:
            NoTurn: The other requests of this process kept their lock for
                ``lock_wait`` seconds, or the lookup's time is up or does not
                leave the wait for the pace: this one is not to be made (and
                no turn is taken for it).
        """
        lock_wait = self.lock_wait if lock_wait is None else max(0.0, min(lock_wait, self.lock_wait))
        allowed = lookup_budget.remaining()
        if allowed is not None:
            if allowed <= 0:
                raise NoTurn("the time of the lookup is up")
            lock_wait = min(lock_wait, allowed)
        started = self._monotonic()
        if not self._local_lock.acquire(timeout=lock_wait):
            raise NoTurn(f"no turn for the request within {lock_wait:.0f} s")
        try:
            if self._file_usable():
                file_wait_started = self._monotonic()
                remaining = max(0.0, lock_wait - (file_wait_started - started))
                no_turn = None
                try:
                    with locked_file(self._path(), remaining) as fd:
                        self._lock_missed_since = None
                        last = _later(_read_time(fd), self._local_last)
                        # A pace that does not fit is no failure of the file: it is told
                        # outside of the handlers of its errors (below)
                        no_turn = self._no_turn_for(self._pace(last))
                        if no_turn is None:
                            # (a time that cannot be written pauses the file, see _take_turn:
                            # the turn was had)
                            return self._take_turn(last, lambda now: _write_time(fd, now))
                except NoTurn:
                    raise  # (no failure of the file, whatever raised it)
                except LockTimeout as e:
                    # The time this request waited for its turn: for the other requests of
                    # this process, then for the file, which it waited for all the time it
                    # had left (by the timeout, whatever the clocks say)
                    spent = (file_wait_started - started) + remaining
                    if not self._missed_lock(started, spent):
                        # Too short a wait to tell a stuck holder from one that waits its
                        # turn: this request is not made, and the file stays in use
                        raise NoTurn(f"no turn for the request within {lock_wait:.1f} s") from e
                    self._file_unusable(e)
                except OSError as e:  # the turn file cannot be used
                    self._file_unusable(e)
                if no_turn is not None:
                    raise no_turn
            return self._take_turn(self._local_last, lambda now: None)
        finally:
            self._local_lock.release()

    def _stuck_after(self) -> float:
        """Seconds of waiting for a turn that show the holder of the turn
        file's lock to be stuck: a holder keeps it for at most one interval,
        two holders before this one for two (but no more than the whole lock
        wait: a request that waited all of it without the lock finds the
        holder stuck)."""
        return min(self.lock_wait, 2 * self.interval + STUCK_MARGIN_SECONDS)

    def _missed_lock(self, wait_started: float, waited: float) -> bool:
        """Note a wait for the turn (begun at ``wait_started``, ``waited``
        seconds long in all, the turn file's lock included) that did not get
        the turn file's lock; whether its holder is stuck:
        this one wait was long enough to show it (see _stuck_after), or all
        tries have failed for STUCK_SECONDS at least (and longer than that
        wait), however short each was (the quick lookups of the GUI never
        wait that long at once). (Called with the lock of this process held.)"""
        if self._lock_missed_since is None:
            self._lock_missed_since = wait_started
        if waited >= self._stuck_after():
            return True
        return self._monotonic() - self._lock_missed_since >= max(self._stuck_after(), STUCK_SECONDS)

    def _file_unusable(self, error: OSError) -> None:
        self._file_unusable_until = self._monotonic() + FILE_PAUSE_SECONDS
        self._lock_missed_since = None
        self._report(error)

    def _file_usable(self) -> bool:
        if self._file_unusable_until is None:
            return True
        if self._monotonic() >= self._file_unusable_until:
            self._file_unusable_until = None
            return True
        return False

    def _pace(self, last: float | None) -> float:
        """Seconds until ``interval`` seconds after the request at ``last``
        (at most ``interval``)."""
        if last is None:
            return 0.0
        return min(max(0.0, last + self.interval - self._clock()), self.interval)

    @staticmethod
    def _no_turn_for(waited: float) -> NoTurn | None:
        """NoTurn when a wait of ``waited`` seconds for the pace does not fit
        in what the lookup has left (see ``lookup_budget``), else None."""
        allowed = lookup_budget.remaining()
        if allowed is not None and waited >= allowed:
            return NoTurn(f"the lookup has {allowed:.1f} s left, the turn comes in {waited:.1f} s")
        return None

    def _take_turn(self, last: float | None, write: Callable[[float], None]) -> float:
        """Wait until ``interval`` seconds after the request at ``last`` (at
        most ``interval`` seconds), then ``write`` the time of this one. A
        time that cannot be written makes the turn file unusable for a while.

        Raises:
            NoTurn: That wait does not fit in what the lookup has left (see
                ``lookup_budget``): nothing is waited for or written.
        """
        waited = self._pace(last)
        no_turn = self._no_turn_for(waited)
        if no_turn is not None:
            raise no_turn
        if waited > 0:
            self._sleep(waited)
        now = self._clock()
        self._local_last = now
        try:
            write(now)
        except OSError as e:
            self._file_unusable(e)
        return waited

    def _report(self, error: Exception) -> None:
        if self._reported:
            return
        self._reported = True
        why = "it is in use for too long" if isinstance(error, LockTimeout) else f"{error}"
        print(f"{ULTRASINGER_HEAD} {gold_highlighted('Warning:')} the requests to the song database cannot be "
              f"spaced out with other UltraSinger processes ({why}) - this process keeps its own pace")


# The record of the turn file: the time of the last request, ended by a line
# break. Without the line break it is no record (a write that broke off).
_RECORD_END = b"\n"


def _read_time(fd: int) -> float | None:
    """The time in the turn file, or None when it holds none (also half a
    record, or one of an older form)."""
    os.lseek(fd, 0, os.SEEK_SET)
    data = os.read(fd, 64)
    if not data.endswith(_RECORD_END) or data.count(_RECORD_END) != 1:
        return None
    try:
        value = float(data[:-len(_RECORD_END)].decode("ascii"))
    except (UnicodeDecodeError, ValueError):
        return None
    return value if value == value and value not in (float("inf"), float("-inf")) else None


def _later(a: float | None, b: float | None) -> float | None:
    """The later of two request times, either of which may be unknown."""
    return b if a is None else a if b is None else max(a, b)


def _write_time(fd: int, now: float) -> None:
    """Write the record of the time ``now`` (see _RECORD_END), all of it.

    Raises:
        OSError: It could not be written whole.
    """
    record = f"{now:.6f}".encode("ascii") + _RECORD_END
    os.lseek(fd, 0, os.SEEK_SET)
    os.ftruncate(fd, 0)
    written = 0
    while written < len(record):
        count = os.write(fd, record[written:])
        if count <= 0:
            raise OSError(f"the turn file took {written} of {len(record)} bytes")
        written += count


def _turn_file() -> Path:
    return settings_dir() / TURN_FILE_NAME


# The turns of all requests to the song database and its cover archive
song_database = SharedRateLimit(_turn_file)


def wait_for_turn(lock_wait: float | None = None) -> float:
    """Wait for the turn of the next request to the song database or its
    cover archive (see ``SharedRateLimit``, also for ``lock_wait``); the
    seconds waited."""
    return song_database.wait(lock_wait)
