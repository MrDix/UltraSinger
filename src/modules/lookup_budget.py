"""The time that a lookup of this thread may still take, for every wait in it.

A quick lookup (``find_song(quick=True)``) must end within seconds: the wait
for a turn of a request (see ``song_database_limit``), the pause before it,
the pause before a request is tried again, each try that the client library
makes, and the wait for the file of remembered song names all ask
``remaining()`` and stop when the time is up. A full lookup (a conversion)
opens no deadline: ``remaining()`` is None for it, and its waits keep their
own limits.

A deadline is opened with ``deadline(seconds)`` around the whole lookup. An
inner one (the song database search within the lookup of a video) never
lengthens an outer one.
"""

import threading
import time
from contextlib import contextmanager
from typing import Callable, Iterator, Optional

_current = threading.local()


class Deadline:
    """The end of the time of a lookup, by the clock ``monotonic``."""

    def __init__(self, seconds: float, monotonic: Callable[[], float] = time.monotonic):
        self._monotonic = monotonic
        self.end = monotonic() + seconds

    def remaining(self) -> float:
        """Seconds left, 0 when the time is up."""
        return max(0.0, self.end - self._monotonic())


@contextmanager
def deadline(seconds: Optional[float],
             monotonic: Callable[[], float] = time.monotonic) -> Iterator[Optional[Deadline]]:
    """Within it, the lookups of this thread end ``seconds`` from now (by the
    clock ``monotonic``); None opens none. An outer deadline that ends
    earlier stays."""
    outer = getattr(_current, "deadline", None)
    if seconds is None:
        yield outer
        return
    inner = Deadline(seconds, monotonic)
    if outer is not None and outer.remaining() <= inner.remaining():
        inner = outer
    _current.deadline = inner
    try:
        yield inner
    finally:
        _current.deadline = outer


def remaining() -> Optional[float]:
    """Seconds the current lookup of this thread may still take: None
    without a deadline, 0 when its time is up."""
    current = getattr(_current, "deadline", None)
    return None if current is None else current.remaining()
