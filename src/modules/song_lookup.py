"""The song of a video, looked up once: by one UltraSinger process at a time,
and not again within a day.

The GUI looks a video's song up as soon as the video is shown (for its lyrics
badge), and a conversion of the video does so again, maybe at once, maybe
days later. Each lookup asks the song database several times, and a busy
song database answers few of them. So:

- One process at a time looks up the song of a video: a lock per video that
  all UltraSinger processes share (see ``file_lock``). A conversion that
  starts while the GUI still looks the video up waits for its answer, and
  takes it. The system gives the lock back when its holder ends, however it
  ends (the GUI closed): then the next one looks the song up itself.
- What a complete lookup found (see ``SongInfo.complete``) is taken as it is
  for a day (see ``song_name_memory.fresh_lookup``): the song database is not
  asked again, only the cover archive for the cover.
- A search that the song database answered with "no such song" is not made
  again for a day either, for the same length to the millisecond (see
  ``song_name_memory.fresh_not_found``): the song is named as given. After that it is asked again: the song database
  grows.

The locks are a fixed number of small files in the settings folder (see
LOCK_SLOTS), each shared by the videos whose key falls on it: two videos that
share one are looked up one after the other.
"""

import time
import zlib
from contextlib import ExitStack, contextmanager
from dataclasses import replace
from pathlib import Path
from typing import Callable, Iterator, Optional

from modules.console_colors import ULTRASINGER_HEAD, blue_highlighted, gold_highlighted
from modules.file_lock import LockTimeout, locked_file
from modules.musicbrainz_client import (
    FAILED_REQUESTS_SECONDS,
    SERVER_ERROR_SECONDS,
    SongInfo,
    UNKNOWN_ARTIST,
    cover_of,
    search_musicbrainz,
)
from modules.song_database_limit import settings_dir
from modules.song_name_memory import (
    fresh_lookup,
    fresh_not_found,
    full_name,
    remember_not_found,
    search_query,
    with_memory,
)

# The folder of the lock files in the settings folder, and their number
LOCKS_FOLDER = "song_lookups"
LOCK_SLOTS = 256
# Seconds between two looks at whether a lookup that waits for the lock of
# its video is still needed
LOCK_POLL_SECONDS = 1.0
# The longest wait for the lock of a video: longer than another lookup can
# take (its server errors and failed requests, and some room for its cover);
# a holder that takes longer is stuck, or the locks do not work here, and the
# lookup goes on without the lock
LOCK_WAIT_SECONDS = SERVER_ERROR_SECONDS + FAILED_REQUESTS_SECONDS + 300


def _lock_path(video_id: str) -> Path:
    slot = zlib.crc32(video_id.encode("utf-8")) % LOCK_SLOTS
    return settings_dir() / LOCKS_FOLDER / f"{slot:03d}.lock"


@contextmanager
def _video_turn(video_id: str, stop: Optional[Callable[[], bool]], quiet: bool) -> Iterator[Optional[bool]]:
    """Hold the lock of the video ``video_id`` (see the module): yields True
    when it is held, False when the lock cannot be used here (the lookup goes
    on without it; also after LOCK_WAIT_SECONDS), None when the lookup is
    no longer needed (``stop``) while it waited."""
    held: Optional[bool] = None
    stack = ExitStack()
    told = False
    try:
        path = _lock_path(video_id)
        path.parent.mkdir(parents=True, exist_ok=True)
        end = time.monotonic() + LOCK_WAIT_SECONDS
        while not (stop is not None and stop()):
            try:
                stack.enter_context(locked_file(path, min(LOCK_POLL_SECONDS, max(0.0, end - time.monotonic()))))
                held = True
                break
            except LockTimeout:
                if time.monotonic() >= end:
                    raise LockTimeout(f"{path} stayed locked for {LOCK_WAIT_SECONDS / 60:.0f} min")
                if not told and not quiet:
                    told = True
                    print(f"{ULTRASINGER_HEAD} The song of the video is being looked up by another UltraSinger "
                          f"(e.g. the GUI) - waiting for its answer")
    except OSError as e:  # (the settings folder, or no file locks here)
        if not quiet:
            print(f"{ULTRASINGER_HEAD} {gold_highlighted('Warning:')} the song lookups of the video cannot be "
                  f"kept apart ({e})")
        held = False
    with stack:
        yield held


def _ago(seconds: float) -> str:
    minutes = int(seconds // 60)
    return f"{minutes // 60} h {minutes % 60} min" if minutes >= 60 else f"{minutes} min"


def look_up(video_id: str, title: str, artist: Optional[str], duration: Optional[float] = None, *,
            quiet: bool = False, images: bool = True,
            on_name: Optional[Callable[[SongInfo], None]] = None,
            stop: Optional[Callable[[], bool]] = None,
            search: Callable[..., SongInfo] = search_musicbrainz) -> SongInfo:
    """The song of the video ``video_id`` (its key, see
    ``song_name_memory.video_key``; without one, simply the song database's
    answer): ``title`` and ``artist`` as the video names them, ``duration``
    the length of its audio, in seconds (see ``search_musicbrainz``).

    Taken from a complete lookup of the same search less than a day ago (see
    the module), or named as given when the same search found no song less
    than a day ago; else looked up, while no other UltraSinger looks the
    video up; when the song database does not answer, a name found for the
    video before stands in (see ``with_memory``). ``quiet``, ``images``,
    ``on_name`` and ``stop``: see ``search_musicbrainz``, the ``search``
    that is made (its caller's). A lookup that is stopped while it waits for
    another one gets the name as given."""
    if not video_id:
        return search(title, artist, duration=duration, fallback=False, quiet=quiet, images=images,
                      on_name=on_name, stop=stop)
    query = search_query(artist, title, duration)
    with _video_turn(video_id, stop, quiet) as held:
        if held is None:
            return SongInfo(title=title, artist=artist or UNKNOWN_ARTIST, unanswered=True)
        fresh = fresh_lookup(video_id, query)
        if fresh is not None:
            song, age = fresh
            if on_name is not None:
                on_name(replace(song))
            if not quiet:
                print(f"{ULTRASINGER_HEAD} The song was looked up {_ago(age)} ago: "
                      f"{blue_highlighted(f'{song.artist} - {song.title}')} (the song database is not asked "
                      f"again)")
            if images and song.cover_releases:
                image_data, image_url = cover_of(song.cover_releases, quiet)
                song = replace(song, cover_image_data=image_data, cover_url=image_url)
            return song
        # A song not found counts for the same length to the millisecond: whether a
        # recording of about the length of the audio names it (see search_musicbrainz)
        # can depend on its fraction of a second
        missed = dict(query, length=round(duration, 3) if duration else None)
        missing = fresh_not_found(video_id, missed)
        if missing is not None:
            if not quiet:
                print(f"{ULTRASINGER_HEAD} The song database found no such song {_ago(missing)} ago - it is "
                      f"named as given: {blue_highlighted(f'{artist or UNKNOWN_ARTIST} - {title}')} (the "
                      f"song database is asked again after a day)")
            return SongInfo(title=title, artist=artist or UNKNOWN_ARTIST)
        # The name a full lookup found before, read before the lookup: it stands in
        # when there is no answer
        known = full_name(video_id)
        song = search(title, artist, duration=duration, fallback=known is not None, quiet=quiet, images=images,
                      on_name=on_name, stop=stop)
        if not song.found and not song.unanswered and not (stop is not None and stop()):
            # The song database answered: there is no such song (a stopped lookup
            # may not have asked all it asks)
            remember_not_found(video_id, missed)
        return with_memory(video_id, song, fallback=known, query=query, quiet=quiet)
