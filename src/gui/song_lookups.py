"""The song lookups of the videos that the browser shows, in the background.

The lyrics badge of a video names its song as a conversion would. The lookup
behind it (``song_lookup.look_up``) asks the song database for all a
conversion needs (name, year, genres and the releases to ask for the cover),
and what it finds is taken by a conversion of the video within a day (see
``song_name_memory.fresh_lookup``), also when the conversion starts while the
lookup still runs: it waits for its answer.

The badge waits a few seconds for the song's name only (see
``SongLookup.name``); the lookup goes on without it, however long a busy song
database takes, so that what it has asked is never asked again. Only a
lookup that is no longer needed stops before its next request: one of a
video that the browser left, that was not queued, and whose song is not
named yet (once it is, only its year is left to ask).
"""

import logging
import threading
from typing import Callable, Optional

logger = logging.getLogger(__name__)

# Seconds between two looks at whether the badge still waits for a name
_WAIT_STEP_SECONDS = 0.25
# Seconds the badge waits for the song's name (see SongLookup.name)
BADGE_WAIT_SECONDS = 15


class SongLookup:
    """The song lookup of one video, in a thread of its own."""

    def __init__(self, video_id: str, info: dict, duration: Optional[float]):
        self.video_id = video_id
        self._info = info
        self._duration = duration
        self._named = threading.Event()
        self._name = None  # (the song's name, as soon as the song database named it)
        self._song = None  # (what the lookup found, once it ended)
        self._left = False
        self._queued = False
        self._ended = False
        self._thread = threading.Thread(target=self._run, name="song-lookup", daemon=True)

    def start(self) -> None:
        self._thread.start()

    def is_alive(self) -> bool:
        """Whether the lookup has not ended yet (also before it started)."""
        return not self._ended

    def leave(self) -> None:
        """The browser shows another video."""
        self._left = True

    def come_back(self) -> None:
        """The browser shows the video again."""
        self._left = False

    def keep(self) -> None:
        """The video was queued: the lookup ends whatever happens."""
        self._queued = True

    def _stopped(self) -> bool:
        return self._left and not self._queued and self._name is None

    def _on_name(self, song) -> None:
        self._name = song
        self._named.set()

    def _run(self) -> None:
        try:
            from modules.Audio.video_platform import find_song, video_title_from_info
            from modules.song_name_memory import video_key
            artist, title, video_title, _language = video_title_from_info(self._info, verbose=False)
            self._song = find_song(artist, title, video_title, duration=self._duration,
                                   description=self._info.get("description") or "",
                                   video_id=video_key(self._info), quiet=True, images=False,
                                   on_name=self._on_name, stop=self._stopped)
        except Exception:  # (the badge then names the song as given)
            logger.debug("The song lookup of %s failed", self.video_id, exc_info=True)
        finally:
            self._ended = True
            self._named.set()

    def name(self, seconds: float, cancelled: Callable[[], bool] = lambda: False):
        """The song's name, as a conversion names it: waited for up to
        ``seconds`` (less when ``cancelled``). None when the song database
        named it in that time, nor did the lookup end (then the badge names
        the song as given)."""
        waited = 0.0
        while waited < seconds and not cancelled():
            if self._named.wait(min(_WAIT_STEP_SECONDS, seconds - waited)):
                break
            waited += _WAIT_STEP_SECONDS
        # (what the lookup found, once it ended: with the song's year)
        return self._song if self._song is not None else self._name


class SongLookups:
    """The song lookups of the browser, by video id (that of its address)."""

    def __init__(self, start: Callable[[str, dict, Optional[float]], SongLookup] = SongLookup):
        self._lock = threading.Lock()
        self._lookups: dict[str, SongLookup] = {}
        self._queued: set[str] = set()
        # The video the browser shows (None before the first)
        self._shown: Optional[str] = None
        self._new = start

    def look_up(self, video_id: str, info: dict, duration: Optional[float]) -> SongLookup:
        """The lookup of the video ``video_id`` (its yt-dlp ``info`` and the
        length of its audio): the one that still runs, else a new one."""
        with self._lock:
            self._lookups = {key: lookup for key, lookup in self._lookups.items() if lookup.is_alive()}
            lookup = self._lookups.get(video_id)
            new = lookup is None
            if new:
                lookup = self._new(video_id, info, duration)
                if video_id in self._queued:
                    lookup.keep()
            # (the probe of a video that the browser left meanwhile: its lookup is left
            # too, before it can ask anything)
            if self._shown is None or self._shown == video_id:
                lookup.come_back()
            else:
                lookup.leave()
            if new:
                lookup.start()  # (one that cannot start is not kept)
                self._lookups[video_id] = lookup
            return lookup

    def show(self, video_id: str) -> None:
        """The browser shows the video ``video_id`` ("" for a page without
        one): the lookups of the others are left."""
        with self._lock:
            self._shown = video_id
            for key, lookup in self._lookups.items():
                if key == video_id:
                    lookup.come_back()
                else:
                    lookup.leave()

    def queued(self, video_id: str) -> None:
        """The video ``video_id`` was queued: its lookup ends whatever
        happens, also one that starts later."""
        with self._lock:
            self._queued.add(video_id)
            lookup = self._lookups.get(video_id)
            if lookup is not None:
                lookup.keep()
