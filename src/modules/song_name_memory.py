"""The song names found for videos, remembered for when the song database
does not answer.

The same video converted twice could get two names: once the song database
named the song, the next time it did not answer, and the song was named after
the video title ("Title - Artist" read as artist "Title"). A name found for a
video is kept in a small file in the settings folder (~/.ultrasinger), by the
video's site and id (see ``video_key``); a later lookup of the same video
that gets no answer takes it. A lookup that asked all it asks for a song
(see ``SongInfo.complete``) is not made again for FRESH_SECONDS: the song
database is asked once a day at most for the same video and the same search
(see ``fresh_lookup``), also by the GUI and a later conversion of the video.

The GUI and the conversions may write the file at the same time: it is read
and written under a lock that all UltraSinger processes share (see
``file_lock``), and written to a new file that then replaces the old one, so
that no process ever reads half a file. A file that cannot be read is no
memory, and the next name found replaces it.
"""

import json
import os
import tempfile
import time
from dataclasses import replace
from pathlib import Path
from typing import Optional

from modules.console_colors import ULTRASINGER_HEAD, blue_highlighted, gold_highlighted
from modules import lookup_budget
from modules.file_lock import LockTimeout, locked_file
from modules.musicbrainz_client import SongInfo
from modules.song_database_limit import settings_dir

# The file of the names in the settings folder, and the lock file beside it
MEMORY_FILE_NAME = "song_names.json"
LOCK_FILE_NAME = "song_names.json.lock"
# Seconds a process waits for another one to read or write the file
LOCK_WAIT_SECONDS = 10.0
# At most this many videos are remembered, those found last
MAX_VIDEOS = 5000
# A name found again counts as found anew (for MAX_VIDEOS) once its time is this old
REFRESH_SECONDS = 24 * 3600
# What is kept of a name (no cover: it is large; the releases to ask for it are
# kept, see SongInfo.cover_releases)
_FIELDS = ("artist", "title", "year", "genres")
# What a complete lookup adds: the search it made ("query": artist, title and
# length as asked), the releases to ask for the cover ("covers") and when it
# was made ("checked")
_COMPLETE_FIELDS = ("query", "covers", "checked")
# A complete lookup of a video is taken as it is for this long (see fresh_lookup)
FRESH_SECONDS = 24 * 3600

_reported = False


def video_key(info: dict) -> str:
    """The key of a video in the memory, from its yt-dlp ``info``: its site
    and its id ("Site:id"), so that the ids of two sites cannot meet; its id
    alone when the site is not known; "" without an id. (Keys of an older
    form are simply never asked for.)"""
    video_id = str(info.get("id") or "").strip()
    if not video_id:
        return ""
    site = str(info.get("extractor_key") or info.get("ie_key") or "").strip()
    return f"{site}:{video_id}" if site else video_id


def _paths() -> tuple[Path, Path]:
    folder = settings_dir()
    return folder / MEMORY_FILE_NAME, folder / LOCK_FILE_NAME


def _read(path: Path) -> dict:
    """The remembered names by video id; none when the file is missing or
    cannot be read."""
    try:
        with open(path, encoding="utf-8") as f:
            data = json.load(f)
    except (OSError, ValueError):
        return {}
    videos = data.get("videos") if isinstance(data, dict) else None
    if not isinstance(videos, dict):
        return {}
    return {key: value for key, value in videos.items()
            if isinstance(key, str) and isinstance(value, dict)
            and isinstance(value.get("artist"), str) and isinstance(value.get("title"), str)}


def _write(path: Path, videos: dict) -> None:
    """Write the names to a new file that then replaces ``path``."""
    fd, temporary = tempfile.mkstemp(prefix=path.name + ".", suffix=".tmp", dir=path.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            json.dump({"version": 1, "videos": videos}, f, ensure_ascii=False, indent=1)
            f.flush()
            os.fsync(f.fileno())
        os.replace(temporary, path)
    except BaseException:
        try:
            os.remove(temporary)
        except OSError:
            pass
        raise


def _lock_wait() -> Optional[float]:
    """Seconds to wait for the lock of the file: LOCK_WAIT_SECONDS, within a
    lookup with a deadline (the GUI's quick lookup, see lookup_budget) no
    longer than it has left; None when its time is up (the file is left
    alone)."""
    left = lookup_budget.remaining()
    if left is None:
        return LOCK_WAIT_SECONDS
    return min(LOCK_WAIT_SECONDS, left) if left > 0 else None


def _out_of_time() -> bool:
    """Whether a quick lookup's time is up (see lookup_budget): it writes no
    name any more."""
    return lookup_budget.remaining() == 0


def _failed(error: OSError) -> None:
    """A read or write of the file that failed: reported, unless only the
    time of a quick lookup ran out while it waited for the lock."""
    if isinstance(error, LockTimeout) and lookup_budget.remaining() is not None:
        return
    _report(error)


def _report(error: Exception) -> None:
    global _reported
    if not _reported:
        _reported = True
        print(f"{ULTRASINGER_HEAD} {gold_highlighted('Warning:')} the song names found for videos cannot be "
              f"remembered ({error})")


def search_query(artist: Optional[str], title: str, duration: Optional[float]) -> dict:
    """The search of a lookup, as remembered (see fresh_lookup): the artist
    and the title asked for, and the length in whole seconds."""
    return {"artist": artist or None, "title": title,
            "duration": int(round(duration)) if duration else None}


def remember(video_id: str, song: SongInfo, full: bool = False, query: Optional[dict] = None) -> None:
    """Remember the name of the song found for the video ``video_id`` (see
    ``video_key``). A year or genres that the earlier lookup of the same
    song found and this one did not (the GUI's quick lookup asks for
    neither) are kept, and so is the mark that a full lookup (``full``, not
    the GUI's quick one) found the name (see ``full_name``). A complete
    lookup (see ``SongInfo.complete``) with its search ``query`` (see
    ``search_query``) is remembered as such, with its time (see
    ``fresh_lookup``); what an incomplete one finds keeps that of an earlier
    complete lookup of the same name. The time
    it was found is renewed at most once in REFRESH_SECONDS when nothing
    else changes (the file is not written for every lookup). A quick lookup
    writes nothing once its time is up, also when it ran out while waiting
    for the lock or reading."""
    wait = _lock_wait()
    if not video_id or not song.artist or not song.title or wait is None:
        return
    try:
        path, lock = _paths()
        with locked_file(lock, wait):
            if _out_of_time():
                return
            videos = _read(path)
            entry = {field: getattr(song, field) for field in _FIELDS}
            before = videos.get(video_id) or {}
            now = time.time()
            if song.complete and query is not None:
                # (all asked anew: a year or genres that it did not find are none)
                full = True
                entry.update(query=query, covers=list(song.cover_releases or []), checked=now)
            elif (before.get("artist"), before.get("title")) == (song.artist, song.title):
                for field in ("year", "genres"):
                    entry[field] = entry[field] or before.get(field)
                full = full or before.get("full") is True
                entry.update({field: before[field] for field in _COMPLETE_FIELDS if field in before})
            if full:
                entry["full"] = True
            if (all(entry.get(field) == before.get(field) for field in (*_FIELDS, "full", *_COMPLETE_FIELDS))
                    and now - _saved(before) < REFRESH_SECONDS):
                return  # (nothing new: not written)
            entry["saved"] = now
            videos[video_id] = entry
            if len(videos) > MAX_VIDEOS:
                newest = sorted(videos, key=lambda key: _saved(videos[key]), reverse=True)[:MAX_VIDEOS]
                videos = {key: videos[key] for key in newest}
            if _out_of_time():  # (reading took the rest of a quick lookup's time)
                return
            _write(path, videos)
    except OSError as e:  # the settings folder or the files in it cannot be used
        _failed(e)


def _saved(entry: dict) -> float:
    saved = entry.get("saved")
    return saved if isinstance(saved, (int, float)) else 0.0


def _entry(video_id: str) -> Optional[dict]:
    """What is remembered for the video ``video_id``, or None. A quick
    lookup without time left (see _lock_wait) still looks once, when the
    file is free at once: it names a video as a conversion would, also
    after a silent song database used up its time."""
    if not video_id:
        return None
    wait = _lock_wait()
    if wait is None:
        wait = 0.0
    try:
        path, lock = _paths()
        with locked_file(lock, wait):
            return _read(path).get(video_id)
    except OSError as e:
        _failed(e)
        return None


def remembered(video_id: str) -> Optional[SongInfo]:
    """The song name remembered for the video ``video_id``, or None (see
    ``_entry``)."""
    return _song(_entry(video_id))


def _song(entry: Optional[dict]) -> Optional[SongInfo]:
    if entry is None:
        return None

    def text(field):
        value = entry.get(field)
        return value if isinstance(value, str) and value else None
    return SongInfo(title=entry["title"], artist=entry["artist"], year=text("year"), genres=text("genres"))


def full_name(video_id: str) -> Optional[SongInfo]:
    """The name that a full lookup found for the video ``video_id`` before,
    or None: with it, a lookup of the video need not wait long for a busy
    song database (see ``musicbrainz_client.FALLBACK_SERVER_ERROR_SECONDS``),
    and it stands in when the song database does not answer (pass it to
    ``with_memory``: what another process remembers in the meantime does not
    take its place). A name that only the GUI's quick lookup found does not
    count: it has no year and no genres, which the conversion would lose."""
    entry = _entry(video_id)
    return _song(entry) if entry is not None and entry.get("full") is True else None


def fresh_lookup(video_id: str, query: dict) -> Optional[tuple[SongInfo, float]]:
    """The song that a complete lookup of the video ``video_id`` found less
    than FRESH_SECONDS ago with the same search ``query`` (see
    ``search_query``), and how many seconds ago; or None. It is taken as it
    is (with the releases to ask for its cover), and the song database is
    not asked again."""
    entry = _entry(video_id)
    if entry is None or entry.get("full") is not True or entry.get("query") != query:
        return None
    checked = entry.get("checked")
    age = time.time() - checked if isinstance(checked, (int, float)) else None
    if age is None or not -60 < age < FRESH_SECONDS:
        return None  # (too old, or of a clock that was set back)
    covers = entry.get("covers")
    return replace(_song(entry), found=True, complete=True,
                   cover_releases=[c for c in covers if isinstance(c, str)] if isinstance(covers, list) else []), \
        max(0.0, age)


def with_memory(video_id: str, song: SongInfo, quick: bool = False,
                fallback: Optional[SongInfo] = None, query: Optional[dict] = None,
                quiet: bool = False) -> SongInfo:
    """The song of a lookup for the video ``video_id``: a name that the
    song database gave is remembered; when it did not answer, the name
    remembered for the video stands in for "named as given" (``quick``
    reports nothing): ``fallback``, the name read before the lookup (see
    ``full_name``), else the one remembered now. ``query`` is the search of
    the lookup (see ``remember``); ``quiet`` reports nothing either."""
    if not video_id:
        return song
    if song.found:
        remember(video_id, song, full=not quick, query=query)
        return song
    if not song.unanswered:
        return song  # (the song database answered: no such song)
    known = fallback if fallback is not None else remembered(video_id)
    if known is None:
        return song
    if not quick and not quiet:
        print(f"{ULTRASINGER_HEAD} The song database did not answer - instead of the name as given, the video is "
              f"named as it was found before: {blue_highlighted(f'{known.artist} - {known.title}')}")
    # (the song database still did not answer: not "found", and not remembered again)
    return replace(known, unanswered=True)
