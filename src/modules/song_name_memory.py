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
A search that the song database answered with "no such song" is not made
again for FRESH_SECONDS either (see ``fresh_not_found``): the song database
grows, so it is asked again after that.

The GUI and the conversions may write the file at the same time: it is read
and written under a lock that all UltraSinger processes share (see
``file_lock``), and written to a new file that then replaces the old one, so
that no process ever reads half a file. A file whose content is no memory
(not of this form) is replaced by the next name found; a file that is there
but cannot be read at all is left alone (nothing is remembered meanwhile).
"""

import json
import os
import tempfile
import time
from dataclasses import replace
from pathlib import Path
from typing import Optional

from modules.console_colors import ULTRASINGER_HEAD, blue_highlighted, gold_highlighted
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
# A complete lookup of a video, or one that found no song, is taken as it is
# for this long (see fresh_lookup and fresh_not_found)
FRESH_SECONDS = 24 * 3600
# Seconds a time of a lookup may lie in the future (a clock set back a
# little) and still count
CLOCK_SLACK_SECONDS = 60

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


def _read(path: Path) -> tuple[dict, dict]:
    """The remembered names by video id, and the searches that found no
    song by video id (see ``remember_not_found``); none when the file is
    missing or its content is no memory (it is then replaced by the next
    write).

    Raises:
        OSError: The file is there but cannot be read (its permissions, a
            disk error): it is not replaced, since what it holds is not known.
    """
    try:
        with open(path, encoding="utf-8") as f:
            data = json.load(f)
    except FileNotFoundError:
        return {}, {}
    except ValueError:
        return {}, {}
    if not isinstance(data, dict):
        return {}, {}
    videos = data.get("videos")
    not_found = data.get("not_found")
    videos = {key: value for key, value in videos.items()
              if isinstance(key, str) and isinstance(value, dict)
              and isinstance(value.get("artist"), str) and isinstance(value.get("title"), str)} \
        if isinstance(videos, dict) else {}
    not_found = {key: value for key, value in not_found.items()
                 if isinstance(key, str) and isinstance(value, dict)} \
        if isinstance(not_found, dict) else {}
    return videos, not_found


def _age(entry: dict, now: float) -> Optional[float]:
    """Seconds since the lookup of ``entry`` (its "checked" time), when that
    is less than FRESH_SECONDS; else None (too old, none, or of a clock that
    was set back)."""
    checked = entry.get("checked")
    if not isinstance(checked, (int, float)) or isinstance(checked, bool):
        return None
    try:
        age = now - checked
    except OverflowError:  # (a number too large for the clock)
        return None
    return max(0.0, age) if -CLOCK_SLACK_SECONDS < age < FRESH_SECONDS else None


def _fresh(not_found: dict, now: float) -> dict:
    """The searches that found no song less than FRESH_SECONDS ago, at most
    MAX_VIDEOS of them, the latest: older ones are asked again anyway, and
    are not kept."""
    fresh = {key: value for key, value in not_found.items() if _age(value, now) is not None}
    if len(fresh) > MAX_VIDEOS:
        newest = sorted(fresh, key=lambda key: fresh[key]["checked"], reverse=True)[:MAX_VIDEOS]
        fresh = {key: fresh[key] for key in newest}
    return fresh


def _write(path: Path, videos: dict, not_found: dict) -> None:
    """Write the names and the searches that found no song to a new file
    that then replaces ``path``."""
    fd, temporary = tempfile.mkstemp(prefix=path.name + ".", suffix=".tmp", dir=path.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            json.dump({"version": 1, "videos": videos, "not_found": not_found}, f, ensure_ascii=False,
                      indent=1)
            f.flush()
            os.fsync(f.fileno())
        os.replace(temporary, path)
    except BaseException:
        try:
            os.remove(temporary)
        except OSError:
            pass
        raise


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


def remember(video_id: str, song: SongInfo, query: Optional[dict] = None) -> None:
    """Remember the name of the song found for the video ``video_id`` (see
    ``video_key``), with the mark that a full lookup found it (see
    ``full_name``; entries from before that mark have none). A year or
    genres that the earlier lookup of the same song found and this one did
    not are kept. A complete lookup (see ``SongInfo.complete``) with its
    search ``query`` (see ``search_query``) is remembered as such, with its
    time (see ``fresh_lookup``); what an incomplete one finds keeps that of
    an earlier complete lookup of the same name. A search of the video that
    found no song before (see ``remember_not_found``) is forgotten. The time
    it was found is renewed at most once in REFRESH_SECONDS when nothing
    else changes (the file is not written for every lookup)."""
    if not video_id or not song.artist or not song.title:
        return
    try:
        path, lock = _paths()
        with locked_file(lock, LOCK_WAIT_SECONDS):
            videos, not_found = _read(path)
            entry = {field: getattr(song, field) for field in _FIELDS}
            before = videos.get(video_id) or {}
            now = time.time()
            if song.complete and query is not None:
                # (all asked anew: a year or genres that it did not find are none)
                entry.update(query=query, covers=list(song.cover_releases or []), checked=now)
            elif (before.get("artist"), before.get("title")) == (song.artist, song.title):
                for field in ("year", "genres"):
                    entry[field] = entry[field] or before.get(field)
                entry.update({field: before[field] for field in _COMPLETE_FIELDS if field in before})
            entry["full"] = True
            if (all(entry.get(field) == before.get(field) for field in (*_FIELDS, "full", *_COMPLETE_FIELDS))
                    and now - _saved(before) < REFRESH_SECONDS and video_id not in not_found):
                return  # (nothing new: not written)
            entry["saved"] = now
            videos[video_id] = entry
            if len(videos) > MAX_VIDEOS:
                newest = sorted(videos, key=lambda key: _saved(videos[key]), reverse=True)[:MAX_VIDEOS]
                videos = {key: videos[key] for key in newest}
            not_found.pop(video_id, None)
            _write(path, videos, _fresh(not_found, now))
    except OSError as e:  # the settings folder or the files in it cannot be used
        _report(e)


def remember_not_found(video_id: str, query: dict) -> None:
    """Remember that the song database answered the search ``query`` (see
    ``search_query``; ``song_lookup`` adds the exact length) for the video ``video_id`` with "no such song", and
    when (see ``fresh_not_found``). Only an answer counts: a song database
    that did not answer, or a lookup that was stopped, found nothing, but
    not that there is no such song."""
    if not video_id:
        return
    try:
        path, lock = _paths()
        with locked_file(lock, LOCK_WAIT_SECONDS):
            videos, not_found = _read(path)
            now = time.time()
            not_found[video_id] = {"query": query, "checked": now}
            _write(path, videos, _fresh(not_found, now))
    except OSError as e:  # the settings folder or the files in it cannot be used
        _report(e)


def _saved(entry: dict) -> float:
    saved = entry.get("saved")
    return saved if isinstance(saved, (int, float)) else 0.0


def _entries(video_id: str, wait: float = LOCK_WAIT_SECONDS) -> tuple[Optional[dict], Optional[dict]]:
    """What is remembered for the video ``video_id``: its name, and its
    search that found no song (see ``remember_not_found``); each None when
    there is none. The lock of the file is waited for ``wait`` seconds
    (0: only when it is free at once; a lock that is not is no failure, and
    is not reported)."""
    if not video_id:
        return None, None
    try:
        path, lock = _paths()
        with locked_file(lock, wait):
            videos, not_found = _read(path)
            return videos.get(video_id), not_found.get(video_id)
    except LockTimeout as e:
        if wait > 0:
            _report(e)
        return None, None
    except OSError as e:
        _report(e)
        return None, None


def _entry(video_id: str, wait: float = LOCK_WAIT_SECONDS) -> Optional[dict]:
    """What is remembered for the video ``video_id``, or None (see
    ``_entries``)."""
    return _entries(video_id, wait)[0]


def remembered(video_id: str, wait: float = LOCK_WAIT_SECONDS) -> Optional[SongInfo]:
    """The song name remembered for the video ``video_id``, or None (see
    ``_entries``: ``wait`` 0 reads the file only when it is free at once,
    as the GUI's badge does)."""
    return _song(_entry(video_id, wait))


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
    take its place). A name without the mark of a full lookup (remembered
    before there was one, maybe without a year and genres) does not count."""
    entry = _entry(video_id)
    return _song(entry) if entry is not None and entry.get("full") is True else None


def fresh_lookup(video_id: str, query: dict) -> Optional[tuple[SongInfo, float]]:
    """The song that a complete lookup of the video ``video_id`` found less
    than FRESH_SECONDS ago with the same search ``query`` (see
    ``search_query``), and how many seconds ago; or None. It is taken as it
    is (with the releases to ask for its cover), and the song database is
    not asked again. (A song found is the video's, whatever fraction of a
    second its length has: a search with another fraction finds the same
    song or none, and none would only name it as given.)"""
    entry = _entry(video_id)
    if entry is None or entry.get("full") is not True or entry.get("query") != query:
        return None
    age = _age(entry, time.time())
    if age is None:
        return None  # (too old, or of a clock that was set back)
    covers = entry.get("covers")
    return replace(_song(entry), found=True, complete=True,
                   cover_releases=[c for c in covers if isinstance(c, str)] if isinstance(covers, list) else []), \
        age


def fresh_not_found(video_id: str, query: dict) -> Optional[float]:
    """How many seconds ago the song database answered the same search
    ``query`` (see ``remember_not_found``) for the video ``video_id`` with "no such
    song", when that is less than FRESH_SECONDS ago; else None. The song
    database is not asked again: the song is named as given."""
    entry = _entries(video_id)[1]
    if entry is None or entry.get("query") != query:
        return None
    return _age(entry, time.time())


def with_memory(video_id: str, song: SongInfo, fallback: Optional[SongInfo] = None,
                query: Optional[dict] = None, quiet: bool = False) -> SongInfo:
    """The song of a lookup for the video ``video_id``: a name that the
    song database gave is remembered; when it did not answer, the name
    remembered for the video stands in for "named as given": ``fallback``,
    the name read before the lookup (see ``full_name``), else the one
    remembered now. ``query`` is the search of the lookup (see
    ``remember``); ``quiet`` reports nothing."""
    if not video_id:
        return song
    if song.found:
        remember(video_id, song, query=query)
        return song
    if not song.unanswered:
        return song  # (the song database answered: no such song)
    known = fallback if fallback is not None else remembered(video_id)
    if known is None:
        return song
    if not quiet:
        print(f"{ULTRASINGER_HEAD} The song database did not answer - instead of the name as given, the video is "
              f"named as it was found before: {blue_highlighted(f'{known.artist} - {known.title}')}")
    # (the song database still did not answer: not "found", and not remembered again)
    return replace(known, unanswered=True)
