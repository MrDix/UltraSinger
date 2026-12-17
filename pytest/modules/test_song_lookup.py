"""Test the song lookup of a video: once at a time, and not again within a day."""

import importlib
import io
import threading
import time
from contextlib import redirect_stdout
from dataclasses import replace
from unittest.mock import patch

import pytest

# (the copies of the modules that song_lookup itself uses)
song_lookup = importlib.import_module("modules.song_lookup")
song_name_memory = importlib.import_module("modules.song_name_memory")
SongInfo = importlib.import_module("modules.musicbrainz_client").SongInfo

VIDEO = "Site:vid1"
FOUND = SongInfo(title="Song Title", artist="Artist", year="1999", genres="pop,", found=True, complete=True,
                 cover_releases=["release-1", "release-2"])


class Search:
    """Stands in for search_musicbrainz: answers with ``songs`` in turn, and records its calls."""

    def __init__(self, *songs):
        self.songs = list(songs)
        self.calls = []

    def __call__(self, title, artist, **kwargs):
        self.calls.append((title, artist, kwargs))
        on_name = kwargs.get("on_name")
        song = replace(self.songs.pop(0))
        if on_name is not None and song.found:
            on_name(replace(song))
        return song


def look_up(search, **kwargs):
    with redirect_stdout(io.StringIO()) as out:
        song = song_lookup.look_up(VIDEO, "Song Title", "Artist", 215.4, search=search, **kwargs)
    return song, out.getvalue()


@pytest.fixture
def covers():
    with patch.object(song_lookup, "cover_of", return_value=(b"jpeg", "https://covers/1")) as cover_of:
        yield cover_of


def test_a_complete_lookup_is_not_made_again_within_a_day(covers):
    search = Search(FOUND)
    first, _ = look_up(search)
    assert (first.artist, first.year, first.found) == ("Artist", "1999", True)

    names = []
    second, out = look_up(search, on_name=names.append)
    assert len(search.calls) == 1  # (the song database was asked once)
    assert (second.artist, second.title, second.year, second.genres) == ("Artist", "Song Title", "1999", "pop,")
    assert second.found and second.complete
    # The cover comes from the cover archive, by the releases the lookup named
    covers.assert_called_once_with(["release-1", "release-2"], False)
    assert (second.cover_image_data, second.cover_url) == (b"jpeg", "https://covers/1")
    assert [name.title for name in names] == ["Song Title"]
    assert "looked up 0 min ago" in out


def test_without_images_no_cover_is_asked_for(covers):
    look_up(Search(FOUND))
    song, _ = look_up(Search(), images=False)
    covers.assert_not_called()
    assert song.cover_image_data is None and song.cover_releases == ["release-1", "release-2"]


def test_another_search_of_the_video_is_made(covers):
    search = Search(FOUND, FOUND)
    look_up(search)
    with redirect_stdout(io.StringIO()):
        song_lookup.look_up(VIDEO, "Song Title (Live)", "Artist", 215.4, search=search)
    assert len(search.calls) == 2


def test_the_length_counts_in_whole_seconds(covers):
    search = Search(FOUND, FOUND)
    look_up(search)
    with redirect_stdout(io.StringIO()):
        song_lookup.look_up(VIDEO, "Song Title", "Artist", 215.2, search=search)  # (still 215 s)
        assert len(search.calls) == 1
        song_lookup.look_up(VIDEO, "Song Title", "Artist", 230, search=search)
    assert len(search.calls) == 2


def test_after_a_day_it_is_asked_again_and_waits_a_minute_only(covers):
    search = Search(FOUND, replace(FOUND, found=False, complete=False, unanswered=True, year=None))
    look_up(search)
    later = time.time() + song_name_memory.FRESH_SECONDS + 1
    with patch.object(song_name_memory.time, "time", return_value=later):
        song, out = look_up(search)
    assert len(search.calls) == 2
    assert search.calls[1][2]["fallback"] is True  # (a name to fall back on: see FALLBACK_SERVER_ERROR_SECONDS)
    # The song database did not answer: the name found before stands in
    assert (song.artist, song.year, song.unanswered) == ("Artist", "1999", True)
    assert "named as it was found before" in out


def test_an_incomplete_lookup_is_made_again(covers):
    search = Search(replace(FOUND, complete=False), FOUND)
    look_up(search)
    look_up(search)
    assert len(search.calls) == 2
    assert search.calls[1][2]["fallback"] is True  # (found by a full lookup)


def test_without_a_video_the_song_database_is_asked(covers):
    search = Search(FOUND, FOUND)
    for _ in range(2):
        with redirect_stdout(io.StringIO()):
            song_lookup.look_up("", "Song Title", "Artist", 215, search=search)
    assert len(search.calls) == 2


def test_a_lookup_waits_for_that_of_another_process_and_takes_its_answer(covers, monkeypatch):
    """The GUI looks the video up; a conversion of it that starts meanwhile waits, and asks nothing."""
    monkeypatch.setattr(song_lookup, "LOCK_POLL_SECONDS", 0.05)
    started, go_on = threading.Event(), threading.Event()

    def slow(title, artist, **kwargs):
        started.set()
        go_on.wait(5)
        return replace(FOUND)

    gui = threading.Thread(target=song_lookup.look_up, args=(VIDEO, "Song Title", "Artist", 215.4),
                           kwargs={"quiet": True, "images": False, "search": slow})
    gui.start()
    assert started.wait(5)
    search = Search()  # (asked nothing)
    result = {}

    def convert():
        result["song"], result["out"] = look_up(search)
    conversion = threading.Thread(target=convert)
    conversion.start()
    time.sleep(0.3)
    assert conversion.is_alive()  # (waits for the GUI's answer)
    go_on.set()
    gui.join(5)
    conversion.join(5)
    assert search.calls == []
    assert result["song"].year == "1999" and result["song"].cover_image_data == b"jpeg"
    assert "being looked up by another UltraSinger" in result["out"]


def test_a_lookup_that_is_no_longer_needed_stops_waiting(covers, monkeypatch):
    monkeypatch.setattr(song_lookup, "LOCK_POLL_SECONDS", 0.05)
    stopped = threading.Event()
    path = song_lookup._lock_path(VIDEO)
    path.parent.mkdir(parents=True, exist_ok=True)
    holder_ready, release = threading.Event(), threading.Event()

    def hold():
        with song_lookup.locked_file(path, 1):
            holder_ready.set()
            release.wait(5)
    holder = threading.Thread(target=hold)
    holder.start()
    assert holder_ready.wait(5)
    threading.Timer(0.2, stopped.set).start()
    search = Search()
    song, _ = look_up(search, stop=stopped.is_set, quiet=True)
    release.set()
    holder.join(5)
    assert search.calls == []
    assert (song.artist, song.title, song.found, song.unanswered) == ("Artist", "Song Title", False, True)


def test_without_its_lock_the_video_is_still_looked_up(covers, monkeypatch):
    def no_folder(*args, **kwargs):
        raise PermissionError("denied")
    monkeypatch.setattr(song_lookup.Path, "mkdir", no_folder)
    search = Search(FOUND)
    song, out = look_up(search)
    assert len(search.calls) == 1 and song.found
    assert "cannot be kept apart" in out


def test_quiet_reports_nothing(covers):
    look_up(Search(FOUND), quiet=True)
    song, out = look_up(Search(), quiet=True)
    assert out == "" and song.found
    covers.assert_called_once_with(["release-1", "release-2"], True)


def test_a_lock_that_stays_taken_is_waited_for_so_long_only(covers, monkeypatch):
    monkeypatch.setattr(song_lookup, "LOCK_POLL_SECONDS", 0.05)
    monkeypatch.setattr(song_lookup, "LOCK_WAIT_SECONDS", 0.3)
    path = song_lookup._lock_path(VIDEO)
    path.parent.mkdir(parents=True, exist_ok=True)
    holder_ready, release = threading.Event(), threading.Event()

    def hold():
        with song_lookup.locked_file(path, 1):
            holder_ready.set()
            release.wait(5)
    holder = threading.Thread(target=hold)
    holder.start()
    assert holder_ready.wait(5)
    search = Search(FOUND)
    try:
        song, out = look_up(search)
    finally:
        release.set()
        holder.join(5)
    assert len(search.calls) == 1 and song.found
    assert "cannot be kept apart" in out


NOT_FOUND = SongInfo(title="Song Title", artist="Artist")


def test_no_such_song_is_not_asked_for_again_within_a_day(covers):
    search = Search(NOT_FOUND, FOUND)
    first, _ = look_up(search)
    assert (first.found, first.unanswered) == (False, False)
    names = []
    second, out = look_up(search, on_name=names.append)
    assert len(search.calls) == 1
    assert (second.artist, second.title, second.found, second.unanswered) == ("Artist", "Song Title", False, False)
    assert names == []
    covers.assert_not_called()
    assert "found no such song 0 min ago" in out
    # Another search of the video is made
    with redirect_stdout(io.StringIO()):
        song_lookup.look_up(VIDEO, "Song Title (Live)", "Artist", 215.4, search=search)
    assert len(search.calls) == 2


def test_no_such_song_is_asked_for_again_after_a_day(covers):
    search = Search(NOT_FOUND, FOUND)
    look_up(search)
    with patch.object(song_name_memory.time, "time", return_value=time.time() + song_name_memory.FRESH_SECONDS + 1):
        song, _ = look_up(search)
    assert len(search.calls) == 2
    assert song.found


def test_no_such_song_without_an_artist_is_named_as_given(covers):
    search = Search(SongInfo(title="Song Title", artist=song_lookup.UNKNOWN_ARTIST))
    with redirect_stdout(io.StringIO()):
        song_lookup.look_up(VIDEO, "Song Title", None, 215, search=search)
        song = song_lookup.look_up(VIDEO, "Song Title", None, 215, search=search)
    assert len(search.calls) == 1
    assert (song.artist, song.title) == (song_lookup.UNKNOWN_ARTIST, "Song Title")


def test_no_answer_is_no_song_not_found(covers):
    """A song database that did not answer says nothing about the song: it is asked again."""
    search = Search(replace(NOT_FOUND, unanswered=True), NOT_FOUND)
    look_up(search)
    look_up(search)
    assert len(search.calls) == 2


def test_a_stopped_lookup_finds_no_song_not_found(covers):
    """A lookup stopped after its search may not have asked all it asks (the title before a
    dash): nothing is kept."""
    stopped = []

    def search(title, artist, **kwargs):
        stopped.append(True)
        return replace(NOT_FOUND)
    with redirect_stdout(io.StringIO()):
        song_lookup.look_up(VIDEO, "Song Title", "Artist", 215, search=search, stop=lambda: bool(stopped))
    assert song_name_memory.fresh_not_found(VIDEO, song_name_memory.search_query("Artist", "Song Title", 215)) is None


def test_a_quiet_lookup_tells_nothing_of_no_such_song(covers):
    search = Search(NOT_FOUND)
    look_up(search)
    _, out = look_up(search, quiet=True)
    assert out == ""


def test_no_such_song_counts_for_the_same_length_only(covers):
    """Whether a recording of about the length of the audio names the song depends on the
    exact length: another fraction of a second is searched again."""
    search = Search(NOT_FOUND, NOT_FOUND, NOT_FOUND)
    with redirect_stdout(io.StringIO()):
        song_lookup.look_up(VIDEO, "Song Title", "Artist", 215.2, search=search)
        song_lookup.look_up(VIDEO, "Song Title", "Artist", 215.2, search=search)
        assert len(search.calls) == 1
        song_lookup.look_up(VIDEO, "Song Title", "Artist", 215.4, search=search)
        assert len(search.calls) == 2
        song_lookup.look_up(VIDEO, "Song Title", "Artist", None, search=search)
    assert len(search.calls) == 3
    # (each search with its own length: the search of a recording of that length needs it)
    assert [(title, artist, kwargs["duration"]) for title, artist, kwargs in search.calls] == [
        ("Song Title", "Artist", 215.2), ("Song Title", "Artist", 215.4), ("Song Title", "Artist", None)]
