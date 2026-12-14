"""Test the song lookups of the browser in the background."""

import threading
import time
from unittest.mock import patch

from src.gui import song_lookups
from src.gui.song_lookups import SongLookup, SongLookups
from src.modules.musicbrainz_client import SongInfo

INFO = {"title": "Artist - Song Title", "id": "vid1", "extractor_key": "Site", "duration": 200}


class FakeFindSong:
    """Stands in for find_song: names the song when ``name`` is set, then waits for ``finish``."""

    def __init__(self):
        self.name = threading.Event()
        self.finish = threading.Event()
        self.calls = []
        self.stopped = None

    def __call__(self, artist, title, video_title, **kwargs):
        self.calls.append(kwargs)
        stop = kwargs["stop"]
        while not self.name.is_set():
            if stop():
                self.stopped = True
                return SongInfo(title=title, artist=artist, unanswered=True)
            time.sleep(0.01)
        kwargs["on_name"](SongInfo(title="Song Title", artist="Artist", found=True))
        self.finish.wait(5)
        self.stopped = stop()
        return SongInfo(title="Song Title", artist="Artist", year="1999", found=True, complete=True)


def _start(find_song):
    lookup = SongLookup("vid1", INFO, 200)
    patcher = patch("modules.Audio.video_platform.find_song", find_song)
    patcher.start()
    lookup.start()
    return lookup, patcher


def test_the_lookup_is_that_of_a_conversion_quiet_and_without_the_image():
    find_song = FakeFindSong()
    lookup, patcher = _start(find_song)
    try:
        find_song.name.set()
        find_song.finish.set()
        lookup._thread.join(5)
    finally:
        patcher.stop()
    kwargs = find_song.calls[0]
    assert (kwargs["quiet"], kwargs["images"], kwargs["duration"], kwargs["video_id"]) == (True, False, 200, "Site:vid1")


def test_the_badge_gets_the_name_while_the_lookup_goes_on():
    find_song = FakeFindSong()
    lookup, patcher = _start(find_song)
    try:
        find_song.name.set()
        song = lookup.name(5)
        assert (song.artist, song.title, song.year) == ("Artist", "Song Title", None)
        assert lookup.is_alive()  # (asks for the year still)
        lookup.leave()  # (the browser shows another video: it goes on, the song is named)
        find_song.finish.set()
        lookup._thread.join(5)
    finally:
        patcher.stop()
    assert find_song.stopped is False
    assert lookup.name(0).year == "1999"


def test_the_badge_waits_a_few_seconds_only():
    find_song = FakeFindSong()
    lookup, patcher = _start(find_song)
    try:
        started = time.monotonic()
        assert lookup.name(0.3) is None
        assert time.monotonic() - started < 2
        assert lookup.is_alive()  # (the lookup goes on)
    finally:
        find_song.name.set()
        find_song.finish.set()
        lookup._thread.join(5)
        patcher.stop()


def test_a_left_video_without_a_name_stops():
    find_song = FakeFindSong()
    lookup, patcher = _start(find_song)
    try:
        lookup.leave()
        lookup._thread.join(5)
    finally:
        patcher.stop()
    assert find_song.stopped is True


def test_a_queued_video_does_not_stop():
    find_song = FakeFindSong()
    lookup, patcher = _start(find_song)
    try:
        lookup.keep()
        lookup.leave()
        time.sleep(0.1)
        assert lookup.is_alive()
        find_song.name.set()
        find_song.finish.set()
        lookup._thread.join(5)
    finally:
        patcher.stop()
    assert find_song.stopped is False


def test_a_failed_lookup_ends_the_wait():
    def broken(*args, **kwargs):
        raise RuntimeError("broken")
    lookup, patcher = _start(broken)
    try:
        assert lookup.name(5) is None
    finally:
        patcher.stop()


class _Lookup:
    """Stands in for SongLookup in SongLookups."""

    def __init__(self, video_id, info, duration):
        self.video_id = video_id
        self.alive = True
        self.left = False
        self.kept = False
        self.started = 0

    def start(self):
        self.started += 1

    def is_alive(self):
        return self.alive

    def leave(self):
        self.left = True

    def come_back(self):
        self.left = False

    def keep(self):
        self.kept = True


def test_a_running_lookup_is_taken_again():
    lookups = SongLookups(start=_Lookup)
    first = lookups.look_up("vid1", INFO, 200)
    assert lookups.look_up("vid1", INFO, 200) is first and first.started == 1
    first.alive = False
    second = lookups.look_up("vid1", INFO, 200)
    assert second is not first and second.started == 1


def test_another_video_leaves_the_lookups_of_the_others():
    lookups = SongLookups(start=_Lookup)
    first = lookups.look_up("vid1", INFO, 200)
    second = lookups.look_up("vid2", INFO, 200)
    lookups.show("vid2")
    assert (first.left, second.left) == (True, False)
    lookups.show("vid1")
    assert (first.left, second.left) == (False, True)
    # (shown again while it runs: it is taken again, and not left)
    first.left = True
    assert lookups.look_up("vid1", INFO, 200) is first and not first.left


def test_a_queued_video_keeps_its_lookup_also_one_that_starts_later():
    lookups = SongLookups(start=_Lookup)
    first = lookups.look_up("vid1", INFO, 200)
    lookups.queued("vid1")
    lookups.queued("vid2")  # (queued before its probe looked the song up)
    second = lookups.look_up("vid2", INFO, 200)
    assert first.kept and second.kept
    assert not lookups.look_up("vid3", INFO, 200).kept


def test_the_wait_ends_when_the_probe_is_cancelled():
    find_song = FakeFindSong()
    lookup, patcher = _start(find_song)
    cancelled = threading.Event()
    threading.Timer(0.2, cancelled.set).start()
    try:
        started = time.monotonic()
        assert lookup.name(10, cancelled=cancelled.is_set) is None
        assert time.monotonic() - started < 5
    finally:
        find_song.name.set()
        find_song.finish.set()
        lookup._thread.join(5)
        patcher.stop()


def test_the_module_has_no_qt():
    # (the lookups run in plain threads: closing the window does not wait for them)
    assert not any(name.startswith("PySide") for name in vars(song_lookups))


def test_the_probe_of_a_video_left_meanwhile_starts_its_lookup_left():
    lookups = SongLookups(start=_Lookup)
    lookups.show("vid2")  # (the browser moved on while the probe of vid1 ran)
    assert lookups.look_up("vid1", INFO, 200).left
    assert not lookups.look_up("vid2", INFO, 200).left


def test_a_lookup_counts_as_running_until_it_ended():
    lookup = SongLookup("vid1", INFO, 200)
    assert lookup.is_alive()  # (not started yet: not pruned)


def test_without_a_name_in_time_the_badge_names_the_song_with_the_marks_of_the_video():
    from unittest.mock import MagicMock
    from src.gui.browser_tab import _FormatProbeWorker

    lookups = MagicMock()
    lookups.look_up.return_value.name.return_value = None  # (no name within the wait)
    worker = _FormatProbeWorker("vid1", song_lookups=lookups)
    info = {"title": "Artist - Song Title (Live)", "id": "vid1", "duration": 200, "description": ""}
    with patch("modules.lrclib_client.find_lyrics", return_value=None) as find_lyrics:
        worker._check_lrclib(info, 200)
    artist, title, _duration = find_lyrics.call_args.args
    assert (artist, title) == ("Artist", "Song Title (Live)")


def test_the_lookup_of_a_video_left_meanwhile_is_left_before_it_starts():
    states = []

    class Recording(_Lookup):
        def start(self):
            states.append(self.left)
    lookups = SongLookups(start=Recording)
    lookups.show("vid2")
    lookups.look_up("vid1", INFO, 200)
    lookups.look_up("vid2", INFO, 200)
    assert states == [True, False]


def test_after_its_wait_the_badge_reads_the_memory_only_when_it_is_free():
    from unittest.mock import MagicMock
    from src.gui.browser_tab import _FormatProbeWorker
    import importlib
    budget = importlib.import_module("modules.lookup_budget")
    seen = []

    def remembered(video_id):
        seen.append(budget.remaining())
        return None
    lookups = MagicMock()
    lookups.look_up.return_value.name.return_value = None
    worker = _FormatProbeWorker("vid1", song_lookups=lookups)
    info = {"title": "Artist - Song Title", "id": "vid1", "duration": 200, "description": ""}
    with patch("modules.song_name_memory.remembered", side_effect=remembered), \
            patch("modules.lrclib_client.find_lyrics", return_value=None):
        worker._check_lrclib(info, 200)
    assert seen == [0]  # (no time left: the lock is tried once, see song_name_memory._entry)
