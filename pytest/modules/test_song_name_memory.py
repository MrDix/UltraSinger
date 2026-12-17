"""Test the song names remembered for videos."""

import io
import json
import threading
import time
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from src.modules import song_name_memory
from src.modules.musicbrainz_client import SongInfo


class TestSongNameMemory(unittest.TestCase):

    def setUp(self):
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.folder = Path(folder.name)
        patcher = patch.object(song_name_memory, "settings_dir", lambda: self.folder)
        patcher.start()
        self.addCleanup(patcher.stop)
        self.file = self.folder / song_name_memory.MEMORY_FILE_NAME

    def test_round_trip(self):
        song_name_memory.remember("vid1", SongInfo(title="Song Title", artist="Artist", year="1999",
                                                   genres="Pop,", cover_image_data=b"jpeg", found=True))
        song = song_name_memory.remembered("vid1")
        self.assertEqual((song.artist, song.title, song.year, song.genres), ("Artist", "Song Title", "1999", "Pop,"))
        self.assertIsNone(song.cover_image_data)
        self.assertIsNone(song_name_memory.remembered("other"))
        # No cover in the file
        self.assertNotIn("cover", self.file.read_text(encoding="utf-8"))

    def test_a_corrupt_file_is_no_memory_and_is_replaced(self):
        for content in ("{not json", "[]", '{"videos": []}', '{"videos": {"vid1": {"artist": 3}}}', "\x00\xff"):
            with self.subTest(content=content):
                self.file.write_text(content, encoding="utf-8")
                self.assertIsNone(song_name_memory.remembered("vid1"))
                song_name_memory.remember("vid2", SongInfo(title="Song Title", artist="Artist"))
                data = json.loads(self.file.read_text(encoding="utf-8"))
                self.assertEqual(list(data["videos"]), ["vid2"])

    def test_no_temporary_files_are_left(self):
        song_name_memory.remember("vid1", SongInfo(title="Song Title", artist="Artist"))
        song_name_memory.remember("vid1", SongInfo(title="Other Title", artist="Artist"))
        self.assertEqual(sorted(p.name for p in self.folder.iterdir()),
                         sorted([song_name_memory.MEMORY_FILE_NAME, song_name_memory.LOCK_FILE_NAME]))

    def test_a_lookup_without_a_year_keeps_that_of_the_same_name(self):
        song_name_memory.remember("vid1", SongInfo(title="Song Title", artist="Artist", year="1999", genres="Pop,"))
        song_name_memory.remember("vid1", SongInfo(title="Song Title", artist="Artist"))
        self.assertEqual(song_name_memory.remembered("vid1").year, "1999")
        # Another name: its own year (none)
        song_name_memory.remember("vid1", SongInfo(title="Other Title", artist="Artist"))
        self.assertIsNone(song_name_memory.remembered("vid1").year)

    def test_the_videos_found_last_are_kept(self):
        with patch.object(song_name_memory, "MAX_VIDEOS", 3):
            for number in range(5):
                with patch.object(song_name_memory.time, "time", return_value=1000.0 + number):
                    song_name_memory.remember(f"vid{number}", SongInfo(title="Song Title", artist="Artist"))
        data = json.loads(self.file.read_text(encoding="utf-8"))
        self.assertEqual(sorted(data["videos"]), ["vid2", "vid3", "vid4"])

    def test_a_name_found_again_counts_as_found_last(self):
        """The videos looked up last are kept, not those found first: a name found again
        renews its time (at most once a day)."""
        def remember_at(seconds, video):
            with patch.object(song_name_memory.time, "time", return_value=seconds):
                song_name_memory.remember(video, SongInfo(title="Song Title", artist="Artist"))

        def saved(video):
            return json.loads(self.file.read_text(encoding="utf-8"))["videos"][video]["saved"]
        remember_at(1000.0, "vid1")
        remember_at(1000.0 + 3600, "vid1")
        self.assertEqual(saved("vid1"), 1000.0)  # (not written again within a day)
        remember_at(1000.0 + song_name_memory.REFRESH_SECONDS, "vid1")
        self.assertEqual(saved("vid1"), 1000.0 + song_name_memory.REFRESH_SECONDS)
        with patch.object(song_name_memory, "MAX_VIDEOS", 2):
            remember_at(2000.0, "vid2")
            remember_at(1000.0 + song_name_memory.REFRESH_SECONDS + 1, "vid3")
        self.assertEqual(sorted(json.loads(self.file.read_text(encoding="utf-8"))["videos"]), ["vid1", "vid3"])

    def test_writers_at_the_same_time_lose_nothing(self):
        def write(number):
            song_name_memory.remember(f"vid{number}", SongInfo(title=f"Song Title {number}", artist="Artist"))
        threads = [threading.Thread(target=write, args=(number,)) for number in range(8)]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join()
        data = json.loads(self.file.read_text(encoding="utf-8"))
        self.assertEqual(len(data["videos"]), 8)

    def test_an_unusable_folder_is_reported_once(self):
        not_a_folder = self.folder / "file"
        not_a_folder.write_text("")
        out = io.StringIO()
        with patch.object(song_name_memory, "settings_dir", lambda: not_a_folder), redirect_stdout(out):
            song_name_memory.remember("vid1", SongInfo(title="Song Title", artist="Artist"))
            self.assertIsNone(song_name_memory.remembered("vid1"))
        self.assertLessEqual(out.getvalue().count("cannot be remembered"), 1)


class TestTestIsolation(unittest.TestCase):

    def test_the_settings_folder_of_the_tests_is_used(self):
        """The settings folder of conftest, not the user's."""
        song_name_memory.remember("vid1", SongInfo(title="Song Title", artist="Artist"))
        self.assertNotEqual(song_name_memory.settings_dir(), Path.home() / ".ultrasinger")
        self.assertTrue((song_name_memory.settings_dir() / song_name_memory.MEMORY_FILE_NAME).is_file())


class TestWithMemory(unittest.TestCase):

    def setUp(self):
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        patcher = patch.object(song_name_memory, "settings_dir", lambda: Path(folder.name))
        patcher.start()
        self.addCleanup(patcher.stop)
        self.file = Path(folder.name) / song_name_memory.MEMORY_FILE_NAME

    def test_a_found_name_stands_in_when_the_song_database_does_not_answer(self):
        found = SongInfo(title="Song Title", artist="Artist", year="1999", found=True)
        self.assertIs(song_name_memory.with_memory("vid1", found), found)
        given = SongInfo(title="Artist", artist="Song Title", unanswered=True)
        out = io.StringIO()
        with redirect_stdout(out):
            song = song_name_memory.with_memory("vid1", given)
        self.assertEqual((song.artist, song.title, song.year), ("Artist", "Song Title", "1999"))
        self.assertTrue(song.unanswered)
        self.assertIn("named as it was found before", out.getvalue())

    def test_a_quiet_lookup_reports_nothing(self):
        song_name_memory.with_memory("vid1", SongInfo(title="Song Title", artist="Artist", found=True))
        out = io.StringIO()
        with redirect_stdout(out):
            song = song_name_memory.with_memory("vid1", SongInfo(title="x", artist="y", unanswered=True), quiet=True)
        self.assertEqual((song.artist, song.title), ("Artist", "Song Title"))
        self.assertEqual(out.getvalue(), "")

    def test_no_such_song_is_not_replaced(self):
        """The song database answered that it knows no such song: the name given stays."""
        song_name_memory.with_memory("vid1", SongInfo(title="Song Title", artist="Artist", found=True))
        given = SongInfo(title="Other Title", artist="Other Artist")
        self.assertIs(song_name_memory.with_memory("vid1", given), given)

    def test_whether_a_name_is_remembered(self):
        self.assertFalse(song_name_memory.full_name("vid1"))
        song_name_memory.with_memory("vid1", SongInfo(title="Song Title", artist="Artist", found=True))
        self.assertTrue(song_name_memory.full_name("vid1"))
        self.assertFalse(song_name_memory.full_name("vid2"))
        self.assertFalse(song_name_memory.full_name(""))

    def test_the_name_read_before_the_lookup_stands_in(self):
        """Another process changes the memory during the lookup (it finds another name, or the
        entry is pushed out): the name read before it stands in, with its year."""
        song_name_memory.with_memory("vid1", SongInfo(title="Song Title", artist="Artist", year="1999", found=True))
        before = song_name_memory.full_name("vid1")
        song_name_memory.with_memory("vid1", SongInfo(title="Other Title", artist="Artist", found=True))
        with redirect_stdout(io.StringIO()):
            song = song_name_memory.with_memory("vid1", SongInfo(title="x", artist="y", unanswered=True),
                                                fallback=before)
        self.assertEqual((song.artist, song.title, song.year), ("Artist", "Song Title", "1999"))
        self.assertTrue(song.unanswered)

    def test_a_name_without_the_mark_of_a_full_lookup_does_not_count(self):
        """A name remembered before there was the mark (maybe by the GUI's earlier quick
        lookup, without a year and genres): a conversion still waits for the song database,
        rather than lose them after a minute."""
        self.file.write_text(json.dumps({"version": 1, "videos": {
            "vid1": {"artist": "Artist", "title": "Song Title", "year": None, "genres": None, "saved": time.time()}}}),
            encoding="utf-8")
        self.assertIsNotNone(song_name_memory.remembered("vid1"))
        self.assertFalse(song_name_memory.full_name("vid1"))
        # A lookup that finds it marks it
        song_name_memory.with_memory("vid1", SongInfo(title="Song Title", artist="Artist", year="1999", found=True))
        self.assertEqual(song_name_memory.full_name("vid1").year, "1999")

    def test_nothing_remembered(self):
        given = SongInfo(title="Song Title", artist="Artist", unanswered=True)
        self.assertIs(song_name_memory.with_memory("vid1", given), given)
        self.assertIs(song_name_memory.with_memory("", given), given)



class TestTheBadgesRead(unittest.TestCase):
    """The GUI's badge reads the memory only when it is free at once (``wait`` 0)."""

    def setUp(self):
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.folder = Path(folder.name)
        patcher = patch.object(song_name_memory, "settings_dir", lambda: self.folder)
        patcher.start()
        self.addCleanup(patcher.stop)

    def test_a_free_file_is_read(self):
        song_name_memory.remember("vid1", SongInfo(title="Song Title", artist="Artist"))
        self.assertEqual(song_name_memory.remembered("vid1", wait=0).title, "Song Title")

    def test_a_taken_lock_is_not_waited_for_and_not_reported(self):
        import importlib
        import os
        file_lock = importlib.import_module("modules.file_lock")
        song_name_memory.remember("vid1", SongInfo(title="Song Title", artist="Artist"))
        fd = os.open(self.folder / song_name_memory.LOCK_FILE_NAME, os.O_RDWR | os.O_CREAT)
        self.addCleanup(os.close, fd)
        self.assertTrue(file_lock.try_lock(fd))
        self.addCleanup(file_lock.unlock, fd)
        out = io.StringIO()
        started = time.monotonic()
        with redirect_stdout(out):
            self.assertIsNone(song_name_memory.remembered("vid1", wait=0))
        self.assertLess(time.monotonic() - started, 1)
        self.assertEqual(out.getvalue(), "")


if __name__ == "__main__":
    unittest.main()


class TestCompleteLookups(unittest.TestCase):
    """A complete lookup (see SongInfo.complete) is taken as it is for a day."""

    QUERY = {"artist": "Artist", "title": "Song Title", "duration": 215}

    def setUp(self):
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        patcher = patch.object(song_name_memory, "settings_dir", lambda: Path(folder.name))
        patcher.start()
        self.addCleanup(patcher.stop)

    def _complete(self, **fields):
        song = SongInfo(title="Song Title", artist="Artist", year="1999", genres="pop,", found=True, complete=True,
                        cover_releases=["r1", "r2"])
        for name, value in fields.items():
            setattr(song, name, value)
        return song

    def test_a_complete_lookup_is_fresh_for_a_day(self):
        song_name_memory.remember("vid1", self._complete(), query=self.QUERY)
        song, age = song_name_memory.fresh_lookup("vid1", self.QUERY)
        self.assertEqual((song.artist, song.title, song.year, song.genres), ("Artist", "Song Title", "1999", "pop,"))
        self.assertEqual(song.cover_releases, ["r1", "r2"])
        self.assertTrue(song.found and song.complete)
        self.assertLess(age, 60)
        self.assertIsNone(song_name_memory.fresh_lookup("vid1", dict(self.QUERY, duration=230)))
        self.assertIsNone(song_name_memory.fresh_lookup("vid2", self.QUERY))
        for offset in (song_name_memory.FRESH_SECONDS + 1, -3600):  # (too old; a clock set back)
            with self.subTest(offset=offset), \
                    patch.object(song_name_memory.time, "time", return_value=time.time() + offset):
                self.assertIsNone(song_name_memory.fresh_lookup("vid1", self.QUERY))
        # It counts as found by a full lookup as well
        self.assertEqual(song_name_memory.full_name("vid1").year, "1999")

    def test_an_incomplete_lookup_is_not_fresh(self):
        song_name_memory.remember("vid1", self._complete(complete=False), query=self.QUERY)
        self.assertIsNone(song_name_memory.fresh_lookup("vid1", self.QUERY))
        self.assertIsNotNone(song_name_memory.full_name("vid1"))

    def test_an_incomplete_lookup_of_the_same_name_keeps_the_complete_one(self):
        song_name_memory.remember("vid1", self._complete(), query=self.QUERY)
        song_name_memory.remember("vid1", SongInfo(title="Song Title", artist="Artist", found=True))
        song, _age = song_name_memory.fresh_lookup("vid1", self.QUERY)
        self.assertEqual((song.year, song.cover_releases), ("1999", ["r1", "r2"]))
        # Another name: the complete lookup is gone
        song_name_memory.remember("vid1", SongInfo(title="Other Title", artist="Artist", found=True))
        self.assertIsNone(song_name_memory.fresh_lookup("vid1", self.QUERY))

    def test_a_complete_lookup_without_a_year_has_none(self):
        song_name_memory.remember("vid1", self._complete(), query=self.QUERY)
        song_name_memory.remember("vid1", self._complete(year=None, genres=None), query=self.QUERY)
        song, _age = song_name_memory.fresh_lookup("vid1", self.QUERY)
        self.assertEqual((song.year, song.genres), (None, None))

    def test_the_search_is_kept_in_whole_seconds(self):
        self.assertEqual(song_name_memory.search_query("Artist", "Title", 215.4),
                         {"artist": "Artist", "title": "Title", "duration": 215})
        self.assertEqual(song_name_memory.search_query("", "Title", None),
                         {"artist": None, "title": "Title", "duration": None})

    def test_a_time_ahead_of_the_clock_is_not_fresh(self):
        with patch.object(song_name_memory.time, "time", return_value=time.time() + 3600):
            song_name_memory.remember("vid1", self._complete(), query=self.QUERY)
        self.assertIsNone(song_name_memory.fresh_lookup("vid1", self.QUERY))
        # (a minute ahead is the clock's slack)
        with patch.object(song_name_memory.time, "time", return_value=time.time() + 30):
            song_name_memory.remember("vid2", self._complete(), query=self.QUERY)
        self.assertIsNotNone(song_name_memory.fresh_lookup("vid2", self.QUERY))

    def test_a_name_remembered_before_complete_lookups_is_not_fresh(self):
        song_name_memory.remember("vid1", self._complete(complete=False))
        self.assertIsNone(song_name_memory.fresh_lookup("vid1", self.QUERY))
        self.assertEqual(song_name_memory.full_name("vid1").year, "1999")


class TestNotFound(unittest.TestCase):
    """A search that the song database answered with "no such song" is not made again for a
    day (see fresh_not_found)."""

    QUERY = {"artist": "Artist", "title": "Song Title", "duration": 215}

    def setUp(self):
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.folder = Path(folder.name)
        patcher = patch.object(song_name_memory, "settings_dir", lambda: self.folder)
        patcher.start()
        self.addCleanup(patcher.stop)
        self.file = self.folder / song_name_memory.MEMORY_FILE_NAME

    def test_not_found_is_kept_for_a_day(self):
        self.assertIsNone(song_name_memory.fresh_not_found("vid1", self.QUERY))
        song_name_memory.remember_not_found("vid1", self.QUERY)
        self.assertLess(song_name_memory.fresh_not_found("vid1", self.QUERY), 60)
        # Only for the same search of the same video
        self.assertIsNone(song_name_memory.fresh_not_found("vid1", dict(self.QUERY, title="Other Title")))
        self.assertIsNone(song_name_memory.fresh_not_found("vid2", self.QUERY))
        self.assertIsNone(song_name_memory.fresh_not_found("", self.QUERY))
        for offset in (song_name_memory.FRESH_SECONDS + 1, -3600):  # (too old; a clock set back)
            with self.subTest(offset=offset), \
                    patch.object(song_name_memory.time, "time", return_value=time.time() + offset):
                self.assertIsNone(song_name_memory.fresh_not_found("vid1", self.QUERY))

    def test_it_is_no_name(self):
        song_name_memory.remember_not_found("vid1", self.QUERY)
        self.assertIsNone(song_name_memory.remembered("vid1"))
        self.assertIsNone(song_name_memory.full_name("vid1"))
        self.assertIsNone(song_name_memory.fresh_lookup("vid1", self.QUERY))

    def test_a_name_found_later_replaces_it(self):
        song_name_memory.remember_not_found("vid1", self.QUERY)
        song_name_memory.remember("vid1", SongInfo(title="Song Title", artist="Artist", found=True))
        self.assertIsNone(song_name_memory.fresh_not_found("vid1", self.QUERY))
        self.assertEqual(json.loads(self.file.read_text(encoding="utf-8"))["not_found"], {})

    def test_a_name_found_before_is_kept(self):
        """The name of an earlier search of the video stays (it stands in when the song
        database does not answer a later search)."""
        song_name_memory.remember("vid1", SongInfo(title="Song Title", artist="Artist", found=True))
        song_name_memory.remember_not_found("vid1", dict(self.QUERY, title="Other Title"))
        self.assertEqual(song_name_memory.full_name("vid1").title, "Song Title")

    def test_old_ones_are_not_kept(self):
        now = time.time()
        with patch.object(song_name_memory.time, "time", return_value=now - song_name_memory.FRESH_SECONDS - 1):
            song_name_memory.remember_not_found("old", self.QUERY)
        song_name_memory.remember_not_found("new", self.QUERY)
        self.assertEqual(list(json.loads(self.file.read_text(encoding="utf-8"))["not_found"]), ["new"])
        # Also when a name is written
        with patch.object(song_name_memory.time, "time", return_value=now + song_name_memory.FRESH_SECONDS + 1):
            song_name_memory.remember("vid1", SongInfo(title="Song Title", artist="Artist", found=True))
        self.assertEqual(json.loads(self.file.read_text(encoding="utf-8"))["not_found"], {})

    def test_at_most_the_latest(self):
        now = time.time()
        with patch.object(song_name_memory, "MAX_VIDEOS", 2):
            for number in range(4):
                with patch.object(song_name_memory.time, "time", return_value=now + number):
                    song_name_memory.remember_not_found(f"vid{number}", self.QUERY)
        self.assertEqual(sorted(json.loads(self.file.read_text(encoding="utf-8"))["not_found"]), ["vid2", "vid3"])

    def test_a_file_of_an_older_version_has_none(self):
        song_name_memory.remember("vid1", SongInfo(title="Song Title", artist="Artist", found=True))
        data = json.loads(self.file.read_text(encoding="utf-8"))
        del data["not_found"]
        self.file.write_text(json.dumps(data), encoding="utf-8")
        self.assertIsNone(song_name_memory.fresh_not_found("vid1", self.QUERY))
        song_name_memory.remember_not_found("vid1", self.QUERY)
        self.assertIsNotNone(song_name_memory.fresh_not_found("vid1", self.QUERY))
        self.assertEqual(song_name_memory.remembered("vid1").title, "Song Title")

    def test_bad_records_are_none(self):
        for record in ("x", {"query": self.QUERY}, {"query": self.QUERY, "checked": "yesterday"},
                       {"query": self.QUERY, "checked": True}, {"query": self.QUERY, "checked": 10 ** 400}):
            with self.subTest(record=record):
                self.file.write_text(json.dumps({"version": 1, "videos": {}, "not_found": {"vid1": record}}),
                                     encoding="utf-8")
                self.assertIsNone(song_name_memory.fresh_not_found("vid1", self.QUERY))

    def test_a_memory_that_cannot_be_written_is_reported_once(self):
        out = io.StringIO()
        with patch.object(song_name_memory, "_write", side_effect=OSError("disk full")), \
                patch.object(song_name_memory, "_reported", False), redirect_stdout(out):
            song_name_memory.remember_not_found("vid1", self.QUERY)
            song_name_memory.remember_not_found("vid2", self.QUERY)
        self.assertEqual(out.getvalue().count("cannot be remembered"), 1)


class TestAnUnreadableFile(unittest.TestCase):
    """A file that is there but cannot be read is left alone: what it holds is not known."""

    QUERY = {"artist": "Artist", "title": "Song Title", "duration": 215}

    def setUp(self):
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.folder = Path(folder.name)
        patcher = patch.object(song_name_memory, "settings_dir", lambda: self.folder)
        patcher.start()
        self.addCleanup(patcher.stop)
        self.file = self.folder / song_name_memory.MEMORY_FILE_NAME

    def test_it_is_not_replaced(self):
        song_name_memory.remember("vid1", SongInfo(title="Song Title", artist="Artist", found=True))
        before = self.file.read_bytes()
        out = io.StringIO()
        with patch.object(song_name_memory, "open", side_effect=PermissionError("denied"), create=True), \
                patch.object(song_name_memory, "_reported", False), redirect_stdout(out):
            song_name_memory.remember_not_found("vid2", self.QUERY)
            song_name_memory.remember("vid3", SongInfo(title="Other Title", artist="Artist", found=True))
            self.assertIsNone(song_name_memory.remembered("vid1"))
            self.assertIsNone(song_name_memory.fresh_not_found("vid2", self.QUERY))
        self.assertEqual(self.file.read_bytes(), before)
        self.assertEqual(out.getvalue().count("cannot be remembered"), 1)
        # Readable again: all is there as before
        self.assertEqual(song_name_memory.remembered("vid1").title, "Song Title")

    def test_a_missing_file_is_an_empty_memory(self):
        song_name_memory.remember_not_found("vid1", self.QUERY)
        self.assertIsNotNone(song_name_memory.fresh_not_found("vid1", self.QUERY))
