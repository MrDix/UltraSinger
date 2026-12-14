"""Test the song names remembered for videos."""

import contextlib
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

    def test_a_quick_lookup_keeps_the_year_of_a_full_one(self):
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

    def test_the_quick_lookup_reports_nothing(self):
        song_name_memory.with_memory("vid1", SongInfo(title="Song Title", artist="Artist", found=True))
        out = io.StringIO()
        with redirect_stdout(out):
            song = song_name_memory.with_memory("vid1", SongInfo(title="x", artist="y", unanswered=True), quick=True)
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
        """Another process changes the memory during the lookup (the GUI's badge finds another
        name, or the entry is pushed out): the name read before it stands in, with its year."""
        song_name_memory.with_memory("vid1", SongInfo(title="Song Title", artist="Artist", year="1999", found=True))
        before = song_name_memory.full_name("vid1")
        song_name_memory.with_memory("vid1", SongInfo(title="Other Title", artist="Artist", found=True), quick=True)
        with redirect_stdout(io.StringIO()):
            song = song_name_memory.with_memory("vid1", SongInfo(title="x", artist="y", unanswered=True),
                                                fallback=before)
        self.assertEqual((song.artist, song.title, song.year), ("Artist", "Song Title", "1999"))
        self.assertTrue(song.unanswered)

    def test_a_name_of_the_quick_lookup_alone_does_not_count(self):
        """The GUI's badge finds no year and no genres: a conversion still waits for the song
        database, rather than lose them after a minute."""
        song_name_memory.with_memory("vid1", SongInfo(title="Song Title", artist="Artist", found=True), quick=True)
        self.assertIsNotNone(song_name_memory.remembered("vid1"))
        self.assertFalse(song_name_memory.full_name("vid1"))
        # A full lookup marks it; the badge finding the same name again keeps the mark
        song_name_memory.with_memory("vid1", SongInfo(title="Song Title", artist="Artist", year="1999", found=True))
        song_name_memory.with_memory("vid1", SongInfo(title="Song Title", artist="Artist", found=True), quick=True)
        self.assertTrue(song_name_memory.full_name("vid1"))
        # Another name found by the badge alone does not count
        song_name_memory.with_memory("vid1", SongInfo(title="Other Title", artist="Artist", found=True), quick=True)
        self.assertFalse(song_name_memory.full_name("vid1"))

    def test_nothing_remembered(self):
        given = SongInfo(title="Song Title", artist="Artist", unanswered=True)
        self.assertIs(song_name_memory.with_memory("vid1", given), given)
        self.assertIs(song_name_memory.with_memory("", given), given)



class TestWithinTheQuickLookupsTime(unittest.TestCase):
    """Finding 7: the remembered names of a quick lookup do not wait longer than it has left."""

    def setUp(self):
        import importlib
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.folder = Path(folder.name)
        patcher = patch.object(song_name_memory, "settings_dir", lambda: self.folder)
        patcher.start()
        self.addCleanup(patcher.stop)
        self.budget = importlib.import_module("modules.lookup_budget")

    def test_no_time_left_still_reads_a_free_file_once(self):
        """The song database used up the badge's time: the name remembered by a conversion is
        still taken when the file is free at once, and nothing is written."""
        song_name_memory.remember("vid1", SongInfo(title="Song Title", artist="Artist"))
        now = [0.0]
        with self.budget.deadline(15, monotonic=lambda: now[0]):
            now[0] = 15
            self.assertEqual(song_name_memory.remembered("vid1").title, "Song Title")
            song_name_memory.remember("vid2", SongInfo(title="Song Title", artist="Artist"))
        self.assertIsNone(song_name_memory.remembered("vid2"))

    def test_no_time_left_and_a_taken_lock(self):
        import importlib
        import os
        file_lock = importlib.import_module("modules.file_lock")
        song_name_memory.remember("vid1", SongInfo(title="Song Title", artist="Artist"))
        fd = os.open(self.folder / song_name_memory.LOCK_FILE_NAME, os.O_RDWR | os.O_CREAT)
        self.addCleanup(os.close, fd)
        self.assertTrue(file_lock.try_lock(fd))
        self.addCleanup(file_lock.unlock, fd)
        now = [0.0]
        out = io.StringIO()
        started = time.monotonic()
        with self.budget.deadline(15, monotonic=lambda: now[0]), redirect_stdout(out):
            now[0] = 15
            self.assertIsNone(song_name_memory.remembered("vid1"))
        self.assertLess(time.monotonic() - started, 1)
        self.assertEqual(out.getvalue(), "")

    def test_no_write_once_the_time_ran_out_while_reading(self):
        """The time is asked again after the lock and before the write."""
        now = [0.0]
        read = song_name_memory._read

        def slow_read(path):
            now[0] = 15  # the rest of the quick lookup's time
            return read(path)
        with self.budget.deadline(15, monotonic=lambda: now[0]),                 patch.object(song_name_memory, "_read", side_effect=slow_read):
            song_name_memory.remember("vid1", SongInfo(title="Song Title", artist="Artist"))
        self.assertIsNone(song_name_memory.remembered("vid1"))
        self.assertFalse((self.folder / song_name_memory.MEMORY_FILE_NAME).exists())

    def test_no_read_once_the_time_ran_out_while_waiting_for_the_lock(self):
        now = [0.0]
        locked_file = song_name_memory.locked_file

        @contextlib.contextmanager
        def slow_lock(path, timeout):
            with locked_file(path, timeout) as fd:
                now[0] = 15
                yield fd
        with self.budget.deadline(15, monotonic=lambda: now[0]),                 patch.object(song_name_memory, "locked_file", side_effect=slow_lock),                 patch.object(song_name_memory, "_read") as read:
            song_name_memory.remember("vid1", SongInfo(title="Song Title", artist="Artist"))
        read.assert_not_called()

    def test_a_taken_lock_costs_no_more_than_the_time_left(self):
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
        with self.budget.deadline(0.3), redirect_stdout(out):
            self.assertIsNone(song_name_memory.remembered("vid1"))
        self.assertLess(time.monotonic() - started, 2)
        self.assertEqual(out.getvalue(), "")  # (the time ran out: no failure)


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
        song_name_memory.remember("vid1", self._complete(complete=False), full=True, query=self.QUERY)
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
        song_name_memory.remember("vid1", self._complete(complete=False), full=True)
        self.assertIsNone(song_name_memory.fresh_lookup("vid1", self.QUERY))
        self.assertEqual(song_name_memory.full_name("vid1").year, "1999")
