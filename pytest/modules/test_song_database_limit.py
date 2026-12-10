"""Test the turns of the requests to the song database, shared by all processes."""

import io
import os
import subprocess
import sys
import textwrap
import time
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

from src.modules import file_lock
from src.modules.song_database_limit import FILE_PAUSE_SECONDS, STUCK_SECONDS, NoTurn, SharedRateLimit

_SRC = Path(__file__).resolve().parents[2] / "src"


class _Clock:
    """A wall clock that only the test (and the waits) move."""

    def __init__(self, now=1000.0):
        self.now = now
        self.waits = []

    def time(self):
        return self.now

    def sleep(self, seconds):
        self.waits.append(seconds)
        self.now += seconds


class TestSharedRateLimit(unittest.TestCase):

    def setUp(self):
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.folder = Path(folder.name)
        self.path = self.folder / "turn.lock"
        self.clock = _Clock()

    def _limit(self, path=None, **kwargs):
        path = path or self.path
        return SharedRateLimit(lambda: path, interval=1.1, clock=self.clock.time, sleep=self.clock.sleep, **kwargs)

    def test_requests_are_spaced_out(self):
        limit = self._limit()
        self.assertEqual(limit.wait(), 0.0)  # no request before
        self.clock.now += 0.3
        self.assertAlmostEqual(limit.wait(), 0.8)
        self.assertAlmostEqual(limit.wait(), 1.1)
        self.clock.now += 5
        self.assertEqual(limit.wait(), 0.0)

    def test_two_limits_on_the_same_file_share_the_turns(self):
        """Two processes (here: two limits of the same turn file) keep to one pace together."""
        first, second = self._limit(), self._limit()
        first.wait()
        self.clock.now += 0.5
        self.assertAlmostEqual(second.wait(), 0.6)
        self.assertAlmostEqual(first.wait(), 1.1)

    def test_a_missing_or_garbage_file_is_no_request_before(self):
        for content in (b"", b"garbage", b"\xff\xfe", b"nan", b"inf"):
            with self.subTest(content=content):
                self.path.write_bytes(content)
                self.assertEqual(self._limit().wait(), 0.0)
                # The file holds the time of this request now
                self.assertAlmostEqual(float(self.path.read_text()), self.clock.now)
                self.clock.now += 10

    def test_a_clock_set_back_does_not_block_for_long(self):
        self.path.write_bytes(f"{self.clock.now + 3600:.6f}\n".encode("ascii"))
        self.assertAlmostEqual(self._limit().wait(), 1.1)
        # and the time of this request replaces the one in the future
        self.assertAlmostEqual(float(self.path.read_text()), self.clock.now)

    def test_an_unusable_folder_keeps_the_pace_within_the_process(self):
        not_a_folder = self.folder / "file"
        not_a_folder.write_text("")
        limit = self._limit(path=not_a_folder / "turn.lock")
        out = io.StringIO()
        with redirect_stdout(out):
            self.assertEqual(limit.wait(), 0.0)
            self.assertAlmostEqual(limit.wait(), 1.1)
            self.assertAlmostEqual(limit.wait(), 1.1)
        self.assertEqual(out.getvalue().count("cannot be spaced out with other UltraSinger processes"), 1)

    def test_a_lock_held_too_long_keeps_the_pace_within_the_process(self):
        fd = os.open(self.path, os.O_RDWR | os.O_CREAT)
        self.addCleanup(os.close, fd)
        self.assertTrue(file_lock.try_lock(fd))
        self.addCleanup(file_lock.unlock, fd)
        # (a clock that only the test moves: the result does not depend on how long the
        # waits take on a busy machine)
        limit = self._limit(lock_wait=0.1, monotonic=lambda: 0.0)
        out = io.StringIO()
        started = time.monotonic()
        with redirect_stdout(out):
            self.assertEqual(limit.wait(), 0.0)  # all of the lock wait: the holder is stuck
            self.assertAlmostEqual(limit.wait(), 1.1)
        self.assertLess(time.monotonic() - started, 5)
        self.assertIsNotNone(limit._file_unusable_until)
        self.assertIn("in use for too long", out.getvalue())
        self.assertEqual(out.getvalue().count("Warning"), 1)

    def test_a_full_lock_wait_finds_the_holder_stuck_however_long_the_process_waited(self):
        """The time spent for the other requests of the process counts as waiting for the
        turn: a request that waited its whole lock wait finds the holder stuck."""
        fd = os.open(self.path, os.O_RDWR | os.O_CREAT)
        self.addCleanup(os.close, fd)
        self.assertTrue(file_lock.try_lock(fd))
        self.addCleanup(file_lock.unlock, fd)
        now = [0.0]
        limit = self._limit(lock_wait=0.1, monotonic=lambda: now[0])
        class SlowLock:
            """The lock of the other requests of the process, free only after most of the wait."""

            def acquire(self, timeout=-1):
                now[0] += 0.08
                return True

            def release(self):
                pass
        limit._local_lock = SlowLock()
        with redirect_stdout(io.StringIO()):
            self.assertEqual(limit.wait(), 0.0)
        self.assertIsNotNone(limit._file_unusable_until)

    def test_the_pace_goes_on_when_the_file_works_again(self):
        not_a_folder = self.folder / "file"
        not_a_folder.write_text("")
        paths = [not_a_folder / "turn.lock"]
        limit = SharedRateLimit(lambda: paths[0], interval=1.1, clock=self.clock.time, sleep=self.clock.sleep)
        with redirect_stdout(io.StringIO()):
            limit.wait()
        paths[0] = self.path
        # The request within the process before still counts
        self.assertAlmostEqual(limit.wait(), 1.1)


def _file_lock_used():
    """The file_lock module that song_database_limit uses (imported as modules.file_lock)."""
    import importlib
    return importlib.import_module("modules.file_lock")


class TestALockThatStaysTaken(unittest.TestCase):
    """A turn file whose lock stays taken (a frozen holder) does not cost the whole lock wait
    on every request, and the requests still keep their pace within the process."""

    def setUp(self):
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.path = Path(folder.name) / "turn.lock"
        fd = os.open(self.path, os.O_RDWR | os.O_CREAT)
        self.addCleanup(os.close, fd)
        self.assertTrue(file_lock.try_lock(fd))
        self.addCleanup(file_lock.unlock, fd)
        self.clock = _Clock()
        self.monotonic = 0.0
        self.limit = SharedRateLimit(lambda: self.path, interval=1.1, lock_wait=0.2, clock=self.clock.time,
                                     sleep=self.clock.sleep, monotonic=lambda: self.monotonic)

    def _timed_wait(self, **kwargs):
        started = time.monotonic()
        with redirect_stdout(io.StringIO()):
            waited = self.limit.wait(**kwargs)
        return waited, time.monotonic() - started

    def test_the_file_is_left_alone_for_a_while(self):
        waited, took = self._timed_wait()
        self.assertEqual(waited, 0.0)
        self.assertGreaterEqual(took, 0.15)  # the lock wait
        for _ in range(3):
            waited, took = self._timed_wait()
            self.assertAlmostEqual(waited, 1.1)  # paced within the process
            self.assertLess(took, 0.1)  # without waiting for the lock again
        self.monotonic += FILE_PAUSE_SECONDS
        _, took = self._timed_wait()
        self.assertGreaterEqual(took, 0.15)  # the file is tried again

    def test_a_short_wait_does_not_take_a_holder_for_stuck(self):
        """A quick lookup that waits less than a holder may keep the lock (one waiting its
        turn) does not get its turn, and the file stays in use: no warning, no pause of the file."""
        self.limit.lock_wait = 30
        for lock_wait in (0.0, 0.05):
            with self.subTest(lock_wait=lock_wait):
                out = io.StringIO()
                started = time.monotonic()
                with redirect_stdout(out), self.assertRaises(NoTurn):
                    self.limit.wait(lock_wait=lock_wait)
                self.assertLess(time.monotonic() - started, 2)
                self.assertEqual(out.getvalue(), "")
                self.assertIsNone(self.limit._file_unusable_until)

    def test_a_wait_long_enough_takes_the_holder_for_stuck(self):
        self.limit.lock_wait = 30
        self.limit.interval = 0.05  # (two intervals and the margin: 1.1 s)
        out = io.StringIO()
        with redirect_stdout(out):
            self.assertEqual(self.limit.wait(lock_wait=1.2), 0.0)
        self.assertIsNotNone(self.limit._file_unusable_until)
        self.assertIn("in use for too long", out.getvalue())

    def test_no_turn_when_the_other_requests_of_the_process_take_too_long(self):
        self.assertTrue(self.limit._local_lock.acquire())
        self.addCleanup(self.limit._local_lock.release)
        with self.assertRaises(NoTurn):
            self.limit.wait(lock_wait=0.05)


class TestMissesAcrossRequests(unittest.TestCase):
    """Short waits for the turn file's lock (the GUI's quick lookups) find a stuck holder by
    their misses over time, not by one wait. The lock is free or taken as the test says."""

    def setUp(self):
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.path = Path(folder.name) / "turn.lock"
        self.clock = _Clock()
        self.monotonic = 0.0
        self.limit = SharedRateLimit(lambda: self.path, interval=1.1, lock_wait=30, clock=self.clock.time,
                                     sleep=self.clock.sleep, monotonic=lambda: self.monotonic)
        self.held = True
        patcher = patch.object(_file_lock_used(), "try_lock", side_effect=lambda fd: not self.held)
        patcher.start()
        self.addCleanup(patcher.stop)

    def _short_miss(self):
        self.held = True
        out = io.StringIO()
        with redirect_stdout(out), self.assertRaises(NoTurn):
            self.limit.wait(lock_wait=0.0)
        return out.getvalue()

    def _turn(self):
        self.held = False
        with redirect_stdout(io.StringIO()) as out:
            self.limit.wait(lock_wait=0.0)
        return out.getvalue()

    def test_short_waits_that_fail_for_long_take_the_holder_for_stuck(self):
        """A process with quick lookups only (the GUI) still finds a frozen holder."""
        for _ in range(4):
            self.assertEqual(self._short_miss(), "")
            self.monotonic += 3
        self.assertIsNone(self.limit._file_unusable_until)
        out = io.StringIO()
        with redirect_stdout(out):
            self.limit.wait(lock_wait=0.0)  # 12 s after the first miss: the in-process turn
        self.assertGreaterEqual(self.monotonic, STUCK_SECONDS)
        self.assertIsNotNone(self.limit._file_unusable_until)
        self.assertIn("in use for too long", out.getvalue())

    def test_short_misses_between_turns_never_take_the_holder_for_stuck(self):
        for _ in range(10):
            self.assertEqual(self._short_miss(), "")
            self.monotonic += 3
            self.assertEqual(self._turn(), "")
            self.assertIsNone(self.limit._lock_missed_since)  # cleared by the turn
            self.monotonic += 3
        self.assertIsNone(self.limit._file_unusable_until)

    def test_a_turn_clears_the_misses(self):
        self.assertEqual(self._short_miss(), "")
        self.assertEqual(self.limit._lock_missed_since, 0.0)
        self.monotonic += STUCK_SECONDS - 1
        self._turn()
        self.assertIsNone(self.limit._lock_missed_since)
        self.monotonic += 2  # (STUCK_SECONDS after the first miss, but after a turn)
        self.assertEqual(self._short_miss(), "")
        self.assertEqual(self.limit._lock_missed_since, STUCK_SECONDS + 1)
        self.assertIsNone(self.limit._file_unusable_until)


class TestTestIsolation(unittest.TestCase):

    def test_the_turn_file_lies_in_the_settings_folder_of_the_tests(self):
        """conftest keeps the turn file out of the user's settings folder, and no test waits."""
        import importlib
        for name in ("modules.song_database_limit", "src.modules.song_database_limit"):
            with self.subTest(name=name):
                module = importlib.import_module(name)
                module.wait_for_turn()
                folder = module.settings_dir()
                self.assertNotEqual(folder, Path.home() / ".ultrasinger")
                self.assertTrue((folder / module.TURN_FILE_NAME).is_file())
                self.assertEqual(module.song_database.interval, 0.0)


def _run(code: str, *args: str) -> subprocess.Popen:
    return subprocess.Popen([sys.executable, "-c", textwrap.dedent(code), str(_SRC), *args],
                            stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)


class TestAcrossProcesses(unittest.TestCase):
    """Real processes, real file locks, real time (kept short)."""

    INTERVAL = 0.25
    WAITS = 4

    def setUp(self):
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.folder = Path(folder.name)
        self.processes = []
        self.addCleanup(self._end_processes)

    def _end_processes(self):
        for process in self.processes:
            if process.poll() is None:
                process.kill()
            process.communicate(timeout=30)

    def _expect(self, process, line):
        """The next line of the process is ``line`` (its errors, when it ended instead)."""
        got = process.stdout.readline().strip()
        if got != line:
            process.kill()
            self.fail(f"{got!r}: {process.communicate(timeout=30)[1]}")

    def test_two_processes_keep_one_pace_together(self):
        turn, go = self.folder / "turn.lock", self.folder / "go"
        code = f"""
            import os, sys, time
            sys.path.insert(0, sys.argv[1])
            import modules.song_database_limit as limit_module
            written = limit_module._write_time

            def write(fd, now):
                written(fd, now)
                print(f"{{now:.6f}}", flush=True)

            limit_module._write_time = write
            limit = limit_module.SharedRateLimit(lambda: limit_module.Path(sys.argv[2]), interval={self.INTERVAL})
            print("ready", flush=True)
            deadline = time.monotonic() + 60
            while not os.path.exists(sys.argv[3]) and time.monotonic() < deadline:
                time.sleep(0.005)
            for _ in range({self.WAITS}):
                limit.wait()
        """
        self.processes = [_run(code, str(turn), str(go)) for _ in range(2)]
        for process in self.processes:
            self._expect(process, "ready")
        go.write_text("")
        stamps = []
        for process in self.processes:
            out, err = process.communicate(timeout=60)
            self.assertEqual(process.returncode, 0, err)
            stamps += [float(line) for line in out.split()]
        self.assertEqual(len(stamps), 2 * self.WAITS)
        stamps.sort()
        gaps = [later - earlier for earlier, later in zip(stamps, stamps[1:])]
        self.assertGreaterEqual(min(gaps), self.INTERVAL - 0.01, gaps)

    def test_a_killed_holder_does_not_block(self):
        turn = self.folder / "turn.lock"
        holder = _run("""
            import os, sys, time
            sys.path.insert(0, sys.argv[1])
            from modules import file_lock
            fd = os.open(sys.argv[2], os.O_RDWR | os.O_CREAT)
            assert file_lock.try_lock(fd)
            print("locked", flush=True)
            time.sleep(60)
        """, str(turn))
        self.processes = [holder]
        self._expect(holder, "locked")
        fd = os.open(turn, os.O_RDWR)
        try:
            self.assertFalse(file_lock.try_lock(fd))
        finally:
            os.close(fd)
        holder.kill()
        holder.communicate(timeout=30)
        limit = SharedRateLimit(lambda: turn, interval=self.INTERVAL, lock_wait=10)
        out = io.StringIO()
        started = time.monotonic()
        with redirect_stdout(out):
            limit.wait()
        self.assertLess(time.monotonic() - started, 5)
        self.assertEqual(out.getvalue(), "")  # the shared turn, not the fallback



def _lookup_budget():
    import importlib
    return importlib.import_module("modules.lookup_budget")


class TestTurnsWithinTheLookupsTime(unittest.TestCase):
    """Finding 5: a turn whose wait for the pace does not fit in what the lookup has left is
    not taken: nothing is waited for or written."""

    def setUp(self):
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.path = Path(folder.name) / "turn.lock"
        self.clock = _Clock()
        self.limit = SharedRateLimit(lambda: self.path, interval=1.1, clock=self.clock.time, sleep=self.clock.sleep)
        self.now = [0.0]

    def _deadline(self, seconds):
        return _lookup_budget().deadline(seconds, monotonic=lambda: self.now[0])

    def test_the_wait_for_the_pace_must_fit(self):
        self.limit.wait()  # the request before, just now
        before = self.path.read_bytes()
        with self._deadline(15):
            self.now[0] = 14.1  # 0.9 s left, the turn comes in 1.1 s
            with self.assertRaises(NoTurn):
                self.limit.wait()
        self.assertEqual(self.clock.waits, [])
        self.assertEqual(self.path.read_bytes(), before)

    def test_a_pace_that_does_not_fit_is_no_failure_of_the_file(self):
        """A quick lookup with less than one interval left right after its own request: no
        turn, but no pause of the file and no warning either."""
        self.limit.wait()
        out = io.StringIO()
        with self._deadline(0.5), redirect_stdout(out), self.assertRaises(NoTurn):
            self.limit.wait(3)
        self.assertIsNone(self.limit._file_unusable_until)
        self.assertEqual(out.getvalue(), "")
        # The next request uses the turn file as before
        self.clock.now += 2
        self.limit.wait()
        self.assertAlmostEqual(float(self.path.read_bytes()), self.clock.now)

    def test_a_turn_that_fits_is_taken(self):
        self.limit.wait()
        with self._deadline(15):
            self.now[0] = 13
            self.assertAlmostEqual(self.limit.wait(), 1.1)

    def test_no_turn_once_the_time_is_up(self):
        with self._deadline(15):
            self.now[0] = 15
            with self.assertRaises(NoTurn):
                self.limit.wait()
        self.assertFalse(self.path.exists())


class TestTheRecordOfTheTurnFile(unittest.TestCase):
    """Finding 6: the time is written whole, and half a record is no record."""

    def setUp(self):
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.path = Path(folder.name) / "turn.lock"
        self.clock = _Clock()
        self.limit = SharedRateLimit(lambda: self.path, interval=1.1, clock=self.clock.time, sleep=self.clock.sleep)

    def test_half_a_record_is_no_request_before(self):
        for content in (b"1000.0", b"10", b"1000.000000\n1000.0\n", b"\n"):
            with self.subTest(content=content):
                self.path.write_bytes(content)
                self.assertEqual(self.limit.wait(), 0.0)
                self.clock.now += 10

    def test_a_short_write_goes_on_until_the_record_is_whole(self):
        import importlib
        limit_module = importlib.import_module("src.modules.song_database_limit")
        write = os.write
        with patch.object(limit_module.os, "write", side_effect=lambda fd, data: write(fd, data[:3])):
            self.limit.wait()
        self.assertEqual(self.path.read_bytes(), f"{self.clock.now:.6f}\n".encode("ascii"))

    def test_a_record_that_cannot_be_written_whole_makes_the_file_unusable(self):
        import importlib
        limit_module = importlib.import_module("src.modules.song_database_limit")
        write = os.write
        calls = []

        def stalling(fd, data):
            calls.append(1)
            return write(fd, data[:3]) if len(calls) == 1 else 0
        out = io.StringIO()
        with patch.object(limit_module.os, "write", side_effect=stalling), redirect_stdout(out):
            self.limit.wait()
        self.assertIsNotNone(self.limit._file_unusable_until)
        self.assertIn("cannot be spaced out", out.getvalue())
        # The half record is no time
        self.assertEqual(self.limit.wait(), 1.1)  # (the pace within the process)


if __name__ == "__main__":
    unittest.main()
