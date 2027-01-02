"""Test the random id of the installation in the user agent of the song database requests."""

import importlib
import re
import threading
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import musicbrainzngs

# The modules as UltraSinger imports them (as "modules", not "src.modules"): the copy whose
# id musicbrainz_client's user agent carries
instance_id = importlib.import_module("modules.instance_id")
musicbrainz_client = importlib.import_module("modules.musicbrainz_client")


def instance_id_lock_timeout():
    return importlib.import_module("modules.file_lock").LockTimeout("locked by another process")


class TestInstanceId(unittest.TestCase):

    def setUp(self):
        folder = TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.folder = Path(folder.name)
        for patcher in (patch.object(instance_id, "settings_dir", lambda: self.folder),
                        patch.object(instance_id, "_id", None)):
            patcher.start()
            self.addCleanup(patcher.stop)
        self.file = self.folder / instance_id.ID_FILE_NAME

    def _fresh(self):
        """The id as a new process reads it."""
        instance_id._id = None
        return instance_id.instance_id()

    def test_made_once_and_kept(self):
        first = instance_id.instance_id()
        self.assertRegex(first, r"^[0-9a-f]{8}$")
        self.assertEqual(self.file.read_text(encoding="ascii").strip(), first)
        # The same in a later process
        self.assertEqual(self._fresh(), first)
        # No temporary files are left
        self.assertEqual(sorted(p.name for p in self.folder.iterdir()),
                         [instance_id.ID_FILE_NAME, instance_id.LOCK_FILE_NAME])

    def test_a_damaged_file_is_replaced(self):
        for content in ("", "not an id", "ABCDEF12", "12345678 extra", "\x00\xff"):
            with self.subTest(content=content):
                self.file.write_bytes(content.encode("latin-1"))
                made = self._fresh()
                self.assertRegex(made, r"^[0-9a-f]{8}$")
                self.assertEqual(self.file.read_text(encoding="ascii").strip(), made)

    def test_the_first_process_wins(self):
        """Another process makes the id after this one found none, before this one gets the
        lock: its id stands, and is taken."""
        read = instance_id._read
        calls = []

        def read_after_the_other_process(path):
            calls.append(path)
            if len(calls) == 1:
                # This process finds no id; the other one makes it right after
                self.file.write_text("0badc0de\n", encoding="ascii")
                return None
            return read(path)
        with patch.object(instance_id, "_read", side_effect=read_after_the_other_process):
            self.assertEqual(self._fresh(), "0badc0de")
        self.assertEqual(self.file.read_text(encoding="ascii"), "0badc0de\n")

    def test_a_damaged_file_is_replaced_once(self):
        """Two processes find a damaged file: the one that gets the lock second takes the id
        the first one made, rather than replace it again."""
        self.file.write_text("damaged", encoding="ascii")
        read = instance_id._read
        calls = []

        def read_after_the_other_process(path):
            calls.append(path)
            if len(calls) == 1:
                result = read(path)  # (damaged: None)
                self.file.write_text("0badc0de\n", encoding="ascii")
                return result
            return read(path)
        with patch.object(instance_id, "_read", side_effect=read_after_the_other_process):
            self.assertEqual(self._fresh(), "0badc0de")
        self.assertEqual(self.file.read_text(encoding="ascii"), "0badc0de\n")

    def test_no_lock_no_shared_id(self):
        """The lock stays taken (or cannot be had): the process gets an id of its own and
        writes nothing."""
        with patch.object(instance_id, "locked_file", side_effect=instance_id_lock_timeout()):
            made = self._fresh()
        self.assertRegex(made, r"^[0-9a-f]{8}$")
        self.assertFalse(self.file.exists())

    def test_a_file_that_cannot_be_read_is_left_alone(self):
        """E.g. held by a scanner for a moment: the process gets an id of its own, and the
        installation keeps its id."""
        self.file.write_text("0badc0de\n", encoding="ascii")
        with patch.object(Path, "read_bytes", side_effect=PermissionError("in use")):
            made = self._fresh()
        self.assertRegex(made, r"^[0-9a-f]{8}$")
        self.assertNotEqual(made, "0badc0de")
        self.assertEqual(self.file.read_text(encoding="ascii"), "0badc0de\n")
        self.assertEqual(self._fresh(), "0badc0de")

    def test_threads_get_one_id(self):
        ids = []
        threads = [threading.Thread(target=lambda: ids.append(instance_id.instance_id())) for _ in range(8)]
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join()
        self.assertEqual(len(set(ids)), 1)

    def test_without_a_settings_folder_the_process_has_its_own(self):
        def no_folder():
            raise OSError("no settings folder")
        with patch.object(instance_id, "settings_dir", no_folder):
            made = self._fresh()
            self.assertRegex(made, r"^[0-9a-f]{8}$")
            self.assertEqual(instance_id.instance_id(), made)
        self.assertFalse(self.file.exists())

    def test_the_user_agent(self):
        app, version, contact = musicbrainz_client.user_agent()
        self.assertEqual(app, "UltraSinger")
        self.assertRegex(version, r"\+[0-9a-f]{8}$")
        self.assertTrue(version.endswith("+" + instance_id.instance_id()))
        self.assertTrue(contact.startswith("https://"))
        musicbrainzngs.set_useragent(app, version, contact)
        agent = musicbrainzngs.musicbrainz._useragent
        self.assertTrue(re.match(r"^UltraSinger/\S+\+[0-9a-f]{8} python-musicbrainzngs/\S+ \( https://\S+ \)$",
                                 agent), agent)


if __name__ == "__main__":
    unittest.main()
