"""The title note of a song in the GUI: a per-song setting at the top of the
song's settings, passed to the conversion as --title_note only when set."""

import os
from unittest.mock import MagicMock

import pytest

pytest.importorskip("PySide6.QtWidgets", exc_type=ImportError)

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtWidgets import QApplication

from src.gui import queue_file
from src.gui.config import _DEFAULTS
from src.gui.queue_manager import QueueManager
from src.gui.settings_dialog import PER_SONG_ONLY, PerSongSettingsDialog
from src.gui.settings_tab import ConversionSettingsForm
from src.gui.ultrasinger_runner import UltraSingerRunner
from src.UltraSinger import init_settings

_app = QApplication.instance() or QApplication([])

NOTE = "[confidence on]"


def _cli(args):
    return args[args.index("-i"):]


class TestTheField:
    def test_default_and_per_song_only(self):
        assert _DEFAULTS["title_note"] == ""
        assert "title_note" in PER_SONG_ONLY
        assert "title_note" in queue_file.PER_SONG_SETTINGS

    def test_at_the_top_of_the_settings_of_a_song(self):
        form = ConversionSettingsForm({}, per_song=True)
        first = form._main_layout.itemAt(0).widget()
        assert first.isAncestorOf(form._title_note)
        assert "folder" in form._title_note.toolTip() and "#TITLE" in form._title_note.toolTip()
        assert "lookup" in form._title_note.toolTip()
        assert "30 characters" in form._title_note.toolTip()
        assert "clear or change the note" in form._title_note.toolTip()
        assert form._title_note.placeholderText().startswith("Optional")

    def test_not_in_the_global_settings(self):
        form = ConversionSettingsForm({"title_note": NOTE})
        assert form._title_note is None
        # the value of the settings is kept as it is: the dialog of a song compares with it
        assert form.collect_config()["title_note"] == NOTE
        assert ConversionSettingsForm({}).collect_config()["title_note"] == ""

    def test_one_line_without_surrounding_spaces(self):
        form = ConversionSettingsForm({}, per_song=True)
        form._title_note.setText("  (live,   1999 tour)  ")
        assert form.collect_config()["title_note"] == "(live, 1999 tour)"

    def test_an_override_of_the_song(self):
        dialog = PerSongSettingsDialog(dict(_DEFAULTS), {}, [])
        assert "title_note" not in dialog.get_overrides()
        dialog._form._title_note.setText(NOTE)
        assert dialog.get_overrides()["title_note"] == NOTE
        again = PerSongSettingsDialog(dict(_DEFAULTS), {"title_note": NOTE}, [])
        assert again._form._title_note.text() == NOTE

    def test_a_global_value_is_not_shown_as_the_song_s(self):
        dialog = PerSongSettingsDialog({**_DEFAULTS, "title_note": "[stale]"}, {}, [])
        assert dialog._form._title_note.text() == ""
        assert "title_note" not in dialog.get_overrides()
        dialog._form._title_note.setText("[stale]")
        assert dialog.get_overrides()["title_note"] == "[stale]"


class TestTheCommandLine:
    def test_passed_only_when_set(self):
        runner = UltraSingerRunner()
        assert "--title_note" not in runner.build_args({}, "test.mp3")
        assert "--title_note" not in runner.build_args({"title_note": "  "}, "test.mp3")
        args = runner.build_args({"title_note": NOTE}, "test.mp3")
        assert args[args.index("--title_note") + 1] == NOTE
        assert init_settings(_cli(args)).title_note == NOTE
        init_settings(["-i", "test.mp3"])  # reset the shared settings

    def test_line_breaks_are_removed(self):
        args = UltraSingerRunner().build_args({"title_note": "(live,\n1999 tour)"}, "test.mp3")
        assert args[args.index("--title_note") + 1] == "(live, 1999 tour)"


class TestTheQueue:
    def _manager(self, **global_settings):
        manager = QueueManager()
        manager._runner.start = MagicMock()
        manager.set_global_config({**_DEFAULTS, "cookie_file": "", **global_settings})
        return manager

    def test_the_note_of_a_song_goes_to_its_conversion(self, tmp_path):
        audio = tmp_path / "song.mp3"
        audio.write_bytes(b"x")
        manager = self._manager()
        song = manager.add_item(str(audio), "file", "Song")
        song.settings_overrides = {"title_note": NOTE}
        manager.start_all()
        args = manager._runner.start.call_args.args[0]
        assert args[args.index("--title_note") + 1] == NOTE

    def test_a_global_value_is_never_used(self, tmp_path):
        audio = tmp_path / "song.mp3"
        audio.write_bytes(b"x")
        manager = self._manager(title_note="[from the settings]")
        song = manager.add_item(str(audio), "file", "Song")
        manager.start_all()
        assert "--title_note" not in manager._runner.start.call_args.args[0]
        assert song.resolved_config["title_note"] == ""

    def test_an_imported_file_may_set_a_one_line_note(self):
        assert queue_file._checked_setting("title_note", NOTE, imported=True) == (NOTE, None)
        assert queue_file._checked_setting("title_note", "two\nlines", imported=True)[0] is None
        assert queue_file._checked_setting("title_note", "x" * 121, imported=True)[0] is None


class TestControlCharacters:
    NUL = chr(0)

    def test_the_field_and_the_runner_never_pass_a_control_character(self):
        form = ConversionSettingsForm({}, per_song=True)
        form._title_note.setText(f"[a{self.NUL}b]{chr(7)}")
        assert form.collect_config()["title_note"] == "[a b]"
        args = UltraSingerRunner().build_args({"title_note": f"x{self.NUL}y"}, "test.mp3")
        assert args[args.index("--title_note") + 1] == "x y"
        assert "--title_note" not in UltraSingerRunner().build_args({"title_note": self.NUL}, "test.mp3")

    def test_an_imported_file_may_not_set_one(self):
        for value in (f"a{self.NUL}b", f"a{chr(27)}b", f"a{chr(0x85)}b"):
            assert queue_file._checked_setting("title_note", value, imported=True)[0] is None
        assert queue_file._checked_setting("title_note", "(live, 1999)", imported=True) == ("(live, 1999)", None)


class TestLengthInCharacters:
    def test_a_note_with_emoji_that_the_import_takes_is_kept_whole(self):
        """The import counts characters; the field must not cut such a note in UTF-16 units."""
        note = "x" * 119 + chr(0x1F600)
        assert queue_file._checked_setting("title_note", note, imported=True) == (note, None)
        form = ConversionSettingsForm({"title_note": note}, per_song=True)
        assert form.collect_config()["title_note"] == note

    def test_typing_stops_at_the_limit_in_characters(self):
        form = ConversionSettingsForm({}, per_song=True)
        validator = form._title_note.validator()
        from PySide6.QtGui import QValidator
        assert validator.validate("x" * 119 + chr(0x1F600), 0)[0] == QValidator.State.Acceptable
        state, text, pos = validator.validate("x" * 120 + chr(0x1F600), 121)
        assert (state, text, pos) == (QValidator.State.Acceptable, "x" * 120, 120)

    def test_a_long_paste_is_cut_at_the_limit(self):
        form = ConversionSettingsForm({}, per_song=True)
        form._title_note.setText("x" * 115)
        form._title_note.end(False)
        form._title_note.insert("y" * 10)
        assert form._title_note.text() == "x" * 115 + "y" * 5
