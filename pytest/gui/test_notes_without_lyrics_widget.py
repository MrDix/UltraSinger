"""Round-trip tests for the "Notes Without Lyrics" and "Join Same-Pitch Holds" switches.

Settings form -> collect_config() -> UltraSingerRunner.build_args() -> UltraSinger.py CLI option
parsing (init_settings) -> Settings field.
"""

import os
import unittest

import pytest

pytest.importorskip("PySide6.QtWidgets", exc_type=ImportError)

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtWidgets import QApplication, QWidget

from src.gui.config import _DEFAULTS
from src.gui.settings_tab import ConversionSettingsForm
from src.gui.ultrasinger_runner import UltraSingerRunner
from src.UltraSinger import init_settings

_app = QApplication.instance() or QApplication([])

# (config key, form widget, CLI option, Settings field, words of the tooltip)
SWITCHES = [
    ("disable_notes_without_lyrics", "_notes_without_lyrics", "--disable_notes_without_lyrics",
     "notes_without_lyrics", "stay without lyrics"),
    ("disable_held_note_joining", "_held_note_joining", "--disable_held_note_joining",
     "join_held_repeats", "joined to the note before"),
]


class TestSwitches(unittest.TestCase):

    def test_on_by_default_and_no_option(self):
        for key, widget, option, field, _ in SWITCHES:
            with self.subTest(key):
                self.assertIs(_DEFAULTS[key], False)
                form = ConversionSettingsForm({})
                self.assertTrue(getattr(form, widget).isChecked())
                config = form.collect_config()
                self.assertIs(config[key], False)
                args = UltraSingerRunner().build_args(config, "test.mp3")
                self.assertNotIn(option, args)
                self.assertTrue(getattr(init_settings(args[args.index("-i"):]), field))

    def test_switched_off_reaches_the_conversion(self):
        for key, widget, option, field, _ in SWITCHES:
            with self.subTest(key):
                form = ConversionSettingsForm({})
                getattr(form, widget).setChecked(False)
                config = form.collect_config()
                self.assertIs(config[key], True)
                args = UltraSingerRunner().build_args(config, "test.mp3")
                self.assertIn(option, args)
                self.assertFalse(getattr(init_settings(args[args.index("-i"):]), field))
                init_settings(["-i", "test.mp3"])  # reset the shared settings

    def test_the_form_shows_a_saved_setting(self):
        for key, widget, _, _, _ in SWITCHES:
            with self.subTest(key):
                self.assertFalse(getattr(ConversionSettingsForm({key: True}), widget).isChecked())
                self.assertTrue(getattr(ConversionSettingsForm({key: False}), widget).isChecked())

    def test_the_settings_of_one_song_have_the_switches_too(self):
        for key, widget, _, _, _ in SWITCHES:
            with self.subTest(key):
                form = ConversionSettingsForm({}, per_song=True)
                getattr(form, widget).setChecked(False)
                self.assertIs(form.collect_config()[key], True)

    def test_the_tooltips_tell_what_they_do(self):
        form = ConversionSettingsForm({})
        for _, _, _, _, words in SWITCHES:
            with self.subTest(words):
                self.assertTrue(any(words in widget.toolTip() for widget in form.findChildren(QWidget)))


if __name__ == "__main__":
    unittest.main()
