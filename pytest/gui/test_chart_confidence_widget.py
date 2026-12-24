"""Round-trip tests for the "Chart Confidence" settings and the places a setting has to be in.

ConversionSettingsForm widgets -> collect_config() -> UltraSingerRunner.build_args()
-> UltraSinger.py CLI option parsing (init_settings) -> Settings fields; then the
help text, the README, the documentation and the queue file lists.
"""

import contextlib
import io
import os
import unittest
from pathlib import Path
from unittest.mock import patch

import pytest

pytest.importorskip("PySide6.QtWidgets", exc_type=ImportError)

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

from PySide6.QtWidgets import QApplication, QPushButton

import src.UltraSinger as us
from src.gui import queue_file
from src.gui.config import _DEFAULTS
from src.gui.settings_tab import ConversionSettingsForm
from src.gui.ultrasinger_runner import MODEL_TOKEN_ENV, UltraSingerRunner
from src.Settings import Settings
from src.UltraSinger import arg_options, init_settings

_app = QApplication.instance() or QApplication([])

REPO = Path(__file__).resolve().parents[2]


def _cli(args: list[str]) -> list[str]:
    return args[args.index("-i"):] if "-i" in args else ["-i", "test.mp3"] + args


class TestChartConfidenceSetting(unittest.TestCase):

    def tearDown(self):
        init_settings(["-i", "test.mp3"])  # reset the shared settings

    def _round_trip(self, config: dict):
        config = ConversionSettingsForm(config).collect_config()
        args = UltraSingerRunner().build_args(config, "test.mp3")
        settings = init_settings(_cli(args))
        return config, args, (settings.chart_confidence, settings.chart_confidence_model)

    def test_default_is_on_without_a_model_file(self):
        self.assertEqual((_DEFAULTS["disable_chart_confidence"], _DEFAULTS["chart_confidence_model"]), (False, ""))
        self.assertEqual((Settings().chart_confidence, Settings().chart_confidence_model), (True, None))
        config, args, settings = self._round_trip({})
        self.assertEqual((config["disable_chart_confidence"], config["chart_confidence_model"]), (False, ""))
        self.assertNotIn("--disable_chart_confidence", args)
        self.assertNotIn("--chart_confidence_model", args)
        self.assertEqual(settings, (True, None))

    def test_a_model_file(self):
        config, args, settings = self._round_trip({"chart_confidence_model": "  D:/Models/chart_confidence.npz "})
        self.assertEqual(config["chart_confidence_model"], "D:/Models/chart_confidence.npz")
        self.assertEqual(args[args.index("--chart_confidence_model") + 1], "D:/Models/chart_confidence.npz")
        self.assertEqual(settings, (True, "D:/Models/chart_confidence.npz"))

    def test_switched_off(self):
        form = ConversionSettingsForm({"chart_confidence_model": "m.npz"})
        self.assertTrue(form._chart_confidence.isChecked())
        form._chart_confidence.setChecked(False)
        config = form.collect_config()
        self.assertIs(config["disable_chart_confidence"], True)
        self.assertEqual(config["chart_confidence_model"], "m.npz")      # the file stays in the settings
        args = UltraSingerRunner().build_args(config, "test.mp3")
        self.assertIn("--disable_chart_confidence", args)
        self.assertNotIn("--chart_confidence_model", args)
        settings = init_settings(_cli(args))
        self.assertEqual((settings.chart_confidence, settings.chart_confidence_model), (False, None))

    def test_the_form_shows_a_saved_configuration(self):
        self.assertFalse(ConversionSettingsForm({"disable_chart_confidence": True})._chart_confidence.isChecked())
        self.assertTrue(ConversionSettingsForm({"disable_chart_confidence": False})._chart_confidence.isChecked())
        form = ConversionSettingsForm({"chart_confidence_model": "D:/Models/cc.npz"})
        self.assertEqual(form._chart_confidence_model.text(), "D:/Models/cc.npz")

    def test_the_settings_of_a_single_song(self):
        form = ConversionSettingsForm({"chart_confidence_model": "m.npz"}, per_song=True)
        form._chart_confidence.setChecked(False)
        config = form.collect_config()
        self.assertEqual((config["disable_chart_confidence"], config["chart_confidence_model"]), (True, "m.npz"))

    def test_tooltips_and_browse_button(self):
        form = ConversionSettingsForm({})
        self.assertIn("tools/train_chart_confidence.py", form._chart_confidence_model.toolTip())
        self.assertIn("never changed", form._chart_confidence.toolTip())
        browse = [b for b in form._chart_confidence_model.parent().findChildren(QPushButton) if b.text() == "Browse"]
        self.assertEqual(len(browse), 1)
        with patch("src.gui.settings_tab.QFileDialog.getOpenFileName",
                   return_value=("D:/Models/cc.npz", "")) as dialog:
            browse[0].click()
        self.assertIn("*.npz", dialog.call_args.args[3])
        self.assertEqual(form._chart_confidence_model.text(), "D:/Models/cc.npz")

    def test_a_model_file_that_is_no_text_is_not_passed(self):
        args = UltraSingerRunner().build_args({"chart_confidence_model": None}, "test.mp3")
        self.assertNotIn("--chart_confidence_model", args)
        args = UltraSingerRunner().build_args({"chart_confidence_model": "   "}, "test.mp3")
        self.assertNotIn("--chart_confidence_model", args)

    def test_command_line_options(self):
        long_options, _ = arg_options()
        self.assertIn("disable_chart_confidence", long_options)
        self.assertIn("chart_confidence_model=", long_options)
        settings = init_settings(["-i", "test.mp3", "--chart_confidence_model", ""])
        self.assertEqual((settings.chart_confidence, settings.chart_confidence_model), (True, None))

    def test_help_text(self):
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            us.print_help()
        text = out.getvalue()
        self.assertIn("--disable_chart_confidence  Do not rate the finished chart.", text)
        self.assertIn("--chart_confidence_model  Path to a trained chart confidence model (.npz), made with", text)

    def test_readme_and_docs(self):
        readme = (REPO / "README.md").read_text(encoding="utf-8")
        self.assertIn("--disable_chart_confidence  Do not rate the finished chart.", readme)
        self.assertIn("--chart_confidence_model  Path to a trained chart confidence model (.npz), made with", readme)
        self.assertIn("#### Chart Confidence (`--chart_confidence_model`)", readme)
        self.assertIn("(#chart-confidence---chart_confidence_model)", readme)
        self.assertIn("docs/chart-confidence.md", readme)
        self.assertIn("chart_confidence.npz", readme)
        doc = (REPO / "docs" / "chart-confidence.md").read_text(encoding="utf-8")
        for text in ("tools/train_chart_confidence.py", "--chart_confidence_model", "--disable_chart_confidence",
                     "[Confidence].json", "agreement_pct", "chart_confidence.npz"):
            self.assertIn(text, doc)


class TestChartConfidenceModelOfTheRepository(unittest.TestCase):
    """The model repository is passed on when the chart confidence model may come from it."""

    def tearDown(self):
        init_settings(["-i", "test.mp3"])

    def test_the_repository_is_passed_for_the_model(self):
        config = {"segmentation_model": "m.pt", "segmentation_model_repo": "owner/repo",
                  "segmentation_model_token": "tok"}
        runner = UltraSingerRunner()
        args = runner.build_args(config, "test.mp3")
        settings = init_settings(_cli(args))
        self.assertEqual((settings.segmentation_model, settings.segmentation_model_repo), ("m.pt", "owner/repo"))
        self.assertEqual(runner.build_env(config), {MODEL_TOKEN_ENV: "tok"})

    def test_not_for_a_local_model_file_or_when_switched_off(self):
        runner = UltraSingerRunner()
        for more in ({"chart_confidence_model": "D:/Models/cc.npz"}, {"disable_chart_confidence": True}):
            config = {"segmentation_model": "m.pt", "segmentation_model_repo": "owner/repo",
                      "segmentation_model_token": "tok", "disable_singing_aligner": True,
                      "pitch_context": "off", **more}
            with self.subTest(more=more):
                self.assertNotIn("--segmentation_model_repo", runner.build_args(config, "test.mp3"))
                self.assertEqual(runner.build_env(config), {})


class TestChartConfidenceInQueueFiles(unittest.TestCase):

    def test_both_are_settings_of_one_song(self):
        self.assertIn("disable_chart_confidence", queue_file.PER_SONG_SETTINGS)
        self.assertIn("chart_confidence_model", queue_file.PER_SONG_SETTINGS)

    def test_an_imported_file_switches_it_off_but_sets_no_model_file(self):
        self.assertEqual(queue_file._checked_setting("chart_confidence_model", "C:/x.npz", imported=True)[0], None)
        self.assertEqual(queue_file._checked_setting("chart_confidence_model", "C:/x.npz", imported=False),
                         ("C:/x.npz", None))
        self.assertEqual(queue_file._checked_setting("disable_chart_confidence", True, imported=True), (True, None))


if __name__ == "__main__":
    unittest.main()
