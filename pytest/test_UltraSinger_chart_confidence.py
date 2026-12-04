"""Tests for the chart confidence step of the conversion (UltraSinger._chart_confidence) and its info line."""

from __future__ import annotations

import contextlib
import io
import os
import re
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent / "modules" / "Confidence"))

import src.UltraSinger as us
from confidence_test_helpers import CHART, Pitched, frames_for, tiny_model, write_chart
from modules.Confidence import pipeline_numbers
from modules.Confidence.chart_confidence import ChartConfidence, LineConfidence, sidecar_path
from modules.ProcessData import ProcessData

ON_PITCH = CHART.replace(": 4 4 14 two", ": 4 4 12 two")


def _plain(text: str) -> str:
    return re.sub(r"\x1b\[[0-9;]*m", "", text)


@contextlib.contextmanager
def _settings(**values):
    defaults = {"chart_confidence": True, "chart_confidence_model": None, "segmentation_model": None,
                "segmentation_model_repo": None, "segmentation_model_token": None, "ignore_audio": False}
    with contextlib.ExitStack() as stack:
        for name, value in {**defaults, **values}.items():
            stack.enter_context(patch.object(us.settings, name, value))
        yield


class TestChartConfidenceStep(unittest.TestCase):

    def setUp(self):
        self._folder = tempfile.TemporaryDirectory()
        self.folder = Path(self._folder.name)
        self.txt = write_chart(self.folder, ON_PITCH)
        self.model = self.folder / "models" / "chart_confidence.npz"
        self.model.parent.mkdir()
        tiny_model().save(self.model)
        times, f0_hz, f0_conf, self.frames = frames_for()
        self.process_data = ProcessData()
        self.process_data.pitched_data = Pitched(times, f0_hz, f0_conf)
        pipeline_numbers.reset()

    def tearDown(self):
        pipeline_numbers.reset()
        self._folder.cleanup()

    def _run(self, frames="own", model_segmentation_used=True, notes_refit=False, uscore=None, **settings_values):
        out = io.StringIO()
        with _settings(**settings_values), contextlib.redirect_stdout(out):
            result = us._chart_confidence(self.process_data, str(self.txt),
                                          self.frames if frames == "own" else frames,
                                          model_segmentation_used, notes_refit, uscore)
        return result, _plain(out.getvalue())

    def test_rates_the_chart_and_leaves_it_as_it_is(self):
        before = self.txt.read_bytes()
        uscore = {level: {"total_pct": pct} for level, pct in (("easy", 91.0), ("medium", 82.5), ("hard", 60.0))}
        result, out = self._run(uscore=uscore, chart_confidence_model=str(self.model),
                                segmentation_model="segmentation.pt")
        self.assertIsInstance(result, ChartConfidence)
        self.assertIn("Chart confidence: about ", out)
        self.assertIn("1 of 2 lines are doubtful", out)
        self.assertEqual(self.txt.read_bytes(), before)
        self.assertTrue(sidecar_path(self.txt).is_file())
        self.assertEqual(pipeline_numbers.snapshot()[pipeline_numbers.GAME_SCORE], (91.0, 82.5, 60.0))

    def test_nothing_is_told_when_it_is_off_or_nothing_is_set(self):
        for values in ({"chart_confidence": False, "chart_confidence_model": str(self.model),
                        "segmentation_model": "segmentation.pt"},
                       {}):
            with self.subTest(values=values):
                result, out = self._run(**values)
                self.assertIsNone(result)
                self.assertEqual(out, "")
        self.assertFalse(sidecar_path(self.txt).exists())

    def test_one_line_when_the_notes_are_not_the_models(self):
        cases = (
            ({"frames": None}, "what the segmentation model saw could not be kept"),
            ({"model_segmentation_used": False}, "the notes are not from a segmentation model"),
            ({"ignore_audio": True}, "the notes are not from a segmentation model"),
            ({"notes_refit": True}, "the notes are refit to the games' pitch detection (ptAKF refit)"),
        )
        for kwargs, reason in cases:
            with self.subTest(kwargs=kwargs):
                result, out = self._run(chart_confidence_model=str(self.model), segmentation_model="s.pt", **kwargs)
                self.assertEqual(result, f"not estimated - {reason}")
                self.assertEqual(out, f"[UltraSinger] Chart confidence: not estimated - {reason}\n")

    def test_one_line_when_there_is_no_model(self):
        result, out = self._run(segmentation_model="segmentation.pt")
        self.assertIn("no model is set (--chart_confidence_model, or chart_confidence.npz in a model repository)",
                      result)
        self.assertEqual(out.count("\n"), 1)
        result, out = self._run(chart_confidence_model=str(self.folder / "missing.npz"),
                                segmentation_model="segmentation.pt")
        self.assertIn("model file not found", result)
        self.assertEqual(out.count("\n"), 1)

    def test_the_model_of_the_repository(self):
        with patch("modules.Confidence.model.fetch_chart_confidence_model", return_value=str(self.model)) as fetch:
            result, _ = self._run(segmentation_model_repo="owner/repo/models/seg.pt", segmentation_model_token="tok")
        self.assertIsInstance(result, ChartConfidence)
        self.assertEqual(fetch.call_args.args, ("owner/repo", "tok"))      # the default file of the repository

    def test_a_local_file_wins_over_the_repository(self):
        with patch("modules.Confidence.model.fetch_chart_confidence_model") as fetch:
            result, _ = self._run(chart_confidence_model=str(self.model), segmentation_model_repo="owner/repo")
        self.assertIsInstance(result, ChartConfidence)
        fetch.assert_not_called()

    def test_a_repository_without_the_model(self):
        with patch("modules.Confidence.model.fetch_chart_confidence_model", return_value=None):
            result, out = self._run(segmentation_model_repo="owner/repo")
        self.assertEqual(result, "not estimated - no model could be had from the repository "
                                 "owner/repo/chart_confidence.npz")
        self.assertEqual(out.count("\n"), 1)

    def test_the_reason_of_the_repository_is_told_in_the_one_line(self):
        def fetch(repo, token, reasons=None):
            reasons.append("it has no chart_confidence.npz")

        with patch("modules.Confidence.model.fetch_chart_confidence_model", side_effect=fetch):
            result, out = self._run(segmentation_model_repo="owner/repo")
        self.assertEqual(result, "not estimated - no model could be had from the repository "
                                 "owner/repo/chart_confidence.npz: it has no chart_confidence.npz")
        self.assertEqual(out.count("\n"), 1)

    def test_no_error_reaches_the_conversion(self):
        before = self.txt.read_bytes()
        for target in ("modules.Confidence.chart_confidence.estimate",
                       "modules.Confidence.model.fetch_chart_confidence_model"):
            with self.subTest(target=target), patch(target, side_effect=RuntimeError("boom")):
                values = ({"chart_confidence_model": str(self.model), "segmentation_model": "s.pt"}
                          if target.endswith("estimate") else {"segmentation_model_repo": "owner/repo"})
                result, out = self._run(**values)
                self.assertEqual(result, "not estimated - failed (RuntimeError('boom'))")
                self.assertIn("the chart confidence could not be estimated (RuntimeError('boom'))", out)
        self.assertEqual(self.txt.read_bytes(), before)

    def test_frames_that_are_no_arrays_do_not_stop_the_conversion(self):
        broken = type(self.frames)(probs="x", onset=None, rms=3)
        result, out = self._run(frames=broken, chart_confidence_model=str(self.model), segmentation_model="s.pt")
        self.assertTrue(result.startswith("not estimated - failed"))
        self.assertIn("Warning:", out)


class TestChartConfidenceInfoLine(unittest.TestCase):
    """The settings info file says what the estimate was, or why there is none."""

    def _info(self, result=None, **settings_values):
        with tempfile.TemporaryDirectory() as folder, _settings(**settings_values), \
                contextlib.redirect_stdout(io.StringIO()):
            us._write_settings_info_file(folder, None, None, chart_confidence_result=result)
            with open(os.path.join(folder, "ultrasinger_parameter.info"), encoding="utf-8") as f:
                return f.read()

    def test_off(self):
        self.assertIn("  Chart confidence:         off\n", self._info(chart_confidence=False))

    def test_no_model(self):
        self.assertIn("  Chart confidence:         not estimated (no model)\n", self._info())

    def test_estimated(self):
        lines = [LineConfidence(1, 0, 1.0, 2.0, 0.1, False, "one"), LineConfidence(2, 20, 3.0, 4.0, 0.8, True, "two"),
                 LineConfidence(3, 40, 5.0, 6.0, None, False, "three")]
        result = ChartConfidence(84.4, "yellow", lines, 81.0, 85.0, 0.5)
        info = self._info(result, chart_confidence_model="D:/Models/cc.npz")
        self.assertIn("  Chart confidence:         84% agreement with a hand-made chart expected (yellow), "
                      "1 of 2 lines doubtful (cc.npz)\n", info)

    def test_not_estimated(self):
        info = self._info("not estimated - the notes are not from a segmentation model",
                          segmentation_model_repo="owner/repo")
        self.assertIn("  Chart confidence:         not estimated - the notes are not from a segmentation model "
                      "(repository owner/repo/chart_confidence.npz)\n", info)

    def test_not_estimated_without_a_model_name_says_it_once(self):
        reason = "not estimated - no model is set (--chart_confidence_model, or chart_confidence.npz in a model repository)"
        info = self._info(reason, segmentation_model="D:/Models/seg.pt")
        self.assertIn(f"  Chart confidence:         {reason}\n", info)
        self.assertNotIn("(no model)", info)


class TestOptionLine(unittest.TestCase):
    def test_model_name(self):
        with _settings(chart_confidence_model="D:/Models/cc.npz"):
            self.assertEqual(us._chart_confidence_model_name(), "cc.npz")
        with _settings(segmentation_model_repo="owner/repo"):
            self.assertEqual(us._chart_confidence_model_name(), "repository owner/repo/chart_confidence.npz")
        with _settings():
            self.assertIsNone(us._chart_confidence_model_name())


class TestSegmentationFramesOfTheModel(unittest.TestCase):
    def test_frames_are_handed_on_and_never_cost_the_notes(self):
        from modules.Segmentation import segmenter

        class Analysis:
            rms = np.ones(4, np.float32)

        frames = segmenter._frames(np.zeros((4, 3)), np.zeros(4), Analysis())
        self.assertEqual(frames.probs.shape, (4, 3))
        self.assertIsNone(segmenter._frames(np.zeros((4, 3)), np.zeros(4), object()))
        self.assertIsNone(segmenter.ModelSegmentation([], "vocals.wav").frames)


if __name__ == "__main__":
    unittest.main()
