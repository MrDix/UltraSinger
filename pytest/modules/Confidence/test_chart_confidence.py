"""Tests for rating a finished chart (modules.Confidence.chart_confidence)."""

from __future__ import annotations

import json
import re
from unittest.mock import patch

import numpy as np
import pytest

from confidence_test_helpers import CHART, Pitched, frames_for, tiny_model, write_chart
from modules.Confidence import chart_confidence as cc
from modules.Confidence import pipeline_numbers as pn
from modules.Confidence.features import read_chart

ON_PITCH = CHART.replace(": 4 4 14 two", ": 4 4 12 two")   # line 1 follows the singing, line 2 does not


def _plain(text: str) -> str:
    return re.sub(r"\x1b\[[0-9;]*m", "", text)


@pytest.fixture
def song(tmp_path):
    txt = write_chart(tmp_path, ON_PITCH)
    model = tmp_path / "chart_confidence.npz"
    tiny_model().save(model)
    times, f0_hz, f0_conf, frames = frames_for()
    return txt, str(model), Pitched(times, f0_hz, f0_conf), frames


class TestRate:
    def test_song_and_lines(self, tmp_path):
        chart = read_chart(write_chart(tmp_path, ON_PITCH))
        _, f0_hz, f0_conf, frames = frames_for()
        result = cc.rate(chart, tiny_model(), f0_hz, f0_conf, frames)
        assert [line.line for line in result.lines] == [1, 2, 3]
        assert [line.start_beat for line in result.lines] == [0, 20, 44]
        assert result.lines[0].risk == pytest.approx(1 / (1 + np.e ** 2)) and not result.lines[0].doubtful
        assert result.lines[1].risk == pytest.approx(1 / (1 + np.e ** -2)) and result.lines[1].doubtful
        assert result.lines[2].risk is None and not result.lines[2].doubtful     # only freestyle notes: not rated
        assert result.rated == 2 and [line.line for line in result.doubtful] == [2]
        assert result.lines[1].text == "four five six"
        assert result.lines[0].start_s == pytest.approx(1.0) and result.lines[0].end_s == pytest.approx(2.6)
        assert 0 <= result.agreement_pct <= 100 and result.light in ("green", "yellow", "red")
        assert result.summary().endswith("1 of 2 lines doubtful")

    def test_the_light_follows_the_thresholds_of_the_model(self, tmp_path):
        chart = read_chart(write_chart(tmp_path, ON_PITCH))
        _, f0_hz, f0_conf, frames = frames_for()
        agreement = cc.rate(chart, tiny_model(), f0_hz, f0_conf, frames).agreement_pct
        for red, yellow, light in ((agreement, 100, "red"), (0, agreement, "yellow"), (0, agreement - 1, "green")):
            assert cc.rate(chart, tiny_model(red, yellow), f0_hz, f0_conf, frames).light == light

    def test_a_chart_without_a_pitched_note(self, tmp_path):
        text = "\n".join(line if not line.startswith(":") else "F" + line[1:] for line in CHART.splitlines())
        chart = read_chart(write_chart(tmp_path, text))
        _, f0_hz, f0_conf, frames = frames_for()
        assert cc.rate(chart, tiny_model(), f0_hz, f0_conf, frames) is None


class TestEstimate:
    def test_summary_and_file_next_to_the_chart(self, song, capsys):
        txt, model, pitched, frames = song
        before = txt.read_bytes()
        result = cc.estimate(str(txt), model, pitched, frames, {pn.GAME_SCORE: (90.0, 80.0, 60.0)})
        out = _plain(capsys.readouterr().out)
        assert isinstance(result, cc.ChartConfidence)
        assert re.search(r"Chart confidence: about \d+% agreement with a hand-made chart expected - "
                         r"(green|yellow|red)\n", out)
        assert 'Chart confidence: 1 of 2 lines are doubtful (line number and first words): 2 "four five six"\n' in out
        assert txt.read_bytes() == before                                    # the chart is never changed
        sidecar = txt.with_name("Nobody - Test [Confidence].json")
        assert sorted(p.name for p in txt.parent.iterdir()) == ["Nobody - Test [Confidence].json",
                                                                "Nobody - Test.txt", "chart_confidence.npz"]
        data = json.loads(sidecar.read_text(encoding="utf-8"))
        assert set(data) == {"schema", "chart", "agreement_pct", "light", "thresholds", "lines_rated",
                             "lines_doubtful", "lines", "model"}
        assert data["schema"] == cc.SIDECAR_SCHEMA == 1 and data["chart"] == "Nobody - Test.txt"
        assert data["light"] == result.light and data["agreement_pct"] == round(result.agreement_pct, 1)
        assert data["thresholds"] == {"red_at_most": 70.0, "yellow_at_most": 80.0, "doubtful_line_from": 0.5}
        assert (data["lines_rated"], data["lines_doubtful"]) == (2, 1)
        assert [set(line) for line in data["lines"]] == [{"line", "start_beat", "start_s", "end_s", "risk",
                                                          "doubtful", "text"}] * 3
        assert data["lines"][1] == {"line": 2, "start_beat": 20, "start_s": 3.0, "end_s": 4.4,
                                    "risk": round(1 / (1 + np.e ** -2), 4), "doubtful": True, "text": "four five six"}
        assert data["lines"][2]["risk"] is None and data["lines"][2]["doubtful"] is False
        assert data["model"] == {"feature_schema": 1, "trained_on": "2000-01-01", "songs": 3, "lines": 9}

    def test_no_doubtful_line(self, song, capsys):
        txt, _, pitched, frames = song
        model = txt.parent / "strict.npz"
        tiny_model(line_flag=0.95).save(model)
        result = cc.estimate(str(txt), str(model), pitched, frames)
        assert result.doubtful == []
        assert "Chart confidence: none of the 2 lines is doubtful\n" in _plain(capsys.readouterr().out)

    def test_many_doubtful_lines_are_cut_short_in_the_log(self, capsys):
        lines = [cc.LineConfidence(i + 1, i * 10, float(i), float(i) + 1, 0.9, True, f"line {i + 1}")
                 for i in range(20)]
        cc.print_summary(cc.ChartConfidence(55.0, "red", lines, 70, 80, 0.5))
        out = _plain(capsys.readouterr().out)
        assert "20 of 20 lines are doubtful" in out and '12 "line 12" and 8 more\n' in out and '13 "line 13"' not in out

    @pytest.mark.parametrize("case, reason", [
        ("no_frames", "the notes are not from a segmentation model"),
        ("other_grid", "the pitch track of the vocal has other frames"),
        ("no_pitch", "the pitch track of the vocal has other frames"),
        ("no_model", "model file not found"),
        ("bad_model", "is not a chart confidence model file"),
        ("no_notes", "the chart has no notes the estimator can rate"),
        ("no_pitched", "the chart has no note with a pitch"),
    ])
    def test_one_line_tells_why_there_is_no_estimate(self, song, capsys, case, reason):
        txt, model, pitched, frames = song
        if case == "no_frames":
            frames = None
        elif case == "other_grid":
            pitched = Pitched(np.arange(800) * 0.01, pitched.frequencies[:800], pitched.confidence[:800])
        elif case == "no_pitch":
            pitched = None
        elif case == "no_model":
            model = str(txt.parent / "missing.npz")
        elif case == "bad_model":
            (txt.parent / "bad.npz").write_text("x", encoding="utf-8")
            model = str(txt.parent / "bad.npz")
        elif case == "no_notes":
            txt.write_text("#BPM:150\nE\n", encoding="utf-8")
        elif case == "no_pitched":
            txt.write_text(ON_PITCH.replace("\n: ", "\nF "), encoding="utf-8")
        result = cc.estimate(str(txt), model, pitched, frames)
        out = _plain(capsys.readouterr().out)
        assert isinstance(result, str) and result.startswith("not estimated - ") and reason in result
        assert out.count("\n") == 1 and out.startswith("[UltraSinger] Chart confidence: not estimated - ")
        assert not cc.sidecar_path(txt).exists()

    def test_an_error_inside_never_reaches_the_conversion(self, song, capsys):
        txt, model, pitched, frames = song
        before = txt.read_bytes()
        with patch.object(cc, "rate", side_effect=RuntimeError("boom")):
            result = cc.estimate(str(txt), model, pitched, frames)
        assert result == "not estimated - failed (RuntimeError('boom'))"
        assert "the chart confidence could not be estimated (RuntimeError('boom'))" in _plain(capsys.readouterr().out)
        assert txt.read_bytes() == before and not cc.sidecar_path(txt).exists()

    def test_a_file_that_cannot_be_written_is_a_warning(self, song, capsys):
        txt, model, pitched, frames = song
        with patch.object(cc, "write_sidecar", side_effect=OSError("read-only")):
            result = cc.estimate(str(txt), model, pitched, frames)
        assert isinstance(result, cc.ChartConfidence)
        assert "the chart confidence file could not be written" in _plain(capsys.readouterr().out)

    def test_without_the_file(self, song):
        txt, model, pitched, frames = song
        assert isinstance(cc.estimate(str(txt), model, pitched, frames, sidecar=False), cc.ChartConfidence)
        assert not cc.sidecar_path(txt).exists()

    def test_nan_in_the_inputs(self, song):
        txt, model, pitched, frames = song
        pitched.frequencies[100:130] = [float("nan")] * 30
        frames.rms[50:60] = np.nan
        result = cc.estimate(str(txt), model, pitched, frames, sidecar=True)
        assert isinstance(result, cc.ChartConfidence)
        json.loads(cc.sidecar_path(txt).read_text(encoding="utf-8"))   # plain JSON, no NaN in it
        assert "NaN" not in cc.sidecar_path(txt).read_text(encoding="utf-8")


class TestSidecarPath:
    def test_name(self, tmp_path):
        assert cc.sidecar_path(tmp_path / "Artist - Title.txt") == tmp_path / "Artist - Title [Confidence].json"
        assert cc.sidecar_path(tmp_path / "A.B - C.txt").name == "A.B - C [Confidence].json"
