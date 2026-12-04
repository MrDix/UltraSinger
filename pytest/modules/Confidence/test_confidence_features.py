"""Tests for the features of the chart confidence estimator (modules.Confidence.features)."""

from __future__ import annotations

import math

import numpy as np
import pytest

from confidence_test_helpers import CHART, frames_for, write_chart
from modules.Confidence import features as F
from modules.Confidence import pipeline_numbers as pn


class TestConstants:
    def test_the_frame_grid_is_the_one_of_the_segmentation_model(self):
        segmentation = pytest.importorskip("modules.Segmentation.features")
        assert F.FRAME_S == segmentation.FRAME_S
        assert F.VOICED_CONFIDENCE == segmentation.VOICED_CONFIDENCE

    def test_feature_lists(self):
        assert len(set(F.SONG_FEATURES)) == len(F.SONG_FEATURES) == 80
        assert len(set(F.LINE_FEATURES)) == len(F.LINE_FEATURES) == 59 + 80
        assert list(F.SONG_FEATURES) == sorted(F.SONG_FEATURES)
        assert all(name.startswith("sc_") for name in F.LINE_FEATURES[len(F.LINE_OWN_FEATURES):])
        assert not any(name.startswith("tr_") for name in F.LINE_FEATURES + F.SONG_FEATURES)


class TestReadChart:
    def test_notes_lines_and_times(self, tmp_path):
        chart = F.read_chart(write_chart(tmp_path))
        assert chart.spans == [(0, 2), (3, 5), (6, 7)]
        assert chart.notes.shape == (8, 4)
        np.testing.assert_allclose(chart.notes[0], [1.0, 1.4, 60, 0])       # file pitch 12 is MIDI 60
        np.testing.assert_allclose(chart.notes[4], [3.4, 3.8, 64, 1])       # a freestyle note has no pitch
        assert chart.beats.tolist() == [0, 4, 10, 20, 24, 30, 44, 48]
        assert chart.line_text(0) == "one two three"
        assert chart.line_text(2) == "spoken"
        assert chart.line_text(0, max_words=2) == "one two ..."

    @pytest.mark.parametrize("version", ["", "#VERSION:1.0.0\n", "#VERSION:1.1.0\n", "#VERSION:1.2.0\n"])
    def test_a_byte_order_mark_and_the_pitch_in_every_format_version(self, tmp_path, version):
        text = "\ufeff" + CHART.replace("#VERSION:1.2.0\n", version)
        chart = F.read_chart(write_chart(tmp_path, text))
        assert chart.notes[0, 2] == 60  # the writer subtracts 48 from the MIDI pitch whatever the version
        assert len(chart.spans) == 3

    def test_the_pitch_is_the_one_the_writer_wrote(self):
        converter = pytest.importorskip("modules.Ultrastar.coverter.ultrastar_converter")
        assert converter.midi_note_to_ultrastar_note(60) + F.FILE_PITCH_BASE == 60

    def test_notes_without_a_length_are_left_out(self, tmp_path):
        chart = F.read_chart(write_chart(tmp_path, CHART.replace(": 4 4 14 two", ": 4 0 14 two")))
        assert len(chart.notes) == 7 and chart.spans[0] == (0, 1)

    @pytest.mark.parametrize("change", [
        lambda t: t.replace("#BPM:150", "#BPM:0"),
        lambda t: t.replace("#GAP:1000", "#GAP:1000\n#RELATIVE:YES"),
        lambda t: t.replace(": 0 4 12 one", "P1\n: 0 4 12 one"),
        lambda t: "#BPM:150\nE\n",
    ])
    def test_charts_the_estimator_does_not_rate(self, tmp_path, change):
        assert F.read_chart(write_chart(tmp_path, change(CHART))) is None

    def test_a_decimal_comma(self, tmp_path):
        chart = F.read_chart(write_chart(tmp_path, CHART.replace("#BPM:150", "#BPM:150,0")))
        assert chart.bpm == 150.0


class TestLineWindows:
    def test_a_window_ends_in_the_middle_of_the_gap_to_the_next_line(self, tmp_path):
        chart = F.read_chart(write_chart(tmp_path))
        windows = F.line_windows(chart.notes, chart.spans)
        np.testing.assert_allclose(windows[0], [850.0, 2750.0])    # 150 ms around the notes ...
        np.testing.assert_allclose(windows[1], [2850.0, 4550.0])
        # ... but a neighbouring line 200 ms away gets half of the gap
        close = np.array([[0.0, 1.0, 60, 0], [1.2, 2.0, 60, 0]])
        np.testing.assert_allclose(F.line_windows(close, [(0, 0), (1, 1)]), [[0.0, 1100.0], [1100.0, 2150.0]])


class TestChartFeatures:
    def _features(self, tmp_path, text=CHART, **kwargs):
        chart = F.read_chart(write_chart(tmp_path, text))
        _, f0_hz, f0_conf, frames = frames_for(**kwargs)
        return chart, F.chart_features(chart, f0_hz, f0_conf, frames.rms, frames.probs, frames.onset)

    def test_shapes_and_rated_lines(self, tmp_path):
        chart, features = self._features(tmp_path)
        assert features.song.shape == (len(F.SONG_FEATURES),) and features.song.dtype == np.float32
        assert features.lines.shape == (3, len(F.LINE_FEATURES))
        assert features.rated.tolist() == [True, True, False]    # the last line has freestyle notes only
        # every line carries the features of its song
        np.testing.assert_array_equal(features.lines[:, len(F.LINE_OWN_FEATURES):],
                                      np.tile(features.song, (3, 1)))

    def test_values_of_a_chart_that_follows_the_singing(self, tmp_path):
        chart, features = self._features(tmp_path)
        song = dict(zip(F.SONG_FEATURES, features.song))
        line = dict(zip(F.LINE_OWN_FEATURES, features.lines[0]))
        assert song["n_count"] == 8 and line["n_count"] == 3
        # sung C4 throughout; charted C4 (0.4 s), D4 (0.4 s, two semitones off), C4 (0.6 s)
        assert line["pt_hit1"] == pytest.approx(10 / 14, abs=0.02)
        assert dict(zip(F.LINE_OWN_FEATURES, features.lines[1]))["pt_hit1"] == pytest.approx(0.0)
        assert line["pt_voiced_in"] == pytest.approx(1.0, abs=0.05)
        assert line["mp_pp_in"] == pytest.approx(0.9, abs=0.02)
        assert line["n_gap_before"] == F.MAX_GAP_S and 0 < line["n_gap_after"] < 1
        assert song["n_free_time"] == pytest.approx(1.2 / 3.4, abs=1e-6)
        assert 0 <= song["pt_voiced_outside_share"] <= 1

    def test_a_note_on_the_sung_pitch_hits(self, tmp_path):
        text = CHART.replace(": 4 4 14 two", ": 4 4 12 two")
        chart, features = self._features(tmp_path, text)
        line = dict(zip(F.LINE_OWN_FEATURES, features.lines[0]))
        assert line["pt_hit1"] == pytest.approx(1.0) and line["pt_dev_mean"] == pytest.approx(0.0, abs=0.05)
        assert line["pt_octoff"] == pytest.approx(0.0)

    def test_no_note_with_a_pitch(self, tmp_path):
        text = "\n".join(line if not line.startswith(":") else "F" + line[1:] for line in CHART.splitlines())
        chart, features = self._features(tmp_path, text)
        assert len(chart.notes) == 8 and features is None

    def test_a_single_line_and_a_silent_vocal(self, tmp_path):
        text = "#VERSION:1.2.0\n#BPM:150\n#GAP:0\n: 0 4 12 la\nE\n"
        chart, features = self._features(tmp_path, text, sung=())
        assert chart.spans == [(0, 0)] and features.lines.shape[0] == 1
        line = dict(zip(F.LINE_OWN_FEATURES, features.lines[0]))
        assert math.isnan(line["pt_hit1"]) and math.isnan(line["pt_std_mean"])      # no sung frame to compare with
        assert line["pt_unvoiced_notes"] == 1.0 and line["pt_voiced_in"] == 0.0
        assert line["n_gap_before"] == line["n_gap_after"] == F.MAX_GAP_S
        assert math.isnan(line["n_int_mean"])                                       # one note has no interval
        assert np.isfinite(features.song[F.SONG_FEATURES.index("n_count")])

    def test_arrays_of_other_lengths_are_cut_or_filled(self, tmp_path):
        chart = F.read_chart(write_chart(tmp_path))
        _, f0_hz, f0_conf, frames = frames_for()
        whole = F.chart_features(chart, f0_hz, f0_conf, frames.rms, frames.probs, frames.onset)
        longer = F.chart_features(chart, np.r_[f0_hz, [0, 0]], np.r_[f0_conf, [0, 0]], np.r_[frames.rms, [0, 0, 0]],
                                  frames.probs, frames.onset)
        np.testing.assert_array_equal(whole.lines, longer.lines)
        shorter = F.chart_features(chart, f0_hz[:-40], f0_conf[:-40], frames.rms[:-40], frames.probs, frames.onset)
        assert shorter.lines.shape == whole.lines.shape

    def test_a_note_after_the_end_of_the_audio(self, tmp_path):
        chart = F.read_chart(write_chart(tmp_path, CHART.replace("F 48 4 0 ken", ": 4800 4 0 late")))
        _, f0_hz, f0_conf, frames = frames_for()
        features = F.chart_features(chart, f0_hz, f0_conf, frames.rms, frames.probs, frames.onset)
        assert features.lines.shape[0] == 3 and features.rated.tolist() == [True, True, True]

    def test_empty_model_output_is_an_error(self, tmp_path):
        chart = F.read_chart(write_chart(tmp_path))
        with pytest.raises(ValueError):
            F.chart_features(chart, [], [], [], np.zeros((0, 3)), np.zeros(0))

    def test_the_model_output_counts_with_the_precision_it_was_trained_with(self, tmp_path):
        chart = F.read_chart(write_chart(tmp_path))
        _, f0_hz, f0_conf, frames = frames_for()
        a = F.chart_features(chart, f0_hz, f0_conf, frames.rms, frames.probs, frames.onset)
        b = F.chart_features(chart, f0_hz, f0_conf, frames.rms, frames.probs.astype(np.float16).astype(np.float64),
                             frames.onset.astype(np.float16))
        np.testing.assert_array_equal(a.lines, b.lines)


class TestOnFrameGrid:
    def test_grid(self):
        assert F.on_frame_grid(np.arange(100) * 0.016 + 0.008)
        assert not F.on_frame_grid(np.arange(100) * 0.01)
        assert not F.on_frame_grid([0.0, 0.016])
        assert not F.on_frame_grid([])


class TestPipelineFeatures:
    def test_nothing_noted(self):
        f = F.pipeline_features({})
        assert set(f) == set(F.PIPELINE_FEATURES)
        assert f["lg_has_lyrics"] == 0 and f["lg_has_synced"] == 0 and f["lg_lead_used"] == 0
        assert f["lg_unpitched"] == 0 and f["lg_transcribed_again"] == 0
        for name in ("lg_words_aligned", "lg_words_trimmed", "lg_well_tracked", "lg_score_medium", "lg_lang_conf",
                     "lg_lang_en", "lg_lead_keeps", "lg_octave_moved", "lg_synced_confirmed", "lg_phoneme_starts"):
            assert math.isnan(f[name]), name

    def test_the_numbers_of_a_conversion(self):
        f = F.pipeline_features({
            pn.REFERENCE_ALIGNMENT: (190, 200), pn.SYNCED_LYRICS_FOUND: (), pn.SYNCED_LYRICS_CHECK: (27, 30),
            pn.LYRICS_ALIGNMENT: (24, 30), pn.WORDS_TRIMMED: (20,), pn.MODEL_SEGMENTATION: (400, 40, 300, 320),
            pn.PITCH_REFINED: (20,), pn.PITCH_KEPT: (60,), pn.GLOBAL_CONSENSUS: (4,), pn.OCTAVE_CONSISTENCY: (6,),
            pn.GAME_SCORE: (90.5, 81.25, 60.0), pn.LEAD_VOCAL_USED: (93.0,), pn.LANGUAGE_DETECTED: ("en", 97.0),
            pn.HEARD_WORD_STARTS: (5,), pn.UNPITCHED_NOTES: (8, 400), pn.TRANSCRIBED_AGAIN: (2,),
            pn.PHONEME_WORD_STARTS: (10,)})
        expected = {
            "lg_has_lyrics": 1, "lg_has_synced": 1, "lg_synced_confirmed": 0.9, "lg_lines_at_lrc_time": 0.8,
            "lg_words_aligned": 0.95, "lg_words_trimmed": 0.1, "lg_well_tracked": 0.75,
            "lg_notes_per_syllable": 1.25, "lg_freestyle": 0.1, "lg_pitch_refined": 0.05, "lg_pitch_kept": 0.15,
            "lg_octave_moved": 0.025, "lg_score_easy": 90.5, "lg_score_medium": 81.25, "lg_score_hard": 60.0,
            "lg_lead_used": 1, "lg_lead_keeps": 93.0, "lg_lang_conf": 97.0, "lg_lang_en": 1,
            "lg_words_moved_to_heard": 0.025, "lg_unpitched": 0.02, "lg_transcribed_again": 2,
            "lg_phoneme_starts": 0.05}
        assert f == pytest.approx(expected)

    def test_a_lead_stem_that_was_not_used_and_another_language(self):
        f = F.pipeline_features({pn.LEAD_VOCAL_UNUSED: (41.0,), pn.LANGUAGE_DETECTED: ("de", 80.0),
                                 pn.MODEL_SEGMENTATION: (100, 0, 90, 100)})
        assert f["lg_lead_used"] == 0 and f["lg_lead_keeps"] == 41.0 and f["lg_lang_en"] == 0
        assert f["lg_octave_moved"] == 0 and math.isnan(f["lg_pitch_refined"])   # no octave step told of a move

    def test_numbers_that_are_none_do_not_stop_it(self):
        f = F.pipeline_features({pn.GAME_SCORE: ("x",), pn.REFERENCE_ALIGNMENT: (3, 0), pn.LANGUAGE_DETECTED: ()})
        assert math.isnan(f["lg_score_easy"]) and math.isnan(f["lg_score_hard"])
        assert f["lg_words_aligned"] == 1 and math.isnan(f["lg_words_trimmed"])   # capped at 1

    def test_aligned_share_is_capped_for_character_units(self):
        # e.g. lyrics without spaces: characters aligned, whitespace words counted
        f = F.pipeline_features({pn.REFERENCE_ALIGNMENT: (40, 6)})
        assert f["lg_words_aligned"] == 1.0


class TestPipelineNumbers:
    def test_noted_numbers_and_reset(self):
        pn.reset()
        pn.note(pn.WORDS_TRIMMED, 3)
        pn.note(pn.WORDS_TRIMMED, 7)
        pn.note(pn.SYNCED_LYRICS_FOUND)
        assert pn.snapshot() == {pn.WORDS_TRIMMED: (7,), pn.SYNCED_LYRICS_FOUND: ()}
        snapshot = pn.snapshot()
        pn.reset()
        assert pn.snapshot() == {} and snapshot[pn.WORDS_TRIMMED] == (7,)

    @pytest.mark.parametrize("share", [0.0, 0.004, 0.005, 0.125, 0.505, 0.93, 0.995, 1.0, 1.8])
    def test_percent_is_the_number_a_line_shows(self, share):
        assert pn.percent(share) == float(f"{share:.0%}"[:-1])

    def test_percent_of_no_number(self):
        assert math.isnan(pn.percent(None))
