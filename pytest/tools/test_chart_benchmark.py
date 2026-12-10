"""Tests for tools/chart_benchmark.py — generated chart vs reference chart.

Everything runs on small synthetic charts and synthetic pitch data; no audio
is processed and UltraSinger itself is never started.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "tools"))

import chart_benchmark as cb  # noqa: E402
from chart_benchmark import ChartNote, SungPitch  # noqa: E402


# ── helpers ──────────────────────────────────────────────────────────────────

def _note(start, end, midi, kind=":", word="la"):
    return ChartNote(float(start), float(end), midi, kind, word)


def _melody(n=40, step_ms=500, dur_ms=400, base=60):
    """Simple alternating melody: n notes, one every step_ms."""
    return [_note(i * step_ms, i * step_ms + dur_ms, base + (i % 5)) for i in range(n)]


def _sung_from(notes, shift_ms=0.0, hop_s=0.016):
    """Confident sung pitch exactly on the given notes, shifted in time."""
    times, midi = [], []
    for n in notes:
        if not n.pitched:
            continue
        t = (n.start_ms + shift_ms) / 1000.0
        while t < (n.end_ms + shift_ms) / 1000.0:
            times.append(t)
            midi.append(float(n.midi))
            t += hop_s
    return SungPitch(np.array(times), np.array(midi))


def _write_chart(path: Path, notes_lines: list[str], bpm="300", gap="1000",
                 extra_headers: list[str] | None = None) -> Path:
    head = ["#TITLE:Title", "#ARTIST:Artist", "#MP3:song.mp3", f"#BPM:{bpm}", f"#GAP:{gap}"]
    path.write_text("\n".join(head + (extra_headers or []) + notes_lines + ["E"]), encoding="utf-8")
    return path


def _note_lines(count, pitch=60, length=2, step=4):
    return [f": {i * step} {length} {pitch + (i % 3)} la" for i in range(count)]


# ── basic helpers ────────────────────────────────────────────────────────────

class TestFold:
    def test_octaves_fold_to_zero(self):
        assert cb.fold(12) == 0
        assert cb.fold(-24) == 0

    def test_small_differences_unchanged(self):
        assert cb.fold(1) == 1
        assert cb.fold(-1) == -1

    def test_range(self):
        vals = cb.fold(np.arange(-30, 30))
        assert vals.min() >= -6 and vals.max() < 6


class TestFrameGrid:
    def test_marks_note_frames(self):
        g = cb.frame_grid([_note(100, 200, 64)], 50)
        assert np.isnan(g[9]) and g[10] == 64 and g[19] == 64 and np.isnan(g[20])

    def test_freestyle_excluded_from_pitched_grid(self):
        g = cb.frame_grid([_note(0, 100, 64, kind="F")], 20)
        assert np.isnan(g).all()

    def test_freestyle_grid(self):
        g = cb.frame_grid([_note(0, 100, 64, kind="R")], 20, cb.FREESTYLE_TYPES)
        assert not np.isnan(g[:10]).any()

    def test_negative_times_clipped(self):
        g = cb.frame_grid([_note(-100, 50, 60)], 20)
        assert g[0] == 60 and g[4] == 60 and np.isnan(g[5])


class TestLoadChart:
    def test_legacy_pitch_and_timing(self, tmp_path):
        p = _write_chart(tmp_path / "a.txt", [": 0 4 60 Hel", ": 4 4 62 lo"], bpm="300", gap="1000")
        notes = cb.load_chart(p)
        assert [n.midi for n in notes] == [60, 62]
        # 300 header BPM -> 1200 beats/min -> 50 ms per beat
        assert notes[0].start_ms == pytest.approx(1000)
        assert notes[0].end_ms == pytest.approx(1200)
        assert notes[1].word == "lo"

    def test_relative_format_pitch(self, tmp_path):
        p = _write_chart(tmp_path / "a.txt", [": 0 4 0 la"], extra_headers=["#VERSION:1.2.0"])
        assert cb.load_chart(p)[0].midi == 48

    def test_relative_beats(self, tmp_path):
        # #RELATIVE:YES: beats count from the line start; "- 8 10" moves it to beat 10
        p = _write_chart(tmp_path / "a.txt", [": 0 4 60 one", "- 8 10", ": 0 4 62 two"],
                         extra_headers=["#RELATIVE:YES"])
        assert [n.start_ms for n in cb.load_chart(p)] == [pytest.approx(1000), pytest.approx(1500)]


# ── metrics ──────────────────────────────────────────────────────────────────

class TestChartMetrics:
    def test_identical_charts(self):
        ref = _melody()
        m = cb.chart_metrics(ref, list(ref))
        assert m["chart_agreement_pct"] == 100.0
        assert m["onset_hit_50_pct"] == 100.0
        assert m["onset_precision_100_pct"] == 100.0
        assert m["note_count_ratio"] == 1.0
        assert m["extra_time_pct"] == 0.0

    def test_octave_shift_is_ignored(self):
        ref = _melody()
        gen = [_note(n.start_ms, n.end_ms, n.midi - 12) for n in ref]
        assert cb.chart_metrics(ref, gen)["chart_agreement_pct"] == 100.0
        assert cb.chart_metrics(ref, gen)["octave_agree_pct"] == 100.0  # the whole chart moved

    def test_notes_in_another_octave_lower_octave_agreement(self):
        ref = _melody()  # 40 notes of equal length
        gen = [_note(n.start_ms, n.end_ms, n.midi + (12 if i % 10 == 0 else 0)) for i, n in enumerate(ref)]
        m = cb.chart_metrics(ref, gen)
        assert m["chart_agreement_pct"] == 100.0  # octaves are folded here...
        assert m["octave_agree_pct"] == 90.0  # ...but 4 of 40 notes jump an octave
        assert "octave_agree_pct" in cb.SUMMARY_METRICS

    def test_no_octave_agreement_without_agreeing_notes(self):
        ref = _melody()
        gen = [_note(n.start_ms, n.end_ms, n.midi + 3) for n in ref]
        assert cb.chart_metrics(ref, gen)["octave_agree_pct"] is None

    def test_wrong_pitch_lowers_agreement(self):
        ref = _melody()
        gen = [_note(n.start_ms, n.end_ms, n.midi + 3) for n in ref]
        m = cb.chart_metrics(ref, gen)
        assert m["chart_agreement_pct"] == 0.0
        assert m["ref_coverage_pct"] == 100.0

    def test_late_onsets(self):
        ref = _melody()
        gen = [_note(n.start_ms + 150, n.end_ms + 150, n.midi) for n in ref]
        m = cb.chart_metrics(ref, gen)
        assert m["onset_hit_100_pct"] == 0.0
        assert m["chart_agreement_pct"] < 100.0

    def test_extra_notes_count_as_extra_time(self):
        ref = _melody(n=10)
        gen = list(ref) + [_note(10_000, 12_000, 60)]
        m = cb.chart_metrics(ref, gen)
        assert m["extra_time_pct"] > 0
        assert m["onset_precision_100_pct"] < 100.0

    def test_freestyle_charted_as_melody(self):
        ref = _melody(n=4) + [_note(3000, 4000, 60, kind="F")]
        gen = _melody(n=4) + [_note(3000, 4000, 60)]
        assert cb.chart_metrics(ref, gen)["freestyle_charted_pct"] == 100.0

    def test_generated_freestyle_is_not_pitched(self):
        ref = _melody(n=4)
        gen = [_note(n.start_ms, n.end_ms, n.midi, kind="F") for n in ref]
        m = cb.chart_metrics(ref, gen)
        assert m["gen_notes"] == 0
        assert m["chart_agreement_pct"] == 0.0
        assert m["median_note_ms"] is None

    def test_empty_generated_chart(self):
        m = cb.chart_metrics(_melody(n=4), [])
        assert m["onset_hit_100_pct"] == 0.0
        assert m["note_count_ratio"] == 0.0

    def test_vocal_metrics(self):
        ref = _melody()
        sung = _sung_from(ref)
        m = cb.chart_metrics(ref, list(ref), sung)
        assert m["oracle_pitch_pct"] == 100.0
        assert m["vocal_hits_ref_pct"] == 100.0
        assert m["vocal_hits_gen_pct"] == 100.0


class TestPrecisionMetrics:
    def test_identical_charts(self):
        m = cb.chart_metrics(_melody(), _melody())
        assert m["chart_precision_pct"] == 100.0
        assert m["chart_f1_pct"] == 100.0

    def test_longer_notes_lower_precision_not_agreement(self):
        ref = _melody(n=10, step_ms=500, dur_ms=200)
        gen = [_note(n.start_ms, n.start_ms + 400, n.midi) for n in ref]  # twice as long
        m = cb.chart_metrics(ref, gen)
        assert m["chart_agreement_pct"] == 100.0
        assert m["chart_precision_pct"] == 50.0
        assert m["chart_f1_pct"] == pytest.approx(66.7)

    def test_extra_note_lowers_precision(self):
        ref = _melody(n=10, step_ms=500, dur_ms=400)  # 4000 ms of notes
        gen = list(ref) + [_note(10_000, 14_000, 60)]  # 4000 ms more, no reference there
        m = cb.chart_metrics(ref, gen)
        assert m["chart_agreement_pct"] == 100.0
        assert m["chart_precision_pct"] == 50.0

    def test_wrong_pitch_lowers_both(self):
        ref = _melody()
        gen = [_note(n.start_ms, n.end_ms, n.midi + 3) for n in ref]
        m = cb.chart_metrics(ref, gen)
        assert m["chart_precision_pct"] == 0.0
        assert m["chart_f1_pct"] == 0.0

    def test_no_generated_pitched_notes(self):
        m = cb.chart_metrics(_melody(n=4), [])
        assert m["chart_precision_pct"] is None
        assert m["chart_f1_pct"] is None

    def test_in_summary_and_report(self):
        rows = [{"id": "song_001", "status": "ok", "chart_agreement_pct": 70.0,
                 "chart_precision_pct": 60.0, "chart_f1_pct": 64.6}]
        summary = cb.summarize(rows)
        assert summary["median"]["chart_precision_pct"] == 60.0
        assert summary["median"]["chart_f1_pct"] == 64.6
        md = cb.format_summary_md("base", summary, rows)
        assert "chart_precision_pct" in md and "chart_f1_pct" in md
        assert any(k == "chart_f1_pct" for k, *_ in cb.compare_summaries(summary, summary))


class TestAppendedVoice:
    """A second voice listed after the end of the song (flattened duet)."""
    DURATION_MS = 22_000
    SHIFT_MS = 23_000

    def _duet(self):
        # voice 1 sings 1.0-10.5 s, voice 2 11.0-20.5 s; the chart appends voice 2 at 34 s
        v1 = [_note(1000 + 400 * k, 1300 + 400 * k, 60 + k % 5) for k in range(24)]
        v2 = [_note(11000 + 400 * k, 11300 + 400 * k, 64 + k % 3) for k in range(24)]
        return v1, v2, cb.shift_notes(v2, self.SHIFT_MS)

    def test_split(self):
        v1, _, appended = self._duet()
        song, late = cb.split_appended_voice(v1 + appended, self.DURATION_MS)
        assert song == v1 and late == appended

    def test_no_split_without_duration_or_for_a_few_late_notes(self):
        v1, _, appended = self._duet()
        assert cb.split_appended_voice(v1 + appended, None)[1] == []
        assert cb.split_appended_voice(v1 + appended[:3], self.DURATION_MS)[1] == []

    def test_offset_fit(self):
        v1, v2, appended = self._duet()
        offset, fit = cb.fit_appended_offset(appended, _sung_from(v1 + v2), self.DURATION_MS)
        assert abs(offset + self.SHIFT_MS) <= 20
        assert fit > 0.9

    def test_metrics_accept_either_voice(self):
        v1 = [_note(1000 + 500 * k, 1400 + 500 * k, 60) for k in range(10)]
        v2 = [_note(n.start_ms, n.end_ms, 67) for n in v1]
        for n in v2:
            n.voice = 1
        gen = [_note(n.start_ms, n.end_ms, 60 if k % 2 else 67) for k, n in enumerate(v1)]
        m = cb.chart_metrics(v1 + v2, gen, _sung_from(v1))
        assert m["chart_agreement_pct"] == 100.0
        assert m["chart_precision_pct"] == 100.0
        assert m["ref_coverage_pct"] == 100.0
        assert m["vocal_hits_ref_pct"] == 100.0
        assert cb.chart_metrics(v1, gen)["chart_agreement_pct"] == 50.0  # one voice only

    def test_octave_agreement_fits_any_agreeing_voice(self):
        v1 = [_note(1000 + 500 * k, 1400 + 500 * k, 60) for k in range(10)]
        v2 = [_note(n.start_ms, n.end_ms, 72) for n in v1[:5]]  # an octave above voice 1
        for n in v2:
            n.voice = 1
        gen = [_note(n.start_ms, n.end_ms, 72 if k < 5 else 60) for k, n in enumerate(v1)]
        # every generated note is in the octave of a voice it agrees with
        assert cb.chart_metrics(v1 + v2, gen)["octave_agree_pct"] == 100.0
        assert cb.chart_metrics(v1, gen)["octave_agree_pct"] == 50.0  # voice 1 alone

    def _run(self, tmp_path, appended_pitch=None, sing_voice2=True, text="la", gen_break=False,
             confidence=0.95):
        """Reference with voice 2 appended after a 22 s song; generated chart = what is sung."""
        v1 = [f": {20 + 8 * k} 6 {60 + k % 5} {text}" for k in range(24)]
        v2_pitch = [appended_pitch if appended_pitch is not None else 64 + k % 3 for k in range(24)]
        v2 = [f": {220 + 8 * k} 6 {v2_pitch[k]} {text}" for k in range(24)]
        appended = [f": {220 + 8 * k + 460} 6 {v2_pitch[k]} {text}" for k in range(24)]
        ref_txt = _write_chart(tmp_path / "ref.txt", v1 + appended, gap="0")
        run = tmp_path / "run"
        song_out = run / "out" / "Artist - Title"
        (song_out / "cache").mkdir(parents=True)
        gen_lines = v1 + (["- 212"] if gen_break else []) + v2 if sing_voice2 else v1
        gen_txt = _write_chart(song_out / "Artist - Title.txt", gen_lines, gap="0")
        sung = _sung_from(cb.load_chart(gen_txt))
        times = sung.times.tolist() + [self.DURATION_MS / 1000]  # the pitch track spans the song
        (song_out / "cache" / "swiftf0_False.json").write_text(json.dumps(
            {"times": times, "frequencies": (440 * 2 ** ((sung.midi - 69) / 12)).tolist() + [0.0],
             "confidence": [confidence] * len(sung.times) + [0.0]}), encoding="utf-8")
        (run / "result.json").write_text(json.dumps({"returncode": 0, "seconds": 1, "txt": str(gen_txt)}),
                                         encoding="utf-8")
        return cb.evaluate_song({"id": "song_001", "txt": str(ref_txt)}, run, min_ref_fit=50, plots=False)

    def test_appended_voice_leaves_the_style_numbers_without_sung_frames(self, tmp_path):
        # the pitch track knows the song length but has no confident frame: no voice can be
        # fitted, yet the first voice's line still ends where the appended voice starts
        row = self._run(tmp_path, text=" word", confidence=0.1)
        assert row["status"] == "unreliable_reference" and "appended_voice" not in row
        assert row["ref_lines"] == 1
        assert row["median_line_ms_ref"] == 9500  # beats 20..210 at 50 ms, not the appended part
        assert row["notes_per_word_ref"] == 1.0

    def test_evaluate_folds_the_appended_voice_back(self, tmp_path):
        row = self._run(tmp_path)
        assert row["appended_voice"] == "folded"
        assert abs(row["appended_offset_ms"] + self.SHIFT_MS) <= 20
        # without the fold, half of the reference would lie after the song (~50 %)
        assert row["chart_agreement_pct"] >= 95.0
        assert row["chart_precision_pct"] >= 95.0

    def test_lyrics_of_an_appended_voice_are_not_compared(self, tmp_path):
        row = self._run(tmp_path, text=" word")  # leading space: every note is a word of its own
        assert row["appended_voice"] == "folded"
        assert row["ref_words"] == 24  # the first voice only, not the 24 words appended after the song
        assert row["ref_lines"] == 1 and row["line_count_ratio"] == 1.0  # the first voice's line only
        assert row["lyrics_agreement_pct"] >= 95.0

    def test_a_word_running_into_the_appended_voice_is_cut_at_its_start(self, tmp_path):
        # without spaces all syllables form one word that runs on into the appended part;
        # only its notes before the appended part count, so it is not half missing
        row = self._run(tmp_path, text="la")
        assert row["ref_words"] == 1
        assert row["lyrics_agreement_pct"] >= 95.0

    def test_line_running_into_the_appended_voice_is_cut(self, tmp_path):
        # the reference has no line break: its one line runs on into the appended voice
        row = self._run(tmp_path, text=" word", gen_break=True)
        assert row["appended_voice"] == "folded"
        assert row["ref_lines"] == 1 and row["gen_lines"] == 2
        assert row["notes_per_word_ref"] == 1.0  # the first voice's 24 notes on its 24 words
        # the appended part's start is moved onto voice 2 by its own offset
        assert row["line_start_250_pct"] == 100.0 and row["line_start_precision_500_pct"] == 100.0

    def test_evaluate_drops_an_appended_part_that_does_not_fit(self, tmp_path):
        row = self._run(tmp_path, appended_pitch=70, sing_voice2=False)
        assert row["appended_voice"] == "dropped"
        assert row["chart_agreement_pct"] >= 95.0  # scored on the song's own voice only

    def test_ordinary_song_has_no_appended_fields(self, tmp_path):
        lines = _note_lines(120)
        ref_txt = _write_chart(tmp_path / "ref.txt", lines)
        sung = _sung_from(cb.load_chart(ref_txt))
        p = tmp_path / "pitch.json"
        p.write_text(json.dumps({"times": sung.times.tolist() + [60.0],
                                 "frequencies": (440 * 2 ** ((sung.midi - 69) / 12)).tolist() + [0.0],
                                 "confidence": [0.95] * len(sung.times) + [0.0]}), encoding="utf-8")
        assert SungPitch.from_pitch_json(p).duration_s == 60.0
        assert cb.split_appended_voice(cb.load_chart(ref_txt), 60_000)[1] == []


class TestOffsetFit:
    def test_finds_shift(self):
        ref = _melody()
        sung = _sung_from(ref, shift_ms=200)
        offset, fit = cb.fit_reference_offset(ref, sung)
        assert abs(offset - 200) <= 20
        assert fit > 0.9

    def test_zero_shift(self):
        ref = _melody()
        offset, _ = cb.fit_reference_offset(ref, _sung_from(ref))
        assert abs(offset) <= 10

    def test_no_sung_frames(self):
        offset, fit = cb.fit_reference_offset(_melody(), SungPitch(np.array([]), np.array([])))
        assert offset == 0.0 and fit == 0.0


class TestSungPitch:
    def test_confidence_and_silence_filtered(self, tmp_path):
        p = tmp_path / "pitch.json"
        p.write_text(json.dumps({"times": [0.0, 0.1, 0.2], "frequencies": [440.0, 440.0, 10.0],
                                 "confidence": [0.9, 0.2, 0.9]}), encoding="utf-8")
        s = SungPitch.from_pitch_json(p)
        assert list(s.times) == [0.0]
        assert s.midi[0] == pytest.approx(69.0)


# ── lyrics ───────────────────────────────────────────────────────────────────

def _words(path, shift_ms=0.0):
    return [(w.text, round(w.start_ms)) for w in cb.load_words(path, shift_ms)]


def _word(text, *spans):
    return cb.ChartWord(text, [(float(a), float(b)) for a, b in spans])


class TestNormalizeWord:
    @pytest.mark.parametrize("raw, key", [("Don't", "dont"), ("Café", "cafe"), ("ÜBER!", "uber"),
                                          ("Straße", "strasse"), ("rock-n-roll", "rocknroll"), ("...", "")])
    def test_keys(self, raw, key):
        assert cb.normalize_word(raw) == key


class TestLoadWords:
    def test_leading_space_starts_a_word(self, tmp_path):
        p = _write_chart(tmp_path / "a.txt", [": 0 2 60 Hel", ": 2 2 60 lo", ": 4 2 60  world"])
        assert _words(p) == [("hello", 1000), ("world", 1200)]

    def test_trailing_space_ends_a_word(self, tmp_path):
        p = _write_chart(tmp_path / "a.txt", [": 0 2 60 Hel", ": 2 2 60 lo ", ": 4 2 60 world"])
        assert _words(p) == [("hello", 1000), ("world", 1200)]

    def test_line_break_ends_a_word(self, tmp_path):
        p = _write_chart(tmp_path / "a.txt", [": 0 2 60 one", "- 3", ": 4 2 60 two"])
        assert _words(p) == [("one", 1000), ("two", 1200)]

    def test_continuation_notes_extend_the_word(self, tmp_path):
        p = _write_chart(tmp_path / "a.txt", [": 0 2 60 mind", ": 2 2 62 ~", ": 4 2 64 ~ ", ": 6 2 60 again"])
        words = cb.load_words(p)
        assert [w.text for w in words] == ["mind", "again"]
        assert words[0].spans == [(1000, 1100), (1100, 1200), (1200, 1300)]

    def test_continuation_after_a_word_end_keeps_the_next_word_separate(self, tmp_path):
        p = _write_chart(tmp_path / "a.txt", [": 0 2 60 mind ", ": 2 2 62 ~", ": 4 2 60 again"])
        assert [w.text for w in cb.load_words(p)] == ["mind", "again"]

    def test_several_words_on_one_note_share_its_time(self, tmp_path):
        p = _write_chart(tmp_path / "a.txt", [": 0 4 60 ab cd "])
        words = cb.load_words(p)
        assert [w.text for w in words] == ["ab", "cd"]
        assert words[0].spans == [(1000, 1100)] and words[1].spans == [(1100, 1200)]

    def test_punctuation_only_and_shift(self, tmp_path):
        p = _write_chart(tmp_path / "a.txt", [": 0 2 60 Hi ", ": 2 2 60 !", "F 4 2 60  yo"])
        assert _words(p, shift_ms=-100) == [("hi", 900), ("yo", 1100)]

    def test_cp1252_text(self, tmp_path):
        p = tmp_path / "a.txt"
        p.write_bytes("\n".join(["#BPM:300", "#GAP:0", ": 0 2 60 sch\xf6n", "E"]).encode("cp1252"))
        assert _words(p) == [("schon", 0)]

    def test_relative_chart(self, tmp_path):
        p = _write_chart(tmp_path / "a.txt", [": 0 2 60 one", "- 3 10", ": 0 2 60 two", "- 4", ": 2 2 60 three"],
                         extra_headers=["#RELATIVE:YES"])
        assert _words(p) == [("one", 1000), ("two", 1500), ("three", 1800)]

    def test_syllable_notes_are_the_notes_with_a_text_of_their_own(self, tmp_path):
        p = _write_chart(tmp_path / "a.txt", [": 0 2 60 ba", ": 2 2 62 by ", ": 4 2 60 on", ": 6 2 62 ~", ": 8 2 64 ly",
                                             ": 10 2 60 ~ ", ": 12 2 60 mind", ": 14 2 62 ~ ", ": 16 2 60 oh"])
        assert [(w.text, w.syllables, len(w.spans)) for w in cb.load_words(p)] == \
            [("baby", 2, 2), ("only", 2, 4), ("mind", 1, 2), ("oh", 1, 1)]

    def test_no_syllable_count_for_words_that_share_a_note(self, tmp_path):
        p = _write_chart(tmp_path / "a.txt", [": 0 4 60 oh ba", ": 4 2 62 by ", ": 6 2 60 you"])
        assert [(w.text, w.syllables) for w in cb.load_words(p)] == [("oh", 0), ("baby", 0), ("you", 1)]


class TestAlignWords:
    def test_order_preserving(self):
        ref = [_word("a", (0, 100)), _word("b", (200, 300))]
        assert cb.align_words(ref, [_word("b", (0, 100)), _word("a", (200, 300))]) in ([(0, 1)], [(1, 0)])

    def test_missing_word_skipped(self):
        ref = [_word("a", (0, 100)), _word("b", (200, 300)), _word("c", (400, 500))]
        assert cb.align_words(ref, [_word("a", (0, 100)), _word("c", (400, 500))]) == [(0, 0), (2, 1)]

    def test_repeated_word_matched_to_the_closer_occurrence(self):
        ref = [_word("oh", (10_000, 10_200))]
        gen = [_word("oh", (0, 200)), _word("oh", (10_100, 10_300))]
        assert cb.align_words(ref, gen) == [(0, 1)]

    def test_empty(self):
        assert cb.align_words([], [_word("a", (0, 1))]) == []


class TestLyricsMetrics:
    def _ref(self):
        return [_word(t, (i * 500, i * 500 + 400)) for i, t in enumerate(["one", "two", "three", "four"])]

    def test_identical(self):
        m = cb.lyrics_metrics(self._ref(), self._ref())
        assert m["lyrics_agreement_pct"] == 100.0 and m["lyrics_agree_pct"] == 100.0
        assert m["lyrics_words_found_pct"] == 100.0 and m["word_start_100_pct"] == 100.0

    def test_words_one_note_late(self):
        ref = self._ref()
        gen = [_word("one", (0, 900))] + [_word(w.text, (w.spans[0][0] + 500, w.spans[0][1] + 500)) for w in ref[1:]]
        m = cb.lyrics_metrics(ref, gen)
        assert m["lyrics_agreement_pct"] == 25.0  # only "one" is under its notes
        assert m["lyrics_words_found_pct"] == 100.0
        assert m["word_start_250_pct"] == 25.0

    def test_missing_word_and_missing_notes(self):
        ref = self._ref()
        gen = [ref[0], ref[1], ref[3]]  # "three" neither sung nor charted
        m = cb.lyrics_metrics(ref, gen)
        assert m["lyrics_words_found_pct"] == 75.0
        assert m["lyrics_agreement_pct"] == 75.0
        assert m["lyrics_agree_pct"] == 100.0  # where both charts have a note, the text matches

    def test_wrong_word(self):
        ref = self._ref()
        gen = [ref[0], _word("too", ref[1].spans[0]), ref[2], ref[3]]
        m = cb.lyrics_metrics(ref, gen)
        assert m["lyrics_agreement_pct"] == 75.0 and m["lyrics_agree_pct"] == 75.0

    def test_no_reference_words(self):
        m = cb.lyrics_metrics([], self._ref())
        assert m["lyrics_agreement_pct"] is None and m["gen_words"] == 4
        assert m["syllable_notes_pct"] is None and m["syllable_extra_pct"] is None

    @staticmethod
    def _syllables(*words):
        """Words one after the other, each as (text, syllable notes, notes)."""
        out = []
        for k, (text, syllables, notes) in enumerate(words):
            spans = [(k * 1000 + i * 100, k * 1000 + i * 100 + 90) for i in range(notes)]
            out.append(cb.ChartWord(text, [(float(a), float(b)) for a, b in spans], syllables))
        return out

    def test_syllables_on_notes_of_their_own(self):
        ref = self._syllables(("baby", 2, 2), ("only", 2, 3), ("radio", 3, 3), ("love", 1, 1), ("mind", 1, 3))
        gen = self._syllables(("baby", 2, 2), ("only", 1, 3), ("radio", 2, 3), ("love", 1, 1), ("mind", 1, 3))
        m = cb.lyrics_metrics(ref, gen)
        assert m["syllable_notes_pct"] == pytest.approx(33.3, abs=0.1)  # "baby" of baby, only, radio
        assert m["syllable_extra_pct"] == 0.0
        assert cb.lyrics_metrics(ref, ref)["syllable_notes_pct"] == 100.0

    def test_a_word_cut_where_the_reference_sings_one_syllable(self):
        ref = self._syllables(("love", 1, 2), ("mind", 1, 2), ("baby", 2, 2))
        gen = self._syllables(("love", 2, 2), ("mind", 1, 2), ("baby", 3, 3))
        m = cb.lyrics_metrics(ref, gen)
        assert m["syllable_extra_pct"] == 50.0  # "love" of love and mind
        assert m["syllable_notes_pct"] == 0.0  # more syllable notes than the reference are not the same either

    def test_a_word_cut_short_has_no_known_syllable_notes(self):
        """The words before a second voice that is appended to the chart: a word that loses notes there
        may have lost a syllable note."""
        words = self._syllables(("baby", 2, 2), ("only", 2, 3), ("love", 1, 1))
        # "only" starts at 1000 ms with notes at 1000, 1100 and 1200
        cut = cb.words_before(words, 1150)
        assert [(w.text, w.syllables, len(w.spans)) for w in cut] == [("baby", 2, 2), ("only", 0, 2)]
        assert cb.words_before(words, 5000) == words
        assert cb.words_before(words, 0) == []
        assert cb.lyrics_metrics(cut, self._syllables(("baby", 2, 2), ("only", 1, 2)))["syllable_notes_pct"] == 100.0

    def test_only_found_words_with_known_syllable_notes_count(self):
        ref = self._syllables(("baby", 2, 2), ("only", 2, 2), ("radio", 0, 1), ("gone", 2, 2))
        gen = self._syllables(("baby", 0, 1), ("only", 2, 2), ("radio", 3, 3))
        m = cb.lyrics_metrics(ref, gen)
        assert m["syllable_notes_pct"] == 100.0  # "only" alone: "baby" and "radio" share a note, "gone" is missing
        assert m["syllable_extra_pct"] is None


# ── library discovery ────────────────────────────────────────────────────────

class TestLineFirstWords:
    def test_line_starts_are_marked(self, tmp_path):
        p = _write_chart(tmp_path / "a.txt", [": 0 2 60 one ", ": 2 2 60 two ", "- 5", ": 6 2 60 three ",
                                              ": 8 2 60 four "])
        assert [w.line_start for w in cb.load_words(p)] == [True, False, True, False]

    def test_early_line_first_words(self):
        ref = [_word(t, (i * 1000, i * 1000 + 400)) for i, t in enumerate(["one", "two", "three", "four"])]
        gen = [cb.ChartWord("one", [(0, 400)], 1, True), cb.ChartWord("two", [(1000, 1400)]),
               cb.ChartWord("three", [(1300, 2400)], 1, True), cb.ChartWord("four", [(2200, 3400)])]
        m = cb.lyrics_metrics(ref, gen)
        # "three" starts a line 700 ms before the reference; "four" is early too, but starts no line
        assert m["line_first_early_500_pct"] == 50.0


class TestNoteStyle:
    def _chart(self, specs):
        """Lines of (start_ms, end_ms, midi, kind, text)."""
        return [cb.ChartLine([ChartNote(a, b, m, k, t) for a, b, m, k, t in line]) for line in specs]

    def test_tilde_kinds_and_jumps(self):
        lines = self._chart([
            [(0, 400, 60, ":", "oh"), (400, 800, 60, ":", "~"),  # same pitch, no rest
             (800, 1200, 64, ":", "~"),  # another pitch: a hold as hand-made charts write it
             (1600, 2000, 64, ":", "~ ")],  # after a rest of 0.4 s
            [(3000, 3400, 76, ":", "~"),  # a line that begins with one, 12 semitones above the note before
             (3400, 3800, 60, "F", "~ ")],  # freestyle: no hold
        ])
        m = cb.note_style(lines)
        assert m["tilde_pct"] == 80.0  # 4 of 5 pitched notes
        assert m["tilde_same_pitch_pct"] == 25.0
        assert m["tilde_after_rest_pct"] == 50.0  # also the one that begins the second line
        assert m["tilde_line_start_pct"] == 50.0
        # pitched neighbours at most 1 s apart: 60-60, 60-64, 64-64, 64-76 (1 s rest: counted)
        assert m["jumps_10_pct"] == 25.0

    def test_empty(self):
        m = cb.note_style([])
        assert all(v is None for v in m.values())

    def test_in_line_metrics(self):
        ref = [_line([0, 4], [60, 72])]
        gen = [_line([0, 4], [60, 61])]
        m = cb.line_metrics(ref, gen)
        assert m["jumps_10_pct_ref"] == 100.0 and m["jumps_10_pct_gen"] == 0.0
        assert "tilde_pct_gen" in m and "tilde_line_start_pct_ref" in m


class TestInspectSongFolder:
    def _song(self, tmp_path, name="Artist - Title", lines=None, headers=None, media=("song.mp3",)):
        d = tmp_path / name
        d.mkdir()
        for m in media:
            (d / m).write_bytes(b"x")
        _write_chart(d / f"{name}.txt", lines if lines is not None else _note_lines(150),
                     extra_headers=headers)
        return d

    def test_solo_song_qualifies(self, tmp_path):
        e = cb.inspect_song_folder(self._song(tmp_path))
        assert e is not None
        assert e["media"].endswith("song.mp3")
        assert e["pitched_notes"] == 150

    def test_duet_rejected(self, tmp_path):
        d = self._song(tmp_path, lines=["P1"] + _note_lines(150))
        assert cb.inspect_song_folder(d) is None

    def test_too_few_notes_rejected(self, tmp_path):
        assert cb.inspect_song_folder(self._song(tmp_path, lines=_note_lines(10))) is None

    def test_missing_media_rejected(self, tmp_path):
        assert cb.inspect_song_folder(self._song(tmp_path, media=())) is None

    def test_two_txt_rejected(self, tmp_path):
        d = self._song(tmp_path)
        (d / "other.txt").write_text("x", encoding="utf-8")
        assert cb.inspect_song_folder(d) is None

    def test_prefer_video(self, tmp_path):
        d = self._song(tmp_path, headers=["#VIDEO:clip.mp4"], media=("song.mp3", "clip.mp4"))
        assert cb.inspect_song_folder(d)["media"].endswith("song.mp3")
        assert cb.inspect_song_folder(d, prefer_video=True)["media"].endswith("clip.mp4")

    def test_cp1252_chart(self, tmp_path):
        d = tmp_path / "Artist - Title"
        d.mkdir()
        (d / "song.mp3").write_bytes(b"x")
        text = "\n".join(["#TITLE:Gr\xfc\xdfe", "#MP3:song.mp3", "#BPM:300", "#GAP:0"] + _note_lines(150))
        (d / "song.txt").write_bytes(text.encode("cp1252"))
        assert cb.inspect_song_folder(d) is not None


class TestSampling:
    def test_reproducible_and_anonymous(self, tmp_path):
        cands = [{"folder": f"f{i}", "txt": "", "media": "", "pitched_notes": 200} for i in range(20)]
        a = cb.sample_songs(cands, 5, seed=3)
        b = cb.sample_songs(cands, 5, seed=3)
        assert a == b
        assert [s["id"] for s in a] == [f"song_{i:03d}" for i in range(1, 6)]

    def test_count_capped(self):
        cands = [{"folder": "f", "txt": "", "media": "", "pitched_notes": 200}]
        assert len(cb.sample_songs(cands, 5, seed=1)) == 1


class TestCleanInputName:
    def test_strips_bracket_tags(self):
        assert cb._clean_input_name(Path("Artist - Title [VD#0].AVI")) == "Artist - Title.avi"

    def test_fallback(self):
        assert cb._clean_input_name(Path("[x].mp3")) == "song.mp3"


class TestChooseInput:
    def _song(self, media, audio="song.mp3"):
        return {"media": media, "audio": audio}

    def test_silent_video_falls_back_to_audio(self, monkeypatch):
        monkeypatch.setattr(cb, "has_audio_stream", lambda p: False)
        assert cb.choose_input(self._song("clip.mp4")).name == "song.mp3"

    def test_video_with_sound_kept(self, monkeypatch):
        monkeypatch.setattr(cb, "has_audio_stream", lambda p: True)
        assert cb.choose_input(self._song("clip.mp4")).name == "clip.mp4"

    def test_silent_video_without_audio_file_kept(self, monkeypatch):
        monkeypatch.setattr(cb, "has_audio_stream", lambda p: False)
        assert cb.choose_input(self._song("clip.mp4", audio=None)).name == "clip.mp4"

    def test_audio_media_not_probed(self, monkeypatch):
        def boom(p):
            raise AssertionError("must not probe audio files")
        monkeypatch.setattr(cb, "has_audio_stream", boom)
        assert cb.choose_input(self._song("song.mp3")).name == "song.mp3"

    def test_non_ascii_ffprobe_output_is_decoded(self, monkeypatch):
        """ffprobe writes UTF-8; decoded with the Windows console codepage,
        characters like Ł used to turn the output into None."""
        child = "import sys; sys.stdout.buffer.write('0\\n\\u0141\\u201d'.encode('utf-8'))"
        real_run = subprocess.run

        def fake_ffprobe(cmd, **kwargs):
            return real_run([sys.executable, "-c", child], **kwargs)
        monkeypatch.setattr(cb.subprocess, "run", fake_ffprobe)
        assert cb.has_audio_stream(Path("clip.mp4")) is True

    def test_missing_ffprobe_assumes_sound(self, monkeypatch):
        def no_exe(*a, **k):
            raise OSError("not found")
        monkeypatch.setattr(cb.subprocess, "run", no_exe)
        assert cb.has_audio_stream(Path("clip.mp4")) is True


class TestConvertSong:
    def _song(self, tmp_path):
        media = tmp_path / "lib" / "Artist - Title.mp3"
        media.parent.mkdir(exist_ok=True)
        media.write_bytes(b"x")
        return {"id": "song_001", "media": str(media), "audio": str(media)}

    def test_timeout_recorded_as_failure(self, tmp_path, monkeypatch):
        def hang(cmd, **kwargs):
            assert kwargs["timeout"] == 5
            raise cb.subprocess.TimeoutExpired(cmd, 5, output=b"partial out", stderr=None)
        monkeypatch.setattr(cb.subprocess, "run", hang)
        run_dir = tmp_path / "run"
        res = cb.convert_song(self._song(tmp_path), run_dir, [], "python", timeout_s=5)
        assert res["timed_out"] is True
        assert res["returncode"] == -1 and res["txt"] is None
        log = (run_dir / "log.txt").read_text(encoding="utf-8")
        assert "partial out" in log and "TIMEOUT" in log
        assert (run_dir / "result.json").exists()
        assert not (run_dir / "input").exists()

    def test_success_and_resume(self, tmp_path, monkeypatch):
        calls = []

        def fake_run(cmd, **kwargs):
            calls.append(cmd)
            out = Path(cmd[cmd.index("-o") + 1]) / "Artist - Title"
            out.mkdir(parents=True)
            (out / "Artist - Title.txt").write_text("x", encoding="utf-8")
            (out / "Artist - Title.mp3").write_bytes(b"0")
            return cb.subprocess.CompletedProcess(cmd, 0, "ok", "")
        monkeypatch.setattr(cb.subprocess, "run", fake_run)
        run_dir = tmp_path / "run"
        res = cb.convert_song(self._song(tmp_path), run_dir, ["--x"], "python")
        assert res["returncode"] == 0 and res["txt"].endswith("Artist - Title.txt")
        assert "--keep_cache" in calls[0] and "--x" in calls[0]
        assert calls[0][calls[0].index("--cache_folder") + 1] == calls[0][calls[0].index("-o") + 1]
        assert not list(run_dir.rglob("*.mp3"))  # pruned
        cb.convert_song(self._song(tmp_path), run_dir, [], "python")
        assert len(calls) == 1  # second call resumed from result.json


class TestInputName:
    def _song(self, tmp_path, headers):
        txt = tmp_path / "ref.txt"
        txt.write_text("\n".join(headers + [": 0 1 60 la", "E"]), encoding="utf-8")
        return {"txt": str(txt)}

    def test_name_from_chart_headers(self, tmp_path):
        song = self._song(tmp_path, ["#ARTIST:Some Artist", "#TITLE:Some Title"])
        assert cb.input_name(song, Path("clip [VD#0].AVI")) == "Some Artist - Some Title.avi"

    def test_invalid_characters_removed(self, tmp_path):
        song = self._song(tmp_path, ["#ARTIST:A/B", "#TITLE:Why? "])
        assert cb.input_name(song, Path("x.mp3")) == "AB - Why.mp3"

    def test_long_names_truncated(self, tmp_path):
        song = self._song(tmp_path, ["#ARTIST:" + "A" * 200, "#TITLE:" + "T" * 200])
        name = cb.input_name(song, Path("x.MP4"))
        assert name.endswith(".mp4")
        stem = Path(name).stem
        assert len(stem) <= cb.MAX_INPUT_STEM
        artist, title = stem.split(" - ")
        assert artist.startswith("A") and title.startswith("T")

    @pytest.mark.parametrize("artist_len, title_len", [(200, 5), (5, 200), (60, 60), (97, 1)])
    def test_truncation_keeps_both_fields(self, tmp_path, artist_len, title_len):
        song = self._song(tmp_path, ["#ARTIST:" + "A" * artist_len, "#TITLE:" + "T" * title_len])
        stem = Path(cb.input_name(song, Path("x.mp3"))).stem
        assert len(stem) <= cb.MAX_INPUT_STEM
        artist, title = stem.split(" - ")
        assert artist and title
        if artist_len + title_len + 3 <= cb.MAX_INPUT_STEM:
            assert (len(artist), len(title)) == (artist_len, title_len)

    def test_leading_separators_do_not_empty_title(self, tmp_path):
        song = self._song(tmp_path, ["#ARTIST:" + "A" * 200, "#TITLE:" + "-" * 80 + "Real Title"])
        stem = Path(cb.input_name(song, Path("x.mp3"))).stem
        artist, title = stem.split(" - ")
        assert artist and title.startswith("Real")

    def test_separator_only_field_falls_back(self, tmp_path):
        song = self._song(tmp_path, ["#ARTIST:Artist", "#TITLE: - . -"])
        assert cb.input_name(song, Path("Media Name.mp3")) == "Media Name.mp3"

    def test_short_field_kept_whole(self, tmp_path):
        song = self._song(tmp_path, ["#ARTIST:" + "A" * 200, "#TITLE:Short Title"])
        assert Path(cb.input_name(song, Path("x.mp3"))).stem.endswith(" - Short Title")

    def test_fallback_to_media_name(self, tmp_path):
        song = self._song(tmp_path, ["#TITLE:Only Title"])
        assert cb.input_name(song, Path("Artist - Title [CO].mp3")) == "Artist - Title.mp3"

    def test_missing_txt_falls_back(self, tmp_path):
        assert cb.input_name({"txt": str(tmp_path / "nope.txt")}, Path("a.mp3")) == "a.mp3"


class TestJoinArgsValue:
    def test_flag_value_joined(self):
        assert cb._join_args_value(["convert", "w", "--args", "--syllable_split"]) == \
            ["convert", "w", "--args=--syllable_split"]

    def test_equals_form_untouched(self):
        argv = ["convert", "w", "--args=--x 1"]
        assert cb._join_args_value(argv) == argv

    @pytest.mark.parametrize("own", ["--keep-audio", "--label", "--timeout=5", "--help"])
    def test_benchmark_options_not_consumed(self, own):
        argv = ["convert", "w", "--args", own]
        assert cb._join_args_value(argv) == argv

    def test_keep_audio_stays_a_benchmark_option(self):
        args = cb.build_parser().parse_args(
            cb._join_args_value(["convert", "w", "--args=--x", "--keep-audio"]))
        assert args.keep_audio is True and args.args == "--x"

    def test_parser_accepts_flag_value(self):
        args = cb.build_parser().parse_args(cb._join_args_value(["convert", "w", "--args", "--syllable_split"]))
        assert args.args == "--syllable_split"


class TestSplitArgs:
    def test_windows_path_keeps_its_backslashes(self):
        assert cb.split_args(r"--segmentation_model D:\Seg\model.pt", posix=False) == \
            ["--segmentation_model", r"D:\Seg\model.pt"]

    @pytest.mark.parametrize("quoted", [r'"D:\My Models\model.pt"', r"'D:\My Models\model.pt'"])
    def test_windows_quotes_group_and_are_dropped(self, quoted):
        assert cb.split_args(f"--segmentation_model {quoted} --chart_style score", posix=False) == \
            ["--segmentation_model", r"D:\My Models\model.pt", "--chart_style", "score"]

    def test_windows_apostrophe_inside_a_word_kept(self):
        assert cb.split_args(r"--x D:\Rock'n'Roll\m.pt", posix=False) == ["--x", r"D:\Rock'n'Roll\m.pt"]

    @pytest.mark.parametrize("quote", ['"', "'"])
    def test_windows_quotes_after_equals(self, quote):
        value = f"--segmentation_model={quote}D:\\My Models\\model.pt{quote} --x"
        assert cb.split_args(value, posix=False) == [r"--segmentation_model=D:\My Models\model.pt", "--x"]

    def test_windows_unclosed_quote(self):
        with pytest.raises(ValueError, match="closing quotation"):
            cb.split_args('--x "D:\\a b', posix=False)

    def test_posix_rules_elsewhere(self):
        assert cb.split_args("--x 'a b' c\\ d", posix=True) == ["--x", "a b", "c d"]

    def test_empty(self):
        assert cb.split_args("", posix=False) == [] and cb.split_args("", posix=True) == []

    @pytest.mark.skipif(os.name != "nt", reason="Windows paths only matter on Windows")
    def test_convert_keeps_a_windows_path(self, tmp_path, monkeypatch):
        work = tmp_path / "work"
        work.mkdir()
        (work / "songs.json").write_text(json.dumps([{"id": "song_001"}]), encoding="utf-8")
        seen = []

        def fake_convert(song, run_dir, extra_args, *a, **k):
            seen.append(extra_args)
            return {"returncode": 0, "seconds": 0, "txt": None}
        monkeypatch.setattr(cb, "convert_song", fake_convert)
        cb.main(["convert", str(work), "--args", r"--segmentation_model D:\Seg\model.pt"])
        assert seen == [["--segmentation_model", r"D:\Seg\model.pt"]]


class TestPrune:
    def test_keeps_only_txt_and_json(self, tmp_path):
        song = tmp_path / "out" / "Artist - Title"
        (song / "cache" / "separated" / "m").mkdir(parents=True)
        (song / "Artist - Title.txt").write_text("x", encoding="utf-8")
        (song / "Artist - Title.mp3").write_bytes(b"0" * 10)
        (song / "cache" / "pitch.json").write_text("{}", encoding="utf-8")
        (song / "cache" / "separated" / "m" / "vocals.wav").write_bytes(b"0" * 20)
        freed = cb.prune_run_output(tmp_path / "out")
        assert freed == 30
        assert (song / "Artist - Title.txt").exists()
        assert (song / "cache" / "pitch.json").exists()
        assert not (song / "cache" / "separated").exists()


# ── evaluation and reports ───────────────────────────────────────────────────

class TestEvaluateSong:
    def _setup(self, tmp_path, shift_beats=0, ref_fit_ok=True):
        lines = _note_lines(120)
        ref_txt = _write_chart(tmp_path / "ref.txt", lines)
        run = tmp_path / "run"
        song_out = run / "out" / "Artist - Title"
        (song_out / "cache").mkdir(parents=True)
        gen_lines = [f": {int(l.split()[1]) + shift_beats} {' '.join(l.split()[2:])}" for l in lines]
        gen_txt = _write_chart(song_out / "Artist - Title.txt", gen_lines)
        ref_notes = cb.load_chart(ref_txt)
        sung = _sung_from(ref_notes if ref_fit_ok else
                          [_note(n.start_ms, n.end_ms, n.midi + 4) for n in ref_notes])
        (song_out / "cache" / "swiftf0_False.json").write_text(json.dumps(
            {"times": sung.times.tolist(), "frequencies": (440 * 2 ** ((sung.midi - 69) / 12)).tolist(),
             "confidence": [0.95] * len(sung.times)}), encoding="utf-8")
        (run / "result.json").write_text(json.dumps({"returncode": 0, "seconds": 1, "txt": str(gen_txt)}),
                                         encoding="utf-8")
        return {"id": "song_001", "txt": str(ref_txt)}, run

    def test_perfect_generated_chart(self, tmp_path):
        song, run = self._setup(tmp_path)
        row = cb.evaluate_song(song, run, min_ref_fit=50, plots=False)
        assert row["status"] == "ok"
        assert row["chart_agreement_pct"] == 100.0
        assert abs(row["ref_offset_ms"]) <= 10
        assert row["lyrics_agreement_pct"] == 100.0 and row["lyrics_words_found_pct"] == 100.0

    def test_unreliable_reference_flagged(self, tmp_path):
        song, run = self._setup(tmp_path, ref_fit_ok=False)
        row = cb.evaluate_song(song, run, min_ref_fit=50, plots=False)
        assert row["status"] == "unreliable_reference"

    def test_no_output(self, tmp_path):
        run = tmp_path / "run"
        run.mkdir()
        (run / "result.json").write_text(json.dumps({"returncode": 1, "seconds": 1, "txt": None}),
                                         encoding="utf-8")
        assert cb.evaluate_song({"id": "song_001", "txt": ""}, run, 50, False)["status"] == "no_output"

    def test_plots_written(self, tmp_path):
        song, run = self._setup(tmp_path)
        cb.evaluate_song(song, run, min_ref_fit=50, plots=True)
        assert list((run / "plots").glob("page_*.png"))


class TestSummaries:
    def test_summary_uses_reliable_songs_only(self):
        rows = [{"id": "a", "status": "ok", "chart_agreement_pct": 80.0},
                {"id": "b", "status": "ok", "chart_agreement_pct": 60.0},
                {"id": "c", "status": "unreliable_reference", "chart_agreement_pct": 0.0},
                {"id": "d", "status": "no_output"}]
        s = cb.summarize(rows)
        assert s["songs_reliable"] == 2
        assert s["songs_unreliable_reference"] == 1
        assert s["songs_failed"] == 1
        assert s["median"]["chart_agreement_pct"] == 70.0

    def test_compare_deltas(self):
        a = {"median": {k: 50.0 for k in cb.SUMMARY_METRICS}}
        b = {"median": {k: 55.0 for k in cb.SUMMARY_METRICS}}
        b["median"]["onset_hit_50_pct"] = None
        rows = {k: d for k, _, _, d in cb.compare_summaries(a, b)}
        assert rows["chart_agreement_pct"] == 5.0
        assert rows["onset_hit_50_pct"] is None

    def test_markdown_has_only_ids(self):
        rows = [{"id": "song_001", "status": "ok", "chart_agreement_pct": 70.0}]
        md = cb.format_summary_md("base", cb.summarize(rows), rows)
        assert "song_001" in md and "chart_agreement_pct" in md


# ── exact pitch, lines, repeats and style ────────────────────────────────────

class TestExactPitch:
    def test_identical_chart_is_exact(self):
        ref = _melody()
        m = cb.chart_metrics(ref, list(ref))
        assert m["pitch_exact_pct"] == 100.0

    def test_one_semitone_off_agrees_but_is_not_exact(self):
        ref = _melody()
        gen = [_note(n.start_ms, n.end_ms, n.midi + 1) for n in ref]
        m = cb.chart_metrics(ref, gen)
        assert m["pitch_agree_pct"] == 100.0
        assert m["pitch_exact_pct"] == 0.0

    def test_octave_folded(self):
        ref = _melody()
        gen = [_note(n.start_ms, n.end_ms, n.midi - 12) for n in ref]
        assert cb.chart_metrics(ref, gen)["pitch_exact_pct"] == 100.0

    def test_half_exact(self):
        ref = _melody(n=4)
        gen = [_note(n.start_ms, n.end_ms, n.midi + (k % 2)) for k, n in enumerate(ref)]
        assert cb.chart_metrics(ref, gen)["pitch_exact_pct"] == 50.0

    def test_any_voice_counts(self):
        v1 = _melody(n=4)
        v2 = [ChartNote(n.start_ms, n.end_ms, n.midi + 2, ":", "la", voice=1) for n in v1]
        gen = [_note(n.start_ms, n.end_ms, n.midi + 2) for n in v1]
        assert cb.chart_metrics(v1, gen)["pitch_exact_pct"] == 0.0
        assert cb.chart_metrics(v1 + v2, gen)["pitch_exact_pct"] == 100.0

    def test_no_overlap_is_none(self):
        assert cb.chart_metrics(_melody(n=4), [])["pitch_exact_pct"] is None
        assert "pitch_exact_pct" in cb.SUMMARY_METRICS


def _line(starts_beats, pitches, words="one two three", length=2, beat_ms=50.0, offset_ms=0.0, kinds=None):
    """A ChartLine with notes at the given beats (beat_ms per beat) after offset_ms; the
    whole text sits on the first note."""
    kinds = kinds or [":"] * len(starts_beats)
    notes = [ChartNote(offset_ms + b * beat_ms, offset_ms + (b + length) * beat_ms, p, k,
                       words + " " if i == 0 else "")
             for i, (b, p, k) in enumerate(zip(starts_beats, pitches, kinds))]
    return cb.ChartLine(notes)


class TestLoadLines:
    def test_lines_words_and_times(self, tmp_path):
        p = _write_chart(tmp_path / "c.txt", [
            ": 0 2 60 Hel", ": 2 2 62 lo ", ": 4 2 64 my ", ": 6 2 65 dear", ": 8 2 64 ~", "- 12",
            "- 14",  # a second break without notes in between makes no empty line
            ": 20 2 60 Don't ", "F 22 2 0 stop! ", ": 24 2 60 now",
        ], bpm="300", gap="1000")
        lines = cb.load_lines(p)
        assert len(lines) == 2
        assert lines[0].words == ("hello", "my", "dear")
        assert lines[1].words == ("dont", "stop", "now")
        assert lines[0].start_ms == pytest.approx(1000.0)
        assert lines[0].end_ms == pytest.approx(1500.0)
        assert [n.kind for n in lines[1].notes] == [":", "F", ":"]

    def test_notes_match_load_chart(self, tmp_path):
        p = _write_chart(tmp_path / "c.txt", _note_lines(6)[:3] + ["- 10"] + _note_lines(6)[3:],
                         extra_headers=["#VERSION:1.2.0"])
        flat = [n for line in cb.load_lines(p, 100.0) for n in line.notes]
        assert [(n.start_ms, n.end_ms, n.midi) for n in flat] == \
            [(n.start_ms, n.end_ms, n.midi) for n in cb.load_chart(p, 100.0)]

    def test_relative_chart(self, tmp_path):
        p = _write_chart(tmp_path / "c.txt", [": 0 2 60 one ", ": 4 2 60 two", "- 8 10", ": 0 2 60 three"],
                         bpm="300", gap="0", extra_headers=["#RELATIVE:YES"])
        lines = cb.load_lines(p)
        assert [line.start_ms for line in lines] == [pytest.approx(0.0), pytest.approx(500.0)]
        assert [line.words for line in lines] == [("one", "two"), ("three",)]

    def test_words_follow_the_load_words_rules(self, tmp_path):
        # " ~" continues the word and the following syllable joins it, as the games show it
        p = _write_chart(tmp_path / "c.txt", [": 0 2 60 one", ": 2 2 60  ~", ": 4 2 60 two ",
                                              ": 6 2 60 three ", ": 8 2 60 four"], bpm="300", gap="0")
        assert cb.load_lines(p)[0].words == ("onetwo", "three", "four")
        assert cb.load_lines(p)[0].words == tuple(w.text for w in cb.load_words(p))

    def test_syllables_do_not_join_across_lines(self, tmp_path):
        p = _write_chart(tmp_path / "c.txt", [": 0 2 60 one ", ": 2 2 60 hel", "- 6", ": 8 2 60 lo",
                                              ": 10 2 60 ~ ", ": 12 2 60 there"], bpm="300", gap="0")
        lines = cb.load_lines(p)
        assert [line.words for line in lines] == [("one", "hel"), ("lo", "there")]
        assert [w for line in lines for w in line.words] == [w.text for w in cb.load_words(p)]

    def test_break_with_two_numbers_and_end_marker(self, tmp_path):
        p = _write_chart(tmp_path / "c.txt", [": 0 2 60 one ", "- 4 6", ": 8 2 60 two", "E",
                                              ": 20 2 60 after"], bpm="300", gap="0")
        lines = cb.load_lines(p)
        assert [line.words for line in lines] == [("one",), ("two",)]
        assert lines[1].start_ms == pytest.approx(400.0)

    def test_voice_markers_end_a_line(self, tmp_path):
        p = _write_chart(tmp_path / "c.txt", ["P1", ": 0 2 60 one ", ": 4 2 60 two", "P2",
                                              ": 0 2 62 three ", ": 4 2 62 four"], bpm="300", gap="0")
        assert [line.words for line in cb.load_lines(p)] == [("one", "two"), ("three", "four")]

    def test_duet_voices(self, tmp_path):
        p = _write_chart(tmp_path / "c.txt", ["P1", ": 0 2 60 one ", "- 4", ": 6 2 60 two", "P2",
                                              ": 0 2 62 three ", "- 4", ": 6 2 62 four", "P1",
                                              ": 20 2 60 five"], bpm="300", gap="0")
        lines = cb.load_lines(p)
        assert [line.voice for line in lines] == [0, 0, 1, 1, 0]
        assert all(n.voice == line.voice for line in lines for n in line.notes)
        # the voice survives the offset shift and the split at the end of the song
        before, after = cb.split_lines_at(cb.shift_lines(lines, 100.0), 300.0)
        assert [line.voice for line in before] == [0, 1] and [line.voice for line in after] == [0, 1, 0]

    def test_chart_without_markers_is_voice_0(self, tmp_path):
        p = _write_chart(tmp_path / "c.txt", _note_lines(3) + ["- 20"] + _note_lines(3))
        assert {line.voice for line in cb.load_lines(p)} == {0}

    def test_start_is_the_earliest_note(self):
        line = cb.ChartLine([_note(500, 600, 60), _note(300, 400, 60)])
        assert line.start_ms == 300 and line.end_ms == 600

    def test_split_lines_at_cuts_a_line_that_runs_across(self):
        lines = [_line([0, 4], [60, 62]), _line([0, 4, 8, 12], [60] * 4, offset_ms=1000)]
        before, after = cb.split_lines_at(lines, 1300.0)
        assert [len(line.notes) for line in before] == [2, 2]
        assert [len(line.notes) for line in after] == [2]
        assert after[0].start_ms == 1400.0

    def test_shift_lines_sets_voice(self):
        moved = cb.shift_lines([_line([0, 4], [60, 62])], 500.0, voice=1)
        assert moved[0].start_ms == 500.0 and moved[0].voice == 1
        assert all(n.voice == 1 for n in moved[0].notes)


class TestLinePatternSimilarity:
    def test_identical_pattern(self):
        a = _line([0, 4, 8], [60, 62, 64])
        b = _line([0, 4, 8], [60, 62, 64], offset_ms=20_000)
        assert cb.line_pattern_similarity(a, b) == 100.0

    def test_transposed_repeat_is_the_same_pattern(self):
        a = _line([0, 4, 8], [60, 62, 64])
        b = _line([0, 4, 8], [61, 63, 65], offset_ms=20_000)
        assert cb.line_pattern_similarity(a, b) == 100.0

    def test_one_wrong_pitch(self):
        a = _line([0, 4, 8], [60, 62, 64])
        b = _line([0, 4, 8], [60, 62, 67], offset_ms=20_000)
        assert cb.line_pattern_similarity(a, b) == pytest.approx(100 * (3 - 1 / 3) / 3)

    def test_extra_note_lowers_the_score(self):
        a = _line([0, 4, 8], [60, 62, 64])
        b = _line([0, 4, 6, 8], [60, 62, 63, 64], offset_ms=20_000)
        assert cb.line_pattern_similarity(a, b) == pytest.approx(75.0)

    def test_timing_tolerance(self):
        a = _line([0, 4, 8], [60, 62, 64])
        b = _line([0, 4, 10], [60, 62, 64], offset_ms=20_000)  # last note 100 ms later: pairs
        assert cb.line_pattern_similarity(a, b) == 100.0
        c = _line([0, 4, 11], [60, 62, 64], offset_ms=20_000)  # 150 ms later: no pair
        assert cb.line_pattern_similarity(a, c) == pytest.approx(200 / 3)

    def test_same_tolerance_whatever_the_beat(self):
        # 100 ms is two beats here and one beat there: both pair the same way
        a = _line([0, 4, 8], [60, 62, 64], beat_ms=50.0)
        b = _line([0, 4, 10], [60, 62, 64], beat_ms=50.0, offset_ms=20_000)
        c = _line([0, 2, 5], [60, 62, 64], beat_ms=100.0, length=1)
        d = _line([0, 2, 4], [60, 62, 64], beat_ms=100.0, length=1, offset_ms=20_000)
        assert cb.line_pattern_similarity(a, b) == cb.line_pattern_similarity(c, d) == 100.0

    def test_a_moved_first_note_does_not_misplace_the_rest(self):
        a = _line([0, 4, 8, 12], [60, 62, 64, 65])
        b = _line([-6, 4, 8, 12], [60, 62, 64, 65], offset_ms=20_000)  # first note 300 ms earlier
        assert cb.line_pattern_similarity(a, b) == pytest.approx(75.0)

    def test_pairing_keeps_the_exact_partners(self):
        # pairing in order without looking ahead would pair 100 ms with 200 ms and
        # leave 200 ms alone
        a = _line([0, 1, 2], [60, 62, 64], beat_ms=100.0, length=1)
        b = _line([0, 2], [60, 64], beat_ms=100.0, length=1, offset_ms=20_000)
        assert cb.line_pattern_similarity(a, b) == pytest.approx(200 / 3)

    def test_other_length(self):
        a = _line([0, 4], [60, 62], length=2)
        b = _line([0, 4], [60, 62], length=5, offset_ms=20_000)  # 150 ms longer
        assert cb.line_pattern_similarity(a, b) == pytest.approx(100 * 2 / 3)

    def test_freestyle_against_pitched(self):
        a = _line([0, 4], [60, 62], kinds=[":", "F"])
        b = _line([0, 4], [60, 62], kinds=[":", ":"], offset_ms=20_000)
        assert cb.line_pattern_similarity(a, b) == pytest.approx(100 * (1 + 2 / 3) / 2)
        assert cb.line_pattern_similarity(a, a) == 100.0

    @pytest.mark.parametrize("gap,base", [("1234.567", 240), ("987.65", 90), ("10944", 240)])
    def test_non_round_bpm_and_gap_through_load_lines(self, tmp_path, gap, base):
        # at 450 BPM a beat is 33.33 ms: the last note three beats late is exactly the
        # 100 ms tolerance, which must not depend on floating point rounding (these
        # charts compute a difference a hair above 100 ms)
        melody = [(0, 60, "one "), (4, 62, "two "), (8, 64, "three "), (12, 62, "four "), (16, 60, "five")]
        first = [f": {b} 2 {m} {w}" for b, m, w in melody]
        late = [f": {base + b + (3 if k == 4 else 0)} 2 {m} {w}" for k, (b, m, w) in enumerate(melody)]
        p = _write_chart(tmp_path / "c.txt", first + ["- 20"] + late, bpm="450", gap=gap)
        lines = cb.load_lines(p)
        assert len(lines) == 2
        assert cb.line_pattern_similarity(*lines) == 100.0
        too_late = [f": {base + b + (4 if k == 4 else 0)} 2 {m} {w}" for k, (b, m, w) in enumerate(melody)]
        p = _write_chart(tmp_path / "d.txt", first + ["- 20"] + too_late, bpm="450", gap=gap)
        assert cb.line_pattern_similarity(*cb.load_lines(p)) == pytest.approx(80.0)

    def test_pair_notes_prefers_more_pairs_over_closer_ones(self):
        # 1002 pairs at the tolerance beat 1001 exact pairs, however many there are
        a = [100.0 * k for k in range(1002)]
        b = [100.0 * k + 100 for k in range(1002)]
        assert cb._pair_notes(a, b, 100.0) == [(k, k) for k in range(1002)]

    def test_pair_notes_prefers_exact_partners(self):
        assert cb._pair_notes([0.0, 100.0, 200.0], [0.0, 200.0], 100.0) == [(0, 0), (2, 1)]
        assert cb._pair_notes([0.0, 50.0], [40.0], 100.0) == [(1, 0)]
        assert cb._pair_notes([0.0, 300.0], [150.0], 100.0) == []


class TestRepeatConsistency:
    def test_identical_repeats(self):
        lines = [_line([0, 4, 8], [60, 62, 64], offset_ms=t) for t in (0, 10_000, 20_000)]
        assert cb.repeat_consistency(lines) == (100.0, 1)

    def test_different_repeats(self):
        lines = [_line([0, 8, 16], [60, 62, 64]), _line([0, 12, 24], [60, 62, 64], offset_ms=10_000)]
        score, groups = cb.repeat_consistency(lines)
        assert groups == 1 and score == pytest.approx(100 / 3)

    def test_groups_average_equally(self):
        lines = [_line([0, 4, 8], [60, 62, 64]), _line([0, 4, 8], [60, 62, 64], offset_ms=10_000),
                 _line([0, 4], [60, 62], words="a b c d"), _line([0, 4], [60, 62], words="a b c d",
                                                                 length=5, offset_ms=30_000)]
        score, groups = cb.repeat_consistency(lines)
        assert groups == 2 and score == pytest.approx((100 + 100 * 2 / 3) / 2)

    def test_no_repeated_line_is_none(self):
        lines = [_line([0, 4], [60, 62]), _line([0, 4], [60, 62], words="four five six")]
        assert cb.repeat_consistency(lines) == (None, 0)

    def test_short_lines_are_not_grouped(self):
        lines = [_line([0, 4], [60, 62], words="oh yeah"), _line([0, 8], [60, 62], words="oh yeah")]
        assert cb.repeat_consistency(lines) == (None, 0)
        assert cb.repeat_consistency([]) == (None, 0)


class TestLineMetrics:
    def test_line_starts(self):
        ref = [_line([0], [60], offset_ms=t) for t in (0, 5000, 10_000, 15_000)]
        gen = [_line([0], [60], offset_ms=t) for t in (100, 5400, 11_000)]
        m = cb.line_metrics(ref, gen)
        assert m["line_start_250_pct"] == 25.0
        assert m["line_start_500_pct"] == 50.0
        assert m["line_start_precision_500_pct"] == pytest.approx(66.7)

    def test_style_numbers(self):
        ref = [_line([0, 4, 8], [60, 62, 64], words="oh yeah", offset_ms=t) for t in (0, 5000)]  # 500 ms
        gen = [_line([0, 4], [60, 62], words="la la", offset_ms=t) for t in (0, 3000, 6000, 9000)]  # 300 ms
        m = cb.line_metrics(ref, gen)
        assert m["line_count_ratio"] == 2.0
        assert m["median_line_ms_ref"] == 500 and m["median_line_ms_gen"] == 300
        assert m["notes_per_word_ref"] == 1.5 and m["notes_per_word_gen"] == 1.0
        assert m["ref_lines"] == 2 and m["gen_lines"] == 4

    def test_repeats_per_chart(self):
        ref = [_line([0, 4, 8], [60, 62, 64], offset_ms=t) for t in (0, 10_000)]
        gen = [_line([0, 4, 8], [60, 62, 64]), _line([0, 4, 6, 8], [60, 62, 63, 64], offset_ms=10_000)]
        m = cb.line_metrics(ref, gen)
        assert m["repeat_consistency_ref_pct"] == 100.0 and m["repeat_groups_ref"] == 1
        assert m["repeat_consistency_gen_pct"] == 75.0 and m["repeat_groups_gen"] == 1

    def test_empty_charts(self):
        m = cb.line_metrics([], [])
        assert m["line_count_ratio"] is None and m["median_line_ms_ref"] is None
        assert m["line_start_250_pct"] is None and m["line_start_precision_500_pct"] is None
        assert m["repeat_consistency_ref_pct"] is None and m["repeat_groups_ref"] == 0
        assert m["notes_per_word_gen"] is None
        m = cb.line_metrics([_line([0], [60])], [])
        assert m["line_start_500_pct"] == 0.0 and m["line_count_ratio"] == 0.0

    def test_duet_second_voice_counts_for_line_starts_only(self, tmp_path):
        ref = _write_chart(tmp_path / "ref.txt", ["P1", ": 0 2 60 one two three", "P2",
                                                  ": 40 2 60 one two three"], bpm="300", gap="0")
        gen = _write_chart(tmp_path / "gen.txt", [": 0 2 60 one two three"], bpm="300", gap="0")
        m = cb.line_metrics(cb.load_lines(ref), cb.load_lines(gen))
        assert m["ref_lines"] == 1 and m["line_count_ratio"] == 1.0
        assert m["repeat_groups_ref"] == 0  # the second voice singing the line is no repeat
        assert m["notes_per_word_ref"] == pytest.approx(0.33)
        assert m["line_start_500_pct"] == 50.0 and m["line_start_precision_500_pct"] == 100.0

    def test_second_voice_counts_for_line_starts_only(self):
        v1 = [_line([0, 4, 8], [60, 62, 64], offset_ms=t) for t in (0, 10_000)]
        v2 = cb.shift_lines([_line([0, 4, 8], [65, 62, 60], offset_ms=5000)], 0.0, voice=1)
        gen = [_line([0, 4, 8], [60, 62, 64], offset_ms=t) for t in (0, 5000, 10_000)]
        m = cb.line_metrics(v1 + v2, gen)
        assert m["ref_lines"] == 2 and m["line_count_ratio"] == 1.5
        assert m["repeat_consistency_ref_pct"] == 100.0  # the second voice is not a repeat
        assert m["line_start_500_pct"] == 100.0 and m["line_start_precision_500_pct"] == 100.0

    def test_in_summary(self):
        for key in ("repeat_consistency_gen_pct", "repeat_consistency_ref_pct", "repeat_groups_ref",
                    "notes_per_word_gen", "notes_per_word_ref", "line_count_ratio", "median_line_ms_gen",
                    "median_line_ms_ref", "line_start_250_pct", "line_start_500_pct",
                    "line_start_precision_500_pct"):
            assert key in cb.SUMMARY_METRICS
        rows = [{"id": "a", "status": "ok", "repeat_consistency_gen_pct": None},
                {"id": "b", "status": "ok", "repeat_consistency_gen_pct": 80.0}]
        assert cb.summarize(rows)["median"]["repeat_consistency_gen_pct"] == 80.0


class TestEvaluateSongLines:
    @staticmethod
    def _chart_lines():
        lines = []
        for k in range(12):  # a 3-word line repeated, 10 notes per line
            lines += [f": {k * 48 + 4 * i} 2 {60 + i % 3} {w}" for i, w in
                      enumerate(["one ", "two ", "three"] + ["~"] * 7)]
            lines.append(f"- {k * 48 + 44}")
        return lines

    def _evaluate(self, tmp_path, ref_gap="1000"):
        lines = self._chart_lines()
        ref_txt = _write_chart(tmp_path / "ref.txt", lines, gap=ref_gap)
        run = tmp_path / "run"
        song_out = run / "out" / "Artist - Title"
        (song_out / "cache").mkdir(parents=True)
        gen_txt = _write_chart(song_out / "Artist - Title.txt", lines)
        sung = _sung_from(cb.load_chart(gen_txt))  # the generated chart is what is sung
        (song_out / "cache" / "swiftf0_False.json").write_text(json.dumps(
            {"times": sung.times.tolist(), "frequencies": (440 * 2 ** ((sung.midi - 69) / 12)).tolist(),
             "confidence": [0.95] * len(sung.times)}), encoding="utf-8")
        (run / "result.json").write_text(json.dumps({"returncode": 0, "seconds": 1, "txt": str(gen_txt)}),
                                         encoding="utf-8")
        return cb.evaluate_song({"id": "song_001", "txt": str(ref_txt)}, run, min_ref_fit=50, plots=False)

    def test_reference_lines_follow_the_offset_fit(self, tmp_path):
        row = self._evaluate(tmp_path, ref_gap="1400")  # the reference is 400 ms late
        assert abs(row["ref_offset_ms"] + 400) <= 10
        assert row["line_start_250_pct"] == 100.0 and row["line_start_precision_500_pct"] == 100.0

    def test_lines_of_a_perfect_chart(self, tmp_path):
        lines = self._chart_lines()
        ref_txt = _write_chart(tmp_path / "ref.txt", lines)
        run = tmp_path / "run"
        song_out = run / "out" / "Artist - Title"
        (song_out / "cache").mkdir(parents=True)
        gen_txt = _write_chart(song_out / "Artist - Title.txt", lines)
        sung = _sung_from(cb.load_chart(ref_txt))
        (song_out / "cache" / "swiftf0_False.json").write_text(json.dumps(
            {"times": sung.times.tolist(), "frequencies": (440 * 2 ** ((sung.midi - 69) / 12)).tolist(),
             "confidence": [0.95] * len(sung.times)}), encoding="utf-8")
        (run / "result.json").write_text(json.dumps({"returncode": 0, "seconds": 1, "txt": str(gen_txt)}),
                                         encoding="utf-8")
        row = cb.evaluate_song({"id": "song_001", "txt": str(ref_txt)}, run, min_ref_fit=50, plots=False)
        assert row["status"] == "ok"
        assert row["ref_lines"] == 12 and row["line_count_ratio"] == 1.0
        assert row["repeat_groups_ref"] == 1 and row["repeat_consistency_ref_pct"] == 100.0
        assert row["repeat_consistency_gen_pct"] == 100.0
        assert row["line_start_250_pct"] == 100.0 and row["line_start_precision_500_pct"] == 100.0
        assert row["notes_per_word_ref"] == row["notes_per_word_gen"] == pytest.approx(10 / 3, abs=0.01)
        assert row["pitch_exact_pct"] == 100.0


# ── CLI ──────────────────────────────────────────────────────────────────────

class TestCli:
    def test_sample_refuses_workdir_inside_repo(self, tmp_path):
        with pytest.raises(SystemExit, match="outside the repository"):
            cb.main(["sample", str(tmp_path), str(cb.REPO / "bench_tmp")])

    def test_sample_writes_songs_json(self, tmp_path):
        lib = tmp_path / "lib"
        for i in range(3):
            d = lib / f"Artist - Title {i}"
            d.mkdir(parents=True)
            (d / "song.mp3").write_bytes(b"x")
            _write_chart(d / "song.txt", _note_lines(150))
        work = tmp_path / "work"
        assert cb.main(["sample", str(lib), str(work), "--count", "2"]) == 0
        songs = json.loads((work / "songs.json").read_text(encoding="utf-8"))
        assert len(songs) == 2
        with pytest.raises(SystemExit, match="exists"):
            cb.main(["sample", str(lib), str(work)])

    @pytest.mark.parametrize("argv", [
        ["convert", "{wd}"],
        ["evaluate", "{wd}"],
        ["compare", "{wd}", "a", "b"],
    ])
    def test_all_commands_refuse_workdir_inside_repo(self, argv):
        wd = str(cb.REPO / "bench_tmp")
        with pytest.raises(SystemExit, match="outside the repository"):
            cb.main([a.format(wd=wd) for a in argv])

    def test_repo_root_refused(self):
        with pytest.raises(SystemExit, match="outside the repository"):
            cb.main(["evaluate", str(cb.REPO)])

    def test_invalid_label(self, tmp_path):
        with pytest.raises(SystemExit, match="invalid label"):
            cb.main(["evaluate", str(tmp_path), "--label", "../x"])

    def test_evaluate_and_compare(self, tmp_path, capsys):
        work = tmp_path / "work"
        ev = TestEvaluateSong()
        song, run = ev._setup(tmp_path)
        target = work / "runs" / "base" / "song_001"
        target.parent.mkdir(parents=True)
        run.rename(target)
        # result.json points at the old location of the generated TXT -> rewrite
        res = json.loads((target / "result.json").read_text(encoding="utf-8"))
        res["txt"] = str(next((target / "out").rglob("Artist - Title.txt")))
        (target / "result.json").write_text(json.dumps(res), encoding="utf-8")
        (work / "songs.json").write_text(json.dumps([song]), encoding="utf-8")
        assert cb.main(["evaluate", str(work), "--label", "base"]) == 0
        assert (work / "reports" / "base.json").exists()
        assert cb.main(["compare", str(work), "base", "base"]) == 0
        out = capsys.readouterr().out
        assert "chart_agreement_pct" in out and "lyrics_agreement_pct" in out

        other = tmp_path / "other_reports"
        assert cb.main(["evaluate", str(work), "--label", "base", "--reports-dir", str(other)]) == 0
        assert (other / "base.json").exists()
        # A second report that exists only in the other folder, with a higher lyrics score
        report = json.loads((other / "base.json").read_text(encoding="utf-8"))
        report["songs"][0]["lyrics_agreement_pct"] += 5.0
        (other / "alt.json").write_text(json.dumps(report), encoding="utf-8")
        capsys.readouterr()
        assert cb.main(["compare", str(work), "base", "alt", "--reports-dir", str(other),
                        "--metric", "lyrics_agreement_pct"]) == 0
        out = capsys.readouterr().out
        assert "lyrics_agreement_pct per song: 1 higher, 0 lower of 1" in out
        assert "song_001: +5.0" in out
        with pytest.raises(SystemExit, match="unknown metric"):
            cb.main(["compare", str(work), "base", "base", "--metric", "nope"])
