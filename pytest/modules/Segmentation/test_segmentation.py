"""Tests for model-based note segmentation (modules.Segmentation).

Everything runs on small synthetic data: no audio is separated and no trained
model is needed (an untrained network is enough for shape/IO checks).
"""

from __future__ import annotations

import os

import numpy as np
import pytest
import torch

from modules.Midi.MidiSegment import MidiSegment
from modules.Segmentation import lyrics as seg_lyrics
from modules.Segmentation import segmenter
from modules.Segmentation.decode import PredictedNote, decode_notes
from modules.Segmentation.features import (
    FRAME_S, N_EXTRA, N_MELS, VocalAnalysis, frame_pitch, model_input,
)
from modules.Segmentation.model import (
    DEFAULT_DECODE, SegNet, load_model, predict, save_model,
)


def _analysis(n=500, midi=60.0, conf=0.95):
    hz = 440.0 * 2 ** ((midi - 69) / 12)
    return VocalAnalysis(
        f0_t=(np.arange(n) * FRAME_S).astype(np.float32),
        f0_hz=np.full(n, hz, np.float32),
        f0_conf=np.full(n, conf, np.float32),
        logmel=np.random.default_rng(0).normal(size=(n, N_MELS)).astype(np.float16),
        rms=np.full(n, 0.1, np.float32),
        duration=n * FRAME_S,
    )


# ── features ────────────────────────────────────────────────────────────────

class TestFeatures:
    def test_model_input_shape_and_dtype(self):
        x = model_input(_analysis(300))
        assert x.shape == (300, N_MELS + N_EXTRA)
        assert x.dtype == np.float32
        assert np.isfinite(x).all()

    def test_relative_pitch_is_zero_on_constant_pitch(self):
        x = model_input(_analysis(100, midi=64))
        assert np.allclose(x[:, N_MELS + 0], 0.0)  # pitch relative to the song median
        assert np.allclose(x[:, N_MELS + 3], 1.0)  # voiced flag

    def test_frame_pitch_marks_unvoiced(self):
        a = _analysis(10)
        a.f0_conf[:5] = 0.1
        midi, voiced = frame_pitch(a, 12)  # longer than the analysis
        assert not voiced[:5].any() and voiced[5:10].all() and not voiced[10:].any()
        assert np.isnan(midi[10:]).all()
        assert midi[7] == pytest.approx(60.0, abs=1e-3)


# ── decoding ────────────────────────────────────────────────────────────────

def _probs(n, pitched=(), free=()):
    p = np.zeros((n, 3), np.float32)
    p[:, 0] = 1.0
    for a, b in pitched:
        p[a:b] = [0.0, 1.0, 0.0]
    for a, b in free:
        p[a:b] = [0.0, 0.0, 1.0]
    return p


class TestDecode:
    def test_region_split_at_onset_peak(self):
        n = 100
        onset = np.zeros(n, np.float32)
        onset[30] = 0.9
        notes = decode_notes(_probs(n, pitched=[(10, 50)]), onset, _analysis(n, midi=62), **DEFAULT_DECODE)
        assert [(round(x.start / FRAME_S), round(x.end / FRAME_S)) for x in notes] == [(10, 30), (30, 50)]
        assert all(x.midi == 62 and not x.freestyle for x in notes)

    def test_short_notes_dropped_and_close_peaks_ignored(self):
        n = 100
        onset = np.zeros(n, np.float32)
        onset[[22, 24]] = 0.9  # second peak too close to the first cut
        notes = decode_notes(_probs(n, pitched=[(10, 40), (60, 63)]), onset, _analysis(n),
                             onset_thr=0.4, act_thr=0.4, min_note_frames=6, min_gap_frames=0)
        assert [(round(x.start / FRAME_S), round(x.end / FRAME_S)) for x in notes] == [(10, 22), (22, 40)]

    def test_gap_between_split_notes(self):
        n = 100
        onset = np.zeros(n, np.float32)
        onset[30] = 0.9
        notes = decode_notes(_probs(n, pitched=[(10, 50)]), onset, _analysis(n), min_gap_frames=2,
                             onset_thr=0.4, act_thr=0.4, min_note_frames=6)
        assert round(notes[0].end / FRAME_S) == 28 and round(notes[1].start / FRAME_S) == 30

    def test_pitched_and_freestyle_never_overlap(self):
        n = 60
        probs = np.zeros((n, 3), np.float32)
        probs[:] = [1.0, 0.0, 0.0]
        probs[10:50] = [0.17, 0.41, 0.42]  # both classes above act_thr, freestyle slightly ahead
        notes = decode_notes(probs, np.zeros(n, np.float32), _analysis(n), **DEFAULT_DECODE)
        assert len(notes) == 1 and notes[0].freestyle

    def test_freestyle_region(self):
        n = 80
        notes = decode_notes(_probs(n, free=[(20, 60)]), np.zeros(n, np.float32), _analysis(n), **DEFAULT_DECODE)
        assert len(notes) == 1 and notes[0].freestyle

    def test_unvoiced_note_continues_previous_pitch_or_is_dropped(self):
        n = 100
        a = _analysis(n, midi=65)
        a.f0_conf[:] = 0.1
        a.f0_conf[10:20] = 0.95
        onset = np.zeros(n, np.float32)
        onset[20] = 0.9
        notes = decode_notes(_probs(n, pitched=[(10, 40)]), onset, a, **DEFAULT_DECODE)
        assert [x.midi for x in notes] == [65, 65]
        a.f0_conf[:] = 0.1
        assert decode_notes(_probs(n, pitched=[(10, 40)]), np.zeros(n, np.float32), a, **DEFAULT_DECODE) == []

    def test_pitch_is_upper_middle_of_the_frames(self):
        # half of the note at 60, half at 62: the median would round to 61
        n = 60
        a = _analysis(n, midi=60)
        a.f0_hz[25:40] = 440.0 * 2 ** ((62 - 69) / 12)
        notes = decode_notes(_probs(n, pitched=[(10, 40)]), np.zeros(n, np.float32), a, **DEFAULT_DECODE)
        assert [x.midi for x in notes] == [62]

    def test_coverage_and_second_opinion_of_lead_pitches(self):
        n = 60
        vocals, lead = _analysis(n, midi=60), _analysis(n, midi=64)
        lead.f0_conf[10:25] = 0.1  # the lead covers half of the note
        notes = decode_notes(_probs(n, pitched=[(10, 40)]), np.zeros(n, np.float32), vocals,
                             pitch_analysis=lead, **DEFAULT_DECODE)
        assert [(x.midi, x.voiced, x.check_midi) for x in notes] == [(64, 0.5, 60)]

    def test_vocal_pitch_where_the_lead_is_silent_has_no_second_opinion(self):
        n = 60
        vocals, lead = _analysis(n, midi=60), _analysis(n, midi=64)
        lead.f0_conf[:] = 0.1
        notes = decode_notes(_probs(n, pitched=[(10, 40)]), np.zeros(n, np.float32), vocals,
                             pitch_analysis=lead, **DEFAULT_DECODE)
        assert [(x.midi, x.voiced, x.check_midi) for x in notes] == [(60, 1.0, None)]

    def test_check_track_gives_the_second_opinion_on_vocal_pitches(self):
        n = 60
        vocals, check = _analysis(n, midi=60), _analysis(n, midi=67)
        notes = decode_notes(_probs(n, pitched=[(10, 40)]), np.zeros(n, np.float32), vocals,
                             check_analysis=check, **DEFAULT_DECODE)
        assert [(x.midi, x.check_midi) for x in notes] == [(60, 67)]
        check.f0_conf[:] = 0.1
        notes = decode_notes(_probs(n, pitched=[(10, 40)]), np.zeros(n, np.float32), vocals,
                             check_analysis=check, **DEFAULT_DECODE)
        assert notes[0].check_midi is None
        # without any check track there is no second opinion
        assert decode_notes(_probs(n, pitched=[(10, 40)]), np.zeros(n, np.float32), vocals,
                            **DEFAULT_DECODE)[0].check_midi is None

    def test_freestyle_and_continued_notes_are_not_tracked(self):
        n = 100
        a = _analysis(n, midi=65)
        a.f0_conf[:] = 0.1
        a.f0_conf[10:20] = 0.95
        onset = np.zeros(n, np.float32)
        onset[20] = 0.9
        notes = decode_notes(_probs(n, pitched=[(10, 40)], free=[(60, 80)]), onset, a, **DEFAULT_DECODE)
        assert [(x.voiced, x.freestyle) for x in notes] == [(1.0, False), (0.0, False), (0.0, True)]


# ── model files ─────────────────────────────────────────────────────────────

class TestModel:
    def test_save_load_roundtrip_and_predict(self, tmp_path):
        torch.manual_seed(0)
        net = SegNet()
        path = tmp_path / "m.pt"
        save_model(path, net, {"onset_thr": 0.3}, {"train_songs": 1})
        loaded, decode = load_model(path)
        assert decode["onset_thr"] == 0.3 and decode["min_note_frames"] == DEFAULT_DECODE["min_note_frames"]
        x = model_input(_analysis(2300))  # longer than one chunk
        p1, o1 = predict(net.eval(), x)
        p2, o2 = predict(loaded, x)
        assert p1.shape == (2300, 3) and o1.shape == (2300,)
        assert np.allclose(p1, p2, atol=1e-5) and np.allclose(o1, o2, atol=1e-5)
        assert np.allclose(p1.sum(1), 1.0, atol=1e-4)

    def test_rejects_foreign_file(self, tmp_path):
        path = tmp_path / "x.pt"
        torch.save({"something": 1}, path)
        with pytest.raises(ValueError, match="not a segmentation model"):
            load_model(path)


# ── lyrics placement ────────────────────────────────────────────────────────

class _FakeHyphenator:
    def syllables(self, word):
        cut = {"hello": 3, "dancing": 3}.get(word.lower())
        return [word[:cut], word[cut:]] if cut else [word]


@pytest.fixture
def fake_hyphen(monkeypatch):
    monkeypatch.setattr(seg_lyrics, "_hyphenator", lambda language: _FakeHyphenator())


def _seg(word, start, end, line_break=False):
    s = MidiSegment("C4", start, end, word)
    s.line_break_after = line_break
    return s


class TestSyllables:
    def test_tokens_continuations_and_line_starts(self, fake_hyphen):
        segs = [_seg("Hello ", 0.0, 0.4), _seg("~ ", 0.4, 0.8, line_break=True),
                _seg("world ", 1.0, 1.5)]
        syl = seg_lyrics.syllables_from_segments(segs, "en")
        assert [s.text for s in syl] == ["Hel", "lo ", "world "]
        assert syl[0].line_start and not syl[1].line_start and syl[2].line_start
        assert syl[1].end_ms == pytest.approx(800)  # continuation extends the word
        assert syl[0].start_ms == 0 and syl[0].end_ms == pytest.approx(syl[1].start_ms)

    def test_without_hyphenator(self, monkeypatch):
        monkeypatch.setattr(seg_lyrics, "_hyphenator", lambda language: None)
        syl = seg_lyrics.syllables_from_segments([_seg("dancing ", 0, 1)], "en")
        assert [s.text for s in syl] == ["dancing "]

    def test_hyphen_chain_is_sung_piece_by_piece(self, fake_hyphen):
        syl = seg_lyrics.syllables_from_segments([_seg("Ooh-ooh-oh, ", 0.0, 1.1)], "en")
        assert [s.text for s in syl] == ["Ooh-", "ooh-", "oh, "]
        assert syl[0].start_ms == 0 and syl[-1].end_ms == pytest.approx(1100)

    def test_no_syllable_of_hyphens_only(self, fake_hyphen):
        syl = seg_lyrics.syllables_from_segments([_seg("la--la ", 0.0, 1.0), _seg("-oh ", 1.0, 1.5)], "en")
        assert [s.text for s in syl] == ["la--", "la ", "-oh "]

    def test_pieces_of_a_hyphenated_word_are_hyphenated_further(self, fake_hyphen):
        syl = seg_lyrics.syllables_from_segments([_seg("hello-dancing ", 0.0, 1.2)], "en")
        assert [s.text for s in syl] == ["hel", "lo-", "dan", "cing "]

    def test_punctuation_stays_with_the_first_and_last_syllable(self, fake_hyphen):
        segs = [_seg("hello-dancing, ", 0.0, 1.2), _seg("(dancing) ", 1.2, 2.0)]
        syl = seg_lyrics.syllables_from_segments(segs, "en")
        assert [s.text for s in syl] == ["hel", "lo-", "dan", "cing, ", "(dan", "cing) "]


def _notes(*spans):
    return [PredictedNote(a, b, 60) for a, b in spans]


class TestPlaceLyrics:
    def test_one_syllable_per_note(self):
        syl = [seg_lyrics.Syllable("one ", 0, 400), seg_lyrics.Syllable("two ", 500, 900)]
        segs = seg_lyrics.place_lyrics(_notes((0.0, 0.4), (0.5, 0.9)), syl)
        assert [s.word for s in segs] == ["one ", "two "]

    def test_extra_notes_become_continuations_with_space_on_last(self):
        syl = [seg_lyrics.Syllable("mind ", 0, 1500), seg_lyrics.Syllable("now ", 2000, 2400)]
        segs = seg_lyrics.place_lyrics(_notes((0.0, 0.5), (0.5, 1.0), (1.0, 1.5), (2.0, 2.4)), syl)
        assert [s.word for s in segs] == ["mind", "~", "~ ", "now "]

    def test_missing_notes_merge_syllables(self):
        syl = [seg_lyrics.Syllable("a ", 0, 200), seg_lyrics.Syllable("b ", 250, 400),
               seg_lyrics.Syllable("c ", 2000, 2300)]
        segs = seg_lyrics.place_lyrics(_notes((0.0, 0.4), (2.0, 2.3)), syl)
        assert [s.word for s in segs] == ["a b ", "c "]

    def test_syllables_without_notes_keep_their_order(self):
        """b is nearer the next note and c nearer the previous one, but c is sung after b."""
        syl = [seg_lyrics.Syllable("a ", 0, 250), seg_lyrics.Syllable("b ", 300, 500),
               seg_lyrics.Syllable("c ", 950, 1000), seg_lyrics.Syllable("d ", 1100, 1300)]
        segs = seg_lyrics.place_lyrics(_notes((0.0, 1.0), (1.1, 1.3)), syl)
        assert [s.word for s in segs] == ["a ", "b c d "]

    def test_no_syllable_moves_into_the_next_line(self):
        """The last word of a line stays there, although the next line's note is nearer."""
        syl = [seg_lyrics.Syllable("the ", 0, 500, line_start=True), seg_lyrics.Syllable("end ", 1500, 1800),
               seg_lyrics.Syllable("You ", 2000, 2200, line_start=True)]
        segs = seg_lyrics.place_lyrics(_notes((0.0, 0.5), (1.95, 2.2)), syl)
        assert [s.word for s in segs] == ["the end ", "You "]
        assert segs[0].line_break_after

    def test_no_syllable_moves_into_the_previous_line(self):
        syl = [seg_lyrics.Syllable("a ", 0, 200, line_start=True), seg_lyrics.Syllable("b ", 300, 500),
               seg_lyrics.Syllable("c ", 600, 800, line_start=True), seg_lyrics.Syllable("d ", 2800, 2900),
               seg_lyrics.Syllable("e ", 3000, 3200)]
        segs = seg_lyrics.place_lyrics(_notes((0.0, 0.5), (3.0, 3.2)), syl)
        assert [s.word for s in segs] == ["a b ", "c d e "]  # c is nearer the first note
        assert segs[0].line_break_after

    def test_trailing_syllables_appended(self):
        syl = [seg_lyrics.Syllable("a ", 0, 200), seg_lyrics.Syllable("end ", 5000, 5200)]
        segs = seg_lyrics.place_lyrics(_notes((0.0, 0.2)), syl)
        assert segs[0].word.split() == ["a", "end"]

    def test_lines_after_the_last_note_are_left_out(self):
        """The rest of the last line joins its last note; a line after it, which
        the model has no note for, is not appended to the line before."""
        syl = [seg_lyrics.Syllable("a ", 0, 200, line_start=True), seg_lyrics.Syllable("end ", 5000, 5200),
               seg_lyrics.Syllable("b ", 20000, 20200, line_start=True), seg_lyrics.Syllable("c ", 20300, 20500)]
        segs = seg_lyrics.place_lyrics(_notes((0.0, 0.2)), syl)
        assert [s.word for s in segs] == ["a end "]
        syl = [seg_lyrics.Syllable("a ", 0, 200), seg_lyrics.Syllable("b ", 1000, 1200, line_start=True)]
        assert [s.word for s in seg_lyrics.place_lyrics(_notes((0.0, 0.2)), syl)] == ["a "]

    def test_a_line_without_a_note_is_left_out(self):
        """A short line between two notes, which the model has no note for, is not
        put onto the line of the next note."""
        syl = [seg_lyrics.Syllable("a ", 0, 200, line_start=True),
               seg_lyrics.Syllable("oh ", 1000, 1200, line_start=True),
               seg_lyrics.Syllable("c ", 2000, 2200, line_start=True), seg_lyrics.Syllable("d ", 2300, 2500)]
        segs = seg_lyrics.place_lyrics(_notes((0.0, 0.2), (2.3, 2.5)), syl)
        assert [s.word for s in segs] == ["a ", "c d "]
        assert segs[0].line_break_after
        # also when the next note starts its line
        segs = seg_lyrics.place_lyrics(_notes((0.0, 0.2), (2.0, 2.2)), syl[:3])
        assert [s.word for s in segs] == ["a ", "c "]
        assert segs[0].line_break_after

    def test_gap_split_leaves_out_the_lines_between_the_notes(self):
        gap = [seg_lyrics.Syllable("b ", 300, 500), seg_lyrics.Syllable("oh ", 1000, 1200, line_start=True),
               seg_lyrics.Syllable("c ", 2000, 2200, line_start=True)]
        assert seg_lyrics._gap_split(gap, 250.0, 2300.0, False) == (1, 2)  # b before, c after, oh out
        assert seg_lyrics._gap_split(gap, 250.0, 2300.0, True) == (1, 3)   # the next note starts a line
        assert seg_lyrics._gap_split(gap[:1], 250.0, 2300.0, False) == (1, 1)

    def test_line_break_before_line_start(self):
        syl = [seg_lyrics.Syllable("a ", 0, 200, line_start=True), seg_lyrics.Syllable("b ", 1000, 1200, line_start=True)]
        segs = seg_lyrics.place_lyrics(_notes((0.0, 0.2), (1.0, 1.2)), syl)
        assert segs[0].line_break_after and not segs[1].line_break_after

    def test_freestyle_and_note_names(self):
        notes = [PredictedNote(0.0, 0.5, 69, freestyle=True)]
        segs = seg_lyrics.place_lyrics(notes, [seg_lyrics.Syllable("hey ", 0, 500)])
        assert segs[0].note_type == "F" and segs[0].note == "A4"

    def test_no_syllables_gives_no_segments(self):
        assert seg_lyrics.place_lyrics(_notes((0.0, 0.5)), []) == []

    def test_note_far_from_all_syllables_keeps_path(self):
        # syllables only at the start, then a note 30 s later (outside the band)
        syl = [seg_lyrics.Syllable("a ", 0, 300), seg_lyrics.Syllable("b ", 400, 700)]
        segs = seg_lyrics.place_lyrics(_notes((0.0, 0.3), (0.4, 0.7), (30.0, 30.5)), syl)
        assert len(segs) == 3
        assert segs[0].word.startswith("a")
        assert "b" in "".join(s.word for s in segs)  # no syllable is lost

    def test_widening_when_band_starts_beyond_reachable_syllables(self):
        # 30 syllables in the first 15 s, 3 more at 60 s; only two early notes and
        # one at 60 s. The band of the last note starts at syllable 30, far beyond
        # what the two early notes can reach, so the row must be widened.
        syl = [seg_lyrics.Syllable(f"e{i} ", i * 500, i * 500 + 400) for i in range(30)]
        syl += [seg_lyrics.Syllable(f"l{i} ", 60000 + i * 500, 60000 + i * 500 + 400) for i in range(3)]
        path = seg_lyrics.align_syllables(np.array([0.0, 500.0, 60000.0]), syl)
        assert len(path) == 3
        assert path[0] == (0, True)                     # a real path, not a fabricated one
        assert [j for j, _ in path] == sorted(j for j, _ in path)
        segs = seg_lyrics.place_lyrics(_notes((0.0, 0.4), (0.5, 0.9), (60.0, 60.4)), syl)
        text = "".join(s.word for s in segs)
        assert all(f"e{i} " in text for i in range(30)) and all(f"l{i} " in text for i in range(3))

    def test_unreachable_rows_are_not_finite(self):
        syl = [seg_lyrics.Syllable("a ", 0, 300)]
        path = seg_lyrics.align_syllables(np.array([0.0, 400.0]), syl)
        assert path == [(0, True), (0, False)]

    def test_alignment_is_monotonic(self):
        rng = np.random.default_rng(1)
        starts = np.sort(rng.uniform(0, 60000, 120))
        syl = [seg_lyrics.Syllable(f"s{i} ", t, t + 200) for i, t in enumerate(np.sort(rng.uniform(0, 60000, 90)))]
        path = seg_lyrics.align_syllables(starts, syl)
        idx = [j for j, _ in path]
        assert idx == sorted(idx)

    def test_same_path_as_the_former_dense_tables(self):
        rng = np.random.default_rng(5)
        for _ in range(150):
            length = rng.uniform(5000, 90000)
            starts = np.sort(rng.uniform(0, length, rng.integers(1, 60)))
            syl_starts = np.sort(rng.uniform(0, length, rng.integers(1, 60)))
            if rng.random() < 0.3:  # notes far from all syllables: the rows are widened
                starts = np.sort(np.concatenate([starts, rng.uniform(length + 20000, length + 40000, 3)]))
            if rng.random() < 0.3:  # equal times: ties between paths
                starts = np.round(starts / 1000) * 1000
                syl_starts = np.round(syl_starts / 1000) * 1000
            syl = [seg_lyrics.Syllable(f"s{i} ", t, t + rng.uniform(50, 900)) for i, t in enumerate(syl_starts)]
            assert seg_lyrics.align_syllables(starts, syl) == _former_align_syllables(starts, syl)

    def test_memory_grows_with_the_notes_only(self):
        import tracemalloc

        # 12.5 minutes: 1500 notes and syllables, 0.5 s apart. Dense tables took
        # 1500 x 1500 x 24 B = 51 MB here (an hour: 1.2 GB), the bands about 2 MB.
        starts = np.arange(1500) * 500.0
        syl = [seg_lyrics.Syllable(f"s{i} ", t, t + 400) for i, t in enumerate(starts)]
        tracemalloc.start()
        try:
            path = seg_lyrics.align_syllables(starts, syl)
            peak = tracemalloc.get_traced_memory()[1]
        finally:
            tracemalloc.stop()
        assert path == [(i, True) for i in range(1500)]
        assert peak < 10 * 2 ** 20


def _former_align_syllables(note_starts_ms, syllables):
    """align_syllables as it was, with dense notes x syllables tables."""
    MAX_SKIP, BAND_MS = seg_lyrics.MAX_SKIP, seg_lyrics.BAND_MS
    k_notes, m = len(note_starts_ms), len(syllables)
    if k_notes == 0 or m == 0:
        return []
    inf = np.inf
    sa = np.array([s.start_ms for s in syllables])
    sb = np.array([s.end_ms for s in syllables])
    dp = np.full((k_notes, m), inf)
    back = np.full((k_notes, m, 2), -1, dtype=np.int64)

    def start_cost(i, j):
        return min(abs(note_starts_ms[i] - sa[j]), seg_lyrics.MAX_START_COST_MS)

    for j in range(min(m, MAX_SKIP + 1)):
        dp[0, j] = start_cost(0, j) + j * seg_lyrics.DROP_COST_MS
        back[0, j] = (-1, 1)

    def fill_row(i, j_from, j_to):
        for j in range(max(j_from, 0), min(j_to, m)):
            best = dp[i - 1, j] + seg_lyrics.CONTINUE_COST_MS + max(0.0, note_starts_ms[i] - sb[j])
            arg = (j, 0)
            for skip in range(MAX_SKIP + 1):
                pj = j - 1 - skip
                if pj < 0:
                    break
                c = dp[i - 1, pj] + start_cost(i, j) + skip * seg_lyrics.DROP_COST_MS
                if c < best:
                    best, arg = c, (pj, 1)
            dp[i, j] = best
            back[i, j] = arg

    for i in range(1, k_notes):
        lo = int(np.searchsorted(sa, note_starts_ms[i] - BAND_MS))
        hi = int(np.searchsorted(sa, note_starts_ms[i] + BAND_MS))
        fill_row(i, lo - MAX_SKIP, hi + 1)
        if not np.isfinite(dp[i]).any():
            reach = np.flatnonzero(np.isfinite(dp[i - 1]))
            if len(reach):
                fill_row(i, int(reach[0]), int(reach[-1]) + MAX_SKIP + 2)
    final = dp[k_notes - 1] + (m - 1 - np.arange(m)) * seg_lyrics.DROP_COST_MS
    if not np.isfinite(final).any():
        return []
    j = int(np.argmin(final))
    path = [(0, True)] * k_notes
    for i in range(k_notes - 1, -1, -1):
        pj, is_start = back[i, j]
        path[i] = (j, bool(is_start))
        if pj >= 0:
            j = int(pj)
    return path


# ── pipeline step ───────────────────────────────────────────────────────────

def _syllables(*syllables):
    """Syllables of (text, start s, end s) or (text, start s, end s, starts a line)."""
    return [seg_lyrics.Syllable(text, start * 1000, end * 1000, *rest) for text, start, end, *rest in syllables]


class TestSplitFreestyleAtWords:
    """A freestyle region of the model is one note: it is cut at the starts of the words in it."""

    def test_each_word_gets_its_part_of_the_note(self):
        notes = [PredictedNote(1.0, 4.0, 57, freestyle=True)]
        syllables = _syllables(("get ", 1.0, 1.5), ("out ", 2.0, 2.4), ("now ", 3.2, 3.9))
        parts = seg_lyrics.split_freestyle_at_words(notes, syllables)
        assert [(p.start, p.end, p.midi, p.freestyle) for p in parts] == [
            (1.0, 2.0, 57, True), (2.0, 3.2, 57, True), (3.2, 4.0, 57, True)]
        assert [s.word for s in seg_lyrics.place_lyrics(parts, syllables)] == ["get ", "out ", "now "]

    def test_the_stretch_before_the_first_word_goes_to_that_word(self):
        """The passage starts before the alignment says so: no part without a word, which would hold
        the last word of the line before as a continuation."""
        notes = [PredictedNote(0.2, 0.8, 60, voiced=1.0), PredictedNote(1.0, 3.0, 57, freestyle=True),
                 PredictedNote(3.1, 3.5, 62, voiced=1.0)]
        syllables = _syllables(("zero ", 0.2, 0.8, True), ("a ", 1.5, 1.9, True), ("b ", 2.0, 2.4),
                               ("c ", 2.5, 2.9), ("d ", 3.1, 3.5, True))
        parts = seg_lyrics.split_freestyle_at_words(notes, syllables)
        assert [(p.start, p.end) for p in parts] == [(0.2, 0.8), (1.0, 2.0), (2.0, 2.5), (2.5, 3.0), (3.1, 3.5)]
        segments = seg_lyrics.place_lyrics(parts, syllables)
        assert [(s.word, s.note_type, s.line_break_after) for s in segments] == [
            ("zero ", ":", True), ("a ", "F", False), ("b ", "F", False), ("c ", "F", True), ("d ", ":", False)]

    def test_a_word_that_starts_before_the_note_keeps_the_first_part(self):
        notes = [PredictedNote(0.0, 0.4, 60, voiced=1.0), PredictedNote(1.0, 3.0, 57, freestyle=True)]
        syllables = _syllables(("la ", 0.0, 0.4), ("x ", 0.7, 1.4), ("a ", 1.5, 2.1), ("b ", 2.2, 2.9))
        parts = seg_lyrics.split_freestyle_at_words(notes, syllables)
        assert [(p.start, p.end) for p in parts] == [(0.0, 0.4), (1.0, 1.5), (1.5, 2.2), (2.2, 3.0)]
        assert [s.word for s in seg_lyrics.place_lyrics(parts, syllables)] == ["la ", "x ", "a ", "b "]

    def test_a_word_sung_in_the_note_before_does_not_keep_the_first_part(self):
        # "la" starts within the note before, which is there for it
        notes = [PredictedNote(0.0, 0.9, 60, voiced=1.0), PredictedNote(1.0, 3.0, 57, freestyle=True)]
        syllables = _syllables(("oh ", 0.0, 0.3), ("la ", 0.5, 0.9), ("a ", 1.5, 2.1), ("b ", 2.2, 2.9))
        parts = seg_lyrics.split_freestyle_at_words(notes, syllables)
        assert [(p.start, p.end) for p in parts] == [(0.0, 0.9), (1.0, 2.2), (2.2, 3.0)]

    def test_a_note_that_overlaps_the_one_before_gets_no_part_without_a_word(self):
        notes = [PredictedNote(0.0, 1.5, 60, voiced=1.0), PredictedNote(1.0, 3.0, 57, freestyle=True)]
        syllables = _syllables(("la ", 0.0, 0.9), ("a ", 1.3, 2.0), ("b ", 2.2, 2.9))
        parts = seg_lyrics.split_freestyle_at_words(notes, syllables)
        assert [(p.start, p.end) for p in parts] == [(0.0, 1.5), (1.0, 2.2), (2.2, 3.0)]

    def test_the_syllables_of_a_word_stay_in_one_note(self):
        notes = [PredictedNote(0.0, 2.0, 57, freestyle=True)]
        syllables = _syllables(("hur", 0.0, 0.5), ("ri", 0.5, 1.0), ("cane ", 1.0, 2.0))
        assert seg_lyrics.split_freestyle_at_words(notes, syllables) == notes

    def test_a_line_starts_a_word(self):
        notes = [PredictedNote(0.0, 2.0, 57, freestyle=True)]
        syllables = _syllables(("one", 0.0, 0.5), ("two ", 1.0, 2.0, True))
        assert [p.start for p in seg_lyrics.split_freestyle_at_words(notes, syllables)] == [0.0, 1.0]

    def test_pitched_notes_are_not_cut(self):
        notes = [PredictedNote(0.0, 2.0, 57, voiced=0.9, check_midi=58)]
        syllables = _syllables(("one ", 0.0, 0.5), ("two ", 1.0, 2.0))
        assert seg_lyrics.split_freestyle_at_words(notes, syllables) == notes

    def test_no_part_is_shorter_than_a_tenth_of_a_second(self):
        notes = [PredictedNote(1.0, 3.0, 57, freestyle=True)]
        # too close to the start, to the word before, and to the end
        syllables = _syllables(("a ", 1.0, 1.04), ("b ", 1.05, 1.5), ("c ", 2.0, 2.04), ("d ", 2.05, 2.5),
                               ("e ", 2.95, 3.0))
        assert [(p.start, p.end) for p in seg_lyrics.split_freestyle_at_words(notes, syllables)] == [
            (1.0, 2.0), (2.0, 3.0)]

    def test_words_outside_the_note_do_not_cut_it(self):
        notes = [PredictedNote(1.0, 2.0, 57, freestyle=True), PredictedNote(5.0, 6.0, 60)]
        syllables = _syllables(("before ", 0.2, 0.8), ("after ", 2.5, 3.0), ("sung ", 5.0, 6.0))
        assert seg_lyrics.split_freestyle_at_words(notes, syllables) == notes
        assert seg_lyrics.split_freestyle_at_words(notes, []) == notes
        assert seg_lyrics.split_freestyle_at_words([], syllables) == []


class TestSegmenter:
    def test_missing_model_keeps_segments(self, tmp_path):
        assert segmenter.segment_with_model([_seg("a ", 0, 1)], str(tmp_path / "v.wav"),
                                            str(tmp_path / "none.pt"), "en") is None

    def test_missing_vocal_keeps_segments(self, tmp_path, capsys):
        model = tmp_path / "m.pt"
        save_model(model, SegNet())
        missing = str(tmp_path / "missing.wav")
        assert segmenter.segment_with_model([_seg("a ", 0, 1)], missing, str(model), "en") is None
        out = capsys.readouterr().out
        assert "could not read the separated vocal" in out and "missing.wav" in out

    def test_no_vocal_keeps_segments(self, tmp_path, capsys):
        model = tmp_path / "m.pt"
        save_model(model, SegNet())
        assert segmenter.segment_with_model([_seg("a ", 0, 1)], "", str(model), "en") is None
        assert "no separated vocal" in capsys.readouterr().out

    def test_unreadable_vocal_names_file_and_reason(self, tmp_path, monkeypatch, capsys):
        model = tmp_path / "m.pt"
        save_model(model, SegNet())
        import modules.Segmentation.features as feats

        def locked(path):
            raise PermissionError(13, "Permission denied")
        monkeypatch.setattr(feats, "load_vocal", locked)
        assert segmenter.segment_with_model([_seg("a ", 0, 1)], str(tmp_path / "vocals.wav"),
                                            str(model), "en") is None
        out = capsys.readouterr().out
        assert "vocals.wav" in out and "Permission denied" in out

    def test_vocal_is_read_even_when_an_existence_check_misses_it(self, tmp_path, monkeypatch, fake_hyphen):
        model = tmp_path / "m.pt"
        save_model(model, SegNet())
        vocal = str(tmp_path / "v.wav")
        import modules.Segmentation.decode as dec
        import modules.Segmentation.features as feats
        isfile = os.path.isfile
        monkeypatch.setattr(os.path, "isfile", lambda p: False if p == vocal else isfile(p))
        monkeypatch.setattr(feats, "load_vocal", lambda p: np.zeros(16000, np.float32))
        monkeypatch.setattr(feats, "analyse_vocal", lambda y: _analysis(200))
        monkeypatch.setattr(dec, "decode_notes", lambda *a, **k: _notes((0.0, 0.5), (0.6, 1.0)))
        result = segmenter.segment_with_model([_seg("hello ", 0, 1)], vocal, str(model), "en")
        assert result is not None and result.pitch_audio_path == vocal

    def test_errors_fail_open(self, tmp_path, monkeypatch):
        model = tmp_path / "m.pt"
        save_model(model, SegNet())
        vocal = tmp_path / "v.wav"
        vocal.write_bytes(b"not audio")
        import modules.Segmentation.features as feats
        monkeypatch.setattr(feats, "load_vocal", lambda p: (_ for _ in ()).throw(RuntimeError("boom")))
        assert segmenter.segment_with_model([_seg("a ", 0, 1)], str(vocal), str(model), "en") is None

    def test_unplaceable_lyrics_keep_segments(self, tmp_path, monkeypatch):
        model = tmp_path / "m.pt"
        save_model(model, SegNet())
        vocal = tmp_path / "v.wav"
        vocal.write_bytes(b"x")
        import modules.Segmentation.decode as dec
        import modules.Segmentation.features as feats
        monkeypatch.setattr(feats, "load_vocal", lambda p: np.zeros(16000, np.float32))
        monkeypatch.setattr(feats, "analyse_vocal", lambda y: _analysis(200))
        monkeypatch.setattr(dec, "decode_notes", lambda *a, **k: _notes((0.0, 0.5)))
        monkeypatch.setattr(seg_lyrics, "place_lyrics", lambda notes, syl, **kwargs: [])
        assert segmenter.segment_with_model([_seg("hello ", 0, 1)], str(vocal), str(model), "en") is None

    def test_success_path(self, tmp_path, monkeypatch, fake_hyphen):
        model = tmp_path / "m.pt"
        save_model(model, SegNet())
        vocal = tmp_path / "v.wav"
        vocal.write_bytes(b"x")
        import modules.Segmentation.decode as dec
        import modules.Segmentation.features as feats
        monkeypatch.setattr(feats, "load_vocal", lambda p: np.zeros(16000, np.float32))
        monkeypatch.setattr(feats, "analyse_vocal", lambda y: _analysis(200))
        monkeypatch.setattr(dec, "decode_notes", lambda *a, **k: _notes((0.0, 0.5), (0.6, 1.0)))
        result = segmenter.segment_with_model([_seg("hello ", 0, 1)], str(vocal), str(model), "en")
        assert [s.word for s in result.segments] == ["hel", "lo "]
        assert result.pitch_audio_path == str(vocal)

    def _model_and_notes(self, tmp_path, monkeypatch, *spans):
        model = tmp_path / "m.pt"
        save_model(model, SegNet())
        vocal = tmp_path / "v.wav"
        vocal.write_bytes(b"x")
        import modules.Segmentation.decode as dec
        import modules.Segmentation.features as feats
        monkeypatch.setattr(feats, "load_vocal", lambda p: np.zeros(16000, np.float32))
        monkeypatch.setattr(feats, "analyse_vocal", lambda y: _analysis(200))
        monkeypatch.setattr(dec, "decode_notes", lambda *a, **k: _notes(*spans))
        return str(vocal), str(model)

    def test_a_word_starts_where_the_transcription_heard_it(self, tmp_path, monkeypatch, fake_hyphen):
        """The alignment starts "you" late in the held note, where no note begins; one begins
        where it was heard."""
        vocal, model = self._model_and_notes(tmp_path, monkeypatch, (0.0, 0.4), (0.5, 1.2), (1.3, 1.9))
        words = [_seg("oh ", 0.0, 1.0), _seg("you ", 1.05, 1.9)]
        heard = [("Oh", 0.02, 0.4), ("you", 0.52, 1.0)]
        alone = segmenter.segment_with_model(words, vocal, model, "en")
        assert [s.word for s in alone.segments] == ["oh", "~ ", "you "] and alone.heard_starts is None
        result = segmenter.segment_with_model(words, vocal, model, "en", heard_words=heard)
        assert [s.word for s in result.segments] == ["oh ", "you", "~ "]
        assert result.heard_starts == 1
        assert [(s.start, s.end) for s in result.segments] == [(s.start, s.end) for s in alone.segments]

    def test_heard_words_that_change_nothing(self, tmp_path, monkeypatch, fake_hyphen):
        vocal, model = self._model_and_notes(tmp_path, monkeypatch, (0.0, 0.4), (0.5, 1.2), (1.3, 1.9))
        words = [_seg("oh ", 0.0, 1.2), _seg("you ", 1.3, 1.9)]
        result = segmenter.segment_with_model(words, vocal, model, "en", heard_words=[("oh", 0.0, 0.4), ("you", 1.31, 1.8)])
        assert [s.word for s in result.segments] == ["oh", "~ ", "you "] and result.heard_starts == 0
        # a note begins at the aligned start as well as at the heard one: the word stays
        result = segmenter.segment_with_model(words, vocal, model, "en", heard_words=[("oh", 0.0, 0.4), ("you", 0.52, 1.0)])
        assert [s.word for s in result.segments] == ["oh", "~ ", "you "] and result.heard_starts == 0
        assert segmenter.segment_with_model(words, vocal, model, "en", heard_words=[]).heard_starts is None

    def test_the_notes_are_kept_when_the_heard_words_fail(self, tmp_path, monkeypatch, fake_hyphen, capsys):
        vocal, model = self._model_and_notes(tmp_path, monkeypatch, (0.0, 0.4), (0.5, 1.2), (1.3, 1.9))
        import modules.Segmentation.heard_starts as heard_starts
        monkeypatch.setattr(heard_starts, "start_where_heard", lambda *a, **k: 1 / 0)
        result = segmenter.segment_with_model([_seg("oh ", 0.0, 1.2), _seg("you ", 1.3, 1.9)], vocal, model, "en",
                                              heard_words=[("you", 0.52, 1.0)])
        assert [s.word for s in result.segments] == ["oh", "~ ", "you "] and result.heard_starts is None
        assert "were not compared with the transcription" in capsys.readouterr().out

    def test_whole_words_without_splitting(self, tmp_path, monkeypatch, fake_hyphen):
        model = tmp_path / "m.pt"
        save_model(model, SegNet())
        vocal = tmp_path / "v.wav"
        vocal.write_bytes(b"x")
        import modules.Segmentation.decode as dec
        import modules.Segmentation.features as feats
        monkeypatch.setattr(feats, "load_vocal", lambda p: np.zeros(16000, np.float32))
        monkeypatch.setattr(feats, "analyse_vocal", lambda y: _analysis(200))
        monkeypatch.setattr(dec, "decode_notes", lambda *a, **k: _notes((0.0, 0.5), (0.6, 1.0)))
        result = segmenter.segment_with_model([_seg("hello ", 0, 1)], str(vocal), str(model), "en",
                                              split_words=False)
        assert [s.word for s in result.segments] == ["hello", "~ "]

    def test_a_freestyle_note_of_the_model_gets_a_note_for_each_word(self, tmp_path, monkeypatch, fake_hyphen):
        model = tmp_path / "m.pt"
        save_model(model, SegNet())
        vocal = tmp_path / "v.wav"
        vocal.write_bytes(b"x")
        import modules.Segmentation.decode as dec
        import modules.Segmentation.features as feats
        monkeypatch.setattr(feats, "load_vocal", lambda p: np.zeros(16000, np.float32))
        monkeypatch.setattr(feats, "analyse_vocal", lambda y: _analysis(200))
        monkeypatch.setattr(dec, "decode_notes", lambda *a, **k: [PredictedNote(0.0, 0.4, 60, voiced=1.0),
                                                                  PredictedNote(1.0, 2.5, 55, freestyle=True)])
        words = [_seg("la ", 0.0, 0.4), _seg("get ", 1.0, 1.4), _seg("out ", 1.5, 1.9), _seg("now ", 2.0, 2.5)]
        result = segmenter.segment_with_model(words, str(vocal), str(model), "en")
        assert [(s.word, s.note_type, s.start, s.end) for s in result.segments] == [
            ("la ", ":", 0.0, 0.4), ("get ", "F", 1.0, 1.5), ("out ", "F", 1.5, 2.0), ("now ", "F", 2.0, 2.5)]
        assert [s.pitch_locked for s in result.segments] == [True, False, False, False]

    def test_well_tracked_notes_lock_their_pitch(self):
        notes = [PredictedNote(0.0, 0.5, 60, voiced=0.5, check_midi=62),
                 PredictedNote(0.5, 1.0, 62, voiced=0.49, check_midi=62),
                 PredictedNote(1.0, 1.5, 64, freestyle=True, voiced=1.0)]
        segments = [_seg("a ", 0.0, 0.5), _seg("b ", 0.5, 1.0), _seg("c ", 1.0, 1.5)]
        assert segmenter.lock_pitches(segments, notes) == 1
        assert [(s.pitch_locked, s.check_midi) for s in segments] == [(True, 62), (False, 62), (False, None)]

    def test_new_segments_are_not_locked(self):
        seg = MidiSegment("C4", 0.0, 1.0, "a ")
        assert seg.pitch_locked is False and seg.check_midi is None


# ── lead-vocal pitch ────────────────────────────────────────────────────────

from modules.Segmentation import lead_vocal  # noqa: E402


def _write_stems(folder: str, names: dict[str, str]) -> None:
    """The stems as the separation library writes them: WAV files, here of silence."""
    import soundfile as sf
    for name in names.values():
        sf.write(os.path.join(folder, f"{name}.wav"), np.zeros((800, 2), dtype=np.float32), 8000)


class TestLeadVocalPitch:
    def test_decode_prefers_pitch_analysis(self):
        n = 60
        vocals, lead = _analysis(n, midi=60), _analysis(n, midi=64)
        notes = decode_notes(_probs(n, pitched=[(10, 40)]), np.zeros(n, np.float32), vocals,
                             pitch_analysis=lead, **DEFAULT_DECODE)
        assert [x.midi for x in notes] == [64]

    def test_decode_falls_back_where_lead_is_silent(self):
        n = 80
        vocals, lead = _analysis(n, midi=60), _analysis(n, midi=64)
        lead.f0_conf[40:] = 0.1  # lead silent in the second note
        onset = np.zeros(n, np.float32)
        onset[40] = 0.9
        notes = decode_notes(_probs(n, pitched=[(10, 70)]), onset, vocals, pitch_analysis=lead, **DEFAULT_DECODE)
        assert [x.midi for x in notes] == [64, 60]

    def test_rule(self):
        vocals = _analysis(100)
        good, bad = _analysis(100), _analysis(100)
        bad.f0_conf[:30] = 0.1  # lost 30 % of the singing
        assert lead_vocal.voiced_ratio(good, vocals) == pytest.approx(1.0)
        assert lead_vocal.choose_pitch_source(vocals, good)[0] is good
        chosen, ratio = lead_vocal.choose_pitch_source(vocals, bad)
        assert chosen is None and ratio == pytest.approx(0.7)
        assert lead_vocal.choose_pitch_source(vocals, None) == (None, 0.0)

    def test_karaoke_model_is_known_to_the_separator(self):
        # The separator downloads only the models it lists; a renamed or unknown
        # model would make every lead-vocal separation fail at run time.
        import json
        from pathlib import Path

        import audio_separator

        listed = json.loads((Path(audio_separator.__file__).parent / "models.json").read_text(encoding="utf-8"))
        roformers = listed["roformer_download_list"].values()
        assert any(lead_vocal.KARAOKE_MODEL in files for files in roformers)

    def test_separation_is_cached(self, tmp_path, monkeypatch):
        calls = []

        class FakeSeparator:
            def __init__(self, output_dir, **kw):
                self.out = output_dir

            def load_model(self, model_filename):
                calls.append(model_filename)

            def separate(self, path, custom_output_names=None):
                _write_stems(self.out, custom_output_names)

        import os
        import audio_separator.separator as sepmod
        monkeypatch.setattr(sepmod, "Separator", FakeSeparator)
        monkeypatch.setattr(lead_vocal, "free_gpu_memory", lambda: None)
        vocals = tmp_path / "vocals.wav"
        vocals.write_bytes(b"one")
        p1 = lead_vocal.separate_lead_vocal(str(vocals), str(tmp_path))
        p2 = lead_vocal.separate_lead_vocal(str(vocals), str(tmp_path))
        assert p1 == p2 and p1.endswith("lead.wav") and calls == [lead_vocal.KARAOKE_MODEL]
        # another song's vocal file in the same cache folder gets its own lead stem
        other = tmp_path / "other" / "vocals.wav"
        other.parent.mkdir()
        other.write_bytes(b"two")
        p3 = lead_vocal.separate_lead_vocal(str(other), str(tmp_path))
        assert p3 != p1 and len(calls) == 2

    def test_too_little_gpu_memory(self, tmp_path, monkeypatch):
        import audio_separator.separator as sepmod

        def separator(*args, **kwargs):
            raise AssertionError("must not separate")
        monkeypatch.setattr(sepmod, "Separator", separator)
        monkeypatch.setattr(lead_vocal, "free_gpu_memory", lambda: 2 * 2 ** 30)
        vocals = tmp_path / "vocals.wav"
        vocals.write_bytes(b"one")
        with pytest.raises(lead_vocal.NotEnoughGpuMemory, match="only 2.0 GB"):
            lead_vocal.separate_lead_vocal(str(vocals), str(tmp_path))

    def test_unreadable_gpu_memory(self, tmp_path, monkeypatch):
        import audio_separator.separator as sepmod

        def separator(*args, **kwargs):
            raise AssertionError("must not separate")

        def unreadable():
            raise RuntimeError("CUDA error: unknown error")
        monkeypatch.setattr(sepmod, "Separator", separator)
        monkeypatch.setattr(lead_vocal, "free_gpu_memory", unreadable)
        vocals = tmp_path / "vocals.wav"
        vocals.write_bytes(b"one")
        with pytest.raises(lead_vocal.NotEnoughGpuMemory, match="could not be read"):
            lead_vocal.separate_lead_vocal(str(vocals), str(tmp_path))

    def test_free_gpu_memory_is_reported(self, tmp_path, monkeypatch, capsys):
        import os
        import audio_separator.separator as sepmod

        class FakeSeparator:
            def __init__(self, output_dir, **kw):
                self.out = output_dir

            def load_model(self, model_filename):
                pass

            def separate(self, path, custom_output_names=None):
                _write_stems(self.out, custom_output_names)
        monkeypatch.setattr(sepmod, "Separator", FakeSeparator)
        monkeypatch.setattr(lead_vocal, "free_gpu_memory", lambda: 3 * 2 ** 30)
        vocals = tmp_path / "vocals.wav"
        vocals.write_bytes(b"one")
        lead_vocal.separate_lead_vocal(str(vocals), str(tmp_path))
        assert "with 3.0 GB of GPU memory free" in capsys.readouterr().out

    def test_cached_stem_needs_no_gpu_memory(self, tmp_path, monkeypatch):
        monkeypatch.setattr(lead_vocal, "free_gpu_memory", lambda: 0)
        vocals = tmp_path / "vocals.wav"
        vocals.write_bytes(b"one")
        out_dir = tmp_path / "lead_vocal" / lead_vocal.KARAOKE_MODEL[:-len(".ckpt")] / lead_vocal._source_key(
            str(vocals))
        out_dir.mkdir(parents=True)
        (out_dir / "lead.wav").write_bytes(b"lead")
        assert lead_vocal.separate_lead_vocal(str(vocals), str(tmp_path)) == str(out_dir / "lead.wav")

    def test_analysis_comes_with_the_stem_path(self, monkeypatch):
        import modules.Segmentation.features as feats
        monkeypatch.setattr(lead_vocal, "separate_lead_vocal", lambda v, c, **kw: "cache/lead.wav")
        monkeypatch.setattr(feats, "load_vocal", lambda p: np.zeros(160, np.float32))
        monkeypatch.setattr(feats, "analyse_vocal", lambda y: "analysis")
        assert lead_vocal.lead_vocal_analysis("v.wav", "cache") == ("cache/lead.wav", "analysis")


class TestSegmenterLeadPitch:
    def _run(self, tmp_path, monkeypatch, lead_result, **kwargs):
        model = tmp_path / "m.pt"
        save_model(model, SegNet())
        vocal = tmp_path / "v.wav"
        vocal.write_bytes(b"x")
        import modules.Segmentation.decode as dec
        import modules.Segmentation.features as feats
        monkeypatch.setattr(feats, "load_vocal", lambda p: np.zeros(16000, np.float32))
        monkeypatch.setattr(feats, "analyse_vocal", lambda y: _analysis(200))
        seen = {}

        def fake_decode(probs, onset, analysis, pitch_analysis=None, check_analysis=None, **kw):
            seen["pitch_analysis"] = pitch_analysis
            seen["check_analysis"] = check_analysis
            return _notes((0.0, 0.5))
        monkeypatch.setattr(dec, "decode_notes", fake_decode)
        monkeypatch.setattr(lead_vocal, "lead_vocal_analysis", lead_result)
        result = segmenter.segment_with_model([_seg("hello ", 0, 1)], str(vocal), str(model), "en",
                                              lead_vocal_pitch=True, cache_folder=str(tmp_path), **kwargs)
        return result, seen

    def test_reliable_lead_is_used(self, tmp_path, monkeypatch):
        lead = _analysis(200, midi=64)
        result, seen = self._run(tmp_path, monkeypatch, lambda p, c, **kw: ("lead.wav", lead))
        assert result.segments and seen["pitch_analysis"] is lead and seen["check_analysis"] is None
        assert result.pitch_audio_path == "lead.wav"  # later steps compare the notes with the lead stem

    def test_unreliable_lead_only_checks_the_pitches(self, tmp_path, monkeypatch):
        lead = _analysis(200, midi=64)
        lead.f0_conf[:150] = 0.1
        result, seen = self._run(tmp_path, monkeypatch, lambda p, c, **kw: ("lead.wav", lead))
        assert result.segments and seen["pitch_analysis"] is None and seen["check_analysis"] is lead
        assert result.pitch_audio_path == str(tmp_path / "v.wav")

    def test_separation_error_falls_back(self, tmp_path, monkeypatch):
        def boom(p, c, **kw):
            raise RuntimeError("no model")
        result, seen = self._run(tmp_path, monkeypatch, boom)
        assert result.segments and seen["pitch_analysis"] is None and seen["check_analysis"] is None
        assert result.pitch_audio_path == str(tmp_path / "v.wav")

    def test_too_little_gpu_memory_falls_back(self, tmp_path, monkeypatch, capsys):
        def no_memory(p, c, **kw):
            raise lead_vocal.NotEnoughGpuMemory("only 1.0 GB of GPU memory free, the separation needs about 2.5 GB")
        result, seen = self._run(tmp_path, monkeypatch, no_memory)
        assert result.segments and seen["pitch_analysis"] is None and seen["check_analysis"] is None
        assert "lead-vocal pitch skipped: only 1.0 GB" in capsys.readouterr().out

    def test_force_cpu_reaches_the_lead_separation(self, tmp_path, monkeypatch):
        calls = []

        def lead(p, c, **kw):
            calls.append(kw)
            return "lead.wav", _analysis(200, midi=64)
        self._run(tmp_path, monkeypatch, lead, force_cpu=True)
        assert calls == [{"force_cpu": True}]
