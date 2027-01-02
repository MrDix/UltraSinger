"""Tests for the ptAKF chart refit module."""

from __future__ import annotations

import random
import time

from modules.Midi.MidiSegment import MidiSegment
from modules.Refinement import ptakf_refit
from modules.Refinement.ptakf_refit import (
    _best_class,
    _continuation_word,
    _distribute_syllables,
    _fold,
    _hits_for_class,
    _plan_fill_segments,
    _segment_beat_tones,
    _segment_midi,
    _smooth_segments,
    refit_notes_ptakf,
)


# ---------------------------------------------------------------------------
# _fold / _hits_for_class / _best_class
# ---------------------------------------------------------------------------

class TestFold:
    def test_zero(self):
        assert _fold(0) == 0

    def test_within_half_octave(self):
        assert _fold(5) == 5
        assert _fold(-5) == -5

    def test_folds_above_six(self):
        assert _fold(7) == -5
        assert _fold(12) == 0
        assert _fold(17) == 5

    def test_folds_negative(self):
        assert _fold(-7) == 5
        assert _fold(-12) == 0


class TestHitsForClass:
    def test_exact_and_tolerance(self):
        # tones 10, 11, 12 vs class 10 with tol 1: 10 (0), 11 (1), 12 (2)
        assert _hits_for_class([10, 11, 12], 10, tol=1.0) == 2

    def test_octave_folding(self):
        # tone 22 = class 10 one octave up -> hits class 10
        assert _hits_for_class([22], 10, tol=1.0) == 1

    def test_unvoiced_never_hits(self):
        assert _hits_for_class([-1, -2], 0, tol=2.0) == 0


class TestBestClass:
    def test_majority_wins(self):
        cls, hits = _best_class([10, 10, 10, 3])
        assert cls in (9, 10, 11)  # class 10 or a +-1 neighbour ties at 3
        assert hits == 3

    def test_all_unvoiced(self):
        _, hits = _best_class([-1, -1])
        assert hits == 0


class TestSegmentMidi:
    def test_keeps_octave(self):
        # tones around 22 (D#3-ish region): median matching = 22 -> MIDI 58
        assert _segment_midi([22, 22, 23], 22 % 12) == 22 + 36

    def test_falls_back_to_all_voiced(self):
        # no tone matches class 0; falls back to median of voiced tones
        assert _segment_midi([5, 5, 5], 0) == 5 + 36

    def test_tones_in_two_octaves_keep_the_pitch_class(self):
        # the median of C3 and C4 lies on F#: the note is a C in the octave nearest that median
        assert _segment_midi([24, 24, 25, 25, 36, 36], 0) % 12 == 0
        assert _segment_midi([24, 36, 36], 0) == 36 + 36

    def test_halfway_between_two_octaves_the_lower_one(self):
        assert _segment_midi([24, 36], 0) == 24 + 36
        assert _segment_midi([36, 48], 0) == 36 + 36
        assert _segment_midi([26, 38], 2) == 26 + 36


# ---------------------------------------------------------------------------
# _segment_beat_tones (DP segmentation)
# ---------------------------------------------------------------------------

class TestSegmentBeatTones:
    def test_all_unvoiced_returns_empty(self):
        assert _segment_beat_tones([-1, -1, -2]) == []

    def test_single_stable_run(self):
        segments = _segment_beat_tones([10] * 6)
        assert segments == [(0, 6, 46)]

    def test_trims_leading_and_trailing_unvoiced(self):
        segments = _segment_beat_tones([-1, -1, 10, 10, 10, -1])
        assert segments == [(2, 3, 46)]

    def test_splits_at_pitch_change(self):
        segments = _segment_beat_tones([10] * 4 + [17] * 4)
        assert len(segments) == 2
        assert segments[0] == (0, 4, 46)
        assert segments[1] == (4, 4, 53)

    def test_unvoiced_gap_stays_uncharted(self):
        segments = _segment_beat_tones([10, 10, -1, -1, 10, 10])
        assert segments == [(0, 2, 46), (4, 2, 46)]

    def test_single_beat_blip_does_not_split(self):
        segments = _segment_beat_tones([10] * 5 + [17] + [10] * 5)
        assert len(segments) == 1
        assert segments[0][0] == 0
        assert segments[0][1] == 11

    def test_short_run_kept_as_single_note(self):
        segments = _segment_beat_tones([10])
        assert segments == [(0, 1, 46)]

    def test_same_result_as_the_former_cubic_dp(self):
        rng = random.Random(7)
        for _ in range(300):
            n = rng.randint(1, 60)
            tones = rng.choice([[10, 12, 17, 22], list(range(24)), [-1, -2, 5, 6, 7, 17]])
            beat_tones = [rng.choice(tones + [-1]) for _ in range(n)]
            assert _segment_beat_tones(beat_tones) == _former_segment_beat_tones(beat_tones), beat_tones

    def test_long_voiced_run_is_fast(self):
        # a minute of uncharted singing for the fill: about 1800 beats in one run
        rng = random.Random(3)
        beat_tones = [rng.choice([10, 12, 14, 15, 17]) for _ in range(1800)]
        started = time.perf_counter()
        segments = _segment_beat_tones(beat_tones)
        assert time.perf_counter() - started < 10.0
        assert sum(length for _, length, _ in segments) == 1800


def _former_segment_beat_tones(beat_tones: list[int]) -> list[tuple[int, int, int]]:
    """_segment_beat_tones as it was, with a DP cubic in the run length."""
    runs = []
    cur_start = None
    for i, bt in enumerate(beat_tones + [-1]):
        if bt >= 0 and cur_start is None:
            cur_start = i
        elif bt < 0 and cur_start is not None:
            runs.append((cur_start, i))
            cur_start = None
    if not runs:
        return []

    segments: list[tuple[int, int, int]] = []
    for run_start, run_end in runs:
        run = beat_tones[run_start:run_end]
        n = len(run)
        neg = float("-inf")
        dp = [neg] * (n + 1)
        back: list[int | None] = [None] * (n + 1)
        dp[0] = 0.0
        for i in range(1, n + 1):
            for j in range(i):
                if dp[j] == neg:
                    continue
                if i - j < ptakf_refit._MIN_SEG_BEATS and i != n:
                    continue
                _, best_h = _best_class(run[j:i])
                val = dp[j] + best_h - ptakf_refit._SPLIT_PENALTY
                if val > dp[i]:
                    dp[i] = val
                    back[i] = j
        cuts = []
        i = n
        while i > 0:
            j = back[i]
            cuts.append((j, i))
            i = j
        cuts.reverse()
        for j, i in cuts:
            seg = run[j:i]
            cls, _ = _best_class(seg)
            segments.append((run_start + j, i - j, _segment_midi(seg, cls)))
    return segments


# ---------------------------------------------------------------------------
# _smooth_segments
# ---------------------------------------------------------------------------

class TestSmoothSegments:
    def test_lossless_merge_of_short_segment(self):
        bts = [10] * 6
        segs = [(0, 2, 46), (2, 4, 46)]
        result = _smooth_segments(segs, bts, min_note_beats=3.0)
        assert result == [(0, 6, 46)]

    def test_lossy_merge_rejected(self):
        bts = [0, 0, 5, 5, 5]
        segs = [(0, 2, 36), (2, 3, 41)]
        result = _smooth_segments(segs, bts, min_note_beats=3.0)
        assert result == segs

    def test_no_merge_across_unvoiced_gap(self):
        bts = [10, 10, -1, -1, 10, 10]
        segs = [(0, 2, 46), (4, 2, 46)]
        result = _smooth_segments(segs, bts, min_note_beats=3.0)
        assert result == segs

    def test_disabled_when_min_zero(self):
        bts = [10] * 6
        segs = [(0, 2, 46), (2, 4, 46)]
        assert _smooth_segments(segs, bts, min_note_beats=0.0) == segs


# ---------------------------------------------------------------------------
# _plan_fill_segments
# ---------------------------------------------------------------------------

class TestPlanFillSegments:
    def test_fills_long_uncharted_run(self):
        grid = [-1] * 4 + [10] * 8 + [-1] * 4
        fills = _plan_fill_segments(grid, min_fill_beats=4, min_note_beats=0.0)
        assert fills == [(4, 8, 46)]

    def test_short_run_not_filled(self):
        grid = [-1] * 4 + [10] * 3 + [-1] * 4
        fills = _plan_fill_segments(grid, min_fill_beats=4, min_note_beats=0.0)
        assert fills == []

    def test_run_exactly_at_min_fill_beats_is_filled(self):
        grid = [-1] * 4 + [10] * 4 + [-1] * 4
        fills = _plan_fill_segments(grid, min_fill_beats=4, min_note_beats=0.0)
        assert fills == [(4, 4, 46)]

    def test_covered_beats_break_runs(self):
        # 8 voiced beats but the middle two are masked as covered (-3):
        # neither remaining half reaches min_fill_beats=4
        grid = [10] * 3 + [-3] * 2 + [10] * 3
        fills = _plan_fill_segments(grid, min_fill_beats=4, min_note_beats=0.0)
        assert fills == []

    def test_fill_run_splits_at_pitch_change(self):
        grid = [10] * 4 + [17] * 4
        fills = _plan_fill_segments(grid, min_fill_beats=4, min_note_beats=0.0)
        assert fills == [(0, 4, 46), (4, 4, 53)]


# ---------------------------------------------------------------------------
# _continuation_word
# ---------------------------------------------------------------------------

class TestContinuationWord:
    def test_trailing_space_style(self):
        assert _continuation_word("hello ") == "~ "

    def test_no_space_style(self):
        assert _continuation_word("hello") == "~"


# ---------------------------------------------------------------------------
# _distribute_syllables
# ---------------------------------------------------------------------------

class _FakeHyphenator:
    """Stand-in for hyphen.Hyphenator with a scripted syllables() result."""

    def __init__(self, result=None, raises=False):
        self._result = result
        self._raises = raises

    def syllables(self, word):  # noqa: ARG002 - signature parity with Hyphenator
        if self._raises:
            raise RuntimeError("boom")
        return self._result


class TestDistributeSyllables:
    def test_single_part_returns_word_unchanged(self):
        # n_parts <= 1 short-circuits before any hyphenator lookup.
        assert _distribute_syllables("hello ", 1, "en") == ["hello "]

    def test_no_language_skips_hyphenator_lookup(self, monkeypatch):
        calls = []
        monkeypatch.setattr(
            ptakf_refit, "_get_hyphenator",
            lambda language: calls.append(language) or None,
        )
        assert _distribute_syllables("hello ", 3, None) == ["hello ", "~ ", "~ "]
        assert calls == []

    def test_no_hyphenator_available_falls_back(self, monkeypatch):
        monkeypatch.setattr(ptakf_refit, "_get_hyphenator", lambda language: None)
        assert _distribute_syllables("hello", 2, "en") == ["hello", "~"]

    def test_single_syllable_falls_back(self, monkeypatch):
        # hyphen's own convention: a one-syllable word yields no split.
        monkeypatch.setattr(
            ptakf_refit, "_get_hyphenator",
            lambda language: _FakeHyphenator(["hi"]),
        )
        assert _distribute_syllables("hi ", 3, "en") == ["hi ", "~ ", "~ "]

    def test_hyphenator_error_falls_back(self, monkeypatch):
        monkeypatch.setattr(
            ptakf_refit, "_get_hyphenator",
            lambda language: _FakeHyphenator(raises=True),
        )
        assert _distribute_syllables("hello ", 2, "en") == ["hello ", "~ "]

    def test_syllable_count_matches_parts(self, monkeypatch):
        monkeypatch.setattr(
            ptakf_refit, "_get_hyphenator",
            lambda language: _FakeHyphenator(["al", "pha", "bet"]),
        )
        assert _distribute_syllables("alphabet ", 3, "en") == ["al", "pha", "bet "]

    def test_more_syllables_than_parts_concatenates_tail(self, monkeypatch):
        monkeypatch.setattr(
            ptakf_refit, "_get_hyphenator",
            lambda language: _FakeHyphenator(["al", "pha", "be", "tic"]),
        )
        assert _distribute_syllables("alphabetic ", 2, "en") == ["al", "phabetic "]

    def test_more_parts_than_syllables_pads_continuation(self, monkeypatch):
        monkeypatch.setattr(
            ptakf_refit, "_get_hyphenator",
            lambda language: _FakeHyphenator(["al", "pha"]),
        )
        assert _distribute_syllables("alpha ", 4, "en") == ["al", "pha", "~", "~ "]

    def test_no_trailing_space_when_word_has_none(self, monkeypatch):
        # Last word of a line has no trailing space; no part should gain one.
        monkeypatch.setattr(
            ptakf_refit, "_get_hyphenator",
            lambda language: _FakeHyphenator(["al", "pha"]),
        )
        assert _distribute_syllables("alpha", 2, "en") == ["al", "pha"]


# ---------------------------------------------------------------------------
# refit_notes_ptakf (fail-open behaviour)
# ---------------------------------------------------------------------------

class TestRefitNotesPtakf:
    def test_empty_segments_returned_unchanged(self):
        assert refit_notes_ptakf([], "does_not_exist.wav", 120.0) == []

    def test_fails_open_on_missing_audio(self):
        segments = [
            MidiSegment(note="C4", start=1.0, end=1.5, word="test "),
            MidiSegment(note="D4", start=1.5, end=2.0, word="case "),
        ]
        result = refit_notes_ptakf(segments, "does_not_exist.wav", 120.0)
        assert result is segments
        assert result[0].note == "C4"


# ---------------------------------------------------------------------------
# refit_notes_ptakf — pitch_frames reuse
# ---------------------------------------------------------------------------

class TestRefitNotesPtakfPitchFrames:
    """When pitch_frames is pre-computed, refit must reuse it instead of
    loading/analysing the vocal audio itself."""

    def test_pitch_frames_bypasses_audio_loading(self):
        """Passing pitch_frames lets refit succeed even though the audio
        path does not exist, proving load_audio/PitchDetector are skipped."""
        segments = [
            MidiSegment(note="C4", start=1.0, end=1.5, word="test "),
        ]
        # ptAKF tone 24 = MIDI 60 = C4 (see _PTAKF_TONE_OFFSET = 36).
        # Enough frames (hop ~= 1024/44100s) to cover well past the note end.
        frames = [{"tone": 24} for _ in range(200)]

        result = refit_notes_ptakf(
            segments, "does_not_exist.wav", 120.0, pitch_frames=frames,
        )

        # Fail-open would return the exact same list unchanged; a
        # successful refit returns a new list.
        assert result is not segments
        assert len(result) >= 1

    def test_freestyle_and_rap_notes_pass_through(self):
        """Notes charted without a sung pitch keep their type, pitch and word; the
        sung note between them is refitted onto the detected tone."""
        segments = [
            MidiSegment(note="A3", start=1.0, end=1.5, word="shout ", note_type="R"),
            MidiSegment(note="C4", start=1.5, end=2.0, word="sung ", note_type=":"),
            MidiSegment(note="A3", start=2.0, end=2.5, word="back ", note_type="F"),
            MidiSegment(note="A3", start=2.5, end=3.0, word="gold ", note_type="G"),
        ]
        frames = [{"tone": 26} for _ in range(400)]  # D4 everywhere
        result = refit_notes_ptakf(segments, "does_not_exist.wav", 120.0, pitch_frames=frames)
        assert result is not segments
        assert [(s.note_type, s.note, s.word) for s in result] == [
            ("R", "A3", "shout "), (":", "D4", "sung "), ("F", "A3", "back "), ("G", "A3", "gold ")]

    def test_load_audio_not_called_when_pitch_frames_given(self, monkeypatch):
        import ultrastar_score.audio as us_audio

        def _boom(*args, **kwargs):
            raise AssertionError("load_audio should not be called when pitch_frames is given")

        monkeypatch.setattr(us_audio, "load_audio", _boom)

        segments = [
            MidiSegment(note="C4", start=1.0, end=1.5, word="test "),
        ]
        frames = [{"tone": 24} for _ in range(200)]

        # Must not raise (would raise AssertionError -> caught as generic
        # Exception? No — AssertionError isn't in the fail-open except
        # list, so it would propagate and fail the test if load_audio
        # were called).
        refit_notes_ptakf(
            segments, "does_not_exist.wav", 120.0, pitch_frames=frames,
        )


# ---------------------------------------------------------------------------
# refit_notes_ptakf — octave of the note a piece was cut from, fill notes
# ---------------------------------------------------------------------------

class TestRefitOctaveAndFill:
    """The refit keeps the pitch class the game hears, in the octave of the note
    it was cut from; fill notes become freestyle lines of their own."""

    def test_piece_keeps_the_octave_of_its_note(self):
        segments = [MidiSegment(note="C4", start=1.0, end=1.5, word="test ")]
        frames = [{"tone": 12} for _ in range(200)]  # the detector hears C3: an octave low
        result = refit_notes_ptakf(segments, "does_not_exist.wav", 120.0, pitch_frames=frames)
        assert [s.note for s in result] == ["C4"]

    def test_pitch_class_comes_from_the_detector(self):
        segments = [MidiSegment(note="C4", start=1.0, end=1.5, word="test ")]
        frames = [{"tone": 2} for _ in range(200)]  # D2: the class D, nearest C4 is D4
        result = refit_notes_ptakf(segments, "does_not_exist.wav", 120.0, pitch_frames=frames)
        assert [s.note for s in result] == ["D4"]

    def test_fill_notes_are_freestyle_lines_of_their_own(self):
        segments = [MidiSegment(note="C4", start=1.0, end=1.5, word="one "),
                    MidiSegment(note="C4", start=3.0, end=3.5, word="two ")]
        frames = [{"tone": 24} for _ in range(int(3.6 / ptakf_refit._HOP_SEC))]
        result = refit_notes_ptakf(segments, "does_not_exist.wav", 120.0, fill=True, pitch_frames=frames)
        texted = [s for s in result if s.word.strip() != "~"]
        assert [s.word for s in texted] == ["one ", "two "]
        fills = [s for s in result if s.word.strip() == "~"]
        assert fills and all(s.note_type == "F" and s.word == "~ " and s.no_lyrics for s in fills)
        # marked, not given line breaks: the writer makes their lines
        assert not any(s.line_break_after for s in result)
        assert not any(s.no_lyrics for s in texted)

    def test_a_note_without_lyrics_stays_marked(self):
        segments = [MidiSegment(note="C4", start=1.0, end=1.5, word="~ ", note_type="F", no_lyrics=True),
                    MidiSegment(note="C4", start=1.5, end=2.0, word="sung ")]
        frames = [{"tone": 24} for _ in range(400)]
        result = refit_notes_ptakf(segments, "does_not_exist.wav", 120.0, pitch_frames=frames)
        assert result[0].no_lyrics and not result[-1].no_lyrics

    def test_no_fill_inside_a_word(self):
        segments = [MidiSegment(note="C4", start=1.0, end=1.5, word="hel"),
                    MidiSegment(note="C4", start=3.0, end=3.5, word="lo ")]
        frames = [{"tone": 24} for _ in range(int(3.6 / ptakf_refit._HOP_SEC))]
        result = refit_notes_ptakf(segments, "does_not_exist.wav", 120.0, fill=True, pitch_frames=frames)
        between = [s for s in result if 1.5 < s.start < 3.0]
        assert between == []


class TestDropShortPieces:
    def test_short_pieces_after_the_first_are_left_out(self):
        from modules.Refinement.ptakf_refit import _drop_short_pieces
        segs = [(0, 4, 46), (4, 2, 41), (6, 4, 48), (10, 2, 50)]
        assert _drop_short_pieces(segs, 3.0) == [(0, 4, 46), (6, 4, 48)]

    def test_the_first_piece_and_long_pieces_stay(self):
        from modules.Refinement.ptakf_refit import _drop_short_pieces
        segs = [(0, 2, 41), (2, 4, 46)]
        assert _drop_short_pieces(segs, 3.0) == segs
        assert _drop_short_pieces(segs, 0.0) == segs

    def test_not_the_first_piece_of_a_fill(self):
        from modules.Refinement.ptakf_refit import _drop_short_pieces
        assert _drop_short_pieces([(0, 2, 41), (2, 4, 46)], 3.0, keep_first=False) == [(2, 4, 46)]


class TestJoinShortPieces:
    """Short pieces join a piece next to them when no beat is lost on Medium (a semitone beside the
    note counts there)."""

    def test_a_tone_that_flutters_between_two_semitones_is_one_note(self):
        from modules.Refinement.ptakf_refit import _join_short_pieces
        tones = [10, 10, 11, 11, 10, 10, 11, 11, 10, 10, 10]
        segs = [(0, 2, 46), (2, 2, 47), (4, 2, 46), (6, 2, 47), (8, 3, 46)]
        assert _join_short_pieces(segs, tones, 3.0) == [(0, 11, 46)]

    def test_the_semitone_sung_on_most_beats_wins(self):
        from modules.Refinement.ptakf_refit import _join_short_pieces
        tones = [10, 10, 11, 11, 11, 11, 11]
        assert _join_short_pieces([(0, 2, 46), (2, 5, 47)], tones, 3.0) == [(0, 7, 47)]

    def test_a_semitone_step_that_lasts_stays(self):
        from modules.Refinement.ptakf_refit import _join_short_pieces
        tones = [10, 10, 10, 11, 11, 11, 12, 12, 12]
        segs = [(0, 3, 46), (3, 3, 47), (6, 3, 48)]
        assert _join_short_pieces(segs, tones, 3.0) == segs

    def test_a_short_piece_further_off_stays_its_own(self):
        from modules.Refinement.ptakf_refit import _join_short_pieces
        tones = [10, 10, 10, 10, 13, 13, 10, 10, 10, 10]
        segs = [(0, 4, 46), (4, 2, 49), (6, 4, 46)]
        assert _join_short_pieces(segs, tones, 3.0) == segs

    def test_no_join_across_an_unvoiced_gap(self):
        from modules.Refinement.ptakf_refit import _join_short_pieces
        tones = [10, 10, 10, 10, -1, 11, 11]
        segs = [(0, 4, 46), (5, 2, 47)]
        assert _join_short_pieces(segs, tones, 3.0) == segs

    def test_no_pitch_between_two_tones_that_are_sung(self):
        # a note on the semitone between them would hit both on Medium, and is sung on no beat
        from modules.Refinement.ptakf_refit import _join_short_pieces
        tones = [10, 10, 12, 12]
        segs = [(0, 2, 46), (2, 2, 48)]
        assert _join_short_pieces(segs, tones, 3.0) == segs

    def test_the_longer_neighbour_takes_the_piece(self):
        from modules.Refinement.ptakf_refit import _join_short_pieces
        tones = [9, 9, 9, 10, 10, 11, 11, 11, 11, 11]
        segs = [(0, 3, 45), (3, 2, 46), (5, 5, 47)]
        assert _join_short_pieces(segs, tones, 3.0) == [(0, 3, 45), (3, 7, 47)]

    def test_disabled_when_min_zero(self):
        from modules.Refinement.ptakf_refit import _join_short_pieces
        segs = [(0, 2, 46), (2, 2, 47)]
        assert _join_short_pieces(segs, [10, 10, 11, 11], 0.0) == segs


class TestSourcePitchClass:
    """Where the note is sure of its pitch, or above the detector's range, a tone the detector hears
    a fourth or more from its pitch class counts as heard on it."""

    def test_tones_far_from_the_note_are_put_on_it(self):
        from modules.Refinement.ptakf_refit import _tones_near_source
        # C4 = tone 24: a fourth up, a fifth up (folded: a fourth down) and a tritone go to it
        assert _tones_near_source([24, 29, 31, 30, 17, -1], 60) == [24, 24, 24, 24, 24, -1]

    def test_steps_of_the_melody_stay(self):
        from modules.Refinement.ptakf_refit import _tones_near_source
        tones = [24, 25, 26, 27, 28, 20, 21, 22, 23, 12, 36]
        assert _tones_near_source(tones, 60) == tones

    def test_a_note_below_the_detector_goes_to_its_lowest_octave(self):
        from modules.Refinement.ptakf_refit import _tones_near_source
        # F#1 (MIDI 30) lies below tone 0: the tones far from it go to F# of the lowest octave, never below 0
        assert _tones_near_source([0, 11, 7, -1], 30) == [6, 6, 7, -1]

    def test_sure_notes(self):
        from modules.Refinement.ptakf_refit import _sure_source
        sure = MidiSegment(note="C4", start=0, end=1, word="la", pitch_locked=True, check_midi=61)
        assert _sure_source(sure, 60)
        assert not _sure_source(MidiSegment(note="C4", start=0, end=1, word="la", pitch_locked=True), 60)
        assert not _sure_source(MidiSegment(note="C4", start=0, end=1, word="la", check_midi=60), 60)
        assert not _sure_source(MidiSegment(note="C4", start=0, end=1, word="la", pitch_locked=True, check_midi=62), 60)
        # the octave passes may have moved the note by octaves since: the pitch class counts
        assert _sure_source(MidiSegment(note="C5", start=0, end=1, word="la", pitch_locked=True, check_midi=84), 72)
        # from C6 on, above the detector's range
        assert _sure_source(MidiSegment(note="C6", start=0, end=1, word="la"), 84)
        assert not _sure_source(MidiSegment(note="B5", start=0, end=1, word="la"), 83)

    @staticmethod
    def _refit(segment):
        # the detector hears an F (tone 29) throughout
        frames = [{"tone": 29} for _ in range(200)]
        return refit_notes_ptakf([segment], "does_not_exist.wav", 120.0, pitch_frames=frames)

    def test_a_sure_note_keeps_its_pitch_class(self):
        result = self._refit(MidiSegment(note="C4", start=1.0, end=1.5, word="la ", pitch_locked=True, check_midi=60))
        assert [s.note for s in result] == ["C4"]

    def test_a_note_above_the_range_of_the_detector_keeps_its_pitch_class(self):
        result = self._refit(MidiSegment(note="C6", start=1.0, end=1.5, word="la "))
        assert [s.note for s in result] == ["C6"]

    def test_another_note_gets_the_pitch_class_the_detector_hears(self):
        result = self._refit(MidiSegment(note="C4", start=1.0, end=1.5, word="la "))
        assert [s.note for s in result] == ["F4"]


class TestFillOctaveAfterNotesWithoutLyrics:
    def test_a_note_without_lyrics_sets_the_octave_of_the_fill_after_it(self):
        segments = [MidiSegment(note="C4", start=1.0, end=1.5, word="one "),
                    MidiSegment(note="C5", start=1.6, end=2.0, word="~ ", note_type="F", no_lyrics=True)]
        frames = [{"tone": 12} for _ in range(int(3.6 / ptakf_refit._HOP_SEC))]  # class C everywhere
        result = refit_notes_ptakf(segments, "does_not_exist.wav", 120.0, fill=True, pitch_frames=frames)
        fills_after = [s for s in result if s.start > 2.0 and s.no_lyrics]
        assert fills_after and all(s.note == "C5" for s in fills_after)


class TestNoFillInsideAWord:
    """A fill run never stands where it would cut a word: also not before a "~" that holds the
    word before it on, when that word's last note already ends with a space."""

    @staticmethod
    def _refit(second_word):
        segments = [MidiSegment(note="C4", start=1.0, end=1.5, word="one "),
                    MidiSegment(note="C4", start=3.0, end=3.5, word=second_word)]
        frames = [{"tone": 24} for _ in range(int(3.6 / ptakf_refit._HOP_SEC))]  # voiced everywhere
        return refit_notes_ptakf(segments, "does_not_exist.wav", 120.0, fill=True, pitch_frames=frames)

    def test_no_fill_before_a_continuation_of_the_word(self):
        result = self._refit("~ ")
        assert [s for s in result if 1.5 < s.start < 3.0] == []

    def test_the_fill_stays_before_a_new_word(self):
        result = self._refit("two ")
        between = [s for s in result if 1.5 < s.start < 3.0]
        assert between and all(s.no_lyrics and s.note_type == "F" for s in between)

    def test_the_predicate(self):
        from modules.Refinement.ptakf_refit import _fill_cuts_a_word
        word_end = [0, 4, "C4", "one ", ":", False, False, False]
        mid_word = [0, 4, "C4", "hel", ":", False, False, False]
        hold = [8, 4, "C4", "~ ", ":", False, False, False]
        no_lyrics = [8, 4, "C4", "~ ", "F", False, False, True]
        new_word = [8, 4, "C4", "two ", ":", False, False, False]
        assert _fill_cuts_a_word(mid_word, new_word)
        assert _fill_cuts_a_word(word_end, hold)
        assert not _fill_cuts_a_word(word_end, no_lyrics)
        assert not _fill_cuts_a_word(word_end, new_word)
        assert not _fill_cuts_a_word(None, new_word) and not _fill_cuts_a_word(word_end, None)
