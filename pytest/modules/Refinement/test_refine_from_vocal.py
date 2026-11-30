"""Tests for the reverse-scoring refinement module."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from unittest.mock import patch, MagicMock

import numpy as np
import pytest

from modules.Midi.MidiSegment import MidiSegment
from modules.Pitcher.pitched_data import PitchedData
from modules.Refinement.refine_from_vocal import (
    _ptakf_tone_to_midi,
    refine_gap_with_uscore,
    refine_notes,
    refine_pitch_with_uscore,
    refine_timing,
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _pitched_data(
    note: str = "C4",
    duration: float = 1.0,
    n_frames: int = 20,
    confidence: float = 0.9,
) -> PitchedData:
    """Create synthetic PitchedData for a single sustained note."""
    import librosa
    freq = float(librosa.note_to_hz(note))
    times = np.linspace(0.0, duration, n_frames).tolist()
    frequencies = [freq] * n_frames
    confidences = [confidence] * n_frames
    return PitchedData(times=times, frequencies=frequencies, confidence=confidences)


# Minimal stand-ins for ultrastar-score types used in mocking

@dataclass
class FakeNoteScore:
    beats_hit: int = 0
    beats_total: int = 10
    detected_tones: list[int] = field(default_factory=list)

    @property
    def hit_ratio(self) -> float:
        return self.beats_hit / self.beats_total if self.beats_total else 0.0


@dataclass
class FakeLineScore:
    note_scores: list[FakeNoteScore] = field(default_factory=list)


@dataclass
class FakeSongScore:
    line_scores: list[FakeLineScore] = field(default_factory=list)


def _mock_score_song(note_scores: list[FakeNoteScore]):
    """Return a mock score_song that returns the given note scores."""
    result = FakeSongScore(line_scores=[FakeLineScore(note_scores=note_scores)])

    def _score_song(song, audio_path, difficulty=None):
        return result

    return _score_song


# ---------------------------------------------------------------------------
# _ptakf_tone_to_midi
# ---------------------------------------------------------------------------

class TestPtakfToneToMidi:
    def test_c2_is_midi_36(self):
        assert _ptakf_tone_to_midi(0) == 36

    def test_a4_is_midi_69(self):
        # A4 = MIDI 69, ptAKF tone = 69 - 36 = 33
        assert _ptakf_tone_to_midi(33) == 69

    def test_round_trip(self):
        for midi in range(36, 93):  # C2 to G#6
            tone = midi - 36
            assert _ptakf_tone_to_midi(tone) == midi


# ---------------------------------------------------------------------------
# refine_pitch_with_uscore (mocked ultrastar-score)
# ---------------------------------------------------------------------------

class TestRefinePitchWithUscore:
    """Test pitch refinement logic by mocking ultrastar-score internals."""

    def _run_refinement(self, segments, note_scores, **kwargs):
        """Helper: run refine_pitch_with_uscore with mocked scoring.

        ``note_scores`` is a list, or a dict of lists keyed by audio path.
        """
        if isinstance(note_scores, dict):
            results = {path: FakeSongScore(line_scores=[FakeLineScore(note_scores=ns)])
                       for path, ns in note_scores.items()}

            def mock_score_fn(song, audio_path, difficulty=None):
                return results[audio_path]
        else:
            mock_score_fn = _mock_score_song(note_scores)

        # Mock the ultrastar_score module that gets imported inside the function
        mock_uscore = MagicMock()
        mock_uscore.score_song = mock_score_fn
        mock_uscore.Difficulty.EASY = "easy"
        mock_uscore.Difficulty.MEDIUM = "medium"
        mock_uscore.Difficulty.HARD = "hard"

        mock_parser = MagicMock()
        mock_parser.parse_ultrastar = MagicMock(return_value=MagicMock())

        import sys
        with patch.dict(sys.modules, {
            "ultrastar_score": mock_uscore,
            "ultrastar_score.parser": mock_parser,
        }), \
             patch("modules.Refinement.refine_from_vocal._write_temp_ultrastar_txt", return_value="fake.txt"), \
             patch("os.unlink"):
            return refine_pitch_with_uscore(
                segments,
                vocal_audio_path="fake_vocal.wav",
                bpm=120.0,
                **kwargs,
            )

    def test_corrects_low_hit_ratio_note(self):
        """A note with low hit ratio should be corrected to the detected pitch."""
        # C4 = MIDI 60, ptAKF tone = 60 - 36 = 24
        # Detected: D4 = MIDI 62, ptAKF tone = 26
        segments = [MidiSegment(note="C4", start=0.0, end=1.0, word="test")]
        note_scores = [
            FakeNoteScore(beats_hit=2, beats_total=10, detected_tones=[26] * 8 + [-1, -1]),
        ]

        result, corrections = self._run_refinement(segments, note_scores, hit_ratio_threshold=0.5)
        assert corrections == 1
        assert result[0].note == "D4"

    def test_correction_keeps_the_octave_of_the_note(self):
        """Only the pitch class is taken from the detector, never its octave."""
        segments = [MidiSegment(note="C4", start=0.0, end=1.0, word="a "),
                    MidiSegment(note="C4", start=1.0, end=2.0, word="b ")]
        note_scores = [
            FakeNoteScore(beats_hit=1, beats_total=10, detected_tones=[14] * 10),  # D3
            FakeNoteScore(beats_hit=1, beats_total=10, detected_tones=[34] * 10),  # A#4
        ]
        result, corrections = self._run_refinement(segments, note_scores, hit_ratio_threshold=0.5)
        assert corrections == 2
        assert [s.note for s in result] == ["D4", "A♯3"]  # nearest note of the class: up 2, down 2

    def test_note_without_tones_is_checked_against_fallback_audio(self):
        """A note in which the lead stem has no detected tone is judged on the full vocal stem."""
        segments = [MidiSegment(note="C4", start=0.0, end=1.0, word="a "),
                    MidiSegment(note="C4", start=1.0, end=2.0, word="b ")]
        scores = {
            "fake_vocal.wav": [FakeNoteScore(beats_hit=9, beats_total=10, detected_tones=[24] * 10),
                               FakeNoteScore(beats_hit=0, beats_total=10, detected_tones=[-1] * 10)],
            "full.wav": [FakeNoteScore(beats_hit=0, beats_total=10, detected_tones=[28] * 10),
                         FakeNoteScore(beats_hit=1, beats_total=10, detected_tones=[26] * 10)],
        }
        result, corrections = self._run_refinement(segments, scores, hit_ratio_threshold=0.5,
                                                   fallback_audio_path="full.wav")
        assert corrections == 1
        assert [s.note for s in result] == ["C4", "D4"]  # the first note was judged on the lead stem

    def test_freestyle_notes_are_neither_corrected_nor_checked_against_the_fallback_audio(self):
        """A freestyle note has no pitch: the scorer has no tone for it in either audio."""
        segments = [MidiSegment(note="C4", start=0.0, end=1.0, word="a "),
                    MidiSegment(note="C4", start=1.0, end=2.0, word="shout ", note_type="F")]
        # no scores of the fallback audio: scoring it would fail the test
        scores = {
            "fake_vocal.wav": [FakeNoteScore(beats_hit=9, beats_total=10, detected_tones=[24] * 10),
                               FakeNoteScore(beats_hit=0, beats_total=10, detected_tones=[])],
        }
        result, corrections = self._run_refinement(segments, scores, hit_ratio_threshold=0.5,
                                                   fallback_audio_path="full.wav")
        assert corrections == 0
        assert [(s.note, s.note_type) for s in result] == [("C4", ":"), ("C4", "F")]

    def test_rap_notes_are_neither_corrected_nor_checked_against_the_fallback_audio(self):
        """A rap note is charted without a sung pitch: its pitch is never corrected."""
        segments = [MidiSegment(note="C4", start=0.0, end=1.0, word="a ", note_type="R"),
                    MidiSegment(note="C4", start=1.0, end=2.0, word="b ", note_type="G"),
                    MidiSegment(note="C4", start=2.0, end=3.0, word="c ", note_type="R")]
        # tones far from the note in both (a correction would be made), none in the third
        scores = {
            "fake_vocal.wav": [FakeNoteScore(beats_hit=0, beats_total=10, detected_tones=[28] * 10),
                               FakeNoteScore(beats_hit=0, beats_total=10, detected_tones=[28] * 10),
                               FakeNoteScore(beats_hit=0, beats_total=10, detected_tones=[-1] * 10)],
        }
        result, corrections = self._run_refinement(segments, scores, hit_ratio_threshold=0.5,
                                                   fallback_audio_path="full.wav")
        assert corrections == 0
        assert [(s.note, s.note_type) for s in result] == [("C4", "R"), ("C4", "G"), ("C4", "R")]
        assert not any(s.pitch_refined for s in result)

    def test_note_with_tones_ignores_fallback_audio(self):
        segments = [MidiSegment(note="C4", start=0.0, end=1.0, word="a ")]
        scores = {
            "fake_vocal.wav": [FakeNoteScore(beats_hit=1, beats_total=10, detected_tones=[28] * 10)],
            "full.wav": [FakeNoteScore(beats_hit=1, beats_total=10, detected_tones=[26] * 10)],
        }
        result, _ = self._run_refinement(segments, scores, hit_ratio_threshold=0.5, fallback_audio_path="full.wav")
        assert result[0].note == "E4"

    def test_a_corrected_note_is_marked(self):
        """Its pitch is the one the games' detection hears now, not the sung one: the
        pitch context step leaves such a note alone, also one semitone from the singing."""
        segments = [MidiSegment(note="C4", start=0.0, end=1.0, word="a "),
                    MidiSegment(note="C4", start=1.0, end=2.0, word="b "),
                    MidiSegment(note="C4", start=2.0, end=3.0, word="c "),
                    MidiSegment(note="C4", start=3.0, end=4.0, word="d ", pitch_locked=True)]
        note_scores = [
            FakeNoteScore(beats_hit=1, beats_total=10, detected_tones=[25] * 10),  # heard a semitone up
            FakeNoteScore(beats_hit=9, beats_total=10, detected_tones=[24] * 10),  # scores well: stays
            FakeNoteScore(beats_hit=1, beats_total=10, detected_tones=[31] * 10),  # heard a fifth up
            FakeNoteScore(beats_hit=1, beats_total=10, detected_tones=[26] * 10),  # locked: stays
        ]
        assert not any(s.pitch_refined for s in segments)
        result, corrections = self._run_refinement(segments, note_scores, hit_ratio_threshold=0.5)
        assert corrections == 2
        assert [s.note for s in result] == ["C♯4", "C4", "G3", "C4"]
        assert [s.pitch_refined for s in result] == [True, False, True, False]

    def test_locked_pitch_is_kept(self):
        segments = [MidiSegment(note="C4", start=0.0, end=1.0, word="a ", pitch_locked=True)]
        note_scores = [FakeNoteScore(beats_hit=1, beats_total=10, detected_tones=[26] * 10)]
        result, corrections = self._run_refinement(segments, note_scores, hit_ratio_threshold=0.5)
        assert corrections == 0 and result[0].note == "C4"

    def test_locked_pitch_takes_a_confirmed_correction(self):
        # the second pitch track measured a D (octave does not matter)
        segments = [MidiSegment(note="C4", start=0.0, end=1.0, word="a ", pitch_locked=True, check_midi=74)]
        note_scores = [FakeNoteScore(beats_hit=1, beats_total=10, detected_tones=[26] * 10)]
        result, corrections = self._run_refinement(segments, note_scores, hit_ratio_threshold=0.5)
        assert corrections == 1 and result[0].note == "D4"

    def test_locked_pitch_refuses_an_unconfirmed_correction(self):
        segments = [MidiSegment(note="C4", start=0.0, end=1.0, word="a ", pitch_locked=True, check_midi=64)]
        note_scores = [FakeNoteScore(beats_hit=1, beats_total=10, detected_tones=[26] * 10)]
        result, corrections = self._run_refinement(segments, note_scores, hit_ratio_threshold=0.5)
        assert corrections == 0 and result[0].note == "C4"

    def test_unlocked_notes_next_to_locked_ones_are_corrected(self):
        segments = [MidiSegment(note="C4", start=0.0, end=1.0, word="a ", pitch_locked=True),
                    MidiSegment(note="C4", start=1.0, end=2.0, word="b ")]
        note_scores = [FakeNoteScore(beats_hit=1, beats_total=10, detected_tones=[26] * 10),
                       FakeNoteScore(beats_hit=1, beats_total=10, detected_tones=[26] * 10)]
        result, corrections = self._run_refinement(segments, note_scores, hit_ratio_threshold=0.5)
        assert corrections == 1 and [s.note for s in result] == ["C4", "D4"]

    def test_lock_holds_for_notes_judged_on_the_fallback_audio(self):
        segments = [MidiSegment(note="C4", start=0.0, end=1.0, word="a ", pitch_locked=True)]
        scores = {
            "fake_vocal.wav": [FakeNoteScore(beats_hit=0, beats_total=10, detected_tones=[-1] * 10)],
            "full.wav": [FakeNoteScore(beats_hit=1, beats_total=10, detected_tones=[26] * 10)],
        }
        result, corrections = self._run_refinement(segments, scores, hit_ratio_threshold=0.5,
                                                   fallback_audio_path="full.wav")
        assert corrections == 0 and result[0].note == "C4"

    def test_high_hit_ratio_no_change(self):
        """A note scoring well should not be corrected."""
        segments = [MidiSegment(note="C4", start=0.0, end=1.0, word="test")]
        note_scores = [
            FakeNoteScore(beats_hit=8, beats_total=10, detected_tones=[24] * 10),
        ]

        result, corrections = self._run_refinement(segments, note_scores, hit_ratio_threshold=0.5)
        assert corrections == 0
        assert result[0].note == "C4"

    def test_preserves_lyrics(self):
        """Refinement should not alter the word/lyric of a segment."""
        segments = [MidiSegment(note="C4", start=0.0, end=1.0, word="hello")]
        note_scores = [
            FakeNoteScore(beats_hit=1, beats_total=10, detected_tones=[28] * 10),
        ]

        result, _ = self._run_refinement(segments, note_scores, hit_ratio_threshold=0.5)
        assert result[0].word == "hello"

    def test_all_unvoiced_no_correction(self):
        """If all detected tones are unvoiced (-1), skip correction."""
        segments = [MidiSegment(note="C4", start=0.0, end=1.0, word="test")]
        note_scores = [
            FakeNoteScore(beats_hit=0, beats_total=10, detected_tones=[-1] * 10),
        ]

        result, corrections = self._run_refinement(segments, note_scores, hit_ratio_threshold=0.5)
        assert corrections == 0
        assert result[0].note == "C4"

    def test_zero_beats_total_skipped(self):
        """Notes with zero total beats should be skipped."""
        segments = [MidiSegment(note="C4", start=0.0, end=1.0, word="test")]
        note_scores = [
            FakeNoteScore(beats_hit=0, beats_total=0, detected_tones=[]),
        ]

        _result, corrections = self._run_refinement(segments, note_scores, hit_ratio_threshold=0.5)
        assert corrections == 0

    def test_multiple_segments(self):
        """Multiple segments are refined independently."""
        segments = [
            MidiSegment(note="C4", start=0.0, end=0.5, word="one"),
            MidiSegment(note="C4", start=0.5, end=1.0, word="two"),
        ]
        # First note: low hit ratio, detected D4 (tone 26)
        # Second note: high hit ratio, stays C4
        note_scores = [
            FakeNoteScore(beats_hit=1, beats_total=10, detected_tones=[26] * 10),
            FakeNoteScore(beats_hit=9, beats_total=10, detected_tones=[24] * 10),
        ]

        result, corrections = self._run_refinement(segments, note_scores, hit_ratio_threshold=0.5)
        assert corrections == 1
        assert result[0].note == "D4"
        assert result[1].note == "C4"

    def test_note_count_mismatch_skips(self):
        """If score returns different note count, skip refinement gracefully."""
        segments = [
            MidiSegment(note="C4", start=0.0, end=0.5, word="one"),
            MidiSegment(note="C4", start=0.5, end=1.0, word="two"),
        ]
        # Only one NoteScore for two segments
        note_scores = [
            FakeNoteScore(beats_hit=1, beats_total=10, detected_tones=[26] * 10),
        ]

        result, corrections = self._run_refinement(segments, note_scores, hit_ratio_threshold=0.5)
        assert corrections == 0
        assert result[0].note == "C4"
        assert result[1].note == "C4"

    def test_threshold_boundary(self):
        """Note exactly at the threshold should NOT be corrected (>= means good)."""
        segments = [MidiSegment(note="C4", start=0.0, end=1.0, word="test")]
        # hit_ratio = 5/10 = 0.5, threshold = 0.5 => >= => no correction
        note_scores = [
            FakeNoteScore(beats_hit=5, beats_total=10, detected_tones=[26] * 10),
        ]

        _result, corrections = self._run_refinement(segments, note_scores, hit_ratio_threshold=0.5)
        assert corrections == 0

    def test_median_of_mixed_tones(self):
        """Median should be taken from voiced tones, ignoring unvoiced (-1)."""
        segments = [MidiSegment(note="C4", start=0.0, end=1.0, word="test")]
        # Detected tones: mix of 26 (D4) and 28 (E4), plus some unvoiced
        # Median of [26, 26, 26, 28, 28] = 26
        note_scores = [
            FakeNoteScore(
                beats_hit=2, beats_total=10,
                detected_tones=[-1, -1, 26, 26, 26, 28, 28, -1, -1, -1],
            ),
        ]

        result, corrections = self._run_refinement(segments, note_scores, hit_ratio_threshold=0.5)
        assert corrections == 1
        assert result[0].note == "D4"

    def test_same_pitch_detected_no_correction(self):
        """If detected pitch equals current pitch, no correction counted."""
        # C4 = MIDI 60, ptAKF tone 24
        segments = [MidiSegment(note="C4", start=0.0, end=1.0, word="test")]
        note_scores = [
            FakeNoteScore(beats_hit=2, beats_total=10, detected_tones=[24] * 10),
        ]

        result, corrections = self._run_refinement(segments, note_scores, hit_ratio_threshold=0.5)
        assert corrections == 0
        assert result[0].note == "C4"


# ---------------------------------------------------------------------------
# refine_pitch_with_uscore — pitch_frames reuse
# ---------------------------------------------------------------------------

class TestRefinePitchWithUscorePitchFrames:
    """Verify pre-computed pitch_frames are threaded into score_song."""

    def _run(self, score_song_fn, pitch_frames=None):
        segments = [MidiSegment(note="C4", start=0.0, end=1.0, word="test")]

        mock_uscore = MagicMock()
        mock_uscore.score_song = score_song_fn
        mock_uscore.Difficulty.HARD = "hard"

        mock_parser = MagicMock()
        mock_parser.parse_ultrastar = MagicMock(return_value=MagicMock())

        import sys
        with patch.dict(sys.modules, {
            "ultrastar_score": mock_uscore,
            "ultrastar_score.parser": mock_parser,
        }), \
             patch("modules.Refinement.refine_from_vocal._write_temp_ultrastar_txt", return_value="fake.txt"), \
             patch("os.unlink"):
            return refine_pitch_with_uscore(
                segments,
                vocal_audio_path="fake_vocal.wav",
                bpm=120.0,
                pitch_frames=pitch_frames,
            )

    def test_pitch_frames_forwarded(self):
        received = []
        note_scores = [FakeNoteScore(beats_hit=8, beats_total=10, detected_tones=[24] * 10)]

        def _score_song(song, audio_path, difficulty=None, pitch_frames=None):
            received.append(pitch_frames)
            return FakeSongScore(line_scores=[FakeLineScore(note_scores=note_scores)])

        frames = [{"tone": 24, "time": 0.0}]
        self._run(_score_song, pitch_frames=frames)
        assert received == [frames]

    def test_no_pitch_frames_calls_without_kwarg(self):
        received = []
        note_scores = [FakeNoteScore(beats_hit=8, beats_total=10, detected_tones=[24] * 10)]

        def _score_song(song, audio_path, difficulty=None, pitch_frames=None):
            received.append(pitch_frames)
            return FakeSongScore(line_scores=[FakeLineScore(note_scores=note_scores)])

        self._run(_score_song, pitch_frames=None)
        assert received == [None]

    def test_falls_back_when_score_song_rejects_pitch_frames(self):
        """Fail-open: an older score_song without the kwarg should be
        retried without pitch_frames rather than raising."""
        calls = []
        note_scores = [FakeNoteScore(beats_hit=8, beats_total=10, detected_tones=[24] * 10)]

        def _score_song(song, audio_path, difficulty=None, **kwargs):
            calls.append(kwargs)
            if "pitch_frames" in kwargs:
                raise TypeError("unexpected keyword argument 'pitch_frames'")
            return FakeSongScore(line_scores=[FakeLineScore(note_scores=note_scores)])

        frames = [{"tone": 24, "time": 0.0}]
        result, corrections = self._run(_score_song, pitch_frames=frames)
        assert len(calls) == 2
        assert corrections == 0
        assert result[0].note == "C4"


# ---------------------------------------------------------------------------
# refine_timing
# ---------------------------------------------------------------------------

class TestRefineTiming:
    def test_snaps_to_onset(self):
        """Note start should snap to nearby onset."""
        pitched = _pitched_data("C4", duration=2.0, n_frames=40)
        onsets = np.array([0.98, 1.50])
        segments = [MidiSegment(note="C4", start=1.0, end=1.5, word="test")]

        result, corrections = refine_timing(
            segments, onsets, pitched,
            timing_threshold_ms=30.0,
        )
        assert corrections >= 1
        assert result[0].start == pytest.approx(0.98, abs=0.001)

    def test_no_snap_beyond_threshold(self):
        """Onset too far away should not trigger snap."""
        pitched = _pitched_data("C4", duration=2.0, n_frames=40)
        onsets = np.array([0.5])  # 500ms away
        segments = [MidiSegment(note="C4", start=1.0, end=1.5, word="test")]

        result, _corrections = refine_timing(
            segments, onsets, pitched,
            timing_threshold_ms=30.0,
        )
        assert result[0].start == 1.0

    def test_no_overlap_with_previous(self):
        """Snapped start should not overlap with previous note's end."""
        pitched = _pitched_data("C4", duration=2.0, n_frames=40)
        onsets = np.array([0.48, 0.98])
        segments = [
            MidiSegment(note="C4", start=0.5, end=1.0, word="one"),
            MidiSegment(note="D4", start=1.02, end=1.5, word="two"),
        ]

        result, corrections = refine_timing(
            segments, onsets, pitched,
            timing_threshold_ms=50.0,
        )
        assert corrections >= 1
        assert result[1].start >= result[0].end

    def test_empty_onsets(self):
        """No onsets available should return unchanged."""
        pitched = _pitched_data("C4")
        segments = [MidiSegment(note="C4", start=0.0, end=1.0, word="test")]

        result, corrections = refine_timing(
            segments, np.array([]), pitched,
            timing_threshold_ms=30.0,
        )
        assert corrections == 0
        assert result[0].start == 0.0

    def test_empty_segments(self):
        """Empty segment list should return empty."""
        pitched = _pitched_data("C4")
        result, corrections = refine_timing(
            [], np.array([1.0]), pitched,
        )
        assert result == []
        assert corrections == 0

    def test_no_zero_duration(self):
        """Timing snap should not create zero-duration notes."""
        pitched = _pitched_data("C4", duration=2.0, n_frames=40)
        onsets = np.array([1.495])
        segments = [MidiSegment(note="C4", start=1.48, end=1.5, word="test")]

        result, corrections = refine_timing(
            segments, onsets, pitched,
            timing_threshold_ms=30.0,
        )
        assert result[0].start == 1.48
        assert corrections == 0

    def test_end_refinement_on_confidence_drop(self):
        """Note end should snap to confidence drop-off."""
        # 100 frames over 2s → 20ms per frame, drop at frame 50 = 1.0s
        n = 100
        times = np.linspace(0.0, 2.0, n).tolist()
        confidences = [0.9] * 50 + [0.2] * 50
        pitched = PitchedData(
            times=times, frequencies=[440.0] * n, confidence=confidences
        )

        # Note end at 1.03s, drop at ~1.01s → within 50ms threshold
        segments = [MidiSegment(note="C4", start=0.5, end=1.03, word="test")]

        result, corrections = refine_timing(
            segments, np.array([]), pitched,
            timing_threshold_ms=50.0,
        )
        assert corrections >= 1
        assert result[0].end < 1.03


# ---------------------------------------------------------------------------
# refine_gap_with_uscore
# ---------------------------------------------------------------------------

class TestRefineGapWithUscore:
    """Test GAP optimisation by mocking ultrastar-score."""

    def _mock_score_by_gap(self, optimal_gap_ms: float):
        """Return a mock score_song that scores highest near optimal_gap_ms.

        Simulates: the closer the GAP to optimal, the higher the score.
        """
        class FakeResult:
            def __init__(self, total):
                self.total = total

        def _score_song(song, audio_path, difficulty=None):
            # Extract GAP from the parsed song mock — we encode it in the
            # temp file name via _write_temp_ultrastar_txt.  Instead, use
            # a side-channel: count calls and map to offset grid.
            # Simpler: the mock parse_ultrastar stores the path, and we
            # read the GAP from the file.
            gap_ms = 0.0
            if hasattr(song, '_tmp_path') and os.path.exists(song._tmp_path):
                import re
                with open(song._tmp_path, 'r') as f:
                    text = f.read()
                m = re.search(r'#GAP:(\S+)', text)
                if m:
                    gap_ms = float(m.group(1))

            # Score peaks at optimal_gap_ms, falls off linearly
            distance = abs(gap_ms - optimal_gap_ms)
            score = max(0, 10000 - distance * 50)
            return FakeResult(total=score)

        return _score_song

    def _run_gap_refinement(self, segments, optimal_gap_ms, **kwargs):
        """Helper: run refine_gap_with_uscore with mocked scoring."""
        mock_score_fn = self._mock_score_by_gap(optimal_gap_ms)

        mock_uscore = MagicMock()
        mock_uscore.score_song = mock_score_fn
        mock_uscore.Difficulty.HARD = "hard"

        # parse_ultrastar needs to return an object that preserves the file path
        def mock_parse(path):
            obj = MagicMock()
            obj._tmp_path = path
            return obj

        mock_parser = MagicMock()
        mock_parser.parse_ultrastar = mock_parse

        import sys
        with patch.dict(sys.modules, {
            "ultrastar_score": mock_uscore,
            "ultrastar_score.parser": mock_parser,
        }):
            return refine_gap_with_uscore(
                segments,
                vocal_audio_path="fake_vocal.wav",
                bpm=120.0,
                **kwargs,
            )

    def test_finds_negative_offset(self):
        """Should find a negative offset when notes start too late."""
        segments = [
            MidiSegment(note="C4", start=1.0, end=1.5, word="one"),
            MidiSegment(note="D4", start=1.5, end=2.0, word="two"),
        ]
        # Optimal GAP is 30ms less than current (1000ms - 30ms = 970ms)
        original_starts = [s.start for s in segments]
        result, offset = self._run_gap_refinement(segments, optimal_gap_ms=970.0)

        assert offset < 0  # negative = notes shifted earlier
        assert result[0].start < original_starts[0]
        assert result[1].start < original_starts[1]

    def test_no_shift_when_already_optimal(self):
        """No shift when current GAP is already best."""
        segments = [
            MidiSegment(note="C4", start=1.0, end=1.5, word="one"),
        ]
        # Optimal GAP equals current (1000ms)
        result, offset = self._run_gap_refinement(segments, optimal_gap_ms=1000.0)

        assert offset == 0.0
        assert result[0].start == 1.0

    def test_empty_segments(self):
        """Empty segment list returns immediately."""
        result, offset = self._run_gap_refinement([], optimal_gap_ms=1000.0)
        assert result == []
        assert offset == 0.0

    def test_preserves_duration(self):
        """GAP shift should preserve note duration."""
        segments = [
            MidiSegment(note="C4", start=1.0, end=1.5, word="one"),
        ]
        original_duration = segments[0].end - segments[0].start
        result, offset = self._run_gap_refinement(segments, optimal_gap_ms=970.0)

        new_duration = result[0].end - result[0].start
        assert new_duration == pytest.approx(original_duration, abs=0.001)


# ---------------------------------------------------------------------------
# refine_gap_with_uscore — pitch_frames reuse
# ---------------------------------------------------------------------------

class TestRefineGapWithUscorePitchFrames:
    """The GAP sweep only shifts note times — the vocal audio, and thus the
    valid pitch_frames, never change across the ~34 scoring calls."""

    def _run(self, score_song_fn, pitch_frames=None):
        segments = [
            MidiSegment(note="C4", start=1.0, end=1.5, word="one"),
        ]

        mock_uscore = MagicMock()
        mock_uscore.score_song = score_song_fn
        mock_uscore.Difficulty.HARD = "hard"

        mock_parser = MagicMock()
        mock_parser.parse_ultrastar = MagicMock(return_value=MagicMock())

        import sys
        with patch.dict(sys.modules, {
            "ultrastar_score": mock_uscore,
            "ultrastar_score.parser": mock_parser,
        }):
            return refine_gap_with_uscore(
                segments,
                vocal_audio_path="fake_vocal.wav",
                bpm=120.0,
                coarse_range_ms=20.0,
                coarse_step_ms=10.0,
                fine_range_ms=5.0,
                fine_step_ms=5.0,
                pitch_frames=pitch_frames,
            )

    def test_pitch_frames_forwarded_to_every_call(self):
        received = []

        class FakeResult:
            def __init__(self, total):
                self.total = total

        def _score_song(song, audio_path, difficulty=None, pitch_frames=None):
            received.append(pitch_frames)
            return FakeResult(total=1.0)

        frames = [{"tone": 24, "time": 0.0}]
        self._run(_score_song, pitch_frames=frames)

        assert len(received) > 1  # coarse + fine sweep both ran
        assert all(r is frames for r in received)

    def test_no_pitch_frames_calls_without_kwarg(self):
        received = []

        class FakeResult:
            def __init__(self, total):
                self.total = total

        def _score_song(song, audio_path, difficulty=None, pitch_frames=None):
            received.append(pitch_frames)
            return FakeResult(total=1.0)

        self._run(_score_song, pitch_frames=None)
        assert all(r is None for r in received)

    def test_falls_back_when_score_song_rejects_pitch_frames(self):
        """Fail-open per offset: TypeError from an older score_song should
        not abort the sweep (each offset falls back independently via
        _score_with_gap_offset's fail-open Exception handling)."""

        class FakeResult:
            def __init__(self, total):
                self.total = total

        def _score_song(song, audio_path, difficulty=None, **kwargs):
            if "pitch_frames" in kwargs:
                raise TypeError("unexpected keyword argument 'pitch_frames'")
            return FakeResult(total=1.0)

        frames = [{"tone": 24, "time": 0.0}]
        result, offset = self._run(_score_song, pitch_frames=frames)
        # Every offset still returns a viable score in the end (via retry
        # inside _score_with_gap_offset), so refinement completes normally.
        assert result[0].note == "C4"


# ---------------------------------------------------------------------------
# refine_notes — Phase 3 (GAP sweep) decoupled from Phase 1 (pitch)
# ---------------------------------------------------------------------------

class TestRefineNotesOnsetAudio:
    """Timing refinement takes its onsets from onset_audio_path (the full vocal
    stem) even when pitches are scored against another stem."""

    def _run(self, **kwargs):
        segments = [MidiSegment(note="C4", start=1.0, end=1.5, word="one")]
        with patch("modules.Audio.onset_correction.detect_vocal_onsets", return_value=[]) as onsets,                 patch("modules.Refinement.refine_from_vocal.refine_timing", return_value=(segments, 0)):
            refine_notes(segments, _pitched_data("C4", duration=1.0, n_frames=5), vocal_audio_path="lead.wav",
                         bpm=120.0, refine_pitch_enabled=False, refine_timing_enabled=True,
                         refine_gap_enabled=False, **kwargs)
        return onsets.call_args.args[0]

    def test_onsets_from_onset_audio(self):
        assert self._run(onset_audio_path="vocals.wav") == "vocals.wav"

    def test_onsets_default_to_scoring_audio(self):
        assert self._run() == "lead.wav"


class TestRefineNotesGapDecoupling:
    """P5: when the caller forces refine_pitch_enabled=False (e.g. because
    ptAKF refit will overwrite pitches anyway), the GAP sweep must still be
    controllable independently via refine_gap_enabled."""

    def _pitched_data_for_timing(self):
        return _pitched_data("C4", duration=1.0, n_frames=5)

    def test_gap_sweep_runs_when_pitch_disabled_but_gap_enabled(self):
        segments = [MidiSegment(note="C4", start=1.0, end=1.5, word="one")]

        with patch(
            "modules.Refinement.refine_from_vocal.refine_pitch_with_uscore"
        ) as mock_pitch, patch(
            "modules.Refinement.refine_from_vocal.refine_gap_with_uscore"
        ) as mock_gap:
            mock_gap.return_value = (segments, -5.0)
            refine_notes(
                segments,
                self._pitched_data_for_timing(),
                vocal_audio_path="fake_vocal.wav",
                bpm=120.0,
                refine_pitch_enabled=False,
                refine_timing_enabled=False,
                refine_gap_enabled=True,
            )

        mock_pitch.assert_not_called()
        mock_gap.assert_called_once()

    def test_gap_sweep_receives_pitch_frames(self):
        segments = [MidiSegment(note="C4", start=1.0, end=1.5, word="one")]
        frames = [{"tone": 24, "time": 0.0}]

        with patch(
            "modules.Refinement.refine_from_vocal.refine_pitch_with_uscore"
        ) as mock_pitch, patch(
            "modules.Refinement.refine_from_vocal.refine_gap_with_uscore"
        ) as mock_gap:
            mock_gap.return_value = (segments, 0.0)
            refine_notes(
                segments,
                self._pitched_data_for_timing(),
                vocal_audio_path="fake_vocal.wav",
                bpm=120.0,
                refine_pitch_enabled=False,
                refine_timing_enabled=False,
                refine_gap_enabled=True,
                pitch_frames=frames,
            )

        mock_pitch.assert_not_called()
        assert mock_gap.call_args.kwargs["pitch_frames"] is frames

    def test_default_gap_enabled_follows_pitch_enabled(self):
        """When refine_gap_enabled is omitted, it mirrors refine_pitch_enabled
        (historical coupling preserved for existing callers)."""
        segments = [MidiSegment(note="C4", start=1.0, end=1.5, word="one")]

        with patch(
            "modules.Refinement.refine_from_vocal.refine_pitch_with_uscore"
        ) as mock_pitch, patch(
            "modules.Refinement.refine_from_vocal.refine_gap_with_uscore"
        ) as mock_gap:
            mock_pitch.return_value = (segments, 0)
            refine_notes(
                segments,
                self._pitched_data_for_timing(),
                vocal_audio_path="fake_vocal.wav",
                bpm=120.0,
                refine_pitch_enabled=False,
                refine_timing_enabled=False,
            )

        mock_gap.assert_not_called()

    def test_pitch_refinement_receives_pitch_frames(self):
        segments = [MidiSegment(note="C4", start=1.0, end=1.5, word="one")]
        frames = [{"tone": 24, "time": 0.0}]

        with patch(
            "modules.Refinement.refine_from_vocal.refine_pitch_with_uscore"
        ) as mock_pitch, patch(
            "modules.Refinement.refine_from_vocal.refine_gap_with_uscore"
        ) as mock_gap:
            mock_pitch.return_value = (segments, 0)
            mock_gap.return_value = (segments, 0.0)
            refine_notes(
                segments,
                self._pitched_data_for_timing(),
                vocal_audio_path="fake_vocal.wav",
                bpm=120.0,
                refine_pitch_enabled=True,
                refine_timing_enabled=False,
                pitch_frames=frames,
            )

        assert mock_pitch.call_args.kwargs["pitch_frames"] is frames
        assert mock_gap.call_args.kwargs["pitch_frames"] is frames

