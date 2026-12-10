"""Tests for midi_creator.py — global and local octave correction."""

import unittest

import librosa
import numpy as np

from src.modules.Midi.MidiSegment import MidiSegment
from src.modules.Midi.midi_creator import (
    apply_octave_shift,
    correct_global_octave,
    correct_octave_outliers,
    correct_vocal_center,
    confidence_weighted_median_note,
    create_midi_segments_from_transcribed_data,
    find_nearest_index,
    join_held_repeats,
)
from src.modules.Pitcher.pitched_data import PitchedData


class TestCorrectGlobalOctave(unittest.TestCase):
    """Tests for correct_global_octave()."""

    # -- edge cases ----------------------------------------------------------

    def test_empty_list_returns_empty(self):
        result = correct_global_octave([])
        self.assertEqual(result, [])

    def test_single_note_in_range_unchanged(self):
        seg = MidiSegment(note="C4", start=0, end=1, word="hello ")
        result = correct_global_octave([seg])
        self.assertEqual(result[0].note, "C4")

    # -- already in range (no shift) -----------------------------------------

    def test_notes_in_range_unchanged(self):
        """Notes whose median is inside 48-84 should not be shifted."""
        segs = [
            MidiSegment(note="C4", start=0, end=1, word="one "),   # MIDI 60
            MidiSegment(note="E4", start=1, end=2, word="two "),   # MIDI 64
            MidiSegment(note="G4", start=2, end=3, word="three "), # MIDI 67
        ]
        result = correct_global_octave(segs)
        notes = [s.note for s in result]
        self.assertEqual(notes, ["C4", "E4", "G4"])

    # -- shift up (sub-harmonic detection) ------------------------------------

    def test_all_notes_two_octaves_low_shifted_up(self):
        """Median MIDI ~36 (C2) -> needs +24 shift to reach 48+ range."""
        segs = [
            MidiSegment(note="C2", start=0, end=1, word="a "),   # MIDI 36
            MidiSegment(note="D2", start=1, end=2, word="b "),   # MIDI 38
            MidiSegment(note="E2", start=2, end=3, word="c "),   # MIDI 40
        ]
        result = correct_global_octave(segs)
        # All should be shifted up by +12 (one octave brings median to 48-50)
        midi_values = [librosa.note_to_midi(s.note) for s in result]
        for val in midi_values:
            self.assertGreaterEqual(val, 48)
            self.assertLessEqual(val, 84)

    def test_all_notes_four_octaves_low_shifted_up(self):
        """Simulate a real-world sub-harmonic detection problem: MIDI 21-26.

        The function shifts all notes so the *median* lands inside the
        vocal range.  Individual notes may still be below ``low`` if
        they were already the lowest in the set.
        """
        segs = [
            MidiSegment(note="D1", start=0, end=1, word="wake "),   # MIDI 26
            MidiSegment(note="A0", start=1, end=2, word="me "),     # MIDI 21
            MidiSegment(note="C1", start=2, end=3, word="up "),     # MIDI 24
            MidiSegment(note="B0", start=3, end=4, word="in "),     # MIDI 23
            MidiSegment(note="D1", start=4, end=5, word="side "),   # MIDI 26
        ]
        result = correct_global_octave(segs)
        midi_values = [librosa.note_to_midi(s.note) for s in result]
        median_after = float(np.median(midi_values))
        # Median must be within the default vocal range
        self.assertGreaterEqual(median_after, 48)
        self.assertLessEqual(median_after, 84)
        # All notes must have been shifted up (original median was 24)
        for val in midi_values:
            self.assertGreater(val, 24)

    # -- shift down (over-detection) ------------------------------------------

    def test_all_notes_above_range_shifted_down(self):
        """Median MIDI ~96 (C7) -> needs shift down into range."""
        segs = [
            MidiSegment(note="C7", start=0, end=1, word="high "),   # MIDI 96
            MidiSegment(note="D7", start=1, end=2, word="note "),   # MIDI 98
            MidiSegment(note="E7", start=2, end=3, word="test "),   # MIDI 100
        ]
        result = correct_global_octave(segs)
        midi_values = [librosa.note_to_midi(s.note) for s in result]
        for val in midi_values:
            self.assertLessEqual(val, 84)

    # -- shift is always a multiple of 12 ------------------------------------

    def test_shift_is_multiple_of_12(self):
        """The shift must be a whole number of octaves (multiple of 12)."""
        segs = [
            MidiSegment(note="C2", start=0, end=1, word="lo "),  # MIDI 36
            MidiSegment(note="G2", start=1, end=2, word="w "),   # MIDI 43
        ]
        original_midis = [librosa.note_to_midi(s.note) for s in segs]
        result = correct_global_octave(segs)
        shifted_midis = [librosa.note_to_midi(s.note) for s in result]

        for orig, shifted in zip(original_midis, shifted_midis, strict=True):
            self.assertEqual((shifted - orig) % 12, 0)

    # -- custom range ---------------------------------------------------------

    def test_custom_range(self):
        """Custom low/high should be respected."""
        segs = [
            MidiSegment(note="C4", start=0, end=1, word="mid "),  # MIDI 60
        ]
        # With a very narrow high range, C4 (60) is above high=55
        result = correct_global_octave(segs, low=40, high=55)
        midi_val = librosa.note_to_midi(result[0].note)
        self.assertLessEqual(midi_val, 55)

    # -- preserves relative intervals -----------------------------------------

    def test_relative_intervals_preserved(self):
        """After shift, the intervals between notes must be identical."""
        segs = [
            MidiSegment(note="C2", start=0, end=1, word="do "),   # MIDI 36
            MidiSegment(note="E2", start=1, end=2, word="mi "),   # MIDI 40
            MidiSegment(note="G2", start=2, end=3, word="sol "),  # MIDI 43
        ]
        original_midis = [librosa.note_to_midi(s.note) for s in segs]
        original_intervals = [
            original_midis[i + 1] - original_midis[i]
            for i in range(len(original_midis) - 1)
        ]

        result = correct_global_octave(segs)
        shifted_midis = [librosa.note_to_midi(s.note) for s in result]
        shifted_intervals = [
            shifted_midis[i + 1] - shifted_midis[i]
            for i in range(len(shifted_midis) - 1)
        ]

        self.assertEqual(original_intervals, shifted_intervals)


class TestCorrectOctaveOutliers(unittest.TestCase):
    """Tests for correct_octave_outliers() — single and multi-pass."""

    # -- helpers --------------------------------------------------------------

    @staticmethod
    def _make_segs(notes: list[str]) -> list[MidiSegment]:
        """Create MidiSegments from a list of note names."""
        return [
            MidiSegment(note=n, start=float(i), end=float(i + 1), word=f"w{i} ")
            for i, n in enumerate(notes)
        ]

    @staticmethod
    def _get_notes(segs: list[MidiSegment]) -> list[str]:
        return [s.note for s in segs]

    @staticmethod
    def _get_midis(segs: list[MidiSegment]) -> list[int]:
        return [librosa.note_to_midi(s.note) for s in segs]

    # -- edge cases -----------------------------------------------------------

    def test_empty_list_returns_empty(self):
        result = correct_octave_outliers([])
        self.assertEqual(result, [])

    def test_two_notes_unchanged(self):
        """Less than 3 notes should be returned unchanged."""
        segs = self._make_segs(["C4", "E4"])
        result = correct_octave_outliers(segs)
        self.assertEqual(self._get_notes(result), ["C4", "E4"])

    # -- single outlier (works with one pass) ---------------------------------

    def test_single_outlier_corrected(self):
        """One note an octave too low among correct neighbours."""
        # C4=60, C4, C2=36(!), C4, C4
        notes = ["C4", "C4", "C2", "C4", "C4"]
        segs = self._make_segs(notes)
        result = correct_octave_outliers(segs, passes=1)
        midis = self._get_midis(result)
        # C2 (36) should be corrected to C4 (60)
        self.assertEqual(midis[2], 60)

    def test_single_outlier_above_corrected(self):
        """One note an octave too high among correct neighbours."""
        # C4=60, C4, C6=84(!), C4, C4
        notes = ["C4", "C4", "C6", "C4", "C4"]
        segs = self._make_segs(notes)
        result = correct_octave_outliers(segs, passes=1)
        midis = self._get_midis(result)
        # C6 (84) should be corrected to C4 (60)
        self.assertEqual(midis[2], 60)

    # -- cluster of wrong-octave notes (needs multiple passes) ----------------

    def test_cluster_of_wrong_octave_notes_corrected(self):
        """A cluster of 8 sub-harmonic notes surrounded by correct notes.

        Single pass cannot fix the cluster because the local median
        within the cluster is also wrong.  Two passes should correct
        all notes.
        """
        # 6x C4, then 8x C3 (one octave too low), then 6x C4
        correct = ["C4"] * 6
        cluster = ["C3"] * 8
        notes = correct + cluster + correct
        segs = self._make_segs(notes)

        result = correct_octave_outliers(segs, passes=2)
        midis = self._get_midis(result)

        # All notes should now be C4 (MIDI 60)
        for i, midi_val in enumerate(midis):
            self.assertEqual(
                midi_val, 60,
                f"Note {i} is MIDI {midi_val}, expected 60 (C4)"
            )

    def test_two_passes_fixes_more_than_one(self):
        """Verify that a second pass corrects notes left behind by pass 1.

        With window=3, a cluster of 5 wrong notes surrounded by 4 correct
        on each side cannot be fully fixed in one pass.
        """
        correct = ["E4"] * 4  # MIDI 64
        cluster = ["E3"] * 5  # MIDI 52, one octave low
        notes = correct + cluster + correct
        segs = self._make_segs(notes)

        # One pass with small window - may not fix the inner cluster notes
        result_1pass = correct_octave_outliers(
            self._make_segs(notes), passes=1, window=3
        )
        midis_1pass = self._get_midis(result_1pass)
        unfixed_1pass = sum(1 for v in midis_1pass if v == 52)

        # Two passes should fix more (or all)
        result_2pass = correct_octave_outliers(segs, passes=2, window=3)
        midis_2pass = self._get_midis(result_2pass)
        unfixed_2pass = sum(1 for v in midis_2pass if v == 52)

        self.assertLessEqual(
            unfixed_2pass, unfixed_1pass,
            "Two passes should fix at least as many outliers as one pass"
        )

    # -- passes=1 backward compatibility --------------------------------------

    def test_passes_1_backward_compatible(self):
        """passes=1 should behave identically to the old single-pass code."""
        notes = ["C4", "C4", "C2", "C4", "C4"]
        segs = self._make_segs(notes)
        result = correct_octave_outliers(segs, passes=1)
        midis = self._get_midis(result)
        self.assertEqual(midis[2], 60)  # C2 -> C4

    # -- global median tie-breaker --------------------------------------------

    def test_global_median_tiebreaker(self):
        """When multiple octave shifts are valid, prefer the one closest
        to the global median.

        All notes are around C4 (60) except one outlier at C2 (36).
        Both C4 (60) and C6 (84) could bring C2 within 11 ST of the
        local median.  C4 is closer to the global median (~60), so
        C4 should be chosen.
        """
        notes = ["C4", "D4", "E4", "C2", "D4", "E4", "C4"]
        segs = self._make_segs(notes)
        result = correct_octave_outliers(segs, passes=1)
        midis = self._get_midis(result)
        # C2 (36) should become C4 (60), not C6 (84)
        self.assertEqual(midis[3], 60)

    def test_global_median_candidate_far_from_the_neighbours(self):
        """A note read two octaves high in a phrase around A#4 of a song sung
        mostly at C4: D4 is closest to the global median but 8 semitones from
        the neighbours, so D5 (4 semitones from them) is chosen."""
        line = ["C4"] * 24
        phrase = ["A#4", "C5", "A#4", "A4", "A#4", "D6", "A#4", "C5", "A#4", "A4", "A#4"]
        notes = line + phrase + line
        result = correct_octave_outliers(self._make_segs(notes))
        onset = len(line) + 5
        self.assertEqual(self._get_midis(result)[onset], 74)
        self.assertEqual([n for i, n in enumerate(self._get_notes(result)) if i != onset],
                         [n for i, n in enumerate(notes) if i != onset])

    # -- early termination when no corrections --------------------------------

    def test_early_termination_no_changes(self):
        """If all notes are already correct, no corrections should happen
        and the function should terminate early.
        """
        notes = ["C4", "D4", "E4", "F4", "G4"]
        segs = self._make_segs(notes)
        result = correct_octave_outliers(segs, passes=5)
        self.assertEqual(self._get_notes(result), notes)

    # -- preserves non-outlier notes ------------------------------------------

    def test_correct_notes_unchanged(self):
        """Notes that are not outliers should remain exactly unchanged."""
        notes = ["C4", "E4", "G4", "C2", "E4", "G4", "C4"]
        segs = self._make_segs(notes)
        original_correct = [60, 64, 67, None, 64, 67, 60]

        result = correct_octave_outliers(segs)
        midis = self._get_midis(result)

        for i, expected in enumerate(original_correct):
            if expected is not None:
                self.assertEqual(
                    midis[i], expected,
                    f"Note {i} changed from {expected} to {midis[i]}"
                )

    # -- valid minority melody note preserved ---------------------------------

    def test_valid_melody_note_preserved_by_consensus(self):
        """G4 (MIDI 67) is 7 ST from global median C4 (60).

        Phase 2 must NOT shift it — it is a valid melody interval,
        not an octave error: a phrase less than an octave from the
        median is kept.
        """
        # 6x C4, 1x G4, 6x C4  → global median ≈ 60
        notes = ["C4"] * 6 + ["G4"] + ["C4"] * 6
        segs = self._make_segs(notes)
        result = correct_octave_outliers(segs, passes=2)
        midis = self._get_midis(result)
        # G4 (67) must remain unchanged
        self.assertEqual(midis[6], 67, "G4 was incorrectly shifted by consensus")

    def test_phase1_and_phase2_cooperate(self):
        """Phase 1 (local) and Phase 2 (global consensus) each fix
        a different kind of outlier.

        Setup: 6x C4, 8x C3 (cluster — too large for local fix),
               1x C2 (isolated — fixed by Phase 1), 6x C4.
        Phase 1 corrects C2 → C4 (24 ST from local median, clear outlier).
        Phase 2 corrects the C3 cluster → C4 (12 ST from global median=60,
        local windows are contaminated so Phase 1 can't help).
        """
        notes = ["C4"] * 6 + ["C3"] * 8 + ["C2"] + ["C4"] * 6
        segs = self._make_segs(notes)
        result = correct_octave_outliers(segs, passes=2)
        midis = self._get_midis(result)
        # C2 (index 14) should be fixed by Phase 1
        self.assertEqual(midis[14], 60, "Isolated C2 not fixed by Phase 1")
        # C3 cluster (indices 6-13) should be fixed by Phase 2
        for i in range(6, 14):
            self.assertEqual(
                midis[i], 60,
                f"Cluster note {i} is MIDI {midis[i]}, expected 60 (C4)"
            )
        # Boundary C4s must remain unchanged
        for i in list(range(0, 6)) + list(range(15, 21)):
            self.assertEqual(
                midis[i], 60,
                f"Boundary note {i} is MIDI {midis[i]}, expected 60 (C4)"
            )

    # -- phrase_aware (notes of the segmentation model) ----------------------

    # A wide-range song: chorus around F#4, verses around A3, and a run that
    # descends step by step from B3 to C#3.
    _CHORUS = ["E4", "F#4", "G#4", "F#4"] * 8
    _VERSE = ["A#3", "G#3", "A#3", "A#3"]
    _RUN = ["B3", "A#3", "A3", "G#3", "F#3", "E3", "D#3", "D#3", "C#3"]

    def test_global_consensus_keeps_a_low_run_of_a_wide_range_song(self):
        """The second half of the run is an octave or more below the middle of
        the song, but its phrase (small steps) is not: it is not folded up."""
        notes = self._CHORUS + self._VERSE + self._RUN + self._VERSE + self._CHORUS
        self.assertEqual(self._get_notes(correct_octave_outliers(self._make_segs(notes))), notes)

    def test_global_consensus_keeps_a_high_note_of_a_phrase_near_the_middle(self):
        """A head-voice D#5 in a phrase around A4 of a song sung mostly at C4:
        15 semitones above the song's median, but its phrase is not."""
        line = ["C4"] * 24
        phrase = ["G4", "A4", "G4", "A4", "D#5", "A4", "G4", "A4", "G4"]
        notes = line + phrase + line
        self.assertEqual(self._get_notes(correct_octave_outliers(self._make_segs(notes))), notes)

    def test_global_consensus_moves_a_phrase_entered_by_a_fifth_when_the_move_joins_it(self):
        """A jump smaller than an octave counts too, when the move turns it
        into a step: F4 to C5 (7 semitones) becomes F4 to C4 (5).  Requiring
        an octave-size jump kept more misread phrases on the benchmark."""
        notes = ["C4"] * 24 + ["F4"] + ["C5"] * 8 + ["F4"] + ["C4"] * 24
        midis = self._get_midis(correct_octave_outliers(self._make_segs(notes)))
        self.assertEqual(midis[25:33], [60] * 8)

    def test_global_consensus_keeps_a_single_high_note_reached_by_a_sixth(self):
        """F5 between A4 and A#4 in a song sung mostly at C4: 17 semitones above
        the song's median and a phrase of its own, but the jumps into and out
        of it (8 and 7 semitones) are a leap of the melody."""
        line = ["C4"] * 24
        notes = line + ["A4", "A#4", "A4", "A#4", "A4", "F5", "A#4", "A4", "A#4", "A4", "A4"] + line
        self.assertEqual(self._get_notes(correct_octave_outliers(self._make_segs(notes))), notes)

    def test_global_consensus_moves_a_single_note_entered_by_a_seventh(self):
        """A jump of 10 semitones into a single note that the move turns into
        a step marks it as read an octave off: F5 after G4 becomes F4."""
        line = ["C4"] * 24
        notes = line + ["G4", "A4", "G4", "F5", "G4", "A4", "G4"] + line
        midis = self._get_midis(correct_octave_outliers(self._make_segs(notes)))
        self.assertEqual(midis[27], 65)
        self.assertEqual(midis[:27] + midis[28:], self._get_midis(self._make_segs(notes[:27] + notes[28:])))

    def test_phrase_aware_keeps_a_low_run_of_a_wide_range_song(self):
        """The run belongs to the verse phrase (small steps), whose median is
        less than an octave below the middle of the song."""
        notes = self._CHORUS + self._VERSE + self._RUN + self._VERSE + self._CHORUS
        result = correct_octave_outliers(self._make_segs(notes), phrase_aware=True)
        self.assertEqual(self._get_notes(result), notes)

    def test_phrase_aware_moves_a_phrase_read_an_octave_off(self):
        """A phrase entered and left by octave jumps is moved as a whole."""
        line = ["C4", "D4", "E4", "D4"] * 6
        off = ["C5", "D5", "E5", "D5", "C5", "E5", "D5", "C5"]
        notes = line + off + line
        midis = self._get_midis(correct_octave_outliers(self._make_segs(notes), phrase_aware=True))
        self.assertEqual(midis[len(line):len(line) + len(off)], [60, 62, 64, 62, 60, 64, 62, 60])
        self.assertEqual(midis[:len(line)] + midis[len(line) + len(off):],
                         self._get_midis(self._make_segs(line + line)))

    def test_phrase_aware_still_corrects_an_isolated_outlier(self):
        notes = ["C4", "D4", "E4", "C6", "D4", "E4", "C4"]
        midis = self._get_midis(correct_octave_outliers(self._make_segs(notes), phrase_aware=True))
        self.assertEqual(midis[3], 60)

    def test_phrase_aware_prefers_the_octave_closest_to_the_neighbours(self):
        """A note read two octaves low in a verse: the octave next to the verse
        (G#3) wins over the one nearer the middle of the song (G#4).  Without
        phrase_aware too, as G#4 lies 11 semitones from the verse."""
        before = ["A3", "B3", "A3", "G#3", "A3"]
        after = ["A3", "C4", "B3", "A3", "G#3", "A3", "B3", "C4"]
        notes = self._CHORUS + before + ["G#2"] + after + self._CHORUS
        onset = len(self._CHORUS) + len(before)
        self.assertEqual(self._get_midis(correct_octave_outliers(self._make_segs(notes)))[onset], 56)
        result = correct_octave_outliers(self._make_segs(notes), phrase_aware=True)
        self.assertEqual(self._get_midis(result)[onset], 56)
        self.assertEqual([n for i, n in enumerate(self._get_notes(result)) if i != onset],
                         [n for i, n in enumerate(notes) if i != onset])

    def test_phrase_aware_rest_ends_a_phrase(self):
        """A high part reached by small steps belongs to the phrase before it,
        unless a rest of more than a second separates them: on its own, it is
        moved, as it drops back to the line by an octave-size jump."""
        line = ["C4", "D4", "E4", "D4"] * 6
        high = ["G#4", "C5", "E5", "F#5", "E5", "F#5", "E5", "F#5"]
        a, b = len(line), len(line) + len(high)

        joined = self._make_segs(line + high + line)
        midis = self._get_midis(correct_octave_outliers(joined, phrase_aware=True))
        self.assertEqual(midis[a:b], [68, 72, 76, 78, 76, 78, 76, 78])

        apart = self._make_segs(line + high + line)
        for seg in apart[a:]:  # a rest of 2 s before the high part
            seg.start, seg.end = seg.start + 2.0, seg.end + 2.0
        midis = self._get_midis(correct_octave_outliers(apart, phrase_aware=True))
        self.assertEqual(midis[a:b], [56, 60, 64, 66, 64, 66, 64, 66])

    def test_phrase_aware_keeps_a_short_high_phrase_between_rests(self):
        """Phase 1 does not compare a short part after a rest with the notes
        before the rest: three C5 between rests in a C4 song keep their octave."""
        line, high = ["C4"] * 24, ["C5"] * 3
        a, b = len(line), len(line) + len(high)
        apart = self._make_segs(line + high + line)
        for k, seg in enumerate(apart[a:], start=a):  # rests of 2 s before and after the high part
            shift = 2.0 if k < b else 4.0
            seg.start, seg.end = seg.start + shift, seg.end + shift
        self.assertEqual(self._get_midis(correct_octave_outliers(apart, phrase_aware=True))[a:b], [72] * 3)
        self.assertEqual(self._get_midis(correct_octave_outliers(apart))[a:b], [60] * 3)  # phase 1 compares across the rests: moved

    def test_phrase_aware_takes_the_shift_that_joins_a_neighbour(self):
        """F#5 in a C4 song: F#3 and F#4 are as close to the median, but only
        F#4 joins the E4 before the phrase (a rest follows it)."""
        line, high = ["C4"] * 24, ["F#5"] * 8
        notes = line + ["E4"] + high + line
        a, b = len(line) + 1, len(line) + 1 + len(high)
        segs = self._make_segs(notes)
        for seg in segs[b:]:  # a rest of 2 s after the phrase
            seg.start, seg.end = seg.start + 2.0, seg.end + 2.0
        self.assertEqual(self._get_midis(correct_octave_outliers(segs, phrase_aware=True))[a:b], [66] * 8)

    def test_phrase_aware_joins_a_phrase_to_the_moved_phrase_before(self):
        """C5 and right after it C6 after a C4 line: the C5 phrase moves to C4,
        and the C6 phrase joins it there (a rest follows it), although it does
        not join the C5 that was detected."""
        line = ["C4"] * 24
        notes = line + ["C5"] * 8 + ["C6"] * 8 + line
        a, b = len(line), len(line) + 16
        segs = self._make_segs(notes)
        for seg in segs[b:]:  # a rest of 2 s after the C6 phrase
            seg.start, seg.end = seg.start + 2.0, seg.end + 2.0
        self.assertEqual(self._get_midis(correct_octave_outliers(segs, phrase_aware=True))[a:b], [60] * 16)

    def test_phrase_aware_keeps_a_high_phrase_between_rests(self):
        """A part sung an octave above the rest of the song, with rests before
        and after it, shows no octave error and keeps its octave; without the
        rests, the octave jumps into and out of it mark it as read too high."""
        line, high = ["C4"] * 24, ["C5"] * 8
        a, b = len(line), len(line) + len(high)
        apart = self._make_segs(line + high + line)
        for k, seg in enumerate(apart[a:], start=a):  # rests of 2 s before and after the high part
            shift = 2.0 if k < b else 4.0
            seg.start, seg.end = seg.start + shift, seg.end + shift
        midis = self._get_midis(correct_octave_outliers(apart, phrase_aware=True))
        self.assertEqual(midis, [60] * a + [72] * len(high) + [60] * len(line))

        midis = self._get_midis(correct_octave_outliers(self._make_segs(line + high + line), phrase_aware=True))
        self.assertEqual(midis, [60] * len(line + high + line))

    # -- shift is always a multiple of 12 ------------------------------------

    def test_shifts_are_octave_multiples(self):
        """Any correction must be an exact octave shift (multiple of 12)."""
        notes = ["C4", "C4", "C2", "C4", "C4", "C6", "C4", "C4"]
        original = [60, 60, 36, 60, 60, 84, 60, 60]
        segs = self._make_segs(notes)
        result = correct_octave_outliers(segs)
        midis = self._get_midis(result)

        for i, (orig, new) in enumerate(zip(original, midis)):
            self.assertEqual(
                (new - orig) % 12, 0,
                f"Note {i}: shift {new - orig} is not a multiple of 12"
            )


class TestApplyOctaveShift(unittest.TestCase):
    """Tests for apply_octave_shift()."""

    def _make_seg(self, note, start=0, end=1, word="x "):
        return MidiSegment(note=note, start=start, end=end, word=word)

    def _get_midis(self, segs):
        return [librosa.note_to_midi(s.note) for s in segs]

    # -- edge cases ----------------------------------------------------------

    def test_empty_list_returns_empty(self):
        result = apply_octave_shift([], 1)
        self.assertEqual(result, [])

    def test_zero_shift_unchanged(self):
        segs = [self._make_seg("C4"), self._make_seg("E4")]
        result = apply_octave_shift(segs, 0)
        self.assertEqual([s.note for s in result], ["C4", "E4"])

    def test_none_octaves_unchanged(self):
        """Calling with octaves=0 should be a no-op."""
        segs = [self._make_seg("C4")]
        original_note = segs[0].note
        apply_octave_shift(segs, 0)
        self.assertEqual(segs[0].note, original_note)

    # -- shift up ------------------------------------------------------------

    def test_shift_up_one_octave(self):
        segs = [self._make_seg("C3"), self._make_seg("E3"), self._make_seg("G3")]
        result = apply_octave_shift(segs, 1)
        self.assertEqual([s.note for s in result], ["C4", "E4", "G4"])

    def test_shift_up_two_octaves(self):
        segs = [self._make_seg("C2")]
        result = apply_octave_shift(segs, 2)
        self.assertEqual(result[0].note, "C4")

    # -- shift down ----------------------------------------------------------

    def test_shift_down_one_octave(self):
        segs = [self._make_seg("C5"), self._make_seg("E5")]
        result = apply_octave_shift(segs, -1)
        self.assertEqual([s.note for s in result], ["C4", "E4"])

    def test_shift_down_two_octaves(self):
        segs = [self._make_seg("C6")]
        result = apply_octave_shift(segs, -2)
        self.assertEqual(result[0].note, "C4")

    # -- MIDI range clamping -------------------------------------------------

    def test_shift_up_beyond_127_skipped(self):
        """Notes that would exceed MIDI 127 should be left unchanged."""
        segs = [self._make_seg("G9")]  # MIDI 127
        result = apply_octave_shift(segs, 1)
        # G9 + 12 = MIDI 139 > 127, should stay G9
        self.assertEqual(result[0].note, "G9")

    def test_shift_down_below_0_skipped(self):
        """Notes that would go below MIDI 0 should be left unchanged."""
        segs = [self._make_seg("C0")]  # MIDI ~12
        result = apply_octave_shift(segs, -2)
        # C0 - 24 = MIDI -12 < 0, should stay C0
        self.assertEqual(result[0].note, "C0")

    # -- modifies in-place ---------------------------------------------------

    def test_modifies_in_place(self):
        segs = [self._make_seg("C3")]
        apply_octave_shift(segs, 1)
        self.assertEqual(segs[0].note, "C4")

    # -- preserves word and timing -------------------------------------------

    def test_preserves_word_and_timing(self):
        seg = self._make_seg("C3", start=1.5, end=2.5, word="hello ")
        apply_octave_shift([seg], 1)
        self.assertEqual(seg.word, "hello ")
        self.assertEqual(seg.start, 1.5)
        self.assertEqual(seg.end, 2.5)

    # -- mixed notes ---------------------------------------------------------

    def test_shift_preserves_intervals(self):
        """Shifting should preserve all intervals between notes."""
        segs = [self._make_seg("C3"), self._make_seg("E3"), self._make_seg("G3")]
        midis_before = self._get_midis(segs)
        intervals_before = [midis_before[i+1] - midis_before[i] for i in range(len(midis_before)-1)]

        apply_octave_shift(segs, 1)

        midis_after = self._get_midis(segs)
        intervals_after = [midis_after[i+1] - midis_after[i] for i in range(len(midis_after)-1)]
        self.assertEqual(intervals_before, intervals_after)


class TestCorrectVocalCenter(unittest.TestCase):
    """Tests for correct_vocal_center() — safety-net for consistent wrong-octave."""

    @staticmethod
    def _make_segs(notes: list[str]) -> list[MidiSegment]:
        return [
            MidiSegment(note=n, start=float(i), end=float(i + 1), word=f"w{i} ")
            for i, n in enumerate(notes)
        ]

    @staticmethod
    def _get_midis(segs: list[MidiSegment]) -> list[int]:
        return [librosa.note_to_midi(s.note) for s in segs]

    # -- edge cases -----------------------------------------------------------

    def test_empty_list_returns_empty(self):
        result = correct_vocal_center([])
        self.assertEqual(result, [])

    # -- normal range (no shift) ----------------------------------------------

    def test_notes_in_normal_range_unchanged(self):
        """Notes with median around C4-D4 (MIDI 60-62) should not be shifted."""
        segs = self._make_segs(["C4", "D4", "E4", "C4", "D4"])
        result = correct_vocal_center(segs)
        midis = self._get_midis(result)
        self.assertEqual(midis, [60, 62, 64, 60, 62])

    def test_notes_at_threshold_boundaries_unchanged(self):
        """Median exactly at low_threshold (55) should not trigger shift."""
        # G3 = MIDI 55 — right at the boundary
        segs = self._make_segs(["G3", "G3", "A3", "G3", "G3"])
        result = correct_vocal_center(segs)
        midis = self._get_midis(result)
        # Median is 55 (G3), which is >= low_threshold → no shift
        self.assertEqual(midis, [55, 55, 57, 55, 55])

    def test_notes_at_high_boundary_unchanged(self):
        """Median exactly at high_threshold (79) should not trigger shift."""
        # G5 = MIDI 79 — right at the boundary
        segs = self._make_segs(["G5", "G5", "F5", "G5", "G5"])
        result = correct_vocal_center(segs)
        midis = self._get_midis(result)
        self.assertEqual(midis, [79, 79, 77, 79, 79])

    # -- already in valid centre → no shift ------------------------------------

    def test_no_shift_valid_center(self):
        """Notes already in valid mid-range should not be shifted."""
        # F#3 = MIDI 54, just inside the broader 48-84 range but
        # below the default low_threshold of 55.  However, 80% are not
        # concentrated below 55 because the median check is the first
        # gate (median must be < low_threshold OR > high_threshold).
        # Use notes that sit inside 55-79 (centre band).
        segs = self._make_segs(["G3", "A3", "B3", "G3", "A3"])
        # G3=55, A3=57, B3=59 → median = 57, within [55, 79] → no shift
        result = correct_vocal_center(segs)
        midis = self._get_midis(result)
        self.assertEqual(midis, [55, 57, 59, 55, 57])

    def test_no_shift_centre_band_high(self):
        """Notes near the top of the centre band should not be shifted."""
        segs = self._make_segs(["E5", "F5", "G5", "E5", "F5"])
        # E5=76, F5=77, G5=79 → median = 77, within [55, 79] → no shift
        result = correct_vocal_center(segs)
        midis = self._get_midis(result)
        self.assertEqual(midis, [76, 77, 79, 76, 77])

    # -- all notes low octave → shift up --------------------------------------

    def test_all_notes_low_shifted_up(self):
        """All notes around MIDI 48-54 (consistently wrong octave) → shift +12."""
        # C3=48, D3=50, E3=52, F3=53, G3=55 → but we need median < 55
        # Use all MIDI 48-52 notes so median < 55
        segs = self._make_segs(["C3", "D3", "E3", "C3", "D3"])
        # Median = 50 (D3), 100% below 55 → triggers shift
        result = correct_vocal_center(segs)
        midis = self._get_midis(result)
        self.assertEqual(midis, [60, 62, 64, 60, 62])

    def test_all_notes_very_low_shifted_up(self):
        """All notes around MIDI 42 (very wrong octave) → shift +12."""
        segs = self._make_segs(["F#2", "G2", "A2", "F#2", "G2"])
        result = correct_vocal_center(segs)
        midis = self._get_midis(result)
        # All should shift up by 12
        expected = [42 + 12, 43 + 12, 45 + 12, 42 + 12, 43 + 12]
        self.assertEqual(midis, expected)

    # -- all notes high octave → shift down -----------------------------------

    def test_all_notes_high_shifted_down(self):
        """All notes around MIDI 80-86 (consistently wrong octave) → shift -12."""
        # A5=81, B5=83, C6=84 → median > 79, all above 79
        segs = self._make_segs(["A5", "B5", "C6", "A5", "B5"])
        result = correct_vocal_center(segs)
        midis = self._get_midis(result)
        self.assertEqual(midis, [69, 71, 72, 69, 71])

    # -- concentration threshold not met → no shift ---------------------------

    def test_low_concentration_not_shifted(self):
        """If only 70% of notes are below threshold, don't shift (need 80%)."""
        # 7 low + 3 normal = 70% below → below 80% threshold
        low_notes = ["C3"] * 7   # MIDI 48
        normal_notes = ["C4"] * 3  # MIDI 60
        segs = self._make_segs(low_notes + normal_notes)
        result = correct_vocal_center(segs)
        midis = self._get_midis(result)
        # Median is 48, 70% below 55 → NOT enough, no shift
        self.assertEqual(midis, [48] * 7 + [60] * 3)

    def test_exactly_80_percent_does_not_trigger(self):
        """Exactly 80% concentration should NOT trigger (need >80%)."""
        # 8 low + 2 normal = 80% below → exactly at threshold, not exceeded
        low_notes = ["C3"] * 8   # MIDI 48
        normal_notes = ["C4"] * 2  # MIDI 60
        segs = self._make_segs(low_notes + normal_notes)
        result = correct_vocal_center(segs)
        midis = self._get_midis(result)
        # Median is 48, 80% below 55 → exactly at threshold, NO shift
        self.assertEqual(midis, [48] * 8 + [60] * 2)

    def test_above_80_percent_triggers_shift(self):
        """More than 80% concentration should trigger the shift."""
        # 9 low + 1 normal = 90% below → exceeds 80% threshold
        low_notes = ["C3"] * 9   # MIDI 48
        normal_notes = ["C4"] * 1  # MIDI 60
        segs = self._make_segs(low_notes + normal_notes)
        result = correct_vocal_center(segs)
        midis = self._get_midis(result)
        # Median is 48, 90% below 55 → triggers shift +12
        self.assertEqual(midis, [60] * 9 + [72] * 1)

    # -- preserves intervals --------------------------------------------------

    def test_shift_preserves_intervals(self):
        """Relative intervals between notes must be preserved after shift."""
        segs = self._make_segs(["C3", "E3", "G3", "C3", "E3"])
        midis_before = self._get_midis(segs)
        intervals_before = [
            midis_before[i + 1] - midis_before[i]
            for i in range(len(midis_before) - 1)
        ]

        result = correct_vocal_center(segs)
        midis_after = self._get_midis(result)
        intervals_after = [
            midis_after[i + 1] - midis_after[i]
            for i in range(len(midis_after) - 1)
        ]

        self.assertEqual(intervals_before, intervals_after)

    # -- custom thresholds ----------------------------------------------------

    def test_custom_thresholds(self):
        """Custom low/high thresholds should be respected."""
        # MIDI 60 notes, with custom high_threshold=58
        segs = self._make_segs(["C4", "D4", "C4", "D4", "C4"])
        # Median = 60, above custom high=58, all 5/5 > 58
        result = correct_vocal_center(segs, high_threshold=58)
        midis = self._get_midis(result)
        # Should shift down by 12
        self.assertEqual(midis, [48, 50, 48, 50, 48])

    # -- word and timing preserved --------------------------------------------

    def test_preserves_word_and_timing(self):
        """Shift should preserve word text and timing data."""
        seg = MidiSegment(note="C3", start=1.5, end=2.5, word="hello ")
        correct_vocal_center([seg])
        self.assertEqual(seg.word, "hello ")
        self.assertEqual(seg.start, 1.5)
        self.assertEqual(seg.end, 2.5)


class TestConfidenceWeightedMedianNote(unittest.TestCase):
    """Tests for confidence_weighted_median_note()."""

    def test_single_frequency(self):
        note = confidence_weighted_median_note([440.0], [1.0])
        self.assertEqual(note, "A4")

    def test_empty_raises(self):
        with self.assertRaises(ValueError):
            confidence_weighted_median_note([], [])

    def test_mismatched_lengths_raises(self):
        with self.assertRaises(ValueError):
            confidence_weighted_median_note([440.0, 880.0], [1.0])

    def test_zero_weights_raises(self):
        with self.assertRaises(ValueError):
            confidence_weighted_median_note([440.0], [0.0])

    def test_high_confidence_dominates(self):
        """A single high-confidence frame should dominate low-confidence noise."""
        freqs = [440.0, 220.0, 220.0, 220.0]
        weights = [0.95, 0.1, 0.1, 0.1]
        note = confidence_weighted_median_note(freqs, weights)
        # The high-weight A4 (440 Hz) should win
        self.assertEqual(note, "A4")


def _searchsorted_nearest(array, value):
    """The former find_nearest_index (np.searchsorted), to compare results with."""
    idx = int(np.searchsorted(array, value, side="left"))
    if idx > 0 and (idx == len(array) or abs(value - array[idx - 1]) < abs(value - array[idx])):
        return idx - 1
    return idx


class _CountingTimes:
    """A sequence of frame times that counts how many of them are read."""

    def __init__(self, times):
        self._times = times
        self.reads = 0

    def __len__(self):
        return len(self._times)

    def __getitem__(self, index):
        self.reads += 1
        return self._times[index]


class TestFindNearestIndex(unittest.TestCase):
    """find_nearest_index: same results as before, without copying the frame times."""

    def test_same_results_as_searchsorted(self):
        rng = np.random.default_rng(7)
        times = [i * 0.016 for i in range(500)]
        values = [-1.0, 0.0, 0.008, 0.016, 3.0, times[-1], times[-1] + 1.0]
        values += list(rng.uniform(-0.5, 9.0, 300))
        for value in values:
            self.assertEqual(find_nearest_index(times, value), _searchsorted_nearest(times, value), value)
        self.assertEqual(find_nearest_index([], 1.0), 0)

    def test_reads_only_a_few_frame_times(self):
        # Copying all frame times on every call made note creation quadratic
        # (minutes for a long recording)
        times = _CountingTimes([i * 0.016 for i in range(100_000)])
        self.assertEqual(find_nearest_index(times, 800.004), 50_000)
        self.assertLess(times.reads, 100)


class TestCreateMidiSegmentsFromTranscribedData(unittest.TestCase):
    def test_empty_transcription_gives_no_notes(self):
        pitched = PitchedData([0.0, 0.016], [440.0, 440.0], [0.9, 0.9])
        self.assertEqual(create_midi_segments_from_transcribed_data([], pitched), [])



class TestJoinHeldRepeats(unittest.TestCase):
    """A "~" on the pitch of the note before it, without a rest, joins that note."""

    def test_same_pitch_without_rest_joins(self):
        segs = [MidiSegment("C4", 0.0, 0.5, "mind"), MidiSegment("C4", 0.5, 0.9, "~ "),
                MidiSegment("D4", 1.0, 1.4, "now ")]
        out, joined = join_held_repeats(segs)
        self.assertEqual(joined, 1)
        self.assertEqual([(s.word, s.start, s.end) for s in out], [("mind ", 0.0, 0.9), ("now ", 1.0, 1.4)])

    def test_other_pitch_rest_or_type_stays(self):
        segs = [MidiSegment("C4", 0.0, 0.5, "a"), MidiSegment("D4", 0.5, 0.9, "~"),  # other pitch
                MidiSegment("D4", 1.2, 1.4, "~"),  # after a rest
                MidiSegment("D4", 1.4, 1.6, "~ ", "F"),  # freestyle
                MidiSegment("D4", 1.6, 1.8, "b ")]  # a syllable of its own
        out, joined = join_held_repeats(segs)
        self.assertEqual(joined, 0)
        self.assertEqual(len(out), 5)

    def test_a_chain_joins_into_one_note_with_its_line_break(self):
        segs = [MidiSegment("E4", 0.0, 0.3, "oh"), MidiSegment("E4", 0.32, 0.6, "~"),
                MidiSegment("E4", 0.62, 0.9, "~ ", line_break_after=True), MidiSegment("E4", 1.5, 1.8, "yes ")]
        out, joined = join_held_repeats(segs)
        self.assertEqual(joined, 2)
        self.assertEqual(out[0].word, "oh ")
        self.assertAlmostEqual(out[0].end, 0.9)
        self.assertTrue(out[0].line_break_after)
        self.assertEqual(out[1].word, "yes ")


class TestSurePitchKeepsOctave(unittest.TestCase):
    """Notes whose pitch two tracks agree on keep their octave in the octave passes."""

    @staticmethod
    def _phrase_high(sure):
        # a middle part around C4, then a phrase an octave above the song's middle (C5..E5)
        segs = [MidiSegment(librosa.midi_to_note(60 + k % 3), 0.5 * k, 0.5 * k + 0.4, "la ") for k in range(12)]
        high = [MidiSegment(librosa.midi_to_note(72 + k % 3), 6.0 + 0.5 * k, 6.4 + 0.5 * k, "la ") for k in range(3)]
        for s in high:
            s.pitch_locked = sure
            s.check_midi = int(librosa.note_to_midi(s.note)) if sure else None
        return segs + high

    def test_phrase_of_sure_notes_is_not_folded(self):
        segs = correct_octave_outliers(self._phrase_high(True), phrase_aware=True)
        self.assertEqual([int(librosa.note_to_midi(s.note)) for s in segs[-3:]], [72, 73, 74])

    def test_unconfirmed_phrase_is_moved_as_before(self):
        segs = correct_octave_outliers(self._phrase_high(False), phrase_aware=True)
        self.assertNotEqual([int(librosa.note_to_midi(s.note)) for s in segs[-3:]], [72, 73, 74])

    def test_a_check_pitch_in_another_octave_confirms_nothing(self):
        from src.modules.Midi.midi_creator import _sure_pitch
        seg = MidiSegment("C5", 0.0, 0.5, "la ")
        seg.pitch_locked, seg.check_midi = True, 60
        self.assertFalse(_sure_pitch(seg, 72))
        self.assertTrue(_sure_pitch(seg, 61))


class TestJoinAcrossLines(unittest.TestCase):

    def test_no_join_across_a_line_break(self):
        segs = [MidiSegment("C4", 0.0, 0.5, "mind", line_break_after=True), MidiSegment("C4", 0.5, 0.9, "~ ")]
        out, joined = join_held_repeats(segs)
        self.assertEqual(joined, 0)
        self.assertEqual(len(out), 2)
        self.assertTrue(out[0].line_break_after)


if __name__ == "__main__":
    unittest.main()
