"""Tests for enforce_octave_consistency (Viterbi per-note octave assignment)."""
import librosa

from src.modules.Midi.MidiSegment import MidiSegment
from src.modules.Midi.midi_creator import enforce_octave_consistency


def _segs(midis):
    return [MidiSegment(note=librosa.midi_to_note(m), start=i, end=i + 0.5, word="la")
            for i, m in enumerate(midis)]


def _midis(segs):
    return [int(librosa.note_to_midi(s.note)) for s in segs]


def test_single_spike_folded():
    out = enforce_octave_consistency(_segs([60, 60, 72, 60, 60]))
    assert _midis(out) == [60, 60, 60, 60, 60]


def test_short_run_folded():
    # a 2-note wrong-octave run costs 2*fidelity=4 to fold vs 8 boundary cost
    out = enforce_octave_consistency(_segs([60, 60, 48, 48, 60, 60]))
    assert _midis(out) == [60, 60, 60, 60, 60, 60]


def test_alternating_scatter_unified():
    # rapid octave alternation (the "extremely confusing" case) collapses
    out = enforce_octave_consistency(_segs([60, 48, 60, 48, 60, 48, 60]))
    vals = _midis(out)
    assert max(vals) - min(vals) == 0


def test_detected_octave_wins_a_tie():
    # a leap of a major sixth: moving the note an octave costs as much as its
    # two 9-semitone jumps, so it stays where it was detected
    line = [60, 60, 69, 60, 60]
    out = enforce_octave_consistency(_segs(line))
    assert _midis(out) == line


def test_long_genuine_octave_passage_kept():
    # >= 5-note octave passage: keeping (2 boundary jumps) is cheaper than
    # folding (fidelity per note) -> genuine chorus jumps survive
    line = [60, 60, 60, 72, 72, 72, 72, 72, 72, 60, 60, 60]
    out = enforce_octave_consistency(_segs(line))
    assert _midis(out) == line


def test_gradual_wide_range_untouched():
    # stepwise movement over a wide range has no jump beyond the hinge
    line = [55, 58, 62, 66, 69, 72, 69, 66, 62, 58, 55]
    out = enforce_octave_consistency(_segs(line))
    assert _midis(out) == line


def test_pitch_class_preserved():
    out = enforce_octave_consistency(_segs([69, 69, 84, 69, 69]))
    assert all(librosa.note_to_midi(s.note) % 12 in (9, 0) for s in out)
    # the spike (class C) may move octaves but never change class
    assert librosa.note_to_midi(out[2].note) % 12 == 0


def test_short_input_noop():
    out = enforce_octave_consistency(_segs([60, 72]))
    assert _midis(out) == [60, 72]


def test_malformed_note_skipped_not_crashing():
    # librosa raises ParameterError (NOT a ValueError subclass) for bad
    # note strings — the pass must treat such segments as unvoiced.
    segs = _segs([60, 60, 72, 60, 60])
    segs[1].note = "not-a-note"
    out = enforce_octave_consistency(segs)
    assert out[1].note == "not-a-note"  # untouched
    assert librosa.note_to_midi(out[2].note) == 60  # spike still folded


def _held(midis, rests=()):
    """Notes of half a second that follow each other without a rest, but for a rest of 0.2 s before
    the notes ``rests``."""
    segs, t = [], 0.0
    for i, m in enumerate(midis):
        t += 0.2 if i in rests else 0.0
        segs.append(MidiSegment(note=librosa.midi_to_note(m), start=t, end=t + 0.5, word="la"))
        t += 0.5
    return segs


# A long note that an earlier pass put an octave below where it was measured (84), and the notes
# that carry its tone on (82, 81), which stayed
HELD_MEASURED = [76, 76, 84, 82, 81, 79, 79]
HELD_NOTES = [76, 76, 72, 82, 81, 79, 79]


def test_a_held_tone_split_by_an_octave_stays_split_without_the_measured_pitches():
    # moving the note back costs as much as the jump it leaves: it stays where it is
    assert _midis(enforce_octave_consistency(_held(HELD_NOTES))) == HELD_NOTES


def test_the_notes_of_a_held_tone_get_the_same_octave():
    out = enforce_octave_consistency(_held(HELD_NOTES), measured=HELD_MEASURED)
    assert _midis(out) == HELD_MEASURED


def test_a_held_tone_moves_as_a_whole():
    # all three notes go down when that joins them to the notes around them
    measured = [60, 60, 84, 82, 81, 62, 62]
    notes = [60, 60, 72, 82, 81, 62, 62]
    out = enforce_octave_consistency(_held(notes), measured=measured)
    assert _midis(out) == [60, 60, 72, 70, 69, 62, 62]


def test_a_rest_ends_a_held_tone():
    out = enforce_octave_consistency(_held(HELD_NOTES, rests=(3,)), measured=HELD_MEASURED)
    assert _midis(out) == HELD_NOTES


def test_a_leap_is_no_held_tone():
    # measured a minor third apart: two tones, each keeps its own octave
    measured = [76, 76, 84, 81, 81, 79, 79]
    notes = [76, 76, 72, 81, 81, 79, 79]
    assert _midis(enforce_octave_consistency(_held(notes), measured=measured)) == notes


def test_measured_pitches_of_other_notes_are_ignored():
    out = enforce_octave_consistency(_held(HELD_NOTES), measured=HELD_MEASURED[:-1])
    assert _midis(out) == HELD_NOTES


def test_notes_that_are_where_they_were_measured_are_chosen_as_before():
    line = [60, 60, 72, 60, 60, 69, 60, 48, 48, 60]
    assert (_midis(enforce_octave_consistency(_held(line), measured=list(line)))
            == _midis(enforce_octave_consistency(_held(line))))


def test_segment_midis():
    from src.modules.Midi.midi_creator import segment_midis
    segs = _segs([60, 72])
    segs.append(MidiSegment(note="", start=3, end=3.5, word="la"))
    assert segment_midis(segs) == [60, 72, None]
