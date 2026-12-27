"""A second opinion on the note pitches: the melody another model wrote down.

The segmentation model finds the notes of a chart better, the melody of
SheetSage2 has the charted pitch more often. So the notes stay, and each one
takes the pitch the melody has there. Measured on 100 songs with hand-made
charts, 80.4 % of the charted time was exactly on the pitch instead of 70.9 %,
and 83.3 % within one semitone of it instead of 82.0 %.
"""

from __future__ import annotations

from typing import NamedTuple

import librosa
import numpy as np

from modules.Midi.MidiSegment import MidiSegment
from modules.Midi.midi_creator import segment_midis

# At least this share of the note time must agree with the melody (within one semitone,
# in any octave): else the model probably followed something other than the singer.
MIN_FIT = 0.5
# The melody must cover this share of a note to judge it, looked at from a little before
# the note to a little after it
MIN_COVERED = 0.4
FRAMES_PER_S, MARGIN = 100, 5
PITCHED = (":", "*")


class SecondPitchResult(NamedTuple):
    fit: float      # share of the note time that agrees with the melody
    moved: int      # notes that got another pitch
    notes: int      # notes with a pitch

    def __str__(self) -> str:
        agrees = f"the melodies agree for {self.fit:.0%} of the note time"
        if self.fit < MIN_FIT:
            return f"not applied, {agrees} (needs {MIN_FIT:.0%})"
        return f"{self.moved} of {self.notes} notes moved, {agrees}"


def _nearest_octave(difference):
    """A pitch difference in semitones without its octaves, from -6 to 5."""
    return (difference + 6) % 12 - 6


def apply_second_pitch(segments: list[MidiSegment], measured: list[int | None],
                       melody: list[list[float]]) -> SecondPitchResult:
    """Give the notes the pitch of ``melody`` ([start s, end s, MIDI pitch]), in place.

    ``measured`` are the pitches the notes had before the pitch context step.
    The melody is compared with them, and where it confirms one, the note
    returns to it: the melody is the better judge of what the context step
    guessed from the neighbour notes. A note stays in its octave (from the
    pitch it has now, it moves by up to six semitones, to the nearest octave
    of the melody's pitch).
    Notes the melody says nothing about and notes without a pitch are not touched.
    """
    pitched = [(seg, midi) for seg, midi in zip(segments, measured, strict=True)
               if seg.note_type in PITCHED and midi is not None]
    ends = [seg.end for seg, _ in pitched] + [end for _, end, _ in melody]
    length = int(max(ends, default=0) * FRAMES_PER_S) + 1
    heard, charted = np.full(length, np.nan), np.full(length, np.nan)
    for start, end, pitch in melody:
        heard[int(start * FRAMES_PER_S):int(end * FRAMES_PER_S)] = pitch
    for seg, midi in pitched:
        charted[int(seg.start * FRAMES_PER_S):int(seg.end * FRAMES_PER_S)] = midi
    note_frames = np.count_nonzero(~np.isnan(charted))
    # (a comparison with NaN, where one of the two has no note, is False)
    fit = np.count_nonzero(np.abs(_nearest_octave(charted - heard)) <= 1) / max(note_frames, 1)
    if fit < MIN_FIT:
        return SecondPitchResult(fit, 0, len(pitched))
    moved = 0
    for (seg, _), now in zip(pitched, segment_midis([seg for seg, _ in pitched]), strict=True):
        start, end = int(seg.start * FRAMES_PER_S), int(seg.end * FRAMES_PER_S)
        there = heard[max(start - MARGIN, 0):end + MARGIN]
        there = there[~np.isnan(there)]
        if not len(there) or len(there) < MIN_COVERED * (end - start):
            continue
        pitches, frames = np.unique(there, return_counts=True)
        pitch = now + int(_nearest_octave(pitches[frames.argmax()] - now))
        if pitch != now:
            seg.note = librosa.midi_to_note(pitch, unicode=False)
            moved += 1
    return SecondPitchResult(fit, moved, len(pitched))
