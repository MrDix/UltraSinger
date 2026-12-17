"""Midi creator module"""

import bisect
import math
import os
import statistics

import librosa
import numpy as np
import pretty_midi
import unidecode

from modules.Confidence import pipeline_numbers
from modules.Midi.MidiSegment import MidiSegment
from modules.Speech_Recognition.TranscribedData import TranscribedData
from modules.console_colors import (
    ULTRASINGER_HEAD, blue_highlighted,
)
from modules.Ultrastar.ultrastar_txt import UltrastarTxtValue
from modules.Pitcher.pitched_data import PitchedData
from modules.Pitcher.pitched_data_helper import get_frequencies_with_high_confidence
from modules.Audio.key_detector import quantize_note_to_key

def create_midi_instrument(midi_segments: list[MidiSegment]) -> object:
    """Converts an Ultrastar data to a midi instrument"""

    print(f"{ULTRASINGER_HEAD} Creating midi instrument")

    instrument = pretty_midi.Instrument(program=0, name="Vocals")
    velocity = 100

    for i, midi_segment in enumerate(midi_segments):
        # Skip zero-duration or negative-duration notes (can happen after
        # refinement or quantization) — pretty_midi raises ValueError.
        if midi_segment.end <= midi_segment.start:
            continue
        note = pretty_midi.Note(velocity, librosa.note_to_midi(midi_segment.note), midi_segment.start, midi_segment.end)
        instrument.notes.append(note)

    return instrument

def sanitize_for_midi(text):
    """
    Sanitize text for MIDI compatibility.
    Uses unidecode to approximate characters to ASCII.
    """
    return unidecode.unidecode(text)

def __create_midi(instruments: list[object], bpm: float, midi_output: str, midi_segments: list[MidiSegment]) -> None:
    """Write instruments to midi file"""

    print(f"{ULTRASINGER_HEAD} Creating midi file -> {midi_output}")

    midi_data = pretty_midi.PrettyMIDI(initial_tempo=bpm)
    for i, midi_segment in enumerate(midi_segments):
        sanitized_word = sanitize_for_midi(midi_segment.word)
        midi_data.lyrics.append(pretty_midi.Lyric(text=sanitized_word, time=midi_segment.start))
    for instrument in instruments:
        midi_data.instruments.append(instrument)
    midi_data.write(midi_output)


class MidiCreator:
    """Docstring"""


def confidence_weighted_median_note(
    frequencies: list[float], weights: list[float]
) -> str:
    """Select a note using the confidence-weighted median of frequencies.

    Instead of converting frequencies to note names first and picking the
    mode (most common), this operates on raw Hz values so that the median
    is computed in a continuous space.  This avoids the problem where
    pitch jitter across note boundaries causes the mode to pick a rare
    outlier note.

    Args:
        frequencies: Detected frequencies in Hz (already confidence-filtered).
        weights: Confidence values corresponding to each frequency.

    Returns:
        Note name string (e.g. ``"C4"``).

    Raises:
        ValueError: If *frequencies* or *weights* are empty, have
            mismatched lengths, or all weights are zero.
    """
    if not frequencies or not weights:
        raise ValueError("frequencies and weights must be non-empty")
    if len(frequencies) != len(weights):
        raise ValueError(
            f"frequencies ({len(frequencies)}) and weights ({len(weights)}) "
            "must have the same length"
        )

    freqs = np.asarray(frequencies, dtype=float)
    wts = np.asarray(weights, dtype=float)

    total_weight = wts.sum()
    if total_weight == 0:
        raise ValueError("total weight must be > 0")

    # Sort by frequency
    order = np.argsort(freqs)
    sorted_freqs = freqs[order]
    sorted_wts = wts[order]

    # Weighted median: first cumulative weight index >= half total weight
    cumulative = np.cumsum(sorted_wts)
    half = total_weight / 2.0
    median_idx = int(np.searchsorted(cumulative, half))
    # Clamp to valid index range
    median_idx = min(median_idx, len(sorted_freqs) - 1)
    median_freq = sorted_freqs[median_idx]

    return librosa.hz_to_note(float(median_freq))


def find_nearest_index(array: list[float], value: float) -> int:
    """Nearest index in array (sorted ascending, like the frame times of a pitch track)"""
    # bisect searches the list as it is; np.searchsorted would first copy the
    # whole list into an array, on every call (quadratic over a song's notes)
    idx = bisect.bisect_left(array, value)
    if idx > 0 and (
        idx == len(array)
        or math.fabs(value - array[idx - 1]) < math.fabs(value - array[idx])
    ):
        return idx - 1

    return idx


def create_midi_notes_from_pitched_data(start_times: list[float], end_times: list[float], words: list[str],
                                         pitched_data: PitchedData, allowed_notes: set[str] = None) -> list[MidiSegment]:
    """Create midi notes from pitched data

    Args:
        start_times: List of start times
        end_times: List of end times
        words: List of words/syllables
        pitched_data: Pitched data containing frequencies and confidence
        allowed_notes: Optional set of allowed note names for key quantization

    Returns:
        List of MidiSegments
    """
    print(f"{ULTRASINGER_HEAD} Creating midi_segments")

    midi_segments = []

    for index, start_time in enumerate(start_times):
        end_time = end_times[index]
        word = str(words[index])

        midi_segment = create_midi_note_from_pitched_data(start_time, end_time, pitched_data, word, allowed_notes)
        midi_segments.append(midi_segment)

        # todo: Progress?
        # print(filename + " f: " + str(mean))
    return midi_segments


def create_midi_note_from_pitched_data(start_time: float, end_time: float, pitched_data: PitchedData, word: str,
                                        allowed_notes: set[str] = None) -> MidiSegment:
    """Create midi note from pitched data

    Args:
        start_time: Start time of the note
        end_time: End time of the note
        pitched_data: Pitched data containing frequencies and confidence
        word: The word/syllable for this note
        allowed_notes: Optional set of allowed note names (without octave) for key quantization

    Returns:
        One MidiSegment
    """

    start = find_nearest_index(pitched_data.times, start_time)
    end = find_nearest_index(pitched_data.times, end_time)

    if start == end:
        freqs = [pitched_data.frequencies[start]]
        confs = [pitched_data.confidence[start]]
    else:
        freqs = pitched_data.frequencies[start:end]
        confs = pitched_data.confidence[start:end]

    conf_f, conf_weights = get_frequencies_with_high_confidence(freqs, confs)

    if not conf_f or sum(conf_weights) == 0:
        # No valid frequencies found; fall back to a neutral middle note
        note = "C4"
    else:
        note = confidence_weighted_median_note(conf_f, conf_weights)

    if allowed_notes is not None:
        note = quantize_note_to_key(note, allowed_notes)

    return MidiSegment(note, start_time, end_time, word)


def create_midi_segments_from_transcribed_data(transcribed_data: list[TranscribedData], pitched_data: PitchedData,
                                                allowed_notes: set[str] = None) -> list[MidiSegment]:
    """Create MIDI segments from transcribed data

    Args:
        transcribed_data: List of transcribed data segments
        pitched_data: Pitched data containing frequencies and confidence
        allowed_notes: Optional set of allowed note names for key quantization

    Returns:
        List of MidiSegments (empty for an empty transcription)
    """
    start_times = []
    end_times = []
    words = []

    if transcribed_data:
        for i, midi_segment in enumerate(transcribed_data):
            start_times.append(midi_segment.start)
            end_times.append(midi_segment.end)
            words.append(midi_segment.word)
        midi_segments = create_midi_notes_from_pitched_data(start_times, end_times, words,
                                                            pitched_data, allowed_notes)

        # Transfer LRCLIB metadata (freestyle, linebreak) from TranscribedData
        if len(transcribed_data) != len(midi_segments):
            print(
                f"{ULTRASINGER_HEAD} Warning: TranscribedData ({len(transcribed_data)}) "
                f"and MidiSegments ({len(midi_segments)}) length mismatch during metadata transfer"
            )
        for i, td in enumerate(transcribed_data):
            if i < len(midi_segments):
                if td.is_freestyle:
                    midi_segments[i].note_type = "F"
                if td.line_break_after:
                    midi_segments[i].line_break_after = True

        return midi_segments
    return []


def create_repitched_midi_segments_from_ultrastar_txt(pitched_data: PitchedData, ultrastar_txt: UltrastarTxtValue) -> list[MidiSegment]:
    start_times = []
    end_times = []
    words = []

    for i, note_lines in enumerate(ultrastar_txt.UltrastarNoteLines):
        start_times.append(note_lines.startTime)
        end_times.append(note_lines.endTime)
        words.append(note_lines.word)
    midi_segments = create_midi_notes_from_pitched_data(start_times, end_times, words, pitched_data)
    return midi_segments


def correct_vocal_center(
    midi_segments: list[MidiSegment],
    low_threshold: int = 55,
    high_threshold: int = 79,
    concentration_pct: float = 0.80,
) -> list[MidiSegment]:
    """Safety-net octave correction for consistently wrong-octave detection.

    :func:`correct_global_octave` catches cases where the median falls
    *outside* the broad vocal range (MIDI 48-84).  However, when *all*
    detected pitches are consistently one octave too low (or too high),
    the median can land just inside that range, and
    :func:`correct_octave_outliers` cannot help either because there
    are no outliers to compare against.

    This function uses a **tighter** expected centre band (default
    MIDI 55-79, roughly G3-G5) and a concentration threshold.  If more
    than *concentration_pct* of all notes cluster below *low_threshold*
    (or above *high_threshold*), it shifts **all** notes by one octave
    toward the centre.

    Run this **after** both :func:`correct_global_octave` and
    :func:`correct_octave_outliers` as a final safety net.

    Args:
        midi_segments: List of MIDI segments with ``.note`` attributes.
        low_threshold: Notes below this are considered suspiciously low.
        high_threshold: Notes above this are considered suspiciously high.
        concentration_pct: Minimum fraction of notes that must be
            outside the threshold to trigger a shift (0.0-1.0).

    Returns:
        The same list, with notes shifted in-place when triggered.
    """
    if not midi_segments:
        return midi_segments

    midi_values: list[int] = []
    for seg in midi_segments:
        try:
            midi_values.append(librosa.note_to_midi(seg.note))
        except (ValueError, TypeError):
            pass

    if not midi_values:
        return midi_segments

    median_midi = float(np.median(midi_values))

    # Already in the expected centre band — nothing to do
    if low_threshold <= median_midi <= high_threshold:
        return midi_segments

    total = len(midi_values)

    # Check for suspiciously low concentration
    if median_midi < low_threshold:
        below = sum(1 for v in midi_values if v < low_threshold)
        if below / total > concentration_pct:
            shift = 12
            print(
                f"{ULTRASINGER_HEAD} Vocal-centre correction: "
                f"shifting all notes by {blue_highlighted('+12')} semitones "
                f"(median MIDI {median_midi:.0f}, "
                f"{below}/{total} notes below {low_threshold})"
            )
            for seg in midi_segments:
                try:
                    current = librosa.note_to_midi(seg.note)
                    seg.note = librosa.midi_to_note(current + shift)
                except (ValueError, TypeError):
                    pass
            return midi_segments

    # Check for suspiciously high concentration
    if median_midi > high_threshold:
        above = sum(1 for v in midi_values if v > high_threshold)
        if above / total > concentration_pct:
            shift = -12
            print(
                f"{ULTRASINGER_HEAD} Vocal-centre correction: "
                f"shifting all notes by {blue_highlighted('-12')} semitones "
                f"(median MIDI {median_midi:.0f}, "
                f"{above}/{total} notes above {high_threshold})"
            )
            for seg in midi_segments:
                try:
                    current = librosa.note_to_midi(seg.note)
                    seg.note = librosa.midi_to_note(current + shift)
                except (ValueError, TypeError):
                    pass
            return midi_segments

    return midi_segments


def apply_octave_shift(
    midi_segments: list[MidiSegment],
    octaves: int,
) -> list[MidiSegment]:
    """Shift all notes by a fixed number of octaves.

    This is a manual override for cases where automatic octave correction
    fails (e.g. when the pitch detector consistently detects the wrong
    octave but the median still falls in the expected vocal range).

    Args:
        midi_segments: List of MIDI segments with ``.note`` attributes.
        octaves: Number of octaves to shift (positive = up, negative = down).

    Returns:
        The same list, with notes shifted in-place.
    """
    if not midi_segments or octaves == 0:
        return midi_segments

    shift = octaves * 12

    print(
        f"{ULTRASINGER_HEAD} Manual octave shift: "
        f"shifting all notes by {blue_highlighted(f'{octaves:+d}')} octave(s) "
        f"({shift:+d} semitones)"
    )

    for seg in midi_segments:
        try:
            current = librosa.note_to_midi(seg.note)
            new_midi = current + shift
            if 0 <= new_midi <= 127:
                seg.note = librosa.midi_to_note(new_midi)
        except (ValueError, TypeError):
            print(f"{ULTRASINGER_HEAD} Skipping invalid note in octave shift: {seg.note!r}")

    return midi_segments


def correct_global_octave(
    midi_segments: list[MidiSegment],
    low: int = 48,
    high: int = 84,
) -> list[MidiSegment]:
    """Shift all notes by whole octaves so the median lies in the vocal range.

    Pitch detectors sometimes lock onto a sub-harmonic (e.g. half the
    fundamental frequency), pushing *every* note into an implausibly low
    register.  :func:`correct_octave_outliers` only fixes *local*
    outliers relative to their neighbours and cannot detect such a
    *global* shift.

    This function computes the median MIDI value of the entire song.
    If that median falls outside the expected vocal range
    (default ``48``-``84``, i.e. C3-C6), it shifts **all** notes by
    the smallest multiple of 12 semitones needed to bring the median
    inside the range.

    Args:
        midi_segments: List of MIDI segments with ``.note`` attributes.
        low: Lower bound of the expected vocal MIDI range (inclusive).
        high: Upper bound of the expected vocal MIDI range (inclusive).

    Returns:
        The same list, with notes corrected in-place.
    """
    if not midi_segments:
        return midi_segments

    midi_values = []
    for seg in midi_segments:
        try:
            midi_values.append(librosa.note_to_midi(seg.note))
        except (ValueError, TypeError):
            pass

    if not midi_values:
        return midi_segments

    median_midi = float(np.median(midi_values))

    # Already in range — nothing to do
    if low <= median_midi <= high:
        return midi_segments

    # Find the smallest octave shift that brings the median into range
    if median_midi < low:
        shift = int(np.ceil((low - median_midi) / 12)) * 12
    else:
        shift = -int(np.ceil((median_midi - high) / 12)) * 12

    print(
        f"{ULTRASINGER_HEAD} Global octave correction: "
        f"shifting all notes by {blue_highlighted(f'{shift:+d}')} semitones "
        f"(median was MIDI {median_midi:.0f}, target range {low}-{high})"
    )

    for seg in midi_segments:
        try:
            current = librosa.note_to_midi(seg.note)
            seg.note = librosa.midi_to_note(current + shift)
        except (ValueError, TypeError):
            pass

    return midi_segments


def snap_isolated_octave_spikes(
    midi_segments: list[MidiSegment],
    min_gap: float = 11.0,
    max_residual: float = 2.0,
    neighbour_tol: float = 3.0,
    passes: int = 3,
) -> list[MidiSegment]:
    """Fold isolated single-note octave spikes back onto the melody line.

    A pitch tracker occasionally lifts or drops ONE note by ~an octave while
    its immediate neighbours stay put — a jarring jump to sing and read. This
    removes only those clear, isolated spikes: a note that is a local extremum
    (above OR below *both* nearest voiced neighbours), sits in a stable context
    (the two neighbours agree within ``neighbour_tol`` semitones), and is at
    least ``min_gap`` semitones from them, is shifted by whole octaves to within
    ``max_residual`` of the local line. Pitch class is preserved, and genuine
    melodic movement, legitimate leaps and wide-range songs are left untouched
    (validated on 8 reference songs: zero regressed, isolated spikes removed).

    Octave is scoring-irrelevant (the ptAKF scorer folds octaves), so this is a
    display/singability polish. It does NOT fix whole-section octave errors
    (where a long passage is consistently an octave off).
    """
    if len(midi_segments) < 3:
        return midi_segments

    midis: list[int | None] = []
    for seg in midi_segments:
        try:
            midis.append(int(librosa.note_to_midi(seg.note)))
        except (ValueError, KeyError, librosa.ParameterError):
            midis.append(None)

    n = len(midis)
    moved = 0
    for _ in range(max(1, passes)):
        changed = False
        for i in range(n):
            m = midis[i]
            if m is None:
                continue
            prev = next((midis[j] for j in range(i - 1, -1, -1)
                         if midis[j] is not None), None)
            nxt = next((midis[j] for j in range(i + 1, n)
                        if midis[j] is not None), None)
            if prev is None or nxt is None:
                continue
            # stable context: both neighbours must agree on the local line
            if abs(prev - nxt) > neighbour_tol:
                continue
            # isolated extremum: the note sticks out above or below both
            if not ((prev < m and nxt < m) or (prev > m and nxt > m)):
                continue
            local = (prev + nxt) / 2.0
            if abs(m - local) < min_gap:
                continue
            best = m + round((local - m) / 12.0) * 12
            if best != m and abs(best - local) <= max_residual:
                midis[i] = int(best)
                changed = True
                moved += 1
        if not changed:
            break

    if moved:
        for i, seg in enumerate(midi_segments):
            if midis[i] is not None:
                seg.note = librosa.midi_to_note(midis[i])
        print(f"{ULTRASINGER_HEAD} Snapped {moved} isolated octave "
              f"spike{'s' if moved != 1 else ''} onto the melody")
    return midi_segments


# Notes whose pitch two tracks agree on (see _sure_pitch) keep their octave
# where the singing says so: phase 1 of correct_octave_outliers leaves them
# where they are, phase 2 leaves a phrase alone when at least
# SURE_PITCH_PHRASE_SHARE of its notes are such notes (None: it does not look
# at them), and an octave move costs SURE_PITCH_WEIGHT times as much in
# enforce_octave_consistency. On the benchmark (100 songs) the notes in the
# octave of the reference rose from 93.9 % to 94.8 % (53 songs up, 15 down;
# worst -5.2, a phrase that both tracks hear an octave from where the
# reference writes it, next -2.2); jumps of 10 semitones or more went from
# 0.7 % to 1.4 % of the neighbouring notes (the references: 1.1 %).
SURE_PITCH_KEEP_PHASE1 = True
SURE_PITCH_PHRASE_SHARE: float | None = 0.75
SURE_PITCH_WEIGHT = 3.0


def _sure_pitch(seg: MidiSegment, midi: int | None) -> bool:
    """Whether two tracks agree on the pitch ``midi`` of the note: its own pitch
    track held confident pitch in most of it (``pitch_locked``) and the second
    track measured it within a semitone, in the same octave (``check_midi``)."""
    return (midi is not None and getattr(seg, "pitch_locked", False) and seg.note_type not in ("F", "R")
            and seg.check_midi is not None and abs(seg.check_midi - midi) <= 1)


# A held tone (see enforce_octave_consistency): notes that follow each other
# with a rest of at most HELD_MAX_REST_S, measured at most HELD_MAX_STEP
# semitones apart. On the benchmark (100 songs) 36 such pairs of notes in 21
# songs ended up an octave apart, and none with the notes of a held tone
# moved together; the notes in the octave of the reference went from 94.88 %
# to 94.93 % (10 songs up, 4 down). Keeping every note less than two octaves
# from where it was measured as well cost 0.16 points of them (9 up, 20
# down): the passes before are mostly right when they move a note that far.
HELD_MAX_REST_S = 0.05
HELD_MAX_STEP = 2


def segment_midis(midi_segments: list[MidiSegment]) -> list[int | None]:
    """The MIDI pitch of each note (None: it has none)."""
    midis: list[int | None] = []
    for seg in midi_segments:
        try:
            midis.append(int(librosa.note_to_midi(seg.note)))
        except (ValueError, KeyError, librosa.ParameterError):
            midis.append(None)
    return midis


def enforce_octave_consistency(
    midi_segments: list[MidiSegment],
    fidelity_weight: float = 2.0,
    jump_hinge: float = 8.0,
    measured: list[int | None] | None = None,
) -> list[MidiSegment]:
    """Choose each note's octave so the melody line is consistent to sing.

    Pitch trackers scatter occasional notes (and short runs) into the wrong
    octave — measured against professional reference charts, generated charts
    had ~10x as many adjacent jumps of >= 10 semitones (507 vs 47 over 8
    songs), which is extremely confusing to sing. This pass keeps every
    note's pitch CLASS and picks the octave (-1/0/+1 relative to detection)
    per note via dynamic programming, minimizing:

      * smoothness — only the part of an adjacent jump beyond ``jump_hinge``
        semitones costs, so normal melodic movement is free, and
      * fidelity — each note pays ``fidelity_weight`` per octave moved away
        from what the tracker detected.

    A note whose move costs exactly as much as keeping it stays in the
    octave it was detected in.

    The balance makes the pass self-limiting: folding a short 1-3 note
    octave error is cheaper than paying its two ~12-semitone boundary
    jumps, while a genuine octave passage of >= ~5 notes is cheaper to KEEP
    than to fold — so legitimate octave jumps and wide-range songs survive
    (validated on 8 reference songs: jumps 507 -> 61 at reference level,
    octave-sensitive pitch agreement unchanged within 1pp). Octave is
    scoring-irrelevant (the ptAKF scorer folds octaves), so the game score
    is unaffected.

    With ``measured`` (the pitch of each note as it was measured, before
    the octave passes moved single notes and phrases; the same notes in the
    same order), a held tone keeps one octave: notes that follow each other
    without a rest and were measured at most ``HELD_MAX_STEP`` semitones
    apart are one tone or a step within it, and all get the same move from
    where they were measured. The passes before choose the octave note by
    note and phrase by phrase, and left a long note an octave below the
    short ones that carry its tone on.
    """
    idx = [i for i, seg in enumerate(midi_segments)]
    midis = segment_midis(midi_segments)
    voiced = [i for i in idx if midis[i] is not None]
    if len(voiced) < 3:
        return midi_segments
    weight = [fidelity_weight * (SURE_PITCH_WEIGHT if _sure_pitch(midi_segments[i], midis[i]) else 1.0)
              for i in voiced]
    # Octaves each note was moved before, and whether it holds on the tone of the note before it
    moved_before = [0] * len(voiced)
    held = [False] * len(voiced)
    if measured is not None and len(measured) == len(midi_segments):
        for t, i in enumerate(voiced):
            if measured[i] is None or (midis[i] - measured[i]) % 12:
                continue
            moved_before[t] = (midis[i] - measured[i]) // 12
            j = voiced[t - 1] if t else None
            held[t] = (j is not None and j == i - 1 and measured[j] is not None
                       and (midis[j] - measured[j]) % 12 == 0
                       and abs(measured[i] - measured[j]) <= HELD_MAX_STEP
                       and midi_segments[i].start - midi_segments[j].end <= HELD_MAX_REST_S)

    octave_ks = (0, -1, 1)  # the detected octave first, so it wins ties
    inf = float("inf")
    prev_cost = {k: weight[0] * abs(k) for k in octave_ks}
    backptr: list[dict[int, int]] = []
    for t in range(1, len(voiced)):
        m_prev = midis[voiced[t - 1]]
        m_cur = midis[voiced[t]]
        # A held tone: only the moves that put both notes as far from where
        # they were measured (when the passes before left them more than two
        # octaves apart there is none, and the notes are free)
        same = held[t] and any(moved_before[t] + k == moved_before[t - 1] + pk and prev_cost[pk] < inf
                               for k in octave_ks for pk in octave_ks)
        cur_cost: dict[int, float] = {}
        cur_back: dict[int, int] = {}
        for k in octave_ks:
            cand = m_cur + 12 * k
            best_c, best_pk = inf, 0
            for pk in octave_ks:
                if same and moved_before[t] + k != moved_before[t - 1] + pk:
                    continue
                jump = abs(cand - (m_prev + 12 * pk))
                c = prev_cost[pk] + max(0.0, jump - jump_hinge)
                if c < best_c:
                    best_c, best_pk = c, pk
            cur_cost[k] = best_c + weight[t] * abs(k)
            cur_back[k] = best_pk
        prev_cost = cur_cost
        backptr.append(cur_back)

    k_end = min(prev_cost, key=prev_cost.get)
    choices = [k_end]
    for t in range(len(backptr) - 1, -1, -1):
        choices.append(backptr[t][choices[-1]])
    choices.reverse()

    moved = 0
    for t, i in enumerate(voiced):
        if choices[t] != 0:
            midi_segments[i].note = librosa.midi_to_note(
                midis[i] + 12 * choices[t])
            moved += 1
    if moved:
        print(f"{ULTRASINGER_HEAD} Octave consistency: moved {moved} "
              f"note{'s' if moved != 1 else ''} onto the melody line")
        pipeline_numbers.note(pipeline_numbers.OCTAVE_CONSISTENCY, moved)
    return midi_segments


# A phrase for phase 2 of correct_octave_outliers (the rest limit also ends a
# part in its phrase-aware phase 1): notes joined by steps of at most this many
# semitones, without a rest longer than this many seconds.
_PHRASE_MAX_STEP = 6
_PHRASE_MAX_REST_S = 1.0
# A note that is a phrase of its own moves in phase 2 only when the jump that
# the move turns into a step is at least this many semitones: a smaller one is
# a leap of the melody (a sixth up to a high note and back)
_SINGLE_NOTE_MIN_JUMP = 10
# Phase 1 of correct_octave_outliers takes the octave candidate closest to the
# song's median, unless that one lies more than this many semitones from the
# neighbours: then the one closest to the neighbours (a note read two octaves
# high in a high phrase goes down one octave, not two)
_OUTLIER_MAX_NEIGHBOUR_DIST = 7


def _fold_phrases_toward_median(midi_segments: list[MidiSegment]) -> int:
    """Phase 2 of ``correct_octave_outliers``.

    Moves a phrase whose median is an octave or more from the song's median
    by whole octaves toward it, all its notes together, when the move joins
    it to a note right before or after it (one without a rest in between is
    then at most a phrase step away).  A jump into or out of the phrase that
    the move turns into such a step marks a tracker error, also one smaller
    than an octave (a fifth up into a phrase the tracker read an octave too
    high): requiring an octave-size jump there kept more misread phrases,
    and on 100 benchmark songs the worst song lost 8 instead of 3 points of
    octave agreement with the reference charts.  For a phrase of a single
    note, the jump must be at least ``_SINGLE_NOTE_MIN_JUMP`` semitones: a
    high note a sixth above the notes around it is a leap the singer makes,
    and on the benchmark a smaller limit moved more such notes that the
    reference charts keep than it fixed.  A part sung an octave higher or
    lower after a rest keeps its octave.  The phrases are taken in order, so
    the note before a phrase counts where an earlier move put it.  Applies only
    when most notes lie near the song's median. Returns the number of notes
    moved.
    """
    midis: list[int | None] = []
    for seg in midi_segments:
        try:
            midis.append(int(librosa.note_to_midi(seg.note)))
        except (ValueError, KeyError, librosa.ParameterError):
            midis.append(None)
    valid = [v for v in midis if v is not None]
    if len(valid) < 3:
        return 0
    global_median = float(np.median(valid))
    if sum(1 for v in valid if abs(v - global_median) <= 6) / len(valid) <= 0.5:
        return 0

    def joined(a: int, b: int, shift_a: int = 0, shift_b: int = 0) -> bool:
        """Whether the notes a and b = a + 1, moved by the shifts, are in one phrase."""
        return (0 <= a and b < len(midi_segments) and midis[a] is not None and midis[b] is not None
                and abs(midis[b] + shift_b - midis[a] - shift_a) <= _PHRASE_MAX_STEP
                and midi_segments[b].start - midi_segments[a].end <= _PHRASE_MAX_REST_S)

    moved = 0
    i = 0
    while i < len(midi_segments):
        if midis[i] is None:
            i += 1
            continue
        j = i
        while joined(j, j + 1):
            j += 1
        phrase_median = float(np.median(midis[i:j + 1]))
        sure_share = (sum(_sure_pitch(midi_segments[k], midis[k]) for k in range(i, j + 1)) / (j + 1 - i)
                      if SURE_PITCH_PHRASE_SHARE is not None else 0.0)
        if abs(phrase_median - global_median) >= 12 and (
                SURE_PITCH_PHRASE_SHARE is None or sure_share < SURE_PITCH_PHRASE_SHARE):
            # Of the shifts that bring the phrase within an octave of the
            # median, the closest one that joins it to a note next to it: the
            # note before as moved so far, the note after as detected.  A
            # single note needs a jump of at least _SINGLE_NOTE_MIN_JUMP there
            min_jump = _SINGLE_NOTE_MIN_JUMP if i == j else 0
            shifts = [k for k in (-12, 12, -24, 24)
                      if abs(phrase_median + k - global_median) <= 11
                      and ((joined(i - 1, i, shift_b=k) and abs(midis[i] - midis[i - 1]) >= min_jump)
                           or (joined(j, j + 1, shift_a=k) and abs(midis[j + 1] - midis[j]) >= min_jump))]
            if shifts:
                shift = min(shifts, key=lambda k: abs(phrase_median + k - global_median))
                for k in range(i, j + 1):
                    midis[k] += shift
                    midi_segments[k].note = librosa.midi_to_note(midis[k])
                moved += j + 1 - i
        i = j + 1
    return moved


def correct_octave_outliers(
    midi_segments: list[MidiSegment],
    window: int = 5,
    passes: int = 2,
    *,
    phrase_aware: bool = False,
) -> list[MidiSegment]:
    """Correct octave outliers by comparing each note to its neighbours.

    Pitch detectors occasionally jump a note into the wrong octave
    (e.g. C2 instead of C4).  This post-processing step shifts any note
    that is more than 11 semitones away from the local median back to the
    closest octave.

    The correction operates in two phases:

    **Phase 1 — Local passes:**  Multiple passes compare each note to
    the median of its *window* neighbours.  Notes more than 11 semitones
    away are shifted by whole octaves toward the local median.  When
    several candidates are equally valid, the one closest to the *global*
    median wins, unless it lies more than 7 semitones from the neighbours:
    then the one closest to them (D6 among notes around A#4 becomes D5, not
    D4).  Multiple passes help because corrections from earlier
    passes update neighbour values for later passes.

    **Phase 2 — Global consensus:**  After local passes, some clusters
    may remain uncorrected because the local neighbourhood was dominated
    by wrong-octave notes (contaminated median).  When the majority of
    notes agree on a particular octave region (> 50 % of notes near the
    global median), this phase moves whole phrases instead of single
    notes: notes joined by steps of at most 6 semitones (without a rest of
    more than a second) move together, and only when the median of the
    phrase is an octave or more from the global median and the move joins
    the phrase to a note right before or after it.  A run that descends
    step by step into the low end of a wide-range song is kept, and so is
    a high note in a phrase near the middle of the song (a head-voice note
    in a song sung mostly low), while a phrase the tracker read an octave
    off — entered or left by a jump that the move turns into a step — is
    still moved.  A single note needs a jump of at least 10 semitones there,
    so a high note reached by a sixth and left again keeps its octave.

    Args:
        midi_segments: List of MIDI segments with ``.note`` attributes.
        window: Number of neighbours on each side to consider.
        passes: Number of local correction passes (default 2).  Use
            ``1`` for the legacy single-pass behaviour.
        phrase_aware: For notes from the segmentation model, whose pitches
            come straight from the vocal.  In phase 1, only notes up to the
            next rest of more than a second count as neighbours, and of
            several octave candidates the one closest to them wins (the
            global median only breaks exact ties).

    Returns:
        The same list, with outlier notes corrected in-place.
    """
    if len(midi_segments) < 3:
        return midi_segments

    print(f"{ULTRASINGER_HEAD} Correcting octave outliers ({passes} pass{'es' if passes != 1 else ''})")

    # Phrase-aware: neighbours only up to the next rest, as a part sung after a
    # rest may be in another octave
    part = [0] * len(midi_segments)
    for k in range(1, len(midi_segments)):
        rest = midi_segments[k].start - midi_segments[k - 1].end
        part[k] = part[k - 1] + (1 if phrase_aware and rest > _PHRASE_MAX_REST_S else 0)

    # ── Phase 1: Local outlier correction ────────────────────────────
    for _pass_num in range(passes):
        # Rebuild MIDI values from current notes at the start of each pass
        midi_values: list[int | None] = []
        for seg in midi_segments:
            try:
                midi_values.append(librosa.note_to_midi(seg.note))
            except (ValueError, KeyError, librosa.ParameterError):
                midi_values.append(None)

        # Compute global median once per pass as tie-breaker reference
        valid_values = [v for v in midi_values if v is not None]
        if not valid_values:
            break
        global_median = float(np.median(valid_values))

        # Collect all corrections first, then apply them after the scan.
        # This prevents earlier corrections from leaking into the
        # neighbourhood of later notes within the same pass.
        pending_updates: list[tuple[int, int]] = []

        for i, seg in enumerate(midi_segments):
            if midi_values[i] is None:
                continue
            if SURE_PITCH_KEEP_PHASE1 and _sure_pitch(seg, midi_values[i]):
                continue

            # Collect valid neighbour MIDI values
            lo = max(0, i - window)
            hi = min(len(midi_segments), i + window + 1)
            neighbours = [
                midi_values[j]
                for j in range(lo, hi)
                if j != i and midi_values[j] is not None and part[j] == part[i]
            ]

            if not neighbours:
                continue

            median_neighbour = float(np.median(neighbours))
            current = midi_values[i]

            # Check if note is an outlier (> 11 semitones from local median)
            if abs(current - median_neighbour) <= 11:
                continue

            # Generate all octave-shifted candidates within 11 ST of local median
            candidates = []
            shifted = current
            # Shift down
            while shifted > median_neighbour - 12:
                if abs(shifted - median_neighbour) <= 11:
                    candidates.append(shifted)
                shifted -= 12
            # Shift up from original
            shifted = current + 12
            while shifted < median_neighbour + 12:
                if abs(shifted - median_neighbour) <= 11:
                    candidates.append(shifted)
                shifted += 12

            if not candidates:
                # Fallback: simple shift toward local median
                shifted = current
                while abs(shifted - median_neighbour) > 11:
                    if shifted > median_neighbour:
                        shifted -= 12
                    else:
                        shifted += 12
                candidates = [shifted]

            if phrase_aware:
                # Closest to the neighbours; the global median only breaks ties
                best = min(candidates, key=lambda x: (abs(x - median_neighbour), abs(x - global_median)))
            else:
                # Pick candidate closest to global median (tie-breaker), unless
                # it is far from the neighbours
                best = min(candidates, key=lambda x: abs(x - global_median))
                if abs(best - median_neighbour) > _OUTLIER_MAX_NEIGHBOUR_DIST:
                    best = min(candidates, key=lambda x: (abs(x - median_neighbour), abs(x - global_median)))

            if best != midi_values[i]:
                pending_updates.append((i, best))

        # Apply all corrections from this pass at once
        for i, best in pending_updates:
            midi_segments[i].note = librosa.midi_to_note(best)

        if not pending_updates:
            # No changes this pass — further passes won't help
            break

    moved = _fold_phrases_toward_median(midi_segments)
    if moved:
        print(f"{ULTRASINGER_HEAD} Global consensus: moved "
              f"{blue_highlighted(str(moved))} note{'s' if moved != 1 else ''} "
              f"of phrases an octave off")
        pipeline_numbers.note(pipeline_numbers.GLOBAL_CONSENSUS, moved)
    return midi_segments


# A "~" note that starts less than this after the note before it (no rest
# between them) and repeats its pitch is joined to it (join_held_repeats)
_HELD_REPEAT_MAX_REST_S = 0.1


def join_held_repeats(midi_segments: list[MidiSegment]) -> tuple[list[MidiSegment], int]:
    """Join each "~" note that repeats the pitch of the note before it, with no
    rest between them, to that note.

    A "~" holds the syllable before it on; on the same pitch without a rest it
    only cuts one sung tone in two. Hand-made charts write a "~" there for 1 %
    of their "~" notes, generated charts for a quarter (100 songs). Only notes
    of the same type are joined (normal with normal, golden with golden), and
    not across a line break; the joined note ends where the "~" ended, and
    takes over its word end and line break. Returns the notes and the number
    of notes joined away.
    """
    out: list[MidiSegment] = []
    joined = 0
    for seg in midi_segments:
        before = out[-1] if out else None
        if (before is not None and seg.word.strip() == "~" and seg.note_type in (":", "*")
                and seg.note_type == before.note_type and seg.note == before.note
                and not before.line_break_after
                and seg.start - before.end < _HELD_REPEAT_MAX_REST_S):
            before.end = max(before.end, seg.end)
            if seg.word.endswith(" ") and not before.word.endswith(" "):
                before.word += " "
            before.line_break_after = seg.line_break_after
            joined += 1
            continue
        out.append(seg)
    if joined:
        print(f"{ULTRASINGER_HEAD} Joined {blue_highlighted(str(joined))} \"~\" "
              f"note{'s' if joined != 1 else ''} to the note before on the same pitch")
    return out, joined


def create_midi_file(
        real_bpm: float,
        song_output: str,
        midi_segments: list[MidiSegment],
        basename_without_ext: str,
) -> None:
    """Create midi file"""
    print(f"{ULTRASINGER_HEAD} Creating Midi with {blue_highlighted('pretty_midi')}")

    voice_instrument = [
        create_midi_instrument(midi_segments)
    ]

    midi_output = os.path.join(song_output, f"{basename_without_ext}.mid")
    __create_midi(voice_instrument, real_bpm, midi_output, midi_segments)
