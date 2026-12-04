"""Reverse-scoring refinement — uses ultrastar-score's C++ ptAKF pitch
detection (the same algorithm as Vocaluxe/USDX) to identify notes that
would score poorly, then corrects them.

Pitch refinement:
    1. Write a temporary UltraStar TXT from the current midi_segments
    2. Score it against the vocal audio using ultrastar-score's ``score_song()``
    3. For notes with low ``hit_ratio``: move the pitch to the pitch class
       of the median of ``detected_tones`` from the ptAKF detector, in the
       note's own octave (a locked pitch only takes a correction that its
       second pitch track confirms)
    4. Convert back to note names on the MidiSegments

Timing refinement remains librosa-based (onset detection), since ptAKF
only provides pitch, not onset timing.

This ensures the refinement uses the *exact same* pitch detection and
tolerance logic that the games use, eliminating systematic bias from
Python pitch libraries like librosa/SwiftF0.
"""

from __future__ import annotations

import math
import os
import tempfile

import librosa
import numpy as np

from modules.Confidence import pipeline_numbers
from modules.Midi.MidiSegment import MidiSegment
from modules.Pitcher.pitched_data import PitchedData
from modules.Midi.midi_creator import find_nearest_index
from modules.console_colors import ULTRASINGER_HEAD, blue_highlighted

UNPITCHED_TYPES = ("F", "R", "G")  # freestyle and rap notes have no sung pitch to correct


def _ptakf_tone_to_midi(tone: int) -> int:
    """Convert ptAKF tone index to MIDI note number.

    ptAKF: tone 0 = C2 = MIDI 36.
    """
    return tone + 36


def _write_temp_ultrastar_txt(
    midi_segments: list[MidiSegment],
    bpm: float,
    gap_ms: float = 0.0,
) -> str:
    """Write a minimal UltraStar TXT file from midi_segments for scoring.

    Uses the same BPM conversion logic as the main ultrastar_writer to ensure
    beat alignment is identical to what the pipeline produces.

    Returns the path to the temporary file.
    """
    from modules.Ultrastar.coverter.ultrastar_converter import real_bpm_to_ultrastar_bpm
    from modules.Ultrastar.coverter.ultrastar_midi_converter import (
        convert_midi_note_to_ultrastar_note,
    )
    from modules.Ultrastar.ultrastar_writer import get_multiplier, note_beats

    # Match the BPM conversion from ultrastar_writer.create_ultrastar_txt_from_automation:
    # 1. real_bpm → ultrastar_bpm (÷4)
    # 2. get_multiplier on ultrastar_bpm
    # 3. ultrastar_bpm *= multiplier (stored in #BPM header)
    ultrastar_bpm = real_bpm_to_ultrastar_bpm(bpm)
    multiplier = get_multiplier(ultrastar_bpm)
    ultrastar_bpm_final = ultrastar_bpm * multiplier

    if gap_ms is not None and gap_ms != 0.0:
        gap_s = gap_ms / 1000.0
    else:
        gap_s = midi_segments[0].start if midi_segments else 0.0

    lines = []
    lines.append("#TITLE:_refine_temp")
    lines.append("#ARTIST:_refine_temp")
    lines.append(f"#BPM:{ultrastar_bpm_final}")
    lines.append(f"#GAP:{gap_s * 1000:.0f}")
    lines.append("#VERSION:1.2.0")
    lines.append("#MP3:_refine_temp.mp3")

    # Same beat grid as ultrastar_writer
    for seg, (start_beat, duration) in zip(midi_segments, note_beats(midi_segments, gap_s, bpm, multiplier)):
        pitch = convert_midi_note_to_ultrastar_note(seg)
        word = seg.word if seg.word else "~"
        # A freestyle note has no pitch to be compared with the singing: the
        # scorer leaves it out, so it is neither re-pitched nor part of the
        # score the GAP is searched with. A rap note has no pitch either, but
        # the games score its rhythm: it stays a rap note, so the GAP search
        # counts it as they do (golden ones count like the others here)
        note_type = seg.note_type if seg.note_type in ("F", "R") else "R" if seg.note_type == "G" else ":"
        lines.append(f"{note_type} {start_beat} {duration} {pitch} {word}")

    lines.append("E")

    fd, path = tempfile.mkstemp(suffix=".txt", prefix="usinger_refine_")
    with os.fdopen(fd, "w", encoding="utf-8") as f:
        f.write("\n".join(lines))

    return path


def _note_scores(
    midi_segments: list[MidiSegment],
    vocal_audio_path: str,
    bpm: float,
    pitch_frames: list[dict] | None,
) -> list | None:
    """Per-note scores of the notes against the audio (``Difficulty.HARD``),
    in note order, or ``None`` when they do not match the notes."""
    from ultrastar_score import score_song, Difficulty
    from ultrastar_score.parser import parse_ultrastar

    # Write temporary TXT for scoring
    tmp_txt = _write_temp_ultrastar_txt(midi_segments, bpm)
    try:
        song = parse_ultrastar(tmp_txt)
        if pitch_frames is not None:
            try:
                result = score_song(
                    song, vocal_audio_path, difficulty=Difficulty.HARD,
                    pitch_frames=pitch_frames,
                )
            except TypeError:
                # Installed ultrastar-score predates the pitch_frames
                # parameter — fall back to per-call analysis.
                result = score_song(song, vocal_audio_path, difficulty=Difficulty.HARD)
        else:
            result = score_song(song, vocal_audio_path, difficulty=Difficulty.HARD)
    finally:
        try:
            os.unlink(tmp_txt)
        except OSError:
            pass

    # Flatten all NoteScores to match midi_segments order
    all_note_scores = [
        ns for ls in result.line_scores for ns in ls.note_scores
    ]

    if len(all_note_scores) != len(midi_segments):
        print(
            f"{ULTRASINGER_HEAD} Warning: note count mismatch "
            f"(segments={len(midi_segments)}, scores={len(all_note_scores)}), "
            f"skipping pitch refinement"
        )
        return None
    return all_note_scores


def _corrected_note(seg: MidiSegment, ns, hit_ratio_threshold: float) -> str | None:
    """New note name for a poorly scoring note, else ``None``: the pitch class of the
    median detected tone, in the octave of the note (nearest note of that class)."""
    if ns.beats_total == 0:
        return None

    # Note already scores well — skip
    if ns.hit_ratio >= hit_ratio_threshold:
        return None

    # Get the ptAKF-detected tones for this note (excluding unvoiced = -1)
    voiced_tones = [t for t in ns.detected_tones if t >= 0]
    if not voiced_tones:
        return None

    # Median of detected tones (ptAKF tone index)
    median_tone = round(float(np.median(voiced_tones)))
    detected_midi = _ptakf_tone_to_midi(median_tone)

    try:
        current_midi = librosa.note_to_midi(seg.note)
    except (ValueError, TypeError):
        return None

    # Correct the pitch class only and keep the note's octave: the scoring
    # ignores octaves, and taking the detector's octave would bring back the
    # octave jumps that the octave passes removed
    new_midi = current_midi + ((detected_midi - current_midi + 6) % 12 - 6)
    return librosa.midi_to_note(new_midi) if new_midi != current_midi else None


def _correction_allowed(seg: MidiSegment, new_note: str) -> bool:
    """A locked pitch (see ``MidiSegment.pitch_locked``) only moves to the pitch class
    that the segment's second pitch track measured."""
    if not seg.pitch_locked:
        return True
    if seg.check_midi is None:
        return False
    return (librosa.note_to_midi(new_note) - seg.check_midi) % 12 == 0


def refine_pitch_with_uscore(
    midi_segments: list[MidiSegment],
    vocal_audio_path: str,
    bpm: float,
    hit_ratio_threshold: float = 0.4,
    pitch_frames: list[dict] | None = None,
    fallback_audio_path: str | None = None,
    fallback_pitch_frames: list[dict] | None = None,
) -> tuple[list[MidiSegment], int]:
    """Refine note pitches using ultrastar-score's C++ ptAKF detector.

    Scores the current notes against the vocal audio using the same
    algorithm as Vocaluxe/USDX.  Notes that score poorly (low hit_ratio)
    are corrected to the pitch class of the median ptAKF-detected tone;
    the note keeps its octave (the scoring ignores octaves).

    Always uses ``Difficulty.HARD`` (±1 semitone tolerance) for maximum
    correction precision — benchmarks showed this consistently produces
    the best results across all song types.

    Segments with a locked pitch (``MidiSegment.pitch_locked``) keep it unless
    the correction lands on the pitch class of their ``check_midi``.

    A corrected segment is marked (``MidiSegment.pitch_refined``), so that a
    later step that puts notes on the sung pitch does not move it back.

    Args:
        midi_segments: Notes to refine (modified in-place).
        vocal_audio_path: Path to vocal-only audio file.
        bpm: Song BPM for beat/time conversion.
        hit_ratio_threshold: Notes below this hit ratio are corrected.
        pitch_frames: Optional pre-computed ptAKF pitch frames (from
            ``ultrastar_score.detect_pitch_frames``) to reuse instead of
            re-analysing ``vocal_audio_path`` from scratch.
        fallback_audio_path: Optional second audio (e.g. the full vocal stem
            when ``vocal_audio_path`` is a separated lead vocal) for the notes
            in which the detector finds no tone in ``vocal_audio_path``.
        fallback_pitch_frames: Pre-computed ptAKF frames for
            ``fallback_audio_path``.

    Returns:
        Tuple of (midi_segments, number of corrections made).
    """
    all_note_scores = _note_scores(midi_segments, vocal_audio_path, bpm, pitch_frames)
    if all_note_scores is None:
        return midi_segments, 0

    # Stage corrections so segments stay unchanged if we crash mid-loop
    staged: list[tuple[int, str]] = []  # (index, new_note_name)
    unchecked: list[int] = []  # notes without any detected tone in the audio
    kept = 0  # corrections refused for locked pitches

    def stage(i: int, new_note: str | None) -> None:
        nonlocal kept
        if not new_note:
            return
        if _correction_allowed(midi_segments[i], new_note):
            staged.append((i, new_note))
        else:
            kept += 1

    for i, (seg, ns) in enumerate(
        zip(midi_segments, all_note_scores, strict=True)
    ):
        if seg.note_type in UNPITCHED_TYPES:
            continue  # no pitch to correct (freestyle and rap notes are charted without a sung pitch)
        if fallback_audio_path and ns.beats_total > 0 and not any(t >= 0 for t in ns.detected_tones):
            unchecked.append(i)
            continue
        stage(i, _corrected_note(seg, ns, hit_ratio_threshold))

    if unchecked:
        fallback_scores = _note_scores(midi_segments, fallback_audio_path, bpm, fallback_pitch_frames)
        if fallback_scores is not None:
            for i in unchecked:
                stage(i, _corrected_note(midi_segments[i], fallback_scores[i], hit_ratio_threshold))

    # Commit all corrections at once (transactional). A corrected note is marked:
    # its pitch is no longer the sung one but the one the games' detection hears
    for idx, new_note in staged:
        midi_segments[idx].note = new_note
        midi_segments[idx].pitch_refined = True

    if kept:
        print(f"{ULTRASINGER_HEAD} Pitch refinement kept {kept} well-tracked note pitches "
              f"(no second pitch track confirmed the correction)")
        pipeline_numbers.note(pipeline_numbers.PITCH_KEPT, kept)
    return midi_segments, len(staged)


def refine_timing(
    midi_segments: list[MidiSegment],
    onset_times: np.ndarray,
    pitched_data: PitchedData,
    timing_threshold_ms: float = 30.0,
    confidence_threshold: float = 0.4,
) -> tuple[list[MidiSegment], int]:
    """Refine note start/end times using detected audio onsets.

    For note starts: snaps to the nearest onset within the threshold.
    For note ends: looks for confidence drop-off near the note boundary.

    Args:
        midi_segments: Notes to refine (modified in-place).
        onset_times: Sorted array of onset times in seconds.
        pitched_data: For end-time refinement via confidence.
        timing_threshold_ms: Maximum snap distance in milliseconds.
        confidence_threshold: Minimum confidence for end-time detection.

    Returns:
        Tuple of (midi_segments, number of corrections made).
    """
    if not midi_segments:
        return midi_segments, 0

    threshold_s = timing_threshold_ms / 1000.0
    corrections = 0
    min_duration_s = 0.01  # 10ms minimum note duration

    prev_end = float("-inf")
    for i, seg in enumerate(midi_segments):
        # --- Start refinement: snap to nearest onset ---
        if len(onset_times) > 0:
            idx = np.searchsorted(onset_times, seg.start)

            candidates: list[float] = []
            if idx > 0:
                candidates.append(float(onset_times[idx - 1]))
            if idx < len(onset_times):
                candidates.append(float(onset_times[idx]))

            if candidates:
                nearest = min(candidates, key=lambda t: abs(t - seg.start))
                distance = abs(nearest - seg.start)

                if distance <= threshold_s:
                    # Don't overlap with previous note
                    candidate = max(nearest, prev_end)
                    # Re-check snap distance after prev_end enforcement
                    if (
                        abs(candidate - seg.start) <= threshold_s
                        and candidate < seg.end - min_duration_s
                    ):
                        if candidate != seg.start:
                            seg.start = candidate
                            corrections += 1

        # --- End refinement: detect confidence drop-off ---
        if len(pitched_data.times) == 0 or len(pitched_data.confidence) == 0:
            prev_end = seg.end
            continue

        # Look ahead up to threshold_s for confidence drop
        search_end_idx = find_nearest_index(
            pitched_data.times, seg.end + threshold_s
        )
        search_start_idx = find_nearest_index(
            pitched_data.times, seg.end - threshold_s
        )

        if search_start_idx <= search_end_idx:
            confs = pitched_data.confidence[search_start_idx:search_end_idx + 1]
            # Find first frame where confidence drops below threshold
            for j, conf in enumerate(confs):
                if conf < confidence_threshold:
                    drop_time = pitched_data.times[search_start_idx + j]
                    if abs(drop_time - seg.end) <= threshold_s:
                        # Clamp to next segment's start to prevent overlap
                        next_start = (
                            midi_segments[i + 1].start
                            if i + 1 < len(midi_segments)
                            else math.inf
                        )
                        new_end = min(drop_time, next_start)
                        if new_end > seg.start + min_duration_s:
                            if new_end != seg.end:
                                seg.end = new_end
                                corrections += 1
                    break

        prev_end = seg.end

    return midi_segments, corrections


def _score_with_gap_offset(
    midi_segments: list[MidiSegment],
    vocal_audio_path: str,
    bpm: float,
    base_gap_ms: float,
    offset_ms: float,
    score_song,
    parse_ultrastar,
    difficulty,
    pitch_frames: list[dict] | None = None,
) -> float:
    """Score a single GAP offset.  Returns total score or -1 on failure.

    ``pitch_frames`` (when given) are pre-computed ptAKF pitch frames for
    ``vocal_audio_path``.  The GAP sweep only shifts note *times* — the
    audio itself never changes between offsets — so the same frames are
    valid to reuse for every offset scored here.
    """
    gap_ms = base_gap_ms + offset_ms
    tmp_txt = _write_temp_ultrastar_txt(midi_segments, bpm, gap_ms=gap_ms)
    try:
        song = parse_ultrastar(tmp_txt)
        if pitch_frames is not None:
            try:
                result = score_song(
                    song, vocal_audio_path, difficulty=difficulty,
                    pitch_frames=pitch_frames,
                )
            except TypeError:
                result = score_song(song, vocal_audio_path, difficulty=difficulty)
        else:
            result = score_song(song, vocal_audio_path, difficulty=difficulty)
        return result.total
    except Exception:  # noqa: BLE001 — fail-open
        return -1.0
    finally:
        try:
            os.unlink(tmp_txt)
        except OSError:
            pass


def refine_gap_with_uscore(
    midi_segments: list[MidiSegment],
    vocal_audio_path: str,
    bpm: float,
    coarse_range_ms: float = 60.0,
    coarse_step_ms: float = 10.0,
    fine_range_ms: float = 10.0,
    fine_step_ms: float = 1.0,
    pitch_frames: list[dict] | None = None,
) -> tuple[list[MidiSegment], float]:
    """Find the optimal GAP offset that maximises the game score.

    Uses a two-stage search for 1 ms precision without excessive runs:

    1. **Coarse scan**: 10 ms steps over ±60 ms (13 runs)
    2. **Fine scan**: 1 ms steps over ±10 ms around the coarse winner (21 runs)

    Total: ~34 scoring runs for 1 ms accuracy.

    Benchmarks show UltraSinger notes start systematically ~25-35 ms too
    late.  This pass typically recovers +80-120 game points.

    Args:
        midi_segments: Notes to shift (modified in-place).
        vocal_audio_path: Path to vocal-only audio file.
        bpm: Song BPM for beat/time conversion.
        coarse_range_ms: Coarse search ±this many ms.
        coarse_step_ms: Coarse step size.
        fine_range_ms: Fine search ±this many ms around coarse best.
        fine_step_ms: Fine step size.
        pitch_frames: Optional pre-computed ptAKF pitch frames (from
            ``ultrastar_score.detect_pitch_frames``). The sweep only
            shifts note *times* between runs — the vocal audio never
            changes — so the same frames are reused for every one of the
            ~34 scoring calls instead of each re-analysing the audio.

    Returns:
        Tuple of (midi_segments, best offset in ms).  Offset is negative
        when notes were shifted earlier (the common case).
    """
    from ultrastar_score import score_song, Difficulty
    from ultrastar_score.parser import parse_ultrastar

    if not midi_segments:
        return midi_segments, 0.0

    # Current GAP derived from first segment (same as _write_temp_ultrastar_txt)
    base_gap_ms = midi_segments[0].start * 1000.0

    def _sweep(center_ms: float, range_ms: float, step_ms: float) -> float:
        """Sweep offsets and return the best one."""
        best_score = -1.0
        best_off = center_ms
        offsets = np.arange(
            center_ms - range_ms, center_ms + range_ms + step_ms, step_ms
        )
        for off in offsets:
            total = _score_with_gap_offset(
                midi_segments, vocal_audio_path, bpm, base_gap_ms,
                float(off), score_song, parse_ultrastar, Difficulty.HARD,
                pitch_frames=pitch_frames,
            )
            if total > best_score:
                best_score = total
                best_off = float(off)
        return best_off

    # Stage 1: coarse scan
    coarse_best = _sweep(0.0, coarse_range_ms, coarse_step_ms)

    # Stage 2: fine scan around coarse winner
    best_offset = _sweep(coarse_best, fine_range_ms, fine_step_ms)

    # Apply the offset: shift all segment start/end times.
    # Negative offset = GAP should be smaller = notes start earlier.
    if best_offset != 0.0:
        shift_s = best_offset / 1000.0
        for seg in midi_segments:
            seg.start += shift_s
            seg.end += shift_s

    return midi_segments, best_offset


def refine_notes(
    midi_segments: list[MidiSegment],
    pitched_data: PitchedData,
    vocal_audio_path: str,
    bpm: float,
    *,
    refine_pitch_enabled: bool = True,
    refine_timing_enabled: bool = True,
    refine_gap_enabled: bool | None = None,
    timing_threshold_ms: float = 30.0,
    hit_ratio_threshold: float = 0.4,
    pitch_frames: list[dict] | None = None,
    fallback_audio_path: str | None = None,
    fallback_pitch_frames: list[dict] | None = None,
    onset_audio_path: str | None = None,
) -> list[MidiSegment]:
    """Orchestrate all refinement passes on the note list.

    Pitch refinement uses ultrastar-score's C++ ptAKF detector (the same
    algorithm as Vocaluxe/USDX) to identify poorly-scoring notes, then
    corrects them based on what the game would actually detect.  Always
    uses hard difficulty (±1 semitone) for maximum correction precision.

    Timing refinement uses librosa onset detection (since ptAKF only
    provides pitch, not onset timing).

    Args:
        midi_segments: Notes to refine (modified in-place).
        pitched_data: SwiftF0 pitch contour (for timing refinement).
        vocal_audio_path: Path to vocal-only audio.
        bpm: Song BPM for beat/time conversion.
        refine_pitch_enabled: Whether to run pitch refinement.
        refine_timing_enabled: Whether to run timing refinement.
        refine_gap_enabled: Whether to run the GAP sweep (Phase 3). Also
            uses ultrastar-score, but is independent of pitch refinement —
            e.g. callers that skip Phase 1 because a later pass (ptAKF
            refit) will overwrite pitches anyway still want the GAP sweep
            to run. Defaults to ``refine_pitch_enabled`` when omitted,
            preserving the historical coupling for existing callers.
        hit_ratio_threshold: Notes below this hit ratio are pitch-corrected.
        pitch_frames: Optional pre-computed ptAKF pitch frames (from
            ``ultrastar_score.detect_pitch_frames``) for ``vocal_audio_path``.
            Reused across every ``score_song`` call in Phase 1 and Phase 3
            instead of each re-analysing the audio from scratch.
        fallback_audio_path / fallback_pitch_frames: Optional second audio
            for the pitch refinement of notes in which the detector finds no
            tone in ``vocal_audio_path`` (see ``refine_pitch_with_uscore``).
        onset_audio_path: Audio for the onset detection of the timing
            refinement; defaults to ``vocal_audio_path``.

    Returns:
        The refined midi_segments list.
    """
    if not midi_segments:
        return midi_segments

    if refine_gap_enabled is None:
        refine_gap_enabled = refine_pitch_enabled

    print(
        f"{ULTRASINGER_HEAD} Refining notes using game scoring engine "
        f"(pitch={blue_highlighted(str(refine_pitch_enabled))}, "
        f"timing={blue_highlighted(str(refine_timing_enabled))}, "
        f"GAP={blue_highlighted(str(refine_gap_enabled))})"
    )

    pitch_corrections = 0
    timing_corrections = 0

    # Phase 1: Pitch refinement via ultrastar-score (C++ ptAKF)
    if refine_pitch_enabled:
        try:
            midi_segments, pitch_corrections = refine_pitch_with_uscore(
                midi_segments,
                vocal_audio_path,
                bpm=bpm,
                hit_ratio_threshold=hit_ratio_threshold,
                pitch_frames=pitch_frames,
                fallback_audio_path=fallback_audio_path,
                fallback_pitch_frames=fallback_pitch_frames,
            )
        except (ImportError, OSError, ValueError, RuntimeError,
                AttributeError, KeyError, TypeError) as e:
            print(
                f"{ULTRASINGER_HEAD} Warning: uscore pitch refinement failed: {e}. "
                f"Skipping pitch refinement."
            )

    # Phase 2: Timing refinement (requires onset detection)
    if refine_timing_enabled:
        try:
            from modules.Audio.onset_correction import detect_vocal_onsets

            onset_times = detect_vocal_onsets(onset_audio_path or vocal_audio_path)
            midi_segments, timing_corrections = refine_timing(
                midi_segments,
                onset_times,
                pitched_data,
                timing_threshold_ms=timing_threshold_ms,
            )
        except (ImportError, OSError, ValueError, RuntimeError,
                AttributeError, KeyError, TypeError) as e:
            print(
                f"{ULTRASINGER_HEAD} Warning: onset/timing refinement failed: {e}. "
                f"Skipping timing refinement."
            )

    # Phase 3: GAP optimisation via uscore sweep
    gap_offset_ms = 0.0
    if refine_gap_enabled:
        try:
            midi_segments, gap_offset_ms = refine_gap_with_uscore(
                midi_segments,
                vocal_audio_path,
                bpm=bpm,
                pitch_frames=pitch_frames,
            )
        except (ImportError, OSError, ValueError, RuntimeError,
                AttributeError, KeyError, TypeError) as e:
            print(
                f"{ULTRASINGER_HEAD} Warning: GAP optimisation failed: {e}. "
                f"Skipping GAP refinement."
            )

    total = pitch_corrections + timing_corrections
    gap_info = f", GAP {blue_highlighted(f'{gap_offset_ms:+.0f}ms')}" if gap_offset_ms != 0.0 else ""
    print(
        f"{ULTRASINGER_HEAD} Refinement complete: "
        f"{blue_highlighted(str(pitch_corrections))} pitch, "
        f"{blue_highlighted(str(timing_corrections))} timing corrections "
        f"({blue_highlighted(str(total))} total{gap_info})"
    )
    pipeline_numbers.note(pipeline_numbers.PITCH_REFINED, pitch_corrections)

    return midi_segments
