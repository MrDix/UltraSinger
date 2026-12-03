"""Numbers the conversion knows about its own work, kept for the chart confidence.

The steps of a conversion tell the user what they did ("412 of 420 words
aligned", "kept 37 well-tracked note pitches", ...). The chart confidence
estimator uses the same numbers as features. A step notes them here, next to
the line it prints and under the same condition, so the estimator sees
exactly what the log shows without reading the log.

A number that is noted again replaces the one noted before (as the last line
of its kind in a log would); a step that prints nothing notes nothing.
Noting never fails and never changes what a step does.
"""

from __future__ import annotations

# name -> the numbers of the step's line, in the order of the line
_numbers: dict[str, tuple] = {}

REFERENCE_ALIGNMENT = "reference_alignment"    # (words aligned, words of the lyrics)
SYNCED_LYRICS_FOUND = "synced_lyrics_found"    # ()
SYNCED_LYRICS_CHECK = "synced_lyrics_check"    # (lines confirmed, lines)
LYRICS_ALIGNMENT = "lyrics_alignment"          # (lines at their time, lines)
WORDS_TRIMMED = "words_trimmed"                # (words trimmed to voiced regions,)
MODEL_SEGMENTATION = "model_segmentation"      # (notes, freestyle notes, notes with a well-tracked pitch, syllables)
PITCH_REFINED = "pitch_refined"                # (pitch corrections of the refinement,)
PITCH_KEPT = "pitch_kept"                      # (well-tracked pitches the refinement kept,)
GLOBAL_CONSENSUS = "global_consensus"          # (notes of phrases moved an octave,)
OCTAVE_CONSISTENCY = "octave_consistency"      # (notes moved onto the melody line,)
GAME_SCORE = "game_score"                      # (easy %, medium %, hard %)
LEAD_VOCAL_USED = "lead_vocal_used"            # (% of the singing the lead stem keeps,)
LEAD_VOCAL_UNUSED = "lead_vocal_unused"        # (% of the singing the lead stem keeps,)
LANGUAGE_DETECTED = "language_detected"        # (language code, % confidence)
HEARD_WORD_STARTS = "heard_word_starts"        # (words started where they were heard,)
UNPITCHED_NOTES = "unpitched_notes"            # (notes sung without a pitch, notes)
TRANSCRIBED_AGAIN = "transcribed_again"        # (sung parts without words transcribed once more,)
PHONEME_WORD_STARTS = "phoneme_word_starts"    # (words started where their sounds begin,)


def reset() -> None:
    """Forget the numbers of the conversion before (called when one starts)."""
    _numbers.clear()


def note(name: str, *values) -> None:
    """Keep the numbers of one line of the conversion's output."""
    try:
        _numbers[name] = tuple(values)
    except Exception:  # noqa: BLE001 - a step must never fail because of its bookkeeping
        pass


def percent(share: float) -> float:
    """A share as the whole percent a line shows it as (``f"{share:.0%}"``)."""
    try:
        return float(f"{share * 100:.0f}")
    except (TypeError, ValueError):
        return float("nan")


def snapshot() -> dict[str, tuple]:
    """The numbers noted so far."""
    return dict(_numbers)
