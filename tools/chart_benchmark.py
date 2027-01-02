"""Chart benchmark: measure generated charts against hand-made reference charts.

The game score (``tools/regression_benchmark.py``) only tells how well a
singer hits a chart. It cannot tell a good chart from a bad one: a chart
that slavishly traces the vocal stem scores just as high as a carefully
charted one, while being much harder to read and sing. This tool instead
compares UltraSinger's output with an existing, hand-made UltraStar chart of
the same song, so pipeline changes can be judged without anyone singing.

Workflow (all data lives in a WORKDIR outside this repository)::

    # 1. pick a reproducible sample of songs from your UltraStar library
    python tools/chart_benchmark.py sample D:/Songs D:/bench --count 100

    # 2. convert every sampled song with the current pipeline
    python tools/chart_benchmark.py convert D:/bench --label baseline

    # 3. measure the generated charts against the reference charts
    python tools/chart_benchmark.py evaluate D:/bench --label baseline --plots

    # 4. after a code change: convert + evaluate under a new label, then compare
    python tools/chart_benchmark.py compare D:/bench baseline my-change

A library song qualifies when its folder holds exactly one solo UltraStar
TXT (no duets) with enough pitched notes and the audio (or video) file it
references. Inputs are copied into the WORKDIR first, so the reference TXT
next to the original audio can never leak into the conversion.

Reference charts are only as good as their timing. ``evaluate`` therefore
fits the reference to the sung pitch of the separated vocal (searching a
time offset) and flags songs whose reference does not follow the vocal well
(``ref_fit_pct`` below ``--min-ref-fit``); those are left out of the
summary. Song IDs in all reports are anonymous (``song_001`` ...); the
mapping to real folders is only kept in ``WORKDIR/songs.json``.

Some charts carry a second voice appended after the end of the song (a duet
flattened into one track: the notes go on for about another song length
after the audio ends). ``evaluate`` folds such a part back onto the song by
fitting its own offset to the sung pitch and then accepts a generated note
that matches either voice. A part that does not fit the vocal well enough is
dropped, as notes after the end of the audio cannot be measured.

The WORKDIR contains file names of your library and copies of your audio.
Never check it into git.

Metrics (per song; the summary reports the median over reliable songs):

``chart_agreement_pct`` (primary)
    Share of the reference's pitched note time on which the generated chart
    also has a note within +-1 semitone (octave folded, like the games on
    Medium). Equivalent to "a singer who sings the generated chart perfectly
    scores this on the reference chart". Generated notes where the reference
    has none do not lower it - see the precision below.
``chart_precision_pct`` / ``chart_f1_pct``
    Share of the generated pitched note time that agrees with the reference
    (within +-1 semitone, folded): what a singer who sings the reference
    perfectly scores on the generated chart, as the games divide by the
    chart's own note time. Notes that run past the reference notes or chart
    backing vocals lower the precision but not the agreement. The F1 is the
    harmonic mean of agreement and precision.
``onset_hit_50_pct`` / ``onset_hit_100_pct``
    Reference note onsets with a generated onset within 50 / 100 ms.
``onset_precision_100_pct``
    Generated onsets with a reference onset within 100 ms (low = notes
    that do not exist in the reference, e.g. over-segmentation).
``note_count_ratio`` / ``median_note_ms`` / ``short_notes_pct``
    Generated note profile (ratio 1.0 = same number of notes as the
    reference; short = under 150 ms).
``pitch_agree_pct``
    Where both charts have a note: pitch within +-1 semitone, folded.
``pitch_exact_pct``
    The same without tolerance: the same pitch class (what the hardest game
    level asks of a singer).
``octave_agree_pct``
    Where the pitch agrees (folded): share in the same octave as the
    reference once the generated chart is moved by the whole number of
    octaves that fits best (a frame that agrees with several voices fits
    the octave of each of them). The score ignores octaves, but the games
    draw them: a low value means notes that jump between octaves on screen.
``ref_coverage_pct`` / ``extra_time_pct``
    Reference note time covered by any generated note / generated note
    time where the reference has no pitched note (backing vocals, ad-libs).
``freestyle_charted_pct``
    Reference freestyle/rap time that the generated chart covers with
    pitched notes (spoken passages charted as melody).
``oracle_pitch_pct``
    Pitch accuracy the pitch tracker would reach with the reference's note
    boundaries (median of confident frames per reference note). Shows how
    much is lost in segmentation rather than in pitch detection.
``vocal_hits_ref_pct`` / ``vocal_hits_gen_pct``
    Share of confident sung frames inside notes that hit the reference /
    generated chart (+-1 semitone, folded).

Lyrics are compared word by word, so different hyphenation does not count as
an error; case, accents, apostrophes and punctuation are ignored:

``lyrics_agreement_pct``
    Share of the reference's sung time (notes with text) on which the
    generated chart sings the same word: the text is under the right notes.
``lyrics_agree_pct``
    The same, counted only where both charts have a note (placement without
    the time the generated chart leaves out).
``lyrics_words_found_pct``
    Reference words that occur in the generated lyrics, in order.
``word_start_100_pct`` / ``word_start_250_pct``
    Found words whose generated start lies within 100 / 250 ms of the
    reference start.

How a word is spread over its notes is compared too. A syllable note is a
note with a text of its own, not a "~" continuation:

``syllable_notes_pct``
    Found words that the reference writes on two or more syllable notes
    ("ba" "by") and the generated chart writes on as many: its syllables
    are on notes of their own, not "baby" "~".
``syllable_extra_pct``
    Found words that the reference writes on one syllable note and the
    generated chart on several: a word cut where it is sung as one.

Lines are the notes between two ``-`` line breaks. Repeats and the style
numbers use the reference's first voice only: not a duet's second voice
(``P2``) nor a voice appended after the song (a line that runs into it is
cut where it starts). Line starts of every voice count:

``repeat_consistency_gen_pct`` / ``repeat_consistency_ref_pct`` / ``repeat_groups_ref``
    Hand-made charts chart a repeated line (a chorus) the same way each time.
    Lines with at least three words are grouped by their text (joined and
    normalized like the lyrics, within the line; by each chart's own text); a text that occurs at least
    twice is a group. Each pair of occurrences gets a similarity of 0..100
    (``line_pattern_similarity``: the lines laid onto each other at one of
    their first three notes, notes paired by their start within 100 ms, then
    same length and same pitch up to one transposition); a group scores the
    mean over its pairs, the song the mean over its groups (None without a
    group). ``repeat_groups_ref`` counts the reference's groups.
``notes_per_word_gen`` / ``notes_per_word_ref``
    Notes (pitched and freestyle) per lyric word, both counted on the same
    lines.
``line_count_ratio`` / ``median_line_ms_gen`` / ``median_line_ms_ref``
    Generated / reference lines, and the median line length (first note
    start to last note end). With ``note_count_ratio`` and
    ``median_note_ms`` these tell a chart done differently (other line or
    note lengths) from one done wrong.
``line_start_250_pct`` / ``line_start_500_pct``
    Reference line starts (first note) with a generated line start within
    250 / 500 ms (any reference voice).
``line_start_precision_500_pct``
    Generated line starts with a reference line start within 500 ms.
"""

from __future__ import annotations

import argparse
import json
import os
import random
import re
import shlex
import shutil
import statistics
import subprocess
import sys
import time
import unicodedata
from dataclasses import dataclass, replace
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from compare_ultrastar import (  # noqa: E402
    _beat_to_ms, _pitch_to_midi, absolute_chart_text, parse_ultrastar, read_chart_text,
)

REPO = Path(__file__).resolve().parents[1]

FRAME_MS = 10
CONFIDENCE = 0.7
MIN_PITCHED_NOTES = 100
OFFSET_SEARCH_MS = 1200
OFFSET_STEP_MS = 10
SHORT_NOTE_MS = 150
WORD_TIME_SCALE_MS = 3000.0  # matching repeated words: prefer occurrences this close in time
# A chart continues after the song when at least this share of its pitched
# note time (and this many pitched notes) starts after the end of the audio.
APPENDED_MIN_SHARE = 0.1
APPENDED_MIN_NOTES = 20
APPENDED_SEARCH_MARGIN_MS = 10000
DEFAULT_TIMEOUT_S = 3600
# Repeated lines (see repeat_consistency): lines with at least this many words whose
# text occurs more than once. Notes of two occurrences pair when their starts (and
# lengths) differ by at most this many ms - one fixed tolerance for every chart, as
# the beat length differs widely between charts - with the occurrences laid onto
# each other at one of their first few notes.
REPEAT_MIN_WORDS = 3
REPEAT_TOLERANCE_MS = 100.0
REPEAT_ANCHOR_NOTES = 3
MAX_INPUT_STEM = 100

AUDIO_EXTENSIONS = {".mp3", ".ogg", ".m4a", ".wav", ".flac", ".opus", ".aac"}
VIDEO_EXTENSIONS = {".mp4", ".avi", ".mkv", ".webm", ".mov", ".mpg", ".mpeg", ".m4v", ".divx"}

PITCHED_TYPES = {":", "*"}
FREESTYLE_TYPES = {"F", "R", "G"}

PRIMARY_METRIC = "chart_agreement_pct"
SUMMARY_METRICS = [
    "chart_agreement_pct", "chart_precision_pct", "chart_f1_pct",
    "onset_hit_50_pct", "onset_hit_100_pct", "onset_precision_100_pct",
    "note_count_ratio", "median_note_ms", "short_notes_pct", "pitch_agree_pct", "pitch_exact_pct",
    "octave_agree_pct",
    "ref_coverage_pct", "extra_time_pct", "freestyle_charted_pct", "oracle_pitch_pct",
    "vocal_hits_ref_pct", "vocal_hits_gen_pct",
    "lyrics_agreement_pct", "lyrics_agree_pct", "lyrics_words_found_pct",
    "word_start_100_pct", "word_start_250_pct", "syllable_notes_pct", "syllable_extra_pct",
    "line_first_early_500_pct",
    "repeat_consistency_gen_pct", "repeat_consistency_ref_pct", "repeat_groups_ref",
    "notes_per_word_gen", "notes_per_word_ref", "line_count_ratio", "median_line_ms_gen", "median_line_ms_ref",
    "line_start_250_pct", "line_start_500_pct", "line_start_precision_500_pct",
    "tilde_pct_gen", "tilde_pct_ref", "tilde_same_pitch_pct_gen", "tilde_same_pitch_pct_ref",
    "tilde_after_rest_pct_gen", "tilde_after_rest_pct_ref", "tilde_line_start_pct_gen", "tilde_line_start_pct_ref",
    "jumps_10_pct_gen", "jumps_10_pct_ref",
]


# ---------------------------------------------------------------------------
# Notes and frame grids
# ---------------------------------------------------------------------------

@dataclass
class ChartNote:
    start_ms: float
    end_ms: float
    midi: int
    kind: str
    word: str = ""
    voice: int = 0  # > 0: an extra voice of the reference (see split_appended_voice)

    @property
    def pitched(self) -> bool:
        return self.kind in PITCHED_TYPES

    @property
    def freestyle(self) -> bool:
        return self.kind in FREESTYLE_TYPES


def load_chart(path: str | Path, shift_ms: float = 0.0) -> list[ChartNote]:
    """Parse an UltraStar TXT into notes with absolute times (ms) and MIDI pitch."""
    parsed = parse_ultrastar(path)
    return [ChartNote(n.start_ms + shift_ms, n.end_ms + shift_ms, n.midi, n.note_type, n.word.strip())
            for n in parsed.notes]


def shift_notes(notes: list[ChartNote], shift_ms: float) -> list[ChartNote]:
    return [ChartNote(n.start_ms + shift_ms, n.end_ms + shift_ms, n.midi, n.kind, n.word, n.voice)
            for n in notes]


def fold(diff):
    """Fold a semitone difference into [-6, 6) the way the games ignore octaves."""
    return (np.asarray(diff) + 6) % 12 - 6


def frame_grid(notes: list[ChartNote], n_frames: int, kinds: set[str] = PITCHED_TYPES) -> np.ndarray:
    """Per-frame MIDI pitch of the notes of the given kinds (NaN = no note)."""
    grid = np.full(n_frames, np.nan)
    for n in notes:
        if n.kind not in kinds:
            continue
        a = max(int(n.start_ms // FRAME_MS), 0)
        b = min(max(int(n.end_ms // FRAME_MS), 0), n_frames)
        if b > a:
            grid[a:b] = n.midi
    return grid


@dataclass
class SungPitch:
    """Confident pitch frames of the separated vocal (seconds, MIDI)."""
    times: np.ndarray
    midi: np.ndarray
    duration_s: float | None = None  # length of the analysed audio, if known

    @classmethod
    def from_pitch_json(cls, path: str | Path, confidence: float = CONFIDENCE) -> "SungPitch":
        data = json.loads(Path(path).read_text(encoding="utf-8"))
        t = np.asarray(data["times"], dtype=float)
        f = np.asarray(data["frequencies"], dtype=float)
        c = np.asarray(data["confidence"], dtype=float)
        keep = (c >= confidence) & (f > 40.0)
        duration = float(t[-1]) if len(t) else None  # the pitch track covers the whole audio
        return cls(t[keep], 69.0 + 12.0 * np.log2(f[keep] / 440.0), duration)

    def frame_indices(self) -> np.ndarray:
        return (self.times * 1000.0 // FRAME_MS).astype(int)


def _grid_at(grid: np.ndarray, idx: np.ndarray) -> np.ndarray:
    out = np.full(len(idx), np.nan)
    ok = (idx >= 0) & (idx < len(grid))
    out[ok] = grid[idx[ok]]
    return out


def hit_rate(grid: np.ndarray | list[np.ndarray], sung: SungPitch) -> float | None:
    """Share of sung frames inside notes that are within +-1 semitone (folded).

    With several grids (voices), a frame inside any voice's note counts and
    hits when it matches any of them.
    """
    grids = grid if isinstance(grid, list) else [grid]
    idx = sung.frame_indices()
    inside = np.zeros(len(idx), bool)
    hit = np.zeros(len(idx), bool)
    for g in grids:
        target = _grid_at(g, idx)
        m = ~np.isnan(target)
        inside |= m
        hit[m] |= np.abs(fold(sung.midi[m] - target[m])) <= 1
    if not inside.any():
        return None
    return float(np.mean(hit[inside]))


def fit_reference_offset(ref: list[ChartNote], sung: SungPitch,
                         search_ms: int = OFFSET_SEARCH_MS,
                         step_ms: int = OFFSET_STEP_MS,
                         center_ms: int = 0) -> tuple[float, float]:
    """Find the time shift that lays the reference notes best onto the sung pitch.

    Only the reference and the vocal are used, never the generated chart, so
    the fit cannot favour the chart under test. Shifts within
    ``center_ms +- search_ms`` are tried. Returns ``(offset_ms, fit)`` where
    ``fit`` is the hit rate of the sung pitch on the shifted reference.
    """
    idx = sung.frame_indices()
    end = max((n.end_ms for n in ref), default=0.0) + max(center_ms, 0) + search_ms + 1000
    n_frames = int(end // FRAME_MS) + 1
    best = (0.0, -1.0, 0.0)  # (offset, weighted score, fit)
    for shift in range(center_ms - search_ms, center_ms + search_ms + 1, step_ms):
        target = _grid_at(frame_grid(shift_notes(ref, shift), n_frames), idx)
        m = ~np.isnan(target)
        if m.sum() < 50:
            continue
        fit = float(np.mean(np.abs(fold(sung.midi[m] - target[m])) <= 1))
        score = fit * m.sum()  # prefer shifts that also cover more sung frames
        if score > best[1]:
            best = (float(shift), score, fit)
    return best[0], best[2]


def split_appended_voice(notes: list[ChartNote],
                         duration_ms: float | None) -> tuple[list[ChartNote], list[ChartNote]]:
    """Split off a second voice that a chart appends after the end of the song.

    A duet flattened into one track sometimes lists the second voice after
    the first one, so its notes start after the end of the audio. Returns
    ``(song, appended)``; ``appended`` is empty unless the notes starting
    after ``duration_ms`` make up a real part of the chart.
    """
    if not duration_ms:
        return notes, []
    late = [n for n in notes if n.start_ms >= duration_ms]
    late_pitched = [n for n in late if n.pitched]
    total = sum(n.end_ms - n.start_ms for n in notes if n.pitched)
    late_time = sum(n.end_ms - n.start_ms for n in late_pitched)
    if len(late_pitched) < APPENDED_MIN_NOTES or total <= 0 or late_time < APPENDED_MIN_SHARE * total:
        return notes, []
    return [n for n in notes if n.start_ms < duration_ms], late


def fit_appended_offset(part: list[ChartNote], sung: SungPitch, duration_ms: float) -> tuple[float, float]:
    """Offset that lays an appended voice onto the song (coarse search over the
    whole song, then the usual fine search). Returns ``(offset_ms, fit)``."""
    first = min(n.start_ms for n in part)
    last = max(n.end_ms for n in part)
    lo = int(-first - APPENDED_SEARCH_MARGIN_MS)
    hi = int(duration_ms - last + APPENDED_SEARCH_MARGIN_MS)
    hi = max(hi, lo)
    center = (lo + hi) // 2
    coarse, _ = fit_reference_offset(part, sung, search_ms=(hi - lo) // 2 + 50, step_ms=50, center_ms=center)
    return fit_reference_offset(part, sung, search_ms=60, step_ms=OFFSET_STEP_MS, center_ms=int(coarse))


# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------

def _pct(x: float | None) -> float | None:
    return None if x is None else round(100.0 * x, 1)


def _f1(recall: float | None, precision: float | None) -> float | None:
    """Harmonic mean of agreement (recall) and precision."""
    if recall is None or precision is None:
        return None
    return 0.0 if recall + precision == 0 else 2 * recall * precision / (recall + precision)


def _onset_hits(onsets: np.ndarray, others: np.ndarray, tol_ms: float) -> float | None:
    if len(onsets) == 0:
        return None
    if len(others) == 0:
        return 0.0
    others = np.sort(others)
    pos = np.searchsorted(others, onsets)
    left = np.abs(onsets - others[np.clip(pos - 1, 0, len(others) - 1)])
    right = np.abs(others[np.clip(pos, 0, len(others) - 1)] - onsets)
    return float(np.mean(np.minimum(left, right) <= tol_ms))


def oracle_pitch(ref: list[ChartNote], sung: SungPitch) -> float | None:
    """Pitch accuracy with the reference's own note boundaries."""
    hits = []
    for n in ref:
        if not n.pitched:
            continue
        sel = (sung.times * 1000 >= n.start_ms) & (sung.times * 1000 <= n.end_ms)
        if sel.sum() < 2:
            continue
        hits.append(abs(float(fold(np.round(np.median(sung.midi[sel])) - n.midi))) <= 1)
    return float(np.mean(hits)) if hits else None


def _octave_agreement(agree_at: np.ndarray, voice_octaves: list[np.ndarray]) -> float | None:
    """Share of agreeing frames in the octave that most of them share with the reference.

    ``voice_octaves`` holds, per reference voice, the whole octaves between the
    generated note and that voice where they agree (NaN elsewhere). A frame that
    agrees with several voices fits the octave of each of them.
    """
    agreeing = int(agree_at.sum())
    if agreeing == 0:
        return None
    offsets = np.unique(np.concatenate([o[~np.isnan(o)] for o in voice_octaves]))
    fits = max(int(np.logical_or.reduce([o == k for o in voice_octaves]).sum()) for k in offsets)
    return fits / agreeing


def voice_grids(notes: list[ChartNote], n_frames: int, kinds: set[str] = PITCHED_TYPES) -> list[np.ndarray]:
    """One frame grid per voice of the chart (see ``frame_grid``)."""
    voices = sorted({n.voice for n in notes}) or [0]
    return [frame_grid([n for n in notes if n.voice == v], n_frames, kinds) for v in voices]


def chart_metrics(ref: list[ChartNote], gen: list[ChartNote], sung: SungPitch | None = None) -> dict:
    """Compare a generated chart with a (time-aligned) reference chart.

    A reference with several voices (``ChartNote.voice``) counts a frame as
    charted when any voice has a note there, and a generated note agrees when
    it matches any of them.
    """
    end = max([n.end_ms for n in ref + gen] or [0.0]) + 1000
    n_frames = int(end // FRAME_MS) + 1
    r_grids = voice_grids(ref, n_frames)
    g = frame_grid(gen, n_frames)
    g_on = ~np.isnan(g)
    r_on = np.zeros(n_frames, bool)
    agree_at = np.zeros(n_frames, bool)
    exact_at = np.zeros(n_frames, bool)  # same pitch class as a voice (no tolerance)
    voice_octaves = []  # per voice: whole octaves from it where it agrees (NaN elsewhere)
    for r in r_grids:
        on = ~np.isnan(r) & g_on
        r_on |= ~np.isnan(r)
        hit = np.zeros(n_frames, bool)
        hit[on] = np.abs(fold(g[on] - r[on])) <= 1
        exact_at[on] |= fold(g[on] - r[on]) == 0
        octaves = np.full(n_frames, np.nan)
        octaves[hit] = np.round((g[hit] - r[hit]) / 12.0)
        voice_octaves.append(octaves)
        agree_at |= hit
    r_free = np.zeros(n_frames, bool)
    for r in voice_grids(ref, n_frames, FREESTYLE_TYPES):
        r_free |= ~np.isnan(r)
    both = r_on & g_on
    agree = agree_at[both]
    recall = agree.sum() / r_on.sum() if r_on.any() else None
    precision = agree.sum() / g_on.sum() if g_on.any() else None

    ref_p = [n for n in ref if n.pitched]
    gen_p = [n for n in gen if n.pitched]
    ref_on = np.array([n.start_ms for n in ref_p])
    gen_on = np.array([n.start_ms for n in gen_p])
    gen_dur = [n.end_ms - n.start_ms for n in gen_p]

    m = {
        "ref_notes": len(ref_p),
        "gen_notes": len(gen_p),
        "chart_agreement_pct": _pct(recall),
        "chart_precision_pct": _pct(precision),
        "chart_f1_pct": _pct(_f1(recall, precision)),
        "onset_hit_50_pct": _pct(_onset_hits(ref_on, gen_on, 50)),
        "onset_hit_100_pct": _pct(_onset_hits(ref_on, gen_on, 100)),
        "onset_precision_100_pct": _pct(_onset_hits(gen_on, ref_on, 100)),
        "note_count_ratio": round(len(gen_p) / len(ref_p), 2) if ref_p else None,
        "median_note_ms": round(float(np.median(gen_dur))) if gen_dur else None,
        "short_notes_pct": _pct(float(np.mean(np.array(gen_dur) < SHORT_NOTE_MS))) if gen_dur else None,
        "pitch_agree_pct": _pct(float(agree.mean())) if both.any() else None,
        "pitch_exact_pct": _pct(float(exact_at[both].mean())) if both.any() else None,
        "octave_agree_pct": _pct(_octave_agreement(agree_at, voice_octaves)),
        "ref_coverage_pct": _pct(both.sum() / r_on.sum()) if r_on.any() else None,
        "extra_time_pct": _pct((g_on & ~r_on).sum() / g_on.sum()) if g_on.any() else None,
        "freestyle_charted_pct": _pct((g_on & r_free).sum() / r_free.sum()) if r_free.any() else None,
    }
    if sung is not None:
        m["oracle_pitch_pct"] = _pct(oracle_pitch(ref, sung))
        m["vocal_hits_ref_pct"] = _pct(hit_rate(r_grids, sung))
        m["vocal_hits_gen_pct"] = _pct(hit_rate(g, sung))
    return m


# ---------------------------------------------------------------------------
# Lyrics
# ---------------------------------------------------------------------------

@dataclass
class ChartWord:
    """A word as the games display it, with the time span of every note sung on it."""
    text: str  # normalized, see normalize_word()
    spans: list[tuple[float, float]]  # (start_ms, end_ms) per note
    syllables: int = 1  # notes with a text of their own (not "~"); 0: the note has several words
    line_start: bool = False  # the first word of a line

    @property
    def start_ms(self) -> float:
        return self.spans[0][0]


def normalize_word(text: str) -> str:
    """Word key that ignores case, accents, apostrophes and punctuation ("Don't" -> "dont")."""
    decomposed = unicodedata.normalize("NFKD", text)
    return "".join(c for c in decomposed if c.isalnum() and not unicodedata.combining(c)).casefold()


# The text of a note line starts after exactly one separator; further spaces belong to it.
_NOTE_TEXT_RE = re.compile(r"^\s*\S+\s+\S+\s+\S+\s+\S+(?:[ \t](.*))?$")


def load_words(path: str | Path, shift_ms: float = 0.0) -> list[ChartWord]:
    """Words of an UltraStar TXT, joined from its syllables the way the games show them.

    A syllable starts a new word when it begins with a space, when the previous
    syllable ended with one, or after a line break. "~" notes and notes without
    text extend the current word. A note that carries several words shares its
    time among them by their length. Words that are empty after normalization
    (punctuation only) are dropped.

    ``ChartWord.syllables`` counts the notes that add text to the word; it is
    0 for a word that shares a note with another word (its syllables cannot
    be told from its notes).
    """
    parsed = parse_ultrastar(path)
    words: list[list] = []  # [raw text, spans, syllable notes, shares a note]
    new_word = True
    new_line = True
    line_starts: set[int] = set()  # words that start a line
    for raw in absolute_chart_text(read_chart_text(path)).splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        if line.upper() == "E":
            break
        if line.startswith("-"):
            new_word = new_line = True
            continue
        parts = line.split(None, 4)
        if len(parts) < 4 or parts[0] not in PITCHED_TYPES | FREESTYLE_TYPES:
            continue
        try:
            beat, length = int(parts[1]), int(parts[2])
            int(parts[3])
        except ValueError:
            continue
        match = _NOTE_TEXT_RE.match(raw)
        text = (match.group(1) or "") if match else ""
        start = _beat_to_ms(beat, parsed.bpm, parsed.gap) + shift_ms
        end = _beat_to_ms(beat + length, parsed.bpm, parsed.gap) + shift_ms
        count = len(words)
        new_word = _add_syllable(words, text, start, end, new_word)
        if new_line and len(words) > count:
            line_starts.add(count)
            new_line = False
    out = []
    for k, (raw_text, spans, syllables, shared) in enumerate(words):
        key = normalize_word(raw_text)
        if key:
            out.append(ChartWord(key, spans, 0 if shared else syllables, k in line_starts))
    return out


def _add_syllable(words: list[list], text: str, start: float, end: float, new_word: bool) -> bool:
    """Add one note's text to ``words`` the way the games join syllables into words.

    ``words`` holds ``[raw text, spans, syllable notes, shares a note]`` per word
    and is extended in place; ``new_word`` says whether the next syllable starts
    a new word (at a line break or after a space). Returns that flag for the
    note after this one. A syllable starts a new word when it begins with a
    space or ``new_word`` is set; "~" notes and notes without text extend the
    current word; a note with several words shares its time among them by
    their length.
    """
    tokens = text.split()
    if words and (not tokens or tokens[0].startswith("~")):
        words[-1][0] += "".join(tokens)
        words[-1][1].append((start, end))
        return new_word or text[-1:].isspace()
    total, done = sum(len(t) for t in tokens), 0
    for k, token in enumerate(tokens):
        a = start + (end - start) * done / total
        done += len(token)
        span = (a, start + (end - start) * done / total)
        if k == 0 and words and not new_word and not text[:1].isspace():
            words[-1][0] += token
            words[-1][1].append(span)
            words[-1][2] += 1
            words[-1][3] = words[-1][3] or len(tokens) > 1
        else:
            words.append([token, [span], 1, len(tokens) > 1])
    return text[-1:].isspace()


def _word_grid(words: list[ChartWord], n_frames: int, vocab: dict[str, int]) -> np.ndarray:
    """Per-frame word id (-1 = no note with text)."""
    grid = np.full(n_frames, -1, dtype=np.int64)
    for w in words:
        wid = vocab.setdefault(w.text, len(vocab))
        for start, end in w.spans:
            a = max(int(start // FRAME_MS), 0)
            b = min(max(int(end // FRAME_MS), 0), n_frames)
            if b > a:
                grid[a:b] = wid
    return grid


def align_words(ref: list[ChartWord], gen: list[ChartWord]) -> list[tuple[int, int]]:
    """Order-preserving pairs ``(ref index, gen index)`` of equal words.

    Finds the most pairs (longest common subsequence); among equally long
    matchings, close start times win, so a repeated chorus word is paired with
    the nearby occurrence rather than with one a verse away.
    """
    n, m = len(ref), len(gen)
    if not n or not m:
        return []
    gen_text = np.array([w.text for w in gen], dtype=object)
    gen_start = np.array([w.start_ms for w in gen])
    score = np.zeros((n + 1, m + 1), dtype=np.int64)
    for i, w in enumerate(ref, 1):
        closeness = np.round(500 * np.exp(-np.abs(gen_start - w.start_ms) / WORD_TIME_SCALE_MS))
        gain = np.where(gen_text == w.text, 1000 + closeness.astype(np.int64), -1)
        # score[i, j] = max(score[i-1, j], score[i, j-1], score[i-1, j-1] + gain[j-1])
        score[i, 1:] = np.maximum.accumulate(np.maximum(score[i - 1, 1:], score[i - 1, :-1] + gain))
    pairs, i, j = [], n, m
    while i > 0 and j > 0:
        if score[i, j] == score[i - 1, j]:
            i -= 1
        elif score[i, j] == score[i, j - 1]:
            j -= 1
        else:
            pairs.append((i - 1, j - 1))
            i, j = i - 1, j - 1
    return pairs[::-1]


def words_before(words: list[ChartWord], end_ms: float) -> list[ChartWord]:
    """The words with only their notes that start before ``end_ms``.

    A word without such a note is left out. A word that loses notes may have
    lost a syllable note: its ``syllables`` are no longer known (0).
    """
    kept = []
    for word in words:
        spans = [span for span in word.spans if span[0] < end_ms]
        if spans:
            kept.append(word if len(spans) == len(word.spans) else replace(word, spans=spans, syllables=0))
    return kept


LYRICS_METRICS = ("lyrics_agreement_pct", "lyrics_agree_pct", "lyrics_words_found_pct",
                  "word_start_100_pct", "word_start_250_pct", "syllable_notes_pct", "syllable_extra_pct",
                  "line_first_early_500_pct")
# A word that starts a generated line counts as early when it starts this much
# before the same word of the reference (line_first_early_500_pct)
LINE_FIRST_EARLY_MS = 500.0


def lyrics_metrics(ref: list[ChartWord], gen: list[ChartWord]) -> dict:
    """Compare the generated lyrics and their placement with a (time-aligned) reference."""
    counts = {"ref_words": len(ref), "gen_words": len(gen)}
    if not ref:
        return {**counts, **dict.fromkeys(LYRICS_METRICS)}
    end = max(span[1] for w in ref + gen for span in w.spans) + 1000
    n_frames = int(end // FRAME_MS) + 1
    vocab: dict[str, int] = {}
    r = _word_grid(ref, n_frames, vocab)
    g = _word_grid(gen, n_frames, vocab)
    r_on = r >= 0
    same = r_on & (g == r)
    both = r_on & (g >= 0)
    pairs = align_words(ref, gen)
    dt = np.array([abs(gen[j].start_ms - ref[i].start_ms) for i, j in pairs])
    # Words whose syllable notes are known on both sides (no note shared with another word)
    counted = [(ref[i].syllables, gen[j].syllables) for i, j in pairs if ref[i].syllables and gen[j].syllables]
    several = [g == r for r, g in counted if r >= 2]
    one = [g > 1 for r, g in counted if r == 1]
    first = [gen[j].start_ms - ref[i].start_ms < -LINE_FIRST_EARLY_MS for i, j in pairs if gen[j].line_start]
    return {
        **counts,
        "lyrics_agreement_pct": _pct(float(same.sum() / r_on.sum())) if r_on.any() else None,
        "lyrics_agree_pct": _pct(float(same.sum() / both.sum())) if both.any() else None,
        "lyrics_words_found_pct": _pct(len(pairs) / len(ref)),
        "word_start_100_pct": _pct(float(np.mean(dt <= 100))) if len(dt) else None,
        "word_start_250_pct": _pct(float(np.mean(dt <= 250))) if len(dt) else None,
        "syllable_notes_pct": _pct(float(np.mean(several))) if several else None,
        "syllable_extra_pct": _pct(float(np.mean(one))) if one else None,
        "line_first_early_500_pct": _pct(float(np.mean(first))) if first else None,
    }


# ---------------------------------------------------------------------------
# Lines
# ---------------------------------------------------------------------------

@dataclass
class ChartLine:
    """A line of a chart as the games show it: the notes between two line breaks."""
    notes: list[ChartNote]  # all notes of the line (pitched and freestyle), in chart order
    # > 0: an extra voice of the reference - a duet's second voice (P2, see load_lines)
    # or a voice appended after the song (see split_appended_voice)
    voice: int = 0

    @property
    def words(self) -> tuple[str, ...]:
        """Normalized words of the line's text (``ChartNote.word`` holds each note's raw text
        here), joined from the syllables by the same rules as ``load_words``; a line starts
        a new word, so syllables never join across lines."""
        words: list[list] = []
        new_word = True
        for n in self.notes:
            new_word = _add_syllable(words, n.word, n.start_ms, n.end_ms, new_word)
        return tuple(key for key in (normalize_word(w[0]) for w in words) if key)

    @property
    def start_ms(self) -> float:
        return min(n.start_ms for n in self.notes)

    @property
    def end_ms(self) -> float:
        return max(n.end_ms for n in self.notes)


_VOICE_MARKER_RE = re.compile(r"^P\s*(\d+)", re.IGNORECASE)


def load_lines(path: str | Path, shift_ms: float = 0.0) -> list[ChartLine]:
    """Lines of an UltraStar TXT (split at its ``-`` line breaks), with absolute times.

    A duet voice marker also ends a line, and the lines after it get its voice
    (``P1`` -> 0, ``P2`` -> 1, ``Pn`` -> n - 1); a chart without markers is
    voice 0. ``Pn`` is read as a plain voice number: a ``P3`` block, which some
    tools use for parts both singers sing, counts as a voice of its own and so
    only for line starts. Line breaks without notes in between do not make empty lines.
    ``ChartNote.word`` keeps each note's raw text (with its spaces), see
    ``ChartLine.words``.
    """
    parsed = parse_ultrastar(path)
    lines: list[ChartLine] = []
    notes: list[ChartNote] = []
    voice = 0

    def close() -> None:
        if notes:
            lines.append(ChartLine(list(notes), voice))
        notes.clear()

    for raw in absolute_chart_text(read_chart_text(path)).splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        if line.upper() == "E":
            break
        marker = _VOICE_MARKER_RE.match(line)
        if line.startswith("-") or marker:
            close()
            if marker:
                voice = max(int(marker.group(1)) - 1, 0)
            continue
        parts = line.split(None, 4)
        if len(parts) < 4 or parts[0] not in PITCHED_TYPES | FREESTYLE_TYPES:
            continue
        try:
            beat, length, pitch = int(parts[1]), int(parts[2]), int(parts[3])
        except ValueError:
            continue
        match = _NOTE_TEXT_RE.match(raw)
        notes.append(ChartNote(_beat_to_ms(beat, parsed.bpm, parsed.gap) + shift_ms,
                               _beat_to_ms(beat + length, parsed.bpm, parsed.gap) + shift_ms,
                               _pitch_to_midi(pitch, parsed.version), parts[0],
                               (match.group(1) or "") if match else "", voice))
    close()
    return lines


def shift_lines(lines: list[ChartLine], shift_ms: float, voice: int | None = None) -> list[ChartLine]:
    """The lines moved in time (and given another voice, if ``voice`` is set)."""
    out = []
    for line in lines:
        v = line.voice if voice is None else voice
        out.append(ChartLine([replace(n, voice=v) for n in shift_notes(line.notes, shift_ms)], v))
    return out


def split_lines_at(lines: list[ChartLine], time_ms: float) -> tuple[list[ChartLine], list[ChartLine]]:
    """Split lines by note like ``split_appended_voice``: ``(notes starting before
    time_ms, the rest)``; a line that runs across ``time_ms`` is cut in two."""
    before, after = [], []
    for line in lines:
        early = [n for n in line.notes if n.start_ms < time_ms]
        late = [n for n in line.notes if n.start_ms >= time_ms]
        if early:
            before.append(ChartLine(early, line.voice))
        if late:
            after.append(ChartLine(late, line.voice))
    return before, after


def _pair_notes(a: list[float], b: list[float], tol: float) -> list[tuple[int, int]]:
    """Order-preserving pairs of indices of ``a`` and ``b`` (sorted times) that lie within
    ``tol`` of each other: the most pairs, and among those the smallest total distance
    (dynamic programming over ``(pairs, -distance)``, compared lexicographically)."""
    n, m = len(a), len(b)
    best = [[(0, 0.0)] * (m + 1) for _ in range(n + 1)]
    for i in range(1, n + 1):
        row, prev = best[i], best[i - 1]
        for j in range(1, m + 1):
            cell = max(prev[j], row[j - 1])
            d = abs(a[i - 1] - b[j - 1])
            if d <= tol:
                cell = max(cell, (prev[j - 1][0] + 1, prev[j - 1][1] - d))
            row[j] = cell
    pairs, i, j = [], n, m
    while i > 0 and j > 0:
        if best[i][j] == best[i - 1][j]:
            i -= 1
        elif best[i][j] == best[i][j - 1]:
            j -= 1
        else:
            pairs.append((i - 1, j - 1))
            i, j = i - 1, j - 1
    return pairs[::-1]


def line_pattern_similarity(a: ChartLine, b: ChartLine, tol_ms: float = REPEAT_TOLERANCE_MS) -> float:
    """How alike two lines are charted, 0..100 (100 = the same note pattern).

    One line is laid onto the other at the time shift that pairs the start of
    one of its first ``REPEAT_ANCHOR_NOTES`` notes with one of the other's, and
    the best of these shifts counts (so one moved first note does not
    misplace the rest). The notes are then paired in order: two starts pair
    when they lie within ``tol_ms`` (the most pairs, the closest among equal
    counts). A pair scores a third for pairing at all, a third when its
    lengths differ by no more than ``tol_ms``, and a third when its pitch
    agrees: both pitched and the same pitch class once the line is
    transposed by the interval most pairs share (a repeat sung a key higher
    still counts as the same pattern), or both unpitched. The sum is divided
    by the note count of the longer line, so missing, extra or split notes
    lower it. The same ``tol_ms`` serves every chart, whatever its beat length.
    """
    tol = tol_ms + 1e-6  # times are computed from beats in floating point
    a_notes = sorted(a.notes, key=lambda n: n.start_ms)
    b_notes = sorted(b.notes, key=lambda n: n.start_ms)
    if not a_notes or not b_notes:
        return 0.0
    a_on = [n.start_ms for n in a_notes]
    shifts = {x.start_ms - y.start_ms for x in a_notes[:REPEAT_ANCHOR_NOTES] for y in b_notes[:REPEAT_ANCHOR_NOTES]}
    best = 0.0
    for shift in shifts:
        pairs = [(a_notes[i], b_notes[j]) for i, j in _pair_notes(a_on, [y.start_ms + shift for y in b_notes], tol)]
        steps = [int(fold(x.midi - y.midi)) for x, y in pairs if x.pitched and y.pitched]
        transpose = max(set(steps), key=lambda k: (steps.count(k), -abs(k))) if steps else 0
        score = 0.0
        for x, y in pairs:
            same_length = abs((x.end_ms - x.start_ms) - (y.end_ms - y.start_ms)) <= tol
            if x.pitched and y.pitched:
                same_pitch = int(fold(x.midi - y.midi)) == transpose
            else:
                same_pitch = x.pitched == y.pitched
            score += (1 + same_length + same_pitch) / 3
        best = max(best, score)
    return 100.0 * best / max(len(a_notes), len(b_notes))


def repeat_consistency(lines: list[ChartLine],
                       min_words: int = REPEAT_MIN_WORDS) -> tuple[float | None, int]:
    """How alike a chart charts its repeated lines (e.g. a chorus).

    Lines with at least ``min_words`` words are grouped by their text; a text
    that occurs at least twice is a group. Returns ``(score, groups)``: the
    mean over the groups of the mean ``line_pattern_similarity`` of all pairs
    of its occurrences (None without a group), and the number of groups.
    """
    groups: dict[tuple[str, ...], list[ChartLine]] = {}
    for line in lines:
        words = line.words
        if len(words) >= min_words:
            groups.setdefault(words, []).append(line)
    scores = []
    for occurrences in groups.values():
        if len(occurrences) < 2:
            continue
        pair_scores = [line_pattern_similarity(x, y)
                       for k, x in enumerate(occurrences) for y in occurrences[k + 1:]]
        scores.append(float(np.mean(pair_scores)))
    return (float(np.mean(scores)) if scores else None), len(scores)


def line_metrics(ref: list[ChartLine], gen: list[ChartLine]) -> dict:
    """Compare the lines of a generated chart with those of a (time-aligned) reference.

    Repeats and the style numbers use the reference's first voice only (the
    generated chart has one voice): lines of voice 0, not a duet's second
    voice nor a voice appended after the song. A line start of any reference
    voice can match a generated line start. The notes per word count the notes and the
    words (``ChartLine.words``) of the same lines.
    """
    ref0 = [line for line in ref if line.voice == 0]
    gen_repeat, gen_groups = repeat_consistency(gen)
    ref_repeat, ref_groups = repeat_consistency(ref0)
    ref_starts = np.array([line.start_ms for line in ref])
    gen_starts = np.array([line.start_ms for line in gen])

    def notes_per_word(lines: list[ChartLine]) -> float | None:
        words = sum(len(line.words) for line in lines)
        return round(sum(len(line.notes) for line in lines) / words, 2) if words else None

    def median_line_ms(lines: list[ChartLine]) -> float | None:
        return round(float(np.median([line.end_ms - line.start_ms for line in lines]))) if lines else None

    return {
        "ref_lines": len(ref0),
        "gen_lines": len(gen),
        "repeat_consistency_gen_pct": None if gen_repeat is None else round(gen_repeat, 1),
        "repeat_consistency_ref_pct": None if ref_repeat is None else round(ref_repeat, 1),
        "repeat_groups_ref": ref_groups,
        "repeat_groups_gen": gen_groups,
        "notes_per_word_gen": notes_per_word(gen),
        "notes_per_word_ref": notes_per_word(ref0),
        "line_count_ratio": round(len(gen) / len(ref0), 2) if ref0 else None,
        "median_line_ms_gen": median_line_ms(gen),
        "median_line_ms_ref": median_line_ms(ref0),
        "line_start_250_pct": _pct(_onset_hits(ref_starts, gen_starts, 250)),
        "line_start_500_pct": _pct(_onset_hits(ref_starts, gen_starts, 500)),
        "line_start_precision_500_pct": _pct(_onset_hits(gen_starts, ref_starts, 500)),
        **{f"{k}_gen": v for k, v in note_style(gen).items()},
        **{f"{k}_ref": v for k, v in note_style(ref0).items()},
    }


# A "~" note after a rest at least this long holds nothing on (tilde_after_rest_pct)
TILDE_REST_MS = 300.0
# Neighbouring notes further apart than this are no jump (jumps_10_pct)
JUMP_MAX_REST_MS = 1000.0
JUMP_SEMITONES = 10


def note_style(lines: list[ChartLine]) -> dict:
    """How a chart uses "~" notes and how far its melody jumps (one voice).

    A "~" note is a pitched note whose text starts with "~": it holds the
    syllable before it on. Hand-made charts write one only directly after a
    note of the same syllable, on another pitch: hardly ever on the same pitch
    without a rest (``tilde_same_pitch_pct``: of the "~" notes, those on the
    pitch of the note before with a rest shorter than ``TILDE_REST_MS``),
    after a rest (``tilde_after_rest_pct``: a rest of at least
    ``TILDE_REST_MS``) or as the first note of a line
    (``tilde_line_start_pct``: of the lines, those that begin with one).
    ``jumps_10_pct``: of the neighbouring pitched notes at most
    ``JUMP_MAX_REST_MS`` apart, those a jump of ``JUMP_SEMITONES`` or more
    apart (octaves not folded: they show on screen).
    """
    notes = sorted((n for line in lines for n in line.notes), key=lambda n: n.start_ms)
    pitched = [n for n in notes if n.pitched]
    tildes = same = after_rest = 0
    for a, b in zip(notes, notes[1:]):
        if not (b.pitched and b.word.strip().startswith("~")):
            continue
        tildes += 1
        rest = b.start_ms - a.end_ms
        if rest >= TILDE_REST_MS:
            after_rest += 1
        elif a.pitched and a.midi == b.midi:
            same += 1
    if notes and notes[0].pitched and notes[0].word.strip().startswith("~"):
        tildes += 1
    starts = sum(1 for line in lines if line.notes and line.notes[0].pitched
                 and line.notes[0].word.strip().startswith("~"))
    pairs = [(a, b) for a, b in zip(pitched, pitched[1:]) if b.start_ms - a.end_ms <= JUMP_MAX_REST_MS]
    return {
        "tilde_pct": _pct(tildes / len(pitched)) if pitched else None,
        "tilde_same_pitch_pct": _pct(same / tildes) if tildes else None,
        "tilde_after_rest_pct": _pct(after_rest / tildes) if tildes else None,
        "tilde_line_start_pct": _pct(starts / len(lines)) if lines else None,
        "jumps_10_pct": _pct(sum(abs(b.midi - a.midi) >= JUMP_SEMITONES for a, b in pairs) / len(pairs))
        if pairs else None,
    }


# ---------------------------------------------------------------------------
# Library discovery and sampling
# ---------------------------------------------------------------------------

_HEADER_RE = re.compile(r"^#([A-Za-z0-9_]+):(.*)$")
# A chart that UltraSinger made names it as its creator ("UltraSinger [GitHub]",
# src/modules/Ultrastar/ultrastar_txt.py). A chart it re-pitched keeps the creator of
# the chart it read, with the score UltraSinger calculated appended
# (src/modules/Ultrastar/ultrastar_writer.py, add_score_to_ultrastar_txt and
# add_game_score_to_ultrastar_txt).
_GENERATED_CREATOR_RE = re.compile(r"\s*ultrasinger\b", re.IGNORECASE)
_GENERATED_SCORE_RE = re.compile(r"\|\s*(?:Game score \(Medium\)|Score: total):")


def is_generated_chart(text: str) -> bool:
    """Whether the ``#CREATOR`` of a chart says that UltraSinger made it (names it as the
    creator) or re-pitched it (carries the score UltraSinger appends): no hand-made chart."""
    for line in text.splitlines():
        line = line.strip()
        if not line:
            continue
        hm = _HEADER_RE.match(line)
        if not hm:
            return False  # the headers end where the notes begin
        if hm.group(1).upper() == "CREATOR":
            creator = hm.group(2)
            return bool(_GENERATED_CREATOR_RE.match(creator) or _GENERATED_SCORE_RE.search(creator))
    return False


def chart_file_is_generated(path: str | Path) -> bool | None:
    """``is_generated_chart`` for a chart file; None when it cannot be read."""
    try:
        return is_generated_chart(read_chart_text(path))
    except (OSError, ValueError):
        return None


def generated_song_ids(songs: list[dict]) -> tuple[set[str], int]:
    """The ids of the songs of a training ``songs.json`` whose chart UltraSinger made,
    and how many charts could not be read to tell (their songs are not in the set)."""
    generated, unread = set(), 0
    for song in songs:
        made = chart_file_is_generated(song["txt"]) if song.get("txt") else None
        if made is None:
            unread += 1
        elif made:
            generated.add(str(song["id"]))
    return generated, unread


def inspect_song_folder(folder: Path, prefer_video: bool = False) -> dict | None:
    """Return a candidate entry if the folder holds a usable solo chart + media."""
    txts = [p for p in folder.iterdir() if p.is_file() and p.suffix.lower() == ".txt"]
    if len(txts) != 1:
        return None
    text = read_chart_text(txts[0])
    headers: dict[str, str] = {}
    pitched = 0
    for line in text.splitlines():
        line = line.strip()
        hm = _HEADER_RE.match(line)
        if hm:
            headers[hm.group(1).upper()] = hm.group(2).strip()
        elif line[:2] in (": ", "* "):
            pitched += 1
        elif re.match(r"^P\s*\d", line):
            return None  # duet
    if pitched < MIN_PITCHED_NOTES or "BPM" not in headers:
        return None

    def existing(name: str | None, exts: set[str]) -> Path | None:
        if not name:
            return None
        p = folder / name
        return p if p.is_file() and p.suffix.lower() in exts else None

    audio = existing(headers.get("AUDIO"), AUDIO_EXTENSIONS) or existing(headers.get("MP3"), AUDIO_EXTENSIONS)
    video = existing(headers.get("VIDEO"), VIDEO_EXTENSIONS)
    media = (video or audio) if prefer_video else (audio or video)
    if media is None:
        return None
    return {"folder": str(folder), "txt": str(txts[0]), "media": str(media),
            "audio": str(audio) if audio else None, "pitched_notes": pitched}


def find_candidates(library: Path, prefer_video: bool = False) -> list[dict]:
    """Walk the library and collect every qualifying song folder."""
    out = []
    for folder in sorted({p.parent for p in library.rglob("*.txt")}):
        try:
            entry = inspect_song_folder(folder, prefer_video)
        except OSError:
            continue
        if entry:
            out.append(entry)
    return out


def sample_songs(candidates: list[dict], count: int, seed: int) -> list[dict]:
    rng = random.Random(seed)
    picked = rng.sample(candidates, min(count, len(candidates)))
    return [{"id": f"song_{i + 1:03d}", **entry} for i, entry in enumerate(picked)]


# ---------------------------------------------------------------------------
# Conversion
# ---------------------------------------------------------------------------

def _clean_input_name(media: Path) -> str:
    """Drop bracketed tags like ``[CO]`` from a file name (keeps 'Artist - Title')."""
    stem = re.sub(r"\s*\[[^\]]*\]", "", media.stem).strip() or "song"
    return stem + media.suffix.lower()


_INVALID_PATH_CHARS = re.compile(r'[<>:"/\\|?*\x00-\x1f]')


def input_name(song: dict, media: Path) -> str:
    """File name for the conversion input: 'Artist - Title.ext' from the reference chart.

    Library media files are not always named after the song, but UltraSinger
    derives its metadata and lyrics lookup from the input file name. Using the
    chart's #ARTIST/#TITLE mimics a properly named download; the media file
    name is the fallback.
    """
    try:
        headers = {}
        for line in read_chart_text(song["txt"]).splitlines():
            hm = _HEADER_RE.match(line.strip())
            if hm:
                headers[hm.group(1).upper()] = hm.group(2).strip()
    except (OSError, KeyError):
        headers = {}
    # Strip separator characters at both ends first, so they can neither eat
    # into the length budget nor leave an empty field after truncation.
    artist = _INVALID_PATH_CHARS.sub("", headers.get("ARTIST", "")).strip(" .-")
    title = _INVALID_PATH_CHARS.sub("", headers.get("TITLE", "")).strip(" .-")
    if artist and title:
        # Keep well below file name / path length limits (the run directory
        # and UltraSinger's output folder add to the full path length).
        # Both fields must survive: UltraSinger splits the name at " - ".
        budget = MAX_INPUT_STEM - 3
        if len(artist) + len(title) > budget:
            artist = artist[:max(budget - len(title), budget // 2)].rstrip(" .-")
            title = title[:budget - len(artist)].rstrip(" .-")
        if artist and title:
            return f"{artist} - {title}{media.suffix.lower()}"
    return _clean_input_name(media)


def has_audio_stream(path: Path) -> bool:
    """True if ffprobe finds an audio stream (or ffprobe is unavailable)."""
    try:
        proc = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "a", "-show_entries",
                               "stream=index", "-of", "csv=p=0", str(path)],
                              capture_output=True, encoding="utf-8", errors="replace", timeout=60)
    except (OSError, subprocess.TimeoutExpired):
        return True
    return proc.returncode != 0 or bool(proc.stdout.strip())


def choose_input(song: dict) -> Path:
    """The file to convert: the sampled media, unless it is a video without sound."""
    media = Path(song["media"])
    audio = song.get("audio")
    if media.suffix.lower() in VIDEO_EXTENSIONS and audio and not has_audio_stream(media):
        return Path(audio)
    return media


def _song_output_txt(out_dir: Path) -> Path | None:
    txts = [p for p in out_dir.rglob("*.txt")
            if "cache" not in p.parts and not p.name.endswith("_info.txt")]
    return max(txts, key=lambda p: p.stat().st_mtime) if txts else None


_KEEP_SUFFIXES = {".txt", ".json"}


def prune_run_output(out_dir: Path) -> int:
    """Delete everything but TXT/JSON files (audio, video, stems, PDFs) to save disk.

    The evaluation only needs the generated TXT and the cached pitch JSON.
    Returns the number of bytes freed.
    """
    freed = 0
    for p in sorted(out_dir.rglob("*"), reverse=True):
        if p.is_file() and p.suffix.lower() not in _KEEP_SUFFIXES:
            freed += p.stat().st_size
            p.unlink()
        elif p.is_dir() and not any(p.iterdir()):
            p.rmdir()
    return freed


def _as_text(data) -> str:
    if data is None:
        return ""
    if isinstance(data, bytes):
        return data.decode("utf-8", errors="replace")
    return data


def convert_song(song: dict, run_dir: Path, extra_args: list[str], python: str,
                 keep_audio: bool = False, timeout_s: float | None = DEFAULT_TIMEOUT_S) -> dict:
    """Convert one song into ``run_dir`` (resumable via ``result.json``).

    A conversion that exceeds ``timeout_s`` is recorded as failed
    (``returncode`` -1, ``timed_out``) so the batch can continue.
    """
    marker = run_dir / "result.json"
    if marker.exists():
        return json.loads(marker.read_text(encoding="utf-8"))
    media = choose_input(song)
    inp = run_dir / "input" / input_name(song, media)
    inp.parent.mkdir(parents=True, exist_ok=True)
    if not inp.exists():
        shutil.copy2(media, inp)
    out = run_dir / "out"
    t0 = time.time()
    # The cache folder is made next to the song folder, so the kept cache is
    # moved within one drive at the end.
    cmd = [python, str(REPO / "src" / "UltraSinger.py"), "-i", str(inp), "-o", str(out), "--keep_cache",
           "--cache_folder", str(out), *extra_args]
    timed_out = False
    try:
        proc = subprocess.run(cmd, capture_output=True, encoding="utf-8", errors="replace",
                              cwd=str(REPO), timeout=timeout_s)
        returncode, stdout, stderr = proc.returncode, proc.stdout, proc.stderr
    except subprocess.TimeoutExpired as exc:
        timed_out = True
        returncode, stdout = -1, _as_text(exc.stdout)
        stderr = _as_text(exc.stderr) + f"\nTIMEOUT after {timeout_s} s\n"
    log = re.sub(r"\x1b\[[0-9;]*m", "", _as_text(stdout) + _as_text(stderr))
    (run_dir / "log.txt").write_text(log, encoding="utf-8")
    txt = _song_output_txt(out) if out.exists() and not timed_out else None
    result = {"returncode": returncode, "seconds": round(time.time() - t0),
              "txt": str(txt) if txt else None, "timed_out": timed_out}
    shutil.rmtree(inp.parent, ignore_errors=True)
    if not keep_audio and out.exists():
        prune_run_output(out)
    marker.write_text(json.dumps(result, indent=1), encoding="utf-8")
    return result


# ---------------------------------------------------------------------------
# Evaluation
# ---------------------------------------------------------------------------

def find_pitch_cache(song_out_dir: Path) -> Path | None:
    """Locate UltraSinger's cached pitch JSON (``cache/<pitcher>_<flag>.json``)."""
    for p in sorted(song_out_dir.glob("cache/*.json")):
        try:
            head = p.read_text(encoding="utf-8")[:200]
        except OSError:
            continue
        if '"times"' in head:
            return p
    return None


def evaluate_song(song: dict, run_dir: Path, min_ref_fit: float, plots: bool) -> dict:
    result = json.loads((run_dir / "result.json").read_text(encoding="utf-8"))
    if not result.get("txt") or not Path(result["txt"]).exists():
        return {"id": song["id"], "status": "no_output"}
    gen_txt = Path(result["txt"])
    gen = load_chart(gen_txt)
    ref = load_chart(song["txt"])
    ref_lines = load_lines(song["txt"])
    pitch_json = find_pitch_cache(gen_txt.parent)
    sung = SungPitch.from_pitch_json(pitch_json) if pitch_json else None

    offset, fit = (0.0, None)
    appended_info = {}
    appended_start_ms = None
    duration_ms = sung.duration_s * 1000 if sung is not None and sung.duration_s else None
    appended_lines = []
    if split_appended_voice(ref, duration_ms)[1]:
        # The first voice's lines end where an appended voice starts, split by note
        # like the notes, also when there are no sung frames to fit the voices with.
        ref_lines, appended_lines = split_lines_at(ref_lines, duration_ms)
    if sung is not None and len(sung.times):
        ref, appended = split_appended_voice(ref, duration_ms)
        offset, fit = fit_reference_offset(ref, sung)
        ref = shift_notes(ref, offset)
        ref_lines = shift_lines(ref_lines, offset)
        if appended:
            appended_start_ms = min(n.start_ms for n in appended) + offset
            a_offset, a_fit = fit_appended_offset(appended, sung, duration_ms)
            folded = a_fit * 100 >= min_ref_fit
            if folded:
                ref += [replace(n, voice=1) for n in shift_notes(appended, a_offset)]
                ref_lines += shift_lines(appended_lines, a_offset, voice=1)
            appended_info = {"appended_voice": "folded" if folded else "dropped",
                             "appended_offset_ms": a_offset, "appended_fit_pct": _pct(a_fit)}
    metrics = chart_metrics(ref, gen, sung)
    ref_words = load_words(song["txt"], offset)
    if appended_start_ms is not None:
        # the lyrics are compared for the first voice only (the chart has one text track)
        ref_words = words_before(ref_words, appended_start_ms)
    gen_words = load_words(gen_txt)
    metrics.update(lyrics_metrics(ref_words, gen_words))
    metrics.update(line_metrics(ref_lines, load_lines(gen_txt)))
    reliable = fit is not None and fit * 100 >= min_ref_fit
    row = {"id": song["id"], "status": "ok" if reliable else "unreliable_reference",
           "ref_offset_ms": offset, "ref_fit_pct": _pct(fit), **appended_info,
           "seconds": result.get("seconds"), **metrics}
    if plots:
        render_piano_roll(ref, gen, sung, run_dir / "plots", song["id"])
    return row


def _median(rows: list[dict], key: str) -> float | None:
    vals = [r[key] for r in rows if r.get(key) is not None]
    return round(statistics.median(vals), 2) if vals else None


def summarize(rows: list[dict]) -> dict:
    ok = [r for r in rows if r.get("status") == "ok"]
    return {
        "songs_total": len(rows),
        "songs_reliable": len(ok),
        "songs_unreliable_reference": sum(r.get("status") == "unreliable_reference" for r in rows),
        "songs_failed": sum(r.get("status") == "no_output" for r in rows),
        "median": {k: _median(ok, k) for k in SUMMARY_METRICS},
    }


def format_summary_md(label: str, summary: dict, rows: list[dict]) -> str:
    lines = [f"# Chart benchmark: {label}", "",
             f"Reliable songs: {summary['songs_reliable']} of {summary['songs_total']} "
             f"(unreliable reference: {summary['songs_unreliable_reference']}, "
             f"failed: {summary['songs_failed']})", "",
             "| Metric | Median |", "|---|---|"]
    lines += [f"| {k} | {v} |" for k, v in summary["median"].items()]
    cols = ["chart_agreement_pct", "chart_precision_pct", "chart_f1_pct", "onset_hit_100_pct",
            "note_count_ratio", "pitch_agree_pct", "extra_time_pct", "oracle_pitch_pct",
            "lyrics_agreement_pct", "ref_fit_pct"]
    lines += ["", "| Song | status | " + " | ".join(cols) + " |", "|---" * (len(cols) + 2) + "|"]
    for r in rows:
        lines.append(f"| {r['id']} | {r.get('status')} | " + " | ".join(str(r.get(c)) for c in cols) + " |")
    return "\n".join(lines) + "\n"


def compare_summaries(a: dict, b: dict) -> list[tuple[str, float | None, float | None, float | None]]:
    out = []
    for k in SUMMARY_METRICS:
        va, vb = a["median"].get(k), b["median"].get(k)
        delta = round(vb - va, 2) if va is not None and vb is not None else None
        out.append((k, va, vb, delta))
    return out


# ---------------------------------------------------------------------------
# Plots
# ---------------------------------------------------------------------------

def render_piano_roll(ref: list[ChartNote], gen: list[ChartNote], sung: SungPitch | None,
                      out_dir: Path, title: str, window_s: float = 12.0, rows: int = 4) -> list[Path]:
    """Game-like piano roll: reference (filled green), generated (red outline), sung pitch (black).

    Everything is folded into one octave band around the reference melody, as
    the games ignore octaves when scoring. A small ``+12``/``-12`` label marks
    generated notes that were folded.
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Rectangle

    out_dir.mkdir(parents=True, exist_ok=True)
    for old in out_dir.glob("*.png"):
        old.unlink()

    # Charts use different pitch conventions (absolute MIDI vs. relative values)
    # and often sit a whole octave off. Move each chart by whole octaves next to
    # the sung pitch first, so the +-12 labels only mark notes that jump octaves.
    anchor = float(np.median(sung.midi)) if sung is not None and len(sung.midi) else None

    def to_anchor(notes: list[ChartNote], target: float | None) -> list[ChartNote]:
        pitched = [n.midi for n in notes if n.pitched]
        if target is None or not pitched:
            return notes
        k = 12 * round((target - float(np.median(pitched))) / 12)
        return [replace(n, midi=n.midi + k) for n in notes]

    ref = to_anchor(ref, anchor)
    ref_pitched = [n.midi for n in ref if n.pitched]
    gen = to_anchor(gen, anchor if anchor is not None else
                    (float(np.median(ref_pitched)) if ref_pitched else None))
    pitched_ref = [n for n in ref if not n.freestyle] or ref
    if not pitched_ref:
        return []
    first = max(min(n.start_ms for n in ref) / 1000 - 1, 0)
    last = max(n.end_ms for n in ref) / 1000 + 1

    def fold_to(midi, center):
        return center + fold(np.asarray(midi, dtype=float) - center)

    def draw(ax, notes, a, b, color, filled, lyric_y, center):
        for n in notes:
            if n.end_ms < a * 1000 or n.start_ms > b * 1000:
                continue
            x, w = n.start_ms / 1000, (n.end_ms - n.start_ms) / 1000
            y = float(fold_to(n.midi, center))
            if y != n.midi:
                ax.text(x + w, y + 0.45, f"{int(n.midi - y):+d}", color=color, fontsize=5)
            ax.add_patch(Rectangle((x, y - 0.4), w, 0.8, facecolor=color if filled else "none",
                                   alpha=0.35 if filled else 1.0, edgecolor=color, lw=1.4,
                                   ls=":" if n.freestyle else "-"))
            if n.word:
                ax.text(x, lyric_y, n.word, color=color, fontsize=6.5, va="center", clip_on=True)

    pages, page, start = [], 0, first
    while start < last:
        fig, axes = plt.subplots(rows, 1, figsize=(18, 3.2 * rows), squeeze=False)
        for ax in axes[:, 0]:
            a, b = start, start + window_s
            inside = [n.midi for n in pitched_ref if a * 1000 <= n.start_ms <= b * 1000]
            center = float(np.median(inside)) if inside else float(np.median([n.midi for n in pitched_ref]))
            lo, hi = center - 8, center + 8
            if sung is not None:
                sel = (sung.times >= a) & (sung.times <= b)
                ax.scatter(sung.times[sel], fold_to(sung.midi[sel], center), s=2, c="k", alpha=0.6, zorder=3)
            draw(ax, ref, a, b, "tab:green", True, hi - 0.6, center)
            draw(ax, gen, a, b, "tab:red", False, lo + 0.6, center)
            ax.set_xlim(a, b)
            ax.set_ylim(lo, hi)
            ax.grid(alpha=0.25)
            ax.tick_params(labelsize=7)
            start = b
        axes[0, 0].set_title(f"{title}   green = reference   red = generated (dotted = freestyle)   "
                             f"black = sung pitch (octave folded)", fontsize=9)
        fig.tight_layout()
        path = out_dir / f"page_{page:02d}.png"
        fig.savefig(path, dpi=80)
        plt.close(fig)
        pages.append(path)
        page += 1
    return pages


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def _require_outside_repo(workdir: Path) -> Path:
    """Refuse work directories inside the repository (they hold library data)."""
    try:
        workdir.resolve().relative_to(REPO.resolve())
    except ValueError:
        return workdir
    raise SystemExit("the workdir must be outside the repository (it holds library data)")


def _load_songs(workdir: Path) -> list[dict]:
    _require_outside_repo(workdir)
    path = workdir / "songs.json"
    if not path.exists():
        raise SystemExit(f"{path} not found - run 'sample' first")
    return json.loads(path.read_text(encoding="utf-8"))


def _check_label(label: str) -> str:
    if not re.fullmatch(r"[A-Za-z0-9._-]+", label):
        raise SystemExit(f"invalid label {label!r} (use letters, digits, '.', '_', '-')")
    return label


def cmd_sample(args) -> int:
    library, workdir = Path(args.library), _require_outside_repo(Path(args.workdir))
    if not library.is_dir():
        raise SystemExit(f"library folder not found: {library}")
    target = workdir / "songs.json"
    if target.exists() and not args.force:
        raise SystemExit(f"{target} exists - use --force to resample")
    candidates = find_candidates(library, args.prefer_video)
    songs = sample_songs(candidates, args.count, args.seed)
    workdir.mkdir(parents=True, exist_ok=True)
    target.write_text(json.dumps(songs, indent=1, ensure_ascii=False), encoding="utf-8")
    print(f"{len(candidates)} qualifying songs, sampled {len(songs)} -> {target}")
    return 0


def split_args(value: str, posix: bool | None = None) -> list[str]:
    """Split the ``--args`` string into separate UltraSinger arguments.

    POSIX shell rules read backslashes as escapes, which would turn a Windows
    path like ``D:\\Seg\\model.pt`` into ``D:Segmodel.pt``. On Windows
    (``posix`` False) backslashes are kept as they are, and quotes at the
    start of an argument or right after ``=`` group words like
    ``"D:\\My Models\\model.pt"`` or ``--x='a b'``; the quotes are dropped.
    An apostrophe inside a word stays.
    """
    if posix is None:
        posix = os.name != "nt"
    if posix:
        return shlex.split(value)
    args: list[str] = []
    current: list[str] = []
    in_arg = False
    quote = None
    for ch in value:
        if quote:
            if ch == quote:
                quote = None
            else:
                current.append(ch)
        elif ch in "\"'" and (not current or current[-1] == "="):
            quote, in_arg = ch, True
        elif ch.isspace():
            if in_arg:
                args.append("".join(current))
                current, in_arg = [], False
        else:
            current.append(ch)
            in_arg = True
    if quote:
        raise ValueError("No closing quotation")
    if in_arg:
        args.append("".join(current))
    return args


def cmd_convert(args) -> int:
    workdir = Path(args.workdir)
    label = _check_label(args.label)
    songs = _load_songs(workdir)
    extra = split_args(args.args or "")
    for i, song in enumerate(songs, 1):
        if args.only and song["id"] not in args.only:
            continue
        res = convert_song(song, workdir / "runs" / label / song["id"], extra, args.python,
                           args.keep_audio, args.timeout or None)
        if res.get("timed_out"):
            print(f"  {song['id']}: timed out after {args.timeout} s", flush=True)
        print(f"[{i}/{len(songs)}] {song['id']}: rc={res['returncode']} {res['seconds']}s "
              f"{'ok' if res['txt'] else 'NO OUTPUT'}", flush=True)
    return 0


def _reports_dir(workdir: Path, override: str | None) -> Path:
    return Path(override) if override else workdir / "reports"


def cmd_evaluate(args) -> int:
    workdir = Path(args.workdir)
    label = _check_label(args.label)
    rows = []
    for song in _load_songs(workdir):
        run_dir = workdir / "runs" / label / song["id"]
        if not (run_dir / "result.json").exists():
            continue
        try:
            row = evaluate_song(song, run_dir, args.min_ref_fit, args.plots)
        except Exception as exc:  # noqa: BLE001 - one broken song must not stop the report
            row = {"id": song["id"], "status": "error", "error": repr(exc)}
        rows.append(row)
        print(f"{row['id']}: {row.get('status')} agreement={row.get(PRIMARY_METRIC)} "
              f"onset100={row.get('onset_hit_100_pct')} ref_fit={row.get('ref_fit_pct')}", flush=True)
    summary = summarize(rows)
    out = _reports_dir(workdir, args.reports_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / f"{label}.json").write_text(json.dumps({"label": label, "summary": summary, "songs": rows},
                                                  indent=1), encoding="utf-8")
    md = format_summary_md(label, summary, rows)
    (out / f"{label}.md").write_text(md, encoding="utf-8")
    print(md)
    return 0


def cmd_compare(args) -> int:
    reports = _reports_dir(_require_outside_repo(Path(args.workdir)), args.reports_dir)
    if args.metric not in SUMMARY_METRICS:
        raise SystemExit(f"unknown metric {args.metric!r} (choose from: {', '.join(SUMMARY_METRICS)})")
    a = json.loads((reports / f"{_check_label(args.label_a)}.json").read_text(encoding="utf-8"))
    b = json.loads((reports / f"{_check_label(args.label_b)}.json").read_text(encoding="utf-8"))
    print(f"{'metric':<30}{args.label_a:>14}{args.label_b:>14}{'delta':>10}")
    for k, va, vb, d in compare_summaries(a["summary"], b["summary"]):
        print(f"{k:<30}{str(va):>14}{str(vb):>14}{(f'{d:+.2f}' if d is not None else '-'):>10}")
    pa = {r["id"]: r.get(args.metric) for r in a["songs"] if r.get("status") == "ok"}
    pb = {r["id"]: r.get(args.metric) for r in b["songs"] if r.get("status") == "ok"}
    common = sorted(set(pa) & set(pb))
    diffs = sorted(((pb[s] - pa[s], s) for s in common if pa[s] is not None and pb[s] is not None))
    if diffs:
        # Only the primary metric has a known "good" direction; report the others neutrally.
        up, down, low = (("better", "worse", "worst") if args.metric == PRIMARY_METRIC
                         else ("higher", "lower", "lowest"))
        print(f"\n{args.metric} per song: {sum(d > 0 for d, _ in diffs)} {up}, "
              f"{sum(d < 0 for d, _ in diffs)} {down} of {len(diffs)}")
        for d, s in diffs[:5]:
            print(f"  {low} {s}: {d:+.1f}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = p.add_subparsers(dest="command", required=True)

    s = sub.add_parser("sample", help="pick a reproducible song sample from a library")
    s.add_argument("library")
    s.add_argument("workdir")
    s.add_argument("--count", type=int, default=100)
    s.add_argument("--seed", type=int, default=1)
    s.add_argument("--prefer-video", action="store_true", help="convert from the video file when present")
    s.add_argument("--force", action="store_true")
    s.set_defaults(func=cmd_sample)

    c = sub.add_parser("convert", help="run UltraSinger on every sampled song")
    c.add_argument("workdir")
    c.add_argument("--label", default="baseline")
    c.add_argument("--args", default="", help="extra UltraSinger arguments, e.g. \"--chart_style score\"")
    c.add_argument("--only", nargs="*", help="limit to these song IDs")
    c.add_argument("--python", default=sys.executable, help="Python interpreter to run UltraSinger with")
    c.add_argument("--timeout", type=float, default=DEFAULT_TIMEOUT_S,
                   help="seconds per song before a conversion is recorded as failed (0 = no limit)")
    c.add_argument("--keep-audio", action="store_true",
                   help="keep audio/video/stems of the output (default: keep only TXT and JSON)")
    c.set_defaults(func=cmd_convert)

    e = sub.add_parser("evaluate", help="measure generated charts against the reference charts")
    e.add_argument("workdir")
    e.add_argument("--label", default="baseline")
    e.add_argument("--min-ref-fit", type=float, default=50.0,
                   help="leave songs out of the summary whose reference fits the vocal worse (percent)")
    e.add_argument("--plots", action="store_true", help="write game-like piano-roll PNGs per song")
    e.add_argument("--reports-dir", help="write the reports here instead of WORKDIR/reports")
    e.set_defaults(func=cmd_evaluate)

    k = sub.add_parser("compare", help="compare two evaluated labels")
    k.add_argument("workdir")
    k.add_argument("label_a")
    k.add_argument("label_b")
    k.add_argument("--reports-dir", help="read the reports from here instead of WORKDIR/reports")
    k.add_argument("--metric", default=PRIMARY_METRIC,
                   help=f"metric for the per-song better/worse count (default {PRIMARY_METRIC})")
    k.set_defaults(func=cmd_compare)
    return p


def _benchmark_options() -> set[str]:
    """All option strings the benchmark itself understands (any subcommand)."""
    parser = build_parser()
    opts = set(parser._option_string_actions)
    for action in parser._subparsers._group_actions:
        for sub in action.choices.values():
            opts |= set(sub._option_string_actions)
    return opts


def _join_args_value(argv: list[str]) -> list[str]:
    """Turn ``--args --some_flag`` into ``--args=--some_flag``.

    argparse would otherwise read a value that starts with ``-`` as an option
    of its own and fail with "expected one argument". A following option the
    benchmark understands itself (e.g. ``--keep-audio``) is left alone; to pass
    such a name on to UltraSinger, use ``--args=...``.
    """
    own = _benchmark_options()
    out, i = [], 0
    while i < len(argv):
        if (argv[i] == "--args" and i + 1 < len(argv)
                and argv[i + 1].split("=", 1)[0] not in own):
            out.append(f"--args={argv[i + 1]}")
            i += 2
        else:
            out.append(argv[i])
            i += 1
    return out


def main(argv: list[str] | None = None) -> int:
    argv = sys.argv[1:] if argv is None else argv
    args = build_parser().parse_args(_join_args_value(list(argv)))
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
