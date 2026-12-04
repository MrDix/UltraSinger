"""Features of a finished chart for the chart confidence estimator.

Everything here is computed without a reference chart, from four sources:

* the chart as it was written (notes and line breaks of the TXT),
* the conversion's general pitch track (``process_data.pitched_data``: the
  default pitcher SwiftF0, 16 ms frames, on the denoised vocal with silences
  muted; not the track of the stem the model notes take their pitches from;
  the estimator was trained on this same track),
* what the segmentation model saw on the vocal stem: its class probabilities
  (none / pitched / freestyle), its onset probabilities and the loudness (RMS),
* numbers the conversion noted about its own work (``pipeline_numbers``).

One feature vector describes the whole song, one each of its lines; a line's
vector is rated together with the song's (prefix ``sc_``). The training
(``tools/train_chart_confidence.py``) uses tables of exactly these features,
so the names, their order and every definition here are part of a model:
``FEATURE_SCHEMA`` changes whenever one of them does, and a model made for
another schema is refused.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from modules.Confidence import pipeline_numbers as pn

FEATURE_SCHEMA = 1

# The frame grid of the segmentation model and of the SwiftF0 pitch tracks:
# 256 samples at 16 kHz (see modules.Segmentation.features)
FRAME_S = 256 / 16000
VOICED_CONFIDENCE = 0.7

WINDOW_MS = 150.0   # a line is looked at this far beyond its first and last note
EDGE_S = 0.5        # "just before / just after the line" for the edge features
MAX_GAP_S = 10.0    # the gap to the neighbouring line counts up to this

PITCHED_TYPES = (":", "*")
FILE_PITCH_BASE = 48  # the MIDI pitch this program writes as 0 (modules.Ultrastar.coverter.ultrastar_converter)
NOTE_TYPES = (":", "*", "F", "R", "G")

_NOTE_FEATURES = (
    "n_count", "n_cover", "n_far_from_median", "n_free_time", "n_gap_mean", "n_gap_none", "n_int_big",
    "n_int_mean", "n_int_zero", "n_len_mean", "n_len_med", "n_len_p10", "n_len_p90", "n_long", "n_per_s",
    "n_range", "n_short", "n_span_s",
)
_PITCH_FEATURES = (
    "pt_conf_in", "pt_conf_out", "pt_dev_mean", "pt_drift_abs", "pt_hit05", "pt_hit1", "pt_hit1_p10",
    "pt_octoff", "pt_rms_contrast", "pt_rms_rel", "pt_std_mean", "pt_std_p90", "pt_unvoiced_notes",
    "pt_voiced_in", "pt_voiced_out", "pt_voiced_p10",
)
_MODEL_FEATURES = (
    "mp_ent_all", "mp_ent_in", "mp_fall", "mp_on_inner", "mp_on_inner_hi", "mp_on_mass_per_note",
    "mp_on_sharp", "mp_on_start", "mp_on_start_p10", "mp_on_unsure", "mp_on_weak", "mp_pact_out",
    "mp_pact_out_hi", "mp_pf_in", "mp_pp_dip", "mp_pp_in", "mp_pp_note_p10", "mp_rise", "mp_unsure_all",
    "mp_unsure_in",
)
PIPELINE_FEATURES = (
    "lg_freestyle", "lg_has_lyrics", "lg_has_synced", "lg_lang_conf", "lg_lang_en", "lg_lead_keeps",
    "lg_lead_used", "lg_lines_at_lrc_time", "lg_notes_per_syllable", "lg_octave_moved", "lg_phoneme_starts",
    "lg_pitch_kept", "lg_pitch_refined", "lg_score_easy", "lg_score_hard", "lg_score_medium",
    "lg_synced_confirmed", "lg_transcribed_again", "lg_unpitched", "lg_well_tracked", "lg_words_aligned",
    "lg_words_moved_to_heard", "lg_words_trimmed",
)
# The features of a song and of a line, in the order a model takes them
SONG_FEATURES = tuple(sorted(
    _NOTE_FEATURES + _PITCH_FEATURES + _MODEL_FEATURES + PIPELINE_FEATURES
    + ("mp_act_outside_share", "n_note_time_share", "pt_voiced_outside_share")))
LINE_OWN_FEATURES = tuple(sorted(
    _NOTE_FEATURES + _PITCH_FEATURES + _MODEL_FEATURES
    + ("mp_pact_edge", "n_gap_after", "n_gap_before", "n_pos", "pt_voiced_edge")))
LINE_FEATURES = LINE_OWN_FEATURES + tuple("sc_" + name for name in SONG_FEATURES)


# ---------------------------------------------------------------------------
# The chart: notes and lines of the written TXT
# ---------------------------------------------------------------------------

@dataclass
class Chart:
    """The notes of a chart in the order of their start, and its lines."""
    notes: np.ndarray               # (n, 4) float64: start s, end s, MIDI pitch, 1 for a note without a pitch
    spans: list[tuple[int, int]]    # per line: its first and last note (indices into notes)
    texts: list[str]                # per note: its text as written
    beats: np.ndarray               # (n,) int: start beat per note
    bpm: float                      # the BPM of the header (a quarter of the real one)
    gap_ms: float

    def line_text(self, line: int, max_words: int = 4) -> str:
        """The first words of a line."""
        first, last = self.spans[line]
        words = "".join(self.texts[first:last + 1]).replace("~", "").split()
        return " ".join(words[:max_words]) + (" ..." if len(words) > max_words else "")


_HEADER_RE = re.compile(r"#([A-Za-z0-9_]+):(.*)")
_NOTE_RE = re.compile(r"^\s*([:*FRG])\s+(-?\d+)\s+(-?\d+)\s+(-?\d+)(?:\s(.*))?$")


def _number(raw: str, default: float = 0.0) -> float:
    raw = raw.strip().replace(",", ".")
    return float(raw) if raw else default


def read_chart(path: str | Path) -> Chart | None:
    """Read a chart this program wrote (UTF-8, absolute beats).

    None for a chart without notes, without a tempo, with relative beats or
    with a second voice: the estimator has not been trained on such charts.
    A note's time is its beat by the header's BPM and GAP, as the games play
    it; its pitch is the MIDI pitch (this program writes a file pitch of 0
    for MIDI 48, in every format version).
    """
    text = Path(path).read_text(encoding="utf-8-sig", errors="replace")
    headers: dict[str, str] = {}
    rows: list[tuple[str, int, int, int, str, int]] = []
    line = 0
    for raw in text.splitlines():
        stripped = raw.strip()
        if not stripped:
            continue
        if stripped.startswith("#"):
            match = _HEADER_RE.match(stripped)
            if match:
                headers[match.group(1).upper()] = match.group(2).strip()
            continue
        if stripped.upper() == "E":
            break
        if stripped.startswith("-"):
            line += 1
            continue
        if re.fullmatch(r"P\s*\d+", stripped, re.IGNORECASE):
            return None
        match = _NOTE_RE.match(raw)
        if match:
            rows.append((match.group(1), int(match.group(2)), int(match.group(3)), int(match.group(4)),
                         match.group(5) or "", line))
    if headers.get("RELATIVE", "").upper() == "YES":
        return None
    try:
        bpm, gap_ms = _number(headers.get("BPM", "0")), _number(headers.get("GAP", "0"))
    except ValueError:
        return None
    rows = [r for r in rows if r[2] > 0]
    if not rows or bpm <= 0:
        return None
    beat_ms = 60_000 / (bpm * 4)
    notes = np.array([[(gap_ms + start * beat_ms) / 1000, (gap_ms + (start + length) * beat_ms) / 1000,
                       pitch + FILE_PITCH_BASE, 0.0 if kind in PITCHED_TYPES else 1.0]
                      for kind, start, length, pitch, _, _ in rows], np.float64).reshape(-1, 4)
    order = np.argsort(notes[:, 0], kind="stable")
    notes = notes[order]
    lines = np.array([rows[i][5] for i in order])
    cuts = np.where(lines[1:] != lines[:-1])[0]
    spans = list(zip(np.r_[0, cuts + 1].tolist(), np.r_[cuts, len(notes) - 1].tolist()))
    return Chart(notes, spans, [rows[i][4] for i in order], np.array([rows[i][1] for i in order]), bpm, gap_ms)


def line_windows(notes: np.ndarray, spans: list[tuple[int, int]]) -> np.ndarray:
    """(start ms, end ms) per line: its notes and ``WINDOW_MS`` around them, but
    never past the middle of the gap to the neighbouring line."""
    windows = np.zeros((len(spans), 2))
    for i, (first, last) in enumerate(spans):
        start, end = notes[first, 0] * 1000 - WINDOW_MS, notes[last, 1] * 1000 + WINDOW_MS
        if i > 0:
            start = max(start, (notes[spans[i - 1][1], 1] + notes[first, 0]) * 500)
        if i + 1 < len(spans):
            end = min(end, (notes[last, 1] + notes[spans[i + 1][0], 0]) * 500)
        windows[i] = max(start, 0.0), end
    return windows


# ---------------------------------------------------------------------------
# Frames and notes
# ---------------------------------------------------------------------------

def fold(semitones):
    """A semitone difference folded into [-6, 6), the way the games ignore octaves."""
    return (np.asarray(semitones) + 6) % 12 - 6


def _percentile(values: np.ndarray, q: float) -> float:
    values = values[np.isfinite(values)]
    return float(np.percentile(values, q)) if len(values) else np.nan


def _mean(values: np.ndarray) -> float:
    values = values[np.isfinite(values)]
    return float(values.mean()) if len(values) else np.nan


def on_frame_grid(times) -> bool:
    """Whether a pitch track has the 16 ms frames the features are defined on."""
    times = np.asarray(times, np.float64)
    return len(times) > 2 and abs(float(np.median(np.diff(times))) - FRAME_S) < 1e-4


class SongFrames:
    """Per-frame arrays (16 ms grid) and per-note measurements of one song.

    ``f0_hz`` and ``f0_conf`` are the conversion's general pitch track
    (``process_data.pitched_data``, see the module docstring; the same track
    the estimator was trained on), ``probs`` (frames x 3) and ``onset`` the output of the
    segmentation model, ``rms`` the loudness of the vocal stem it ran on. The
    number of frames is the one of the model output; the other arrays are cut
    or filled with zeros to it. ``notes`` as in ``Chart``.

    The model output is taken with the precision of 16-bit floats: that is how
    it was stored when the estimator was trained.
    """

    def __init__(self, f0_hz, f0_conf, rms, probs, onset, notes):
        onset = np.asarray(onset, np.float16).astype(np.float32).reshape(-1)
        probs = np.asarray(probs, np.float16).astype(np.float32).reshape(-1, 3)
        n = len(onset)
        if n == 0 or len(probs) != n:
            raise ValueError("the model output is empty or its arrays differ in length")
        self.n = n
        self.notes = notes = np.asarray(notes, np.float64).reshape(-1, 4)
        self.pp, self.pf = probs[:, 1], probs[:, 2]
        self.pact = self.pp + self.pf
        self.ent = (-(probs * np.log(np.clip(probs, 1e-6, 1))).sum(1) / np.log(3)).astype(np.float32)
        self.onset = onset
        f0_hz = np.asarray(f0_hz, np.float32).reshape(-1)
        f0_conf = np.asarray(f0_conf, np.float32).reshape(-1)
        m = min(n, len(f0_hz), len(f0_conf))
        hz = np.zeros(n, np.float32)
        conf = np.zeros(n, np.float32)
        hz[:m], conf[:m] = f0_hz[:m], f0_conf[:m]
        self.conf = conf
        self.voiced = (conf >= VOICED_CONFIDENCE) & (hz > 40)
        self.midi = np.full(n, np.nan, np.float32)
        self.midi[hz > 40] = 69 + 12 * np.log2(hz[hz > 40] / 440.0)
        rms = np.asarray(rms, np.float32).reshape(-1)
        loud = np.zeros(n, np.float32)
        loud[:min(n, len(rms))] = rms[:n]
        self.rmsdb = 20 * np.log10(loud + 1e-5)
        self.a = np.clip(np.round(notes[:, 0] / FRAME_S).astype(int), 0, n - 1)
        self.b = np.clip(np.round(notes[:, 1] / FRAME_S).astype(int), self.a + 1, n)
        self.free = notes[:, 3] > 0.5
        self.in_pitched = np.zeros(n, bool)
        self.in_free = np.zeros(n, bool)
        for a, b, free in zip(self.a, self.b, self.free):
            (self.in_free if free else self.in_pitched)[a:b] = True
        self.in_note = self.in_pitched | self.in_free
        self._measure_notes()

    def _measure_notes(self) -> None:
        count = len(self.notes)
        names = ("conf", "voiced", "nv", "std", "dev", "hit1", "hit05", "octoff", "drift", "pp", "pp_p10", "pf",
                 "ent", "on_start", "on_sharp", "on_inner", "rise", "fall", "rms")
        q = {name: np.full(count, np.nan) for name in names}
        on, n = self.onset, self.n
        for i, (a, b) in enumerate(zip(self.a, self.b)):
            voiced = self.voiced[a:b]
            nv = int(voiced.sum())
            q["conf"][i] = self.conf[a:b].mean()
            q["voiced"][i] = voiced.mean()
            q["nv"][i] = nv
            if nv >= 2:
                sung = self.midi[a:b][voiced].astype(np.float64)
                off = sung - self.notes[i, 2]
                folded = np.abs(fold(off))
                q["std"][i] = sung.std()
                q["dev"][i] = folded.mean()
                q["hit1"][i] = (folded <= 1).mean()
                q["hit05"][i] = (folded <= 0.5).mean()
                q["octoff"][i] = (np.abs(off) >= 6).mean()
                half = nv // 2
                q["drift"][i] = np.median(sung[half:]) - np.median(sung[:max(half, 1)])
            q["pp"][i] = self.pp[a:b].mean()
            q["pp_p10"][i] = np.percentile(self.pp[a:b], 10)
            q["pf"][i] = self.pf[a:b].mean()
            q["ent"][i] = self.ent[a:b].mean()
            q["on_start"][i] = on[max(a - 1, 0):a + 2].max()
            around = np.concatenate([on[max(a - 5, 0):max(a - 2, 0)], on[a + 3:a + 6]])
            q["on_sharp"][i] = q["on_start"][i] - (around.mean() if len(around) else 0.0)
            q["on_inner"][i] = on[a + 3:b - 2].max() if b - a > 6 else 0.0
            q["rise"][i] = self.pact[min(a + 2, n - 1)] - self.pact[max(a - 3, 0)]
            q["fall"][i] = self.pact[max(b - 3, 0)] - self.pact[min(b + 2, n - 1)]
            q["rms"][i] = self.rmsdb[a:b].mean()
        self.q = q
        self.len_s = self.notes[:, 1] - self.notes[:, 0]
        pitched = ~self.free
        self.rms_ref = float(np.median(q["rms"][pitched])) if pitched.any() else float(np.median(self.rmsdb))

    def features(self, first: int, last: int, t0: float, t1: float, of_line: bool) -> dict[str, float]:
        """Features of the notes ``first`` to ``last`` (inclusive) in the time
        window ``t0`` to ``t1`` (seconds): of a line, or of the whole song."""
        q, notes = self.q, self.notes
        sl = slice(first, last + 1)
        fa, fb = max(int(t0 / FRAME_S), 0), min(int(np.ceil(t1 / FRAME_S)), self.n)
        fa = min(fa, self.n - 1)
        fb = max(fb, fa + 1)
        free = self.free[sl]
        pit = ~free
        lengths = self.len_s[sl]
        weights = lengths[pit]                              # the pitched notes weigh by their length
        midi = notes[sl, 2][pit]
        gaps = notes[first + 1:last + 1, 0] - notes[first:last, 1] if last > first else np.array([])
        steps = np.abs(np.diff(midi)) if len(midi) > 1 else np.array([])
        span = max(notes[last, 1] - notes[first, 0], 1e-3)

        def wmean(key):
            x = q[key][sl][pit]
            ok = np.isfinite(x)
            return float(np.average(x[ok], weights=weights[ok] + 1e-6)) if ok.any() else np.nan

        def fmean(key):  # weighted by the voiced frames of each note
            x, nv = q[key][sl][pit], q["nv"][sl][pit]
            ok = np.isfinite(x)
            return float(np.average(x[ok], weights=nv[ok])) if ok.any() else np.nan

        win = slice(fa, fb)
        in_pitched = self.in_pitched[win]
        out = ~self.in_note[win]
        f = {
            # --- notes: counts, lengths, melody shape ---
            "n_count": float(last - first + 1),
            "n_span_s": span,
            "n_per_s": (last - first + 1) / span,
            "n_cover": float(lengths.sum() / span),
            "n_len_mean": float(lengths.mean()),
            "n_len_med": float(np.median(lengths)),
            "n_len_p10": _percentile(lengths, 10),
            "n_len_p90": _percentile(lengths, 90),
            "n_short": float((lengths < 0.15).mean()),
            "n_long": float((lengths > 1.0).mean()),
            "n_gap_mean": float(gaps.mean()) if len(gaps) else 0.0,
            "n_gap_none": float((gaps < 0.02).mean()) if len(gaps) else 0.0,
            "n_free_time": float(lengths[free].sum() / lengths.sum()),
            "n_range": _percentile(midi, 95) - _percentile(midi, 5) if len(midi) else np.nan,
            "n_int_mean": float(steps.mean()) if len(steps) else np.nan,
            "n_int_big": float((steps >= 7).mean()) if len(steps) else np.nan,
            "n_int_zero": float((steps == 0).mean()) if len(steps) else np.nan,
            "n_far_from_median": float((np.abs(midi - np.median(midi)) >= 9).mean()) if len(midi) else np.nan,
            # --- pitch track of the vocal ---
            "pt_conf_in": wmean("conf"),
            "pt_voiced_in": wmean("voiced"),
            "pt_voiced_p10": _percentile(q["voiced"][sl][pit], 10),
            "pt_unvoiced_notes": float((q["nv"][sl][pit] < 2).mean()) if pit.any() else np.nan,
            "pt_conf_out": float(self.conf[win][out].mean()) if out.any() else np.nan,
            "pt_voiced_out": float(self.voiced[win][out].mean()) if out.any() else np.nan,
            "pt_std_mean": wmean("std"),
            "pt_std_p90": _percentile(q["std"][sl][pit], 90),
            "pt_dev_mean": fmean("dev"),
            "pt_hit1": fmean("hit1"),
            "pt_hit1_p10": _percentile(q["hit1"][sl][pit], 10),
            "pt_hit05": fmean("hit05"),
            "pt_octoff": fmean("octoff"),
            "pt_drift_abs": _mean(np.abs(q["drift"][sl][pit])),
            "pt_rms_rel": wmean("rms") - self.rms_ref,
            "pt_rms_contrast": (wmean("rms") - float(self.rmsdb[win][out].mean())) if out.any() else np.nan,
            # --- probabilities of the segmentation model ---
            "mp_pp_in": wmean("pp"),
            "mp_pp_note_p10": _percentile(q["pp"][sl][pit], 10),
            "mp_pp_dip": _mean(q["pp_p10"][sl][pit]),
            "mp_pf_in": wmean("pf"),
            "mp_ent_in": wmean("ent"),
            "mp_ent_all": float(self.ent[win].mean()),
            "mp_unsure_all": float(((self.pact[win] > 0.25) & (self.pact[win] < 0.75)).mean()),
            "mp_unsure_in": float((self.pp[win][in_pitched] < 0.7).mean()) if in_pitched.any() else np.nan,
            "mp_pact_out": float(self.pact[win][out].mean()) if out.any() else np.nan,
            "mp_pact_out_hi": float((self.pact[win][out] > 0.2).mean()) if out.any() else np.nan,
            "mp_on_start": _mean(q["on_start"][sl][pit]),
            "mp_on_start_p10": _percentile(q["on_start"][sl][pit], 10),
            "mp_on_weak": float((q["on_start"][sl][pit] < 0.5).mean()) if pit.any() else np.nan,
            "mp_on_sharp": _mean(q["on_sharp"][sl][pit]),
            "mp_on_inner": _mean(q["on_inner"][sl][pit]),
            "mp_on_inner_hi": float((q["on_inner"][sl][pit] > 0.2).mean()) if pit.any() else np.nan,
            "mp_on_unsure": float(((self.onset[win] > 0.15) & (self.onset[win] < 0.6)).mean()),
            "mp_on_mass_per_note": float(self.onset[win].sum() / max(pit.sum(), 1)),
            "mp_rise": _mean(q["rise"][sl][pit]),
            "mp_fall": _mean(q["fall"][sl][pit]),
        }
        if of_line:  # what happens right before and after the line
            edge = int(round(EDGE_S / FRAME_S))
            a0, b0 = self.a[first], self.b[last]
            around = np.r_[np.arange(max(a0 - edge, 0), a0), np.arange(b0, min(b0 + edge, self.n))]
            around = around[~self.in_note[around]] if len(around) else around
            f["pt_voiced_edge"] = float(self.voiced[around].mean()) if len(around) else np.nan
            f["mp_pact_edge"] = float(self.pact[around].mean()) if len(around) else np.nan
            f["n_pos"] = notes[first, 0] / max(self.n * FRAME_S, 1.0)
            f["n_gap_before"] = min(notes[first, 0] - notes[first - 1, 1], MAX_GAP_S) if first > 0 else MAX_GAP_S
            f["n_gap_after"] = (min(notes[last + 1, 0] - notes[last, 1], MAX_GAP_S)
                                if last + 1 < len(notes) else MAX_GAP_S)
        else:        # the whole song: how much singing lies outside the notes
            outside = self.voiced & ~self.in_note
            f["pt_voiced_outside_share"] = float(outside.sum() / max(self.voiced.sum(), 1))
            f["mp_act_outside_share"] = float(self.pact[~self.in_note].sum() / max(self.pact.sum(), 1e-6))
            f["n_note_time_share"] = float(self.in_note.mean())
        return f


# ---------------------------------------------------------------------------
# What the conversion noted about its own work
# ---------------------------------------------------------------------------

def pipeline_features(numbers: dict[str, tuple]) -> dict[str, float]:
    """The numbers of ``pipeline_numbers`` as features (prefix ``lg_``)."""
    nan = float("nan")

    def has(name: str) -> bool:
        return name in numbers

    def num(name: str, index: int = 0) -> float:
        try:
            return float(numbers[name][index])
        except (KeyError, IndexError, TypeError, ValueError):
            return nan

    def share(part: float, whole: float) -> float:
        return part / max(whole, 1)

    def count(name: str) -> float:  # a step that had nothing to tell moved nothing
        return num(name) if has(name) else 0.0

    aligned = has(pn.REFERENCE_ALIGNMENT)
    segmented = has(pn.MODEL_SEGMENTATION)
    notes = num(pn.MODEL_SEGMENTATION, 0)
    words = num(pn.REFERENCE_ALIGNMENT, 1)
    per_word = aligned and words == words and words != 0
    language = numbers.get(pn.LANGUAGE_DETECTED)
    return {
        "lg_has_lyrics": float(aligned),
        "lg_has_synced": float(has(pn.SYNCED_LYRICS_FOUND)),
        "lg_synced_confirmed": (share(num(pn.SYNCED_LYRICS_CHECK, 0), num(pn.SYNCED_LYRICS_CHECK, 1))
                                if has(pn.SYNCED_LYRICS_CHECK) else nan),
        "lg_lines_at_lrc_time": (share(num(pn.LYRICS_ALIGNMENT, 0), num(pn.LYRICS_ALIGNMENT, 1))
                                 if has(pn.LYRICS_ALIGNMENT) else nan),
        # at most 1: for languages without spaces the aligned units are characters, the total whitespace words
        # (all training values are <= 1, so the cap changes none of them)
        "lg_words_aligned": min(share(num(pn.REFERENCE_ALIGNMENT, 0), words), 1.0) if aligned else nan,
        "lg_words_trimmed": count(pn.WORDS_TRIMMED) / words if per_word else nan,
        "lg_well_tracked": share(num(pn.MODEL_SEGMENTATION, 2), notes) if segmented else nan,
        "lg_notes_per_syllable": share(notes, num(pn.MODEL_SEGMENTATION, 3)) if segmented else nan,
        "lg_freestyle": share(num(pn.MODEL_SEGMENTATION, 1), notes) if segmented else nan,
        "lg_pitch_refined": share(num(pn.PITCH_REFINED), notes) if segmented and has(pn.PITCH_REFINED) else nan,
        "lg_pitch_kept": share(num(pn.PITCH_KEPT), notes) if segmented and has(pn.PITCH_KEPT) else nan,
        "lg_octave_moved": (share(count(pn.GLOBAL_CONSENSUS) + count(pn.OCTAVE_CONSISTENCY), notes)
                            if segmented else nan),
        "lg_score_easy": num(pn.GAME_SCORE, 0),
        "lg_score_medium": num(pn.GAME_SCORE, 1),
        "lg_score_hard": num(pn.GAME_SCORE, 2),
        "lg_lead_used": float(has(pn.LEAD_VOCAL_USED)),
        "lg_lead_keeps": num(pn.LEAD_VOCAL_USED) if has(pn.LEAD_VOCAL_USED) else num(pn.LEAD_VOCAL_UNUSED),
        "lg_lang_conf": num(pn.LANGUAGE_DETECTED, 1),
        "lg_lang_en": float(str(language[0]) == "en") if language else nan,
        "lg_words_moved_to_heard": count(pn.HEARD_WORD_STARTS) / words if per_word else nan,
        "lg_unpitched": (share(num(pn.UNPITCHED_NOTES, 0), num(pn.UNPITCHED_NOTES, 1))
                         if has(pn.UNPITCHED_NOTES) else 0.0),
        "lg_transcribed_again": count(pn.TRANSCRIBED_AGAIN),
        "lg_phoneme_starts": count(pn.PHONEME_WORD_STARTS) / words if per_word else nan,
    }


# ---------------------------------------------------------------------------
# One song
# ---------------------------------------------------------------------------

@dataclass
class ChartFeatures:
    """The feature vectors of one chart."""
    song: np.ndarray            # (len(SONG_FEATURES),) float32
    lines: np.ndarray           # (lines, len(LINE_FEATURES)) float32
    rated: np.ndarray           # (lines,) bool: the line has a note with a pitch (others are not rated)
    windows_ms: np.ndarray      # (lines, 2): the time window of each line


def chart_features(chart: Chart, f0_hz, f0_conf, rms, probs, onset,
                   numbers: dict[str, tuple] | None = None) -> ChartFeatures | None:
    """The features of a chart, or None for a chart without a note with a pitch."""
    notes = chart.notes
    if len(notes) == 0 or not (notes[:, 3] < 0.5).any():
        return None
    frames = SongFrames(f0_hz, f0_conf, rms, probs, onset, notes)
    of_song = frames.features(0, len(notes) - 1, 0.0, frames.n * FRAME_S, of_line=False)
    of_song.update(pipeline_features(numbers or {}))
    song = np.array([of_song.get(name, np.nan) for name in SONG_FEATURES], np.float32)
    windows = line_windows(notes, chart.spans)
    rows = []
    for (first, last), (w0, w1) in zip(chart.spans, windows):
        of_line = frames.features(first, last, w0 / 1000, w1 / 1000, of_line=True)
        rows.append([of_line.get(name, np.nan) for name in LINE_OWN_FEATURES])
    own = np.array(rows, np.float32).reshape(len(chart.spans), len(LINE_OWN_FEATURES))
    lines = np.concatenate([own, np.broadcast_to(song, (len(own), len(song)))], axis=1).astype(np.float32)
    rated = np.array([bool((notes[first:last + 1, 3] < 0.5).any()) for first, last in chart.spans], bool)
    return ChartFeatures(song, lines, rated, windows)


def is_number(value) -> bool:
    """Whether a value is a finite number."""
    return isinstance(value, (int, float)) and math.isfinite(value)
