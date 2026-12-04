"""Rate a finished chart: the expected agreement with a hand-made chart, a
traffic light for the song and the chart lines that are doubtful.

``estimate`` reads the chart the conversion wrote and never changes it. The
result goes to the log and into a small JSON file next to the chart
(``<chart name> [Confidence].json``), which a tool or the user can read to
find the lines worth a look.
"""

from __future__ import annotations

import json
import os
import tempfile
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from modules.Confidence.features import (
    FEATURE_SCHEMA, Chart, chart_features, on_frame_grid, read_chart,
)
from modules.Confidence.model import ChartConfidenceModel, load_model
from modules.console_colors import (
    ULTRASINGER_HEAD, blue_highlighted, bright_green_highlighted, gold_highlighted, red_highlighted,
)

SIDECAR_SCHEMA = 1
SIDECAR_SUFFIX = " [Confidence].json"
MAX_LINES_IN_LOG = 12


@dataclass
class SegmentationFrames:
    """What the segmentation model saw on the vocal stem, per 16 ms frame."""
    probs: np.ndarray   # (frames, 3): none / pitched note / freestyle
    onset: np.ndarray   # (frames,): a note starts here
    rms: np.ndarray     # (frames,): loudness of the vocal stem


@dataclass
class LineConfidence:
    line: int               # number of the line in the chart, from 1
    start_beat: int
    start_s: float
    end_s: float
    risk: float | None      # probability that the line is a bad one; None for a line without a pitched note
    doubtful: bool
    text: str               # its first words


@dataclass
class ChartConfidence:
    agreement_pct: float
    light: str
    lines: list[LineConfidence]
    red_at_most: float
    yellow_at_most: float
    doubtful_from: float
    model_info: dict = field(default_factory=dict)

    @property
    def doubtful(self) -> list[LineConfidence]:
        return [line for line in self.lines if line.doubtful]

    @property
    def rated(self) -> int:
        return sum(1 for line in self.lines if line.risk is not None)

    def summary(self) -> str:
        """One line for the settings info file."""
        return (f"{self.agreement_pct:.0f}% agreement with a hand-made chart expected ({self.light}), "
                f"{len(self.doubtful)} of {self.rated} lines doubtful")

    def as_json(self, chart_name: str) -> dict:
        return {
            "schema": SIDECAR_SCHEMA,
            "chart": chart_name,
            "agreement_pct": round(self.agreement_pct, 1),
            "light": self.light,
            "thresholds": {"red_at_most": round(self.red_at_most, 2), "yellow_at_most": round(self.yellow_at_most, 2),
                           "doubtful_line_from": round(self.doubtful_from, 3)},
            "lines_rated": self.rated,
            "lines_doubtful": len(self.doubtful),
            "lines": [{"line": line.line, "start_beat": line.start_beat, "start_s": round(line.start_s, 3),
                       "end_s": round(line.end_s, 3),
                       "risk": None if line.risk is None else round(line.risk, 4),
                       "doubtful": line.doubtful, "text": line.text} for line in self.lines],
            "model": {"feature_schema": FEATURE_SCHEMA,
                      **{key: self.model_info[key] for key in ("trained_on", "songs", "lines")
                         if key in self.model_info}},
        }


def rate(chart: Chart, model: ChartConfidenceModel, f0_hz, f0_conf, frames: SegmentationFrames,
         numbers: dict[str, tuple] | None = None) -> ChartConfidence | None:
    """Rate a chart; None for a chart without a note with a pitch."""
    features = chart_features(chart, f0_hz, f0_conf, frames.rms, frames.probs, frames.onset, numbers)
    if features is None:
        return None
    agreement = model.song_agreement(features.song)
    risks = model.line_risk(features.lines)
    lines = []
    for i, (first, last) in enumerate(chart.spans):
        risk = float(risks[i]) if features.rated[i] and np.isfinite(risks[i]) else None
        lines.append(LineConfidence(
            line=i + 1, start_beat=int(chart.beats[first]), start_s=float(chart.notes[first, 0]),
            end_s=float(chart.notes[last, 1]), risk=risk,
            doubtful=risk is not None and risk >= model.line_flag, text=chart.line_text(i)))
    return ChartConfidence(agreement, model.light(agreement), lines, model.red_below, model.yellow_below,
                           model.line_flag, model.info)


def sidecar_path(txt_path: str | Path) -> Path:
    txt_path = Path(txt_path)
    return txt_path.with_name(txt_path.stem + SIDECAR_SUFFIX)


def write_sidecar(txt_path: str | Path, result: ChartConfidence) -> Path:
    """Write the result next to the chart (through a temporary file put in its place in one step)."""
    target = sidecar_path(txt_path)
    handle, tmp = tempfile.mkstemp(dir=target.parent, prefix=target.name + ".", suffix=".part")
    try:
        with os.fdopen(handle, "w", encoding="utf-8", newline="\n") as f:
            json.dump(result.as_json(Path(txt_path).name), f, ensure_ascii=False, indent=1)
            f.write("\n")
        os.replace(tmp, target)
    except BaseException:
        try:
            os.unlink(tmp)
        except OSError:
            pass
        raise
    return target


def _coloured(light: str) -> str:
    colour = {"green": bright_green_highlighted, "yellow": gold_highlighted, "red": red_highlighted}.get(light)
    return colour(light) if colour else light


def print_summary(result: ChartConfidence) -> None:
    print(f"{ULTRASINGER_HEAD} Chart confidence: about {blue_highlighted(f'{result.agreement_pct:.0f}%')} "
          f"agreement with a hand-made chart expected - {_coloured(result.light)}")
    doubtful = result.doubtful
    if not doubtful:
        print(f"{ULTRASINGER_HEAD} Chart confidence: none of the {result.rated} lines is doubtful")
        return
    shown = ", ".join(f"{line.line} \"{line.text}\"" for line in doubtful[:MAX_LINES_IN_LOG])
    more = f" and {len(doubtful) - MAX_LINES_IN_LOG} more" if len(doubtful) > MAX_LINES_IN_LOG else ""
    print(f"{ULTRASINGER_HEAD} Chart confidence: {blue_highlighted(str(len(doubtful)))} of {result.rated} "
          f"lines are doubtful (line number and first words): {shown}{more}")


def estimate(txt_path: str, model_path: str, pitched_data, frames: SegmentationFrames | None,
             numbers: dict[str, tuple] | None = None, sidecar: bool = True) -> ChartConfidence | str:
    """Rate the chart ``txt_path``, tell the result and write it next to the chart.

    ``pitched_data`` is the conversion's general pitch track (``process_data.pitched_data``)
    (times, frequencies, confidence), ``frames`` what the segmentation model
    saw. Returns the result, or the reason why there is none (also told).
    Never raises and never changes the chart.
    """
    try:
        reason = None
        chart = model = None
        if frames is None:
            reason = "the notes are not from a segmentation model"
        elif pitched_data is None or not on_frame_grid(pitched_data.times):
            reason = "the pitch track of the vocal has other frames than the estimator knows (it needs SwiftF0)"
        elif not model_path or not os.path.isfile(model_path):
            reason = f"model file not found: {model_path}"
        else:
            try:
                model = load_model(model_path)
            except ValueError as e:
                reason = str(e)
        if reason is None:
            chart = read_chart(txt_path)
            if chart is None:
                reason = "the chart has no notes the estimator can rate"
        result = None
        if reason is None:
            result = rate(chart, model, pitched_data.frequencies, pitched_data.confidence, frames, numbers)
            if result is None:
                reason = "the chart has no note with a pitch"
        if result is None:
            print(f"{ULTRASINGER_HEAD} Chart confidence: not estimated - {reason}")
            return f"not estimated - {reason}"
        print_summary(result)
        if sidecar:
            try:
                write_sidecar(txt_path, result)
            except OSError as e:
                print(f"{ULTRASINGER_HEAD} {gold_highlighted('Warning:')} the chart confidence file could not be "
                      f"written ({e!r})")
        return result
    except Exception as e:  # noqa: BLE001 - a rating of the chart must never cost the chart
        print(f"{ULTRASINGER_HEAD} {gold_highlighted('Warning:')} the chart confidence could not be estimated "
              f"({e!r})")
        return f"not estimated - failed ({e!r})"
