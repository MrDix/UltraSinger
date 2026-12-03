"""Tiny synthetic charts, frames and models for the chart confidence tests."""

from __future__ import annotations

import numpy as np

from modules.Confidence.chart_confidence import SegmentationFrames
from modules.Confidence.features import FRAME_S, LINE_FEATURES, SONG_FEATURES
from modules.Confidence.model import ChartConfidenceModel, LinearModel, TreeEnsemble

CHART = """#TITLE:Test
#ARTIST:Nobody
#VERSION:1.2.0
#BPM:150
#GAP:1000
: 0 4 12 one_
: 4 4 14 two_
: 10 6 12 three
- 18
: 20 4 16 four_
F 24 4 16 five_
: 30 4 14 six
- 40
F 44 4 0 spo
F 48 4 0 ken
E
""".replace("_", " ")  # (a word ends with a space, written as _ here)
# BPM 150: one beat is 100 ms, so beat b starts at 1 s + b * 0.1 s


def write_chart(folder, text: str = CHART, name: str = "Nobody - Test.txt"):
    path = folder / name
    path.write_bytes(text.encode("utf-8"))
    return path


def frames_for(seconds: float = 8.0, pitch_hz: float = 261.63, sung=((1.0, 2.6), (3.0, 4.4))):
    """Pitch track and model output of a vocal that is sung on ``pitch_hz`` in the spans ``sung``."""
    n = int(round(seconds / FRAME_S))
    t = (np.arange(n) + 0.5) * FRAME_S
    active = np.zeros(n, bool)
    for start, end in sung:
        active |= (t >= start) & (t < end)
    f0_hz = np.where(active, pitch_hz, 0.0)
    f0_conf = np.where(active, 0.95, 0.1)
    probs = np.where(active[:, None], [0.05, 0.9, 0.05], [0.9, 0.05, 0.05]).astype(np.float32)
    onset = np.full(n, 0.02, np.float32)
    rms = np.where(active, 0.1, 0.001).astype(np.float32)
    return t, f0_hz, f0_conf, SegmentationFrames(probs, onset, rms)


class Pitched:
    """Stands for the pitch data of the conversion (times, frequencies, confidence)."""

    def __init__(self, times, frequencies, confidence):
        self.times, self.frequencies, self.confidence = list(times), list(frequencies), list(confidence)


def stump(n_features: int, feature: int, threshold: float, left: float, right: float, baseline: float = 0.0,
          missing_left: bool = True) -> TreeEnsemble:
    """One tree with one split."""
    return TreeEnsemble(feature=[feature, -1, -1], threshold=[threshold, 0, 0], left=[1, 0, 0], right=[2, 0, 0],
                        missing_left=[missing_left, False, False], value=[0, left, right], tree_root=[0],
                        baseline=baseline, n_features=n_features)


def tiny_model(red_below: float = 70.0, yellow_below: float = 80.0, line_flag: float = 0.5) -> ChartConfidenceModel:
    """Lines: bad (log-odds +2) when less than half of the sung pitch is within a
    semitone of the notes, else good (-2). Song: 60 + 30 x the same share, from
    both halves of the song estimator."""
    hit_line = LINE_FEATURES.index("pt_hit1")
    hit_song = SONG_FEATURES.index("pt_hit1")
    zeros, ones = np.zeros(len(SONG_FEATURES)), np.ones(len(SONG_FEATURES))
    coef = zeros.copy()
    coef[hit_song] = 30.0
    return ChartConfidenceModel(
        line_trees=stump(len(LINE_FEATURES), hit_line, 0.5, 2.0, -2.0),
        song_trees=stump(len(SONG_FEATURES), hit_song, 0.5, 60.0, 90.0),
        song_linear=LinearModel(median=zeros, mean=zeros, scale=ones, coef=coef, intercept=60.0),
        red_below=red_below, yellow_below=yellow_below, line_flag=line_flag,
        info={"trained_on": "2000-01-01", "songs": 3, "lines": 9})
