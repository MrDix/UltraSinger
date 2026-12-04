"""The chart confidence model: a file of plain number arrays.

Two estimators share one file:

* lines: gradient-boosted trees give the probability that a chart line is a
  bad one (less than half of it agrees with a hand-made chart),
* song: the mean of a ridge regression and of gradient-boosted trees gives
  the agreement with a hand-made chart to expect, in percent.

The file is a numpy ``.npz`` archive read without pickle (each array is
checked before it is read, see ``modules.Pitcher.pitch_context._read_array``):
loading it never runs code, and predicting needs nothing but numpy. It also
holds the names of the features it was trained on, in their order, the
thresholds of the traffic light and of a doubtful line, and how it was made.
"""

from __future__ import annotations

import json
import os
import tempfile
import zipfile
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from modules.Confidence.features import FEATURE_SCHEMA, LINE_FEATURES, SONG_FEATURES

MODEL_KIND = "ultrasinger-chart-confidence"
MODEL_FORMAT = 1
DEFAULT_MODEL_FILE = "chart_confidence.npz"

_MAX_MODEL_BYTES = 64 * 1024 * 1024   # unpacked; a real model unpacks to about 1 MB
_MAX_TEXT_BYTES = 256 * 1024
_MAX_NODES = 2_000_000
_MAX_TREES = 20_000
_MAX_TREE_DEPTH = 64
_PREDICT_CELLS = 4_000_000            # rows x trees walked at once at most

GREEN, YELLOW, RED = "green", "yellow", "red"


@dataclass
class TreeEnsemble:
    """Gradient-boosted trees with one output, as arrays with one row per node.

    A node with ``feature`` -1 is a leaf and adds its ``value``. Any other
    node sends a row to its ``left`` child when the row's feature is at most
    ``threshold`` (a missing feature goes where ``missing_left`` says) and to
    its ``right`` child otherwise; a child always comes after its parent.
    The output is ``baseline`` plus the leaves the trees end in.
    """
    feature: np.ndarray
    threshold: np.ndarray
    left: np.ndarray
    right: np.ndarray
    missing_left: np.ndarray
    value: np.ndarray
    tree_root: np.ndarray
    baseline: float
    n_features: int

    def __post_init__(self):
        if np.size(self.feature) > _MAX_NODES or np.size(self.tree_root) > _MAX_TREES:
            raise ValueError("the model has more nodes or trees than any real one")
        self.feature = np.asarray(self.feature, dtype=np.int32)
        self.threshold = np.asarray(self.threshold, dtype=np.float64)
        self.left = np.asarray(self.left, dtype=np.int32)
        self.right = np.asarray(self.right, dtype=np.int32)
        self.missing_left = np.asarray(self.missing_left, dtype=bool)
        self.value = np.asarray(self.value, dtype=np.float64)
        self.tree_root = np.asarray(self.tree_root, dtype=np.int32)
        self.baseline = float(self.baseline)
        self._check()

    def _check(self) -> None:
        """Refuse arrays that are no trees: walking them must end and stay inside them."""
        nodes = len(self.feature)
        per_node = (self.threshold, self.left, self.right, self.missing_left, self.value)
        if any(a.ndim != 1 for a in (self.feature, *per_node, self.tree_root)):
            raise ValueError("the arrays of the model have a wrong shape")
        if nodes == 0 or any(len(a) != nodes for a in per_node) or len(self.tree_root) == 0:
            raise ValueError("the node arrays of the model differ in length")
        if not np.isfinite(self.baseline):
            raise ValueError("the model holds a number that is none")
        if self.tree_root.min() < 0 or self.tree_root.max() >= nodes:
            raise ValueError("a tree of the model starts outside of it")
        if self.feature.min() < -1 or self.feature.max() >= self.n_features:
            raise ValueError("a node of the model asks for a feature that does not exist")
        inner = self.feature >= 0
        index = np.arange(nodes)
        for child in (self.left, self.right):
            if (child[inner] <= index[inner]).any() or (child[inner] >= nodes).any():
                raise ValueError("a node of the model leads outside of its tree")
        if np.isnan(self.threshold[inner]).any() or not np.isfinite(self.value[~inner]).all():
            raise ValueError("the model holds a number that is none")
        depth = [0] * nodes  # a child comes after its parent, so one pass in order gives the depths
        left, right = self.left.tolist(), self.right.tolist()
        for parent in np.flatnonzero(inner).tolist():
            below = depth[parent] + 1
            depth[left[parent]] = max(depth[left[parent]], below)
            depth[right[parent]] = max(depth[right[parent]], below)
        self._depth = max(depth)
        if self._depth > _MAX_TREE_DEPTH:
            raise ValueError("a tree of the model is too deep")

    def predict(self, rows: np.ndarray) -> np.ndarray:
        """The output per row (rows x features; NaN is a missing feature)."""
        rows = np.asarray(rows, dtype=np.float64)
        if rows.ndim != 2 or rows.shape[1] != self.n_features:
            raise ValueError(f"the features need {self.n_features} columns")
        out = np.empty(len(rows), dtype=np.float64)
        chunk = max(1, _PREDICT_CELLS // len(self.tree_root))
        for a in range(0, len(rows), chunk):
            x = rows[a:a + chunk]
            at = np.arange(len(x))[:, None]
            node = np.broadcast_to(self.tree_root, (len(x), len(self.tree_root))).copy()
            for _ in range(self._depth):
                asked = self.feature[node]
                inner = asked >= 0
                if not inner.any():
                    break
                value = x[at, np.maximum(asked, 0)]
                go_left = np.where(np.isnan(value), self.missing_left[node], value <= self.threshold[node])
                node = np.where(inner, np.where(go_left, self.left[node], self.right[node]), node)
            out[a:a + len(x)] = self.baseline + self.value[node].sum(axis=1)
        return out

    def arrays(self, prefix: str) -> dict[str, np.ndarray]:
        return {prefix + "feature": self.feature.astype(np.int16), prefix + "threshold": self.threshold,
                prefix + "left": self.left, prefix + "right": self.right,
                prefix + "missing_left": self.missing_left, prefix + "value": self.value,
                prefix + "tree_root": self.tree_root, prefix + "baseline": np.array([self.baseline])}


@dataclass
class LinearModel:
    """A ridge regression on standardised features: a missing feature takes
    the ``median`` of the training songs, then ``(x - mean) / scale`` weighs
    in with ``coef``."""
    median: np.ndarray
    mean: np.ndarray
    scale: np.ndarray
    coef: np.ndarray
    intercept: float

    def __post_init__(self):
        self.median, self.mean, self.scale, self.coef = (
            np.asarray(a, dtype=np.float64) for a in (self.median, self.mean, self.scale, self.coef))
        self.intercept = float(self.intercept)
        arrays = (self.median, self.mean, self.scale, self.coef)
        if any(a.ndim != 1 or len(a) != len(self.coef) or not np.isfinite(a).all() for a in arrays):
            raise ValueError("the arrays of the linear model have a wrong shape or hold a number that is none")
        if len(self.coef) == 0 or (self.scale <= 0).any() or not np.isfinite(self.intercept):
            raise ValueError("the linear model cannot be used")

    def predict(self, rows: np.ndarray) -> np.ndarray:
        rows = np.asarray(rows, dtype=np.float64)
        if rows.ndim != 2 or rows.shape[1] != len(self.coef):
            raise ValueError(f"the features need {len(self.coef)} columns")
        filled = np.where(np.isfinite(rows), rows, self.median)
        return self.intercept + ((filled - self.mean) / self.scale) @ self.coef


_TREE_ARRAYS = {"feature": "i", "threshold": "f", "left": "i", "right": "i", "missing_left": "b", "value": "f",
                "tree_root": "i", "baseline": "f"}
_LINEAR_ARRAYS = ("median", "mean", "scale", "coef", "intercept")


@dataclass
class ChartConfidenceModel:
    line_trees: TreeEnsemble        # raw output: the log-odds that a line is a bad one
    song_trees: TreeEnsemble        # agreement in percent
    song_linear: LinearModel        # agreement in percent
    red_below: float                # a song with at most this expected agreement is red
    yellow_below: float             # ... and with at most this one yellow
    line_flag: float                # a line with at least this probability of being bad is doubtful
    info: dict = field(default_factory=dict)

    def __post_init__(self):
        self.red_below, self.yellow_below, self.line_flag = (
            float(self.red_below), float(self.yellow_below), float(self.line_flag))
        if (self.line_trees.n_features != len(LINE_FEATURES) or self.song_trees.n_features != len(SONG_FEATURES)
                or len(self.song_linear.coef) != len(SONG_FEATURES)):
            raise ValueError("the model is made for another number of features")
        if not (np.isfinite([self.red_below, self.yellow_below, self.line_flag]).all()
                and self.red_below <= self.yellow_below and 0 < self.line_flag < 1):
            raise ValueError("the thresholds of the model cannot be used")

    def song_agreement(self, song: np.ndarray) -> float:
        """The expected agreement of a chart with a hand-made one, in percent."""
        row = np.asarray(song, np.float32).reshape(1, -1)
        value = 0.5 * (self.song_trees.predict(row)[0] + self.song_linear.predict(row)[0])
        return float(np.clip(value, 0.0, 100.0))

    def line_risk(self, lines: np.ndarray) -> np.ndarray:
        """Per line the probability that it is a bad one."""
        lines = np.asarray(lines, np.float32)
        if len(lines) == 0:
            return np.zeros(0)
        return 1.0 / (1.0 + np.exp(-self.line_trees.predict(lines)))

    def light(self, agreement: float) -> str:
        if agreement <= self.red_below:
            return RED
        return YELLOW if agreement <= self.yellow_below else GREEN

    def save(self, path: str | Path) -> None:
        """Write the model file through a temporary file put in its place in one step."""
        path = Path(path)
        handle, tmp = tempfile.mkstemp(dir=path.parent, prefix=path.name + ".", suffix=".part")
        try:
            with os.fdopen(handle, "wb") as f:  # a file object, so numpy does not append ".npz" to the name
                np.savez_compressed(
                    f, kind=np.array(MODEL_KIND), format=np.array(MODEL_FORMAT, dtype=np.int64),
                    schema=np.array(FEATURE_SCHEMA, dtype=np.int64),
                    line_features=np.array(LINE_FEATURES), song_features=np.array(SONG_FEATURES),
                    **self.line_trees.arrays("line_"), **self.song_trees.arrays("song_"),
                    linear_median=self.song_linear.median, linear_mean=self.song_linear.mean,
                    linear_scale=self.song_linear.scale, linear_coef=self.song_linear.coef,
                    linear_intercept=np.array([self.song_linear.intercept]),
                    thresholds=np.array([self.red_below, self.yellow_below, self.line_flag]),
                    info=np.array(json.dumps(_plain(self.info))),
                )
            os.replace(tmp, path)
        except BaseException:
            try:
                os.unlink(tmp)
            except OSError:
                pass
            raise


def _plain(value):
    """numpy scalars -> Python numbers, so the model's info is plain JSON."""
    if isinstance(value, dict):
        return {str(k): _plain(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_plain(v) for v in value]
    if isinstance(value, np.generic):
        return value.item()
    return value


def load_model(path: str | Path) -> ChartConfidenceModel:
    """Read a model file. Raises ValueError for a file that is none, or one
    made for other features than this version computes."""
    from modules.Pitcher.pitch_context import _read_array  # the checked reader of model archives

    try:
        with zipfile.ZipFile(str(path)) as archive:
            if sum(entry.file_size for entry in archive.infolist()) > _MAX_MODEL_BYTES:
                raise ValueError("too large")
            kind = _read_array(archive, "kind", "U", 0, _MAX_TEXT_BYTES)
            file_format = _read_array(archive, "format", "i", 0, _MAX_TEXT_BYTES)
            if str(kind[()]) != MODEL_KIND or int(file_format[()]) != MODEL_FORMAT:
                raise ValueError(f"not format {MODEL_FORMAT}")
            schema = int(_read_array(archive, "schema", "i", 0, _MAX_TEXT_BYTES)[()])
            line_features = _read_array(archive, "line_features", "U", 1, _MAX_TEXT_BYTES)
            song_features = _read_array(archive, "song_features", "U", 1, _MAX_TEXT_BYTES)
            if (schema != FEATURE_SCHEMA or tuple(str(n) for n in line_features) != LINE_FEATURES
                    or tuple(str(n) for n in song_features) != SONG_FEATURES):
                raise ValueError("made for other features than this version computes; train a new one")

            def trees(prefix: str, n_features: int) -> TreeEnsemble:
                a = {name: _read_array(archive, prefix + name, kind_, 1, _MAX_MODEL_BYTES)
                     for name, kind_ in _TREE_ARRAYS.items()}
                if a["baseline"].shape != (1,):
                    raise ValueError("the model needs one baseline per estimator")
                a["baseline"] = float(a["baseline"][0])
                return TreeEnsemble(**a, n_features=n_features)

            linear = {name: _read_array(archive, "linear_" + name, "f", 1, _MAX_MODEL_BYTES)
                      for name in _LINEAR_ARRAYS}
            thresholds = _read_array(archive, "thresholds", "f", 1, _MAX_TEXT_BYTES)
            if linear["intercept"].shape != (1,) or thresholds.shape != (3,):
                raise ValueError("the arrays of the model have a wrong shape")
            linear["intercept"] = float(linear["intercept"][0])
            info = {}
            if "info.npy" in archive.namelist():
                info = json.loads(str(_read_array(archive, "info", "U", 0, _MAX_TEXT_BYTES)[()]))
            return ChartConfidenceModel(
                line_trees=trees("line_", len(LINE_FEATURES)), song_trees=trees("song_", len(SONG_FEATURES)),
                song_linear=LinearModel(**linear), red_below=thresholds[0], yellow_below=thresholds[1],
                line_flag=thresholds[2], info=info if isinstance(info, dict) else {})
    except Exception as e:  # noqa: BLE001 - whatever a file makes the readers raise, it is no model
        raise ValueError(f"{path} is not a chart confidence model file ({e!r})") from e


# ---------------------------------------------------------------------------
# From a model repository
# ---------------------------------------------------------------------------

CACHE_KIND = "chart-confidence"


def _check_loads(file: Path) -> None:
    try:
        load_model(file)
    except Exception as e:  # noqa: BLE001 - any failure means the file is no usable model
        raise ValueError(f"the downloaded file is not a chart confidence model ({type(e).__name__})") from e


MISSING_SUFFIX = ".missing"
MISSING_TTL_S = 3600  # how long the answer "the repository has no model" is remembered


def _token_tag(token: str | None) -> str:
    """Which token a 404 was seen with, without keeping the token (a private
    repository answers 404 to a request without a valid one)."""
    import hashlib

    return hashlib.sha256(token.encode("utf-8")).hexdigest()[:16] if token else "none"


def _missing_remembered(marker: Path, token: str | None) -> bool:
    import time

    try:
        age = time.time() - marker.stat().st_mtime
        # a few seconds ahead is the file system's clock or its time stamp resolution, not a marker from the future
        return -60 <= age < MISSING_TTL_S and marker.read_text(encoding="utf-8").strip() == _token_tag(token)
    except (OSError, ValueError):
        return False


def _note_missing(marker: Path | None, token: str | None) -> None:
    """Remember that the repository has no model file (best effort)."""
    if marker is None:
        return
    try:
        marker.parent.mkdir(parents=True, exist_ok=True)
        marker.write_text(_token_tag(token), encoding="utf-8")
    except OSError:
        pass


def _forget_missing(marker: Path) -> None:
    try:
        marker.unlink(missing_ok=True)
    except OSError:
        pass


def fetch_chart_confidence_model(repo: str, token: str | None = None, cache: Path | None = None,
                                 reasons: list[str] | None = None) -> str | None:
    """Local path of the (cached) model ``chart_confidence.npz`` in the root of
    the repository ``owner/repo``, or ``None`` (see ``modules.repository.fetch_file``).

    The chart is rated by default, so many repositories of a segmentation
    model will have no such file. While no copy is cached, that is asked
    first and is no warning (the caller tells in one line that there is no
    model). The answer "no such file" is remembered for an hour together with
    the token it was given to (a marker next to the cache location), so that
    conversions do not ask the repository each time; another token asks
    again. Without a network and without a cached copy there is nothing to
    fall back to either: ``None`` without a warning of its own. For a ``None``
    of this function itself, the reason is appended to ``reasons`` (for the
    caller's one line). Everything else is left to ``fetch_file``, which warns
    and uses the cached copy if there is one.
    """
    import urllib.error

    from modules import repository

    token = token or os.environ.get(repository.TOKEN_ENV) or None
    missing = None
    told = reasons if reasons is not None else []
    try:
        owner, name, path = repository.parse_repo_spec(repo, DEFAULT_MODEL_FILE)
        cached = repository.cache_path(cache or repository.cache_root() / "models", owner, name, path, CACHE_KIND)
        marker = cached.with_name(cached.name + MISSING_SUFFIX)
        if cached.is_file():
            _forget_missing(marker)
        else:
            missing = marker
            if _missing_remembered(marker, token):
                told.append(f"it had no {DEFAULT_MODEL_FILE} when asked less than an hour ago")
                return None
            repository.remote_file(owner, name, path, token)
            _forget_missing(marker)
    except urllib.error.HTTPError as e:
        if e.code == 404:
            _note_missing(missing, token)
            told.append(f"it has no {DEFAULT_MODEL_FILE} "
                        + ("(or may not be read with this access token)" if token
                           else "(a private repository needs an access token)"))
            return None
    except (urllib.error.URLError, OSError) as e:
        if missing is not None:  # no network and no cached copy: nothing fetch_file could fall back to
            told.append(f"it could not be reached ({repository.describe_error(e)})")
            return None
    except Exception:  # noqa: BLE001 - a reference that is none and the like: fetch_file tells
        pass
    return repository.fetch_file(repo, DEFAULT_MODEL_FILE, "chart confidence model",
                                 check=lambda file: _check_loads(file), token=token, cache=cache,
                                 kind=CACHE_KIND)
