"""Train the chart confidence model from feature tables of generated charts.

The chart confidence estimator (``--chart_confidence_model``, see
docs/chart-confidence.md) rates a chart the conversion wrote without any
reference chart. It learns from charts that were generated for songs with a
hand-made reference chart: each generated chart is described by the features
of ``modules.Confidence.features`` and by how well it agrees with its
reference. This tool takes two such tables, measures the estimator by cross
validation, derives the thresholds of the traffic light from the
cross-validated predictions and writes the model file::

    python tools/train_chart_confidence.py --songs songs.npz --lines lines.npz --out D:/Models/chart_confidence.npz

Both tables are numpy ``.npz`` files:

* songs: ``X`` (songs x features), ``names`` (feature names), ``id``,
  ``fold`` (cross-validation group of the song; its lines are of the same group) and the target
  ``chart_agreement_pct`` (see tools/chart_benchmark.py). Optional
  ``my_recall``: the same number measured again when the table was built; a
  song where the two differ by more than ``--max-target-mismatch`` is left
  out (its reference chart did not line up the same way both times).
* lines: ``X``, ``names``, ``id`` (the song) and the target ``f1``:
  the F1 of the line against the reference chart in percent (pitch within one
  semitone, octaves ignored, on a 10 ms grid, as ``chart_metrics`` of
  tools/chart_benchmark.py). A line where the generated chart has notes and
  the reference has none has an F1 of 0; NaN marks a line without a pitched
  note, which is not rated.

A generated chart must come from a conversion whose segmentation model never
saw the song (train several models on parts of the library and convert each
song with a model that did not have it), or the estimator learns what a chart
of a known song looks like. Columns the tables have beyond the features of
this version are ignored; a feature that is missing stops the training.

Everything this tool writes is derived from your song library: keep it
outside this repository.
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

from modules.Confidence.features import FEATURE_SCHEMA, LINE_FEATURES, SONG_FEATURES  # noqa: E402
from modules.Confidence.model import ChartConfidenceModel, LinearModel, TreeEnsemble  # noqa: E402

SONG_TARGET = "chart_agreement_pct"
LINE_TARGET = "f1"
BAD_LINE_F1 = 50.0          # a line with less agreement than this is a bad one
WORST_SHARE = 0.2           # "red": the share of the songs with the lowest expected agreement
YELLOW_SHARE = 0.4          # "yellow": up to this share
LINE_FLAG = 0.5             # a line is doubtful from this probability of being bad
RIDGE_ALPHA = 10.0
SONG_TREES = dict(max_iter=300, learning_rate=0.04, max_leaf_nodes=6, min_samples_leaf=15, l2_regularization=1.0,
                  random_state=0)
LINE_TREES = dict(max_iter=400, learning_rate=0.06, max_leaf_nodes=31, min_samples_leaf=40, l2_regularization=1.0,
                  random_state=0)
MIN_TRAINING_SONGS = 100
EXPORT_TOLERANCE = 1e-6


def require_outside_repo(path: Path, what: str) -> Path:
    """Refuse locations inside the repository (library-derived data must stay private)."""
    try:
        path.resolve().relative_to(REPO.resolve())
    except ValueError:
        return path
    raise SystemExit(f"the {what} must be outside the repository (it holds data derived from your library)")


# ---------------------------------------------------------------------------
# Tables
# ---------------------------------------------------------------------------

def _columns(table: dict, wanted: tuple[str, ...], what: str) -> np.ndarray:
    names = [str(n) for n in table["names"]]
    missing = [n for n in wanted if n not in names]
    if missing:
        raise SystemExit(f"the {what} table lacks the features {missing[:5]}{' ...' if len(missing) > 5 else ''}: "
                         f"it was built for other features than this version computes")
    return np.asarray(table["X"], np.float32)[:, [names.index(n) for n in wanted]]


def load_tables(songs_file: Path, lines_file: Path, max_mismatch: float | None = 1.0, log=print) -> dict:
    """The training data: song matrix, line matrix (line features + the features
    of the line's song), targets and folds."""
    songs = dict(np.load(songs_file, allow_pickle=False))
    lines = dict(np.load(lines_file, allow_pickle=False))
    song_ids = np.array([str(i) for i in songs["id"]])
    keep = np.isfinite(songs[SONG_TARGET])
    if max_mismatch is not None and "my_recall" in songs:
        off = np.abs(songs["my_recall"] - songs[SONG_TARGET]) > max_mismatch
        if (off & keep).any():
            log(f"{int((off & keep).sum())} songs left out: their target differs from the one measured when the "
                f"table was built ({', '.join(song_ids[off & keep][:10])})")
        keep &= ~off
    song_x = _columns(songs, tuple(n for n in SONG_FEATURES), "songs")[keep]
    row_of = {sid: i for i, sid in enumerate(song_ids[keep])}
    line_ids = np.array([str(i) for i in lines["id"]])
    f1 = np.asarray(lines[LINE_TARGET], np.float64)
    rated = np.isfinite(f1) & np.array([sid in row_of for sid in line_ids])
    own = _columns(lines, tuple(n for n in LINE_FEATURES if not n.startswith("sc_")), "lines")[rated]
    song_of_line = np.array([row_of[sid] for sid in line_ids[rated]], dtype=int)
    return {
        "song_x": song_x, "song_y": np.asarray(songs[SONG_TARGET], np.float64)[keep],
        "song_fold": np.asarray(songs["fold"])[keep], "song_id": song_ids[keep],
        "line_x": np.concatenate([own, song_x[song_of_line]], axis=1),
        # (a line is of the fold of its song, whatever the lines table says: a line must never be
        # rated by an estimator that saw other lines of the same song)
        "line_bad": (f1[rated] < BAD_LINE_F1).astype(int), "line_fold": np.asarray(songs["fold"])[keep][song_of_line],
        "line_song": song_of_line,
    }


# ---------------------------------------------------------------------------
# Estimators
# ---------------------------------------------------------------------------

def fit_lines(x: np.ndarray, bad: np.ndarray, params: dict | None = None):
    from sklearn.ensemble import HistGradientBoostingClassifier

    return HistGradientBoostingClassifier(**(params or LINE_TREES)).fit(x, bad)


def fit_song(x: np.ndarray, y: np.ndarray, params: dict | None = None):
    """(trees, ridge pipeline); a song's expected agreement is the mean of the two."""
    from sklearn.ensemble import HistGradientBoostingRegressor
    from sklearn.impute import SimpleImputer
    from sklearn.linear_model import Ridge
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    trees = HistGradientBoostingRegressor(**(params or SONG_TREES)).fit(x, y)
    # (in double precision: with the table's single precision the regression would compute in it,
    # and the exported model, which computes in double precision, would differ in the fifth digit)
    ridge = make_pipeline(SimpleImputer(strategy="median", keep_empty_features=True), StandardScaler(),
                          Ridge(alpha=RIDGE_ALPHA)).fit(np.asarray(x, np.float64), y)
    return trees, ridge


def predict_song(models, x: np.ndarray) -> np.ndarray:
    """The song estimate, clipped to 0..100 like ``ChartConfidenceModel.song_agreement`` at runtime,
    so thresholds and their statistics are derived from the values the conversion will see."""
    return np.clip(0.5 * (models[0].predict(x) + models[1].predict(np.asarray(x, np.float64))), 0.0, 100.0)


def cross_validate(data: dict, line_params: dict | None = None, song_params: dict | None = None, log=print) -> dict:
    """Out-of-fold predictions: every song and line is rated by estimators that never saw its fold."""
    line_risk = np.full(len(data["line_bad"]), np.nan)
    song_pred = np.full(len(data["song_y"]), np.nan)
    for fold in np.unique(data["song_fold"]):
        test_lines, test_songs = data["line_fold"] == fold, data["song_fold"] == fold
        if test_lines.any() and len(np.unique(data["line_bad"][~test_lines])) == 2:
            lines = fit_lines(data["line_x"][~test_lines], data["line_bad"][~test_lines], line_params)
            line_risk[test_lines] = lines.predict_proba(data["line_x"][test_lines])[:, 1]
        songs = fit_song(data["song_x"][~test_songs], data["song_y"][~test_songs], song_params)
        song_pred[test_songs] = predict_song(songs, data["song_x"][test_songs])
        log(f"  fold {fold}: {int(test_songs.sum())} songs, {int(test_lines.sum())} lines rated")
    return {"line_risk": line_risk, "song_pred": song_pred}


def _auc(positive: np.ndarray, score: np.ndarray) -> float | None:
    from sklearn.metrics import roc_auc_score

    ok = np.isfinite(score)
    if ok.sum() < 2 or len(np.unique(positive[ok])) < 2:
        return None
    return float(roc_auc_score(positive[ok], score[ok]))


def measure(data: dict, oof: dict, worst_share: float = WORST_SHARE, yellow_share: float = YELLOW_SHARE,
            line_flag: float = LINE_FLAG) -> dict:
    """What the cross validation shows, and the thresholds it gives."""
    from scipy.stats import spearmanr

    y, pred = data["song_y"], oof["song_pred"]
    worst = (y <= np.percentile(y, 100 * worst_share)).astype(int)
    red_below = float(np.percentile(pred, 100 * worst_share))
    yellow_below = float(np.percentile(pred, 100 * yellow_share))
    red, yellow = pred <= red_below, (pred > red_below) & (pred <= yellow_below)
    green = pred > yellow_below

    def band(mask):
        return {"songs": int(mask.sum()), "worst_pct": round(100 * float(worst[mask].mean()), 1) if mask.any() else None,
                "agreement_median": round(float(np.median(y[mask])), 1) if mask.any() else None}

    bad, risk = data["line_bad"], oof["line_risk"]
    ok = np.isfinite(risk)
    flagged = ok & (risk >= line_flag)
    return {
        "songs": {
            "auc_worst": _auc(worst, -pred), "spearman": float(spearmanr(y, pred)[0]),
            "mean_abs_error": float(np.mean(np.abs(pred - y))), "bias": float(np.mean(pred - y)),
            "worst_share": worst_share, "worst_agreement_at_most": float(np.percentile(y, 100 * worst_share)),
            "red_at_most": red_below, "yellow_at_most": yellow_below,
            "red": band(red), "yellow": band(yellow), "green": band(green),
            "worst_found_by_red_pct": round(100 * float(worst[red].sum() / max(worst.sum(), 1)), 1),
        },
        "lines": {
            "auc_bad": _auc(bad, risk), "bad_pct": round(100 * float(bad.mean()), 1),
            "mean_risk_pct": round(100 * float(risk[ok].mean()), 1) if ok.any() else None,
            "flag_from": line_flag, "flagged_pct": round(100 * float(flagged.mean()), 1),
            "flagged_bad_pct": round(100 * float(bad[flagged].mean()), 1) if flagged.any() else None,
            "bad_found_pct": round(100 * float(bad[flagged].sum() / max(bad.sum(), 1)), 1),
        },
    }


# ---------------------------------------------------------------------------
# Export
# ---------------------------------------------------------------------------

def export_trees(estimator, n_features: int) -> TreeEnsemble:
    """The trees of a scikit-learn histogram gradient boosting estimator with one output as plain arrays."""
    parts = {name: [] for name in ("feature", "threshold", "left", "right", "missing_left", "value")}
    roots, total = [], 0
    for iteration in estimator._predictors:
        if len(iteration) != 1:
            raise ValueError("only estimators with one output are supported")
        nodes = iteration[0].nodes
        leaf = nodes["is_leaf"].astype(bool)
        if nodes["is_categorical"][~leaf].any():
            raise ValueError("categorical splits are not supported")
        parts["feature"].append(np.where(leaf, -1, nodes["feature_idx"].astype(np.int64)))
        parts["threshold"].append(np.where(leaf, 0.0, nodes["num_threshold"]))
        parts["left"].append(np.where(leaf, 0, nodes["left"].astype(np.int64) + total))
        parts["right"].append(np.where(leaf, 0, nodes["right"].astype(np.int64) + total))
        parts["missing_left"].append(nodes["missing_go_to_left"].astype(bool) & ~leaf)
        parts["value"].append(np.where(leaf, nodes["value"], 0.0))
        roots.append(total)
        total += len(nodes)
    return TreeEnsemble(**{name: np.concatenate(arrays) for name, arrays in parts.items()},
                        tree_root=np.array(roots), baseline=float(np.ravel(estimator._baseline_prediction)[0]),
                        n_features=n_features)


def export_linear(pipeline) -> LinearModel:
    """The imputer, scaler and ridge regression of the song estimator as plain arrays."""
    imputer, scaler, ridge = (step for _, step in pipeline.steps)
    return LinearModel(median=np.nan_to_num(imputer.statistics_, nan=0.0), mean=scaler.mean_, scale=scaler.scale_,
                       coef=np.ravel(ridge.coef_), intercept=float(np.ravel(ridge.intercept_)[0]))


def export_model(lines, songs, data: dict, thresholds: tuple[float, float, float], info: dict) -> tuple:
    """The model of the trained estimators, and how far its predictions are from
    scikit-learn's on the training rows (the export fails when they differ)."""
    model = ChartConfidenceModel(
        line_trees=export_trees(lines, len(LINE_FEATURES)), song_trees=export_trees(songs[0], len(SONG_FEATURES)),
        song_linear=export_linear(songs[1]), red_below=thresholds[0], yellow_below=thresholds[1],
        line_flag=thresholds[2], info=info)
    differences = {
        "line_risk": float(np.abs(model.line_risk(data["line_x"])
                                  - lines.predict_proba(data["line_x"])[:, 1]).max()),
        "song_trees": float(np.abs(model.song_trees.predict(data["song_x"]) - songs[0].predict(data["song_x"])).max()),
        "song_linear": float(np.abs(model.song_linear.predict(data["song_x"])
                                    - songs[1].predict(np.asarray(data["song_x"], np.float64))).max()),
    }
    if max(differences.values()) > EXPORT_TOLERANCE:
        raise RuntimeError(f"the exported model does not predict what scikit-learn predicts ({differences}); "
                           f"this version of scikit-learn is not supported")
    return model, differences


def train(data: dict, worst_share: float = WORST_SHARE, yellow_share: float = YELLOW_SHARE,
          line_flag: float = LINE_FLAG, line_params: dict | None = None, song_params: dict | None = None,
          log=print) -> tuple[ChartConfidenceModel, dict]:
    """Cross-validate, derive the thresholds, train on everything and export."""
    import sklearn

    log("cross validation")
    oof = cross_validate(data, line_params, song_params, log)
    measured = measure(data, oof, worst_share, yellow_share, line_flag)
    log("training on all songs")
    lines = fit_lines(data["line_x"], data["line_bad"], line_params)
    songs = fit_song(data["song_x"], data["song_y"], song_params)
    info = {
        "trained_on": time.strftime("%Y-%m-%d"), "feature_schema": FEATURE_SCHEMA,
        "songs": len(data["song_y"]), "lines": len(data["line_bad"]),
        "cross_validation": measured, "scikit_learn": sklearn.__version__,
        "line_trees": dict(line_params or LINE_TREES, trees=int(lines.n_iter_)),
        "song_trees": dict(song_params or SONG_TREES, trees=int(songs[0].n_iter_)), "ridge_alpha": RIDGE_ALPHA,
    }
    model, differences = export_model(
        lines, songs, data, (measured["songs"]["red_at_most"], measured["songs"]["yellow_at_most"], line_flag), info)
    model.info["export_max_difference"] = differences
    return model, {"measured": measured, "oof": oof, "export": differences}


def format_measured(measured: dict) -> str:
    s, l = measured["songs"], measured["lines"]

    def number(value, digits=3):
        return "n/a" if value is None else f"{value:.{digits}f}"

    rows = [
        f"songs: AUC of the worst {s['worst_share']:.0%} {number(s['auc_worst'])}, Spearman {number(s['spearman'])}, "
        f"mean error {s['mean_abs_error']:.1f} points (bias {s['bias']:+.1f})",
        f"  red    at most {s['red_at_most']:.1f}: {s['red']['songs']} songs, {s['red']['worst_pct']} % of them "
        f"among the worst (finds {s['worst_found_by_red_pct']} % of the worst)",
        f"  yellow at most {s['yellow_at_most']:.1f}: {s['yellow']['songs']} songs, {s['yellow']['worst_pct']} % "
        f"of them among the worst",
        f"  green: {s['green']['songs']} songs, {s['green']['worst_pct']} % of them among the worst",
        f"lines: AUC of the bad lines {number(l['auc_bad'])} ({l['bad_pct']} % are bad, mean risk "
        f"{l['mean_risk_pct']} %)",
        f"  doubtful from a risk of {l['flag_from']}: {l['flagged_pct']} % of the lines, {l['flagged_bad_pct']} % "
        f"of them bad (finds {l['bad_found_pct']} % of the bad lines)",
    ]
    return "\n".join(rows)


# ---------------------------------------------------------------------------
# Command line
# ---------------------------------------------------------------------------

def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--songs", required=True, help="table of the songs (.npz, see the description of this tool)")
    p.add_argument("--lines", required=True, help="table of the chart lines (.npz)")
    p.add_argument("--out", required=True,
                   help="model file to write (outside the repository), e.g. chart_confidence.npz")
    p.add_argument("--max-target-mismatch", type=float, default=1.0,
                   help="leave out songs whose target differs by more than this from the column my_recall "
                        "(negative: keep all)")
    p.add_argument("--worst-share", type=float, default=WORST_SHARE,
                   help="share of the songs with the lowest expected agreement that is shown as red")
    p.add_argument("--yellow-share", type=float, default=YELLOW_SHARE,
                   help="share of the songs up to which a song is shown as yellow")
    p.add_argument("--line-flag", type=float, default=LINE_FLAG,
                   help="probability of being bad from which a line is doubtful")
    p.add_argument("--min-songs", type=int, default=MIN_TRAINING_SONGS,
                   help=f"refuse to train on fewer songs (default {MIN_TRAINING_SONGS})")
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    out = require_outside_repo(Path(args.out), "model file")
    for name in ("songs", "lines"):
        if not Path(getattr(args, name)).is_file():
            raise SystemExit(f"table not found: {getattr(args, name)}")
    if not 0 < args.worst_share <= args.yellow_share < 1:
        raise SystemExit("--worst-share and --yellow-share must be between 0 and 1, the yellow one not below")
    if not 0 < args.line_flag < 1:
        raise SystemExit("--line-flag must be between 0 and 1")
    try:
        import sklearn  # noqa: F401
    except ImportError:
        raise SystemExit("training needs scikit-learn (it is installed with UltraSinger: run this tool "
                         "with UltraSinger's Python)") from None
    started = time.time()
    data = load_tables(Path(args.songs), Path(args.lines),
                       args.max_target_mismatch if args.max_target_mismatch >= 0 else None)
    if len(data["song_y"]) < args.min_songs:
        raise SystemExit(f"only {len(data['song_y'])} usable songs, a model needs at least {args.min_songs}")
    if len(np.unique(data["song_fold"])) < 2:
        raise SystemExit("the songs need at least two folds for the cross validation")
    print(f"{len(data['song_y'])} songs, {len(data['line_bad'])} rated lines "
          f"({100 * data['line_bad'].mean():.1f} % bad)", flush=True)
    model, result = train(data, args.worst_share, args.yellow_share, args.line_flag,
                          log=lambda text: print(text, flush=True))
    print(format_measured(result["measured"]))
    out.parent.mkdir(parents=True, exist_ok=True)
    model.save(out)
    print(f"largest difference to scikit-learn on the training rows: {max(result['export'].values()):.2e}")
    print(f"model written to {out} ({out.stat().st_size / 1e3:.0f} kB, {len(model.line_trees.tree_root)} + "
          f"{len(model.song_trees.tree_root)} trees, {time.time() - started:.0f} s)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
