"""Tests for tools/train_chart_confidence.py (tables, cross validation, thresholds, export)."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("sklearn")

TOOLS = Path(__file__).resolve().parents[2] / "tools"
sys.path.insert(0, str(TOOLS))

import train_chart_confidence as tcc  # noqa: E402
from modules.Confidence.features import LINE_FEATURES, LINE_OWN_FEATURES, SONG_FEATURES  # noqa: E402
from modules.Confidence.model import load_model  # noqa: E402

SMALL_LINES = dict(max_iter=20, learning_rate=0.2, max_leaf_nodes=6, min_samples_leaf=5, random_state=0)
SMALL_SONGS = dict(max_iter=20, learning_rate=0.2, max_leaf_nodes=4, min_samples_leaf=5, random_state=0)


def _tables(folder: Path, songs: int = 60, lines_per_song: int = 8, seed: int = 0, extra_column: bool = True):
    """Synthetic tables: the agreement of a song follows its pt_hit1, a line is bad when its own is low."""
    rng = np.random.default_rng(seed)
    song_names = list(SONG_FEATURES) + (["tr_words"] if extra_column else [])
    song_x = rng.normal(size=(songs, len(song_names))).astype(np.float32)
    hit = rng.uniform(0.3, 1.0, songs)
    song_x[:, song_names.index("pt_hit1")] = hit
    song_x[rng.random(song_x.shape) < 0.05] = np.nan                       # features can be missing
    song_x[:, song_names.index("pt_hit1")] = hit
    agreement = 50 + 45 * hit + rng.normal(0, 2, songs)
    ids = np.array([f"s{i:03d}" for i in range(songs)])
    fold = np.arange(songs) % 3
    recall = agreement.copy()
    recall[0] += 5.0                                                       # one song whose reference did not line up
    np.savez(folder / "songs.npz", X=song_x, names=np.array(song_names), id=ids, fold=fold,
             chart_agreement_pct=agreement, my_recall=recall)
    line_names = list(LINE_OWN_FEATURES)[::-1]                              # in another order than the model takes them
    n = songs * lines_per_song
    line_x = rng.normal(size=(n, len(line_names))).astype(np.float32)
    line_hit = np.clip(np.repeat(hit, lines_per_song) + rng.normal(0, 0.25, n), 0, 1)
    line_x[:, line_names.index("pt_hit1")] = line_hit
    f1 = 100 * line_hit + rng.normal(0, 5, n)
    f1[::17] = np.nan                                                      # lines without a pitched note
    np.savez(folder / "lines.npz", X=line_x, names=np.array(line_names), id=np.repeat(ids, lines_per_song),
             fold=np.repeat(fold, lines_per_song), f1=f1)
    return folder / "songs.npz", folder / "lines.npz"


class TestLoadTables:
    def test_columns_by_name_and_songs_left_out(self, tmp_path):
        songs, lines = _tables(tmp_path)
        told = []
        data = tcc.load_tables(songs, lines, log=told.append)
        assert data["song_x"].shape == (59, len(SONG_FEATURES))            # s000 is left out
        assert "s000" not in data["song_id"] and "1 songs left out" in told[0] and "s000" in told[0]
        assert data["line_x"].shape[1] == len(LINE_FEATURES)
        raw = np.load(lines)
        kept = np.isfinite(raw["f1"]) & (raw["id"] != "s000")
        assert len(data["line_bad"]) == kept.sum()
        # the columns are found by their names, whatever their order in the table
        column = list(raw["names"]).index("pt_hit1")
        np.testing.assert_array_equal(data["line_x"][:, LINE_FEATURES.index("pt_hit1")], raw["X"][kept, column])
        # each line carries the features of its song
        first = data["line_song"][0]
        np.testing.assert_array_equal(data["line_x"][0, len(LINE_OWN_FEATURES):], data["song_x"][first])
        np.testing.assert_array_equal(data["line_bad"], (raw["f1"][kept] < 50).astype(int))

    def test_a_line_is_of_the_fold_of_its_song(self, tmp_path):
        songs, lines = _tables(tmp_path)
        raw = dict(np.load(lines))
        raw["fold"] = (raw["fold"] + 1) % 3                                  # a lines table that disagrees
        np.savez(tmp_path / "other.npz", **raw)
        data = tcc.load_tables(songs, tmp_path / "other.npz", log=lambda _: None)
        np.testing.assert_array_equal(data["line_fold"], data["song_fold"][data["line_song"]])
        del raw["fold"]                                                     # ... or has no folds at all
        np.savez(tmp_path / "none.npz", **raw)
        data = tcc.load_tables(songs, tmp_path / "none.npz", log=lambda _: None)
        np.testing.assert_array_equal(data["line_fold"], data["song_fold"][data["line_song"]])

    def test_all_songs_without_the_check(self, tmp_path):
        songs, lines = _tables(tmp_path)
        assert len(tcc.load_tables(songs, lines, max_mismatch=None, log=lambda _: None)["song_y"]) == 60

    def test_a_table_for_other_features_stops(self, tmp_path):
        songs, lines = _tables(tmp_path)
        raw = dict(np.load(songs))
        raw["names"] = np.array([n if n != "pt_hit1" else "pt_other" for n in raw["names"]])
        np.savez(tmp_path / "old.npz", **raw)
        with pytest.raises(SystemExit, match="lacks the features"):
            tcc.load_tables(tmp_path / "old.npz", lines)


class TestTrain:
    @pytest.fixture(scope="class")
    def trained(self, tmp_path_factory):
        folder = tmp_path_factory.mktemp("tables")
        songs, lines = _tables(folder)
        data = tcc.load_tables(songs, lines, log=lambda _: None)
        model, result = tcc.train(data, line_params=SMALL_LINES, song_params=SMALL_SONGS, log=lambda _: None)
        return data, model, result

    def test_the_exported_model_predicts_what_scikit_learn_predicts(self, trained):
        data, model, result = trained
        assert max(result["export"].values()) < 1e-6
        lines = tcc.fit_lines(data["line_x"], data["line_bad"], SMALL_LINES)
        np.testing.assert_allclose(model.line_risk(data["line_x"]), lines.predict_proba(data["line_x"])[:, 1],
                                   rtol=0, atol=1e-6)
        songs = tcc.fit_song(data["song_x"], data["song_y"], SMALL_SONGS)
        expected = tcc.predict_song(songs, data["song_x"])
        got = [model.song_agreement(row) for row in data["song_x"]]
        np.testing.assert_allclose(got, np.clip(expected, 0, 100), rtol=0, atol=1e-6)

    def test_missing_features_go_the_way_scikit_learn_sends_them(self, trained):
        data, model, _ = trained
        rows = data["line_x"][:200].copy()
        rows[:, ::3] = np.nan
        lines = tcc.fit_lines(data["line_x"], data["line_bad"], SMALL_LINES)
        np.testing.assert_allclose(model.line_risk(rows), lines.predict_proba(rows)[:, 1], rtol=0, atol=1e-6)
        songs = tcc.fit_song(data["song_x"], data["song_y"], SMALL_SONGS)
        song_rows = data["song_x"][:20].copy()
        song_rows[:, ::2] = np.nan
        np.testing.assert_allclose([model.song_agreement(r) for r in song_rows],
                                   np.clip(tcc.predict_song(songs, song_rows), 0, 100), rtol=0, atol=1e-6)

    def test_the_estimators_learn_the_synthetic_rule(self, trained):
        _, _, result = trained
        measured = result["measured"]
        assert measured["songs"]["auc_worst"] > 0.9 and measured["lines"]["auc_bad"] > 0.9
        assert measured["songs"]["spearman"] > 0.8

    def test_thresholds_come_from_the_out_of_fold_predictions(self, trained):
        data, model, result = trained
        pred = result["oof"]["song_pred"]
        assert np.isfinite(pred).all() and np.isfinite(result["oof"]["line_risk"]).all()
        assert model.red_below == pytest.approx(np.percentile(pred, 20))
        assert model.yellow_below == pytest.approx(np.percentile(pred, 40))
        assert model.line_flag == 0.5
        songs = result["measured"]["songs"]
        assert songs["red"]["songs"] + songs["yellow"]["songs"] + songs["green"]["songs"] == len(pred)
        assert songs["red"]["songs"] == int((pred <= model.red_below).sum())
        assert songs["red"]["worst_pct"] > songs["green"]["worst_pct"]

    def test_out_of_fold_means_never_trained_on_the_fold(self, tmp_path):
        songs, lines = _tables(tmp_path, seed=3)
        data = tcc.load_tables(songs, lines, log=lambda _: None)
        seen = []
        real = tcc.fit_song

        def spy(x, y, params=None):
            seen.append(len(y))
            return real(x, y, params)

        tcc.fit_song = spy
        try:
            tcc.cross_validate(data, SMALL_LINES, SMALL_SONGS, log=lambda _: None)
        finally:
            tcc.fit_song = real
        assert seen == [int((data["song_fold"] != k).sum()) for k in np.unique(data["song_fold"])]

    def test_info_and_model_file(self, trained, tmp_path):
        _, model, _ = trained
        assert model.info["songs"] == 59 and model.info["feature_schema"] == 1
        assert set(model.info["cross_validation"]) == {"songs", "lines"}
        assert model.info["export_max_difference"]["line_risk"] < 1e-6
        model.save(tmp_path / "chart_confidence.npz")
        loaded = load_model(tmp_path / "chart_confidence.npz")
        assert loaded.info["cross_validation"]["songs"]["red_at_most"] == pytest.approx(model.red_below)
        text = tcc.format_measured(model.info["cross_validation"])
        assert "songs: AUC of the worst 20%" in text and "doubtful from a risk of 0.5" in text


class TestMain:
    def test_writes_a_model(self, tmp_path, capsys, monkeypatch):
        songs, lines = _tables(tmp_path, songs=40, lines_per_song=6)
        monkeypatch.setattr(tcc, "LINE_TREES", SMALL_LINES)
        monkeypatch.setattr(tcc, "SONG_TREES", SMALL_SONGS)
        out = tmp_path / "out" / "chart_confidence.npz"
        assert tcc.main(["--songs", str(songs), "--lines", str(lines), "--out", str(out), "--min-songs", "10"]) == 0
        told = capsys.readouterr().out
        assert "39 songs" in told and "model written to" in told
        assert load_model(out).info["songs"] == 39

    def test_refuses_the_repository_too_few_songs_and_bad_shares(self, tmp_path):
        songs, lines = _tables(tmp_path, songs=12, lines_per_song=4)
        base = ["--songs", str(songs), "--lines", str(lines)]
        with pytest.raises(SystemExit, match="outside the repository"):
            tcc.main(base + ["--out", str(TOOLS / "chart_confidence.npz")])
        with pytest.raises(SystemExit, match="at least 100"):
            tcc.main(base + ["--out", str(tmp_path / "m.npz")])
        with pytest.raises(SystemExit, match="--worst-share"):
            tcc.main(base + ["--out", str(tmp_path / "m.npz"), "--worst-share", "0.5", "--yellow-share", "0.4"])
        with pytest.raises(SystemExit, match="table not found"):
            tcc.main(["--songs", str(tmp_path / "none.npz"), "--lines", str(lines), "--out", str(tmp_path / "m.npz")])
        assert not (tmp_path / "m.npz").exists()


def test_song_estimates_are_clipped_like_at_runtime():
    class Fixed:
        def __init__(self, values):
            self.values = np.asarray(values, float)

        def predict(self, x):
            return self.values

    got = tcc.predict_song((Fixed([-10.0, 50.0, 130.0]), Fixed([-6.0, 60.0, 110.0])), np.zeros((3, 1)))
    np.testing.assert_allclose(got, [0.0, 55.0, 100.0])
