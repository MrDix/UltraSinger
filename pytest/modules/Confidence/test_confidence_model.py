"""Tests for the chart confidence model file and its estimators (modules.Confidence.model)."""

from __future__ import annotations

import io
import pickle
import urllib.error
import zipfile
from unittest.mock import patch

import numpy as np
import pytest

from confidence_test_helpers import stump, tiny_model
from modules import repository
from modules.Confidence import model as M
from modules.Confidence.features import LINE_FEATURES, SONG_FEATURES


def _two_trees() -> M.TreeEnsemble:
    """Tree 1: x0 <= 1 ? (x1 <= 5 ? 10 : 20) : 30, a missing x0 goes right, a missing x1 left.
    Tree 2: x2 <= 0 ? -1 : 1, a missing x2 goes left. Baseline 100."""
    return M.TreeEnsemble(
        feature=[0, 1, -1, -1, -1, 2, -1, -1], threshold=[1.0, 5.0, 0, 0, 0, 0.0, 0, 0],
        left=[1, 2, 0, 0, 0, 6, 0, 0], right=[4, 3, 0, 0, 0, 7, 0, 0],
        missing_left=[False, True, False, False, False, True, False, False],
        value=[0, 0, 10.0, 20.0, 30.0, 0, -1.0, 1.0], tree_root=[0, 5], baseline=100.0, n_features=3)


class TestTreeEnsemble:
    def test_reference_values(self):
        nan = np.nan
        rows = np.array([[0.0, 0.0, -1.0], [1.0, 5.0, 0.0], [1.0, 5.5, 0.5], [1.5, 0.0, 2.0],
                         [nan, 0.0, nan], [0.0, nan, 1.0], [np.inf, 9.0, -np.inf]])
        expected = [100 + 10 - 1, 100 + 10 - 1, 100 + 20 + 1, 100 + 30 + 1, 100 + 30 - 1, 100 + 10 + 1, 100 + 30 - 1]
        np.testing.assert_allclose(_two_trees().predict(rows), expected)

    def test_many_rows_in_pieces(self):
        rng = np.random.default_rng(0)
        rows = rng.normal(size=(5000, 3)) * 3
        trees = _two_trees()
        with patch.object(M, "_PREDICT_CELLS", 64):
            pieces = trees.predict(rows)
        np.testing.assert_array_equal(pieces, trees.predict(rows))
        slow = [100 + (30 if not x0 <= 1 else (10 if x1 <= 5 else 20)) + (-1 if x2 <= 0 else 1) for x0, x1, x2 in rows]
        np.testing.assert_allclose(pieces, slow)

    def test_no_rows_and_wrong_columns(self):
        assert _two_trees().predict(np.zeros((0, 3))).shape == (0,)
        with pytest.raises(ValueError):
            _two_trees().predict(np.zeros((2, 4)))

    @pytest.mark.parametrize("change", [
        {"left": [1, 1, 0, 0, 0, 6, 0, 0]},                 # a node that leads to itself
        {"right": [4, 3, 0, 0, 0, 9, 0, 0]},                # a child outside of the arrays
        {"feature": [0, 3, -1, -1, -1, 2, -1, -1]},         # a feature that does not exist
        {"tree_root": [0, 8]},
        {"value": [0, 0, 10.0, np.nan, 30.0, 0, -1.0, 1.0]},
        {"threshold": [np.nan, 5.0, 0, 0, 0, 0.0, 0, 0]},
        {"baseline": np.inf},
        {"value": [0, 0, 10.0]},
    ])
    def test_arrays_that_are_no_trees_are_refused(self, change):
        good = _two_trees()
        arrays = {name: getattr(good, name) for name in ("feature", "threshold", "left", "right", "missing_left",
                                                         "value", "tree_root", "baseline")}
        arrays.update(change)
        with pytest.raises(ValueError):
            M.TreeEnsemble(**arrays, n_features=3)


class TestLinearModel:
    def test_reference_values_and_missing_features(self):
        linear = M.LinearModel(median=[1.0, 10.0], mean=[2.0, 20.0], scale=[2.0, 5.0], coef=[4.0, -10.0], intercept=7.0)
        rows = np.array([[2.0, 20.0], [4.0, 25.0], [np.nan, 20.0], [np.nan, np.nan]])
        np.testing.assert_allclose(linear.predict(rows), [7.0, 7.0 + 4.0 - 10.0, 7.0 - 2.0, 7.0 - 2.0 + 20.0])

    def test_arrays_that_cannot_be_used(self):
        with pytest.raises(ValueError):
            M.LinearModel(median=[0.0], mean=[0.0], scale=[0.0], coef=[1.0], intercept=0.0)
        with pytest.raises(ValueError):
            M.LinearModel(median=[0.0, 1.0], mean=[0.0], scale=[1.0], coef=[1.0], intercept=0.0)
        with pytest.raises(ValueError):
            M.LinearModel(median=[0.0], mean=[0.0], scale=[1.0], coef=[np.nan], intercept=0.0)


class TestChartConfidenceModel:
    def test_song_and_lines(self):
        model = tiny_model()
        song = np.zeros(len(SONG_FEATURES), np.float32)
        song[SONG_FEATURES.index("pt_hit1")] = 0.8
        assert model.song_agreement(song) == pytest.approx(0.5 * (90 + 60 + 30 * 0.8), abs=1e-4)
        lines = np.full((3, len(LINE_FEATURES)), np.nan, np.float32)
        lines[0, LINE_FEATURES.index("pt_hit1")] = 0.9
        lines[1, LINE_FEATURES.index("pt_hit1")] = 0.2
        np.testing.assert_allclose(model.line_risk(lines), [1 / (1 + np.e ** 2), 1 / (1 + np.e ** -2),
                                                            1 / (1 + np.e ** -2)])
        assert model.line_risk(np.zeros((0, len(LINE_FEATURES)))).shape == (0,)

    def test_the_agreement_stays_a_percentage(self):
        model = tiny_model()
        model.song_linear.intercept = 500.0
        assert model.song_agreement(np.zeros(len(SONG_FEATURES))) == 100.0

    def test_light(self):
        model = tiny_model(red_below=70, yellow_below=80)
        assert [model.light(x) for x in (50, 70, 70.1, 80, 80.1, 99)] == ["red", "red", "yellow", "yellow",
                                                                        "green", "green"]

    def test_thresholds_and_feature_counts_are_checked(self):
        with pytest.raises(ValueError):
            tiny_model(red_below=90, yellow_below=80)
        with pytest.raises(ValueError):
            tiny_model(line_flag=1.0)
        good = tiny_model()
        with pytest.raises(ValueError):
            M.ChartConfidenceModel(stump(3, 0, 0.5, 1, -1), good.song_trees, good.song_linear, 70, 80, 0.5)


class TestModelFile:
    def test_round_trip(self, tmp_path):
        model = tiny_model()
        path = tmp_path / "chart_confidence.npz"
        model.save(path)
        assert [p.name for p in tmp_path.iterdir()] == ["chart_confidence.npz"]   # no temporary file is left
        loaded = M.load_model(path)
        rng = np.random.default_rng(1)
        lines = rng.random((50, len(LINE_FEATURES))).astype(np.float32)
        np.testing.assert_array_equal(loaded.line_risk(lines), model.line_risk(lines))
        song = rng.random(len(SONG_FEATURES)).astype(np.float32)
        assert loaded.song_agreement(song) == model.song_agreement(song)
        assert (loaded.red_below, loaded.yellow_below, loaded.line_flag) == (70.0, 80.0, 0.5)
        assert loaded.info == {"trained_on": "2000-01-01", "songs": 3, "lines": 9}

    def test_the_file_holds_no_pickle(self, tmp_path):
        path = tmp_path / "m.npz"
        tiny_model().save(path)
        with np.load(path, allow_pickle=False) as archive:
            assert all(archive[name].dtype != object for name in archive.files)

    def _rewrite(self, source, target, **changed):
        with np.load(source, allow_pickle=False) as archive:
            arrays = {name: archive[name] for name in archive.files}
        arrays.update(changed)
        np.savez(target, **arrays)

    def test_a_model_for_other_features_is_refused(self, tmp_path):
        tiny_model().save(tmp_path / "m.npz")
        self._rewrite(tmp_path / "m.npz", tmp_path / "schema.npz", schema=np.array(99))
        with pytest.raises(ValueError, match="other features"):
            M.load_model(tmp_path / "schema.npz")
        names = np.array(LINE_FEATURES[::-1])
        self._rewrite(tmp_path / "m.npz", tmp_path / "names.npz", line_features=names)
        with pytest.raises(ValueError, match="other features"):
            M.load_model(tmp_path / "names.npz")

    def test_files_that_are_no_model(self, tmp_path):
        tiny_model().save(tmp_path / "m.npz")
        self._rewrite(tmp_path / "m.npz", tmp_path / "kind.npz", kind=np.array("something-else"))
        (tmp_path / "text.npz").write_text("not a model", encoding="utf-8")
        (tmp_path / "pickle.npz").write_bytes(pickle.dumps({"a": 1}))
        buffer = io.BytesIO()
        with zipfile.ZipFile(buffer, "w") as archive:
            archive.writestr("kind.npy", b"junk")
        (tmp_path / "junk.npz").write_bytes(buffer.getvalue())
        np.savez(tmp_path / "object.npz", kind=np.array(["x", 1], dtype=object))
        for name in ("kind.npz", "text.npz", "pickle.npz", "junk.npz", "object.npz", "missing.npz"):
            with pytest.raises(ValueError, match="not a chart confidence model"):
                M.load_model(tmp_path / name)

    def test_a_pitch_context_model_is_no_chart_confidence_model(self, tmp_path):
        np.savez(tmp_path / "other.npz", kind=np.array("ultrasinger-pitch-context"), format=np.array(1))
        with pytest.raises(ValueError):
            M.load_model(tmp_path / "other.npz")


class TestModelOfARepository:
    def _http_error(self, code):
        return urllib.error.HTTPError("https://example.invalid", code, "x", None, None)

    def test_the_default_file_of_the_repository(self, tmp_path):
        with patch("modules.repository.remote_file", return_value=("0" * 40, 10)) as asked, \
                patch("modules.repository.fetch_file", return_value="cached/chart_confidence.npz") as fetch:
            assert M.fetch_chart_confidence_model("owner/repo", token="t",
                                                  cache=tmp_path) == "cached/chart_confidence.npz"
        assert asked.call_args.args == ("owner", "repo", "chart_confidence.npz", "t")
        assert fetch.call_args.args[:3] == ("owner/repo", "chart_confidence.npz", "chart confidence model")
        assert fetch.call_args.kwargs["kind"] == "chart-confidence"

    def test_a_repository_without_the_model_is_no_warning(self, capsys, tmp_path):
        with patch("modules.repository.remote_file", side_effect=self._http_error(404)), \
                patch("modules.repository.fetch_file") as fetch:
            assert M.fetch_chart_confidence_model("owner/repo", cache=tmp_path) is None
        fetch.assert_not_called()
        assert capsys.readouterr().out == ""

    def test_a_cached_copy_is_not_asked_for_first(self, tmp_path):
        from modules import repository

        cached = repository.cache_path(tmp_path, "owner", "repo", "chart_confidence.npz", M.CACHE_KIND)
        cached.parent.mkdir(parents=True)
        cached.write_bytes(b"copy")
        # (e.g. a private repository asked without its token answers 404: the cached copy still serves)
        with patch("modules.repository.remote_file", side_effect=self._http_error(404)) as asked, \
                patch("modules.repository.fetch_file", return_value=str(cached)) as fetch:
            assert M.fetch_chart_confidence_model("owner/repo", cache=tmp_path) == str(cached)
        asked.assert_not_called()
        fetch.assert_called_once()

    def test_a_missing_model_is_remembered_for_a_day(self, tmp_path):
        import os
        import time

        with patch("modules.repository.remote_file", side_effect=self._http_error(404)) as asked, \
                patch("modules.repository.fetch_file") as fetch:
            assert M.fetch_chart_confidence_model("owner/repo", cache=tmp_path) is None
            assert M.fetch_chart_confidence_model("owner/repo", cache=tmp_path) is None
        assert asked.call_count == 1
        fetch.assert_not_called()
        marker = next(tmp_path.rglob("*" + repository.MISSING_SUFFIX))
        old = time.time() - repository.MISSING_TTL_S - 60
        os.utime(marker, (old, old))
        with patch("modules.repository.remote_file", side_effect=self._http_error(404)) as asked:
            assert M.fetch_chart_confidence_model("owner/repo", cache=tmp_path) is None
        asked.assert_called_once()

    def test_another_token_asks_again(self, tmp_path):
        with patch("modules.repository.remote_file", side_effect=self._http_error(404)):
            assert M.fetch_chart_confidence_model("owner/repo", cache=tmp_path) is None
        marker = next(tmp_path.rglob("*" + repository.MISSING_SUFFIX))
        assert "tok" not in marker.read_text(encoding="utf-8")  # only a hash of it is kept
        with patch("modules.repository.remote_file", return_value=("0" * 40, 10)) as asked, \
                patch("modules.repository.fetch_file", return_value="cached.npz"):
            assert M.fetch_chart_confidence_model("owner/repo", token="tok", cache=tmp_path) == "cached.npz"
        asked.assert_called_once()
        assert not marker.exists()  # the model is there now: the marker is gone

    def test_a_marker_from_the_future_does_not_block(self, tmp_path):
        import os
        import time

        with patch("modules.repository.remote_file", side_effect=self._http_error(404)):
            M.fetch_chart_confidence_model("owner/repo", cache=tmp_path)
        marker = next(tmp_path.rglob("*" + repository.MISSING_SUFFIX))
        future = time.time() + 7 * 24 * 3600
        os.utime(marker, (future, future))
        with patch("modules.repository.remote_file", side_effect=self._http_error(404)) as asked:
            assert M.fetch_chart_confidence_model("owner/repo", cache=tmp_path) is None
        asked.assert_called_once()

    def test_the_reason_is_handed_to_the_caller(self, tmp_path):
        import urllib.error

        why: list[str] = []
        with patch("modules.repository.remote_file", side_effect=self._http_error(404)):
            M.fetch_chart_confidence_model("owner/repo", cache=tmp_path, reasons=why)
            M.fetch_chart_confidence_model("owner/repo", cache=tmp_path, reasons=why)
        assert "has no chart_confidence.npz" in why[0]
        assert "less than an hour ago" in why[1]
        why.clear()
        with patch("modules.repository.remote_file", side_effect=urllib.error.URLError("certificate verify failed")):
            M.fetch_chart_confidence_model("other/repo", cache=tmp_path, reasons=why)
        assert "could not be reached" in why[0] and "certificate" in why[0]

    def test_no_network_and_no_copy_is_no_warning(self, capsys, tmp_path):
        import urllib.error

        for error in (OSError("no network"), urllib.error.URLError("no network")):
            with patch("modules.repository.remote_file", side_effect=error), \
                    patch("modules.repository.fetch_file") as fetch:
                assert M.fetch_chart_confidence_model("owner/repo", cache=tmp_path) is None
            fetch.assert_not_called()
        assert capsys.readouterr().out == ""
        assert not list(tmp_path.rglob("*" + repository.MISSING_SUFFIX))

    def test_other_trouble_is_left_to_the_cache(self, tmp_path):
        with patch("modules.repository.remote_file", side_effect=self._http_error(403)), \
                patch("modules.repository.fetch_file", return_value="cached.npz") as fetch:
            assert M.fetch_chart_confidence_model("owner/repo", cache=tmp_path) == "cached.npz"
        fetch.assert_called_once()

    def test_a_download_is_only_kept_when_it_loads(self, tmp_path):
        (tmp_path / "bad.npz").write_text("x", encoding="utf-8")
        with pytest.raises(ValueError, match="not a chart confidence model"):
            M._check_loads(tmp_path / "bad.npz")
        tiny_model().save(tmp_path / "good.npz")
        M._check_loads(tmp_path / "good.npz")
