"""Unit tests for the NBA common holdout promotion gate (model/nba_promotion_gate.py)."""

import datetime
import os
import sys
import tempfile
import unittest

import joblib
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from model.nba_promotion_gate import (
    MIN_HOLDOUT_GAMES,
    PlayerPropModelTrainer,
    _align_team_holdout_selections,
    _record_data_max_date,
    _require_backup,
    _validate_staged_metadata,
    evaluate_promotion,
    nba_common_model_files,
    parse_incumbent_cutoffs,
    parse_incumbent_trained_at,
    plan_holdout_split,
    prop_eval_metrics,
    publish_nba_models,
    select_holdout_games,
    select_holdout_prop_rows,
    select_holdout_team_rows,
    team_eval_metrics,
)


def _read(path):
    with open(path) as f:
        return f.read()


def _read_bytes(path):
    with open(path, 'rb') as f:
        return f.read()


def _write_meta(models_dir, name, payload):
    joblib.dump(payload, os.path.join(models_dir, name))


class TestParseIncumbentTrainedAt(unittest.TestCase):
    def test_reads_team_and_player_trained_at(self):
        with tempfile.TemporaryDirectory() as tmp:
            _write_meta(tmp, "team_model_metadata.pkl", {"trained_at": "2026-12-14T14:32:45.547154"})
            _write_meta(tmp, "player_model_metadata.pkl", {"trained_at": "2026-12-15T10:00:00"})
            ts = parse_incumbent_trained_at(tmp)
            self.assertIsNotNone(ts)
            self.assertEqual(ts.date().isoformat(), "2026-12-15")

    def test_missing_metadata_returns_none(self):
        with tempfile.TemporaryDirectory() as tmp:
            self.assertIsNone(parse_incumbent_trained_at(tmp))

    def test_corrupt_metadata_returns_none(self):
        with tempfile.TemporaryDirectory() as tmp:
            with open(os.path.join(tmp, "team_model_metadata.pkl"), "w") as f:
                f.write("not a pickle")
            self.assertIsNone(parse_incumbent_trained_at(tmp))


class TestSelectHoldoutGames(unittest.TestCase):
    def test_selects_rows_strictly_after_cutoff(self):
        games = pd.DataFrame({
            "game_date": ["2026-01-01", "2026-01-15", "2026-02-01", "2026-03-01"],
            "home_team": ["A", "B", "C", "D"],
        })
        cutoff = datetime.datetime(2026, 1, 15)
        holdout, reason = select_holdout_games(games, cutoff, min_games=1)
        self.assertIsNone(reason)
        self.assertEqual(list(holdout["game_date"]), ["2026-02-01", "2026-03-01"])

    def test_insufficient_new_data_fails_closed(self):
        games = pd.DataFrame({"game_date": ["2026-01-01", "2026-01-02"]})
        cutoff = datetime.datetime(2026, 1, 1)
        holdout, reason = select_holdout_games(games, cutoff, min_games=MIN_HOLDOUT_GAMES)
        self.assertIsNone(holdout)
        self.assertIn("insufficient new data", reason)

    def test_cutoff_after_cache_max_fails_closed(self):
        games = pd.DataFrame({"game_date": ["2026-01-01"]})
        cutoff = datetime.datetime(2026, 12, 14)
        holdout, reason = select_holdout_games(games, cutoff, min_games=1)
        self.assertIsNone(holdout)
        self.assertIn("insufficient new data", reason)


class TestSelectHoldoutTeamRows(unittest.TestCase):
    def test_selects_holdout_rows_only(self):
        X = pd.DataFrame({"f": [1.0, 2.0, 3.0, 4.0]})
        y_w = np.array([1, 0, 1, 0])
        y_m = np.array([3.0, -2.0, 5.0, 1.0])
        meta = pd.DataFrame({"game_date": ["2026-01-01", "2026-01-02", "2026-02-01", "2026-03-01"]})
        cutoff = datetime.datetime(2026, 1, 15)
        out = select_holdout_team_rows(X, y_w, y_m, meta, cutoff)
        self.assertIsNotNone(out)
        X_sel, y_w_sel, y_m_sel = out
        self.assertEqual(list(X_sel["f"]), [3.0, 4.0])
        self.assertEqual(list(y_w_sel), [1, 0])
        self.assertEqual(list(y_m_sel), [5.0, 1.0])


class TestSelectHoldoutPropRows(unittest.TestCase):
    def test_selects_holdout_rows_per_prop(self):
        prop = "Points"
        X = pd.DataFrame({"a": [1.0, 2.0, 3.0, 4.0]})
        y = np.array([10.0, 11.0, 12.0, 13.0])
        meta = pd.DataFrame({"game_date": ["2026-01-01", "2026-01-02", "2026-02-01", "2026-03-01"]})
        datasets = {pt: (X, y, np.array([1.0, 1.0, 1.0, 1.0]), meta) for pt in PlayerPropModelTrainer.PROP_TYPES}
        cutoff = datetime.datetime(2026, 1, 15)
        sel, reason = select_holdout_prop_rows(datasets, cutoff, min_rows=1)
        self.assertIsNone(reason)
        self.assertEqual(set(sel.keys()), set(PlayerPropModelTrainer.PROP_TYPES))
        self.assertEqual(list(sel[prop][0]["a"]), [3.0, 4.0])

    def test_insufficient_prop_rows_fails(self):
        prop = "Points"
        X = pd.DataFrame({"a": [1.0, 2.0]})
        y = np.array([10.0, 11.0])
        meta = pd.DataFrame({"game_date": ["2026-02-01", "2026-03-01"]})
        datasets = {pt: (X, y, np.array([1.0, 1.0]), meta) for pt in PlayerPropModelTrainer.PROP_TYPES}
        cutoff = datetime.datetime(2026, 1, 15)
        sel, reason = select_holdout_prop_rows(datasets, cutoff, min_rows=5)
        self.assertIsNone(sel)
        self.assertIn(prop, reason)


class TestEvaluatePromotion(unittest.TestCase):
    def _metrics(self, brier, rmse, mae, prop_mae=1.0, prop_rmse=1.5):
        return {
            "team_winner_brier": brier,
            "team_margin_rmse": rmse,
            "team_margin_mae": mae,
            "props": {
                pt: {"mae": prop_mae, "rmse": prop_rmse}
                for pt in PlayerPropModelTrainer.PROP_TYPES
            },
        }

    def test_candidate_not_worse_passes(self):
        inc = self._metrics(0.20, 12.0, 9.0)
        cand = self._metrics(0.18, 11.0, 8.0)
        ok, failures = evaluate_promotion(cand, inc)
        self.assertTrue(ok)
        self.assertEqual(failures, [])

    def test_candidate_worse_on_one_metric_fails(self):
        inc = self._metrics(0.20, 12.0, 9.0)
        cand = self._metrics(0.22, 11.0, 8.0)  # worse brier
        ok, failures = evaluate_promotion(cand, inc)
        self.assertFalse(ok)
        self.assertIn("team_winner_brier", failures)

    def test_candidate_worse_on_prop_fails(self):
        inc = self._metrics(0.20, 12.0, 9.0, prop_mae=1.0, prop_rmse=1.5)
        cand = self._metrics(0.18, 11.0, 8.0, prop_mae=1.2, prop_rmse=1.9)
        ok, failures = evaluate_promotion(cand, inc)
        self.assertFalse(ok)
        self.assertIn("prop:Points.mae", failures)


class TestTeamEvalMetrics(unittest.TestCase):
    class _FakeTeamTrainer:
        def __init__(self, probs, margins):
            self.probs = list(probs)
            self.margins = list(margins)

        def _predict_winner_from_features(self, features_dict):
            return self.probs.pop(0)

        def predict_margin(self, matchup_features):
            return self.margins.pop(0)

    def test_brier_and_margin_error(self):
        X = pd.DataFrame({"elo_win_prob": [0.6, 0.4], "elo_expected_margin": [5.0, -5.0]})
        y_w = np.array([1, 0])
        y_m = np.array([4.0, -4.0])
        trainer = self._FakeTeamTrainer(probs=[0.7, 0.3], margins=[6.0, -6.0])
        m = team_eval_metrics(trainer, X, y_w, y_m)
        self.assertEqual(m["n_team_rows"], 2)
        # brier = mean((p - y)^2)
        self.assertAlmostEqual(m["team_winner_brier"], ((0.7 - 1) ** 2 + (0.3 - 0) ** 2) / 2.0)
        # margin errors: [6-4, -6-(-4)] = [2, -2] -> rmse=2, mae=2
        self.assertAlmostEqual(m["team_margin_rmse"], 2.0)
        self.assertAlmostEqual(m["team_margin_mae"], 2.0)


class TestPropEvalMetrics(unittest.TestCase):
    class _FakePropTrainer:
        def __init__(self, vals):
            self.vals = list(vals)

        def predict(self, prop_type, features):
            return {"predicted_value": self.vals.pop(0)}

    def test_prop_mae_rmse(self):
        X = pd.DataFrame({"pts": [1.0, 2.0]})
        y = np.array([10.0, 12.0])
        trainer = self._FakePropTrainer(vals=[9.0, 12.0])
        m = prop_eval_metrics(trainer, "Points", X, y)
        self.assertEqual(m["n_rows"], 2)
        self.assertAlmostEqual(m["mae"], 0.5)   # |9-10|, |12-12|
        self.assertAlmostEqual(m["rmse"], np.sqrt(((1.0) ** 2 + 0.0) / 2.0))


class TestPublishPreservesUnrelated(unittest.TestCase):
    def test_publish_rejects_incomplete_staging_set(self):
        # Outdated "partial publish success" case: incomplete staging must be rejected,
        # and existing NBA/NFL/unrelated files must remain untouched.
        with tempfile.TemporaryDirectory() as tmp:
            models_dir = os.path.join(tmp, "models")
            staging = os.path.join(tmp, "staging")
            os.makedirs(models_dir)
            os.makedirs(os.path.join(models_dir, "nfl"))
            os.makedirs(staging)
            with open(os.path.join(models_dir, "nfl", "keep.txt"), "w") as f:
                f.write("nfl data")
            with open(os.path.join(models_dir, "unrelated.json"), "w") as f:
                f.write('{"keep": true}')
            with open(os.path.join(models_dir, "team_winner_model.pkl"), "w") as f:
                f.write("old")
            with open(os.path.join(models_dir, "team_margin_model.pkl"), "w") as f:
                f.write("old margin")
            with open(os.path.join(staging, "team_winner_model.pkl"), "w") as f:
                f.write("new")
            with open(os.path.join(staging, "player_minutes_model.pkl"), "w") as f:
                f.write("minutes")

            with self.assertRaises(ValueError) as ctx:
                publish_nba_models(staging, models_dir)
            self.assertIn("missing required staged file", str(ctx.exception))

            # Nothing changed.
            self.assertEqual(_read(os.path.join(models_dir, "team_winner_model.pkl")), "old")
            self.assertEqual(_read(os.path.join(models_dir, "team_margin_model.pkl")), "old margin")
            self.assertEqual(_read(os.path.join(models_dir, "nfl", "keep.txt")), "nfl data")
            self.assertEqual(_read(os.path.join(models_dir, "unrelated.json")), '{"keep": true}')
            self.assertFalse(os.path.exists(os.path.join(models_dir, "player_minutes_model.pkl")))


class TestNbaCommonModelFiles(unittest.TestCase):
    def test_lists_team_and_prop_files(self):
        files = set(nba_common_model_files())
        for name in [
            "team_winner_model.pkl", "team_margin_model.pkl", "team_scaler.pkl",
            "team_feature_columns.pkl", "team_model_metadata.pkl",
            "player_minutes_model.pkl", "player_model_metadata.pkl",
            "player_points_model.pkl", "player_points_scaler.pkl", "player_points_features.pkl",
            "player_rebounds_model.pkl", "player_rebounds_scaler.pkl", "player_rebounds_features.pkl",
            "player_assists_model.pkl", "player_assists_scaler.pkl", "player_assists_features.pkl",
            "player_3pointers_model.pkl", "player_3pointers_scaler.pkl", "player_3pointers_features.pkl",
        ]:
            self.assertIn(name, files)
        # calibrator is optional (only written when a calibrator exists)
        self.assertIn("team_calibrator.pkl", files)


class TestRunPromotionGateFailClosed(unittest.TestCase):
    def test_no_incumbent_models(self):
        from model.nba_promotion_gate import run_nba_promotion_gate
        with tempfile.TemporaryDirectory() as tmp:
            res = run_nba_promotion_gate(models_dir=tmp, games_df=pd.DataFrame(), box_df=pd.DataFrame())
            # No canonical NBA files at all is a genuine no-incumbent set
            # (bootstrap-eligible), not an error and not insufficient data.
            self.assertEqual(res["decision"], "no_incumbent")
            self.assertIn("no active NBA common models found", res["reasons"][0])
            self.assertIn("dates", res)
            self.assertIn("cv", res)
            self.assertFalse(res["published"])
            self.assertIsNone(res["backup"])

    def test_no_incumbent_when_models_dir_missing(self):
        from model.nba_promotion_gate import run_nba_promotion_gate
        with tempfile.TemporaryDirectory() as tmp:
            missing = os.path.join(tmp, "does-not-exist")
            res = run_nba_promotion_gate(models_dir=missing, games_df=pd.DataFrame(),
                                         box_df=pd.DataFrame(), verbose=False)
            self.assertEqual(res["decision"], "no_incumbent")
            self.assertIn("no active NBA common models found", res["reasons"][0])
            self.assertFalse(res["published"])

    def test_no_incumbent_when_only_unrelated_or_nfl_files(self):
        from model.nba_promotion_gate import run_nba_promotion_gate
        with tempfile.TemporaryDirectory() as tmp:
            os.makedirs(os.path.join(tmp, "nfl"))
            with open(os.path.join(tmp, "nfl", "keep.txt"), "w") as f:
                f.write("nfl data")
            with open(os.path.join(tmp, "unrelated.json"), "w") as f:
                f.write('{"keep": true}')
            with open(os.path.join(tmp, "something_else.pkl"), "wb") as f:
                f.write(b"not a canonical NBA file")
            res = run_nba_promotion_gate(models_dir=tmp, games_df=pd.DataFrame(),
                                         box_df=pd.DataFrame(), verbose=False)
            self.assertEqual(res["decision"], "no_incumbent")
            self.assertFalse(res["published"])
            # Unrelated/NFL contents untouched.
            with open(os.path.join(tmp, "nfl", "keep.txt")) as f:
                self.assertEqual(f.read(), "nfl data")

    def test_partial_single_canonical_file_is_error(self):
        from model.nba_promotion_gate import run_nba_promotion_gate
        for name in ("team_winner_model.pkl", "player_points_model.pkl",
                     "team_calibrator.pkl"):
            with self.subTest(name=name), tempfile.TemporaryDirectory() as tmp:
                with open(os.path.join(tmp, name), "wb") as f:
                    f.write(b"partial")
                res = run_nba_promotion_gate(models_dir=tmp, games_df=pd.DataFrame(),
                                             box_df=pd.DataFrame(), verbose=False)
                # Some canonical file exists: partial set, never no_incumbent.
                self.assertEqual(res["decision"], "error")
                self.assertIn("team_model_metadata.pkl", res["reasons"][0])
                self.assertFalse(res["published"])

    def test_corrupt_metadata_is_error(self):
        from model.nba_promotion_gate import run_nba_promotion_gate
        for corrupt_name in ("team_model_metadata.pkl", "player_model_metadata.pkl"):
            with self.subTest(corrupt=corrupt_name), tempfile.TemporaryDirectory() as tmp:
                valid_name = ("player_model_metadata.pkl"
                              if corrupt_name == "team_model_metadata.pkl"
                              else "team_model_metadata.pkl")
                _write_meta(tmp, valid_name, {"data_max_date": "2026-01-01"})
                with open(os.path.join(tmp, corrupt_name), "w") as f:
                    f.write("not a pickle")
                res = run_nba_promotion_gate(models_dir=tmp, games_df=pd.DataFrame(),
                                             box_df=pd.DataFrame(), verbose=False)
                self.assertEqual(res["decision"], "error")
                self.assertIn("unreadable incumbent metadata file", res["reasons"][0])
                self.assertIn(corrupt_name, res["reasons"][0])
                self.assertFalse(res["published"])

    def test_metadata_without_parseable_date_is_error(self):
        from model.nba_promotion_gate import run_nba_promotion_gate
        with tempfile.TemporaryDirectory() as tmp:
            _write_meta(tmp, "team_model_metadata.pkl", {})
            _write_meta(tmp, "player_model_metadata.pkl", {})
            res = run_nba_promotion_gate(models_dir=tmp, games_df=pd.DataFrame(),
                                         box_df=pd.DataFrame(), verbose=False)
            self.assertEqual(res["decision"], "error")
            self.assertIn("trained_at", res["reasons"][0])
            self.assertFalse(res["published"])

    def test_missing_trained_at_fails_closed(self):
        from model.nba_promotion_gate import run_nba_promotion_gate
        with tempfile.TemporaryDirectory() as tmp:
            _write_meta(tmp, "team_model_metadata.pkl", {"cv_brier": 0.2})
            games = pd.DataFrame({"game_date": ["2026-01-01"]})
            res = run_nba_promotion_gate(models_dir=tmp, games_df=games, box_df=pd.DataFrame())
            # Both metadata files are required; absence is an error.
            self.assertEqual(res["decision"], "error")
            self.assertIn("trained_at", res["reasons"][0])

    def test_only_team_metadata_is_error(self):
        from model.nba_promotion_gate import run_nba_promotion_gate
        with tempfile.TemporaryDirectory() as tmp:
            _write_meta(tmp, "team_model_metadata.pkl",
                        {"data_max_date": "2026-01-01", "trained_at": "2026-01-02T00:00:00"})
            games = pd.DataFrame({"game_date": ["2026-02-01"]})
            res = run_nba_promotion_gate(models_dir=tmp, games_df=games, box_df=pd.DataFrame())
            self.assertEqual(res["decision"], "error")
            self.assertIn("player_model_metadata.pkl", res["reasons"][0])

    def test_declared_but_absent_incumbent_calibrator_is_error(self):
        from model.nba_promotion_gate import run_nba_promotion_gate
        with tempfile.TemporaryDirectory() as tmp:
            _write_meta(tmp, "team_model_metadata.pkl",
                        {"data_max_date": "2026-01-01", "has_calibrator": True})
            _write_meta(tmp, "player_model_metadata.pkl",
                        {"data_max_date": "2026-01-01"})
            res = run_nba_promotion_gate(models_dir=tmp, games_df=pd.DataFrame(),
                                         box_df=pd.DataFrame())
            self.assertEqual(res["decision"], "error")
            self.assertIn("team_calibrator.pkl", res["reasons"][0])

    def test_tune_defaults_false(self):
        import inspect
        from model.nba_promotion_gate import run_nba_promotion_gate
        sig = inspect.signature(run_nba_promotion_gate)
        self.assertIn("tune", sig.parameters)
        self.assertIs(sig.parameters["tune"].default, False)

    def test_no_new_cache_rows_fails_closed(self):
        from model.nba_promotion_gate import run_nba_promotion_gate
        with tempfile.TemporaryDirectory() as tmp:
            _write_meta(tmp, "team_model_metadata.pkl", {"trained_at": "2026-12-14T00:00:00"})
            _write_meta(tmp, "player_model_metadata.pkl", {"trained_at": "2026-12-14T00:00:00"})
            games = pd.DataFrame({"game_date": ["2026-01-01", "2026-01-02"]})
            res = run_nba_promotion_gate(models_dir=tmp, games_df=games, box_df=pd.DataFrame())
            self.assertEqual(res["decision"], "insufficient_data")
            self.assertIn("insufficient new data", res["reasons"][0])


class TestPublishValidationAndRollback(unittest.TestCase):
    def _make_staging(self, staging_dir, has_calibrator=False):
        # Build a complete staged set (all canonical files) with minimal metadata.
        # Calibrator is only required when declared.
        os.makedirs(staging_dir, exist_ok=True)
        names = nba_common_model_files()
        for name in names:
            if name == "team_calibrator.pkl" and not has_calibrator:
                continue
            p = os.path.join(staging_dir, name)
            if name == "team_model_metadata.pkl":
                joblib.dump({"trained_at": "2026-12-14T00:00:00", "has_calibrator": has_calibrator}, p)
            elif name == "player_model_metadata.pkl":
                joblib.dump({"trained_at": "2026-12-14T00:00:00", "is_trained": {pt: True for pt in PlayerPropModelTrainer.PROP_TYPES}}, p)
            else:
                # Minimal placeholder bytes; smoke test is patched in rollback test.
                with open(p, "wb") as f:
                    f.write(b"staged:" + name.encode("utf-8"))
        # If calibrator declared, it must exist.
        if has_calibrator:
            with open(os.path.join(staging_dir, "team_calibrator.pkl"), "wb") as f:
                f.write(b"staged:team_calibrator.pkl")

    def test_incomplete_set_rejected_and_live_untouched(self):
        with tempfile.TemporaryDirectory() as tmp:
            models_dir = os.path.join(tmp, "models")
            staging = os.path.join(tmp, "staging")
            os.makedirs(models_dir)
            os.makedirs(os.path.join(models_dir, "nfl"))
            os.makedirs(staging)

            # Live state that must remain untouched.
            with open(os.path.join(models_dir, "nfl", "keep.txt"), "w") as f:
                f.write("nfl")
            with open(os.path.join(models_dir, "unrelated.txt"), "w") as f:
                f.write("keep")
            joblib.dump({"trained_at": "old", "has_calibrator": False},
                        os.path.join(models_dir, "team_model_metadata.pkl"))
            with open(os.path.join(models_dir, "team_winner_model.pkl"), "wb") as f:
                f.write(b"old-winner")

            # Incomplete staging: missing most required files.
            joblib.dump({"trained_at": "new", "has_calibrator": False},
                        os.path.join(staging, "team_model_metadata.pkl"))
            joblib.dump({"trained_at": "new", "is_trained": {}},
                        os.path.join(staging, "player_model_metadata.pkl"))
            with open(os.path.join(staging, "team_winner_model.pkl"), "wb") as f:
                f.write(b"new-winner")

            with self.assertRaises(ValueError) as ctx:
                publish_nba_models(staging, models_dir)
            self.assertIn("missing required staged file", str(ctx.exception))

            self.assertEqual(_read(os.path.join(models_dir, "nfl", "keep.txt")), "nfl")
            self.assertEqual(_read(os.path.join(models_dir, "unrelated.txt")), "keep")
            self.assertEqual(_read_bytes(os.path.join(models_dir, "team_winner_model.pkl")), b"old-winner")
            old_meta = joblib.load(os.path.join(models_dir, "team_model_metadata.pkl"))
            self.assertEqual(old_meta["trained_at"], "old")

    def test_mid_copy_rollback_restores_nba_and_removes_new_files(self):
        from unittest import mock
        import model.nba_publish as nba_publish

        with tempfile.TemporaryDirectory() as tmp:
            models_dir = os.path.join(tmp, "models")
            staging = os.path.join(tmp, "staging")
            os.makedirs(models_dir)
            os.makedirs(os.path.join(models_dir, "nfl"))
            self._make_staging(staging, has_calibrator=False)

            # Existing live NBA files (subset) + unrelated/NFL.
            with open(os.path.join(models_dir, "nfl", "keep.txt"), "w") as f:
                f.write("nfl")
            with open(os.path.join(models_dir, "unrelated.json"), "w") as f:
                f.write('{"keep": true}')
            with open(os.path.join(models_dir, "team_winner_model.pkl"), "wb") as f:
                f.write(b"old-winner")
            joblib.dump({"trained_at": "old", "has_calibrator": False},
                        os.path.join(models_dir, "team_model_metadata.pkl"))
            joblib.dump({"trained_at": "old", "is_trained": {}},
                        os.path.join(models_dir, "player_model_metadata.pkl"))

            # team_margin_model.pkl does not exist live; the publish copy of it
            # will fail to simulate a crash mid-publish.
            failing_dst = os.path.join(models_dir, "team_margin_model.pkl")

            real_atomic = nba_publish._atomic_copy

            def flaky_atomic_copy(src, dst):
                if os.path.abspath(dst) == os.path.abspath(failing_dst):
                    raise RuntimeError("simulated mid-copy failure")
                return real_atomic(src, dst)

            with mock.patch.object(nba_publish, "_smoke_test_staged_models", lambda staging_dir: None):
                with mock.patch.object(nba_publish, "_atomic_copy", side_effect=flaky_atomic_copy):
                    with self.assertRaises(RuntimeError) as ctx:
                        publish_nba_models(staging, models_dir)
            self.assertIn("simulated mid-copy failure", str(ctx.exception))

            # Existing NBA files restored.
            self.assertEqual(_read_bytes(os.path.join(models_dir, "team_winner_model.pkl")), b"old-winner")
            old_team_meta = joblib.load(os.path.join(models_dir, "team_model_metadata.pkl"))
            self.assertEqual(old_team_meta["trained_at"], "old")
            old_player_meta = joblib.load(os.path.join(models_dir, "player_model_metadata.pkl"))
            self.assertEqual(old_player_meta["trained_at"], "old")

            # Newly introduced NBA file removed.
            self.assertFalse(os.path.exists(os.path.join(models_dir, "team_margin_model.pkl")))

            # Unrelated/NFL untouched.
            self.assertEqual(_read(os.path.join(models_dir, "nfl", "keep.txt")), "nfl")
            self.assertEqual(_read(os.path.join(models_dir, "unrelated.json")), '{"keep": true}')


class TestIncumbentCutoffParsing(unittest.TestCase):
    def test_data_max_date_preferred_with_trained_at_fallback_and_max(self):
        with tempfile.TemporaryDirectory() as tmp:
            # Team: data_max_date wins over a later trained_at.
            _write_meta(tmp, "team_model_metadata.pkl",
                        {"data_max_date": "2026-01-10", "trained_at": "2026-12-20T00:00:00"})
            # Player: no data_max_date, falls back to trained_at.
            _write_meta(tmp, "player_model_metadata.pkl",
                        {"trained_at": "2026-01-05T00:00:00"})
            cutoffs = parse_incumbent_cutoffs(tmp)
            self.assertIsNotNone(cutoffs)
            self.assertEqual(cutoffs["team"].date().isoformat(), "2026-01-10")
            self.assertEqual(cutoffs["player"].date().isoformat(), "2026-01-05")
            self.assertEqual(cutoffs["cutoff"].date().isoformat(), "2026-01-10")
            self.assertEqual(parse_incumbent_trained_at(tmp).date().isoformat(), "2026-01-10")

    def test_require_both_metadata_files(self):
        with tempfile.TemporaryDirectory() as tmp:
            _write_meta(tmp, "team_model_metadata.pkl", {"data_max_date": "2026-01-10"})
            self.assertIsNone(parse_incumbent_cutoffs(tmp))
            self.assertIsNone(parse_incumbent_trained_at(tmp))


class TestPlanHoldoutSplit(unittest.TestCase):
    def _games(self, per_date):
        rows = []
        for date, n in per_date:
            rows.extend({"game_date": date} for _ in range(n))
        return pd.DataFrame(rows) if rows else pd.DataFrame({"game_date": []})

    def _prop_counts(self, per_date):
        return {pt: {d: n for d, n in per_date} for pt in PlayerPropModelTrainer.PROP_TYPES}

    def test_latest_whole_dates_with_at_least_one_new_training_date(self):
        # Cutoff Jan 1; new dates Jan 2..Jan 6, 3 games + 4 prop rows each.
        games = self._games([("2026-01-01", 2)] +
                            [(f"2026-01-0{d}", 3) for d in range(2, 7)])
        counts = self._prop_counts([(f"2026-01-0{d}", 4) for d in range(2, 7)])
        plan, reason = plan_holdout_split(games, datetime.datetime(2026, 1, 1),
                                          prop_counts=counts, min_games=10, min_prop_rows=10)
        self.assertIsNone(reason)
        # Smallest latest suffix with >=10 games (4 dates x 3) and >=10 props.
        self.assertEqual(plan["holdout_dates"],
                         ["2026-01-03", "2026-01-04", "2026-01-05", "2026-01-06"])
        self.assertEqual(plan["train_max_date"], "2026-01-02")
        self.assertEqual(plan["train_new_dates"], ["2026-01-02"])
        self.assertGreaterEqual(plan["holdout_games"], 10)
        self.assertTrue(all(v >= 10 for v in plan["holdout_prop_rows"].values()))

    def test_reserve_shortest_qualifying_holdout(self):
        games = self._games([(f"2026-01-0{d}", 6) for d in range(2, 7)])
        plan, reason = plan_holdout_split(games, datetime.datetime(2026, 1, 1), min_games=10)
        self.assertIsNone(reason)
        self.assertEqual(plan["train_max_date"], "2026-01-04")
        self.assertEqual(plan["holdout_dates"], ["2026-01-05", "2026-01-06"])

    def test_insufficient_when_reserving_training_date_starves_holdout(self):
        games = self._games([(f"2026-01-0{d}", 2) for d in range(2, 6)])
        counts = self._prop_counts([(f"2026-01-0{d}", 4) for d in range(2, 6)])
        plan, reason = plan_holdout_split(games, datetime.datetime(2026, 1, 1),
                                          prop_counts=counts, min_games=10, min_prop_rows=10)
        self.assertIsNone(plan)
        self.assertIn("insufficient new data", reason)

    def test_insufficient_prop_rows_stat(self):
        # 5 new dates x 2 prop rows: reserving Jan 2 for training leaves
        # only 8 prop rows per stat in any later holdout (< 10).
        games = self._games([(f"2026-01-0{d}", 5) for d in range(2, 7)])
        counts = self._prop_counts([(f"2026-01-0{d}", 2) for d in range(2, 7)])
        plan, reason = plan_holdout_split(games, datetime.datetime(2026, 1, 1),
                                          prop_counts=counts, min_games=10, min_prop_rows=10)
        self.assertIsNone(plan)
        self.assertIn("insufficient new data", reason)
        self.assertIn("Points", reason)

    def test_no_new_dates(self):
        games = self._games([("2026-01-01", 3)])
        plan, reason = plan_holdout_split(games, datetime.datetime(2026, 1, 1),
                                          prop_counts=self._prop_counts([]),
                                          min_games=1, min_prop_rows=1)
        self.assertIsNone(plan)
        self.assertIn("insufficient new data", reason)


class TestEvaluatePromotionStrict(unittest.TestCase):
    def _metrics(self, brier, rmse, mae, prop_mae=1.0, prop_rmse=1.5):
        return {
            "team_winner_brier": brier,
            "team_margin_rmse": rmse,
            "team_margin_mae": mae,
            "props": {pt: {"mae": prop_mae, "rmse": prop_rmse}
                      for pt in PlayerPropModelTrainer.PROP_TYPES},
        }

    def test_exact_tie_does_not_promote(self):
        inc = self._metrics(0.20, 12.0, 9.0)
        cand = self._metrics(0.20, 12.0, 9.0)
        ok, failures = evaluate_promotion(cand, inc)
        self.assertFalse(ok)
        self.assertIn("no_strict_improvement", failures)

    def test_one_strict_improvement_with_ties_promotes(self):
        inc = self._metrics(0.20, 12.0, 9.0)
        cand = self._metrics(0.19, 12.0, 9.0)  # only brier strictly better
        ok, failures = evaluate_promotion(cand, inc)
        self.assertTrue(ok)
        self.assertEqual(failures, [])

    def test_improvement_with_regression_rejected(self):
        inc = self._metrics(0.20, 12.0, 9.0)
        cand = self._metrics(0.18, 13.0, 8.0)  # margin rmse regresses
        ok, failures = evaluate_promotion(cand, inc)
        self.assertFalse(ok)
        self.assertIn("team_margin_rmse", failures)


class TestTeamHoldoutAlignment(unittest.TestCase):
    def _sel(self, order, targets):
        X = pd.DataFrame({"f": [float(len(order) - i) for i in range(len(order))]})
        meta = pd.DataFrame({
            "game_id": order,
            "game_date": ["2026-02-01"] * len(order),
            "home_team": ["A"] * len(order),
            "away_team": ["B"] * len(order),
        })
        y_w = np.array([targets[g][0] for g in order])
        y_m = np.array([targets[g][1] for g in order], dtype=float)
        return X, y_w, y_m, meta

    def test_same_keys_targets_reordered(self):
        targets = {"g1": (1, 3.0), "g2": (0, -2.0)}
        inc = self._sel(["g1", "g2"], targets)
        cand = self._sel(["g2", "g1"], targets)
        out_inc, out_cand = _align_team_holdout_selections(inc, cand)
        self.assertEqual(list(out_inc[3]["game_id"]), list(out_cand[3]["game_id"]))
        self.assertTrue(np.array_equal(out_inc[1], out_cand[1]))
        self.assertTrue(np.allclose(out_inc[2], out_cand[2]))

    def test_target_mismatch_raises(self):
        inc = self._sel(["g1"], {"g1": (1, 3.0)})
        cand = self._sel(["g1"], {"g1": (0, 3.0)})
        with self.assertRaises(ValueError):
            _align_team_holdout_selections(inc, cand)

    def test_key_mismatch_raises(self):
        inc = self._sel(["g1"], {"g1": (1, 3.0)})
        cand = self._sel(["g2"], {"g2": (1, 3.0)})
        with self.assertRaises(ValueError):
            _align_team_holdout_selections(inc, cand)


class TestStagedValidationHelpers(unittest.TestCase):
    def test_record_data_max_date_in_both_metadata(self):
        with tempfile.TemporaryDirectory() as tmp:
            _write_meta(tmp, "team_model_metadata.pkl", {"trained_at": "2026-01-02T00:00:00"})
            _write_meta(tmp, "player_model_metadata.pkl", {"trained_at": "2026-01-02T00:00:00"})
            _record_data_max_date(tmp, "2026-03-04")
            for name in ("team_model_metadata.pkl", "player_model_metadata.pkl"):
                meta = joblib.load(os.path.join(tmp, name))
                self.assertEqual(meta["data_max_date"], "2026-03-04")

    def test_declared_but_absent_staged_calibrator_rejected(self):
        with tempfile.TemporaryDirectory() as tmp:
            _write_meta(tmp, "team_model_metadata.pkl", {"has_calibrator": True})
            _write_meta(tmp, "player_model_metadata.pkl", {})
            with self.assertRaises(ValueError) as ctx:
                _validate_staged_metadata(tmp)
            self.assertIn("team_calibrator.pkl", str(ctx.exception))

    def test_missing_backup_rejected(self):
        with self.assertRaises(ValueError):
            _require_backup(None)
        with tempfile.TemporaryDirectory() as tmp:
            missing = os.path.join(tmp, "nope")
            with self.assertRaises(ValueError):
                _require_backup(missing)
            self.assertEqual(_require_backup(tmp), tmp)


if __name__ == "__main__":
    unittest.main()
