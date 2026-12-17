"""Routing tests: train_models must go through the NBA promotion gate.

These tests mock the gate, loaders, trainers, and publisher. They never run
live training and never touch the real ``data/models`` directory.
"""

import importlib.util
import inspect
import io
import os
import sys
import tempfile
import unittest
from contextlib import ExitStack, redirect_stdout
from unittest import mock

import joblib
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from model import train_models as tm  # noqa: E402

PROP_TYPES = ["Points", "Rebounds", "Assists", "3-Pointers"]


def _games():
    return pd.DataFrame({"game_date": ["2026-01-01", "2026-02-01", "2026-03-01"]})


def _box():
    return pd.DataFrame(
        {
            "game_date": ["2026-01-01", "2026-02-01"],
            "player_name": ["Player A", "Player B"],
        }
    )


def _metrics(brier, rmse, mae):
    return {
        "team_winner_brier": brier,
        "team_margin_rmse": rmse,
        "team_margin_mae": mae,
        "props": {pt: {"mae": 1.25, "rmse": 2.5, "n_rows": 12} for pt in PROP_TYPES},
    }


def _gate_result(decision, reasons=None, **overrides):
    result = {
        "decision": decision,
        "reasons": list(reasons or []),
        "metrics": {
            "incumbent": _metrics(0.20, 12.0, 9.0),
            "candidate": _metrics(0.18, 11.0, 8.0),
        },
        "holdout": {"games": 12, "team_rows": 12},
        "backup": "/tmp/gate-backup" if decision == "promote" else None,
        "published": decision == "promote",
    }
    result.update(overrides)
    return result


class FakeTeamTrainer:
    PROP_TYPES = PROP_TYPES
    instances = []

    def __init__(self, model_dir="data/models"):
        self.model_dir = model_dir
        self.calls = []
        self.cv_accuracy = 0.61
        self.cv_brier = 0.19
        self.cv_log_loss = 0.55
        self.cv_ece = 0.03
        self.cv_margin_rmse = 11.0
        self.cv_margin_mae = 8.5
        self.margin_residual_std = 12.0
        self.feature_importance = [f"f{i}" for i in range(12)]
        FakeTeamTrainer.instances.append(self)

    def _dataset(self, kind):
        self.calls.append(kind)
        X = pd.DataFrame({"f": range(60)})
        meta = pd.DataFrame({"game_date": ["2026-01-01"] * 60})
        return X, [0] * 60, [1.0] * 60, meta

    def prepare_training_data(self, games_df, box_df):
        return self._dataset("prepare")

    def tune_hyperparameters(self, games_df, box_df):
        return self._dataset("tune")

    def train_winner_model(self, X, y, game_dates=None):
        self.calls.append("train_winner")

    def train_margin_model(self, X, y, game_dates=None):
        self.calls.append("train_margin")

    def save_models(self, path=None):
        joblib.dump({}, os.path.join(path or self.model_dir, "team_model_metadata.pkl"))
        self.calls.append(("save", path or self.model_dir))


class FakeSmallTeamTrainer(FakeTeamTrainer):
    instances = []

    def _dataset(self, kind):
        self.calls.append(kind)
        X = pd.DataFrame({"f": range(3)})
        meta = pd.DataFrame({"game_date": ["2026-01-01"] * 3})
        return X, [0] * 3, [1.0] * 3, meta


class FakePropTrainer:
    PROP_TYPES = PROP_TYPES
    instances = []

    def __init__(self, model_dir="data/models"):
        self.model_dir = model_dir
        self.calls = []
        self.minutes_cv_mae = 1.2
        self.cv_scores = {pt: 1.0 for pt in PROP_TYPES}
        self.cv_rmse = {pt: 1.5 for pt in PROP_TYPES}
        self.cv_ou_brier = {pt: 0.2 for pt in PROP_TYPES}
        self.feature_importance = {pt: {} for pt in PROP_TYPES}
        self.is_trained = {pt: True for pt in PROP_TYPES}
        FakePropTrainer.instances.append(self)

    def train_all_models(self, games_df, box_df, min_prior_games=5, tune=False):
        self.calls.append(("train_all", min_prior_games, tune))

    def save_models(self, path=None):
        joblib.dump({}, os.path.join(path or self.model_dir, "player_model_metadata.pkl"))
        self.calls.append(("save", path or self.model_dir))


def _write(path, text):
    with open(path, "w") as f:
        f.write(text)


def _write_team_metadata(models_dir, cv_accuracy=0.66):
    joblib.dump(
        {
            "cv_accuracy": cv_accuracy,
            "cv_brier": 0.21,
            "cv_log_loss": 0.6,
            "cv_ece": 0.04,
            "cv_margin_rmse": 12.5,
            "cv_margin_mae": 9.5,
            "margin_residual_std": 13.0,
            "trained_at": "2026-01-15T00:00:00",
            "feature_importance": ["elo"],
        },
        os.path.join(models_dir, "team_model_metadata.pkl"),
    )


class _Base(unittest.TestCase):
    def setUp(self):
        FakeTeamTrainer.instances = []
        FakePropTrainer.instances = []
        FakeSmallTeamTrainer.instances = []
        self.games = _games()
        self.box = _box()

    def _patch_loaders(self, stack, games=None, box=None):
        games = self.games if games is None else games
        box = self.box if box is None else box
        load_games = stack.enter_context(
            mock.patch.object(tm, "load_clean_game_results", return_value=games)
        )
        load_box = stack.enter_context(
            mock.patch.object(tm, "load_clean_player_box_scores", return_value=box)
        )
        return load_games, load_box


class TestRunTrainingGateRouting(_Base):
    def test_incumbent_promotion_routes_through_gate_and_records(self):
        with tempfile.TemporaryDirectory() as tmp:
            models_dir = os.path.join(tmp, "models")
            backup_dir = os.path.join(tmp, "models_backups")
            os.makedirs(models_dir)
            _write(os.path.join(models_dir, "team_winner_model.pkl"), "old")
            _write_team_metadata(models_dir, cv_accuracy=0.66)

            with ExitStack() as stack:
                self._patch_loaders(stack)
                gate = stack.enter_context(
                    mock.patch.object(
                        tm, "run_nba_promotion_gate",
                        return_value=_gate_result("promote"),
                    )
                )
                stack.enter_context(mock.patch.object(tm, "TeamBetModelTrainer", FakeTeamTrainer))
                stack.enter_context(mock.patch.object(tm, "PlayerPropModelTrainer", FakePropTrainer))
                publish = stack.enter_context(mock.patch.object(tm, "publish_nba_models"))
                backup = stack.enter_context(mock.patch.object(tm, "backup_existing_models"))
                record = stack.enter_context(mock.patch.object(tm, "save_model_training_record"))

                res = tm.run_training(
                    days_back=365, use_cache=True, tune=True, verbose=False,
                    models_dir=models_dir, backup_dir=backup_dir,
                )

            gate.assert_called_once()
            kwargs = gate.call_args.kwargs
            self.assertEqual(kwargs["models_dir"], models_dir)
            self.assertEqual(kwargs["backup_dir"], backup_dir)
            self.assertIs(kwargs["games_df"], self.games)
            self.assertIs(kwargs["box_df"], self.box)
            self.assertTrue(kwargs["tune"])
            self.assertFalse(kwargs["verbose"])

            self.assertEqual(FakeTeamTrainer.instances, [])
            self.assertEqual(FakePropTrainer.instances, [])
            publish.assert_not_called()
            backup.assert_not_called()

            record.assert_called_once()
            self.assertAlmostEqual(record.call_args.kwargs["cv_accuracy"], 0.66)
            self.assertEqual(record.call_args.kwargs["training_samples"], len(self.games))

            self.assertEqual(res["decision"], "promote")
            self.assertTrue(res["published"])
            self.assertTrue(res["team_model"]["trained"])
            self.assertAlmostEqual(res["team_model"]["cv_accuracy"], 0.66)
            self.assertEqual(res["backup"], "/tmp/gate-backup")
            self.assertEqual(res["metrics"]["candidate"]["team_winner_brier"], 0.18)
            self.assertEqual(res["errors"], [])
            self.assertEqual(
                _read_sentinel(models_dir), "old"
            )

    def test_incumbent_rejected_never_trains_publishes_or_records(self):
        with tempfile.TemporaryDirectory() as tmp:
            models_dir = os.path.join(tmp, "models")
            os.makedirs(models_dir)
            _write(os.path.join(models_dir, "team_winner_model.pkl"), "old")

            with ExitStack() as stack:
                self._patch_loaders(stack)
                gate = stack.enter_context(
                    mock.patch.object(
                        tm, "run_nba_promotion_gate",
                        return_value=_gate_result(
                            "rejected", reasons=["team_winner_brier"]
                        ),
                    )
                )
                stack.enter_context(mock.patch.object(tm, "TeamBetModelTrainer", FakeTeamTrainer))
                stack.enter_context(mock.patch.object(tm, "PlayerPropModelTrainer", FakePropTrainer))
                publish = stack.enter_context(mock.patch.object(tm, "publish_nba_models"))
                record = stack.enter_context(mock.patch.object(tm, "save_model_training_record"))

                res = tm.run_training(
                    use_cache=True, tune=False, verbose=False,
                    models_dir=models_dir, backup_dir=os.path.join(tmp, "b"),
                )

            gate.assert_called_once()
            self.assertEqual(FakeTeamTrainer.instances, [])
            self.assertEqual(FakePropTrainer.instances, [])
            publish.assert_not_called()
            record.assert_not_called()
            self.assertEqual(res["decision"], "rejected")
            self.assertFalse(res["team_model"]["trained"])
            self.assertFalse(res["published"])
            self.assertIn("team_winner_brier", res["errors"])
            self.assertIsNone(res["technical_error"])
            self.assertEqual(_read_sentinel(models_dir), "old")

    def test_gate_insufficient_data_never_trains_or_records(self):
        with tempfile.TemporaryDirectory() as tmp:
            models_dir = os.path.join(tmp, "models")
            os.makedirs(models_dir)
            _write(os.path.join(models_dir, "team_winner_model.pkl"), "old")

            with ExitStack() as stack:
                self._patch_loaders(stack)
                stack.enter_context(
                    mock.patch.object(
                        tm, "run_nba_promotion_gate",
                        return_value=_gate_result(
                            "insufficient_data",
                            reasons=["insufficient new data: 2 cached games"],
                        ),
                    )
                )
                stack.enter_context(mock.patch.object(tm, "TeamBetModelTrainer", FakeTeamTrainer))
                publish = stack.enter_context(mock.patch.object(tm, "publish_nba_models"))
                record = stack.enter_context(mock.patch.object(tm, "save_model_training_record"))

                res = tm.run_training(
                    use_cache=True, verbose=False, models_dir=models_dir,
                    backup_dir=os.path.join(tmp, "b"),
                )

            self.assertEqual(FakeTeamTrainer.instances, [])
            publish.assert_not_called()
            record.assert_not_called()
            self.assertEqual(res["decision"], "insufficient_data")
            self.assertFalse(res["team_model"]["trained"])

    def test_gate_technical_error_is_fail_closed(self):
        with tempfile.TemporaryDirectory() as tmp:
            models_dir = os.path.join(tmp, "models")
            os.makedirs(models_dir)
            _write(os.path.join(models_dir, "team_winner_model.pkl"), "old")

            with ExitStack() as stack:
                self._patch_loaders(stack)
                stack.enter_context(
                    mock.patch.object(
                        tm, "run_nba_promotion_gate",
                        side_effect=RuntimeError("gate boom"),
                    )
                )
                stack.enter_context(mock.patch.object(tm, "TeamBetModelTrainer", FakeTeamTrainer))
                publish = stack.enter_context(mock.patch.object(tm, "publish_nba_models"))
                record = stack.enter_context(mock.patch.object(tm, "save_model_training_record"))

                res = tm.run_training(
                    use_cache=True, verbose=False, models_dir=models_dir,
                    backup_dir=os.path.join(tmp, "b"),
                )

            self.assertEqual(FakeTeamTrainer.instances, [])
            publish.assert_not_called()
            record.assert_not_called()
            self.assertEqual(res["decision"], "error")
            self.assertIn("gate boom", res["technical_error"])
            self.assertFalse(res["team_model"]["trained"])
            self.assertEqual(_read_sentinel(models_dir), "old")

    def test_no_cached_games_returns_without_gate(self):
        with tempfile.TemporaryDirectory() as tmp:
            models_dir = os.path.join(tmp, "models")
            with ExitStack() as stack:
                self._patch_loaders(
                    stack, games=pd.DataFrame(columns=["game_date"])
                )
                gate = stack.enter_context(
                    mock.patch.object(tm, "run_nba_promotion_gate")
                )
                res = tm.run_training(
                    use_cache=True, verbose=False, models_dir=models_dir
                )
            gate.assert_not_called()
            self.assertEqual(res["errors"], ["No cached game results found"])
            self.assertFalse(res["team_model"]["trained"])

    def test_cached_full_quick_all_route_through_gate(self):
        with tempfile.TemporaryDirectory() as tmp:
            models_dir = os.path.join(tmp, "models")
            backup_dir = os.path.join(tmp, "backups")
            os.makedirs(models_dir)
            _write(os.path.join(models_dir, "team_winner_model.pkl"), "old")

            cases = [
                ("cached", {"days_back": 123, "tune": True}, 123, True),
                ("full", {"days_back": 30, "tune": False}, 30, False),
                ("quick", {}, 60, False),
            ]
            for name, call_kwargs, expected_days, expected_tune in cases:
                with self.subTest(entry=name), ExitStack() as stack:
                    load_games, _load_box = self._patch_loaders(stack)
                    gate = stack.enter_context(
                        mock.patch.object(
                            tm, "run_nba_promotion_gate",
                            return_value=_gate_result("rejected", reasons=["x"]),
                        )
                    )
                    api_sync = stack.enter_context(
                        mock.patch.object(tm, "_sync_recent_api_data_into_cache")
                    )
                    espn_sync = stack.enter_context(
                        mock.patch.object(tm, "_run_espn_sync")
                    )
                    record = stack.enter_context(
                        mock.patch.object(tm, "save_model_training_record")
                    )

                    if name == "cached":
                        res = tm.run_cached_training(
                            verbose=False, models_dir=models_dir,
                            backup_dir=backup_dir, espn_sync=True,
                            espn_season=2027, **call_kwargs,
                        )
                        espn_sync.assert_called_once_with(2027)
                        api_sync.assert_not_called()
                    elif name == "full":
                        res = tm.run_full_training(
                            verbose=False, models_dir=models_dir,
                            backup_dir=backup_dir, **call_kwargs,
                        )
                        api_sync.assert_called_once_with(30)
                    else:
                        res = tm.quick_train(
                            verbose=False, models_dir=models_dir,
                            backup_dir=backup_dir,
                        )

                    gate.assert_called_once()
                    kwargs = gate.call_args.kwargs
                    self.assertEqual(kwargs["models_dir"], models_dir)
                    self.assertEqual(kwargs["backup_dir"], backup_dir)
                    self.assertIs(kwargs["games_df"], self.games)
                    self.assertIs(kwargs["box_df"], self.box)
                    self.assertEqual(kwargs["tune"], expected_tune)
                    self.assertFalse(kwargs["verbose"])
                    self.assertEqual(load_games.call_args.kwargs["days"], expected_days)
                    record.assert_not_called()
                    self.assertEqual(res["decision"], "rejected")
                    self.assertEqual(_read_sentinel(models_dir), "old")


def _read_sentinel(models_dir):
    with open(os.path.join(models_dir, "team_winner_model.pkl")) as f:
        return f.read()


class TestBootstrap(_Base):
    def test_bootstrap_into_temp_and_publish_when_truly_empty(self):
        publish_calls = []

        def fake_publish(staging_dir, models_dir):
            publish_calls.append((staging_dir, models_dir, os.path.isdir(staging_dir)))
            os.makedirs(models_dir, exist_ok=True)
            joblib.dump(
                {"cv_accuracy": 0.62, "trained_at": "2026-03-02T00:00:00"},
                os.path.join(models_dir, "team_model_metadata.pkl"),
            )

        with tempfile.TemporaryDirectory() as tmp:
            models_dir = os.path.join(tmp, "models")
            os.makedirs(models_dir)  # truly empty

            with ExitStack() as stack:
                self._patch_loaders(stack)
                gate = stack.enter_context(
                    mock.patch.object(
                        tm, "run_nba_promotion_gate",
                        return_value=_gate_result(
                            "no_incumbent",
                            reasons=["no active NBA common models found"],
                            metrics={}, published=False,
                        ),
                    )
                )
                stack.enter_context(mock.patch.object(tm, "TeamBetModelTrainer", FakeTeamTrainer))
                stack.enter_context(mock.patch.object(tm, "PlayerPropModelTrainer", FakePropTrainer))
                stack.enter_context(mock.patch.object(tm, "publish_nba_models", fake_publish))
                record = stack.enter_context(mock.patch.object(tm, "save_model_training_record"))

                res = tm.run_training(
                    use_cache=True, tune=True, verbose=False,
                    models_dir=models_dir, backup_dir=os.path.join(tmp, "b"),
                )

            gate.assert_called_once()
            self.assertTrue(gate.call_args.kwargs["tune"])
            self.assertEqual(len(FakeTeamTrainer.instances), 1)
            self.assertEqual(len(FakePropTrainer.instances), 1)
            team = FakeTeamTrainer.instances[0]
            props = FakePropTrainer.instances[0]
            self.assertIn("tune", team.calls)
            self.assertIn(("train_all", 5, True), props.calls)
            self.assertIn(("save", team.model_dir), team.calls)
            self.assertIn(("save", props.model_dir), props.calls)
            self.assertNotEqual(team.model_dir, models_dir)
            self.assertEqual(team.model_dir, props.model_dir)

            self.assertEqual(len(publish_calls), 1)
            staging_dir, published_to, staging_existed = publish_calls[0]
            self.assertEqual(staging_dir, team.model_dir)
            self.assertEqual(published_to, models_dir)
            self.assertTrue(staging_existed)
            self.assertFalse(os.path.exists(staging_dir))  # temp cleaned up

            record.assert_called_once()
            self.assertAlmostEqual(record.call_args.kwargs["cv_accuracy"], 0.61)
            self.assertEqual(record.call_args.kwargs["training_samples"], 60)

            self.assertEqual(res["decision"], "promote")
            self.assertTrue(res["bootstrap"])
            self.assertTrue(res["published"])
            self.assertTrue(res["team_model"]["trained"])
            self.assertAlmostEqual(res["team_model"]["cv_accuracy"], 0.61)
            self.assertTrue(res["player_models"]["trained"])
            self.assertEqual(res["errors"], [])

    def test_partial_incumbent_refuses_bootstrap(self):
        with tempfile.TemporaryDirectory() as tmp:
            models_dir = os.path.join(tmp, "models")
            os.makedirs(models_dir)
            _write(os.path.join(models_dir, "player_points_model.pkl"), "partial")

            with ExitStack() as stack:
                self._patch_loaders(stack)
                stack.enter_context(
                    mock.patch.object(
                        tm, "run_nba_promotion_gate",
                        return_value=_gate_result(
                            "no_incumbent", metrics={}, published=False
                        ),
                    )
                )
                stack.enter_context(mock.patch.object(tm, "TeamBetModelTrainer", FakeTeamTrainer))
                stack.enter_context(mock.patch.object(tm, "PlayerPropModelTrainer", FakePropTrainer))
                publish = stack.enter_context(mock.patch.object(tm, "publish_nba_models"))
                record = stack.enter_context(mock.patch.object(tm, "save_model_training_record"))

                res = tm.run_training(
                    use_cache=True, verbose=False, models_dir=models_dir,
                    backup_dir=os.path.join(tmp, "b"),
                )

            self.assertEqual(FakeTeamTrainer.instances, [])
            publish.assert_not_called()
            record.assert_not_called()
            self.assertFalse(res["team_model"]["trained"])
            self.assertIn("refusing bootstrap", res["technical_error"].lower())
            with open(os.path.join(models_dir, "player_points_model.pkl")) as f:
                self.assertEqual(f.read(), "partial")

    def test_bootstrap_publish_failure_publishes_nothing_and_no_record(self):
        with tempfile.TemporaryDirectory() as tmp:
            models_dir = os.path.join(tmp, "models")
            os.makedirs(models_dir)

            with ExitStack() as stack:
                self._patch_loaders(stack)
                stack.enter_context(
                    mock.patch.object(
                        tm, "run_nba_promotion_gate",
                        return_value=_gate_result(
                            "no_incumbent", metrics={}, published=False
                        ),
                    )
                )
                stack.enter_context(mock.patch.object(tm, "TeamBetModelTrainer", FakeTeamTrainer))
                stack.enter_context(mock.patch.object(tm, "PlayerPropModelTrainer", FakePropTrainer))
                stack.enter_context(
                    mock.patch.object(
                        tm, "publish_nba_models",
                        side_effect=RuntimeError("publish boom"),
                    )
                )
                record = stack.enter_context(mock.patch.object(tm, "save_model_training_record"))

                res = tm.run_training(
                    use_cache=True, verbose=False, models_dir=models_dir,
                    backup_dir=os.path.join(tmp, "b"),
                )

            record.assert_not_called()
            self.assertFalse(res["team_model"]["trained"])
            self.assertIn("publish boom", res["technical_error"])
            self.assertEqual(os.listdir(models_dir), [])
            self.assertFalse(os.path.exists(FakeTeamTrainer.instances[0].model_dir))

    def test_technical_error_never_bootstraps_an_empty_directory(self):
        with tempfile.TemporaryDirectory() as tmp, ExitStack() as stack:
            self._patch_loaders(stack)
            stack.enter_context(mock.patch.object(
                tm, "run_nba_promotion_gate",
                return_value=_gate_result("error", reasons=["failed"], published=False),
            ))
            bootstrap = stack.enter_context(mock.patch.object(tm, "_bootstrap_initial_models"))
            result = tm.run_training(use_cache=True, verbose=False, models_dir=tmp)
            bootstrap.assert_not_called()
            self.assertEqual(tm._cli_exit_code(result), 1)

    def test_publish_failed_verdict_is_technical_and_never_records(self):
        with tempfile.TemporaryDirectory() as tmp:
            models_dir = os.path.join(tmp, "models")
            os.makedirs(models_dir)
            _write(os.path.join(models_dir, "team_winner_model.pkl"), "old")
            with ExitStack() as stack:
                self._patch_loaders(stack)
                stack.enter_context(
                    mock.patch.object(
                        tm, "run_nba_promotion_gate",
                        return_value=_gate_result(
                            "publish_failed",
                            reasons=["promotion publish failed: disk full"],
                            published=False,
                        ),
                    )
                )
                stack.enter_context(mock.patch.object(tm, "TeamBetModelTrainer", FakeTeamTrainer))
                publish = stack.enter_context(mock.patch.object(tm, "publish_nba_models"))
                record = stack.enter_context(mock.patch.object(tm, "save_model_training_record"))
                res = tm.run_training(
                    use_cache=True, verbose=False, models_dir=models_dir,
                    backup_dir=os.path.join(tmp, "b"),
                )
            self.assertEqual(FakeTeamTrainer.instances, [])
            publish.assert_not_called()
            record.assert_not_called()
            self.assertEqual(res["decision"], "publish_failed")
            self.assertFalse(res["team_model"]["trained"])
            self.assertTrue(res["technical_error"])
            self.assertEqual(tm._cli_exit_code(res), 1)

    def test_bootstrap_insufficient_team_data_no_publish(self):
        with tempfile.TemporaryDirectory() as tmp:
            models_dir = os.path.join(tmp, "models")
            os.makedirs(models_dir)

            with ExitStack() as stack:
                self._patch_loaders(stack)
                stack.enter_context(
                    mock.patch.object(
                        tm, "run_nba_promotion_gate",
                        return_value=_gate_result(
                            "no_incumbent", metrics={}, published=False
                        ),
                    )
                )
                stack.enter_context(
                    mock.patch.object(tm, "TeamBetModelTrainer", FakeSmallTeamTrainer)
                )
                stack.enter_context(mock.patch.object(tm, "PlayerPropModelTrainer", FakePropTrainer))
                publish = stack.enter_context(mock.patch.object(tm, "publish_nba_models"))
                record = stack.enter_context(mock.patch.object(tm, "save_model_training_record"))

                res = tm.run_training(
                    use_cache=True, verbose=False, models_dir=models_dir,
                    backup_dir=os.path.join(tmp, "b"),
                )

            publish.assert_not_called()
            record.assert_not_called()
            self.assertFalse(res["team_model"]["trained"])
            self.assertIn("Insufficient team training data", res["errors"])
            self.assertEqual(os.listdir(models_dir), [])


class TestRunTrainingRealGate(_Base):
    """run_training through the REAL gate; only bootstrap + external IO mocked.

    ``tm.run_nba_promotion_gate`` is deliberately NOT patched here: the real
    gate decides ``no_incumbent`` vs ``error`` from the temp models_dir.
    Cache loaders and the training-history DB write are mocked (external
    IO), as is ``_bootstrap_initial_models``. No trainer/publish mocks are
    needed because the mocked bootstrap replaces that whole path.
    """

    def _bootstrap_success(self):
        return (
            True,
            {"cv_accuracy": 0.61, "samples": 60, "trained": True,
             "cv": {"cv_accuracy": 0.61}},
            {"trained": True},
            [],
            None,
        )

    def test_real_gate_no_incumbent_bootstraps(self):
        for case in ("empty", "missing_dir", "unrelated_only"):
            with self.subTest(case=case), tempfile.TemporaryDirectory() as tmp:
                models_dir = os.path.join(tmp, "models")
                if case == "empty":
                    os.makedirs(models_dir)
                elif case == "unrelated_only":
                    os.makedirs(os.path.join(models_dir, "nfl"))
                    _write(os.path.join(models_dir, "nfl", "keep.txt"), "nfl")
                    _write(os.path.join(models_dir, "unrelated.json"), '{"keep": true}')
                # "missing_dir": models_dir is never created by the test.

                with ExitStack() as stack:
                    self._patch_loaders(stack)
                    bootstrap = stack.enter_context(
                        mock.patch.object(
                            tm, "_bootstrap_initial_models",
                            return_value=self._bootstrap_success(),
                        )
                    )
                    record = stack.enter_context(
                        mock.patch.object(tm, "save_model_training_record")
                    )
                    res = tm.run_training(
                        use_cache=True, tune=True, verbose=False,
                        models_dir=models_dir, backup_dir=os.path.join(tmp, "b"),
                    )

                # Real gate verdict: genuinely no canonical NBA files.
                self.assertEqual(res["promotion_gate"]["decision"], "no_incumbent")
                self.assertFalse(tm._has_nba_incumbent(models_dir))

                bootstrap.assert_called_once()
                args, kwargs = bootstrap.call_args
                self.assertIs(args[0], self.games)
                self.assertIs(args[1], self.box)
                self.assertEqual(args[2], models_dir)
                self.assertTrue(kwargs["tune"])
                self.assertFalse(kwargs["verbose"])

                record.assert_called_once()
                self.assertEqual(res["decision"], "promote")
                self.assertTrue(res["bootstrap_attempted"])
                self.assertTrue(res["bootstrap"])
                self.assertTrue(res["published"])
                self.assertTrue(res["team_model"]["trained"])
                self.assertEqual(res["errors"], [])

                # Bootstrap was mocked, so the gate wrote no canonical
                # files; unrelated/NFL contents (if any) are untouched.
                if case == "unrelated_only":
                    with open(os.path.join(models_dir, "nfl", "keep.txt")) as f:
                        self.assertEqual(f.read(), "nfl")
                    with open(os.path.join(models_dir, "unrelated.json")) as f:
                        self.assertEqual(f.read(), '{"keep": true}')
                elif os.path.isdir(models_dir):
                    self.assertEqual(os.listdir(models_dir), [])

    def test_real_gate_partial_or_corrupt_is_error_and_never_bootstraps(self):
        def _single_file(models_dir):
            _write(os.path.join(models_dir, "team_winner_model.pkl"), "partial")

        def _only_team_metadata(models_dir):
            joblib.dump({"data_max_date": "2026-01-01"},
                        os.path.join(models_dir, "team_model_metadata.pkl"))

        def _corrupt_team_metadata(models_dir):
            _write(os.path.join(models_dir, "team_model_metadata.pkl"), "not a pickle")
            joblib.dump({"data_max_date": "2026-01-01"},
                        os.path.join(models_dir, "player_model_metadata.pkl"))

        def _snapshot(models_dir):
            snap = {}
            for root, _dirs, files in os.walk(models_dir):
                for name in files:
                    path = os.path.join(root, name)
                    with open(path, "rb") as f:
                        snap[os.path.relpath(path, models_dir)] = f.read()
            return snap

        cases = [
            ("single_canonical_file", _single_file),
            ("only_team_metadata", _only_team_metadata),
            ("corrupt_team_metadata", _corrupt_team_metadata),
        ]
        for case, setup in cases:
            with self.subTest(case=case), tempfile.TemporaryDirectory() as tmp:
                models_dir = os.path.join(tmp, "models")
                os.makedirs(models_dir)
                setup(models_dir)
                before = _snapshot(models_dir)

                with ExitStack() as stack:
                    self._patch_loaders(stack)
                    bootstrap = stack.enter_context(
                        mock.patch.object(tm, "_bootstrap_initial_models")
                    )
                    record = stack.enter_context(
                        mock.patch.object(tm, "save_model_training_record")
                    )
                    res = tm.run_training(
                        use_cache=True, tune=False, verbose=False,
                        models_dir=models_dir, backup_dir=os.path.join(tmp, "b"),
                    )

                # Real gate: partial/corrupt set is an error, never
                # no_incumbent, so bootstrap must not run or overwrite.
                self.assertEqual(res["promotion_gate"]["decision"], "error")
                bootstrap.assert_not_called()
                record.assert_not_called()
                self.assertEqual(res["decision"], "error")
                self.assertFalse(res["bootstrap_attempted"])
                self.assertFalse(res["bootstrap"])
                self.assertFalse(res["published"])
                self.assertFalse(res["team_model"]["trained"])
                self.assertIsNotNone(res["technical_error"])
                self.assertIn("metadata", res["technical_error"])
                self.assertEqual(_snapshot(models_dir), before)


class TestWrapperAndCLI(_Base):
    def setUp(self):
        super().setUp()
        history = mock.patch.object(tm, "save_model_training_record")
        history.start()
        self.addCleanup(history.stop)

    def test_wrapper_backup_dir_defaults_none_and_forwards(self):
        sig = inspect.signature(tm.run_promotion_gate)
        self.assertIsNone(sig.parameters["backup_dir"].default)

        with mock.patch.object(
            tm, "run_nba_promotion_gate", return_value={"decision": "promote"}
        ) as gate:
            out = tm.run_promotion_gate(
                models_dir="/tmp/some-models", games_df=self.games,
                box_df=self.box, tune=True, verbose=False, min_holdout_games=3,
            )
        self.assertEqual(out, {"decision": "promote"})
        kwargs = gate.call_args.kwargs
        self.assertEqual(kwargs["models_dir"], "/tmp/some-models")
        self.assertIsNone(kwargs["backup_dir"])
        self.assertIs(kwargs["games_df"], self.games)
        self.assertIs(kwargs["box_df"], self.box)
        self.assertTrue(kwargs["tune"])
        self.assertFalse(kwargs["verbose"])
        self.assertEqual(kwargs["min_holdout_games"], 3)

    def test_gate_cli_promote_reports_outcome_metrics_dates_backup_cv(self):
        with tempfile.TemporaryDirectory() as tmp:
            models_dir = os.path.join(tmp, "models")
            os.makedirs(models_dir)
            _write_team_metadata(models_dir, cv_accuracy=0.70)

            with ExitStack() as stack:
                stack.enter_context(mock.patch.object(tm, "MODELS_DIR", models_dir))
                load_games, _ = self._patch_loaders(stack)
                gate = stack.enter_context(
                    mock.patch.object(
                        tm, "run_nba_promotion_gate",
                        return_value=_gate_result("promote"),
                    )
                )
                espn = stack.enter_context(mock.patch.object(tm, "_run_espn_sync"))
                out = io.StringIO()
                with redirect_stdout(out):
                    code = tm.main(
                        ["--gate", "--tune", "--espn",
                         "--espn-season", "2027", "--days", "365"]
                    )

            self.assertEqual(code, 0)
            espn.assert_called_once_with(2027)
            self.assertEqual(load_games.call_args.kwargs["days"], 365)
            gate.assert_called_once()
            kwargs = gate.call_args.kwargs
            self.assertEqual(kwargs["models_dir"], models_dir)
            self.assertIsNone(kwargs["backup_dir"])
            self.assertIs(kwargs["games_df"], self.games)
            self.assertIs(kwargs["box_df"], self.box)
            self.assertTrue(kwargs["tune"])
            self.assertTrue(kwargs["verbose"])

            text = out.getvalue()
            self.assertIn("Promotion outcome: promote", text)
            self.assertIn("Incumbent metrics", text)
            self.assertIn("Candidate metrics", text)
            self.assertIn("/tmp/gate-backup", text)
            self.assertIn("Data dates: 2026-01-01 -> 2026-03-01", text)
            self.assertIn("CV:", text)
            self.assertIn("0.700", text)

    def test_gate_cli_reports_gate_dates_and_both_cv_sets(self):
        rich = _gate_result("rejected", reasons=["team_winner_brier"])
        rich["dates"] = {
            "cutoff": "2026-01-15",
            "holdout_start": "2026-02-20",
            "holdout_end": "2026-03-01",
            "train_max_date": "2026-02-19",
            "data_max_date": "2026-03-01",
        }
        rich["cv"] = {
            "incumbent": {"team": {"cv_accuracy": 0.55, "cv_brier": 0.22},
                          "props": {"minutes_cv_mae": 2.0}},
            "candidate": {"team": {"cv_accuracy": 0.59, "cv_brier": 0.19},
                          "props": {"minutes_cv_mae": 1.5}},
        }
        with tempfile.TemporaryDirectory() as tmp:
            models_dir = os.path.join(tmp, "models")
            os.makedirs(models_dir)
            with ExitStack() as stack:
                stack.enter_context(mock.patch.object(tm, "MODELS_DIR", models_dir))
                self._patch_loaders(stack)
                stack.enter_context(
                    mock.patch.object(tm, "run_nba_promotion_gate", return_value=rich)
                )
                out = io.StringIO()
                with redirect_stdout(out):
                    code = tm.main(["--gate"])
            self.assertEqual(code, 0)
            text = out.getvalue()
            self.assertIn("cutoff=2026-01-15", text)
            self.assertIn("holdout_start=2026-02-20", text)
            self.assertIn("Incumbent CV:", text)
            self.assertIn("Candidate CV:", text)
            self.assertIn("0.550", text)
            self.assertIn("0.590", text)

    def test_gate_cli_rejected_completes_but_technical_error_nonzero(self):
        with tempfile.TemporaryDirectory() as tmp:
            models_dir = os.path.join(tmp, "models")
            os.makedirs(models_dir)

            with ExitStack() as stack:
                stack.enter_context(mock.patch.object(tm, "MODELS_DIR", models_dir))
                self._patch_loaders(stack)
                stack.enter_context(
                    mock.patch.object(
                        tm, "run_nba_promotion_gate",
                        return_value=_gate_result(
                            "rejected", reasons=["team_winner_brier"]
                        ),
                    )
                )
                out = io.StringIO()
                with redirect_stdout(out):
                    code = tm.main(["--gate"])
            self.assertEqual(code, 0)
            self.assertIn("Promotion outcome: rejected", out.getvalue())

            with ExitStack() as stack:
                stack.enter_context(mock.patch.object(tm, "MODELS_DIR", models_dir))
                self._patch_loaders(stack)
                stack.enter_context(
                    mock.patch.object(
                        tm, "run_nba_promotion_gate",
                        side_effect=RuntimeError("gate exploded"),
                    )
                )
                out = io.StringIO()
                with redirect_stdout(out):
                    code = tm.main(["--gate"])
            self.assertNotEqual(code, 0)
            self.assertIn("gate exploded", out.getvalue())

    def test_cached_cli_success_zero_and_technical_error_nonzero(self):
        with mock.patch.object(
            tm, "run_cached_training",
            return_value={
                "team_model": {"trained": True, "cv_accuracy": 0.5},
                "errors": [],
            },
        ) as cached:
            self.assertEqual(tm.main(["--cached", "--tune"]), 0)
            cached.assert_called_once()
            self.assertTrue(cached.call_args.kwargs["tune"])

        with mock.patch.object(
            tm, "run_cached_training",
            return_value={
                "team_model": {"trained": False},
                "errors": ["boom"],
                "technical_error": "boom",
            },
        ):
            self.assertNotEqual(tm.main(["--cached"]), 0)

        with mock.patch.object(
            tm, "run_cached_training", side_effect=RuntimeError("kaboom")
        ):
            with redirect_stdout(io.StringIO()):
                self.assertNotEqual(tm.main(["--cached"]), 0)


def _load_app_main():
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    spec = importlib.util.spec_from_file_location(
        "bettingapp_main_for_tests", os.path.join(root, "main.py")
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class TestMainCheckAndRetrain(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = _load_app_main()

    def test_promoted_result_returns_true_and_reports_cv_and_backup(self):
        with mock.patch.object(self.app, "should_retrain", return_value=True), \
                mock.patch.object(
                    tm, "run_training",
                    return_value={
                        "team_model": {"trained": True, "cv_accuracy": 0.63, "samples": 99},
                        "decision": "promote",
                        "published": True,
                        "backup": "/tmp/main-backup",
                        "errors": [],
                    },
                ) as run_training:
            out = io.StringIO()
            with redirect_stdout(out):
                result = self.app.check_and_retrain()
        self.assertTrue(result)
        run_training.assert_called_once_with(
            days_back=self.app.RETRAIN_LOOKBACK_DAYS, use_cache=True
        )
        text = out.getvalue()
        self.assertIn("0.630", text)
        self.assertIn("/tmp/main-backup", text)

    def test_promoted_without_cv_accuracy_does_not_crash(self):
        with mock.patch.object(self.app, "should_retrain", return_value=True), \
                mock.patch.object(
                    tm, "run_training",
                    return_value={"team_model": {"trained": True}, "errors": []},
                ):
            out = io.StringIO()
            with redirect_stdout(out):
                result = self.app.check_and_retrain()
        self.assertTrue(result)
        self.assertIn("CV Acc: N/A", out.getvalue())

    def test_rejected_result_returns_false(self):
        with mock.patch.object(self.app, "should_retrain", return_value=True), \
                mock.patch.object(
                    tm, "run_training",
                    return_value={
                        "team_model": {"trained": False},
                        "decision": "rejected",
                        "errors": ["team_winner_brier"],
                    },
                ):
            out = io.StringIO()
            with redirect_stdout(out):
                result = self.app.check_and_retrain()
        self.assertFalse(result)
        self.assertIn("team_winner_brier", out.getvalue())

    def test_run_update_syncs_before_retrain_check(self):
        order = []

        def _sync():
            order.append("sync")
            return 0

        def _retrain():
            order.append("retrain")
            return False

        def _fetch():
            order.append("fetch")
            return pd.DataFrame(), pd.DataFrame(), 0

        with mock.patch.object(self.app, "fetch_and_sync_game_results", _sync), \
                mock.patch.object(self.app, "check_and_retrain", _retrain), \
                mock.patch.object(self.app, "fetch_all_data", _fetch):
            with redirect_stdout(io.StringIO()):
                self.app.run_update()
        self.assertEqual(order, ["sync", "retrain", "fetch"])


if __name__ == "__main__":
    unittest.main()
