"""Focused tests for promotion-gate tuning snapshot/reuse and per-model
team holdout selection (model/nba_promotion_gate.py).

Covered behavior:
- The challenger is tuned (tune=True) on the pre-cutoff train window only.
- The actual tuned team/prop params are snapshotted from the training
  trainers before save/reload (reload is lossy) and restored afterwards.
- The full-history refit reuses that snapshot without retuning.
- Each model's team holdout rows are built with that trainer's own
  ``feature_params`` and then aligned on identical game keys/targets.

All trainers are fakes patched into the gate module; no live training runs
and the real ``data/models`` directory is never touched.
"""

import copy
import os
import sys
import tempfile
import unittest
from unittest import mock

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import model.nba_promotion_gate as gate
from model.nba_promotion_gate import (
    _align_team_holdout_selections,
    _apply_tuned_params,
    _snapshot_tuned_params,
    _team_holdout_selection,
    refit_full_history,
    train_candidate_pre_cutoff,
)

PROP_TYPES = list(gate.PlayerPropModelTrainer.PROP_TYPES)

DEFAULT_TEAM_PARAMS = {
    "feature_params": {"elo_k": 18.0, "elo_hca": 60.0, "ridge_lambda": 12.0},
    "winner_lr_params": {"C": 0.1},
    "winner_xgb_params": {"max_depth": 2, "marker": "default"},
    "margin_ridge_alpha": 500.0,
    "margin_huber_alpha": 100.0,
    "core_features": ["f"],
}

TUNED_TEAM_PARAMS = {
    "feature_params": {"elo_k": 11.0, "elo_hca": 22.0, "ridge_lambda": 33.0},
    "winner_lr_params": {"C": 0.99},
    "winner_xgb_params": {"max_depth": 9, "marker": "tuned"},
    "margin_ridge_alpha": 123.0,
    "margin_huber_alpha": 456.0,
    "core_features": ["f", "elo_win_prob"],
}


def _default_prop_hparams():
    return {
        pt: {"ridge_alpha": 300.0, "xgb": {"max_depth": 3}, "hgb": {"max_iter": 180}}
        for pt in PROP_TYPES
    }


def _tuned_prop_hparams():
    return {
        pt: {
            "ridge_alpha": 999.0,
            "xgb": {"max_depth": 7, "marker": pt},
            "hgb": {"max_iter": 3},
        }
        for pt in PROP_TYPES
    }


def _dates(df):
    if df is None or not hasattr(df, "columns") or "game_date" not in df.columns:
        return []
    return sorted({str(d)[:10] for d in df["game_date"].tolist()})


def _team_dataset(n=60):
    X = pd.DataFrame(
        {"f": np.arange(n, dtype=float), "elo_win_prob": [0.5] * n}
    )
    y_w = np.array([i % 2 for i in range(n)])
    y_m = np.ones(n, dtype=float)
    meta = pd.DataFrame(
        {
            "game_date": ["2026-01-01"] * n,
            "game_id": [f"g{i}" for i in range(n)],
        }
    )
    return X, y_w, y_m, meta


def _set_team_params(trainer, params):
    for attr, value in params.items():
        setattr(trainer, attr, copy.deepcopy(value))


class FakeTeamTrainer:
    """Records calls/params; load_models resets params (lossy reload)."""

    PROP_TYPES = PROP_TYPES
    instances = []

    def __init__(self, model_dir="data/models"):
        self.model_dir = model_dir
        self.calls = []
        self.seen = []
        _set_team_params(self, DEFAULT_TEAM_PARAMS)
        self.is_trained = False
        FakeTeamTrainer.instances.append(self)

    def _record(self, kind, games_df, box_df):
        self.calls.append(kind)
        self.seen.append(
            {
                "kind": kind,
                "feature_params": copy.deepcopy(self.feature_params),
                "game_dates": _dates(games_df),
                "box_dates": _dates(box_df),
            }
        )

    def prepare_training_data(self, games_df, box_df=None):
        self._record("prepare", games_df, box_df)
        return _team_dataset()

    def tune_hyperparameters(self, games_df, box_df=None):
        self._record("tune", games_df, box_df)
        _set_team_params(self, TUNED_TEAM_PARAMS)
        return _team_dataset()

    def train_winner_model(self, X, y, game_dates=None):
        self.calls.append("train_winner")

    def train_margin_model(self, X, y, game_dates=None):
        self.calls.append("train_margin")

    def save_models(self, path=None):
        self.calls.append("save")

    def load_models(self, path=None):
        # Simulate the real reload losing tuned-only attributes.
        _set_team_params(self, DEFAULT_TEAM_PARAMS)
        self.calls.append("load")
        return True


class FakePropTrainer:
    """Records train_all calls/params; load_models resets prop_hparams."""

    PROP_TYPES = PROP_TYPES
    instances = []

    def __init__(self, model_dir="data/models"):
        self.model_dir = model_dir
        self.calls = []
        self.seen = []
        self.prop_hparams = _default_prop_hparams()
        self.is_trained = {pt: False for pt in PROP_TYPES}
        FakePropTrainer.instances.append(self)

    def train_all_models(self, games_df, box_df, min_prior_games=5, tune=False):
        self.calls.append("train_all")
        self.seen.append(
            {
                "tune": tune,
                "prop_hparams": copy.deepcopy(self.prop_hparams),
                "game_dates": _dates(games_df),
                "box_dates": _dates(box_df),
            }
        )
        if tune:
            self.prop_hparams = _tuned_prop_hparams()
        self.is_trained = {pt: True for pt in PROP_TYPES}

    def save_models(self, path=None):
        self.calls.append("save")

    def load_models(self, path=None):
        self.prop_hparams = _default_prop_hparams()
        self.is_trained = {pt: True for pt in PROP_TYPES}
        self.calls.append("load")
        return True


class EchoTeamTrainer:
    """prepare_training_data echoes its own feature_params into X rows."""

    def __init__(self, elo_k, order):
        self.feature_params = {"elo_k": elo_k, "elo_hca": 60.0, "ridge_lambda": 12.0}
        self.order = list(order)

    # game_id -> (game_date, y_winner, y_margin)
    ROWS = {
        "g0": ("2026-01-01", 1, 1.0),
        "g1": ("2026-02-01", 1, 3.0),
        "g2": ("2026-02-02", 0, -2.0),
        "g3": ("2026-02-03", 0, 5.0),
    }

    def prepare_training_data(self, games_df, box_df=None):
        X = pd.DataFrame(
            {"elo_k_echo": [self.feature_params["elo_k"]] * len(self.order)}
        )
        meta = pd.DataFrame(
            {
                "game_id": list(self.order),
                "game_date": [self.ROWS[g][0] for g in self.order],
            }
        )
        y_w = np.array([self.ROWS[g][1] for g in self.order])
        y_m = np.array([self.ROWS[g][2] for g in self.order], dtype=float)
        return X, y_w, y_m, meta


class TestTrainCandidateTuning(unittest.TestCase):
    def setUp(self):
        FakeTeamTrainer.instances = []
        FakePropTrainer.instances = []
        self.games = pd.DataFrame(
            {"game_date": ["2026-01-01", "2026-02-01", "2026-03-01"]}
        )
        self.box = pd.DataFrame(
            {"game_date": ["2026-01-01", "2026-02-01", "2026-03-01"]}
        )

    def _patch_trainers(self):
        return mock.patch.object(gate, "TeamBetModelTrainer", FakeTeamTrainer), \
            mock.patch.object(gate, "PlayerPropModelTrainer", FakePropTrainer)

    def test_challenger_tunes_on_train_window_only_and_snapshots_before_reload(self):
        team_patch, prop_patch = self._patch_trainers()
        with tempfile.TemporaryDirectory() as tmp, team_patch, prop_patch:
            cand_team, cand_props, snapshot = train_candidate_pre_cutoff(
                self.games, self.box, "2026-02-01", tmp, tune=True
            )

        training_team = FakeTeamTrainer.instances[0]
        training_props = FakePropTrainer.instances[0]

        # Tuned on the pre-cutoff window only (2026-03-01 holdout excluded),
        # via tune_hyperparameters rather than prepare_training_data.
        self.assertEqual(training_team.calls[0], "tune")
        self.assertNotIn("prepare", training_team.calls)
        self.assertEqual(
            training_team.seen[0]["game_dates"], ["2026-01-01", "2026-02-01"]
        )
        self.assertEqual(
            training_team.seen[0]["box_dates"], ["2026-01-01", "2026-02-01"]
        )
        self.assertNotIn("2026-03-01", training_team.seen[0]["game_dates"])

        self.assertTrue(training_props.seen[0]["tune"])
        self.assertEqual(
            training_props.seen[0]["game_dates"], ["2026-01-01", "2026-02-01"]
        )

        # Snapshot captured the actual tuned params of the training trainers.
        self.assertEqual(snapshot["team"], TUNED_TEAM_PARAMS)
        self.assertEqual(snapshot["props"]["prop_hparams"], _tuned_prop_hparams())

        # ...and restored onto the reloaded trainers even though the fake
        # load_models reset every tuned attribute to defaults.
        self.assertIsNot(cand_team, training_team)
        for attr, expected in TUNED_TEAM_PARAMS.items():
            self.assertEqual(getattr(cand_team, attr), expected, attr)
        self.assertEqual(cand_props.prop_hparams, _tuned_prop_hparams())

        # Snapshot is a deep copy: later mutation does not leak either way.
        snapshot["team"]["feature_params"]["elo_k"] = -1.0
        snapshot["props"]["prop_hparams"]["Points"]["ridge_alpha"] = -1.0
        self.assertEqual(
            cand_team.feature_params["elo_k"],
            TUNED_TEAM_PARAMS["feature_params"]["elo_k"],
        )
        self.assertEqual(cand_props.prop_hparams["Points"]["ridge_alpha"], 999.0)

    def test_challenger_without_tune_uses_prepare(self):
        team_patch, prop_patch = self._patch_trainers()
        with tempfile.TemporaryDirectory() as tmp, team_patch, prop_patch:
            cand_team, cand_props, snapshot = train_candidate_pre_cutoff(
                self.games, self.box, "2026-02-01", tmp, tune=False
            )

        training_team = FakeTeamTrainer.instances[0]
        training_props = FakePropTrainer.instances[0]
        self.assertEqual(training_team.calls[0], "prepare")
        self.assertNotIn("tune", training_team.calls)
        self.assertFalse(training_props.seen[0]["tune"])
        # Snapshot still captures the actual (untuned) trainer params.
        self.assertEqual(snapshot["team"], DEFAULT_TEAM_PARAMS)
        self.assertEqual(cand_team.feature_params, DEFAULT_TEAM_PARAMS["feature_params"])


class TestRefitReusesSnapshot(unittest.TestCase):
    def setUp(self):
        FakeTeamTrainer.instances = []
        FakePropTrainer.instances = []
        self.games = pd.DataFrame(
            {"game_date": ["2026-01-01", "2026-02-01", "2026-03-01"]}
        )
        self.box = pd.DataFrame({"game_date": ["2026-01-01"]})

    def test_refit_applies_snapshot_and_never_retunes(self):
        # Snapshot from actual tuned trainers, then mutate the originals:
        # the snapshot must keep the values as they were at capture time.
        tuned_team = FakeTeamTrainer()
        _set_team_params(tuned_team, TUNED_TEAM_PARAMS)
        tuned_props = FakePropTrainer()
        tuned_props.prop_hparams = _tuned_prop_hparams()
        snapshot = _snapshot_tuned_params(tuned_team, tuned_props)
        tuned_team.feature_params["elo_k"] = -999.0
        tuned_props.prop_hparams["Points"]["ridge_alpha"] = -999.0

        FakeTeamTrainer.instances = []
        FakePropTrainer.instances = []
        with tempfile.TemporaryDirectory() as tmp, \
                mock.patch.object(gate, "TeamBetModelTrainer", FakeTeamTrainer), \
                mock.patch.object(gate, "PlayerPropModelTrainer", FakePropTrainer):
            team_r, props_r = refit_full_history(
                self.games, self.box, tmp, tuned_params=snapshot
            )

        # Team refit used prepare (not tune) with the snapshot feature_params.
        self.assertEqual(team_r.calls[0], "prepare")
        self.assertNotIn("tune", team_r.calls)
        self.assertEqual(
            team_r.seen[0]["feature_params"],
            TUNED_TEAM_PARAMS["feature_params"],
        )
        for attr, expected in TUNED_TEAM_PARAMS.items():
            self.assertEqual(getattr(team_r, attr), expected, attr)

        # Prop refit ran with tune=False and the snapshot prop_hparams.
        self.assertFalse(props_r.seen[0]["tune"])
        self.assertEqual(props_r.seen[0]["prop_hparams"], _tuned_prop_hparams())
        self.assertEqual(props_r.prop_hparams, _tuned_prop_hparams())

        # Applying deep-copies: mutating the snapshot afterwards is isolated.
        snapshot["team"]["feature_params"]["elo_k"] = -5.0
        snapshot["props"]["prop_hparams"]["Points"]["ridge_alpha"] = -5.0
        self.assertEqual(
            team_r.feature_params["elo_k"],
            TUNED_TEAM_PARAMS["feature_params"]["elo_k"],
        )
        self.assertEqual(props_r.prop_hparams["Points"]["ridge_alpha"], 999.0)

    def test_apply_snapshot_direct_roundtrip(self):
        src_team = FakeTeamTrainer()
        _set_team_params(src_team, TUNED_TEAM_PARAMS)
        src_props = FakePropTrainer()
        src_props.prop_hparams = _tuned_prop_hparams()
        snapshot = _snapshot_tuned_params(src_team, src_props)

        dst_team = FakeTeamTrainer()
        dst_props = FakePropTrainer()
        _apply_tuned_params(dst_team, dst_props, snapshot)
        for attr, expected in TUNED_TEAM_PARAMS.items():
            self.assertEqual(getattr(dst_team, attr), expected, attr)
        self.assertEqual(dst_props.prop_hparams, _tuned_prop_hparams())

        # None / empty snapshot is a no-op rather than an error.
        _apply_tuned_params(dst_team, dst_props, None)
        _apply_tuned_params(dst_team, dst_props, {})
        self.assertEqual(dst_team.feature_params, TUNED_TEAM_PARAMS["feature_params"])


class TestPerModelTeamHoldout(unittest.TestCase):
    def setUp(self):
        self.games = pd.DataFrame({"game_date": ["2026-01-01"]})
        self.box = pd.DataFrame()

    def test_each_trainer_features_used_and_keys_identical_after_alignment(self):
        inc = EchoTeamTrainer(elo_k=18.0, order=["g0", "g1", "g2"])
        cand = EchoTeamTrainer(elo_k=11.0, order=["g2", "g0", "g1"])

        inc_sel = _team_holdout_selection(inc, self.games, self.box, "2026-01-15")
        cand_sel = _team_holdout_selection(cand, self.games, self.box, "2026-01-15")

        # Pre-cutoff row excluded; each X built with its own feature_params.
        self.assertEqual(set(inc_sel[3]["game_id"]), {"g1", "g2"})
        self.assertEqual(set(cand_sel[3]["game_id"]), {"g1", "g2"})
        self.assertTrue((inc_sel[0]["elo_k_echo"] == 18.0).all())
        self.assertTrue((cand_sel[0]["elo_k_echo"] == 11.0).all())

        inc_aligned, cand_aligned = _align_team_holdout_selections(inc_sel, cand_sel)

        # Identical keys (same order after alignment) and identical targets,
        # while the per-trainer feature values remain distinct.
        self.assertEqual(
            list(inc_aligned[3]["game_id"]), list(cand_aligned[3]["game_id"])
        )
        self.assertEqual(set(inc_aligned[3]["game_id"]), {"g1", "g2"})
        self.assertTrue(np.array_equal(inc_aligned[1], cand_aligned[1]))
        self.assertTrue(np.allclose(inc_aligned[2], cand_aligned[2]))
        self.assertTrue((inc_aligned[0]["elo_k_echo"] == 18.0).all())
        self.assertTrue((cand_aligned[0]["elo_k_echo"] == 11.0).all())

    def test_key_mismatch_raises(self):
        inc = EchoTeamTrainer(elo_k=18.0, order=["g1", "g2"])
        cand = EchoTeamTrainer(elo_k=11.0, order=["g1", "g3"])
        inc_sel = _team_holdout_selection(inc, self.games, self.box, "2026-01-15")
        cand_sel = _team_holdout_selection(cand, self.games, self.box, "2026-01-15")
        with self.assertRaises(ValueError):
            _align_team_holdout_selections(inc_sel, cand_sel)

    def test_no_holdout_rows_raises(self):
        inc = EchoTeamTrainer(elo_k=18.0, order=["g0", "g1"])
        with self.assertRaises(ValueError):
            _team_holdout_selection(inc, self.games, self.box, "2026-12-31")


if __name__ == "__main__":
    unittest.main()
