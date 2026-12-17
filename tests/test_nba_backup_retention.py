import os
import shutil
import tempfile
import unittest
from unittest import mock

import joblib
import numpy as np
import pandas as pd

from model.nba_promotion_gate import _run_nba_promotion_gate, backup_active_models


def _write(path, content="x"):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as f:
        f.write(content)


def _make_models_dir(path):
    os.makedirs(path, exist_ok=True)
    # Minimal canonical files + metadata required by the gate.
    for name in ("team_winner_model.pkl", "team_margin_model.pkl", "team_scaler.pkl",
                 "team_feature_columns.pkl", "team_model_metadata.pkl",
                 "player_minutes_model.pkl", "player_model_metadata.pkl"):
        _write(os.path.join(path, name), f"content:{name}")
    for pt in ("points", "rebounds", "assists", "3pointers"):
        for suffix in ("model.pkl", "scaler.pkl", "features.pkl"):
            _write(os.path.join(path, f"player_{pt}_{suffix}"), f"content:{pt}:{suffix}")
    joblib.dump(
        {"trained_at": "2026-01-01T00:00:00", "data_max_date": "2026-01-01"},
        os.path.join(path, "team_model_metadata.pkl"),
    )
    joblib.dump(
        {"trained_at": "2026-01-01T00:00:00", "data_max_date": "2026-01-01"},
        os.path.join(path, "player_model_metadata.pkl"),
    )


def _make_old_backup(backup_dir, name, marker):
    dest = os.path.join(backup_dir, name)
    os.makedirs(dest, exist_ok=True)
    _write(os.path.join(dest, "team_winner_model.pkl"), marker)
    _write(os.path.join(dest, "team_model_metadata.pkl"), marker)
    return dest


class TestBackupExistingModelsRetention(unittest.TestCase):
    def test_reuse_identical_defers_prune_and_avoids_duplicate_snapshots(self):
        from model.train_models import backup_existing_models

        with tempfile.TemporaryDirectory() as tmp:
            models_dir = os.path.join(tmp, "models")
            backup_dir = os.path.join(tmp, "models_backups")
            _make_models_dir(models_dir)

            # Five distinct older good backups that must survive failed retries.
            good = []
            for i in range(5):
                good.append(_make_old_backup(backup_dir, f"models_2026010{i}_000000", f"good-{i}"))

            # Simulate repeated failed publish attempts: backup is mandatory before
            # publish, but publish fails before pruning/success.
            backup_paths = []
            for _ in range(3):
                backup_paths.append(
                    backup_existing_models(
                        models_dir, backup_dir, max_backups=2,
                        prune=False, reuse_identical=True,
                    )
                )

            # All older good backups still exist (no pruning on failure).
            for path in good:
                self.assertTrue(os.path.isdir(path), f"good backup pruned: {path}")

            # No accumulation of identical failed snapshots: retries reuse one backup.
            self.assertEqual(len(set(backup_paths)), 1)
            reused = backup_paths[0]
            self.assertTrue(os.path.isdir(reused))
            self.assertTrue(reused.startswith(os.path.join(backup_dir, "models_")))
            # The reused snapshot is identical to the active models.
            self.assertEqual(
                sorted(os.listdir(reused)),
                sorted(os.listdir(models_dir)),
            )
            for name in os.listdir(models_dir):
                with open(os.path.join(reused, name), "rb") as f1, open(os.path.join(models_dir, name), "rb") as f2:
                    self.assertEqual(f1.read(), f2.read(), name)

            # Only the 5 good backups plus the single reused/created identical snapshot exist.
            entries = sorted(os.listdir(backup_dir))
            self.assertEqual(len(entries), 6)

            # After a successful publish, pruning is allowed.
            backup_existing_models(models_dir, backup_dir, max_backups=2, prune=True, create=False)
            remaining = sorted(os.listdir(backup_dir))
            self.assertEqual(len(remaining), 2)

    def test_legacy_direct_call_still_prunes_and_creates_new_snapshot(self):
        from model.train_models import backup_existing_models

        with tempfile.TemporaryDirectory() as tmp:
            models_dir = os.path.join(tmp, "models")
            backup_dir = os.path.join(tmp, "models_backups")
            os.makedirs(models_dir)
            _write(os.path.join(models_dir, "m.pkl"), "v1")

            first = backup_existing_models(models_dir, backup_dir, max_backups=5)
            _write(os.path.join(models_dir, "m.pkl"), "v2")
            second = backup_existing_models(models_dir, backup_dir, max_backups=5)

            self.assertIsNotNone(first)
            self.assertIsNotNone(second)
            self.assertNotEqual(first, second)
            self.assertTrue(os.path.isdir(first))
            self.assertTrue(os.path.isdir(second))


class TestGatePublishFailureRetention(unittest.TestCase):
    def test_repeated_publish_failures_preserve_good_backups_and_reuse_snapshot(self):
        with tempfile.TemporaryDirectory() as tmp:
            models_dir = os.path.join(tmp, "models")
            backup_dir = os.path.join(tmp, "models_backups")
            _make_models_dir(models_dir)

            # Pre-existing distinct good backups that must never be pruned by failures.
            good = []
            for i in range(3):
                good.append(_make_old_backup(backup_dir, f"models_2025120{i}_000000", f"good-{i}"))

            games_df = pd.DataFrame({
                "game_date": ["2026-01-10", "2026-01-11", "2026-01-12"],
                "home_team": ["A", "B", "C"],
                "away_team": ["D", "E", "F"],
            })
            box_df = pd.DataFrame({"game_date": ["2026-01-10"]})

            # Minimal fake "models" / metrics to get through evaluation.
            fake_team = mock.Mock()
            fake_props = mock.Mock()
            fake_team.feature_params = {}
            fake_props.prop_hparams = {}

            holdout_X = pd.DataFrame({"f": [1.0, 2.0]})
            holdout_yw = np.array([1, 0])
            holdout_ym = np.array([1.0, -1.0])
            holdout_meta = pd.DataFrame({"game_date": ["2026-01-11", "2026-01-12"], "game_id": ["g1", "g2"]})

            prop_selection = {pt: (pd.DataFrame({"p": [1.0, 2.0]}), np.array([1.0, 2.0]))
                              for pt in ("Points", "Rebounds", "Assists", "3-Pointers")}
            inc_metrics = {
                "team_winner_brier": 0.2, "team_margin_rmse": 10.0, "team_margin_mae": 8.0,
                "props": {pt: {"mae": 2.0, "rmse": 3.0} for pt in ("Points", "Rebounds", "Assists", "3-Pointers")},
            }
            cand_metrics = {
                "team_winner_brier": 0.1, "team_margin_rmse": 9.0, "team_margin_mae": 7.0,
                "props": {pt: {"mae": 1.0, "rmse": 2.0} for pt in ("Points", "Rebounds", "Assists", "3-Pointers")},
            }

            def fake_refit(games_df, box_df, workdir, tuned_params=None):
                # Write staged model files so validation would be plausible.
                _make_models_dir(workdir)
                return fake_team, fake_props

            publish_calls = []

            def failing_publish(staging_dir, models_dir_arg):
                publish_calls.append((staging_dir, models_dir_arg))
                raise RuntimeError("simulated publish failure")

            # Repeated failures.
            for _ in range(3):
                with mock.patch("model.nba_promotion_gate.load_clean_game_results", return_value=games_df), \
                     mock.patch("model.nba_promotion_gate.load_clean_player_box_scores", return_value=box_df), \
                     mock.patch("model.nba_promotion_gate.plan_holdout_split", side_effect=[
                         ({"holdout_dates": ["2026-01-11", "2026-01-12"], "train_max_date": "2026-01-10",
                           "train_new_dates": ["2026-01-10"], "holdout_games": 2, "holdout_prop_rows": {}}, None),
                         ({"holdout_dates": ["2026-01-11", "2026-01-12"], "train_max_date": "2026-01-10",
                           "train_new_dates": ["2026-01-10"], "holdout_games": 2,
                           "holdout_prop_rows": {pt: 2 for pt in ("Points", "Rebounds", "Assists", "3-Pointers")}}, None),
                     ]), \
                     mock.patch("model.nba_promotion_gate.TeamBetModelTrainer") as team_cls, \
                     mock.patch("model.nba_promotion_gate.build_player_training_datasets", return_value={
                         pt: (pd.DataFrame({"p": [1.0]}), np.array([1.0]), np.array([1.0]), pd.DataFrame({"game_date": ["2026-01-11"]}))
                         for pt in ("Points", "Rebounds", "Assists", "3-Pointers")
                     }), \
                     mock.patch("model.nba_promotion_gate.train_candidate_pre_cutoff",
                                return_value=(fake_team, fake_props, {"team": {}, "props": {}})), \
                     mock.patch("model.nba_promotion_gate.select_holdout_prop_rows", return_value=(prop_selection, None)), \
                     mock.patch("model.nba_promotion_gate.load_incumbent_models", return_value=(fake_team, fake_props)), \
                     mock.patch("model.nba_promotion_gate._team_holdout_selection",
                                return_value=(holdout_X, holdout_yw, holdout_ym, holdout_meta)), \
                     mock.patch("model.nba_promotion_gate._align_team_holdout_selections",
                                side_effect=lambda inc, cand: (inc, cand)), \
                     mock.patch("model.nba_promotion_gate._evaluate_model_set", side_effect=[inc_metrics, cand_metrics]), \
                     mock.patch("model.nba_promotion_gate.evaluate_promotion", return_value=(True, [])), \
                     mock.patch("model.nba_promotion_gate.refit_full_history", side_effect=fake_refit), \
                     mock.patch("model.nba_promotion_gate._max_game_date_str", return_value="2026-01-12"), \
                     mock.patch("model.nba_promotion_gate._record_data_max_date"), \
                     mock.patch("model.nba_promotion_gate._validate_staged_metadata"), \
                     mock.patch("model.nba_promotion_gate.verify_incumbent"), \
                     mock.patch("model.nba_promotion_gate.publish_nba_models", side_effect=failing_publish):
                    team_cls.return_value.prepare_training_data.return_value = (
                        pd.DataFrame({"f": [1.0]}), np.array([1]), np.array([1.0]), pd.DataFrame({"game_date": ["2026-01-10"]})
                    )
                    res = _run_nba_promotion_gate(
                        models_dir=models_dir,
                        backup_dir=backup_dir,
                        verbose=False,
                    )

                self.assertEqual(res["decision"], "publish_failed")
                self.assertFalse(res["published"])
                # Backup was mandatory before publication attempt.
                self.assertTrue(res["backup"])
                self.assertTrue(os.path.isdir(res["backup"]))

            # Publish was attempted each time (we reached publish).
            self.assertEqual(len(publish_calls), 3)

            # All pre-existing good backups still present.
            for path in good:
                self.assertTrue(os.path.isdir(path), f"good backup pruned: {path}")

            # Only one identical retry snapshot accumulated (reused), not one per failure.
            backup_names = sorted(os.listdir(backup_dir))
            self.assertEqual(len(backup_names), 4)  # 3 good + 1 reused identical snapshot
            # The single new snapshot is identical to the active models dir.
            new_ones = [os.path.join(backup_dir, n) for n in backup_names if os.path.join(backup_dir, n) not in good]
            self.assertEqual(len(new_ones), 1)
            reused = new_ones[0]
            self.assertEqual(sorted(os.listdir(reused)), sorted(os.listdir(models_dir)))


if __name__ == "__main__":
    unittest.main()
