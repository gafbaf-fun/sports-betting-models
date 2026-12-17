"""Checks for the boundary between evaluation and NBA publication."""
import json
import tempfile
import unittest
from pathlib import Path

from model.nba_training_run import guarded_training, verify_incumbent


class GuardedTrainingTests(unittest.TestCase):
    def test_unchanged_incumbent_and_adjacent_report(self):
        with tempfile.TemporaryDirectory() as tmp:
            models = Path(tmp) / "models"
            models.mkdir()
            active = models / "team_winner_model.pkl"
            active.write_bytes(b"original")

            @guarded_training
            def compare(models_dir, backup_dir, tune=False):
                self.assertEqual(Path(backup_dir), Path(tmp) / "models_backups")
                verify_incumbent(models_dir)
                return dict(decision="rejected", metrics={"candidate": 1.0}, published=False)

            compare(models, tune=True)
            report = json.loads((Path(tmp) / "models_backups/latest_evaluation.json").read_text())
            self.assertTrue(report["tune"])
            self.assertEqual(report["decision"], "rejected")
            self.assertEqual(active.read_bytes(), b"original")

    def test_restored_older_release_survives_next_successful_prune(self):
        from model.nba_promotion_gate import backup_active_models
        from model.train_models import backup_existing_models
        with tempfile.TemporaryDirectory() as tmp:
            models = Path(tmp) / "models"
            models.mkdir()
            backups = Path(tmp) / "backups"
            for i in range(5):
                folder = backups / f"models_2025010{i + 1}_000000"
                folder.mkdir(parents=True)
                (folder / "version").write_text(str(i))
            (models / "version").write_text("0")
            rollback = backup_active_models(models, backups)
            self.assertEqual(rollback, backup_active_models(models, backups))
            self.assertEqual(len(list(backups.iterdir())), 6)
            backup_existing_models(models, backups, create=False)
            self.assertEqual(len(list(backups.iterdir())), 5)
            self.assertEqual((Path(rollback) / "version").read_text(), "0")

    def test_concurrent_change_stops_publication(self):
        with tempfile.TemporaryDirectory() as tmp:
            models = Path(tmp) / "models"
            models.mkdir()

            @guarded_training
            def compare(models_dir, backup_dir):
                (models / "team_winner_model.pkl").write_bytes(b"replacement")
                verify_incumbent(models_dir)
                self.fail("should have refused to publish")

            with self.assertRaisesRegex(RuntimeError, "changed during evaluation"):
                compare(models)
            self.assertEqual((models / "team_winner_model.pkl").read_bytes(), b"replacement")


class GateIntegrationTests(unittest.TestCase):
    def test_cached_and_tuned_runs_use_same_unseen_rows_and_reject_a_tie(self):
        import joblib
        import pandas as pd
        from unittest.mock import patch
        from model import nba_promotion_gate as gate

        games = pd.DataFrame({
            "game_id": ["a", "b", "c", "d"],
            "game_date": ["2026-01-01", "2026-01-02", "2026-01-03", "2026-01-04"],
        })
        features = pd.DataFrame({"value": [1, 2, 3, 4]})
        datasets = {stat: (features, [1, 2, 3, 4], None, games)
                    for stat in gate.PlayerPropModelTrainer.PROP_TYPES}

        class Team:
            def prepare_training_data(self, games_df, box_df):
                return features, [0, 1, 0, 1], [0, 1, -1, 2], games_df

            def _predict_winner_from_features(self, row):
                return 0.6

            def predict_margin(self, matchup_features):
                return 1

        class Props:
            def predict(self, stat, row):
                return {"predicted_value": row["value"]}

        for tune in (False, True):
            with self.subTest(tune=tune), tempfile.TemporaryDirectory() as tmp:
                models = Path(tmp) / "models"
                models.mkdir()
                for name in gate.nba_common_model_files():
                    joblib.dump({"data_max_date": "2026-01-01"}, models / name)
                before = {f.name: f.read_bytes() for f in models.iterdir()}
                with patch.object(gate, "build_player_training_datasets", return_value=datasets), \
                     patch.object(gate, "load_incumbent_models", return_value=(Team(), Props())), \
                     patch.object(gate, "train_candidate_pre_cutoff", return_value=(Team(), Props(), {})) as train:
                    result = gate.run_nba_promotion_gate(
                        models_dir=models, games_df=games, box_df=pd.DataFrame(),
                        min_holdout_games=1, min_prop_rows=1, tune=tune, verbose=False)
                self.assertEqual(result["decision"], "rejected", result["reasons"])
                self.assertEqual(result["reasons"], ["no_strict_improvement"])
                self.assertEqual(train.call_args.args[2], "2026-01-03")
                self.assertIs(train.call_args.kwargs["tune"], tune)
                self.assertEqual(result["dates"]["holdout_dates"], ["2026-01-04"])
                self.assertEqual(result["metrics"]["candidate"], result["metrics"]["incumbent"])
                self.assertEqual({f.name: f.read_bytes() for f in models.iterdir()}, before)
