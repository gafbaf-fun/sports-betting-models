import io
import json
import os
import tempfile
import unittest
from contextlib import ExitStack, redirect_stdout
from datetime import datetime, timedelta, timezone
from unittest import mock

import pandas as pd

import main
import model.train_models as tm


class TestShouldRetrainRespectsLatestEvaluation(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.app = main

    def _write_eval(self, path, payload):
        if isinstance(payload, dict):
            payload.setdefault("evaluated_at", (datetime.now(timezone.utc) - timedelta(minutes=10)).isoformat())
        with open(path, "w") as f:
            json.dump(payload, f)

    def test_evaluation_resets_game_count_and_expires_after_one_week(self):
        now = datetime.now(timezone.utc)
        for age in (1, 8):
            evaluated = now - timedelta(days=age)
            report = {"decision": "rejected", "evaluated_at": evaluated.isoformat()}
            with ExitStack() as stack:
                stack.enter_context(mock.patch.object(self.app, "_latest_completed_live_evaluation", return_value=report))
                stack.enter_context(mock.patch.object(self.app, "get_last_training_date", return_value=datetime.utcnow() - timedelta(days=30)))
                count = stack.enter_context(mock.patch.object(self.app, "get_completed_games_since", return_value=0))
                stack.enter_context(mock.patch.object(self.app, "RETRAIN_FREQUENCY_DAYS", 7))
                self.assertEqual(self.app.should_retrain(), age >= 7)
                if age == 1:
                    count.assert_called_once_with(evaluated.astimezone().replace(tzinfo=None))

    def test_rejected_latest_completed_evaluation_blocks_weekly_repeat(self):
        with tempfile.TemporaryDirectory() as tmp:
            eval_path = os.path.join(tmp, "latest_evaluation.json")
            self._write_eval(eval_path, {"decision": "rejected", "reasons": ["team_winner_brier"]})
            old = datetime.now() - timedelta(days=10)
            with mock.patch.object(self.app, "_live_latest_evaluation_path", return_value=eval_path), \
                    mock.patch.object(self.app, "get_last_training_date", return_value=old), \
                    mock.patch.object(self.app, "get_completed_games_since", return_value=0), \
                    mock.patch.object(self.app, "RETRAIN_FREQUENCY_DAYS", 7):
                self.assertFalse(self.app.should_retrain())

    def test_insufficient_data_latest_completed_evaluation_blocks_never_trained_repeat(self):
        with tempfile.TemporaryDirectory() as tmp:
            eval_path = os.path.join(tmp, "latest_evaluation.json")
            self._write_eval(eval_path, {"decision": "insufficient_data"})
            with mock.patch.object(self.app, "_live_latest_evaluation_path", return_value=eval_path), \
                    mock.patch.object(self.app, "get_last_training_date", return_value=None), mock.patch.object(self.app, "get_completed_games_since", return_value=0):
                self.assertFalse(self.app.should_retrain())

    def test_technical_error_evaluation_does_not_block_retry(self):
        with tempfile.TemporaryDirectory() as tmp:
            eval_path = os.path.join(tmp, "latest_evaluation.json")
            self._write_eval(eval_path, {"decision": "error", "technical_error": "boom"})
            old = datetime.now() - timedelta(days=10)
            with mock.patch.object(self.app, "_live_latest_evaluation_path", return_value=eval_path), \
                    mock.patch.object(self.app, "get_last_training_date", return_value=old), \
                    mock.patch.object(self.app, "get_completed_games_since", return_value=0):
                self.assertTrue(self.app.should_retrain())

    def test_publish_failed_evaluation_does_not_block_retry(self):
        with tempfile.TemporaryDirectory() as tmp:
            eval_path = os.path.join(tmp, "latest_evaluation.json")
            self._write_eval(eval_path, {"decision": "publish_failed"})
            with mock.patch.object(self.app, "_live_latest_evaluation_path", return_value=eval_path), \
                    mock.patch.object(self.app, "get_last_training_date", return_value=None):
                self.assertTrue(self.app.should_retrain())

    def test_malformed_or_missing_evaluation_does_not_block(self):
        with tempfile.TemporaryDirectory() as tmp:
            missing = os.path.join(tmp, "latest_evaluation.json")
            with mock.patch.object(self.app, "_live_latest_evaluation_path", return_value=missing), \
                    mock.patch.object(self.app, "get_last_training_date", return_value=None):
                self.assertTrue(self.app.should_retrain())

            self._write_eval(missing, ["not", "a", "dict"])
            with mock.patch.object(self.app, "_live_latest_evaluation_path", return_value=missing), \
                    mock.patch.object(self.app, "get_last_training_date", return_value=None):
                self.assertTrue(self.app.should_retrain())

    def test_rejected_evaluation_does_not_block_when_enough_new_games(self):
        with tempfile.TemporaryDirectory() as tmp:
            eval_path = os.path.join(tmp, "latest_evaluation.json")
            self._write_eval(eval_path, {"decision": "rejected"})
            old = datetime.now() - timedelta(days=1)
            with mock.patch.object(self.app, "_live_latest_evaluation_path", return_value=eval_path), \
                    mock.patch.object(self.app, "get_last_training_date", return_value=old), \
                    mock.patch.object(self.app, "get_completed_games_since", return_value=self.app.RETRAIN_MIN_NEW_GAMES):
                self.assertTrue(self.app.should_retrain())


class TestGateCliPromotionHistoryAndExitCodes(unittest.TestCase):
    def test_gate_promotion_records_history(self):
        gate_result = {
            "decision": "promote",
            "published": True,
            "backup": "/tmp/bak",
            "metrics": {"candidate": {"team_winner_brier": 0.2, "props": {}}},
            "cv": {"candidate": {"team": {"cv_accuracy": 0.61}}},
            "reasons": [],
        }
        with tempfile.TemporaryDirectory() as tmp:
            models_dir = os.path.join(tmp, "models")
            os.makedirs(models_dir)
            # minimal metadata for _promoted_team_model_result
            import joblib
            joblib.dump({"cv_accuracy": 0.61, "feature_importance": []}, os.path.join(models_dir, "team_model_metadata.pkl"))
            joblib.dump({"minutes_cv_mae": 1.0}, os.path.join(models_dir, "player_model_metadata.pkl"))
            games = pd.DataFrame({"game_date": ["2026-01-01", "2026-01-02"]})

            with ExitStack() as stack:
                stack.enter_context(mock.patch.object(tm, "MODELS_DIR", models_dir))
                stack.enter_context(mock.patch.object(tm, "_run_espn_sync"))
                stack.enter_context(mock.patch.object(tm, "load_clean_game_results", return_value=games))
                stack.enter_context(mock.patch.object(tm, "load_clean_player_box_scores", return_value=pd.DataFrame()))
                stack.enter_context(mock.patch.object(tm, "parse_incumbent_trained_at", return_value=None))
                stack.enter_context(mock.patch.object(tm, "run_nba_promotion_gate", return_value=gate_result))
                record = stack.enter_context(mock.patch.object(tm, "save_model_training_record"))
                out = io.StringIO()
                with redirect_stdout(out):
                    code = tm.main(["--gate"])

        self.assertEqual(code, 0)
        record.assert_called_once()
        kwargs = record.call_args.kwargs
        self.assertEqual(kwargs["model_type"], "date_aligned_team_ensemble")
        self.assertIn("promote", kwargs["notes"])

    def test_failed_gate_exits_nonzero(self):
        for gate_result in (
            {"decision": "publish_failed", "published": False, "reasons": ["staging invalid"]},
            {"decision": "error", "technical_error": "boom", "reasons": ["boom"]},
        ):
            with self.subTest(decision=gate_result["decision"]):
                with tempfile.TemporaryDirectory() as tmp:
                    models_dir = os.path.join(tmp, "models")
                    os.makedirs(models_dir)
                    with ExitStack() as stack:
                        stack.enter_context(mock.patch.object(tm, "MODELS_DIR", models_dir))
                        games = pd.DataFrame({"game_date": ["2026-01-01"]})
                        stack.enter_context(mock.patch.object(tm, "_run_espn_sync"))
                        stack.enter_context(mock.patch.object(tm, "load_clean_game_results", return_value=games))
                        stack.enter_context(mock.patch.object(tm, "load_clean_player_box_scores", return_value=pd.DataFrame()))
                        stack.enter_context(mock.patch.object(tm, "parse_incumbent_trained_at", return_value=None))
                        stack.enter_context(mock.patch.object(tm, "run_nba_promotion_gate", return_value=gate_result))
                        stack.enter_context(mock.patch.object(tm, "save_model_training_record"))
                        out = io.StringIO()
                        with redirect_stdout(out):
                            code = tm.main(["--gate"])
                self.assertNotEqual(code, 0)


class TestCliFlagValidation(unittest.TestCase):
    def test_conflicting_mode_flags_rejected(self):
        out = io.StringIO()
        with redirect_stdout(out):
            code = tm.main(["--gate", "--quick"])
        self.assertEqual(code, 2)
        self.assertIn("conflicting mode flags", out.getvalue())

    def test_quick_rejects_days(self):
        out = io.StringIO()
        with redirect_stdout(out):
            code = tm.main(["--quick", "--days", "30"])
        self.assertEqual(code, 2)
        self.assertIn("--days", out.getvalue())

    def test_quick_rejects_tune(self):
        out = io.StringIO()
        with redirect_stdout(out):
            code = tm.main(["--quick", "--tune"])
        self.assertEqual(code, 2)
        self.assertIn("--tune", out.getvalue())

    def test_espn_season_without_espn_rejected(self):
        out = io.StringIO()
        with redirect_stdout(out):
            code = tm.main(["--cached", "--espn-season", "2025"])
        self.assertEqual(code, 2)
        self.assertIn("--espn-season", out.getvalue())


if __name__ == "__main__":
    unittest.main()
