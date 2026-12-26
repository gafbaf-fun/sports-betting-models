"""One test per small bug fixed on 2026-12-26."""
import io
import os
import tempfile
import time
import unittest
from contextlib import redirect_stdout
from datetime import datetime
from unittest import mock

import pandas as pd
import requests

from model import backtest, balldontlie_data, calibration, nba_data, odds_data, outcome_tracker
from model.nfl import accuracy, clv_tracker, data_sync, prop_predictor, retrain
from model.nfl.model_trainer import latest_gameday


class NbaFixes(unittest.TestCase):
    def test_calibration_runs_when_a_batch_passes_the_mark(self):
        def ran(total, new):
            with mock.patch.object(calibration, "get_resolved_bet_count", return_value=total), \
                    mock.patch.object(calibration, "CalibrationTracker"):
                return calibration.update_calibration_if_needed(newly_resolved=new)

        self.assertTrue(ran(13, 5))
        self.assertTrue(ran(10, 1))
        self.assertFalse(ran(13, 3))

    def test_return_date_without_a_year(self):
        now = datetime(2026, 12, 26)
        days = [balldontlie_data._days_until_return(d, now) for d in ("Dec 30", "Jan 5", "2027-01-05", "soon")]
        self.assertEqual(days, [4, 10, 10, None])

    def test_will_not_start_is_not_a_star(self):
        def impact(text):
            frame = pd.DataFrame([{"player_name": "A", "team_abbrev": "BOS", "team_id": 1, "position": "F",
                                   "status": "Out", "description": text, "days_until_return": None}])
            teams = pd.DataFrame([{"team_abbrev": "BOS", "team_id": 1}])
            with mock.patch.object(balldontlie_data, "fetch_teams", return_value=teams):
                return balldontlie_data.get_team_injury_impact("BOS", frame)

        self.assertEqual(impact("will not start friday"), impact("knee"))

    def test_replay_matches_only_the_same_player(self):
        names = {"herbert jones": [1], "tyus jones": [2], "franz wagner": [3], "moritz wagner": [4],
                 "jalen williams": [5], "jaylin williams": [6]}
        self.assertEqual(backtest._same_player_entries("herb jones", names), [1])
        self.assertEqual(backtest._same_player_entries("moe wagner", names), [4])
        self.assertIsNone(backtest._same_player_entries("jay williams", names))
        self.assertIsNone(backtest._same_player_entries("vincent williams", names))

    def test_network_errors_are_retried(self):
        calls = []

        def down(**kwargs):
            calls.append(1)
            raise requests.exceptions.ReadTimeout("slow")

        with mock.patch.object(nba_data.leaguegamelog, "LeagueGameLog", side_effect=down), \
                mock.patch.object(nba_data.time, "sleep"), redirect_stdout(io.StringIO()):
            self.assertTrue(nba_data.fetch_recent_player_box_scores().empty)
        self.assertEqual(len(calls), 3)

    def test_whole_number_prop_on_the_line_is_a_push(self):
        bet = {"bet_type": "player_prop", "team_or_player": "A B", "prop_type": "Rebounds", "line": 10,
               "game_id": "espn_1", "placed_at": "2026-12-01"}
        index = [("2026-12-01", "a b", {"game_id": "espn_1", "reb": 10, "team": "BOS"})]
        for side in ("over", "under"):
            bet["prediction"] = side
            self.assertEqual(outcome_tracker._evaluate_bet(bet, None, index, True), "push")

    def test_failed_player_team_lookup_is_not_remembered(self):
        with mock.patch.object(odds_data, "_PLAYER_TEAM_CACHE", None), \
                mock.patch("model.database.get_connection", side_effect=OSError("locked")), \
                redirect_stdout(io.StringIO()):
            self.assertEqual(odds_data._get_player_team_lookup(), {})
            self.assertIsNone(odds_data._PLAYER_TEAM_CACHE)


class NflFixes(unittest.TestCase):
    def test_unknown_wind_is_not_low_wind(self):
        graded = pd.DataFrame([
            {"game_id": str(i), "source": "live", "season": 2026, "week": 1, "margin_error": 1.0,
             "total_error": 1.0, "pred_home_prob": 0.6, "home_win": 1, "wind": wind, "market_spread": -3.0, "div_game": 1}
            for i, wind in enumerate((5.0, 20.0, None))])
        segments = accuracy.summarize_accuracy(graded, pd.DataFrame())["segments"]["team"]["wind"]
        self.assertEqual({k: v["n"] for k, v in segments.items()}, {"wind_lt_15": 1, "wind_ge_15": 1})

    def test_logged_bet_uses_the_official_close(self):
        move = {"home_team": "BUF", "away_team": "NYJ", "open_spread": -3.0, "close_spread": -3.0, "n_snapshots": 1}
        bet = {"bet_type": "spread", "side": "home", "line": -3.0, "game_id": "2026_01_NYJ_BUF",
               "nfl_game_id": "2026_01_NYJ_BUF"}
        for finals, close in (({"2026_01_NYJ_BUF": {"spread_line": -5.0}}, -5.0), ({}, -3.0)):
            rows = clv_tracker._logged_bet_rows(
                [bet], {("2026_01_NYJ_BUF", "spreads"): move}, {"2026_01_NYJ_BUF"}, finals)
            self.assertEqual(rows[0]["close_line"], close)

    def test_file_from_before_the_season_ended_is_fetched_again(self):
        with tempfile.TemporaryDirectory() as tmp:
            name = "stats_player_week_2025.parquet"
            path = os.path.join(tmp, name)
            fetched = []

            def download(url, dest):
                fetched.append(dest)
                with open(dest, "w") as f:
                    f.write("new")

            for fetched_on, expected in ((datetime(2026, 1, 3), 1), (datetime(2026, 4, 1), 0)):
                with open(path, "w") as f:
                    f.write("old")
                os.utime(path, (time.mktime(fetched_on.timetuple()),) * 2)
                fetched.clear()
                with mock.patch.object(data_sync, "_download_atomic", side_effect=download), \
                        mock.patch.object(data_sync, "iter_cache_targets", return_value=[(name, "u", 2025)]), \
                        redirect_stdout(io.StringIO()):
                    data_sync.sync_nflverse_cache(cache_dir=tmp, seasons=[2025], current_season=2026)
                self.assertEqual(len(fetched), expected)


    def test_heavy_tailed_moments(self):
        mean, _std, _median = prop_predictor._student_t_pos_moments(250.0, 50.0, 2.0)
        self.assertAlmostEqual(mean, 259.8, delta=1.0)

    def test_archive_without_models_is_not_a_rollback_target(self):
        with tempfile.TemporaryDirectory() as tmp:
            with mock.patch.object(retrain, "_canonical_team_metrics", return_value=({}, {}, {})), \
                    mock.patch.object(retrain, "_team_data_facts", return_value={}):
                retrain._archive_current(tmp, "team", "first promotion")
            with self.assertRaises(FileNotFoundError):
                retrain.run_rollback(model_dir=tmp)

    def test_latest_gameday(self):
        self.assertEqual(latest_gameday(pd.DataFrame({"gameday": ["2026-09-10", None, "2026-12-14"]})), "2026-12-14")
        self.assertIsNone(latest_gameday(pd.DataFrame({"week": [1]})))


if __name__ == "__main__":
    unittest.main()
