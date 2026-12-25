"""Unit tests for model math, early-season shrinkage, and calibration fixes."""

from datetime import datetime, timedelta
import json
import os
import sqlite3
import subprocess
import tempfile
import time
import unittest
from unittest import mock

import joblib
import numpy as np
import pandas as pd
from scipy import stats as scipy_stats
from scipy.special import logit

from model.feature_store import (
    _LEAGUE_PLAYER_PRIORS,
    PointInTimeTeamEngine,
    _build_player_feature_row,
    _nba_season_year,
)
from model.model_trainer import (
    TEAM_CORE_FEATURES,
    PlayerPropModelTrainer,
    TeamBetModelTrainer,
    _negbin_over_under_probs,
)


def _make_prior_games(dates, stats_vals, min_vals, stat_col="pts"):
    games = []
    for d_str, s_val, m_val in zip(dates, stats_vals, min_vals):
        g = {
            "game_date": d_str,
            "date_dt": pd.to_datetime(d_str),
            "team": "BOS",
            "is_home": 1,
            "min_num": float(m_val),
            "pts": 10.0,
            "reb": 4.0,
            "ast": 2.0,
            "fg3m": 1.0,
            "stl": 1.0,
            "blk": 0.5,
            "tov": 1.5,
            "team_pts": 114.0,
            "team_reb": 44.0,
            "team_ast": 26.0,
            "team_fg3m": 13.0,
        }
        g[stat_col] = float(s_val)
        games.append(g)
    return games


class TestEarlySeasonFeatureShrinkage(unittest.TestCase):
    def setUp(self):
        self.team_snap = {
            "elo": 1520.0,
            "off_srs": 2.0,
            "ewma10_pf": 115.0,
            "ewma10_pa": 110.0,
            "pace_proxy": 226.0,
            "rest_days": 2.0,
            "is_b2b": 0.0,
            "is_3in4": 0.0,
            "games_last_7d": 3.0,
            "season_progress": 0.1,
        }
        self.opp_snap = {
            "elo": 1490.0,
            "def_srs": -1.0,
            "ewma10_pf": 112.0,
            "ewma10_pa": 113.0,
            "pace_proxy": 225.0,
            "opp_allowed_pts_ewma": 113.0,
        }
        self.league_avgs = {"pts": 113.0, "reb": 44.0, "ast": 26.0, "fg3m": 13.0}

    def test_nba_season_year_boundary(self):
        self.assertEqual(_nba_season_year(pd.to_datetime("2026-10-21")), 2026)
        self.assertEqual(_nba_season_year(pd.to_datetime("2026-04-12")), 2025)
        self.assertEqual(_nba_season_year(pd.to_datetime("2026-09-30")), 2025)

    def test_early_season_shrinkage_n_curr_1_to_3(self):
        # 40 prior-season (2025-26) games with alternating 8 and 16 -> prev_avg=12.0, prev_var=16.41...
        prev_dates = [(datetime(2025, 11, 1) + timedelta(days=2 * i)).strftime("%Y-%m-%d") for i in range(40)]
        prev_pts = [8.0 if i % 2 == 0 else 16.0 for i in range(40)]
        prev_mins = [26.0] * 40
        prev_var = float(np.var(prev_pts, ddof=1))

        # n_curr = 1 hot game in 2026-27
        games_1 = _make_prior_games(prev_dates + ["2026-10-22"], prev_pts + [30.0], prev_mins + [38.0])
        row_1 = _build_player_feature_row(
            games_1, "pts", self.team_snap, self.opp_snap, self.league_avgs, 1, pd.to_datetime("2026-10-24"), 2.0
        )
        self.assertAlmostEqual(row_1["season_avg"], (1 * 30.0 + 3.0 * 12.0) / 4.0, places=6)
        self.assertAlmostEqual(row_1["season_min"], (1 * 38.0 + 3.0 * 26.0) / 4.0, places=6)
        self.assertAlmostEqual(row_1["season_std"], np.sqrt(prev_var), places=6)

        # n_curr = 2 identical games (curr_var = 0) -> variance must NOT collapse
        games_2 = _make_prior_games(
            prev_dates + ["2026-10-22", "2026-10-24"],
            prev_pts + [20.0, 20.0],
            prev_mins + [30.0, 32.0],
        )
        row_2 = _build_player_feature_row(
            games_2, "pts", self.team_snap, self.opp_snap, self.league_avgs, 1, pd.to_datetime("2026-10-26"), 2.0
        )
        self.assertAlmostEqual(row_2["season_avg"], (2 * 20.0 + 3.0 * 12.0) / 5.0, places=6)
        self.assertAlmostEqual(row_2["season_min"], (2 * 31.0 + 3.0 * 26.0) / 5.0, places=6)
        self.assertAlmostEqual(row_2["season_std"], np.sqrt((2 * 0.0 + 6.0 * prev_var) / 8.0), places=6)

        # n_curr = 3
        games_3 = _make_prior_games(
            prev_dates + ["2026-10-22", "2026-10-24", "2026-10-26"],
            prev_pts + [18.0, 24.0, 18.0],
            prev_mins + [30.0, 34.0, 32.0],
        )
        row_3 = _build_player_feature_row(
            games_3, "pts", self.team_snap, self.opp_snap, self.league_avgs, 1, pd.to_datetime("2026-10-28"), 2.0
        )
        c3 = np.array([18.0, 24.0, 18.0])
        self.assertAlmostEqual(row_3["season_avg"], (3 * 20.0 + 3.0 * 12.0) / 6.0, places=6)
        self.assertAlmostEqual(row_3["season_min"], (3 * 32.0 + 3.0 * 26.0) / 6.0, places=6)
        self.assertAlmostEqual(
            row_3["season_std"],
            np.sqrt((3 * float(c3.var(ddof=1)) + 6.0 * prev_var) / 9.0),
            places=6,
        )

    def test_prior_season_does_not_drown_20_current_games(self):
        prev_dates = [(datetime(2025, 11, 1) + timedelta(days=2 * i)).strftime("%Y-%m-%d") for i in range(60)]
        prev_pts = [8.0] * 60
        prev_mins = [18.0] * 60
        curr_dates = [(datetime(2026, 10, 21) + timedelta(days=2 * i)).strftime("%Y-%m-%d") for i in range(20)]
        curr_pts = [22.0] * 20
        curr_mins = [34.0] * 20
        games = _make_prior_games(prev_dates + curr_dates, prev_pts + curr_pts, prev_mins + curr_mins)
        row = _build_player_feature_row(
            games, "pts", self.team_snap, self.opp_snap, self.league_avgs, 1, pd.to_datetime("2026-12-05"), 2.0
        )
        expected_avg = (20 * 22.0 + 3.0 * 8.0) / 23.0
        self.assertAlmostEqual(row["season_avg"], expected_avg, places=6)
        self.assertGreater(row["season_avg"], 19.5)

    def test_rookie_uses_league_prior_and_nondegenerate_std(self):
        curr_dates = ["2026-10-21", "2026-10-23"]
        games = _make_prior_games(curr_dates, [20.0, 20.0], [30.0, 30.0])
        row = _build_player_feature_row(
            games, "pts", self.team_snap, self.opp_snap, self.league_avgs, 1, pd.to_datetime("2026-10-25"), 0.0
        )
        prior_mean = _LEAGUE_PLAYER_PRIORS["pts"]
        self.assertAlmostEqual(row["season_avg"], (2 * 20.0 + 3.0 * prior_mean) / 5.0, places=6)
        self.assertGreater(row["season_std"], 2.0)


class TestOUCalibratorExactNegBin(unittest.TestCase):
    def test_exact_negbin_has_zero_push_bias_and_no_under_shift(self):
        rng = np.random.default_rng(42)
        n = 4000
        mu = rng.uniform(3.0, 26.0, size=n)
        var = mu + 0.25 * (mu ** 2)
        r = (mu ** 2) / (var - mu)
        p = r / (r + mu)
        y = rng.negative_binomial(r, p).astype(float)
        savg = np.clip(mu + rng.normal(0.0, 0.8, size=n), 0.5, None)
        fold_ids = np.repeat(np.arange(1, 5), n // 4)

        trainer = PlayerPropModelTrainer(model_dir=tempfile.gettempdir())
        for pt in ("Points", "Rebounds", "Assists", "3-Pointers"):
            cal, ou_brier, ou_ece = trainer._fit_ou_calibrator(pt, y, mu, var, savg, fold_ids=fold_ids)
            self.assertLess(ou_ece, 0.025)
            self.assertLess(ou_brier, 0.25)
            if cal is not None:
                # Temperature-only rescaling never introduces an artificial Over/Under intercept shift
                self.assertAlmostEqual(float(cal.intercept_[0]), 0.0, places=8)
                self.assertAlmostEqual(float(cal.coef_[0][0]), 1.0, delta=0.15)

        # Verify integer line push normalization in _negbin_over_under_probs
        po, pu = _negbin_over_under_probs(10.0, 30.0, 10.0)
        self.assertAlmostEqual(po + pu, 1.0, places=6)
        # Right-skewed NegBin Points: P(Y > 10.5 | mu=10) < 0.50
        po_half, _ = _negbin_over_under_probs(10.0, 35.0, 10.5)
        self.assertLess(po_half, 0.48)

    def test_overconfident_tails_softened_without_intercept_shift(self):
        rng = np.random.default_rng(123)
        n = 4000
        mu = rng.uniform(4.0, 24.0, size=n)
        true_var = mu + 0.40 * (mu ** 2)
        r = (mu ** 2) / (true_var - mu)
        p = r / (r + mu)
        y = rng.negative_binomial(r, p).astype(float)
        # Artificially under-estimate variance by 3x so raw NegBin probabilities are overconfident
        under_var = np.maximum(true_var / 3.0, mu * 1.1)
        savg = np.clip(mu, 0.5, None)
        fold_ids = np.repeat(np.arange(1, 5), n // 4)

        trainer = PlayerPropModelTrainer(model_dir=tempfile.gettempdir())
        cal, _, _ = trainer._fit_ou_calibrator("Points", y, mu, under_var, savg, fold_ids=fold_ids)
        self.assertIsNotNone(cal)
        self.assertAlmostEqual(float(cal.intercept_[0]), 0.0, places=8)
        self.assertLess(float(cal.coef_[0][0]), 0.90)
        self.assertGreater(float(cal.coef_[0][0]), 0.20)


class TestTeamBetModelTrainerFixes(unittest.TestCase):
    def _make_synthetic_team_data(self, n=300):
        rng = np.random.default_rng(7)
        X = pd.DataFrame({c: rng.normal(0.0, 1.0, size=n) for c in TEAM_CORE_FEATURES})
        elo_m = 2.5 * X["elo_diff"].to_numpy()
        X["elo_expected_margin"] = elo_m
        X["elo_win_prob"] = scipy_stats.norm.cdf(elo_m / 14.0)
        true_margin = 3.0 * X["net_srs_diff"].to_numpy() + 1.5 * X["elo_diff"].to_numpy() + rng.normal(0.0, 11.0, size=n)
        y_winner = (true_margin > 0.0).astype(int)
        dates = np.array([(datetime(2025, 11, 1) + timedelta(days=i // 5)).strftime("%Y-%m-%d") for i in range(n)])
        return X, y_winner, true_margin, dates

    def test_no_unvalidated_margin_rescaling_and_blended_consistency(self):
        X, y_w, y_m, dates = self._make_synthetic_team_data()
        with tempfile.TemporaryDirectory() as tmpdir:
            trainer = TeamBetModelTrainer(model_dir=tmpdir)
            trainer.core_features = list(TEAM_CORE_FEATURES)
            trainer.feature_columns = X.columns.tolist()

            trainer.train_winner_model(X, y_w, game_dates=dates, n_splits=4)
            winner_only_brier = trainer.cv_brier
            trainer.train_margin_model(X, y_m, game_dates=dates, n_splits=4)

            self.assertEqual(trainer.margin_scale, 1.0)
            self.assertEqual(trainer.margin_intercept, 0.0)
            self.assertNotEqual(trainer.cv_brier, winner_only_brier)

            # Check predict_margin matches raw Ridge + Elo blend with zero rescaling
            sample = X.iloc[10].to_dict()
            X_row = pd.DataFrame([{c: float(sample[c]) for c in trainer.core_features}])[trainer.core_features]
            expected_raw_m = (
                trainer.margin_weights[0] * float(trainer.margin_ridge.predict(X_row)[0])
                + trainer.margin_weights[2] * float(sample["elo_expected_margin"])
            )
            self.assertAlmostEqual(trainer.predict_margin(matchup_features=sample), expected_raw_m, places=6)

            # Check winner/margin 50-50 blend consistency
            win_prob = trainer._predict_winner_from_features(sample)
            spread_res = trainer.predict_spread_cover(0.0, sample)
            self.assertIsNotNone(spread_res)
            self.assertAlmostEqual(spread_res["expected_margin"], expected_raw_m, places=6)
            if expected_raw_m > 2.0 and sample["elo_win_prob"] > 0.55:
                self.assertGreater(win_prob, 0.5)
                self.assertGreater(spread_res["home_cover_prob"], 0.5)

            # Verify save/load round-trip and backward compatibility with legacy margin bundle
            trainer.save_models(tmpdir)
            reloaded = TeamBetModelTrainer(model_dir=tmpdir)
            self.assertTrue(reloaded.load_models(tmpdir))
            self.assertAlmostEqual(reloaded.predict_margin(matchup_features=sample), expected_raw_m, places=6)

            mb_path = os.path.join(tmpdir, "team_margin_model.pkl")
            mb = joblib.load(mb_path)
            mb.pop("margin_scale", None)
            mb.pop("margin_intercept", None)
            joblib.dump(mb, mb_path)
            legacy_reloaded = TeamBetModelTrainer(model_dir=tmpdir)
            self.assertTrue(legacy_reloaded.load_models(tmpdir))
            self.assertEqual(legacy_reloaded.margin_scale, 1.0)
            self.assertEqual(legacy_reloaded.margin_intercept, 0.0)
            self.assertAlmostEqual(legacy_reloaded.predict_margin(matchup_features=sample), expected_raw_m, places=6)


def _espn_event(event_id, date_iso, home, away, home_score, away_score):
    return {
        "id": event_id,
        "date": date_iso,
        "seasonType": {"id": "2", "name": "Regular Season"},
        "competitions": [{
            "status": {"type": {"completed": True}},
            "competitors": [
                {"homeAway": "home", "team": {"abbreviation": home}, "score": {"value": home_score}},
                {"homeAway": "away", "team": {"abbreviation": away}, "score": {"value": away_score}},
            ],
        }],
    }


def _espn_summary(home, away):
    keys = ["minutes", "points", "rebounds", "assists",
            "threePointFieldGoalsMade-threePointFieldGoalsAttempted", "blocks", "steals", "turnovers"]
    players = []
    for team, base_id in ((home, 100), (away, 200)):
        athletes = [
            {"athlete": {"id": str(base_id + i), "displayName": f"{team} Player {i}"},
             "stats": ["30", str(10 + i), "5", "4", "2-5", "1", "1", "2"]}
            for i in range(3)
        ]
        athletes.append({"athlete": {"id": str(base_id + 9), "displayName": f"{team} DNP"},
                         "didNotPlay": True, "stats": []})
        players.append({"team": {"abbreviation": team},
                        "statistics": [{"keys": keys, "athletes": athletes}]})
    return {"boxscore": {"players": players}}


class TestEspnSyncBackfill(unittest.TestCase):
    """game_results and player_game_stats must be checked independently."""

    def setUp(self):
        from model import espn_sync
        from model.database import create_tables

        self.espn_sync = espn_sync
        self.tmpdir = tempfile.TemporaryDirectory()
        self.db_path = os.path.join(self.tmpdir.name, "test.db")
        conn = sqlite3.connect(self.db_path)
        create_tables(conn)
        # Game already has a result row but no box scores.
        conn.execute(
            "INSERT INTO game_results (game_id, game_date, home_team, away_team, home_score, away_score, winner)"
            " VALUES ('bdl_1', '2026-12-06', 'NYK', 'WAS', 120, 110, 'NYK')"
        )
        conn.commit()
        conn.close()

        # 2026-12-07T00:30Z == 2026-12-06 19:30 ET
        events = [_espn_event("401", "2026-12-07T00:30Z", "NY", "WSH", 120, 110)]

        def fake_fetch_json(url, *args, **kwargs):
            if "/schedule" in url:
                return {"events": events}
            if "summary?event=401" in url:
                return _espn_summary("NY", "WSH")
            raise AssertionError(f"unexpected URL {url}")

        self.patcher = mock.patch.object(espn_sync, "_fetch_json", side_effect=fake_fetch_json)
        self.mock_fetch = self.patcher.start()

    def tearDown(self):
        self.patcher.stop()
        self.tmpdir.cleanup()

    def _counts(self):
        conn = sqlite3.connect(self.db_path)
        try:
            gr = conn.execute("SELECT COUNT(*) FROM game_results").fetchone()[0]
            pgs = conn.execute("SELECT COUNT(*) FROM player_game_stats").fetchone()[0]
            gr_dups = conn.execute(
                "SELECT COUNT(*) FROM (SELECT 1 FROM game_results "
                "GROUP BY game_date, home_team, away_team HAVING COUNT(*) > 1)"
            ).fetchone()[0]
        finally:
            conn.close()
        return gr, pgs, gr_dups

    def test_backfills_missing_box_scores_without_duplicating_results(self):
        summary = self.espn_sync.sync_espn_season(
            espn_season=2027, db_path=self.db_path, max_workers=2, verbose=False
        )
        self.assertEqual(summary["errors"], [])
        self.assertEqual(summary["new_games_inserted"], 0)
        self.assertEqual(summary["box_score_games_inserted"], 1)
        self.assertEqual(summary["player_rows_inserted"], 6)  # DNPs excluded
        gr, pgs, gr_dups = self._counts()
        self.assertEqual((gr, pgs, gr_dups), (1, 6, 0))

        conn = sqlite3.connect(self.db_path)
        teams = {r[0] for r in conn.execute("SELECT DISTINCT team FROM player_game_stats")}
        dates = {r[0] for r in conn.execute("SELECT DISTINCT game_date FROM player_game_stats")}
        conn.close()
        self.assertEqual(teams, {"NYK", "WAS"})
        self.assertEqual(dates, {"2026-12-06"})

        # Second run is a no-op.
        summary2 = self.espn_sync.sync_espn_season(
            espn_season=2027, db_path=self.db_path, max_workers=2, verbose=False
        )
        self.assertEqual(summary2["new_games_inserted"], 0)
        self.assertEqual(summary2["box_score_games_inserted"], 0)
        self.assertEqual(summary2["player_rows_inserted"], 0)
        self.assertEqual(summary2["duplicate_games_skipped"], 1)
        self.assertEqual(self._counts(), (1, 6, 0))

    def test_inserts_missing_result_when_box_scores_exist(self):
        conn = sqlite3.connect(self.db_path)
        conn.execute("DELETE FROM game_results")
        conn.executemany(
            "INSERT INTO player_game_stats (game_id, game_date, player_name, player_id, team, pts, min)"
            " VALUES (?, '2026-12-06', ?, ?, ?, 10, '30')",
            [("bdl_1", "A", "1", "NYK"), ("bdl_1", "B", "2", "WAS")],
        )
        conn.commit()
        conn.close()
        summary = self.espn_sync.sync_espn_season(
            espn_season=2027, db_path=self.db_path, max_workers=2, verbose=False
        )
        self.assertEqual(summary["new_games_inserted"], 1)
        self.assertEqual(summary["box_score_games_inserted"], 0)
        self.assertFalse(any("summary" in c.args[0] for c in self.mock_fetch.call_args_list))
        self.assertEqual(self._counts(), (1, 2, 0))


class TestBackupExistingModels(unittest.TestCase):
    def test_dated_backups_preserved_and_pruned(self):
        from model.train_models import backup_existing_models

        with tempfile.TemporaryDirectory() as tmp:
            models_dir = os.path.join(tmp, "models")
            backup_dir = os.path.join(tmp, "models_backups")
            os.makedirs(models_dir)
            with open(os.path.join(models_dir, "m.pkl"), "w") as f:
                f.write("v1")

            first = backup_existing_models(models_dir, backup_dir, max_backups=5)
            with open(os.path.join(models_dir, "m.pkl"), "w") as f:
                f.write("v2")
            second = backup_existing_models(models_dir, backup_dir, max_backups=5)

            self.assertNotEqual(first, second)
            self.assertTrue(os.path.basename(first).startswith("models_"))
            self.assertEqual(sorted(os.listdir(backup_dir)), sorted([os.path.basename(first), os.path.basename(second)]))
            with open(os.path.join(first, "m.pkl")) as f:
                self.assertEqual(f.read(), "v1")
            with open(os.path.join(second, "m.pkl")) as f:
                self.assertEqual(f.read(), "v2")

            created = [first, second]
            for _ in range(4):
                time.sleep(0.01)
                created.append(backup_existing_models(models_dir, backup_dir, max_backups=3))
            remaining = sorted(os.listdir(backup_dir))
            self.assertLessEqual(len(remaining), 3)
            self.assertEqual(remaining, sorted(os.path.basename(p) for p in created[-3:]))

    def test_no_backup_when_models_dir_empty(self):
        from model.train_models import backup_existing_models

        with tempfile.TemporaryDirectory() as tmp:
            models_dir = os.path.join(tmp, "models")
            os.makedirs(models_dir)
            self.assertIsNone(backup_existing_models(models_dir, os.path.join(tmp, "b")))
            self.assertFalse(os.path.exists(os.path.join(tmp, "b")))


class TestApiSyncEspnFallback(unittest.TestCase):
    def test_empty_balldontlie_response_triggers_espn(self):
        from model import train_models as tm

        with mock.patch.object(tm, "fetch_recent_games", return_value=pd.DataFrame()), \
                mock.patch.object(tm, "fetch_recent_player_box_scores", return_value=pd.DataFrame()), \
                mock.patch.object(tm, "_run_espn_sync") as espn:
            self.assertTrue(tm._sync_recent_api_data_into_cache(7))
        espn.assert_called_once()

    def test_exception_triggers_espn(self):
        from model import train_models as tm

        with mock.patch.object(tm, "fetch_recent_games", side_effect=RuntimeError("boom")), \
                mock.patch.object(tm, "fetch_recent_player_box_scores", side_effect=RuntimeError("boom")), \
                mock.patch.object(tm, "_run_espn_sync") as espn:
            self.assertTrue(tm._sync_recent_api_data_into_cache(7))
        espn.assert_called_once()


class TestRecordClosingOdds(unittest.TestCase):
    def test_updates_json_ledger_and_sqlite(self):
        from model import daily_bet_tracker as dbt
        from model.database import create_tables

        with tempfile.TemporaryDirectory() as tmp:
            ledger_path = os.path.join(tmp, "bet_tracker.json")
            db_path = os.path.join(tmp, "bets.db")
            with open(ledger_path, "w") as f:
                json.dump({"bets": [{"bet_id": "b1", "odds": -110, "decimal_odds": None, "stake": 10}]}, f)
            conn = sqlite3.connect(db_path)
            create_tables(conn)
            conn.execute("INSERT INTO user_bets (bet_type, game_id, odds, stake) VALUES ('single', 'b1', -110, 10)")
            conn.commit()
            conn.close()

            with mock.patch.object(dbt, "TRACKER_PATH", ledger_path), \
                    mock.patch.object(dbt, "get_connection", side_effect=lambda: sqlite3.connect(db_path)):
                self.assertTrue(dbt.record_closing_odds("b1", -130))
                self.assertFalse(dbt.record_closing_odds("missing", -130))

            expected_close_prob = round(1.0 / dbt.american_to_decimal(-130), 4)
            expected_clv = round(dbt.american_to_decimal(-110) / dbt.american_to_decimal(-130) - 1.0, 4)
            self.assertGreater(expected_clv, 0.0)

            with open(ledger_path) as f:
                bet = json.load(f)["bets"][0]
            self.assertEqual(bet["closing_odds"], -130.0)
            self.assertAlmostEqual(bet["closing_implied_prob"], expected_close_prob)
            self.assertAlmostEqual(bet["clv"], expected_clv)

            conn = sqlite3.connect(db_path)
            row = conn.execute(
                "SELECT closing_odds, closing_implied_prob, clv FROM user_bets WHERE game_id = 'b1'"
            ).fetchone()
            conn.close()
            self.assertEqual(row[0], -130.0)
            self.assertAlmostEqual(row[1], expected_close_prob)
            self.assertAlmostEqual(row[2], expected_clv)


class TestOperationalConfig(unittest.TestCase):
    def test_season_year_matches_current_season(self):
        import config

        if "NBA_SEASON_YEAR" not in os.environ:
            self.assertEqual(config.NBA_CURRENT_SEASON_YEAR, int(config.NBA_CURRENT_SEASON.split("-")[0]))

    def test_default_espn_season_follows_config(self):
        import config
        from model.espn_sync import DEFAULT_ESPN_SEASON

        self.assertEqual(DEFAULT_ESPN_SEASON, config.NBA_CURRENT_SEASON_YEAR + 1)

    def test_launch_dashboard_command_syntax(self):
        script = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "Launch Dashboard.command")
        self.assertTrue(os.path.exists(script))
        result = subprocess.run(["bash", "-n", script], capture_output=True, text=True)
        self.assertEqual(result.returncode, 0, result.stderr)

    def test_save_game_result_prevents_duplicates(self):
        from model.database import create_tables, save_game_result

        with tempfile.TemporaryDirectory() as tmp:
            db_path = os.path.join(tmp, "test.db")
            conn = sqlite3.connect(db_path)
            create_tables(conn)
            game = {
                "game_id": 999001,
                "game_date": "2026-12-06",
                "home_team": "DEN",
                "away_team": "SAC",
                "home_score": 115,
                "away_score": 102,
                "winner": "DEN",
            }
            save_game_result(game, conn=conn)
            save_game_result(game, conn=conn)
            # Different game_id for the exact same date/matchup also updates in place
            save_game_result({**game, "game_id": "espn_999001"}, conn=conn)
            count = conn.execute("SELECT COUNT(*) FROM game_results").fetchone()[0]
            conn.close()
            self.assertEqual(count, 1)


class TestLeagueAverages(unittest.TestCase):
    def test_games_without_box_scores_do_not_dilute_box_stats(self):
        box = {"reb": 44.0, "ast": 26.0, "tov": 14.0, "fg3m": 12.0, "stl": 8.0, "blk": 5.0,
               "top5_min_share": 0.6, "top5_set": set()}
        game = {"home_team": "BOS", "away_team": "NYK", "home_score": 120, "away_score": 110}
        engine = PointInTimeTeamEngine()
        engine.record_date_games(
            [{**game, "game_date": "2026-11-01"}],
            {("2026-11-01", "BOS"): box, ("2026-11-01", "NYK"): box},
        )
        engine.record_date_games(
            [{**game, "game_date": "2026-11-03", "home_score": 100, "away_score": 90}], {}
        )
        engine.refresh_date_level_ratings(pd.to_datetime("2026-11-04"))
        for stat in ("reb", "ast", "tov", "fg3m", "stl", "blk"):
            self.assertAlmostEqual(engine.league_avgs[stat], box[stat])
        self.assertAlmostEqual(engine.league_avgs["pts"], 105.0)


if __name__ == "__main__":
    unittest.main()
