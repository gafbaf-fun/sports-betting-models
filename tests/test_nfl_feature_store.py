"""Point-in-time NFL feature store: leakage, train/serve parity, QB and weather."""

import os
import sqlite3
import tempfile
import time
import unittest

import numpy as np
import pandas as pd

import config
from model.nfl import database as nfl_db
from model.nfl.feature_store import (
    ELO_HFA,
    ELO_INIT,
    ELO_K,
    ELO_QB_CLIP,
    ELO_QB_SCALE,
    NFL_ALL_FEATURES,
    NFL_MARKET_RESIDUAL_FEATURES,
    NFL_SPREAD_FEATURES,
    NFL_TOTAL_FEATURES,
    QB_REPLACEMENT,
    NFLFeatureEngine,
    _elo_win_prob,
    _injury_load,
    build_nfl_training_dataset,
)

_SPREAD = [
    "qb_adj_elo_diff", "home_qb_adj_elo", "away_qb_adj_elo", "net_epa_srs_diff",
    "off_epa_srs_diff", "def_epa_srs_diff", "net_pass_epa_srs_diff", "net_rush_epa_srs_diff",
    "net_pts_srs_diff", "early_down_epa_diff", "success_rate_diff", "ewma4_epa_diff",
    "st_epa_diff", "turnover_luck_diff", "pythag_luck_diff", "rest_diff", "home_post_bye",
    "away_post_bye", "is_short_week", "travel_miles_k", "west_to_east_early", "is_divisional",
    "is_neutral", "home_altitude_adv", "non_qb_injury_diff",
]
_TOTAL = [
    "expected_total_srs", "sum_off_vs_def_epa", "sum_pass_epa_vs_def", "combined_plays_ewma",
    "combined_pass_rate_ewma", "combined_rz_td_rate", "combined_explosive_rate",
    "combined_early_down_epa", "is_dome", "wind_mph", "wind_over_12", "wind_x_pass_rate",
    "temp_below_35", "is_divisional", "is_playoff", "is_short_week", "combined_non_qb_injury",
]
_RESIDUAL = [
    "turnover_luck_diff", "pythag_luck_diff", "early_down_epa_diff", "ewma4_epa_diff",
    "rest_diff", "home_post_bye", "away_post_bye", "is_short_week", "west_to_east_early",
    "is_divisional", "wind_over_12", "wind_x_pass_rate", "temp_below_35", "is_dome",
    "non_qb_injury_diff", "qb_adj_delta_diff",
]

ELITE_QB = "00-ELITE"
AVG_QB = "00-AVG"
BACKUP_QB = "00-BACKUP"


def _game(season, week, home, away, home_score, away_score, **kwargs):
    game_id = kwargs.pop("game_id", f"{season}_{week:02d}_{away}_{home}")
    base = {
        "game_id": game_id,
        "season": season,
        "week": week,
        "game_type": "REG",
        "gameday": f"{season}-10-{week:02d}",
        "gametime": "13:00",
        "home_team": home,
        "away_team": away,
        "home_score": home_score,
        "away_score": away_score,
        "home_rest": 7,
        "away_rest": 7,
        "spread_line": -3.0,
        "home_spread_odds": -110,
        "away_spread_odds": -110,
        "total_line": 45.5,
        "over_odds": -110,
        "under_odds": -110,
        "home_moneyline": -150,
        "away_moneyline": 130,
        "div_game": 0,
        "roof": "outdoors",
        "temp": 60,
        "wind": 7,
        "location": "Home",
        "home_qb_id": f"QB_{home}",
        "away_qb_id": f"QB_{away}",
        "home_qb_name": f"{home} Starter",
        "away_qb_name": f"{away} Starter",
    }
    base.update(kwargs)
    return base


def _team_stat(game, team, is_home, off_epa, **kwargs):
    row = {
        "game_id": game["game_id"],
        "season": game["season"],
        "week": game["week"],
        "team": team,
        "opponent": game["away_team"] if is_home else game["home_team"],
        "is_home": 1 if is_home else 0,
        "plays": 65,
        "off_epa_per_play": off_epa,
        "def_epa_per_play": kwargs.get("def_epa", 0.0),
        "off_pass_epa": kwargs.get("off_pass", off_epa),
        "def_pass_epa": kwargs.get("def_pass", 0.0),
        "off_rush_epa": kwargs.get("off_rush", off_epa * 0.5),
        "def_rush_epa": 0.0,
        "early_down_off_epa": kwargs.get("early_off", off_epa),
        "early_down_def_epa": kwargs.get("early_def", 0.0),
        "off_success_rate": kwargs.get("success", 0.47),
        "def_success_rate": 0.45,
        "off_explosive_rate": 0.10,
        "def_explosive_rate": 0.09,
        "off_rz_td_rate": 0.55,
        "def_rz_td_rate": 0.50,
        "st_epa": kwargs.get("st_epa", 0.2),
        "off_turnovers": 1,
        "def_turnovers": 1,
        "fumbles_lost": 1,
        "fumbles_recovered": 1,
        "pass_rate": kwargs.get("pass_rate", 0.58),
        "points_scored": game["home_score"] if is_home else game["away_score"],
        "points_allowed": game["away_score"] if is_home else game["home_score"],
    }
    return row


def _qb_stat(game, team, player_id, pass_epa, dropbacks=40):
    return {
        "game_id": game["game_id"],
        "season": game["season"],
        "week": game["week"],
        "team": team,
        "player_id": player_id,
        "player_name": player_id,
        "dropbacks": dropbacks,
        "attempts": dropbacks,
        "pass_epa_per_play": pass_epa,
        "rush_epa_per_play": 0.0,
        "cpoe": 0.0,
        "is_starter": 1,
    }


class FeatureListTests(unittest.TestCase):
    def test_canonical_lists(self):
        self.assertEqual(NFL_SPREAD_FEATURES, _SPREAD)
        self.assertEqual(NFL_TOTAL_FEATURES, _TOTAL)
        self.assertEqual(NFL_MARKET_RESIDUAL_FEATURES, _RESIDUAL)
        self.assertEqual(len(NFL_ALL_FEATURES), len(set(NFL_ALL_FEATURES)))
        for name in _SPREAD + _TOTAL + _RESIDUAL:
            self.assertIn(name, NFL_ALL_FEATURES)


class SyntheticStoreTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.db_path = os.path.join(self.tmp.name, "nfl.db")
        self.probe_id = self._seed()

    def tearDown(self):
        self.tmp.cleanup()

    def _seed(self):
        games = []
        stats = []
        qbs = []
        # Weeks 1-2 build history. Week 3 is the leakage probe. Week 4 must move
        # when week 3 results change (KC plays in both).
        schedule = [
            (1, ("BUF", "MIA", 24, 17), ("KC", "DEN", 27, 20)),
            (2, ("MIA", "BUF", 21, 28), ("DEN", "KC", 17, 31)),
            (3, ("NYJ", "SF", 20, 23), ("KC", "BUF", 34, 24)),
            (4, ("KC", "MIA", 30, 14), ("DEN", "SF", 16, 19)),
        ]
        for week, g1, g2 in schedule:
            for home, away, hs, as_ in (g1, g2):
                extra = {}
                if week == 3 and home == "NYJ":
                    extra = {
                        "home_rest": 14,
                        "away_rest": 4,
                        "gametime": "13:00",
                        "roof": "outdoors",
                        "temp": 20,
                        "wind": 18,
                        "location": "Home",
                        "home_qb_id": "QB_NYJ",
                        "away_qb_id": "QB_SF",
                    }
                game = _game(2022, week, home, away, hs, as_, **extra)
                games.append(game)
                stats.append(_team_stat(game, home, True, 0.12 if home in ("KC", "BUF") else -0.05))
                stats.append(_team_stat(game, away, False, 0.02))
                qbs.append(_qb_stat(game, home, game["home_qb_id"], 0.10 if home == "KC" else 0.0))
                qbs.append(_qb_stat(game, away, game["away_qb_id"], 0.0))
        nfl_db.upsert_games(games, db_path=self.db_path)
        nfl_db.upsert_team_week_stats(stats, db_path=self.db_path)
        nfl_db.upsert_qb_week_stats(qbs, db_path=self.db_path)
        nfl_db.upsert_injuries([
            {"season": 2022, "week": 3, "team": "NYJ", "player_name": "WR1", "position": "WR", "report_status": "Out"},
            {"season": 2022, "week": 3, "team": "SF", "player_name": "CB1", "position": "CB", "report_status": "Questionable"},
            {"season": 2022, "week": 4, "team": "KC", "player_name": "LT1", "position": "LT", "report_status": "Out"},
        ], db_path=self.db_path)
        return "2022_03_SF_NYJ"

    def _matrix(self, game_id, X, meta):
        idx = meta.index[meta["game_id"] == game_id]
        self.assertEqual(len(idx), 1)
        return X.loc[idx[0]].to_numpy(dtype=float)

    def test_no_lookahead_when_later_results_change(self):
        X0, _w, _m, _t, meta0 = build_nfl_training_dataset(self.db_path, start_season=2022)
        probe = self._matrix(self.probe_id, X0, meta0)
        week2 = meta0.loc[meta0["week"] == 2, "game_id"]
        week2_before = np.vstack([self._matrix(gid, X0, meta0) for gid in week2])
        week4_before = self._matrix("2022_04_MIA_KC", X0, meta0)

        conn = sqlite3.connect(self.db_path)
        conn.execute(
            """UPDATE nfl_games
               SET home_score = home_score + 17,
                   away_score = CASE WHEN away_score > 3 THEN away_score - 3 ELSE away_score END,
                   spread_line = 14.5,
                   home_moneyline = 250,
                   total_line = 70
               WHERE season = 2022 AND week >= 3"""
        )
        conn.execute(
            """UPDATE nfl_games
               SET result = home_score - away_score,
                   total = home_score + away_score
               WHERE season = 2022 AND week >= 3"""
        )
        conn.execute(
            """UPDATE nfl_team_week_stats
               SET off_epa_per_play = off_epa_per_play + 0.75,
                   def_epa_per_play = def_epa_per_play + 0.40,
                   off_pass_epa = off_pass_epa + 0.80,
                   off_rush_epa = off_rush_epa + 0.30,
                   early_down_off_epa = early_down_off_epa + 0.50,
                   st_epa = st_epa + 6
               WHERE season = 2022 AND week >= 3"""
        )
        conn.execute(
            """UPDATE nfl_qb_week_stats
               SET pass_epa_per_play = pass_epa_per_play + 0.55
               WHERE season = 2022 AND week >= 3"""
        )
        conn.commit()
        conn.close()

        X1, _w, _m, _t, meta1 = build_nfl_training_dataset(self.db_path, start_season=2022)
        probe_after = self._matrix(self.probe_id, X1, meta1)
        week2_after = np.vstack([self._matrix(gid, X1, meta1) for gid in week2])
        week4_after = self._matrix("2022_04_MIA_KC", X1, meta1)
        np.testing.assert_array_equal(probe, probe_after)
        np.testing.assert_array_equal(week2_before, week2_after)
        self.assertFalse(np.allclose(week4_before, week4_after, atol=1e-12, rtol=0.0))
        self.assertTrue(np.isfinite(probe).all())

    def test_train_serve_parity(self):
        X, _w, _m, _t, meta = build_nfl_training_dataset(self.db_path, start_season=2022)
        row = meta.loc[meta["game_id"] == self.probe_id].iloc[0]
        trained = X.loc[meta["game_id"] == self.probe_id].iloc[0]
        engine = NFLFeatureEngine().fit_from_db(
            self.db_path, through_season=int(row["season"]), through_week=int(row["week"]) - 1,
        )
        served = engine.build_matchup_features(row["home_team"], row["away_team"], int(row["season"]), int(row["week"]))
        for name in NFL_ALL_FEATURES:
            self.assertAlmostEqual(float(trained[name]), float(served[name]), delta=1e-9, msg=name)
        self.assertAlmostEqual(float(row["elo_expected_margin"]), served["elo_expected_margin"], delta=1e-9)
        self.assertAlmostEqual(float(row["elo_win_prob"]), served["elo_win_prob"], delta=1e-9)
        # Situational fields on the probe are actually populated.
        self.assertEqual(served["home_post_bye"], 1.0)
        self.assertEqual(served["is_short_week"], 1.0)
        self.assertEqual(served["west_to_east_early"], 1.0)
        self.assertGreater(served["wind_over_12"], 0.0)
        self.assertGreater(served["temp_below_35"], 0.0)
        self.assertGreater(abs(served["non_qb_injury_diff"]), 0.0)
        self.assertNotIn("spread_line", served)

    def test_market_columns_stay_out_of_x(self):
        X, y_win, y_margin, y_total, meta = build_nfl_training_dataset(self.db_path, start_season=2022)
        for banned in ("spread_line", "total_line", "home_moneyline", "away_moneyline", "elo_expected_margin"):
            self.assertNotIn(banned, X.columns)
        self.assertEqual(list(X.columns), NFL_ALL_FEATURES)
        self.assertTrue(np.isfinite(X.to_numpy()).all())
        self.assertEqual(len(X), len(meta))
        np.testing.assert_allclose(y_margin.to_numpy(), meta["result"].to_numpy())
        np.testing.assert_allclose(y_total.to_numpy(), meta["total"].to_numpy())
        np.testing.assert_allclose(meta["elo_expected_margin"], X["qb_adj_elo_diff"] / 25.0)
        np.testing.assert_allclose(X["qb_adj_delta_diff"], X["home_qb_adj_elo"] - X["away_qb_adj_elo"])


class QBAdjustmentTests(unittest.TestCase):
    def test_backup_costs_about_four_points(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        db_path = os.path.join(tmp.name, "nfl.db")
        games, stats, qbs = [], [], []
        for week in range(1, 11):
            home, away = ("KC", "BUF") if week % 2 else ("BUF", "KC")
            game = _game(
                2022, week, home, away, 27, 17,
                home_qb_id=ELITE_QB if home == "KC" else AVG_QB,
                away_qb_id=AVG_QB if home == "KC" else ELITE_QB,
            )
            games.append(game)
            for team, is_home in ((home, True), (away, False)):
                epa = 0.25 if team == "KC" else 0.0
                stats.append(_team_stat(game, team, is_home, epa))
                qbs.append(_qb_stat(
                    game, team,
                    ELITE_QB if team == "KC" else AVG_QB,
                    0.25 if team == "KC" else 0.0,
                    dropbacks=40,
                ))
        nfl_db.upsert_games(games, db_path=db_path)
        nfl_db.upsert_team_week_stats(stats, db_path=db_path)
        nfl_db.upsert_qb_week_stats(qbs, db_path=db_path)

        engine = NFLFeatureEngine().fit_from_db(db_path, through_season=2022, through_week=10)
        meta = {
            "roof": "outdoors", "temp": 70, "wind": 5, "location": "Home",
            "home_rest": 7, "away_rest": 7, "gametime": "16:25", "game_type": "REG", "div_game": 0,
        }
        elite = engine.build_matchup_features(
            "KC", "BUF", 2022, 11, game_meta=meta, home_qb_id=ELITE_QB, away_qb_id=AVG_QB,
        )
        backup = engine.build_matchup_features(
            "KC", "BUF", 2022, 11, game_meta=meta, home_qb_id=BACKUP_QB, away_qb_id=AVG_QB,
        )
        margin_drop = elite["elo_expected_margin"] - backup["elo_expected_margin"]
        elo_drop = elite["qb_adj_elo_diff"] - backup["qb_adj_elo_diff"]
        self.assertGreater(margin_drop, 3.0)
        self.assertLess(margin_drop, 6.0)
        self.assertGreater(elo_drop, 75.0)
        self.assertLess(elo_drop, 150.0)
        self.assertAlmostEqual(margin_drop, elo_drop / 25.0, places=9)
        # Second serve must not double-apply anything.
        again = engine.build_matchup_features(
            "KC", "BUF", 2022, 11, game_meta=meta, home_qb_id=ELITE_QB, away_qb_id=AVG_QB,
        )
        self.assertAlmostEqual(again["elo_expected_margin"], elite["elo_expected_margin"], places=9)


class WeatherTests(unittest.TestCase):
    def test_indoor_zeros_wind_and_cold(self):
        engine = NFLFeatureEngine()
        meta = {
            "roof": "outdoors", "temp": -5.0, "wind": 30.0, "location": "Home",
            "home_rest": 7, "away_rest": 7, "gametime": "13:00", "game_type": "REG",
        }
        indoor = engine.build_matchup_features(
            "GB", "CHI", 2024, 10, game_meta=meta, weather={"indoor": True, "temp": -5.0, "wind": 30.0},
        )
        self.assertEqual(indoor["is_dome"], 1.0)
        self.assertEqual(indoor["wind_mph"], 0.0)
        self.assertEqual(indoor["wind_over_12"], 0.0)
        self.assertEqual(indoor["temp_below_35"], 0.0)
        self.assertEqual(indoor["wind_x_pass_rate"], 0.0)

        dome = engine.build_matchup_features(
            "MIN", "GB", 2024, 10,
            game_meta={**meta, "roof": "dome", "temp": 10.0, "wind": 40.0},
        )
        self.assertEqual(dome["is_dome"], 1.0)
        self.assertEqual(dome["wind_over_12"], 0.0)
        self.assertEqual(dome["temp_below_35"], 0.0)

        # Explicit indoor=False beats a dome roof and a dome stadium (MIN).
        forced_out = engine.build_matchup_features(
            "MIN", "GB", 2024, 10,
            game_meta={**meta, "roof": "dome", "temp": 10.0, "wind": 22.0},
            weather={"indoor": False, "temp": 10.0, "wind": 22.0},
        )
        self.assertEqual(forced_out["is_dome"], 0.0)
        self.assertEqual(forced_out["wind_mph"], 22.0)
        self.assertEqual(forced_out["wind_over_12"], 10.0)
        self.assertEqual(forced_out["temp_below_35"], 25.0)
        stadium_dome = engine.build_matchup_features(
            "MIN", "GB", 2024, 10,
            weather={"indoor": False, "temp": 40.0, "wind": 15.0},
        )
        self.assertEqual(stadium_dome["is_dome"], 0.0)
        self.assertEqual(stadium_dome["wind_mph"], 15.0)

        outdoor = engine.build_matchup_features(
            "GB", "CHI", 2024, 10,
            game_meta={**meta, "roof": "outdoors"},
            weather={"indoor": False, "temp": 10.0, "wind": 20.0},
        )
        self.assertEqual(outdoor["is_dome"], 0.0)
        self.assertEqual(outdoor["wind_mph"], 20.0)
        self.assertEqual(outdoor["wind_over_12"], 8.0)
        self.assertEqual(outdoor["temp_below_35"], 25.0)
        self.assertAlmostEqual(outdoor["wind_x_pass_rate"], 8.0 * outdoor["combined_pass_rate_ewma"], places=9)
        self.assertAlmostEqual(outdoor["expected_total_srs"], 44.0, places=6)
        self.assertTrue(all(np.isfinite(outdoor[name]) for name in NFL_ALL_FEATURES))


class RealDBSmokeTests(unittest.TestCase):
    def test_real_db_smoke_and_parity(self):
        path = config.NFL_DATABASE_PATH
        if not os.path.exists(path):
            self.skipTest("nfl_model.db is not present")
        started = time.perf_counter()
        X, y_win, y_margin, y_total, meta = build_nfl_training_dataset(path)
        elapsed = time.perf_counter() - started

        print(
            f"\nNFL feature store: rows={len(X)} cols={X.shape[1]} "
            f"seasons={int(meta['season'].min())}-{int(meta['season'].max())} "
            f"build_s={elapsed:.2f}"
        )
        summary_cols = [
            "qb_adj_elo_diff", "net_epa_srs_diff", "net_pts_srs_diff",
            "expected_total_srs", "turnover_luck_diff", "pythag_luck_diff",
            "wind_mph", "non_qb_injury_diff",
        ]
        print(X[summary_cols].describe().T[["mean", "std", "min", "max"]].to_string())
        elo_corr = float(np.corrcoef(X["qb_adj_elo_diff"], meta["result"])[0, 1])
        srs_corr = float(np.corrcoef(X["net_epa_srs_diff"], meta["result"])[0, 1])
        pts_corr = float(np.corrcoef(X["net_pts_srs_diff"], meta["result"])[0, 1])
        print(
            f"corr(result, qb_adj_elo_diff)={elo_corr:.3f} "
            f"corr(result, net_epa_srs_diff)={srs_corr:.3f} "
            f"corr(result, net_pts_srs_diff)={pts_corr:.3f}"
        )
        print(
            f"elo home mean={meta['home_elo'].mean():.1f} std={meta['home_elo'].std():.1f} "
            f"away mean={meta['away_elo'].mean():.1f} "
            f"ties={int(meta['is_tie'].sum())}"
        )

        self.assertLess(elapsed, 15.0)
        self.assertGreaterEqual(len(X), 1850)
        self.assertLessEqual(len(X), 1950)
        self.assertEqual(len(X), len(meta))
        self.assertEqual(list(X.columns), NFL_ALL_FEATURES)
        self.assertFalse(np.isnan(X.to_numpy()).any())
        self.assertFalse(np.isinf(X.to_numpy()).any())
        self.assertGreater(elo_corr, 0.15)
        self.assertGreater(srs_corr, 0.10)
        self.assertGreater(pts_corr, 0.15)
        self.assertEqual(int(meta["is_tie"].sum()), int(pd.isna(y_win).sum()))
        self.assertTrue((meta.loc[meta["is_tie"] == 1, "result"] == 0).all())
        indoor = X["is_dome"] == 1.0
        self.assertGreater(int(indoor.sum()), 100)
        self.assertTrue((X.loc[indoor, "wind_mph"] == 0.0).all())
        self.assertTrue((X.loc[indoor, "wind_over_12"] == 0.0).all())
        self.assertTrue((X.loc[indoor, "temp_below_35"] == 0.0).all())
        np.testing.assert_allclose(y_margin.to_numpy(), meta["result"].to_numpy(dtype=float))
        np.testing.assert_allclose(y_total.to_numpy(), meta["total"].to_numpy(dtype=float))
        np.testing.assert_allclose(meta["elo_expected_margin"], X["qb_adj_elo_diff"] / 25.0, atol=1e-9)

        # Week 1 crosses the offseason Elo revert. A mid-season week does not.
        for season, week in ((2021, 1), (2024, 8)):
            sample = meta[(meta["season"] == season) & (meta["week"] == week)].iloc[0]
            trained = X.loc[sample.name]
            engine = NFLFeatureEngine().fit_from_db(
                path, through_season=season, through_week=week - 1,
            )
            served = engine.build_matchup_features(
                sample["home_team"], sample["away_team"], season, week,
            )
            for name in NFL_ALL_FEATURES:
                self.assertAlmostEqual(
                    float(trained[name]), float(served[name]), delta=1e-9,
                    msg=f"{season} W{week} {sample['game_id']} {name}",
                )


class InjurySchemaTests(unittest.TestCase):
    def test_espn_player_and_espn_id_dedup_and_ir_pup_are_weightless(self):
        ir_only = _injury_load([
            {"player": "Star WR", "espn_id": "10", "position": "WR", "status": "Injured Reserve"},
            {"player": "Rookie CB", "espn_id": "11", "position": "CB", "status": "PUP"},
            {"espn_id": "12", "player": "Blindside", "position": "LT", "status": "IR"},
        ])
        self.assertEqual(ir_only, 0.0)

        counted = _injury_load([
            {"player": "Chris Jones", "espn_id": "1", "position": "DT", "status": "Out"},
            {"player": "Chris Jones", "espn_id": "1", "position": "DT", "report_status": "Out"},
            {"espn_id": "999", "position": "EDGE", "status": "Out"},
            {"espn_id": "999", "position": "EDGE", "status": "Out"},
            {"player": "IR WR", "position": "WR", "status": "Injured Reserve"},
            {"player": "PUP CB", "position": "CB", "status": "PUP"},
        ])
        # DT 0.40 once + EDGE 0.70 once. IR/PUP add nothing; duplicates are not doubled.
        self.assertAlmostEqual(counted, 0.40 + 0.70, places=9)


class TieEloTests(unittest.TestCase):
    def test_tie_moves_elo_by_half_a_win(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        db_path = os.path.join(tmp.name, "nfl.db")
        game = _game(2024, 1, "KC", "BUF", 20, 20, home_qb_name="Patrick Mahomes", away_qb_name="Josh Allen")
        nfl_db.upsert_games([game], db_path=db_path)
        engine = NFLFeatureEngine().fit_from_db(db_path, through_season=2024, through_week=1)
        expected = _elo_win_prob(ELO_HFA)
        delta = ELO_K * (0.5 - expected)
        self.assertLess(delta, 0.0)
        self.assertAlmostEqual(engine.elo["KC"] - ELO_INIT, delta, places=9)
        self.assertAlmostEqual(engine.elo["BUF"] - ELO_INIT, -delta, places=9)
        self.assertLess(engine.elo["KC"], ELO_INIT)
        self.assertGreater(engine.elo["BUF"], ELO_INIT)


class LiveQuarterbackFallbackTests(unittest.TestCase):
    def _build(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        db_path = os.path.join(tmp.name, "nfl.db")
        games, stats, qbs = [], [], []
        for week in range(1, 9):
            game = _game(
                2023, week, "KC", "BUF", 27, 17,
                home_qb_id=ELITE_QB, away_qb_id=AVG_QB,
                home_qb_name="Patrick Mahomes", away_qb_name="Josh Allen",
            )
            games.append(game)
            stats.append(_team_stat(game, "KC", True, 0.22))
            stats.append(_team_stat(game, "BUF", False, 0.02))
            qbs.append(_qb_stat(game, "KC", ELITE_QB, 0.28, dropbacks=40))
            qbs[-1]["player_name"] = "Patrick Mahomes"
            qbs.append(_qb_stat(game, "BUF", AVG_QB, 0.02, dropbacks=40))
            qbs[-1]["player_name"] = "Josh Allen"
        nfl_db.upsert_games(games, db_path=db_path)
        nfl_db.upsert_team_week_stats(stats, db_path=db_path)
        nfl_db.upsert_qb_week_stats(qbs, db_path=db_path)
        return db_path

    def test_live_out_or_ir_uses_replacement_and_training_stays_exact(self):
        db_path = self._build()
        X, _w, _m, _t, meta = build_nfl_training_dataset(db_path, start_season=2023)
        sample = meta[meta["week"] == 6].iloc[0]
        trained = X.loc[sample.name]
        hist = NFLFeatureEngine().fit_from_db(db_path, through_season=2023, through_week=5)
        served = hist.build_matchup_features("KC", "BUF", 2023, 6)
        for name in NFL_ALL_FEATURES:
            delta = float(trained[name]) - float(served[name])
            self.assertEqual(f"{delta:.2e}", "0.00e+00", name)
        self.assertEqual(f"{float(served['non_qb_injury_diff']):.2e}", "0.00e+00")
        self.assertEqual(f"{float(trained['non_qb_injury_diff']):.2e}", "0.00e+00")

        engine = NFLFeatureEngine().fit_from_db(db_path, through_season=2023, through_week=8)
        meta_game = {
            "roof": "outdoors", "temp": 60, "wind": 5, "location": "Home",
            "home_rest": 7, "away_rest": 7, "gametime": "16:25", "game_type": "REG",
        }
        skill = [
            {"player": "Chris Jones", "espn_id": "1", "position": "DT", "status": "Out"},
            {"player": "Chris Jones", "espn_id": "1", "position": "DT", "status": "Out"},
            {"player": "Hollywood Brown", "position": "WR", "status": "Injured Reserve"},
            {"player": "PUP Rookie", "espn_id": "pup-1", "position": "CB", "status": "PUP"},
        ]
        healthy = engine.build_matchup_features(
            "KC", "BUF", 2023, 9, game_meta=meta_game, injuries_by_team={"KC": skill},
        )
        self.assertFalse(healthy["home_qb_starter_out_fallback"])
        self.assertAlmostEqual(healthy["non_qb_injury_diff"], 0.40, places=9)
        self.assertAlmostEqual(healthy["combined_non_qb_injury"], 0.40, places=9)

        baseline = engine.qb_baseline["KC"]
        replacement = max(-ELO_QB_CLIP, min(ELO_QB_CLIP, (QB_REPLACEMENT - baseline) * ELO_QB_SCALE))
        self.assertLess(replacement, healthy["home_qb_adj_elo"] - 20.0)

        for status in ("Out", "Doubtful", "Injured Reserve"):
            injuries = {"KC": skill + [{
                "player": "Patrick Mahomes", "espn_id": "3139477", "position": "QB",
                "is_qb": True, "status": status,
            }]}
            fallen = engine.build_matchup_features(
                "KC", "BUF", 2023, 9, game_meta=meta_game, injuries_by_team=injuries,
            )
            self.assertTrue(fallen["home_qb_starter_out_fallback"], status)
            self.assertEqual(fallen["home_assumed_starter_injury_status"], status)
            self.assertAlmostEqual(fallen["home_qb_adj_elo"], replacement, places=8)
            self.assertLess(fallen["qb_adj_elo_diff"], healthy["qb_adj_elo_diff"] - 20.0)
            self.assertAlmostEqual(fallen["non_qb_injury_diff"], 0.40, places=9)
            overridden = engine.build_matchup_features(
                "KC", "BUF", 2023, 9, game_meta=meta_game, injuries_by_team=injuries,
                home_qb_id=ELITE_QB,
            )
            self.assertFalse(overridden["home_qb_starter_out_fallback"], status)
            self.assertAlmostEqual(overridden["home_qb_adj_elo"], healthy["home_qb_adj_elo"], places=8)

    def test_prepopulated_scheduled_row_falls_back_unless_qb_id_is_explicit(self):
        db_path = self._build()
        future = _game(
            2023, 9, "KC", "BUF", None, None,
            home_qb_id=ELITE_QB, away_qb_id=AVG_QB,
            home_qb_name="Patrick Mahomes", away_qb_name="Josh Allen",
        )
        nfl_db.upsert_games([future], db_path=db_path)
        engine = NFLFeatureEngine().fit_from_db(db_path, through_season=2023, through_week=8)
        baseline = engine.qb_baseline["KC"]
        replacement = max(-ELO_QB_CLIP, min(ELO_QB_CLIP, (QB_REPLACEMENT - baseline) * ELO_QB_SCALE))
        injuries = {"KC": [{
            "player": "Patrick Mahomes", "espn_id": "3139477", "position": "QB",
            "is_qb": True, "status": "Out",
        }]}
        assumed = engine.build_matchup_features(
            "KC", "BUF", 2023, 9, injuries_by_team=injuries,
        )
        self.assertTrue(assumed["home_qb_starter_out_fallback"])
        self.assertEqual(assumed["home_qb_source"], "game")
        self.assertAlmostEqual(assumed["home_qb_adj_elo"], replacement, places=8)
        self.assertLess(assumed["home_qb_adj_elo"], -20.0)
        explicit = engine.build_matchup_features(
            "KC", "BUF", 2023, 9, injuries_by_team=injuries, home_qb_id=ELITE_QB,
        )
        self.assertFalse(explicit["home_qb_starter_out_fallback"])
        self.assertEqual(explicit["home_qb_source"], "override")
        self.assertGreater(explicit["home_qb_adj_elo"], assumed["home_qb_adj_elo"] + 20.0)


if __name__ == "__main__":
    unittest.main()
