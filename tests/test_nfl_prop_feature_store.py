"""NFL player-prop feature store: leakage, train/serve parity, injuries, weather.

Synthetic tests use a freshly seeded temp DB (via the normal upsert helpers).
The real-DB test builds from ``data/nfl_model.db?mode=ro`` only, verifies
SHA-256 hashes of protected files are unchanged, and checks exact
train/serve parity on >=15 diverse real rows.
"""

import hashlib
import os
import shutil
import sqlite3
import tempfile
import time
import unittest

import numpy as np
import pandas as pd

import config
from model.nfl import database as nfl_db
from model.nfl.espn_props import NFL_PROP_TYPES
from model.nfl.prop_feature_store import (
    ELIGIBILITY_COLUMNS,
    NFL_PROP_FEATURES,
    PROP_ELIGIBILITY_COLUMNS,
    PROP_FEATURE_COLUMNS,
    PROP_TARGET_COLUMNS,
    TARGET_COLUMNS,
    NFLPropFeatureEngine,
    build_nfl_prop_training_dataset,
)

_EXPECTED_FEATURES = [
    "is_qb", "is_rb", "is_wr", "is_te", "is_starting_qb",
    "prior_games", "season_games_played", "same_team_games",
    "weeks_since_last_game", "is_rookie_or_new",
    "offense_pct_ewma3", "offense_pct_ewma8",
    "offense_snaps_ewma3", "offense_snaps_ewma8", "snap_trend",
    "attempts_ewma3", "attempts_ewma8", "completions_ewma5",
    "passing_yards_ewma3", "passing_yards_ewma8", "passing_yards_std8",
    "passing_tds_ewma5", "passing_tds_ewma12",
    "passing_epa_ewma5", "passing_air_yards_ewma5", "yards_per_attempt_ewma8",
    "carries_ewma3", "carries_ewma8", "carry_share_ewma5",
    "rushing_yards_ewma3", "rushing_yards_ewma8", "rushing_yards_std8",
    "rushing_tds_ewma8", "rushing_epa_ewma5", "yards_per_carry_ewma8",
    "targets_ewma3", "targets_ewma8",
    "receptions_ewma3", "receptions_ewma8", "receptions_std8",
    "receiving_yards_ewma3", "receiving_yards_ewma8", "receiving_yards_std8",
    "receiving_tds_ewma8", "target_share_ewma3", "target_share_ewma8",
    "air_yards_share_ewma5", "wopr_ewma5", "catch_rate_ewma8",
    "yards_per_target_ewma8", "receiving_epa_ewma5",
    "anytime_td_rate_ewma8", "anytime_td_rate_career", "anytime_tds_ewma8",
    "total_touches_ewma5", "first_downs_ewma5",
    "ngs_cpoe_ewma5", "ngs_avg_time_to_throw_ewma5", "ngs_aggressiveness_ewma5",
    "ngs_ryoe_ewma5", "ngs_pct_8_defenders_ewma5",
    "ngs_separation_ewma5", "ngs_cushion_ewma5", "ngs_yac_above_exp_ewma5",
    "team_spread", "game_total", "implied_team_total", "implied_opp_total",
    "is_home", "is_divisional", "is_playoff",
    "rest_days", "is_short_week", "is_post_bye",
    "team_plays_ewma5", "team_pass_rate_ewma5", "team_pass_rate_oe_ewma5",
    "team_off_epa_ewma5", "team_off_pass_epa_ewma5", "team_off_rush_epa_ewma5",
    "team_qb_pass_yds_ewma5",
    "opp_def_epa_ewma5", "opp_def_pass_epa_ewma5", "opp_def_rush_epa_ewma5",
    "opp_def_sack_rate_ewma5",
    "opp_allowed_pass_yds_ewma6", "opp_allowed_pass_tds_ewma6",
    "opp_allowed_rush_yds_pos_ewma6", "opp_allowed_rec_yds_pos_ewma6",
    "opp_allowed_rec_pos_ewma6", "opp_allowed_td_pos_ewma6",
    "is_dome", "wind_mph", "wind_above_15", "temp_below_35", "is_precip",
    "player_is_questionable", "teammate_target_share_out",
    "teammate_carry_share_out", "team_prev_qb_out",
]

_TEAM_QB = {"KC": "QB_KC", "BUF": "QB_BUF", "MIA": "QB_MIA", "DEN": "QB_DEN"}


def _player_row(game, team, opponent, pid, name, position, **stats):
    row = {
        "game_id": game["game_id"], "season": game["season"], "week": game["week"],
        "season_type": "REG", "player_id": pid, "player_name": name,
        "player_display_name": name, "position": position, "position_group": position,
        "team": team, "opponent": opponent, "espn_id": f"espn-{pid}",
        "completions": 0, "attempts": 0, "passing_yards": 0.0, "passing_tds": 0,
        "interceptions": 0, "sacks_suffered": 0, "passing_air_yards": 0.0,
        "passing_epa": 0.0, "carries": 0, "rushing_yards": 0.0, "rushing_tds": 0,
        "rushing_fumbles_lost": 0, "rushing_first_downs": 0, "rushing_epa": 0.0,
        "targets": 0, "receptions": 0, "receiving_yards": 0.0, "receiving_tds": 0,
        "receiving_fumbles_lost": 0, "receiving_air_yards": 0.0,
        "receiving_first_downs": 0, "receiving_epa": 0.0,
        "target_share": 0.0, "air_yards_share": 0.0, "wopr": 0.0,
        "anytime_tds": 0, "special_teams_tds": 0,
        "offense_snaps": 0.0, "offense_pct": 0.0, "st_snaps": 0.0, "st_pct": 0.0,
    }
    row.update(stats)
    return row


def _team_players(game, team, opponent):
    week = game["week"]
    rows = [
        _player_row(game, team, opponent, f"QB_{team}", f"{team} Quarterback", "QB",
                    attempts=35, completions=24, passing_yards=280.0, passing_tds=2,
                    passing_air_yards=300.0, passing_epa=4.0,
                    carries=4, rushing_yards=20.0, rushing_epa=0.2,
                    offense_pct=0.99, offense_snaps=69.0,
                    ngs_cpoe=1.5, ngs_avg_time_to_throw=2.6, ngs_aggressiveness=14.0),
    ]
    # Backup QB: no attempts in week 1, then a full boxscore line from week 2.
    # His week-2 eligibility must still be pre-game (prior attempts == 0).
    if week == 1:
        rows.append(_player_row(game, team, opponent, f"QB2_{team}", f"{team} Backup", "QB",
                                offense_pct=0.05, offense_snaps=3.0))
    else:
        rows.append(_player_row(game, team, opponent, f"QB2_{team}", f"{team} Backup", "QB",
                                attempts=35, completions=24, passing_yards=280.0, passing_tds=2,
                                passing_air_yards=300.0, passing_epa=4.0,
                                carries=2, rushing_yards=8.0,
                                offense_pct=0.9, offense_snaps=60.0))
    rows += [
        _player_row(game, team, opponent, f"RB1_{team}", f"{team} Runner One", "RB",
                    carries=15, rushing_yards=70.0, rushing_tds=1, rushing_epa=0.8,
                    rushing_first_downs=4, targets=4, receptions=3, receiving_yards=25.0,
                    receiving_first_downs=1, target_share=0.12, air_yards_share=0.08,
                    wopr=0.25, offense_pct=0.65, offense_snaps=46.0, anytime_tds=1,
                    ngs_rush_yards_over_expected=0.4, ngs_pct_8_defenders=0.25,
                    ngs_avg_separation=2.0, ngs_avg_cushion=4.0, ngs_avg_yac_above_exp=0.0),
        _player_row(game, team, opponent, f"RB2_{team}", f"{team} Runner Two", "RB",
                    carries=3, rushing_yards=12.0, rushing_first_downs=1,
                    targets=1, receptions=1, receiving_yards=8.0,
                    target_share=0.03, air_yards_share=0.02, wopr=0.06,
                    offense_pct=0.25, offense_snaps=18.0),
        _player_row(game, team, opponent, f"WR1_{team}", f"{team} Receiver One", "WR",
                    carries=1, rushing_yards=5.0, targets=9, receptions=6,
                    receiving_yards=80.0, receiving_tds=1, receiving_first_downs=3,
                    target_share=0.28, air_yards_share=0.32, wopr=0.65,
                    offense_pct=0.85, offense_snaps=60.0, anytime_tds=1,
                    ngs_avg_separation=3.1, ngs_avg_cushion=5.8, ngs_avg_yac_above_exp=0.4),
        _player_row(game, team, opponent, f"WR2_{team}", f"{team} Receiver Two", "WR",
                    targets=6, receptions=4, receiving_yards=50.0, receiving_first_downs=2,
                    target_share=0.18, air_yards_share=0.20, wopr=0.41,
                    offense_pct=0.75, offense_snaps=52.0),
        _player_row(game, team, opponent, f"TE1_{team}", f"{team} Tight End", "TE",
                    targets=5, receptions=3, receiving_yards=35.0, receiving_first_downs=1,
                    target_share=0.15, air_yards_share=0.14, wopr=0.32,
                    offense_pct=0.72, offense_snaps=50.0),
    ]
    return rows


def _build_synthetic_db(path):
    games, team_stats, player_stats = [], [], []
    pairs = [("KC", "BUF"), ("MIA", "DEN")]  # home, away (flips on even weeks)
    for week in range(1, 7):
        for home, away in pairs:
            if week % 2 == 0:
                home, away = away, home
            game_id = f"2022_{week:02d}_{away}_{home}"
            extra = {}
            if week == 3 and home == "KC":
                extra = {"home_rest": 14, "away_rest": 4, "roof": "outdoors",
                         "temp": 20.0, "wind": 18.0}
            game = {
                "game_id": game_id, "season": 2022, "week": week, "game_type": "REG",
                "gameday": f"2022-09-{week:02d}", "gametime": "13:00",
                "home_team": home, "away_team": away,
                "home_score": 27, "away_score": 20,
                "home_rest": 7, "away_rest": 7,
                "spread_line": -3.5, "total_line": 47.5,
                "div_game": 0, "roof": "outdoors", "temp": 60.0, "wind": 7.0,
                "location": "Home",
                "home_qb_id": _TEAM_QB[home], "away_qb_id": _TEAM_QB[away],
                "home_qb_name": f"{home} Quarterback", "away_qb_name": f"{away} Quarterback",
            }
            game.update(extra)
            games.append(game)
            for team, opponent, is_home in ((home, away, 1), (away, home, 0)):
                team_stats.append({
                    "game_id": game_id, "season": 2022, "week": week, "team": team,
                    "opponent": opponent, "is_home": is_home, "plays": 68,
                    "off_epa_per_play": 0.12, "def_epa_per_play": -0.05,
                    "off_pass_epa": 0.18, "def_pass_epa": -0.08,
                    "off_rush_epa": 0.02, "def_rush_epa": 0.0,
                    "off_sack_rate": 0.05, "def_sack_rate": 0.07,
                    "pass_rate": 0.62, "points_scored": 27 if is_home else 20,
                    "points_allowed": 20 if is_home else 27,
                })
                player_stats.extend(_team_players(game, team, opponent))
    nfl_db.upsert_games(games, db_path=path)
    nfl_db.upsert_team_week_stats(team_stats, db_path=path)
    nfl_db.upsert_player_week_stats(player_stats, db_path=path)
    nfl_db.upsert_injuries([
        {"season": 2022, "week": 4, "team": "KC", "player_id": "WR1_KC",
         "player_name": "KC Receiver One", "position": "WR", "report_status": "Out"},
    ], db_path=path)


def _sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


class FeatureListTests(unittest.TestCase):
    def test_feature_lists_and_maps(self):
        self.assertEqual(NFL_PROP_FEATURES, _EXPECTED_FEATURES)
        self.assertEqual(len(NFL_PROP_FEATURES), len(set(NFL_PROP_FEATURES)))
        self.assertGreaterEqual(len(NFL_PROP_FEATURES), 48)
        self.assertEqual(set(PROP_FEATURE_COLUMNS.keys()), set(NFL_PROP_TYPES))
        context = {"team_spread", "game_total", "implied_team_total", "is_dome",
                   "wind_mph", "opp_def_epa_ewma5", "opp_allowed_rush_yds_pos_ewma6",
                   "is_divisional", "is_playoff", "rest_days",
                   "teammate_target_share_out"}
        for prop_type, cols in PROP_FEATURE_COLUMNS.items():
            self.assertTrue(set(cols) <= set(NFL_PROP_FEATURES), prop_type)
            self.assertTrue(context <= set(cols), prop_type)
            self.assertTrue(len(cols) >= 30, prop_type)
        self.assertEqual(PROP_TARGET_COLUMNS, {
            "Passing Yards": "y_passing_yards", "Rushing Yards": "y_rushing_yards",
            "Receiving Yards": "y_receiving_yards", "Receptions": "y_receptions",
            "Anytime TD": "y_anytime_td", "Passing TDs": "y_passing_tds",
        })
        self.assertEqual(PROP_ELIGIBILITY_COLUMNS, {
            "Passing Yards": "elig_passing", "Rushing Yards": "elig_rushing",
            "Receiving Yards": "elig_receiving", "Receptions": "elig_receiving",
            "Anytime TD": "elig_anytime_td", "Passing TDs": "elig_passing",
        })
        for col in TARGET_COLUMNS:
            self.assertTrue(col.startswith("y_"))
        self.assertIn("y_anytime_td_count", TARGET_COLUMNS)
        self.assertEqual(set(ELIGIBILITY_COLUMNS),
                         {"elig_passing", "elig_rushing", "elig_receiving", "elig_anytime_td"})


class SyntheticStoreTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.db_path = os.path.join(self.tmp.name, "nfl.db")
        _build_synthetic_db(self.db_path)

    def _rows_by_key(self, df, week=None):
        sub = df if week is None else df[df["week"] == week]
        return {(r["game_id"], r["player_id"]): r for _i, r in sub.iterrows()}

    def test_zero_leakage_mutating_target_and_future_weeks(self):
        df0 = build_nfl_prop_training_dataset(self.db_path, min_season=2022)
        self.assertTrue(np.isfinite(df0[NFL_PROP_FEATURES].to_numpy()).all())
        target0 = self._rows_by_key(df0, week=4)
        week3_0 = self._rows_by_key(df0, week=3)
        week6_0 = df0[df0["week"] == 6].sort_values(["game_id", "player_id"])

        conn = sqlite3.connect(self.db_path)
        conn.execute(
            """UPDATE nfl_player_week_stats
               SET attempts = attempts + 99, passing_yards = passing_yards + 500,
                   passing_tds = passing_tds + 5, carries = carries + 20,
                   rushing_yards = rushing_yards + 300, targets = targets + 20,
                   receptions = receptions + 10, receiving_yards = receiving_yards + 400,
                   anytime_tds = 3
               WHERE season = 2022 AND week >= 4"""
        )
        conn.execute(
            """UPDATE nfl_team_week_stats
               SET plays = plays + 50, pass_rate = 0.99,
                   off_epa_per_play = off_epa_per_play + 0.75,
                   def_epa_per_play = def_epa_per_play + 0.40,
                   off_pass_epa = off_pass_epa + 0.80, def_sack_rate = 0.50
               WHERE season = 2022 AND week >= 4"""
        )
        conn.commit()
        conn.close()

        df1 = build_nfl_prop_training_dataset(self.db_path, min_season=2022)
        target1 = self._rows_by_key(df1, week=4)
        self.assertEqual(set(target0), set(target1))
        max_diff = 0.0
        for key, row0 in target0.items():
            row1 = target1[key]
            diff = np.max(np.abs(
                row0[NFL_PROP_FEATURES].to_numpy(dtype=float)
                - row1[NFL_PROP_FEATURES].to_numpy(dtype=float)
            ))
            max_diff = max(max_diff, float(diff))
        self.assertEqual(max_diff, 0.0)
        # Sanity: the mutation really did move later weeks (state updates).
        week6_1 = df1[df1["week"] == 6].sort_values(["game_id", "player_id"])
        self.assertGreater(
            float(np.max(np.abs(
                week6_0[NFL_PROP_FEATURES].to_numpy(dtype=float)
                - week6_1[NFL_PROP_FEATURES].to_numpy(dtype=float)
            ))), 0.0)
        # Week 3 (strictly before the mutation window) is also untouched.
        week3_1 = self._rows_by_key(df1, week=3)
        for key, row0 in week3_0.items():
            np.testing.assert_array_equal(
                row0[NFL_PROP_FEATURES].to_numpy(dtype=float),
                week3_1[key][NFL_PROP_FEATURES].to_numpy(dtype=float),
            )

    def test_eligibility_is_strictly_pregame(self):
        df = build_nfl_prop_training_dataset(self.db_path, min_season=2022)

        def row(week, pid):
            sel = df[(df["week"] == week) & (df["player_id"] == pid)]
            self.assertEqual(len(sel), 1, (week, pid))
            return sel.iloc[0]

        # Week 1 rookies: starter QB eligible passing; rookie RB eligible
        # rushing (prior_games == 0 clause); rookie WR/TE eligible receiving.
        self.assertEqual(row(1, "QB_KC")["elig_passing"], 1)
        self.assertEqual(row(1, "RB1_KC")["elig_rushing"], 1)
        self.assertEqual(row(1, "WR1_KC")["elig_receiving"], 1)
        self.assertEqual(row(1, "TE1_KC")["elig_receiving"], 1)
        self.assertEqual(row(1, "RB1_KC")["elig_receiving"], 0)  # rookie RB clause is rushing-only
        # Backup QB: week-1 attempts are 0, week-2 boxscore attempts are 35,
        # but week-2 eligibility uses only pre-game state (0 prior attempts).
        self.assertEqual(row(1, "QB2_KC")["elig_passing"], 0)
        self.assertEqual(row(2, "QB2_KC")["elig_passing"], 0)
        # The week-2 attempts enter prior state only after week 2; with an
        # EWMA8 over [0, 35] the raw value is 7.8 (< 10) in week 3 and
        # crosses the threshold in week 4.
        self.assertEqual(row(3, "QB2_KC")["elig_passing"], 0)
        self.assertEqual(row(4, "QB2_KC")["elig_passing"], 1)
        # Targets derived from the row must match eligibility accounting.
        self.assertTrue(((df["elig_passing"] == 1) | (df["elig_rushing"] == 1)
                         | (df["elig_receiving"] == 1) == (df["elig_anytime_td"] == 1)).all())
        self.assertTrue(np.isfinite(df[NFL_PROP_FEATURES].to_numpy()).all())

    def test_train_serve_parity_synthetic(self):
        df = build_nfl_prop_training_dataset(self.db_path, min_season=2022)
        picks = [
            (1, "QB_KC"), (2, "WR1_BUF"), (3, "RB1_BUF"),
            (4, "WR2_KC"), (5, "TE1_MIA"), (6, "QB_DEN"),
        ]
        engines = {}
        max_diff = 0.0
        for week, pid in picks:
            sel = df[(df["week"] == week) & (df["player_id"] == pid)]
            self.assertEqual(len(sel), 1, (week, pid))
            row = sel.iloc[0]
            if week not in engines:
                engines[week] = NFLPropFeatureEngine().fit_from_db(
                    self.db_path, through_season=2022, through_week=week)
            served = engines[week].build_player_prop_features(
                row["player_id"], row["team"], row["opponent"],
                row.to_dict(), position=row["position"])
            for name in NFL_PROP_FEATURES:
                max_diff = max(max_diff, abs(float(row[name]) - float(served[name])))
        self.assertLess(max_diff, 1e-12)
        # Minimal meta (stored-game lookup) also matches training exactly,
        # including the historical week-4 injury redistribution.
        row = df[(df["week"] == 4) & (df["player_id"] == "WR2_KC")].iloc[0]
        self.assertGreater(float(row["teammate_target_share_out"]), 0.20)
        engine = engines[4]
        served = engine.build_player_prop_features(
            row["player_id"], row["team"], row["opponent"],
            {"season": int(row["season"]), "week": int(row["week"]),
             "home_team": row["home_team"], "away_team": row["away_team"]},
            position=row["position"])
        for name in NFL_PROP_FEATURES:
            self.assertAlmostEqual(float(row[name]), float(served[name]), delta=1e-12, msg=name)


class TeammateInjuryTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.db_path = os.path.join(self.tmp.name, "nfl.db")
        _build_synthetic_db(self.db_path)
        # State through week 5 prices week 6.
        self.engine = NFLPropFeatureEngine().fit_from_db(
            self.db_path, through_season=2022, through_week=6)
        self.meta = {
            "season": 2022, "week": 6, "home_team": "KC", "away_team": "BUF",
            "spread_line": -4.0, "total_line": 48.0, "roof": "outdoors",
            "temp": 60.0, "wind": 5.0, "home_rest": 7, "away_rest": 7,
            "game_type": "REG", "div_game": 0,
            "home_qb_id": "QB_KC", "away_qb_id": "QB_BUF",
        }

    def _build(self, pid, position, injuries, meta=None):
        return self.engine.build_player_prop_features(
            pid, "KC", "BUF", dict(meta or self.meta),
            position=position, injuries_override=injuries)

    def test_wr1_out_boosts_wr2_and_excludes_self(self):
        injuries = {"KC": [{"player_id": "WR1_KC", "player_name": "KC Receiver One",
                             "position": "WR", "status": "Out"}]}
        wr2 = self._build("WR2_KC", "WR", injuries)
        wr1 = self._build("WR1_KC", "WR", injuries)
        self.assertGreater(wr2["teammate_target_share_out"], 0.20)
        self.assertLess(wr2["teammate_target_share_out"], 0.40)
        self.assertEqual(wr1["teammate_target_share_out"], 0.0)

    def test_name_matching_questionable_and_carry_share(self):
        injuries = {"KC": [
            {"player_name": "KC Receiver One", "position": "WR", "status": "Out"},
            {"player_id": "RB1_KC", "position": "RB", "status": "Out"},
            {"player_id": "WR2_KC", "position": "WR", "status": "Questionable"},
        ]}
        wr2 = self._build("WR2_KC", "WR", injuries)
        self.assertGreater(wr2["teammate_target_share_out"], 0.20)  # matched by name
        self.assertEqual(wr2["player_is_questionable"], 1.0)
        rb2 = self._build("RB2_KC", "RB", injuries)
        self.assertGreater(rb2["teammate_carry_share_out"], 0.30)
        rb1 = self._build("RB1_KC", "RB", injuries)
        self.assertEqual(rb1["teammate_carry_share_out"], 0.0)  # own share excluded
        self.assertEqual(rb1["player_is_questionable"], 0.0)

    def test_dataframe_override_is_filtered_by_team(self):
        rows = [
            {"team": "KC", "player_id": "WR1_KC", "position": "WR", "status": "Out"},
            {"team": "BUF", "player_id": "WR1_BUF", "position": "WR", "status": "Out"},
            {"team": "MIA", "player_id": "RB1_MIA", "position": "RB", "status": "Out"},
            {"team": "MIA", "player_id": "QB_KC", "position": "QB", "status": "Out"},
        ]
        frame = pd.DataFrame(rows)
        expected = self._build("WR2_KC", "WR", {"KC": rows[:1]})
        self.assertGreater(expected["teammate_target_share_out"], 0.20)
        self.assertEqual(expected["team_prev_qb_out"], 0.0)
        self.assertEqual(dict(self._build("WR2_KC", "WR", frame)), dict(expected))
        slate = self.engine.build_slate_prop_features(
            [{"game_id": "x", "player_id": "WR2_KC", "position": "WR",
              "team": "KC", "opponent": "BUF"}],
            game_meta_by_id={"x": self.meta}, injuries_by_team=frame)
        for name in ("teammate_target_share_out", "teammate_carry_share_out", "team_prev_qb_out"):
            self.assertEqual(slate.iloc[0][name], expected[name])
        # A frame without a team column, or with a blank team, still applies as given.
        for own in (frame.iloc[:1].drop(columns="team"), frame.iloc[:1].assign(team=np.nan)):
            self.assertEqual(dict(self._build("WR2_KC", "WR", own)), dict(expected))
        self.assertEqual(dict(self._build("WR2_KC", "WR", frame.iloc[:0])),
                         dict(self._build("WR2_KC", "WR", {"KC": []})))

    def test_team_prev_qb_out(self):
        injuries = {"KC": [{"player_id": "QB_KC", "position": "QB", "status": "Out"}]}
        same_qb = self._build("WR2_KC", "WR", injuries)
        self.assertEqual(same_qb["team_prev_qb_out"], 1.0)
        backup_meta = dict(self.meta, home_qb_id="QB2_KC")
        replaced = self._build("WR2_KC", "WR", injuries, meta=backup_meta)
        self.assertEqual(replaced["team_prev_qb_out"], 1.0)
        replaced_only = self._build("WR2_KC", "WR", None, meta=backup_meta)
        self.assertEqual(replaced_only["team_prev_qb_out"], 1.0)
        healthy = self._build("WR2_KC", "WR", {"KC": []})
        self.assertEqual(healthy["team_prev_qb_out"], 0.0)


class WeatherTests(unittest.TestCase):
    def setUp(self):
        self.engine = NFLPropFeatureEngine()
        self.meta = {
            "season": 2026, "week": 10, "home_team": "KC", "away_team": "BUF",
            "spread_line": -3.0, "total_line": 47.0, "roof": "outdoors",
            "temp": -5.0, "wind": 30.0, "home_rest": 7, "away_rest": 7,
            "game_type": "REG", "home_qb_id": "QB_KC", "away_qb_id": "QB_BUF",
        }

    def _build(self, meta=None, weather=None, team="KC", opponent="BUF"):
        return self.engine.build_player_prop_features(
            "WR1_KC", team, opponent, dict(meta or self.meta),
            position="WR", weather_override=weather)

    def test_dome_normalization(self):
        outdoor = self._build()
        self.assertEqual(outdoor["is_dome"], 0.0)
        self.assertEqual(outdoor["wind_mph"], 30.0)
        self.assertEqual(outdoor["wind_above_15"], 15.0)
        self.assertEqual(outdoor["temp_below_35"], 40.0)

        indoor = self._build(weather={"indoor": True, "wind": 40.0, "temp": -10.0,
                                      "is_precip": 1.0})
        self.assertEqual(indoor["is_dome"], 1.0)
        self.assertEqual(indoor["wind_mph"], 0.0)
        self.assertEqual(indoor["wind_above_15"], 0.0)
        self.assertEqual(indoor["temp_below_35"], 0.0)
        self.assertEqual(indoor["is_precip"], 0.0)

        closed = self._build(meta=dict(self.meta, roof="closed", temp=0.0, wind=25.0))
        self.assertEqual(closed["is_dome"], 1.0)
        self.assertEqual(closed["wind_mph"], 0.0)
        self.assertEqual(closed["temp_below_35"], 0.0)
        self.assertEqual(closed["is_precip"], 0.0)

        # Explicit indoor=False beats a dome roof in meta.
        forced_out = self._build(meta=dict(self.meta, roof="dome"),
                                 weather={"indoor": False})
        self.assertEqual(forced_out["is_dome"], 0.0)
        self.assertEqual(forced_out["wind_mph"], 30.0)

        # Stadium fallback: MIN is a dome stadium with no roof field.
        stadium_dome = self._build(
            meta={"season": 2026, "week": 10, "home_team": "MIN", "away_team": "KC",
                  "temp": 0.0, "wind": 20.0},
            team="KC", opponent="MIN")
        self.assertEqual(stadium_dome["is_dome"], 1.0)
        self.assertEqual(stadium_dome["wind_mph"], 0.0)


class ColdStartSlateTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.db_path = os.path.join(self.tmp.name, "nfl.db")
        _build_synthetic_db(self.db_path)
        self.engine = NFLPropFeatureEngine().fit_from_db(
            self.db_path, through_season=2022, through_week=6)

    def test_unknown_rookie_is_finite_position_prior(self):
        feats = self.engine.build_player_prop_features(
            "00-BRANDNEW", "KC", "BUF",
            {"season": 2022, "week": 6, "home_team": "KC", "away_team": "BUF",
             "spread_line": -4.0, "total_line": 48.0, "roof": "outdoors",
             "temp": 60.0, "wind": 5.0, "home_rest": 7, "away_rest": 7,
             "game_type": "REG", "home_qb_id": "QB_KC", "away_qb_id": "QB_BUF"},
            position="WR")
        self.assertEqual(list(feats.keys()), NFL_PROP_FEATURES)
        self.assertTrue(all(isinstance(v, float) and np.isfinite(v) for v in feats.values()))
        self.assertEqual(feats["prior_games"], 0.0)
        self.assertEqual(feats["is_rookie_or_new"], 1.0)
        self.assertEqual(feats["is_wr"], 1.0)
        self.assertEqual(feats["weeks_since_last_game"], 0.0)

    def test_slate_smoke_and_eligibility(self):
        meta_g1 = {"season": 2022, "week": 6, "home_team": "KC", "away_team": "BUF",
                   "spread_line": -4.0, "total_line": 48.0, "roof": "outdoors",
                   "temp": 60.0, "wind": 5.0, "home_rest": 7, "away_rest": 7,
                   "game_type": "REG", "home_qb_id": "00-NEWQB", "away_qb_id": "QB_BUF"}
        meta_g2 = dict(meta_g1, home_qb_id="QB_KC", wind=22.0, temp=10.0)
        props = pd.DataFrame([
            {"game_id": "G1", "player_id": "00-NEWWR", "player_name": "New Wideout",
             "team": "KC", "opponent": "BUF", "position": "WR", "prop_type": "Receiving Yards", "line": 50.5},
            {"game_id": "G1", "player_id": "00-NEWRB", "player_name": "New Runner",
             "team": "KC", "opponent": "BUF", "position": "RB", "prop_type": "Rushing Yards", "line": 40.5},
            {"game_id": "G1", "player_id": "00-NEWQB", "player_name": "New Arm",
             "team": "KC", "opponent": "BUF", "position": "QB", "prop_type": "Passing Yards", "line": 250.5},
            {"game_id": "G2", "player_id": "00-BACKUPQB", "player_name": "Backup Arm",
             "team": "KC", "opponent": "BUF", "position": "QB", "prop_type": "Passing Yards", "line": 200.5},
            {"game_id": "G2", "player_id": "WR2_KC", "player_name": "KC Receiver Two",
             "team": "KC", "opponent": "BUF", "position": "WR", "prop_type": "Receptions", "line": 4.5},
            {"game_id": "G2", "player_id": "00-MYSTERY", "player_name": None,
             "team": "BUF", "opponent": "KC", "position": "TE", "prop_type": "Anytime TD", "line": 0.5},
        ])
        started = time.perf_counter()
        out = self.engine.build_slate_prop_features(
            props,
            {"G1": meta_g1, "G2": meta_g2},
            injuries_by_team={"KC": [{"player_id": "WR1_KC", "position": "WR", "status": "Out"}]},
            weather_by_game={"G1": {"indoor": True, "wind": 35.0, "temp": -5.0}},
        )
        elapsed = time.perf_counter() - started
        self.assertLess(elapsed, 5.0)
        self.assertEqual(len(out), len(props))
        for name in NFL_PROP_FEATURES:
            self.assertIn(name, out.columns)
            self.assertTrue(np.isfinite(out[name].to_numpy(dtype=float)).all(), name)
        self.assertFalse(out[NFL_PROP_FEATURES].isna().any().any())
        # Rookie eligibility (pre-game): WR receiving, RB rushing (not
        # receiving), starting rookie QB passing, non-starter QB not passing.
        self.assertEqual(int(out.loc[0, "elig_receiving"]), 1)
        self.assertEqual(int(out.loc[1, "elig_rushing"]), 1)
        self.assertEqual(int(out.loc[1, "elig_receiving"]), 0)
        self.assertEqual(int(out.loc[2, "elig_passing"]), 1)
        self.assertEqual(int(out.loc[3, "elig_passing"]), 0)
        self.assertEqual(int(out.loc[5, "elig_receiving"]), 1)  # rookie TE
        # Indoor weather applied per-game; G2 stays windy/outdoor.
        self.assertEqual(float(out.loc[0, "is_dome"]), 1.0)
        self.assertEqual(float(out.loc[0, "wind_mph"]), 0.0)
        self.assertEqual(float(out.loc[3, "is_dome"]), 0.0)
        self.assertGreater(float(out.loc[3, "wind_above_15"]), 0.0)
        # Known WR2 inherits WR1-out redistribution through the slate path.
        self.assertGreater(float(out.loc[4, "teammate_target_share_out"]), 0.20)

    def test_slate_empty(self):
        out = self.engine.build_slate_prop_features(
            pd.DataFrame(columns=["game_id", "player_id"]), {})
        self.assertEqual(len(out), 0)
        for name in NFL_PROP_FEATURES:
            self.assertIn(name, out.columns)


class RealDBTests(unittest.TestCase):
    def test_real_db_build_summary_parity_and_hashes(self):
        path = config.NFL_DATABASE_PATH
        if not os.path.exists(path):
            self.skipTest("nfl_model.db is not present")
        root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        protected = [
            os.path.join(root, p) for p in (
                "data/nfl_model.db", "data/account.json", "data/bet_tracker.json",
                "data/betting_model.db", "data/dashboard_prefs.json",
            )
        ]
        hashes_before = {p: _sha256(p) for p in protected if os.path.exists(p)}

        started = time.perf_counter()
        df = build_nfl_prop_training_dataset(path, min_season=2020)
        elapsed = time.perf_counter() - started

        elig_counts = {pt: int(df[col].sum()) for pt, col in PROP_ELIGIBILITY_COLUMNS.items()}
        print(f"\nNFL prop feature store (real DB): rows={len(df)} "
              f"features={len(NFL_PROP_FEATURES)} runtime_s={elapsed:.2f} "
              f"seasons={int(df['season'].min())}-{int(df['season'].max())}")
        print(f"eligible counts per prop type: {elig_counts}")
        top_by_target = {}
        for prop_type, target in PROP_TARGET_COLUMNS.items():
            elig_col = PROP_ELIGIBILITY_COLUMNS[prop_type]
            sub = df[df[elig_col] == 1]
            corrs = {}
            y = sub[target].to_numpy(dtype=float)
            if len(sub) > 10 and float(np.std(y)) > 0:
                for feat in NFL_PROP_FEATURES:
                    x = sub[feat].to_numpy(dtype=float)
                    if float(np.std(x)) > 0:
                        c = float(np.corrcoef(x, y)[0, 1])
                        if np.isfinite(c):
                            corrs[feat] = c
            top = sorted(corrs.items(), key=lambda kv: -abs(kv[1]))[:3]
            top_by_target[target] = top
            print(f"top correlations with {target} (eligible n={len(sub)}): "
                  + ", ".join(f"{name}={val:+.3f}" for name, val in top))

        self.assertLess(elapsed, 30.0)
        self.assertGreaterEqual(len(df), 35000)
        self.assertEqual(len(df), len(df.dropna(subset=["game_id", "player_id"])))
        self.assertTrue(np.isfinite(df[NFL_PROP_FEATURES].to_numpy()).all())
        self.assertFalse(df[NFL_PROP_FEATURES].isna().any().any())
        self.assertTrue(np.isfinite(df[TARGET_COLUMNS].to_numpy()).all())
        for count in elig_counts.values():
            self.assertGreater(count, 1000)
        for target in ("y_passing_yards", "y_rushing_yards", "y_receiving_yards", "y_receptions"):
            self.assertGreater(abs(top_by_target[target][0][1]), 0.35, target)
        self.assertGreater(abs(top_by_target["y_anytime_td"][0][1]), 0.15)
        self.assertGreater(abs(top_by_target["y_passing_tds"][0][1]), 0.25)
        # Anytime-TD decomposition sanity.
        np.testing.assert_allclose(
            (df["y_anytime_td"] == 1).to_numpy(),
            (df["y_anytime_td_count"] > 0).to_numpy())

        # ---- diverse parity selection (>=15 rows, grouped by cutoff) ----
        selected = []

        def add(mask, label):
            sub = df[mask]
            for _idx, row in sub.iterrows():
                key = (row["game_id"], row["player_id"])
                if key not in {(r["game_id"], r["player_id"]) for r in selected}:
                    selected.append(row)
                    print(f"parity pick [{label}]: {row['season']} W{row['week']} "
                          f"{row['player_id']} {row['position']} {row['team']} vs {row['opponent']} "
                          f"prior_games={row['prior_games']:.0f} dome={row['is_dome']:.0f} "
                          f"wind={row['wind_mph']:.0f} playoff={row['is_playoff']:.0f}")
                    return True
            return False

        w1_2020 = (df["season"] == 2020) & (df["week"] == 1) & (df["prior_games"] == 0)
        for bucket in ("QB", "RB", "WR", "TE"):
            self.assertTrue(add(w1_2020 & (df["position_bucket"] == bucket), "2020W1 rookie"))
        w1_2021 = (df["season"] == 2021) & (df["week"] == 1)
        self.assertTrue(add(w1_2021 & (df["position_bucket"] == "QB"), "2021W1"))
        self.assertTrue(add(w1_2021 & (df["position_bucket"] == "WR"), "2021W1"))
        w8_2024 = (df["season"] == 2024) & (df["week"] == 8)
        for bucket in ("QB", "RB", "WR"):
            self.assertTrue(add(w8_2024 & (df["position_bucket"] == bucket), "2024W8"))
        playoff = (df["season"] == 2023) & (df["week"] == 20) & (df["is_playoff"] == 1)
        for bucket in ("QB", "WR"):
            self.assertTrue(add(playoff & (df["position_bucket"] == bucket), "playoff"))
        dome = (df["season"] == 2023) & (df["week"] == 12) & (df["is_dome"] == 1) & (df["position_bucket"] == "RB")
        if not add(dome, "dome"):
            self.assertTrue(add((df["season"] == 2023) & (df["week"] == 12)
                                  & (df["position_bucket"] == "RB"), "2023W12"))
        windy = (df["wind_mph"] >= 15) & (df["season"] == 2024) & (df["position_bucket"] == "WR")
        self.assertTrue(add(windy, "windy"))
        # Traded player: played for more than one team, row after the move.
        traded_ids = df.groupby("player_id")["team"].nunique()
        traded_ids = traded_ids[traded_ids > 1].index
        traded = (df["player_id"].isin(traded_ids)) & (df["prior_games"] >= 8) \
            & (df["same_team_games"] < df["prior_games"]) & (df["season"] >= 2022)
        traded_sorted = df[traded].sort_values(by=["season", "week"])
        self.assertTrue(add(df.index.isin(traded_sorted.index), "traded"))
        late_te = (df["season"] == 2025) & (df["week"] == 5) & (df["position_bucket"] == "TE")
        self.assertTrue(add(late_te, "2025 TE"))
        self.assertTrue(add((df["season"] == 2025) & (df["week"] == 10)
                              & (df["position_bucket"] == "RB"), "2025W10"))

        self.assertGreaterEqual(len(selected), 15)
        self.assertEqual({r["position_bucket"] for r in selected}, {"QB", "RB", "WR", "TE"})

        by_cutoff = {}
        for row in selected:
            by_cutoff.setdefault((int(row["season"]), int(row["week"])), []).append(row)

        max_diff = 0.0
        checked = 0
        for (season, week), rows in sorted(by_cutoff.items()):
            engine = NFLPropFeatureEngine().fit_from_db(
                path, through_season=season, through_week=week)
            for row in rows:
                served = engine.build_player_prop_features(
                    row["player_id"], row["team"], row["opponent"],
                    row.to_dict(), position=row["position"])
                for name in NFL_PROP_FEATURES:
                    max_diff = max(max_diff, abs(float(row[name]) - float(served[name])))
                checked += 1
        print(f"real-DB parity: rows={checked} fits={len(by_cutoff)} max_abs_diff={max_diff:.3e}")
        self.assertGreaterEqual(checked, 15)
        self.assertLess(max_diff, 1e-12)

        hashes_after = {p: _sha256(p) for p in protected if os.path.exists(p)}
        self.assertEqual(hashes_before, hashes_after)


class AuditRegressionTests(unittest.TestCase):
    """Phase 2 Milestone 2 audit fixes: injury cache, _record_week, name fallback."""

    def test_injury_override_never_cached_inplace_mutation(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        db_path = os.path.join(tmp.name, "nfl.db")
        _build_synthetic_db(db_path)
        engine = NFLPropFeatureEngine().fit_from_db(
            db_path, through_season=2022, through_week=6)
        meta = {
            "season": 2022, "week": 6, "home_team": "KC", "away_team": "BUF",
            "spread_line": -4.0, "total_line": 48.0, "roof": "outdoors",
            "temp": 60.0, "wind": 5.0, "home_rest": 7, "away_rest": 7,
            "game_type": "REG", "home_qb_id": "QB_KC", "away_qb_id": "QB_BUF",
        }

        def build(override):
            return engine.build_player_prop_features(
                "WR2_KC", "KC", "BUF", dict(meta), position="WR",
                injuries_override=override)

        injuries = {"KC": [{"player_id": "WR1_KC", "player_name": "KC Receiver One",
                             "position": "WR", "status": "Out"}]}
        first = build(injuries)
        self.assertGreater(first["teammate_target_share_out"], 0.20)
        # In-place mutation of the SAME override object must not return
        # the stale cached context (same id()).
        injuries["KC"] = []
        second = build(injuries)
        self.assertEqual(second["teammate_target_share_out"], 0.0)
        # Override calls never populate the DB injury cache.
        same_week_cached = [k for k in engine._injury_cache
                            if isinstance(k, tuple) and len(k) == 4]
        self.assertEqual(same_week_cached, [])

    def test_week_without_season_uses_last_recorded_season(self):
        with tempfile.TemporaryDirectory() as tmp:
            db_path = os.path.join(tmp, "synthetic.db")
            _build_synthetic_db(db_path)
            engine = NFLPropFeatureEngine().fit_from_db(db_path)
        self.assertIsNotNone(engine._last_recorded)
        last_season = engine._last_recorded[0]
        full = {"season": last_season, "week": 7, "home_team": "KC", "away_team": "BUF"}
        expected = engine.build_player_prop_features("WR1_KC", "KC", "BUF", full, position="WR")
        for extra in ({}, {"season": None}):
            meta = {"week": 7, "home_team": "KC", "away_team": "BUF", **extra}
            with self.subTest(meta=meta):
                got = engine.build_player_prop_features("WR1_KC", "KC", "BUF", meta, position="WR")
                self.assertEqual(dict(got), dict(expected))
                slate = engine.build_slate_prop_features(
                    [{"game_id": "x", "player_id": "WR1_KC", "position": "WR",
                      "team": "KC", "opponent": "BUF"}], {"x": meta})
                self.assertEqual(slate.iloc[0]["is_home"], 1.0)

    def test_one_sided_game_meta_fills_the_missing_team(self):
        engine = NFLPropFeatureEngine()
        base = {"season": 2025, "week": 5, "total_line": 44.0,
                "home_rest": 10, "away_rest": 6}
        full = dict(base, home_team="KC", away_team="BUF", spread_line=-3.0)
        for team, opponent, team_spread in (("KC", "BUF", -3.0), ("BUF", "KC", 3.0)):
            expected = engine.build_player_prop_features("p", team, opponent, full, position="WR")
            self.assertEqual(expected["is_home"], 1.0 if team == "KC" else 0.0)
            for side in ({"home_team": "KC"}, {"away_team": "BUF"}):
                for spread in ({"spread_line": -3.0}, {"team_spread": team_spread}):
                    meta = dict(base, **side, **spread)
                    with self.subTest(team=team, meta=meta):
                        game = engine._merge_game(team, opponent, meta, None)
                        self.assertEqual((game["home_team"], game["away_team"]), ("KC", "BUF"))
                        got = engine.build_player_prop_features(
                            "p", team, opponent, meta, position="WR")
                        self.assertEqual(dict(got), dict(expected))
        # Only the away side is known and it is the player's own team.
        away = engine.build_player_prop_features(
            "p", "BUF", None, dict(base, away_team="BUF", spread_line=-3.0), position="WR")
        self.assertEqual((away["is_home"], away["team_spread"], away["rest_days"]), (0.0, 3.0, 6.0))

    def test_record_week_filters_incomplete_games(self):
        engine = NFLPropFeatureEngine()
        engine._games_by_id = {
            "g_done": {"game_id": "g_done", "completed": True},
            "g_open": {"game_id": "g_open", "completed": False},
        }
        engine._completed_game_ids = {"g_done"}
        game_done = {"game_id": "g_done", "season": 2022, "week": 1}
        game_open = {"game_id": "g_open", "season": 2022, "week": 1}

        def _row(game, pid):
            row = _player_row(game, "KC", "BUF", pid, f"Player {pid}", "WR",
                              targets=5, receptions=3, receiving_yards=40.0)
            row["_team_norm"] = "KC"
            row["_opponent_norm"] = "BUF"
            row["_bucket"] = "WR"
            row["_position_raw"] = "WR"
            return row

        engine._player_rows_by_week[(2022, 1)] = [_row(game_done, "p_done"), _row(game_open, "p_open")]
        engine._record_week(2022, 1)
        self.assertIn("p_done", engine.players)
        self.assertEqual(engine.players["p_done"]["games"], 1)
        self.assertNotIn("p_open", engine.players)

    def test_name_only_resolution_prefers_team_then_recency(self):
        engine = NFLPropFeatureEngine()
        # Two distinct players share a normalized name.
        engine._register_norm_name("samename", "p_kc")
        engine._register_norm_name("samename", "p_buf")
        engine._register_norm_name("samename", "p_kc")  # deduped
        self.assertEqual(engine._player_by_norm_name["samename"], ["p_kc", "p_buf"])
        self.assertIsInstance(engine._player_by_norm_name["samename"], list)
        engine.players = {
            "p_kc": {"last_team": "KC", "last_season": 2022, "last_week": 3,
                     "last_week_index": 2022 * 30 + 3},
            "p_buf": {"last_team": "BUF", "last_season": 2024, "last_week": 9,
                      "last_week_index": 2024 * 30 + 9},
        }
        # Team match wins even though the BUF player is more recent.
        self.assertEqual(engine._resolve_by_norm_name("samename", team="KC"), "p_kc")
        self.assertEqual(engine._resolve_by_norm_name("samename", team="BUF"), "p_buf")
        # No team match / no team: most recent recorded wins.
        self.assertEqual(engine._resolve_by_norm_name("samename"), "p_buf")
        self.assertEqual(engine._resolve_by_norm_name("samename", team="MIA"), "p_buf")
        # Name-only resolution through the public resolver is team-aware.
        self.assertEqual(
            engine._resolve_player_id(None, "Same Name", None, team="KC"), "p_kc")
        self.assertEqual(
            engine._resolve_player_id(None, "Same Name", None), "p_buf")


if __name__ == "__main__":
    unittest.main()
