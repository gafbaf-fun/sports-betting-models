"""Unit tests for NFL nflverse ingestion. Synthetic frames only; no network."""
import os
import sqlite3
import tempfile
import unittest
from unittest import mock

import pandas as pd

from model.nfl import data_sync
from model.nfl.data_sync import (
    PFRFallbackUnavailableError,
    aggregate_pbp_stats,
    fetch_pfr_fallback_stub,
    ingest_games,
    ingest_injuries,
    ingest_pbp_season,
    sync_nflverse_cache,
)


def _play(**overrides):
    """One scrimmage play with the flags the aggregator expects."""
    base = dict(
        game_id="G", season=2020, week=1, home_team="KC", away_team="BUF",
        posteam="KC", defteam="BUF", home_score=27, away_score=20,
        play=1, epa=0.0, qb_epa=0.0, aborted_play=0, qb_kneel=0, qb_spike=0,
        wp=0.5, pass_=0, rush=1, down=1, success=1, yards_gained=4,
        drive_inside20=0, fixed_drive=1, fixed_drive_result="Punt",
        sack=0, qb_dropback=0, qb_scramble=0, special=0, special_teams_play=0,
        interception=0, fumble_lost=0, qtr=1,
        fumbled_1_team=None, fumble_recovery_1_team=None,
        fumbled_2_team=None, fumble_recovery_2_team=None,
        passer_player_id=None, passer_player_name=None,
        rusher_player_id=None, rusher_player_name=None,
        pass_attempt=0, complete_pass=0, passing_yards=0, pass_touchdown=0,
        cpoe=None, air_yards=None, play_type=None, two_point_attempt=0,
    )
    base.update(overrides)
    if "pass_" in base:
        base["pass"] = base.pop("pass_")
    return base


def _count(db_path, table):
    conn = sqlite3.connect(db_path)
    try:
        return conn.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0]
    finally:
        conn.close()


def _game(db_path, game_id):
    conn = sqlite3.connect(db_path)
    try:
        conn.row_factory = sqlite3.Row
        return conn.execute("SELECT * FROM nfl_games WHERE game_id = ?", (game_id,)).fetchone()
    finally:
        conn.close()


class TestIngestGames(unittest.TestCase):
    def test_spread_sign_flip_surface_strip_and_idempotent(self):
        with tempfile.TemporaryDirectory() as tmp:
            cache = os.path.join(tmp, "cache")
            os.makedirs(cache)
            db_path = os.path.join(tmp, "nfl.db")
            pd.DataFrame([
                {
                    "game_id": "2020_01_HOU_KC", "season": 2020, "week": 1, "game_type": "REG",
                    "home_team": "KC", "away_team": "HOU", "home_score": 34, "away_score": 20,
                    "spread_line": 9.5, "surface": "grass ", "roof": " outdoors ",
                    "location": " Home ", "espn": 401220225,
                },
                {
                    "game_id": "2020_01_IND_JAX", "season": 2020, "week": 1, "game_type": "REG",
                    "home_team": "JAX", "away_team": "IND", "home_score": 27, "away_score": 20,
                    "spread_line": -7.0, "surface": "grass", "roof": "outdoors",
                    "location": "Home", "espn": "401220226",
                },
                {
                    "game_id": "2020_02_WSH_LAR", "season": 2020, "week": 2, "game_type": "REG",
                    "home_team": "LAR", "away_team": "WSH", "spread_line": 3.0,
                    "surface": "fieldturf", "espn": 401220300,
                },
            ]).to_csv(os.path.join(cache, "games.csv"), index=False)

            written = ingest_games(cache, [2020], db_path=db_path)
            self.assertEqual(written, 3)
            self.assertEqual(ingest_games(cache, [2020], db_path=db_path), 3)
            self.assertEqual(_count(db_path, "nfl_games"), 3)

            kc = _game(db_path, "2020_01_HOU_KC")
            self.assertAlmostEqual(kc["spread_line"], -9.5)
            self.assertEqual(kc["surface"], "grass")
            self.assertEqual(kc["roof"], "outdoors")
            self.assertEqual(kc["location"], "Home")
            self.assertEqual(kc["espn_event_id"], "401220225")

            jax = _game(db_path, "2020_01_IND_JAX")
            self.assertAlmostEqual(jax["spread_line"], 7.0)

            alias = _game(db_path, "2020_02_WSH_LAR")
            self.assertEqual(alias["home_team"], "LA")
            self.assertEqual(alias["away_team"], "WAS")
            self.assertAlmostEqual(alias["spread_line"], -3.0)


class TestAggregatePbp(unittest.TestCase):
    def test_garbage_time_filter_and_fallback(self):
        rows = []
        for i in range(10):
            rows.append(_play(game_id="KEEP", posteam="KC", defteam="BUF", wp=0.50, epa=1.0, qb_epa=1.0, fixed_drive=i + 1))
        for i in range(3):
            rows.append(_play(game_id="KEEP", posteam="KC", defteam="BUF", wp=0.01, epa=100.0, qb_epa=100.0, fixed_drive=100 + i))
        for i in range(10):
            rows.append(_play(
                game_id="KEEP", posteam="BUF", defteam="KC", home_team="KC", away_team="BUF",
                wp=0.50, epa=0.2, qb_epa=0.2, fixed_drive=200 + i,
            ))
        for i in range(9):
            rows.append(_play(
                game_id="FALL", posteam="MIA", defteam="NE", home_team="NE", away_team="MIA",
                wp=0.50, epa=1.0, qb_epa=1.0, fixed_drive=i + 1,
            ))
        rows.append(_play(
            game_id="FALL", posteam="MIA", defteam="NE", home_team="NE", away_team="MIA",
            wp=0.99, epa=11.0, qb_epa=11.0, fixed_drive=99,
        ))
        for i in range(10):
            rows.append(_play(
                game_id="FALL", posteam="NE", defteam="MIA", home_team="NE", away_team="MIA",
                wp=0.50, epa=0.0, qb_epa=0.0, fixed_drive=300 + i,
            ))

        team_df, _qb = aggregate_pbp_stats(pd.DataFrame(rows))
        kc = team_df[(team_df["game_id"] == "KEEP") & (team_df["team"] == "KC")].iloc[0]
        buf = team_df[(team_df["game_id"] == "KEEP") & (team_df["team"] == "BUF")].iloc[0]
        mia = team_df[(team_df["game_id"] == "FALL") & (team_df["team"] == "MIA")].iloc[0]

        self.assertEqual(int(kc["plays"]), 13)
        self.assertAlmostEqual(kc["off_epa_per_play"], 1.0)
        self.assertAlmostEqual(buf["def_epa_per_play"], 1.0)
        self.assertAlmostEqual(kc["def_epa_per_play"], 0.2)
        # 9 in-window plays is below the fallback cutoff, so the wp=0.99 play counts.
        self.assertAlmostEqual(mia["off_epa_per_play"], 2.0)
        self.assertEqual(int(mia["plays"]), 10)

    def test_special_equals_one_includes_field_goals(self):
        rows = [
            _play(
                game_id="FG", home_team="KC", away_team="DEN", posteam="KC", defteam="DEN",
                play=0, special=1, special_teams_play=0, epa=1.5, qb_epa=None,
                pass_=0, rush=0, wp=0.5,
            ),
        ]
        team_df, _qb = aggregate_pbp_stats(pd.DataFrame(rows))
        kc = team_df[team_df["team"] == "KC"].iloc[0]
        den = team_df[team_df["team"] == "DEN"].iloc[0]
        self.assertAlmostEqual(kc["st_epa"], 1.5)
        self.assertAlmostEqual(den["st_epa"], -1.5)

    def test_scramble_credits_rusher_player_id(self):
        rows = [
            *[
                _play(
                    game_id="QB", posteam="KC", defteam="BUF",
                    qb_dropback=1, qb_scramble=1, pass_=1, rush=0,
                    passer_player_id=None, passer_player_name=None,
                    rusher_player_id="00-SCRAM", rusher_player_name="Scrambler",
                    epa=4.0, qb_epa=4.0, pass_attempt=0,
                )
                for _ in range(3)
            ],
            _play(
                game_id="QB", posteam="KC", defteam="BUF",
                qb_dropback=1, qb_scramble=0, pass_=1, rush=0,
                passer_player_id="00-PASS", passer_player_name="Passer",
                pass_attempt=1, complete_pass=1, passing_yards=20, pass_touchdown=1,
                sack=0, cpoe=3.0, air_yards=8.0, epa=1.0, qb_epa=1.5,
            ),
            _play(
                game_id="QB", posteam="KC", defteam="BUF",
                qb_dropback=0, qb_scramble=0, pass_=0, rush=1,
                rusher_player_id="00-PASS", rusher_player_name="Passer",
                epa=2.0, qb_epa=2.0,
            ),
            _play(
                game_id="QB", posteam="KC", defteam="BUF",
                qb_dropback=0, rush=1, rusher_player_id="00-RB", rusher_player_name="Back",
                epa=0.4, qb_epa=0.4,
            ),
        ]
        games = pd.DataFrame([{
            "game_id": "QB", "home_team": "KC", "away_team": "BUF",
            "home_qb_id": "00-PASS", "away_qb_id": "00-OTHER",
            "home_score": 24, "away_score": 17,
        }])
        _team, qb = aggregate_pbp_stats(pd.DataFrame(rows), games_df=games)
        self.assertEqual(sorted(qb["player_id"]), ["00-PASS", "00-SCRAM"])
        scram = qb[qb["player_id"] == "00-SCRAM"].iloc[0]
        passer = qb[qb["player_id"] == "00-PASS"].iloc[0]
        self.assertEqual(int(scram["dropbacks"]), 3)
        self.assertAlmostEqual(scram["rush_epa_per_play"], 4.0)
        self.assertTrue(pd.isna(scram["pass_epa_per_play"]))
        self.assertEqual(int(scram["is_starter"]), 0)
        self.assertEqual(scram["player_name"], "Scrambler")
        self.assertEqual(int(passer["dropbacks"]), 1)
        self.assertEqual(int(passer["attempts"]), 1)
        self.assertEqual(int(passer["completions"]), 1)
        self.assertAlmostEqual(passer["pass_yards"], 20.0)
        self.assertEqual(int(passer["pass_tds"]), 1)
        self.assertAlmostEqual(passer["pass_epa_per_play"], 1.0)
        self.assertAlmostEqual(passer["rush_epa_per_play"], 2.0)
        self.assertAlmostEqual(passer["total_qb_epa"], 3.5)
        self.assertAlmostEqual(scram["total_qb_epa"], 12.0)
        self.assertAlmostEqual(passer["cpoe"], 3.0)
        self.assertAlmostEqual(passer["air_yards_per_att"], 8.0)
        self.assertEqual(int(passer["is_starter"]), 1)

    def test_fumble_lost_follows_fumbling_team(self):
        muff = _play(
            game_id="2024_01_CAR_NO", home_team="NO", away_team="CAR",
            posteam="CAR", defteam="NO", play=0, special=1, pass_=0, rush=0,
            fumble_lost=1, fumbled_1_team="NO", fumble_recovery_1_team="CAR",
            epa=-1.0,
        )
        int_return = _play(
            game_id="2024_07_LAC_ARI", home_team="ARI", away_team="LAC",
            posteam="ARI", defteam="LAC", pass_=1, rush=0, qb_dropback=1,
            interception=1, fumble_lost=1,
            fumbled_1_team="LAC", fumble_recovery_1_team="ARI",
            passer_player_id="00-ARI", rusher_player_id=None,
        )
        double = _play(
            game_id="2024_11_HOU_DAL", home_team="DAL", away_team="HOU",
            posteam="DAL", defteam="HOU", pass_=1, rush=0,
            fumble_lost=1,
            fumbled_1_team="DAL", fumble_recovery_1_team="DAL",
            fumbled_2_team="DAL", fumble_recovery_2_team="HOU",
        )
        team_df, _qb = aggregate_pbp_stats(pd.DataFrame([muff, int_return, double]))

        def row(game_id, team):
            return team_df[(team_df["game_id"] == game_id) & (team_df["team"] == team)].iloc[0]

        car, no = row("2024_01_CAR_NO", "CAR"), row("2024_01_CAR_NO", "NO")
        self.assertEqual((int(car["fumbles_lost"]), int(car["fumbles_recovered"])), (0, 1))
        self.assertEqual((int(no["fumbles_lost"]), int(no["fumbles_recovered"])), (1, 0))
        self.assertEqual(int(car["off_turnovers"]), 0)
        self.assertEqual(int(no["def_turnovers"]), 0)

        ari, lac = row("2024_07_LAC_ARI", "ARI"), row("2024_07_LAC_ARI", "LAC")
        self.assertEqual(int(ari["interceptions_thrown"]), 1)
        self.assertEqual(int(lac["interceptions_forced"]), 1)
        self.assertEqual((int(ari["fumbles_lost"]), int(ari["fumbles_recovered"])), (0, 1))
        self.assertEqual((int(lac["fumbles_lost"]), int(lac["fumbles_recovered"])), (1, 0))
        # The return fumble is LAC's turnover, not a second ARI giveaway.
        self.assertEqual(int(ari["off_turnovers"]), 1)
        self.assertEqual(int(lac["off_turnovers"]), 1)

        dal, hou = row("2024_11_HOU_DAL", "DAL"), row("2024_11_HOU_DAL", "HOU")
        self.assertEqual((int(dal["fumbles_lost"]), int(dal["fumbles_recovered"])), (1, 0))
        self.assertEqual((int(hou["fumbles_lost"]), int(hou["fumbles_recovered"])), (0, 1))

    def _assert_turnover_symmetry(self, team_df, game_id):
        rows = team_df[team_df["game_id"] == game_id]
        self.assertEqual(len(rows), 2)
        a = rows.iloc[0]
        b = rows[rows["team"] == a["opponent"]].iloc[0]
        self.assertEqual(int(a["fumbles_lost"]), int(b["fumbles_recovered"]))
        self.assertEqual(int(b["fumbles_lost"]), int(a["fumbles_recovered"]))
        self.assertEqual(int(a["off_turnovers"]), int(b["def_turnovers"]))
        self.assertEqual(int(b["off_turnovers"]), int(a["def_turnovers"]))
        return a, b

    def test_self_recovered_first_fumble_uses_second_recovery(self):
        # f1 == rec1, no second fumbler, recovery slot names the opponent.
        play = _play(
            game_id="2020_09_NYG_WAS", home_team="WAS", away_team="NYG",
            posteam="NYG", defteam="WAS",
            fumble_lost=1,
            fumbled_1_team="NYG", fumble_recovery_1_team="NYG",
            fumbled_2_team=None, fumble_recovery_2_team="WAS",
        )
        team_df, _qb = aggregate_pbp_stats(pd.DataFrame([play]))
        nyg, was = self._assert_turnover_symmetry(team_df, "2020_09_NYG_WAS")
        by_team = {nyg["team"]: nyg, was["team"]: was}
        self.assertEqual(int(by_team["NYG"]["fumbles_lost"]), 1)
        self.assertEqual(int(by_team["WAS"]["fumbles_recovered"]), 1)
        self.assertEqual(int(by_team["WAS"]["fumbles_lost"]), 0)

    def test_both_slots_self_recovered_charges_first_fumbler(self):
        # Overflow pattern: f1 == rec1 == SEA and f2 == rec2 == CAR.
        play = _play(
            game_id="2025_17_SEA_CAR", home_team="SEA", away_team="CAR",
            posteam="SEA", defteam="CAR",
            fumble_lost=1,
            fumbled_1_team="SEA", fumble_recovery_1_team="SEA",
            fumbled_2_team="CAR", fumble_recovery_2_team="CAR",
        )
        team_df, _qb = aggregate_pbp_stats(pd.DataFrame([play]))
        a, b = self._assert_turnover_symmetry(team_df, "2025_17_SEA_CAR")
        by_team = {a["team"]: a, b["team"]: b}
        self.assertEqual(int(by_team["SEA"]["fumbles_lost"]), 1)
        self.assertEqual(int(by_team["CAR"]["fumbles_recovered"]), 1)
        self.assertEqual(int(by_team["CAR"]["fumbles_lost"]), 0)
        self.assertEqual(int(by_team["SEA"]["fumbles_recovered"]), 0)

    def test_double_turnover_counts_both_lost_fumbles(self):
        play = _play(
            game_id="2022_09_LAC_ATL", home_team="ATL", away_team="LAC",
            posteam="LAC", defteam="ATL",
            fumble_lost=1,
            fumbled_1_team="LAC", fumble_recovery_1_team="ATL",
            fumbled_2_team="ATL", fumble_recovery_2_team="LAC",
        )
        team_df, _qb = aggregate_pbp_stats(pd.DataFrame([play]))
        a, b = self._assert_turnover_symmetry(team_df, "2022_09_LAC_ATL")
        by_team = {a["team"]: a, b["team"]: b}
        self.assertEqual(int(by_team["LAC"]["fumbles_lost"]), 1)
        self.assertEqual(int(by_team["ATL"]["fumbles_lost"]), 1)
        self.assertEqual(int(by_team["LAC"]["fumbles_recovered"]), 1)
        self.assertEqual(int(by_team["ATL"]["fumbles_recovered"]), 1)
        self.assertEqual(
            int(by_team["LAC"]["fumbles_lost"]) + int(by_team["ATL"]["fumbles_lost"]),
            2,
        )

    def test_two_point_no_play_and_trick_rushes_are_excluded(self):
        rows = [
            _play(
                game_id="FILT", posteam="KC", defteam="BUF",
                two_point_attempt=1, play=1, pass_=1, rush=0, qb_dropback=1,
                passer_player_id="00-QB", passer_player_name="Starter",
                pass_attempt=1, complete_pass=1, passing_yards=2, epa=6.0, qb_epa=6.0,
            ),
            _play(
                game_id="FILT", posteam="KC", defteam="BUF",
                aborted_play=1, qb_dropback=1, pass_=1,
                passer_player_id="00-QB", passer_player_name="Starter",
                pass_attempt=1, epa=3.0, qb_epa=3.0,
            ),
            _play(
                game_id="FILT", posteam="KC", defteam="BUF",
                play_type="no_play", play=1, pass_=0, rush=0, epa=-0.4, wp=0.5, qtr=1,
            ),
            _play(
                game_id="FILT", posteam="KC", defteam="BUF",
                play_type="pass", play=1, pass_=1, rush=0, qb_dropback=1,
                passer_player_id="00-QB", passer_player_name="Starter",
                pass_attempt=1, complete_pass=1, passing_yards=12,
                epa=0.5, qb_epa=0.5, wp=0.5, qtr=1,
            ),
            _play(
                game_id="FILT", posteam="KC", defteam="BUF",
                play_type="run", play=1, pass_=0, rush=1,
                rusher_player_id="00-QB", rusher_player_name="Starter",
                epa=0.2, qb_epa=0.2, wp=0.5, qtr=1,
            ),
            _play(
                game_id="FILT", posteam="KC", defteam="BUF",
                play_type="pass", play=1, pass_=1, rush=0, qb_dropback=1,
                passer_player_id="00-WR", passer_player_name="Trick",
                pass_attempt=1, complete_pass=1, passing_yards=8,
                epa=1.0, qb_epa=1.0, wp=0.5, qtr=1,
            ),
            _play(
                game_id="FILT", posteam="KC", defteam="BUF",
                play_type="run", play=1, pass_=0, rush=1,
                rusher_player_id="00-WR", rusher_player_name="Trick",
                epa=0.8, qb_epa=0.8, wp=0.5, qtr=2,
            ),
            _play(
                game_id="FILT", posteam="BUF", defteam="KC",
                play_type="pass", play=1, pass_=1, rush=0, qb_dropback=1,
                passer_player_id="00-BUF", passer_player_name="Away",
                pass_attempt=1, epa=0.1, qb_epa=0.1, wp=0.5, qtr=1,
            ),
        ]
        games = pd.DataFrame([{
            "game_id": "FILT", "home_team": "KC", "away_team": "BUF",
            "home_qb_id": "00-QB", "away_qb_id": "00-BUF",
            "home_score": 21, "away_score": 14,
        }])
        team_df, qb = aggregate_pbp_stats(pd.DataFrame(rows), games_df=games)
        kc = team_df[team_df["team"] == "KC"].iloc[0]
        # Two-point, aborted, and the dead-ball no_play are not scrimmage plays.
        # Remaining KC plays: starter pass, starter rush, trick pass, trick rush.
        self.assertEqual(int(kc["plays"]), 4)
        self.assertEqual(int(kc["neutral_plays"]), 4)
        self.assertAlmostEqual(kc["pass_rate"], 0.5)
        self.assertNotIn("00-WR", set(qb["player_id"]))
        starter = qb[qb["player_id"] == "00-QB"].iloc[0]
        self.assertEqual(int(starter["dropbacks"]), 1)
        self.assertEqual(int(starter["attempts"]), 1)
        self.assertAlmostEqual(starter["pass_yards"], 12.0)
        self.assertAlmostEqual(starter["rush_epa_per_play"], 0.2)
        self.assertEqual(int(qb["is_starter"].sum()), 2)


class TestInjuries(unittest.TestCase):
    def test_both_schemas_dedup_and_idempotent(self):
        with tempfile.TemporaryDirectory() as tmp:
            cache = os.path.join(tmp, "cache")
            os.makedirs(cache)
            db_path = os.path.join(tmp, "nfl.db")
            pd.DataFrame([
                {
                    "season": 2024, "game_type": "REG", "team": "WSH", "week": 1,
                    "gsis_id": "00-111", "position": "WR", "full_name": "A Player",
                    "first_name": "A", "last_name": "Player",
                    "report_primary_injury": "Hamstring", "report_secondary_injury": None,
                    "report_status": "Questionable", "practice_primary_injury": "Hamstring",
                    "practice_secondary_injury": None, "practice_status": "Limited",
                    "date_modified": "2024-09-01",
                },
                {
                    "season": 2024, "game_type": "REG", "team": "WSH", "week": 1,
                    "gsis_id": "00-111", "position": "WR", "full_name": "A Player",
                    "first_name": "A", "last_name": "Player",
                    "report_primary_injury": "Ankle", "report_secondary_injury": None,
                    "report_status": "Out", "practice_primary_injury": "Ankle",
                    "practice_secondary_injury": None, "practice_status": "DNP",
                    "date_modified": "2024-09-02",
                },
            ]).to_parquet(os.path.join(cache, "injuries_2024.parquet"), index=False)
            pd.DataFrame([
                {
                    "season": 2026, "season_type": "REG", "game_type": "REG", "team": "LAR", "week": 14,
                    "gsis_id": "00-222", "position": "QB", "full_name": "B Player",
                    "first_name": "B", "last_name": "Player",
                    "report_primary_injury": "Knee", "report_secondary_injury": None,
                    "report_status": "Out", "practice_primary_injury": "Knee",
                    "practice_secondary_injury": None, "practice_status": "DNP",
                },
            ]).to_parquet(os.path.join(cache, "injuries_2026.parquet"), index=False)

            self.assertEqual(ingest_injuries([2024, 2026], cache_dir=cache, db_path=db_path), 2)
            self.assertEqual(ingest_injuries([2024, 2026], cache_dir=cache, db_path=db_path), 2)
            self.assertEqual(_count(db_path, "nfl_injuries"), 2)

            conn = sqlite3.connect(db_path)
            try:
                rows = conn.execute(
                    "SELECT season, week, team, player_id, player_name, primary_injury, date_modified, report_status "
                    "FROM nfl_injuries ORDER BY season"
                ).fetchall()
            finally:
                conn.close()
            self.assertEqual(rows[0][0], 2024)
            self.assertEqual(rows[0][2], "WAS")
            self.assertEqual(rows[0][3], "00-111")
            self.assertEqual(rows[0][4], "A Player")
            self.assertEqual(rows[0][5], "Ankle")
            self.assertEqual(rows[0][6], "2024-09-02")
            self.assertEqual(rows[0][7], "Out")
            self.assertEqual(rows[1][0], 2026)
            self.assertEqual(rows[1][2], "LA")
            self.assertEqual(rows[1][5], "Knee")
            self.assertIsNone(rows[1][6])

    def test_practice_injury_fills_blank_report(self):
        with tempfile.TemporaryDirectory() as tmp:
            cache = os.path.join(tmp, "cache")
            os.makedirs(cache)
            db_path = os.path.join(tmp, "nfl.db")
            pd.DataFrame([
                {
                    "season": 2025, "week": 1, "team": "KC", "gsis_id": "00-333",
                    "position": "WR", "full_name": "Report Only",
                    "report_primary_injury": "Ankle", "practice_primary_injury": "Knee",
                    "report_status": "Questionable",
                },
                {
                    "season": 2025, "week": 1, "team": "KC", "gsis_id": "00-444",
                    "position": "RB", "full_name": "Practice Only",
                    "report_primary_injury": None, "practice_primary_injury": "Concussion",
                    "report_status": None, "practice_status": "DNP",
                },
                {
                    "season": 2025, "week": 1, "team": "BUF", "gsis_id": "00-555",
                    "position": "TE", "full_name": "Blank Report",
                    "report_primary_injury": "  ", "practice_primary_injury": "Hamstring",
                    "practice_status": "Limited",
                },
            ]).to_parquet(os.path.join(cache, "injuries_2025.parquet"), index=False)
            self.assertEqual(ingest_injuries([2025], cache_dir=cache, db_path=db_path), 3)
            conn = sqlite3.connect(db_path)
            try:
                rows = dict(conn.execute(
                    "SELECT player_name, primary_injury FROM nfl_injuries"
                ).fetchall())
            finally:
                conn.close()
            self.assertEqual(rows["Report Only"], "Ankle")
            self.assertEqual(rows["Practice Only"], "Concussion")
            self.assertEqual(rows["Blank Report"], "Hamstring")


class TestIdempotentPbp(unittest.TestCase):
    def test_reingest_does_not_duplicate_team_or_qb_rows(self):
        with tempfile.TemporaryDirectory() as tmp:
            cache = os.path.join(tmp, "cache")
            os.makedirs(cache)
            db_path = os.path.join(tmp, "nfl.db")
            frame = pd.DataFrame([
                _play(game_id="G1", posteam="KC", defteam="BUF", epa=0.3, qb_epa=0.3),
                *[
                    _play(
                        game_id="G1", posteam="KC", defteam="BUF",
                        qb_dropback=1, qb_scramble=1, pass_=1, rush=0,
                        passer_player_id=None, rusher_player_id="00-SCRAM",
                        rusher_player_name="Scrambler", epa=2.0, qb_epa=2.0,
                    )
                    for _ in range(3)
                ],
                _play(game_id="G1", posteam="BUF", defteam="KC", epa=-0.1, qb_epa=-0.1),
            ])
            frame.to_parquet(os.path.join(cache, "play_by_play_2020.parquet"), index=False)
            first = ingest_pbp_season(2020, cache_dir=cache, db_path=db_path)
            second = ingest_pbp_season(2020, cache_dir=cache, db_path=db_path)
            self.assertGreater(first["team_rows"], 0)
            self.assertGreater(first["qb_rows"], 0)
            self.assertEqual(second["team_rows"], first["team_rows"])
            self.assertEqual(_count(db_path, "nfl_team_week_stats"), 2)
            self.assertEqual(_count(db_path, "nfl_qb_week_stats"), 1)


class TestCacheAndPfrBoundary(unittest.TestCase):
    def test_pfr_stub_is_not_implemented(self):
        with self.assertRaises(PFRFallbackUnavailableError):
            fetch_pfr_fallback_stub("pbp", season=2024)

    def test_cached_historical_and_fresh_rolling_files_skip_network(self):
        with tempfile.TemporaryDirectory() as tmp:
            for filename, _url, _season in data_sync.iter_cache_targets([2020]):
                with open(os.path.join(tmp, filename), "wb") as handle:
                    handle.write(b"cached")

            def _boom(*_args, **_kwargs):
                raise AssertionError("sync opened a network connection")

            with mock.patch("model.nfl.data_sync.urllib.request.urlopen", _boom):
                offline = sync_nflverse_cache(
                    cache_dir=tmp, seasons=[2020], current_season=2026, offline=True,
                )
                cached = sync_nflverse_cache(
                    cache_dir=tmp, seasons=[2020], current_season=2026, offline=False,
                )
            self.assertTrue(all(row["action"] == "skipped" for row in offline))
            self.assertTrue(all(row["action"] == "skipped" for row in cached))
            self.assertTrue(any(row["reason"] == "offline" for row in offline))
            self.assertTrue(any("historical" in row["reason"] for row in cached))


if __name__ == "__main__":
    unittest.main()
