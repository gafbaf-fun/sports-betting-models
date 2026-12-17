"""Unit tests for NFL player-week / roster-map / prop snapshot sync.

Synthetic frames and temp SQLite DBs only; no network, no production writes.
"""
import os
import sqlite3
import tempfile
import unittest

import pandas as pd

from model.nfl import data_sync, database as nfl_db


def _count(db_path, table):
    conn = sqlite3.connect(db_path)
    try:
        return conn.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0]
    finally:
        conn.close()


def _stats_row(**overrides):
    base = {
        "player_id": "00-QB", "player_name": "K.Cousins",
        "player_display_name": "Kirk Cousins", "position": "QB",
        "position_group": "QB", "season": 2026, "week": 13,
        "season_type": "REG", "game_id": "2026_13_CAR_MIN",
        "team": "MIN", "opponent_team": "CAR",
        "completions": 0, "attempts": 0, "passing_yards": 0,
        "passing_tds": 0, "passing_interceptions": 0, "sacks_suffered": 0,
        "passing_air_yards": 0, "passing_yards_after_catch": 0,
        "passing_epa": 0.0, "passing_cpoe": 0.0, "pacr": 0.0,
        "carries": 0, "rushing_yards": 0, "rushing_tds": 0,
        "rushing_fumbles_lost": 0, "rushing_first_downs": 0, "rushing_epa": 0.0,
        "targets": 0, "receptions": 0, "receiving_yards": 0,
        "receiving_tds": 0, "receiving_fumbles_lost": 0,
        "receiving_air_yards": 0, "receiving_yards_after_catch": 0,
        "receiving_first_downs": 0, "receiving_epa": 0.0, "racr": 0.0,
        "target_share": 0.0, "air_yards_share": 0.0, "wopr": 0.0,
        "special_teams_tds": 0, "fumble_recovery_tds": 0,
    }
    base.update(overrides)
    return base


def _snap_row(**overrides):
    base = {
        "game_id": "2026_13_CAR_MIN", "pfr_player_id": None,
        "player": "Someone", "position": "QB", "team": "MIN",
        "opponent": "CAR", "season": 2026, "game_type": "REG", "week": 13,
        "offense_snaps": 0.0, "offense_pct": 0.0, "defense_snaps": 0.0,
        "defense_pct": 0.0, "st_snaps": 0.0, "st_pct": 0.0,
    }
    base.update(overrides)
    return base


def _write_player_fixtures(cache):
    os.makedirs(cache, exist_ok=True)
    # 2025 roster: QB's PFR id only appears here (2026 row has pfr_id=None).
    pd.DataFrame([
        {"season": 2025, "team": "MIN", "position": "QB", "depth_chart_position": "QB",
         "full_name": "Kirk Cousins", "gsis_id": "00-QB", "espn_id": "111", "pfr_id": "CousKi00"},
        {"season": 2025, "team": "MIN", "position": "RB", "depth_chart_position": "RB",
         "full_name": "Multi Pfr", "gsis_id": "00-MULTI", "espn_id": "999", "pfr_id": "MultA00"},
    ]).to_parquet(os.path.join(cache, "roster_2025.parquet"), index=False)
    pd.DataFrame([
        {"season": 2026, "team": "MIN", "position": "QB", "depth_chart_position": "QB",
         "full_name": "Kirk Cousins", "gsis_id": "00-QB", "espn_id": "111", "pfr_id": None},
        {"season": 2026, "team": "MIN", "position": "WR", "depth_chart_position": "WR",
         "full_name": "Justin Jefferson", "gsis_id": "00-WR1", "espn_id": "333", "pfr_id": "JeffJu00"},
        {"season": 2026, "team": "MIN", "position": "WR", "depth_chart_position": "WR",
         "full_name": "Cody White", "gsis_id": "00-WR2", "espn_id": "222", "pfr_id": None},
        {"season": 2026, "team": "MIN", "position": "WR", "depth_chart_position": "WR",
         "full_name": "John Smith Jr.", "gsis_id": "00-SMITH", "espn_id": "555", "pfr_id": None},
        {"season": 2026, "team": "MIN", "position": "RB", "depth_chart_position": "RB",
         "full_name": "Multi Pfr", "gsis_id": "00-MULTI", "espn_id": "999", "pfr_id": "MultB00"},
    ]).to_parquet(os.path.join(cache, "roster_2026.parquet"), index=False)

    stats = [
        _stats_row(completions=28, attempts=42, passing_yards=382, passing_tds=2,
                   passing_interceptions=1, carries=6, rushing_yards=4),
        _stats_row(player_id="00-WR1", player_name="J.Jefferson",
                   player_display_name="Justin Jefferson", position="WR",
                   position_group="WR", targets=19, receptions=13,
                   receiving_yards=219, receiving_tds=1),
        _stats_row(player_id="00-WR2", player_name="C.White",
                   player_display_name="Cody White", position="WR", position_group="WR"),
        _stats_row(player_id="00-SMITH", player_name="J.Smith",
                   player_display_name="John Smith Jr.", position="WR", position_group="WR"),
        _stats_row(player_id="00-ANY", player_name="A.Any",
                   player_display_name="Any Player", position="QB",
                   completions=10, attempts=15, passing_tds=2, rushing_tds=1,
                   receiving_tds=1, special_teams_tds=1, fumble_recovery_tds=1),
        # Team-level penalty row: null player_id must be dropped.
        _stats_row(player_id=None, player_name=None, player_display_name=None, position=None),
        # Non-eligible position with all-zero stats must be filtered out.
        _stats_row(player_id="00-LB", player_name="I.Pace",
                   player_display_name="Ivan Pace Jr.", position="LB", position_group="LB"),
    ]
    pd.DataFrame(stats).to_parquet(
        os.path.join(cache, "stats_player_week_2026.parquet"), index=False)

    snaps = [
        # Tier 1 only: PFR id matches via the 2025 bridge; name deliberately differs.
        _snap_row(pfr_player_id="CousKi00", player="Totally Different", position="QB",
                  offense_snaps=65.0, offense_pct=1.0),
        _snap_row(pfr_player_id="JeffJu00", player="Justin Jefferson", position="WR",
                  offense_snaps=60.0, offense_pct=0.9, st_snaps=1.0, st_pct=0.04),
        # Tier 2 only: no PFR id anywhere, matched by normalized name.
        _snap_row(player="Cody White", position="WR", offense_snaps=10.0, offense_pct=0.15),
        # Tier 2 suffix stripping: stats name has "Jr.", snap name does not.
        _snap_row(player="John Smith", position="WR", offense_snaps=20.0, offense_pct=0.3),
    ]
    pd.DataFrame(snaps).to_parquet(os.path.join(cache, "snap_counts_2026.parquet"), index=False)

    pd.DataFrame([
        {"season": 2026, "season_type": "REG", "week": 0, "player_gsis_id": "00-QB",
         "avg_time_to_throw": 9.9, "aggressiveness": 99.0,
         "completion_percentage_above_expectation": 99.0},
        {"season": 2026, "season_type": "REG", "week": 13, "player_gsis_id": "00-QB",
         "avg_time_to_throw": 2.5, "aggressiveness": 10.0,
         "completion_percentage_above_expectation": 3.0},
        # Duplicate (season, week, gsis) row must not fan out the join.
        {"season": 2026, "season_type": "REG", "week": 13, "player_gsis_id": "00-QB",
         "avg_time_to_throw": 8.8, "aggressiveness": 88.0,
         "completion_percentage_above_expectation": 88.0},
    ]).to_parquet(os.path.join(cache, "ngs_passing.parquet"), index=False)
    pd.DataFrame([
        {"season": 2026, "season_type": "REG", "week": 0, "player_gsis_id": "00-WR1",
         "avg_separation": 9.0, "avg_cushion": 9.0, "avg_yac_above_expectation": 9.0},
        {"season": 2026, "season_type": "REG", "week": 13, "player_gsis_id": "00-WR1",
         "avg_separation": 2.0, "avg_cushion": 5.0, "avg_yac_above_expectation": 1.5},
    ]).to_parquet(os.path.join(cache, "ngs_receiving.parquet"), index=False)
    pd.DataFrame([
        {"season": 2026, "season_type": "REG", "week": 13, "player_gsis_id": "00-QB",
         "rush_yards_over_expected": 5.0, "percent_attempts_gte_eight_defenders": 20.0},
    ]).to_parquet(os.path.join(cache, "ngs_rushing.parquet"), index=False)


class TestPlayerTables(unittest.TestCase):
    def test_player_week_stats_create_upsert_and_filtered_loads(self):
        with tempfile.TemporaryDirectory() as tmp:
            db_path = os.path.join(tmp, "nfl.db")
            rows = [
                {"game_id": "2026_01_MIN_CAR", "season": 2026, "week": 1, "season_type": "REG",
                 "player_id": "00-1", "player_name": "A.One", "player_display_name": "Alpha One",
                 "position": "WR", "team": "MIN", "opponent": "CAR", "targets": 5, "receptions": 3},
                {"game_id": "2026_01_MIN_CAR", "season": 2026, "week": 1, "season_type": "REG",
                 "player_id": "00-2", "player_name": "B.Two", "player_display_name": "Beta Two",
                 "position": "QB", "team": "MIN", "opponent": "CAR", "passing_yards": 200},
                {"game_id": "2026_02_MIN_CAR", "season": 2026, "week": 2, "season_type": "REG",
                 "player_id": "00-1", "player_name": "A.One", "player_display_name": "Alpha One",
                 "position": "WR", "team": "CAR", "opponent": "MIN", "targets": 7},
            ]
            self.assertEqual(nfl_db.upsert_player_week_stats(rows, db_path=db_path), 3)
            # Idempotent upsert updates in place.
            update = [dict(rows[0], targets=9)]
            self.assertEqual(nfl_db.upsert_player_week_stats(update, db_path=db_path), 1)
            self.assertEqual(_count(db_path, "nfl_player_week_stats"), 3)

            all_rows = nfl_db.load_player_week_stats(db_path=db_path)
            self.assertEqual(len(all_rows), 3)
            week1 = nfl_db.load_player_week_stats(season=2026, week=1, db_path=db_path)
            self.assertEqual(len(week1), 2)
            self.assertEqual(
                int(week1[week1["player_id"] == "00-1"].iloc[0]["targets"]), 9)
            by_player = nfl_db.load_player_week_stats(player_id="00-1", db_path=db_path)
            self.assertEqual(len(by_player), 2)
            by_team = nfl_db.load_player_week_stats(team="MIN", db_path=db_path)
            self.assertEqual(set(by_team["player_id"]), {"00-1", "00-2"})
            by_pos = nfl_db.load_player_week_stats(position="QB", db_path=db_path)
            self.assertEqual(len(by_pos), 1)
            by_game = nfl_db.load_player_week_stats(game_id="2026_02_MIN_CAR", db_path=db_path)
            self.assertEqual(len(by_game), 1)

            conn = sqlite3.connect(db_path)
            try:
                tables = {r[0] for r in conn.execute(
                    "SELECT name FROM sqlite_master WHERE type='table'")}
            finally:
                conn.close()
            self.assertTrue({"nfl_player_week_stats", "nfl_player_roster_map",
                             "nfl_prop_snapshots"} <= tables)

    def test_roster_map_create_upsert_and_filtered_loads(self):
        with tempfile.TemporaryDirectory() as tmp:
            db_path = os.path.join(tmp, "nfl.db")
            rows = [
                {"season": 2026, "gsis_id": "00-1", "espn_id": "111", "pfr_id": "OneAl00",
                 "full_name": "Alpha One", "norm_name": "alphaone", "position": "WR",
                 "team": "MIN", "depth_chart_position": "WR"},
                {"season": 2026, "gsis_id": "00-2", "espn_id": "222", "pfr_id": "TwoBe00",
                 "full_name": "Beta Two", "norm_name": "betatwo", "position": "QB",
                 "team": "CAR", "depth_chart_position": "QB"},
                {"season": 2025, "gsis_id": "00-1", "espn_id": "111", "pfr_id": "OneAl00",
                 "full_name": "Alpha One", "norm_name": "alphaone", "position": "WR",
                 "team": "LAR", "depth_chart_position": "WR"},
            ]
            self.assertEqual(nfl_db.upsert_player_roster_map(rows, db_path=db_path), 3)
            self.assertEqual(
                nfl_db.upsert_player_roster_map(
                    [dict(rows[0], espn_id="999")], db_path=db_path), 1)
            self.assertEqual(_count(db_path, "nfl_player_roster_map"), 3)
            loaded = nfl_db.load_player_roster_map(season=2026, gsis_id="00-1", db_path=db_path)
            self.assertEqual(len(loaded), 1)
            self.assertEqual(loaded.iloc[0]["espn_id"], "999")
            self.assertEqual(loaded.iloc[0]["team"], "MIN")
            by_espn = nfl_db.load_player_roster_map(espn_id="222", db_path=db_path)
            self.assertEqual(len(by_espn), 1)
            by_team = nfl_db.load_player_roster_map(team="LA", db_path=db_path)
            self.assertEqual(len(by_team), 1)
            self.assertEqual(by_team.iloc[0]["season"], 2025)

    def test_prop_snapshots_anytime_td_dedup_and_derived_probs(self):
        with tempfile.TemporaryDirectory() as tmp:
            db_path = os.path.join(tmp, "nfl.db")
            snap = {
                "game_id": "2026_13_CAR_MIN", "season": 2026, "week": 13,
                "snapshot_time": "2026-12-10T12:00:00", "player_id": "00-WR1",
                "player_name": "Justin Jefferson", "team": "MIN", "opponent": "CAR",
                "position": "WR", "bookmaker": "DraftKings", "prop_type": "Anytime TD",
                "line": None, "over_price": -110, "under_price": -110,
                "is_alternate": False, "odds_estimated": True,
            }
            self.assertEqual(nfl_db.save_prop_snapshots([snap], db_path=db_path), 1)
            # Same key (canonical line 0.5) updates in place instead of duplicating.
            self.assertEqual(
                nfl_db.save_prop_snapshots([dict(snap, over_price=-200)], db_path=db_path), 1)
            self.assertEqual(_count(db_path, "nfl_prop_snapshots"), 1)
            df = nfl_db.load_prop_snapshots(db_path=db_path)
            row = df.iloc[0]
            self.assertAlmostEqual(row["line"], 0.5)
            self.assertEqual(int(row["is_alternate"]), 0)
            self.assertEqual(int(row["odds_estimated"]), 1)
            self.assertAlmostEqual(row["over_implied_prob"], 200.0 / 300.0)
            self.assertAlmostEqual(row["under_implied_prob"], 110.0 / 210.0)
            self.assertAlmostEqual(row["over_price"], -200.0)

            # Canonical lines for 2+ / 3+ TD props.
            for prop_type, expected in (("2+ TDs", 1.5), ("3+ TDs", 2.5)):
                nfl_db.save_prop_snapshots(
                    [dict(snap, prop_type=prop_type, line=None)], db_path=db_path)
                loaded = nfl_db.load_prop_snapshots(prop_type=prop_type, db_path=db_path)
                self.assertEqual(len(loaded), 1)
                self.assertAlmostEqual(loaded.iloc[0]["line"], expected)

            # Alternate flag normalization + filters; missing snapshot_time defaults.
            alt = dict(snap, prop_type="Total Receiving Yards", line=62.5,
                       is_alternate=True, snapshot_time=None)
            nfl_db.save_prop_snapshots([alt], db_path=db_path)
            alts = nfl_db.load_prop_snapshots(is_alternate=1, db_path=db_path)
            self.assertEqual(len(alts), 1)
            self.assertTrue(alts.iloc[0]["snapshot_time"])
            mains = nfl_db.load_prop_snapshots(is_alternate=False, player_id="00-WR1",
                                               db_path=db_path)
            self.assertEqual(len(mains), 3)


class TestNormalizeAndBridge(unittest.TestCase):
    def test_normalize_strips_suffixes_accents_and_punctuation(self):
        self.assertEqual(data_sync.normalize_nfl_player_name("John Smith Jr."), "johnsmith")
        self.assertEqual(data_sync.normalize_nfl_player_name("John Smith Sr"), "johnsmith")
        self.assertEqual(data_sync.normalize_nfl_player_name("John Smith III"), "johnsmith")
        self.assertEqual(data_sync.normalize_nfl_player_name("Ja'Marr Chase"), "jamarrchase")
        self.assertEqual(data_sync.normalize_nfl_player_name("José García IV"), "josegarcia")
        self.assertEqual(data_sync.normalize_nfl_player_name("A.J. Brown"), "ajbrown")
        self.assertEqual(data_sync.normalize_nfl_player_name(None), "")

    def test_cross_season_bridge_handles_multiple_pfr_ids(self):
        with tempfile.TemporaryDirectory() as tmp:
            cache = os.path.join(tmp, "cache")
            _write_player_fixtures(cache)
            by_season, gsis_to_pfrs, pfr_to_gsis, gsis_to_espn = (
                data_sync.build_cross_season_roster_bridge([2025, 2026], cache))
            self.assertEqual(set(by_season), {2025, 2026})
            self.assertEqual(gsis_to_pfrs["00-MULTI"], {"MultA00", "MultB00"})
            self.assertEqual(pfr_to_gsis["MultA00"], "00-MULTI")
            self.assertEqual(pfr_to_gsis["MultB00"], "00-MULTI")
            self.assertEqual(gsis_to_espn["00-QB"], "111")
            self.assertEqual(gsis_to_pfrs["00-QB"], {"CousKi00"})
            qb26 = by_season[2026]
            self.assertEqual(qb26[qb26["gsis_id"] == "00-SMITH"].iloc[0]["norm_name"], "johnsmith")


class TestIngestPlayerWeekStats(unittest.TestCase):
    def _ingest(self, tmp):
        cache = os.path.join(tmp, "cache")
        db_path = os.path.join(tmp, "nfl.db")
        _write_player_fixtures(cache)
        written = data_sync.ingest_player_week_stats(
            seasons=[2026], cache_dir=cache, db_path=db_path)
        return cache, db_path, written

    def test_null_player_id_rows_dropped_and_ineligible_filtered(self):
        with tempfile.TemporaryDirectory() as tmp:
            _cache, db_path, written = self._ingest(tmp)
            self.assertEqual(written, 5)
            df = nfl_db.load_player_week_stats(season=2026, db_path=db_path)
            self.assertEqual(len(df), 5)
            self.assertTrue(df["player_id"].notna().all())
            self.assertNotIn("00-LB", set(df["player_id"]))

    def test_two_tier_snap_join(self):
        with tempfile.TemporaryDirectory() as tmp:
            _cache, db_path, _written = self._ingest(tmp)
            df = nfl_db.load_player_week_stats(season=2026, db_path=db_path)
            by_id = df.set_index("player_id")
            # Tier 1: cross-season PFR bridge (2025 pfr, 2026 roster pfr is None,
            # snap player name does not match at all).
            self.assertAlmostEqual(by_id.loc["00-QB", "offense_snaps"], 65.0)
            self.assertEqual(by_id.loc["00-QB", "pfr_id"], "CousKi00")
            self.assertEqual(by_id.loc["00-QB", "espn_id"], "111")
            self.assertAlmostEqual(by_id.loc["00-WR1", "offense_snaps"], 60.0)
            self.assertAlmostEqual(by_id.loc["00-WR1", "st_snaps"], 1.0)
            # Tier 2: name fallback (no PFR id anywhere).
            self.assertAlmostEqual(by_id.loc["00-WR2", "offense_snaps"], 10.0)
            # Tier 2 suffix stripping: "John Smith Jr." vs snap "John Smith".
            self.assertAlmostEqual(by_id.loc["00-SMITH", "offense_snaps"], 20.0)
            # Unmatched player keeps null snaps.
            self.assertTrue(pd.isna(by_id.loc["00-ANY", "offense_snaps"]))

    def test_ngs_week_zero_filtered_and_no_join_fanout(self):
        with tempfile.TemporaryDirectory() as tmp:
            _cache, db_path, written = self._ingest(tmp)
            df = nfl_db.load_player_week_stats(season=2026, db_path=db_path)
            self.assertEqual(len(df), written)
            by_id = df.set_index("player_id")
            # Week-0 summary values (9.9 / 9.0) must never leak in; the first
            # week-13 duplicate (2.5) wins over the second (8.8).
            self.assertAlmostEqual(by_id.loc["00-QB", "ngs_avg_time_to_throw"], 2.5)
            self.assertAlmostEqual(by_id.loc["00-QB", "ngs_cpoe"], 3.0)
            self.assertAlmostEqual(by_id.loc["00-QB", "ngs_rush_yards_over_expected"], 5.0)
            self.assertAlmostEqual(by_id.loc["00-WR1", "ngs_avg_separation"], 2.0)
            conn = sqlite3.connect(db_path)
            try:
                dupes = conn.execute(
                    "SELECT COUNT(*) FROM (SELECT game_id, player_id FROM nfl_player_week_stats "
                    "GROUP BY game_id, player_id HAVING COUNT(*) > 1)"
                ).fetchone()[0]
            finally:
                conn.close()
            self.assertEqual(dupes, 0)

    def test_anytime_tds_excludes_passing_tds(self):
        with tempfile.TemporaryDirectory() as tmp:
            _cache, db_path, _written = self._ingest(tmp)
            df = nfl_db.load_player_week_stats(game_id="2026_13_CAR_MIN", db_path=db_path)
            by_id = df.set_index("player_id")
            self.assertEqual(int(by_id.loc["00-QB", "passing_tds"]), 2)
            self.assertEqual(int(by_id.loc["00-QB", "anytime_tds"]), 0)
            self.assertEqual(int(by_id.loc["00-WR1", "anytime_tds"]), 1)
            # rushing 1 + receiving 1 + special teams 1 + fumble recovery 1 = 4.
            self.assertEqual(int(by_id.loc["00-ANY", "anytime_tds"]), 4)
            self.assertEqual(int(by_id.loc["00-ANY", "passing_tds"]), 2)

    def test_ingest_roster_map_idempotent(self):
        with tempfile.TemporaryDirectory() as tmp:
            cache = os.path.join(tmp, "cache")
            db_path = os.path.join(tmp, "nfl.db")
            _write_player_fixtures(cache)
            first = data_sync.ingest_roster_map(
                seasons=[2025, 2026], cache_dir=cache, db_path=db_path)
            second = data_sync.ingest_roster_map(
                seasons=[2025, 2026], cache_dir=cache, db_path=db_path)
            self.assertEqual(first, 7)
            self.assertEqual(second, 7)
            self.assertEqual(_count(db_path, "nfl_player_roster_map"), 7)
            df = nfl_db.load_player_roster_map(season=2026, team="MIN", db_path=db_path)
            self.assertEqual(len(df), 5)


class TestCacheTargetsAndPlayersOnly(unittest.TestCase):
    def test_player_cache_urls_present(self):
        targets = {fn: url for fn, url, _s in data_sync.iter_cache_targets([2026])}
        self.assertEqual(
            targets["stats_player_week_2026.parquet"],
            f"{data_sync.NFLVERSE_RELEASE}/stats_player/stats_player_week_2026.parquet")
        self.assertEqual(
            targets["snap_counts_2026.parquet"],
            f"{data_sync.NFLVERSE_RELEASE}/snap_counts/snap_counts_2026.parquet")
        self.assertEqual(
            targets["roster_2026.parquet"],
            f"{data_sync.NFLVERSE_RELEASE}/rosters/roster_2026.parquet")
        for kind in ("passing", "rushing", "receiving"):
            self.assertEqual(
                targets[f"ngs_{kind}.parquet"],
                f"{data_sync.NFLVERSE_RELEASE}/nextgen_stats/ngs_{kind}.parquet")
        only = {fn for fn, _u, _s in data_sync.iter_cache_targets([2026], players_only=True)}
        self.assertNotIn("games.csv", only)
        self.assertNotIn("play_by_play_2026.parquet", only)
        self.assertIn("stats_player_week_2026.parquet", only)
        self.assertIn("ngs_passing.parquet", only)

    def test_players_only_sync_leaves_phase1_empty(self):
        with tempfile.TemporaryDirectory() as tmp:
            cache = os.path.join(tmp, "cache")
            db_path = os.path.join(tmp, "nfl.db")
            _write_player_fixtures(cache)
            summary = data_sync.sync_all(
                seasons=[2026], offline=True, players_only=True,
                cache_dir=cache, db_path=db_path)
            self.assertGreater(summary["player_week_upserted"], 0)
            self.assertEqual(summary["player_week_upserted"], 5)
            for table in ("nfl_games", "nfl_team_week_stats", "nfl_qb_week_stats", "nfl_injuries"):
                self.assertEqual(_count(db_path, table), 0, table)
            self.assertEqual(_count(db_path, "nfl_player_week_stats"), 5)
            self.assertGreater(_count(db_path, "nfl_player_roster_map"), 0)

    def test_players_only_cli_flag(self):
        with tempfile.TemporaryDirectory() as tmp:
            cache = os.path.join(tmp, "cache")
            db_path = os.path.join(tmp, "nfl.db")
            _write_player_fixtures(cache)
            summary = data_sync.main([
                "--offline", "--players-only", "--seasons", "2026",
                "--cache-dir", cache, "--db", db_path,
            ])
            self.assertEqual(summary["player_week_upserted"], 5)
            self.assertEqual(_count(db_path, "nfl_player_week_stats"), 5)


class TestAuditLowPolish(unittest.TestCase):
    def test_canonical_binary_td_line_anchored_to_td_props(self):
        canon = nfl_db._canonical_binary_td_line
        self.assertEqual(canon("Anytime TD"), 0.5)
        self.assertEqual(canon("Anytime Touchdown"), 0.5)
        self.assertEqual(canon("2+ TDs"), 1.5)
        self.assertEqual(canon("3+ TDs"), 2.5)
        self.assertEqual(canon("Player to score 2 or more touchdowns"), 1.5)
        # Non-TD props must never get a canonical binary line.
        self.assertIsNone(canon("Receptions 13+"))
        self.assertIsNone(canon("Receptions 2+"))
        self.assertIsNone(canon("Passing Yards 2+"))
        self.assertIsNone(canon("Anytime"))
        self.assertIsNone(canon(None))
        self.assertIsNone(canon(""))

    def test_save_prop_snapshots_non_td_line_not_canonicalized(self):
        # No canonical line is invented for non-TD props, so a null-line
        # non-TD snapshot cannot be upserted (line is a conflict key).
        with tempfile.TemporaryDirectory() as tmp:
            db_path = os.path.join(tmp, "nfl.db")
            snap = {
                "game_id": "2026_13_CAR_MIN", "season": 2026, "week": 13,
                "snapshot_time": "2026-12-10T12:00:00", "player_id": "00-WR1",
                "player_name": "Justin Jefferson", "team": "MIN", "opponent": "CAR",
                "position": "WR", "bookmaker": "DraftKings",
                "prop_type": "Receptions 2+", "line": None,
                "over_price": -110, "under_price": -110,
                "is_alternate": True, "odds_estimated": False,
            }
            with self.assertRaises(ValueError):
                nfl_db.save_prop_snapshots([snap], db_path=db_path)

    def test_ngs_lookup_normalizes_super_bowl_week_offset(self):
        with tempfile.TemporaryDirectory() as tmp:
            cache = os.path.join(tmp, "cache")
            os.makedirs(cache)
            pd.DataFrame([
                {"season": 2020, "season_type": "POST", "week": 22,
                 "player_gsis_id": "00-SB2020", "avg_time_to_throw": 2.1,
                 "aggressiveness": 1.0, "completion_percentage_above_expectation": 0.5},
                {"season": 2021, "season_type": "POST", "week": 23,
                 "player_gsis_id": "00-SB2021", "avg_time_to_throw": 2.2,
                 "aggressiveness": 2.0, "completion_percentage_above_expectation": 1.5},
                {"season": 2025, "season_type": "POST", "week": 23,
                 "player_gsis_id": "00-SB2025", "avg_time_to_throw": 2.5,
                 "aggressiveness": 5.0, "completion_percentage_above_expectation": 4.5},
                {"season": 2025, "season_type": "REG", "week": 23,
                 "player_gsis_id": "00-REG23", "avg_time_to_throw": 9.9,
                 "aggressiveness": 9.0, "completion_percentage_above_expectation": 9.0},
                {"season": 2025, "season_type": "POST", "week": 21,
                 "player_gsis_id": "00-CONF", "avg_time_to_throw": 3.0,
                 "aggressiveness": 3.0, "completion_percentage_above_expectation": 3.0},
            ]).to_parquet(os.path.join(cache, "ngs_passing.parquet"), index=False)
            exact, generic = data_sync._ngs_lookup(cache, "passing")
            # 2020 NGS SB week 22 -> canonical 21; 2021+ NGS week 23 -> 22.
            self.assertIn((2020, 21, "00-SB2020", "POST"), exact)
            self.assertNotIn((2020, 22, "00-SB2020", "POST"), exact)
            self.assertIn((2021, 22, "00-SB2021", "POST"), exact)
            self.assertIn((2025, 22, "00-SB2025", "POST"), exact)
            self.assertIn((2025, 22, "00-SB2025"), generic)
            # REG weeks are never normalized; other POST weeks untouched.
            self.assertIn((2025, 23, "00-REG23", "REG"), exact)
            self.assertIn((2025, 21, "00-CONF", "POST"), exact)
            self.assertAlmostEqual(exact[(2025, 22, "00-SB2025", "POST")]["ngs_avg_time_to_throw"], 2.5)


if __name__ == "__main__":
    unittest.main()
