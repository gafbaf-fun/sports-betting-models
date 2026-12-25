"""Unit tests for model.nfl.espn_props + clv_tracker prop hook.

Mocked HTTP (or pure parsers) and TemporaryDirectory SQLite DBs only --
nothing here ever touches data/nfl_model.db or writes snapshots with
save_snapshots against production paths.
"""
from __future__ import annotations

import copy
import io
import json
import os
import sys
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from datetime import datetime, timezone
from unittest.mock import patch

import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from model.nfl import espn_props as m
from model.nfl.database import (
    load_odds_snapshots,
    load_prop_snapshots,
    upsert_games,
    upsert_player_roster_map,
    upsert_player_week_stats,
)
from model.nfl.clv_tracker import capture_nfl_odds_snapshot
from model.nfl.data_sync import normalize_nfl_player_name

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SAMPLE_PATH = os.path.join(ROOT, "data", "nfl_cache", "espn_props_probe_sample.json")

COUSINS_REF = (
    "http://sports.core.api.espn.com/v2/sports/football/leagues/nfl/"
    "seasons/2026/athletes/14880?lang=en&region=us"
)
GAME_INFO = {
    "game_id": "2026_14_MIN_NE",
    "espn_event_id": "401873109",
    "season": 2026,
    "week": 14,
    "commence_time": "2026-12-11T01:15:00Z",
    "status": "STATUS_SCHEDULED",
    "home_team": "NE",
    "away_team": "MIN",
    "team_ids": {"16": "MIN", "17": "NE"},
}

NOW = datetime(2026, 12, 10, 18, 0, tzinfo=timezone.utc)


def _ref(espn_id):
    return (
        "http://sports.core.api.espn.com/v2/sports/football/leagues/nfl/"
        f"seasons/2026/athletes/{espn_id}?lang=en&region=us"
    )


def _item(espn_id, type_id, type_name, current_value=None, display=None,
          open_value=None, open_display=None, last="2026-12-10T13:42Z",
          american=None):
    current = {}
    if current_value is not None:
        current = {"target": {"value": current_value,
                              "displayValue": display if display is not None else str(current_value)}}
    opening = {}
    if open_value is not None:
        opening = {"target": {"value": open_value,
                              "displayValue": open_display if open_display is not None else str(open_value)}}
    item = {
        "competition": {"$ref": _ref("401873109").replace("athletes/14880", "competitions/401873109")},
        "athlete": {"$ref": _ref(espn_id)},
        "provider": {"$ref": "http://sports.core.api.espn.com/v2/sports/football/leagues/nfl/casinos/100?lang=en&region=us"},
        "type": {"id": str(type_id), "name": type_name},
        "lastUpdated": last,
        "current": current,
        "open": opening,
    }
    if american is not None:
        item["odds"] = {"american": {"value": american}}
    return item


def _resolved(espn_id, name, gsis, position, team):
    return {
        str(espn_id): {
            "player_id": gsis, "gsis_id": gsis,
            "espn_player_id": str(espn_id), "espn_id": str(espn_id),
            "player_name": name, "full_name": name,
            "position": position, "team": team,
            "espn_team_id": None, "athlete_ref": _ref(espn_id),
        }
    }


COUSINS = _resolved("14880", "Kirk Cousins", "00-0029604", "QB", "MIN")
JEFFERSON = _resolved("4262921", "Justin Jefferson", "00-0036322", "WR", "MIN")
HOLLINS = _resolved("2991662", "Mack Hollins", "00-0033555", "WR", "NE")
DEVITO = _resolved("4240391", "Tommy DeVito", "00-0038476", "QB", "NE")


def _merged(*maps):
    out = {}
    for d in maps:
        out.update(d)
    return out


def _roster_rows():
    return [
        {"season": 2026, "gsis_id": "00-0029604", "espn_id": "14880",
         "full_name": "Kirk Cousins", "position": "QB", "team": "MIN"},
        {"season": 2026, "gsis_id": "00-0036322", "espn_id": "4262921",
         "full_name": "Justin Jefferson", "position": "WR", "team": "MIN"},
        {"season": 2026, "gsis_id": "00-0033555", "espn_id": "2991662",
         "full_name": "Mack Hollins", "position": "WR", "team": "NE"},
        {"season": 2026, "gsis_id": "00-0038476", "espn_id": "4240391",
         "full_name": "Tommy DeVito", "position": "QB", "team": "NE"},
    ]


def _prop_row(**overrides):
    row = {
        "game_id": "2026_14_MIN_NE", "espn_event_id": "401873109",
        "season": 2026, "week": 14, "commence_time": "2027-01-01T01:15:00Z",
        "status": "STATUS_SCHEDULED", "home_team": "NE", "away_team": "MIN",
        "player_id": "00-0029604", "espn_player_id": "14880",
        "player_name": "Kirk Cousins", "position": "QB",
        "team": "MIN", "opponent": "NE", "bookmaker": "DraftKings",
        "prop_type": "Passing Yards", "is_alternate": False, "over_only": False,
        "line": 236.5, "display_line": "236.5", "open_line": 235.5,
        "over_price": -115.0, "under_price": -115.0, "odds_estimated": True,
        "last_updated": "2026-12-10T13:42:00Z",
    }
    row.update(overrides)
    return row


class TestConstants(unittest.TestCase):
    def test_canonical_constants(self):
        self.assertEqual(
            m.NFL_PROP_TYPES,
            ("Passing Yards", "Rushing Yards", "Receiving Yards",
             "Receptions", "Anytime TD", "Passing TDs"),
        )
        self.assertEqual(
            m.ESPN_CORE_NFL_BASE,
            "https://sports.core.api.espn.com/v2/sports/football/leagues/nfl",
        )
        self.assertEqual(m.DEFAULT_MAIN_PROP_ODDS, -115.0)
        self.assertEqual(m.ESPN_MAIN_PROP_TYPES["8"], "Passing Yards")
        self.assertEqual(m.ESPN_MAIN_PROP_TYPES["12"], "Rushing Yards")
        self.assertEqual(m.ESPN_MAIN_PROP_TYPES["13"], "Receiving Yards")
        self.assertEqual(m.ESPN_MAIN_PROP_TYPES["14"], "Receptions")
        self.assertEqual(m.ESPN_MAIN_PROP_TYPES["10"], "Passing TDs")
        self.assertEqual(m.ESPN_MAIN_PROP_TYPES["31"], "Anytime TD")
        self.assertEqual(
            m.ESPN_MILESTONE_PROP_TYPES,
            {"194": "Passing Yards", "196": "Rushing Yards",
             "195": "Receiving Yards", "202": "Receptions", "198": "Passing TDs"},
        )
        self.assertEqual(
            m.NFL_PROP_COLUMNS,
            ["game_id", "espn_event_id", "season", "week", "commence_time",
             "status", "home_team", "away_team", "player_id", "espn_player_id",
             "player_name", "position", "team", "opponent", "bookmaker",
             "prop_type", "is_alternate", "over_only", "line", "display_line",
             "open_line", "over_price", "under_price", "odds_estimated",
             "last_updated"],
        )


class TestEspnPropParsing(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        with open(SAMPLE_PATH, encoding="utf-8") as fh:
            cls.sample = json.load(fh)

    def test_main_ou_deduplication_open_line_and_estimated_odds(self):
        items = [
            _item("14880", "8", "Total Passing Yards (incl. overtime)",
                  236.5, "236.5", 235.5, "235.5"),
            _item("14880", "8", "Total Passing Yards (incl. overtime)",
                  236.5, "236.5", 235.5, "235.5"),
        ]
        rows = m._parse_espn_event_props(items, GAME_INFO, resolved_athletes=COUSINS)
        self.assertEqual(len(rows), 1)
        row = rows[0]
        self.assertEqual(row["line"], 236.5)
        self.assertEqual(row["display_line"], "236.5")
        self.assertEqual(row["open_line"], 235.5)
        self.assertEqual(row["over_price"], -115.0)
        self.assertEqual(row["under_price"], -115.0)
        self.assertTrue(row["odds_estimated"])
        self.assertFalse(row["is_alternate"])
        self.assertFalse(row["over_only"])
        self.assertEqual(row["player_id"], "00-0029604")
        self.assertEqual(row["player_name"], "Kirk Cousins")
        self.assertEqual(row["team"], "MIN")
        self.assertEqual(row["opponent"], "NE")

    def test_main_ou_deduplication_on_real_probe_sample(self):
        items = self.sample["prop_samples_min_at_ne"][
            "8::Total Passing Yards (incl. overtime)"
        ]
        self.assertEqual(len(items), 3)  # Cousins doubled + DeVito single in sample
        rows = m._parse_espn_event_props(
            items, GAME_INFO, resolved_athletes=_merged(COUSINS, DEVITO),
        )
        self.assertEqual(len(rows), 2)
        cousins = [r for r in rows if r["espn_player_id"] == "14880"][0]
        self.assertEqual(cousins["line"], 236.5)
        self.assertEqual(cousins["open_line"], 235.5)

    def test_milestone_normalization_no_fabricated_odds(self):
        items = self.sample["prop_samples_min_at_ne"]["194::Passing Yards Milestones"]
        rows = m._parse_espn_event_props(items, GAME_INFO, resolved_athletes=COUSINS)
        self.assertEqual(len(rows), 3)
        by_line = {r["line"]: r for r in rows}
        first = by_line[159.5]
        self.assertEqual(first["display_line"], "160+")
        self.assertTrue(first["is_alternate"])
        self.assertTrue(first["over_only"])
        self.assertIsNone(first["over_price"])
        self.assertIsNone(first["under_price"])
        self.assertTrue(first["odds_estimated"])
        self.assertIsNone(first["open_line"])  # ESPN open.target is ladder anchor, not rung open
        self.assertEqual(set(by_line), {159.5, 169.5, 179.5})
        # "160+" hits iff actual >= 160 iff actual > 159.5 (no off-by-one).
        self.assertTrue(160 > first["line"])
        self.assertFalse(159 > first["line"])
        self.assertFalse(160 > 160.5)

    def test_anytime_td_and_team_dst_excluded(self):
        items = self.sample["prop_samples_min_at_ne"]["31::Anytime Touchdown Scorer"]
        self.assertEqual(len(items), 3)  # 2 players + 1 team D/ST entry
        rows = m._parse_espn_event_props(
            items, GAME_INFO, resolved_athletes=_merged(COUSINS, HOLLINS),
        )
        self.assertEqual(len(rows), 2)
        for row in rows:
            self.assertEqual(row["prop_type"], "Anytime TD")
            self.assertEqual(row["line"], 0.5)
            self.assertEqual(row["display_line"], "Anytime TD")
            self.assertTrue(row["over_only"])
            self.assertFalse(row["is_alternate"])
            self.assertIsNone(row["over_price"])
            self.assertIsNone(row["under_price"])
            self.assertTrue(row["odds_estimated"])

    def test_real_american_odds_and_milestone_ordering(self):
        items = [
            # Cousins main 235.5: first price -150, second -110.  The 236+
            # milestone (same wager as Over 235.5) is priced -110, so the
            # cross-check must swap: Over=-110, Under=-150.
            _item("14880", "8", "Total Passing Yards (incl. overtime)",
                  235.5, "235.5", 235.5, "235.5", american=-150),
            _item("14880", "8", "Total Passing Yards (incl. overtime)",
                  235.5, "235.5", 235.5, "235.5", american=-110),
            _item("14880", "194", "Passing Yards Milestones",
                  236.0, "236+", 236.0, "236+", american=-110),
            # Jefferson receiving yards pair without a milestone cross-check.
            _item("4262921", "13", "Total Receiving Yards (incl. overtime)",
                  82.5, "82.5", 80.5, "80.5", american=-115),
            _item("4262921", "13", "Total Receiving Yards (incl. overtime)",
                  82.5, "82.5", 80.5, "80.5", american=-105),
        ]
        rows = m._parse_espn_event_props(
            items, GAME_INFO, resolved_athletes=_merged(COUSINS, JEFFERSON),
        )
        main = [r for r in rows if r["prop_type"] == "Passing Yards" and not r["is_alternate"]][0]
        self.assertEqual(main["over_price"], -110.0)
        self.assertEqual(main["under_price"], -150.0)
        self.assertFalse(main["odds_estimated"])

        milestone = [r for r in rows if r["is_alternate"]][0]
        self.assertEqual(milestone["line"], 235.5)
        self.assertEqual(milestone["display_line"], "236+")
        self.assertEqual(milestone["over_price"], -110.0)
        self.assertIsNone(milestone["under_price"])
        self.assertFalse(milestone["odds_estimated"])

        receiving = [r for r in rows if r["prop_type"] == "Receiving Yards"][0]
        self.assertEqual(receiving["over_price"], -115.0)
        self.assertEqual(receiving["under_price"], -105.0)
        self.assertFalse(receiving["odds_estimated"])

    def test_type_name_fallback_and_canonical_filtering(self):
        items = [
            _item("14880", "999", "Total Passing Yards (incl. overtime)", 200.5, "200.5", 199.5, "199.5"),
            _item("14880", "999", "Passing Yards Milestones", 200.0, "200+", 200.0, "200+"),
            _item("14880", "11", "Total Carries (incl. overtime)", 4.5, "4.5", 4.5, "4.5"),
            _item("14880", "32", "Player to score 2 or more touchdowns"),
        ]
        rows = m._parse_espn_event_props(items, GAME_INFO, resolved_athletes=COUSINS)
        self.assertEqual(len(rows), 2)
        by_kind = {(r["prop_type"], r["is_alternate"]) for r in rows}
        self.assertIn(("Passing Yards", False), by_kind)
        self.assertIn(("Passing Yards", True), by_kind)


class TestRosterResolution(unittest.TestCase):
    def setUp(self):
        m._ATHLETE_CACHE.clear()

    def test_zero_http_roster_lookup_and_http_fallback(self):
        unknown_ref = _ref("9999999")
        unknown_payload = {
            "id": "9999999",
            "displayName": "Unknown Player",
            "position": {"abbreviation": "WR"},
            "team": {"abbreviation": "MIN"},
        }
        with tempfile.TemporaryDirectory() as tmp:
            db = os.path.join(tmp, "nfl.db")
            # Older MIN row + newer ATL row for Cousins: team-match must win
            # cleanly when event teams are supplied.
            upsert_player_roster_map([
                {"season": 2026, "gsis_id": "00-newatl", "espn_id": "14880",
                 "full_name": "Kirk Cousins", "position": "QB", "team": "ATL"},
                {"season": 2025, "gsis_id": "00-0029604", "espn_id": "14880",
                 "full_name": "Kirk Cousins", "position": "QB", "team": "MIN"},
            ], db_path=db)
            fetch_mock = patch.object(m, "_try_get_json", return_value=unknown_payload)
            with fetch_mock as try_get:
                resolved = m.resolve_espn_athletes(
                    [COUSINS_REF, unknown_ref], db_path=db,
                    home_team="NE", away_team="MIN",
                )
                # Only the unknown id hits HTTP; Cousins is zero-HTTP.
                self.assertEqual(try_get.call_count, 1)
                self.assertIn("9999999", try_get.call_args.args[0])
                self.assertEqual(resolved["14880"]["gsis_id"], "00-0029604")
                self.assertEqual(resolved["14880"]["player_id"], "00-0029604")
                self.assertEqual(resolved["14880"]["team"], "MIN")
                self.assertEqual(resolved["9999999"]["player_name"], "Unknown Player")
                self.assertEqual(resolved["9999999"]["position"], "WR")
                self.assertIsNone(resolved["9999999"]["player_id"])
                # Second resolution is served from the TTL cache (no HTTP).
                m.resolve_espn_athletes([unknown_ref], db_path=db)
                self.assertEqual(try_get.call_count, 1)

    def test_most_recent_season_first_without_team_hint(self):
        with tempfile.TemporaryDirectory() as tmp:
            db = os.path.join(tmp, "nfl.db")
            upsert_player_roster_map([
                {"season": 2024, "gsis_id": "00-old", "espn_id": "14880",
                 "full_name": "Kirk Cousins", "position": "QB", "team": "MIN"},
                {"season": 2026, "gsis_id": "00-new", "espn_id": "14880",
                 "full_name": "Kirk Cousins", "position": "QB", "team": "ATL"},
            ], db_path=db)
            with patch.object(m, "_try_get_json", side_effect=AssertionError("HTTP called")):
                resolved = m.resolve_espn_athletes([COUSINS_REF], db_path=db)
            self.assertEqual(resolved["14880"]["gsis_id"], "00-new")


def _scoreboard():
    return {
        "season": {"type": 2, "year": 2026},
        "week": {"number": 14, "teamsOnBye": []},
        "events": [{
            "id": "401873109",
            "date": "2027-01-01T01:15Z",
            "status": {"type": {"name": "STATUS_SCHEDULED"}},
            "competitions": [{
                "neutralSite": False,
                "venue": {"indoor": False},
                "competitors": [
                    {"homeAway": "home", "team": {"abbreviation": "NE", "displayName": "New England Patriots", "id": "17"}},
                    {"homeAway": "away", "team": {"abbreviation": "MIN", "displayName": "Minnesota Vikings", "id": "16"}},
                ],
            }],
        }],
    }


class TestFetchEspnNflProps(unittest.TestCase):
    def setUp(self):
        m._ATHLETE_CACHE.clear()

    def _items(self):
        return [
            _item("14880", "8", "Total Passing Yards (incl. overtime)", 236.5, "236.5", 235.5, "235.5"),
            _item("14880", "8", "Total Passing Yards (incl. overtime)", 236.5, "236.5", 235.5, "235.5"),
            _item("14880", "194", "Passing Yards Milestones", 240.0, "240+", 240.0, "240+"),
            _item("4262921", "13", "Total Receiving Yards (incl. overtime)", 82.5, "82.5", 80.5, "80.5"),
            _item("4262921", "31", "Anytime Touchdown Scorer"),
        ]

    def test_fetch_with_seeded_roster_zero_http_and_alternates_flag(self):
        with tempfile.TemporaryDirectory() as tmp:
            db = os.path.join(tmp, "nfl.db")
            upsert_player_roster_map(_roster_rows(), db_path=db)
            with patch.object(m, "fetch_espn_nfl_scoreboard", return_value=_scoreboard()), \
                 patch.object(m, "_fetch_prop_items", return_value={"401873109": self._items()}), \
                 patch.object(m, "_try_get_json", side_effect=AssertionError("HTTP athlete fetch")) as try_get:
                df, label = m.fetch_espn_nfl_props(
                    season=2026, week=14, season_type=2,
                    event_ids=["401873109"], db_path=db, save_snapshots=False,
                )
            try_get.assert_not_called()
            self.assertEqual(label, "ESPN Free")
            self.assertEqual(list(df.columns), m.NFL_PROP_COLUMNS)
            self.assertEqual(len(df), 4)  # main deduped + milestone + receiving + anytime
            self.assertTrue(df["player_id"].notna().all())
            self.assertEqual(set(df["player_name"]), {"Kirk Cousins", "Justin Jefferson"})

            with patch.object(m, "fetch_espn_nfl_scoreboard", return_value=_scoreboard()), \
                 patch.object(m, "_fetch_prop_items", return_value={"401873109": self._items()}):
                df2, _ = m.fetch_espn_nfl_props(
                    season=2026, week=14, season_type=2,
                    event_ids=["401873109"], db_path=db,
                    include_alternates=False, save_snapshots=False,
                )
            self.assertEqual(len(df2), 3)
            self.assertFalse(df2["is_alternate"].any())

    def test_fetch_save_snapshots_writes_pregame_rows_to_temp_db(self):
        with tempfile.TemporaryDirectory() as tmp:
            db = os.path.join(tmp, "nfl.db")
            upsert_player_roster_map(_roster_rows(), db_path=db)
            with patch.object(m, "fetch_espn_nfl_scoreboard", return_value=_scoreboard()), \
                 patch.object(m, "_fetch_prop_items", return_value={"401873109": self._items()}):
                df, _ = m.fetch_espn_nfl_props(
                    season=2026, week=14, season_type=2,
                    event_ids=["401873109"], db_path=db, save_snapshots=True, now=NOW,
                )
            self.assertFalse(df.empty)
            saved = load_prop_snapshots(db_path=db)
            self.assertEqual(len(saved), 4)
            self.assertEqual(set(saved["game_id"]), {"2026_14_MIN_NE"})


class TestOddsApiProps(unittest.TestCase):
    def _payload(self):
        return [{
            "id": "odds123",
            "commence_time": "2026-12-13T18:00:00Z",
            "home_team": "New England Patriots",
            "away_team": "Minnesota Vikings",
            "bookmakers": [
                {"key": "draftkings", "title": "DraftKings", "markets": [
                    {"key": "player_pass_yds", "outcomes": [
                        {"name": "Over", "description": "Kirk Cousins", "price": -115, "point": 236.5},
                        {"name": "Under", "description": "Kirk Cousins", "price": -105, "point": 236.5},
                    ]},
                    {"key": "player_pass_yds_alternate", "outcomes": [
                        {"name": "Over", "description": "Kirk Cousins", "price": -110, "point": 249.5},
                        {"name": "Under", "description": "Kirk Cousins", "price": -110, "point": 249.5},
                    ]},
                    {"key": "player_anytime_td", "outcomes": [
                        {"name": "Justin Jefferson", "price": 120},
                    ]},
                ]},
                {"key": "fanduel", "title": "FanDuel", "markets": [
                    {"key": "player_pass_yds", "outcomes": [
                        {"name": "Over", "description": "Kirk Cousins", "price": -105, "point": 236.5},
                        {"name": "Under", "description": "Kirk Cousins", "price": -115, "point": 236.5},
                    ]},
                    {"key": "player_reception_yds", "outcomes": [
                        {"name": "Over", "description": "Justin Jefferson", "price": -110, "point": 82.5},
                        {"name": "Under", "description": "Justin Jefferson", "price": -110, "point": 82.5},
                    ]},
                ]},
            ],
        }]

    def test_multi_book_parser_real_odds_and_best_lines(self):
        with tempfile.TemporaryDirectory() as tmp:
            db = os.path.join(tmp, "nfl.db")
            upsert_player_roster_map(_roster_rows(), db_path=db)
            with patch.object(m, "_fetch_odds_api_json", return_value=self._payload()):
                df, label = m.fetch_odds_api_nfl_props(
                    api_key="test-key-123", db_path=db,
                    season=2026, week=14, season_type=2,
                )
            self.assertEqual(label, "The Odds API")
            self.assertEqual(len(df), 5)
            self.assertFalse(df["odds_estimated"].any())  # real prices only
            self.assertEqual(set(df["game_id"]), {"2026_14_MIN_NE"})
            cousins = df[df["player_id"] == "00-0029604"]
            self.assertTrue((cousins["player_name"] == "Kirk Cousins").all())

            anytime = df[df["prop_type"] == "Anytime TD"].iloc[0]
            self.assertEqual(anytime["line"], 0.5)
            self.assertEqual(anytime["display_line"], "Anytime TD")
            self.assertTrue(anytime["over_only"])
            self.assertEqual(anytime["over_price"], 120.0)
            self.assertEqual(anytime["player_id"], "00-0036322")

            alternate = df[(df["prop_type"] == "Passing Yards") & (df["is_alternate"])].iloc[0]
            self.assertEqual(alternate["line"], 249.5)
            self.assertFalse(alternate["over_only"])  # Odds API alts are two-sided O/U

            best = m.best_lines_by_player_prop(df)
            row = best[
                (best["player_id"] == "00-0029604")
                & (best["prop_type"] == "Passing Yards")
                & (best["line"] == 236.5)
            ].iloc[0]
            self.assertEqual(row["best_over_price"], -105.0)
            self.assertEqual(row["best_over_book"], "FanDuel")
            self.assertEqual(row["over_price"], -105.0)
            self.assertEqual(row["best_under_price"], -105.0)
            self.assertEqual(row["best_under_book"], "DraftKings")
            self.assertEqual(row["under_price"], -105.0)

    def test_placeholder_key_returns_empty_without_http(self):
        with patch.object(m, "ODDS_API_KEY", "your_odds_api_key_here"), \
             patch.object(m.config, "ODDS_API_KEY", "your_odds_api_key_here"), \
             patch.dict(os.environ, {"ODDS_API_KEY": "your_odds_api_key_here"}), \
             patch.object(m, "_fetch_odds_api_json", side_effect=AssertionError("HTTP called")):
            df, _ = m.fetch_odds_api_nfl_props(api_key="your_odds_api_key_here")
        self.assertTrue(df.empty)
        self.assertEqual(list(df.columns), m.NFL_PROP_COLUMNS)
        self.assertFalse(m._is_valid_odds_api_key("your_odds_api_key_here"))
        self.assertFalse(m._is_valid_odds_api_key(None))
        self.assertFalse(m._is_valid_odds_api_key(""))

    def test_best_lines_empty_and_single_book(self):
        self.assertTrue(m.best_lines_by_player_prop(pd.DataFrame()).empty)
        self.assertTrue(m.best_lines_by_player_prop(None).empty)
        one = pd.DataFrame([_prop_row(over_price=-120.0, under_price=-100.0)])
        best = m.best_lines_by_player_prop(one)
        self.assertEqual(len(best), 1)
        self.assertEqual(best.iloc[0]["best_over_book"], "DraftKings")
        self.assertEqual(best.iloc[0]["over_price"], -120.0)


class TestUnifiedFetch(unittest.TestCase):
    def _with_patches(self, config_source, key):
        return (
            patch.object(m, "ODDS_API_KEY", key),
            patch.object(m.config, "ODDS_API_KEY", key),
            patch.dict(os.environ, {"ODDS_API_KEY": key or ""}),
            patch.object(m, "ODDS_SOURCE", config_source),
            patch.object(m.config, "ODDS_SOURCE", config_source),
        )

    def test_auto_espn_when_source_is_espn_even_with_key(self):
        empty = pd.DataFrame(columns=m.NFL_PROP_COLUMNS)
        patches = self._with_patches("espn", "valid-test-key")
        for p in patches:
            p.start()
        try:
            with patch.object(m, "fetch_espn_nfl_props", return_value=(empty, "ESPN Free")) as espn_fetch, \
                 patch.object(m, "fetch_odds_api_nfl_props") as odds_fetch:
                df, label = m.fetch_nfl_player_props(source="auto")
        finally:
            for p in reversed(patches):
                p.stop()
        espn_fetch.assert_called_once()
        odds_fetch.assert_not_called()
        self.assertEqual(label, "ESPN Free")

    def test_auto_odds_api_when_key_valid_and_source_not_espn(self):
        empty = pd.DataFrame(columns=m.NFL_PROP_COLUMNS)
        patches = self._with_patches("odds_api", "valid-test-key")
        for p in patches:
            p.start()
        try:
            with patch.object(m, "fetch_espn_nfl_props") as espn_fetch, \
                 patch.object(m, "fetch_odds_api_nfl_props", return_value=(empty, "The Odds API")) as odds_fetch:
                df, label = m.fetch_nfl_player_props(source="auto")
        finally:
            for p in reversed(patches):
                p.stop()
        odds_fetch.assert_called_once()
        espn_fetch.assert_not_called()
        self.assertEqual(label, "The Odds API")

    def test_auto_espn_when_key_is_placeholder(self):
        empty = pd.DataFrame(columns=m.NFL_PROP_COLUMNS)
        patches = self._with_patches("odds_api", "your_odds_api_key_here")
        for p in patches:
            p.start()
        try:
            with patch.object(m, "fetch_espn_nfl_props", return_value=(empty, "ESPN Free")) as espn_fetch, \
                 patch.object(m, "fetch_odds_api_nfl_props") as odds_fetch:
                df, label = m.fetch_nfl_player_props(source="auto", api_key="your_odds_api_key_here")
        finally:
            for p in reversed(patches):
                p.stop()
        espn_fetch.assert_called_once()
        odds_fetch.assert_not_called()

    def test_save_snapshots_filters_to_pregame_only(self):
        rows = [
            _prop_row(line=236.5),  # pre-game: scheduled + future
            _prop_row(line=240.5, status="STATUS_IN_PROGRESS"),
            _prop_row(line=230.5, commence_time="2026-12-01T01:00:00Z"),  # kicked off
            _prop_row(line=220.5, status="STATUS_FINAL"),
        ]
        frame = pd.DataFrame(rows, columns=m.NFL_PROP_COLUMNS)
        with tempfile.TemporaryDirectory() as tmp:
            db = os.path.join(tmp, "nfl.db")
            with patch.object(m, "fetch_espn_nfl_props", return_value=(frame, "ESPN Free")) as espn_fetch:
                df, label = m.fetch_nfl_player_props(
                    source="espn", save_snapshots=True, db_path=db, now=NOW,
                )
            self.assertFalse(espn_fetch.call_args.kwargs["save_snapshots"])
            self.assertEqual(len(df), 4)  # fetch returns everything fetched...
            saved = load_prop_snapshots(db_path=db)
            self.assertEqual(len(saved), 1)  # ...but only pre-game rows are saved
            self.assertEqual(saved.iloc[0]["line"], 236.5)


def _box_summary(players):
    return {"boxscore": {"players": players}}


def _team_block(abbrev, categories):
    return {"team": {"abbreviation": abbrev}, "statistics": categories}


def _category(name, keys, labels, athletes):
    return {"name": name, "keys": keys, "labels": labels, "athletes": athletes}


def _athlete(espn_id, name, stats):
    return {"athlete": {"id": str(espn_id), "displayName": name}, "stats": stats}


class TestBoxscoreSettlement(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        with open(SAMPLE_PATH, encoding="utf-8") as fh:
            cls.sample = json.load(fh)
        cls.players = cls.sample["boxscore_settlement_sample_kc_at_lar"]

    def test_week13_sample_mahomes_walker_downs(self):
        lookup = m.parse_espn_nfl_player_boxscore(_box_summary(self.players))
        mahomes = lookup["3139477"]
        self.assertEqual(mahomes["passing_yards"], 315)
        self.assertEqual(mahomes["passing_tds"], 0)
        self.assertEqual(mahomes["completions"], 28)
        self.assertEqual(mahomes["attempts"], 43)
        self.assertEqual(mahomes["interceptions"], 2)
        self.assertEqual(mahomes["anytime_tds"], 0)
        self.assertTrue(mahomes["active_in_boxscore"])

        walker = lookup["4567048"]
        self.assertEqual(walker["rushing_yards"], 60)
        self.assertEqual(walker["rushing_tds"], 1)
        self.assertEqual(walker["anytime_tds"], 1)
        self.assertEqual(walker["carries"], 20)

        downs = lookup[normalize_nfl_player_name("Josh Downs")]
        self.assertEqual(downs["receptions"], 8)
        self.assertEqual(downs["receiving_yards"], 86)
        self.assertEqual(downs["anytime_tds"], 0)
        self.assertEqual(downs["targets"], 10)

        # Lookup is also keyed by normalized name.
        self.assertIs(lookup[normalize_nfl_player_name("Patrick Mahomes")], mahomes)

        result = m.extract_player_prop_actual(
            lookup, "Passing Yards", espn_id="3139477",
        )
        self.assertEqual(result["actual"], 315.0)
        self.assertFalse(result["dnp"])
        anytime = m.extract_player_prop_actual(
            lookup, "Anytime TD", player_name="Kenneth Walker III",
        )
        self.assertEqual(anytime["actual"], 1.0)
        mahomes_anytime = m.extract_player_prop_actual(
            lookup, "Anytime TD", espn_id="3139477",
        )
        self.assertEqual(mahomes_anytime["actual"], 0.0)
        self.assertFalse(mahomes_anytime["dnp"])

    def test_labels_fallback_when_keys_missing(self):
        players = copy.deepcopy(self.players)
        for team in players:
            for category in team["statistics"]:
                category.pop("keys", None)
        lookup = m.parse_espn_nfl_player_boxscore(_box_summary(players))
        self.assertEqual(lookup["3139477"]["passing_yards"], 315)
        self.assertEqual(lookup["4567048"]["rushing_yards"], 60)
        self.assertEqual(lookup["4688813"]["receiving_yards"], 86)

    def test_players_list_directly_and_empty_summary(self):
        lookup = m.parse_espn_nfl_player_boxscore(self.players)
        self.assertEqual(lookup["3139477"]["passing_yards"], 315)
        self.assertEqual(m.parse_espn_nfl_player_boxscore({}), {})
        self.assertEqual(m.parse_espn_nfl_player_boxscore(None), {})
        missing = m.extract_player_prop_actual({}, "Passing Yards", espn_id="1")
        self.assertIsNone(missing["actual"])
        self.assertTrue(missing["dnp"])
        self.assertIsNone(missing["stats"])

    def test_fumble_recovery_and_defensive_int_no_double_count(self):
        summary = _box_summary([_team_block("KC", [
            _category("defensive",
                      ["totalTackles", "defensiveTouchdowns"], ["TOT", "TD"],
                      [_athlete("111", "Defender A", ["5", "1"])]),
            _category("interceptions",
                      ["interceptions", "interceptionYards", "interceptionTouchdowns"],
                      ["INT", "YDS", "TD"],
                      [_athlete("111", "Defender A", ["1", "20", "1"])]),
            _category("rushing",
                      ["rushingAttempts", "rushingYards", "yardsPerRushAttempt",
                       "rushingTouchdowns", "longRushing"],
                      ["CAR", "YDS", "AVG", "TD", "LONG"],
                      [_athlete("333", "Player Cee", ["1", "0", "0.0", "0", "0"]),
                       _athlete("444", "Player Dee", ["0", "0", "0.0", "0", "0"])]),
            _category("fumbles",
                      ["fumbles", "fumblesLost", "fumblesRecovered"], ["FUM", "LOST", "REC"],
                      [_athlete("333", "Player Cee", ["1", "0", "1"])]),
        ])])
        summary["scoringPlays"] = [
            {"text": "Player Cee 0 Yd Fumble Recovery (Touchdown)",
             "type": {"text": "Fumble Recovery Touchdown"},
             "scoringType": {"name": "touchdown"},
             "team": {"abbreviation": "KC"}},
            {"text": "Player Dee fumble recovery touchdown",
             "type": {"text": "Fumble Recovery Touchdown"},
             "scoringType": {"name": "touchdown"},
             "participants": [{"athlete": {"id": "444", "displayName": "Player Dee"}}],
             "team": {"abbreviation": "KC"}},
            {"text": "Defender A 20 Yd Fumble Return",
             "type": {"text": "Fumble Recovery Touchdown"},
             "scoringType": {"name": "touchdown"},
             "team": {"abbreviation": "KC"}},
        ]
        lookup = m.parse_espn_nfl_player_boxscore(summary)

        defender = lookup["111"]
        self.assertEqual(defender["defensive_tds"], 1)
        self.assertEqual(defender["interception_tds"], 1)
        # INT TD is a subset of defensive TDs: never summed.
        self.assertEqual(defender["anytime_tds"], 1)
        # The fumble play is that same defensive TD: not double-counted.
        self.assertEqual(defender["fumble_recovery_scoring_plays"], 1)
        self.assertEqual(defender["fumble_recovery_tds"], 0)

        cee = lookup["333"]
        self.assertEqual(cee["fumble_recovery_tds"], 1)
        self.assertEqual(cee["anytime_tds"], 1)
        result = m.extract_player_prop_actual(lookup, "Anytime TD", espn_id="333")
        self.assertEqual(result["actual"], 1.0)
        self.assertFalse(result["dnp"])

        dee = lookup["444"]
        self.assertEqual(dee["fumble_recovery_tds"], 1)
        self.assertEqual(dee["anytime_tds"], 1)

    def test_dnp_vs_active_zero(self):
        summary = _box_summary([_team_block("KC", [
            _category("receiving",
                      ["receptions", "receivingYards", "yardsPerReception",
                       "receivingTouchdowns", "longReception", "receivingTargets"],
                      ["REC", "YDS", "AVG", "TD", "LONG", "TGTS"],
                      [_athlete("555", "Active Zero", ["0", "0", "0.0", "0", "0", "0"]),
                       _athlete("777", "Reserve Zero", ["0", "0", "0.0", "0", "0", "0"]),
                       _athlete("888", "Played Well", ["2", "30", "15.0", "0", "20", "3"])]),
        ])])
        summary["injuries"] = [{
            "team": {"abbreviation": "KC"},
            "injuries": [
                {"status": "Out", "athlete": {"id": "666", "displayName": "Hurt Player"}},
                {"status": "Injured Reserve", "athlete": {"id": "777", "displayName": "Reserve Zero"}},
                {"status": "Questionable", "athlete": {"id": "888", "displayName": "Played Well"}},
            ],
        }]
        lookup = m.parse_espn_nfl_player_boxscore(summary)

        active_zero = m.extract_player_prop_actual(
            lookup, "Receiving Yards", player_name="Active Zero",
        )
        self.assertEqual(active_zero["actual"], 0.0)
        self.assertFalse(active_zero["dnp"])
        self.assertFalse(active_zero["stats"]["listed_out"])
        self.assertTrue(active_zero["stats"]["active_in_boxscore"])

        hurt = m.extract_player_prop_actual(lookup, "Receiving Yards", espn_id="666")
        self.assertIsNone(hurt["actual"])
        self.assertTrue(hurt["dnp"])
        self.assertTrue(hurt["stats"]["listed_out"])
        self.assertFalse(hurt["stats"]["active_in_boxscore"])
        self.assertEqual(hurt["stats"]["injury_status"], "Out")

        reserve = m.extract_player_prop_actual(lookup, "Receptions", espn_id="777")
        self.assertIsNone(reserve["actual"])
        self.assertTrue(reserve["dnp"])
        self.assertTrue(reserve["stats"]["listed_out"])

        played = m.extract_player_prop_actual(lookup, "Receiving Yards", espn_id="888")
        self.assertEqual(played["actual"], 30.0)
        self.assertFalse(played["dnp"])
        self.assertFalse(played["stats"]["listed_out"])

    def test_boxscore_gsis_resolution_via_roster_map(self):
        # Cousins is in the seeded roster map: his boxscore entry must be
        # resolvable by gsis_id as well as by espn_id / normalized name.
        custom = _box_summary([_team_block("MIN", [
            _category("passing",
                      ["completions/passingAttempts", "passingYards",
                       "yardsPerPassAttempt", "passingTouchdowns", "interceptions",
                       "sacks-sackYardsLost", "adjQBR", "QBRating"],
                      ["C/ATT", "YDS", "AVG", "TD", "INT", "SACKS", "QBR", "RTG"],
                      [_athlete("14880", "Kirk Cousins",
                                ["20/30", "250", "8.3", "2", "0", "0-0", "90.0", "110.0"])]),
        ])])
        with tempfile.TemporaryDirectory() as tmp:
            db = os.path.join(tmp, "nfl.db")
            upsert_player_roster_map(_roster_rows(), db_path=db)
            lookup2 = m.parse_espn_nfl_player_boxscore(custom, db_path=db)
        cousins = lookup2["00-0029604"]
        self.assertEqual(cousins["espn_player_id"], "14880")
        self.assertEqual(cousins["passing_yards"], 250)
        self.assertEqual(cousins["passing_tds"], 2)
        self.assertEqual(cousins["anytime_tds"], 0)
        result = m.extract_player_prop_actual(
            lookup2, "Passing TDs", player_id="00-0029604",
        )
        self.assertEqual(result["actual"], 2.0)

    def test_fetch_boxscores_per_event(self):
        summary = _box_summary(self.players)
        with patch.object(m, "fetch_espn_nfl_event_details", return_value=[summary]) as fetch:
            out = m.fetch_espn_nfl_player_boxscores(["401873096"], roster_map=[])
        fetch.assert_called_once_with(["401873096"])
        self.assertEqual(out["401873096"]["3139477"]["passing_yards"], 315)


def _clv_odds_row(market="spreads", **extra):
    row = {
        "game_id": "2026_14_MIN_NE", "espn_event_id": "401873109",
        "season": 2026, "week": 14, "commence_time": "2026-12-15T01:15:00Z",
        "home_team": "NE", "away_team": "MIN", "bookmaker": "DraftKings",
        "market_type": market, "home_price": -110, "away_price": -110,
        "spread_point": -3.0, "total_point": None, "status": "STATUS_SCHEDULED",
    }
    row.update(extra)
    return row


class TestClvPropHook(unittest.TestCase):
    def _pregame_frame(self):
        return pd.DataFrame([_clv_odds_row("spreads"), _clv_odds_row("totals", total_point=44.5)])

    def test_with_props_success_counts_rows_and_passes_kwargs(self):
        props = pd.DataFrame([
            _prop_row(commence_time="2026-12-15T01:15:00Z"),
            _prop_row(line=82.5, prop_type="Receiving Yards", commence_time="2026-12-15T01:15:00Z"),
        ], columns=m.NFL_PROP_COLUMNS)
        with tempfile.TemporaryDirectory() as tmp:
            db = os.path.join(tmp, "nfl.db")
            with patch("model.nfl.clv_tracker.fetch_nfl_player_props",
                       return_value=(props, "ESPN Free")) as fetch_props:
                summary = capture_nfl_odds_snapshot(
                    odds_df=self._pregame_frame(), db_path=db, now=NOW,
                    with_predictions=False, with_props=True,
                )
            fetch_props.assert_called_once()
            kwargs = fetch_props.call_args.kwargs
            self.assertEqual(kwargs["event_ids"], ["401873109"])
            self.assertTrue(kwargs["include_alternates"])
            self.assertFalse(kwargs["include_completed"])
            self.assertTrue(kwargs["save_snapshots"])
            self.assertEqual(kwargs["db_path"], db)
            self.assertEqual(summary["prop_rows_saved"], 2)
            self.assertEqual(summary["odds_rows_saved"], 2)
            self.assertEqual(len(load_odds_snapshots(db_path=db)), 2)

    def test_with_props_failure_is_isolated(self):
        with tempfile.TemporaryDirectory() as tmp:
            db = os.path.join(tmp, "nfl.db")
            stderr = io.StringIO()
            with patch("model.nfl.clv_tracker.fetch_nfl_player_props",
                       side_effect=RuntimeError("prop pages 404")):
                with redirect_stderr(stderr):
                    summary = capture_nfl_odds_snapshot(
                        odds_df=self._pregame_frame(), db_path=db, now=NOW,
                        with_predictions=False, with_props=True,
                    )
            self.assertEqual(summary["prop_rows_saved"], 0)
            self.assertEqual(summary["odds_rows_saved"], 2)
            self.assertEqual(len(load_odds_snapshots(db_path=db)), 2)
            self.assertIn("prop pages 404", stderr.getvalue())

    def test_without_props_never_calls_fetcher(self):
        with tempfile.TemporaryDirectory() as tmp:
            db = os.path.join(tmp, "nfl.db")
            with patch("model.nfl.clv_tracker.fetch_nfl_player_props") as fetch_props:
                summary = capture_nfl_odds_snapshot(
                    odds_df=self._pregame_frame(), db_path=db, now=NOW,
                    with_predictions=False,
                )
            fetch_props.assert_not_called()
            self.assertEqual(summary["prop_rows_saved"], 0)

    def test_with_props_and_no_pregame_events_skips_fetch(self):
        live = pd.DataFrame([_clv_odds_row(status="STATUS_IN_PROGRESS")])
        with tempfile.TemporaryDirectory() as tmp:
            db = os.path.join(tmp, "nfl.db")
            with patch("model.nfl.clv_tracker.fetch_nfl_player_props") as fetch_props:
                summary = capture_nfl_odds_snapshot(
                    odds_df=live, db_path=db, now=NOW,
                    with_predictions=False, with_props=True,
                )
            fetch_props.assert_not_called()
            self.assertEqual(summary["prop_rows_saved"], 0)
            self.assertEqual(summary["odds_rows_saved"], 0)

    def test_cli_with_props_flag(self):
        from model.nfl import clv_tracker
        fake_summary = {
            "snapshot_time": "2026-12-10T00:00:00+00:00", "season": 2026, "week": 14,
            "games_captured": 1, "odds_rows_saved": 3, "predictions_saved": 0,
            "prop_rows_saved": 5, "live_rows_skipped": 0,
        }
        stdout = io.StringIO()
        with patch.object(clv_tracker, "capture_nfl_odds_snapshot", return_value=fake_summary) as capture, \
             redirect_stdout(stdout):
            code = clv_tracker.main(["--capture", "--with-props", "--quiet", "--db-path", "x.db"])
        self.assertEqual(code, 0)
        capture.assert_called_once()
        self.assertTrue(capture.call_args.kwargs["with_props"])


class TestAuditH1InjuryStubOverwrite(unittest.TestCase):
    def _maye_like_summary(self):
        summary = _box_summary([_team_block("NE", [
            _category("passing",
                      ["completions/passingAttempts", "passingYards", "passingTouchdowns"],
                      ["C/ATT", "YDS", "TD"],
                      [_athlete("4431452", "Drake Maye", ["26/34", "374", "4"])]),
            _category("rushing",
                      ["rushingAttempts", "rushingYards", "rushingTouchdowns"],
                      ["CAR", "YDS", "TD"],
                      [_athlete("4431452", "Drake Maye", ["7", "25", "1"])]),
            _category("receiving",
                      ["receptions", "receivingYards", "receivingTouchdowns", "receivingTargets"],
                      ["REC", "YDS", "TD", "TGTS"],
                      [_athlete("777", "Reserve Zero", ["0", "0", "0", "0"])]),
        ])])
        summary["injuries"] = [{
            "team": {"abbreviation": "NE"},
            "injuries": [
                {"status": "Out", "athlete": {"id": "4431452", "displayName": "Drake Maye"}},
                {"status": "Out", "athlete": {"id": "666", "displayName": "Hurt Player"}},
                {"status": "Injured Reserve", "athlete": {"id": "777", "displayName": "Reserve Zero"}},
            ],
        }]
        return summary

    def test_injury_out_map_stores_espn_id(self):
        out = m._injury_out_map(self._maye_like_summary())
        entry = out["4431452"]
        self.assertEqual(entry["espn_id"], "4431452")
        self.assertIs(out["name:drakemaye"], entry)
        self.assertEqual(out["name:drakemaye"]["espn_id"], "4431452")

    def test_boxscore_player_not_overwritten_by_injury_stub(self):
        lookup = m.parse_espn_nfl_player_boxscore(self._maye_like_summary())
        maye = lookup["4431452"]
        self.assertEqual(maye["passing_yards"], 374)
        self.assertEqual(maye["passing_tds"], 4)
        self.assertEqual(maye["rushing_tds"], 1)
        self.assertTrue(maye["active_in_boxscore"])
        self.assertFalse(maye["listed_out"])
        self.assertFalse(maye["dnp"])
        # Single stats dict under every key (no duplicate stub).
        self.assertIs(lookup[normalize_nfl_player_name("Drake Maye")], maye)
        result = m.extract_player_prop_actual(lookup, "Passing Yards", espn_id="4431452")
        self.assertEqual(result["actual"], 374.0)
        self.assertFalse(result["dnp"])
        rush = m.extract_player_prop_actual(lookup, "Rushing Yards", player_name="Drake Maye")
        self.assertEqual(rush["actual"], 25.0)

    def test_reserve_zero_and_stub_only_still_dnp(self):
        lookup = m.parse_espn_nfl_player_boxscore(self._maye_like_summary())
        reserve = m.extract_player_prop_actual(lookup, "Receiving Yards", espn_id="777")
        self.assertIsNone(reserve["actual"])
        self.assertTrue(reserve["dnp"])
        self.assertTrue(reserve["stats"]["listed_out"])
        hurt = m.extract_player_prop_actual(lookup, "Receiving Yards", espn_id="666")
        self.assertIsNone(hurt["actual"])
        self.assertTrue(hurt["dnp"])
        self.assertFalse(hurt["stats"]["active_in_boxscore"])


class TestAuditH2DbSnapsZeroStatPlayers(unittest.TestCase):
    def _seed_snap_db(self, tmp):
        db = os.path.join(tmp, "nfl.db")
        upsert_player_week_stats([
            {"game_id": "2026_13_CIN_CLE", "season": 2026, "week": 13, "season_type": "REG",
             "player_id": "00-WHITE", "player_display_name": "Blake Whiteheart",
             "player_name": "B.Whiteheart", "position": "TE", "team": "CLE",
             "opponent": "CIN", "espn_id": "4362018",
             "offense_snaps": 26.0, "st_snaps": 15.0},
            {"game_id": "2026_13_CIN_CLE", "season": 2026, "week": 13, "season_type": "REG",
             "player_id": "00-STONLY", "player_display_name": "Special Telegram",
             "player_name": "S.Telegram", "position": "WR", "team": "CLE",
             "opponent": "CIN", "espn_id": "9999",
             "offense_snaps": 0.0, "st_snaps": 12.0},
            {"game_id": "2026_13_CIN_CLE", "season": 2026, "week": 13, "season_type": "REG",
             "player_id": "00-NOSNAP", "player_display_name": "No Snap Player",
             "player_name": "N.Player", "position": "WR", "team": "CLE",
             "opponent": "CIN", "espn_id": "8888",
             "offense_snaps": 0.0, "st_snaps": 0.0},
        ], db_path=db)
        return db

    def _summary_with_header(self):
        summary = _box_summary([_team_block("CLE", [
            _category("receiving", ["receptions", "receivingYards", "receivingTargets"],
                      ["REC", "YDS", "TGTS"],
                      [_athlete("111", "Some Receiver", ["2", "20", "3"])]),
        ])])
        summary["header"] = {
            "id": "401873097",
            "season": {"year": 2026, "type": 2},
            "week": 13,
            "competitions": [{"competitors": [
                {"homeAway": "home", "team": {"abbreviation": "CLE", "id": "5"}},
                {"homeAway": "away", "team": {"abbreviation": "CIN", "id": "4"}},
            ]}],
        }
        summary["injuries"] = [{
            "team": {"abbreviation": "CLE"},
            "injuries": [
                {"status": "Out", "athlete": {"id": "8888", "displayName": "No Snap Player"}},
            ],
        }]
        return summary

    def test_parse_with_db_and_game_id_resolves_zero_stat_snap_players(self):
        with tempfile.TemporaryDirectory() as tmp:
            db = self._seed_snap_db(tmp)
            lookup = m.parse_espn_nfl_player_boxscore(
                self._summary_with_header(), db_path=db, game_id="2026_13_CIN_CLE",
            )
            whiteheart = m.extract_player_prop_actual(
                lookup, "Receiving Yards", player_name="Blake Whiteheart",
            )
            self.assertEqual(whiteheart["actual"], 0.0)
            self.assertFalse(whiteheart["dnp"])
            self.assertTrue(whiteheart["stats"]["played_snaps"])
            self.assertTrue(whiteheart["stats"]["active_in_boxscore"])
            st_only = m.extract_player_prop_actual(
                lookup, "Receiving Yards", espn_id="9999",
            )
            self.assertEqual(st_only["actual"], 0.0)
            self.assertFalse(st_only["dnp"])
            # Zero snaps + listed Out: still VOID.
            nosnap = m.extract_player_prop_actual(
                lookup, "Receiving Yards", player_name="No Snap Player",
            )
            self.assertIsNone(nosnap["actual"])
            self.assertTrue(nosnap["dnp"])

    def test_parse_auto_derives_game_id_from_header(self):
        with tempfile.TemporaryDirectory() as tmp:
            db = self._seed_snap_db(tmp)
            lookup = m.parse_espn_nfl_player_boxscore(
                self._summary_with_header(), roster_map=[], db_path=db,
            )
            result = m.extract_player_prop_actual(
                lookup, "Receiving Yards", player_name="Blake Whiteheart",
            )
            self.assertEqual(result["actual"], 0.0)
            self.assertFalse(result["dnp"])

    def test_without_db_path_unknown_player_still_void(self):
        lookup = m.parse_espn_nfl_player_boxscore(self._summary_with_header())
        result = m.extract_player_prop_actual(
            lookup, "Receiving Yards", player_name="Blake Whiteheart",
        )
        self.assertIsNone(result["actual"])
        self.assertTrue(result["dnp"])

    def test_extract_fallback_with_db_path_and_game_id(self):
        with tempfile.TemporaryDirectory() as tmp:
            db = self._seed_snap_db(tmp)
            lookup = m.parse_espn_nfl_player_boxscore(self._summary_with_header())
            self.assertIsNone(m.extract_player_prop_actual(
                lookup, "Receiving Yards", player_name="Blake Whiteheart",
            )["actual"])
            result = m.extract_player_prop_actual(
                lookup, "Receiving Yards", player_name="Blake Whiteheart",
                db_path=db, game_id="2026_13_CIN_CLE",
            )
            self.assertEqual(result["actual"], 0.0)
            self.assertFalse(result["dnp"])


class TestAuditM1FumbleReturnTdDedup(unittest.TestCase):
    def test_type_text_non_fumble_td_wins_over_play_text(self):
        for type_text in (
            "Rushing Touchdown", "Passing Touchdown", "Receiving Touchdown",
            "Interception Return Touchdown", "Kickoff Return Touchdown",
            "Punt Return Touchdown",
        ):
            play = {
                "type": {"text": type_text},
                "text": "Some Player fumbled into the end zone touchdown",
                "scoringType": {"name": "touchdown"},
            }
            self.assertFalse(m._is_fumble_recovery_td(play), type_text)
        own = {
            "type": {"text": "Fumble Recovery (Own)"},
            "text": "Eric Saubert 13 Yd pass from Sam Darnold (Kick)",
            "scoringType": {"name": "touchdown"},
        }
        self.assertTrue(m._is_fumble_recovery_td(own))
        self.assertTrue(m._is_own_fumble_recovery_td(own))

    def test_own_fumble_already_in_receiving_td_not_double_counted(self):
        summary = _box_summary([_team_block("SEA", [
            _category("receiving",
                      ["receptions", "receivingYards", "receivingTouchdowns", "receivingTargets"],
                      ["REC", "YDS", "TD", "TGTS"],
                      [_athlete("2975863", "Eric Saubert", ["1", "13", "1", "2"])]),
        ])])
        summary["scoringPlays"] = [{
            "type": {"id": "9", "text": "Fumble Recovery (Own)"},
            "text": "Eric Saubert 13 Yd pass from Sam Darnold (Jason Myers Kick)",
            "scoringType": {"name": "touchdown"},
            "team": {"abbreviation": "SEA"},
        }]
        lookup = m.parse_espn_nfl_player_boxscore(summary)
        saubert = lookup["2975863"]
        self.assertEqual(saubert["receiving_tds"], 1)
        self.assertEqual(saubert["fumble_recovery_scoring_plays"], 1)
        self.assertEqual(saubert["fumble_recovery_tds"], 0)
        self.assertEqual(saubert["anytime_tds"], 1)

    def test_kick_return_td_not_double_counted_with_defensive(self):
        summary = _box_summary([_team_block("LV", [
            _category("defensive", ["defensiveTouchdowns"], ["TD"],
                      [_athlete("4366963", "Dylan Laube", ["1"])]),
            _category("kickReturns",
                      ["kickReturns", "kickReturnYards", "kickReturnTouchdowns"],
                      ["NO", "YDS", "TD"],
                      [_athlete("4366963", "Dylan Laube", ["3", "144", "1"])]),
        ])])
        summary["scoringPlays"] = [{
            "type": {"id": "32", "text": "Kickoff Return Touchdown"},
            "text": "Dylan Laube 95 Yd Kickoff Return (Matt Gay Kick)",
            "scoringType": {"name": "touchdown"},
            "team": {"abbreviation": "LV"},
        }]
        lookup = m.parse_espn_nfl_player_boxscore(summary)
        laube = lookup["4366963"]
        self.assertEqual(laube["kick_return_tds"], 1)
        self.assertEqual(laube["defensive_tds"], 1)
        self.assertEqual(laube["anytime_tds"], 1)

    def test_rushing_td_play_mentioning_fumble_not_counted(self):
        summary = _box_summary([_team_block("KC", [
            _category("rushing",
                      ["rushingAttempts", "rushingYards", "rushingTouchdowns"],
                      ["CAR", "YDS", "TD"],
                      [_athlete("555", "Runner Back", ["10", "50", "1"])]),
        ])])
        summary["scoringPlays"] = [{
            "type": {"text": "Rushing Touchdown"},
            "text": "Runner Back 5 Yd Rush fumbled into end zone (Kick)",
            "scoringType": {"name": "touchdown"},
            "team": {"abbreviation": "KC"},
        }]
        lookup = m.parse_espn_nfl_player_boxscore(summary)
        runner = lookup["555"]
        self.assertEqual(runner["fumble_recovery_scoring_plays"], 0)
        self.assertEqual(runner["anytime_tds"], 1)


class TestAuditM4BestLinesGrouping(unittest.TestCase):
    def test_real_offer_never_combines_with_an_estimated_side(self):
        estimate = _prop_row(over_price=160, under_price=-115, injury_status="Out")
        live = _prop_row(bookmaker="Live book", over_price=-120, under_price=None, odds_estimated=False)
        for rows in ([estimate, live], [live, estimate]):
            offers = pd.DataFrame(rows, index=[0, 0])
            best = m.best_lines_by_player_prop(offers).iloc[0]
            self.assertEqual(best["over_price"], -120)
            self.assertEqual(best["best_over_book"], "Live book")
            self.assertTrue(pd.isna(best["under_price"]))
            self.assertFalse(best["odds_estimated"])
            self.assertEqual(best["injury_status"], "Out")

    def test_invalid_prices_and_unsupported_sides_cannot_outrank_estimates(self):
        estimate = _prop_row()
        invalid = _prop_row(over_only=True, over_price=float("inf"), under_price=150, odds_estimated=False)
        best = m.best_lines_by_player_prop([invalid, estimate]).iloc[0]
        self.assertTrue(best["odds_estimated"])
        self.assertEqual(best["over_price"], -115)
        self.assertEqual(best["under_price"], -115)
        self.assertFalse(best["over_only"])
        unknown = _prop_row(odds_estimated=None, over_price=-105, under_price=50)
        best = m.best_lines_by_player_prop([unknown]).iloc[0]
        self.assertTrue(best["odds_estimated"])
        self.assertTrue(pd.isna(best["under_price"]))

    def test_main_and_milestone_same_line_never_merge(self):
        rows = [
            _prop_row(line=236.5, display_line="236.5", is_alternate=False,
                      over_price=-115.0, under_price=-115.0),
            _prop_row(line=236.5, display_line="237+", is_alternate=True,
                      over_price=150.0, under_price=None, over_only=True),
        ]
        best = m.best_lines_by_player_prop(pd.DataFrame(rows, columns=m.NFL_PROP_COLUMNS))
        self.assertEqual(len(best), 2)
        self.assertEqual(set(best["is_alternate"]), {False, True})
        main = best[best["is_alternate"] == False].iloc[0]  # noqa: E712
        milestone = best[best["is_alternate"] == True].iloc[0]  # noqa: E712
        self.assertEqual(main["display_line"], "236.5")
        self.assertEqual(main["over_price"], -115.0)
        self.assertEqual(milestone["display_line"], "237+")
        self.assertEqual(milestone["over_price"], 150.0)

    def test_distinct_unresolved_players_never_merge(self):
        rows = [
            _prop_row(player_id=None, espn_player_id=None, player_name="Alpha One",
                      team="MIN", line=10.5, over_price=-110.0),
            _prop_row(player_id=None, espn_player_id=None, player_name="Beta Two",
                      team="NE", line=10.5, over_price=100.0),
            _prop_row(player_id=None, espn_player_id="777", player_name="Gamma Three",
                      team="MIN", line=10.5, over_price=120.0),
        ]
        best = m.best_lines_by_player_prop(pd.DataFrame(rows, columns=m.NFL_PROP_COLUMNS))
        self.assertEqual(len(best), 3)

    def test_same_unresolved_player_across_books_merges(self):
        rows = [
            _prop_row(player_id=None, espn_player_id=None, player_name="Alpha One",
                      team="MIN", line=10.5, over_price=-110.0, under_price=-110.0,
                      bookmaker="DraftKings"),
            _prop_row(player_id=None, espn_player_id=None, player_name="Alpha One",
                      team="MIN", line=10.5, over_price=100.0, under_price=-120.0,
                      bookmaker="FanDuel"),
        ]
        best = m.best_lines_by_player_prop(pd.DataFrame(rows, columns=m.NFL_PROP_COLUMNS))
        self.assertEqual(len(best), 1)
        self.assertEqual(best.iloc[0]["best_over_price"], 100.0)
        self.assertEqual(best.iloc[0]["best_over_book"], "FanDuel")

    def test_missing_is_alternate_defaults_false_and_row_fallback(self):
        frame = pd.DataFrame([_prop_row(line=5.5, over_price=-110.0)])
        frame = frame.drop(columns=["is_alternate"])
        best = m.best_lines_by_player_prop(frame)
        self.assertEqual(len(best), 1)
        self.assertFalse(bool(best.iloc[0]["is_alternate"]))
        anon = pd.DataFrame([
            _prop_row(player_id=None, espn_player_id=None, player_name=None, line=5.5),
            _prop_row(player_id=None, espn_player_id=None, player_name=None, line=5.5),
        ], columns=m.NFL_PROP_COLUMNS)
        self.assertEqual(len(m.best_lines_by_player_prop(anon)), 2)


class TestAuditM2PregameGateAndNow(unittest.TestCase):
    def test_filter_fails_closed_when_status_and_commence_missing(self):
        rows = [
            _prop_row(line=1.5, status=None, commence_time=None),
            _prop_row(line=2.5, status="", commence_time="not-a-date"),
            _prop_row(line=3.5, status="STATUS_SCHEDULED", commence_time=None),
            _prop_row(line=4.5, status=None, commence_time="2027-01-01T01:15:00Z"),
        ]
        frame = pd.DataFrame(rows, columns=m.NFL_PROP_COLUMNS)
        kept = m._filter_pregame_props(frame, now=NOW)
        self.assertEqual([float(x) for x in kept["line"]], [3.5, 4.5])

    def test_save_rejects_stub_game_ids(self):
        rows = [
            _prop_row(line=1.5, game_id="espn_nfl_401873109"),
            _prop_row(line=2.5, game_id="2026_14_MIN_NE"),
            _prop_row(line=3.5, game_id="2026_14_MIN_NE", player_id=None),
        ]
        frame = pd.DataFrame(rows, columns=m.NFL_PROP_COLUMNS)
        with tempfile.TemporaryDirectory() as tmp:
            db = os.path.join(tmp, "nfl.db")
            saved = m._save_pregame_props(frame, db_path=db, now=NOW)
            self.assertEqual(saved, 1)
            self.assertEqual(len(load_prop_snapshots(db_path=db)), 1)

    def test_to_espn_week_and_season_type(self):
        self.assertEqual(m._to_espn_week_and_season_type(2026, 22, None), (5, 3))
        self.assertEqual(m._to_espn_week_and_season_type(2026, 19, None), (1, 3))
        self.assertEqual(m._to_espn_week_and_season_type(2026, 20, None), (2, 3))
        self.assertEqual(m._to_espn_week_and_season_type(2026, 21, None), (3, 3))
        self.assertEqual(m._to_espn_week_and_season_type(2020, 21, None), (5, 3))
        self.assertEqual(m._to_espn_week_and_season_type(2020, 18, None), (1, 3))
        self.assertEqual(m._to_espn_week_and_season_type(2026, 14, None), (14, None))
        self.assertEqual(m._to_espn_week_and_season_type(2026, 5, 3), (5, 3))
        self.assertEqual(m._to_espn_week_and_season_type(None, 22, None), (22, None))

    def test_fetch_espn_now_forwarding_and_rows_saved(self):
        items = [
            _item("14880", "8", "Total Passing Yards (incl. overtime)", 236.5, "236.5", 235.5, "235.5"),
        ]
        with tempfile.TemporaryDirectory() as tmp:
            db = os.path.join(tmp, "nfl.db")
            upsert_player_roster_map(_roster_rows(), db_path=db)
            with patch.object(m, "fetch_espn_nfl_scoreboard", return_value=_scoreboard()), \
                 patch.object(m, "_fetch_prop_items", return_value={"401873109": items}):
                df, _ = m.fetch_espn_nfl_props(
                    season=2026, week=14, season_type=2, event_ids=["401873109"],
                    db_path=db, save_snapshots=True, now=NOW,
                )
            self.assertEqual(df.attrs.get("rows_saved"), 1)
            self.assertEqual(len(load_prop_snapshots(db_path=db)), 1)
            # Kickoff (2027-01-01) already passed at this `now`: saves nothing.
            later = datetime(2027, 1, 2, tzinfo=timezone.utc)
            with patch.object(m, "fetch_espn_nfl_scoreboard", return_value=_scoreboard()), \
                 patch.object(m, "_fetch_prop_items", return_value={"401873109": items}):
                df2, _ = m.fetch_espn_nfl_props(
                    season=2026, week=14, season_type=2, event_ids=["401873109"],
                    db_path=db, save_snapshots=True, now=later,
                )
            self.assertEqual(len(df2), 1)
            self.assertEqual(df2.attrs.get("rows_saved"), 0)

    def test_unified_fetch_now_and_rows_saved(self):
        frame = pd.DataFrame([_prop_row()], columns=m.NFL_PROP_COLUMNS)
        with tempfile.TemporaryDirectory() as tmp:
            db = os.path.join(tmp, "nfl.db")
            with patch.object(m, "fetch_espn_nfl_props", return_value=(frame, "ESPN Free")) as espn_fetch:
                df, _ = m.fetch_nfl_player_props(
                    source="espn", save_snapshots=True, db_path=db, now=NOW,
                )
            self.assertEqual(espn_fetch.call_args.kwargs["now"], NOW)
            self.assertEqual(df.attrs.get("rows_saved"), 1)

    def test_clv_with_props_passes_source_now_and_uses_rows_saved(self):
        from model.nfl.clv_tracker import capture_nfl_odds_snapshot as capture
        props = pd.DataFrame([_prop_row()], columns=m.NFL_PROP_COLUMNS)
        props.attrs["rows_saved"] = 7
        odds = pd.DataFrame([_clv_odds_row("spreads")])
        with tempfile.TemporaryDirectory() as tmp:
            db = os.path.join(tmp, "nfl.db")
            with patch("model.nfl.clv_tracker.fetch_nfl_player_props",
                       return_value=(props, "ESPN Free")) as fetch_props:
                summary = capture(
                    odds_df=odds, db_path=db, now=NOW,
                    with_predictions=False, with_props=True,
                )
            kwargs = fetch_props.call_args.kwargs
            self.assertEqual(kwargs["source"], "espn")
            self.assertEqual(kwargs["now"], NOW)
            self.assertEqual(summary["prop_rows_saved"], 7)

    def test_clv_fallback_count_excludes_unresolved_and_stub_rows(self):
        from model.nfl.clv_tracker import capture_nfl_odds_snapshot as capture
        rows = [
            _prop_row(line=1.5, commence_time="2026-12-15T01:15:00Z"),
            _prop_row(line=2.5, player_id=None, commence_time="2026-12-15T01:15:00Z"),
            _prop_row(line=3.5, game_id="espn_nfl_401873109", commence_time="2026-12-15T01:15:00Z"),
            _prop_row(line=4.5, status="STATUS_IN_PROGRESS", commence_time="2026-12-15T01:15:00Z"),
        ]
        props = pd.DataFrame(rows, columns=m.NFL_PROP_COLUMNS)
        odds = pd.DataFrame([_clv_odds_row("spreads")])
        with tempfile.TemporaryDirectory() as tmp:
            db = os.path.join(tmp, "nfl.db")
            with patch("model.nfl.clv_tracker.fetch_nfl_player_props",
                       return_value=(props, "ESPN Free")):
                summary = capture(
                    odds_df=odds, db_path=db, now=NOW,
                    with_predictions=False, with_props=True,
                )
            self.assertEqual(summary["prop_rows_saved"], 1)

    def test_clv_postseason_week_translated_for_props_call(self):
        from model.nfl.clv_tracker import capture_nfl_odds_snapshot as capture
        odds = pd.DataFrame([_clv_odds_row(
            "spreads", season=2026, week=22, game_id="2026_22_SEA_NE",
            espn_event_id="999", commence_time="2027-02-01T01:00:00Z",
        )])
        empty = pd.DataFrame(columns=m.NFL_PROP_COLUMNS)
        with tempfile.TemporaryDirectory() as tmp:
            db = os.path.join(tmp, "nfl.db")
            with patch("model.nfl.clv_tracker.fetch_nfl_player_props",
                       return_value=(empty, "ESPN Free")) as fetch_props:
                capture(
                    odds_df=odds, db_path=db, now=NOW, season_type=None,
                    with_predictions=False, with_props=True,
                )
            kwargs = fetch_props.call_args.kwargs
            self.assertEqual(kwargs["week"], 5)
            self.assertEqual(kwargs["season_type"], 3)
            self.assertEqual(kwargs["source"], "espn")


class TestAuditM3OddsApiWeekAndQuota(unittest.TestCase):
    def _odds_event(self, event_id, commence, home="New England Patriots", away="Minnesota Vikings"):
        return {
            "id": event_id, "commence_time": commence,
            "home_team": home, "away_team": away,
            "bookmakers": [{"key": "draftkings", "title": "DraftKings", "markets": [
                {"key": "player_pass_yds", "outcomes": [
                    {"name": "Over", "description": "Kirk Cousins", "price": -115, "point": 236.5},
                    {"name": "Under", "description": "Kirk Cousins", "price": -105, "point": 236.5},
                ]},
            ]}],
        }

    def test_db_schedule_resolves_week_and_skips_other_week(self):
        with tempfile.TemporaryDirectory() as tmp:
            db = os.path.join(tmp, "nfl.db")
            upsert_player_roster_map(_roster_rows(), db_path=db)
            upsert_games([
                {"game_id": "2026_14_MIN_NE", "season": 2026, "week": 14,
                 "gameday": "2026-12-13", "home_team": "NE", "away_team": "MIN"},
                {"game_id": "2026_15_MIN_NE", "season": 2026, "week": 15,
                 "gameday": "2026-12-20", "home_team": "NE", "away_team": "MIN"},
            ], db_path=db)
            events = [
                self._odds_event("odds-wk14", "2026-12-13T18:00:00Z"),
                self._odds_event("odds-wk15", "2026-12-20T18:00:00Z"),
            ]
            with patch.object(m, "_fetch_odds_api_json", return_value=events):
                df, _ = m.fetch_odds_api_nfl_props(
                    api_key="test-key-123", db_path=db, season=2026, week=14, season_type=2,
                )
            self.assertFalse(df.empty)
            self.assertEqual(set(df["game_id"]), {"2026_14_MIN_NE"})
            self.assertEqual(set(df["week"]), {14})
            self.assertTrue(df["espn_event_id"].isna().all())

    def test_default_schedule_resolves_snapshots_and_filters_wrong_week(self):
        with tempfile.TemporaryDirectory() as tmp:
            db = os.path.join(tmp, "nfl.db")
            upsert_player_roster_map(_roster_rows(), db_path=db)
            upsert_games([{"game_id": "2026_14_MIN_NE", "season": 2026, "week": 14,
                           "gameday": "2026-12-13", "home_team": "NE", "away_team": "MIN"}],
                         db_path=db)
            events = [self._odds_event("hash", "2026-12-13T18:00:00Z")]
            with patch.object(m.config, "NFL_DATABASE_PATH", db), \
                 patch.object(m, "_fetch_odds_api_json", return_value=events):
                df, _ = m.fetch_odds_api_nfl_props(api_key="fake-key", save_snapshots=True, now=NOW)
                wrong, _ = m.fetch_odds_api_nfl_props(api_key="fake-key", week=15)
            self.assertEqual(df["game_id"].tolist(), ["2026_14_MIN_NE"])
            self.assertEqual(df["week"].tolist(), [14])
            self.assertEqual(df.attrs["rows_saved"], 1)
            self.assertTrue(wrong.empty)

    def test_no_db_span_over_six_days_skips_late_events(self):
        index = m._index_roster_records(m._normalize_roster_records(_roster_rows()))
        events = [
            self._odds_event("e14", "2026-12-13T18:00:00Z"),
            self._odds_event("e15", "2026-12-20T18:00:00Z"),
        ]
        rows = m._parse_odds_api_events(
            events, season=2026, week=14, season_type=2, roster_index=index, db_path=":memory:",
        )
        self.assertTrue(rows)
        self.assertEqual({r["game_id"] for r in rows}, {"2026_14_MIN_NE"})

    def test_odds_api_errors_do_not_print_keys_or_urls(self):
        key = "FAKE-ONLY+secret"
        url = "https://example.invalid/odds?apiKey=FAKE-ONLY%2Bsecret"
        nested = RuntimeError("request failed", ValueError(url))
        for failures in ([RuntimeError(key), nested], [[{"id": url}], nested]):
            with self.subTest(steps=len(failures), discovery=isinstance(failures[0], list)):
                out, err = io.StringIO(), io.StringIO()
                with patch.object(m, "_fetch_odds_api_json", side_effect=failures) as fetch, \
                     redirect_stdout(out), redirect_stderr(err):
                    df, _ = m.fetch_odds_api_nfl_props(api_key=key, roster_map=[])
                self.assertTrue(df.empty)
                self.assertEqual(fetch.call_count, 2)
                log = out.getvalue() + err.getvalue()
                self.assertIn("Warning", log)
                self.assertNotIn("FAKE-ONLY", log)
                self.assertNotIn("example.invalid", log)

    def test_free_events_endpoint_fallback_saves_quota(self):
        calls = []

        def fake_fetch(url, params=None):
            calls.append((url, params))
            if "/americanfootball_nfl/odds/" in url and params and "player_pass_yds" in str(params.get("markets", "")):
                raise RuntimeError("primary boom")
            if url.endswith("/americanfootball_nfl/events"):
                self.assertEqual(params, {"apiKey": "test-key-123"})
                return [{
                    "id": "ev1", "commence_time": "2026-12-13T18:00:00Z",
                    "home_team": "New England Patriots", "away_team": "Minnesota Vikings",
                }]
            if "/events/ev1/odds/" in url:
                return [{
                    "id": "ev1", "commence_time": "2026-12-13T18:00:00Z",
                    "home_team": "New England Patriots", "away_team": "Minnesota Vikings",
                    "bookmakers": [{"key": "draftkings", "title": "DraftKings", "markets": [
                        {"key": "player_pass_yds", "outcomes": [
                            {"name": "Over", "description": "Kirk Cousins", "price": -115, "point": 236.5},
                            {"name": "Under", "description": "Kirk Cousins", "price": -105, "point": 236.5},
                        ]},
                    ]}],
                }]
            raise AssertionError(f"unexpected url {url}")

        with tempfile.TemporaryDirectory() as tmp:
            db = os.path.join(tmp, "nfl.db")
            upsert_player_roster_map(_roster_rows(), db_path=db)
            with patch.object(m, "_fetch_odds_api_json", side_effect=fake_fetch):
                df, _ = m.fetch_odds_api_nfl_props(
                    api_key="test-key-123", db_path=db, season=2026, week=14, season_type=2,
                )
            self.assertEqual(len(df), 1)
            self.assertTrue(any(u.endswith("/americanfootball_nfl/events") for u, _p in calls))
            self.assertFalse(any(p and p.get("markets") == "h2h" for _u, p in calls))

    def test_anytime_td_over_only_reflects_under_presence(self):
        index = m._index_roster_records(m._normalize_roster_records(_roster_rows()))

        def anytime_event(outcomes):
            return [{
                "id": "e1", "commence_time": "2026-12-13T18:00:00Z",
                "home_team": "New England Patriots", "away_team": "Minnesota Vikings",
                "bookmakers": [{"title": "DraftKings", "markets": [
                    {"key": "player_anytime_td", "outcomes": outcomes},
                ]}],
            }]

        both = m._parse_odds_api_events(anytime_event([
            {"name": "Yes", "description": "Justin Jefferson", "price": 120},
            {"name": "No", "description": "Justin Jefferson", "price": -140},
        ]), roster_index=index)
        self.assertFalse(both[0]["over_only"])
        only_yes = m._parse_odds_api_events(anytime_event([
            {"name": "Justin Jefferson", "price": 120},
        ]), roster_index=index)
        self.assertTrue(only_yes[0]["over_only"])
        self.assertIsNone(only_yes[0]["espn_event_id"])

    def test_odds_fetch_save_snapshots_rows_saved(self):
        payload = TestOddsApiProps()._payload()
        with tempfile.TemporaryDirectory() as tmp:
            db = os.path.join(tmp, "nfl.db")
            upsert_player_roster_map(_roster_rows(), db_path=db)
            with patch.object(m, "_fetch_odds_api_json", return_value=payload):
                df, _ = m.fetch_odds_api_nfl_props(
                    api_key="test-key-123", db_path=db, season=2026, week=14,
                    season_type=2, save_snapshots=True, now=NOW,
                )
            self.assertEqual(df.attrs.get("rows_saved"), len(load_prop_snapshots(db_path=db)))
            self.assertGreater(df.attrs["rows_saved"], 0)


class TestAuditM5AndLowPolish(unittest.TestCase):
    def test_milestone_open_line_none_and_anytime_open_line_normalized(self):
        items = [
            _item("14880", "194", "Passing Yards Milestones", 240.0, "240+", 240.0, "240+"),
            _item("14880", "31", "Anytime Touchdown Scorer", None, None, 1.5, "1.5"),
            _item("4262921", "31", "Anytime Touchdown Scorer"),
        ]
        rows = m._parse_espn_event_props(
            items, GAME_INFO, resolved_athletes=_merged(COUSINS, JEFFERSON),
        )
        milestone = [r for r in rows if r["is_alternate"]][0]
        self.assertIsNone(milestone["open_line"])
        anytime = {r["espn_player_id"]: r for r in rows if r["prop_type"] == "Anytime TD"}
        self.assertEqual(anytime["14880"]["open_line"], 0.5)
        self.assertIsNone(anytime["4262921"]["open_line"])

    def test_milestone_price_recorded_even_when_alternates_excluded(self):
        items = [
            _item("14880", "8", "Total Passing Yards (incl. overtime)",
                  235.5, "235.5", 235.5, "235.5", american=-150, last="2026-12-10T01:00Z"),
            _item("14880", "8", "Total Passing Yards (incl. overtime)",
                  235.5, "235.5", 235.5, "235.5", american=-110, last="2026-12-10T02:00Z"),
            _item("14880", "194", "Passing Yards Milestones",
                  236.0, "236+", 236.0, "236+", american=-110),
        ]
        rows = m._parse_espn_event_props(
            items, GAME_INFO, resolved_athletes=COUSINS, include_alternates=False,
        )
        self.assertEqual(len(rows), 1)
        self.assertEqual(rows[0]["over_price"], -110.0)
        self.assertEqual(rows[0]["under_price"], -150.0)

    def test_identical_doubled_item_single_priced_side(self):
        base = _item("14880", "8", "Total Passing Yards (incl. overtime)",
                     236.5, "236.5", 235.5, "235.5", american=-110)
        rows = m._parse_espn_event_props(
            [base, copy.deepcopy(base)], GAME_INFO, resolved_athletes=COUSINS,
        )
        self.assertEqual(len(rows), 1)
        # A single unlabeled price cannot be assigned to a side safely,
        # so the line is unpriced/estimated, never a real -110 quote.
        self.assertEqual(rows[0]["over_price"], m.DEFAULT_MAIN_PROP_ODDS)
        self.assertEqual(rows[0]["under_price"], m.DEFAULT_MAIN_PROP_ODDS)
        self.assertEqual(m.DEFAULT_MAIN_PROP_ODDS, -115.0)
        self.assertTrue(rows[0]["odds_estimated"])

    def test_distinct_items_both_minus_110_stay_two_sided(self):
        first = _item("14880", "8", "Total Passing Yards (incl. overtime)",
                      236.5, "236.5", 235.5, "235.5", american=-110, last="2026-12-10T01:00Z")
        second = _item("14880", "8", "Total Passing Yards (incl. overtime)",
                       236.5, "236.5", 235.5, "235.5", american=-110, last="2026-12-10T02:00Z")
        rows = m._parse_espn_event_props(
            [first, second], GAME_INFO, resolved_athletes=COUSINS,
        )
        self.assertEqual(len(rows), 1)
        # Two distinct items at -110 are a real -110/-110 two-sided market.
        self.assertEqual(rows[0]["over_price"], -110.0)
        self.assertEqual(rows[0]["under_price"], -110.0)
        self.assertFalse(rows[0]["odds_estimated"])

    def test_load_roster_records_strictly_read_only(self):
        with tempfile.TemporaryDirectory() as tmp:
            missing = os.path.join(tmp, "missing.db")
            self.assertEqual(m._load_roster_records(missing), [])
            self.assertFalse(os.path.exists(missing))
            db = os.path.join(tmp, "nfl.db")
            upsert_player_roster_map(_roster_rows(), db_path=db)
            records = m._load_roster_records(db)
            self.assertEqual(len(records), 4)
            garbage = os.path.join(tmp, "garbage.db")
            with open(garbage, "wb") as fh:
                fh.write(b"not a sqlite file at all")
            self.assertEqual(m._load_roster_records(garbage), [])
            with open(garbage, "rb") as fh:
                self.assertEqual(fh.read(), b"not a sqlite file at all")


if __name__ == "__main__":
    unittest.main()
