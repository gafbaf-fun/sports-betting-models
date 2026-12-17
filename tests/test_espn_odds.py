"""Unit tests for the free ESPN odds / props / injuries source (HTTP mocked)."""

from datetime import date
import sqlite3
import time
import unittest
from unittest import mock

from model import espn_odds, odds_data
from model.database import create_tables

ATH = "http://sports.core.api.espn.com/v2/sports/basketball/leagues/nba/seasons/2027/athletes"


def _event(event_id, status="STATUS_SCHEDULED", home="SA", away="GS", odds=None):
    return {
        "id": event_id,
        "date": "2026-12-09T00:00Z",
        "status": {"type": {"name": status}},
        "competitions": [{
            "competitors": [
                {"homeAway": "home", "team": {"id": "24", "abbreviation": home}},
                {"homeAway": "away", "team": {"id": "9", "abbreviation": away}},
            ],
            "odds": [odds] if odds else [],
        }],
    }


def _close(odds, line=None):
    close = {"odds": odds}
    if line is not None:
        close["line"] = line
    return {"close": close}


DK_ODDS = {
    "provider": {"id": "100"},
    "overUnder": 216.5,
    "moneyline": {"home": _close("+165"), "away": _close("-198")},
    "pointSpread": {"home": _close("-113", "+5.5"), "away": _close("EVEN", "-5.5")},
    "total": {"over": _close("-110"), "under": _close("-105")},
}


def _prop(athlete_id, market, line, price):
    return {
        "athlete": {"$ref": f"{ATH}/{athlete_id}?lang=en"},
        "type": {"name": market},
        "odds": {"american": {"value": price}},
        "current": {"target": {"value": line}},
    }


class FakeESPN:
    """Route mocked `_fetch_json` calls by URL substring."""

    def __init__(self, routes):
        self.routes = routes
        self.calls = []

    def __call__(self, url, **kwargs):
        self.calls.append(url)
        for fragment, payload in self.routes.items():
            if fragment in url:
                return payload
        raise RuntimeError(f"unmocked URL {url}")


class ESPNTestCase(unittest.TestCase):
    def serve(self, routes):
        fake = FakeESPN(routes)
        patcher = mock.patch.object(espn_odds, "_fetch_json", side_effect=fake)
        patcher.start()
        self.addCleanup(patcher.stop)
        espn_odds._ATHLETE_CACHE.clear()
        return fake


class TestGameOdds(ESPNTestCase):
    def test_rows_and_columns(self):
        self.serve({"dates=20261208": {"events": [
            _event("1", odds=DK_ODDS),
            _event("2", status="STATUS_FINAL", odds=DK_ODDS),
        ]}})
        df, source = espn_odds.fetch_espn_nba_odds(date(2026, 12, 8))

        self.assertEqual(source, "ESPN Free")
        self.assertEqual(list(df.columns), espn_odds.ODDS_COLUMNS)
        self.assertEqual(list(df["market_type"]), ["h2h", "spreads", "totals"])
        self.assertEqual(set(df["game_id"]), {"espn_1"})
        rows = df.set_index("market_type")
        first = df.iloc[0]
        self.assertEqual((first["home_team"], first["away_team"]), ("SAS", "GSW"))
        self.assertEqual(first["home_team_full"], "San Antonio Spurs")
        self.assertEqual(first["bookmaker"], "DraftKings")
        self.assertEqual(first["commence_time"], "2026-12-09T00:00:00Z")
        self.assertEqual((rows.loc["h2h", "home_price"], rows.loc["h2h", "away_price"]), (165, -198))
        self.assertEqual(rows.loc["spreads", "spread_point"], 5.5)
        self.assertEqual(rows.loc["spreads", "away_price"], 100)
        self.assertEqual(rows.loc["totals", "total_point"], 216.5)
        self.assertEqual((rows.loc["totals", "home_price"], rows.loc["totals", "away_price"]), (-110, -105))

    def test_next_day_fallback(self):
        routes = {
            "dates=20261208": {"events": [_event("1", status="STATUS_FINAL", odds=DK_ODDS)]},
            "dates=20261209": {"events": [_event("2", odds=DK_ODDS)]},
        }
        self.serve(routes)
        with mock.patch.object(espn_odds, "_today_eastern", return_value=date(2026, 12, 8)):
            df, _ = espn_odds.fetch_espn_nba_odds()
            self.assertEqual(set(df["game_id"]), {"espn_2"})
            df, _ = espn_odds.fetch_espn_nba_odds(allow_next_day_fallback=False)
            self.assertTrue(df.empty)

    def test_request_failure_returns_empty_frame(self):
        self.serve({})
        df, source = espn_odds.fetch_espn_nba_odds(date(2026, 12, 8))
        self.assertTrue(df.empty)
        self.assertEqual(list(df.columns), espn_odds.ODDS_COLUMNS)
        self.assertEqual(source, "ESPN Free")


class TestPlayerProps(ESPNTestCase):
    def _serve_props(self):
        page1 = [
            # Normal order: first price is the Over.
            _prop("1", "Total Points", 18.5, "-111"),
            _prop("1", "Total Points", 18.5, "-115"),
            _prop("1", "Points Milestones", 19.0, "-111"),
            # Reversed order: milestone shows the second price is the Over.
            _prop("1", "Total Rebounds", 5.5, "-144"),
            _prop("1", "Total Rebounds", 5.5, "+109"),
            _prop("1", "Rebounds Milestones", 6.0, "+107"),
            # Pair split across the page boundary.
            _prop("2", "Total 3-Point Field Goals", 2.5, "+150"),
        ]
        page2 = [
            _prop("2", "Total 3-Point Field Goals", 2.5, "-190"),
            _prop("2", "3-Point Field Goals Milestones", 3.0, "+148"),
            # Alternate line: the balanced one is the main line.
            _prop("2", "Total Assists", 4.5, "-110"),
            _prop("2", "Total Assists", 4.5, "-110"),
            _prop("2", "Total Assists", 6.5, "+240"),
            _prop("2", "Total Assists", 6.5, "-320"),
            # One-sided and unpriced markets are dropped.
            _prop("2", "Total Points", 10.5, "-110"),
            _prop("2", "Total Rebounds", 3.5, "-110"),
            _prop("2", "Total Rebounds", 3.5, None),
        ]
        return self.serve({
            "scoreboard": {"events": [_event("1")]},
            "limit=250&page=1": {"pageCount": 2, "items": page1},
            "limit=250&page=2": {"pageCount": 2, "items": page2},
            "athletes/1?": {"displayName": "Home Guy", "team": {"$ref": f"{ATH}/../teams/24?lang=en"}},
            "athletes/2?": {"displayName": "Away Guy", "team": {"$ref": f"{ATH}/../teams/9?lang=en"}},
        })

    def test_milestone_swap_and_filtering(self):
        fake = self._serve_props()
        df, source = espn_odds.fetch_espn_player_props(date(2026, 12, 8))

        self.assertEqual(source, "ESPN Free")
        self.assertEqual(list(df.columns), espn_odds.PROP_COLUMNS)
        props = {(r["player_name"], r["prop_type"]): r for r in df.to_dict("records")}
        self.assertEqual(
            set(props),
            {("Home Guy", "Points"), ("Home Guy", "Rebounds"),
             ("Away Guy", "3-Pointers"), ("Away Guy", "Assists")},
        )
        pts = props[("Home Guy", "Points")]
        self.assertEqual((pts["line"], pts["over_price"], pts["under_price"]), (18.5, -111, -115))
        self.assertEqual((pts["team"], pts["bookmaker"]), ("SAS", "DraftKings"))
        reb = props[("Home Guy", "Rebounds")]
        self.assertEqual((reb["over_price"], reb["under_price"]), (109, -144))
        threes = props[("Away Guy", "3-Pointers")]
        self.assertEqual((threes["over_price"], threes["under_price"]), (150, -190))
        self.assertEqual(threes["team"], "GSW")
        ast = props[("Away Guy", "Assists")]
        self.assertEqual(ast["line"], 4.5)
        self.assertEqual(ast["alternates"], [{"line": 6.5, "over_price": 240, "under_price": -320}])
        self.assertEqual(pts["alternates"], [])

        athlete_calls = [u for u in fake.calls if "athletes/" in u]
        self.assertEqual(len(athlete_calls), 2)
        espn_odds.fetch_espn_player_props(date(2026, 12, 8))
        self.assertEqual(len([u for u in fake.calls if "athletes/" in u]), 2)

    def test_exclude_threes(self):
        self._serve_props()
        df, _ = espn_odds.fetch_espn_player_props(date(2026, 12, 8), include_threes=False)
        self.assertNotIn("3-Pointers", set(df["prop_type"]))
        self.assertEqual(len(df), 3)

    def test_no_props_posted_exits_before_later_pages_and_athletes(self):
        fake = self.serve({
            "scoreboard": {"events": [_event("1"), _event("2")]},
            # Empty first page with a misleading pageCount must still stop here.
            "limit=250&page=1": {"pageCount": 3, "items": []},
        })
        df, source = espn_odds.fetch_espn_player_props(date(2026, 12, 8))

        self.assertTrue(df.empty)
        self.assertEqual(list(df.columns), espn_odds.PROP_COLUMNS)
        self.assertEqual(source, "ESPN Free")
        prop_calls = [u for u in fake.calls if "propBets" in u]
        self.assertEqual(len(prop_calls), 2)  # one first-page request per event
        self.assertTrue(all("page=1" in u for u in prop_calls))
        self.assertEqual([u for u in fake.calls if "athletes/" in u], [])

    def test_failed_first_page_retried_when_props_are_posted(self):
        items = [
            _prop("1", "Total Points", 18.5, "-111"),
            _prop("1", "Total Points", 18.5, "-115"),
            _prop("1", "Points Milestones", 19.0, "-111"),
        ]
        attempts = {"n": 0}

        def fake_fetch(url, timeout=None, retries=None):
            if "scoreboard" in url:
                return {"events": [_event("1"), _event("2")]}
            if "events/2/" in url and "propBets" in url:
                attempts["n"] += 1
                if attempts["n"] == 1:
                    raise RuntimeError("transient")
                return {"pageCount": 1, "items": []}
            if "propBets" in url:
                return {"pageCount": 1, "items": items}
            if "athletes/1?" in url:
                return {"displayName": "Home Guy", "team": {"$ref": f"{ATH}/../teams/24?lang=en"}}
            raise RuntimeError(f"unrouted {url}")

        with mock.patch.object(espn_odds, "_fetch_json", side_effect=fake_fetch):
            espn_odds._ATHLETE_CACHE.clear()
            espn_odds.fetch_espn_player_props(date(2026, 12, 8))
        self.assertEqual(attempts["n"], 2)

    def test_all_failed_first_pages_retried_with_normal_policy(self):
        items = [
            _prop("1", "Total Points", 18.5, "-111"),
            _prop("1", "Total Points", 18.5, "-115"),
            _prop("1", "Points Milestones", 19.0, "-111"),
        ]
        attempts = {}
        retry_values = []

        def fake_fetch(url, timeout=None, retries=None):
            if "scoreboard" in url:
                return {"events": [_event("1"), _event("2")]}
            if "propBets" in url and "page=1" in url:
                event_id = "1" if "events/1/" in url else "2"
                attempts[event_id] = attempts.get(event_id, 0) + 1
                retry_values.append(retries)
                if attempts[event_id] == 1:
                    raise RuntimeError("transient")
                return {"pageCount": 1, "items": items if event_id == "1" else []}
            if "athletes/1?" in url:
                return {"displayName": "Home Guy", "team": {"$ref": f"{ATH}/../teams/24?lang=en"}}
            raise RuntimeError(f"unrouted {url}")

        with mock.patch.object(espn_odds, "_fetch_json", side_effect=fake_fetch):
            espn_odds._ATHLETE_CACHE.clear()
            df, _ = espn_odds.fetch_espn_player_props(date(2026, 12, 8))

        # Every first page failed once, so every one is retried with the normal policy.
        self.assertEqual(attempts, {"1": 2, "2": 2})
        self.assertEqual(retry_values[:2], [1, 1])
        self.assertEqual(retry_values[2:], [espn_odds.REQUEST_RETRIES] * 2)
        self.assertEqual(set(df["player_name"]), {"Home Guy"})

    def test_empty_but_successful_first_pages_are_not_retried(self):
        fake = self.serve({
            "scoreboard": {"events": [_event("1"), _event("2")]},
            "limit=250&page=1": {"pageCount": 1, "items": []},
        })
        df, _ = espn_odds.fetch_espn_player_props(date(2026, 12, 8))
        self.assertTrue(df.empty)
        self.assertEqual(len([u for u in fake.calls if "propBets" in u]), 2)


    def test_not_posted_404_first_pages_are_not_retried(self):
        calls = []

        def fake_fetch(url, timeout=None, retries=None):
            if "scoreboard" in url:
                return {"events": [_event("1"), _event("2")]}
            if "propBets" in url:
                calls.append((url, retries))
                raise RuntimeError(
                    f"ESPN request failed after {retries} attempts: {url} "
                    f"(404 Client Error: Not Found for url: {url})"
                )
            raise RuntimeError(f"unrouted {url}")

        with mock.patch.object(espn_odds, "_fetch_json", side_effect=fake_fetch):
            df, _ = espn_odds.fetch_espn_player_props(date(2026, 12, 8))
        self.assertTrue(df.empty)
        self.assertEqual(len(calls), 2)  # one attempt per event, no retry round
        self.assertTrue(all(r == espn_odds.PROP_PAGE_RETRIES for _, r in calls))

    def test_same_athlete_url_across_events_fetched_once(self):
        items = [
            _prop("1", "Total Points", 18.5, "-111"),
            _prop("1", "Total Points", 18.5, "-115"),
            _prop("1", "Points Milestones", 19.0, "-111"),
        ]
        fake = self.serve({
            "scoreboard": {"events": [_event("1"), _event("2")]},
            "limit=250&page=1": {"pageCount": 1, "items": items},
            "athletes/1?": {
                "displayName": "Home Guy",
                "team": {"$ref": f"{ATH}/../teams/24?lang=en"},
            },
        })
        df, _ = espn_odds.fetch_espn_player_props(date(2026, 12, 8))

        self.assertEqual(len(df), 2)  # same prop reported for both events
        self.assertEqual(set(df["player_name"]), {"Home Guy"})
        athlete_calls = [u for u in fake.calls if "athletes/" in u]
        self.assertEqual(len(athlete_calls), 1)

    def test_expired_athlete_cache_is_refetched(self):
        fake = self._serve_props()
        espn_odds.fetch_espn_player_props(date(2026, 12, 8))
        self.assertEqual(len([u for u in fake.calls if "athletes/" in u]), 2)

        for url, (name, team_id, _) in list(espn_odds._ATHLETE_CACHE.items()):
            espn_odds._ATHLETE_CACHE[url] = (
                name, team_id, time.time() - espn_odds.ATHLETE_CACHE_TTL - 1,
            )
        espn_odds.fetch_espn_player_props(date(2026, 12, 8))
        self.assertEqual(len([u for u in fake.calls if "athletes/" in u]), 4)


class TestInjuries(ESPNTestCase):
    def test_injuries_and_lookup(self):
        summary = {"injuries": [{
            "team": {"abbreviation": "UTAH"},
            "injuries": [
                {"status": "Out", "athlete": {"displayName": "Luka Dončić Jr."},
                 "shortComment": "Ruled out Tuesday."},
                {"status": "Day-To-Day", "athlete": {"displayName": "Bench Guy"},
                 "details": {"side": "Left", "type": "Knee", "detail": "Soreness"}},
            ],
        }]}
        self.serve({
            "scoreboard": {"events": [_event("1"), _event("2")]},
            "summary?event=1": summary,
            "summary?event=2": summary,
        })
        injuries = espn_odds.fetch_espn_injuries(date(2026, 12, 8))

        self.assertEqual(list(injuries), ["UTA"])
        self.assertEqual(len(injuries["UTA"]), 2)
        self.assertEqual(injuries["UTA"][1]["comment"], "Left Knee Soreness")
        found = espn_odds.get_player_injury_status("Luka Doncic", injuries)
        self.assertEqual((found["team"], found["status"], found["comment"]),
                         ("UTA", "Out", "Ruled out Tuesday."))
        self.assertIsNone(espn_odds.get_player_injury_status("Nobody", injuries))

    def test_duplicate_event_ids_fetched_once(self):
        fake = self.serve({"summary?event=1": {"injuries": []}})
        espn_odds.fetch_espn_injuries(event_ids=["1", "espn_1", "1"])
        summary_calls = [u for u in fake.calls if "summary?event=" in u]
        self.assertEqual(len(summary_calls), 1)


class TestLocalStats(unittest.TestCase):
    def setUp(self):
        self.conn = sqlite3.connect(":memory:")
        create_tables(self.conn)
        self.addCleanup(self.conn.close)
        # Match the production game_results columns used here.
        self.conn.execute("DROP TABLE game_results")
        self.conn.execute(
            "CREATE TABLE game_results (game_id TEXT, game_date TEXT, home_team TEXT, "
            "away_team TEXT, home_score REAL, away_score REAL)"
        )
        self.conn.executemany("INSERT INTO game_results VALUES (?,?,?,?,?,?)", [
            ("a", "2026-04-01", "BOS", "NYK", 150, 80),  # previous season
            ("b", "2026-10-22", "BOS", "NYK", 110, 100),
            ("b2", "2026-10-22", "BOS", "NY", 110, 100),  # duplicate
            ("c", "2026-10-25", "NYK", "BOS", 120, 100),
        ])
        self.conn.executemany(
            "INSERT INTO player_game_stats (game_id, game_date, player_name, player_id, team, "
            "pts, reb, ast, fg3m, blk, stl, tov, min) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)",
            [
                ("a", "2026-04-01", "Star", "1", "BOS", 60, 1, 1, 1, 0, 0, 0, "40"),
                ("b", "2026-10-22", "Star", "1", "BOS", 20, 8, 4, 2, 1, 1, 3, "30:30"),
                ("c", "2026-10-25", "Star", "1", "NY", 30, 6, 6, 4, 1, 1, 1, "35"),
                ("d", "2026-10-27", "Star", "1", "NY", 0, 0, 0, 0, 0, 0, 0, "0"),  # DNP
            ],
        )
        patcher = mock.patch.object(espn_odds, "NBA_CURRENT_SEASON_YEAR", 2026)
        patcher.start()
        self.addCleanup(patcher.stop)

    def test_team_stats(self):
        stats = espn_odds.compute_local_team_stats(self.conn).set_index("team_abbrev")
        bos = stats.loc["BOS"]
        self.assertEqual((bos["games_played"], bos["wins"], bos["losses"]), (2, 1, 1))
        self.assertEqual(bos["pts"], 105)
        self.assertEqual(bos["def_rating"], 110)
        self.assertEqual(bos["net_rating"], -5)
        self.assertEqual((bos["home_win_pct"], bos["road_win_pct"]), (1.0, 0.0))
        self.assertEqual((bos["pace"], bos["season"]), (100.0, "2026-27"))
        self.assertEqual(bos["team_name"], "Boston Celtics")
        self.assertEqual(bos["reb"], 8)

    def test_player_averages(self):
        df = espn_odds.compute_local_player_season_averages(self.conn)
        self.assertEqual(len(df), 1)
        row = df.iloc[0]
        self.assertEqual((row["player_name"], row["team_abbrev"], row["season"]), ("Star", "NYK", 2026))
        self.assertEqual(row["games_played"], 2)
        self.assertEqual((row["pts"], row["reb"], row["fg3m"]), (25, 7, 3))
        self.assertAlmostEqual(row["min"], 32.75)

    def test_empty_database(self):
        self.conn.execute("DELETE FROM game_results")
        self.conn.execute("DELETE FROM player_game_stats")
        self.assertTrue(espn_odds.compute_local_team_stats(self.conn).empty)
        self.assertTrue(espn_odds.compute_local_player_season_averages(self.conn).empty)


class TestSourceRouting(unittest.TestCase):
    def test_espn_source_delegates(self):
        with mock.patch.object(odds_data.config, "ODDS_SOURCE", "espn"), \
                mock.patch.object(espn_odds, "fetch_espn_nba_odds", return_value="odds"), \
                mock.patch.object(espn_odds, "fetch_espn_player_props", return_value="props"):
            self.assertEqual(odds_data.fetch_nba_odds(), "odds")
            self.assertEqual(odds_data.fetch_player_props(), "props")

    def test_odds_api_source_keeps_existing_path(self):
        with mock.patch.object(odds_data.config, "ODDS_SOURCE", "odds_api"), \
                mock.patch.object(odds_data, "ODDS_API_KEY", None), \
                mock.patch.object(espn_odds, "fetch_espn_nba_odds") as espn:
            df, remaining = odds_data.fetch_nba_odds()
        self.assertTrue(df.empty)
        self.assertEqual(remaining, 0)
        espn.assert_not_called()


if __name__ == "__main__":
    unittest.main()
