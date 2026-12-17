"""Tests for supplemental missed-event grading (ESPN HTTP fully mocked)."""

import os
import sqlite3
import sys
import tempfile
import unittest
from datetime import datetime, timedelta, timezone
from unittest import mock

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

try:
    from zoneinfo import ZoneInfo

    _EASTERN = ZoneInfo("America/New_York")
except Exception:  # pragma: no cover
    _EASTERN = timezone.utc

from model import espn_sync
from model.database import create_tables
from model.nba_opportunities import archive_slate
from model import nba_opportunity_results as results_mod
from model.nba_opportunity_results import grade_missing_events


def _eastern_today():
    return datetime.now(_EASTERN).date()


def _make_db(with_tables=True):
    fd, path = tempfile.mkstemp(suffix=".db")
    os.close(fd)
    if with_tables:
        conn = sqlite3.connect(path)
        create_tables(conn)
        conn.commit()
        conn.close()
    return path


def _candidate(game_id, slate_date, bet_type="moneyline", **overrides):
    base = {
        "id": f"{game_id}_{bet_type}_{overrides.get('selection', 'x')}",
        "game_id": game_id,
        "game_date": str(slate_date),
        "matchup": "BOS @ NYK",
        "commence_time": f"{slate_date}T23:00:00Z",
        "bet_type": bet_type,
        "pick_type": "win",
        "selection": "NYK ML",
        "team": "NYK",
        "opponent": "BOS",
        "home_team": "NYK",
        "away_team": "BOS",
        "line": None,
        "odds": -130,
        "decimal_odds": 1.7692,
        "model_prob": 0.60,
        "ev": 0.06,
    }
    base.update(overrides)
    return base


def _archive(db, candidates, slate_date):
    archive_slate(
        {
            "generated_at": f"{slate_date}T12:00:00-05:00",
            "slate_date": str(slate_date),
            "source": "test",
            "candidates": candidates,
            "out_players": [],
        },
        db_path=db,
    )


def _summary(event_id, eastern_date, home="NY", away="BOS", home_score=110,
             away_score=105, status_name="STATUS_FINAL", completed=True,
             players=None):
    """ESPN summary payload; date is evening Eastern on `eastern_date`."""
    date_iso = f"{eastern_date}T19:30:00-05:00"
    return {
        "header": {
            "id": str(event_id),
            "date": date_iso,
            "competitions": [{
                "date": date_iso,
                "status": {"type": {
                    "name": status_name,
                    "description": "Final" if completed else "Scheduled",
                    "state": "post" if completed else "pre",
                    "completed": completed,
                }},
                "competitors": [
                    {"homeAway": "home", "team": {"abbreviation": home},
                     "score": {"value": home_score}},
                    {"homeAway": "away", "team": {"abbreviation": away},
                     "score": {"value": away_score}},
                ],
            }],
        },
        "boxscore": {"players": players or []},
    }


def _boxscore(home="NY", away="BOS", home_player=("Jalen Brunson", "1", 30),
              away_player=("Jayson Tatum", "9", 30)):
    keys = ["minutes", "points", "rebounds", "assists",
            "threePointFieldGoalsMade-threePointFieldGoalsAttempted",
            "blocks", "steals", "turnovers"]

    def athletes(name, pid, pts):
        return [
            {"athlete": {"id": str(pid), "displayName": name},
             "stats": ["36:00", str(pts), "8", "5", "2-5", "1", "1", "2"]},
            {"athlete": {"id": str(int(pid) + 100), "displayName": "DNP Guy"},
             "didNotPlay": True, "stats": []},
        ]

    return [
        {"team": {"abbreviation": home}, "statistics": [
            {"keys": keys, "athletes": athletes(*home_player)}]},
        {"team": {"abbreviation": away}, "statistics": [
            {"keys": keys, "athletes": athletes(*away_player)}]},
    ]


def _router(routes):
    """Fake _fetch_json routing by event id; raises on an 'error' route."""
    calls = []

    def fake(url, *args, **kwargs):
        calls.append((url, kwargs))
        for fragment, payload in routes.items():
            if fragment in url:
                if payload == "error":
                    raise RuntimeError("network down")
                return payload
        raise AssertionError(f"unexpected URL {url}")

    fake.calls = calls
    return fake


def _rows(db):
    conn = sqlite3.connect(db)
    conn.row_factory = sqlite3.Row
    try:
        return [dict(r) for r in conn.execute(
            "SELECT * FROM nba_opportunities ORDER BY id").fetchall()]
    finally:
        conn.close()


class StatusIsFinalTests(unittest.TestCase):
    """``state=post`` alone must never count as final (postponed games are post)."""

    def test_accepts_true_completed_or_status_final(self):
        accepted = [
            {"type": {"name": "STATUS_FINAL", "state": "post", "completed": True}},
            {"type": {"name": "STATUS_FINAL", "state": "post"}},
            {"type": {"completed": True, "state": "post"}},
            {"type": {"completed": "true"}},
            {"type": "STATUS_FINAL"},
            {"name": "STATUS_FINAL"},
            {"type": {"name": "FINAL", "completed": True}},
        ]
        for status in accepted:
            with self.subTest(status=status):
                self.assertTrue(results_mod._status_is_final(status))

    def test_rejects_postponed_canceled_and_post_state_alone(self):
        rejected = [
            # The reported incident: postponed, not completed, yet state=post.
            {"type": {"name": "STATUS_POSTPONED", "state": "post",
                      "completed": False, "description": "Postponed"}},
            {"type": {"name": "STATUS_CANCELED", "state": "post", "completed": False}},
            {"type": {"name": "STATUS_CANCELLED", "state": "post", "completed": True}},
            {"type": {"name": "STATUS_POSTPONED", "state": "post", "completed": True}},
            {"type": "STATUS_POSTPONED"},
            {"type": {"state": "post"}},
            {"type": {"state": "post", "completed": False}},
            {"type": {"name": "STATUS_SCHEDULED", "state": "post",
                      "completed": False, "description": "Final"}},
            {"type": {"name": "STATUS_IN_PROGRESS", "state": "in", "completed": False}},
            {"type": {"name": "STATUS_FINAL", "description": "Postponed"}},
            {},
            None,
            "STATUS_FINAL",
        ]
        for status in rejected:
            with self.subTest(status=status):
                self.assertFalse(results_mod._status_is_final(status))


class GradeMissingEventsTests(unittest.TestCase):
    def test_grades_verified_final_without_touching_ledger(self):
        db = _make_db()
        self.addCleanup(os.unlink, db)
        yesterday = _eastern_today() - timedelta(days=1)
        candidates = [
            _candidate("espn_401001", yesterday),
            _candidate(
                "espn_401001", yesterday, bet_type="spread", pick_type="cover",
                id="spread1", selection="BOS +3.5", team="BOS", opponent="NYK",
                line=3.5, odds=-110,
            ),
            _candidate(
                "espn_401001", yesterday, bet_type="player_prop", pick_type="over",
                id="prop1", selection="Jayson Tatum Over 27.5 Points",
                team="BOS", player_name="Jayson Tatum", prop_type="Points",
                line=27.5, odds=-115,
            ),
        ]
        _archive(db, candidates, yesterday)

        conn = sqlite3.connect(db)
        conn.execute(
            "INSERT INTO game_results (game_id, game_date, home_team, away_team,"
            " home_score, away_score, winner) VALUES ('sentinel', '2026-01-01',"
            " 'LAL', 'PHX', 100, 99, 'LAL')"
        )
        conn.execute(
            "INSERT INTO player_game_stats (game_id, game_date, player_name,"
            " player_id, team, pts, min) VALUES ('sentinel', '2026-01-01',"
            " 'Sentinel Player', 's1', 'LAL', 10, '30:00')"
        )
        conn.execute(
            "INSERT INTO bet_outcomes (bet_type, game_id, actual_result)"
            " VALUES ('moneyline', 'sentinel', 'win')"
        )
        conn.execute(
            "INSERT INTO user_bets (bet_type, game_id, actual_result)"
            " VALUES ('moneyline', 'sentinel', 'win')"
        )
        conn.commit()
        conn.close()

        summary = _summary(
            "401001", yesterday, players=_boxscore())
        fake = _router({"summary?event=401001": summary})
        with mock.patch.object(results_mod, "_fetch_json", side_effect=fake):
            counts = grade_missing_events(db_path=db)

        self.assertEqual(counts["errors"], 0)
        self.assertEqual(counts["graded"], 3)
        self.assertEqual(counts["settled"], 3)
        self.assertEqual(counts["wins"], 2)
        self.assertEqual(counts["losses"], 1)
        self.assertEqual(len(fake.calls), 1)
        self.assertIn("summary?event=401001", fake.calls[0][0])
        # Bounded request through the project utility.
        self.assertLessEqual(fake.calls[0][1].get("timeout", 10), 10)
        self.assertLessEqual(fake.calls[0][1].get("retries", 1), 1)

        by_sel = {r["selection"]: r for r in _rows(db)}
        self.assertEqual(by_sel["NYK ML"]["actual_result"], "WIN")
        self.assertGreater(by_sel["NYK ML"]["profit_loss"], 0)
        self.assertEqual(by_sel["BOS +3.5"]["actual_result"], "LOSS")
        self.assertEqual(by_sel["Jayson Tatum Over 27.5 Points"]["actual_result"], "WIN")
        self.assertEqual(by_sel["Jayson Tatum Over 27.5 Points"]["actual_stat"], 30.0)
        self.assertEqual(by_sel["NYK ML"]["graded_game_id"], "espn_401001")

        # Ledger/training tables in the real DB are untouched.
        conn = sqlite3.connect(db)
        try:
            self.assertEqual(
                conn.execute("SELECT COUNT(*) FROM game_results").fetchone()[0], 1)
            self.assertEqual(
                conn.execute(
                    "SELECT COUNT(*) FROM game_results WHERE game_id='espn_401001'"
                ).fetchone()[0], 0)
            self.assertEqual(
                conn.execute("SELECT COUNT(*) FROM player_game_stats").fetchone()[0], 1)
            self.assertEqual(
                conn.execute("SELECT actual_result FROM bet_outcomes").fetchone()[0], "win")
            self.assertEqual(
                conn.execute("SELECT actual_result FROM user_bets").fetchone()[0], "win")
        finally:
            conn.close()

        # A second run finds nothing pending to fetch.
        fake2 = _router({})
        with mock.patch.object(results_mod, "_fetch_json", side_effect=fake2):
            counts2 = grade_missing_events(db_path=db)
        self.assertEqual(counts2["graded"], 0)
        self.assertEqual(counts2["requests"], 0)
        self.assertEqual(fake2.calls, [])

    def test_skips_unverified_future_old_invalid_and_existing(self):
        db = _make_db()
        self.addCleanup(os.unlink, db)
        today = _eastern_today()
        yesterday = today - timedelta(days=1)
        old_date = today - timedelta(days=results_mod.MAX_AGE_DAYS + 1)
        cases = [
            _candidate("espn_401002", yesterday, id="notfinal"),
            _candidate("espn_401003", yesterday, id="teammm"),
            _candidate("espn_401004", yesterday, id="datemm"),
            _candidate("espn_401011", yesterday, id="fetcherr"),
            _candidate("espn_401005", today + timedelta(days=1), id="future"),
            _candidate("espn_401006", today, id="todayrow"),
            _candidate("espn_401007", old_date, id="oldrow"),
            _candidate("espn_401008", yesterday, id="hasresult"),
            _candidate("espn_ABC", yesterday, id="badid"),
            _candidate("401009", yesterday, id="noprefix"),
        ]
        _archive(db, cases, yesterday)
        # Already-graded row and a row that already has a game_results entry.
        conn = sqlite3.connect(db)
        conn.execute(
            "UPDATE nba_opportunities SET actual_result='WIN' WHERE id LIKE '%noprefix%'"
            " OR selection='NYK ML' AND game_id='401009'"
        )
        conn.execute(
            "INSERT INTO game_results (game_id, game_date, home_team, away_team,"
            " home_score, away_score, winner) VALUES ('espn_401008', ?, 'NYK',"
            " 'BOS', 110, 105, 'NYK')",
            (str(yesterday),),
        )
        conn.commit()
        conn.close()

        two_days_ago = today - timedelta(days=2)
        routes = {
            "summary?event=401002": _summary(
                "401002", yesterday, status_name="STATUS_SCHEDULED", completed=False),
            "summary?event=401003": _summary(
                "401003", yesterday, home="LAL", away="PHX"),
            "summary?event=401004": _summary("401004", two_days_ago),
            "summary?event=401011": "error",
        }
        fake = _router(routes)
        with mock.patch.object(results_mod, "_fetch_json", side_effect=fake):
            counts = grade_missing_events(db_path=db)

        called_urls = [u for u, _ in fake.calls]
        self.assertEqual(len(called_urls), 4)
        for event_id in ("401002", "401003", "401004", "401011"):
            self.assertTrue(any(f"event={event_id}" in u for u in called_urls))
        for event_id in ("401005", "401006", "401007", "401008"):
            self.assertFalse(any(f"event={event_id}" in u for u in called_urls))

        self.assertEqual(counts["graded"], 0)
        self.assertEqual(counts["errors"], 1)  # only the failed fetch
        self.assertEqual(counts["fetched"], 3)
        self.assertEqual(counts["verified_final"], 2)
        for row in _rows(db):
            if row["game_id"] in ("espn_401002", "espn_401003", "espn_401004",
                                  "espn_401011", "espn_401005", "espn_401006",
                                  "espn_401007", "espn_401008"):
                self.assertIn(row["actual_result"], (None, "PENDING"))

        conn = sqlite3.connect(db)
        try:
            self.assertEqual(
                conn.execute("SELECT COUNT(*) FROM game_results").fetchone()[0], 1)
            self.assertEqual(
                conn.execute("SELECT COUNT(*) FROM player_game_stats").fetchone()[0], 0)
        finally:
            conn.close()

    def test_postponed_zero_zero_and_canceled_never_graded(self):
        """Regression: ESPN reported a postponed game as state=post with
        0-0 scores and completed=false; it must stay PENDING, not grade
        as a real final. A canceled marker also vetoes a completed flag."""
        db = _make_db()
        self.addCleanup(os.unlink, db)
        yesterday = _eastern_today() - timedelta(days=1)
        _archive(db, [
            _candidate("espn_401060", yesterday, id="postponed"),
            _candidate("espn_401061", yesterday, id="canceled"),
        ], yesterday)

        postponed = _summary(
            "401060", yesterday, home_score=0, away_score=0,
            status_name="STATUS_POSTPONED", completed=False)
        postponed_type = postponed["header"]["competitions"][0]["status"]["type"]
        postponed_type["state"] = "post"
        postponed_type["description"] = "Postponed"

        canceled = _summary(
            "401061", yesterday, status_name="STATUS_CANCELED", completed=True)

        fake = _router({
            "summary?event=401060": postponed,
            "summary?event=401061": canceled,
        })
        with mock.patch.object(results_mod, "_fetch_json", side_effect=fake):
            counts = grade_missing_events(db_path=db)

        self.assertEqual(counts["errors"], 0)
        self.assertEqual(counts["fetched"], 2)
        self.assertEqual(counts["verified_final"], 0)
        self.assertEqual(counts["graded"], 0)
        for row in _rows(db):
            self.assertIn(row["actual_result"], (None, "PENDING"))

    def test_requests_are_bounded_and_events_deduped(self):
        db = _make_db()
        self.addCleanup(os.unlink, db)
        yesterday = _eastern_today() - timedelta(days=1)
        candidates = []
        for n in (1, 2, 3):
            gid = f"espn_40200{n}"
            candidates.append(_candidate(gid, yesterday, id=f"ml{n}"))
            candidates.append(_candidate(
                gid, yesterday, bet_type="spread", pick_type="cover",
                id=f"sp{n}", selection=f"BOS +3.5 #{n}", team="BOS",
                opponent="NYK", line=3.5, odds=-110))
        _archive(db, candidates, yesterday)

        routes = {
            f"summary?event=40200{n}": _summary(f"40200{n}", yesterday)
            for n in (1, 2, 3)
        }
        fake = _router(routes)
        with mock.patch.object(results_mod, "MAX_EVENTS", 2), \
                mock.patch.object(results_mod, "_fetch_json", side_effect=fake):
            counts = grade_missing_events(db_path=db)

        self.assertEqual(counts["requests"], 2)
        self.assertEqual(len(fake.calls), 2)
        self.assertEqual(counts["graded"], 4)  # 2 rows x 2 fetched events
        self.assertEqual(counts["errors"], 0)
        pending_games = {
            r["game_id"] for r in _rows(db)
            if r["actual_result"] in (None, "PENDING")
        }
        self.assertEqual(pending_games, {"espn_402003"})

    def test_eastern_date_and_espn_sync_patch_target(self):
        db = _make_db()
        self.addCleanup(os.unlink, db)
        today = _eastern_today()
        yesterday = today - timedelta(days=1)
        _archive(db, [_candidate("espn_401020", yesterday, id="et")], yesterday)

        # 20:30 Eastern yesterday, which is already today in UTC.
        tipoff_et = datetime(
            yesterday.year, yesterday.month, yesterday.day, 20, 30, tzinfo=_EASTERN)
        tipoff_utc = tipoff_et.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
        summary = _summary("401020", yesterday)
        summary["header"]["date"] = tipoff_utc
        summary["header"]["competitions"][0]["date"] = tipoff_utc

        fake = _router({"summary?event=401020": summary})
        # Patching the project utility module (not this module) must also work.
        with mock.patch.object(espn_sync, "_fetch_json", side_effect=fake):
            counts = grade_missing_events(db_path=db)

        self.assertEqual(counts["errors"], 0)
        self.assertEqual(counts["graded"], 1)
        self.assertEqual(_rows(db)[0]["actual_result"], "WIN")

    def test_missing_game_results_table_is_treated_as_lacking(self):
        db = _make_db(with_tables=False)
        self.addCleanup(os.unlink, db)
        yesterday = _eastern_today() - timedelta(days=1)
        _archive(db, [_candidate("espn_401030", yesterday, id="notable")], yesterday)

        fake = _router({"summary?event=401030": _summary("401030", yesterday)})
        with mock.patch.object(results_mod, "_fetch_json", side_effect=fake):
            counts = grade_missing_events(db_path=db)

        self.assertEqual(counts["graded"], 1)
        self.assertEqual(_rows(db)[0]["actual_result"], "WIN")
        conn = sqlite3.connect(db)
        try:
            tables = {r[0] for r in conn.execute(
                "SELECT name FROM sqlite_master WHERE type='table'")}
            self.assertNotIn("game_results", tables)
        finally:
            conn.close()

    def test_prop_without_boxscore_stays_pending_but_team_bet_grades(self):
        db = _make_db()
        self.addCleanup(os.unlink, db)
        yesterday = _eastern_today() - timedelta(days=1)
        _archive(db, [
            _candidate("espn_401040", yesterday, id="ml"),
            _candidate(
                "espn_401040", yesterday, bet_type="player_prop", pick_type="over",
                id="prop", selection="Jayson Tatum Over 27.5 Points", team="BOS",
                player_name="Jayson Tatum", prop_type="Points", line=27.5, odds=-115),
        ], yesterday)

        # Final summary with no player box-score rows at all.
        fake = _router({"summary?event=401040": _summary("401040", yesterday)})
        with mock.patch.object(results_mod, "_fetch_json", side_effect=fake):
            counts = grade_missing_events(db_path=db)

        self.assertEqual(counts["errors"], 0)
        self.assertEqual(counts["graded"], 1)
        by_sel = {r["selection"]: r for r in _rows(db)}
        self.assertEqual(by_sel["NYK ML"]["actual_result"], "WIN")
        self.assertIn(
            by_sel["Jayson Tatum Over 27.5 Points"]["actual_result"],
            (None, "PENDING"),
        )

    def test_patched_fetch_game_box_score_used_when_summary_has_no_boxscore(self):
        db = _make_db()
        self.addCleanup(os.unlink, db)
        yesterday = _eastern_today() - timedelta(days=1)
        _archive(db, [
            _candidate(
                "espn_401050", yesterday, bet_type="player_prop", pick_type="over",
                id="prop", selection="Jayson Tatum Over 27.5 Points", team="BOS",
                player_name="Jayson Tatum", prop_type="Points", line=27.5, odds=-115),
        ], yesterday)

        box_rows = [{
            "game_id": "espn_401050", "game_date": str(yesterday),
            "player_name": "Jayson Tatum", "player_id": "9", "team": "BOS",
            "pts": 31, "reb": 8, "ast": 5, "fg3m": 2, "blk": 1, "stl": 1,
            "tov": 2, "min": "38:00",
        }]
        fake = _router({"summary?event=401050": _summary("401050", yesterday)})
        with mock.patch.object(results_mod, "_fetch_json", side_effect=fake), \
                mock.patch.object(
                    results_mod, "fetch_game_box_score", return_value=box_rows):
            counts = grade_missing_events(db_path=db)

        self.assertEqual(counts["graded"], 1)
        self.assertEqual(_rows(db)[0]["actual_result"], "WIN")
        self.assertEqual(_rows(db)[0]["actual_stat"], 31.0)

    def test_no_pending_rows_makes_no_requests(self):
        db = _make_db()
        self.addCleanup(os.unlink, db)
        fake = _router({})
        with mock.patch.object(results_mod, "_fetch_json", side_effect=fake):
            counts = grade_missing_events(db_path=db)
        self.assertEqual(counts["scanned"], 0)
        self.assertEqual(counts["graded"], 0)
        self.assertEqual(counts["errors"], 0)
        self.assertEqual(fake.calls, [])


if __name__ == "__main__":
    unittest.main()
