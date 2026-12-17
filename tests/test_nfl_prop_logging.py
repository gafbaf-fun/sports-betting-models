"""Offline tests for NFL player prop tickets and tracker persistence."""
import json
from datetime import datetime, timezone
from pathlib import Path
import sqlite3
import tempfile
import unittest
from unittest.mock import patch

from model.nfl.prop_card import build_nfl_prop_bet_record as build, log_nfl_prop_bet as log

# Frozen pre-kickoff clock: fixtures use a 2026-12-14T18:00:00Z kickoff, so
# logging must be evaluated against a deterministic "now" before that time.
NOW = datetime(2026, 12, 14, 12, 0, tzinfo=timezone.utc)


class PropLoggingTests(unittest.TestCase):
    def setUp(self):
        # odds_estimated/commence_time are explicit: unparseable estimates now
        # fail closed (finding 7b) and past/missing kickoffs are rejected (6).
        self.row = dict(game_id="g1", player_name="A Receiver", prop_type="Receptions",
                        commence_time="2026-12-14T18:00:00Z",
                        line=5, side="over", odds=-110, under_price=120,
                        odds_estimated=False,
                        p_over=.50, p_under=.35, p_push=.15, fair_under_odds=143,
                        model_prob=.5, model_ev=.99, fair_odds=-143,
                        platform="Old", selection="Old Over", bet_id="stale")
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path = Path(tmp.name) / "ledger.json"

    def test_invalid_tickets(self):
        for key, values in {
            "game_id": [None, " "], "player_name": [None, ""],
            "prop_type": ["Unknown", None], "line": [None, "bad", float("inf"), -1],
            "side": ["both", "", None], "odds": [None, "bad", 99, -99, float("nan")],
            "stake": [0, -2, .001, True, None, float("inf"), float("nan")],
        }.items():
            for value in values:
                with self.subTest(key=key, value=value), self.assertRaises(ValueError):
                    log({**self.row, "stake": 3, key: value}, ledger_path=self.path)
        self.assertFalse(self.path.exists())
        for key, values in {"odds": ["bad", "", 99, False, float("nan")],
                            "side": ["", "wrong"]}.items():
            for value in values:
                with self.assertRaises(ValueError):
                    build(self.row, 5, **{key: value})

    def test_side_change(self):
        ticket = build(dict(self.row, best_under_book="New"), 5, side="Under")
        self.assertEqual(ticket["selection"], "A Receiver Under 5 Receptions")
        self.assertEqual(ticket["model_prob"], .35)
        self.assertEqual(ticket["fair_odds"], 143)
        self.assertEqual(ticket["odds"], 120)
        self.assertEqual(ticket["platform"], "New")
        self.assertAlmostEqual(ticket["model_ev"], .35 * 1.2 - .50)
        with self.assertRaises(ValueError):
            build(dict(self.row, under_price=None), 5, side="under")

    def test_manual_price(self):
        for mode in ("FAIR_ODDS_ONLY", "ESTIMATED_MAIN_ODDS"):
            row = dict(self.row, side=None, over_only=True, odds_estimated=True,
                       pricing_mode=mode, over_price=-115)
            with self.assertRaises(ValueError):
                build(row, 5)
            with self.assertRaises(ValueError):
                build(row, 5, side="under", odds=150)
            ticket = build(row, 5, odds=150, bookmaker="New")
            self.assertEqual(ticket["side"], "over")
            self.assertEqual(ticket["pricing_mode"], mode)
            self.assertTrue(ticket["source_odds_estimated"])
            self.assertFalse(ticket["odds_estimated"])
            self.assertEqual(ticket["odds_source"], "manual")
            self.assertEqual(ticket["platform"], "New")
            self.assertAlmostEqual(ticket["model_ev"], .4)
            self.assertEqual(build(ticket, 5), ticket)

    def test_distinct_ids(self):
        variants = [{}, dict(line=5.5), dict(is_alternate=True), dict(side="under"),
                    dict(player_name="A-Receiver"), dict(game_id="g2"),
                    dict(prop_type="Passing Yards")]
        ids = [build(dict(self.row, **v), 5)["bet_id"] for v in variants]
        self.assertEqual(len(set(ids)), len(ids))
        self.assertEqual(build(self.row, 8, odds=110)["bet_id"], ids[0])

    def test_repair_mirror_without_touching_nba(self):
        ticket = build(self.row, 5)
        nba = dict(sport="nba", bet_id=ticket["bet_id"])
        self.path.write_text(json.dumps({"bets": [nba]}))
        with patch("model.database.get_connection", side_effect=AssertionError):
            self.assertTrue(log(ticket, self.path, now=NOW))
        original = self.path.read_bytes()
        conn = sqlite3.connect(":memory:")
        self.addCleanup(conn.close)
        conn.execute("""CREATE TABLE user_bets (bet_type, game_id, team_or_player, prop_type,
                     line, prediction, stake, odds, model_prob, model_ev, sport, actual_result,
                     profit_loss, placed_at)""")
        conn.execute("INSERT INTO user_bets(game_id, sport, stake) VALUES (?, 'nba', 3)",
                     (ticket["bet_id"],))
        for _ in range(2):
            self.assertFalse(log(dict(ticket, stake=10), self.path, conn, now=NOW))
        self.assertEqual(conn.execute("SELECT sport, stake FROM user_bets ORDER BY sport").fetchall(),
                         [("nba", 3), ("nfl", 5)])
        self.assertEqual(original, self.path.read_bytes())
        self.assertEqual(json.loads(original)["bets"][0], nba)

    def test_atomic_replace_failure(self):
        self.path.write_text('{"bets":[]}')
        with patch("os.replace", side_effect=OSError), self.assertRaises(OSError):
            log(build(self.row, 5), self.path, now=NOW)
        self.assertEqual(self.path.read_text(), '{"bets":[]}')
        # ledger_lock sidecar (.lock) is expected; no temp files may remain.
        self.assertEqual(
            sorted(p.name for p in self.path.parent.iterdir() if not p.name.endswith(".lock")),
            [self.path.name])

    def test_resolved_ticket_keeps_game_id_and_recovers_settled_mirror(self):
        game = "2026_10_MIN_NE"
        ticket = build(dict(self.row, game_id=game, player_id="00-1234567"), 5)
        self.assertEqual(ticket["bet_id"], "NFL_PROP_2026_10_MIN_NE_00_1234567_RECEPTIONS_MAIN_OVER_5")
        saved = dict(ticket, status="WIN", actual_result="6 receptions", profit_loss=4.55,
                     settled_at="2026-11-10T23:00:00")
        self.path.write_text(json.dumps({"bets": [saved]}))
        conn = sqlite3.connect(":memory:")
        self.addCleanup(conn.close)
        self.assertFalse(log(ticket, self.path, conn))
        self.assertEqual(conn.execute("SELECT actual_result,profit_loss,resolved_at FROM user_bets").fetchone(),
                         ("win", 4.55, saved["settled_at"]))

    def test_wrong_sport_and_non_pending_entries_rejected(self):
        for change in (dict(sport="nba"), dict(bet_type="spread"), dict(status="LOSS")):
            with self.assertRaises(ValueError):
                log(dict(build(self.row, 5), **change), self.path)
        self.assertFalse(self.path.exists())

    def test_default_tracker_uses_owned_connection(self):
        db = self.path.with_suffix(".db")
        # Default-path logging reads the real account balance for the weekly
        # cap (finding 5) and now fails closed when it is unavailable
        # (Milestone 3 polish 1a: a None balance raises instead of skipping
        # the cap; polish 1b also needs a resolvable season/week). Pin a
        # resolvable balance and season/week so this stays hermetic.
        with patch("model.daily_bet_tracker.TRACKER_PATH", self.path), patch(
                "model.account.get_balance", return_value=1000.0), patch(
                "model.database.get_connection", side_effect=lambda: sqlite3.connect(db)):
            self.assertTrue(log(build(dict(self.row, season=2026, week=14), 5), now=NOW))
        conn = sqlite3.connect(db)
        self.addCleanup(conn.close)
        self.assertEqual(conn.execute("SELECT sport FROM user_bets").fetchall(), [("nfl",)])
