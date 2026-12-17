"""Tests for Milestone 3A multi-sport (NBA/NFL) ledger, DB, prefs, and account support.

All tests use temp files/dirs only. No production data is touched.
"""
import json
import os
import sqlite3
import tempfile
import unittest
from datetime import datetime
from unittest.mock import patch


class TestDatabaseMultiSport(unittest.TestCase):
    """Database migration + sport filtering for user_bets."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.db_path = os.path.join(self.tmp.name, "test.db")

    def tearDown(self):
        self.tmp.cleanup()

    def _conn(self):
        # Use a fresh connection to the temp DB, bypassing get_connection's global path
        conn = sqlite3.connect(self.db_path)
        return conn

    def test_legacy_db_without_sport_column_migrates_and_defaults_to_nba(self):
        """A legacy DB lacking 'sport' column should migrate cleanly and default to 'nba'."""
        from model import database

        # Create a legacy-style DB without sport column
        conn = sqlite3.connect(self.db_path)
        conn.execute(
            """CREATE TABLE user_bets (
                id INTEGER PRIMARY KEY AUTOINCREMENT, bet_type TEXT, game_id TEXT,
                team_or_player TEXT, prop_type TEXT, line REAL, prediction TEXT, stake REAL,
                odds REAL, model_prob REAL, model_ev REAL, actual_result TEXT, profit_loss REAL,
                closing_odds REAL, closing_implied_prob REAL, clv REAL,
                placed_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP, resolved_at TIMESTAMP
            )"""
        )
        # Insert a legacy row (no sport column)
        conn.execute(
            """INSERT INTO user_bets
               (bet_type, game_id, team_or_player, prediction, stake, odds, model_prob, model_ev, placed_at)
               VALUES ('moneyline', 'g1', 'Lakers', 'win', 10, -110, 0.6, 0.1, ?)""",
            (datetime.now().isoformat(),),
        )
        conn.commit()

        # Run migration via create_tables
        database.create_tables(conn)

        # Verify sport column exists and legacy row defaults to 'nba'
        cols = {r[1] for r in conn.execute("PRAGMA table_info(user_bets)").fetchall()}
        self.assertIn("sport", cols)

        row = conn.execute("SELECT sport FROM user_bets WHERE game_id = 'g1'").fetchone()
        # Legacy row should have NULL or default 'nba' depending on SQLite behavior;
        # our code treats missing as 'nba' via COALESCE in queries and normalize_sport
        # But the column default is 'nba' for new inserts; existing rows get NULL from ALTER.
        # The query filter uses COALESCE(sport, 'nba') so it should still be found as nba.
        # Either NULL or 'nba' is acceptable for legacy row; the important thing is it's treated as nba.
        self.assertIn(row[0], (None, "nba"))

        # Verify it shows up in nba-filtered query
        df = database.get_user_bets(conn=conn, sport="nba")
        self.assertEqual(len(df), 1)
        self.assertEqual(df.iloc[0]["game_id"], "g1")

        # Verify it shows up in "all" query
        df_all = database.get_user_bets(conn=conn, sport=None)
        self.assertEqual(len(df_all), 1)
        conn.close()

    def test_save_user_bet_defaults_sport_to_nba(self):
        from model import database

        conn = self._conn()
        database.create_tables(conn)

        database.save_user_bet({
            "bet_type": "moneyline",
            "game_id": "g2",
            "team_or_player": "Celtics",
            "prediction": "win",
            "stake": 10,
            "odds": -110,
            "model_prob": 0.6,
            "model_ev": 0.1,
        }, conn=conn)

        row = conn.execute("SELECT sport FROM user_bets WHERE game_id = 'g2'").fetchone()
        self.assertEqual(row[0], "nba")
        conn.close()

    def test_save_user_bet_stores_nfl_sport(self):
        from model import database

        conn = self._conn()
        database.create_tables(conn)

        database.save_user_bet({
            "bet_type": "total",
            "game_id": "nfl1",
            "team_or_player": "KC Chiefs",
            "prediction": "over",
            "stake": 20,
            "odds": -110,
            "model_prob": 0.55,
            "model_ev": 0.05,
            "sport": "nfl",
        }, conn=conn)

        row = conn.execute("SELECT sport FROM user_bets WHERE game_id = 'nfl1'").fetchone()
        self.assertEqual(row[0], "nfl")
        conn.close()

    def test_get_user_bets_filters_by_sport(self):
        from model import database

        conn = self._conn()
        database.create_tables(conn)

        # Insert NBA bet
        database.save_user_bet({
            "bet_type": "moneyline", "game_id": "nba1", "team_or_player": "Lakers",
            "prediction": "win", "stake": 10, "odds": -110, "model_prob": 0.6, "model_ev": 0.1,
            "sport": "nba",
        }, conn=conn)
        # Insert NFL bet
        database.save_user_bet({
            "bet_type": "total", "game_id": "nfl1", "team_or_player": "Chiefs",
            "prediction": "over", "stake": 15, "odds": -105, "model_prob": 0.55, "model_ev": 0.05,
            "sport": "nfl",
        }, conn=conn)

        all_bets = database.get_user_bets(conn=conn)
        self.assertEqual(len(all_bets), 2)

        nba_bets = database.get_user_bets(conn=conn, sport="nba")
        self.assertEqual(len(nba_bets), 1)
        self.assertEqual(nba_bets.iloc[0]["game_id"], "nba1")

        nfl_bets = database.get_user_bets(conn=conn, sport="nfl")
        self.assertEqual(len(nfl_bets), 1)
        self.assertEqual(nfl_bets.iloc[0]["game_id"], "nfl1")

        all_explicit = database.get_user_bets(conn=conn, sport="all")
        self.assertEqual(len(all_explicit), 2)
        conn.close()

    def test_get_user_performance_filters_by_sport(self):
        from model import database

        conn = self._conn()
        database.create_tables(conn)

        # NBA bet (resolved win)
        database.save_user_bet({
            "bet_type": "moneyline", "game_id": "nba1", "team_or_player": "Lakers",
            "prediction": "win", "stake": 10, "odds": -110, "model_prob": 0.6, "model_ev": 0.1,
            "sport": "nba",
        }, conn=conn)
        conn.execute("UPDATE user_bets SET actual_result='win', profit_loss=9.09, resolved_at=? WHERE game_id='nba1'",
                     (datetime.now().isoformat(),))
        # NFL bet (resolved loss)
        database.save_user_bet({
            "bet_type": "total", "game_id": "nfl1", "team_or_player": "Chiefs",
            "prediction": "over", "stake": 20, "odds": -110, "model_prob": 0.55, "model_ev": 0.05,
            "sport": "nfl",
        }, conn=conn)
        conn.execute("UPDATE user_bets SET actual_result='loss', profit_loss=-20, resolved_at=? WHERE game_id='nfl1'",
                     (datetime.now().isoformat(),))
        conn.commit()

        perf_all = database.get_user_performance(conn=conn)
        self.assertEqual(perf_all["total_bets"], 2)
        self.assertAlmostEqual(perf_all["total_profit"], -10.91, places=2)

        perf_nba = database.get_user_performance(conn=conn, sport="nba")
        self.assertEqual(perf_nba["total_bets"], 1)
        self.assertEqual(perf_nba["wins"], 1)
        self.assertAlmostEqual(perf_nba["total_profit"], 9.09, places=2)

        perf_nfl = database.get_user_performance(conn=conn, sport="nfl")
        self.assertEqual(perf_nfl["total_bets"], 1)
        self.assertEqual(perf_nfl["losses"], 1)
        self.assertAlmostEqual(perf_nfl["total_profit"], -20.0, places=2)
        conn.close()

    def test_get_user_bets_for_chart_filters_by_sport(self):
        from model import database

        conn = self._conn()
        database.create_tables(conn)

        for gid, sport, pnl in [("nba1", "nba", 10.0), ("nfl1", "nfl", -5.0)]:
            database.save_user_bet({
                "bet_type": "moneyline", "game_id": gid, "team_or_player": "X",
                "prediction": "win", "stake": 10, "odds": -110, "model_prob": 0.6, "model_ev": 0.1,
                "sport": sport,
            }, conn=conn)
            conn.execute("UPDATE user_bets SET actual_result=?, profit_loss=?, resolved_at=? WHERE game_id=?",
                         ("win" if pnl > 0 else "loss", pnl, datetime.now().isoformat(), gid))
        conn.commit()

        chart_all = database.get_user_bets_for_chart(conn=conn)
        self.assertEqual(len(chart_all), 2)
        chart_nba = database.get_user_bets_for_chart(conn=conn, sport="nba")
        self.assertEqual(len(chart_nba), 1)
        self.assertAlmostEqual(float(chart_nba.iloc[0]["profit_loss"]), 10.0)
        chart_nfl = database.get_user_bets_for_chart(conn=conn, sport="nfl")
        self.assertEqual(len(chart_nfl), 1)
        self.assertAlmostEqual(float(chart_nfl.iloc[0]["profit_loss"]), -5.0)
        conn.close()

    def test_sport_filters_strip_whitespace_and_coerce_non_strings(self):
        from model import database

        conn = self._conn()
        database.create_tables(conn)
        database.save_user_bet({
            "bet_type": "moneyline", "game_id": "blank", "team_or_player": "X",
            "prediction": "win", "stake": 10, "odds": -110, "model_prob": 0.6, "model_ev": 0.1,
            "sport": "   ",
        }, conn=conn)
        blank = conn.execute("SELECT sport FROM user_bets WHERE game_id = 'blank'").fetchone()
        self.assertEqual(blank[0], "nba")

        database.save_user_bet({
            "bet_type": "total", "game_id": "nfl1", "team_or_player": "KC",
            "prediction": "over", "stake": 15, "odds": -110, "model_prob": 0.55, "model_ev": 0.05,
            "sport": "nfl",
        }, conn=conn)
        conn.execute(
            "UPDATE user_bets SET actual_result='win', profit_loss=5, resolved_at=? WHERE game_id IN ('blank', 'nfl1')",
            (datetime.now().isoformat(),),
        )
        conn.commit()

        self.assertEqual(len(database.get_user_bets(conn=conn, sport=" nfl ")), 1)
        self.assertEqual(database.get_user_bets(conn=conn, sport=" nfl ").iloc[0]["game_id"], "nfl1")
        self.assertEqual(len(database.get_user_bets(conn=conn, sport=" all ")), 2)
        self.assertEqual(len(database.get_user_bets(conn=conn, sport=5)), 0)

        self.assertEqual(database.get_user_performance(conn=conn, sport=" nfl ")["total_bets"], 1)
        self.assertEqual(database.get_user_performance(conn=conn, sport=" all ")["total_bets"], 2)
        self.assertEqual(database.get_user_performance(conn=conn, sport=5)["total_bets"], 0)

        self.assertEqual(len(database.get_user_bets_for_chart(conn=conn, sport=" nfl ")), 1)
        self.assertEqual(len(database.get_user_bets_for_chart(conn=conn, sport=" all ")), 2)
        self.assertEqual(len(database.get_user_bets_for_chart(conn=conn, sport=5)), 0)
        conn.close()


class TestDailyBetTrackerMultiSport(unittest.TestCase):
    """Ledger + SQLite logging with mixed NBA/NFL bets."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.tracker_path = os.path.join(self.tmp.name, "bet_tracker.json")
        self.db_path = os.path.join(self.tmp.name, "test.db")
        self._patches = [
            patch("model.daily_bet_tracker.TRACKER_PATH", self.tracker_path),
            patch("model.database.DATABASE_PATH", self.db_path),
            patch("model.database._INITIALIZED_DBS", set()),
        ]
        for p in self._patches:
            p.start()

    def tearDown(self):
        for p in self._patches:
            p.stop()
        self.tmp.cleanup()

    def _make_bet(self, bet_id, sport="nba", bet_type="moneyline", stake=10.0, odds=-110,
                  status="PENDING", profit_loss=None, selection="Team A"):
        return {
            "bet_id": bet_id,
            "game_date": "2026-12-09",
            "matchup": "A @ B",
            "bet_type": bet_type,
            "pick_type": "win",
            "selection": selection,
            "line": 45.5 if bet_type == "total" else None,
            "odds": odds,
            "stake": stake,
            "potential_profit": 9.09,
            "model_prob": 0.58,
            "model_ev": 0.08,
            "status": status,
            "actual_result": None,
            "profit_loss": profit_loss,
            "placed_at": datetime.now().isoformat(),
            "sport": sport,
        }

    def test_log_bet_defaults_sport_to_nba(self):
        from model import daily_bet_tracker

        bet = self._make_bet("nba_1", sport="nba")
        del bet["sport"]  # simulate legacy caller not passing sport
        logged = daily_bet_tracker.log_bet(bet, sync_sqlite=False)
        self.assertTrue(logged)

        ledger = daily_bet_tracker.load_ledger()
        self.assertEqual(ledger["bets"][0]["sport"], "nba")

    def test_log_bet_stores_nfl_and_syncs_sqlite(self):
        from model import daily_bet_tracker
        from model import database

        nba_bet = self._make_bet("nba_1", sport="nba", selection="Lakers ML")
        nfl_bet = self._make_bet("nfl_1", sport="nfl", bet_type="total", selection="KC Over 45.5")

        self.assertTrue(daily_bet_tracker.log_bet(nba_bet, sync_sqlite=True))
        self.assertTrue(daily_bet_tracker.log_bet(nfl_bet, sync_sqlite=True))

        # Verify JSON ledger
        ledger = daily_bet_tracker.load_ledger()
        sports = {b["bet_id"]: b["sport"] for b in ledger["bets"]}
        self.assertEqual(sports["nba_1"], "nba")
        self.assertEqual(sports["nfl_1"], "nfl")

        # Verify SQLite
        conn = database.get_connection()
        try:
            rows = conn.execute("SELECT game_id, sport, bet_type FROM user_bets ORDER BY id").fetchall()
        finally:
            conn.close()
        self.assertEqual(len(rows), 2)
        self.assertEqual(rows[0], ("nba_1", "nba", "moneyline"))
        self.assertEqual(rows[1], ("nfl_1", "nfl", "total"))

    def test_summarize_bets_filters_by_sport(self):
        from model import daily_bet_tracker

        bets = [
            self._make_bet("nba_w", sport="nba", status="WIN", profit_loss=9.09, stake=10),
            self._make_bet("nba_l", sport="nba", status="LOSS", profit_loss=-10.0, stake=10),
            self._make_bet("nfl_w", sport="nfl", status="WIN", profit_loss=18.18, stake=20),
            self._make_bet("nfl_p", sport="nfl", status="PENDING", stake=15),
        ]

        all_sum = daily_bet_tracker.summarize_bets(bets)
        self.assertEqual(all_sum["total_bets"], 4)
        self.assertEqual(all_sum["pending_bets"], 1)
        self.assertEqual(all_sum["settled_bets"], 3)

        nba_sum = daily_bet_tracker.summarize_bets(bets, sport="nba")
        self.assertEqual(nba_sum["total_bets"], 2)
        self.assertEqual(nba_sum["pending_bets"], 0)
        self.assertEqual(nba_sum["record"], "1-1")
        self.assertAlmostEqual(nba_sum["net_profit_loss"], -0.91, places=2)

        nfl_sum = daily_bet_tracker.summarize_bets(bets, sport="nfl")
        self.assertEqual(nfl_sum["total_bets"], 2)
        self.assertEqual(nfl_sum["pending_bets"], 1)
        self.assertEqual(nfl_sum["record"], "1-0")
        self.assertAlmostEqual(nfl_sum["net_profit_loss"], 18.18, places=2)

        # "all" should behave same as no filter
        all_explicit = daily_bet_tracker.summarize_bets(bets, sport="all")
        self.assertEqual(all_explicit["total_bets"], 4)

    def test_ledger_performance_by_sport_and_sport_field(self):
        from model import daily_bet_tracker

        bets = [
            self._make_bet("nba_w", sport="nba", status="WIN", profit_loss=9.09, stake=10, selection="Lakers ML"),
            self._make_bet("nfl_l", sport="nfl", bet_type="total", status="LOSS", profit_loss=-10.0, stake=10, selection="KC Over 45.5"),
            self._make_bet("nfl_p", sport="nfl", status="PENDING", stake=15, selection="SF ML"),
        ]

        perf = daily_bet_tracker.ledger_performance(bets=bets)
        self.assertEqual(perf["totals"]["total_bets"], 3)
        # by_sport should have NBA and NFL
        sport_labels = [r["Sport"] for r in perf["by_sport"]]
        self.assertIn("NBA", sport_labels)
        self.assertIn("NFL", sport_labels)

        nba_row = next(r for r in perf["by_sport"] if r["Sport"] == "NBA")
        self.assertEqual(nba_row["Record"], "1-0")
        nfl_row = next(r for r in perf["by_sport"] if r["Sport"] == "NFL")
        self.assertEqual(nfl_row["Record"], "0-1")

        # Pending rows include sport
        self.assertEqual(len(perf["pending"]), 1)
        self.assertEqual(perf["pending"][0]["sport"], "nfl")

        # Settled rows include Sport
        self.assertEqual(len(perf["settled"]), 2)
        sports_in_settled = {r["Sport"] for r in perf["settled"]}
        self.assertEqual(sports_in_settled, {"NBA", "NFL"})

        # Filtered performance
        perf_nba = daily_bet_tracker.ledger_performance(bets=bets, sport="nba")
        self.assertEqual(perf_nba["totals"]["total_bets"], 1)
        self.assertEqual(len(perf_nba["by_sport"]), 1)
        self.assertEqual(perf_nba["by_sport"][0]["Sport"], "NBA")

    def test_summarize_ledger_with_sport(self):
        from model import daily_bet_tracker

        # Log mixed bets
        daily_bet_tracker.log_bet(self._make_bet("nba1", sport="nba", status="PENDING"), sync_sqlite=False)
        daily_bet_tracker.log_bet(self._make_bet("nfl1", sport="nfl", status="PENDING"), sync_sqlite=False)

        all_sum = daily_bet_tracker.summarize_ledger()
        self.assertEqual(all_sum["total_bets"], 2)
        nba_sum = daily_bet_tracker.summarize_ledger(sport="nba")
        self.assertEqual(nba_sum["total_bets"], 1)
        nfl_sum = daily_bet_tracker.summarize_ledger(sport="nfl")
        self.assertEqual(nfl_sum["total_bets"], 1)

    def test_filter_bets_by_sport_strips_whitespace_and_coerces_non_strings(self):
        from model import daily_bet_tracker

        bets = [
            {"bet_id": "nba", "sport": "nba"},
            {"bet_id": "nfl", "sport": " nfl "},
            {"bet_id": "legacy", "sport": None},
        ]
        self.assertEqual(
            [b["bet_id"] for b in daily_bet_tracker.filter_bets_by_sport(bets, " nfl ")],
            ["nfl"],
        )
        self.assertEqual(
            [b["bet_id"] for b in daily_bet_tracker.filter_bets_by_sport(bets, " all ")],
            ["nba", "nfl", "legacy"],
        )
        # Unknown non-strings normalize to nba (legacy default), and do not raise.
        self.assertEqual(
            [b["bet_id"] for b in daily_bet_tracker.filter_bets_by_sport(bets, 5)],
            ["nba", "legacy"],
        )


class TestAccountMultiSport(unittest.TestCase):
    """Shared account balance works across mixed NBA + NFL bets."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.account_path = os.path.join(self.tmp.name, "account.json")
        self.tracker_path = os.path.join(self.tmp.name, "bet_tracker.json")
        self._patch = patch("model.daily_bet_tracker.TRACKER_PATH", self.tracker_path)
        self._patch.start()

    def tearDown(self):
        self._patch.stop()
        self.tmp.cleanup()

    def test_set_balance_includes_both_nba_and_nfl_pending_stakes(self):
        from model import account

        ledger_bets = [
            {"bet_id": "nba_open", "status": "PENDING", "profit_loss": None, "stake": 10.0, "sport": "nba"},
            {"bet_id": "nfl_open", "status": "PENDING", "profit_loss": None, "stake": 15.0, "sport": "nfl"},
            {"bet_id": "nba_win", "status": "WIN", "profit_loss": 5.0, "stake": 5.0, "sport": "nba"},
        ]
        balance = account.set_balance(100.0, "deposit", path=self.account_path, ledger_bets=ledger_bets)
        # 100 reported + 10 (nba pending) + 15 (nfl pending) = 125
        self.assertEqual(balance, 125.0)
        data = account.load_account(self.account_path)
        self.assertEqual(data["balance"], 125.0)
        # Only settled bet marked applied
        self.assertEqual(data["applied_bet_ids"], ["nba_win"])

    def test_settling_nfl_bet_updates_shared_balance_idempotently(self):
        from model import account

        # Start with balance set, no bets applied
        ledger_bets = [
            {"bet_id": "nba_open", "status": "PENDING", "profit_loss": None, "stake": 10.0, "sport": "nba"},
            {"bet_id": "nfl_open", "status": "PENDING", "profit_loss": None, "stake": 20.0, "sport": "nfl"},
        ]
        account.set_balance(100.0, "deposit", path=self.account_path, ledger_bets=ledger_bets)
        # balance = 100 + 10 + 20 = 130
        self.assertEqual(account.get_balance(self.account_path), 130.0)

        # Settle NFL bet as a win (+18.18 profit)
        settled = [
            {"bet_id": "nfl_open", "status": "WIN", "profit_loss": 18.18, "stake": 20.0, "sport": "nfl"},
        ]
        delta = account.apply_settled_bets(settled, path=self.account_path)
        self.assertAlmostEqual(delta, 18.18, places=2)
        self.assertAlmostEqual(account.get_balance(self.account_path), 148.18, places=2)

        # Idempotent - applying again should not change balance
        delta2 = account.apply_settled_bets(settled, path=self.account_path)
        self.assertEqual(delta2, 0)
        self.assertAlmostEqual(account.get_balance(self.account_path), 148.18, places=2)

        # Settle NBA bet as loss
        settled_nba = [
            {"bet_id": "nba_open", "status": "LOSS", "profit_loss": -10.0, "stake": 10.0, "sport": "nba"},
        ]
        delta3 = account.apply_settled_bets(settled_nba, path=self.account_path)
        self.assertAlmostEqual(delta3, -10.0, places=2)
        self.assertAlmostEqual(account.get_balance(self.account_path), 138.18, places=2)

    def test_pending_stakes_counts_both_sports(self):
        from model import account

        ledger = [
            {"bet_id": "nba1", "status": "PENDING", "stake": 10.0, "sport": "nba"},
            {"bet_id": "nfl1", "status": "PENDING", "stake": 25.0, "sport": "nfl"},
            {"bet_id": "nba2", "status": "WIN", "stake": 5.0, "sport": "nba"},
        ]
        self.assertEqual(account.pending_stakes(ledger), 35.0)

    def test_no_pending_sport_leaves_the_other_sport_open(self):
        from model import account

        today = account._today_eastern()
        ledger_bets = [
            {"bet_id": "nba_today", "status": "PENDING", "stake": 10.0, "sport": "nba", "game_date": today},
            {"bet_id": "nfl_today", "status": "PENDING", "stake": 15.0, "sport": "nfl", "game_date": today},
            {"bet_id": "nba_future", "status": "PENDING", "stake": 4.0, "sport": "nba", "game_date": "2099-01-01"},
        ]
        balance = account.set_balance(
            100.0, "deposit", path=self.account_path, ledger_bets=ledger_bets,
            include_pending=False, sport=" NBA ",
        )
        # Today's NBA bet is treated as paid. Today's NFL stake and the future NBA stake stay open.
        self.assertEqual(balance, 119.0)
        data = account.load_account(self.account_path)
        self.assertIn("nba_today", data["applied_bet_ids"])
        self.assertNotIn("nfl_today", data["applied_bet_ids"])
        self.assertNotIn("nba_future", data["applied_bet_ids"])
        self.assertEqual(data["history"][-1]["applied_pending_ids"], ["nba_today"])


class TestPrefsMultiSport(unittest.TestCase):
    """Per-sport dashboard prefs coexistence."""

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.prefs_path = os.path.join(self.tmp.name, "dashboard_prefs.json")

    def tearDown(self):
        self.tmp.cleanup()

    def test_load_sport_prefs_defaults(self):
        from dashboard import prefs

        nba = prefs.load_sport_prefs("nba", self.prefs_path)
        self.assertEqual(nba["bankroll"], 35)
        self.assertEqual(nba["n_picks"], 3)

        nfl = prefs.load_sport_prefs("nfl", self.prefs_path)
        self.assertEqual(nfl["bankroll"], 50)
        self.assertEqual(nfl["slate_scope"], "week")
        self.assertTrue(nfl["skip_questionable_qb"])

    def test_nba_and_nfl_prefs_coexist_without_clobbering(self):
        from dashboard import prefs

        # Save NBA prefs
        prefs.save_sport_prefs("nba", {"bankroll": 100, "n_picks": 5}, self.prefs_path)
        # Save NFL prefs
        prefs.save_sport_prefs("nfl", {
            "bankroll": 200, "n_picks": 4, "slate_scope": "today",
            "skip_questionable_qb": False, "min_ev_pct": 6,
        }, self.prefs_path)

        # Reload both
        nba = prefs.load_sport_prefs("nba", self.prefs_path)
        nfl = prefs.load_sport_prefs("nfl", self.prefs_path)

        # NBA should be preserved
        self.assertEqual(nba["bankroll"], 100)
        self.assertEqual(nba["n_picks"], 5)
        # NFL should be preserved
        self.assertEqual(nfl["bankroll"], 200)
        self.assertEqual(nfl["n_picks"], 4)
        self.assertEqual(nfl["slate_scope"], "today")
        self.assertFalse(nfl["skip_questionable_qb"])
        self.assertEqual(nfl["min_ev_pct"], 6)

        # File should have both top-level NBA keys and "nfl" sub-dict
        with open(self.prefs_path) as f:
            data = json.load(f)
        self.assertEqual(data["bankroll"], 100)  # NBA top-level
        self.assertIn("nfl", data)
        self.assertEqual(data["nfl"]["bankroll"], 200)

    def test_save_nfl_then_save_nba_preserves_nfl(self):
        from dashboard import prefs

        # Save NFL first
        prefs.save_sport_prefs("nfl", {"bankroll": 300, "slate_scope": "week"}, self.prefs_path)
        # Then save NBA
        prefs.save_sport_prefs("nba", {"bankroll": 75}, self.prefs_path)

        nfl = prefs.load_sport_prefs("nfl", self.prefs_path)
        nba = prefs.load_sport_prefs("nba", self.prefs_path)
        self.assertEqual(nfl["bankroll"], 300)
        self.assertEqual(nfl["slate_scope"], "week")
        self.assertEqual(nba["bankroll"], 75)

    def test_save_prefs_preserves_nfl_subdict(self):
        from dashboard import prefs

        # Save NFL prefs first
        prefs.save_sport_prefs("nfl", {"bankroll": 150, "slate_scope": "today"}, self.prefs_path)
        # Now use legacy save_prefs (NBA-style) - should preserve nfl
        prefs.save_prefs({"bankroll": 80, "n_picks": 4}, self.prefs_path)

        with open(self.prefs_path) as f:
            data = json.load(f)
        self.assertEqual(data["bankroll"], 80)
        self.assertEqual(data["n_picks"], 4)
        self.assertIn("nfl", data)
        self.assertEqual(data["nfl"]["bankroll"], 150)
        self.assertEqual(data["nfl"]["slate_scope"], "today")

    def test_nfl_prefs_validation(self):
        from dashboard import prefs

        # slate_scope must be "week" or "today"
        nfl = prefs.normalize_nfl_prefs({"slate_scope": "month"})
        self.assertEqual(nfl["slate_scope"], "week")  # default

        nfl = prefs.normalize_nfl_prefs({"slate_scope": "today"})
        self.assertEqual(nfl["slate_scope"], "today")

        # bankroll clamped 20..500
        nfl = prefs.normalize_nfl_prefs({"bankroll": 10})
        self.assertEqual(nfl["bankroll"], 20)
        nfl = prefs.normalize_nfl_prefs({"bankroll": 999})
        self.assertEqual(nfl["bankroll"], 500)

        # skip_questionable_qb coerced to bool
        nfl = prefs.normalize_nfl_prefs({"skip_questionable_qb": False})
        self.assertFalse(nfl["skip_questionable_qb"])
        nfl = prefs.normalize_nfl_prefs({"skip_questionable_qb": "yes"})
        self.assertTrue(nfl["skip_questionable_qb"])

        # n_picks clamped 2..8
        nfl = prefs.normalize_nfl_prefs({"n_picks": 1})
        self.assertEqual(nfl["n_picks"], 2)
        nfl = prefs.normalize_nfl_prefs({"n_picks": 10})
        self.assertEqual(nfl["n_picks"], 8)

    def test_load_prefs_ignores_nfl_subdict_for_backward_compat(self):
        """load_prefs() should still return only NBA keys (no 'nfl' key leaked)."""
        from dashboard import prefs

        prefs.save_sport_prefs("nfl", {"bankroll": 200}, self.prefs_path)
        prefs.save_sport_prefs("nba", {"bankroll": 99}, self.prefs_path)

        nba = prefs.load_prefs(self.prefs_path)
        self.assertEqual(nba["bankroll"], 99)
        # load_prefs returns normalized NBA prefs only (no nfl key)
        self.assertNotIn("nfl", nba)

    def test_save_sport_prefs_relative_filename_and_unknown_sport(self):
        from dashboard import prefs

        with tempfile.TemporaryDirectory() as tmp:
            previous = os.getcwd()
            os.chdir(tmp)
            try:
                saved = prefs.save_sport_prefs("nba", {"bankroll": 40}, path="prefs.json")
                self.assertTrue(os.path.isfile(os.path.join(tmp, "prefs.json")))
                self.assertEqual(os.path.basename(saved), "prefs.json")
                loaded = prefs.load_sport_prefs("nba", path="prefs.json")
                self.assertEqual(loaded["bankroll"], 40)
            finally:
                os.chdir(previous)
            with self.assertRaises(ValueError) as ctx:
                prefs.save_sport_prefs("mlb", {"bankroll": 40}, path=os.path.join(tmp, "nope.json"))
            self.assertIn("Unsupported sport", str(ctx.exception))
            self.assertIn("mlb", str(ctx.exception))
            self.assertFalse(os.path.exists(os.path.join(tmp, "nope.json")))


class TestCrossSportSettlementGuard(unittest.TestCase):
    def test_nfl_user_bets_do_not_settle_against_nba_results(self):
        from model import database, outcome_tracker

        with tempfile.TemporaryDirectory() as tmp:
            db_path = os.path.join(tmp, "settle.db")
            conn = sqlite3.connect(db_path)
            database.create_tables(conn)
            games = (
                ("nba-mia", "2026-12-02", "MIA", "BOS", 110, 100, "MIA"),
                ("nba-dal", "2026-12-02", "DAL", "LAL", 120, 101, "DAL"),
                ("nba-den", "2026-12-02", "DEN", "PHX", 115, 108, "DEN"),
            )
            conn.executemany(
                """INSERT INTO game_results
                   (game_id, game_date, home_team, away_team, home_score, away_score, winner)
                   VALUES (?, ?, ?, ?, ?, ?, ?)""",
                games,
            )
            bets = (
                ("moneyline", "nfl-mia", "MIA", None, "win", "nfl"),
                ("spread", "nfl-dal", "DAL", -3.5, "cover", "nfl"),
                ("spread", "nfl-den", "DEN", -2.5, "cover", "nfl"),
                ("moneyline", "nba-mia-bet", "MIA", None, "win", "nba"),
            )
            conn.executemany(
                """INSERT INTO user_bets
                   (bet_type, game_id, team_or_player, line, prediction, stake, odds, sport, placed_at)
                   VALUES (?, ?, ?, ?, ?, 10, -110, ?, '2026-12-01T12:00:00')""",
                bets,
            )
            conn.commit()
            conn.close()

            def _connect():
                return sqlite3.connect(db_path)

            with patch.object(outcome_tracker, "get_connection", _connect), \
                    patch.object(outcome_tracker, "_ledger_bet_ids", return_value=set()):
                result = outcome_tracker.resolve_user_pending_bets()

            self.assertEqual(result["resolved"], 1)
            conn = sqlite3.connect(db_path)
            rows = conn.execute(
                "SELECT game_id, sport, actual_result FROM user_bets ORDER BY game_id"
            ).fetchall()
            conn.close()
            by_id = {row[0]: row for row in rows}
            self.assertEqual(by_id["nba-mia-bet"][2], "win")
            for game_id in ("nfl-mia", "nfl-dal", "nfl-den"):
                self.assertEqual(by_id[game_id][1], "nfl")
                self.assertIsNone(by_id[game_id][2])

            blocked = outcome_tracker._evaluate_bet(
                {"bet_type": "moneyline", "team_or_player": "MIA", "sport": "nfl",
                 "placed_at": "2026-12-01T12:00:00", "prediction": "win"},
                None, [], is_user=True,
            )
            self.assertIsNone(blocked)


if __name__ == "__main__":
    unittest.main()
