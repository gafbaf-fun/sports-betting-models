"""Focused regression tests for bet_core medium-severity bug fixes."""
import os
import sqlite3
import tempfile
import unittest
from unittest.mock import patch

import pandas as pd

from model import database, outcome_tracker


class TestBackToBackUserBetGrading_072B2(unittest.TestCase):
    def test_dashboard_team_bets_pass_game_id_and_date_to_dialog(self):
        import dashboard.app as app

        odds_df = pd.DataFrame([
            {
                "game_id": "espn_202",
                "commence_time": "2026-12-27T00:30:00Z",  # 2026-12-26 ET
                "home_team": "BOS",
                "away_team": "LAL",
                "bookmaker": "DraftKings",
                "market_type": "h2h",
                "home_price": 150,
                "away_price": -170,
                "spread_point": None,
            },
            {
                "game_id": "espn_202",
                "commence_time": "2026-12-27T00:30:00Z",
                "home_team": "BOS",
                "away_team": "LAL",
                "bookmaker": "DraftKings",
                "market_type": "spreads",
                "home_price": 150,
                "away_price": -170,
                "spread_point": -2.5,
            },
        ])
        team_stats = pd.DataFrame([{"team_abbrev": "BOS"}, {"team_abbrev": "LAL"}])

        with patch("model.predictor.predict_game", return_value={"home_win_prob": 0.70, "away_win_prob": 0.30}), \
                patch("model.predictor.predict_spread", return_value={
                    "expected_margin": 8.0, "home_cover_prob": 0.72, "away_cover_prob": 0.28,
                }), \
                patch.object(app, "has_tipped_off", return_value=False):
            _, ev_bets, spread_ev_bets = app._compute_team_predictions(team_stats, odds_df)

        self.assertTrue(ev_bets)
        self.assertTrue(spread_ev_bets)
        self.assertEqual(ev_bets[0].get("game_id"), "espn_202")
        self.assertEqual(ev_bets[0].get("game_date"), "2026-12-26")
        self.assertEqual(spread_ev_bets[0].get("game_id"), "espn_202")
        self.assertEqual(spread_ev_bets[0].get("game_date"), "2026-12-26")

        captured = []
        with patch.object(app, "html_block"), \
                patch.object(app, "ui_card") as mock_card, \
                patch.object(app.st, "caption"), \
                patch.object(app.st, "button", return_value=True), \
                patch.object(app, "show_bet_dialog", side_effect=captured.append):
            mock_card.return_value.__enter__.return_value = None
            app._render_recommended_column(
                "Moneyline", "", "", pd.DataFrame(ev_bets), "moneyline", "ml"
            )
        self.assertEqual(len(captured), 1)
        self.assertEqual(captured[0]["game_id"], "espn_202")
        self.assertEqual(captured[0]["game_date"], "2026-12-26")

    def test_back_to_back_tomorrow_user_bet_not_graded_against_tonight(self):
        with tempfile.TemporaryDirectory() as tmp:
            db_path = os.path.join(tmp, "b2b.db")
            conn = sqlite3.connect(db_path)
            database.create_tables(conn)
            # Tonight's game is already final: BOS won on 2026-12-25.
            conn.execute(
                """INSERT INTO game_results
                   (game_id, game_date, home_team, away_team, home_score, away_score, winner)
                   VALUES ('espn_101', '2026-12-25', 'BOS', 'NYK', 112, 101, 'BOS')"""
            )
            # Save tomorrow's bet (placed tonight on 2026-12-25 after tip-off).
            database.save_user_bet({
                "bet_type": "moneyline",
                "game_id": "espn_102",
                "game_date": "2026-12-26",
                "team_or_player": "BOS",
                "prediction": "win",
                "stake": 10.0,
                "odds": -110,
                "sport": "nba",
            }, conn=conn)
            # Also a non-ESPN id with game_date, and an old bet with neither.
            database.save_user_bet({
                "bet_type": "spread",
                "game_id": "oddsapi_hex_99",
                "game_date": "2026-12-26",
                "team_or_player": "BOS",
                "line": -3.5,
                "prediction": "cover",
                "stake": 10.0,
                "odds": -110,
                "sport": "nba",
            }, conn=conn)
            database.save_user_bet({
                "bet_type": "moneyline",
                "game_id": None,
                "team_or_player": "BOS",
                "prediction": "win",
                "stake": 10.0,
                "odds": -110,
                "sport": "nba",
            }, conn=conn)
            conn.execute("UPDATE user_bets SET placed_at = '2026-12-25 22:00:00'")
            conn.commit()
            conn.close()

            def _connect():
                return sqlite3.connect(db_path)

            with patch.object(outcome_tracker, "get_connection", _connect), \
                    patch.object(outcome_tracker, "_ledger_bet_ids", return_value=set()):
                res1 = outcome_tracker.resolve_user_pending_bets()

            # Only the legacy bet (no game_id/game_date) should settle against tonight.
            self.assertEqual(res1["resolved"], 1)
            conn = sqlite3.connect(db_path)
            rows1 = conn.execute(
                "SELECT id, game_id, actual_result FROM user_bets ORDER BY id"
            ).fetchall()
            self.assertIsNone(rows1[0][2])
            self.assertIsNone(rows1[1][2])
            self.assertEqual(rows1[2][2], "win")

            # Now tomorrow's game finishes: BOS loses to LAL.
            conn.execute(
                """INSERT INTO game_results
                   (game_id, game_date, home_team, away_team, home_score, away_score, winner)
                   VALUES ('espn_102', '2026-12-26', 'BOS', 'LAL', 95, 108, 'LAL')"""
            )
            conn.commit()
            conn.close()

            with patch.object(outcome_tracker, "get_connection", _connect), \
                    patch.object(outcome_tracker, "_ledger_bet_ids", return_value=set()):
                res2 = outcome_tracker.resolve_user_pending_bets()

            self.assertEqual(res2["resolved"], 2)
            conn = sqlite3.connect(db_path)
            rows2 = conn.execute(
                "SELECT id, actual_result FROM user_bets ORDER BY id"
            ).fetchall()
            conn.close()
            self.assertEqual(rows2[0][1], "loss")
            self.assertEqual(rows2[1][1], "loss")


class TestLogBetSqliteSync_075B2(unittest.TestCase):
    def _entry(self, bet_id="2026-12-25_BOS_ML"):
        return {
            "bet_id": bet_id,
            "game_date": "2026-12-25",
            "matchup": "NYK @ BOS",
            "bet_type": "moneyline",
            "pick_type": "moneyline",
            "selection": "BOS ML",
            "line": None,
            "odds": 120,
            "decimal_odds": 2.2,
            "stake": 10.0,
            "model_prob": 0.55,
            "model_ev": 0.21,
            "sport": "nba",
            "status": "PENDING",
            "actual_result": None,
            "profit_loss": None,
            "placed_at": "2026-12-25T15:00:00",
        }

    def test_commit_failure_retries_from_original_ledger_terms(self):
        from model import daily_bet_tracker as dbt

        class FailedCommit(sqlite3.Connection):
            def commit(self):
                raise sqlite3.OperationalError("interrupted")

        with tempfile.TemporaryDirectory() as tmp, patch.object(
            dbt, "TRACKER_PATH", os.path.join(tmp, "ledger.json")
        ):
            db = os.path.join(tmp, "bets.db")
            conn = sqlite3.connect(db)
            self.addCleanup(conn.close)
            database.create_tables(conn)
            entry = self._entry()
            with patch.object(dbt, "get_connection", lambda: sqlite3.connect(db, factory=FailedCommit)):
                with self.assertRaises(sqlite3.OperationalError):
                    dbt.log_bet(entry)
            self.assertEqual(conn.execute("SELECT COUNT(*) FROM user_bets").fetchone()[0], 0)
            with patch.object(dbt, "get_connection", lambda: sqlite3.connect(db)):
                self.assertTrue(dbt.log_bet(dict(entry, stake=99)))
                self.assertFalse(dbt.log_bet(entry))
            self.assertEqual(dbt.load_ledger()["bets"], [entry])
            self.assertEqual(conn.execute("SELECT stake FROM user_bets").fetchall(), [(10,)])

    def test_retry_after_locked_sqlite_and_crash_and_preexisting_drift(self):
        import json
        from model import daily_bet_tracker as dbt

        with tempfile.TemporaryDirectory() as tmp:
            tracker_path = os.path.join(tmp, "bet_tracker.json")
            db_path = os.path.join(tmp, "bets.db")
            conn = sqlite3.connect(db_path)
            database.create_tables(conn)
            conn.close()

            def _connect():
                return sqlite3.connect(db_path)

            class _LockedConn:
                def execute(self, *args, **kwargs):
                    raise sqlite3.OperationalError("database is locked")
                def commit(self):
                    pass
                def close(self):
                    pass

            entry = self._entry("2026-12-25_BOS_ML")
            with patch.object(dbt, "TRACKER_PATH", tracker_path):
                # 1. SQLite lock failure on first attempt must not poison retry.
                with patch.object(dbt, "get_connection", return_value=_LockedConn()):
                    with self.assertRaises(sqlite3.OperationalError):
                        dbt.log_bet(entry, sync_sqlite=True)

                # Retry after lock clears succeeds and populates both stores once.
                with patch.object(dbt, "get_connection", _connect):
                    self.assertTrue(dbt.log_bet(entry, sync_sqlite=True))
                    self.assertFalse(dbt.log_bet(entry, sync_sqlite=True))

                # 2. A failed ledger write must not publish an orphan for the standalone resolver.
                entry2 = self._entry("2026-12-25_LAL_ML")
                with patch.object(dbt, "get_connection", _connect), \
                        patch.object(dbt, "save_ledger", side_effect=OSError("disk full")):
                    with self.assertRaises(OSError):
                        dbt.log_bet(entry2, sync_sqlite=True)
                with patch.object(dbt, "get_connection", _connect):
                    with _connect() as check:
                        self.assertEqual(check.execute(
                            "SELECT COUNT(*) FROM user_bets WHERE game_id=?", (entry2["bet_id"],)
                        ).fetchone()[0], 0)
                    check.close()
                    self.assertTrue(dbt.log_bet(entry2, sync_sqlite=True))

                # 3. Pre-existing drift (bet already in JSON ledger, missing from user_bets) repairs on retry.
                entry3 = self._entry("2026-12-25_MIA_ML")
                with open(tracker_path, "r") as f:
                    raw = json.load(f)
                raw["bets"].append(entry3)
                with open(tracker_path, "w") as f:
                    json.dump(raw, f)
                with patch.object(dbt, "get_connection", _connect):
                    self.assertTrue(dbt.log_bet(entry3, sync_sqlite=True))
                    self.assertFalse(dbt.log_bet(entry3, sync_sqlite=True))

            with open(tracker_path, "r") as f:
                ledger_ids = [b["bet_id"] for b in json.load(f)["bets"]]
            conn = sqlite3.connect(db_path)
            sql_ids = [r[0] for r in conn.execute("SELECT game_id FROM user_bets ORDER BY id").fetchall()]
            conn.close()
            self.assertEqual(ledger_ids, ["2026-12-25_BOS_ML", "2026-12-25_LAL_ML", "2026-12-25_MIA_ML"])
            self.assertEqual(sql_ids, ["2026-12-25_BOS_ML", "2026-12-25_LAL_ML", "2026-12-25_MIA_ML"])


class TestSettlePendingSqliteSync_075B1(unittest.TestCase):
    def _bet(self, bet_id, status="PENDING", profit_loss=None):
        return {
            "bet_id": bet_id,
            "game_date": "2026-12-08",
            "matchup": "BOS @ ATL",
            "bet_type": "moneyline",
            "pick_type": "win",
            "selection": "ATL ML",
            "line": None,
            "odds": 150,
            "stake": 10.0,
            "model_prob": 0.50,
            "model_ev": 0.25,
            "sport": "nba",
            "status": status,
            "actual_result": "BOS 104, ATL 110" if status != "PENDING" else None,
            "profit_loss": profit_loss,
            "settled_at": "2026-12-09T01:00:00" if status != "PENDING" else None,
            "placed_at": "2026-12-08T12:00:00",
        }

    def _setup_db(self, db_path, user_bets_rows):
        conn = sqlite3.connect(db_path)
        database.create_tables(conn)
        conn.execute(
            "INSERT INTO game_results (game_id, game_date, home_team, away_team, home_score, away_score, winner)"
            " VALUES ('espn_10', '2026-12-08', 'ATL', 'BOS', 110, 104, 'ATL')"
        )
        for bet in user_bets_rows:
            conn.execute(
                "INSERT INTO user_bets (bet_type, game_id, team_or_player, stake, odds, sport, actual_result, profit_loss, placed_at)"
                " VALUES (?, ?, ?, ?, ?, 'nba', NULL, NULL, ?)",
                (bet["bet_type"], bet["bet_id"], bet["selection"], bet["stake"], bet["odds"], bet["placed_at"]),
            )
        conn.commit()
        return conn

    def test_failed_sqlite_commit_and_crash_and_preexisting_drift_recover_cleanly(self):
        import json
        from model import account, daily_card

        with tempfile.TemporaryDirectory() as tmp:
            ledger_path = os.path.join(tmp, "bet_tracker.json")
            account_path = os.path.join(tmp, "account.json")
            db_path = os.path.join(tmp, "settle.db")

            bet1 = self._bet("2026-12-08_ATL_ML_1")
            conn = self._setup_db(db_path, [bet1])
            with open(ledger_path, "w") as f:
                json.dump({"bets": [bet1]}, f)
            account.set_balance(100.0, "init", path=account_path, ledger_bets=[])

            # 1. Another process holds SQLite's write lock during settlement.
            locker = sqlite3.connect(db_path)
            locker.execute("BEGIN IMMEDIATE")
            conn.execute("PRAGMA busy_timeout = 0")
            with self.assertRaises(sqlite3.OperationalError):
                daily_card.settle_pending_bets(
                    conn=conn, ledger_path=ledger_path, verbose=False, account_path=account_path,
                )
            locker.rollback()
            locker.close()
            # Ledger must stay PENDING and account untouched after the failed SQLite write.
            with open(ledger_path) as f:
                self.assertEqual(json.load(f)["bets"][0]["status"], "PENDING")
            self.assertEqual(account.get_balance(account_path), 100.0)

            # Retry succeeds: both JSON and SQLite settled, account paid once.
            s1 = daily_card.settle_pending_bets(
                conn=conn, ledger_path=ledger_path, verbose=False, account_path=account_path,
            )
            self.assertEqual(s1["settled"], 1)
            row1 = conn.execute(
                "SELECT actual_result, profit_loss, resolved_at FROM user_bets WHERE game_id = ?",
                ("2026-12-08_ATL_ML_1",),
            ).fetchone()
            self.assertEqual(row1[0], "win")
            self.assertAlmostEqual(row1[1], 15.0)
            self.assertIsNotNone(row1[2])
            self.assertAlmostEqual(account.get_balance(account_path), 115.0)

            # 2. The ledger save fails: neither store may settle the bet.
            bet2 = self._bet("2026-12-08_ATL_ML_2")
            conn.execute(
                "INSERT INTO user_bets (bet_type, game_id, team_or_player, stake, odds, sport, placed_at)"
                " VALUES ('moneyline', ?, 'ATL ML', 10.0, 150, 'nba', '2026-12-08T12:00:00')",
                (bet2["bet_id"],),
            )
            conn.commit()
            with open(ledger_path) as f:
                raw = json.load(f)
            raw["bets"].append(bet2)
            with open(ledger_path, "w") as f:
                json.dump(raw, f)

            with patch("model.daily_card.os.replace", side_effect=OSError("simulated crash")):
                with self.assertRaises(OSError):
                    daily_card.settle_pending_bets(
                        conn=conn, ledger_path=ledger_path, verbose=False, account_path=account_path,
                    )
            self.assertEqual(conn.execute(
                "SELECT actual_result, resolved_at FROM user_bets WHERE game_id=?", (bet2["bet_id"],)
            ).fetchall(), [(None, None)])
            s2 = daily_card.settle_pending_bets(
                conn=conn, ledger_path=ledger_path, verbose=False, account_path=account_path,
            )
            self.assertEqual(s2["settled"], 1)
            self.assertAlmostEqual(account.get_balance(account_path), 130.0)
            self.assertEqual(
                conn.execute("SELECT COUNT(*) FROM user_bets WHERE game_id = ?", (bet2["bet_id"],)).fetchone()[0],
                1,
            )

            # 3. Pre-existing disagreement: JSON already WIN, SQLite row still NULL (and another missing row).
            bet3 = self._bet("2026-12-08_ATL_ML_3", status="WIN", profit_loss=15.0)
            bet4 = self._bet("2026-12-08_ATL_ML_4", status="WIN", profit_loss=15.0)
            conn.execute(
                "INSERT INTO user_bets (bet_type, game_id, team_or_player, stake, odds, sport, placed_at)"
                " VALUES ('moneyline', ?, 'ATL ML', 10.0, 150, 'nba', '2026-12-08T12:00:00')",
                (bet3["bet_id"],),
            )
            conn.commit()
            with open(ledger_path) as f:
                raw = json.load(f)
            raw["bets"].extend([bet3, bet4])
            with open(ledger_path, "w") as f:
                json.dump(raw, f)
            # Mark bet3 & bet4 already paid in account so we verify repair doesn't double-pay.
            account.apply_settled_bets(raw["bets"], path=account_path)
            bal_before_repair = account.get_balance(account_path)

            s3 = daily_card.settle_pending_bets(
                conn=conn, ledger_path=ledger_path, verbose=False, account_path=account_path,
            )
            self.assertEqual(s3["settled"], 0)
            self.assertEqual(account.get_balance(account_path), bal_before_repair)
            for bid in ("2026-12-08_ATL_ML_3", "2026-12-08_ATL_ML_4"):
                row = conn.execute(
                    "SELECT actual_result, profit_loss, resolved_at FROM user_bets WHERE game_id = ?",
                    (bid,),
                ).fetchone()
                self.assertEqual(row[0], "win", bid)
                self.assertAlmostEqual(row[1], 15.0, msg=bid)
                self.assertIsNotNone(row[2], bid)
            conn.execute("UPDATE user_bets SET actual_result='loss', profit_loss=-10 WHERE game_id=?",
                         (bet3["bet_id"],))
            conn.commit()
            for _ in range(2):
                self.assertEqual(daily_card.settle_pending_bets(
                    conn, ledger_path, False, account_path
                )["settled"], 0)
                self.assertFalse(conn.in_transaction)
            self.assertEqual(conn.execute(
                "SELECT actual_result, profit_loss FROM user_bets WHERE game_id=?", (bet3["bet_id"],)
            ).fetchall(), [("win", 15)])
            self.assertEqual(account.get_balance(account_path), bal_before_repair)
            conn.close()


    def _crash_then_corrected_score(self, crash):
        """Settle a win, die at `crash`, correct the score to a loss, retry twice."""
        import json
        from model import account, daily_card

        class _Conn(sqlite3.Connection):
            fail_commit = False
            def commit(self):
                if self.fail_commit:
                    raise sqlite3.OperationalError("simulated crash")
                super().commit()

        with tempfile.TemporaryDirectory() as tmp:
            ledger_path = os.path.join(tmp, "bet_tracker.json")
            account_path = os.path.join(tmp, "account.json")
            db_path = os.path.join(tmp, "settle.db")
            bet = self._bet("2026-12-08_ATL_ML_1")
            conn = self._setup_db(db_path, [bet])
            self.addCleanup(conn.close)
            with open(ledger_path, "w") as f:
                json.dump({"bets": [bet]}, f)
            account.set_balance(100.0, "init", path=account_path, ledger_bets=[])

            def settle(c):
                return daily_card.settle_pending_bets(c, ledger_path, False, account_path)

            crashing = sqlite3.connect(db_path, factory=_Conn)
            crashing.fail_commit = crash == "commit"
            replace = OSError("simulated crash") if crash == "replace" else os.replace
            with patch("model.daily_card.os.replace", side_effect=replace):
                with self.assertRaises((OSError, sqlite3.OperationalError)):
                    settle(crashing)
            crashing.close()

            conn.execute("UPDATE game_results SET home_score=100, away_score=104, winner='BOS'")
            conn.commit()
            settled = [settle(conn)["settled"], settle(conn)["settled"]]
            self.assertFalse(conn.in_transaction)
            with open(ledger_path) as f:
                saved = json.load(f)["bets"][0]
            rows = conn.execute("SELECT actual_result, profit_loss FROM user_bets").fetchall()
            return settled, (saved["status"], saved["profit_loss"]), rows, account.get_balance(account_path)

    def test_crash_before_ledger_save_settles_neither_store(self):
        # Nothing was settled or paid, so the retry is the first and only grading.
        self.assertEqual(
            self._crash_then_corrected_score("replace"),
            ([1, 0], ("LOSS", -10.0), [("loss", -10.0)], 90.0),
        )

    def test_crash_after_ledger_save_keeps_the_saved_result(self):
        self.assertEqual(
            self._crash_then_corrected_score("commit"),
            ([0, 0], ("WIN", 15.0), [("win", 15.0)], 115.0),
        )


class TestModelBetBackToBackGrading_089B1(unittest.TestCase):
    def test_tomorrow_model_bet_uses_game_id_and_date_not_tonights_game(self):
        with tempfile.TemporaryDirectory() as tmp:
            db_path = os.path.join(tmp, "model_b2b.db")
            conn = sqlite3.connect(db_path)
            database.create_tables(conn)
            # Tonight's game is final: BOS won on 2026-12-25.
            conn.execute(
                """INSERT INTO game_results
                   (game_id, game_date, home_team, away_team, home_score, away_score, winner)
                   VALUES ('espn_201', '2026-12-25', 'BOS', 'NYK', 115, 100, 'BOS')"""
            )
            # Bet 1: ESPN game_id for tomorrow, no game_date (simulates row logged before game_date existed).
            database.save_bet_outcome({
                "bet_type": "moneyline",
                "game_id": "espn_202",
                "team_or_player": "BOS",
                "prediction": "win",
                "odds": 120,
                "model_prob": 0.55,
                "expected_value": 0.21,
            }, conn=conn)
            # Bet 2: Odds API id with game_date for tomorrow.
            database.save_bet_outcome({
                "bet_type": "moneyline",
                "game_id": "oddsapi_hex_tomorrow",
                "game_date": "2026-12-26",
                "team_or_player": "BOS",
                "prediction": "win",
                "odds": 140,
                "model_prob": 0.55,
                "expected_value": 0.32,
            }, conn=conn)
            # Bet 3: Legacy row with neither game_id nor game_date.
            database.save_bet_outcome({
                "bet_type": "moneyline",
                "game_id": None,
                "team_or_player": "BOS",
                "prediction": "win",
                "odds": 160,
                "model_prob": 0.55,
                "expected_value": 0.43,
            }, conn=conn)
            conn.execute("UPDATE bet_outcomes SET placed_at = '2026-12-25 22:00:00'")
            conn.commit()
            conn.close()

            def _connect():
                return sqlite3.connect(db_path)

            with patch.object(outcome_tracker, "get_connection", _connect), \
                    patch("model.calibration.update_calibration_if_needed"):
                res1 = outcome_tracker.resolve_pending_bets()

            # Only the legacy bet (no game_id/game_date) resolves against tonight.
            self.assertEqual(res1["resolved"], 1)
            conn = sqlite3.connect(db_path)
            rows1 = conn.execute(
                "SELECT id, actual_result FROM bet_outcomes ORDER BY id"
            ).fetchall()
            self.assertIsNone(rows1[0][1])
            self.assertIsNone(rows1[1][1])
            self.assertEqual(rows1[2][1], "win")

            # Tomorrow's game finishes: BOS loses to LAL.
            conn.execute(
                """INSERT INTO game_results
                   (game_id, game_date, home_team, away_team, home_score, away_score, winner)
                   VALUES ('espn_202', '2026-12-26', 'BOS', 'LAL', 90, 104, 'LAL')"""
            )
            conn.commit()
            conn.close()

            with patch.object(outcome_tracker, "get_connection", _connect), \
                    patch("model.calibration.update_calibration_if_needed"):
                res2 = outcome_tracker.resolve_pending_bets()

            self.assertEqual(res2["resolved"], 2)
            conn = sqlite3.connect(db_path)
            rows2 = conn.execute(
                "SELECT id, actual_result FROM bet_outcomes ORDER BY id"
            ).fetchall()
            conn.close()
            self.assertEqual(rows2[0][1], "loss")
            self.assertEqual(rows2[1][1], "loss")


class TestStandalonePropGrading_089B2(unittest.TestCase):
    def _resolve(self, bet, box_scores):
        """Save one standalone prop, add box scores, and return its graded result."""
        with tempfile.TemporaryDirectory() as tmp:
            db_path = os.path.join(tmp, "props.db")
            conn = sqlite3.connect(db_path)
            self.addCleanup(conn.close)
            database.create_tables(conn)
            database.save_user_bet({
                "bet_type": "player_prop", "team_or_player": "Jalen Williams", "prop_type": "Points",
                "line": 20.5, "prediction": "over", "stake": 10.0, "odds": -110, **bet,
            }, conn=conn)
            conn.execute("UPDATE user_bets SET placed_at = '2026-12-25 22:00:00'")
            conn.executemany(
                "INSERT INTO player_game_stats (game_id, game_date, player_name, player_id, team, pts, min)"
                " VALUES (?, ?, ?, ?, ?, ?, '30')",
                box_scores,
            )
            conn.commit()
            with patch.object(outcome_tracker, "get_connection", lambda: sqlite3.connect(db_path)), \
                    patch.object(outcome_tracker, "_ledger_bet_ids", return_value=set()):
                outcome_tracker.resolve_user_pending_bets()
            return conn.execute("SELECT actual_result FROM user_bets").fetchone()[0]

    OTHER = ("espn_1", "2026-12-26", "Patrick Williams", "9", "CHI", 4)
    TONIGHT = ("espn_1", "2026-12-25", "Jalen Williams", "7", "OKC", 5)
    TOMORROW = ("espn_2", "2026-12-26", "Jalen Williams", "7", "OKC", 30)

    def test_shared_last_name_is_not_graded(self):
        self.assertIsNone(self._resolve({}, [self.OTHER]))
        self.assertEqual(self._resolve({}, [self.OTHER, self.TOMORROW]), "win")

    def test_prop_waits_for_its_own_game(self):
        for bet in ({"game_date": "2026-12-26"}, {"game_id": "espn_2"},
                    {"game_id": "espn_2", "game_date": "2026-12-26"}):
            with self.subTest(bet=bet):
                self.assertIsNone(self._resolve(bet, [self.TONIGHT]))
                self.assertEqual(self._resolve(bet, [self.TONIGHT, self.TOMORROW]), "win")

    def test_same_name_on_two_teams_stays_pending(self):
        twin = ("espn_3", "2026-12-26", "Jalen Williams", "8", "BOS", 2)
        self.assertIsNone(self._resolve({"game_date": "2026-12-26"}, [twin, self.TOMORROW]))

    def test_suffix_and_accents_still_match(self):
        box = [("espn_2", "2026-12-26", "Nikola Jokic", "3", "DEN", 30)]
        self.assertEqual(self._resolve({"team_or_player": "Nikola Jokić"}, box), "win")
        box = [("espn_2", "2026-12-26", "Gary Trent Jr.", "4", "MIL", 30)]
        self.assertEqual(self._resolve({"team_or_player": "Gary Trent"}, box), "win")


class TestHistoricalLearning_076(unittest.TestCase):
    GAME = {
        "id": "oddsapi_1", "completed": True, "commence_time": "2026-12-26T00:30:00Z",  # 12-25 ET
        "home_team": "Boston Celtics", "away_team": "Los Angeles Lakers",
        "scores": [{"name": "Boston Celtics", "score": "110"}, {"name": "Los Angeles Lakers", "score": "100"}],
    }
    ODDS = {
        "id": "oddsapi_1", "home_team": "Boston Celtics", "away_team": "Los Angeles Lakers",
        "bookmakers": [{"key": "draftkings", "markets": [
            {"key": "h2h", "outcomes": [{"name": "Boston Celtics", "price": 150},
                                        {"name": "Los Angeles Lakers", "price": -170}]},
            {"key": "spreads", "outcomes": [{"name": "Boston Celtics", "price": -110, "point": -3.5},
                                            {"name": "Los Angeles Lakers", "price": -110, "point": 3.5}]},
        ]}],
    }

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.db_path = os.path.join(tmp.name, "hist.db")
        self.conn = sqlite3.connect(self.db_path)
        self.addCleanup(self.conn.close)
        database.create_tables(self.conn)

    def _run(self, odds=ODDS, resolve_bet=None):
        from model import historical_learning as hl
        with patch.object(hl, "fetch_team_stats", return_value=pd.DataFrame([{"team_abbrev": "BOS"}])), \
                patch.object(hl, "fetch_historical_scores", return_value=[self.GAME]), \
                patch.object(hl, "fetch_historical_odds", return_value=[odds] if odds else []), \
                patch.object(hl, "predict_game", return_value={"home_win_prob": 0.7, "away_win_prob": 0.3}), \
                patch.object(hl, "predict_spread", return_value={"home_cover_prob": 0.7, "away_cover_prob": 0.3}), \
                patch.object(hl, "resolve_bet", resolve_bet or hl.resolve_bet), \
                patch.object(hl, "get_connection", lambda: sqlite3.connect(self.db_path)), \
                patch.object(hl.time, "sleep"), \
                patch("model.calibration.update_calibration_if_needed"):
            return hl.run_historical_learning()

    def test_evening_game_updates_the_espn_row(self):
        from model.feature_store import load_clean_game_results
        database.save_game_result({
            "game_id": "espn_9", "game_date": "2026-12-25", "home_team": "BOS", "away_team": "LAL",
            "home_score": 110, "away_score": 100, "winner": "BOS",
        }, self.conn)
        self._run(odds=None)
        rows = self.conn.execute(
            "SELECT game_id, game_date, home_team, away_team, winner FROM game_results").fetchall()
        self.assertEqual(rows, [("espn_9", "2026-12-25", "BOS", "LAL", "BOS")])
        self.assertEqual(len(load_clean_game_results(conn=self.conn)), 1)

    def test_new_evening_game_is_stored_like_espn_sync(self):
        self._run(odds=None)
        rows = self.conn.execute("SELECT game_date, home_team, away_team, winner FROM game_results").fetchall()
        self.assertEqual(rows, [("2026-12-25", "BOS", "LAL", "BOS")])

    def _bets(self):
        return self.conn.execute(
            "SELECT bet_type, team_or_player, actual_result FROM bet_outcomes ORDER BY id").fetchall()

    def test_overlapping_runs_count_each_bet_once(self):
        expected = [("moneyline", "Boston Celtics", "win"), ("spread", "Boston Celtics", "win")]
        first = self._run()
        self.assertEqual(self._bets(), expected)
        self.assertEqual((first["bets_created"], first["bets_resolved"], first["wins"]), (2, 2, 2))
        second = self._run()
        self.assertEqual(self._bets(), expected)
        self.assertEqual((second["bets_created"], second["bets_resolved"], second["wins"]), (0, 0, 0))

    def test_bet_left_unresolved_by_a_crash_is_resolved_not_duplicated(self):
        def crash(*args):
            raise KeyboardInterrupt
        with self.assertRaises(KeyboardInterrupt):
            self._run(resolve_bet=crash)
        self.assertEqual(self._bets(), [("moneyline", "Boston Celtics", None)])
        self.conn.execute("UPDATE bet_outcomes SET placed_at = '2026-12-01 00:00:00'")
        self.conn.commit()
        self._run()
        self.assertEqual(self._bets(), [("moneyline", "Boston Celtics", "win"), ("spread", "Boston Celtics", "win")])


class TestNbaLearningCalibration_077B1(unittest.TestCase):
    def test_bins_compare_home_probability_with_home_wins(self):
        from model import nba_learning
        with tempfile.TemporaryDirectory() as tmp:
            db_path = os.path.join(tmp, "learn.db")
            conn = sqlite3.connect(db_path)
            self.addCleanup(conn.close)
            database.create_tables(conn)

            def _learn(prefix, home_prob, home_wins, games=20):
                results = pd.DataFrame([
                    {"game_id": f"{prefix}{i}", "game_date": "2026-12-20", "home_team": "BOS", "away_team": "LAL",
                     "home_score": 110 if i < home_wins else 90, "away_score": 100}
                    for i in range(games)
                ])
                with patch.object(nba_learning, "fetch_team_stats", return_value=pd.DataFrame([{"x": 1}])), \
                        patch.object(nba_learning, "fetch_recent_game_results", return_value=results), \
                        patch.object(nba_learning, "predict_game", return_value={"home_win_prob": home_prob}), \
                        patch.object(nba_learning, "get_connection", lambda: sqlite3.connect(db_path)):
                    return nba_learning.learn_from_completed_games(verbose=False)

            low = _learn("low", 0.32, home_wins=6)
            _learn("high", 0.72, home_wins=14)
            # Accuracy still counts correct picks: the away side was picked and won 14 of 20.
            self.assertAlmostEqual(low["accuracy"], 0.70)
            rows = conn.execute(
                "SELECT predicted_prob_avg, actual_win_rate, calibration_factor FROM calibration_data"
                " WHERE calibration_type = 'prob_bin' ORDER BY predicted_prob_avg").fetchall()
            self.assertEqual(len(rows), 2)
            for row, expected in zip(rows, ((0.32, 0.30, 0.30 / 0.32), (0.72, 0.70, 0.70 / 0.72))):
                for got, want in zip(row, expected):
                    self.assertAlmostEqual(got, want)


class TestOddsApiUnderPrice_089B4(unittest.TestCase):
    def _under_price(self, over, under):
        from unittest.mock import MagicMock
        from model import odds_data

        games = MagicMock(headers={})
        games.json.return_value = [{
            "id": "g1", "home_team": "Boston Celtics", "away_team": "Los Angeles Lakers",
            "commence_time": "2026-12-26T00:30:00Z",
        }]
        outcomes = [{"name": "Over", "description": "Jayson Tatum", "point": 27.5, "price": over}]
        if under is not None:
            outcomes.append({"name": "Under", "description": "Jayson Tatum", "point": 27.5, "price": under})
        props = MagicMock(headers={})
        props.json.return_value = {"bookmakers": [{"title": "DraftKings", "markets": [
            {"key": "player_points_alternate", "outcomes": outcomes},
        ]}]}
        with patch.object(odds_data.config, "ODDS_SOURCE", "odds_api"), \
                patch.object(odds_data, "ODDS_API_KEY", "test"), \
                patch.object(odds_data, "_resolve_player_team", return_value="BOS"), \
                patch.object(odds_data.time, "sleep"), \
                patch.object(odds_data._SESSION, "get", side_effect=[games, props]):
            df, _ = odds_data.fetch_player_props("DraftKings")
        return df.iloc[0]["under_price"]

    def test_quoted_under_is_kept_and_only_a_missing_one_is_estimated(self):
        from model.odds_data import _estimate_under_price
        self.assertNotEqual(_estimate_under_price(-115), -105)
        self.assertEqual(self._under_price(-115, -105), -105)
        self.assertEqual(self._under_price(-115, None), _estimate_under_price(-115))
        self.assertEqual(self._under_price(-400, 300), 300)



class TestSeasonProgress_076B2(unittest.TestCase):
    def test_counts_only_this_seasons_games(self):
        import pandas as pd
        from model.feature_store import PointInTimeTeamEngine

        engine = PointInTimeTeamEngine()

        def play(start, n):
            for d in pd.date_range(start, periods=n, freq="2D"):
                engine.record_date_games([{
                    "game_date": d.strftime("%Y-%m-%d"), "home_team": "BOS", "away_team": "LAL",
                    "home_score": 110, "away_score": 100}], {})

        def progress(day):
            day = pd.to_datetime(day)
            engine.refresh_date_level_ratings(as_of_dt=day)
            return engine.get_team_snapshot("BOS", day)["season_progress"]

        play("2024-10-22", 90)
        self.assertEqual(progress("2025-04-25"), 1.0)
        self.assertEqual(progress("2025-10-21"), 0.0)  # opening night of the next season
        play("2025-10-21", 41)
        self.assertAlmostEqual(progress("2026-01-15"), 0.5)


if __name__ == "__main__":
    unittest.main()
