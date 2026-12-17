"""NFL settlement integrity: no lost updates, no re-settlement, mirror repair.

All tests use temp dirs/files and mock the ESPN network fetches; nothing
touches the production ledger, account, or databases.
"""
import json
import os
import sqlite3
import tempfile
import threading
import unittest
from unittest.mock import patch

import pandas as pd

from model import daily_bet_tracker
from model.database import create_tables
from model.nfl import weekly_card

GAME_ID = "2026_14_DEN_KC"


def _bet(bet_id="BET1", **extra):
    bet = {
        "bet_id": bet_id,
        "sport": "nfl",
        "nfl_game_id": GAME_ID,
        "season": 2026,
        "week": 14,
        "side": "home",
        "bet_type": "spread",
        "pick_type": "cover",
        "selection": "KC -3",
        "team": "KC",
        "matchup": "DEN @ KC",
        "game_date": "2026-12-14",
        "commence_time": "2026-12-14T18:00:00Z",
        "line": -3.0,
        "odds": -110,
        "stake": 10.0,
        "status": "PENDING",
        "actual_result": None,
        "profit_loss": None,
    }
    bet.update(extra)
    return bet


def _scores():
    return pd.DataFrame([{
        "game_id": GAME_ID,
        "espn_event_id": "EV1",
        "season": 2026,
        "week": 14,
        "commence_time": "2026-12-14T18:00:00Z",
        "home_team": "KC",
        "away_team": "DEN",
        "home_score": 24,
        "away_score": 17,
        "status": "STATUS_FINAL",
        "completed": True,
        "result": 7,
        "total": 41,
    }])


def _read_ledger(path):
    with open(path) as handle:
        return json.load(handle)


def _write_ledger(path, payload):
    with open(path, "w") as handle:
        json.dump(payload, handle)


class _FailingConn:
    """Delegates to a real conn but raises OperationalError on UPDATEs."""

    def __init__(self, real):
        self._real = real
        self.fail = True

    def execute(self, sql, params=()):
        if self.fail and str(sql).lstrip().upper().startswith("UPDATE"):
            raise sqlite3.OperationalError("database is locked")
        return self._real.execute(sql, params)

    def commit(self):
        return self._real.commit()


class SettlementIntegrityTests(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.ledger_path = os.path.join(self._tmp.name, "bet_tracker.json")

    def test_concurrent_append_during_fetch_survives(self):
        _write_ledger(self.ledger_path, {"bets": [_bet()]})
        concurrent = {
            "bet_id": "CONCURRENT", "sport": "nba", "bet_type": "spread",
            "selection": "LAL -2", "odds": -110, "stake": 5.0,
            "status": "PENDING", "actual_result": None, "profit_loss": None,
        }

        def fake_fetch(season=None, week=None, season_type=None):
            # Another writer appends a bet while settlement is fetching.
            ledger = _read_ledger(self.ledger_path)
            ledger["bets"].append(dict(concurrent))
            _write_ledger(self.ledger_path, ledger)
            return _scores()

        with patch.object(weekly_card, "fetch_espn_nfl_scores", side_effect=fake_fetch):
            summary = weekly_card.settle_nfl_pending_bets(
                ledger_path=self.ledger_path, verbose=False,
            )

        bets = {b["bet_id"]: b for b in _read_ledger(self.ledger_path)["bets"]}
        self.assertEqual(bets["BET1"]["status"], "WIN")
        self.assertIsNotNone(bets["BET1"]["profit_loss"])
        self.assertEqual(bets["CONCURRENT"], concurrent)
        self.assertEqual(summary["settled"], 1)
        self.assertEqual(summary["wins"], 1)
        self.assertEqual(summary["pending"], 0)
        self.assertEqual(summary["total_pending"], 1)

    def test_bet_settled_by_someone_else_is_not_resettled(self):
        _write_ledger(self.ledger_path, {"bets": [_bet()]})

        def fake_fetch(season=None, week=None, season_type=None):
            # Another settler grades BET1 (as a LOSS) during our fetch.
            ledger = _read_ledger(self.ledger_path)
            bet = ledger["bets"][0]
            bet["status"] = "LOSS"
            bet["actual_result"] = "someone else settled this"
            bet["profit_loss"] = -10.0
            bet["settled_at"] = "2026-12-15T00:00:00"
            _write_ledger(self.ledger_path, ledger)
            return _scores()

        with patch.object(weekly_card, "fetch_espn_nfl_scores", side_effect=fake_fetch):
            summary = weekly_card.settle_nfl_pending_bets(
                ledger_path=self.ledger_path, verbose=False,
            )

        bets = _read_ledger(self.ledger_path)["bets"]
        self.assertEqual(len(bets), 1)
        self.assertEqual(bets[0]["status"], "LOSS")
        self.assertEqual(bets[0]["actual_result"], "someone else settled this")
        self.assertEqual(bets[0]["profit_loss"], -10.0)
        self.assertEqual(summary["settled"], 0)
        self.assertEqual(summary["details"], [])

    def test_mirror_failure_is_reported_and_repaired_next_run(self):
        _write_ledger(self.ledger_path, {"bets": [_bet()]})
        real_conn = sqlite3.connect(os.path.join(self._tmp.name, "bets.db"))
        self.addCleanup(real_conn.close)
        create_tables(real_conn)
        real_conn.execute(
            "INSERT INTO user_bets (bet_type, game_id, team_or_player, stake, odds, sport)"
            " VALUES ('spread', 'BET1', 'KC -3', 10.0, -110, 'nfl')"
        )
        real_conn.commit()

        failing = _FailingConn(real_conn)
        first = weekly_card.settle_nfl_pending_bets(
            scores_df=_scores(), conn=failing,
            ledger_path=self.ledger_path, verbose=False,
        )
        # Ledger settled despite the mirror failure; error is reported.
        self.assertEqual(first["settled"], 1)
        self.assertGreaterEqual(first["mirror_errors"], 1)
        bet = _read_ledger(self.ledger_path)["bets"][0]
        self.assertEqual(bet["status"], "WIN")
        row = real_conn.execute(
            "SELECT actual_result, profit_loss FROM user_bets WHERE game_id = 'BET1'"
        ).fetchone()
        self.assertIsNone(row[0])

        second = weekly_card.settle_nfl_pending_bets(
            scores_df=_scores(), conn=real_conn,
            ledger_path=self.ledger_path, verbose=False,
        )
        self.assertEqual(second["settled"], 0)
        self.assertEqual(second["mirror_errors"], 0)
        self.assertGreaterEqual(second["mirrors_repaired"], 1)
        row = real_conn.execute(
            "SELECT actual_result, profit_loss FROM user_bets WHERE game_id = 'BET1'"
        ).fetchone()
        self.assertEqual(row[0], "win")
        self.assertEqual(row[1], bet["profit_loss"])

    def test_list_typed_ledger_does_not_crash(self):
        _write_ledger(self.ledger_path, [{"bet_id": "X", "status": "PENDING"}])
        summary = weekly_card.settle_nfl_pending_bets(
            scores_df=_scores(), ledger_path=self.ledger_path, verbose=False,
        )
        self.assertEqual(summary["settled"], 0)
        self.assertEqual(summary["pending"], 0)
        self.assertEqual(summary["total_pending"], 0)
        self.assertEqual(summary["details"], [])
        self.assertEqual(summary["mirror_errors"], 0)
        self.assertEqual(summary["mirrors_repaired"], 0)
        # File left untouched.
        self.assertEqual(_read_ledger(self.ledger_path),
                         [{"bet_id": "X", "status": "PENDING"}])

    def test_non_dict_entries_are_skipped_and_preserved(self):
        _write_ledger(self.ledger_path,
                      {"bets": ["junk", 42, None, _bet()]})
        summary = weekly_card.settle_nfl_pending_bets(
            scores_df=_scores(), ledger_path=self.ledger_path, verbose=False,
        )
        self.assertEqual(summary["settled"], 1)
        bets = _read_ledger(self.ledger_path)["bets"]
        self.assertEqual(bets[0], "junk")
        self.assertEqual(bets[1], 42)
        self.assertIsNone(bets[2])
        self.assertEqual(bets[3]["bet_id"], "BET1")
        self.assertEqual(bets[3]["status"], "WIN")

    def test_ledger_lock_serializes_thread_rmw_appends(self):
        _write_ledger(self.ledger_path, {"bets": []})
        errors = []

        def worker(prefix):
            try:
                for i in range(50):
                    with daily_bet_tracker.ledger_lock(self.ledger_path):
                        ledger = daily_bet_tracker.load_ledger()
                        ledger["bets"].append({"bet_id": f"{prefix}-{i}"})
                        daily_bet_tracker.save_ledger(ledger)
            except Exception as exc:  # pragma: no cover - failure path
                errors.append(exc)

        with patch.object(daily_bet_tracker, "TRACKER_PATH", self.ledger_path):
            threads = [
                threading.Thread(target=worker, args=(prefix,))
                for prefix in ("A", "B")
            ]
            for thread in threads:
                thread.start()
            for thread in threads:
                thread.join(timeout=60)
            for thread in threads:
                self.assertFalse(thread.is_alive())

        self.assertEqual(errors, [])
        bets = _read_ledger(self.ledger_path)["bets"]
        self.assertEqual(len(bets), 100)
        self.assertEqual({b["bet_id"] for b in bets},
                         {f"{p}-{i}" for p in ("A", "B") for i in range(50)})


if __name__ == "__main__":
    unittest.main()
