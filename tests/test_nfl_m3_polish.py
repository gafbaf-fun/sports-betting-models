"""Milestone 3 polish regressions (reviewer non-blocking findings 1-6).

Temp ledgers/DBs only; the default tracker path is exercised only via a
patched ``TRACKER_PATH`` pointing at a temp file, with
``model.account.get_balance`` mocked where the real account would be read.
No production ``data/`` file is touched.
"""
import contextlib
import io
import json
import os
import sqlite3
import stat
import tempfile
import unittest
from datetime import datetime, timezone
from pathlib import Path
from unittest.mock import patch

from model import daily_bet_tracker
from model.database import create_tables
from model.daily_card import settle_pending_bets
from model.nfl import prop_card as pc
from model.nfl import weekly_card
from model.nfl import weekly_card as wc
from model.nfl.prop_card import build_nfl_prop_bet_record, log_nfl_prop_bet

NOW = datetime(2026, 12, 11, 18, 0, tzinfo=timezone.utc)
FUTURE = "2026-12-14T18:00:00Z"
AFTER_KICKOFF = datetime(2026, 12, 14, 19, 0, tzinfo=timezone.utc)


def _row(**overrides):
    row = dict(
        game_id="2026_14_MIN_NE", season=2026, week=14,
        player_name="A Receiver", player_id="00-ALPHA", espn_player_id="111",
        prop_type="Receptions", commence_time=FUTURE, line=5, side="over",
        odds=-110, under_price=120, odds_estimated=False,
        p_over=0.50, p_under=0.35, p_push=0.15, fair_under_odds=143,
        model_prob=0.5, model_ev=0.99, fair_odds=-143,
        platform="Old", selection="Old Over", bet_id="stale",
    )
    row.update(overrides)
    return row


def _ticket(stake=5.0, **overrides):
    return build_nfl_prop_bet_record(_row(**overrides), stake)


def _nba_bet(**overrides):
    bet = {
        "bet_id": "2026-12-08_ATL_ML", "game_date": "2026-12-08",
        "matchup": "BOS @ ATL", "bet_type": "moneyline", "pick_type": "win",
        "selection": "ATL ML", "line": None, "odds": 156, "stake": 9.0,
        "to_pay": 23.0, "model_prob": 0.58, "model_ev": 0.08,
        "status": "PENDING", "actual_result": None, "profit_loss": None,
        "placed_at": "2026-12-08T12:00:00", "sport": "nba",
    }
    bet.update(overrides)
    return bet


def _log_entry(bet_id="new_bet_1"):
    return {
        "bet_id": bet_id, "game_date": "2026-12-08", "matchup": "BOS @ ATL",
        "bet_type": "moneyline", "pick_type": "win", "selection": "ATL ML",
        "line": None, "odds": -110, "stake": 5.0, "model_prob": 0.55,
        "model_ev": 0.05, "status": "PENDING", "actual_result": None,
        "profit_loss": None, "placed_at": "2026-12-08T12:00:00", "sport": "nba",
    }


def _mode(path):
    return stat.S_IMODE(os.stat(path).st_mode)


class ExposureFailClosedTests(unittest.TestCase):
    """Finding 1: the weekly prop exposure cap must fail closed."""

    def test_default_path_balance_unavailable_raises(self):
        for label, mock_kwargs in (
            ("none", {"return_value": None}),
            ("raises", {"side_effect": RuntimeError("account offline")}),
        ):
            with self.subTest(label=label), tempfile.TemporaryDirectory() as tmp:
                ledger = Path(tmp) / "bet_tracker.json"
                ticket = _ticket(5.0)
                with patch.object(daily_bet_tracker, "TRACKER_PATH", str(ledger)), \
                        patch("model.account.get_balance", **mock_kwargs):
                    with self.assertRaises(ValueError) as ctx:
                        log_nfl_prop_bet(ticket, sync_sqlite=False, now=NOW)
                self.assertIn(
                    "cannot verify weekly prop exposure: bankroll unavailable; "
                    "pass bankroll=", str(ctx.exception))
                self.assertFalse(ledger.exists())

    def test_unresolved_season_week_with_bankroll_raises(self):
        with tempfile.TemporaryDirectory() as tmp:
            ledger = Path(tmp) / "bet_tracker.json"
            # Non-canonical game_id and no season/week fields: unresolvable.
            ticket = _ticket(5.0, game_id="g1", season=None, week=None)
            with self.assertRaises(ValueError) as ctx:
                log_nfl_prop_bet(ticket, ledger_path=str(ledger),
                                 bankroll=100.0, now=NOW, sync_sqlite=False)
            self.assertIn("season/week", str(ctx.exception))
            self.assertFalse(ledger.exists())
            # Same skip rule as 1a: a custom path with no bankroll= skips.
            self.assertTrue(log_nfl_prop_bet(
                ticket, ledger_path=str(ledger), now=NOW, sync_sqlite=False))
            with open(ledger) as handle:
                self.assertEqual(len(json.load(handle)["bets"]), 1)


class KickoffDedupTests(unittest.TestCase):
    """Finding 2: kickoff gate applies only to new tickets, after dedup."""

    def test_duplicate_relog_after_kickoff_repairs_mirror(self):
        with tempfile.TemporaryDirectory() as tmp:
            ledger = os.path.join(tmp, "bet_tracker.json")
            ticket = _ticket(5.0)
            with open(ledger, "w") as handle:
                json.dump({"bets": [ticket]}, handle)
            conn = sqlite3.connect(os.path.join(tmp, "bets.db"))
            self.addCleanup(conn.close)
            create_tables(conn)
            # Existing bet_id, kickoff now past: no raise, mirror repaired.
            self.assertFalse(log_nfl_prop_bet(
                dict(ticket), ledger_path=ledger, conn=conn, bankroll=100.0,
                now=AFTER_KICKOFF))
            rows = conn.execute(
                "SELECT sport, game_id FROM user_bets WHERE game_id = ?",
                (ticket["bet_id"],)).fetchall()
            self.assertEqual(rows, [("nfl", ticket["bet_id"])])
            with open(ledger) as handle:
                self.assertEqual(json.load(handle)["bets"], [ticket])
            # A genuinely new ticket after kickoff is still rejected.
            new_ticket = _ticket(5.0, player_id="00-BETA",
                                 player_name="B Receiver", espn_player_id="222")
            with self.assertRaises(ValueError):
                log_nfl_prop_bet(new_ticket, ledger_path=ledger, conn=conn,
                                 bankroll=100.0, now=AFTER_KICKOFF)
            with open(ledger) as handle:
                self.assertEqual(len(json.load(handle)["bets"]), 1)


class MirrorErrorCliTests(unittest.TestCase):
    """Finding 3: mirror_errors surface on stderr with a non-zero exit."""

    def test_weekly_cli_mirror_errors(self):
        summary = {"settled": 0, "pending": 0, "mirror_errors": 2}
        out, err = io.StringIO(), io.StringIO()
        with patch.object(weekly_card, "settle_nfl_pending_bets",
                          return_value=summary) as settle, \
                contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            code = weekly_card.main(["--settle", "--no-card"])
        settle.assert_called_once()
        self.assertNotEqual(code, 0)
        self.assertIn("WARNING", err.getvalue())
        self.assertIn("mirror_errors=2", err.getvalue())

    def test_prop_cli_mirror_errors(self):
        summary = {"settled": 1, "wins": 1, "losses": 0, "pushes": 0,
                   "pending": 0, "manual_settled": 0, "mirror_errors": 1}
        out, err = io.StringIO(), io.StringIO()
        with patch.object(weekly_card, "settle_nfl_pending_bets",
                          return_value=summary) as settle, \
                contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            code = pc.main(["--settle", "--no-card"])
        settle.assert_called_once_with(verbose=False, include_manual=True)
        self.assertNotEqual(code, 0)
        self.assertIn("WARNING", err.getvalue())
        self.assertIn("mirror_errors=1", err.getvalue())


class JunkLedgerTests(unittest.TestCase):
    """Finding 4: NBA settle / log_bet / record_closing_odds vs junk ledgers."""

    def _conn_with_final_game(self, tmp):
        conn = sqlite3.connect(os.path.join(tmp, "bets.db"))
        self.addCleanup(conn.close)
        create_tables(conn)
        conn.execute(
            "INSERT INTO game_results (game_id, game_date, home_team, away_team,"
            " home_score, away_score, winner) VALUES (?, ?, ?, ?, ?, ?, ?)",
            ("espn_10", "2026-12-08", "ATL", "BOS", 110, 104, "ATL"))
        conn.commit()
        return conn

    def test_nba_settle_list_ledger_and_bets_none_do_not_raise(self):
        for label, payload in (
            ("list", [{"bet_id": "x"}, "junk"]),
            ("bets-none", {"bets": None}),
            ("bets-string", {"bets": "junk"}),
        ):
            with self.subTest(label=label), tempfile.TemporaryDirectory() as tmp:
                ledger = os.path.join(tmp, "bet_tracker.json")
                with open(ledger, "w") as handle:
                    json.dump(payload, handle)
                original = Path(ledger).read_bytes()
                conn = self._conn_with_final_game(tmp)
                summary = settle_pending_bets(conn=conn, ledger_path=ledger,
                                              verbose=False)
                self.assertEqual(summary["settled"], 0)
                self.assertEqual(summary["pending"], 0)
                self.assertEqual(summary["total_pending"], 0)
                self.assertEqual(summary["details"], [])
                # Nothing settled, so the malformed file is left untouched.
                self.assertEqual(Path(ledger).read_bytes(), original)

    def test_nba_settle_skips_and_preserves_junk_entries(self):
        with tempfile.TemporaryDirectory() as tmp:
            ledger = os.path.join(tmp, "bet_tracker.json")
            valid = _nba_bet()
            with open(ledger, "w") as handle:
                json.dump({"bets": ["junk", 42, None, valid]}, handle)
            conn = self._conn_with_final_game(tmp)
            summary = settle_pending_bets(conn=conn, ledger_path=ledger,
                                          verbose=False)
            self.assertEqual(summary["settled"], 1)
            with open(ledger) as handle:
                bets = json.load(handle)["bets"]
            self.assertEqual(bets[:3], ["junk", 42, None])
            self.assertEqual(bets[3]["bet_id"], valid["bet_id"])
            self.assertEqual(bets[3]["status"], "WIN")

    def test_log_bet_junk_ledgers(self):
        # List-typed ledger: ValueError, file not clobbered.
        with tempfile.TemporaryDirectory() as tmp:
            ledger = os.path.join(tmp, "bet_tracker.json")
            Path(ledger).write_bytes(b'[{"bet_id": "x"}]')
            original = Path(ledger).read_bytes()
            with patch.object(daily_bet_tracker, "TRACKER_PATH", ledger):
                with self.assertRaises(ValueError):
                    daily_bet_tracker.log_bet(_log_entry(), sync_sqlite=False)
            self.assertEqual(Path(ledger).read_bytes(), original)

        # bets: None reads as empty and the bet is logged.
        with tempfile.TemporaryDirectory() as tmp:
            ledger = os.path.join(tmp, "bet_tracker.json")
            with open(ledger, "w") as handle:
                json.dump({"created_at": "2026-01-01", "bets": None}, handle)
            entry = _log_entry("none_bets_1")
            with patch.object(daily_bet_tracker, "TRACKER_PATH", ledger):
                self.assertTrue(daily_bet_tracker.log_bet(entry, sync_sqlite=False))
            with open(ledger) as handle:
                data = json.load(handle)
            self.assertEqual(data["created_at"], "2026-01-01")
            self.assertEqual([b["bet_id"] for b in data["bets"]], ["none_bets_1"])

        # Non-dict entries are skipped for dedup and preserved on write.
        with tempfile.TemporaryDirectory() as tmp:
            ledger = os.path.join(tmp, "bet_tracker.json")
            existing = _log_entry("existing_1")
            with open(ledger, "w") as handle:
                json.dump({"bets": ["junk", 42, None, existing]}, handle)
            with patch.object(daily_bet_tracker, "TRACKER_PATH", ledger):
                self.assertTrue(daily_bet_tracker.log_bet(
                    _log_entry("fresh_1"), sync_sqlite=False))
                self.assertFalse(daily_bet_tracker.log_bet(
                    _log_entry("existing_1"), sync_sqlite=False))
            with open(ledger) as handle:
                bets = json.load(handle)["bets"]
            self.assertEqual(bets[:3], ["junk", 42, None])
            self.assertEqual(bets[3]["bet_id"], "existing_1")
            self.assertEqual(bets[4]["bet_id"], "fresh_1")

    def test_record_closing_odds_junk_ledgers(self):
        for label, payload in (
            ("list", [{"bet_id": "clv1"}]),
            ("bets-none", {"bets": None}),
        ):
            with self.subTest(label=label), tempfile.TemporaryDirectory() as tmp:
                ledger = os.path.join(tmp, "bet_tracker.json")
                with open(ledger, "w") as handle:
                    json.dump(payload, handle)
                original = Path(ledger).read_bytes()
                with patch.object(daily_bet_tracker, "TRACKER_PATH", ledger):
                    self.assertFalse(daily_bet_tracker.record_closing_odds(
                        "clv1", -115, sync_sqlite=False))
                self.assertEqual(Path(ledger).read_bytes(), original)

        # Junk entries are skipped in the search and preserved on write.
        with tempfile.TemporaryDirectory() as tmp:
            ledger = os.path.join(tmp, "bet_tracker.json")
            valid = _log_entry("clv1")
            with open(ledger, "w") as handle:
                json.dump({"bets": ["junk", valid, 42]}, handle)
            with patch.object(daily_bet_tracker, "TRACKER_PATH", ledger):
                self.assertTrue(daily_bet_tracker.record_closing_odds(
                    "clv1", -115, sync_sqlite=False))
            with open(ledger) as handle:
                bets = json.load(handle)["bets"]
            self.assertEqual(bets[0], "junk")
            self.assertEqual(bets[2], 42)
            self.assertEqual(bets[1]["closing_odds"], -115.0)
            self.assertIn("clv", bets[1])


class InjuryNoteTests(unittest.TestCase):
    """Finding 5: benign report_status "Note" is allowed, rest fail closed."""

    def test_note_allowed_suspended_still_blocked(self):
        for status in ("Note", "note", "NOTE", " Note "):
            with self.subTest(status=status):
                self.assertIsNone(pc._injury_block_reason(status))
                self.assertIsNone(pc._injury_block_reason(
                    status, skip_questionable=False))
        self.assertEqual(pc._injury_block_reason("Suspended"), "Suspended")
        self.assertIsNotNone(pc._injury_block_reason(
            "Suspended", skip_questionable=False))


class LedgerModeTests(unittest.TestCase):
    """Finding 6: atomic writes preserve file mode (mkstemp defaults 0600)."""

    def test_daily_ledger_mode_preserved_and_new_file_0644(self):
        with tempfile.TemporaryDirectory() as tmp:
            ledger = os.path.join(tmp, "bet_tracker.json")
            with patch.object(daily_bet_tracker, "TRACKER_PATH", ledger):
                # New ledger defaults to 0644, not mkstemp's 0600.
                self.assertTrue(daily_bet_tracker.log_bet(
                    _log_entry("mode_1"), sync_sqlite=False))
                self.assertEqual(_mode(ledger), 0o644)
                # An existing 0644 file stays 0644 across a rewrite...
                self.assertTrue(daily_bet_tracker.log_bet(
                    _log_entry("mode_2"), sync_sqlite=False))
                self.assertEqual(_mode(ledger), 0o644)
                # ...and any other existing mode is preserved as-is.
                os.chmod(ledger, 0o640)
                self.assertTrue(daily_bet_tracker.log_bet(
                    _log_entry("mode_3"), sync_sqlite=False))
                self.assertEqual(_mode(ledger), 0o640)

    def test_weekly_atomic_write_and_prop_ledger_mode_preserved(self):
        with tempfile.TemporaryDirectory() as tmp:
            card = os.path.join(tmp, "card.json")
            Path(card).write_text('{"a": 1}')
            os.chmod(card, 0o644)
            wc._atomic_write(card, {"bets": []})
            self.assertEqual(_mode(card), 0o644)
            os.chmod(card, 0o640)
            wc._atomic_write(card, {"bets": []})
            self.assertEqual(_mode(card), 0o640)

            fresh = os.path.join(tmp, "fresh.json")
            wc._atomic_write(fresh, {"bets": []})
            self.assertEqual(_mode(fresh), 0o644)

            # prop_card's ledger write goes through weekly_card._atomic_write.
            ledger = Path(tmp) / "bet_tracker.json"
            ledger.write_text('{"bets": []}')
            os.chmod(ledger, 0o644)
            self.assertTrue(log_nfl_prop_bet(
                _ticket(5.0), ledger_path=str(ledger), sync_sqlite=False, now=NOW))
            self.assertEqual(_mode(str(ledger)), 0o644)


if __name__ == "__main__":
    unittest.main()
