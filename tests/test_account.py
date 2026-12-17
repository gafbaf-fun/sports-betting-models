"""Unit tests for the real-money account balance (temp files only)."""

import contextlib
import io
import json
import os
import tempfile
import threading
import unittest
import unittest.mock

from model import account
from model import daily_bet_tracker


class AccountTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.account_path = os.path.join(self.tmp.name, "account.json")
        # Keep ledger reads inside the temp dir (never touch the real data/).
        tracker = os.path.join(self.tmp.name, "bet_tracker.json")
        patcher = unittest.mock.patch.object(daily_bet_tracker, "TRACKER_PATH", tracker)
        patcher.start()
        self.addCleanup(patcher.stop)

    def tearDown(self):
        self.tmp.cleanup()

    def test_unset_balance(self):
        self.assertIsNone(account.get_balance(self.account_path))
        self.assertFalse(os.path.exists(self.account_path))

    def test_set_and_adjust(self):
        self.assertEqual(account.set_balance(100.0, "deposit", path=self.account_path), 100.0)
        self.assertEqual(account.get_balance(self.account_path), 100.0)
        self.assertEqual(account.adjust_balance(25.0, "other sports", path=self.account_path), 125.0)
        self.assertEqual(account.get_balance(self.account_path), 125.0)
        data = account.load_account(self.account_path)
        self.assertEqual(len(data["history"]), 2)
        self.assertEqual(data["history"][-1]["delta"], 25.0)
        self.assertEqual(data["history"][-1]["reason"], "other sports")
        self.assertFalse(os.path.exists(self.account_path + ".tmp"))

    def test_adjust_raises_when_balance_unset(self):
        with self.assertRaises(ValueError) as ctx:
            account.adjust_balance(10.0, "other sports", path=self.account_path)
        self.assertEqual(str(ctx.exception), "Set the account balance first")
        self.assertFalse(os.path.exists(self.account_path))

    def test_cli_adjust_when_unset_prints_error_and_exits_nonzero(self):
        stderr = io.StringIO()
        with unittest.mock.patch.object(account, "ACCOUNT_PATH", self.account_path), \
                contextlib.redirect_stderr(stderr):
            self.assertEqual(account.main(["--adjust", "5", "--reason", "other sports"]), 1)
        self.assertIn("Set the account balance first", stderr.getvalue())
        self.assertFalse(os.path.exists(self.account_path))

    def test_set_balance_marks_settled_ledger_bets_applied(self):
        settled = [
            {"bet_id": "old_win", "status": "WIN", "profit_loss": 5.0},
            {"bet_id": "old_loss", "status": "LOSS", "profit_loss": -3.0},
            {"bet_id": "still_pending", "status": "PENDING", "profit_loss": None},
        ]
        account.set_balance(100.0, "deposit", path=self.account_path, ledger_bets=settled)
        data = account.load_account(self.account_path)
        self.assertEqual(set(data["applied_bet_ids"]), {"old_win", "old_loss"})
        # Already reflected in the manual balance, so applying them changes nothing.
        self.assertEqual(account.apply_settled_bets(settled, path=self.account_path), 0)
        self.assertEqual(account.get_balance(self.account_path), 100.0)

    def test_set_balance_adds_pending_stakes(self):
        ledger_bets = [
            {"bet_id": "win", "status": "WIN", "profit_loss": 5.0, "stake": 10.0},
            {"bet_id": "open_single", "status": "PENDING", "profit_loss": None, "stake": 10.0},
            {"bet_id": "open_parlay", "status": "PENDING", "profit_loss": None, "stake": 3.0},
        ]
        balance = account.set_balance(
            90.0, "dashboard set", path=self.account_path, ledger_bets=ledger_bets
        )
        self.assertEqual(balance, 103.0)
        self.assertEqual(account.get_balance(self.account_path), 103.0)
        data = account.load_account(self.account_path)
        last = data["history"][-1]
        self.assertEqual(last["reported_balance"], 90.0)
        self.assertEqual(last["pending_stakes"], 13.0)
        self.assertEqual(last["balance"], 103.0)
        # Only settled bets are marked applied; open bets settle later.
        self.assertEqual(data["applied_bet_ids"], ["win"])

    def test_set_balance_can_skip_pending_stakes(self):
        ledger_bets = [
            {"bet_id": "open_single", "status": "PENDING", "profit_loss": None, "stake": 13.0},
        ]
        balance = account.set_balance(
            90.0, "manual set", path=self.account_path, ledger_bets=ledger_bets,
            include_pending=False,
        )
        self.assertEqual(balance, 90.0)
        data = account.load_account(self.account_path)
        self.assertEqual(data["history"][-1]["pending_stakes"], 0.0)

    def test_no_pending_marks_pending_ids_applied_win_not_double_counted(self):
        # $10 pending win already final; DraftKings shows $110.
        pending = [
            {"bet_id": "p_win", "status": "PENDING", "profit_loss": None, "stake": 10.0},
        ]
        balance = account.set_balance(
            110.0, "dashboard set", path=self.account_path, ledger_bets=pending,
            include_pending=False,
        )
        self.assertEqual(balance, 110.0)
        data = account.load_account(self.account_path)
        self.assertIn("p_win", data["applied_bet_ids"])
        last = data["history"][-1]
        self.assertEqual(last["applied_pending_ids"], ["p_win"])
        self.assertEqual(last["applied_pending_count"], 1)
        self.assertEqual(last["pending_stakes"], 0.0)
        # 8 AM settle grades the pending bet WIN; nothing new is added.
        settled = [
            {"bet_id": "p_win", "status": "WIN", "profit_loss": 10.0, "stake": 10.0},
        ]
        self.assertEqual(account.apply_settled_bets(settled, path=self.account_path), 0)
        self.assertEqual(account.get_balance(self.account_path), 110.0)

    def test_no_pending_marks_pending_ids_applied_loss_not_double_counted(self):
        # $10 pending loss already final; DraftKings shows $90.
        pending = [
            {"bet_id": "p_loss", "status": "PENDING", "profit_loss": None, "stake": 10.0},
        ]
        balance = account.set_balance(
            90.0, "dashboard set", path=self.account_path, ledger_bets=pending,
            include_pending=False,
        )
        self.assertEqual(balance, 90.0)
        data = account.load_account(self.account_path)
        self.assertIn("p_loss", data["applied_bet_ids"])
        last = data["history"][-1]
        self.assertEqual(last["applied_pending_ids"], ["p_loss"])
        self.assertEqual(last["applied_pending_count"], 1)
        settled = [
            {"bet_id": "p_loss", "status": "LOSS", "profit_loss": -10.0, "stake": 10.0},
        ]
        self.assertEqual(account.apply_settled_bets(settled, path=self.account_path), 0)
        self.assertEqual(account.get_balance(self.account_path), 90.0)

    def test_no_pending_marks_every_pending_id_and_keeps_settled(self):
        ledger = [
            {"bet_id": "w", "status": "WIN", "profit_loss": 5.0, "stake": 10.0},
            {"bet_id": "open_a", "status": "PENDING", "profit_loss": None, "stake": 10.0},
            {"bet_id": "open_b", "status": "PENDING", "profit_loss": None, "stake": 3.0},
            {"bet_id": "v", "status": "VOID", "profit_loss": None, "stake": 99.0},
        ]
        account.set_balance(
            100.0, "manual set", path=self.account_path, ledger_bets=ledger,
            include_pending=False,
        )
        data = account.load_account(self.account_path)
        self.assertEqual(
            set(data["applied_bet_ids"]), {"w", "open_a", "open_b"}
        )
        last = data["history"][-1]
        self.assertEqual(last["applied_pending_ids"], ["open_a", "open_b"])
        self.assertEqual(last["applied_pending_count"], 2)
        # Nothing left to apply for those ids later.
        settled = [
            {"bet_id": "w", "status": "WIN", "profit_loss": 5.0, "stake": 10.0},
            {"bet_id": "open_a", "status": "LOSS", "profit_loss": -10.0, "stake": 10.0},
            {"bet_id": "open_b", "status": "WIN", "profit_loss": 1.7, "stake": 3.0},
        ]
        self.assertEqual(account.apply_settled_bets(settled, path=self.account_path), 0)
        self.assertEqual(account.get_balance(self.account_path), 100.0)

    def test_include_pending_default_leaves_pending_unapplied(self):
        ledger = [
            {"bet_id": "open", "status": "PENDING", "profit_loss": None, "stake": 10.0},
        ]
        stored = account.set_balance(
            100.0, "deposit", path=self.account_path, ledger_bets=ledger
        )
        self.assertEqual(stored, 110.0)  # open stake added back; nothing marked applied
        data = account.load_account(self.account_path)
        self.assertEqual(data["applied_bet_ids"], [])
        last = data["history"][-1]
        self.assertNotIn("applied_pending_ids", last)
        self.assertNotIn("applied_pending_count", last)
        settled = [
            {"bet_id": "open", "status": "WIN", "profit_loss": 10.0, "stake": 10.0},
        ]
        self.assertEqual(account.apply_settled_bets(settled, path=self.account_path), 10.0)
        self.assertEqual(account.get_balance(self.account_path), 120.0)

    def test_include_pending_skips_pending_bets_already_declared_paid(self):
        # Bet was declared final+paid (no-pending set), then set again with
        # include_pending=True while it is still PENDING in the ledger.
        pending = [
            {"bet_id": "p_win", "status": "PENDING", "profit_loss": None, "stake": 10.0},
        ]
        self.assertEqual(
            account.set_balance(110.0, "final set", path=self.account_path,
                                ledger_bets=pending, include_pending=False),
            110.0,
        )
        self.assertEqual(
            account.set_balance(110.0, "dashboard set", path=self.account_path,
                                ledger_bets=pending, include_pending=True),
            110.0,
        )
        data = account.load_account(self.account_path)
        last = data["history"][-1]
        self.assertEqual(last["pending_stakes"], 0.0)
        self.assertEqual(last["skipped_applied_pending_ids"], ["p_win"])
        self.assertEqual(last["skipped_applied_pending_count"], 1)
        # Settling it later adds nothing again.
        settled = [
            {"bet_id": "p_win", "status": "WIN", "profit_loss": 10.0, "stake": 10.0},
        ]
        self.assertEqual(account.apply_settled_bets(settled, path=self.account_path), 0)
        self.assertEqual(account.get_balance(self.account_path), 110.0)

    def test_include_pending_adds_only_not_yet_applied_pending_stakes(self):
        ledger = [
            {"bet_id": "paid", "status": "PENDING", "profit_loss": None, "stake": 10.0},
            {"bet_id": "open", "status": "PENDING", "profit_loss": None, "stake": 5.0},
        ]
        account.set_balance(100.0, "final set", path=self.account_path,
                            ledger_bets=[ledger[0]], include_pending=False)
        balance = account.set_balance(100.0, "dashboard set", path=self.account_path,
                                      ledger_bets=ledger, include_pending=True)
        self.assertEqual(balance, 105.0)
        data = account.load_account(self.account_path)
        last = data["history"][-1]
        self.assertEqual(last["pending_stakes"], 5.0)
        self.assertEqual(last["skipped_applied_pending_ids"], ["paid"])

    def test_pending_stakes_excludes_given_ids(self):
        ledger = [
            {"bet_id": "p1", "status": "PENDING", "stake": 10.0},
            {"bet_id": "p2", "status": "PENDING", "stake": 5.0},
            {"bet_id": "w", "status": "WIN", "stake": 8.0},
        ]
        self.assertEqual(account.pending_stakes(ledger), 15.0)
        self.assertEqual(account.pending_stakes(ledger, exclude_ids={"p1"}), 5.0)
        self.assertEqual(account.pending_stakes(ledger, exclude_ids=["p1", "p2"]), 0.0)

    def test_no_pending_keeps_future_dated_bets_open(self):
        ledger = [
            {"bet_id": "tonight", "status": "PENDING", "stake": 10.0, "game_date": "2026-12-09"},
            {"bet_id": "tomorrow", "status": "PENDING", "stake": 7.0, "game_date": "2026-12-10"},
        ]
        with unittest.mock.patch.object(account, "_today_eastern", return_value="2026-12-09"):
            stored = account.set_balance(
                100.0, "late night", path=self.account_path, ledger_bets=ledger,
                include_pending=False,
            )
        # Tonight's bet is treated as paid; tomorrow's stake is still out.
        self.assertEqual(stored, 107.0)
        data = account.load_account(self.account_path)
        self.assertIn("tonight", data["applied_bet_ids"])
        self.assertNotIn("tomorrow", data["applied_bet_ids"])
        settled = [{"bet_id": "tomorrow", "status": "WIN", "profit_loss": 6.0, "stake": 7.0}]
        self.assertEqual(account.apply_settled_bets(settled, path=self.account_path), 6.0)
        self.assertEqual(account.get_balance(self.account_path), 113.0)

    def test_rejects_non_finite_and_negative_amounts(self):
        for bad in (float("nan"), float("inf"), -5, "abc"):
            with self.assertRaises(ValueError):
                account.set_balance(bad, "bad", path=self.account_path, ledger_bets=[])
        account.set_balance(50, "ok", path=self.account_path, ledger_bets=[])
        for bad in (float("nan"), float("-inf")):
            with self.assertRaises(ValueError):
                account.adjust_balance(bad, "bad", path=self.account_path)
        self.assertEqual(account.get_balance(self.account_path), 50.0)
        with open(self.account_path) as f:
            json.loads(f.read(), parse_constant=lambda c: self.fail(f"non-JSON constant {c}"))

    def test_wrongly_typed_fields_count_as_corrupt(self):
        for payload in ({"balance": "100"}, {"balance": True}, {"balance": 5, "applied_bet_ids": [["x"]]},
                        {"balance": 5, "applied_bet_ids": "abc"}, {"balance": 5, "history": "x"}):
            with open(self.account_path, "w") as f:
                json.dump(payload, f)
            self.assertTrue(account.load_account(self.account_path).get("corrupt"), payload)
            self.assertIsNone(account.get_balance(self.account_path))
            with self.assertRaises(ValueError):
                account.set_balance(10, "x", path=self.account_path, ledger_bets=[])

    def test_apply_settled_bets_is_idempotent(self):
        account.set_balance(100.0, "deposit", path=self.account_path, ledger_bets=[])
        bets = [
            {"bet_id": "b1", "status": "WIN", "profit_loss": 10.0},
            {"bet_id": "b2", "status": "LOSS", "profit_loss": -4.0},
            {"bet_id": "b3", "status": "PUSH", "profit_loss": 0.0},
            {"bet_id": "b4", "status": "PENDING", "profit_loss": None},
        ]
        self.assertEqual(account.apply_settled_bets(bets, path=self.account_path), 6.0)
        self.assertEqual(account.get_balance(self.account_path), 106.0)
        self.assertEqual(account.apply_settled_bets(bets, path=self.account_path), 0)
        self.assertEqual(account.get_balance(self.account_path), 106.0)
        data = account.load_account(self.account_path)
        self.assertEqual(set(data["applied_bet_ids"]), {"b1", "b2", "b3"})
        self.assertTrue(any(h.get("bet_id") == "b1" for h in data["history"]))

    def test_apply_noop_when_balance_unset(self):
        bets = [{"bet_id": "b1", "status": "WIN", "profit_loss": 10.0}]
        self.assertEqual(account.apply_settled_bets(bets, path=self.account_path), 0)
        self.assertIsNone(account.get_balance(self.account_path))
        self.assertFalse(os.path.exists(self.account_path))

    def test_pending_stakes_ignores_void_and_only_counts_pending(self):
        ledger = [
            {"bet_id": "p", "status": "PENDING", "stake": 10.0},
            {"bet_id": "w", "status": "WIN", "stake": 5.0},
            {"bet_id": "l", "status": "LOSS", "stake": 8.0},
            {"bet_id": "push", "status": "PUSH", "stake": 2.0},
            {"bet_id": "v", "status": "VOID", "stake": 99.0},
            {"bet_id": "c", "status": "CANCELLED", "stake": 50.0},
        ]
        self.assertEqual(account.pending_stakes(ledger), 10.0)

    def test_set_balance_reads_ledger_when_not_given(self):
        ledger_path = os.path.join(self.tmp.name, "bet_tracker.json")
        with open(ledger_path, "w") as f:
            json.dump({"bets": [
                {"bet_id": "ledger_win", "status": "WIN", "profit_loss": 8.0, "stake": 10.0},
                {"bet_id": "ledger_pending", "status": "PENDING", "profit_loss": None,
                 "stake": 4.0},
            ]}, f)
        account.set_balance(100.0, "deposit", path=self.account_path)
        data = account.load_account(self.account_path)
        self.assertEqual(data["applied_bet_ids"], ["ledger_win"])
        # $100 reported + $4 open stake stored pre-bet.
        self.assertEqual(data["balance"], 104.0)

    def test_set_balance_with_none_ledger_reads_via_load_ledger_bets(self):
        fake_ledger = [
            {"bet_id": "settled", "status": "WIN", "profit_loss": 5.0, "stake": 10.0},
            {"bet_id": "open", "status": "PENDING", "profit_loss": None, "stake": 7.0},
            {"bet_id": "voided", "status": "VOID", "profit_loss": None, "stake": 11.0},
        ]
        with unittest.mock.patch.object(account, "load_ledger_bets", return_value=fake_ledger) as mocked:
            balance = account.set_balance(50.0, "dashboard set", path=self.account_path, ledger_bets=None)
        mocked.assert_called_once_with()
        self.assertEqual(balance, 57.0)  # only PENDING stake added
        data = account.load_account(self.account_path)
        self.assertEqual(data["applied_bet_ids"], ["settled"])
        self.assertEqual(data["history"][-1]["pending_stakes"], 7.0)

    def test_corrupt_file_raises_on_write_but_reads_stay_safe(self):
        self.assertEqual(account.load_account(self.account_path)["balance"], None)
        with open(self.account_path, "w") as f:
            f.write("{not json")
        loaded = account.load_account(self.account_path)
        self.assertIsNone(loaded["balance"])
        self.assertTrue(loaded.get("corrupt"))
        self.assertIsNone(account.get_balance(self.account_path))
        with self.assertRaises(ValueError):
            account.set_balance(100.0, "deposit", path=self.account_path)
        with self.assertRaises(ValueError):
            account.adjust_balance(5.0, "other sports", path=self.account_path)
        with self.assertRaises(ValueError):
            account.apply_settled_bets(
                [{"bet_id": "b1", "status": "WIN", "profit_loss": 1.0}],
                path=self.account_path,
            )
        with unittest.mock.patch.object(account, "ACCOUNT_PATH", self.account_path), \
                contextlib.redirect_stderr(io.StringIO()):
            self.assertEqual(account.main(["--set", "100"]), 1)
            self.assertEqual(account.main(["--adjust", "1", "--reason", "x"]), 1)
        with open(self.account_path) as f:
            self.assertEqual(f.read(), "{not json")

    def test_writes_are_atomic_and_locked(self):
        account.set_balance(100.0, "deposit", path=self.account_path)
        files = os.listdir(self.tmp.name)
        self.assertNotIn("account.json.tmp", files)
        self.assertFalse([f for f in files if f.startswith(".account_")])
        self.assertIn("account.json.lock", files)
        with open(self.account_path) as f:
            self.assertEqual(json.load(f)["balance"], 100.0)

    def test_concurrent_adjustments_are_serialized(self):
        account.set_balance(0.0, "deposit", path=self.account_path)
        errors = []

        def worker():
            for _ in range(5):
                try:
                    account.adjust_balance(1.0, "increment", path=self.account_path)
                except Exception as exc:  # pragma: no cover - failure detail
                    errors.append(exc)

        threads = [threading.Thread(target=worker) for _ in range(4)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        self.assertEqual(errors, [])
        self.assertEqual(account.get_balance(self.account_path), 20.0)
        self.assertEqual(len(account.load_account(self.account_path)["history"]), 21)

    def test_cli_set_reports_pending_stakes_and_show(self):
        ledger_path = os.path.join(self.tmp.name, "bet_tracker.json")
        with open(ledger_path, "w") as f:
            json.dump({"bets": [
                {"bet_id": "open", "status": "PENDING", "profit_loss": None, "stake": 13.0},
            ]}, f)
        out = io.StringIO()
        with unittest.mock.patch.object(account, "ACCOUNT_PATH", self.account_path), \
                unittest.mock.patch.object(daily_bet_tracker, "TRACKER_PATH", ledger_path), \
                contextlib.redirect_stdout(out):
            self.assertEqual(account.main(["--set", "90", "--reason", "deposit"]), 0)
            self.assertEqual(account.get_balance(self.account_path), 103.0)
            self.assertEqual(account.main(["--adjust", "7", "--reason", "other sports"]), 0)
            self.assertEqual(account.main(["--show"]), 0)
        self.assertIn(
            "DraftKings balance $90.00 + $13.00 open NBA stakes = $103.00", out.getvalue()
        )
        self.assertEqual(account.get_balance(self.account_path), 110.0)
        with unittest.mock.patch.object(account, "ACCOUNT_PATH", self.account_path):
            with self.assertRaises(SystemExit):
                account.main(["--adjust", "5"])

    def test_cli_set_no_pending_skips_open_stakes(self):
        ledger_path = os.path.join(self.tmp.name, "bet_tracker.json")
        with open(ledger_path, "w") as f:
            json.dump({"bets": [
                {"bet_id": "open", "status": "PENDING", "profit_loss": None, "stake": 13.0},
                {"bet_id": "voided", "status": "VOID", "profit_loss": None, "stake": 99.0},
            ]}, f)
        out = io.StringIO()
        with unittest.mock.patch.object(account, "ACCOUNT_PATH", self.account_path), \
                unittest.mock.patch.object(daily_bet_tracker, "TRACKER_PATH", ledger_path), \
                contextlib.redirect_stdout(out):
            self.assertEqual(
                account.main(["--set", "90", "--reason", "deposit", "--no-pending"]),
                0,
            )
        self.assertEqual(account.get_balance(self.account_path), 90.0)
        text = out.getvalue()
        self.assertIn("open NBA stakes not added", text)
        self.assertNotIn("+ $13.00 open NBA stakes", text)


if __name__ == "__main__":
    unittest.main()
