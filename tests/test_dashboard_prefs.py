import json
import os
import tempfile
import unittest

from dashboard import prefs


class TestDashboardPrefs(unittest.TestCase):
    def test_defaults_when_missing(self):
        with tempfile.TemporaryDirectory() as td:
            p = os.path.join(td, "prefs.json")
            got = prefs.load_prefs(p)
        self.assertEqual(got["bankroll"], 35)
        self.assertEqual(got["n_picks"], 3)
        self.assertEqual(got["parlay_stake"], 1.0)
        self.assertEqual(got["min_ev_pct"], 5)
        self.assertEqual(got["sizing_method"], "growth")
        self.assertFalse(got["diversify"])
        self.assertTrue(got["dk_mode"])
        self.assertTrue(got["whole_dollars"])

    def test_save_and_load_roundtrip(self):
        with tempfile.TemporaryDirectory() as td:
            p = os.path.join(td, "nested", "prefs.json")
            prefs.save_prefs(
                {
                    "bankroll": 123,
                    "n_picks": 6,
                    "parlay_stake": 2.5,
                    "min_ev_pct": 12,
                    "sizing_method": "equal",
                    "diversify": True,
                    "dk_mode": False,
                    "whole_dollars": False,
                },
                p,
            )
            got = prefs.load_prefs(p)
        self.assertEqual(got["bankroll"], 123)
        self.assertEqual(got["n_picks"], 6)
        # Cents mode (whole_dollars False) keeps a cents parlay stake.
        self.assertEqual(got["parlay_stake"], 2.5)
        self.assertEqual(got["min_ev_pct"], 12)
        self.assertEqual(got["sizing_method"], "equal")
        self.assertTrue(got["diversify"])
        self.assertFalse(got["dk_mode"])
        self.assertFalse(got["whole_dollars"])

    def test_parlay_stake_rounds_to_whole_dollar_half_up(self):
        cases = [
            (1.2, 1.0),
            (1.5, 2.0),
            (2.49, 2.0),
            (2.5, 3.0),
            (0.1, 0.0),
        ]
        for raw, expected in cases:
            with self.subTest(raw=raw):
                got = prefs.normalize_prefs({"bankroll": 100, "parlay_stake": raw})
                self.assertEqual(got["parlay_stake"], expected)

    def test_clamps_values(self):
        with tempfile.TemporaryDirectory() as td:
            p = os.path.join(td, "prefs.json")
            prefs.save_prefs(
                {
                    "bankroll": 5,  # below min
                    "n_picks": 99,  # above max
                    "parlay_stake": 9999.0,
                    "min_ev_pct": -10,
                    "sizing_method": "nope",
                    "whole_dollars": "maybe",
                },
                p,
            )
            got = prefs.load_prefs(p)
        self.assertEqual(got["bankroll"], 20)
        self.assertEqual(got["n_picks"], 8)
        self.assertEqual(got["min_ev_pct"], 0)
        self.assertEqual(got["sizing_method"], "growth")
        self.assertTrue(got["whole_dollars"])
        # parlay_stake clamped relative to bankroll if >= bankroll
        self.assertLess(got["parlay_stake"], got["bankroll"])

    def test_ignores_unknown_keys(self):
        with tempfile.TemporaryDirectory() as td:
            p = os.path.join(td, "prefs.json")
            prefs.save_prefs({"bankroll": 50, "unknown_key": "x"}, p)
            with open(p, "r", encoding="utf-8") as f:
                data = json.load(f)
        self.assertEqual(data["bankroll"], 50)
        self.assertNotIn("unknown_key", data)

    def test_corrupt_json_returns_defaults(self):
        with tempfile.TemporaryDirectory() as td:
            p = os.path.join(td, "prefs.json")
            with open(p, "w", encoding="utf-8") as f:
                f.write("{not json")
            got = prefs.load_prefs(p)
        self.assertEqual(got, prefs.DEFAULT_PREFS)


class TestCardWidgetRepeatedChanges(unittest.TestCase):
    """AppTest regression: card-page widgets must accept consecutive changes.

    Runs in a temp dir; no real data/ access. Scoring is stubbed.
    """

    def test_repeated_changes_stick_and_persist(self):
        try:
            from streamlit.testing.v1 import AppTest
        except Exception as e:  # pragma: no cover - streamlit testing unavailable
            self.skipTest(f"AppTest unavailable: {e}")

        repo_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        with tempfile.TemporaryDirectory() as td:
            prefs_path = os.path.join(td, "dashboard_prefs.json")
            account_path = os.path.join(td, "account.json")
            tracker_path = os.path.join(td, "bet_tracker.json")
            script = f"""
import sys
sys.path.insert(0, {repo_root!r})

import dashboard.app as app
import dashboard.prefs as prefs_mod
from model import account as account_mod
from model import daily_bet_tracker

prefs_mod.PREFS_PATH = {prefs_path!r}
account_mod.ACCOUNT_PATH = {account_path!r}
daily_bet_tracker.TRACKER_PATH = {tracker_path!r}

app.score_slate = lambda include_threes=False: {{
    "generated_at": "2026-12-09T12:00:00",
    "source": "test",
    "slate_date": "2026-12-09",
    "slate": [],
    "candidates_scored": 0,
    "eligible_count": 0,
}}
app.load_scored_slate = lambda **kw: None
app.save_scored_slate = lambda scored: None
app.assemble_card = lambda scored, **kw: {{"picks": [], "sizing": None}}

app.page_card()
"""
            at = AppTest.from_string(script, default_timeout=60)
            at.run()
            self.assertEqual([str(e.value) for e in at.exception], [])

            def slider(key, value):
                at.slider(key=key).set_value(value).run()
                self.assertEqual([str(e.value) for e in at.exception], [])
                self.assertEqual(at.slider(key=key).value, value)

            def disk():
                with open(prefs_path, "r", encoding="utf-8") as f:
                    return json.load(f)

            for v in (40, 45, 50, 20):
                slider("card_bankroll", v)
            self.assertEqual(disk()["bankroll"], 20)

            for v in (4, 5, 6, 2):
                slider("card_n_picks", v)
            self.assertEqual(disk()["n_picks"], 2)

            for v in (8, 9, 3):
                slider("card_min_ev_pct", v)
            self.assertEqual(disk()["min_ev_pct"], 3)

            for v in ("equal", "growth", "equal", "growth"):
                at.radio(key="card_sizing_method").set_value(v).run()
                self.assertEqual([str(e.value) for e in at.exception], [])
                self.assertEqual(at.radio(key="card_sizing_method").value, v)
            self.assertEqual(disk()["sizing_method"], "growth")

            # Remaining card-page prefs widgets take consecutive changes too.
            for key, pref_key in (
                ("card_diversify", "diversify"),
                ("card_dk_mode", "dk_mode"),
                ("card_whole_dollars", "whole_dollars"),
            ):
                current = bool(at.checkbox(key=key).value)
                for v in (not current, current, not current, current):
                    at.checkbox(key=key).set_value(v).run()
                    self.assertEqual([str(e.value) for e in at.exception], [])
                    self.assertEqual(at.checkbox(key=key).value, v)
                self.assertEqual(disk()[pref_key], current)

    def test_parlay_stake_survives_bankroll_changes(self):
        """AppTest regression: moving the bankroll must not reset the parlay kicker."""
        try:
            from streamlit.testing.v1 import AppTest
        except Exception as e:  # pragma: no cover - streamlit testing unavailable
            self.skipTest(f"AppTest unavailable: {e}")

        repo_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        with tempfile.TemporaryDirectory() as td:
            prefs_path = os.path.join(td, "dashboard_prefs.json")
            account_path = os.path.join(td, "account.json")
            tracker_path = os.path.join(td, "bet_tracker.json")
            script = f"""
import sys
sys.path.insert(0, {repo_root!r})

import dashboard.app as app
import dashboard.prefs as prefs_mod
from model import account as account_mod
from model import daily_bet_tracker

prefs_mod.PREFS_PATH = {prefs_path!r}
account_mod.ACCOUNT_PATH = {account_path!r}
daily_bet_tracker.TRACKER_PATH = {tracker_path!r}

app.score_slate = lambda include_threes=False: {{
    "generated_at": "2026-12-09T12:00:00",
    "source": "test",
    "slate_date": "2026-12-09",
    "slate": [],
    "candidates_scored": 0,
    "eligible_count": 0,
}}
app.load_scored_slate = lambda **kw: None
app.save_scored_slate = lambda scored: None
def capture(scored, **kw):
    app.st.session_state["seen_controls"] = kw
    return {{"picks": [], "sizing": None}}
app.assemble_card = capture

app.page_card()
"""
            at = AppTest.from_string(script, default_timeout=60)
            at.run()
            self.assertEqual([str(e.value) for e in at.exception], [])

            self.assertFalse(at.toggle(key="card_parlay_enabled").value)
            self.assertEqual(at.session_state["seen_controls"]["parlay_stake"], 0)
            self.assertEqual(at.session_state["seen_controls"]["max_props"], 1)
            at.slider(key="card_max_props").set_value(0).run()
            at.slider(key="card_max_teams").set_value(2).run()
            at.toggle(key="card_parlay_enabled").set_value(True).run()
            at.number_input(key="card_parlay_stake").set_value(3.0).run()
            self.assertEqual(at.session_state["seen_controls"]["parlay_stake"], 3)
            self.assertEqual(at.session_state["seen_controls"]["max_props"], 0)
            self.assertEqual(at.session_state["seen_controls"]["max_teams"], 2)
            at.toggle(key="card_parlay_enabled").set_value(False).run()
            self.assertEqual(at.session_state["seen_controls"]["parlay_stake"], 0)
            self.assertFalse(prefs.load_prefs(prefs_path)["parlay_enabled"])
            self.assertEqual([str(e.value) for e in at.exception], [])
            self.assertEqual(at.number_input(key="card_parlay_stake").value, 3.0)

            for v in (50, 60, 35, 20):
                at.slider(key="card_bankroll").set_value(v).run()
                self.assertEqual([str(e.value) for e in at.exception], [])
                self.assertEqual(at.slider(key="card_bankroll").value, v)
                self.assertEqual(at.number_input(key="card_parlay_stake").value, 3.0)

            with open(prefs_path, "r", encoding="utf-8") as f:
                self.assertEqual(json.load(f)["parlay_stake"], 3.0)

    def test_controls_survive_visiting_another_page(self):
        """AppTest regression: leaving the card page and coming back must keep the
        user's changes (and must not overwrite saved prefs with stale defaults)."""
        try:
            from streamlit.testing.v1 import AppTest
        except Exception as e:  # pragma: no cover - streamlit testing unavailable
            self.skipTest(f"AppTest unavailable: {e}")

        repo_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        with tempfile.TemporaryDirectory() as td:
            prefs_path = os.path.join(td, "dashboard_prefs.json")
            account_path = os.path.join(td, "account.json")
            tracker_path = os.path.join(td, "bet_tracker.json")
            script = f"""
import sys
sys.path.insert(0, {repo_root!r})
import streamlit as st

import dashboard.app as app
import dashboard.prefs as prefs_mod
from model import account as account_mod
from model import daily_bet_tracker

prefs_mod.PREFS_PATH = {prefs_path!r}
account_mod.ACCOUNT_PATH = {account_path!r}
daily_bet_tracker.TRACKER_PATH = {tracker_path!r}

app.score_slate = lambda include_threes=False: {{"generated_at": "2026-12-09T12:00:00",
    "source": "test", "slate_date": "2026-12-09", "slate": []}}
app.load_scored_slate = lambda **kw: None
app.save_scored_slate = lambda scored: None
app.assemble_card = lambda scored, **kw: {{"picks": [], "sizing": None}}

if st.session_state.get("which_page", "card") == "card":
    app.page_card()
else:
    st.write("other page")
"""
            at = AppTest.from_string(script, default_timeout=60)
            at.run()
            at.slider(key="card_bankroll").set_value(120).run()
            at.slider(key="card_n_picks").set_value(5).run()
            at.number_input(key="card_parlay_stake").set_value(4.0).run()
            at.slider(key="card_min_ev_pct").set_value(8).run()
            at.radio(key="card_sizing_method").set_value("equal").run()
            at.checkbox(key="card_whole_dollars").set_value(False).run()

            at.session_state["which_page"] = "other"
            at.run()
            at.session_state["which_page"] = "card"
            at.run()
            self.assertEqual([str(e.value) for e in at.exception], [])
            self.assertEqual(at.slider(key="card_bankroll").value, 120)
            self.assertEqual(at.slider(key="card_n_picks").value, 5)
            self.assertEqual(at.number_input(key="card_parlay_stake").value, 4.0)
            self.assertEqual(at.slider(key="card_min_ev_pct").value, 8)
            self.assertEqual(at.radio(key="card_sizing_method").value, "equal")
            self.assertFalse(at.checkbox(key="card_whole_dollars").value)
            with open(prefs_path, "r", encoding="utf-8") as f:
                saved = json.load(f)
            self.assertEqual(
                (saved["bankroll"], saved["n_picks"], saved["parlay_stake"],
                 saved["min_ev_pct"], saved["sizing_method"], saved["whole_dollars"]),
                (120, 5, 4.0, 8, "equal", False),
            )

    def test_card_page_survives_corrupt_account_file(self):
        """AppTest regression: a corrupt account file shows an error but the page (and the
        set-balance form used to repair it) still renders."""
        try:
            from streamlit.testing.v1 import AppTest
        except Exception as e:  # pragma: no cover - streamlit testing unavailable
            self.skipTest(f"AppTest unavailable: {e}")

        repo_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        for payload in ("{not json", '{"balance": "abc"}', '{"balance": 5, "applied_bet_ids": [1]}'):
            with tempfile.TemporaryDirectory() as td:
                prefs_path = os.path.join(td, "dashboard_prefs.json")
                account_path = os.path.join(td, "account.json")
                tracker_path = os.path.join(td, "bet_tracker.json")
                with open(account_path, "w") as f:
                    f.write(payload)
                script = f"""
import sys
sys.path.insert(0, {repo_root!r})
import dashboard.app as app
import dashboard.prefs as prefs_mod
from model import account as account_mod
from model import daily_bet_tracker

prefs_mod.PREFS_PATH = {prefs_path!r}
account_mod.ACCOUNT_PATH = {account_path!r}
daily_bet_tracker.TRACKER_PATH = {tracker_path!r}
app.score_slate = lambda include_threes=False: {{"generated_at": "2026-12-09T12:00:00",
    "source": "test", "slate_date": "2026-12-09", "slate": []}}
app.load_scored_slate = lambda **kw: None
app.save_scored_slate = lambda scored: None
app.assemble_card = lambda scored, **kw: {{"picks": [], "sizing": None}}
app.page_card()
"""
                at = AppTest.from_string(script, default_timeout=60).run()
                self.assertEqual([str(e.value) for e in at.exception], [], payload)
                self.assertTrue(any("corrupt" in e.value for e in at.error), payload)
                self.assertIsNotNone(at.number_input(key="set_bal_input"))

    def test_balance_prefill_refreshes_when_open_stakes_appear(self):
        """AppTest regression: logging bets changes the DraftKings pre-fill; the field
        must follow it so a stale value can't be resubmitted (overstating the balance)."""
        try:
            from streamlit.testing.v1 import AppTest
        except Exception as e:  # pragma: no cover - streamlit testing unavailable
            self.skipTest(f"AppTest unavailable: {e}")

        repo_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        with tempfile.TemporaryDirectory() as td:
            prefs_path = os.path.join(td, "dashboard_prefs.json")
            account_path = os.path.join(td, "account.json")
            tracker_path = os.path.join(td, "bet_tracker.json")
            with open(account_path, "w") as f:
                json.dump({"balance": 103.0, "applied_bet_ids": [], "history": []}, f)
            script = f"""
import sys
sys.path.insert(0, {repo_root!r})
import dashboard.app as app
import dashboard.prefs as prefs_mod
from model import account as account_mod
from model import daily_bet_tracker

prefs_mod.PREFS_PATH = {prefs_path!r}
account_mod.ACCOUNT_PATH = {account_path!r}
daily_bet_tracker.TRACKER_PATH = {tracker_path!r}
app.score_slate = lambda include_threes=False: {{"generated_at": "2026-12-09T12:00:00",
    "source": "test", "slate_date": "2026-12-09", "slate": []}}
app.load_scored_slate = lambda **kw: None
app.save_scored_slate = lambda scored: None
app.assemble_card = lambda scored, **kw: {{"picks": [], "sizing": None}}
app.page_card()
"""
            at = AppTest.from_string(script, default_timeout=60).run()
            self.assertEqual(at.number_input(key="set_bal_input").value, 103.0)
            with open(tracker_path, "w") as f:
                json.dump({"bets": [{"bet_id": "b1", "status": "PENDING", "stake": 35.0,
                                     "game_date": "2026-12-10"}]}, f)
            at.run()
            self.assertEqual([str(e.value) for e in at.exception], [])
            self.assertEqual(at.number_input(key="set_bal_input").value, 68.0)


    def test_submitting_one_balance_form_keeps_the_other_forms_input(self):
        """AppTest regression: setting the balance must not wipe a half-typed adjustment."""
        try:
            from streamlit.testing.v1 import AppTest
        except Exception as e:  # pragma: no cover - streamlit testing unavailable
            self.skipTest(f"AppTest unavailable: {e}")

        repo_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        with tempfile.TemporaryDirectory() as td:
            prefs_path = os.path.join(td, "dashboard_prefs.json")
            account_path = os.path.join(td, "account.json")
            tracker_path = os.path.join(td, "bet_tracker.json")
            with open(account_path, "w") as f:
                json.dump({"balance": 103.0, "applied_bet_ids": [], "history": []}, f)
            script = f"""
import sys
sys.path.insert(0, {repo_root!r})
import dashboard.app as app
import dashboard.prefs as prefs_mod
from model import account as account_mod
from model import daily_bet_tracker

prefs_mod.PREFS_PATH = {prefs_path!r}
account_mod.ACCOUNT_PATH = {account_path!r}
daily_bet_tracker.TRACKER_PATH = {tracker_path!r}
app.score_slate = lambda include_threes=False: {{"generated_at": "2026-12-09T12:00:00",
    "source": "test", "slate_date": "2026-12-09", "slate": []}}
app.load_scored_slate = lambda **kw: None
app.save_scored_slate = lambda scored: None
app.assemble_card = lambda scored, **kw: {{"picks": [], "sizing": None}}
app.page_card()
"""
            at = AppTest.from_string(script, default_timeout=60).run()
            at.number_input(key="adj_amt").set_value(25.0)
            at.text_input(key="adj_reason").set_value("football win")
            at.number_input(key="set_bal_input").set_value(110.0)
            next(b for b in at.button if b.label == "Set balance").click()
            at.run()
            self.assertEqual([str(e.value) for e in at.exception], [])
            with open(account_path) as f:
                self.assertEqual(json.load(f)["balance"], 110.0)
            self.assertEqual(at.number_input(key="adj_amt").value, 25.0)
            self.assertEqual(at.text_input(key="adj_reason").value, "football win")
            self.assertEqual(at.number_input(key="set_bal_input").value, 110.0)

if __name__ == "__main__":
    unittest.main()
