"""Regression tests for the NFL Player Props reviewer items 1-11.

Hermetic: temp ledger/slate paths, stubbed scoring/logging, no network.
Nothing here touches the real account, ledger, DBs, prefs, or models.
"""
from datetime import datetime, timezone
import json
import os
import sqlite3
import tempfile
import unittest
from unittest.mock import patch

from streamlit.testing.v1 import AppTest

from dashboard import nfl_views
from model import ai_analyst, daily_bet_tracker
from model import daily_card
from tests.temp_database import TempDatabase
try:  # discover puts tests/ on sys.path; dotted invocation does not
    from test_dashboard_nfl_props_cache import (
        _all_text, _button, _by_prefix, _entries as _log_entries,
        _estimated_row as _estimated, _exceptions, _real_row as _real, _restore_modules,
    )
except ImportError:  # pragma: no cover
    from tests.test_dashboard_nfl_props_cache import (
        _all_text, _button, _by_prefix, _entries as _log_entries,
        _estimated_row as _estimated, _exceptions, _real_row as _real, _restore_modules,
    )

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def _fair(**overrides):
    return _estimated(
        player_name="James Cook", prop_type="Rushing Yards", line=65.5,
        display_line="65.5", selection="James Cook Over 65.5 Rushing Yards",
        model_prob=0.53, p_over=0.53, p_under=0.47, fair_over_odds=-106,
        odds=-106, ev=None, over_ev=None, under_ev=None,
        pricing_mode="FAIR_ODDS_ONLY", pricing_badge="[FAIR ODDS ONLY]",
        odds_estimated=True, injury_status=None,
        **overrides,
    )


def _fake_card():
    return {
        "sport": "nfl", "season": 2026, "week": 15, "source": "test-espn",
        "go_live_markets": {"Passing Yards": "INFORMATIONAL-ONLY"},
        "informational_only": True, "live_games_skipped": [],
        "actionable_picks": [], "priced_leans": [_estimated()],
        "fair_odds_shopping": [_fair()], "passed_over": [], "ladders": [],
    }


class TestLogFormDefaults(unittest.TestCase):
    def tearDown(self):
        _restore_modules()

    def _run(self, at_row, capture_path):
        script = f"""
import json, sys
sys.path.insert(0, {REPO!r})
import streamlit as st
st.cache_data.clear()
import dashboard.nfl_views as nfl_views
_ROW_A = {at_row!r}
def _log(record, **kwargs):
    with open({capture_path!r}, "a", encoding="utf-8") as handle:
        handle.write(json.dumps({{"fn": "log", "bankroll": kwargs.get("bankroll"),
            "odds": record.get("odds"), "bookmaker": record.get("bookmaker"),
            "stake": record.get("stake"), "side": record.get("side"),
            "odds_source": record.get("odds_source"),
            "odds_estimated": record.get("odds_estimated")}} ) + "\\n")
    return True
nfl_views.log_nfl_prop_bet = _log
if "nfl_prop_log_target" not in st.session_state:
    st.session_state["nfl_prop_log_target"] = dict(_ROW_A)
nfl_views._render_nfl_prop_log_form(st.session_state["nfl_prop_log_target"], 200.0)
"""
        return AppTest.from_string(script, default_timeout=90).run()

    def test_estimated_row_blank_odds_book_and_submit_blocked(self):
        with tempfile.TemporaryDirectory() as td:
            capture = os.path.join(td, "capture.json")
            at = self._run(_estimated(), capture)
            self.assertEqual(_exceptions(at), [])
            odds = _by_prefix(at.number_input, "nfl_prop_log_odds_")
            book = _by_prefix(at.text_input, "nfl_prop_log_book_")
            self.assertIsNone(odds.value)
            self.assertEqual(book.value, "")
            self.assertIn("Enter the odds you actually got", _all_text(at))
            _button(at, "Log prop bet").click().run()
            self.assertEqual(_exceptions(at), [])
            errors = "\n".join(getattr(e, "value", "") or "" for e in at.error)
            self.assertIn("Enter the odds you actually got", errors)
            self.assertEqual(_log_entries(capture), [])
            # Entering a real price with no book records bookmaker "Manual".
            _by_prefix(at.number_input, "nfl_prop_log_odds_").set_value(-125).run()
            _button(at, "Log prop bet").click().run()
            self.assertEqual(_exceptions(at), [])
            entries = _log_entries(capture)
            self.assertEqual(len(entries), 1)
            self.assertEqual(entries[0]["odds"], -125)
            self.assertEqual(entries[0]["bookmaker"], "Manual")
            self.assertEqual(entries[0]["odds_source"], "manual")
            self.assertFalse(entries[0]["odds_estimated"])

    def test_fair_only_row_blank_and_blocked(self):
        with tempfile.TemporaryDirectory() as td:
            capture = os.path.join(td, "capture.json")
            at = self._run(_fair(), capture)
            self.assertEqual(_exceptions(at), [])
            self.assertIsNone(_by_prefix(at.number_input, "nfl_prop_log_odds_").value)
            self.assertEqual(_by_prefix(at.text_input, "nfl_prop_log_book_").value, "")
            _button(at, "Log prop bet").click().run()
            self.assertEqual(_exceptions(at), [])
            self.assertIn("Enter the odds you actually got", _all_text(at))
            self.assertEqual(_log_entries(capture), [])

    def test_real_quote_row_prefilled_with_real_book(self):
        with tempfile.TemporaryDirectory() as td:
            capture = os.path.join(td, "capture.json")
            at = self._run(_real(), capture)
            self.assertEqual(_exceptions(at), [])
            self.assertEqual(_by_prefix(at.number_input, "nfl_prop_log_odds_").value, -120)
            # best_over_book, never the row's generic "ESPN" bookmaker.
            self.assertEqual(_by_prefix(at.text_input, "nfl_prop_log_book_").value, "DraftKings")
            _button(at, "Log prop bet").click().run()
            self.assertEqual(_exceptions(at), [])
            entries = _log_entries(capture)
            self.assertEqual(len(entries), 1)
            self.assertEqual(entries[0]["odds"], -120)
            self.assertEqual(entries[0]["bookmaker"], "DraftKings")

    def test_switching_targets_resets_fields(self):
        with tempfile.TemporaryDirectory() as td:
            capture = os.path.join(td, "capture.json")
            row_b = _real(
                player_name="James Cook", prop_type="Rushing Yards", line=65.5,
                display_line="65.5", side="under",
                selection="James Cook Under 65.5 Rushing Yards",
                odds=110, over_price=-130, under_price=110,
                best_over_price=-130, best_over_book="DraftKings",
                best_under_price=110, best_under_book="FanDuel",
            )
            at = self._run(_estimated(), capture)
            self.assertEqual(_exceptions(at), [])
            _by_prefix(at.number_input, "nfl_prop_log_stake_").set_value(33.0).run()
            _by_prefix(at.number_input, "nfl_prop_log_odds_").set_value(-140).run()
            _by_prefix(at.text_input, "nfl_prop_log_book_").set_value("BookA").run()
            self.assertEqual(_exceptions(at), [])
            at.session_state["nfl_prop_log_target"] = dict(row_b)
            at.run()
            self.assertEqual(_exceptions(at), [])
            self.assertEqual(_by_prefix(at.number_input, "nfl_prop_log_stake_").value, 10.0)
            self.assertEqual(_by_prefix(at.number_input, "nfl_prop_log_odds_").value, 110)
            self.assertEqual(_by_prefix(at.text_input, "nfl_prop_log_book_").value, "FanDuel")
            self.assertEqual(_by_prefix(at.selectbox, "nfl_prop_log_side_").value, "under")

    def test_side_flip_clears_odds_and_book(self):
        with tempfile.TemporaryDirectory() as td:
            capture = os.path.join(td, "capture.json")
            at = self._run(_real(), capture)
            self.assertEqual(_exceptions(at), [])
            _by_prefix(at.number_input, "nfl_prop_log_odds_").set_value(-135).run()
            _by_prefix(at.text_input, "nfl_prop_log_book_").set_value("CustomBook").run()
            _by_prefix(at.selectbox, "nfl_prop_log_side_").set_value("under").run()
            self.assertEqual(_exceptions(at), [])
            # New side's own real quote — never the over price/book typed above.
            self.assertEqual(_by_prefix(at.number_input, "nfl_prop_log_odds_").value, 105)
            self.assertEqual(_by_prefix(at.text_input, "nfl_prop_log_book_").value, "FanDuel")
            _button(at, "Log prop bet").click().run()
            entries = _log_entries(capture)
            self.assertEqual(len(entries), 1)
            self.assertEqual(entries[0]["side"], "under")
            self.assertEqual(entries[0]["odds"], 105)
            self.assertEqual(entries[0]["bookmaker"], "FanDuel")


class TestAnalystSavedOnly(TempDatabase, unittest.TestCase):
    def tearDown(self):
        _restore_modules()

    def test_analyst_page_never_scores_props_even_with_refresh_tick(self):
        with tempfile.TemporaryDirectory() as td:
            capture = os.path.join(td, "capture.json")
            slate_path = os.path.join(td, "nfl_scored_props.json")
            tracker_path = os.path.join(td, "bet_tracker.json")
            with open(tracker_path, "w", encoding="utf-8") as handle:
                json.dump({"bets": []}, handle)
            with open(slate_path, "w", encoding="utf-8") as handle:
                json.dump({
                    "generated_at": datetime.now(timezone.utc).isoformat(),
                    "season": 2026, "week": 15, "source": "saved-test", "props": [],
                }, handle)
            script = f"""
import json, sys
sys.path.insert(0, {REPO!r})
import streamlit as st
st.cache_data.clear()
st.session_state["card_refresh_tick"] = 9
import dashboard.nfl_views as nfl_views
import model.ai_analyst as ai
from model import daily_bet_tracker
daily_bet_tracker.TRACKER_PATH = {tracker_path!r}
nfl_views.NFL_SCORED_PROPS_PATH = {slate_path!r}
_CARD = {_fake_card()!r}
def _note(entry):
    with open({capture!r}, "a", encoding="utf-8") as handle:
        handle.write(json.dumps(entry) + "\\n")
def _score_props(**kwargs):
    _note({{"fn": "score_props"}})
    raise RuntimeError("network")
def _brief(*args, **kwargs):
    _note({{"fn": "brief", "prop_context": kwargs.get("player_prop_context") or ""}})
    return {{"text": "brief", "citations": []}}
ai.get_public_analyst_status = lambda: {{"configured": True, "label": "Test Analyst"}}
ai.get_analyst_status = lambda: {{"supports_search": False}}
ai.generate_slate_briefing = _brief
ai.scout_matchup = lambda *a, **k: {{"text": "scout", "citations": []}}
ai.ask_betting_analyst = lambda *a, **k: {{"text": "chat", "citations": [], "interaction_id": "x"}}
nfl_views._get_scored_nfl_slate_cached = lambda tick, use_saved=False: ({{"games": [], "candidates": [], "slate": [], "injuries": {{}}}}, "saved")
nfl_views.score_nfl_props_slate = _score_props
nfl_views.save_nfl_scored_props = lambda scored: _note({{"fn": "save_props"}})
nfl_views.assemble_nfl_prop_card = lambda slate, **kw: _CARD
nfl_views.render_nfl_ai_analyst_page(lambda c: "- src")
"""
            at = AppTest.from_string(script, default_timeout=90).run()
            self.assertEqual(_exceptions(at), [])
            _button(at, "Generate Slate Briefing").click().run()
            self.assertEqual(_exceptions(at), [])
            entries = _log_entries(capture)
            self.assertFalse(any(e.get("fn") in ("score_props", "save_props") for e in entries))
            brief = next(e for e in entries if e.get("fn") == "brief")
            self.assertIn("Josh Allen", brief["prop_context"])


class TestAssembleCaching(unittest.TestCase):
    def tearDown(self):
        _restore_modules()

    def test_assemble_called_once_across_reruns_with_same_inputs(self):
        with tempfile.TemporaryDirectory() as td:
            capture = os.path.join(td, "assemble.json")
            slate_path = os.path.join(td, "nfl_scored_props.json")
            tracker_path = os.path.join(td, "bet_tracker.json")
            with open(tracker_path, "w", encoding="utf-8") as handle:
                json.dump({"bets": []}, handle)
            with open(slate_path, "w", encoding="utf-8") as handle:
                json.dump({
                    "generated_at": datetime.now(timezone.utc).isoformat(),
                    "season": 2026, "week": 15, "source": "saved-test", "props": [],
                }, handle)
            script = f"""
import json, sys
sys.path.insert(0, {REPO!r})
import streamlit as st
if not st.session_state.get("_cache_cleared_once"):
    st.cache_data.clear()
    st.session_state["_cache_cleared_once"] = True
import dashboard.nfl_views as nfl_views
from model import daily_bet_tracker
daily_bet_tracker.TRACKER_PATH = {tracker_path!r}
nfl_views.NFL_SCORED_PROPS_PATH = {slate_path!r}
_CARD = {_fake_card()!r}
def _assemble(slate, **kwargs):
    with open({capture!r}, "a", encoding="utf-8") as handle:
        handle.write(json.dumps({{"fn": "assemble", "bankroll": kwargs.get("bankroll")}}) + "\\n")
    return _CARD
def _score(**kwargs):
    with open({capture!r}, "a", encoding="utf-8") as handle:
        handle.write(json.dumps({{"fn": "score"}}) + "\\n")
    return {{"generated_at": "2026-12-10T18:00:00+00:00", "season": 2026, "week": 15, "props": []}}
nfl_views.assemble_nfl_prop_card = _assemble
nfl_views.score_nfl_props_slate = _score
nfl_views.save_nfl_scored_props = lambda scored: None
nfl_views.render_nfl_player_props_page(lambda info: None, lambda: 200.0)
"""
            at = AppTest.from_string(script, default_timeout=90).run()
            self.assertEqual(_exceptions(at), [])
            self.assertIn("Josh Allen", _all_text(at))
            at.checkbox(key="nfl_props_hide_questionable").set_value(True).run()
            self.assertEqual(_exceptions(at), [])
            at.slider(key="nfl_props_min_ev_pct").set_value(5).run()
            self.assertEqual(_exceptions(at), [])
            entries = _log_entries(capture)
            self.assertEqual(len([e for e in entries if e.get("fn") == "assemble"]), 1)
            self.assertFalse(any(e.get("fn") == "score" for e in entries))


class TestEvPillAndSanitize(unittest.TestCase):
    def test_ev_pill_styles(self):
        est = nfl_views._prop_ev_pill(_estimated(ev=0.07, over_ev=0.07))
        self.assertIn("gd-pill info", est)
        self.assertIn("est. EV +7.0%", est)

        fair = nfl_views._prop_ev_pill(_fair())
        self.assertIn("gd-pill info", fair)
        self.assertIn("EV —", fair)
        self.assertNotIn("gd-pill neg", fair)

        live_pos = nfl_views._prop_ev_pill(_real(ev=0.07, over_ev=0.07))
        self.assertIn("gd-pill ev", live_pos)
        self.assertIn("EV +7.0%", live_pos)
        self.assertNotIn("est. EV", live_pos)

        live_neg = nfl_views._prop_ev_pill(_real(ev=-0.03, over_ev=-0.03))
        self.assertIn("gd-pill neg", live_neg)

        info_no_ev = nfl_views._prop_ev_pill(_estimated(ev=None, over_ev=None, under_ev=None))
        self.assertIn("gd-pill info", info_no_ev)
        self.assertIn("EV —", info_no_ev)

    def test_note_injury_is_healthy(self):
        self.assertIsNone(nfl_views._prop_injury_status({"injury_status": "Note"}))
        self.assertIsNone(nfl_views._prop_injury_status({"injury_status": "NOTE"}))
        self.assertNotIn("Note", nfl_views.nfl_prop_badges(_estimated(injury_status="Note")))
        # Questionable still surfaces.
        self.assertEqual(
            nfl_views._prop_injury_status({"injury_status": "Questionable"}), "Questionable",
        )

    def test_nan_display_values_sanitized(self):
        nan = float("nan")
        row = _estimated(
            injury_status=nan, display_line=nan, matchup=nan,
            team=nan, opponent=nan,
        )
        display = nfl_views.format_nfl_prop_row(row)
        self.assertNotIn("nan", display["Badges"].lower())
        self.assertNotIn("nan", display["Team vs Opp"].lower())
        self.assertEqual(display["Line"], "245.5")  # falls back to numeric line
        self.assertIsNone(nfl_views._prop_injury_status(row))
        row2 = _estimated(display_line="nan", injury_status="nan")
        display2 = nfl_views.format_nfl_prop_row(row2)
        self.assertEqual(display2["Line"], "245.5")
        self.assertNotIn("nan", display2["Badges"].lower())
        self.assertEqual(nfl_views._prop_matchup_label({"matchup": nan}), "")


class TestJunkLedger(unittest.TestCase):
    def test_settle_pending_skips_unhashable_bet_id(self):
        with tempfile.TemporaryDirectory() as td:
            path = os.path.join(td, "bet_tracker.json")
            ledger = {"bets": [
                {"bet_id": ["unhashable"], "sport": "nfl", "bet_type": "moneyline",
                 "status": "PENDING", "stake": 5},
                {"bet_id": {"a": 1}, "sport": "nfl", "bet_type": "moneyline",
                 "status": "PENDING", "stake": 5},
                {"bet_id": "parlay1", "sport": "nba", "bet_type": "parlay",
                 "status": "PENDING", "legs": [["unhashable-leg"]]},
            ]}
            with open(path, "w", encoding="utf-8") as handle:
                json.dump(ledger, handle)
            conn = sqlite3.connect(":memory:")
            try:
                summary = daily_card.settle_pending_bets(
                    conn=conn, ledger_path=path, verbose=False,
                )
            finally:
                conn.close()
            self.assertEqual(summary["settled"], 0)
            self.assertIsNone(
                daily_card.grade_parlay({"legs": [["x"]], "bet_type": "parlay"}, {})
            )

    def test_record_closing_odds_missing_odds_returns_false(self):
        with tempfile.TemporaryDirectory() as td:
            path = os.path.join(td, "bet_tracker.json")
            ledger = {"bets": [
                {"bet_id": "b1", "sport": "nba", "bet_type": "moneyline",
                 "stake": 10, "status": "PENDING"},  # no odds / decimal_odds
            ]}
            with open(path, "w", encoding="utf-8") as handle:
                json.dump(ledger, handle)
            with open(path, encoding="utf-8") as handle:
                before = handle.read()
            with patch.object(daily_bet_tracker, "TRACKER_PATH", path):
                self.assertFalse(
                    daily_bet_tracker.record_closing_odds("b1", -110, sync_sqlite=False)
                )
            with open(path, encoding="utf-8") as handle:
                self.assertEqual(handle.read(), before)


class TestAiContextRules(unittest.TestCase):
    def test_build_context_empty_when_no_rows_survive(self):
        self.assertEqual(ai_analyst.build_nfl_prop_context([]), "")
        self.assertEqual(ai_analyst.build_nfl_prop_context({}), "")
        self.assertEqual(ai_analyst.build_nfl_prop_context({"priced_leans": []}), "")
        self.assertEqual(ai_analyst.build_nfl_prop_context([_estimated()], limit=0), "")

    def test_nba_briefing_ignores_prop_context(self):
        fake = {"text": "ok", "citations": [], "interaction_id": "x"}
        with patch.object(ai_analyst, "_run_public_interaction", return_value=fake) as run:
            ai_analyst.generate_slate_briefing(
                [], [], use_google_search=False, sport="nba",
                player_prop_context=[_estimated()],
            )
        self.assertNotIn("Josh Allen", run.call_args_list[0].args[0])


if __name__ == "__main__":
    unittest.main()
