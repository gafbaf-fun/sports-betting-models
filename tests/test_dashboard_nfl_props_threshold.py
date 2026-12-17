"""Tests for the "Bet if better than" threshold on the NFL props page.

Hermetic: stubbed scoring/assembly/logging, temp slate/tracker paths, no
network. Nothing here touches the real account, ledger, DBs, prefs, models,
or ``data/nfl_scored_props.json``.
"""
from datetime import datetime, timedelta, timezone
import math
import os
import tempfile
import unittest

from dashboard import nfl_views
from model import daily_bet_tracker

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FUTURE_ISO = (datetime.now(timezone.utc) + timedelta(days=9)).replace(microsecond=0).isoformat().replace("+00:00", "Z")

_ORIGINAL_VIEWS = {
    name: getattr(nfl_views, name)
    for name in ("score_nfl_props_slate", "save_nfl_scored_props",
                 "assemble_nfl_prop_card", "log_nfl_prop_bet",
                 "_score_nfl_props_live_cached", "_assemble_nfl_prop_card_cached",
                 "_get_scored_nfl_props_cached", "_get_scored_nfl_slate_cached")
}
_ORIGINAL_PATHS = (nfl_views.NFL_SCORED_PROPS_PATH, daily_bet_tracker.TRACKER_PATH)


def _restore_modules():
    for name, fn in _ORIGINAL_VIEWS.items():
        setattr(nfl_views, name, fn)
    nfl_views.NFL_SCORED_PROPS_PATH, daily_bet_tracker.TRACKER_PATH = _ORIGINAL_PATHS
    for name in ("_assemble_nfl_prop_card_cached", "_score_nfl_props_live_cached"):
        clear = getattr(getattr(nfl_views, name, None), "clear", None)
        if callable(clear):
            try:
                clear()
            except Exception:
                pass


def _row(**overrides):
    row = {
        "game_id": "2026_15_NYJ_BUF", "nfl_game_id": "2026_15_NYJ_BUF",
        "season": 2026, "week": 15, "commence_time": FUTURE_ISO,
        "matchup": "NYJ @ BUF", "player_name": "Josh Allen",
        "team": "BUF", "opponent": "NYJ", "prop_type": "Passing Yards",
        "line": 245.5, "display_line": "245.5", "is_alternate": False,
        "over_only": False, "side": "over",
        "selection": "Josh Allen Over 245.5 Passing Yards",
        "model_prob": 0.58, "p_over": 0.58, "p_under": 0.40, "p_push": 0.02,
        "fair_over_odds": -130, "fair_under_odds": 110, "odds": -115,
        "over_price": -115, "under_price": -115, "ev": 0.07,
        "over_ev": 0.07, "under_ev": -0.04,
        "min_profitable_over_odds": -130.0, "min_profitable_under_odds": 105.0,
        "pricing_mode": "ESTIMATED_MAIN_ODDS", "pricing_badge": "[EST -115]",
        "model_status": "INFORMATIONAL-ONLY", "is_informational": True,
        "odds_estimated": True, "injury_status": "Questionable",
        "bookmaker": "ESPN", "proj_mean": 252.3, "proj_median": 248.0,
    }
    row.update(overrides)
    return row


def _apptest():
    try:
        from streamlit.testing.v1 import AppTest
        return AppTest
    except Exception as exc:  # pragma: no cover
        raise unittest.SkipTest(f"AppTest unavailable: {exc}")


def _exceptions(at):
    return [str(e.value) for e in at.exception]


def _all_text(at):
    parts = []
    for attr in ("markdown", "warning", "info", "error", "success", "caption"):
        try:
            elements = getattr(at, attr, []) or []
        except Exception:
            elements = []
        for el in elements:
            parts.append(getattr(el, "value", "") or "")
    return "\n".join(parts)


def _by_prefix(elements, prefix):
    return next(el for el in elements if str(getattr(el, "key", "")).startswith(prefix))


def _odds_keys(at):
    return [el.key for el in at.number_input if str(el.key).startswith("nfl_prop_log_odds_")]


class TestThresholdHelpers(unittest.TestCase):
    def tearDown(self):
        _restore_modules()

    def test_over_and_under_sign_formatting(self):
        over = _row(side="over")
        under = _row(side="under", selection="Josh Allen Under 245.5 Passing Yards")
        self.assertEqual(nfl_views._prop_threshold_text(over), "bet if better than -130")
        self.assertEqual(nfl_views._prop_threshold_text(under), "bet if better than +105")
        self.assertEqual(
            nfl_views._prop_thresholds_text(over),
            "Over: bet if better than -130 · Under: bet if better than +105",
        )
        display_over = nfl_views.format_nfl_prop_row(over)
        display_under = nfl_views.format_nfl_prop_row(under)
        self.assertEqual(display_over["Bet If Better Than"], "bet if better than -130")
        self.assertEqual(display_under["Bet If Better Than"], "bet if better than +105")

    def test_missing_or_nonfinite_threshold_renders_nothing(self):
        for bad in (None, float("nan"), float("inf"), float("-inf"), "nan"):
            row = _row(min_profitable_over_odds=bad, min_profitable_under_odds=bad)
            self.assertIsNone(nfl_views._prop_threshold_odds(row, side="over"))
            self.assertEqual(nfl_views._prop_threshold_text(row), "")
            self.assertEqual(nfl_views._prop_thresholds_text(row), "")
            display = nfl_views.format_nfl_prop_row(row)
            self.assertEqual(display["Bet If Better Than"], "—")
            self.assertNotIn("nan", str(display).lower())
            self.assertNotIn("None", str(display))

    def test_partial_threshold_shows_only_present_side(self):
        row = _row(min_profitable_under_odds=None)
        self.assertEqual(
            nfl_views._prop_thresholds_text(row),
            "Over: bet if better than -130",
        )

    def test_beats_comparison_via_decimal_odds(self):
        cases = [
            # (entered, threshold, expected)
            (-120, -130, True),    # negative vs negative: -120 pays more
            (-140, -130, False),
            (-110, 100, False),    # positive threshold beats any negative
            (150, -200, True),     # any positive beats a negative threshold
            (110, 100, True),      # positive vs positive
            (100, 110, False),
            (-130, -130, True),    # equal counts as beats
            (100, 100, True),
            (-200, -200, True),
        ]
        for entered, threshold, expected in cases:
            with self.subTest(entered=entered, threshold=threshold):
                self.assertIs(nfl_views._prop_threshold_beats(entered, threshold), expected)

    def test_beats_invalid_inputs_return_none(self):
        self.assertIsNone(nfl_views._prop_threshold_beats(None, -130))
        self.assertIsNone(nfl_views._prop_threshold_beats(-120, None))
        self.assertIsNone(nfl_views._prop_threshold_beats(float("nan"), -130))
        self.assertIsNone(nfl_views._prop_threshold_beats(-120, float("inf")))
        self.assertIsNone(nfl_views._prop_threshold_beats(0, -130))
        self.assertIsNone(nfl_views._prop_threshold_beats(-50, -130))

    def test_check_text_wording(self):
        row = _row()
        self.assertEqual(
            nfl_views._prop_threshold_check_text(row, "over", -120),
            "✓ Beats the model's threshold (-130)",
        )
        self.assertEqual(
            nfl_views._prop_threshold_check_text(row, "over", -140),
            "✗ Worse than the model's threshold (-130): below the model's minimum-EV price",
        )
        self.assertEqual(
            nfl_views._prop_threshold_check_text(row, "under", 110),
            "✓ Beats the model's threshold (+105)",
        )
        self.assertEqual(nfl_views._prop_threshold_check_text(row, "over", None), "")
        self.assertEqual(
            nfl_views._prop_threshold_check_text(_row(min_profitable_over_odds=None), "over", -120),
            "",
        )

    def test_ladder_rows_carry_threshold(self):
        ladder = {"rungs": [
            _row(),
            _row(side="under", player_name="James Cook"),
        ]}
        rows = nfl_views.format_alt_line_ladder_rows(ladder)
        self.assertEqual(rows[0]["Bet If Better Than"], "bet if better than -130")
        self.assertEqual(rows[1]["Bet If Better Than"], "bet if better than +105")
        missing = nfl_views.format_alt_line_ladder_rows(
            {"rungs": [_row(min_profitable_over_odds=None)]}
        )
        self.assertEqual(missing[0]["Bet If Better Than"], "—")

    def test_ladder_same_side_rungs_use_own_threshold(self):
        ladder = {"rungs": [
            _row(line=225.5, min_profitable_over_odds=-180.0),
            _row(line=265.5, min_profitable_over_odds=120.0),
        ]}
        rows = nfl_views.format_alt_line_ladder_rows(ladder)
        self.assertEqual(rows[0]["Bet If Better Than"], "bet if better than -180")
        self.assertEqual(rows[1]["Bet If Better Than"], "bet if better than +120")

    def test_over_only_row_never_shows_under_threshold(self):
        for row in (
            _row(over_only=True, min_profitable_under_odds=-110.0),
            _row(prop_type="Anytime TD", over_only=False, min_profitable_under_odds=-110.0),
        ):
            self.assertEqual(
                nfl_views._prop_thresholds_text(row), "Over: bet if better than -130")
            self.assertIsNone(nfl_views._prop_threshold_odds(row, side="under"))
            self.assertEqual(nfl_views._prop_threshold_check_text(row, "under", -105), "")

    def test_even_money_and_long_prices(self):
        self.assertTrue(nfl_views._prop_threshold_beats(-100, 100))
        self.assertTrue(nfl_views._prop_threshold_beats(100, -100))
        self.assertEqual(
            nfl_views._prop_threshold_text(_row(min_profitable_over_odds=150000.0)),
            "bet if better than +150000")

    def test_verdict_tuple_matches_text(self):
        row = _row()
        self.assertEqual(nfl_views._prop_threshold_verdict(row, "over", -120)[0], True)
        self.assertEqual(nfl_views._prop_threshold_verdict(row, "over", -135)[0], False)
        self.assertEqual(nfl_views._prop_threshold_verdict(row, "over", None), (None, ""))


class TestThresholdPageDisplay(unittest.TestCase):
    def tearDown(self):
        _restore_modules()

    def test_best_props_cards_caption_and_by_game_table(self):
        AppTest = _apptest()
        with tempfile.TemporaryDirectory() as td:
            slate_path = os.path.join(td, "nfl_scored_props.json")
            tracker_path = os.path.join(td, "bet_tracker.json")
            with open(tracker_path, "w", encoding="utf-8") as handle:
                handle.write('{"bets": []}')
            over = _row()
            under = _row(
                side="under", player_name="James Cook", prop_type="Rushing Yards",
                line=65.5, display_line="65.5",
                selection="James Cook Under 65.5 Rushing Yards",
                min_profitable_over_odds=-150.0, min_profitable_under_odds=105.0,
            )
            card = {
                "sport": "nfl", "season": 2026, "week": 15, "source": "test-espn",
                "go_live_markets": {"Passing Yards": "INFORMATIONAL-ONLY"},
                "informational_only": True, "live_games_skipped": [],
                "actionable_picks": [], "priced_leans": [over, under],
                "fair_odds_shopping": [], "passed_over": [],
                "ladders": [{
                    "game_id": "2026_15_NYJ_BUF", "matchup": "NYJ @ BUF",
                    "commence_time": FUTURE_ISO, "player_name": "James Cook",
                    "team": "BUF", "opponent": "NYJ", "prop_type": "Rushing Yards",
                    "proj_mean": 60.0, "proj_median": 58.0,
                    "main_line": under, "rungs": [under],
                }],
            }
            script = f"""
import json, sys
sys.path.insert(0, {REPO!r})
import streamlit as st
st.cache_data.clear()
import dashboard.nfl_views as nfl_views
from model import daily_bet_tracker
daily_bet_tracker.TRACKER_PATH = {tracker_path!r}
nfl_views.NFL_SCORED_PROPS_PATH = {slate_path!r}
_CARD = {card!r}
nfl_views.score_nfl_props_slate = lambda **kw: {{"generated_at": "2026-12-10T18:00:00+00:00", "season": 2026, "week": 15, "source": "test-espn", "props": [], "slate": []}}
nfl_views.assemble_nfl_prop_card = lambda slate, **kw: _CARD
nfl_views.save_nfl_scored_props = lambda scored: None
nfl_views.log_nfl_prop_bet = lambda record, **kw: True
nfl_views.render_nfl_player_props_page(lambda info: None, lambda: 200.0)
"""
            at = AppTest.from_string(script, default_timeout=90).run()
            self.assertEqual(_exceptions(at), [])
            next(b for b in at.button if b.label == "Refresh props").click().run()
            self.assertEqual(_exceptions(at), [])
            text = _all_text(at)
            # Caption explaining the threshold.
            self.assertIn(
                "Bet if better than = the worst price at which the model still sees an edge",
                text,
            )
            self.assertIn("the bet clears the model's minimum EV", text)
            # Existing banner/est. EV labeling unchanged.
            self.assertIn("INFORMATIONAL-ONLY", text)
            self.assertIn("est. EV", text)
            # Best Props cards: chosen side's threshold with sign.
            self.assertIn("bet if better than -130", text)
            self.assertIn("bet if better than +105", text)
            # By Game main-line table: both sides' thresholds.
            table_texts = []
            for el in getattr(at, "dataframe", []) or []:
                try:
                    table_texts.append(el.value.to_string())
                except Exception:
                    pass
            joined = "\n".join(table_texts)
            self.assertIn("Bet If Better Than", joined)
            self.assertIn("-150", joined)
            self.assertIn("+105", joined)


class TestThresholdLogForm(unittest.TestCase):
    def tearDown(self):
        _restore_modules()

    def _run_form(self, td, row):
        AppTest = _apptest()
        tracker_path = os.path.join(td, "bet_tracker.json")
        with open(tracker_path, "w", encoding="utf-8") as handle:
            handle.write('{"bets": []}')
        script = f"""
import sys
sys.path.insert(0, {REPO!r})
import streamlit as st
st.cache_data.clear()
import dashboard.nfl_views as nfl_views
from model import daily_bet_tracker
daily_bet_tracker.TRACKER_PATH = {tracker_path!r}
nfl_views.log_nfl_prop_bet = lambda record, **kw: True
_ROW = {row!r}
if not st.session_state.get("_form_init_done"):
    st.session_state["nfl_prop_log_target"] = dict(_ROW)
    st.session_state["_form_init_done"] = True
nfl_views._flush_pending_prop_log_clear()
_target = st.session_state.get("nfl_prop_log_target")
if isinstance(_target, dict) and _target:
    nfl_views._render_nfl_prop_log_form(_target, 200.0)
"""
        at = AppTest.from_string(script, default_timeout=90).run()
        self.assertEqual(_exceptions(at), [])
        return at

    def test_immediate_check_and_per_side_keys(self):
        with tempfile.TemporaryDirectory() as td:
            at = self._run_form(td, _row())
            text = _all_text(at)
            # Header shows both sides; no verdict before odds are entered.
            self.assertIn("Over: bet if better than -130", text)
            self.assertIn("Under: bet if better than +105", text)
            self.assertNotIn("Beats the model's threshold", text)
            self.assertNotIn("Worse than the model's threshold", text)
            over_keys = _odds_keys(at)
            self.assertTrue(any(k.endswith("_over") for k in over_keys))

            # Better than threshold (-120 beats -130).
            _by_prefix(at.number_input, "nfl_prop_log_odds_").set_value(-120).run()
            self.assertEqual(_exceptions(at), [])
            self.assertIn("✓ Beats the model's threshold (-130)", _all_text(at))

            # Worse than threshold.
            _by_prefix(at.number_input, "nfl_prop_log_odds_").set_value(-140).run()
            self.assertEqual(_exceptions(at), [])
            text = _all_text(at)
            self.assertIn(
                "✗ Worse than the model's threshold (-130): below the model's minimum-EV price", text
            )
            self.assertNotIn("✓ Beats the model's threshold", text)

            # Flip side: odds widget key changes (per side), value does not carry.
            side_box = _by_prefix(at.selectbox, "nfl_prop_log_side_")
            side_box.set_value("under").run()
            self.assertEqual(_exceptions(at), [])
            under_keys = _odds_keys(at)
            self.assertTrue(any(k.endswith("_under") for k in under_keys))
            self.assertNotEqual(over_keys, under_keys)
            self.assertIsNone(_by_prefix(at.number_input, "nfl_prop_log_odds_").value)
            self.assertNotIn("Worse than the model's threshold", _all_text(at))

            # Under threshold is +105 (from the row), so +110 beats it.
            _by_prefix(at.number_input, "nfl_prop_log_odds_").set_value(110).run()
            self.assertEqual(_exceptions(at), [])
            self.assertIn("✓ Beats the model's threshold (+105)", _all_text(at))

    def test_widget_keys_differ_per_row(self):
        with tempfile.TemporaryDirectory() as td:
            at1 = self._run_form(td, _row())
            keys1 = _odds_keys(at1)
            at2 = self._run_form(
                td,
                _row(player_name="James Cook", prop_type="Rushing Yards",
                     line=65.5, display_line="65.5"),
            )
            keys2 = _odds_keys(at2)
            self.assertTrue(keys1 and keys2)
            self.assertTrue(set(keys1).isdisjoint(set(keys2)))


if __name__ == "__main__":
    unittest.main()
