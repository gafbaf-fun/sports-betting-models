"""Tests for blended-probability review of NBA player props on the dashboard.

Hermetic: pure helper tests plus an AppTest run of ``page_player_props`` with
stubbed data and predictions. No network, no real data or ledger access.
"""
import os
import tempfile
import unittest

from dashboard.player_props import (
    BLEND_WEIGHT,
    MAX_DISAGREEMENT,
    apply_pricing,
    assess_prop,
    blend_probability,
    fair_probabilities,
)

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


class FairAndBlendTests(unittest.TestCase):
    def test_novig_probabilities_remove_the_vig(self):
        fair = fair_probabilities(-110, -110)
        self.assertAlmostEqual(fair["over"], 0.5)
        self.assertAlmostEqual(fair["under"], 0.5)
        self.assertAlmostEqual(fair["overround"], 2 * (110 / 210) - 1)

    def test_novig_handles_asymmetric_prices(self):
        fair = fair_probabilities(-150, 130)
        over_imp = 150 / 250
        under_imp = 100 / 230
        self.assertAlmostEqual(fair["over"], over_imp / (over_imp + under_imp))
        self.assertAlmostEqual(fair["under"], under_imp / (over_imp + under_imp))
        self.assertAlmostEqual(fair["over"] + fair["under"], 1.0)

    def test_missing_or_invalid_prices_have_no_fair_probability(self):
        for over, under in ((None, -110), (-110, None), (0, -110), (None, None),
                            (float("nan"), -110), ("bad", -110)):
            self.assertIsNone(fair_probabilities(over, under), (over, under))

    def test_blend_is_halfway_between_raw_and_novig(self):
        self.assertEqual(BLEND_WEIGHT, 0.5)
        self.assertAlmostEqual(blend_probability(0.70, 0.50), 0.60)
        # Without a fair probability the raw value is kept for display only.
        self.assertAlmostEqual(blend_probability(0.70, None), 0.70)
        self.assertIsNone(blend_probability(None, 0.50))


class AssessPropTests(unittest.TestCase):
    def test_clean_prop_blends_before_ev(self):
        out = assess_prop(0.68, 0.32, -110, -110)
        self.assertFalse(out["needs_review"])
        self.assertFalse(out["fair_prices_missing"])
        self.assertEqual(out["review_reasons"], [])
        self.assertAlmostEqual(out["over_raw_prob"], 0.68)
        self.assertAlmostEqual(out["under_raw_prob"], 0.32)
        self.assertAlmostEqual(out["over_novig_prob"], 0.50)
        self.assertAlmostEqual(out["under_novig_prob"], 0.50)
        self.assertAlmostEqual(out["over_prob"], 0.59)
        self.assertAlmostEqual(out["under_prob"], 0.41)
        decimal = 1 + 100 / 110
        self.assertAlmostEqual(out["over_ev"], 0.59 * decimal - 1)
        self.assertAlmostEqual(out["under_ev"], 0.41 * decimal - 1)
        self.assertAlmostEqual(out["best_ev"], 0.59 * decimal - 1)
        self.assertEqual(out["best_side"], "over")
        self.assertEqual(out["recommendation"], "OVER")
        self.assertAlmostEqual(out["edge"], 0.59 - 110 / 210)
        self.assertAlmostEqual(out["disagreement_pp"], 18.0)

    def test_raw_ev_is_not_used(self):
        # Raw 62% would be strongly +EV at -110, but the blended 56% is only
        # slightly +EV; the reported EV must come from the blend.
        out = assess_prop(0.62, 0.38, -110, -110)
        self.assertAlmostEqual(out["over_prob"], 0.56)
        decimal = 1 + 100 / 110
        self.assertAlmostEqual(out["over_ev"], 0.56 * decimal - 1)
        self.assertLess(out["over_ev"], 0.62 * decimal - 1)

    def test_disagreement_at_or_above_20_points_is_flagged(self):
        self.assertEqual(MAX_DISAGREEMENT, 0.20)
        boundary = assess_prop(0.70, 0.30, -110, -110)
        self.assertTrue(boundary["needs_review"])
        self.assertAlmostEqual(boundary["disagreement_pp"], 20.0)
        self.assertIn("model/market disagreement", boundary["uncertainty"])
        self.assertIn("raw model 70.0% vs no-vig market 50.0%", boundary["uncertainty"])
        self.assertIn("20.0 pts apart", boundary["uncertainty"])

        beyond = assess_prop(0.75, 0.25, -110, -110)
        self.assertTrue(beyond["needs_review"])
        self.assertIn("25.0 pts apart", beyond["review_reasons"][0])

        under_side = assess_prop(0.50, 0.30, -110, -110)
        self.assertTrue(under_side["needs_review"])
        self.assertIn("on the under", under_side["review_reasons"][0])

    def test_disagreement_below_20_points_is_not_flagged(self):
        under = assess_prop(0.69, 0.31, -110, -110)
        self.assertFalse(under["needs_review"])
        self.assertAlmostEqual(under["disagreement_pp"], 19.0)

    def test_missing_fair_price_is_flagged_and_unrecommended(self):
        for over, under in ((-110, None), (None, -110), (None, None)):
            out = assess_prop(0.60, 0.40, over, under)
            self.assertTrue(out["needs_review"], (over, under))
            self.assertTrue(out["fair_prices_missing"])
            self.assertTrue(out["review_reasons"])
            self.assertIn("missing fair no-vig price", out["uncertainty"])
        under_missing = assess_prop(0.60, 0.40, -110, None)
        self.assertIn("under side", under_missing["uncertainty"])
        self.assertIsNone(under_missing["under_novig_prob"])
        self.assertIsNone(under_missing["under_ev"])
        # The blend falls back to raw for display, but the line stays reviewed.
        self.assertAlmostEqual(under_missing["over_prob"], 0.60)

    def test_no_prices_gives_pass_and_zero_best_ev(self):
        out = assess_prop(0.60, 0.40, None, None)
        self.assertEqual(out["recommendation"], "PASS")
        self.assertEqual(out["best_ev"], 0.0)
        self.assertIsNone(out["best_side"])
        self.assertIsNone(out["over_ev"])
        self.assertIsNone(out["under_ev"])
        self.assertTrue(out["needs_review"])

    def test_missing_raw_probability_is_reviewed(self):
        out = assess_prop(None, 0.40, -110, -110)
        self.assertTrue(out["needs_review"])
        self.assertIn("missing raw model probability for the over side", out["uncertainty"])
        self.assertEqual(out["recommendation"], "PASS")


class ApplyPricingTests(unittest.TestCase):
    def test_preserves_raw_predictor_fields_and_installs_blended_fields(self):
        prediction = {
            "over_prob": 0.68,
            "under_prob": 0.32,
            "over_market_prob": 110 / 210,
            "under_market_prob": 110 / 210,
            "over_ev": 0.25,
            "under_ev": -0.30,
            "best_ev": 0.25,
            "recommendation": "OVER",
            "predicted_value": 22.1,
        }
        priced = apply_pricing(prediction, -110, -110)
        self.assertAlmostEqual(priced["over_raw_prob"], 0.68)
        self.assertAlmostEqual(priced["under_raw_prob"], 0.32)
        self.assertAlmostEqual(priced["over_prob"], 0.59)
        self.assertAlmostEqual(priced["under_prob"], 0.41)
        self.assertAlmostEqual(priced["over_market_prob"], 110 / 210)
        self.assertFalse(priced["needs_review"])
        self.assertEqual(priced["predicted_value"], 22.1)
        # Original prediction dict is not mutated.
        self.assertAlmostEqual(prediction["over_prob"], 0.68)
        self.assertAlmostEqual(prediction["over_ev"], 0.25)

    def test_flags_missing_prices(self):
        priced = apply_pricing({"over_prob": 0.60, "under_prob": 0.40}, None, -110)
        self.assertTrue(priced["needs_review"])
        self.assertIn("missing fair no-vig price", priced["uncertainty"])


def _fake_prediction(line, over, under, over_price, under_price):
    return {
        "player_name": "stub", "prop_type": "Points", "line": line,
        "predicted_value": line + 1.5, "base_avg": line + 1.0,
        "opp_adjustment": 1.0, "opp_def_rating": 110.0, "opp_pace": 100.0,
        "std_dev": 3.0, "over_prob": over, "under_prob": under,
        "over_odds": over_price, "under_odds": under_price,
        "over_market_prob": 0.5, "under_market_prob": 0.5,
        "over_ev": 0.0, "under_ev": 0.0, "recommendation": "PASS",
        "best_ev": 0.0, "best_odds": over_price, "edge": 0.0,
        "is_even_line": True, "alternates_note": "",
        "method": "stub",
    }


def _all_text(at):
    parts = []
    for attr in ("markdown", "caption", "info", "warning", "error", "success"):
        for el in getattr(at, attr, []) or []:
            parts.append(str(getattr(el, "value", "") or ""))
    for ex in getattr(at, "expander", []) or []:
        parts.append(str(getattr(ex, "label", "") or ""))
    return "\n".join(parts)


def _run_props_page(AppTest, script_path):
    from unittest.mock import patch
    import dashboard.app as app
    import model.predictor as predictor
    # Streamlit uses the process module cache. Restore every stub after the run.
    with patch("model.nba_opportunities.archive_slate"), patch.multiple(app, **{key: getattr(app, key) for key in (
            "_get_active_sport", "has_tipped_off", "load_slate_injuries",
            "get_player_injury_status", "load_player_props_data")}), \
         patch.multiple(predictor, PlayerStatPredictor=predictor.PlayerStatPredictor,
                        predict_player_prop=predictor.predict_player_prop):
        return AppTest.from_file(script_path, default_timeout=90).run()


class PlayerPropsPageBlendTests(unittest.TestCase):
    """AppTest: the +EV list follows the blend and review policy."""

    def test_page_blends_prices_and_excludes_reviewed_lines(self):
        try:
            from streamlit.testing.v1 import AppTest
        except Exception as e:  # pragma: no cover
            self.skipTest(f"AppTest unavailable: {e}")

        stub_prediction = repr(_fake_prediction(20.5, 0.60, 0.40, -110, -110))
        with tempfile.TemporaryDirectory() as td:
            script_path = os.path.join(td, "props_script.py")
            script = f"""
import sys
sys.path.insert(0, {REPO!r})

import pandas as pd
import dashboard.app as app
import model.predictor as predictor_mod

app._get_active_sport = lambda: "nba"
app.has_tipped_off = lambda _t: False
app.load_slate_injuries = lambda: {{}}
app.get_player_injury_status = lambda *a, **k: None

PROPS = pd.DataFrame([
    {{
        "game_id": "g1", "player_name": "Clean Player", "team": "AAA", "prop_type": "Points",
        "line": 20.5, "over_price": -110, "under_price": -110,
        "commence_time": "2026-12-16T00:00:00Z", "home_team": "AAA", "away_team": "BBB",
        "alternates": [
            {{"line": 21.5, "over_price": -110, "under_price": -110}},
            {{"line": 24.5, "over_price": -110, "under_price": -110}},
        ],
    }},
    {{
        "game_id": "g1", "player_name": "Disagreement Player", "team": "AAA", "prop_type": "Points",
        "line": 25.5, "over_price": -110, "under_price": -110,
        "commence_time": "2026-12-16T00:00:00Z", "home_team": "AAA", "away_team": "BBB",
        "alternates": [],
    }},
    {{
        "game_id": "g1", "player_name": "Missing Price Player", "team": "AAA", "prop_type": "Points",
        "line": 18.5, "over_price": -110, "under_price": None,
        "commence_time": "2026-12-16T00:00:00Z", "home_team": "AAA", "away_team": "BBB",
        "alternates": [],
    }},
])
app.load_player_props_data = lambda: (PROPS, pd.DataFrame(), pd.DataFrame(), "ESPN Free")

class StubPredictor:
    def load_player_stats(self, df):
        pass

predictor_mod.PlayerStatPredictor = StubPredictor

PREDS = {{
    ("Clean Player", 20.5): (0.68, 0.32, -110, -110),
    ("Clean Player", 21.5): (0.69, 0.31, -110, -110),
    ("Clean Player", 24.5): (0.80, 0.20, -110, -110),
    ("Disagreement Player", 25.5): (0.75, 0.25, -110, -110),
    ("Missing Price Player", 18.5): (0.60, 0.40, -110, None),
}}

def fake_predict(player_name=None, prop_type=None, line=None, **kwargs):
    key = (player_name, float(line))
    if key not in PREDS:
        return None
    over, under, op, up = PREDS[key]
    return {stub_prediction} | {{
        "player_name": player_name, "prop_type": prop_type, "line": line,
        "over_prob": over, "under_prob": under,
        "over_odds": op, "under_odds": up,
        "best_odds": op if over >= under else up,
    }}

predictor_mod.predict_player_prop = fake_predict

app.page_player_props()
"""
            with open(script_path, "w", encoding="utf-8") as handle:
                handle.write(script)
            at = _run_props_page(AppTest, script_path)
            self.assertEqual([str(e.value) for e in at.exception], [])
            text = _all_text(at)

            # Clean line shows the 50/50 blend as Estimate and keeps raw/no-vig visible.
            self.assertIn("#1 Clean Player", text)
            self.assertIn("Estimate: 59.0% (raw 68.0% · no-vig 50.0%)", text)
            self.assertIn("EV: $+0.13", text)

            # Clean alternate (19 pt gap) is recommended with its blended estimate.
            self.assertIn("📈 **+EV Alt:** OVER 21.5 @ -110 | Estimate: 59.5%", text)
            self.assertIn("raw 69.0% · no-vig 50.0%", text)

            # Disagreed and unpriced lines are excluded from the +EV cards...
            self.assertNotIn("#2 Disagreement Player", text)
            self.assertNotIn("#3 Missing Price Player", text)
            self.assertNotIn("📈 **+EV Alt:** OVER 24.5", text)

            # ...and surfaced with their review reasons.
            self.assertIn("Needs review — excluded from +EV (3 line(s))", text)
            self.assertIn("model/market disagreement", text)
            self.assertIn("raw model 75.0% vs no-vig market 50.0%", text)
            self.assertIn("25.0 pts apart", text)
            self.assertIn("missing fair no-vig price for the under side", text)
            self.assertIn("Alt 24.5: model/market disagreement: raw model 80.0% vs no-vig market 50.0%", text)
            self.assertIn("3 line(s) held for review are not counted above.", text)

    def test_reviewed_main_keeps_clean_alternate_visible_and_unaddable(self):
        try:
            from streamlit.testing.v1 import AppTest
        except Exception as e:  # pragma: no cover
            self.skipTest(f"AppTest unavailable: {e}")

        with tempfile.TemporaryDirectory() as td:
            script_path = os.path.join(td, "reviewed_main_script.py")
            script = f"""
import sys
sys.path.insert(0, {REPO!r})

import pandas as pd
import dashboard.app as app
import model.predictor as predictor_mod

app._get_active_sport = lambda: "nba"
app.has_tipped_off = lambda _t: False
app.load_slate_injuries = lambda: {{}}
app.get_player_injury_status = lambda *a, **k: None

PROPS = pd.DataFrame([
    {{
        "game_id": "g1", "player_name": "Split Player", "team": "AAA", "prop_type": "Points",
        "line": 20.5, "over_price": -110, "under_price": -110,
        "commence_time": "2026-12-16T00:00:00Z", "home_team": "AAA", "away_team": "BBB",
        "alternates": [
            {{"line": 22.5, "over_price": -110, "under_price": -110}},
        ],
    }},
])
app.load_player_props_data = lambda: (PROPS, pd.DataFrame(), pd.DataFrame(), "ESPN Free")

class StubPredictor:
    def load_player_stats(self, df):
        pass

predictor_mod.PlayerStatPredictor = StubPredictor

PREDS = {{
    ("Split Player", 20.5): (0.75, 0.25),
    ("Split Player", 22.5): (0.69, 0.31),
}}

def fake_predict(player_name=None, prop_type=None, line=None, **kwargs):
    key = (player_name, float(line))
    if key not in PREDS:
        return None
    over, under = PREDS[key]
    return {{
        "player_name": player_name, "prop_type": prop_type, "line": line,
        "predicted_value": float(line) + 1.5, "over_prob": over, "under_prob": under,
        "over_odds": -110, "under_odds": -110, "over_market_prob": 110 / 210,
        "under_market_prob": 110 / 210, "over_ev": 0.0, "under_ev": 0.0,
        "recommendation": "PASS", "best_ev": 0.0, "best_odds": -110, "edge": 0.0,
        "method": "stub",
    }}

predictor_mod.predict_player_prop = fake_predict

app.page_player_props()
"""
            with open(script_path, "w", encoding="utf-8") as handle:
                handle.write(script)
            at = _run_props_page(AppTest, script_path)
            self.assertEqual([str(e.value) for e in at.exception], [])
            text = _all_text(at)

            # The reviewed main stays visible in the +EV card, but only its clean
            # alternate is recommended.
            self.assertIn("#1 Split Player", text)
            self.assertIn("main held for review", text)
            self.assertIn("Main line held for review (never recommended)", text)
            self.assertIn("📈 **+EV Alt:** OVER 22.5 @ -110 | Estimate: 59.5%", text)
            self.assertNotIn("⬅️", text)
            # No Add button for a reviewed main line.
            self.assertNotIn("➕ Add to My Bets", [str(b.label) for b in at.button])

    def test_pass_main_with_ev_alternate_has_no_add_button(self):
        try:
            from streamlit.testing.v1 import AppTest
        except Exception as e:  # pragma: no cover
            self.skipTest(f"AppTest unavailable: {e}")

        with tempfile.TemporaryDirectory() as td:
            script_path = os.path.join(td, "pass_main_script.py")
            script = f"""
import sys
sys.path.insert(0, {REPO!r})

import pandas as pd
import dashboard.app as app
import model.predictor as predictor_mod

app._get_active_sport = lambda: "nba"
app.has_tipped_off = lambda _t: False
app.load_slate_injuries = lambda: {{}}
app.get_player_injury_status = lambda *a, **k: None

PROPS = pd.DataFrame([
    {{
        "game_id": "g1", "player_name": "Pass Main Player", "team": "AAA", "prop_type": "Points",
        "line": 20.5, "over_price": -110, "under_price": -110,
        "commence_time": "2026-12-16T00:00:00Z", "home_team": "AAA", "away_team": "BBB",
        "alternates": [
            {{"line": 22.5, "over_price": -110, "under_price": -110}},
        ],
    }},
])
app.load_player_props_data = lambda: (PROPS, pd.DataFrame(), pd.DataFrame(), "ESPN Free")

class StubPredictor:
    def load_player_stats(self, df):
        pass

predictor_mod.PlayerStatPredictor = StubPredictor

PREDS = {{
    ("Pass Main Player", 20.5): (0.50, 0.50),
    ("Pass Main Player", 22.5): (0.69, 0.31),
}}

def fake_predict(player_name=None, prop_type=None, line=None, **kwargs):
    key = (player_name, float(line))
    if key not in PREDS:
        return None
    over, under = PREDS[key]
    return {{
        "player_name": player_name, "prop_type": prop_type, "line": line,
        "predicted_value": float(line) + 1.5, "over_prob": over, "under_prob": under,
        "over_odds": -110, "under_odds": -110, "over_market_prob": 110 / 210,
        "under_market_prob": 110 / 210, "over_ev": 0.0, "under_ev": 0.0,
        "recommendation": "PASS", "best_ev": 0.0, "best_odds": -110, "edge": 0.0,
        "method": "stub",
    }}

predictor_mod.predict_player_prop = fake_predict

app.page_player_props()
"""
            with open(script_path, "w", encoding="utf-8") as handle:
                handle.write(script)
            at = _run_props_page(AppTest, script_path)
            self.assertEqual([str(e.value) for e in at.exception], [])
            text = _all_text(at)

            # Card is admitted for its clean +EV alternate, but the PASS main line
            # must not offer an Add button that would log prediction='pass'.
            self.assertIn("#1 Pass Main Player", text)
            self.assertIn("📈 **+EV Alt:** OVER 22.5 @ -110 | Estimate: 59.5%", text)
            self.assertNotIn("➕ Add to My Bets", [str(b.label) for b in at.button])


if __name__ == "__main__":
    unittest.main()
