"""Tests for Sonnet recheck fixes 1,3,4 (fallback minutes + clean-EV ranking)."""

import os
import sys
import unittest
from unittest import mock

import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from model import predictor


class TestPredictorFallbackMinutes(unittest.TestCase):
    def _predict(self, player_row, **kwargs):
        df = pd.DataFrame([player_row])
        defaults = dict(
            player_name=player_row.get("player_name", "Test Player"),
            prop_type="Points",
            line=24.5,
            over_odds=-110,
            under_odds=-110,
            player_stats_df=df,
        )
        defaults.update(kwargs)
        with mock.patch.object(predictor, "_get_trained_player_model", return_value=None), \
             mock.patch.object(predictor, "_get_live_feature_context", return_value=None):
            return predictor.predict_player_prop(**defaults)

    def test_fallback_populates_season_min_from_clock_string_and_preserves_return_signal(self):
        res = self._predict({
            "player_name": "Test Player",
            "pts": 20.0,
            "std_pts": 5.0,
            "min": "32:15",  # identical clock-string handling as daily_card
            "returning_from_absence": True,
        })
        self.assertIsNotNone(res)
        self.assertEqual(res["method"], "season_avg_fallback")
        self.assertAlmostEqual(res["season_min"], 32.25, places=4)
        self.assertIs(res["returning_from_absence"], True)
        # projection key exists (missing projection) so minutes review can hold when no fallback exists
        self.assertIn("predicted_minutes", res)
        self.assertIsNone(res["predicted_minutes"])

    def test_fallback_missing_minutes_stays_missing_safely(self):
        res = self._predict({
            "player_name": "No Minutes",
            "pts": 20.0,
            "std_pts": 5.0,
            # no min/minutes fields
        })
        self.assertIsNotNone(res)
        self.assertIsNone(res["season_min"])
        self.assertIsNone(res["returning_from_absence"])
        self.assertIn("predicted_minutes", res)
        self.assertIsNone(res["predicted_minutes"])

    def test_fallback_handles_garbage_minutes_safely(self):
        res = self._predict({
            "player_name": "Bad Minutes",
            "pts": 20.0,
            "std_pts": 5.0,
            "min": "not-a-time",
            "returning_from_absence": 0,
        })
        self.assertIsNotNone(res)
        self.assertIsNone(res["season_min"])
        # signal was known (explicit 0) and preserved
        self.assertIs(res["returning_from_absence"], False)

    def test_dashboard_apply_pricing_uses_fallback_minutes_for_main_and_alt(self):
        # Make fallback/alt predictions usable by dashboard player_props.apply_pricing.
        from dashboard.player_props import apply_pricing

        player_row = {
            "player_name": "Alt Player",
            "pts": 20.0,
            "std_pts": 5.0,
            "min": "18:00",  # below playable floor -> hold
        }
        main = self._predict(player_row, line=24.5)
        alt = self._predict(player_row, line=19.5)

        for pred in (main, alt):
            priced = apply_pricing(pred, -110, -110)
            self.assertTrue(priced["needs_review"])
            self.assertAlmostEqual(priced["season_min"], 18.0, places=4)
            reasons = " ".join(priced.get("review_reasons") or [])
            self.assertIn("minutes", reasons.lower())


class TestPlayerPropsRankingAndViewAll(unittest.TestCase):
    def _load_clean_ranking_ev(self):
        # Extract the helper defined inside page_player_props without importing streamlit UI.
        path = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "dashboard", "app.py")
        src = open(path).read()
        start = src.index("def _clean_ranking_ev(prop_row):")
        # take until the sort line
        end = src.index("prop_predictions.sort(key=_clean_ranking_ev, reverse=True)", start)
        snippet = src[start:end]
        ns = {"safe_float": lambda v: float(v) if v is not None else 0.0}
        exec(snippet, ns)
        return ns["_clean_ranking_ev"]

    def test_rank_by_highest_clean_ev_only_held_main_never_affects_ranking(self):
        fn = self._load_clean_ranking_ev()

        held_main_high_ev = {
            "needs_review": True,
            "best_ev": 9.99,  # must NEVER affect ranking
            "ev_alternates": [{"best_ev": 0.12}],
        }
        clean_main = {
            "needs_review": False,
            "best_ev": 0.20,
            "ev_alternates": [{"best_ev": 0.50}],
        }
        no_clean = {
            "needs_review": True,
            "best_ev": 5.0,
            "ev_alternates": [],
        }

        self.assertAlmostEqual(fn(held_main_high_ev), 0.12, places=6)
        self.assertAlmostEqual(fn(clean_main), 0.50, places=6)  # highest clean EV (alt) wins
        self.assertAlmostEqual(fn(no_clean), 0.0, places=6)

        rows = [no_clean, held_main_high_ev, clean_main]
        rows.sort(key=fn, reverse=True)
        self.assertIs(rows[0], clean_main)
        self.assertIs(rows[1], held_main_high_ev)
        self.assertIs(rows[2], no_clean)

    def test_view_all_shows_pass_on_held_main(self):
        path = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "dashboard", "app.py")
        src = open(path).read()
        # held main must render as PASS, not the raw recommendation
        self.assertIn('rec_label = "PASS" if p.get("needs_review") else p.get("recommendation", "PASS")', src)
        self.assertIn("Rec: **{rec_label}**", src)


if __name__ == "__main__":
    unittest.main()
