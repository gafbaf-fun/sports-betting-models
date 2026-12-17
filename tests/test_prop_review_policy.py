"""Regressions for the shared player-prop review policy.

Covers the Sonnet review findings: predictor minutes first (below 20 / zero /
return from absence hold), advisory-only missing minutes for old or mocked rows,
missing fair prices and 20-point disagreement holds with float tolerance, and
recomputation for both fresh and cached card candidates.
"""

import unittest
from datetime import datetime, timezone

import pandas as pd

from dashboard.player_props import apply_pricing
from model import daily_card
from model.prop_review import (
    MAX_DISAGREEMENT,
    MIN_PLAYABLE_MINUTES,
    minutes_review,
    review_prop,
)

NOW = datetime(2026, 12, 8, 22, 0, tzinfo=timezone.utc)
TIP = "2026-12-09T00:00:00Z"


def _odds():
    base = {"game_id": "espn_1", "commence_time": TIP, "home_team": "ATL", "away_team": "BOS",
            "home_team_full": "ATL", "away_team_full": "BOS", "bookmaker": "DraftKings"}
    return pd.DataFrame([
        {**base, "market_type": "h2h", "home_price": 130, "away_price": -150,
         "spread_point": None, "total_point": None},
        {**base, "market_type": "spreads", "home_price": -110, "away_price": -110,
         "spread_point": 3.5, "total_point": None},
    ])


def _prop(player, line=20.5, over=-110, under=-110, ptype="Points"):
    return {"game_id": "espn_1", "player_name": player, "team": "ATL", "prop_type": ptype,
            "line": line, "over_price": over, "under_price": under, "bookmaker": "DraftKings",
            "commence_time": TIP, "home_team": "ATL", "away_team": "BOS", "alternates": []}


def _scored(player="Test Player", prediction=None, player_stats=None, prop=None):
    props = pd.DataFrame([prop or _prop(player)])
    return daily_card.score_slate(
        odds_df=_odds(), props_df=props, injuries_by_team={}, team_stats=pd.DataFrame(),
        player_stats=player_stats if player_stats is not None else pd.DataFrame(), now=NOW,
        predict_game_fn=lambda *a, **k: None, predict_spread_fn=lambda *a, **k: None,
        predict_prop_fn=lambda **kwargs: prediction,
    )


def _candidate(scored, player="Test Player", pick_type="over"):
    return next(c for c in scored["candidates"]
                if c["player_name"] == player and c["pick_type"] == pick_type)


class MinutesReviewTests(unittest.TestCase):
    def test_predictor_minutes_win_over_the_fallback(self):
        out = minutes_review(predicted_minutes=14, fallback_minutes=34)
        self.assertEqual(out["effective_minutes"], 14.0)
        self.assertEqual(out["minutes_source"], "predictor")
        self.assertIn("minutes_role_uncertainty", out["exclude_reasons"])

    def test_zero_and_below_floor_projections_hold(self):
        for value in (0, 0.0, 12.5, MIN_PLAYABLE_MINUTES - 0.1):
            with self.subTest(value=value):
                out = minutes_review(predicted_minutes=value)
                self.assertIn("minutes_role_uncertainty", out["exclude_reasons"])

    def test_returning_from_absence_holds_even_with_normal_minutes(self):
        out = minutes_review(predicted_minutes=32, returning_from_absence=True)
        self.assertIn("returning_from_absence", out["exclude_reasons"])
        self.assertNotIn("minutes_role_uncertainty", out["exclude_reasons"])

    def test_explicit_missing_projection_without_fallback_holds(self):
        out = minutes_review(predicted_minutes=None, fallback_minutes=None, projection_known=True)
        self.assertIn("missing_minutes_projection", out["exclude_reasons"])
        self.assertTrue(out["review_reasons"])

    def test_missing_minutes_on_old_or_mock_rows_is_advisory_only(self):
        out = minutes_review(predicted_minutes=None, fallback_minutes=None, projection_known=False)
        self.assertEqual(out["exclude_reasons"], [])
        self.assertIn("minutes projection unavailable", out["flags"])
        self.assertIn("minutes projection unavailable", out["advisory_flags"])

    def test_volatility_and_recent_shift_are_advisory(self):
        out = minutes_review(predicted_minutes=30, min_std_10=7.5, min_last_3=23, season_min=31)
        self.assertEqual(out["review_reasons"], [])
        self.assertIn("high minutes volatility", " ".join(out["advisory_flags"]))
        self.assertIn("recent minutes shift", " ".join(out["advisory_flags"]))


class ReviewPropTests(unittest.TestCase):
    def test_missing_fair_price_holds(self):
        out = review_prop(0.60, 0.40, -110, None)
        self.assertTrue(out["needs_review"])
        self.assertTrue(out["fair_prices_missing"])
        self.assertIn("missing_fair_price", out["exclude_reasons"])

    def test_invalid_prices_hold(self):
        for over, under in ((0, -110), (50, -110), (-110, 0), (float("nan"), -110), ("bad", -110)):
            with self.subTest(over=over, under=under):
                out = review_prop(0.60, 0.40, over, under)
                self.assertTrue(out["needs_review"], (over, under))
                self.assertIn("missing_fair_price", out["exclude_reasons"])

    def test_disagreement_boundary_has_float_tolerance(self):
        # 0.7 - 0.5 is 0.19999999999999996 in binary floating point.
        at_boundary = review_prop(0.7, 0.3, -110, -110)
        self.assertTrue(at_boundary["needs_review"])
        self.assertAlmostEqual(at_boundary["disagreement_pp"], 20.0)
        below = review_prop(0.5 + (MAX_DISAGREEMENT - 0.0001), 0.5 - (MAX_DISAGREEMENT - 0.0001), -110, -110)
        self.assertFalse(below["needs_review"])

    def test_minutes_context_merges_into_review(self):
        minutes = minutes_review(predicted_minutes=12)
        out = review_prop(0.60, 0.40, -110, -110, minutes=minutes)
        self.assertTrue(out["needs_review"])
        self.assertIn("minutes_role_uncertainty", out["exclude_reasons"])


class CardMinutesTests(unittest.TestCase):
    def test_card_uses_predictor_minutes_not_the_season_average(self):
        stats = pd.DataFrame([{"player_name": "Test Player", "min": "34:00"}])
        scored = _scored(prediction={
            "over_prob": 0.60, "under_prob": 0.40, "predicted_value": 22.0,
            "predicted_minutes": 12.0, "method": "fake",
        }, player_stats=stats)
        c = _candidate(scored)
        self.assertEqual(c["minutes_proj"], 12.0)
        self.assertTrue(c["exclude_from_auto"])
        self.assertIn("minutes_role_uncertainty", c["exclude_reason"])

    def test_zero_and_return_from_absence_are_excluded_from_the_card(self):
        for prediction in (
            {"over_prob": 0.60, "under_prob": 0.40, "predicted_minutes": 0.0},
            {"over_prob": 0.60, "under_prob": 0.40, "predicted_minutes": 32.0,
             "returning_from_absence": 1.0},
        ):
            with self.subTest(prediction=prediction):
                scored = _scored(prediction=prediction)
                c = _candidate(scored)
                self.assertTrue(c["exclude_from_auto"])
                card = daily_card.assemble_card(scored, n_picks=1, min_ev=0.0, max_props=1, now=NOW)
                self.assertEqual(card["picks"], [])

    def test_explicit_missing_projection_holds(self):
        scored = _scored(prediction={
            "over_prob": 0.60, "under_prob": 0.40, "predicted_minutes": None,
        })
        c = _candidate(scored)
        self.assertTrue(c["exclude_from_auto"])
        self.assertIn("missing_minutes_projection", c["exclude_reason"])

    def test_old_or_mock_prediction_is_advisory_only(self):
        scored = _scored(prediction={"over_prob": 0.60, "under_prob": 0.40})
        c = _candidate(scored)
        self.assertFalse(c["exclude_from_auto"])
        self.assertIn("minutes projection unavailable", c["prop_flags"])
        card = daily_card.assemble_card(scored, n_picks=1, min_ev=0.0, max_props=1, now=NOW)
        self.assertEqual(card["picks"][0]["player_name"], "Test Player")

    def test_high_volatility_is_flagged_but_still_playable(self):
        scored = _scored(prediction={
            "over_prob": 0.60, "under_prob": 0.40, "predicted_minutes": 30.0,
            "min_std_10": 8.0, "min_last_3": 20.0, "season_min": 31.0,
        })
        c = _candidate(scored)
        self.assertFalse(c["exclude_from_auto"])
        self.assertTrue(any("high minutes volatility" in f for f in c["prop_flags"]))
        self.assertTrue(any("recent minutes shift" in f for f in c["prop_flags"]))


class CachedCandidateRecomputeTests(unittest.TestCase):
    def test_assemble_recomputes_clean_cached_candidates_and_drops_stale_flags(self):
        scored = _scored(prediction={
            "over_prob": 0.60, "under_prob": 0.40, "predicted_minutes": 30.0,
        })
        for c in scored["candidates"]:
            c["exclude_from_auto"] = True
            c["exclude_reason"] = "stale_flag"
            c["prop_flags"] = ["stale flag"]
        card = daily_card.assemble_card(scored, n_picks=1, min_ev=0.0, max_props=1, now=NOW)
        self.assertEqual(card["picks"][0]["player_name"], "Test Player")
        self.assertNotIn("stale flag", card["picks"][0]["prop_flags"])
        self.assertFalse(card["picks"][0]["exclude_from_auto"])

    def test_assemble_excludes_a_cached_candidate_with_extreme_disagreement(self):
        scored = _scored(prediction={
            "over_prob": 0.60, "under_prob": 0.40, "predicted_minutes": 30.0,
        })
        for c in scored["candidates"]:
            c["raw_model_prob"] = 0.80
            c["novig_market_prob"] = 0.50
            c["exclude_from_auto"] = False
            c["exclude_reason"] = None
        card = daily_card.assemble_card(scored, n_picks=1, min_ev=0.0, max_props=1, now=NOW)
        self.assertEqual(card["picks"], [])
        excluded = next(c for c in card["excluded_from_auto"] if c["player_name"] == "Test Player")
        self.assertIn("extreme_model_market_disagreement", excluded["exclude_reason"])

    def test_assemble_holds_cached_rows_with_invalid_prices(self):
        scored = _scored(prediction={
            "over_prob": 0.60, "under_prob": 0.40, "predicted_minutes": 30.0,
        })
        for c in scored["candidates"]:
            c["odds"] = 0
        card = daily_card.assemble_card(scored, n_picks=1, min_ev=0.0, max_props=1, now=NOW)
        self.assertEqual(card["picks"], [])
        self.assertFalse(any(c["player_name"] == "Test Player" for c in card["prop_ranked"]))

    def test_legacy_row_without_minutes_fields_is_advisory_only(self):
        cached = {
            "id": "LEGACY", "game_id": "espn_1", "commence_time": TIP,
            "game_date": "2026-12-08", "bet_type": "player_prop", "pick_type": "over",
            "selection": "Legacy Over 20.5 Points", "player_name": "Legacy",
            "prop_type": "Points", "line": 20.5, "odds": -110, "model_prob": 0.60,
            "raw_model_prob": 0.60, "novig_market_prob": 0.50, "market_prob": 0.5,
            "ev": 0.10,
        }
        scored = {"generated_at": NOW.isoformat(), "slate_date": "2026-12-08",
                  "slate": [], "candidates": [cached]}
        card = daily_card.assemble_card(scored, n_picks=1, min_ev=0.0, max_props=1, now=NOW)
        self.assertEqual(card["picks"][0]["player_name"], "Legacy")
        self.assertFalse(card["picks"][0]["exclude_from_auto"])
        self.assertIn("minutes projection unavailable", card["picks"][0]["prop_flags"])


class DashboardMinutesTests(unittest.TestCase):
    def test_apply_pricing_holds_low_predicted_minutes(self):
        priced = apply_pricing(
            {"over_prob": 0.60, "under_prob": 0.40, "predicted_minutes": 12.0,
             "season_min": 34.0},
            -110, -110,
        )
        self.assertTrue(priced["needs_review"])
        self.assertIn("minutes/role uncertainty", priced["uncertainty"])
        self.assertEqual(priced["review_flags"][-1:], ["minutes/role uncertainty (12 min proj)"])

    def test_apply_pricing_keeps_mock_predictions_advisory(self):
        priced = apply_pricing({"over_prob": 0.60, "under_prob": 0.40}, -110, -110)
        self.assertFalse(priced["needs_review"])
        self.assertIn("minutes projection unavailable", priced["minutes_flags"])


if __name__ == "__main__":
    unittest.main()
