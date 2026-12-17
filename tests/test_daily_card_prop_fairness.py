"""Focused tests for prop fairness blending, caps, and exclusion diagnostics."""

import math
import unittest
from datetime import datetime, timezone

import pandas as pd

from model import daily_card


NOW = datetime(2026, 12, 8, 22, 0, tzinfo=timezone.utc)
TIP = "2026-12-09T00:00:00Z"


def _odds(game_id="espn_1", home="ATL", away="BOS", tip=TIP, ml=(130, -150), spread=3.5):
    base = {"game_id": game_id, "commence_time": tip, "home_team": home, "away_team": away,
            "home_team_full": home, "away_team_full": away, "bookmaker": "DraftKings"}
    return pd.DataFrame([
        {**base, "market_type": "h2h", "home_price": ml[0], "away_price": ml[1], "spread_point": None, "total_point": None},
        {**base, "market_type": "spreads", "home_price": -110, "away_price": -110, "spread_point": spread, "total_point": None},
    ])


def _prop(player, team, ptype, line, over=-110, under=-110, game_id="espn_1", home="ATL", away="BOS", tip=TIP):
    return {"game_id": game_id, "player_name": player, "team": team, "prop_type": ptype,
            "line": line, "over_price": over, "under_price": under, "bookmaker": "DraftKings",
            "commence_time": tip, "home_team": home, "away_team": away, "alternates": []}


class PropFairnessTests(unittest.TestCase):
    def test_prop_probability_blended_50_50_before_ev_and_ranking(self):
        props = pd.DataFrame([
            _prop("A Player", "ATL", "Points", 20.5, over=-110, under=-110),
            _prop("B Player", "BOS", "Points", 20.5, over=-110, under=-110),
        ])

        def fake_prop(player_name, **kwargs):
            # Raw model says 68% over for A, 60% for B; market no-vig is 50%.
            # Both stay under the 20-point review threshold.
            p = 0.68 if player_name == "A Player" else 0.60
            return {"over_prob": p, "under_prob": 1 - p, "predicted_value": 21.0, "method": "fake"}

        scored = daily_card.score_slate(
            odds_df=_odds(), props_df=props, injuries_by_team={}, team_stats=pd.DataFrame(),
            player_stats=pd.DataFrame(), now=NOW,
            predict_game_fn=lambda *a, **k: None, predict_spread_fn=lambda *a, **k: None,
            predict_prop_fn=fake_prop,
        )
        by_sel = {c["selection"]: c for c in scored["candidates"]}
        a = by_sel["A Player Over 20.5 Points"]
        self.assertAlmostEqual(a["raw_model_prob"], 0.68, places=6)
        self.assertAlmostEqual(a["novig_market_prob"], 0.5, places=6)
        # 50/50 blend before EV/ranking
        self.assertAlmostEqual(a["model_prob"], 0.59, places=6)
        self.assertAlmostEqual(a["fair_prob"], 0.59, places=6)
        self.assertAlmostEqual(a["sizing_prob"], 0.59, places=6)
        # EV uses blended prob, not raw
        expected_ev = 0.59 * (1 + 100 / 110) - 1
        self.assertAlmostEqual(a["ev"], expected_ev, places=4)
        self.assertGreater(a["ev"], 0)

        card = daily_card.assemble_card(scored, n_picks=2, min_ev=0.0, max_props=2, now=NOW)
        self.assertEqual(card["picks"][0]["selection"], "A Player Over 20.5 Points")
        self.assertEqual(card["picks"][0]["model_prob"], a["model_prob"])

    def test_missing_fair_price_is_conservative_and_visible(self):
        props = pd.DataFrame([
            # Missing under side => no no-vig fair prob.
            _prop("No Vig", "ATL", "Points", 20.5, over=-110, under=None),
        ])

        def fake_prop(**kwargs):
            return {"over_prob": 0.90, "under_prob": 0.10, "predicted_value": 30.0, "method": "fake"}

        scored = daily_card.score_slate(
            odds_df=_odds(), props_df=props, injuries_by_team={}, team_stats=pd.DataFrame(),
            player_stats=pd.DataFrame(), now=NOW,
            predict_game_fn=lambda *a, **k: None, predict_spread_fn=lambda *a, **k: None,
            predict_prop_fn=fake_prop,
        )
        c = scored["candidates"][0]
        self.assertIsNone(c["novig_market_prob"])
        self.assertTrue(c["fair_price_missing"])
        # Conservative: keep raw model prob, do not invent fair price.
        self.assertAlmostEqual(c["model_prob"], 0.90, places=6)
        self.assertAlmostEqual(c["sizing_prob"], 0.90, places=6)
        self.assertIn("missing fair no-vig price", c["prop_flags"])

    def test_extreme_disagreement_excluded_from_auto_but_visible(self):
        props = pd.DataFrame([
            _prop("Wild", "ATL", "Points", 20.5, over=-110, under=-110),  # no-vig 0.5
            _prop("Stable", "BOS", "Points", 20.5, over=-110, under=-110),
        ])

        def fake_prop(player_name, **kwargs):
            if player_name == "Wild":
                return {"over_prob": 0.80, "under_prob": 0.20, "predicted_value": 25.0, "method": "fake"}
            return {"over_prob": 0.58, "under_prob": 0.42, "predicted_value": 22.0, "method": "fake"}

        scored = daily_card.score_slate(
            odds_df=_odds(), props_df=props, injuries_by_team={}, team_stats=pd.DataFrame(),
            player_stats=pd.DataFrame(), now=NOW,
            predict_game_fn=lambda *a, **k: None, predict_spread_fn=lambda *a, **k: None,
            predict_prop_fn=fake_prop,
        )
        card = daily_card.assemble_card(scored, n_picks=2, min_ev=0.0, max_props=2, now=NOW)
        wild = next(c for c in scored["candidates"] if c["player_name"] == "Wild")
        self.assertTrue(wild["exclude_from_auto"])
        self.assertIn("extreme_model_market_disagreement", wild["exclude_reason"])
        self.assertAlmostEqual(wild["model_market_disagreement"], 0.30, places=4)
        # Still visible in ranked diagnostics, but not auto-selected.
        self.assertTrue(any(c["player_name"] == "Wild" for c in card["prop_ranked"]))
        self.assertFalse(any(c["player_name"] == "Wild" for c in card["picks"]))
        self.assertTrue(any(c["player_name"] == "Wild" for c in card["excluded_from_auto"]))

    def test_minutes_role_uncertainty_excludes_prop_from_auto(self):
        props = pd.DataFrame([
            _prop("Risky", "ATL", "Points", 20.5, over=-110, under=-110),
            _prop("Safe", "BOS", "Points", 20.5, over=-110, under=-110),
        ])
        player_stats = pd.DataFrame([
            {"player_name": "Risky", "min": "12:00"},
            {"player_name": "Safe", "min": "32:00"},
        ])

        def fake_prop(player_name, **kwargs):
            p = 0.75 if player_name == "Risky" else 0.60
            return {"over_prob": p, "under_prob": 1 - p, "predicted_value": 22.0, "method": "fake"}

        scored = daily_card.score_slate(
            odds_df=_odds(), props_df=props, injuries_by_team={}, team_stats=pd.DataFrame(),
            player_stats=player_stats, now=NOW,
            predict_game_fn=lambda *a, **k: None, predict_spread_fn=lambda *a, **k: None,
            predict_prop_fn=fake_prop,
        )
        card = daily_card.assemble_card(scored, n_picks=2, min_ev=0.0, max_props=2, now=NOW)
        risky = next(c for c in scored["candidates"] if c["player_name"] == "Risky")
        self.assertTrue(risky["exclude_from_auto"])
        self.assertIn("minutes_role_uncertainty", risky["exclude_reason"])
        self.assertTrue(any("minutes/role uncertainty" in f for f in risky["prop_flags"]))
        self.assertFalse(any(c["player_name"] == "Risky" for c in card["picks"]))
        self.assertTrue(any(c["player_name"] == "Risky" for c in card["prop_ranked"]))


class SelectionCapTests(unittest.TestCase):
    def test_default_max_props_1_and_no_force_fill(self):
        props = pd.DataFrame([
            _prop("P1", "ATL", "Points", 20.5),
            _prop("P2", "BOS", "Points", 20.5),
            _prop("P3", "ATL", "Rebounds", 6.5),
        ])

        def fake_prop(player_name, **kwargs):
            return {"over_prob": 0.62, "under_prob": 0.38, "predicted_value": 22.0, "method": "fake"}

        scored = daily_card.score_slate(
            odds_df=_odds(), props_df=props, injuries_by_team={}, team_stats=pd.DataFrame(),
            player_stats=pd.DataFrame(), now=NOW,
            predict_game_fn=lambda *a, **k: None, predict_spread_fn=lambda *a, **k: None,
            predict_prop_fn=fake_prop,
        )
        card = daily_card.assemble_card(scored, n_picks=3, min_ev=0.0, now=NOW)
        prop_picks = [p for p in card["picks"] if p["bet_type"] == "player_prop"]
        self.assertLessEqual(len(prop_picks), 1)
        # No force-fill: only 3 prop candidates exist but cap is 1, so fewer picks allowed.
        self.assertEqual(len(card["picks"]), 1)
        self.assertEqual(card["settings"]["max_props"], 1)
        self.assertIsNone(card["settings"]["max_teams"])

    def test_separate_team_and_prop_rankings_with_caps(self):
        props = pd.DataFrame([_prop("P1", "ATL", "Points", 20.5)])

        def fake_prop(**kwargs):
            return {"over_prob": 0.62, "under_prob": 0.38, "predicted_value": 22.0, "method": "fake"}

        def fake_game(home, away, team_stats, include_injuries=False, game_date=None):
            return {"home_win_prob": 0.70, "away_win_prob": 0.30, "method": "fake"}

        def fake_spread(home, away, point, team_stats, game_date=None):
            return {"home_cover_prob": 0.70, "away_cover_prob": 0.30, "expected_margin": 5.0}

        scored = daily_card.score_slate(
            odds_df=_odds(), props_df=props, injuries_by_team={}, team_stats=pd.DataFrame(),
            player_stats=pd.DataFrame(), now=NOW,
            predict_game_fn=fake_game, predict_spread_fn=fake_spread, predict_prop_fn=fake_prop,
        )
        card = daily_card.assemble_card(scored, n_picks=3, min_ev=0.0, max_props=1, max_teams=1, now=NOW)
        self.assertTrue(any(c["bet_type"] == "player_prop" for c in card["prop_ranked"]))
        self.assertTrue(any(c["bet_type"] != "player_prop" for c in card["team_ranked"]))
        prop_picks = [p for p in card["picks"] if p["bet_type"] == "player_prop"]
        team_picks = [p for p in card["picks"] if p["bet_type"] != "player_prop"]
        self.assertLessEqual(len(prop_picks), 1)
        self.assertLessEqual(len(team_picks), 1)
        # No force-fill/cap bypass.
        self.assertEqual(len(card["picks"]), 2)

    def test_default_parlay_stake_off_but_explicit_opt_in_preserved(self):
        props = pd.DataFrame([
            _prop("P1", "ATL", "Points", 20.5),
            _prop("P2", "BOS", "Points", 20.5),
        ])

        def fake_prop(**kwargs):
            return {"over_prob": 0.62, "under_prob": 0.38, "predicted_value": 22.0, "method": "fake"}

        scored = daily_card.score_slate(
            odds_df=_odds(), props_df=props, injuries_by_team={}, team_stats=pd.DataFrame(),
            player_stats=pd.DataFrame(), now=NOW,
            predict_game_fn=lambda *a, **k: None, predict_spread_fn=lambda *a, **k: None,
            predict_prop_fn=fake_prop,
        )
        card_default = daily_card.assemble_card(scored, n_picks=2, min_ev=0.0, max_props=2, now=NOW)
        self.assertEqual(card_default["settings"]["parlay_stake"], 0.0)
        self.assertEqual(card_default["sizing"]["parlay_stake"], 0.0)

        card_opt_in = daily_card.assemble_card(scored, n_picks=2, min_ev=0.0, max_props=2, parlay_stake=1.0, now=NOW)
        self.assertEqual(card_opt_in["settings"]["parlay_stake"], 1.0)
        self.assertEqual(card_opt_in["sizing"]["parlay"]["stake"], 1.0)

    def test_compute_stakes_does_not_double_blend_sizing_prob(self):
        # If sizing_prob is already the fair blended prob, compute_stakes must not blend again.
        picks = [{
            "selection": "P Over 20.5 Points",
            "odds": -110,
            "model_prob": 0.65,      # blended fair prob used for EV
            "raw_model_prob": 0.80,
            "novig_market_prob": 0.50,
            "sizing_prob": 0.65,
        }]
        sz = daily_card.compute_stakes(picks, bankroll=10.0, parlay_stake=0.0, method="equal")
        self.assertAlmostEqual(sz["legs"][0]["blended_prob"], 0.65, places=6)


if __name__ == "__main__":
    unittest.main()
