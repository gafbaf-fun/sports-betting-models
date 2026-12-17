"""Unit tests for the Daily Top 3 +EV card (no network, temp ledger + in-memory DB)."""

from datetime import datetime, timedelta, timezone
import json
import math
import os
import sqlite3
import tempfile
import time
import unittest
import unittest.mock

import pandas as pd

from model import account, daily_card
from model.daily_card import (
    american_to_decimal,
    assemble_card,
    build_daily_card,
    build_ledger_entries,
    compute_equal_payout_sizing,
    load_scored_slate,
    save_scored_slate,
    score_slate,
    settle_pending_bets,
)
from model.database import create_tables

NOW = datetime(2026, 12, 8, 22, 0, tzinfo=timezone.utc)  # 5:00 PM ET
TIP_A = "2026-12-09T00:00:00Z"  # 7:00 PM ET
TIP_B = "2026-12-09T02:30:00Z"  # 9:30 PM ET
TIP_LIVE = "2026-12-08T21:00:00Z"  # already tipped
TIP_LATER = "2026-12-09T01:00:00Z"  # 8:00 PM ET — TIP_A has tipped by then


# ===== Sizing =====

class EqualPayoutSizingTests(unittest.TestCase):
    PICKS = [
        {"selection": "MEM ML", "odds": 312, "model_prob": 0.321},
        {"selection": "Cam Spencer Under 6.5 Assists", "odds": 115, "model_prob": 0.612},
        {"selection": "Aaron Wiggins Under 14.5 Points", "odds": -114, "model_prob": 0.65},
    ]

    def test_budget_sums_exactly_to_bankroll(self):
        for bankroll, kicker in ((35.0, 1.0), (50.0, 2.5), (33.33, 0.97)):
            sz = compute_equal_payout_sizing(self.PICKS, bankroll=bankroll, parlay_stake=kicker)
            total = round(sum(leg["stake"] for leg in sz["legs"]) + sz["parlay_stake"], 2)
            self.assertEqual(total, round(bankroll, 2))
            self.assertEqual(sz["singles_budget"], round(bankroll - kicker, 2))
            for leg in sz["legs"]:
                self.assertEqual(leg["stake"], round(leg["stake"], 2))

    def test_stakes_inverse_to_decimal_odds_and_payouts_equal(self):
        sz = compute_equal_payout_sizing(self.PICKS, bankroll=35.0, parlay_stake=1.0)
        decs = [american_to_decimal(p["odds"]) for p in self.PICKS]
        inv_sum = sum(1 / d for d in decs)
        for leg, d in zip(sz["legs"], decs):
            self.assertAlmostEqual(leg["stake"], 34.0 * (1 / d) / inv_sum, delta=0.011)
            self.assertAlmostEqual(leg["payout"], sz["equal_payout"], delta=0.05)
        self.assertAlmostEqual(sz["equal_payout"], 34.0 / inv_sum, places=2)

    def test_outcome_matrix_and_two_of_three_guarantee(self):
        sz = compute_equal_payout_sizing(self.PICKS, bankroll=35.0, parlay_stake=1.0)
        legs = sz["legs"]
        payouts = [leg["payout"] for leg in legs]
        parlay_payout = round(1.0 * math.prod(leg["decimal_odds"] for leg in legs), 2)
        self.assertAlmostEqual(sz["parlay"]["payout"], parlay_payout, delta=0.02)
        self.assertAlmostEqual(sz["net_3of3"], sum(payouts) + sz["parlay"]["payout"] - 35.0, places=2)
        two = [payouts[i] + payouts[j] - 35.0 for i, j in ((0, 1), (0, 2), (1, 2))]
        self.assertEqual(len(sz["outcomes"]["2/3"]), 3)
        self.assertAlmostEqual(sz["min_2of3_net"], min(two), places=2)
        self.assertAlmostEqual(sz["max_2of3_net"], max(two), places=2)
        self.assertEqual(len(sz["outcomes"]["1/3"]), 3)
        self.assertEqual(sz["net_0of3"], -35.0)
        self.assertTrue(sz["two_of_three_profit_guaranteed"])
        self.assertGreater(sz["min_2of3_net"], 0)
        self.assertLess(sz["max_1of3_net"], 0)

    def test_heavy_favorites_do_not_guarantee_two_of_three(self):
        favs = [{"selection": f"T{i}", "odds": -300, "model_prob": 0.8} for i in range(3)]
        sz = compute_equal_payout_sizing(favs, bankroll=35.0, parlay_stake=1.0)
        self.assertFalse(sz["two_of_three_profit_guaranteed"])
        self.assertLess(sz["min_2of3_net"], 0)
        # Holding the other two at -300 (1.333x), leg 1 needs 1/(2*34/35 - 2*0.75) = 2.26x,
        # plus one cent so the cent-rounded stakes still clear.
        floor = sz["legs"][0]["min_decimal_odds_2of3"]
        self.assertAlmostEqual(floor, 2.27, places=2)
        repriced = [dict(favs[0], odds=None, decimal_odds=floor)] + favs[1:]
        self.assertTrue(compute_equal_payout_sizing(repriced, 35.0, 1.0)["two_of_three_profit_guaranteed"])
        # Two -10000 legs already use up the budget: no price for the third keeps the guarantee.
        huge = [{"selection": f"H{i}", "odds": -10000, "model_prob": 0.995} for i in range(3)]
        self.assertIsNone(compute_equal_payout_sizing(huge, 35.0, 1.0)["legs"][0]["min_decimal_odds_2of3"])

    def test_dont_take_below_floor(self):
        sz = compute_equal_payout_sizing(self.PICKS, bankroll=35.0, parlay_stake=1.0)
        for leg, pick in zip(sz["legs"], self.PICKS):
            floor = leg["min_decimal_odds"]
            self.assertGreaterEqual(floor, 1 / pick["model_prob"])
            self.assertLess(floor - 1 / pick["model_prob"], 0.011)
            # The EV of a pick priced at the floor is >= 0, one cent less is < 0.
            self.assertGreaterEqual(pick["model_prob"] * floor - 1, 0)
            self.assertLess(pick["model_prob"] * (floor - 0.01) - 1, 0)

    def test_two_of_three_floor_keeps_guarantee(self):
        sz = compute_equal_payout_sizing(self.PICKS, bankroll=35.0, parlay_stake=1.0)
        floor = sz["legs"][0]["min_decimal_odds_2of3"]
        self.assertIsNotNone(floor)
        repriced = [dict(self.PICKS[0], odds=None, decimal_odds=max(floor, 1.02))] + self.PICKS[1:]
        self.assertTrue(compute_equal_payout_sizing(repriced, 35.0, 1.0)["two_of_three_profit_guaranteed"])

    def test_two_picks_and_validation(self):
        sz = compute_equal_payout_sizing(self.PICKS[:2], bankroll=20.0, parlay_stake=1.0)
        self.assertIn("2/2", sz["outcomes"])
        self.assertNotIn("min_2of3_net", sz)
        single = compute_equal_payout_sizing(self.PICKS[:1], bankroll=10.0, parlay_stake=1.0)
        self.assertEqual(single["parlay_stake"], 0.0)
        self.assertEqual(single["legs"][0]["stake"], 10.0)
        with self.assertRaises(ValueError):
            compute_equal_payout_sizing(self.PICKS, bankroll=1.0, parlay_stake=1.0)
        self.assertIsNone(compute_equal_payout_sizing([], 35.0))


# ===== Card building =====

def _odds_rows(game_id, home, away, tip, ml, spread):
    base = {"game_id": game_id, "commence_time": tip, "home_team": home, "away_team": away,
            "home_team_full": home, "away_team_full": away, "bookmaker": "DraftKings"}
    return [
        {**base, "market_type": "h2h", "home_price": ml[0], "away_price": ml[1],
         "spread_point": None, "total_point": None},
        {**base, "market_type": "spreads", "home_price": -110, "away_price": -110,
         "spread_point": spread, "total_point": None},
    ]


def _prop(game_id, player, team, home, away, tip, ptype, line, over=-110, under=-110):
    return {"game_id": game_id, "player_name": player, "team": team, "prop_type": ptype,
            "line": line, "over_price": over, "under_price": under, "bookmaker": "DraftKings",
            "commence_time": tip, "home_team": home, "away_team": away, "alternates": []}


# Model "truth" for each (player, prop) -> over probability.
PROP_PROBS = {
    ("Star Out", "Points"): 0.80,          # huge edge but injured Out
    ("Shaky Guard", "Rebounds"): 0.69,     # Questionable -> flagged
    ("Sniper", "3-Pointers"): 0.695,        # 3PM only
    ("Big Man", "Rebounds"): 0.66,
    ("Big Man", "Points"): 0.64,           # same player as above -> dedup
    ("Wing", "Assists"): 0.62,
    ("Bench Guy", "Points"): 0.57,         # adjusted EV ~ +2% -> below 5% floor
    ("Live Guy", "Points"): 0.90,          # game already tipped
}


def fake_prop(player_name, prop_type, line, over_odds, under_odds, **kwargs):
    p = PROP_PROBS.get((player_name, prop_type))
    if p is None:
        return None
    assert kwargs.get("game_date") == "2026-12-08", kwargs.get("game_date")
    return {"over_prob": p, "under_prob": 1 - p, "predicted_value": line + 1, "method": "fake"}


def fake_game(home, away, team_stats, include_injuries=True, game_date=None):
    assert game_date == "2026-12-08"
    return {"home_win_prob": 0.5, "away_win_prob": 0.5, "method": "fake"}


def fake_spread(home, away, point, team_stats, game_date=None):
    assert game_date == "2026-12-08"
    return {"home_cover_prob": 0.5, "away_cover_prob": 0.5, "expected_margin": 0.0}


class BuildDailyCardTests(unittest.TestCase):
    def setUp(self):
        self.odds = pd.DataFrame(
            _odds_rows("espn_1", "ATL", "BOS", TIP_A, (105, -115), 4.5)
            + _odds_rows("espn_2", "MEM", "SAS", TIP_B, (-120, 100), 1.5)
            + _odds_rows("espn_3", "LAL", "DEN", TIP_LIVE, (110, -130), 2.5)
        )
        self.props = pd.DataFrame([
            _prop("espn_1", "Star Out", "ATL", "ATL", "BOS", TIP_A, "Points", 25.5),
            _prop("espn_1", "Shaky Guard", "ATL", "ATL", "BOS", TIP_A, "Rebounds", 4.5),
            _prop("espn_1", "Sniper", "BOS", "ATL", "BOS", TIP_A, "3-Pointers", 2.5),
            _prop("espn_1", "Big Man", "BOS", "ATL", "BOS", TIP_A, "Rebounds", 9.5),
            _prop("espn_1", "Big Man", "BOS", "ATL", "BOS", TIP_A, "Points", 15.5),
            _prop("espn_1", "Wing", "BOS", "ATL", "BOS", TIP_A, "Assists", 3.5),
            _prop("espn_2", "Bench Guy", "MEM", "MEM", "SAS", TIP_B, "Points", 8.5),
            _prop("espn_3", "Live Guy", "LAL", "LAL", "DEN", TIP_LIVE, "Points", 20.5),
        ])
        self.injuries = {
            "ATL": [
                {"player": "Star Out", "status": "Out", "comment": "ankle"},
                {"player": "Shaky Guard", "status": "Questionable", "comment": "knee"},
                {"player": "Luguentz Dort", "status": "OUT", "comment": "hip"},
            ],
        }

    def build(self, **kw):
        params = dict(
            odds_df=self.odds, props_df=self.props, injuries_by_team=self.injuries,
            team_stats=pd.DataFrame(), player_stats=pd.DataFrame(), now=NOW,
            predict_game_fn=fake_game, predict_spread_fn=fake_spread, predict_prop_fn=fake_prop,
        )
        params.update(kw)
        return build_daily_card(**params)

    def _all_selected(self, card):
        return card["overall_top3"] + card["diversified_top3"] + card["next_best"]

    def score(self, **kw):
        params = dict(
            odds_df=self.odds, props_df=self.props, injuries_by_team=self.injuries,
            team_stats=pd.DataFrame(), player_stats=pd.DataFrame(), now=NOW,
            predict_game_fn=fake_game, predict_spread_fn=fake_spread, predict_prop_fn=fake_prop,
        )
        params.update(kw)
        return score_slate(**params)

    def test_out_players_excluded_and_reported(self):
        card = self.build()
        names = {p.get("player_name") for p in self._all_selected(card)}
        self.assertNotIn("Star Out", names)
        self.assertTrue(any(p["player_name"] == "Star Out" and "Out" in p["reason"] for p in card["passed_over"]))

    def test_questionable_flagged_and_teammate_out_noted(self):
        card = self.build()
        shaky = next(p for p in card["overall_top3"] if p.get("player_name") == "Shaky Guard")
        self.assertEqual(shaky["injury_status"], "Questionable")
        self.assertIn("Questionable", shaky["injury_flag"])
        self.assertIn("Luguentz Dort", shaky["injury_flag"])  # case-insensitive "OUT"
        self.assertIn("ATL", shaky["team_injuries"])
        self.assertTrue(any(p.get("player_name") == "Shaky Guard" for p in card["injury_flagged"]))

    def test_no_threes_by_default_and_opt_in(self):
        card = self.build()
        self.assertFalse(any(p.get("prop_type") == "3-Pointers" for p in self._all_selected(card)))
        with_threes = self.build(include_threes=True)
        self.assertEqual(with_threes["overall_top3"][0]["player_name"], "Sniper")

    def test_min_ev_floor_and_dedup(self):
        # Explicitly allow multiple props to exercise player-level deduplication.
        card = self.build(max_props=3)
        for p in self._all_selected(card):
            self.assertGreaterEqual(p["ev"], 0.05)
        self.assertNotIn("Bench Guy", {p.get("player_name") for p in self._all_selected(card)})
        players = [p["player_name"] for p in card["overall_top3"]]
        self.assertEqual(len(players), len(set(players)))
        self.assertEqual(players, ["Shaky Guard", "Big Man", "Wing"])
        # Low floor admits Bench Guy (~+2% EV)
        loose = self.build(min_ev=0.0)
        self.assertIn("Bench Guy", {p.get("player_name") for p in self._all_selected(loose) + loose["next_best"]})

    def test_live_games_skipped(self):
        card = self.build()
        self.assertIn("DEN @ LAL", card["live_games_skipped"])
        self.assertNotIn("Live Guy", {p.get("player_name") for p in self._all_selected(card)})
        self.assertEqual({g["status"] for g in card["slate"] if g["game_id"] == "espn_3"}, {"live"})

    def test_diversify_one_per_game_with_fallback(self):
        card = self.build(diversify=True, min_ev=0.0, max_props=3)
        games = [p["game_id"] for p in card["diversified_top3"]]
        self.assertEqual(len(games), 3)
        self.assertEqual(card["picks"], card["diversified_top3"])
        self.assertEqual(card["selected_mode"], "diversified")
        # Only 2 pre-game games exist -> one game repeats via fallback, but both games covered.
        self.assertEqual(set(games), {"espn_1", "espn_2"})
        strict = daily_card.select_top_picks(
            [{"id": "a", "game_id": "g1", "ev": 0.3, "bet_type": "player_prop", "player_name": "A"},
             {"id": "b", "game_id": "g1", "ev": 0.2, "bet_type": "player_prop", "player_name": "B"},
             {"id": "c", "game_id": "g2", "ev": 0.1, "bet_type": "player_prop", "player_name": "C"},
             {"id": "d", "game_id": "g3", "ev": 0.05, "bet_type": "player_prop", "player_name": "D"}],
            3, diversify=True, max_props=3,
        )
        self.assertEqual([p["id"] for p in strict], ["a", "c", "d"])

    def test_default_card_no_parlay_or_excess_props(self):
        card = self.build()
        self.assertEqual(len(card["picks"]), 1)
        self.assertEqual(card["picks"][0]["player_name"], "Shaky Guard")
        multi = self.build(max_props=3)
        self.assertEqual(len(multi["picks"]), 3)
        self.assertEqual(multi["sizing"]["parlay_stake"], 0)
        self.assertEqual(len(build_ledger_entries(multi["picks"], multi["sizing"])), 3)

    def test_sizing_and_ledger_entries(self):
        card = self.build(max_props=3, parlay_stake=1.0)
        sz = card["sizing"]
        self.assertEqual(round(sum(l["stake"] for l in sz["legs"]) + sz["parlay_stake"], 2), 35.0)
        entries = build_ledger_entries(card["picks"], sz, placed_at="2026-12-08T17:00:00")
        self.assertEqual(len(entries), 4)
        self.assertEqual(entries[-1]["bet_type"], "parlay")
        self.assertEqual(entries[-1]["legs"], [e["bet_id"] for e in entries[:3]])
        self.assertTrue(all(e["status"] == "PENDING" for e in entries))
        from model import daily_bet_tracker
        with tempfile.TemporaryDirectory() as tmp, \
                unittest.mock.patch.object(daily_bet_tracker, "TRACKER_PATH", os.path.join(tmp, "l.json")):
            added = daily_card.log_card_bets(card["picks"], sz, sync_sqlite=False)
            self.assertEqual(len(added), 4)
            self.assertEqual(daily_card.log_card_bets(card["picks"], sz, sync_sqlite=False), [])  # dedup
            self.assertEqual(len(daily_bet_tracker.load_ledger()["bets"]), 4)
        md = daily_card.render_card_markdown(card)
        self.assertIn("Top 3 +EV", md)
        self.assertIn("2/3 profit guaranteed", md)

    def test_score_slate_is_json_serializable_and_keeps_out_players(self):
        scored = self.score()
        json.dumps(scored)  # must not raise
        self.assertEqual(scored["slate_date"], "2026-12-08")
        self.assertFalse(scored["include_threes"])
        self.assertTrue(any(p["player_name"] == "Star Out" for p in scored["out_players"]))
        self.assertNotIn("Star Out", {p.get("player_name") for p in scored["candidates"]})
        # No EV filtering here: a below-floor candidate is still scored.
        self.assertIn("Bench Guy", {p.get("player_name") for p in scored["candidates"]})

    def test_assemble_card_is_fast_and_recomputes_tipoff(self):
        scored = self.score()
        started = time.time()
        card = assemble_card(scored, n_picks=2, min_ev=0.0, now=TIP_LATER)
        self.assertLess(time.time() - started, 1.0)
        self.assertEqual(card["n_picks"], 2)
        self.assertEqual(card["overall_picks"], card["overall_top3"])
        self.assertEqual(card["diversified_picks"], card["diversified_top3"])
        self.assertEqual(card["picks"], card["overall_picks"])
        # espn_1 tipped off by TIP_LATER -> only espn_2 candidates survive.
        self.assertEqual({p["game_id"] for p in card["picks"]}, {"espn_2"})
        self.assertIn("BOS @ ATL", card["live_games_skipped"])
        self.assertTrue(all(p["game_id"] == "espn_2" for p in card["next_best"]))

    def test_save_and_load_scored_slate_freshness(self):
        scored = self.score()
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "scored_slate.json")
            self.assertEqual(save_scored_slate(scored, path=path), path)
            self.assertIsNotNone(load_scored_slate(path=path, now=NOW))
            self.assertIsNone(load_scored_slate(path=path, include_threes=True, now=NOW))
            self.assertIsNone(load_scored_slate(path=path, now=NOW + timedelta(minutes=31)))
            self.assertIsNone(load_scored_slate(path=os.path.join(tmp, "missing.json"), now=NOW))
            self.assertFalse(os.path.exists(path + ".tmp"))

    def test_markdown_uses_actual_pick_count_when_fewer_than_requested(self):
        card = assemble_card(self.score(), n_picks=8, min_ev=0.0, now=NOW)
        n = len(card["picks"])
        self.assertGreaterEqual(n, 2)
        self.assertLess(n, 8)
        md = daily_card.render_card_markdown(card)
        self.assertIn(f"Daily Top {n} +EV Card", md)
        self.assertIn(f"Only {n} of the 8 requested bets met EV, review and exposure limits", md)
        self.assertIn("one-per-game/diversity rules", md)
        self.assertNotIn("/8", md)
        self.assertNotIn("of 8 win", md)

    def test_markdown_empty_card_uses_generic_titles(self):
        card = {
            "slate_date": "2026-12-08", "source": "DraftKings via ESPN (ESPN)",
            "generated_at": "2026-12-08T22:00:00", "selected_mode": "overall",
            "eligible_count": 0, "candidates_scored": 0,
            "settings": {"min_ev": 0.05, "include_threes": False}, "picks": [], "n_picks": 3,
            "slate": [], "injuries": {}, "passed_over": [], "injury_flagged": [], "live_games_skipped": [],
            "sizing": None,
        }
        md = daily_card.render_card_markdown(card)
        self.assertIn("Daily +EV Card", md)
        self.assertNotIn("Daily Top", md)
        self.assertIn("## Top +EV", md)
        self.assertNotIn("## Top 0", md)
        self.assertNotIn("Only 0 of the 3 requested", md)

    def test_markdown_signed_money_renders_plus_then_dollar(self):
        card = self.build(max_props=3)
        md = daily_card.render_card_markdown(card)
        self.assertNotIn("$+", md)
        self.assertNotIn("$-", md)
        self.assertIn("+$", md)
        self.assertIn("-$", md)

    def test_markdown_whole_dollar_fractional_bankroll_header_adds_up(self):
        card = self.build(max_props=3, bankroll=35.5, parlay_stake=0.5, n_picks=3, min_ev=0.0,
                         account_balance=200.0, whole_dollars=True)
        sz = card["sizing"]
        self.assertTrue(sz["whole_dollars"])
        self.assertEqual(sz["parlay_stake"], 1.0)
        self.assertEqual(sz["singles_budget"], 34.0)
        self.assertEqual(sz["bankroll"], 35.0)
        self.assertEqual(sz["all_lose_net"], -35.0)
        md = daily_card.render_card_markdown(card)
        self.assertIn("## Sizing — $35.00 bankroll ($34.00 singles + $1.00 parlay)", md)
        self.assertNotIn("## Sizing — $35.50", md)

    def test_single_pick_is_not_all_in(self):
        # Only Shaky Guard (adjusted EV ~+14%) clears a 12% floor; the card must stake
        # roughly bankroll/n_picks on it, not the whole bankroll.
        card = assemble_card(self.score(), bankroll=35.0, parlay_stake=1.0,
                             n_picks=3, min_ev=0.12, now=NOW)
        self.assertEqual(len(card["picks"]), 1)
        sz = card["sizing"]
        self.assertAlmostEqual(sz["legs"][0]["stake"], 35.0 / 3, delta=0.02)
        self.assertEqual(sz["parlay_stake"], 0.0)
        self.assertEqual(sz["parlay"]["stake"], 0.0)
        self.assertIsNone(sz["goal_k"])
        self.assertFalse(sz["profit_guaranteed_at_goal"])
        self.assertIn("only 1 pick met EV, review and exposure limits", sz["fallback_reason"])
        md = daily_card.render_card_markdown(card)
        self.assertIn("Only 1 pick met EV, review and exposure limits", md)
        self.assertIn("no winner-count guarantee", md)

        whole = assemble_card(self.score(), bankroll=35.0, parlay_stake=1.0,
                              n_picks=3, min_ev=0.12, whole_dollars=True, now=NOW)
        self.assertEqual(whole["sizing"]["legs"][0]["stake"], 11)
        self.assertEqual(whole["sizing"]["parlay_stake"], 0.0)
        self.assertIsNone(whole["sizing"]["goal_k"])

    def test_markdown_blank_line_before_table_headers(self):
        md = daily_card.render_card_markdown(self.build())
        self.assertIn("\n\n| # | Pick |", md)
        self.assertIn("\n\n| Pick | Odds |", md)

    def test_markdown_missing_source_renders_dash_not_none(self):
        card = assemble_card({"slate": [], "candidates": [], "out_players": [],
                              "source": None, "generated_at": "2026-12-08T22:00:00",
                              "slate_date": "2026-12-08", "injuries": {}}, now=NOW)
        md = daily_card.render_card_markdown(card)
        self.assertIn("Source: —", md)
        self.assertNotIn("Source: None", md)

    def test_include_threes_save_skips_scored_slate(self):
        scored = {"slate": [], "candidates": [], "out_players": [], "injuries": {},
                  "source": "DraftKings via ESPN (ESPN)", "include_threes": True,
                  "generated_at": "2026-12-08T22:00:00", "slate_date": "2026-12-08"}
        with tempfile.TemporaryDirectory() as tmp:
            card_path = os.path.join(tmp, "daily_card.json")
            with unittest.mock.patch.object(daily_card, "score_slate", return_value=scored) as score, \
                    unittest.mock.patch.object(daily_card, "save_card", return_value=card_path) as save_card, \
                    unittest.mock.patch.object(daily_card, "save_scored_slate") as save_slate, \
                    unittest.mock.patch.object(account, "get_balance", return_value=100.0):
                rc = daily_card.main(["--include-threes", "--save", "--json",
                                      "--account-balance", "100"])
            self.assertEqual(rc, 0)
            score.assert_called_once_with(include_threes=True)
            save_card.assert_called_once()
            save_slate.assert_not_called()

    def test_assemble_keeps_out_players_in_passed_over(self):
        card = assemble_card(self.score(), min_ev=0.05, now=NOW)
        star = [p for p in card["passed_over"] if p["player_name"] == "Star Out"]
        self.assertEqual(len(star), 1)
        self.assertIn("Out", star[0]["reason"])


# ===== Settlement =====

class SettlementTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.ledger_path = os.path.join(self.tmp.name, "bet_tracker.json")
        self.conn = sqlite3.connect(":memory:")
        create_tables(self.conn)
        self.conn.executemany(
            "INSERT INTO game_results (game_id, game_date, home_team, away_team, home_score, away_score, winner)"
            " VALUES (?, ?, ?, ?, ?, ?, ?)",
            [("espn_10", "2026-12-08", "ATL", "BOS", 110, 104, "ATL"),
             ("espn_11", "2026-12-08", "MEM", "SAS", 100, 102, "SAS")],
        )
        self.conn.executemany(
            "INSERT INTO player_game_stats (game_id, game_date, player_name, player_id, team, pts, reb, ast, fg3m, min)"
            " VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            [("espn_10", "2026-12-08", "Jayson Tatum", "1", "BOS", 30, 6, 5, 3, "36:00"),
             ("espn_10", "2026-12-08", "Jalen Johnson", "2", "ATL", 20, 10, 7, 1, "35:00"),
             ("espn_10", "2026-12-08", "Benchy McBench", "3", "ATL", 0, 0, 0, 0, "0:00"),
             ("espn_11", "2026-12-08", "Cam Spencer", "4", "MEM", 9, 3, 7, 2, "30:00")],
        )
        bets = [
            self._bet("ATL_ML", "moneyline", "win", "ATL ML", None, 156, 9.0, "BOS @ ATL", to_pay=23.0),
            self._bet("TATUM_REB_U7_5", "player_prop", "under", "Jayson Tatum Under 7.5 Rebounds", 7.5, 108, 12.0, "BOS @ ATL"),
            self._bet("JJ_REB_U9_5", "player_prop", "under", "Jalen Johnson Under 9.5 Rebounds", 9.5, -118, 13.0, "BOS @ ATL"),
            self._bet("BOS_SPREAD", "spread", "cover", "BOS +6", 6.0, -110, 10.0, "BOS @ ATL"),
            self._bet("SAS_SPREAD", "spread", "cover", "SAS -1.5", -1.5, -110, 10.0, "SAS @ MEM"),
            self._bet("CAM_AST_O6_5", "player_prop", "over", "Cam Spencer Over 6.5 Assists", 6.5, 115, 5.0, "SAS @ MEM"),
            self._bet("BENCH_PTS_O2_5", "player_prop", "over", "Benchy McBench Over 2.5 Points", 2.5, -110, 4.0, "BOS @ ATL"),
            self._bet("FUTURE_ML", "moneyline", "win", "LAL ML", None, 120, 5.0, "DEN @ LAL", game_date="2026-12-09"),
            {**self._bet("PARLAY_LOSS", "parlay", "3-leg parlay", "x", None, 800, 1.0, "BOS @ ATL"),
             "legs": ["2026-12-08_ATL_ML", "2026-12-08_TATUM_REB_U7_5", "2026-12-08_JJ_REB_U9_5"]},
            {**self._bet("PARLAY_PUSH", "parlay", "3-leg parlay", "y", None, 500, 1.0, "BOS @ ATL"),
             "legs": ["2026-12-08_ATL_ML", "2026-12-08_CAM_AST_O6_5", "2026-12-08_BENCH_PTS_O2_5"],
             "decimal_odds": 6.0},
            {**self._bet("PARLAY_PENDING", "parlay", "2-leg parlay", "z", None, 300, 1.0, "x"),
             "legs": ["2026-12-08_ATL_ML", "2026-12-09_FUTURE_ML"]},
            {**self._bet("ALREADY", "moneyline", "win", "ATL ML", None, 156, 7.0, "BOS @ ATL"),
             "status": "LOSS", "profit_loss": -7.0, "actual_result": "manual"},
        ]
        with open(self.ledger_path, "w") as f:
            json.dump({"bets": bets}, f)
        for b in bets:
            self.conn.execute(
                "INSERT INTO user_bets (bet_type, game_id, team_or_player, stake, odds, actual_result, profit_loss)"
                " VALUES (?, ?, ?, ?, ?, ?, ?)",
                (b["bet_type"], b["bet_id"], b["selection"], b["stake"], b["odds"],
                 None if b["status"] == "PENDING" else b["status"].lower(), b.get("profit_loss")),
            )
        self.conn.commit()

    def tearDown(self):
        self.conn.close()
        self.tmp.cleanup()

    @staticmethod
    def _bet(key, btype, pick, selection, line, odds, stake, matchup, game_date="2026-12-08", **extra):
        return {"bet_id": f"{game_date}_{key}", "game_date": game_date, "matchup": matchup, "bet_type": btype,
                "pick_type": pick, "selection": selection, "line": line, "odds": odds, "stake": stake,
                "status": "PENDING", "actual_result": None, "profit_loss": None, **extra}

    def _ledger(self):
        with open(self.ledger_path) as f:
            return {b["bet_id"]: b for b in json.load(f)["bets"]}

    def test_settles_all_market_types(self):
        summary = settle_pending_bets(conn=self.conn, ledger_path=self.ledger_path, verbose=False)
        bets = self._ledger()
        expect = {
            "2026-12-08_ATL_ML": ("WIN", 14.0),                 # to_pay - stake
            "2026-12-08_TATUM_REB_U7_5": ("WIN", 12.96),       # 12 * 1.08
            "2026-12-08_JJ_REB_U9_5": ("LOSS", -13.0),         # 10 reb vs under 9.5
            "2026-12-08_BOS_SPREAD": ("PUSH", 0.0),            # lost by 6 with +6 -> push
            "2026-12-08_SAS_SPREAD": ("WIN", 9.09),            # won by 2 > 1.5
            "2026-12-08_CAM_AST_O6_5": ("WIN", 5.75),
            "2026-12-08_BENCH_PTS_O2_5": ("PUSH", 0.0),        # DNP -> void
            "2026-12-08_PARLAY_LOSS": ("LOSS", -1.0),
        }
        for bet_id, (status, pl) in expect.items():
            self.assertEqual(bets[bet_id]["status"], status, bet_id)
            self.assertAlmostEqual(bets[bet_id]["profit_loss"], pl, places=2, msg=bet_id)
        # Push leg drops out: ATL (2.56) x Cam (2.15) reduced parlay
        push_parlay = bets["2026-12-08_PARLAY_PUSH"]
        self.assertEqual(push_parlay["status"], "WIN")
        self.assertAlmostEqual(push_parlay["profit_loss"], round(american_to_decimal(156) * american_to_decimal(115) - 1, 2), places=2)
        self.assertEqual(bets["2026-12-09_FUTURE_ML"]["status"], "PENDING")
        self.assertEqual(bets["2026-12-08_PARLAY_PENDING"]["status"], "PENDING")
        self.assertEqual(summary["pending"], 2)
        self.assertEqual(summary["settled"], 9)

    def test_does_not_touch_settled_bets_or_stakes(self):
        before = self._ledger()
        settle_pending_bets(conn=self.conn, ledger_path=self.ledger_path, verbose=False)
        after = self._ledger()
        self.assertEqual(after["2026-12-08_ALREADY"], before["2026-12-08_ALREADY"])
        for bet_id in before:
            self.assertEqual(after[bet_id]["stake"], before[bet_id]["stake"])
        row = self.conn.execute(
            "SELECT actual_result, profit_loss FROM user_bets WHERE game_id = '2026-12-08_ALREADY'"
        ).fetchone()
        self.assertEqual(row, ("loss", -7.0))
        # Idempotent: a second run settles nothing
        again = settle_pending_bets(conn=self.conn, ledger_path=self.ledger_path, verbose=False)
        self.assertEqual(again["settled"], 0)

    def test_prop_stays_pending_until_box_score_is_synced(self):
        # Final score is in, but that game's box score hasn't been synced yet.
        self.conn.execute(
            "INSERT INTO game_results (game_id, game_date, home_team, away_team, home_score, away_score, winner)"
            " VALUES ('espn_12', '2026-12-08', 'LAL', 'DEN', 120, 110, 'LAL')"
        )
        self.conn.commit()
        with open(self.ledger_path) as f:
            ledger = json.load(f)
        ledger["bets"] = [self._bet("MURRAY_PTS_O20_5", "player_prop", "over",
                                    "Jamal Murray Over 20.5 Points", 20.5, -110, 5.0, "DEN @ LAL")]
        with open(self.ledger_path, "w") as f:
            json.dump(ledger, f)
        summary = settle_pending_bets(conn=self.conn, ledger_path=self.ledger_path, verbose=False)
        self.assertEqual(summary["settled"], 0)
        self.assertEqual(self._ledger()["2026-12-08_MURRAY_PTS_O20_5"]["status"], "PENDING")

    def test_user_bets_mirrored(self):
        settle_pending_bets(conn=self.conn, ledger_path=self.ledger_path, verbose=False)
        rows = dict(self.conn.execute(
            "SELECT game_id, actual_result FROM user_bets WHERE resolved_at IS NOT NULL"
        ).fetchall())
        self.assertEqual(rows["2026-12-08_ATL_ML"], "win")
        self.assertEqual(rows["2026-12-08_JJ_REB_U9_5"], "loss")
        self.assertEqual(rows["2026-12-08_BENCH_PTS_O2_5"], "push")
        self.assertNotIn("2026-12-09_FUTURE_ML", rows)
        stake = self.conn.execute("SELECT stake FROM user_bets WHERE game_id = '2026-12-08_ATL_ML'").fetchone()[0]
        self.assertEqual(stake, 9.0)

    def test_temp_ledger_does_not_touch_account(self):
        account_path = os.path.join(self.tmp.name, "account.json")
        with unittest.mock.patch.object(account, "ACCOUNT_PATH", account_path):
            settle_pending_bets(conn=self.conn, ledger_path=self.ledger_path, verbose=False)
        self.assertFalse(os.path.exists(account_path))

    def test_account_path_applies_settled_bets(self):
        account_path = os.path.join(self.tmp.name, "account.json")
        account.set_balance(100.0, "deposit", path=account_path, ledger_bets=[])
        summary = settle_pending_bets(conn=self.conn, ledger_path=self.ledger_path,
                                      verbose=False, account_path=account_path)
        self.assertEqual(summary["settled"], 9)
        with open(self.ledger_path) as f:
            bets = json.load(f)["bets"]
        settled_pnl = round(sum(float(b.get("profit_loss") or 0.0) for b in bets
                                if b["status"] in ("WIN", "LOSS", "PUSH")), 2)
        self.assertAlmostEqual(account.get_balance(account_path), 100.0 + settled_pnl, places=2)
        self.assertAlmostEqual(summary["account_applied"], settled_pnl, places=2)
        again = settle_pending_bets(conn=self.conn, ledger_path=self.ledger_path,
                                    verbose=False, account_path=account_path)
        self.assertEqual(again["account_applied"], 0)


class PerformanceLogTests(unittest.TestCase):
    def _bet(self, game_date, key, status, stake, pnl, selection):
        return {
            "bet_id": f"{game_date}_{key}", "game_date": game_date, "selection": selection,
            "bet_type": "moneyline", "matchup": "BOS @ ATL", "odds": 150, "stake": stake,
            "status": status, "actual_result": "won by 4" if status == "WIN" else None,
            "profit_loss": pnl, "model_prob": 0.45, "model_ev": 0.12,
        }

    def test_logs_only_the_requested_slate_and_replaces_on_rerun(self):
        from model import daily_bet_tracker as dbt

        bets = [
            self._bet("2026-12-07", "A", "WIN", 10, 15, "ATL ML"),
            self._bet("2026-12-07", "B", "LOSS", 12, -12, "Tatum under 7.5"),
            self._bet("2026-12-07", "C", "PENDING", 5, None, "Late game ML"),
            self._bet("2026-12-06", "OLD", "WIN", 8, 8, "Older winner"),
        ]
        with tempfile.TemporaryDirectory() as tmp:
            ledger_path = os.path.join(tmp, "bet_tracker.json")
            log_path = os.path.join(tmp, "bet_performance_log.json")
            with open(ledger_path, "w") as f:
                json.dump({"bets": bets}, f)
            with unittest.mock.patch.object(dbt, "TRACKER_PATH", ledger_path):
                first = dbt.log_previous_slate_results("2026-12-07", log_path=log_path, verbose=False)
                bets[0]["profit_loss"] = 16
                with open(ledger_path, "w") as f:
                    json.dump({"bets": bets}, f)
                second = dbt.log_previous_slate_results("2026-12-07", log_path=log_path, verbose=False)
            self.assertEqual([b["selection"] for b in first["bets"]], ["ATL ML", "Tatum under 7.5", "Late game ML"])
            self.assertEqual(first["day"]["record"], "1-1")
            self.assertEqual(first["day"]["pending"], 1)
            self.assertEqual(first["day"]["pending_stake"], 5.0)
            self.assertEqual(first["day"]["net_profit_loss"], 3.0)
            self.assertEqual(first["running"]["net_profit_loss"], 11.0)
            self.assertEqual(second["day"]["net_profit_loss"], 4.0)
            text = dbt.format_slate_result(second)
            self.assertIn("ATL ML", text)
            self.assertIn("won by 4", text)
            self.assertIn("pending", text)
            with open(log_path) as f:
                entries = json.load(f)["entries"]
            self.assertEqual(len(entries), 1)
            self.assertEqual(entries[0]["slate_date"], "2026-12-07")
            self.assertEqual(entries[0]["day"]["net_profit_loss"], 4.0)

    def test_empty_slate_is_still_logged(self):
        from model import daily_bet_tracker as dbt

        with tempfile.TemporaryDirectory() as tmp:
            ledger_path = os.path.join(tmp, "bet_tracker.json")
            log_path = os.path.join(tmp, "bet_performance_log.json")
            with open(ledger_path, "w") as f:
                json.dump({"bets": []}, f)
            with unittest.mock.patch.object(dbt, "TRACKER_PATH", ledger_path):
                record = dbt.log_previous_slate_results("2026-12-07", log_path=log_path, verbose=False)
            self.assertEqual(record["bets"], [])
            self.assertEqual(record["day"]["net_profit_loss"], 0.0)
            self.assertIn("No real bets", dbt.format_slate_result(record))

    def test_unlogged_and_previously_pending_slates_are_backfilled(self):
        from model import daily_bet_tracker as dbt

        bets = [
            self._bet("2026-12-05", "A", "WIN", 10, 5, "Missed day"),
            self._bet("2026-12-06", "B", "LOSS", 10, -10, "Already logged"),
            self._bet("2026-12-07", "C", "WIN", 10, 9, "Was pending"),
            self._bet("2026-12-09", "D", "PENDING", 10, None, "Tonight"),
        ]
        with tempfile.TemporaryDirectory() as tmp:
            ledger_path = os.path.join(tmp, "bet_tracker.json")
            log_path = os.path.join(tmp, "bet_performance_log.json")
            with open(ledger_path, "w") as f:
                json.dump({"bets": bets}, f)
            with open(log_path, "w") as f:
                json.dump({"entries": [
                    {"slate_date": "2026-12-06", "day": {"pending": 0}, "bets": [], "marker": "keep"},
                    {"slate_date": "2026-12-07", "day": {"pending": 1}, "bets": []},
                ]}, f)
            with unittest.mock.patch.object(dbt, "TRACKER_PATH", ledger_path):
                records = dbt.log_unlogged_slates(log_path=log_path, through_date="2026-12-08", verbose=False)
            self.assertEqual([r["slate_date"] for r in records], ["2026-12-05", "2026-12-07", "2026-12-08"])
            with open(log_path) as f:
                entries = {e["slate_date"]: e for e in json.load(f)["entries"]}
            self.assertEqual(sorted(entries), ["2026-12-05", "2026-12-06", "2026-12-07", "2026-12-08"])
            self.assertEqual(entries["2026-12-06"].get("marker"), "keep")
            self.assertEqual(entries["2026-12-07"]["day"]["pending"], 0)
            self.assertEqual(entries["2026-12-07"]["day"]["net_profit_loss"], 9.0)
            self.assertNotIn("2026-12-09", entries)
            # Running totals are point-in-time: Dec 5 excludes later slates.
            self.assertEqual(entries["2026-12-05"]["running"]["net_profit_loss"], 5.0)
            self.assertEqual(entries["2026-12-07"]["running"]["net_profit_loss"], 4.0)
            self.assertFalse(os.path.exists(log_path + ".tmp"))

    def test_legacy_resolver_skips_user_bets_when_ledger_unreadable(self):
        from model import outcome_tracker

        with unittest.mock.patch.object(outcome_tracker, "get_user_bets") as get_bets, \
                unittest.mock.patch.object(outcome_tracker, "get_connection", lambda: sqlite3.connect(":memory:")), \
                unittest.mock.patch.object(outcome_tracker, "_ledger_bet_ids", return_value=None):
            get_bets.return_value = pd.DataFrame([{"id": 1, "game_id": "2026-12-08_ATL_ML"}])
            self.assertEqual(outcome_tracker.resolve_user_pending_bets()["resolved"], 0)

    def test_legacy_resolver_skips_ledger_rows(self):
        from model import outcome_tracker

        with tempfile.TemporaryDirectory() as tmp:
            db_path = os.path.join(tmp, "t.db")
            conn = sqlite3.connect(db_path)
            create_tables(conn)
            conn.execute(
                "INSERT INTO game_results (game_id, game_date, home_team, away_team, home_score, away_score, winner)"
                " VALUES ('espn_10', '2026-12-08', 'ATL', 'BOS', 110, 104, 'ATL')"
            )
            conn.execute(
                "INSERT INTO user_bets (bet_type, game_id, team_or_player, stake, odds, placed_at)"
                " VALUES ('moneyline', '2026-12-08_ATL_ML', 'ATL ML', 9, 156, '2026-12-08T14:57:00')"
            )
            conn.commit()
            conn.close()
            with unittest.mock.patch.object(outcome_tracker, "get_connection", lambda: sqlite3.connect(db_path)), \
                    unittest.mock.patch.object(outcome_tracker, "_ledger_bet_ids", return_value={"2026-12-08_ATL_ML"}):
                result = outcome_tracker.resolve_user_pending_bets()
            self.assertEqual(result["resolved"], 0)
            conn = sqlite3.connect(db_path)
            row = conn.execute("SELECT actual_result, resolved_at FROM user_bets").fetchone()
            conn.close()
            self.assertEqual(row, (None, None))

    def test_ledger_performance_groups_real_bets(self):
        from model import daily_bet_tracker as dbt

        bets = [
            self._bet("2026-12-06", "A", "WIN", 10, 7, "SAC +14.5"),
            self._bet("2026-12-06", "B", "LOSS", 5, -5, "Parlay"),
            self._bet("2026-12-07", "C", "WIN", 9.54, 8.46, "Nembhard U2.5"),
            self._bet("2026-12-08", "D", "PENDING", 9, None, "ATL ML"),
        ]
        bets[0]["bet_type"] = "spread"
        bets[1]["bet_type"] = "parlay"
        bets[2]["bet_type"] = "player_prop"
        perf = dbt.ledger_performance(bets)
        self.assertEqual(perf["totals"]["record"], "2-1")
        self.assertAlmostEqual(perf["totals"]["net_profit_loss"], 10.46)
        self.assertAlmostEqual(perf["totals"]["win_rate"], 2 / 3)
        self.assertEqual([r["Slate"] for r in perf["by_slate"]], ["2026-12-06", "2026-12-07", "2026-12-08"])
        self.assertEqual(perf["by_slate"][2]["Pending"], 1)
        self.assertEqual([r["Type"] for r in perf["by_type"]], ["Moneyline", "Spread", "Player prop", "Parlay"])
        self.assertEqual([c["cumulative_profit"] for c in perf["cumulative"]], [7.0, 2.0, 10.46])
        self.assertEqual([p["selection"] for p in perf["pending"]], ["ATL ML"])
        self.assertEqual(perf["settled"][0]["Bet"], "Nembhard U2.5")  # newest first

    def test_settle_flag_logs_previous_slate(self):
        from model import daily_bet_tracker as dbt

        with unittest.mock.patch.object(daily_card, "settle_pending_bets") as settle, \
                unittest.mock.patch.object(daily_card, "build_daily_card", return_value={}), \
                unittest.mock.patch.object(daily_card, "render_card_markdown", return_value="card"), \
                unittest.mock.patch.object(dbt, "log_unlogged_slates", return_value=[]) as log:
            self.assertEqual(daily_card.main(["--settle"]), 0)
        settle.assert_called_once()
        log.assert_called_once()

        with unittest.mock.patch.object(daily_card, "settle_pending_bets") as settle, \
                unittest.mock.patch.object(daily_card, "build_daily_card", return_value={}), \
                unittest.mock.patch.object(daily_card, "render_card_markdown", return_value="card"), \
                unittest.mock.patch.object(dbt, "log_unlogged_slates") as log:
            self.assertEqual(daily_card.main([]), 0)
        settle.assert_not_called()
        log.assert_not_called()

        # Morning job: settle + log only, no card.
        with unittest.mock.patch.object(daily_card, "settle_pending_bets") as settle, \
                unittest.mock.patch.object(daily_card, "build_daily_card") as build, \
                unittest.mock.patch.object(dbt, "log_unlogged_slates", return_value=[]) as log:
            self.assertEqual(daily_card.main(["--settle", "--no-card"]), 0)
        settle.assert_called_once()
        log.assert_called_once()
        build.assert_not_called()

        # Sync errors are printed and make the run exit non-zero; settle still runs.
        with unittest.mock.patch("model.espn_sync.sync_espn_season",
                                 return_value={"errors": ["BOS schedule: timeout"]}), \
                unittest.mock.patch.object(daily_card, "settle_pending_bets") as settle, \
                unittest.mock.patch.object(daily_card, "build_daily_card") as build, \
                unittest.mock.patch.object(dbt, "log_unlogged_slates", return_value=[]):
            self.assertEqual(daily_card.main(["--sync", "--settle", "--no-card"]), 1)
        settle.assert_called_once()
        build.assert_not_called()


if __name__ == "__main__":
    unittest.main()
