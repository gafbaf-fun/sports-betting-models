"""Unit tests for N-pick card sizing (no network, no files)."""

from itertools import combinations
import math
import time
import unittest

from model.daily_card import _combo_net, _verify_goal, american_to_decimal, compute_equal_payout_sizing, compute_stakes


def pick(selection, odds, model_prob, market_prob=None, **extra):
    return {"selection": selection, "odds": odds, "model_prob": model_prob,
            "market_prob": market_prob, **extra}


TYPICAL = [
    pick("MEM ML", 312, 0.321, 0.28),
    pick("Cam Spencer Under 6.5 Assists", 115, 0.612, 0.55),
    pick("Aaron Wiggins Under 14.5 Points", -114, 0.65, 0.60),
]


def _goal_holds(sz):
    n, k = sz["n"], sz["goal_k"]
    if k is None:
        return True
    stakes = [leg["stake"] for leg in sz["legs"]]
    decs = [leg["decimal_odds"] for leg in sz["legs"]]
    parlay_stake = sz["parlay_stake"] if k == n else 0.0
    for combo in combinations(range(n), k):
        if _combo_net(stakes, decs, parlay_stake, sz["bankroll"], combo) < sz["min_profit"] - 1e-9:
            return False
    return True


class ComputeStakesTests(unittest.TestCase):
    def test_equal_method_reproduces_legacy_stakes(self):
        legacy = compute_equal_payout_sizing(TYPICAL, bankroll=35.0, parlay_stake=1.0)
        equal = compute_stakes(TYPICAL, bankroll=35.0, parlay_stake=1.0, method="equal")
        self.assertEqual(equal["method_used"], "equal")
        self.assertEqual([l["stake"] for l in equal["legs"]], [l["stake"] for l in legacy["legs"]])
        self.assertEqual(equal["parlay"]["payout"], legacy["parlay"]["payout"])
        self.assertEqual(equal["min_2of3_net"], legacy["min_2of3_net"])
        for key in ("bankroll", "parlay_stake", "singles_budget", "equal_payout",
                    "all_win_net", "all_lose_net", "expected_net"):
            self.assertEqual(equal[key], legacy[key], key)

    def test_growth_respects_budget_floor_and_goal(self):
        sz = compute_stakes(TYPICAL, bankroll=35.0, parlay_stake=1.0, account_balance=200.0)
        self.assertEqual(sz["method_used"], "growth")
        self.assertIsNone(sz["fallback_reason"])
        self.assertEqual(round(sum(l["stake"] for l in sz["legs"]) + sz["parlay_stake"], 2), 35.0)
        for leg in sz["legs"]:
            self.assertGreaterEqual(leg["stake"], round(0.5 * leg["equal_stake"], 2) - 1e-9)
        self.assertIsNotNone(sz["goal_k"])
        self.assertTrue(sz["profit_guaranteed_at_goal"])
        self.assertTrue(_goal_holds(sz))

    def test_similar_edges_get_near_equal_stakes(self):
        picks = [pick(f"S{i}", -110, 0.58, 0.52) for i in range(3)]
        sz = compute_stakes(picks, account_balance=1000.0)
        self.assertEqual(sz["method_used"], "growth")
        stakes = [l["stake"] for l in sz["legs"]]
        self.assertLess(max(stakes) - min(stakes), 0.75, stakes)

    def test_bigger_edge_gets_more_stake(self):
        picks = [pick("Big", -110, 0.63, 0.52), pick("Small1", -110, 0.53, 0.52),
                 pick("Small2", -110, 0.53, 0.52)]
        sz = compute_stakes(picks, account_balance=1000.0)
        self.assertEqual(sz["method_used"], "growth")
        self.assertGreater(sz["legs"][0]["stake"], sz["legs"][1]["stake"] + 1.0)
        self.assertGreater(sz["legs"][0]["stake"], sz["legs"][2]["stake"] + 1.0)

    def test_falls_back_without_usable_account_balance(self):
        for balance in (None, 35.0, 20.0):
            sz = compute_stakes(TYPICAL, account_balance=balance)
            self.assertEqual(sz["method_used"], "equal")
            self.assertTrue(sz["fallback_reason"])
            self.assertEqual([l["stake"] for l in sz["legs"]],
                             [l["equal_stake"] for l in sz["legs"]])

    def test_falls_back_when_goal_is_infeasible(self):
        favorites = [pick(f"F{i}", -300, 0.8, 0.75) for i in range(3)]
        sz = compute_stakes(favorites, account_balance=1000.0)
        self.assertEqual(sz["method_used"], "equal")
        self.assertTrue(sz["fallback_reason"])
        self.assertIsNone(sz["goal_k"])
        self.assertFalse(sz["profit_guaranteed_at_goal"])

    def test_supports_n_2_3_5_8_and_is_fast(self):
        for n in (2, 3, 5, 8):
            picks = [pick(f"P{i}", -110, 0.60, 0.52) for i in range(n)]
            started = time.time()
            sz = compute_stakes(picks, bankroll=35.0, parlay_stake=1.0, account_balance=1000.0)
            elapsed = time.time() - started
            self.assertEqual(sz["n"], n)
            self.assertEqual(round(sum(l["stake"] for l in sz["legs"]) + sz["parlay_stake"], 2), 35.0)
            self.assertIn(sz["method_used"], ("growth", "equal"))
            self.assertTrue(_goal_holds(sz))
            if n == 8:
                self.assertLess(elapsed, 2.0, f"n=8 sizing took {elapsed:.2f}s")

    def test_goal_ladder_for_five_tries_two_then_three(self):
        picks = [pick(f"P{i}", -110, 0.58, 0.52) for i in range(5)]
        sz = compute_stakes(picks, account_balance=1000.0)
        self.assertEqual(sz["goal_ladder"], [2, 3])
        self.assertEqual(sz["goal_k"], 3)
        self.assertEqual(sz["method_used"], "growth")
        self.assertTrue(_goal_holds(sz))

    def test_min_winners_can_be_one_with_big_underdogs(self):
        dogs = [pick(f"D{i}", 250, 0.32, 0.28) for i in range(3)]
        sz = compute_stakes(dogs, bankroll=35.0, parlay_stake=1.0, method="equal")
        self.assertEqual(sz["min_winners_for_profit"], 1)
        for leg in sz["legs"]:
            self.assertGreater(leg["payout"] - sz["bankroll"], 0)

    def test_new_reporting_fields(self):
        sz = compute_stakes(TYPICAL, account_balance=200.0)
        for key in ("n", "method", "method_used", "fallback_reason", "account_balance",
                    "blend_weight", "min_profit", "goal_k", "goal_ladder",
                    "profit_guaranteed_at_goal", "min_winners_for_profit", "outcome_summary",
                    "expected_net_blended", "equal_payout_comparison"):
            self.assertIn(key, sz)
        self.assertEqual(len(sz["outcome_summary"]), sz["n"] + 1)
        self.assertEqual([row["label"] for row in sz["outcome_summary"]],
                         [f"{k}/{sz['n']}" for k in range(sz["n"], -1, -1)])
        for leg in sz["legs"]:
            for key in ("blended_prob", "equal_stake", "min_decimal_odds_goal"):
                self.assertIn(key, leg)
        comparison = sz["equal_payout_comparison"]
        self.assertEqual(len(comparison["stakes"]), sz["n"])
        self.assertEqual(len(comparison["outcome_summary"]), sz["n"] + 1)

    def test_growth_survives_cent_rounding_on_realistic_slates(self):
        # These used to fall back to equal stakes because rounding to cents tipped
        # the binding winner combination just under the $1 minimum.
        slates = [
            [pick("A", 110, 0.62, 0.46), pick("B", -110, 0.55, 0.50), pick("C", -125, 0.58, 0.53)],
            [pick(f"P{i}", odds, 0.61 - 0.02 * i, 0.55 - 0.02 * i)
             for i, odds in enumerate([-143, -118, -100, 105, 120, 135, 150, 165])],
        ]
        for picks in slates:
            sz = compute_stakes(picks, 35.0, 1.0, account_balance=103.0)
            self.assertEqual(sz["method_used"], "growth", sz["fallback_reason"])
            self.assertTrue(_goal_holds(sz))
            self.assertAlmostEqual(sum(l["stake"] for l in sz["legs"]) + sz["parlay_stake"], 35.0, places=2)
            self.assertGreaterEqual(sz["expected_net_blended"], sz["equal_payout_comparison"]["expected_net_blended"] - 0.01)

    def test_single_pick_still_works_for_legacy_wrapper(self):
        single = compute_equal_payout_sizing(TYPICAL[:1], bankroll=10.0, parlay_stake=1.0)
        self.assertEqual(single["parlay_stake"], 0.0)
        self.assertEqual(single["legs"][0]["stake"], 10.0)

    def test_knife_edge_goal_lands_on_lowest_rung(self):
        # Equal payout holds 2-of-5 by $1.01, but the growth solve used to reject
        # that rung after cent rounding and move up to 3-of-5.
        odds = [-120, 500, 200, 400, -250]
        picks = [pick(f"K{i}", o, 0.55, 0.50) for i, o in enumerate(odds)]
        sz = compute_stakes(picks, 100.0, 1.0, account_balance=203.0)
        self.assertEqual(sz["goal_k"], 2)
        self.assertEqual(sz["goal_ladder"], [2])
        self.assertTrue(_goal_holds(sz))
        self.assertIn(sz["method_used"], ("growth", "equal"))
        if sz["method_used"] == "equal":
            self.assertIn("equal payout does", sz["fallback_reason"])

    def test_blend_uses_raw_model_and_novig_market_probabilities(self):
        raw, novig = 0.70, 0.52
        picks = [
            pick("A", -110, 0.61, 0.55, raw_model_prob=raw, novig_market_prob=novig),
            pick("B", -110, 0.60, 0.54, raw_model_prob=0.68, novig_market_prob=0.51),
            pick("C", -110, 0.59, 0.53, raw_model_prob=0.67, novig_market_prob=0.50),
        ]
        sz = compute_stakes(picks, account_balance=1000.0)
        for leg, p in zip(sz["legs"], picks):
            expected = round(0.5 * p["raw_model_prob"] + 0.5 * p["novig_market_prob"], 4)
            self.assertAlmostEqual(leg["blended_prob"], expected, places=4)
            double_blended = round(0.5 * p["model_prob"] + 0.5 * p["market_prob"], 4)
            self.assertNotAlmostEqual(leg["blended_prob"], double_blended, places=4)

        # Without the pure/no-vig fields, the old model/market blend still applies.
        plain = [pick("A", -110, 0.61, 0.55), pick("B", -110, 0.60, 0.54),
                 pick("C", -110, 0.59, 0.53)]
        plain_sz = compute_stakes(plain, account_balance=1000.0)
        for leg, p in zip(plain_sz["legs"], plain):
            self.assertAlmostEqual(leg["blended_prob"],
                                   round(0.5 * p["model_prob"] + 0.5 * p["market_prob"], 4), places=4)

    def test_whole_dollars_integer_stakes_and_goal_across_grid(self):
        pool = [-300, -200, -150, -110, 110, 200, 300, 400]
        for n in range(2, 9):
            odds = [pool[(i + n) % len(pool)] for i in range(n)]
            picks = [pick(f"W{i}", o, 0.55, 0.50) for i, o in enumerate(odds)]
            for bankroll in (20.0, 35.0, 200.0):
                for parlay in (0.0, 1.0):
                    for acct in (103.0, 1000.0):
                        with self.subTest(n=n, bankroll=bankroll, parlay=parlay, acct=acct):
                            sz = compute_stakes(picks, bankroll, parlay,
                                                account_balance=acct, whole_dollars=True)
                            stakes = [leg["stake"] for leg in sz["legs"]]
                            budget = int(bankroll - parlay)
                            self.assertTrue(sz["whole_dollars"])
                            self.assertTrue(all(isinstance(s, int) for s in stakes), stakes)
                            self.assertTrue(all(s >= 1 for s in stakes), stakes)
                            self.assertEqual(sum(stakes), budget)
                            self.assertEqual(sz["singles_budget"], budget)
                            self.assertTrue(_goal_holds(sz), (sz["goal_k"], stakes))
                            for leg in sz["legs"]:
                                self.assertIsInstance(leg["equal_stake"], int)
                                floor = max(1, int(0.5 * leg["equal_stake"]))
                                self.assertGreaterEqual(leg["stake"], floor)
                            # Reporting is derived from the integer stakes shown.
                            self.assertEqual(sz["outcome_summary"][0]["k"], n)
                            self.assertEqual(sz["equal_payout_comparison"]["stakes"],
                                             [leg["equal_stake"] for leg in sz["legs"]])

    def test_whole_dollars_eight_leg_example_holds_goal(self):
        odds = [-300, -200, -150, -110, 110, 200, 300, 400]
        picks = [pick(f"E{i}", o, 0.55, 0.50) for i, o in enumerate(odds)]
        sz = compute_stakes(picks, 200.0, 1.0, account_balance=1000.0, whole_dollars=True)
        stakes = [leg["stake"] for leg in sz["legs"]]
        self.assertTrue(all(isinstance(s, int) for s in stakes), stakes)
        self.assertEqual(sum(stakes), 199)
        self.assertEqual(sz["goal_k"], 4)
        self.assertTrue(_goal_holds(sz))
        payouts = [leg["payout"] for leg in sz["legs"]]
        worst = min(sum(payouts[i] for i in combo) for combo in combinations(range(8), 4))
        self.assertGreaterEqual(round(worst - sz["bankroll"], 2), sz["min_profit"] - 1e-9)

    def test_whole_dollars_budget_too_small_raises(self):
        with self.assertRaises(ValueError) as ctx:
            compute_stakes(TYPICAL, bankroll=5.0, parlay_stake=3.0,
                           account_balance=1000.0, whole_dollars=True)
        self.assertIn("whole-dollar", str(ctx.exception))

    def test_whole_dollars_fractional_bankroll_rounds_parlay_and_adds_up(self):
        picks = [pick("A", -257, 0.45, 0.40), pick("B", 107, 0.30, 0.25), pick("C", -192, 0.50, 0.45)]
        sz = compute_stakes(picks, bankroll=35.5, parlay_stake=0.5, account_balance=200.0, whole_dollars=True)
        self.assertTrue(sz["whole_dollars"])
        # The fractional parlay (0.5) rounds half-up to a whole dollar.
        self.assertEqual(sz["parlay_stake"], 1.0)
        # Singles budget is floored, so the whole-dollar stakes add up to bankroll.
        self.assertEqual(sz["singles_budget"], 34.0)
        self.assertEqual(sz["bankroll"], 35.0)
        self.assertEqual(round(sz["singles_budget"] + sz["parlay_stake"], 2), sz["bankroll"])
        stakes = [leg["stake"] for leg in sz["legs"]]
        self.assertTrue(all(isinstance(s, int) for s in stakes), stakes)
        self.assertEqual(sum(stakes), 34)
        # Nets use the effective bankroll (budget + rounded parlay), not the raw 35.5.
        self.assertEqual(sz["all_lose_net"], -35.0)
        self.assertTrue(_goal_holds(sz))

    def test_whole_dollars_lower_bound_rounds_up_for_odd_equal_stakes(self):
        picks = [pick("A", -300, 0.80, 0.75), pick("B", -150, 0.65, 0.60)]
        sz = compute_stakes(picks, bankroll=20.0, parlay_stake=0.0,
                            account_balance=103.0, whole_dollars=True)
        self.assertTrue(sz["whole_dollars"])
        for leg in sz["legs"]:
            expected_floor = max(1, math.ceil(0.5 * leg["equal_stake"] - 1e-9))
            self.assertGreaterEqual(leg["stake"], expected_floor,
                                    (leg, expected_floor))
        # The -300 leg's equal stake is odd ($11), so its floor must be $6, not $5.
        odd_legs = [leg for leg in sz["legs"] if leg["equal_stake"] % 2 == 1]
        self.assertTrue(odd_legs, sz["legs"])
        for leg in odd_legs:
            self.assertGreaterEqual(leg["stake"], (leg["equal_stake"] + 1) // 2)

    def test_verify_goal_requires_profit_on_exact_payouts_too(self):
        decs = [american_to_decimal(-257), american_to_decimal(107), american_to_decimal(-192)]
        # Cent-rounded payouts clear the $1 goal on the worst 2-leg combo, but the
        # exact (stake × decimal) payout lands just under it: the goal must fail.
        self.assertFalse(_verify_goal([8, 5, 7], decs, 1.0, 20.0, 2, 1.0))
        # One dollar more on the binding leg clears the goal on both payout views.
        self.assertTrue(_verify_goal([8, 6, 7], decs, 1.0, 20.0, 2, 1.0))


if __name__ == "__main__":
    unittest.main()
