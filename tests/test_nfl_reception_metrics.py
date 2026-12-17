"""Tests for the prospective receptions accuracy/paper metrics."""
import json
import math
import os
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from model.nfl.reception_metrics import PROB_FLOOR, compare, grade

WIN_110 = 100.0 / 110.0


def row(**overrides):
    values = dict(
        season=2024,
        week=1,
        game_id="2024_01_AAA_BBB",
        player_id="player",
        line=4.5,
        actual=5,
        base_over=0.6,
        base_under=0.4,
        base_push=0.0,
        shadow_over=0.6,
        shadow_under=0.4,
        shadow_push=0.0,
        real_quote=1,
        over_price=-110,
        under_price=-110,
    )
    values.update(overrides)
    return values


def rows(count, **overrides):
    return [row(week=index + 1, player_id="p%d" % index, **overrides) for index in range(count)]


class TestGrade(unittest.TestCase):
    def test_winning_over_ticket_and_ev(self):
        result = grade(row())
        for model in ("base", "shadow"):
            self.assertAlmostEqual(result.pop(model + "_brier"), .16)
            self.assertAlmostEqual(result.pop(model + "_log_loss"), -math.log(.6))
        self.assertEqual(result, {
            "outcome": "over",
            "base_side": "over",
            "shadow_side": "over",
            "base_ev": 0.6 * WIN_110 - 0.4,
            "shadow_ev": 0.6 * WIN_110 - 0.4,
            "base_profit": WIN_110,
            "shadow_profit": WIN_110,
        })

    def test_winning_under_ticket(self):
        result = grade(row(actual=3, base_over=0.2, base_under=0.8,
                           shadow_over=0.2, shadow_under=0.8))
        self.assertEqual(result["outcome"], "under")
        self.assertEqual(result["base_side"], "under")
        self.assertEqual(result["base_profit"], WIN_110)

    def test_losing_ticket_is_one_unit(self):
        result = grade(row(actual=3))
        self.assertEqual(result["base_side"], "over")
        self.assertEqual(result["base_profit"], -1.0)

    def test_push_returns_stake(self):
        result = grade(row(line=5, actual=5, base_over=0.6, base_under=0.2,
                           base_push=0.2, shadow_over=0.6, shadow_under=0.2,
                           shadow_push=0.2, over_price=100))
        self.assertEqual(result["outcome"], "push")
        self.assertEqual(result["base_side"], "over")
        self.assertEqual(result["base_profit"], 0.0)

    def test_ev_is_push_aware(self):
        result = grade(row(base_over=0.5, base_under=0.3, base_push=0.2))
        self.assertAlmostEqual(result["base_ev"], 0.5 * WIN_110 - 0.3)
        self.assertEqual(result["base_side"], "over")

    def test_pass_has_nonpositive_best_ev(self):
        result = grade(row(base_over=0.5, base_under=0.5))
        self.assertEqual(result["base_side"], "pass")
        self.assertLess(result["base_ev"], 0)
        self.assertEqual(result["base_profit"], 0.0)

    def test_missing_or_invalid_prices_pass_without_ev(self):
        for price in (None, "", 0, -99, 99, float("nan"), float("inf")):
            with self.subTest(price=price):
                result = grade(row(over_price=price))
                self.assertEqual(result["base_side"], "pass")
                self.assertIsNone(result["base_ev"])
                self.assertEqual(result["base_profit"], 0.0)
        result = grade(row(under_price=None, base_over=0.99, base_under=0.01))
        self.assertEqual(result["base_side"], "pass")
        self.assertIsNone(result["base_ev"])

    def test_estimated_quote_is_not_bet(self):
        result = grade(row(real_quote=0, base_over=0.99, base_under=0.01))
        self.assertEqual(result["base_side"], "pass")
        self.assertIsNone(result["base_ev"])
        self.assertEqual(result["base_profit"], 0.0)

    def test_missing_real_quote_excluded(self):
        values = row()
        values.pop("real_quote")
        self.assertEqual(grade(values)["base_side"], "pass")


class TestCompare(unittest.TestCase):
    def test_exact_metrics(self):
        result = compare([row()])
        self.assertEqual(result["n"], 1)
        base = result["base"]
        self.assertAlmostEqual(base["brier"], 0.5 * ((0.6 - 1) ** 2 + 0.4 ** 2))
        self.assertAlmostEqual(base["log_loss"], -math.log(0.6))
        self.assertAlmostEqual(base["bias_over"], 0.6 - 1.0)
        self.assertEqual((base["bets"], base["wins"], base["losses"], base["pushes"]),
                         (1, 1, 0, 0))
        self.assertAlmostEqual(base["units"], WIN_110)
        self.assertAlmostEqual(base["roi"], WIN_110)
        self.assertAlmostEqual(result["brier_delta"], 0.0)
        self.assertAlmostEqual(result["log_loss_delta"], 0.0)
        self.assertAlmostEqual(result["units_delta"], 0.0)

    def test_half_line_brier_matches_binary_brier(self):
        result = compare([row(base_over=0.7, base_under=0.3,
                              shadow_over=0.4, shadow_under=0.6)])
        self.assertAlmostEqual(result["base"]["brier"], 0.09)
        self.assertAlmostEqual(result["shadow"]["brier"], 0.5 * (0.6 ** 2 + 0.6 ** 2))

    def test_three_class_brier_and_push_settlement(self):
        values = row(line=5, actual=5, base_over=0.6, base_under=0.2,
                     base_push=0.2, shadow_over=0.6, shadow_under=0.2,
                     shadow_push=0.2, over_price=100)
        result = compare([values])
        base = result["base"]
        self.assertAlmostEqual(base["brier"], 0.5 * (0.6 ** 2 + 0.2 ** 2 + 0.8 ** 2))
        self.assertAlmostEqual(base["log_loss"], -math.log(0.2))
        self.assertAlmostEqual(base["bias_over"], 0.6)
        self.assertEqual((base["bets"], base["wins"], base["losses"], base["pushes"]),
                         (1, 0, 0, 1))
        self.assertEqual(base["units"], 0.0)
        self.assertEqual(base["roi"], 0.0)

    def test_no_bets_has_null_roi(self):
        result = compare([row(base_over=0.5, base_under=0.5,
                              shadow_over=0.5, shadow_under=0.5)])
        for model in ("base", "shadow"):
            self.assertEqual(result[model]["bets"], 0)
            self.assertEqual(result[model]["units"], 0.0)
            self.assertIsNone(result[model]["roi"])

    def test_missing_prices_do_not_create_returns(self):
        result = compare([row(over_price=None, under_price=-110)])
        self.assertEqual(result["base"]["bets"], 0)
        self.assertIsNone(result["base"]["roi"])
        self.assertEqual(result["units_delta"], 0.0)
        self.assertIsNone(result["units_ci95"])

    def test_estimated_quotes_are_scored_but_not_bet(self):
        result = compare([row(real_quote=0)])
        self.assertEqual(result["n"], 1)
        self.assertAlmostEqual(result["base"]["brier"], 0.16)
        self.assertEqual(result["base"]["bets"], 0)
        self.assertIsNone(result["base"]["roi"])
        self.assertEqual(result["base"]["units"], 0.0)

    def test_log_loss_uses_probability_floor(self):
        result = compare([row(base_over=0.0, base_under=1.0),
                          row(week=2, base_over=0.0, base_under=1.0)])
        self.assertAlmostEqual(result["base"]["log_loss"], -math.log(PROB_FLOOR))

    def test_shadow_delta_is_shadow_minus_base(self):
        # Base always passes; shadow bets the over and wins every time.
        values = rows(8, base_over=0.5, base_under=0.5,
                      shadow_over=0.8, shadow_under=0.2)
        result = compare(values)
        self.assertAlmostEqual(result["base"]["units"], 0.0)
        self.assertAlmostEqual(result["shadow"]["units"], 8 * WIN_110)
        # Profit deltas are per real opportunity, not a total.
        self.assertAlmostEqual(result["units_delta"], WIN_110)
        self.assertAlmostEqual(result["brier_delta"], 0.04 - 0.25)
        self.assertAlmostEqual(result["log_loss_delta"], -math.log(0.8) + math.log(0.5))
        self.assertEqual(result["brier_ci95"], [-0.21, -0.21])
        self.assertEqual(result["units_ci95"], [WIN_110, WIN_110])

    def test_passes_count_in_profit_per_opportunity(self):
        # Two passes and two wins: (0 + 0 + w + w) / 4, not w.
        base = [row(week=index + 1, base_over=0.5, base_under=0.5,
                    shadow_over=0.5, shadow_under=0.5) for index in range(2)]
        shadow = [row(week=index + 3, base_over=0.5, base_under=0.5,
                      shadow_over=0.8, shadow_under=0.2) for index in range(2)]
        result = compare(base + shadow)
        self.assertAlmostEqual(result["units_delta"], 2 * WIN_110 / 4)
        self.assertEqual(result["shadow"]["bets"], 2)

    def test_bootstrap_is_deterministic_and_needs_eight_clusters(self):
        values = rows(7)
        result = compare(values)
        self.assertIsNone(result["brier_ci95"])
        self.assertIsNone(result["units_ci95"])
        self.assertEqual(result, compare(values))

        eight = compare(rows(8))
        self.assertIsNotNone(eight["brier_ci95"])
        self.assertIsNotNone(eight["units_ci95"])
        self.assertEqual(eight, compare(rows(8)))

    def test_clusters_not_rows_gate_intervals(self):
        # Twelve rows but only seven season-weeks.
        values = [row(week=(index % 7) + 1, player_id="p%d" % index) for index in range(12)]
        result = compare(values)
        self.assertEqual(result["n"], 12)
        self.assertIsNone(result["brier_ci95"])
        self.assertIsNone(result["units_ci95"])

    def test_interval_is_json_strict_and_bounded(self):
        result = compare(rows(10))
        text = json.dumps(result, allow_nan=False)
        self.assertIn('"brier_ci95"', text)
        low, high = result["brier_ci95"]
        self.assertLessEqual(low, high)
        low, high = result["units_ci95"]
        self.assertLessEqual(low, high)

    def test_empty_input(self):
        result = compare([])
        self.assertEqual(result["n"], 0)
        self.assertEqual(result["base"]["bets"], 0)
        self.assertIsNone(result["base"]["roi"])
        self.assertEqual(result["base"]["brier"], 0.0)
        self.assertEqual(result["units_delta"], 0.0)
        self.assertIsNone(result["brier_ci95"])
        self.assertIsNone(result["units_ci95"])
        json.dumps(result, allow_nan=False)

    def test_result_keys_are_stable(self):
        result = compare([row()])
        self.assertEqual(set(result), {
            "n", "weeks", "opportunities", "different_decisions", "base", "shadow", "brier_delta", "brier_ci95",
            "log_loss_delta", "units_delta", "units_ci95",
        })
        self.assertEqual(set(result["base"]), {
            "brier", "log_loss", "bias_over", "bets", "wins", "losses",
            "pushes", "units", "roi",
        })
        self.assertEqual(set(grade(row())), {
            "outcome", "base_side", "shadow_side", "base_ev", "shadow_ev",
            "base_profit", "shadow_profit", "base_brier", "shadow_brier", "base_log_loss", "shadow_log_loss",
        })

    def test_invalid_outcome_inputs_raise(self):
        with self.assertRaises(ValueError):
            compare([row(line=None)])
        with self.assertRaises(ValueError):
            compare([row(base_over=None)])


if __name__ == "__main__":
    unittest.main()
