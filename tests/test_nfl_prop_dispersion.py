from io import StringIO

import numpy as np
import pandas as pd
import unittest
from scipy.stats import gamma, nbinom, poisson

from model.nfl.prop_dispersion import evaluate_market, interval, probabilities, read_folds


def replay(n=250, outcome=5):
    rows = pd.DataFrame({
        "season": [2021] * n + [2022, 2022, 2023],
        "week": 1, "market": "Receptions", "mu": 5., "r": 1.,
        "usage": [6.] * n + [6., 5.99, 6.],
        "y": [5] * n + [outcome, 0, outcome],
    })
    return evaluate_market("Receptions", rows.iloc[::-1])["yearly"]


class TestDispersion(unittest.TestCase):
    def test_prior_only_and_low_usage_unchanged(self):
        years = replay()
        assert years["2021"]["multiplier"] == 1
        assert years["2021"]["all"]["brier_delta_ci95"] == [0, 0]
        fold = years["2022"]
        assert fold["prior_high_n"] == 250
        assert fold["multiplier"] == replay(outcome=0)["2022"]["multiplier"] == 3
        assert fold["high"]["n"] == 1
        change = fold["high"]["delta"]["brier"]
        assert change < 0
        self.assertAlmostEqual(fold["all"]["delta"]["brier"], change / 2)
        assert replay(249)["2022"]["multiplier"] == 1


    def test_survival_probabilities(self):
        lines = np.array([2.5, 4.5])
        rows = pd.DataFrame(dict(market="Receptions", mu=[4., 4.], r=[2., np.nan]))
        p = probabilities(rows, lines, 2)
        np.testing.assert_allclose(p[0], nbinom.sf([2, 4], 4, .5))
        np.testing.assert_allclose(p[1], poisson.sf([2, 4], 4))
        yards = pd.DataFrame([dict(market="Rushing Yards", shape_k=2, mu_pos=40, p_pos=.8)])
        np.testing.assert_allclose(probabilities(yards, lines, 2)[0],
                                   .8 * gamma.sf(lines, 4, scale=10))


    def test_week_interval_keeps_pairs_and_seasons(self):
        weeks = np.array([[2021, 1], [2021, 1], [2022, 1]])
        differences = np.array([-.5, .3, .2])
        result = interval(weeks, differences)
        np.testing.assert_allclose(result, [-.1, .2])
        assert result == interval(weeks, differences)


    def test_invalid_folds(self):
        header = "season,week,game_id,player_id,market,usage,y,mu,r,p_pos,mu_pos,shape_k\n"
        row = "2021,1,g,p,Receptions,6,4,5,,,,\n"
        assert read_folds(StringIO(header + row)).r.isna().all()
        with self.assertRaisesRegex(ValueError, "Duplicate"):
            read_folds(StringIO(header + row * 2))
        with self.assertRaises(ValueError):
            read_folds(StringIO(header + row.replace(",5,", ",inf,")))

    def test_line_scores_and_sensitivity(self):
        rows = pd.DataFrame(dict(
            season=[2021] * 250 + [2022], week=1, market="Receptions",
            mu=5., r=1., usage=6., y=5.))
        report = evaluate_market("Receptions", rows)["overall"]["high"]
        delta = report["delta"]
        self.assertAlmostEqual(np.mean(list(delta["brier_by_line"].values())), delta["brier"])
        self.assertLess(report["sensitivity_ci95_100000"][0], 0)
        self.assertEqual(report["sensitivity_ci95_100000"][1], 0)

    def test_yardage_cutoffs_and_future_outcomes(self):
        for market, cutoff in (("Rushing Yards", 12), ("Receiving Yards", 6)):
            rows = pd.DataFrame(dict(
                season=[2021] * 250 + [2022, 2022, 2023], week=1, market=market,
                p_pos=.9, mu_pos=55., shape_k=2., usage=[cutoff] * 251 + [cutoff-.01, cutoff],
                y=55.))
            before = evaluate_market(market, rows)["yearly"]["2022"]
            self.assertEqual(before["high"]["n"], 1)
            rows.loc[rows.season == 2023, "y"] = 0
            self.assertEqual(before, evaluate_market(market, rows)["yearly"]["2022"])
            self.assertAlmostEqual(before["high"]["delta"]["logloss"],
                                   np.mean(list(before["high"]["delta"]["logloss_by_line"].values())))
