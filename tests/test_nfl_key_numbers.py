"""Unit tests for the NFL key-number engine, NFL config helpers, and NFL DB (no network)."""

import math
import os
import shutil
import sqlite3
import tempfile
import unittest

import numpy as np
import pandas as pd
from scipy.stats import norm

import config
from model.nfl import database as nfl_db
from model.nfl import key_numbers as kn
from model.nfl.config import (
    NFL_ABBREV_TO_TEAM,
    NFL_DIVISIONS,
    NFL_KEY_NUMBER_BAD_SIDE_BUFFER,
    NFL_STADIUMS,
    NFL_TEAM_ABBREV_MAP,
    NFL_TEAMS,
    ROOF_TYPES,
    haversine_miles,
    is_divisional_matchup,
    normalize_nfl_team_abbrev,
    timezone_diff,
)

STD = 13.5


def _sum3(d):
    return sum(d.values())


class TestMarginPmf(unittest.TestCase):
    def test_pmf_sums_to_one(self):
        for mu in (-14.0, -7.5, -3.0, 0.0, 1.5, 2.5, 6.5, 10.0, 21.0):
            for std in (8.0, 12.0, 13.5, 16.0):
                for weights in (None, {}):
                    p = kn.margin_pmf(mu, std, key_weights=weights)
                    self.assertEqual(len(p), 121)
                    self.assertAlmostEqual(p.sum(), 1.0, places=12)
                    self.assertTrue(np.all(p >= 0))

    def test_support_alignment(self):
        p = kn.margin_pmf(0.0, STD, max_margin=40)
        s = kn.margin_support(40)
        self.assertEqual(len(p), len(s))
        self.assertEqual(s[0], -40)
        self.assertEqual(s[-1], 40)

    def test_key_numbers_have_excess_mass(self):
        p = kn.margin_pmf(0.0, STD)
        s = kn.margin_support()
        at = lambda k: p[s == k][0]  # noqa: E731
        self.assertGreater(at(3), 2.5 * at(5))
        self.assertGreater(at(7), 1.8 * at(5))
        self.assertGreater(at(-3), 2.5 * at(-5))
        # Tie mass is small (~0.3-0.5%), not the ~3% a Normal would imply.
        self.assertLess(at(0), 0.008)
        self.assertGreater(at(0), 0.001)

    def test_string_keys_from_json_roundtrip(self):
        str_weights = {str(k): v for k, v in kn.DEFAULT_KEY_WEIGHTS.items()}
        np.testing.assert_allclose(kn.margin_pmf(2.5, STD, str_weights), kn.margin_pmf(2.5, STD))

    def test_invalid_std_raises(self):
        for bad in (0, -1, float("nan")):
            with self.assertRaises(ValueError):
                kn.margin_pmf(0.0, bad)


class TestSpreadCover(unittest.TestCase):
    def test_probs_sum_to_one(self):
        for mu in (-10, -3, 0, 2.5, 7):
            for line in (-7.0, -3.5, -3.0, -2.5, 0.0, 1.5, 3.0, 6.5, 10.0):
                self.assertAlmostEqual(_sum3(kn.spread_cover_probs(mu, line, STD)), 1.0, places=10)

    def test_symmetry(self):
        for mu in (-6.5, -2.0, 0.0, 1.0, 3.0, 9.5):
            for line in (-7.0, -3.5, -3.0, -1.5, 0.0, 2.5, 4.0, 10.5):
                a = kn.spread_cover_probs(mu, line, STD)
                b = kn.spread_cover_probs(-mu, -line, STD)
                self.assertAlmostEqual(a["home_cover"], b["away_cover"], places=12)
                self.assertAlmostEqual(a["away_cover"], b["home_cover"], places=12)
                self.assertAlmostEqual(a["push"], b["push"], places=12)

    def test_sign_convention(self):
        # Home favored by 7 in the model: laying -3 should cover more often than not.
        r = kn.spread_cover_probs(7.0, -3.0, STD)
        self.assertGreater(r["home_cover"], r["away_cover"])
        # Home getting +3.5 when model says home loses by 1: home covers more often.
        r = kn.spread_cover_probs(-1.0, 3.5, STD)
        self.assertGreater(r["home_cover"], 0.5)

    def test_cover_monotonic_in_line(self):
        lines = np.arange(-14.0, 14.5, 0.5)
        covers = [kn.spread_cover_probs(2.5, ln, STD)["home_cover"] for ln in lines]
        self.assertTrue(all(b >= a - 1e-12 for a, b in zip(covers, covers[1:])))

    def test_key_number_sensitivity(self):
        mu = 2.5
        cov = lambda ln: kn.spread_cover_probs(mu, ln, STD)["home_cover"]  # noqa: E731
        jump_3 = cov(-2.5) - cov(-3.5)
        jump_5 = cov(-4.5) - cov(-5.5)
        self.assertGreater(jump_3, 2.0 * jump_5)
        normal_jump_3 = norm.cdf((3.5 - mu) / STD) - norm.cdf((2.5 - mu) / STD)
        self.assertGreater(jump_3, 1.8 * normal_jump_3)
        # Half-point through 7 also matters much more than through 5.
        self.assertGreater(cov(-6.5) - cov(-7.5), 1.5 * jump_5)

    def test_push_mass_on_whole_numbers(self):
        for line in (-3.0, -7.0, 3.0, 7.0):
            push = kn.spread_cover_probs(2.5, line, STD)["push"]
            self.assertGreater(push, 0.04, line)
        # -3 push is far bigger than -5 push
        self.assertGreater(kn.spread_cover_probs(2.5, -3.0, STD)["push"],
                           2.5 * kn.spread_cover_probs(2.5, -5.0, STD)["push"])
        # Exact: push(-3.0) == P(margin == 3)
        p = kn.margin_pmf(2.5, STD)
        s = kn.margin_support()
        self.assertAlmostEqual(kn.spread_cover_probs(2.5, -3.0, STD)["push"], p[s == 3][0], places=12)

    def test_zero_push_on_half_points(self):
        for line in (-3.5, -7.5, -2.5, 0.5, 3.5, 10.5):
            self.assertEqual(kn.spread_cover_probs(1.0, line, STD)["push"], 0.0)

    def test_whole_number_line_partitions_half_point_neighbors(self):
        a = kn.spread_cover_probs(2.5, -3.0, STD)
        lo = kn.spread_cover_probs(2.5, -2.5, STD)
        hi = kn.spread_cover_probs(2.5, -3.5, STD)
        self.assertAlmostEqual(a["home_cover"], hi["home_cover"], places=12)
        self.assertAlmostEqual(a["away_cover"], lo["away_cover"], places=12)

    def test_moneyline_probs(self):
        ml = kn.moneyline_probs(3.0, STD)
        self.assertAlmostEqual(ml["home_win"] + ml["away_win"], 1.0, places=12)
        self.assertGreater(ml["home_win"], 0.55)
        even = kn.moneyline_probs(0.0, STD)
        self.assertAlmostEqual(even["home_win"], 0.5, places=10)


class TestTotals(unittest.TestCase):
    def test_sum_and_push(self):
        r = kn.total_probs(45.2, 45.0, 13.8)
        self.assertAlmostEqual(_sum3(r), 1.0, places=10)
        self.assertGreater(r["push"], 0.015)
        r_half = kn.total_probs(45.2, 45.5, 13.8)
        self.assertEqual(r_half["push"], 0.0)
        self.assertAlmostEqual(_sum3(r_half), 1.0, places=10)

    def test_integer_line_push_mass(self):
        for line in (44.0, 47.0):
            self.assertGreater(kn.total_probs(45.0, line, 13.8)["push"], 0.0)
        p = kn.total_pmf(45.0, 13.8)
        self.assertAlmostEqual(kn.total_probs(45.0, 47.0, 13.8)["push"], p[47], places=12)

    def test_direction(self):
        self.assertGreater(kn.total_probs(50.0, 44.5, 13.8)["over"], 0.6)
        self.assertGreater(kn.total_probs(40.0, 44.5, 13.8)["under"], 0.6)
        mid = kn.total_probs(44.5, 44.5, 13.8)
        # Near-even (support is truncated at 0, which nudges a sliver of mass to the over).
        self.assertAlmostEqual(mid["over"], mid["under"], places=2)

    def test_integer_weights_increase_push(self):
        base = kn.total_probs(44.0, 41.0, 13.8)["push"]
        weighted = kn.total_probs(44.0, 41.0, 13.8, integer_weights={41: 1.5})["push"]
        self.assertGreater(weighted, base * 1.3)


class TestEvAndDevig(unittest.TestCase):
    def test_push_aware_ev_basic(self):
        # Fair coin at -110 loses 4.545%
        self.assertAlmostEqual(kn.push_aware_ev(0.5, 0.5, -110), 0.5 * (100 / 110) - 0.5, places=12)
        # +150 with 45% win: 0.45*1.5 - 0.55
        self.assertAlmostEqual(kn.push_aware_ev(0.45, 0.55, 150), 0.125, places=12)

    def test_push_returns_stake(self):
        p_win, p_push = 0.48, 0.09
        p_loss = 1 - p_win - p_push
        ev = kn.push_aware_ev(p_win, p_loss, -110)
        self.assertAlmostEqual(ev, p_win * (100 / 110) - p_loss, places=12)
        # Pushes are NOT losses: EV is better than treating the push as a loss.
        self.assertGreater(ev, kn.push_aware_ev(p_win, 1 - p_win, -110))
        # Break-even at -110 ignoring pushes: win share of decided bets = 52.38%
        p_w = 0.5238095238095238 * (1 - p_push)
        self.assertAlmostEqual(kn.push_aware_ev(p_w, 1 - p_w - p_push, -110), 0.0, places=9)

    def test_push_aware_ev_invalid(self):
        with self.assertRaises(ValueError):
            kn.push_aware_ev(0.7, 0.5, -110)
        with self.assertRaises(ValueError):
            kn.push_aware_ev(0.5, 0.5, 0)
        for p_win, p_loss in ((float("nan"), 0.4), (0.4, float("inf")), (float("-inf"), 0.4)):
            with self.assertRaises(ValueError):
                kn.push_aware_ev(p_win, p_loss, -110)

    def test_american_odds_reject_nonfinite_and_short_prices(self):
        for bad in (float("nan"), float("inf"), float("-inf"), 0, 50, -50, 99, -99.9):
            with self.assertRaises(ValueError):
                kn.american_to_decimal(bad)
        self.assertAlmostEqual(kn.american_to_decimal(100), 2.0)
        self.assertAlmostEqual(kn.american_to_decimal(-100), 2.0)
        self.assertAlmostEqual(kn.american_to_decimal(-110), 1.0 + 100 / 110)

    def test_devig_sums_to_one(self):
        for a, b in ((-110, -110), (-150, 130), (-1000, 600), (250, -300), (-105, -115), (5000, -20000)):
            for method in ("power", "multiplicative"):
                pa, pb = kn.devig_two_way(a, b, method=method)
                self.assertAlmostEqual(pa + pb, 1.0, places=9)
                self.assertTrue(0 < pa < 1 and 0 < pb < 1)

    def test_devig_symmetric_market(self):
        self.assertEqual(tuple(round(x, 12) for x in kn.devig_two_way(-110, -110)), (0.5, 0.5))

    def test_devig_heavy_favorite(self):
        raw_fav = 1000 / 1100
        pf, pd_ = kn.devig_two_way(-1000, 600)
        mf, _ = kn.devig_two_way(-1000, 600, method="multiplicative")
        self.assertLess(pf, raw_fav)               # vig removed from the favorite
        self.assertGreater(pf, mf)                 # power puts more vig on the longshot
        self.assertAlmostEqual(pf, 0.8953, places=3)
        self.assertLess(pd_, 1 / 7)                # dog below its raw implied prob
        # Order of arguments doesn't matter
        pd2, pf2 = kn.devig_two_way(600, -1000)
        self.assertAlmostEqual(pf, pf2, places=12)
        self.assertAlmostEqual(pd_, pd2, places=12)

    def test_devig_power_solves_exponent(self):
        pa, pb = kn.devig_two_way(-150, 130)
        ia, ib = 150 / 250, 100 / 230
        k = math.log(pa) / math.log(ia)
        self.assertAlmostEqual(ia ** k + ib ** k, 1.0, places=8)
        self.assertAlmostEqual(ib ** k, pb, places=8)

    def test_devig_bad_method(self):
        with self.assertRaises(ValueError):
            kn.devig_two_way(-110, -110, method="bogus")


class TestKeyNumberHooks(unittest.TestCase):
    B = NFL_KEY_NUMBER_BAD_SIDE_BUFFER

    def test_bad_side_hooks(self):
        # Laying through the key
        self.assertEqual(kn.key_number_hook_penalty(-3.5, "home"), self.B)
        self.assertEqual(kn.key_number_hook_penalty(-7.5, "home"), self.B)
        # Taking the dog just short of the key
        self.assertEqual(kn.key_number_hook_penalty(2.5, "home"), self.B)
        self.assertEqual(kn.key_number_hook_penalty(6.5, "home"), self.B)
        # Away side: home -2.5 => away +2.5 (bad); home +3.5 => away -3.5 (bad)
        self.assertEqual(kn.key_number_hook_penalty(-2.5, "away"), self.B)
        self.assertEqual(kn.key_number_hook_penalty(3.5, "away"), self.B)

    def test_good_side_hooks(self):
        for line in (-2.5, -6.5, 3.5, 7.5):
            self.assertEqual(kn.key_number_hook_penalty(line, "home"), 0.0, line)
            self.assertEqual(kn.classify_key_number_hook(line)["side"], "good")
        for line in (-3.5, -7.5, 2.5, 6.5):
            self.assertEqual(kn.classify_key_number_hook(line)["side"], "bad")
        self.assertEqual(kn.key_number_hook_penalty(-3.5, "away"), 0.0)  # away +3.5

    def test_non_hooks(self):
        for line in (-3.0, -7.0, 0.0, -4.5, -5.5, 1.5, 12.5):
            self.assertEqual(kn.key_number_hook_penalty(line, "home"), 0.0, line)
        self.assertIsNone(kn.classify_key_number_hook(-3.0)["key_number"])

    def test_secondary_keys_half_buffer(self):
        self.assertAlmostEqual(kn.key_number_hook_penalty(-10.5, "home"), self.B * 0.5)
        self.assertAlmostEqual(kn.key_number_hook_penalty(13.5, "home"), self.B * 0.5)
        self.assertEqual(kn.key_number_hook_penalty(-9.5, "home"), 0.0)

    def test_invalid_side(self):
        with self.assertRaises(ValueError):
            kn.key_number_hook_penalty(-3.5, "over")


class TestFitMarginDistribution(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        rng = np.random.default_rng(7)
        n = 2500
        cls.pred = rng.normal(1.8, 5.8, n)
        s = kn.margin_support()
        cls.true_std = 14.0
        cls.actual = np.array([rng.choice(s, p=kn.margin_pmf(m, cls.true_std)) for m in cls.pred])
        cls.fit = kn.fit_margin_distribution(cls.actual, cls.pred, prior_weights={}, prior_strength=0)

    def test_recovers_parameters(self):
        fit = self.fit
        self.assertAlmostEqual(fit["residual_std"], self.true_std, delta=0.8)
        w = fit["key_weights"]
        self.assertGreater(w[3], 2.8)
        self.assertGreater(w[7], 1.8)
        self.assertLess(w[0], 0.5)
        self.assertEqual(fit["n_games"], len(self.actual))

    def test_beats_plain_normal_and_serializable(self):
        import json
        fit = self.fit
        self.assertGreater(fit["avg_log_likelihood"], fit["normal_avg_log_likelihood"])
        restored = json.loads(json.dumps(fit))
        p = kn.margin_pmf(3.0, restored["residual_std"], restored["key_weights"])
        self.assertAlmostEqual(p.sum(), 1.0, places=12)

    def test_requires_enough_games(self):
        with self.assertRaises(ValueError):
            kn.fit_margin_distribution([3, 7, -3], [1.0, 2.0, 0.5])

    def test_zero_residual_fit_returns_positive_std(self):
        actual = [0, 3, 7, -3, 10, 14] * 10
        predicted = [float(v) for v in actual]
        fit = kn.fit_margin_distribution(actual, predicted, min_games=50, n_rounds=3, prior_strength=1)
        self.assertGreater(fit["residual_std"], 0)
        self.assertTrue(math.isfinite(fit["residual_std"]))
        self.assertLessEqual(fit["rmse"], 1e-6)
        total = kn.fit_total_distribution(
            [41] * 60, [41.0] * 60, min_games=50, n_rounds=2, fit_keys=(41, 44),
        )
        self.assertGreater(total["residual_std"], 0)
        self.assertTrue(math.isfinite(total["residual_std"]))

    def test_fit_totals(self):
        rng = np.random.default_rng(11)
        pred = rng.normal(45, 4, 1500)
        support = kn.total_support()
        actual = np.array([rng.choice(support, p=kn.total_pmf(m, 13.5)) for m in pred])
        fit = kn.fit_total_distribution(actual, pred)
        self.assertAlmostEqual(fit["residual_std"], 13.5, delta=0.8)
        self.assertIn(41, fit["integer_weights"])
        self.assertAlmostEqual(_sum3(kn.total_probs(44.0, 44.0, fit["residual_std"],
                                                    fit["integer_weights"])), 1.0, places=10)


class TestNflConfig(unittest.TestCase):
    def test_teams_complete(self):
        self.assertEqual(len(NFL_TEAMS), 32)
        self.assertEqual(set(NFL_TEAMS), set(NFL_ABBREV_TO_TEAM))
        self.assertEqual(set(NFL_TEAMS), set(NFL_STADIUMS))
        self.assertEqual(set(NFL_TEAMS), set(NFL_DIVISIONS))
        self.assertTrue(set(NFL_TEAM_ABBREV_MAP.values()) <= set(NFL_TEAMS))
        for st in NFL_STADIUMS.values():
            self.assertIn(st.roof_type, ROOF_TYPES)

    def test_divisions_have_four_teams(self):
        from collections import Counter
        counts = Counter(NFL_DIVISIONS.values())
        self.assertEqual(len(counts), 8)
        self.assertTrue(all(c == 4 for c in counts.values()))

    def test_normalize_abbrev(self):
        cases = {
            "WSH": "WAS", "LAR": "LA", "JAC": "JAX", "OAK": "LV", "SD": "LAC", "STL": "LA",
            "BLT": "BAL", "CLV": "CLE", "HST": "HOU", "ARZ": "ARI", "GNB": "GB", "KAN": "KC",
            "NWE": "NE", "NOR": "NO", "SFO": "SF", "TAM": "TB",
            "kc": "KC", " gb ": "GB", "LA": "LA", "LAC": "LAC",
            "Oakland Raiders": "LV", "Washington Football Team": "WAS", "St. Louis Rams": "LA",
            "San Diego Chargers": "LAC", "kansas city chiefs": "KC",
        }
        for raw, expected in cases.items():
            self.assertEqual(normalize_nfl_team_abbrev(raw), expected, raw)
        for bad in (None, "", "XYZ", "LAL"):
            self.assertIsNone(normalize_nfl_team_abbrev(bad))

    def test_divisional(self):
        self.assertTrue(is_divisional_matchup("KC", "LV"))
        self.assertTrue(is_divisional_matchup("OAK", "SD"))        # aliases
        self.assertTrue(is_divisional_matchup("LAR", "SF"))
        self.assertTrue(is_divisional_matchup("WSH", "DAL"))
        self.assertFalse(is_divisional_matchup("KC", "BUF"))
        self.assertFalse(is_divisional_matchup("LA", "LAC"))
        self.assertFalse(is_divisional_matchup("KC", "KC"))
        self.assertFalse(is_divisional_matchup("KC", "XYZ"))

    def test_haversine(self):
        self.assertAlmostEqual(haversine_miles("NYG", "NYJ"), 0.0, places=6)
        self.assertAlmostEqual(haversine_miles("LA", "LAC"), 0.0, places=6)
        d = haversine_miles("SEA", "MIA")
        self.assertTrue(2650 < d < 2800, d)
        self.assertAlmostEqual(haversine_miles("KC", "DEN"), haversine_miles("DEN", "KC"))
        self.assertTrue(500 < haversine_miles("KAN", "DEN") < 600)
        with self.assertRaises(ValueError):
            haversine_miles("KC", "XYZ")

    def test_timezone_diff(self):
        self.assertEqual(timezone_diff("SF", "NYJ"), 3)
        self.assertEqual(timezone_diff("NYJ", "SF"), -3)
        self.assertEqual(timezone_diff("KC", "CHI"), 0)

    def test_root_config_nfl_symbols(self):
        self.assertTrue(config.NFL_DATABASE_PATH.endswith(os.path.join("data", "nfl_model.db")))
        self.assertNotEqual(config.NFL_DATABASE_PATH, config.DATABASE_PATH)
        self.assertIsInstance(config.NFL_CURRENT_SEASON_YEAR, int)
        self.assertEqual(set(config.NFL_EV_THRESHOLDS), {"moneyline", "spread", "total"})
        # NBA symbols untouched
        self.assertIn("moneyline", config.EV_THRESHOLDS)
        self.assertEqual(config.MONEYLINE_EV_THRESHOLD, 0.03)


class TestNflDatabase(unittest.TestCase):
    def setUp(self):
        self.tmpdir = tempfile.mkdtemp(prefix="nfl_db_test_")
        self.db_path = os.path.join(self.tmpdir, "nfl_test.db")

    def tearDown(self):
        shutil.rmtree(self.tmpdir, ignore_errors=True)

    def test_schema_created_and_idempotent(self):
        conn = nfl_db.get_connection(self.db_path)
        try:
            nfl_db.create_tables(conn)  # second call must be a no-op
            tables = {r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table'")}
            for t in ("nfl_games", "nfl_team_week_stats", "nfl_qb_week_stats", "nfl_injuries",
                      "nfl_odds_snapshots", "nfl_predictions"):
                self.assertIn(t, tables)
            indexes = {r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type='index'")}
            self.assertIn("idx_nfl_games_season_week", indexes)
            self.assertIn("idx_nfl_tws_team", indexes)
            self.assertIn("idx_nfl_tws_game", indexes)
            self.assertEqual(conn.execute("PRAGMA journal_mode").fetchone()[0].lower(), "wal")
        finally:
            conn.close()
        self.assertTrue(os.path.exists(self.db_path))

    def test_games_upsert_roundtrip(self):
        games = pd.DataFrame([
            {"game_id": "2024_01_BAL_KC", "season": 2024, "week": 1, "game_type": "REG",
             "gameday": "2024-09-05", "home_team": "KC", "away_team": "BAL",
             "home_score": 27, "away_score": 20, "spread_line": -3.0, "total_line": 46.0,
             "home_moneyline": -150, "away_moneyline": 130, "roof": "outdoors", "wind": np.nan},
            {"game_id": "2024_01_GB_PHI", "season": 2024, "week": 1, "game_type": "REG",
             "home_team": "PHI", "away_team": "GB", "spread_line": -2.5, "total_line": 49.0},
        ])
        self.assertEqual(nfl_db.upsert_games(games, db_path=self.db_path), 2)
        df = nfl_db.load_games(season=2024, db_path=self.db_path)
        self.assertEqual(len(df), 2)
        kc = df[df.game_id == "2024_01_BAL_KC"].iloc[0]
        self.assertEqual(kc["result"], 7)
        self.assertEqual(kc["total"], 47)
        self.assertEqual(kc["spread_line"], -3.0)
        self.assertTrue(pd.isna(kc["wind"]))
        self.assertTrue(pd.isna(df[df.game_id == "2024_01_GB_PHI"].iloc[0]["home_score"]))

        # Update existing game (final score arrives) -> no duplicate rows
        nfl_db.upsert_games({"game_id": "2024_01_GB_PHI", "home_score": 34, "away_score": 29},
                            db_path=self.db_path)
        df = nfl_db.load_games(season=2024, db_path=self.db_path)
        self.assertEqual(len(df), 2)
        phi = df[df.game_id == "2024_01_GB_PHI"].iloc[0]
        self.assertEqual((phi["home_score"], phi["result"], phi["total"]), (34, 5, 63))
        self.assertEqual(phi["spread_line"], -2.5)  # untouched columns preserved
        self.assertEqual(len(nfl_db.load_games(team="KC", db_path=self.db_path)), 1)
        self.assertEqual(len(nfl_db.load_games(team="BAL", db_path=self.db_path)), 1)
        self.assertEqual(len(nfl_db.load_games(completed_only=True, db_path=self.db_path)), 2)

    def test_team_aliases_normalized_on_write(self):
        nfl_db.upsert_games({"game_id": "2020_05_LAR_WSH", "season": 2020, "week": 5,
                             "home_team": "WSH", "away_team": "LAR"}, db_path=self.db_path)
        df = nfl_db.load_games(team="WAS", db_path=self.db_path)
        self.assertEqual(df.iloc[0]["home_team"], "WAS")
        self.assertEqual(df.iloc[0]["away_team"], "LA")

    def test_team_and_qb_stats_roundtrip(self):
        rows = [
            {"game_id": "g1", "season": 2024, "week": 1, "team": "KC", "opponent": "BAL",
             "is_home": 1, "plays": 62, "off_epa_per_play": 0.12, "def_epa_per_play": -0.05},
            {"game_id": "g1", "season": 2024, "week": 1, "team": "BAL", "opponent": "KC",
             "is_home": 0, "plays": 58, "off_epa_per_play": 0.02, "def_epa_per_play": 0.10},
        ]
        nfl_db.upsert_team_week_stats(rows, db_path=self.db_path)
        rows[0]["off_epa_per_play"] = 0.15
        nfl_db.upsert_team_week_stats(rows, db_path=self.db_path)
        df = nfl_db.load_team_week_stats(season=2024, db_path=self.db_path)
        self.assertEqual(len(df), 2)
        self.assertAlmostEqual(df[df.team == "KC"].iloc[0]["off_epa_per_play"], 0.15)
        self.assertEqual(len(nfl_db.load_team_week_stats(team="BAL", db_path=self.db_path)), 1)

        qb = {"game_id": "g1", "season": 2024, "week": 1, "team": "KC", "player_id": "00-0033873",
              "player_name": "P.Mahomes", "attempts": 28, "pass_epa_per_play": 0.21, "is_starter": 1}
        nfl_db.upsert_qb_week_stats([qb], db_path=self.db_path)
        nfl_db.upsert_qb_week_stats([qb], db_path=self.db_path)
        qdf = nfl_db.load_qb_week_stats(player_id="00-0033873", db_path=self.db_path)
        self.assertEqual(len(qdf), 1)
        self.assertEqual(qdf.iloc[0]["attempts"], 28)

    def test_injuries_odds_predictions(self):
        inj = {"season": 2024, "week": 3, "team": "KC", "player_name": "Jane Doe", "position": "LT",
               "report_status": "Questionable"}
        nfl_db.upsert_injuries(inj, db_path=self.db_path)
        inj["report_status"] = "Out"
        nfl_db.upsert_injuries(inj, db_path=self.db_path)
        idf = nfl_db.load_injuries(season=2024, week=3, db_path=self.db_path)
        self.assertEqual(len(idf), 1)
        self.assertEqual(idf.iloc[0]["report_status"], "Out")

        snap = {"game_id": "g1", "season": 2024, "week": 1, "home_team": "KC", "away_team": "BAL",
                "bookmaker": "DraftKings", "market_type": "h2h", "home_price": -150, "away_price": 130,
                "snapshot_time": "2024-09-05T12:00:00+00:00"}
        nfl_db.save_odds_snapshots([snap], db_path=self.db_path)
        nfl_db.save_odds_snapshots([snap], db_path=self.db_path)  # dedup on unique key
        odf = nfl_db.load_odds_snapshots(game_id="g1", db_path=self.db_path)
        self.assertEqual(len(odf), 1)
        self.assertAlmostEqual(odf.iloc[0]["home_implied_prob"], 0.6, places=6)

    def test_american_to_implied_rejects_nonfinite_and_short_prices(self):
        for bad in (float("nan"), float("inf"), float("-inf"), 0, 50, -50, 99, -99.9):
            self.assertIsNone(nfl_db._american_to_implied(bad))
        self.assertIsNone(nfl_db._american_to_implied(None))
        self.assertAlmostEqual(nfl_db._american_to_implied(100), 0.5)
        self.assertAlmostEqual(nfl_db._american_to_implied(-100), 0.5)
        self.assertAlmostEqual(nfl_db._american_to_implied(-150), 0.6)

        row_id = nfl_db.save_prediction({"game_id": "g1", "season": 2024, "week": 1,
                                         "home_team": "KC", "away_team": "BAL", "pred_margin": 3.2,
                                         "pred_total": 47.1, "consensus_home_prob": 0.6,
                                         "model_version": "test", "bogus_col": 1},
                                        db_path=self.db_path)
        self.assertIsInstance(row_id, int)
        pdf = nfl_db.load_predictions(game_id="g1", db_path=self.db_path)
        self.assertEqual(len(pdf), 1)
        self.assertAlmostEqual(pdf.iloc[0]["pred_margin"], 3.2)

    def test_missing_conflict_key_raises(self):
        with self.assertRaises(ValueError):
            nfl_db.upsert_team_week_stats([{"game_id": "g1", "season": 2024}], db_path=self.db_path)

    def test_nonfinite_values_empty_filters_and_recreate(self):
        self.assertIsNone(nfl_db._clean_value(float("inf")))
        self.assertIsNone(nfl_db._clean_value(float("-inf")))
        self.assertIsNone(nfl_db._clean_value(float("nan")))
        self.assertEqual(nfl_db._clean_value(1.5), 1.5)

        nfl_db.upsert_games(
            {"game_id": "inf-game", "season": 2024, "week": 1, "home_team": "KC", "away_team": "BUF",
             "wind": float("inf"), "temp": float("-inf")},
            db_path=self.db_path,
        )
        df = nfl_db.load_games(season=2024, db_path=self.db_path)
        self.assertEqual(len(df), 1)
        self.assertTrue(pd.isna(df.iloc[0]["wind"]))
        self.assertTrue(pd.isna(df.iloc[0]["temp"]))
        self.assertEqual(len(nfl_db.load_games(season=[], db_path=self.db_path)), 0)
        self.assertEqual(len(nfl_db.load_games(team=[], db_path=self.db_path)), 0)
        self.assertEqual(len(nfl_db.load_team_week_stats(team=[], db_path=self.db_path)), 0)
        self.assertEqual(len(nfl_db.load_qb_week_stats(season=[], db_path=self.db_path)), 0)

        rel = os.path.relpath(self.db_path)
        via_rel = nfl_db.get_connection(rel)
        via_rel.close()
        self.assertIn(os.path.abspath(self.db_path), nfl_db._INITIALIZED_DBS)

        os.remove(self.db_path)
        for suffix in ("-wal", "-shm"):
            sidecar = self.db_path + suffix
            if os.path.exists(sidecar):
                os.remove(sidecar)
        conn = nfl_db.get_connection(self.db_path)
        try:
            tables = {r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table'")}
            self.assertIn("nfl_games", tables)
            self.assertIn("nfl_team_week_stats", tables)
        finally:
            conn.close()

    def test_shared_connection(self):
        conn = sqlite3.connect(os.path.join(self.tmpdir, "shared.db"))
        try:
            nfl_db.create_tables(conn)
            nfl_db.upsert_games({"game_id": "x", "season": 2023, "week": 2}, conn=conn)
            self.assertEqual(len(nfl_db.load_games(conn=conn)), 1)
        finally:
            conn.close()


class TestAnchoredZeroEdge(unittest.TestCase):
    """Market-anchored PMFs reproduce the de-vigged close at zero model edge."""

    SPREADS = (-15.5, -10.5, -7.0, -3.5, -3.0, -2.5, 0.0, 3.0, 3.5, 10.5, 15.5)
    TOTALS = (34.5, 41.0, 44.5, 54.5)
    JUICE = ((-110, -110), (-115, -105))

    def test_anchored_spread_matches_market_and_charges_vig(self):
        for spread in self.SPREADS:
            for home_odds, away_odds in self.JUICE:
                p_mkt_home, _p_mkt_away = kn.devig_two_way(home_odds, away_odds)
                probs = kn.anchored_spread_cover_probs(
                    -spread, spread, kn.DEFAULT_MARGIN_STD,
                    market_home_cover_prob=p_mkt_home,
                    key_weights=kn.DEFAULT_KEY_WEIGHTS,
                )
                decided = probs["home_cover"] + probs["away_cover"]
                self.assertGreater(decided, 0.0)
                self.assertAlmostEqual(
                    probs["home_cover"] / decided, p_mkt_home, delta=1e-6,
                    msg=f"spread {spread} juice {home_odds}/{away_odds}",
                )
                ev_home = kn.push_aware_ev(probs["home_cover"], probs["away_cover"], home_odds)
                ev_away = kn.push_aware_ev(probs["away_cover"], probs["home_cover"], away_odds)
                self.assertLess(ev_home, 0.0, f"home EV {spread} {home_odds}")
                self.assertLess(ev_away, 0.0, f"away EV {spread} {away_odds}")
                if home_odds == -110 and away_odds == -110 and abs(spread * 2 - round(spread * 2)) < 1e-9 and abs(spread - round(spread)) > 0.1:
                    vig = 0.5 * (100.0 / 110.0) - 0.5
                    self.assertAlmostEqual(ev_home, vig, places=4)
                    self.assertAlmostEqual(ev_away, vig, places=4)

        zero = kn.anchored_spread_cover_probs(2.5, -2.5, kn.DEFAULT_MARGIN_STD, market_home_cover_prob=0.5)
        edged = kn.anchored_spread_cover_probs(4.0, -2.5, kn.DEFAULT_MARGIN_STD, market_home_cover_prob=0.5)
        self.assertGreater(edged["home_cover"], zero["home_cover"])

        def anchored_half_point_jump(center_line):
            """Cover gap between the half-points around one anchored key."""
            mu = kn.solve_spread_location(
                center_line, kn.DEFAULT_MARGIN_STD, 0.5, key_weights=kn.DEFAULT_KEY_WEIGHTS,
            )
            above = kn.spread_cover_probs(
                mu, center_line + 0.5, kn.DEFAULT_MARGIN_STD, key_weights=kn.DEFAULT_KEY_WEIGHTS,
            )["home_cover"]
            below = kn.spread_cover_probs(
                mu, center_line - 0.5, kn.DEFAULT_MARGIN_STD, key_weights=kn.DEFAULT_KEY_WEIGHTS,
            )["home_cover"]
            return above - below

        jump_3 = anchored_half_point_jump(-3.0)  # -2.5 vs -3.5
        jump_5 = anchored_half_point_jump(-5.0)
        self.assertGreater(jump_3, 2.0 * jump_5)
        self.assertGreater(jump_3, 0.05)

    def test_anchored_total_matches_market_and_charges_vig(self):
        weights = {41: 1.5, 44: 1.4}
        for line in self.TOTALS:
            for over_odds, under_odds in self.JUICE:
                p_over, _p_under = kn.devig_two_way(over_odds, under_odds)
                probs = kn.anchored_total_probs(
                    line, line, kn.DEFAULT_TOTAL_STD,
                    market_over_prob=p_over, integer_weights=weights,
                )
                decided = probs["over"] + probs["under"]
                self.assertGreater(decided, 0.0)
                self.assertAlmostEqual(
                    probs["over"] / decided, p_over, delta=1e-6,
                    msg=f"total {line} juice {over_odds}/{under_odds}",
                )
                self.assertLess(kn.push_aware_ev(probs["over"], probs["under"], over_odds), 0.0)
                self.assertLess(kn.push_aware_ev(probs["under"], probs["over"], under_odds), 0.0)
                if float(line) == 41.0:
                    self.assertGreater(probs["push"], 0.02)

    def test_unbracketed_anchor_warns_before_clamping(self):
        def conditional(_mu):
            return 0.5

        with self.assertWarns(RuntimeWarning) as caught:
            loc = kn._solve_anchor_location(conditional, 0.9999, 0.0, 0.25)
        self.assertIn("clamping to endpoint", str(caught.warning))
        self.assertIn("not bracketed", str(caught.warning))
        self.assertAlmostEqual(loc, 60.0, places=6)


if __name__ == "__main__":
    unittest.main()
