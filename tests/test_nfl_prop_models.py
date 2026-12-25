"""Phase 2 Milestone 2B: calibrated distributional NFL prop models.

Covers all four distribution families (probability sums, strict monotonicity
across milestone ladders, exact integer pushes), fair-odds round-trips,
push-aware EV/Kelly, honest pricing modes, an inner-OOF trainer/persistence
round-trip on synthetic data, walk-forward zero-leakage, the live starting-QB
fix, and a read-only live smoke test on Week 14 event 401873109 (skipped when
the network feed or trained artifacts are unavailable).
"""

import hashlib
import os
import tempfile
import unittest
from unittest import mock

import numpy as np
import pandas as pd
from scipy import stats as _stats

import config
from model.nfl.prop_feature_store import NFL_PROP_FEATURES
from model.nfl.prop_predictor import (
    NFLPropPredictor,
    _gamma_shape_from_bundle,
    _has_id,
    _power_law_gamma_shape,
    dist_spec_from_bundle,
    distribution_probs,
    min_profitable_american,
    predict_nfl_props,
    price_prop_line,
    prob_to_american,
)
from model.nfl.key_numbers import american_to_decimal, american_to_implied
from model.nfl.prop_trainer import (
    NFLPropModelTrainer,
    _fit_gamma_power_law,
    _fit_student_t_scale_df,
    load_prop_models,
    population_mask,
    save_prop_models,
)


# ---------------------------------------------------------------------------
# Synthetic data builder (deterministic)
# ---------------------------------------------------------------------------
def _synthetic_prop_frame(seed=7, seasons=(2020, 2021, 2022, 2023), weeks_per_season=14):
    rng = np.random.RandomState(seed)
    rows = []
    roles = (
        [("QB", True), ("QB", False)]
        + [("RB", False)] * 3
        + [("WR", False)] * 3
        + [("TE", False)] * 2
    )
    qb_skill = {2020: 225.0, 2021: 235.0, 2022: 245.0, 2023: 250.0}
    for season in seasons:
        for week in range(1, weeks_per_season + 1):
            for j, (bucket, _unused) in enumerate(roles):
                is_starting = 1.0 if (bucket == "QB" and j == 0) else 0.0
                feats = {name: float(rng.normal(0.0, 1.0)) for name in NFL_PROP_FEATURES}
                feats.update({
                    "is_qb": 1.0 if bucket == "QB" else 0.0,
                    "is_rb": 1.0 if bucket == "RB" else 0.0,
                    "is_wr": 1.0 if bucket == "WR" else 0.0,
                    "is_te": 1.0 if bucket == "TE" else 0.0,
                    "is_starting_qb": float(is_starting),
                    "prior_games": float(week + 10 * (season - 2020)),
                    "season_games_played": float(week),
                    "passing_yards_ewma8": qb_skill[season] if bucket == "QB" else 1.0,
                    "passing_yards_std8": 55.0,
                    "passing_tds_ewma5": 1.6 if bucket == "QB" else 0.05,
                    "rushing_yards_ewma8": {"QB": 24.0, "RB": 55.0, "WR": 5.0, "TE": 2.0}[bucket],
                    "rushing_yards_std8": 28.0,
                    "receiving_yards_ewma8": {"QB": 0.0, "RB": 20.0, "WR": 64.0, "TE": 34.0}[bucket],
                    "receiving_yards_std8": 36.0,
                    "receptions_ewma8": {"QB": 0.2, "RB": 2.6, "WR": 4.6, "TE": 3.0}[bucket],
                    "receptions_std8": 2.0,
                    "anytime_td_rate_ewma8": {"QB": 0.22, "RB": 0.38, "WR": 0.32, "TE": 0.18}[bucket],
                })
                if bucket == "QB" and is_starting:
                    y_pass = max(float(rng.normal(qb_skill[season], 55.0)), 0.0)
                    y_pass_td = float(rng.poisson(1.7))
                elif bucket == "QB":
                    y_pass = max(float(rng.normal(18.0, 30.0)), 0.0)
                    y_pass_td = float(rng.poisson(0.1))
                else:
                    y_pass = 0.0
                    y_pass_td = 0.0
                rush_mu = {"QB": 24.0, "RB": 54.0, "WR": 5.0, "TE": 2.0}[bucket]
                y_rush = float(rng.normal(rush_mu, 30.0))
                if rng.random_sample() < 0.12:
                    y_rush = 0.0
                rec_mu = {"QB": 0.0, "RB": 20.0, "WR": 64.0, "TE": 34.0}[bucket]
                y_rec = float(rng.normal(rec_mu, 36.0))
                if rng.random_sample() < 0.12 or bucket == "QB":
                    y_rec = 0.0
                rec_lam = {"QB": 0.0, "RB": 2.6, "WR": 4.6, "TE": 3.0}[bucket]
                y_receptions = float(rng.poisson(rec_lam)) if rec_lam > 0 else 0.0
                td_lam = {"QB": 0.25, "RB": 0.48, "WR": 0.4, "TE": 0.22}[bucket]
                td_count = float(rng.poisson(td_lam))
                row = {
                    "season": int(season), "week": int(week),
                    "game_id": f"{season}_{week:02d}_HOME_AWAY",
                    "player_id": f"p_{bucket}_{j}", "player_name": f"P{j}",
                    "position": bucket, "position_bucket": bucket,
                    "y_passing_yards": y_pass, "y_rushing_yards": y_rush,
                    "y_receiving_yards": y_rec, "y_receptions": y_receptions,
                    "y_passing_tds": y_pass_td,
                    "y_anytime_td": 1.0 if td_count > 0 else 0.0,
                    "y_anytime_td_count": td_count,
                    "elig_passing": 1 if bucket == "QB" else 0,
                    "elig_rushing": 1 if bucket in ("QB", "RB") else 0,
                    "elig_receiving": 1 if bucket != "QB" else 0,
                    "elig_anytime_td": 1 if bucket in ("RB", "WR", "TE") else 0,
                }
                row.update(feats)
                rows.append(row)
    return pd.DataFrame(rows)


class _StubEngine:
    """Featurizer stub: zero features, is_starting_qb always 0 (to test the fix)."""

    def build_slate_prop_features(self, props_df, game_meta_by_id=None,
                                  injuries_by_team=None, weather_by_game=None):
        out = props_df.copy().reset_index(drop=True)
        for name in NFL_PROP_FEATURES:
            if name not in out.columns:
                out[name] = 0.0
        out["is_starting_qb"] = 0.0
        out["passing_yards_ewma8"] = 240.0
        out["passing_yards_std8"] = 55.0
        out["position_bucket"] = out.get("position", "QB")
        return out


# ---------------------------------------------------------------------------
# Distribution family unit tests
# ---------------------------------------------------------------------------
class TestDistributionFamilies(unittest.TestCase):
    def assertSumsToOne(self, result):
        total = result["p_over"] + result["p_under"] + result["p_push"]
        self.assertAlmostEqual(total, 1.0, places=9)

    def test_student_t_pos_sums_and_push(self):
        spec = {"distribution": "student_t_pos", "mu": 230.0, "sigma": 55.0, "df": 8.0}
        for line in (174.5, 224.5, 250.0, 299.5):
            result = distribution_probs(spec, line)
            self.assertSumsToOne(result)
            self.assertGreater(result["proj_mean"], 0.0)
            self.assertGreater(result["proj_std"], 0.0)
        half = distribution_probs(spec, 249.5)
        self.assertEqual(half["p_push"], 0.0)
        integer = distribution_probs(spec, 250.0)
        self.assertGreater(integer["p_push"], 0.0)
        self.assertAlmostEqual(integer["p_push"],
                               max(0.0, 1.0 - integer["p_over"] - integer["p_under"]), places=9)

    def test_student_t_pos_monotonic_ladder(self):
        spec = {"distribution": "student_t_pos", "mu": 235.0, "sigma": 60.0, "df": 6.0}
        ladder = (174.5, 199.5, 224.5, 249.5, 274.5, 299.5)
        probs = [distribution_probs(spec, line)["p_over"] for line in ladder]
        for lo, hi in zip(probs, probs[1:]):
            self.assertGreater(lo, hi)

    def test_hurdle_gamma_sums_moments_monotonic(self):
        spec = {"distribution": "hurdle_gamma", "p_pos": 0.8, "mu_pos": 50.0, "shape_k": 2.5}
        result = distribution_probs(spec, 49.5)
        self.assertSumsToOne(result)
        self.assertAlmostEqual(result["proj_mean"], 40.0, places=9)
        self.assertGreater(result["proj_std"], 0.0)
        # E[Y^2] = p_pos * k(k+1) * theta^2, theta = 20 -> var = 0.8*2.5*3.5*400 - 1600 = 1200
        self.assertAlmostEqual(result["proj_std"], float(np.sqrt(1200.0)), places=6)
        ladder = (24.5, 39.5, 49.5, 59.5, 74.5, 99.5)
        probs = [distribution_probs(spec, line)["p_over"] for line in ladder]
        for lo, hi in zip(probs, probs[1:]):
            self.assertGreater(lo, hi)
        integer = distribution_probs(spec, 50.0)
        self.assertSumsToOne(integer)
        self.assertGreater(integer["p_push"], 0.0)
        half = distribution_probs(spec, 49.5)
        self.assertEqual(half["p_push"], 0.0)
        # P(Y > 49.5) = p_pos * Gamma.sf(49.5)
        expected = 0.8 * float(_stats.gamma.sf(49.5, 2.5, scale=20.0))
        self.assertAlmostEqual(half["p_over"], expected, places=9)

    def test_negbin_integer_and_half_lines(self):
        mu, r = 4.0, 6.0
        spec = {"distribution": "negbin", "mu": mu, "r": r}
        dist = _stats.nbinom(r, r / (r + mu))
        integer = distribution_probs(spec, 4.0)
        self.assertSumsToOne(integer)
        self.assertAlmostEqual(integer["p_over"], float(dist.sf(4)), places=9)
        self.assertAlmostEqual(integer["p_push"], float(dist.pmf(4)), places=9)
        self.assertAlmostEqual(integer["p_under"], float(dist.cdf(3)), places=9)
        half = distribution_probs(spec, 4.5)
        self.assertSumsToOne(half)
        self.assertEqual(half["p_push"], 0.0)
        self.assertAlmostEqual(half["p_over"], float(dist.sf(4)), places=9)
        self.assertAlmostEqual(half["p_under"], float(dist.cdf(4)), places=9)
        ladder = (2.5, 3.5, 4.5, 5.5, 6.5)
        probs = [distribution_probs(spec, line)["p_over"] for line in ladder]
        for lo, hi in zip(probs, probs[1:]):
            self.assertGreater(lo, hi)
        self.assertAlmostEqual(integer["proj_mean"], mu, places=9)

    def test_poisson_exact_when_r_none(self):
        mu = 1.8
        spec = {"distribution": "negbin", "mu": mu, "r": None}
        dist = _stats.poisson(mu)
        result = distribution_probs(spec, 2.0)
        self.assertSumsToOne(result)
        self.assertAlmostEqual(result["p_push"], float(dist.pmf(2)), places=9)
        self.assertAlmostEqual(result["p_over"], float(dist.sf(2)), places=9)
        self.assertAlmostEqual(result["proj_std"], float(np.sqrt(mu)), places=9)

    def test_binary_td_ladder(self):
        p = 0.3
        spec = {"distribution": "binary_td", "p_anytime": p}
        main = distribution_probs(spec, 0.5)
        self.assertSumsToOne(main)
        self.assertAlmostEqual(main["p_over"], p, places=12)
        self.assertAlmostEqual(main["p_under"], 1.0 - p, places=12)
        self.assertEqual(main["p_push"], 0.0)
        lam = -np.log(1.0 - p)
        dist = _stats.poisson(lam)
        two_plus = distribution_probs(spec, 1.5)
        three_plus = distribution_probs(spec, 2.5)
        self.assertAlmostEqual(two_plus["p_over"], float(dist.sf(1)), places=9)
        self.assertAlmostEqual(three_plus["p_over"], float(dist.sf(2)), places=9)
        self.assertGreater(main["p_over"], two_plus["p_over"])
        self.assertGreater(two_plus["p_over"], three_plus["p_over"])
        self.assertSumsToOne(two_plus)
        self.assertSumsToOne(three_plus)

    def test_all_families_sum_to_one_across_lines(self):
        specs = [
            {"distribution": "student_t_pos", "mu": 240.0, "sigma": 58.0, "df": 10.0},
            {"distribution": "hurdle_gamma", "p_pos": 0.55, "mu_pos": 65.0, "shape_k": 1.8},
            {"distribution": "negbin", "mu": 3.2, "r": 4.0},
            {"distribution": "binary_td", "p_anytime": 0.42},
        ]
        for spec in specs:
            for line in (0.5, 1.5, 2.5, 3.0, 24.5, 49.5, 99.5, 199.5):
                self.assertSumsToOne(distribution_probs(spec, line))


# ---------------------------------------------------------------------------
# Odds / pricing tests
# ---------------------------------------------------------------------------
class TestPricingEngine(unittest.TestCase):
    def test_prob_to_american_round_trip(self):
        for p in (0.05, 0.1, 0.3, 0.5, 0.7, 0.9, 0.95):
            odds = prob_to_american(p)
            self.assertIsNotNone(odds)
            self.assertAlmostEqual(american_to_implied(odds), p, places=9)
        self.assertAlmostEqual(prob_to_american(0.5), 100.0, places=9)

    def test_min_profitable_american_exact(self):
        for p_win, p_push in ((0.6, 0.0), (0.5, 0.1), (0.35, 0.0)):
            min_ev = 0.04
            odds = min_profitable_american(p_win, min_ev=min_ev, p_push=p_push)
            dec = american_to_decimal(odds)
            p_loss = 1.0 - p_win - p_push
            ev = p_win * (dec - 1.0) - p_loss
            self.assertGreaterEqual(ev, min_ev - 1e-9)
            self.assertAlmostEqual(dec, 1.0 + (min_ev + p_loss) / p_win, places=9)

    def test_fair_odds_only_never_fabricates_ev(self):
        spec = {"distribution": "binary_td", "p_anytime": 0.3}
        priced = price_prop_line(spec, 0.5, over_price=None, under_price=None)
        self.assertEqual(priced["pricing_mode"], "FAIR_ODDS_ONLY")
        self.assertIsNone(priced["over_ev"])
        self.assertIsNone(priced["under_ev"])
        self.assertIsNone(priced["best_side"])
        self.assertEqual(priced["kelly_stake_frac"], 0.0)
        self.assertIsNotNone(priced["fair_over_odds"])
        self.assertIsNotNone(priced["min_profitable_over_odds"])
        self.assertAlmostEqual(american_to_implied(priced["fair_over_odds"]), 0.3, places=9)
        # Minimum-profitable price must clear +4% EV.
        dec = american_to_decimal(priced["min_profitable_over_odds"])
        self.assertGreaterEqual(0.3 * (dec - 1.0) - 0.7, 0.04 - 1e-9)

    def test_estimated_vs_live_modes_and_push_aware_ev(self):
        spec = {"distribution": "binary_td", "p_anytime": 0.6}
        est = price_prop_line(spec, 0.5, over_price=-115, under_price=-115, odds_estimated=True)
        self.assertEqual(est["pricing_mode"], "ESTIMATED_MAIN_ODDS")
        self.assertTrue(est["odds_estimated"])
        self.assertAlmostEqual(est["over_ev"], 0.6 * (american_to_decimal(-115) - 1.0) - 0.4, places=9)
        live = price_prop_line(spec, 0.5, over_price=100, under_price=-120, odds_estimated=False)
        self.assertEqual(live["pricing_mode"], "LIVE_BOOK_ODDS")
        self.assertAlmostEqual(live["over_ev"], 0.6 * 1.0 - 0.4, places=9)
        self.assertEqual(live["best_side"], "over")
        # Quarter-Kelly on full Kelly 0.2 -> 0.05, capped at 0.03.
        self.assertAlmostEqual(live["kelly_stake_frac"], 0.03, places=12)

        # Push-aware EV with integer negbin line.
        nspec = {"distribution": "negbin", "mu": 3.0, "r": None}
        probs = distribution_probs(nspec, 3.0)
        priced = price_prop_line(nspec, 3.0, over_price=150, odds_estimated=False)
        expected = probs["p_over"] * 1.5 - probs["p_under"]
        self.assertAlmostEqual(priced["over_ev"], expected, places=9)

    def test_kelly_push_aware_formula(self):
        # Exact log-optimal push-aware Kelly:
        # full = (p_win*b - p_loss) / (b * (p_win + p_loss)) when p_win+p_loss > 0.
        spec = {"distribution": "negbin", "mu": 4.0, "r": None}
        probs = distribution_probs(spec, 2.0)
        self.assertGreater(probs["p_push"], 0.0)
        priced = price_prop_line(spec, 2.0, over_price=100, odds_estimated=False,
                                  kelly_fraction=1.0, max_stake_frac=1.0)
        self.assertEqual(priced["best_side"], "over")
        b = 1.0
        p_win, p_loss = probs["p_over"], probs["p_under"]
        expected_full = max(0.0, (p_win * b - p_loss) / (b * (p_win + p_loss)))
        self.assertGreater(expected_full, 0.0)
        self.assertAlmostEqual(priced["kelly_stake_frac"], expected_full, places=9)
        # The naive (p_win*b - p_loss)/b formula would overstate the stake.
        naive = max(0.0, (p_win * b - p_loss) / b)
        self.assertNotAlmostEqual(priced["kelly_stake_frac"], naive, places=6)


# ---------------------------------------------------------------------------
# Synthetic trainer + persistence + predictor integration
# ---------------------------------------------------------------------------
class TestSyntheticTrainer(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.df = _synthetic_prop_frame()
        cls.trainer = NFLPropModelTrainer(verbose=False)
        cls.trainer.fit(cls.df)

    def test_population_filters(self):
        for prop_type in ("Passing Yards", "Passing TDs"):
            expected = int(((self.df["elig_passing"] == 1) & (self.df["is_starting_qb"] == 1.0)).sum())
            self.assertEqual(self.trainer.metrics[prop_type]["n_train"], expected)
            self.assertGreater(expected, 0)
            self.assertLess(expected, int((self.df["elig_passing"] == 1).sum()))

    def test_bundles_and_params_sane(self):
        self.assertTrue(self.trainer.is_trained)
        for prop_type in ("Passing Yards", "Rushing Yards", "Receiving Yards",
                          "Receptions", "Anytime TD", "Passing TDs"):
            self.assertIsNotNone(self.trainer.bundles.get(prop_type), prop_type)
        passing = self.trainer.bundles["Passing Yards"]
        self.assertGreaterEqual(passing["df"], 4.0)
        self.assertLessEqual(passing["df"], 60.0)
        self.assertAlmostEqual(float(np.sum(passing["weights"])), 1.0, places=9)
        hurdle = self.trainer.bundles["Rushing Yards"]
        for bucket in ("QB", "RB", "WR", "TE", "global"):
            self.assertIn(bucket, hurdle["gamma_shapes"])
            self.assertGreater(hurdle["gamma_shapes"][bucket], 0)
        for prop_type in ("Receptions", "Passing TDs"):
            r = self.trainer.bundles[prop_type]["r_global"]
            self.assertTrue(r is None or r <= 500.0)
        binary_metrics = self.trainer.metrics["Anytime TD"]
        if binary_metrics.get("ece") is not None:
            self.assertGreaterEqual(binary_metrics["ece"], 0.0)

    def test_persistence_round_trip_temp_dir(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = save_prop_models(self.trainer, model_dir=tmp)
            self.assertTrue(os.path.exists(path))
            self.assertTrue(os.path.exists(os.path.join(tmp, "prop_metadata.json")))
            loaded = load_prop_models(model_dir=tmp)
            self.assertTrue(loaded.is_trained)
            row = self.df.iloc[0].to_dict()
            bundle = loaded.bundles["Passing Yards"]
            spec = dist_spec_from_bundle(bundle, row, position_bucket=row.get("position_bucket"))
            result = distribution_probs(spec, 224.5)
            total = result["p_over"] + result["p_under"] + result["p_push"]
            self.assertAlmostEqual(total, 1.0, places=9)
            pred = NFLPropPredictor.load(model_dir=tmp)
            spec2 = pred.predict_dist_spec("Receiving Yards", row, "WR")
            self.assertEqual(spec2["distribution"], "hurdle_gamma")

    def test_live_starting_qb_fix_and_pricing_modes(self):
        props = pd.DataFrame([
            {"game_id": "g1", "prop_type": "Passing Yards", "line": 224.5,
             "over_price": -115.0, "under_price": -115.0, "odds_estimated": True,
             "over_only": False, "position": "QB", "player_id": "qb1",
             "player_name": "QB One", "team": "MIN", "opponent": "NE"},
            {"game_id": "g1", "prop_type": "Anytime TD", "line": 0.5,
             "over_price": None, "under_price": None, "odds_estimated": True,
             "over_only": True, "position": "RB", "player_id": "rb1",
             "player_name": "RB One", "team": "MIN", "opponent": "NE"},
        ])
        predictor = NFLPropPredictor(bundles=self.trainer.bundles)
        out = predict_nfl_props(props, game_meta_by_id={}, predictor=predictor,
                                feature_engine=_StubEngine())
        passing = out[out["prop_type"] == "Passing Yards"].iloc[0]
        self.assertEqual(float(passing["is_starting_qb"]), 1.0)
        self.assertEqual(passing["pricing_mode"], "ESTIMATED_MAIN_ODDS")
        anytime = out[out["prop_type"] == "Anytime TD"].iloc[0]
        self.assertEqual(anytime["pricing_mode"], "FAIR_ODDS_ONLY")
        self.assertTrue(pd.isna(anytime["over_ev"]))
        self.assertTrue(np.isfinite(float(anytime["fair_over_odds"])))
        self.assertTrue(np.isfinite(float(anytime["min_profitable_over_odds"])))

    def test_passing_bundle_scale_mult_and_recency(self):
        # Sonnet M1 / Neon L4: joint (scale_mult, df) MLE + OLS on |e|*sqrt(pi/2).
        passing = self.trainer.bundles["Passing Yards"]
        self.assertIn("scale_mult", passing)
        self.assertTrue(np.isfinite(float(passing["scale_mult"])))
        self.assertGreater(float(passing["scale_mult"]), 0.3)
        self.assertLessEqual(float(passing["scale_mult"]), 3.0)
        metrics = self.trainer.metrics["Passing Yards"]
        self.assertIn("scale_mult", metrics)
        self.assertEqual(metrics["recency_weight_base"], 0.80)

    def test_hurdle_bundle_power_law_params(self):
        # Sonnet M1: mean-dependent Gamma shape params stored per bundle.
        for prop_type in ("Rushing Yards", "Receiving Yards"):
            bundle = self.trainer.bundles[prop_type]
            self.assertIn("gamma_shape_beta", bundle, prop_type)
            self.assertIn("gamma_shape_beta_by_bucket", bundle, prop_type)
            self.assertIn("gamma_shape_ref_mu", bundle, prop_type)
            self.assertGreater(float(bundle["gamma_shape_ref_mu"]), 0.0)
            for bucket in ("QB", "RB", "WR", "TE", "global"):
                self.assertIn(bucket, bundle["gamma_shape_beta_by_bucket"], prop_type)
            # Higher mu_pos -> tighter shape when beta > 0; generally clip bounds hold.
            ref = float(bundle["gamma_shape_ref_mu"])
            lo = _gamma_shape_from_bundle(bundle, "RB", ref * 0.25)
            hi = _gamma_shape_from_bundle(bundle, "RB", ref * 4.0)
            self.assertGreaterEqual(lo, 0.5)
            self.assertLessEqual(hi, 15.0)
            if float(bundle["gamma_shape_beta_by_bucket"].get("RB", 0.0)) > 0:
                self.assertGreater(hi, lo)

    def test_safe_stake_gating_and_population_columns(self):
        # Sonnet M2/M3: display math kept, kelly/best_side gated by default.
        class _PopEngine(_StubEngine):
            def build_slate_prop_features(self, props_df, **kwargs):
                out = super().build_slate_prop_features(props_df)
                out["prior_games"] = 5.0
                out["is_starting_qb"] = 1.0
                for col in ("elig_passing", "elig_rushing", "elig_receiving", "elig_anytime_td"):
                    out[col] = 1
                return out

        def _row(pricing_est, prior_engine):
            props = pd.DataFrame([{
                "game_id": "g1", "prop_type": "Anytime TD", "line": 0.5,
                "over_price": 1000.0, "under_price": None, "odds_estimated": pricing_est,
                "over_only": False, "position": "RB", "player_id": "rb1",
                "player_name": "RB One", "team": "MIN", "opponent": "NE"}])
            predictor = NFLPropPredictor(bundles=self.trainer.bundles)
            with mock.patch("model.nfl.prop_predictor._load_backtest_verdicts",
                            return_value={"Anytime TD": "GO-LIVE"}):
                return predict_nfl_props(props, game_meta_by_id={}, predictor=predictor,
                                         feature_engine=prior_engine).iloc[0]

        # GO-LIVE + LIVE_BOOK_ODDS + in-population + prior>0 -> actionable.
        live = _row(False, _PopEngine())
        self.assertIn("in_training_population", live.index)
        self.assertIn("prior_games", live.index)
        self.assertTrue(bool(live["in_training_population"]))
        self.assertEqual(float(live["prior_games"]), 5.0)
        self.assertEqual(live["pricing_mode"], "LIVE_BOOK_ODDS")
        self.assertGreater(float(live["best_ev"]), 0.0)
        self.assertEqual(live["best_side"], "over")
        self.assertGreater(float(live["kelly_stake_frac"]), 0.0)
        # ESTIMATED_MAIN_ODDS -> gated even though EV math is positive/displayed.
        est = _row(True, _PopEngine())
        self.assertEqual(est["pricing_mode"], "ESTIMATED_MAIN_ODDS")
        self.assertGreater(float(est["best_ev"]), 0.0)
        self.assertTrue(np.isfinite(float(est["over_ev"])))
        self.assertIsNone(est["best_side"])
        self.assertEqual(float(est["kelly_stake_frac"]), 0.0)
        # prior_games == 0 (default stub) -> gated.
        rookie = _row(False, _StubEngine())
        self.assertEqual(float(rookie["prior_games"]), 0.0)
        self.assertIsNone(rookie["best_side"])
        self.assertEqual(float(rookie["kelly_stake_frac"]), 0.0)
        # allow_informational_stakes=True restores raw mathematical side/Kelly.
        props = pd.DataFrame([{
            "game_id": "g1", "prop_type": "Anytime TD", "line": 0.5,
            "over_price": 1000.0, "under_price": None, "odds_estimated": True,
            "over_only": False, "position": "RB", "player_id": "rb1",
            "player_name": "RB One", "team": "MIN", "opponent": "NE"}])
        predictor = NFLPropPredictor(bundles=self.trainer.bundles)
        with mock.patch("model.nfl.prop_predictor._load_backtest_verdicts",
                        return_value={"Anytime TD": "GO-LIVE"}):
            raw = predict_nfl_props(props, game_meta_by_id={}, predictor=predictor,
                                    feature_engine=_PopEngine(),
                                    allow_informational_stakes=True).iloc[0]
        self.assertEqual(raw["best_side"], "over")
        self.assertGreater(float(raw["kelly_stake_frac"]), 0.0)
        # Non-GO-LIVE status -> gated regardless of price mode.
        with mock.patch("model.nfl.prop_predictor._load_backtest_verdicts",
                        return_value={"Anytime TD": "CALIBRATED / INFORMATIONAL-ONLY (NO HISTORICAL PROP LINES)"}):
            cal = predict_nfl_props(props, game_meta_by_id={}, predictor=predictor,
                                    feature_engine=_PopEngine()).iloc[0]
        self.assertIsNone(cal["best_side"])
        self.assertEqual(float(cal["kelly_stake_frac"]), 0.0)

    def test_qb_fix_own_team_nan_guard(self):
        # Neon M2: NaN home QB does not count; away QB presence must not
        # suppress the fix for the home (own-team) passer, and vice versa.
        predictor = NFLPropPredictor(bundles=self.trainer.bundles)
        meta = {"g1": {"home_team": "MIN", "away_team": "NE",
                       "home_qb_id": float("nan"), "away_qb_id": "qb-ne"}}
        props = pd.DataFrame([
            {"game_id": "g1", "prop_type": "Passing Yards", "line": 224.5,
             "over_price": -115.0, "under_price": -115.0, "odds_estimated": True,
             "over_only": False, "position": "QB", "player_id": "qb-min",
             "player_name": "QB Min", "team": "MIN", "opponent": "NE"},
            {"game_id": "g1", "prop_type": "Passing Yards", "line": 224.5,
             "over_price": -115.0, "under_price": -115.0, "odds_estimated": True,
             "over_only": False, "position": "QB", "player_id": "qb-ne",
             "player_name": "QB Ne", "team": "NE", "opponent": "MIN"},
            {"game_id": "g1", "prop_type": "Passing TDs", "line": 1.5,
             "over_price": -115.0, "under_price": -115.0, "odds_estimated": True,
             "over_only": False, "position": "QB", "player_id": "qb-min2",
             "player_name": "QB Min2", "team": "MIN", "opponent": "NE"},
        ])
        out = predict_nfl_props(props, game_meta_by_id=meta, predictor=predictor,
                                feature_engine=_StubEngine())
        self.assertEqual(float(out.iloc[0]["is_starting_qb"]), 1.0)  # MIN own QB is NaN -> fix
        self.assertEqual(float(out.iloc[1]["is_starting_qb"]), 0.0)  # NE own QB present -> no fix
        self.assertEqual(float(out.iloc[2]["is_starting_qb"]), 1.0)  # Passing TDs too
        # Stored-game QB id (feature_engine._games_by_id) also counts.
        engine = _StubEngine()
        engine._games_by_id = {"g1": {"home_team": "MIN", "away_team": "NE",
                                      "home_qb_id": "qb-min", "away_qb_id": None}}
        out2 = predict_nfl_props(props.iloc[[0]], game_meta_by_id={}, predictor=predictor,
                                 feature_engine=engine)
        self.assertEqual(float(out2.iloc[0]["is_starting_qb"]), 0.0)


# ---------------------------------------------------------------------------
# Walk-forward zero leakage
# ---------------------------------------------------------------------------

    def test_qb_fix_finds_stored_game_by_teams_and_week(self):
        from model.nfl.prop_feature_store import NFLPropFeatureEngine

        stored = {"game_id": "2026_14_NE_MIN", "season": 2026, "week": 14,
                  "home_team": "MIN", "away_team": "NE",
                  "home_qb_id": "qb-min", "away_qb_id": "qb-ne"}
        week = {"season": 2026, "week": 14}
        teams = {"home_team": "MIN", "away_team": "NE"}
        predictor = NFLPropPredictor(bundles=self.trainer.bundles)

        def starts(row, meta, stored_game):
            engine = NFLPropFeatureEngine()
            engine._games_by_id = {stored["game_id"]: stored_game}
            engine._games_by_key = {(2026, 14, "MIN", "NE"): stored_game}
            props = pd.DataFrame([dict({
                "prop_type": prop_type, "line": 0.5, "over_price": -110.0, "under_price": -110.0,
                "odds_estimated": False, "over_only": False, "position": "QB", "player_id": pid,
                "player_name": pid, "team": "MIN", "opponent": "NE"}, **row)
                for prop_type in ("Passing Yards", "Passing TDs") for pid in ("qb-min", "qb-backup")])
            out = predict_nfl_props(props, game_meta_by_id=meta, predictor=predictor,
                                    feature_engine=engine)
            return out["is_starting_qb"].tolist()

        cases = (
            (dict(week, **teams), {}),                                   # no game_id at all
            (dict(week, game_id="401873109", **teams), {}),              # ESPN id
            (dict(week, game_id="401873109"), {}),                       # player's teams only
            ({"game_id": "401873109"}, {"401873109": dict(week, **teams)}),
            ({"game_id": "401873109"}, {"401873109": dict(week, home="MIN", away="NE")}),
            ({"espn_event_id": "401873109"}, {"401873109": {"game_id": "2026_14_NE_MIN"}}),
        )
        for row, meta in cases:
            with self.subTest(row=row, meta=meta):
                self.assertEqual(starts(row, meta, stored), [1.0, 0.0, 1.0, 0.0])
        # A stored game with no QB listed still gets the live starter fix.
        unlisted = dict(stored, home_qb_id=None)
        self.assertEqual(starts(cases[1][0], {}, unlisted), [1.0] * 4)
    def test_qb_fix_sets_elig_passing_for_low_volume_first_start(self):
        class _LowVolQBEngine(_StubEngine):
            def build_slate_prop_features(self, props_df, **kwargs):
                out = super().build_slate_prop_features(props_df, **kwargs)
                out["prior_games"] = 3.0
                out["attempts_ewma8"] = 4.0
                out["elig_passing"] = 0
                return out
        predictor = NFLPropPredictor(bundles=self.trainer.bundles)
        props = pd.DataFrame([
            {"game_id": "g1", "prop_type": "Passing Yards", "line": 120.5,
             "over_price": -110.0, "under_price": -110.0, "odds_estimated": False,
             "over_only": False, "position": "QB", "player_id": "qb-backup-first-start",
             "player_name": "Backup Starter", "team": "MIN", "opponent": "NE"},
            {"game_id": "g1", "prop_type": "Passing TDs", "line": 0.5,
             "over_price": -110.0, "under_price": -110.0, "odds_estimated": False,
             "over_only": False, "position": "QB", "player_id": "qb-backup-first-start",
             "player_name": "Backup Starter", "team": "MIN", "opponent": "NE"},
        ])
        with mock.patch("model.nfl.prop_predictor._load_backtest_verdicts",
                        return_value={"Passing Yards": "GO-LIVE", "Passing TDs": "GO-LIVE"}):
            out = predict_nfl_props(
                props,
                game_meta_by_id={"g1": {"home_team": "MIN", "away_team": "NE"}},
                predictor=predictor,
                feature_engine=_LowVolQBEngine(),
            )
        for i in (0, 1):
            self.assertEqual(float(out.iloc[i]["is_starting_qb"]), 1.0)
            self.assertEqual(float(out.iloc[i]["elig_passing"]), 1.0)
            self.assertTrue(bool(out.iloc[i]["in_training_population"]))
            self.assertIsNotNone(out.iloc[i]["best_side"])
            self.assertGreater(float(out.iloc[i]["kelly_stake_frac"]), 0.0)


class TestWalkForwardNoLeakage(unittest.TestCase):
    def test_fold_trainer_sees_only_prior_seasons(self):
        from model.nfl.prop_backtest import run_prop_backtest_on_frame

        df = _synthetic_prop_frame(seed=11, seasons=(2020, 2021, 2022, 2023), weeks_per_season=10)
        seen_max_seasons = []
        original_fit = NFLPropModelTrainer.fit

        def capturing_fit(self, frame):
            seen_max_seasons.append(int(pd.to_numeric(frame["season"], errors="coerce").max()))
            return original_fit(self, frame)

        with mock.patch.object(NFLPropModelTrainer, "fit", capturing_fit):
            report = run_prop_backtest_on_frame(df, test_seasons=(2023,), snapshots_df=None, verbose=False)
        self.assertTrue(seen_max_seasons)
        self.assertTrue(all(s < 2023 for s in seen_max_seasons), seen_max_seasons)
        self.assertIn(2022, seen_max_seasons)
        for prop_type, block in report["props"].items():
            self.assertIn(block["verdict"], (
                "GO-LIVE",
                "CALIBRATED / INFORMATIONAL-ONLY (NO HISTORICAL PROP LINES)",
                "FAIL / DO NOT USE",
            ), prop_type)
            self.assertEqual(block["real_line_roi"]["n_real_settled"], 0)


# ---------------------------------------------------------------------------
# Live read-only smoke test (Week 14, event 401873109)
# ---------------------------------------------------------------------------
def _sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


class TestLiveSmokeReadOnly(unittest.TestCase):
    def test_week14_event_props_score_read_only(self):
        db_path = config.NFL_DATABASE_PATH
        if not os.path.exists(db_path):
            self.skipTest("production NFL DB not present")
        watched = [
            os.path.join("data", name) for name in
            ("account.json", "bet_tracker.json", "betting_model.db",
             "dashboard_prefs.json", "nfl_model.db")
        ]
        for extra in (os.path.join(config.NFL_MODEL_DIR, "nfl_signal_a.joblib"),
                      os.path.join(config.NFL_MODEL_DIR, "nfl_signal_b.joblib")):
            if os.path.exists(extra):
                watched.append(extra)
        before = {p: _sha256(p) for p in watched if os.path.exists(p)}

        from model.nfl.espn_props import fetch_espn_nfl_props

        try:
            props_df, _label = fetch_espn_nfl_props(
                event_ids=["401873109"], save_snapshots=False, db_path=db_path,
            )
        except Exception as exc:  # network unavailable in this environment
            self.skipTest(f"live ESPN props fetch unavailable: {exc}")
        if props_df is None or len(props_df) == 0:
            self.skipTest("no live props returned for event 401873109 (feed may be offline/prices unposted)")
        if "espn_event_id" in props_df.columns:
            subset = props_df[props_df["espn_event_id"].astype(str) == "401873109"]
            if len(subset):
                props_df = subset.reset_index(drop=True)

        try:
            predictor = NFLPropPredictor.load()
        except FileNotFoundError:
            self.skipTest("production prop models not trained yet")

        scored = predict_nfl_props(props_df, db_path=db_path, predictor=predictor)
        self.assertGreater(len(scored), 0)
        numeric_cols = ["proj_mean", "proj_median", "proj_std", "p_over", "p_under",
                        "p_push", "fair_over_odds", "fair_under_odds",
                        "min_profitable_over_odds"]
        for col in numeric_cols:
            self.assertIn(col, scored.columns)
            values = pd.to_numeric(scored[col], errors="coerce").to_numpy(dtype=float)
            self.assertTrue(np.isfinite(values).all(), f"non-finite values in {col}")
        totals = (scored["p_over"] + scored["p_under"] + scored["p_push"]).to_numpy(dtype=float)
        self.assertTrue(np.allclose(totals, 1.0, atol=1e-9))

        # Zero quantile crossing per (player, prop) milestone ladder.
        for (_player, _prop), group in scored.groupby(["player_name", "prop_type"]):
            ordered = group.sort_values("line")
            p_over = ordered["p_over"].to_numpy(dtype=float)
            self.assertTrue(np.all(np.diff(p_over) <= 1e-12),
                            f"quantile crossing for {_player} {_prop}: {p_over}")

        # Honest pricing modes against the ESPN feed conventions.
        main_mask = (
            (~scored["is_alternate"].astype(bool))
            & (~scored["over_only"].astype(bool))
            & scored["over_price"].notna()
        )
        if main_mask.any():
            modes = set(scored.loc[main_mask, "pricing_mode"].astype(str))
            self.assertTrue(modes <= {"ESTIMATED_MAIN_ODDS", "LIVE_BOOK_ODDS"}, modes)
        unpriced_mask = scored["over_price"].isna() & scored["under_price"].isna()
        if unpriced_mask.any():
            modes = set(scored.loc[unpriced_mask, "pricing_mode"].astype(str))
            self.assertEqual(modes, {"FAIR_ODDS_ONLY"})
            self.assertTrue(scored.loc[unpriced_mask, "over_ev"].isna().all())
            fair = pd.to_numeric(scored.loc[unpriced_mask, "fair_over_odds"], errors="coerce")
            self.assertTrue(np.isfinite(fair.to_numpy(dtype=float)).all())

        after = {p: _sha256(p) for p in before}
        self.assertEqual(before, after)


# ---------------------------------------------------------------------------
# Audit regression tests (Phase 2 Milestone 2 fixes)
# ---------------------------------------------------------------------------
class TestAuditRegressions(unittest.TestCase):
    def test_prob_to_american_edges(self):
        for bad in (None, float("nan"), float("inf"), -float("inf"), 0.0, 1.0, -0.5, 1.5):
            self.assertIsNone(prob_to_american(bad), bad)
        self.assertAlmostEqual(prob_to_american(0.5), 100.0, places=9)

    def test_has_id_helper(self):
        for bad in (None, float("nan"), "", "   ", "nan", "NaT"):
            self.assertFalse(_has_id(bad), repr(bad))
        for good in ("qb-1", 123, 0, "00-123"):
            self.assertTrue(_has_id(good), repr(good))

    def test_over_only_without_over_price_is_fair_odds_only(self):
        spec = {"distribution": "binary_td", "p_anytime": 0.6}
        priced = price_prop_line(spec, 0.5, over_price=None, under_price=-110,
                                 over_only=True, odds_estimated=False)
        self.assertEqual(priced["pricing_mode"], "FAIR_ODDS_ONLY")
        self.assertIsNone(priced["over_ev"])
        self.assertIsNone(priced["under_ev"])
        self.assertIsNone(priced["best_side"])
        self.assertEqual(priced["kelly_stake_frac"], 0.0)
        self.assertIsNotNone(priced["fair_over_odds"])

    def test_line_zero_and_negative_edges(self):
        hurdle = {"distribution": "hurdle_gamma", "p_pos": 0.8, "mu_pos": 50.0, "shape_k": 2.5}
        at_zero = distribution_probs(hurdle, 0.0)
        self.assertAlmostEqual(at_zero["p_over"], 0.8, places=12)
        self.assertAlmostEqual(at_zero["p_push"], 0.2, places=12)
        self.assertEqual(at_zero["p_under"], 0.0)
        neg = distribution_probs(hurdle, -3.5)
        self.assertEqual((neg["p_over"], neg["p_under"], neg["p_push"]), (1.0, 0.0, 0.0))
        binary = {"distribution": "binary_td", "p_anytime": 0.3}
        at_zero_b = distribution_probs(binary, 0.0)
        self.assertAlmostEqual(at_zero_b["p_over"], 0.3, places=12)
        self.assertAlmostEqual(at_zero_b["p_push"], 0.7, places=12)
        self.assertEqual(at_zero_b["p_under"], 0.0)
        neg_b = distribution_probs(binary, -1.5)
        self.assertEqual((neg_b["p_over"], neg_b["p_under"], neg_b["p_push"]), (1.0, 0.0, 0.0))

    def test_power_law_gamma_shape_helper(self):
        self.assertAlmostEqual(_power_law_gamma_shape(50.0, 2.0, 0.5, 50.0), 2.0, places=12)
        self.assertGreater(_power_law_gamma_shape(200.0, 2.0, 0.5, 50.0),
                           _power_law_gamma_shape(12.5, 2.0, 0.5, 50.0))
        # Clipped to [0.5, 15].
        self.assertEqual(_power_law_gamma_shape(1e6, 10.0, 2.0, 50.0), 15.0)
        self.assertGreaterEqual(_power_law_gamma_shape(0.001, 2.0, 1.0, 50.0), 0.5)

    def test_fit_gamma_power_law_recovers_beta(self):
        rng = np.random.RandomState(0)
        mu = rng.uniform(10, 100, 800)
        k_true = 2.0 * (mu / 50.0) ** 0.6
        y = rng.gamma(shape=k_true, scale=mu / k_true)
        k_hat, beta_hat, ref = _fit_gamma_power_law(y, mu, ref_mu=50.0)
        self.assertIsNotNone(k_hat)
        self.assertGreater(beta_hat, 0.25)
        self.assertAlmostEqual(ref, 50.0, places=9)
        hi = _power_law_gamma_shape(150.0, k_hat, beta_hat, ref)
        lo = _power_law_gamma_shape(20.0, k_hat, beta_hat, ref)
        self.assertGreater(hi, lo)

    def test_fit_student_t_scale_df_recovers_scale(self):
        rng = np.random.RandomState(1)
        z = rng.standard_t(6, 3000) * 1.25
        scale_mult, df_hat = _fit_student_t_scale_df(z)
        self.assertAlmostEqual(scale_mult, 1.25, delta=0.25)
        self.assertGreaterEqual(df_hat, 4.0)
        self.assertLessEqual(df_hat, 60.0)

    def test_log1p_smearing_backtransform(self):
        class _ConstReg:
            def __init__(self, value):
                self.value = value

            def predict(self, x):
                return np.full(len(x), float(self.value))

        class _ConstClf:
            classes_ = np.array([0, 1])

            def predict_proba(self, x):
                return np.tile(np.array([[0.2, 0.8]]), (len(x), 1))

        bundle = {
            "distribution": "hurdle_gamma",
            "feature_columns": ["f1"],
            "p_pos_lr": _ConstClf(), "p_pos_hgb": _ConstClf(),
            "p_pos_weights": np.array([0.5, 0.5]), "p_pos_calibrator": None,
            "mu_pos_ridge_log": _ConstReg(np.log(11.0)), "mu_pos_hgb": _ConstReg(999.0),
            "mu_pos_weights": np.array([1.0, 0.0]),
            "smearing": 2.0, "mean_recon_scalar": 1.0,
            "gamma_shapes": {"global": 2.0},
        }
        spec = dist_spec_from_bundle(bundle, {"f1": 0.0}, position_bucket="RB")
        # max(1, exp(log11)*2 - 1) = 21 (old bug gave 22)
        self.assertAlmostEqual(spec["mu_pos"], 21.0, places=9)
        bundle["mu_pos_ridge_log"] = _ConstReg(-20.0)
        spec2 = dist_spec_from_bundle(bundle, {"f1": 0.0}, position_bucket="RB")
        self.assertGreaterEqual(spec2["mu_pos"], 1.0)

    def test_verdict_requires_every_go_live_criterion(self):
        from model.nfl.prop_backtest import _verdict

        overall = {
            "mean_threshold_ece": 0.02, "max_threshold_ece": 0.04,
            "model": {"mae": 10.0}, "ewma_baseline": {"mae": 12.0},
            "mean_threshold_brier": 0.10, "mean_threshold_log_loss": 0.30,
            "gaussian_baseline": {"mean_threshold_brier": 0.12, "mean_threshold_log_loss": 0.35},
            "bernoulli_ewma_baseline": {"mean_threshold_brier": 0.13, "mean_threshold_log_loss": 0.38},
        }
        real_ok = {"n_real_settled": 40, "n_decided_bets": 35, "n_distinct_bet_games": 32,
                   "flat_roi": 0.10, "p_value": 0.01}
        verdict, _reason, criteria = _verdict(overall, real_ok, prop_type="Anytime TD")
        self.assertEqual(verdict, "GO-LIVE")
        self.assertTrue(criteria["n_decided_bets_ge_30"])
        self.assertTrue(criteria["n_distinct_bet_games_ge_30"])
        self.assertTrue(criteria["max_threshold_ece_le_0.045"])
        self.assertTrue(criteria["beats_bernoulli_ewma_brier_and_logloss"])

        def _mutated(**kw):
            o = {k: (dict(v) if isinstance(v, dict) else v) for k, v in overall.items()}
            r = dict(real_ok)
            for key, val in kw.items():
                if key.startswith("real_"):
                    r[key[5:]] = val
                elif key in ("model", "ewma_baseline", "gaussian_baseline", "bernoulli_ewma_baseline"):
                    o[key] = dict(o[key]); o[key].update(val)
                else:
                    o[key] = val
            return _verdict(o, r, prop_type="Anytime TD")[0]

        self.assertNotEqual(_mutated(real_n_decided_bets=29), "GO-LIVE")
        self.assertNotEqual(_mutated(real_n_distinct_bet_games=29), "GO-LIVE")
        self.assertNotEqual(_mutated(real_flat_roi=-0.01), "GO-LIVE")
        self.assertNotEqual(_mutated(real_p_value=0.20), "GO-LIVE")
        self.assertNotEqual(_mutated(mean_threshold_ece=0.031), "GO-LIVE")
        self.assertNotEqual(_mutated(max_threshold_ece=0.046), "GO-LIVE")
        self.assertNotEqual(_mutated(model={"mae": 13.0}), "GO-LIVE")
        self.assertNotEqual(_mutated(gaussian_baseline={"mean_threshold_brier": 0.09}), "GO-LIVE")
        self.assertNotEqual(_mutated(bernoulli_ewma_baseline={"mean_threshold_brier": 0.09}), "GO-LIVE")
        # n_real_settled alone no longer opens the gate.
        r = dict(real_ok, n_real_settled=99, n_decided_bets=10, n_distinct_bet_games=10, p_value=0.001)
        self.assertNotEqual(_verdict(overall, r, prop_type="Rushing Yards")[0], "GO-LIVE")

    def test_real_line_roi_penalizes_related_bets(self):
        from model.nfl.prop_backtest import _real_line_roi, _verdict

        snaps, actual, specs = [], {}, {}
        for i in range(30):
            game, player = f"g{i}", f"p{i}"
            snaps.append(dict(game_id=game, player_id=player, season=2024,
                              prop_type="Anytime TD", line=0.5, over_price=100, odds_estimated=0))
            actual[game, player] = {"y_anytime_td": 1}
            specs[2024, game, player, "Anytime TD"] = {"distribution": "binary_td", "p_anytime": 0.9}
        def evaluate(rows):
            return _real_line_roi(pd.DataFrame(rows), "Anytime TD", actual, specs)

        self.assertAlmostEqual(evaluate(snaps)["p_value"], 0.5 ** 30, places=14)
        alt = dict(snaps[0], line=0.25, is_alternate=1)
        with self.subTest("alternate"):
            roi = evaluate(snaps + [alt])
            self.assertEqual(roi["n_decided_bets"], 31)
            self.assertEqual(roi["flat_profit_units"], 31.0)
            # The extra bet in g0 won along with the first: it must not add evidence.
            self.assertGreater(roi["related_bet_penalty"], 1.0)
            self.assertGreaterEqual(roi["p_value"], 0.5 ** 30)
            self.assertTrue(_verdict({}, roi)[2]["binomial_p_lt_0.05"])
        with self.subTest("two players"):
            snaps[-1]["game_id"] = "g0"
            actual["g0", "p29"] = actual["g29", "p29"]
            specs[2024, "g0", "p29", "Anytime TD"] = specs[2024, "g29", "p29", "Anytime TD"]
            roi = evaluate(snaps)
            self.assertEqual(roi["n_distinct_bet_games"], 29)
            self.assertEqual(roi["n_distinct_settled_games"], 29)
            self.assertEqual(roi["n_real_settled"], 30)
            self.assertFalse(_verdict({}, roi)[2]["n_distinct_bet_games_ge_30"])

    def test_related_bet_penalty_range(self):
        from model.nfl.prop_backtest import _real_line_roi, _related_bet_penalty

        self.assertEqual(_related_bet_penalty({}), 1.0)
        self.assertEqual(_related_bet_penalty({"a": [0.5], "b": [-0.5]}), 1.0)
        self.assertEqual(_related_bet_penalty({"a": [0.5, -0.5]}), 1.0)  # offsetting bets earn no bonus
        self.assertEqual(_related_bet_penalty({"a": [0.5] * 4, "b": [-0.5] * 4}), 4.0)

        def evaluate(won):  # won[game][player]: 40 games, 3 even-money overs each
            snaps, actual, specs = [], {}, {}
            for g, results in enumerate(won):
                for p, hit in enumerate(results):
                    game, player = f"g{g}", f"p{g}_{p}"
                    snaps.append(dict(game_id=game, player_id=player, season=2024,
                                      prop_type="Anytime TD", line=0.5, over_price=100, odds_estimated=0))
                    actual[game, player] = {"y_anytime_td": int(hit)}
                    specs[2024, game, player, "Anytime TD"] = {"distribution": "binary_td", "p_anytime": 0.9}
            return _real_line_roi(pd.DataFrame(snaps), "Anytime TD", actual, specs)

        together = evaluate([[g < 24] * 3 for g in range(40)])  # 72-48, each game all or nothing
        mixed = evaluate([[(g * 3 + p) % 5 < 3 for p in range(3)] for g in range(40)])  # 72-48, spread out
        self.assertEqual((together["record"], mixed["record"]), ("72-48-0", "72-48-0"))
        self.assertAlmostEqual(together["related_bet_penalty"], 3.0)
        self.assertGreater(together["p_value"], 0.05)
        self.assertAlmostEqual(mixed["related_bet_penalty"], 1.0)
        self.assertLess(mixed["p_value"], 0.05)

    def test_real_line_roi_dedup_valid_prices_distinct(self):
        from model.nfl.prop_backtest import _real_line_roi

        def snap(game, player, line, t, over, under=None):
            return {"game_id": game, "player_id": player, "prop_type": "Anytime TD",
                    "line": line, "season": 2024, "snapshot_time": t,
                    "over_price": over, "under_price": under, "odds_estimated": 0,
                    "over_only": 0, "is_alternate": 0}

        snaps = pd.DataFrame([
            # Duplicate player-game snapshots: only the latest (no-bet price) counts.
            snap("g1", "p1", 0.5, "2024-01-01T10:00:00", 10000.0),
            snap("g1", "p1", 0.5, "2024-01-01T12:00:00", -10000.0),
            # Two lines for one player-game: 2 bets, 1 distinct bet game.
            snap("g2", "p2", 0.5, "2024-01-01T10:00:00", 100.0),
            snap("g2", "p2", 1.5, "2024-01-01T10:00:00", 100.0),
            # Invalid American price (<100): no candidate bet.
            snap("g3", "p3", 0.5, "2024-01-01T10:00:00", 50.0),
            # No walk-forward spec for p4: never counted settled.
            snap("g4", "p4", 0.5, "2024-01-01T10:00:00", 100.0),
        ])
        actual = {("g1", "p1"): {"y_anytime_td": 1.0}, ("g2", "p2"): {"y_anytime_td": 1.0},
                  ("g3", "p3"): {"y_anytime_td": 1.0}, ("g4", "p4"): {"y_anytime_td": 1.0}}
        spec_td = {"distribution": "binary_td", "p_anytime": 0.9}
        specs = {(2024, "g1", "p1", "Anytime TD"): {"distribution": "binary_td", "p_anytime": 0.6},
                 (2024, "g2", "p2", "Anytime TD"): spec_td,
                 (2024, "g3", "p3", "Anytime TD"): spec_td}
        roi = _real_line_roi(snaps, "Anytime TD", actual, specs)
        self.assertEqual(roi["n_snapshots_considered"], 4)  # g1 deduped to 1 (g3 invalid price excluded)
        self.assertEqual(roi["n_decided_bets"], 2)
        self.assertEqual(roi["n_distinct_bet_games"], 1)
        # g2 line 0.5 wins (actual 1 > 0.5); line 1.5 loses (actual 1 <= 1.5).
        self.assertEqual(roi["wins"], 1)
        self.assertEqual(roi["losses"], 1)
        # Distinct settled player-games with specs: g1, g2 (not g3 invalid-price, not g4 no-spec).
        self.assertEqual(roi["n_real_settled"], 2)
        self.assertEqual(roi["n_distinct_settled_games"], 2)

    def test_bernoulli_ewma_baseline_in_summary(self):
        from model.nfl.prop_backtest import _summarize_block

        rng = np.random.RandomState(3)
        y = (rng.random_sample(200) < 0.3).astype(float)
        ewma = np.clip(0.3 + rng.normal(0, 0.05, 200), 0.01, 0.99)
        block = {"n": 200, "y": y, "proj_mean": y.copy(), "ewma": ewma,
                 "thresholds": {0.5: {"hit": y.copy(), "p_model": np.full(200, 0.3),
                                      "p_gauss": np.full(200, 0.4)}}}
        summ = _summarize_block([block], "Anytime TD")
        expected_brier = float(np.mean((ewma - y) ** 2))
        self.assertAlmostEqual(summ["bernoulli_ewma_baseline"]["mean_threshold_brier"],
                               expected_brier, places=12)
        self.assertIsNotNone(summ["max_threshold_ece"])
        self.assertAlmostEqual(summ["max_threshold_ece"], summ["mean_threshold_ece"], places=12)


if __name__ == "__main__":
    unittest.main()
