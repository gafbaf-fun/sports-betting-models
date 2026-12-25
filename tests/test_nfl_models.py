"""Fast tests for the NFL dual-signal trainers, consensus gate, and bet grader."""
import math
import os
import tempfile
import unittest

import joblib
import numpy as np
import pandas as pd
from scipy.special import expit

from model.nfl.backtest import (
    _go_live,
    _nested_consensus_stream,
    _simulate,
    grade_bet,
    moneyline_outcome,
    spread_outcome,
    total_outcome,
)
from model.nfl.config import NFL_MAX_SPREAD_DIVERGENCE, NFL_MAX_TOTAL_DIVERGENCE
from model.nfl.feature_store import (
    NFL_MARKET_RESIDUAL_FEATURES,
    NFL_SPREAD_FEATURES,
    NFL_TOTAL_FEATURES,
)
from model.nfl.key_numbers import (
    DEFAULT_MARGIN_STD,
    devig_two_way,
    key_number_hook_penalty,
    push_aware_ev,
    spread_cover_probs,
)
from model.nfl.market_model import NFLSignalBTrainer, STD_FLOOR
from model.nfl.model_trainer import NFLSignalATrainer, week_grouped_walk_forward_splits
from model.nfl.predictor import decide_consensus, evaluate_consensus_gate, fractional_kelly, price_signal

STD_MARGIN = 13.5
STD_TOTAL = 13.0
THRESHOLD = 0.04


def _week_keys(seasons, weeks):
    return list(zip(np.asarray(seasons).tolist(), np.asarray(weeks).tolist()))


class TestWeekSplits(unittest.TestCase):
    def test_same_week_never_spans_train_and_validation(self):
        # Interleaved on purpose: week identity, not row order, defines the fold.
        seasons = np.array([2021, 2020, 2020, 2021, 2020, 2021, 2020, 2021, 2020, 2021])
        weeks = np.array([1, 1, 2, 2, 3, 3, 1, 1, 4, 4])
        splits = week_grouped_walk_forward_splits(seasons, weeks, n_splits=3, min_train_frac=0.30)
        self.assertGreaterEqual(len(splits), 1)
        keys = _week_keys(seasons, weeks)
        for train_idx, test_idx in splits:
            self.assertTrue(set(train_idx.tolist()).isdisjoint(set(test_idx.tolist())))
            train_keys = {keys[i] for i in train_idx}
            test_keys = {keys[i] for i in test_idx}
            self.assertTrue(train_keys.isdisjoint(test_keys))
            self.assertLess(max(train_keys), min(test_keys))
            for key in test_keys:
                members = [i for i, item in enumerate(keys) if item == key]
                self.assertTrue(set(members).issubset(set(test_idx.tolist())))


def _synthetic_frame(n_weeks=16, per_week=6, seed=7):
    rows = []
    seasons = []
    weeks = []
    for season in (2020, 2021):
        for week in range(1, n_weeks + 1):
            for _ in range(per_week):
                seasons.append(season)
                weeks.append(week)
                rows.append(1)
    n = len(rows)
    rng = np.random.default_rng(seed)
    latent = rng.normal(size=n) + np.where(np.arange(n) % 2 == 0, 0.85, -0.85)
    columns = list(dict.fromkeys(NFL_SPREAD_FEATURES + NFL_TOTAL_FEATURES + NFL_MARKET_RESIDUAL_FEATURES))
    data = {col: rng.normal(scale=0.2, size=n) for col in columns}
    data["qb_adj_elo_diff"] = latent * 40.0
    data["expected_total_srs"] = 44.0 + latent * 3.0
    x_df = pd.DataFrame(data)
    margin = 8.0 * latent + rng.normal(scale=4.0, size=n)
    margin[::23] = 0.0
    total = np.clip(44.0 + 3.0 * latent + rng.normal(scale=5.0, size=n), 20.0, 70.0)
    y_win = np.where(margin > 0, 1.0, np.where(margin < 0, 0.0, np.nan))
    meta = pd.DataFrame({
        "season": seasons,
        "week": weeks,
        "is_tie": np.where(np.isnan(y_win), 1, 0),
        "elo_expected_margin": latent * 4.0,
        "elo_win_prob": expit(latent),
        "spread_line": -np.round(latent * 2.0) / 2.0,
        "total_line": np.round(44.0 + latent),
        "home_moneyline": np.where(latent > 0, -160.0, 140.0),
        "away_moneyline": np.where(latent > 0, 140.0, -160.0),
        "home_spread_odds": -110.0,
        "away_spread_odds": -110.0,
        "over_odds": -110.0,
        "under_odds": -110.0,
    })
    return x_df, y_win, margin, total, meta


class TestSignalRoundTrip(unittest.TestCase):
    def test_fit_save_load_and_finite_predictions(self):
        x_df, y_win, y_margin, y_total, meta = _synthetic_frame()
        with tempfile.TemporaryDirectory() as tmp:
            signal_a = NFLSignalATrainer(model_dir=tmp, verbose=False)
            fitted = signal_a.fit(x_df, y_win, y_margin, y_total, meta)
            self.assertAlmostEqual(float(np.sum(signal_a.margin_weights)), 1.0, places=5)
            self.assertAlmostEqual(float(np.sum(signal_a.total_weights)), 1.0, places=5)
            self.assertAlmostEqual(float(np.sum(signal_a.winner_weights)), 1.0, places=5)
            features = x_df.iloc[0].to_dict()
            features["elo_expected_margin"] = float(meta.loc[0, "elo_expected_margin"])
            features["elo_win_prob"] = float(meta.loc[0, "elo_win_prob"])
            pred = signal_a.predict_row(features)
            for key in ("pred_margin", "pred_total", "home_win_prob", "away_win_prob", "margin_std", "total_std"):
                self.assertTrue(math.isfinite(pred[key]), key)
            self.assertGreater(pred["margin_std"], 0)
            self.assertGreater(pred["total_std"], 0)
            self.assertAlmostEqual(pred["home_win_prob"] + pred["away_win_prob"], 1.0, places=6)
            signal_a.save(tmp)
            loaded = NFLSignalATrainer.load(tmp)
            again = loaded.predict_row(features)
            self.assertAlmostEqual(pred["pred_margin"], again["pred_margin"], places=5)
            self.assertAlmostEqual(pred["home_win_prob"], again["home_win_prob"], places=5)

            signal_b = NFLSignalBTrainer(model_dir=tmp, verbose=False)
            signal_b.fit(x_df, fitted, y_win, y_margin, y_total, meta)
            odds = {
                "spread_line": -3.5,
                "total_line": 45.0,
                "home_moneyline": -150.0,
                "away_moneyline": 130.0,
                "home_spread_odds": -110.0,
                "away_spread_odds": -110.0,
                "over_odds": -110.0,
                "under_odds": -110.0,
            }
            anchored = signal_b.predict_row(features, pred, odds)
            for key in ("pred_margin", "pred_total", "home_win_prob", "margin_std", "total_std"):
                self.assertTrue(math.isfinite(anchored[key]), key)
            self.assertTrue(anchored["anchored_spread"])
            self.assertTrue(anchored["anchored_total"])
            self.assertTrue(anchored["anchored_moneyline"])
            self.assertLessEqual(abs(anchored["pred_margin"] - 3.5), 3.5 + 1e-6)
            self.assertLessEqual(abs(anchored["pred_total"] - 45.0), 4.5 + 1e-6)
            fallback = signal_b.predict_row(features, pred, None)
            self.assertFalse(fallback["anchored_spread"])
            self.assertAlmostEqual(fallback["pred_margin"], pred["pred_margin"], places=6)
            signal_b.save(tmp)
            loaded_b = NFLSignalBTrainer.load(tmp)
            restored = loaded_b.predict_row(features, pred, odds)
            self.assertAlmostEqual(anchored["pred_margin"], restored["pred_margin"], places=5)
            self.assertAlmostEqual(anchored["home_win_prob"], restored["home_win_prob"], places=5)
            self.assertTrue(os.path.exists(os.path.join(tmp, "nfl_signal_a.joblib")))
            self.assertTrue(os.path.exists(os.path.join(tmp, "nfl_signal_b_metadata.json")))


def _signal(margin, total, home_prob, margin_std=STD_MARGIN, total_std=STD_TOTAL):
    home_prob = float(home_prob)
    return {
        "pred_margin": float(margin),
        "pred_total": float(total),
        "home_win_prob": home_prob,
        "away_win_prob": 1.0 - home_prob,
        "margin_std": margin_std,
        "total_std": total_std,
        "margin_key_weights": {},
        "total_key_weights": {},
    }


def _odds(spread, total=44.0, home_ml=-110, away_ml=-110):
    return {
        "spread_line": spread,
        "total_line": total,
        "home_moneyline": home_ml,
        "away_moneyline": away_ml,
        "home_spread_odds": -110,
        "away_spread_odds": -110,
        "over_odds": -110,
        "under_odds": -110,
    }


def _spread_ev(margin, spread):
    probs = spread_cover_probs(margin, spread, STD_MARGIN, key_weights={})
    return push_aware_ev(probs["home_cover"], probs["away_cover"], -110)


class TestConsensusGate(unittest.TestCase):
    def test_passes_when_both_signals_clear_the_threshold(self):
        margin = 5.15
        self.assertGreaterEqual(_spread_ev(margin, -2.5), THRESHOLD)
        self.assertLessEqual(abs(margin - 2.5), NFL_MAX_SPREAD_DIVERGENCE)
        signal = _signal(margin, 48.0, 0.60)
        result = evaluate_consensus_gate(
            signal, signal, _odds(-2.5, total=44.0), ev_thresholds={m: THRESHOLD for m in ("moneyline", "spread", "total")},
        )
        for market in ("moneyline", "spread", "total"):
            self.assertTrue(result[market]["consensus_passed"], result[market]["block_reasons"])
            self.assertGreater(result[market]["stake_fraction"], 0.0)
        self.assertFalse(result["has_questionable_qb"])

    def test_blocks_side_disagreement(self):
        signal_a = _signal(6.0, 48.0, 0.62)
        signal_b = _signal(-6.0, 48.0, 0.38)
        self.assertGreater(_spread_ev(6.0, -3.0), THRESHOLD)
        self.assertLess(_spread_ev(-6.0, -3.0), 0.0)
        self.assertLessEqual(abs(6.0 - 3.0), NFL_MAX_SPREAD_DIVERGENCE)
        result = evaluate_consensus_gate(
            signal_a, signal_b, _odds(-3.0, total=44.0),
            ev_thresholds={m: THRESHOLD for m in ("moneyline", "spread", "total")},
        )
        self.assertFalse(result["spread"]["consensus_passed"])
        self.assertIn("side_disagreement", result["spread"]["block_reasons"])

    def test_blocks_spread_divergence(self):
        margin = 1.0 + NFL_MAX_SPREAD_DIVERGENCE + 1.0
        signal = _signal(margin, 45.0, 0.60)
        self.assertGreater(abs(margin - 1.0), NFL_MAX_SPREAD_DIVERGENCE)
        self.assertGreater(_spread_ev(margin, -1.0), THRESHOLD)
        result = evaluate_consensus_gate(
            signal, signal, _odds(-1.0, total=44.0),
            ev_thresholds={m: THRESHOLD for m in ("moneyline", "spread", "total")},
        )
        self.assertFalse(result["spread"]["consensus_passed"])
        self.assertIn("spread_divergence", result["spread"]["block_reasons"])

    def test_bad_side_hook_needs_more_ev_than_the_good_side(self):
        penalty = key_number_hook_penalty(-3.5, "home")
        self.assertGreater(penalty, 0.0)
        self.assertEqual(key_number_hook_penalty(-2.5, "home"), 0.0)
        found = None
        for margin in np.arange(0.0, 12.0, 0.05):
            ev_bad = _spread_ev(float(margin), -3.5)
            ev_good = _spread_ev(float(margin), -2.5)
            if THRESHOLD <= ev_bad < THRESHOLD + penalty and ev_good >= THRESHOLD:
                found = (float(margin), ev_bad, ev_good)
                break
        self.assertIsNotNone(found, "expected a margin inside the hook buffer")
        margin, ev_bad, ev_good = found
        signal = _signal(margin, 44.0, 0.60)
        thresholds = {m: THRESHOLD for m in ("moneyline", "spread", "total")}
        blocked = evaluate_consensus_gate(signal, signal, _odds(-3.5, total=44.0), ev_thresholds=thresholds)
        cleared = evaluate_consensus_gate(signal, signal, _odds(-2.5, total=44.0), ev_thresholds=thresholds)
        self.assertGreaterEqual(ev_bad, THRESHOLD)
        self.assertLess(ev_bad, THRESHOLD + penalty)
        self.assertGreaterEqual(ev_good, THRESHOLD)
        self.assertFalse(blocked["spread"]["consensus_passed"])
        self.assertIn("hook_buffer", blocked["spread"]["block_reasons"])
        self.assertNotIn("spread_divergence", blocked["spread"]["block_reasons"])
        self.assertTrue(cleared["spread"]["consensus_passed"], cleared["spread"]["block_reasons"])

    def test_questionable_quarterback_is_flagged(self):
        signal = _signal(5.15, 48.0, 0.60)
        flags = {
            "home_qb_out": False,
            "home_qb_doubtful": False,
            "home_qb_questionable": True,
            "home_qb_ir": False,
            "away_qb_out": False,
            "away_qb_doubtful": False,
            "away_qb_questionable": False,
            "away_qb_ir": False,
        }
        result = evaluate_consensus_gate(
            signal, signal, _odds(-2.5, total=44.0), qb_flags=flags,
            ev_thresholds={m: THRESHOLD for m in ("moneyline", "spread", "total")},
        )
        self.assertTrue(result["spread"]["consensus_passed"])
        self.assertTrue(result["has_questionable_qb"])
        self.assertIn("questionable_qb", result["warnings"])
        self.assertTrue(result["qb_flags"]["home_qb_questionable"])


class TestPushGrading(unittest.TestCase):
    def test_push_nets_zero(self):
        self.assertEqual(grade_bet("push", -110, stake=1.0), 0.0)
        self.assertEqual(grade_bet(spread_outcome(3, -3.0, "home"), -110), 0.0)
        self.assertEqual(grade_bet(spread_outcome(3, -3.0, "away"), -110), 0.0)
        self.assertEqual(grade_bet(total_outcome(41, 41, "over"), -110), 0.0)
        self.assertEqual(grade_bet(total_outcome(41, 41, "under"), -110), 0.0)
        self.assertEqual(grade_bet(moneyline_outcome(0, "home"), -110), 0.0)
        self.assertEqual(grade_bet(moneyline_outcome(0, "away"), -110), 0.0)
        self.assertGreater(grade_bet(spread_outcome(7, -3.0, "home"), -110), 0.0)
        self.assertLess(grade_bet(spread_outcome(7, -3.0, "away"), -110), 0.0)
        self.assertLess(grade_bet("loss", -110, stake=2.0), 0.0)
        win = grade_bet("win", -110, stake=1.0)
        self.assertAlmostEqual(win, 100.0 / 110.0, places=6)


def _thresholds():
    return {market: THRESHOLD for market in ("moneyline", "spread", "total")}


class TestAnchoredPricingAndScope(unittest.TestCase):
    def test_zero_edge_spread_ev_is_the_vig(self):
        vig = 0.5 * (100.0 / 110.0) - 0.5
        for spread in (-10.5, -3.5, 3.5, 10.5):
            signal = _signal(-spread, 44.0, 0.5, margin_std=DEFAULT_MARGIN_STD)
            del signal["margin_key_weights"]
            priced = price_signal(signal, _odds(spread))
            home = priced["spread"]["home"]
            away = priced["spread"]["away"]
            fair_home, _fair_away = devig_two_way(-110, -110)
            decided = home["p_win"] + home["p_loss"]
            self.assertAlmostEqual(home["p_win"] / decided, fair_home, delta=1e-6)
            self.assertAlmostEqual(home["ev"], vig, places=4)
            self.assertAlmostEqual(away["ev"], vig, places=4)
            self.assertLess(home["ev"], 0.0)
            self.assertLess(away["ev"], 0.0)

    def test_total_divergence_does_not_block_spread_or_moneyline(self):
        gap = NFL_MAX_TOTAL_DIVERGENCE + 4.0
        signal = _signal(5.15, 44.0 + gap, 0.58)
        self.assertGreater(abs(signal["pred_total"] - 44.0), NFL_MAX_TOTAL_DIVERGENCE)
        self.assertLessEqual(abs(signal["pred_margin"] - 2.5), NFL_MAX_SPREAD_DIVERGENCE)
        result = evaluate_consensus_gate(signal, signal, _odds(-2.5, total=44.0), ev_thresholds=_thresholds())
        self.assertIn("total_divergence", result["total"]["block_reasons"])
        self.assertNotIn("total_divergence", result["spread"]["block_reasons"])
        self.assertNotIn("total_divergence", result["moneyline"]["block_reasons"])
        self.assertTrue(result["spread"]["consensus_passed"], result["spread"]["block_reasons"])
        self.assertTrue(result["moneyline"]["consensus_passed"], result["moneyline"]["block_reasons"])

    def test_spread_divergence_does_not_block_total(self):
        margin = 3.0 + NFL_MAX_SPREAD_DIVERGENCE + 0.6
        signal = _signal(margin, 47.0, 0.60)
        self.assertGreater(abs(margin - 3.0), NFL_MAX_SPREAD_DIVERGENCE)
        self.assertLessEqual(abs(47.0 - 44.0), NFL_MAX_TOTAL_DIVERGENCE)
        result = evaluate_consensus_gate(signal, signal, _odds(-3.0, total=44.0), ev_thresholds=_thresholds())
        self.assertIn("spread_divergence", result["spread"]["block_reasons"])
        self.assertNotIn("spread_divergence", result["total"]["block_reasons"])
        self.assertTrue(result["total"]["consensus_passed"], result["total"]["block_reasons"])


class TestQuarterbackGate(unittest.TestCase):
    def _passing(self, **kwargs):
        signal = _signal(5.15, 48.0, 0.60)
        return evaluate_consensus_gate(
            signal, signal, _odds(-2.5, total=44.0), ev_thresholds=_thresholds(), **kwargs,
        )

    def test_every_qb_flag_warns_and_a_backup_on_ir_does_not_block(self):
        flags = {
            "home_qb_out": True,
            "home_qb_doubtful": True,
            "home_qb_questionable": True,
            "home_qb_ir": True,
            "away_qb_out": False,
            "away_qb_doubtful": False,
            "away_qb_questionable": False,
            "away_qb_ir": False,
        }
        result = self._passing(qb_flags=flags)
        for label in ("qb_out", "doubtful_qb", "qb_ir", "questionable_qb"):
            self.assertIn(label, result["warnings"])
        self.assertTrue(result["spread"]["consensus_passed"], result["spread"]["block_reasons"])
        self.assertNotIn("qb_starter_unconfirmed", result["spread"]["block_reasons"])

        backup_ir = dict(flags)
        for key in list(backup_ir):
            backup_ir[key] = key == "home_qb_ir"
        result = self._passing(qb_flags=backup_ir)
        self.assertIn("qb_ir", result["warnings"])
        self.assertNotIn("assumed_starter_qb_injured", result["warnings"])
        self.assertTrue(result["spread"]["consensus_passed"], result["spread"]["block_reasons"])

    def test_unconfirmed_assumed_starter_blocks_until_qb_id_override(self):
        for status in ("Out", "Doubtful", "Injured Reserve"):
            context = {
                "home_qb_id_override": False,
                "away_qb_id_override": False,
                "home_assumed_starter_injury_status": status,
                "away_assumed_starter_injury_status": None,
                "home_qb_starter_out_fallback": True,
                "away_qb_starter_out_fallback": False,
            }
            blocked = self._passing(qb_context=context)
            self.assertFalse(blocked["spread"]["consensus_passed"], status)
            self.assertIn("qb_starter_unconfirmed", blocked["spread"]["block_reasons"])
            self.assertIn("assumed_starter_qb_injured", blocked["warnings"])
            cleared = dict(context)
            cleared["home_qb_id_override"] = True
            opened = self._passing(qb_context=cleared)
            self.assertNotIn("qb_starter_unconfirmed", opened["spread"]["block_reasons"])
            self.assertNotIn("assumed_starter_qb_injured", opened["warnings"])
            self.assertTrue(opened["spread"]["consensus_passed"], opened["spread"]["block_reasons"])


class TestSignalBMarketOnly(unittest.TestCase):
    def _ml_quotes(self, ev_b, model_prob, mkt_prob):
        def side(ev, prob, market):
            return {
                "ev": ev, "p_win": prob, "p_loss": 1.0 - prob, "p_push": 0.0,
                "odds": -110.0, "mkt_prob": market, "model_prob": prob,
            }
        return {
            "moneyline": {
                "home": side(0.08, 0.60, 0.52),
                "away": side(-0.08, 0.40, 0.48),
            },
            "signal_b": {
                "home": side(ev_b, model_prob, mkt_prob),
                "away": side(-ev_b, 1.0 - model_prob, 1.0 - mkt_prob),
            },
        }

    def test_market_only_moneyline_is_signal_b_no_edge(self):
        quotes = self._ml_quotes(ev_b=-0.02, model_prob=0.47, mkt_prob=0.52)
        signal_a = _signal(3.0, 44.0, 0.60)
        blocked = decide_consensus(
            {"moneyline": quotes["moneyline"]},
            {"moneyline": quotes["signal_b"]},
            signal_a,
            _odds(-3.0),
            ev_thresholds=_thresholds(),
            signal_b={"ml_market_only": True},
        )
        self.assertIn("signal_b_no_edge", blocked["moneyline"]["block_reasons"])
        self.assertNotIn("side_disagreement", blocked["moneyline"]["block_reasons"])

        disagreed = decide_consensus(
            {"moneyline": quotes["moneyline"]},
            {"moneyline": quotes["signal_b"]},
            signal_a,
            _odds(-3.0),
            ev_thresholds=_thresholds(),
            signal_b={"ml_market_only": False},
        )
        self.assertIn("side_disagreement", disagreed["moneyline"]["block_reasons"])
        self.assertNotIn("signal_b_no_edge", disagreed["moneyline"]["block_reasons"])

        pinned = self._ml_quotes(ev_b=-0.02, model_prob=0.52, mkt_prob=0.52)
        same = decide_consensus(
            {"moneyline": quotes["moneyline"]},
            {"moneyline": pinned["signal_b"]},
            signal_a,
            _odds(-3.0),
            ev_thresholds=_thresholds(),
            signal_b={"ml_market_only": False},
        )
        self.assertIn("signal_b_no_edge", same["moneyline"]["block_reasons"])
        self.assertNotIn("side_disagreement", same["moneyline"]["block_reasons"])


def _dispersion_frame(n_weeks=12, per_week=8, seed=21):
    seasons, weeks = [], []
    for season in (2020, 2021, 2022):
        for week in range(1, n_weeks + 1):
            seasons.extend([season] * per_week)
            weeks.extend([week] * per_week)
    n = len(seasons)
    rng = np.random.default_rng(seed)
    columns = list(dict.fromkeys(NFL_SPREAD_FEATURES + NFL_TOTAL_FEATURES + NFL_MARKET_RESIDUAL_FEATURES))
    data = {col: rng.normal(scale=0.15, size=n) for col in columns}
    market_margin = rng.normal(0.0, 6.5, size=n)
    margin = market_margin + rng.normal(0.0, 13.8, size=n)
    total_line = rng.normal(44.5, 4.0, size=n)
    total = np.clip(total_line + rng.normal(0.0, 13.0, size=n), 15.0, 80.0)
    data["qb_adj_elo_diff"] = market_margin * 3.0
    data["expected_total_srs"] = total_line
    x_df = pd.DataFrame(data)
    y_win = np.where(margin > 0, 1.0, np.where(margin < 0, 0.0, np.nan))
    spread_line = -np.round(market_margin * 2.0) / 2.0
    meta = pd.DataFrame({
        "season": seasons,
        "week": weeks,
        "is_tie": np.where(np.isnan(y_win), 1, 0),
        "elo_expected_margin": market_margin / 4.0,
        "elo_win_prob": expit(market_margin / 10.0),
        "spread_line": spread_line,
        "total_line": np.round(total_line * 2.0) / 2.0,
        "home_moneyline": np.where(market_margin > 0, -150.0, 130.0),
        "away_moneyline": np.where(market_margin > 0, 130.0, -150.0),
        "home_spread_odds": -110.0,
        "away_spread_odds": -110.0,
        "over_odds": -110.0,
        "under_odds": -110.0,
    })
    return x_df, y_win, margin, total, meta


class TestSignalBOwnDistribution(unittest.TestCase):
    def test_fitted_spread_scale_and_roundtrip(self):
        x_df, y_win, y_margin, y_total, meta = _dispersion_frame()
        with tempfile.TemporaryDirectory() as tmp:
            signal_a = NFLSignalATrainer(model_dir=tmp, verbose=False)
            fitted = signal_a.fit(x_df, y_win, y_margin, y_total, meta)
            signal_b = NFLSignalBTrainer(model_dir=tmp, verbose=False)
            signal_b.fit(x_df, fitted, y_win, y_margin, y_total, meta)
            self.assertGreater(signal_b.spread_std, 12.5)
            self.assertGreaterEqual(signal_b.spread_std, STD_FLOOR)
            self.assertAlmostEqual(
                signal_b.spread_std, max(float(signal_b.margin_dist["residual_std"]), STD_FLOOR), places=6,
            )
            self.assertIn(3, signal_b.margin_key_weights)
            self.assertGreater(signal_b.margin_key_weights[3], 1.0)
            self.assertFalse(signal_b.spread_model[1].fit_intercept)
            self.assertFalse(signal_b.total_model[1].fit_intercept)
            raw = float(np.std(y_margin - (-meta["spread_line"].to_numpy()), ddof=1))
            self.assertNotAlmostEqual(signal_b.spread_std, raw, places=2)

            features = x_df.iloc[0].to_dict()
            base = signal_a.predict_row(features)
            base["margin_std"] = 3.0
            base["margin_key_weights"] = {0: 1.0}
            odds = {
                "spread_line": -3.5, "total_line": 45.0,
                "home_moneyline": -150.0, "away_moneyline": 130.0,
                "home_spread_odds": -110.0, "away_spread_odds": -110.0,
                "over_odds": -110.0, "under_odds": -110.0,
            }
            anchored = signal_b.predict_row(features, base, odds)
            self.assertAlmostEqual(anchored["margin_std"], signal_b.spread_std, places=6)
            self.assertEqual(anchored["margin_key_weights"], dict(signal_b.margin_key_weights))
            self.assertIn("ml_market_only", anchored)
            signal_b.save(tmp)
            loaded = NFLSignalBTrainer.load(tmp)
            self.assertAlmostEqual(loaded.spread_std, signal_b.spread_std, places=6)
            self.assertEqual(loaded.margin_key_weights, signal_b.margin_key_weights)
            self.assertEqual(bool(loaded.ml_is_market_only), bool(signal_b.ml_is_market_only))
            restored = loaded.predict_row(features, base, odds)
            self.assertAlmostEqual(restored["margin_std"], anchored["margin_std"], places=6)
            self.assertAlmostEqual(restored["pred_margin"], anchored["pred_margin"], places=5)

            legacy_dir = os.path.join(tmp, "legacy")
            os.makedirs(legacy_dir)
            joblib.dump({
                "alpha_ml": 0.0,
                "beta_ml": 0.0,
                "margin_key_weights": {3: 4.0},
                "spread_std": 14.1,
            }, os.path.join(legacy_dir, "nfl_signal_b.joblib"))
            old = NFLSignalBTrainer.load(legacy_dir)
            self.assertTrue(old.ml_is_market_only)
            self.assertAlmostEqual(old.spread_std, 14.1, places=6)
            self.assertEqual(old.margin_key_weights[3], 4.0)
            fair, _away = devig_two_way(-150, 130)
            legacy_pred = old.predict_row(features, base, odds)
            self.assertAlmostEqual(legacy_pred["home_win_prob"], fair, places=6)


class TestWeeklyKellyAndGoLive(unittest.TestCase):
    def _spread_row(self, season, week, *, ev, p_win, margin, spread=-3.0):
        def quote(ev_side, prob):
            return {
                "ev": ev_side, "p_win": prob, "p_loss": 1.0 - prob, "p_push": 0.0,
                "odds": -110.0, "mkt_prob": 0.5, "model_prob": prob,
            }
        quotes = {"spread": {"home": quote(ev, p_win), "away": quote(-ev, 1.0 - p_win)}}
        return {
            "season": season,
            "week": week,
            "y_margin": margin,
            "y_total": 44.0,
            "y_win": 1.0 if margin > 0 else 0.0,
            "spread_line": spread,
            "total_line": 44.0,
            "qa": quotes,
            "qb": quotes,
            "signal_a": {"pred_margin": -spread, "pred_total": 44.0},
            "signal_b": {"ml_market_only": False},
            "odds": {"spread_line": spread, "total_line": 44.0},
        }

    def test_same_week_kelly_uses_the_starting_bankroll(self):
        p_win, p_loss = 0.62, 0.38
        rows = [
            self._spread_row(2024, 5, ev=0.10, p_win=p_win, margin=10.0),
            self._spread_row(2024, 5, ev=0.10, p_win=p_win, margin=14.0),
        ]
        sim = _simulate(rows, "spread", "signal_a", 0.0)
        kelly = fractional_kelly(p_win, p_loss, -110)
        self.assertGreater(kelly, 0.0)
        stake = kelly * 1.0
        simultaneous = 2.0 * grade_bet("win", -110, stake)
        sequential_bank = 1.0
        for _ in range(2):
            sequential_bank += grade_bet("win", -110, kelly * sequential_bank)
        self.assertAlmostEqual(sim["kelly_growth"], simultaneous, places=9)
        self.assertNotAlmostEqual(sim["kelly_growth"], sequential_bank - 1.0, places=4)

        capped = [
            self._spread_row(2024, 6, ev=0.20, p_win=0.9, margin=0.0)
            for _ in range(9)
        ]
        capped_sim = _simulate(capped, "spread", "signal_a", 0.0)
        self.assertAlmostEqual(capped_sim["kelly_growth"], -0.50, places=9)

    def test_shuffled_rows_share_one_kelly_path_per_week(self):
        p_win = 0.62
        ordered = []
        for week, margin in ((1, 10.0), (1, 14.0), (2, 0.0), (3, 7.0)):
            row = self._spread_row(2024, week, ev=0.10, p_win=p_win, margin=margin, spread=-3.5)
            row["game_id"] = f"2024-{week}-{margin}"
            ordered.append(row)
        shuffled = [ordered[2], ordered[0], ordered[3], ordered[1]]
        sorted_sim = _simulate(ordered, "spread", "signal_a", 0.0)
        shuffled_sim = _simulate(shuffled, "spread", "signal_a", 0.0)
        self.assertIsNotNone(sorted_sim["kelly_growth"])
        self.assertAlmostEqual(sorted_sim["kelly_growth"], shuffled_sim["kelly_growth"], places=9)

    def test_go_live_kelly_growth_is_the_nested_stream(self):
        by_season = {}
        test_rows = []
        for season in (2023, 2024):
            rows = []
            for i in range(4):
                margin = 10.0 if i % 2 == 0 else 0.0
                row = self._spread_row(season, i + 1, ev=0.10, p_win=0.62, margin=margin, spread=-3.5)
                row["game_id"] = f"{season}-{i}"
                rows.append(row)
            by_season[season] = rows
            test_rows.extend(rows)
        nested = _nested_consensus_stream(by_season, [2023, 2024], "spread", 0.04)
        self.assertIsNotNone(nested["kelly_growth"])
        in_sample_kelly = nested["kelly_growth"] + 1.5
        betting = {
            "spread": [{
                "strategy": "consensus",
                "cutoff": 0.04,
                "bets": 8,
                "record": "4-4-0",
                "flat_roi": 0.01,
                "kelly_growth": in_sample_kelly,
            }],
        }
        gate = _go_live(by_season, [2023, 2024], None, test_rows, [], betting)
        spread = gate["spread"]
        self.assertAlmostEqual(spread["kelly_growth"], nested["kelly_growth"], places=9)
        self.assertAlmostEqual(spread["nested"]["kelly_growth"], nested["kelly_growth"], places=9)
        self.assertAlmostEqual(spread["in_sample_at_recommended"]["kelly_growth"], in_sample_kelly, places=9)
        self.assertNotAlmostEqual(spread["kelly_growth"], in_sample_kelly, places=4)

    def test_flat_half_fails_skill_even_when_ece_is_zero(self):
        rows = []
        for i in range(40):
            margin = 10.0 if i % 2 == 0 else 0.0
            rows.append(self._spread_row(2024, i + 1, ev=-0.04, p_win=0.5, margin=margin))
        gate = _go_live({2024: rows}, [2024], None, rows, [], {})
        self.assertAlmostEqual(gate["spread"]["ece"], 0.0, places=9)
        self.assertFalse(gate["spread"]["skill_pass"])
        self.assertEqual(gate["spread"]["verdict"], "INFORMATIONAL-ONLY")

    def test_insignificant_or_negative_holdout_streams_stay_informational(self):
        test_rows = []
        by_season = {2023: [], 2024: []}
        for season in (2023, 2024):
            for i in range(20):
                margin = 10.0 if i < 10 else 0.0
                row = self._spread_row(season, i + 1, ev=0.08, p_win=0.58, margin=margin)
                by_season[season].append(row)
                test_rows.append(row)
        holdout = [
            self._spread_row(2026, i + 1, ev=0.08, p_win=0.58, margin=0.0)
            for i in range(12)
        ]
        gate = _go_live(by_season, [2023, 2024], 2026, test_rows, holdout, {})
        spread = gate["spread"]
        self.assertGreaterEqual(spread["p_value"], 0.05)
        self.assertFalse(spread["profit_sig_pass"])
        self.assertLess(spread["holdout_flat_roi"], 0.0)
        self.assertFalse(spread["holdout_pass"])
        self.assertEqual(spread["verdict"], "INFORMATIONAL-ONLY")


class TestPredictorCacheInvalidation(unittest.TestCase):
    def test_refits_engine_on_db_update_and_reloads_on_model_update(self):
        import json
        from unittest.mock import patch
        from model.nfl import predictor as pred_mod
        from model.nfl.database import upsert_games

        with tempfile.TemporaryDirectory() as tmp:
            db = os.path.join(tmp, "nfl.db")
            mdir = os.path.join(tmp, "models")
            os.makedirs(mdir, exist_ok=True)
            meta_path = os.path.join(mdir, "nfl_signal_a_metadata.json")
            with open(meta_path, "w", encoding="utf-8") as fh:
                json.dump({"model_version": "team_v1"}, fh)

            upsert_games([{
                "game_id": "2026_01_NYJ_BUF", "season": 2026, "week": 1, "game_type": "REG",
                "gameday": "2026-09-13", "home_team": "BUF", "away_team": "NYJ",
                "home_score": 21, "away_score": 14, "result": 7, "total": 35,
            }], db_path=db)

            with patch.object(pred_mod.NFLSignalATrainer, "load", return_value=object()) as load_a, \
                 patch.object(pred_mod.NFLSignalBTrainer, "load", return_value=object()):
                p1 = pred_mod.get_nfl_predictor(db_path=db, model_dir=mdir)
                self.assertEqual(p1.model_version, "team_v1")
                eng1 = p1._engine_through(2026, 3)
                # Same DB and week reuses the fitted engine.
                self.assertIs(p1._engine_through(2026, 3), eng1)
                elo_before = eng1.build_matchup_features("BUF", "NYJ", 2026, 3)["home_elo"]

                # Syncing week 2 results while scoring week 3 forces an engine refit.
                upsert_games([{
                    "game_id": "2026_02_MIA_BUF", "season": 2026, "week": 2, "game_type": "REG",
                    "gameday": "2026-09-20", "home_team": "BUF", "away_team": "MIA",
                    "home_score": 38, "away_score": 3, "result": 35, "total": 41,
                }], db_path=db)
                eng2 = p1._engine_through(2026, 3)
                self.assertIsNot(eng2, eng1)
                elo_after = eng2.build_matchup_features("BUF", "NYJ", 2026, 3)["home_elo"]
                self.assertGreater(elo_after, elo_before)

                # Promoting a new model replaces the cached predictor.
                tmp_meta = meta_path + ".new"
                with open(tmp_meta, "w", encoding="utf-8") as fh:
                    json.dump({"model_version": "team_v2_promoted"}, fh)
                os.replace(tmp_meta, meta_path)
                p2 = pred_mod.get_nfl_predictor(db_path=db, model_dir=mdir)
                self.assertIsNot(p2, p1)
                self.assertEqual(p2.model_version, "team_v2_promoted")
                self.assertEqual(load_a.call_count, 2)


if __name__ == "__main__":
    unittest.main()
