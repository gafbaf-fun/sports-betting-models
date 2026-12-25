"""
Strict expanding walk-forward backtest for NFL player-prop models.

For each test season ``S`` the ENTIRE ``NFLPropModelTrainer`` (base models,
inner-OOF blend weights, calibration, dispersion) is refit strictly on
``season < S`` rows and scored out-of-sample on season ``S``.  Metrics per
prop type: MAE/RMSE/R² vs the trailing-EWMA baseline, multi-threshold
Brier / Brier Skill / Log-Loss / ECE vs a Naive Gaussian baseline
``Normal(ewma, train_std)``, and real closing-line ROI against settled rows
in ``nfl_prop_snapshots`` (read-only).

Honest per-prop verdict:
  * ``GO-LIVE`` only if ALL hold: n_decided_bets >= 30,
    n_distinct_bet_games >= 30, real ROI > 0, binomial p < 0.05,
    mean threshold ECE <= 0.03, max threshold ECE <= 0.045, EWMA MAE
    beaten, Gaussian-baseline Brier/LogLoss beaten (and, for Anytime TD,
    Bernoulli-EWMA-baseline Brier/LogLoss beaten);
  * ``CALIBRATED / INFORMATIONAL-ONLY (NO HISTORICAL PROP LINES)`` when
    n_decided_bets < 30, mean ECE <= 0.03, max ECE <= 0.045, EWMA MAE
    beaten and Gaussian (+ Bernoulli EWMA for Anytime TD) baselines beaten;
  * ``FAIL / DO NOT USE`` otherwise, listing the exact failing criteria.
"""
from datetime import datetime, timezone
import argparse
import math
import os
import sys

import numpy as np
import pandas as pd
from scipy import stats as _stats
from scipy.stats import binomtest

_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

import config  # noqa: E402
from model.nfl.espn_props import NFL_PROP_TYPES  # noqa: E402
from model.nfl.key_numbers import american_to_decimal  # noqa: E402
from model.nfl.model_trainer import dump_json, expected_calibration_error  # noqa: E402
from model.nfl.prop_feature_store import PROP_TARGET_COLUMNS  # noqa: E402
from model.nfl.prop_predictor import (  # noqa: E402
    _apply_platt,
    _bucket_value,
    _gamma_shape_from_bundle,
    _model_predict,
    _model_proba,
    _power_law_gamma_shape,
    dist_spec_from_bundle,
    distribution_probs,
)
from model.nfl.prop_trainer import NFLPropModelTrainer, population_mask  # noqa: E402

TEST_SEASONS = (2022, 2023, 2024, 2025, 2026)
HOLDOUT_SEASON = 2026
ECE_LIMIT = 0.03
MIN_REAL_SETTLED = 30
PROFIT_P_VALUE = 0.05

THRESHOLDS = {
    "Passing Yards": (174.5, 199.5, 224.5, 249.5, 274.5, 299.5),
    "Rushing Yards": (24.5, 39.5, 49.5, 59.5, 74.5, 99.5),
    "Receiving Yards": (24.5, 39.5, 49.5, 59.5, 74.5, 99.5),
    "Receptions": (2.5, 3.5, 4.5, 5.5, 6.5),
    "Passing TDs": (0.5, 1.5, 2.5),
    "Anytime TD": (0.5,),
}

EWMA_BASELINE_FEATURE = {
    "Passing Yards": "passing_yards_ewma8",
    "Rushing Yards": "rushing_yards_ewma8",
    "Receiving Yards": "receiving_yards_ewma8",
    "Receptions": "receptions_ewma8",
    "Passing TDs": "passing_tds_ewma5",
    "Anytime TD": "anytime_td_rate_ewma8",
}


# ---------------------------------------------------------------------------
# Batched dist_spec construction (same math as prop_predictor, vectorized)
# ---------------------------------------------------------------------------
def _design(df, columns):
    data = np.zeros((len(df), len(columns)), dtype=float)
    for j, col in enumerate(columns):
        if col in df.columns:
            data[:, j] = pd.to_numeric(df[col], errors="coerce").to_numpy(dtype=float)
    return np.nan_to_num(data, nan=0.0, posinf=0.0, neginf=0.0)


def _batch_dist_specs(bundle, sub, columns):
    """Vectorized equivalent of ``dist_spec_from_bundle`` for one population."""
    if bundle is None or len(sub) == 0:
        return [None] * len(sub)
    X = _design(sub, columns)
    buckets = sub["position_bucket"].astype(object).to_numpy() if "position_bucket" in sub.columns else [None] * len(sub)
    family = str(bundle.get("distribution", "")).lower()
    specs = [None] * len(sub)
    if family == "student_t_pos":
        w = np.asarray(bundle.get("weights", [0.5, 0.5]), dtype=float)
        parts = np.column_stack([_model_predict(bundle["ridge"], X), _model_predict(bundle["hgb"], X)])
        mu = parts @ w
        sp = bundle.get("scale_params") or {}
        std8 = pd.to_numeric(sub["passing_yards_std8"], errors="coerce").fillna(0.0).to_numpy(dtype=float) \
            if "passing_yards_std8" in sub.columns else np.zeros(len(sub))
        sigma = np.clip(
            (float(sp.get("a", 50.0)) + float(sp.get("b", 0.0)) * mu + float(sp.get("c", 0.0)) * std8)
            * float(bundle.get("scale_mult", 1.0) or 1.0),
            25.0, 120.0)
        for i in range(len(sub)):
            specs[i] = {"distribution": "student_t_pos", "mu": max(float(mu[i]), 0.0),
                        "sigma": float(sigma[i]), "df": float(bundle.get("df", 8.0))}
    elif family == "hurdle_gamma":
        wp = np.asarray(bundle.get("p_pos_weights", [0.5, 0.5]), dtype=float)
        p_parts = np.column_stack([_model_proba(bundle["p_pos_lr"], X), _model_proba(bundle["p_pos_hgb"], X)])
        p_pos = np.clip(_apply_platt(bundle.get("p_pos_calibrator"), p_parts @ wp), 0.02, 0.995)
        wm = np.asarray(bundle.get("mu_pos_weights", [0.5, 0.5]), dtype=float)
        log_pred = _model_predict(bundle["mu_pos_ridge_log"], X)
        ridge_bt = np.maximum(1.0, np.exp(np.clip(log_pred, -10.0, 20.0)) * float(bundle.get("smearing", 1.0)) - 1.0)
        hgb_pred = _model_predict(bundle["mu_pos_hgb"], X)
        mu_pos = (np.column_stack([ridge_bt, hgb_pred]) @ wm) * float(bundle.get("mean_recon_scalar", 1.0))
        mu_pos = np.clip(mu_pos, 0.05, None)
        for i in range(len(sub)):
            k = _gamma_shape_from_bundle(bundle, buckets[i], float(mu_pos[i]))
            specs[i] = {"distribution": "hurdle_gamma", "p_pos": float(p_pos[i]),
                        "mu_pos": float(mu_pos[i]), "shape_k": float(k)}
    elif family == "negbin":
        w = np.asarray(bundle.get("weights", [0.5, 0.5]), dtype=float)
        parts = np.column_stack([_model_predict(bundle["poisson"], X), _model_predict(bundle["hgb"], X)])
        mu = np.clip(parts @ w, 0.02, None)
        for i in range(len(sub)):
            r = _bucket_value(bundle.get("r_by_bucket") or {}, buckets[i])
            if r is None:
                r = bundle.get("r_global")
            specs[i] = {"distribution": "negbin", "mu": float(mu[i]),
                        "r": (None if r is None else float(r))}
    elif family == "binary_td":
        w = np.asarray(bundle.get("weights", [1.0 / 3.0] * 3), dtype=float)
        mu_count = np.clip(_model_predict(bundle["poisson_count"], X), 0.0, None)
        parts = np.column_stack([
            _model_proba(bundle["lr"], X), _model_proba(bundle["hgb"], X), 1.0 - np.exp(-mu_count),
        ])
        p_cal = np.clip(_apply_platt(bundle.get("calibrator"), parts @ w), 0.005, 0.95)
        for i in range(len(sub)):
            specs[i] = {"distribution": "binary_td", "p_anytime": float(p_cal[i])}
    else:
        # Fallback: per-row construction.
        for i in range(len(sub)):
            specs[i] = dist_spec_from_bundle(bundle, sub.iloc[i].to_dict(), position_bucket=buckets[i])
    return specs


# ---------------------------------------------------------------------------
# Metric helpers
# ---------------------------------------------------------------------------
def _point_metrics(actual, pred):
    actual = np.asarray(actual, dtype=float)
    pred = np.asarray(pred, dtype=float)
    mask = np.isfinite(actual) & np.isfinite(pred)
    if not mask.any():
        return {"n": 0, "mae": None, "rmse": None, "r2": None, "mean_pred": None, "mean_actual": None}
    err = actual[mask] - pred[mask]
    ss_tot = float(np.sum((actual[mask] - np.mean(actual[mask])) ** 2))
    return {
        "n": int(mask.sum()),
        "mae": float(np.mean(np.abs(err))),
        "rmse": float(np.sqrt(np.mean(err ** 2))),
        "r2": float(1.0 - np.sum(err ** 2) / ss_tot) if ss_tot > 0 else None,
        "mean_pred": float(np.mean(pred[mask])),
        "mean_actual": float(np.mean(actual[mask])),
    }


def _binary_metrics(hit, prob):
    hit = np.asarray(hit, dtype=float)
    prob = np.asarray(prob, dtype=float)
    mask = np.isfinite(hit) & np.isfinite(prob)
    hit, prob = hit[mask], np.clip(prob[mask], 1e-6, 1.0 - 1e-6)
    if len(hit) == 0:
        return {"n": 0, "brier": None, "log_loss": None, "ece": None,
                "mean_pred": None, "mean_actual": None}
    brier = float(np.mean((prob - hit) ** 2))
    ll = float(-np.mean(hit * np.log(prob) + (1.0 - hit) * np.log(1.0 - prob)))
    return {
        "n": int(len(hit)),
        "brier": brier,
        "log_loss": ll,
        "ece": float(expected_calibration_error(hit, prob)),
        "mean_pred": float(np.mean(prob)),
        "mean_actual": float(np.mean(hit)),
    }


def _evaluate_season_prop(trainer, train_df, test_df, prop_type):
    """Out-of-sample arrays for one (season, prop) population."""
    bundle = trainer.bundles.get(prop_type)
    target_col = PROP_TARGET_COLUMNS[prop_type]
    ewma_col = EWMA_BASELINE_FEATURE[prop_type]
    lines = THRESHOLDS[prop_type]
    test_mask = population_mask(test_df, prop_type)
    sub = test_df.loc[test_mask].reset_index(drop=True)
    empty = {
        "n": 0, "y": np.array([]), "proj_mean": np.array([]), "proj_median": np.array([]),
        "proj_std": np.array([]), "ewma": np.array([]), "specs": [],
        "thresholds": {L: {"hit": np.array([]), "p_model": np.array([]), "p_gauss": np.array([])} for L in lines},
        "sub_index": sub,
    }
    if bundle is None or len(sub) == 0:
        return empty
    columns = bundle.get("feature_columns") or []
    specs = _batch_dist_specs(bundle, sub, columns)
    y = pd.to_numeric(sub[target_col], errors="coerce").to_numpy(dtype=float) \
        if target_col in sub.columns else np.full(len(sub), np.nan)
    if prop_type == "Anytime TD":
        y = np.where(np.isfinite(y), (y > 0).astype(float), y)
    ewma = pd.to_numeric(sub[ewma_col], errors="coerce").to_numpy(dtype=float) \
        if ewma_col in sub.columns else np.full(len(sub), np.nan)
    # Gaussian baseline scale fit strictly on train population (season < S).
    train_mask = population_mask(train_df, prop_type)
    train_y = pd.to_numeric(train_df.loc[train_mask, target_col], errors="coerce").to_numpy(dtype=float) \
        if target_col in train_df.columns else np.array([])
    if prop_type == "Anytime TD":
        train_y = np.where(np.isfinite(train_y), (train_y > 0).astype(float), train_y)
    train_std = float(np.nanstd(train_y, ddof=1)) if int(np.isfinite(train_y).sum()) > 1 else 1.0
    if not np.isfinite(train_std) or train_std <= 0:
        train_std = 1.0
    proj_mean = np.full(len(sub), np.nan)
    proj_median = np.full(len(sub), np.nan)
    proj_std = np.full(len(sub), np.nan)
    thr = {L: {"hit": (y > L).astype(float), "p_model": np.full(len(sub), np.nan),
              "p_gauss": _stats.norm.sf((L - ewma) / train_std)} for L in lines}
    for i, spec in enumerate(specs):
        if spec is None:
            continue
        base = distribution_probs(spec, lines[0])
        proj_mean[i], proj_median[i], proj_std[i] = base["proj_mean"], base["proj_median"], base["proj_std"]
        for L in lines:
            thr[L]["p_model"][i] = distribution_probs(spec, float(L))["p_over"]
    return {
        "n": int(len(sub)), "y": y, "proj_mean": proj_mean, "proj_median": proj_median,
        "proj_std": proj_std, "ewma": ewma, "specs": specs, "thresholds": thr,
        "sub_index": sub, "train_std": train_std,
    }


def _summarize_block(collected_list, prop_type):
    """Pool per-season collected arrays into one metrics block."""
    ys, pms, ews = [], [], []
    lines = THRESHOLDS[prop_type]
    thr_model = {L: [] for L in lines}
    thr_gauss = {L: [] for L in lines}
    thr_hit = {L: [] for L in lines}
    for block in collected_list:
        if block["n"] == 0:
            continue
        ys.append(block["y"])
        pms.append(block["proj_mean"])
        ews.append(block["ewma"])
        for L in lines:
            thr_hit[L].append(block["thresholds"][L]["hit"])
            thr_model[L].append(block["thresholds"][L]["p_model"])
            thr_gauss[L].append(block["thresholds"][L]["p_gauss"])
    _empty_block = {"n": 0, "model": _point_metrics([], []), "ewma_baseline": _point_metrics([], []),
                    "thresholds": [], "mean_threshold_brier": None, "mean_threshold_log_loss": None,
                    "mean_threshold_ece": None, "max_threshold_ece": None,
                    "gaussian_baseline": {"mean_threshold_brier": None, "mean_threshold_log_loss": None},
                    "bernoulli_ewma_baseline": {"mean_threshold_brier": None, "mean_threshold_log_loss": None}}
    if not ys:
        return _empty_block
    y = np.concatenate(ys)
    pm = np.concatenate(pms)
    ew = np.concatenate(ews)
    is_anytime = str(prop_type) == "Anytime TD"
    # Proper Bernoulli EWMA baseline for Anytime TD: p = clip(ewma8, .01, .99)
    p_bern_all = np.clip(np.asarray(ew, dtype=float), 0.01, 0.99) if is_anytime else None
    per_line = []
    briers, lls_, eces, g_briers, g_lls, b_briers, b_lls = [], [], [], [], [], [], []
    for L in lines:
        hit = np.concatenate(thr_hit[L]) if thr_hit[L] else np.array([])
        p_model = np.concatenate(thr_model[L]) if thr_model[L] else np.array([])
        p_gauss = np.concatenate(thr_gauss[L]) if thr_gauss[L] else np.array([])
        m = _binary_metrics(hit, p_model)
        g = _binary_metrics(hit, p_gauss)
        bern = _binary_metrics(hit, p_bern_all) if is_anytime else {"brier": None, "log_loss": None}
        per_line.append({
            "line": float(L), "n": m["n"],
            "model_brier": m["brier"], "model_log_loss": m["log_loss"], "model_ece": m["ece"],
            "gaussian_brier": g["brier"], "gaussian_log_loss": g["log_loss"], "gaussian_ece": g["ece"],
            "bernoulli_ewma_brier": bern["brier"], "bernoulli_ewma_log_loss": bern["log_loss"],
            "brier_skill_vs_gaussian": (float(1.0 - m["brier"] / g["brier"])
                                        if m["brier"] is not None and g["brier"] else None),
            "brier_skill_vs_bernoulli_ewma": (float(1.0 - m["brier"] / bern["brier"])
                                              if bern["brier"] is not None and m["brier"] is not None and bern["brier"] else None),
            "mean_pred_hit_rate": m["mean_pred"], "actual_hit_rate": m["mean_actual"],
        })
        if m["brier"] is not None:
            briers.append(m["brier"]); lls_.append(m["log_loss"]); eces.append(m["ece"])
        if g["brier"] is not None:
            g_briers.append(g["brier"]); g_lls.append(g["log_loss"])
        if bern["brier"] is not None:
            b_briers.append(bern["brier"]); b_lls.append(bern["log_loss"])
    return {
        "n": int(len(y)),
        "model": _point_metrics(y, pm),
        "ewma_baseline": _point_metrics(y, ew),
        "thresholds": per_line,
        "mean_pred_hit_rate": float(np.mean([r["mean_pred_hit_rate"] for r in per_line if r["mean_pred_hit_rate"] is not None])) if per_line else None,
        "mean_actual_hit_rate": float(np.mean([r["actual_hit_rate"] for r in per_line if r["actual_hit_rate"] is not None])) if per_line else None,
        "mean_threshold_brier": float(np.mean(briers)) if briers else None,
        "mean_threshold_log_loss": float(np.mean(lls_)) if lls_ else None,
        "mean_threshold_ece": float(np.mean(eces)) if eces else None,
        "max_threshold_ece": float(np.max(eces)) if eces else None,
        "gaussian_baseline": {
            "mean_threshold_brier": float(np.mean(g_briers)) if g_briers else None,
            "mean_threshold_log_loss": float(np.mean(g_lls)) if g_lls else None,
        },
        "bernoulli_ewma_baseline": {
            "mean_threshold_brier": float(np.mean(b_briers)) if b_briers else None,
            "mean_threshold_log_loss": float(np.mean(b_lls)) if b_lls else None,
        },
    }


# ---------------------------------------------------------------------------
# Real closing-line ROI from nfl_prop_snapshots (read-only)
# ---------------------------------------------------------------------------
def _load_snapshots(db_path):
    import sqlite3

    path = os.path.abspath(str(db_path))
    if not os.path.exists(path):
        return pd.DataFrame()
    conn = sqlite3.connect(f"file:{path}?mode=ro", uri=True)
    try:
        exists = conn.execute(
            "SELECT 1 FROM sqlite_master WHERE type='table' AND name='nfl_prop_snapshots'"
        ).fetchone()
        if not exists:
            return pd.DataFrame()
        conn.row_factory = sqlite3.Row
        return pd.DataFrame([dict(r) for r in conn.execute("SELECT * FROM nfl_prop_snapshots")])
    except Exception:
        return pd.DataFrame()
    finally:
        conn.close()


def _truthy(value):
    if value is None:
        return False
    if isinstance(value, str):
        return value.strip().lower() in ("true", "1", "yes", "y", "t")
    try:
        return bool(value)
    except (TypeError, ValueError):
        return False


def _finite(value):
    try:
        out = float(value)
    except (TypeError, ValueError):
        return None
    return out if math.isfinite(out) else None


def _related_bet_penalty(residuals_by_game):
    """How many times fewer independent bets the decided bets are worth (>= 1.0).

    Bets in one game (same script, teammates, alternate lines) tend to win or lose together.
    This is the variance of the per-game totals over the variance if every bet were independent:
    1.0 when related bets do not move together, up to the bets per game when they always do.
    """
    per_bet = sum(r * r for rs in residuals_by_game.values() for r in rs)
    per_game = sum(sum(rs) ** 2 for rs in residuals_by_game.values())
    return max(1.0, per_game / per_bet) if per_bet > 0 else 1.0


def _real_line_roi(snapshots_df, prop_type, actual_lookup, spec_lookup):
    """Flat-stake ROI betting model-positive-EV sides at REAL (non-estimated) prices."""
    empty = {
        "n_snapshots_considered": 0, "n_real_settled": 0, "n_bets": 0,
        "n_decided_bets": 0, "n_distinct_bet_games": 0, "n_distinct_settled_games": 0,
        "wins": 0, "losses": 0, "pushes": 0, "record": "0-0-0",
        "flat_roi": None, "flat_profit_units": 0.0, "p_value": None, "p_breakeven": None,
        "note": "No settled real-priced snapshot rows to evaluate.",
    }
    if snapshots_df is None or len(snapshots_df) == 0 or "prop_type" not in snapshots_df.columns:
        return empty
    target_col = PROP_TARGET_COLUMNS[prop_type]
    # Deduplicate snapshots per (game_id, player_id, prop_type, line,
    # is_alternate) keeping ONLY the latest pre-game snapshot by
    # snapshot_time, so repeated snapshots of one player-game never
    # inflate bet/settled counts.
    _deduped = {}
    _dedup_order = []
    for _rec in snapshots_df.to_dict(orient="records"):
        if str(_rec.get("prop_type")) != prop_type:
            continue
        _gid = str(_rec.get("game_id")) if _rec.get("game_id") is not None else None
        _pid = str(_rec.get("player_id")) if _rec.get("player_id") is not None else None
        _line_key = _finite(_rec.get("line"))
        _key = (_gid, _pid, str(_rec.get("prop_type")), _line_key, _truthy(_rec.get("is_alternate")))
        _snap_time = str(_rec.get("snapshot_time") or "")
        if _key not in _deduped:
            _deduped[_key] = (_snap_time, _rec)
            _dedup_order.append(_key)
        elif _snap_time >= _deduped[_key][0]:
            _deduped[_key] = (_snap_time, _rec)
    settled_player_games = set()
    residuals_by_game = {}  # decided bets: result minus break-even probability
    wins = losses = pushes = 0
    profit = 0.0
    breakeven_sum = 0.0
    considered = 0
    for rec in [_deduped[k][1] for k in _dedup_order]:
        if str(rec.get("prop_type")) != prop_type:
            continue
        if _truthy(rec.get("odds_estimated")):
            continue  # estimated -115 is not a real closing price
        over_price, under_price = _finite(rec.get("over_price")), _finite(rec.get("under_price"))
        if over_price is not None and abs(over_price) < 100:
            over_price = None
        if under_price is not None and abs(under_price) < 100:
            under_price = None
        if over_price is None and under_price is None:
            continue
        line = _finite(rec.get("line"))
        season = rec.get("season")
        game_id = str(rec.get("game_id")) if rec.get("game_id") is not None else None
        player_id = str(rec.get("player_id")) if rec.get("player_id") is not None else None
        if line is None or game_id is None or player_id is None:
            continue
        considered += 1
        actual_row = actual_lookup.get((game_id, player_id))
        if actual_row is None:
            continue
        actual = _finite(actual_row.get(target_col))
        if actual is None:
            continue
        if prop_type == "Anytime TD":
            actual = 1.0 if actual > 0 else 0.0
        spec = spec_lookup.get((season, game_id, player_id, prop_type))
        if spec is None:
            continue
        # Only count settled after a walk-forward spec match, once per
        # distinct settled player-game.
        settled_player_games.add((game_id, player_id))
        probs = distribution_probs(spec, line)
        p_over, p_under = probs["p_over"], probs["p_under"]
        candidates = []
        if over_price is not None and p_over is not None:
            ev_o = p_over * (american_to_decimal(over_price) - 1.0) - p_under
            candidates.append(("over", ev_o, over_price))
        if under_price is not None and p_under is not None and not _truthy(rec.get("over_only")):
            ev_u = p_under * (american_to_decimal(under_price) - 1.0) - p_over
            candidates.append(("under", ev_u, under_price))
        if not candidates:
            continue
        side, ev, price = max(candidates, key=lambda c: c[1])
        if ev <= 0:
            continue
        # Outcome with exact-line push handling.
        if abs(actual - line) < 1e-9 and abs(line - round(line)) < 1e-9:
            outcome = "push"
        else:
            went_over = actual > line
            outcome = "win" if went_over == (side == "over") else "loss"
        if outcome == "push":
            pushes += 1
            continue
        breakeven = 1.0 / american_to_decimal(price)
        residuals_by_game.setdefault(game_id, []).append((1.0 if outcome == "win" else 0.0) - breakeven)
        breakeven_sum += breakeven
        if outcome == "win":
            wins += 1
            profit += american_to_decimal(price) - 1.0
        else:
            losses += 1
            profit -= 1.0
    settled = len(settled_player_games)
    bets = wins + losses + pushes
    decided = wins + losses
    p_be = breakeven_sum / decided if decided else None
    p_value = None
    note = "Settled rows joined to walk-forward specs; only non-estimated prices bet." if settled else empty["note"]
    penalty = _related_bet_penalty(residuals_by_game)
    if decided and p_be is not None and 0.0 < p_be < 1.0:
        # Shrink the sample by the penalty, rounding against the model.
        eff_wins = math.floor(wins / penalty + 1e-9)
        eff_bets = max(eff_wins, math.ceil(decided / penalty - 1e-9))
        p_value = float(binomtest(eff_wins, eff_bets, float(p_be), alternative="greater").pvalue)
        if penalty > 1.0:
            note += f" Related bets penalized: {decided} decided bets count as {decided / penalty:.1f} in the binomial test."
    return {
        "n_snapshots_considered": int(considered),
        "n_real_settled": int(settled),
        "n_distinct_settled_games": len({gid for gid, _ in settled_player_games}),
        "n_bets": int(bets),
        "n_decided_bets": int(decided),
        "n_distinct_bet_games": int(len(residuals_by_game)),
        "related_bet_penalty": float(penalty),
        "wins": int(wins), "losses": int(losses), "pushes": int(pushes),
        "record": f"{wins}-{losses}-{pushes}",
        "flat_roi": float(profit / bets) if bets else None,
        "flat_profit_units": float(profit),
        "p_value": p_value,
        "p_breakeven": p_be,
        "note": note,
    }


# ---------------------------------------------------------------------------
# Honest verdict
# ---------------------------------------------------------------------------
MAX_THRESHOLD_ECE_LIMIT = 0.045


def _verdict(overall, real, prop_type=None):
    ece = overall.get("mean_threshold_ece")
    max_ece = overall.get("max_threshold_ece")
    if max_ece is None and overall.get("thresholds"):
        _eces = [r.get("model_ece") for r in overall["thresholds"] if r.get("model_ece") is not None]
        max_ece = float(np.max(_eces)) if _eces else None
    ece_ok = ece is not None and ece <= ECE_LIMIT
    max_ece_ok = max_ece is not None and max_ece <= MAX_THRESHOLD_ECE_LIMIT
    model_mae = (overall.get("model") or {}).get("mae")
    ewma_mae = (overall.get("ewma_baseline") or {}).get("mae")
    beats_ewma = model_mae is not None and ewma_mae is not None and model_mae < ewma_mae
    mb, ml = overall.get("mean_threshold_brier"), overall.get("mean_threshold_log_loss")
    gb = (overall.get("gaussian_baseline") or {}).get("mean_threshold_brier")
    gl = (overall.get("gaussian_baseline") or {}).get("mean_threshold_log_loss")
    beats_gauss = (
        mb is not None and gb is not None and ml is not None and gl is not None
        and mb < gb and ml < gl
    )
    # Bernoulli EWMA baseline (Anytime TD): clip(anytime_td_rate_ewma8,.01,.99)
    _bern = overall.get("bernoulli_ewma_baseline") or {}
    bb, bl = _bern.get("mean_threshold_brier"), _bern.get("mean_threshold_log_loss")
    _is_anytime = (prop_type == "Anytime TD") or (bb is not None and bl is not None)
    beats_bern = (
        mb is not None and bb is not None and ml is not None and bl is not None
        and mb < bb and ml < bl
    ) if _is_anytime else True
    n_real = int(real.get("n_real_settled") or 0)
    n_decided = int(real.get("n_decided_bets") or 0)
    n_distinct_bet = int(real.get("n_distinct_bet_games") or 0)
    roi = real.get("flat_roi")
    p_value = real.get("p_value")
    criteria = {
        "n_real_settled_ge_30": bool(n_real >= MIN_REAL_SETTLED),
        "n_decided_bets_ge_30": bool(n_decided >= 30),
        "n_distinct_bet_games_ge_30": bool(n_distinct_bet >= 30),
        "real_roi_positive": bool(roi is not None and roi > 0),
        "flat_roi_positive": bool(roi is not None and roi > 0),
        "binomial_p_lt_0.05": bool(p_value is not None and p_value < PROFIT_P_VALUE),
        "mean_threshold_ece_le_0.03": bool(ece_ok),
        "max_threshold_ece_le_0.045": bool(max_ece_ok),
        "beats_ewma_mae": bool(beats_ewma),
        "beats_ewma": bool(beats_ewma),
        "beats_gaussian_brier_and_logloss": bool(beats_gauss),
        "beats_gauss": bool(beats_gauss),
        "beats_bernoulli_ewma_brier_and_logloss": bool(beats_bern) if _is_anytime else None,
        "beats_bernoulli_ewma": bool(beats_bern) if _is_anytime else None,
    }
    failures = []
    if not criteria["n_decided_bets_ge_30"]:
        failures.append(f"n_decided_bets {n_decided} < 30")
    if not criteria["n_distinct_bet_games_ge_30"]:
        failures.append(f"n_distinct_bet_games {n_distinct_bet} < 30")
    if not criteria["real_roi_positive"]:
        failures.append(f"real closing-line ROI {roi} is not > 0")
    if not criteria["binomial_p_lt_0.05"]:
        failures.append(f"binomial p-value {p_value} is not < 0.05")
    if not criteria["mean_threshold_ece_le_0.03"]:
        failures.append(f"mean threshold ECE {ece} > {ECE_LIMIT}")
    if not criteria["max_threshold_ece_le_0.045"]:
        failures.append(f"max threshold ECE {max_ece} > {MAX_THRESHOLD_ECE_LIMIT}")
    if not beats_ewma:
        failures.append(f"model MAE {model_mae} does not beat EWMA MAE {ewma_mae}")
    if not beats_gauss:
        failures.append(
            f"multi-threshold Brier/LogLoss (model {mb}/{ml}) do not both beat Gaussian baseline ({gb}/{gl})")
    if _is_anytime and not beats_bern:
        failures.append(
            f"multi-threshold Brier/LogLoss (model {mb}/{ml}) do not both beat Bernoulli EWMA baseline ({bb}/{bl})")
    go_live = all([
        criteria["n_decided_bets_ge_30"], criteria["n_distinct_bet_games_ge_30"],
        criteria["real_roi_positive"], criteria["binomial_p_lt_0.05"],
        criteria["mean_threshold_ece_le_0.03"], criteria["max_threshold_ece_le_0.045"],
        bool(beats_ewma), bool(beats_gauss),
    ]) and (bool(beats_bern) if _is_anytime else True)
    if go_live:
        verdict = "GO-LIVE"
        reason = (f"n_decided_bets={n_decided}, n_distinct_bet_games={n_distinct_bet}, "
                  f"n_real_settled={n_real}, real ROI={roi:.4f}, binomial p={p_value:.4f}, "
                  f"mean threshold ECE={ece:.4f} <= {ECE_LIMIT}, max threshold ECE={max_ece:.4f} "
                  f"<= {MAX_THRESHOLD_ECE_LIMIT}, beats EWMA MAE and Gaussian baseline"
                  + (" and Bernoulli EWMA baseline" if _is_anytime else "")
                  + " — all go-live criteria pass.")
    elif (n_decided < 30 and ece_ok and max_ece_ok and beats_ewma and beats_gauss
          and (beats_bern if _is_anytime else True)):
        verdict = "CALIBRATED / INFORMATIONAL-ONLY (NO HISTORICAL PROP LINES)"
        _bern_txt = (f", multi-threshold Brier {mb:.4f} < Bernoulli EWMA {bb:.4f} and "
                     f"LogLoss {ml:.4f} < Bernoulli EWMA {bl:.4f}") if _is_anytime else ""
        reason = (f"n_decided_bets={n_decided} < 30 (no historical prop lines settled), "
                  f"mean threshold ECE={ece:.4f} <= {ECE_LIMIT}, max threshold ECE={max_ece:.4f} "
                  f"<= {MAX_THRESHOLD_ECE_LIMIT}, model MAE {model_mae:.4f} beats EWMA {ewma_mae:.4f}, "
                  f"multi-threshold Brier {mb:.4f} < Gaussian {gb:.4f} and LogLoss {ml:.4f} < Gaussian {gl:.4f}"
                  f"{_bern_txt}.")
    else:
        verdict = "FAIL / DO NOT USE"
        reason = "Failing criteria: " + "; ".join(failures) + "."
        criteria["failing"] = list(failures)
    return verdict, reason, criteria


# ---------------------------------------------------------------------------
# Core walk-forward over a pre-built frame
# ---------------------------------------------------------------------------
def run_prop_backtest_on_frame(df, test_seasons=TEST_SEASONS, snapshots_df=None, verbose=True):
    test_seasons = [int(s) for s in test_seasons]
    df = df.copy()
    df["_season_num"] = pd.to_numeric(df["season"], errors="coerce") if "season" in df.columns else np.nan
    collected = {pt: {} for pt in NFL_PROP_TYPES}
    spec_lookup = {}
    for season in test_seasons:
        train_df = df[df["_season_num"] < season].drop(columns=["_season_num"]).reset_index(drop=True)
        test_df = df[df["_season_num"] == season].drop(columns=["_season_num"]).reset_index(drop=True)
        if verbose:
            print(f"[prop-backtest] season {season}: train rows={len(train_df)}, test rows={len(test_df)}", flush=True)
        if len(train_df) < 100 or len(test_df) == 0:
            if verbose:
                print(f"[prop-backtest] skipping {season}: insufficient train/test rows", flush=True)
            for pt in NFL_PROP_TYPES:
                collected[pt][season] = {"n": 0, "y": np.array([]), "proj_mean": np.array([]),
                                          "proj_median": np.array([]), "proj_std": np.array([]),
                                          "ewma": np.array([]), "specs": [],
                                          "thresholds": {L: {"hit": np.array([]), "p_model": np.array([]),
                                                             "p_gauss": np.array([])} for L in THRESHOLDS[pt]},
                                          "sub_index": test_df.iloc[0:0]}
            continue
        trainer = NFLPropModelTrainer(verbose=False)
        trainer.fit(train_df)
        for prop_type in NFL_PROP_TYPES:
            block = _evaluate_season_prop(trainer, train_df, test_df, prop_type)
            collected[prop_type][season] = block
            sub = block.get("sub_index")
            specs = block.get("specs") or []
            if sub is not None and len(sub) and "game_id" in sub.columns and "player_id" in sub.columns:
                game_ids = sub["game_id"].astype(str).to_numpy()
                player_ids = sub["player_id"].astype(str).to_numpy()
                for i, spec in enumerate(specs):
                    if spec is not None:
                        spec_lookup[(season, game_ids[i], player_ids[i], prop_type)] = spec
            if verbose:
                print(f"[prop-backtest] {season} {prop_type}: n={block['n']}", flush=True)

    # Actuals lookup for settled snapshot rows: (game_id, player_id) -> target values.
    actual_lookup = {}
    if "game_id" in df.columns and "player_id" in df.columns:
        for rec in df.to_dict(orient="records"):
            key = (str(rec.get("game_id")), str(rec.get("player_id")))
            if key not in actual_lookup:
                actual_lookup[key] = rec

    props = {}
    for prop_type in NFL_PROP_TYPES:
        by_season = collected[prop_type]
        overall = _summarize_block([by_season[s] for s in test_seasons if s in by_season], prop_type)
        per_season = {str(s): _summarize_block([by_season[s]], prop_type) for s in test_seasons if s in by_season}
        holdout = per_season.get(str(HOLDOUT_SEASON)) or _summarize_block([], prop_type)
        real = _real_line_roi(snapshots_df, prop_type, actual_lookup, spec_lookup)
        verdict, reason, criteria = _verdict(overall, real, prop_type=prop_type)
        props[prop_type] = {
            "distribution": {"Passing Yards": "student_t_pos", "Rushing Yards": "hurdle_gamma",
                             "Receiving Yards": "hurdle_gamma", "Receptions": "negbin",
                             "Passing TDs": "negbin", "Anytime TD": "binary_td"}[prop_type],
            "overall": overall,
            "per_season": per_season,
            "holdout_2026": holdout,
            "real_line_roi": real,
            "verdict": verdict,
            "reason": reason,
            "criteria": criteria,
        }
    report = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "test_seasons": test_seasons,
        "holdout_season": HOLDOUT_SEASON,
        "props": props,
        "rules": {
            "protocol": "expanding walk-forward: for season S train ENTIRE model on season < S only",
            "ece_limit": ECE_LIMIT,
            "max_threshold_ece_limit": MAX_THRESHOLD_ECE_LIMIT,
            "min_real_settled": MIN_REAL_SETTLED,
            "min_decided_bets": 30,
            "min_distinct_bet_games": 30,
            "profit_p_value": PROFIT_P_VALUE,
            "thresholds": {k: list(v) for k, v in THRESHOLDS.items()},
            "ewma_baseline_feature": dict(EWMA_BASELINE_FEATURE),
            "gaussian_baseline": "Normal(ewma_baseline, train_std) with train_std fit on season < S population",
            "bernoulli_ewma_baseline": "Anytime TD only: clip(anytime_td_rate_ewma8, 0.01, 0.99)",
        },
    }
    return report


def _fmt(value, digits=4):
    if value is None:
        return "—"
    try:
        out = float(value)
    except (TypeError, ValueError):
        return "—"
    return f"{out:.{digits}f}" if math.isfinite(out) else "—"


def _fmt_pct(value, signed=True):
    if value is None:
        return "—"
    out = float(value)
    return f"{100.0 * out:+.1f}%" if signed else f"{100.0 * out:.1f}%"


def _render_markdown(report):
    lines = [
        "# NFL player-prop walk-forward backtest (Phase 2, Milestone 2B)",
        "",
        "Strictly expanding walk-forward: for each test season S the entire distributional "
        "model (base ensembles, inner-OOF blend weights, dispersion/shape/df parameters and "
        "probability calibrators) is retrained only on rows with `season < S` and scored "
        "out-of-sample on season S. Features are point-in-time from `NFLPropFeatureEngine`. "
        "Pre-game population filters exclude backup QBs from Passing props.",
        "",
        "Honest go-live gate per prop (ALL required for GO-LIVE): >= 30 decided real "
        "closing-line bets across >= 30 distinct bet games, real ROI > 0, one-sided "
        "binomial p < 0.05 vs break-even (bets sharing a game count for less when they win "
        "and lose together), mean multi-threshold ECE <= 0.03, max threshold "
        "ECE <= 0.045, beats trailing-EWMA MAE, beats Naive Gaussian Brier/LogLoss, and "
        "(Anytime TD) beats Bernoulli-EWMA `clip(anytime_td_rate_ewma8,0.01,0.99)` "
        "Brier/LogLoss. Without >= 30 decided bets, a calibrated prop (mean ECE <= 0.03, "
        "max ECE <= 0.045) beating those baselines is CALIBRATED / INFORMATIONAL-ONLY; "
        "anything else is FAIL / DO NOT USE with the failing criteria listed.",
        "",
        "## Overall verdicts",
        "",
        "| Prop | n | Model MAE | EWMA MAE | MAE edge | Model Brier | Gauss Brier | Model LogLoss | Gauss LogLoss | Mean thr ECE | Max thr ECE | Real settled | Real ROI | Verdict |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |",
    ]
    for prop_type, block in report["props"].items():
        o = block["overall"]
        model, ewma = o.get("model") or {}, o.get("ewma_baseline") or {}
        gauss = o.get("gaussian_baseline") or {}
        edge = None
        if model.get("mae") is not None and ewma.get("mae") is not None:
            edge = ewma["mae"] - model["mae"]
        real = block["real_line_roi"]
        lines.append(
            "| {p} | {n} | {mmae} | {emae} | {edge} | {mb} | {gb} | {ml} | {gl} | {ece} | {mece} | {nreal} | {roi} | {v} |".format(
                p=prop_type, n=o.get("n", 0),
                mmae=_fmt(model.get("mae"), 3), emae=_fmt(ewma.get("mae"), 3), edge=_fmt(edge, 3),
                mb=_fmt(o.get("mean_threshold_brier")), gb=_fmt(gauss.get("mean_threshold_brier")),
                ml=_fmt(o.get("mean_threshold_log_loss")), gl=_fmt(gauss.get("mean_threshold_log_loss")),
                ece=_fmt(o.get("mean_threshold_ece"), 4), mece=_fmt(o.get("max_threshold_ece"), 4),
                nreal=real.get("n_real_settled", 0), roi=_fmt_pct(real.get("flat_roi")),
                v=block["verdict"],
            )
        )
    lines.append("")
    for prop_type, block in report["props"].items():
        lines.append(f"- **{prop_type}** — {block['verdict']}. {block['reason']}")
    lines.extend(["", "## Per-season detail", ""])
    for prop_type, block in report["props"].items():
        lines.extend([f"### {prop_type} ({block['distribution']})", "",
                      "| Season | n | Model MAE | EWMA MAE | Model RMSE | EWMA RMSE | Model R² | Mean thr ECE | Verdict basis |",
                      "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |"])
        for season in sorted(block["per_season"].keys(), key=lambda s: int(s)):
            s_block = block["per_season"][season]
            model, ewma = s_block.get("model") or {}, s_block.get("ewma_baseline") or {}
            basis = "2026 holdout_like" if season == "2026" else ""
            lines.append(
                "| {s} | {n} | {mmae} | {emae} | {mrmse} | {ermse} | {r2} | {ece} | {b} |".format(
                    s=season, n=s_block.get("n", 0),
                    mmae=_fmt(model.get("mae"), 3), emae=_fmt(ewma.get("mae"), 3),
                    mrmse=_fmt(model.get("rmse"), 3), ermse=_fmt(ewma.get("rmse"), 3),
                    r2=_fmt(model.get("r2"), 3), ece=_fmt(s_block.get("mean_threshold_ece"), 4), b=basis,
                )
            )
        lines.append("")
        # Threshold table (overall).
        lines.extend(["| Line | n | Model Brier | Gauss Brier | Brier skill | Model LogLoss | Gauss LogLoss | Model ECE | Pred hit | Actual hit |",
                      "| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"])
        for row in block["overall"].get("thresholds", []):
            lines.append(
                "| {L} | {n} | {mb} | {gb} | {sk} | {ml} | {gl} | {ece} | {mp} | {ap} |".format(
                    L=row["line"], n=row["n"],
                    mb=_fmt(row.get("model_brier")), gb=_fmt(row.get("gaussian_brier")),
                    sk=_fmt(row.get("brier_skill_vs_gaussian")),
                    ml=_fmt(row.get("model_log_loss")), gl=_fmt(row.get("gaussian_log_loss")),
                    ece=_fmt(row.get("model_ece"), 4),
                    mp=_fmt(row.get("mean_pred_hit_rate"), 4), ap=_fmt(row.get("actual_hit_rate"), 4),
                )
            )
        lines.append("")
    lines.extend([
        "## Real closing-line ROI",
        "",
        "Evaluated against settled rows in `nfl_prop_snapshots` (read-only DB open) joined to "
        "walk-forward projections. Only non-estimated bookmaker prices are bet. When the "
        "snapshot table contains no settled real-priced rows, `n_real_settled` is 0 and no prop "
        "can be GO-LIVE — this is reported honestly rather than filled with estimated prices.",
        "",
    ])
    for prop_type, block in report["props"].items():
        real = block["real_line_roi"]
        lines.append(
            f"- **{prop_type}**: settled={real['n_real_settled']}, bets={real['n_bets']} "
            f"({real['record']}), flat ROI={_fmt_pct(real.get('flat_roi'))}, "
            f"binomial p={_fmt(real.get('p_value'), 4)}. {real.get('note', '')}"
        )
    lines.extend([
        "",
        "## Notes",
        "",
        "- Gaussian baseline: `Normal(ewma_baseline, train_std)` where `train_std` is the "
        "population target std fit strictly on `season < S` rows.",
        "- Anytime TD point metrics compare the Bernoulli mean `p_anytime` (E[y_anytime_td]) "
        "against the binary outcome and the `anytime_td_rate_ewma8` baseline; its threshold ladder is the single 0.5 line. "
        "The Poisson-implied rate `lam = -ln(1-p)` is used only for 2+/3+ milestone probabilities.",
        "- Production artifacts (`data/models/nfl/props/`) are trained separately on all "
        "seasons after this backtest; they never overwrite Phase 1 signal models.",
        "",
    ])
    return "\n".join(lines)


def run_nfl_prop_walk_forward_backtest(db_path=None, test_seasons=TEST_SEASONS,
                                       save_dir=None, write_report=True, verbose=True):
    """Build the point-in-time prop dataset (read-only), backtest, optionally write artifacts."""
    from model.nfl.prop_feature_store import build_nfl_prop_training_dataset

    db_path = db_path or config.NFL_DATABASE_PATH
    save_dir = save_dir or config.NFL_MODEL_DIR
    if verbose:
        print(f"[prop-backtest] building point-in-time prop dataset from {db_path} (read-only)", flush=True)
    df = build_nfl_prop_training_dataset(db_path)
    snapshots = _load_snapshots(db_path)
    if verbose:
        print(f"[prop-backtest] snapshots rows={len(snapshots)}", flush=True)
    report = run_prop_backtest_on_frame(df, test_seasons=test_seasons, snapshots_df=snapshots, verbose=verbose)
    report["db_path"] = os.path.abspath(str(db_path))
    report["n_dataset_rows"] = int(len(df))
    report["n_snapshot_rows"] = int(len(snapshots))
    if write_report:
        os.makedirs(save_dir, exist_ok=True)
        dump_json(os.path.join(save_dir, "prop_backtest_summary.json"), report)
        with open(os.path.join(save_dir, "PROP_BACKTEST_REPORT.md"), "w", encoding="utf-8") as handle:
            handle.write(_render_markdown(report))
        if verbose:
            print(f"[prop-backtest] wrote {os.path.join(save_dir, 'PROP_BACKTEST_REPORT.md')}", flush=True)
            print(f"[prop-backtest] wrote {os.path.join(save_dir, 'prop_backtest_summary.json')}", flush=True)
    if verbose:
        for prop_type, block in report["props"].items():
            print(f"[prop-backtest] {prop_type}: {block['verdict']} — {block['reason']}", flush=True)
    return report


def main(argv=None):
    parser = argparse.ArgumentParser(description="NFL prop walk-forward backtest")
    parser.add_argument("--write-report", action="store_true")
    parser.add_argument("--db-path", default=None)
    parser.add_argument("--out-dir", default=None)
    args = parser.parse_args(argv)
    if not args.write_report:
        parser.error("--write-report is required")
    run_nfl_prop_walk_forward_backtest(db_path=args.db_path, save_dir=args.out_dir, write_report=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
