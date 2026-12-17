"""
Strict season-by-season walk-forward backtest for the NFL dual-signal model.

For each test season S the ensembles are trained only on completed games with
season < S. Closing lines are the bet prices. Pushes settle at $0 net.
"""
from datetime import datetime, timezone
from itertools import groupby
import os
import sys

import numpy as np
import pandas as pd
from scipy.stats import binomtest
from sklearn.metrics import log_loss

_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

import config  # noqa: E402
from model.nfl.config import NFL_TRAINING_START_SEASON  # noqa: E402
from model.nfl.feature_store import build_nfl_training_dataset  # noqa: E402
from model.nfl.key_numbers import american_to_decimal, american_to_implied  # noqa: E402
from model.nfl.market_model import NFLSignalBTrainer  # noqa: E402
from model.nfl.model_trainer import (  # noqa: E402
    NFLSignalATrainer,
    dump_json,
    expected_calibration_error,
)
from model.nfl.predictor import (  # noqa: E402
    MARKETS,
    decide_consensus,
    fractional_kelly,
    price_signal,
)

EV_CUTOFFS = (0.00, 0.02, 0.03, 0.04, 0.05, 0.06, 0.08)
MIN_GO_LIVE_BETS = 30
ECE_LIMIT = 0.03
NESTED_MIN_BETS = 10          # min bets on prior test seasons to select a nested cutoff
HOLDOUT_MIN_BETS = 10         # min decided holdout bets for a hard ROI >= 0 check
HOLDOUT_SOFT_MIN_BETS = 5     # 5..9 decided holdout bets: fail only if ROI < -10%
HOLDOUT_SOFT_ROI_FLOOR = -0.10
PROFIT_P_VALUE = 0.05
WEEKLY_KELLY_CAP = 0.50       # max total bankroll fraction staked in one week
ODDS_COLUMNS = (
    "home_moneyline", "away_moneyline", "spread_line",
    "home_spread_odds", "away_spread_odds", "total_line", "over_odds", "under_odds",
)


def grade_bet(outcome, american_odds, stake=1.0):
    """Net profit for one settled bet. A push returns the stake and nets $0."""
    outcome = str(outcome).lower()
    stake = float(stake)
    if outcome == "push":
        return 0.0
    if outcome == "win":
        return stake * (american_to_decimal(american_odds) - 1.0)
    if outcome == "loss":
        return -stake
    raise ValueError(f"Unknown bet outcome: {outcome}")


def spread_outcome(home_margin, home_spread, side):
    """Home covers when ``home_margin + home_spread > 0``. Exact zero is a push."""
    diff = float(home_margin) + float(home_spread)
    if abs(diff) <= 1e-6:
        return "push"
    home_covers = diff > 0
    return "win" if home_covers == (str(side).lower() == "home") else "loss"


def total_outcome(actual_total, total_line, side):
    """Over wins when the combined score is above the line. An exact line pushes."""
    diff = float(actual_total) - float(total_line)
    if abs(diff) <= 1e-6:
        return "push"
    went_over = diff > 0
    return "win" if went_over == (str(side).lower() == "over") else "loss"


def moneyline_outcome(home_margin, side):
    """Ties push the moneyline (stake returned)."""
    margin = float(home_margin)
    if abs(margin) <= 1e-9:
        return "push"
    home_wins = margin > 0
    return "win" if home_wins == (str(side).lower() == "home") else "loss"


def _none_if_bad(value):
    try:
        if value is None or pd.isna(value):
            return None
    except (TypeError, ValueError):
        return None
    try:
        out = float(value)
    except (TypeError, ValueError):
        return value
    if not np.isfinite(out):
        return None
    return out


def _winner_metrics(labels, probs):
    labels = np.asarray(labels, dtype=float)
    probs = np.asarray(probs, dtype=float)
    mask = np.isfinite(labels) & np.isfinite(probs)
    labels, probs = labels[mask], np.clip(probs[mask], 1e-4, 1.0 - 1e-4)
    if len(labels) == 0:
        return {"n": 0, "accuracy": None, "brier": None, "log_loss": None, "ece": None}
    out = {
        "n": int(len(labels)),
        "accuracy": float(np.mean((probs >= 0.5) == (labels >= 0.5))),
        "brier": float(np.mean((probs - labels) ** 2)),
        "ece": expected_calibration_error(labels, probs),
        "log_loss": None,
    }
    if len(np.unique(labels.astype(int))) > 1:
        out["log_loss"] = float(log_loss(labels.astype(int), probs, labels=[0, 1]))
    return out


def _point_metrics(actual, predicted, vegas):
    actual = np.asarray(actual, dtype=float)
    predicted = np.asarray(predicted, dtype=float)
    vegas = np.asarray(vegas, dtype=float)
    mask = np.isfinite(actual) & np.isfinite(predicted) & np.isfinite(vegas)
    if not mask.any():
        return {"n": 0, "mae": None, "rmse": None, "vegas_mae": None, "vegas_rmse": None, "mae_edge": None}
    err = actual[mask] - predicted[mask]
    veg = actual[mask] - vegas[mask]
    mae = float(np.mean(np.abs(err)))
    vegas_mae = float(np.mean(np.abs(veg)))
    return {
        "n": int(mask.sum()),
        "mae": mae,
        "rmse": float(np.sqrt(np.mean(err ** 2))),
        "vegas_mae": vegas_mae,
        "vegas_rmse": float(np.sqrt(np.mean(veg ** 2))),
        "mae_edge": float(vegas_mae - mae),
    }


def _consensus_prob(prob_a, prob_b, prob_market):
    if not all(np.isfinite(v) for v in (prob_a, prob_b, prob_market)):
        return np.nan
    if (prob_a >= 0.5) == (prob_b >= 0.5):
        return 0.5 * (float(prob_a) + float(prob_b))
    return float(prob_market)


def _consensus_point(pred_a, pred_b, market):
    if not all(np.isfinite(v) for v in (pred_a, pred_b, market)):
        return np.nan
    gap_a = float(pred_a) - float(market)
    gap_b = float(pred_b) - float(market)
    if abs(gap_a) <= 0.5 or abs(gap_b) <= 0.5 or gap_a * gap_b > 0:
        return 0.5 * (float(pred_a) + float(pred_b))
    return float(market)


def _market_ece(rows, quote_key, market):
    labels, probs = [], []
    for row in rows:
        quotes = row[quote_key].get(market)
        if not quotes:
            continue
        if market == "moneyline":
            if not np.isfinite(row["y_win"]):
                continue
            labels.append(row["y_win"])
            probs.append(quotes["home"]["model_prob"])
        elif market == "spread":
            if row["spread_line"] is None:
                continue
            outcome = spread_outcome(row["y_margin"], row["spread_line"], "home")
            if outcome == "push":
                continue
            home = quotes["home"]
            denom = home["p_win"] + home["p_loss"]
            if denom <= 0:
                continue
            labels.append(1.0 if outcome == "win" else 0.0)
            probs.append(home["p_win"] / denom)
        else:
            if row["total_line"] is None:
                continue
            outcome = total_outcome(row["y_total"], row["total_line"], "over")
            if outcome == "push":
                continue
            over = quotes["over"]
            denom = over["p_win"] + over["p_loss"]
            if denom <= 0:
                continue
            labels.append(1.0 if outcome == "win" else 0.0)
            probs.append(over["p_win"] / denom)
    if not labels:
        return None
    return expected_calibration_error(labels, probs)


def _market_prob_pairs(rows, quote_key, market):
    """(label, model_prob, market_prob) for each scorable non-push game."""
    out = []
    for row in rows:
        quotes = (row.get(quote_key) or {}).get(market)
        if not quotes:
            continue
        if market == "moneyline":
            if not np.isfinite(row["y_win"]):
                continue
            label = float(row["y_win"])
            model_p = float(quotes["home"]["model_prob"])
            mkt_p = float(quotes["home"]["mkt_prob"])
        elif market == "spread":
            if row["spread_line"] is None:
                continue
            outcome = spread_outcome(row["y_margin"], row["spread_line"], "home")
            if outcome == "push":
                continue
            home = quotes["home"]
            denom = home["p_win"] + home["p_loss"]
            if denom <= 0:
                continue
            label = 1.0 if outcome == "win" else 0.0
            model_p = float(home["p_win"] / denom)
            mkt_p = float(home["mkt_prob"])
        else:
            if row["total_line"] is None:
                continue
            outcome = total_outcome(row["y_total"], row["total_line"], "over")
            if outcome == "push":
                continue
            over = quotes["over"]
            denom = over["p_win"] + over["p_loss"]
            if denom <= 0:
                continue
            label = 1.0 if outcome == "win" else 0.0
            model_p = float(over["p_win"] / denom)
            mkt_p = float(over["mkt_prob"])
        if np.isfinite(model_p) and np.isfinite(mkt_p):
            out.append((label, model_p, mkt_p))
    return out


def _market_brier_and_logloss(rows, quote_key, market):
    """Model vs de-vigged market Brier score and log loss on non-push games.

    ``brier_skill = 1 - model_brier / market_brier`` (> 0 beats the market) and
    ``logloss_skill = market_ll - model_ll`` (> 0 beats the market).
    """
    pairs = _market_prob_pairs(rows, quote_key, market)
    empty = {
        "n": len(pairs), "model_brier": None, "market_brier": None, "brier_skill": None,
        "model_log_loss": None, "market_log_loss": None, "logloss_skill": None,
    }
    if not pairs:
        return empty
    labels = np.array([p[0] for p in pairs], dtype=float)
    model = np.clip(np.array([p[1] for p in pairs], dtype=float), 1e-4, 1.0 - 1e-4)
    mkt = np.clip(np.array([p[2] for p in pairs], dtype=float), 1e-4, 1.0 - 1e-4)
    model_brier = float(np.mean((model - labels) ** 2))
    mkt_brier = float(np.mean((mkt - labels) ** 2))
    model_ll = float(-np.mean(labels * np.log(model) + (1 - labels) * np.log(1 - model)))
    mkt_ll = float(-np.mean(labels * np.log(mkt) + (1 - labels) * np.log(1 - mkt)))
    return {
        "n": int(len(pairs)),
        "model_brier": model_brier,
        "market_brier": mkt_brier,
        "brier_skill": float(1.0 - model_brier / mkt_brier) if mkt_brier > 0 else None,
        "model_log_loss": model_ll,
        "market_log_loss": mkt_ll,
        "logloss_skill": float(mkt_ll - model_ll),
    }


def _outcome_for(row, market, side):
    if market == "moneyline":
        return moneyline_outcome(row["y_margin"], side)
    if market == "spread":
        return spread_outcome(row["y_margin"], row["spread_line"], side)
    return total_outcome(row["y_total"], row["total_line"], side)


def _best_positive(quotes, cutoff):
    if not quotes:
        return None
    best = None
    for side, quote in quotes.items():
        ev = float(quote["ev"])
        if ev > 0 and ev + 1e-12 >= float(cutoff):
            if best is None or ev > best[0]:
                best = (ev, side, quote)
    if best is None:
        return None
    quote = best[2]
    return {
        "side": best[1],
        "odds": quote["odds"],
        "kelly": fractional_kelly(quote["p_win"], quote["p_loss"], quote["odds"]),
    }


def _vegas_bet(row, market):
    if market == "moneyline":
        quotes = (row["qa"] or {}).get("moneyline")
        if not quotes:
            return None
        side = "home" if quotes["home"]["mkt_prob"] > quotes["away"]["mkt_prob"] else "away"
        if abs(quotes["home"]["mkt_prob"] - quotes["away"]["mkt_prob"]) <= 1e-8:
            return None
    elif market == "spread":
        line = row["spread_line"]
        quotes = (row["qa"] or {}).get("spread")
        if line is None or not quotes or abs(float(line)) <= 1e-9:
            return None
        side = "home" if float(line) < 0 else "away"
    else:
        quotes = (row["qa"] or {}).get("total")
        if not quotes or row["total_line"] is None:
            return None
        over_p = american_to_implied(quotes["over"]["odds"])
        under_p = american_to_implied(quotes["under"]["odds"])
        if abs(over_p - under_p) <= 1e-8:
            return None
        side = "over" if over_p > under_p else "under"
    quote = quotes[side]
    return {
        "side": side,
        "odds": quote["odds"],
        "kelly": fractional_kelly(quote["mkt_prob"], max(0.0, 1.0 - quote["mkt_prob"]), quote["odds"]),
    }


def _consensus_bet(row, market, cutoff):
    decision = decide_consensus(
        row["qa"], row["qb"], row["signal_a"], row["odds"],
        ev_thresholds={name: cutoff for name in MARKETS},
        signal_b=row.get("signal_b"),
    )
    picked = decision[market]
    if not picked.get("consensus_passed"):
        return None
    return {
        "side": picked["side"],
        "odds": picked["american_odds"],
        "kelly": picked["stake_fraction"],
    }


def _select_bet(row, market, strategy, cutoff):
    if strategy == "vegas":
        return _vegas_bet(row, market)
    if strategy == "signal_a":
        return _best_positive((row["qa"] or {}).get(market), cutoff)
    if strategy == "signal_b":
        return _best_positive((row["qb"] or {}).get(market), cutoff)
    if strategy == "consensus":
        return _consensus_bet(row, market, cutoff)
    raise ValueError(strategy)


def _simulate(rows, market, strategy, cutoff):
    """Flat and quarter-Kelly results for one strategy.

    Kelly is simulated week by week: every bet in a ``(season, week)`` is sized
    from that week's STARTING bankroll (games are effectively simultaneous),
    the week's total fraction is capped at ``WEEKLY_KELLY_CAP`` (scaled down
    proportionally), and all of the week's bets settle together.
    """
    flat = []
    wins = losses = pushes = 0
    breakeven_sum = 0.0
    bankroll = 1.0
    peak = 1.0
    kelly_dd = 0.0
    kelly_staked = 0.0
    kelly_profit = 0.0

    def _week_key(row):
        return (row.get("season"), row.get("week"))

    ordered = sorted(
        rows,
        key=lambda row: (row.get("season", 0), row.get("week", 0), str(row.get("game_id", ""))),
    )
    for _key, week_rows in groupby(ordered, key=_week_key):
        week_bets = []
        for row in week_rows:
            bet = _select_bet(row, market, strategy, cutoff)
            if bet is None or bet.get("odds") is None:
                continue
            outcome = _outcome_for(row, market, bet["side"])
            flat.append(grade_bet(outcome, bet["odds"], 1.0))
            if outcome == "win":
                wins += 1
            elif outcome == "loss":
                losses += 1
            else:
                pushes += 1
            if outcome in ("win", "loss"):
                breakeven_sum += 1.0 / american_to_decimal(bet["odds"])
            week_bets.append((outcome, bet["odds"], max(0.0, float(bet.get("kelly") or 0.0))))
        total_fraction = sum(item[2] for item in week_bets)
        if total_fraction <= 0:
            continue
        scale = min(1.0, WEEKLY_KELLY_CAP / total_fraction)
        start_bankroll = bankroll
        week_pnl = 0.0
        for outcome, odds, fraction in week_bets:
            stake = fraction * scale * start_bankroll
            if stake <= 0:
                continue
            pnl = grade_bet(outcome, odds, stake)
            kelly_staked += stake
            kelly_profit += pnl
            week_pnl += pnl
        bankroll = start_bankroll + week_pnl
        peak = max(peak, bankroll)
        if peak > 0:
            kelly_dd = max(kelly_dd, (peak - bankroll) / peak)
    cum = peak_flat = flat_dd = 0.0
    for pnl in flat:
        cum += pnl
        peak_flat = max(peak_flat, cum)
        flat_dd = max(flat_dd, peak_flat - cum)
    n = len(flat)
    return {
        "strategy": strategy,
        "cutoff": None if strategy == "vegas" else float(cutoff),
        "bets": n,
        "wins": wins,
        "losses": losses,
        "pushes": pushes,
        "record": f"{wins}-{losses}-{pushes}",
        "flat_roi": float(np.sum(flat) / n) if n else None,
        "flat_profit": float(np.sum(flat)) if n else 0.0,
        "breakeven_sum": float(breakeven_sum),
        "flat_max_drawdown": float(flat_dd),
        "kelly_roi": float(kelly_profit / kelly_staked) if kelly_staked > 0 else None,
        "kelly_growth": float(bankroll - 1.0) if kelly_staked > 0 else None,
        "kelly_max_drawdown": float(kelly_dd) if kelly_staked > 0 else 0.0,
    }


def _score_rows(rows):
    if not rows:
        empty = {"n": 0, "accuracy": None, "brier": None, "log_loss": None, "ece": None}
        point = {"n": 0, "mae": None, "rmse": None, "vegas_mae": None, "vegas_rmse": None, "mae_edge": None}
        names = ("vegas", "signal_a", "signal_b", "consensus")
        return {
            **{name: dict(empty) for name in names},
            "margin": {name: dict(point) for name in names},
            "total": {name: dict(point) for name in names},
        }
    y_win = np.array([row["y_win"] for row in rows], dtype=float)
    y_margin = np.array([row["y_margin"] for row in rows], dtype=float)
    y_total = np.array([row["y_total"] for row in rows], dtype=float)
    vegas_p = np.array([row["vegas_home_prob"] for row in rows], dtype=float)
    a_p = np.array([row["signal_a"]["home_win_prob"] for row in rows], dtype=float)
    b_p = np.array([row["signal_b"]["home_win_prob"] for row in rows], dtype=float)
    c_p = np.array([
        _consensus_prob(row["signal_a"]["home_win_prob"], row["signal_b"]["home_win_prob"], row["vegas_home_prob"])
        for row in rows
    ], dtype=float)
    vegas_m = np.array([row["vegas_margin"] for row in rows], dtype=float)
    vegas_t = np.array([row["vegas_total"] for row in rows], dtype=float)
    models = {
        "vegas": _winner_metrics(y_win, vegas_p),
        "signal_a": _winner_metrics(y_win, a_p),
        "signal_b": _winner_metrics(y_win, b_p),
        "consensus": _winner_metrics(y_win, c_p),
    }
    margin_preds = {
        "vegas": vegas_m,
        "signal_a": np.array([row["signal_a"]["pred_margin"] for row in rows], dtype=float),
        "signal_b": np.array([row["signal_b"]["pred_margin"] for row in rows], dtype=float),
    }
    margin_preds["consensus"] = np.array([
        _consensus_point(a, b, m)
        for a, b, m in zip(margin_preds["signal_a"], margin_preds["signal_b"], vegas_m)
    ], dtype=float)
    total_preds = {
        "vegas": vegas_t,
        "signal_a": np.array([row["signal_a"]["pred_total"] for row in rows], dtype=float),
        "signal_b": np.array([row["signal_b"]["pred_total"] for row in rows], dtype=float),
    }
    total_preds["consensus"] = np.array([
        _consensus_point(a, b, m)
        for a, b, m in zip(total_preds["signal_a"], total_preds["signal_b"], vegas_t)
    ], dtype=float)
    models["margin"] = {name: _point_metrics(y_margin, pred, vegas_m) for name, pred in margin_preds.items()}
    models["total"] = {name: _point_metrics(y_total, pred, vegas_t) for name, pred in total_preds.items()}
    return models


def _betting_table(rows):
    table = {market: [] for market in MARKETS}
    for market in MARKETS:
        table[market].append(_simulate(rows, market, "vegas", 0.0))
        for cutoff in EV_CUTOFFS:
            for strategy in ("signal_a", "signal_b", "consensus"):
                table[market].append(_simulate(rows, market, strategy, cutoff))
    return table


def _best_cutoff(rows, market, min_bets, default_cut):
    """Max flat-ROI consensus cutoff with ``>= min_bets`` bets (ties -> larger cutoff)."""
    best = None
    for cutoff in EV_CUTOFFS:
        sim = _simulate(rows, market, "consensus", cutoff)
        if sim["bets"] < min_bets or sim["flat_roi"] is None:
            continue
        if best is None or sim["flat_roi"] > best[1] + 1e-12 or (
            abs(sim["flat_roi"] - best[1]) <= 1e-12 and cutoff > best[0]
        ):
            best = (float(cutoff), float(sim["flat_roi"]))
    return (best[0], True) if best is not None else (float(default_cut), False)


def _nested_consensus_stream(by_season, test_seasons, market, default_cut):
    """Strictly nested out-of-sample consensus bet stream across test seasons.

    Season ``S_0`` uses ``default_cut``. Season ``S_k`` uses the cutoff that
    maximized flat ROI (``>= NESTED_MIN_BETS`` bets) on ``S_0..S_{k-1}`` only.
    """
    seasons = sorted(int(s) for s in test_seasons)
    per_season = []
    wins = losses = pushes = 0
    profit = breakeven = 0.0
    nested_bankroll = 1.0
    any_kelly = False
    for k, season in enumerate(seasons):
        if k == 0:
            cut, selected = float(default_cut), False
        else:
            prior = [row for s in seasons[:k] for row in by_season.get(s, [])]
            cut, selected = _best_cutoff(prior, market, NESTED_MIN_BETS, default_cut)
        sim = _simulate(by_season.get(season, []), market, "consensus", cut)
        per_season.append({
            "season": season, "cutoff": cut, "selected_from_prior": bool(selected),
            "bets": sim["bets"], "record": sim["record"], "flat_roi": sim["flat_roi"],
        })
        wins += sim["wins"]
        losses += sim["losses"]
        pushes += sim["pushes"]
        profit += sim["flat_profit"]
        breakeven += sim["breakeven_sum"]
        if sim["kelly_growth"] is not None:
            any_kelly = True
            nested_bankroll *= (1.0 + sim["kelly_growth"])
    bets = wins + losses + pushes
    decided = wins + losses
    p_breakeven = breakeven / decided if decided else None
    p_value = None
    if decided:
        p_value = float(binomtest(int(wins), int(decided), float(p_breakeven), alternative="greater").pvalue)
    return {
        "per_season": per_season,
        "bets": bets,
        "decided": decided,
        "wins": wins,
        "losses": losses,
        "pushes": pushes,
        "record": f"{wins}-{losses}-{pushes}",
        "flat_roi": float(profit / bets) if bets else None,
        "kelly_growth": float(nested_bankroll - 1.0) if any_kelly else None,
        "p_breakeven": p_breakeven,
        "p_value": p_value,
    }


def _signal_b_market_only(rows):
    flags = [bool((row.get("signal_b") or {}).get("ml_market_only")) for row in rows]
    return bool(flags) and all(flags)


def _go_live(by_season, test_seasons, holdout_season, test_rows, holdout_rows, betting):
    """Zero-cherry-picking go-live gate. ALL FOUR sub-gates must pass:

    1. ``ece_pass``: Signal B ECE <= ``ECE_LIMIT`` on the test seasons.
    2. ``skill_pass``: Brier or log-loss skill > 0 vs the de-vigged close.
    3. ``profit_sig_pass``: the strictly nested OOF consensus stream has
       ``>= MIN_GO_LIVE_BETS`` decided bets, flat ROI > 0, and a one-sided exact
       binomial p-value < 0.05 against the average break-even win rate.
    4. ``holdout_pass``: the holdout season at ``recommended_threshold`` has
       flat ROI >= 0 (>= 10 decided bets) or is an insufficient sample.
    """
    defaults = dict(getattr(config, "NFL_EV_THRESHOLDS", {}) or {})
    holdout_rows = holdout_rows or []
    verdicts = {}
    for market in MARKETS:
        default_cut = float(defaults.get(market, 0.04))
        ece = _market_ece(test_rows, "qb", market)
        ece_pass = ece is not None and ece <= ECE_LIMIT
        skill = _market_brier_and_logloss(test_rows, "qb", market)
        brier_skill, logloss_skill = skill["brier_skill"], skill["logloss_skill"]
        skill_pass = (brier_skill is not None and brier_skill > 0) or (
            logloss_skill is not None and logloss_skill > 0
        )
        nested = _nested_consensus_stream(by_season, test_seasons, market, default_cut)
        profit_sig_pass = (
            nested["decided"] >= MIN_GO_LIVE_BETS
            and nested["flat_roi"] is not None and nested["flat_roi"] > 0
            and nested["p_value"] is not None and nested["p_value"] < PROFIT_P_VALUE
        )
        recommended, _ = _best_cutoff(test_rows, market, MIN_GO_LIVE_BETS, default_cut)
        in_sample = next(
            (row for row in betting.get(market, [])
             if row["strategy"] == "consensus" and row["cutoff"] is not None
             and abs(row["cutoff"] - recommended) < 1e-9),
            None,
        )
        hold = _simulate(holdout_rows, market, "consensus", recommended)
        hold_decided = hold["wins"] + hold["losses"]
        if hold_decided >= HOLDOUT_MIN_BETS:
            holdout_status = "evaluated"
            holdout_pass = hold["flat_roi"] is not None and hold["flat_roi"] >= 0.0
        else:
            holdout_status = "insufficient_sample"
            holdout_pass = not (
                hold_decided >= HOLDOUT_SOFT_MIN_BETS
                and hold["flat_roi"] is not None and hold["flat_roi"] < HOLDOUT_SOFT_ROI_FLOOR
            )
        market_only = market == "moneyline" and _signal_b_market_only(test_rows)

        failures = []
        if ece is None:
            failures.append("no scored games for this market")
        elif not ece_pass:
            failures.append(f"ECE {ece:.3f} > {ECE_LIMIT:.2f}")
        if market_only:
            failures.append("Signal B shrunk to closing market (no independent edge)")
        if not skill_pass:
            failures.append(
                "no Brier/log-loss skill vs de-vigged close (Brier skill {b}, log-loss skill {l})".format(
                    b=_fmt_num(brier_skill, 4), l=_fmt_num(logloss_skill, 4),
                )
            )
        if not profit_sig_pass:
            failures.append(
                "nested OOF consensus {rec} ({d} decided) ROI {roi}, p={p} (need >= {n} decided, ROI > 0, p < {a})".format(
                    rec=nested["record"], d=nested["decided"], roi=_fmt_pct(nested["flat_roi"], signed=True),
                    p=_fmt_num(nested["p_value"], 3), n=MIN_GO_LIVE_BETS, a=PROFIT_P_VALUE,
                )
            )
        if not holdout_pass:
            failures.append(
                f"holdout {hold['record']} ROI {_fmt_pct(hold['flat_roi'], signed=True)} at EV >= {recommended:.2f}"
            )
        passed = ece_pass and skill_pass and profit_sig_pass and holdout_pass and not market_only
        if passed:
            reason = (
                f"ECE {ece:.3f}; Brier skill {_fmt_num(brier_skill, 4)}; nested OOF {nested['record']} "
                f"ROI {_fmt_pct(nested['flat_roi'], signed=True)} p={nested['p_value']:.3f}; "
                f"holdout {hold['record']} ({holdout_status})."
            )
        else:
            reason = "; ".join(failures) + "."
        verdicts[market] = {
            "ece": ece,
            "ece_limit": ECE_LIMIT,
            "ece_pass": bool(ece_pass),
            "brier_skill": brier_skill,
            "logloss_skill": logloss_skill,
            "skill": skill,
            "skill_pass": bool(skill_pass),
            "nested": nested,
            "nested_flat_roi": nested["flat_roi"],
            "nested_record": nested["record"],
            "nested_bets": nested["bets"],
            "nested_decided": nested["decided"],
            "p_value": nested["p_value"],
            "profit_sig_pass": bool(profit_sig_pass),
            "profitable": bool(profit_sig_pass),
            "recommended_threshold": recommended,
            "in_sample_at_recommended": None if in_sample is None else {
                "bets": in_sample["bets"], "record": in_sample["record"],
                "flat_roi": in_sample["flat_roi"], "kelly_growth": in_sample["kelly_growth"],
            },
            "holdout_season": None if holdout_season is None else int(holdout_season),
            "holdout_bets": hold["bets"],
            "holdout_decided": hold_decided,
            "holdout_record": hold["record"],
            "holdout_flat_roi": hold["flat_roi"],
            "holdout_status": holdout_status,
            "holdout_pass": bool(holdout_pass),
            "signal_b_market_only": bool(market_only),
            # Back-compat summary fields now describe the NESTED (honest) stream.
            "flat_roi": nested["flat_roi"],
            "bets": nested["bets"],
            "record": nested["record"],
            "kelly_growth": nested["kelly_growth"],
            "verdict": "GO-LIVE" if passed else "INFORMATIONAL-ONLY",
            "reason": reason,
        }
    return verdicts


def _fmt_pct(value, signed=False):
    if value is None or not np.isfinite(value):
        return "—"
    return f"{100.0 * value:+.1f}%" if signed else f"{100.0 * value:.1f}%"


def _fmt_num(value, digits=2):
    if value is None or not np.isfinite(value):
        return "—"
    return f"{value:.{digits}f}"


def _render_markdown(report):
    lines = [
        "# NFL walk-forward backtest",
        "",
        "Each season S is scored by a Signal A ensemble and a Signal B residual model "
        "trained only on completed games from earlier seasons. Features are point-in-time. "
        "Bets use the closing line; missing spread or total juice defaults to -110. "
        "Pushes settle at $0. Consensus stakes are quarter-Kelly on Signal B's push-aware "
        "win and loss probabilities (full Kelly capped at 25% before the quarter-size), sized "
        "from each week's starting bankroll with at most 50% of bankroll staked per week. "
        "Spread and total probabilities are market-anchored: at zero model edge they equal the "
        "de-vigged close exactly, so EV is -vig on both sides.",
        "",
        "The go-live gate requires ALL of: (1) Signal B ECE <= 0.03, (2) positive Brier or "
        "log-loss skill vs the de-vigged close, (3) a strictly nested out-of-sample consensus "
        "stream (each test season's EV cutoff picked only from earlier test seasons) with >= 30 "
        "decided bets, positive flat ROI and a one-sided exact binomial p < 0.05 vs break-even, "
        "and (4) a non-negative holdout ROI at the recommended cutoff (or an insufficient holdout sample).",
        "",
        "Consensus accuracy uses the average of Signal A and Signal B when they pick the same "
        "side of 50% (or the same side of the closing number) and the closing number when they disagree.",
        "",
        "## Go-live gate",
        "",
        "| Market | ECE | Brier skill | Log-loss skill | Nested OOF record | Nested ROI | p-value "
        "| Rec. EV | Holdout record | Holdout ROI | Verdict |",
        "| --- | ---: | ---: | ---: | --- | ---: | ---: | ---: | --- | ---: | --- |",
    ]
    for market, row in report["go_live"].items():
        lines.append(
            "| {market} | {ece} | {bs} | {ls} | {nrec} | {nroi} | {p} | {cut} | {hrec} | {hroi} | {verdict} |".format(
                market=market,
                ece=_fmt_num(row["ece"], 3),
                bs=_fmt_num(row.get("brier_skill"), 4),
                ls=_fmt_num(row.get("logloss_skill"), 4),
                nrec=row.get("nested_record") or "—",
                nroi=_fmt_pct(row.get("nested_flat_roi"), signed=True),
                p=_fmt_num(row.get("p_value"), 3),
                cut=_fmt_num(row["recommended_threshold"], 2),
                hrec="{} ({})".format(row.get("holdout_record") or "—", row.get("holdout_status") or "—"),
                hroi=_fmt_pct(row.get("holdout_flat_roi"), signed=True),
                verdict=row["verdict"],
            )
        )
    lines.append("")
    for market, row in report["go_live"].items():
        lines.append(f"- **{market}**: {row['reason']}")
    lines.extend(["", "## Predictive accuracy", ""])
    lines.append("| Sample | Model | Winner acc | Brier | Log loss | ECE | Margin MAE | Vegas MAE | Total MAE | Vegas total MAE |")
    lines.append("| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
    for sample, block in report["accuracy"].items():
        for model in ("vegas", "signal_a", "signal_b", "consensus"):
            win = block[model]
            margin = block["margin"][model]
            total = block["total"][model]
            lines.append(
                "| {sample} | {model} | {acc} | {brier} | {ll} | {ece} | {mae} | {vmae} | {tmae} | {vtmae} |".format(
                    sample=sample,
                    model=model,
                    acc=_fmt_pct(win.get("accuracy")),
                    brier=_fmt_num(win.get("brier"), 4),
                    ll=_fmt_num(win.get("log_loss"), 4),
                    ece=_fmt_num(win.get("ece"), 4),
                    mae=_fmt_num(margin.get("mae")),
                    vmae=_fmt_num(margin.get("vegas_mae")),
                    tmae=_fmt_num(total.get("mae")),
                    vtmae=_fmt_num(total.get("vegas_mae")),
                )
            )
    lines.extend(["", "## Betting", ""])
    lines.append(
        "Flat ROI is profit per 1 unit staked, pushes included at $0. "
        "Quarter-Kelly is the growth of a bankroll that starts at 1."
    )
    for sample, markets in report["betting"].items():
        lines.extend(["", f"### {sample}", ""])
        for market in MARKETS:
            lines.extend([
                f"#### {market}",
                "",
                "| Strategy | EV cutoff | Bets | W-L-P | Flat ROI | Flat DD | 1/4-Kelly | Kelly DD |",
                "| --- | ---: | ---: | --- | ---: | ---: | ---: | ---: |",
            ])
            for row in markets[market]:
                cutoff = "—" if row["cutoff"] is None else f"{row['cutoff']:.2f}"
                lines.append(
                    "| {strategy} | {cutoff} | {bets} | {record} | {roi} | {fdd} | {kelly} | {kdd} |".format(
                        strategy=row["strategy"],
                        cutoff=cutoff,
                        bets=row["bets"],
                        record=row["record"],
                        roi=_fmt_pct(row["flat_roi"], signed=True),
                        fdd=_fmt_num(row["flat_max_drawdown"]),
                        kelly=_fmt_pct(row["kelly_growth"], signed=True),
                        kdd=_fmt_pct(row["kelly_max_drawdown"]),
                    )
                )
            lines.append("")
    lines.append("Markets marked INFORMATIONAL-ONLY did not clear every go-live sub-gate. They are not an auto-bet.")
    lines.extend([
        "",
        "## Data & parity notes",
        "",
        "- Live wind comes from ESPN's game-time weather feed, which can report gusts, while the "
        "historical `wind` column is sustained wind; live wind features may therefore read high.",
        "- Live weather is a pre-game forecast; historical rows use observed game-time weather.",
        "- Season-long reserve designations (IR/PUP) carry zero injury weight to match the historical "
        "`nfl_injuries` table, which has no IR rows.",
        "- Live QB fallback (replacement-level QB when the assumed starter is Out/Doubtful/IR) only applies when "
        "live injuries are supplied; historical training features are unchanged.",
        "",
    ])
    return "\n".join(lines)


def _predict_season(trainer_a, trainer_b, x_values, x_cols, arrays, indices):
    rows = []
    for i in indices:
        features = {}
        for j, col in enumerate(x_cols):
            value = x_values[i, j]
            features[col] = 0.0 if not np.isfinite(value) else float(value)
        signal_a = trainer_a.predict_row(
            features, arrays["elo_expected_margin"][i], arrays["elo_win_prob"][i],
        )
        odds = {col: _none_if_bad(arrays[col][i]) for col in ODDS_COLUMNS if col in arrays}
        signal_b = trainer_b.predict_row(features, signal_a, odds)
        margin = float(arrays["y_margin"][i])
        total = float(arrays["y_total"][i])
        quotes_a = price_signal(signal_a, odds)
        quotes_b = price_signal(signal_b, odds)
        home_market = None
        if quotes_a.get("moneyline"):
            home_market = quotes_a["moneyline"]["home"]["mkt_prob"]
        spread = odds.get("spread_line")
        total_line = odds.get("total_line")
        rows.append({
            "season": int(arrays["season"][i]),
            "week": int(arrays["week"][i]),
            "game_id": str(arrays["game_id"][i]),
            "y_margin": margin,
            "y_total": total,
            "y_win": 1.0 if margin > 0 else (0.0 if margin < 0 else np.nan),
            "spread_line": spread,
            "total_line": total_line,
            "vegas_margin": None if spread is None else -float(spread),
            "vegas_total": None if total_line is None else float(total_line),
            "vegas_home_prob": np.nan if home_market is None else float(home_market),
            "signal_a": signal_a,
            "signal_b": signal_b,
            "odds": odds,
            "qa": quotes_a,
            "qb": quotes_b,
        })
    rows.sort(key=lambda row: (row["season"], row["week"], row["game_id"]))
    return rows


def run_nfl_walk_forward_backtest(
    db_path=None,
    test_seasons=(2023, 2024, 2025),
    holdout_season=2026,
    save_dir=None,
):
    """Train on every prior season and score ``test_seasons`` plus the holdout."""
    db_path = db_path or config.NFL_DATABASE_PATH
    save_dir = save_dir or config.NFL_MODEL_DIR
    os.makedirs(save_dir, exist_ok=True)
    print(f"[backtest] building point-in-time dataset from {db_path}", flush=True)
    x_df, y_win, y_margin, y_total, meta = build_nfl_training_dataset(
        db_path, start_season=NFL_TRAINING_START_SEASON, include_playoffs=True,
    )
    y_win = np.asarray(y_win, dtype=float)
    y_margin = np.asarray(y_margin, dtype=float)
    y_total = np.asarray(y_total, dtype=float)
    seasons = pd.to_numeric(meta["season"], errors="coerce").to_numpy(dtype=int)
    x_values = x_df.to_numpy(dtype=float)
    x_cols = list(x_df.columns)
    arrays = {
        "season": seasons,
        "week": pd.to_numeric(meta["week"], errors="coerce").to_numpy(dtype=int),
        "game_id": meta["game_id"].astype(str).to_numpy(),
        "y_margin": y_margin,
        "y_total": y_total,
        "elo_expected_margin": pd.to_numeric(meta["elo_expected_margin"], errors="coerce").to_numpy(dtype=float),
        "elo_win_prob": pd.to_numeric(meta["elo_win_prob"], errors="coerce").to_numpy(dtype=float),
    }
    for col in ODDS_COLUMNS:
        if col in meta.columns:
            arrays[col] = pd.to_numeric(meta[col], errors="coerce").to_numpy(dtype=float)

    tasks = [(int(season), False) for season in test_seasons]
    if holdout_season is not None and int(holdout_season) not in [season for season, _ in tasks]:
        tasks.append((int(holdout_season), True))
    by_season = {}
    for season, is_holdout in tasks:
        train_idx = np.flatnonzero(seasons < season)
        test_idx = np.flatnonzero(seasons == season)
        role = "holdout" if is_holdout else "test"
        print(
            f"[backtest] {role} {season}: train {len(train_idx)} games, score {len(test_idx)} games",
            flush=True,
        )
        if len(train_idx) < 80 or len(test_idx) == 0:
            print(f"[backtest] skipping {season}: not enough train or test games", flush=True)
            by_season[season] = []
            continue
        trainer_a = NFLSignalATrainer(verbose=True)
        oof = trainer_a.fit(
            x_df.iloc[train_idx].reset_index(drop=True),
            y_win[train_idx], y_margin[train_idx], y_total[train_idx],
            meta.iloc[train_idx].reset_index(drop=True),
        )
        trainer_b = NFLSignalBTrainer(verbose=True)
        trainer_b.fit(
            x_df.iloc[train_idx].reset_index(drop=True),
            oof,
            y_win[train_idx], y_margin[train_idx], y_total[train_idx],
            meta.iloc[train_idx].reset_index(drop=True),
        )
        by_season[season] = _predict_season(trainer_a, trainer_b, x_values, x_cols, arrays, test_idx)
        scored = _score_rows(by_season[season])
        signal_a = scored["signal_a"]
        print(
            f"[backtest] {season} signal A acc={signal_a['accuracy']:.1%} "
            f"brier={signal_a['brier']:.4f} ece={signal_a['ece']:.4f} "
            f"margin MAE={scored['margin']['signal_a']['mae']:.2f} "
            f"vs vegas {scored['margin']['signal_a']['vegas_mae']:.2f}",
            flush=True,
        )

    test_rows = [row for season, _holdout in tasks if not _holdout for row in by_season.get(season, [])]
    if len(test_seasons) > 1:
        combined_label = f"{min(int(s) for s in test_seasons)}-{max(int(s) for s in test_seasons)}"
    else:
        combined_label = str(int(test_seasons[0])) if test_seasons else "combined"
    blocks = {str(season): by_season.get(season, []) for season, _holdout in tasks}
    blocks[combined_label] = test_rows
    # Keep the combined sample next to the seasons it summarizes, and the holdout last.
    ordered = [str(season) for season, holdout in tasks if not holdout]
    ordered.append(combined_label)
    if holdout_season is not None:
        ordered.append(str(int(holdout_season)))
    accuracy = {}
    betting = {}
    for label in ordered:
        rows = blocks.get(label, [])
        accuracy[label] = _score_rows(rows)
        betting[label] = _betting_table(rows)
    holdout_rows = by_season.get(int(holdout_season), []) if holdout_season is not None else []
    go_live = _go_live(
        by_season, [int(s) for s in test_seasons], holdout_season, test_rows, holdout_rows,
        betting[combined_label],
    )
    report = {
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "db_path": os.path.abspath(db_path),
        "test_seasons": [int(s) for s in test_seasons],
        "holdout_season": None if holdout_season is None else int(holdout_season),
        "combined_label": combined_label,
        "n_games": {label: len(blocks.get(label, [])) for label in ordered},
        "go_live": go_live,
        "accuracy": accuracy,
        "betting": betting,
        "rules": {
            "push_net": 0.0,
            "default_juice": -110,
            "ev_cutoffs": list(EV_CUTOFFS),
            "min_go_live_bets": MIN_GO_LIVE_BETS,
            "ece_limit": ECE_LIMIT,
            "kelly": "quarter Kelly, full Kelly capped at 0.25, push-aware, sized per week "
                     "from the week's starting bankroll, weekly total capped at 0.50",
            "nested_min_bets": NESTED_MIN_BETS,
            "holdout_min_bets": HOLDOUT_MIN_BETS,
            "profit_p_value": PROFIT_P_VALUE,
        },
    }
    dump_json(os.path.join(save_dir, "backtest_report.json"), report)
    markdown = _render_markdown(report)
    with open(os.path.join(save_dir, "BACKTEST_REPORT.md"), "w", encoding="utf-8") as handle:
        handle.write(markdown)
    print(f"[backtest] wrote {os.path.join(save_dir, 'BACKTEST_REPORT.md')}", flush=True)
    for market, row in go_live.items():
        print(f"[backtest] {market}: {row['verdict']} — {row['reason']}", flush=True)
    return report
