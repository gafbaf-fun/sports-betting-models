"""
Daily Top-N +EV Card.

Pipeline:
  1. (optional) `--sync`   pull completed ESPN games / box scores into SQLite.
  2. (optional) `--settle` grade PENDING ledger bets (`data/bet_tracker.json`)
     and their `user_bets` rows whose games are now final, then log yesterday's real-bet results (plus any
     missed or previously pending slates) to `data/bet_performance_log.json`.
  3. `score_slate` scores today's pre-game slate (free ESPN DraftKings odds,
     props, injuries + local season stats) with the trained models and saves it
     to `data/scored_slate.json` so re-assembling the card needs no model calls.
  4. `assemble_card` filters +EV candidates, picks the Top N (overall and
     diversified), and sizes singles. A parlay requires an explicit stake or
     the dashboard opt-in. At most one player prop is selected by default.

Usage:
  /usr/bin/python3 model/daily_card.py [--sync] [--settle] [--bankroll 35]
      [--parlay-stake 1] [--picks 3] [--sizing growth|equal]
      [--account-balance 250] [--include-threes] [--min-ev 0.05] [--diversify]
      [--whole-dollars] [--json] [--save] [--dashboard-controls] [--settle-opportunities]
"""
from datetime import datetime, timedelta, timezone
from itertools import combinations
import hashlib
import json
import math
import os
import re
import sys
import tempfile

import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import DEFAULT_BOOKMAKER, PROP_TO_STAT
from model.espn_sync import _EASTERN, normalize_team_abbrev
from model.ev_calculator import calculate_ev
from model.prop_review import minutes_review, review_prop
from model.utils import american_to_implied_prob, blend_game_probs, normalize_player_name, parse_minutes

DATA_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data")
CARD_PATH = os.path.join(DATA_DIR, "daily_card.json")
SCORED_SLATE_PATH = os.path.join(DATA_DIR, "scored_slate.json")

DEFAULT_BANKROLL = 35.0
DEFAULT_PARLAY_STAKE = 0.0
DEFAULT_MIN_EV = 0.05
PROP_TYPES = ("Points", "Rebounds", "Assists", "3-Pointers")
SETTLED = ("WIN", "LOSS", "PUSH")


# ===== Odds helpers =====

def american_to_decimal(odds):
    odds = float(odds)
    return 1.0 + (odds / 100.0 if odds > 0 else 100.0 / abs(odds))


def decimal_to_american(dec):
    dec = float(dec)
    if dec <= 1.0:
        return None
    return int(round((dec - 1.0) * 100.0)) if dec >= 2.0 else int(round(-100.0 / (dec - 1.0)))


def _ceil_cents(x):
    return math.ceil(round(x * 100.0, 6)) / 100.0


def _pick_decimal(pick):
    if pick.get("decimal_odds"):
        return float(pick["decimal_odds"])
    return american_to_decimal(pick["odds"])


def _pick_label(pick):
    return pick.get("selection") or pick.get("label") or pick.get("id") or "?"


def eastern_date(commence_time=None):
    """US/Eastern 'YYYY-MM-DD' for an ISO timestamp (default: now)."""
    if commence_time is None:
        return datetime.now(_EASTERN).strftime("%Y-%m-%d")
    dt = _parse_utc(commence_time)
    return dt.astimezone(_EASTERN).strftime("%Y-%m-%d") if dt else str(commence_time)[:10]


def _parse_utc(ts):
    try:
        dt = datetime.fromisoformat(str(ts).replace("Z", "+00:00"))
    except (TypeError, ValueError):
        return None
    return dt if dt.tzinfo else dt.replace(tzinfo=timezone.utc)


def has_tipped_off(commence_time, now=None):
    """True when the game's scheduled start is in the past (live/in-progress)."""
    dt = _parse_utc(commence_time)
    if dt is None:
        return False
    if isinstance(now, str):
        now = _parse_utc(now)
    now = now or datetime.now(timezone.utc)
    if now.tzinfo is None:
        now = now.replace(tzinfo=timezone.utc)
    return dt <= now


def _coerce_now(now):
    if isinstance(now, str):
        now = _parse_utc(now)
    now = now or datetime.now(timezone.utc)
    if now.tzinfo is None:
        now = now.replace(tzinfo=timezone.utc)
    return now


def _jsonable(value):
    """Recursively convert numpy/pandas scalars so the result is JSON-serializable."""
    if value is None or isinstance(value, (str, bool, int)):
        return value
    if isinstance(value, float):
        return None if (math.isnan(value) or math.isinf(value)) else value
    if isinstance(value, datetime):
        return value.isoformat()
    try:
        import numpy as np

        if isinstance(value, np.generic):
            return _jsonable(value.item())
        if isinstance(value, np.ndarray):
            return [_jsonable(v) for v in value.tolist()]
    except ImportError:  # pragma: no cover - numpy is a dependency
        pass
    if isinstance(value, dict):
        return {str(k): _jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple, set)):
        return [_jsonable(v) for v in value]
    try:
        import pandas as pd

        if value is pd.NA or value is pd.NaT:
            return None
    except Exception:  # pragma: no cover - defensive
        pass
    return value


# ===== Sizing =====

def _round_stakes(budget, decs):
    """Stakes inverse to decimal odds, in cents, summing exactly to `budget`."""
    inv = [1.0 / d for d in decs]
    inv_sum = sum(inv)
    stakes = [round(budget * w / inv_sum, 2) for w in inv]
    # Fix rounding on the largest leg so the stakes sum to the budget exactly.
    diff = round(budget - sum(stakes), 2)
    big = max(range(len(stakes)), key=lambda i: stakes[i])
    stakes[big] = round(stakes[big] + diff, 2)
    return stakes


def _min_two_of_three_net(decs, budget, bankroll):
    payouts = [round(s * d, 2) for s, d in zip(_round_stakes(budget, decs), decs)]
    return min(round(payouts[i] + payouts[j] - bankroll, 2) for i, j in combinations(range(len(decs)), 2))


def _two_of_three_floor(i, decs, budget, bankroll):
    """Smallest decimal price (in cents) for leg `i` keeping any-2-of-3 profitable, or None."""
    room = 2.0 * budget / bankroll - sum(1.0 / d for j, d in enumerate(decs) if j != i)
    if room <= 0:
        return None
    floor = max(1.01, _ceil_cents(1.0 / room))
    for _ in range(100):  # cent rounding of stakes can need a tick or two more
        trial = list(decs)
        trial[i] = floor
        if _min_two_of_three_net(trial, budget, bankroll) > 0:
            return floor
        floor = round(floor + 0.01, 2)
    return None


def _goal_ladder(n):
    """K values to try: 2, 3, ..., strict majority (floor(n/2) + 1)."""
    return list(range(2, n // 2 + 2))


def _outcomes_by_k(payouts, parlay_payout, bankroll, n, parlay_stake):
    """{k: [(winning_index_combo, net), ...]} for every k = n..0.

    The parlay payout counts only for the all-legs-win outcome (k == n).
    """
    result = {}
    for k in range(n, -1, -1):
        rows = []
        for combo in combinations(range(n), k):
            won = sum(payouts[i] for i in combo)
            if k == n and parlay_stake > 0:
                won += parlay_payout
            rows.append((combo, round(won - bankroll, 2)))
        result[k] = rows
    return result


def _subset_prob(combo, probs):
    members = set(combo)
    p = 1.0
    for i, pr in enumerate(probs):
        p *= pr if i in members else (1.0 - pr)
    return p


def _outcome_summary(nets_by_k, model_probs, blended, n):
    summary = []
    all_model = all(p is not None for p in model_probs)
    all_blended = all(p is not None for p in blended)
    for k in range(n, -1, -1):
        rows = nets_by_k[k]
        nets = [net for _, net in rows]
        prob_model = round(sum(_subset_prob(c, model_probs) for c, _ in rows), 4) if all_model else None
        prob_blended = round(sum(_subset_prob(c, blended) for c, _ in rows), 4) if all_blended else None
        summary.append({
            "k": k,
            "label": f"{k}/{n}",
            "min_net": min(nets) if nets else None,
            "max_net": max(nets) if nets else None,
            "prob_model": prob_model,
            "prob_blended": prob_blended,
        })
    return summary


def _expected_net(nets_by_k, probs, n):
    if not all(p is not None for p in probs):
        return None
    exp = 0.0
    for k in range(n + 1):
        for combo, net in nets_by_k[k]:
            exp += _subset_prob(combo, probs) * net
    return round(exp, 2)


def _min_winners_for_profit(nets_by_k, n):
    for k in range(1, n + 1):
        if nets_by_k[k] and all(net > 0 for _, net in nets_by_k[k]):
            return k
    return None


def _combo_net(stakes, decs, parlay_stake, bankroll, combo):
    """Net for one winner combo; the smaller of the cent-rounded payout net and
    the exact (stake × decimal) payout net is the real worst case, so sub-cent
    slips on exact payouts must fail the goal too."""
    won = sum(round(float(stakes[i]) * float(decs[i]), 2) for i in combo)
    exact_won = sum(float(stakes[i]) * float(decs[i]) for i in combo)
    if len(combo) == len(stakes) and parlay_stake > 0:
        won += round(float(parlay_stake) * math.prod(decs), 2)
        exact_won += float(parlay_stake) * math.prod(decs)
    return min(round(won - bankroll, 2), exact_won - bankroll)


def _verify_goal(stakes, decs, parlay_stake, bankroll, k, min_profit):
    n = len(stakes)
    if k is None:
        return False
    for combo in combinations(range(n), k):
        if _combo_net(stakes, decs, parlay_stake, bankroll, combo) < min_profit - 1e-9:
            return False
    return True


def _min_decimal_for_goal(i, stakes, decs, parlay_stake, bankroll, k, min_profit):
    """Lowest cent price for leg i keeping the goal-K guarantee with stakes fixed."""
    if k is None:
        return None
    current = float(decs[i])
    price = 1.01
    while price <= current + 1e-9:
        trial = list(decs)
        trial[i] = round(price, 2)
        if _verify_goal(stakes, trial, parlay_stake, bankroll, k, min_profit):
            return round(price, 2)
        price = round(price + 0.01, 2)
    return None


def _round_to_budget(stakes, budget):
    cents = [int(round(float(s) * 100)) for s in stakes]
    target = int(round(float(budget) * 100))
    diff = target - sum(cents)
    if diff:
        order = sorted(range(len(stakes)), key=lambda i: stakes[i], reverse=True)
        step = 1 if diff > 0 else -1
        for j in range(abs(diff)):
            cents[order[j % len(order)]] += step
    return [c / 100.0 for c in cents]


def _whole_round(stakes, budget, lower=None):
    """Largest-remainder rounding of continuous stakes to whole dollars summing to `budget`."""
    n = len(stakes)
    budget_i = int(round(float(budget)))
    lower = [max(1, int(math.floor(float(x)))) for x in (lower or [1] * n)]
    vals = [max(float(s), float(lower[i])) for i, s in enumerate(stakes)]
    whole = [int(math.floor(v)) for v in vals]
    # A lower-bound floor can push the total over budget; trim the largest legs.
    while sum(whole) > budget_i:
        eligible = [i for i in range(n) if whole[i] > lower[i]]
        if not eligible:
            break
        whole[max(eligible, key=lambda i: whole[i])] -= 1
    remainder = budget_i - sum(whole)
    if remainder > 0:
        order = sorted(range(n), key=lambda i: (vals[i] - whole[i], vals[i]), reverse=True)
        for j in range(remainder):
            whole[order[j % n]] += 1
    return whole


def _worst_goal_combo(stakes, decs, parlay_stake, bankroll, k):
    """The k-winner combination with the lowest net, and that net."""
    n = len(stakes)
    worst, worst_net = None, None
    for combo in combinations(range(n), k):
        net = _combo_net(stakes, decs, parlay_stake, bankroll, combo)
        if worst is None or net < worst_net:
            worst, worst_net = combo, net
    return worst, worst_net


def _whole_repair(stakes, decs, lower, parlay_stake, bankroll, k, min_profit):
    """Move whole dollars from low-priced legs to high-priced legs until the goal-K holds."""
    stakes = [int(s) for s in stakes]
    n = len(stakes)
    for _ in range(10000):
        if _verify_goal(stakes, decs, parlay_stake, bankroll, k, min_profit):
            return stakes
        worst, _net = _worst_goal_combo(stakes, decs, parlay_stake, bankroll, k)
        if worst is None:
            return None
        add_leg = max(worst, key=lambda i: decs[i])
        if k == n:
            donors = [i for i in range(n) if i != add_leg and stakes[i] - lower[i] >= 1]
        else:
            donors = [i for i in range(n) if i not in worst and stakes[i] - lower[i] >= 1]
        if not donors:
            return None
        # Pull from the cheapest donor so the combos it sits in lose the least.
        donor = min(donors, key=lambda i: (decs[i], -(stakes[i] - lower[i])))
        if decs[add_leg] <= decs[donor]:
            return None
        stakes[add_leg] += 1
        stakes[donor] -= 1
    return None


def _repair_rounded(stakes, decs, lower, parlay_stake, bankroll, k, min_profit):
    """Restore lower bounds / the goal-K guarantee after cent rounding."""
    n = len(stakes)
    stakes = [round(float(s), 2) for s in stakes]

    for _ in range(500):
        under = [i for i in range(n) if stakes[i] < lower[i] - 1e-9]
        if not under:
            break
        donors = [i for i in range(n) if stakes[i] - lower[i] >= 0.01]
        if not donors:
            return None
        donor = max(donors, key=lambda i: stakes[i] - lower[i])
        stakes[under[0]] = round(stakes[under[0]] + 0.01, 2)
        stakes[donor] = round(stakes[donor] - 0.01, 2)

    for _ in range(2000):
        if _verify_goal(stakes, decs, parlay_stake, bankroll, k, min_profit):
            return stakes
        worst, worst_net = None, None
        for combo in combinations(range(n), k):
            net = _combo_net(stakes, decs, parlay_stake, bankroll, combo)
            if net < min_profit - 1e-9 and (worst is None or net < worst_net):
                worst, worst_net = combo, net
        if worst is None:
            return stakes
        if k == n:
            add_leg = max(range(n), key=lambda i: decs[i])
            donors = [i for i in range(n) if i != add_leg and stakes[i] - lower[i] >= 0.01]
            if not donors:
                return None
            donor = min(donors, key=lambda i: decs[i])
        else:
            add_leg = max(worst, key=lambda i: decs[i])
            donors = [i for i in range(n) if i not in worst and stakes[i] - lower[i] >= 0.01]
            if not donors:
                return None
            donor = max(donors, key=lambda i: stakes[i] - lower[i])
        if decs[add_leg] <= decs[donor]:
            return None
        stakes[add_leg] = round(stakes[add_leg] + 0.01, 2)
        stakes[donor] = round(stakes[donor] - 0.01, 2)
    return None


def _solve_growth(decs, budget, lower, account_balance, k, min_profit,
                  parlay_stake, equal_stakes, blended, bankroll):
    """Maximize expected log growth subject to the budget, floor and goal-K constraints."""
    try:
        import numpy as np
        from scipy.optimize import minimize
    except ImportError:  # pragma: no cover - scipy is a dependency
        return None

    n = len(decs)
    d = np.asarray(decs, dtype=float)
    matrix = np.array([[(row >> i) & 1 for i in range(n)] for row in range(2 ** n)], dtype=float)
    probs = np.asarray(blended, dtype=float)
    outcome_probs = np.prod(matrix * probs + (1.0 - matrix) * (1.0 - probs), axis=1)
    all_win = matrix.sum(axis=1) == n
    parlay_payout = float(parlay_stake * math.prod(decs))
    goal_rows = np.where(matrix.sum(axis=1) == k)[0]
    money = np.asarray([account_balance], dtype=float)[0]

    def net_of(stakes):
        won = matrix.dot(stakes * d)
        won = won + all_win * parlay_payout
        return won - bankroll

    def objective(stakes):
        vals = money + net_of(stakes)
        if np.any(vals <= 1e-9):
            return 1e12 + 1e6 * float(-np.min(vals))
        return -float(np.sum(outcome_probs * np.log(vals)))

    constraints = [
        {"type": "eq", "fun": lambda s: float(np.sum(s) - budget)},
        {"type": "ineq", "fun": lambda s: s - np.asarray(lower, dtype=float)},
        {"type": "ineq", "fun": lambda s: net_of(s)[goal_rows] - min_profit},
    ]
    try:
        result = minimize(
            objective, x0=np.asarray(equal_stakes, dtype=float), method="SLSQP",
            constraints=constraints, options={"maxiter": 400, "ftol": 1e-9},
        )
    except Exception:  # pragma: no cover - solver edge cases
        return None

    stakes = np.asarray(result.x, dtype=float)
    if abs(float(np.sum(stakes)) - budget) > 0.05:
        return None
    if np.any(stakes < np.asarray(lower, dtype=float) - 0.05):
        return None
    if np.any(net_of(stakes)[goal_rows] < min_profit - 0.05):
        return None
    return [float(s) for s in stakes]


def compute_stakes(
    picks,
    bankroll=DEFAULT_BANKROLL,
    parlay_stake=DEFAULT_PARLAY_STAKE,
    account_balance=None,
    method="growth",
    min_profit=1.0,
    min_stake_frac=0.5,
    blend_weight=0.5,
    whole_dollars=False,
):
    """Size the picks' singles (plus the all-legs parlay) with growth-optimal stakes.

    `method="equal"` reproduces the legacy equal-payout sizing. `method="growth"`
    maximizes expected log growth subject to the singles budget, a minimum stake
    per leg and the first feasible winner-count goal (2-of-n, then 3-of-n, ...).
    Falls back to equal-payout stakes when the growth problem cannot be solved.

    `whole_dollars=True` rounds every singles stake to a whole dollar (the way
    DraftKings Predictions is played), with the parlay rounded to a whole dollar
    (half up) and the singles budget floored to whole dollars, so the whole-dollar
    stakes plus the parlay sum to the effective bankroll.
    """
    picks = list(picks or [])
    bankroll = round(float(bankroll), 2)
    if not picks:
        return None
    n = len(picks)
    requested_method = method
    whole_dollars = bool(whole_dollars)
    parlay_stake_eff = 0.0 if n < 2 else round(float(parlay_stake), 2)
    if whole_dollars:
        # Round the parlay to a whole dollar (half up, min 0) and floor the singles
        # budget so whole-dollar stakes can actually spend the bankroll.
        parlay_whole = max(0, int(math.floor(float(parlay_stake) + 0.5))) if n >= 2 else 0
        parlay_stake_eff = float(parlay_whole)
        budget = float(math.floor(bankroll - parlay_whole + 1e-9))
        effective_bankroll = budget + parlay_whole
    else:
        budget = round(bankroll - parlay_stake_eff, 2)
        effective_bankroll = bankroll
    if budget <= 0:
        raise ValueError("bankroll must exceed parlay_stake")
    if whole_dollars and budget < n:
        raise ValueError(
            f"whole-dollar budget ${budget:.0f} can't give each of {n} picks $1 "
            f"(bankroll ${bankroll:.2f}, parlay ${parlay_stake_eff:.2f})"
        )

    decs = [float(_pick_decimal(p)) for p in picks]
    if whole_dollars:
        inv = [1.0 / d for d in decs]
        inv_sum = sum(inv)
        ideal = [budget * w / inv_sum for w in inv] if inv_sum else [0.0] * n
        equal_stakes = _whole_round(ideal, budget)
    else:
        equal_stakes = _round_stakes(budget, decs)
    if whole_dollars:
        ceil_lower = [max(1, int(math.ceil(float(min_stake_frac) * s - 1e-9))) for s in equal_stakes]
        floor_lower = [max(1, int(math.floor(float(min_stake_frac) * s + 1e-9))) for s in equal_stakes]
        if sum(ceil_lower) <= budget + 1e-9:
            lower = ceil_lower
        elif sum(floor_lower) <= budget + 1e-9:
            lower = floor_lower
        else:
            lower = [1.0] * n
    else:
        lower = [_ceil_cents(float(min_stake_frac) * s) for s in equal_stakes]
        if sum(lower) > budget + 1e-9:
            lower = [round(float(min_stake_frac) * s, 2) for s in equal_stakes]
    if sum(lower) > budget + 1e-9:
        lower = [1.0] * n if whole_dollars else [0.0] * n
    ladder = _goal_ladder(n)

    model_probs = [p.get("model_prob") for p in picks]
    # Growth sizing blends the pure model probability with the no-vig market
    # probability; `model_prob`/`market_prob` above are kept for EV/reporting.
    blend_model_probs = [
        p.get("raw_model_prob") if p.get("raw_model_prob") is not None else p.get("model_prob")
        for p in picks
    ]
    blend_market_probs = [
        p.get("novig_market_prob") if p.get("novig_market_prob") is not None else p.get("market_prob")
        for p in picks
    ]
    blended = []
    for pick, mp, mkp in zip(picks, blend_model_probs, blend_market_probs):
        # sizing_prob is precomputed (e.g. props already blended 50/50 fair/no-vig).
        # Use it directly to avoid double blending.
        if pick.get("sizing_prob") is not None:
            blended.append(float(pick["sizing_prob"]))
            continue
        if mp is not None and mkp is not None:
            blended.append(float(blend_weight) * float(mp) + (1.0 - float(blend_weight)) * float(mkp))
        elif mp is not None:
            blended.append(float(mp))
        elif mkp is not None:
            blended.append(float(mkp))
        else:
            blended.append(None)
    all_blended = all(p is not None for p in blended)

    stakes = list(equal_stakes)
    method_used = "equal"
    fallback_reason = None
    goal_k = None
    goal_ladder = []

    if requested_method == "growth" and n >= 2:
        if account_balance is None:
            fallback_reason = "account balance not set"
        elif float(account_balance) <= effective_bankroll:
            fallback_reason = (f"account balance ${float(account_balance):.2f} must exceed "
                               f"bankroll ${effective_bankroll:.2f}")
        elif not all_blended:
            fallback_reason = "missing model/market probabilities"
        else:
            # The solver leaves the binding winner combination exactly at the
            # minimum profit, so rounding can tip it just under. Solve with a
            # small safety margin (then zero), verify against the real minimum,
            # and fall back to the equal-payout stakes at this rung before moving up.
            any_feasible = False
            for k in ladder:
                goal_ladder.append(k)
                solved = False
                for margin in (0.10, 0.30, 0.75, 0.02, 0.0):
                    candidate = _solve_growth(
                        decs, budget, lower, float(account_balance), k, float(min_profit) + margin,
                        float(parlay_stake_eff), equal_stakes, blended, effective_bankroll,
                    )
                    if candidate is None:
                        continue
                    any_feasible = True
                    if whole_dollars:
                        rounded = _whole_round(candidate, budget, lower)
                        repaired = _whole_repair(rounded, decs, lower, parlay_stake_eff,
                                                 effective_bankroll, k, float(min_profit))
                    else:
                        rounded = _round_to_budget(candidate, budget)
                        repaired = _repair_rounded(rounded, decs, lower, parlay_stake_eff,
                                                   effective_bankroll, k, float(min_profit))
                    if repaired is not None:
                        stakes, goal_k, method_used = repaired, k, "growth"
                        solved = True
                        break
                if solved:
                    break
                # Knife-edge rungs: the growth solve can fail by cents even though
                # the plain equal-payout stakes already hold the goal.
                if whole_dollars:
                    equal_candidate = list(equal_stakes)
                else:
                    equal_candidate = _round_to_budget(equal_stakes, budget)
                if _verify_goal(equal_candidate, decs, parlay_stake_eff, effective_bankroll, k, float(min_profit)):
                    stakes, goal_k, method_used = equal_candidate, k, "equal"
                    fallback_reason = ("growth solve could not hold the goal after rounding; "
                                       "equal payout does")
                    break
            if method_used == "equal" and goal_k is None:
                fallback_reason = ("rounding broke the winner-count guarantee" if any_feasible
                                   else "no profitable winner-count goal is feasible")

    if method_used == "equal" and goal_k is None:
        stakes = list(equal_stakes)
        goal_ladder = []
        goal_k = None
        for k in ladder:
            goal_ladder.append(k)
            if _verify_goal(stakes, decs, parlay_stake_eff, effective_bankroll, k, min_profit):
                goal_k = k
                break

    payouts = [round(s * dd, 2) for s, dd in zip(stakes, decs)]
    parlay_dec = math.prod(decs)
    parlay_payout = round(parlay_stake_eff * parlay_dec, 2)
    inv_sum = sum(1.0 / dd for dd in decs)
    target_payout = budget / inv_sum if inv_sum else 0.0
    nets_by_k = _outcomes_by_k(payouts, parlay_payout, effective_bankroll, n, parlay_stake_eff)

    legs = []
    for i, (pick, dd, s, pay) in enumerate(zip(picks, decs, stakes, payouts)):
        prob = pick.get("model_prob")
        floor_ev = _ceil_cents(1.0 / prob) if prob else None
        floor_2of3 = None
        if n == 3:
            # Equal payout re-sizes when a price changes, so the legacy floor applies.
            # Growth stakes are what the user places, so hold them fixed instead.
            floor_2of3 = (_two_of_three_floor(i, decs, budget, effective_bankroll) if method_used == "equal"
                          else _min_decimal_for_goal(i, stakes, decs, parlay_stake_eff, effective_bankroll, 2, 0.01))
        floor_goal = _min_decimal_for_goal(
            i, stakes, decs, parlay_stake_eff, effective_bankroll, goal_k, float(min_profit))
        legs.append({
            "selection": _pick_label(pick),
            "odds": pick.get("odds") if pick.get("odds") is not None else decimal_to_american(dd),
            "decimal_odds": round(dd, 4),
            "stake": s,
            "payout": pay,
            "profit_if_win": round(pay - s, 2),
            "model_prob": prob,
            "min_decimal_odds": floor_ev,
            "min_decimal_odds_2of3": floor_2of3,
            "blended_prob": round(blended[i], 4) if blended[i] is not None else None,
            "equal_stake": equal_stakes[i],
            "min_decimal_odds_goal": floor_goal,
        })

    outcomes = {}
    for k in range(n, -1, -1):
        outcomes[f"{k}/{n}"] = [
            {"winners": [legs[i]["selection"] for i in combo], "net": net}
            for combo, net in nets_by_k[k]
        ]

    result = {
        "bankroll": effective_bankroll,
        "parlay_stake": parlay_stake_eff,
        "singles_budget": budget,
        "equal_payout": round(target_payout, 2),
        "legs": legs,
        "parlay": {
            "decimal_odds": round(parlay_dec, 4),
            "american_odds": decimal_to_american(parlay_dec),
            "stake": parlay_stake_eff,
            "payout": parlay_payout,
        },
        "outcomes": outcomes,
        "all_win_net": outcomes[f"{n}/{n}"][0]["net"],
        "all_lose_net": round(-effective_bankroll, 2),
        "n": n,
        "method": requested_method,
        "method_used": method_used,
        "fallback_reason": fallback_reason,
        "account_balance": None if account_balance is None else round(float(account_balance), 2),
        "blend_weight": float(blend_weight),
        "min_profit": float(min_profit),
        "whole_dollars": whole_dollars,
        "goal_k": goal_k,
        "goal_ladder": list(goal_ladder),
        "profit_guaranteed_at_goal": goal_k is not None,
        "min_winners_for_profit": _min_winners_for_profit(nets_by_k, n),
        "outcome_summary": _outcome_summary(nets_by_k, model_probs, blended, n),
        "expected_net_blended": _expected_net(nets_by_k, blended, n),
    }

    if all(p is not None for p in model_probs):
        parlay_prob = math.prod(float(p) for p in model_probs)
        result["parlay"]["model_prob"] = round(parlay_prob, 4)
        result["parlay"]["ev"] = round(parlay_prob * parlay_dec - 1.0, 4)
        result["expected_net"] = _expected_net(nets_by_k, model_probs, n)

    if n == 3:
        two = [o["net"] for o in outcomes["2/3"]]
        one = [o["net"] for o in outcomes["1/3"]]
        result.update({
            "net_3of3": outcomes["3/3"][0]["net"],
            "min_2of3_net": min(two),
            "max_2of3_net": max(two),
            "min_1of3_net": min(one),
            "max_1of3_net": max(one),
            "net_0of3": outcomes["0/3"][0]["net"],
            "two_of_three_profit_guaranteed": min(two) > 0,
        })

    eq_payouts = [round(s * dd, 2) for s, dd in zip(equal_stakes, decs)]
    eq_nets = _outcomes_by_k(eq_payouts, parlay_payout, effective_bankroll, n, parlay_stake_eff)
    result["equal_payout_comparison"] = {
        "stakes": list(equal_stakes),
        "expected_net": _expected_net(eq_nets, model_probs, n),
        "expected_net_blended": _expected_net(eq_nets, blended, n),
        "outcome_summary": _outcome_summary(eq_nets, model_probs, blended, n),
    }
    return result


def compute_equal_payout_sizing(picks, bankroll=DEFAULT_BANKROLL, parlay_stake=DEFAULT_PARLAY_STAKE,
                                whole_dollars=False):
    """Backwards-compatible wrapper around `compute_stakes(method="equal")`."""
    return compute_stakes(picks, bankroll=bankroll, parlay_stake=parlay_stake, method="equal",
                          whole_dollars=whole_dollars)


# ===== Injuries =====

def _status(entry):
    return str((entry or {}).get("status") or "").strip()


def _is_out(status):
    return str(status or "").strip().lower() == "out"


def team_injury_summary(team, injuries_by_team):
    rows = (injuries_by_team or {}).get(team) or []
    return [f"{r.get('player')} ({_status(r) or '?'})" for r in rows]


def _injury_lookup(injuries_by_team):
    index = {}
    for team, rows in (injuries_by_team or {}).items():
        for r in rows:
            index[normalize_player_name(r.get("player"))] = {"team": team, **r}
    return index


def _injury_context(candidate, injuries_by_team, inj_index):
    """Attach `injury_flag`, player status and both teams' injury summaries."""
    home, away = candidate["home_team"], candidate["away_team"]
    candidate["team_injuries"] = {
        home: team_injury_summary(home, injuries_by_team),
        away: team_injury_summary(away, injuries_by_team),
    }
    flags = []
    if candidate["bet_type"] == "player_prop":
        entry = inj_index.get(normalize_player_name(candidate["player_name"]))
        candidate["injury_status"] = _status(entry) or None
        if entry:
            flags.append(f"{candidate['player_name']} {_status(entry)}"
                         + (f" - {entry.get('comment')}" if entry.get("comment") else ""))
        own = candidate.get("team")
        mates_out = [
            r.get("player") for r in (injuries_by_team or {}).get(own) or []
            if _is_out(_status(r)) and normalize_player_name(r.get("player"))
            != normalize_player_name(candidate["player_name"])
        ]
        if mates_out:
            flags.append(f"{own} teammates Out: {', '.join(mates_out)}")
    else:
        # Team markets: Outs are usually priced in, so they go in the note;
        # game-time decisions are the actionable flag.
        candidate["injury_status"] = None
        notes = []
        for team in (candidate.get("team"), candidate.get("opponent")):
            rows = (injuries_by_team or {}).get(team) or []
            out = [r.get("player") for r in rows if _is_out(_status(r))]
            gtd = [f"{r.get('player')} ({_status(r)})" for r in rows if _status(r) and not _is_out(_status(r))]
            if gtd:
                flags.append(f"{team} GTD: {', '.join(gtd)}")
            if out:
                notes.append(f"{team} Out: {', '.join(out)}")
        candidate["injury_note"] = "; ".join(notes) if notes else None
    candidate["injury_flags"] = flags
    candidate["injury_flag"] = "; ".join(flags) if flags else None
    return candidate


# ===== Candidate scoring =====

def _matchup(row):
    return f"{row['away_team']} @ {row['home_team']}"


def _team_candidates(odds_df, team_stats, predict_game_fn, predict_spread_fn):
    """Moneyline and spread candidates (both sides) for every game in `odds_df`."""
    out = []
    if odds_df is None or odds_df.empty:
        return out
    for game_id, grp in odds_df.groupby("game_id", sort=False):
        first = grp.iloc[0]
        home, away = first["home_team"], first["away_team"]
        gdate = eastern_date(first["commence_time"])
        base = {
            "game_id": game_id, "commence_time": first["commence_time"], "game_date": gdate,
            "home_team": home, "away_team": away, "matchup": _matchup(first),
        }
        h2h = grp[grp["market_type"] == "h2h"]
        if not h2h.empty:
            row = h2h.iloc[0]
            pred = predict_game_fn(home, away, team_stats, include_injuries=False, game_date=gdate)
            if pred:
                h_mkt = american_to_implied_prob(row["home_price"])
                a_mkt = american_to_implied_prob(row["away_price"])
                mkt_total = h_mkt + a_mkt
                novig_h = h_mkt / mkt_total if mkt_total else None
                novig_a = a_mkt / mkt_total if mkt_total else None
                h_p, a_p = blend_game_probs(pred["home_win_prob"], pred["away_win_prob"], h_mkt, a_mkt)
                for team, opp, prob, raw_prob, price, mkt, novig in (
                    (home, away, h_p, pred["home_win_prob"], row["home_price"], h_mkt, novig_h),
                    (away, home, a_p, pred["away_win_prob"], row["away_price"], a_mkt, novig_a),
                ):
                    out.append({
                        **base, "bet_type": "moneyline", "pick_type": "win",
                        "team": team, "opponent": opp, "selection": f"{team} ML",
                        "line": None, "odds": int(price), "model_prob": float(prob),
                        "raw_model_prob": float(raw_prob), "novig_market_prob": novig,
                        "market_prob": mkt, "edge": float(prob) - mkt,
                        "ev": calculate_ev(prob, price) or 0.0, "method": pred.get("method"),
                    })
        spreads = grp[grp["market_type"] == "spreads"]
        if not spreads.empty:
            row = spreads.iloc[0]
            point = row["spread_point"]
            if point is not None and pd.notna(point):
                sp = predict_spread_fn(home, away, float(point), team_stats, game_date=gdate)
                if sp:
                    h_mkt = american_to_implied_prob(row["home_price"])
                    a_mkt = american_to_implied_prob(row["away_price"])
                    mkt_total = h_mkt + a_mkt
                    for team, opp, prob, price, line, novig in (
                        (home, away, sp["home_cover_prob"], row["home_price"], float(point),
                         h_mkt / mkt_total if mkt_total else None),
                        (away, home, sp["away_cover_prob"], row["away_price"], -float(point),
                         a_mkt / mkt_total if mkt_total else None),
                    ):
                        mkt = american_to_implied_prob(price)
                        out.append({
                            **base, "bet_type": "spread", "pick_type": "cover",
                            "team": team, "opponent": opp, "selection": f"{team} {line:+g}",
                            "line": line, "odds": int(price), "model_prob": float(prob),
                            "raw_model_prob": float(prob), "novig_market_prob": novig,
                            "market_prob": mkt, "edge": float(prob) - mkt,
                            "ev": calculate_ev(prob, price) or 0.0,
                            "expected_margin": sp.get("expected_margin"), "method": sp.get("method"),
                        })
    return out


def _prop_candidates(props_df, player_stats, team_stats, predict_prop_fn, predictor):
    out = []
    if props_df is None or props_df.empty:
        return out
    for prop in props_df.to_dict("records"):
        line, ptype = prop.get("line"), prop.get("prop_type")
        if line is None or pd.isna(line) or ptype not in PROP_TYPES:
            continue
        is_home = prop.get("team") == prop.get("home_team")
        opponent = prop.get("away_team") if is_home else prop.get("home_team")
        gdate = eastern_date(prop.get("commence_time"))
        pred = predict_prop_fn(
            player_name=prop["player_name"], prop_type=ptype, line=float(line),
            over_odds=prop.get("over_price"), under_odds=prop.get("under_price"),
            player_predictor=predictor, player_stats_df=player_stats,
            opponent_team=opponent, team_stats_df=team_stats, is_home=is_home, game_date=gdate,
        )
        if not pred:
            continue
        base = {
            "game_id": prop["game_id"], "commence_time": prop.get("commence_time"), "game_date": gdate,
            "home_team": prop.get("home_team"), "away_team": prop.get("away_team"),
            "matchup": _matchup(prop), "bet_type": "player_prop", "player_name": prop["player_name"],
            "team": prop.get("team"), "opponent": opponent, "prop_type": ptype, "line": float(line),
            "predicted_value": pred.get("predicted_value"), "method": pred.get("method"),
        }
        over_price, under_price = prop.get("over_price"), prop.get("under_price")

        # Minutes: the predictor's projection wins; the prop row / season average
        # is only a fallback when the model has no projection.
        fallback_minutes = None
        for key in ("minutes_proj", "projected_minutes", "minutes"):
            value = prop.get(key)
            if value is not None and not pd.isna(value):
                fallback_minutes = value
                break
        if fallback_minutes is None and player_stats is not None and not getattr(player_stats, "empty", True):
            try:
                pname = normalize_player_name(prop["player_name"])
                rows = (player_stats[player_stats["player_name"].map(normalize_player_name) == pname]
                        if "player_name" in player_stats.columns else None)
                if rows is not None and not rows.empty:
                    for col in ("min", "minutes", "avg_minutes", "minutes_avg"):
                        if col in rows.columns and pd.notna(rows.iloc[0].get(col)):
                            fallback_minutes = rows.iloc[0].get(col)
                            break
            except Exception:
                fallback_minutes = None
        if fallback_minutes is not None:
            # Stat rows often store clock strings ("32:15"); normalize to decimal
            # minutes so the shared review can compare against the floor.
            fallback_minutes = parse_minutes(fallback_minutes)
        projection_known = "predicted_minutes" in pred
        minutes = minutes_review(
            predicted_minutes=pred.get("predicted_minutes"),
            fallback_minutes=fallback_minutes,
            min_std_10=pred.get("min_std_10"),
            min_last_3=pred.get("min_last_3"),
            season_min=pred.get("season_min"),
            returning_from_absence=pred.get("returning_from_absence"),
            projection_known=projection_known,
        )
        review = review_prop(
            pred.get("over_prob"), pred.get("under_prob"), over_price, under_price, minutes=minutes,
        )
        prop_flags = list(review["review_flags"])
        exclude_reasons = list(review["exclude_reasons"])
        for side, prob_key, price_key in (("over", "over_prob", "over_price"), ("under", "under_prob", "under_price")):
            price = prop.get(price_key)
            if price is None or pd.isna(price) or american_to_implied_prob(price) is None:
                continue
            prob = review.get(prob_key)
            if prob is None:
                continue
            mkt = american_to_implied_prob(price)
            raw_prob = review["over_raw_prob"] if side == "over" else review["under_raw_prob"]
            novig_prob = review["over_novig_prob"] if side == "over" else review["under_novig_prob"]
            out.append({
                **base, "pick_type": side,
                "selection": f"{prop['player_name']} {side.title()} {float(line):g} {ptype}",
                "odds": int(price), "model_prob": float(prob),
                "raw_model_prob": raw_prob, "novig_market_prob": novig_prob,
                "fair_prob": float(prob), "fair_price_missing": review["fair_prices_missing"],
                "model_market_disagreement": (
                    None if review["disagreement_pp"] is None
                    else round(review["disagreement_pp"] / 100.0, 4)
                ),
                "minutes_proj": minutes["effective_minutes"],
                "predicted_minutes": minutes["predicted_minutes"],
                "min_std_10": minutes["min_std_10"],
                "min_last_3": minutes["min_last_3"],
                "season_min": minutes["season_min"],
                "returning_from_absence": minutes["returning_from_absence"],
                "minutes_projection_known": projection_known,
                "prop_flags": list(prop_flags),
                "exclude_from_auto": review["needs_review"],
                "exclude_reason": ",".join(exclude_reasons) if exclude_reasons else None,
                "sizing_prob": float(prob),
                "market_prob": mkt,
                "edge": float(prob) - mkt, "ev": calculate_ev(float(prob), price) or 0.0,
            })
    return out


def _entity_key(c):
    """One bet per player (props) or per game's team markets (ML/spread)."""
    if c["bet_type"] == "player_prop":
        return f"player:{normalize_player_name(c['player_name'])}"
    return f"teamgame:{c['game_id']}"


def select_top_picks(candidates, n=3, diversify=False, max_props=None, max_teams=None):
    """Best-EV picks, max one per player/team-game; `diversify` adds max one per game,
    topping up from the remaining best picks when the slate has fewer than `n` games.

    `max_props`/`max_teams` cap how many player-prop vs team-market picks may be
    selected (None = no cap). Excluded/diagnostic candidates should be filtered by
    the caller; this function enforces only count/type/game/entity constraints.
    """
    ranked = sorted(candidates, key=lambda c: c["ev"], reverse=True)
    picks, entities, games = [], set(), set()
    prop_count = 0
    team_count = 0

    def _ok(c):
        key = _entity_key(c)
        if key in entities or (diversify and c["game_id"] in games):
            return False
        is_prop = c.get("bet_type") == "player_prop"
        if is_prop and max_props is not None and prop_count >= int(max_props):
            return False
        if (not is_prop) and max_teams is not None and team_count >= int(max_teams):
            return False
        return True

    for c in ranked:
        if len(picks) >= n:
            break
        if not _ok(c):
            continue
        picks.append(c)
        entities.add(_entity_key(c))
        games.add(c["game_id"])
        if c.get("bet_type") == "player_prop":
            prop_count += 1
        else:
            team_count += 1
    if diversify and len(picks) < n:
        for c in ranked:
            if len(picks) >= n:
                break
            key = _entity_key(c)
            if key in entities or any(c is p for p in picks):
                continue
            is_prop = c.get("bet_type") == "player_prop"
            if is_prop and max_props is not None and prop_count >= int(max_props):
                continue
            if (not is_prop) and max_teams is not None and team_count >= int(max_teams):
                continue
            picks.append(c)
            entities.add(key)
            if is_prop:
                prop_count += 1
            else:
                team_count += 1
        picks.sort(key=lambda c: c["ev"], reverse=True)
    return picks


def _slim(c):
    keep = (
        "id", "game_id", "matchup", "commence_time", "game_date", "bet_type", "pick_type", "selection",
        "team", "opponent", "player_name", "prop_type", "line", "odds", "decimal_odds", "model_prob",
        "raw_model_prob", "novig_market_prob", "fair_prob", "fair_price_missing", "model_market_disagreement",
        "minutes_proj", "predicted_minutes", "min_std_10", "min_last_3", "season_min",
        "returning_from_absence", "minutes_projection_known", "prop_flags",
        "exclude_from_auto", "exclude_reason", "sizing_prob",
        "market_prob", "edge", "ev", "predicted_value", "expected_margin", "method", "injury_status",
        "injury_flag", "injury_flags", "injury_note", "team_injuries",
    )
    return {k: c.get(k) for k in keep if k in c}


def score_slate(
    include_threes=False,
    odds_df=None,
    props_df=None,
    injuries_by_team=None,
    team_stats=None,
    player_stats=None,
    now=None,
    predict_game_fn=None,
    predict_spread_fn=None,
    predict_prop_fn=None,
):
    """Score every pre-game candidate on the slate (the slow step).

    Returns a JSON-serializable dict with the slate, injuries and all scored
    candidates. No EV filtering happens here so a saved slate can be re-assembled
    quickly with different settings.
    """
    from model import espn_odds
    from model import predictor as predictor_mod

    predict_game_fn = predict_game_fn or predictor_mod.predict_game
    predict_spread_fn = predict_spread_fn or predictor_mod.predict_spread
    predict_prop_fn = predict_prop_fn or predictor_mod.predict_player_prop
    now = _coerce_now(now)

    source = espn_odds.SOURCE_LABEL
    if odds_df is None:
        odds_df, source = espn_odds.fetch_espn_nba_odds()
    if props_df is None:
        props_df, _ = espn_odds.fetch_espn_player_props(include_threes=include_threes)
    if team_stats is None:
        team_stats = espn_odds.compute_local_team_stats()
    if player_stats is None:
        player_stats = espn_odds.compute_local_player_season_averages()

    # Slate summary + drop games that already tipped (pre-game models only).
    slate, live_ids = [], set()
    frames = [df for df in (odds_df, props_df) if df is not None and not df.empty]
    games = (
        pd.concat([f[["game_id", "commence_time", "home_team", "away_team"]] for f in frames])
        .drop_duplicates("game_id").sort_values("commence_time")
        if frames else pd.DataFrame(columns=["game_id", "commence_time", "home_team", "away_team"])
    )
    for g in games.to_dict("records"):
        live = has_tipped_off(g["commence_time"], now)
        if live:
            live_ids.add(g["game_id"])
        slate.append({**g, "matchup": _matchup(g), "game_date": eastern_date(g["commence_time"]),
                      "status": "live" if live else "upcoming"})

    if injuries_by_team is None:
        event_ids = [str(g["game_id"]).replace("espn_", "") for g in slate]
        injuries_by_team = espn_odds.fetch_espn_injuries(event_ids=event_ids) if event_ids else {}

    if odds_df is not None and not odds_df.empty:
        odds_df = odds_df[~odds_df["game_id"].isin(live_ids)]
    if props_df is not None and not props_df.empty:
        props_df = props_df[~props_df["game_id"].isin(live_ids)]
        if not include_threes:
            props_df = props_df[props_df["prop_type"] != "3-Pointers"]

    player_predictor = None
    if player_stats is not None and not player_stats.empty:
        player_predictor = predictor_mod.PlayerStatPredictor()
        player_predictor.load_player_stats(player_stats)

    candidates = _team_candidates(odds_df, team_stats, predict_game_fn, predict_spread_fn)
    candidates += _prop_candidates(props_df, player_stats, team_stats, predict_prop_fn, player_predictor)

    inj_index = _injury_lookup(injuries_by_team)
    scored, out_players = [], []
    for c in candidates:
        c["decimal_odds"] = round(american_to_decimal(c["odds"]), 4)
        c["id"] = re.sub(r"[^A-Za-z0-9]+", "_", f"{c['game_date']}_{c['selection']}").strip("_").upper()
        _injury_context(c, injuries_by_team, inj_index)
        if c["bet_type"] == "player_prop" and _is_out(c.get("injury_status")):
            out_players.append(_slim(c))
        else:
            scored.append(_slim(c))
    scored.sort(key=lambda c: c["ev"], reverse=True)
    out_players.sort(key=lambda c: c["ev"], reverse=True)

    return _jsonable({
        "generated_at": now.isoformat(timespec="seconds"),
        "slate_date": slate[0]["game_date"] if slate else eastern_date(now),
        "source": f"{DEFAULT_BOOKMAKER} via ESPN ({source})",
        "include_threes": bool(include_threes),
        "slate": slate,
        "injuries": injuries_by_team or {},
        "candidates": scored,
        "out_players": out_players,
    })


def assemble_card(
    scored,
    bankroll=DEFAULT_BANKROLL,
    parlay_stake=DEFAULT_PARLAY_STAKE,
    n_picks=3,
    min_ev=DEFAULT_MIN_EV,
    diversify=False,
    sizing_method="growth",
    account_balance=None,
    whole_dollars=False,
    max_props=1,
    max_teams=None,
    now=None,
):
    """Turn a scored slate into today's card (fast: no model calls, no network)."""
    now = _coerce_now(now)
    slate = []
    for g in scored.get("slate") or []:
        game = dict(g)
        game["status"] = "live" if has_tipped_off(game.get("commence_time"), now) else "upcoming"
        slate.append(game)
    live_ids = {g.get("game_id") for g in slate if g["status"] == "live"}

    def still_pre_game(c):
        return c.get("game_id") not in live_ids and not has_tipped_off(c.get("commence_time"), now)

    def has_ev(c):
        # A NaN EV is saved as null in the scored slate; such candidates can't be ranked.
        ev = c.get("ev")
        return isinstance(ev, (int, float)) and not isinstance(ev, bool) and math.isfinite(ev)

    def _augment_candidate(c):
        c = dict(c)
        if c.get("bet_type") != "player_prop":
            return c
        side = str(c.get("pick_type") or "").lower()
        raw = c.get("raw_model_prob")
        if raw is None:
            raw = c.get("model_prob")
        try:
            raw = float(raw) if raw is not None else None
        except (TypeError, ValueError):
            raw = None
        novig = c.get("novig_market_prob")
        try:
            novig = float(novig) if novig is not None else None
        except (TypeError, ValueError):
            novig = None
        # Two-way props are complementary, so a cached row can rebuild the other
        # side from its own side and then run the same review as a fresh score.
        if side == "under":
            raw_over = None if raw is None else 1.0 - raw
            raw_under = raw
            novig_over = None if novig is None else 1.0 - novig
            novig_under = novig
        else:
            raw_over = raw
            raw_under = None if raw is None else 1.0 - raw
            novig_over = novig
            novig_under = None if novig is None else 1.0 - novig
        minutes = minutes_review(
            predicted_minutes=c.get("predicted_minutes"),
            fallback_minutes=c.get("minutes_proj"),
            min_std_10=c.get("min_std_10"),
            min_last_3=c.get("min_last_3"),
            season_min=c.get("season_min"),
            returning_from_absence=c.get("returning_from_absence"),
            projection_known=bool(c.get("minutes_projection_known")),
        )
        # Recompute for every prop, fresh or cached: old scored slates carry stale
        # flags and lack the newer minutes fields, and the policy must not drift.
        review = review_prop(
            raw_over, raw_under, None, None,
            novig_over=novig_over, novig_under=novig_under, minutes=minutes,
        )
        c["raw_model_prob"] = raw
        c["novig_market_prob"] = novig
        c["fair_price_missing"] = review["fair_prices_missing"]
        c["model_market_disagreement"] = (
            None if review["disagreement_pp"] is None else round(review["disagreement_pp"] / 100.0, 4)
        )
        c["minutes_proj"] = minutes["effective_minutes"]
        c["predicted_minutes"] = minutes["predicted_minutes"]
        c["min_std_10"] = minutes["min_std_10"]
        c["min_last_3"] = minutes["min_last_3"]
        c["season_min"] = minutes["season_min"]
        c["returning_from_absence"] = minutes["returning_from_absence"]
        c["prop_flags"] = list(review["review_flags"])
        c["exclude_from_auto"] = review["needs_review"]
        c["exclude_reason"] = (
            ",".join(review["exclude_reasons"]) if review["exclude_reasons"] else None
        )
        blended = review["over_prob"] if side == "over" else review["under_prob"]
        c["fair_prob"] = blended
        c["sizing_prob"] = blended
        if blended is not None:
            # model_prob used for EV/ranking is the blended fair prob when available.
            c["model_prob"] = float(blended)
            if c.get("market_prob") is not None:
                c["edge"] = float(blended) - float(c["market_prob"])
            if c.get("odds") is not None:
                ev = calculate_ev(float(blended), c["odds"])
                c["ev"] = None if ev is None else float(ev)
        return c

    candidates = [_augment_candidate(c) for c in (scored.get("candidates") or []) if still_pre_game(c)]
    candidates = [c for c in candidates if has_ev(c)]
    out_players = [_augment_candidate(c) for c in (scored.get("out_players") or []) if still_pre_game(c)]
    out_players = [c for c in out_players if has_ev(c)]

    passed_over = []
    for c in out_players:
        if c.get("ev", 0) >= min_ev:
            passed_over.append({**c, "reason": f"{c.get('player_name')} listed Out"})

    def _is_prop(c):
        return c.get("bet_type") == "player_prop"

    def _auto_eligible(c):
        if c.get("ev", 0) < min_ev:
            return False
        if _is_prop(c) and c.get("exclude_from_auto"):
            return False
        return True

    excluded_auto = []
    for c in candidates:
        if c.get("ev", 0) >= min_ev and _is_prop(c) and c.get("exclude_from_auto"):
            excluded_auto.append({**c, "reason": c.get("exclude_reason") or "excluded_from_auto"})

    eligible = [c for c in candidates if _auto_eligible(c)]
    eligible.sort(key=lambda c: c["ev"], reverse=True)

    # Visible diagnostics: includes candidates above EV floor even if excluded from auto.
    visible = [c for c in candidates if c.get("ev", 0) >= min_ev]
    visible.sort(key=lambda c: c["ev"], reverse=True)

    overall = select_top_picks(eligible, n_picks, False, max_props, max_teams)
    diversified = select_top_picks(eligible, n_picks, True, max_props, max_teams)
    chosen = diversified if diversify else overall
    flagged = [c for c in chosen if c.get("injury_flag")]
    prop_ranked = [c for c in visible if _is_prop(c)]
    team_ranked = [c for c in visible if not _is_prop(c)]

    def sizing(picks):
        if not picks:
            return None
        if len(picks) == 1:
            denom = max(int(n_picks or 1), 2)
            if whole_dollars:
                one_bankroll = float(max(1, math.floor(float(bankroll) / denom)))
            else:
                one_bankroll = float(max(1.0, round(float(bankroll) / denom, 2)))
            try:
                result = compute_stakes(
                    picks, one_bankroll, 0.0, account_balance=account_balance,
                    method=sizing_method, whole_dollars=whole_dollars,
                )
            except ValueError as exc:
                return {"error": str(exc)}
            if result is not None:
                result["fallback_reason"] = (
                    f"only 1 pick met EV, review and exposure limits — staked as 1/{denom} of the bankroll; "
                    "no winner-count guarantee"
                )
                result["goal_k"] = None
                result["profit_guaranteed_at_goal"] = False
            return result
        try:
            return compute_stakes(
                picks, bankroll, parlay_stake, account_balance=account_balance,
                method=sizing_method, whole_dollars=whole_dollars,
            )
        except ValueError as exc:
            return {"error": str(exc)}

    card = {
        "generated_at": scored.get("generated_at") or now.isoformat(timespec="seconds"),
        "slate_date": scored.get("slate_date") or (slate[0]["game_date"] if slate else eastern_date(now)),
        "source": scored.get("source"),
        "settings": {
            "bankroll": bankroll, "parlay_stake": parlay_stake,
            "include_threes": bool(scored.get("include_threes")),
            "min_ev": min_ev, "diversify": diversify,
            "n_picks": n_picks, "sizing_method": sizing_method,
            "whole_dollars": bool(whole_dollars),
            "max_props": max_props,
            "max_teams": max_teams,
        },
        "slate": slate,
        "live_games_skipped": [g["matchup"] for g in slate if g["status"] == "live"],
        "injuries": scored.get("injuries") or {},
        "candidates_scored": len(candidates) + len(out_players),
        "eligible_count": len(eligible),
        "overall_top3": overall,
        "diversified_top3": diversified,
        "overall_picks": overall,
        "diversified_picks": diversified,
        "team_ranked": team_ranked,
        "prop_ranked": prop_ranked,
        "n_picks": n_picks,
        "selected_mode": "diversified" if diversify else "overall",
        "picks": chosen,
        "sizing_overall": sizing(overall),
        "sizing_diversified": sizing(diversified),
        "passed_over": passed_over + excluded_auto,
        "excluded_from_auto": excluded_auto,
        "injury_flagged": flagged,
        "next_best": [c for c in eligible if not any(c is p for p in chosen)][:5],
    }
    card["sizing"] = card["sizing_diversified"] if diversify else card["sizing_overall"]
    return _jsonable(card)


def build_daily_card(
    bankroll=DEFAULT_BANKROLL,
    parlay_stake=DEFAULT_PARLAY_STAKE,
    include_threes=False,
    min_ev=DEFAULT_MIN_EV,
    diversify=False,
    odds_df=None,
    props_df=None,
    injuries_by_team=None,
    team_stats=None,
    player_stats=None,
    now=None,
    predict_game_fn=None,
    predict_spread_fn=None,
    predict_prop_fn=None,
    n_picks=3,
    sizing_method="growth",
    account_balance=None,
    whole_dollars=False,
    max_props=1,
    max_teams=None,
):
    """Score the slate and return the card dict (data may be injected for tests)."""
    scored = score_slate(
        include_threes=include_threes, odds_df=odds_df, props_df=props_df,
        injuries_by_team=injuries_by_team, team_stats=team_stats, player_stats=player_stats,
        now=now, predict_game_fn=predict_game_fn, predict_spread_fn=predict_spread_fn,
        predict_prop_fn=predict_prop_fn,
    )
    card = assemble_card(
        scored, bankroll=bankroll, parlay_stake=parlay_stake, n_picks=n_picks,
        min_ev=min_ev, diversify=diversify, sizing_method=sizing_method,
        account_balance=account_balance, whole_dollars=whole_dollars,
        max_props=max_props, max_teams=max_teams, now=now,
    )
    # A live CLI run without --save still contributes forecasts. Keep offline
    # replays and injected data out of the live history.
    if all(value is None for value in (odds_df, props_df, injuries_by_team, team_stats,
                                       player_stats, now, predict_game_fn, predict_spread_fn,
                                       predict_prop_fn)):
        try:
            from model.nba_opportunities import archive_slate
            archive_slate(scored, card)
        except Exception as exc:
            print(f"WARNING: Forecasts could not be archived: {exc}", file=sys.stderr)
    return card


def save_scored_slate(scored, path=SCORED_SLATE_PATH):
    """Atomically save a scored slate for fast re-assembly."""
    directory = os.path.dirname(path) or "."
    os.makedirs(directory, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix=".scored_slate.", suffix=".tmp", dir=directory)
    try:
        with os.fdopen(fd, "w") as f:
            json.dump(_jsonable(scored), f, indent=2)
        os.replace(tmp, path)
    except BaseException:
        try:
            os.unlink(tmp)
        except OSError:
            pass
        raise
    return path


def load_scored_slate(path=SCORED_SLATE_PATH, max_age_minutes=30, include_threes=False, now=None):
    """Return a fresh, matching scored slate, else None."""
    if not os.path.exists(path):
        return None
    try:
        with open(path) as f:
            scored = json.load(f)
    except (OSError, ValueError):
        return None
    if not isinstance(scored, dict):
        return None
    if bool(scored.get("include_threes")) != bool(include_threes):
        return None
    now = _coerce_now(now)
    # ESPN falls forward to the next day's slate late at night, so a saved slate
    # for today or later is still current; anything older is stale.
    if not scored.get("slate_date") or str(scored["slate_date"]) < eastern_date(now):
        return None
    try:
        generated = datetime.fromisoformat(str(scored.get("generated_at")).replace("Z", "+00:00"))
    except (TypeError, ValueError):
        return None
    if generated.tzinfo is None:
        generated = generated.astimezone()
    age = now - generated
    if age < timedelta(0) or age > timedelta(minutes=max_age_minutes):
        return None
    return scored


# ===== Ledger logging =====

def build_ledger_entries(picks, sizing, platform="DraftKings Predictions", placed_at=None):
    """N singles + one N-leg parlay in the `bet_tracker.json` format."""
    placed_at = placed_at or datetime.now().isoformat(timespec="seconds")
    legs_by_sel = {leg["selection"]: leg for leg in sizing["legs"]}
    singles = []
    for p in picks:
        leg = legs_by_sel[_pick_label(p)]
        singles.append({
            "bet_id": p["id"], "game_date": p["game_date"], "matchup": p["matchup"],
            "bet_type": p["bet_type"], "pick_type": p["pick_type"], "selection": p["selection"],
            "team": p.get("team"), "player_name": p.get("player_name"), "prop_type": p.get("prop_type"),
            "line": p.get("line"), "odds": p["odds"], "decimal_odds": leg["decimal_odds"],
            "stake": leg["stake"], "potential_profit": leg["profit_if_win"],
            "model_prob": round(p["model_prob"], 4), "model_ev": round(p["ev"], 4),
            "injury_flag": p.get("injury_flag"), "platform": platform, "status": "PENDING",
            "actual_result": None, "profit_loss": None, "settled_at": None, "placed_at": placed_at,
        })
    entries = list(singles)
    parlay = sizing.get("parlay") or {}
    if len(singles) >= 2 and parlay.get("stake"):
        date = singles[0]["game_date"]
        entries.append({
            "bet_id": f"{date}_PARLAY_{len(singles)}LEG_" + hashlib.md5(
                "|".join(s["bet_id"] for s in singles).encode()).hexdigest()[:6].upper(),
            "game_date": date,
            "matchup": " | ".join(dict.fromkeys(s["matchup"] for s in singles)),
            "bet_type": "parlay", "pick_type": f"{len(singles)}-leg parlay",
            "selection": " + ".join(s["selection"] for s in singles),
            "legs": [s["bet_id"] for s in singles], "line": None,
            "odds": parlay["american_odds"], "decimal_odds": parlay["decimal_odds"],
            "stake": parlay["stake"], "potential_profit": round(parlay["payout"] - parlay["stake"], 2),
            "model_prob": parlay.get("model_prob"), "model_ev": parlay.get("ev"),
            "platform": platform, "status": "PENDING", "actual_result": None,
            "profit_loss": None, "settled_at": None, "placed_at": placed_at,
        })
    return entries


def log_card_bets(picks, sizing, sync_sqlite=True):
    """Log singles + parlay via `daily_bet_tracker.log_bet`. Returns the ids added."""
    from model import daily_bet_tracker

    added = []
    for entry in build_ledger_entries(picks, sizing):
        if daily_bet_tracker.log_bet(entry, sync_sqlite=sync_sqlite):
            added.append(entry["bet_id"])
    return added


# ===== Settlement =====

_PROP_RE = re.compile(r"^(?P<player>.+?)\s+(?P<side>Over|Under)\s+(?P<line>[\d.]+)\s+(?P<prop>.+)$", re.I)
_PROP_ALIASES = {"threes": "3-Pointers", "3pm": "3-Pointers", "3-pointers made": "3-Pointers"}


def _team_from_selection(selection):
    token = str(selection or "").strip().split(" ")[0]
    return normalize_team_abbrev(token) or token.upper()


def _spread_line(bet):
    m = re.search(r"([+-]?\d+(?:\.\d+)?)\s*$", str(bet.get("selection") or ""))
    if m:
        return float(m.group(1))
    return float(bet.get("line") or 0.0)


def _find_game(conn, game_date, team):
    row = conn.execute(
        """SELECT home_team, away_team, home_score, away_score FROM game_results
           WHERE DATE(game_date) = DATE(?) AND (home_team = ? OR away_team = ?)
             AND home_score IS NOT NULL AND away_score IS NOT NULL
           ORDER BY fetched_at DESC LIMIT 1""",
        (game_date, team, team),
    ).fetchone()
    if not row:
        return None
    return dict(zip(("home_team", "away_team", "home_score", "away_score"), row))


def _team_margin(game, team):
    hs, as_ = float(game["home_score"]), float(game["away_score"])
    return (hs - as_) if game["home_team"] == team else (as_ - hs)


def _score_text(game):
    return f"{game['away_team']} {int(game['away_score'])}, {game['home_team']} {int(game['home_score'])}"


def _grade_prop(conn, bet):
    m = _PROP_RE.match(str(bet.get("selection") or ""))
    player = bet.get("player_name") or (m.group("player") if m else None)
    side = (bet.get("pick_type") or (m.group("side") if m else "")).lower()
    prop = bet.get("prop_type") if bet.get("prop_type") in PROP_TO_STAT else None
    if prop is None and m:
        raw = m.group("prop").strip()
        prop = next((p for p in PROP_TO_STAT if p.lower() == raw.lower()), _PROP_ALIASES.get(raw.lower()))
    line = bet.get("line") if bet.get("line") is not None else (float(m.group("line")) if m else None)
    if not player or side not in ("over", "under") or prop not in PROP_TO_STAT or line is None:
        return None
    stat = PROP_TO_STAT[prop]

    target = normalize_player_name(player)
    rows = conn.execute(
        f"SELECT player_name, team, {stat}, min FROM player_game_stats WHERE DATE(game_date) = DATE(?)",
        (bet["game_date"],),
    ).fetchall()
    match = next((r for r in rows if normalize_player_name(r[0]) == target), None)

    # Is the player's game final? Use the matchup teams (or the box score team).
    teams = [t.strip() for t in str(bet.get("matchup") or "").split("@")]
    if match:
        teams = [normalize_team_abbrev(match[1]) or match[1]] + teams
    game = next((g for g in (_find_game(conn, bet["game_date"], t) for t in teams if t) if g), None)
    if game is None:
        return None
    # A final score without that game's box score means the box sync hasn't landed
    # yet; stay pending instead of voiding the bet as "did not play".
    game_teams = {game["home_team"], game["away_team"]}
    if not any((normalize_team_abbrev(r[1]) or r[1]) in game_teams for r in rows):
        return None
    if match is None or parse_minutes(match[3]) <= 0:
        return "PUSH", f"{player} did not play (void)"
    actual = float(match[2] or 0)
    if actual == float(line):
        return "PUSH", f"{player} {actual:g} {prop.lower()} (push)"
    won = actual > float(line) if side == "over" else actual < float(line)
    return ("WIN" if won else "LOSS"), f"{player} {actual:g} {prop.lower()}"


def grade_single(conn, bet):
    """Return (status, description) for a final game, or None while pending."""
    btype = bet.get("bet_type")
    if btype == "player_prop":
        return _grade_prop(conn, bet)
    if btype not in ("moneyline", "spread"):
        return None
    team = normalize_team_abbrev(bet.get("team")) if bet.get("team") else _team_from_selection(bet.get("selection"))
    game = _find_game(conn, bet["game_date"], team)
    if game is None:
        return None
    margin = _team_margin(game, team)
    if btype == "moneyline":
        if margin == 0:
            return "PUSH", _score_text(game)
        return ("WIN" if margin > 0 else "LOSS"), f"{_score_text(game)} ({team} {'won' if margin > 0 else 'lost'} by {abs(int(margin))})"
    cover = margin + _spread_line(bet)
    status = "WIN" if cover > 0 else ("LOSS" if cover < 0 else "PUSH")
    return status, f"{_score_text(game)} ({bet.get('selection')} {'covered' if cover > 0 else 'push' if cover == 0 else 'failed'} by {abs(cover):g})"


def _profit(bet, status, decimal_override=None):
    stake = float(bet["stake"])
    if status == "LOSS":
        return round(-stake, 2)
    if status == "PUSH":
        return 0.0
    if decimal_override is not None:
        return round(stake * (decimal_override - 1.0), 2)
    if bet.get("to_pay"):
        return round(float(bet["to_pay"]) - stake, 2)
    dec = float(bet.get("decimal_odds") or american_to_decimal(bet["odds"]))
    return round(stake * (dec - 1.0), 2)


def _by_id_lookup(by_id, leg_id):
    try:
        return by_id.get(leg_id)
    except TypeError:  # unhashable leg id in a junk ledger entry
        return None


def grade_parlay(bet, by_id):
    legs = [_by_id_lookup(by_id, leg_id) for leg_id in bet.get("legs") or []]
    if not legs or any(leg is None for leg in legs):
        return None
    statuses = [leg.get("status") for leg in legs]
    won = sum(s == "WIN" for s in statuses)
    if "LOSS" in statuses:
        return "LOSS", f"{won} of {len(legs)} legs won", None
    if any(s not in SETTLED for s in statuses):
        return None
    if all(s == "PUSH" for s in statuses):
        return "PUSH", "all legs pushed", None
    if "PUSH" in statuses:
        dec = math.prod(
            float(leg.get("decimal_odds") or american_to_decimal(leg["odds"]))
            for leg in legs if leg["status"] == "WIN"
        )
        return "WIN", f"{won} legs won, {len(legs) - won} pushed (reduced)", dec
    return "WIN", f"all {len(legs)} legs won", None


def _sync_user_bet_result(conn, bet, now_iso):
    """Copy a settled NBA ledger bet's result into `user_bets` (no commit).

    Returns True if a row was written. Reads first, so a bet already in sync
    never takes SQLite's write lock.
    """
    from model import daily_bet_tracker

    bet_id = bet.get("bet_id")
    if (bet.get("status") not in ("WIN", "LOSS", "PUSH")
            or not isinstance(bet.get("profit_loss"), (int, float))
            or not isinstance(bet_id, (str, int)) or not bet_id
            or daily_bet_tracker.normalize_sport(bet.get("sport")) != "nba"):
        return False
    result, profit = bet["status"].lower(), float(bet["profit_loss"])
    rows = conn.execute(
        """SELECT actual_result, profit_loss, resolved_at FROM user_bets
           WHERE game_id = ? AND LOWER(COALESCE(sport, 'nba')) = 'nba'""",
        (bet_id,),
    ).fetchall()
    if not rows:
        return daily_bet_tracker._ensure_user_bet_row(conn, bet)
    if all(r[0] == result and r[1] is not None and abs(r[1] - profit) < 0.005 and r[2] for r in rows):
        return False
    conn.execute(
        """UPDATE user_bets SET actual_result = ?, profit_loss = ?, resolved_at = ?
           WHERE game_id = ? AND LOWER(COALESCE(sport, 'nba')) = 'nba'""",
        (result, profit, bet.get("settled_at") or bet.get("resolved_at") or now_iso, bet_id),
    )
    return True


def settle_pending_bets(conn=None, ledger_path=None, verbose=True, account_path=None):
    """
    Grade PENDING ledger bets whose games are final and mirror results into
    `user_bets` (matched on `game_id == bet_id`). Settled bets and stakes are
    never modified. Returns a summary dict.

    The real-money account is updated only for the real ledger (`ledger_path`
    is None) or when `account_path` is passed explicitly (tests).
    """
    from model import daily_bet_tracker
    from model.database import get_connection

    path = ledger_path or daily_bet_tracker.TRACKER_PATH
    if not os.path.exists(path):
        return {"settled": 0, "wins": 0, "losses": 0, "pushes": 0, "pending": 0,
                "total_pending": 0, "details": []}
    # Hold the shared ledger lock across read -> grade -> write so a bet
    # logged concurrently (NBA or NFL) is never overwritten.
    with daily_bet_tracker.ledger_lock(path):
        with open(path) as f:
            ledger = json.load(f)

        own = conn is None
        conn = conn or get_connection()
        details = []
        try:
            # Junk-ledger tolerance: a non-dict ledger reads as empty and a
            # missing/None/non-list ``bets`` reads as no bets; non-dict
            # entries are skipped below and (because ``bets`` stays the
            # ledger's own list) preserved unchanged if this run writes.
            if not isinstance(ledger, dict):
                ledger = {"bets": []}
            bets = ledger.get("bets")
            if not isinstance(bets, list):
                bets = []
            by_id = {}
            for _b in bets:
                if not isinstance(_b, dict):
                    continue
                _bid = _b.get("bet_id")
                if _bid is None:
                    continue
                try:
                    hash(_bid)
                except TypeError:  # junk ledger: unhashable bet_id, skip it
                    continue
                by_id[_bid] = _b
            now_iso = datetime.now().isoformat()

            def apply(bet, status, text, dec=None):
                bet["status"] = status
                bet["actual_result"] = text
                bet["profit_loss"] = _profit(bet, status, dec)
                bet["settled_at"] = now_iso
                details.append({"bet_id": bet.get("bet_id"), "status": status, "result": text,
                                "profit_loss": bet["profit_loss"]})

            for bet in bets:
                if not isinstance(bet, dict):
                    continue
                if bet.get("status") != "PENDING" or bet.get("bet_type") == "parlay":
                    continue
                # NBA and NFL share abbreviations (MIN, CLE, DET, ...). This grader
                # only knows NBA box scores, so non-NBA bets stay pending for the
                # NFL settler.
                if daily_bet_tracker.normalize_sport(bet.get("sport")) != "nba":
                    continue
                graded = grade_single(conn, bet)
                if graded:
                    apply(bet, *graded)
            for bet in bets:
                if not isinstance(bet, dict):
                    continue
                if bet.get("status") != "PENDING" or bet.get("bet_type") != "parlay":
                    continue
                if daily_bet_tracker.normalize_sport(bet.get("sport")) != "nba":
                    continue
                graded = grade_parlay(bet, by_id)
                if graded:
                    apply(bet, *graded)

            # The ledger is what the account is paid from, so it alone settles a
            # bet. Stage the user_bets rows first (a locked database then leaves
            # both stores untouched), save the ledger, and commit last. A crash
            # in between leaves only user_bets behind; the next run copies the
            # saved result across instead of grading the bet again.
            try:
                synced = False
                for bet in bets:
                    if isinstance(bet, dict) and _sync_user_bet_result(conn, bet, now_iso):
                        synced = True
                if details:
                    ledger["updated_at"] = now_iso
                    tmp = f"{path}.tmp"
                    with open(tmp, "w") as f:
                        json.dump(ledger, f, indent=2)
                    os.replace(tmp, path)
                if synced:
                    conn.commit()
            except Exception:
                conn.rollback()
                raise
            pending = sum(
                1 for b in bets
                if isinstance(b, dict) and b.get("status") == "PENDING"
                and daily_bet_tracker.normalize_sport(b.get("sport")) == "nba"
            )
            total_pending = sum(
                1 for b in bets if isinstance(b, dict) and b.get("status") == "PENDING"
            )
        finally:
            if own:
                conn.close()

    summary = {
        "settled": len(details),
        "wins": sum(d["status"] == "WIN" for d in details),
        "losses": sum(d["status"] == "LOSS" for d in details),
        "pushes": sum(d["status"] == "PUSH" for d in details),
        "pending": pending,
        "total_pending": total_pending,
        "details": details,
    }
    # Follow the real balance with settled bets. Never touch it for a throwaway
    # test ledger unless the caller explicitly supplied an account path.
    if ledger_path is None or account_path is not None:
        try:
            from model import account
            summary["account_applied"] = account.apply_settled_bets(
                [b for b in bets if isinstance(b, dict)], path=account_path)
        except Exception as exc:  # pragma: no cover - defensive
            summary["account_applied"] = 0
            summary["account_error"] = str(exc)
    if verbose:
        print(f"Settled {summary['settled']} bet(s): {summary['wins']}W-{summary['losses']}L-"
              f"{summary['pushes']}P | {pending} still pending")
        for d in details:
            print(f"  {d['bet_id']}: {d['status']} ({d['result']}) {d['profit_loss']:+.2f}")
    return summary


# ===== Report =====

def _fmt_odds(o):
    return "N/A" if o is None else (f"+{int(o)}" if int(o) > 0 else str(int(o)))


def _time_et(ts):
    dt = _parse_utc(ts)
    return dt.astimezone(_EASTERN).strftime("%-I:%M %p ET") if dt else str(ts)


def _fmt_money(value, signed=False):
    """Money format; signed amounts render as +$34.47 / -$6.55 (no stray sign before $)."""
    v = float(value or 0)
    text = f"${abs(v):.2f}"
    if not signed:
        return text
    return f"+{text}" if v >= 0 else f"-{text}"


def _net_range(nets):
    nets = list(nets)
    if not nets:
        return "—"
    if len(set(nets)) == 1:
        return _fmt_money(nets[0], signed=True)
    return f"{_fmt_money(min(nets), signed=True)} to {_fmt_money(max(nets), signed=True)}"


def render_card_markdown(card):
    s = card["settings"]
    picks = card.get("picks") or []
    requested = int(card.get("n_picks") or len(picks) or 3)
    n = len(picks)
    card_title = f"Daily Top {n} +EV Card" if n else "Daily +EV Card"
    top_header = f"## Top {n} +EV" if n else "## Top +EV"
    lines = [
        f"# 🎯 {card_title} — {card['slate_date']}",
        f"_Source: {card.get('source') or '—'} · generated {card['generated_at']} · min EV {s['min_ev']:.0%} · "
        f"3-Pointers {'included' if s['include_threes'] else 'excluded (DK Predictions)'} · "
        f"mode: {card['selected_mode']}_",
        "",
        "## Slate",
    ]
    if not card["slate"]:
        lines.append("No open games found.")
    for g in card["slate"]:
        tag = " — 🔴 LIVE (skipped)" if g["status"] == "live" else ""
        lines.append(f"- {_time_et(g['commence_time'])} · **{g['matchup']}**{tag}")

    lines += ["", "## Injuries (ESPN)"]
    teams = [t for g in card["slate"] for t in (g["away_team"], g["home_team"])]
    any_inj = False
    for t in teams:
        rows = (card.get("injuries") or {}).get(t) or []
        if rows:
            any_inj = True
            lines.append(f"- **{t}**: " + ", ".join(f"{r.get('player')} ({r.get('status')})" for r in rows))
    if not any_inj:
        lines.append("- None reported")

    lines += ["", f"{top_header} ({card['selected_mode']}) — {card['eligible_count']} of "
              f"{card['candidates_scored']} candidates met EV, review and exposure limits"]
    if not picks:
        lines.append("No pre-game bets met EV, review and exposure limits today. Pass.")
    else:
        if picks and n < requested:
            lines += ["", f"_Only {n} of the {requested} requested bets met EV, review and exposure limits "
                          f"({s['min_ev']:.0%} EV floor, one-per-game/diversity rules)._"]
        lines += ["", "| # | Pick | Game | Odds | Model | Market | EV | Injury |",
                  "|---|---|---|---|---|---|---|---|"]
        for i, p in enumerate(picks, 1):
            lines.append(
                f"| {i} | **{p['selection']}** | {p['matchup']} | {_fmt_odds(p['odds'])} | "
                f"{p['model_prob']:.1%} | {p['market_prob']:.1%} | {p['ev']:+.1%} | "
                f"{('⚠️ ' + p['injury_flag']) if p.get('injury_flag') else '✅'}"
                f"{(' · ' + p['injury_note']) if p.get('injury_note') else ''} |"
            )

    other = (card.get("diversified_picks") or card.get("diversified_top3") or []) \
        if card["selected_mode"] == "overall" else (card.get("overall_picks") or card.get("overall_top3") or [])
    if other and [p["id"] for p in other] != [p["id"] for p in picks]:
        label = "Diversified" if card["selected_mode"] == "overall" else "Overall"
        lines.append(f"\n_{label} alternative:_ " + " · ".join(
            f"{p['selection']} ({_fmt_odds(p['odds'])}, EV {p['ev']:+.1%})" for p in other))

    sz = card.get("sizing")
    if sz and not sz.get("error"):
        lines += ["", f"## Sizing — ${sz['bankroll']:.2f} bankroll "
                  f"(${sz['singles_budget']:.2f} singles + ${sz['parlay_stake']:.2f} parlay)"]
        method_used = sz.get("method_used") or sz.get("method") or "equal"
        method_line = f"**Sizing method:** {method_used}"
        if sz.get("whole_dollars"):
            method_line += " (whole-dollar stakes)"
        if sz.get("fallback_reason"):
            method_line += f" — fallback: {sz['fallback_reason']}"
        lines.append(method_line)
        sz_n = int(sz.get("n") or n)
        if sz_n == 1:
            lines.append(
                f"- ⚠️ Only 1 pick met EV, review and exposure limits — staked as 1/{max(requested, 2)} of the "
                "bankroll; no winner-count guarantee")
        min_profit = float(sz.get("min_profit", 1.0))
        goal_k = sz.get("goal_k")
        majority = sz_n // 2 + 1
        by_k = {row["k"]: row for row in (sz.get("outcome_summary") or [])}

        def rung_note(k):
            """Why winner count k is not guaranteed: can lose, or profits under the minimum."""
            worst = (by_k.get(k) or {}).get("min_net")
            if worst is None:
                return None
            if worst <= 0:
                return f"{k} of {sz_n} winners can lose (worst case {_fmt_money(worst, signed=True)})"
            if worst < min_profit - 1e-9:
                return (f"{k} of {sz_n} winners profit but can't guarantee the ${min_profit:.2f} "
                        f"minimum (worst case {_fmt_money(worst, signed=True)})")
            return None

        if sz_n >= 2:
            if goal_k:
                lines.append(f"- Goal guarantee met: **any {goal_k} of {sz_n}** ✅")
                for k in range(2, goal_k):
                    note = rung_note(k)
                    if note:
                        lines.append(f"- {note}")
            else:
                notes = [rung_note(k) for k in range(2, majority + 1)]
                notes = [x for x in notes if x]
                lines.append("- Goal guarantee met: ❌ no winner-count guarantee"
                             + (f" — {notes[-1]}" if notes else ""))
            min_winners = sz.get("min_winners_for_profit")
            if min_winners is not None:
                lines.append(f"- Profitable whenever at least {min_winners} of {sz_n} win")
        if sz_n == 3 and "two_of_three_profit_guaranteed" in sz:
            ok = sz["two_of_three_profit_guaranteed"]
            lines.append(f"- 2/3 profit guaranteed: {'✅ yes' if ok else '❌ no'} "
                         f"(worst 2/3 net {_fmt_money(sz['min_2of3_net'], signed=True)})")

        goal_label = f"{goal_k}/{sz_n}-guarantee floor" if goal_k else "Goal floor"
        lines += ["", "| Pick | Odds | Stake | Pays | Don't take below (EV) | " + goal_label + " |",
                  "|---|---|---|---|---|---|"]
        for leg in sz["legs"]:
            f1 = f"{leg['min_decimal_odds']:.2f}x" if leg.get("min_decimal_odds") else "—"
            f2 = leg.get("min_decimal_odds_goal")
            f2 = "any" if f2 == 1.01 else (f"{f2:.2f}x" if f2 else "—")
            lines.append(f"| {leg['selection']} | {_fmt_odds(leg['odds'])} ({leg['decimal_odds']:.2f}x) | "
                         f"${leg['stake']:.2f} | ${leg['payout']:.2f} | {f1} | {f2} |")
        par = sz["parlay"]
        if par.get("stake"):
            lines.append(f"| Parlay ({len(sz['legs'])} legs) | {_fmt_odds(par['american_odds'])} "
                         f"({par['decimal_odds']:.2f}x) | ${par['stake']:.2f} | ${par['payout']:.2f} | — | — |")

        lines += ["", "**Outcome summary (net P&L)**"]
        for row in sz.get("outcome_summary") or []:
            prob = row.get("prob_blended")
            prob_text = f" · {prob:.1%}" if prob is not None else ""
            lines.append(f"- {row['label']} hit: {_net_range([row.get('min_net'), row.get('max_net')])}"
                         f"{prob_text}")
        if sz.get("expected_net") is not None:
            lines.append(f"- Model expected net: {_fmt_money(sz['expected_net'], signed=True)}")
        if sz.get("expected_net_blended") is not None:
            lines.append(f"- Blended expected net: {_fmt_money(sz['expected_net_blended'], signed=True)}")
    elif sz and sz.get("error"):
        lines.append(f"\nSizing error: {sz['error']}")

    warnings = []
    for p in card["passed_over"]:
        warnings.append(f"- ⛔ Passed over **{p['selection']}** (EV {p['ev']:+.1%}): {p['reason']}")
    for p in card["injury_flagged"]:
        warnings.append(f"- ⚠️ **{p['selection']}**: {p['injury_flag']}")
    if card["live_games_skipped"]:
        warnings.append("- 🔴 Live games skipped: " + ", ".join(card["live_games_skipped"]))
    if warnings:
        lines += ["", "## Warnings"] + warnings
    return "\n".join(lines)


def save_card(card, path=CARD_PATH):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w") as f:
        json.dump(card, f, indent=2, default=str)
    return path


def main(argv=None):
    import argparse

    parser = argparse.ArgumentParser(description="Daily Top-N +EV card with growth-optimal sizing")
    parser.add_argument("--sync", action="store_true", help="Sync completed ESPN games/box scores first")
    parser.add_argument("--settle", action="store_true", help="Grade pending ledger bets that are final")
    parser.add_argument("--bankroll", type=float, default=DEFAULT_BANKROLL)
    parser.add_argument("--parlay-stake", type=float, default=DEFAULT_PARLAY_STAKE)
    parser.add_argument("--include-threes", action="store_true", help="Include 3-Pointers props")
    parser.add_argument("--min-ev", type=float, default=DEFAULT_MIN_EV, help="EV floor per $1 (0.05 = +5%%)")
    parser.add_argument("--diversify", action="store_true", help="Max one pick per game")
    parser.add_argument("--picks", type=int, default=3, help="Number of picks (2..8, default 3)")
    parser.add_argument("--sizing", choices=("growth", "equal"), default="growth",
                        help="Stake sizing method (default growth)")
    parser.add_argument("--account-balance", type=float, default=None,
                        help="Real account balance for growth sizing (default: account.json)")
    parser.add_argument("--whole-dollars", action="store_true",
                        help="Round every stake to a whole dollar (DraftKings Predictions)")
    parser.add_argument("--json", action="store_true", help="Print the card as JSON")
    parser.add_argument("--save", action="store_true", help=f"Save to {CARD_PATH} (and the scored slate)")
    parser.add_argument("--no-card", action="store_true",
                        help="Only run --sync / --settle (morning job); don't build today's card")
    parser.add_argument("--official", action="store_true",
                        help="Mark this saved card as the scheduled selection for its date")
    parser.add_argument("--dashboard-controls", action="store_true",
                        help="Use NBA dashboard parlay and exposure controls for this card")
    parser.add_argument("--settle-opportunities", action="store_true",
                        help="Grade archived NBA forecasts independently of actual bets")
    args = parser.parse_args(argv)
    if args.official and not args.save:
        parser.error("--official requires --save")
    controls = {}
    if args.dashboard_controls:
        from dashboard.prefs import load_prefs
        prefs = load_prefs()
        args.parlay_stake = prefs["parlay_stake"] if prefs["parlay_enabled"] else 0.0
        controls = {k: prefs[k] for k in ("max_props", "max_teams")}
        if args.whole_dollars and float(args.parlay_stake) > 0 and not float(args.parlay_stake).is_integer():
            print(
                "WARNING: Saved dashboard parlay stake is fractional with --whole-dollars; "
                "omitting parlay and building singles only."
            )
            args.parlay_stake = 0.0
        if args.parlay_stake > 0 and args.bankroll - args.parlay_stake < (args.picks if args.whole_dollars else 0.01 * args.picks):
            print(
                "WARNING: Saved dashboard parlay stake is not affordable with the scheduled bankroll; "
                "omitting parlay and building singles only."
            )
            args.parlay_stake = 0.0

    if not 2 <= args.picks <= 8:
        parser.error("--picks must be between 2 and 8")
    if args.parlay_stake < 0:
        parser.error("--parlay-stake must be >= 0")
    if not args.dashboard_controls:
        if args.parlay_stake >= args.bankroll:
            parser.error("--parlay-stake must be less than --bankroll")

    exit_code = 0
    if args.sync:
        from model.espn_sync import sync_espn_season
        sync_errors = (sync_espn_season() or {}).get("errors") or []
        if sync_errors:
            exit_code = 1
            print(f"SYNC ERRORS ({len(sync_errors)}):")
            for err in sync_errors:
                print(f"  - {err}")
    if args.settle:
        settle_summary = settle_pending_bets()
        if isinstance(settle_summary, dict) and settle_summary.get("account_error"):
            # The unattended 8 AM job must not silently stop updating the balance.
            exit_code = 1
            print(f"ACCOUNT ERROR: {settle_summary['account_error']}")
        from model.daily_bet_tracker import log_unlogged_slates
        log_unlogged_slates()
    if args.settle_opportunities:
        try:
            from model.nba_opportunities import settle_opportunities
            grades = settle_opportunities()
            print("NBA opportunity grading:", grades)
            if grades.get("errors"):
                exit_code = 1
            if args.sync:
                from model.nba_opportunity_results import grade_missing_events
                extra = grade_missing_events()
                print("NBA supplemental event grading:", extra)
                if extra.get("errors"):
                    exit_code = 1
        except Exception as exc:
            print(f"WARNING: NBA forecast grading failed: {exc}", file=sys.stderr)
            exit_code = 1
    if args.no_card:
        return exit_code

    from model import account as account_mod
    account_balance = args.account_balance
    if account_balance is None:
        account_state = account_mod.load_account()
        if account_state.get("corrupt"):
            exit_code = 1
            print(f"ACCOUNT ERROR: {account_mod.ACCOUNT_PATH} is corrupt; growth sizing falls back "
                  "to equal payout until it is fixed.")
        account_balance = account_state.get("balance")

    if args.save:
        scored = score_slate(include_threes=args.include_threes)
        card = assemble_card(
            scored, bankroll=args.bankroll, parlay_stake=args.parlay_stake, n_picks=args.picks,
            min_ev=args.min_ev, diversify=args.diversify, sizing_method=args.sizing,
            account_balance=account_balance, whole_dollars=args.whole_dollars, **controls,
        )
        print(f"Saved card to {save_card(card)}")
        if not args.include_threes:
            print(f"Saved scored slate to {save_scored_slate(scored)}")
        if args.official or scored.get("candidates") or scored.get("out_players"):
            try:
                from model.nba_opportunities import archive_slate
                archive_slate(scored, card, official=args.official)
            except Exception as exc:
                print(f"WARNING: Card saved but forecasts could not be archived: {exc}", file=sys.stderr)
                exit_code = 1
    else:
        card = build_daily_card(
            bankroll=args.bankroll, parlay_stake=args.parlay_stake, include_threes=args.include_threes,
            min_ev=args.min_ev, diversify=args.diversify, n_picks=args.picks,
            sizing_method=args.sizing, account_balance=account_balance,
            whole_dollars=args.whole_dollars, **controls,
        )
    print(json.dumps(card, indent=2, default=str) if args.json else render_card_markdown(card))
    return exit_code


if __name__ == "__main__":
    sys.exit(main())
