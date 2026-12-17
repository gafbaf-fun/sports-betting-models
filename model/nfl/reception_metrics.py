"""Accuracy and paper-trading metrics for the prospective receptions study.

The study freezes one pregame quote per player-game.  :func:`compare` scores
the base distribution and the shadow distribution on that frozen sample, and
:func:`grade` exposes the per-row settlement used by the audit view.

Scoring
    Outcomes are three-class (over / under / push) so integer lines are not
    silently thrown away.  Brier score is ``0.5 * sum((p - y) ** 2)`` over the
    three class probabilities; on a half line that is the usual binary Brier
    score.  Log loss is ``-log(max(p_actual, 1e-15))``.

Paper policy
    Each model is evaluated independently.  A row is only actionable when it
    has a real book quote and both American prices are valid.  The model takes
    the side with strictly positive EV and passes otherwise.  Pushes return
    the stake, every pick is one flat unit, and no price is estimated.  ROI is
    net units divided by picks (``None`` when there were no picks).

Uncertainty
    Brier and profit changes are paired row by row and bootstrapped in
    season-week clusters.  Profit intervals are per real opportunity, counting
    passes as zero.  With fewer than eight clusters the intervals are ``None``.

All results are plain Python values suitable for ``json.dumps(..., allow_nan=False)``.
"""
from __future__ import annotations

import math
import random

BOOTSTRAP_DRAWS = 5000
BOOTSTRAP_SEED = 42
MIN_CLUSTERS = 8
PROB_FLOOR = 1e-15

_OUTCOME_INDEX = {"over": 0, "under": 1, "push": 2}


def _finite(value):
    """Return ``value`` as a finite float, or ``None`` when unusable."""
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) else None


def _is_real_quote(value):
    """Missing provenance must never qualify for simulated returns."""
    return _finite(value) == 1.0


def _american_price(value):
    """Return a valid American price, or ``None`` for missing/unusable data."""
    number = _finite(value)
    if number is None or abs(number) < 100:
        return None
    return number


def _american_profit(price):
    """Net profit on a winning one-unit bet at an American price."""
    return price / 100.0 if price > 0 else 100.0 / abs(price)


def _outcome(line, actual):
    if actual > line:
        return "over"
    if actual < line:
        return "under"
    return "push"


def _probabilities(row, prefix):
    """Return the model's unconditional (over, under, push) probabilities."""
    over = _finite(row.get(prefix + "_over"))
    under = _finite(row.get(prefix + "_under"))
    push = _finite(row.get(prefix + "_push", 0.0))
    if over is None or under is None or push is None:
        raise ValueError("Missing or invalid %s probabilities" % prefix)
    if (min(over, under, push) < 0 or max(over, under, push) > 1
            or not math.isclose(over + under + push, 1., abs_tol=1e-8)):
        raise ValueError("Invalid probability mass")
    return over, under, push


def _prepare(row):
    """Normalize the fields shared by :func:`compare` and :func:`grade`."""
    line = _finite(row.get("line"))
    actual = _finite(row.get("actual"))
    if line is None or actual is None:
        raise ValueError("Row requires a finite line and actual")
    over = _american_price(row.get("over_price"))
    under = _american_price(row.get("under_price"))
    return {
        "line": line,
        "actual": actual,
        "outcome": _outcome(line, actual),
        "season": row.get("season"),
        "week": row.get("week"),
        "real": _is_real_quote(row.get("real_quote")) and over is not None and under is not None,
        "over_price": over,
        "under_price": under,
        "probabilities": {
            "base": _probabilities(row, "base"),
            "shadow": _probabilities(row, "shadow"),
        },
    }


def _decision(prepared, model):
    """Return ``(side, ev)`` for one model.

    ``side`` is ``over``, ``under`` or ``pass``.  ``ev`` is the EV of the
    chosen side, or the best available EV when the row passes only because no
    side is strictly positive.  It is ``None`` when no real two-way quote is
    usable.
    """
    if not prepared["real"]:
        return "pass", None
    over_price = prepared["over_price"]
    under_price = prepared["under_price"]
    if over_price is None or under_price is None:
        return "pass", None

    over, under, _ = prepared["probabilities"][model]
    ev_over = over * _american_profit(over_price) - under
    ev_under = under * _american_profit(under_price) - over
    if not math.isfinite(ev_over) or not math.isfinite(ev_under):
        return "pass", None
    if ev_over > 0.0 and ev_over >= ev_under:
        return "over", ev_over
    if ev_under > 0.0:
        return "under", ev_under
    return "pass", max(ev_over, ev_under)


def _profit(side, outcome, price):
    """Net profit in flat units for a settled pick; passes and pushes are zero."""
    if side == "pass" or outcome == "push":
        return 0.0
    if side == outcome:
        return _american_profit(price)
    return -1.0


def _brier(probabilities, outcome):
    index = _OUTCOME_INDEX[outcome]
    total = 0.0
    for position, probability in enumerate(probabilities):
        target = 1.0 if position == index else 0.0
        total += (probability - target) ** 2
    return 0.5 * total


def _log_loss(probabilities, outcome):
    probability = probabilities[_OUTCOME_INDEX[outcome]]
    return -math.log(max(probability, PROB_FLOOR))


def _mean(values):
    return sum(values) / len(values) if values else 0.0


def _model_metrics(prepared, model):
    """Aggregate one model and return the per-row series used by bootstrap."""
    briers = []
    log_losses = []
    biases = []
    profits = []
    bets = wins = losses = pushes = 0
    units = 0.0

    for row in prepared:
        probabilities = row["probabilities"][model]
        outcome = row["outcome"]
        briers.append(_brier(probabilities, outcome))
        log_losses.append(_log_loss(probabilities, outcome))
        biases.append(probabilities[0] - (1.0 if outcome == "over" else 0.0))

        side, _ = _decision(row, model)
        profit = 0.0
        if side != "pass":
            bets += 1
            price = row["over_price"] if side == "over" else row["under_price"]
            profit = _profit(side, outcome, price)
            units += profit
            if outcome == "push":
                pushes += 1
            elif side == outcome:
                wins += 1
            else:
                losses += 1
        profits.append(profit)

    metrics = {
        "brier": _mean(briers),
        "log_loss": _mean(log_losses),
        "bias_over": _mean(biases),
        "bets": bets,
        "wins": wins,
        "losses": losses,
        "pushes": pushes,
        "units": units,
        "roi": units / bets if bets else None,
    }
    return metrics, briers, log_losses, profits


def _cluster_key(row):
    return row["season"], row["week"]


def _quantile(values, q):
    """Linear-interpolated quantile of an already-sorted list."""
    if len(values) == 1:
        return values[0]
    position = (len(values) - 1) * q
    lower = int(math.floor(position))
    upper = int(math.ceil(position))
    if lower == upper:
        return values[lower]
    weight = position - lower
    return values[lower] * (1.0 - weight) + values[upper] * weight


def _cluster_bootstrap(values, clusters):
    """Bootstrap the row-weighted mean difference by season-week cluster."""
    if not values:
        return None
    sums = {}
    counts = {}
    for value, cluster in zip(values, clusters):
        sums[cluster] = sums.get(cluster, 0.0) + value
        counts[cluster] = counts.get(cluster, 0) + 1
    if len(sums) < MIN_CLUSTERS:
        return None

    keys = sorted(sums, key=repr)
    cluster_sums = [sums[key] for key in keys]
    cluster_counts = [counts[key] for key in keys]
    total_clusters = len(keys)
    rng = random.Random(BOOTSTRAP_SEED)
    means = []
    for _ in range(BOOTSTRAP_DRAWS):
        total = 0.0
        count = 0
        for _ in range(total_clusters):
            index = rng.randrange(total_clusters)
            total += cluster_sums[index]
            count += cluster_counts[index]
        means.append(total / count)
    means.sort()
    return [_quantile(means, 0.025), _quantile(means, 0.975)]


def compare(rows):
    """Compare base and shadow distributions on already graded quotes.

    Args:
        rows: Iterable of dictionaries with one pregame quote per player-game.
            Required keys are ``season``, ``week``, ``game_id``, ``player_id``,
            ``line``, ``actual``, ``base_*``, ``shadow_*``, ``real_quote``,
            ``over_price`` and ``under_price``.

    Returns:
        A JSON-safe dictionary with aggregate metrics for both models, paired
        deltas (shadow minus base), and season-week bootstrap intervals.
    """
    prepared = [_prepare(row) for row in rows]
    n = len(prepared)

    base, base_brier, base_log_loss, base_profit = _model_metrics(prepared, "base")
    shadow, shadow_brier, shadow_log_loss, shadow_profit = _model_metrics(prepared, "shadow")

    brier_changes = [s - b for s, b in zip(shadow_brier, base_brier)]
    log_loss_changes = [s - b for s, b in zip(shadow_log_loss, base_log_loss)]
    all_clusters = [_cluster_key(row) for row in prepared]

    real = [index for index, row in enumerate(prepared) if row["real"]]
    profit_changes = [shadow_profit[index] - base_profit[index] for index in real]
    real_clusters = [all_clusters[index] for index in real]

    return {
        "n": n,
        "weeks": len(set(all_clusters)),
        "opportunities": len(real),
        "different_decisions": sum(
            _decision(prepared[i], "base")[0] != _decision(prepared[i], "shadow")[0]
            for i in real
        ),
        "base": base,
        "shadow": shadow,
        "brier_delta": _mean(brier_changes),
        "brier_ci95": _cluster_bootstrap(brier_changes, all_clusters),
        "log_loss_delta": _mean(log_loss_changes),
        "units_delta": _mean(profit_changes),
        "units_ci95": _cluster_bootstrap(profit_changes, real_clusters),
    }


def grade(row):
    """Return the audit fields for one graded quote.

    The result contains the realized ``outcome``, each model's policy ``side``
    and ``ev``, and the settled flat-unit ``profit``.
    """
    prepared = _prepare(row)
    base_side, base_ev = _decision(prepared, "base")
    shadow_side, shadow_ev = _decision(prepared, "shadow")
    base_price = prepared["over_price"] if base_side == "over" else prepared["under_price"]
    shadow_price = prepared["over_price"] if shadow_side == "over" else prepared["under_price"]
    return {
        "outcome": prepared["outcome"],
        **{model + "_" + metric: func(prepared["probabilities"][model], prepared["outcome"])
           for model in ("base", "shadow")
           for metric, func in (("brier", _brier), ("log_loss", _log_loss))},
        "base_side": base_side,
        "shadow_side": shadow_side,
        "base_ev": base_ev,
        "shadow_ev": shadow_ev,
        "base_profit": _profit(base_side, prepared["outcome"], base_price),
        "shadow_profit": _profit(shadow_side, prepared["outcome"], shadow_price),
    }
