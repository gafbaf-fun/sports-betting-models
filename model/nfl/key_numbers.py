"""
Empirical NFL key-number probability engine.

NFL final margins are NOT continuous: scoring comes in 3s and 7s, so margins of
3, 7, 10, 6, 4, 14 ... occur far more often than a Normal curve predicts. This
module turns a model's predicted margin/total into a *discrete* integer PMF:

    P(margin = k) ∝ w(k) * [Φ((k + .5 - μ)/σ) - Φ((k - .5 - μ)/σ)]

where ``w(k)`` is an empirical key-number excess multiplier (symmetric in ±k,
1.0 for non-key integers). Cover/push probabilities, push-aware EV, de-vigging,
and key-number hook detection are built on top of that PMF.

SIGN CONVENTIONS
    * ``pred_margin`` / margins are HOME margin (home_score - away_score).
    * ``home_spread`` is standard sportsbook notation for the HOME side:
      ``-3.0`` = home lays 3 (home covers if margin > 3, push at exactly 3);
      ``+3.5`` = home gets 3.5 (home covers if margin > -3.5).
      Home covers iff ``margin + home_spread > 0``; push iff ``== 0``.
"""
import math
import os
import sys
import warnings

import numpy as np
from scipy.optimize import brentq, minimize_scalar
from scipy.special import ndtr

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from model.nfl.config import NFL_KEY_NUMBER_BAD_SIDE_BUFFER  # noqa: E402

# ---------------------------------------------------------------------------
# Defaults
# ---------------------------------------------------------------------------
# Scale of the underlying Normal. With key weights applied the realized std of
# the PMF is ~1 point smaller (14.3 -> ~13.0, the typical NFL RMSE of final
# margin vs. closing spread). ``fit_margin_distribution`` returns this scale.
DEFAULT_MARGIN_STD = 14.3
DEFAULT_TOTAL_STD = 13.8   # typical NFL residual std of final total vs. closing total
DEFAULT_MAX_MARGIN = 60
DEFAULT_MAX_TOTAL = 130

# Empirical excess multipliers for |home margin| relative to a discretized Normal
# (fit to ~20 seasons of NFL final margins; non-listed integers = 1.0). Applied
# symmetrically to +k and -k. ``0`` is the regular-season tie mass (~0.3-0.4%
# of games end tied after OT), which a Normal would badly overstate (~3%).
DEFAULT_KEY_WEIGHTS = {
    0: 0.18,
    1: 1.05,
    2: 1.05,
    3: 4.00,
    4: 1.35,
    6: 1.50,
    7: 2.70,
    8: 1.05,
    10: 1.90,
    11: 1.15,
    13: 1.20,
    14: 1.90,
    17: 1.80,
    21: 1.60,
}

# Primary/secondary key numbers for hook detection, with severity multipliers
# applied to ``NFL_KEY_NUMBER_BAD_SIDE_BUFFER``.
KEY_HOOK_SEVERITY = {3: 1.0, 7: 1.0, 10: 0.5, 14: 0.5}

_EPS = 1e-9


# ---------------------------------------------------------------------------
# Odds helpers
# ---------------------------------------------------------------------------
def american_to_decimal(american_odds):
    """American odds (-110, +150) -> decimal odds (1.909, 2.5).

    Prices with ``abs(odds) < 100`` are not American odds (``+100`` / ``-100``
    are the shortest valid prices). Non-finite values are rejected.
    """
    odds = float(american_odds)
    if not math.isfinite(odds) or abs(odds) < 100:
        raise ValueError(f"Invalid American odds: {american_odds!r}")
    return 1.0 + odds / 100.0 if odds > 0 else 1.0 + 100.0 / abs(odds)


def american_to_implied(american_odds):
    """American odds -> raw (vigged) implied probability."""
    return 1.0 / american_to_decimal(american_odds)


# ---------------------------------------------------------------------------
# Discrete distributions
# ---------------------------------------------------------------------------
def margin_support(max_margin=DEFAULT_MAX_MARGIN):
    """Integer support ``[-max_margin, ..., +max_margin]`` used by :func:`margin_pmf`."""
    return np.arange(-int(max_margin), int(max_margin) + 1)


def _validate_std(residual_std):
    std = float(residual_std)
    if not std > 0 or not math.isfinite(std):
        raise ValueError(f"residual_std must be a positive finite number, got {residual_std!r}")
    return std


def _discretized_normal(support, mu, sigma):
    """Unnormalized Normal mass on each integer bin [k - .5, k + .5]."""
    z_hi = (support + 0.5 - mu) / sigma
    z_lo = (support - 0.5 - mu) / sigma
    return ndtr(z_hi) - ndtr(z_lo)


def _weight_vector(support, weights, symmetric):
    """Map ``{int: multiplier}`` onto the support (string keys from JSON allowed)."""
    w = np.ones(len(support), dtype=float)
    if not weights:
        return w
    clean = {int(float(k)): float(v) for k, v in weights.items()}
    for i, k in enumerate(support):
        k = int(k)
        if k in clean:
            w[i] = clean[k]
        elif symmetric and -k in clean:
            w[i] = clean[-k]
    if np.any(w < 0) or not np.all(np.isfinite(w)):
        raise ValueError("Key weights must be finite and non-negative")
    return w


def _normalize(mass):
    total = mass.sum()
    if not total > 0:
        raise ValueError("Distribution has zero mass; check inputs")
    return mass / total


def margin_pmf(pred_margin, residual_std, key_weights=None, max_margin=DEFAULT_MAX_MARGIN):
    """Discrete PMF of the final home margin.

    Args:
        pred_margin: model-predicted home margin (home - away).
        residual_std: calibrated residual std (points) = scale of the underlying
            Normal; use ``fit_margin_distribution(...)["residual_std"]``.
        key_weights: ``{|margin|: multiplier}``; ``None`` -> :data:`DEFAULT_KEY_WEIGHTS`,
            ``{}`` -> plain discretized Normal. Negative keys override the
            mirrored positive key for that side only.
        max_margin: support is ``[-max_margin, +max_margin]``.

    Returns:
        ``np.ndarray`` of length ``2 * max_margin + 1`` summing to 1, where index
        ``i`` corresponds to margin ``i - max_margin`` (see :func:`margin_support`).
    """
    sigma = _validate_std(residual_std)
    support = margin_support(max_margin)
    weights = DEFAULT_KEY_WEIGHTS if key_weights is None else key_weights
    mass = _discretized_normal(support, float(pred_margin), sigma) * _weight_vector(support, weights, True)
    return _normalize(mass)


def total_support(max_total=DEFAULT_MAX_TOTAL):
    """Integer support ``[0, ..., max_total]`` used by :func:`total_pmf`."""
    return np.arange(0, int(max_total) + 1)


def total_pmf(pred_total, residual_std, integer_weights=None, max_total=DEFAULT_MAX_TOTAL):
    """Discrete PMF of the final combined score over ``[0, max_total]``.

    ``integer_weights`` maps an exact total (e.g. ``41``) -> multiplier; ``None``
    or ``{}`` -> plain discretized Normal (totals are far less lumpy than margins;
    fit weights with :func:`fit_total_distribution`).
    """
    sigma = _validate_std(residual_std)
    support = total_support(max_total)
    mass = _discretized_normal(support, float(pred_total), sigma) * _weight_vector(
        support, integer_weights or {}, False)
    return _normalize(mass)


def _split_probs(support, pmf, threshold):
    """Return (P(x > threshold), P(x == threshold), P(x < threshold))."""
    above = support > threshold + _EPS
    equal = np.abs(support - threshold) <= _EPS
    p_above = float(pmf[above].sum())
    p_equal = float(pmf[equal].sum())
    p_below = max(0.0, 1.0 - p_above - p_equal)
    return p_above, p_equal, p_below


def spread_cover_probs(pred_margin, home_spread, residual_std, key_weights=None,
                       max_margin=DEFAULT_MAX_MARGIN):
    """Home/away cover and push probabilities for a sportsbook home spread.

    Home covers iff ``margin + home_spread > 0`` (``-3.0``: margin > 3; push at 3;
    ``+3.5``: margin > -3.5, never a push).

    Returns:
        ``{"home_cover": float, "away_cover": float, "push": float}`` (sums to 1).
    """
    pmf = margin_pmf(pred_margin, residual_std, key_weights, max_margin)
    support = margin_support(max_margin)
    home, push, away = _split_probs(support, pmf, -float(home_spread))
    return {"home_cover": home, "away_cover": away, "push": push}


def moneyline_probs(pred_margin, residual_std, key_weights=None, max_margin=DEFAULT_MAX_MARGIN,
                    tie_split=True):
    """Home/away win probability from the margin PMF.

    With ``tie_split=True`` the (small) tie mass is split evenly so the two
    probabilities sum to 1; otherwise ``"tie"`` is returned separately.
    """
    res = spread_cover_probs(pred_margin, 0.0, residual_std, key_weights, max_margin)
    home, away, tie = res["home_cover"], res["away_cover"], res["push"]
    if tie_split:
        return {"home_win": home + tie / 2.0, "away_win": away + tie / 2.0, "tie": 0.0}
    return {"home_win": home, "away_win": away, "tie": tie}


def total_probs(pred_total, total_line, residual_std, integer_weights=None,
                max_total=DEFAULT_MAX_TOTAL):
    """Over/under/push probabilities with exact push mass on integer lines.

    Returns:
        ``{"over": float, "under": float, "push": float}`` (sums to 1).
    """
    pmf = total_pmf(pred_total, residual_std, integer_weights, max_total)
    support = total_support(max_total)
    over, push, under = _split_probs(support, pmf, float(total_line))
    return {"over": over, "under": under, "push": push}


# ---------------------------------------------------------------------------
# Market-anchored pricing
# ---------------------------------------------------------------------------
# Multiplying a Normal centred on ``mu`` by zero-centred key weights (w(3)=4.0,
# w(7)=2.7, ...) drags the PMF's mean/median toward 0. Pricing a spread with
# ``spread_cover_probs(-home_spread, ...)`` therefore does NOT return the
# market's de-vigged cover probability at zero model edge: the dog side picks up
# several points of fabricated EV. The anchored functions below first solve for
# the Normal location ``mu*`` whose key-weighted PMF reproduces the market's
# ex-push cover probability exactly, then shift that location by the model's
# edge (``pred - market``). At zero edge the result is exactly the market.
def _solve_anchor_location(conditional_prob, target, center, sigma):
    """Root-find ``mu`` with ``conditional_prob(mu) == target`` (monotone in mu)."""
    def f(mu):
        return conditional_prob(mu) - target

    width = 4.0 * sigma
    max_width = max(60.0, 8.0 * sigma)
    while True:
        lo, hi = center - width, center + width
        f_lo, f_hi = f(lo), f(hi)
        if f_lo <= 0.0 <= f_hi:
            break
        if width >= max_width:
            # Target is unreachable inside the widest bracket (extreme line or
            # probability) - return the closest endpoint.
            warnings.warn(
                f"Anchor location target {target:.4f} not bracketed within +/-{max_width:.1f} "
                f"around {center:.2f}; clamping to endpoint.",
                RuntimeWarning,
                stacklevel=3,
            )
            return float(lo if abs(f_lo) < abs(f_hi) else hi)
        width = min(max_width, width * 1.5)
    if f_lo == 0.0:
        return float(lo)
    if f_hi == 0.0:
        return float(hi)
    return float(brentq(f, lo, hi, xtol=1e-10, rtol=1e-12, maxiter=200))


def solve_spread_location(home_spread, residual_std, market_home_cover_prob=0.5, key_weights=None,
                          max_margin=DEFAULT_MAX_MARGIN):
    """Normal location whose key-weighted margin PMF matches the market.

    Solves ``p_home / (p_home + p_away) == market_home_cover_prob`` (ex-push home
    cover probability) for the location ``mu*`` of the underlying Normal.

    Args:
        home_spread: sportsbook HOME spread (``-3.0`` = home lays 3).
        residual_std: scale of the underlying Normal.
        market_home_cover_prob: de-vigged market home cover probability.
        key_weights: as in :func:`margin_pmf` (``None`` -> defaults).

    Returns:
        ``float`` location ``mu*``.
    """
    sigma = _validate_std(residual_std)
    target = float(np.clip(float(market_home_cover_prob), 1e-4, 1.0 - 1e-4))
    support = margin_support(max_margin)
    weights = DEFAULT_KEY_WEIGHTS if key_weights is None else key_weights
    w_vec = _weight_vector(support, weights, True)
    threshold = -float(home_spread)
    above = support > threshold + _EPS
    below = support < threshold - _EPS

    def conditional(mu):
        mass = _discretized_normal(support, mu, sigma) * w_vec
        p_home, p_away = float(mass[above].sum()), float(mass[below].sum())
        denom = p_home + p_away
        if denom <= 0:
            return 0.5
        return p_home / denom

    return _solve_anchor_location(conditional, target, threshold, sigma)


def anchored_spread_cover_probs(pred_margin, home_spread, residual_std, market_home_cover_prob=0.5,
                                key_weights=None, max_margin=DEFAULT_MAX_MARGIN):
    """Market-anchored spread cover/push probabilities.

    ``mu* = solve_spread_location(...)`` reproduces the market at zero edge; the
    model's edge ``pred_margin - (-home_spread)`` is then added to ``mu*``. When
    ``pred_margin == -home_spread`` the ex-push home cover probability equals
    ``market_home_cover_prob`` exactly, so push-aware EV equals ``-vig`` on both
    sides for every line.

    Returns:
        ``{"home_cover", "away_cover", "push"}`` (sums to 1).
    """
    mu_star = solve_spread_location(home_spread, residual_std, market_home_cover_prob,
                                    key_weights, max_margin)
    edge = float(pred_margin) - (-float(home_spread))
    return spread_cover_probs(mu_star + edge, home_spread, residual_std, key_weights=key_weights,
                              max_margin=max_margin)


def solve_total_location(total_line, residual_std, market_over_prob=0.5, integer_weights=None,
                         max_total=DEFAULT_MAX_TOTAL):
    """Normal location whose total PMF has ex-push ``P(over) == market_over_prob``."""
    sigma = _validate_std(residual_std)
    target = float(np.clip(float(market_over_prob), 1e-4, 1.0 - 1e-4))
    support = total_support(max_total)
    w_vec = _weight_vector(support, integer_weights or {}, False)
    line = float(total_line)
    above = support > line + _EPS
    below = support < line - _EPS

    def conditional(mu):
        mass = _discretized_normal(support, mu, sigma) * w_vec
        p_over, p_under = float(mass[above].sum()), float(mass[below].sum())
        denom = p_over + p_under
        if denom <= 0:
            return 0.5
        return p_over / denom

    return _solve_anchor_location(conditional, target, line, sigma)


def anchored_total_probs(pred_total, total_line, residual_std, market_over_prob=0.5,
                         integer_weights=None, max_total=DEFAULT_MAX_TOTAL):
    """Market-anchored over/under/push probabilities (see :func:`anchored_spread_cover_probs`)."""
    mu_star = solve_total_location(total_line, residual_std, market_over_prob, integer_weights,
                                   max_total)
    edge = float(pred_total) - float(total_line)
    return total_probs(mu_star + edge, total_line, residual_std, integer_weights=integer_weights,
                       max_total=max_total)


# ---------------------------------------------------------------------------
# EV and de-vig
# ---------------------------------------------------------------------------
def push_aware_ev(p_win, p_loss, american_odds):
    """Expected profit per 1 unit staked, treating pushes as stake returned.

    ``EV = p_win * (decimal - 1) - p_loss``. When a push is possible pass
    ``p_loss = 1 - p_win - p_push`` so push outcomes contribute $0 net.
    """
    p_win, p_loss = float(p_win), float(p_loss)
    if (
        not math.isfinite(p_win)
        or not math.isfinite(p_loss)
        or p_win < -_EPS
        or p_loss < -_EPS
        or p_win + p_loss > 1.0 + 1e-6
    ):
        raise ValueError(f"Invalid probabilities: p_win={p_win}, p_loss={p_loss}")
    return p_win * (american_to_decimal(american_odds) - 1.0) - p_loss


def _devig_multiplicative(p_a, p_b):
    total = p_a + p_b
    return p_a / total, p_b / total


def _devig_power(p_a, p_b, tol=1e-12, max_iter=200):
    """Find k with p_a**k + p_b**k == 1 (bisection; f is decreasing in k)."""
    def f(k):
        return p_a ** k + p_b ** k - 1.0

    lo, hi = 1e-6, 1.0
    while f(hi) > 0:  # overround -> k > 1; expand until bracketed
        hi *= 2.0
        if hi > 1e6:
            raise ArithmeticError("power devig failed to bracket")
    if f(lo) < 0:
        raise ArithmeticError("power devig failed to bracket")
    for _ in range(max_iter):
        mid = 0.5 * (lo + hi)
        if f(mid) > 0:
            lo = mid
        else:
            hi = mid
        if hi - lo < tol:
            break
    k = 0.5 * (lo + hi)
    a, b = p_a ** k, p_b ** k
    return a / (a + b), b / (a + b)


def devig_two_way(odds_a, odds_b, method="power"):
    """Remove the bookmaker margin from a two-way American-odds market.

    Args:
        odds_a, odds_b: American odds for the two sides.
        method: ``"power"`` (default; shifts more vig onto the longshot, which
            better matches favorite-longshot bias) or ``"multiplicative"``.
            Power falls back to multiplicative if it cannot be solved.

    Returns:
        ``(true_prob_a, true_prob_b)`` summing to 1.
    """
    p_a, p_b = american_to_implied(odds_a), american_to_implied(odds_b)
    method = (method or "power").lower()
    if method in ("multiplicative", "proportional", "basic"):
        return _devig_multiplicative(p_a, p_b)
    if method != "power":
        raise ValueError(f"Unknown devig method: {method!r}")
    try:
        result = _devig_power(p_a, p_b)
        if not all(math.isfinite(x) for x in result):
            raise ArithmeticError("non-finite power devig result")
        return result
    except (ArithmeticError, OverflowError, ValueError, ZeroDivisionError):
        return _devig_multiplicative(p_a, p_b)


# ---------------------------------------------------------------------------
# Key-number hooks
# ---------------------------------------------------------------------------
def classify_key_number_hook(bet_line):
    """Classify a spread from the BETTOR's perspective relative to key numbers.

    Bad side (paying for the hook): laying ``-3.5``/``-7.5`` (must clear the key)
    or taking ``+2.5``/``+6.5`` (lose on the key). Good side: ``-2.5``/``-6.5``
    and ``+3.5``/``+7.5``. Whole-number lines (sitting on the key) are neither.

    Returns:
        ``{"key_number": int | None, "side": "bad" | "good" | None, "severity": float}``
    """
    line = float(bet_line)
    frac = abs(line) - math.floor(abs(line))
    if abs(frac - 0.5) > 1e-6:
        return {"key_number": None, "side": None, "severity": 0.0}
    magnitude = abs(line)
    laying = line < 0
    for key, severity in sorted(KEY_HOOK_SEVERITY.items(), key=lambda kv: -kv[1]):
        if abs(magnitude - (key + 0.5)) < 1e-6:
            # -3.5 (laying through 3) is bad; +3.5 (getting past 3) is good.
            return {"key_number": key, "side": "bad" if laying else "good", "severity": severity}
        if abs(magnitude - (key - 0.5)) < 1e-6:
            # -2.5 (favorite wins on a 3) is good; +2.5 (dog loses on a 3) is bad.
            return {"key_number": key, "side": "good" if laying else "bad", "severity": severity}
    return {"key_number": None, "side": None, "severity": 0.0}


def key_number_hook_penalty(spread_line, side="home", buffer=NFL_KEY_NUMBER_BAD_SIDE_BUFFER):
    """Extra EV the Consensus Gate should require for a spread bet.

    Args:
        spread_line: HOME spread in sportsbook convention (as stored in the DB).
        side: ``"home"`` or ``"away"`` - the side being bet. The bettor's line is
            ``spread_line`` for home and ``-spread_line`` for away.
        buffer: base EV buffer for a primary key (3/7); secondary keys (10/14)
            get half.

    Returns:
        ``buffer * severity`` when on the bad side of a key-number hook, else ``0.0``.
    """
    side = str(side).lower()
    if side not in ("home", "away"):
        raise ValueError(f"side must be 'home' or 'away', got {side!r}")
    bet_line = float(spread_line) if side == "home" else -float(spread_line)
    info = classify_key_number_hook(bet_line)
    return float(buffer) * info["severity"] if info["side"] == "bad" else 0.0


# ---------------------------------------------------------------------------
# Fitting from historical residuals
# ---------------------------------------------------------------------------
def _clean_pairs(actual, predicted, min_games):
    actual = np.asarray(actual, dtype=float)
    predicted = np.asarray(predicted, dtype=float)
    if actual.shape != predicted.shape:
        raise ValueError("actual and predicted must have the same length")
    mask = np.isfinite(actual) & np.isfinite(predicted)
    actual, predicted = np.round(actual[mask]).astype(int), predicted[mask]
    if len(actual) < min_games:
        raise ValueError(f"Need at least {min_games} games to fit, got {len(actual)}")
    return actual, predicted


def _fit_weights_ipf(base, groups, observed, prior, prior_strength, n_iter=200, tol=1e-7):
    """Iterative proportional fitting of per-group multipliers.

    ``base``: (n_games, n_support) Normal bin masses. ``groups``: list of support
    index arrays (one per fitted key). Non-grouped integers keep weight 1.0, which
    anchors the scale. Fitted log-weights are shrunk toward ``prior`` with
    reliability ``obs / (obs + prior_strength)``.
    """
    w = np.ones(base.shape[1])
    for _ in range(n_iter):
        pmf = base * w
        pmf /= pmf.sum(axis=1, keepdims=True)
        expected = pmf.sum(axis=0)
        max_change = 0.0
        for g, idx in enumerate(groups):
            exp_g = expected[idx].sum()
            ratio = (observed[g] + 0.5) / (exp_g + 0.5)
            w[idx] *= ratio
            max_change = max(max_change, abs(math.log(ratio)))
        if max_change < tol:
            break
    fitted = {}
    for g, idx in enumerate(groups):
        reliability = observed[g] / (observed[g] + prior_strength) if prior_strength > 0 else 1.0
        log_w = reliability * math.log(max(w[idx[0]], 1e-6)) + (1 - reliability) * math.log(max(prior[g], 1e-6))
        fitted[g] = math.exp(log_w)
    return fitted


def _avg_log_likelihood(base, w, obs_idx):
    pmf = base * w
    pmf /= pmf.sum(axis=1, keepdims=True)
    probs = pmf[np.arange(len(obs_idx)), obs_idx]
    return float(np.mean(np.log(np.maximum(probs, 1e-300))))


def _fit_discrete(actual, predicted, support, obs_idx, keys, groups, observed, prior,
                  prior_strength, n_rounds, symmetric, tol=1e-4):
    """Alternate ML residual std and IPF key weights until both stabilize."""
    def base_for(sigma):
        return _discretized_normal(support[None, :], predicted[:, None], sigma)

    def weights_vector(fitted):
        return _weight_vector(support, {k: fitted[g] for g, k in enumerate(keys)}, symmetric)

    rmse = float(np.sqrt(np.mean((actual - predicted) ** 2)))
    # A perfect fit has rmse == 0, and minimize_scalar rejects bounds (0, 0).
    sigma_scale = max(rmse, 0.5) if (not math.isfinite(rmse) or rmse <= 1e-6) else rmse
    sigma = sigma_scale
    fitted = {g: float(prior[g]) for g in range(len(keys))}
    for _ in range(max(1, int(n_rounds))):
        w_vec = weights_vector(fitted)
        opt = minimize_scalar(lambda s: -_avg_log_likelihood(base_for(s), w_vec, obs_idx),
                              bounds=(0.5 * sigma_scale, 2.0 * sigma_scale), method="bounded",
                              options={"xatol": 1e-4})
        new_sigma = float(opt.x)
        fitted = _fit_weights_ipf(base_for(new_sigma), groups, observed, prior, prior_strength)
        converged = abs(new_sigma - sigma) < tol
        sigma = new_sigma
        if converged:
            break
    return sigma, fitted, _avg_log_likelihood(base_for(sigma), weights_vector(fitted), obs_idx), \
        _avg_log_likelihood(base_for(sigma_scale), np.ones(len(support)), obs_idx)


def fit_margin_distribution(actual_margins, predicted_margins, max_margin=DEFAULT_MAX_MARGIN,
                            fit_keys=None, prior_weights=None, prior_strength=50.0, n_rounds=10,
                            min_games=50):
    """Fit calibrated residual std + empirical key-number weights from history.

    Alternates (a) maximum-likelihood ``residual_std`` (the scale of the
    underlying Normal) given the weights and (b) iterative proportional fitting
    of symmetric ``|margin|`` multipliers for ``fit_keys`` so the model's
    expected frequency of each key margin matches what actually happened.
    Non-key integers stay at 1.0 and anchor the scale (this keeps ``sigma`` and
    the weights identifiable). Weights are shrunk toward ``prior_weights``
    (default :data:`DEFAULT_KEY_WEIGHTS`) by ``obs / (obs + prior_strength)``.

    Args:
        actual_margins / predicted_margins: home margins (actual vs. model).
        fit_keys: absolute margins to fit; default = keys of ``prior_weights``
            (or :data:`DEFAULT_KEY_WEIGHTS` when the prior is empty).

    Returns a JSON-serializable dict to save alongside the model::

        {"residual_std", "key_weights", "bias", "rmse", "n_games", "max_margin",
         "fit_keys", "avg_log_likelihood", "normal_avg_log_likelihood"}

    Pass ``fit["residual_std"]`` and ``fit["key_weights"]`` to
    :func:`margin_pmf` / :func:`spread_cover_probs`.
    """
    actual, predicted = _clean_pairs(actual_margins, predicted_margins, min_games)
    actual = np.clip(actual, -max_margin, max_margin)
    prior_weights = DEFAULT_KEY_WEIGHTS if prior_weights is None else prior_weights
    prior_clean = {abs(int(float(k))): float(v) for k, v in prior_weights.items()}
    if fit_keys is None:
        fit_keys = prior_clean.keys() or DEFAULT_KEY_WEIGHTS.keys()
    keys = sorted({abs(int(k)) for k in fit_keys if abs(int(k)) <= max_margin})
    if not keys:
        raise ValueError("fit_keys is empty")

    support = margin_support(max_margin)
    groups = [np.array([max_margin]) if k == 0 else np.array([max_margin + k, max_margin - k])
              for k in keys]
    abs_actual = np.abs(actual)
    observed = np.array([np.sum(abs_actual == k) for k in keys], dtype=float)
    prior = np.array([prior_clean.get(k, 1.0) for k in keys])

    resid = actual - predicted
    sigma, fitted, ll, normal_ll = _fit_discrete(
        actual, predicted, support, actual + max_margin, keys, groups, observed, prior,
        prior_strength, n_rounds, symmetric=True)
    return {
        "residual_std": round(sigma, 4),
        "key_weights": {int(k): round(float(fitted[g]), 4) for g, k in enumerate(keys)},
        "bias": round(float(np.mean(resid)), 4),
        "rmse": round(float(np.sqrt(np.mean(resid ** 2))), 4),
        "n_games": int(len(actual)),
        "max_margin": int(max_margin),
        "fit_keys": [int(k) for k in keys],
        "avg_log_likelihood": ll,
        "normal_avg_log_likelihood": normal_ll,
    }


# Commonly cited NFL total "key numbers" (combined scores that land most often).
DEFAULT_TOTAL_FIT_KEYS = (30, 33, 34, 37, 38, 40, 41, 43, 44, 45, 47, 48, 51, 54, 55)


def fit_total_distribution(actual_totals, predicted_totals, max_total=DEFAULT_MAX_TOTAL,
                           fit_keys=DEFAULT_TOTAL_FIT_KEYS, prior_strength=50.0, n_rounds=10,
                           min_games=50):
    """Fit calibrated total residual std + per-integer weights (e.g. 41, 44, 51).

    Same procedure as :func:`fit_margin_distribution` but non-symmetric (keys are
    exact combined scores) with a flat 1.0 prior. Returns
    ``{"residual_std", "integer_weights", "bias", "rmse", "n_games", ...}``;
    pass ``integer_weights`` to :func:`total_probs`.
    """
    actual, predicted = _clean_pairs(actual_totals, predicted_totals, min_games)
    actual = np.clip(actual, 0, max_total)
    keys = sorted({int(k) for k in fit_keys if 0 <= int(k) <= max_total})
    if not keys:
        raise ValueError("fit_keys is empty")
    support = total_support(max_total)
    groups = [np.array([k]) for k in keys]
    observed = np.array([np.sum(actual == k) for k in keys], dtype=float)
    prior = np.ones(len(keys))

    resid = actual - predicted
    sigma, fitted, ll, normal_ll = _fit_discrete(
        actual, predicted, support, actual, keys, groups, observed, prior,
        prior_strength, n_rounds, symmetric=False)
    return {
        "residual_std": round(sigma, 4),
        "integer_weights": {int(k): round(float(fitted[g]), 4) for g, k in enumerate(keys)},
        "bias": round(float(np.mean(resid)), 4),
        "rmse": round(float(np.sqrt(np.mean(resid ** 2))), 4),
        "n_games": int(len(actual)),
        "max_total": int(max_total),
        "fit_keys": [int(k) for k in keys],
        "avg_log_likelihood": ll,
        "normal_avg_log_likelihood": normal_ll,
    }
