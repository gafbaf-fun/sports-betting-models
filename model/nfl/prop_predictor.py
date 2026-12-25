"""
Calibrated NFL player-prop pricing engine (Phase 2, Milestone 2B).

Single source of truth for probability evaluation, fair odds, push-aware EV
and fractional-Kelly sizing across the four distributional families trained
by ``model.nfl.prop_trainer``:

* ``student_t_pos``  — Passing Yards (truncated-at-zero Student-t)
* ``hurdle_gamma``   — Rushing / Receiving Yards (zero hurdle + Gamma)
* ``negbin``         — Receptions / Passing TDs (NegBin, exact Poisson if r=None)
* ``binary_td``      — Anytime TD (Bernoulli; Poisson-implied ladder for 2+/3+)

Guarantees: ``p_over + p_under + p_push == 1`` and strict monotonicity of
``p_over`` in the line (zero quantile crossing across any milestone ladder).

Pricing honesty: unpriced markets (milestones / Anytime TD with no bookmaker
price) are ``FAIR_ODDS_ONLY`` — EV/Kelly are never fabricated from an assumed
-110. Main lines carrying ESPN's estimated -115/-115 are ``ESTIMATED_MAIN_ODDS``;
real bookmaker prices are ``LIVE_BOOK_ODDS``.
"""
from functools import lru_cache
import json
import math
import os
import sys

import numpy as np
import pandas as pd
from scipy import stats as _stats

_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

import config  # noqa: E402
from model.nfl.key_numbers import american_to_decimal, american_to_implied  # noqa: E402

_EPS = 1e-9
MIN_EV_DEFAULT = 0.04

_DISTRIBUTION_ALIASES = {
    "student_t_pos": "student_t_pos",
    "student_t": "student_t_pos",
    "hurdle_gamma": "hurdle_gamma",
    "gamma_hurdle": "hurdle_gamma",
    "negbin": "negbin",
    "negative_binomial": "negbin",
    "poisson": "negbin",
    "binary_td": "binary_td",
    "binary": "binary_td",
    "anytime_td": "binary_td",
}

_BUCKET_ALIASES = {
    "QB": "QB", "RB": "RB", "WR": "WR", "TE": "TE",
    "HB": "RB", "FB": "RB", "TB": "RB",
    "FL": "WR", "SE": "WR", "SLOT": "WR",
}


# ---------------------------------------------------------------------------
# Small numeric helpers
# ---------------------------------------------------------------------------
def _finite_float(value, default=None):
    if value is None:
        return default
    try:
        if isinstance(value, float) and math.isnan(value):
            return default
        out = float(value)
    except (TypeError, ValueError):
        return default
    return out if math.isfinite(out) else default


def _has_id(val):
    """True only for a usable identifier (rejects None/NaN/blank strings)."""
    if val is None:
        return False
    if isinstance(val, str):
        text = val.strip()
        if not text or text.lower() in ("nan", "none", "nat", "<na>", "null"):
            return False
        return True
    try:
        result = pd.isna(val)
    except (TypeError, ValueError):
        return True
    # pd.isna on scalars returns a scalar; guard against array-likes.
    if isinstance(result, (bool, np.bool_)):
        return not bool(result)
    try:
        return not bool(result)
    except (TypeError, ValueError):
        return True


def _power_law_gamma_shape(mu_pos, k_bucket, beta, ref_mu):
    """Mean-dependent Gamma shape: clip(k*(mu/ref)**beta, 0.5, 15.0)."""
    mu = _finite_float(mu_pos, 0.0) or 0.0
    k = _finite_float(k_bucket, 2.0) or 2.0
    b = _finite_float(beta, 0.0) or 0.0
    ref = _finite_float(ref_mu, None)
    if ref is None or ref <= 0 or mu <= 0:
        return float(min(max(k, 0.5), 15.0))
    try:
        shape = float(k) * (float(mu) / float(ref)) ** float(b)
    except (OverflowError, ValueError):
        shape = 15.0 if b > 0 else 0.5
    if not math.isfinite(shape):
        shape = 15.0 if b > 0 and mu > ref else 0.5
    return float(min(max(shape, 0.5), 15.0))


def _gamma_shape_from_bundle(bundle, position_bucket, mu_pos):
    """Resolve power-law Gamma shape from a hurdle bundle (back-compatible)."""
    shapes = (bundle or {}).get("gamma_shapes") or {}
    k_bucket = _bucket_value(shapes, position_bucket)
    if k_bucket is None:
        k_bucket = 2.0
    beta_by = (bundle or {}).get("gamma_shape_beta_by_bucket") or {}
    beta = None
    if isinstance(beta_by, dict) and beta_by:
        beta = _bucket_value(beta_by, position_bucket)
    if beta is None:
        beta = (bundle or {}).get("gamma_shape_beta", 0.0)
    ref_by = (bundle or {}).get("gamma_shape_ref_mu_by_bucket") or {}
    ref_mu = None
    if isinstance(ref_by, dict) and ref_by:
        ref_mu = _bucket_value(ref_by, position_bucket)
    if ref_mu is None:
        ref_mu = (bundle or {}).get("gamma_shape_ref_mu", None)
    return _power_law_gamma_shape(mu_pos, k_bucket, beta, ref_mu)


def _is_integer_line(line):
    return abs(float(line) - round(float(line))) < 1e-9


def _norm_bucket(position_bucket):
    if position_bucket is None:
        return None
    text = str(position_bucket).strip().upper()
    if not text:
        return None
    if text in _BUCKET_ALIASES:
        return _BUCKET_ALIASES[text]
    for prefix in ("QB", "RB", "WR", "TE"):
        if text.startswith(prefix):
            return prefix
    if text[:2] in ("HB", "FB", "TB"):
        return "RB"
    return text


def decimal_to_american(dec):
    """Decimal odds (>1) -> American odds float, or None when invalid."""
    dec = _finite_float(dec)
    if dec is None or dec <= 1.0:
        return None
    if dec >= 2.0:
        return float((dec - 1.0) * 100.0)
    return float(-100.0 / (dec - 1.0))


def prob_to_american(p):
    """Probability -> fair American odds (break-even price). None if unusable."""
    if p is None:
        return None
    p = _finite_float(p)
    if p is None or not math.isfinite(p) or p <= 0.0 or p >= 1.0:
        return None
    return decimal_to_american(1.0 / p)


def min_profitable_american(p_win, min_ev=MIN_EV_DEFAULT, p_push=0.0):
    """Minimum American odds at which EV >= ``min_ev`` (exact, push-aware).

    EV(dec) = p_win*(dec-1) - p_loss with p_loss = 1 - p_win - p_push, so the
    break-even-plus-margin decimal is ``1 + (min_ev + p_loss) / p_win``.
    """
    p_win = _finite_float(p_win)
    p_push = _finite_float(p_push, 0.0) or 0.0
    min_ev = _finite_float(min_ev, MIN_EV_DEFAULT)
    if p_win is None or p_win <= 0:
        return None
    p_loss = max(0.0, 1.0 - p_win - p_push)
    dec_req = 1.0 + (min_ev + p_loss) / p_win
    return decimal_to_american(dec_req)


def _finalize(p_over, p_under, p_push, mean, median, std):
    """Clip into [0,1] and renormalize so the three masses sum to exactly 1."""
    po = float(min(max(p_over, 0.0), 1.0))
    pu = float(min(max(p_under, 0.0), 1.0))
    pp = float(min(max(p_push, 0.0), 1.0))
    total = po + pu + pp
    if total <= 0:
        po, pu, pp = 0.0, 1.0, 0.0
        total = 1.0
    po, pu, pp = po / total, pu / total, pp / total
    # Absorb the last rounding residue into p_under so sum == 1 within 1e-12.
    pu = float(min(max(1.0 - po - pp, 0.0), 1.0))
    return {
        "p_over": po,
        "p_under": pu,
        "p_push": pp,
        "proj_mean": _finite_float(mean),
        "proj_median": _finite_float(median),
        "proj_std": _finite_float(std),
    }


# ---------------------------------------------------------------------------
# Per-family probability evaluation
# ---------------------------------------------------------------------------
@lru_cache(maxsize=8192)
def _student_t_pos_moments(mu, sigma, df):
    """Mean/std of Student-t(mu, sigma, df) truncated to [0, inf), plus median."""
    mu = float(mu)
    sigma = float(sigma)
    df = float(df)
    a = -mu / sigma
    fa = float(_stats.t.cdf(a, df))
    surv = max(1.0 - fa, 1e-12)
    # Median of the truncated law.
    q = fa + 0.5 * surv
    median = mu + sigma * float(_stats.t.ppf(q, df))
    median = max(median, 0.0)
    # Mean/variance by trapezoid quadrature in standardized space (cached).
    try:
        z_hi = float(_stats.t.ppf(1.0 - 1e-10, df))
    except Exception:
        z_hi = a + 40.0
    z_hi = max(z_hi, a + 12.0)
    grid = np.linspace(a, z_hi, 4001)
    pdf = _stats.t.pdf(grid, df)
    w_total = float(np.trapezoid(pdf, grid))
    if w_total <= 0 or not math.isfinite(w_total):
        return float(max(mu, 0.0)), float(sigma), float(median)
    ez = float(np.trapezoid(grid * pdf, grid) / w_total)
    ez2 = float(np.trapezoid((grid ** 2) * pdf, grid) / w_total)
    mean = mu + sigma * ez
    var = max(sigma ** 2 * (ez2 - ez ** 2), 0.0)
    return float(max(mean, 0.0)), float(math.sqrt(var)), float(median)


def _student_t_pos_probs(spec, line):
    mu = max(_finite_float(spec.get("mu"), 0.0) or 0.0, 0.0)
    sigma = _finite_float(spec.get("sigma"), 50.0) or 50.0
    sigma = max(sigma, 1e-6)
    df = _finite_float(spec.get("df"), 8.0) or 8.0
    df = min(max(df, 1.5), 1e4)
    fa = float(_stats.t.cdf(-mu / sigma, df))
    denom = max(1.0 - fa, 1e-12)

    def cdf(x):
        if x <= 0:
            return 0.0
        return min(max((float(_stats.t.cdf((x - mu) / sigma, df)) - fa) / denom, 0.0), 1.0)

    line = float(line)
    if _is_integer_line(line) and line >= 1:
        p_over = 1.0 - cdf(line + 0.5)
        p_under = cdf(line - 0.5)
        p_push = max(0.0, 1.0 - p_over - p_under)
    elif _is_integer_line(line) and line == 0:
        p_over = 1.0 - cdf(0.5)
        p_under = 0.0
        p_push = max(0.0, 1.0 - p_over - p_under)
    else:  # half-integer (incl. "X+" stored as X - 0.5) or negative: no push
        p_over = 1.0 - cdf(line)
        p_under = cdf(line)
        p_push = 0.0
    mean, std, median = _student_t_pos_moments(round(mu, 6), round(sigma, 6), round(df, 6))
    return _finalize(p_over, p_under, p_push, mean, median, std)


def _hurdle_gamma_probs(spec, line):
    p_pos = _finite_float(spec.get("p_pos"), 0.5)
    p_pos = min(max(p_pos if p_pos is not None else 0.5, 0.0), 1.0)
    mu_pos = max(_finite_float(spec.get("mu_pos"), 0.0) or 0.0, 0.0)
    shape_k = _finite_float(spec.get("shape_k"), 2.0) or 2.0
    shape_k = max(shape_k, 1e-6)
    scale = mu_pos / shape_k if mu_pos > 0 else 1.0

    def sf_pos(x):
        return float(_stats.gamma.sf(x, shape_k, scale=scale)) if x > 0 else 1.0

    def cdf_pos(x):
        return float(_stats.gamma.cdf(x, shape_k, scale=scale)) if x > 0 else 0.0

    line = float(line)
    if line < 0:
        p_over, p_under, p_push = 1.0, 0.0, 0.0
    elif line == 0.0:
        p_over = p_pos
        p_under = 0.0
        p_push = 1.0 - p_pos
    elif _is_integer_line(line) and line >= 1:
        p_over = p_pos * sf_pos(line + 0.5)
        p_under = (1.0 - p_pos) + p_pos * cdf_pos(line - 0.5)
        p_push = max(0.0, 1.0 - p_over - p_under)
    else:
        p_over = p_pos * sf_pos(line)
        p_under = (1.0 - p_pos) + p_pos * cdf_pos(line)
        p_push = 0.0
    # Moments: Y = 0 w.p. 1-p_pos, else Gamma(k, scale).
    mean = p_pos * mu_pos
    ey2 = p_pos * shape_k * (shape_k + 1.0) * scale ** 2 if mu_pos > 0 else 0.0
    var = max(ey2 - mean ** 2, 0.0)
    if p_pos <= 0:
        median = 0.0
    elif (1.0 - p_pos) >= 0.5:
        median = 0.0
    else:
        q = (0.5 - (1.0 - p_pos)) / p_pos
        median = float(_stats.gamma.ppf(min(q, 1.0 - 1e-12), shape_k, scale=scale))
    return _finalize(p_over, p_under, p_push, mean, median, math.sqrt(var))


def _negbin_probs(spec, line):
    mu = max(_finite_float(spec.get("mu"), 0.0) or 0.0, 1e-9)
    r = spec.get("r", None)
    r = _finite_float(r) if r is not None else None
    if r is not None and r <= 0:
        r = None
    if r is None:
        dist = _stats.poisson(mu)
        mean, std = mu, math.sqrt(mu)
    else:
        p_param = r / (r + mu)
        dist = _stats.nbinom(r, p_param)
        mean = mu
        std = math.sqrt(mu + mu * mu / r)
    line = float(line)
    if _is_integer_line(line):
        k = int(round(line))
        if k < 0:
            p_over, p_push, p_under = 1.0, 0.0, 0.0
        else:
            p_over = float(dist.sf(k))
            p_push = float(dist.pmf(k))
            p_under = float(dist.cdf(k - 1)) if k >= 1 else 0.0
    else:
        k = int(math.floor(line))
        if k < 0:
            p_over, p_push, p_under = 1.0, 0.0, 0.0
        else:
            p_over = float(dist.sf(k))
            p_push = 0.0
            p_under = float(dist.cdf(k))
    median = float(dist.ppf(0.5))
    return _finalize(p_over, p_under, p_push, mean, median, std)


def _binary_td_probs(spec, line):
    p = _finite_float(spec.get("p_anytime"), 0.0) or 0.0
    p = min(max(p, 0.0), 1.0)
    # Poisson-implied count rate consistent with P(Y >= 1) = p.
    lam = -math.log(max(1.0 - p, 1e-12)) if p > 0 else 0.0
    dist = _stats.poisson(lam) if lam > 0 else None
    line = float(line)
    if line < 0:
        p_over, p_push, p_under = 1.0, 0.0, 0.0
    elif line == 0.0:
        p_over, p_push, p_under = p, 1.0 - p, 0.0
    elif line < 1.0:  # 0.5 main Anytime TD line (any sub-1 threshold)
        p_over, p_push, p_under = p, 0.0, 1.0 - p
    elif dist is None:
        p_over, p_push, p_under = 0.0, 0.0, 1.0
    elif _is_integer_line(line):
        k = int(round(line))
        p_over = float(dist.sf(k))
        p_push = float(dist.pmf(k))
        p_under = float(dist.cdf(k - 1)) if k >= 1 else 0.0
    else:
        k = int(math.floor(line))
        p_over = float(dist.sf(k))
        p_push = 0.0
        p_under = float(dist.cdf(k))
    # Bernoulli moments for the y_anytime_td target: E[Y] = p (not the
    # Poisson-implied count rate lam, which is used only for 2+/3+ ladders).
    median = 1.0 if p >= 0.5 else 0.0
    return _finalize(p_over, p_under, p_push, p, median, math.sqrt(max(p * (1.0 - p), 0.0)))


def distribution_probs(dist_spec, line):
    """Evaluate over/under/push probabilities for one distributional spec.

    ``dist_spec`` keys by family:
      student_t_pos: {mu, sigma, df}
      hurdle_gamma:  {p_pos, mu_pos, shape_k}
      negbin:        {mu, r}        (r=None -> exact Poisson)
      binary_td:     {p_anytime}

    Returns {p_over, p_under, p_push, proj_mean, proj_median, proj_std} with
    p_over+p_under+p_push == 1 (within 1e-9) and p_over strictly decreasing
    in ``line``.
    """
    if dist_spec is None:
        return {"p_over": None, "p_under": None, "p_push": None,
                "proj_mean": None, "proj_median": None, "proj_std": None}
    family = str(dist_spec.get("distribution", "")).strip().lower()
    family = _DISTRIBUTION_ALIASES.get(family, family)
    line_f = _finite_float(line)
    if line_f is None:
        return {"p_over": None, "p_under": None, "p_push": None,
                "proj_mean": None, "proj_median": None, "proj_std": None}
    if family == "student_t_pos":
        return _student_t_pos_probs(dist_spec, line_f)
    if family == "hurdle_gamma":
        return _hurdle_gamma_probs(dist_spec, line_f)
    if family == "negbin":
        return _negbin_probs(dist_spec, line_f)
    if family == "binary_td":
        return _binary_td_probs(dist_spec, line_f)
    raise ValueError(f"Unknown distribution family: {dist_spec.get('distribution')!r}")


# ---------------------------------------------------------------------------
# Pricing: fair odds, EV, Kelly
# ---------------------------------------------------------------------------
def _valid_price(value):
    price = _finite_float(value)
    if price is None or abs(price) < 100:
        return None
    return float(price)


def price_prop_line(dist_spec, line, over_price=None, under_price=None,
                    over_only=False, odds_estimated=False, kelly_fraction=0.25,
                    max_stake_frac=0.03, min_ev=MIN_EV_DEFAULT):
    """Price one prop line against (possibly absent) bookmaker prices.

    Honest modes:
      * both prices None -> ``FAIR_ODDS_ONLY`` (evs None, no recommendation,
        kelly 0; fair + minimum-profitable odds still surfaced);
      * prices present + ``odds_estimated`` -> ``ESTIMATED_MAIN_ODDS``;
      * prices present + real book -> ``LIVE_BOOK_ODDS``.
    """
    probs = distribution_probs(dist_spec, line)
    p_over, p_under, p_push = probs["p_over"], probs["p_under"], probs["p_push"]
    over_price = _valid_price(over_price)
    under_price = _valid_price(under_price)
    over_only = bool(over_only)

    fair_over = None
    fair_under = None
    if p_over is not None and p_over > 0 and p_under is not None:
        fair_over = decimal_to_american(1.0 + p_under / p_over)
    if p_under is not None and p_under > 0 and p_over is not None:
        fair_under = decimal_to_american(1.0 + p_over / p_under)
    min_over = min_profitable_american(p_over, min_ev=min_ev, p_push=p_push or 0.0) \
        if p_over is not None else None
    min_under = min_profitable_american(p_under, min_ev=min_ev, p_push=p_push or 0.0) \
        if p_under is not None else None

    # over_only with no over price is unpriced for the tradable side, even
    # if an under price happens to be present in the raw feed row.
    over_only_unpriced = bool(over_only and over_price is None)
    if over_only_unpriced or (over_price is None and under_price is None):
        pricing_mode = "FAIR_ODDS_ONLY"
    elif odds_estimated:
        pricing_mode = "ESTIMATED_MAIN_ODDS"
    else:
        pricing_mode = "LIVE_BOOK_ODDS"

    def _ev(price, p_win, p_loss):
        if price is None or p_win is None or p_loss is None:
            return None
        return float(p_win * (american_to_decimal(price) - 1.0) - p_loss)

    if over_only_unpriced:
        ev_over = None
        ev_under = None
    else:
        ev_over = _ev(over_price, p_over, p_under)
        ev_under = None
        if under_price is not None and not over_only:
            ev_under = _ev(under_price, p_under, p_over)

    best_side, best_ev, kelly = None, None, 0.0
    if pricing_mode != "FAIR_ODDS_ONLY":
        candidates = []
        if ev_over is not None:
            candidates.append(("over", ev_over, over_price, p_over, p_under))
        if ev_under is not None:
            candidates.append(("under", ev_under, under_price, p_under, p_over))
        if candidates:
            side, ev, price, p_win, p_loss = max(candidates, key=lambda c: c[1])
            best_ev = float(ev)
            if ev > 0:
                best_side = side
                b = american_to_decimal(price) - 1.0
                if b > 0:
                    denom = b * (p_win + p_loss)
                    full_kelly = max(0.0, (p_win * b - p_loss) / denom) if denom > 0 else 0.0
                    kelly = float(min(max(kelly_fraction * full_kelly, 0.0), max_stake_frac))

    return {
        "line": _finite_float(line),
        "p_over": p_over,
        "p_under": p_under,
        "p_push": p_push,
        "proj_mean": probs["proj_mean"],
        "proj_median": probs["proj_median"],
        "proj_std": probs["proj_std"],
        "fair_over_odds": fair_over,
        "fair_under_odds": fair_under,
        "min_profitable_over_odds": min_over,
        "min_profitable_under_odds": min_under,
        "over_price": over_price,
        "under_price": under_price,
        "over_implied_prob": float(american_to_implied(over_price)) if over_price is not None else None,
        "under_implied_prob": float(american_to_implied(under_price)) if under_price is not None else None,
        "over_ev": ev_over,
        "under_ev": ev_under,
        "best_side": best_side,
        "best_ev": best_ev,
        "kelly_stake_frac": float(kelly),
        "pricing_mode": pricing_mode,
        "odds_estimated": bool(odds_estimated),
        "over_only": over_only,
    }


# ---------------------------------------------------------------------------
# Bundle -> dist_spec (shared by production serving and backtests)
# ---------------------------------------------------------------------------
def _design_row(features, columns):
    values = []
    for col in columns:
        value = features.get(col, 0.0) if isinstance(features, dict) else 0.0
        value = _finite_float(value, 0.0)
        values.append(0.0 if value is None else float(value))
    return np.asarray(values, dtype=float).reshape(1, -1)


def _apply_platt(calibrator, probs):
    probs = np.asarray(probs, dtype=float)
    clipped = np.clip(probs, 1e-4, 1.0 - 1e-4)
    if calibrator is None:
        return clipped
    logits = np.log(clipped / (1.0 - clipped)).reshape(-1, 1)
    out = np.asarray(calibrator.predict_proba(logits), dtype=float)
    classes = [int(c) if float(c) in (0.0, 1.0) else c for c in list(calibrator.classes_)]
    if 1 in classes:
        return out[:, classes.index(1)]
    fill = 1.0 if classes and classes[0] == 1 else 0.0
    return np.full(len(probs), fill, dtype=float)


def _model_predict(model, x):
    return np.asarray(model.predict(x), dtype=float)


def _model_proba(model, x):
    proba = np.asarray(model.predict_proba(x), dtype=float)
    classes = [int(c) if float(c) in (0.0, 1.0) else c for c in list(model.classes_)]
    if 1 in classes:
        return proba[:, classes.index(1)]
    fill = 1.0 if classes and classes[0] == 1 else 0.0
    return np.full(len(x), fill, dtype=float)


def _bucket_value(mapping, position_bucket):
    if not isinstance(mapping, dict) or not mapping:
        return None
    bucket = _norm_bucket(position_bucket)
    if bucket is not None and bucket in mapping:
        return mapping[bucket]
    for key in ("global", "GLOBAL", "__global__"):
        if key in mapping:
            return mapping[key]
    if bucket is not None:
        for key, value in mapping.items():
            if str(key).upper() == bucket:
                return value
    return None


def dist_spec_from_bundle(bundle, features, position_bucket=None):
    """Build a dist_spec dict from a trained prop bundle + one feature row."""
    if bundle is None:
        return None
    features = features or {}
    columns = bundle.get("feature_columns") or []
    x = _design_row(features, columns)
    family = str(bundle.get("distribution", "")).lower()

    if family == "student_t_pos":
        w = np.asarray(bundle.get("weights", [0.5, 0.5]), dtype=float)
        parts = np.array([
            float(_model_predict(bundle["ridge"], x)[0]),
            float(_model_predict(bundle["hgb"], x)[0]),
        ], dtype=float)
        mu = float(np.dot(w, parts))
        sp = bundle.get("scale_params") or {}
        std8 = _finite_float(features.get("passing_yards_std8"), 0.0) or 0.0
        sigma = float(sp.get("a", 50.0)) + float(sp.get("b", 0.0)) * mu + float(sp.get("c", 0.0)) * std8
        sigma *= float(_finite_float(bundle.get("scale_mult"), 1.0) or 1.0)
        sigma = float(np.clip(sigma, 25.0, 120.0))
        return {
            "distribution": "student_t_pos",
            "mu": max(mu, 0.0),
            "sigma": sigma,
            "df": float(bundle.get("df", 8.0)),
        }

    if family == "hurdle_gamma":
        wp = np.asarray(bundle.get("p_pos_weights", [0.5, 0.5]), dtype=float)
        p_parts = np.array([
            float(_model_proba(bundle["p_pos_lr"], x)[0]),
            float(_model_proba(bundle["p_pos_hgb"], x)[0]),
        ], dtype=float)
        p_raw = float(np.dot(wp, p_parts))
        p_pos = float(_apply_platt(bundle.get("p_pos_calibrator"), np.array([p_raw]))[0])
        p_pos = float(np.clip(p_pos, 0.02, 0.995))
        wm = np.asarray(bundle.get("mu_pos_weights", [0.5, 0.5]), dtype=float)
        log_pred = float(_model_predict(bundle["mu_pos_ridge_log"], x)[0])
        ridge_bt = max(1.0, math.exp(min(max(log_pred, -10.0), 20.0)) * float(bundle.get("smearing", 1.0)) - 1.0)
        hgb_pred = float(_model_predict(bundle["mu_pos_hgb"], x)[0])
        mu_pos = float(np.dot(wm, np.array([ridge_bt, hgb_pred], dtype=float)))
        mu_pos *= float(bundle.get("mean_recon_scalar", 1.0))
        mu_pos = max(mu_pos, 0.05)
        shape_k = _gamma_shape_from_bundle(bundle, position_bucket, mu_pos)
        return {
            "distribution": "hurdle_gamma",
            "p_pos": p_pos,
            "mu_pos": mu_pos,
            "shape_k": float(shape_k),
        }

    if family == "negbin":
        w = np.asarray(bundle.get("weights", [0.5, 0.5]), dtype=float)
        parts = np.array([
            float(_model_predict(bundle["poisson"], x)[0]),
            float(_model_predict(bundle["hgb"], x)[0]),
        ], dtype=float)
        mu = max(float(np.dot(w, parts)), 0.02)
        r = _bucket_value(bundle.get("r_by_bucket") or {}, position_bucket)
        if r is None:
            r = bundle.get("r_global")
        return {
            "distribution": "negbin",
            "mu": mu,
            "r": (None if r is None else float(r)),
        }

    if family == "binary_td":
        w = np.asarray(bundle.get("weights", [1.0 / 3.0] * 3), dtype=float)
        p_lr = float(_model_proba(bundle["lr"], x)[0])
        p_hgb = float(_model_proba(bundle["hgb"], x)[0])
        mu_count = max(float(_model_predict(bundle["poisson_count"], x)[0]), 0.0)
        p_pois = 1.0 - math.exp(-mu_count)
        parts = np.array([p_lr, p_hgb, p_pois], dtype=float)
        p_raw = float(np.dot(w, parts))
        p_cal = float(_apply_platt(bundle.get("calibrator"), np.array([p_raw]))[0])
        return {
            "distribution": "binary_td",
            "p_anytime": float(np.clip(p_cal, 0.005, 0.95)),
        }

    raise ValueError(f"Unknown bundle distribution: {family!r}")


# ---------------------------------------------------------------------------
# Predictor: loads artifacts, featurizes slates, prices every row
# ---------------------------------------------------------------------------
def _resolve_model_file(model_dir=None):
    candidates = []
    if model_dir:
        candidates.append(os.path.join(str(model_dir), "prop_models.joblib"))
        candidates.append(os.path.join(str(model_dir), "props", "prop_models.joblib"))
    candidates.append(os.path.join(config.NFL_MODEL_DIR, "props", "prop_models.joblib"))
    candidates.append(os.path.join(config.NFL_MODEL_DIR, "prop_models.joblib"))
    for path in candidates:
        if os.path.exists(path):
            return path
    return candidates[0] if candidates else os.path.join(config.NFL_MODEL_DIR, "props", "prop_models.joblib")


def _load_backtest_verdicts(model_dir=None):
    roots = []
    if model_dir:
        roots.append(str(model_dir))
        roots.append(os.path.join(str(model_dir), "props"))
    roots.append(config.NFL_MODEL_DIR)
    for root in roots:
        path = os.path.join(root, "prop_backtest_summary.json")
        if os.path.exists(path):
            try:
                with open(path, "r", encoding="utf-8") as handle:
                    payload = json.load(handle)
            except Exception:
                continue
            verdicts = {}
            props = payload.get("props") if isinstance(payload, dict) else None
            if isinstance(props, dict):
                for prop_type, block in props.items():
                    if isinstance(block, dict) and block.get("verdict"):
                        verdicts[str(prop_type)] = str(block["verdict"])
            if not verdicts and isinstance(payload.get("verdicts"), dict):
                verdicts = {str(k): str(v) for k, v in payload["verdicts"].items()}
            if verdicts:
                return verdicts
    return {}


class NFLPropPredictor:
    """Loads trained prop bundles and prices live/historical prop slates."""

    def __init__(self, bundles=None, metadata=None, model_dir=None):
        self.bundles = bundles or {}
        self.metadata = metadata or {}
        self.model_dir = model_dir
        self.is_trained = bool(self.bundles)

    @classmethod
    def load(cls, model_dir=None, *, fingerprint=False):
        import joblib

        path = _resolve_model_file(model_dir)
        if not os.path.exists(path):
            raise FileNotFoundError(
                f"NFL prop models not found at {path}. Train with model.nfl.prop_trainer --train."
            )
        if fingerprint:
            import hashlib
            import io
            with open(path, "rb") as handle:
                artifact = handle.read()
            state = joblib.load(io.BytesIO(artifact))
        else:
            state = joblib.load(path)
        if isinstance(state, dict) and "bundles" in state:
            bundles = state.get("bundles") or {}
            metadata = state.get("metadata") or {}
        elif isinstance(state, dict):
            bundles, metadata = state, {}
        else:
            raise ValueError("Unrecognized prop_models.joblib artifact")
        predictor = cls(bundles=bundles, metadata=metadata, model_dir=os.path.dirname(path))
        if fingerprint:
            predictor.artifact_hash = hashlib.sha256(artifact).hexdigest()
        predictor.model_path = path
        return predictor

    def predict_dist_spec(self, prop_type, features, position_bucket=None):
        bundle = self.bundles.get(prop_type)
        if bundle is None:
            return None
        return dist_spec_from_bundle(bundle, features, position_bucket=position_bucket)

    def price_rows(self, props_df, **kwargs):
        return predict_nfl_props(props_df, predictor=self, **kwargs)


def _truthy(value):
    if value is None:
        return False
    if isinstance(value, str):
        return value.strip().lower() in ("true", "1", "yes", "y", "t")
    try:
        return bool(value)
    except (TypeError, ValueError):
        return False


def _norm_team_simple(value):
    if not _has_id(value):
        return None
    text = str(value).strip().upper()
    # Reuse canonical NFL normalization when available (lazy, no cycle at import).
    try:
        from model.nfl.prop_feature_store import _norm_team as _canon_norm_team

        return _canon_norm_team(text)
    except Exception:
        return text


_ELIG_BY_PROP = {
    "Passing Yards": "elig_passing",
    "Passing TDs": "elig_passing",
    "Rushing Yards": "elig_rushing",
    "Receiving Yards": "elig_receiving",
    "Receptions": "elig_receiving",
    "Anytime TD": "elig_anytime_td",
}


def _in_training_population_row(rec):
    """population_mask-equivalent boolean for one featurized row dict."""
    prop_type = str(rec.get("prop_type") or "")
    elig_col = _ELIG_BY_PROP.get(prop_type)
    if elig_col is not None and elig_col in rec:
        elig_val = _finite_float(rec.get(elig_col))
        mask = bool(elig_val is not None and elig_val == 1.0)
    else:
        # Mirror population_mask: missing elig column -> eligible.
        mask = True
    if prop_type in ("Passing Yards", "Passing TDs"):
        starting = _finite_float(rec.get("is_starting_qb"), 0.0) or 0.0
        mask = bool(mask and starting == 1.0)
    return bool(mask)


def predict_nfl_props(props_df, game_meta_by_id=None, injuries_by_team=None,
                      weather_by_game=None, db_path=None, model_dir=None,
                      feature_engine=None, predictor=None,
                      allow_informational_stakes=False, capture_receptions=False):
    """Featurize + price a prop slate. Returns an enriched DataFrame.

    Adds projection mean/median/std, p_over/p_under/p_push, fair odds,
    minimum-profitable odds, implied probabilities, EVs, best side/EV,
    fractional-Kelly stake, pricing_mode and model_status (backtest verdict
    per prop type when ``prop_backtest_summary.json`` is present), plus
    ``in_training_population`` and ``prior_games``.

    Safe gating (default): display fields (projections, probabilities,
    fair/min-profitable odds, EVs, best_ev) stay populated, but
    ``kelly_stake_frac`` is zeroed and ``best_side`` is None unless the row
    is ``LIVE_BOOK_ODDS``, the prop is ``GO-LIVE``, the player is in the
    training population and ``prior_games > 0``.  Pass
    ``allow_informational_stakes=True`` to keep the raw mathematical
    side/Kelly for informational display.
    """
    from model.nfl.prop_feature_store import NFLPropFeatureEngine as _Engine  # lazy import

    if predictor is None:
        predictor = (NFLPropPredictor.load(model_dir=model_dir, fingerprint=True)
                     if capture_receptions else NFLPropPredictor.load(model_dir=model_dir))
    if props_df is None:
        props_df = pd.DataFrame()
    if not isinstance(props_df, pd.DataFrame):
        props_df = pd.DataFrame(list(props_df))

    if feature_engine is None:
        feature_engine = _Engine()
        feature_engine.fit_from_db(db_path=db_path)

    featurized = feature_engine.build_slate_prop_features(
        props_df,
        game_meta_by_id=game_meta_by_id,
        injuries_by_team=injuries_by_team,
        weather_by_game=weather_by_game,
    )
    if featurized is None or len(featurized) == 0:
        _empty = featurized.copy() if featurized is not None else props_df.copy()
        if "in_training_population" not in _empty.columns:
            _empty["in_training_population"] = pd.Series(dtype=bool)
        if "prior_games" not in _empty.columns:
            _empty["prior_games"] = pd.Series(dtype=float)
        return _empty

    # Live starting-QB fix: Passing props for a game whose meta omitted the
    # player's own-team QB id must score as starting QBs, not backups.
    # QB ids are checked on the featurized row, the caller meta dict, and
    # the feature engine's stored games (_games_by_id, then _games_by_key).
    meta_by_id = game_meta_by_id if isinstance(game_meta_by_id, dict) else {}
    if "is_starting_qb" in featurized.columns:
        stored_games = getattr(feature_engine, "_games_by_id", None)
        if not isinstance(stored_games, dict):
            stored_games = {}
        stored_by_key = getattr(feature_engine, "_games_by_key", None)
        if not isinstance(stored_by_key, dict):
            stored_by_key = {}
        fix_idx = []
        for idx, row in featurized.iterrows():
            if str(row.get("prop_type", "")) not in ("Passing Yards", "Passing TDs"):
                continue
            row_dict = row.to_dict() if hasattr(row, "to_dict") else dict(row)
            meta = {}
            if meta_by_id:
                _season = _finite_float(row_dict.get("season"))
                _week = _finite_float(row_dict.get("week"))
                _home = _norm_team_simple(row_dict.get("home_team"))
                _away = _norm_team_simple(row_dict.get("away_team"))
                _cands = [row_dict.get("game_id"),
                          str(row_dict.get("game_id")) if row_dict.get("game_id") is not None else None,
                          row_dict.get("espn_event_id"), row_dict.get("event_id")]
                if _season is not None and _week is not None and _home and _away:
                    _cands.append((int(_season), int(_week), _home, _away))
                    _cands.append((int(_season), int(_week), _away, _home))
                for cand in _cands:
                    if cand is not None and cand in meta_by_id and isinstance(meta_by_id[cand], dict):
                        meta = meta_by_id[cand]
                        break
            stored = {}
            if stored_games:
                for _cand in (row_dict.get("game_id"),
                              str(row_dict.get("game_id")) if row_dict.get("game_id") is not None else None,
                              row_dict.get("espn_event_id"), row_dict.get("event_id"), meta.get("game_id")):
                    if _cand is not None and _cand in stored_games and isinstance(stored_games[_cand], dict):
                        stored = stored_games[_cand]
                        break
            if not stored and stored_by_key:
                # Same fallback as NFLPropFeatureEngine._merge_game.
                def _given(key):
                    value = row_dict.get(key)
                    return value if _has_id(value) else meta.get(key)

                _season = _finite_float(_given("season"))
                _week = _finite_float(_given("week"))
                _home = _norm_team_simple(_given("home_team")) or _norm_team_simple(meta.get("home"))
                _away = _norm_team_simple(_given("away_team")) or _norm_team_simple(meta.get("away"))
                if not (_home and _away):
                    _home = _norm_team_simple(row_dict.get("team"))
                    _away = _norm_team_simple(row_dict.get("opponent"))
                if _season is not None and _week is not None and _home and _away:
                    stored = (stored_by_key.get((int(_season), int(_week), _home, _away))
                              or stored_by_key.get((int(_season), int(_week), _away, _home)) or {})
            sources = [row_dict, meta, stored]

            def _first(key):
                for _src in sources:
                    if isinstance(_src, dict) and key in _src and _has_id(_src.get(key)):
                        return _src.get(key)
                return None

            home_team = _norm_team_simple(_first("home_team"))
            away_team = _norm_team_simple(_first("away_team"))
            player_team = _norm_team_simple(row_dict.get("team"))
            if player_team is not None and home_team is not None and player_team == home_team:
                own_qb_present = any(_has_id(_src.get("home_qb_id")) for _src in sources if isinstance(_src, dict))
            elif player_team is not None and away_team is not None and player_team == away_team:
                own_qb_present = any(_has_id(_src.get("away_qb_id")) for _src in sources if isinstance(_src, dict))
            else:
                own_qb_present = any(
                    _has_id(_src.get("home_qb_id")) or _has_id(_src.get("away_qb_id"))
                    for _src in sources if isinstance(_src, dict)
                )
            if not own_qb_present:
                fix_idx.append(idx)
        if fix_idx:
            featurized.loc[fix_idx, "is_starting_qb"] = 1.0
            if "elig_passing" in featurized.columns:
                featurized.loc[fix_idx, "elig_passing"] = 1

    verdicts = _load_backtest_verdicts(
        model_dir=model_dir or getattr(predictor, "model_dir", None)
    )
    out = featurized.copy()
    added = {
        "proj_mean": [], "proj_median": [], "proj_std": [],
        "p_over": [], "p_under": [], "p_push": [],
        "fair_over_odds": [], "fair_under_odds": [],
        "min_profitable_over_odds": [], "min_profitable_under_odds": [],
        "over_implied_prob": [], "under_implied_prob": [],
        "over_ev": [], "under_ev": [], "best_side": [], "best_ev": [],
        "kelly_stake_frac": [], "pricing_mode": [], "model_status": [],
    }
    nan = float("nan")
    in_training_population_list = []
    prior_games_list = []
    reception_specs = []
    for _idx, row in out.iterrows():
        rec = row.to_dict()
        prop_type = str(rec.get("prop_type") or "")
        _in_pop = _in_training_population_row(rec)
        _prior = _finite_float(rec.get("prior_games"), 0.0)
        _prior = 0.0 if _prior is None else float(_prior)
        if capture_receptions:
            reception_specs.append(None)
        in_training_population_list.append(bool(_in_pop))
        prior_games_list.append(_prior)
        bundle = predictor.bundles.get(prop_type) if predictor is not None else None
        if bundle is None:
            for key in added:
                if key == "kelly_stake_frac":
                    added[key].append(0.0)
                elif key in ("best_side", "pricing_mode", "model_status"):
                    added[key].append(None if key != "model_status" else "UNAVAILABLE")
                else:
                    added[key].append(nan)
            continue
        bucket = rec.get("position_bucket") or rec.get("position")
        try:
            spec = dist_spec_from_bundle(bundle, rec, position_bucket=bucket)
            if capture_receptions and prop_type == "Receptions":
                reception_specs[-1] = spec
        except Exception:
            spec = None
        if spec is None:
            for key in added:
                if key == "kelly_stake_frac":
                    added[key].append(0.0)
                elif key in ("best_side", "pricing_mode", "model_status"):
                    added[key].append(None if key != "model_status" else "UNAVAILABLE")
                else:
                    added[key].append(nan)
            continue
        line = _finite_float(rec.get("line"))
        priced = price_prop_line(
            spec, line,
            over_price=_valid_price(rec.get("over_price")),
            under_price=_valid_price(rec.get("under_price")),
            over_only=_truthy(rec.get("over_only")),
            odds_estimated=_truthy(rec.get("odds_estimated")),
        ) if line is not None else None
        if priced is None:
            for key in added:
                if key == "kelly_stake_frac":
                    added[key].append(0.0)
                elif key in ("best_side", "pricing_mode", "model_status"):
                    added[key].append(None if key != "model_status" else "UNAVAILABLE")
                else:
                    added[key].append(nan)
            continue
        status = verdicts.get(prop_type) or "LOADED (no backtest summary)"
        added["proj_mean"].append(priced["proj_mean"] if priced["proj_mean"] is not None else nan)
        added["proj_median"].append(priced["proj_median"] if priced["proj_median"] is not None else nan)
        added["proj_std"].append(priced["proj_std"] if priced["proj_std"] is not None else nan)
        added["p_over"].append(priced["p_over"] if priced["p_over"] is not None else nan)
        added["p_under"].append(priced["p_under"] if priced["p_under"] is not None else nan)
        added["p_push"].append(priced["p_push"] if priced["p_push"] is not None else nan)
        added["fair_over_odds"].append(priced["fair_over_odds"] if priced["fair_over_odds"] is not None else nan)
        added["fair_under_odds"].append(priced["fair_under_odds"] if priced["fair_under_odds"] is not None else nan)
        added["min_profitable_over_odds"].append(
            priced["min_profitable_over_odds"] if priced["min_profitable_over_odds"] is not None else nan)
        added["min_profitable_under_odds"].append(
            priced["min_profitable_under_odds"] if priced["min_profitable_under_odds"] is not None else nan)
        added["over_implied_prob"].append(
            priced["over_implied_prob"] if priced["over_implied_prob"] is not None else nan)
        added["under_implied_prob"].append(
            priced["under_implied_prob"] if priced["under_implied_prob"] is not None else nan)
        added["over_ev"].append(priced["over_ev"] if priced["over_ev"] is not None else nan)
        added["under_ev"].append(priced["under_ev"] if priced["under_ev"] is not None else nan)
        # Safe stake gating: display math stays, actionable stake/side gated.
        _gated = bool(
            not allow_informational_stakes
            and (
                priced["pricing_mode"] != "LIVE_BOOK_ODDS"
                or status != "GO-LIVE"
                or not _in_pop
                or _prior <= 0
            )
        )
        added["best_side"].append(None if _gated else priced["best_side"])
        added["best_ev"].append(priced["best_ev"] if priced["best_ev"] is not None else nan)
        added["kelly_stake_frac"].append(0.0 if _gated else priced["kelly_stake_frac"])
        added["pricing_mode"].append(priced["pricing_mode"])
        added["model_status"].append(status)
    for key, values in added.items():
        out[key] = values
    out["in_training_population"] = in_training_population_list
    out["prior_games"] = prior_games_list
    if capture_receptions:
        out["reception_spec"] = reception_specs
        out.attrs["model_hash"] = getattr(predictor, "artifact_hash", None)
        out.attrs["model_version"] = (getattr(predictor, "metadata", {}) or {}).get("model_version")
    return out
