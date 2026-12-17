"""Shared +EV review policy for NBA player props.

The daily +EV card and the dashboard must price and review a prop the same way,
otherwise a line can be recommended in one place and held in the other. This
module is the single implementation of that policy:

* The model probability is a 50/50 blend of the raw model probability and the
  market's no-vig probability. EV and ranking use the blend.
* A line is held (never auto-selected/recommended) when the raw model and no-vig
  market differ by at least ``MAX_DISAGREEMENT`` (20 percentage points, with a
  small floating-point tolerance), when a two-sided valid price is unavailable
  so no fair probability can be computed, or when the player's minutes signal
  says the role is unsafe.
* Minutes come from the predictor's ``predicted_minutes`` first. A projection
  below ``MIN_PLAYABLE_MINUTES`` (including zero) or a return from absence is a
  hold. A missing projection is a hold only when the predictor explicitly
  supplied the field and there is no fallback; rows from older/mock slates
  without any minutes data are flagged advisory instead.
* High recent minutes volatility (``min_std_10``) or a recent minutes shift
  versus the season average is flagged advisory, never a hold by itself.

Callers pass the already-resolved ``minutes`` context from ``minutes_review``
so the resolution happens once per line and both sides share it.
"""

from __future__ import annotations

import math
from typing import Any, Dict, List, Optional

from model.ev_calculator import calculate_ev
from model.utils import american_to_implied_prob

BLEND_WEIGHT = 0.5
MAX_DISAGREEMENT = 0.20  # 20 percentage points
MIN_PLAYABLE_MINUTES = 20.0
HIGH_MINUTES_STD = 6.0  # std dev over the last 10 games
RECENT_MINUTES_SHIFT = 6.0  # min_last_3 versus season average
DISAGREEMENT_TOLERANCE = 1e-9
SIDES = ("over", "under")


def _finite(value: Any) -> Optional[float]:
    """Return ``value`` as a finite float, else None."""
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) else None


def _probability(value: Any) -> Optional[float]:
    number = _finite(value)
    if number is None:
        return None
    return min(1.0, max(0.0, number))


def _price(value: Any) -> Optional[float]:
    """Return a usable American price as a float, else None.

    Rejects missing/NaN/infinite values and numbers that are not valid American
    odds (0, or anything between -100 and +100 exclusive).
    """
    number = _finite(value)
    if number is None:
        return None
    if -100 < number < 100:
        return None
    return number


def fair_probabilities(over_price: Any, under_price: Any) -> Optional[Dict[str, float]]:
    """No-vig market probabilities from a two-sided valid price, or None."""
    over_implied = american_to_implied_prob(_price(over_price))
    under_implied = american_to_implied_prob(_price(under_price))
    if over_implied is None or under_implied is None:
        return None
    total = over_implied + under_implied
    if total <= 0:
        return None
    return {
        "over": over_implied / total,
        "under": under_implied / total,
        "overround": total - 1.0,
    }


def blend_probability(
    raw_prob: Any,
    fair_prob: Any,
    weight: float = BLEND_WEIGHT,
) -> Optional[float]:
    """Blend a raw model probability with a no-vig market probability.

    Falls back to the raw probability when no fair market probability exists so
    callers can still display a number on reviewed lines.
    """
    raw = _probability(raw_prob)
    if raw is None:
        return None
    fair = _probability(fair_prob)
    if fair is None:
        return raw
    weight = min(1.0, max(0.0, float(weight)))
    return weight * raw + (1.0 - weight) * fair


def minutes_review(
    *,
    predicted_minutes: Any = None,
    fallback_minutes: Any = None,
    min_std_10: Any = None,
    min_last_3: Any = None,
    season_min: Any = None,
    returning_from_absence: Any = None,
    projection_known: bool = False,
    min_minutes: float = MIN_PLAYABLE_MINUTES,
    high_std: float = HIGH_MINUTES_STD,
    recent_shift: float = RECENT_MINUTES_SHIFT,
) -> Dict[str, Any]:
    """Resolve a player's minutes signal into hold reasons plus advisory flags.

    ``predicted_minutes`` is the predictor's projection and wins over any
    fallback. ``projection_known`` says the predictor explicitly supplied the
    field (even as None): only then is a missing projection a hold. Rows from
    older or mock slates have no field and only get an advisory flag.
    """
    predicted = _finite(predicted_minutes)
    fallback = _finite(fallback_minutes)
    effective = predicted if predicted is not None else fallback
    if predicted is not None:
        source = "predictor"
    elif fallback is not None:
        source = "fallback"
    else:
        source = None

    reasons: List[str] = []
    flags: List[str] = []
    advisory: List[str] = []
    codes: List[str] = []
    if effective is None:
        if projection_known:
            reasons.append("no minutes projection and no fallback minutes")
            flags.append("no minutes projection and no fallback")
            codes.append("missing_minutes_projection")
        else:
            flags.append("minutes projection unavailable")
            advisory.append("minutes projection unavailable")
    else:
        if effective < float(min_minutes):
            reasons.append(f"minutes/role uncertainty ({effective:g} min proj)")
            flags.append(f"minutes/role uncertainty ({effective:g} min proj)")
            codes.append("minutes_role_uncertainty")
        if returning_from_absence:
            reasons.append("returning from absence (recent missed games)")
            flags.append("returning from absence")
            codes.append("returning_from_absence")

    std = _finite(min_std_10)
    if std is not None and std >= float(high_std):
        note = f"high minutes volatility (std {std:g} over last 10)"
        flags.append(note)
        advisory.append(note)
    recent = _finite(min_last_3)
    season = _finite(season_min)
    if recent is not None and season is not None and abs(recent - season) >= float(recent_shift):
        note = f"recent minutes shift ({recent:g} vs season {season:g})"
        flags.append(note)
        advisory.append(note)

    return {
        "predicted_minutes": predicted,
        "fallback_minutes": fallback,
        "effective_minutes": effective,
        "minutes_source": source,
        "min_std_10": std,
        "min_last_3": recent,
        "season_min": season,
        "returning_from_absence": bool(returning_from_absence),
        "review_reasons": reasons,
        "flags": flags,
        "advisory_flags": advisory,
        "exclude_reasons": codes,
        "uncertainty": reasons[0] if reasons else "",
    }


def _fair_from_override(novig_over: Any, novig_under: Any) -> Optional[Dict[str, float]]:
    over = _probability(novig_over)
    under = _probability(novig_under)
    if over is None or under is None:
        return None
    return {"over": over, "under": under}


def review_prop(
    raw_over: Any,
    raw_under: Any,
    over_price: Any,
    under_price: Any,
    *,
    novig_over: Any = None,
    novig_under: Any = None,
    blend_weight: float = BLEND_WEIGHT,
    max_disagreement: float = MAX_DISAGREEMENT,
    minutes: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    """Price both sides of a prop and decide whether the line is safe to use.

    ``novig_over``/``novig_under`` let cached card rows recompute from their
    stored no-vig probabilities when the original two-sided prices are not kept.
    ``minutes`` is the output of :func:`minutes_review`.
    """
    raw = {"over": _probability(raw_over), "under": _probability(raw_under)}
    prices = {"over": _price(over_price), "under": _price(under_price)}
    if novig_over is not None or novig_under is not None:
        fair_all = _fair_from_override(novig_over, novig_under)
    else:
        fair_all = fair_probabilities(over_price, under_price)
    fair = {
        "over": fair_all["over"] if fair_all else None,
        "under": fair_all["under"] if fair_all else None,
    }

    blended = {
        side: blend_probability(raw[side], fair[side], blend_weight)
        for side in SIDES
    }
    ev = {
        side: calculate_ev(blended[side], prices[side])
        if blended[side] is not None and prices[side] is not None
        else None
        for side in SIDES
    }

    priced = {side: value for side, value in ev.items() if value is not None}
    if priced:
        best_side = max(priced, key=priced.get)
        best_ev = float(priced[best_side])
    else:
        best_side = None
        best_ev = 0.0

    if best_side is not None and best_ev > 0:
        recommendation = best_side.upper()
        reference = american_to_implied_prob(prices[best_side]) or 0.0
        edge = float(blended[best_side]) - reference
    else:
        recommendation = "PASS"
        edge = 0.0

    reasons: List[str] = []
    flags: List[str] = []
    codes: List[str] = []

    missing_raw = [side for side in SIDES if raw[side] is None]
    if missing_raw:
        reasons.append(
            "missing raw model probability for the " + " and ".join(missing_raw) + " side"
        )
        codes.append("missing_raw_probability")

    if fair_all is None:
        missing = [side for side in SIDES if prices[side] is None]
        if missing:
            reasons.append(
                "missing fair no-vig price for the "
                + " and ".join(missing)
                + " side, so market probability is unavailable"
            )
        else:
            reasons.append("missing fair no-vig price, so market probability is unavailable")
        flags.append("missing fair no-vig price")
        codes.append("missing_fair_price")
    else:
        gaps = {
            side: round(abs(raw[side] - fair[side]), 12)
            for side in SIDES
            if raw[side] is not None and fair[side] is not None
        }
        # Prefer the over on a tie so the reason text is deterministic.
        side = "over"
        if gaps.get("under", 0.0) > gaps.get("over", 0.0):
            side = "under"
        gap = gaps.get(side)
        if gap is not None and gap + DISAGREEMENT_TOLERANCE >= float(max_disagreement):
            reasons.append(
                f"model/market disagreement: raw model {raw[side]:.1%} vs no-vig market "
                f"{fair[side]:.1%} on the {side} "
                f"({gap * 100:.1f} pts apart, limit {float(max_disagreement) * 100:.0f} pts)"
            )
            flags.append(f"model/market disagreement {gap:.1%}")
            codes.append("extreme_model_market_disagreement")

    if minutes:
        reasons.extend(minutes.get("review_reasons") or [])
        flags.extend(minutes.get("flags") or [])
        codes.extend(minutes.get("exclude_reasons") or [])

    if fair_all is None:
        disagreement_pp = None
    else:
        gaps_all = [
            abs(raw[side] - fair[side])
            for side in SIDES
            if raw[side] is not None and fair[side] is not None
        ]
        disagreement_pp = round(max(gaps_all) * 100.0, 12) if gaps_all else None

    return {
        "over_prob": blended["over"],
        "under_prob": blended["under"],
        "over_raw_prob": raw["over"],
        "under_raw_prob": raw["under"],
        "over_novig_prob": fair["over"],
        "under_novig_prob": fair["under"],
        "over_ev": ev["over"],
        "under_ev": ev["under"],
        "best_ev": best_ev,
        "best_side": best_side,
        "recommendation": recommendation,
        "edge": edge,
        "review_reasons": reasons,
        "review_flags": flags,
        "exclude_reasons": codes,
        "needs_review": bool(reasons),
        "fair_prices_missing": fair_all is None,
        "disagreement_pp": disagreement_pp,
        "minutes_flags": list(minutes.get("advisory_flags") or []) if minutes else [],
        "uncertainty": reasons[0] if reasons else "",
    }
