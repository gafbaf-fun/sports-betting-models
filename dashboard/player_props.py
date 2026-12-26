"""Blended-probability review for NBA player props on the dashboard.

The +EV card prices picks from a 50/50 blend of the model's raw probability and
the market's no-vig probability. The Player Props detail page uses the same
policy for the main line and every alternate so it cannot recommend a line the
card would review or reject. The policy itself lives in
``model.prop_review``; this module adapts it to the dashboard's prediction dicts.
"""

from __future__ import annotations

from typing import Any, Dict

from model.prop_review import (  # noqa: F401 - re-exported for dashboard callers/tests
    BLEND_WEIGHT,
    MAX_DISAGREEMENT,
    minutes_review,
    review_prop,
)


def apply_pricing(
    prediction: Dict[str, Any],
    over_price: Any,
    under_price: Any,
    **kwargs: Any,
) -> Dict[str, Any]:
    """Return ``prediction`` with blended probabilities, EV and review metadata.

    The predictor's raw probabilities move to ``*_raw_prob`` so the dashboard
    can show both components; ``over_prob``/``under_prob`` become the blend that
    EV is computed from, matching the +EV card. The minutes review comes from the
    prediction's own projection fields, so a line the card would hold is held
    here too.
    """
    priced = dict(prediction or {})
    if "minutes" not in kwargs:
        kwargs["minutes"] = minutes_review(
            predicted_minutes=priced.get("predicted_minutes"),
            fallback_minutes=priced.get("season_min"),
            min_std_10=priced.get("min_std_10"),
            min_last_3=priced.get("min_last_3"),
            season_min=priced.get("season_min"),
            returning_from_absence=priced.get("returning_from_absence"),
            projection_known="predicted_minutes" in priced,
        )
    pricing = review_prop(
        priced.get("over_prob"),
        priced.get("under_prob"),
        over_price,
        under_price,
        **kwargs,
    )
    priced.update(pricing)
    return priced
