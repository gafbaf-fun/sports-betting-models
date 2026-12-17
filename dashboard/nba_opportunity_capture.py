"""Capture scored NBA detail-page predictions into the opportunity archive.

The Team Bets and Player Props pages score candidates for display with their
own prediction dicts. This module turns those already-scored predictions into
the slate shape expected by ``model.nba_opportunities.archive_slate`` so the
detail pages can archive them with no card attached.

Nothing here fetches odds or runs a model: every candidate is built from a
prediction the page already made for display. A side is captured whenever it
was scored and has a valid American odds value (``abs(odds) >= 100``), even
when the page then excludes it from its +EV lists (below an EV threshold or
the Minimum EV slider, held for review, a PASS recommendation, or a player
listed Out). Sides with no odds value were never priced, and sides whose
price is not a valid American price (e.g. ``+50``) must never be archived:
the archive would store them and settlement would then fail on
``invalid_odds`` every morning. Live games are pre-game-excluded here as
well as by the callers.

Duplicate lines within one slate are collapsed by logical opportunity
(game date, game, market, side, selection, line); re-archiving an identical
slate is additionally idempotent in ``archive_slate`` itself.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
from datetime import datetime, timezone
from typing import Any, Dict, Iterable, List, Optional, Tuple

from config import DEFAULT_BOOKMAKER
from model.ev_calculator import calculate_ev
from model.utils import american_to_decimal, american_to_implied_prob

_DETAIL_SOURCE = f"{DEFAULT_BOOKMAKER} via ESPN (detail page)"


def _finite(value: Any) -> Optional[float]:
    if value is None or isinstance(value, bool):
        return None
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) else None


def _is_na(value: Any) -> bool:
    if value is None:
        return True
    try:
        import pandas as pd

        return bool(pd.isna(value))
    except Exception:
        return False


def _odds_value(value: Any) -> Optional[float]:
    """A usable American odds value, or None.

    Rejects missing/non-finite values and prices that are not valid
    American odds (``0``, or anything strictly between -100 and +100,
    e.g. ``+50``). Such sides are never priced in American terms and
    must not be archived.
    """
    number = _finite(value)
    if number is None or abs(number) < 100:
        return None
    return int(number) if float(number).is_integer() else number


def _has_archivable_odds(candidate: Any) -> bool:
    """False only for a candidate carrying an invalid American price.

    Candidates without an ``odds`` key are left for ``archive_slate`` to
    handle as before; a present-but-invalid price (including ``None``)
    is dropped here so it can never reach the archive.
    """
    if not isinstance(candidate, dict) or "odds" not in candidate:
        return True
    return _odds_value(candidate.get("odds")) is not None


def _decimal_odds(odds: Any) -> Optional[float]:
    dec = american_to_decimal(_odds_value(odds))
    return round(dec, 4) if dec is not None else None


def _implied(value: Any) -> Optional[float]:
    prob = american_to_implied_prob(_odds_value(value))
    return float(prob) if prob is not None else None


def _ev(prob: Optional[float], odds: Any, stored: Any = None) -> Optional[float]:
    if stored is not None:
        return _finite(stored)
    if prob is None:
        return None
    value = calculate_ev(prob, _odds_value(odds))
    return _finite(value)


def _eastern_date(value: Any = None) -> str:
    try:
        from model.daily_card import eastern_date

        return eastern_date(value)
    except Exception:
        return str(value or datetime.now(timezone.utc).date())[:10]


def _has_tipped_off(value: Any) -> bool:
    if _is_na(value):
        return False
    try:
        from model.daily_card import has_tipped_off

        return bool(has_tipped_off(value))
    except Exception:
        return False


def _candidate_id(game_date: Any, selection: Any) -> str:
    return re.sub(r"[^A-Za-z0-9]+", "_", f"{game_date}_{selection}").strip("_").upper()


def _line_key(value: Any) -> str:
    number = _finite(value)
    if number is None:
        return ""
    return str(int(number)) if float(number).is_integer() else format(number, "g")


def _dedupe_key(candidate: Dict[str, Any]) -> Tuple[Any, ...]:
    return (
        str(candidate.get("game_date") or candidate.get("slate_date") or ""),
        str(candidate.get("game_id") or ""),
        str(candidate.get("bet_type") or ""),
        str(candidate.get("pick_type") or ""),
        str(candidate.get("selection") or ""),
        _line_key(candidate.get("line")),
    )


def _dedupe(candidates: Iterable[Dict[str, Any]], seen: Optional[set] = None) -> List[Dict[str, Any]]:
    seen = set() if seen is None else seen
    out: List[Dict[str, Any]] = []
    for candidate in candidates:
        if not isinstance(candidate, dict):
            continue
        key = _dedupe_key(candidate)
        if key in seen:
            continue
        seen.add(key)
        out.append(candidate)
    return out


def _novig_pairs(first: Optional[float], second: Optional[float]) -> Tuple[Optional[float], Optional[float]]:
    if first is None or second is None or (first + second) <= 0:
        return None, None
    total = first + second
    return first / total, second / total


def _team_injury_context(team, opponent, injuries_by_team):
    """(team_injuries, injury_flag, injury_note) mirroring the scored slate."""
    if not injuries_by_team:
        return None, None, None
    try:
        from model.daily_card import team_injury_summary

        summary = {t: team_injury_summary(t, injuries_by_team) for t in (team, opponent) if t}
    except Exception:
        summary = None
    flags, notes = [], []
    for side_team in (team, opponent):
        rows = (injuries_by_team or {}).get(side_team) or []
        gtd, out = [], []
        for row in rows:
            status = str((row or {}).get("status") or "").strip()
            if not status:
                continue
            if status.lower() == "out":
                out.append(row.get("player"))
            else:
                gtd.append(f"{row.get('player')} ({status})")
        if gtd:
            flags.append(f"{side_team} GTD: {', '.join(gtd)}")
        if out:
            notes.append(f"{side_team} Out: {', '.join(out)}")
    return summary, ("; ".join(flags) or None), ("; ".join(notes) or None)


def team_candidates(all_preds, injuries_by_team=None) -> List[Dict[str, Any]]:
    """Moneyline + spread candidates (both sides) from ``_compute_team_predictions`` rows.

    Every priced pre-game side is included, not only the +EV recommended bets.
    Live rows (``is_live``) are skipped: these are pre-game models only.
    """
    candidates: List[Dict[str, Any]] = []
    for pred in all_preds or []:
        if not isinstance(pred, dict):
            continue
        live = pred.get("is_live")
        if live is None:
            live = _has_tipped_off(pred.get("commence_time"))
        if live:
            continue
        home, away = pred.get("home_team"), pred.get("away_team")
        if not home or not away:
            continue
        game_date = pred.get("game_date") or _eastern_date(pred.get("commence_time"))
        base = {
            "game_id": pred.get("game_id"),
            "commence_time": pred.get("commence_time"),
            "game_date": game_date,
            "home_team": home,
            "away_team": away,
            "matchup": pred.get("matchup") or f"{away} @ {home}",
            "method": pred.get("method"),
        }
        sides = (
            ("home", home, away),
            ("away", away, home),
        )

        # Moneyline.
        market_probs = {p: _finite(pred.get(f"{p}_market_prob")) or _implied(pred.get(f"{p}_odds"))
                        for p, _t, _o in sides}
        novig_h, novig_a = _novig_pairs(market_probs["home"], market_probs["away"])
        novig_ml = {"home": novig_h, "away": novig_a}
        for prefix, team, opponent in sides:
            odds = _odds_value(pred.get(f"{prefix}_odds"))
            if odds is None:
                continue
            prob = _finite(pred.get(f"{prefix}_win_prob"))
            if prob is None:
                continue
            market = market_probs[prefix]
            team_injuries, injury_flag, injury_note = _team_injury_context(
                team, opponent, injuries_by_team)
            candidates.append({
                **base,
                "id": _candidate_id(game_date, f"{team} ML"),
                "bet_type": "moneyline",
                "pick_type": "win",
                "selection": f"{team} ML",
                "team": team,
                "opponent": opponent,
                "line": None,
                "odds": odds,
                "decimal_odds": _decimal_odds(odds),
                "model_prob": prob,
                "raw_model_prob": _finite(pred.get(f"{prefix}_raw_win_prob")) or prob,
                "market_prob": market,
                "novig_market_prob": novig_ml[prefix],
                "edge": _finite(pred.get(f"{prefix}_edge")) if pred.get(f"{prefix}_edge") is not None
                        else (prob - market if market is not None else None),
                "ev": _ev(prob, odds, pred.get(f"{prefix}_ev")),
                "team_injuries": team_injuries,
                "injury_flag": injury_flag,
                "injury_note": injury_note,
            })

        # Spread (only when the scored row has a spread point).
        spread_point = _finite(pred.get("spread_point"))
        if spread_point is None:
            continue
        spread_market = {p: _finite(pred.get(f"{p}_spread_market_prob")) or _implied(pred.get(f"{p}_spread_odds"))
                         for p, _t, _o in sides}
        novig_sh, novig_sa = _novig_pairs(spread_market["home"], spread_market["away"])
        novig_spread = {"home": novig_sh, "away": novig_sa}
        for prefix, team, opponent in sides:
            odds = _odds_value(pred.get(f"{prefix}_spread_odds"))
            if odds is None:
                continue
            prob = _finite(pred.get(f"{prefix}_cover_prob"))
            if prob is None:
                continue
            line = spread_point if prefix == "home" else -spread_point
            market = spread_market[prefix]
            team_injuries, injury_flag, injury_note = _team_injury_context(
                team, opponent, injuries_by_team)
            candidates.append({
                **base,
                "id": _candidate_id(game_date, f"{team} {line:+g}"),
                "bet_type": "spread",
                "pick_type": "cover",
                "selection": f"{team} {line:+g}",
                "team": team,
                "opponent": opponent,
                "line": line,
                "odds": odds,
                "decimal_odds": _decimal_odds(odds),
                "model_prob": prob,
                "raw_model_prob": _finite(pred.get(f"{prefix}_raw_cover_prob")) or prob,
                "market_prob": market,
                "novig_market_prob": novig_spread[prefix],
                "edge": _finite(pred.get(f"{prefix}_spread_edge")) if pred.get(f"{prefix}_spread_edge") is not None
                        else (prob - market if market is not None else None),
                "ev": _ev(prob, odds, pred.get(f"{prefix}_spread_ev")),
                "expected_margin": _finite(pred.get("expected_margin")),
                "team_injuries": team_injuries,
                "injury_flag": injury_flag,
                "injury_note": injury_note,
            })
    return _dedupe(candidates)


def _prop_injury_context(pred, injuries_by_team):
    player = pred.get("player_name")
    status = pred.get("injury_status")
    comment = pred.get("injury_comment")
    flags: List[str] = []
    if status:
        flags.append(f"{player} {status}" + (f" - {comment}" if comment else ""))
    team = pred.get("team")
    if injuries_by_team and team:
        mates_out = [
            r.get("player") for r in (injuries_by_team or {}).get(team) or []
            if str((r or {}).get("status") or "").strip().lower() == "out"
            and r.get("player") != player
        ]
        if mates_out:
            flags.append(f"{team} teammates Out: {', '.join(mates_out)}")
    summary = None
    if injuries_by_team:
        try:
            from model.daily_card import team_injury_summary

            summary = {
                t: team_injury_summary(t, injuries_by_team)
                for t in (pred.get("home_team"), pred.get("away_team")) if t
            }
        except Exception:
            summary = None
    return ("; ".join(flags) or None), summary


def _prop_side_candidates(pred, priced, injuries_by_team):
    """One candidate per priced side of a scored prop line (main or alternate)."""
    line = _finite(priced.get("line"))
    if line is None:
        return []
    player = priced.get("player_name") or pred.get("player_name")
    prop_type = priced.get("prop_type") or pred.get("prop_type")
    if not player or not prop_type:
        return []
    home, away = pred.get("home_team"), pred.get("away_team")
    team = pred.get("team")
    opponent = pred.get("opponent")
    if opponent is None and home and away:
        opponent = away if team == home else home
    commence = pred.get("commence_time") or pred.get("game_time") or ""
    game_date = pred.get("game_date") or _eastern_date(commence)
    injury_flag, team_injuries = _prop_injury_context(pred, injuries_by_team)
    # Review state is line-specific: an alternate must never inherit the
    # main line's needs_review / reasons / flags (a clean alternate is
    # clean even when the main line is held). When ``priced`` is the main
    # prediction itself these reads are the main line's own values.
    needs_review = bool(priced.get("needs_review"))
    exclude_reason = priced.get("exclude_reason")
    if not exclude_reason and needs_review:
        reasons = priced.get("review_reasons") or []
        exclude_reason = "; ".join(reasons) or None
    if priced is pred:
        # Legacy main rows may carry only minutes_flags instead of the
        # full review_flags list; alternates get no such fallback.
        prop_flags = list(priced.get("review_flags") or priced.get("minutes_flags") or [])
    else:
        prop_flags = list(priced.get("review_flags") or [])
    disagreement = priced.get("model_market_disagreement")
    if disagreement is None and priced.get("disagreement_pp") is not None:
        disagreement = round(float(priced["disagreement_pp"]) / 100.0, 4)

    out: List[Dict[str, Any]] = []
    for side in ("over", "under"):
        odds = _odds_value(priced.get(f"{side}_odds"))
        if odds is None:
            continue
        prob = _finite(priced.get(f"{side}_prob"))
        if prob is None:
            continue
        market = _finite(priced.get(f"{side}_market_prob"))
        if market is None:
            market = _implied(odds)
        selection = f"{player} {side.title()} {line:g} {prop_type}"
        out.append({
            "id": _candidate_id(game_date, selection),
            "game_id": pred.get("game_id"),
            "matchup": pred.get("matchup") or f"{away} @ {home}",
            "commence_time": commence,
            "game_date": game_date,
            "bet_type": "player_prop",
            "pick_type": side,
            "selection": selection,
            "team": team,
            "opponent": opponent,
            "home_team": home,
            "away_team": away,
            "player_name": player,
            "prop_type": prop_type,
            "line": line,
            "odds": odds,
            "decimal_odds": _decimal_odds(odds),
            "model_prob": prob,
            "raw_model_prob": _finite(priced.get(f"{side}_raw_prob")),
            "market_prob": market,
            "novig_market_prob": _finite(priced.get(f"{side}_novig_prob")),
            "edge": (prob - market) if market is not None else None,
            "ev": _ev(prob, odds, priced.get(f"{side}_ev")),
            "predicted_value": _finite(priced.get("predicted_value", pred.get("predicted_value"))),
            "method": priced.get("method") or pred.get("method"),
            "injury_status": pred.get("injury_status"),
            "injury_flag": injury_flag,
            "team_injuries": team_injuries,
            "fair_prob": prob,
            "fair_price_missing": bool(priced.get("fair_prices_missing", False)),
            "model_market_disagreement": disagreement,
            "minutes_proj": _finite(priced.get("minutes_proj", pred.get("minutes_proj", pred.get("predicted_minutes")))),
            "prop_flags": list(prop_flags),
            "exclude_from_auto": needs_review,
            "exclude_reason": exclude_reason,
        })
    return out


def prop_candidates(prop_predictions, injuries_by_team=None) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """(candidates, out_players) from scored Player Props predictions.

    ``prop_predictions`` are the main-line prediction dicts after pricing, each
    optionally carrying ``scored_alternates`` (every scored alternate line).
    When that key is absent the displayed ``ev_alternates`` +
    ``review_alternates`` are used instead. Every priced scored side is
    captured, including lines the page filters out afterwards; players listed
    Out go to ``out_players`` as in a scored slate.
    """
    candidates: List[Dict[str, Any]] = []
    out_players: List[Dict[str, Any]] = []
    seen: set = set()
    for pred in prop_predictions or []:
        if not isinstance(pred, dict) or _finite(pred.get("line")) is None:
            continue
        is_out = str(pred.get("injury_status") or "").strip().lower() == "out"
        target = out_players if is_out else candidates
        target.extend(_prop_side_candidates(pred, pred, injuries_by_team))
        alternates = pred.get("scored_alternates")
        if alternates is None:
            alternates = list(pred.get("ev_alternates") or []) + list(pred.get("review_alternates") or [])
        for alt in alternates or []:
            if isinstance(alt, dict):
                target.extend(_prop_side_candidates(pred, alt, injuries_by_team))
    candidates = _dedupe(candidates, seen)
    out_players = _dedupe(out_players, seen)
    return candidates, out_players


def build_slate(candidates, out_players=None, *, generated_at=None, slate_date=None, source=None):
    """Wrap candidates in the slate envelope ``archive_slate`` expects.

    Candidates carrying an invalid American price are dropped here as a
    second line of defence (the builders already skip such sides), so a
    hand-built candidate can never be archived at an unusable price.
    """
    seen: set = set()
    candidates = [c for c in _dedupe(candidates or [], seen) if _has_archivable_odds(c)]
    out_players = [c for c in _dedupe(out_players or [], seen) if _has_archivable_odds(c)]
    if slate_date is None:
        dates = sorted({str(c["game_date"])[:10] for c in candidates + out_players if c.get("game_date")})
        slate_date = dates[0] if dates else _eastern_date()
    return {
        "generated_at": generated_at or datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "slate_date": slate_date,
        "source": source or _DETAIL_SOURCE,
        "candidates": candidates,
        "out_players": out_players,
    }


def build_team_slate(all_preds, injuries_by_team=None, **kwargs):
    return build_slate(team_candidates(all_preds, injuries_by_team), **kwargs)


def build_prop_slate(prop_predictions, injuries_by_team=None, **kwargs):
    candidates, out_players = prop_candidates(prop_predictions, injuries_by_team)
    return build_slate(candidates, out_players, **kwargs)


def slate_fingerprint(slate) -> str:
    """Stable hash of a slate's scored content (ignores ``generated_at``)."""
    payload = {
        "candidates": (slate or {}).get("candidates") or [],
        "out_players": (slate or {}).get("out_players") or [],
    }
    raw = json.dumps(payload, sort_keys=True, separators=(",", ":"), default=str)
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def capture_slate(slate, db_path=None):
    """Archive a detail-page slate with no card, or None when it has no candidates.

    Slates not built via ``build_slate`` get the same invalid-American-price
    filter here, so such a price can never reach ``archive_slate`` through
    any capture entry point.
    """
    if not slate or not (slate.get("candidates") or slate.get("out_players")):
        return None
    from model.nba_opportunities import archive_slate

    raw_candidates = slate.get("candidates") or []
    raw_out_players = slate.get("out_players") or []
    candidates = [c for c in raw_candidates if _has_archivable_odds(c)]
    out_players = [c for c in raw_out_players if _has_archivable_odds(c)]
    if not candidates and not out_players:
        return None
    if len(candidates) != len(raw_candidates) or len(out_players) != len(raw_out_players):
        slate = {**slate, "candidates": candidates, "out_players": out_players}

    if db_path is None:
        return archive_slate(slate)
    return archive_slate(slate, db_path=db_path)


def capture_team_predictions(all_preds, injuries_by_team=None, db_path=None, **kwargs):
    return capture_slate(build_team_slate(all_preds, injuries_by_team, **kwargs), db_path=db_path)


def capture_prop_predictions(prop_predictions, injuries_by_team=None, db_path=None, **kwargs):
    return capture_slate(build_prop_slate(prop_predictions, injuries_by_team, **kwargs), db_path=db_path)
