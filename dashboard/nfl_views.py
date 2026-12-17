"""NFL pages for Sports Betting Dashboard.

Presentation and formatting only. Slate scoring, the ledger, and prefs are
reached through the module-level names below so tests can stub them.
"""
from __future__ import annotations

from datetime import datetime, timezone
import hashlib
import json
import math
import os
import re
import time
import uuid

import pandas as pd
import pytz
import streamlit as st

from dashboard.prefs import DEFAULT_NFL_PREFS, load_sport_prefs, save_sport_prefs
from model.nfl.config import normalize_nfl_team_abbrev
from model import daily_bet_tracker
from model.nfl.prop_card import (
    NFL_SCORED_PROPS_PATH,
    _fmt_american as _fmt_american_odds,
    assemble_nfl_prop_card,
    build_nfl_prop_bet_record,
    log_nfl_prop_bet,
    save_nfl_scored_props,
    score_nfl_props_slate,
)
from model.nfl.weekly_card import (
    assemble_nfl_card,
    load_nfl_scored_slate,
    log_nfl_card_bets,
    save_nfl_scored_slate,
    score_nfl_slate,
)
from model.utils import american_to_decimal, format_odds, safe_float
from model.nfl.accuracy import ACCURACY_SUMMARY_PATH, load_accuracy_summary, save_accuracy_summary
from dashboard import theme
from dashboard.theme import card as ui_card, esc, html_block, money_class, pill, section

_ET = pytz.timezone("America/New_York")

NFL_ACCURACY_SUMMARY_PATH = ACCURACY_SUMMARY_PATH

_QB_STATUS_ORDER = (
    ("out", "Out"),
    ("doubtful", "Doubtful"),
    ("questionable", "Questionable"),
    ("ir", "Injured Reserve"),
)
_HEALTHY_QB = {"", "healthy", "active", "probable", "none", "ok", "false"}
_BENCHED_QB_STATUSES = {"out", "doubtful", "injured reserve", "ir", "pup", "suspended"}


def _money(value):
    value = float(value or 0)
    return f"{'-' if value < 0 else '+'}${abs(value):,.2f}"


def _clean_display_text(value):
    """Display-safe text: None/NaN/``"nan"`` read as missing (``""``)."""
    if value is None:
        return ""
    if isinstance(value, float) and math.isnan(value):
        return ""
    if isinstance(value, (str, int, float, bool)):
        try:
            if pd.isna(value):
                return ""
        except Exception:
            pass
    text = str(value).strip()
    if text.lower() in {"nan", "<na>", "nat"}:
        return ""
    return text


def _format_time(commence_time):
    text = _clean_display_text(commence_time)
    if not text:
        return ""
    try:
        utc = datetime.fromisoformat(text.replace("Z", "+00:00"))
        return utc.astimezone(_ET).strftime("%I:%M %p ET").lstrip("0")
    except Exception:
        return text


def _optional_float(value):
    if value is None or isinstance(value, bool):
        return None
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    if number != number:
        return None
    return number


def _ev_dollars(value):
    """Fractional EV (0.05) -> dollars per $100 (5.0)."""
    number = _optional_float(value)
    if number is None:
        return None
    return round(number * 100.0, 2)


def _pct_text(value):
    number = _optional_float(value)
    if number is None:
        return "—"
    return f"{number:+.1%}"


def _prob_text(value):
    number = _optional_float(value)
    if number is None:
        return "—"
    return f"{number:.1%}"


def _as_dict(value):
    return value if isinstance(value, dict) else {}


def format_nfl_weather_badge(game_or_weather, indoor=None):
    """Concise dome / outdoor pill. ``Outdoor`` when the feed has no weather."""
    source = _as_dict(game_or_weather)
    nested = source.get("weather") if isinstance(source.get("weather"), dict) else None
    weather = nested if nested is not None else source
    if indoor is None:
        indoor_flag = bool(source.get("indoor") or weather.get("indoor"))
    else:
        indoor_flag = bool(indoor)
    if indoor_flag:
        return pill("🏟️ Dome", "info")
    parts = []
    wind = _optional_float(weather.get("wind"))
    temp = _optional_float(weather.get("temp"))
    precip = _optional_float(weather.get("precip_pct"))
    if wind is not None:
        parts.append(f"{wind:.0f} mph")
    if temp is not None:
        parts.append(f"{temp:.0f}°F")
    if precip is not None and precip > 0:
        parts.append(f"{precip:.0f}%")
    if not parts:
        return pill("Outdoor", "info")
    return pill("🌬️ " + " · ".join(parts), "info")


def _qb_status_from_key(key):
    text = str(key or "").strip().lower().replace("-", "_").replace(" ", "_")
    if "questionable" in text:
        return "Questionable"
    if "doubtful" in text:
        return "Doubtful"
    if text.endswith("_ir") or "injured_reserve" in text or text.endswith("ir") or "_ir_" in text:
        return "Injured Reserve"
    if "out" in text:
        return "Out"
    return None


def _qb_status_from_value(value):
    text = str(value or "").strip()
    if text.lower() in _HEALTHY_QB:
        return None
    lowered = text.lower()
    if "injured reserve" in lowered or lowered in {"ir", "i.r."}:
        return "Injured Reserve"
    if "doubtful" in lowered:
        return "Doubtful"
    if "questionable" in lowered:
        return "Questionable"
    if lowered == "out" or " out" in f" {lowered}":
        return "Out"
    return None


def _qb_side_label(key):
    text = str(key or "").strip().lower()
    if text.startswith("home") or text in {"home"}:
        return "Home"
    if text.startswith("away") or text in {"away"}:
        return "Away"
    return ""


def format_qb_warning_badges(qb_flags):
    """Warning strings for QB flags that are not healthy.

    Bool flags from ``get_qb_injury_flags`` (``home_qb_out``, …) and explicit
    status strings (``Out``, ``Doubtful``, ``Questionable``, ``Injured Reserve``)
    are included. Healthy / false flags are omitted.
    """
    if not qb_flags:
        return []
    found = []

    def _add(side, status):
        if not status:
            return
        label = f"{side} QB {status}".strip() if side else f"QB {status}"
        if label not in found:
            found.append(label)

    if isinstance(qb_flags, dict):
        ranked = []
        for key, value in qb_flags.items():
            if value is None or value is False or value == "" or value == 0:
                continue
            status = _qb_status_from_key(key)
            if isinstance(value, str):
                status = _qb_status_from_value(value) or status
            elif status is None and value is not True:
                status = _qb_status_from_value(value)
            if status is None:
                continue
            side = _qb_side_label(key)
            rank_side = 0 if side == "Home" else (1 if side == "Away" else 2)
            rank_status = next(
                (i for i, (_, name) in enumerate(_QB_STATUS_ORDER) if name == status),
                len(_QB_STATUS_ORDER),
            )
            ranked.append((rank_side, rank_status, side, status))
        for _, _, side, status in sorted(ranked):
            _add(side, status)
        return found

    items = list(qb_flags) if isinstance(qb_flags, (list, tuple)) else [qb_flags]
    for item in items:
        if isinstance(item, dict):
            for badge in format_qb_warning_badges(item):
                if badge not in found:
                    found.append(badge)
            continue
        status = _qb_status_from_value(item) or _qb_status_from_key(item)
        text = str(item or "").strip()
        if status and text.lower() in {s.lower() for _, s in _QB_STATUS_ORDER}:
            _add("", status)
        elif status and text and text.lower() not in _HEALTHY_QB:
            if text not in found:
                found.append(text if "qb" in text.lower() else f"QB {status}")
        elif text and text.lower() not in _HEALTHY_QB and status:
            if text not in found:
                found.append(text)
    return found


def _quote_ev(game, market, side):
    quotes = _as_dict(game.get("quotes_b"))
    market_quotes = quotes.get(market)
    if not isinstance(market_quotes, dict):
        return None
    side_quote = market_quotes.get(side)
    if not isinstance(side_quote, dict):
        return None
    return side_quote.get("ev")


def _consensus_side_ev(game, market, fallback_sides):
    """Return ``(side, ev)`` for the consensus side, else the best quoted side."""
    gate = _as_dict(_as_dict(game.get("consensus")).get(market))
    side = gate.get("side")
    if side:
        ev = _quote_ev(game, market, side)
        if ev is not None:
            return side, ev
    best_side, best_ev = None, None
    for name in fallback_sides:
        ev = _quote_ev(game, market, name)
        number = _optional_float(ev)
        if number is None:
            continue
        if best_ev is None or float(number) > float(best_ev):
            best_side, best_ev = name, ev
    return best_side, best_ev


def _qb_is_unavailable(status):
    text = str(status or "").strip().lower().replace(".", "").replace("-", " ")
    text = " ".join(text.split())
    if text in _BENCHED_QB_STATUSES:
        return True
    return "injured reserve" in text


def _qb_name(game, side):
    """Assumed starter first. Never report an Out/IR/Doubtful/PUP/Suspended QB."""
    game = _as_dict(game)
    ctx = _as_dict(game.get("qb_context"))
    assumed_key = f"{side}_assumed_qb_name"
    for source in (game, ctx):
        assumed = source.get(assumed_key)
        if assumed:
            return assumed
    for source in (game, ctx):
        for key in (f"{side}_qb_name", f"{side}_qb", f"{side}_starting_qb"):
            name = source.get(key)
            if name:
                return name
    team = game.get("home_team") if side == "home" else game.get("away_team")
    injuries = _as_dict(game.get("team_injuries"))
    for row in injuries.get(team) or []:
        if not isinstance(row, dict):
            continue
        if not (row.get("is_qb") or str(row.get("position") or "").upper() == "QB"):
            continue
        if _qb_is_unavailable(row.get("status")):
            continue
        player = row.get("player") or row.get("name")
        if player:
            return player
    return None


def _explicit_indoor(*sources):
    """True/False when a source sets ``indoor``; None when the roof is unknown."""
    for source in sources:
        if not isinstance(source, dict) or "indoor" not in source:
            continue
        value = source.get("indoor")
        if value is None:
            continue
        if isinstance(value, str):
            text = value.strip().lower()
            if text in {"", "none", "unknown", "nan"}:
                continue
            if text in {"1", "true", "yes", "y", "t", "indoor", "dome"}:
                return True
            if text in {"0", "false", "no", "n", "f", "outdoor", "outdoors"}:
                return False
            continue
        if isinstance(value, float) and value != value:
            continue
        if isinstance(value, bool):
            return value
        if isinstance(value, (int, float)):
            return bool(value)
    return None


def _spread_side_label(game, side, spread_line):
    line = _optional_float(spread_line)
    side_key = str(side or "").strip().lower()
    if line is None or side_key not in {"home", "away"}:
        return None
    if side_key == "home":
        team, signed = game.get("home_team"), line
    else:
        team, signed = game.get("away_team"), -line
    if not team:
        return None
    return f"{team} {signed:+g}"


def _qb_context_value(qb_ctx, *keys):
    for key in keys:
        if key in qb_ctx:
            return qb_ctx.get(key)
    return None


def _canon_nfl_team(value):
    text = str(value or "").strip().upper()
    if not text:
        return ""
    return normalize_nfl_team_abbrev(text) or text


def _fractional_ev(value):
    """EV per $1, matching the NBA dialog and the shared ledger."""
    number = _optional_float(value)
    if number is None or number in (float("inf"), float("-inf")):
        return None
    return round(float(number), 4)


def build_nfl_scout_context(game):
    """``game_context`` for ``scout_matchup(..., sport='nfl')``.

    Signal B EVs are fractional in the scored slate. They are scaled by 100 so
    the scout prompt prints dollars per $100 (``+$5.00``, not ``+$0.05``).
    """
    game = _as_dict(game)
    weather = _as_dict(game.get("weather"))
    signal_a = _as_dict(game.get("signal_a"))
    signal_b = _as_dict(game.get("signal_b"))
    odds = _as_dict(game.get("odds"))
    home_ev = _quote_ev(game, "moneyline", "home")
    if home_ev is None:
        home_ev = game.get("home_ev")
    away_ev = _quote_ev(game, "moneyline", "away")
    if away_ev is None:
        away_ev = game.get("away_ev")
    spread_side, spread_ev = _consensus_side_ev(game, "spread", ("home", "away"))
    if spread_ev is None:
        spread_ev = game.get("spread_ev")
        spread_side = spread_side or game.get("spread_ev_side")
    over_ev = _quote_ev(game, "total", "over")
    if over_ev is None:
        over_ev = game.get("over_ev")
    under_ev = _quote_ev(game, "total", "under")
    if under_ev is None:
        under_ev = game.get("under_ev")
    qb_ctx = _as_dict(game.get("qb_context"))
    spread_point = odds.get("spread_line", game.get("spread_point"))
    return {
        "week": game.get("week"),
        "commence_time": game.get("commence_time"),
        "neutral_site": bool(game.get("neutral_site")),
        "indoor": _explicit_indoor(game, weather),
        "venue_name": game.get("venue_name") or weather.get("venue"),
        "temp": weather.get("temp", game.get("temp")),
        "wind": weather.get("wind", game.get("wind")),
        "precip_pct": weather.get("precip_pct", game.get("precip_pct")),
        "home_qb_name": _qb_name(game, "home"),
        "away_qb_name": _qb_name(game, "away"),
        "home_starter_out_fallback": _qb_context_value(
            qb_ctx, "home_starter_out_fallback", "home_qb_starter_out_fallback",
        ),
        "away_starter_out_fallback": _qb_context_value(
            qb_ctx, "away_starter_out_fallback", "away_qb_starter_out_fallback",
        ),
        "home_assumed_starter_injury_status": _qb_context_value(
            qb_ctx, "home_assumed_starter_injury_status",
        ),
        "away_assumed_starter_injury_status": _qb_context_value(
            qb_ctx, "away_assumed_starter_injury_status",
        ),
        "qb_flags": game.get("qb_flags") or {},
        "signal_a_home_prob": signal_a.get("home_win_prob", game.get("signal_a_home_prob")),
        "signal_b_home_prob": signal_b.get("home_win_prob", game.get("signal_b_home_prob")),
        "pred_margin": signal_a.get("pred_margin", game.get("pred_margin")),
        "spread_point": spread_point,
        "pred_total": signal_a.get("pred_total", game.get("pred_total")),
        "total_point": odds.get("total_line", game.get("total_point")),
        "home_odds": odds.get("home_moneyline", game.get("home_odds")),
        "away_odds": odds.get("away_moneyline", game.get("away_odds")),
        "home_ev": _ev_dollars(home_ev),
        "away_ev": _ev_dollars(away_ev),
        "spread_ev": _ev_dollars(spread_ev),
        "spread_ev_side": _spread_side_label(game, spread_side, spread_point),
        "over_ev": _ev_dollars(over_ev),
        "under_ev": _ev_dollars(under_ev),
    }


def _positive_ev(candidate):
    number = _optional_float(candidate.get("ev_b", candidate.get("ev")))
    return number is not None and number > 0


def _briefing_row(candidate, consensus_only):
    ev = candidate.get("ev_b", candidate.get("ev"))
    edge = candidate.get("edge")
    prob = candidate.get("model_prob")
    if str(candidate.get("bet_type") or "") == "total":
        pick = str(candidate.get("side") or "").strip().title() or candidate.get("selection")
    else:
        pick = candidate.get("selection") or candidate.get("side")
    row = {
        "team": candidate.get("team") or candidate.get("home_team"),
        "opponent": candidate.get("opponent") or candidate.get("away_team"),
        "odds": candidate.get("odds"),
        "model_prob": 0.0 if prob is None else prob,
        "ev": _ev_dollars(ev) if ev is not None else 0.0,
        "line": candidate.get("line"),
        "pick": pick,
        "selection": candidate.get("selection"),
        "side": candidate.get("side"),
        "bet_type": candidate.get("bet_type"),
        "matchup": candidate.get("matchup"),
        "consensus_only": bool(consensus_only),
    }
    if edge is not None:
        row["edge"] = edge
    else:
        row["edge"] = 0.0
    return row


def extract_nfl_briefing_candidates(scored):
    """Split a scored slate into moneyline, spread, and total briefing rows.

    Consensus-passed picks win. When none passed, positive ``ev_b`` leans are
    used and each row's ``consensus_only`` flag is false. EV is dollars per $100.
    """
    candidates = [c for c in (scored or {}).get("candidates") or [] if isinstance(c, dict)]
    consensus = [c for c in candidates if c.get("consensus_passed")]
    if consensus:
        pool, consensus_only = consensus, True
    else:
        pool, consensus_only = [c for c in candidates if _positive_ev(c)], False
    ev_bets, spread_ev_bets, total_ev_bets = [], [], []
    for candidate in pool:
        row = _briefing_row(candidate, consensus_only)
        market = candidate.get("bet_type")
        if market == "spread":
            spread_ev_bets.append(row)
        elif market == "total":
            total_ev_bets.append(row)
        elif market == "moneyline":
            ev_bets.append(row)
    return ev_bets, spread_ev_bets, total_ev_bets


def build_nfl_dialog_bet_info(candidate, game=None):
    """Payload for ``show_bet_dialog``. ``model_ev`` is fractional EV per $1."""
    candidate = _as_dict(candidate)
    game = _as_dict(game)
    market = str(candidate.get("bet_type") or "moneyline")
    if market not in ("spread", "total", "moneyline"):
        market = "moneyline"
    prediction = candidate.get("pick_type") or candidate.get("prediction")
    if market == "spread":
        prediction = prediction or "cover"
    elif market == "total":
        prediction = candidate.get("side") or prediction or "over"
    else:
        prediction = prediction or "win"
    ev = candidate.get("ev_b")
    if ev is None:
        ev = candidate.get("ev")
    return {
        "sport": "nfl",
        "bet_type": market,
        "game_id": candidate.get("nfl_game_id") or candidate.get("game_id") or game.get("game_id"),
        "team_or_player": candidate.get("selection") or candidate.get("team") or candidate.get("team_or_player"),
        "line": candidate.get("line"),
        "prediction": prediction,
        "odds": candidate.get("odds"),
        "model_prob": candidate.get("model_prob"),
        "model_ev": _fractional_ev(ev),
    }


def _pick_market_is_live(pick):
    if "market_go_live" in (pick or {}):
        return bool(pick.get("market_go_live"))
    return str(pick.get("market_verdict") or "").strip().upper() == "GO-LIVE"


@st.cache_data(ttl=1200, show_spinner=False)
def _get_scored_nfl_slate_cached(refresh_tick: int, use_saved: bool):
    if use_saved:
        saved = load_nfl_scored_slate(max_age_minutes=30)
        if saved is not None:
            return saved, "saved"
    scored = score_nfl_slate(save_snapshots=True)
    try:
        save_nfl_scored_slate(scored)
    except Exception:
        pass
    return scored, "fresh"


def _seed_nfl_controls():
    if "nfl_prefs" not in st.session_state:
        st.session_state["nfl_prefs"] = load_sport_prefs("nfl")
    prefs = st.session_state["nfl_prefs"]
    seeds = {
        "nfl_card_bankroll": ("bankroll", lambda v: int(v)),
        "nfl_card_n_picks": ("n_picks", lambda v: int(v)),
        "nfl_card_parlay_stake": ("parlay_stake", lambda v: float(max(0.0, min(float(v), 499.0)))),
        "nfl_card_min_ev_pct": ("min_ev_pct", lambda v: int(v)),
        "nfl_card_sizing_method": ("sizing_method", lambda v: v if v in ("growth", "equal") else "growth"),
        "nfl_card_whole_dollars": ("whole_dollars", lambda v: bool(v)),
        "nfl_card_diversify": ("diversify", lambda v: bool(v)),
        "nfl_card_slate_scope": ("slate_scope", lambda v: v if v in ("week", "today") else "week"),
        "nfl_card_skip_questionable_qb": ("skip_questionable_qb", lambda v: bool(v)),
    }
    for key, (pref, coerce) in seeds.items():
        if key not in st.session_state:
            raw = prefs.get(pref, DEFAULT_NFL_PREFS.get(pref))
            try:
                st.session_state[key] = coerce(raw)
            except (TypeError, ValueError):
                st.session_state[key] = coerce(DEFAULT_NFL_PREFS.get(pref))


def _persist_nfl_prefs(new_prefs):
    current = st.session_state.get("nfl_prefs") or {}
    if new_prefs != {k: current.get(k) for k in new_prefs}:
        st.session_state["nfl_prefs"] = {**current, **new_prefs}
        try:
            save_sport_prefs("nfl", st.session_state["nfl_prefs"])
        except Exception as exc:
            st.warning(f"Could not save NFL prefs: {exc}")


def _go_live_pills(go_live):
    labels = (("spread", "Spread"), ("total", "Total"), ("moneyline", "Moneyline"))
    bits = []
    for market, label in labels:
        verdict = str(_as_dict((go_live or {}).get(market)).get("verdict") or "INFORMATIONAL-ONLY")
        kind = "win" if verdict.upper() == "GO-LIVE" else "warn"
        bits.append(pill(f"{label}: {verdict}", kind))
    return " ".join(bits)


def _informational_banner():
    st.warning(
        "INFORMATIONAL-ONLY — NFL markets have not cleared the closing-line backtest gate. "
        "Use this card for tracking and CLV paper-testing rather than real-money staking."
    )


def _render_slate_strip(card):
    slate = card.get("slate") or []
    if slate:
        rows = []
        for game in slate:
            live = game.get("status") == "live"
            tag = pill("LIVE", "live") if live else format_nfl_weather_badge(game)
            rows.append(
                f'<div class="gd-list-row"><span><b>{esc(_clean_display_text(game.get("matchup")))}</b>'
                f'<div class="gd-muted">{esc(_format_time(game.get("commence_time")))}</div></span>'
                f'<span class="gd-right">{tag}</span></div>'
            )
        html_block("".join(rows))
    skipped = card.get("live_games_skipped") or []
    if skipped:
        st.warning("Already kicked off (skipped — pre-game models only): " + ", ".join(str(s) for s in skipped))


def _stake_lookup(picks, sizing):
    legs = (sizing or {}).get("legs") or []
    if len(legs) == len(picks) and all(
        leg.get("selection") == pick.get("selection") for leg, pick in zip(legs, picks)
    ):
        return list(legs)
    by_sel = {leg.get("selection"): leg for leg in legs}
    return [by_sel.get(pick.get("selection")) for pick in picks]


def _render_pick_cards(picks, sizing):
    whole = bool((sizing or {}).get("whole_dollars"))
    legs = _stake_lookup(picks, sizing)
    per_row = 3 if len(picks) != 4 else 2
    for start in range(0, len(picks), per_row):
        cols = st.columns(per_row, gap="small")
        for offset, pick in enumerate(picks[start:start + per_row]):
            index = start + offset + 1
            leg = legs[index - 1] if index - 1 < len(legs) else None
            stake = None if not leg else leg.get("stake")
            payout = None if not leg else leg.get("payout")
            if stake is None:
                stake_html = ""
            else:
                stake_txt = f"${float(stake):,.0f}" if whole else f"${float(stake):,.2f}"
                pay_txt = f"${float(payout):,.2f}" if payout is not None else "—"
                stake_html = (
                    f'<div class="gd-muted" style="margin-top:.35rem">Stake '
                    f'<b style="color:#e6edf5">{esc(stake_txt)}</b> · Pays '
                    f'<b style="color:#e6edf5">{esc(pay_txt)}</b></div>'
                )
            badges = []
            qb_badges = []
            if not _pick_market_is_live(pick):
                badges.append(pill("[INFO-ONLY]", "warn"))
            for warning in format_qb_warning_badges(pick.get("qb_flags")):
                qb_badges.append(pill(warning, "warn"))
            if pick.get("injury_flag") and not qb_badges:
                qb_badges.append(pill("QB alert", "warn"))
            badges.extend(qb_badges)
            ev_a = pill(f"Signal A {_pct_text(pick.get('ev_a'))}", "ev" if (pick.get("ev_a") or 0) > 0 else "neg")
            ev_b = pill(f"Signal B {_pct_text(pick.get('ev_b', pick.get('ev')))}", "ev" if (pick.get("ev_b") or pick.get("ev") or 0) > 0 else "neg")
            with cols[offset], ui_card(f"gdcard_nfl_pick_{index}"):
                html_block(
                    f'<div class="gd-row"><span class="gd-label">Pick #{index}</span>'
                    f'<span>{" ".join(badges)}</span></div>'
                    f'<div class="gd-name" style="margin:.2rem 0 .1rem">{esc(pick.get("selection"))}</div>'
                    f'<div class="gd-muted">{esc(_clean_display_text(pick.get("matchup")))} · '
                    f'{esc(_format_time(pick.get("commence_time")))}</div>'
                    f'<div style="margin:.35rem 0">{format_nfl_weather_badge(pick)}</div>'
                    f'<div class="gd-muted">DraftKings odds: '
                    f'<b style="color:#e6edf5">{esc(format_odds(pick.get("odds")))}</b></div>'
                    f'<div class="gd-row" style="margin-top:.45rem;gap:.35rem">{ev_a}{ev_b}</div>'
                    f'{stake_html}'
                )


def _render_sizing_block(sz, bankroll_val):
    if not sz or sz.get("error"):
        st.warning(f"Sizing unavailable: {(sz or {}).get('error', 'no picks')}")
        return None
    method_used = sz.get("method_used") or sz.get("method") or "equal"
    method_names = {"growth": "Growth-optimal", "equal": "Equal payout"}
    if len(sz.get("legs") or []) == 1:
        section(
            f"Sizing — ${safe_float(sz.get('singles_budget')):,.2f} on 1 pick "
            f"(of your ${float(bankroll_val):,.2f} bankroll)"
        )
    else:
        section(
            f"Sizing — ${safe_float(sz.get('bankroll')):,.2f} bankroll "
            f"(${safe_float(sz.get('singles_budget')):,.2f} singles + "
            f"${safe_float(sz.get('parlay_stake')):,.2f} parlay)"
        )
    whole = bool(sz.get("whole_dollars"))
    st.caption(
        f"Method: **{method_names.get(method_used, method_used)}**"
        + (" · whole-dollar stakes" if whole else "")
    )
    if sz.get("fallback_reason") and sz.get("method") != method_used and len(sz.get("legs") or []) != 1:
        st.warning(f"Using equal payout instead of growth-optimal: {sz.get('fallback_reason')}.")

    def _stake_str(value):
        value = float(value or 0)
        return f"${value:,.0f}" if whole else f"${value:,.2f}"

    rows = []
    for leg in sz.get("legs") or []:
        rows.append({
            "Pick": leg.get("selection"),
            "Odds": format_odds(leg.get("odds")),
            "Decimal": f"{safe_float(leg.get('decimal_odds')):.2f}x",
            "Stake": _stake_str(leg.get("stake")),
            "Equal stake": _stake_str(leg.get("equal_stake")),
            "Pays": f"${safe_float(leg.get('payout')):,.2f}",
        })
    parlay = sz.get("parlay") or {}
    if parlay.get("stake"):
        rows.append({
            "Pick": f"Parlay ({len(sz.get('legs') or [])} legs)",
            "Odds": format_odds(parlay.get("american_odds")),
            "Decimal": f"{safe_float(parlay.get('decimal_odds')):.2f}x",
            "Stake": _stake_str(parlay.get("stake")),
            "Equal stake": "—",
            "Pays": f"${safe_float(parlay.get('payout')):,.2f}",
        })
    st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")

    n_legs = len(sz.get("legs") or [])
    mwp = sz.get("min_winners_for_profit")
    goal_k = sz.get("goal_k")
    min_profit = float(sz.get("min_profit", 1) or 0)
    if n_legs == 1:
        st.warning("Only 1 pick cleared the floor; no winner-count guarantee.")
    elif mwp == 1:
        st.success(f"Even 1 winner out of {n_legs} is profitable at these prices.")
    elif mwp is not None:
        st.markdown(f"**Profitable whenever at least {mwp} of {n_legs} win.**")
    if goal_k is not None and n_legs > 1:
        st.success(
            f"Goal: any {goal_k} of {n_legs} winners is the sizing target "
            f"(at least ${min_profit:.0f} when the guarantee is met)."
        )

    section("Outcome metrics (by number of winners)")
    summary = sz.get("outcome_summary") or []
    if summary:
        srows = []
        for row in summary:
            mn, mx = row.get("min_net"), row.get("max_net")
            if mn is None or mx is None:
                netr = "—"
            elif abs(float(mn) - float(mx)) < 1e-9:
                netr = _money(mn)
            else:
                netr = f"{_money(mn)} to {_money(mx)}"
            pb = row.get("prob_blended")
            srows.append({
                "Winners": row.get("label"),
                "Net range": netr,
                "Blended prob": f"{pb:.1%}" if pb is not None else "—",
            })
        st.dataframe(pd.DataFrame(srows), hide_index=True, width="stretch")
    if sz.get("expected_net") is not None:
        st.caption(f"Model expected net: {_money(sz.get('expected_net'))}")
    if sz.get("expected_net_blended") is not None:
        st.caption(f"Blended expected net: {_money(sz.get('expected_net_blended'))}")
    return parlay


def _render_top_leans(leans):
    section("Top Model Leans (Diagnostic — Did Not Pass Consensus)")
    if not leans:
        st.caption("No priced leans on this slate.")
        return
    rows = []
    for lean in leans:
        reasons = lean.get("block_reasons") or []
        if isinstance(reasons, str):
            reason_txt = reasons
        else:
            reason_txt = ", ".join(str(r) for r in reasons) or "—"
        rows.append({
            "Selection": lean.get("selection"),
            "Market": lean.get("bet_type"),
            "Odds": format_odds(lean.get("odds")) if lean.get("odds") is not None else "—",
            "Signal A EV": _pct_text(lean.get("ev_a")),
            "Signal B EV": _pct_text(lean.get("ev_b")),
            "Block Reasons": reason_txt,
        })
    st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")


def _render_passed_over(card):
    passed = card.get("passed_over") or []
    if not passed:
        return
    with st.expander(f"Passed Over ({len(passed)})"):
        for pick in passed:
            ev = pick.get("ev_b", pick.get("ev"))
            st.markdown(
                f"**{esc(_clean_display_text(pick.get('selection')) or '—')}** · "
                f"EV {_pct_text(ev)} · {esc(_clean_display_text(pick.get('reason')) or 'filtered')}"
            )


def _hero_meta(card, bankroll_val, sizing_method):
    season = card.get("season")
    week = card.get("week")
    meta = f"Season <b>{esc(season if season is not None else '—')}</b> · Week <b>{esc(week if week is not None else '—')}</b>"
    sz = card.get("sizing") or {}
    method_names = {"growth": "Growth-optimal", "equal": "Equal payout"}
    method_used = sz.get("method_used") or sz.get("method") or sizing_method
    if sz and not sz.get("error"):
        meta += f" · <b>{esc(method_names.get(method_used, method_used))}</b> sizing · <b>${float(bankroll_val):,.0f}</b> bankroll"
        n_legs = len(sz.get("legs") or [])
        mwp = sz.get("min_winners_for_profit")
        if n_legs > 1 and mwp is not None:
            meta += f" · Profitable at <b>{int(mwp)} of {n_legs}</b>"
    return meta


def render_nfl_card_page(render_account_card_fn):
    hero_slot = st.empty()
    hero_slot.markdown(theme.hero_html(
        "Weekly NFL Top +EV Card",
        "Weekly NFL Top +EV Card",
        "Dual-signal consensus picks for the NFL week, sized to your bankroll.",
    ), unsafe_allow_html=True)

    _seed_nfl_controls()

    c1, c2, c3, c4 = st.columns(4, gap="small")
    with c1, ui_card("gdcard_nfl_ctl_bankroll"):
        bankroll_val = st.slider("Bankroll ($)", min_value=20, max_value=500, step=1, key="nfl_card_bankroll")
    with c2, ui_card("gdcard_nfl_ctl_n_picks"):
        n_picks_val = st.slider("Number of bets", min_value=2, max_value=8, step=1, key="nfl_card_n_picks")
    with c3, ui_card("gdcard_nfl_ctl_parlay"):
        parlay_stake_val = st.number_input(
            "Parlay kicker ($)", min_value=0.0, max_value=499.0, step=1.0, key="nfl_card_parlay_stake",
        )
    with c4, ui_card("gdcard_nfl_ctl_min_ev"):
        min_ev_pct_val = st.slider("Minimum EV %", min_value=0, max_value=100, step=1, key="nfl_card_min_ev_pct")

    c5, c6, c7, c8 = st.columns(4, gap="small")
    with c5, ui_card("gdcard_nfl_ctl_sizing"):
        sizing_method_val = st.radio(
            "Sizing method",
            options=["growth", "equal"],
            format_func=lambda x: "Growth-optimal" if x == "growth" else "Equal payout",
            horizontal=True,
            key="nfl_card_sizing_method",
        )
    with c6, ui_card("gdcard_nfl_ctl_whole"):
        whole_dollars_val = st.checkbox("Whole-dollar stakes", key="nfl_card_whole_dollars")
    with c7, ui_card("gdcard_nfl_ctl_diversify"):
        diversify_val = st.checkbox("Max 1 market per game", key="nfl_card_diversify")
    with c8, ui_card("gdcard_nfl_ctl_scope"):
        slate_scope_val = st.radio(
            "Slate",
            options=["week", "today"],
            format_func=lambda s: "All Week" if s == "week" else "Today's Games",
            horizontal=True,
            key="nfl_card_slate_scope",
        )
    skip_qb_val = st.checkbox(
        "Skip games with a questionable starting QB",
        key="nfl_card_skip_questionable_qb",
    )

    _persist_nfl_prefs({
        "bankroll": int(bankroll_val),
        "n_picks": int(n_picks_val),
        "parlay_stake": float(parlay_stake_val),
        "min_ev_pct": int(min_ev_pct_val),
        "sizing_method": str(sizing_method_val),
        "whole_dollars": bool(whole_dollars_val),
        "diversify": bool(diversify_val),
        "slate_scope": str(slate_scope_val),
        "skip_questionable_qb": bool(skip_qb_val),
    })

    col_main, col_side = st.columns([3, 1.1], gap="medium")
    with col_side:
        bal = render_account_card_fn()

    with col_main:
        if parlay_stake_val >= bankroll_val:
            st.error("Parlay kicker must be smaller than the bankroll.")
            return

        refresh_tick = int(st.session_state.get("card_refresh_tick", 0))
        use_saved = refresh_tick == 0
        with st.spinner("Loading the NFL slate..."):
            try:
                scored, src_mode = _get_scored_nfl_slate_cached(refresh_tick, use_saved)
            except Exception as exc:
                st.error(f"Could not score/load the NFL slate: {exc}")
                return
        if not scored:
            st.error("No NFL slate is available.")
            return

        slate_ts = str(scored.get("generated_at") or "")
        try:
            stamp = datetime.fromisoformat(slate_ts.replace("Z", "+00:00"))
            if stamp.tzinfo is not None:
                stamp = stamp.astimezone(_ET)
            slate_ts = stamp.strftime("%I:%M %p ET").lstrip("0")
        except ValueError:
            pass
        st.caption(
            f"Slate scored at {slate_ts} · {scored.get('source', '')}"
            + (" · saved slate (press Refresh to rescan live odds)" if src_mode == "saved" else "")
        )

        try:
            card = assemble_nfl_card(
                scored,
                bankroll=float(bankroll_val),
                parlay_stake=float(parlay_stake_val),
                n_picks=int(n_picks_val),
                min_ev=float(min_ev_pct_val) / 100.0,
                diversify=bool(diversify_val),
                sizing_method=str(sizing_method_val),
                account_balance=bal,
                whole_dollars=bool(whole_dollars_val),
                slate_scope=str(slate_scope_val),
                skip_questionable_qb=bool(skip_qb_val),
            )
        except Exception as exc:
            st.error(f"Could not assemble the NFL card: {exc}")
            return

        picks = card.get("picks") or []
        title = (
            f"Week {card.get('week') or '—'} Top {len(picks)} +EV Card"
            if picks else f"Week {card.get('week') or '—'} NFL Card"
        )
        hero_slot.markdown(theme.hero_html(
            "Weekly NFL Top +EV Card",
            title,
            _hero_meta(card, bankroll_val, sizing_method_val),
        ), unsafe_allow_html=True)

        html_block(_go_live_pills(card.get("go_live_status")))
        if card.get("all_markets_informational"):
            _informational_banner()

        st.caption(
            f"Season {card.get('season') or '—'} · Week {card.get('week') or '—'} · "
            f"{card.get('eligible_count', 0)} of {card.get('candidates_scored', 0)} sides cleared consensus "
            f"at {int(min_ev_pct_val)}% EV"
        )
        _render_slate_strip(card)

        if picks:
            if len(picks) < int(n_picks_val):
                st.info(
                    f"Only {len(picks)} of the {int(n_picks_val)} requested bets cleared the "
                    f"{int(min_ev_pct_val)}% EV floor and the one-market-per-game rule."
                )
            _render_pick_cards(picks, card.get("sizing") or {})
            parlay = _render_sizing_block(card.get("sizing") or {}, bankroll_val)
            sz = card.get("sizing") or {}
            if sz and not sz.get("error"):
                n_entries = len(picks) + (1 if (parlay or {}).get("stake") and len(picks) >= 2 else 0)
                if st.button("Log NFL bets", type="primary", key="log_nfl_bets_btn"):
                    try:
                        added = log_nfl_card_bets(picks, sz)
                        if added:
                            st.success(f"Logged {len(added)} NFL bet(s) ({n_entries} planned): {', '.join(added)}")
                        else:
                            st.info("No new NFL bets logged — those bets are already on the ledger.")
                    except Exception as exc:
                        st.error(f"Could not log NFL bets: {exc}")
        else:
            st.info(
                "0 picks cleared the Dual-Signal consensus gate at the current EV threshold. "
                "Passing is a position — the leans below are diagnostic and did not pass consensus."
            )
            _render_top_leans(card.get("top_leans") or [])

        _render_passed_over(card)


def _eastern_today():
    return datetime.now(_ET).strftime("%Y-%m-%d")


def _best_signal_b_ev(scored, scope, market_filter):
    """Highest Signal B EV among candidates in the active scope and market."""
    evs = []
    for candidate in (scored or {}).get("candidates") or []:
        if not isinstance(candidate, dict):
            continue
        if not _in_team_scope(candidate, scope):
            continue
        if market_filter != "all" and candidate.get("bet_type") != market_filter:
            continue
        number = _optional_float(candidate.get("ev_b"))
        if number is not None:
            evs.append(number)
    return max(evs) if evs else None


def _in_team_scope(item, scope):
    if scope != "today":
        return True
    game_date = item.get("game_date")
    if not game_date and item.get("commence_time"):
        try:
            utc = datetime.fromisoformat(str(item["commence_time"]).replace("Z", "+00:00"))
            game_date = utc.astimezone(_ET).strftime("%Y-%m-%d")
        except Exception:
            game_date = None
    return str(game_date or "") == _eastern_today()


def _market_sides(game, market):
    odds = _as_dict(game.get("odds"))
    home, away = game.get("home_team"), game.get("away_team")
    if market == "moneyline":
        return [
            ("home", home, odds.get("home_moneyline")),
            ("away", away, odds.get("away_moneyline")),
        ]
    if market == "spread":
        line = _optional_float(odds.get("spread_line"))
        if line is None:
            return []
        return [
            ("home", f"{home} {line:+g}", odds.get("home_spread_odds")),
            ("away", f"{away} {-line:+g}", odds.get("away_spread_odds")),
        ]
    line = _optional_float(odds.get("total_line"))
    label = f"{line:g}" if line is not None else ""
    return [
        ("over", f"Over {label}".strip(), odds.get("over_odds")),
        ("under", f"Under {label}".strip(), odds.get("under_odds")),
    ]


def _quote_side(quotes, market, side):
    market_quotes = _as_dict(_as_dict(quotes).get(market))
    side_quote = market_quotes.get(side)
    return side_quote if isinstance(side_quote, dict) else {}


def _fair_line(game, market):
    signal_a = _as_dict(game.get("signal_a"))
    signal_b = _as_dict(game.get("signal_b"))
    if market == "spread":
        return f"Fair margin A {_fmt_signed(signal_a.get('pred_margin'))} · B {_fmt_signed(signal_b.get('pred_margin'))}"
    if market == "total":
        return f"Fair total A {_fmt_num(signal_a.get('pred_total'))} · B {_fmt_num(signal_b.get('pred_total'))}"
    return (
        f"Win prob A {_prob_text(signal_a.get('home_win_prob'))} home · "
        f"B {_prob_text(signal_b.get('home_win_prob'))} home"
    )


def _fmt_signed(value):
    number = _optional_float(value)
    if number is None:
        return "—"
    return f"{number:+.1f}"


def _fmt_num(value):
    number = _optional_float(value)
    if number is None:
        return "—"
    return f"{number:.1f}"


def _render_market_column(game, market, title):
    html_block(f'<div class="gd-label" style="margin-bottom:.3rem">{esc(title)}</div>')
    html_block(f'<div class="gd-muted" style="margin-bottom:.35rem">{esc(_fair_line(game, market))}</div>')
    sides = _market_sides(game, market)
    if not sides:
        st.caption("Not available")
        return
    gate = _as_dict(_as_dict(game.get("consensus")).get(market))
    for side, label, dk_odds in sides:
        qa = _quote_side(game.get("quotes_a"), market, side)
        qb = _quote_side(game.get("quotes_b"), market, side)
        prob_a = qa.get("model_prob", qa.get("p_win"))
        prob_b = qb.get("model_prob", qb.get("p_win"))
        ev_a = qa.get("ev")
        ev_b = qb.get("ev")
        a_pill = pill(f"EV A {_pct_text(ev_a)}", "ev" if (ev_a or 0) > 0 else "neg")
        b_pill = pill(f"EV B {_pct_text(ev_b)}", "ev" if (ev_b or 0) > 0 else "neg")
        chosen = gate.get("side") == side and gate.get("consensus_passed")
        badge = pill("Consensus", "win") if chosen else ""
        html_block(
            f'<div class="gd-row"><span><b>{esc(label)}</b> '
            f'<span class="gd-muted">{esc(format_odds(dk_odds) if dk_odds is not None else "—")}</span></span>'
            f'{badge}</div>'
            f'<div class="gd-muted">A {_prob_text(prob_a)} · B {_prob_text(prob_b)}</div>'
            f'<div class="gd-row" style="margin:.15rem 0 .45rem;gap:.3rem">{a_pill}{b_pill}</div>'
        )


def _divisional(home, away):
    try:
        from model.nfl.config import is_divisional_matchup
        return bool(is_divisional_matchup(home, away))
    except Exception:
        return False


def _render_game_card(game, index, markets):
    home, away = game.get("home_team"), game.get("away_team")
    tags = [format_nfl_weather_badge(game)]
    for warning in format_qb_warning_badges(game.get("qb_flags")):
        tags.append(pill(warning, "warn"))
    if game.get("neutral_site"):
        tags.append(pill("Neutral", "info"))
    if home and away and _divisional(home, away):
        tags.append(pill("Divisional", "info"))
    if str(game.get("status") or "") == "live":
        tags.append(pill("LIVE", "live"))
    with ui_card(f"gdcard_nfl_game_{index}"):
        html_block(
            f'<div class="gd-row" style="margin-bottom:.45rem">'
            f'<span class="gd-name">{esc(away)} @ {esc(home)}</span>'
            f'<span class="gd-muted">{esc(_format_time(game.get("commence_time")))}</span></div>'
            f'<div style="margin-bottom:.45rem">{" ".join(tags)}</div>'
        )
        columns = st.columns(len(markets), gap="small")
        titles = {"moneyline": "Moneyline", "spread": "Spread", "total": "Game Total"}
        for col, market in zip(columns, markets):
            with col, ui_card(f"gdcard_nfl_game_{index}_{market}"):
                _render_market_column(game, market, titles[market])
        with st.expander("Injuries & Diagnostics"):
            injuries = _as_dict(game.get("team_injuries"))
            any_row = False
            for team in (away, home):
                rows = injuries.get(team) or []
                if not rows:
                    st.markdown(f"**{team}**: no injuries reported")
                    continue
                any_row = True
                bits = ", ".join(
                    f"{row.get('player')} ({row.get('status')})"
                    for row in rows if isinstance(row, dict)
                )
                st.markdown(f"**{team}**: {bits or 'no injuries reported'}")
            if not any_row and not injuries:
                st.caption("No injuries reported.")
            flags = format_qb_warning_badges(game.get("qb_flags"))
            if flags:
                st.caption("QB flags: " + ", ".join(flags))
            consensus = _as_dict(game.get("consensus"))
            for market, title in (("moneyline", "Moneyline"), ("spread", "Spread"), ("total", "Total")):
                gate = _as_dict(consensus.get(market))
                if not gate:
                    continue
                reasons = ", ".join(gate.get("block_reasons") or []) or "none"
                passed = "passed" if gate.get("consensus_passed") else "blocked"
                st.caption(f"{title} consensus {passed} ({gate.get('side') or '—'}): {reasons}")


def _consensus_candidates(scored, scope, market_filter):
    rows = []
    for candidate in scored.get("candidates") or []:
        if not isinstance(candidate, dict):
            continue
        if not candidate.get("consensus_passed") or not _positive_ev(candidate):
            continue
        if market_filter != "all" and candidate.get("bet_type") != market_filter:
            continue
        if not _in_team_scope(candidate, scope):
            continue
        rows.append(candidate)
    rows.sort(key=lambda c: _optional_float(c.get("ev_b")) or float("-inf"), reverse=True)
    return rows


def _lean_candidates(scored, scope, market_filter):
    rows = []
    for candidate in scored.get("candidates") or []:
        if not isinstance(candidate, dict) or not _positive_ev(candidate):
            continue
        if market_filter != "all" and candidate.get("bet_type") != market_filter:
            continue
        if not _in_team_scope(candidate, scope):
            continue
        rows.append(candidate)
    rows.sort(key=lambda c: _optional_float(c.get("ev_b")) or float("-inf"), reverse=True)
    return rows[:5]


def render_nfl_team_bets_page(show_bet_dialog_fn):
    section("NFL Team Bets", "Spread, moneyline, and game total — DraftKings via ESPN")
    c_scope, c_market = st.columns(2, gap="small")
    with c_scope:
        scope = st.radio(
            "Scope",
            options=["week", "today"],
            format_func=lambda s: "All Week" if s == "week" else "Today's Games",
            horizontal=True,
            key="nfl_team_slate_scope",
        )
    with c_market:
        market_filter = st.radio(
            "Market",
            options=["all", "spread", "total", "moneyline"],
            format_func=lambda s: {"all": "All", "spread": "Spread", "total": "Total", "moneyline": "Moneyline"}[s],
            horizontal=True,
            key="nfl_team_market_filter",
        )

    refresh_tick = int(st.session_state.get("card_refresh_tick", 0))
    try:
        scored, _src = _get_scored_nfl_slate_cached(refresh_tick, refresh_tick == 0)
    except Exception as exc:
        st.error(f"Could not load the NFL slate: {exc}")
        return
    scored = scored or {}
    games = [g for g in (scored.get("games") or []) if isinstance(g, dict) and _in_team_scope(g, scope)]
    games.sort(key=lambda g: str(g.get("commence_time") or ""))
    slate = [g for g in (scored.get("slate") or []) if isinstance(g, dict) and _in_team_scope(g, scope)]
    consensus = _consensus_candidates(scored, scope, market_filter)
    best = _best_signal_b_ev(scored, scope, market_filter)
    upcoming = sum(1 for g in slate if g.get("status") != "live")
    live = sum(1 for g in slate if g.get("status") == "live")

    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Games on Slate", len(slate) or len(games))
    k2.metric("Consensus +EV Plays", len(consensus))
    k3.metric("Best Signal B EV", _pct_text(best) if best is not None else "None")
    k4.metric("Upcoming / Live", f"{upcoming} / {live}")

    html_block(_go_live_pills(scored.get("go_live_status")))
    go_live = scored.get("go_live_status") or {}
    informational = True
    if go_live:
        for market in ("spread", "total", "moneyline"):
            verdict = str(_as_dict(go_live.get(market)).get("verdict") or "INFORMATIONAL-ONLY").upper()
            if verdict == "GO-LIVE":
                informational = False
    if informational:
        st.caption("INFORMATIONAL-ONLY — closing-line backtest gate not yet cleared. Track these for CLV, not staking.")

    markets = ["moneyline", "spread", "total"] if market_filter == "all" else [market_filter]
    col_games, col_recs = st.columns([2.2, 1], gap="medium")
    with col_games:
        section("Matchups", "Sorted by kickoff")
        if not games:
            st.info("No NFL games in this scope.")
        for index, game in enumerate(games):
            _render_game_card(game, index, markets)

    with col_recs:
        if consensus:
            section("Consensus +EV Plays")
            shown = consensus
        else:
            section("Top Model Leans (Diagnostic)")
            st.caption("No side cleared the Dual-Signal consensus gate.")
            shown = _lean_candidates(scored, scope, market_filter)
        if not shown:
            st.info("No plays to show for this filter.")
        games_by_id = {g.get("game_id"): g for g in games}
        for index, candidate in enumerate(shown[:8]):
            ev_b = candidate.get("ev_b", candidate.get("ev"))
            with ui_card(f"gdcard_nfl_rec_{index}"):
                html_block(
                    f'<div class="gd-name">{esc(candidate.get("selection"))}</div>'
                    f'<div class="gd-muted">{esc(_clean_display_text(candidate.get("matchup")))} · '
                    f'{esc(str(candidate.get("bet_type") or ""))} · '
                    f'{esc(format_odds(candidate.get("odds")))}</div>'
                    f'<div class="gd-row" style="margin:.35rem 0 .5rem">'
                    f'{pill("Signal A " + _pct_text(candidate.get("ev_a")), "info")}'
                    f'{pill("Signal B " + _pct_text(ev_b), "ev" if (ev_b or 0) > 0 else "neg")}'
                    f'</div>'
                )
                if st.button("➕ Add to My Bets", key=f"add_nfl_team_{candidate.get('id') or index}", width="stretch"):
                    game = games_by_id.get(candidate.get("nfl_game_id") or candidate.get("game_id"))
                    show_bet_dialog_fn(build_nfl_dialog_bet_info(candidate, game))


NFL_PROP_DISPLAY_TYPES = (
    "Passing Yards",
    "Rushing Yards",
    "Receiving Yards",
    "Receptions",
    "Passing TDs",
    "Anytime TD",
)

_PROP_HEALTHY_INJURY = {"", "active", "healthy", "probable", "none", "ok", "false", "note"}


def _prop_ev_value(row):
    row = _as_dict(row)
    for key in ("ev", "model_ev", "best_ev"):
        number = _optional_float(row.get(key))
        if number is not None:
            return number
    candidates = []
    over_ev = _optional_float(row.get("over_ev"))
    if over_ev is not None:
        candidates.append(over_ev)
    if not row.get("over_only"):
        under_ev = _optional_float(row.get("under_ev"))
        if under_ev is not None:
            candidates.append(under_ev)
    return max(candidates) if candidates else None


def _prop_side(row):
    row = _as_dict(row)
    side = str(row.get("side") or row.get("best_side") or "").strip().lower()
    if side in ("over", "under"):
        return side
    ev_over = _optional_float(row.get("over_ev"))
    ev_under = _optional_float(row.get("under_ev"))
    if row.get("over_only") or (ev_under is None and ev_over is not None):
        return "over"
    if ev_over is not None and ev_under is not None:
        return "over" if ev_over >= ev_under else "under"
    return None


def _prop_prob_value(row):
    row = _as_dict(row)
    side = _prop_side(row)
    if side == "over":
        prob = _optional_float(row.get("p_over"))
        if prob is not None:
            return prob
    elif side == "under":
        prob = _optional_float(row.get("p_under"))
        if prob is not None:
            return prob
    prob = _optional_float(row.get("model_prob"))
    if prob is not None:
        return prob
    return _optional_float(row.get("p_over"))


def _prop_fair_odds(row):
    row = _as_dict(row)
    side = _prop_side(row)
    if side == "over":
        fair = _optional_float(row.get("fair_over_odds"))
        if fair is not None:
            return fair
    elif side == "under":
        fair = _optional_float(row.get("fair_under_odds"))
        if fair is not None:
            return fair
    fair = _optional_float(row.get("fair_odds"))
    if fair is not None:
        return fair
    return _optional_float(row.get("fair_over_odds"))


def _prop_is_over_only(row):
    row = _as_dict(row)
    return bool(row.get("over_only")) or str(row.get("prop_type") or "") == "Anytime TD"


def _prop_threshold_odds(row, side=None):
    """Finite ``min_profitable_<side>_odds`` for ``side`` (default: row's side).

    Over-only markets (e.g. Anytime TD) have no Under to bet, so the Under
    threshold the predictor still emits is never shown.
    """
    row = _as_dict(row)
    side = str(side or _prop_side(row) or "").strip().lower()
    if side not in ("over", "under"):
        return None
    if side == "under" and _prop_is_over_only(row):
        return None
    value = _optional_float(row.get(f"min_profitable_{side}_odds"))
    if value is None or not math.isfinite(value):
        return None
    return value


def _prop_threshold_text(row, side=None):
    """``bet if better than -130`` for one side, or ``""`` when unknown."""
    value = _prop_threshold_odds(row, side=side)
    if value is None:
        return ""
    return f"bet if better than {_fmt_american_odds(value)}"


def _prop_thresholds_text(row):
    """Both-sides threshold text (each missing side omitted), or ``""``."""
    row = _as_dict(row)
    parts = []
    for side in ("over", "under"):
        text = _prop_threshold_text(row, side=side)
        if text:
            parts.append(f"{side.title()}: {text}")
    return " · ".join(parts)


def _prop_threshold_beats(entered_odds, threshold_odds):
    """True/False when ``entered`` is at least as good as ``threshold``.

    Compared via decimal odds (higher payout is better); equal counts as
    beats. Returns None when either price is missing/non-finite/invalid.
    """
    entered = _optional_float(entered_odds)
    threshold = _optional_float(threshold_odds)
    if entered is None or threshold is None:
        return None
    if not math.isfinite(entered) or not math.isfinite(threshold):
        return None
    if abs(entered) < 100 or abs(threshold) < 100:
        return None
    entered_dec = american_to_decimal(entered)
    threshold_dec = american_to_decimal(threshold)
    if entered_dec is None or threshold_dec is None:
        return None
    return entered_dec >= threshold_dec - 1e-12


def _prop_threshold_verdict(row, side, entered_odds):
    """``(beats, text)`` for the log form; ``(None, "")`` when no verdict."""
    threshold = _prop_threshold_odds(row, side=side)
    if threshold is None:
        return None, ""
    beats = _prop_threshold_beats(entered_odds, threshold)
    if beats is None:
        return None, ""
    formatted = _fmt_american_odds(threshold)
    if beats:
        return True, f"✓ Beats the model's threshold ({formatted})"
    return False, (
        f"✗ Worse than the model's threshold ({formatted}): "
        "below the model's minimum-EV price"
    )


def _prop_threshold_check_text(row, side, entered_odds):
    """Immediate log-form verdict text for ``entered_odds`` vs the side threshold."""
    return _prop_threshold_verdict(row, side, entered_odds)[1]


def _prop_book_odds(row):
    row = _as_dict(row)
    if _prop_is_fair_only(row):
        return None
    odds = _optional_float(row.get("odds"))
    if odds is None:
        odds = _optional_float(row.get("price"))
    if odds is None:
        side = _prop_side(row)
        if side in ("over", "under"):
            odds = _optional_float(row.get(f"{side}_price"))
    return odds


def _prop_is_fair_only(row):
    row = _as_dict(row)
    if str(row.get("pricing_mode") or "").strip().upper() == "FAIR_ODDS_ONLY":
        return True
    return "[FAIR" in str(row.get("pricing_badge") or "").upper()


def _prop_is_estimated(row):
    row = _as_dict(row)
    if str(row.get("pricing_mode") or "").strip().upper() == "ESTIMATED_MAIN_ODDS":
        return True
    if "[EST" in str(row.get("pricing_badge") or "").upper():
        return True
    value = row.get("odds_estimated")
    if isinstance(value, str):
        return value.strip().lower() in ("true", "1", "yes", "y", "t")
    return bool(value)


def _prop_target_id(row):
    """Stable short id for one log-form target (widget keys / ladder keys)."""
    row = _as_dict(row)
    bet_id = _clean_display_text(row.get("bet_id")) or _clean_display_text(row.get("id"))
    if bet_id:
        base = f"bet:{bet_id}"
    else:
        player = (
            _clean_display_text(row.get("player_name"))
            or _clean_display_text(row.get("player_display_name"))
            or _clean_display_text(row.get("name"))
        )
        base = "|".join([
            _clean_display_text(row.get("nfl_game_id") or row.get("game_id")),
            player,
            _clean_display_text(row.get("prop_type")),
            _clean_display_text(row.get("display_line")) or str(row.get("line") or ""),
            str(_prop_side(row) or ""),
        ])
    return hashlib.sha1(base.encode("utf-8", "ignore")).hexdigest()[:12]


def _prop_real_book_odds(row, side=None):
    """Real (non-estimated) book price for ``side``; None when there is none.

    Only a ``LIVE_BOOK_ODDS`` row (or, when no pricing mode is recorded, a
    row carrying ``best_<side>_book``) counts as a real quote. The generic
    ``odds``/``price`` fields are only trusted on the row's own side.
    """
    row = _as_dict(row)
    if _prop_is_estimated(row) or _prop_is_fair_only(row):
        return None
    side = str(side or _prop_side(row) or "").strip().lower()
    if side not in ("over", "under"):
        return None
    mode = str(row.get("pricing_mode") or "").strip().upper()
    best_book = _clean_display_text(row.get(f"best_{side}_book"))
    if mode:
        if mode != "LIVE_BOOK_ODDS":
            return None
    elif not best_book:
        return None
    for key in (f"best_{side}_price", f"{side}_price"):
        price = _optional_float(row.get(key))
        if price is not None:
            return price
    if side == _prop_side(row):
        for key in ("odds", "price"):
            price = _optional_float(row.get(key))
            if price is not None:
                return price
    return None


def _prop_real_book_name(row, side=None):
    """``best_<side>_book`` for a real quote on ``side``; never the generic book."""
    row = _as_dict(row)
    if _prop_real_book_odds(row, side) is None:
        return ""
    side = str(side or _prop_side(row) or "").strip().lower()
    return _clean_display_text(row.get(f"best_{side}_book"))


def _prop_is_go_live_real(row):
    row = _as_dict(row)
    if _prop_is_estimated(row) or _prop_is_fair_only(row):
        return False
    if row.get("is_informational"):
        return False
    if str(row.get("model_status") or "").strip().upper() != "GO-LIVE":
        return False
    mode = str(row.get("pricing_mode") or "").strip().upper()
    if mode and mode != "LIVE_BOOK_ODDS":
        return False
    return "[INFO" not in str(row.get("pricing_badge") or "").upper()


def _prop_ev_pill(row):
    """EV pill: neutral for estimated/fair/info-only, green/red only if real GO-LIVE."""
    row = _as_dict(row)
    ev_value = _prop_ev_value(row)
    if _prop_is_fair_only(row) or ev_value is None:
        return pill("EV —", "info")
    if _prop_is_go_live_real(row):
        return pill(f"EV {_pct_text(ev_value)}", "ev" if ev_value > 0 else "neg")
    return pill(f"est. EV {_pct_text(ev_value)}", "info")


def _prop_ev_text(row):
    """Table EV text matching the pill: ``est. +x%`` for estimated /
    info-only rows, plain ``+x%`` only for a real GO-LIVE quote."""
    row = _as_dict(row)
    ev_value = _prop_ev_value(row)
    if ev_value is None or _prop_is_fair_only(row):
        return "—"
    text = _pct_text(ev_value)
    if _prop_is_go_live_real(row):
        return text
    return f"est. {text}"


def _prop_injury_status(row):
    row = _as_dict(row)
    status = row.get("injury_status") or row.get("report_status")
    if status is None:
        status = row.get("status")
        # Bare game-status enums (STATUS_SCHEDULED, ...) are not injuries.
        if isinstance(status, str) and status.strip().lower().startswith("status "):
            return None
    text = _clean_display_text(status)
    if not text or text.lower() in _PROP_HEALTHY_INJURY:
        return None
    return text


def nfl_prop_badges(row):
    """Plain-text badges for one prop pick (the UI wraps them in pills)."""
    row = _as_dict(row)
    badges = []
    status = str(row.get("model_status") or "").strip().upper()
    badge_txt = str(row.get("pricing_badge") or "").upper()
    if row.get("is_informational") or status != "GO-LIVE" or "[INFO" in badge_txt:
        badges.append("INFO-ONLY")
    if _prop_is_fair_only(row):
        badges.append("[FAIR ODDS ONLY]")
    elif _prop_is_estimated(row):
        badges.append("Est. odds")
    injury = _prop_injury_status(row)
    if injury:
        badges.append(injury)
    if row.get("over_only") or str(row.get("prop_type") or "") == "Anytime TD":
        badges.append("Over-only")
    return badges


def _prop_matchup_label(row):
    row = _as_dict(row)
    matchup = _clean_display_text(row.get("matchup"))
    if matchup:
        return matchup
    team = _clean_display_text(row.get("team"))
    opponent = _clean_display_text(row.get("opponent"))
    if team and opponent:
        return f"{team} vs {opponent}"
    home = _clean_display_text(row.get("home_team"))
    away = _clean_display_text(row.get("away_team"))
    if home and away:
        return f"{away} @ {home}"
    if team:
        return team
    return ""


def _prop_line_label(row):
    row = _as_dict(row)
    display = _clean_display_text(row.get("display_line"))
    if display:
        return display
    line = _optional_float(row.get("line"))
    if line is None:
        return "—"
    return f"{line:g}"


def format_nfl_prop_row(row):
    """Display strings for one prop pick/row (table columns and card text)."""
    row = _as_dict(row)
    player = (
        _clean_display_text(row.get("player_name"))
        or _clean_display_text(row.get("player_display_name"))
        or _clean_display_text(row.get("name"))
        or "Player"
    )
    team = _clean_display_text(row.get("team"))
    opponent = _clean_display_text(row.get("opponent"))
    versus = f"{team} vs {opponent}" if team and opponent else _prop_matchup_label(row)
    side = _prop_side(row)
    fair = _prop_fair_odds(row)
    book = _prop_book_odds(row)
    if book is None:
        book_txt = "—"
    else:
        book_txt = format_odds(book) + (" (est.)" if _prop_is_estimated(row) else "")
    badges = nfl_prop_badges(row)
    return {
        "Player": _clean_display_text(player) or "Player",
        "Team vs Opp": _clean_display_text(versus) or "—",
        "Prop Type": _clean_display_text(row.get("prop_type")) or "—",
        "Line": _prop_line_label(row),
        "Side": side.title() if side else "—",
        "Model Prob": _prob_text(_prop_prob_value(row)),
        "Fair Odds": format_odds(fair) if fair is not None else "—",
        "Book Odds": book_txt,
        "Bet If Better Than": _prop_threshold_text(row) or "—",
        "EV": _pct_text(_prop_ev_value(row)),
        "Badges": ", ".join(badges) if badges else "—",
    }


def sort_nfl_prop_rows(rows):
    def _key(row):
        ev = _prop_ev_value(row)
        prob = _prop_prob_value(row)
        return (
            -(ev if ev is not None else float("-inf")),
            -(prob if prob is not None else float("-inf")),
            str(_as_dict(row).get("player_name") or ""),
        )

    return sorted([r for r in (rows or []) if isinstance(r, dict)], key=_key)


def filter_nfl_prop_rows(rows, prop_types=None, game=None, min_ev=0.0, hide_questionable=False):
    """Filter prop rows by type / game label / minimum EV / questionable status."""
    wanted_types = {str(t) for t in (prop_types or []) if str(t).strip()}
    game_txt = str(game or "").strip().lower()
    if game_txt in ("", "all games", "all"):
        game_txt = ""
    floor = _optional_float(min_ev) or 0.0
    out = []
    for row in rows or []:
        if not isinstance(row, dict):
            continue
        if wanted_types and str(row.get("prop_type") or "") not in wanted_types:
            continue
        if game_txt and game_txt not in _prop_matchup_label(row).lower():
            continue
        if floor > 0:
            ev = _prop_ev_value(row)
            if ev is None or ev < floor:
                continue
        if hide_questionable:
            status = _prop_injury_status(row)
            if status and "questionable" in status.lower():
                continue
        out.append(row)
    return out


def _season_week_from_bet(bet):
    if not isinstance(bet, dict):
        return None
    season = _optional_float(bet.get("season"))
    week = _optional_float(bet.get("week"))
    if season is None or week is None:
        for key in ("nfl_game_id", "game_id", "canonical_game_id"):
            match = re.search(r"(\d{4})_(\d{1,2})_[A-Za-z]{2,3}_[A-Za-z]{2,3}",
                              str(bet.get(key) or ""))
            if match:
                if season is None:
                    season = float(match.group(1))
                if week is None:
                    week = float(match.group(2))
                break
    if season is None or week is None:
        return None
    return int(season), int(week)


def compute_nfl_prop_week_stake(bets, season, week):
    """Sum stakes of NFL ``player_prop`` bets in one season+week (any status)."""
    season_num = _optional_float(season)
    week_num = _optional_float(week)
    if season_num is None or week_num is None:
        return 0.0
    target = (int(season_num), int(week_num))
    total = 0.0
    for bet in bets or []:
        if not isinstance(bet, dict):
            continue
        if str(bet.get("sport") or "").strip().lower() != "nfl":
            continue
        if bet.get("bet_type") != "player_prop":
            continue
        if _season_week_from_bet(bet) != target:
            continue
        total += _optional_float(bet.get("stake")) or 0.0
    return round(total, 2)


def load_existing_nfl_prop_week_stake(season, week):
    """Existing-week stake from the shared ledger (read-only)."""
    try:
        ledger = daily_bet_tracker.load_ledger()
    except Exception:
        return 0.0
    bets = []
    if isinstance(ledger, dict):
        bets = ledger.get("bets") or []
    elif isinstance(ledger, list):
        bets = ledger
    return compute_nfl_prop_week_stake(bets, season, week)


def _load_saved_nfl_props_slate(path=None, max_age_minutes=30, now=None, allow_stale=False):
    """Load ``NFL_SCORED_PROPS_PATH``; stale/corrupt files return None unless allowed."""
    slate_path = path or NFL_SCORED_PROPS_PATH
    if not slate_path or not os.path.exists(slate_path):
        return None
    try:
        with open(slate_path, encoding="utf-8") as handle:
            slate = json.load(handle)
    except (OSError, ValueError):
        return None
    if not isinstance(slate, dict) or not slate:
        return None
    if allow_stale:
        return slate
    try:
        generated = datetime.fromisoformat(str(slate.get("generated_at") or "").replace("Z", "+00:00"))
    except ValueError:
        return None
    if generated.tzinfo is None:
        generated = generated.replace(tzinfo=timezone.utc)
    current = now or datetime.now(timezone.utc)
    if current.tzinfo is None:
        current = current.replace(tzinfo=timezone.utc)
    age_minutes = (current - generated).total_seconds() / 60.0
    if age_minutes < 0 or age_minutes > float(max_age_minutes):
        return None
    return slate


@st.cache_data(show_spinner=False, max_entries=8)
def _score_nfl_props_live_cached(refresh_nonce):
    """Live ESPN scoring for one explicit Refresh click. No TTL: a nonce
    result never expires silently — re-scoring needs a new Refresh click
    (which mints a new nonce). The cache is process-global, so keying on
    the bare integer tick would leak one session's slate into the next
    session's first Refresh (both sessions tick 1); the per-click nonce
    is unique across sessions."""
    scored = score_nfl_props_slate(save_snapshots=False)
    try:
        save_nfl_scored_props(scored)
    except Exception:
        pass
    return scored, "fresh", None


def _get_scored_nfl_props_cached(
    refresh_tick=0, use_saved=False, saved_only=False, refresh_nonce=None,
):
    """Saved slate first on tick 0; live ESPN scoring only after a Refresh.

    Returns ``(slate, mode, error)`` where mode is ``saved``, ``saved-stale``,
    ``fresh`` or ``none``. ``saved_only=True`` never touches the network
    (the AI Analyst page). Live scoring never writes DB snapshots
    (``save_snapshots=False``); it only refreshes the saved JSON slate.
    Saved slates are read from disk each call (cheap); only live results
    are cached, keyed by the per-click ``refresh_nonce`` (minted in
    session_state on each Refresh click) with no TTL, so reruns without
    a click reuse the nonce's result and a new session's first click
    always re-scores. A legacy integer tick (or a nonce passed as the
    first argument) is still accepted for older callers/stubs.
    """
    nonce = str(refresh_nonce or "").strip()
    if isinstance(refresh_tick, str):
        nonce = nonce or refresh_tick.strip()
        tick = 1 if nonce else 0
    else:
        try:
            tick = int(refresh_tick or 0)
        except (TypeError, ValueError):
            tick = 0
    if saved_only or (not nonce and tick == 0):
        fresh = _load_saved_nfl_props_slate()
        if fresh is not None:
            return fresh, "saved", None
        stale = _load_saved_nfl_props_slate(allow_stale=True)
        return stale, ("saved-stale" if stale is not None else "none"), None
    if use_saved and not nonce:
        fresh = _load_saved_nfl_props_slate()
        if fresh is not None:
            return fresh, "saved", None
    try:
        return _score_nfl_props_live_cached(nonce or f"tick:{tick}")
    except Exception as exc:
        stale = _load_saved_nfl_props_slate(allow_stale=True)
        if stale is not None:
            return stale, "saved-stale", str(exc)
        raise


def _prop_slate_cache_key(scored):
    try:
        payload = json.dumps(
            scored if isinstance(scored, dict) else {}, sort_keys=True,
            default=str, separators=(",", ":"),
        )
    except (TypeError, ValueError):
        payload = repr(scored)
    return hashlib.sha256(payload.encode("utf-8", "ignore")).hexdigest()


def _prop_card_time_bucket(now=None, time_bucket=None):
    """``(bucket, bucket_datetime)`` for the minute containing ``now``.

    The bucket start is passed to the assembler as ``now`` so its kickoff
    gate uses the bucket time consistently with the cache key.
    """
    if time_bucket is not None:
        try:
            bucket = int(time_bucket)
        except (TypeError, ValueError):
            bucket = int(time.time() // 60)
        return bucket, datetime.fromtimestamp(bucket * 60, tz=timezone.utc)
    if now is None:
        stamp = time.time()
    elif isinstance(now, datetime):
        if now.tzinfo is None:
            now = now.replace(tzinfo=timezone.utc)
        stamp = now.timestamp()
    elif isinstance(now, str):
        try:
            parsed = datetime.fromisoformat(now.replace("Z", "+00:00"))
        except ValueError:
            stamp = time.time()
        else:
            if parsed.tzinfo is None:
                parsed = parsed.replace(tzinfo=timezone.utc)
            stamp = parsed.timestamp()
    else:
        try:
            stamp = float(now)
        except (TypeError, ValueError):
            stamp = time.time()
    bucket = int(stamp // 60)
    return bucket, datetime.fromtimestamp(bucket * 60, tz=timezone.utc)


@st.cache_data(show_spinner=False, max_entries=32)
def _assemble_nfl_prop_card_cached(
    _slate, slate_hash, bankroll, max_picks, min_ev, skip_questionable,
    existing_week_stake, time_bucket, now_iso,
):
    """Assemble from the slate passed directly (``_slate`` is excluded
    from hashing by Streamlit; ``slate_hash`` is the hashed identity).
    ``time_bucket``/``now_iso`` keep the card from going stale across
    kickoff: a new minute bucket re-assembles with the bucket's now."""
    slate = _slate if isinstance(_slate, dict) else {}
    return assemble_nfl_prop_card(
        slate,
        bankroll=float(bankroll),
        max_picks=int(max_picks),
        min_ev=float(min_ev),
        skip_questionable=bool(skip_questionable),
        existing_week_stake=float(existing_week_stake or 0.0),
        now=now_iso,
    )


def _get_nfl_prop_card_cached(
    scored, bankroll=100.0, max_picks=20, min_ev=0.0,
    skip_questionable=False, existing_week_stake=0.0,
    now=None, time_bucket=None,
):
    """Assemble a prop card, cached on (slate hash, card params, time
    bucket). The slate itself is passed into the cached function, so
    there is no shared registry an eviction could race."""
    slate = scored if isinstance(scored, dict) else {}
    slate_hash = _prop_slate_cache_key(slate)
    bucket, bucket_dt = _prop_card_time_bucket(now=now, time_bucket=time_bucket)
    return _assemble_nfl_prop_card_cached(
        slate,
        slate_hash,
        float(bankroll if bankroll is not None else 100.0),
        int(max_picks or 20),
        float(min_ev or 0.0),
        bool(skip_questionable),
        float(existing_week_stake or 0.0),
        int(bucket),
        bucket_dt.isoformat(),
    ) or {}


def build_nfl_prop_card_rows(card):
    """Actionable picks, then priced leans, then fair-odds targets (copies)."""
    card = _as_dict(card)
    rows = []
    for tier in ("actionable_picks", "priced_leans", "fair_odds_shopping"):
        for row in card.get(tier) or []:
            if isinstance(row, dict):
                copied = dict(row)
                copied.setdefault("_tier", tier)
                rows.append(copied)
    return rows


def unique_nfl_prop_games(rows, slate=None):
    labels = []
    seen = set()
    slate = _as_dict(slate)
    for game in slate.get("slate") or []:
        if isinstance(game, dict):
            label = _prop_matchup_label(game)
            if label and label not in seen:
                seen.add(label)
                labels.append(label)
    for row in rows or []:
        label = _prop_matchup_label(row)
        if label and label not in seen:
            seen.add(label)
            labels.append(label)
    return labels


def format_alt_line_ladder_rows(ladder):
    """One display row per rung of an alt-line ladder."""
    ladder = _as_dict(ladder)
    out = []
    for rung in ladder.get("rungs") or []:
        if not isinstance(rung, dict):
            continue
        fair = _optional_float(rung.get("fair_over_odds"))
        book = None if _prop_is_fair_only(rung) else (
            _optional_float(rung.get("over_price")) if _prop_side(rung) == "over"
            else _optional_float(rung.get("under_price")) if _prop_side(rung) == "under" else None
        )
        if book is None:
            book = _prop_book_odds(rung)
        out.append({
            "Line": _prop_line_label(rung),
            "Side": str(rung.get("best_side") or _prop_side(rung) or "—").title(),
            "P(Over)": _prob_text(rung.get("p_over")),
            "Fair Odds": format_odds(fair) if fair is not None else "—",
            "Book Odds": (format_odds(book) + (" (est.)" if _prop_is_estimated(rung) else ""))
            if book is not None else "—",
            "Bet If Better Than": _prop_threshold_text(rung) or "—",
            "EV": _prop_ev_text(rung),
            "Badge": ", ".join(nfl_prop_badges(rung)) or "—",
        })
    return out


def log_nfl_prop_from_row(row, stake, bankroll, odds=None, bookmaker=None, side=None):
    """Build + log one NFL prop bet. Returns ``(ok, message)``; never raises.

    ``bankroll`` is always forwarded explicitly to ``log_nfl_prop_bet`` so the
    kickoff gate and the 25%-of-bankroll weekly exposure cap are enforced
    against the account balance the dashboard already shows.
    """
    if bankroll is None:
        return False, (
            "Account balance is not set — set it in the account card first, "
            "then log the NFL prop bet."
        )
    try:
        record = build_nfl_prop_bet_record(
            row, stake, side=side, odds=odds, bookmaker=bookmaker or None,
        )
    except ValueError as exc:
        return False, str(exc)
    except Exception as exc:  # defensive: the dashboard must not crash on a log attempt
        return False, f"Could not build the NFL prop bet: {exc}"
    try:
        added = log_nfl_prop_bet(record, bankroll=bankroll)
    except ValueError as exc:
        return False, str(exc)
    except Exception as exc:
        return False, f"Could not log the NFL prop bet: {exc}"
    selection = record.get("selection") or "NFL prop"
    if added:
        return True, f"Logged {selection} — ${float(record.get('stake') or stake):,.2f} at {format_odds(record.get('odds'))}."
    return True, f"{selection} is already on the ledger — no duplicate logged."


def _prop_go_live_pills(go_live_markets):
    bits = []
    for market in sorted(go_live_markets or {}):
        verdict = str((go_live_markets or {}).get(market) or "INFORMATIONAL-ONLY")
        kind = "win" if verdict.upper() == "GO-LIVE" else "warn"
        bits.append(pill(f"{market}: {verdict}", kind))
    return " ".join(bits)


def _prop_informational_banner():
    st.warning(
        "INFORMATIONAL-ONLY — all NFL prop markets are currently INFORMATIONAL "
        "(no historical prop lines to validate ROI). Stakes on this card are $0; "
        "ESPN main-line prices are estimated (-115/-115) unless a real quote exists. "
        "Use these leans for tracking and price shopping, not real-money staking."
    )
    st.caption(
        "Bet if better than = the worst price at which the model still sees an "
        "edge. Check your book: if its price is equal or better (e.g. -120 beats "
        "-130, +110 beats +100), the bet clears the model's minimum EV."
    )


def _format_prop_timestamp(value):
    text = _clean_display_text(value)
    if not text:
        return "—"
    try:
        stamp = datetime.fromisoformat(text.replace("Z", "+00:00"))
        if stamp.tzinfo is not None:
            stamp = stamp.astimezone(_ET)
        return stamp.strftime("%I:%M %p ET").lstrip("0")
    except Exception:
        return text


def _slate_season_week(slate):
    """``(season, week)`` ints (either may be None) for a slate dict."""
    slate = _as_dict(slate)
    season = _optional_float(slate.get("season"))
    week = _optional_float(slate.get("week"))
    if season is None or week is None:
        for key in ("props", "games", "slate", "candidates"):
            for row in slate.get(key) or []:
                if not isinstance(row, dict):
                    continue
                found = _season_week_from_bet(row)
                if found:
                    if season is None:
                        season = float(found[0])
                    if week is None:
                        week = float(found[1])
                    break
            if season is not None and week is not None:
                break
    return (
        int(season) if season is not None else None,
        int(week) if week is not None else None,
    )


def _saved_prop_slate_stale_reason(slate, current_season=None, current_week=None, now=None):
    """Reason a saved prop slate must not be used as AI context, else None.

    Stale means generated more than 24 hours ago (or unparseable/future),
    or its season/week differs from the current NFL week when both are
    known. A slate with no timestamp and no known current week is not
    declared stale on those grounds alone.
    """
    slate = _as_dict(slate)
    if not slate:
        return "no saved prop slate"
    generated_text = _clean_display_text(slate.get("generated_at"))
    if generated_text:
        try:
            generated = datetime.fromisoformat(generated_text.replace("Z", "+00:00"))
        except ValueError:
            return "saved prop slate has an unreadable timestamp"
        if generated.tzinfo is None:
            generated = generated.replace(tzinfo=timezone.utc)
        current = now or datetime.now(timezone.utc)
        if isinstance(current, str):
            try:
                current = datetime.fromisoformat(current.replace("Z", "+00:00"))
            except ValueError:
                current = datetime.now(timezone.utc)
        if current.tzinfo is None:
            current = current.replace(tzinfo=timezone.utc)
        age_seconds = (current - generated).total_seconds()
        if age_seconds < 0:
            return "saved prop slate timestamp is in the future"
        if age_seconds > 24 * 60 * 60:
            return "saved prop slate is older than 24 hours"
    slate_season, slate_week = _slate_season_week(slate)
    cur_season = _optional_float(current_season)
    cur_week = _optional_float(current_week)
    if cur_season is not None:
        cur_season = int(cur_season)
    if cur_week is not None:
        cur_week = int(cur_week)
    if slate_season is not None and cur_season is not None and slate_season != cur_season:
        return (
            f"saved prop slate is for season {slate_season}, "
            f"not the current season {cur_season}"
        )
    if slate_week is not None and cur_week is not None and slate_week != cur_week:
        return (
            f"saved prop slate is for week {slate_week}, "
            f"not the current week {cur_week}"
        )
    return None


def _clear_prop_log_form_state(target_id=None):
    """Drop the log target and the per-target form widget values.

    With ``target_id``, only that target's widgets are dropped; without,
    every ``nfl_prop_log_*`` widget key is dropped. Only call this in a
    run before that target's widgets are instantiated (e.g. from
    ``_flush_pending_prop_log_clear`` at the top of the next run, or
    when a Log-bet button opens a new target).
    """
    st.session_state.pop("nfl_prop_log_target", None)
    suffix = f"_{target_id}" if target_id else None
    for key in list(st.session_state.keys()):
        key_text = str(key)
        if key_text.startswith("nfl_prop_log_") and (
            suffix is None or suffix in key_text
        ):
            st.session_state.pop(key, None)


def _flush_pending_prop_log_clear():
    """Apply a deferred form reset from a completed/cancelled log.

    Widget values cannot be deleted in the run that instantiated them,
    so the submit handler only drops the (non-widget) target and parks
    the target id here; the top of the next run — before any log-form
    widget is instantiated — drops that target's widget keys.
    """
    target_id = st.session_state.pop("_nfl_prop_log_pending_clear", None)
    if target_id:
        _clear_prop_log_form_state(str(target_id))


def _render_nfl_prop_log_form(row, bankroll):
    row = _as_dict(row)
    _flush_pending_prop_log_clear()
    section("Log NFL prop bet")
    with ui_card("gdcard_nfl_prop_log"):
        display = format_nfl_prop_row(row)
        thresholds_text = _prop_thresholds_text(row)
        html_block(
            f'<div class="gd-name">{esc(display["Player"])}</div>'
            f'<div class="gd-muted">{esc(display["Prop Type"])} {esc(display["Line"])} · '
            f'{esc(display["Side"])} · {esc(display["Team vs Opp"])} · '
            f'Model {esc(display["Model Prob"])} · Fair {esc(display["Fair Odds"])}'
            + (f' · {esc(thresholds_text)}' if thresholds_text else "")
            + f'</div>'
            f'<div class="gd-muted" style="margin:.25rem 0 .5rem">'
            f'{" ".join(pill(b, "warn") for b in nfl_prop_badges(row))}</div>'
        )
        # Every widget is keyed on the target (and, for price/book, the
        # chosen side), so switching rows — or flipping side — can never
        # inherit the previous row's/side's stake, odds, book, or side.
        target_id = _prop_target_id(row)
        for key in list(st.session_state.keys()):
            key_text = str(key)
            if key_text.startswith("nfl_prop_log_") \
                    and key_text != "nfl_prop_log_target" \
                    and f"_{target_id}" not in key_text:
                st.session_state.pop(key, None)
        side_options = ["over"] if row.get("over_only") else ["over", "under"]
        current_side = _prop_side(row) or "over"
        if len(side_options) > 1:
            side = st.selectbox(
                "Side", side_options, index=side_options.index(current_side)
                if current_side in side_options else 0,
                key=f"nfl_prop_log_side_{target_id}",
                format_func=lambda s: s.title(),
            )
        else:
            side = current_side
            st.caption("Side: Over (over-only market)")
        is_estimated = _prop_is_estimated(row)
        is_fair_only = _prop_is_fair_only(row)
        needs_manual_price = is_estimated or is_fair_only
        # Prefill ONLY from a real, non-estimated book quote for this side.
        # Estimated/fair rows start blank: the user must enter the price
        # they actually got (logging the -115 estimate as a real quote
        # would fabricate provenance). The bookmaker is never prefilled
        # from the row's generic bookmaker — only best_<side>_book.
        real_odds = None if needs_manual_price else _prop_real_book_odds(row, side)
        real_book = "" if needs_manual_price else _prop_real_book_name(row, side)
        if is_fair_only:
            st.caption(
                "Enter the odds you actually got — this line's price is "
                "fair-odds only (no book quote)."
            )
        elif is_estimated:
            st.caption(
                "Enter the odds you actually got — this line's price is estimated"
            )
        c1, c2, c3 = st.columns(3, gap="small")
        with c1:
            stake = st.number_input(
                "Stake ($)", min_value=1.0, value=10.0, step=1.0,
                key=f"nfl_prop_log_stake_{target_id}",
            )
        with c2:
            odds_value = st.number_input(
                "Actual odds (American)",
                value=float(real_odds) if real_odds is not None else None,
                step=5.0, key=f"nfl_prop_log_odds_{target_id}_{side}",
                placeholder="-110",
            )
            if odds_value is not None:
                # Judge the price that will actually be logged (int odds).
                beats, check_text = _prop_threshold_verdict(row, side, int(odds_value))
                if check_text:
                    if beats:
                        st.success(check_text)
                    else:
                        st.warning(check_text)
        with c3:
            bookmaker = st.text_input(
                "Bookmaker (optional)", value=real_book,
                key=f"nfl_prop_log_book_{target_id}_{side}",
            )
        st.caption(
            "Enter the real odds/book you actually got. Logging enforces kickoff "
            "and the 25%-of-bankroll weekly NFL prop exposure cap."
        )
        c_log, c_cancel = st.columns(2, gap="small")
        with c_log:
            if st.button(
                "Log prop bet", type="primary", width="stretch",
                key=f"nfl_prop_log_submit_{target_id}",
            ):
                if odds_value is None:
                    if is_fair_only:
                        hint = (
                            "Enter the odds you actually got — this line has "
                            "fair odds only, so there is no book price to log."
                        )
                    elif is_estimated:
                        hint = (
                            "Enter the odds you actually got — this line's "
                            "price is estimated, so the form will not log it "
                            "as a real quote."
                        )
                    else:
                        hint = "Enter the actual odds you got before logging this bet."
                    st.error(hint)
                else:
                    ok, message = log_nfl_prop_from_row(
                        row, stake, bankroll,
                        odds=int(odds_value),
                        bookmaker=str(bookmaker or "").strip() or None,
                        side=side,
                    )
                    if ok:
                        # Show the outcome once (success, or info when
                        # the bet was already on the ledger — i.e.
                        # log_nfl_prop_bet returned False inside
                        # log_nfl_prop_from_row), drop the target, and
                        # defer this target's widget reset to the top
                        # of the next run (widget values cannot be
                        # deleted in the run that instantiated them).
                        # The cleared target means the form does not
                        # render again, so a second click cannot drift
                        # into a duplicate submit.
                        if "already on the ledger" in str(message):
                            st.info(message)
                        else:
                            st.success(message)
                        st.session_state.pop("nfl_prop_log_target", None)
                        st.session_state["_nfl_prop_log_pending_clear"] = target_id
                    else:
                        st.error(message)
        with c_cancel:
            if st.button(
                "Cancel", width="stretch", key=f"nfl_prop_log_cancel_{target_id}",
            ):
                st.session_state.pop("nfl_prop_log_target", None)
                st.session_state["_nfl_prop_log_pending_clear"] = target_id
                st.rerun()


def render_nfl_player_props_page(show_bet_dialog_fn=None, render_account_card_fn=None):
    hero_slot = st.empty()
    hero_slot.markdown(theme.hero_html(
        "NFL Player Props", "NFL Player Props",
        "Passing, rushing, receiving and touchdown props for the NFL week — informational only.",
    ), unsafe_allow_html=True)

    col_main, col_side = st.columns([3, 1.1], gap="medium")
    bal = None
    if render_account_card_fn is not None:
        with col_side:
            try:
                bal = render_account_card_fn()
            except Exception:
                bal = None

    with col_main:
        _flush_pending_prop_log_clear()
        try:
            refresh_tick = int(st.session_state.get("nfl_props_refresh_tick", 0) or 0)
        except (TypeError, ValueError):
            refresh_tick = 0
        refresh_nonce = str(st.session_state.get("nfl_props_refresh_nonce") or "")
        if st.button("Refresh props", type="primary", key="nfl_props_refresh_btn"):
            # Mint a fresh nonce per click: the live-score cache is
            # process-global, so keying on the integer tick alone would
            # serve a previous session's slate on this session's first
            # Refresh (both at tick 1). Reruns without a click keep the
            # nonce and reuse its cached result.
            st.session_state["nfl_props_refresh_tick"] = refresh_tick + 1
            st.session_state["nfl_props_refresh_nonce"] = uuid.uuid4().hex
            st.rerun()

        scored, mode, refresh_error = None, "none", None
        try:
            with st.spinner("Scoring NFL props from ESPN..." if refresh_tick else "Loading NFL props..."):
                scored, mode, refresh_error = _get_scored_nfl_props_cached(
                    refresh_tick, refresh_tick == 0,
                    refresh_nonce=refresh_nonce or None,
                )
        except Exception as exc:
            st.warning(f"Could not score/load NFL props: {exc}. Press Refresh props to retry.")
            scored, mode = None, "none"
        scored = scored if isinstance(scored, dict) else {}
        if refresh_error:
            st.warning(f"Live props refresh failed ({refresh_error}); showing the last saved slate.")
        elif mode == "saved-stale":
            st.warning("Showing the last saved NFL props slate (stale) — press Refresh props to rescore it live.")
        elif mode == "none":
            st.warning("No saved NFL props slate found yet. Press Refresh props to score the current slate from ESPN.")

        season = scored.get("season")
        week = scored.get("week")
        existing_stake = load_existing_nfl_prop_week_stake(season, week)
        card = {}
        if scored:
            try:
                card = _get_nfl_prop_card_cached(
                    scored,
                    bankroll=float(bal) if bal is not None else 100.0,
                    max_picks=20,
                    min_ev=0.0,
                    skip_questionable=False,
                    existing_week_stake=existing_stake,
                ) or {}
            except Exception as exc:
                st.error(f"Could not assemble the NFL prop card: {exc}")
                card = {}

        refreshed = _format_prop_timestamp(scored.get("generated_at"))
        hero_slot.markdown(theme.hero_html(
            "NFL Player Props",
            f"Week {week if week is not None else '—'} NFL Player Props",
            f"Season <b>{esc(season if season is not None else '—')}</b> · "
            f"Week <b>{esc(week if week is not None else '—')}</b> · "
            f"Refreshed <b>{esc(refreshed)}</b> · Source <b>{esc(scored.get('source') or mode)}</b> · "
            f"Stakes <b>$0 (informational)</b>",
        ), unsafe_allow_html=True)

        _prop_informational_banner()
        html_block(
            '<div class="gd-muted">Props covered: Passing Yards, Rushing Yards, '
            'Receiving Yards, Receptions, Passing TDs, Anytime TD. '
            'Team markets (Spread, Moneyline and Game Totals) remain on the '
            'Weekly Card and Team Bets pages.</div>'
        )
        go_live = card.get("go_live_markets") or scored.get("go_live_markets") or {}
        if go_live:
            html_block(_prop_go_live_pills(go_live))
        if card.get("go_live_banner"):
            st.caption(str(card["go_live_banner"]))
        if card.get("live_games_skipped"):
            st.warning("Already kicked off (skipped — pre-game props only): "
                       + ", ".join(str(s) for s in card["live_games_skipped"]))
        if existing_stake:
            caps = ""
            if bal is not None:
                caps = f" of the 25% weekly cap (${0.25 * float(bal):,.2f} at your balance)"
            st.caption(f"Already logged this week: ${existing_stake:,.2f} in NFL player props{caps}.")

        all_rows = build_nfl_prop_card_rows(card)
        present_types = [t for t in NFL_PROP_DISPLAY_TYPES
                         if any(str(r.get("prop_type") or "") == t for r in all_rows)]
        type_options = present_types or list(NFL_PROP_DISPLAY_TYPES)
        game_options = unique_nfl_prop_games(all_rows, scored)

        f1, f2, f3, f4 = st.columns(4, gap="small")
        with f1:
            prop_types = st.multiselect(
                "Prop type", type_options, default=type_options, key="nfl_props_type_filter",
            )
        with f2:
            game_filter = st.selectbox(
                "Game", ["All Games"] + game_options, key="nfl_props_game_filter",
            )
        with f3:
            min_ev_pct = st.slider(
                "Minimum EV %", min_value=0, max_value=50, step=1, value=0,
                key="nfl_props_min_ev_pct",
            )
        with f4:
            hide_questionable = st.checkbox(
                "Hide questionable", key="nfl_props_hide_questionable",
            )

        best_rows = sort_nfl_prop_rows(filter_nfl_prop_rows(
            all_rows, prop_types=prop_types, game=game_filter,
            min_ev=float(min_ev_pct) / 100.0, hide_questionable=bool(hide_questionable),
        ))

        tab_best, tab_game = st.tabs(["Best Props", "By Game"])

        with tab_best:
            section("Best Props", "Top priced leans and fair-odds shopping targets, by model EV")
            if not all_rows:
                st.info("No NFL prop rows on this slate yet. Press Refresh props to score the current slate.")
            elif not best_rows:
                st.info("No props match the current filters.")
            else:
                for start in range(0, min(len(best_rows), 20), 2):
                    cols = st.columns(2, gap="small")
                    for offset, row in enumerate(best_rows[start:start + 2]):
                        index = start + offset + 1
                        display = format_nfl_prop_row(row)
                        ev_pill = _prop_ev_pill(row)
                        target_id = _prop_target_id(row)
                        badges = " ".join(pill(b, "warn") for b in nfl_prop_badges(row))
                        with cols[offset], ui_card(f"gdcard_nfl_prop_best_{index}_{target_id}"):
                            html_block(
                                f'<div class="gd-row"><span class="gd-name">#{index} '
                                f'{esc(display["Player"])} '
                                f'<span class="gd-muted">· {esc(_clean_display_text(row.get("team")))}</span></span>'
                                f'<span>{ev_pill}</span></div>'
                                f'<div class="gd-big" style="margin:.15rem 0">'
                                f'{esc(display["Prop Type"])} {esc(display["Line"])} '
                                f'<span class="gd-muted" style="font-weight:500">'
                                f'{esc(display["Side"])}</span></div>'
                                f'<div class="gd-muted">{esc(display["Team vs Opp"])} · '
                                f'{esc(_format_time(row.get("commence_time")) or "")}</div>'
                                f'<div class="gd-muted" style="margin-top:.3rem">'
                                f'Model <b style="color:#e6edf5">{esc(display["Model Prob"])}</b> · '
                                f'Fair odds <b style="color:#e6edf5">{esc(display["Fair Odds"])}</b> · '
                                f'Book odds <b style="color:#e6edf5">{esc(display["Book Odds"])}</b>'
                                + (f' · {esc(_prop_threshold_text(row))}'
                                   if _prop_threshold_text(row) else "")
                                + f'</div>'
                                + (f'<div style="margin-top:.35rem">{badges}</div>' if badges else "")
                            )
                            if st.button(
                                "Log bet",
                                key=f"nfl_prop_best_log_{index}_{target_id}",
                                width="stretch",
                            ):
                                _clear_prop_log_form_state()
                                st.session_state["nfl_prop_log_target"] = dict(row)

        with tab_game:
            section("Props By Game", "Main-line projections with alt-line ladders")
            ladders = [l for l in (card.get("ladders") or scored.get("ladders") or [])
                       if isinstance(l, dict)]
            game_labels = unique_nfl_prop_games(all_rows, scored) or [
                _prop_matchup_label(l) for l in ladders if _prop_matchup_label(l)
            ]
            if not game_labels:
                st.info("No games with props on this slate yet. Press Refresh props to score the current slate.")
            else:
                chosen_game = st.selectbox(
                    "Game", game_labels, key="nfl_props_by_game",
                )
                game_ladders = [l for l in ladders if _prop_matchup_label(l) == chosen_game]
                table_rows = []
                for ladder in game_ladders:
                    main = _as_dict(ladder.get("main_line"))
                    if not main:
                        best = _as_dict(ladder.get("best_priced_rung"))
                        main = best.get("rung") if isinstance(best.get("rung"), dict) else best
                    display = format_nfl_prop_row(main) if main else {}
                    table_rows.append({
                        "Player": _clean_display_text(ladder.get("player_name")) or display.get("Player", "—"),
                        "Team vs Opp": display.get("Team vs Opp", chosen_game),
                        "Prop Type": _clean_display_text(ladder.get("prop_type")) or display.get("Prop Type", "—"),
                        "Line": display.get("Line", "—"),
                        "Proj Mean": f"{float(ladder['proj_mean']):.1f}"
                        if _optional_float(ladder.get("proj_mean")) is not None else "—",
                        "Proj Median": f"{float(ladder['proj_median']):.1f}"
                        if _optional_float(ladder.get("proj_median")) is not None else "—",
                        "P(Over)": _prob_text(main.get("p_over")) if main else "—",
                        "Model Prob": display.get("Model Prob", "—"),
                        "Fair Odds": display.get("Fair Odds", "—"),
                        "Book Odds": display.get("Book Odds", "—"),
                        "Bet If Better Than": (
                            _prop_thresholds_text(main) or display.get("Bet If Better Than", "—")
                        ) if main else "—",
                        "EV": _prop_ev_text(main) if main else "—",
                        "Badges": display.get("Badges", "—"),
                    })
                if table_rows:
                    st.dataframe(pd.DataFrame(table_rows), hide_index=True, width="stretch")
                else:
                    st.caption("No ladder rows for this game on the assembled card.")
                for ladder_index, ladder in enumerate(game_ladders):
                    title = (f"Alt-line ladder — {_clean_display_text(ladder.get('player_name'))} "
                             f"({_clean_display_text(ladder.get('prop_type'))})")
                    with st.expander(title):
                        rung_rows = format_alt_line_ladder_rows(ladder)
                        if rung_rows:
                            st.dataframe(
                                pd.DataFrame(rung_rows), hide_index=True, width="stretch",
                            )
                        else:
                            st.caption("No rungs on this ladder.")
                        main = _as_dict(ladder.get("main_line"))
                        main_target_id = _prop_target_id(main) if main else f"ladder{ladder_index}"
                        if main and st.button(
                            "Log main-line bet",
                            key=(f"nfl_prop_ladder_log_{ladder_index}_{main_target_id}_"
                                 f"{_clean_display_text(ladder.get('game_id') or chosen_game)}"),
                            width="stretch",
                        ):
                            _clear_prop_log_form_state()
                            st.session_state["nfl_prop_log_target"] = dict(main)

        target = st.session_state.get("nfl_prop_log_target")
        if isinstance(target, dict) and target:
            _render_nfl_prop_log_form(target, bal)

        passed = [p for p in (card.get("passed_over") or []) if isinstance(p, dict)]
        if passed:
            with st.expander(f"Passed Over ({len(passed)})"):
                for entry in passed[:25]:
                    selection = esc(_clean_display_text(entry.get("selection")) or "—")
                    reason = esc(_clean_display_text(entry.get("reason")) or "filtered")
                    st.markdown(f"**{selection}** · {reason}")


def _nfl_game_injuries(game, injuries_by_team):
    wanted = {_canon_nfl_team(game.get("home_team")), _canon_nfl_team(game.get("away_team"))}
    wanted.discard("")
    merged = {}
    for source in (injuries_by_team or {}, _as_dict(game.get("team_injuries"))):
        for team, rows in source.items():
            key = _canon_nfl_team(team)
            if key in wanted and rows:
                merged[key] = rows
    return merged or None


def _injuries_for_briefing(injuries_by_team, ev_bets, spread_ev_bets, total_ev_bets):
    """Keep injury rows for teams on the briefing card; fall back to the full slate."""
    injuries = injuries_by_team or {}
    if not injuries:
        return None
    teams = set()
    for group in (ev_bets, spread_ev_bets, total_ev_bets):
        for bet in group or []:
            if not isinstance(bet, dict):
                continue
            for key in ("team", "opponent", "home_team", "away_team"):
                canon = _canon_nfl_team(bet.get(key))
                if canon:
                    teams.add(canon)
    if not teams:
        return injuries
    scoped = {
        team: rows for team, rows in injuries.items()
        if _canon_nfl_team(team) in teams
    }
    return scoped if scoped else injuries


def render_nfl_ai_analyst_page(citation_md_fn):
    from model.ai_analyst import (
        ask_betting_analyst,
        build_nfl_prop_context,
        generate_slate_briefing,
        get_analyst_status,
        get_public_analyst_status,
        scout_matchup,
    )

    pub = get_public_analyst_status()
    label = pub.get("label", "AI Analyst")
    section("NFL AI Analyst", label if label != "AI Analyst" else "Dual-signal matchup notes for the NFL week")
    if not pub.get("configured", False):
        st.info(pub.get("setup_hint", "AI Analyst is not configured."))
        return

    try:
        internal = get_analyst_status()
        supports_search = bool(internal.get("supports_search"))
    except Exception:
        supports_search = False
    use_search = st.toggle("Ground with live web search", value=True) if supports_search else False
    if not supports_search:
        st.caption("Live ESPN injury reports are injected into scouting and briefing automatically.")

    refresh_tick = int(st.session_state.get("card_refresh_tick", 0))
    try:
        scored, _src = _get_scored_nfl_slate_cached(refresh_tick, refresh_tick == 0)
    except Exception:
        scored = {}
    scored = scored or {}
    games = [g for g in (scored.get("games") or []) if isinstance(g, dict)]
    injuries_by_team = scored.get("injuries") or {}

    # Compact INFO-ONLY prop context, saved-only: never score live ESPN
    # from the analyst page (a global/team refresh tick must not trigger
    # prop re-scoring here, let alone retry the network per chat message).
    # Any failure degrades to no prop context; team context is unchanged.
    prop_context = ""
    prop_leans_count = 0
    try:
        prop_scored, _prop_mode, _prop_error = _get_scored_nfl_props_cached(
            0, True, saved_only=True,
        )
    except Exception:
        prop_scored = {}
    prop_stale_reason = None
    if isinstance(prop_scored, dict) and prop_scored:
        _cur_season, _cur_week = _slate_season_week(scored)
        prop_stale_reason = _saved_prop_slate_stale_reason(
            prop_scored,
            current_season=scored.get("season") if scored.get("season") is not None else _cur_season,
            current_week=scored.get("week") if scored.get("week") is not None else _cur_week,
        )
        if prop_stale_reason:
            st.caption(f"NFL prop context unavailable — {prop_stale_reason}.")
    if prop_stale_reason:
        prop_context, prop_leans_count = "", 0
    elif isinstance(prop_scored, dict) and prop_scored:
        try:
            prop_card = _get_nfl_prop_card_cached(
                prop_scored, bankroll=100.0, max_picks=20, min_ev=0.0,
                skip_questionable=False,
                existing_week_stake=load_existing_nfl_prop_week_stake(
                    prop_scored.get("season"), prop_scored.get("week"),
                ),
            )
            prop_leans_count = len(build_nfl_prop_card_rows(prop_card))
            prop_context = build_nfl_prop_context(prop_card)
        except Exception:
            prop_context = build_nfl_prop_context(prop_scored)
            prop_leans_count = len(build_nfl_prop_card_rows(prop_scored))

    col_scout, col_brief = st.columns(2, gap="medium")
    with col_scout, ui_card("gdcard_nfl_ai_scout"):
        section("Matchup Scout")
        selected = None
        if games:
            labels = [
                f"{g.get('away_team')} @ {g.get('home_team')} ({_format_time(g.get('commence_time'))})"
                for g in games
            ]
            choice = st.selectbox("Select this week's game", labels, key="nfl_ai_matchup_select")
            selected = games[labels.index(choice)]
            home_team, away_team = selected.get("home_team"), selected.get("away_team")
        else:
            c_away, c_home = st.columns(2)
            away_team = c_away.text_input("Away Team", value="NYJ", key="nfl_ai_custom_away")
            home_team = c_home.text_input("Home Team", value="BUF", key="nfl_ai_custom_home")
        away_team = _canon_nfl_team(away_team)
        home_team = _canon_nfl_team(home_team)

        if st.button("Scout Matchup", width="stretch", type="primary", key="nfl_ai_scout_btn"):
            with st.spinner(f"Scouting {away_team} @ {home_team}..."):
                try:
                    context = build_nfl_scout_context(selected) if selected else {
                        "home_team": home_team, "away_team": away_team,
                    }
                    game_injuries = _nfl_game_injuries(selected or {"home_team": home_team, "away_team": away_team}, injuries_by_team)
                    res = scout_matchup(
                        home_team, away_team, context, use_google_search=use_search,
                        injuries_by_team=game_injuries, sport="nfl",
                    )
                    st.session_state["nfl_ai_scout_result"] = res
                    st.session_state["nfl_ai_scout_key"] = f"{away_team}@{home_team}"
                except Exception as exc:
                    st.error(f"Scout failed: {exc}")

        scout_key = f"{away_team}@{home_team}"
        if st.session_state.get("nfl_ai_scout_result") and st.session_state.get("nfl_ai_scout_key") == scout_key:
            res = st.session_state["nfl_ai_scout_result"]
            st.markdown(res.get("text", ""))
            cites = res.get("citations") or []
            if cites:
                with st.expander(f"Sources ({len(cites)})"):
                    for cite in cites:
                        st.markdown(citation_md_fn(cite))

    ev_bets, spread_ev_bets, total_ev_bets = extract_nfl_briefing_candidates(scored)
    with col_brief, ui_card("gdcard_nfl_ai_brief"):
        section("This Week's NFL Slate Briefing")
        st.caption(
            f"{len(ev_bets)} +EV moneylines | {len(spread_ev_bets)} +EV spreads | "
            f"{len(total_ev_bets)} +EV totals"
            + (f" | {prop_leans_count} NFL prop leans (INFO-ONLY)" if prop_leans_count else "")
        )
        if st.button("Generate Slate Briefing", width="stretch", type="primary", key="nfl_ai_brief_btn"):
            with st.spinner("Analyzing this week's NFL slate..."):
                try:
                    perf = None
                    try:
                        from model.database import get_user_performance
                        perf = get_user_performance(sport="nfl")
                    except Exception:
                        perf = None
                    res = generate_slate_briefing(
                        ev_bets, spread_ev_bets, perf_summary=perf, use_google_search=use_search,
                        injuries_by_team=_injuries_for_briefing(
                            injuries_by_team, ev_bets, spread_ev_bets, total_ev_bets,
                        ),
                        total_ev_bets=total_ev_bets, sport="nfl",
                        player_prop_context=prop_context or None,
                    )
                    st.session_state["nfl_ai_briefing_result"] = res
                except Exception as exc:
                    st.error(f"Briefing failed: {exc}")
        if st.session_state.get("nfl_ai_briefing_result"):
            res = st.session_state["nfl_ai_briefing_result"]
            st.markdown(res.get("text", ""))
            cites = res.get("citations") or []
            if cites:
                with st.expander(f"Sources ({len(cites)})"):
                    for cite in cites:
                        st.markdown(citation_md_fn(cite))

    with ui_card("gdcard_nfl_ai_chat"):
        hdr_col, clr_col = st.columns([4, 1], vertical_alignment="center")
        with hdr_col:
            section("Ask the Analyst")
        with clr_col:
            if st.button("Clear Chat", width="stretch", key="nfl_ai_clear_chat"):
                st.session_state["nfl_ai_chat_history"] = []
                st.session_state["nfl_ai_interaction_id"] = None
                st.rerun()
        if "nfl_ai_chat_history" not in st.session_state:
            st.session_state["nfl_ai_chat_history"] = []
        chat_box = st.container()
        for msg in st.session_state["nfl_ai_chat_history"]:
            with chat_box, st.chat_message(msg["role"]):
                st.markdown(msg.get("content", ""))
                if msg.get("citations"):
                    with st.expander(f"Sources ({len(msg['citations'])})"):
                        for cite in msg["citations"]:
                            st.markdown(citation_md_fn(cite))
        if prompt := st.chat_input("Ask about QB injuries, weather, key numbers, or bankroll...", key="nfl_ai_chat_input"):
            st.session_state["nfl_ai_chat_history"].append({"role": "user", "content": prompt})
            with chat_box, st.chat_message("user"):
                st.markdown(prompt)
            context_lines = []
            if ev_bets:
                context_lines.append("Top +EV ML: " + ", ".join(
                    f"{b.get('team')} (+${safe_float(b.get('ev')):.2f})" for b in ev_bets[:5]
                ))
            if spread_ev_bets:
                context_lines.append("Top +EV Spread: " + ", ".join(
                    f"{b.get('team')} {safe_float(b.get('line')):+.1f} (+${safe_float(b.get('ev')):.2f})"
                    for b in spread_ev_bets[:5]
                ))
            if total_ev_bets:
                context_lines.append("Top +EV Total: " + ", ".join(
                    f"{b.get('pick')} (+${safe_float(b.get('ev')):.2f})" for b in total_ev_bets[:5]
                ))
            with chat_box, st.chat_message("assistant"):
                with st.spinner("Thinking..."):
                    try:
                        res = ask_betting_analyst(
                            prompt,
                            context_summary="\n".join(context_lines),
                            previous_interaction_id=st.session_state.get("nfl_ai_interaction_id"),
                            use_google_search=use_search,
                            sport="nfl",
                            player_prop_context=prop_context or None,
                        )
                        st.markdown(res.get("text", ""))
                        cites = res.get("citations") or []
                        if cites:
                            with st.expander(f"Sources ({len(cites)})"):
                                for cite in cites:
                                    st.markdown(citation_md_fn(cite))
                        st.session_state["nfl_ai_interaction_id"] = res.get("interaction_id")
                        st.session_state["nfl_ai_chat_history"].append({
                            "role": "assistant",
                            "content": res.get("text", ""),
                            "citations": cites,
                        })
                    except Exception as exc:
                        st.error(f"Analyst error: {exc}")


# ---------------------------------------------------------------------------
# Milestone 5-C: NFL model accuracy (saved summary, fast to load)
# ---------------------------------------------------------------------------

def _acc_num(value):
    number = _optional_float(value)
    if number is None or not math.isfinite(number):
        return None
    return number


def _acc_fmt(value, digits=2, signed=False):
    number = _acc_num(value)
    if number is None:
        return "—"
    return f"{number:+.{digits}f}" if signed else f"{number:.{digits}f}"


def _acc_pct(value, signed=False):
    number = _acc_num(value)
    if number is None:
        return "—"
    return f"{number:+.1%}" if signed else f"{number:.1%}"


def _acc_dict(value):
    return value if isinstance(value, dict) else {}


def _acc_list(value):
    return value if isinstance(value, list) else []


def _acc_time_et(value):
    text = _clean_display_text(value)
    if not text:
        return "—"
    try:
        stamp = datetime.fromisoformat(text.replace("Z", "+00:00"))
        if stamp.tzinfo is None:
            stamp = stamp.replace(tzinfo=timezone.utc)
        return stamp.astimezone(_ET).strftime("%b %-d, %Y %-I:%M %p ET")
    except Exception:
        return text


def _acc_is_low_sample(block, n=None):
    block = _acc_dict(block)
    if n is None:
        n = _acc_num(block.get("n"))
    if "low_sample" in block and block.get("low_sample") is not None:
        return bool(block.get("low_sample"))
    return n is not None and n < 20


def _acc_low_suffix(block, n=None):
    if n is None:
        n = _acc_num(_acc_dict(block).get("n"))
    if not _acc_is_low_sample(block, n=n):
        return ""
    return f" (low sample: n={int(n)})" if n is not None else " (low sample)"


def _acc_trim_fmt(value):
    number = _acc_num(value)
    if number is None:
        return str(value or "—")
    number = round(float(number), 2) + 0.0  # + 0.0 turns -0.0 into 0.0
    if float(number).is_integer():
        return str(int(number))
    return f"{number:.2f}".rstrip("0").rstrip(".")


def _acc_age_days(value):
    text = _clean_display_text(value)
    if not text:
        return None
    try:
        stamp = datetime.fromisoformat(text.replace("Z", "+00:00"))
        if stamp.tzinfo is None:
            stamp = stamp.replace(tzinfo=timezone.utc)
        return int((datetime.now(timezone.utc) - stamp).total_seconds() // 86400)
    except Exception:
        return None


def _render_accuracy_recompute_button():
    if st.button("Recompute now", key="nfl_accuracy_recompute"):
        with st.spinner("Recomputing accuracy — about 20-30 seconds..."):
            try:
                save_accuracy_summary(out_path=NFL_ACCURACY_SUMMARY_PATH)
            except Exception as exc:
                st.error(f"Could not recompute accuracy: {esc(exc)}")
                return
        st.rerun()


def _acc_calibration_chart(calibration):
    rows = []
    for bucket in _acc_list(calibration):
        bucket = _acc_dict(bucket)
        pred = _acc_num(bucket.get("mean_predicted"))
        actual = _acc_num(bucket.get("actual_rate"))
        if pred is None or actual is None:
            continue
        rows.append({
            "bucket": str(bucket.get("bucket") or ""),
            "mean_predicted": pred,
            "actual_rate": actual,
            "n": _acc_num(bucket.get("n")) or 0,
            "sample": "low sample" if bucket.get("low_sample") else "enough games",
        })
    if not rows:
        st.caption("No calibration buckets with both a predicted and an actual rate yet.")
        return
    try:
        import altair as alt

        df = pd.DataFrame(rows)
        diag = pd.DataFrame({"x": [0.0, 1.0], "y": [0.0, 1.0]})
        line = alt.Chart(diag).mark_line(color="#8a94a6", strokeDash=[5, 4], strokeWidth=1.5).encode(
            x=alt.X("x:Q", scale=alt.Scale(domain=[0, 1])),
            y=alt.Y("y:Q", scale=alt.Scale(domain=[0, 1])),
        )
        pts = alt.Chart(df).mark_circle(size=120, filled=True, color="#2bb5f2").encode(
            x=alt.X("mean_predicted:Q", title="Model said home team wins", scale=alt.Scale(domain=[0, 1]),
                    axis=alt.Axis(format="%")),
            y=alt.Y("actual_rate:Q", title="How often home team actually won", scale=alt.Scale(domain=[0, 1]),
                    axis=alt.Axis(format="%")),
            opacity=alt.condition(alt.datum["sample"] == "low sample", alt.value(0.35), alt.value(1.0)),
            tooltip=[alt.Tooltip("bucket:N", title="Bucket"),
                     alt.Tooltip("mean_predicted:Q", title="Model said", format=".1%"),
                     alt.Tooltip("actual_rate:Q", title="Actually won", format=".1%"),
                     alt.Tooltip("n:Q", title="Games"),
                     alt.Tooltip("sample:N", title="Sample size")],
        )
        chart = (line + pts).properties(height=300, width="container").configure(
            background="transparent",
            axis=dict(labelColor="#cbd5e1", titleColor="#cbd5e1", gridColor="rgba(148,163,184,.2)", domainColor="rgba(148,163,184,.4)"),
            view=dict(stroke=None),
        )
        st.altair_chart(chart, use_container_width=True)
    except Exception:
        st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
    low = [r for r in rows if r["sample"] == "low sample"]
    if low:
        st.caption("Faded / low-sample buckets: " + ", ".join(esc(r["bucket"]) + f" ({int(r['n'])} games)" for r in low)
                   + " — treat those points cautiously. The dashed diagonal is perfect: points on it mean the model said it exactly right.")


def render_nfl_model_accuracy_section():
    """Saved-summary accuracy view; fast load, recompute only on demand."""
    section("Model Accuracy (predictions vs actual results)")
    from dashboard.nfl_receptions import render as render_receptions
    render_receptions()
    try:
        payload = load_accuracy_summary(path=NFL_ACCURACY_SUMMARY_PATH)
    except TypeError:
        payload = load_accuracy_summary(NFL_ACCURACY_SUMMARY_PATH)
    except Exception:
        payload = None
    if not _acc_dict(payload):
        st.info("No saved accuracy summary yet. Recompute now (about 20-30 seconds) to grade logged predictions against actual results.")
        _render_accuracy_recompute_button()
        return

    payload = _acc_dict(payload)
    st.caption(f"Last updated {_acc_time_et(payload.get('generated_at'))}")
    age_days = _acc_age_days(payload.get("generated_at"))
    if age_days is not None and age_days > 7:
        st.warning(f"This report is {age_days} days old; press Recompute now to refresh.")
    _render_accuracy_recompute_button()

    sources = _acc_dict(payload.get("sources"))
    choice = st.radio(
        "Which predictions?",
        options=["live", "backtest"],
        format_func=lambda s: "This season (live predictions)" if s == "live" else "History 2021-2026 (walk-forward backtest)",
        horizontal=True,
        key="nfl_accuracy_source",
    )
    if choice == "backtest":
        st.caption(
            "Backtest lines are closing lines (the final market lines), so the backtest is a tougher test than live snapshot lines. "
            "Prop backtest rows only include players who played, which can make prop errors look a little smaller than they would live."
        )
    else:
        st.caption("Live lines are the sportsbook lines captured before kickoff.")
    summary = _acc_dict(sources.get(choice))
    if not summary:
        st.info("No saved summary for this view yet. Press Recompute now to build it.")
        return

    n_games = _acc_num(summary.get("n_team_games"))
    if choice == "live" and (n_games is None or n_games < 50):
        st.info(f"{int(n_games or 0)} games graded so far; numbers become meaningful after ~50 games")

    team = _acc_dict(summary.get("team"))
    margin = _acc_dict(team.get("margin"))
    total = _acc_dict(team.get("total"))
    mkt_margin_mae = _acc_num(team.get("market_margin_mae"))
    if mkt_margin_mae is None:
        mkt_margin_mae = _acc_num(_acc_dict(team.get("market_margin")).get("mae"))
    mkt_total_mae = _acc_num(team.get("market_total_mae"))
    if mkt_total_mae is None:
        mkt_total_mae = _acc_num(_acc_dict(team.get("market_total")).get("mae"))
    ats = _acc_dict(_acc_dict(team.get("ats")).get("overall"))
    ou = _acc_dict(_acc_dict(team.get("ou")).get("overall"))
    home_win = _acc_dict(team.get("home_win"))

    section("Team predictions: how far off was the model?")
    c1, c2, c3, c4, c5 = st.columns(5, gap="small")
    c1.metric(f"Margin error (model){_acc_low_suffix(margin)}",
              _acc_fmt(margin.get("mae"), 1) + (" pts" if _acc_num(margin.get("mae")) is not None else ""),
              help="lower is better")
    c2.metric(f"Total error (model){_acc_low_suffix(total)}",
              _acc_fmt(total.get("mae"), 1) + (" pts" if _acc_num(total.get("mae")) is not None else ""))
    c3.metric(f"Against the spread{_acc_low_suffix(ats)}", _acc_pct(ats.get("hit_rate")),
              help=str(ats.get("record") or "—"))
    c4.metric(f"Over / Under{_acc_low_suffix(ou)}", _acc_pct(ou.get("hit_rate")), help=str(ou.get("record") or "—"))
    c5.metric(f"Win-probability Brier score{_acc_low_suffix(home_win)}", _acc_fmt(home_win.get("brier"), 3))
    st.caption(
        f"On average the model's predicted margin was off by {_acc_fmt(margin.get('mae'), 1)} points; "
        f"the closing spread was off by {_acc_fmt(mkt_margin_mae, 1)} points. "
        f"On average the model's predicted total was off by {_acc_fmt(total.get('mae'), 1)} points; "
        f"the closing total was off by {_acc_fmt(mkt_total_mae, 1)} points."
    )
    st.caption(
        f"Into the spread (ATS): record {esc(ats.get('record') or '—')} — won {_acc_pct(ats.get('hit_rate'))} of decided games "
        f"(you need more than 52.4% to break even at -110 odds){_acc_low_suffix(ats)}. "
        f"Over/Under: record {esc(ou.get('record') or '—')} — won {_acc_pct(ou.get('hit_rate'))} of decided games (same 52.4% break-even){_acc_low_suffix(ou)}."
    )
    st.caption(
        "Win-probability Brier score: lower is better; 0.25 = coin flip (guessing 50/50 every game), "
        "and 0 would be perfect. The model's score is "
        f"{_acc_fmt(home_win.get('brier'), 3)}."
    )

    section("Are the model's win chances honest? (calibration)")
    st.caption("Each dot is a group of games where the model gave a similar home-win chance. "
               "Dots on the dashed diagonal mean the model said it exactly right.")
    _acc_calibration_chart(team.get("calibration"))

    section("When the model disagrees with the line")
    disagree_rows = []
    for label, key in (("Against the spread", "ats"), ("Over/Under", "ou")):
        by = _acc_dict(_acc_dict(team.get(key)).get("by_disagreement"))
        for threshold, rec in by.items():
            rec = _acc_dict(rec)
            disagree_rows.append({
                "Market": label,
                "Model disagrees by at least (points)": threshold,
                "Record": rec.get("record") or "—",
                "Win %": _acc_pct(rec.get("hit_rate")),
                "Break-even": "52.4%",
                "Games": rec.get("n") if _acc_num(rec.get("n")) is not None else "—",
                "Low sample": "low sample" if _acc_is_low_sample(rec) else "",
            })
    if disagree_rows:
        st.caption("Record when the model's number disagrees with the sportsbook line by at least X points. "
                   "Bigger disagreements are bolder calls — check whether the win rate holds up.")
        st.dataframe(pd.DataFrame(disagree_rows), hide_index=True, width="stretch")
    else:
        st.caption("No disagreement breakdown available in this summary.")

    section("Biggest misses")
    misses = _acc_list(_acc_dict(summary.get("biggest_misses")).get("team"))
    miss_rows = []
    for miss in misses:
        miss = _acc_dict(miss)
        game = f"{miss.get('away_team') or '?'} @ {miss.get('home_team') or '?'}" \
            if (miss.get("away_team") or miss.get("home_team")) else str(miss.get("game_id") or "—")
        miss_rows.append({
            "Game": game,
            "Predicted margin": _acc_fmt(miss.get("pred_margin"), 1, signed=True),
            "Actual margin": _acc_fmt(miss.get("actual_margin"), 1, signed=True),
            "Error (actual − predicted)": _acc_fmt(miss.get("margin_error"), 1, signed=True),
        })
    if miss_rows:
        st.dataframe(pd.DataFrame(miss_rows), hide_index=True, width="stretch")
        for idx, miss in enumerate(misses):
            miss = _acc_dict(miss)
            game = miss_rows[idx]["Game"] if idx < len(miss_rows) else "Game"
            with st.expander(f"Input features — {esc(game)}"):
                features = _acc_dict(miss.get("features"))
                notable = [n for n in _acc_list(miss.get("notable_features")) if isinstance(n, dict)]
                if notable:
                    for item in notable[:12]:
                        readable = str(item.get("feature") or "—").replace("_", " ")
                        st.markdown(
                            f"- **{esc(readable)}**: {esc(_acc_trim_fmt(item.get('value')))} "
                            f"(typical {esc(_acc_trim_fmt(item.get('typical')))})"
                        )
                elif not features:
                    st.caption("No input features were saved for this prediction.")
                else:
                    shown = sorted(features.items(), key=lambda kv: str(kv[0]))[:12]
                    for name, value in shown:
                        readable = str(name).replace("_", " ")
                        shown_val = _acc_fmt(value, 2) if _acc_num(value) is not None else str(value or "—")
                        st.markdown(f"- **{esc(readable)}**: {esc(shown_val)}")
    else:
        st.caption("No biggest-miss games in this summary yet.")

    # ---------------- Props ----------------
    section("Player props: how far off was the model?")
    props = _acc_dict(summary.get("props"))
    by_type = _acc_dict(props.get("by_type"))
    prop_rows = []
    for prop_type, block in by_type.items():
        block = _acc_dict(block)
        bias = _acc_num(block.get("bias"))
        mae_val = _acc_num(block.get("mae"))
        if bias is None:
            bias_text = "—"
        elif round(abs(bias), 1) == 0.0 or (mae_val is not None and abs(bias) < 0.05 * mae_val):
            bias_text = "about right on average"
        elif bias > 0:
            bias_text = f"runs low by {_acc_fmt(abs(bias), 1)} (actual is usually higher than projected)"
        else:
            bias_text = f"runs high by {_acc_fmt(abs(bias), 1)} (actual is usually lower than projected)"
        prop_rows.append({
            "Prop type": str(prop_type),
            "Graded": block.get("n") if _acc_num(block.get("n")) is not None else "—",
            "Average miss": _acc_fmt(block.get("mae"), 1),
            "Bias": bias_text,
            "Low sample": "low sample" if _acc_is_low_sample(block) else "",
        })
    if prop_rows:
        st.dataframe(pd.DataFrame(prop_rows), hide_index=True, width="stretch")
        st.caption("Average miss = typical size of the error, ignoring direction. Bias says whether the model "
                   "systematically runs high or low.")
    else:
        st.caption("No graded player props in this summary yet.")

    # Anytime TD calibration line
    td_blocks = []
    overall = _acc_dict(props.get("overall"))
    if _acc_dict(overall.get("anytime_td")):
        td_blocks.append(("Anytime TD", _acc_dict(overall.get("anytime_td"))))
    for prop_type, block in by_type.items():
        block = _acc_dict(block)
        if _acc_dict(block.get("anytime_td")):
            if str(prop_type) != "Anytime TD" or not td_blocks:
                td_blocks.append((str(prop_type), _acc_dict(block.get("anytime_td"))))
    for prop_type, td in td_blocks[:3]:
        st.caption(
            f"Anytime TD calibration ({esc(prop_type)}): model said {_acc_pct(td.get('mean_p_over'))}, "
            f"actual {_acc_pct(td.get('scored_td_rate'))} "
            f"— i.e. the model said {_acc_pct(td.get('mean_p_over'))} and touchdowns happened {_acc_pct(td.get('scored_td_rate'))} of the time "
            f"(Brier {_acc_fmt(td.get('brier'), 3)}; lower is better){_acc_low_suffix(td)}."
        )

    section("Profitability (real prices only)")
    profitability = _acc_dict(overall.get("profitability"))
    if not profitability and by_type:
        profitability = {}
    prof_n = _acc_num(profitability.get("n")) or 0
    if prof_n == 0:
        st.caption("No graded props with real sportsbook prices yet: profitability can't be measured until real prices are logged")
    else:
        st.caption(
            f"Only props with a real sportsbook price count here: won {_acc_pct(profitability.get('hit_rate'))} "
            f"vs a break-even of {_acc_pct(profitability.get('mean_break_even'))} at those prices "
            f"(flat-stake ROI {_acc_fmt(profitability.get('roi_flat'), 3, signed=True)} per $1 staked, n={int(prof_n)}){_acc_low_suffix(profitability)}. "
            "This is the only profitability number measured with real prices."
        )
    section("Direction vs the line (informational, not a profitability measure)")
    direction = _acc_dict(overall.get("direction_vs_line"))
    dir_n = _acc_num(direction.get("n")) or 0
    if dir_n:
        st.caption(
            f"The model's side beat the (often estimated) line {_acc_pct(direction.get('hit_rate'))} of the time (n={int(dir_n)}){_acc_low_suffix(direction)}. "
            "This is informational only — it is not a profitability measure because many of those lines had no real price."
        )
    else:
        st.caption("No informational direction-vs-the-line rows in this summary yet (this is not a profitability measure).")

    # ---------------- What the model gets wrong ----------------
    section("What the model gets wrong")
    factors = _acc_dict(summary.get("factor_analysis"))
    sig_team = [f for f in _acc_list(factors.get("team")) if _acc_dict(f).get("significant")]
    sig_props = [f for f in _acc_list(factors.get("props")) if _acc_dict(f).get("significant")]
    tested = 0
    for meta in (_acc_dict(summary.get("factor_analysis_team_meta")),
                 _acc_dict(summary.get("factor_analysis_props_meta"))):
        for value in meta.values():
            tested += int(_acc_num(_acc_dict(value).get("factors_tested")) or 0)
    if not tested:
        tested = len(_acc_list(factors.get("team"))) + len(_acc_list(factors.get("props")))
    st.caption(
        f"These are leads to investigate, not proof: {tested} factors were tested and rows from the same team/player are correlated."
    )

    def _sorted_factors(items):
        def _strength(item):
            item = _acc_dict(item)
            return abs(_acc_num(item.get("rho")) or _acc_num(item.get("corr")) or 0.0)
        return sorted([_acc_dict(i) for i in items], key=_strength, reverse=True)

    grouped = {}
    for factor in sig_team:
        key = str(factor.get("error") or factor.get("group") or "team")
        grouped.setdefault(f"Team ({key})", []).append(factor)
    for factor in sig_props:
        key = str(factor.get("prop_type") or factor.get("group") or "props")
        grouped.setdefault(key, []).append(factor)
    if grouped:
        for group_name in sorted(grouped):
            items = _sorted_factors(grouped[group_name])
            html_block(f'<div class="gd-label" style="margin:.4rem 0 .15rem">{esc(group_name)}</div>')
            for factor in items[:5]:
                text = _clean_display_text(factor.get("interpretation")) or str(factor.get("feature") or "—")
                strength = abs(_acc_num(factor.get("rho")) or _acc_num(factor.get("corr")) or 0.0)
                if strength < 0.1:
                    text = f"{text} (very small effect)"
                elif strength <= 0.3:
                    text = f"{text} (small effect)"
                st.markdown(f"- {esc(text)}")
            if len(items) > 5:
                st.caption(f"… and {len(items) - 5} more")
    else:
        st.caption("No factors survived the correction in this summary — nothing stood out as a systematic blind spot.")

    segment_rows = []
    team_segments = _acc_dict(_acc_dict(summary.get("segments")).get("team"))
    for category, blocks in team_segments.items():
        for segment, values in _acc_dict(blocks).items():
            values = _acc_dict(values)
            bias = values.get("mean_signed_error")
            if bias is None:
                bias = values.get("bias")
            segment_rows.append({
                "Segment": f"{category}: {segment}",
                "Model bias": _acc_fmt(bias, 2, signed=True),
                "MAE": _acc_fmt(values.get("mae"), 2),
                "Games (n)": values.get("n") if _acc_num(values.get("n")) is not None else "—",
                "Low sample": "low sample" if _acc_is_low_sample(values) else "",
            })
    if segment_rows:
        section("Team patterns (residual segments)")
        st.caption("Positive bias = the home team did better than the model predicted; negative bias = the home team did worse than predicted.")
        st.dataframe(pd.DataFrame(segment_rows), hide_index=True, width="stretch")
