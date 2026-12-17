"""
NFL weekly player-prop card, alt-line shopping ladders, shared ledger
logging, and automated ESPN boxscore settlement (Phase 2, Milestone 3).

Pipeline:
  1. ``score_nfl_props_slate`` fetches (or accepts) raw ESPN / Odds-API
     props, strictly filters to pre-game rows, keeps the best price per
     ``(game, player, prop, alternate, line)`` via
     ``best_lines_by_player_prop``, and prices every row with
     ``predict_nfl_props(allow_informational_stakes=False)`` so Milestone
     2's stake gating stays enforced.
  2. ``build_alt_line_ladders`` groups scored rows into main + milestone
     ladders per player/prop with a priced best rung and a fair-odds
     sweet-spot milestone.
  3. ``assemble_nfl_prop_card`` builds an honest two-tier card:
     actionable picks only on GO-LIVE + LIVE_BOOK_ODDS rows (empty today,
     since every prop market is CALIBRATED / INFORMATIONAL-ONLY),
     informational priced leans at $0 stake, and fair-odds shopping
     targets for unpriced milestones / Anytime TD.
  4. ``log_nfl_prop_bet`` writes ``sport="nfl"``, ``bet_type="player_prop"``
     rows into the shared ledger + ``user_bets``.
  5. ``grade_nfl_prop`` / ``settle_nfl_user_bets`` grade props from ESPN
     boxscores (DNP -> PUSH void; active 0-yard players settle normally),
     and ``model.nfl.weekly_card.settle_nfl_pending_bets`` wires the same
     grading into ledger settlement (including prop legs in parlays).

Usage:
  /usr/bin/python3 -m model.nfl.prop_card [--settle] [--no-snapshots]
      [--save] [--json] [--bankroll 100] [--picks 8] [--min-ev 0.04]
"""
from datetime import datetime, timezone
from contextlib import redirect_stdout
import argparse
import json
import math
from decimal import Decimal
import os
import re
import sys

import pandas as pd

_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

from model.daily_bet_tracker import normalize_sport  # noqa: E402
from model.daily_card import (  # noqa: E402
    _coerce_now,
    _parse_utc,
    _jsonable,
    american_to_decimal,
    eastern_date,
    has_tipped_off,
)
from model.nfl.config import normalize_nfl_team_abbrev  # noqa: E402
from model.nfl.data_sync import normalize_nfl_player_name  # noqa: E402
from model.nfl.espn_odds import fetch_espn_nfl_injuries, fetch_espn_nfl_odds, fetch_espn_nfl_weather  # noqa: E402
from model.nfl.espn_props import (  # noqa: E402
    _filter_pregame_props,
    best_lines_by_player_prop,
    extract_player_prop_actual,
    fetch_espn_nfl_player_boxscores,
    fetch_nfl_player_props,
)
from model.nfl.prop_predictor import predict_nfl_props  # noqa: E402
try:  # private helper, present in Milestone 2 predictor
    from model.nfl.prop_predictor import _load_backtest_verdicts  # noqa: E402
except Exception:  # pragma: no cover
    _load_backtest_verdicts = None
from model.nfl.weekly_card import (  # noqa: E402
    _atomic_write,
    _completed_score_rows,
    _espn_score_query,
    _find_score_row,
    _load_scores_for_bets,
    grade_nfl_single,
)

DATA_DIR = os.path.join(_ROOT, "data")
NFL_PROP_CARD_PATH = os.path.join(DATA_DIR, "nfl_prop_card.json")
NFL_SCORED_PROPS_PATH = os.path.join(DATA_DIR, "nfl_scored_props.json")

DEFAULT_PROP_MIN_EV = 0.04
DEFAULT_PROP_MAX_PICKS = 8
DEFAULT_MAX_PER_PLAYER = 1
DEFAULT_MAX_PER_GAME = 2
MAX_WEEKLY_PROP_EXPOSURE = 0.25

# ---------------------------------------------------------------------------
# Small helpers
# ---------------------------------------------------------------------------

def _num(value):
    if value is None or isinstance(value, bool):
        return None
    try:
        if pd.isna(value):
            return None
    except (TypeError, ValueError):
        pass
    try:
        out = float(value)
    except (TypeError, ValueError):
        return None
    return out if math.isfinite(out) else None


def _clean(value):
    if value is None:
        return None
    try:
        if pd.isna(value):
            return None
    except (TypeError, ValueError):
        pass
    if isinstance(value, str):
        text = value.strip()
        return text or None
    return value


def _clean_text(value):
    value = _clean(value)
    return str(value) if value is not None else None


def _bool_value(value, default=None):
    if value is None:
        return default
    try:
        if pd.isna(value):
            return default
    except (TypeError, ValueError):
        pass
    if isinstance(value, str):
        text = value.strip().lower()
        if text in ("true", "1", "yes", "y", "t"):
            return True
        if text in ("false", "0", "no", "n", "f", ""):
            return False
        return default
    return bool(value)


def _odds_estimated_value(value):
    """True unless ``value`` parses as a clear False. Unparseable/missing/
    None/NaN/'' values fail closed as ESTIMATED (blocks the actionable tier)."""
    if value is None or (isinstance(value, str) and not value.strip()):
        return True
    parsed = _bool_value(value, None)
    return True if parsed is None else parsed


def _over_only_value(row):
    """Effective over-only flag. An explicit parseable flag wins; Anytime TD
    rows with no flag default to over-only so an Under/No lean cannot surface."""
    if not isinstance(row, dict):
        return False
    parsed = _bool_value(row.get("over_only"), None)
    if parsed is not None:
        return parsed
    prop = _clean_text(row.get("prop_type"))
    if prop and normalize_nfl_prop_type(prop) == "Anytime TD":
        return True
    disp = _clean_text(row.get("display_line"))
    return bool(disp and disp.strip().lower() == "anytime td")


def _fmt_line(value):
    num = _num(value)
    return f"{num:g}" if num is not None else str(value or "")


def _fmt_american(value):
    num = _num(value)
    if num is None:
        return "—"
    return f"{int(round(num)):+d}"


def _decimal_odds(odds):
    num = _num(odds)
    if num is None or abs(num) < 100:
        return None
    try:
        return round(float(american_to_decimal(num)), 4)
    except Exception:
        return None


def _player_key(row, fallback_index=None):
    """Grouping key matching ``best_lines_by_player_prop``'s fallback chain."""
    pid = _clean_text(row.get("player_id") or row.get("gsis_id"))
    if pid:
        return pid
    espn_pid = _clean_text(row.get("espn_player_id") or row.get("espn_id"))
    if espn_pid:
        return f"espn:{espn_pid}"
    pname = _clean_text(row.get("player_name") or row.get("player_display_name") or row.get("name"))
    if pname:
        team_text = _clean_text(row.get("team")) or ""
        return f"name:{team_text}:{normalize_nfl_player_name(pname)}"
    if fallback_index is not None:
        return f"row:{fallback_index}"
    return "row:unknown"


def _first_present(rows, key):
    for row in rows:
        if isinstance(row, dict) and key in row:
            value = _clean(row.get(key))
            if value is not None:
                return value
    return None


def _matchup_from_row(row):
    matchup = _clean_text(row.get("matchup") if isinstance(row, dict) else None)
    if matchup:
        return matchup
    home = _clean_text(row.get("home_team")) if isinstance(row, dict) else None
    away = _clean_text(row.get("away_team")) if isinstance(row, dict) else None
    if home and away:
        return f"{away} @ {home}"
    return None


def _rows_from_input(value):
    """Coerce a DataFrame / record list / slate dict into a list of dicts."""
    if value is None:
        return []
    if isinstance(value, pd.DataFrame):
        return value.to_dict("records") if not value.empty else []
    if isinstance(value, (list, tuple)):
        return [dict(r) for r in value if isinstance(r, dict)]
    if isinstance(value, dict):
        for key in ("props_df", "props", "rows", "scored_df", "candidates"):
            if key in value and value.get(key) is not None:
                return _rows_from_input(value.get(key))
        return []
    return []


def _is_in_population(row):
    if not isinstance(row, dict) or "in_training_population" not in row:
        return False
    return _bool_value(row.get("in_training_population"), False) is True


def _prior_games(row):
    return _num(row.get("prior_games")) if isinstance(row, dict) else None


def _row_injury_status(row):
    """Player injury status, tolerating a bare ``status`` injury label."""
    if not isinstance(row, dict):
        return None
    direct = _clean(row.get("injury_status") or row.get("report_status"))
    if direct is not None:
        return direct
    status = _clean(row.get("status"))
    if status is not None and _injury_block_reason(status, skip_questionable=True) is not None:
        return status
    return None


_HEALTHY_INJURY_STATUSES = {"", "active", "healthy", "probable", "none", "ok", "false", "note"}
_GAME_STATUS_TOKENS = {"scheduled", "final", "postponed", "delayed", "in progress", "halftime"}


def _injury_block_reason(status, skip_questionable=True):
    """Allowlist healthy statuses; block everything else (fail closed).

    Returns a canonical reason ('Injured Reserve' / 'Out' / 'Doubtful' /
    'Questionable'), the original status text for other blockers
    (Suspended, PUP, Reserve/NFI, ...), or None when healthy/allowed.
    Questionable blocks only when ``skip_questionable``; ESPN game-status
    enums (STATUS_SCHEDULED, ...) leaking via a bare ``status`` field are
    not player injury statuses and never block.
    """
    text = _clean_text(status)
    if not text:
        return None
    norm = text.strip().lower().replace("_", " ").replace("-", " ")
    norm = re.sub(r"\s+", " ", norm)
    if norm in _HEALTHY_INJURY_STATUSES:
        return None
    if norm.startswith("status ") or norm in _GAME_STATUS_TOKENS:
        return None
    if "injured reserve" in norm or norm == "ir" or "reserve injured" in norm:
        return "Injured Reserve"
    if norm == "out" or norm.startswith("out "):
        return "Out"
    if norm == "doubtful" or norm.startswith("doubtful"):
        return "Doubtful"
    if norm == "questionable" or norm.startswith("questionable"):
        return "Questionable" if skip_questionable else None
    return text


def _raw_best(row):
    """Raw (ungated) best side/ev/odds/prob from over_ev/under_ev/best_ev."""
    over_only = _over_only_value(row)
    candidates = []
    ev_over = _num(row.get("over_ev"))
    if ev_over is not None:
        candidates.append(("over", ev_over, _num(row.get("over_price")), _num(row.get("p_over"))))
    ev_under = _num(row.get("under_ev")) if not over_only else None
    if ev_under is not None:
        candidates.append(("under", ev_under, _num(row.get("under_price")), _num(row.get("p_under"))))
    if candidates:
        side, ev, odds, prob = max(candidates, key=lambda c: c[1])
        return {"side": side, "ev": ev, "odds": odds, "prob": prob}
    best_ev = _num(row.get("best_ev"))
    if best_ev is not None:
        side = _clean_text(row.get("best_side") or row.get("side"))
        side = side.lower() if side else None
        if side not in ("over", "under") or (side == "under" and _over_only_value(row)):
            return {"side": None, "ev": None, "odds": None, "prob": None}
        odds = _num(row.get("over_price") if side == "over" else row.get("under_price")) if side else None
        prob = _num(row.get("p_over") if side == "over" else row.get("p_under")) if side else None
        return {"side": side, "ev": best_ev, "odds": odds, "prob": prob}
    return {"side": None, "ev": None, "odds": None, "prob": None}


def _selection(row, side):
    player = _clean_text(row.get("player_name") or row.get("player_display_name") or row.get("name")) or "Player"
    prop_type = _clean_text(row.get("prop_type")) or ""
    display = _clean_text(row.get("display_line"))
    line = _num(row.get("line"))
    if display is None and line is not None:
        display = _fmt_line(line)
    if prop_type == "Anytime TD" or (display and display.lower() == "anytime td"):
        return f"{player} Anytime TD" if side != "under" else f"{player} No Anytime TD"
    disp = f"{display or ''} {prop_type}".strip()
    if side == "under":
        return f"{player} Under {disp}".strip()
    return f"{player} Over {disp}".strip()


def _base_row_dict(row):
    return {
        "game_id": _clean(row.get("game_id")),
        "nfl_game_id": _clean(row.get("nfl_game_id") or row.get("game_id")),
        "espn_event_id": (str(row.get("espn_event_id")) if _clean(row.get("espn_event_id")) is not None else None),
        "season": _clean(row.get("season")),
        "week": _clean(row.get("week")),
        "commence_time": _clean(row.get("commence_time")),
        "game_date": _clean(row.get("game_date")) or eastern_date(row.get("commence_time")),
        "matchup": _matchup_from_row(row),
        "home_team": _clean(row.get("home_team")),
        "away_team": _clean(row.get("away_team")),
        "player_id": _clean(row.get("player_id") or row.get("gsis_id")),
        "espn_player_id": (str(row.get("espn_player_id")) if _clean(row.get("espn_player_id")) is not None else None),
        "player_name": _clean(row.get("player_name") or row.get("player_display_name") or row.get("name")),
        "team": _clean(row.get("team")),
        "opponent": _clean(row.get("opponent")),
        "position": _clean(row.get("position")),
        "prop_type": _clean(row.get("prop_type")),
        "line": _num(row.get("line")),
        "display_line": _clean(row.get("display_line")),
        "is_alternate": _bool_value(row.get("is_alternate"), False) is True,
        "over_only": _over_only_value(row),
        "injury_status": _row_injury_status(row),
        "last_updated": _clean(row.get("last_updated")),
        "best_over_book": _clean(row.get("best_over_book")) or _clean(row.get("bookmaker")),
        "best_under_book": None if _over_only_value(row) else (
            _clean(row.get("best_under_book")) or _clean(row.get("bookmaker"))),
    }


# ---------------------------------------------------------------------------
# Alt-line ladders
# ---------------------------------------------------------------------------

def _rung_from_row(row):
    line = _num(row.get("line"))
    display = _clean_text(row.get("display_line"))
    if display is None and line is not None:
        if _clean_text(row.get("prop_type")) == "Anytime TD" and abs(line - 0.5) < 1e-9:
            display = "Anytime TD"
        else:
            display = _fmt_line(line)
    raw = _raw_best(row)
    bookmaker = _clean(row.get(f"best_{raw['side']}_book")) or _clean(row.get("bookmaker"))
    if bookmaker is None:
        bookmaker = _clean(row.get("best_over_book")) or _clean(row.get("best_under_book"))
    return {
        **_base_row_dict(row),
        "model_status": _clean(row.get("model_status")),
        "display_line": display,
        "p_over": _num(row.get("p_over")),
        "p_under": _num(row.get("p_under")),
        "p_push": _num(row.get("p_push")),
        "fair_over_odds": _num(row.get("fair_over_odds")),
        "fair_under_odds": _num(row.get("fair_under_odds")),
        "min_profitable_over_odds": _num(row.get("min_profitable_over_odds")),
        "min_profitable_under_odds": _num(row.get("min_profitable_under_odds")),
        "over_price": _num(row.get("over_price")),
        "under_price": None if _over_only_value(row) else _num(row.get("under_price")),
        "bookmaker": bookmaker,
        "over_ev": _num(row.get("over_ev")),
        "under_ev": None if _over_only_value(row) else _num(row.get("under_ev")),
        "best_side": raw["side"],
        "best_ev": raw["ev"],
        "pricing_mode": _clean(row.get("pricing_mode")),
        "odds_estimated": (_clean(row.get("pricing_mode")) == "ESTIMATED_MAIN_ODDS"
                           or _odds_estimated_value(row.get("odds_estimated"))),
    }


def build_alt_line_ladders(scored_df):
    """Group scored prop rows into main + milestone ladders per player/prop."""
    rows = _rows_from_input(scored_df)
    groups = {}
    order = []
    for idx, row in enumerate(rows):
        if not isinstance(row, dict):
            continue
        game_key = _clean_text(row.get("game_id"))
        if game_key is None:
            espn = _clean_text(row.get("espn_event_id") or row.get("event_id"))
            game_key = f"espn:{espn}" if espn else "nogame"
        key = (game_key, _player_key(row, idx), _clean_text(row.get("prop_type")) or "")
        if key not in groups:
            groups[key] = []
            order.append(key)
        groups[key].append(row)

    ladders = []
    for key in order:
        grows = groups[key]
        rungs = [_rung_from_row(r) for r in grows]
        rungs.sort(key=lambda r: (r["line"] is None, r["line"] if r["line"] is not None else 0.0))
        main_line = next((dict(r) for r in rungs if not r["is_alternate"]), None)

        # Best priced rung: LIVE_BOOK_ODDS preferred over ESTIMATED_MAIN_ODDS,
        # then highest finite EV. Never fabricated on FAIR_ODDS_ONLY rows.
        best_priced = None
        best_key = None
        for rung in rungs:
            mode = rung.get("pricing_mode")
            if mode not in ("LIVE_BOOK_ODDS", "ESTIMATED_MAIN_ODDS"):
                continue
            mode_rank = int(mode == "LIVE_BOOK_ODDS" and not rung.get("odds_estimated"))
            side_candidates = []
            if rung.get("over_ev") is not None:
                side_candidates.append(("over", rung["over_ev"], rung.get("over_price")))
            if rung.get("under_ev") is not None and not rung.get("over_only"):
                side_candidates.append(("under", rung["under_ev"], rung.get("under_price")))
            for side, ev, price in side_candidates:
                cand_key = (mode_rank, ev)
                if best_key is None or cand_key > best_key:
                    best_key = cand_key
                    best_priced = {
                        **rung, "side": side, "best_side": side, "ev": ev, "best_ev": ev,
                        "bookmaker": rung.get(f"best_{side}_book") or rung.get("bookmaker"),
                        "odds": price, "price": price, "rung": dict(rung),
                    }

        # Sweet-spot milestone for unpriced (FAIR_ODDS_ONLY) ladders.
        prop_type_val = _clean_text(_first_present(grows, "prop_type")) or ""
        fair_pool = [
            r for r in rungs
            if r.get("pricing_mode") == "FAIR_ODDS_ONLY" and r.get("p_over") is not None
            and (r.get("is_alternate") or prop_type_val == "Anytime TD")
        ]
        if not fair_pool:
            fair_pool = [
                r for r in rungs
                if r.get("pricing_mode") == "FAIR_ODDS_ONLY" and r.get("p_over") is not None
            ]
        sweet_spot = None
        if fair_pool:
            in_range = [r for r in fair_pool if 0.30 <= r["p_over"] <= 0.70]
            pool = in_range if in_range else fair_pool
            chosen = min(pool, key=lambda r: (abs(r["p_over"] - 0.50), r["line"] if r["line"] is not None else 0.0))
            sweet_spot = {**chosen, "side": "over"}

        in_pop_raw = _first_present(grows, "in_training_population")
        ladders.append(_jsonable({
            "game_id": _clean(_first_present(grows, "game_id")),
            "espn_event_id": (str(_first_present(grows, "espn_event_id"))
                              if _first_present(grows, "espn_event_id") is not None else None),
            "matchup": _matchup_from_row({**grows[0],
                                          "matchup": _first_present(grows, "matchup"),
                                          "home_team": _first_present(grows, "home_team"),
                                          "away_team": _first_present(grows, "away_team")}),
            "commence_time": _clean(_first_present(grows, "commence_time")),
            "player_id": _clean(_first_present(grows, "player_id") or _first_present(grows, "gsis_id")),
            "espn_player_id": (str(_first_present(grows, "espn_player_id"))
                               if _first_present(grows, "espn_player_id") is not None else None),
            "player_name": _clean(_first_present(grows, "player_name") or _first_present(grows, "player_display_name")),
            "team": _clean(_first_present(grows, "team")),
            "opponent": _clean(_first_present(grows, "opponent")),
            "position": _clean(_first_present(grows, "position")),
            "prop_type": prop_type_val or None,
            "proj_mean": _num(_first_present(grows, "proj_mean")),
            "proj_median": _num(_first_present(grows, "proj_median")),
            "proj_std": _num(_first_present(grows, "proj_std")),
            "in_training_population": (None if in_pop_raw is None else _bool_value(in_pop_raw, False)),
            "prior_games": _num(_first_present(grows, "prior_games")),
            "model_status": _clean(_first_present(grows, "model_status")),
            "injury_status": _clean(_first_present(grows, "injury_status")),
            "main_line": main_line,
            "rungs": rungs,
            "best_priced_rung": best_priced,
            "sweet_spot_milestone": sweet_spot,
        }))
    return ladders


# ---------------------------------------------------------------------------
# Slate scoring
# ---------------------------------------------------------------------------

def _game_meta_from_records(records):
    meta_by_key = {}
    metas = []
    for rec in records or []:
        if not isinstance(rec, dict):
            continue
        gid = rec.get("game_id")
        eid = rec.get("espn_event_id") or rec.get("event_id")
        commence = rec.get("commence_time")
        home = _clean_text(rec.get("home_team"))
        away = _clean_text(rec.get("away_team"))
        season = rec.get("season")
        week = rec.get("week")
        # Odds-feed rows carry market fields instead of prop identity.
        spread_point = _num(rec.get("spread_point")) if rec.get("market_type") == "spreads" else None
        total_point = _num(rec.get("total_point")) if rec.get("market_type") == "totals" else None
        if spread_point is None and "spread_line" in rec:
            spread_point = _num(rec.get("spread_line"))
        if total_point is None and "total_line" in rec:
            total_point = _num(rec.get("total_line"))
        entry = None
        for cand in (str(gid) if gid is not None else None, str(eid) if eid is not None else None):
            if cand is not None and cand in meta_by_key:
                entry = meta_by_key[cand]
                break
        if entry is None:
            entry = {
                "game_id": gid,
                "espn_event_id": str(eid) if eid is not None else None,
                "season": season,
                "week": week,
                "commence_time": commence,
                "home_team": home,
                "away_team": away,
                "matchup": f"{away} @ {home}" if home and away else None,
                "neutral_site": _bool_value(rec.get("neutral_site"), False) is True,
                "indoor": _bool_value(rec.get("indoor"), False) is True,
                "venue_name": _clean(rec.get("venue_name")),
                "game_date": eastern_date(commence) if commence else None,
                "spread_line": spread_point,
                "total_line": total_point,
            }
            metas.append(entry)
        else:
            for field, value in (
                ("season", season), ("week", week), ("commence_time", commence),
                ("home_team", home), ("away_team", away), ("venue_name", _clean(rec.get("venue_name"))),
            ):
                if entry.get(field) is None and value is not None:
                    entry[field] = value
            if _bool_value(rec.get("indoor"), False) is True:
                entry["indoor"] = True
            if _bool_value(rec.get("neutral_site"), False) is True:
                entry["neutral_site"] = True
            if entry.get("spread_line") is None and spread_point is not None:
                entry["spread_line"] = spread_point
            if entry.get("total_line") is None and total_point is not None:
                entry["total_line"] = total_point
            if not entry.get("matchup") and entry.get("home_team") and entry.get("away_team"):
                entry["matchup"] = f"{entry['away_team']} @ {entry['home_team']}"
            if not entry.get("game_date") and entry.get("commence_time"):
                entry["game_date"] = eastern_date(entry["commence_time"])
        for cand in (gid, str(gid) if gid is not None else None, str(eid) if eid is not None else None):
            if cand is not None:
                meta_by_key[cand] = entry
        s_num, w_num = _num(season), _num(week)
        h_norm = normalize_nfl_team_abbrev(home) or home
        a_norm = normalize_nfl_team_abbrev(away) or away
        if s_num is not None and w_num is not None and h_norm and a_norm:
            meta_by_key[(int(s_num), int(w_num), h_norm, a_norm)] = entry
            meta_by_key[(int(s_num), int(w_num), a_norm, h_norm)] = entry
    return meta_by_key, metas


def _lookup_weather(weather_by_game, meta):
    if not isinstance(weather_by_game, dict) or not weather_by_game:
        return {}
    candidates = [
        meta.get("game_id"),
        str(meta.get("game_id")) if meta.get("game_id") is not None else None,
        meta.get("espn_event_id"),
        str(meta.get("espn_event_id")) if meta.get("espn_event_id") is not None else None,
    ]
    s_num, w_num = _num(meta.get("season")), _num(meta.get("week"))
    h_norm = normalize_nfl_team_abbrev(meta.get("home_team")) or _clean_text(meta.get("home_team"))
    a_norm = normalize_nfl_team_abbrev(meta.get("away_team")) or _clean_text(meta.get("away_team"))
    if s_num is not None and w_num is not None and h_norm and a_norm:
        candidates.append((int(s_num), int(w_num), h_norm, a_norm))
        candidates.append((int(s_num), int(w_num), a_norm, h_norm))
    for cand in candidates:
        if cand is not None and cand in weather_by_game:
            found = weather_by_game[cand]
            return dict(found) if isinstance(found, dict) else {}
    return {}


def _injury_index(injuries_by_team):
    by_espn = {}
    by_team_name = {}
    by_name = {}
    for team_key, entries in (injuries_by_team or {}).items():
        team_norm = normalize_nfl_team_abbrev(team_key) or _clean_text(team_key) or ""
        for entry in entries or []:
            if not isinstance(entry, dict):
                continue
            athlete = entry.get("athlete") if isinstance(entry.get("athlete"), dict) else {}
            name = (entry.get("player") or entry.get("player_name") or entry.get("name")
                    or athlete.get("displayName") or athlete.get("fullName"))
            espn_id = entry.get("espn_id") or entry.get("espn_player_id") or athlete.get("id")
            status = entry.get("status") or entry.get("injury_status") or entry.get("report_status")
            if espn_id is not None and _clean(status) is not None:
                by_espn.setdefault(str(espn_id), _clean(status))
            if name and _clean(status) is not None:
                norm = normalize_nfl_player_name(name)
                by_team_name.setdefault((team_norm, norm), _clean(status))
                by_name.setdefault(norm, _clean(status))
    return by_espn, by_team_name, by_name


def _injury_status_for(row, index):
    by_espn, by_team_name, by_name = index
    for cand in (row.get("espn_player_id"), row.get("espn_id")):
        if cand is not None and _clean(cand) is not None and str(cand) in by_espn:
            return by_espn[str(cand)]
    name = row.get("player_name") or row.get("player_display_name") or row.get("name")
    if name:
        norm = normalize_nfl_player_name(name)
        team_norm = normalize_nfl_team_abbrev(row.get("team")) or _clean_text(row.get("team")) or ""
        if (team_norm, norm) in by_team_name:
            return by_team_name[(team_norm, norm)]
        if not team_norm and norm in by_name:
            return by_name[norm]
    return None


def build_prop_slate_context(filtered_records, odds_records=None, *, season=None, week=None,
                             season_type=None, db_path=None, now=None, injected=False,
                             injuries_by_team=None, weather_by_game=None):
    """Build game meta / weather / injuries context for prop scoring.

    Shared by ``score_nfl_props_slate`` (the prop card) and live capture in
    ``clv_tracker`` so logged predictions match the card. When ``injected``
    is true no odds/weather/injury fetches are made (caller supplied data);
    otherwise the same free ESPN fetches the card makes are attempted and
    failures fall back to empty context exactly as in the card.
    """
    now = _coerce_now(now)
    filtered_df = pd.DataFrame(list(filtered_records)) if filtered_records is not None else pd.DataFrame()
    # --- Game meta (odds feed when available, props as fallback/fill) ---
    _odds_supplied = odds_records is not None
    if odds_records is None:
        odds_records = []
    if not _odds_supplied and not injected:
        try:
            fetch_season, fetch_week, fetch_type = season, week, season_type
            if week is not None and season_type is None:
                mapped = _espn_score_query(season, week)
                if mapped:
                    fetch_season, fetch_week, fetch_type = mapped
            odds_result = fetch_espn_nfl_odds(
                season=fetch_season, week=fetch_week, season_type=fetch_type,
                include_completed=False, save_snapshots=False, db_path=db_path,
            )
            if isinstance(odds_result, tuple):
                odds_frame = odds_result[0]
            else:
                odds_frame = odds_result
            if isinstance(odds_frame, pd.DataFrame) and len(odds_frame):
                odds_records = odds_frame.to_dict("records")
            elif isinstance(odds_frame, (list, tuple)):
                odds_records = [dict(r) for r in odds_frame if isinstance(r, dict)]
        except Exception:
            odds_records = []

    meta_by_id, metas = _game_meta_from_records(odds_records)
    # Fill / create meta from the (filtered) props themselves so a failed
    # odds fetch still leaves complete game context for the featurizer.
    props_meta_by_id, props_metas = _game_meta_from_records(
        filtered_df.to_dict("records") if len(filtered_df) else []
    )
    for pmeta in props_metas:
        existing = None
        for cand in (pmeta.get("game_id"), str(pmeta.get("game_id")) if pmeta.get("game_id") is not None else None,
                     pmeta.get("espn_event_id"), str(pmeta.get("espn_event_id")) if pmeta.get("espn_event_id") is not None else None):
            if cand is not None and cand in meta_by_id:
                existing = meta_by_id[cand]
                break
        if existing is None:
            metas.append(pmeta)
            existing = pmeta
        else:
            for field in ("season", "week", "commence_time", "home_team", "away_team", "venue_name"):
                if existing.get(field) is None and pmeta.get(field) is not None:
                    existing[field] = pmeta[field]
            if not existing.get("matchup") and pmeta.get("matchup"):
                existing["matchup"] = pmeta["matchup"]
        for cand in (pmeta.get("game_id"), str(pmeta.get("game_id")) if pmeta.get("game_id") is not None else None,
                     pmeta.get("espn_event_id"), str(pmeta.get("espn_event_id")) if pmeta.get("espn_event_id") is not None else None):
            if cand is not None:
                meta_by_id[cand] = existing
    _ = props_meta_by_id

    # --- Weather normalization (non-mutating, identical to weekly_card) ---
    records = filtered_df.to_dict("records")
    event_ids = list(dict.fromkeys(
        eid for rec in records
        if (eid := _clean_text(rec.get("espn_event_id") or rec.get("event_id")))
    ))
    if weather_by_game is None and not injected and event_ids:
        try:
            weather_by_game = fetch_espn_nfl_weather(event_ids)
        except Exception:
            weather_by_game = {}
    normalized_weather = {}
    for meta in metas:
        weather = _lookup_weather(weather_by_game, meta)
        weather = dict(weather) if isinstance(weather, dict) else {}
        is_indoor = bool(meta.get("indoor") or (weather or {}).get("indoor"))
        if is_indoor:
            weather = {
                **weather,
                "indoor": True,
                "temp": 70.0,
                "wind": 0.0,
                "precip_pct": 0.0,
            }
            meta["indoor"] = True
        for cand in (meta.get("game_id"), str(meta.get("game_id")) if meta.get("game_id") is not None else None,
                     meta.get("espn_event_id"), str(meta.get("espn_event_id")) if meta.get("espn_event_id") is not None else None):
            if cand is not None:
                normalized_weather[cand] = weather

    # --- Injuries ---
    if injuries_by_team is None and not injected:
        try:
            injuries_by_team = fetch_espn_nfl_injuries(event_ids=event_ids) if event_ids else {}
        except Exception:
            injuries_by_team = {}
        if not isinstance(injuries_by_team, dict):
            injuries_by_team = {}

    return {
        "game_meta_by_id": meta_by_id,
        "metas": metas,
        "injuries_by_team": injuries_by_team or {},
        "weather_by_game": normalized_weather,
        "event_ids": event_ids,
    }


def score_nfl_props_slate(season=None, week=None, season_type=None, source="auto",
                          include_alternates=True, include_completed=False,
                          save_snapshots=False, db_path=None, model_dir=None,
                          props_df=None, odds_df=None, injuries_by_team=None,
                          weather_by_game=None, now=None):
    """Score a pre-game NFL prop slate. See module docstring for the pipeline."""
    now = _coerce_now(now)
    injected = props_df is not None or odds_df is not None
    fetched_label = None

    if props_df is None:
        result = fetch_nfl_player_props(
            season=season, week=week, season_type=season_type, source=source,
            include_alternates=include_alternates, include_completed=include_completed,
            save_snapshots=save_snapshots, db_path=db_path, now=now,
        )
        if isinstance(result, tuple):
            props_df, fetched_label = result[0], result[1] if len(result) > 1 else None
        else:
            props_df = result
    if props_df is None:
        props_df = pd.DataFrame()
    elif not isinstance(props_df, pd.DataFrame):
        props_df = pd.DataFrame(list(props_df))

    original_df = props_df.reset_index(drop=True)
    # Strict pre-game filter + explicit tip-off check (fails closed inside
    # _filter_pregame_props for rows with neither status nor commence_time).
    if len(original_df):
        pregame_df = _filter_pregame_props(original_df, now=now)
        if len(pregame_df):
            keep = [
                idx for idx, row in pregame_df.iterrows()
                if _parse_utc(row.get("commence_time")) and not has_tipped_off(row.get("commence_time"), now)
            ]
            filtered_df = pregame_df.loc[keep].reset_index(drop=True) if keep else pregame_df.iloc[0:0].copy()
        else:
            filtered_df = pregame_df
    else:
        filtered_df = original_df.copy()

    def _game_key(rec):
        gid = _clean_text(rec.get("game_id"))
        if gid:
            return gid
        eid = _clean_text(rec.get("espn_event_id") or rec.get("event_id"))
        return f"espn:{eid}" if eid else "nogame"

    kept_games = {_game_key(r) for r in (filtered_df.to_dict("records") if len(filtered_df) else [])}
    live_games_skipped = []
    seen_games = set()
    for rec in (original_df.to_dict("records") if len(original_df) else []):
        gkey = _game_key(rec)
        if gkey in seen_games:
            continue
        seen_games.add(gkey)
        if gkey in kept_games:
            continue
        matchup = _matchup_from_row(rec)
        if not matchup:
            matchup = _clean_text(rec.get("game_id")) or _clean_text(rec.get("espn_event_id") or rec.get("event_id")) or gkey
        if matchup not in live_games_skipped:
            live_games_skipped.append(matchup)

    _odds_records = None
    if odds_df is not None:
        if isinstance(odds_df, pd.DataFrame):
            _odds_records = odds_df.to_dict("records") if len(odds_df) else []
        else:
            _odds_records = [dict(r) for r in odds_df if isinstance(r, dict)]
    _ctx = build_prop_slate_context(
        filtered_df.to_dict("records") if len(filtered_df) else [],
        odds_records=_odds_records,
        season=season, week=week, season_type=season_type, db_path=db_path,
        now=now, injected=injected,
        injuries_by_team=injuries_by_team, weather_by_game=weather_by_game,
    )
    meta_by_id = _ctx["game_meta_by_id"]
    metas = _ctx["metas"]
    injuries_by_team = _ctx["injuries_by_team"]
    normalized_weather = _ctx["weather_by_game"]
    records = filtered_df.to_dict("records")
    event_ids = _ctx["event_ids"]

    # --- Best prices across books, then honest Milestone-2 pricing ---
    best_df = best_lines_by_player_prop(filtered_df) if len(filtered_df) else filtered_df.copy()
    scored = predict_nfl_props(
        best_df,
        game_meta_by_id=meta_by_id,
        injuries_by_team=injuries_by_team or {},
        weather_by_game=normalized_weather,
        db_path=db_path,
        model_dir=model_dir,
        allow_informational_stakes=False,
    )
    if scored is None:
        scored = pd.DataFrame()
    elif not isinstance(scored, pd.DataFrame):
        scored = pd.DataFrame(list(scored))
    scored = scored.copy()

    injury_idx = _injury_index(injuries_by_team or {})
    # Best-line consolidation drops non-quote columns.
    prior_status = {(_player_key(r), r.get("game_id")): _row_injury_status(r)
                    for r in records if _row_injury_status(r)}
    if len(scored):
        scored["injury_status"] = [
            _injury_status_for(rec, injury_idx) or _row_injury_status(rec)
            or prior_status.get((_player_key(rec), rec.get("game_id")))
            for rec in scored.to_dict("records")
        ]
    elif "injury_status" not in scored.columns:
        scored["injury_status"] = pd.Series(dtype=object)

    # --- Go-live verdicts per prop market ---
    go_live_markets = {}
    if len(scored) and "prop_type" in scored.columns and "model_status" in scored.columns:
        for prop_type, group in scored.groupby("prop_type", dropna=False):
            verdict = _clean(group["model_status"].iloc[0]) if len(group) else None
            if _clean_text(prop_type):
                go_live_markets[str(prop_type)] = verdict or "INFORMATIONAL-ONLY"
    if not go_live_markets and _load_backtest_verdicts is not None:
        try:
            go_live_markets = dict(_load_backtest_verdicts(model_dir=model_dir) or {})
        except Exception:
            go_live_markets = {}
    informational_only = not any(
        str(v or "").strip().upper() == "GO-LIVE" for v in go_live_markets.values()
    )

    # --- Slate identity ---
    season_out = season
    week_out = week
    slate_date = None
    if metas:
        upcoming = [m for m in metas if m.get("commence_time") and not has_tipped_off(m.get("commence_time"), now)]
        chosen = upcoming or metas
        if season_out is None:
            season_out = next((m.get("season") for m in chosen if m.get("season") is not None), None)
        if week_out is None:
            week_out = next((m.get("week") for m in chosen if m.get("week") is not None), None)
        commences = sorted(str(m["commence_time"]) for m in chosen if m.get("commence_time"))
        slate_date = eastern_date(commences[0]) if commences else None
    if slate_date is None:
        records = scored.to_dict("records") if len(scored) else (filtered_df.to_dict("records") if len(filtered_df) else [])
        commences = sorted(str(r["commence_time"]) for r in records if isinstance(r, dict) and r.get("commence_time") is not None and str(r.get("commence_time")) != "nan")
        slate_date = eastern_date(commences[0]) if commences else eastern_date(now.isoformat())
        if season_out is None and records:
            season_out = next((r.get("season") for r in records if isinstance(r, dict) and r.get("season") is not None), None)
        if week_out is None and records:
            week_out = next((r.get("week") for r in records if isinstance(r, dict) and r.get("week") is not None), None)

    props_records = _jsonable(scored.to_dict("records")) if len(scored) else []
    return {
        "sport": "nfl",
        "generated_at": now.isoformat(timespec="seconds"),
        "slate_date": slate_date,
        "season": season_out,
        "week": week_out,
        "source": fetched_label or source,
        "source_label": fetched_label or source,
        "go_live_markets": go_live_markets,
        "informational_only": bool(informational_only),
        "live_games_skipped": live_games_skipped,
        "props_df": scored,
        "props": props_records,
        "ladders": build_alt_line_ladders(scored),
        "slate": [
            {
                "game_id": m.get("game_id"),
                "espn_event_id": m.get("espn_event_id"),
                "season": m.get("season"),
                "week": m.get("week"),
                "commence_time": m.get("commence_time"),
                "home_team": m.get("home_team"),
                "away_team": m.get("away_team"),
                "matchup": m.get("matchup"),
                "game_date": m.get("game_date"),
                "neutral_site": bool(m.get("neutral_site")),
                "indoor": bool(m.get("indoor")),
                "venue_name": m.get("venue_name"),
            }
            for m in metas
        ],
        "injuries": injuries_by_team or {},
        "weather_by_game": {str(k): v for k, v in normalized_weather.items()},
    }


def save_nfl_scored_props(scored_slate, path=NFL_SCORED_PROPS_PATH):
    """Atomically save a scored prop slate (DataFrame replaced by records)."""
    if isinstance(scored_slate, pd.DataFrame):
        payload = {"sport": "nfl", "props": _jsonable(scored_slate.to_dict("records"))}
    elif isinstance(scored_slate, dict):
        payload = {k: v for k, v in scored_slate.items() if k != "props_df"}
        if "props" not in payload:
            payload["props"] = _rows_from_input(scored_slate)
    else:
        payload = {"sport": "nfl", "props": _rows_from_input(scored_slate)}
    return _atomic_write(path, _jsonable(payload))


# ---------------------------------------------------------------------------
# Card assembly (honest two-tier)
# ---------------------------------------------------------------------------

def _pick_dict(row, side, ev, odds, prob, stake, badge, is_informational):
    pick = _base_row_dict(row)
    price = _num(odds)
    fair = _num(row.get("fair_over_odds") if side == "over" else row.get("fair_under_odds"))
    bookmaker = pick.get(f"best_{side}_book") or _clean(row.get("bookmaker"))
    pick.update({
        "side": side,
        "best_side": side,
        "selection": _selection(row, side),
        "odds": price,
        "price": price,
        "decimal_odds": _decimal_odds(price),
        "bookmaker": bookmaker,
        "stake": round(float(stake or 0.0), 2),
        "model_prob": _num(prob),
        "p_push": _num(row.get("p_push")),
        "p_over": _num(row.get("p_over")),
        "p_under": _num(row.get("p_under")),
        "model_ev": _num(ev),
        "ev": _num(ev),
        "best_ev": _num(ev),
        "over_ev": _num(row.get("over_ev")),
        "under_ev": None if _over_only_value(row) else _num(row.get("under_ev")),
        "fair_odds": fair,
        "fair_over_odds": _num(row.get("fair_over_odds")),
        "fair_under_odds": _num(row.get("fair_under_odds")),
        "min_profitable_over_odds": _num(row.get("min_profitable_over_odds")),
        "min_profitable_under_odds": _num(row.get("min_profitable_under_odds")),
        "over_price": _num(row.get("over_price")),
        "under_price": None if _over_only_value(row) else _num(row.get("under_price")),
        "pricing_mode": _clean(row.get("pricing_mode")),
        "model_status": _clean(row.get("model_status")),
        "odds_estimated": (_clean(row.get("pricing_mode")) == "ESTIMATED_MAIN_ODDS"
                           or _odds_estimated_value(row.get("odds_estimated"))),
        "kelly_stake_frac": _num(row.get("kelly_stake_frac")) or 0.0,
        "proj_mean": _num(row.get("proj_mean")),
        "proj_median": _num(row.get("proj_median")),
        "proj_std": _num(row.get("proj_std")),
        "in_training_population": _bool_value(row.get("in_training_population"), False) is True,
        "prior_games": _num(row.get("prior_games")),
        "pricing_badge": badge,
        "is_informational": bool(is_informational),
    })
    return pick


def assemble_nfl_prop_card(scored_slate, bankroll=100.0, max_picks=DEFAULT_PROP_MAX_PICKS,
                           min_ev=DEFAULT_PROP_MIN_EV, max_per_player=DEFAULT_MAX_PER_PLAYER,
                           max_per_game=DEFAULT_MAX_PER_GAME, skip_questionable=True,
                           whole_dollars=True, now=None, existing_week_stake=0.0):
    """Assemble the honest two-tier prop card from a scored slate. No network."""
    slate = scored_slate if isinstance(scored_slate, dict) else {}
    rows = _rows_from_input(scored_slate)
    bankroll = max(0.0, _num(bankroll) or 0.0)
    now = _coerce_now(now)
    max_picks = max(int(max_picks or 0), 0)
    max_per_player = max(int(max_per_player or 0), 0)
    max_per_game = max(int(max_per_game or 0), 0)

    player_keys = [_player_key(row, idx) for idx, row in enumerate(rows)]

    def _game_key(row):
        return (_clean_text(row.get("game_id")) or _clean_text(row.get("espn_event_id"))
                or _matchup_from_row(row) or "nogame")

    passed_over = []
    passed_idx = set()

    def add_passed(idx, reason):
        if idx in passed_idx:
            return
        passed_idx.add(idx)
        row = rows[idx]
        raw = _raw_best(row)
        entry = _base_row_dict(row)
        entry.update({
            "selection": _selection(row, raw.get("side") or _clean_text(row.get("best_side")) or "over"),
            "side": raw.get("side") or _clean_text(row.get("best_side")),
            "reason": reason,
            "ev": raw.get("ev") if raw.get("ev") is not None else _num(row.get("best_ev")),
            "raw_best_ev": raw.get("ev"),
            "pricing_mode": _clean(row.get("pricing_mode")),
            "model_status": _clean(row.get("model_status")),
        })
        passed_over.append(entry)

    # Hard blocks shared by every tier.
    upcoming_rows = []
    hard_blocked = set()
    questionable_blocked = set()
    pop_blocked = set()        # out of population or no prior games
    for idx, row in enumerate(rows):
        kickoff = _parse_utc(row.get("commence_time"))
        if kickoff is None or has_tipped_off(kickoff, now):
            hard_blocked.add(idx)
            add_passed(idx, "missing or invalid kickoff" if kickoff is None else "game already started")
            continue
        upcoming_rows.append(row)
        status = _row_injury_status(row)
        hard = _injury_block_reason(status, skip_questionable=False)
        if hard:
            hard_blocked.add(idx)
            add_passed(idx, f"player listed {hard} (injury filter)")
            continue
        if _injury_block_reason(status, skip_questionable=True) == "Questionable" and skip_questionable:
            questionable_blocked.add(idx)
            add_passed(idx, "player listed Questionable (skip_questionable enabled)")
            # Questionable still blocks actionable/priced tiers below; it may
            # still appear as a fair-odds shopping target if in population.
        if not _is_in_population(row):
            pop_blocked.add(idx)
            add_passed(idx, "out of training population (rookie/out-of-population)")
        elif (_prior_games(row) or 0.0) <= 0:
            pop_blocked.add(idx)
            add_passed(idx, "no prior games (rookie)")

    def _blocked(idx, allow_questionable=False):
        if idx in hard_blocked or idx in pop_blocked:
            return True
        if not allow_questionable and idx in questionable_blocked:
            return True
        return False

    # ---- Tier 1: actionable (GO-LIVE + LIVE_BOOK_ODDS only) ----
    def _actionable_ev(row):
        side = _clean_text(row.get("best_side") or row.get("side"))
        side = side.lower() if side else None
        if side not in ("over", "under") or (side == "under" and _over_only_value(row)):
            return None, None, None, None
        ev = _num(row.get("best_ev"))
        side_ev = _num(row.get(f"{side}_ev"))
        if ev is not None and side_ev is not None and not math.isclose(ev, side_ev, abs_tol=1e-6):
            return None, None, None, None
        if ev is None:
            ev = side_ev
        if ev is None:
            ev = _num(row.get("model_ev") if row.get("model_ev") is not None else row.get("ev"))
        odds = _num(row.get(f"{side}_price", row.get("odds")))
        prob = _num(row.get("p_over") if side == "over" else row.get("p_under"))
        if prob is None:
            prob = _num(row.get("model_prob"))
        if _decimal_odds(odds) is None:
            return None, None, None, None
        push = _num(row.get("p_push")) or 0.0
        if prob is None or not 0 <= prob <= 1 or not 0 <= push <= 1 - prob + 1e-9:
            return None, None, None, None
        if prob * american_to_decimal(odds) + push - 1 < min_ev - 1e-9:
            return None, None, None, None
        return side, ev, odds, prob

    actionable_eligible = []
    for idx, row in enumerate(rows):
        if _blocked(idx):
            continue
        if str(_clean(row.get("model_status")) or "").strip().upper() != "GO-LIVE":
            continue
        if _clean(row.get("pricing_mode")) != "LIVE_BOOK_ODDS":
            continue
        if _odds_estimated_value(row.get("odds_estimated")):
            continue
        side, ev, odds, prob = _actionable_ev(row)
        if side is None or ev is None or ev < min_ev:
            continue
        actionable_eligible.append(idx)

    actionable_best = {}
    for idx in actionable_eligible:
        row = rows[idx]
        _, ev, _, _ = _actionable_ev(row)
        group_key = (player_keys[idx], _clean_text(row.get("prop_type")) or "")
        current = actionable_best.get(group_key)
        if current is None:
            actionable_best[group_key] = idx
        else:
            cur_ev = _actionable_ev(rows[current])[1]
            if ev > cur_ev:
                add_passed(current, "not the best-EV rung for player/prop across main + alt lines")
                actionable_best[group_key] = idx
            else:
                add_passed(idx, "not the best-EV rung for player/prop across main + alt lines")

    actionable_candidates = sorted(
        actionable_best.values(),
        key=lambda i: (-(_actionable_ev(rows[i])[1] or float("-inf")), _clean_text(rows[i].get("player_name")) or ""),
    )
    actionable_picks = []
    selected_actionable = set()
    per_player = {}
    per_game = {}
    units = 1 if whole_dollars else 100
    balance = Decimal(str(bankroll)) * units
    # Cumulative cap: stakes already logged this week eat into the budget.
    existing_units = int(Decimal(str(max(0.0, _num(existing_week_stake) or 0.0))) * units)
    remaining = max(0, int(balance * Decimal(str(MAX_WEEKLY_PROP_EXPOSURE))) - existing_units)
    for idx in actionable_candidates:
        row = rows[idx]
        pkey = player_keys[idx]
        gkey = _game_key(row)
        if len(actionable_picks) >= max_picks:
            add_passed(idx, f"max picks reached (max_picks={max_picks})")
            continue
        if per_player.get(pkey, 0) >= max_per_player:
            add_passed(idx, f"per-player cap reached (max_per_player={max_per_player})")
            continue
        if per_game.get(gkey, 0) >= max_per_game:
            add_passed(idx, f"per-game cap reached (max_per_game={max_per_game})")
            continue
        side, ev, odds, prob = _actionable_ev(row)
        kelly = _num(row.get("kelly_stake_frac")) or 0.0
        stake_units = min(int(balance * Decimal(str(kelly))), remaining)
        if stake_units <= 0:
            add_passed(idx, "weekly exposure exhausted" if not remaining else "Kelly stake below minimum unit")
            continue
        remaining -= stake_units
        stake = stake_units / units
        badge = f"[LIVE {_fmt_american(odds)}]" if odds is not None else "[LIVE BOOK ODDS]"
        actionable_picks.append(_pick_dict(row, side, ev, odds, prob, stake, badge, False))
        selected_actionable.add(idx)
        per_player[pkey] = per_player.get(pkey, 0) + 1
        per_game[gkey] = per_game.get(gkey, 0) + 1

    # ---- Tier 2: priced informational leans ($0 stake) ----
    lean_eligible = []
    for idx, row in enumerate(rows):
        if idx in selected_actionable or _blocked(idx):
            continue
        mode = _clean(row.get("pricing_mode"))
        is_go_live = str(_clean(row.get("model_status")) or "").strip().upper() == "GO-LIVE"
        if mode == "ESTIMATED_MAIN_ODDS":
            pass
        elif mode == "LIVE_BOOK_ODDS" and (not is_go_live or _odds_estimated_value(row.get("odds_estimated"))):
            pass
        else:
            continue
        raw = _raw_best(row)
        if raw.get("side") is None or raw.get("ev") is None or raw["ev"] < min_ev:
            continue
        lean_eligible.append(idx)

    lean_best = {}
    for idx in lean_eligible:
        row = rows[idx]
        ev = _raw_best(row)["ev"]
        group_key = (player_keys[idx], _clean_text(row.get("prop_type")) or "")
        current = lean_best.get(group_key)
        if current is None:
            lean_best[group_key] = idx
        else:
            cur_ev = _raw_best(rows[current])["ev"]
            if ev > cur_ev:
                add_passed(current, "not the best-priced rung for player/prop")
                lean_best[group_key] = idx
            else:
                add_passed(idx, "not the best-priced rung for player/prop")

    lean_candidates = sorted(
        lean_best.values(),
        key=lambda i: (-(_raw_best(rows[i])["ev"] or float("-inf")), _clean_text(rows[i].get("player_name")) or ""),
    )
    priced_leans = []
    per_player = {}
    per_game = {}
    for idx in lean_candidates:
        row = rows[idx]
        pkey = player_keys[idx]
        gkey = _game_key(row)
        if len(priced_leans) >= max_picks:
            add_passed(idx, f"max picks reached (max_picks={max_picks})")
            continue
        if per_player.get(pkey, 0) >= max_per_player:
            add_passed(idx, f"per-player cap reached (max_per_player={max_per_player})")
            continue
        if per_game.get(gkey, 0) >= max_per_game:
            add_passed(idx, f"per-game cap reached (max_per_game={max_per_game})")
            continue
        raw = _raw_best(row)
        if _clean(row.get("pricing_mode")) == "ESTIMATED_MAIN_ODDS" or _odds_estimated_value(row.get("odds_estimated")):
            badge = f"[EST {_fmt_american(raw.get('odds'))}]"
        else:
            badge = "[INFO ONLY]"
        priced_leans.append(_pick_dict(row, raw["side"], raw["ev"], raw.get("odds"), raw.get("prob"), 0.0, badge, True))
        per_player[pkey] = per_player.get(pkey, 0) + 1
        per_game[gkey] = per_game.get(gkey, 0) + 1

    # ---- Tier 3: fair-odds shopping targets ($0 stake) ----
    fair_eligible = []
    for idx, row in enumerate(rows):
        if idx in selected_actionable or _blocked(idx, allow_questionable=True):
            continue
        if _clean(row.get("pricing_mode")) != "FAIR_ODDS_ONLY":
            continue
        is_alt = _bool_value(row.get("is_alternate"), False) is True
        if not (is_alt or _clean(row.get("prop_type")) == "Anytime TD"):
            continue
        if _num(row.get("p_over")) is None or _num(row.get("fair_over_odds")) is None:
            continue
        fair_eligible.append(idx)

    fair_best = {}
    for idx in fair_eligible:
        row = rows[idx]
        dist = abs(_num(row.get("p_over")) - 0.50)
        group_key = (player_keys[idx], _clean_text(row.get("prop_type")) or "")
        current = fair_best.get(group_key)
        if current is None:
            fair_best[group_key] = idx
        else:
            cur_dist = abs(_num(rows[current].get("p_over")) - 0.50)
            if dist < cur_dist:
                add_passed(current, "not the sweet-spot milestone for player/prop (closest p_over to 0.50)")
                fair_best[group_key] = idx
            else:
                add_passed(idx, "not the sweet-spot milestone for player/prop (closest p_over to 0.50)")

    fair_candidates = sorted(
        fair_best.values(),
        key=lambda i: (abs(_num(rows[i].get("p_over")) - 0.50), _clean_text(rows[i].get("player_name")) or ""),
    )
    fair_odds_shopping = []
    per_player = {}
    per_game = {}
    for idx in fair_candidates:
        row = rows[idx]
        pkey = player_keys[idx]
        gkey = _game_key(row)
        if len(fair_odds_shopping) >= max_picks:
            add_passed(idx, f"max picks reached (max_picks={max_picks})")
            continue
        if per_player.get(pkey, 0) >= max_per_player:
            add_passed(idx, f"per-player cap reached (max_per_player={max_per_player})")
            continue
        if per_game.get(gkey, 0) >= max_per_game:
            add_passed(idx, f"per-game cap reached (max_per_game={max_per_game})")
            continue
        pick = _pick_dict(
            row, "over", _num(row.get("over_ev")), _num(row.get("fair_over_odds")),
            _num(row.get("p_over")), 0.0, "[FAIR ODDS ONLY]", True,
        )
        pick["target_odds"] = _num(row.get("min_profitable_over_odds"))
        pick["shop_at_or_above"] = _num(row.get("min_profitable_over_odds"))
        fair_odds_shopping.append(pick)
        per_player[pkey] = per_player.get(pkey, 0) + 1
        per_game[gkey] = per_game.get(gkey, 0) + 1

    for skipped in slate.get("live_games_skipped") or []:
        text = str(skipped)
        passed_over.append({
            "selection": text,
            "matchup": text,
            "reason": "live game skipped (pre-game filter)",
        })

    # ---- Go-live banner / markets ----
    go_live_markets = dict(slate.get("go_live_markets") or {})
    for row in rows:
        prop = _clean(row.get("prop_type"))
        verdict = _clean_text(row.get("model_status"))
        if prop and (prop not in go_live_markets or (verdict or "").upper() == "GO-LIVE"):
            go_live_markets[prop] = verdict or "INFORMATIONAL-ONLY"
    live_markets = [
        k for k, v in go_live_markets.items()
        if str(v or "").strip().upper() == "GO-LIVE"
    ]
    informational_only = not live_markets
    if live_markets:
        go_live_banner = (
            f"GO-LIVE markets: {', '.join(sorted(live_markets))} — actionable picks are sized "
            "only on LIVE_BOOK_ODDS rows in GO-LIVE markets. All other markets are "
            "CALIBRATED / INFORMATIONAL-ONLY ($0 informational leans only)."
        )
    else:
        go_live_banner = (
            "CALIBRATED / INFORMATIONAL-ONLY — no prop market is GO-LIVE. "
            "Actionable picks require GO-LIVE + LIVE_BOOK_ODDS (none today, so "
            "total recommended stake is $0.00); priced lines are informational "
            "leans and unpriced milestones are fair-odds shopping targets only."
        )

    ladders = build_alt_line_ladders(upcoming_rows) if rows else [
        ladder for ladder in slate.get("ladders") or []
        if _parse_utc(ladder.get("commence_time")) and not has_tipped_off(ladder.get("commence_time"), now)
    ]
    total_recommended_stake = round(sum(float(p.get("stake") or 0.0) for p in actionable_picks), 2)

    card = {
        "sport": "nfl",
        "generated_at": slate.get("generated_at") or datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "season": slate.get("season"),
        "week": slate.get("week"),
        "slate_date": slate.get("slate_date"),
        "source": slate.get("source"),
        "go_live_markets": go_live_markets,
        "informational_only": bool(informational_only),
        "go_live_banner": go_live_banner,
        "settings": {
            "bankroll": bankroll,
            "max_picks": max_picks,
            "min_ev": min_ev,
            "max_per_player": max_per_player,
            "max_per_game": max_per_game,
            "skip_questionable": bool(skip_questionable),
            "whole_dollars": bool(whole_dollars),
            "max_weekly_prop_exposure": MAX_WEEKLY_PROP_EXPOSURE,
            "existing_week_stake": float(max(0.0, _num(existing_week_stake) or 0.0)),
        },
        "live_games_skipped": list(slate.get("live_games_skipped") or []),
        "actionable_picks": actionable_picks,
        "picks": actionable_picks,
        "priced_leans": priced_leans,
        "fair_odds_shopping": fair_odds_shopping,
        "passed_over": passed_over,
        "total_recommended_stake": float(total_recommended_stake),
        "candidates_scored": len(rows),
        "ladders": ladders,
        "injuries": slate.get("injuries") or {},
    }
    return _jsonable(card)


def _pct_text(value, signed=False):
    num = _num(value)
    if num is None:
        return "—"
    return f"{num:+.1%}" if signed else f"{num:.1%}"


def render_nfl_prop_card_markdown(card):
    """Markdown report for the two-tier NFL prop card."""
    card = card or {}
    settings = card.get("settings") or {}
    bankroll = float(settings.get("bankroll") or 0.0)
    lines = [
        f"# NFL Prop Card — Week {card.get('week') or '—'} — {card.get('slate_date') or '—'}",
        f"_Source: {card.get('source') or '—'} · generated {card.get('generated_at') or '—'} · "
        f"bankroll ${bankroll:.2f} · min EV {float(settings.get('min_ev') or 0):.0%}_",
        "",
        f"> {card.get('go_live_banner') or ''}",
        "",
    ]

    picks = card.get("actionable_picks") or card.get("picks") or []
    lines.append(f"## Actionable picks ({len(picks)}) — total recommended stake ${float(card.get('total_recommended_stake') or 0):.2f}")
    if not picks:
        lines.append("No actionable picks. Pass — $0.00 recommended stake.")
    else:
        lines += ["", "| Player | Prop | Line | Side | Odds | Model | EV | Stake |",
                  "|---|---|---|---|---|---|---|---|"]
        for pick in picks:
            lines.append(
                f"| {pick.get('player_name')} | {pick.get('prop_type')} | {pick.get('display_line') or _fmt_line(pick.get('line'))} | "
                f"{pick.get('side')} | {_fmt_american(pick.get('odds'))} | "
                f"{_pct_text(pick.get('model_prob'))} | "
                f"{_pct_text(pick.get('ev'), signed=True)} | "
                f"${float(pick.get('stake') or 0):.2f} |"
            )
    lines.append("")

    leans = card.get("priced_leans") or []
    lines.append(f"## Priced leans — informational only ($0 stake) ({len(leans)})")
    if not leans:
        lines.append("No priced leans cleared the EV floor.")
    else:
        lines += ["", "| Lean | Odds | EV | Badge |", "|---|---|---|---|"]
        for lean in leans:
            lines.append(
                f"| {lean.get('selection')} | {_fmt_american(lean.get('odds'))} | "
                f"{_pct_text(lean.get('ev'), signed=True)} | {lean.get('pricing_badge') or ''} |"
            )
    lines.append("")

    fair = card.get("fair_odds_shopping") or []
    lines.append(f"## Fair-odds shopping targets ($0 stake) ({len(fair)})")
    if not fair:
        lines.append("No unpriced milestone / Anytime TD shopping targets.")
    else:
        lines += ["", "| Player | Milestone | p(over) | Fair odds | Shop at ≥ | Badge |",
                  "|---|---|---|---|---|---|"]
        for target in fair:
            lines.append(
                f"| {target.get('player_name')} | {target.get('display_line') or _fmt_line(target.get('line'))} {target.get('prop_type') or ''} | "
                f"{_pct_text(target.get('p_over'))} | "
                f"{_fmt_american(target.get('fair_over_odds') or target.get('odds'))} | "
                f"{_fmt_american(target.get('min_profitable_over_odds') or target.get('target_odds'))} | "
                f"{target.get('pricing_badge') or '[FAIR ODDS ONLY]'} |"
            )
    lines.append("")

    ladders = card.get("ladders") or []
    lines.append(f"## Alt-line ladders ({len(ladders)})")
    if not ladders:
        lines.append("No ladders on this slate.")
    else:
        for ladder in ladders[:20]:
            sweet = ladder.get("sweet_spot_milestone") or {}
            sweet_text = ""
            if sweet:
                sweet_text = (f" · sweet spot {sweet.get('display_line')} "
                              f"(p_over {float(sweet['p_over']):.1%}, fair {_fmt_american(sweet.get('fair_over_odds'))})"
                              if _num(sweet.get("p_over")) is not None else "")
            lines.append(
                f"- **{ladder.get('player_name')}** ({ladder.get('prop_type')}) — "
                f"{len(ladder.get('rungs') or [])} rung(s){sweet_text}"
            )
        if len(ladders) > 20:
            lines.append(f"- …and {len(ladders) - 20} more")
    lines.append("")

    if card.get("live_games_skipped"):
        lines.append("## Live games skipped")
        lines += [f"- {g}" for g in card["live_games_skipped"]]
        lines.append("")

    passed = card.get("passed_over") or []
    if passed:
        lines.append("## Passed over")
        for entry in passed[:25]:
            lines.append(f"- Passed over **{entry.get('selection')}**: {entry.get('reason')}")
        if len(passed) > 25:
            lines.append(f"- …and {len(passed) - 25} more")
        lines.append("")
    return "\n".join(lines)


def save_nfl_prop_card(card, path=NFL_PROP_CARD_PATH):
    """Atomically save the assembled prop card."""
    return _atomic_write(path, card)


# ---------------------------------------------------------------------------
# Shared ledger logging
# ---------------------------------------------------------------------------

def _bet_id_for(row, side, line, is_alternate):
    # Keep the canonical game ID visible for prior-week settlement from SQLite.
    # Retain the original identifier for resolved players already in the ledger.
    player = row.get("player_id") or row.get("espn_player_id")
    if not player:
        import hashlib
        name = f"{row.get('team') or ''}|{row['player_name']}".casefold()
        player = "NAME_" + hashlib.sha256(name.encode()).hexdigest()[:20]
    kind = "ALT" if is_alternate else "MAIN"
    raw = f"NFL_PROP_{row['game_id']}_{player}_{row['prop_type']}_{kind}_{side}_{line:g}"
    return re.sub(r"[^A-Za-z0-9]+", "_", raw).strip("_").upper()


def build_nfl_prop_bet_record(pick_or_row, stake, side=None, odds=None, bookmaker=None):
    """Build a pending ticket. Estimated and fair prices require manual odds.

    Booking provenance: an explicit ``bookmaker=`` always wins. A manual
    ``odds=`` override without ``bookmaker=`` records bookmaker/platform as
    ``"Manual"`` (never the shopped book). When the side is flipped, only
    ``best_<side>_book`` (or an explicit bookmaker) may name the book; the
    other side's book is never inherited and the book stays ``None``.
    """
    from model.daily_card import decimal_to_american
    from model.nfl.espn_props import NFL_PROP_TYPES

    row = dict(pick_or_row or {})

    def first(*keys):
        for key in keys:
            value = _clean_text(row.get(key))
            if value and value.lower() not in ("nan", "none", "null", "<na>"):
                return value
        return None

    game_id = first("nfl_game_id", "game_id")
    row.update(game_id=game_id, player_id=first("player_id", "gsis_id"),
               espn_player_id=first("espn_player_id", "espn_id"),
               player_name=first("player_name", "player_display_name", "name", "team_or_player"))
    if not game_id or not first("player_id", "espn_player_id", "player_name"):
        raise ValueError("NFL prop requires a game and player identity")
    market = first("prop_type")
    if market not in NFL_PROP_TYPES:
        raise ValueError("Unsupported NFL prop_type")
    row["prop_type"] = market
    line = _num(row.get("line"))
    if line is None or line < 0 or (market == "Anytime TD" and line != 0.5):
        raise ValueError("Invalid NFL prop line")
    if line == 0:
        line = 0.0  # Normalize negative zero for stable ticket IDs.
    is_alternate = _bool_value(row.get("is_alternate"), False) is True
    over_only = _over_only_value(row)
    original = (first("side", "best_side") or "").lower()
    resolved_side = (_clean_text(side) or "").lower() if side is not None else original
    if side is None and not original and over_only:
        resolved_side = "over"
    if resolved_side not in ("over", "under") or (over_only and resolved_side == "under"):
        raise ValueError("Invalid or missing NFL prop side")
    changed = bool(original and original != resolved_side)
    resolved_stake = _num(stake)
    if resolved_stake is None or round(resolved_stake, 2) <= 0:
        raise ValueError("Stake must be positive and finite")
    resolved_stake = round(resolved_stake, 2)

    mode = first("pricing_mode")
    estimated = _odds_estimated_value(row.get("odds_estimated"))
    manual = odds is not None or (not changed and row.get("odds_source") == "manual")
    price = odds
    if price is None:
        if not manual and (estimated or mode in ("ESTIMATED_MAIN_ODDS", "FAIR_ODDS_ONLY")):
            raise ValueError("Manual odds required for estimated or fair pricing")
        price = None if changed else _clean(row.get("odds"))
        if price is None:
            price = row.get(f"{resolved_side}_price")
    resolved_odds = _num(price)
    dec = _decimal_odds(resolved_odds)
    if dec is None or dec <= 1:
        if changed and odds is None:
            raise ValueError(
                f"No price available for flipped side '{resolved_side}'; "
                "pass odds= or a row carrying that side's price")
        raise ValueError("Valid American odds required")
    explicit_book = _clean_text(bookmaker)
    if explicit_book:
        resolved_book = explicit_book
    elif odds is not None:
        # Manual price override with no named book: never keep the shopped book.
        resolved_book = "Manual"
    elif changed:
        # Flipped side: only that side's own book may be named (may be None).
        resolved_book = first(f"best_{resolved_side}_book")
    else:
        resolved_book = first(f"best_{resolved_side}_book") or first("bookmaker", "platform")
    other = "under" if resolved_side == "over" else "over"
    model_prob = _num(row.get(f"p_{resolved_side}"))
    if model_prob is None and not changed:
        model_prob = _num(row.get("model_prob"))
    loss = _num(row.get(f"p_{other}"))
    if loss is None and changed:
        loss = _num(row.get("model_prob"))
    push = _num(row.get("p_push"))
    if push is None:
        push = max(0.0, 1 - model_prob - loss) if None not in (model_prob, loss) else 0.0
    if model_prob is None and loss is not None:
        model_prob = 1 - push - loss
    fair_odds = _num(row.get(f"fair_{resolved_side}_odds"))
    if fair_odds is None and not changed:
        fair_odds = _num(row.get("fair_odds"))
    profit_rate = american_to_decimal(resolved_odds) - 1
    model_ev = None
    if model_prob is not None:
        loss = max(0.0, 1 - push - model_prob)
        model_ev = model_prob * profit_rate - loss
        if fair_odds is None and model_prob > 0:
            fair_odds = decimal_to_american(1 + loss / model_prob)
    potential = round(resolved_stake * profit_rate, 2)
    bet_id = _bet_id_for(row, resolved_side, line, is_alternate)
    return _jsonable({
        "bet_id": bet_id,
        "sport": "nfl",
        "bet_type": "player_prop",
        "nfl_game_id": game_id,
        "game_id": game_id,
        "espn_event_id": (str(row.get("espn_event_id")) if _clean(row.get("espn_event_id")) is not None else None),
        "season": _clean(row.get("season")),
        "week": _clean(row.get("week")),
        "game_date": _clean(row.get("game_date")) or eastern_date(row.get("commence_time")),
        "commence_time": _clean(row.get("commence_time")),
        "matchup": _matchup_from_row(row),
        "player_id": row["player_id"],
        "espn_player_id": row["espn_player_id"],
        "player_name": row["player_name"],
        "team": _clean(row.get("team")),
        "opponent": _clean(row.get("opponent")),
        "position": _clean(row.get("position")),
        "prop_type": _clean(row.get("prop_type")),
        "is_alternate": is_alternate,
        "line": line,
        "display_line": _clean(row.get("display_line")),
        "side": resolved_side,
        "pick_type": resolved_side,
        "prediction": resolved_side,
        "selection": _selection(row, resolved_side),
        "team_or_player": _clean(row.get("player_name") or row.get("team_or_player")),
        "bookmaker": resolved_book,
        "odds": resolved_odds,
        "decimal_odds": dec,
        "stake": resolved_stake,
        "potential_profit": potential,
        "model_prob": model_prob,
        "model_ev": model_ev,
        "proj_mean": _num(row.get("proj_mean")),
        "fair_odds": fair_odds,
        "fair_over_odds": _num(row.get("fair_over_odds")),
        "pricing_mode": _clean(row.get("pricing_mode")),
        "source_odds_estimated": row.get("source_odds_estimated", estimated),
        "odds_estimated": estimated and not manual,
        "odds_source": "manual" if manual else "book",
        "over_only": over_only,
        "p_push": push,
        "p_over": _num(row.get("p_over")),
        "p_under": _num(row.get("p_under")),
        "fair_under_odds": _num(row.get("fair_under_odds")),
        "kelly_stake_frac": _num(row.get("kelly_stake_frac")),
        "model_status": _clean(row.get("model_status")),
        "injury_status": _clean(row.get("injury_status")),
        "platform": resolved_book,
        "status": "PENDING",
        "actual_result": None,
        "actual_stat": None,
        "profit_loss": None,
        "settled_at": None,
        "placed_at": _clean(row.get("placed_at")) or datetime.now().isoformat(timespec="seconds"),
    })


def _season_week_of(bet):
    """(season, week) from structured fields or a canonical game_id, else None."""
    if not isinstance(bet, dict):
        return None
    season = _num(bet.get("season"))
    week = _num(bet.get("week"))
    if season is None or week is None:
        for key in ("nfl_game_id", "game_id", "canonical_game_id"):
            match = re.search(r"(\d{4})_(\d{1,2})_[A-Z]{2,3}_[A-Z]{2,3}",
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


def _week_prop_stake(bets, season_week):
    """Stakes of existing NFL player_prop bets in one season+week (any status)."""
    total = 0.0
    for bet in bets or []:
        if not isinstance(bet, dict):
            continue
        if normalize_sport(bet.get("sport")) != "nfl" or bet.get("bet_type") != "player_prop":
            continue
        if _season_week_of(bet) != season_week:
            continue
        total += _num(bet.get("stake")) or 0.0
    return total


def log_nfl_prop_bet(bet_entry, ledger_path=None, conn=None, sync_sqlite=True,
                     bankroll=None, allow_past=False, now=None):
    """Append one NFL prop bet to the shared ledger. Returns True when added.

    Deduplicates by ``bet_id``, writes atomically to ``ledger_path`` (the
    default tracker is used only when the path is omitted). With a custom
    path, SQLite mirroring requires an explicit connection. A duplicate
    still repairs a missing mirror from the saved ledger ticket.

    The ledger read-modify-write runs under ``ledger_lock``. The kickoff
    gate and the cumulative weekly exposure check apply only to new
    tickets, after the dedup lookup, still under the lock, so re-logging an
    existing ``bet_id`` after kickoff repairs its mirror instead of
    raising. Exposure is enforced against stakes already in the ledger for
    the same season+week: ``bankroll=`` wins; otherwise the account balance
    is read only for the default ledger path (custom paths without
    ``bankroll=`` skip the check). On the default path an unavailable
    balance, and for a new staked bet an unresolvable season/week, raise
    rather than skipping the cap. Bets with a past/unparseable kickoff are
    rejected unless ``allow_past=True`` (manual backfill).
    """
    from model import daily_bet_tracker

    entry = dict(bet_entry or {})
    if (normalize_sport(entry.get("sport", "nfl")) != "nfl"
            or entry.get("bet_type", "player_prop") != "player_prop"
            or entry.get("status", "PENDING") != "PENDING"):
        raise ValueError("Only pending NFL player props can be logged")
    entry = build_nfl_prop_bet_record(entry, entry.get("stake"))

    path = daily_bet_tracker.TRACKER_PATH if ledger_path is None else ledger_path
    is_default_path = os.path.abspath(path) == os.path.abspath(
        daily_bet_tracker.TRACKER_PATH)
    if bankroll is not None and _num(bankroll) is None:
        raise ValueError("bankroll= must be a finite number")

    with daily_bet_tracker.ledger_lock(path):
        if os.path.exists(path):
            with open(path) as handle:
                ledger = json.load(handle)
            if not isinstance(ledger, dict):
                raise ValueError("Invalid tracker format")
        else:
            ledger = {"created_at": datetime.now().isoformat(timespec="seconds"), "bets": []}
        bets = ledger.setdefault("bets", [])
        if not isinstance(bets, list):
            raise ValueError("Invalid tracker bets")
        existing = next((bet for bet in bets if isinstance(bet, dict)
                         and normalize_sport(bet.get("sport")) == "nfl"
                         and bet.get("bet_id") == entry["bet_id"]), None)
        added = existing is None
        if added:
            # Kickoff and exposure gates apply only to NEW tickets, after
            # the dedup lookup above: re-logging an existing bet_id after
            # kickoff takes the duplicate path below (repairing a missing
            # SQLite mirror) instead of raising.
            if not allow_past:
                now_dt = _coerce_now(now)
                kickoff = _parse_utc(entry.get("commence_time"))
                if kickoff is None or has_tipped_off(kickoff, now_dt):
                    raise ValueError(
                        "NFL prop kickoff is missing/unparseable or already past; "
                        "pass allow_past=True only for manual backfill")
            new_stake = _num(entry.get("stake")) or 0.0
            # Fail closed when the cap applies: on the default path the
            # bankroll comes from the account, and an unavailable balance
            # must raise rather than skip the check. A custom (non-default)
            # path without an explicit ``bankroll=`` keeps skipping the cap
            # (tests / throwaway ledgers), as does a new stake of zero.
            if new_stake > 0 and (bankroll is not None or is_default_path):
                if bankroll is not None:
                    resolved_bankroll = _num(bankroll)
                else:
                    try:
                        from model import account as _account
                        resolved_bankroll = _num(_account.get_balance())
                    except Exception:
                        resolved_bankroll = None
                    if resolved_bankroll is None:
                        raise ValueError(
                            "cannot verify weekly prop exposure: bankroll unavailable; "
                            "pass bankroll=")
                season_week = _season_week_of(entry)
                if season_week is None:
                    raise ValueError(
                        "cannot verify weekly prop exposure: season/week cannot be "
                        "resolved from season/week fields or canonical game_id")
                already = _week_prop_stake(bets, season_week)
                cap = MAX_WEEKLY_PROP_EXPOSURE * resolved_bankroll
                if already + new_stake > cap + 1e-9:
                    raise ValueError(
                        f"Weekly NFL prop exposure would exceed cap: existing "
                        f"${already:.2f} + new ${new_stake:.2f} > ${cap:.2f} "
                        f"({MAX_WEEKLY_PROP_EXPOSURE:.0%} of bankroll "
                        f"${resolved_bankroll:.2f}) for season/week {season_week}")
            bets.append(entry)
            ledger["updated_at"] = datetime.now().isoformat(timespec="seconds")
            _atomic_write(path, ledger)
        else:
            entry = existing

    if sync_sqlite and (ledger_path is None or conn is not None):
        own = conn is None
        if own:
            from model.database import get_connection
            conn = get_connection()
        try:
            conn.execute(
                """CREATE TABLE IF NOT EXISTS user_bets (
                       id INTEGER PRIMARY KEY AUTOINCREMENT, bet_type TEXT, game_id TEXT,
                       team_or_player TEXT, prop_type TEXT, line REAL, prediction TEXT, stake REAL,
                       odds REAL, model_prob REAL, model_ev REAL, actual_result TEXT, profit_loss REAL,
                       closing_odds REAL, closing_implied_prob REAL, clv REAL,
                       sport TEXT DEFAULT 'nba',
                       placed_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP, resolved_at TIMESTAMP
                   )"""
            )
            existing = conn.execute(
                "SELECT 1 FROM user_bets WHERE LOWER(sport) = 'nfl' AND game_id = ? LIMIT 1", (str(entry["bet_id"]),)
            ).fetchone()
            if existing is None:
                conn.execute(
                    """INSERT INTO user_bets
                       (bet_type, game_id, team_or_player, prop_type, line, prediction,
                        stake, odds, model_prob, model_ev, sport, actual_result,
                        profit_loss, placed_at)
                       VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                    (
                        "player_prop",
                        str(entry["bet_id"]),
                        entry.get("player_name") or entry.get("team_or_player") or entry.get("selection"),
                        entry.get("prop_type"),
                        entry.get("line"),
                        entry.get("side") or entry.get("prediction") or entry.get("pick_type"),
                        entry.get("stake"),
                        entry.get("odds"),
                        entry.get("model_prob"),
                        entry.get("model_ev"),
                        "nfl",
                        entry["status"].lower() if entry.get("status") in ("WIN", "LOSS", "PUSH") else None,
                        entry.get("profit_loss"),
                        entry.get("placed_at"),
                    ),
                )
                if entry.get("status") in ("WIN", "LOSS", "PUSH"):
                    conn.execute(
                        """UPDATE user_bets SET resolved_at = COALESCE(?, CURRENT_TIMESTAMP)
                           WHERE LOWER(sport)='nfl' AND game_id=? AND resolved_at IS NULL""",
                        (entry.get("settled_at"), entry["bet_id"]),
                    )
            conn.commit()
        finally:
            if own:
                conn.close()
    return added


# ---------------------------------------------------------------------------
# Automated ESPN boxscore settlement
# ---------------------------------------------------------------------------

_PROP_TYPE_ALIASES = {
    "passing yards": "Passing Yards",
    "pass yards": "Passing Yards",
    "pass yds": "Passing Yards",
    "pass yd": "Passing Yards",
    "passing yd": "Passing Yards",
    "passing yds": "Passing Yards",
    "player pass yds": "Passing Yards",
    "rushing yards": "Rushing Yards",
    "rush yards": "Rushing Yards",
    "rush yds": "Rushing Yards",
    "rush yd": "Rushing Yards",
    "rushing yd": "Rushing Yards",
    "rushing yds": "Rushing Yards",
    "player rush yds": "Rushing Yards",
    "receiving yards": "Receiving Yards",
    "rec yards": "Receiving Yards",
    "rec yds": "Receiving Yards",
    "rec yd": "Receiving Yards",
    "receiving yd": "Receiving Yards",
    "receiving yds": "Receiving Yards",
    "player reception yds": "Receiving Yards",
    "receptions": "Receptions",
    "reception": "Receptions",
    "recs": "Receptions",
    "rec": "Receptions",
    "player receptions": "Receptions",
    "anytime td": "Anytime TD",
    "anytime touchdown": "Anytime TD",
    "anytime touchdown scorer": "Anytime TD",
    "anytime td scorer": "Anytime TD",
    "touchdown scorer": "Anytime TD",
    "atd": "Anytime TD",
    "passing tds": "Passing TDs",
    "passing td": "Passing TDs",
    "pass tds": "Passing TDs",
    "pass td": "Passing TDs",
    "passing touchdowns": "Passing TDs",
    "passing touchdown": "Passing TDs",
    "player pass tds": "Passing TDs",
}

# Longest phrases first for substring detection in free-text selections.
_PROP_PHRASES = sorted(_PROP_TYPE_ALIASES.items(), key=lambda kv: -len(kv[0]))


def normalize_nfl_prop_type(raw):
    """Canonical NFL prop type for a raw/shorthand label, or None."""
    if raw is None:
        return None
    try:
        if pd.isna(raw):
            return None
    except (TypeError, ValueError):
        pass
    text = str(raw).strip().lower().replace("_", " ").replace("-", " ")
    text = re.sub(r"[^a-z0-9 ]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    if not text:
        return None
    if text in _PROP_TYPE_ALIASES:
        return _PROP_TYPE_ALIASES[text]
    squashed = text.replace(" ", "")
    for alias, canonical in _PROP_TYPE_ALIASES.items():
        if alias.replace(" ", "") == squashed:
            return canonical
    if text.startswith("player "):
        remainder = text[len("player "):]
        if remainder in _PROP_TYPE_ALIASES:
            return _PROP_TYPE_ALIASES[remainder]
    return None


def _detect_prop_type(text):
    if not text:
        return None
    lowered = re.sub(r"[^a-z0-9]+", " ", str(text).lower()).strip()
    for phrase, canonical in _PROP_PHRASES:
        if re.search(rf"\b{phrase}\b", lowered):
            return canonical
    return None


def _parse_display_line(display):
    """(side, line) implied by a display_line such as '160+' / 'Anytime TD'."""
    text = _clean_text(display)
    if not text:
        return None, None
    lowered = text.strip().lower()
    if "anytime" in lowered:
        return "over", 0.5
    match = re.match(r"^\+?(\d+(?:\.\d+)?)\s*\+$", lowered)
    if match:
        return "over", float(match.group(1)) - 0.5
    match = re.match(r"^[+-]?\d+(?:\.\d+)?$", lowered)
    if match:
        return None, float(lowered)
    return None, None


_PERIOD_QUALIFIER_RE = re.compile(
    r"\b(?:[12]h|[1-4]q|q[1-4]|half|halves|halftime|quarters?|longest|first)\b", re.I)

# Stat phrases beyond _PROP_TYPE_ALIASES, used only for combo detection.
_EXTRA_STAT_PHRASES = (
    (r"rushing attempts?", "Rush Attempts"),
    (r"rush attempts?", "Rush Attempts"),
    (r"carries", "Rush Attempts"),
    (r"completions?", "Completions"),
    (r"completed passes", "Completions"),
    (r"passing attempts?", "Pass Attempts"),
    (r"pass attempts?", "Pass Attempts"),
    (r"targets?", "Targets"),
    (r"rushing tds?", "Rushing TDs"),
    (r"rush tds?", "Rushing TDs"),
    (r"receiving tds?", "Receiving TDs"),
    (r"rec tds?", "Receiving TDs"),
    (r"interceptions?", "Interceptions"),
    (r"tackles?", "Tackles"),
    (r"sacks?", "Sacks"),
)

_MILESTONE_RE = re.compile(r"(?<![\d+\-])(\d+(?:\.\d+)?)\s*\+(?!\d)")
_AMERICAN_ODDS_RE = re.compile(r"(?<![\d.])[+-]\d{2,4}(?![\d.])")


def _is_combo_text(text):
    """True when >=2 DISTINCT stat phrases are joined by +, &, / or 'and'.

    No supported combo has a defined single stat in
    ``extract_player_prop_actual`` (NFL_PROP_TYPES has no combo entry), so
    every detected combo is ungradeable rather than mis-graded.
    """
    if not text:
        return False
    lowered = str(text).lower()
    candidates = []
    for phrase, canonical in _PROP_PHRASES:
        pat = r"\s+".join(re.escape(word) for word in phrase.split())
        candidates.append((rf"\b{pat}\b", canonical, len(phrase)))
    for pat, canonical in _EXTRA_STAT_PHRASES:
        candidates.append((rf"\b(?:{pat})\b", canonical, len(pat)))
    candidates.sort(key=lambda c: -c[2])
    hits = []
    occupied = []
    for pat, canonical, _length in candidates:
        for match in re.finditer(pat, lowered):
            start, end = match.span()
            if any(start < occ_end and end > occ_start for occ_start, occ_end in occupied):
                continue
            occupied.append((start, end))
            hits.append((start, end, canonical))
    hits.sort()
    for (s1, e1, c1), (s2, e2, c2) in zip(hits, hits[1:]):
        if c1 == c2:
            continue
        if re.search(r"(?:\+|&|/|\band\b)", lowered[e1:s2]):
            return True
    return False


def _parse_prop_bet_fields(bet):
    selection = _clean_text(bet.get("selection")) or _clean_text(bet.get("team_or_player")) or ""
    prediction = _clean_text(bet.get("prediction")) or ""
    pick_type = _clean_text(bet.get("pick_type")) or ""
    display_line = _clean_text(bet.get("display_line")) or ""

    side = _clean_text(bet.get("side"))
    side = side.lower() if side else None
    if side not in ("over", "under"):
        side = None
        for source in (prediction, pick_type, selection):
            match = re.search(r"\b(over|under)\b", source, re.I)
            if match:
                side = match.group(1).lower()
                break
    disp_side, disp_line = _parse_display_line(display_line)
    if side is None and disp_side:
        side = disp_side

    line = _num(bet.get("line"))
    has_structured_line = line is not None
    if line is None and disp_line is not None:
        line = disp_line
    if line is None:
        for source in (prediction, selection, pick_type, display_line):
            if not source:
                continue
            match = re.search(r"\b(?:over|under)\s+([+-]?\d+(?:\.\d+)?)", source, re.I)
            if match:
                line = float(match.group(1))
                break
            match = _MILESTONE_RE.search(source)
            if match:
                line = float(match.group(1)) - 0.5
                if side is None:
                    side = "over"
                break
            if "anytime" in source.lower():
                line = 0.5
                if side is None:
                    side = "over"
                break
    if line is None and (selection or prediction) and "anytime" in f"{selection} {prediction}".lower():
        line = 0.5
        if side is None:
            side = "over"

    raw = _clean_text(bet.get("prop_type"))
    team = _clean_text(bet.get("team_or_player")) or ""
    sources = (selection, pick_type, prediction, team, display_line, raw or "")
    text = " ".join(sources)
    negative_td = re.search(r"\bno\s+(?:anytime|atd)\b", text, re.I)
    prop_type = normalize_nfl_prop_type(re.sub(r"^no\s+", "", raw, flags=re.I) if raw and negative_td else raw)
    if not raw:
        prop_type = next((market for market in map(_detect_prop_type, sources) if market), None)
    # Period-qualified markets (1H/2H, quarters, longest, first TD, ...)
    # must never grade against full-game stats.
    qualifier_text = " ".join(s for s in (selection, prediction, pick_type, display_line, raw or "") if s)
    if _PERIOD_QUALIFIER_RE.search(qualifier_text):
        prop_type = None
    if re.search(r"\b(?:rush(?:ing)?|pass(?:ing)?|rec(?:eiving)?)(?:\s+y(?:ar)?ds?)?\s*(?:[+&/]|and\b)", text, re.I):
        prop_type = None
    if _is_combo_text(text):
        prop_type = None
    if prop_type == "Anytime TD":
        line = 0.5 if line is None else line
        side = "under" if negative_td or prediction.lower() == "no" else side or "over"
    # Free-text milestone scan last, and only with no structured/display line:
    # structured line/side/prop_type always win, and odds tokens (+105/-110)
    # are stripped so a price can never be read as a milestone.
    if not has_structured_line and disp_line is None:
        for source in (display_line, _AMERICAN_ODDS_RE.sub(" ", selection)):
            if not source:
                continue
            milestone = _MILESTONE_RE.search(source)
            if milestone and side != "under":
                side, line = "over", float(milestone.group(1)) - 0.5
                break

    player_name = (_clean_text(bet.get("player_name")) or _clean_text(bet.get("player_display_name"))
                   or _clean_text(bet.get("name")))
    phrases = "|".join(re.escape(key) for key, _ in _PROP_PHRASES)
    for source in (team, selection):
        if player_name or not source:
            continue
        if " - " in source:
            tail = source.rsplit(" - ", 1)[1]
            if not _detect_prop_type(tail) and not re.search(r"\b(over|under)\b|\d", tail, re.I):
                player_name = tail.strip()
                break
        candidate = re.split(
            rf"\b(?:over|under|no\s+anytime|{phrases})\b|\d+(?:\.\d+)?\s*\+",
            source, maxsplit=1, flags=re.I,
        )[0].strip(" -|:")
        if candidate:
            player_name = candidate

    return {
        "side": side,
        "line": line,
        "prop_type": prop_type,
        "player_name": player_name,
        "player_id": _clean(bet.get("player_id") or bet.get("gsis_id")),
        "espn_id": (_clean(bet.get("espn_player_id") or bet.get("espn_id"))),
    }


def _find_completed_row(bet, rows):
    if bet.get("espn_event_id") and bet.get("event_id") and str(bet["espn_event_id"]) != str(bet["event_id"]):
        return None
    return _find_score_row(bet, rows)


_STAT_FIELDS = (
    "passing_yards", "passing_tds", "rushing_yards", "rushing_tds",
    "receiving_yards", "receiving_tds", "receptions", "targets",
    "anytime_tds", "dnp", "listed_out", "active_in_boxscore",
)


def _boxscore_lookup_for(boxscores_by_event, bet, score_row):
    if boxscores_by_event is None:
        return {}
    if isinstance(boxscores_by_event, (list, tuple, pd.DataFrame)):
        return boxscores_by_event
    if not isinstance(boxscores_by_event, dict):
        return {}
    for field in ("espn_event_id", "event_id", "game_id"):
        key = _clean(score_row.get(field))
        if key:
            for candidate, value in boxscores_by_event.items():
                if str(candidate) == str(key):
                    return value
    # A single-event lookup passed directly (values are player stat dicts).
    values = list(boxscores_by_event.values())
    if values and all(isinstance(v, dict) for v in values):
        if any(any(field in v for field in _STAT_FIELDS) for v in values):
            return boxscores_by_event
    return {}


def _profit_for_status(bet, status):
    if status == "PUSH":
        return 0.0
    from model.nfl.weekly_card import _valid_price
    stake = _num(bet.get("stake"))
    if stake is None or stake <= 0 or not _valid_price(bet):
        return None
    if status == "LOSS":
        return round(-float(stake), 2)
    if status == "WIN":
        dec = _num((bet or {}).get("decimal_odds")) or _decimal_odds((bet or {}).get("odds"))
        if dec is not None:
            return round(float(stake) * (float(dec) - 1.0), 2)
        return None
    return None


def grade_nfl_prop(bet, scores_df, boxscores_by_event, db_path=None):
    """Grade one NFL player-prop bet from an ESPN boxscore.

    Returns a dict ``{status, detail, result, profit_loss, actual,
    actual_stat, dnp, meta}`` for a final game, or None when the bet is
    not an NFL prop, cannot be parsed, or its game is not final.  A DNP
    player voids as PUSH ($0.00); an active player with a genuine 0.0
    stat settles WIN/LOSS normally.
    """
    if not isinstance(bet, dict):
        return None
    if bet.get("bet_type") != "player_prop":
        return None
    if normalize_sport(bet.get("sport")) != "nfl":
        return None

    for left, right in (("player_id", "gsis_id"), ("espn_player_id", "espn_id")):
        if _clean(bet.get(left)) and _clean(bet.get(right)) and str(bet[left]) != str(bet[right]):
            return None
    parsed = _parse_prop_bet_fields(bet)
    side, line, prop_type = parsed["side"], parsed["line"], parsed["prop_type"]
    if not any(parsed[k] for k in ("player_name", "player_id", "espn_id")):
        return None
    if side not in ("over", "under") or _num(line) is None or prop_type is None:
        return None

    rows = _completed_score_rows(scores_df)
    row = _find_completed_row(bet, rows)
    if row is None:
        return None

    canonical_game_id = row.get("game_id") or bet.get("nfl_game_id") or bet.get("game_id")
    espn_event_id = _clean(row.get("espn_event_id")) or row.get("event_id") or bet.get("espn_event_id") or bet.get("event_id")
    lookup = _boxscore_lookup_for(boxscores_by_event, bet, row)
    if isinstance(lookup, pd.DataFrame):
        lookup = lookup.to_dict("records")
    if not isinstance(lookup, (dict, list, tuple)) or not lookup:
        return None
    records = lookup.values() if isinstance(lookup, dict) else lookup
    if not any(isinstance(r, dict) and any(k in r for k in _STAT_FIELDS) for r in records):
        return None
    for record in records:
        if not isinstance(record, dict):
            continue
        for key, expected in (("game_id", canonical_game_id), ("espn_event_id", espn_event_id), ("event_id", espn_event_id)):
            if _clean(record.get(key)) and str(record[key]) != str(expected):
                return None
    result = extract_player_prop_actual(
        lookup, prop_type,
        player_id=parsed["player_id"], espn_id=parsed["espn_id"],
        player_name=parsed["player_name"], game_id=canonical_game_id,
        db_path=db_path,
    )
    player_name = parsed["player_name"] or "Player"
    if not isinstance(result, dict) or result.get("stats") is None:
        return None
    actual, dnp = result.get("actual"), result.get("dnp")
    if not dnp and _num(actual) is None:
        return None
    if dnp:
        detail = f"{player_name} — DNP / Void (stake refunded)"
        return {
            "status": "PUSH",
            "detail": detail,
            "result": detail,
            "profit_loss": 0.0,
            "actual": None,
            "actual_stat": None,
            "dnp": True,
            "meta": {
                "void_reason": "DNP",
                "actual": None,
                "dnp": True,
                "prop_type": prop_type,
                "line": line,
                "side": side,
                "player_name": player_name,
                "game_id": canonical_game_id,
                "espn_event_id": str(espn_event_id) if espn_event_id is not None else None,
            },
        }

    actual = float(actual)
    if abs(actual - line) <= 1e-6:
        status = "PUSH"
    elif actual > line:
        status = "WIN" if side == "over" else "LOSS"
    else:
        status = "LOSS" if side == "over" else "WIN"
    detail = f"{player_name}: {actual:g} {prop_type} vs line {line:g} ({side}) — {status}"
    return {
        "status": status,
        "detail": detail,
        "result": detail,
        "profit_loss": _profit_for_status(bet, status),
        "actual": actual,
        "actual_stat": actual,
        "dnp": False,
        "meta": {
            "actual": actual,
            "dnp": False,
            "prop_type": prop_type,
            "line": line,
            "side": side,
            "player_name": player_name,
            "game_id": canonical_game_id,
            "espn_event_id": str(espn_event_id) if espn_event_id is not None else None,
        },
    }


def _user_bet_to_bet(row):
    prediction = _clean(row.get("prediction"))
    side = prediction.lower() if prediction else None
    if side not in ("over", "under", "home", "away"):
        side = None
    game_id_value = row.get("game_id")
    match = re.search(r"\d{4}_\d{2}_[A-Z]{2,3}_[A-Z]{2,3}", str(game_id_value or ""))
    nfl_game_id = match.group(0) if match else game_id_value
    bet_type = row.get("bet_type")
    team_or_player = _clean(row.get("team_or_player"))
    line = _num(row.get("line"))
    prop_type = _clean(row.get("prop_type"))
    selection_bits = [b for b in (team_or_player, prediction, _fmt_line(line) if line is not None else None, prop_type) if b]
    return {
        "bet_id": game_id_value,
        "id": row.get("id"),
        "sport": row.get("sport") or "nfl",
        "bet_type": bet_type,
        "bet_type_row": bet_type,
        "game_id": game_id_value,
        "nfl_game_id": nfl_game_id,
        "canonical_game_id": nfl_game_id if match else None,
        "espn_event_id": row.get("espn_event_id") if isinstance(row, dict) else None,
        "season": int(nfl_game_id[:4]) if match else row.get("season"),
        "week": int(nfl_game_id[5:7]) if match else row.get("week"),
        "selection": _clean(row.get("selection")) or " ".join(str(b) for b in selection_bits),
        "prediction": prediction,
        "pick_type": prediction,
        "team_or_player": team_or_player,
        "player_name": _clean(row.get("player_name")),
        "player_id": row.get("player_id") if isinstance(row, dict) else None,
        "espn_player_id": row.get("espn_player_id") if isinstance(row, dict) else None,
        "team": team_or_player if bet_type in ("spread", "moneyline") else (_clean(row.get("team")) if isinstance(row, dict) else None),
        "prop_type": prop_type,
        "line": line,
        "side": side,
        "odds": _num(row.get("odds")),
        "stake": _num(row.get("stake")) or 0.0,
        "decimal_odds": _decimal_odds(row.get("odds")),
        "matchup": row.get("matchup") if isinstance(row, dict) else None,
    }


def settle_nfl_user_bets(scores_df=None, boxscores_by_event=None, conn=None, nfl_db_path=None,
                         *, standalone_only=True):
    """Settle standalone pending ``sport="nfl"`` rows in SQLite ``user_bets``.

    Only rows matching ``LOWER(COALESCE(sport, 'nba')) = 'nfl'`` are ever
    touched. By default (``standalone_only=True``) only dashboard game IDs
    are settled, so ledger-mirrored rows (``game_id`` = NFL_PROP bet_id)
    are never regraded independently; pass ``standalone_only=False`` to
    deliberately settle mirrored rows too. Mirrored tickets must follow
    the ledger, including when it is still waiting for a boxscore.
    """
    from model.nfl.weekly_card import _valid_price
    if nfl_db_path is None:
        import config
        nfl_db_path = config.NFL_DATABASE_PATH if conn is None else ":memory:"
    own = conn is None
    if own:
        from model.database import get_connection
        conn = get_connection()
    details = []
    try:
        try:
            cursor = conn.execute(
                """SELECT * FROM user_bets
                   WHERE resolved_at IS NULL AND actual_result IS NULL
                     AND LOWER(COALESCE(sport, 'nba')) = 'nfl'
                   ORDER BY id"""
            )
            columns = [d[0] for d in cursor.description]
            db_rows = [dict(zip(columns, r)) for r in cursor.fetchall()]
        except Exception:
            db_rows = []

        if standalone_only:
            # Dashboard standalone ids: canonical game id, a bare ESPN event
            # id, or the dashboard's prop_<canonical>_<espn_id> embedded form.
            # Ledger-mirrored ids (NFL_PROP_...) never match.
            db_rows = [r for r in db_rows if re.fullmatch(
                r"(?:prop_\d{4}_\d{2}_[A-Z]{2,3}_[A-Z]{2,3}_\d+|\d{4}_\d{2}_[A-Z]{2,3}_[A-Z]{2,3}|\d+)",
                str(r.get("game_id") or "")
            )]
        bets = [_user_bet_to_bet(r) for r in db_rows]

        if scores_df is None and bets:
            try:
                scores_df = _load_scores_for_bets(bets, verbose=False)
            except Exception:
                scores_df = pd.DataFrame()
        if scores_df is None:
            scores_df = pd.DataFrame()

        boxscores = boxscores_by_event
        if boxscores is None:
            prop_bets = [b for b in bets if b.get("bet_type") == "player_prop"]
            if prop_bets:
                completed = _completed_score_rows(scores_df)
                event_ids = []
                seen = set()
                for bet in prop_bets:
                    row = _find_completed_row(bet, completed)
                    eid = None
                    if row is not None:
                        eid = row.get("espn_event_id") or row.get("game_id")
                    if not eid:
                        eid = bet.get("espn_event_id")
                    if eid is not None and str(eid) not in seen:
                        seen.add(str(eid))
                        event_ids.append(str(eid))
                try:
                    boxscores = (
                        fetch_espn_nfl_player_boxscores(event_ids, db_path=nfl_db_path)
                        if event_ids else {}
                    )
                except Exception:
                    boxscores = {}
            else:
                boxscores = {}

        now_iso = datetime.now().isoformat(timespec="seconds")
        for db_row, bet in zip(db_rows, bets):
            if bet["stake"] <= 0 or not _valid_price(bet):
                continue
            graded_status = None
            detail = None
            profit = None
            actual_stat = None
            void_reason = None
            if bet.get("bet_type") == "player_prop":
                graded = grade_nfl_prop(bet, scores_df, boxscores, db_path=nfl_db_path)
                if graded:
                    graded_status = graded.get("status")
                    detail = graded.get("detail") or graded.get("result")
                    profit = graded.get("profit_loss")
                    meta = graded.get("meta") or {}
                    actual_stat = meta.get("actual", graded.get("actual_stat"))
                    void_reason = meta.get("void_reason")
            elif bet.get("bet_type") in ("spread", "total", "moneyline"):
                graded_single = grade_nfl_single(bet, scores_df)
                if graded_single:
                    graded_status, detail = graded_single
                    profit = _profit_for_status(bet, graded_status)
            else:
                continue
            if not graded_status:
                continue
            if profit is None:
                profit = _profit_for_status(bet, graded_status)
            if _num(profit) is None:
                continue
            updated = conn.execute(
                """UPDATE user_bets
                   SET actual_result = ?, profit_loss = ?, resolved_at = ?
                   WHERE id = ?
                     AND resolved_at IS NULL AND actual_result IS NULL
                     AND LOWER(COALESCE(sport, 'nba')) = 'nfl'""",
                (str(graded_status).lower(), profit, now_iso, db_row.get("id")),
            )
            if not updated.rowcount:
                continue
            detail_entry = {
                "bet_id": bet.get("bet_id"),
                "game_id": bet.get("bet_id"),
                "id": db_row.get("id"),
                "status": graded_status,
                "result": detail,
                "detail": detail,
                "profit_loss": profit,
                "actual_stat": actual_stat,
                "actual": actual_stat,
            }
            if void_reason:
                detail_entry["void_reason"] = void_reason
            details.append(detail_entry)
        if details:
            conn.commit()
        remaining = conn.execute(
            """SELECT COUNT(*) FROM user_bets
               WHERE resolved_at IS NULL AND actual_result IS NULL
                 AND LOWER(COALESCE(sport, 'nba')) = 'nfl'"""
        ).fetchone()[0]
    finally:
        if own:
            conn.close()

    return {
        "settled": len(details),
        "wins": sum(1 for d in details if d["status"] == "WIN"),
        "losses": sum(1 for d in details if d["status"] == "LOSS"),
        "pushes": sum(1 for d in details if d["status"] == "PUSH"),
        "pending": int(remaining or 0),
        "details": details,
    }


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main(argv=None):
    parser = argparse.ArgumentParser(description="NFL weekly player-prop card and settlement")
    parser.add_argument("--settle", action="store_true", help="Grade pending NFL prop bets (ledger + user_bets)")
    parser.add_argument("--bankroll", type=float, default=100.0)
    parser.add_argument("--picks", type=int, default=DEFAULT_PROP_MAX_PICKS, dest="max_picks")
    parser.add_argument("--max-picks", type=int, default=None, dest="max_picks_alt")
    parser.add_argument("--min-ev", type=float, default=DEFAULT_PROP_MIN_EV)
    parser.add_argument("--max-per-player", type=int, default=DEFAULT_MAX_PER_PLAYER)
    parser.add_argument("--max-per-game", type=int, default=DEFAULT_MAX_PER_GAME)
    parser.add_argument("--season", type=int, default=None)
    parser.add_argument("--week", type=int, default=None)
    parser.add_argument("--season-type", type=int, default=None)
    parser.add_argument("--source", default="auto", choices=("auto", "espn", "odds_api"))
    parser.add_argument("--snapshots", action="store_true", help="Save prop snapshots to the NFL DB (default: read-only)")
    parser.add_argument("--no-snapshots", action="store_false", dest="snapshots",
                        help="Do not write odds/prop snapshots (default)")
    parser.add_argument("--save", action="store_true", help=f"Save card to {NFL_PROP_CARD_PATH}")
    parser.add_argument("--json", action="store_true", help="Print the card as JSON")
    parser.add_argument("--no-card", action="store_true", help="Only run --settle")
    args = parser.parse_args(argv)
    max_picks = args.max_picks_alt if args.max_picks_alt is not None else args.max_picks

    exit_code = 0
    summary = {}
    # Feed clients and settlement routines print progress. Keep stdout a
    # single machine-readable document for callers that specify --json.
    with redirect_stdout(sys.stderr if args.json else sys.stdout):
        if args.settle:
            from model.nfl.weekly_card import settle_nfl_pending_bets
            summary = settle_nfl_pending_bets(verbose=False, include_manual=True)
            print(f"Settled {summary['settled']} NFL ledger bet(s) and "
                  f"{summary.get('manual_settled', 0)} standalone bet(s). "
                  f"{summary['pending']} NFL ledger bet(s) still pending.")
            if summary.get("account_error"):
                print(f"Account update failed. {summary['account_error']}")
                exit_code = 1
            if (summary.get("mirror_errors") or 0) > 0:
                print(f"WARNING: NFL prop settlement mirror_errors={summary['mirror_errors']}: "
                      "SQLite user_bets mirror failed for settled bet(s); "
                      "ledger results are saved but the DB mirror needs repair.",
                      file=sys.stderr)
                exit_code = 1
        if not args.no_card:
            scored = score_nfl_props_slate(
                season=args.season, week=args.week, season_type=args.season_type,
                source=args.source, save_snapshots=bool(args.snapshots),
            )
            card = assemble_nfl_prop_card(
                scored, bankroll=args.bankroll, max_picks=max_picks, min_ev=args.min_ev,
                max_per_player=args.max_per_player, max_per_game=args.max_per_game,
            )
            if args.save:
                print(f"Saved prop card to {save_nfl_prop_card(card)}")
                print(f"Saved scored props to {save_nfl_scored_props(scored)}")
    if args.json:
        print(json.dumps(summary if args.no_card else card, indent=2, default=str, allow_nan=False))
    elif not args.no_card:
        print(render_nfl_prop_card_markdown(card))
    return exit_code


if __name__ == "__main__":
    sys.exit(main())
