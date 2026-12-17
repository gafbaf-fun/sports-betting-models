"""
Weekly NFL Top-N card, ledger logging, and automated settlement.

Pipeline:
  1. ``score_nfl_slate`` prices the upcoming week once (ESPN DraftKings odds,
     injuries, weather, dual-signal consensus) and keeps the raw quotes so a
     later ``min_ev`` change does not rescore the models.
  2. ``assemble_nfl_card`` re-applies the consensus gate at the requested EV
     floor, keeps at most one market per game when diversified, and sizes the
     card with the NBA growth / whole-dollar primitives.
  3. ``log_nfl_card_bets`` writes ``sport="nfl"`` rows into the shared ledger.
  4. ``settle_nfl_pending_bets`` grades only NFL bets. NBA settlement never
     touches them, even when the team abbreviations collide.

Usage:
  /usr/bin/python3 -m model.nfl.weekly_card [--settle] [--bankroll 50]
      [--parlay-stake 1] [--picks 3] [--min-ev 0.04] [--sizing growth|equal]
      [--scope week|today] [--season 2026] [--week 14] [--json] [--save]
"""
from datetime import datetime, timedelta, timezone
import argparse
import copy
import hashlib
import json
import math
import os
import re
import sys
import tempfile

import pandas as pd

_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

import config
from model.daily_card import (
    _coerce_now,
    _fmt_money,
    _fmt_odds,
    _jsonable,
    _net_range,
    _parse_utc,
    _profit,
    _time_et,
    american_to_decimal,
    compute_stakes,
    decimal_to_american,
    eastern_date,
    grade_parlay,
    has_tipped_off,
)
from model.espn_sync import _EASTERN
from model.nfl.backtest import moneyline_outcome, spread_outcome, total_outcome
from model.nfl.config import normalize_nfl_team_abbrev
from model.nfl.espn_odds import (
    BOOKMAKER,
    SOURCE_LABEL,
    fetch_espn_nfl_injuries,
    fetch_espn_nfl_odds,
    fetch_espn_nfl_scores,
    fetch_espn_nfl_weather,
    get_qb_injury_flags,
)
from model.nfl.espn_props import fetch_espn_nfl_player_boxscores
from model.nfl.predictor import (
    decide_consensus,
    get_nfl_predictor,
    price_signal,
)

DATA_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "data")
NFL_CARD_PATH = os.path.join(DATA_DIR, "nfl_weekly_card.json")
NFL_SCORED_SLATE_PATH = os.path.join(DATA_DIR, "nfl_scored_slate.json")

DEFAULT_NFL_BANKROLL = 50.0
DEFAULT_NFL_PARLAY_STAKE = 1.0
DEFAULT_NFL_MIN_EV = 0.04
DEFAULT_NFL_N_PICKS = 3
NFL_MARKETS = ("spread", "total", "moneyline")

_MARKET_SIDES = {
    "spread": ("home", "away"),
    "total": ("over", "under"),
    "moneyline": ("home", "away"),
}
_WARNING_LABELS = {
    "questionable_qb": "Questionable QB",
    "doubtful_qb": "Doubtful QB",
    "qb_out": "QB Out",
    "qb_ir": "QB on Injured Reserve",
    "assumed_starter_qb_injured": "Assumed starting QB injured",
}
_REASON_TEXT = {
    "below_threshold": "below the EV threshold",
    "hook_buffer": "key-number hook buffer not cleared",
    "side_disagreement": "Signal B disagrees on the side",
    "signal_b_no_edge": "Signal B has no independent edge",
    "prob_divergence": "model probability diverges from the market",
    "spread_divergence": "model spread diverges from the market",
    "total_divergence": "model total diverges from the market",
    "qb_starter_unconfirmed": "QB starter unconfirmed",
    "not_consensus_side": "not the consensus side",
}
# Canonical nflverse playoff week -> ESPN postseason week.
_PLAYOFF_2021 = {19: 1, 20: 2, 21: 3, 22: 5}
_PLAYOFF_2020 = {18: 1, 19: 2, 20: 3, 21: 5}


def _num(value):
    """True when ``value`` is a finite real number (bools excluded)."""
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def _finite(value):
    try:
        out = float(value)
    except (TypeError, ValueError):
        return None
    return out if math.isfinite(out) else None


def _clean(value):
    """Drop pandas/numpy missing values so odds dicts stay JSON-friendly."""
    if value is None:
        return None
    try:
        if pd.isna(value):
            return None
    except (TypeError, ValueError):
        pass
    return value


def _eastern_hhmm(commence_time):
    dt = _parse_utc(commence_time)
    if dt is None:
        return None
    return dt.astimezone(_EASTERN).strftime("%H:%M")


def _atomic_write(path, payload):
    """Write JSON via a temp file in the same directory, then replace."""
    directory = os.path.dirname(path) or "."
    os.makedirs(directory, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix=".nfl_card.", suffix=".tmp", dir=directory)
    try:
        with os.fdopen(fd, "w") as handle:
            json.dump(_jsonable(payload), handle, indent=2)
        # mkstemp creates 0600; preserve the existing file's mode (or
        # default to 0644 for a new file) instead of silently tightening it.
        try:
            mode = os.stat(path).st_mode & 0o7777 if os.path.exists(path) else 0o644
        except OSError:
            mode = 0o644
        os.chmod(tmp, mode)
        os.replace(tmp, path)
    except BaseException:
        try:
            os.unlink(tmp)
        except OSError:
            pass
        raise
    return path


def _default_market_status(market):
    thresholds = dict(getattr(config, "NFL_EV_THRESHOLDS", {}) or {})
    return {
        "verdict": "INFORMATIONAL-ONLY",
        "ece": None,
        "reason": "no backtest report",
        "recommended_threshold": float(thresholds.get(market, DEFAULT_NFL_MIN_EV)),
    }


def load_nfl_go_live_status(model_dir=None):
    """Read each market's go-live verdict from ``backtest_report.json``.

    A missing or corrupt report degrades to informational-only defaults so the
    card still renders.
    """
    directory = model_dir or config.NFL_MODEL_DIR
    path = os.path.join(directory, "backtest_report.json")
    status = {market: _default_market_status(market) for market in ("moneyline", "spread", "total")}
    try:
        with open(path) as handle:
            report = json.load(handle)
    except (OSError, ValueError, TypeError):
        return status
    go_live = report.get("go_live") if isinstance(report, dict) else None
    if not isinstance(go_live, dict):
        return status
    for market in status:
        row = go_live.get(market) or {}
        if not isinstance(row, dict):
            continue
        status[market] = {
            "verdict": row.get("verdict") or "INFORMATIONAL-ONLY",
            "ece": row.get("ece"),
            "reason": row.get("reason") or "",
            "recommended_threshold": row.get("recommended_threshold", status[market]["recommended_threshold"]),
        }
    return status


def _all_markets_informational(go_live):
    for market in NFL_MARKETS:
        verdict = str((go_live or {}).get(market, {}).get("verdict") or "INFORMATIONAL-ONLY")
        if verdict.upper() == "GO-LIVE":
            return False
    return True


def _reason_text(reasons):
    cleaned = []
    for reason in reasons or []:
        label = _REASON_TEXT.get(reason, str(reason).replace("_", " "))
        if label not in cleaned:
            cleaned.append(label)
    return "; ".join(cleaned) if cleaned else "failed the consensus gate"


def _injury_flags(warnings, team_injuries):
    """Human strings for consensus warnings plus GTD / QB injury rows."""
    flags = []
    for warning in warnings or []:
        label = _WARNING_LABELS.get(warning, str(warning).replace("_", " "))
        if label not in flags:
            flags.append(label)
    for team, rows in (team_injuries or {}).items():
        for row in rows or []:
            if not isinstance(row, dict):
                continue
            status = str(row.get("status") or "").strip()
            position = str(row.get("position") or "").strip()
            is_qb = bool(row.get("is_qb")) or position.upper() == "QB"
            gtd = status.lower() in ("questionable", "doubtful", "out", "injured reserve")
            if not is_qb and not gtd:
                continue
            player = row.get("player") or "Unknown"
            pos = position or ("QB" if is_qb else "")
            text = " ".join(part for part in (str(team), str(player), f"({pos})" if pos else "", status) if part)
            if text not in flags:
                flags.append(text)
    return flags


def _odds_dict_from_rows(rows):
    odds = {}
    for row in rows:
        market = row.get("market_type")
        if market == "h2h":
            odds["home_moneyline"] = _clean(row.get("home_price"))
            odds["away_moneyline"] = _clean(row.get("away_price"))
        elif market == "spreads":
            odds["spread_line"] = _clean(row.get("spread_point"))
            odds["home_spread_odds"] = _clean(row.get("home_price"))
            odds["away_spread_odds"] = _clean(row.get("away_price"))
        elif market == "totals":
            odds["total_line"] = _clean(row.get("total_point"))
            odds["over_odds"] = _clean(row.get("home_price"))
            odds["under_odds"] = _clean(row.get("away_price"))
    return odds


def _group_games(odds_df):
    """One record-list per game, chronological by kickoff."""
    if odds_df is None or len(odds_df) == 0:
        return []
    frame = odds_df.copy()
    if "commence_time" in frame.columns:
        frame = frame.sort_values("commence_time", kind="mergesort")
    groups = []
    for _, group in frame.groupby("game_id", sort=False):
        groups.append(group.to_dict("records"))
    groups.sort(key=lambda rows: str(rows[0].get("commence_time") or ""))
    return groups


def _team_injuries(home, away, injuries_by_team):
    injuries = injuries_by_team or {}
    out = {}
    for team in (home, away):
        canon = normalize_nfl_team_abbrev(team) or team
        out[canon] = list(injuries.get(canon) or injuries.get(team) or [])
    return out


def _ex_push(p_win, p_loss):
    p_win = float(p_win or 0.0)
    p_loss = float(p_loss or 0.0)
    denom = p_win + p_loss
    if denom > 0:
        return p_win / denom
    return p_win


def _candidate_id(game_id, bet_type, side):
    raw = f"NFL_{game_id}_{bet_type}_{side}"
    return re.sub(r"[^A-Za-z0-9]+", "_", raw).strip("_").upper()


def _selection(market, side, home, away, odds):
    """Bettor-facing label, line, team, and opponent for one priced side."""
    if market == "spread":
        spread_line = float(odds["spread_line"])
        if side == "home":
            return f"{home} {spread_line:+g}", spread_line, home, away
        return f"{away} {-spread_line:+g}", -spread_line, away, home
    if market == "total":
        total_line = float(odds["total_line"])
        return f"{away} @ {home} {side.title()} {total_line:g}", total_line, None, None
    team = home if side == "home" else away
    opponent = away if side == "home" else home
    return f"{team} ML", None, team, opponent


def _emit_candidates(game, consensus, go_live):
    """One candidate per priced side, annotated with the consensus decision."""
    home = game["home_team"]
    away = game["away_team"]
    odds = game.get("odds") or {}
    quotes_a = game.get("quotes_a") or {}
    quotes_b = game.get("quotes_b") or {}
    signal_a = game.get("signal_a") or {}
    signal_b = game.get("signal_b") or {}
    warnings = list((consensus or {}).get("warnings") or [])
    team_injuries = game.get("team_injuries") or {}
    injury_flags = _injury_flags(warnings, team_injuries)
    injury_flag = "; ".join(injury_flags) or None
    candidates = []
    for market in NFL_MARKETS:
        qa = quotes_a.get(market) or {}
        qb = quotes_b.get(market) or {}
        if not qa or not qb:
            continue
        gate = (consensus or {}).get(market) or {}
        chosen = gate.get("side")
        market_reasons = list(gate.get("block_reasons") or [])
        for side in _MARKET_SIDES[market]:
            if side not in qa or side not in qb:
                continue
            try:
                selection, line, team, opponent = _selection(market, side, home, away, odds)
            except (KeyError, TypeError, ValueError):
                continue
            quote_b = qb[side]
            quote_a = qa[side]
            american = int(round(float(quote_b["odds"])))
            decimal = round(american_to_decimal(american), 4)
            p_win = float(quote_b.get("p_win") or 0.0)
            p_loss = float(quote_b.get("p_loss") or 0.0)
            p_push = float(quote_b.get("p_push") or 0.0)
            model_prob = _ex_push(p_win, p_loss)
            raw_model_prob = _ex_push(quote_a.get("p_win"), quote_a.get("p_loss"))
            market_prob = 1.0 / decimal if decimal else None
            if chosen == side:
                passed = bool(gate.get("consensus_passed"))
                reasons = list(market_reasons)
            else:
                passed = False
                reasons = ["not_consensus_side"]
                for reason in market_reasons:
                    if reason in ("qb_starter_unconfirmed", "signal_b_no_edge") and reason not in reasons:
                        reasons.append(reason)
            ev_a = _finite(quote_a.get("ev"))
            ev_b = _finite(quote_b.get("ev"))
            pick_type = {"spread": "cover", "total": side, "moneyline": "win"}[market]
            candidates.append({
                "id": _candidate_id(game["game_id"], market, side),
                "sport": "nfl",
                "game_id": game["game_id"],
                "nfl_game_id": game["game_id"],
                "espn_event_id": game.get("espn_event_id"),
                "season": game.get("season"),
                "week": game.get("week"),
                "commence_time": game.get("commence_time"),
                "game_date": game.get("game_date"),
                "home_team": home,
                "away_team": away,
                "matchup": game.get("matchup"),
                "bet_type": market,
                "pick_type": pick_type,
                "side": side,
                "team": team,
                "opponent": opponent,
                "selection": selection,
                "line": line,
                "odds": american,
                "decimal_odds": decimal,
                "p_win": p_win,
                "p_loss": p_loss,
                "p_push": p_push,
                "model_prob": model_prob,
                "raw_model_prob": raw_model_prob,
                "novig_market_prob": _finite(quote_b.get("mkt_prob")),
                "market_prob": market_prob,
                "edge": None if market_prob is None else model_prob - market_prob,
                "ev_a": ev_a,
                "ev_b": ev_b,
                "ev": ev_b,
                "signal_a_pred_margin": _finite(signal_a.get("pred_margin")),
                "signal_b_pred_margin": _finite(signal_b.get("pred_margin")),
                "signal_a_pred_total": _finite(signal_a.get("pred_total")),
                "signal_b_pred_total": _finite(signal_b.get("pred_total")),
                "consensus_passed": passed,
                "block_reasons": reasons,
                "hook_penalty": float(gate.get("hook_penalty") or 0.0),
                "weather": game.get("weather"),
                "warnings": warnings,
                "qb_flags": game.get("qb_flags") or {},
                "qb_context": game.get("qb_context") or {},
                "has_questionable_qb": bool((consensus or {}).get("has_questionable_qb")),
                "has_qb_injury_alert": bool((consensus or {}).get("has_qb_injury_alert")),
                "qb_starter_unconfirmed": bool((consensus or {}).get("qb_starter_unconfirmed")),
                "injury_flags": injury_flags,
                "injury_flag": injury_flag,
                "team_injuries": team_injuries,
                "market_verdict": ((go_live or {}).get(market) or {}).get("verdict"),
            })
    return candidates


def _slate_row(row, now):
    home = row.get("home_team")
    away = row.get("away_team")
    commence = row.get("commence_time")
    live = has_tipped_off(commence, now)
    return {
        "game_id": row.get("game_id"),
        "espn_event_id": None if row.get("espn_event_id") is None else str(row.get("espn_event_id")),
        "season": row.get("season"),
        "week": row.get("week"),
        "commence_time": commence,
        "home_team": home,
        "away_team": away,
        "matchup": f"{away} @ {home}",
        "game_date": eastern_date(commence),
        "neutral_site": bool(row.get("neutral_site") or False),
        "indoor": bool(row.get("indoor") or False),
        "venue_name": _clean(row.get("venue_name")),
        "status": "live" if live else "upcoming",
    }


def score_nfl_slate(
    season=None,
    week=None,
    season_type=None,
    odds_df=None,
    injuries_by_team=None,
    weather_by_event=None,
    save_snapshots=True,
    db_path=None,
    model_dir=None,
    now=None,
    predict_game_fn=None,
):
    """Score every pre-game side on the NFL slate.

    Live and already-kicked games stay on the slate summary but are not priced.
    Quotes are stored on each game so ``assemble_nfl_card`` can re-run the
    consensus gate at any EV floor without calling the models again.
    """
    now = _coerce_now(now)
    source_label = SOURCE_LABEL
    if odds_df is None:
        fetch_season, fetch_week, fetch_type = season, week, season_type
        # Canonical playoff weeks (19-22, or 18-21 in 2020) are not ESPN week numbers.
        if week is not None and season_type is None:
            mapped = _espn_score_query(season, week)
            if mapped:
                fetch_season, fetch_week, fetch_type = mapped
        odds_df, source_label = fetch_espn_nfl_odds(
            season=fetch_season, week=fetch_week, season_type=fetch_type,
            include_completed=False, save_snapshots=save_snapshots, db_path=db_path,
        )
    go_live = load_nfl_go_live_status(model_dir)
    groups = _group_games(odds_df)
    slate = [_slate_row(rows[0], now) for rows in groups]
    if season is None and slate:
        season = slate[0].get("season")
    if week is None and slate:
        week = slate[0].get("week")

    event_ids = [g["espn_event_id"] for g in slate if g.get("espn_event_id")]
    if injuries_by_team is None:
        injuries_by_team = fetch_espn_nfl_injuries(event_ids=event_ids) if event_ids else {}
    if weather_by_event is None:
        weather_by_event = fetch_espn_nfl_weather(event_ids) if event_ids else {}

    predictor = None
    if predict_game_fn is None:
        predictor = get_nfl_predictor(db_path=db_path, model_dir=model_dir)
        predict_game_fn = predictor.predict_game

    games = []
    candidates = []
    for rows, meta in zip(groups, slate):
        if meta["status"] == "live":
            continue
        odds_dict = _odds_dict_from_rows(rows)
        weather = (weather_by_event or {}).get(meta["espn_event_id"]) if meta.get("espn_event_id") else None
        if weather is None:
            weather = {}
        # Retractable roofs (DAL, ARI, ATL, HOU, IND) can be closed while the
        # feed still carries the outdoor observation. Score those as domes.
        is_indoor = bool(meta.get("indoor") or (weather or {}).get("indoor"))
        if is_indoor:
            weather = {
                **(weather or {}),
                "indoor": True,
                "temp": 70.0,
                "wind": 0.0,
                "precip_pct": 0.0,
            }
        game_meta = {
            "neutral_site": meta["neutral_site"],
            "indoor": is_indoor,
            "venue_name": meta.get("venue_name"),
            "gameday": eastern_date(meta["commence_time"]),
            "gametime": _eastern_hhmm(meta["commence_time"]),
        }
        team_injuries = _team_injuries(meta["home_team"], meta["away_team"], injuries_by_team)
        prediction = predict_game_fn(
            meta["home_team"], meta["away_team"], meta.get("season"), meta.get("week"),
            odds_dict=odds_dict, game_meta=game_meta, weather=weather or None,
            injuries_by_team=injuries_by_team,
        )
        if not prediction:
            continue
        signal_a = prediction.get("signal_a") or {}
        signal_b = prediction.get("signal_b") or {}
        diagnostics = prediction.get("diagnostics") or {}
        qb_flags = diagnostics.get("qb_flags") or prediction.get("qb_flags")
        if qb_flags is None:
            qb_flags = get_qb_injury_flags(meta["home_team"], meta["away_team"], injuries_by_team or {})
        qb_context = diagnostics.get("qb_context") or prediction.get("qb_context") or {}
        quotes_a = price_signal(signal_a, odds_dict)
        quotes_b = price_signal(signal_b, odds_dict)
        consensus = prediction.get("consensus")
        if not isinstance(consensus, dict) or "spread" not in consensus:
            consensus = decide_consensus(
                quotes_a, quotes_b, signal_a, odds_dict,
                qb_flags=qb_flags, qb_context=qb_context, signal_b=signal_b,
            )
        game = {
            "game_id": meta["game_id"],
            "espn_event_id": meta.get("espn_event_id"),
            "season": meta.get("season"),
            "week": meta.get("week"),
            "commence_time": meta.get("commence_time"),
            "game_date": meta.get("game_date"),
            "home_team": meta["home_team"],
            "away_team": meta["away_team"],
            "matchup": meta["matchup"],
            "signal_a": signal_a,
            "signal_b": signal_b,
            "features": prediction.get("features") or {},
            "consensus": consensus,
            "diagnostics": diagnostics,
            "odds": odds_dict,
            "weather": weather or None,
            "venue_name": meta.get("venue_name"),
            "neutral_site": meta["neutral_site"],
            "indoor": is_indoor,
            "team_injuries": team_injuries,
            "quotes_a": quotes_a,
            "quotes_b": quotes_b,
            "qb_flags": qb_flags,
            "qb_context": qb_context,
        }
        games.append(game)
        candidates.extend(_emit_candidates(game, consensus, go_live))

    candidates.sort(key=lambda c: (c.get("ev") if _num(c.get("ev")) else float("-inf")), reverse=True)
    upcoming_dates = [g["game_date"] for g in slate if g["status"] == "upcoming" and g.get("game_date")]
    return _jsonable({
        "generated_at": now.isoformat(timespec="seconds"),
        "sport": "nfl",
        "season": season,
        "week": week,
        "slate_date": upcoming_dates[0] if upcoming_dates else (slate[0]["game_date"] if slate else eastern_date(now)),
        "source": f"{BOOKMAKER} via ESPN ({source_label})",
        "go_live_status": go_live,
        "slate": slate,
        "games": games,
        "injuries": injuries_by_team or {},
        "weather_by_event": weather_by_event or {},
        "candidates": candidates,
    })


def save_nfl_scored_slate(scored, path=NFL_SCORED_SLATE_PATH):
    """Atomically save a scored slate for fast re-assembly."""
    return _atomic_write(path, scored)


def load_nfl_scored_slate(path=NFL_SCORED_SLATE_PATH, max_age_minutes=30, season=None, week=None, now=None):
    """Return a fresh scored slate, or None when it is stale or for another week."""
    if not os.path.exists(path):
        return None
    try:
        with open(path) as handle:
            scored = json.load(handle)
    except (OSError, ValueError):
        return None
    if not isinstance(scored, dict):
        return None
    if season is not None and week is not None and scored.get("season") is not None and scored.get("week") is not None:
        try:
            if int(scored["season"]) != int(season) or int(scored["week"]) != int(week):
                return None
        except (TypeError, ValueError):
            return None
    now = _coerce_now(now)
    try:
        generated = datetime.fromisoformat(str(scored.get("generated_at")).replace("Z", "+00:00"))
    except (TypeError, ValueError):
        return None
    if generated.tzinfo is None:
        generated = generated.replace(tzinfo=timezone.utc)
    age = now - generated
    if age < timedelta(0) or age > timedelta(minutes=max_age_minutes):
        return None
    return scored


def select_nfl_top_picks(candidates, n=DEFAULT_NFL_N_PICKS, diversify=True):
    """Best-EV picks.

    Never take both sides of the same ``(game, market)``. When ``diversify`` is
    true, also never take two markets from the same game — correlated NFL legs
    do not belong in one card or parlay. There is no top-up past that cap.
    """
    def _ev(c):
        value = c.get("ev", c.get("ev_b"))
        return value if _num(value) else float("-inf")

    ranked = sorted(candidates or [], key=_ev, reverse=True)
    picks = []
    seen_games = set()
    seen_markets = set()
    limit = max(int(n or 0), 0)
    for candidate in ranked:
        if len(picks) >= limit:
            break
        game_id = candidate.get("nfl_game_id") or candidate.get("game_id")
        market_key = (game_id, candidate.get("bet_type"))
        if market_key in seen_markets:
            continue
        if diversify and game_id in seen_games:
            continue
        picks.append(candidate)
        seen_markets.add(market_key)
        seen_games.add(game_id)
    return picks


def _refresh_slate(scored, now):
    slate = []
    for game in scored.get("slate") or []:
        row = dict(game)
        row["status"] = "live" if has_tipped_off(row.get("commence_time"), now) else "upcoming"
        slate.append(row)
    return slate


def _in_scope(candidate, live_ids, slate_scope, now):
    game_id = candidate.get("nfl_game_id") or candidate.get("game_id")
    if game_id in live_ids or has_tipped_off(candidate.get("commence_time"), now):
        return False
    if slate_scope == "today":
        game_date = candidate.get("game_date") or eastern_date(candidate.get("commence_time"))
        return game_date == eastern_date(now)
    return True


def _dynamic_candidates(game, min_ev, go_live):
    """Re-price consensus at ``min_ev`` from stored quotes (or rebuild them)."""
    signal_a = game.get("signal_a")
    if not signal_a:
        return []
    odds = game.get("odds") or {}
    signal_b = game.get("signal_b") or {}
    quotes_a = game.get("quotes_a")
    quotes_b = game.get("quotes_b")
    if not quotes_a or not quotes_b:
        quotes_a = price_signal(signal_a, odds)
        quotes_b = price_signal(signal_b, odds)
    qb_flags = game.get("qb_flags") or (game.get("diagnostics") or {}).get("qb_flags") or {}
    qb_context = game.get("qb_context")
    if qb_context is None:
        qb_context = (game.get("diagnostics") or {}).get("qb_context")
    consensus = decide_consensus(
        quotes_a, quotes_b, signal_a, odds,
        ev_thresholds={market: min_ev for market in NFL_MARKETS},
        qb_flags=qb_flags, qb_context=qb_context, signal_b=signal_b,
    )
    priced = dict(game)
    priced["quotes_a"] = quotes_a
    priced["quotes_b"] = quotes_b
    priced["qb_flags"] = qb_flags
    priced["qb_context"] = qb_context or {}
    return _emit_candidates(priced, consensus, go_live)


def _classify_candidate(candidate, min_ev, skip_questionable_qb, require_consensus):
    """Return ``('keep'|'over'|'skip', reason)`` for one in-scope side."""
    ev_a = candidate.get("ev_a")
    ev_b = candidate.get("ev_b")
    finite = _num(ev_a) and _num(ev_b)
    interesting = finite and (ev_a >= min_ev or ev_b >= min_ev)
    if skip_questionable_qb and candidate.get("has_questionable_qb"):
        if interesting or candidate.get("consensus_passed"):
            return "over", "Questionable QB flagged (skip_questionable_qb enabled)"
        return "skip", None
    if not finite or ev_b < min_ev:
        if interesting:
            return "over", _reason_text(candidate.get("block_reasons"))
        return "skip", None
    if require_consensus:
        if candidate.get("consensus_passed"):
            return "keep", None
        return "over", _reason_text(candidate.get("block_reasons"))
    if candidate.get("qb_starter_unconfirmed"):
        reasons = list(candidate.get("block_reasons") or [])
        if "qb_starter_unconfirmed" not in reasons:
            reasons.append("qb_starter_unconfirmed")
        return "over", _reason_text(reasons)
    return "keep", None


def _size_picks(picks, bankroll, parlay_stake, n_picks, sizing_method, account_balance, whole_dollars):
    """NBA growth sizing, with the 1-pick bankroll cut so a lone leg is not full size."""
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
                f"only 1 pick cleared the floor — staked as 1/{denom} of the bankroll; "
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


def assemble_nfl_card(
    scored,
    bankroll=DEFAULT_NFL_BANKROLL,
    parlay_stake=DEFAULT_NFL_PARLAY_STAKE,
    n_picks=DEFAULT_NFL_N_PICKS,
    min_ev=DEFAULT_NFL_MIN_EV,
    diversify=True,
    sizing_method="growth",
    account_balance=None,
    whole_dollars=True,
    slate_scope="week",
    skip_questionable_qb=True,
    require_consensus=True,
    now=None,
):
    """Filter a scored slate into the weekly card. No model calls and no network.

    Games that still carry Signal A plus quotes are re-gated at ``min_ev``.
    A synthetic slate that only has pre-built candidates uses those fields as-is.
    """
    now = _coerce_now(now)
    scored = scored or {}
    slate = _refresh_slate(scored, now)
    weather_by_event = scored.get("weather_by_event") or {}
    for game in slate:
        event_id = str(game.get("espn_event_id") or "")
        if event_id and event_id in weather_by_event:
            game["weather"] = weather_by_event[event_id]
    live_ids = {g.get("game_id") for g in slate if g.get("status") == "live"}
    go_live = scored.get("go_live_status") or load_nfl_go_live_status()

    games = [g for g in (scored.get("games") or []) if isinstance(g, dict)]
    if games:
        considered = []
        for game in games:
            probe = {
                "nfl_game_id": game.get("game_id"),
                "game_id": game.get("game_id"),
                "commence_time": game.get("commence_time"),
                "game_date": game.get("game_date"),
            }
            if not _in_scope(probe, live_ids, slate_scope, now):
                continue
            if not game.get("signal_a"):
                continue
            if not (game.get("quotes_a") or game.get("quotes_b") or game.get("odds")):
                continue
            considered.extend(_dynamic_candidates(game, min_ev, go_live))
        considered = [c for c in considered if _in_scope(c, live_ids, slate_scope, now)]
    else:
        considered = [
            c for c in (scored.get("candidates") or [])
            if _in_scope(c, live_ids, slate_scope, now)
        ]

    eligible = []
    passed_over = []
    for candidate in considered:
        action, reason = _classify_candidate(candidate, min_ev, skip_questionable_qb, require_consensus)
        if action == "keep":
            eligible.append(candidate)
        elif action == "over":
            passed_over.append({**candidate, "reason": reason, "ev": candidate.get("ev_b")})
    eligible.sort(key=lambda c: c.get("ev") if _num(c.get("ev")) else float("-inf"), reverse=True)

    overall_picks = select_nfl_top_picks(eligible, n_picks, diversify=False)
    diversified_picks = select_nfl_top_picks(eligible, n_picks, diversify=True)
    chosen = diversified_picks if diversify else overall_picks
    chosen_ids = {c.get("id") for c in chosen}

    leans = [c for c in considered if _num(c.get("ev_b"))]
    leans.sort(key=lambda c: c["ev_b"], reverse=True)
    top_leans = []
    for candidate in leans[:5]:
        top_leans.append({
            **candidate,
            "is_lean": True,
            "ev_a": candidate.get("ev_a"),
            "ev_b": candidate.get("ev_b"),
            "consensus_passed": bool(candidate.get("consensus_passed")),
            "block_reasons": list(candidate.get("block_reasons") or []),
        })

    card = {
        "sport": "nfl",
        "generated_at": scored.get("generated_at") or now.isoformat(timespec="seconds"),
        "season": scored.get("season"),
        "week": scored.get("week"),
        "slate_date": scored.get("slate_date") or (slate[0]["game_date"] if slate else eastern_date(now)),
        "source": scored.get("source"),
        "go_live_status": go_live,
        "all_markets_informational": _all_markets_informational(go_live),
        "settings": {
            "bankroll": bankroll,
            "parlay_stake": parlay_stake,
            "min_ev": min_ev,
            "diversify": bool(diversify),
            "n_picks": n_picks,
            "sizing_method": sizing_method,
            "whole_dollars": bool(whole_dollars),
            "account_balance": account_balance,
            "slate_scope": slate_scope,
            "skip_questionable_qb": bool(skip_questionable_qb),
            "require_consensus": bool(require_consensus),
        },
        "slate": slate,
        "games": games,
        "live_games_skipped": [g.get("matchup") for g in slate if g.get("status") == "live"],
        "injuries": scored.get("injuries") or {},
        "weather_by_event": weather_by_event,
        "candidates_scored": len(considered),
        "eligible_count": len(eligible),
        "overall_picks": overall_picks,
        "diversified_picks": diversified_picks,
        "overall_top3": overall_picks[:3],
        "diversified_top3": diversified_picks[:3],
        "n_picks": n_picks,
        "selected_mode": "diversified" if diversify else "overall",
        "picks": chosen,
        "sizing_overall": _size_picks(
            overall_picks, bankroll, parlay_stake, n_picks, sizing_method, account_balance, whole_dollars,
        ),
        "sizing_diversified": _size_picks(
            diversified_picks, bankroll, parlay_stake, n_picks, sizing_method, account_balance, whole_dollars,
        ),
        "passed_over": passed_over,
        "top_leans": top_leans,
        "injury_flagged": [c for c in chosen if c.get("injury_flag")],
        "next_best": [c for c in eligible if c.get("id") not in chosen_ids][:5],
    }
    card["sizing"] = card["sizing_diversified"] if diversify else card["sizing_overall"]
    return _jsonable(card)


def build_nfl_weekly_card(
    bankroll=DEFAULT_NFL_BANKROLL,
    parlay_stake=DEFAULT_NFL_PARLAY_STAKE,
    n_picks=DEFAULT_NFL_N_PICKS,
    min_ev=DEFAULT_NFL_MIN_EV,
    diversify=True,
    sizing_method="growth",
    account_balance=None,
    whole_dollars=True,
    slate_scope="week",
    skip_questionable_qb=True,
    require_consensus=True,
    season=None,
    week=None,
    season_type=None,
    odds_df=None,
    injuries_by_team=None,
    weather_by_event=None,
    save_snapshots=True,
    db_path=None,
    model_dir=None,
    now=None,
    predict_game_fn=None,
):
    """Score the week and assemble the card. Tests inject odds and a predict function."""
    scored = score_nfl_slate(
        season=season, week=week, season_type=season_type, odds_df=odds_df,
        injuries_by_team=injuries_by_team, weather_by_event=weather_by_event,
        save_snapshots=save_snapshots, db_path=db_path, model_dir=model_dir,
        now=now, predict_game_fn=predict_game_fn,
    )
    return assemble_nfl_card(
        scored, bankroll=bankroll, parlay_stake=parlay_stake, n_picks=n_picks,
        min_ev=min_ev, diversify=diversify, sizing_method=sizing_method,
        account_balance=account_balance, whole_dollars=whole_dollars,
        slate_scope=slate_scope, skip_questionable_qb=skip_questionable_qb,
        require_consensus=require_consensus, now=now,
    )


def build_nfl_ledger_entries(picks, sizing, platform="DraftKings Predictions", placed_at=None):
    """Singles plus one parlay (when two or more legs are sized) for the shared ledger.

    Every row is tagged ``sport="nfl"`` so NBA settlement leaves it alone.
    """
    if not picks:
        return []
    if not isinstance(sizing, dict) or sizing.get("error") or not sizing.get("legs"):
        raise ValueError("Valid sizing is required to build NFL ledger entries")
    placed_at = placed_at or datetime.now().isoformat(timespec="seconds")
    legs_by_sel = {leg["selection"]: leg for leg in sizing.get("legs") or []}
    singles = []
    for pick in picks or []:
        leg = legs_by_sel[pick.get("selection") or pick.get("id")]
        singles.append({
            "bet_id": pick["id"],
            "sport": "nfl",
            "nfl_game_id": pick.get("nfl_game_id") or pick.get("game_id"),
            "season": pick.get("season"),
            "week": pick.get("week"),
            "side": pick.get("side"),
            "bet_type": pick.get("bet_type"),
            "pick_type": pick.get("pick_type"),
            "selection": pick.get("selection"),
            "team": pick.get("team"),
            "opponent": pick.get("opponent"),
            "home_team": pick.get("home_team"),
            "away_team": pick.get("away_team"),
            "matchup": pick.get("matchup"),
            "game_date": pick.get("game_date"),
            "commence_time": pick.get("commence_time"),
            "line": pick.get("line"),
            "odds": pick.get("odds"),
            "decimal_odds": leg["decimal_odds"],
            "stake": leg["stake"],
            "potential_profit": leg["profit_if_win"],
            "model_prob": None if pick.get("model_prob") is None else round(float(pick["model_prob"]), 4),
            "model_ev": None if pick.get("ev") is None else round(float(pick["ev"]), 4),
            "platform": platform,
            "status": "PENDING",
            "actual_result": None,
            "profit_loss": None,
            "settled_at": None,
            "placed_at": placed_at,
        })
    entries = list(singles)
    parlay = (sizing or {}).get("parlay") or {}
    if len(singles) >= 2 and parlay.get("stake"):
        first = singles[0]
        entries.append({
            "bet_id": f"{first['game_date']}_NFL_PARLAY_{len(singles)}LEG_" + hashlib.md5(
                "|".join(s["bet_id"] for s in singles).encode()
            ).hexdigest()[:6].upper(),
            "sport": "nfl",
            "nfl_game_id": first.get("nfl_game_id"),
            "season": first.get("season"),
            "week": first.get("week"),
            "side": None,
            "bet_type": "parlay",
            "pick_type": f"{len(singles)}-leg parlay",
            "selection": " + ".join(s["selection"] for s in singles),
            "matchup": " | ".join(dict.fromkeys(s["matchup"] for s in singles if s.get("matchup"))),
            "game_date": first.get("game_date"),
            "line": None,
            "odds": parlay.get("american_odds"),
            "decimal_odds": parlay.get("decimal_odds"),
            "stake": parlay["stake"],
            "potential_profit": round(float(parlay["payout"]) - float(parlay["stake"]), 2),
            "model_prob": parlay.get("model_prob"),
            "model_ev": parlay.get("ev"),
            "legs": [s["bet_id"] for s in singles],
            "platform": platform,
            "status": "PENDING",
            "actual_result": None,
            "profit_loss": None,
            "settled_at": None,
            "placed_at": placed_at,
        })
    return entries


def log_nfl_card_bets(picks, sizing, sync_sqlite=True):
    """Append the card to the shared bet tracker. Returns the bet ids actually added."""
    from model import daily_bet_tracker

    added = []
    for entry in build_nfl_ledger_entries(picks, sizing):
        if daily_bet_tracker.log_bet(entry, sync_sqlite=sync_sqlite):
            added.append(entry["bet_id"])
    return added


def _espn_score_query(season, week):
    """Map a canonical nflverse week onto ESPN ``(season, week, season_type)``."""
    if week is None:
        return (None, None, None)
    week = int(week)
    season_i = int(season) if season is not None else None
    old = season_i is not None and season_i <= 2020
    if old and week in _PLAYOFF_2020:
        return (season_i, _PLAYOFF_2020[week], 3)
    if not old and week in _PLAYOFF_2021:
        return (season_i, _PLAYOFF_2021[week], 3)
    if 1 <= week <= 18:
        return (season_i, week, 2)
    return None


def _canonical_bet_game(bet):
    for key in ("nfl_game_id", "game_id", "canonical_game_id", "bet_id"):
        match = re.search(r"\d{4}_\d{2}_[A-Z]{2,3}_[A-Z]{2,3}", str(bet.get(key) or ""))
        if match:
            return match.group()
    return None


def _load_scores_for_bets(bets, verbose=True):
    """Fetch ESPN scores for each pending week. One failed week does not abort the rest."""
    queries = []
    seen = set()
    missing_week = False
    for bet in bets:
        if bet.get("bet_type") == "parlay":
            continue
        season, week = bet.get("season"), bet.get("week")
        canonical = _canonical_bet_game(bet)
        if canonical:
            season, week = canonical.split("_")[:2]
        if week is None:
            missing_week = True
            continue
        query = _espn_score_query(season, week)
        if query and query not in seen:
            seen.add(query)
            queries.append(query)
    if missing_week and (None, None, None) not in seen:
        queries.append((None, None, None))
    frames = []
    for season, week, season_type in queries:
        try:
            frame = fetch_espn_nfl_scores(season=season, week=week, season_type=season_type)
        except Exception as exc:
            if verbose:
                print(f"NFL score fetch failed for season={season} week={week} type={season_type}: {exc}")
            continue
        if frame is not None and len(frame):
            frames.append(frame)
    if not frames:
        return pd.DataFrame()
    return pd.concat(frames, ignore_index=True)


def _completed_score_rows(scores_df):
    if scores_df is None or len(scores_df) == 0:
        return []
    rows = []
    for record in scores_df.to_dict("records"):
        completed = record.get("completed")
        try:
            if completed is None or pd.isna(completed) or not bool(completed):
                continue
        except (TypeError, ValueError):
            continue
        if _finite(record.get("home_score")) is None or _finite(record.get("away_score")) is None:
            continue
        rows.append(record)
    return rows


def _row_teams(row):
    teams = set()
    for key in ("home_team", "away_team"):
        canon = normalize_nfl_team_abbrev(row.get(key))
        if canon:
            teams.add(canon)
    return teams


def _token(value):
    return str(value or "").strip().lower()


def _team_from_selection(selection):
    """Team abbrev from the first token, or the first token that is a team."""
    text = str(selection or "").strip()
    if not text:
        return None
    parts = text.split()
    if parts:
        canon = normalize_nfl_team_abbrev(parts[0])
        if canon:
            return canon
    for token in re.findall(r"[A-Za-z0-9]+", text):
        canon = normalize_nfl_team_abbrev(token)
        if canon:
            return canon
    return None


def _total_line(bet):
    """Posted total, or the number after Over/Under in ``selection``."""
    if bet.get("line") is not None:
        return bet.get("line")
    match = re.search(
        r"\b(?:over|under)\s+([+-]?\d+(?:\.\d+)?)\b",
        str(bet.get("selection") or ""),
        re.I,
    )
    if not match:
        return None
    return float(match.group(1))


def _bet_teams(bet):
    teams = set()
    for key in ("team", "opponent", "home_team", "away_team"):
        canon = normalize_nfl_team_abbrev(bet.get(key))
        if canon:
            teams.add(canon)
    matchup = str(bet.get("matchup") or "")
    if "@" in matchup:
        left, right = matchup.split("@", 1)
        for part in (left, right):
            token = part.strip().split(" ")[0] if part.strip() else ""
            canon = normalize_nfl_team_abbrev(token)
            if canon:
                teams.add(canon)
    if bet.get("bet_type") in ("spread", "moneyline") and not bet.get("team"):
        canon = _team_from_selection(bet.get("selection"))
        if canon:
            teams.add(canon)
    return teams


def _teams_match(bet, row):
    wanted = _bet_teams(bet)
    have = _row_teams(row)
    if len(wanted) >= 2:
        return wanted == have
    if len(wanted) == 1:
        return wanted <= have
    return False


def _find_score_row(bet, rows):
    canonical = _canonical_bet_game(bet)
    if canonical and any(_canonical_bet_game({k: bet.get(k)}) not in (None, canonical)
                         for k in ("nfl_game_id", "game_id", "canonical_game_id")):
        return None
    event = bet.get("espn_event_id") or bet.get("event_id")
    game_id = bet.get("nfl_game_id") or bet.get("game_id")
    if not event and str(game_id).isdigit():
        event = game_id
    if canonical or event:
        for row in rows:
            if canonical and str(row.get("game_id")) != canonical:
                continue
            if event and str(event) != str(_clean(row.get("espn_event_id")) or row.get("event_id") or row.get("game_id")):
                continue
            return row
        return None
    if game_id:
        for row in rows:
            if str(row.get("game_id")) == str(game_id):
                return row
    season, week = bet.get("season"), bet.get("week")
    if season is not None and week is not None:
        for row in rows:
            try:
                same_week = int(row.get("season")) == int(season) and int(row.get("week")) == int(week)
            except (TypeError, ValueError):
                same_week = False
            if same_week and _teams_match(bet, row):
                return row
    game_date = str(bet.get("game_date") or "")[:10]
    if game_date:
        for row in rows:
            if eastern_date(row.get("commence_time")) == game_date and _teams_match(bet, row):
                return row
    return None


def _bet_side(bet, row):
    side = _token(bet.get("side"))
    if side in ("home", "away", "over", "under"):
        return side
    pick = _token(bet.get("pick_type"))
    if pick in ("over", "under"):
        return pick
    market = bet.get("bet_type")
    if market == "total":
        if not _token(bet.get("side")) and not _token(bet.get("pick_type")):
            match = re.search(r"\b(over|under)\b", str(bet.get("selection") or ""), re.I)
            if match:
                return match.group(1).lower()
        return None
    team = normalize_nfl_team_abbrev(bet.get("team"))
    if not team and market in ("spread", "moneyline"):
        team = _team_from_selection(bet.get("selection"))
    home = normalize_nfl_team_abbrev(row.get("home_team"))
    away = normalize_nfl_team_abbrev(row.get("away_team"))
    if team and team == home:
        return "home"
    if team and team == away:
        return "away"
    return None


def _score_detail(row):
    away = row.get("away_team")
    home = row.get("home_team")
    return f"{away} {int(float(row['away_score']))}, {home} {int(float(row['home_score']))}"


def grade_nfl_single(bet, scores_df):
    """Return ``(WIN|LOSS|PUSH, detail)`` for a final NFL game, else None.

    Matching prefers ``nfl_game_id``, then ``(season, week)`` plus the teams,
    then the Eastern game date plus the teams. Ties push the moneyline.
    """
    if bet.get("bet_type") not in NFL_MARKETS:
        return None
    row = _find_score_row(bet, _completed_score_rows(scores_df))
    if row is None:
        return None
    home_margin = float(row["home_score"]) - float(row["away_score"])
    total_pts = float(row["home_score"]) + float(row["away_score"])
    side = _bet_side(bet, row)
    market = bet.get("bet_type")
    selection = bet.get("selection") or market
    if market == "spread":
        if side not in ("home", "away") or bet.get("line") is None:
            return None
        line = float(bet["line"])
        home_spread = line if side == "home" else -line
        outcome = spread_outcome(home_margin, home_spread, side)
    elif market == "total":
        line = _total_line(bet)
        if side not in ("over", "under") or line is None:
            return None
        outcome = total_outcome(total_pts, line, side)
    else:
        if side not in ("home", "away"):
            return None
        outcome = moneyline_outcome(home_margin, side)
    status = outcome.upper()
    verb = {
        ("spread", "WIN"): "covered",
        ("spread", "LOSS"): "missed",
        ("spread", "PUSH"): "pushed",
        ("total", "WIN"): "hit",
        ("total", "LOSS"): "missed",
        ("total", "PUSH"): "pushed",
        ("moneyline", "WIN"): "won",
        ("moneyline", "LOSS"): "lost",
        ("moneyline", "PUSH"): "tied",
    }.get((market, status), status.lower())
    return status, f"{_score_detail(row)} ({selection} {verb})"


def _valid_price(bet):
    if any(isinstance(bet.get(key), bool) for key in ("stake", "odds", "decimal_odds")):
        return False
    odds = _finite(bet.get("odds"))
    decimal = _finite(bet.get("decimal_odds"))
    if bet.get("odds") is not None and (odds is None or abs(odds) < 100):
        return False
    if bet.get("decimal_odds") is not None and (decimal is None or decimal <= 1):
        return False
    return odds is not None or decimal is not None


def settle_nfl_pending_bets(scores_df=None, conn=None, ledger_path=None, account_path=None, verbose=True,
                            boxscores_by_event=None, nfl_db_path=None, *, include_manual=False):
    """Grade PENDING NFL bets (and NFL parlays) and mirror them into ``user_bets``.

    NBA rows in the same ledger are left untouched. The shared account is
    updated for the real ledger, or when ``account_path`` is passed explicitly.
    Pending ``player_prop`` rows are graded from ESPN boxscores via
    ``model.nfl.prop_card.grade_nfl_prop`` (loaded once per matched
    completed event when ``boxscores_by_event`` is not supplied); DNP legs
    void as PUSH so parlays re-grade as reduced-leg parlays. With
    include_manual, also resolve dashboard-only bets outside the ledger.
    Those rows never affect the shared account.
    """
    from model import daily_bet_tracker
    from model.database import get_connection

    if nfl_db_path is None:
        nfl_db_path = config.NFL_DATABASE_PATH if ledger_path is None else ":memory:"
    manual_settled = 0
    if include_manual and (ledger_path is None or conn is not None):
        from model.nfl.prop_card import settle_nfl_user_bets
        manual = settle_nfl_user_bets(
            scores_df=scores_df, boxscores_by_event=boxscores_by_event, conn=conn,
            nfl_db_path=nfl_db_path, standalone_only=True,
        )
        manual_settled = manual["settled"]
        if verbose and manual_settled:
            print(f"Settled {manual_settled} standalone NFL bet(s).")
    path = ledger_path or daily_bet_tracker.TRACKER_PATH
    _empty = {"settled": 0, "wins": 0, "losses": 0, "pushes": 0, "pending": 0,
              "manual_settled": manual_settled, "total_pending": 0, "details": [],
              "mirror_errors": 0, "mirrors_repaired": 0}
    if not os.path.exists(path):
        return dict(_empty)
    with open(path) as handle:
        ledger = json.load(handle)
    if not isinstance(ledger, dict):
        return dict(_empty)
    bets = ledger.get("bets") or []
    if not isinstance(bets, list):
        return dict(_empty)

    def _is_nfl_pending(bet):
        return (
            isinstance(bet, dict)
            and bet.get("status") == "PENDING"
            and daily_bet_tracker.normalize_sport(bet.get("sport")) == "nfl"
        )

    nfl_pending = [b for b in bets if _is_nfl_pending(b)]
    if scores_df is None and nfl_pending:
        scores_df = _load_scores_for_bets(nfl_pending, verbose=verbose)

    # Player props need ESPN boxscores. Load them once for the matched
    # completed events only when callers did not supply them.
    prop_pending = [b for b in nfl_pending if b.get("bet_type") == "player_prop"]
    boxscores_map = boxscores_by_event
    grade_prop_fn = None
    if prop_pending:
        try:
            from model.nfl.prop_card import grade_nfl_prop as _grade_nfl_prop

            grade_prop_fn = _grade_nfl_prop
        except Exception:  # pragma: no cover - prop_card ships with this module
            grade_prop_fn = None
        if grade_prop_fn is not None and boxscores_map is None:
            completed_rows = _completed_score_rows(scores_df)
            event_ids = []
            seen_event_ids = set()
            for prop_bet in prop_pending:
                score_row = _find_score_row(prop_bet, completed_rows)
                event_id = None
                if score_row is not None:
                    event_id = score_row.get("espn_event_id") or score_row.get("game_id")
                if not event_id:
                    event_id = prop_bet.get("espn_event_id") or prop_bet.get("event_id")
                if event_id is not None and str(event_id) not in seen_event_ids:
                    seen_event_ids.add(str(event_id))
                    event_ids.append(str(event_id))
            try:
                boxscores_map = (
                    fetch_espn_nfl_player_boxscores(event_ids, db_path=nfl_db_path)
                    if event_ids else {}
                )
            except Exception:
                boxscores_map = {}

    own = conn is None and ledger_path is None
    if own:
        conn = get_connection()
    details = []
    final_bets = bets
    final_by_id = {}
    mirror_errors = 0
    mirrors_repaired = 0
    try:
        # Grade on a working copy WITHOUT holding the ledger lock: the
        # score/boxscore fetches above (and grading here) may take seconds,
        # and holding the lock across them would block every other writer.
        # Results are staged keyed by bet_id, then applied to a fresh copy
        # of the ledger under the lock, so bets logged in the meantime
        # survive and bets settled by someone else are not re-settled.
        work_bets = copy.deepcopy(bets)
        by_id = {b.get("bet_id"): b for b in work_bets
                 if isinstance(b, dict)
                 and daily_bet_tracker.normalize_sport(b.get("sport")) == "nfl"}
        work_pending = [b for b in work_bets if _is_nfl_pending(b)]
        leg_ids = {key for b in work_pending if b.get("bet_type") == "parlay"
                   for key in b.get("legs") or []}
        now_iso = datetime.now().isoformat(timespec="seconds")
        staged = {}
        staged_details = {}
        staged_order = []

        def apply(bet, status, text, dec=None, profit=None, actual_stat="__unset__", void_reason=None):
            stake = _finite(bet.get("stake"))
            if bet.get("bet_id") in leg_ids and (bet.get("stake") is None or stake == 0):
                profit = 0.0
            elif stake is None or stake <= 0 or not _valid_price(bet):
                return
            elif profit is None:
                price = dec or _finite(bet.get("decimal_odds")) or american_to_decimal(float(bet["odds"]))
                profit = _profit(bet, status, price)
            if _finite(profit) is None:
                return
            bet["status"] = status
            bet["actual_result"] = text
            bet["profit_loss"] = round(float(profit), 2)
            bet["settled_at"] = now_iso
            if actual_stat != "__unset__":
                bet["actual_stat"] = actual_stat
            if void_reason:
                bet["void_reason"] = void_reason
            result = {
                "status": status,
                "actual_result": text,
                "profit_loss": bet["profit_loss"],
                "settled_at": now_iso,
            }
            if actual_stat != "__unset__":
                result["actual_stat"] = actual_stat
            if void_reason:
                result["void_reason"] = void_reason
            detail_entry = {
                "bet_id": bet.get("bet_id"),
                "status": status,
                "result": text,
                "profit_loss": bet["profit_loss"],
            }
            if actual_stat != "__unset__":
                detail_entry["actual_stat"] = actual_stat
            if void_reason:
                detail_entry["void_reason"] = void_reason
            bet_id = bet.get("bet_id")
            if bet_id not in staged:
                staged_order.append(bet_id)
            staged[bet_id] = result
            staged_details[bet_id] = detail_entry

        for bet in work_bets:
            if not _is_nfl_pending(bet) or bet.get("bet_type") == "parlay":
                continue
            if bet.get("bet_type") == "player_prop" and grade_prop_fn is not None:
                graded_prop = grade_prop_fn(
                    bet, scores_df, boxscores_map, db_path=nfl_db_path,
                )
                if graded_prop:
                    meta = graded_prop.get("meta") or {}
                    apply(
                        bet,
                        graded_prop.get("status"),
                        graded_prop.get("detail") or graded_prop.get("result") or "",
                        profit=graded_prop.get("profit_loss"),
                        actual_stat=meta.get("actual", graded_prop.get("actual_stat")),
                        void_reason=meta.get("void_reason"),
                    )
                continue
            graded = grade_nfl_single(bet, scores_df)
            if graded:
                apply(bet, graded[0], graded[1])
        for bet in work_bets:
            if not _is_nfl_pending(bet) or bet.get("bet_type") != "parlay":
                continue
            legs = [by_id.get(key) for key in bet.get("legs") or []]
            if any(not leg or leg.get("status") not in ("WIN", "LOSS", "PUSH") for leg in legs):
                continue
            if any(leg["status"] == "PUSH" for leg in legs) and any(
                    leg["status"] == "WIN" and not _valid_price(leg) for leg in legs):
                continue
            graded = grade_parlay(bet, by_id)
            if graded:
                apply(bet, *graded)

        applied_ids = set()
        if staged:
            # Re-read under the lock and apply only to bets still PENDING
            # in the fresh copy; write the fresh copy back under the lock.
            with daily_bet_tracker.ledger_lock(path):
                with open(path) as handle:
                    fresh_ledger = json.load(handle)
                if isinstance(fresh_ledger, dict):
                    fresh_bets = fresh_ledger.get("bets") or []
                    if isinstance(fresh_bets, list):
                        for fresh_bet in fresh_bets:
                            if not isinstance(fresh_bet, dict):
                                continue
                            bet_id = fresh_bet.get("bet_id")
                            if bet_id in applied_ids or bet_id not in staged:
                                continue
                            if fresh_bet.get("status") != "PENDING":
                                continue
                            result = staged[bet_id]
                            fresh_bet["status"] = result["status"]
                            fresh_bet["actual_result"] = result["actual_result"]
                            fresh_bet["profit_loss"] = result["profit_loss"]
                            fresh_bet["settled_at"] = result["settled_at"]
                            if "actual_stat" in result:
                                fresh_bet["actual_stat"] = result["actual_stat"]
                            if "void_reason" in result:
                                fresh_bet["void_reason"] = result["void_reason"]
                            applied_ids.add(bet_id)
                        if applied_ids:
                            fresh_ledger["updated_at"] = now_iso
                            _atomic_write(path, fresh_ledger)
                        final_bets = fresh_bets
                    else:
                        final_bets = []
                # A non-dict fresh ledger cannot be applied to; leave the
                # on-disk copy untouched and report the initial bets.
            details = [staged_details[bid] for bid in staged_order if bid in applied_ids]
        final_by_id = {b.get("bet_id"): b for b in final_bets
                       if isinstance(b, dict)
                       and daily_bet_tracker.normalize_sport(b.get("sport")) == "nfl"}

        if conn is not None:
            _mirror_sql = (
                """UPDATE user_bets SET actual_result = ?, profit_loss = ?, resolved_at = ?
                   WHERE game_id = ? AND actual_result IS NULL AND resolved_at IS NULL
                     AND LOWER(sport) = 'nfl'"""
            )
            _failed_mirrors = set()
            for item in details:
                try:
                    conn.execute(
                        _mirror_sql,
                        (item["status"].lower(), item["profit_loss"], now_iso, item["bet_id"]),
                    )
                    conn.commit()
                except Exception:
                    mirror_errors += 1
                    _failed_mirrors.add(item["bet_id"])
            # Repair mirrors for bets settled on earlier runs whose
            # user_bets UPDATE failed (or never ran). Idempotent: the
            # WHERE clause makes already-mirrored rows rowcount 0.
            for bet in final_bets:
                if not isinstance(bet, dict):
                    continue
                if daily_bet_tracker.normalize_sport(bet.get("sport")) != "nfl":
                    continue
                if bet.get("status") not in ("WIN", "LOSS", "PUSH"):
                    continue
                if bet.get("profit_loss") is None or not bet.get("bet_id"):
                    continue
                resolved_at = bet.get("settled_at") or bet.get("resolved_at") or now_iso
                try:
                    cur = conn.execute(
                        _mirror_sql,
                        (bet["status"].lower(), float(bet["profit_loss"]), resolved_at, bet["bet_id"]),
                    )
                    conn.commit()
                except Exception:
                    if bet["bet_id"] not in _failed_mirrors:
                        mirror_errors += 1
                        _failed_mirrors.add(bet["bet_id"])
                    continue
                rowcount = getattr(cur, "rowcount", 0)
                if isinstance(rowcount, int) and not isinstance(rowcount, bool) and rowcount > 0:
                    mirrors_repaired += rowcount
        pending = sum(1 for b in final_bets if _is_nfl_pending(b))
        total_pending = sum(
            1 for b in final_bets if isinstance(b, dict) and b.get("status") == "PENDING"
        )
    finally:
        if own:
            conn.close()

    summary = {
        "settled": len(details),
        "manual_settled": manual_settled,
        "wins": sum(d["status"] == "WIN" for d in details),
        "losses": sum(d["status"] == "LOSS" for d in details),
        "pushes": sum(d["status"] == "PUSH" for d in details),
        "pending": pending,
        "total_pending": total_pending,
        "details": details,
        "mirror_errors": mirror_errors,
        "mirrors_repaired": mirrors_repaired,
    }
    if ledger_path is None or account_path is not None:
        try:
            from model import account
            summary["account_applied"] = account.apply_settled_bets(list(final_by_id.values()), path=account_path)
        except Exception as exc:  # pragma: no cover - defensive
            summary["account_applied"] = 0
            summary["account_error"] = str(exc)
    if verbose:
        print(
            f"Settled {summary['settled']} NFL bet(s): {summary['wins']}W-{summary['losses']}L-"
            f"{summary['pushes']}P | {pending} NFL still pending ({total_pending} total pending)"
        )
        for item in details:
            print(f"  {item['bet_id']}: {item['status']} ({item['result']}) {item['profit_loss']:+.2f}")
    return summary


def _pct(value):
    if not _num(value):
        return "—"
    return f"{float(value):.1%}"


def _weather_badge(game):
    weather = game.get("weather") or {}
    indoor = bool(game.get("indoor") or weather.get("indoor"))
    if indoor:
        return " 🏟️ DOME"
    parts = []
    if _num(weather.get("temp")):
        parts.append(f"{float(weather['temp']):.0f}°F")
    if _num(weather.get("wind")):
        parts.append(f"wind {float(weather['wind']):.0f} mph")
    if _num(weather.get("precip_pct")) and float(weather["precip_pct"]) > 0:
        parts.append(f"precip {float(weather['precip_pct']):.0f}%")
    condition = weather.get("condition")
    if isinstance(condition, str) and condition.strip() and not condition.strip().replace(".", "", 1).isdigit():
        parts.append(condition.strip())
    if not parts:
        return ""
    return " 🌤️ " + ", ".join(parts)


def _qb_badge(pick):
    if pick.get("has_questionable_qb"):
        return " ⚠️ Questionable QB"
    warnings = pick.get("warnings") or []
    if pick.get("qb_starter_unconfirmed") or "assumed_starter_qb_injured" in warnings:
        return " ⚠️ QB starter unconfirmed"
    if pick.get("has_qb_injury_alert") or pick.get("injury_flag"):
        return " ⚠️ " + (pick.get("injury_flag") or "QB alert")
    return ""


def render_nfl_card_markdown(card):
    """Markdown report with go-live banner, weather, leans, sizing, and pass-overs."""
    settings = card.get("settings") or {}
    picks = card.get("picks") or []
    requested = int(card.get("n_picks") or len(picks) or DEFAULT_NFL_N_PICKS)
    n = len(picks)
    title = f"NFL Week {card.get('week') or '—'} Top {n} Card" if n else f"NFL Week {card.get('week') or '—'} Card"
    min_ev = float(settings.get("min_ev") or 0.0)
    lines = [
        f"# {title} — {card.get('slate_date') or '—'}",
        f"_Source: {card.get('source') or '—'} · generated {card.get('generated_at') or '—'} · "
        f"min EV {min_ev:.0%} · scope {settings.get('slate_scope') or 'week'} · "
        f"mode: {card.get('selected_mode') or 'diversified'}_",
        "",
    ]
    if card.get("all_markets_informational"):
        lines += [
            "> **INFORMATIONAL-ONLY** — no NFL market has cleared the go-live gate. "
            "This card is a diagnostic, not a staking recommendation.",
            "",
        ]
    go_live = card.get("go_live_status") or {}
    if go_live:
        lines.append("## Go-live")
        for market in NFL_MARKETS:
            row = go_live.get(market) or {}
            lines.append(
                f"- **{market}**: {row.get('verdict') or 'INFORMATIONAL-ONLY'}"
                + (f" — {row.get('reason')}" if row.get("reason") else "")
            )
        lines.append("")

    lines.append("## Slate")
    slate = card.get("slate") or []
    if not slate:
        lines.append("No games on this slate.")
    for game in slate:
        tag = " — LIVE (skipped)" if game.get("status") == "live" else ""
        lines.append(
            f"- {_time_et(game.get('commence_time'))} · **{game.get('matchup')}**"
            f"{_weather_badge(game)}{tag}"
        )

    lines += ["", "## Injuries"]
    any_injury = False
    teams = []
    for game in slate:
        for team in (game.get("away_team"), game.get("home_team")):
            if team and team not in teams:
                teams.append(team)
    for team in teams:
        rows = (card.get("injuries") or {}).get(team) or []
        if rows:
            any_injury = True
            lines.append("- **{team}**: ".format(team=team) + ", ".join(
                f"{row.get('player')} ({row.get('status')})" for row in rows
            ))
    if not any_injury:
        lines.append("- None reported")

    lines += [
        "",
        f"## Picks ({card.get('selected_mode') or 'diversified'}) — "
        f"{card.get('eligible_count', 0)} of {card.get('candidates_scored', 0)} sides cleared the gate",
    ]
    if not picks:
        lines.append("No bets cleared the consensus gate. Pass.")
    else:
        if n < requested:
            lines.append(
                f"_Only {n} of the {requested} requested bets cleared the {min_ev:.0%} EV floor "
                "and the one-bet-per-game rules._"
            )
        lines += [
            "",
            "| # | Pick | Game | Odds | Model | Market | EV | Flags |",
            "|---|---|---|---|---|---|---|---|",
        ]
        for index, pick in enumerate(picks, 1):
            flag = pick.get("injury_flag") or ""
            badge = _qb_badge(pick)
            info = " [INFO-ONLY]" if pick.get("market_verdict") == "INFORMATIONAL-ONLY" else ""
            lines.append(
                f"| {index} | **{pick.get('selection')}**{info} | {pick.get('matchup')} | "
                f"{_fmt_odds(pick.get('odds'))} | {_pct(pick.get('model_prob'))} | "
                f"{_pct(pick.get('market_prob'))} | {_pct(pick.get('ev')) if _num(pick.get('ev')) else '—'} | "
                f"{(badge or ('⚠️ ' + flag if flag else '✅'))} |"
            )

    leans = card.get("top_leans") or []
    lines += ["", "## Diagnostic top leans"]
    if not leans:
        lines.append("No priced sides on the in-scope slate.")
    else:
        lines += [
            "| Lean | EV A | EV B | Consensus | Block |",
            "|---|---|---|---|---|",
        ]
        for lean in leans:
            reasons = ", ".join(lean.get("block_reasons") or []) or "—"
            lines.append(
                f"| {lean.get('selection')} | {_pct(lean.get('ev_a'))} | {_pct(lean.get('ev_b'))} | "
                f"{'yes' if lean.get('consensus_passed') else 'no'} | {reasons} |"
            )

    sizing = card.get("sizing")
    if sizing and not sizing.get("error"):
        lines += [
            "",
            f"## Sizing — ${float(sizing.get('bankroll') or 0):.2f} bankroll "
            f"(${float(sizing.get('singles_budget') or 0):.2f} singles + "
            f"${float(sizing.get('parlay_stake') or 0):.2f} parlay)",
        ]
        method = sizing.get("method_used") or sizing.get("method") or "equal"
        method_line = f"**Sizing method:** {method}"
        if sizing.get("whole_dollars"):
            method_line += " (whole-dollar stakes)"
        if sizing.get("fallback_reason"):
            method_line += f" — {sizing['fallback_reason']}"
        lines.append(method_line)
        lines += ["", "| Pick | Odds | Stake | Pays |", "|---|---|---|---|"]
        for leg in sizing.get("legs") or []:
            lines.append(
                f"| {leg.get('selection')} | {_fmt_odds(leg.get('odds'))} ({float(leg.get('decimal_odds') or 0):.2f}x) | "
                f"${float(leg.get('stake') or 0):.2f} | ${float(leg.get('payout') or 0):.2f} |"
            )
        parlay = sizing.get("parlay") or {}
        if parlay.get("stake"):
            lines.append(
                f"| Parlay ({len(sizing.get('legs') or [])} legs) | {_fmt_odds(parlay.get('american_odds'))} "
                f"({float(parlay.get('decimal_odds') or 0):.2f}x) | ${float(parlay['stake']):.2f} | "
                f"${float(parlay.get('payout') or 0):.2f} |"
            )
        if sizing.get("expected_net") is not None:
            lines.append(f"\nModel expected net: {_fmt_money(sizing['expected_net'], signed=True)}")
        summary_rows = sizing.get("outcome_summary") or []
        if summary_rows:
            lines.append("")
            lines.append("**Outcome summary (net P&L)**")
            for row in summary_rows:
                lines.append(f"- {row.get('label')} hit: {_net_range([row.get('min_net'), row.get('max_net')])}")
    elif sizing and sizing.get("error"):
        lines.append(f"\nSizing error: {sizing['error']}")

    warnings = []
    for pick in card.get("passed_over") or []:
        ev_b = pick.get("ev_b")
        if not _num(ev_b):
            ev_b = pick.get("ev")
        ev_text = f"{float(ev_b):+.1%}" if _num(ev_b) else "—"
        warnings.append(f"- Passed over **{pick.get('selection')}** (EV B {ev_text}): {pick.get('reason')}")
    for pick in card.get("injury_flagged") or []:
        warnings.append(f"- **{pick.get('selection')}**: {pick.get('injury_flag')}")
    if card.get("live_games_skipped"):
        warnings.append("- Live games skipped: " + ", ".join(card["live_games_skipped"]))
    if warnings:
        lines += ["", "## Passed over"] + warnings
    return "\n".join(lines)


def save_nfl_card(card, path=NFL_CARD_PATH):
    """Atomically save the assembled card."""
    return _atomic_write(path, card)


def main(argv=None):
    """CLI for the weekly card and NFL settlement."""
    parser = argparse.ArgumentParser(description="Weekly NFL Top-N card and settlement")
    parser.add_argument("--settle", action="store_true", help="Grade pending NFL ledger bets")
    parser.add_argument("--bankroll", type=float, default=DEFAULT_NFL_BANKROLL)
    parser.add_argument("--parlay-stake", type=float, default=DEFAULT_NFL_PARLAY_STAKE)
    parser.add_argument("--picks", type=int, default=DEFAULT_NFL_N_PICKS, help="Number of picks (1..8)")
    parser.add_argument("--min-ev", type=float, default=DEFAULT_NFL_MIN_EV, help="EV floor per $1 (0.04 = +4%%)")
    parser.add_argument("--sizing", choices=("growth", "equal"), default="growth")
    parser.add_argument("--diversify", dest="diversify", action="store_true", help="Max one pick per game (default)")
    parser.add_argument("--no-diversify", dest="diversify", action="store_false", help="Allow one pick per market")
    parser.add_argument("--whole-dollars", dest="whole_dollars", action="store_true")
    parser.add_argument("--no-whole-dollars", dest="whole_dollars", action="store_false")
    parser.add_argument("--scope", choices=("week", "today"), default="week", help="Slate window")
    parser.add_argument("--include-questionable-qb", action="store_true",
                        help="Keep sides flagged with a questionable quarterback")
    parser.add_argument("--season", type=int, default=None)
    parser.add_argument("--week", type=int, default=None)
    parser.add_argument("--no-snapshots", action="store_true", help="Do not write odds snapshots")
    parser.add_argument("--save", action="store_true", help=f"Save to {NFL_CARD_PATH}")
    parser.add_argument("--json", action="store_true", help="Print the card as JSON")
    parser.add_argument("--no-card", action="store_true", help="Only run --settle")
    parser.set_defaults(diversify=True, whole_dollars=True)
    args = parser.parse_args(argv)

    if not 1 <= args.picks <= 8:
        parser.error("--picks must be between 1 and 8")
    if args.parlay_stake < 0:
        parser.error("--parlay-stake must be >= 0")
    if args.parlay_stake >= args.bankroll:
        parser.error("--parlay-stake must be less than --bankroll")

    exit_code = 0
    if args.settle:
        summary = settle_nfl_pending_bets(include_manual=True)
        if isinstance(summary, dict) and summary.get("account_error"):
            exit_code = 1
            print(f"ACCOUNT ERROR: {summary['account_error']}")
        if isinstance(summary, dict) and (summary.get("mirror_errors") or 0) > 0:
            exit_code = 1
            print(f"WARNING: NFL settlement mirror_errors={summary['mirror_errors']}: "
                  "SQLite user_bets mirror failed for settled bet(s); "
                  "ledger results are saved but the DB mirror needs repair.",
                  file=sys.stderr)
    if args.no_card:
        return exit_code

    from model import account as account_mod
    account_state = account_mod.load_account()
    if account_state.get("corrupt"):
        exit_code = 1
        print(f"ACCOUNT ERROR: {account_mod.ACCOUNT_PATH} is corrupt; growth sizing falls back "
              "to equal payout until it is fixed.")
    account_balance = account_state.get("balance")

    scored = score_nfl_slate(
        season=args.season, week=args.week, save_snapshots=not args.no_snapshots,
    )
    card = assemble_nfl_card(
        scored, bankroll=args.bankroll, parlay_stake=args.parlay_stake, n_picks=args.picks,
        min_ev=args.min_ev, diversify=args.diversify, sizing_method=args.sizing,
        account_balance=account_balance, whole_dollars=args.whole_dollars,
        slate_scope=args.scope, skip_questionable_qb=not args.include_questionable_qb,
    )
    if args.save:
        print(f"Saved card to {save_nfl_card(card)}")
        print(f"Saved scored slate to {save_nfl_scored_slate(scored)}")
    print(json.dumps(card, indent=2, default=str) if args.json else render_nfl_card_markdown(card))
    return exit_code


if __name__ == "__main__":
    sys.exit(main())
