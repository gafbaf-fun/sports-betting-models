"""
Milestone 5-A: NFL prediction accuracy log report card.

Reads ``nfl_predictions`` / ``nfl_prop_predictions`` together with completed
``nfl_games`` / ``nfl_player_week_stats`` (read-only) and grades model
predictions against actual results and against the market line.

Usage:
    /usr/bin/python3 -m model.nfl.accuracy [--source live|backtest|all]
        [--season S] [--week W] [--which latest|earliest] [--json]
        [--db-path PATH] [--backfill]
"""
from __future__ import annotations

import argparse
import json
import math
import os
import re
import sqlite3
import sys

import numpy as np
import pandas as pd

_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

BREAK_EVEN_110 = 0.5238
BREAK_EVEN_115 = 0.5349
MIN_CELL_N = 20
MIN_FACTOR_N = 100

ACCURACY_SUMMARY_PATH = os.path.join(_ROOT, "data", "nfl_accuracy_summary.json")
NFL_ACCURACY_SUMMARY_PATH = ACCURACY_SUMMARY_PATH

# prop_type -> column in nfl_player_week_stats (see espn_props._PROP_ACTUAL_FIELDS
# settlement fields, mapped onto player-week-stats columns). Anytime TD actual
# is derived from rushing_tds + receiving_tds unless anytime_tds-like column.
PROP_STAT_MAP = {
    "Passing Yards": "passing_yards",
    "Passing Touchdowns": "passing_tds",
    "Passing TDs": "passing_tds",
    "Rushing Yards": "rushing_yards",
    "Receiving Yards": "receiving_yards",
    "Receptions": "receptions",
    "Anytime TD": "anytime_tds",
    "Anytime Touchdown": "anytime_tds",
    "Anytime Touchdown Scorer": "anytime_tds",
    "Touchdown Scorer": "anytime_tds",
}


# ---------------------------------------------------------------------------
# helpers
# ---------------------------------------------------------------------------

def _finite(v):
    try:
        if v is None or pd.isna(v):
            return None
    except (TypeError, ValueError):
        pass
    try:
        f = float(v)
    except (TypeError, ValueError):
        return None
    return f if math.isfinite(f) else None


def _ro_conn(db_path):
    path = os.path.abspath(str(db_path)) if db_path else None
    if not path or not os.path.exists(path):
        return None, path
    conn = sqlite3.connect(f"file:{path}?mode=ro", uri=True)
    conn.row_factory = sqlite3.Row
    return conn, path


def _read_table(db_path, table):
    conn, _ = _ro_conn(db_path)
    if conn is None:
        return pd.DataFrame()
    try:
        exists = conn.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name=?", (table,)).fetchone()
        if not exists:
            return pd.DataFrame()
        conn.row_factory = sqlite3.Row
        df = pd.DataFrame([dict(r) for r in conn.execute(f"SELECT * FROM {table}")])
        if table in ("nfl_predictions", "nfl_prop_predictions") and not df.empty:
            df = _attach_row_features(conn, df)
        return df
    except sqlite3.Error:
        return pd.DataFrame()
    finally:
        conn.close()


def _parse_features(value):
    if value is None:
        return {}
    if isinstance(value, dict):
        return dict(value)
    try:
        if pd.isna(value):
            return {}
    except (TypeError, ValueError):
        pass
    try:
        parsed = json.loads(value) if isinstance(value, str) else value
    except (ValueError, TypeError):
        return {}
    return parsed if isinstance(parsed, dict) else {}


def _attach_row_features(conn, df):
    if "feature_hash" not in df.columns:
        if "features" not in df.columns:
            df = df.copy(); df["features"] = [{} for _ in range(len(df))]
        return df
    df = df.copy()
    fmap = {}
    try:
        from model.nfl.database import load_feature_sets
        fmap = load_feature_sets(conn=conn)
    except Exception:
        fmap = {}
    df["features"] = [dict(fmap.get(h) or {}) if isinstance(h, str) else {} for h in df["feature_hash"]]
    return df


def _is_binary_td(prop_type):
    pt = str(prop_type or "").strip().lower()
    if not pt:
        return False
    if "anytime" in pt:
        return True
    if "touchdown scorer" in pt or pt.endswith(" td scorer"):
        return True
    return bool(re.search(r"(2\+|3\+).*\btd", pt) or re.search(r"\btd.*(2\+|3\+)", pt))


def _is_anytime_td(prop_type):
    pt = str(prop_type or "").strip().lower()
    return "anytime" in pt or "touchdown scorer" in pt


def _american_to_decimal(price):
    f = _finite(price)
    if f is None or abs(f) < 100:
        return None
    return 1.0 + f / 100.0 if f > 0 else 1.0 + 100.0 / abs(f)


def _parse_timestamp(value):
    from datetime import datetime, timezone
    if value is None:
        return None
    try:
        if pd.isna(value):
            return None
    except (TypeError, ValueError):
        pass
    text = str(value).strip()
    if not text:
        return None
    try:
        dt = datetime.fromisoformat(text.replace("Z", "+00:00"))
    except ValueError:
        try:
            dt = pd.to_datetime(text).to_pydatetime()
        except Exception:
            return None
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc)


def _kickoff_utc(gameday, gametime):
    """Kickoff datetime (UTC) from nfl_games gameday/gametime (US/Eastern), or None."""
    from datetime import datetime, timezone, time as dtime
    day = str(gameday or "")[:10].strip()
    tm = str(gametime or "").strip()
    if not day or not tm:
        return None
    try:
        date = datetime.strptime(day, "%Y-%m-%d").date()
    except ValueError:
        return None
    ampm = None
    up = tm.upper().replace(" ", "")
    if up.endswith("AM") or up.endswith("PM"):
        ampm = up[-2:]; up = up[:-2]
    parts = up.split(":")
    try:
        hour = int(parts[0]); minute = int(parts[1]) if len(parts) > 1 else 0
    except (ValueError, IndexError):
        return None
    if ampm == "PM" and hour < 12:
        hour += 12
    if ampm == "AM" and hour == 12:
        hour = 0
    try:
        from zoneinfo import ZoneInfo
        tz = ZoneInfo("America/New_York")
    except Exception:
        return None
    dt_eastern = datetime.combine(date, dtime(hour, minute), tzinfo=tz)
    return dt_eastern.astimezone(timezone.utc)


def _apply_source_precedence(df, keys):
    """For source='all': where a live row exists for a key, drop backtest rows."""
    if df is None or df.empty or "source" not in df.columns:
        return df
    live_keys = set(map(tuple, df.loc[df["source"] == "live", list(keys)].astype(str).values.tolist()))
    if not live_keys:
        return df
    mask = []
    for rec in df[list(keys) + ["source"]].to_dict(orient="records"):
        key = tuple(str(rec.get(k)) for k in keys)
        mask.append(not (rec.get("source") != "live" and key in live_keys))
    return df.loc[mask].reset_index(drop=True)



def _source_filter(source):
    if source in (None, "all"):
        return None
    return str(source)


def _resolve_db(db_path):
    if db_path:
        return db_path
    try:
        import config
        return config.NFL_DATABASE_PATH
    except Exception:
        return os.path.join(_ROOT, "data", "nfl_model.db")


def _latest_per(df, keys, which):
    if df.empty:
        return df
    work = df.copy()
    work["_created"] = work["created_at"].fillna("") if "created_at" in work else ""
    work["_id"] = work["id"] if "id" in work else 0
    if which == "latest":
        work = work.sort_values(list(keys) + ["_created", "_id"], kind="mergesort",
                                ascending=[True] * len(keys) + [False, False])
    else:
        work = work.sort_values(list(keys) + ["_created", "_id"], kind="mergesort", ascending=True)
    work = work.drop_duplicates(subset=list(keys), keep="first")
    return work.drop(columns=[c for c in ("_created", "_id") if c in work.columns]).reset_index(drop=True)


def _outcome(actual_diff):
    if actual_diff is None:
        return None
    if abs(actual_diff) <= 1e-9:
        return "push"
    return "win" if actual_diff > 0 else "loss"


# ---------------------------------------------------------------------------
# grading
# ---------------------------------------------------------------------------

def grade_team_predictions(db_path=None, source="live", season=None, week=None, which="latest"):
    """Grade team predictions against completed games. One row per (game, source)."""
    db_path = _resolve_db(db_path)
    preds = _read_table(db_path, "nfl_predictions")
    games = _read_table(db_path, "nfl_games")
    if preds.empty or games.empty:
        return pd.DataFrame()
    for col in ("feature_hash", "market_spread", "market_total", "market_home_prob", "source",
                "consensus_margin", "consensus_total"):
        if col not in preds.columns:
            preds[col] = None
    if "source" not in preds.columns or preds["source"].isna().all():
        preds["source"] = "live"
    preds["source"] = preds["source"].fillna("live")
    sf = _source_filter(source)
    if sf:
        preds = preds[preds["source"] == sf]
    if season is not None:
        preds = preds[pd.to_numeric(preds.get("season"), errors="coerce") == int(season)]
    if week is not None:
        preds = preds[pd.to_numeric(preds.get("week"), errors="coerce") == int(week)]
    if preds.empty:
        return pd.DataFrame()
    preds = _apply_source_precedence(preds, ["game_id"]) if not sf else preds
    preds = _latest_per(preds, ["game_id", "source"], which)
    games = games[games["home_score"].notna() & games["away_score"].notna()].copy()
    if games.empty:
        return pd.DataFrame()
    merged = preds.merge(games, on="game_id", suffixes=("", "_game"), how="inner")
    if merged.empty:
        return pd.DataFrame()

    rows = []
    for rec in merged.to_dict(orient="records"):
        # pre-kickoff filter for live rows only (backtest rows are point-in-time by construction,
        # their created_at is the backfill time)
        if (rec.get("source") or "live") == "live":
            created_dt = _parse_timestamp(rec.get("created_at"))
            kickoff_dt = _kickoff_utc(rec.get("gameday"), rec.get("gametime"))
            if created_dt is not None and kickoff_dt is not None and created_dt >= kickoff_dt:
                continue
        pred_margin = _finite(rec.get("pred_margin"))
        pred_total = _finite(rec.get("pred_total"))
        actual_margin = _finite(rec.get("home_score")) - _finite(rec.get("away_score")) if _finite(rec.get("home_score")) is not None else None
        if rec.get("result") is not None and _finite(rec.get("result")) is not None:
            actual_margin = _finite(rec.get("result"))
        actual_total = _finite(rec.get("total"))
        if actual_total is None and actual_margin is not None:
            actual_total = _finite(rec.get("home_score")) + _finite(rec.get("away_score"))
        market_spread = _finite(rec.get("market_spread"))
        if market_spread is None:
            market_spread = _finite(rec.get("spread_line"))
        market_total = _finite(rec.get("market_total"))
        if market_total is None:
            market_total = _finite(rec.get("total_line"))
        market_margin = -market_spread if market_spread is not None else None

        margin_error = (actual_margin - pred_margin) if actual_margin is not None and pred_margin is not None else None
        total_error = (actual_total - pred_total) if actual_total is not None and pred_total is not None else None
        market_margin_error = (actual_margin - market_margin) if actual_margin is not None and market_margin is not None else None
        market_total_error = (actual_total - market_total) if actual_total is not None and market_total is not None else None

        def _closer(me, mke):
            if me is None or mke is None:
                return None
            return bool(abs(me) < abs(mke) - 1e-12)

        # ATS
        ats_pick = ats_result = None
        if pred_margin is not None and market_margin is not None:
            if abs(pred_margin - market_margin) <= 1e-9:
                ats_pick = None
                ats_result = None  # no pick, separate from a push
            else:
                ats_pick = "home" if pred_margin > market_margin else "away"
                diff = (actual_margin + market_spread) if (actual_margin is not None and market_spread is not None) else None
                if diff is not None:
                    home_out = _outcome(diff)
                    ats_result = home_out if ats_pick == "home" else ("push" if home_out == "push" else ("loss" if home_out == "win" else "win"))
        ou_pick = ou_result = None
        if pred_total is not None and market_total is not None:
            if abs(pred_total - market_total) <= 1e-9:
                ou_pick, ou_result = None, None  # no pick, separate from a push
            else:
                ou_pick = "over" if pred_total > market_total else "under"
                diff = (actual_total - market_total) if actual_total is not None else None
                if diff is not None:
                    over_out = _outcome(diff)
                    ou_result = over_out if ou_pick == "over" else ("push" if over_out == "push" else ("loss" if over_out == "win" else "win"))

        features = rec.get("features") if isinstance(rec.get("features"), dict) else _parse_features(rec.get("features_json"))
        row = {
            "game_id": rec.get("game_id"), "season": rec.get("season") if _finite(rec.get("season")) is not None else rec.get("season_game"),
            "week": rec.get("week") if "week" in rec else rec.get("week_game"),
            "home_team": rec.get("home_team"), "away_team": rec.get("away_team"),
            "source": rec.get("source") or "live", "model_version": rec.get("model_version"),
            "created_at": rec.get("created_at"),
            "pred_margin": pred_margin, "pred_total": pred_total,
            "pred_home_prob": _finite(rec.get("consensus_home_prob")) if _finite(rec.get("consensus_home_prob")) is not None else _finite(rec.get("signal_a_home_prob")),
            "signal_a_home_prob": _finite(rec.get("signal_a_home_prob")),
            "signal_b_home_prob": _finite(rec.get("signal_b_home_prob")),
            "consensus_home_prob": _finite(rec.get("consensus_home_prob")),
            "actual_margin": actual_margin, "actual_total": actual_total,
            "home_win": (1 if actual_margin > 0 else 0) if actual_margin is not None and actual_margin != 0 else None,
            "margin_error": margin_error, "total_error": total_error,
            "market_spread": market_spread, "market_total": market_total,
            "market_home_prob": _finite(rec.get("market_home_prob")),
            "market_margin": market_margin,
            "market_margin_error": market_margin_error, "market_total_error": market_total_error,
            "model_closer_than_market": _closer(margin_error, market_margin_error),
            "model_closer_than_market_total": _closer(total_error, market_total_error),
            "ats_pick": ats_pick, "ats_result": ats_result,
            "ou_pick": ou_pick, "ou_result": ou_result,
            "ats_no_pick": bool(pred_margin is not None and market_margin is not None and abs(pred_margin - market_margin) <= 1e-9),
            "ou_no_pick": bool(pred_total is not None and market_total is not None and abs(pred_total - market_total) <= 1e-9),
            "consensus_margin": _finite(rec.get("consensus_margin")),
            "consensus_total": _finite(rec.get("consensus_total")),
            "features": features, "feature_hash": rec.get("feature_hash"),
            # segment inputs from nfl_games
            "div_game": _finite(rec.get("div_game")), "roof": rec.get("roof"),
            "wind": _finite(rec.get("wind")), "temp": _finite(rec.get("temp")),
            "home_rest": _finite(rec.get("home_rest")), "away_rest": _finite(rec.get("away_rest")),
            "game_type": rec.get("game_type") if "game_type" in rec else None,
            "spread_line_game": _finite(rec.get("spread_line")),
        }
        # week from game if pred week missing
        if row["week"] is None and "week_game" in rec:
            row["week"] = rec.get("week_game")
        if row["season"] is None and "season_game" in rec:
            row["season"] = rec.get("season_game")
        for k, v in features.items():
            col = k if k not in row else f"feat_{k}"
            row[col] = v
        rows.append(row)
    result = pd.DataFrame(rows)
    result.attrs["ungradeable_excluded"] = 0
    return result


def _prop_actual(rec, prop_type):
    col = PROP_STAT_MAP.get(prop_type)
    if col is None:
        return None
    if col == "anytime_tds":
        # nfl_player_week_stats has no anytime_tds column; derive from rushing+receiving TDs
        rush = _finite(rec.get("rushing_tds"))
        recv = _finite(rec.get("receiving_tds"))
        if rush is None and recv is None:
            direct = _finite(rec.get("anytime_tds"))
            return direct
        return (rush or 0.0) + (recv or 0.0)
    return _finite(rec.get(col))


def grade_prop_predictions(db_path=None, source="live", season=None, week=None, which="latest"):
    """Grade prop predictions against ``nfl_player_week_stats`` actuals."""
    db_path = _resolve_db(db_path)
    preds = _read_table(db_path, "nfl_prop_predictions")
    stats = _read_table(db_path, "nfl_player_week_stats")
    games = _read_table(db_path, "nfl_games")
    if preds.empty:
        df = pd.DataFrame()
        df.attrs["ungradeable_excluded"] = 0
        return df
    if "source" not in preds.columns:
        preds["source"] = "live"
    preds["source"] = preds["source"].fillna("live")
    sf = _source_filter(source)
    if sf:
        preds = preds[preds["source"] == sf]
    if season is not None and "season" in preds:
        preds = preds[pd.to_numeric(preds["season"], errors="coerce") == int(season)]
    if week is not None and "week" in preds:
        preds = preds[pd.to_numeric(preds["week"], errors="coerce") == int(week)]
    if preds.empty:
        df = pd.DataFrame(); df.attrs["ungradeable_excluded"] = 0; return df
    preds = _apply_source_precedence(preds, ["game_id", "player_id", "prop_type"]) if not sf else preds
    preds = _latest_per(preds, ["game_id", "player_id", "prop_type", "source"], which)

    stat_lookup = {}
    if not stats.empty:
        for rec in stats.to_dict(orient="records"):
            stat_lookup[(str(rec.get("game_id")), str(rec.get("player_id")))] = rec
    game_lookup = {}
    if not games.empty:
        for rec in games.to_dict(orient="records"):
            game_lookup[str(rec.get("game_id"))] = rec

    rows = []
    excluded = 0
    for rec in preds.to_dict(orient="records"):
        prop_type = rec.get("prop_type")
        stat = stat_lookup.get((str(rec.get("game_id")), str(rec.get("player_id"))))
        actual = None
        if stat is not None and prop_type in PROP_STAT_MAP:
            actual = _prop_actual(stat, prop_type)
        if actual is None:
            excluded += 1
            continue
        proj_mean = _finite(rec.get("proj_mean"))
        line = _finite(rec.get("line"))
        p_over, p_under = _finite(rec.get("p_over")), _finite(rec.get("p_under"))
        features = rec.get("features") if isinstance(rec.get("features"), dict) else _parse_features(rec.get("features_json"))
        game = game_lookup.get(str(rec.get("game_id")), {})
        home_team, away_team = game.get("home_team"), game.get("away_team")
        team = rec.get("team")
        is_home = None
        if team and home_team and str(team) == str(home_team):
            is_home = 1
        elif team and away_team and str(team) == str(away_team):
            is_home = 0
        fav = None
        spread = _finite(game.get("spread_line"))
        if spread is not None and is_home is not None:
            # player's team favored if (home & spread<0) or (away & spread>0)
            fav = 1 if (is_home == 1 and spread < 0) or (is_home == 0 and spread > 0) else 0
        binary_td = _is_binary_td(prop_type)
        anytime_td = _is_anytime_td(prop_type)
        actual_raw = actual
        if anytime_td:
            actual = 1.0 if actual > 0 else 0.0
        line_kind = str(rec.get("line_kind") or ("synthetic" if (rec.get("source") or "live") == "backtest" else "book"))
        over_only_flag = False
        if "over_only" in rec and rec.get("over_only") is not None:
            try:
                over_only_flag = int(float(rec.get("over_only"))) == 1
            except (TypeError, ValueError):
                over_only_flag = str(rec.get("over_only")).strip().lower() in ("true", "1", "yes")
        over_only = bool(over_only_flag or binary_td)
        odds_est = False
        if "odds_estimated" in rec and rec.get("odds_estimated") is not None:
            try:
                odds_est = int(float(rec.get("odds_estimated"))) == 1
            except (TypeError, ValueError):
                odds_est = str(rec.get("odds_estimated")).strip().lower() in ("true", "1", "yes")
        push = (line is not None and abs(actual_raw - line) <= 1e-9 and abs(line - round(line)) < 1e-9 and not binary_td)
        hit_over = None
        if binary_td:
            if anytime_td:
                hit_over = 1 if actual > 0 else 0
            elif line is not None:
                hit_over = 1 if actual_raw > line else 0
        elif line is not None and not push:
            hit_over = 1 if actual_raw > line else 0
        if over_only:
            model_side = "over"
        else:
            model_side = "over" if (p_over or 0) > (p_under or 0) else "under"
        side_prob = p_over if model_side == "over" else p_under
        model_side_won = None
        if hit_over is not None and not over_only:
            model_side_won = 1 if (model_side == "over" and hit_over == 1) or (model_side == "under" and hit_over == 0) else 0
        chosen_price = _finite(rec.get("over_price")) if model_side == "over" else _finite(rec.get("under_price"))
        decimal_odds = _american_to_decimal(chosen_price)
        break_even = (1.0 / decimal_odds) if decimal_odds else None
        has_real_price = bool(not odds_est and chosen_price is not None and decimal_odds is not None
                              and line_kind != "synthetic" and not over_only)
        profit_flat = None
        if has_real_price and model_side_won is not None:
            profit_flat = (decimal_odds - 1.0) if model_side_won == 1 else -1.0
        closer = None
        if proj_mean is not None and line is not None and line_kind != "synthetic" and not binary_td:
            closer = bool(abs(actual_raw - proj_mean) < abs(actual_raw - line) - 1e-12)
        row = {
            "game_id": rec.get("game_id"), "season": rec.get("season"), "week": rec.get("week"),
            "player_id": rec.get("player_id"), "player_name": rec.get("player_name"),
            "team": team, "opponent": rec.get("opponent"), "position": rec.get("position"),
            "position_bucket": rec.get("position"), "prop_type": prop_type,
            "source": rec.get("source") or "live", "model_version": rec.get("model_version"),
            "created_at": rec.get("created_at"), "line": line,
            "over_price": _finite(rec.get("over_price")), "under_price": _finite(rec.get("under_price")),
            "proj_mean": proj_mean, "proj_median": _finite(rec.get("proj_median")), "proj_std": _finite(rec.get("proj_std")),
            "p_over": p_over, "p_under": p_under, "p_push": _finite(rec.get("p_push")),
            "actual": actual, "actual_raw": actual_raw,
            "error": (actual - proj_mean) if proj_mean is not None else None,
            "over_only": bool(over_only), "is_binary_td": bool(binary_td),
            "is_anytime_td": bool(anytime_td), "line_kind": line_kind,
            "odds_estimated": bool(odds_est), "has_real_price": bool(has_real_price),
            "chosen_price": chosen_price, "decimal_odds": decimal_odds,
            "break_even": break_even, "profit_flat": profit_flat,
            "hit_over": hit_over, "is_push": bool(push),
            "model_side": model_side, "model_side_prob": side_prob, "model_side_won": model_side_won,
            "edge_prob": abs(p_over - p_under) / 2.0 if p_over is not None and p_under is not None else (abs(side_prob - 0.5) if side_prob is not None else None),
            "model_closer_than_line": closer,
            "features": features, "feature_hash": rec.get("feature_hash"),
            "is_home": is_home, "is_favorite": fav,
            "home_team": home_team, "away_team": away_team,
        }
        for k, v in features.items():
            col = k if k not in row else f"feat_{k}"
            row[col] = v
        rows.append(row)
    result = pd.DataFrame(rows)
    result.attrs["ungradeable_excluded"] = int(excluded)
    result.attrs["n_total"] = int(len(rows) + excluded)
    return result


# ---------------------------------------------------------------------------
# summarization
# ---------------------------------------------------------------------------

def _clean_float(v):
    f = _finite(v)
    return None if f is None else float(f)


def _metrics(actual, pred):
    a = pd.to_numeric(pd.Series(actual), errors="coerce").to_numpy(dtype=float)
    p = pd.to_numeric(pd.Series(pred), errors="coerce").to_numpy(dtype=float)
    mask = np.isfinite(a) & np.isfinite(p)
    n = int(mask.sum())
    if n == 0:
        return {"n": 0, "mae": None, "bias": None, "rmse": None, "low_sample": True}
    err = a[mask] - p[mask]
    return {"n": n, "mae": float(np.mean(np.abs(err))), "bias": float(np.mean(err)),
            "rmse": float(np.sqrt(np.mean(err ** 2))), "low_sample": bool(n < MIN_CELL_N)}


def _record(results):
    s = pd.Series(results).dropna()
    wins = int((s == "win").sum()); losses = int((s == "loss").sum()); pushes = int((s == "push").sum())
    decided = wins + losses
    return {"wins": wins, "losses": losses, "pushes": pushes, "record": f"{wins}-{losses}-{pushes}",
            "n": int(decided + pushes), "decided": decided,
            "hit_rate": float(wins / decided) if decided else None,
            "low_sample": bool(decided < MIN_CELL_N), "break_even_110": BREAK_EVEN_110}


def _calibration(probs, outcomes, buckets=10):
    out = []
    probs = pd.Series(probs, dtype=float); outcomes = pd.Series(outcomes, dtype=float)
    for i in range(buckets):
        lo, hi = i / buckets, (i + 1) / buckets
        mask = (probs >= lo) & (probs < hi if i < buckets - 1 else probs <= hi)
        n = int(mask.sum())
        out.append({"bucket": f"{int(lo*100)}-{int(hi*100)}%",
                    "n": n,
                    "mean_predicted": float(probs[mask].mean()) if n else None,
                    "actual_rate": float(outcomes[mask].mean()) if n else None,
                    "low_sample": bool(n < MIN_CELL_N)})
    return out


def _spearman(x, y):
    x = pd.to_numeric(pd.Series(x), errors="coerce").to_numpy(dtype=float)
    y = pd.to_numeric(pd.Series(y), errors="coerce").to_numpy(dtype=float)
    mask = np.isfinite(x) & np.isfinite(y)
    n = int(mask.sum())
    if n < 3 or len(np.unique(x[mask])) < 2 or len(np.unique(y[mask])) < 2:
        return None, None, n
    try:
        from scipy.stats import spearmanr
        rho, p = spearmanr(x[mask], y[mask])
    except Exception:
        return None, None, n
    if not (math.isfinite(float(rho)) and math.isfinite(float(p))):
        return None, None, n
    return float(rho), float(p), n



def _bh_qvalues(pvals):
    """Benjamini-Hochberg q-values (same order as input)."""
    pvals = [float(x) for x in pvals]
    m = len(pvals)
    if m == 0:
        return []
    order = sorted(range(m), key=lambda i: pvals[i])
    q = [0.0] * m
    running = 1.0
    for rank in range(m, 0, -1):
        idx = order[rank - 1]
        val = pvals[idx] * m / rank
        running = min(running, val)
        q[idx] = min(1.0, running)
    return q


def _apply_bh(results, key_fn):
    """Add q_value/significant in place, BH within each key group."""
    groups = {}
    for i, r in enumerate(results):
        groups.setdefault(key_fn(r), []).append(i)
    for idxs in groups.values():
        qs = _bh_qvalues([results[i]["p_value"] for i in idxs])
        for j, i in enumerate(idxs):
            results[i]["q_value"] = qs[j]
            results[i]["significant"] = bool(qs[j] < 0.10 and results[i].get("n", 0) >= MIN_FACTOR_N)
    return results


def _pearson(x, y):
    x = pd.to_numeric(pd.Series(x), errors="coerce").to_numpy(dtype=float)
    y = pd.to_numeric(pd.Series(y), errors="coerce").to_numpy(dtype=float)
    mask = np.isfinite(x) & np.isfinite(y)
    n = int(mask.sum())
    if n < 3 or len(np.unique(x[mask])) < 2 or len(np.unique(y[mask])) < 2:
        return None, None, n
    xm = x[mask] - x[mask].mean(); ym = y[mask] - y[mask].mean()
    denom = float(np.sqrt((xm ** 2).sum() * (ym ** 2).sum()))
    if denom == 0:
        return None, None, n
    r = float((xm * ym).sum() / denom)
    r = max(-1.0, min(1.0, r))
    try:
        from scipy.stats import t as _t
        if n <= 2:
            return r, None, n
        tstat = r * math.sqrt((n - 2) / max(1 - r * r, 1e-15))
        pv = float(2 * _t.sf(abs(tstat), n - 2)) if abs(r) < 1 else 0.0
    except Exception:
        pv = None
    return r, pv, n


def _prop_residual_factor(sub):
    """Rank-vs-probability-residual factor analysis for one prop type."""
    if sub is None or sub.empty:
        return []
    work = sub.copy()
    if "hit_over" not in work.columns or "p_over" not in work.columns:
        return []
    hit = pd.to_numeric(work["hit_over"], errors="coerce")
    p_over = pd.to_numeric(work["p_over"], errors="coerce")
    mask = hit.notna() & p_over.notna()
    work = work.loc[mask].reset_index(drop=True)
    if len(work) < MIN_FACTOR_N:
        return []
    resid = (pd.to_numeric(work["hit_over"], errors="coerce") - pd.to_numeric(work["p_over"], errors="coerce")).to_numpy(dtype=float)
    work["_resid"] = resid
    dict_features = set()
    if "features" in work.columns:
        for f in work["features"]:
            if isinstance(f, dict):
                dict_features.update(f.keys())
    exclude = {"game_id", "season", "week", "actual", "actual_raw", "proj_mean", "proj_median", "proj_std",
               "p_over", "p_under", "p_push", "line", "hit_over", "model_side_won", "edge_prob",
               "model_side_prob", "over_price", "under_price", "chosen_price", "decimal_odds",
               "break_even", "profit_flat", "error", "is_home", "is_favorite"}
    candidates = []
    for c in dict_features:
        if c in work.columns:
            candidates.append(c)
        else:
            candidates.append(c)
    results = []
    for col in sorted(candidates):
        if col in exclude:
            continue
        if col in work.columns:
            series = pd.to_numeric(work[col], errors="coerce")
        else:
            series = pd.Series([(_finite((f or {}).get(col)) if isinstance(f, dict) else None) for f in work["features"]], dtype=float)
        if int(series.notna().sum()) < MIN_FACTOR_N or series.nunique(dropna=True) < 2:
            continue
        ranks = series.rank(method="average")
        corr, pv, n = _pearson(ranks, resid)
        if corr is None or pv is None:
            continue
        # quintile observed-minus-expected table
        quintiles = []
        try:
            bins = pd.qcut(series, 5, duplicates="drop")
        except Exception:
            bins = None
        if bins is not None:
            tmp = pd.DataFrame({"bin": bins, "r": resid, "p": pd.to_numeric(work["p_over"], errors="coerce").to_numpy(dtype=float), "x": series.to_numpy(dtype=float)})
            for lab, grp in tmp.groupby("bin", observed=True):
                var = float((grp["p"] * (1 - grp["p"])).sum())
                quintiles.append({
                    "quintile": str(lab), "n": int(len(grp)),
                    "x_min": float(grp["x"].min()), "x_max": float(grp["x"].max()),
                    "sum_residual": float(grp["r"].sum()),
                    "mean_residual": float(grp["r"].mean()) if len(grp) else None,
                    "z": float(grp["r"].sum() / math.sqrt(var)) if var > 0 else None,
                })
        results.append({"feature": col, "group": None, "method": "rank_pearson_on_probability_residual",
                        "rho": corr, "corr": corr, "p_value": pv, "n": n,
                        "quintiles": quintiles, "low_sample": bool(n < MIN_FACTOR_N)})
    results.sort(key=lambda r: -abs(r["corr"]))
    return results


def _factor_analysis(df, error_col, group_col=None):
    """Spearman(feature, signed error) for every numeric feature column."""
    if df is None or df.empty or error_col not in df.columns:
        return []
    groups = [None]
    if group_col and group_col in df.columns:
        groups = list(pd.Series(df[group_col]).dropna().unique())
    features = []
    # feature columns: numeric columns excluding known non-feature fields
    exclude = {"game_id", "season", "week", "pred_margin", "pred_total", "pred_home_prob",
                 "actual_margin", "actual_total", "margin_error", "total_error", "error",
                 "market_spread", "market_total", "market_home_prob", "market_margin",
                 "market_margin_error", "market_total_error", "actual", "proj_mean", "proj_median",
                 "proj_std", "p_over", "p_under", "p_push", "line", "home_win", "hit_over",
                 "model_side_won", "edge_prob", "model_side_prob", "is_home", "is_favorite",
                 "div_game", "wind", "temp", "home_rest", "away_rest", "signal_a_home_prob",
                 "signal_b_home_prob", "consensus_home_prob"}
    # Prefer features dict keys, fall back to numeric columns present in features dicts
    dict_features = set()
    if "features" in df.columns:
        for f in df["features"]:
            if isinstance(f, dict):
                dict_features.update(f.keys())
    candidates = [c for c in df.columns if c not in exclude and not str(c).startswith("feat_feat")]
    if dict_features:
        candidates = [c for c in candidates if c in dict_features or c in {f"feat_{k}" if k in df.columns else k for k in dict_features}]
        if not candidates:
            candidates = list(dict_features)
    results = []
    for grp in groups:
        sub = df if grp is None else df[df[group_col] == grp]
        for col in candidates:
            if col in ("features", "features_json"):
                continue
            rho, p, n = _spearman(sub[col] if col in sub else [], sub[error_col] if error_col in sub else [])
            if rho is None or n < MIN_FACTOR_N:
                # still need to report? Spec: report top factors passing thresholds; low-sample flagged metrics elsewhere.
                continue
            results.append({"feature": col, "group": (None if grp is None else str(grp)),
                            "error": error_col, "rho": rho, "p_value": p, "n": n,
                            "low_sample": bool(n < MIN_FACTOR_N)})
    _apply_bh(results, lambda r: r.get("group"))
    results.sort(key=lambda r: -abs(r["rho"]))
    return results


def _plain_factor(f):
    feat = f["feature"].replace("_", " ")
    direction = "ABOVE" if f["rho"] > 0 else "BELOW"
    verb = "under-rates" if f["rho"] > 0 else "over-rates"
    # error = actual - predicted; rho>0: high feature -> actual above prediction -> model under-rates
    grp = f" ({f['group']})" if f.get("group") else ""
    target = {"margin_error": "actual margin", "total_error": "actual total", "error": "actual"}.get(f["error"], f["error"])
    qtxt = f", q={f['q_value']:.3g}" if f.get("q_value") is not None else ""
    return (f"When {feat} is high{grp}, {target} tends to be {direction} prediction "
            f"(rho={f['rho']:.2f}, p={f['p_value']:.3g}{qtxt}, n={f['n']}; model {verb} it).")


def _plain_prop_factor(f, prop_type):
    feat = str(f["feature"]).replace("_", " ")
    direction = "MORE" if f["corr"] > 0 else "LESS"
    qtxt = f", q={f['q_value']:.3g}" if f.get("q_value") is not None else ""
    return (f"When {feat} is high ({prop_type}), the over hits {direction} often than the model expects "
            f"(rank corr={f['corr']:+.2f}, p={f['p_value']:.3g}{qtxt}, n={f['n']}).")


def _segments(df, keys_fn, error_col):
    out = {}
    if df is None or df.empty:
        return out
    labels = keys_fn(df)
    tmp = df.copy(); tmp["_seg"] = labels
    for label, grp in tmp.groupby("_seg", dropna=False):
        if label is None or (isinstance(label, float) and math.isnan(label)):
            continue
        err = pd.to_numeric(grp[error_col], errors="coerce") if error_col in grp else pd.Series(dtype=float)
        n = int(err.notna().sum())
        out[str(label)] = {
            "n": n,
            "mean_signed_error": float(err.mean()) if n else None,
            "mae": float(err.abs().mean()) if n else None,
            "bias": float(err.mean()) if n else None,
            "low_sample": bool(n < MIN_CELL_N),
        }
    return out


def _week_bucket(row):
    try:
        w = int(float(row.get("week")))
    except (TypeError, ValueError):
        return None
    gt = str(row.get("game_type") or "").upper()
    if w >= 19 or any(k in gt for k in ("WILD", "DIV", "CONF", "SUPER", "POST", "PLAYOFF")):
        return "playoffs"
    if w <= 6:
        return "week_1_6"
    if w <= 12:
        return "week_7_12"
    if w <= 18:
        return "week_13_18"
    return "playoffs"


def _feature_typical_stats(records):
    """Per-feature median and scale (IQR, falling back to std) across records."""
    values = {}
    for rec in records or []:
        feats = rec.get("features") if isinstance(rec, dict) else None
        if not isinstance(feats, dict):
            continue
        for name, val in feats.items():
            f = _finite(val)
            if f is not None:
                values.setdefault(str(name), []).append(float(f))
    stats = {}
    for name, vals in values.items():
        arr = np.asarray(vals, dtype=float)
        if arr.size == 0:
            continue
        median = float(np.median(arr))
        q75, q25 = np.percentile(arr, [75, 25]) if arr.size else (median, median)
        scale = float(q75 - q25)
        if not (scale > 0):
            scale = float(np.std(arr)) if arr.size > 1 else 0.0
        n_distinct = int(np.unique(arr[:5000]).size) if arr.size else 0
        stats[name] = {"median": median, "scale": scale, "n_distinct": n_distinct}
    return stats


MIN_TYPICAL_GROUP_N = 30


def _grouped_typical_stats(frame, rec, cache):
    """Typical stats for ``rec``'s (prop_type, position) group.

    Falls back to the prop type, then to all rows, when a group has fewer
    than MIN_TYPICAL_GROUP_N rows, so a WR's feature is never compared with
    a median dominated by other positions or prop types.
    """
    candidates = []
    if "prop_type" in frame.columns and "position" in frame.columns:
        candidates.append(("type_pos", (rec.get("prop_type"), rec.get("position"))))
    if "prop_type" in frame.columns:
        candidates.append(("type", (rec.get("prop_type"),)))
    candidates.append(("all", ()))
    for level, key in candidates:
        ck = (level, key)
        if ck not in cache:
            if level == "type_pos":
                sub = frame.loc[(frame["prop_type"] == key[0]) & (frame["position"] == key[1])]
            elif level == "type":
                sub = frame.loc[frame["prop_type"] == key[0]]
            else:
                sub = frame
            cache[ck] = _feature_typical_stats(sub.to_dict(orient="records")) \
                if len(sub) >= MIN_TYPICAL_GROUP_N or level == "all" else None
        if cache[ck]:
            return cache[ck]
    return {}


def _notable_features(features, stats, limit=12):
    """Features most differing from typical, ranked by |value-median|/scale."""
    if not isinstance(features, dict) or not stats:
        return []
    ranked = []
    for name, val in features.items():
        f = _finite(val)
        st = stats.get(str(name))
        if f is None or st is None:
            continue
        # Binary/one-hot flags (is_wr, is_home...) say nothing as "notable".
        if st.get("n_distinct") is not None and st["n_distinct"] < 3:
            continue
        scale = st.get("scale") or 0.0
        score = abs(float(f) - st["median"]) / scale if scale > 0 else 0.0
        ranked.append({"feature": str(name), "value": _clean_float(f),
                       "typical": _clean_float(st["median"]), "score": _clean_float(score)})
    ranked.sort(key=lambda r: (-(r["score"] or 0.0), r["feature"]))
    return ranked[:limit]


def _sanitize_for_json(value):
    """Recursively convert non-finite floats (and numpy scalars) to strict JSON types."""
    if isinstance(value, dict):
        return {str(k): _sanitize_for_json(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_sanitize_for_json(v) for v in value]
    if isinstance(value, bool):
        return value
    if isinstance(value, (float, np.floating)):
        f = float(value)
        return f if math.isfinite(f) else None
    if isinstance(value, (int, np.integer)):
        return int(value)
    if isinstance(value, np.bool_):
        return bool(value)
    return value


def summarize_accuracy(graded_team=None, graded_props=None):
    """JSON-serializable accuracy summary from graded DataFrames."""
    team_df = graded_team if isinstance(graded_team, pd.DataFrame) else pd.DataFrame()
    prop_df = graded_props if isinstance(graded_props, pd.DataFrame) else pd.DataFrame()
    summary = {"n_team_games": 0, "n_prop_predictions": 0, "n_prop_ungradeable": 0,
               "team": {}, "props": {}, "biggest_misses": {"team": [], "props": []},
               "factor_analysis": {"team": [], "props": []}, "segments": {"team": {}, "props": {}}}

    # ---- Team ----
    if not team_df.empty:
        t = team_df
        margin = _metrics(t.get("actual_margin"), t.get("pred_margin"))
        total = _metrics(t.get("actual_total"), t.get("pred_total"))
        # market errors: actual vs market implied
        mkt_margin_pred = t.get("market_margin") if "market_margin" in t else None
        mkt_margin = _metrics(t.get("actual_margin"), mkt_margin_pred)
        mkt_total = _metrics(t.get("actual_total"), t.get("market_total"))
        closer_m = t.get("model_closer_than_market")
        closer_t = t.get("model_closer_than_market_total") if "model_closer_than_market_total" in t else None

        def _closer_rate(s):
            if s is None:
                return None, 0
            vals = pd.Series(s).dropna()
            return (float(vals.mean()) if len(vals) else None), int(len(vals))

        cm_rate, cm_n = _closer_rate(closer_m)
        ct_rate, ct_n = _closer_rate(closer_t)
        probs = pd.to_numeric(t.get("pred_home_prob"), errors="coerce")
        outcomes = pd.to_numeric(t.get("home_win"), errors="coerce") if "home_win" in t else pd.Series(dtype=float)
        mask = probs.notna() & outcomes.notna()
        p_clip = probs[mask].clip(1e-6, 1 - 1e-6); y = outcomes[mask]
        brier = float(np.mean((p_clip - y) ** 2)) if mask.sum() else None
        log_loss = float(-np.mean(y * np.log(p_clip) + (1 - y) * np.log(1 - p_clip))) if mask.sum() else None
        acc = float(np.mean((p_clip >= 0.5) == (y >= 0.5))) if mask.sum() else None

        ats_overall = _record(t["ats_result"]) if "ats_result" in t else _record([])
        ou_overall = _record(t["ou_result"]) if "ou_result" in t else _record([])

        def _disagree_ats(thr):
            if "pred_margin" not in t or "market_margin" not in t:
                return _record([])
            diff = (pd.to_numeric(t["pred_margin"], errors="coerce") - pd.to_numeric(t["market_margin"], errors="coerce")).abs()
            return _record(t.loc[diff >= thr, "ats_result"]) if "ats_result" in t else _record([])

        def _disagree_ou(thr):
            if "pred_total" not in t or "market_total" not in t:
                return _record([])
            diff = (pd.to_numeric(t["pred_total"], errors="coerce") - pd.to_numeric(t["market_total"], errors="coerce")).abs()
            return _record(t.loc[diff >= thr, "ou_result"]) if "ou_result" in t else _record([])

        team_summary = {
            "n": int(len(t)),
            "margin": {**margin, "low_sample": bool(margin["n"] < MIN_CELL_N)},
            "total": {**total, "low_sample": bool(total["n"] < MIN_CELL_N)},
            "market_margin": mkt_margin, "market_total": mkt_total,
            "market_margin_mae": mkt_margin["mae"], "market_total_mae": mkt_total["mae"],
            "model_closer_than_market_rate": cm_rate, "model_closer_than_market_n": cm_n,
            "model_closer_than_market_total_rate": ct_rate, "model_closer_than_market_total_n": ct_n,
            "home_win": {"n": int(mask.sum()), "brier": brier, "log_loss": log_loss, "accuracy": acc,
                         "low_sample": bool(int(mask.sum()) < MIN_CELL_N)},
            "calibration": _calibration(probs[mask] if mask.sum() else probs, y if mask.sum() else outcomes),
            "ats": {"overall": ats_overall,
                    "by_disagreement": {str(thr): _disagree_ats(thr) for thr in (1.5, 3.0, 5.0)}},
            "ou": {"overall": ou_overall,
                   "by_disagreement": {str(thr): _disagree_ou(thr) for thr in (2.0, 4.0, 6.0)}},
            "ats_break_even_110": BREAK_EVEN_110,
        }
        summary["team"] = team_summary
        summary["n_team_games"] = int(len(t))

        # biggest misses
        if "margin_error" in t:
            top = t.reindex(pd.to_numeric(t["margin_error"], errors="coerce").abs().sort_values(ascending=False).index).head(10)
            _team_stats = _feature_typical_stats(t.to_dict(orient="records"))
            for rec in top.to_dict(orient="records"):
                _feats = {k: _clean_float(v) if _finite(v) is not None else v for k, v in (rec.get("features") or {}).items()}
                summary["biggest_misses"]["team"].append({
                    "game_id": rec.get("game_id"), "home_team": rec.get("home_team"), "away_team": rec.get("away_team"),
                    "season": _clean_float(rec.get("season")), "week": _clean_float(rec.get("week")),
                    "pred_margin": _clean_float(rec.get("pred_margin")), "actual_margin": _clean_float(rec.get("actual_margin")),
                    "margin_error": _clean_float(rec.get("margin_error")),
                    "pred_total": _clean_float(rec.get("pred_total")), "actual_total": _clean_float(rec.get("actual_total")),
                    "market_spread": _clean_float(rec.get("market_spread")), "market_total": _clean_float(rec.get("market_total")),
                    "features": _feats,
                    "notable_features": _notable_features(_feats, _team_stats),
                })

        # factor analysis
        team_factors = []
        for err_col in ("margin_error", "total_error"):
            facs = _factor_analysis(t, err_col)
            for f in facs:
                f2 = dict(f); f2["interpretation"] = _plain_factor(f2)
                team_factors.append(f2)
        summary["factor_analysis"]["team"] = team_factors
        _tf_pools = {}
        for _f in team_factors:
            _tf_pools.setdefault(str(_f.get("error")), {"factors_tested": 0, "significant": 0})
            _tf_pools[str(_f.get("error"))]["factors_tested"] += 1
            if _f.get("significant"):
                _tf_pools[str(_f.get("error"))]["significant"] += 1
        summary["factor_analysis_team_meta"] = _tf_pools
        team_summary["ats_no_pick_n"] = int(t["ats_no_pick"].sum()) if "ats_no_pick" in t else 0
        team_summary["ou_no_pick_n"] = int(t["ou_no_pick"].sum()) if "ou_no_pick" in t else 0

        # segments
        def _seg_keys(df):
            # combined multi-segment dict handled separately below
            return None
        segs = {}
        if "market_spread" in t:
            segs["home_favorite"] = _segments(t, lambda d: np.where(pd.to_numeric(d["market_spread"], errors="coerce") < 0, "home_favorite",
                                                                    np.where(pd.to_numeric(d["market_spread"], errors="coerce") > 0, "home_underdog", "pickem")), "margin_error")
        if "div_game" in t:
            segs["divisional"] = _segments(t, lambda d: np.where(pd.to_numeric(d["div_game"], errors="coerce") == 1, "divisional", "non_divisional"), "margin_error")
        if "roof" in t:
            def _roof(d):
                vals = []
                for v in d["roof"]:
                    s = str(v or "").strip().lower()
                    vals.append("dome" if s in ("dome", "closed") else ("outdoor" if s in ("outdoors", "open", "outdoor") else None))
                return vals
            segs["roof"] = _segments(t, _roof, "margin_error")
        if "wind" in t:
            segs["wind"] = _segments(t, lambda d: np.where(pd.to_numeric(d["wind"], errors="coerce") >= 15, "wind_ge_15", "wind_lt_15"), "margin_error")
        if "home_rest" in t and "away_rest" in t:
            def _rest(d):
                diff = pd.to_numeric(d["home_rest"], errors="coerce") - pd.to_numeric(d["away_rest"], errors="coerce")
                return np.where(diff >= 2, "home_rest_adv_ge2", np.where(diff <= -2, "away_rest_adv_ge2", "rest_even"))
            segs["rest_difference"] = _segments(t, _rest, "margin_error")
        segs["week_bucket"] = _segments(t, lambda d: [_week_bucket(r) for r in d.to_dict(orient="records")], "margin_error")
        summary["segments"]["team"] = segs
    else:
        summary["team"] = {"n": 0, "margin": {"n": 0, "mae": None, "bias": None, "rmse": None, "low_sample": True},
                           "total": {"n": 0, "mae": None, "bias": None, "rmse": None, "low_sample": True}}

    # ---- Props ----
    ungradeable = 0
    if isinstance(prop_df, pd.DataFrame):
        ungradeable = int(prop_df.attrs.get("ungradeable_excluded", 0) or 0)
    summary["n_prop_ungradeable"] = ungradeable
    if not prop_df.empty:
        p = prop_df
        summary["n_prop_predictions"] = int(len(p))

        def _profitability(sub):
            if "has_real_price" in sub:
                m = sub["has_real_price"].astype(bool)
            else:
                m = pd.Series(False, index=sub.index)
            if "over_only" in sub:
                m = m & ~sub["over_only"].astype(bool)
            didx = sub.index[m & pd.to_numeric(sub.get("model_side_won"), errors="coerce").notna()] if "model_side_won" in sub else sub.index[m]
            won = pd.to_numeric(sub.loc[didx, "model_side_won"], errors="coerce") if "model_side_won" in sub else pd.Series(dtype=float)
            be = pd.to_numeric(sub.loc[didx, "break_even"], errors="coerce") if "break_even" in sub else pd.Series(dtype=float)
            profit = pd.to_numeric(sub.loc[didx, "profit_flat"], errors="coerce") if "profit_flat" in sub else pd.Series(dtype=float)
            n = int(len(didx))
            hit = float(won.mean()) if n else None
            mbe = float(be.mean()) if be.notna().any() else None
            return {"n": n, "hit_rate": hit, "mean_break_even": mbe,
                    "hit_minus_break_even": (hit - mbe) if (hit is not None and mbe is not None) else None,
                    "roi_flat": float(profit.mean()) if profit.notna().any() else None,
                    "low_sample": bool(n < MIN_CELL_N)}

        def _prop_block(sub, pooled=False):
            binary_mask = sub["is_binary_td"].astype(bool) if "is_binary_td" in sub.columns else pd.Series(False, index=sub.index)
            nonbin = sub.loc[~binary_mask] if binary_mask.any() else sub
            err = pd.to_numeric(nonbin.get("error"), errors="coerce") if "error" in nonbin else pd.Series(dtype=float)
            n_err = int(err.notna().sum())
            block = {
                "n": int(len(sub)),
                "mae": None if pooled else (float(err.abs().mean()) if n_err else None),
                "bias": None if pooled else (float(err.mean()) if n_err else None),
                "rmse": None if pooled else (float(np.sqrt(np.mean(err.dropna() ** 2))) if n_err else None),
                "low_sample": bool(int(len(sub)) < MIN_CELL_N),
                "label": "Per-row break-even from real prices; estimated/synthetic rows excluded",
                "model_closer_than_line_rate": (float(pd.Series(sub.get("model_closer_than_line")).dropna().mean())
                                                 if "model_closer_than_line" in sub and pd.Series(sub.get("model_closer_than_line")).dropna().size else None),
                "ungradeable_excluded": ungradeable,
            }
            if binary_mask.any():
                bsub = sub.loc[binary_mask]
                hit = pd.to_numeric(bsub.get("hit_over"), errors="coerce") if "hit_over" in bsub else pd.Series(dtype=float)
                po = pd.to_numeric(bsub.get("p_over"), errors="coerce") if "p_over" in bsub else pd.Series(dtype=float)
                mm = hit.notna() & po.notna()
                pc = po[mm].clip(1e-6, 1-1e-6); yv = hit[mm]
                block["anytime_td"] = {
                    "n": int(mm.sum()), "scored_td_rate": float(yv.mean()) if mm.sum() else None,
                    "mean_p_over": float(po[mm].mean()) if mm.sum() else None,
                    "brier": float(np.mean((pc - yv) ** 2)) if mm.sum() else None,
                    "log_loss": float(-np.mean(yv*np.log(pc)+(1-yv)*np.log(1-pc))) if mm.sum() else None,
                    "low_sample": bool(int(mm.sum()) < MIN_CELL_N),
                }
            block["profitability"] = _profitability(sub)
            by_thr = {}
            if "model_side_prob" in sub:
                sp_all = pd.to_numeric(sub["model_side_prob"], errors="coerce")
                for thr in (0.55, 0.60, 0.65):
                    by_thr[str(thr)] = _profitability(sub.loc[sp_all >= thr])
            block["profitability_by_threshold"] = by_thr
            # Back-compat keys pointing at profitability (real prices only)
            block["model_side_hit_rate"] = block["profitability"]["hit_rate"]
            block["model_side_n"] = block["profitability"]["n"]
            block["model_side_by_threshold"] = by_thr
            # Direction vs line: estimated/missing/synthetic, non-over-only, real-price rows excluded
            if "model_side_won" in sub:
                won_all = pd.to_numeric(sub["model_side_won"], errors="coerce")
                real_m = sub["has_real_price"].astype(bool) if "has_real_price" in sub.columns else pd.Series(False, index=sub.index)
                oo_m = sub["over_only"].astype(bool) if "over_only" in sub.columns else pd.Series(False, index=sub.index)
                # Synthetic backtest reference lines are per-type constants:
                # a hit rate against them mostly reflects the base rate.
                syn_m = (sub["line_kind"].astype(str) == "synthetic") if "line_kind" in sub.columns else pd.Series(False, index=sub.index)
                dm = won_all.notna() & ~real_m & ~oo_m & ~syn_m
                block["direction_vs_line"] = {
                    "label": "Direction vs the line (informational, no real prices; not a profitability measure)",
                    "n": int(dm.sum()),
                    "hit_rate": float(won_all[dm].mean()) if dm.sum() else None,
                    "low_sample": bool(int(dm.sum()) < MIN_CELL_N),
                }
            else:
                block["direction_vs_line"] = {"label": "Direction vs the line (informational, no real prices; not a profitability measure)", "n": 0, "hit_rate": None, "low_sample": True}
            if "p_over" in sub and "hit_over" in sub:
                m = pd.to_numeric(sub["hit_over"], errors="coerce").notna() & pd.to_numeric(sub["p_over"], errors="coerce").notna()
                block["calibration_p_over"] = _calibration(pd.to_numeric(sub.loc[m, "p_over"], errors="coerce"),
                                                           pd.to_numeric(sub.loc[m, "hit_over"], errors="coerce")) if m.sum() else []
                pc = pd.to_numeric(sub.loc[m, "p_over"], errors="coerce").clip(1e-6, 1-1e-6); yv = pd.to_numeric(sub.loc[m, "hit_over"], errors="coerce")
                block["brier_p_over"] = float(np.mean((pc-yv)**2)) if m.sum() else None
                block["log_loss_p_over"] = float(-np.mean(yv*np.log(pc)+(1-yv)*np.log(1-pc))) if m.sum() else None
            return block

        summary["props"] = {
            "overall": _prop_block(p, pooled=True),
            "by_type": {str(k): _prop_block(g) for k, g in p.groupby("prop_type", dropna=False)} if "prop_type" in p else {},
            "by_position": {str(k): _prop_block(g) for k, g in p.groupby("position", dropna=False)} if "position" in p else {},
            "break_even_110": BREAK_EVEN_110, "break_even_115": BREAK_EVEN_115,
            "ungradeable_excluded": ungradeable,
        }

        if "error" in p:
            p_miss = p.loc[~p["is_binary_td"].astype(bool)] if "is_binary_td" in p.columns else p
            def _z(rec):
                e = _finite(rec.get("error")); s = _finite(rec.get("proj_std"))
                return abs(e / s) if e is not None and s else (abs(e) if e is not None else -1)
            ranked = sorted(p_miss.to_dict(orient="records"), key=lambda r: -_z(r))[:10]
            _prop_stats_cache = {}
            for rec in ranked:
                _prop_stats = _grouped_typical_stats(p, rec, _prop_stats_cache)
                _feats = {k: _clean_float(v) if _finite(v) is not None else v for k, v in (rec.get("features") or {}).items()}
                summary["biggest_misses"]["props"].append({
                    "game_id": rec.get("game_id"), "player_id": rec.get("player_id"), "player_name": rec.get("player_name"),
                    "prop_type": rec.get("prop_type"), "position": rec.get("position"),
                    "line": _clean_float(rec.get("line")), "proj_mean": _clean_float(rec.get("proj_mean")),
                    "proj_std": _clean_float(rec.get("proj_std")), "actual": _clean_float(rec.get("actual")),
                    "error": _clean_float(rec.get("error")),
                    "z": _clean_float(_z(rec)),
                    "features": _feats,
                    "notable_features": _notable_features(_feats, _prop_stats),
                })

        prop_factors = []
        prop_factor_meta = {}
        if "prop_type" in p:
            for pt, grp in p.groupby("prop_type", dropna=False):
                facs = _prop_residual_factor(grp)
                _apply_bh(facs, lambda r: "all")
                prop_factor_meta[str(pt)] = {"factors_tested": int(len(facs)),
                                             "significant": int(sum(1 for f in facs if f.get("significant")))}
                for f in facs:
                    f2 = dict(f); f2["group"] = str(pt); f2["prop_type"] = str(pt)
                    f2["interpretation"] = _plain_prop_factor(f2, str(pt))
                    prop_factors.append(f2)
        summary["factor_analysis"]["props"] = prop_factors
        summary["factor_analysis_props_meta"] = prop_factor_meta

        psegs = {}
        if "position" in p:
            psegs["position"] = _segments(p, lambda d: list(d["position"]), "error")
        if "is_home" in p:
            psegs["home_away"] = _segments(p, lambda d: np.where(pd.to_numeric(d["is_home"], errors="coerce") == 1, "home", np.where(pd.to_numeric(d["is_home"], errors="coerce") == 0, "away", None)), "error")
        if "is_favorite" in p:
            psegs["favorite"] = _segments(p, lambda d: np.where(pd.to_numeric(d["is_favorite"], errors="coerce") == 1, "favorite", np.where(pd.to_numeric(d["is_favorite"], errors="coerce") == 0, "underdog", None)), "error")
        summary["segments"]["props"] = psegs
    else:
        summary["props"] = {"overall": {"n": 0, "mae": None, "bias": None, "low_sample": True},
                            "by_type": {}, "by_position": {}, "ungradeable_excluded": ungradeable}
    return summary


def render_accuracy_markdown(summary):
    """Readable markdown report card from :func:`summarize_accuracy` output."""
    summary = summary or {}
    if not summary.get("n_team_games") and not summary.get("n_prop_predictions"):
        return "# NFL Prediction Accuracy\n\nno graded predictions yet\n"
    lines = ["# NFL Prediction Accuracy", ""]
    lines.append("Note: backtest market lines are CLOSING lines (and signal B saw closing lines in backtest), while live lines are the snapshot lines.")
    lines.append("")
    team = summary.get("team") or {}
    if team.get("n"):
        lines.append("## Team predictions")
        lines.append("")
        lines.append(f"- Games graded: {team.get('n')}")
        for label, key in (("Margin", "margin"), ("Total", "total")):
            m = team.get(key) or {}
            flag = " (low sample)" if m.get("low_sample") else ""
            lines.append(f"- {label}: MAE {_fmt(m.get('mae'))}, bias {_fmt(m.get('bias'), signed=True)}, RMSE {_fmt(m.get('rmse'))}, n={m.get('n')}{flag}")
        lines.append(f"- Market margin MAE: {_fmt(team.get('market_margin_mae'))} · Market total MAE: {_fmt(team.get('market_total_mae'))}")
        lines.append(f"- Model closer than market (margin): {_fmt_pct(team.get('model_closer_than_market_rate'))} (n={team.get('model_closer_than_market_n')})")
        hw = team.get("home_win") or {}
        lines.append(f"- Home win: Brier {_fmt(hw.get('brier'), 4)}, log loss {_fmt(hw.get('log_loss'), 4)}, accuracy {_fmt_pct(hw.get('accuracy'))} (n={hw.get('n')})")
        ats = (team.get("ats") or {}).get("overall") or {}
        ou = (team.get("ou") or {}).get("overall") or {}
        lines.append(f"- ATS: {ats.get('record')} ({_fmt_pct(ats.get('hit_rate'))}; break-even 52.4% at -110); no-pick (model = market): {team.get('ats_no_pick_n', 0)}")
        lines.append(f"- O/U: {ou.get('record')} ({_fmt_pct(ou.get('hit_rate'))}; break-even 52.4% at -110); no-pick (model = market): {team.get('ou_no_pick_n', 0)}")
        for label, key in (("ATS by disagreement", "ats"), ("O/U by disagreement", "ou")):
            by = ((team.get(key) or {}).get("by_disagreement") or {})
            if by:
                lines.append(f"- {label}: " + "; ".join(f">={k} pts {_fmt_pct(v.get('hit_rate'))} ({v.get('record')})" for k, v in by.items()))
        cal = team.get("calibration") or []
        if cal:
            lines.append("")
            lines.append("### Home-win calibration")
            lines.append("")
            lines.append("| Bucket | n | Mean predicted | Actual rate |")
            lines.append("| --- | ---: | ---: | ---: |")
            for c in cal:
                fl = " (low sample)" if c.get("low_sample") else ""
                lines.append(f"| {c.get('bucket')} | {c.get('n')}{fl} | {_fmt_pct(c.get('mean_predicted'))} | {_fmt_pct(c.get('actual_rate'))} |")
            lines.append("")
    props = summary.get("props") or {}
    overall = props.get("overall") or {}
    if summary.get("n_prop_predictions"):
        lines.append("## Player prop predictions")
        lines.append("")
        lines.append(f"- Predictions graded: {overall.get('n')}; ungradeable excluded: {summary.get('n_prop_ungradeable', props.get('ungradeable_excluded', 0))}")
        lines.append("- Note: prop backtest rows only include players who played (slightly flatters MAE vs live).")
        prof = overall.get("profitability") or {}
        lines.append(f"- Profitability (REAL prices only, per-row break-even): hit {_fmt_pct(prof.get('hit_rate'))}, mean break-even {_fmt_pct(prof.get('mean_break_even'))}, hit-break-even {_fmt(prof.get('hit_minus_break_even'), signed=True)}, flat-stake ROI {_fmt(prof.get('roi_flat'), signed=True)} (n={prof.get('n')})" + (" (low sample)" if prof.get("low_sample") else ""))
        by_thr_p = overall.get("profitability_by_threshold") or {}
        if by_thr_p:
            lines.append("- Profitability by prob threshold: " + "; ".join(f">={k} hit {_fmt_pct(v.get('hit_rate'))} BE {_fmt_pct(v.get('mean_break_even'))} ROI {_fmt(v.get('roi_flat'), signed=True)} (n={v.get('n')})" for k, v in by_thr_p.items()))
        dv = overall.get("direction_vs_line") or {}
        lines.append(f"- Direction vs the line (informational, no real prices; not a profitability measure): hit {_fmt_pct(dv.get('hit_rate'))} (n={dv.get('n')})" + (" (low sample)" if dv.get("low_sample") else ""))
        lines.append(f"- Model closer than line (book lines only): {_fmt_pct(overall.get('model_closer_than_line_rate'))}")
        for section, label in (("by_type", "By prop type"), ("by_position", "By position")):
            blocks = props.get(section) or {}
            if blocks:
                lines.append("")
                lines.append(f"### {label}")
                lines.append("")
                lines.append("| Group | n | MAE | Bias | Profitability hit (real prices) | Mean BE | ROI | Direction hit (informational) |")
                lines.append("| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
                for name, b in blocks.items():
                    pr = b.get("profitability") or {}; dvb = b.get("direction_vs_line") or {}
                    ls = " (low sample)" if b.get("low_sample") else ""
                    mae = b.get("mae"); bias = b.get("bias")
                    extra = ""
                    if b.get("anytime_td"):
                        at = b["anytime_td"]
                        extra = f" Anytime TD calibration: scored rate {_fmt_pct(at.get('scored_td_rate'))} vs mean p_over {_fmt_pct(at.get('mean_p_over'))}, Brier {_fmt(at.get('brier'),4)}, log loss {_fmt(at.get('log_loss'),4)}."
                    lines.append(f"| {name} | {b.get('n')}{ls} | {_fmt(mae) if mae is not None else '—'} | {_fmt(bias, signed=True) if bias is not None else '—'} | {_fmt_pct(pr.get('hit_rate'))} | {_fmt_pct(pr.get('mean_break_even'))} | {_fmt(pr.get('roi_flat'), signed=True)} | {_fmt_pct(dvb.get('hit_rate'))} |{extra}")
                lines.append("")
        # calibration section for anytime / per type
        for name, b in (props.get("by_type") or {}).items():
            if b.get("anytime_td"):
                at = b["anytime_td"]
                lines.append(f"- Anytime TD calibration ({name}): Brier {_fmt(at.get('brier'),4)}, log loss {_fmt(at.get('log_loss'),4)}, scored {_fmt_pct(at.get('scored_td_rate'))} vs predicted {_fmt_pct(at.get('mean_p_over'))} (n={at.get('n')})")
    misses = summary.get("biggest_misses") or {}
    if misses.get("team"):
        lines.append("## Biggest team misses")
        lines.append("")
        lines.append("| Game | Predicted margin | Actual margin | Error |")
        lines.append("| --- | ---: | ---: | ---: |")
        for m in misses["team"]:
            matchup = f"{m.get('away_team')} @ {m.get('home_team')}" if m.get("home_team") else str(m.get("game_id"))
            lines.append(f"| {matchup} | {_fmt(m.get('pred_margin'))} | {_fmt(m.get('actual_margin'))} | {_fmt(m.get('margin_error'), signed=True)} |")
        lines.append("")
    if misses.get("props"):
        lines.append("## Biggest prop misses (|error|/std)")
        lines.append("")
        lines.append("| Player | Prop | Line | Proj | Actual | Error | z |")
        lines.append("| --- | --- | ---: | ---: | ---: | ---: | ---: |")
        for m in misses["props"]:
            lines.append(f"| {m.get('player_name') or m.get('player_id')} | {m.get('prop_type')} | {_fmt(m.get('line'))} | {_fmt(m.get('proj_mean'))} | {_fmt(m.get('actual'))} | {_fmt(m.get('error'), signed=True)} | {_fmt(m.get('z'))} |")
        lines.append("")
    factors = summary.get("factor_analysis") or {}
    sig_team = [f for f in (factors.get("team") or []) if f.get("significant")]
    sig_props = [f for f in (factors.get("props") or []) if f.get("significant")]
    team_meta = summary.get("factor_analysis_team_meta") or {}
    props_meta = summary.get("factor_analysis_props_meta") or {}
    lines.append("## Factor analysis (BH q<0.10, n>=100)")
    lines.append("")
    for err, meta in team_meta.items():
        lines.append(f"- Team {err}: {meta.get('factors_tested')} factors tested; rows from the same team/player are correlated, so treat these as leads to investigate, not proof.")
        if not meta.get("significant"):
            lines.append(f"- Team {err}: no factors survived BH correction.")
    for pt, meta in props_meta.items():
        lines.append(f"- Props {pt}: {meta.get('factors_tested')} factors tested; rows from the same team/player are correlated, so treat these as leads to investigate, not proof.")
        if not meta.get("significant"):
            lines.append(f"- Props {pt}: no factors survived BH correction.")
    if sig_team or sig_props:
        for f in sig_team[:20]:
            lines.append(f"- {f.get('interpretation')}")
        by_type = {}
        for f in sig_props:
            by_type.setdefault(str(f.get("prop_type") or f.get("group") or "?"), []).append(f)
        for pt, facs in by_type.items():
            facs = sorted(facs, key=lambda f: abs(f.get("rho") or f.get("corr") or 0.0), reverse=True)
            for f in facs[:5]:
                lines.append(f"- {pt}: {f.get('interpretation')}")
            if len(facs) > 5:
                lines.append(f"- {pt}: … and {len(facs) - 5} more (see --json)")
    elif not team_meta and not props_meta:
        lines.append("- No factors survived BH correction (q<0.10, n>=100).")
    lines.append("")
    segs = summary.get("segments") or {}
    if segs.get("team"):
        lines.append("## Team residual segments")
        lines.append("")
        for name, blocks in segs["team"].items():
            lines.append(f"- {name}: " + "; ".join(f"{k} bias {_fmt(v.get('mean_signed_error'), signed=True)} MAE {_fmt(v.get('mae'))} (n={v.get('n')})" + (" (low sample)" if v.get("low_sample") else "") for k, v in blocks.items()))
        lines.append("")
    if segs.get("props"):
        lines.append("## Prop residual segments")
        lines.append("")
        for name, blocks in segs["props"].items():
            lines.append(f"- {name}: " + "; ".join(f"{k} bias {_fmt(v.get('mean_signed_error'), signed=True)} MAE {_fmt(v.get('mae'))} (n={v.get('n')})" + (" (low sample)" if v.get("low_sample") else "") for k, v in blocks.items()))
        lines.append("")
    return "\n".join(lines).rstrip() + "\n"


def _fmt(v, digits=2, signed=False):
    f = _finite(v)
    if f is None:
        return "—"
    return f"{f:+.{digits}f}" if signed else f"{f:.{digits}f}"


def _fmt_pct(v):
    f = _finite(v)
    return f"{f:.1%}" if f is not None else "—"


# ---------------------------------------------------------------------------
# Backfill from walk-forward backtests (writes; temp DBs in tests only unless
# the maintainer runs --backfill deliberately)
# ---------------------------------------------------------------------------

def _serialize_features(d):
    # Features are stored deduped by hash in database.py; rows carry the dict.
    return d or {}


def _backfill_team_rows(db_path, seasons=None):
    """Walk-forward team rows (source='backtest') reusing backtest machinery."""
    rows = []
    from model.nfl.backtest import _consensus_prob, _consensus_point, ODDS_COLUMNS
    from model.nfl.config import NFL_TRAINING_START_SEASON
    from model.nfl.feature_store import build_nfl_training_dataset
    from model.nfl.market_model import NFLSignalBTrainer
    from model.nfl.model_trainer import NFLSignalATrainer
    x_df, y_win, y_margin, y_total, meta = build_nfl_training_dataset(
        db_path, start_season=NFL_TRAINING_START_SEASON, include_playoffs=True)
    if x_df is None or len(x_df) == 0 or meta is None or len(meta) == 0:
        return rows
    y_win_a = np.asarray(y_win, dtype=float); y_margin_a = np.asarray(y_margin, dtype=float); y_total_a = np.asarray(y_total, dtype=float)
    seasons_arr = pd.to_numeric(meta["season"], errors="coerce").to_numpy(dtype=int)
    x_values = x_df.to_numpy(dtype=float); x_cols = list(x_df.columns)
    elo_margin = pd.to_numeric(meta["elo_expected_margin"], errors="coerce").to_numpy(dtype=float) if "elo_expected_margin" in meta else np.zeros(len(meta))
    elo_prob = pd.to_numeric(meta["elo_win_prob"], errors="coerce").to_numpy(dtype=float) if "elo_win_prob" in meta else np.full(len(meta), 0.5)

    wanted = [int(s) for s in seasons] if seasons else sorted(set(int(s) for s in seasons_arr))
    meta_rec = meta.to_dict(orient="records")
    for season in wanted:
        train_idx = np.flatnonzero(seasons_arr < season)
        test_idx = np.flatnonzero(seasons_arr == season)
        if len(train_idx) < 80 or len(test_idx) == 0:
            continue
        trainer_a = NFLSignalATrainer(verbose=False)
        oof = trainer_a.fit(x_df.iloc[train_idx].reset_index(drop=True), y_win_a[train_idx], y_margin_a[train_idx], y_total_a[train_idx], meta.iloc[train_idx].reset_index(drop=True))
        trainer_b = NFLSignalBTrainer(verbose=False)
        trainer_b.fit(x_df.iloc[train_idx].reset_index(drop=True), oof, y_win_a[train_idx], y_margin_a[train_idx], y_total_a[train_idx], meta.iloc[train_idx].reset_index(drop=True))
        for i in test_idx:
            features = {col: (0.0 if not np.isfinite(x_values[i, j]) else float(x_values[i, j])) for j, col in enumerate(x_cols)}
            signal_a = trainer_a.predict_row(features, elo_margin[i], elo_prob[i])
            odds = {col: (_finite(meta_rec[i].get(col))) for col in ODDS_COLUMNS if col in meta.columns}
            signal_b = trainer_b.predict_row(features, signal_a, odds)
            rec = meta_rec[i]
            market_spread = _finite(rec.get("spread_line"))
            market_total = _finite(rec.get("total_line"))
            market_margin = -market_spread if market_spread is not None else None
            vegas_prob = None
            # devigged market home prob from moneyline when present
            hm, am = _finite(rec.get("home_moneyline")), _finite(rec.get("away_moneyline"))
            if hm is not None and am is not None:
                try:
                    from model.nfl.key_numbers import devig_two_way
                    vegas_prob = float(devig_two_way(hm, am)[0])
                except Exception:
                    vegas_prob = None
            prob_a = _finite(signal_a.get("home_win_prob")); prob_b = _finite(signal_b.get("home_win_prob"))
            consensus_prob = _consensus_prob(prob_a if prob_a is not None else np.nan, prob_b if prob_b is not None else np.nan,
                                             vegas_prob if vegas_prob is not None else np.nan)
            consensus_margin = _consensus_point(_finite(signal_a.get("pred_margin")) or np.nan, _finite(signal_b.get("pred_margin")) or np.nan,
                                                market_margin if market_margin is not None else np.nan)
            consensus_total = _consensus_point(_finite(signal_a.get("pred_total")) or np.nan, _finite(signal_b.get("pred_total")) or np.nan,
                                               market_total if market_total is not None else np.nan)
            rows.append({
                "game_id": str(rec.get("game_id")), "season": int(season),
                "week": int(_finite(rec.get("week")) or 0),
                "home_team": rec.get("home_team"), "away_team": rec.get("away_team"),
                "pred_margin": _finite(signal_a.get("pred_margin")),
                "pred_total": _finite(signal_a.get("pred_total")),
                "consensus_margin": _clean_float(consensus_margin),
                "consensus_total": _clean_float(consensus_total),
                "signal_a_home_prob": prob_a, "signal_b_home_prob": prob_b,
                "consensus_home_prob": _clean_float(consensus_prob) if _finite(consensus_prob) is not None else (prob_a if prob_a is not None else prob_b),
                "model_version": "walkforward_v1",
                "features": _serialize_features(features),
                "market_spread": market_spread, "market_total": market_total,
                "market_home_prob": _clean_float(vegas_prob),
                "source": "backtest",
            })
    return rows


def _backfill_prop_rows(db_path, seasons=None):
    """Walk-forward prop rows (source='backtest', line=NULL) reusing prop backtest machinery."""
    rows = []
    errors = []
    from model.nfl.espn_props import NFL_PROP_TYPES
    from model.nfl.prop_backtest import THRESHOLDS, _evaluate_season_prop
    from model.nfl.prop_feature_store import build_nfl_prop_training_dataset
    from model.nfl.prop_trainer import NFLPropModelTrainer
    from model.nfl.prop_predictor import distribution_probs
    df = build_nfl_prop_training_dataset(db_path)
    if df is None or len(df) == 0 or "season" not in df.columns:
        return rows
    df = df.copy()
    df["_season_num"] = pd.to_numeric(df["season"], errors="coerce")
    wanted = [int(s) for s in seasons] if seasons else sorted(set(int(s) for s in df["_season_num"].dropna().unique()))
    for season in wanted:
        train_df = df[df["_season_num"] < season].drop(columns=["_season_num"]).reset_index(drop=True)
        test_df = df[df["_season_num"] == season].drop(columns=["_season_num"]).reset_index(drop=True)
        if len(train_df) < 100 or len(test_df) == 0:
            continue
        trainer = NFLPropModelTrainer(verbose=False)
        trainer.fit(train_df)
        for prop_type in NFL_PROP_TYPES:
            try:
                block = _evaluate_season_prop(trainer, train_df, test_df, prop_type)
            except Exception as exc:
                errors.append({"kind": "props", "season": int(season), "prop_type": str(prop_type),
                               "error": f"{type(exc).__name__}: {exc}"})
                continue
            sub = block.get("sub_index")
            specs = block.get("specs") or []
            if sub is None or len(sub) == 0:
                continue
            recs = sub.to_dict(orient="records")
            bundle = trainer.bundles.get(prop_type) or {}
            feat_cols = bundle.get("feature_columns") or []
            if not feat_cols:
                feat_cols = [c for c in sub.columns if pd.api.types.is_numeric_dtype(sub[c])]
            ref_line = float(THRESHOLDS[prop_type][0]) if prop_type in THRESHOLDS and THRESHOLDS[prop_type] else None
            for idx_i, rec in enumerate(recs):
                spec = specs[idx_i] if idx_i < len(specs) else None
                if spec is None:
                    continue
                probs = distribution_probs(spec, ref_line) if ref_line is not None else {}
                features = {c: rec.get(c) for c in feat_cols}
                rows.append({
                    "source": "backtest", "model_version": "walkforward_v1",
                    "game_id": str(rec.get("game_id")), "season": int(season),
                    "week": int(_finite(rec.get("week")) or 0),
                    "player_id": str(rec.get("player_id")), "player_name": rec.get("player_name") or rec.get("player_display_name"),
                    "team": rec.get("team"), "opponent": rec.get("opponent"),
                    "position": rec.get("position") or rec.get("position_bucket"),
                    "prop_type": prop_type, "line": ref_line, "line_kind": "synthetic",
                    "over_price": None, "under_price": None, "odds_estimated": 1,
                    "proj_mean": _clean_float(block["proj_mean"][idx_i]) if "proj_mean" in block and len(block["proj_mean"]) > idx_i else _clean_float(probs.get("proj_mean")),
                    "proj_median": _clean_float(block["proj_median"][idx_i]) if "proj_median" in block and len(block["proj_median"]) > idx_i else _clean_float(probs.get("proj_median")),
                    "proj_std": _clean_float(block["proj_std"][idx_i]) if "proj_std" in block and len(block["proj_std"]) > idx_i else _clean_float(probs.get("proj_std")),
                    "p_over": _clean_float(probs.get("p_over")), "p_under": _clean_float(probs.get("p_under")), "p_push": _clean_float(probs.get("p_push")),
                    "min_profitable_over_odds": None, "min_profitable_under_odds": None,
                    "features": _serialize_features(features),
                })
    return rows, errors


def backfill_backtest_predictions(db_path, seasons=None, kinds=("team", "props"), replace=True):
    """Generate all rows first, then replace backtest rows in ONE transaction.

    Generation failures (exceptions, or per-prop-type errors) raise/return an
    error result WITHOUT deleting anything. ``source='live'`` rows are never
    touched; deletes are scoped to the requested seasons (or seasons actually
    generated when ``seasons`` is None). Returns counts per kind, per-season
    counts, and any collected errors. WARNING: writes to ``db_path``.
    """
    db_path = os.path.abspath(str(db_path))
    errors = []
    team_rows = []
    prop_rows = []
    if "team" in kinds:
        team_rows = _backfill_team_rows(db_path, seasons=seasons)
        if isinstance(team_rows, tuple):
            team_rows, terr = team_rows
            errors.extend(terr or [])
    if "props" in kinds:
        pres = _backfill_prop_rows(db_path, seasons=seasons)
        if isinstance(pres, tuple):
            prop_rows, perr = pres
            errors.extend(perr or [])
        else:
            prop_rows = pres
    if errors:
        raise RuntimeError(f"backfill generation failed: {errors}")
    counts = {"team": 0, "props": 0, "per_season": {"team": {}, "props": {}}, "errors": errors}
    for r in team_rows:
        counts["per_season"]["team"][str(r.get("season"))] = counts["per_season"]["team"].get(str(r.get("season")), 0) + 1
    for r in prop_rows:
        counts["per_season"]["props"][str(r.get("season"))] = counts["per_season"]["props"].get(str(r.get("season")), 0) + 1
    if not replace:
        from model.nfl.database import save_prediction, save_prop_predictions
        if "team" in kinds:
            for row in team_rows:
                save_prediction(row, db_path=db_path); counts["team"] += 1
        if "props" in kinds:
            counts["props"] = save_prop_predictions(prop_rows, db_path=db_path) if prop_rows else 0
        return counts
    from model.nfl.database import (get_connection, _insert_prediction,
                                    _insert_prop_predictions)
    team_seasons = [int(s) for s in seasons] if seasons else sorted({int(r["season"]) for r in team_rows if r.get("season") is not None})
    prop_seasons = [int(s) for s in seasons] if seasons else sorted({int(r["season"]) for r in prop_rows if r.get("season") is not None})
    conn = get_connection(db_path)
    try:
        with conn:
            if "team" in kinds and team_seasons:
                marks = ", ".join("?" for _ in team_seasons)
                conn.execute(f"DELETE FROM nfl_predictions WHERE source='backtest' AND season IN ({marks})", team_seasons)
            if "props" in kinds and prop_seasons:
                marks = ", ".join("?" for _ in prop_seasons)
                conn.execute(f"DELETE FROM nfl_prop_predictions WHERE source='backtest' AND season IN ({marks})", prop_seasons)
            if "team" in kinds:
                for row in team_rows:
                    _insert_prediction(conn, row); counts["team"] += 1
            if "props" in kinds and prop_rows:
                counts["props"] = _insert_prop_predictions(conn, prop_rows)
    finally:
        conn.close()
    return counts


def save_accuracy_summary(db_path=None, out_path=None, sources=("live", "backtest")):
    """Compute summaries (DB read-only) and atomically write one JSON file."""
    import tempfile
    from datetime import datetime, timezone

    out = os.path.abspath(str(out_path)) if out_path else ACCURACY_SUMMARY_PATH
    db_path = _resolve_db(db_path)
    if not os.path.exists(db_path):
        raise FileNotFoundError(f"NFL database not found: {db_path}")
    payload_sources = {}
    for source in sources or ():
        graded_team = grade_team_predictions(db_path, source=source)
        graded_props = grade_prop_predictions(db_path, source=source)
        payload_sources[str(source)] = summarize_accuracy(graded_team, graded_props)
    payload = _sanitize_for_json({
        "generated_at": datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"),
        "sources": payload_sources,
    })

    def _graded_total(pl):
        total = 0
        for src in (pl.get("sources") or {}).values():
            if isinstance(src, dict):
                for key in ("n_team_games", "n_prop_predictions"):
                    try:
                        total += int(src.get(key) or 0)
                    except (TypeError, ValueError):
                        pass
        return total

    if _graded_total(payload) == 0 and os.path.exists(out):
        try:
            with open(out, encoding="utf-8") as fh:
                existing = json.load(fh)
        except (OSError, ValueError):
            existing = None
        if isinstance(existing, dict) and _graded_total(existing) > 0:
            raise ValueError("refusing to replace a non-empty accuracy summary with an empty one")
    directory = os.path.dirname(out) or "."
    os.makedirs(directory, exist_ok=True)
    fd, tmp_path = tempfile.mkstemp(dir=directory, prefix=".nfl_accuracy_", suffix=".tmp")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            json.dump(payload, handle, default=str, allow_nan=False)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp_path, out)
    except BaseException:
        try:
            os.unlink(tmp_path)
        except OSError:
            pass
        raise
    return payload


def load_accuracy_summary(path=None):
    """Return saved payload dict, or None if missing/corrupt/not a dict."""
    target = os.path.abspath(str(path)) if path else ACCURACY_SUMMARY_PATH
    try:
        with open(target, encoding="utf-8") as handle:
            data = json.load(handle)
    except (OSError, ValueError, TypeError):
        return None
    if not isinstance(data, dict) or not isinstance(data.get("sources"), dict):
        return None
    return data


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main(argv=None):
    parser = argparse.ArgumentParser(description="NFL prediction accuracy report card")
    parser.add_argument("--source", choices=["live", "backtest", "all"], default="live")
    parser.add_argument("--season", type=int, default=None)
    parser.add_argument("--week", type=int, default=None)
    parser.add_argument("--which", choices=["latest", "earliest"], default="latest")
    parser.add_argument("--json", action="store_true")
    parser.add_argument("--db-path", default=None)
    parser.add_argument("--backfill", action="store_true", help="Populate backtest rows via walk-forward (writes to --db-path)")
    parser.add_argument("--save", action="store_true", help="Compute and atomically save the accuracy summary JSON")
    parser.add_argument("--out", default=None, help="Output path for --save (default data/nfl_accuracy_summary.json)")
    args = parser.parse_args(argv)
    db_path = _resolve_db(args.db_path)
    if args.save:
        payload = save_accuracy_summary(db_path=db_path, out_path=args.out)
        print(json.dumps({"saved": args.out or ACCURACY_SUMMARY_PATH,
                          "generated_at": payload.get("generated_at"),
                          "sources": sorted(payload.get("sources") or {})}, indent=2))
        return 0
    if args.backfill:
        try:
            counts = backfill_backtest_predictions(db_path)
        except Exception as exc:
            print(json.dumps({"backfill": {"error": f"{type(exc).__name__}: {exc}", "team": 0, "props": 0}}, indent=2), file=sys.stderr)
            print(f"backfill failed: {type(exc).__name__}: {exc}", file=sys.stderr)
            return 1
        if counts.get("errors"):
            print(json.dumps({"backfill": counts}, indent=2))
            return 1
        print(json.dumps({"backfill": counts}, indent=2))
        return 0
    graded_team = grade_team_predictions(db_path, source=args.source, season=args.season, week=args.week, which=args.which)
    graded_props = grade_prop_predictions(db_path, source=args.source, season=args.season, week=args.week, which=args.which)
    summary = summarize_accuracy(graded_team, graded_props)
    if args.json:
        print(json.dumps(summary, indent=2, default=str))
    else:
        print(render_accuracy_markdown(summary), end="")
    return 0


if __name__ == "__main__":
    sys.exit(main())
