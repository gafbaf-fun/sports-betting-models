"""
Daily NFL odds snapshots and closing-line value (CLV).

Pre-game DraftKings rows are stored in ``nfl_odds_snapshots``. Live and
already-kicked prices are dropped so they are never treated as a close.
Each capture can also store one ``nfl_predictions`` row per game
(``model_version="phase1_dual_signal"``). Line movement compares the first
snapshot with the latest, and CLV scores whether that move favored the
model's opening lean.

SPREAD SIGN
    ``spread_point`` / ``open_spread`` / ``close_spread`` use the home-spread
    convention (negative = home favored). Home-side CLV is
    ``open_spread - close_spread`` (took home -3, closed -4.5 → +1.5).
    Away-side CLV is ``close_spread - open_spread``.

Usage:
    /usr/bin/python3 -m model.nfl.clv_tracker [--capture] [--report]
        [--no-predictions] [--season 2026] [--week 14] [--json] [--quiet]
        [--db-path PATH]
"""
from __future__ import annotations

from datetime import datetime, timezone
import argparse
import json
import math
import os
import sys

import pandas as pd

_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

from model.daily_card import has_tipped_off  # noqa: E402
from model.nfl.config import normalize_nfl_team_abbrev  # noqa: E402
from model.nfl.database import (  # noqa: E402
    load_games,
    load_odds_snapshots,
    load_predictions,
    save_odds_snapshots,
    save_prediction,
    save_prop_predictions,
)
from model.nfl.espn_odds import (  # noqa: E402
    BOOKMAKER,
    _SKIP_STATUSES,
    fetch_espn_nfl_odds,
)
from model.nfl.espn_props import (  # noqa: E402
    _CANONICAL_GAME_ID_RE,
    _to_espn_week_and_season_type,
    fetch_nfl_player_props,
)

_FETCH_NFL_PLAYER_PROPS_ORIGINAL = fetch_nfl_player_props
from model.nfl.key_numbers import american_to_implied, devig_two_way  # noqa: E402
from model.nfl.prop_predictor import predict_nfl_props  # noqa: E402
from model.nfl.weekly_card import score_nfl_slate  # noqa: E402

MODEL_VERSION = "phase1_dual_signal"
MARKETS = ("spread", "total", "moneyline")
_MARKET_TYPE = {"spread": "spreads", "total": "totals", "moneyline": "h2h"}

# ESPN (and a few short aliases) for games that are no longer pre-game.
# Delayed-but-unstarted games stay eligible; ``has_tipped_off`` removes them
# once the listed kickoff has passed.
_LIVE_STATUS_TOKENS = (
    "IN_PROGRESS",
    "INPROGRESS",
    "HALFTIME",
    "HALF_TIME",
    "FINAL",
    "FULL_TIME",
    "FULLTIME",
    "END_PERIOD",
    "END_OF_PERIOD",
    "POSTPONED",
    "CANCELED",
    "CANCELLED",
    "SUSPENDED",
    "FORFEIT",
    "LIVE",
)
_PREGAME_STATUS_OK = {
    "",
    "NONE",
    "NAN",
    "PRE",
    "PREGAME",
    "STATUS_PRE",
    "SCHEDULED",
    "STATUS_SCHEDULED",
    "PRE_GAME",
    "STATUS_PREGAME",
}


def _finite(value):
    try:
        if value is None or pd.isna(value):
            return None
    except (TypeError, ValueError):
        if value is None:
            return None
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) else None


def _as_int(value):
    number = _finite(value)
    if number is None:
        return None
    rounded = round(number)
    if abs(number - rounded) > 1e-6:
        return None
    return int(rounded)


def _text(value):
    if value is None:
        return None
    try:
        if pd.isna(value):
            return None
    except (TypeError, ValueError):
        pass
    text = str(value).strip()
    return text or None


def _status_blocks_snapshot(status):
    """True when ``status`` is in-progress, halftime, final, or otherwise not pre-game."""
    text = _text(status)
    if text is None:
        return False
    token = text.upper().replace(" ", "_").replace("-", "_")
    if token in _PREGAME_STATUS_OK:
        return False
    if token in _SKIP_STATUSES:
        return True
    bare = token[7:] if token.startswith("STATUS_") else token
    if f"STATUS_{bare}" in _SKIP_STATUSES or bare in _SKIP_STATUSES:
        return True
    return any(part in token for part in _LIVE_STATUS_TOKENS)


def _snapshot_sort_key(value):
    text = _text(value) or ""
    try:
        parsed = datetime.fromisoformat(text.replace("Z", "+00:00"))
    except ValueError:
        return (1, text)
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=timezone.utc)
    return (0, parsed.timestamp(), text)


def _devig_home(home_price, away_price):
    """De-vigged probability of the home (or over) side. None when prices are unusable."""
    home = _finite(home_price)
    away = _finite(away_price)
    if home is None or away is None:
        return None
    try:
        fair_home, _fair_away = devig_two_way(home, away)
    except (TypeError, ValueError, ArithmeticError, ZeroDivisionError, OverflowError):
        return None
    fair = _finite(fair_home)
    if fair is None:
        return None
    return float(fair)


def _mode_int(values):
    counts = {}
    first = {}
    order = 0
    for value in values:
        number = _as_int(value)
        if number is None:
            continue
        counts[number] = counts.get(number, 0) + 1
        if number not in first:
            first[number] = order
            order += 1
    if not counts:
        return None
    return min(counts, key=lambda number: (-counts[number], first[number]))


def _utc_now_iso():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def filter_pregame_odds_df(odds_df, now=None):
    """Keep rows that are still pre-game.

    A row is dropped when its ``status`` is in-progress, halftime, or final
    (including postponed/canceled), or when ``has_tipped_off(commence_time, now)``
    is true. Scheduled games that have not kicked off are kept.
    """
    if odds_df is None:
        return pd.DataFrame()
    if not isinstance(odds_df, pd.DataFrame):
        odds_df = pd.DataFrame(odds_df)
    if odds_df.empty:
        return odds_df.iloc[0:0].copy()

    keep_index = []
    has_status = "status" in odds_df.columns
    has_commence = "commence_time" in odds_df.columns
    for idx, row in odds_df.iterrows():
        status = row["status"] if has_status else None
        if _status_blocks_snapshot(status):
            continue
        commence = row["commence_time"] if has_commence else None
        if has_tipped_off(commence, now):
            continue
        keep_index.append(idx)
    return odds_df.loc[keep_index].reset_index(drop=True)


def _record_from_row(row, snapshot_time):
    game_id = _text(row.get("game_id"))
    market_type = _text(row.get("market_type"))
    if not game_id or not market_type:
        return None
    bookmaker = _text(row.get("bookmaker")) or BOOKMAKER
    return {
        "game_id": game_id,
        "espn_event_id": _text(row.get("espn_event_id")),
        "season": _as_int(row.get("season")),
        "week": _as_int(row.get("week")),
        "snapshot_time": snapshot_time,
        "home_team": _text(row.get("home_team")),
        "away_team": _text(row.get("away_team")),
        "bookmaker": bookmaker,
        "market_type": market_type,
        "home_price": _finite(row.get("home_price")),
        "away_price": _finite(row.get("away_price")),
        "spread_point": _finite(row.get("spread_point")),
        "total_point": _finite(row.get("total_point")),
    }


def _game_features(game):
    """Model-input features for a scored game, as a plain dict (or None)."""
    if not isinstance(game, dict):
        return None
    for key in ("features", "feature_row", "feature_values"):
        value = game.get(key)
        if isinstance(value, dict) and value:
            return value
    diagnostics = game.get("diagnostics") or {}
    flat = {}
    if isinstance(diagnostics, dict):
        for key, value in diagnostics.items():
            if isinstance(value, dict):
                for sub_key, sub_value in value.items():
                    if _finite(sub_value) is not None:
                        flat[f"diag_{sub_key}"] = sub_value
            elif _finite(value) is not None:
                flat[key] = value
    # Signal-level diagnostics (elo etc.) also count as inputs when present.
    return flat or None


def _consensus_point(pred_a, pred_b, market):
    """Consensus point estimate, mirroring ``backtest._consensus_point``."""
    if pred_a is None or pred_b is None or market is None:
        return None
    gap_a = float(pred_a) - float(market)
    gap_b = float(pred_b) - float(market)
    if abs(gap_a) <= 0.5 or abs(gap_b) <= 0.5 or gap_a * gap_b > 0:
        return 0.5 * (float(pred_a) + float(pred_b))
    return float(market)


def _team_model_version(model_dir=None, game=None, loaded_model_version=None):
    """Version of the predictor actually used at load time if known, else
    game payload / metadata on disk, else default. The loaded version is
    captured by ``NFLPredictor`` at load time, so a later on-disk promotion
    does not rewrite history for a process-cached predictor."""
    if loaded_model_version:
        return str(loaded_model_version)
    if isinstance(game, dict):
        for key in ("model_version", "team_model_version"):
            if game.get(key):
                return str(game[key])
        for sub in ("signal_a", "signal_b"):
            block = game.get(sub) or {}
            if isinstance(block, dict) and block.get("model_version"):
                return str(block["model_version"])
    candidates = []
    if model_dir:
        candidates.append(os.path.join(str(model_dir), "nfl_signal_a_metadata.json"))
        candidates.append(os.path.join(str(model_dir), "nfl_signal_b_metadata.json"))
    try:
        import config as _config

        candidates.append(os.path.join(str(_config.NFL_MODEL_DIR), "nfl_signal_a_metadata.json"))
        candidates.append(os.path.join(str(_config.NFL_MODEL_DIR), "nfl_signal_b_metadata.json"))
    except Exception:
        pass
    for path in candidates:
        try:
            with open(path) as handle:
                payload = json.load(handle)
        except (OSError, ValueError):
            continue
        if isinstance(payload, dict) and payload.get("model_version"):
            return str(payload["model_version"])
    return MODEL_VERSION


def _prediction_from_game(game, fallback_season, fallback_week, market_home_devig,
                          market_spread=None, market_total=None, model_dir=None,
                          loaded_model_version=None):
    signal_a = game.get("signal_a") or {}
    signal_b = game.get("signal_b") or {}
    game_id = _text(game.get("game_id"))
    if not game_id:
        return None
    pred_margin = _finite(signal_a.get("pred_margin"))
    if pred_margin is None:
        pred_margin = _finite(game.get("pred_margin"))
    pred_total = _finite(signal_a.get("pred_total"))
    if pred_total is None:
        pred_total = _finite(game.get("pred_total"))
    margin_b = _finite(signal_b.get("pred_margin"))
    total_b = _finite(signal_b.get("pred_total"))
    _mkt_margin = -_finite(market_spread) if _finite(market_spread) is not None else None
    _mkt_total = _finite(market_total)
    consensus_margin = _consensus_point(pred_margin, margin_b, _mkt_margin)
    consensus_total = _consensus_point(pred_total, total_b, _mkt_total)
    prob_a = _finite(signal_a.get("home_win_prob"))
    if prob_a is None:
        prob_a = _finite(game.get("signal_a_home_prob"))
    prob_b = _finite(signal_b.get("home_win_prob"))
    if prob_b is None:
        prob_b = _finite(game.get("signal_b_home_prob"))
    if prob_a is not None and prob_b is not None:
        if market_home_devig is not None and (prob_a >= 0.5) != (prob_b >= 0.5):
            consensus = float(market_home_devig)
        else:
            consensus = 0.5 * (prob_a + prob_b)
    else:
        consensus = prob_a if prob_a is not None else prob_b
    return {
        "game_id": game_id,
        "season": _as_int(game.get("season")) if _as_int(game.get("season")) is not None else fallback_season,
        "week": _as_int(game.get("week")) if _as_int(game.get("week")) is not None else fallback_week,
        "home_team": _text(game.get("home_team")),
        "away_team": _text(game.get("away_team")),
        "pred_margin": pred_margin,
        "pred_total": pred_total,
        "signal_a_home_prob": prob_a,
        "signal_b_home_prob": prob_b,
        "consensus_home_prob": consensus,
        "model_version": _team_model_version(model_dir=model_dir, game=game,
                                             loaded_model_version=loaded_model_version),
        "features": _game_features(game),
        "consensus_margin": consensus_margin,
        "consensus_total": consensus_total,
        "market_spread": _finite(market_spread) if market_spread is not None else _finite(
            (game.get("odds") or {}).get("spread_line") if isinstance(game.get("odds"), dict) else None),
        "market_total": _finite(market_total) if market_total is not None else _finite(
            (game.get("odds") or {}).get("total_line") if isinstance(game.get("odds"), dict) else None),
        "market_home_prob": _finite(market_home_devig),
        "source": "live",
    }


def _market_home_devig_map(records):
    found = {}
    for rec in records:
        if rec.get("market_type") != "h2h" or rec["game_id"] in found:
            continue
        fair = _devig_home(rec.get("home_price"), rec.get("away_price"))
        if fair is not None:
            found[rec["game_id"]] = fair
    return found


def _market_by_game_map(records, market_type, field):
    found = {}
    for rec in records:
        if rec.get("market_type") != market_type or rec["game_id"] in found:
            continue
        value = _finite(rec.get(field))
        if value is not None:
            found[rec["game_id"]] = value
    return found


def _loaded_predictor_model_version(model_dir=None, db_path=None):
    """Model version captured at load time by the (cached) predictor, if any.
    Only reads the predictor cache; never forces a new load."""
    try:
        from model.nfl import predictor as _pred_mod

        cache = getattr(_pred_mod, "_PREDICTORS", {}) or {}
        for (cached_db, cached_model), pred in cache.items():
            if model_dir and os.path.abspath(str(model_dir)) != os.path.abspath(str(cached_model)):
                continue
            version = getattr(pred, "model_version", None)
            if version:
                return str(version)
            meta = getattr(pred, "metadata", None)
            if isinstance(meta, dict) and meta.get("model_version"):
                return str(meta["model_version"])
    except Exception:
        pass
    return None


def _save_scored_predictions(scored, records, db_path, season, week, model_dir=None,
                             loaded_model_version=None):
    fair_by_game = _market_home_devig_map(records)
    spread_by_game = _market_by_game_map(records, "spreads", "spread_point")
    total_by_game = _market_by_game_map(records, "totals", "total_point")
    saved = 0
    seen = set()
    for game in (scored or {}).get("games") or []:
        gid = _text(game.get("game_id"))
        row = _prediction_from_game(
            game, season, week, fair_by_game.get(gid),
            market_spread=spread_by_game.get(gid), market_total=total_by_game.get(gid),
            model_dir=model_dir, loaded_model_version=loaded_model_version,
        )
        if row is None or row["game_id"] in seen:
            continue
        seen.add(row["game_id"])
        save_prediction(row, db_path=db_path)
        saved += 1
    return saved


def _call_fetch_nfl_player_props(**kwargs):
    """Call the props fetcher, honoring patches on either module's name."""
    mod = sys.modules.get("model.nfl.espn_props")
    mod_fn = getattr(mod, "fetch_nfl_player_props", None) if mod is not None else None
    local_fn = globals().get("fetch_nfl_player_props")
    if mod_fn is not None and mod_fn is not _FETCH_NFL_PLAYER_PROPS_ORIGINAL:
        return mod_fn(**kwargs)
    return (local_fn or mod_fn)(**kwargs)


def _prop_model_version(model_dir=None):
    """Prop model version string from metadata when available, else default."""
    candidates = []
    if model_dir:
        candidates.append(os.path.join(str(model_dir), "props", "prop_metadata.json"))
        candidates.append(os.path.join(str(model_dir), "prop_metadata.json"))
    try:
        import config as _config

        candidates.append(os.path.join(str(_config.NFL_MODEL_DIR), "props", "prop_metadata.json"))
        candidates.append(os.path.join(str(_config.NFL_MODEL_DIR), "prop_metadata.json"))
    except Exception:
        pass
    for path in candidates:
        try:
            with open(path) as handle:
                payload = json.load(handle)
        except (OSError, ValueError):
            continue
        if isinstance(payload, dict):
            for key in ("model_version", "version"):
                if payload.get(key):
                    return str(payload[key])
            meta = payload.get("metadata") or {}
            if isinstance(meta, dict) and meta.get("model_version"):
                return str(meta["model_version"])
    return "phase2_props"


def _is_alternate_value(value):
    if isinstance(value, bool):
        return value
    return _finite(value) == 1.0 or str(value or "").strip().lower() in ("true", "1", "yes")


def _prop_prediction_rows(scored, snapshot_time, model_dir=None):
    """One ``nfl_prop_predictions`` row per scored main-line prop."""
    if scored is None:
        return []
    if isinstance(scored, pd.DataFrame):
        records = scored.to_dict(orient="records") if not scored.empty else []
        all_cols = list(scored.columns)
    else:
        records = [dict(r) for r in scored if isinstance(r, dict)]
        all_cols = list(records[0].keys()) if records else []
    try:
        from model.nfl.prop_feature_store import NFL_PROP_FEATURES

        feature_cols = [c for c in NFL_PROP_FEATURES if c in all_cols]
    except Exception:
        feature_cols = []
    rows = []
    seen = set()
    for rec in records:
        if _is_alternate_value(rec.get("is_alternate")):
            continue
        game_id = _text(rec.get("game_id"))
        player_id = _text(rec.get("player_id") or rec.get("gsis_id"))
        prop_type = _text(rec.get("prop_type"))
        if not game_id or not player_id or not prop_type:
            continue
        line = _finite(rec.get("line"))
        key = (game_id, player_id, prop_type, line)
        if key in seen:
            continue
        seen.add(key)
        if feature_cols:
            features = {c: rec.get(c) for c in feature_cols}
        else:
            features = {k: v for k, v in rec.items() if _finite(v) is not None and k not in (
                "proj_mean", "proj_median", "proj_std", "p_over", "p_under", "p_push",
                "line", "over_price", "under_price", "season", "week")}
        rows.append({
            "source": "live",
            "model_version": _prop_model_version(model_dir),
            "created_at": snapshot_time,
            "game_id": game_id,
            "season": _as_int(rec.get("season")),
            "week": _as_int(rec.get("week")),
            "player_id": player_id,
            "player_name": _text(rec.get("player_name") or rec.get("player_display_name")),
            "team": _text(rec.get("team")),
            "opponent": _text(rec.get("opponent")),
            "position": _text(rec.get("position") or rec.get("position_bucket")),
            "prop_type": prop_type,
            "line": line,
            "over_price": _finite(rec.get("over_price")),
            "under_price": _finite(rec.get("under_price")),
            "odds_estimated": 1 if (_is_alternate_value(rec.get("odds_estimated"))
                                    or str(rec.get("pricing_mode") or "") == "ESTIMATED_MAIN_ODDS") else 0,
            "line_kind": "book",
            "over_only": 1 if _is_alternate_value(rec.get("over_only")) else 0,
            "proj_mean": _finite(rec.get("proj_mean")),
            "proj_median": _finite(rec.get("proj_median")),
            "proj_std": _finite(rec.get("proj_std")),
            "p_over": _finite(rec.get("p_over")),
            "p_under": _finite(rec.get("p_under")),
            "p_push": _finite(rec.get("p_push")),
            "min_profitable_over_odds": _finite(rec.get("min_profitable_over_odds")),
            "min_profitable_under_odds": _finite(rec.get("min_profitable_under_odds")),
            "features": features,
        })
    return rows


def capture_nfl_odds_snapshot(
    season=None,
    week=None,
    season_type=None,
    with_predictions=True,
    db_path=None,
    model_dir=None,
    now=None,
    odds_df=None,
    with_props=False,
):
    """Capture one pre-game odds snapshot and, optionally, model predictions.

    Live in-game rows are not written. Prediction scoring is isolated: if it
    raises, the odds snapshot is still kept and ``predictions_saved`` is 0
    (or the count already committed before the failure).  With
    ``with_props=True`` the same fault isolation applies to the optional
    player-prop snapshot fetch/save (prop pages 404 early in the week).
    """
    live_capture = odds_df is None and now is None
    if odds_df is None:
        odds_df, _source = fetch_espn_nfl_odds(
            season=season,
            week=week,
            season_type=season_type,
            include_completed=False,
            save_snapshots=False,
        )
    if odds_df is None:
        odds_df = pd.DataFrame()
    elif not isinstance(odds_df, pd.DataFrame):
        odds_df = pd.DataFrame(odds_df)

    pregame_df = filter_pregame_odds_df(odds_df, now=now)
    snapshot_time = _utc_now_iso()
    records = []
    for row in pregame_df.to_dict(orient="records"):
        rec = _record_from_row(row, snapshot_time)
        if rec is not None:
            records.append(rec)

    odds_rows_saved = save_odds_snapshots(records, db_path=db_path) if records else 0
    captured_season = season if season is not None else _mode_int(rec["season"] for rec in records)
    captured_week = week if week is not None else _mode_int(rec["week"] for rec in records)
    if captured_season is None and not odds_df.empty and "season" in odds_df.columns:
        captured_season = _mode_int(odds_df["season"].tolist())
    if captured_week is None and not odds_df.empty and "week" in odds_df.columns:
        captured_week = _mode_int(odds_df["week"].tolist())

    predictions_saved = 0
    if with_predictions and records:
        try:
            scored = score_nfl_slate(
                season=captured_season,
                week=captured_week,
                season_type=season_type,
                odds_df=pregame_df,
                save_snapshots=False,
                db_path=db_path,
                model_dir=model_dir,
                now=now,
            )
            predictions_saved = _save_scored_predictions(
                scored, records, db_path, captured_season, captured_week, model_dir=model_dir,
                loaded_model_version=_loaded_predictor_model_version(model_dir, db_path),
            )
        except Exception as exc:
            print(
                f"NFL prediction scoring failed; odds snapshot kept: {type(exc).__name__}: {exc}",
                file=sys.stderr,
            )

    prop_rows_saved = 0
    prop_predictions_saved = 0
    pairs_saved = 0
    pair_error = None
    _ctx = None
    _props_df_for_predictions = None
    if with_props and records:
        try:
            pregame_event_ids = list(dict.fromkeys(
                rec["espn_event_id"] for rec in records if rec.get("espn_event_id")
            ))
            if pregame_event_ids:
                # Canonical postseason weeks translate to ESPN numbering;
                # event ids are numeric ESPN ids, so source must be "espn".
                espn_week, espn_season_type = _to_espn_week_and_season_type(
                    captured_season, captured_week, season_type,
                )
                props_result = _call_fetch_nfl_player_props(
                    season=captured_season,
                    week=espn_week,
                    season_type=espn_season_type,
                    source="espn",
                    event_ids=pregame_event_ids,
                    include_alternates=True,
                    include_completed=False,
                    save_snapshots=True,
                    db_path=db_path,
                    now=now,
                )
                props_df = props_result[0] if isinstance(props_result, tuple) else props_result
                _props_df_for_predictions = props_df
                if props_df is None:
                    prop_rows_saved = 0
                else:
                    if not isinstance(props_df, pd.DataFrame):
                        props_df = pd.DataFrame(list(props_df))
                    if props_df.empty:
                        prop_rows_saved = 0
                    elif "rows_saved" in getattr(props_df, "attrs", {}):
                        try:
                            prop_rows_saved = int(props_df.attrs.get("rows_saved") or 0)
                        except (TypeError, ValueError):
                            prop_rows_saved = 0
                    else:
                        # Fallback recount: pre-game rows that were actually
                        # saveable (non-null player_id + canonical game_id).
                        # Unresolved/stub rows skipped on save never count.
                        _filtered = filter_pregame_odds_df(props_df, now=now)
                        _saved_count = 0
                        for _rec in _filtered.to_dict(orient="records"):
                            if _text(_rec.get("player_id")) is None:
                                continue
                            _gid = _text(_rec.get("game_id"))
                            if _gid is None or not _CANONICAL_GAME_ID_RE.match(_gid):
                                continue
                            _saved_count += 1
                        prop_rows_saved = _saved_count
        except Exception as exc:
            print(
                f"NFL prop snapshot failed; odds snapshot kept: {type(exc).__name__}: {exc}",
                file=sys.stderr,
            )
            prop_rows_saved = 0

    if with_props and prop_rows_saved and _props_df_for_predictions is not None:
        try:
            _pdf = _props_df_for_predictions
            if not isinstance(_pdf, pd.DataFrame):
                _pdf = pd.DataFrame(list(_pdf))
            if not _pdf.empty:
                _pdf = _pdf.copy()
                _inferred = _pdf.attrs.get("inferred_prices", ())
                if len(_inferred) != len(_pdf):
                    print("ESPN side labels unavailable. Excluding prices from comparison.", file=sys.stderr)
                _pdf["price_inferred"] = list(_inferred) if len(_inferred) == len(_pdf) else True
                if "is_alternate" in _pdf.columns:
                    _main_mask = ~_pdf["is_alternate"].apply(_is_alternate_value)
                    _main_df = _pdf.loc[_main_mask].reset_index(drop=True)
                else:
                    _main_df = _pdf
                if not _main_df.empty:
                    from model.nfl.prop_card import build_prop_slate_context
                    _ctx = build_prop_slate_context(
                        _main_df.to_dict(orient="records"),
                        # Full pre-game odds rows (not the trimmed snapshot
                        # records) so indoor/neutral_site/venue match the card.
                        odds_records=pregame_df.to_dict(orient="records"),
                        season=captured_season, week=captured_week, season_type=season_type,
                        db_path=db_path, now=now, injected=False,
                    )
                    _scored_props = predict_nfl_props(
                        _main_df,
                        game_meta_by_id=_ctx["game_meta_by_id"],
                        injuries_by_team=_ctx["injuries_by_team"],
                        weather_by_game=_ctx["weather_by_game"],
                        db_path=db_path,
                        model_dir=model_dir,
                        capture_receptions=True,
                    )
                    _rows = _prop_prediction_rows(_scored_props, snapshot_time, model_dir=model_dir)
                    prop_predictions_saved = save_prop_predictions(_rows, db_path=db_path) if _rows else 0
                    if "reception_spec" in _scored_props:
                        try:
                            from model.nfl.database import _resolve_path
                            from model.nfl.reception_capture import save_pairs

                            # Timestamp AFTER pricing. A fetch can span kickoff.
                            captured = now if now is not None else _utc_now_iso()
                            pairs_saved = save_pairs(
                                filter_pregame_odds_df(_scored_props, now=captured),
                                db_path=_resolve_path(db_path), captured_at=str(captured),
                                model_version=_scored_props.attrs.get("model_version") or _prop_model_version(model_dir),
                                model_hash=_scored_props.attrs["model_hash"], source="espn")
                        except Exception as exc:
                            pair_error = type(exc).__name__
                            print(f"NFL receptions comparison failed: {exc}", file=sys.stderr)
        except Exception as exc:
            print(
                f"NFL prop prediction scoring failed; odds snapshot kept: {type(exc).__name__}: {exc}",
                file=sys.stderr,
            )
            prop_predictions_saved = 0

    propline = {}
    if with_props and live_capture and os.environ.get("PROPLINE_API_KEY"):
        try:
            from model.nfl.propline import capture
            propline = capture(db_path, model_dir, pregame_df.to_dict("records"), _ctx)
        except Exception as exc:
            # Keep ESPN predictions even on provider errors. Never log request secrets.
            propline = {"error": type(exc).__name__}
            print(f"PropLine comparison unavailable ({type(exc).__name__})", file=sys.stderr)

    return {
        "snapshot_time": snapshot_time,
        "season": _as_int(captured_season) if _as_int(captured_season) is not None else captured_season,
        "week": _as_int(captured_week) if _as_int(captured_week) is not None else captured_week,
        "games_captured": len({rec["game_id"] for rec in records}),
        "odds_rows_saved": int(odds_rows_saved),
        "predictions_saved": int(predictions_saved),
        "prop_rows_saved": int(prop_rows_saved),
        "prop_predictions_saved": int(prop_predictions_saved),
        "reception_pairs_saved": pairs_saved + propline.get("saved", 0),
        "propline": propline,
        "reception_pair_error": pair_error,
        "live_rows_skipped": int(len(odds_df) - len(pregame_df)),
    }


def _movement_row(group):
    ordered = sorted(group, key=lambda rec: (_snapshot_sort_key(rec.get("snapshot_time")), rec.get("id") or 0))
    first, last = ordered[0], ordered[-1]
    market = _text(first.get("market_type"))
    row = {
        "game_id": _text(first.get("game_id")),
        "bookmaker": _text(first.get("bookmaker")) or BOOKMAKER,
        "market_type": market,
        "season": _as_int(last.get("season") if _as_int(last.get("season")) is not None else first.get("season")),
        "week": _as_int(last.get("week") if _as_int(last.get("week")) is not None else first.get("week")),
        "home_team": _text(last.get("home_team")) or _text(first.get("home_team")),
        "away_team": _text(last.get("away_team")) or _text(first.get("away_team")),
        "open_time": _text(first.get("snapshot_time")),
        "close_time": _text(last.get("snapshot_time")),
        "n_snapshots": len(ordered),
    }
    open_home = _devig_home(first.get("home_price"), first.get("away_price"))
    close_home = _devig_home(last.get("home_price"), last.get("away_price"))
    if market == "spreads":
        open_spread = _first_number(ordered, "spread_point")
        close_spread = _last_number(ordered, "spread_point")
        row.update({
            "open_spread": open_spread,
            "close_spread": close_spread,
            "spread_move": None if open_spread is None or close_spread is None else close_spread - open_spread,
            "open_home_devig": open_home,
            "close_home_devig": close_home,
        })
    elif market == "totals":
        open_total = _first_number(ordered, "total_point")
        close_total = _last_number(ordered, "total_point")
        row.update({
            "open_total": open_total,
            "close_total": close_total,
            "total_move": None if open_total is None or close_total is None else close_total - open_total,
            "open_over_devig": open_home,
            "close_over_devig": close_home,
        })
    elif market == "h2h":
        row.update({
            "open_home_price": _finite(first.get("home_price")),
            "close_home_price": _finite(last.get("home_price")),
            "open_away_price": _finite(first.get("away_price")),
            "close_away_price": _finite(last.get("away_price")),
            "open_home_devig": open_home,
            "close_home_devig": close_home,
            "home_prob_move": None if open_home is None or close_home is None else close_home - open_home,
        })
    return row


def _first_number(ordered, column):
    for rec in ordered:
        number = _finite(rec.get(column))
        if number is not None:
            return number
    return None


def _last_number(ordered, column):
    for rec in reversed(ordered):
        number = _finite(rec.get(column))
        if number is not None:
            return number
    return None


def compute_line_movement(season=None, week=None, db_path=None):
    """Opening vs latest snapshot for each ``(game_id, bookmaker, market_type)``.

    Snapshots are ordered by time. ``spread_move`` and ``total_move`` are
    ``close - open``. Home de-vigged probabilities use :func:`devig_two_way`.
    """
    frame = load_odds_snapshots(season=season, week=week, db_path=db_path)
    if frame is None or frame.empty:
        return []
    grouped = {}
    for rec in frame.to_dict(orient="records"):
        game_id = _text(rec.get("game_id"))
        market = _text(rec.get("market_type"))
        if not game_id or not market:
            continue
        book = _text(rec.get("bookmaker")) or BOOKMAKER
        grouped.setdefault((game_id, book, market), []).append(rec)
    rows = [_movement_row(group) for group in grouped.values()]
    rows.sort(key=lambda rec: (rec.get("game_id") or "", rec.get("market_type") or "", rec.get("bookmaker") or ""))
    return rows


def _book_rank(row):
    book = str(row.get("bookmaker") or "").strip().lower()
    if book == BOOKMAKER.lower():
        return (0, -int(row.get("n_snapshots") or 0), book)
    return (1, -int(row.get("n_snapshots") or 0), book)


def _index_movement(rows):
    chosen = {}
    for row in rows:
        key = (row.get("game_id"), row.get("market_type"))
        current = chosen.get(key)
        if current is None or _book_rank(row) < _book_rank(current):
            chosen[key] = row
    return chosen


def _earliest_predictions(season, week, db_path):
    frame = load_predictions(season=season, week=week, db_path=db_path)
    if frame is None or frame.empty:
        return {}
    frame = frame.copy()
    if "created_at" not in frame.columns:
        frame["created_at"] = ""
    if "id" not in frame.columns:
        frame["id"] = 0
    frame["_created"] = frame["created_at"].fillna("").astype(str)
    frame = frame.sort_values(["_created", "id"], kind="mergesort", na_position="last")
    earliest = {}
    for rec in frame.to_dict(orient="records"):
        game_id = _text(rec.get("game_id"))
        if game_id and game_id not in earliest:
            earliest[game_id] = rec
    return earliest


def _final_games(season, week, db_path):
    frame = load_games(season=season, week=week, db_path=db_path)
    finals = {}
    if frame is None or frame.empty:
        return finals
    for rec in frame.to_dict(orient="records"):
        game_id = _text(rec.get("game_id"))
        if not game_id:
            continue
        if _finite(rec.get("home_score")) is None or _finite(rec.get("away_score")) is None:
            continue
        finals[game_id] = rec
    return finals


def _single_snapshot(move):
    if not move:
        return True
    return (move.get("n_snapshots") or 0) < 2 or move.get("open_time") == move.get("close_time")


def _resolve_number(move, open_key, close_key, official, game_is_final):
    """Return ``(open, close, source)``. Official close is used only as a fallback."""
    if not move:
        return None, None, None
    open_line = _finite(move.get(open_key))
    close_line = _finite(move.get(close_key))
    source = "snapshot"
    if game_is_final and official is not None and open_line is not None:
        if close_line is None or _single_snapshot(move):
            close_line = float(official)
            source = "nfl_games"
    if open_line is None or close_line is None:
        return None, None, None
    return float(open_line), float(close_line), source


def _resolve_moneyline(move, official_row, game_is_final):
    if not move:
        return None
    open_devig = _finite(move.get("open_home_devig"))
    close_devig = _finite(move.get("close_home_devig"))
    source = "snapshot"
    if game_is_final and official_row is not None and open_devig is not None and (
        close_devig is None or _single_snapshot(move)
    ):
        official = _devig_home(official_row.get("home_moneyline"), official_row.get("away_moneyline"))
        if official is not None:
            close_devig = official
            source = "nfl_games"
    if open_devig is None or close_devig is None:
        return None
    return float(open_devig), float(close_devig), source


def _changed(open_line, close_line):
    return abs(float(close_line) - float(open_line)) > 1e-9


def _spread_lean(pred_margin, open_spread):
    edge = float(pred_margin) - (-float(open_spread))
    if edge > 1e-9:
        return "home"
    if edge < -1e-9:
        return "away"
    return None


def _spread_clv(lean, open_spread, close_spread):
    if lean == "home":
        return float(open_spread) - float(close_spread)
    if lean == "away":
        return float(close_spread) - float(open_spread)
    return None


def _total_lean(pred_total, open_total):
    edge = float(pred_total) - float(open_total)
    if edge > 1e-9:
        return "over"
    if edge < -1e-9:
        return "under"
    return None


def _total_clv(lean, open_total, close_total):
    if lean == "over":
        return float(close_total) - float(open_total)
    if lean == "under":
        return float(open_total) - float(close_total)
    return None


def _ml_clv(lean, open_home, close_home):
    if lean == "home":
        return float(close_home) - float(open_home)
    if lean == "away":
        return (1.0 - float(close_home)) - (1.0 - float(open_home))
    return None


def _matchup(row):
    away = row.get("away_team") or "?"
    home = row.get("home_team") or "?"
    return f"{away} @ {home}"


def _empty_market_summary():
    return {
        "games": 0,
        "avg_clv_points": None,
        "avg_clv_prob": None,
        "beat_close_rate": None,
        "moved_games": 0,
    }


def _summarize(details, point_key):
    """Aggregate CLV rows. ``point_key`` is ``clv_points`` or ``clv_prob``."""
    if not details:
        return _empty_market_summary()
    values = [row[point_key] for row in details if row.get(point_key) is not None]
    average = (sum(values) / len(values)) if values else None
    if point_key == "clv_points":
        avg_points, avg_prob = average, None
    else:
        avg_points, avg_prob = None, average
    beats = sum(1 for value in values if value > 1e-12)
    return {
        "games": len(details),
        "avg_clv_points": avg_points,
        "avg_clv_prob": avg_prob,
        "beat_close_rate": (beats / len(values)) if values else None,
        "moved_games": sum(1 for row in details if row.get("moved")),
    }


def _detail_base(game_id, pred, move, lean, close_source):
    home = _text((pred or {}).get("home_team")) or (move or {}).get("home_team")
    away = _text((pred or {}).get("away_team")) or (move or {}).get("away_team")
    return {
        "game_id": game_id,
        "season": _as_int((pred or {}).get("season")) or (move or {}).get("season"),
        "week": _as_int((pred or {}).get("week")) or (move or {}).get("week"),
        "home_team": home,
        "away_team": away,
        "matchup": _matchup({"home_team": home, "away_team": away}),
        "lean": lean,
        "close_source": close_source,
        "open_time": (move or {}).get("open_time"),
        "close_time": (move or {}).get("close_time"),
    }


def _default_ledger_path():
    from model.daily_bet_tracker import TRACKER_PATH
    return TRACKER_PATH


def _load_nfl_bets(ledger_path):
    path = ledger_path if ledger_path is not None else _default_ledger_path()
    if not path or not os.path.exists(path):
        return [], None
    try:
        with open(path, "r", encoding="utf-8") as handle:
            payload = json.load(handle)
    except (OSError, ValueError, json.JSONDecodeError) as exc:
        return [], f"{type(exc).__name__}: {exc}"
    bets = payload.get("bets") if isinstance(payload, dict) else payload
    if not isinstance(bets, list):
        return [], "ledger has no bets list"
    nfl_bets = []
    for bet in bets:
        if not isinstance(bet, dict):
            continue
        if str(bet.get("sport") or "").strip().lower() != "nfl":
            continue
        nfl_bets.append(bet)
    return nfl_bets, None


def _bet_game_id(bet):
    return _text(bet.get("nfl_game_id")) or _text(bet.get("game_id"))


def _team_token(value):
    text = _text(value)
    if not text:
        return None
    first = text.split()[0]
    return normalize_nfl_team_abbrev(first) or normalize_nfl_team_abbrev(text)


def _bet_side(bet, home, away):
    side = str(bet.get("side") or "").strip().lower()
    if side in ("home", "away", "over", "under"):
        return side
    pick = str(bet.get("pick_type") or "").strip().lower()
    if pick in ("over", "under"):
        return pick
    market = str(bet.get("bet_type") or "").strip().lower()
    selection = str(bet.get("selection") or "")
    if market == "total":
        lowered = selection.lower()
        if "under" in lowered:
            return "under"
        if "over" in lowered:
            return "over"
        return None
    team = _team_token(bet.get("team")) or _team_token(selection)
    if team and home and team == normalize_nfl_team_abbrev(home):
        return "home"
    if team and away and team == normalize_nfl_team_abbrev(away):
        return "away"
    return None


def _bet_taken_prob(bet):
    odds = _finite(bet.get("odds"))
    if odds is not None:
        try:
            return float(american_to_implied(odds))
        except ValueError:
            pass
    dec = _finite(bet.get("decimal_odds"))
    if dec is not None and dec > 1.0:
        return 1.0 / float(dec)
    return None


def _logged_bet_rows(bets, movement, snapshot_game_ids):
    rows = []
    for bet in bets:
        market = str(bet.get("bet_type") or "").strip().lower()
        if market not in MARKETS:
            continue
        game_id = _bet_game_id(bet)
        if not game_id or game_id not in snapshot_game_ids:
            continue
        move = movement.get((game_id, _MARKET_TYPE[market]))
        if not move:
            continue
        home = move.get("home_team")
        away = move.get("away_team")
        side = _bet_side(bet, home, away)
        if side is None:
            continue
        if market == "spread":
            line = _finite(bet.get("line"))
            close_spread = _finite(move.get("close_spread"))
            if line is None or close_spread is None or side not in ("home", "away"):
                continue
            # Ledger spread lines are the bettor's number (away +3 is stored as +3).
            if side == "home":
                clv_points = float(line) - float(close_spread)
                open_line = float(line)
            else:
                home_line = -float(line)
                clv_points = float(close_spread) - home_line
                open_line = home_line
            close_line = float(close_spread)
            clv_prob = None
        elif market == "total":
            line = _finite(bet.get("line"))
            close_total = _finite(move.get("close_total"))
            if line is None or close_total is None or side not in ("over", "under"):
                continue
            open_line = float(line)
            close_line = float(close_total)
            clv_points = _total_clv(side, open_line, close_line)
            clv_prob = None
        else:
            taken_prob = _bet_taken_prob(bet)
            close_devig = _finite(move.get("close_home_devig"))
            if taken_prob is None or close_devig is None or side not in ("home", "away"):
                continue
            open_line = float(taken_prob)
            close_line = float(close_devig) if side == "home" else 1.0 - float(close_devig)
            clv_points = None
            clv_prob = close_line - open_line
        value = clv_points if clv_points is not None else clv_prob
        if value is None:
            continue
        rows.append({
            "bet_id": _text(bet.get("bet_id")),
            "game_id": game_id,
            "matchup": _matchup(move),
            "selection": _text(bet.get("selection")),
            "bet_type": market,
            "side": side,
            "line": _finite(bet.get("line")),
            "open_line": open_line,
            "close_line": close_line,
            "clv_points": clv_points,
            "clv_prob": clv_prob,
            "moved": _changed(open_line, close_line),
            "beat_close": value > 1e-12,
        })
    return rows


def compute_clv_report(season=None, week=None, db_path=None, ledger_path=None):
    """Model CLV from the earliest prediction and the open-to-close line move.

    The close is the latest pre-game snapshot. When a game is already final in
    ``nfl_games`` and only the open was captured, that game's stored closing
    number is used instead. Logged ``sport="nfl"`` bets are scored against the
    same close when their game id appears in the snapshots.
    """
    movement_rows = compute_line_movement(season=season, week=week, db_path=db_path)
    movement = _index_movement(movement_rows)
    predictions = _earliest_predictions(season, week, db_path)
    finals = _final_games(season, week, db_path)
    snapshot_game_ids = {game_id for game_id, _market in movement}

    details = {market: [] for market in MARKETS}
    for game_id, pred in sorted(predictions.items()):
        final_row = finals.get(game_id)
        is_final = final_row is not None

        spread_move = movement.get((game_id, "spreads"))
        open_spread, close_spread, spread_source = _resolve_number(
            spread_move, "open_spread", "close_spread",
            _finite((final_row or {}).get("spread_line")) if is_final else None,
            is_final,
        )
        pred_margin = _finite(pred.get("pred_margin"))
        if open_spread is not None and pred_margin is not None:
            lean = _spread_lean(pred_margin, open_spread)
            clv_points = _spread_clv(lean, open_spread, close_spread)
            if lean and clv_points is not None:
                row = _detail_base(game_id, pred, spread_move, lean, spread_source)
                row.update({
                    "market": "spread",
                    "open_line": open_spread,
                    "close_line": close_spread,
                    "clv_points": clv_points,
                    "clv_prob": None,
                    "moved": _changed(open_spread, close_spread),
                    "beat_close": clv_points > 1e-12,
                    "pred_margin": pred_margin,
                })
                details["spread"].append(row)

        total_move = movement.get((game_id, "totals"))
        open_total, close_total, total_source = _resolve_number(
            total_move, "open_total", "close_total",
            _finite((final_row or {}).get("total_line")) if is_final else None,
            is_final,
        )
        pred_total = _finite(pred.get("pred_total"))
        if open_total is not None and pred_total is not None:
            lean = _total_lean(pred_total, open_total)
            clv_points = _total_clv(lean, open_total, close_total)
            if lean and clv_points is not None:
                row = _detail_base(game_id, pred, total_move, lean, total_source)
                row.update({
                    "market": "total",
                    "open_line": open_total,
                    "close_line": close_total,
                    "clv_points": clv_points,
                    "clv_prob": None,
                    "moved": _changed(open_total, close_total),
                    "beat_close": clv_points > 1e-12,
                    "pred_total": pred_total,
                })
                details["total"].append(row)

        ml_move = movement.get((game_id, "h2h"))
        resolved = _resolve_moneyline(ml_move, final_row if is_final else None, is_final)
        signal_a = _finite(pred.get("signal_a_home_prob"))
        if resolved is not None and signal_a is not None:
            open_home, close_home, ml_source = resolved
            lean = "home" if signal_a > open_home else "away"
            clv_prob = _ml_clv(lean, open_home, close_home)
            if clv_prob is not None:
                row = _detail_base(game_id, pred, ml_move, lean, ml_source)
                side_open = open_home if lean == "home" else 1.0 - open_home
                side_close = close_home if lean == "home" else 1.0 - close_home
                row.update({
                    "market": "moneyline",
                    "open_line": side_open,
                    "close_line": side_close,
                    "open_home_devig": open_home,
                    "close_home_devig": close_home,
                    "clv_points": None,
                    "clv_prob": clv_prob,
                    "moved": _changed(open_home, close_home),
                    "beat_close": clv_prob > 1e-12,
                    "signal_a_home_prob": signal_a,
                })
                details["moneyline"].append(row)

    bets, ledger_error = _load_nfl_bets(ledger_path)
    logged_rows = _logged_bet_rows(bets, movement, snapshot_game_ids)
    logged_by_market = {market: [row for row in logged_rows if row["bet_type"] == market] for market in MARKETS}

    seasons = [row.get("season") for row in movement_rows if row.get("season") is not None]
    weeks = [row.get("week") for row in movement_rows if row.get("week") is not None]
    return {
        "generated_at": _utc_now_iso(),
        "season": _as_int(season) if season is not None else _mode_int(seasons),
        "week": _as_int(week) if week is not None else _mode_int(weeks),
        "games_with_predictions": len(predictions),
        "games_with_snapshots": len(snapshot_game_ids),
        "markets": {
            "spread": _summarize(details["spread"], "clv_points"),
            "total": _summarize(details["total"], "clv_points"),
            "moneyline": _summarize(details["moneyline"], "clv_prob"),
        },
        "details": details,
        "logged_bets": {
            "ledger_path": ledger_path if ledger_path is not None else _default_ledger_path(),
            "ledger_error": ledger_error,
            "nfl_bets_in_ledger": len(bets),
            "matched": len(logged_rows),
            "markets": {
                "spread": _summarize(logged_by_market["spread"], "clv_points"),
                "total": _summarize(logged_by_market["total"], "clv_points"),
                "moneyline": _summarize(logged_by_market["moneyline"], "clv_prob"),
            },
            "rows": logged_rows,
        },
    }


def _fmt_num(value, signed=False, digits=2):
    number = _finite(value)
    if number is None:
        return "—"
    text = f"{number:.{digits}f}"
    if "." in text:
        text = text.rstrip("0").rstrip(".")
    if text in ("-0", "+0", ""):
        text = "0"
    if signed and not text.startswith("-") and text != "0":
        text = f"+{text}"
    if signed and text == "0":
        return "0"
    return text


def _fmt_pct(value, signed=False):
    number = _finite(value)
    if number is None:
        return "—"
    return f"{number:+.1%}" if signed else f"{number:.1%}"


def _fmt_rate(value):
    number = _finite(value)
    if number is None:
        return "—"
    return f"{number:.0%}"


def _market_heading(summary, kind):
    games = summary.get("games") or 0
    moved = summary.get("moved_games") or 0
    if kind == "prob":
        avg = f"avg CLV {_fmt_pct(summary.get('avg_clv_prob'), signed=True)}"
    else:
        avg = f"avg CLV {_fmt_num(summary.get('avg_clv_points'), signed=True)} pts"
    noun = "game" if games == 1 else "games"
    return f"{games} {noun} · {avg} · beat close {_fmt_rate(summary.get('beat_close_rate'))} · {moved} moved"


def _append_table(lines, headers, body_rows):
    lines.append("| " + " | ".join(headers) + " |")
    lines.append("| " + " | ".join("---" for _ in headers) + " |")
    if not body_rows:
        lines.append("| " + " | ".join("—" for _ in headers) + " |")
        return
    for body in body_rows:
        lines.append("| " + " | ".join(body) + " |")


def render_clv_report_markdown(report):
    """Plain markdown for the CLV report. Positive CLV beat the close."""
    report = report or {}
    season = report.get("season")
    week = report.get("week")
    title_bits = ["NFL Odds & CLV"]
    if season is not None and week is not None:
        title_bits.append(f"{season} Week {week}")
    elif season is not None:
        title_bits.append(str(season))
    lines = [
        "# " + " — ".join(title_bits),
        "",
        "Positive CLV means the close moved toward the side the model (or the logged bet) took.",
        "",
    ]
    markets = report.get("markets") or {}
    details = report.get("details") or {}
    sections = (
        ("Spread", "spread", "points"),
        ("Total", "total", "points"),
        ("Moneyline", "moneyline", "prob"),
    )
    for title, key, kind in sections:
        summary = markets.get(key) or _empty_market_summary()
        lines.append(f"## {title}")
        lines.append("")
        lines.append(_market_heading(summary, kind))
        lines.append("")
        rows = []
        for item in details.get(key) or []:
            if kind == "prob":
                clv = _fmt_pct(item.get("clv_prob"), signed=True)
                open_line = _fmt_pct(item.get("open_line"))
                close_line = _fmt_pct(item.get("close_line"))
            else:
                clv = _fmt_num(item.get("clv_points"), signed=True)
                open_line = _fmt_num(item.get("open_line"), signed=(key == "spread"))
                close_line = _fmt_num(item.get("close_line"), signed=(key == "spread"))
            rows.append([
                item.get("matchup") or item.get("game_id") or "—",
                str(item.get("lean") or "—"),
                open_line,
                close_line,
                clv,
            ])
        _append_table(lines, ["Game", "Lean", "Open", "Close", "CLV"], rows)
        lines.append("")

    logged = report.get("logged_bets") or {}
    lines.append("## Logged NFL bets")
    lines.append("")
    if logged.get("ledger_error"):
        lines.append(f"Ledger could not be read ({logged['ledger_error']}).")
        lines.append("")
    matched = logged.get("matched") or 0
    logged_markets = logged.get("markets") or {}
    parts = [f"{matched} matched"]
    for key, label, kind in (
        ("spread", "spread", "points"),
        ("total", "total", "points"),
        ("moneyline", "moneyline", "prob"),
    ):
        summary = logged_markets.get(key) or _empty_market_summary()
        if not summary.get("games"):
            continue
        if kind == "prob":
            parts.append(f"{label} {_fmt_pct(summary.get('avg_clv_prob'), signed=True)}")
        else:
            parts.append(f"{label} {_fmt_num(summary.get('avg_clv_points'), signed=True)} pts")
    lines.append(" · ".join(parts))
    lines.append("")
    body = []
    for item in logged.get("rows") or []:
        if item.get("clv_prob") is not None and item.get("clv_points") is None:
            clv = _fmt_pct(item.get("clv_prob"), signed=True)
            taken = _fmt_pct(item.get("open_line"))
            close = _fmt_pct(item.get("close_line"))
        else:
            clv = _fmt_num(item.get("clv_points"), signed=True)
            signed = item.get("bet_type") == "spread"
            taken = _fmt_num(item.get("line") if item.get("line") is not None else item.get("open_line"), signed=signed)
            close = _fmt_num(item.get("close_line"), signed=signed)
        body.append([
            item.get("selection") or item.get("bet_id") or item.get("matchup") or "—",
            str(item.get("bet_type") or "—"),
            str(item.get("side") or "—"),
            taken,
            close,
            clv,
        ])
    _append_table(lines, ["Bet", "Market", "Side", "Taken", "Close", "CLV"], body)
    lines.append("")
    return "\n".join(lines).rstrip() + "\n"


def _json_default(value):
    number = _finite(value)
    if number is not None and not isinstance(value, (int, float, bool)):
        return number
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return str(value)


def _print_capture_summary(summary):
    print(
        f"Snapshot {summary.get('snapshot_time')} · "
        f"season {summary.get('season')} week {summary.get('week')} · "
        f"{summary.get('games_captured')} games · "
        f"{summary.get('odds_rows_saved')} odds rows · "
        f"{summary.get('predictions_saved')} predictions · "
        f"{summary.get('prop_rows_saved', 0)} prop rows · "
        f"{summary.get('prop_predictions_saved', 0)} prop predictions · "
        f"{summary.get('reception_pairs_saved', 0)} paired receptions · "
        f"PropLine {summary.get('propline', {})} · "
        f"{summary.get('live_rows_skipped')} live rows skipped"
    )


def main(argv=None):
    """CLI: capture today's pre-game snapshot and/or print the CLV report."""
    parser = argparse.ArgumentParser(description="NFL daily odds snapshot and CLV tracker")
    parser.add_argument("--capture", action="store_true", help="Save a pre-game odds snapshot (default)")
    parser.add_argument("--report", action="store_true", help="Print opening-line CLV")
    parser.add_argument("--no-predictions", action="store_true", help="Skip model scoring on capture")
    parser.add_argument("--with-props", action="store_true", help="Also capture pre-game player prop snapshots on capture")
    parser.add_argument("--season", type=int, default=None)
    parser.add_argument("--week", type=int, default=None)
    parser.add_argument("--json", action="store_true", help="Print JSON instead of text")
    parser.add_argument("--quiet", action="store_true", help="One-line summaries only")
    parser.add_argument("--db-path", default=None, help="SQLite path (default: data/nfl_model.db)")
    args = parser.parse_args(argv)

    do_capture = args.capture or not args.report
    do_report = args.report
    summary = None
    report = None
    if do_capture:
        summary = capture_nfl_odds_snapshot(
            season=args.season,
            week=args.week,
            with_predictions=not args.no_predictions,
            db_path=args.db_path,
            with_props=args.with_props,
        )
    if do_report:
        report = compute_clv_report(season=args.season, week=args.week, db_path=args.db_path)

    if args.json:
        if do_capture and do_report:
            payload = {"capture": summary, "report": report}
        elif do_capture:
            payload = summary
        else:
            payload = report
        print(json.dumps(payload, indent=2, default=_json_default))
        return 0

    if do_capture and summary is not None:
        _print_capture_summary(summary)
    if do_report and report is not None:
        if args.quiet:
            markets = report.get("markets") or {}
            bits = []
            for key, kind in (("spread", "points"), ("total", "points"), ("moneyline", "prob")):
                bits.append(f"{key} {_market_heading(markets.get(key) or {}, kind)}")
            print("CLV " + " | ".join(bits))
        else:
            print(render_clv_report_markdown(report), end="")
    return 0


if __name__ == "__main__":
    sys.exit(main())
