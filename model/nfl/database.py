"""
SQLite storage for the NFL model (separate from the NBA ``betting_model.db``).

Default path: ``config.NFL_DATABASE_PATH`` (``data/nfl_model.db``). Every public
helper accepts ``conn=`` (reuse an open connection) or ``db_path=`` (open a
specific file, e.g. a temp DB in unit tests).

SPREAD SIGN CONVENTION (read this before touching any spread column!)
---------------------------------------------------------------------
``nfl_games.spread_line`` and ``nfl_odds_snapshots.spread_point`` are stored in
the **standard sportsbook HOME-spread convention**: NEGATIVE when the home team
is favored. ``-3.5`` means "home -3.5" (home must win by 4+ to cover); ``+2.5``
means home is a 2.5-point underdog. This matches ESPN/DraftKings feeds.

NOTE: nflverse ``games.csv`` publishes ``spread_line`` as a POSITIVE number when
the home team is favored (expected home margin). Ingestion code MUST negate it
(``spread_line = -nflverse_spread_line``) before calling :func:`upsert_games`.

``result`` = home_score - away_score (home margin); ``total`` = combined points.
"""
from contextlib import contextmanager
from datetime import datetime, timezone
import math
import os
import sqlite3
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
import config  # noqa: E402
from model.nfl.config import normalize_nfl_team_abbrev  # noqa: E402

_INITIALIZED_DBS = set()

_TABLE_DDLS = (
    """CREATE TABLE IF NOT EXISTS nfl_games (
        game_id TEXT PRIMARY KEY, season INTEGER, week INTEGER, game_type TEXT,
        gameday TEXT, gametime TEXT, weekday TEXT, home_team TEXT, away_team TEXT,
        home_score INTEGER, away_score INTEGER, result INTEGER, total INTEGER,
        overtime INTEGER, home_rest INTEGER, away_rest INTEGER,
        home_moneyline REAL, away_moneyline REAL,
        spread_line REAL, home_spread_odds REAL, away_spread_odds REAL,
        total_line REAL, over_odds REAL, under_odds REAL,
        div_game INTEGER, roof TEXT, surface TEXT, temp REAL, wind REAL,
        stadium TEXT, location TEXT,
        home_qb_id TEXT, home_qb_name TEXT, away_qb_id TEXT, away_qb_name TEXT,
        home_coach TEXT, away_coach TEXT, espn_event_id TEXT,
        updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
    )""",
    """CREATE TABLE IF NOT EXISTS nfl_team_week_stats (
        id INTEGER PRIMARY KEY AUTOINCREMENT, game_id TEXT, season INTEGER, week INTEGER,
        team TEXT, opponent TEXT, is_home INTEGER, plays INTEGER,
        off_epa_per_play REAL, def_epa_per_play REAL,
        off_pass_epa REAL, def_pass_epa REAL, off_rush_epa REAL, def_rush_epa REAL,
        early_down_off_epa REAL, early_down_def_epa REAL,
        off_success_rate REAL, def_success_rate REAL,
        off_explosive_rate REAL, def_explosive_rate REAL,
        off_rz_td_rate REAL, def_rz_td_rate REAL,
        off_sack_rate REAL, def_sack_rate REAL, st_epa REAL,
        off_turnovers INTEGER, def_turnovers INTEGER,
        fumbles_lost INTEGER, fumbles_recovered INTEGER,
        interceptions_thrown INTEGER, interceptions_forced INTEGER,
        pass_rate REAL, neutral_plays INTEGER, points_scored INTEGER, points_allowed INTEGER,
        updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
        UNIQUE(game_id, team)
    )""",
    """CREATE TABLE IF NOT EXISTS nfl_qb_week_stats (
        id INTEGER PRIMARY KEY AUTOINCREMENT, game_id TEXT, season INTEGER, week INTEGER,
        team TEXT, player_id TEXT, player_name TEXT,
        dropbacks INTEGER, attempts INTEGER, completions INTEGER, pass_yards REAL,
        pass_tds INTEGER, interceptions INTEGER, sacks INTEGER,
        pass_epa_per_play REAL, rush_epa_per_play REAL, total_qb_epa REAL,
        cpoe REAL, air_yards_per_att REAL, is_starter INTEGER,
        updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
        UNIQUE(game_id, player_id)
    )""",
    """CREATE TABLE IF NOT EXISTS nfl_injuries (
        id INTEGER PRIMARY KEY AUTOINCREMENT, season INTEGER, week INTEGER, team TEXT,
        player_id TEXT, player_name TEXT, position TEXT, report_status TEXT,
        practice_status TEXT, primary_injury TEXT, date_modified TEXT,
        UNIQUE(season, week, team, player_name)
    )""",
    """CREATE TABLE IF NOT EXISTS nfl_odds_snapshots (
        id INTEGER PRIMARY KEY AUTOINCREMENT, game_id TEXT, espn_event_id TEXT,
        season INTEGER, week INTEGER, snapshot_time TEXT, home_team TEXT, away_team TEXT,
        bookmaker TEXT, market_type TEXT, home_price REAL, away_price REAL,
        spread_point REAL, total_point REAL, home_implied_prob REAL, away_implied_prob REAL,
        UNIQUE(game_id, bookmaker, market_type, snapshot_time)
    )""",
    """CREATE TABLE IF NOT EXISTS nfl_predictions (
        id INTEGER PRIMARY KEY AUTOINCREMENT, game_id TEXT, season INTEGER, week INTEGER,
        home_team TEXT, away_team TEXT, pred_margin REAL, pred_total REAL,
        signal_a_home_prob REAL, signal_b_home_prob REAL, consensus_home_prob REAL,
        model_version TEXT, created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
        feature_hash TEXT, market_spread REAL, market_total REAL,
        market_home_prob REAL, source TEXT DEFAULT 'live',
        consensus_margin REAL, consensus_total REAL
    )""",
    """CREATE TABLE IF NOT EXISTS nfl_feature_schemas (
        schema_hash TEXT PRIMARY KEY, columns_json TEXT
    )""",
    """CREATE TABLE IF NOT EXISTS nfl_feature_sets (
        feature_hash TEXT PRIMARY KEY, schema_hash TEXT, values_json TEXT
    )""",
    """CREATE TABLE IF NOT EXISTS nfl_prop_predictions (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        source TEXT DEFAULT 'live', model_version TEXT,
        created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
        game_id TEXT, season INTEGER, week INTEGER,
        player_id TEXT, player_name TEXT, team TEXT, opponent TEXT, position TEXT,
        prop_type TEXT, line REAL, line_kind TEXT DEFAULT 'book', over_only INTEGER,
        over_price REAL, under_price REAL,
        odds_estimated INTEGER, proj_mean REAL, proj_median REAL, proj_std REAL,
        p_over REAL, p_under REAL, p_push REAL,
        min_profitable_over_odds REAL, min_profitable_under_odds REAL,
        feature_hash TEXT,
        UNIQUE(source, game_id, player_id, prop_type, line, created_at)
    )""",
    """CREATE TABLE IF NOT EXISTS nfl_player_week_stats (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        game_id TEXT, season INTEGER, week INTEGER, season_type TEXT,
        player_id TEXT, player_name TEXT, player_display_name TEXT,
        position TEXT, position_group TEXT, team TEXT, opponent TEXT,
        espn_id TEXT, pfr_id TEXT,
        completions INTEGER, attempts INTEGER, passing_yards REAL,
        passing_tds INTEGER, interceptions INTEGER, sacks_suffered INTEGER,
        passing_air_yards REAL, passing_yards_after_catch REAL,
        passing_epa REAL, passing_cpoe REAL, pacr REAL,
        carries INTEGER, rushing_yards REAL, rushing_tds INTEGER,
        rushing_fumbles_lost INTEGER, rushing_first_downs INTEGER, rushing_epa REAL,
        targets INTEGER, receptions INTEGER, receiving_yards REAL,
        receiving_tds INTEGER, receiving_fumbles_lost INTEGER,
        receiving_air_yards REAL, receiving_yards_after_catch REAL,
        receiving_first_downs INTEGER, receiving_epa REAL, racr REAL,
        target_share REAL, air_yards_share REAL, wopr REAL,
        anytime_tds INTEGER, special_teams_tds INTEGER,
        offense_snaps REAL, offense_pct REAL, st_snaps REAL, st_pct REAL,
        ngs_avg_time_to_throw REAL, ngs_cpoe REAL, ngs_aggressiveness REAL,
        ngs_rush_yards_over_expected REAL, ngs_pct_8_defenders REAL,
        ngs_avg_separation REAL, ngs_avg_cushion REAL, ngs_avg_yac_above_exp REAL,
        updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
        UNIQUE(game_id, player_id)
    )""",
    """CREATE TABLE IF NOT EXISTS nfl_player_roster_map (
        id INTEGER PRIMARY KEY AUTOINCREMENT, season INTEGER, gsis_id TEXT,
        espn_id TEXT, pfr_id TEXT, full_name TEXT, norm_name TEXT,
        position TEXT, team TEXT, depth_chart_position TEXT,
        updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
        UNIQUE(season, gsis_id)
    )""",
    """CREATE TABLE IF NOT EXISTS nfl_prop_snapshots (
        id INTEGER PRIMARY KEY AUTOINCREMENT, game_id TEXT, espn_event_id TEXT,
        season INTEGER, week INTEGER, snapshot_time TEXT,
        player_id TEXT, espn_player_id TEXT, player_name TEXT,
        team TEXT, opponent TEXT, position TEXT,
        bookmaker TEXT, prop_type TEXT, is_alternate INTEGER, line REAL,
        open_line REAL, over_price REAL, under_price REAL,
        odds_estimated INTEGER, over_implied_prob REAL, under_implied_prob REAL,
        last_updated TEXT,
        UNIQUE(game_id, bookmaker, player_id, prop_type, line, is_alternate, snapshot_time)
    )""",
)

_INDEX_DDLS = (
    "CREATE INDEX IF NOT EXISTS idx_nfl_games_season_week ON nfl_games(season, week)",
    "CREATE INDEX IF NOT EXISTS idx_nfl_games_home ON nfl_games(home_team, season, week)",
    "CREATE INDEX IF NOT EXISTS idx_nfl_games_away ON nfl_games(away_team, season, week)",
    "CREATE INDEX IF NOT EXISTS idx_nfl_tws_season_week ON nfl_team_week_stats(season, week)",
    "CREATE INDEX IF NOT EXISTS idx_nfl_tws_team ON nfl_team_week_stats(team, season, week)",
    "CREATE INDEX IF NOT EXISTS idx_nfl_tws_game ON nfl_team_week_stats(game_id)",
    "CREATE INDEX IF NOT EXISTS idx_nfl_qbws_season_week ON nfl_qb_week_stats(season, week)",
    "CREATE INDEX IF NOT EXISTS idx_nfl_qbws_team ON nfl_qb_week_stats(team, season, week)",
    "CREATE INDEX IF NOT EXISTS idx_nfl_qbws_game ON nfl_qb_week_stats(game_id)",
    "CREATE INDEX IF NOT EXISTS idx_nfl_qbws_player ON nfl_qb_week_stats(player_id, season, week)",
    "CREATE INDEX IF NOT EXISTS idx_nfl_inj_season_week ON nfl_injuries(season, week)",
    "CREATE INDEX IF NOT EXISTS idx_nfl_inj_team ON nfl_injuries(team, season, week)",
    "CREATE INDEX IF NOT EXISTS idx_nfl_odds_season_week ON nfl_odds_snapshots(season, week)",
    "CREATE INDEX IF NOT EXISTS idx_nfl_odds_game ON nfl_odds_snapshots(game_id, market_type)",
    "CREATE INDEX IF NOT EXISTS idx_nfl_pred_season_week ON nfl_predictions(season, week)",
    "CREATE INDEX IF NOT EXISTS idx_nfl_pred_game ON nfl_predictions(game_id)",
    "CREATE INDEX IF NOT EXISTS idx_nfl_pws_season_week ON nfl_player_week_stats(season, week)",
    "CREATE INDEX IF NOT EXISTS idx_nfl_pws_player ON nfl_player_week_stats(player_id, season, week)",
    "CREATE INDEX IF NOT EXISTS idx_nfl_pws_team ON nfl_player_week_stats(team, season, week)",
    "CREATE INDEX IF NOT EXISTS idx_nfl_pws_position ON nfl_player_week_stats(position, season, week)",
    "CREATE INDEX IF NOT EXISTS idx_nfl_pws_game ON nfl_player_week_stats(game_id)",
    "CREATE INDEX IF NOT EXISTS idx_nfl_prm_espn ON nfl_player_roster_map(espn_id)",
    "CREATE INDEX IF NOT EXISTS idx_nfl_prm_gsis ON nfl_player_roster_map(gsis_id)",
    "CREATE INDEX IF NOT EXISTS idx_nfl_prm_pfr ON nfl_player_roster_map(pfr_id)",
    "CREATE INDEX IF NOT EXISTS idx_nfl_prm_season_team ON nfl_player_roster_map(season, team)",
    "CREATE INDEX IF NOT EXISTS idx_nfl_props_season_week ON nfl_prop_snapshots(season, week)",
    "CREATE INDEX IF NOT EXISTS idx_nfl_props_game_prop ON nfl_prop_snapshots(game_id, prop_type)",
    "CREATE INDEX IF NOT EXISTS idx_nfl_props_player_prop ON nfl_prop_snapshots(player_id, prop_type)",
    "CREATE INDEX IF NOT EXISTS idx_nfl_prop_pred_season_week ON nfl_prop_predictions(season, week)",
    "CREATE INDEX IF NOT EXISTS idx_nfl_prop_pred_game_player ON nfl_prop_predictions(game_id, player_id, prop_type)",
)

# Milestone 5-A: columns added to pre-existing ``nfl_predictions`` tables.
# ``source`` defaults to 'live' so rows written before this migration (all of
# which were live captures) are labelled correctly.
_PREDICTION_MIGRATION_COLUMNS = (
    ("feature_hash", "TEXT"),
    ("market_spread", "REAL"),
    ("market_total", "REAL"),
    ("market_home_prob", "REAL"),
    ("consensus_margin", "REAL"),
    ("consensus_total", "REAL"),
    ("source", "TEXT DEFAULT 'live'"),
)
_PROP_PREDICTION_MIGRATION_COLUMNS = (
    ("feature_hash", "TEXT"),
    ("line_kind", "TEXT DEFAULT 'book'"),
    ("over_only", "INTEGER"),
)

# Conflict keys for upserts
_CONFLICT_KEYS = {
    "nfl_games": ("game_id",),
    "nfl_team_week_stats": ("game_id", "team"),
    "nfl_qb_week_stats": ("game_id", "player_id"),
    "nfl_injuries": ("season", "week", "team", "player_name"),
    "nfl_odds_snapshots": ("game_id", "bookmaker", "market_type", "snapshot_time"),
    "nfl_player_week_stats": ("game_id", "player_id"),
    "nfl_player_roster_map": ("season", "gsis_id"),
    "nfl_prop_snapshots": ("game_id", "bookmaker", "player_id", "prop_type", "line", "is_alternate", "snapshot_time"),
}

# Columns holding team abbreviations that are normalized to canonical nflverse codes
_TEAM_COLUMNS = ("home_team", "away_team", "team", "opponent")


# ---------------------------------------------------------------------------
# Connection management
# ---------------------------------------------------------------------------
def _resolve_path(db_path=None):
    return db_path or config.NFL_DATABASE_PATH


def get_connection(db_path=None):
    """Open a connection to the NFL DB, creating schema once per database path.

    The cache key is the absolute path. If the file was removed after an earlier
    connection in this process, the schema is created again.
    """
    path = _resolve_path(db_path)
    missing = False
    if path != ":memory:":
        path = os.path.abspath(path)
        os.makedirs(os.path.dirname(path), exist_ok=True)
        missing = not os.path.exists(path)
    conn = sqlite3.connect(path)
    if path == ":memory:" or missing or path not in _INITIALIZED_DBS:
        create_tables(conn)
        if path != ":memory:":
            _INITIALIZED_DBS.add(path)
    return conn


@contextmanager
def _db_session(conn=None, db_path=None):
    """Yield an existing connection or open and guarantee-close a new one."""
    owns = conn is None
    if owns:
        conn = get_connection(db_path)
    try:
        yield conn
    finally:
        if owns:
            conn.close()


def create_tables(conn):
    """Idempotently create all NFL tables, pragmas, and indexes."""
    cursor = conn.cursor()
    cursor.execute("PRAGMA journal_mode=WAL")
    cursor.execute("PRAGMA synchronous=NORMAL")
    for ddl in _TABLE_DDLS:
        cursor.execute(ddl)
    for table, migrations in (
        ("nfl_predictions", _PREDICTION_MIGRATION_COLUMNS),
        ("nfl_prop_predictions", _PROP_PREDICTION_MIGRATION_COLUMNS),
    ):
        existing = {r[1] for r in cursor.execute(f"PRAGMA table_info({table})").fetchall()}
        for col, col_type in migrations:
            if col in existing:
                continue
            try:
                cursor.execute(f"ALTER TABLE {table} ADD COLUMN {col} {col_type}")
            except sqlite3.OperationalError as exc:
                if "duplicate column name" not in str(exc):
                    raise
    for idx_ddl in _INDEX_DDLS:
        cursor.execute(idx_ddl)
    conn.commit()


def _table_columns(conn, table):
    return [r[1] for r in conn.execute(f"PRAGMA table_info({table})").fetchall()]


# ---------------------------------------------------------------------------
# Row normalization
# ---------------------------------------------------------------------------
def _clean_value(value):
    """Convert pandas/numpy scalars and NaN/NaT to plain Python / None for sqlite."""
    if value is None or value is pd.NaT:
        return None
    if isinstance(value, pd.Timestamp):
        return value.isoformat()
    if isinstance(value, np.generic):
        value = value.item()
    if isinstance(value, float) and not math.isfinite(value):
        return None
    try:
        if pd.isna(value) is True:
            return None
    except (TypeError, ValueError):
        pass
    return value


def _to_records(rows):
    """Accept a DataFrame, a single dict, or an iterable of dicts."""
    if rows is None:
        return []
    if isinstance(rows, pd.DataFrame):
        return rows.to_dict(orient="records")
    if isinstance(rows, dict):
        return [rows]
    return list(rows)


def _normalize_record(record, allowed_cols):
    out = {}
    for key, value in record.items():
        if key not in allowed_cols or key in ("id", "updated_at", "created_at"):
            continue
        value = _clean_value(value)
        if key in _TEAM_COLUMNS and value is not None:
            value = normalize_nfl_team_abbrev(value) or str(value).strip().upper()
        out[key] = value
    return out


def _upsert(table, rows, conn=None, db_path=None):
    """INSERT ... ON CONFLICT DO UPDATE for each record. Returns row count written."""
    records = _to_records(rows)
    if not records:
        return 0
    keys = _CONFLICT_KEYS[table]
    with _db_session(conn, db_path) as c:
        if not _table_columns(c, table):
            create_tables(c)
        allowed = set(_table_columns(c, table))
        has_updated_at = "updated_at" in allowed
        written = 0
        for record in records:
            rec = _normalize_record(record, allowed)
            missing = [k for k in keys if rec.get(k) is None]
            if missing:
                raise ValueError(f"{table}: missing conflict key(s) {missing} in record {record!r}")
            cols = list(rec.keys())
            placeholders = ", ".join("?" for _ in cols)
            update_cols = [col for col in cols if col not in keys]
            set_clause = ", ".join(f"{col}=excluded.{col}" for col in update_cols)
            if has_updated_at:
                set_clause = f"{set_clause}, updated_at=CURRENT_TIMESTAMP" if set_clause else "updated_at=CURRENT_TIMESTAMP"
            conflict = ", ".join(keys)
            if set_clause:
                sql = (f"INSERT INTO {table} ({', '.join(cols)}) VALUES ({placeholders}) "
                       f"ON CONFLICT({conflict}) DO UPDATE SET {set_clause}")
            else:
                sql = (f"INSERT INTO {table} ({', '.join(cols)}) VALUES ({placeholders}) "
                       f"ON CONFLICT({conflict}) DO NOTHING")
            c.execute(sql, [rec[col] for col in cols])
            written += 1
        c.commit()
    return written


# ---------------------------------------------------------------------------
# Upsert / save helpers
# ---------------------------------------------------------------------------
def upsert_games(games, conn=None, db_path=None):
    """Upsert schedule/result rows into ``nfl_games`` (keyed by ``game_id``).

    ``spread_line`` must already be in sportsbook home-spread convention
    (negative = home favored). ``result``/``total`` are derived from scores
    when omitted.
    """
    records = []
    for rec in _to_records(games):
        rec = dict(rec)
        hs, as_ = _clean_value(rec.get("home_score")), _clean_value(rec.get("away_score"))
        if hs is not None and as_ is not None:
            if _clean_value(rec.get("result")) is None:
                rec["result"] = int(hs) - int(as_)
            if _clean_value(rec.get("total")) is None:
                rec["total"] = int(hs) + int(as_)
        records.append(rec)
    return _upsert("nfl_games", records, conn, db_path)


def upsert_team_week_stats(stats, conn=None, db_path=None):
    """Upsert per-team per-game efficiency rows (keyed by ``game_id, team``)."""
    return _upsert("nfl_team_week_stats", stats, conn, db_path)


def upsert_qb_week_stats(stats, conn=None, db_path=None):
    """Upsert per-QB per-game rows (keyed by ``game_id, player_id``)."""
    return _upsert("nfl_qb_week_stats", stats, conn, db_path)


def upsert_player_week_stats(stats, conn=None, db_path=None):
    """Upsert per-player per-game rows (keyed by ``game_id, player_id``)."""
    return _upsert("nfl_player_week_stats", stats, conn, db_path)


def upsert_player_roster_map(rows, conn=None, db_path=None):
    """Upsert roster ID-map rows (keyed by ``season, gsis_id``)."""
    return _upsert("nfl_player_roster_map", rows, conn, db_path)


def upsert_injuries(injuries, conn=None, db_path=None):
    """Upsert injury report rows (keyed by ``season, week, team, player_name``)."""
    return _upsert("nfl_injuries", injuries, conn, db_path)


def _american_to_implied(price):
    price = _clean_value(price)
    if price is None:
        return None
    price = float(price)
    # Match key_numbers.american_to_decimal: |price| < 100 is not American odds.
    if not math.isfinite(price) or abs(price) < 100:
        return None
    return -price / (-price + 100.0) if price < 0 else 100.0 / (price + 100.0)


def save_odds_snapshots(snapshots, conn=None, db_path=None):
    """Save odds snapshots (``spread_point`` in home-spread convention).

    ``snapshot_time`` defaults to the current UTC time (ISO-8601) and raw
    implied probabilities are derived from prices when not supplied.
    """
    now = datetime.now(timezone.utc).isoformat(timespec="seconds")
    records = []
    for rec in _to_records(snapshots):
        rec = dict(rec)
        if _clean_value(rec.get("snapshot_time")) is None:
            rec["snapshot_time"] = now
        if _clean_value(rec.get("home_implied_prob")) is None:
            rec["home_implied_prob"] = _american_to_implied(rec.get("home_price"))
        if _clean_value(rec.get("away_implied_prob")) is None:
            rec["away_implied_prob"] = _american_to_implied(rec.get("away_price"))
        records.append(rec)
    return _upsert("nfl_odds_snapshots", records, conn, db_path)


def _norm_int_flag(value, default=0):
    """Normalize a boolean-ish flag to int ``0``/``1`` (``default`` when missing)."""
    value = _clean_value(value)
    if value is None:
        return int(default)
    if isinstance(value, bool):
        return int(value)
    if isinstance(value, (int, float)):
        return 1 if value else 0
    text = str(value).strip().lower()
    if text in ("1", "true", "t", "yes", "y"):
        return 1
    if text in ("0", "false", "f", "no", "n", ""):
        return 0
    try:
        return 1 if float(text) else 0
    except (TypeError, ValueError):
        return int(default)


def _canonical_binary_td_line(prop_type):
    """Canonical line for binary touchdown props, or ``None`` if not binary-TD.

    SQLite ``UNIQUE`` treats ``NULL != NULL``, so binary TD props (which have
    no natural line) are assigned a canonical threshold line: ``Anytime TD``
    -> ``0.5``, ``2+ TDs`` -> ``1.5``, ``3+ TDs`` -> ``2.5``. This lets the
    ``UNIQUE(game_id, bookmaker, player_id, prop_type, line, is_alternate,
    snapshot_time)`` constraint deduplicate them cleanly on upsert.
    """
    if prop_type is None:
        return None
    pt = str(prop_type).strip().lower()
    if not pt:
        return None
    # Anchor strictly to TD prop types: e.g. "Receptions 13+" / "Receptions 2+"
    # must never be treated as a binary TD line.
    if "td" not in pt and "touchdown" not in pt:
        return None
    if "3+" in pt or "3 or more" in pt:
        return 2.5
    if "2+" in pt or "2 or more" in pt:
        return 1.5
    if "anytime" in pt:
        return 0.5
    return None


def save_prop_snapshots(snapshots, conn=None, db_path=None):
    """Save player-prop snapshots.

    ``snapshot_time`` defaults to the current UTC time (ISO-8601,
    ``timespec="seconds"``) and raw implied probabilities are derived from the
    over/under prices when not supplied. ``is_alternate`` and
    ``odds_estimated`` are normalized to ``0``/``1``. For binary TD props with
    no ``line`` (``Anytime TD`` / ``2+ TDs`` / ``3+ TDs``), the canonical
    threshold line (``0.5`` / ``1.5`` / ``2.5``) is assigned so the UNIQUE
    constraint deduplicates cleanly (SQLite ``NULL != NULL``).
    """
    now = datetime.now(timezone.utc).isoformat(timespec="seconds")
    records = []
    for rec in _to_records(snapshots):
        rec = dict(rec)
        cleaned_time = _clean_value(rec.get("snapshot_time"))
        if cleaned_time is None:
            rec["snapshot_time"] = now
        elif not isinstance(cleaned_time, str):
            rec["snapshot_time"] = (
                cleaned_time.isoformat(timespec="seconds")
                if hasattr(cleaned_time, "isoformat")
                else str(cleaned_time)
            )
        if _clean_value(rec.get("line")) is None:
            canonical = _canonical_binary_td_line(rec.get("prop_type"))
            if canonical is not None:
                rec["line"] = canonical
        if _clean_value(rec.get("over_implied_prob")) is None:
            rec["over_implied_prob"] = _american_to_implied(rec.get("over_price"))
        if _clean_value(rec.get("under_implied_prob")) is None:
            rec["under_implied_prob"] = _american_to_implied(rec.get("under_price"))
        rec["is_alternate"] = _norm_int_flag(rec.get("is_alternate"), default=0)
        rec["odds_estimated"] = _norm_int_flag(rec.get("odds_estimated"), default=0)
        # An explicit ``line`` is kept as supplied, but normalize integral
        # floats coming from pandas so 0.5 stays 0.5 etc. via _clean_value in _upsert.
        records.append(rec)
    return _upsert("nfl_prop_snapshots", records, conn, db_path)


def _round_features(features):
    """Round numeric feature values to 4 dp for compact JSON storage."""
    out = {}
    for key, value in (features or {}).items():
        value = _clean_value(value)
        if isinstance(value, bool):
            out[str(key)] = int(value)
        elif isinstance(value, (int, float)):
            out[str(key)] = round(float(value), 4)
        elif value is not None:
            out[str(key)] = value
    return out


def serialize_features_json(features):
    """Compact JSON string of model-input features (rounded to 4 dp), or None."""
    if features is None:
        return None
    if isinstance(features, str):
        return features or None
    import json as _json

    rounded = _round_features(features)
    return _json.dumps(rounded, sort_keys=True, separators=(",", ":")) if rounded else None


def _feature_hashes(features):
    """Return (schema_hash, feature_hash, columns, values) for a feature dict."""
    import hashlib, json as _json
    rounded = _round_features(features or {})
    cols = sorted(rounded.keys())
    schema_hash = hashlib.sha256(_json.dumps(cols, separators=(",", ":")).encode()).hexdigest()[:32]
    values = [rounded.get(c) for c in cols]
    feature_hash = hashlib.sha256(
        (schema_hash + _json.dumps(values, separators=(",", ":"), default=str)).encode()
    ).hexdigest()[:32]
    return schema_hash, feature_hash, cols, values


def store_feature_set(conn, features):
    """Store a feature vector once (deduped by hash); return its feature_hash or None."""
    if features is None:
        return None
    if isinstance(features, str):
        try:
            import json as _json
            features = _json.loads(features) if features.strip() else {}
        except ValueError:
            return None
    if not isinstance(features, dict) or not features:
        return None
    import json as _json
    schema_hash, feature_hash, cols, values = _feature_hashes(features)
    conn.execute(
        "INSERT OR IGNORE INTO nfl_feature_schemas (schema_hash, columns_json) VALUES (?, ?)",
        (schema_hash, _json.dumps(cols, separators=(",", ":"))),
    )
    conn.execute(
        "INSERT OR IGNORE INTO nfl_feature_sets (feature_hash, schema_hash, values_json) VALUES (?, ?, ?)",
        (feature_hash, schema_hash, _json.dumps(values, separators=(",", ":"), default=str)),
    )
    return feature_hash


def load_feature_sets(conn=None, db_path=None):
    """Reconstruct {feature_hash: feature_dict} from the feature tables."""
    import json as _json
    out = {}
    with _db_session(conn, db_path) as c:
        if not _table_columns(c, "nfl_feature_sets"):
            return out
        schemas = {}
        if _table_columns(c, "nfl_feature_schemas"):
            for sh, cols_json in c.execute("SELECT schema_hash, columns_json FROM nfl_feature_schemas"):
                try:
                    schemas[sh] = _json.loads(cols_json) if cols_json else []
                except ValueError:
                    schemas[sh] = []
        for fh, sh, vals_json in c.execute(
                "SELECT feature_hash, schema_hash, values_json FROM nfl_feature_sets"):
            cols = schemas.get(sh) or []
            try:
                vals = _json.loads(vals_json) if vals_json else []
            except ValueError:
                vals = []
            out[fh] = {col: (vals[i] if i < len(vals) else None) for i, col in enumerate(cols)}
    return out


# Backwards-compatible alias
reconstruct_feature_dicts = load_feature_sets


def get_feature_dict(conn, feature_hash):
    if not feature_hash:
        return {}
    row = conn.execute(
        "SELECT s.columns_json, f.values_json FROM nfl_feature_sets f "
        "LEFT JOIN nfl_feature_schemas s ON s.schema_hash = f.schema_hash WHERE f.feature_hash = ?",
        (feature_hash,),
    ).fetchone()
    if row is None:
        return {}
    import json as _json
    try:
        cols = _json.loads(row[0]) if row[0] else []
        vals = _json.loads(row[1]) if row[1] else []
    except ValueError:
        return {}
    return {col: (vals[i] if i < len(vals) else None) for i, col in enumerate(cols)}


def _extract_features(record):
    """Pop features/features_json/feature_hash from a record; return (features, hash)."""
    record = dict(record)
    features = None
    if "features" in record:
        features = record.pop("features")
    if "features_json" in record:
        fj = record.pop("features_json")
        if features is None:
            features = fj
    fh = record.pop("feature_hash", None)
    return record, features, fh


def _insert_prediction(conn, prediction):
    """Insert one prediction row on an open connection (no commit)."""
    rec_in, features, fh = _extract_features(prediction)
    if fh is None and features is not None:
        fh = store_feature_set(conn, features)
    if _clean_value(rec_in.get("source")) is None:
        rec_in["source"] = "live"
    allowed = set(_table_columns(conn, "nfl_predictions"))
    rec = _normalize_record(rec_in, allowed)
    if fh is not None and "feature_hash" in allowed:
        rec["feature_hash"] = fh
    if not rec:
        raise ValueError("save_prediction: no valid nfl_predictions columns supplied")
    cols = list(rec.keys())
    cur = conn.execute(
        f"INSERT INTO nfl_predictions ({', '.join(cols)}) VALUES ({', '.join('?' for _ in cols)})",
        [rec[col] for col in cols],
    )
    return cur.lastrowid


def save_prediction(prediction, conn=None, db_path=None):
    """Insert a model prediction row; returns the new row id.

    ``features`` (or a dict ``features_json``, legacy) is stored once in the
    deduped feature tables and referenced by ``feature_hash``. Also accepts
    ``market_spread``, ``market_total``, ``market_home_prob``, ``source``,
    ``consensus_margin`` and ``consensus_total``.
    """
    with _db_session(conn, db_path) as c:
        if not _table_columns(c, "nfl_predictions"):
            create_tables(c)
        row_id = _insert_prediction(c, prediction)
        c.commit()
        return row_id


def _insert_prop_predictions(conn, records):
    """Insert prop prediction rows on an open connection (no commit)."""
    now = datetime.now(timezone.utc).isoformat(timespec="seconds")
    allowed = set(_table_columns(conn, "nfl_prop_predictions"))
    written = 0
    for record in records:
        rec_in, features, fh = _extract_features(record)
        if fh is None and features is not None:
            fh = store_feature_set(conn, features)
        if _clean_value(rec_in.get("source")) is None:
            rec_in["source"] = "live"
        if _clean_value(rec_in.get("created_at")) is None:
            rec_in["created_at"] = now
        rec_in["odds_estimated"] = _norm_int_flag(rec_in.get("odds_estimated"), default=0)
        if _clean_value(rec_in.get("line_kind")) is None:
            rec_in["line_kind"] = "synthetic" if rec_in.get("source") == "backtest" else "book"
        if fh is not None and "feature_hash" in allowed:
            rec_in["feature_hash"] = fh
        cleaned = {}
        for key, value in rec_in.items():
            if key not in allowed:
                continue
            value = _clean_value(value)
            if key in _TEAM_COLUMNS and value is not None:
                value = normalize_nfl_team_abbrev(value) or str(value).strip().upper()
            cleaned[key] = value
        if not cleaned:
            continue
        # Live skip-unchanged: same (game, player, prop) with same line/prices/features.
        if cleaned.get("source") == "live":
            prev = conn.execute(
                "SELECT line, over_price, under_price, feature_hash, model_version, p_over "
                "FROM nfl_prop_predictions "
                "WHERE source='live' AND game_id=? AND player_id=? AND prop_type=? "
                "ORDER BY created_at DESC, id DESC LIMIT 1",
                (cleaned.get("game_id"), cleaned.get("player_id"), cleaned.get("prop_type")),
            ).fetchone()
            if prev is not None:
                def _eq(a, b):
                    if a is None or b is None:
                        return a is None and b is None
                    return abs(float(a) - float(b)) <= 1e-6
                if (_eq(prev[0], cleaned.get("line")) and _eq(prev[1], cleaned.get("over_price"))
                        and _eq(prev[2], cleaned.get("under_price"))
                        and (prev[3] or None) == (fh or None)
                        and (prev[4] or None) == (cleaned.get("model_version") or None)
                        and _eq(prev[5], cleaned.get("p_over"))):
                    continue
        cols = list(cleaned.keys())
        cur = conn.execute(
            f"INSERT OR IGNORE INTO nfl_prop_predictions ({', '.join(cols)}) "
            f"VALUES ({', '.join('?' for _ in cols)})",
            [cleaned[col] for col in cols],
        )
        written += int(cur.rowcount or 0)
    return written


def save_prop_predictions(rows, conn=None, db_path=None):
    """Insert player-prop prediction rows into ``nfl_prop_predictions``.

    Features (``features`` dict, or legacy dict ``features_json``) are stored
    once in the deduped feature tables. ``created_at`` defaults to now (UTC,
    seconds) and is preserved when supplied so
    ``UNIQUE(source, game_id, player_id, prop_type, line, created_at)`` makes
    re-runs idempotent. Live rows identical (line, prices, feature_hash) to the
    previous live row for the same game/player/prop are skipped. Returns the
    number of rows actually inserted.
    """
    records = _to_records(rows)
    if not records:
        return 0
    with _db_session(conn, db_path) as c:
        if not _table_columns(c, "nfl_prop_predictions"):
            create_tables(c)
        written = _insert_prop_predictions(c, records)
        c.commit()
    return written


# ---------------------------------------------------------------------------
# Query helpers
# ---------------------------------------------------------------------------
def _seq(value):
    if value is None:
        return None
    if isinstance(value, (list, tuple, set)):
        return list(value)
    return [value]


def _load(table, filters, order_by, conn=None, db_path=None, team_cols=None):
    """Generic filtered SELECT -> DataFrame. ``filters`` maps column -> value(s)."""
    clauses, params = [], []
    for col, value in filters.items():
        values = _seq(value)
        if values is None:
            continue
        if len(values) == 0:
            clauses.append("1 = 0")
            continue
        clauses.append(f"{col} IN ({', '.join('?' for _ in values)})")
        params.extend(values)
    if team_cols:
        col_names, value = team_cols
        teams = _seq(value)
        if teams is not None and len(teams) == 0:
            clauses.append("1 = 0")
        elif teams:
            teams = [normalize_nfl_team_abbrev(t) or str(t).upper() for t in teams]
            marks = ", ".join("?" for _ in teams)
            clauses.append("(" + " OR ".join(f"{col} IN ({marks})" for col in col_names) + ")")
            for _ in col_names:
                params.extend(teams)
    sql = f"SELECT * FROM {table}"
    if clauses:
        sql += " WHERE " + " AND ".join(clauses)
    sql += f" ORDER BY {order_by}"
    with _db_session(conn, db_path) as c:
        if not _table_columns(c, table):
            create_tables(c)
        return pd.read_sql_query(sql, c, params=params)


def load_games(season=None, week=None, team=None, game_type=None, completed_only=False,
               conn=None, db_path=None):
    """Load games filtered by season(s), week(s), team (home or away), game type."""
    df = _load(
        "nfl_games",
        {"season": season, "week": week, "game_type": game_type},
        "season, week, gameday, gametime, game_id",
        conn, db_path,
        team_cols=(("home_team", "away_team"), team),
    )
    if completed_only and not df.empty:
        df = df[df["home_score"].notna() & df["away_score"].notna()].reset_index(drop=True)
    return df


def load_team_week_stats(season=None, week=None, team=None, conn=None, db_path=None):
    """Load per-team weekly stats rows."""
    return _load(
        "nfl_team_week_stats",
        {"season": season, "week": week},
        "season, week, team",
        conn, db_path,
        team_cols=(("team",), team),
    )


def load_qb_week_stats(season=None, week=None, team=None, player_id=None, conn=None, db_path=None):
    """Load per-QB weekly stats rows."""
    return _load(
        "nfl_qb_week_stats",
        {"season": season, "week": week, "player_id": player_id},
        "season, week, team, player_id",
        conn, db_path,
        team_cols=(("team",), team),
    )


def load_player_week_stats(season=None, week=None, team=None, player_id=None,
                           position=None, game_id=None, conn=None, db_path=None):
    """Load per-player weekly stats rows."""
    if position is not None:
        if isinstance(position, (list, tuple, set)):
            position = [str(p).strip().upper() for p in position]
        else:
            position = str(position).strip().upper()
    return _load(
        "nfl_player_week_stats",
        {"season": season, "week": week, "player_id": player_id,
         "position": position, "game_id": game_id},
        "season, week, game_id, team, player_id",
        conn, db_path,
        team_cols=(("team",), team),
    )


def load_player_roster_map(season=None, espn_id=None, gsis_id=None, team=None,
                           conn=None, db_path=None):
    """Load player roster ID-map rows."""
    return _load(
        "nfl_player_roster_map",
        {"season": season, "espn_id": espn_id, "gsis_id": gsis_id},
        "season, gsis_id",
        conn, db_path,
        team_cols=(("team",), team),
    )


def load_prop_snapshots(game_id=None, prop_type=None, player_id=None, season=None,
                        week=None, is_alternate=None, conn=None, db_path=None):
    """Load player-prop snapshots ordered chronologically."""
    if is_alternate is not None:
        # Normalize bool/list-of-bools to the stored 0/1 representation.
        if isinstance(is_alternate, (list, tuple, set)):
            is_alternate = [_norm_int_flag(v, default=0) for v in is_alternate]
        else:
            is_alternate = _norm_int_flag(is_alternate, default=0)
    return _load(
        "nfl_prop_snapshots",
        {"game_id": game_id, "prop_type": prop_type, "player_id": player_id,
         "season": season, "week": week, "is_alternate": is_alternate},
        "season, week, game_id, player_id, prop_type, line, snapshot_time",
        conn, db_path,
    )


def load_injuries(season=None, week=None, team=None, conn=None, db_path=None):
    """Load injury report rows."""
    return _load(
        "nfl_injuries",
        {"season": season, "week": week},
        "season, week, team, player_name",
        conn, db_path,
        team_cols=(("team",), team),
    )


def load_odds_snapshots(game_id=None, market_type=None, season=None, week=None,
                        conn=None, db_path=None):
    """Load odds snapshots ordered chronologically."""
    return _load(
        "nfl_odds_snapshots",
        {"game_id": game_id, "market_type": market_type, "season": season, "week": week},
        "game_id, market_type, snapshot_time",
        conn, db_path,
    )


def _attach_features(df, conn=None, db_path=None):
    """Add a ``features`` dict column reconstructed from feature_hash."""
    if df is None or df.empty or "feature_hash" not in df.columns:
        if df is not None and "features" not in df.columns:
            df = df.copy()
            df["features"] = [{} for _ in range(len(df))]
        return df
    df = df.copy()
    try:
        fmap = load_feature_sets(conn=conn, db_path=db_path)
    except Exception:
        fmap = {}
    df["features"] = [dict(fmap.get(h) or {}) if isinstance(h, str) else {} for h in df["feature_hash"]]
    return df


def load_prop_predictions(season=None, week=None, game_id=None, player_id=None,
                          prop_type=None, source=None, conn=None, db_path=None):
    """Load stored player-prop predictions ordered by creation time."""
    df = _load(
        "nfl_prop_predictions",
        {"season": season, "week": week, "game_id": game_id, "player_id": player_id,
         "prop_type": prop_type, "source": source},
        "season, week, game_id, player_id, prop_type, created_at, id",
        conn, db_path,
    )
    return _attach_features(df, conn=conn, db_path=db_path)


def load_predictions(season=None, week=None, game_id=None, model_version=None,
                     conn=None, db_path=None, source=None):
    """Load stored predictions ordered by creation time."""
    df = _load(
        "nfl_predictions",
        {"season": season, "week": week, "game_id": game_id, "model_version": model_version,
         "source": source},
        "season, week, game_id, created_at, id",
        conn, db_path,
    )
    return _attach_features(df, conn=conn, db_path=db_path)
