"""
NBA opportunity archive, settlement, and calibration reporting.

Archives scored slate candidates (including out/rejected players) into SQLite,
grades them against game results / player box scores, and reports calibration.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import sqlite3
from datetime import datetime, timezone
from typing import Any

import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import DATABASE_PATH, PROP_TO_STAT
from model.utils import (
    american_to_implied_prob,
    calculate_bet_profit,
    is_valid_minutes,
    normalize_player_name,
    parse_minutes,
    safe_float,
)


TABLE_DDL = """CREATE TABLE IF NOT EXISTS nba_opportunities (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    opportunity_key TEXT NOT NULL UNIQUE,
    dedupe_key TEXT,
    refresh_run_id TEXT,
    slate_date TEXT,
    archived_at TEXT,
    generated_at TEXT,
    source TEXT,
    candidate_id TEXT,
    game_id TEXT,
    matchup TEXT,
    commence_time TEXT,
    bet_type TEXT,
    pick_type TEXT,
    selection TEXT,
    team TEXT,
    opponent TEXT,
    home_team TEXT,
    away_team TEXT,
    player_name TEXT,
    prop_type TEXT,
    line REAL,
    odds REAL,
    decimal_odds REAL,
    model_prob REAL,
    raw_model_prob REAL,
    market_prob REAL,
    novig_market_prob REAL,
    edge REAL,
    ev REAL,
    predicted_value REAL,
    expected_margin REAL,
    method TEXT,
    injury_status TEXT,
    injury_flag TEXT,
    injury_flags_json TEXT,
    team_injuries_json TEXT,
    injury_note TEXT,
    candidate_source TEXT,
    is_out_player INTEGER DEFAULT 0,
    card_picked INTEGER DEFAULT 0,
    card_mode TEXT,
    card_official INTEGER DEFAULT 0,
    official_mode TEXT,
    diagnostics_json TEXT,
    actual_result TEXT,
    correct INTEGER,
    profit_loss REAL,
    settled_at TEXT,
    actual_stat REAL,
    actual_minutes TEXT,
    graded_game_id TEXT,
    grade_note TEXT
)"""

INDEX_DDLS = (
    "CREATE INDEX IF NOT EXISTS idx_nba_opp_slate_date ON nba_opportunities(slate_date)",
    "CREATE INDEX IF NOT EXISTS idx_nba_opp_dedupe ON nba_opportunities(dedupe_key)",
    "CREATE INDEX IF NOT EXISTS idx_nba_opp_result ON nba_opportunities(actual_result)",
    "CREATE INDEX IF NOT EXISTS idx_nba_opp_game ON nba_opportunities(game_id)",
    "CREATE INDEX IF NOT EXISTS idx_nba_opp_bet_type ON nba_opportunities(bet_type, prop_type)",
    "CREATE INDEX IF NOT EXISTS idx_nba_opp_official ON nba_opportunities(card_official, slate_date)",
)

PROB_BUCKETS = (
    (0.0, 0.45, "<45%"),
    (0.45, 0.50, "45-50%"),
    (0.50, 0.55, "50-55%"),
    (0.55, 0.60, "55-60%"),
    (0.60, 0.65, "60-65%"),
    (0.65, 1.01, "65%+"),
)

EV_BUCKETS = (
    (-999.0, 0.0, "<0%"),
    (0.0, 0.03, "0-3%"),
    (0.03, 0.05, "3-5%"),
    (0.05, 0.10, "5-10%"),
    (0.10, 999.0, "10%+"),
)


def _resolve_db_path(db_path: str | None) -> str:
    return db_path or DATABASE_PATH


def _connect(db_path: str | None = None) -> sqlite3.Connection:
    path = _resolve_db_path(db_path)
    dir_name = os.path.dirname(path)
    if dir_name:
        os.makedirs(dir_name, exist_ok=True)
    conn = sqlite3.connect(path)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA journal_mode=WAL")
    conn.execute("PRAGMA synchronous=NORMAL")
    _ensure_schema(conn)
    return conn


def _ensure_schema(conn: sqlite3.Connection) -> None:
    conn.execute(TABLE_DDL)
    # Lightweight migration for older table shapes (add missing columns).
    existing = {row[1] for row in conn.execute("PRAGMA table_info(nba_opportunities)").fetchall()}
    desired = {
        "dedupe_key": "TEXT",
        "refresh_run_id": "TEXT",
        "graded_game_id": "TEXT",
        "grade_note": "TEXT",
        "actual_minutes": "TEXT",
        "card_picked": "INTEGER DEFAULT 0",
        "card_mode": "TEXT",
        "card_official": "INTEGER DEFAULT 0",
        "official_mode": "TEXT",
        "card_snapshot": "INTEGER DEFAULT 0",
        "is_out_player": "INTEGER DEFAULT 0",
        "candidate_source": "TEXT",
        "diagnostics_json": "TEXT",
        "injury_flags_json": "TEXT",
        "team_injuries_json": "TEXT",
    }
    for col, col_type in desired.items():
        if col not in existing:
            conn.execute(f"ALTER TABLE nba_opportunities ADD COLUMN {col} {col_type}")
    for ddl in INDEX_DDLS:
        conn.execute(ddl)
    conn.commit()


def _json_dumps(value: Any) -> str | None:
    if value is None:
        return None
    try:
        return json.dumps(value, sort_keys=True, default=str)
    except Exception:
        return json.dumps(str(value))


def _safe_float(value: Any) -> float | None:
    if value is None or value == "":
        return None
    try:
        num = float(value)
    except (TypeError, ValueError):
        return None
    if math.isnan(num) or math.isinf(num):
        return None
    return num


def _normalize_line(value: Any) -> float | None:
    num = _safe_float(value)
    if num is None:
        return None
    # Normalize -0.0 and tiny float noise.
    if abs(num) < 1e-9:
        return 0.0
    return round(num, 6)


def _line_key(value: Any) -> str:
    num = _normalize_line(value)
    if num is None:
        return ""
    # Stable key without floating binary artifacts.
    if num.is_integer():
        return str(int(num))
    return format(num, "g")


def _candidate_dedupe_key(candidate: dict[str, Any], slate_date: str | None) -> str:
    parts = [
        # Prefer the candidate's own game date: dashboard rerenders can keep a
        # different slate label while the same game is still the official card.
        str(candidate.get("game_date") or slate_date or ""),
        str(candidate.get("game_id") or ""),
        str(candidate.get("bet_type") or ""),
        str(candidate.get("pick_type") or ""),
        str(candidate.get("selection") or ""),
        _line_key(candidate.get("line")),
    ]
    return "|".join(parts)


def _opportunity_key(candidate: dict[str, Any], slate_date: str | None, generated_at: str | None, source: str) -> str:
    payload = {
        "slate_date": candidate.get("game_date") or slate_date,
        "generated_at": generated_at,
        "candidate_source": source,
        "candidate_id": candidate.get("id"),
        "game_id": candidate.get("game_id"),
        "bet_type": candidate.get("bet_type"),
        "pick_type": candidate.get("pick_type"),
        "selection": candidate.get("selection"),
        "line": _normalize_line(candidate.get("line")),
        "odds": _safe_float(candidate.get("odds")),
        "model_prob": _safe_float(candidate.get("model_prob")),
        "raw_model_prob": _safe_float(candidate.get("raw_model_prob")),
        "market_prob": _safe_float(candidate.get("market_prob")),
        "novig_market_prob": _safe_float(candidate.get("novig_market_prob")),
        "ev": _safe_float(candidate.get("ev")),
    }
    raw = json.dumps(payload, sort_keys=True, separators=(",", ":"), default=str)
    return hashlib.sha1(raw.encode("utf-8")).hexdigest()


def _refresh_run_id(slate_date: str | None, generated_at: str | None) -> str:
    raw = f"{slate_date or ''}|{generated_at or ''}"
    return hashlib.sha1(raw.encode("utf-8")).hexdigest()[:16]


def _collect_card_picks(card: dict[str, Any] | None) -> dict[str, str]:
    """Only the displayed card counts, never its unselected alternatives."""
    if not card:
        return {}
    return {item["id"]: card.get("selected_mode") or "selected"
            for item in card.get("picks") or [] if item.get("id")}


def _candidate_rows(
    slate: dict[str, Any],
    card: dict[str, Any] | None,
    *,
    official: bool = False,
) -> list[dict[str, Any]]:
    slate_date = slate.get("slate_date")
    generated_at = slate.get("generated_at")
    source = slate.get("source")
    refresh_id = _refresh_run_id(slate_date, generated_at)
    archived_at = datetime.now().isoformat(timespec="seconds")
    picked = _collect_card_picks(card)
    card_snapshot = 1 if card is not None else 0

    rows: list[dict[str, Any]] = []
    seen_keys: set[str] = set()

    def add(candidate: dict[str, Any], candidate_source: str) -> None:
        if not isinstance(candidate, dict):
            return
        opp_key = _opportunity_key(candidate, slate_date, generated_at, candidate_source)
        if opp_key in seen_keys:
            return
        seen_keys.add(opp_key)
        candidate_id = candidate.get("id")
        is_picked = bool(candidate_id and candidate_id in picked)
        is_official = bool(official and is_picked)
        rows.append(
            {
                "opportunity_key": opp_key,
                "dedupe_key": _candidate_dedupe_key(candidate, slate_date),
                "refresh_run_id": refresh_id,
                "slate_date": candidate.get("game_date") or slate_date,
                "archived_at": archived_at,
                "generated_at": generated_at,
                "source": source,
                "candidate_id": candidate_id,
                "game_id": candidate.get("game_id"),
                "matchup": candidate.get("matchup"),
                "commence_time": candidate.get("commence_time"),
                "bet_type": candidate.get("bet_type"),
                "pick_type": candidate.get("pick_type"),
                "selection": candidate.get("selection"),
                "team": candidate.get("team"),
                "opponent": candidate.get("opponent"),
                "home_team": candidate.get("home_team"),
                "away_team": candidate.get("away_team"),
                "player_name": candidate.get("player_name"),
                "prop_type": candidate.get("prop_type"),
                "line": _normalize_line(candidate.get("line")),
                "odds": _safe_float(candidate.get("odds")),
                "decimal_odds": _safe_float(candidate.get("decimal_odds")),
                "model_prob": _safe_float(candidate.get("model_prob")),
                "raw_model_prob": _safe_float(candidate.get("raw_model_prob")),
                "market_prob": _safe_float(candidate.get("market_prob")),
                "novig_market_prob": _safe_float(candidate.get("novig_market_prob")),
                "edge": _safe_float(candidate.get("edge")),
                "ev": _safe_float(candidate.get("ev")),
                "predicted_value": _safe_float(candidate.get("predicted_value")),
                "expected_margin": _safe_float(candidate.get("expected_margin")),
                "method": candidate.get("method"),
                "injury_status": candidate.get("injury_status"),
                "injury_flag": candidate.get("injury_flag"),
                "injury_flags_json": _json_dumps(candidate.get("injury_flags")),
                "team_injuries_json": _json_dumps(candidate.get("team_injuries")),
                "injury_note": candidate.get("injury_note"),
                "candidate_source": candidate_source,
                "is_out_player": 1 if candidate_source == "out_player" else 0,
                "card_picked": 1 if is_picked else 0,
                "card_mode": picked.get(candidate_id) if candidate_id else None,
                "card_official": 1 if is_official else 0,
                "official_mode": (picked.get(candidate_id) or "selected") if is_official else None,
                "card_snapshot": card_snapshot,
                "diagnostics_json": _json_dumps(
                    {
                        k: candidate.get(k)
                        for k in (
                            "edge", "method", "predicted_value", "expected_margin",
                            "injury_status", "injury_flag", "injury_flags", "injury_note",
                            "team_injuries", "raw_model_prob", "novig_market_prob",
                            "market_prob", "model_prob", "prop_flags", "minutes_proj",
                            "model_market_disagreement", "exclude_reason", "exclude_from_auto",
                        )
                        if k in candidate
                    }
                ),
            }
        )

    for candidate in slate.get("candidates") or []:
        add(candidate, "candidate")
    for candidate in slate.get("out_players") or []:
        add(candidate, "out_player")
    # Support explicit rejects list if a caller provides one.
    for candidate in slate.get("rejects") or []:
        add(candidate, "reject")

    return rows


def _parse_utc(ts):
    try:
        dt = datetime.fromisoformat(str(ts).replace("Z", "+00:00"))
    except (TypeError, ValueError):
        return None
    return dt if dt.tzinfo else dt.replace(tzinfo=timezone.utc)


def _has_started(commence_time: Any, now: datetime | None = None) -> bool:
    dt = _parse_utc(commence_time)
    if dt is None:
        return False
    if isinstance(now, str):
        now = _parse_utc(now)
    now = now or datetime.now(timezone.utc)
    if now.tzinfo is None:
        now = now.replace(tzinfo=timezone.utc)
    return dt <= now


def _official_dates(rows: list[dict[str, Any]], slate: dict[str, Any]) -> list[str]:
    """Dates whose prior official picks this archive replaces (game date first)."""
    dates = {str(row["slate_date"]) for row in rows if row.get("slate_date")}
    if not dates and slate.get("slate_date"):
        dates.add(str(slate["slate_date"]))
    return sorted(dates)


def archive_slate(
    slate: dict[str, Any],
    card: dict[str, Any] | None = None,
    db_path: str | None = None,
    *,
    official: bool = False,
) -> dict[str, Any]:
    """Archive every scored candidate from a slate into SQLite.

    The insert is idempotent: re-archiving the same scored opportunity does not
    create duplicates. Repeat refreshes are preserved as rows only when the
    scored payload differs; reporting dedupes by logical opportunity key.

    ``official`` marks the displayed card as the saved daily card for each
    candidate's game date. A nonempty rerun replaces upcoming picks while
    retaining the official prices of games that have started. Dashboard
    renders only refresh displayed flags.
    """
    if not isinstance(slate, dict):
        raise TypeError("slate must be a scored slate dict")

    rows = _candidate_rows(slate, card, official=official)
    card_provided = card is not None
    now = datetime.now(timezone.utc)
    # Preserve original official picks for started games. A late snapshot can
    # never be mistaken for a previous official price, even across duplicate sources.
    started_official_keys: set[str] = set()
    for row in rows:
        if row.get("card_official") and _has_started(row.get("commence_time"), now=now):
            dk = row.get("dedupe_key")
            if dk:
                started_official_keys.add(str(dk))
            row["card_official"] = 0
            row["official_mode"] = None
    official_rows = [row for row in rows if row["card_official"]]
    # With no upcoming replacements, keep the entire existing card intact.
    official_dates = _official_dates(official_rows, slate) if official_rows else []
    conn = _connect(db_path)
    inserted = 0
    official_picks = 0
    try:
        # Official reruns: preserve original official picks on empty reruns and
        # for started games. Only clear/replace not-started official picks.
        if official_dates:
            placeholders_dates = ", ".join(["?"] * len(official_dates))
            existing = conn.execute(
                f"""SELECT id, commence_time, dedupe_key FROM nba_opportunities
                    WHERE card_official = 1 AND DATE(slate_date) IN ({placeholders_dates})""",
                official_dates,
            ).fetchall()
            for ex in existing:
                if _has_started(ex["commence_time"], now=now):
                    continue
                dk = ex["dedupe_key"]
                if dk and str(dk) in started_official_keys:
                    continue
                conn.execute(
                    "UPDATE nba_opportunities SET card_official = 0, official_mode = NULL WHERE id = ?",
                    (ex["id"],),
                )

        for row in rows:
            cols = list(row.keys())
            placeholders = ", ".join(["?"] * len(cols))
            col_sql = ", ".join(cols)
            cur = conn.execute(
                f"INSERT OR IGNORE INTO nba_opportunities ({col_sql}) VALUES ({placeholders})",
                [row[c] for c in cols],
            )
            inserted += int(cur.rowcount or 0)
        # Duplicate opportunity keys are ignored above, so refresh the display
        # flags on the existing row as well (rerenders must not drift).
        for row in rows:
            if card_provided:
                conn.execute(
                    """UPDATE nba_opportunities
                       SET card_picked = ?, card_mode = ?, card_snapshot = 1
                       WHERE opportunity_key = ? AND card_official = 0""",
                    (row["card_picked"], row["card_mode"], row["opportunity_key"]),
                )
            if row.get("card_official"):
                dk = row.get("dedupe_key")
                # Never accumulate multiple prices for a single pick.
                if dk:
                    conn.execute(
                        """UPDATE nba_opportunities
                           SET card_official = 0, official_mode = NULL
                           WHERE card_official = 1 AND dedupe_key = ? AND opportunity_key != ?""",
                        (dk, row["opportunity_key"]),
                    )
                conn.execute(
                    """UPDATE nba_opportunities
                       SET card_official = 1, official_mode = ?, card_picked = 1, card_mode = ?,
                           card_snapshot = 1
                       WHERE opportunity_key = ?""",
                    (row["official_mode"], row["card_mode"] or row["official_mode"],
                     row["opportunity_key"]),
                )
        if official_dates:
            official_picks = conn.execute(
                f"SELECT COUNT(*) FROM nba_opportunities WHERE card_official = 1 "
                f"AND DATE(slate_date) IN ({placeholders_dates})", official_dates,
            ).fetchone()[0]
        conn.commit()
        total = conn.execute("SELECT COUNT(*) FROM nba_opportunities").fetchone()[0]
    finally:
        conn.close()

    return {
        "archived": len(rows),
        "inserted": inserted,
        "duplicates": len(rows) - inserted,
        "slate_date": slate.get("slate_date"),
        "generated_at": slate.get("generated_at"),
        "official": bool(official),
        "official_picks": official_picks,
        "total_rows": int(total),
    }


def _table_columns(conn: sqlite3.Connection, table: str) -> set[str]:
    return {row[1] for row in conn.execute(f"PRAGMA table_info({table})").fetchall()}


def _row_get(row: sqlite3.Row | dict[str, Any], key: str) -> Any:
    if isinstance(row, sqlite3.Row):
        return row[key] if key in row.keys() else None
    return row.get(key)


def _coerce_float(value: Any) -> float | None:
    if value is None or value == "":
        return None
    try:
        num = float(value)
    except (TypeError, ValueError):
        return None
    if math.isnan(num) or math.isinf(num):
        return None
    return num


def _is_valid_american_odds(value: Any) -> bool:
    odds = _coerce_float(value)
    if odds is None or odds == 0:
        return False
    # American odds are never between -99 and +99.
    return odds <= -100 or odds >= 100


def _game_date_str(game: dict[str, Any] | None) -> str | None:
    if not game:
        return None
    raw = game.get("game_date")
    if raw is None:
        return None
    text = str(raw).strip()
    if not text:
        return None
    # Normalize common "YYYY-MM-DD HH:MM:SS" / ISO forms to date prefix.
    return text[:10]


def _slate_date_str(row: sqlite3.Row | dict[str, Any]) -> str | None:
    for key in ("slate_date", "game_date"):
        raw = _row_get(row, key)
        if raw is None:
            continue
        text = str(raw).strip()
        if text:
            return text[:10]
    return None


def _find_game_result(conn: sqlite3.Connection, row: sqlite3.Row | dict[str, Any]) -> dict[str, Any] | None:
    """Return a specific matching game result for this row, or None.

    Matching is intentionally strict: a game_id match is preferred. Date/team
    fallback is only allowed when the candidate game's date matches the row's
    slate date, so postponed/rescheduled games do not grade against the wrong
    contest.
    """
    slate_date = _slate_date_str(row)

    def _date_ok(game: dict[str, Any]) -> bool:
        if not slate_date:
            return True
        gd = _game_date_str(game)
        return gd == slate_date

    game_id = _row_get(row, "game_id")
    if game_id:
        match = conn.execute(
            "SELECT * FROM game_results WHERE game_id = ? LIMIT 1",
            (str(game_id),),
        ).fetchone()
        if match:
            game = dict(match)
            return game if _date_ok(game) else None

    home = _norm_team(_row_get(row, "home_team"))
    away = _norm_team(_row_get(row, "away_team"))
    if slate_date and home and away:
        match = conn.execute(
            """SELECT * FROM game_results
               WHERE DATE(game_date) = DATE(?)
                 AND UPPER(home_team) = UPPER(?) AND UPPER(away_team) = UPPER(?)
               ORDER BY fetched_at DESC LIMIT 1""",
            (slate_date, home, away),
        ).fetchone()
        if match:
            game = dict(match)
            if _date_ok(game):
                return game

    # Fallback: team + date + opponent from selection/team fields.
    team = _norm_team(_row_get(row, "team"))
    opponent = _norm_team(_row_get(row, "opponent"))
    if slate_date and team and opponent:
        match = conn.execute(
            """SELECT * FROM game_results
               WHERE DATE(game_date) = DATE(?)
                 AND ((UPPER(home_team) = UPPER(?) AND UPPER(away_team) = UPPER(?))
                   OR (UPPER(home_team) = UPPER(?) AND UPPER(away_team) = UPPER(?)))
               ORDER BY fetched_at DESC LIMIT 1""",
            (slate_date, team, opponent, opponent, team),
        ).fetchone()
        if match:
            game = dict(match)
            if _date_ok(game):
                return game
    return None


def _resolve_game_for_row(
    conn: sqlite3.Connection,
    row: sqlite3.Row | dict[str, Any],
) -> tuple[dict[str, Any] | None, str | None]:
    """Resolve a specific game for grading.

    Returns (game, pending_note). When a game_id exists but points at a different
    date than the row's slate date, the row is flagged as unmatched/postponed.
    """
    slate_date = _slate_date_str(row)
    game_id = _row_get(row, "game_id")

    if game_id:
        match = conn.execute(
            "SELECT * FROM game_results WHERE game_id = ? LIMIT 1",
            (str(game_id),),
        ).fetchone()
        if match:
            game = dict(match)
            game_date = _game_date_str(game)
            if slate_date and game_date and game_date != slate_date:
                return None, f"game_date_mismatch:{game_date}!={slate_date}"
            return game, None
        # game_id provided but no result row found yet.
        # Fall through to team/date lookup only when we can identify a same-date game.
        # If no same-date match exists, treat as unmatched/pending (possibly postponed).

    game = _find_game_result(conn, row)
    if game is not None:
        return game, None

    # Distinguish postponed/date mismatch from generic missing.
    if game_id and slate_date:
        # We already know game_id had no same-date row; check if it exists at all.
        match = conn.execute(
            "SELECT * FROM game_results WHERE game_id = ? LIMIT 1",
            (str(game_id),),
        ).fetchone()
        if match:
            game_date = _game_date_str(dict(match))
            if game_date and game_date != slate_date:
                return None, f"game_date_mismatch:{game_date}!={slate_date}"
    return None, "game_unmatched"


def _scores_final(game: dict[str, Any] | None) -> bool:
    if not game:
        return False
    hs = game.get("home_score")
    as_ = game.get("away_score")
    if hs is None or as_ is None:
        return False
    try:
        int(hs)
        int(as_)
    except (TypeError, ValueError):
        return False
    return True


def _winner_from_game(game: dict[str, Any]) -> str | None:
    hs = game.get("home_score")
    as_ = game.get("away_score")
    if hs is not None and as_ is not None:
        try:
            hs_i, as_i = int(hs), int(as_)
        except (TypeError, ValueError):
            hs_i = as_i = None
        if hs_i is not None and as_i is not None:
            if hs_i > as_i:
                return str(game.get("home_team") or "")
            if as_i > hs_i:
                return str(game.get("away_team") or "")
            return None  # tie
    winner = game.get("winner")
    return str(winner) if winner else None


def _norm_team(value: Any) -> str:
    if value is None:
        return ""
    return str(value).strip().upper()


def _validate_team_bet_row(row: sqlite3.Row, game: dict[str, Any] | None) -> str | None:
    bet_type = str(row["bet_type"] or "").lower()
    team = _norm_team(row["team"])
    if not team:
        return "missing_team"
    if not _is_valid_american_odds(row["odds"]):
        return "invalid_odds"
    if bet_type == "spread":
        line = _coerce_float(row["line"])
        if line is None:
            return "missing_line"
    if game is not None:
        home = _norm_team(game.get("home_team"))
        away = _norm_team(game.get("away_team"))
        if team not in {home, away}:
            return "team_not_in_game"
    return None


def _grade_team_bet(row: sqlite3.Row, game: dict[str, Any] | None) -> dict[str, Any]:
    validation_error = _validate_team_bet_row(row, game)
    if validation_error:
        return {"actual_result": "PENDING", "correct": None, "profit_loss": None, "grade_note": validation_error, "error": True}

    if not _scores_final(game):
        return {"actual_result": "PENDING", "correct": None, "profit_loss": None, "grade_note": "game_not_final"}

    assert game is not None
    team = _norm_team(row["team"])
    home = _norm_team(game.get("home_team"))
    away = _norm_team(game.get("away_team"))
    hs = int(game.get("home_score"))
    as_ = int(game.get("away_score"))
    winner = _norm_team(_winner_from_game(game))

    if row["bet_type"] == "moneyline":
        if hs == as_:
            result = "PUSH"
        elif team == winner:
            result = "WIN"
        else:
            result = "LOSS"
        actual_stat = 1.0 if team == winner else (0.5 if hs == as_ else 0.0)
        note = f"final {home} {hs}-{as_} {away}"
    elif row["bet_type"] == "spread":
        line = _coerce_float(row["line"])
        if line is None:
            return {"actual_result": "PENDING", "correct": None, "profit_loss": None, "grade_note": "missing_line", "error": True}
        if team == home:
            margin = hs - as_
        elif team == away:
            margin = as_ - hs
        else:
            return {"actual_result": "PENDING", "correct": None, "profit_loss": None, "grade_note": "team_not_in_game", "error": True}
        cover = margin + line
        if abs(cover) < 1e-9:
            result = "PUSH"
        elif cover > 0:
            result = "WIN"
        else:
            result = "LOSS"
        actual_stat = float(margin)
        note = f"margin={margin:g} line={line:g} cover={cover:g}"
    else:
        return {"actual_result": "PENDING", "correct": None, "profit_loss": None, "grade_note": "unsupported_team_bet_type", "error": True}

    return _grade_result_fields(row, result, actual_stat=actual_stat, grade_note=note, game=game)


def _grade_result_fields(
    row: sqlite3.Row,
    result: str,
    *,
    actual_stat: float | None = None,
    actual_minutes: str | None = None,
    grade_note: str | None = None,
    game: dict[str, Any] | None = None,
    error: bool = False,
) -> dict[str, Any]:
    odds = _coerce_float(row["odds"])
    if result == "WIN":
        correct = 1
        profit = calculate_bet_profit(float(odds), won=True, stake=1.0) if odds is not None else None
    elif result == "LOSS":
        correct = 0
        profit = calculate_bet_profit(float(odds), won=False, stake=1.0) if odds is not None else -1.0
    elif result in ("PUSH", "DNP", "VOID"):
        correct = None
        profit = 0.0
    else:  # PENDING
        correct = None
        profit = None
    return {
        "actual_result": result,
        "correct": correct,
        "profit_loss": profit,
        "settled_at": datetime.now().isoformat(timespec="seconds") if result != "PENDING" else None,
        "actual_stat": actual_stat,
        "actual_minutes": actual_minutes,
        "graded_game_id": (game or {}).get("game_id") if game else row["game_id"],
        "grade_note": grade_note,
        "error": error,
    }


def _normalize_name(value: Any) -> str:
    return normalize_player_name(value or "")


def _names_loose_match(candidate: str, db_name: str) -> bool:
    """Conservative loose match: same last name, same first initial, first-name prefix."""
    if not candidate or not db_name:
        return False
    c_parts = candidate.split()
    d_parts = db_name.split()
    if len(c_parts) < 2 or len(d_parts) < 2:
        return False
    if c_parts[-1] != d_parts[-1]:
        return False
    if not c_parts[0] or not d_parts[0] or c_parts[0][0] != d_parts[0][0]:
        return False
    return c_parts[0] == d_parts[0] or c_parts[0].startswith(d_parts[0]) or d_parts[0].startswith(c_parts[0])


def _fetch_player_stat_rows(
    conn: sqlite3.Connection,
    *,
    game_id: str | None,
) -> list[dict[str, Any]]:
    """Fetch box-score rows for a specific game only.

    Never falls back to same-date rows; unrelated games must not be used for
    grading or DNP decisions.
    """
    if not game_id:
        return []
    return [dict(r) for r in conn.execute(
        "SELECT * FROM player_game_stats WHERE game_id = ?",
        (str(game_id),),
    ).fetchall()]


def _find_player_stat(
    conn: sqlite3.Connection,
    row: sqlite3.Row,
    game: dict[str, Any] | None,
) -> tuple[dict[str, Any] | None, list[dict[str, Any]], str | None]:
    """Find a player's box-score row for the specific graded game.

    Returns (matched_stat, game_rows, pending_note). Exact normalized name match
    is attempted first. A loose fallback is used only when it resolves to a
    single unambiguous candidate and does not conflict with team identity.
    """
    game_id = (game or {}).get("game_id") or row["game_id"]
    if not game_id:
        return None, [], "missing_game_id"

    stat_rows = _fetch_player_stat_rows(conn, game_id=game_id)
    if not stat_rows:
        return None, [], None

    target = _normalize_name(row["player_name"])
    row_team = _norm_team(row["team"])

    def _team_ok(stat: dict[str, Any]) -> bool:
        stat_team = _norm_team(stat.get("team"))
        if not row_team or not stat_team:
            return True
        return row_team == stat_team

    exact_matches = [
        stat for stat in stat_rows
        if target and _normalize_name(stat.get("player_name")) == target and _team_ok(stat)
    ]
    if len(exact_matches) == 1:
        return exact_matches[0], stat_rows, None
    if len(exact_matches) > 1:
        return None, stat_rows, "ambiguous_player_name_match"

    # Exact match existed but conflicted with team identity.
    exact_any_team = [
        stat for stat in stat_rows
        if target and _normalize_name(stat.get("player_name")) == target
    ]
    if exact_any_team:
        return None, stat_rows, "player_team_mismatch"

    loose_matches = [
        stat for stat in stat_rows
        if _names_loose_match(target, _normalize_name(stat.get("player_name"))) and _team_ok(stat)
    ]
    if len(loose_matches) == 1:
        return loose_matches[0], stat_rows, None
    if len(loose_matches) > 1:
        return None, stat_rows, "ambiguous_player_name_match"

    loose_any_team = [
        stat for stat in stat_rows
        if _names_loose_match(target, _normalize_name(stat.get("player_name")))
    ]
    if loose_any_team:
        return None, stat_rows, "player_team_mismatch"

    return None, stat_rows, None


def _grade_prop_bet(
    conn: sqlite3.Connection,
    row: sqlite3.Row,
    game: dict[str, Any] | None,
) -> dict[str, Any]:
    prop_type = row["prop_type"] or "Points"
    stat_col = PROP_TO_STAT.get(prop_type)
    if not stat_col:
        # Fallback: lowercase simple names
        fallback = {
            "points": "pts", "rebounds": "reb", "assists": "ast",
            "3-pointers": "fg3m", "steals": "stl", "blocks": "blk", "turnovers": "tov",
        }
        stat_col = fallback.get(str(prop_type).strip().lower())
    if not stat_col:
        return {
            "actual_result": "PENDING",
            "correct": None,
            "profit_loss": None,
            "grade_note": f"unsupported_prop_type:{prop_type}",
            "error": True,
        }

    if not str(row["player_name"] or "").strip():
        return {"actual_result": "PENDING", "correct": None, "profit_loss": None, "grade_note": "missing_player_name", "error": True}

    pick_type = str(row["pick_type"] or "").lower()
    if pick_type not in ("over", "under"):
        return {"actual_result": "PENDING", "correct": None, "profit_loss": None, "grade_note": f"unsupported_pick_type:{pick_type}", "error": True}

    line = _coerce_float(row["line"])
    if line is None:
        return {"actual_result": "PENDING", "correct": None, "profit_loss": None, "grade_note": "missing_line", "error": True}

    if not _is_valid_american_odds(row["odds"]):
        return {"actual_result": "PENDING", "correct": None, "profit_loss": None, "grade_note": "invalid_odds", "error": True}

    if not _scores_final(game):
        return {"actual_result": "PENDING", "correct": None, "profit_loss": None, "grade_note": "game_not_final"}

    stat, game_stat_rows, match_note = _find_player_stat(conn, row, game)

    if stat is None:
        # A specific game's final box score is required before any grade or DNP.
        if not game_stat_rows:
            return {"actual_result": "PENDING", "correct": None, "profit_loss": None, "grade_note": "boxscore_not_synced"}
        if match_note:
            return {"actual_result": "PENDING", "correct": None, "profit_loss": None, "grade_note": match_note}
        # Game is final and we have specific-game box rows but no matching player.
        return _grade_result_fields(
            row, "DNP", actual_stat=None, actual_minutes=None,
            grade_note="player_not_in_boxscore", game=game,
        )

    minutes_raw = stat.get("min")
    minutes_valid = is_valid_minutes(minutes_raw)
    actual = stat.get(stat_col)
    actual_val = _safe_float(actual)
    if actual_val is None:
        try:
            actual_val = float(actual) if actual is not None else None
        except (TypeError, ValueError):
            actual_val = None

    # DNP / no playing time.
    if not minutes_valid:
        # If minutes show 0 but stat exists, treat as DNP.
        # Also guard: some sources may omit minutes but include stats; if stats are non-zero, don't mark DNP.
        if actual_val is None or actual_val == 0:
            return _grade_result_fields(
                row, "DNP", actual_stat=actual_val, actual_minutes=str(minutes_raw) if minutes_raw is not None else None,
                grade_note="dnp_zero_minutes", game=game,
            )
        # Non-zero stats but minutes missing/unparsed - grade it.

    if actual_val is None:
        return {"actual_result": "PENDING", "correct": None, "profit_loss": None, "grade_note": "missing_stat_value"}

    if pick_type == "over":
        if abs(actual_val - line) < 1e-9:
            result = "PUSH"
        elif actual_val > line:
            result = "WIN"
        else:
            result = "LOSS"
    else:  # under
        if abs(actual_val - line) < 1e-9:
            result = "PUSH"
        elif actual_val < line:
            result = "WIN"
        else:
            result = "LOSS"

    note = f"actual_{stat_col}={actual_val:g} line={line:g} min={minutes_raw}"
    return _grade_result_fields(
        row, result, actual_stat=actual_val,
        actual_minutes=str(minutes_raw) if minutes_raw is not None else None,
        grade_note=note, game=game,
    )


def settle_opportunities(db_path: str | None = None) -> dict[str, Any]:
    """Grade unresolved archived opportunities against synced game/box-score data.

    Returns a summary dict with settlement counts. Rows remain PENDING when the
    required game result or box score data is not available yet.
    """
    conn = _connect(db_path)
    summary = {
        "scanned": 0,
        "settled": 0,
        "pending": 0,
        "wins": 0,
        "losses": 0,
        "pushes": 0,
        "dnp": 0,
        "skipped": 0,
        "errors": 0,
    }
    try:
        # Ensure source tables exist for lookups; if not, everything stays pending.
        tables = {
            r[0]
            for r in conn.execute(
                "SELECT name FROM sqlite_master WHERE type='table'"
            ).fetchall()
        }
        has_games = "game_results" in tables
        has_stats = "player_game_stats" in tables

        rows = conn.execute(
            """SELECT * FROM nba_opportunities
               WHERE actual_result IS NULL OR UPPER(actual_result) = 'PENDING'
               ORDER BY slate_date ASC, id ASC"""
        ).fetchall()
        summary["scanned"] = len(rows)

        for row in rows:
            bet_type = (row["bet_type"] or "").lower()
            try:
                if not has_games:
                    graded = {
                        "actual_result": "PENDING",
                        "correct": None,
                        "profit_loss": None,
                        "grade_note": "missing_game_results_table",
                    }
                elif bet_type in ("moneyline", "spread"):
                    game, unresolved_note = _resolve_game_for_row(conn, row)
                    if game is None:
                        graded = {
                            "actual_result": "PENDING",
                            "correct": None,
                            "profit_loss": None,
                            "grade_note": unresolved_note or "game_unmatched",
                        }
                    else:
                        graded = _grade_team_bet(row, game)
                elif bet_type == "player_prop":
                    game, unresolved_note = _resolve_game_for_row(conn, row)
                    if game is None:
                        graded = {
                            "actual_result": "PENDING",
                            "correct": None,
                            "profit_loss": None,
                            "grade_note": unresolved_note or "game_unmatched",
                        }
                    elif not has_stats:
                        graded = {
                            "actual_result": "PENDING",
                            "correct": None,
                            "profit_loss": None,
                            "grade_note": "missing_stats_table",
                            "graded_game_id": game.get("game_id"),
                        }
                    else:
                        graded = _grade_prop_bet(conn, row, game)
                else:
                    summary["skipped"] += 1
                    conn.execute(
                        "UPDATE nba_opportunities SET grade_note = COALESCE(grade_note, ?) WHERE id = ?",
                        (f"unsupported_bet_type:{bet_type}", row["id"]),
                    )
                    continue
            except Exception as exc:
                graded = {
                    "actual_result": "PENDING",
                    "correct": None,
                    "profit_loss": None,
                    "grade_note": f"grade_error:{type(exc).__name__}",
                    "error": True,
                }

            result = (graded.get("actual_result") or "PENDING").upper()
            if result == "PENDING":
                summary["pending"] += 1
                if graded.get("error"):
                    summary["errors"] += 1
                # Always update pending notes so operators can see why it didn't settle.
                if graded.get("grade_note"):
                    conn.execute(
                        "UPDATE nba_opportunities SET grade_note = ?, graded_game_id = COALESCE(?, graded_game_id) WHERE id = ?",
                        (graded["grade_note"], graded.get("graded_game_id"), row["id"]),
                    )
                continue

            conn.execute(
                """UPDATE nba_opportunities
                   SET actual_result = ?, correct = ?, profit_loss = ?, settled_at = ?,
                       actual_stat = ?, actual_minutes = ?, graded_game_id = ?, grade_note = ?
                   WHERE id = ?""",
                (
                    result,
                    graded.get("correct"),
                    graded.get("profit_loss"),
                    graded.get("settled_at"),
                    graded.get("actual_stat"),
                    graded.get("actual_minutes"),
                    graded.get("graded_game_id"),
                    graded.get("grade_note"),
                    row["id"],
                ),
            )
            summary["settled"] += 1
            if result == "WIN":
                summary["wins"] += 1
            elif result == "LOSS":
                summary["losses"] += 1
            elif result == "PUSH":
                summary["pushes"] += 1
            elif result == "DNP":
                summary["dnp"] += 1

        conn.commit()
    finally:
        conn.close()
    return summary


def _bucket(value: float | None, buckets: tuple[tuple[float, float, str], ...]) -> str | None:
    if value is None:
        return None
    for lo, hi, label in buckets:
        # include lower bound, exclude upper except last
        if lo <= value < hi:
            return label
    # edge for exact 1.0 or values above last hi
    if value == buckets[-1][1]:
        return buckets[-1][2]
    if value >= buckets[-1][0]:
        return buckets[-1][2]
    return None


def _auto_excluded(row: dict[str, Any]) -> bool:
    """Whether a candidate was held back from automatic card selection."""
    if row.get("is_out_player"):
        return True
    if str(row.get("candidate_source") or "") == "reject":
        return True
    raw = row.get("diagnostics_json")
    if raw:
        try:
            diagnostics = json.loads(raw)
        except (TypeError, ValueError):
            diagnostics = {}
        if isinstance(diagnostics, dict) and diagnostics.get("exclude_from_auto"):
            return True
    return False


def _scope_filter(scope: str):
    filters = {
        "all": lambda row: True,
        "official": lambda row: bool(row.get("card_official")),
        "picked": lambda row: bool(row.get("card_picked")),
        "unpicked": lambda row: not row.get("card_picked"),
        "positive": lambda row: (not row.get("is_out_player")
                                 and (_safe_float(row.get("ev")) or 0.0) > 0.0),
        "excluded": _auto_excluded,
        "auto_excluded": _auto_excluded,
    }
    if scope not in filters:
        raise ValueError(f"Unknown forecast scope: {scope}")
    return filters[scope]


def _deduped_rows(conn: sqlite3.Connection, scope="all", market=None) -> list[dict[str, Any]]:
    """Return one row per logical opportunity (latest archive wins).

    Scope and market filters run after the latest snapshot is chosen, so an
    older qualifying price cannot leak through a newer non-qualifying one.
    Detail-page snapshots (no card context) must not erase picked/unpicked
    attribution from the most recent card-associated snapshot.
    """
    filter_row = _scope_filter(scope)
    # Use the scoring time, not import order, when snapshots arrive out of order.
    # Official selections belong to the exact snapshot used by the scheduled
    # run. A later price in a dashboard refresh must not replace that price.
    where = "WHERE card_official = 1" if scope == "official" else ""
    rows = [dict(r) for r in conn.execute(
        f"""SELECT * FROM nba_opportunities {where}
            ORDER BY julianday(generated_at) DESC, id DESC"""
    )]

    # Most recent card-associated snapshot per logical key (for picked/unpicked).
    card_ctx: dict[str, dict[str, Any]] = {}
    for d in rows:
        key = d.get("dedupe_key") or d.get("opportunity_key") or str(d.get("id"))
        if key in card_ctx:
            continue
        if d.get("card_snapshot") or d.get("card_official") or d.get("card_picked") or d.get("card_mode"):
            card_ctx[key] = {
                "card_picked": 1 if d.get("card_picked") else 0,
                "card_mode": d.get("card_mode"),
            }

    seen: set[str] = set()
    out: list[dict[str, Any]] = []
    for d in rows:
        key = d.get("dedupe_key") or d.get("opportunity_key") or str(d.get("id"))
        if key in seen:
            continue
        seen.add(key)
        # Overlay picked/unpicked from most recent card-associated snapshot.
        # Official selections remain tied to their own snapshot rows.
        if not d.get("card_official"):
            ctx = card_ctx.get(key)
            if ctx is not None:
                d["card_picked"] = ctx["card_picked"]
                d["card_mode"] = ctx["card_mode"]
        if not filter_row(d):
            continue
        if market and not (d.get("bet_type") == market or d.get("prop_type") == market):
            continue
        out.append(d)
    return out


def _probability_metrics(
    rows: list[dict[str, Any]],
    field: str,
) -> tuple[float | None, float | None]:
    probs: list[float] = []
    brier_sum = 0.0
    for row in rows:
        p = _safe_float(row.get(field))
        if p is None:
            continue
        p = min(1.0, max(0.0, p))
        y = 1.0 if (row.get("actual_result") or "").upper() == "WIN" else 0.0
        probs.append(p)
        brier_sum += (p - y) ** 2
    if not probs:
        return None, None
    return sum(probs) / len(probs), brier_sum / len(probs)


def _metric_row(group_by: str, group_key: str, rows: list[dict[str, Any]]) -> dict[str, Any]:
    count = len(rows)
    win_count = sum(1 for r in rows if (r.get("actual_result") or "").upper() == "WIN")
    loss_count = sum(1 for r in rows if (r.get("actual_result") or "").upper() == "LOSS")
    push_count = sum(1 for r in rows if (r.get("actual_result") or "").upper() == "PUSH")
    dnp_count = sum(1 for r in rows if (r.get("actual_result") or "").upper() == "DNP")
    pending_count = sum(1 for r in rows if not r.get("actual_result") or (r.get("actual_result") or "").upper() == "PENDING")
    graded = [r for r in rows if (r.get("actual_result") or "").upper() in ("WIN", "LOSS")]
    graded_count = len(graded)

    expected_win_rate = None
    actual_win_rate = None
    brier = None
    flat_stake_roi = None
    avg_ev = None
    avg_model_prob = None
    raw_expected_win_rate = None
    raw_brier = None
    market_expected_win_rate = None
    market_brier = None
    comparison_count = 0

    ev_vals = [_safe_float(r.get("ev")) for r in rows]
    ev_vals = [v for v in ev_vals if v is not None]
    if ev_vals:
        avg_ev = sum(ev_vals) / len(ev_vals)

    prob_vals = [_safe_float(r.get("model_prob")) for r in rows]
    prob_vals = [v for v in prob_vals if v is not None]
    if prob_vals:
        avg_model_prob = sum(prob_vals) / len(prob_vals)

    if graded_count > 0:
        # Compare raw model, blended model and fair market probability on the
        # same graded rows so their Brier/expected-rate differences are not an
        # artifact of rows missing one of the three probabilities.
        comparison_rows = [
            r for r in graded
            if _safe_float(r.get("raw_model_prob")) is not None
            and _safe_float(r.get("model_prob")) is not None
            and _safe_float(r.get("novig_market_prob")) is not None
        ]
        if comparison_rows:
            comparison_count = len(comparison_rows)
            raw_expected_win_rate, raw_brier = _probability_metrics(
                comparison_rows, "raw_model_prob")
            expected_win_rate, brier = _probability_metrics(
                comparison_rows, "model_prob")
            market_expected_win_rate, market_brier = _probability_metrics(
                comparison_rows, "novig_market_prob")
        else:
            expected_win_rate, brier = _probability_metrics(graded, "model_prob")

        profit_sum = 0.0
        for r in graded:
            y = 1.0 if (r.get("actual_result") or "").upper() == "WIN" else 0.0
            profit = _safe_float(r.get("profit_loss"))
            if profit is None:
                odds = _safe_float(r.get("odds"))
                if odds is not None:
                    profit = calculate_bet_profit(float(odds), won=(y == 1.0), stake=1.0)
                else:
                    profit = 0.0
            profit_sum += float(profit)

        evaluated = comparison_rows or graded
        actual_win_rate = sum(r["actual_result"] == "WIN" for r in evaluated) / len(evaluated)
        flat_stake_roi = profit_sum / graded_count

    return {
        "group_by": group_by,
        "group_key": group_key,
        "count": count,
        "graded_count": graded_count,
        "comparison_count": comparison_count,
        "win_count": win_count,
        "loss_count": loss_count,
        "push_count": push_count,
        "dnp_count": dnp_count,
        "pending_count": pending_count,
        "expected_win_rate": round(expected_win_rate, 6) if expected_win_rate is not None else None,
        "actual_win_rate": round(actual_win_rate, 6) if actual_win_rate is not None else None,
        "brier": round(brier, 6) if brier is not None else None,
        "raw_expected_win_rate": round(raw_expected_win_rate, 6) if raw_expected_win_rate is not None else None,
        "raw_brier": round(raw_brier, 6) if raw_brier is not None else None,
        "market_expected_win_rate": round(market_expected_win_rate, 6) if market_expected_win_rate is not None else None,
        "market_brier": round(market_brier, 6) if market_brier is not None else None,
        "flat_stake_roi": round(flat_stake_roi, 6) if flat_stake_roi is not None else None,
        "avg_model_prob": round(avg_model_prob, 6) if avg_model_prob is not None else None,
        "avg_ev": round(avg_ev, 6) if avg_ev is not None else None,
    }


def calibration_report(db_path: str | None = None, *, scope="all", market=None) -> list[dict[str, Any]]:
    """Return calibration/performance rows as a list of flat dicts.

    Rows are grouped by market (bet_type), prop type, probability bucket, and
    EV bucket. Repeat refreshes are deduped by logical opportunity key before
    filtering. Official selections use their exact saved snapshot.
    """
    conn = _connect(db_path)
    try:
        rows = _deduped_rows(conn, scope=scope, market=market)
    finally:
        conn.close()

    report: list[dict[str, Any]] = []
    report.append(_metric_row("overall", "all", rows))

    # By candidate source (candidate vs out_player/reject) - useful context.
    by_source: dict[str, list[dict[str, Any]]] = {}
    for r in rows:
        by_source.setdefault(str(r.get("candidate_source") or "unknown"), []).append(r)
    for key in sorted(by_source):
        report.append(_metric_row("candidate_source", key, by_source[key]))

    # By market (bet_type).
    by_market: dict[str, list[dict[str, Any]]] = {}
    for r in rows:
        by_market.setdefault(str(r.get("bet_type") or "unknown"), []).append(r)
    for key in sorted(by_market):
        report.append(_metric_row("market", key, by_market[key]))

    # By prop type. Include non-prop rows as 'N/A' so the dimension is explicit.
    by_prop: dict[str, list[dict[str, Any]]] = {}
    for r in rows:
        prop = r.get("prop_type")
        key = str(prop) if prop else "N/A"
        by_prop.setdefault(key, []).append(r)
    for key in sorted(by_prop):
        report.append(_metric_row("prop_type", key, by_prop[key]))

    # Market + prop combined (useful for "market/prop" ask).
    by_market_prop: dict[str, list[dict[str, Any]]] = {}
    for r in rows:
        market = str(r.get("bet_type") or "unknown")
        prop = r.get("prop_type")
        key = f"{market}:{prop}" if prop else market
        by_market_prop.setdefault(key, []).append(r)
    for key in sorted(by_market_prop):
        report.append(_metric_row("market_prop", key, by_market_prop[key]))

    # By probability bucket.
    by_prob: dict[str, list[dict[str, Any]]] = {}
    for r in rows:
        bucket = _bucket(_safe_float(r.get("model_prob")), PROB_BUCKETS) or "unknown"
        by_prob.setdefault(bucket, []).append(r)
    # preserve bucket order
    prob_order = [label for *_rest, label in PROB_BUCKETS] + ["unknown"]
    for key in prob_order:
        if key in by_prob:
            report.append(_metric_row("prob_bucket", key, by_prob[key]))

    # By EV bucket.
    by_ev: dict[str, list[dict[str, Any]]] = {}
    for r in rows:
        bucket = _bucket(_safe_float(r.get("ev")), EV_BUCKETS) or "unknown"
        by_ev.setdefault(bucket, []).append(r)
    ev_order = [label for *_rest, label in EV_BUCKETS] + ["unknown"]
    for key in ev_order:
        if key in by_ev:
            report.append(_metric_row("ev_bucket", key, by_ev[key]))

    return report
