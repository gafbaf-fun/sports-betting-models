"""
Supplemental grading for pending NBA forecasts whose event was missed by the
regular-season ESPN sync (NBA Cup finals, postseason, play-in, ...).

``model.espn_sync.sync_espn_season`` only stores regular-season games, so
forecasts archived for Cup/postseason events can stay PENDING forever even
though ESPN has a final summary for them.  This module finds those rows,
fetches the ESPN summary for each distinct event (bounded), verifies that
it is a completed final matching the row's teams and Eastern slate date,
and grades the rows with the existing
``model.nba_opportunities.settle_opportunities`` logic in an *isolated
temporary database* seeded with the fetched result/box score.  Only the
resulting grades are copied back to the real ``nba_opportunities`` archive;
``game_results`` / ``player_game_stats`` and every ledger/training table in
the real database are never written by this module.
"""

from __future__ import annotations

import os
import re
import sqlite3
import sys
import tempfile
from datetime import date, datetime

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from config import DATABASE_PATH, TEAM_NAME_TO_ABBREV
from model import espn_sync, nba_opportunities
from model.database import create_tables
from model.espn_sync import (
    ESPN_BASE,
    _EASTERN,
    _eastern_game_date,
    _fetch_json,
    _made_count,
    _score_value,
    _stat_int,
    fetch_game_box_score,
    normalize_team_abbrev,
)
from model.nba_opportunities import settle_opportunities
from model.utils import parse_minutes

# Bounds for one supplemental run: at most this many distinct ESPN events are
# fetched, each with a single bounded request through the project utility
# ``model.espn_sync._fetch_json`` (timeout/retries below).
MAX_EVENTS = 20
MAX_AGE_DAYS = 60
RECENT_MAX_AGE_DAYS = MAX_AGE_DAYS
REQUEST_TIMEOUT = 10
REQUEST_RETRIES = 1

_ESPN_ID_RE = re.compile(r"espn_(\d+)")
_PLAIN_DATE_RE = re.compile(r"\d{4}-\d{2}-\d{2}")

_DEFAULT_FETCH_JSON = _fetch_json
_DEFAULT_SETTLE = settle_opportunities
_DEFAULT_FETCH_BOX = fetch_game_box_score

_GRADE_FIELDS = (
    "actual_result",
    "correct",
    "profit_loss",
    "settled_at",
    "actual_stat",
    "actual_minutes",
    "graded_game_id",
    "grade_note",
)


def _resolve_fetch_json():
    """Return the ESPN JSON fetcher, honouring patches on either module."""
    local = globals().get("_fetch_json")
    if local is not None and local is not _DEFAULT_FETCH_JSON:
        return local
    remote = getattr(espn_sync, "_fetch_json", None)
    if remote is not None and remote is not _DEFAULT_FETCH_JSON:
        return remote
    espn_odds = sys.modules.get("model.espn_odds")
    if espn_odds is not None:
        remote = getattr(espn_odds, "_fetch_json", None)
        if remote is not None and remote is not _DEFAULT_FETCH_JSON:
            return remote
    return local or remote or _DEFAULT_FETCH_JSON


def _resolve_settle():
    """Return ``settle_opportunities``, honouring patches on either module."""
    local = globals().get("settle_opportunities")
    if local is not None and local is not _DEFAULT_SETTLE:
        return local
    remote = getattr(nba_opportunities, "settle_opportunities", None)
    if remote is not None and remote is not _DEFAULT_SETTLE:
        return remote
    return local or remote or _DEFAULT_SETTLE


def _resolve_boxscore_fetcher():
    """Patched ``fetch_game_box_score`` if any, else None (parse the payload)."""
    local = globals().get("fetch_game_box_score")
    if local is not None and local is not _DEFAULT_FETCH_BOX:
        return local
    remote = getattr(espn_sync, "fetch_game_box_score", None)
    if remote is not None and remote is not _DEFAULT_FETCH_BOX:
        return remote
    return None


def _normalize_box_rows(rows, game):
    normalized = []
    for row in rows or []:
        if not isinstance(row, dict) or not row.get("player_name"):
            continue
        normalized.append({
            "game_id": game["game_id"],
            "game_date": game["game_date"],
            "player_name": row.get("player_name"),
            "player_id": str(row.get("player_id") or ""),
            "team": _canonical_team(row.get("team")),
            "pts": row.get("pts", 0),
            "reb": row.get("reb", 0),
            "ast": row.get("ast", 0),
            "fg3m": row.get("fg3m", 0),
            "blk": row.get("blk", 0),
            "stl": row.get("stl", 0),
            "tov": row.get("tov", row.get("turnover", 0)),
            "min": str(row.get("min") or "0"),
        })
    return normalized


def _boxscore_rows(payload, game):
    """Rows from the fetched summary; fall back to a patched box fetcher."""
    rows = _parse_boxscore_rows(payload, game)
    if rows:
        return rows
    fetcher = _resolve_boxscore_fetcher()
    if fetcher is None:
        return rows
    try:
        fetched = fetcher(game["espn_id"], game["game_date"])
    except TypeError:
        try:
            fetched = fetcher(game["espn_id"])
        except Exception:
            return rows
    except Exception:
        return rows
    if isinstance(fetched, list):
        return _normalize_box_rows(fetched, game)
    return rows


def _call_fetch_json(url, timeout, retries):
    fetch = _resolve_fetch_json()
    try:
        return fetch(url, timeout=timeout, retries=retries)
    except TypeError:
        # A url-only fake/utility signature: one plain, still bounded, retry.
        return fetch(url)


def _today_eastern(today=None):
    if today is None:
        return datetime.now(_EASTERN).date()
    if isinstance(today, datetime):
        if today.tzinfo is not None:
            return today.astimezone(_EASTERN).date()
        return today.date()
    if isinstance(today, date):
        return today
    parsed = _parse_iso_date(today)
    if parsed is None:
        raise ValueError(f"unparseable today value: {today!r}")
    return parsed


def _parse_iso_date(value):
    if value is None:
        return None
    if isinstance(value, datetime):
        return value.date()
    if isinstance(value, date):
        return value
    text = str(value).strip()
    if not text:
        return None
    try:
        return date.fromisoformat(text[:10])
    except ValueError:
        return None


def _summary_eastern_date(value):
    """Eastern calendar date for an ESPN timestamp (plain dates pass through)."""
    if value is None:
        return None
    text = str(value).strip()
    if not text:
        return None
    if _PLAIN_DATE_RE.fullmatch(text):
        return text
    return _eastern_game_date(text)


def _canonical_team(value):
    if value is None:
        return ""
    text = str(value).strip()
    if not text:
        return ""
    mapped = TEAM_NAME_TO_ABBREV.get(text) or TEAM_NAME_TO_ABBREV.get(text.title())
    if mapped:
        return mapped
    return normalize_team_abbrev(text.upper())


def _team_abbrev_from_team_dict(team):
    if not isinstance(team, dict):
        return ""
    for key in ("abbreviation", "shortDisplayName", "displayName", "name"):
        abbrev = _canonical_team(team.get(key))
        if abbrev:
            return abbrev
    return ""


_FINAL_STATUS_NAMES = {"STATUS_FINAL", "FINAL"}
_REJECTED_STATUS_MARKERS = ("POSTPON", "CANCEL")


def _normalized_status_name(value):
    return str(value or "").strip().upper().replace(" ", "_").replace("-", "_")


def _status_is_rejected(status):
    """True when a status explicitly says postponed/canceled/cancelled."""
    if not isinstance(status, dict):
        return False
    stype = status.get("type")
    names = []
    texts = []
    if isinstance(stype, str):
        names.append(stype)
    elif isinstance(stype, dict):
        names.append(stype.get("name"))
        texts.extend(
            str(stype.get(key) or "")
            for key in ("description", "detail", "shortDetail")
        )
    names.append(status.get("name"))
    texts.extend(
        str(status.get(key) or "")
        for key in ("description", "detail", "shortDetail")
    )
    candidates = [_normalized_status_name(name) for name in names]
    candidates.extend(_normalized_status_name(text) for text in texts)
    return any(
        marker in value
        for value in candidates if value
        for marker in _REJECTED_STATUS_MARKERS
    )


def _completed_is_true(value):
    if value is True:
        return True
    if isinstance(value, str):
        return value.strip().lower() == "true"
    return isinstance(value, int) and not isinstance(value, bool) and value == 1


def _status_is_final(status):
    """True only for a verified final: ``completed`` true or ``STATUS_FINAL``.

    ``state == "post"`` alone is never sufficient: ESPN also reports
    postponed/canceled games (0-0, ``completed`` false) in the post state.
    Postponed/canceled statuses are rejected outright, even if another
    field claims completion or final.
    """
    if not isinstance(status, dict):
        return False
    if _status_is_rejected(status):
        return False
    stype = status.get("type")
    names = []
    completed_values = []
    if isinstance(stype, str):
        names.append(stype)
    elif isinstance(stype, dict):
        names.append(stype.get("name"))
        if "completed" in stype:
            completed_values.append(stype.get("completed"))
    names.append(status.get("name"))
    if "completed" in status:
        completed_values.append(status.get("completed"))
    if any(
        _normalized_status_name(name) in _FINAL_STATUS_NAMES
        for name in names if name
    ):
        return True
    return any(_completed_is_true(value) for value in completed_values)


def _find_competition(payload):
    """Return (competition, context_dicts) for the common ESPN summary shapes."""
    header = payload.get("header") if isinstance(payload.get("header"), dict) else {}
    event = payload.get("event") if isinstance(payload.get("event"), dict) else {}
    events = payload.get("events") if isinstance(payload.get("events"), list) else []
    first_event = events[0] if events and isinstance(events[0], dict) else {}
    contexts = [c for c in (first_event, header, event, payload) if c]

    if isinstance(payload.get("competitors"), list):
        return payload, contexts
    for container in (header, first_event, event, payload):
        competitions = container.get("competitions") if isinstance(container, dict) else None
        if isinstance(competitions, list) and competitions and isinstance(competitions[0], dict):
            return competitions[0], contexts
    return None, contexts


def _parse_summary_game(payload, expected_digits):
    """Parse/verify an ESPN summary. Returns (game_dict|None, reason)."""
    if not isinstance(payload, dict):
        return None, "malformed"

    competition, contexts = _find_competition(payload)
    if competition is None:
        return None, "malformed"

    # If the payload identifies its event, it must be the one requested.
    for context in contexts:
        event_id = context.get("id")
        if event_id is not None and str(event_id).strip():
            if str(event_id).strip() != str(expected_digits).strip():
                return None, "event_id_mismatch"
            break

    statuses = [competition.get("status")]
    statuses.extend(c.get("status") for c in contexts)
    dict_statuses = [s for s in statuses if isinstance(s, dict)]
    # A postponed/canceled marker anywhere in the summary vetoes grading,
    # even if a duplicate/context status happened to look final.
    if any(_status_is_rejected(s) for s in dict_statuses):
        return None, "not_final"
    if not any(_status_is_final(s) for s in dict_statuses):
        return None, "not_final"

    raw_date = None
    for source in [competition] + list(contexts):
        if isinstance(source, dict) and source.get("date"):
            raw_date = source.get("date")
            break
    game_date = _summary_eastern_date(raw_date)
    if not game_date:
        return None, "missing_date"

    home = away = None
    for competitor in competition.get("competitors") or []:
        if not isinstance(competitor, dict):
            continue
        side = competitor.get("homeAway")
        team = _team_abbrev_from_team_dict(competitor.get("team"))
        score = _score_value(competitor)
        if side == "home":
            home = (team, score)
        elif side == "away":
            away = (team, score)
    if not home or not away or not home[0] or not away[0] or home[1] is None or away[1] is None:
        return None, "malformed"

    home_score, away_score = home[1], away[1]
    winner = None
    if home_score > away_score:
        winner = home[0]
    elif away_score > home_score:
        winner = away[0]

    return {
        "game_id": f"espn_{expected_digits}",
        "espn_id": str(expected_digits),
        "game_date": game_date,
        "home_team": home[0],
        "away_team": away[0],
        "home_score": home_score,
        "away_score": away_score,
        "winner": winner,
    }, "ok"


def _parse_boxscore_rows(payload, game):
    """Player rows from an already-fetched summary (mirrors espn_sync parsing)."""
    rows = []
    players = ((payload.get("boxscore") or {}).get("players") or []) if isinstance(payload, dict) else []
    for team_block in players:
        if not isinstance(team_block, dict):
            continue
        team_abbrev = _team_abbrev_from_team_dict(team_block.get("team"))
        for stat_group in team_block.get("statistics") or []:
            if not isinstance(stat_group, dict):
                continue
            keys = stat_group.get("keys") or []
            if not keys:
                continue
            for athlete in stat_group.get("athletes") or []:
                if not isinstance(athlete, dict) or athlete.get("didNotPlay"):
                    continue
                player = athlete.get("athlete") or {}
                if not isinstance(player, dict):
                    continue
                player_name = player.get("displayName")
                player_id = player.get("id")
                if not player_name or player_id is None:
                    continue
                stats = dict(zip(keys, athlete.get("stats") or []))
                minutes = stats.get("minutes")
                try:
                    if minutes is None or parse_minutes(minutes) <= 0.0:
                        continue
                except Exception:
                    continue
                rows.append({
                    "game_id": game["game_id"],
                    "game_date": game["game_date"],
                    "player_name": player_name,
                    "player_id": str(player_id),
                    "team": team_abbrev,
                    "pts": _stat_int(stats.get("points")),
                    "reb": _stat_int(stats.get("rebounds")),
                    "ast": _stat_int(stats.get("assists")),
                    "fg3m": _made_count(
                        stats.get("threePointFieldGoalsMade-threePointFieldGoalsAttempted")
                    ),
                    "blk": _stat_int(stats.get("blocks")),
                    "stl": _stat_int(stats.get("steals")),
                    "tov": _stat_int(stats.get("turnovers")),
                    "min": str(minutes),
                })
    return rows


def _row_matches_game(row, game):
    slate_date = _parse_iso_date(row.get("slate_date") or row.get("game_date"))
    if slate_date is None or str(slate_date) != str(game["game_date"])[:10]:
        return False
    game_teams = {game["home_team"], game["away_team"]}
    home = _canonical_team(row.get("home_team"))
    away = _canonical_team(row.get("away_team"))
    if home and away:
        return {home, away} == game_teams
    team = _canonical_team(row.get("team"))
    opponent = _canonical_team(row.get("opponent"))
    if team and opponent:
        return {team, opponent} == game_teams
    if team:
        return team in game_teams
    if home:
        return home in game_teams
    if away:
        return away in game_teams
    return False


def _table_names(conn):
    try:
        return {r[0] for r in conn.execute(
            "SELECT name FROM sqlite_master WHERE type='table'"
        ).fetchall()}
    except sqlite3.Error:
        return set()


def _table_columns(conn, table):
    try:
        return {row[1] for row in conn.execute(f"PRAGMA table_info({table})").fetchall()}
    except sqlite3.Error:
        return set()


def _grade_in_isolated_db(matched_rows, games_by_id, box_rows_by_game):
    """Grade matched rows in a throwaway DB. Returns (grade_updates, errors)."""
    updates = []
    settle_errors = 0
    with tempfile.TemporaryDirectory(prefix="nba_missing_events_") as tmpdir:
        temp_db = os.path.join(tmpdir, "isolated.db")
        conn = nba_opportunities._connect(temp_db)
        try:
            create_tables(conn)
            opp_cols = _table_columns(conn, "nba_opportunities")
            for row in matched_rows:
                cols = [c for c in row if c in opp_cols and not c.startswith("_")]
                if "id" not in cols:
                    continue
                values = []
                for col in cols:
                    # Canonical espn_<digits> id so the isolated settle lookup hits.
                    values.append(row.get("_canonical_game_id") if col == "game_id" else row.get(col))
                placeholders = ", ".join(["?"] * len(cols))
                conn.execute(
                    f"INSERT INTO nba_opportunities ({', '.join(cols)}) VALUES ({placeholders})",
                    values,
                )
            for game in games_by_id.values():
                conn.execute(
                    """INSERT OR IGNORE INTO game_results
                       (game_id, game_date, home_team, away_team, home_score, away_score, winner)
                       VALUES (?, ?, ?, ?, ?, ?, ?)""",
                    (
                        game["game_id"], game["game_date"], game["home_team"],
                        game["away_team"], game["home_score"], game["away_score"],
                        game["winner"],
                    ),
                )
            for game_rows in box_rows_by_game.values():
                conn.executemany(
                    """INSERT OR IGNORE INTO player_game_stats
                       (game_id, game_date, player_name, player_id, team,
                        pts, reb, ast, fg3m, blk, stl, tov, min)
                       VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                    [
                        (
                            r["game_id"], r["game_date"], r["player_name"], r["player_id"],
                            r["team"], r["pts"], r["reb"], r["ast"], r["fg3m"],
                            r["blk"], r["stl"], r["tov"], r["min"],
                        )
                        for r in game_rows
                    ],
                )
            conn.commit()
        finally:
            conn.close()

        summary = _resolve_settle()(db_path=temp_db)
        if isinstance(summary, dict):
            try:
                settle_errors = int(summary.get("errors") or 0)
            except (TypeError, ValueError):
                settle_errors = 0

        conn = sqlite3.connect(temp_db)
        conn.row_factory = sqlite3.Row
        try:
            wanted = [row["id"] for row in matched_rows if row.get("id") is not None]
            if not wanted:
                return updates, settle_errors
            placeholders = ", ".join(["?"] * len(wanted))
            cols = [c for c in _GRADE_FIELDS if c in _table_columns(conn, "nba_opportunities")]
            rows = conn.execute(
                f"SELECT id, {', '.join(cols)} FROM nba_opportunities WHERE id IN ({placeholders})",
                wanted,
            ).fetchall()
            for row in rows:
                result = str(dict(row).get("actual_result") or "").upper()
                if result and result != "PENDING":
                    updates.append(dict(row))
        finally:
            conn.close()
    return updates, settle_errors


def grade_missing_events(db_path=None, *, max_events=None, max_age_days=None,
                         today=None, timeout=None, retries=None):
    """Grade pending opportunities whose ESPN event result was never synced.

    Only pending ``nba_opportunities`` rows with a valid ``espn_<digits>``
    game id, a recent past Eastern slate date (strictly before today and at
    most ``MAX_AGE_DAYS`` old), and no ``game_results`` row are considered.
    Each distinct event is fetched once (bounded by ``max_events``), must be
    a verified final whose teams/date match the row, and is graded via
    ``settle_opportunities`` in an isolated temporary database.  Only
    non-PENDING grades are persisted, and only to the pending archive row
    itself -- the real ledger/training tables are never touched.

    Returns a counts dict including ``errors`` (plus ``scanned``,
    ``eligible``, ``events``, ``requests``, ``fetched``, ``verified_final``,
    ``graded``/``settled``, ``wins``, ``losses``, ``pushes``, ``dnp``,
    ``pending`` and ``skipped``).
    """
    counts = {
        "scanned": 0,
        "eligible": 0,
        "events": 0,
        "events_found": 0,
        "events_attempted": 0,
        "requests": 0,
        "fetched": 0,
        "verified_final": 0,
        "graded": 0,
        "settled": 0,
        "wins": 0,
        "losses": 0,
        "pushes": 0,
        "dnp": 0,
        "pending": 0,
        "skipped": 0,
        "errors": 0,
    }
    max_events_value = max(0, int(max_events if max_events is not None else globals().get("MAX_EVENTS", 20)))
    max_age_value = int(max_age_days if max_age_days is not None else globals().get("MAX_AGE_DAYS", 60))
    timeout_value = timeout if timeout is not None else globals().get("REQUEST_TIMEOUT", 10)
    retries_value = retries if retries is not None else globals().get("REQUEST_RETRIES", 1)
    today_eastern = _today_eastern(today)
    resolved_path = str(db_path) if db_path else str(DATABASE_PATH)

    if not os.path.exists(resolved_path):
        counts["errors"] += 1
        return counts

    conn = None
    try:
        conn = sqlite3.connect(resolved_path)
        conn.row_factory = sqlite3.Row
        tables = _table_names(conn)
        if "nba_opportunities" not in tables:
            # No archive yet: nothing pending to grade (and do not create it).
            return counts

        try:
            pending_rows = [
                dict(r) for r in conn.execute(
                    """SELECT * FROM nba_opportunities
                       WHERE actual_result IS NULL OR UPPER(actual_result) = 'PENDING'
                       ORDER BY slate_date ASC, id ASC"""
                ).fetchall()
            ]
        except sqlite3.Error:
            counts["errors"] += 1
            return counts
        counts["scanned"] = len(pending_rows)

        existing_result_ids = set()
        if "game_results" in tables and "game_id" in _table_columns(conn, "game_results"):
            try:
                existing_result_ids = {
                    str(r[0]).strip()
                    for r in conn.execute("SELECT game_id FROM game_results").fetchall()
                    if r[0] is not None
                }
            except sqlite3.Error:
                existing_result_ids = set()

        eligible_rows = []
        for row in pending_rows:
            raw_game_id = str(row.get("game_id") or "").strip()
            match = _ESPN_ID_RE.fullmatch(raw_game_id)
            if not match:
                continue
            slate_date = _parse_iso_date(row.get("slate_date") or row.get("game_date"))
            if slate_date is None:
                continue
            age_days = (today_eastern - slate_date).days
            if age_days < 1 or age_days > max_age_value:
                continue
            if raw_game_id in existing_result_ids:
                continue
            candidate = dict(row)
            candidate["_canonical_game_id"] = raw_game_id
            candidate["_espn_digits"] = match.group(1)
            eligible_rows.append(candidate)
        counts["eligible"] = len(eligible_rows)

        groups = {}
        for row in eligible_rows:
            groups.setdefault(row["_canonical_game_id"], []).append(row)
        counts["events"] = len(groups)
        counts["events_found"] = len(groups)
        selected_ids = list(groups.keys())[:max_events_value]
        counts["events_attempted"] = len(selected_ids)

        matched_rows = []
        games_by_id = {}
        box_rows_by_game = {}
        base_url = str(globals().get("ESPN_BASE") or ESPN_BASE).rstrip("/")

        for canonical_id in selected_ids:
            rows_for_event = groups[canonical_id]
            digits = rows_for_event[0]["_espn_digits"]
            counts["requests"] += 1
            try:
                payload = _call_fetch_json(
                    f"{base_url}/summary?event={digits}", timeout_value, retries_value
                )
            except Exception:
                counts["errors"] += 1
                continue
            if not isinstance(payload, dict):
                counts["errors"] += 1
                continue
            counts["fetched"] += 1

            game, reason = _parse_summary_game(payload, digits)
            if game is None:
                if reason == "malformed":
                    counts["errors"] += 1
                continue
            counts["verified_final"] += 1

            matched = [r for r in rows_for_event if _row_matches_game(r, game)]
            if not matched:
                continue
            games_by_id[canonical_id] = game
            box_rows_by_game[canonical_id] = _boxscore_rows(payload, game)
            matched_rows.extend(matched)

        grade_updates = []
        if matched_rows:
            try:
                grade_updates, settle_errors = _grade_in_isolated_db(
                    matched_rows, games_by_id, box_rows_by_game
                )
                counts["errors"] += int(settle_errors or 0)
            except Exception:
                counts["errors"] += 1
                grade_updates = []

        if grade_updates:
            real_cols = _table_columns(conn, "nba_opportunities")
            fields = [c for c in _GRADE_FIELDS if c in real_cols]
            if "actual_result" not in fields:
                counts["errors"] += 1
            else:
                assignments = ", ".join(f"{c} = ?" for c in fields)
                for update in grade_updates:
                    try:
                        cur = conn.execute(
                            f"""UPDATE nba_opportunities SET {assignments}
                                WHERE id = ?
                                  AND (actual_result IS NULL OR UPPER(actual_result) = 'PENDING')""",
                            [update.get(c) for c in fields] + [update.get("id")],
                        )
                    except sqlite3.Error:
                        counts["errors"] += 1
                        continue
                    if cur.rowcount != 1:
                        continue
                    counts["graded"] += 1
                    result = str(update.get("actual_result") or "").upper()
                    if result == "WIN":
                        counts["wins"] += 1
                    elif result == "LOSS":
                        counts["losses"] += 1
                    elif result == "PUSH":
                        counts["pushes"] += 1
                    elif result == "DNP":
                        counts["dnp"] += 1
                conn.commit()

        counts["settled"] = counts["graded"]
        counts["pending"] = counts["eligible"] - counts["graded"]
        counts["skipped"] = counts["scanned"] - counts["graded"]
        return counts
    finally:
        if conn is not None:
            conn.close()
