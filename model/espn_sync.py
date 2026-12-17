"""
Repeatable ESPN NBA season sync.

Fetches completed regular-season games and player box scores for all 30 NBA
teams from ESPN's public JSON endpoints and stores them in SQLite
(`game_results` and `player_game_stats`), deduplicating against anything that
is already cached.

Usage:
    /usr/bin/python3 model/espn_sync.py --season 2027
    /usr/bin/python3 model/espn_sync.py --season 2027 --db data/betting_model.db
"""
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
import argparse
import json
import os
import sqlite3
import sys
import time

import pandas as pd
import requests

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import DATABASE_PATH
from model.database import create_tables, get_connection, save_game_result, save_player_game_stats
from model.utils import parse_minutes

ESPN_BASE = "https://site.api.espn.com/apis/site/v2/sports/basketball/nba"


def _default_espn_season():
    """ESPN labels a season by its ending year (2026-27 -> 2027)."""
    try:
        from config import NBA_CURRENT_SEASON_YEAR

        return int(NBA_CURRENT_SEASON_YEAR) + 1
    except Exception:
        return 2027


DEFAULT_ESPN_SEASON = _default_espn_season()
DEFAULT_MAX_WORKERS = 8
REQUEST_TIMEOUT = 20
REQUEST_RETRIES = 3
REGULAR_SEASON_TYPE_ID = "2"

# ESPN's own team abbreviations (these are what the schedule endpoint expects).
ESPN_TEAMS = (
    "ATL", "BOS", "BKN", "CHA", "CHI", "CLE", "DAL", "DEN", "DET", "GS",
    "HOU", "IND", "LAC", "LAL", "MEM", "MIA", "MIL", "MIN", "NO", "NY",
    "OKC", "ORL", "PHI", "PHX", "POR", "SAC", "SA", "TOR", "UTAH", "WSH",
)

# ESPN abbreviation -> canonical abbreviation used throughout the app.
ESPN_TO_STANDARD_ABBREV = {
    "GS": "GSW",
    "NO": "NOP",
    "NY": "NYK",
    "SA": "SAS",
    "UTAH": "UTA",
    "WSH": "WAS",
}

try:
    from zoneinfo import ZoneInfo

    _EASTERN = ZoneInfo("America/New_York")
except Exception:  # pragma: no cover - macOS/Linux always ship tzdata
    from datetime import timedelta

    _EASTERN = timezone(timedelta(hours=-5))


def normalize_team_abbrev(abbrev):
    """Map an ESPN team abbreviation to the app's canonical abbreviation."""
    if not abbrev:
        return abbrev
    key = str(abbrev).strip().upper()
    return ESPN_TO_STANDARD_ABBREV.get(key, key)


def _fetch_json(url, timeout=REQUEST_TIMEOUT, retries=REQUEST_RETRIES):
    """GET a JSON document with bounded retries and exponential backoff."""
    last_error = None
    for attempt in range(retries):
        try:
            response = requests.get(
                url,
                timeout=timeout,
                headers={"User-Agent": "bettingapp/1.0 (+espn-sync)"},
            )
            response.raise_for_status()
            return response.json()
        except Exception as exc:  # network error, timeout, bad JSON, HTTP error
            last_error = exc
            if attempt < retries - 1:
                time.sleep(1.5 * (attempt + 1))
    raise RuntimeError(f"ESPN request failed after {retries} attempts: {url} ({last_error})") from last_error


def _eastern_game_date(iso_timestamp):
    """Convert ESPN's UTC tip-off timestamp to the US/Eastern calendar date."""
    if not iso_timestamp:
        return None
    try:
        dt = datetime.fromisoformat(str(iso_timestamp).replace("Z", "+00:00"))
    except ValueError:
        return str(iso_timestamp)[:10]
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(_EASTERN).strftime("%Y-%m-%d")


def _score_value(competitor):
    score = competitor.get("score")
    if isinstance(score, dict):
        score = score.get("value")
    try:
        return int(score)
    except (TypeError, ValueError):
        return None


def _parse_event(event):
    """Return a normalized game dict for a completed regular-season event."""
    season_type = event.get("seasonType") or {}
    type_id = str(season_type.get("id", REGULAR_SEASON_TYPE_ID))
    if type_id != REGULAR_SEASON_TYPE_ID and season_type.get("name") != "Regular Season":
        return None

    competitions = event.get("competitions") or []
    if not competitions:
        return None
    competition = competitions[0]
    if not (competition.get("status") or {}).get("type", {}).get("completed"):
        return None

    home = away = None
    for competitor in competition.get("competitors") or []:
        side = competitor.get("homeAway")
        team = normalize_team_abbrev((competitor.get("team") or {}).get("abbreviation"))
        score = _score_value(competitor)
        if side == "home":
            home = (team, score)
        elif side == "away":
            away = (team, score)
    if not home or not away or home[1] is None or away[1] is None:
        return None

    game_date = _eastern_game_date(event.get("date") or competition.get("date"))
    if not game_date or not home[0] or not away[0]:
        return None

    return {
        "game_id": f"espn_{event['id']}",
        "espn_id": str(event["id"]),
        "game_date": game_date,
        "home_team": home[0],
        "away_team": away[0],
        "home_score": home[1],
        "away_score": away[1],
        "winner": home[0] if home[1] > away[1] else away[0],
    }


def fetch_team_schedule(espn_team, espn_season=DEFAULT_ESPN_SEASON):
    """Fetch completed regular-season games for one ESPN team abbreviation."""
    url = f"{ESPN_BASE}/teams/{espn_team}/schedule?season={int(espn_season)}"
    payload = _fetch_json(url)
    games = []
    for event in payload.get("events") or []:
        game = _parse_event(event)
        if game:
            games.append(game)
    return games


def _stat_int(value):
    """Parse an ESPN numeric stat cell (int, float, numeric string, or '--')."""
    try:
        return int(float(value))
    except (TypeError, ValueError):
        return 0


def _made_count(value):
    """Parse an ESPN 'made-attempted' cell (e.g. '3-7') into made count."""
    if value is None:
        return 0
    text = str(value).strip()
    if not text or text in ("--", "-"):
        return 0
    return _stat_int(text.split("-")[0])


def fetch_game_box_score(espn_id, game_date):
    """Fetch and normalize player box scores for a single ESPN event."""
    payload = _fetch_json(f"{ESPN_BASE}/summary?event={espn_id}")
    players = (payload.get("boxscore") or {}).get("players") or []

    rows = []
    for team_block in players:
        team_abbrev = normalize_team_abbrev((team_block.get("team") or {}).get("abbreviation"))
        for stat_group in team_block.get("statistics") or []:
            keys = stat_group.get("keys") or []
            if not keys:
                continue
            for athlete in stat_group.get("athletes") or []:
                if athlete.get("didNotPlay"):
                    continue
                player = athlete.get("athlete") or {}
                player_name = player.get("displayName")
                player_id = player.get("id")
                if not player_name or not player_id:
                    continue
                stats = dict(zip(keys, athlete.get("stats") or []))
                minutes = stats.get("minutes")
                if minutes is None or parse_minutes(minutes) <= 0.0:
                    continue
                rows.append({
                    "game_id": f"espn_{espn_id}",
                    "game_date": game_date,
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


def _open_connection(db_path=None):
    """Open the app DB (or an explicit path) and ensure the schema exists."""
    if db_path:
        conn = sqlite3.connect(db_path)
        create_tables(conn)
        return conn, True
    return get_connection(), True


def _load_existing_keys(conn):
    """Load existing game-result tuples and box-score keys for deduplication.

    Returns (existing_results, existing_box_game_ids, existing_box_team_dates):
      - existing_results: {(game_date, home_team, away_team)} from game_results
      - existing_box_game_ids: {game_id} present in player_game_stats
      - existing_box_team_dates: {(game_date, team)} present in player_game_stats
    """
    existing_results = set()
    for row in conn.execute("SELECT game_date, home_team, away_team FROM game_results"):
        if not row[0]:
            continue
        existing_results.add((
            str(row[0])[:10],
            normalize_team_abbrev(row[1]),
            normalize_team_abbrev(row[2]),
        ))
    existing_box_game_ids = set()
    existing_box_team_dates = set()
    for game_id, game_date, team in conn.execute(
        "SELECT DISTINCT game_id, game_date, team FROM player_game_stats"
    ):
        if game_id is not None:
            existing_box_game_ids.add(str(game_id))
        if game_date and team:
            existing_box_team_dates.add((str(game_date)[:10], normalize_team_abbrev(team)))
    return existing_results, existing_box_game_ids, existing_box_team_dates


def _has_box_score(game, existing_box_game_ids, existing_box_team_dates):
    if game["game_id"] in existing_box_game_ids:
        return True
    return (
        (game["game_date"], game["home_team"]) in existing_box_team_dates
        and (game["game_date"], game["away_team"]) in existing_box_team_dates
    )


def sync_espn_season(espn_season=DEFAULT_ESPN_SEASON, db_path=None,
                     max_workers=DEFAULT_MAX_WORKERS, verbose=True):
    """
    Sync completed ESPN regular-season games and player box scores into SQLite.

    `game_results` (matched on date/home/away) and `player_game_stats` (matched
    on `espn_{event_id}` or on both teams having rows for that date) are checked
    independently: a game is skipped only when both are already present.
    Returns a summary dict.
    """
    espn_season = int(espn_season)
    errors = []

    if verbose:
        print(f"ESPN sync | season {espn_season} | {len(ESPN_TEAMS)} teams")

    # 1. Fetch every team's schedule concurrently (events appear twice - once
    #    per team - and are deduplicated by ESPN event id).
    games_by_id = {}
    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        futures = {
            executor.submit(fetch_team_schedule, team, espn_season): team
            for team in ESPN_TEAMS
        }
        for future in as_completed(futures):
            team = futures[future]
            try:
                for game in future.result():
                    games_by_id[game["espn_id"]] = game
            except Exception as exc:
                errors.append(f"{team} schedule: {exc}")

    all_games = sorted(games_by_id.values(), key=lambda g: (g["game_date"], g["home_team"]))
    if verbose:
        print(f"  Completed regular-season games found: {len(all_games)}")

    # 2. Check game_results and player_game_stats independently so a game whose
    #    score is cached but whose box score is missing still gets backfilled.
    conn, _ = _open_connection(db_path)
    games_inserted = 0
    box_games_inserted = 0
    rows_inserted = 0
    duplicates = 0
    try:
        existing_results, existing_box_ids, existing_box_team_dates = _load_existing_keys(conn)

        missing_results = []
        missing_box = []
        for game in all_games:
            key = (game["game_date"], game["home_team"], game["away_team"])
            has_result = key in existing_results
            has_box = _has_box_score(game, existing_box_ids, existing_box_team_dates)
            if has_result and has_box:
                duplicates += 1
                continue
            if not has_result:
                missing_results.append(game)
            if not has_box:
                missing_box.append(game)

        if verbose:
            print(f"  Already synced (skipped): {duplicates}")
            print(f"  Missing game results: {len(missing_results)}")
            print(f"  Missing box scores to fetch: {len(missing_box)}")

        for game in missing_results:
            key = (game["game_date"], game["home_team"], game["away_team"])
            if key in existing_results:
                continue
            save_game_result(game, conn=conn)
            existing_results.add(key)
            games_inserted += 1

        if missing_box:
            # 3. Fetch box scores concurrently; write sequentially so SQLite
            #    stays single-threaded.
            with ThreadPoolExecutor(max_workers=max_workers) as executor:
                futures = {
                    executor.submit(
                        fetch_game_box_score, game["espn_id"], game["game_date"]
                    ): game
                    for game in missing_box
                }
                for future in as_completed(futures):
                    game = futures[future]
                    try:
                        rows = future.result()
                    except Exception as exc:
                        errors.append(f"{game['game_id']}: {exc}")
                        continue

                    if rows:
                        rows_inserted += save_player_game_stats(
                            pd.DataFrame(rows), conn=conn
                        )
                        box_games_inserted += 1
                        existing_box_ids.add(game["game_id"])
                        existing_box_team_dates.add((game["game_date"], game["home_team"]))
                        existing_box_team_dates.add((game["game_date"], game["away_team"]))
                    if verbose:
                        print(
                            f"  + box {game['game_date']} {game['away_team']} @ "
                            f"{game['home_team']} ({len(rows)} players)"
                        )
    finally:
        conn.close()

    summary = {
        "espn_season": espn_season,
        "teams_scanned": len(ESPN_TEAMS),
        "completed_games_found": len(all_games),
        "duplicate_games_skipped": duplicates,
        "new_games_inserted": games_inserted,
        "box_score_games_inserted": box_games_inserted,
        "player_rows_inserted": rows_inserted,
        "errors": errors,
    }
    if verbose:
        print(
            f"  Result: {games_inserted} new games | {box_games_inserted} box scores "
            f"| {rows_inserted} player rows "
            f"| {duplicates} duplicates skipped | {len(errors)} errors"
        )
    return summary


def main(argv=None):
    parser = argparse.ArgumentParser(description="Sync ESPN NBA games and box scores into SQLite")
    parser.add_argument("--season", type=int, default=DEFAULT_ESPN_SEASON,
                        help=f"ESPN season year (default {DEFAULT_ESPN_SEASON}; 2027 = 2026-27 season)")
    parser.add_argument("--db", default=None, help="Optional SQLite database path")
    parser.add_argument("--workers", type=int, default=DEFAULT_MAX_WORKERS,
                        help="Concurrent request workers (default: 8)")
    args = parser.parse_args(argv)

    summary = sync_espn_season(
        espn_season=args.season, db_path=args.db, max_workers=args.workers
    )
    print(json.dumps(summary, indent=2))
    return 0 if not summary["errors"] else 1


if __name__ == "__main__":
    sys.exit(main())
