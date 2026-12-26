"""
BALLDONTLIE NBA data fetching module.
Primary data source for games, player box scores, season averages, and injuries.
"""
from datetime import datetime, timedelta
import os
import re
import sys
import time
import pandas as pd
from balldontlie import BalldontlieAPI

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import BALLDONTLIE_API_KEY, NBA_CURRENT_SEASON_YEAR

api = BalldontlieAPI(api_key=BALLDONTLIE_API_KEY)
RATE_LIMIT_DELAY = 1.0  # All-Star tier: 60 req/min

_teams_cache = None

_STAT_FIELDS = (
    "min", "pts", "reb", "ast", "stl", "blk", "turnover",
    "fg_pct", "fg3m", "fg3a", "fg3_pct", "fgm", "fga",
    "ftm", "fta", "ft_pct", "oreb", "dreb",
)


def _paginate(list_fn, **kwargs):
    """Yield every item across cursor-paginated BALLDONTLIE responses."""
    cursor = None
    while True:
        time.sleep(RATE_LIMIT_DELAY)
        req_kwargs = dict(kwargs)
        if cursor is not None:
            req_kwargs["cursor"] = cursor
        response = list_fn(**req_kwargs)
        for item in response.data:
            yield item
        next_cursor = getattr(getattr(response, "meta", None), "next_cursor", None)
        if not next_cursor:
            break
        cursor = next_cursor


def fetch_teams(force_refresh=False):
    """Fetch all NBA teams (cached in memory for the session)."""
    global _teams_cache
    if _teams_cache is not None and not force_refresh:
        return _teams_cache
    time.sleep(RATE_LIMIT_DELAY)
    response = api.nba.teams.list()
    _teams_cache = pd.DataFrame([
        {
            "team_id": t.id, "team_name": t.full_name, "team_abbrev": t.abbreviation,
            "city": t.city, "conference": t.conference, "division": t.division,
        }
        for t in response.data
        if getattr(t, "conference", None) and str(t.conference).strip() and (t.id or 0) <= 30
    ])
    return _teams_cache


def fetch_games(season=NBA_CURRENT_SEASON_YEAR, start_date=None, end_date=None, per_page=100):
    """Fetch completed NBA games for a season or date range."""
    kwargs = {"seasons": [season], "per_page": per_page}
    if start_date:
        kwargs["start_date"] = start_date
    if end_date:
        kwargs["end_date"] = end_date

    games = []
    for g in _paginate(api.nba.games.list, **kwargs):
        if g.status != "Final":
            continue
        hs, vs = g.home_team_score, g.visitor_team_score
        games.append({
            "game_id": g.id, "game_date": g.date, "season": g.season,
            "home_team_id": g.home_team.id, "home_team": g.home_team.abbreviation,
            "home_team_name": g.home_team.full_name,
            "away_team_id": g.visitor_team.id, "away_team": g.visitor_team.abbreviation,
            "away_team_name": g.visitor_team.full_name,
            "home_score": hs, "away_score": vs,
            "winner": g.home_team.abbreviation if hs > vs else g.visitor_team.abbreviation,
            "margin": abs(hs - vs),
        })
    return pd.DataFrame(games)


def fetch_player_box_scores_raw(
    season=NBA_CURRENT_SEASON_YEAR, player_ids=None, game_ids=None,
    start_date=None, end_date=None, per_page=100,
):
    """Fetch raw player box scores for a season/filter."""
    kwargs = {"seasons": [season], "per_page": per_page}
    for key, val in (("player_ids", player_ids), ("game_ids", game_ids),
                     ("start_date", start_date), ("end_date", end_date)):
        if val:
            kwargs[key] = val

    records = []
    for s in _paginate(api.nba.stats.list, **kwargs):
        rec = {
            "game_id": s.game.id, "game_date": s.game.date,
            "player_id": s.player.id,
            "player_name": f"{s.player.first_name} {s.player.last_name}",
            "team": s.team.abbreviation, "team_id": s.team.id,
            "pf": getattr(s, "pf", 0), "plus_minus": getattr(s, "plus_minus", 0),
        }
        for f in _STAT_FIELDS:
            rec[f] = getattr(s, f, 0)
        records.append(rec)
    return pd.DataFrame(records)


def fetch_season_averages(player_id, season=NBA_CURRENT_SEASON_YEAR):
    """Fetch season averages for a single player."""
    time.sleep(RATE_LIMIT_DELAY)
    response = api.nba.season_averages.get(season=season, player_id=player_id)
    if not response.data:
        return None
    avg = response.data[0]
    rec = {"player_id": avg.player_id, "season": avg.season, "games_played": avg.games_played}
    for f in _STAT_FIELDS:
        rec[f] = getattr(avg, f, None)
    return rec


def calculate_team_stats_from_games(games_df):
    """Compute team-level win%, PPG, Opp PPG, and home/road splits from game results."""
    if games_df.empty:
        return pd.DataFrame()

    teams = {}
    for g in games_df.to_dict("records"):
        home, away = g["home_team"], g["away_team"]
        hs, as_ = g["home_score"], g["away_score"]
        for team, pf, pa, is_home, won in (
            (home, hs, as_, True, hs > as_),
            (away, as_, hs, False, as_ > hs),
        ):
            t = teams.setdefault(team, {
                "team_abbrev": team, "games_played": 0, "wins": 0, "losses": 0,
                "pts_for": 0, "pts_against": 0,
                "home_wins": 0, "home_losses": 0, "away_wins": 0, "away_losses": 0,
            })
            t["games_played"] += 1
            t["pts_for"] += pf
            t["pts_against"] += pa
            t["wins" if won else "losses"] += 1
            split_key = ("home_" if is_home else "away_") + ("wins" if won else "losses")
            t[split_key] += 1

    rows = []
    for stats in teams.values():
        gp = stats["games_played"]
        if gp <= 0:
            continue
        stats["win_pct"] = stats["wins"] / gp
        stats["pts"] = stats["pts_for"] / gp
        stats["opp_pts_pg"] = stats["pts_against"] / gp
        stats["diff_pts_pg"] = stats["pts"] - stats["opp_pts_pg"]
        hg = stats["home_wins"] + stats["home_losses"]
        ag = stats["away_wins"] + stats["away_losses"]
        stats["home_win_pct"] = stats["home_wins"] / hg if hg > 0 else 0.5
        stats["road_win_pct"] = stats["away_wins"] / ag if ag > 0 else 0.5
        stats["off_rating"] = stats["pts"]
        stats["def_rating"] = stats["opp_pts_pg"]
        stats["net_rating"] = stats["off_rating"] - stats["def_rating"]
        rows.append(stats)
    return pd.DataFrame(rows)


def _date_window(days):
    now = datetime.now()
    return (now - timedelta(days=days)).strftime("%Y-%m-%d"), now.strftime("%Y-%m-%d")


def fetch_recent_games(days=7, season=NBA_CURRENT_SEASON_YEAR):
    start_date, end_date = _date_window(days)
    return fetch_games(season=season, start_date=start_date, end_date=end_date)


def fetch_recent_player_box_scores(days=7, season=NBA_CURRENT_SEASON_YEAR):
    start_date, end_date = _date_window(days)
    return fetch_player_box_scores_raw(season=season, start_date=start_date, end_date=end_date)


def fetch_injuries():
    """Fetch current NBA injury list."""
    records = []
    now = datetime.now()
    try:
        for inj in _paginate(api.nba.injuries.list, per_page=100):
            player = inj.player
            days_until = None
            if inj.return_date:
                days_until = _days_until_return(inj.return_date, now)
            records.append({
                "player_id": player.id,
                "player_name": f"{player.first_name} {player.last_name}",
                "team_id": getattr(player, "team_id", None),
                "position": player.position,
                "status": inj.status,
                "return_date": inj.return_date,
                "days_until_return": days_until,
                "description": inj.description[:200] if inj.description else None,
            })
    except Exception as e:
        print(f"Error fetching injuries: {e}")
    return pd.DataFrame(records)


def _days_until_return(return_date, now):
    """Days from now to a return date, which may have no year ("Nov 17"); None if unreadable."""
    try:
        return (pd.to_datetime(return_date) - now).days
    except Exception:
        pass
    try:
        when = pd.to_datetime(f"{return_date} {now.year}")
        if (when - now).days < -180:  # "Jan 5" read in December is next year
            when += pd.DateOffset(years=1)
        return (when - now).days
    except Exception:
        return None


def get_team_injury_impact(team_abbrev, injuries_df=None, team_stats_df=None):
    """Calculate capped injury impact score (0.0 to 0.08) for a team."""
    if injuries_df is None or injuries_df.empty:
        return 0.0
    teams_df = fetch_teams()  # Cached in memory after first call
    team_row = teams_df[teams_df["team_abbrev"] == team_abbrev]
    if team_row.empty:
        return 0.0
    team_injuries = injuries_df[injuries_df["team_id"] == team_row.iloc[0]["team_id"]]
    if team_injuries.empty:
        return 0.0

    total_impact = 0.0
    for inj in team_injuries.to_dict("records"):
        status = (inj.get("status") or "").lower()
        if "out for season" in status:
            base = 0.005
        elif "out" in status:
            days = inj.get("days_until_return")
            base = 0.015 if (days is not None and 7 < days <= 30) else 0.01
        elif "questionable" in status or "doubtful" in status:
            base = 0.005
        else:
            base = 0.002

        pos = inj.get("position") or ""
        pos_mult = 1.2 if "G" in pos else (1.0 if "F" in pos else 0.9)
        desc = (inj.get("description") or "").lower()
        star_mult = 1.3 if re.search(r"\b(star|starter|key)\b", desc) else 1.0
        total_impact += base * pos_mult * star_mult

    return min(total_impact, 0.08)


def _fetch_and_store_averages(players_to_fetch, season, conn, progress_every=10):
    """Fetch season averages for a list of {'player_id', 'player_name', 'team_abbrev'} dicts."""
    from model.database import save_player_season_average
    fetched = 0
    total = len(players_to_fetch)
    for player in players_to_fetch:
        try:
            avg = fetch_season_averages(player["player_id"], season=season)
            if avg:
                avg["player_name"] = player["player_name"]
                avg["team_abbrev"] = player.get("team_abbrev")
                save_player_season_average(avg, conn=conn)
                fetched += 1
                if progress_every and fetched % progress_every == 0:
                    print(f"  Progress: {fetched}/{total} players cached")
        except Exception as e:
            print(f"  Error fetching {player.get('player_name', 'unknown')}: {e}")
    return fetched


def get_active_players_from_box_scores(days=7):
    """Extract unique active players from recent API box scores."""
    print(f"Fetching active players from last {days} days of games...")
    box_scores = fetch_recent_player_box_scores(days=days)
    if box_scores.empty:
        return []
    unique_players = (
        box_scores.drop_duplicates(subset=["player_id"])[["player_id", "player_name", "team"]]
        .rename(columns={"team": "team_abbrev"})
        .to_dict("records")
    )
    print(f"Found {len(unique_players)} unique active players")
    return unique_players


def refresh_player_cache_from_recent_games(days=3, season=NBA_CURRENT_SEASON_YEAR, force_refresh=False):
    """Refresh player season averages cache using active players from DB (or API fallback)."""
    from model.database import (
        get_connection, get_cached_season_averages, get_recent_active_players_from_db
    )

    print(f"\n=== Refreshing Player Cache (last {days} days) ===")
    conn = get_connection()
    active_players = get_recent_active_players_from_db(days=days, conn=conn)
    if not active_players:
        print("No recent data in DB, falling back to API for active players...")
        conn.close()
        active_players = get_active_players_from_box_scores(days=days)
        conn = get_connection()

    if not active_players:
        conn.close()
        return 0

    if force_refresh:
        to_fetch = active_players
    else:
        cached_df = get_cached_season_averages(season=season, max_age_hours=24, conn=conn)
        cached_names = set(cached_df["player_name"].str.lower()) if not cached_df.empty else set()
        to_fetch = [p for p in active_players if p["player_name"].lower() not in cached_names]

    print(f"Players needing refresh: {len(to_fetch)}")
    fetched = _fetch_and_store_averages(to_fetch, season, conn, progress_every=10) if to_fetch else 0
    conn.close()
    print(f"Fetched/updated {fetched} player season averages")
    return fetched


def populate_full_season_cache(season=NBA_CURRENT_SEASON_YEAR, max_age_hours=168):
    """ONE-TIME: Populate cache with all active players' season averages."""
    from model.database import get_connection, get_cached_season_averages

    active_players = get_active_players_from_box_scores(days=150)
    if not active_players:
        return 0
    conn = get_connection()
    cached_df = get_cached_season_averages(season=season, max_age_hours=max_age_hours, conn=conn)
    cached_ids = set(cached_df["player_id"]) if not cached_df.empty else set()
    to_fetch = [p for p in active_players if p["player_id"] not in cached_ids]
    fetched = _fetch_and_store_averages(to_fetch, season, conn, progress_every=25) if to_fetch else 0
    conn.close()
    print(f"CACHE COMPLETE: {fetched} new players cached ({len(cached_ids) + fetched} total)")
    return fetched


def populate_historical_player_stats(season=NBA_CURRENT_SEASON_YEAR, season_start="2025-10-20"):
    """ONE-TIME: Backfill player_game_stats in 7-day chunks from season_start to today."""
    from model.database import get_connection, save_player_game_stats

    chunk_start = datetime.strptime(season_start, "%Y-%m-%d")
    end = datetime.now()
    total_saved = 0
    conn = get_connection()

    while chunk_start < end:
        chunk_end = min(chunk_start + timedelta(days=6), end)
        start_str, end_str = chunk_start.strftime("%Y-%m-%d"), chunk_end.strftime("%Y-%m-%d")
        print(f"\nFetching {start_str} -> {end_str}...")
        for attempt in range(4):
            try:
                df = fetch_player_box_scores_raw(season=season, start_date=start_str, end_date=end_str)
                if not df.empty:
                    saved = save_player_game_stats(df, conn=conn)
                    total_saved += saved
                    print(f"  {len(df)} records fetched, {saved} new rows saved")
                break
            except Exception as e:
                if ("Too Many Requests" in str(e) or "429" in str(e)) and attempt < 3:
                    wait = 15 * (attempt + 1)
                    print(f"  Rate limited, waiting {wait}s...")
                    time.sleep(wait)
                else:
                    print(f"  Error: {e}")
                    break
        chunk_start = chunk_end + timedelta(days=1)
        time.sleep(3)

    conn.close()
    print(f"BACKFILL COMPLETE: {total_saved} total new rows saved")
    return total_saved


if __name__ == "__main__":
    print("Testing BALLDONTLIE data module...")
    print(f"Teams: {len(fetch_teams())}")
    games = fetch_recent_games(days=3)
    print(f"Recent games: {len(games)}")
    if not games.empty:
        print(calculate_team_stats_from_games(games).head())
