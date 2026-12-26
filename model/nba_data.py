"""
NBA data fetching fallback module using nba_api (stats.nba.com).
"""
from datetime import datetime, timedelta
from functools import wraps
import os
import sys
import time
import pandas as pd
import requests

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import NBA_CURRENT_SEASON, NBA_SEASON_TYPE, TEAM_ABBREV_MAP, _get_current_nba_season
from model.utils import parse_minutes, safe_float

from nba_api.stats.endpoints import (
    leaguedashteamstats,
    leaguegamelog,
    scoreboardv2,
)

NBA_API_TIMEOUT = 60

_TEAM_COL_RENAME = {
    "TEAM_ID": "team_id", "TEAM_NAME": "team_name", "GP": "games_played",
    "W": "wins", "L": "losses", "W_PCT": "win_pct", "PTS": "pts",
    "FGM": "fgm", "FGA": "fga", "FG_PCT": "fg_pct", "FG3M": "fg3m",
    "FG3A": "fg3a", "FG3_PCT": "fg3_pct", "FTM": "ftm", "FTA": "fta",
    "FT_PCT": "ft_pct", "OREB": "oreb", "DREB": "dreb", "REB": "reb",
    "AST": "ast", "TOV": "tov", "STL": "stl", "BLK": "blk",
    "PLUS_MINUS": "plus_minus", "OFF_RATING": "off_rating", "DEF_RATING": "def_rating",
    "NET_RATING": "net_rating", "PACE": "pace", "E_OFF_RATING": "e_off_rating",
    "E_DEF_RATING": "e_def_rating", "E_NET_RATING": "e_net_rating", "E_PACE": "e_pace",
    "EFG_PCT": "efg_pct", "TS_PCT": "ts_pct", "OREB_PCT": "oreb_pct",
    "DREB_PCT": "dreb_pct", "REB_PCT": "reb_pct", "TM_TOV_PCT": "tm_tov_pct",
    "AST_PCT": "ast_pct", "AST_TO": "ast_to", "AST_RATIO": "ast_ratio",
    "PIE": "pie", "POSS": "poss",
}


NETWORK_ERRORS = (requests.exceptions.Timeout, requests.exceptions.ConnectionError)


def retry_on_timeout(max_retries=3, delay=5):
    """Decorator to retry NBA API requests on network/timeout errors."""
    def decorator(func):
        @wraps(func)
        def wrapper(*args, **kwargs):
            last_exc = None
            for attempt in range(max_retries):
                try:
                    return func(*args, **kwargs)
                except NETWORK_ERRORS as e:
                    last_exc = e
                    if attempt < max_retries - 1:
                        wait = delay * (attempt + 1)
                        print(f"  Timeout, retrying in {wait}s... ({attempt + 2}/{max_retries})")
                        time.sleep(wait)
            raise last_exc
        return wrapper
    return decorator


@retry_on_timeout(max_retries=3, delay=5)
def fetch_team_stats(season=NBA_CURRENT_SEASON, season_type=NBA_SEASON_TYPE):
    """Fetch basic + advanced team stats from stats.nba.com."""
    print(f"Fetching team stats for {season}...")
    time.sleep(1.0)
    df = leaguedashteamstats.LeagueDashTeamStats(
        season=season, season_type_all_star=season_type,
        per_mode_detailed="PerGame", timeout=NBA_API_TIMEOUT,
    ).get_data_frames()[0]

    time.sleep(1.0)
    adv = leaguedashteamstats.LeagueDashTeamStats(
        season=season, season_type_all_star=season_type,
        measure_type_detailed_defense="Advanced", timeout=NBA_API_TIMEOUT,
    ).get_data_frames()[0]

    adv_cols = [
        "TEAM_ID", "OFF_RATING", "DEF_RATING", "NET_RATING", "PACE",
        "E_OFF_RATING", "E_DEF_RATING", "E_NET_RATING", "E_PACE",
        "EFG_PCT", "TS_PCT", "OREB_PCT", "DREB_PCT", "REB_PCT",
        "TM_TOV_PCT", "AST_PCT", "AST_TO", "AST_RATIO", "PIE", "POSS",
    ]
    df = df.merge(adv[[c for c in adv_cols if c in adv.columns]], on="TEAM_ID", how="left")
    df["team_abbrev"] = df["TEAM_NAME"].map(TEAM_ABBREV_MAP)
    df = df.rename(columns=_TEAM_COL_RENAME)
    df["season"] = season

    if "fga" in df.columns and df["fga"].sum() > 0:
        df["three_rate"] = df["fg3a"] / df["fga"]
        df["ft_rate"] = df["fta"] / df["fga"]
        df["ast_tov_ratio"] = df["ast"] / df["tov"].replace(0, 1)

    keep = ["team_id", "team_name", "team_abbrev", "season"] + [
        v for v in _TEAM_COL_RENAME.values() if v not in ("team_id", "team_name")
    ] + ["three_rate", "ft_rate", "ast_tov_ratio"]
    return df[[c for c in keep if c in df.columns]]


@retry_on_timeout(max_retries=3, delay=5)
def fetch_game_results(game_date=None):
    """Fetch completed game results for a single date (default: yesterday)."""
    game_date = game_date or (datetime.now() - timedelta(days=1)).strftime("%Y-%m-%d")
    time.sleep(1.0)
    try:
        sb = scoreboardv2.ScoreboardV2(game_date=game_date, timeout=NBA_API_TIMEOUT)
        header, line_score = sb.get_data_frames()[0], sb.get_data_frames()[1]
        if header.empty:
            return pd.DataFrame()

        results = []
        for g in header.to_dict("records"):
            status = str(g.get("GAME_STATUS_TEXT", ""))
            if "Final" not in status and status != "3":
                continue
            gs = line_score[line_score["GAME_ID"] == g["GAME_ID"]]
            hr = gs[gs["TEAM_ID"] == g["HOME_TEAM_ID"]]
            ar = gs[gs["TEAM_ID"] == g["VISITOR_TEAM_ID"]]
            if hr.empty or ar.empty:
                continue
            hs, as_ = int(hr.iloc[0].get("PTS") or 0), int(ar.iloc[0].get("PTS") or 0)
            ha, aa = hr.iloc[0].get("TEAM_ABBREVIATION", ""), ar.iloc[0].get("TEAM_ABBREVIATION", "")
            results.append({
                "game_id": g["GAME_ID"], "game_date": game_date,
                "home_team": ha, "away_team": aa,
                "home_score": hs, "away_score": as_,
                "winner": ha if hs > as_ else aa, "status": "Final",
            })
        return pd.DataFrame(results)
    except NETWORK_ERRORS:
        raise  # retried by the decorator
    except Exception as e:
        print(f"Error fetching game results: {e}")
        return pd.DataFrame()


def fetch_recent_game_results(days=7):
    all_results = []
    for i in range(1, days + 1):
        try:
            res = fetch_game_results((datetime.now() - timedelta(days=i)).strftime("%Y-%m-%d"))
        except NETWORK_ERRORS as e:
            print(f"Error fetching game results: {e}")
            break  # the site is down, so don't wait out every other date
        if not res.empty:
            all_results.append(res)
        time.sleep(0.5)
    return pd.concat(all_results, ignore_index=True) if all_results else pd.DataFrame()


@retry_on_timeout(max_retries=3, delay=5)
def _fetch_box_scores_range(start_date, end_date):
    """Fetch LeagueGameLog player box scores for [start_date, end_date]."""
    time.sleep(0.8)
    try:
        df = leaguegamelog.LeagueGameLog(
            season=_get_current_nba_season(),
            season_type_all_star=NBA_SEASON_TYPE,
            player_or_team_abbreviation="P",
            date_from_nullable=start_date,
            date_to_nullable=end_date,
            timeout=NBA_API_TIMEOUT,
        ).get_data_frames()[0]
        if df.empty:
            return pd.DataFrame()

        rows = []
        for p in df.to_dict("records"):
            minutes = parse_minutes(p.get("MIN"))
            if minutes <= 0:
                continue

            def counts(*cols):
                return {c: int(p[c.upper()]) if p.get(c.upper()) is not None else 0 for c in cols}

            rec = {
                "game_id": str(p["GAME_ID"]),
                "game_date": p.get("GAME_DATE", start_date),
                "player_name": p["PLAYER_NAME"],
                "player_id": str(p["PLAYER_ID"]),
                "team": p["TEAM_ABBREVIATION"],
                **counts("pts", "reb", "ast", "fg3m", "blk", "stl", "tov"),
                "min": minutes,
            }
            matchup = str(p.get("MATCHUP", ""))
            rec.update({
                "matchup": matchup,
                "is_home": 1 if "vs." in matchup else 0,
                **counts("fgm", "fga", "fg3a", "ftm", "fta", "oreb", "dreb"),
                "plus_minus": safe_float(p.get("PLUS_MINUS")),
                "fg_pct": safe_float(p.get("FG_PCT")),
                "fg3_pct": safe_float(p.get("FG3_PCT")),
                "ft_pct": safe_float(p.get("FT_PCT")),
            })
            rows.append(rec)
        return pd.DataFrame(rows)
    except NETWORK_ERRORS:
        raise  # retried by the decorator
    except Exception as e:
        print(f"Error fetching player stats ({start_date}..{end_date}): {e}")
        return pd.DataFrame()


def fetch_recent_player_box_scores(days=2):
    end_date = (datetime.now() - timedelta(days=1)).strftime("%Y-%m-%d")
    start_date = (datetime.now() - timedelta(days=days)).strftime("%Y-%m-%d")
    try:
        return _fetch_box_scores_range(start_date, end_date)
    except NETWORK_ERRORS as e:
        print(f"Error fetching player stats ({start_date}..{end_date}): {e}")
        return pd.DataFrame()
