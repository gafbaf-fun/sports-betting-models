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
    leaguedashplayerstats,
    leaguegamelog,
    scoreboardv2,
    teamgamelog,
    leaguestandings,
)
from nba_api.stats.static import teams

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

_PLAYER_COL_RENAME = {
    "PLAYER_ID": "player_id", "PLAYER_NAME": "player_name", "TEAM_ID": "team_id",
    "TEAM_ABBREVIATION": "team_abbrev", "GP": "games_played", "MIN": "minutes",
    "PTS": "pts", "FGM": "fgm", "FGA": "fga", "FG_PCT": "fg_pct",
    "FG3M": "fg3m", "FG3A": "fg3a", "FG3_PCT": "fg3_pct", "FTM": "ftm",
    "FTA": "fta", "FT_PCT": "ft_pct", "OREB": "oreb", "DREB": "dreb",
    "REB": "reb", "AST": "ast", "TOV": "tov", "STL": "stl", "BLK": "blk",
    "PLUS_MINUS": "plus_minus", "USG_PCT": "usage_pct",
}


def retry_on_timeout(max_retries=3, delay=5):
    """Decorator to retry NBA API requests on network/timeout errors."""
    def decorator(func):
        @wraps(func)
        def wrapper(*args, **kwargs):
            last_exc = None
            for attempt in range(max_retries):
                try:
                    return func(*args, **kwargs)
                except (requests.exceptions.ReadTimeout,
                        requests.exceptions.ConnectionError,
                        requests.exceptions.Timeout) as e:
                    last_exc = e
                    if attempt < max_retries - 1:
                        wait = delay * (attempt + 1)
                        print(f"  Timeout, retrying in {wait}s... ({attempt + 2}/{max_retries})")
                        time.sleep(wait)
            raise last_exc
        return wrapper
    return decorator


def get_current_nba_season():
    return _get_current_nba_season()


def get_all_teams():
    return pd.DataFrame(teams.get_teams())


def _parse_wl_record(val, default_w=0, default_l=0):
    """Parse 'W-L' record string into (wins, losses, win_pct)."""
    if isinstance(val, str) and "-" in val:
        parts = val.split("-")
        w = int(parts[0]) if parts[0].isdigit() else default_w
        l = int(parts[1]) if parts[1].isdigit() else default_l
        total = w + l
        return w, l, (w / total if total > 0 else 0.5)
    return default_w, default_l, 0.5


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
def fetch_player_stats(season=NBA_CURRENT_SEASON, season_type=NBA_SEASON_TYPE):
    """Fetch per-game player stats + usage% from stats.nba.com."""
    print(f"Fetching player stats for {season}...")
    time.sleep(1.0)
    df = leaguedashplayerstats.LeagueDashPlayerStats(
        season=season, season_type_all_star=season_type,
        per_mode_detailed="PerGame", timeout=NBA_API_TIMEOUT,
    ).get_data_frames()[0]

    time.sleep(1.0)
    adv = leaguedashplayerstats.LeagueDashPlayerStats(
        season=season, season_type_all_star=season_type,
        measure_type_detailed_defense="Advanced", timeout=NBA_API_TIMEOUT,
    ).get_data_frames()[0]

    if "USG_PCT" in adv.columns:
        df = df.merge(adv[["PLAYER_ID", "USG_PCT"]], on="PLAYER_ID", how="left")

    df = df.rename(columns=_PLAYER_COL_RENAME)
    df["season"] = season
    keep = ["player_id", "player_name", "team_id", "team_abbrev", "season"] + [
        v for v in _PLAYER_COL_RENAME.values() if v not in ("player_id", "player_name", "team_id", "team_abbrev")
    ]
    return df[[c for c in keep if c in df.columns]]


@retry_on_timeout(max_retries=3, delay=5)
def fetch_todays_games():
    """Fetch today's scheduled games from ScoreboardV2."""
    time.sleep(1.0)
    today = datetime.now().strftime("%Y-%m-%d")
    try:
        games_df = scoreboardv2.ScoreboardV2(game_date=today, timeout=NBA_API_TIMEOUT).get_data_frames()[0]
        if games_df.empty:
            return pd.DataFrame()
        return pd.DataFrame([
            {
                "game_id": r["GAME_ID"], "game_date": today,
                "home_team_id": r["HOME_TEAM_ID"], "away_team_id": r["VISITOR_TEAM_ID"],
                "game_status": r.get("GAME_STATUS_TEXT", "Scheduled"),
            }
            for r in games_df.to_dict("records")
        ])
    except Exception as e:
        print(f"Error fetching today's games: {e}")
        return pd.DataFrame()


def fetch_team_game_log(team_id, season=NBA_CURRENT_SEASON, last_n_games=10):
    time.sleep(0.6)
    try:
        df = teamgamelog.TeamGameLog(
            team_id=team_id, season=season, season_type_all_star=NBA_SEASON_TYPE
        ).get_data_frames()[0]
        return df.head(last_n_games)
    except Exception as e:
        print(f"Error fetching game log for team {team_id}: {e}")
        return pd.DataFrame()


@retry_on_timeout(max_retries=3, delay=5)
def fetch_league_standings(season=NBA_CURRENT_SEASON):
    """Fetch league standings with home/road splits, L10, and streaks."""
    time.sleep(1.0)
    try:
        df = leaguestandings.LeagueStandings(
            season=season, season_type=NBA_SEASON_TYPE, timeout=NBA_API_TIMEOUT
        ).get_data_frames()[0]
        if df.empty:
            return pd.DataFrame()

        rows = []
        for r in df.to_dict("records"):
            hw, hl, hwp = _parse_wl_record(r.get("HOME", ""))
            rw, rl, rwp = _parse_wl_record(r.get("ROAD", ""))
            l10w, l10l, _ = _parse_wl_record(r.get("L10", ""), default_w=5, default_l=5)
            _, _, opp500 = _parse_wl_record(r.get("OppOver500", ""))

            streak_str = str(r.get("CurrentStreak", r.get("strCurrentStreak", "")) or "").strip()
            streak = 0
            if streak_str.startswith(("W", "L")):
                try:
                    n = int(streak_str[1:].strip())
                    streak = n if streak_str.startswith("W") else -n
                except ValueError:
                    streak = 0

            rows.append({
                "team_id": r.get("TeamID"),
                "team_name": r.get("TeamName", r.get("TeamCity", "")),
                "team_abbrev": r.get("TeamSlug", "").upper() if r.get("TeamSlug") else None,
                "conference": r.get("Conference"),
                "conference_rank": r.get("PlayoffRank", r.get("ConferenceRank", 15)),
                "division_rank": r.get("DivisionRank", 5),
                "wins": r.get("WINS", 0), "losses": r.get("LOSSES", 0), "win_pct": r.get("WinPCT", 0),
                "home_wins": hw, "home_losses": hl, "home_win_pct": hwp,
                "road_wins": rw, "road_losses": rl, "road_win_pct": rwp,
                "last_10_wins": l10w, "last_10_losses": l10l, "last_10_win_pct": l10w / 10,
                "current_streak": streak,
                "long_win_streak": r.get("LongWinStreak", 0),
                "long_loss_streak": r.get("LongLossStreak", 0),
                "pts_pg": r.get("PointsPG", 0), "opp_pts_pg": r.get("OppPointsPG", 0),
                "diff_pts_pg": r.get("DiffPointsPG", 0), "opp_over_500_pct": opp500,
            })
        return pd.DataFrame(rows)
    except Exception as e:
        print(f"Error fetching standings: {e}")
        return pd.DataFrame()


def get_team_recent_form(team_abbrev, team_stats_df, n_games=5):
    match = team_stats_df[team_stats_df["team_abbrev"] == team_abbrev]
    if match.empty:
        return None
    t = match.iloc[0]
    return {
        "team": team_abbrev, "win_pct": t["win_pct"], "pts_avg": t["pts"],
        "off_rating": t.get("off_rating", 0), "def_rating": t.get("def_rating", 0),
        "net_rating": t.get("net_rating", 0), "pace": t.get("pace", 0),
    }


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
    except Exception as e:
        print(f"Error fetching game results: {e}")
        return pd.DataFrame()


def fetch_recent_game_results(days=7):
    all_results = []
    for i in range(1, days + 1):
        res = fetch_game_results((datetime.now() - timedelta(days=i)).strftime("%Y-%m-%d"))
        if not res.empty:
            all_results.append(res)
        time.sleep(0.5)
    return pd.concat(all_results, ignore_index=True) if all_results else pd.DataFrame()


@retry_on_timeout(max_retries=3, delay=5)
def _fetch_box_scores_range(start_date, end_date, include_extended=False):
    """Fetch LeagueGameLog player box scores for [start_date, end_date]."""
    time.sleep(0.8)
    try:
        df = leaguegamelog.LeagueGameLog(
            season=get_current_nba_season(),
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
            rec = {
                "game_id": str(p["GAME_ID"]),
                "game_date": p.get("GAME_DATE", start_date),
                "player_name": p["PLAYER_NAME"],
                "player_id": str(p["PLAYER_ID"]),
                "team": p["TEAM_ABBREVIATION"],
                "pts": int(p["PTS"]) if p.get("PTS") is not None else 0,
                "reb": int(p["REB"]) if p.get("REB") is not None else 0,
                "ast": int(p["AST"]) if p.get("AST") is not None else 0,
                "fg3m": int(p["FG3M"]) if p.get("FG3M") is not None else 0,
                "blk": int(p["BLK"]) if p.get("BLK") is not None else 0,
                "stl": int(p["STL"]) if p.get("STL") is not None else 0,
                "tov": int(p["TOV"]) if p.get("TOV") is not None else 0,
                "min": minutes,
            }
            if include_extended:
                matchup = str(p.get("MATCHUP", ""))
                rec.update({
                    "matchup": matchup,
                    "is_home": 1 if "vs." in matchup else 0,
                    "fgm": int(p["FGM"]) if p.get("FGM") is not None else 0,
                    "fga": int(p["FGA"]) if p.get("FGA") is not None else 0,
                    "fg3a": int(p["FG3A"]) if p.get("FG3A") is not None else 0,
                    "ftm": int(p["FTM"]) if p.get("FTM") is not None else 0,
                    "fta": int(p["FTA"]) if p.get("FTA") is not None else 0,
                    "oreb": int(p["OREB"]) if p.get("OREB") is not None else 0,
                    "dreb": int(p["DREB"]) if p.get("DREB") is not None else 0,
                    "plus_minus": safe_float(p.get("PLUS_MINUS")),
                    "fg_pct": safe_float(p.get("FG_PCT")),
                    "fg3_pct": safe_float(p.get("FG3_PCT")),
                    "ft_pct": safe_float(p.get("FT_PCT")),
                })
            rows.append(rec)
        return pd.DataFrame(rows)
    except Exception as e:
        print(f"Error fetching player stats ({start_date}..{end_date}): {e}")
        return pd.DataFrame()


def fetch_player_box_scores(game_date=None):
    game_date = game_date or (datetime.now() - timedelta(days=1)).strftime("%Y-%m-%d")
    return _fetch_box_scores_range(game_date, game_date, include_extended=False)


def fetch_recent_player_box_scores(days=2):
    end_date = (datetime.now() - timedelta(days=1)).strftime("%Y-%m-%d")
    start_date = (datetime.now() - timedelta(days=days)).strftime("%Y-%m-%d")
    return _fetch_box_scores_range(start_date, end_date, include_extended=True)
