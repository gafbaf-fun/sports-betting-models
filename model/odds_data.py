"""
Odds fetching: free ESPN source by default, or The Odds API (config.ODDS_SOURCE).
"""
import os
import sys
import time
import pandas as pd
import requests

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config
from config import (
    ODDS_API_KEY, ODDS_API_NBA_ENDPOINT, ODDS_API_BASE_URL,
    ODDS_REGIONS, ODDS_MARKETS, DEFAULT_BOOKMAKER,
    PLAYER_PROP_ALTERNATE_MARKETS, PROP_TYPE_MAP, TEAM_NAME_TO_ABBREV,
)
from model.utils import american_to_decimal, american_to_implied_prob, normalize_player_name  # noqa: F401 (re-exported)

ODDS_TEAM_MAP = TEAM_NAME_TO_ABBREV
_HTTP_TIMEOUT = 30
_SESSION = requests.Session()
_FALLBACK_BOOKMAKERS = ("FanDuel", "DraftKings", "Fanatics", "BetMGM")
_PLAYER_TEAM_CACHE = None


def _get_player_team_lookup():
    """Build {normalized_player_name: team_abbrev} lookup from cached DB tables."""
    global _PLAYER_TEAM_CACHE
    if _PLAYER_TEAM_CACHE is not None:
        return _PLAYER_TEAM_CACHE
    lookup = {}
    try:
        from model.database import get_connection
        conn = get_connection()
        try:
            for q in (
                "SELECT player_name, team_abbrev FROM player_season_averages ORDER BY fetched_at ASC",
                "SELECT player_name, team FROM player_game_stats ORDER BY game_date ASC",
            ):
                for name, team in conn.execute(q).fetchall():
                    if name and team:
                        lookup[normalize_player_name(name)] = team
        finally:
            conn.close()
    except Exception:
        pass
    _PLAYER_TEAM_CACHE = lookup
    return lookup


def _resolve_player_team(player_name, home_abbrev, away_abbrev):
    """Resolve whether a player belongs to home_abbrev or away_abbrev using cached roster history."""
    lookup = _get_player_team_lookup()
    norm = normalize_player_name(player_name)
    team = lookup.get(norm)
    if team in (home_abbrev, away_abbrev):
        return team
    for k, v in lookup.items():
        if norm and (norm in k or k in norm) and v in (home_abbrev, away_abbrev):
            return v
    return team or away_abbrev


def fetch_nba_odds(bookmaker_filter=DEFAULT_BOOKMAKER):
    """Fetch current NBA odds (h2h, spreads, totals). Returns (DataFrame, remaining)."""
    if config.ODDS_SOURCE == "espn":
        from model.espn_odds import fetch_espn_nba_odds

        return fetch_espn_nba_odds()

    if not ODDS_API_KEY:
        print("Error: ODDS_API_KEY not found in environment variables")
        return pd.DataFrame(), 0

    print(f"Fetching NBA odds from The Odds API (Preferred: {bookmaker_filter})...")
    params = {
        "apiKey": ODDS_API_KEY,
        "regions": ODDS_REGIONS,
        "markets": ODDS_MARKETS,
        "oddsFormat": "american",
    }
    try:
        response = _SESSION.get(ODDS_API_NBA_ENDPOINT, params=params, timeout=_HTTP_TIMEOUT)
        response.raise_for_status()
        remaining = response.headers.get("x-requests-remaining", "Unknown")
        print(f"API requests - Used: {response.headers.get('x-requests-used', 'Unknown')}, Remaining: {remaining}")

        data = response.json()
        if not data:
            return pd.DataFrame(), remaining

        df = pd.DataFrame(parse_odds_data(data, bookmaker_filter=bookmaker_filter))
        if df.empty:
            print(f"No odds for {bookmaker_filter}, trying other bookmakers...")
            df = pd.DataFrame(parse_odds_data(data, bookmaker_filter=None))
            if not df.empty:
                available = set(df["bookmaker"].unique())
                selected = next((b for b in _FALLBACK_BOOKMAKERS if b in available), df["bookmaker"].iloc[0])
                df = df[df["bookmaker"] == selected]
                print(f"Using {selected} as fallback")

        if not df.empty:
            print(f"Found {len(df)} odds records from {df['bookmaker'].iloc[0]}")
        return df, remaining
    except requests.exceptions.RequestException as e:
        print(f"Error fetching odds: {e}")
        return pd.DataFrame(), 0


def _estimate_under_price(over_price):
    """Estimate balanced Under American odds from Over odds assuming ~5% vig."""
    over_prob = american_to_implied_prob(over_price)
    if over_prob is None:
        return None
    under_prob = min(0.95, max(0.05, 1 - over_prob + 0.05))
    if under_prob >= 0.5:
        return -int(under_prob / (1 - under_prob) * 100)
    return int((1 - under_prob) / under_prob * 100)


def fetch_player_props(bookmaker_filter=DEFAULT_BOOKMAKER):
    """Fetch player prop odds. Returns (DataFrame, remaining)."""
    if config.ODDS_SOURCE == "espn":
        from model.espn_odds import fetch_espn_player_props

        return fetch_espn_player_props()

    if not ODDS_API_KEY:
        print("Error: ODDS_API_KEY not found in environment variables")
        return pd.DataFrame(), 0

    print(f"Fetching player props from The Odds API (Bookmaker: {bookmaker_filter})...")
    params = {"apiKey": ODDS_API_KEY, "regions": ODDS_REGIONS, "oddsFormat": "american"}
    try:
        response = _SESSION.get(ODDS_API_NBA_ENDPOINT, params=params, timeout=_HTTP_TIMEOUT)
        response.raise_for_status()
        games = response.json()
        remaining = response.headers.get("x-requests-remaining", 0)
        if not games:
            return pd.DataFrame(), remaining

        props_dict = {}
        for game in games:
            event_id = game.get("id")
            home_team, away_team = game.get("home_team"), game.get("away_team")
            commence_time = game.get("commence_time")
            home_abbrev = ODDS_TEAM_MAP.get(home_team, home_team)
            away_abbrev = ODDS_TEAM_MAP.get(away_team, away_team)

            time.sleep(0.15)
            fetched = _fetch_props_for_market(
                event_id, PLAYER_PROP_ALTERNATE_MARKETS, bookmaker_filter,
                home_team, home_abbrev, away_abbrev,
            )
            remaining = fetched.get("remaining", remaining)
            raw_props = fetched.get("props", [])

            # Group alternate lines by (player_name, prop_type) and pick most balanced line
            by_player = {}
            for p in raw_props:
                by_player.setdefault((p["player_name"], p["prop_type"]), []).append(p)

            for (player_name, prop_type), lines in by_player.items():
                best_line, best_bal = None, float("inf")
                for item in lines:
                    prob = american_to_implied_prob(item.get("over_price"))
                    if prob is not None and abs(prob - 0.50) < best_bal:
                        best_bal = abs(prob - 0.50)
                        best_line = item

                chosen = best_line if (best_line and best_bal <= 0.10) else lines[0]
                over_price = chosen.get("over_price")
                under_price = (
                    _estimate_under_price(over_price)
                    if (best_line and best_bal <= 0.10)
                    else chosen.get("under_price")
                )
                props_dict[(event_id, player_name, prop_type)] = {
                    "game_id": event_id,
                    "player_name": player_name,
                    "team": chosen["team"],
                    "prop_type": prop_type,
                    "bookmaker": chosen["bookmaker"],
                    "commence_time": commence_time,
                    "home_team": home_abbrev,
                    "away_team": away_abbrev,
                    "line": chosen["line"],
                    "over_price": over_price,
                    "under_price": under_price,
                    "alternates": [],
                }

        df = pd.DataFrame(list(props_dict.values()))
        if not df.empty:
            print(f"Found {int(df['line'].notna().sum())} player props from {bookmaker_filter}")
        return df, remaining
    except requests.exceptions.RequestException as e:
        print(f"Error fetching player props: {e}")
        return pd.DataFrame(), 0


def _fetch_props_for_market(event_id, market, bookmaker_filter, home_team, home_abbrev, away_abbrev):
    """Fetch player prop outcomes for one event from preferred (or first) bookmaker."""
    url = f"{ODDS_API_BASE_URL}/sports/basketball_nba/events/{event_id}/odds"
    params = {
        "apiKey": ODDS_API_KEY,
        "regions": ODDS_REGIONS,
        "markets": market,
        "oddsFormat": "american",
    }
    result = {"props": [], "remaining": 0}
    try:
        resp = _SESSION.get(url, params=params, timeout=_HTTP_TIMEOUT)
        resp.raise_for_status()
        result["remaining"] = resp.headers.get("x-requests-remaining", 0)
        bookmakers = resp.json().get("bookmakers", [])
        target = next((b for b in bookmakers if b.get("title") == bookmaker_filter), None) or (
            bookmakers[0] if bookmakers else None
        )
        if not target:
            return result

        bookmaker_name = target.get("title")
        for mkt in target.get("markets", []):
            prop_type = PROP_TYPE_MAP.get(mkt.get("key"), mkt.get("key"))
            player_lines = {}
            for outcome in mkt.get("outcomes", []):
                player_name = outcome.get("description")
                if not player_name:
                    continue
                line = outcome.get("point")
                entry = player_lines.setdefault((player_name, line), {
                    "player_name": player_name,
                    "team": _resolve_player_team(player_name, home_abbrev, away_abbrev),
                    "prop_type": prop_type,
                    "line": line,
                    "bookmaker": bookmaker_name,
                })
                if outcome.get("name") == "Over":
                    entry["over_price"] = outcome.get("price")
                elif outcome.get("name") == "Under":
                    entry["under_price"] = outcome.get("price")
            result["props"].extend(player_lines.values())
    except requests.exceptions.RequestException as e:
        print(f"  Warning: Could not fetch {market} for game {event_id}: {e}")
    return result


def parse_odds_data(data, bookmaker_filter=None):
    """Parse raw Odds API response into structured records."""
    records = []
    for game in data:
        home_team, away_team = game.get("home_team"), game.get("away_team")
        base = {
            "game_id": game.get("id"),
            "commence_time": game.get("commence_time"),
            "home_team": ODDS_TEAM_MAP.get(home_team, home_team),
            "away_team": ODDS_TEAM_MAP.get(away_team, away_team),
            "home_team_full": home_team,
            "away_team_full": away_team,
        }
        for bm in game.get("bookmakers", []):
            bm_name = bm.get("title")
            if bookmaker_filter and bm_name != bookmaker_filter:
                continue
            for market in bm.get("markets", []):
                mtype = market.get("key")
                rec = {**base, "bookmaker": bm_name, "market_type": mtype}
                for out in market.get("outcomes", []):
                    name, price, point = out.get("name"), out.get("price"), out.get("point")
                    if mtype == "h2h":
                        if name == home_team:
                            rec["home_price"] = price
                        elif name == away_team:
                            rec["away_price"] = price
                    elif mtype == "spreads":
                        if name == home_team:
                            rec["home_price"], rec["spread_point"] = price, point
                        elif name == away_team:
                            rec["away_price"] = price
                    elif mtype == "totals":
                        rec["total_point"] = point
                        if name == "Over":
                            rec["over_price"] = price
                        elif name == "Under":
                            rec["under_price"] = price
                records.append(rec)
    return records


def get_best_odds(odds_df, market_type="h2h"):
    """Get the best available odds per game across bookmakers."""
    if odds_df.empty:
        return pd.DataFrame()
    market_df = odds_df[odds_df["market_type"] == market_type]
    if market_df.empty or market_type != "h2h":
        return market_df.copy()

    rows = []
    for game_id, grp in market_df.groupby("game_id", sort=False):
        hb = grp.loc[grp["home_price"].idxmax()]
        ab = grp.loc[grp["away_price"].idxmax()]
        rows.append({
            "game_id": game_id,
            "commence_time": hb["commence_time"],
            "home_team": hb["home_team"],
            "away_team": hb["away_team"],
            "best_home_odds": hb["home_price"],
            "best_home_book": hb["bookmaker"],
            "best_away_odds": ab["away_price"],
            "best_away_book": ab["bookmaker"],
            "home_implied_prob": american_to_implied_prob(hb["home_price"]),
            "away_implied_prob": american_to_implied_prob(ab["away_price"]),
        })
    return pd.DataFrame(rows)


def get_consensus_odds(odds_df, market_type="h2h"):
    """Get odds and implied probabilities per game."""
    if odds_df.empty:
        return pd.DataFrame()
    market_df = odds_df[odds_df["market_type"] == market_type].copy()
    if market_df.empty:
        return pd.DataFrame()

    market_df["home_implied"] = market_df["home_price"].apply(american_to_implied_prob)
    market_df["away_implied"] = market_df["away_price"].apply(american_to_implied_prob)
    return (
        market_df.groupby("game_id", as_index=False)
        .agg({
            "commence_time": "first", "home_team": "first", "away_team": "first",
            "home_implied": "first", "away_implied": "first",
            "home_price": "first", "away_price": "first", "bookmaker": "first",
        })
        .rename(columns={
            "home_implied": "consensus_home_prob",
            "away_implied": "consensus_away_prob",
            "home_price": "avg_home_odds",
            "away_price": "avg_away_odds",
        })
    )


if __name__ == "__main__":
    odds_df, remaining = fetch_nba_odds()
    print(f"Records: {len(odds_df)}, Remaining: {remaining}")
