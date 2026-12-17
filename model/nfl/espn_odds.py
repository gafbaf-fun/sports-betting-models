"""
NFL ESPN Free Data Source: DraftKings game odds, live injuries, enriched weather,
and scores for automated settlement.

All odds use the **home-spread convention** (NEGATIVE = home favored) matching
ESPN/DraftKings feeds and the `nfl_odds_snapshots` table.
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import os
import sys
import time
from typing import Any

import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from model.nfl.config import (
    normalize_nfl_team_abbrev,
    NFL_ABBREV_TO_TEAM,
    NFL_STADIUMS,
)
from model.nfl.database import save_odds_snapshots

# ──────────────────────────────────────────────────────────────────────────────
# Constants & HTTP helper
# ──────────────────────────────────────────────────────────────────────────────
ESPN_NFL_BASE = "https://site.api.espn.com/apis/site/v2/sports/football/nfl"
ESPN_NFL_CORE_BASE = "https://sports.core.api.espn.com/v2/sports/football/leagues/nfl"
BOOKMAKER = "DraftKings"
PROVIDER_ID = "100"
SOURCE_LABEL = "ESPN Free"
USER_AGENT = "bettingapp/1.0 (+nfl-espn)"

REQUEST_TIMEOUT = 15
REQUEST_RETRIES = 3
MAX_WORKERS = 8

_SKIP_STATUSES = {"STATUS_FINAL", "STATUS_POSTPONED", "STATUS_CANCELED"}

NFL_ODDS_COLUMNS = [
    "game_id", "espn_event_id", "season", "week", "commence_time",
    "home_team", "away_team", "home_team_full", "away_team_full",
    "bookmaker", "market_type", "home_price", "away_price",
    "spread_point", "total_point", "neutral_site", "indoor",
    "venue_name", "status",
]


def _canonical_nfl_week(season: int | None, week: int | None, season_type: int | None) -> int | None:
    """
    Map ESPN season/week/season_type to canonical nflverse week number.

    Returns:
        - None for preseason (season_type == 1) or Pro Bowl (season_type == 3, week == 4).
        - Regular season week (season_type == 2) -> int(week).
        - Postseason (season_type == 3) mapped to nflverse playoff weeks:
            * For seasons >= 2021: WC=19, DIV=20, CONF=21, SB=22
            * For seasons <= 2020: WC=18, DIV=19, CONF=20, SB=21
    """
    if season is None or week is None or season_type is None:
        return None

    season = int(season)
    week = int(week)
    season_type = int(season_type)

    if season_type == 1:  # Preseason
        return None
    if season_type == 2:  # Regular season
        return week
    if season_type == 3:  # Postseason
        if week == 4:  # Pro Bowl
            return None
        if season >= 2021:
            # 2021+: 18-week regular season, playoffs start at week 19
            playoff_map = {1: 19, 2: 20, 3: 21, 5: 22}
        else:
            # 2020 and prior: 17-week regular season, playoffs start at week 18
            playoff_map = {1: 18, 2: 19, 3: 20, 5: 21}
        return playoff_map.get(week)
    return None

# ──────────────────────────────────────────────────────────────────────────────
# Internal HTTP
# ──────────────────────────────────────────────────────────────────────────────
def _fetch_json(
    url: str,
    timeout: int = REQUEST_TIMEOUT,
    retries: int = REQUEST_RETRIES,
) -> dict[str, Any]:
    """Bounded retry/backoff JSON fetcher with User-Agent."""
    import urllib.request
    import urllib.error

    headers = {"User-Agent": USER_AGENT}
    last_exc = None
    for attempt in range(retries + 1):
        try:
            req = urllib.request.Request(url, headers=headers)
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                import json
                return json.load(resp)
        except urllib.error.HTTPError as e:
            last_exc = e
            if e.code == 404:
                raise  # Don't retry 404s
            if attempt < retries:
                time.sleep(0.5 * (2 ** attempt))
        except Exception as e:
            last_exc = e
            if attempt < retries:
                time.sleep(0.5 * (2 ** attempt))
    raise last_exc


def _try_get_json(url: str, timeout: int = None, retries: int = None) -> dict[str, Any] | None:
    """Like `_fetch_json` but returns None on failure (logs warning)."""
    try:
        return _fetch_json(
            url,
            timeout=REQUEST_TIMEOUT if timeout is None else timeout,
            retries=REQUEST_RETRIES if retries is None else retries,
        )
    except Exception as exc:
        print(f"  Warning fetching {url}: {exc}")
        return None


def _fetch_many(urls: list[str], timeout: int = None, retries: int = None) -> list[dict[str, Any] | None]:
    """Fetch URLs concurrently; results line up with `urls` (None on failure)."""
    urls = list(urls)
    if not urls:
        return []

    def fetch(url: str):
        return _try_get_json(url, timeout=timeout, retries=retries)

    with ThreadPoolExecutor(max_workers=min(MAX_WORKERS, len(urls))) as executor:
        return list(executor.map(fetch, urls))


# ──────────────────────────────────────────────────────────────────────────────
# Parsing helpers
# ──────────────────────────────────────────────────────────────────────────────
def _parse_american(value: Any) -> int | None:
    """Parse '+165' / '-198' / 'EVEN' into an int, or None if not a valid price."""
    if value is None:
        return None
    text = str(value).strip().upper()
    if text in ("EVEN", "EV"):
        return 100
    try:
        price = int(float(text))
    except (ValueError, OverflowError):
        return None
    return price if abs(price) >= 100 else None


def _parse_line(value: Any) -> float | None:
    """Parse '+5.5' / '-3' / 'PK' / 'o216.5' / 'u39.5' into a float, or None."""
    if value is None:
        return None
    text = str(value).strip().upper()
    if text in ("PK", "PICK", "EVEN"):
        return 0.0
    try:
        return float(text.lstrip("OU"))
    except ValueError:
        return None


def _utc_iso(timestamp: Any) -> str:
    """Normalize ESPN timestamps to 'YYYY-MM-DDTHH:MM:SSZ'."""
    if timestamp is None:
        return None
    try:
        dt = datetime.fromisoformat(str(timestamp).replace("Z", "+00:00"))
    except ValueError:
        return str(timestamp)
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _event_status_name(event: dict) -> str | None:
    """Extract status type name from event or its competition."""
    status = event.get("status") or ((event.get("competitions") or [{}])[0].get("status")) or {}
    return (status.get("type") or {}).get("name")


def _extract_week_info(board: dict) -> dict[str, Any]:
    """Extract season, season_type, week, and teams_on_bye from scoreboard."""
    season_info = board.get("season") or {}
    week_info = board.get("week") or {}
    return {
        "season": int(season_info.get("year")) if season_info.get("year") else None,
        "season_type": int(season_info.get("type")) if season_info.get("type") else None,
        "week": int(week_info.get("number")) if week_info.get("number") else None,
        "teams_on_bye": [
            normalize_nfl_team_abbrev(t) for t in (week_info.get("teamsOnBye") or [])
            if normalize_nfl_team_abbrev(t)
        ],
    }


def _parse_competitors(competition: dict) -> tuple[dict, dict] | None:
    """Parse home/away competitors from competition. Returns (home, away) dicts."""
    home = away = None
    for competitor in competition.get("competitors") or []:
        team = competitor.get("team") or {}
        abbrev = normalize_nfl_team_abbrev(team.get("abbreviation"))
        if not abbrev:
            continue
        side = {
            "abbrev": abbrev,
            "full_name": team.get("displayName"),
            "team_id": str(team.get("id")) if team.get("id") else None,
            "score": competitor.get("score"),
        }
        if competitor.get("homeAway") == "home":
            home = side
        elif competitor.get("homeAway") == "away":
            away = side
    if home and away:
        return home, away
    return None


def _draftkings_odds(competition: dict) -> dict | None:
    """Extract DraftKings odds entry from competition odds list."""
    for entry in competition.get("odds") or []:
        if entry and str((entry.get("provider") or {}).get("id")) == PROVIDER_ID:
            return entry
    return None


def _close(odds: dict, market: str, side: str) -> dict:
    """Get close sub-dict for a market/side."""
    return ((odds.get(market) or {}).get(side) or {}).get("close") or {}


# ──────────────────────────────────────────────────────────────────────────────
# Scoreboard & Week Info
# ──────────────────────────────────────────────────────────────────────────────
def fetch_espn_nfl_scoreboard(
    season: int | None = None,
    week: int | None = None,
    season_type: int | None = None,
) -> dict:
    """
    Fetch ESPN NFL scoreboard.

    With no params, fetches current active NFL week.
    With season/week/season_type, passes query params cleanly.
    """
    url = f"{ESPN_NFL_BASE}/scoreboard"
    params = []
    if season is not None:
        params.append(f"dates={season}")
    if season_type is not None:
        params.append(f"seasontype={season_type}")
    if week is not None:
        params.append(f"week={week}")
    if params:
        url += "?" + "&".join(params)
    return _fetch_json(url)


# ──────────────────────────────────────────────────────────────────────────────
# Live DraftKings Odds
# ──────────────────────────────────────────────────────────────────────────────
def _parse_matchup_odds(
    event: dict,
    season: int | None,
    week: int | None,
    season_type: int | None,
    include_completed: bool,
) -> list[dict]:
    """Parse all DraftKings odds rows for a single event."""
    status_name = _event_status_name(event)
    if not include_completed and status_name in _SKIP_STATUSES:
        return []

    competition = (event.get("competitions") or [{}])[0]
    competitors = _parse_competitors(competition)
    if not competitors:
        return []
    home, away = competitors

    odds = _draftkings_odds(competition)
    if not odds:
        return []

    event_id = str(event.get("id"))
    commence_time = _utc_iso(event.get("date") or competition.get("date"))
    neutral_site = bool(competition.get("neutralSite"))
    venue = competition.get("venue") or {}
    indoor = bool(venue.get("indoor"))
    venue_name = venue.get("fullName")

    # Canonical game_id matching nflverse format when season/week/season_type known
    canon_week = _canonical_nfl_week(season, week, season_type)
    # Skip preseason and Pro Bowl entirely
    if canon_week is None:
        return []

    if season is not None and canon_week is not None:
        game_id = f"{season}_{int(canon_week):02d}_{away['abbrev']}_{home['abbrev']}"
    else:
        game_id = f"espn_nfl_{event_id}"

    base = {
        "game_id": game_id,
        "espn_event_id": event_id,
        "season": season,
        "week": canon_week,  # Store canonical week in output
        "commence_time": commence_time,
        "home_team": home["abbrev"],
        "away_team": away["abbrev"],
        "home_team_full": NFL_ABBREV_TO_TEAM.get(home["abbrev"], home["full_name"]),
        "away_team_full": NFL_ABBREV_TO_TEAM.get(away["abbrev"], away["full_name"]),
        "bookmaker": BOOKMAKER,
        "neutral_site": neutral_site,
        "indoor": indoor,
        "venue_name": venue_name,
        "status": status_name,
    }

    rows = []

    # ─── Moneyline (h2h) ───
    home_ml = _parse_american(_close(odds, "moneyline", "home").get("odds"))
    away_ml = _parse_american(_close(odds, "moneyline", "away").get("odds"))
    # Fallback: homeTeamOdds.moneyLine / awayTeamOdds.moneyLine
    if home_ml is None:
        home_ml = _parse_american((odds.get("homeTeamOdds") or {}).get("moneyLine"))
    if away_ml is None:
        away_ml = _parse_american((odds.get("awayTeamOdds") or {}).get("moneyLine"))
    if home_ml is not None and away_ml is not None:
        rows.append({**base, "market_type": "h2h", "home_price": home_ml, "away_price": away_ml})

    # ─── Spreads (home-spread convention: NEGATIVE = home favored) ───
    home_sp = _close(odds, "pointSpread", "home")
    away_sp = _close(odds, "pointSpread", "away")
    spread_point = _parse_line(home_sp.get("line"))  # home perspective
    # Fallback to top-level spread
    if spread_point is None:
        spread_point = _parse_line(odds.get("spread"))
    home_price = _parse_american(home_sp.get("odds"))
    away_price = _parse_american(away_sp.get("odds"))
    # Fallback: homeTeamOdds.spreadOdds / awayTeamOdds.spreadOdds
    if home_price is None:
        home_price = _parse_american((odds.get("homeTeamOdds") or {}).get("spreadOdds"))
    if away_price is None:
        away_price = _parse_american((odds.get("awayTeamOdds") or {}).get("spreadOdds"))
    if spread_point is not None and home_price is not None and away_price is not None:
        rows.append({**base, "market_type": "spreads", "home_price": home_price, "away_price": away_price, "spread_point": spread_point})

    # ─── Totals ───
    total_point = _parse_line(odds.get("overUnder"))
    over_price = _parse_american(_close(odds, "total", "over").get("odds"))
    under_price = _parse_american(_close(odds, "total", "under").get("odds"))
    # Fallback: overOdds / underOdds
    if over_price is None:
        over_price = _parse_american(odds.get("overOdds"))
    if under_price is None:
        under_price = _parse_american(odds.get("underOdds"))
    if total_point is not None and over_price is not None and under_price is not None:
        rows.append({**base, "market_type": "totals", "home_price": over_price, "away_price": under_price, "total_point": total_point})

    return rows


def fetch_espn_nfl_odds(
    season: int | None = None,
    week: int | None = None,
    season_type: int | None = None,
    include_completed: bool = False,
    save_snapshots: bool = False,
    db_path: str | None = None,
) -> tuple[pd.DataFrame, str]:
    """
    Fetch live DraftKings odds from ESPN NFL scoreboard.

    Returns (odds_df, SOURCE_LABEL). DataFrame columns = NFL_ODDS_COLUMNS.

    When save_snapshots=True, persists to nfl_odds_snapshots via model.nfl.database.
    """
    board = fetch_espn_nfl_scoreboard(season=season, week=week, season_type=season_type)
    week_info = _extract_week_info(board)
    # Use scoreboard's season/week if not provided
    if season is None:
        season = week_info["season"]
    if week is None:
        week = week_info["week"]
    if season_type is None:
        season_type = week_info["season_type"]

    all_rows = []
    for event in board.get("events") or []:
        all_rows.extend(_parse_matchup_odds(event, season, week, season_type, include_completed))

    df = pd.DataFrame(all_rows, columns=NFL_ODDS_COLUMNS) if all_rows else pd.DataFrame(columns=NFL_ODDS_COLUMNS)
    print(f"Found {len(df)} ESPN NFL odds records ({BOOKMAKER}) across {len(board.get('events') or [])} games")

    if save_snapshots and not df.empty:
        # Prepare snapshots for database
        snapshots = df[NFL_ODDS_COLUMNS].to_dict(orient="records")
        save_odds_snapshots(snapshots, db_path=db_path)

    return df, SOURCE_LABEL


# ──────────────────────────────────────────────────────────────────────────────
# Live Injuries & Enriched Weather
# ──────────────────────────────────────────────────────────────────────────────
def _parse_injury_comment(injury: dict) -> str | None:
    """Extract comment from injury, falling back to structured details."""
    # shortComment usually absent in NFL ESPN; try defensively
    comment = injury.get("shortComment") or injury.get("longComment")
    if comment:
        return comment
    details = injury.get("details") or {}
    parts = [details.get(k) for k in ("side", "type", "location", "detail")]
    text = " ".join(p for p in parts if p and p != "Not Specified")
    if details.get("returnDate"):
        text = f"{text} (est. return {details['returnDate']})".strip()
    return text if text else None


def fetch_espn_nfl_event_details(event_ids: list[str]) -> list[dict | None]:
    """Fetch summary (event details) for multiple event IDs in parallel."""
    urls = [f"{ESPN_NFL_BASE}/summary?event={eid}" for eid in event_ids]
    return _fetch_many(urls)


def _parse_injuries_from_summary(payload: dict) -> dict[str, list[dict]]:
    """Parse injuries from summary payload. Returns {team_abbrev: [injury_entries]}."""
    injuries_by_team = {}
    for block in (payload or {}).get("injuries") or []:
        team = normalize_nfl_team_abbrev((block.get("team") or {}).get("abbreviation"))
        if not team:
            continue
        entries = injuries_by_team.setdefault(team, [])
        seen = {e["player"] for e in entries}
        for injury in block.get("injuries") or []:
            athlete = injury.get("athlete") or {}
            player = athlete.get("displayName")
            if not player or player in seen:
                continue
            pos_abbrev = (athlete.get("position") or {}).get("abbreviation")
            seen.add(player)
            entries.append({
                "player": player,
                "espn_id": str(athlete.get("id")) if athlete.get("id") else None,
                "position": pos_abbrev,
                "status": injury.get("status"),
                "comment": _parse_injury_comment(injury),
                "is_qb": pos_abbrev == "QB",
            })
    return injuries_by_team


def fetch_espn_nfl_injuries(event_ids: list[str] | None = None, scoreboard: dict | None = None) -> dict[str, list[dict]]:
    """
    Fetch and parse injuries for given event IDs (or from scoreboard events).
    Returns {team_abbrev: [{"player", "espn_id", "position", "status", "comment", "is_qb"}, ...]}.
    """
    if event_ids is None:
        if scoreboard is None:
            return {}
        event_ids = [str(e.get("id")) for e in scoreboard.get("events") or [] if e.get("id")]

    payloads = fetch_espn_nfl_event_details(event_ids)
    all_injuries = {}
    for payload in payloads:
        if not payload:
            continue
        team_injuries = _parse_injuries_from_summary(payload)
        for team, entries in team_injuries.items():
            all_injuries.setdefault(team, []).extend(entries)
    return all_injuries


def _parse_weather_from_scoreboard(event: dict) -> dict:
    """Parse weather from scoreboard event (has 'indoor' from venue)."""
    competition = (event.get("competitions") or [{}])[0]
    venue = competition.get("venue") or {}
    indoor = bool(venue.get("indoor"))
    weather = event.get("weather") or {}
    return {
        "indoor": indoor,
        "temp": weather.get("temperature"),
        "wind": None,  # scoreboard doesn't have wind; use summary
        "precip_pct": None,
        "condition": weather.get("displayValue"),
        "grass": None,
        "venue": venue.get("fullName"),
    }


def _parse_weather_from_summary(payload: dict, indoor: bool) -> dict:
    """
    Parse enriched weather from summary gameInfo.

    Note: ESPN exposes 'gust' (peak wind gust) not sustained wind for outdoor games.
    For indoor/dome games, wind and precip_pct are unconditionally set to 0.0
    for game-play modeling purposes, and temp is set to 70.0 (with raw outdoor
    temperature saved as 'outdoor_temp' if present).
    """
    game_info = (payload or {}).get("gameInfo") or {}
    weather = game_info.get("weather") or {}
    venue = game_info.get("venue") or {}

    raw_temp = weather.get("temperature")
    # ESPN exposes gust, not sustained wind. A calm gust of 0 must not fall through.
    gust = weather.get("gust")
    wind = gust if gust is not None else weather.get("wind")
    precip = weather.get("precipitation")

    if indoor:
        # Unconditionally normalize dome conditions for downstream models
        return {
            "indoor": True,
            "temp": 70.0,
            "outdoor_temp": float(raw_temp) if raw_temp is not None else None,
            "wind": 0.0,
            "precip_pct": 0.0,
            "condition": weather.get("displayValue") or weather.get("conditionId") or "Indoors",
            "grass": venue.get("grass"),
            "venue": venue.get("fullName"),
        }

    return {
        "indoor": False,
        "temp": float(raw_temp) if raw_temp is not None else None,
        "outdoor_temp": None,
        "wind": float(wind) if wind is not None else None,
        "precip_pct": float(precip) if precip is not None else None,
        "condition": weather.get("displayValue") or weather.get("conditionId"),
        "grass": venue.get("grass"),
        "venue": venue.get("fullName"),
    }


def fetch_espn_nfl_weather(event_ids: list[str], scoreboard: dict | None = None) -> dict[str, dict]:
    """
    Fetch enriched weather for event IDs.
    Returns {espn_event_id: {"indoor", "temp", "wind", "precip_pct", "condition", "grass", "venue", "outdoor_temp"}}.

    When scoreboard is provided, uses its venue.indoor flag.
    When scoreboard is None (or an event isn't in the scoreboard), falls back to inspecting
    the summary payload's header.competitions[0].competitors to find the home team,
    normalizes via normalize_nfl_team_abbrev, and checks NFL_STADIUMS[home_team].roof_type == "dome".
    Neutral site games only use home stadium fallback when not neutralSite.
    """
    # First get indoor status from scoreboard if available
    indoor_map = {}
    neutral_site_map = {}
    if scoreboard:
        for event in scoreboard.get("events") or []:
            raw_id = event.get("id")
            if raw_id is None:
                continue
            eid = str(raw_id)
            if not eid:
                continue
            competition = (event.get("competitions") or [{}])[0]
            indoor_map[eid] = bool(competition.get("venue", {}).get("indoor"))
            neutral_site_map[eid] = bool(competition.get("neutralSite"))

    payloads = fetch_espn_nfl_event_details(event_ids)
    weather_by_event = {}
    for eid, payload in zip(event_ids, payloads):
        indoor = indoor_map.get(eid, False)
        neutral_site = neutral_site_map.get(eid, False)

        # Fallback: if not in scoreboard (or indoor unknown), determine from summary payload
        if eid not in indoor_map and payload:
            game_info = (payload or {}).get("gameInfo") or {}
            # Try to get competitors from summary's header/competitions
            # The summary endpoint has a different structure - look for competitions in gameInfo or header
            header = (payload or {}).get("header") or {}
            competitions = header.get("competitions") or game_info.get("competitions") or []
            if competitions:
                comp = competitions[0]
                competitors = comp.get("competitors") or []
                home_abbrev = None
                for c in competitors:
                    team = c.get("team") or {}
                    abbrev = normalize_nfl_team_abbrev(team.get("abbreviation"))
                    if abbrev and c.get("homeAway") == "home":
                        home_abbrev = abbrev
                        break
                if home_abbrev:
                    # Check if neutral site in summary
                    neutral_site = bool(comp.get("neutralSite"))
                    if not neutral_site:
                        stadium = NFL_STADIUMS.get(home_abbrev)
                        if stadium and stadium.roof_type == "dome":
                            indoor = True

        if not payload:
            weather_by_event[eid] = {
                "indoor": indoor, "temp": None, "wind": None, "precip_pct": None,
                "condition": None, "grass": None, "venue": None, "outdoor_temp": None
            }
            continue
        weather_by_event[eid] = _parse_weather_from_summary(payload, indoor)
    return weather_by_event


def get_qb_injury_flags(home_team: str, away_team: str, injuries_by_team: dict[str, list[dict]]) -> dict[str, bool]:
    """
    Return QB injury flags for home and away teams.
    Keys: 'home_qb_out', 'home_qb_doubtful', 'home_qb_questionable', 'home_qb_ir',
          'away_qb_out', 'away_qb_doubtful', 'away_qb_questionable', 'away_qb_ir'.

    Normalizes home_team and away_team via normalize_nfl_team_abbrev so that
    passing "LAR" or "WSH" matches canonical "LA" / "WAS" in injuries_by_team.
    """
    home_team = normalize_nfl_team_abbrev(home_team) or home_team
    away_team = normalize_nfl_team_abbrev(away_team) or away_team

    flags = {}
    for prefix, team in [("home", home_team), ("away", away_team)]:
        team_injuries = injuries_by_team.get(team, [])
        qb_statuses = [inj["status"] for inj in team_injuries if inj.get("is_qb")]
        flags[f"{prefix}_qb_out"] = any(s == "Out" for s in qb_statuses)
        flags[f"{prefix}_qb_doubtful"] = any(s == "Doubtful" for s in qb_statuses)
        flags[f"{prefix}_qb_questionable"] = any(s == "Questionable" for s in qb_statuses)
        flags[f"{prefix}_qb_ir"] = any(s == "Injured Reserve" for s in qb_statuses)
    return flags


# ──────────────────────────────────────────────────────────────────────────────
# Scores for Automated Settlement
# ──────────────────────────────────────────────────────────────────────────────
def fetch_espn_nfl_scores(
    season: int | None = None,
    week: int | None = None,
    season_type: int | None = None,
) -> pd.DataFrame:
    """
    Fetch completed game scores for automated settlement.
    Returns DataFrame with: game_id, espn_event_id, season, week, commence_time,
    home_team, away_team, home_score, away_score, status, completed, result, total.
    """
    board = fetch_espn_nfl_scoreboard(season=season, week=week, season_type=season_type)
    week_info = _extract_week_info(board)
    if season is None:
        season = week_info["season"]
    if week is None:
        week = week_info["week"]
    if season_type is None:
        season_type = week_info["season_type"]

    rows = []
    for event in board.get("events") or []:
        competition = (event.get("competitions") or [{}])[0]
        competitors = _parse_competitors(competition)
        if not competitors:
            continue
        home, away = competitors

        status_name = _event_status_name(event)
        completed = status_name in {"STATUS_FINAL"}
        # Only parse scores for completed games; scheduled games have "0" strings
        if completed:
            home_score = int(home["score"]) if home["score"] is not None else None
            away_score = int(away["score"]) if away["score"] is not None else None
        else:
            home_score = None
            away_score = None

        event_id = str(event.get("id"))
        canon_week = _canonical_nfl_week(season, week, season_type)
        # Skip preseason and Pro Bowl entirely
        if canon_week is None:
            continue

        if season is not None and canon_week is not None:
            game_id = f"{season}_{int(canon_week):02d}_{away['abbrev']}_{home['abbrev']}"
        else:
            game_id = f"espn_nfl_{event_id}"

        result = home_score - away_score if home_score is not None and away_score is not None else None
        total = home_score + away_score if home_score is not None and away_score is not None else None

        rows.append({
            "game_id": game_id,
            "espn_event_id": event_id,
            "season": season,
            "week": canon_week,  # Store canonical week in output
            "commence_time": _utc_iso(event.get("date") or competition.get("date")),
            "home_team": home["abbrev"],
            "away_team": away["abbrev"],
            "home_score": home_score,
            "away_score": away_score,
            "status": status_name,
            "completed": completed,
            "result": result,
            "total": total,
        })

    cols = ["game_id", "espn_event_id", "season", "week", "commence_time",
            "home_team", "away_team", "home_score", "away_score",
            "status", "completed", "result", "total"]
    return pd.DataFrame(rows, columns=cols) if rows else pd.DataFrame(columns=cols)