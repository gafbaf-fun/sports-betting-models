"""
Free ESPN data source: DraftKings game odds, player props and live injuries,
plus team / player season stats computed from the local SQLite cache.

`fetch_espn_nba_odds()` and `fetch_espn_player_props()` return the same shapes
as `model.odds_data.fetch_nba_odds()` / `fetch_player_props()`, with the string
"ESPN Free" in place of the Odds API "requests remaining" count.

Totals rows carry the Over price in `home_price` and the Under price in
`away_price`.
"""
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone
import os
import sys
import time

import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import ABBREV_TO_TEAM, NBA_CURRENT_SEASON_YEAR
from model.database import get_connection
from model.espn_sync import ESPN_BASE, _EASTERN, _fetch_json, normalize_team_abbrev
from model.utils import american_to_implied_prob, normalize_player_name, parse_minutes

ESPN_CORE_BASE = "https://sports.core.api.espn.com/v2/sports/basketball/leagues/nba"
SOURCE_LABEL = "ESPN Free"
BOOKMAKER = "DraftKings"
PROVIDER_ID = "100"
REQUEST_TIMEOUT = 15
REQUEST_RETRIES = 3
MAX_WORKERS = 8
# Prop pages 404 until DraftKings posts them; one attempt keeps that a fast skip.
PROP_PAGE_RETRIES = 1
# Athlete names/teams barely change, so a short-lived cache is safe across loads.
ATHLETE_CACHE_TTL = 6 * 60 * 60  # seconds

ODDS_COLUMNS = [
    "game_id", "commence_time", "home_team", "away_team", "home_team_full",
    "away_team_full", "bookmaker", "market_type", "home_price", "away_price",
    "spread_point", "total_point",
]
PROP_COLUMNS = [
    "game_id", "player_name", "team", "prop_type", "line", "over_price",
    "under_price", "bookmaker", "commence_time", "home_team", "away_team",
    "alternates",
]

# ESPN two-sided market name -> app prop type
_PROP_MARKETS = {
    "Total Points": "Points",
    "Total Rebounds": "Rebounds",
    "Total Assists": "Assists",
    "Total 3-Point Field Goals": "3-Pointers",
    "Total 3-Pointers Made": "3-Pointers",
}
# ESPN one-sided "k+" market name -> app prop type
_MILESTONE_MARKETS = {
    "Points Milestones": "Points",
    "Rebounds Milestones": "Rebounds",
    "Assists Milestones": "Assists",
    "3-Point Field Goals Milestones": "3-Pointers",
    "3-Pointers Made Milestones": "3-Pointers",
}
_SKIP_STATUSES = {"STATUS_FINAL", "STATUS_POSTPONED", "STATUS_CANCELED"}

# {athlete ref URL: (display name, ESPN team id, fetched_at)}; successes only.
_ATHLETE_CACHE = {}


def _get_json(url, timeout=None, retries=None):
    return _fetch_json(
        url,
        timeout=REQUEST_TIMEOUT if timeout is None else timeout,
        retries=REQUEST_RETRIES if retries is None else retries,
    )


def _try_get_json(url, timeout=None, retries=None):
    """Like `_get_json` but returns None (and says why) instead of raising."""
    try:
        return _get_json(url, timeout=timeout, retries=retries)
    except Exception as exc:
        print(f"  Warning: {exc}")
        return None


def _fetch_many(urls, timeout=None, retries=None):
    """Fetch URLs concurrently; results line up with `urls` (None on failure)."""
    urls = list(urls)
    if not urls:
        return []

    def fetch(url):
        return _try_get_json(url, timeout=timeout, retries=retries)

    with ThreadPoolExecutor(max_workers=min(MAX_WORKERS, len(urls))) as executor:
        return list(executor.map(fetch, urls))


# ===== Scoreboard =====

def _today_eastern():
    return datetime.now(_EASTERN).date()


def _date_param(target_date):
    """Accept a date/datetime, 'YYYY-MM-DD' or 'YYYYMMDD' and return 'YYYYMMDD'."""
    if hasattr(target_date, "strftime"):
        return target_date.strftime("%Y%m%d")
    return str(target_date).strip()[:10].replace("-", "")


def _event_status(event):
    status = event.get("status") or ((event.get("competitions") or [{}])[0].get("status")) or {}
    return (status.get("type") or {}).get("name")


def fetch_espn_scoreboard(target_date=None, allow_next_day_fallback=True):
    """
    Return the ESPN scoreboard payload for a date (default: today, US/Eastern).

    With no explicit date, if today has no game still waiting to tip off, the
    next day's scoreboard is returned instead when it has scheduled games.
    Raises RuntimeError if today's (or the requested) scoreboard cannot be read.
    """
    def url_for(day):
        return f"{ESPN_BASE}/scoreboard?dates={_date_param(day)}"

    if target_date is not None:
        return _get_json(url_for(target_date))

    today = _today_eastern()
    board = _get_json(url_for(today))
    if allow_next_day_fallback and not _has_scheduled(board):
        next_board = _try_get_json(url_for(today + timedelta(days=1)))
        if next_board and _has_scheduled(next_board):
            return next_board
    return board


def _has_scheduled(board):
    return any(_event_status(e) == "STATUS_SCHEDULED" for e in board.get("events") or [])


def _utc_iso(timestamp):
    """Normalize ESPN timestamps to the Odds API's 'YYYY-MM-DDTHH:MM:SSZ'."""
    try:
        dt = datetime.fromisoformat(str(timestamp).replace("Z", "+00:00"))
    except ValueError:
        return timestamp
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _parse_matchup(event):
    """Return shared game fields (plus competition and team-id map) or None."""
    competition = (event.get("competitions") or [{}])[0]
    sides, team_ids = {}, {}
    for competitor in competition.get("competitors") or []:
        team = competitor.get("team") or {}
        abbrev = normalize_team_abbrev(team.get("abbreviation"))
        sides[competitor.get("homeAway")] = (abbrev, team.get("displayName"))
        team_ids[str(team.get("id") or competitor.get("id"))] = abbrev
    if not (sides.get("home") and sides.get("away") and sides["home"][0] and sides["away"][0]):
        return None
    home, away = sides["home"], sides["away"]
    return {
        "event_id": str(event.get("id")),
        "game_id": f"espn_{event.get('id')}",
        "commence_time": _utc_iso(event.get("date") or competition.get("date")),
        "home_team": home[0],
        "away_team": away[0],
        "home_team_full": ABBREV_TO_TEAM.get(home[0], home[1]),
        "away_team_full": ABBREV_TO_TEAM.get(away[0], away[1]),
        "competition": competition,
        "team_ids": team_ids,
    }


def _open_matchups(target_date, allow_next_day_fallback):
    board = fetch_espn_scoreboard(target_date, allow_next_day_fallback=allow_next_day_fallback)
    matchups = (
        _parse_matchup(e) for e in board.get("events") or []
        if _event_status(e) not in _SKIP_STATUSES
    )
    return [m for m in matchups if m]


# ===== Game odds =====

def _parse_american(value):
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


def _parse_line(value):
    """Parse '+5.5' / '-3' / 'PK' / 'o216.5' into a float, or None."""
    if value is None:
        return None
    text = str(value).strip().upper()
    if text in ("PK", "PICK", "EVEN"):
        return 0.0
    try:
        return float(text.lstrip("OU"))
    except ValueError:
        return None


def _close(odds, market, side):
    return ((odds.get(market) or {}).get(side) or {}).get("close") or {}


def _draftkings_odds(competition):
    for entry in competition.get("odds") or []:
        if entry and str((entry.get("provider") or {}).get("id")) == PROVIDER_ID:
            return entry
    return None


def _game_odds_rows(matchup):
    odds = _draftkings_odds(matchup["competition"])
    if not odds:
        return []
    base = {key: matchup[key] for key in ODDS_COLUMNS[:6]}
    base["bookmaker"] = BOOKMAKER

    def row(market_type, home_price, away_price, spread_point=None, total_point=None):
        return {
            **base, "market_type": market_type, "home_price": home_price,
            "away_price": away_price, "spread_point": spread_point, "total_point": total_point,
        }

    rows = []
    home_ml = _parse_american(_close(odds, "moneyline", "home").get("odds"))
    away_ml = _parse_american(_close(odds, "moneyline", "away").get("odds"))
    if home_ml is not None and away_ml is not None:
        rows.append(row("h2h", home_ml, away_ml))

    home_sp = _close(odds, "pointSpread", "home")
    away_sp = _close(odds, "pointSpread", "away")
    point = _parse_line(home_sp.get("line"))
    home_price = _parse_american(home_sp.get("odds"))
    away_price = _parse_american(away_sp.get("odds"))
    if point is not None and home_price is not None and away_price is not None:
        rows.append(row("spreads", home_price, away_price, spread_point=point))

    total = _parse_line(odds.get("overUnder"))
    over = _parse_american(_close(odds, "total", "over").get("odds"))
    under = _parse_american(_close(odds, "total", "under").get("odds"))
    if total is not None and over is not None and under is not None:
        rows.append(row("totals", over, under, total_point=total))
    return rows


def fetch_espn_nba_odds(target_date=None, allow_next_day_fallback=True):
    """DraftKings h2h / spreads / totals from ESPN. Returns (DataFrame, "ESPN Free")."""
    try:
        matchups = _open_matchups(target_date, allow_next_day_fallback)
    except Exception as exc:
        print(f"Error fetching ESPN odds: {exc}")
        return pd.DataFrame(columns=ODDS_COLUMNS), SOURCE_LABEL

    rows = [r for m in matchups for r in _game_odds_rows(m)]
    print(f"Found {len(rows)} ESPN odds records ({BOOKMAKER}) across {len(matchups)} open games")
    return pd.DataFrame(rows, columns=ODDS_COLUMNS), SOURCE_LABEL


# ===== Injuries =====

def _injury_comment(injury):
    comment = injury.get("shortComment") or injury.get("longComment")
    if comment:
        return comment
    details = injury.get("details") or {}
    parts = [details.get(k) for k in ("side", "type", "detail")]
    text = " ".join(p for p in parts if p and p != "Not Specified")
    if details.get("returnDate"):
        text = f"{text} (est. return {details['returnDate']})".strip()
    return text


def fetch_espn_injuries(target_date=None, event_ids=None):
    """
    Injury report for the teams playing on a date (or in `event_ids`).

    Returns {team_abbrev: [{"player", "status", "comment"}, ...]}. A team that is
    missing from the result may simply have failed to load.
    """
    if event_ids is None:
        try:
            board = fetch_espn_scoreboard(target_date)
        except Exception as exc:
            print(f"Error fetching ESPN injuries: {exc}")
            return {}
        event_ids = [e.get("id") for e in board.get("events") or [] if e.get("id")]

    # All events are fetched in a single parallel round (deduplicated), so a
    # five-game report costs roughly one request's latency, not five in series.
    urls = list(dict.fromkeys(
        f"{ESPN_BASE}/summary?event={str(eid).replace('espn_', '')}" for eid in event_ids
    ))
    injuries_by_team = {}
    for payload in _fetch_many(urls):
        for block in (payload or {}).get("injuries") or []:
            team = normalize_team_abbrev((block.get("team") or {}).get("abbreviation"))
            if not team:
                continue
            entries = injuries_by_team.setdefault(team, [])
            seen = {e["player"] for e in entries}
            for injury in block.get("injuries") or []:
                player = (injury.get("athlete") or {}).get("displayName")
                if not player or player in seen:
                    continue
                seen.add(player)
                entries.append({
                    "player": player,
                    "status": injury.get("status"),
                    "comment": _injury_comment(injury),
                })
    return injuries_by_team


def get_player_injury_status(player_name, injuries_by_team):
    """Return {"team", "player", "status", "comment"} for a listed player, else None."""
    target = normalize_player_name(player_name)
    if not target:
        return None
    for team, entries in (injuries_by_team or {}).items():
        for entry in entries:
            if normalize_player_name(entry.get("player")) == target:
                return {"team": team, **entry}
    return None


# ===== Player props =====

def _is_not_found(exc):
    """True when an ESPN request failed with HTTP 404 (prop pages 404 until posted)."""
    cause = getattr(exc, "__cause__", None)
    response = getattr(cause, "response", None)
    if response is not None and getattr(response, "status_code", None) == 404:
        return True
    return "404 Client Error" in str(exc)


def _fetch_first_prop_pages(urls):
    """First prop pages, one attempt each: a 404 means "not posted yet" (empty page),
    any other failure returns None so the caller can retry it."""
    urls = list(urls)
    if not urls:
        return []

    def fetch(url):
        try:
            return _get_json(url, retries=PROP_PAGE_RETRIES)
        except Exception as exc:
            if _is_not_found(exc):
                return {"pageCount": 0, "items": []}
            print(f"  Warning: {exc}")
            return None

    with ThreadPoolExecutor(max_workers=min(MAX_WORKERS, len(urls))) as executor:
        return list(executor.map(fetch, urls))


def _fetch_prop_items(event_ids):
    """Return {event_id: [prop items in ESPN page order]}."""
    def url_for(event_id, page):
        return (
            f"{ESPN_CORE_BASE}/events/{event_id}/competitions/{event_id}"
            f"/odds/{PROVIDER_ID}/propBets?limit=250&page={page}"
        )

    event_ids = list(dict.fromkeys(event_ids))
    if not event_ids:
        return {}

    # One cheap, parallel round for the first page of every event. Until
    # DraftKings posts props these all 404, so a successful empty page means
    # "not posted yet": return immediately instead of walking page counts/athletes.
    first_pages = dict(zip(
        event_ids,
        _fetch_first_prop_pages([url_for(e, 1) for e in event_ids]),
    ))
    # A failed request (payload None, not a 404) is not the same as an empty page.
    # Retry those with the normal retry policy before concluding there are no props.
    failed = [e for e, payload in first_pages.items() if payload is None]
    if failed:
        first_pages.update(zip(failed, _fetch_many([url_for(e, 1) for e in failed])))
    if not any((payload or {}).get("items") for payload in first_pages.values()):
        return {event_id: [] for event_id in event_ids}

    later = [
        (event_id, page)
        for event_id, payload in first_pages.items() if payload
        for page in range(2, int(payload.get("pageCount") or 1) + 1)
    ]
    later_pages = dict(zip(later, _fetch_many([url_for(*key) for key in later])))

    items = {}
    for event_id, payload in first_pages.items():
        collected = list((payload or {}).get("items") or [])
        for key in later:
            if key[0] == event_id:
                collected.extend((later_pages[key] or {}).get("items") or [])
        items[event_id] = collected
    return items


def _athlete_url(item):
    ref = (item.get("athlete") or {}).get("$ref") or ""
    return ref.replace("http://", "https://", 1)


def _item_line(item):
    value = ((item.get("current") or {}).get("target") or {}).get("value")
    if value is None:
        value = ((item.get("odds") or {}).get("total") or {}).get("value")
        value = str(value).rstrip("+") if value is not None else None
    return _parse_line(value)


def _item_price(item):
    return _parse_american(((item.get("odds") or {}).get("american") or {}).get("value"))


def _order_over_under(first, second, milestone):
    """
    ESPN does not label the two sides of a prop; the first is normally the Over.
    `milestone` is the price of "line + 0.5 or more", which is the same wager as
    the Over, so swap when the second price is the closer match.
    """
    if milestone is not None:
        target = american_to_implied_prob(milestone)
        if (abs(american_to_implied_prob(second) - target)
                < abs(american_to_implied_prob(first) - target)):
            return second, first
    return first, second


def _two_sided_lines(items):
    """Return {(athlete_url, prop_type): [{"line", "over_price", "under_price"}]}."""
    sides, milestones = {}, {}
    for item in items:
        market = (item.get("type") or {}).get("name")
        athlete, line = _athlete_url(item), _item_line(item)
        if not athlete or line is None:
            continue
        if market in _PROP_MARKETS:
            sides.setdefault((athlete, _PROP_MARKETS[market], line), []).append(_item_price(item))
        elif market in _MILESTONE_MARKETS:
            price = _item_price(item)
            if price is not None:
                milestones[(athlete, _MILESTONE_MARKETS[market], line)] = price

    lines = {}
    for (athlete, prop_type, line), prices in sides.items():
        # Anything but exactly two priced sides cannot be assigned safely.
        if len(prices) != 2 or None in prices:
            continue
        # Milestone k covers Over k-0.5; whole-number lines have no equivalent.
        milestone = milestones.get((athlete, prop_type, line + 0.5)) if line % 1 == 0.5 else None
        over, under = _order_over_under(prices[0], prices[1], milestone)
        lines.setdefault((athlete, prop_type), []).append(
            {"line": line, "over_price": over, "under_price": under}
        )
    return lines


def _cached_athlete(url):
    """Return a fresh cached (name, team_id) for `url`, else None."""
    entry = _ATHLETE_CACHE.get(url)
    if not entry:
        return None
    name, team_id, fetched_at = entry
    if time.time() - fetched_at > ATHLETE_CACHE_TTL:
        _ATHLETE_CACHE.pop(url, None)
        return None
    return name, team_id


def _resolve_athletes(urls):
    # Deduplicate first so one call never fetches the same athlete twice.
    unique = list(dict.fromkeys(url for url in urls if url))
    missing = [url for url in unique if _cached_athlete(url) is None]
    for url, payload in zip(missing, _fetch_many(missing)):
        name = (payload or {}).get("displayName")
        if not name:
            continue
        team_ref = ((payload.get("team") or {}).get("$ref") or "").split("?")[0]
        team_id = team_ref.rstrip("/").rsplit("/", 1)[-1] if team_ref else None
        _ATHLETE_CACHE[url] = (name, team_id, time.time())

    resolved = {}
    for url in unique:
        entry = _cached_athlete(url)
        if entry is not None:
            resolved[url] = entry
    return resolved


def _imbalance(line):
    return abs(
        american_to_implied_prob(line["over_price"]) - american_to_implied_prob(line["under_price"])
    )


def fetch_espn_player_props(target_date=None, include_threes=True, allow_next_day_fallback=True):
    """Two-sided DraftKings player props from ESPN. Returns (DataFrame, "ESPN Free")."""
    try:
        matchups = _open_matchups(target_date, allow_next_day_fallback)
    except Exception as exc:
        print(f"Error fetching ESPN player props: {exc}")
        return pd.DataFrame(columns=PROP_COLUMNS), SOURCE_LABEL

    items = _fetch_prop_items([m["event_id"] for m in matchups])
    lines_by_event = {event_id: _two_sided_lines(i) for event_id, i in items.items()}
    if not include_threes:
        lines_by_event = {
            e: {k: v for k, v in lines.items() if k[1] != "3-Pointers"}
            for e, lines in lines_by_event.items()
        }
    athletes = _resolve_athletes(
        [athlete for lines in lines_by_event.values() for athlete, _ in lines]
    )

    rows = []
    for matchup in matchups:
        for (athlete, prop_type), lines in lines_by_event.get(matchup["event_id"], {}).items():
            if athlete not in athletes:
                continue
            name, team_id = athletes[athlete]
            team = matchup["team_ids"].get(team_id)
            if team is None:
                from model.odds_data import _resolve_player_team

                team = _resolve_player_team(name, matchup["home_team"], matchup["away_team"])
            ordered = sorted(lines, key=_imbalance)
            rows.append({
                "game_id": matchup["game_id"],
                "player_name": name,
                "team": team,
                "prop_type": prop_type,
                **ordered[0],
                "bookmaker": BOOKMAKER,
                "commence_time": matchup["commence_time"],
                "home_team": matchup["home_team"],
                "away_team": matchup["away_team"],
                "alternates": sorted(ordered[1:], key=lambda alt: alt["line"]),
            })

    print(f"Found {len(rows)} ESPN player props ({BOOKMAKER}) across {len(matchups)} open games")
    return pd.DataFrame(rows, columns=PROP_COLUMNS), SOURCE_LABEL


# ===== Local season stats (no external API) =====

def _season_start():
    return f"{NBA_CURRENT_SEASON_YEAR}-10-01"


def _read_season_table(table, conn):
    return pd.read_sql_query(
        f"SELECT * FROM {table} WHERE game_date >= ?", conn, params=(_season_start(),)
    )


def _played_box_scores(conn):
    """Current-season box score rows with minutes > 0, one per (game, player)."""
    box = _read_season_table("player_game_stats", conn)
    box["min"] = box["min"].map(parse_minutes)
    box = box[box["min"] > 0]
    return box.drop_duplicates(subset=["game_id", "player_id"], keep="last")


def compute_local_team_stats(conn=None):
    """Current-season team stats from `game_results` and `player_game_stats`."""
    from model.balldontlie_data import calculate_team_stats_from_games  # pure; no API call

    own = conn is None
    conn = conn or get_connection()
    try:
        games = _read_season_table("game_results", conn)
        box = _played_box_scores(conn)
    finally:
        if own:
            conn.close()

    games = games.dropna(subset=["home_team", "away_team", "home_score", "away_score"])
    games = games.assign(
        game_date=games["game_date"].astype(str).str[:10],
        home_team=games["home_team"].map(normalize_team_abbrev),
        away_team=games["away_team"].map(normalize_team_abbrev),
    ).drop_duplicates(subset=["game_date", "home_team", "away_team"], keep="last")

    stats = calculate_team_stats_from_games(games)
    if stats.empty:
        return stats

    if not box.empty:
        per_game = box.assign(team_abbrev=box["team"].map(normalize_team_abbrev)).groupby(
            ["team_abbrev", "game_id"]
        )[["reb", "ast", "fg3m", "stl", "blk", "tov"]].sum()
        stats = stats.merge(
            per_game.groupby(level="team_abbrev").mean().reset_index(),
            on="team_abbrev", how="left",
        )

    stats["team_id"] = None
    stats["team_name"] = stats["team_abbrev"].map(ABBREV_TO_TEAM)
    stats["pace"] = 100.0
    stats["season"] = f"{NBA_CURRENT_SEASON_YEAR}-{str(NBA_CURRENT_SEASON_YEAR + 1)[-2:]}"
    return stats.sort_values("team_abbrev").reset_index(drop=True)


def compute_local_player_season_averages(conn=None):
    """
    Current-season per-game player averages from `player_game_stats`, using the
    `player_season_averages` column names. Games without minutes are excluded.
    """
    own = conn is None
    conn = conn or get_connection()
    try:
        box = _played_box_scores(conn)
    finally:
        if own:
            conn.close()

    columns = [
        "player_id", "player_name", "team_abbrev", "season", "games_played",
        "pts", "reb", "ast", "fg3m", "blk", "stl", "tov", "min",
    ]
    if box.empty:
        return pd.DataFrame(columns=columns)

    grouped = box.sort_values(["game_date", "game_id"]).groupby("player_id", sort=False)
    averages = grouped[["pts", "reb", "ast", "fg3m", "blk", "stl", "tov", "min"]].mean()
    latest = grouped[["player_name", "team"]].last().rename(columns={"team": "team_abbrev"})
    result = latest.join(averages).join(grouped.size().rename("games_played")).reset_index()
    result["team_abbrev"] = result["team_abbrev"].map(normalize_team_abbrev)
    result["season"] = NBA_CURRENT_SEASON_YEAR
    return result[columns]
