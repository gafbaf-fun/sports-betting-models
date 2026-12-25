"""
Live NFL player-prop client (ESPN DraftKings, free) with an optional
The Odds API multi-book feed, plus ESPN boxscore settlement parsing.

ESPN NFL prop quirks this module is built around (see
``data/nfl_cache/PROPS_SCHEMA_REPORT.md``):

* ESPN returns **no American odds** on NFL prop items today.  Main
  over/under lines are therefore priced at a conservative balanced-prop
  estimate (``DEFAULT_MAIN_PROP_ODDS`` = -115/-115, flagged with
  ``odds_estimated=True``).  Milestone ("160+") ladders and Anytime TD
  are asymmetric one-sided markets, so they are left **unpriced**
  (``over_price=None``, ``odds_estimated=True``) -- never fabricate a
  price for them.
* Every main O/U ``(athlete, type)`` pair is duplicated identically
  (the Over and Under rows with side/odds stripped).  We deduplicate
  on ``(espn_player_id, prop_type, line)``.
* Milestones are distinct ESPN ``type.id``\\ s whose target is the
  threshold itself (``"160+"``, ``value=160.0``).  ``"X+"`` hits iff
  ``actual >= X`` which is exactly ``actual > X - 0.5``, so the stored
  line is ``X - 0.5`` (``159.5``) with ``display_line="160+"``,
  ``is_alternate=True`` and ``over_only=True``.  This avoids every
  off-by-one and makes settlement a plain ``actual > line`` check.
* Anytime TD is binary: ``line=0.5``, ``display_line="Anytime TD"``,
  ``over_only=True``; it hits iff the player scored >= 1 non-passing TD.
* Team/D/ST prop entries have no ``athlete.$ref`` and are excluded.
* Athlete ``$ref``\\ s embed the ESPN id (``/athletes/{id}``), which is
  resolved against the local ``nfl_player_roster_map`` table with
  **zero HTTP calls**; ESPN is only contacted (cached) for ids missing
  from the roster map.

Boxscore settlement parses ``summary["boxscore"]["players"]`` by the
category ``keys`` (falling back to ``labels``), never by hardcoded
column index, so ESPN label reorderings cannot break grading.
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import json
import math
import os
import re
import sqlite3
import sys
import time
from urllib.parse import urlencode

import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

import config  # noqa: E402
from model.daily_card import has_tipped_off  # noqa: E402
from model.nfl.config import normalize_nfl_team_abbrev  # noqa: E402
from model.nfl.data_sync import normalize_nfl_player_name  # noqa: E402
from model.nfl.database import load_player_roster_map, save_prop_snapshots  # noqa: E402
from model.nfl.espn_odds import (  # noqa: E402
    _SKIP_STATUSES,
    _canonical_nfl_week,
    _event_status_name,
    _extract_week_info,
    _parse_competitors,
    _utc_iso,
    fetch_espn_nfl_event_details,
    fetch_espn_nfl_scoreboard,
)

try:  # requests is used by model.odds_data; fall back to urllib if absent.
    import requests as _requests
except Exception:  # pragma: no cover - requests is a hard dep elsewhere
    _requests = None

_SESSION = _requests.Session() if _requests is not None else None

# ──────────────────────────────────────────────────────────────────────────────
# Canonical constants & mappings
# ──────────────────────────────────────────────────────────────────────────────
NFL_PROP_TYPES = (
    "Passing Yards",
    "Rushing Yards",
    "Receiving Yards",
    "Receptions",
    "Anytime TD",
    "Passing TDs",
)

ESPN_CORE_NFL_BASE = "https://sports.core.api.espn.com/v2/sports/football/leagues/nfl"
ESPN_NFL_CORE_BASE = ESPN_CORE_NFL_BASE  # alias matching model.nfl.espn_odds naming
ESPN_NFL_BASE = "https://site.api.espn.com/apis/site/v2/sports/football/nfl"

BOOKMAKER = "DraftKings"
PROVIDER_ID = "100"
SOURCE_LABEL = "ESPN Free"
ODDS_API_SOURCE_LABEL = "The Odds API"

# Conservative balanced DraftKings NFL main-prop vig.  Used ONLY on
# balanced main O/U lines when ESPN omits odds.american, always paired
# with odds_estimated=True.  Never applied to milestones/Anytime TD.
DEFAULT_MAIN_PROP_ODDS = -115.0

REQUEST_TIMEOUT = 15
REQUEST_RETRIES = 3
PROP_PAGE_RETRIES = 1
MAX_WORKERS = 8
ATHLETE_CACHE_TTL = 6 * 60 * 60  # seconds, mirrors model.espn_odds (NBA)

ESPN_MAIN_PROP_TYPES = {
    "8": "Passing Yards",
    "12": "Rushing Yards",
    "13": "Receiving Yards",
    "14": "Receptions",
    "10": "Passing TDs",
    "31": "Anytime TD",
}

ESPN_MILESTONE_PROP_TYPES = {
    "194": "Passing Yards",
    "196": "Rushing Yards",
    "195": "Receiving Yards",
    "202": "Receptions",
    "198": "Passing TDs",
}

# type.name fallbacks (ESPN sometimes reshuffles ids; names are stable).
ESPN_MAIN_PROP_TYPE_NAMES = {
    "Total Passing Yards (incl. overtime)": "Passing Yards",
    "Total Passing Yards": "Passing Yards",
    "Passing Yards": "Passing Yards",
    "Total Rushing Yards (incl. overtime)": "Rushing Yards",
    "Total Rushing Yards": "Rushing Yards",
    "Rushing Yards": "Rushing Yards",
    "Total Receiving Yards (incl. overtime)": "Receiving Yards",
    "Total Receiving Yards": "Receiving Yards",
    "Receiving Yards": "Receiving Yards",
    "Total Receptions (incl. overtime)": "Receptions",
    "Total Receptions": "Receptions",
    "Receptions": "Receptions",
    "Total Passing Touchdowns (incl. overtime)": "Passing TDs",
    "Total Passing Touchdowns": "Passing TDs",
    "Passing Touchdowns": "Passing TDs",
    "Passing TDs": "Passing TDs",
    "Anytime Touchdown Scorer": "Anytime TD",
    "Anytime TD": "Anytime TD",
}

ESPN_MILESTONE_PROP_TYPE_NAMES = {
    "Passing Yards Milestones": "Passing Yards",
    "Rushing Yards Milestones": "Rushing Yards",
    "Receiving Yards Milestones": "Receiving Yards",
    "Receptions Milestones": "Receptions",
    "Passing Touchdown Milestones": "Passing TDs",
    "Passing TDs Milestones": "Passing TDs",
}

NFL_PROP_COLUMNS = [
    "game_id", "espn_event_id", "season", "week", "commence_time", "status",
    "home_team", "away_team", "player_id", "espn_player_id", "player_name",
    "position", "team", "opponent", "bookmaker", "prop_type", "is_alternate",
    "over_only", "line", "display_line", "open_line", "over_price",
    "under_price", "odds_estimated", "last_updated",
]

# The Odds API v4 (americanfootball_nfl) player-prop markets.
ODDS_API_MARKET_MAP = {
    "player_pass_yds": "Passing Yards",
    "player_pass_yds_alternate": "Passing Yards",
    "player_rush_yds": "Rushing Yards",
    "player_rush_yds_alternate": "Rushing Yards",
    "player_reception_yds": "Receiving Yards",
    "player_reception_yds_alternate": "Receiving Yards",
    "player_receptions": "Receptions",
    "player_receptions_alternate": "Receptions",
    "player_anytime_td": "Anytime TD",
    "player_pass_tds": "Passing TDs",
    "player_pass_tds_alternate": "Passing TDs",
}
ODDS_API_MAIN_MARKETS = [
    "player_pass_yds", "player_rush_yds", "player_reception_yds",
    "player_receptions", "player_anytime_td", "player_pass_tds",
]
ODDS_API_ALTERNATE_MARKETS = [
    "player_pass_yds_alternate", "player_rush_yds_alternate",
    "player_reception_yds_alternate", "player_receptions_alternate",
]
# Spec market list (no player_pass_tds_alternate on the default request).
DEFAULT_ODDS_API_MARKETS = ODDS_API_MAIN_MARKETS + ODDS_API_ALTERNATE_MARKETS

ODDS_API_KEY = getattr(config, "ODDS_API_KEY", None)
ODDS_SOURCE = getattr(config, "ODDS_SOURCE", "espn")

_PLACEHOLDER_KEYS = {
    "", "your_odds_api_key_here", "your_api_key_here", "odds-api-key", "xxx", "none",
}

_ATHLETE_ID_RE = re.compile(r"/athletes/(\d+)")
_TEAM_ID_RE = re.compile(r"/teams/(\d+)")

# {athlete ref URL: (payload dict, fetched_at)}; successes only.
_ATHLETE_CACHE = {}

_LIVE_STATUS_TOKENS = (
    "IN_PROGRESS", "INPROGRESS", "HALFTIME", "HALF_TIME", "FINAL", "FULL_TIME",
    "FULLTIME", "END_PERIOD", "END_OF_PERIOD", "POSTPONED", "CANCELED",
    "CANCELLED", "SUSPENDED", "FORFEIT", "LIVE",
)
_PREGAME_STATUS_OK = {
    "", "NONE", "NAN", "PRE", "PREGAME", "STATUS_PRE", "SCHEDULED",
    "STATUS_SCHEDULED", "PRE_GAME", "STATUS_PREGAME",
}

_CANONICAL_GAME_ID_RE = re.compile(r"^\d{4}_\d{2}_[A-Z]{2,3}_[A-Z]{2,3}$")


def _to_espn_week_and_season_type(season, week, season_type):
    """
    Translate a canonical nflverse postseason week to ESPN numbering.

    When ``season_type`` is given the pair is returned unchanged.  Otherwise
    a canonical postseason week (2021+: 19/20/21/22, <=2020: 18/19/20/21)
    maps to ESPN ``(1/2/3/5, 3)`` so scoreboard calls never miss the slate;
    regular-season weeks pass through with ``season_type`` unchanged.
    """
    if season_type is not None or season is None or week is None:
        return week, season_type
    try:
        season_int = int(season)
        week_int = int(week)
    except (TypeError, ValueError):
        return week, season_type
    if season_int >= 2021 and week_int in (19, 20, 21, 22):
        return {19: 1, 20: 2, 21: 3, 22: 5}[week_int], 3
    if season_int <= 2020 and week_int in (18, 19, 20, 21):
        return {18: 1, 19: 2, 20: 3, 21: 5}[week_int], 3
    return week, season_type


def _parse_commence_dt(value):
    """Parse an ISO commence_time into an aware datetime, or None."""
    text = _clean_text(value)
    if not text:
        return None
    try:
        parsed = datetime.fromisoformat(text.replace("Z", "+00:00"))
    except ValueError:
        return None
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=timezone.utc)
    return parsed


# ──────────────────────────────────────────────────────────────────────────────
# Small parsing helpers
# ──────────────────────────────────────────────────────────────────────────────
def _is_missing(value):
    if value is None:
        return True
    try:
        if value is pd.NaT or value is pd.NA:
            return True
    except Exception:
        pass
    try:
        return bool(pd.isna(value))
    except (TypeError, ValueError):
        return False


def _clean_text(value):
    if _is_missing(value):
        return None
    text = str(value).strip()
    return text or None


def _parse_american(value):
    """Parse '+165' / '-198' / 'EVEN' into a float price, or None."""
    if value is None or isinstance(value, dict):
        return _extract_price_value(value) if isinstance(value, dict) else None
    text = str(value).strip().upper()
    if text in ("EVEN", "EV"):
        return 100.0
    try:
        price = float(text)
    except (ValueError, OverflowError):
        return None
    if not math.isfinite(price) or abs(price) < 100:
        return None
    return float(price)


def _extract_price_value(obj):
    """Pull a numeric American price out of scalar/dict side payloads."""
    if obj is None:
        return None
    if isinstance(obj, dict):
        for key in ("value", "odds", "american", "price"):
            if key in obj and obj[key] is not None:
                nested = obj[key]
                if isinstance(nested, dict):
                    parsed = _extract_price_value(nested)
                else:
                    parsed = _parse_american(nested)
                if parsed is not None:
                    return parsed
        return None
    return _parse_american(obj)


def _parse_float(value):
    if _is_missing(value):
        return None
    try:
        number = float(str(value).replace(",", "").replace("+", "").strip().rstrip("+"))
    except (ValueError, TypeError):
        return None
    return number if math.isfinite(number) else None


def _parse_int(value):
    number = _parse_float(value)
    return int(number) if number is not None else None


def _american_to_implied(price):
    if price is None:
        return None
    try:
        price = float(price)
    except (TypeError, ValueError):
        return None
    if abs(price) < 100:
        return None
    return -price / (-price + 100.0) if price < 0 else 100.0 / (price + 100.0)


def _order_over_under(first, second, milestone=None):
    """
    ESPN does not label the two sides of a prop; the first is normally the Over.
    `milestone` is the price of "line + 0.5 or more", which is the same wager as
    the Over, so swap when the second price is the closer match.
    (Mirrors model.espn_odds._order_over_under for NBA props.)
    """
    if milestone is not None and first is not None and second is not None:
        target = _american_to_implied(milestone)
        first_prob = _american_to_implied(first)
        second_prob = _american_to_implied(second)
        if target is not None and first_prob is not None and second_prob is not None:
            if abs(second_prob - target) < abs(first_prob - target):
                return second, first
    return first, second


def _format_line_value(value):
    number = float(value)
    return str(number)


# ──────────────────────────────────────────────────────────────────────────────
# HTTP helpers (urllib, mirroring model.nfl.espn_odds)
# ──────────────────────────────────────────────────────────────────────────────
def _fetch_json(url, timeout=REQUEST_TIMEOUT, retries=REQUEST_RETRIES):
    """Bounded retry/backoff JSON fetcher with User-Agent."""
    import urllib.error
    import urllib.request
    import json as _json

    headers = {"User-Agent": "bettingapp/1.0 (+nfl-espn-props)"}
    last_exc = None
    for attempt in range(retries + 1):
        try:
            req = urllib.request.Request(url, headers=headers)
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                return _json.load(resp)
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


def _try_get_json(url, timeout=None, retries=None):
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


def _fetch_many(urls, timeout=None, retries=None):
    """Fetch URLs concurrently; results line up with `urls` (None on failure)."""
    urls = list(urls)
    if not urls:
        return []

    def fetch(url):
        return _try_get_json(url, timeout=timeout, retries=retries)

    with ThreadPoolExecutor(max_workers=min(MAX_WORKERS, len(urls))) as executor:
        return list(executor.map(fetch, urls))


def _is_not_found(exc):
    """True when an ESPN request failed with HTTP 404 (props not posted yet)."""
    if getattr(exc, "code", None) == 404:
        return True
    response = getattr(exc, "response", None)
    if response is not None and getattr(response, "status_code", None) == 404:
        return True
    return "404" in str(exc)


def _fetch_first_prop_pages(urls):
    """First prop pages, one attempt each: 404 means 'not posted yet'."""
    urls = list(urls)
    if not urls:
        return []

    def fetch(url):
        try:
            return _fetch_json(url, timeout=REQUEST_TIMEOUT, retries=PROP_PAGE_RETRIES)
        except Exception as exc:
            if _is_not_found(exc):
                return {"pageCount": 0, "items": []}
            print(f"  Warning: {exc}")
            return None

    with ThreadPoolExecutor(max_workers=min(MAX_WORKERS, len(urls))) as executor:
        return list(executor.map(fetch, urls))


def _fetch_prop_items(event_ids):
    """Return {event_id: [prop items in ESPN page order]} for NFL events."""
    def url_for(event_id, page):
        return (
            f"{ESPN_CORE_NFL_BASE}/events/{event_id}/competitions/{event_id}"
            f"/odds/{PROVIDER_ID}/propBets?limit=250&page={page}"
        )

    event_ids = _normalize_event_ids(event_ids)
    if not event_ids:
        return {}

    first_pages = dict(zip(
        event_ids,
        _fetch_first_prop_pages([url_for(e, 1) for e in event_ids]),
    ))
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
        failed_pages = [
            page for (eid, page) in later
            if eid == event_id and later_pages.get((eid, page)) is None
        ]
        if failed_pages:
            print(
                f"  Warning: dropping event {event_id}: "
                f"failed later prop page(s) {failed_pages}",
                file=sys.stderr,
            )
            items[event_id] = []
            continue
        collected = list((payload or {}).get("items") or [])
        for key in later:
            if key[0] == event_id:
                collected.extend((later_pages[key] or {}).get("items") or [])
        items[event_id] = collected
    return items


# ──────────────────────────────────────────────────────────────────────────────
# Roster resolution (zero-HTTP via nfl_player_roster_map)
# ──────────────────────────────────────────────────────────────────────────────
def _default_db_path(db_path=None):
    if db_path:
        return db_path
    path = getattr(config, "NFL_DATABASE_PATH", None)
    if path:
        return path
    try:
        from model.nfl.database import _resolve_path
        return _resolve_path(None)
    except Exception:
        return db_path


def _load_roster_records(db_path=None):
    """
    Load ``nfl_player_roster_map`` rows as dicts (strictly read-only).

    When the resolved path exists on disk it is opened ONLY via a
    ``mode=ro`` SQLite URI and ``[]`` is returned on any error -- this
    loader must never fall through to ``load_player_roster_map``, which
    invokes ``create_tables`` / WAL pragmas and would write to the
    production DB during a read-only smoke run.  A non-existent path
    (other than ``:memory:``) simply yields ``[]``.  Only ``:memory:``
    DBs (which cannot be opened read-only from disk) use the regular
    loader.
    """
    path = _default_db_path(db_path)
    if path and path != ":memory:":
        if not os.path.exists(path):
            return []
        try:
            conn = sqlite3.connect(f"file:{path}?mode=ro", uri=True)
            try:
                exists = conn.execute(
                    "SELECT 1 FROM sqlite_master WHERE type='table' "
                    "AND name='nfl_player_roster_map'"
                ).fetchone()
                if not exists:
                    return []
                conn.row_factory = sqlite3.Row
                return [dict(r) for r in conn.execute("SELECT * FROM nfl_player_roster_map")]
            finally:
                conn.close()
        except Exception:
            return []
    try:
        frame = load_player_roster_map(db_path=db_path)
    except Exception:
        return []
    if frame is None or (isinstance(frame, pd.DataFrame) and frame.empty):
        return []
    return frame.to_dict(orient="records")


def _normalize_roster_records(roster_map):
    """Accept a DataFrame, list of dicts, {espn_id: record(s)}, or one record."""
    if roster_map is None:
        return []
    if isinstance(roster_map, pd.DataFrame):
        return roster_map.to_dict(orient="records") if not roster_map.empty else []
    if isinstance(roster_map, dict):
        if "espn_id" in roster_map or "gsis_id" in roster_map or "full_name" in roster_map:
            return [dict(roster_map)]
        records = []
        for key, value in roster_map.items():
            if isinstance(value, (list, tuple)):
                for rec in value:
                    if isinstance(rec, dict):
                        rec = dict(rec)
                        rec.setdefault("espn_id", key)
                        records.append(rec)
            elif isinstance(value, dict):
                rec = dict(value)
                rec.setdefault("espn_id", key)
                records.append(rec)
        return records
    if isinstance(roster_map, (list, tuple)):
        return [dict(r) for r in roster_map if isinstance(r, dict)]
    return []


def _index_roster_records(records):
    """Build {espn_id: [records season-desc]} and {norm_name: [records]} indexes."""
    by_espn = {}
    by_norm = {}
    for rec in records or []:
        if not isinstance(rec, dict):
            continue
        rec = dict(rec)
        espn_id = _clean_text(rec.get("espn_id") or rec.get("espn_player_id"))
        rec["espn_id"] = espn_id
        full_name = _clean_text(rec.get("full_name") or rec.get("player_name") or rec.get("displayName"))
        rec["full_name"] = full_name
        norm = _clean_text(rec.get("norm_name")) or normalize_nfl_player_name(full_name)
        rec["norm_name"] = norm
        if espn_id:
            by_espn.setdefault(espn_id, []).append(rec)
        if norm:
            by_norm.setdefault(norm, []).append(rec)

    def season_key(rec):
        season = _parse_int(rec.get("season"))
        return season if season is not None else -1

    for mapping in (by_espn, by_norm):
        for values in mapping.values():
            values.sort(key=season_key, reverse=True)
    return {"by_espn": by_espn, "by_norm": by_norm}


def _pick_roster_candidate(candidates, home_team=None, away_team=None):
    """Most recent season first; prefer a row whose team is in this game."""
    if not candidates:
        return None
    teams = {
        t for t in (normalize_nfl_team_abbrev(home_team), normalize_nfl_team_abbrev(away_team)) if t
    }
    if teams:
        for rec in candidates:  # already season-desc
            if normalize_nfl_team_abbrev(rec.get("team")) in teams:
                return rec
    return candidates[0]


def _resolved_from_roster(rec, athlete_ref=None):
    espn_id = _clean_text(rec.get("espn_id") or rec.get("espn_player_id"))
    gsis_id = _clean_text(rec.get("gsis_id") or rec.get("player_id"))
    name = _clean_text(rec.get("full_name") or rec.get("player_name") or rec.get("displayName"))
    team = normalize_nfl_team_abbrev(rec.get("team")) or _clean_text(rec.get("team"))
    position = _clean_text(rec.get("position"))
    return {
        "player_id": gsis_id,
        "gsis_id": gsis_id,
        "espn_player_id": espn_id,
        "espn_id": espn_id,
        "player_name": name,
        "full_name": name,
        "position": position,
        "team": team,
        "espn_team_id": None,
        "athlete_ref": athlete_ref,
    }


def _resolved_from_athlete_payload(payload, athlete_ref, espn_id):
    payload = payload or {}
    name = _clean_text(
        payload.get("displayName") or payload.get("fullName") or payload.get("name")
    )
    position_raw = payload.get("position")
    if isinstance(position_raw, dict):
        position = _clean_text(position_raw.get("abbreviation") or position_raw.get("name"))
    else:
        position = _clean_text(position_raw)
    team_raw = payload.get("team") or {}
    team = None
    espn_team_id = None
    if isinstance(team_raw, dict):
        team = normalize_nfl_team_abbrev(
            team_raw.get("abbreviation") or team_raw.get("displayName")
        )
        if team_raw.get("id"):
            espn_team_id = str(team_raw.get("id"))
        else:
            ref = team_raw.get("$ref") or ""
            match = _TEAM_ID_RE.search(ref)
            espn_team_id = match.group(1) if match else None
    return {
        "player_id": None,
        "gsis_id": None,
        "espn_player_id": espn_id,
        "espn_id": espn_id,
        "player_name": name,
        "full_name": name,
        "position": position,
        "team": team,
        "espn_team_id": espn_team_id,
        "athlete_ref": athlete_ref,
    }


def _cached_athlete_payload(url):
    entry = _ATHLETE_CACHE.get(url)
    if not entry:
        return None
    payload, fetched_at = entry
    if time.time() - fetched_at > ATHLETE_CACHE_TTL:
        _ATHLETE_CACHE.pop(url, None)
        return None
    return payload


def _athlete_refs_from_input(athlete_refs):
    """Normalize flexible input (urls, items, mapping, single string) to refs."""
    refs = []
    if athlete_refs is None:
        return refs
    if isinstance(athlete_refs, str):
        return [athlete_refs]
    if isinstance(athlete_refs, dict):
        # {espn_id/url: ref} mapping, or a single prop item.
        if "athlete" in athlete_refs:
            ref = (athlete_refs.get("athlete") or {}).get("$ref")
            return [ref] if ref else []
        values = list(athlete_refs.values())
        athlete_refs = values or list(athlete_refs.keys())
    for entry in athlete_refs or []:
        if entry is None:
            continue
        if isinstance(entry, dict):
            ref = (entry.get("athlete") or {}).get("$ref") if isinstance(entry.get("athlete"), dict) else entry.get("$ref") or entry.get("athlete_ref") or entry.get("ref")
            if ref:
                refs.append(str(ref))
        else:
            refs.append(str(entry))
    seen = set()
    unique = []
    for ref in refs:
        if ref not in seen:
            seen.add(ref)
            unique.append(ref)
    return unique


def resolve_espn_athletes(athlete_refs=None, db_path=None, roster_map=None,
                          home_team=None, away_team=None, teams=None, **kwargs):
    """
    Resolve ESPN athlete ``$ref``\\ s to player records keyed by espn_id.

    Zero HTTP when the espn_id (regex ``/athletes/(\\d+)``) is present in
    ``nfl_player_roster_map`` (most recent season first, preferring a row
    whose team matches ``home_team``/``away_team`` when given).  Only ids
    missing from the roster map are fetched from ESPN, behind a TTL cache.

    Returns ``{espn_id: {"player_id", "gsis_id", "espn_player_id",
    "espn_id", "player_name", "full_name", "position", "team",
    "espn_team_id", "athlete_ref"}}``.
    """
    if athlete_refs is None:
        athlete_refs = (
            kwargs.get("athlete_urls") or kwargs.get("refs")
            or kwargs.get("items") or kwargs.get("urls")
        )
    if teams and home_team is None and away_team is None:
        teams = list(teams)
        if len(teams) >= 2:
            away_team, home_team = teams[0], teams[1]
        elif teams:
            home_team = teams[0]
    home_team = home_team or kwargs.get("home") or None
    away_team = away_team or kwargs.get("away") or None

    refs = _athlete_refs_from_input(athlete_refs)
    if not refs:
        return {}

    if roster_map is None:
        roster_map = _load_roster_records(db_path)
    index = _index_roster_records(_normalize_roster_records(roster_map))
    by_espn = index["by_espn"]

    resolved = {}
    for ref in refs:
        match = _ATHLETE_ID_RE.search(ref)
        if not match:
            continue
        espn_id = match.group(1)
        if espn_id in resolved:
            continue
        candidate = _pick_roster_candidate(by_espn.get(espn_id), home_team, away_team)
        if candidate is not None:
            resolved[espn_id] = _resolved_from_roster(candidate, ref)
            continue
        # HTTP fallback (cached successes only), ONLY for unknown ids.
        url = ref.replace("http://", "https://", 1)
        payload = _cached_athlete_payload(url)
        if payload is None:
            payload = _try_get_json(url)
            if payload:
                _ATHLETE_CACHE[url] = (payload, time.time())
        resolved[espn_id] = _resolved_from_athlete_payload(payload or {}, ref, espn_id)
    return resolved


def _normalize_resolved_map(resolved):
    """Coerce a caller-supplied resolved mapping into resolver output shape."""
    if not resolved:
        return {}
    out = {}
    for key, value in dict(resolved).items():
        if isinstance(value, (list, tuple)):
            # NBA-style (name, team_id) tuples.
            name = value[0] if len(value) > 0 else None
            team_id = value[1] if len(value) > 1 else None
            espn_id = _clean_text(key)
            out[str(key)] = {
                "player_id": None, "gsis_id": None,
                "espn_player_id": espn_id, "espn_id": espn_id,
                "player_name": _clean_text(name), "full_name": _clean_text(name),
                "position": None, "team": None,
                "espn_team_id": str(team_id) if team_id else None,
                "athlete_ref": None,
            }
            continue
        if not isinstance(value, dict):
            continue
        key_match = _ATHLETE_ID_RE.search(str(key))
        key_espn_id = key_match.group(1) if key_match else _clean_text(key)
        rec = {
            "player_id": _clean_text(value.get("player_id") or value.get("gsis_id")),
            "gsis_id": _clean_text(value.get("gsis_id") or value.get("player_id")),
            "espn_player_id": _clean_text(value.get("espn_player_id") or value.get("espn_id") or key_espn_id),
            "espn_id": _clean_text(value.get("espn_id") or value.get("espn_player_id") or key_espn_id),
            "player_name": _clean_text(value.get("player_name") or value.get("full_name") or value.get("displayName") or value.get("name")),
            "full_name": _clean_text(value.get("full_name") or value.get("player_name") or value.get("displayName") or value.get("name")),
            "position": _clean_text(value.get("position")),
            "team": normalize_nfl_team_abbrev(value.get("team")) or _clean_text(value.get("team")),
            "espn_team_id": _clean_text(value.get("espn_team_id")),
            "athlete_ref": value.get("athlete_ref"),
        }
        out[str(rec["espn_id"] or key)] = rec
        # Also index by the mapping key (may be an athlete URL).
        if str(key) != str(rec["espn_id"]):
            out[str(key)] = rec
    return out


def _resolve_player_by_name(player_name, home_team=None, away_team=None, roster_index=None):
    if not player_name or not roster_index:
        return None
    candidates = roster_index.get("by_norm", {}).get(normalize_nfl_player_name(player_name))
    candidate = _pick_roster_candidate(candidates, home_team, away_team)
    return _resolved_from_roster(candidate) if candidate else None


# ──────────────────────────────────────────────────────────────────────────────
# ESPN prop item parsing (honest odds)
# ──────────────────────────────────────────────────────────────────────────────
def _classify_prop_type(type_id, type_name):
    """Return (canonical_prop_type, kind) where kind is main/milestone/None."""
    type_id = str(type_id) if type_id is not None else None
    if type_id in ESPN_MAIN_PROP_TYPES:
        return ESPN_MAIN_PROP_TYPES[type_id], "main"
    if type_id in ESPN_MILESTONE_PROP_TYPES:
        return ESPN_MILESTONE_PROP_TYPES[type_id], "milestone"
    if type_name in ESPN_MAIN_PROP_TYPE_NAMES:
        return ESPN_MAIN_PROP_TYPE_NAMES[type_name], "main"
    if type_name in ESPN_MILESTONE_PROP_TYPE_NAMES:
        return ESPN_MILESTONE_PROP_TYPE_NAMES[type_name], "milestone"
    return None, None


def _item_direct_prices(item):
    """Extract any explicit over/under/yes/no prices plus the single american."""
    prices = {
        "over": None, "under": None, "yes": None, "no": None, "american": None,
    }
    current = item.get("current") or {}
    for side in ("over", "under", "yes", "no"):
        if side in current:
            prices[side] = _extract_price_value(current.get(side))
    odds = item.get("odds") or {}
    if isinstance(odds, dict):
        if "american" in odds:
            prices["american"] = _extract_price_value(odds.get("american"))
        for side in ("over", "under", "yes", "no"):
            if side in odds and prices[side] is None:
                prices[side] = _extract_price_value(odds.get(side))
    return prices


def _target_block(block):
    if not isinstance(block, dict):
        return {}
    target = block.get("target")
    return target if isinstance(target, dict) else {}


def _item_last_timestamp(item):
    return _clean_text(item.get("lastUpdated") or item.get("last_updated")) or ""


def _milestone_display(raw_value):
    value = float(raw_value)
    if abs(value - round(value)) < 1e-9:
        return f"{int(value)}+"
    return f"{value:g}+"


def _parse_espn_event_props(items, event_info=None, resolved_athletes=None,
                            roster_map=None, db_path=None, include_alternates=True,
                            **kwargs):
    """
    Parse raw ESPN ``propBets`` items for one event into NFL_PROP_COLUMNS rows.

    Main O/U items are deduplicated on ``(espn_player_id, prop_type, line)``
    (ESPN sends each pair twice).  Milestones ("X+") are stored at
    ``line = X - 0.5`` with ``display_line="X+"``.  When ESPN omits
    American odds, balanced main lines get ``DEFAULT_MAIN_PROP_ODDS``
    (-115/-115, ``odds_estimated=True``) while milestones/Anytime TD
    stay unpriced (``None``, ``odds_estimated=True``) -- prices are
    never fabricated on asymmetric ladders.  When real
    ``odds.american`` values exist they are paired with the milestone
    cross-check ordering of ``model.espn_odds._order_over_under`` and
    ``odds_estimated=False``.
    """
    event_info = dict(event_info or kwargs.get("matchup") or kwargs.get("event") or {})
    # Tolerate event fields passed as flat kwargs (game_id=..., season=...).
    for _field in ("game_id", "espn_event_id", "event_id", "season", "week",
                   "commence_time", "status", "home_team", "away_team", "team_ids"):
        if _field not in event_info and kwargs.get(_field) is not None:
            event_info[_field] = kwargs[_field]
    items = list(items or [])
    home_team = normalize_nfl_team_abbrev(event_info.get("home_team"))
    away_team = normalize_nfl_team_abbrev(event_info.get("away_team"))
    team_ids = {
        str(k): normalize_nfl_team_abbrev(v)
        for k, v in (event_info.get("team_ids") or {}).items()
    }

    if resolved_athletes is None:
        refs = []
        for item in items:
            if isinstance(item, dict):
                ref = (item.get("athlete") or {}).get("$ref") if isinstance(item.get("athlete"), dict) else None
                if ref:
                    refs.append(ref)
        resolved_map = resolve_espn_athletes(
            refs, db_path=db_path, roster_map=roster_map,
            home_team=home_team, away_team=away_team,
        )
    else:
        resolved_map = _normalize_resolved_map(resolved_athletes)

    # First pass: milestone prices (for main O/U side ordering) keyed by
    # (espn_id, prop_type, raw milestone target value).
    milestone_prices = {}

    groups = {}
    group_order = []

    for item in items:
        if not isinstance(item, dict):
            continue
        athlete = item.get("athlete")
        if not isinstance(athlete, dict):
            continue  # team/D/ST entries have no athlete.$ref
        athlete_ref = athlete.get("$ref")
        if not athlete_ref:
            continue
        match = _ATHLETE_ID_RE.search(str(athlete_ref))
        if not match:
            continue
        espn_id = match.group(1)

        type_info = item.get("type") or {}
        type_id = type_info.get("id")
        type_name = type_info.get("name")
        prop_type, kind = _classify_prop_type(type_id, type_name)
        if prop_type is None:
            continue

        prices = _item_direct_prices(item)
        current_target = _target_block(item.get("current") or {})
        open_target = _target_block(item.get("open") or {})
        timestamp = _item_last_timestamp(item)

        # Record milestone prices BEFORE the include_alternates skip so main
        # O/U side ordering still benefits from the milestone cross-check
        # when milestone rows themselves are excluded.
        if kind == "milestone":
            _ms_raw = _parse_float(current_target.get("value"))
            if _ms_raw is None:
                _ms_raw = _parse_float(str(current_target.get("displayValue") or "").rstrip("+"))
            if _ms_raw is not None:
                _ms_price = prices["yes"] or prices["over"] or prices["american"]
                if _ms_price is not None:
                    milestone_prices[(espn_id, prop_type, float(_ms_raw))] = _ms_price
            if not include_alternates:
                continue

        if kind == "milestone":
            raw_value = _parse_float(current_target.get("value"))
            if raw_value is None:
                raw_value = _parse_float(str(current_target.get("displayValue") or "").rstrip("+"))
            if raw_value is None:
                continue
            milestone_price = prices["yes"] or prices["over"] or prices["american"]
            if milestone_price is not None:
                milestone_prices[(espn_id, prop_type, float(raw_value))] = milestone_price
            line = float(raw_value) - 0.5
            display_line = _milestone_display(raw_value)
            # ESPN sends the main ladder anchor as open.target on every rung,
            # not the rung's opening threshold -- never record it as open_line.
            open_line = None
            key = (kind, espn_id, prop_type, line)
        elif prop_type == "Anytime TD":
            line = 0.5
            display_line = "Anytime TD"
            open_raw = _parse_float(open_target.get("value"))
            open_line = 0.5 if open_raw is not None else None
            key = (kind, espn_id, prop_type, line)
        else:  # main O/U
            raw_value = _parse_float(current_target.get("value"))
            if raw_value is None:
                continue
            line = float(raw_value)
            display_raw = current_target.get("displayValue")
            display_line = str(display_raw) if display_raw not in (None, "") else _format_line_value(line)
            open_raw = _parse_float(open_target.get("value"))
            open_line = float(open_raw) if open_raw is not None else None
            key = (kind, espn_id, prop_type, line)

        group = groups.get(key)
        if group is None:
            group = {
                "key": key,
                "espn_id": espn_id,
                "prop_type": prop_type,
                "kind": kind,
                "line": line,
                "american_prices": [],
                "_american_seen": set(),
                "direct_over": None,
                "direct_under": None,
                "yes_price": None,
                "no_price": None,
                "latest_timestamp": "",
                "open_line": open_line,
                "display_line": display_line,
                "team_ref_id": None,
            }
            groups[key] = group
            group_order.append(key)

        if prices["american"] is not None:
            # Byte-identical doubled items (same object/dict payload carrying
            # a single american price) count as ONE priced side, not two.
            # Distinct items -- even at the same price -- are preserved so
            # two-sided pairing still works when both sides are e.g. -110.
            try:
                _fingerprint = json.dumps(item, sort_keys=True, default=str)
            except Exception:
                _fingerprint = f"obj:{id(item)}"
            _seen_key = (prices["american"], _fingerprint, id(item))
            _seen_key_noid = (prices["american"], _fingerprint)
            if _seen_key not in group["_american_seen"] and _seen_key_noid not in group["_american_seen"]:
                group["_american_seen"].add(_seen_key)
                group["_american_seen"].add(_seen_key_noid)
                group["american_prices"].append(prices["american"])
        if prices["over"] is not None and group["direct_over"] is None:
            group["direct_over"] = prices["over"]
        if prices["under"] is not None and group["direct_under"] is None:
            group["direct_under"] = prices["under"]
        if prices["yes"] is not None and group["yes_price"] is None:
            group["yes_price"] = prices["yes"]
        if prices["no"] is not None and group["no_price"] is None:
            group["no_price"] = prices["no"]

        team_ref = ((item.get("team") or {}).get("$ref") or "") if isinstance(item.get("team"), dict) else ""
        team_match = _TEAM_ID_RE.search(team_ref)
        if team_match and group["team_ref_id"] is None:
            group["team_ref_id"] = team_match.group(1)

        if timestamp >= group["latest_timestamp"]:
            group["latest_timestamp"] = timestamp
            group["open_line"] = open_line
            group["display_line"] = display_line

    rows = []
    for key in group_order:
        group = groups[key]
        espn_id = group["espn_id"]
        prop_type = group["prop_type"]
        kind = group["kind"]
        line = group["line"]
        resolved = resolved_map.get(espn_id) or {}

        player_id = resolved.get("player_id") or resolved.get("gsis_id")
        player_name = resolved.get("player_name") or resolved.get("full_name")
        position = resolved.get("position")

        team = normalize_nfl_team_abbrev(resolved.get("team"))
        if (team is None or team not in (home_team, away_team)) and resolved.get("espn_team_id"):
            mapped = team_ids.get(str(resolved.get("espn_team_id")))
            if mapped:
                team = mapped
        if (team is None or team not in (home_team, away_team)) and group.get("team_ref_id"):
            mapped = team_ids.get(str(group.get("team_ref_id")))
            if mapped:
                team = mapped
        opponent = None
        if team and home_team and away_team:
            if team == home_team:
                opponent = away_team
            elif team == away_team:
                opponent = home_team

        if kind == "main" and prop_type != "Anytime TD":
            is_alternate = False
            over_only = False
            if group["direct_over"] is not None or group["direct_under"] is not None:
                over_price = group["direct_over"]
                under_price = group["direct_under"]
                odds_estimated = False
            elif len(group["american_prices"]) >= 2:
                unique_prices = []
                for price in group["american_prices"]:
                    if price not in unique_prices:
                        unique_prices.append(price)
                # Exact duplicate items are removed upstream, so two prices
                # here come from two distinct items: equal prices are a real
                # two-sided market (e.g. -110/-110), not a single quote.
                if len(unique_prices) >= 2:
                    first, second = unique_prices[0], unique_prices[1]
                else:
                    first = second = unique_prices[0]
                milestone = None
                if abs(line % 1 - 0.5) < 1e-9:
                    milestone = milestone_prices.get((espn_id, prop_type, line + 0.5))
                over_price, under_price = _order_over_under(first, second, milestone)
                odds_estimated = False
            elif len(group["american_prices"]) == 1:
                # A single unlabeled price cannot be assigned to a side
                # safely (it may be the under, or half of a failed page),
                # so treat the line as unpriced/estimated, never a real
                # quote on either side.
                over_price = DEFAULT_MAIN_PROP_ODDS
                under_price = DEFAULT_MAIN_PROP_ODDS
                odds_estimated = True
            else:
                over_price = DEFAULT_MAIN_PROP_ODDS
                under_price = DEFAULT_MAIN_PROP_ODDS
                odds_estimated = True
        elif kind == "milestone":
            is_alternate = True
            over_only = True
            over_price = (
                group["yes_price"] or group["direct_over"]
                or (group["american_prices"][0] if group["american_prices"] else None)
            )
            under_price = group["no_price"] or group["direct_under"]
            if over_price is None and under_price is None:
                odds_estimated = True  # never fabricate a milestone price
            else:
                odds_estimated = False
        else:  # Anytime TD (binary)
            is_alternate = False
            over_only = True
            over_price = (
                group["yes_price"] or group["direct_over"]
                or (group["american_prices"][0] if group["american_prices"] else None)
            )
            under_price = group["no_price"] or group["direct_under"]
            if over_price is None and under_price is None:
                odds_estimated = True  # never fabricate an Anytime TD price
            else:
                odds_estimated = False

        # ESPN NFL propBets are DraftKings (provider 100) only.
        provider = BOOKMAKER

        rows.append({
            "game_id": event_info.get("game_id") or f"espn_nfl_{event_info.get('espn_event_id') or event_info.get('event_id') or ''}",
            "espn_event_id": (
                str(event_info.get("espn_event_id") or event_info.get("event_id") or event_info.get("id"))
                if (event_info.get("espn_event_id") or event_info.get("event_id") or event_info.get("id")) else None
            ),
            "season": _parse_int(event_info.get("season")),
            "week": _parse_int(event_info.get("week")),
            "commence_time": event_info.get("commence_time") or event_info.get("date"),
            "status": event_info.get("status"),
            "home_team": home_team or _clean_text(event_info.get("home_team")),
            "away_team": away_team or _clean_text(event_info.get("away_team")),
            "player_id": player_id,
            "espn_player_id": espn_id,
            "player_name": player_name,
            "position": position,
            "team": team,
            "opponent": opponent,
            "bookmaker": provider,
            "prop_type": prop_type,
            "is_alternate": bool(is_alternate),
            "over_only": bool(over_only),
            "line": float(line),
            "display_line": group["display_line"],
            "open_line": group["open_line"],
            "over_price": over_price,
            "under_price": under_price,
            "odds_estimated": bool(odds_estimated),
            # Two unlabeled prices can be ordered heuristically by the card.
            # The forward comparison requires explicit side labels for P&L.
            "_inferred": kind == "main" and group["direct_over"] is None
                         and group["direct_under"] is None,
            "last_updated": group["latest_timestamp"] or None,
        })
    return rows


# Public alias (some callers/tests refer to the parser without the underscore).
parse_espn_event_props = _parse_espn_event_props


# ──────────────────────────────────────────────────────────────────────────────
# Pre-game filtering & saving
# ──────────────────────────────────────────────────────────────────────────────
def _status_blocks_snapshot(status):
    text = _clean_text(status)
    if text is None:
        return False
    token = text.upper().replace(" ", "_").replace("-", "_")
    if token in _PREGAME_STATUS_OK:
        return False
    if token in _SKIP_STATUSES:
        return True
    return any(part in token for part in _LIVE_STATUS_TOKENS)


def _filter_pregame_props(props_df, now=None):
    """Keep strictly pre-game rows (scheduled status, kickoff not reached).

    FAILS CLOSED when BOTH ``status`` is missing/blank AND
    ``commence_time`` is missing/blank (or unparseable): unknown
    schedule/status rows must never pass as pre-game.
    """
    if props_df is None:
        return pd.DataFrame(columns=NFL_PROP_COLUMNS)
    if not isinstance(props_df, pd.DataFrame):
        props_df = pd.DataFrame(list(props_df))
    if props_df.empty:
        return props_df.copy()
    keep = []
    has_status = "status" in props_df.columns
    has_commence = "commence_time" in props_df.columns
    for idx, row in props_df.iterrows():
        status_text = _clean_text(row.get("status")) if has_status else None
        commence_text = _clean_text(row.get("commence_time")) if has_commence else None
        commence_dt = _parse_commence_dt(commence_text) if commence_text else None
        if status_text is None and commence_dt is None:
            continue
        if has_status and _status_blocks_snapshot(row.get("status")):
            continue
        if has_commence and has_tipped_off(row.get("commence_time"), now):
            continue
        keep.append(idx)
    return props_df.loc[keep].reset_index(drop=True)


def _save_pregame_props(props_df, db_path=None, now=None):
    """Filter to pre-game rows and save via save_prop_snapshots. Returns count."""
    if props_df is None or (isinstance(props_df, pd.DataFrame) and props_df.empty):
        return 0
    pregame = _filter_pregame_props(props_df, now=now)
    if pregame.empty:
        return 0
    records = []
    for rec in pregame.to_dict(orient="records"):
        # nfl_prop_snapshots UNIQUE needs game_id + player_id (gsis).
        # Reject non-canonical stub game_ids (espn_nfl_* etc.) as well.
        game_id_text = _clean_text(rec.get("game_id"))
        if game_id_text is None or not _CANONICAL_GAME_ID_RE.match(game_id_text):
            continue
        if _clean_text(rec.get("player_id")) is None:
            continue
        records.append(rec)
    if not records:
        return 0
    return save_prop_snapshots(records, db_path=db_path)


# ──────────────────────────────────────────────────────────────────────────────
# ESPN scoreboard event info + free props fetcher
# ──────────────────────────────────────────────────────────────────────────────
def _normalize_event_ids(event_ids):
    """Accept a single id or an iterable of ids; return deduped strings."""
    if event_ids is None:
        return []
    if isinstance(event_ids, (str, int)):
        return [str(event_ids)] if str(event_ids) else []
    return list(dict.fromkeys(str(e) for e in event_ids if e not in (None, "")))


def _event_info_from_scoreboard_event(event, season, week, season_type, include_completed):
    status_name = _event_status_name(event)
    if not include_completed and status_name in _SKIP_STATUSES:
        return None
    competition = (event.get("competitions") or [{}])[0]
    competitors = _parse_competitors(competition)
    event_id = str(event.get("id")) if event.get("id") else None
    if not event_id:
        return None
    canon_week = _canonical_nfl_week(season, week, season_type)
    if competitors:
        home, away = competitors
        home_team, away_team = home["abbrev"], away["abbrev"]
        team_ids = {
            str(side["team_id"]): side["abbrev"]
            for side in (home, away) if side.get("team_id")
        }
    else:
        home_team = away_team = None
        team_ids = {}
    if season is not None and canon_week is not None and home_team and away_team:
        game_id = f"{season}_{int(canon_week):02d}_{away_team}_{home_team}"
    else:
        game_id = f"espn_nfl_{event_id}"
    return {
        "game_id": game_id,
        "espn_event_id": event_id,
        "event_id": event_id,
        "season": season,
        "week": canon_week,
        "commence_time": _utc_iso(event.get("date") or competition.get("date")),
        "status": status_name,
        "home_team": home_team,
        "away_team": away_team,
        "team_ids": team_ids,
    }


def fetch_espn_nfl_props(season=None, week=None, season_type=None,
                         include_alternates=True, include_completed=False,
                         save_snapshots=False, db_path=None, event_ids=None,
                         now=None, **kwargs):
    """
    Fetch free DraftKings NFL player props from ESPN.

    Returns ``(props_df, "ESPN Free")`` with ``NFL_PROP_COLUMNS``.
    When ``save_snapshots=True`` only strictly pre-game rows are saved;
    the exact saved count is recorded on ``df.attrs["rows_saved"]``.
    """
    if now is None:
        now = kwargs.get("now")
    # Canonical postseason weeks must be translated to ESPN numbering
    # before the scoreboard call, otherwise playoff slates are missed.
    _espn_week, _espn_type = _to_espn_week_and_season_type(season, week, season_type)
    if season_type is None and _espn_type is not None:
        week, season_type = _espn_week, _espn_type
    event_ids = _normalize_event_ids(
        event_ids if event_ids is not None else kwargs.get("events")
    ) or None

    infos = {}
    board_event_ids = set()
    board = None
    try:
        board = fetch_espn_nfl_scoreboard(
            season=season, week=week, season_type=season_type,
        )
    except Exception as exc:
        if not event_ids:
            raise
        print(f"  Warning: scoreboard fetch failed for event_ids lookup: {exc}")
        board = None

    if board:
        week_info = _extract_week_info(board)
        if season is None:
            season = week_info["season"]
        if week is None:
            week = week_info["week"]
        if season_type is None:
            season_type = week_info["season_type"]
        wanted = set(event_ids) if event_ids else None
        for event in board.get("events") or []:
            eid = str(event.get("id")) if event.get("id") else None
            if not eid or (wanted is not None and eid not in wanted):
                continue
            board_event_ids.add(eid)
            info = _event_info_from_scoreboard_event(
                event, season, week, season_type, include_completed,
            )
            if info:
                infos[eid] = info

    if event_ids:
        canon_week = _canonical_nfl_week(season, week, season_type)
        for eid in event_ids:
            # Events seen on the board but filtered out above (final /
            # postponed when include_completed=False) stay excluded;
            # only ids absent from the board get a minimal info stub.
            if eid not in infos and eid not in board_event_ids:
                infos[eid] = {
                    "game_id": f"espn_nfl_{eid}",
                    "espn_event_id": eid,
                    "event_id": eid,
                    "season": season,
                    "week": canon_week,
                    "commence_time": None,
                    "status": None,
                    "home_team": None,
                    "away_team": None,
                    "team_ids": {},
                }
        # Preserve caller order.
        infos = {eid: infos[eid] for eid in event_ids if eid in infos}

    items_by_event = _fetch_prop_items(list(infos.keys()))
    roster_records = _load_roster_records(db_path)

    rows = []
    for eid, info in infos.items():
        rows.extend(_parse_espn_event_props(
            items_by_event.get(eid) or [],
            event_info=info,
            roster_map=roster_records,
            include_alternates=include_alternates,
        ))

    df = (
        pd.DataFrame(rows, columns=NFL_PROP_COLUMNS)
        if rows else pd.DataFrame(columns=NFL_PROP_COLUMNS)
    )
    # Preserve the public column contract while passing provenance to capture.
    df.attrs["inferred_prices"] = tuple(bool(row.get("_inferred")) for row in rows)
    print(f"Found {len(df)} ESPN NFL player props ({BOOKMAKER}) across {len(infos)} games")

    df.attrs["rows_saved"] = 0
    if save_snapshots and not df.empty:
        df.attrs["rows_saved"] = int(_save_pregame_props(df, db_path=db_path, now=now))

    return df, SOURCE_LABEL


# ──────────────────────────────────────────────────────────────────────────────
# The Odds API multi-book feed
# ──────────────────────────────────────────────────────────────────────────────
def _is_valid_odds_api_key(key):
    return bool(key and str(key).strip() and str(key).strip().lower() not in _PLACEHOLDER_KEYS)


def _resolve_odds_api_key(api_key=None):
    candidates = [
        api_key,
        globals().get("ODDS_API_KEY"),
        getattr(config, "ODDS_API_KEY", None),
        os.getenv("ODDS_API_KEY"),
    ]
    for candidate in candidates:
        if _is_valid_odds_api_key(candidate):
            return str(candidate).strip()
    return None


def _odds_source_is_not_espn():
    """True when the configured source is not 'espn' (either config slot)."""
    values = {
        str(getattr(config, "ODDS_SOURCE", "") or "").strip().lower(),
        str(globals().get("ODDS_SOURCE", "") or "").strip().lower(),
        str(os.getenv("ODDS_SOURCE", "") or "").strip().lower(),
    }
    values.discard("")
    return any(v != "espn" for v in values)


def _fetch_odds_api_json(url, params=None):
    """GET JSON from The Odds API (requests session, urllib fallback)."""
    if _SESSION is not None:
        resp = _SESSION.get(url, params=params, timeout=30)
        resp.raise_for_status()
        return resp.json()
    import urllib.request
    import json as _json
    full = url
    if params:
        full = url + ("&" if "?" in url else "?") + urlencode(params)
    req = urllib.request.Request(full, headers={"User-Agent": "bettingapp/1.0 (+nfl-odds-api)"})
    with urllib.request.urlopen(req, timeout=30) as resp:
        return _json.load(resp)


def _odds_api_market_prop_type(market_key):
    if not market_key:
        return None, False
    key = str(market_key)
    prop_type = ODDS_API_MARKET_MAP.get(key)
    if prop_type:
        return prop_type, key.endswith("_alternate")
    if key.endswith("_alternate"):
        base = ODDS_API_MARKET_MAP.get(key[: -len("_alternate")])
        if base:
            return base, True
    return None, key.endswith("_alternate")


def _season_from_commence(commence_time):
    text = _clean_text(commence_time)
    if not text:
        return None
    try:
        year = int(text[:4]); month = int(text[5:7])
    except (ValueError, IndexError):
        return None
    return year if month >= 8 else year - 1


def _load_nfl_games_schedule(db_path=None):
    """Load ``nfl_games`` schedule rows strictly read-only (``?mode=ro``)."""
    db_path = _default_db_path(db_path)
    if not db_path or db_path == ":memory:":
        return []
    path = str(db_path)
    if not os.path.exists(path):
        return []
    try:
        conn = sqlite3.connect(f"file:{path}?mode=ro", uri=True)
        try:
            exists = conn.execute(
                "SELECT 1 FROM sqlite_master WHERE type='table' AND name='nfl_games'"
            ).fetchone()
            if not exists:
                return []
            conn.row_factory = sqlite3.Row
            return [dict(r) for r in conn.execute(
                "SELECT game_id, season, week, home_team, away_team, gameday FROM nfl_games"
            )]
        finally:
            conn.close()
    except Exception:
        return []


def _event_date(value):
    parsed = _parse_commence_dt(value)
    return parsed.date() if parsed is not None else None


def _parse_odds_api_events(events, season=None, week=None, season_type=None,
                           roster_index=None, include_alternates=True, db_path=None):
    """Parse Odds API events (list or single-event dicts) into prop rows.

    When ``db_path`` has an ``nfl_games`` schedule, each event is mapped
    to its true canonical ``(game_id, season, week)`` by
    ``(home_team, away_team, commence_time +/- 2 days)``; events resolved
    to a different week than explicitly requested are skipped instead of
    being stamped with the requested week.  Without a DB schedule, a
    requested-week slate spanning > 6 days keeps only events within
    6 days of the earliest event.
    """
    if events is None:
        return []
    if isinstance(events, dict):
        events = [events] if events.get("id") else []
    events = list(events or [])
    schedule = _load_nfl_games_schedule(db_path)
    has_schedule = len(schedule) > 0
    # Index schedule by (home, away) with normalized abbrevs.
    schedule_by_teams = {}
    for grow in schedule:
        g_home = normalize_nfl_team_abbrev(grow.get("home_team")) or _clean_text(grow.get("home_team"))
        g_away = normalize_nfl_team_abbrev(grow.get("away_team")) or _clean_text(grow.get("away_team"))
        if g_home and g_away:
            schedule_by_teams.setdefault((g_home, g_away), []).append(grow)
    # Fallback window anchor for the no-DB requested-week heuristic.
    _dates = []
    for _ev in events:
        if isinstance(_ev, dict):
            _d = _event_date(_utc_iso(_ev.get("commence_time")))
            if _d is not None:
                _dates.append(_d)
    _anchor_date = min(_dates) if _dates else None
    _span_days = (max(_dates) - min(_dates)).days if len(_dates) >= 2 else 0
    rows = []
    for event in events:
        if not isinstance(event, dict):
            continue
        event_id = str(event.get("id")) if event.get("id") else None
        home_raw, away_raw = event.get("home_team"), event.get("away_team")
        home_team = normalize_nfl_team_abbrev(home_raw) or _clean_text(home_raw)
        away_team = normalize_nfl_team_abbrev(away_raw) or _clean_text(away_raw)
        commence_time = _utc_iso(event.get("commence_time"))
        ev_season = _parse_int(season) or _season_from_commence(commence_time)
        canon_week = _canonical_nfl_week(
            ev_season, _parse_int(week),
            _parse_int(season_type) if season_type is not None else 2,
        ) if (ev_season is not None and week is not None) else None
        if ev_season is not None and canon_week is not None and home_team and away_team:
            game_id = f"{ev_season}_{int(canon_week):02d}_{away_team}_{home_team}"
        else:
            game_id = event_id

        # DB schedule resolution (strictly read-only load above).
        _resolved = None
        if has_schedule and home_team and away_team:
            _ev_date = _event_date(commence_time)
            _candidates = schedule_by_teams.get((home_team, away_team)) or []
            _best = None
            _best_diff = None
            for _grow in _candidates:
                _g_date = _event_date(_grow.get("gameday"))
                if _ev_date is not None and _g_date is not None:
                    _diff = abs((_ev_date - _g_date).days)
                else:
                    _diff = 0
                if _diff <= 2 and (_best_diff is None or _diff < _best_diff):
                    _best, _best_diff = _grow, _diff
            _resolved = _best
        if _resolved is not None:
            _res_week = _parse_int(_resolved.get("week"))
            _res_season = _parse_int(_resolved.get("season")) or ev_season
            if week is not None and canon_week is not None and _res_week is not None:
                if int(_res_week) != int(canon_week):
                    continue  # different week than requested: skip, never stamp
            _res_gid = _clean_text(_resolved.get("game_id"))
            if _res_gid:
                game_id = _res_gid
            if _res_season is not None:
                ev_season = _res_season
            if _res_week is not None:
                canon_week = _res_week
        elif has_schedule and week is not None:
            # DB schedule exists but this event matches nothing within
            # +/- 2 days: out-of-window for the requested week.
            continue
        elif not has_schedule and week is not None and _span_days > 6 and _anchor_date is not None:
            _ev_date = _event_date(commence_time)
            if _ev_date is not None and (_ev_date - _anchor_date).days > 6:
                continue

        for bookmaker in event.get("bookmakers") or []:
            book_name = _clean_text(bookmaker.get("title") or bookmaker.get("key")) or "Unknown"
            for market in bookmaker.get("markets") or []:
                market_key = market.get("key")
                prop_type, is_alternate = _odds_api_market_prop_type(market_key)
                if prop_type is None:
                    continue
                if is_alternate and not include_alternates:
                    continue
                # Group outcomes by (player_name, point).
                grouped = {}
                order = []
                for outcome in market.get("outcomes") or []:
                    name = _clean_text(outcome.get("name"))
                    description = _clean_text(outcome.get("description"))
                    point = _parse_float(outcome.get("point"))
                    price = _parse_float(outcome.get("price"))
                    if prop_type == "Anytime TD":
                        if name and name.lower() in ("yes", "over"):
                            player_name = description
                            side = "over"
                        elif name and name.lower() in ("no", "under"):
                            player_name = description
                            side = "under"
                        else:
                            player_name = description or name
                            side = "over"
                        if point is None:
                            point = 0.5
                    else:
                        player_name = description
                        if not player_name:
                            continue
                        side = {"over": "over", "under": "under"}.get((name or "").lower())
                        if side is None:
                            continue
                    if not player_name:
                        continue
                    gkey = (player_name, point)
                    if gkey not in grouped:
                        grouped[gkey] = {"player_name": player_name, "point": point,
                                         "over": None, "under": None}
                        order.append(gkey)
                    if side == "over":
                        grouped[gkey]["over"] = price
                    else:
                        grouped[gkey]["under"] = price

                for gkey in order:
                    entry = grouped[gkey]
                    point = entry["point"]
                    resolved = _resolve_player_by_name(
                        entry["player_name"], home_team, away_team, roster_index,
                    ) or {}
                    team = normalize_nfl_team_abbrev(resolved.get("team"))
                    if team not in (home_team, away_team):
                        team = team if team else None
                    opponent = None
                    if team == home_team:
                        opponent = away_team
                    elif team == away_team:
                        opponent = home_team
                    if prop_type == "Anytime TD":
                        display_line = "Anytime TD"
                        line = 0.5 if point is None else float(point)
                        over_only = entry["under"] is None
                    else:
                        line = float(point) if point is not None else None
                        display_line = _format_line_value(point) if point is not None else None
                        over_only = False
                    rows.append({
                        "game_id": game_id,
                        "espn_event_id": None,
                        "season": ev_season,
                        "week": canon_week,
                        "commence_time": commence_time,
                        "status": event.get("status") or "STATUS_SCHEDULED",
                        "home_team": home_team,
                        "away_team": away_team,
                        "player_id": resolved.get("player_id") or resolved.get("gsis_id"),
                        "espn_player_id": resolved.get("espn_player_id"),
                        "player_name": entry["player_name"],
                        "position": resolved.get("position"),
                        "team": team,
                        "opponent": opponent,
                        "bookmaker": book_name,
                        "prop_type": prop_type,
                        "is_alternate": bool(is_alternate),
                        "over_only": bool(over_only),
                        "line": line,
                        "display_line": display_line,
                        "open_line": None,
                        "over_price": entry["over"],
                        "under_price": entry["under"],
                        # Real bookmaker prices -- never estimated.
                        "odds_estimated": False,
                        "last_updated": _utc_iso(
                            market.get("last_update") or bookmaker.get("last_update")
                        ),
                    })
    return rows


def fetch_odds_api_nfl_props(api_key=None, bookmakers=None, markets=None,
                             include_alternates=True, db_path=None, now=None,
                             save_snapshots=False, **kwargs):
    """
    Fetch NFL player props from The Odds API v4 (``americanfootball_nfl``).

    Returns ``(props_df, "The Odds API")`` with ``NFL_PROP_COLUMNS``.
    Missing/placeholder keys return an empty frame (no exception).
    ``odds_estimated`` is always ``False`` here: these are real prices.
    When ``save_snapshots=True`` only strictly pre-game rows are saved and
    the exact count is recorded on ``df.attrs["rows_saved"]``.
    Extra kwargs: ``season``, ``week``, ``season_type``, ``event_ids``,
    ``regions``, ``roster_map``.
    """
    if now is None:
        now = kwargs.get("now")
    if not save_snapshots:
        save_snapshots = bool(kwargs.get("save_snapshots"))
    season = kwargs.get("season")
    week = kwargs.get("week")
    season_type = kwargs.get("season_type")
    event_ids = kwargs.get("event_ids") or kwargs.get("events")
    regions = kwargs.get("regions") or "us"
    roster_map = kwargs.get("roster_map")

    def _empty_frame():
        frame = pd.DataFrame(columns=NFL_PROP_COLUMNS)
        frame.attrs["rows_saved"] = 0
        return frame

    key = _resolve_odds_api_key(api_key)
    if not key:
        print("Warning: no valid ODDS_API_KEY; skipping The Odds API NFL props")
        return _empty_frame(), ODDS_API_SOURCE_LABEL

    if markets is None:
        markets_list = list(DEFAULT_ODDS_API_MARKETS if include_alternates else ODDS_API_MAIN_MARKETS)
    elif isinstance(markets, str):
        markets_list = [m.strip() for m in markets.split(",") if m.strip()]
    else:
        markets_list = [str(m) for m in markets]

    base = (
        getattr(config, "ODDS_API_BASE_URL", None)
        or "https://api.the-odds-api.com/v4"
    ).rstrip("/")
    bookmakers_param = None
    if bookmakers:
        bookmakers_param = ",".join(bookmakers) if isinstance(bookmakers, (list, tuple)) else str(bookmakers)

    def params_for(market_value):
        params = {
            "apiKey": key, "regions": regions,
            "markets": market_value, "oddsFormat": "american",
        }
        if bookmakers_param:
            params["bookmakers"] = bookmakers_param
        return params

    try:
        events = _fetch_odds_api_json(
            f"{base}/sports/americanfootball_nfl/odds/",
            params=params_for(",".join(markets_list)),
        )
    except Exception:
        # Request exceptions can carry the API key in URLs and nested errors.
        print("  Warning: Odds API NFL props list fetch failed; retrying for event ids")
        try:
            # FREE events endpoint (apiKey only) for discovery -- saves
            # Odds API quota vs. a second /odds/?markets=h2h call.  Per-event
            # prop odds are fetched below when no prop markets are present.
            events = _fetch_odds_api_json(
                f"{base}/sports/americanfootball_nfl/events",
                params={"apiKey": key},
            )
        except Exception:
            print("  Warning: Odds API NFL props event discovery failed")
            return _empty_frame(), ODDS_API_SOURCE_LABEL

    if isinstance(events, dict):
        events = [events] if events.get("id") else []
    events = list(events or [])
    if event_ids:
        wanted = set(_normalize_event_ids(event_ids))
        events = [e for e in events if str(e.get("id")) in wanted]
    if not events:
        return _empty_frame(), ODDS_API_SOURCE_LABEL

    if roster_map is None:
        roster_records = _load_roster_records(db_path)
    else:
        roster_records = _normalize_roster_records(roster_map)
    roster_index = _index_roster_records(roster_records)

    def has_prop_markets(event_list):
        for ev in event_list:
            for bm in ev.get("bookmakers") or []:
                for mkt in bm.get("markets") or []:
                    prop_type, _ = _odds_api_market_prop_type(mkt.get("key"))
                    if prop_type:
                        return True
        return False

    rows = []
    if has_prop_markets(events):
        rows = _parse_odds_api_events(
            events, season=season, week=week, season_type=season_type,
            roster_index=roster_index, include_alternates=include_alternates,
            db_path=db_path,
        )
    else:
        for ev in events:
            event_id = ev.get("id")
            if not event_id:
                continue
            try:
                payload = _fetch_odds_api_json(
                    f"{base}/sports/americanfootball_nfl/events/{event_id}/odds/",
                    params=params_for(",".join(markets_list)),
                )
            except Exception:
                print("  Warning: Odds API NFL props event fetch failed")
                continue
            if isinstance(payload, dict):
                merged = dict(ev)
                merged.update({k: v for k, v in payload.items() if v is not None})
                payload_events = [merged]
            elif isinstance(payload, list):
                payload_events = []
                for item in payload:
                    merged = dict(ev)
                    if isinstance(item, dict):
                        merged.update({k: v for k, v in item.items() if v is not None})
                    payload_events.append(merged)
            else:
                payload_events = []
            rows.extend(_parse_odds_api_events(
                payload_events, season=season, week=week, season_type=season_type,
                roster_index=roster_index, include_alternates=include_alternates,
                db_path=db_path,
            ))

    df = (
        pd.DataFrame(rows, columns=NFL_PROP_COLUMNS)
        if rows else pd.DataFrame(columns=NFL_PROP_COLUMNS)
    )
    df.attrs["rows_saved"] = 0
    if save_snapshots and not df.empty:
        df.attrs["rows_saved"] = int(_save_pregame_props(df, db_path=db_path, now=now))
    return df, ODDS_API_SOURCE_LABEL


def _prop_flag(value):
    if _is_missing(value):
        return False
    if isinstance(value, str):
        return value.strip().lower() in ("true", "1", "yes", "y", "t")
    return bool(value)


def best_lines_by_player_prop(props_df):
    """
    Best (highest) over/under prices per
    ``(game_id, player, prop_type, is_alternate, line)``.

    Main O/U lines (``is_alternate=False``) and milestones
    (``is_alternate=True``) at identical thresholds never merge, and
    distinct unresolved players (``player_id=None``) never merge: the
    grouping key falls back to espn_id, then ``name:team:norm_name``,
    then a per-row key.

    Returns one row per group with ``over_price``/``under_price`` replaced by
    the best available prices across bookmakers, plus ``best_over_price`` /
    ``best_over_book`` and ``best_under_price`` / ``best_under_book``.
    The predictor has one estimate flag per line. When any real offer
    exists, leave its missing side empty instead of mixing in estimates.
    """
    columns = NFL_PROP_COLUMNS + [
        "best_over_price", "best_over_book", "best_under_price", "best_under_book",
    ]
    if props_df is None:
        return pd.DataFrame(columns=columns)
    if not isinstance(props_df, pd.DataFrame):
        props_df = pd.DataFrame(list(props_df))
    if "injury_status" in props_df:
        columns.append("injury_status")
    if props_df.empty:
        return pd.DataFrame(columns=columns)

    # Combined book frames may have overlapping integer indexes.
    df = props_df.reset_index(drop=True).copy()
    for col in ("game_id", "player_id", "prop_type"):
        if col not in df.columns:
            df[col] = None
    if "line" not in df.columns:
        df["line"] = None
    if "is_alternate" not in df.columns:
        df["is_alternate"] = False
    df["is_alternate"] = df["is_alternate"].map(_prop_flag)
    df["line"] = pd.to_numeric(df["line"], errors="coerce")
    for col in ("over_price", "under_price"):
        df[col] = pd.to_numeric(df[col].map(_parse_american), errors="coerce") if col in df else float("nan")
    if "over_only" in df:
        df.loc[df["over_only"].map(_prop_flag), "under_price"] = float("nan")
    quoted = df["over_price"].notna() | df["under_price"].notna()
    # A row with unreported provenance cannot promote a market to live.
    explicit_real = df.get("odds_estimated", pd.Series(None, index=df.index, dtype=object)).map(
        lambda value: str(value).strip().lower() in ("false", "0", "0.0", "no", "n", "f")
    )
    df["_real_quote"] = quoted & explicit_real
    df["_quoted"] = quoted

    player_keys = []
    for idx, row in df.iterrows():
        pid = _clean_text(row.get("player_id"))
        if pid:
            player_keys.append(pid)
            continue
        espn_pid = _clean_text(row.get("espn_player_id")) or _clean_text(row.get("espn_id"))
        if espn_pid:
            player_keys.append(f"espn:{espn_pid}")
            continue
        pname = _clean_text(row.get("player_name"))
        if pname:
            team_text = _clean_text(row.get("team")) or ""
            player_keys.append(f"name:{team_text}:{normalize_nfl_player_name(pname)}")
            continue
        player_keys.append(f"row:{idx}")
    df["_player_key"] = player_keys

    rows = []
    for keys, group in df.groupby(
        ["game_id", "_player_key", "prop_type", "is_alternate", "line"],
        dropna=False, sort=True,
    ):
        game_id, _player_key, prop_type, is_alternate, line = keys
        player_id = _clean_text(_player_key) if _player_key and not str(_player_key).startswith(("espn:", "name:", "row:")) else None
        if player_id is None:
            # Unresolved player: keep player_id None unless a row carries one.
            for _v in group.get("player_id", []):
                if not _is_missing(_v):
                    player_id = _v
                    break
        has_real = bool(group["_real_quote"].any())
        quotes = group[group["_real_quote"]] if has_real else group
        over_rows = quotes[quotes["over_price"].notna()]
        under_rows = quotes[quotes["under_price"].notna()]
        best_over_price = best_over_book = None
        best_under_price = best_under_book = None
        over_idx = under_idx = None
        if not over_rows.empty:
            over_idx = over_rows["over_price"].idxmax()
            best_over_price = float(over_rows.loc[over_idx, "over_price"])
            best_over_book = _clean_text(over_rows.loc[over_idx, "bookmaker"]) if "bookmaker" in group.columns else None
        if not under_rows.empty:
            under_idx = under_rows["under_price"].idxmax()
            best_under_price = float(under_rows.loc[under_idx, "under_price"])
            best_under_book = _clean_text(under_rows.loc[under_idx, "bookmaker"]) if "bookmaker" in group.columns else None

        def first_present(col):
            if col not in group.columns:
                return None
            for value in group[col]:
                if not _is_missing(value):
                    return value
            return None

        last_updated = None
        if "last_updated" in group.columns:
            if over_idx is not None and not _is_missing(group.loc[over_idx, "last_updated"]):
                last_updated = group.loc[over_idx, "last_updated"]
            elif under_idx is not None and not _is_missing(group.loc[under_idx, "last_updated"]):
                last_updated = group.loc[under_idx, "last_updated"]
            else:
                last_updated = first_present("last_updated")

        rows.append({
            "game_id": game_id,
            "espn_event_id": first_present("espn_event_id"),
            "season": first_present("season"),
            "week": first_present("week"),
            "commence_time": first_present("commence_time"),
            "status": first_present("status"),
            "home_team": first_present("home_team"),
            "away_team": first_present("away_team"),
            "player_id": player_id,
            "espn_player_id": first_present("espn_player_id"),
            "player_name": first_present("player_name"),
            "position": first_present("position"),
            "team": first_present("team"),
            "opponent": first_present("opponent"),
            "bookmaker": best_over_book or best_under_book,
            "prop_type": prop_type,
            "is_alternate": bool(is_alternate),
            "over_only": best_under_price is None and _prop_flag(first_present("over_only")),
            "line": float(line) if not _is_missing(line) else None,
            "display_line": first_present("display_line"),
            "open_line": first_present("open_line"),
            "over_price": best_over_price,
            "under_price": best_under_price,
            "odds_estimated": not has_real and bool(group["_quoted"].any()),
            "injury_status": first_present("injury_status"),
            "last_updated": last_updated,
            "best_over_price": best_over_price,
            "best_over_book": best_over_book,
            "best_under_price": best_under_price,
            "best_under_book": best_under_book,
        })
    return pd.DataFrame(rows, columns=columns) if rows else pd.DataFrame(columns=columns)


# ──────────────────────────────────────────────────────────────────────────────
# Unified entry point
# ──────────────────────────────────────────────────────────────────────────────
def _normalize_source(source):
    text = str(source or "auto").strip().lower()
    if "odds" in text:
        return "odds_api"
    if "espn" in text:
        return "espn"
    return "auto"


def fetch_nfl_player_props(season=None, week=None, season_type=None, source="auto",
                           include_alternates=True, include_completed=False,
                           save_snapshots=False, db_path=None, event_ids=None,
                           now=None, **kwargs):
    """
    Unified NFL player-prop fetcher.  Returns ``(props_df, source_label)``.

    ``source="auto"`` uses The Odds API only when a valid
    non-placeholder ``ODDS_API_KEY`` exists AND ``config.ODDS_SOURCE``
    is not ``"espn"``; otherwise the free ESPN DraftKings feed.
    ``api_key``/``bookmakers``/``markets`` kwargs are forwarded to the
    Odds API fetcher.  When ``save_snapshots=True`` only strictly
    pre-game rows are saved into ``nfl_prop_snapshots`` and the exact
    saved count is recorded on ``df.attrs["rows_saved"]``.
    """
    if now is None:
        now = kwargs.get("now")
    api_key = kwargs.get("api_key")
    bookmakers = kwargs.get("bookmakers")
    markets = kwargs.get("markets")

    mode = _normalize_source(source)
    use_odds = False
    if mode == "odds_api":
        use_odds = True
    elif mode == "auto":
        use_odds = _is_valid_odds_api_key(_resolve_odds_api_key(api_key)) and _odds_source_is_not_espn()

    if use_odds:
        result = fetch_odds_api_nfl_props(
            api_key=api_key, bookmakers=bookmakers, markets=markets,
            include_alternates=include_alternates, db_path=db_path,
            season=season, week=week, season_type=season_type,
            event_ids=event_ids, now=now, save_snapshots=False,
        )
        if isinstance(result, tuple):
            df, label = result
        else:
            df, label = result, ODDS_API_SOURCE_LABEL
        if df is None:
            df = pd.DataFrame(columns=NFL_PROP_COLUMNS)
        elif not isinstance(df, pd.DataFrame):
            df = pd.DataFrame(list(df))
    else:
        df, label = fetch_espn_nfl_props(
            season=season, week=week, season_type=season_type,
            include_alternates=include_alternates,
            include_completed=include_completed,
            save_snapshots=False,
            db_path=db_path,
            event_ids=event_ids,
            now=now,
        )

    if df is None:
        df = pd.DataFrame(columns=NFL_PROP_COLUMNS)
    df.attrs.setdefault("rows_saved", 0)
    if save_snapshots and not df.empty:
        df.attrs["rows_saved"] = int(_save_pregame_props(df, db_path=db_path, now=now))
    elif save_snapshots:
        df.attrs["rows_saved"] = 0

    return df, label


# ──────────────────────────────────────────────────────────────────────────────
# ESPN boxscore settlement parser
# ──────────────────────────────────────────────────────────────────────────────
_BOX_CATEGORIES = (
    "passing", "rushing", "receiving", "defensive", "interceptions",
    "kickReturns", "puntReturns", "fumbles", "kicking", "punting",
)

_BOX_KEY_MAP = {
    "passing": {
        "passingYards": "passing_yards",
        "passingTouchdowns": "passing_tds",
        "interceptions": "interceptions",
        "completions/passingAttempts": "__c_att__",
    },
    "rushing": {
        "rushingAttempts": "carries",
        "rushingYards": "rushing_yards",
        "rushingTouchdowns": "rushing_tds",
    },
    "receiving": {
        "receptions": "receptions",
        "receivingYards": "receiving_yards",
        "receivingTouchdowns": "receiving_tds",
        "receivingTargets": "targets",
    },
    "defensive": {
        "defensiveTouchdowns": "defensive_tds_raw",
    },
    "interceptions": {
        "interceptions": "interceptions_caught",
        "interceptionYards": "interception_yards",
        "interceptionTouchdowns": "interception_tds",
    },
    "kickReturns": {
        "kickReturns": "kick_returns",
        "kickReturnYards": "kick_return_yards",
        "kickReturnTouchdowns": "kick_return_tds",
    },
    "puntReturns": {
        "puntReturns": "punt_returns",
        "puntReturnYards": "punt_return_yards",
        "puntReturnTouchdowns": "punt_return_tds",
    },
    "fumbles": {
        "fumbles": "fumbles_total",
        "fumblesLost": "fumbles_lost",
        "fumblesRecovered": "fumbles_recovered",
    },
    "kicking": {
        "totalKickingPoints": "kicking_points",
    },
}

_BOX_LABEL_MAP = {
    "passing": {
        "C/ATT": "__c_att__", "YDS": "passing_yards", "TD": "passing_tds",
        "INT": "interceptions",
    },
    "rushing": {
        "CAR": "carries", "YDS": "rushing_yards", "TD": "rushing_tds",
    },
    "receiving": {
        "REC": "receptions", "YDS": "receiving_yards", "TD": "receiving_tds",
        "TGTS": "targets",
    },
    "defensive": {"TD": "defensive_tds_raw"},
    "interceptions": {
        "INT": "interceptions_caught", "YDS": "interception_yards",
        "TD": "interception_tds",
    },
    "kickReturns": {
        "NO": "kick_returns", "YDS": "kick_return_yards", "TD": "kick_return_tds",
    },
    "puntReturns": {
        "NO": "punt_returns", "YDS": "punt_return_yards", "TD": "punt_return_tds",
    },
    "fumbles": {
        "FUM": "fumbles_total", "LOST": "fumbles_lost", "REC": "fumbles_recovered",
    },
    "kicking": {"PTS": "kicking_points"},
}

_COUNTING_STAT_FIELDS = (
    "passing_yards", "passing_tds", "completions", "attempts", "interceptions",
    "rushing_yards", "rushing_tds", "carries",
    "receiving_yards", "receiving_tds", "receptions", "targets",
    "kick_return_tds", "punt_return_tds", "defensive_tds", "fumble_recovery_tds",
    "anytime_tds",
)

_PROP_ACTUAL_FIELDS = {
    "Passing Yards": "passing_yards",
    "Rushing Yards": "rushing_yards",
    "Receiving Yards": "receiving_yards",
    "Receptions": "receptions",
    "Anytime TD": "anytime_tds",
    "Passing TDs": "passing_tds",
    # Aliases tolerated for callers using ESPN / Odds API spellings.
    "Passing Touchdowns": "passing_tds",
    "Anytime Touchdown": "anytime_tds",
    "Anytime Touchdown Scorer": "anytime_tds",
    "Touchdown Scorer": "anytime_tds",
}


def _new_player_stats(espn_id=None, display_name=None, team=None):
    stats = {
        "player_id": None,
        "gsis_id": None,
        "espn_player_id": str(espn_id) if espn_id else None,
        "espn_id": str(espn_id) if espn_id else None,
        "player_name": display_name,
        "display_name": display_name,
        "norm_name": normalize_nfl_player_name(display_name),
        "normalized_name": normalize_nfl_player_name(display_name),
        "position": None,
        "team": normalize_nfl_team_abbrev(team) or _clean_text(team),
        "opponent": None,
        "active_in_boxscore": True,
        "played_snaps": False,
        "listed_out": False,
        "dnp": False,
        "injury_status": None,
    }
    for field in (
        "passing_yards", "passing_tds", "completions", "attempts", "interceptions",
        "rushing_yards", "rushing_tds", "carries",
        "receiving_yards", "receiving_tds", "receptions", "targets",
        "kick_return_tds", "punt_return_tds", "defensive_tds_raw", "defensive_tds",
        "interception_tds", "fumble_recovery_tds",
        "kick_return_yards", "punt_return_yards", "interception_yards",
        "interceptions_caught",
    ):
        stats[field] = 0
    stats["anytime_tds"] = 0
    return stats


def _parse_box_number(raw):
    if raw is None:
        return 0
    text = str(raw).strip().replace(",", "")
    if text in ("", "-", "--"):
        return 0
    try:
        return int(float(text))
    except (ValueError, OverflowError):
        return 0


def _boxscore_players_list(summary):
    if summary is None:
        return []
    if isinstance(summary, list):
        return summary
    if not isinstance(summary, dict):
        return []
    boxscore = summary.get("boxscore")
    if isinstance(boxscore, dict):
        players = boxscore.get("players")
        if isinstance(players, list):
            return players
    if isinstance(summary.get("players"), list):
        return summary["players"]
    return []


def _injury_out_map(summary):
    """{espn_id: status, 'name:<norm>': status} for Out / Injured Reserve."""
    out = {}
    if not isinstance(summary, dict):
        return out
    for block in summary.get("injuries") or []:
        if not isinstance(block, dict):
            continue
        team = (block.get("team") or {}).get("abbreviation") if isinstance(block.get("team"), dict) else None
        for injury in block.get("injuries") or []:
            if not isinstance(injury, dict):
                continue
            status = _clean_text(injury.get("status"))
            if status not in ("Out", "Injured Reserve"):
                continue
            athlete = injury.get("athlete") or {}
            if not isinstance(athlete, dict):
                continue
            espn_id = _clean_text(athlete.get("id"))
            name = _clean_text(athlete.get("displayName") or athlete.get("fullName"))
            entry = {
                "status": status,
                "team": normalize_nfl_team_abbrev(team),
                "name": name,
                "espn_id": espn_id,
            }
            if espn_id:
                out[str(espn_id)] = entry
            if name:
                out[f"name:{normalize_nfl_player_name(name)}"] = entry
    return out


def _scoring_play_participants(play):
    for key in ("participants", "athletes", "scoringAthletes", "players"):
        participants = play.get(key)
        if not isinstance(participants, list):
            continue
        found = []
        for part in participants:
            if not isinstance(part, dict):
                continue
            athlete = part.get("athlete") if isinstance(part.get("athlete"), dict) else part
            if not isinstance(athlete, dict):
                continue
            espn_id = _clean_text(athlete.get("id") or athlete.get("espn_id"))
            name = _clean_text(
                athlete.get("displayName") or athlete.get("fullName") or athlete.get("name")
            )
            if name or espn_id:
                found.append((espn_id, name))
        if found:
            return found
    return []


def _scoring_scorer_name_from_text(text, known_names):
    text = _clean_text(text) or ""
    lowered = text.lower()
    for display_name, espn_id in sorted(known_names, key=lambda pair: -len(pair[0] or "")):
        if display_name and lowered.startswith(display_name.lower()):
            return espn_id, display_name
    match = re.match(
        r"^([A-Z][A-Za-z.'\-]+(?:\s+(?:[A-Z][A-Za-z.'\-]+|JR\.?|SR\.?|II|III|IV|V))*?)"
        r"(?:\s+\d+\s+Yd|\s+recovered|\s+\(|$)",
        text,
    )
    if match:
        return None, _clean_text(match.group(1))
    return None, None


_NON_FUMBLE_TD_TYPE_TEXTS = (
    "rushing touchdown", "passing touchdown", "receiving touchdown",
    "interception return touchdown", "kickoff return touchdown",
    "punt return touchdown",
)


def _play_type_text(play):
    type_info = play.get("type") or {}
    if isinstance(type_info, dict):
        return " ".join(
            p for p in [
                _clean_text(type_info.get("text")),
                _clean_text(type_info.get("abbreviation")),
            ] if p
        ).lower()
    return ""


def _is_own_fumble_recovery_td(play):
    """True for ESPN ``Fumble Recovery (Own)`` plays (already in rush/rec TDs)."""
    return "(own)" in _play_type_text(play)


def _is_fumble_recovery_td(play):
    # type.text/abbreviation FIRST: an explicit non-fumble TD type is never
    # a fumble-recovery TD, even if play.text mentions a fumble.
    type_text = _play_type_text(play)
    if any(phrase in type_text for phrase in _NON_FUMBLE_TD_TYPE_TEXTS):
        return False
    parts = []
    type_info = play.get("type") or {}
    if isinstance(type_info, dict):
        parts += [_clean_text(type_info.get("text")), _clean_text(type_info.get("abbreviation"))]
    scoring_type = play.get("scoringType") or {}
    if isinstance(scoring_type, dict):
        parts += [
            _clean_text(scoring_type.get("name")),
            _clean_text(scoring_type.get("displayName")),
            _clean_text(scoring_type.get("abbreviation")),
        ]
    parts.append(_clean_text(play.get("text")))
    combined = " ".join(p for p in parts if p).lower()
    if "fumble" not in combined:
        return False
    score_value = _parse_float(play.get("scoreValue"))
    return (
        "touchdown" in combined or "return" in combined or score_value == 6
        or (isinstance(scoring_type, dict) and scoring_type.get("name") == "touchdown")
    )


def _canonical_game_id_from_summary(summary):
    """Derive canonical ``YYYY_WW_AWAY_HOME`` from ``summary["header"]``."""
    if not isinstance(summary, dict):
        return None
    header = summary.get("header") or {}
    if not isinstance(header, dict):
        return None
    season_info = header.get("season") or {}
    season = _parse_int(season_info.get("year")) if isinstance(season_info, dict) else None
    season_type = _parse_int(season_info.get("type")) if isinstance(season_info, dict) else None
    week_raw = header.get("week")
    if isinstance(week_raw, dict):
        week = _parse_int(week_raw.get("number"))
    else:
        week = _parse_int(week_raw)
    competitions = header.get("competitions") or []
    competition = competitions[0] if competitions and isinstance(competitions[0], dict) else {}
    competitors = _parse_competitors(competition) if competition else None
    if not competitors or season is None or week is None:
        return None
    home, away = competitors
    canon_week = _canonical_nfl_week(season, week, season_type)
    if canon_week is None:
        return None
    return f"{season}_{int(canon_week):02d}_{away['abbrev']}_{home['abbrev']}"


def _db_snaps_total(row):
    def _num(*keys):
        for key in keys:
            value = row.get(key)
            if value is not None:
                try:
                    return float(value)
                except (TypeError, ValueError):
                    continue
        return 0.0

    return (
        _num("offense_snaps")
        + _num("special_teams_snaps", "st_snaps")
        + _num("defense_snaps")
    )


def _load_player_snaps_for_game(db_path, game_id):
    """Read-only ``nfl_player_week_stats`` rows for one game (``?mode=ro``)."""
    if not db_path or db_path == ":memory:" or not game_id:
        return []
    path = str(db_path)
    if not os.path.exists(path):
        return []
    try:
        conn = sqlite3.connect(f"file:{path}?mode=ro", uri=True)
        try:
            exists = conn.execute(
                "SELECT 1 FROM sqlite_master WHERE type='table' "
                "AND name='nfl_player_week_stats'"
            ).fetchone()
            if not exists:
                return []
            conn.row_factory = sqlite3.Row
            return [
                dict(r) for r in conn.execute(
                    "SELECT * FROM nfl_player_week_stats WHERE game_id = ?", (str(game_id),)
                )
            ]
        finally:
            conn.close()
    except Exception:
        return []


_DB_STAT_FIELD_MAP = {
    "completions": "completions",
    "attempts": "attempts",
    "passing_yards": "passing_yards",
    "passing_tds": "passing_tds",
    "interceptions": "interceptions",
    "carries": "carries",
    "rushing_yards": "rushing_yards",
    "rushing_tds": "rushing_tds",
    "targets": "targets",
    "receptions": "receptions",
    "receiving_yards": "receiving_yards",
    "receiving_tds": "receiving_tds",
}


def _apply_db_row_stats(stats, db_row):
    """Fill counting stats from a DB player-week row (missing/zero only)."""
    for db_col, field in _DB_STAT_FIELD_MAP.items():
        value = db_row.get(db_col)
        if value is None:
            continue
        try:
            num = float(value)
        except (TypeError, ValueError):
            continue
        if not math.isfinite(num):
            continue
        if not stats.get(field):
            stats[field] = int(num) if float(num).is_integer() else num
    db_anytime = db_row.get("anytime_tds")
    if db_anytime is not None:
        try:
            stats["_db_anytime_tds"] = int(float(db_anytime))
        except (TypeError, ValueError):
            pass
    st_tds = db_row.get("special_teams_tds")
    if st_tds is not None:
        try:
            stats["special_teams_tds"] = int(float(st_tds))
        except (TypeError, ValueError):
            pass


def parse_espn_nfl_player_boxscore(summary, roster_map=None, db_path=None, game_id=None, **kwargs):
    """
    Parse an ESPN ``summary`` payload (or its boxscore/players list) into a
    boxscore settlement lookup keyed by espn_id, gsis_id (when resolvable
    via the roster map) and ``normalize_nfl_player_name(displayName)`` --
    all pointing at the same per-player stat dict.

    Stat dict fields include ``passing_yards``, ``passing_tds``,
    ``completions``, ``attempts``, ``interceptions``, ``rushing_yards``,
    ``rushing_tds``, ``carries``, ``receiving_yards``, ``receiving_tds``,
    ``receptions``, ``targets``, ``kick_return_tds``, ``punt_return_tds``,
    ``defensive_tds``, ``fumble_recovery_tds``, ``anytime_tds``
    (non-passing TDs only), ``active_in_boxscore``, ``listed_out`` and
    ``injury_status``.  ``interceptionTouchdowns`` is never added on top
    of ``defensiveTouchdowns`` (the former is a subset of the latter);
    fumble-recovery TDs come from ``scoringPlays`` and are only counted
    beyond TDs already in the boxscore columns, so nothing double-counts.
    """
    if summary is None:
        summary = {}
    if game_id is None:
        game_id = kwargs.get("game_id")
    if not game_id and isinstance(summary, dict):
        game_id = _canonical_game_id_from_summary(summary)
    if roster_map is None:
        roster_map = kwargs.get("roster") or kwargs.get("roster_records")
    if roster_map is not None:
        roster_index = _index_roster_records(_normalize_roster_records(roster_map))
    elif db_path is not None or kwargs.get("load_roster"):
        roster_index = _index_roster_records(_load_roster_records(db_path))
    else:
        roster_index = {"by_espn": {}, "by_norm": {}}

    players = {}  # internal key: espn_id or norm name -> stats dict
    players_by_norm = {}  # normalized name -> stats dict (boxscore identity)
    player_order = []

    def get_or_create(espn_id, display_name, team_abbrev):
        espn_str = str(espn_id) if espn_id else None
        norm_name = normalize_nfl_player_name(display_name) if display_name else ""
        key = espn_str or norm_name or None
        if not key:
            return None, None
        stats = None
        if espn_str and espn_str in players:
            stats = players[espn_str]
        elif norm_name and norm_name in players_by_norm:
            existing = players_by_norm[norm_name]
            if not espn_str or not existing.get("espn_player_id"):
                stats = existing
        if stats is None:
            stats = _new_player_stats(espn_str, display_name, team_abbrev)
            players[key] = stats
            player_order.append(stats)
        # Register every known identity form for this stats dict.
        if espn_str:
            players[espn_str] = stats
            if not stats.get("espn_player_id"):
                stats["espn_player_id"] = espn_str
                stats["espn_id"] = espn_str
        if norm_name:
            players_by_norm[norm_name] = stats
        if display_name and not stats.get("player_name"):
            stats["player_name"] = display_name
            stats["display_name"] = display_name
            stats["norm_name"] = norm_name
            stats["normalized_name"] = norm_name
        if team_abbrev and not stats.get("team"):
            stats["team"] = normalize_nfl_team_abbrev(team_abbrev)
        return key, stats

    for team_block in _boxscore_players_list(summary):
        if not isinstance(team_block, dict):
            continue
        team_info = team_block.get("team") or {}
        team_abbrev = normalize_nfl_team_abbrev(team_info.get("abbreviation")) if isinstance(team_info, dict) else None
        for category in team_block.get("statistics") or []:
            if not isinstance(category, dict):
                continue
            cat_name = _clean_text(category.get("name"))
            keys = list(category.get("keys") or [])
            labels = list(category.get("labels") or [])
            key_map = _BOX_KEY_MAP.get(cat_name, {})
            label_map = _BOX_LABEL_MAP.get(cat_name, {})
            fields = []
            for idx in range(max(len(keys), len(labels))):
                key_name = keys[idx] if idx < len(keys) else None
                label_name = labels[idx] if idx < len(labels) else None
                field = key_map.get(key_name) or label_map.get(label_name)
                fields.append(field)
            for entry in category.get("athletes") or []:
                if not isinstance(entry, dict):
                    continue
                athlete = entry.get("athlete") or {}
                if not isinstance(athlete, dict):
                    continue
                espn_id = _clean_text(athlete.get("id"))
                display_name = _clean_text(
                    athlete.get("displayName") or athlete.get("fullName") or athlete.get("name")
                )
                if not espn_id and not display_name:
                    continue
                _, stats = get_or_create(espn_id, display_name, team_abbrev)
                if stats is None:
                    continue
                raw_stats = list(entry.get("stats") or [])
                for idx, field in enumerate(fields):
                    if field is None or idx >= len(raw_stats):
                        continue
                    raw = raw_stats[idx]
                    if field == "__c_att__":
                        parts = str(raw).split("/")
                        if len(parts) >= 2:
                            stats["completions"] = _parse_box_number(parts[0])
                            stats["attempts"] = _parse_box_number(parts[1])
                        continue
                    stats[field] = _parse_box_number(raw)

    # Injuries: remember Out/IR statuses; stub entries are created below.
    injury_out = _injury_out_map(summary if isinstance(summary, dict) else {})
    injury_status_by_key = {}
    if isinstance(summary, dict):
        for block in summary.get("injuries") or []:
            if not isinstance(block, dict):
                continue
            for injury in block.get("injuries") or []:
                if not isinstance(injury, dict):
                    continue
                athlete = injury.get("athlete") or {}
                if not isinstance(athlete, dict):
                    continue
                status = _clean_text(injury.get("status"))
                espn_id = _clean_text(athlete.get("id"))
                name = _clean_text(athlete.get("displayName") or athlete.get("fullName"))
                if espn_id:
                    injury_status_by_key[str(espn_id)] = status
                if name:
                    injury_status_by_key[f"name:{normalize_nfl_player_name(name)}"] = status

    _before_injury_ids = {id(s) for s in player_order}
    _seen_injury_entries = set()
    for key, entry in injury_out.items():
        if id(entry) in _seen_injury_entries:
            continue
        _seen_injury_entries.add(id(entry))
        # The same entry is stored under both espn_id and "name:<norm>"
        # keys; process it once (prefer the espn_id form when present).
        if key.startswith("name:") and entry.get("espn_id"):
            continue
        espn_id = entry.get("espn_id") or (None if key.startswith("name:") else key)
        name = entry.get("name")
        # Existing boxscore player? Never create a second stub for them
        # and never clear active_in_boxscore.
        _existing = None
        if espn_id and str(espn_id) in players:
            _existing = players[str(espn_id)]
        elif not espn_id and name and normalize_nfl_player_name(name) in players_by_norm:
            _existing = players_by_norm[normalize_nfl_player_name(name)]
        _, stats = get_or_create(espn_id, name, entry.get("team"))
        if stats is not None and _existing is None and id(stats) not in _before_injury_ids:
            # Injury-only stub: never appeared in the boxscore.
            stats["active_in_boxscore"] = False
        if stats is not None and stats not in player_order:
            player_order.append(stats)
    # Any injury-stub created via get_or_create is already appended; ensure
    # player_order contains every created stats dict exactly once.
    seen_ids = {id(s) for s in player_order}
    for stats in list(players.values()):
        if id(stats) not in seen_ids:
            player_order.append(stats)
            seen_ids.add(id(stats))

    # Fumble-recovery TDs via scoringPlays (raw counts per player), split
    # into own-fumble (already in rushing/receiving TDs by ESPN) and
    # opponent/defensive fumble plays (already in defensive TDs) so the
    # finalize step only adds TDs not already reflected in boxscore columns.
    fumble_counts = {}  # id(stats) -> count (all fumble-recovery TD plays)
    fumble_own_counts = {}  # id(stats) -> own-fumble count
    fumble_opp_counts = {}  # id(stats) -> opponent/defensive count
    if isinstance(summary, dict):
        known_names = [
            (s.get("player_name"), s.get("espn_player_id")) for s in player_order if s.get("player_name")
        ]
        for play in summary.get("scoringPlays") or []:
            if not isinstance(play, dict) or not _is_fumble_recovery_td(play):
                continue
            participants = _scoring_play_participants(play)
            scorer_stats = None
            if participants:
                p_id, p_name = participants[0]
                _, scorer_stats = get_or_create(
                    p_id, p_name,
                    normalize_nfl_team_abbrev((play.get("team") or {}).get("abbreviation"))
                    if isinstance(play.get("team"), dict) else None,
                )
            else:
                p_id, p_name = _scoring_scorer_name_from_text(play.get("text"), known_names)
                if p_name:
                    _, scorer_stats = get_or_create(
                        p_id, p_name,
                        normalize_nfl_team_abbrev((play.get("team") or {}).get("abbreviation"))
                        if isinstance(play.get("team"), dict) else None,
                    )
            if scorer_stats is not None:
                if scorer_stats not in player_order:
                    player_order.append(scorer_stats)
                fumble_counts[id(scorer_stats)] = fumble_counts.get(id(scorer_stats), 0) + 1
                if _is_own_fumble_recovery_td(play):
                    fumble_own_counts[id(scorer_stats)] = fumble_own_counts.get(id(scorer_stats), 0) + 1
                else:
                    fumble_opp_counts[id(scorer_stats)] = fumble_opp_counts.get(id(scorer_stats), 0) + 1

    # Active 0-stat players: ESPN boxscore.players omits players who played
    # snaps without recording a stat (and ESPN summary exposes no
    # rosters/participation cues).  When db_path + game_id are known, pull
    # snap counts read-only from nfl_player_week_stats and resolve every
    # snaps>0 player missing from the boxscore as active with 0 counting
    # stats (or DB stats when present) so settlement returns 0.0, not VOID.
    if db_path is not None and game_id:
        for _db_row in _load_player_snaps_for_game(db_path, game_id):
            if _db_snaps_total(_db_row) <= 0:
                continue
            _db_espn = _clean_text(_db_row.get("espn_id"))
            _db_name = _clean_text(
                _db_row.get("player_display_name") or _db_row.get("player_name")
            )
            _db_norm = normalize_nfl_player_name(_db_name) if _db_name else ""
            _existing = None
            if _db_espn and _db_espn in players:
                _existing = players[_db_espn]
            elif not _db_espn and _db_norm and _db_norm in players_by_norm:
                _existing = players_by_norm[_db_norm]
            if _existing is not None:
                _existing["played_snaps"] = True
                _existing["active_in_boxscore"] = True
                if _db_row.get("player_id") and not _existing.get("player_id"):
                    _existing["player_id"] = _db_row.get("player_id")
                    _existing["gsis_id"] = _db_row.get("player_id")
                if _db_espn and not _existing.get("espn_player_id"):
                    _existing["espn_player_id"] = _db_espn
                    _existing["espn_id"] = _db_espn
                if _db_row.get("position") and not _existing.get("position"):
                    _existing["position"] = _db_row.get("position")
                _apply_db_row_stats(_existing, _db_row)
                continue
            _, _new_stats = get_or_create(
                _db_espn, _db_name,
                _clean_text(_db_row.get("team")),
            )
            if _new_stats is None:
                continue
            _new_stats["played_snaps"] = True
            _new_stats["active_in_boxscore"] = True
            _new_stats["listed_out"] = False
            _new_stats["dnp"] = False
            if _db_row.get("player_id"):
                _new_stats["player_id"] = _db_row.get("player_id")
                _new_stats["gsis_id"] = _db_row.get("player_id")
            if _db_row.get("position") and not _new_stats.get("position"):
                _new_stats["position"] = _db_row.get("position")
            _apply_db_row_stats(_new_stats, _db_row)
            if _new_stats not in player_order:
                player_order.append(_new_stats)

    # Finalize each player: roster ids, defensive/INT de-duplication,
    # fumble extra beyond boxscore TDs, anytime TDs, DNP flags.
    lookup = {}

    def _register_lookup(key, stats_dict):
        if not key:
            return
        key_str = str(key)
        existing = lookup.get(key_str)
        if existing is None or existing is stats_dict:
            lookup[key_str] = stats_dict
            return
        existing_dnp = bool(existing.get("dnp")) or existing.get("active_in_boxscore") is False
        new_dnp = bool(stats_dict.get("dnp")) or stats_dict.get("active_in_boxscore") is False
        # Never let a dnp stub overwrite an active boxscore entry.
        if new_dnp and not existing_dnp:
            return
        lookup[key_str] = stats_dict
    for stats in player_order:
        espn_id = stats.get("espn_player_id")
        if espn_id:
            candidate = _pick_roster_candidate(
                roster_index.get("by_espn", {}).get(str(espn_id)),
                stats.get("team"), None,
            )
            if candidate:
                resolved = _resolved_from_roster(candidate)
                stats["player_id"] = resolved["player_id"]
                stats["gsis_id"] = resolved["gsis_id"]
                if not stats.get("position"):
                    stats["position"] = resolved["position"]
                if not stats.get("team"):
                    stats["team"] = resolved["team"]
        elif stats.get("player_name"):
            resolved = _resolve_player_by_name(
                stats["player_name"], stats.get("team"), None, roster_index,
            )
            if resolved:
                stats["player_id"] = resolved["player_id"]
                stats["gsis_id"] = resolved["gsis_id"]
                stats["espn_player_id"] = resolved["espn_player_id"]
                stats["espn_id"] = resolved["espn_id"]
                if not stats.get("position"):
                    stats["position"] = resolved["position"]

        # defensiveTouchdowns already includes kick/punt return TDs and
        # INT-return TDs.  Keep stats["defensive_tds"] as the max for
        # existing callers, but anytime_tds below deduplicates returns:
        #   return_and_int = kick + punt + interception TDs
        #   extra_defensive = max(0, defensive_raw - return_and_int)
        defensive_raw = int(stats.get("defensive_tds_raw") or 0)
        interception_tds = int(stats.get("interception_tds") or 0)
        defensive = max(defensive_raw, interception_tds)
        stats["defensive_tds"] = defensive

        return_and_int_tds = (
            int(stats.get("kick_return_tds") or 0)
            + int(stats.get("punt_return_tds") or 0)
            + interception_tds
        )
        extra_defensive_tds = max(0, defensive_raw - return_and_int_tds)
        stats["extra_defensive_tds"] = extra_defensive_tds
        stats["return_and_int_tds"] = return_and_int_tds

        raw_fumbles = fumble_counts.get(id(stats), 0)
        stats["fumble_recovery_scoring_plays"] = raw_fumbles
        # Own-fumble TDs are already inside rushing/receiving TDs;
        # opponent/defensive fumble TDs are already inside defensive_raw.
        # Only fumble TDs beyond those pools are added.
        own_raw = fumble_own_counts.get(id(stats), 0)
        opp_raw = fumble_opp_counts.get(id(stats), 0)
        stats["fumble_recovery_own_scoring_plays"] = own_raw
        stats["fumble_recovery_opp_scoring_plays"] = opp_raw
        rush_rec_tds = int(stats.get("rushing_tds") or 0) + int(stats.get("receiving_tds") or 0)
        own_extra = max(0, own_raw - rush_rec_tds) if own_raw else 0
        opp_extra = max(0, opp_raw - defensive_raw) if opp_raw else 0
        stats["fumble_recovery_tds"] = int(own_extra + opp_extra)

        stats["anytime_tds"] = (
            int(stats.get("rushing_tds") or 0)
            + int(stats.get("receiving_tds") or 0)
            + return_and_int_tds
            + extra_defensive_tds
            + int(stats["fumble_recovery_tds"])
        )
        _db_anytime = stats.get("_db_anytime_tds")
        if _db_anytime is not None:
            try:
                stats["anytime_tds"] = max(
                    int(stats["anytime_tds"]), int(_db_anytime)
                )
            except (TypeError, ValueError):
                pass

        injury_key_espn = str(stats["espn_player_id"]) if stats.get("espn_player_id") else None
        injury_status = (
            injury_status_by_key.get(injury_key_espn)
            or (not injury_key_espn and injury_status_by_key.get(f"name:{stats.get('norm_name')}"))
        )
        stats["injury_status"] = injury_status
        all_zero = all(int(stats.get(f) or 0) == 0 for f in _COUNTING_STAT_FIELDS)
        is_out = injury_status in ("Out", "Injured Reserve")
        if (not all_zero) or stats.get("played_snaps"):
            # Played in the game (counting stats or DB snaps): never
            # listed-out/DNP even if the current injuries block says Out.
            stats["listed_out"] = False
            stats["dnp"] = False
        else:
            # Reserve Zero behavior: all-zero AND Out/IR -> listed out.
            stats["listed_out"] = bool(is_out)
            stats["dnp"] = bool(stats["listed_out"] or not stats.get("active_in_boxscore"))

        # Registration keys: espn_id, gsis_id, normalized name.  A dnp stub
        # must never overwrite an active entry under any key.
        if stats.get("espn_id"):
            _register_lookup(str(stats["espn_id"]), stats)
        if stats.get("espn_player_id"):
            _register_lookup(str(stats["espn_player_id"]), stats)
        if stats.get("gsis_id"):
            _register_lookup(str(stats["gsis_id"]), stats)
        if stats.get("norm_name"):
            _register_lookup(stats["norm_name"], stats)
    return lookup


def fetch_espn_nfl_player_boxscores(event_ids, db_path=None, roster_map=None, **kwargs):
    """
    Fetch ESPN summaries for ``event_ids`` and parse each boxscore.

    Returns ``{espn_event_id: boxscore_lookup}`` (see
    :func:`parse_espn_nfl_player_boxscore` for the lookup shape).
    """
    ids = _normalize_event_ids(event_ids)
    if not ids:
        return {}
    if roster_map is None and not kwargs.get("skip_roster_load"):
        roster_map = _load_roster_records(db_path)
    payloads = fetch_espn_nfl_event_details(ids)
    _game_id_param = kwargs.get("game_id") or kwargs.get("game_ids")
    out = {}
    for eid, payload in zip(ids, payloads or []):
        out[eid] = {}
        if not isinstance(payload, dict):
            continue
        header = payload.get("header") or {}
        if not isinstance(header, dict):
            continue
        event_keys = [header.get("id"), payload.get("id"), payload.get("eventId")]
        event_keys.extend(c.get("id") for c in header.get("competitions") or [] if isinstance(c, dict))
        if any(str(key) != str(eid) for key in event_keys if key):
            continue
        # An injury block or DB rows alone cannot prove a boxscore loaded.
        if not any(entry.get("athlete") and entry.get("stats")
                   for team in _boxscore_players_list(payload) if isinstance(team, dict)
                   for category in team.get("statistics") or [] if isinstance(category, dict)
                   for entry in category.get("athletes") or [] if isinstance(entry, dict)):
            continue
        _gid = None
        if isinstance(_game_id_param, dict):
            _gid = _game_id_param.get(eid) or _game_id_param.get(str(eid))
        elif isinstance(_game_id_param, str):
            _gid = _game_id_param
        try:
            out[eid] = parse_espn_nfl_player_boxscore(
                payload, roster_map=roster_map, db_path=db_path, game_id=_gid,
            )
        except (TypeError, ValueError, AttributeError, OverflowError):
            continue
    return out


_AMBIGUOUS_PLAYER = object()


def _find_boxscore_stats(boxscore_lookup, player_id=None, espn_id=None, player_name=None):
    """Require a unique identity and reject contradictory explicit IDs."""
    if isinstance(boxscore_lookup, pd.DataFrame):
        boxscore_lookup = boxscore_lookup.to_dict("records")
    if isinstance(boxscore_lookup, dict):
        items = boxscore_lookup.items()
    elif isinstance(boxscore_lookup, (list, tuple)):
        items = ((None, row) for row in boxscore_lookup)
    else:
        return None
    norm = normalize_nfl_player_name(player_name) if player_name else ""
    matches, names = {}, {}
    for key, row in items:
        if not isinstance(row, dict):
            continue
        exact = conflict = False
        for wanted, fields in ((player_id, ("player_id", "gsis_id")),
                               (espn_id, ("espn_id", "espn_player_id"))):
            if wanted is None:
                continue
            ids = {str(row[f]) for f in fields if _clean_text(row.get(f))}
            exact |= str(wanted) in ids or str(wanted) == str(key)
            conflict |= bool(ids - {str(wanted)})
        if exact:
            if conflict:
                return _AMBIGUOUS_PLAYER
            matches[id(row)] = row
        elif norm and any(normalize_nfl_player_name(value) == norm for value in (
                key, row.get("norm_name"), row.get("normalized_name"), row.get("player_name"),
                row.get("display_name"), row.get("player_display_name")) if _clean_text(value)):
            names[id(row)] = _AMBIGUOUS_PLAYER if conflict else row
    found = matches or names
    if len(found) > 1:
        return _AMBIGUOUS_PLAYER
    return next(iter(found.values()), None)


def _find_db_snap_row(db_path, game_id, player_id=None, espn_id=None, player_name=None):
    rows = _load_player_snaps_for_game(db_path, game_id)
    return _find_boxscore_stats(rows, player_id, espn_id, player_name)


def extract_player_prop_actual(boxscore_lookup, prop_type, player_id=None,
                               espn_id=None, player_name=None, game_id=None,
                               db_path=None, **kwargs):
    """
    Settlement actual for one player prop from a boxscore lookup.

    Returns ``{"actual": float | None, "dnp": bool, "stats": dict | None}``.
    An active player with a genuine 0-yard game returns ``actual=0.0``,
    ``dnp=False``; a listed-out/DNP player (or a player absent from the
    boxscore entirely) returns ``actual=None``, ``dnp=True``.

    With ``db_path`` + ``game_id``, a player absent from ESPN's boxscore
    who nevertheless played snaps in ``nfl_player_week_stats`` (read-only)
    resolves as active ``0.0`` instead of VOID.  Without ``db_path``,
    truly unknown/unlisted players keep returning VOID.
    """
    if player_id is None:
        player_id = kwargs.get("gsis_id")
    if espn_id is None:
        espn_id = kwargs.get("espn_player_id")
    if player_name is None:
        player_name = kwargs.get("name") or kwargs.get("display_name")
    if game_id is None:
        game_id = kwargs.get("game_id")
    if db_path is None:
        db_path = kwargs.get("db_path")

    stats = _find_boxscore_stats(boxscore_lookup, player_id, espn_id, player_name)

    if stats is _AMBIGUOUS_PLAYER:
        return {"actual": None, "dnp": False, "stats": None}
    if stats is not None:
        stats = dict(stats)
        for key in _COUNTING_STAT_FIELDS:
            if stats.get(key) is not None and _parse_float(stats[key]) is None:
                return {"actual": None, "dnp": False, "stats": stats}
    # DB snap fallback: played snaps but omitted from ESPN boxscore.players.
    if db_path is not None and game_id:
        _needs_db = stats is None
        if stats is not None:
            _sz = all(not _parse_float(stats.get(f)) for f in _COUNTING_STAT_FIELDS)
            _needs_db = bool(
                _sz
                and not stats.get("played_snaps")
                and (
                    stats.get("dnp")
                    or stats.get("listed_out")
                    or stats.get("active_in_boxscore") is False
                )
            )
        if _needs_db:
            _row = _find_db_snap_row(db_path, game_id, player_id, espn_id, player_name)
            if _row is _AMBIGUOUS_PLAYER:
                return {"actual": None, "dnp": False, "stats": None}
            if _row is not None and _db_snaps_total(_row) > 0:
                if stats is None or not stats.get("played_snaps"):
                    _display = _clean_text(
                        _row.get("player_display_name") or _row.get("player_name")
                    ) or player_name
                    stats = _new_player_stats(
                        _clean_text(_row.get("espn_id")) or espn_id,
                        _display,
                        _clean_text(_row.get("team")),
                    )
                    if _row.get("player_id"):
                        stats["player_id"] = _row.get("player_id")
                        stats["gsis_id"] = _row.get("player_id")
                    if _row.get("position"):
                        stats["position"] = _row.get("position")
                    _apply_db_row_stats(stats, _row)
                    # Compute anytime from DB-filled categories / DB anytime.
                    _def_raw = int(stats.get("defensive_tds_raw") or 0)
                    _int_tds = int(stats.get("interception_tds") or 0)
                    stats["defensive_tds"] = max(_def_raw, _int_tds)
                    _rai = (
                        int(stats.get("kick_return_tds") or 0)
                        + int(stats.get("punt_return_tds") or 0)
                        + _int_tds
                    )
                    stats["anytime_tds"] = (
                        int(stats.get("rushing_tds") or 0)
                        + int(stats.get("receiving_tds") or 0)
                        + _rai
                        + max(0, _def_raw - _rai)
                    )
                    if stats.get("_db_anytime_tds") is not None:
                        stats["anytime_tds"] = max(
                            stats["anytime_tds"], int(stats["_db_anytime_tds"])
                        )
                stats["played_snaps"] = True
                stats["active_in_boxscore"] = True
                stats["listed_out"] = False
                stats["dnp"] = False

    if stats is None:
        return {"actual": None, "dnp": True, "stats": None}

    field = _PROP_ACTUAL_FIELDS.get(prop_type)
    if field is None:
        # Tolerate raw stat-field names / case variants.
        key = str(prop_type or "").strip().lower().replace(" ", "_")
        field = key if key in stats else None
    if field is None:
        return {"actual": None, "dnp": bool(stats.get("dnp")), "stats": stats}

    all_zero = all(not _parse_float(stats.get(f)) for f in _COUNTING_STAT_FIELDS)
    if (not all_zero) or stats.get("played_snaps"):
        # Any counting stat (or DB snaps) proves the player played.
        dnp = False
    else:
        dnp = bool(
            stats.get("dnp")
            or (stats.get("listed_out") and all_zero)
            or stats.get("active_in_boxscore") is False
        )
    if dnp:
        return {"actual": None, "dnp": True, "stats": stats}
    value = stats.get(field)
    try:
        actual = float(value) if value is not None else None
    except (TypeError, ValueError):
        actual = None
    return {"actual": actual, "dnp": False, "stats": stats}
