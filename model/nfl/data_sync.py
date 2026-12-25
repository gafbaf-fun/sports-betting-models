"""
Download nflverse NFL datasets and load them into ``data/nfl_model.db``.

The cache lives in ``config.NFL_CACHE_DIR`` (``data/nfl_cache``). Historical
season files are reused once they exist; ``games.csv`` and the in-progress
season honor a TTL (default 6 hours) unless ``--refresh-current`` is set.
``--offline`` never opens a network connection.

Spread sign
-----------
nflverse ``games.csv`` stores ``spread_line`` **positive when the home team is
favored**. ``nfl_games.spread_line`` uses the sportsbook home-spread convention
(negative = home favored, matching ESPN DraftKings). :func:`ingest_games`
negates the nflverse value before upserting.

Play-by-play quirks (see ``data/nfl_cache/SCHEMA_REPORT.md``)
-------------------------------------------------------------
* Scrimmage plays: ``play == 1``, non-null ``epa`` / ``posteam`` / ``defteam``,
  and not an aborted play, kneel, spike, two-point attempt, or dead-ball
  ``no_play`` (pre-snap penalty with ``pass == 0`` and ``rush == 0``).
* Neutral ``pass_rate`` is passes divided by pass-or-rush plays in that window.
* A lost fumble is charged to the team that lost it (the returner on a muff or
  an interception return), not blindly to ``posteam``. A self-recovered first
  fumble yields to a later lost fumble on the same play; a play with two lost
  fumbles counts both. The recovery is forced to the other team whenever the
  recorded recoverer is missing or is the fumbler, so ``fumbles_lost`` matches
  the opponent's ``fumbles_recovered``. Interceptions stay on ``posteam`` /
  ``defteam``.
* Efficiency rates use plays with ``wp`` in ``[0.05, 0.95]``. A team-game with
  fewer than 10 such plays falls back to all of that team's scrimmage plays.
* Special-teams EPA uses ``special == 1`` (field goals, extra points, kickoffs,
  and punts). ``special_teams_play == 1`` drops field goals and is not used.
* QB scrambles have ``qb_dropback == 1`` but ``passer_player_id`` is null; the
  rusher id is credited.

Pro-Football-Reference is not contacted. :func:`fetch_pfr_fallback_stub` is the
plug-in point if an nflverse release is ever removed.
"""
from __future__ import annotations

import argparse
import math
import os
import re
import shutil
import sqlite3
import sys
import time
import unicodedata
import urllib.error
import urllib.request

import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
import config  # noqa: E402
from model.nfl.config import NFL_TRAINING_START_SEASON, normalize_nfl_team_abbrev  # noqa: E402
from model.nfl import database as nfl_db  # noqa: E402

NFLVERSE_RELEASE = "https://github.com/nflverse/nflverse-data/releases/download"
GAMES_URL = f"{NFLVERSE_RELEASE}/schedules/games.csv"
DEFAULT_TTL_HOURS = 6.0
GARBAGE_WP_LOW = 0.05
GARBAGE_WP_HIGH = 0.95
NEUTRAL_WP_LOW = 0.20
NEUTRAL_WP_HIGH = 0.80
MIN_EFFICIENCY_PLAYS = 10
# Designed rushes and qb-week rows: listed starters, or anyone with this many dropbacks.
MIN_QB_DROPBACKS = 3
_USER_AGENT = "bettingapp-nfl-data-sync/1.0"

# nflverse games.csv publishes the home margin line; the DB stores the home
# team's sportsbook spread (sign flipped).
_GAMES_TEXT_COLS = (
    "game_id", "game_type", "gameday", "gametime", "weekday",
    "home_team", "away_team", "roof", "surface", "stadium", "location",
    "home_qb_id", "home_qb_name", "away_qb_id", "away_qb_name",
    "home_coach", "away_coach", "espn_event_id",
)
_GAMES_INT_COLS = (
    "season", "week", "home_score", "away_score", "result", "total",
    "overtime", "home_rest", "away_rest", "div_game",
)
_GAMES_FLOAT_COLS = (
    "home_moneyline", "away_moneyline", "spread_line",
    "home_spread_odds", "away_spread_odds", "total_line",
    "over_odds", "under_odds", "temp", "wind",
)
_ROOF_CANON = {
    "outdoor": "outdoors",
    "outdoors": "outdoors",
    "dome": "dome",
    "closed": "closed",
    "open": "open",
}
_LOCATION_CANON = {"home": "Home", "neutral": "Neutral"}

PBP_COLUMNS = (
    "game_id", "season", "week", "home_team", "away_team", "posteam", "defteam",
    "play", "epa", "qb_epa", "aborted_play", "qb_kneel", "qb_spike", "wp",
    "pass", "rush", "down", "success", "yards_gained",
    "drive_inside20", "fixed_drive", "fixed_drive_result",
    "sack", "qb_dropback", "qb_scramble", "special", "special_teams_play",
    "interception", "fumble_lost", "qtr", "home_score", "away_score",
    "fumbled_1_team", "fumble_recovery_1_team", "fumbled_2_team", "fumble_recovery_2_team",
    "passer_player_id", "passer_player_name", "rusher_player_id", "rusher_player_name",
    "pass_attempt", "complete_pass", "passing_yards", "pass_touchdown",
    "cpoe", "air_yards", "play_type", "two_point_attempt",
)
_PBP_FLAGS = (
    "play", "aborted_play", "qb_kneel", "qb_spike", "pass", "rush", "sack",
    "qb_dropback", "qb_scramble", "special", "special_teams_play",
    "interception", "fumble_lost", "pass_attempt", "complete_pass", "pass_touchdown",
    "drive_inside20", "two_point_attempt",
)
_FUMBLE_TEAM_COLS = (
    "fumbled_1_team", "fumble_recovery_1_team", "fumbled_2_team", "fumble_recovery_2_team",
)
_TEAM_STAT_COLS = (
    "game_id", "season", "week", "team", "opponent", "is_home", "plays",
    "off_epa_per_play", "def_epa_per_play",
    "off_pass_epa", "def_pass_epa", "off_rush_epa", "def_rush_epa",
    "early_down_off_epa", "early_down_def_epa",
    "off_success_rate", "def_success_rate",
    "off_explosive_rate", "def_explosive_rate",
    "off_rz_td_rate", "def_rz_td_rate",
    "off_sack_rate", "def_sack_rate", "st_epa",
    "off_turnovers", "def_turnovers",
    "fumbles_lost", "fumbles_recovered",
    "interceptions_thrown", "interceptions_forced",
    "pass_rate", "neutral_plays", "points_scored", "points_allowed",
)
_QB_STAT_COLS = (
    "game_id", "season", "week", "team", "player_id", "player_name",
    "dropbacks", "attempts", "completions", "pass_yards",
    "pass_tds", "interceptions", "sacks",
    "pass_epa_per_play", "rush_epa_per_play", "total_qb_epa",
    "cpoe", "air_yards_per_att", "is_starter",
)
_PLAYER_WEEK_COLS = (
    "game_id", "season", "week", "season_type", "player_id", "player_name",
    "player_display_name", "position", "position_group", "team", "opponent",
    "espn_id", "pfr_id",
    "completions", "attempts", "passing_yards", "passing_tds", "interceptions",
    "sacks_suffered", "passing_air_yards", "passing_yards_after_catch",
    "passing_epa", "passing_cpoe", "pacr",
    "carries", "rushing_yards", "rushing_tds", "rushing_fumbles_lost",
    "rushing_first_downs", "rushing_epa",
    "targets", "receptions", "receiving_yards", "receiving_tds",
    "receiving_fumbles_lost", "receiving_air_yards", "receiving_yards_after_catch",
    "receiving_first_downs", "receiving_epa", "racr", "target_share",
    "air_yards_share", "wopr",
    "anytime_tds", "special_teams_tds",
    "offense_snaps", "offense_pct", "st_snaps", "st_pct",
    "ngs_avg_time_to_throw", "ngs_cpoe", "ngs_aggressiveness",
    "ngs_rush_yards_over_expected", "ngs_pct_8_defenders",
    "ngs_avg_separation", "ngs_avg_cushion", "ngs_avg_yac_above_exp",
)
_ROSTER_MAP_COLS = (
    "season", "gsis_id", "espn_id", "pfr_id", "full_name", "norm_name",
    "position", "team", "depth_chart_position",
)
# Offensive prop-eligible positions kept even with all-zero counting stats.
_PLAYER_ELIGIBLE_POSITIONS = ("QB", "RB", "FB", "WR", "TE")
_PLAYER_NONZERO_COLS = (
    "attempts", "carries", "targets", "receptions", "passing_yards",
    "rushing_yards", "receiving_yards", "rushing_tds", "receiving_tds",
)
_NAME_SUFFIXES = {"jr", "sr", "ii", "iii", "iv", "v"}
_NGS_KINDS = ("passing", "rushing", "receiving")
_COUNT_TABLES = (
    "nfl_games", "nfl_team_week_stats", "nfl_qb_week_stats", "nfl_injuries",
    "nfl_odds_snapshots", "nfl_predictions",
    "nfl_player_week_stats", "nfl_player_roster_map", "nfl_prop_snapshots",
    "nfl_prop_predictions",
)
# Known closing lines after the nflverse -> sportsbook sign flip.
_KNOWN_SPREADS = {
    2020: {"2020_01_HOU_KC": -9.5, "2020_01_IND_JAX": 7.0},
}


class PFRFallbackUnavailableError(RuntimeError):
    """Raised when a Pro-Football-Reference fallback is requested but not wired.

    Normal nflverse sync never raises this and never calls PFR. Catch it only
    after an nflverse release endpoint has been removed, then supply a
    throttled PFR client in place of :func:`fetch_pfr_fallback_stub`.
    """


def fetch_pfr_fallback_stub(dataset, season=None, **kwargs):
    """Plug-in boundary for a throttled Pro-Football-Reference fallback.

    Parameters
    ----------
    dataset:
        Logical dataset name (``"games"``, ``"pbp"``, ``"injuries"``, ...).
    season:
        Season year for a seasonal file, or ``None`` for ``games.csv``.

    Raises
    ------
    PFRFallbackUnavailableError
        Always. This stub does not open a connection to PFR. Replace it with a
        rate-limited fetcher only if nflverse drops the corresponding release.
    """
    raise PFRFallbackUnavailableError(
        f"PFR fallback is not implemented for dataset={dataset!r} season={season!r}. "
        "Sync uses nflverse releases only and does not request Pro-Football-Reference. "
        "Plug a throttled client into fetch_pfr_fallback_stub if an endpoint is removed."
    )


# ---------------------------------------------------------------------------
# Cache
# ---------------------------------------------------------------------------
def _season_urls(season, include_players=True):
    season = int(season)
    urls = [
        (f"play_by_play_{season}.parquet", f"{NFLVERSE_RELEASE}/pbp/play_by_play_{season}.parquet"),
        (f"stats_team_week_{season}.parquet", f"{NFLVERSE_RELEASE}/stats_team/stats_team_week_{season}.parquet"),
        (f"injuries_{season}.parquet", f"{NFLVERSE_RELEASE}/injuries/injuries_{season}.parquet"),
        (f"roster_{season}.parquet", f"{NFLVERSE_RELEASE}/rosters/roster_{season}.parquet"),
        (f"depth_charts_{season}.parquet", f"{NFLVERSE_RELEASE}/depth_charts/depth_charts_{season}.parquet"),
    ]
    if include_players:
        urls.extend([
            (f"stats_player_week_{season}.parquet", f"{NFLVERSE_RELEASE}/stats_player/stats_player_week_{season}.parquet"),
            (f"snap_counts_{season}.parquet", f"{NFLVERSE_RELEASE}/snap_counts/snap_counts_{season}.parquet"),
        ])
    return tuple(urls)


def _player_season_urls(season):
    season = int(season)
    return (
        (f"stats_player_week_{season}.parquet", f"{NFLVERSE_RELEASE}/stats_player/stats_player_week_{season}.parquet"),
        (f"snap_counts_{season}.parquet", f"{NFLVERSE_RELEASE}/snap_counts/snap_counts_{season}.parquet"),
        (f"roster_{season}.parquet", f"{NFLVERSE_RELEASE}/rosters/roster_{season}.parquet"),
    )


def _ngs_urls():
    return tuple(
        (f"ngs_{kind}.parquet", f"{NFLVERSE_RELEASE}/nextgen_stats/ngs_{kind}.parquet")
        for kind in _NGS_KINDS
    )


def iter_cache_targets(seasons, include_players=True, players_only=False):
    """Yield ``(filename, url, season_or_none)`` for games.csv and each season.

    ``season`` is ``None`` for ``games.csv`` and the combined NGS files (always
    treated as rolling files). Player-season files (``stats_player_week``,
    ``snap_counts``, ``roster``) and the NGS files are included by default;
    ``players_only=True`` yields only the player/roster/NGS targets (no
    ``games.csv``, play-by-play, team stats, injuries, or depth charts).
    """
    if players_only:
        include_players = True
    if not players_only:
        yield ("games.csv", GAMES_URL, None)
    for season in seasons:
        if players_only:
            urls = _player_season_urls(season)
        else:
            urls = _season_urls(season, include_players=include_players)
        for filename, url in urls:
            yield (filename, url, int(season))
    if include_players:
        for filename, url in _ngs_urls():
            yield (filename, url, None)


def _nonempty(path):
    return os.path.isfile(path) and os.path.getsize(path) > 0


def _cache_decision(path, rolling, force, offline, refresh_current, ttl_hours):
    """Return ``('download'|'skip'|'missing', reason)``."""
    exists = _nonempty(path)
    if offline:
        return ("skip", "offline") if exists else ("missing", "offline and file is not cached")
    if not exists:
        return ("download", "missing or empty")
    if rolling:
        if force or refresh_current:
            return ("download", "refresh")
        age_hours = (time.time() - os.path.getmtime(path)) / 3600.0
        if age_hours >= float(ttl_hours):
            return ("download", f"stale ({age_hours:.1f}h >= {ttl_hours}h)")
        return ("skip", f"fresh ({age_hours:.1f}h < {ttl_hours}h)")
    if force:
        return ("download", "force")
    return ("skip", "historical season already cached")


def _download_atomic(url, dest):
    """Stream ``url`` to ``dest`` via a same-directory temp file, then replace.

    Does not call :func:`fetch_pfr_fallback_stub`. A missing nflverse release
    surfaces as ``urllib.error.HTTPError`` so a caller can decide to plug in PFR.
    """
    os.makedirs(os.path.dirname(os.path.abspath(dest)), exist_ok=True)
    tmp = dest + ".part"
    try:
        req = urllib.request.Request(url, headers={"User-Agent": _USER_AGENT})
        with urllib.request.urlopen(req, timeout=180) as resp, open(tmp, "wb") as out:
            headers = getattr(resp, "headers", None)
            raw_len = (headers.get("Content-Length") or headers.get("content-length")) if headers is not None else None
            expected_len = None
            if raw_len is not None:
                try:
                    parsed_len = int(str(raw_len).strip())
                    if parsed_len >= 0:
                        expected_len = parsed_len
                except (TypeError, ValueError):
                    expected_len = None
            bytes_read = 0
            while True:
                chunk = resp.read(1024 * 1024)
                if not chunk:
                    break
                out.write(chunk)
                bytes_read += len(chunk)
        if expected_len is not None and bytes_read != expected_len:
            raise OSError(f"Incomplete download from {url}: got {bytes_read} of {expected_len} bytes")
        if not _nonempty(tmp):
            raise OSError(f"Downloaded empty file from {url}")
        os.replace(tmp, dest)
    finally:
        if os.path.exists(tmp):
            try:
                os.remove(tmp)
            except OSError:
                pass


def sync_nflverse_cache(cache_dir=None, seasons=None, current_season=None, force=False,
                        offline=False, ttl_hours=DEFAULT_TTL_HOURS, refresh_current=False,
                        include_players=True, players_only=False):
    """Download nflverse files into ``cache_dir``, skipping work the TTL allows.

    Completed seasons (``season < current_season``) are not re-downloaded when
    the cached file exists and is non-empty, unless ``force`` is set. ``games.csv``
    and ``current_season`` files skip the network when ``offline`` is set or the
    file is younger than ``ttl_hours`` (default 6). ``refresh_current`` ignores
    the TTL for those rolling files. ``offline`` wins over ``force`` and never
    opens a socket. Writes are atomic (temp file + ``os.replace``).

    Returns a list of ``{file, path, action, reason}`` dicts. Raises
    ``FileNotFoundError`` when a required file is missing and cannot be fetched
    (offline, or the cache is empty).
    """
    cache_dir = cache_dir or config.NFL_CACHE_DIR
    os.makedirs(cache_dir, exist_ok=True)
    if seasons is None:
        seasons = _default_seasons()
    seasons = sorted({int(s) for s in seasons})
    if current_season is None:
        current_season = int(config.NFL_CURRENT_SEASON_YEAR)
    else:
        current_season = int(current_season)

    report = []
    for filename, url, season in iter_cache_targets(
        seasons, include_players=include_players, players_only=players_only
    ):
        path = os.path.join(cache_dir, filename)
        rolling = season is None or season >= current_season
        action, reason = _cache_decision(path, rolling, force, offline, refresh_current, ttl_hours)
        if action == "missing":
            raise FileNotFoundError(f"{filename} is not in {cache_dir} ({reason}). url={url}")
        if action == "download":
            try:
                _download_atomic(url, path)
            except urllib.error.HTTPError as exc:
                # Intentionally do not call fetch_pfr_fallback_stub here.
                raise FileNotFoundError(
                    f"nflverse download failed for {filename} ({exc.code}). "
                    "PFR fallback is not invoked by normal sync; see fetch_pfr_fallback_stub."
                ) from exc
            action_label = "downloaded"
        else:
            action_label = "skipped"
        report.append({"file": filename, "path": path, "action": action_label, "reason": reason})
    return report


# ---------------------------------------------------------------------------
# Shared coercions
# ---------------------------------------------------------------------------
def _default_seasons():
    current = int(config.NFL_CURRENT_SEASON_YEAR)
    start = int(NFL_TRAINING_START_SEASON)
    if current < start:
        return [current]
    return list(range(start, current + 1))


def _parse_seasons(text):
    seasons = []
    for part in str(text).split(","):
        part = part.strip()
        if not part:
            continue
        if "-" in part:
            left, right = part.split("-", 1)
            seasons.extend(range(int(left), int(right) + 1))
        else:
            seasons.append(int(part))
    if not seasons:
        raise argparse.ArgumentTypeError(f"No seasons in {text!r}")
    return sorted(set(seasons))


def _is_missing(value):
    if value is None:
        return True
    try:
        missing = pd.isna(value)
    except (TypeError, ValueError):
        return False
    if isinstance(missing, (bool, np.bool_)):
        return bool(missing)
    return False


def _int_or_none(value):
    if _is_missing(value):
        return None
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(number):
        return None
    return int(number)


def _float_or_none(value):
    if _is_missing(value):
        return None
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(number):
        return None
    return number


def _text_or_none(value):
    if _is_missing(value):
        return None
    if isinstance(value, pd.Timestamp):
        return value.isoformat()
    text = str(value).strip()
    return text or None


def _id_or_none(value):
    text = _text_or_none(value)
    if text is None:
        return None
    if text.endswith(".0") and text.replace(".", "", 1).isdigit():
        text = text[:-2]
    return text


def _norm_team_value(value):
    text = _text_or_none(value)
    if text is None:
        return None
    return normalize_nfl_team_abbrev(text) or text.upper()


def _espn_event_id(value):
    if _is_missing(value):
        return None
    number = _float_or_none(value)
    if number is not None and float(number).is_integer():
        return str(int(number))
    return _text_or_none(value)


def _norm_roof(value):
    text = _text_or_none(value)
    if text is None:
        return None
    key = text.lower()
    return _ROOF_CANON.get(key, key)


def _norm_location(value):
    text = _text_or_none(value)
    if text is None:
        return None
    return _LOCATION_CANON.get(text.lower(), text)


def _resolve_cache(cache_dir):
    cache_dir = cache_dir or config.NFL_CACHE_DIR
    return cache_dir


# ---------------------------------------------------------------------------
# Games
# ---------------------------------------------------------------------------
def ingest_games(cache_dir, seasons, conn=None, db_path=None):
    """Load ``games.csv`` for ``seasons`` into ``nfl_games``.

    Negates nflverse ``spread_line`` (home-favored positive -> sportsbook
    home spread negative), strips ``surface``, normalizes ``roof`` / ``location``
    and team abbreviations, and maps ``espn`` onto ``espn_event_id``.
    """
    cache_dir = _resolve_cache(cache_dir)
    path = os.path.join(cache_dir, "games.csv")
    if not _nonempty(path):
        raise FileNotFoundError(f"games.csv not found in {cache_dir}")
    seasons = [int(s) for s in seasons]
    raw = pd.read_csv(path, low_memory=False)
    if "espn" in raw.columns and "espn_event_id" not in raw.columns:
        raw = raw.rename(columns={"espn": "espn_event_id"})
    raw["season"] = pd.to_numeric(raw.get("season"), errors="coerce")
    raw = raw[raw["season"].isin(seasons)].copy()
    if raw.empty:
        return 0
    raw = raw.drop_duplicates(subset=["game_id"], keep="last")

    frame = pd.DataFrame({"game_id": raw["game_id"].map(_text_or_none)})
    frame = frame[frame["game_id"].notna()].copy()
    raw = raw.loc[frame.index]

    for col in _GAMES_INT_COLS:
        if col == "season":
            frame[col] = raw["season"].map(_int_or_none)
        elif col in raw.columns:
            frame[col] = raw[col].map(_int_or_none)
        else:
            frame[col] = None
    for col in _GAMES_FLOAT_COLS:
        if col not in raw.columns:
            frame[col] = None
            continue
        nums = pd.to_numeric(raw[col], errors="coerce")
        if col == "spread_line":
            # CRITICAL: nflverse +spread means home favored. Store the negative.
            nums = -nums
        frame[col] = nums.map(_float_or_none)
    for col in _GAMES_TEXT_COLS:
        if col == "game_id":
            continue
        if col not in raw.columns:
            frame[col] = None
            continue
        if col in ("home_team", "away_team"):
            frame[col] = raw[col].map(_norm_team_value)
        elif col in ("home_qb_id", "away_qb_id"):
            frame[col] = raw[col].map(_id_or_none)
        elif col == "espn_event_id":
            frame[col] = raw[col].map(_espn_event_id)
        elif col == "surface":
            frame[col] = raw[col].map(_text_or_none)
        elif col == "roof":
            frame[col] = raw[col].map(_norm_roof)
        elif col == "location":
            frame[col] = raw[col].map(_norm_location)
        else:
            frame[col] = raw[col].map(_text_or_none)
    frame = frame.dropna(subset=["game_id"])
    return nfl_db.upsert_games(frame, conn=conn, db_path=db_path)


# ---------------------------------------------------------------------------
# Play-by-play aggregation
# ---------------------------------------------------------------------------
def _prepare_pbp(pbp_df):
    """Copy ``pbp_df`` and coerce the columns the aggregations rely on."""
    df = pbp_df.copy()
    if "game_id" not in df.columns:
        df["game_id"] = pd.NA
    df["game_id"] = df["game_id"].map(_text_or_none)
    for col in ("posteam", "defteam", "home_team", "away_team", *_FUMBLE_TEAM_COLS):
        if col not in df.columns:
            df[col] = pd.NA
        df[col] = df[col].map(_norm_team_value)
    if "play_type" not in df.columns:
        df["play_type"] = pd.NA
    df["play_type"] = df["play_type"].map(_text_or_none)
    for col in ("passer_player_id", "rusher_player_id"):
        if col not in df.columns:
            df[col] = pd.NA
        df[col] = df[col].map(_id_or_none)
    for col in ("passer_player_name", "rusher_player_name", "fixed_drive_result"):
        if col not in df.columns:
            df[col] = pd.NA
        df[col] = df[col].map(_text_or_none)
    for col in _PBP_FLAGS:
        if col not in df.columns:
            df[col] = 0
        df[col] = pd.to_numeric(df[col], errors="coerce").fillna(0)
    for col in ("epa", "qb_epa", "wp", "down", "success", "yards_gained", "qtr",
                "home_score", "away_score", "season", "week", "fixed_drive",
                "cpoe", "air_yards", "passing_yards"):
        if col not in df.columns:
            df[col] = np.nan
        df[col] = pd.to_numeric(df[col], errors="coerce")
    return df


def _scrimmage_mask(df):
    """Canonical scrimmage plays used for EPA, success rates, and pass rate.

    Dead-ball ``no_play`` rows (false start, delay of game) have neither a pass
    nor a rush and are left out so ``pass_rate`` is passes over pass-or-rush plays.
    """
    dead_ball = (df["play_type"] == "no_play") & (df["pass"] != 1) & (df["rush"] != 1)
    return (
        (df["play"] == 1)
        & df["epa"].notna()
        & df["posteam"].notna()
        & df["defteam"].notna()
        & (df["aborted_play"] != 1)
        & (df["qb_kneel"] != 1)
        & (df["qb_spike"] != 1)
        & (df["two_point_attempt"] != 1)
        & ~dead_ball
    )


def _explosive_mask(df):
    return ((df["pass"] == 1) & (df["yards_gained"] >= 20)) | ((df["rush"] == 1) & (df["yards_gained"] >= 10))


def _rename_team_index(series):
    if series is None or len(series) == 0 or not isinstance(getattr(series, "index", None), pd.MultiIndex):
        return pd.Series(dtype=float)
    out = series.copy()
    out.index = out.index.set_names(["game_id", "team"])
    return out


def _mean_by(frame, team_col, value_col):
    if frame.empty:
        return pd.Series(dtype=float)
    return _rename_team_index(frame.groupby(["game_id", team_col], dropna=False)[value_col].mean())


def _sum_by(frame, team_col, value_col):
    if frame.empty:
        return pd.Series(dtype=float)
    return _rename_team_index(frame.groupby(["game_id", team_col], dropna=False)[value_col].sum())


def _size_by(frame, team_col):
    if frame.empty:
        return pd.Series(dtype=float)
    return _rename_team_index(frame.groupby(["game_id", team_col], dropna=False).size())


def _last_valid(values):
    valid = values.dropna()
    if valid.empty:
        return np.nan
    return valid.iloc[-1]


def _efficiency_plays(scrimmage):
    """Garbage-time filter with a <10-play fallback per offense team-game."""
    if scrimmage.empty:
        return scrimmage
    scrimmage = scrimmage.copy()
    scrimmage["in_window"] = scrimmage["wp"].between(GARBAGE_WP_LOW, GARBAGE_WP_HIGH)
    window_plays = scrimmage.groupby(["game_id", "posteam"], dropna=False)["in_window"].transform("sum")
    scrimmage["use_eff"] = (window_plays < MIN_EFFICIENCY_PLAYS) | scrimmage["in_window"]
    return scrimmage.loc[scrimmage["use_eff"]].copy()


def _red_zone_rates(eff):
    """Drive-level red-zone TD rate for the offense (posteam) and defense (defteam)."""
    empty = pd.Series(dtype=float)
    if eff.empty:
        return empty, empty
    rz = eff.loc[eff["drive_inside20"] == 1, ["game_id", "posteam", "defteam", "fixed_drive", "fixed_drive_result"]]
    rz = rz[rz["fixed_drive"].notna()]
    if rz.empty:
        return empty, empty
    rz = rz.copy()
    rz["_row"] = np.arange(len(rz))
    rz = rz.sort_values("_row")
    drives = rz.groupby(["game_id", "posteam", "fixed_drive"], dropna=False, sort=False).agg(
        defteam=("defteam", "last"),
        fixed_drive_result=("fixed_drive_result", _last_valid),
    ).reset_index()
    result = drives["fixed_drive_result"].map(_text_or_none)
    drives["is_td"] = result.fillna("").eq("Touchdown").astype(float)
    off = _rename_team_index(drives.groupby(["game_id", "posteam"], dropna=False)["is_td"].mean())
    deff = _rename_team_index(drives.dropna(subset=["defteam"]).groupby(["game_id", "defteam"], dropna=False)["is_td"].mean())
    return off, deff


def _sack_rates(eff):
    """``sum(sack) / sum(qb_dropback)`` on the efficiency play set. None if no dropbacks."""
    empty = pd.Series(dtype=float)
    if eff.empty:
        return empty, empty
    frame = eff.copy()
    frame["is_sack"] = (frame["sack"] == 1).astype(float)
    frame["is_drop"] = (frame["qb_dropback"] == 1).astype(float)
    off_sacks = _sum_by(frame, "posteam", "is_sack")
    off_drops = _sum_by(frame, "posteam", "is_drop")
    def_sacks = _sum_by(frame, "defteam", "is_sack")
    def_drops = _sum_by(frame, "defteam", "is_drop")
    off = off_sacks / off_drops.replace(0, np.nan)
    deff = def_sacks / def_drops.replace(0, np.nan)
    return off, deff


def _special_teams_epa(df):
    """Net ST EPA from ``special == 1`` plays (includes field goals).

    The possession team is credited ``+epa``; the opposing team is credited
    ``-epa``. ``special_teams_play`` is intentionally ignored because it is 0
    on field goals.
    """
    st = df.loc[df["special"] == 1, ["game_id", "posteam", "defteam", "epa"]]
    st = st[st["epa"].notna()]
    if st.empty:
        return pd.Series(dtype=float)
    off = st.dropna(subset=["posteam"]).groupby(["game_id", "posteam"])["epa"].sum()
    deff = st.dropna(subset=["defteam"]).groupby(["game_id", "defteam"])["epa"].sum()
    off = _rename_team_index(off)
    deff = _rename_team_index(deff)
    return off.sub(deff, fill_value=0.0)


def _opposing_team(team, posteam, defteam):
    """The other team on the play, given the team that fumbled."""
    out = pd.Series(pd.NA, index=team.index, dtype=object)
    team_ok = team.notna()
    vs_def = team_ok & posteam.notna() & defteam.notna() & (team == posteam)
    vs_off = team_ok & posteam.notna() & defteam.notna() & (team == defteam)
    out = out.mask(vs_def, defteam)
    out = out.mask(vs_off, posteam)
    return out


def _team_missing(value):
    if value is None or value is pd.NA:
        return True
    if isinstance(value, float) and math.isnan(value):
        return True
    try:
        return bool(pd.isna(value))
    except (TypeError, ValueError):
        return False


def _teams_equal(left, right):
    """Elementwise equality. A missing team is not equal to anything."""
    a = left.to_numpy(dtype=object)
    b = right.to_numpy(dtype=object)
    out = np.empty(len(a), dtype=bool)
    for i, (x, y) in enumerate(zip(a, b)):
        out[i] = (not _team_missing(x)) and (not _team_missing(y)) and x == y
    return pd.Series(out, index=left.index)


def _coerce_opponent_recovery(lost, rec, posteam, defteam):
    """Force every ``(lost, rec)`` pair to name two different teams.

    ``lost`` falls back to ``posteam``. ``rec`` falls back to the other team on
    the play whenever it is missing or equal to ``lost``.
    """
    lost = lost.where(lost.notna(), posteam)
    opponent = _opposing_team(lost, posteam, defteam)
    replace = rec.isna() | _teams_equal(rec, lost)
    rec = rec.mask(replace, opponent)
    return lost, rec


def _fumble_attribution(fum):
    """One row per lost fumble: ``game_id``, ``lost_team``, ``rec_team``.

    Some ``fumble_lost == 1`` plays contain two giveaways and emit two rows.
    Every emitted pair has ``rec_team != lost_team`` when the other team on the
    play can be named.

    (a) Both fumbles are lost (``f1 != rec1``, ``f2`` set, and ``rec2`` missing
    or not ``f2``): count ``(f1, rec1)`` and ``(f2, rec2 or the opponent)``.
    (b) The first fumble is recovered by the fumbler (``f1 == rec1``):
        * a later lost fumble (``f2`` set, ``rec2`` missing or not ``f2``) is
          the one that counts;
        * otherwise a different ``rec2`` with no ``f2`` is the recovery of ``f1``;
        * otherwise the fumbler lost it to the opponent (overflow slots where
          every recorded team is the same, or both slots are self-recoveries).
    (c) A single lost fumble uses ``f1`` (or ``posteam``) and ``rec1`` when
    ``rec1`` is a different team.
    """
    f1 = fum["fumbled_1_team"]
    r1 = fum["fumble_recovery_1_team"]
    f2 = fum["fumbled_2_team"]
    r2 = fum["fumble_recovery_2_team"]
    posteam = fum["posteam"]
    defteam = fum["defteam"]

    f1_ok = f1.notna()
    r1_ok = r1.notna()
    f2_ok = f2.notna()
    r2_ok = r2.notna()
    same_first = (f1_ok & r1_ok & _teams_equal(f1, r1)).fillna(False)
    diff_first = (f1_ok & r1_ok & ~_teams_equal(f1, r1)).fillna(False)
    second_lost = (f2_ok & (r2.isna() | ~_teams_equal(r2, f2))).fillna(False)
    double = (diff_first & second_lost).fillna(False)
    b_second = (same_first & second_lost).fillna(False)
    b_rec2 = (same_first & ~f2_ok & r2_ok & ~_teams_equal(r2, f1)).fillna(False)
    b_else = same_first & ~b_second & ~b_rec2
    standard = ~double & ~same_first

    events = []

    def _emit(mask, lost, rec):
        mask = mask.fillna(False)
        if not bool(mask.any()):
            return
        sub_lost, sub_rec = _coerce_opponent_recovery(
            lost.loc[mask], rec.loc[mask], posteam.loc[mask], defteam.loc[mask],
        )
        events.append(pd.DataFrame({
            "game_id": fum.loc[mask, "game_id"].to_numpy(),
            "lost_team": sub_lost.to_numpy(),
            "rec_team": sub_rec.to_numpy(),
        }))

    empty_rec = pd.Series(pd.NA, index=fum.index, dtype=object)
    _emit(double, f1, r1)
    _emit(double, f2, r2)
    _emit(b_second, f2, r2)
    _emit(b_rec2, f1, r2)
    _emit(b_else, f1, empty_rec)
    _emit(standard, f1, r1)
    if not events:
        return pd.DataFrame(columns=["game_id", "lost_team", "rec_team"])
    return pd.concat(events, ignore_index=True)


def _turnover_counts(df):
    """Full-game turnovers. Not restricted to the garbage-time window.

    Interceptions are thrown by ``posteam`` and forced by ``defteam``. Lost
    fumbles follow :func:`_fumble_attribution`, including when the same play is
    also an interception (the return fumble is a separate turnover) and when
    one play loses two fumbles.
    """
    cols = [
        "game_id", "posteam", "defteam", "interception", "fumble_lost",
        *_FUMBLE_TEAM_COLS,
    ]
    frame = df.loc[df["posteam"].notna() | df["defteam"].notna(), cols].copy()
    if frame.empty:
        empty = pd.Series(dtype=float)
        return empty, empty, empty, empty
    frame["is_int"] = (frame["interception"] == 1).astype(float)
    thrown = _sum_by(frame.dropna(subset=["posteam"]), "posteam", "is_int")
    forced = _sum_by(frame.dropna(subset=["defteam"]), "defteam", "is_int")

    fum = frame.loc[frame["fumble_lost"] == 1].copy()
    if fum.empty:
        empty = pd.Series(dtype=float)
        return thrown, empty, forced, empty
    events = _fumble_attribution(fum)
    events["is_fum"] = 1.0
    lost = _sum_by(events.dropna(subset=["lost_team"]), "lost_team", "is_fum")
    recovered = _sum_by(events.dropna(subset=["rec_team"]), "rec_team", "is_fum")
    return thrown, lost, forced, recovered


def _build_game_table(df, games_df):
    """One row per game: teams, scores, and listed starter QB ids.

    Values in ``games_df`` win when present; otherwise the play-by-play row is used.
    """
    meta = df.groupby("game_id", as_index=False, dropna=False).agg(
        season=("season", "first"),
        week=("week", "first"),
        home_team=("home_team", "first"),
        away_team=("away_team", "first"),
        home_score=("home_score", "first"),
        away_score=("away_score", "first"),
    )
    for col in ("home_qb_id", "away_qb_id", "home_qb_name", "away_qb_name"):
        meta[col] = pd.NA
    if games_df is not None and len(games_df):
        games = games_df.copy()
        games["game_id"] = games["game_id"].map(_text_or_none)
        keep = ["game_id"]
        for col in ("season", "week", "home_team", "away_team", "home_score", "away_score",
                    "home_qb_id", "away_qb_id", "home_qb_name", "away_qb_name"):
            if col in games.columns:
                keep.append(col)
        games = games[keep].drop_duplicates("game_id", keep="last")
        merged = meta.merge(games, on="game_id", how="left", suffixes=("", "_g"))
        for col in ("season", "week", "home_team", "away_team", "home_score", "away_score",
                    "home_qb_id", "away_qb_id", "home_qb_name", "away_qb_name"):
            gcol = f"{col}_g"
            if gcol in merged.columns:
                merged[col] = merged[gcol].where(merged[gcol].notna(), merged[col])
                merged.drop(columns=[gcol], inplace=True)
        meta = merged
    for col in ("home_team", "away_team"):
        meta[col] = meta[col].map(_norm_team_value)
    for col in ("home_qb_id", "away_qb_id"):
        meta[col] = meta[col].map(_id_or_none)
    for col in ("home_qb_name", "away_qb_name"):
        if col in meta.columns:
            meta[col] = meta[col].map(_text_or_none)
    return meta


def _team_context(meta):
    rows = []
    for rec in meta.to_dict(orient="records"):
        gid = rec.get("game_id")
        home, away = rec.get("home_team"), rec.get("away_team")
        home_score, away_score = _int_or_none(rec.get("home_score")), _int_or_none(rec.get("away_score"))
        season, week = _int_or_none(rec.get("season")), _int_or_none(rec.get("week"))
        if home:
            rows.append({
                "game_id": gid, "team": home, "opponent": away, "is_home": 1,
                "points_scored": home_score, "points_allowed": away_score,
                "season": season, "week": week,
            })
        if away and away != home:
            rows.append({
                "game_id": gid, "team": away, "opponent": home, "is_home": 0,
                "points_scored": away_score, "points_allowed": home_score,
                "season": season, "week": week,
            })
    if not rows:
        return pd.DataFrame(columns=["game_id", "team", "opponent", "is_home", "points_scored", "points_allowed", "season", "week"])
    return pd.DataFrame(rows)


def _align(series, index):
    """Reindex a ``(game_id, team)`` series onto ``index`` (NaN where absent)."""
    named = _rename_team_index(series)
    if len(named) == 0:
        return pd.Series(np.nan, index=index, dtype=float)
    return named.reindex(index)


def _collect_team_keys(df, scrimmage, meta):
    keys = set()
    for frame, col in (
        (df, "posteam"), (df, "defteam"),
        (scrimmage, "posteam"), (scrimmage, "defteam"),
    ):
        if frame.empty or col not in frame.columns:
            continue
        pairs = frame.loc[frame[col].notna(), ["game_id", col]]
        keys.update(zip(pairs["game_id"], pairs[col]))
    for rec in meta.to_dict(orient="records"):
        for team in (rec.get("home_team"), rec.get("away_team")):
            if rec.get("game_id") and team:
                keys.add((rec["game_id"], team))
    keys = {(gid, team) for gid, team in keys if gid and team}
    return pd.MultiIndex.from_tuples(sorted(keys), names=["game_id", "team"])


def _empty_team_frame():
    return pd.DataFrame(columns=list(_TEAM_STAT_COLS))


def _empty_qb_frame():
    return pd.DataFrame(columns=list(_QB_STAT_COLS))


def _aggregate_team_stats(df, scrimmage, eff, meta):
    index = _collect_team_keys(df, scrimmage, meta)
    if len(index) == 0:
        return _empty_team_frame()

    plays = _size_by(scrimmage, "posteam")
    off_epa = _mean_by(eff, "posteam", "epa")
    def_epa = _mean_by(eff, "defteam", "epa")
    eff_pass = eff.loc[eff["pass"] == 1] if not eff.empty else eff
    eff_rush = eff.loc[eff["rush"] == 1] if not eff.empty else eff
    eff_early = eff.loc[eff["down"].isin([1, 2])] if not eff.empty else eff
    off_pass = _mean_by(eff_pass, "posteam", "epa")
    def_pass = _mean_by(eff_pass, "defteam", "epa")
    off_rush = _mean_by(eff_rush, "posteam", "epa")
    def_rush = _mean_by(eff_rush, "defteam", "epa")
    early_off = _mean_by(eff_early, "posteam", "epa")
    early_def = _mean_by(eff_early, "defteam", "epa")
    off_success = _mean_by(eff, "posteam", "success")
    def_success = _mean_by(eff, "defteam", "success")

    if eff.empty:
        off_expl = def_expl = pd.Series(dtype=float)
    else:
        flagged = eff.copy()
        flagged["is_expl"] = _explosive_mask(flagged).astype(float)
        off_expl = _mean_by(flagged, "posteam", "is_expl")
        def_expl = _mean_by(flagged, "defteam", "is_expl")
    off_rz, def_rz = _red_zone_rates(eff)
    off_sack, def_sack = _sack_rates(eff)
    st_epa = _special_teams_epa(df)
    thrown, lost, forced, recovered = _turnover_counts(df)

    neutral = scrimmage.loc[
        scrimmage["wp"].between(NEUTRAL_WP_LOW, NEUTRAL_WP_HIGH) & (scrimmage["qtr"] <= 3)
    ] if not scrimmage.empty else scrimmage
    neutral_plays = _size_by(neutral, "posteam")
    if neutral.empty:
        pass_rate = pd.Series(dtype=float)
    else:
        called = neutral.loc[(neutral["pass"] == 1) | (neutral["rush"] == 1)].copy()
        if called.empty:
            pass_rate = pd.Series(dtype=float)
        else:
            called["is_pass"] = (called["pass"] == 1).astype(float)
            pass_rate = _mean_by(called, "posteam", "is_pass")

    out = pd.DataFrame(index=index)
    out["plays"] = _align(plays, index)
    out["off_epa_per_play"] = _align(off_epa, index)
    out["def_epa_per_play"] = _align(def_epa, index)
    out["off_pass_epa"] = _align(off_pass, index)
    out["def_pass_epa"] = _align(def_pass, index)
    out["off_rush_epa"] = _align(off_rush, index)
    out["def_rush_epa"] = _align(def_rush, index)
    out["early_down_off_epa"] = _align(early_off, index)
    out["early_down_def_epa"] = _align(early_def, index)
    out["off_success_rate"] = _align(off_success, index)
    out["def_success_rate"] = _align(def_success, index)
    out["off_explosive_rate"] = _align(off_expl, index)
    out["def_explosive_rate"] = _align(def_expl, index)
    out["off_rz_td_rate"] = _align(off_rz, index)
    out["def_rz_td_rate"] = _align(def_rz, index)
    out["off_sack_rate"] = _align(off_sack, index)
    out["def_sack_rate"] = _align(def_sack, index)
    out["st_epa"] = _align(st_epa, index)
    out["interceptions_thrown"] = _align(thrown, index)
    out["fumbles_lost"] = _align(lost, index)
    out["interceptions_forced"] = _align(forced, index)
    out["fumbles_recovered"] = _align(recovered, index)
    out["neutral_plays"] = _align(neutral_plays, index)
    out["pass_rate"] = _align(pass_rate, index)
    out = out.reset_index()

    context = _team_context(meta)
    if not context.empty:
        out = out.merge(context, on=["game_id", "team"], how="left")
    else:
        for col in ("season", "week", "opponent", "is_home", "points_scored", "points_allowed"):
            out[col] = np.nan

    for col in ("plays", "neutral_plays", "interceptions_thrown", "fumbles_lost",
                "interceptions_forced", "fumbles_recovered"):
        out[col] = out[col].fillna(0).map(lambda v: int(v) if _float_or_none(v) is not None else 0)
    out["off_turnovers"] = out["interceptions_thrown"] + out["fumbles_lost"]
    out["def_turnovers"] = out["interceptions_forced"] + out["fumbles_recovered"]
    out.loc[out["neutral_plays"] == 0, "pass_rate"] = np.nan
    for col in ("season", "week", "is_home", "points_scored", "points_allowed"):
        if col not in out.columns:
            out[col] = None
        elif col == "is_home":
            out[col] = out[col].map(lambda v: None if _is_missing(v) else int(v))
        else:
            out[col] = out[col].map(_int_or_none)
    out = out.replace([np.inf, -np.inf], np.nan)
    return out[list(_TEAM_STAT_COLS)]


def _starter_map(meta):
    starters = {}
    if meta is None or meta.empty:
        return starters
    for rec in meta.to_dict(orient="records"):
        gid = rec.get("game_id")
        if not gid:
            continue
        home_qb, away_qb = rec.get("home_qb_id"), rec.get("away_qb_id")
        if rec.get("home_team") and home_qb:
            starters[(gid, rec["home_team"])] = home_qb
        if rec.get("away_team") and away_qb:
            starters[(gid, rec["away_team"])] = away_qb
    return starters


def _qb_allowed_ids(dropbacks, meta):
    """Listed starters and players with at least ``MIN_QB_DROPBACKS`` dropbacks.

    A one-play trick pass by a running back or receiver must not pull that
    player's designed rushes into ``nfl_qb_week_stats``.
    """
    allowed = {}
    if not dropbacks.empty:
        counts = dropbacks.groupby(["game_id", "posteam", "player_id"], dropna=False).size()
        for (gid, team, pid), n in counts.items():
            if not gid or _is_missing(team) or not pid or int(n) < MIN_QB_DROPBACKS:
                continue
            allowed.setdefault((gid, team), set()).add(pid)
    for (gid, team), pid in _starter_map(meta).items():
        if pid:
            allowed.setdefault((gid, team), set()).add(pid)
    return allowed


def _aggregate_qb_stats(df, meta):
    """Per-player QB week rows, including scrambles credited to ``rusher_player_id``.

    Two-point tries and aborted plays are omitted. Rows are kept for listed
    starters and for anyone with at least ``MIN_QB_DROPBACKS`` dropbacks.
    """
    db = df.loc[
        (df["qb_dropback"] == 1)
        & (df["two_point_attempt"] != 1)
        & (df["aborted_play"] != 1)
    ].copy()
    if not db.empty:
        passer = db["passer_player_id"]
        rusher = db["rusher_player_id"]
        scramble = db["qb_scramble"] == 1
        # Passer is null on scrambles; credit the rusher so the play is not dropped.
        player_id = passer.where(passer.notna() | ~scramble, rusher)
        db["player_id"] = player_id
        db["is_scramble"] = scramble
        db["player_name"] = db["passer_player_name"].where(db["passer_player_name"].notna(), db["rusher_player_name"])
        db["kind"] = np.where(db["is_scramble"], "scramble", "pass_dropback")
        db = db[db["player_id"].notna() & db["posteam"].notna()].copy()
    else:
        db["player_id"] = pd.Series(dtype=object)
        db["is_scramble"] = pd.Series(dtype=bool)
        db["player_name"] = pd.Series(dtype=object)
        db["kind"] = pd.Series(dtype=object)

    allowed = _qb_allowed_ids(db, meta)
    designed = df.loc[
        (df["rush"] == 1)
        & (df["qb_dropback"] != 1)
        & (df["two_point_attempt"] != 1)
        & (df["aborted_play"] != 1)
        & df["rusher_player_id"].notna()
        & df["posteam"].notna()
    ].copy()
    if not designed.empty and allowed:
        designed["player_id"] = designed["rusher_player_id"]
        keys = pd.DataFrame(
            [(gid, team, pid) for (gid, team), pids in allowed.items() for pid in pids],
            columns=["game_id", "posteam", "player_id"],
        )
        designed = designed.merge(keys, on=["game_id", "posteam", "player_id"], how="inner")
        if not designed.empty:
            designed["is_scramble"] = False
            designed["player_name"] = designed["rusher_player_name"]
            designed["kind"] = "designed"
            designed["qb_dropback"] = 0
    else:
        designed = designed.iloc[0:0]

    frames = [frame for frame in (db, designed) if frame is not None and not frame.empty]
    if not frames:
        return _empty_qb_frame()
    plays = pd.concat(frames, ignore_index=True, sort=False)
    plays = plays[plays["player_id"].notna()].copy()
    if plays.empty:
        return _empty_qb_frame()
    plays["is_scramble"] = plays["is_scramble"].map(lambda v: False if _is_missing(v) else bool(v))

    gcols = ["game_id", "player_id"]
    qb_epa = pd.to_numeric(plays["qb_epa"], errors="coerce")
    epa = pd.to_numeric(plays["epa"], errors="coerce")
    plays["qb_epa_used"] = np.where(np.isfinite(qb_epa.to_numpy(dtype=float)), qb_epa, np.where(np.isfinite(epa.to_numpy(dtype=float)), epa, 0.0))

    def _count(mask):
        subset = plays.loc[mask]
        if subset.empty:
            return pd.Series(dtype=float)
        return subset.groupby(gcols, dropna=False).size()

    dropbacks = _count(plays["qb_dropback"] == 1)
    attempts = _count((plays["pass_attempt"] == 1) & (plays["sack"] != 1))
    completions = _count(plays["complete_pass"] == 1)
    pass_tds = _count(plays["pass_touchdown"] == 1)
    interceptions = _count(plays["interception"] == 1)
    sacks = _count(plays["sack"] == 1)

    attempt_rows = plays.loc[(plays["pass_attempt"] == 1) & (plays["sack"] != 1)].copy()
    if attempt_rows.empty:
        pass_yards = pd.Series(dtype=float)
        air_yards = pd.Series(dtype=float)
    else:
        attempt_rows["passing_yards"] = attempt_rows["passing_yards"].fillna(0)
        pass_yards = attempt_rows.groupby(gcols, dropna=False)["passing_yards"].sum()
        air_yards = attempt_rows.groupby(gcols, dropna=False)["air_yards"].mean()

    pass_rows = plays.loc[(plays["qb_dropback"] == 1) & (~plays["is_scramble"].astype(bool))]
    rush_rows = plays.loc[plays["is_scramble"].astype(bool) | (plays["kind"] == "designed")]
    pass_epa = pass_rows.groupby(gcols, dropna=False)["epa"].mean() if not pass_rows.empty else pd.Series(dtype=float)
    rush_epa = rush_rows.groupby(gcols, dropna=False)["epa"].mean() if not rush_rows.empty else pd.Series(dtype=float)
    total_epa = plays.groupby(gcols, dropna=False)["qb_epa_used"].sum()
    cpoe = plays.groupby(gcols, dropna=False)["cpoe"].mean()

    info = plays.groupby(gcols, dropna=False).agg(
        team=("posteam", "first"),
        season=("season", "first"),
        week=("week", "first"),
    )
    named = plays[plays["player_name"].notna()].drop_duplicates(gcols, keep="last")
    if named.empty:
        info["player_name"] = None
    else:
        info["player_name"] = named.set_index(gcols)["player_name"]
        info["player_name"] = info["player_name"].where(info["player_name"].notna(), None)

    out = info.reset_index()
    index = out.set_index(gcols).index

    def _pull(series, fill=None):
        if series is None or len(series) == 0:
            values = pd.Series(np.nan, index=index)
        else:
            values = series.reindex(index)
        if fill is None:
            return values
        return values.fillna(fill)

    out["dropbacks"] = _pull(dropbacks, 0).map(lambda v: int(v) if _float_or_none(v) is not None else 0).to_numpy()
    out["attempts"] = _pull(attempts, 0).map(lambda v: int(v) if _float_or_none(v) is not None else 0).to_numpy()
    out["completions"] = _pull(completions, 0).map(lambda v: int(v) if _float_or_none(v) is not None else 0).to_numpy()
    out["pass_yards"] = _pull(pass_yards).map(_float_or_none).to_numpy()
    out["pass_tds"] = _pull(pass_tds, 0).map(lambda v: int(v) if _float_or_none(v) is not None else 0).to_numpy()
    out["interceptions"] = _pull(interceptions, 0).map(lambda v: int(v) if _float_or_none(v) is not None else 0).to_numpy()
    out["sacks"] = _pull(sacks, 0).map(lambda v: int(v) if _float_or_none(v) is not None else 0).to_numpy()
    out["pass_epa_per_play"] = _pull(pass_epa).map(_float_or_none).to_numpy()
    out["rush_epa_per_play"] = _pull(rush_epa).map(_float_or_none).to_numpy()
    out["total_qb_epa"] = _pull(total_epa).map(_float_or_none).to_numpy()
    out["cpoe"] = _pull(cpoe).map(_float_or_none).to_numpy()
    out["air_yards_per_att"] = _pull(air_yards).map(_float_or_none).to_numpy()
    out["season"] = out["season"].map(_int_or_none)
    out["week"] = out["week"].map(_int_or_none)
    out["player_name"] = out["player_name"].map(_text_or_none)
    out["is_starter"] = 0

    starters = _starter_map(meta)
    listed = pd.Series(
        [starters.get((gid, team)) for gid, team in zip(out["game_id"], out["team"])],
        index=out.index,
        dtype=object,
    )
    keep = out["player_id"].eq(listed) | (out["dropbacks"] >= MIN_QB_DROPBACKS)
    out = out.loc[keep].copy()
    if out.empty:
        return _empty_qb_frame()

    for (gid, team), grp in out.groupby(["game_id", "team"], dropna=False):
        starter_id = starters.get((gid, team))
        matched = grp.index[grp["player_id"] == starter_id] if starter_id else grp.index[:0]
        if len(matched):
            out.loc[matched, "is_starter"] = 1
            continue
        ranked = grp.sort_values(["dropbacks", "player_id"], ascending=[False, True])
        out.loc[ranked.index[0], "is_starter"] = 1

    out = out.replace([np.inf, -np.inf], np.nan)
    return out[list(_QB_STAT_COLS)]


def aggregate_pbp_stats(pbp_df, games_df=None):
    """Aggregate one or more games of play-by-play into team and QB week rows.

    Returns ``(team_df, qb_df)`` ready for :func:`model.nfl.database.upsert_team_week_stats`
    and :func:`model.nfl.database.upsert_qb_week_stats`. ``games_df`` supplies scores,
    home/away, and ``home_qb_id`` / ``away_qb_id`` when the play-by-play frame does
    not (starter flags fall back to the QB with the most dropbacks).

    See the module docstring for the scrimmage, garbage-time, special-teams, and
    scramble rules. Those filters are applied here and nowhere else.
    """
    if pbp_df is None or len(pbp_df) == 0:
        return _empty_team_frame(), _empty_qb_frame()
    df = _prepare_pbp(pbp_df)
    df = df[df["game_id"].notna()].copy()
    if df.empty:
        return _empty_team_frame(), _empty_qb_frame()
    meta = _build_game_table(df, games_df)
    scrimmage = df.loc[_scrimmage_mask(df)].copy()
    eff = _efficiency_plays(scrimmage)
    team_df = _aggregate_team_stats(df, scrimmage, eff, meta)
    qb_df = _aggregate_qb_stats(df, meta)
    return team_df, qb_df


def _read_pbp(path):
    try:
        return pd.read_parquet(path, columns=list(PBP_COLUMNS))
    except Exception:
        # Synthetic fixtures and the occasional schema drift won't have every
        # column. The aggregator fills anything that is still missing.
        return pd.read_parquet(path)


def ingest_pbp_season(season, cache_dir=None, conn=None, db_path=None, pbp_df=None, games_df=None):
    """Aggregate one season of play-by-play into team and QB week tables.

    Reads ``play_by_play_{season}.parquet`` unless ``pbp_df`` is supplied.
    When ``games_df`` is omitted, games already stored for ``season`` are loaded
    so scores and starter ids match ``nfl_games``.
    """
    season = int(season)
    cache_dir = _resolve_cache(cache_dir)
    if pbp_df is None:
        path = os.path.join(cache_dir, f"play_by_play_{season}.parquet")
        if not _nonempty(path):
            raise FileNotFoundError(path)
        pbp_df = _read_pbp(path)
    if "season" in pbp_df.columns:
        season_num = pd.to_numeric(pbp_df["season"], errors="coerce")
        pbp_df = pbp_df.loc[season_num.isna() | (season_num == season)].copy()
    if games_df is None:
        games_df = nfl_db.load_games(season=season, conn=conn, db_path=db_path)
    team_df, qb_df = aggregate_pbp_stats(pbp_df, games_df=games_df)
    team_n = nfl_db.upsert_team_week_stats(team_df, conn=conn, db_path=db_path) if not team_df.empty else 0
    qb_n = nfl_db.upsert_qb_week_stats(qb_df, conn=conn, db_path=db_path) if not qb_df.empty else 0
    return {"season": season, "team_rows": int(team_n), "qb_rows": int(qb_n)}


# ---------------------------------------------------------------------------
# Injuries
# ---------------------------------------------------------------------------
def _coalesce_injury(raw, col):
    """Prefer the report injury; use the practice injury when the report is blank."""
    if "report_primary_injury" in raw.columns or "practice_primary_injury" in raw.columns:
        report = col("report_primary_injury").map(_text_or_none)
        practice = col("practice_primary_injury").map(_text_or_none)
        return report.where(report.notna(), practice)
    return col("primary_injury").map(_text_or_none)


def _injury_frame(raw):
    """Map either the 2020-2024 or the 2025-2026 injury schema onto ``nfl_injuries``."""
    if raw is None or len(raw) == 0:
        return pd.DataFrame(columns=[
            "season", "week", "team", "player_id", "player_name", "position",
            "report_status", "practice_status", "primary_injury", "date_modified",
        ])

    def col(name):
        if name in raw.columns:
            return raw[name]
        return pd.Series([pd.NA] * len(raw), index=raw.index)

    frame = pd.DataFrame({
        "season": col("season").map(_int_or_none),
        "week": col("week").map(_int_or_none),
        "team": col("team").map(_norm_team_value),
        "player_id": col("gsis_id").map(_id_or_none) if "gsis_id" in raw.columns else col("player_id").map(_id_or_none),
        "player_name": col("full_name").map(_text_or_none) if "full_name" in raw.columns else col("player_name").map(_text_or_none),
        "position": col("position").map(_text_or_none),
        "report_status": col("report_status").map(_text_or_none),
        "practice_status": col("practice_status").map(_text_or_none),
        "primary_injury": _coalesce_injury(raw, col),
        # Absent on the 2025-2026 schema (``season_type`` replaced ``date_modified``).
        "date_modified": (
            col("date_modified").map(_text_or_none)
            if "date_modified" in raw.columns
            else pd.Series([None] * len(raw), index=raw.index, dtype=object)
        ),
    })
    frame = frame.dropna(subset=["season", "week", "team", "player_name"])
    frame["season"] = frame["season"].astype(int)
    frame["week"] = frame["week"].astype(int)
    return frame.drop_duplicates(subset=["season", "week", "team", "player_name"], keep="last")


def ingest_injuries(seasons, cache_dir=None, conn=None, db_path=None):
    """Load ``injuries_{season}.parquet`` files into ``nfl_injuries``.

    Accepts the 2020-2024 columns (including ``date_modified``) and the
    2025-2026 columns (``season_type`` present, ``date_modified`` absent).
    ``gsis_id`` is stored as ``player_id``, ``full_name`` as ``player_name``.
    ``primary_injury`` prefers ``report_primary_injury`` and falls back to
    ``practice_primary_injury`` when the report field is blank (the 2025-2026
    files often fill only the practice column). Duplicate
    ``(season, week, team, player_name)`` rows keep the last record.
    """
    cache_dir = _resolve_cache(cache_dir)
    frames = []
    for season in [int(s) for s in seasons]:
        path = os.path.join(cache_dir, f"injuries_{season}.parquet")
        if not _nonempty(path):
            raise FileNotFoundError(path)
        frames.append(_injury_frame(pd.read_parquet(path)))
    if not frames:
        return 0
    combined = pd.concat(frames, ignore_index=True)
    combined = combined.drop_duplicates(subset=["season", "week", "team", "player_name"], keep="last")
    if combined.empty:
        return 0
    return nfl_db.upsert_injuries(combined, conn=conn, db_path=db_path)


# ---------------------------------------------------------------------------
# Player week stats, snap counts, roster bridge, and NGS
# ---------------------------------------------------------------------------
def normalize_nfl_player_name(name):
    """Normalize a player name for cross-source matching.

    Strips diacritics/accents, lowercases, removes non-alphanumerics, and
    strips trailing generational suffixes (``Jr``, ``Sr``, ``II``, ``III``,
    ``IV``, ``V``). Returns ``""`` for missing/blank names. The result contains
    no spaces or punctuation, e.g. ``"John Smith Jr."`` -> ``"johnsmith"`` and
    ``"Ja'Marr Chase"`` -> ``"jamarrchase"``.
    """
    if name is None:
        return ""
    try:
        if pd.isna(name):
            return ""
    except (TypeError, ValueError):
        pass
    text = unicodedata.normalize("NFKD", str(name))
    text = text.encode("ascii", "ignore").decode("ascii").lower()
    tokens = re.findall(r"[a-z0-9]+", text)
    while tokens and tokens[-1] in _NAME_SUFFIXES:
        tokens.pop()
    return "".join(tokens)


def _first_col(df, candidates):
    for col in candidates:
        if col in df.columns:
            return col
    return None


def _col_or_none_series(df, candidates):
    col = _first_col(df, candidates)
    if col is None:
        return pd.Series([None] * len(df), index=df.index, dtype=object)
    return df[col]


def _roster_frame(raw, season):
    """Map a raw ``roster_{season}.parquet`` frame onto ``nfl_player_roster_map`` cols."""
    season = int(season)
    if raw is None or len(raw) == 0:
        return pd.DataFrame(columns=list(_ROSTER_MAP_COLS))
    frame = pd.DataFrame(index=raw.index)
    season_series = _col_or_none_series(raw, ["season"])
    frame["season"] = [
        (_int_or_none(v) if _int_or_none(v) is not None else season)
        for v in season_series
    ]
    frame["gsis_id"] = _col_or_none_series(raw, ["gsis_id", "player_id"]).map(_id_or_none)
    frame["espn_id"] = _col_or_none_series(raw, ["espn_id"]).map(_id_or_none)
    frame["pfr_id"] = _col_or_none_series(raw, ["pfr_id", "pfr_player_id"]).map(_id_or_none)
    frame["full_name"] = _col_or_none_series(
        raw, ["full_name", "player_name", "player_display_name", "name"]
    ).map(_text_or_none)
    frame["norm_name"] = frame["full_name"].map(normalize_nfl_player_name)
    frame["position"] = _col_or_none_series(raw, ["position"]).map(
        lambda v: (_text_or_none(v).upper() if _text_or_none(v) is not None else None)
    )
    frame["team"] = _col_or_none_series(raw, ["team"]).map(_norm_team_value)
    frame["depth_chart_position"] = _col_or_none_series(
        raw, ["depth_chart_position"]
    ).map(_text_or_none)
    frame = frame[frame["gsis_id"].notna() & (frame["gsis_id"] != "")].copy()
    if frame.empty:
        return pd.DataFrame(columns=list(_ROSTER_MAP_COLS))
    frame["season"] = frame["season"].astype(int)
    frame = frame.drop_duplicates(subset=["season", "gsis_id"], keep="last")
    return frame[list(_ROSTER_MAP_COLS)].reset_index(drop=True)


def build_cross_season_roster_bridge(seasons, cache_dir=None):
    """Build the cross-season GSIS <-> PFR/ESPN roster bridge.

    Reads ``roster_{season}.parquet`` for every season in ``seasons``.
    Returns ``(roster_rows_by_season, gsis_to_pfrs, pfr_to_gsis, gsis_to_espn)``
    where ``roster_rows_by_season`` maps ``season -> DataFrame`` of normalized
    roster-map rows (one per ``(season, gsis_id)``), ``gsis_to_pfrs`` maps a
    GSIS id to the set of PFR ids ever associated with it (a GSIS id may map to
    more than one PFR id across seasons; all are retained), ``pfr_to_gsis``
    maps each PFR id back to its GSIS id, and ``gsis_to_espn`` maps a GSIS id
    to its first non-null ESPN id (seasons in ascending order).
    """
    cache_dir = _resolve_cache(cache_dir)
    if seasons is None:
        seasons = _default_seasons()
    roster_rows_by_season = {}
    gsis_to_pfrs = {}
    pfr_to_gsis = {}
    gsis_to_espn = {}
    for season in sorted({int(s) for s in seasons}):
        path = os.path.join(cache_dir, f"roster_{season}.parquet")
        if not _nonempty(path):
            raise FileNotFoundError(path)
        raw = pd.read_parquet(path)
        roster_rows_by_season[season] = _roster_frame(raw, season)
        if raw is None or len(raw) == 0:
            continue
        gsis_list = _col_or_none_series(raw, ["gsis_id", "player_id"]).map(_id_or_none).tolist()
        pfr_list = _col_or_none_series(raw, ["pfr_id", "pfr_player_id"]).map(_id_or_none).tolist()
        espn_list = _col_or_none_series(raw, ["espn_id"]).map(_id_or_none).tolist()
        for gsis_id, pfr_id, espn_id in zip(gsis_list, pfr_list, espn_list):
            if not gsis_id:
                continue
            if pfr_id:
                gsis_to_pfrs.setdefault(gsis_id, set()).add(pfr_id)
                pfr_to_gsis.setdefault(pfr_id, gsis_id)
            if espn_id and gsis_id not in gsis_to_espn:
                gsis_to_espn[gsis_id] = espn_id
    return (roster_rows_by_season, gsis_to_pfrs, pfr_to_gsis, gsis_to_espn)


def ingest_roster_map(seasons=None, cache_dir=None, conn=None, db_path=None):
    """Load ``roster_{season}.parquet`` files into ``nfl_player_roster_map``.

    Deduplicates per ``(season, gsis_id)`` (keeping the last row) and upserts.
    Returns the number of rows written.
    """
    cache_dir = _resolve_cache(cache_dir)
    if seasons is None:
        seasons = _default_seasons()
    seasons = sorted({int(s) for s in seasons})
    roster_rows_by_season, _p, _q, _e = build_cross_season_roster_bridge(seasons, cache_dir)
    frames = [f for f in roster_rows_by_season.values() if f is not None and len(f)]
    if not frames:
        return 0
    combined = pd.concat(frames, ignore_index=True)
    combined = combined.drop_duplicates(subset=["season", "gsis_id"], keep="last")
    if combined.empty:
        return 0
    return nfl_db.upsert_player_roster_map(combined, conn=conn, db_path=db_path)


def _snap_lookup(cache_dir, season):
    """Return ``(tier1, tier2)`` snap dicts for a season (empty if no file).

    Tier 1 is keyed by ``(game_id, pfr_player_id)``; Tier 2 by
    ``(game_id, team, norm_name)``. First row wins per key, so joins never fan out.
    """
    tier1, tier2 = {}, {}
    path = os.path.join(cache_dir, f"snap_counts_{int(season)}.parquet")
    if not _nonempty(path):
        return tier1, tier2
    raw = pd.read_parquet(path)
    if raw is None or len(raw) == 0:
        return tier1, tier2
    game_list = _col_or_none_series(raw, ["game_id"]).map(_text_or_none).tolist()
    pfr_list = _col_or_none_series(raw, ["pfr_player_id", "pfr_id"]).map(_id_or_none).tolist()
    team_list = _col_or_none_series(raw, ["team"]).map(_norm_team_value).tolist()
    name_list = _col_or_none_series(
        raw, ["player", "player_name", "full_name", "player_display_name"]
    ).map(_text_or_none).tolist()
    snap_cols = {}
    for col in ("offense_snaps", "offense_pct", "st_snaps", "st_pct"):
        snap_cols[col] = _col_or_none_series(raw, [col]).map(_float_or_none).tolist()
    for i in range(len(raw)):
        game_id = game_list[i]
        if not game_id:
            continue
        row = {col: snap_cols[col][i] for col in snap_cols}
        pfr_id = pfr_list[i]
        if pfr_id and (game_id, pfr_id) not in tier1:
            tier1[(game_id, pfr_id)] = row
        norm_name = normalize_nfl_player_name(name_list[i])
        team = team_list[i]
        if norm_name and team and (game_id, team, norm_name) not in tier2:
            tier2[(game_id, team, norm_name)] = row
    return tier1, tier2


_NGS_TARGET_COLS = {
    "passing": {
        "ngs_avg_time_to_throw": ["avg_time_to_throw", "ngs_avg_time_to_throw"],
        "ngs_cpoe": ["completion_percentage_above_expectation", "ngs_cpoe", "cpoe"],
        "ngs_aggressiveness": ["aggressiveness", "ngs_aggressiveness"],
    },
    "rushing": {
        "ngs_rush_yards_over_expected": ["rush_yards_over_expected", "ngs_rush_yards_over_expected"],
        "ngs_pct_8_defenders": ["percent_attempts_gte_eight_defenders", "ngs_pct_8_defenders", "pct_8_defenders"],
    },
    "receiving": {
        "ngs_avg_separation": ["avg_separation", "ngs_avg_separation"],
        "ngs_avg_cushion": ["avg_cushion", "ngs_avg_cushion"],
        "ngs_avg_yac_above_exp": ["avg_yac_above_expectation", "avg_yac_above_exp", "ngs_avg_yac_above_exp"],
    },
}


def _ngs_lookup(cache_dir, kind):
    """Return ``(exact, generic)`` NGS lookup dicts for one kind.

    ``week == 0`` season-summary rows are filtered out FIRST. Both dicts are
    keyed by ``(season, week, player_gsis_id)`` (``exact`` additionally by
    ``season_type``) and keep the first row per key, so joining never fans out.
    """
    exact, generic = {}, {}
    path = os.path.join(cache_dir, f"ngs_{kind}.parquet")
    if not _nonempty(path):
        return exact, generic
    raw = pd.read_parquet(path)
    if raw is None or len(raw) == 0:
        return exact, generic
    gsis_col = _first_col(raw, ["player_gsis_id", "gsis_id", "player_id"])
    if gsis_col is None or "week" not in raw.columns or "season" not in raw.columns:
        return exact, generic
    # CRITICAL: drop week==0 season-aggregate rows before anything else.
    week_num = pd.to_numeric(raw["week"], errors="coerce")
    raw = raw.loc[week_num > 0].copy()
    if raw.empty:
        return exact, generic
    target_map = _NGS_TARGET_COLS.get(kind, {})
    col_lists = {}
    for db_col, candidates in target_map.items():
        src = _first_col(raw, candidates)
        if src is None:
            col_lists[db_col] = [None] * len(raw)
        else:
            col_lists[db_col] = raw[src].map(_float_or_none).tolist()
    gsis_list = raw[gsis_col].map(_id_or_none).tolist()
    season_list = raw["season"].map(_int_or_none).tolist()
    week_list = raw["week"].map(_int_or_none).tolist()
    if "season_type" in raw.columns:
        stype_list = raw["season_type"].map(_text_or_none).tolist()
    else:
        stype_list = [None] * len(raw)
    # nflverse NGS labels the Super Bowl one week later than the canonical
    # nflverse game week (Pro Bowl offset): POST 2020 SB is week 22 in NGS
    # but canonical week 21; POST 2021+ SB is week 23 in NGS but canonical
    # week 22. Normalize so the (season, week, gsis) join hits SB rows.
    week_list = [
        (
            21
            if (stype == "POST" and season is not None and season <= 2020 and week == 22)
            else 22
            if (stype == "POST" and season is not None and season >= 2021 and week == 23)
            else week
        )
        for season, week, stype in zip(season_list, week_list, stype_list)
    ]
    for i in range(len(raw)):
        gsis_id, season, week = gsis_list[i], season_list[i], week_list[i]
        if not gsis_id or season is None or week is None:
            continue
        row = {db_col: col_lists[db_col][i] for db_col in target_map}
        generic.setdefault((season, week, gsis_id), row)
        exact.setdefault((season, week, gsis_id, stype_list[i]), row)
    return exact, generic


def _src_value(rec, candidates):
    for col in candidates:
        if col in rec and rec.get(col) is not None:
            # NaN check for scalar values.
            try:
                if pd.isna(rec.get(col)):
                    continue
            except (TypeError, ValueError):
                pass
            return rec.get(col)
    # Fall back to the first candidate even if it was NaN/None (becomes None later).
    for col in candidates:
        if col in rec:
            return rec.get(col)
    return None


_PLAYER_INT_COLS = {
    "season", "week", "completions", "attempts", "passing_tds", "interceptions",
    "sacks_suffered", "carries", "rushing_tds", "rushing_fumbles_lost",
    "rushing_first_downs", "targets", "receptions", "receiving_tds",
    "receiving_fumbles_lost", "receiving_first_downs", "anytime_tds",
    "special_teams_tds",
}
_PLAYER_FLOAT_COLS = {
    "passing_yards", "passing_air_yards", "passing_yards_after_catch",
    "passing_epa", "passing_cpoe", "pacr", "rushing_yards", "rushing_epa",
    "receiving_yards", "receiving_air_yards", "receiving_yards_after_catch",
    "receiving_epa", "racr", "target_share", "air_yards_share", "wopr",
    "offense_snaps", "offense_pct", "st_snaps", "st_pct",
    "ngs_avg_time_to_throw", "ngs_cpoe", "ngs_aggressiveness",
    "ngs_rush_yards_over_expected", "ngs_pct_8_defenders",
    "ngs_avg_separation", "ngs_avg_cushion", "ngs_avg_yac_above_exp",
}


def ingest_player_week_stats(seasons=None, cache_dir=None, conn=None, db_path=None):
    """Load ``stats_player_week_{season}.parquet`` into ``nfl_player_week_stats``.

    Drops team-level ``player_id``-null rows, keeps offensive prop-eligible
    players (``QB/RB/FB/WR/TE`` or any non-zero counting stat in
    ``attempts/carries/targets/receptions/passing_yards/rushing_yards/
    receiving_yards/rushing_tds/receiving_tds``), computes ``anytime_tds``
    (rushing + receiving + special-teams + fumble-recovery TDs; passing TDs
    excluded), joins snap counts with the verified 2-tier recipe (cross-season
    ``gsis_id <-> pfr_id`` bridge on ``(game_id, pfr_player_id)``, then
    ``(game_id, team, norm_name)`` fallback), left-joins NGS passing/rushing/
    receiving on ``(season, week, player_gsis_id)`` after filtering
    ``week == 0`` summary rows, and upserts. Returns rows written.
    """
    cache_dir = _resolve_cache(cache_dir)
    if seasons is None:
        seasons = _default_seasons()
    seasons = sorted({int(s) for s in seasons})

    # Cross-season bridge: use every roster file present in the cache (plus the
    # requested seasons) so a PFR id learned in another season still joins.
    discovered = set()
    try:
        for filename in os.listdir(cache_dir):
            match = re.fullmatch(r"roster_(\d+)\.parquet", filename)
            if match:
                discovered.add(int(match.group(1)))
    except OSError:
        discovered = set()
    bridge_seasons = sorted(
        s for s in (discovered | set(seasons))
        if _nonempty(os.path.join(cache_dir, f"roster_{s}.parquet"))
    )
    if bridge_seasons:
        roster_rows_by_season, gsis_to_pfrs, _pfr_to_gsis, gsis_to_espn = (
            build_cross_season_roster_bridge(bridge_seasons, cache_dir)
        )
    else:
        roster_rows_by_season, gsis_to_pfrs, gsis_to_espn = {}, {}, {}
    roster_lookup = {}
    for season_key, frame in roster_rows_by_season.items():
        if frame is None or len(frame) == 0:
            continue
        for rec in frame.to_dict(orient="records"):
            roster_lookup[(int(rec["season"]), rec["gsis_id"])] = (
                rec.get("espn_id"), rec.get("pfr_id"),
            )

    ngs_lookups = {kind: _ngs_lookup(cache_dir, kind) for kind in _NGS_KINDS}

    total = 0
    for season in seasons:
        path = os.path.join(cache_dir, f"stats_player_week_{season}.parquet")
        if not _nonempty(path):
            raise FileNotFoundError(path)
        raw = pd.read_parquet(path)
        if raw is None or len(raw) == 0:
            continue
        df = raw.copy()
        if "season" in df.columns:
            season_num = pd.to_numeric(df["season"], errors="coerce")
            df = df.loc[season_num.isna() | (season_num == season)].copy()
            if df.empty:
                continue
        pid_col = _first_col(df, ["player_id", "gsis_id"])
        if pid_col is None:
            raise ValueError(f"{path}: no player_id/gsis_id column")
        df["_player_id_clean"] = df[pid_col].map(_id_or_none)
        # Drop the 13-22 team-level penalty/misc rows per season (null player_id).
        df = df[df["_player_id_clean"].notna() & (df["_player_id_clean"] != "")].copy()
        if df.empty:
            continue
        pos_col = _first_col(df, ["position"])
        if pos_col is not None:
            df["_position_clean"] = df[pos_col].map(
                lambda v: (_text_or_none(v).upper() if _text_or_none(v) is not None else None)
            )
        else:
            df["_position_clean"] = None
        nonzero = pd.Series(False, index=df.index)
        for col in _PLAYER_NONZERO_COLS:
            if col in df.columns:
                nonzero = nonzero | (pd.to_numeric(df[col], errors="coerce").fillna(0) != 0)
        df = df[df["_position_clean"].isin(_PLAYER_ELIGIBLE_POSITIONS) | nonzero].copy()
        if df.empty:
            continue
        game_col = _first_col(df, ["game_id"])
        if game_col is None:
            continue
        df["_game_id_clean"] = df[game_col].map(_text_or_none)
        df = df[df["_game_id_clean"].notna()].copy()
        # Source duplicates on the conflict key keep the first row; the joins
        # below use dict lookups so they can never fan out.
        df = df.drop_duplicates(subset=["_game_id_clean", "_player_id_clean"], keep="first")
        assert not df.duplicated(subset=["_game_id_clean", "_player_id_clean"]).any()

        # anytime_tds: rushing + receiving + special-teams + fumble-recovery TDs.
        # Passing TDs are strictly excluded.
        anytime = pd.Series(0.0, index=df.index)
        for candidates in (
            ["rushing_tds"], ["receiving_tds"], ["special_teams_tds"],
            ["fumble_recovery_tds", "fumble_recovery_td", "fumble_recovery_touchdowns"],
        ):
            src = _first_col(df, candidates)
            if src is not None:
                anytime = anytime + pd.to_numeric(df[src], errors="coerce").fillna(0)
        df["_anytime_tds"] = anytime.map(lambda v: int(v) if _float_or_none(v) is not None else 0)

        tier1, tier2 = _snap_lookup(cache_dir, season)

        records = []
        for rec in df.to_dict(orient="records"):
            player_id = rec.get("_player_id_clean")
            game_id = rec.get("_game_id_clean")
            season_val = _int_or_none(_src_value(rec, ["season"])) or season
            week_val = _int_or_none(_src_value(rec, ["week"]))
            season_type = _text_or_none(_src_value(rec, ["season_type", "game_type"]))
            player_name = _text_or_none(_src_value(rec, ["player_name", "full_name", "name"]))
            display_name = _text_or_none(
                _src_value(rec, ["player_display_name", "player_name", "full_name", "name"])
            )
            if player_name is None:
                player_name = display_name
            position = rec.get("_position_clean") or _text_or_none(rec.get("position"))
            if position is not None:
                position = str(position).strip().upper() or None
            position_group = _text_or_none(_src_value(rec, ["position_group"]))
            team = _norm_team_value(_src_value(rec, ["team", "team_abbr"]))
            opponent = _norm_team_value(
                _src_value(rec, ["opponent_team", "opponent", "opponent_abbr"]))

            roster_espn, roster_pfr = roster_lookup.get((season_val, player_id), (None, None))
            if roster_espn is None:
                roster_espn = gsis_to_espn.get(player_id)
            # Tier 1: (game_id, pfr_id == pfr_player_id) via the cross-season bridge.
            snap_row = None
            matched_pfr = None
            candidate_pfrs = set(gsis_to_pfrs.get(player_id, set()))
            if roster_pfr:
                candidate_pfrs.add(roster_pfr)
            ordered_pfrs = ([roster_pfr] if roster_pfr else []) + sorted(
                candidate_pfrs - {roster_pfr}
            )
            for cand in ordered_pfrs:
                if cand and (game_id, cand) in tier1:
                    snap_row = tier1[(game_id, cand)]
                    matched_pfr = cand
                    break
            # Tier 2 fallback: (game_id, team, norm_name).
            if snap_row is None:
                norm_name = normalize_nfl_player_name(display_name or player_name)
                if norm_name and team:
                    snap_row = tier2.get((game_id, team, norm_name))
            pfr_id = roster_pfr or matched_pfr
            if pfr_id is None and gsis_to_pfrs.get(player_id):
                pfr_id = sorted(gsis_to_pfrs[player_id])[0]

            # NGS: exact season_type match preferred, else generic key. Dict
            # lookups guarantee zero join fan-out / duplicate (game_id, player_id).
            ngs_values = {}
            for kind in _NGS_KINDS:
                exact, generic = ngs_lookups[kind]
                row = None
                if season_type is not None:
                    row = exact.get((season_val, week_val, player_id, season_type))
                if row is None:
                    row = generic.get((season_val, week_val, player_id))
                if row:
                    ngs_values.update(row)

            out = {
                "game_id": game_id,
                "season": season_val,
                "week": week_val,
                "season_type": season_type,
                "player_id": player_id,
                "player_name": player_name,
                "player_display_name": display_name,
                "position": position,
                "position_group": position_group,
                "team": team,
                "opponent": opponent,
                "espn_id": roster_espn,
                "pfr_id": pfr_id,
                "anytime_tds": rec.get("_anytime_tds"),
            }
            for col in _PLAYER_WEEK_COLS:
                if col in out:
                    continue
                if col in ngs_values:
                    out[col] = ngs_values[col]
                elif snap_row is not None and col in snap_row:
                    out[col] = snap_row[col]
                elif col == "interceptions":
                    out[col] = _src_value(rec, ["passing_interceptions", "interceptions"])
                    out[col] = _int_or_none(out[col])
                elif col in _PLAYER_INT_COLS:
                    out[col] = _int_or_none(rec.get(col))
                elif col in _PLAYER_FLOAT_COLS:
                    out[col] = _float_or_none(rec.get(col))
                else:
                    out[col] = rec.get(col)
            records.append(out)

        if not records:
            continue
        out_df = pd.DataFrame(records, columns=list(_PLAYER_WEEK_COLS))
        assert not out_df.duplicated(subset=["game_id", "player_id"]).any(), (
            "duplicate (game_id, player_id) rows after joins"
        )
        total += int(nfl_db.upsert_player_week_stats(out_df, conn=conn, db_path=db_path))
    return int(total)


# ---------------------------------------------------------------------------
# Orchestrator
# ---------------------------------------------------------------------------
def _table_counts(conn):
    counts = {}
    for table in _COUNT_TABLES:
        try:
            counts[table] = int(conn.execute(f"SELECT COUNT(*) FROM {table}").fetchone()[0])
        except sqlite3.OperationalError as exc:
            if "no such table" not in str(exc):
                raise
            counts[table] = 0
    return counts


def _spread_snapshot(conn, seasons):
    expected = {}
    for season in seasons:
        expected.update(_KNOWN_SPREADS.get(int(season), {}))
    found = []
    for game_id, want in expected.items():
        row = conn.execute("SELECT spread_line FROM nfl_games WHERE game_id = ?", (game_id,)).fetchone()
        got = None if row is None else row[0]
        found.append({"game_id": game_id, "spread_line": got, "expected": want})
    return found


def sync_all(seasons=None, refresh_current=False, offline=False, db_path=None, cache_dir=None,
             force=False, ttl_hours=DEFAULT_TTL_HOURS, current_season=None,
             include_players=False, players_only=False):
    """Cache nflverse files and ingest games, play-by-play, and injuries.

    ``seasons`` defaults to ``NFL_TRAINING_START_SEASON`` through the current
    NFL season. With ``include_players=True`` the roster map and player-week
    stats (with snap counts and NGS) are also ingested. With
    ``players_only=True`` only the player targets are cached/ingested and the
    Phase 1 tables (games, team/QB week stats, injuries) are left untouched.
    """
    if players_only:
        include_players = True
    if seasons is None:
        seasons = _default_seasons()
    seasons = sorted({int(s) for s in seasons})
    cache_dir = _resolve_cache(cache_dir)
    cache_report = sync_nflverse_cache(
        cache_dir=cache_dir,
        seasons=seasons,
        current_season=current_season,
        force=force,
        offline=offline,
        ttl_hours=ttl_hours,
        refresh_current=refresh_current,
        include_players=include_players,
        players_only=players_only,
    )
    conn = nfl_db.get_connection(db_path)
    try:
        if players_only:
            roster_upserted = ingest_roster_map(seasons, cache_dir=cache_dir, conn=conn)
            players_upserted = ingest_player_week_stats(seasons, cache_dir=cache_dir, conn=conn)
            counts = _table_counts(conn)
            return {
                "seasons": seasons,
                "cache": cache_report,
                "games_upserted": 0,
                "pbp": [],
                "injuries_upserted": 0,
                "roster_map_upserted": int(roster_upserted),
                "player_week_upserted": int(players_upserted),
                "players_upserted": int(players_upserted),
                "include_players": True,
                "players_only": True,
                "table_counts": counts,
                "spreads": [],
            }
        games_upserted = ingest_games(cache_dir, seasons, conn=conn)
        games = nfl_db.load_games(season=seasons, conn=conn)
        pbp = []
        for season in seasons:
            season_games = games.loc[games["season"] == season] if not games.empty else games
            pbp.append(ingest_pbp_season(
                season,
                cache_dir=cache_dir,
                conn=conn,
                games_df=season_games,
            ))
            print(
                f"pbp {season}: team_rows={pbp[-1]['team_rows']} qb_rows={pbp[-1]['qb_rows']}",
                flush=True,
            )
        injuries_upserted = ingest_injuries(seasons, cache_dir=cache_dir, conn=conn)
        roster_upserted = 0
        players_upserted = 0
        if include_players:
            roster_upserted = ingest_roster_map(seasons, cache_dir=cache_dir, conn=conn)
            players_upserted = ingest_player_week_stats(seasons, cache_dir=cache_dir, conn=conn)
            print(
                f"players: roster_rows={roster_upserted} player_week_rows={players_upserted}",
                flush=True,
            )
        counts = _table_counts(conn)
        spreads = _spread_snapshot(conn, seasons)
    finally:
        conn.close()
    return {
        "seasons": seasons,
        "cache": cache_report,
        "games_upserted": int(games_upserted),
        "pbp": pbp,
        "injuries_upserted": int(injuries_upserted),
        "roster_map_upserted": int(roster_upserted),
        "player_week_upserted": int(players_upserted),
        "players_upserted": int(players_upserted),
        "include_players": bool(include_players),
        "players_only": bool(players_only),
        "table_counts": counts,
        "spreads": spreads,
    }


def _print_summary(summary):
    print("table counts:", flush=True)
    for table, count in summary["table_counts"].items():
        print(f"  {table}: {count}", flush=True)
    print("spread checks (sportsbook home spread; negative = home favored):", flush=True)
    mismatches = []
    for row in summary["spreads"]:
        got = row["spread_line"]
        print(f"  {row['game_id']}: spread_line={got} expected={row['expected']}", flush=True)
        if got is None or abs(float(got) - float(row["expected"])) > 1e-6:
            mismatches.append(row)
    if mismatches:
        raise SystemExit(
            "spread_line sign check failed: "
            + ", ".join(f"{row['game_id']}={row['spread_line']}" for row in mismatches)
        )


def main(argv=None):
    parser = argparse.ArgumentParser(description="Sync nflverse NFL data into nfl_model.db")
    parser.add_argument("--seasons", default=None, help="Season or range, e.g. 2020-2026 or 2024,2025")
    parser.add_argument("--offline", action="store_true", help="Use the local cache only; do not download")
    parser.add_argument("--refresh-current", action="store_true", help="Re-download games.csv and the current season")
    parser.add_argument("--force", action="store_true", help="Re-download cached historical seasons too")
    parser.add_argument("--ttl-hours", type=float, default=DEFAULT_TTL_HOURS, help="TTL for games.csv and the current season (default 6)")
    parser.add_argument("--db", default=None, help="SQLite path (default: data/nfl_model.db)")
    parser.add_argument("--cache-dir", default=None, help="nflverse cache directory (default: data/nfl_cache)")
    parser.add_argument("--players-only", action="store_true", help="Only ingest roster map and player-week stats (with snaps/NGS); leave Phase 1 tables untouched")
    parser.add_argument("--include-players", action="store_true", help="Also ingest roster map and player-week stats during a full sync")
    args = parser.parse_args(argv)
    seasons = _parse_seasons(args.seasons) if args.seasons else None
    summary = sync_all(
        seasons=seasons,
        refresh_current=args.refresh_current,
        offline=args.offline,
        db_path=args.db,
        cache_dir=args.cache_dir,
        force=args.force,
        ttl_hours=args.ttl_hours,
        include_players=args.include_players,
        players_only=args.players_only,
    )
    _print_summary(summary)
    return summary


if __name__ == "__main__":
    main()
