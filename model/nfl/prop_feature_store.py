"""
Point-in-time NFL player-prop feature store (2020-present).

Every ``(season, week)`` batch is featurized from state built ONLY from
strictly earlier ``(season, week)`` batches, then that week's player / team
results are applied to the state.  Training replay and live serving share
the exact same ``_featurize_player`` code path, so train/serve parity is
exact (0.0 max abs diff when the server state is fit through the week
before the target week).

Design notes (following Phase 1 ``model.nfl.feature_store`` conventions):
* weather/dome handling, rest / divisional / playoff flags and EWMA decay
  mirror Phase 1 (indoor forces wind/temp/precip features to zero);
* the production DB is opened strictly read-only
  (``file:{path}?mode=ro``) whenever it exists on disk;
* position priors are empirical, point-in-time running means per position
  bucket (FB normalized to RB).  They are updated only after a week batch
  is recorded, never precomputed from the full database, so mutating a
  future week cannot change earlier features.  Hard-coded league defaults
  cover the cold start before any week has been recorded;
* per-player EWMAs get empirical-Bayes shrinkage toward the position
  prior while a metric has been observed fewer than four times, and a
  cross-season offseason shrinkage ``0.70 * prior + 0.30 * position_prior``
  (applied once per season gap, permanently at recording time and
  virtually - without mutation - when serving a new-season slate).
"""
from collections import defaultdict
import math
import os
import re
import sqlite3
import sys
import unicodedata

import pandas as pd

_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

import config  # noqa: E402
from model.nfl.config import (  # noqa: E402
    NFL_STADIUMS,
    is_divisional_matchup,
    normalize_nfl_team_abbrev,
)

try:  # canonical prop-type strings live in espn_props; fall back gracefully.
    from model.nfl.espn_props import NFL_PROP_TYPES  # noqa: E402
except Exception:  # pragma: no cover - espn_props is importable in practice
    NFL_PROP_TYPES = (
        "Passing Yards",
        "Rushing Yards",
        "Receiving Yards",
        "Receptions",
        "Anytime TD",
        "Passing TDs",
    )

# ---------------------------------------------------------------------------
# Canonical feature list (all finite floats, no market-odds inputs beyond the
# pre-game spread/total which are explicit game-script features per spec)
# ---------------------------------------------------------------------------
NFL_PROP_FEATURES = [
    # Role & experience
    "is_qb", "is_rb", "is_wr", "is_te", "is_starting_qb",
    "prior_games", "season_games_played", "same_team_games",
    "weeks_since_last_game", "is_rookie_or_new",
    # Snaps
    "offense_pct_ewma3", "offense_pct_ewma8",
    "offense_snaps_ewma3", "offense_snaps_ewma8", "snap_trend",
    # Passing
    "attempts_ewma3", "attempts_ewma8", "completions_ewma5",
    "passing_yards_ewma3", "passing_yards_ewma8", "passing_yards_std8",
    "passing_tds_ewma5", "passing_tds_ewma12",
    "passing_epa_ewma5", "passing_air_yards_ewma5", "yards_per_attempt_ewma8",
    # Rushing
    "carries_ewma3", "carries_ewma8", "carry_share_ewma5",
    "rushing_yards_ewma3", "rushing_yards_ewma8", "rushing_yards_std8",
    "rushing_tds_ewma8", "rushing_epa_ewma5", "yards_per_carry_ewma8",
    # Receiving
    "targets_ewma3", "targets_ewma8",
    "receptions_ewma3", "receptions_ewma8", "receptions_std8",
    "receiving_yards_ewma3", "receiving_yards_ewma8", "receiving_yards_std8",
    "receiving_tds_ewma8", "target_share_ewma3", "target_share_ewma8",
    "air_yards_share_ewma5", "wopr_ewma5", "catch_rate_ewma8",
    "yards_per_target_ewma8", "receiving_epa_ewma5",
    # Scoring & touches
    "anytime_td_rate_ewma8", "anytime_td_rate_career", "anytime_tds_ewma8",
    "total_touches_ewma5", "first_downs_ewma5",
    # Next Gen Stats
    "ngs_cpoe_ewma5", "ngs_avg_time_to_throw_ewma5", "ngs_aggressiveness_ewma5",
    "ngs_ryoe_ewma5", "ngs_pct_8_defenders_ewma5",
    "ngs_separation_ewma5", "ngs_cushion_ewma5", "ngs_yac_above_exp_ewma5",
    # Game script, market & team environment (pre-game only)
    "team_spread", "game_total", "implied_team_total", "implied_opp_total",
    "is_home", "is_divisional", "is_playoff",
    "rest_days", "is_short_week", "is_post_bye",
    "team_plays_ewma5", "team_pass_rate_ewma5", "team_pass_rate_oe_ewma5",
    "team_off_epa_ewma5", "team_off_pass_epa_ewma5", "team_off_rush_epa_ewma5",
    "team_qb_pass_yds_ewma5",
    # Opponent defense matchup (strictly prior games)
    "opp_def_epa_ewma5", "opp_def_pass_epa_ewma5", "opp_def_rush_epa_ewma5",
    "opp_def_sack_rate_ewma5",
    "opp_allowed_pass_yds_ewma6", "opp_allowed_pass_tds_ewma6",
    "opp_allowed_rush_yds_pos_ewma6", "opp_allowed_rec_yds_pos_ewma6",
    "opp_allowed_rec_pos_ewma6", "opp_allowed_td_pos_ewma6",
    # Weather & venue
    "is_dome", "wind_mph", "wind_above_15", "temp_below_35", "is_precip",
    # Pre-game injury & teammate usage redistribution
    "player_is_questionable", "teammate_target_share_out",
    "teammate_carry_share_out", "team_prev_qb_out",
]

PROP_FEATURES = NFL_PROP_FEATURES  # alias

_CONTEXT_FEATURES = [
    "is_qb", "is_rb", "is_wr", "is_te", "is_starting_qb",
    "prior_games", "season_games_played", "same_team_games",
    "weeks_since_last_game", "is_rookie_or_new",
    "offense_pct_ewma3", "offense_pct_ewma8",
    "offense_snaps_ewma3", "offense_snaps_ewma8", "snap_trend",
    "team_spread", "game_total", "implied_team_total", "implied_opp_total",
    "is_home", "is_divisional", "is_playoff",
    "rest_days", "is_short_week", "is_post_bye",
    "team_plays_ewma5", "team_pass_rate_ewma5", "team_pass_rate_oe_ewma5",
    "team_off_epa_ewma5", "team_off_pass_epa_ewma5", "team_off_rush_epa_ewma5",
    "team_qb_pass_yds_ewma5",
    "opp_def_epa_ewma5", "opp_def_pass_epa_ewma5", "opp_def_rush_epa_ewma5",
    "opp_def_sack_rate_ewma5",
    "opp_allowed_pass_yds_ewma6", "opp_allowed_pass_tds_ewma6",
    "opp_allowed_rush_yds_pos_ewma6", "opp_allowed_rec_yds_pos_ewma6",
    "opp_allowed_rec_pos_ewma6", "opp_allowed_td_pos_ewma6",
    "is_dome", "wind_mph", "wind_above_15", "temp_below_35", "is_precip",
    "player_is_questionable", "teammate_target_share_out",
    "teammate_carry_share_out", "team_prev_qb_out",
]

_PASSING_FEATURES = [
    "attempts_ewma3", "attempts_ewma8", "completions_ewma5",
    "passing_yards_ewma3", "passing_yards_ewma8", "passing_yards_std8",
    "passing_tds_ewma5", "passing_tds_ewma12",
    "passing_epa_ewma5", "passing_air_yards_ewma5", "yards_per_attempt_ewma8",
    "ngs_cpoe_ewma5", "ngs_avg_time_to_throw_ewma5", "ngs_aggressiveness_ewma5",
    "rushing_yards_ewma3", "carries_ewma3",
]
_RUSHING_FEATURES = [
    "carries_ewma3", "carries_ewma8", "carry_share_ewma5",
    "rushing_yards_ewma3", "rushing_yards_ewma8", "rushing_yards_std8",
    "rushing_tds_ewma8", "rushing_epa_ewma5", "yards_per_carry_ewma8",
    "ngs_ryoe_ewma5", "ngs_pct_8_defenders_ewma5",
    "total_touches_ewma5", "first_downs_ewma5",
]
_RECEIVING_FEATURES = [
    "targets_ewma3", "targets_ewma8",
    "receptions_ewma3", "receptions_ewma8", "receptions_std8",
    "receiving_yards_ewma3", "receiving_yards_ewma8", "receiving_yards_std8",
    "receiving_tds_ewma8", "target_share_ewma3", "target_share_ewma8",
    "air_yards_share_ewma5", "wopr_ewma5", "catch_rate_ewma8",
    "yards_per_target_ewma8", "receiving_epa_ewma5",
    "ngs_separation_ewma5", "ngs_cushion_ewma5", "ngs_yac_above_exp_ewma5",
    "total_touches_ewma5", "first_downs_ewma5",
    "carries_ewma3", "rushing_yards_ewma3",
]
_SCORING_FEATURES = [
    "anytime_td_rate_ewma8", "anytime_td_rate_career", "anytime_tds_ewma8",
    "rushing_tds_ewma8", "receiving_tds_ewma8", "passing_tds_ewma5",
    "total_touches_ewma5", "first_downs_ewma5",
    "carries_ewma8", "carry_share_ewma5",
    "targets_ewma8", "target_share_ewma8", "receptions_ewma8",
    "receiving_yards_ewma8", "rushing_yards_ewma8",
]


def _scoped(*groups):
    wanted = set()
    for group in groups:
        wanted.update(group)
    return [name for name in NFL_PROP_FEATURES if name in wanted]


PROP_FEATURE_COLUMNS = {
    "Passing Yards": _scoped(_CONTEXT_FEATURES, _PASSING_FEATURES),
    "Rushing Yards": _scoped(_CONTEXT_FEATURES, _RUSHING_FEATURES),
    "Receiving Yards": _scoped(_CONTEXT_FEATURES, _RECEIVING_FEATURES),
    "Receptions": _scoped(_CONTEXT_FEATURES, _RECEIVING_FEATURES),
    "Anytime TD": _scoped(_CONTEXT_FEATURES, _SCORING_FEATURES),
    "Passing TDs": _scoped(_CONTEXT_FEATURES, _PASSING_FEATURES),
}
NFL_PROP_FEATURE_COLUMNS = PROP_FEATURE_COLUMNS  # alias
# Key the mappings by the canonical imported prop types (identical strings).
PROP_FEATURE_COLUMNS = {
    prop_type: PROP_FEATURE_COLUMNS[prop_type] for prop_type in NFL_PROP_TYPES
}

PROP_TARGET_COLUMNS = {
    "Passing Yards": "y_passing_yards",
    "Rushing Yards": "y_rushing_yards",
    "Receiving Yards": "y_receiving_yards",
    "Receptions": "y_receptions",
    "Anytime TD": "y_anytime_td",
    "Passing TDs": "y_passing_tds",
}
PROP_TARGET_COLUMNS = {pt: PROP_TARGET_COLUMNS[pt] for pt in NFL_PROP_TYPES}

PROP_ELIGIBILITY_COLUMNS = {
    "Passing Yards": "elig_passing",
    "Rushing Yards": "elig_rushing",
    "Receiving Yards": "elig_receiving",
    "Receptions": "elig_receiving",
    "Anytime TD": "elig_anytime_td",
    "Passing TDs": "elig_passing",
}
PROP_ELIGIBILITY_COLUMNS = {pt: PROP_ELIGIBILITY_COLUMNS[pt] for pt in NFL_PROP_TYPES}

TARGET_COLUMNS = [
    "y_passing_yards", "y_rushing_yards", "y_receiving_yards",
    "y_receptions", "y_passing_tds", "y_anytime_td", "y_anytime_td_count",
]
ELIGIBILITY_COLUMNS = [
    "elig_passing", "elig_rushing", "elig_receiving", "elig_anytime_td",
]

META_COLUMNS = [
    "game_id", "season", "week", "game_type", "gameday",
    "home_team", "away_team", "home_rest", "away_rest",
    "spread_line", "total_line", "div_game", "roof", "temp", "wind",
    "location", "home_qb_id", "away_qb_id", "home_qb_name", "away_qb_name",
    "player_id", "player_name", "player_display_name",
    "position", "position_bucket", "team", "opponent", "espn_id",
]
OUTPUT_COLUMNS = META_COLUMNS + NFL_PROP_FEATURES + TARGET_COLUMNS + ELIGIBILITY_COLUMNS

# ---------------------------------------------------------------------------
# Constants (Phase 1 conventions)
# ---------------------------------------------------------------------------
SEASON_WEEK_STRIDE = 30
REST_DEFAULT = 7.0
SHORT_WEEK_MAX_REST = 6.0
BYE_MIN_REST = 13.0
WIND_DEFAULT = 7.0
MIN_GAMES_SHRINK = 4          # empirical-Bayes shrinkage below this many obs
OFFSEASON_KEEP = 0.70         # 0.70 * prior + 0.30 * position_prior
GAME_TOTAL_DEFAULT = 44.5
TEAM_SACK_RATE_DEFAULT = 0.065

_INDOOR_ROOFS = {"dome", "closed"}
_OUTDOOR_ROOFS = {"outdoors", "open"}
_OFFENSIVE_RAW_POSITIONS = {"QB", "RB", "WR", "TE", "FB"}
_NAME_SUFFIXES = {"jr", "sr", "ii", "iii", "iv", "v"}

# (feature_name, base_metric_key, span)  alpha = 2 / (span + 1)
EWMA_SPECS = [
    ("offense_pct_ewma3", "offense_pct", 3),
    ("offense_pct_ewma8", "offense_pct", 8),
    ("offense_snaps_ewma3", "offense_snaps", 3),
    ("offense_snaps_ewma8", "offense_snaps", 8),
    ("attempts_ewma3", "attempts", 3),
    ("attempts_ewma8", "attempts", 8),
    ("completions_ewma5", "completions", 5),
    ("passing_yards_ewma3", "passing_yards", 3),
    ("passing_yards_ewma8", "passing_yards", 8),
    ("passing_tds_ewma5", "passing_tds", 5),
    ("passing_tds_ewma12", "passing_tds", 12),
    ("passing_epa_ewma5", "passing_epa", 5),
    ("passing_air_yards_ewma5", "passing_air_yards", 5),
    ("yards_per_attempt_ewma8", "yards_per_attempt", 8),
    ("carries_ewma3", "carries", 3),
    ("carries_ewma8", "carries", 8),
    ("carry_share_ewma5", "carry_share", 5),
    ("rushing_yards_ewma3", "rushing_yards", 3),
    ("rushing_yards_ewma8", "rushing_yards", 8),
    ("rushing_tds_ewma8", "rushing_tds", 8),
    ("rushing_epa_ewma5", "rushing_epa", 5),
    ("yards_per_carry_ewma8", "yards_per_carry", 8),
    ("targets_ewma3", "targets", 3),
    ("targets_ewma8", "targets", 8),
    ("receptions_ewma3", "receptions", 3),
    ("receptions_ewma8", "receptions", 8),
    ("receiving_yards_ewma3", "receiving_yards", 3),
    ("receiving_yards_ewma8", "receiving_yards", 8),
    ("receiving_tds_ewma8", "receiving_tds", 8),
    ("target_share_ewma3", "target_share", 3),
    ("target_share_ewma8", "target_share", 8),
    ("air_yards_share_ewma5", "air_yards_share", 5),
    ("wopr_ewma5", "wopr", 5),
    ("catch_rate_ewma8", "catch_rate", 8),
    ("yards_per_target_ewma8", "yards_per_target", 8),
    ("receiving_epa_ewma5", "receiving_epa", 5),
    ("anytime_td_rate_ewma8", "anytime_td_binary", 8),
    ("anytime_tds_ewma8", "anytime_tds", 8),
    ("total_touches_ewma5", "total_touches", 5),
    ("first_downs_ewma5", "first_downs", 5),
    ("ngs_cpoe_ewma5", "ngs_cpoe", 5),
    ("ngs_avg_time_to_throw_ewma5", "ngs_avg_time_to_throw", 5),
    ("ngs_aggressiveness_ewma5", "ngs_aggressiveness", 5),
    ("ngs_ryoe_ewma5", "ngs_ryoe", 5),
    ("ngs_pct_8_defenders_ewma5", "ngs_pct_8_defenders", 5),
    ("ngs_separation_ewma5", "ngs_separation", 5),
    ("ngs_cushion_ewma5", "ngs_cushion", 5),
    ("ngs_yac_above_exp_ewma5", "ngs_yac_above_exp", 5),
]
_FEATURE_METRIC = {name: metric for name, metric, _span in EWMA_SPECS}
_INTERNAL_SPECS = [
    ("passing_yards_ewma5_internal", "passing_yards", 5),
    ("target_share_ewma5_internal", "target_share", 5),
]
_INTERNAL_METRIC = {name: metric for name, metric, _span in _INTERNAL_SPECS}
_ALL_EWMA_SPECS = EWMA_SPECS + _INTERNAL_SPECS
_PRIOR_METRICS = sorted({metric for _f, metric, _s in _ALL_EWMA_SPECS} | {"receiving_air_yards"})

# Hard-coded cold-start position priors (per-game means).  Once weeks are
# recorded these are replaced by point-in-time empirical bucket means.
_DEFAULT_POSITION_PRIORS = {
    "QB": {
        "offense_pct": 0.97, "offense_snaps": 68.0, "attempts": 33.0,
        "completions": 22.0, "passing_yards": 235.0, "passing_tds": 1.5,
        "passing_epa": 1.0, "passing_air_yards": 255.0,
        "carries": 5.0, "carry_share": 0.08, "rushing_yards": 22.0,
        "rushing_tds": 0.25, "rushing_epa": 0.0,
        "targets": 0.0, "receptions": 0.0, "receiving_yards": 0.0,
        "receiving_tds": 0.0, "target_share": 0.0, "air_yards_share": 0.0,
        "wopr": 0.0, "receiving_epa": 0.0, "receiving_air_yards": 0.0,
        "anytime_tds": 0.25, "anytime_td_binary": 0.20,
        "total_touches": 5.0, "first_downs": 1.5,
        "yards_per_attempt": 7.1, "yards_per_carry": 4.4,
        "catch_rate": 0.0, "yards_per_target": 0.0,
        "ngs_cpoe": 0.0, "ngs_avg_time_to_throw": 2.65,
        "ngs_aggressiveness": 14.0, "ngs_ryoe": 0.0,
        "ngs_pct_8_defenders": 0.18, "ngs_separation": 0.0,
        "ngs_cushion": 0.0, "ngs_yac_above_exp": 0.0,
    },
    "RB": {
        "offense_pct": 0.50, "offense_snaps": 35.0, "attempts": 0.2,
        "completions": 0.0, "passing_yards": 1.0, "passing_tds": 0.02,
        "passing_epa": 0.0, "passing_air_yards": 0.0,
        "carries": 11.0, "carry_share": 0.35, "rushing_yards": 45.0,
        "rushing_tds": 0.35, "rushing_epa": 0.0,
        "targets": 3.5, "receptions": 2.8, "receiving_yards": 22.0,
        "receiving_tds": 0.12, "target_share": 0.10, "air_yards_share": 0.07,
        "wopr": 0.18, "receiving_epa": -0.2, "receiving_air_yards": 25.0,
        "anytime_tds": 0.45, "anytime_td_binary": 0.35,
        "total_touches": 14.0, "first_downs": 2.5,
        "yards_per_attempt": 0.0, "yards_per_carry": 4.1,
        "catch_rate": 0.78, "yards_per_target": 7.5,
        "ngs_cpoe": 0.0, "ngs_avg_time_to_throw": 0.0,
        "ngs_aggressiveness": 0.0, "ngs_ryoe": 0.1,
        "ngs_pct_8_defenders": 0.22, "ngs_separation": 2.2,
        "ngs_cushion": 4.5, "ngs_yac_above_exp": -0.2,
    },
    "WR": {
        "offense_pct": 0.75, "offense_snaps": 55.0, "attempts": 0.3,
        "completions": 0.0, "passing_yards": 2.0, "passing_tds": 0.02,
        "passing_epa": 0.0, "passing_air_yards": 0.0,
        "carries": 0.8, "carry_share": 0.015, "rushing_yards": 4.0,
        "rushing_tds": 0.03, "rushing_epa": 0.0,
        "targets": 7.5, "receptions": 4.8, "receiving_yards": 63.0,
        "receiving_tds": 0.35, "target_share": 0.23, "air_yards_share": 0.25,
        "wopr": 0.48, "receiving_epa": 0.5, "receiving_air_yards": 75.0,
        "anytime_tds": 0.38, "anytime_td_binary": 0.30,
        "total_touches": 5.5, "first_downs": 2.8,
        "yards_per_attempt": 0.0, "yards_per_carry": 5.0,
        "catch_rate": 0.64, "yards_per_target": 8.4,
        "ngs_cpoe": 0.0, "ngs_avg_time_to_throw": 0.0,
        "ngs_aggressiveness": 0.0, "ngs_ryoe": 0.0,
        "ngs_pct_8_defenders": 0.0, "ngs_separation": 3.0,
        "ngs_cushion": 5.5, "ngs_yac_above_exp": 0.3,
    },
    "TE": {
        "offense_pct": 0.70, "offense_snaps": 50.0, "attempts": 0.1,
        "completions": 0.0, "passing_yards": 1.0, "passing_tds": 0.01,
        "passing_epa": 0.0, "passing_air_yards": 0.0,
        "carries": 0.2, "carry_share": 0.005, "rushing_yards": 1.0,
        "rushing_tds": 0.01, "rushing_epa": 0.0,
        "targets": 4.5, "receptions": 3.0, "receiving_yards": 33.0,
        "receiving_tds": 0.18, "target_share": 0.15, "air_yards_share": 0.14,
        "wopr": 0.30, "receiving_epa": 0.0, "receiving_air_yards": 40.0,
        "anytime_tds": 0.20, "anytime_td_binary": 0.16,
        "total_touches": 3.2, "first_downs": 1.6,
        "yards_per_attempt": 0.0, "yards_per_carry": 4.0,
        "catch_rate": 0.68, "yards_per_target": 7.3,
        "ngs_cpoe": 0.0, "ngs_avg_time_to_throw": 0.0,
        "ngs_aggressiveness": 0.0, "ngs_ryoe": 0.0,
        "ngs_pct_8_defenders": 0.0, "ngs_separation": 2.4,
        "ngs_cushion": 4.8, "ngs_yac_above_exp": 0.0,
    },
}
_GENERIC_PRIOR = {
    "offense_pct": 0.5, "offense_snaps": 35.0, "attempts": 5.0,
    "completions": 3.0, "passing_yards": 35.0, "passing_tds": 0.2,
    "carries": 4.0, "carry_share": 0.1, "rushing_yards": 18.0,
    "rushing_tds": 0.1, "targets": 3.0, "receptions": 2.0,
    "receiving_yards": 25.0, "receiving_tds": 0.1, "target_share": 0.08,
    "air_yards_share": 0.08, "wopr": 0.18, "anytime_tds": 0.2,
    "anytime_td_binary": 0.15, "total_touches": 6.0, "first_downs": 1.5,
    "yards_per_attempt": 7.0, "yards_per_carry": 4.2,
    "catch_rate": 0.65, "yards_per_target": 8.0,
}

_STD_PRIORS = {
    # bucket -> (passing_yards_std, rushing_yards_std, receiving_yards_std, receptions_std)
    "QB": (70.0, 18.0, 2.0, 0.3),
    "RB": (5.0, 28.0, 18.0, 1.8),
    "WR": (3.0, 10.0, 38.0, 2.2),
    "TE": (2.0, 5.0, 25.0, 1.9),
}

_OPP_ALLOWED_DEFAULTS = {
    "QB": {"pass_yards": 225.0, "pass_tds": 1.4, "rush_yards": 20.0,
           "receiving_yards": 0.0, "receptions": 0.0, "td_count": 0.25},
    "RB": {"pass_yards": 0.0, "pass_tds": 0.0, "rush_yards": 45.0,
           "receiving_yards": 12.0, "receptions": 1.8, "td_count": 0.45},
    "WR": {"pass_yards": 0.0, "pass_tds": 0.0, "rush_yards": 3.0,
           "receiving_yards": 55.0, "receptions": 4.0, "td_count": 0.38},
    "TE": {"pass_yards": 0.0, "pass_tds": 0.0, "rush_yards": 1.0,
           "receiving_yards": 30.0, "receptions": 2.5, "td_count": 0.20},
}

_TEAM_METRIC_DEFAULTS = {
    "plays": 64.0, "pass_rate": 0.60, "off_epa_per_play": 0.0,
    "off_pass_epa": 0.0, "off_rush_epa": 0.0,
    "def_epa_per_play": 0.0, "def_pass_epa": 0.0, "def_rush_epa": 0.0,
    "def_sack_rate": TEAM_SACK_RATE_DEFAULT,
}
_TEAM_METRICS = list(_TEAM_METRIC_DEFAULTS.keys())

_POSITION_BUCKET_ALIASES = {
    "QB": "QB", "HB": "RB", "FB": "RB", "RB": "RB", "TB": "RB",
    "WR": "WR", "FL": "WR", "SE": "WR", "SLOT": "WR",
    "TE": "TE",
}

_STATUS_NORMALIZE = {
    "o": "Out", "out": "Out",
    "d": "Doubtful", "doubtful": "Doubtful",
    "q": "Questionable", "questionable": "Questionable",
    "ir": "Injured Reserve", "injured reserve": "Injured Reserve",
    "injured-reserve": "Injured Reserve",
    "reserve/injured": "Injured Reserve", "reserve-injured": "Injured Reserve",
    "pup": "Injured Reserve",
}
_SEVERE_STATUSES = {"Out", "Doubtful", "Injured Reserve"}


# ---------------------------------------------------------------------------
# Small helpers
# ---------------------------------------------------------------------------
def _none_if_nan(value):
    if value is None or value is pd.NaT:
        return None
    if isinstance(value, float):
        return None if math.isnan(value) else value
    if isinstance(value, (int, str, bool)):
        return value
    try:
        if pd.isna(value):
            return None
    except (TypeError, ValueError):
        pass
    return value


def _finite(value, default=None):
    if value is None or value is pd.NaT:
        return default
    if isinstance(value, float):
        return value if math.isfinite(value) else default
    if isinstance(value, (int, str, bool)):
        try:
            out = float(value)
        except (TypeError, ValueError):
            return default
        return out if math.isfinite(out) else default
    value = _none_if_nan(value)
    if value is None:
        return default
    try:
        out = float(value)
    except (TypeError, ValueError):
        return default
    return out if math.isfinite(out) else default


def _clean_text(value):
    if value is None or value is pd.NaT:
        return None
    if isinstance(value, float) and math.isnan(value):
        return None
    if isinstance(value, str):
        text = value.strip()
        return text or None
    value = _none_if_nan(value)
    if value is None:
        return None
    text = str(value).strip()
    return text or None


_TEAM_CACHE = {}


def _norm_team(value):
    text = _clean_text(value)
    if text is None:
        return None
    cached = _TEAM_CACHE.get(text)
    if cached is not None:
        return cached
    result = normalize_nfl_team_abbrev(text) or text.upper()
    _TEAM_CACHE[text] = result
    return result


def _week_index(season, week):
    return int(season) * SEASON_WEEK_STRIDE + int(week)


def _alpha(span):
    return 2.0 / (float(span) + 1.0)


def _ewma_update(current, value, span):
    alpha = _alpha(span)
    if current is None:
        return float(value)
    return alpha * float(value) + (1.0 - alpha) * float(current)


_NAME_CACHE = {}


def _normalize_name(name):
    """Same normalization as ``model.nfl.data_sync.normalize_nfl_player_name``."""
    if name is None or name is pd.NaT:
        return ""
    if isinstance(name, float) and math.isnan(name):
        return ""
    if not isinstance(name, str):
        if _none_if_nan(name) is None:
            return ""
        name = str(name)
    cached = _NAME_CACHE.get(name)
    if cached is not None:
        return cached
    text = unicodedata.normalize("NFKD", name)
    text = text.encode("ascii", "ignore").decode("ascii").lower()
    tokens = re.findall(r"[a-z0-9]+", text)
    while tokens and tokens[-1] in _NAME_SUFFIXES:
        tokens.pop()
    result = "".join(tokens)
    _NAME_CACHE[name] = result
    return result


def _position_bucket(position):
    text = _clean_text(position)
    if text is None:
        return None
    key = re.sub(r"[^A-Za-z]", "", text).upper()
    if not key:
        return None
    if key in _POSITION_BUCKET_ALIASES:
        return _POSITION_BUCKET_ALIASES[key]
    # Tolerate strings like "WR1"/"RB2" (digits already stripped above) and
    # long forms.
    for prefix in ("QB", "RB", "WR", "TE"):
        if key.startswith(prefix):
            return prefix
    if key in ("HB", "FB", "TB"):
        return "RB"
    return key


def _raw_position(position):
    text = _clean_text(position)
    return text.upper() if text is not None else None


def _normalize_injury_status(raw):
    if raw is None:
        return None
    return _STATUS_NORMALIZE.get(str(raw).strip().lower())


def _is_indoor_like(game, home_team):
    """Phase 1 dome logic: explicit indoor, roof, neutral, then stadium."""
    indoor = game.get("indoor")
    if indoor is True:
        return True
    if indoor is False:
        return False
    roof = _clean_text(game.get("roof"))
    if roof is not None:
        key = roof.strip().lower()
        if key in _INDOOR_ROOFS:
            return True
        if key in _OUTDOOR_ROOFS:
            return False
    neutral = game.get("neutral_site")
    if neutral:
        return False
    if home_team:
        stadium = NFL_STADIUMS.get(home_team)
        return bool(stadium and stadium.roof_type == "dome")
    return False


def _std(values):
    vals = [float(v) for v in values if v is not None and math.isfinite(float(v))]
    if len(vals) < 2:
        return None
    mean = sum(vals) / len(vals)
    var = sum((v - mean) ** 2 for v in vals) / len(vals)  # population std
    return math.sqrt(var)


class _FeatureDict(dict):
    """Feature dict that also carries its pre-game eligibility mapping."""

    eligibility = None
    elig = None


def _resolve_db_path(db_path):
    path = db_path or config.NFL_DATABASE_PATH
    path = str(path)
    if path == ":memory:":
        raise ValueError("NFL prop feature store reads a file path; :memory: is not supported")
    path = os.path.abspath(path)
    if not os.path.exists(path):
        raise FileNotFoundError(path)
    return path


def _load_tables(db_path):
    """Read NFL tables strictly read-only."""
    conn = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
    try:
        conn.execute("PRAGMA query_only=ON")
        existing = {
            row[0] for row in conn.execute(
                "SELECT name FROM sqlite_master WHERE type='table'"
            ).fetchall()
        }

        def _read(table, columns=None):
            if table not in existing:
                return pd.DataFrame(columns=columns or [])
            sql = f"SELECT {columns} FROM {table}" if columns else f"SELECT * FROM {table}"
            return pd.read_sql_query(sql, conn)

        games = _read("nfl_games")
        players = _read("nfl_player_week_stats")
        teams = _read("nfl_team_week_stats")
        injuries = _read(
            "nfl_injuries",
            "season, week, team, player_id, player_name, position, report_status",
        )
    finally:
        conn.close()
    return games, players, teams, injuries


def _records(df):
    if df is None or not isinstance(df, pd.DataFrame) or df.empty or len(df.columns) == 0:
        return []
    return df.to_dict(orient="records")


def _normalize_game_record(rec):
    home = _norm_team(rec.get("home_team"))
    away = _norm_team(rec.get("away_team"))
    season = _finite(rec.get("season"))
    week = _finite(rec.get("week"))
    game_id = _clean_text(rec.get("game_id"))
    if home is None or away is None or season is None or week is None or game_id is None:
        return None
    completed = _finite(rec.get("home_score")) is not None and _finite(rec.get("away_score")) is not None
    return {
        "game_id": game_id,
        "season": int(season),
        "week": int(week),
        "game_type": _clean_text(rec.get("game_type")) or "REG",
        "gameday": _clean_text(rec.get("gameday")),
        "gametime": _clean_text(rec.get("gametime")),
        "home_team": home,
        "away_team": away,
        "home_score": _finite(rec.get("home_score")),
        "away_score": _finite(rec.get("away_score")),
        "completed": bool(completed),
        "home_rest": _finite(rec.get("home_rest")),
        "away_rest": _finite(rec.get("away_rest")),
        "spread_line": _finite(rec.get("spread_line")),
        "total_line": _finite(rec.get("total_line")),
        "div_game": _finite(rec.get("div_game")),
        "roof": _clean_text(rec.get("roof")),
        "temp": _finite(rec.get("temp")),
        "wind": _finite(rec.get("wind")),
        "location": _clean_text(rec.get("location")),
        "home_qb_id": _clean_text(rec.get("home_qb_id")),
        "away_qb_id": _clean_text(rec.get("away_qb_id")),
        "home_qb_name": _clean_text(rec.get("home_qb_name")),
        "away_qb_name": _clean_text(rec.get("away_qb_name")),
        "indoor": None,
        "neutral_site": None,
        "_is_precip_meta": None,
        "_stored_normalized": True,
    }


def _new_player_state(player_id):
    return {
        "player_id": str(player_id),
        "games": 0,
        "season_games": {},
        "team_games": {},
        "last_season": None,
        "last_week": None,
        "last_week_index": None,
        "last_team": None,
        "last_bucket": None,
        "player_name": None,
        "espn_id": None,
        "ewma": {},
        "ewma_counts": {},
        "passing_yards_hist": [],
        "rushing_yards_hist": [],
        "receiving_yards_hist": [],
        "receptions_hist": [],
        "anytime_binary_sum": 0.0,
        "anytime_count_sum": 0.0,
    }


def _new_bucket_state():
    return {"ewma": {}, "counts": {}, "n": 0}


# ---------------------------------------------------------------------------
# Engine
# ---------------------------------------------------------------------------
class NFLPropFeatureEngine:
    """Stateful point-in-time prop engine with exact train/serve parity.

    ``fit_from_db`` replays completed weeks strictly BEFORE
    ``(through_season, through_week)`` when a cutoff is given (so fit
    through ``(S, W)`` prices week ``W`` of season ``S``), or every
    completed week otherwise.  ``build_player_prop_features`` /
    ``build_slate_prop_features`` never mutate state.
    """

    def __init__(self):
        self._reset()

    # -- state ------------------------------------------------------------
    def _reset(self):
        self.db_path = None
        self.players = {}
        self._player_by_espn = {}
        self._player_by_norm_name = {}
        self._player_name_by_id = {}
        self._espn_by_player_id = {}
        self._team_state = {}
        self._opp_allowed = {}
        self._opp_allowed_sums = defaultdict(lambda: defaultdict(float))
        self._opp_allowed_counts = defaultdict(lambda: defaultdict(float))
        self._pos_prior_sums = defaultdict(lambda: defaultdict(float))
        self._pos_prior_counts = defaultdict(lambda: defaultdict(float))
        self._games_by_id = {}
        self._games_by_key = {}
        self._completed_game_ids = set()
        self._player_rows_by_week = defaultdict(list)
        self._team_rows_by_week = defaultdict(list)
        self._games_by_week = defaultdict(list)
        self._injuries_by_key = defaultdict(list)
        self._last_starter = {}
        self._last_starter_name = {}
        self._weeks = []
        self._state_version = 0
        self._injury_cache = {}
        self._pos_prior_cache = {}
        self._pos_prior_cache_version = -1
        self._player_prior_cache = {}
        self._team_prior_cache = {}
        self._opp_allowed_cache = {}
        self._last_recorded = None  # (season, week)

    # -- ingestion ---------------------------------------------------------
    def _ingest(self, tables):
        games_df, players_df, teams_df, injuries_df = tables

        for rec in _records(games_df):
            game = _normalize_game_record(rec)
            if game is None:
                continue
            self._games_by_id[game["game_id"]] = game
            self._games_by_key[(game["season"], game["week"], game["home_team"], game["away_team"])] = game
            if game["completed"]:
                self._completed_game_ids.add(game["game_id"])
                self._games_by_week[(game["season"], game["week"])].append(game)

        for rec in _records(players_df):
            season = _finite(rec.get("season"))
            week = _finite(rec.get("week"))
            player_id = _clean_text(rec.get("player_id"))
            raw_pos = _raw_position(rec.get("position"))
            if season is None or week is None or player_id is None:
                continue
            if raw_pos not in _OFFENSIVE_RAW_POSITIONS:
                continue
            row = dict(rec)
            row["season"] = int(season)
            row["week"] = int(week)
            row["player_id"] = player_id
            row["_position_raw"] = raw_pos
            row["_bucket"] = _position_bucket(raw_pos)
            row["_team_norm"] = _norm_team(rec.get("team"))
            row["_opponent_norm"] = _norm_team(rec.get("opponent"))
            self._player_rows_by_week[(int(season), int(week))].append(row)
            espn_id = _clean_text(rec.get("espn_id"))
            if espn_id:
                self._player_by_espn.setdefault(espn_id, player_id)
                self._espn_by_player_id.setdefault(player_id, espn_id)
            for name_key in ("player_display_name", "player_name"):
                norm = _normalize_name(rec.get(name_key))
                if norm:
                    self._register_norm_name(norm, player_id)
                display = _clean_text(rec.get(name_key))
                if display:
                    self._player_name_by_id.setdefault(player_id, display)

        for rec in _records(teams_df):
            season = _finite(rec.get("season"))
            week = _finite(rec.get("week"))
            team = _norm_team(rec.get("team"))
            if season is None or week is None or team is None:
                continue
            row = dict(rec)
            row["season"] = int(season)
            row["week"] = int(week)
            row["_team_norm"] = team
            self._team_rows_by_week[(int(season), int(week))].append(row)

        for rec in _records(injuries_df):
            season = _finite(rec.get("season"))
            week = _finite(rec.get("week"))
            team = _norm_team(rec.get("team"))
            if season is None or week is None or team is None:
                continue
            self._injuries_by_key[(int(season), int(week), team)].append(dict(rec))

        week_keys = (
            set(self._games_by_week)
            | set(self._player_rows_by_week)
            | set(self._team_rows_by_week)
        )
        self._weeks = sorted(week_keys)

    # -- fit / replay -------------------------------------------------------
    def fit_from_db(self, db_path=None, through_season=None, through_week=None):
        """Replay completed weeks strictly BEFORE the cutoff (if given)."""
        self._reset()
        path = _resolve_db_path(db_path)
        self.db_path = path
        self._ingest(_load_tables(path))
        self._replay(through_season=through_season, through_week=through_week, emit=False)
        return self

    @staticmethod
    def _before_cutoff(season, week, through_season, through_week):
        if through_season is None and through_week is None:
            return True
        if through_season is not None and through_week is not None:
            return (int(season), int(week)) < (int(through_season), int(through_week))
        if through_season is not None:
            return int(season) < int(through_season)
        return int(week) < int(through_week)

    @staticmethod
    def _cutoff_is_monotonic(through_season, through_week):
        # Week-only cutoffs repeat every season, so the replay cannot break.
        return through_season is not None

    def _replay(self, through_season=None, through_week=None, emit=False,
                min_season=None, max_season=None):
        rows = []
        for (season, week) in self._weeks:
            if max_season is not None and season > int(max_season):
                if through_season is None or int(season) >= int(through_season):
                    break
            if not self._before_cutoff(season, week, through_season, through_week):
                if self._cutoff_is_monotonic(through_season, through_week):
                    break
                continue
            if emit:
                in_range = True
                if min_season is not None and season < int(min_season):
                    in_range = False
                if max_season is not None and season > int(max_season):
                    in_range = False
                if in_range:
                    for row in self._player_rows_by_week.get((season, week), []):
                        if not self._row_game_completed(row):
                            continue
                        game = self._games_by_id.get(_clean_text(row.get("game_id")) or "")
                        game_meta = game if game else {
                            "game_id": row.get("game_id"),
                            "season": season, "week": week,
                            "home_team": row.get("_team_norm"),
                            "away_team": row.get("_opponent_norm"),
                            "game_type": row.get("season_type") or "REG",
                        }
                        team = row.get("_team_norm")
                        opponent = row.get("_opponent_norm")
                        features = self._featurize_player(
                            row["player_id"], team, opponent, game_meta,
                            position=row.get("_position_raw"),
                            injuries_override=None, weather_override=None,
                            _row_player_name=row.get("player_display_name") or row.get("player_name"),
                            _row_espn_id=row.get("espn_id"),
                        )
                        elig = features.eligibility
                        out = {}
                        for col in META_COLUMNS:
                            out[col] = self._meta_value(col, row, game)
                        out.update(features)
                        out.update(self._row_targets(row))
                        out.update(elig)
                        rows.append(out)
            self._record_week(season, week)
        if not emit:
            return None
        return pd.DataFrame(rows, columns=OUTPUT_COLUMNS)

    @staticmethod
    def _meta_value(col, row, game):
        if col == "position":
            return row.get("_position_raw")
        if col == "position_bucket":
            return row.get("_bucket")
        if col == "team":
            return row.get("_team_norm")
        if col == "opponent":
            return row.get("_opponent_norm")
        if col == "player_id":
            return row.get("player_id")
        if col == "espn_id":
            return _clean_text(row.get("espn_id"))
        if game is not None and col in game:
            return game.get(col)
        return row.get(col)

    def _row_game_completed(self, row):
        game_id = _clean_text(row.get("game_id"))
        if game_id is None:
            return True
        if game_id not in self._games_by_id:
            return True  # no schedule row to contradict the boxscore row
        return game_id in self._completed_game_ids

    # -- per-row derived metrics -------------------------------------------
    @staticmethod
    def _num(row, key, default=0.0):
        value = _finite(row.get(key))
        return default if value is None else float(value)

    def _row_metrics(self, row, totals):
        def vol(key):
            return self._num(row, key, 0.0)

        def opt(key):
            return _finite(row.get(key))  # None when missing

        attempts = vol("attempts")
        carries = vol("carries")
        targets = vol("targets")
        receptions = vol("receptions")
        passing_yards = vol("passing_yards")
        rushing_yards = vol("rushing_yards")
        receiving_yards = vol("receiving_yards")
        team_carries = totals.get("carries", 0.0)
        team_targets = totals.get("targets", 0.0)
        team_rec_air = totals.get("receiving_air_yards", 0.0)

        carry_share = (carries / team_carries) if team_carries > 0 else 0.0
        target_share = opt("target_share")
        if target_share is None:
            target_share = (targets / team_targets) if team_targets > 0 else 0.0
        receiving_air = opt("receiving_air_yards")
        air_share = opt("air_yards_share")
        if air_share is None:
            air_share = ((receiving_air or 0.0) / team_rec_air) if team_rec_air > 0 else 0.0
        wopr = opt("wopr")
        if wopr is None:
            wopr = 1.5 * float(target_share) + 0.7 * float(air_share)

        anytime_tds = opt("anytime_tds")
        if anytime_tds is None:
            anytime_tds = vol("rushing_tds") + vol("receiving_tds")
        anytime_binary = 1.0 if anytime_tds > 0 else 0.0

        return {
            "offense_pct": vol("offense_pct"),
            "offense_snaps": vol("offense_snaps"),
            "attempts": attempts,
            "completions": vol("completions"),
            "passing_yards": passing_yards,
            "passing_tds": vol("passing_tds"),
            "passing_epa": opt("passing_epa"),
            "passing_air_yards": opt("passing_air_yards"),
            "carries": carries,
            "carry_share": float(carry_share),
            "rushing_yards": rushing_yards,
            "rushing_tds": vol("rushing_tds"),
            "rushing_epa": opt("rushing_epa"),
            "targets": targets,
            "receptions": receptions,
            "receiving_yards": receiving_yards,
            "receiving_tds": vol("receiving_tds"),
            "target_share": float(target_share),
            "air_yards_share": float(air_share),
            "wopr": float(wopr),
            "receiving_epa": opt("receiving_epa"),
            "receiving_air_yards": receiving_air,
            "anytime_tds": float(anytime_tds),
            "anytime_td_binary": float(anytime_binary),
            "total_touches": float(carries + receptions),
            "first_downs": float(vol("rushing_first_downs") + vol("receiving_first_downs")),
            "yards_per_attempt": (passing_yards / attempts) if attempts > 0 else None,
            "yards_per_carry": (rushing_yards / carries) if carries > 0 else None,
            "catch_rate": (receptions / targets) if targets > 0 else None,
            "yards_per_target": (receiving_yards / targets) if targets > 0 else None,
            "ngs_cpoe": opt("ngs_cpoe"),
            "ngs_avg_time_to_throw": opt("ngs_avg_time_to_throw"),
            "ngs_aggressiveness": opt("ngs_aggressiveness"),
            "ngs_ryoe": opt("ngs_rush_yards_over_expected"),
            "ngs_pct_8_defenders": opt("ngs_pct_8_defenders"),
            "ngs_separation": opt("ngs_avg_separation"),
            "ngs_cushion": opt("ngs_avg_cushion"),
            "ngs_yac_above_exp": opt("ngs_avg_yac_above_exp"),
        }

    @staticmethod
    def _row_targets(row):
        def num(key):
            value = _finite(row.get(key))
            return 0.0 if value is None else float(value)

        anytime = _finite(row.get("anytime_tds"))
        if anytime is None:
            anytime = num("rushing_tds") + num("receiving_tds")
        return {
            "y_passing_yards": num("passing_yards"),
            "y_rushing_yards": num("rushing_yards"),
            "y_receiving_yards": num("receiving_yards"),
            "y_receptions": num("receptions"),
            "y_passing_tds": num("passing_tds"),
            "y_anytime_td": 1.0 if anytime > 0 else 0.0,
            "y_anytime_td_count": float(anytime),
        }

    # -- recording one week (after featurization) ---------------------------
    def _apply_offseason_shrinkage(self, state, bucket, gap):
        keep = OFFSEASON_KEEP ** max(1, int(gap))
        for name, values in (("ewma", state["ewma"]),):
            for feature, raw in list(values.items()):
                metric = _FEATURE_METRIC.get(feature) or _INTERNAL_METRIC.get(feature)
                prior = self._position_prior(bucket, metric) if metric else 0.0
                values[feature] = keep * float(raw) + (1.0 - keep) * float(prior)

    def _record_week(self, season, week):
        player_rows = [
            row for row in self._player_rows_by_week.get((season, week), [])
            if self._row_game_completed(row)
        ]
        team_rows = self._team_rows_by_week.get((season, week), [])
        games = self._games_by_week.get((season, week), [])

        # Team totals for derived shares (this week's boxscores only).
        totals_by_key = {}
        for row in player_rows:
            key = (_clean_text(row.get("game_id")), row.get("_team_norm"))
            agg = totals_by_key.setdefault(
                key, {"carries": 0.0, "targets": 0.0, "receiving_air_yards": 0.0}
            )
            agg["carries"] += self._num(row, "carries", 0.0)
            agg["targets"] += self._num(row, "targets", 0.0)
            agg["receiving_air_yards"] += self._num(row, "receiving_air_yards", 0.0)

        metrics_by_row = []
        for row in player_rows:
            key = (_clean_text(row.get("game_id")), row.get("_team_norm"))
            metrics = self._row_metrics(row, totals_by_key.get(key, {}))
            row["_metrics"] = metrics
            metrics_by_row.append((row, metrics))

        # Players.
        for row, metrics in metrics_by_row:
            player_id = row["player_id"]
            state = self.players.get(player_id)
            if state is None:
                state = _new_player_state(player_id)
                self.players[player_id] = state
            bucket = row.get("_bucket") or state.get("last_bucket")
            if state["last_season"] is not None and int(season) > int(state["last_season"]):
                self._apply_offseason_shrinkage(
                    state, bucket, int(season) - int(state["last_season"])
                )
            for feature, metric, span in _ALL_EWMA_SPECS:
                value = metrics.get(metric)
                if value is None or not math.isfinite(float(value)):
                    continue
                state["ewma"][feature] = _ewma_update(state["ewma"].get(feature), value, span)
                state["ewma_counts"][feature] = state["ewma_counts"].get(feature, 0) + 1
            state["passing_yards_hist"].append(metrics["passing_yards"])
            state["rushing_yards_hist"].append(metrics["rushing_yards"])
            state["receiving_yards_hist"].append(metrics["receiving_yards"])
            state["receptions_hist"].append(metrics["receptions"])
            state["anytime_binary_sum"] += metrics["anytime_td_binary"]
            state["anytime_count_sum"] += metrics["anytime_tds"]
            state["games"] += 1
            state["season_games"][int(season)] = state["season_games"].get(int(season), 0) + 1
            team_norm = row.get("_team_norm")
            if team_norm:
                state["team_games"][team_norm] = state["team_games"].get(team_norm, 0) + 1
                state["last_team"] = team_norm
            state["last_season"] = int(season)
            state["last_week"] = int(week)
            state["last_week_index"] = _week_index(season, week)
            state["last_bucket"] = bucket
            display = _clean_text(row.get("player_display_name")) or _clean_text(row.get("player_name"))
            if display:
                state["player_name"] = display
                self._register_norm_name(_normalize_name(display), player_id)
            espn_id = _clean_text(row.get("espn_id"))
            if espn_id:
                state["espn_id"] = espn_id
                self._player_by_espn.setdefault(espn_id, player_id)

        # Position priors from this week only (visible from next week on).
        for row, metrics in metrics_by_row:
            bucket = row.get("_bucket")
            if bucket is None:
                continue
            for metric, value in metrics.items():
                if value is None or not math.isfinite(float(value)):
                    continue
                self._pos_prior_sums[bucket][metric] += float(value)
                self._pos_prior_counts[bucket][metric] += 1.0

        # Teams.
        for row in team_rows:
            team = row.get("_team_norm")
            if team is None:
                continue
            state = self._team_state.get(team)
            if state is None:
                state = _new_bucket_state()
                self._team_state[team] = state
            for metric in _TEAM_METRICS:
                value = _finite(row.get(metric))
                if value is None:
                    continue
                state["ewma"][metric] = _ewma_update(state["ewma"].get(metric), value, 5)
                state["counts"][metric] = state["counts"].get(metric, 0) + 1
            state["n"] += 1

        # Opponent position-allowed groups (one observation per game).
        groups = {}
        for row, metrics in metrics_by_row:
            opponent = row.get("_opponent_norm")
            bucket = row.get("_bucket")
            if opponent is None or bucket is None:
                continue
            key = (opponent, bucket, _clean_text(row.get("game_id")))
            agg = groups.setdefault(key, {
                "pass_yards": 0.0, "pass_tds": 0.0, "rush_yards": 0.0,
                "receiving_yards": 0.0, "receptions": 0.0, "td_count": 0.0,
            })
            agg["pass_yards"] += metrics["passing_yards"]
            agg["pass_tds"] += metrics["passing_tds"]
            agg["rush_yards"] += metrics["rushing_yards"]
            agg["receiving_yards"] += metrics["receiving_yards"]
            agg["receptions"] += metrics["receptions"]
            agg["td_count"] += metrics["anytime_tds"]
        for (opponent, bucket, _gid), agg in groups.items():
            key = (opponent, bucket)
            state = self._opp_allowed.get(key)
            if state is None:
                state = _new_bucket_state()
                self._opp_allowed[key] = state
            for metric, value in agg.items():
                state["ewma"][metric] = _ewma_update(state["ewma"].get(metric), value, 6)
                state["counts"][metric] = state["counts"].get(metric, 0) + 1
                self._opp_allowed_sums[bucket][metric] += float(value)
                self._opp_allowed_counts[bucket][metric] += 1.0
            state["n"] += 1

        # Last starting QBs (pre-game schedule ids of completed games).
        for game in games:
            for side in ("home", "away"):
                qb_id = _clean_text(game.get(f"{side}_qb_id"))
                team = game.get(f"{side}_team")
                if qb_id and team:
                    self._last_starter[team] = qb_id
                    qb_name = _clean_text(game.get(f"{side}_qb_name"))
                    if qb_name:
                        self._last_starter_name[team] = qb_name

        self._last_recorded = (int(season), int(week))
        self._state_version += 1
        self._injury_cache = {}
        self._player_prior_cache = {}
        self._team_prior_cache = {}
        self._opp_allowed_cache = {}

    # -- priors ---------------------------------------------------------------
    def _bucket_prior_values(self, bucket):
        if self._pos_prior_cache_version != self._state_version:
            self._pos_prior_cache = {}
            self._pos_prior_cache_version = self._state_version
        cached = self._pos_prior_cache.get(bucket)
        if cached is not None:
            return cached
        counts = self._pos_prior_counts.get(bucket, {}) if bucket is not None else {}
        sums = self._pos_prior_sums.get(bucket, {}) if bucket is not None else {}
        defaults = _DEFAULT_POSITION_PRIORS.get(bucket or "", {})
        out = {}
        for metric in _PRIOR_METRICS:
            count = counts.get(metric, 0.0)
            if count and count > 0:
                out[metric] = float(sums[metric] / count)
            elif metric in defaults:
                out[metric] = float(defaults[metric])
            else:
                out[metric] = float(_GENERIC_PRIOR.get(metric, 0.0))
        self._pos_prior_cache[bucket] = out
        return out

    def _position_prior(self, bucket, metric):
        if metric is None:
            return 0.0
        values = self._bucket_prior_values(bucket)
        value = values.get(metric)
        if value is not None:
            return float(value)
        if bucket is not None:
            count = self._pos_prior_counts.get(bucket, {}).get(metric, 0.0)
            if count > 0:
                return float(self._pos_prior_sums[bucket][metric] / count)
            defaults = _DEFAULT_POSITION_PRIORS.get(bucket)
            if defaults is not None and metric in defaults:
                return float(defaults[metric])
        return float(_GENERIC_PRIOR.get(metric, 0.0))

    def _shrunk(self, raw, prior, n_obs):
        if n_obs is None or int(n_obs) < MIN_GAMES_SHRINK:
            n = 0 if n_obs is None else int(n_obs)
            if n <= 0:
                return float(prior)
            w = n / float(MIN_GAMES_SHRINK)
            return w * float(raw) + (1.0 - w) * float(prior)
        return float(raw)

    def _offseason_adjusted_raw(self, state, feature, raw, prior, target_season):
        if (
            state is not None
            and target_season is not None
            and state.get("last_season") is not None
            and int(target_season) > int(state["last_season"])
        ):
            keep = OFFSEASON_KEEP ** (int(target_season) - int(state["last_season"]))
            return keep * float(raw) + (1.0 - keep) * float(prior)
        return float(raw)

    def _compute_player_priors(self, state, bucket, target_season):
        """Final (shrunk) player EWMA features from prior state only."""
        prior_values = self._bucket_prior_values(bucket)
        out = {}
        if state is None:
            for feature, metric, _span in _ALL_EWMA_SPECS:
                out[feature] = float(prior_values.get(metric, 0.0))
            return out
        keep = None
        if (
            target_season is not None
            and state.get("last_season") is not None
            and int(target_season) > int(state["last_season"])
        ):
            keep = OFFSEASON_KEEP ** (int(target_season) - int(state["last_season"]))
        ewma = state["ewma"]
        counts = state["ewma_counts"]
        for feature, metric, _span in _ALL_EWMA_SPECS:
            prior = float(prior_values.get(metric, 0.0))
            raw_value = ewma.get(feature)
            if raw_value is None:
                out[feature] = prior
                continue
            raw = float(raw_value)
            if keep is not None:
                raw = keep * raw + (1.0 - keep) * prior
            n_obs = int(counts.get(feature, 0))
            if n_obs < MIN_GAMES_SHRINK:
                if n_obs <= 0:
                    out[feature] = prior
                else:
                    w = n_obs / float(MIN_GAMES_SHRINK)
                    out[feature] = w * raw + (1.0 - w) * prior
            else:
                out[feature] = raw
        return out

    def _player_priors_cached(self, canonical_id, state, bucket, target_season):
        key = (canonical_id, bucket, int(target_season) if target_season is not None else None)
        cached = self._player_prior_cache.get(key)
        if cached is not None:
            return cached
        result = self._compute_player_priors(state, bucket, target_season)
        self._player_prior_cache[key] = result
        return result

    def _raw_prior_values(self, state, bucket, target_season):
        """Raw (unshrunk, offseason-adjusted) long EWMAs for eligibility."""
        keys = {
            "attempts": "attempts_ewma8",
            "carries": "carries_ewma8",
            "targets": "targets_ewma8",
            "offense_pct": "offense_pct_ewma8",
        }
        out = {}
        for metric, feature in keys.items():
            if state is None or feature not in state["ewma"]:
                out[metric] = 0.0
                continue
            prior = self._position_prior(bucket, metric)
            out[metric] = float(
                self._offseason_adjusted_raw(state, feature, state["ewma"][feature], prior, target_season)
            )
        return out

    @staticmethod
    def _eligibility(bucket, is_starting_qb, prior_games, raw):
        elig_passing = bool(is_starting_qb) or (
            bucket == "QB" and raw.get("attempts", 0.0) >= 10.0
        )
        elig_rushing = bool(is_starting_qb) or (
            bucket == "RB"
            and (
                raw.get("carries", 0.0) >= 1.5
                or raw.get("offense_pct", 0.0) >= 0.15
                or int(prior_games) == 0
            )
        ) or (
            bucket in ("WR", "TE") and raw.get("carries", 0.0) >= 0.8
        )
        elig_receiving = bucket in ("WR", "TE", "RB") and (
            raw.get("targets", 0.0) >= 1.0
            or raw.get("offense_pct", 0.0) >= 0.20
            or (int(prior_games) == 0 and bucket in ("WR", "TE"))
        )
        return {
            "elig_passing": 1 if elig_passing else 0,
            "elig_rushing": 1 if elig_rushing else 0,
            "elig_receiving": 1 if elig_receiving else 0,
            "elig_anytime_td": 1 if (elig_passing or elig_rushing or elig_receiving) else 0,
        }

    def _shrunk_team_metric(self, state, metric):
        prior = _TEAM_METRIC_DEFAULTS[metric]
        if state is None or metric not in state["ewma"]:
            return float(prior)
        return float(self._shrunk(state["ewma"][metric], prior, state["counts"].get(metric, 0)))

    def _team_prior_values(self, team):
        cached = self._team_prior_cache.get(team)
        if cached is not None:
            return cached
        state = self._team_state.get(team) if team else None
        pass_rate = self._shrunk_team_metric(state, "pass_rate")
        result = {
            "team_plays_ewma5": self._shrunk_team_metric(state, "plays"),
            "team_pass_rate_ewma5": pass_rate,
            # nfl_team_week_stats.pass_rate is itself the neutral-script
            # (win-probability-filtered) pass rate, so the overall and OE
            # priors share that single observed series in this schema.
            "team_pass_rate_oe_ewma5": pass_rate,
            "team_off_epa_ewma5": self._shrunk_team_metric(state, "off_epa_per_play"),
            "team_off_pass_epa_ewma5": self._shrunk_team_metric(state, "off_pass_epa"),
            "team_off_rush_epa_ewma5": self._shrunk_team_metric(state, "off_rush_epa"),
        }
        self._team_prior_cache[team] = result
        return result

    def _opp_defense_values(self, opponent):
        cached = self._team_prior_cache.get(("__opp__", opponent))
        if cached is not None:
            return cached
        state = self._team_state.get(opponent) if opponent else None
        result = {
            "opp_def_epa_ewma5": self._shrunk_team_metric(state, "def_epa_per_play"),
            "opp_def_pass_epa_ewma5": self._shrunk_team_metric(state, "def_pass_epa"),
            "opp_def_rush_epa_ewma5": self._shrunk_team_metric(state, "def_rush_epa"),
            "opp_def_sack_rate_ewma5": self._shrunk_team_metric(state, "def_sack_rate"),
        }
        self._team_prior_cache[("__opp__", opponent)] = result
        return result

    def _opp_allowed_prior(self, bucket, metric):
        count = self._opp_allowed_counts.get(bucket, {}).get(metric, 0.0) if bucket else 0.0
        if count and count > 0:
            return float(self._opp_allowed_sums[bucket][metric] / count)
        defaults = _OPP_ALLOWED_DEFAULTS.get(bucket or "")
        if defaults and metric in defaults:
            return float(defaults[metric])
        return 0.0

    def _opp_allowed_values(self, opponent, bucket):
        mapping = {
            "opp_allowed_pass_yds_ewma6": "pass_yards",
            "opp_allowed_pass_tds_ewma6": "pass_tds",
            "opp_allowed_rush_yds_pos_ewma6": "rush_yards",
            "opp_allowed_rec_yds_pos_ewma6": "receiving_yards",
            "opp_allowed_rec_pos_ewma6": "receptions",
            "opp_allowed_td_pos_ewma6": "td_count",
        }
        cache_key = (opponent, bucket)
        cached = self._opp_allowed_cache.get(cache_key)
        if cached is not None:
            return cached
        state = self._opp_allowed.get((opponent, bucket)) if opponent and bucket else None
        out = {}
        for feature, metric in mapping.items():
            prior = self._opp_allowed_prior(bucket, metric)
            if state is None or metric not in state["ewma"]:
                out[feature] = float(prior)
            else:
                out[feature] = float(
                    self._shrunk(state["ewma"][metric], prior, state["counts"].get(metric, 0))
                )
        self._opp_allowed_cache[cache_key] = out
        return out

    # -- identity resolution ---------------------------------------------------
    def _register_norm_name(self, norm, player_id):
        """Store candidate player_ids per normalized name (list, deduped)."""
        if not norm or not player_id:
            return
        candidates = self._player_by_norm_name.setdefault(norm, [])
        # Back-compat: a legacy scalar value is promoted to a list.
        if not isinstance(candidates, list):
            candidates = [candidates]
            self._player_by_norm_name[norm] = candidates
        if player_id not in candidates:
            candidates.append(player_id)

    def _resolve_by_norm_name(self, norm, team=None):
        """Pick best candidate for a normalized name.

        Prefers a candidate whose last recorded team matches ``team``;
        ties (and the no-team-match case) break by most recent
        ``(season, week)`` recorded for that player.
        """
        if not norm:
            return None
        raw = self._player_by_norm_name.get(norm)
        if raw is None:
            return None
        candidates = list(raw) if isinstance(raw, (list, tuple)) else [raw]
        if not candidates:
            return None
        if len(candidates) == 1:
            return candidates[0]
        team_norm = _norm_team(team) if team is not None else None

        def _recency(pid):
            state = self.players.get(pid) or {}
            week_index = state.get("last_week_index")
            if week_index is None:
                season = state.get("last_season")
                week = state.get("last_week")
                if season is not None and week is not None:
                    week_index = _week_index(season, week)
                else:
                    week_index = -1
            return int(week_index)

        pool = candidates
        if team_norm is not None:
            team_matches = [
                pid for pid in candidates
                if (self.players.get(pid) or {}).get("last_team") == team_norm
            ]
            if team_matches:
                pool = team_matches
        # Most recent wins; stable order keeps first candidate on exact ties.
        best = pool[0]
        best_key = _recency(best)
        for pid in pool[1:]:
            key = _recency(pid)
            if key > best_key:
                best, best_key = pid, key
        return best

    def _resolve_player_id(self, player_id=None, player_name=None, espn_id=None, team=None):
        pid = _clean_text(player_id)
        espn = _clean_text(espn_id)
        if pid is not None:
            if pid in self.players:
                return pid
            if pid in self._player_by_espn:
                return self._player_by_espn[pid]
            norm = _normalize_name(pid)
            # A human name passed in the id slot.
            if norm and (" " in pid or "." in pid) and norm in self._player_by_norm_name:
                resolved = self._resolve_by_norm_name(norm, team=team)
                if resolved is not None:
                    return resolved
            if espn is None:
                return pid
        if espn is not None and espn in self._player_by_espn:
            return self._player_by_espn[espn]
        norm = _normalize_name(player_name)
        if norm and norm in self._player_by_norm_name:
            resolved = self._resolve_by_norm_name(norm, team=team)
            if resolved is not None:
                return resolved
        if pid is not None:
            return pid
        if espn is not None:
            return espn
        return None

    # -- injuries ---------------------------------------------------------------
    @staticmethod
    def _override_rows_for_team(override, team):
        if override is None:
            return []
        if isinstance(override, pd.DataFrame):
            override = override.to_dict(orient="records")
        if isinstance(override, dict):
            # Single injury row.
            if any(k in override for k in ("player_name", "player", "report_status", "status")) and "player_id" in override or (
                "player_name" in override and "position" in override and "status" in override
            ):
                row_team = _norm_team(override.get("team"))
                return [override] if (row_team is None or team is None or row_team == team) else []
            if team is not None:
                for key, value in override.items():
                    if _norm_team(key) == team:
                        if value is None:
                            return []
                        if isinstance(value, dict):
                            return [value]
                        return list(value)
                return []
            # No team known: flatten all rows.
            rows = []
            for value in override.values():
                if isinstance(value, dict):
                    rows.append(value)
                elif value:
                    rows.extend(list(value))
            return rows
        if isinstance(override, (list, tuple)):
            rows = []
            for row in override:
                if not isinstance(row, dict):
                    continue
                row_team = _norm_team(row.get("team"))
                if row_team is None or team is None or row_team == team:
                    rows.append(row)
            return rows
        return []

    def _injury_row_identity(self, row, team=None):
        pid = _clean_text(row.get("player_id") or row.get("gsis_id"))
        espn = _clean_text(row.get("espn_id") or row.get("espn_player_id"))
        name = row.get("player_name") or row.get("player") or row.get("name") or row.get("full_name")
        canonical = self._resolve_player_id(pid, name, espn, team=team or row.get("team"))
        return {
            "canonical_id": canonical,
            "norm_name": _normalize_name(name),
            "espn_id": espn,
            "raw_id": pid,
        }

    def _injury_context(self, team, season, week, injuries_override):
        # NEVER cache caller overrides: in-place dict mutations (or reused
        # memory addresses) must never return stale shares.  Caching is
        # only for DB-backed (state_version, team, season, week) lookups.
        use_cache = injuries_override is None
        cache_key = None
        if use_cache:
            cache_key = (self._state_version, team,
                         int(season) if season is not None else None,
                         int(week) if week is not None else None)
            cached = self._injury_cache.get(cache_key)
            if cached is not None:
                return cached

        if injuries_override is not None:
            rows = self._override_rows_for_team(injuries_override, team)
        elif season is not None and week is not None and team is not None:
            rows = self._injuries_by_key.get((int(season), int(week), team), [])
        else:
            rows = []

        severity = {None: 0, "Questionable": 1, "Doubtful": 2, "Out": 3, "Injured Reserve": 4}
        # Dedupe by identity, keeping the most severe status.
        best = {}
        order = []
        for row in rows:
            if not isinstance(row, dict):
                continue
            status = _normalize_injury_status(row.get("report_status") or row.get("status"))
            if status is None:
                continue
            ident = self._injury_row_identity(row, team=team)
            dedupe_key = ident["canonical_id"] or ident["norm_name"] or ident["espn_id"] or id(row)
            if dedupe_key not in best:
                best[dedupe_key] = (status, row, ident)
                order.append(dedupe_key)
            elif severity[status] > severity[best[dedupe_key][0]]:
                best[dedupe_key] = (status, row, ident)

        ctx = {
            "questionable_ids": set(), "questionable_names": set(), "questionable_espn": set(),
            "severe_ids": set(), "severe_names": set(), "severe_espn": set(),
            "target_total": 0.0, "carry_total": 0.0,
            "target_by_id": {}, "carry_by_id": {},
            "target_by_name": {}, "carry_by_name": {},
            "target_by_espn": {}, "carry_by_espn": {},
        }
        for key in order:
            status, row, ident = best[key]
            canonical = ident["canonical_id"]
            state = self.players.get(canonical) if canonical else None
            bucket = None
            if state is not None:
                bucket = state.get("last_bucket")
            if bucket is None:
                bucket = _position_bucket(row.get("position"))
            if status == "Questionable":
                if canonical:
                    ctx["questionable_ids"].add(canonical)
                if ident["norm_name"]:
                    ctx["questionable_names"].add(ident["norm_name"])
                if ident["espn_id"]:
                    ctx["questionable_espn"].add(ident["espn_id"])
                continue
            if status not in _SEVERE_STATUSES:
                continue
            if canonical:
                ctx["severe_ids"].add(canonical)
            if ident["norm_name"]:
                ctx["severe_names"].add(ident["norm_name"])
            if ident["espn_id"]:
                ctx["severe_espn"].add(ident["espn_id"])

            target_contrib = 0.0
            carry_contrib = 0.0
            if bucket in ("WR", "TE", "RB"):
                priors = self._player_priors_cached(canonical, state, bucket, season)
                target_contrib = float(
                    priors.get("target_share_ewma5_internal", self._position_prior(bucket, "target_share"))
                )
            if bucket == "RB":
                priors = self._player_priors_cached(canonical, state, bucket, season)
                carry_contrib = float(
                    priors.get("carry_share_ewma5", self._position_prior(bucket, "carry_share"))
                )
            ctx["target_total"] += target_contrib
            ctx["carry_total"] += carry_contrib
            if canonical:
                ctx["target_by_id"][canonical] = target_contrib
                ctx["carry_by_id"][canonical] = carry_contrib
            if ident["norm_name"]:
                ctx["target_by_name"][ident["norm_name"]] = target_contrib
                ctx["carry_by_name"][ident["norm_name"]] = carry_contrib
            if ident["espn_id"]:
                ctx["target_by_espn"][ident["espn_id"]] = target_contrib
                ctx["carry_by_espn"][ident["espn_id"]] = carry_contrib

        if use_cache:
            self._injury_cache[cache_key] = ctx
        return ctx

    # -- game meta merging -------------------------------------------------------
    def _merge_game(self, team, opponent, game_meta, weather_override):
        # Fast path: training replay passes the already-normalized stored
        # game row itself (no overrides), so a shallow copy is the merge.
        if (
            isinstance(game_meta, dict)
            and game_meta.get("_stored_normalized")
            and weather_override is None
            and not isinstance(game_meta.get("weather"), dict)
        ):
            return dict(game_meta)
        meta = dict(game_meta or {})
        game = {}

        stored = None
        gid = _clean_text(meta.get("game_id"))
        if gid is not None and gid in self._games_by_id:
            stored = self._games_by_id[gid]
        else:
            season = _finite(meta.get("season"))
            week = _finite(meta.get("week"))
            home = _norm_team(meta.get("home_team") or meta.get("home"))
            away = _norm_team(meta.get("away_team") or meta.get("away"))
            if season is not None and week is not None:
                if home and away:
                    stored = (
                        self._games_by_key.get((int(season), int(week), home, away))
                        or self._games_by_key.get((int(season), int(week), away, home))
                    )
                elif team and opponent:
                    stored = (
                        self._games_by_key.get((int(season), int(week), team, opponent))
                        or self._games_by_key.get((int(season), int(week), opponent, team))
                    )
        if stored is not None:
            game.update(stored)

        def put(key, value):
            if value is None or value is pd.NaT:
                return
            if isinstance(value, float) and math.isnan(value):
                return
            game[key] = value

        # Nested weather dict sits below top-level explicit fields.
        nested_weather = meta.get("weather") if isinstance(meta.get("weather"), dict) else {}

        def apply_source(source, is_weather):
            if not source:
                return
            direct = [
                "season", "week", "game_id", "game_type", "gameday", "gametime",
                "home_team", "away_team", "home_rest", "away_rest",
                "spread_line", "total_line", "div_game", "roof", "temp", "wind",
                "location", "home_qb_id", "away_qb_id", "home_qb_name",
                "away_qb_name", "indoor", "neutral_site",
            ]
            for key in direct:
                if key in source:
                    put(key, source.get(key))
            aliases = {
                "home_spread": "spread_line",
                "spread": "spread_line",
                "game_total": "total_line",
                "temperature": "temp",
                "wind_mph": "wind",
                "season_type": "game_type",
                "home": "home_team",
                "away": "away_team",
            }
            for alias, key in aliases.items():
                if alias in source and key not in source:
                    put(key, source.get(alias))
            if "total" in source and "total_line" not in source and "game_total" not in source:
                # Only trust a bare "total" when no stored total_line exists.
                if game.get("total_line") is None:
                    put("total_line", source.get("total"))
            if "is_dome" in source:
                val = _none_if_nan(source.get("is_dome"))
                if val is not None:
                    game["indoor"] = bool(val)
            if "dome" in source:
                val = _none_if_nan(source.get("dome"))
                if val is not None:
                    game["indoor"] = bool(val)
            if "neutral" in source and game.get("neutral_site") is None:
                put("neutral_site", source.get("neutral"))

        apply_source(nested_weather, True)
        apply_source(meta, False)
        if isinstance(weather_override, dict):
            apply_source(weather_override, True)

        # Player-specific convenience fields carried alongside the game.
        for source in (meta, weather_override if isinstance(weather_override, dict) else {}):
            if not isinstance(source, dict):
                continue
            if _none_if_nan(source.get("is_home")) is not None:
                game["_meta_is_home"] = _finite(source.get("is_home"))
            if _none_if_nan(source.get("rest_days")) is not None:
                game["_rest_days_meta"] = _finite(source.get("rest_days"))
            if _none_if_nan(source.get("team_rest")) is not None:
                game["_rest_days_meta"] = _finite(source.get("team_rest"))
            if _none_if_nan(source.get("team_spread")) is not None:
                game["_team_spread_meta"] = _finite(source.get("team_spread"))
            if _none_if_nan(source.get("is_divisional")) is not None:
                game["_is_divisional_meta"] = _finite(source.get("is_divisional"))
            if _none_if_nan(source.get("is_playoff")) is not None:
                game["_is_playoff_meta"] = _finite(source.get("is_playoff"))
            for precip_key in ("is_precip", "precip", "precipitation"):
                if _none_if_nan(source.get(precip_key)) is not None:
                    game["_is_precip_meta"] = source.get(precip_key)

        game["home_team"] = _norm_team(game.get("home_team"))
        game["away_team"] = _norm_team(game.get("away_team"))
        if game["home_team"] is None and game["away_team"] is None:
            if team is not None and opponent is not None:
                game["home_team"] = team
                game["away_team"] = opponent
        elif game["home_team"] is None and team is not None:
            other = team if opponent in (None, game["away_team"]) else opponent
            game["home_team"] = other if other != game["away_team"] else None
        elif game["away_team"] is None and opponent is not None:
            other = team if opponent == game["home_team"] else opponent
            game["away_team"] = other if other != game["home_team"] else None

        # team_spread meta -> home spread_line (only when no spread known).
        if game.get("spread_line") is None and game.get("_team_spread_meta") is not None:
            home = _norm_team(game.get("home_team"))
            is_home_meta = game.get("_meta_is_home")
            team_is_home = (
                (home is not None and team is not None and home == team)
                or (is_home_meta is not None and bool(is_home_meta))
            )
            ts = float(game["_team_spread_meta"])
            game["spread_line"] = ts if team_is_home else -ts

        season = _finite(game.get("season"))
        week = _finite(game.get("week"))
        if season is None or week is None:
            if self._last_recorded is not None:
                ls, lw = self._last_recorded
                if season is None:
                    season = float(ls)
                    game["season"] = int(ls)
                    if week is None:
                        game["week"] = int(lw) + 1
                if week is None and _finite(game.get("season")) is not None:
                    game["week"] = int(lw) + 1 if int(game["season"]) == int(ls) else 1
            else:
                if season is None:
                    game["season"] = 2026
                if week is None:
                    game["week"] = 1
        else:
            game["season"] = int(season)
            game["week"] = int(week)

        for key in ("home_qb_id", "away_qb_id", "home_qb_name", "away_qb_name",
                    "roof", "location", "game_type", "gameday", "gametime", "game_id"):
            game[key] = _clean_text(game.get(key))
        return game

    @staticmethod
    def _weather_values(game, weather_override):
        home = game.get("home_team")
        indoor = _is_indoor_like(game, home)
        precip_raw = game.get("_is_precip_meta")
        if precip_raw is None:
            precip_raw = game.get("is_precip")
        is_precip = 1.0 if (precip_raw is True or (isinstance(precip_raw, (int, float)) and float(precip_raw) > 0)) else 0.0
        if indoor:
            return {
                "is_dome": 1.0, "wind_mph": 0.0, "wind_above_15": 0.0,
                "temp_below_35": 0.0, "is_precip": 0.0,
            }
        wind = _finite(game.get("wind"))
        wind_mph = WIND_DEFAULT if wind is None else max(0.0, float(wind))
        temp = _finite(game.get("temp"))
        temp_below = 0.0 if temp is None else max(0.0, 35.0 - float(temp))
        return {
            "is_dome": 0.0,
            "wind_mph": float(wind_mph),
            "wind_above_15": float(max(0.0, wind_mph - 15.0)),
            "temp_below_35": float(temp_below),
            "is_precip": float(is_precip),
        }

    # -- core featurization (shared train/serve) --------------------------------
    def _featurize_player(self, player_id, team, opponent, game_meta,
                          position=None, injuries_override=None, weather_override=None,
                          _row_player_name=None, _row_espn_id=None):
        features, elig = self._featurize_player_with_eligibility(
            player_id, team, opponent, game_meta,
            position=position, injuries_override=injuries_override,
            weather_override=weather_override,
            _row_player_name=_row_player_name, _row_espn_id=_row_espn_id,
        )
        out = _FeatureDict(features)
        out.eligibility = elig
        out.elig = elig
        return out

    def _featurize_player_with_eligibility(
        self, player_id, team, opponent, game_meta,
        position=None, injuries_override=None, weather_override=None,
        _row_player_name=None, _row_espn_id=None,
    ):
        team_norm = _norm_team(team)
        opponent_norm = _norm_team(opponent)
        game = self._merge_game(team_norm, opponent_norm, game_meta, weather_override)
        season = int(game["season"])
        week = int(game["week"])
        home_team = game.get("home_team")
        away_team = game.get("away_team")

        if team_norm is None and home_team is not None:
            team_norm = away_team if opponent_norm == home_team else home_team
        if opponent_norm is None and team_norm is not None:
            opponent_norm = away_team if team_norm == home_team else home_team

        if home_team is not None and team_norm is not None:
            is_home = home_team == team_norm
        elif away_team is not None and away_team == team_norm:
            is_home = False
        elif game.get("_meta_is_home") is not None:
            is_home = bool(game["_meta_is_home"])
        else:
            is_home = True

        canonical_id = self._resolve_player_id(player_id, _row_player_name, _row_espn_id, team=team_norm)
        state = self.players.get(canonical_id) if canonical_id else None

        bucket = _position_bucket(position)
        if bucket is None and state is not None:
            bucket = state.get("last_bucket")
        if bucket is None:
            bucket = _position_bucket(game_meta.get("position") if isinstance(game_meta, dict) else None)

        current_qb_id = game.get("home_qb_id") if is_home else game.get("away_qb_id")
        is_starting_qb = 0.0
        if current_qb_id:
            resolved_current = self._resolve_player_id(current_qb_id)
            if canonical_id and resolved_current and str(canonical_id) == str(resolved_current):
                is_starting_qb = 1.0
            elif canonical_id and str(canonical_id) == str(current_qb_id):
                is_starting_qb = 1.0

        priors = self._player_priors_cached(canonical_id, state, bucket, season)
        raw = self._raw_prior_values(state, bucket, season)
        prior_games = int(state["games"]) if state else 0
        elig = self._eligibility(bucket, bool(is_starting_qb), prior_games, raw)

        raw_features = {}
        raw_features["is_qb"] = 1.0 if bucket == "QB" else 0.0
        raw_features["is_rb"] = 1.0 if bucket == "RB" else 0.0
        raw_features["is_wr"] = 1.0 if bucket == "WR" else 0.0
        raw_features["is_te"] = 1.0 if bucket == "TE" else 0.0
        raw_features["is_starting_qb"] = float(is_starting_qb)
        raw_features["prior_games"] = float(prior_games)
        raw_features["season_games_played"] = float(
            state["season_games"].get(season, 0) if state else 0
        )
        raw_features["same_team_games"] = float(
            state["team_games"].get(team_norm, 0) if state and team_norm else 0
        )
        if state and state.get("last_week_index") is not None:
            raw_features["weeks_since_last_game"] = float(
                max(0, _week_index(season, week) - int(state["last_week_index"]))
            )
        else:
            raw_features["weeks_since_last_game"] = 0.0
        raw_features["is_rookie_or_new"] = 1.0 if prior_games == 0 else 0.0

        for feature, _metric, _span in EWMA_SPECS:
            raw_features[feature] = float(priors.get(feature, 0.0))

        std_priors = _STD_PRIORS.get(bucket or "", (70.0, 25.0, 35.0, 2.0))
        def _std_or_prior(hist, idx):
            if state is None:
                return float(std_priors[idx])
            value = _std(list(hist)[-8:])
            return float(std_priors[idx]) if value is None else float(value)

        raw_features["passing_yards_std8"] = _std_or_prior(
            state["passing_yards_hist"] if state else [], 0
        )
        raw_features["rushing_yards_std8"] = _std_or_prior(
            state["rushing_yards_hist"] if state else [], 1
        )
        raw_features["receiving_yards_std8"] = _std_or_prior(
            state["receiving_yards_hist"] if state else [], 2
        )
        raw_features["receptions_std8"] = _std_or_prior(
            state["receptions_hist"] if state else [], 3
        )
        raw_features["snap_trend"] = float(
            raw_features.get("offense_pct_ewma3", 0.0) - raw_features.get("offense_pct_ewma8", 0.0)
        )
        if state and prior_games > 0:
            raw_features["anytime_td_rate_career"] = float(
                state["anytime_binary_sum"] / float(prior_games)
            )
        else:
            raw_features["anytime_td_rate_career"] = float(
                self._position_prior(bucket, "anytime_td_binary")
            )

        # Game script / market (pre-game only).
        home_spread = _finite(game.get("spread_line"))
        home_spread = 0.0 if home_spread is None else float(home_spread)
        team_spread = home_spread if is_home else -home_spread
        game_total = _finite(game.get("total_line"))
        game_total = GAME_TOTAL_DEFAULT if game_total is None else float(game_total)
        raw_features["team_spread"] = float(team_spread)
        raw_features["game_total"] = float(game_total)
        raw_features["implied_team_total"] = float((game_total - team_spread) / 2.0)
        raw_features["implied_opp_total"] = float((game_total + team_spread) / 2.0)
        raw_features["is_home"] = 1.0 if is_home else 0.0

        if game.get("div_game") is not None:
            raw_features["is_divisional"] = 1.0 if int(_finite(game.get("div_game"), 0) or 0) == 1 else 0.0
        elif game.get("_is_divisional_meta") is not None:
            raw_features["is_divisional"] = 1.0 if game["_is_divisional_meta"] else 0.0
        elif home_team and away_team:
            raw_features["is_divisional"] = 1.0 if is_divisional_matchup(home_team, away_team) else 0.0
        else:
            raw_features["is_divisional"] = 0.0

        if game.get("_is_playoff_meta") is not None:
            raw_features["is_playoff"] = 1.0 if game["_is_playoff_meta"] else 0.0
        else:
            game_type = str(game.get("game_type") or "").upper()
            if game_type:
                raw_features["is_playoff"] = 0.0 if game_type == "REG" else 1.0
            else:
                raw_features["is_playoff"] = 1.0 if week >= 19 else 0.0

        if is_home:
            rest_raw = _finite(game.get("home_rest"))
        else:
            rest_raw = _finite(game.get("away_rest"))
        if rest_raw is None:
            rest_raw = _finite(game.get("_rest_days_meta"))
        rest_days = REST_DEFAULT if rest_raw is None else float(rest_raw)
        raw_features["rest_days"] = float(rest_days)
        raw_features["is_short_week"] = 1.0 if rest_days <= SHORT_WEEK_MAX_REST else 0.0
        raw_features["is_post_bye"] = 1.0 if rest_days >= BYE_MIN_REST else 0.0

        raw_features.update(self._team_prior_values(team_norm))
        raw_features.update(self._opp_defense_values(opponent_norm))
        raw_features.update(self._opp_allowed_values(opponent_norm, bucket))
        raw_features.update(self._weather_values(game, weather_override))

        # Team QB passing prior (current starter, else last starter).
        qb_id_for_team = current_qb_id or (self._last_starter.get(team_norm) if team_norm else None)
        resolved_qb = self._resolve_player_id(qb_id_for_team) if qb_id_for_team else None
        qb_state = self.players.get(resolved_qb) if resolved_qb else None
        qb_bucket = (qb_state.get("last_bucket") if qb_state else None) or "QB"
        qb_priors = self._player_priors_cached(resolved_qb, qb_state, qb_bucket, season)
        raw_features["team_qb_pass_yds_ewma5"] = float(
            qb_priors.get(
                "passing_yards_ewma5_internal",
                self._position_prior("QB", "passing_yards"),
            )
        )

        # Injuries / teammate redistribution.
        ctx = self._injury_context(team_norm, season, week, injuries_override)
        own_names = set()
        own_espn = set()
        if state is not None:
            if state.get("player_name"):
                own_names.add(_normalize_name(state["player_name"]))
            if state.get("espn_id"):
                own_espn.add(str(state["espn_id"]))
        if _row_player_name:
            own_names.add(_normalize_name(_row_player_name))
        if _row_espn_id:
            own_espn.add(str(_row_espn_id))
        if canonical_id and canonical_id in self._player_name_by_id:
            own_names.add(_normalize_name(self._player_name_by_id[canonical_id]))
        if canonical_id and canonical_id in self._espn_by_player_id:
            own_espn.add(str(self._espn_by_player_id[canonical_id]))
        # The caller-supplied id may itself be an ESPN id.
        if canonical_id and canonical_id in self._player_by_espn:
            own_espn.add(str(canonical_id))
        if player_id and str(player_id) in self._player_by_espn:
            own_espn.add(str(player_id))

        raw_features["player_is_questionable"] = 1.0 if (
            (canonical_id in ctx["questionable_ids"])
            or bool(own_names & ctx["questionable_names"])
            or bool(own_espn & ctx["questionable_espn"])
        ) else 0.0

        def _own_contrib(by_id, by_name, by_espn):
            if canonical_id in by_id:
                return float(by_id[canonical_id])
            hit = own_names & set(by_name.keys())
            if hit:
                return float(by_name[sorted(hit)[0]])
            hit = own_espn & set(by_espn.keys())
            if hit:
                return float(by_espn[sorted(hit)[0]])
            return 0.0

        raw_features["teammate_target_share_out"] = float(max(0.0,
            ctx["target_total"] - _own_contrib(ctx["target_by_id"], ctx["target_by_name"], ctx["target_by_espn"])
        ))
        raw_features["teammate_carry_share_out"] = float(max(0.0,
            ctx["carry_total"] - _own_contrib(ctx["carry_by_id"], ctx["carry_by_name"], ctx["carry_by_espn"])
        ))

        prior_qb_resolved = self._resolve_player_id(self._last_starter.get(team_norm)) if team_norm else None
        current_qb_resolved = resolved_current if current_qb_id else None
        team_prev_qb_out = 0.0
        if prior_qb_resolved and current_qb_resolved and str(prior_qb_resolved) != str(current_qb_resolved):
            team_prev_qb_out = 1.0
        else:
            effective_prior = prior_qb_resolved or current_qb_resolved
            prior_name = _normalize_name(self._last_starter_name.get(team_norm)) if team_norm else ""
            if effective_prior and (
                effective_prior in ctx["severe_ids"]
                or (prior_name and prior_name in ctx["severe_names"])
            ):
                team_prev_qb_out = 1.0
        raw_features["team_prev_qb_out"] = float(team_prev_qb_out)

        features = {}
        for name in NFL_PROP_FEATURES:
            value = _finite(raw_features.get(name), 0.0)
            features[name] = float(0.0 if value is None else value)
        return features, elig

    # -- public serving ---------------------------------------------------------
    def build_player_prop_features(self, player_id, team, opponent, game_meta,
                                   position=None, injuries_override=None,
                                   weather_override=None):
        """Features for one player prop. Same code path as training; no mutation."""
        return self._featurize_player(
            player_id, team, opponent, game_meta,
            position=position, injuries_override=injuries_override,
            weather_override=weather_override,
        )

    def build_slate_prop_features(self, props_df, game_meta_by_id=None,
                                  injuries_by_team=None, weather_by_game=None):
        """Batch-featurize a live/backtest prop slate.

        Returns a copy of ``props_df`` with every ``NFL_PROP_FEATURES``
        column, the eligibility columns and ``position_bucket`` added.
        Unknown / rookie players resolve to position-level priors, so the
        output is always finite with zero NaNs/infs.
        """
        if props_df is None:
            out = pd.DataFrame(columns=list(NFL_PROP_FEATURES) + ELIGIBILITY_COLUMNS + ["position_bucket"])
            return out
        if not isinstance(props_df, pd.DataFrame):
            out = pd.DataFrame(list(props_df))
        else:
            out = props_df.copy()
        if out.empty:
            extra = pd.DataFrame({
                **{name: pd.Series(dtype=float) for name in NFL_PROP_FEATURES},
                **{name: pd.Series(dtype=int) for name in ELIGIBILITY_COLUMNS},
                "position_bucket": pd.Series(dtype=object),
            })
            drop = [c for c in extra.columns if c in out.columns]
            return pd.concat([out.drop(columns=drop), extra], axis=1)

        meta_by_id = game_meta_by_id or {}
        weather_by = weather_by_game or {}
        feature_rows = []
        elig_rows = []
        bucket_rows = []

        for _idx, row in out.iterrows():
            rec = row.to_dict() if hasattr(row, "to_dict") else dict(row)
            game_id = rec.get("game_id")
            meta = {}
            if isinstance(meta_by_id, dict) and meta_by_id:
                candidates = [game_id, str(game_id) if game_id is not None else None,
                              rec.get("espn_event_id"), rec.get("event_id")]
                candidates = [c for c in candidates if c is not None]
                season_v = _finite(rec.get("season"))
                week_v = _finite(rec.get("week"))
                home_v = _norm_team(rec.get("home_team"))
                away_v = _norm_team(rec.get("away_team"))
                if season_v is not None and week_v is not None and home_v and away_v:
                    candidates.append((int(season_v), int(week_v), home_v, away_v))
                    candidates.append((int(season_v), int(week_v), away_v, home_v))
                for cand in candidates:
                    if cand is not None and cand in meta_by_id:
                        found = meta_by_id[cand]
                        meta = dict(found) if isinstance(found, dict) else {}
                        break
            # Row-level pre-game fields override dict meta when present.
            for key in (
                "season", "week", "game_id", "game_type", "home_team", "away_team",
                "home_rest", "away_rest", "spread_line", "total_line", "div_game",
                "roof", "temp", "wind", "location", "home_qb_id", "away_qb_id",
                "home_qb_name", "away_qb_name", "indoor",
            ):
                if key in rec and _none_if_nan(rec.get(key)) is not None:
                    meta[key] = rec.get(key)

            weather = None
            if isinstance(weather_by, dict) and weather_by:
                weather_candidates = (game_id, str(game_id) if game_id is not None else None,
                                      rec.get("espn_event_id"), rec.get("event_id"))
                for cand in [c for c in weather_candidates if c is not None]:
                    if cand is not None and cand in weather_by:
                        weather = weather_by[cand]
                        break

            espn_id = rec.get("espn_player_id") or rec.get("espn_id")
            player_name = (rec.get("player_name") or rec.get("player_display_name")
                           or rec.get("player") or rec.get("name"))
            raw_pid = rec.get("player_id") or rec.get("gsis_id")
            canonical = self._resolve_player_id(
                raw_pid, player_name, espn_id, team=_norm_team(rec.get("team")))

            team = _norm_team(rec.get("team"))
            opponent = _norm_team(rec.get("opponent"))
            if team is None:
                state = self.players.get(canonical) if canonical else None
                team = state.get("last_team") if state else None
            if team is None:
                home_v = _norm_team(meta.get("home_team"))
                away_v = _norm_team(meta.get("away_team"))
                if home_v or away_v:
                    team = home_v or away_v
            if opponent is None and team is not None:
                home_v = _norm_team(meta.get("home_team"))
                away_v = _norm_team(meta.get("away_team"))
                if home_v and away_v:
                    opponent = away_v if team == home_v else home_v

            position = rec.get("position")
            features, elig = self._featurize_player_with_eligibility(
                canonical, team, opponent, meta,
                position=position, injuries_override=injuries_by_team,
                weather_override=weather,
                _row_player_name=player_name, _row_espn_id=espn_id,
            )
            bucket = _position_bucket(position)
            if bucket is None and canonical in self.players:
                bucket = self.players[canonical].get("last_bucket")
            feature_rows.append([float(features[name]) for name in NFL_PROP_FEATURES])
            elig_rows.append([int(elig[name]) for name in ELIGIBILITY_COLUMNS])
            bucket_rows.append(bucket)

        original_index = out.index
        drop = [c for c in list(NFL_PROP_FEATURES) + ELIGIBILITY_COLUMNS + ["position_bucket"]
                if c in out.columns]
        work = out.drop(columns=drop).reset_index(drop=True)
        feat_df = pd.DataFrame(feature_rows, columns=NFL_PROP_FEATURES, dtype=float)
        elig_df = pd.DataFrame(elig_rows, columns=ELIGIBILITY_COLUMNS, dtype=int)
        result = pd.concat(
            [work, feat_df, elig_df,
             pd.Series(bucket_rows, name="position_bucket", dtype=object)],
            axis=1,
        )
        result.index = original_index
        return result


def build_nfl_prop_training_dataset(db_path=None, min_season=2020, max_season=None):
    """Return one row per offensive player-game (completed games only).

    The frame contains metadata columns, every ``NFL_PROP_FEATURES``
    column, every target column (``y_*`` incl. ``y_anytime_td_count``) and
    the pre-game eligibility columns (``elig_*``).  Weeks are replayed
    strictly in ``(season, week)`` order; every row sees only state from
    strictly earlier weeks.  Seasons before ``min_season`` still update
    state but emit no rows.
    """
    path = _resolve_db_path(db_path)
    engine = NFLPropFeatureEngine()
    engine.db_path = path
    engine._ingest(_load_tables(path))
    return engine._replay(emit=True, min_season=min_season, max_season=max_season)
