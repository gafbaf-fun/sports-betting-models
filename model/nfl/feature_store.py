"""
Point-in-time NFL feature store (2020–present).

Ratings for every game in ``(season, week)`` are fit only on completed games
with an earlier ``(season, week)``. Elo, QB value, and rolling histories are
updated only after that week's feature rows are extracted, so training and
``NFLFeatureEngine.build_matchup_features`` share one code path.

Market prices are never model inputs. Closing lines are copied onto the
metadata frame for evaluation only.
"""
from collections import defaultdict
import math
import os
import sqlite3
import sys

import numpy as np
import pandas as pd

_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

import config  # noqa: E402
from model.nfl.config import (  # noqa: E402
    NFL_STADIUMS,
    haversine_miles,
    is_divisional_matchup,
    normalize_nfl_team_abbrev,
    position_weight,
    timezone_diff,
)

# ---------------------------------------------------------------------------
# Canonical feature lists (no market odds)
# ---------------------------------------------------------------------------
NFL_SPREAD_FEATURES = [
    "qb_adj_elo_diff",
    "home_qb_adj_elo",
    "away_qb_adj_elo",
    "net_epa_srs_diff",
    "off_epa_srs_diff",
    "def_epa_srs_diff",
    "net_pass_epa_srs_diff",
    "net_rush_epa_srs_diff",
    "net_pts_srs_diff",
    "early_down_epa_diff",
    "success_rate_diff",
    "ewma4_epa_diff",
    "st_epa_diff",
    "turnover_luck_diff",
    "pythag_luck_diff",
    "rest_diff",
    "home_post_bye",
    "away_post_bye",
    "is_short_week",
    "travel_miles_k",
    "west_to_east_early",
    "is_divisional",
    "is_neutral",
    "home_altitude_adv",
    "non_qb_injury_diff",
]

NFL_TOTAL_FEATURES = [
    "expected_total_srs",
    "sum_off_vs_def_epa",
    "sum_pass_epa_vs_def",
    "combined_plays_ewma",
    "combined_pass_rate_ewma",
    "combined_rz_td_rate",
    "combined_explosive_rate",
    "combined_early_down_epa",
    "is_dome",
    "wind_mph",
    "wind_over_12",
    "wind_x_pass_rate",
    "temp_below_35",
    "is_divisional",
    "is_playoff",
    "is_short_week",
    "combined_non_qb_injury",
]

NFL_MARKET_RESIDUAL_FEATURES = [
    "turnover_luck_diff",
    "pythag_luck_diff",
    "early_down_epa_diff",
    "ewma4_epa_diff",
    "rest_diff",
    "home_post_bye",
    "away_post_bye",
    "is_short_week",
    "west_to_east_early",
    "is_divisional",
    "wind_over_12",
    "wind_x_pass_rate",
    "temp_below_35",
    "is_dome",
    "non_qb_injury_diff",
    "qb_adj_delta_diff",
]


def _dedupe(sequences):
    out = []
    seen = set()
    for seq in sequences:
        for name in seq:
            if name not in seen:
                seen.add(name)
                out.append(name)
    return out


NFL_ALL_FEATURES = _dedupe([
    NFL_SPREAD_FEATURES,
    NFL_TOTAL_FEATURES,
    NFL_MARKET_RESIDUAL_FEATURES,
])

META_COLUMNS = [
    "game_id", "season", "week", "gameday", "game_type",
    "home_team", "away_team", "home_score", "away_score", "result", "total",
    "is_tie", "spread_line", "home_spread_odds", "away_spread_odds",
    "total_line", "over_odds", "under_odds", "home_moneyline", "away_moneyline",
    "elo_expected_margin", "elo_win_prob", "home_elo", "away_elo",
    "home_qb_name", "away_qb_name",
]

# ---------------------------------------------------------------------------
# Elo / QB / SRS constants
# ---------------------------------------------------------------------------
ELO_INIT = 1505.0
ELO_K = 20.0
ELO_REVERT = 0.67
ELO_HFA = 42.0
ELO_DEN_EXTRA = 6.0
ELO_QB_SCALE = 450.0
ELO_QB_CLIP = 160.0
ELO_MARGIN_DIVISOR = 25.0

QB_DECAY = 0.90
QB_PRIOR_DROPBACKS = 120.0
QB_REPLACEMENT = -0.08
QB_BASELINE_DECAY = 0.85
QB_CPOE_COEF = 0.015
QB_RUSH_COEF = 0.12

SRS_HALF_LIFE_WEEKS = 10.0
SRS_WINDOW_WEEKS = 24.0
SRS_PRIOR_SEASON_WEIGHT = 0.65
SRS_RIDGE = 8.0
SRS_MIN_GAMES = 10
SEASON_WEEK_STRIDE = 30
POINTS_MU_PRIOR = 22.0

ALPHA_ROLL = 0.30
ALPHA_EWMA4 = 0.40
MIN_GAMES_SHRINK = 4
ST_PRIOR_GAMES = 12.0
ST_CLIP = 3.0
INJURY_CAP = 4.0
PYTHAG_EXP = 2.37
PYTHAG_PRIOR_GAMES = 4.0
PYTHAG_PRIOR_WINS = 2.0
PYTHAG_PRIOR_PPG = 22.0
TURNOVER_WINDOW = 8
PYTHAG_WINDOW = 12
REST_DEFAULT = 7.0
SHORT_WEEK_MAX_REST = 6.0
BYE_MIN_REST = 13.0
WIND_DEFAULT = 7.0
ALTITUDE_ADV_FT = 4000.0

LEAGUE_PRIORS = {
    "early_off": 0.02,
    "early_net": 0.0,
    "success": 0.45,
    "net_epa": 0.0,
    "plays": 64.0,
    "pass_rate": 0.60,
    "rz": 0.55,
    "explosive": 0.09,
    "st": 0.0,
}
LEAGUE_PRIOR_N = 8.0

_INDOOR_ROOFS = {"dome", "closed"}
_OUTDOOR_ROOFS = {"outdoors", "open"}
# Season-long reserve designations (IR / PUP) carry ZERO weight: the historical
# ``nfl_injuries`` training table contains no IR rows (players on IR drop off the
# weekly report and their absence is already priced into team ratings), so
# counting them live would create a train/serve skew.
_STATUS_MULT = {
    "OUT": 1.0,
    "IR": 0.0,
    "INJURED RESERVE": 0.0,
    "INJURED-RESERVE": 0.0,
    "RESERVE/INJURED": 0.0,
    "PUP": 0.0,
    "DOUBTFUL": 0.75,
    "QUESTIONABLE": 0.25,
}
_QB_POSITIONS = {"QB"}


def _none_if_nan(value):
    if value is None:
        return None
    try:
        if value is pd.NaT or pd.isna(value):
            return None
    except (TypeError, ValueError):
        pass
    return value


def _finite(value, default=None):
    value = _none_if_nan(value)
    if value is None:
        return default
    try:
        out = float(value)
    except (TypeError, ValueError):
        return default
    if not math.isfinite(out):
        return default
    return out


def _clip(value, lo, hi):
    return float(max(lo, min(hi, value)))


def _week_index(season, week):
    return int(season) * SEASON_WEEK_STRIDE + int(week)


def _reverted_elo(elo, steps):
    out = dict(elo)
    for _ in range(int(steps)):
        for team in list(out.keys()):
            out[team] = ELO_REVERT * out[team] + (1.0 - ELO_REVERT) * ELO_INIT
    return out


def _effective_hfa(home_team, neutral):
    if neutral:
        return 0.0
    if home_team == "DEN":
        return ELO_HFA + ELO_DEN_EXTRA
    return ELO_HFA


def _elo_win_prob(elo_diff):
    return 1.0 / (1.0 + 10.0 ** (-float(elo_diff) / 400.0))


def _mov_multiplier(margin, winner_elo_diff):
    denom = float(winner_elo_diff) * 0.001 + 2.2
    if denom < 0.05:
        denom = 0.05
    return math.log(abs(float(margin)) + 1.0) * (2.2 / denom)


def _is_neutral_location(location, neutral_site=None):
    if neutral_site is True:
        return True
    if location is None:
        return False
    return str(location).strip().lower() == "neutral"


def _kickoff_hour(gametime):
    if gametime is None:
        return None
    text = str(gametime).strip()
    if not text:
        return None
    try:
        return int(text.split(":")[0])
    except (TypeError, ValueError):
        return None


def _ewma(values, alpha):
    """Chronological EWMA. ``values[0]`` is the oldest observation."""
    if not values:
        return None
    acc = float(values[0])
    one_m = 1.0 - alpha
    for value in values[1:]:
        acc = alpha * float(value) + one_m * acc
    return acc


def _rolled(values, alpha, league_mean):
    """EWMA shrunk toward ``league_mean`` until four prior games exist."""
    clean = [float(v) for v in values if v is not None and math.isfinite(float(v))]
    n = len(clean)
    if n == 0:
        return float(league_mean)
    acc = _ewma(clean, alpha)
    if n < MIN_GAMES_SHRINK:
        weight = n / float(MIN_GAMES_SHRINK)
        acc = weight * acc + (1.0 - weight) * float(league_mean)
    return float(acc)


def _pythag(points_for, points_against):
    pf = max(float(points_for), 0.1)
    pa = max(float(points_against), 0.1)
    pf_e = pf ** PYTHAG_EXP
    pa_e = pa ** PYTHAG_EXP
    return pf_e / (pf_e + pa_e)


def _pythag_luck(history):
    window = history[-PYTHAG_WINDOW:]
    wins = sum(game["win"] for game in window)
    pf = sum(game["pf"] for game in window)
    pa = sum(game["pa"] for game in window)
    n = float(len(window))
    win_pct = (wins + PYTHAG_PRIOR_WINS) / (n + PYTHAG_PRIOR_GAMES)
    py = _pythag(pf + PYTHAG_PRIOR_PPG * PYTHAG_PRIOR_GAMES, pa + PYTHAG_PRIOR_PPG * PYTHAG_PRIOR_GAMES)
    return win_pct - py


def _turnover_luck(history):
    """Fumble-recovery rate above 0.50, plus point margin left unexplained by EPA."""
    window = history[-TURNOVER_WINDOW:]
    if not window:
        return 0.0
    recovered = sum(game["fum_rec"] for game in window)
    lost = sum(game["fum_lost"] for game in window)
    fumbles = recovered + lost
    if fumbles > 0.0:
        rate_excess = (recovered / fumbles - 0.5) * (fumbles / (fumbles + 8.0))
    else:
        rate_excess = 0.0
    residuals = []
    for game in window:
        plays = game["plays"] if game["plays"] else 0.0
        epa_margin = (game["off_epa"] - game["def_epa"]) * plays
        residuals.append((game["pf"] - game["pa"]) - epa_margin)
    residual = sum(residuals) / len(residuals)
    shrink = len(residuals) / (len(residuals) + 6.0)
    return 4.0 * rate_excess + 0.10 * residual * shrink


def _qb_composite(pass_epa, cpoe, rush_epa):
    pass_epa = 0.0 if pass_epa is None else float(pass_epa)
    cpoe = 0.0 if cpoe is None else float(cpoe)
    rush_epa = 0.0 if rush_epa is None else float(rush_epa)
    rush_bonus = QB_RUSH_COEF * _clip(rush_epa, -1.0, 1.5)
    return pass_epa + QB_CPOE_COEF * cpoe + rush_bonus


def _injury_status_mult(status):
    if status is None:
        return 0.0
    key = str(status).strip().upper()
    return _STATUS_MULT.get(key, 0.0)


def _injury_load(rows):
    """Capped non-QB injury points for one team-week."""
    if not rows:
        return 0.0
    seen = set()
    total = 0.0
    for row in rows:
        if not isinstance(row, dict):
            continue
        name = (
            row.get("player_name") or row.get("player") or row.get("player_id")
            or row.get("espn_id") or row.get("name")
        )
        if name is not None:
            key = str(name).strip().lower()
            if key in seen:
                continue
            seen.add(key)
        position = row.get("position")
        if position is not None and str(position).strip().upper() in _QB_POSITIONS:
            continue
        mult = _injury_status_mult(row.get("report_status", row.get("status")))
        if mult <= 0.0:
            continue
        total += mult * float(position_weight(position))
    return float(min(INJURY_CAP, total))


def _solve_net(obs, teams, ridge):
    """Weighted margin SRS: ``r_home - r_away + hca * hfa = margin``."""
    n = len(teams)
    dim = n + 1
    A = np.zeros((dim, dim), dtype=float)
    b = np.zeros(dim, dtype=float)
    hca_i = n
    for home_i, away_i, margin, weight, hfa in obs:
        A[home_i, home_i] += weight
        A[away_i, away_i] += weight
        A[home_i, away_i] -= weight
        A[away_i, home_i] -= weight
        b[home_i] += weight * margin
        b[away_i] -= weight * margin
        if hfa:
            A[home_i, hca_i] += weight * hfa
            A[hca_i, home_i] += weight * hfa
            A[away_i, hca_i] -= weight * hfa
            A[hca_i, away_i] -= weight * hfa
            A[hca_i, hca_i] += weight * hfa * hfa
            b[hca_i] += weight * hfa * margin
    for i in range(n):
        A[i, i] += ridge
    A[hca_i, hca_i] += 1.0
    sol = np.linalg.solve(A, b)
    centered = sol[:n] - sol[:n].mean()
    ratings = {teams[i]: float(centered[i]) for i in range(n)}
    return ratings, float(sol[hca_i])


def _solve_offdef(obs, teams, ridge):
    """Weighted off/def SRS. Positive defense rating means a better defense.

    ``off_home - def_away + mu + hca * hfa = home_stat``
    ``off_away - def_home + mu - hca * hfa = away_stat``
    """
    n = len(teams)
    dim = 2 * n + 2
    B = np.zeros((dim, dim), dtype=float)
    c = np.zeros(dim, dtype=float)
    mu_i = 2 * n
    hca_i = 2 * n + 1
    for home_i, away_i, home_stat, away_stat, weight, hfa in obs:
        equations = (
            ((home_i, n + away_i, mu_i, hca_i), (1.0, -1.0, 1.0, hfa), home_stat),
            ((away_i, n + home_i, mu_i, hca_i), (1.0, -1.0, 1.0, -hfa), away_stat),
        )
        for idxs, signs, target in equations:
            for k, sign_k in enumerate(signs):
                pk = idxs[k]
                wsk = weight * sign_k
                c[pk] += wsk * target
                for j, sign_j in enumerate(signs):
                    B[pk, idxs[j]] += wsk * sign_j
    offdef_ridge = ridge * 1.25
    for i in range(2 * n):
        B[i, i] += offdef_ridge
    B[mu_i, mu_i] += 0.01
    B[hca_i, hca_i] += 1.0
    sol = np.linalg.solve(B, c)
    off = sol[:n]
    defense = sol[n:2 * n]
    mu = float(sol[mu_i])
    off_mean = float(off.mean())
    def_mean = float(defense.mean())
    off = off - off_mean
    defense = defense - def_mean
    # Keep off - def + mu equal to the pre-centered prediction.
    mu = mu + off_mean - def_mean
    off_map = {teams[i]: float(off[i]) for i in range(n)}
    def_map = {teams[i]: float(defense[i]) for i in range(n)}
    return off_map, def_map, mu


def _empty_srs():
    return {
        "net_epa": {}, "off_epa": {}, "def_epa": {},
        "net_pass": {}, "off_pass": {}, "def_pass": {},
        "net_rush": {}, "off_rush": {}, "def_rush": {},
        "net_pts": {}, "off_pts": {}, "def_pts": {},
        "mu_pts": POINTS_MU_PRIOR,
        "mu_epa": 0.0,
    }


def _solve_nfl_ridge_srs(
    games,
    season,
    week,
    ridge_lambda=SRS_RIDGE,
    half_life_weeks=SRS_HALF_LIFE_WEEKS,
    window_weeks=SRS_WINDOW_WEEKS,
    prior_season_weight=SRS_PRIOR_SEASON_WEIGHT,
):
    """Time-decayed opponent-adjusted Ridge SRS as of the start of ``(season, week)``.

    Games from the prior season inside the trailing window are kept (so Weeks 1–4
    are not empty) and down-weighted by ``prior_season_weight``. Neutral-site
    games contribute a zero home-field column.
    """
    now = _week_index(season, week)
    ln2 = math.log(2.0)
    weighted = []
    for game in games:
        ago = now - int(game["abs_week"])
        if ago <= 0 or ago > window_weeks:
            continue
        weight = math.exp(-ln2 * ago / float(half_life_weeks)) if half_life_weeks > 0 else 1.0
        if int(game["season"]) < int(season):
            weight *= float(prior_season_weight)
        if weight <= 0.0:
            continue
        weighted.append((game, weight))

    if len(weighted) < SRS_MIN_GAMES:
        return _empty_srs()

    teams = sorted({side for game, _ in weighted for side in (game["home"], game["away"])})
    index = {team: i for i, team in enumerate(teams)}
    net_obs = {key: [] for key in ("epa", "pass", "rush", "pts")}
    od_obs = {key: [] for key in ("epa", "pass", "rush", "pts")}
    fields = {
        "epa": ("home_epa", "away_epa"),
        "pass": ("home_pass", "away_pass"),
        "rush": ("home_rush", "away_rush"),
        "pts": ("home_pts", "away_pts"),
    }
    for game, weight in weighted:
        home_i = index[game["home"]]
        away_i = index[game["away"]]
        hfa = 0.0 if game["neutral"] else 1.0
        for key, (home_field, away_field) in fields.items():
            home_stat = float(game[home_field])
            away_stat = float(game[away_field])
            net_obs[key].append((home_i, away_i, home_stat - away_stat, weight, hfa))
            od_obs[key].append((home_i, away_i, home_stat, away_stat, weight, hfa))

    out = _empty_srs()
    try:
        for key in ("epa", "pass", "rush", "pts"):
            net_map, _hca = _solve_net(net_obs[key], teams, ridge_lambda)
            off_map, def_map, mu = _solve_offdef(od_obs[key], teams, ridge_lambda)
            if not np.isfinite(list(net_map.values())).all() or not np.isfinite(list(off_map.values())).all():
                return _empty_srs()
            prefix = {"epa": "epa", "pass": "pass", "rush": "rush", "pts": "pts"}[key]
            out[f"net_{prefix}"] = net_map
            out[f"off_{prefix}"] = off_map
            out[f"def_{prefix}"] = def_map
            if key == "pts":
                out["mu_pts"] = float(mu) if math.isfinite(mu) else POINTS_MU_PRIOR
            elif key == "epa":
                out["mu_epa"] = float(mu) if math.isfinite(mu) else 0.0
    except np.linalg.LinAlgError:
        return _empty_srs()
    return out


def _rating(mapping, team):
    if not mapping:
        return 0.0
    return float(mapping.get(team, 0.0))


# ---------------------------------------------------------------------------
# Engine
# ---------------------------------------------------------------------------
class NFLFeatureEngine:
    """Stateful QB-adjusted Elo + Ridge SRS engine with train/serve parity.

    ``fit_from_db`` replays completed games through an optional cutoff.
    ``build_matchup_features`` reads that state and does not update it.
    """

    def __init__(self):
        self._reset()

    def _reset(self):
        self.db_path = None
        self.elo = {}
        self.state_season = None
        self.qb_sum = {}
        self.qb_weight = {}
        self.qb_baseline = {}
        self.last_starter = {}
        self.last_starter_name = {}
        self.qb_names = {}
        self.history = defaultdict(list)
        self.srs_games = []
        self.league_sum = {key: value * LEAGUE_PRIOR_N for key, value in LEAGUE_PRIORS.items()}
        self.league_n = {key: LEAGUE_PRIOR_N for key in LEAGUE_PRIORS}
        self.game_index = {}
        self.injuries = defaultdict(list)
        self.stats_by_game = defaultdict(dict)
        self.qb_by_game = defaultdict(list)
        self._weeks = []

    def _league(self, key):
        return self.league_sum[key] / self.league_n[key]

    def _begin_week(self, season):
        if self.state_season is None:
            self.state_season = int(season)
            return
        if int(season) > int(self.state_season):
            self.elo = _reverted_elo(self.elo, int(season) - int(self.state_season))
            self.state_season = int(season)
        elif int(season) < int(self.state_season):
            raise RuntimeError("NFL weeks must be replayed in chronological order")

    def _elo_map_for(self, season):
        if self.state_season is not None and int(season) > int(self.state_season):
            return _reverted_elo(self.elo, int(season) - int(self.state_season))
        return self.elo

    def _qb_value(self, player_id):
        if not player_id:
            return QB_REPLACEMENT
        weight = self.qb_weight.get(player_id, 0.0)
        total = self.qb_sum.get(player_id, 0.0)
        return (total + QB_PRIOR_DROPBACKS * QB_REPLACEMENT) / (weight + QB_PRIOR_DROPBACKS)

    def _qb_adjustment(self, team, qb_id):
        if qb_id is None or str(qb_id).strip() == "":
            qb_id = self.last_starter.get(team)
        if qb_id is None:
            return 0.0
        baseline = self.qb_baseline.get(team, QB_REPLACEMENT)
        raw = (self._qb_value(qb_id) - baseline) * ELO_QB_SCALE
        return _clip(raw, -ELO_QB_CLIP, ELO_QB_CLIP)

    def _update_qb(self, player_id, dropbacks, composite):
        if not player_id:
            return
        weight = self.qb_weight.get(player_id, 0.0) * QB_DECAY
        total = self.qb_sum.get(player_id, 0.0) * QB_DECAY
        dropbacks = _finite(dropbacks, 0.0) or 0.0
        if dropbacks <= 0.0:
            dropbacks = 1.0
        self.qb_weight[player_id] = weight + dropbacks
        self.qb_sum[player_id] = total + float(composite) * dropbacks

    def _update_baseline(self, team, qb_id, qb_name=None):
        if not team or not qb_id:
            return
        value = self._qb_value(qb_id)
        baseline = self.qb_baseline.get(team, QB_REPLACEMENT)
        self.qb_baseline[team] = QB_BASELINE_DECAY * baseline + (1.0 - QB_BASELINE_DECAY) * value
        self.last_starter[team] = qb_id
        name = _none_if_nan(qb_name) or self.qb_names.get(str(qb_id))
        if name:
            self.qb_names.setdefault(str(qb_id), str(name))
            self.last_starter_name[team] = str(name)
        else:
            self.last_starter_name.pop(team, None)

    def fit_from_db(self, db_path=None, through_season=None, through_week=None):
        """Replay completed games. Cutoff is inclusive: ``(season, week) <= through``.

        Pass ``through_week=0`` with ``through_season=S`` to stop at the end of
        season ``S - 1`` (the state required to price week 1 of season ``S``).
        """
        self._reset()
        path = _resolve_db_path(db_path)
        self.db_path = path
        tables = _load_tables(path)
        self._ingest(tables)
        self._replay(through_season=through_season, through_week=through_week, emit=False)
        return self

    def build_matchup_features(
        self,
        home_team,
        away_team,
        season,
        week,
        game_meta=None,
        weather=None,
        injuries_by_team=None,
        home_qb_id=None,
        away_qb_id=None,
    ):
        """Feature dict for one matchup. Does not mutate ratings."""
        home = normalize_nfl_team_abbrev(home_team)
        away = normalize_nfl_team_abbrev(away_team)
        if home is None or away is None or home == away:
            raise ValueError(f"Invalid NFL matchup: {home_team!r} vs {away_team!r}")
        season = int(season)
        week = int(week)
        game = dict(self.game_index.get((season, week, home, away), {}))
        game["home_team"] = home
        game["away_team"] = away
        game["season"] = season
        game["week"] = week
        if game_meta:
            for key, value in game_meta.items():
                if value is not None:
                    game[key] = value
        if weather:
            indoor = weather.get("indoor")
            if indoor is not None:
                game["indoor"] = bool(indoor)
            if _finite(weather.get("temp")) is not None:
                game["temp"] = weather.get("temp")
            if _finite(weather.get("wind")) is not None:
                game["wind"] = weather.get("wind")
        if home_qb_id is not None:
            game["home_qb_id"] = home_qb_id
        if away_qb_id is not None:
            game["away_qb_id"] = away_qb_id
        # Caller-supplied ids only. A scheduled DB row may already name a QB;
        # that is not an explicit override, so live injury fallback can still fire.
        # ``_replay`` never sets these keys.
        game["_home_qb_override"] = home_qb_id is not None
        game["_away_qb_override"] = away_qb_id is not None
        srs = _solve_nfl_ridge_srs(self.srs_games, season, week)
        elo_map = self._elo_map_for(season)
        features, _meta = self._featurize(game, srs, elo_map, injuries_by_team)
        features.update(_meta_diagnostics(game, elo_map, features, _meta))
        return features

    def _ingest(self, tables):
        games_df, stats_df, qb_df, inj_df = tables
        games = []
        if games_df is not None and not games_df.empty:
            for rec in games_df.to_dict(orient="records"):
                game = _normalize_game(rec)
                if game is None:
                    continue
                games.append(game)
                self.game_index[(game["season"], game["week"], game["home_team"], game["away_team"])] = game
        games.sort(key=lambda g: (g["season"], g["week"], g["gameday"] or "", g["gametime"] or "", g["game_id"]))
        grouped = defaultdict(list)
        for game in games:
            grouped[(game["season"], game["week"])].append(game)
        self._weeks = [(key, grouped[key]) for key in sorted(grouped)]

        if stats_df is not None and not stats_df.empty:
            for rec in stats_df.to_dict(orient="records"):
                game_id = _none_if_nan(rec.get("game_id"))
                team = normalize_nfl_team_abbrev(rec.get("team"))
                if game_id is None or team is None:
                    continue
                self.stats_by_game[str(game_id)][team] = rec
        if qb_df is not None and not qb_df.empty:
            for rec in qb_df.to_dict(orient="records"):
                game_id = _none_if_nan(rec.get("game_id"))
                if game_id is None:
                    continue
                self.qb_by_game[str(game_id)].append(rec)
        if inj_df is not None and not inj_df.empty:
            for rec in inj_df.to_dict(orient="records"):
                season = _finite(rec.get("season"))
                week = _finite(rec.get("week"))
                team = normalize_nfl_team_abbrev(rec.get("team"))
                if season is None or week is None or team is None:
                    continue
                self.injuries[(int(season), int(week), team)].append(rec)

    def _replay(self, through_season=None, through_week=None, emit=False,
                start_season=2020, end_season=None, min_prior_games=0, include_playoffs=True):
        feature_rows = []
        meta_rows = []
        y_win = []
        y_margin = []
        y_total = []
        for (season, week), games in self._weeks:
            if end_season is not None and season > int(end_season):
                break
            if _after_cutoff(season, week, through_season, through_week):
                break
            self._begin_week(season)
            completed = [game for game in games if game["completed"]]
            emit_games = []
            if emit:
                for game in completed:
                    if _emit_game(game, start_season, end_season, include_playoffs,
                                  min_prior_games, self.history):
                        emit_games.append(game)
            if emit_games:
                srs = _solve_nfl_ridge_srs(self.srs_games, season, week)
                elo_map = self._elo_map_for(season)
                for game in emit_games:
                    features, diag = self._featurize(game, srs, elo_map, None)
                    feature_rows.append(features)
                    meta_rows.append(_meta_row(game, elo_map, features, diag))
                    y_win.append(diag["y_win"])
                    y_margin.append(diag["y_margin"])
                    y_total.append(diag["y_total"])
            if completed:
                self._record_week(completed)
        if not emit:
            return None
        return _pack_frames(feature_rows, y_win, y_margin, y_total, meta_rows)

    def _record_week(self, games):
        """Apply one week's results using only pre-week Elo (no within-week leakage)."""
        pre_elo = dict(self.elo)
        deltas = defaultdict(float)
        for game in games:
            delta = _elo_delta(pre_elo, game)
            deltas[game["home_team"]] += delta
            deltas[game["away_team"]] -= delta
        for team, delta in deltas.items():
            base = pre_elo.get(team, ELO_INIT)
            self.elo[team] = base + delta

        for game in games:
            qbs = self.qb_by_game.get(game["game_id"], [])
            for row in qbs:
                player_id = _none_if_nan(row.get("player_id"))
                if player_id is None:
                    continue
                player_name = _none_if_nan(row.get("player_name"))
                if player_name:
                    self.qb_names[str(player_id)] = str(player_name)
                composite = _qb_composite(
                    _finite(row.get("pass_epa_per_play"), 0.0),
                    _finite(row.get("cpoe"), 0.0),
                    _finite(row.get("rush_epa_per_play"), 0.0),
                )
                self._update_qb(str(player_id), row.get("dropbacks"), composite)
            for side in ("home", "away"):
                qb_id = _qb_id(game.get(f"{side}_qb_id"))
                qb_name = _none_if_nan(game.get(f"{side}_qb_name"))
                if qb_id is not None and not qb_name:
                    for row in qbs:
                        if str(_none_if_nan(row.get("player_id"))) == qb_id:
                            qb_name = _none_if_nan(row.get("player_name"))
                            break
                self._update_baseline(game[f"{side}_team"], qb_id, qb_name)
            self._record_team_sides(game)

    def _record_team_sides(self, game):
        stats = self.stats_by_game.get(game["game_id"], {})
        home = game["home_team"]
        away = game["away_team"]
        home_stats = stats.get(home)
        away_stats = stats.get(away)
        srs_row = _srs_row(game, home_stats, away_stats)
        self.srs_games.append(srs_row)
        for team, opp_stats, pf, pa in (
            (home, away_stats, game["home_score"], game["away_score"]),
            (away, home_stats, game["away_score"], game["home_score"]),
        ):
            own = stats.get(team)
            rec = _history_record(own, pf, pa)
            self.history[team].append(rec)
            _accumulate_league(self.league_sum, self.league_n, rec)

    def _team_rollups(self, team):
        hist = self.history.get(team, [])
        early = _rolled((g["early_net"] for g in hist), ALPHA_ROLL, self._league("early_net"))
        early_off = _rolled((g["early_off"] for g in hist), ALPHA_ROLL, self._league("early_off"))
        success = _rolled((g["success"] for g in hist), ALPHA_ROLL, self._league("success"))
        ewma4 = _rolled((g["net_epa"] for g in hist), ALPHA_EWMA4, self._league("net_epa"))
        st_raw = _rolled((g["st"] for g in hist), ALPHA_ROLL, self._league("st"))
        st_n = sum(1 for g in hist if g["st"] is not None)
        st = st_raw * (st_n / (st_n + ST_PRIOR_GAMES))
        plays = _rolled((g["plays"] for g in hist), ALPHA_ROLL, self._league("plays"))
        pass_rate = _rolled((g["pass_rate"] for g in hist), ALPHA_ROLL, self._league("pass_rate"))
        rz = _rolled((g["rz"] for g in hist), ALPHA_ROLL, self._league("rz"))
        explosive = _rolled((g["explosive"] for g in hist), ALPHA_ROLL, self._league("explosive"))
        return {
            "early": early,
            "early_off": early_off,
            "success": success,
            "ewma4": ewma4,
            "st": st,
            "plays": plays,
            "pass_rate": pass_rate,
            "rz": rz,
            "explosive": explosive,
            "turnover_luck": _turnover_luck(hist),
            "pythag_luck": _pythag_luck(hist),
            "games": len(hist),
        }

    def _injury_points(self, team, season, week, override):
        if override is not None:
            rows = _override_rows(override, team)
        else:
            rows = self.injuries.get((int(season), int(week), team), [])
        return _injury_load(rows)

    def _featurize(self, game, srs, elo_map, injuries_override):
        home = game["home_team"]
        away = game["away_team"]
        neutral = _is_neutral_location(game.get("location"), game.get("neutral_site"))
        hfa = _effective_hfa(home, neutral)
        home_elo = float(elo_map.get(home, ELO_INIT))
        away_elo = float(elo_map.get(away, ELO_INIT))
        home_qb = _qb_id(game.get("home_qb_id"))
        away_qb = _qb_id(game.get("away_qb_id"))
        home_qb_adj = self._qb_adjustment(home, home_qb)
        away_qb_adj = self._qb_adjustment(away, away_qb)
        qb_diag = {}
        if injuries_override is not None:
            # Live serving only: historical training (injuries_override=None)
            # never reaches this branch, so train-time features are unchanged.
            adjusted = {}
            for side, team, qb, adj in (("home", home, home_qb, home_qb_adj),
                                        ("away", away, away_qb, away_qb_adj)):
                explicit_override = bool(game.get(f"_{side}_qb_override"))
                if qb is None:
                    assumed_name = self.last_starter_name.get(team)
                else:
                    assumed_name = (
                        self.qb_names.get(str(qb))
                        or _none_if_nan(game.get(f"{side}_qb_name"))
                        or self.last_starter_name.get(team)
                    )
                status = _matching_qb_injury_status(injuries_override, team, assumed_name)
                fallback = (
                    (not explicit_override)
                    and (qb is not None or self.last_starter.get(team) is not None)
                    and status in ("Out", "Doubtful", "Injured Reserve")
                )
                if fallback:
                    baseline = self.qb_baseline.get(team, QB_REPLACEMENT)
                    adj = _clip((QB_REPLACEMENT - baseline) * ELO_QB_SCALE, -ELO_QB_CLIP, ELO_QB_CLIP)
                adjusted[side] = adj
                qb_diag[f"{side}_assumed_qb_name"] = assumed_name
                qb_diag[f"{side}_qb_starter_out_fallback"] = bool(fallback)
                qb_diag[f"{side}_assumed_starter_injury_status"] = status
                qb_diag[f"{side}_qb_source"] = (
                    "override" if explicit_override else ("game" if qb is not None else "last_starter")
                )
            home_qb_adj = adjusted["home"]
            away_qb_adj = adjusted["away"]
        qb_adj_elo_diff = (home_elo - away_elo) + hfa + (home_qb_adj - away_qb_adj)

        h_roll = self._team_rollups(home)
        a_roll = self._team_rollups(away)
        home_inj = self._injury_points(home, game["season"], game["week"], injuries_override)
        away_inj = self._injury_points(away, game["season"], game["week"], injuries_override)

        off_epa_h = _rating(srs["off_epa"], home)
        off_epa_a = _rating(srs["off_epa"], away)
        def_epa_h = _rating(srs["def_epa"], home)
        def_epa_a = _rating(srs["def_epa"], away)
        off_pass_h = _rating(srs["off_pass"], home)
        off_pass_a = _rating(srs["off_pass"], away)
        def_pass_h = _rating(srs["def_pass"], home)
        def_pass_a = _rating(srs["def_pass"], away)
        off_pts_h = _rating(srs["off_pts"], home)
        off_pts_a = _rating(srs["off_pts"], away)
        def_pts_h = _rating(srs["def_pts"], home)
        def_pts_a = _rating(srs["def_pts"], away)
        mu_pts = float(srs.get("mu_pts", POINTS_MU_PRIOR))

        weather = _weather_features(game, home, neutral, 0.5 * (h_roll["pass_rate"] + a_roll["pass_rate"]))
        situ = _situational_features(game, home, away, neutral)
        st_diff = _clip(h_roll["st"] - a_roll["st"], -ST_CLIP, ST_CLIP)

        raw = {
            "qb_adj_elo_diff": qb_adj_elo_diff,
            "home_qb_adj_elo": home_qb_adj,
            "away_qb_adj_elo": away_qb_adj,
            "qb_adj_delta_diff": home_qb_adj - away_qb_adj,
            "net_epa_srs_diff": _rating(srs["net_epa"], home) - _rating(srs["net_epa"], away),
            "off_epa_srs_diff": off_epa_h - off_epa_a,
            "def_epa_srs_diff": def_epa_h - def_epa_a,
            "net_pass_epa_srs_diff": _rating(srs["net_pass"], home) - _rating(srs["net_pass"], away),
            "net_rush_epa_srs_diff": _rating(srs["net_rush"], home) - _rating(srs["net_rush"], away),
            "net_pts_srs_diff": _rating(srs["net_pts"], home) - _rating(srs["net_pts"], away),
            "early_down_epa_diff": h_roll["early"] - a_roll["early"],
            "success_rate_diff": h_roll["success"] - a_roll["success"],
            "ewma4_epa_diff": h_roll["ewma4"] - a_roll["ewma4"],
            "st_epa_diff": st_diff,
            "turnover_luck_diff": h_roll["turnover_luck"] - a_roll["turnover_luck"],
            "pythag_luck_diff": h_roll["pythag_luck"] - a_roll["pythag_luck"],
            "expected_total_srs": 2.0 * mu_pts + off_pts_h + off_pts_a - def_pts_h - def_pts_a,
            "sum_off_vs_def_epa": (off_epa_h - def_epa_a) + (off_epa_a - def_epa_h),
            "sum_pass_epa_vs_def": (off_pass_h - def_pass_a) + (off_pass_a - def_pass_h),
            "combined_plays_ewma": h_roll["plays"] + a_roll["plays"],
            "combined_pass_rate_ewma": 0.5 * (h_roll["pass_rate"] + a_roll["pass_rate"]),
            "combined_rz_td_rate": 0.5 * (h_roll["rz"] + a_roll["rz"]),
            "combined_explosive_rate": 0.5 * (h_roll["explosive"] + a_roll["explosive"]),
            "combined_early_down_epa": h_roll["early_off"] + a_roll["early_off"],
            # Sign convention: home_inj - away_inj. > 0 means the HOME team
            # carries more (non-QB) injury load. Mirrored in predictor
            # diagnostics as ``home_minus_away_injury_load``.
            "non_qb_injury_diff": home_inj - away_inj,
            "combined_non_qb_injury": home_inj + away_inj,
        }
        raw.update(weather)
        raw.update(situ)
        features = {}
        for name in NFL_ALL_FEATURES:
            value = float(raw.get(name, 0.0))
            if not math.isfinite(value):
                value = 0.0
            features[name] = value
        diag = {
            "home_elo": home_elo,
            "away_elo": away_elo,
            "qb_adj_elo_diff": features["qb_adj_elo_diff"],
        }
        diag.update(qb_diag)
        return features, diag


def _qb_id(value):
    value = _none_if_nan(value)
    if value is None:
        return None
    text = str(value).strip()
    return text or None


def _after_cutoff(season, week, through_season, through_week):
    if through_season is None and through_week is None:
        return False
    if through_season is None:
        return int(week) > int(through_week)
    last_week = 99 if through_week is None else int(through_week)
    return (int(season), int(week)) > (int(through_season), last_week)


def _emit_game(game, start_season, end_season, include_playoffs, min_prior_games, history):
    if game["season"] < int(start_season):
        return False
    if end_season is not None and game["season"] > int(end_season):
        return False
    if not include_playoffs and str(game.get("game_type") or "REG").upper() != "REG":
        return False
    if len(history.get(game["home_team"], ())) < int(min_prior_games):
        return False
    if len(history.get(game["away_team"], ())) < int(min_prior_games):
        return False
    return True


def _elo_delta(pre_elo, game):
    margin = float(game["home_score"]) - float(game["away_score"])
    neutral = _is_neutral_location(game.get("location"), game.get("neutral_site"))
    hfa = _effective_hfa(game["home_team"], neutral)
    home_elo = float(pre_elo.get(game["home_team"], ELO_INIT))
    away_elo = float(pre_elo.get(game["away_team"], ELO_INIT))
    elo_diff = (home_elo + hfa) - away_elo
    expected = _elo_win_prob(elo_diff)
    if margin == 0.0:
        # A tie is half a win: the favourite loses rating, the underdog gains.
        return ELO_K * (0.5 - expected)
    actual = 1.0 if margin > 0.0 else 0.0
    winner_diff = elo_diff if margin > 0.0 else -elo_diff
    multiplier = _mov_multiplier(margin, winner_diff)
    return ELO_K * multiplier * (actual - expected)


def _normalize_game(rec):
    home = normalize_nfl_team_abbrev(rec.get("home_team"))
    away = normalize_nfl_team_abbrev(rec.get("away_team"))
    season = _finite(rec.get("season"))
    week = _finite(rec.get("week"))
    game_id = _none_if_nan(rec.get("game_id"))
    if home is None or away is None or season is None or week is None or game_id is None:
        return None
    home_score = _finite(rec.get("home_score"))
    away_score = _finite(rec.get("away_score"))
    completed = home_score is not None and away_score is not None
    return {
        "game_id": str(game_id),
        "season": int(season),
        "week": int(week),
        "game_type": _none_if_nan(rec.get("game_type")) or "REG",
        "gameday": _none_if_nan(rec.get("gameday")),
        "gametime": _none_if_nan(rec.get("gametime")),
        "home_team": home,
        "away_team": away,
        "home_score": home_score,
        "away_score": away_score,
        "completed": completed,
        "home_rest": _finite(rec.get("home_rest")),
        "away_rest": _finite(rec.get("away_rest")),
        "home_moneyline": _finite(rec.get("home_moneyline")),
        "away_moneyline": _finite(rec.get("away_moneyline")),
        "spread_line": _finite(rec.get("spread_line")),
        "home_spread_odds": _finite(rec.get("home_spread_odds")),
        "away_spread_odds": _finite(rec.get("away_spread_odds")),
        "total_line": _finite(rec.get("total_line")),
        "over_odds": _finite(rec.get("over_odds")),
        "under_odds": _finite(rec.get("under_odds")),
        "div_game": _finite(rec.get("div_game")),
        "roof": _none_if_nan(rec.get("roof")),
        "temp": _finite(rec.get("temp")),
        "wind": _finite(rec.get("wind")),
        "location": _none_if_nan(rec.get("location")),
        "home_qb_id": _qb_id(rec.get("home_qb_id")),
        "away_qb_id": _qb_id(rec.get("away_qb_id")),
        "home_qb_name": _none_if_nan(rec.get("home_qb_name")),
        "away_qb_name": _none_if_nan(rec.get("away_qb_name")),
        "indoor": None,
        "neutral_site": None,
    }


def _history_record(stats, points_for, points_against):
    pf = float(points_for)
    pa = float(points_against)
    if pf > pa:
        win = 1.0
    elif pf < pa:
        win = 0.0
    else:
        win = 0.5
    off_epa = _stat(stats, "off_epa_per_play", 0.0)
    def_epa = _stat(stats, "def_epa_per_play", 0.0)
    early_off = _stat(stats, "early_down_off_epa", None)
    early_def = _stat(stats, "early_down_def_epa", None)
    early_net = None if early_off is None or early_def is None else early_off - early_def
    plays = _stat(stats, "plays", None)
    return {
        "off_epa": off_epa,
        "def_epa": def_epa,
        "net_epa": off_epa - def_epa,
        "early_net": early_net,
        "early_off": early_off,
        "success": _stat(stats, "off_success_rate", None),
        "st": _stat(stats, "st_epa", None),
        "plays": plays,
        "pass_rate": _stat(stats, "pass_rate", None),
        "rz": _stat(stats, "off_rz_td_rate", None),
        "explosive": _stat(stats, "off_explosive_rate", None),
        "pf": pf,
        "pa": pa,
        "win": win,
        "fum_lost": _stat(stats, "fumbles_lost", 0.0) or 0.0,
        "fum_rec": _stat(stats, "fumbles_recovered", 0.0) or 0.0,
    }


def _stat(stats, key, default):
    if not stats:
        return default
    return _finite(stats.get(key), default)


def _accumulate_league(sums, counts, rec):
    mapping = {
        "early_off": rec["early_off"],
        "early_net": rec["early_net"],
        "success": rec["success"],
        "net_epa": rec["net_epa"],
        "plays": rec["plays"],
        "pass_rate": rec["pass_rate"],
        "rz": rec["rz"],
        "explosive": rec["explosive"],
        "st": rec["st"],
    }
    for key, value in mapping.items():
        if value is None or not math.isfinite(float(value)):
            continue
        sums[key] += float(value)
        counts[key] += 1.0


def _srs_row(game, home_stats, away_stats):
    neutral = _is_neutral_location(game.get("location"), game.get("neutral_site"))
    return {
        "home": game["home_team"],
        "away": game["away_team"],
        "season": game["season"],
        "week": game["week"],
        "abs_week": _week_index(game["season"], game["week"]),
        "neutral": neutral,
        "game_id": game["game_id"],
        "home_epa": _stat(home_stats, "off_epa_per_play", 0.0) or 0.0,
        "away_epa": _stat(away_stats, "off_epa_per_play", 0.0) or 0.0,
        "home_pass": _stat(home_stats, "off_pass_epa", 0.0) or 0.0,
        "away_pass": _stat(away_stats, "off_pass_epa", 0.0) or 0.0,
        "home_rush": _stat(home_stats, "off_rush_epa", 0.0) or 0.0,
        "away_rush": _stat(away_stats, "off_rush_epa", 0.0) or 0.0,
        "home_pts": float(game["home_score"]),
        "away_pts": float(game["away_score"]),
    }


def _is_indoor(game, home, neutral):
    if game.get("indoor") is True:
        return True
    if game.get("indoor") is False:
        return False
    roof = game.get("roof")
    if roof is not None:
        roof_key = str(roof).strip().lower()
        if roof_key in _INDOOR_ROOFS:
            return True
        if roof_key in _OUTDOOR_ROOFS:
            return False
    if neutral:
        return False
    stadium = NFL_STADIUMS.get(home)
    return bool(stadium and stadium.roof_type == "dome")


def _weather_features(game, home, neutral, combined_pass_rate):
    indoor = _is_indoor(game, home, neutral)
    if indoor:
        wind_mph = 0.0
        temp_below = 0.0
    else:
        wind = _finite(game.get("wind"))
        wind_mph = WIND_DEFAULT if wind is None else max(0.0, wind)
        temp = _finite(game.get("temp"))
        temp_below = 0.0 if temp is None else max(0.0, 35.0 - temp)
    wind_over = max(0.0, wind_mph - 12.0)
    return {
        "is_dome": 1.0 if indoor else 0.0,
        "wind_mph": wind_mph,
        "wind_over_12": wind_over,
        "wind_x_pass_rate": wind_over * float(combined_pass_rate),
        "temp_below_35": temp_below,
    }


def _rest_days(value):
    parsed = _finite(value)
    if parsed is None:
        return REST_DEFAULT
    return parsed


def _situational_features(game, home, away, neutral):
    home_rest = _rest_days(game.get("home_rest"))
    away_rest = _rest_days(game.get("away_rest"))
    if neutral:
        travel = 0.0
        west_east = 0.0
        altitude = 0.0
    else:
        travel = haversine_miles(away, home) / 1000.0
        hour = _kickoff_hour(game.get("gametime"))
        west_east = 1.0 if timezone_diff(away, home) >= 2 and hour is not None and hour < 15 else 0.0
        stadium = NFL_STADIUMS.get(home)
        altitude = 1.0 if stadium is not None and stadium.altitude_ft >= ALTITUDE_ADV_FT else 0.0
    div_flag = game.get("div_game")
    if div_flag is None:
        divisional = 1.0 if is_divisional_matchup(home, away) else 0.0
    else:
        divisional = 1.0 if int(div_flag) == 1 else 0.0
    game_type = str(game.get("game_type") or "REG").upper()
    return {
        "rest_diff": _clip(home_rest - away_rest, -7.0, 7.0),
        "home_post_bye": 1.0 if home_rest >= BYE_MIN_REST else 0.0,
        "away_post_bye": 1.0 if away_rest >= BYE_MIN_REST else 0.0,
        "is_short_week": 1.0 if home_rest <= SHORT_WEEK_MAX_REST or away_rest <= SHORT_WEEK_MAX_REST else 0.0,
        "travel_miles_k": float(travel),
        "west_to_east_early": west_east,
        "is_divisional": divisional,
        "is_neutral": 1.0 if neutral else 0.0,
        "is_playoff": 0.0 if game_type == "REG" else 1.0,
        "home_altitude_adv": altitude,
    }


def _override_rows(override, team):
    if isinstance(override, dict):
        if team in override:
            return override[team] or []
        for key, rows in override.items():
            if normalize_nfl_team_abbrev(key) == team:
                return rows or []
        return []
    return []


QB_DIAGNOSTIC_KEYS = (
    "home_assumed_qb_name",
    "away_assumed_qb_name",
    "home_qb_starter_out_fallback",
    "away_qb_starter_out_fallback",
    "home_assumed_starter_injury_status",
    "away_assumed_starter_injury_status",
    "home_qb_source",
    "away_qb_source",
)

_QB_STATUS_NORMALIZE = {
    "o": "Out",
    "out": "Out",
    "d": "Doubtful",
    "doubtful": "Doubtful",
    "q": "Questionable",
    "questionable": "Questionable",
    "ir": "Injured Reserve",
    "injured reserve": "Injured Reserve",
    "injured-reserve": "Injured Reserve",
    "reserve/injured": "Injured Reserve",
    "reserve-injured": "Injured Reserve",
    "pup": "Injured Reserve",
}
_QB_STATUS_SEVERITY = {"Injured Reserve": 4, "Out": 3, "Doubtful": 2, "Questionable": 1}
_NAME_SUFFIXES = {"jr", "sr", "ii", "iii", "iv", "v"}


def _normalize_qb_status(raw):
    if raw is None:
        return None
    return _QB_STATUS_NORMALIZE.get(str(raw).strip().lower())


def _name_tokens(name):
    text = str(name or "").lower().replace(".", " ").replace("'", "").replace("-", " ")
    tokens = [tok for tok in text.replace(",", " ").split() if tok]
    while tokens and tokens[-1] in _NAME_SUFFIXES:
        tokens.pop()
    return tokens


def _qb_names_match(left, right):
    """Case-insensitive QB name match (``P.Mahomes`` == ``Patrick Mahomes``)."""
    a, b = _name_tokens(left), _name_tokens(right)
    if not a or not b:
        return False
    if a == b:
        return True
    sa, sb = " ".join(a), " ".join(b)
    shorter, longer = (sa, sb) if len(sa) <= len(sb) else (sb, sa)
    if len(shorter) >= 5 and " " in shorter and shorter in longer:
        return True
    if len(a) >= 2 and len(b) >= 2 and a[-1] == b[-1] and a[0][0] == b[0][0]:
        return True
    return False


def _matching_qb_injury_status(injuries_override, team, qb_name):
    """Live injury status of ``qb_name`` on ``team`` (most severe match) or ``None``.

    Only QB rows (``is_qb`` truthy or ``position == "QB"``) are considered.
    Returns ``"Out"``, ``"Doubtful"``, ``"Questionable"``, ``"Injured Reserve"``
    or ``None``.
    """
    if injuries_override is None or not qb_name or not team:
        return None
    best = None
    for row in _override_rows(injuries_override, team):
        if not isinstance(row, dict):
            continue
        position = str(row.get("position") or "").strip().upper()
        if not (row.get("is_qb") or position in _QB_POSITIONS):
            continue
        name = row.get("player_name") or row.get("player") or row.get("name")
        if not _qb_names_match(name, qb_name):
            continue
        status = _normalize_qb_status(row.get("status") or row.get("report_status"))
        if status is None:
            continue
        if best is None or _QB_STATUS_SEVERITY[status] > _QB_STATUS_SEVERITY[best]:
            best = status
    return best


def _meta_diagnostics(game, elo_map, features, diag=None):
    home = game["home_team"]
    away = game["away_team"]
    elo_diff = features["qb_adj_elo_diff"]
    out = {
        "elo_expected_margin": elo_diff / ELO_MARGIN_DIVISOR,
        "elo_win_prob": _elo_win_prob(elo_diff),
        "home_elo": float(elo_map.get(home, ELO_INIT)),
        "away_elo": float(elo_map.get(away, ELO_INIT)),
        "home_qb_name": game.get("home_qb_name"),
        "away_qb_name": game.get("away_qb_name"),
    }
    if diag:
        for key in QB_DIAGNOSTIC_KEYS:
            if key in diag:
                out[key] = diag[key]
    return out


def _meta_row(game, elo_map, features, diag):
    home_score = int(game["home_score"])
    away_score = int(game["away_score"])
    margin = home_score - away_score
    diagnostics = _meta_diagnostics(game, elo_map, features)
    diag["y_win"] = float("nan") if margin == 0 else (1.0 if margin > 0 else 0.0)
    diag["y_margin"] = float(margin)
    diag["y_total"] = float(home_score + away_score)
    return {
        "game_id": game["game_id"],
        "season": game["season"],
        "week": game["week"],
        "gameday": game.get("gameday"),
        "game_type": game.get("game_type"),
        "home_team": game["home_team"],
        "away_team": game["away_team"],
        "home_score": home_score,
        "away_score": away_score,
        "result": margin,
        "total": home_score + away_score,
        "is_tie": 1 if margin == 0 else 0,
        "spread_line": game.get("spread_line"),
        "home_spread_odds": game.get("home_spread_odds"),
        "away_spread_odds": game.get("away_spread_odds"),
        "total_line": game.get("total_line"),
        "over_odds": game.get("over_odds"),
        "under_odds": game.get("under_odds"),
        "home_moneyline": game.get("home_moneyline"),
        "away_moneyline": game.get("away_moneyline"),
        "elo_expected_margin": diagnostics["elo_expected_margin"],
        "elo_win_prob": diagnostics["elo_win_prob"],
        "home_elo": diagnostics["home_elo"],
        "away_elo": diagnostics["away_elo"],
        "home_qb_name": game.get("home_qb_name"),
        "away_qb_name": game.get("away_qb_name"),
    }


def _pack_frames(feature_rows, y_win, y_margin, y_total, meta_rows):
    if not feature_rows:
        X = pd.DataFrame(columns=NFL_ALL_FEATURES, dtype=float)
        meta = pd.DataFrame(columns=META_COLUMNS)
    else:
        X = pd.DataFrame(feature_rows, columns=NFL_ALL_FEATURES, dtype=float)
        meta = pd.DataFrame(meta_rows, columns=META_COLUMNS)
    return (
        X,
        pd.Series(y_win, name="y_win", dtype=float),
        pd.Series(y_margin, name="y_margin", dtype=float),
        pd.Series(y_total, name="y_total", dtype=float),
        meta,
    )


def _resolve_db_path(db_path):
    path = db_path or config.NFL_DATABASE_PATH
    if path == ":memory:":
        raise ValueError("NFL feature store reads a file path; :memory: is not supported")
    path = os.path.abspath(path)
    if not os.path.exists(path):
        raise FileNotFoundError(path)
    return path


def _load_tables(db_path):
    """Read NFL tables without opening a writable connection."""
    conn = sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)
    conn.execute("PRAGMA query_only=ON")
    try:
        games = pd.read_sql_query("SELECT * FROM nfl_games", conn)
        stats = pd.read_sql_query("SELECT * FROM nfl_team_week_stats", conn)
        qbs = pd.read_sql_query("SELECT * FROM nfl_qb_week_stats", conn)
        injuries = pd.read_sql_query(
            "SELECT season, week, team, player_id, player_name, position, report_status FROM nfl_injuries",
            conn,
        )
    finally:
        conn.close()
    return games, stats, qbs, injuries


def build_nfl_training_dataset(
    db_path=None,
    start_season=2020,
    end_season=None,
    min_prior_games=0,
    include_playoffs=True,
):
    """Return ``(X_df, y_win, y_margin, y_total, meta_df)`` for completed games.

    ``X_df`` contains the deduplicated spread, total, and market-residual
    features. ``y_win`` is NaN on ties (``meta_df['is_tie'] == 1``) so a winner
    model can drop them; margin and total targets keep every completed game.
    Seasons before ``start_season`` still update ratings.
    """
    path = _resolve_db_path(db_path)
    engine = NFLFeatureEngine()
    engine.db_path = path
    engine._ingest(_load_tables(path))
    return engine._replay(
        emit=True,
        start_season=start_season,
        end_season=end_season,
        min_prior_games=min_prior_games,
        include_playoffs=include_playoffs,
    )
