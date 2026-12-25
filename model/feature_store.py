"""
Unified Point-in-Time Feature Store for NBA Betting Predictions.

All historical features for a game on date `d` are computed strictly from games
with `game_date < d` (batch-updated by date), eliminating look-ahead leakage and
guaranteeing train/serve parity between training, backtesting, and live inference.
"""
from collections import defaultdict
from datetime import datetime, timedelta
import math
import os
import sys
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import PROP_TO_STAT
from model.database import get_connection
from model.utils import is_valid_minutes, normalize_player_name, parse_minutes, team_to_abbrev

# League-wide defaults for early-season Bayesian shrinkage
_LEAGUE_PLAYER_PRIORS = {
    "pts": 10.5,
    "reb": 4.0,
    "ast": 2.4,
    "fg3m": 1.2,
    "min": 22.0,
}
_LEAGUE_TEAM_STAT_DEFAULTS = {
    "pts": 114.0,
    "reb": 44.0,
    "ast": 26.5,
    "fg3m": 13.5,
    "tov": 14.0,
    "stl": 7.8,
    "blk": 5.0,
}


def _compute_streak(wins, cap=8):
    streak = 0
    for w in reversed(wins):
        if streak == 0:
            streak = 1 if w else -1
        elif (streak > 0 and w == 1) or (streak < 0 and w == 0):
            streak += 1 if w else -1
        else:
            break
    return float(max(-cap, min(cap, streak)))


def _ewma_from_list(vals, alpha):
    """Causal EWMA over chronological list vals[0..n-1] (newest element gets highest weight)."""
    if not vals:
        return 0.0
    v = float(vals[0])
    one_minus = 1.0 - alpha
    for x in vals[1:]:
        v = alpha * float(x) + one_minus * v
    return v


def _linear_slope(vals):
    """Closed-form OLS slope of vals vs [0, 1, ..., n-1]."""
    n = len(vals)
    if n < 2:
        return 0.0
    arr = np.asarray(vals, dtype=float)
    x = np.arange(n, dtype=float)
    dx = x - (n - 1) * 0.5
    denom = float(np.dot(dx, dx))
    return float(np.dot(dx, arr - arr.mean()) / denom) if denom > 0 else 0.0


def _pythagorean_win_pct(pf, pa, exp=13.91):
    pf = max(float(pf), 1.0)
    pa = max(float(pa), 1.0)
    # Use log-space ratio to avoid overflow
    diff = exp * (math.log(pf) - math.log(pa))
    diff = max(-20.0, min(20.0, diff))
    return 1.0 / (1.0 + math.exp(-diff))


def _solve_ridge_srs(games_history, ridge_lambda=8.0, as_of_dt=None, half_life_days=55.0):
    """
    Solve point-in-time Ridge-regularized Simple Rating System (Net, Off, Def SRS)
    strictly from completed prior games: list of (home, away, home_score, away_score)
    or (home, away, home_score, away_score, gdt) with exponential time decay.
    Returns: (net_srs_dict, off_srs_dict, def_srs_dict, hca_pts)
    """
    ln2 = math.log(2.0)
    weighted_games = []
    for item in games_history:
        if len(item) >= 5:
            h, a, hs, as_, gdt = item[0], item[1], item[2], item[3], item[4]
        else:
            h, a, hs, as_ = item[0], item[1], item[2], item[3]
            gdt = None

        if as_of_dt is not None and gdt is not None:
            raw_days = (as_of_dt - gdt).days
            if raw_days > 365:
                continue
            days_ago = max(0.0, float(raw_days))
            w = math.exp(-ln2 * days_ago / float(half_life_days)) if half_life_days > 0 else 1.0
        else:
            w = 1.0

        weighted_games.append((h, a, hs, as_, w))

    if len(weighted_games) < 15:
        return {}, {}, {}, 2.0

    teams = sorted({t for h, a, _, _, _ in weighted_games for t in (h, a)})
    n_t = len(teams)
    idx = {t: i for i, t in enumerate(teams)}

    # 1. Net SRS: r_h - r_a + hca = hs - as (exponentially time-weighted)
    A = np.zeros((n_t + 1, n_t + 1), dtype=float)
    b = np.zeros(n_t + 1, dtype=float)
    for h, a, hs, as_, w in weighted_games:
        ih, ia = idx[h], idx[a]
        m = hs - as_
        A[ih, ih] += w
        A[ia, ia] += w
        A[ih, ia] -= w
        A[ia, ih] -= w
        A[ih, n_t] += w
        A[n_t, ih] += w
        A[ia, n_t] -= w
        A[n_t, ia] -= w
        A[n_t, n_t] += w
        b[ih] += w * m
        b[ia] -= w * m
        b[n_t] += w * m

    for i in range(n_t):
        A[i, i] += ridge_lambda
    A[n_t, n_t] += 1.0  # light prior on HCA

    try:
        sol = np.linalg.solve(A, b)
        net_raw = sol[:n_t] - sol[:n_t].mean()
        hca_pts = float(np.clip(sol[n_t], -2.0, 6.0))
        net_srs = {t: float(net_raw[i]) for i, t in enumerate(teams)}
    except np.linalg.LinAlgError:
        net_srs = {t: 0.0 for t in teams}
        hca_pts = 2.0

    # 2. Off / Def SRS: off_h - def_a + mu + hca_off = hs; off_a - def_h + mu = as
    dim = 2 * n_t + 2
    B = np.zeros((dim, dim), dtype=float)
    c = np.zeros(dim, dtype=float)
    mu_i, h_i = 2 * n_t, 2 * n_t + 1

    for h, a, hs, as_, w in weighted_games:
        ih, ia = idx[h], idx[a]
        for row_idx, signs, target in (
            ((ih, n_t + ia, mu_i, h_i), (1.0, -1.0, 1.0, 1.0), hs),
            ((ia, n_t + ih, mu_i, h_i), (1.0, -1.0, 1.0, -1.0), as_),
        ):
            for p_k, s_k in zip(row_idx, signs):
                ws_k = w * s_k
                c[p_k] += ws_k * target
                for p_j, s_j in zip(row_idx, signs):
                    B[p_k, p_j] += ws_k * s_j

    od_lambda = ridge_lambda * 1.25
    for i in range(2 * n_t):
        B[i, i] += od_lambda
    B[mu_i, mu_i] += 0.01
    B[h_i, h_i] += 1.0

    try:
        od_sol = np.linalg.solve(B, c)
        off_raw = od_sol[:n_t] - od_sol[:n_t].mean()
        def_raw = od_sol[n_t:2 * n_t] - od_sol[n_t:2 * n_t].mean()
        off_srs = {t: float(off_raw[i]) for i, t in enumerate(teams)}
        def_srs = {t: float(def_raw[i]) for i, t in enumerate(teams)}
    except np.linalg.LinAlgError:
        off_srs = {t: 0.0 for t in teams}
        def_srs = {t: 0.0 for t in teams}

    return net_srs, off_srs, def_srs, hca_pts


# ============================================================
# Clean Data Loaders (In-Memory Deduplication & DNP Filtering)
# ============================================================

def load_clean_game_results(conn=None, days=None, anchor_to_max_date=True, max_date=None):
    """
    Load deduplicated, chronologically sorted (ASC) game_results from SQLite.
    - Deduplicates on (game_date, home_team, away_team), preferring rows with season populated.
    - Anchors `days` lookback to MAX(game_date) in cache when anchor_to_max_date=True.
    - Optional `max_date` (exclusive or inclusive via caller) filters games strictly <= max_date.
    """
    owns = conn is None
    if owns:
        conn = get_connection()
    try:
        df = pd.read_sql_query("SELECT * FROM game_results", conn)
    finally:
        if owns:
            conn.close()

    if df.empty:
        return df

    df = df.copy()
    df["game_date"] = df["game_date"].astype(str).str[:10]
    df["home_team"] = df["home_team"].map(team_to_abbrev)
    df["away_team"] = df["away_team"].map(team_to_abbrev)
    df["home_score"] = pd.to_numeric(df["home_score"], errors="coerce")
    df["away_score"] = pd.to_numeric(df["away_score"], errors="coerce")
    df = df.dropna(subset=["game_date", "home_team", "away_team", "home_score", "away_score"])
    df = df[df["home_score"] != df["away_score"]]  # exclude ties / incomplete games

    # Prefer rows with populated season metadata during deduplication
    if "season" in df.columns:
        df = df.sort_values(["game_date", "season"], ascending=[True, False], na_position="last")
    else:
        df = df.sort_values("game_date", ascending=True)

    df = df.drop_duplicates(subset=["game_date", "home_team", "away_team"], keep="first")

    if max_date is not None:
        max_date_str = str(max_date)[:10]
        df = df[df["game_date"] <= max_date_str]

    if days is not None and not df.empty:
        anchor = pd.to_datetime(df["game_date"].max()) if anchor_to_max_date else pd.Timestamp.now()
        cutoff = (anchor - timedelta(days=int(days))).strftime("%Y-%m-%d")
        df = df[df["game_date"] >= cutoff]

    df["game_id"] = df["game_id"].astype(str)
    df = df.sort_values(["game_date", "game_id"]).reset_index(drop=True)
    return df


def load_clean_player_box_scores(
    conn=None, games_df=None, days=None, anchor_to_max_date=True, max_date=None
):
    """
    Load clean played player_game_stats from SQLite (strictly min > 0, no '00' DNPs),
    deduplicated on (game_date, player_name) and aligned to `games_df` via (game_date, team)
    for 100% opponent/home/score context alignment.
    """
    owns = conn is None
    if owns:
        conn = get_connection()
    try:
        df = pd.read_sql_query("SELECT * FROM player_game_stats", conn)
        if games_df is None:
            games_df = load_clean_game_results(conn=conn)
    finally:
        if owns:
            conn.close()

    if df.empty:
        return df

    df = df.copy()
    df["game_date"] = df["game_date"].astype(str).str[:10]
    df["team"] = df["team"].map(team_to_abbrev)
    df["min_num"] = df["min"].map(parse_minutes)
    df = df[df["min"].map(is_valid_minutes) & (df["min_num"] > 0.0)].copy()

    for col in ("pts", "reb", "ast", "fg3m", "blk", "stl", "tov"):
        if col in df.columns:
            df[col] = pd.to_numeric(df[col], errors="coerce").fillna(0.0)
        else:
            df[col] = 0.0

    # Deduplicate (game_date, player_name) keeping highest minutes in case of mixed API sources
    df = df.sort_values(["game_date", "min_num"], ascending=[True, False])
    df = df.drop_duplicates(subset=["game_date", "player_name"], keep="first")

    if max_date is not None:
        max_date_str = str(max_date)[:10]
        df = df[df["game_date"] <= max_date_str]

    if days is not None and not df.empty:
        anchor = pd.to_datetime(df["game_date"].max()) if anchor_to_max_date else pd.Timestamp.now()
        cutoff = (anchor - timedelta(days=int(days))).strftime("%Y-%m-%d")
        df = df[df["game_date"] >= cutoff]

    # Attach exact game context via (game_date, team) instead of mismatched game_id formats
    if games_df is not None and not games_df.empty:
        home_ctx = games_df[["game_date", "home_team", "away_team", "home_score", "away_score"]].rename(
            columns={
                "home_team": "team",
                "away_team": "opponent_team",
                "home_score": "team_score",
                "away_score": "opp_score",
            }
        )
        home_ctx["is_home"] = 1.0
        away_ctx = games_df[["game_date", "away_team", "home_team", "away_score", "home_score"]].rename(
            columns={
                "away_team": "team",
                "home_team": "opponent_team",
                "away_score": "team_score",
                "home_score": "opp_score",
            }
        )
        away_ctx["is_home"] = 0.0
        ctx = pd.concat([home_ctx, away_ctx], ignore_index=True).drop_duplicates(
            subset=["game_date", "team"], keep="first"
        )
        drop_cols = [c for c in ("opponent_team", "is_home", "team_score", "opp_score") if c in df.columns]
        if drop_cols:
            df = df.drop(columns=drop_cols)
        df = df.merge(ctx, on=["game_date", "team"], how="left")
        df["game_margin"] = df["team_score"] - df["opp_score"]

    df = df.sort_values(["game_date", "team", "player_name"]).reset_index(drop=True)
    return df


# ============================================================
# Point-in-Time Team Engine (Date-Batch Causal Updates)
# ============================================================

def _aggregate_team_box_scores(box_scores_df):
    """
    Pre-aggregate played box scores per (game_date, team) to produce exact
    team box totals and top-5 minutes player sets for rotation continuity.
    """
    if box_scores_df is None or box_scores_df.empty:
        return {}

    agg = {}
    for (gdate, team), grp in box_scores_df.groupby(["game_date", "team"], sort=False):
        top5 = frozenset(grp.nlargest(5, "min_num")["player_name"].tolist())
        total_min = float(grp["min_num"].sum())
        top5_min = float(grp.nlargest(5, "min_num")["min_num"].sum())
        agg[(gdate, team)] = {
            "pts": float(grp["pts"].sum()),
            "reb": float(grp["reb"].sum()),
            "ast": float(grp["ast"].sum()),
            "tov": float(grp["tov"].sum()),
            "fg3m": float(grp["fg3m"].sum()),
            "stl": float(grp["stl"].sum()),
            "blk": float(grp["blk"].sum()),
            "active_players": float(len(grp)),
            "top5_min_share": top5_min / max(total_min, 1.0),
            "top5_set": top5,
        }
    return agg


class PointInTimeTeamEngine:
    """
    Chronological team state tracker updated strictly by date batches.
    At any query date `d`, state reflects ONLY completed games with `game_date < d`.
    """

    def __init__(
        self,
        elo_k=20.0,
        elo_hca=65.0,
        ridge_lambda=8.0,
        srs_half_life=55.0,
        elo_season_retain=0.70,
    ):
        self.elo_k = float(elo_k)
        self.elo_hca = float(elo_hca)
        self.ridge_lambda = float(ridge_lambda)
        self.srs_half_life = float(srs_half_life)
        self.elo_season_retain = float(elo_season_retain)
        self.last_recorded_dt = None
        self._reverted_after_last_record = False
        self.season_team_games = defaultdict(int)
        self.elo = defaultdict(lambda: 1500.0)
        self.elo_history = defaultdict(list)  # list of elo values before each game
        self.team_games = defaultdict(list)   # list of dicts strictly prior to current date
        self.h2h_margins = defaultdict(list)  # (t1, t2) -> list of (t1_score - t2_score)
        self.completed_games = []             # (home, away, hs, as, gdt) for Ridge SRS
        self.net_srs = {}
        self.off_srs = {}
        self.def_srs = {}
        self.srs_hca = 2.0
        self.league_avgs = dict(_LEAGUE_TEAM_STAT_DEFAULTS)
        self._league_totals = defaultdict(float)
        self._league_team_games = 0
        self._league_box_team_games = 0

    def _maybe_apply_offseason_reversion(self, target_dt):
        """Regress Elo ratings toward 1500 and reset seasonal counters after offseason gaps."""
        if (
            self.last_recorded_dt is not None
            and target_dt is not None
            and not self._reverted_after_last_record
            and (target_dt - self.last_recorded_dt).days > 45
        ):
            for t in list(self.elo.keys()):
                self.elo[t] = (
                    self.elo_season_retain * self.elo[t]
                    + (1.0 - self.elo_season_retain) * 1500.0
                )
            self.season_team_games.clear()
            self.h2h_margins.clear()
            self._reverted_after_last_record = True

    def refresh_date_level_ratings(self, as_of_dt=None):
        """Recompute exponentially decayed Ridge SRS and league averages once per unique game date."""
        if as_of_dt is not None:
            self._maybe_apply_offseason_reversion(as_of_dt)
        self.net_srs, self.off_srs, self.def_srs, self.srs_hca = _solve_ridge_srs(
            self.completed_games,
            ridge_lambda=self.ridge_lambda,
            as_of_dt=as_of_dt,
            half_life_days=self.srs_half_life,
        )
        if self._league_team_games > 0:
            for k in _LEAGUE_TEAM_STAT_DEFAULTS:
                # Box-score stats exist only for games with box scores; dividing by every game understates them.
                n_games = self._league_team_games if k == "pts" else self._league_box_team_games
                val = self._league_totals.get(k, 0.0) / max(n_games, 1)
                if val > 0:
                    self.league_avgs[k] = val

    def _elo_win_prob(self, home, away):
        diff = (self.elo[home] + self.elo_hca) - self.elo[away]
        return 1.0 / (1.0 + 10.0 ** (-diff / 400.0))

    def get_team_snapshot(self, team, target_date_dt, is_home_today=True):
        """Return strictly point-in-time stats dict for one team prior to target_date_dt."""
        hist = self.team_games.get(team, [])
        gp = len(hist)
        elo_cur = float(self.elo[team])
        eh = self.elo_history.get(team, [])
        elo_d5 = elo_cur - float(eh[-5]) if len(eh) >= 5 else (elo_cur - 1500.0)
        elo_d10 = elo_cur - float(eh[-10]) if len(eh) >= 10 else (elo_cur - 1500.0)

        if gp == 0:
            return {
                "gp": 0,
                "elo": elo_cur,
                "elo_delta_5": 0.0,
                "elo_delta_10": 0.0,
                "net_srs": 0.0,
                "off_srs": 0.0,
                "def_srs": 0.0,
                "win_pct": 0.5,
                "pyth_win_pct": 0.5,
                "luck": 0.0,
                "pts_for": self.league_avgs["pts"],
                "pts_against": self.league_avgs["pts"],
                "net_margin": 0.0,
                "margin_std": 12.0,
                "ewma5_net": 0.0,
                "ewma15_net": 0.0,
                "ewma10_pf": self.league_avgs["pts"],
                "ewma10_pa": self.league_avgs["pts"],
                "last_10_wp": 0.5,
                "momentum": 0.0,
                "shrunk_split_margin": 0.0,
                "shrunk_split_wp": 0.5,
                "streak": 0.0,
                "reb_margin_ewma": 0.0,
                "tov_margin_ewma": 0.0,
                "ast_tov_ewma": 1.85,
                "fg3m_margin_ewma": 0.0,
                "stocks_ewma": 12.8,
                "pace_proxy": 2.0 * self.league_avgs["pts"],
                "opp_allowed_pts_ewma": self.league_avgs["pts"],
                "opp_allowed_reb_ewma": self.league_avgs["reb"],
                "opp_allowed_ast_ewma": self.league_avgs["ast"],
                "opp_allowed_fg3m_ewma": self.league_avgs["fg3m"],
                "lineup_continuity": 0.8,
                "top5_min_share": 0.65,
                "rest_days": 3.0,
                "is_b2b": 0.0,
                "is_3in4": 0.0,
                "games_last_7d": 0.0,
                "road_trip_len": 1.0 if not is_home_today else 0.0,
                "home_stand_len": 1.0 if is_home_today else 0.0,
                "season_progress": 0.0,
            }

        wins = [g["won"] for g in hist]
        pfs = [g["pf"] for g in hist]
        pas = [g["pa"] for g in hist]
        margins = [g["margin"] for g in hist]

        wp = sum(wins) / gp
        pf_avg = sum(pfs) / gp
        pa_avg = sum(pas) / gp
        net_avg = pf_avg - pa_avg
        pyth_wp = _pythagorean_win_pct(pf_avg, pa_avg)
        margin_std = float(np.std(margins, ddof=1)) if gp > 1 else 12.0

        ewma5_net = _ewma_from_list(margins, alpha=2.0 / 6.0)
        ewma15_net = _ewma_from_list(margins, alpha=2.0 / 16.0)
        ewma10_pf = _ewma_from_list(pfs, alpha=2.0 / 11.0)
        ewma10_pa = _ewma_from_list(pas, alpha=2.0 / 11.0)
        l10_w = wins[-10:]
        last_10_wp = sum(l10_w) / len(l10_w)

        # Bayesian-shrunk Home / Road split
        split_games = [g for g in hist if g["is_home"] == (1 if is_home_today else 0)]
        k_shrink = 6.0
        if split_games:
            sp_margin = (sum(g["margin"] for g in split_games) + k_shrink * net_avg) / (len(split_games) + k_shrink)
            sp_wp = (sum(g["won"] for g in split_games) + k_shrink * wp) / (len(split_games) + k_shrink)
        else:
            sp_margin = net_avg
            sp_wp = wp

        # Box-score derived team metrics (fallback cleanly if missing)
        box_hist = [g for g in hist if g.get("has_box")]
        if box_hist:
            alpha_box = 2.0 / 13.0
            reb_m = _ewma_from_list([g["reb"] - g["opp_reb"] for g in box_hist], alpha_box)
            tov_m = _ewma_from_list([g["opp_tov"] - g["tov"] for g in box_hist], alpha_box)
            ast_e = _ewma_from_list([g["ast"] for g in box_hist], alpha_box)
            tov_e = _ewma_from_list([g["tov"] for g in box_hist], alpha_box)
            ast_tov = ast_e / max(tov_e, 1.0)
            fg3m_m = _ewma_from_list([g["fg3m"] - g["opp_fg3m"] for g in box_hist], alpha_box)
            stocks_e = _ewma_from_list([g["stl"] + g["blk"] for g in box_hist], alpha_box)
            opp_reb_e = _ewma_from_list([g["opp_reb"] for g in box_hist], alpha_box)
            opp_ast_e = _ewma_from_list([g["opp_ast"] for g in box_hist], alpha_box)
            opp_fg3m_e = _ewma_from_list([g["opp_fg3m"] for g in box_hist], alpha_box)
            top5_share = _ewma_from_list([g["top5_min_share"] for g in box_hist], 2.0 / 7.0)

            # Lineup continuity: overlap between last game's top-5 and prior 5 games' top-5
            if len(box_hist) >= 2:
                last_top5 = box_hist[-1]["top5_set"]
                prev_sets = [g["top5_set"] for g in box_hist[-6:-1]]
                overlaps = [len(last_top5 & ps) / 5.0 for ps in prev_sets if ps]
                lineup_cont = float(np.mean(overlaps)) if overlaps else 0.8
            else:
                lineup_cont = 0.8
        else:
            reb_m = 0.0
            tov_m = 0.0
            ast_tov = 1.85
            fg3m_m = 0.0
            stocks_e = 12.8
            opp_reb_e = self.league_avgs["reb"]
            opp_ast_e = self.league_avgs["ast"]
            opp_fg3m_e = self.league_avgs["fg3m"]
            top5_share = 0.65
            lineup_cont = 0.8

        # Schedule & fatigue relative to target_date_dt
        last_dt = hist[-1]["date_dt"]
        rest_days = float(min(max((target_date_dt - last_dt).days, 1), 7))
        is_b2b = 1.0 if rest_days <= 1.0 else 0.0

        recent_3d = sum(1 for g in hist[-5:] if 0 < (target_date_dt - g["date_dt"]).days <= 3)
        is_3in4 = 1.0 if recent_3d >= 2 else 0.0
        games_7d = float(sum(1 for g in hist[-8:] if 0 < (target_date_dt - g["date_dt"]).days <= 7))

        # Road trip / home stand streak entering today
        consec_road = 0
        consec_home = 0
        for g in reversed(hist):
            if g["is_home"] == 0:
                if consec_home > 0:
                    break
                consec_road += 1
            else:
                if consec_road > 0:
                    break
                consec_home += 1
        road_trip_len = float(consec_road + 1) if not is_home_today else 0.0
        home_stand_len = float(consec_home + 1) if is_home_today else 0.0

        return {
            "gp": gp,
            "elo": elo_cur,
            "elo_delta_5": elo_d5,
            "elo_delta_10": elo_d10,
            "net_srs": float(self.net_srs.get(team, 0.0)),
            "off_srs": float(self.off_srs.get(team, 0.0)),
            "def_srs": float(self.def_srs.get(team, 0.0)),
            "win_pct": wp,
            "pyth_win_pct": pyth_wp,
            "luck": wp - pyth_wp,
            "pts_for": pf_avg,
            "pts_against": pa_avg,
            "net_margin": net_avg,
            "margin_std": margin_std,
            "ewma5_net": ewma5_net,
            "ewma15_net": ewma15_net,
            "ewma10_pf": ewma10_pf,
            "ewma10_pa": ewma10_pa,
            "last_10_wp": last_10_wp,
            "momentum": ewma5_net - net_avg,
            "shrunk_split_margin": sp_margin,
            "shrunk_split_wp": sp_wp,
            "streak": _compute_streak(wins),
            "reb_margin_ewma": reb_m,
            "tov_margin_ewma": tov_m,
            "ast_tov_ewma": ast_tov,
            "fg3m_margin_ewma": fg3m_m,
            "stocks_ewma": stocks_e,
            "pace_proxy": ewma10_pf + ewma10_pa,
            "opp_allowed_pts_ewma": ewma10_pa,
            "opp_allowed_reb_ewma": opp_reb_e,
            "opp_allowed_ast_ewma": opp_ast_e,
            "opp_allowed_fg3m_ewma": opp_fg3m_e,
            "lineup_continuity": lineup_cont,
            "top5_min_share": top5_share,
            "rest_days": rest_days,
            "is_b2b": is_b2b,
            "is_3in4": is_3in4,
            "games_last_7d": games_7d,
            "road_trip_len": road_trip_len,
            "home_stand_len": home_stand_len,
            "season_progress": min(self.season_team_games.get(team, 0) / 82.0, 1.0),
        }

    def build_matchup_features(self, home, away, target_date_dt):
        """Construct the clean, non-redundant point-in-time matchup feature dict."""
        h = self.get_team_snapshot(home, target_date_dt, is_home_today=True)
        a = self.get_team_snapshot(away, target_date_dt, is_home_today=False)

        elo_diff = (h["elo"] + self.elo_hca) - a["elo"]
        elo_wp = 1.0 / (1.0 + 10.0 ** (-elo_diff / 400.0))
        elo_exp_margin = elo_diff / 28.0

        h2h = self.h2h_margins.get((home, away), [])
        h2h_avg = float(np.mean(h2h)) if h2h else 0.0

        return {
            # Elo & Dynamic Power Ratings
            "elo_diff": elo_diff,
            "elo_win_prob": elo_wp,
            "elo_expected_margin": elo_exp_margin,
            "home_elo": h["elo"],
            "away_elo": a["elo"],
            "elo_delta_5_diff": h["elo_delta_5"] - a["elo_delta_5"],
            "elo_delta_10_diff": h["elo_delta_10"] - a["elo_delta_10"],
            # Opponent-Adjusted Ridge SRS
            "net_srs_diff": h["net_srs"] - a["net_srs"],
            "off_srs_diff": h["off_srs"] - a["off_srs"],
            "def_srs_diff": h["def_srs"] - a["def_srs"],
            "home_off_vs_away_def_srs": h["off_srs"] - a["def_srs"],
            "away_off_vs_home_def_srs": a["off_srs"] - h["def_srs"],
            # Scoring, Pythagorean & Multi-Window Efficiency
            "net_margin_diff": h["net_margin"] - a["net_margin"],
            "ewma5_net_diff": h["ewma5_net"] - a["ewma5_net"],
            "ewma15_net_diff": h["ewma15_net"] - a["ewma15_net"],
            "ewma15_momentum_diff": (h["ewma15_net"] - h["net_srs"]) - (a["ewma15_net"] - a["net_srs"]),
            "pyth_wp_diff": h["pyth_win_pct"] - a["pyth_win_pct"],
            "win_pct_diff": h["win_pct"] - a["win_pct"],
            "luck_diff": h["luck"] - a["luck"],
            "last_10_wp_diff": h["last_10_wp"] - a["last_10_wp"],
            "momentum_diff": h["momentum"] - a["momentum"],
            "streak_diff": h["streak"] - a["streak"],
            "margin_std_diff": h["margin_std"] - a["margin_std"],
            "expected_game_total": 0.5 * (h["ewma10_pf"] + a["ewma10_pa"] + a["ewma10_pf"] + h["ewma10_pa"]),
            "pace_proxy_diff": h["pace_proxy"] - a["pace_proxy"],
            "pace_mismatch": abs(h["pace_proxy"] - a["pace_proxy"]),
            # Shrunk Home/Road Splits
            "split_margin_diff": h["shrunk_split_margin"] - a["shrunk_split_margin"],
            "split_wp_diff": h["shrunk_split_wp"] - a["shrunk_split_wp"],
            # Point-in-Time Team Box-Score Differentials (from player_game_stats < d)
            "reb_margin_diff": h["reb_margin_ewma"] - a["reb_margin_ewma"],
            "tov_margin_diff": h["tov_margin_ewma"] - a["tov_margin_ewma"],
            "ast_tov_diff": h["ast_tov_ewma"] - a["ast_tov_ewma"],
            "fg3m_margin_diff": h["fg3m_margin_ewma"] - a["fg3m_margin_ewma"],
            "stocks_diff": h["stocks_ewma"] - a["stocks_ewma"],
            "lineup_continuity_diff": h["lineup_continuity"] - a["lineup_continuity"],
            "top5_min_share_diff": h["top5_min_share"] - a["top5_min_share"],
            # Schedule, Rest & Fatigue
            "rest_diff": h["rest_days"] - a["rest_days"],
            "home_rest_days": h["rest_days"],
            "away_rest_days": a["rest_days"],
            "b2b_advantage": a["is_b2b"] - h["is_b2b"],
            "home_b2b": h["is_b2b"],
            "away_b2b": a["is_b2b"],
            "three_in_four_diff": a["is_3in4"] - h["is_3in4"],
            "games_7d_diff": a["games_last_7d"] - h["games_last_7d"],
            "away_road_trip_len": a["road_trip_len"],
            "home_stand_len": h["home_stand_len"],
            "home_altitude_adv": 1.0 if home in ("DEN", "UTA") else 0.0,
            "away_altitude_fatigue": 1.0 if (home in ("DEN", "UTA") and a["is_b2b"] > 0.5) else 0.0,
            # Context
            "h2h_margin_avg": h2h_avg,
            "season_progress": 0.5 * (h["season_progress"] + a["season_progress"]),
        }

    def record_date_games(self, date_games, team_box_agg):
        """Record all games from a single date AFTER features for that date have been extracted."""
        if not date_games:
            return
        latest_gdt = self.last_recorded_dt
        for g in date_games:
            home, away = g["home_team"], g["away_team"]
            hs, as_ = float(g["home_score"]), float(g["away_score"])
            gdate = g["game_date"]
            gdt = pd.to_datetime(gdate)
            self._maybe_apply_offseason_reversion(gdt)
            margin = hs - as_
            home_won = 1 if margin > 0 else 0

            # Record pre-game Elo in history, then update Elo with MOV multiplier
            h_elo, a_elo = self.elo[home], self.elo[away]
            self.elo_history[home].append(h_elo)
            self.elo_history[away].append(a_elo)

            exp_h = self._elo_win_prob(home, away)
            winner_elo_diff = (h_elo + self.elo_hca - a_elo) if home_won else (a_elo - (h_elo + self.elo_hca))
            mov_mult = ((abs(margin) + 3.0) ** 0.8) / (7.5 + 0.006 * max(winner_elo_diff, -400.0))
            delta = self.elo_k * mov_mult * (home_won - exp_h)
            self.elo[home] = h_elo + delta
            self.elo[away] = a_elo - delta

            # Update H2H, seasonal counts, and completed games list
            self.h2h_margins[(home, away)].append(margin)
            self.h2h_margins[(away, home)].append(-margin)
            self.completed_games.append((home, away, hs, as_, gdt))
            self.season_team_games[home] += 1
            self.season_team_games[away] += 1
            if latest_gdt is None or gdt > latest_gdt:
                latest_gdt = gdt

            hb = team_box_agg.get((gdate, home))
            ab = team_box_agg.get((gdate, away))
            has_box = hb is not None and ab is not None

            for team, opp, pf, pa, is_h, won, tb, ob in (
                (home, away, hs, as_, 1, home_won, hb, ab),
                (away, home, as_, hs, 0, 1 - home_won, ab, hb),
            ):
                rec = {
                    "game_date": gdate,
                    "date_dt": gdt,
                    "opp": opp,
                    "pf": pf,
                    "pa": pa,
                    "margin": pf - pa,
                    "is_home": is_h,
                    "won": won,
                    "has_box": has_box,
                }
                self._league_totals["pts"] += pf
                self._league_team_games += 1
                if has_box:
                    rec.update({
                        "reb": tb["reb"],
                        "ast": tb["ast"],
                        "tov": tb["tov"],
                        "fg3m": tb["fg3m"],
                        "stl": tb["stl"],
                        "blk": tb["blk"],
                        "opp_reb": ob["reb"],
                        "opp_ast": ob["ast"],
                        "opp_tov": ob["tov"],
                        "opp_fg3m": ob["fg3m"],
                        "top5_min_share": tb["top5_min_share"],
                        "top5_set": tb["top5_set"],
                    })
                    self._league_box_team_games += 1
                    for k in ("reb", "ast", "tov", "fg3m", "stl", "blk"):
                        self._league_totals[k] += tb[k]
                self.team_games[team].append(rec)

        self.last_recorded_dt = latest_gdt
        self._reverted_after_last_record = False
        if self.last_recorded_dt is not None and self.completed_games:
            self.completed_games = [
                rec for rec in self.completed_games
                if (self.last_recorded_dt - rec[4]).days <= 380
            ]


def build_team_training_dataset(
    games_df,
    box_scores_df=None,
    min_team_games=5,
    elo_k=20.0,
    elo_hca=65.0,
    ridge_lambda=8.0,
):
    """
    Build strictly chronological, leak-free team matchup dataset.
    Returns: (X_df, y_winner, y_margin, meta_df)
    """
    ordered = games_df.sort_values(["game_date", "game_id"]).reset_index(drop=True)
    team_box_agg = _aggregate_team_box_scores(box_scores_df)
    engine = PointInTimeTeamEngine(elo_k=elo_k, elo_hca=elo_hca, ridge_lambda=ridge_lambda)

    X_rows, y_w, y_m, meta_rows = [], [], [], []

    for gdate, grp in ordered.groupby("game_date", sort=True):
        gdt = pd.to_datetime(gdate)
        engine.refresh_date_level_ratings(as_of_dt=gdt)
        date_games = grp.to_dict("records")

        for g in date_games:
            ht, at = g["home_team"], g["away_team"]
            if len(engine.team_games[ht]) >= min_team_games and len(engine.team_games[at]) >= min_team_games:
                feats = engine.build_matchup_features(ht, at, gdt)
                hs, as_ = float(g["home_score"]), float(g["away_score"])
                X_rows.append(feats)
                y_w.append(1 if hs > as_ else 0)
                y_m.append(hs - as_)
                meta_rows.append({
                    "game_id": g["game_id"],
                    "game_date": gdate,
                    "home_team": ht,
                    "away_team": at,
                    "home_score": hs,
                    "away_score": as_,
                })

        # Strictly update state AFTER all games on `gdate` have had features extracted
        engine.record_date_games(date_games, team_box_agg)

    if not X_rows:
        return None, None, None, None

    return (
        pd.DataFrame(X_rows),
        np.asarray(y_w, dtype=int),
        np.asarray(y_m, dtype=float),
        pd.DataFrame(meta_rows),
    )


# ============================================================
# Point-in-Time Player Prop Engine (Date-Batch Causal Updates)
# ============================================================

def _nba_season_year(dt):
    """Return NBA season start year (e.g. Oct 2026 - Jun 2027 -> 2026)."""
    return dt.year if dt.month >= 10 else dt.year - 1


def _build_player_feature_row(
    prior_games,
    stat_col,
    team_snap,
    opp_snap,
    league_avgs,
    is_home,
    target_date_dt,
    elo_expected_margin,
):
    """
    Build strictly point-in-time feature vector for a player-game from prior_games (< target_date).
    Used identically by historical training, backtesting, and live inference.
    """
    n_all = len(prior_games)
    stats = np.array([g[stat_col] for g in prior_games], dtype=float)
    mins = np.array([g["min_num"] for g in prior_games], dtype=float)

    # Season-scoped baselines so prior-season games don't drown out current-season form
    curr_sy = _nba_season_year(target_date_dt)
    curr_games = [g for g in prior_games if _nba_season_year(g["date_dt"]) == curr_sy]
    prev_games = [g for g in prior_games if _nba_season_year(g["date_dt"]) < curr_sy]
    n_curr = len(curr_games)
    n = n_curr if n_curr > 0 else n_all

    prior_mean = _LEAGUE_PLAYER_PRIORS.get(stat_col, 5.0)
    prior_min = _LEAGUE_PLAYER_PRIORS.get("min", 22.0)
    prev_avg = float(np.mean([g[stat_col] for g in prev_games])) if prev_games else prior_mean
    prev_min = float(np.mean([g["min_num"] for g in prev_games])) if prev_games else prior_min
    if len(prev_games) >= 2:
        prev_var = float(np.var([g[stat_col] for g in prev_games], ddof=1))
    else:
        prev_var = max((prev_avg * 0.55) ** 2, prev_avg, 1.0)

    if n_curr > 0:
        c_stats = np.array([g[stat_col] for g in curr_games], dtype=float)
        c_mins = np.array([g["min_num"] for g in curr_games], dtype=float)
        curr_avg = float(c_stats.mean())
        curr_min = float(c_mins.mean())
        # Empirical-Bayes shrinkage protects n_curr=1..3 without letting old seasons drown n_curr=20
        season_avg = float((n_curr * curr_avg + 3.0 * prev_avg) / (n_curr + 3.0))
        season_median = float(np.median(c_stats))
        if n_curr >= 2:
            curr_var = float(c_stats.var(ddof=1))
            blended_var = (n_curr * curr_var + 6.0 * prev_var) / (n_curr + 6.0)
        else:
            blended_var = prev_var
        season_std = float(np.sqrt(max(blended_var, 0.25)))
        season_min = float((n_curr * curr_min + 3.0 * prev_min) / (n_curr + 3.0))
        shrunk_avg = float((n_curr * curr_avg + 5.0 * prev_avg) / (n_curr + 5.0))
        per_min_season = (
            float(c_stats.sum() / max(c_mins.sum(), 1.0))
            if n_curr >= 3
            else float(stats.sum() / max(mins.sum(), 1.0))
        )
    else:
        raw_avg = float(stats.mean())
        raw_min = float(mins.mean())
        season_avg = float((n_all * raw_avg + 3.0 * prior_mean) / (n_all + 3.0))
        season_median = float(np.median(stats))
        if n_all >= 2:
            curr_var = float(stats.var(ddof=1))
            blended_var = (n_all * curr_var + 6.0 * prev_var) / (n_all + 6.0)
        else:
            blended_var = prev_var
        season_std = float(np.sqrt(max(blended_var, 0.25)))
        season_min = float((n_all * raw_min + 3.0 * prior_min) / (n_all + 3.0))
        shrunk_avg = float((n_all * raw_avg + 5.0 * prior_mean) / (n_all + 5.0))
        per_min_season = float(stats.sum() / max(mins.sum(), 1.0))

    l3 = stats[-3:]
    l5 = stats[-5:]
    l10 = stats[-10:]
    l20 = stats[-20:]

    last_3_avg = float(l3.mean())
    last_5_avg = float(l5.mean())
    last_10_avg = float(l10.mean())
    last_20_avg = float(l20.mean())
    last_5_std = float(l5.std(ddof=1)) if len(l5) > 1 else season_std
    last_10_std = float(l10.std(ddof=1)) if len(l10) > 1 else season_std
    q25, q75 = np.percentile(l10, [25, 75]) if len(l10) >= 4 else (season_avg, season_avg)
    last_10_iqr = float(q75 - q25)

    ewma_fast = _ewma_from_list(stats.tolist(), alpha=0.35)
    ewma_slow = _ewma_from_list(stats.tolist(), alpha=0.15)
    momentum_10 = _linear_slope(l10)
    hit_rate_above_season = float((l10 > season_avg).mean())

    # Minutes & rate decomposition
    m3 = mins[-3:]
    m5 = mins[-5:]
    m10 = mins[-10:]
    min_last_3 = float(m3.mean())
    min_last_5 = float(m5.mean())
    min_last_10 = float(m10.mean())
    min_ewma_fast = _ewma_from_list(mins.tolist(), alpha=0.35)
    min_ewma_slow = _ewma_from_list(mins.tolist(), alpha=0.15)
    min_std_10 = float(m10.std(ddof=1)) if len(m10) > 1 else 3.0
    last_game_min = float(mins[-1])
    min_trend = min_last_3 - min_last_10
    starter_rate_10 = float((m10 >= 26.0).mean())

    # Per-minute rates (ratio of sums avoids small-minute blowups)
    per_min_last_5 = float(l5.sum() / max(m5.sum(), 1.0))
    per_min_last_10 = float(l10.sum() / max(m10.sum(), 1.0))
    per_min_ewma = ewma_slow / max(min_ewma_slow, 1.0)

    rate_x_min_ewma = min_ewma_fast * per_min_ewma
    rate_x_min_season = min_ewma_slow * per_min_season

    # Shrunk home/away split delta
    same_loc = [g[stat_col] for g in prior_games if g["is_home"] == is_home]
    diff_loc = [g[stat_col] for g in prior_games if g["is_home"] != is_home]
    if same_loc and diff_loc:
        raw_split = float(np.mean(same_loc) - np.mean(diff_loc))
        eff_n = min(len(same_loc), len(diff_loc))
        home_split_delta = raw_split * (eff_n / (eff_n + 8.0))
    else:
        home_split_delta = 0.0

    # Player-specific rest / return-from-absence
    last_dt = prior_games[-1]["date_dt"]
    days_since_played = float(min(max((target_date_dt - last_dt).days, 1), 14))
    returning_from_absence = 1.0 if days_since_played >= 6.0 else 0.0

    # Team usage share over player's last 10 games (strictly prior)
    recent_10 = prior_games[-10:]
    team_stat_sum = sum(g.get(f"team_{stat_col}", 0.0) for g in recent_10)
    stat_share_10 = float(l10.sum() / team_stat_sum) if team_stat_sum > 0 else 0.0
    min_share_10 = min_last_10 / 240.0

    # Cross-stat per-minute role profile
    tot_min = max(float(mins.sum()), 1.0)
    pts_pm = sum(g["pts"] for g in prior_games) / tot_min
    reb_pm = sum(g["reb"] for g in prior_games) / tot_min
    ast_pm = sum(g["ast"] for g in prior_games) / tot_min
    fg3m_pm = sum(g["fg3m"] for g in prior_games) / tot_min
    stocks_pm = sum(g["stl"] + g["blk"] for g in prior_games) / tot_min
    tov_pm = sum(g["tov"] for g in prior_games) / tot_min

    # Opponent & game environment context (strictly < target_date)
    opp_allowed_key = f"opp_allowed_{stat_col}_ewma"
    opp_stat_allowed = float(opp_snap.get(opp_allowed_key, league_avgs.get(stat_col, 10.0)))
    lg_avg = max(float(league_avgs.get(stat_col, 10.0)), 1.0)
    opp_stat_rel = opp_stat_allowed / lg_avg

    opp_def_srs = float(opp_snap.get("def_srs", 0.0))
    opp_pts_allowed = float(opp_snap.get("ewma10_pa", league_avgs["pts"]))
    opp_pace = float(opp_snap.get("pace_proxy", 2.0 * league_avgs["pts"]))
    team_off_srs = float(team_snap.get("off_srs", 0.0))
    team_pace = float(team_snap.get("pace_proxy", 2.0 * league_avgs["pts"]))
    exp_total = 0.5 * (
        float(team_snap.get("ewma10_pf", league_avgs["pts"]))
        + opp_pts_allowed
        + float(opp_snap.get("ewma10_pf", league_avgs["pts"]))
        + float(team_snap.get("ewma10_pa", league_avgs["pts"]))
    )

    projected_matchup_stat = rate_x_min_ewma * opp_stat_rel

    return {
        # Expanding & shrunk baselines
        "games_played": float(n),
        "season_avg": season_avg,
        "season_median": season_median,
        "season_std": season_std,
        "shrunk_avg": shrunk_avg,
        "home_split_delta": home_split_delta,
        # Multi-window rolling & fixed EWMA
        "last_3_avg": last_3_avg,
        "last_5_avg": last_5_avg,
        "last_10_avg": last_10_avg,
        "last_20_avg": last_20_avg,
        "last_5_std": last_5_std,
        "last_10_std": last_10_std,
        "last_10_iqr": last_10_iqr,
        "last_5_max": float(l5.max()),
        "last_5_min": float(l5.min()),
        "ewma_fast": ewma_fast,
        "ewma_slow": ewma_slow,
        "recent_vs_season": last_5_avg - season_avg,
        "momentum_10": momentum_10,
        "hit_rate_above_season": hit_rate_above_season,
        # Minutes & per-minute rates
        "season_min": season_min,
        "min_last_3": min_last_3,
        "min_last_5": min_last_5,
        "min_last_10": min_last_10,
        "min_ewma_fast": min_ewma_fast,
        "min_ewma_slow": min_ewma_slow,
        "min_std_10": min_std_10,
        "last_game_min": last_game_min,
        "min_trend": min_trend,
        "starter_rate_10": starter_rate_10,
        "per_min_season": per_min_season,
        "per_min_last_5": per_min_last_5,
        "per_min_last_10": per_min_last_10,
        "per_min_ewma": per_min_ewma,
        "rate_x_min_ewma": rate_x_min_ewma,
        "rate_x_min_season": rate_x_min_season,
        # Fatigue & availability
        "days_since_played": days_since_played,
        "returning_from_absence": returning_from_absence,
        "team_rest_days": float(team_snap.get("rest_days", 2.0)),
        "is_b2b": float(team_snap.get("is_b2b", 0.0)),
        "is_3in4": float(team_snap.get("is_3in4", 0.0)),
        "team_games_last_7d": float(team_snap.get("games_last_7d", 3.0)),
        # Role, usage share & cross-stat archetype
        "stat_share_10": stat_share_10,
        "min_share_10": min_share_10,
        "pts_pm": pts_pm,
        "reb_pm": reb_pm,
        "ast_pm": ast_pm,
        "fg3m_pm": fg3m_pm,
        "stocks_pm": stocks_pm,
        "tov_pm": tov_pm,
        # Opponent & game environment
        "opp_stat_allowed_ewma": opp_stat_allowed,
        "opp_stat_allowed_rel": opp_stat_rel,
        "opp_def_srs": opp_def_srs,
        "opp_pts_allowed_ewma": opp_pts_allowed,
        "opp_pace_proxy": opp_pace,
        "team_off_srs": team_off_srs,
        "team_pace_proxy": team_pace,
        "expected_game_total": exp_total,
        "team_expected_margin": float(elo_expected_margin),
        "abs_expected_margin": abs(float(elo_expected_margin)),
        "projected_matchup_stat": projected_matchup_stat,
        "is_home": float(is_home),
        "season_progress": float(team_snap.get("season_progress", 0.5)),
    }


def build_player_training_datasets(
    games_df,
    box_scores_df,
    prop_types=("Points", "Rebounds", "Assists", "3-Pointers"),
    min_prior_games=5,
    elo_k=20.0,
    elo_hca=65.0,
    ridge_lambda=8.0,
):
    """
    Single chronological date-batch pass building strictly leak-free datasets for:
    - Stage 1 Minutes target (`y_min`)
    - All requested player prop targets (`Points`, `Rebounds`, `Assists`, `3-Pointers`)
    Returns: dict[prop_type -> (X_df, y_stat, y_min, meta_df)]
    """
    ordered_games = games_df.sort_values(["game_date", "game_id"]).reset_index(drop=True)
    team_box_agg = _aggregate_team_box_scores(box_scores_df)
    team_engine = PointInTimeTeamEngine(elo_k=elo_k, elo_hca=elo_hca, ridge_lambda=ridge_lambda)

    games_by_date = {d: g.to_dict("records") for d, g in ordered_games.groupby("game_date", sort=True)}
    box_by_date = {d: g.to_dict("records") for d, g in box_scores_df.groupby("game_date", sort=True)}
    all_dates = sorted(set(games_by_date.keys()) | set(box_by_date.keys()))

    player_history = defaultdict(list)
    prop_cols = [(pt, PROP_TO_STAT[pt]) for pt in prop_types]

    per_prop_X = {pt: [] for pt in prop_types}
    per_prop_y = {pt: [] for pt in prop_types}
    per_prop_ymin = {pt: [] for pt in prop_types}
    per_prop_meta = {pt: [] for pt in prop_types}

    for gdate in all_dates:
        gdt = pd.to_datetime(gdate)
        team_engine.refresh_date_level_ratings(as_of_dt=gdt)

        # Cache team snapshots for teams playing on this date (strictly < gdate)
        day_box = box_by_date.get(gdate, [])
        if day_box:
            snap_cache = {}
            for row in day_box:
                team = row.get("team")
                opp = row.get("opponent_team")
                is_home = row.get("is_home")
                if not team or not opp or pd.isna(opp) or pd.isna(is_home):
                    continue
                is_h_int = int(is_home)
                if (team, is_h_int) not in snap_cache:
                    snap_cache[(team, is_h_int)] = team_engine.get_team_snapshot(team, gdt, is_home_today=bool(is_h_int))
                if (opp, 1 - is_h_int) not in snap_cache:
                    snap_cache[(opp, 1 - is_h_int)] = team_engine.get_team_snapshot(opp, gdt, is_home_today=not bool(is_h_int))

                pname = row["player_name"]
                prior = player_history.get(pname)
                if not prior or len(prior) < min_prior_games:
                    continue

                t_snap = snap_cache[(team, is_h_int)]
                o_snap = snap_cache[(opp, 1 - is_h_int)]

                # Signed expected margin from this player's team perspective
                elo_diff = (t_snap["elo"] - o_snap["elo"]) + (team_engine.elo_hca if is_h_int else -team_engine.elo_hca)
                elo_exp_margin = elo_diff / 28.0
                actual_min = float(row["min_num"])

                for pt, scol in prop_cols:
                    feats = _build_player_feature_row(
                        prior, scol, t_snap, o_snap, team_engine.league_avgs,
                        is_home=is_h_int, target_date_dt=gdt, elo_expected_margin=elo_exp_margin,
                    )
                    per_prop_X[pt].append(feats)
                    per_prop_y[pt].append(float(row[scol]))
                    per_prop_ymin[pt].append(actual_min)
                    per_prop_meta[pt].append({
                        "game_date": gdate,
                        "player_name": pname,
                        "team": team,
                        "opponent_team": opp,
                        "is_home": is_h_int,
                    })

            # Update player histories AFTER extracting all features for `gdate`
            for row in day_box:
                team = row.get("team")
                tb = team_box_agg.get((gdate, team), {})
                is_h = row.get("is_home")
                player_history[row["player_name"]].append({
                    "game_date": gdate,
                    "date_dt": gdt,
                    "team": team,
                    "is_home": int(is_h) if not pd.isna(is_h) else 0,
                    "min_num": float(row["min_num"]),
                    "pts": float(row["pts"]),
                    "reb": float(row["reb"]),
                    "ast": float(row["ast"]),
                    "fg3m": float(row["fg3m"]),
                    "stl": float(row["stl"]),
                    "blk": float(row["blk"]),
                    "tov": float(row["tov"]),
                    "team_pts": float(tb.get("pts", 0.0)),
                    "team_reb": float(tb.get("reb", 0.0)),
                    "team_ast": float(tb.get("ast", 0.0)),
                    "team_fg3m": float(tb.get("fg3m", 0.0)),
                })

        # Update team engine AFTER all games on `gdate`
        day_games = games_by_date.get(gdate, [])
        if day_games:
            team_engine.record_date_games(day_games, team_box_agg)

    out = {}
    for pt in prop_types:
        if per_prop_X[pt]:
            out[pt] = (
                pd.DataFrame(per_prop_X[pt]),
                np.asarray(per_prop_y[pt], dtype=float),
                np.asarray(per_prop_ymin[pt], dtype=float),
                pd.DataFrame(per_prop_meta[pt]),
            )
        else:
            out[pt] = (None, None, None, None)
    return out


# ============================================================
# Live Inference Context (Exact Parity with Training)
# ============================================================

class LiveFeatureContext:
    """
    Pre-computed point-in-time state up to `as_of_date` (strictly `< as_of_date`)
    for fast O(1) live team matchup and player prop feature construction.
    """

    def __init__(self, as_of_date=None, elo_k=20.0, elo_hca=65.0, ridge_lambda=8.0, conn=None):
        self.as_of_date = str(as_of_date)[:10] if as_of_date else datetime.now().strftime("%Y-%m-%d")
        self.as_of_dt = pd.to_datetime(self.as_of_date)

        # Load strictly games BEFORE as_of_date
        prev_day = (self.as_of_dt - timedelta(days=1)).strftime("%Y-%m-%d")
        games_df = load_clean_game_results(conn=conn, max_date=prev_day)
        box_df = load_clean_player_box_scores(conn=conn, games_df=games_df, max_date=prev_day)

        team_box_agg = _aggregate_team_box_scores(box_df)
        self.team_engine = PointInTimeTeamEngine(elo_k=elo_k, elo_hca=elo_hca, ridge_lambda=ridge_lambda)

        if not games_df.empty:
            for gdate, grp in games_df.groupby("game_date", sort=True):
                self.team_engine.record_date_games(grp.to_dict("records"), team_box_agg)
        self.team_engine.refresh_date_level_ratings(as_of_dt=self.as_of_dt)

        self.player_history = defaultdict(list)
        self._norm_player_map = {}
        self.player_latest_team = {}
        self._norm_player_team = {}

        if not box_df.empty:
            for row in box_df.to_dict("records"):
                gdate = row["game_date"]
                team = row["team"]
                tb = team_box_agg.get((gdate, team), {})
                is_h = row.get("is_home")
                pname = row["player_name"]
                self.player_history[pname].append({
                    "game_date": gdate,
                    "date_dt": pd.to_datetime(gdate),
                    "team": team,
                    "is_home": int(is_h) if not pd.isna(is_h) else 0,
                    "min_num": float(row["min_num"]),
                    "pts": float(row["pts"]),
                    "reb": float(row["reb"]),
                    "ast": float(row["ast"]),
                    "fg3m": float(row["fg3m"]),
                    "stl": float(row["stl"]),
                    "blk": float(row["blk"]),
                    "tov": float(row["tov"]),
                    "team_pts": float(tb.get("pts", 0.0)),
                    "team_reb": float(tb.get("reb", 0.0)),
                    "team_ast": float(tb.get("ast", 0.0)),
                    "team_fg3m": float(tb.get("fg3m", 0.0)),
                })
                self.player_latest_team[pname] = team

            for pname in self.player_history:
                norm = normalize_player_name(pname)
                self._norm_player_map[norm] = pname
                self._norm_player_team[norm] = self.player_latest_team[pname]

    def resolve_player_name(self, player_name):
        if player_name in self.player_history:
            return player_name
        norm = normalize_player_name(player_name)
        if norm in self._norm_player_map:
            return self._norm_player_map[norm]
        for k, canonical in self._norm_player_map.items():
            if norm and (norm in k or k in norm):
                return canonical
        return None

    def get_player_team(self, player_name):
        canonical = self.resolve_player_name(player_name)
        return self.player_latest_team.get(canonical) if canonical else None

    def get_team_matchup_features(self, home_team, away_team, game_date=None):
        ht = team_to_abbrev(home_team)
        at = team_to_abbrev(away_team)
        gdt = pd.to_datetime(str(game_date)[:10]) if game_date else self.as_of_dt
        if len(self.team_engine.team_games.get(ht, [])) == 0 or len(self.team_engine.team_games.get(at, [])) == 0:
            return None
        return self.team_engine.build_matchup_features(ht, at, gdt)

    def get_player_prop_features(
        self, player_name, prop_type, opponent_team=None, is_home=None, game_date=None, min_prior_games=3
    ):
        canonical = self.resolve_player_name(player_name)
        if not canonical:
            return None
        prior = self.player_history.get(canonical, [])
        if len(prior) < min_prior_games:
            return None

        stat_col = PROP_TO_STAT.get(prop_type, prop_type.lower())
        team = self.player_latest_team.get(canonical)
        opp = team_to_abbrev(opponent_team) if opponent_team else None
        gdt = pd.to_datetime(str(game_date)[:10]) if game_date else self.as_of_dt
        is_h_int = int(is_home) if is_home is not None else 1

        t_snap = self.team_engine.get_team_snapshot(team, gdt, is_home_today=bool(is_h_int)) if team else {}
        o_snap = self.team_engine.get_team_snapshot(opp, gdt, is_home_today=not bool(is_h_int)) if opp else {}

        if t_snap and o_snap:
            elo_diff = (t_snap["elo"] - o_snap["elo"]) + (
                self.team_engine.elo_hca if is_h_int else -self.team_engine.elo_hca
            )
            elo_exp_margin = elo_diff / 28.0
        else:
            elo_exp_margin = 0.0

        return _build_player_feature_row(
            prior, stat_col, t_snap, o_snap, self.team_engine.league_avgs,
            is_home=is_h_int, target_date_dt=gdt, elo_expected_margin=elo_exp_margin,
        )
