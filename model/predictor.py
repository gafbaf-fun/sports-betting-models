"""
Prediction module for NBA team outcomes, spreads, and player props.
Uses date-aligned trained ensemble models from data/models/ paired with
`LiveFeatureContext` from `model.feature_store` for zero train/serve skew.
"""
import os
import sys
import time
import numpy as np
import pandas as pd
from scipy import stats as scipy_stats

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import PROP_TO_STAT
from model.utils import american_to_implied_prob, normalize_player_name, parse_minutes, team_to_abbrev

# Module-level caches for models, injuries, and live point-in-time feature context
_trained_model = None
_trained_player_model = None
_injuries_cache = None
_injuries_cache_time = 0.0
_live_ctx_cache = None
_live_ctx_cache_time = 0.0


def reset_predictor_caches():
    """Clear in-memory model and feature caches (useful after retraining)."""
    global _trained_model, _trained_player_model, _live_ctx_cache, _live_ctx_cache_time
    _trained_model = None
    _trained_player_model = None
    _live_ctx_cache = None
    _live_ctx_cache_time = 0.0


def model_revision():
    """The Dashboard can stay open across weekly model promotions."""
    revision = []
    for name in ("team", "player"):
        try:
            revision.append(os.stat(f"data/models/{name}_model_metadata.pkl").st_mtime_ns)
        except FileNotFoundError:
            revision.append(0)
    return tuple(revision)


_loaded_revision = None


def _refresh_after_promotion():
    global _loaded_revision
    revision = model_revision()
    if revision != _loaded_revision:
        reset_predictor_caches()
        _loaded_revision = revision


def _get_trained_model():
    global _trained_model
    _refresh_after_promotion()
    if _trained_model is None:
        try:
            from model.model_trainer import TeamBetModelTrainer
            trainer = TeamBetModelTrainer()
            if trainer.load_models():
                _trained_model = trainer
        except Exception:
            pass
    return _trained_model


def _get_trained_player_model():
    global _trained_player_model
    _refresh_after_promotion()
    if _trained_player_model is None:
        try:
            from model.model_trainer import PlayerPropModelTrainer
            trainer = PlayerPropModelTrainer()
            if trainer.load_models():
                _trained_player_model = trainer
        except Exception:
            pass
    return _trained_player_model


def _get_live_feature_context(as_of_date=None):
    """
    Return a TTL-cached (5 min, per as-of date) `LiveFeatureContext` using the exact
    Elo/SRS parameters of the loaded trained team model for train/serve feature parity.
    """
    global _live_ctx_cache, _live_ctx_cache_time
    now = time.time()
    key = str(as_of_date)[:10] if as_of_date else None
    if not isinstance(_live_ctx_cache, dict):
        _live_ctx_cache = {}
    cached = _live_ctx_cache.get(key)
    if cached is not None and (now - cached[1]) < 300:
        return cached[0]
    try:
        from model.feature_store import LiveFeatureContext
        trained = _get_trained_model()
        fp = getattr(trained, "feature_params", {}) if trained is not None else {}
        ctx = LiveFeatureContext(
            as_of_date=as_of_date,
            elo_k=fp.get("elo_k", 18.0),
            elo_hca=fp.get("elo_hca", 60.0),
            ridge_lambda=fp.get("ridge_lambda", 12.0),
        )
        _live_ctx_cache[key] = (ctx, now)
        _live_ctx_cache_time = now
        return ctx
    except Exception as e:
        print(f"Warning: could not initialize LiveFeatureContext: {e}")
        return None


def _get_injuries():
    """Return cached injury DataFrame (refreshed every 30 minutes)."""
    global _injuries_cache, _injuries_cache_time
    now = time.time()
    if _injuries_cache is not None and (now - _injuries_cache_time) < 1800:
        return _injuries_cache
    try:
        from model.balldontlie_data import fetch_injuries
        _injuries_cache = fetch_injuries()
        _injuries_cache_time = now
        print(f"Loaded {len(_injuries_cache)} injury records")
    except Exception as e:
        print(f"Could not fetch injuries: {e}")
        _injuries_cache = pd.DataFrame()
    return _injuries_cache


def simple_prediction(home_team_stats, away_team_stats):
    """Rating + Pythagorean win% fallback prediction when no trained model is loaded."""
    hca = 0.03
    home_net = home_team_stats.get("net_rating", 0) or 0
    away_net = away_team_stats.get("net_rating", 0) or 0
    net_diff = home_net - away_net
    net_prob = min(0.95, max(0.05, 1 / (1 + np.exp(-0.1 * net_diff)) + hca))

    home_wp = home_team_stats.get("win_pct", 0.5)
    away_wp = away_team_stats.get("win_pct", 0.5)
    wp_prob = (home_wp ** 2) / (home_wp ** 2 + away_wp ** 2) if (home_wp + away_wp) > 0 else 0.5
    wp_prob = min(0.95, max(0.05, wp_prob + hca))

    home_prob = 0.6 * net_prob + 0.4 * wp_prob
    return {
        "home_win_prob": home_prob,
        "away_win_prob": 1 - home_prob,
        "home_net_rating": home_net,
        "away_net_rating": away_net,
        "net_rating_diff": net_diff,
        "home_win_pct": home_wp,
        "away_win_pct": away_wp,
        "method": "simple_rating_based",
    }


def _lookup_team_row(team_abbrev, team_stats_df):
    if team_stats_df is None or team_stats_df.empty or "team_abbrev" not in team_stats_df.columns:
        return None
    ab = team_to_abbrev(team_abbrev)
    match = team_stats_df[team_stats_df["team_abbrev"] == ab]
    return match.iloc[0].to_dict() if not match.empty else None


def predict_game(home_team, away_team, team_stats_df=None, model=None, include_injuries=True, game_date=None):
    """
    Predict game win probabilities using trained date-aligned TeamBetModelTrainer
    with live point-in-time matchup features (or simple statistical fallback).
    """
    ht = team_to_abbrev(home_team)
    at = team_to_abbrev(away_team)
    home_stats = _lookup_team_row(ht, team_stats_df) or {"team_abbrev": ht}
    away_stats = _lookup_team_row(at, team_stats_df) or {"team_abbrev": at}

    injuries_df = _get_injuries() if include_injuries else None
    trained = model if model is not None else _get_trained_model()

    if trained is not None and trained.is_trained:
        ctx = _get_live_feature_context(as_of_date=game_date)
        matchup_features = ctx.get_team_matchup_features(ht, at, game_date=game_date) if ctx is not None else None
        if matchup_features is not None:
            pred = trained.predict_winner(home_stats, away_stats, injuries_df, matchup_features=matchup_features)
            if pred is not None:
                hp, ap = pred["home_win_prob"], pred["away_win_prob"]
                return {
                    "home_team": ht,
                    "away_team": at,
                    "home_win_prob": hp,
                    "away_win_prob": ap,
                    "predicted_winner": ht if hp > 0.5 else at,
                    "confidence": max(hp, ap),
                    "method": "trained_date_aligned_ensemble",
                    "injury_adjustment": pred.get("injury_adjustment", 0.0),
                }

    if team_stats_df is None or _lookup_team_row(ht, team_stats_df) is None or _lookup_team_row(at, team_stats_df) is None:
        return None

    result = simple_prediction(home_stats, away_stats)
    result.update({
        "home_team": ht,
        "away_team": at,
        "predicted_winner": ht if result["home_win_prob"] > 0.5 else at,
        "confidence": max(result["home_win_prob"], result["away_win_prob"]),
    })
    return result


def predict_spread(home_team, away_team, spread_point, team_stats_df=None, game_date=None):
    """
    Predict spread cover probabilities using the trained margin ensemble + calibrated
    OOF residual std (falling back to rating formula with empirical 15.5 std if untrained).
    """
    ht = team_to_abbrev(home_team)
    at = team_to_abbrev(away_team)

    trained = _get_trained_model()
    if trained is not None and trained.is_trained:
        ctx = _get_live_feature_context(as_of_date=game_date)
        matchup_features = ctx.get_team_matchup_features(ht, at, game_date=game_date) if ctx is not None else None
        if matchup_features is not None:
            sp_res = trained.predict_spread_cover(spread_point, matchup_features)
            if sp_res is not None:
                return {
                    "home_team": ht,
                    "away_team": at,
                    "spread_point": spread_point,
                    "expected_margin": sp_res["expected_margin"],
                    "home_cover_prob": sp_res["home_cover_prob"],
                    "away_cover_prob": sp_res["away_cover_prob"],
                    "margin_std": sp_res["margin_std"],
                    "method": "trained_margin_ensemble",
                }

    # Statistical fallback (uses empirical NBA margin std ~15.5 instead of overconfident 11.5)
    HOME_COURT_POINTS = 2.5
    GAME_MARGIN_STD = 15.5

    home_stats = _lookup_team_row(ht, team_stats_df)
    away_stats = _lookup_team_row(at, team_stats_df)
    if home_stats is None or away_stats is None:
        return None

    home_net = home_stats.get("net_rating", 0) or 0
    away_net = away_stats.get("net_rating", 0) or 0
    expected_margin = (home_net - away_net) + HOME_COURT_POINTS

    z_score = (-spread_point - expected_margin) / GAME_MARGIN_STD
    home_cover_prob = float(np.clip(1 - scipy_stats.norm.cdf(z_score), 0.04, 0.96))
    return {
        "home_team": ht,
        "away_team": at,
        "spread_point": spread_point,
        "expected_margin": expected_margin,
        "home_cover_prob": home_cover_prob,
        "away_cover_prob": 1 - home_cover_prob,
        "margin_std": GAME_MARGIN_STD,
        "method": "spread_prediction_fallback",
    }


class PlayerStatPredictor:
    """Fast lookup store for player season averages and stat standard deviations."""

    PROP_TO_STAT = PROP_TO_STAT
    _DEFAULT_STDS = {
        "pts": 6.5, "reb": 2.8, "ast": 2.2, "fg3m": 1.4, "blk": 0.9, "stl": 0.8, "tov": 1.2,
    }

    def __init__(self):
        self.player_averages = {}
        self._norm_index = {}

    def load_player_stats(self, player_stats_df):
        if player_stats_df is None or player_stats_df.empty:
            return
        for row in player_stats_df.to_dict("records"):
            name = row.get("player_name") or row.get("name") or ""
            if not name:
                continue
            entry = dict(row)
            for stat, default_std in self._DEFAULT_STDS.items():
                entry[stat] = row.get(stat, row.get(stat.upper(), 0))
                entry[f"std_{stat}"] = row.get(f"std_{stat}", default_std)
            entry["min"] = row.get("min", row.get("minutes", row.get("MIN", 0)))
            entry["fga"] = row.get("fga", row.get("FGA", 0))
            self.player_averages[name] = entry
            self._norm_index[normalize_player_name(name)] = entry

    def get_player_row(self, player_name):
        """Return player's full stat dict via exact or normalized match."""
        if player_name in self.player_averages:
            return self.player_averages[player_name]
        norm = normalize_player_name(player_name)
        if norm in self._norm_index:
            return self._norm_index[norm]
        for k, v in self._norm_index.items():
            if norm and (norm in k or k in norm):
                return v
        return None

    def get_player_average(self, player_name, prop_type):
        row = self.get_player_row(player_name)
        if row is None:
            return (None, None)
        stat_key = self.PROP_TO_STAT.get(prop_type, prop_type.lower())
        avg = row.get(stat_key, 0)
        std = row.get(f"std_{stat_key}", max(avg * 0.35, self._DEFAULT_STDS.get(stat_key, 2.0)))
        return avg, std


def predict_player_prop(
    player_name, prop_type, line, over_odds, under_odds,
    player_predictor=None, player_stats_df=None,
    opponent_team=None, team_stats_df=None,
    is_home=None, game_date=None,
):
    """
    Predict player prop outcome and EV using the trained two-stage PlayerPropModelTrainer
    paired with `LiveFeatureContext` (actual recent box scores, rest, team shares, and
    point-in-time opponent stats) + calibrated Normal / Negative Binomial probabilities.
    """
    from model.ev_calculator import calculate_ev

    opp_abbrev = team_to_abbrev(opponent_team) if opponent_team else None
    opp_def_rating, opp_pace = 114.0, 100.0
    if opp_abbrev and team_stats_df is not None and not team_stats_df.empty:
        opp_row = _lookup_team_row(opp_abbrev, team_stats_df)
        if opp_row:
            opp_def_rating = opp_row.get("def_rating", 114.0) or 114.0
            opp_pace = opp_row.get("pace", 100.0) or 100.0

    stat_key = PROP_TO_STAT.get(prop_type, prop_type.lower())
    trained = _get_trained_player_model()
    use_trained = False
    avg_adjusted = std_adjusted = avg = None
    over_prob = under_prob = None
    opp_adjustment = 1.0

    # Primary path: trained two-stage ensemble + LiveFeatureContext (zero train/serve skew)
    if trained and trained.is_trained.get(prop_type, False):
        ctx = _get_live_feature_context(as_of_date=game_date)
        if ctx is not None:
            features = ctx.get_player_prop_features(
                player_name, prop_type, opponent_team=opp_abbrev, is_home=is_home, game_date=game_date
            )
            if features is not None:
                try:
                    pred = trained.predict_over_under_prob(prop_type, features, line)
                    if pred is not None:
                        avg_adjusted = pred["predicted_value"]
                        std_adjusted = pred["std_dev"]
                        avg = features.get("season_avg", avg_adjusted)
                        over_prob = pred["over_prob"]
                        under_prob = pred["under_prob"]
                        opp_adjustment = float(features.get("opp_stat_allowed_rel", 1.0))
                        use_trained = True
                except Exception as e:
                    print(f"Warning: trained prop model failed for {player_name} ({prop_type}): {e}")

    # Fallback path: season average with opponent adjustment and conservative dispersion
    season_min_fallback = None
    returning_from_absence_fallback = None
    if not use_trained:
        player_avg = player_predictor.get_player_row(player_name) if player_predictor is not None else None
        if player_avg is None and player_stats_df is not None and not player_stats_df.empty:
            match = player_stats_df[
                player_stats_df["player_name"].str.contains(player_name, case=False, na=False, regex=False)
            ]
            if not match.empty:
                player_avg = match.iloc[0].to_dict()

        # Identical fallback handling to model/daily_card.py for clock-string minutes and missing minutes.
        if isinstance(player_avg, dict):
            for k in ("min", "minutes", "avg_minutes", "minutes_avg", "season_min", "MIN"):
                v = player_avg.get(k)
                if v is None or (isinstance(v, float) and np.isnan(v)):
                    continue
                try:
                    parsed = parse_minutes(v)
                except Exception:
                    parsed = None
                if parsed is not None and not (isinstance(parsed, float) and np.isnan(parsed)):
                    if float(parsed) == 0.0:
                        # parse_minutes returns 0.0 for garbage/missing; keep only explicit numeric zeros.
                        if isinstance(v, str):
                            s = v.strip()
                            if not s or not any(ch.isdigit() for ch in s):
                                continue
                        elif v is None or (isinstance(v, float) and np.isnan(v)):
                            continue
                    season_min_fallback = float(parsed)
                    break
            for k in ("returning_from_absence", "return_from_absence", "recently_returned"):
                if k in player_avg and player_avg.get(k) is not None:
                    returning_from_absence_fallback = bool(player_avg.get(k))
                    break

        def_factor = 1 - ((114.0 - opp_def_rating) * 0.005)
        pace_factor = 1 + ((opp_pace - 100.0) * 0.004)
        opp_adjustment = max(0.88, min(1.12, def_factor * pace_factor))

        if player_predictor is not None:
            avg, std = player_predictor.get_player_average(player_name, prop_type)
            if avg is None:
                return None
        elif player_avg is not None:
            avg = player_avg.get(stat_key, 0) or 0
            std = player_avg.get(f"std_{stat_key}") or max(avg * 0.35, 1.5)
        else:
            return None

        std = std if (std and std > 0) else max(avg * 0.35, 1.5)
        avg_adjusted = avg * opp_adjustment
        std_adjusted = max(std * opp_adjustment, 1.0)
        z_score = (line - avg_adjusted) / std_adjusted
        over_prob = float(np.clip(1 - scipy_stats.norm.cdf(z_score), 0.02, 0.98))
        under_prob = float(np.clip(scipy_stats.norm.cdf(z_score), 0.02, 0.98))

    if avg is None:
        avg = avg_adjusted

    over_ev = calculate_ev(over_prob, over_odds) if over_odds else 0
    under_ev = calculate_ev(under_prob, under_odds) if under_odds else 0
    over_mkt = american_to_implied_prob(over_odds) if over_odds else 0.5
    under_mkt = american_to_implied_prob(under_odds) if under_odds else 0.5

    if over_ev > 0 and over_ev >= under_ev:
        recommendation, best_ev, best_odds, edge = "OVER", over_ev, over_odds, over_prob - over_mkt
    elif under_ev > 0:
        recommendation, best_ev, best_odds, edge = "UNDER", under_ev, under_odds, under_prob - under_mkt
    else:
        recommendation = "PASS"
        best_ev = max(over_ev, under_ev)
        best_odds = over_odds if over_ev >= under_ev else under_odds
        edge = 0

    is_even_line, alternates_note = False, ""
    if over_odds is not None and under_odds is not None:
        if -120 <= over_odds <= 100 and -120 <= under_odds <= 100:
            is_even_line = True
        elif over_odds < -130 or under_odds < -130:
            alternates_note = "Line is juiced - check alternates for better odds"
        elif over_odds > 100 or under_odds > 100:
            alternates_note = "Check alternate lines for more balanced pricing"

    return {
        "player_name": player_name,
        "prop_type": prop_type,
        "line": line,
        "predicted_value": avg_adjusted,
        "predicted_minutes": pred.get("predicted_minutes") if use_trained else None,
        "min_std_10": features.get("min_std_10") if use_trained else None,
        "min_last_3": features.get("min_last_3") if use_trained else None,
        "season_min": features.get("season_min") if use_trained else season_min_fallback,
        "returning_from_absence": features.get("returning_from_absence") if use_trained else returning_from_absence_fallback,
        "base_avg": avg,
        "opp_adjustment": opp_adjustment,
        "opp_def_rating": opp_def_rating,
        "opp_pace": opp_pace,
        "std_dev": std_adjusted,
        "over_prob": over_prob,
        "under_prob": under_prob,
        "over_odds": over_odds,
        "under_odds": under_odds,
        "over_market_prob": over_mkt,
        "under_market_prob": under_mkt,
        "over_ev": over_ev,
        "under_ev": under_ev,
        "recommendation": recommendation,
        "best_ev": best_ev,
        "best_odds": best_odds,
        "edge": edge,
        "is_even_line": is_even_line,
        "alternates_note": alternates_note,
        "method": "trained_two_stage_ensemble" if use_trained else "season_avg_fallback",
    }
