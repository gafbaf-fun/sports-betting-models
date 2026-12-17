"""
Generate predictions for tomorrow's NBA slate (from data/bref_cache_2026_27.json)
using the newly trained date-aligned TeamBetModelTrainer + LiveFeatureContext.
"""
import json
import os
import sys
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from model.database import get_latest_team_stats_deduped
from model.ev_calculator import calculate_ev
from model.predictor import predict_game, predict_spread, reset_predictor_caches
from model.utils import american_to_implied_prob


def main():
    reset_predictor_caches()
    cache_path = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data", "bref_cache_2026_27.json")
    with open(cache_path, "r") as f:
        cache = json.load(f)

    team_stats_df = get_latest_team_stats_deduped()
    bref_teams = {t["team_abbrev"]: t for t in cache["teams"]}
    target_date = cache.get("target_bet_date", "2026-12-06")

    results = []
    for g in cache["tomorrows_games"]:
        ht = g["home_abbrev"]
        at = g["away_abbrev"]
        pred = predict_game(ht, at, team_stats_df=team_stats_df, include_injuries=False, game_date=target_date)
        spread = g.get("home_spread")
        sp_pred = predict_spread(ht, at, spread if spread is not None else 0.0, team_stats_df=team_stats_df, game_date=target_date)

        hp = pred["home_win_prob"]
        ap = pred["away_win_prob"]
        exp_margin = sp_pred["expected_margin"] if sp_pred else 0.0
        margin_std = sp_pred["margin_std"] if sp_pred else 14.87

        h_ml = g.get("home_moneyline")
        a_ml = g.get("away_moneyline")
        h_ev = calculate_ev(hp, h_ml) if h_ml is not None else None
        a_ev = calculate_ev(ap, a_ml) if a_ml is not None else None
        h_mkt = american_to_implied_prob(h_ml) if h_ml is not None else None
        a_mkt = american_to_implied_prob(a_ml) if a_ml is not None else None

        home_cover_prob = sp_pred["home_cover_prob"] if (sp_pred and spread is not None) else None
        away_cover_prob = sp_pred["away_cover_prob"] if (sp_pred and spread is not None) else None
        home_cover_ev = calculate_ev(home_cover_prob, -110) if home_cover_prob is not None else None
        away_cover_ev = calculate_ev(away_cover_prob, -110) if away_cover_prob is not None else None

        ht_bref = bref_teams.get(ht, {})
        at_bref = bref_teams.get(at, {})

        results.append({
            "matchup": f"{at} @ {ht}",
            "tipoff_et": g.get("tipoff_et"),
            "home_team": ht,
            "away_team": at,
            "home_record": f"{ht_bref.get('wins')}-{ht_bref.get('losses')}",
            "away_record": f"{at_bref.get('wins')}-{at_bref.get('losses')}",
            "home_nrtg": ht_bref.get("net_rating"),
            "away_nrtg": at_bref.get("net_rating"),
            "home_srs": ht_bref.get("srs"),
            "away_srs": at_bref.get("srs"),
            "model_home_win_prob": round(hp, 4),
            "model_away_win_prob": round(ap, 4),
            "predicted_winner": pred["predicted_winner"],
            "winner_confidence": round(pred["confidence"], 4),
            "expected_home_margin": round(exp_margin, 2),
            "margin_std": round(margin_std, 2),
            "home_spread": spread,
            "home_cover_prob": round(home_cover_prob, 4) if home_cover_prob is not None else None,
            "away_cover_prob": round(away_cover_prob, 4) if away_cover_prob is not None else None,
            "home_cover_ev_at_110": round(home_cover_ev, 4) if home_cover_ev is not None else None,
            "away_cover_ev_at_110": round(away_cover_ev, 4) if away_cover_ev is not None else None,
            "home_moneyline": h_ml,
            "away_moneyline": a_ml,
            "home_mkt_prob": round(h_mkt, 4) if h_mkt is not None else None,
            "away_mkt_prob": round(a_mkt, 4) if a_mkt is not None else None,
            "home_ml_ev": round(h_ev, 4) if h_ev is not None else None,
            "away_ml_ev": round(a_ev, 4) if a_ev is not None else None,
            "key_injuries_home": g.get("key_injuries_home", []),
            "key_injuries_away": g.get("key_injuries_away", []),
            "notes": g.get("notes", ""),
        })

    results.sort(key=lambda x: x["winner_confidence"], reverse=True)
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
