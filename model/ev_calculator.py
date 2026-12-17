"""
Expected Value (EV) and Kelly Criterion calculator for NBA betting.
"""
import os
import sys
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import EV_THRESHOLD, MONEYLINE_EV_THRESHOLD, MONEYLINE_MAX_DIVERGENCE
from model.utils import american_to_decimal, american_to_implied_prob, format_odds


def calculate_ev(model_prob, american_odds):
    """Calculate Expected Value per $1 wagered: EV = P * (dec_odds - 1) - (1 - P)."""
    if model_prob is None or american_odds is None:
        return None
    decimal_odds = american_to_decimal(american_odds)
    if decimal_odds is None:
        return None
    return (model_prob * (decimal_odds - 1)) - (1 - model_prob)


def calculate_kelly_criterion(model_prob, american_odds, fractional=0.25):
    """Calculate fractional Kelly bet size as a fraction of bankroll."""
    if model_prob is None or american_odds is None:
        return 0
    decimal_odds = american_to_decimal(american_odds)
    if decimal_odds is None:
        return 0
    b = decimal_odds - 1
    if b <= 0:
        return 0
    kelly = (b * model_prob - (1 - model_prob)) / b
    return kelly * fractional if kelly > 0 else 0


def find_ev_opportunities(predictions_df, odds_df, min_ev=EV_THRESHOLD):
    """Find +EV moneyline opportunities meeting EV and market-divergence filters."""
    h2h_odds = odds_df[odds_df["market_type"] == "h2h"]
    if h2h_odds.empty:
        print("No moneyline odds available")
        return pd.DataFrame()

    ev_cutoff = max(min_ev, MONEYLINE_EV_THRESHOLD)
    odds_by_matchup = {}
    for row in h2h_odds.to_dict("records"):
        odds_by_matchup.setdefault((row["home_team"], row["away_team"]), []).append(row)

    opportunities = []
    for pred in predictions_df.to_dict("records"):
        ht, at = pred["home_team"], pred["away_team"]
        hp, ap = pred["home_win_prob"], pred["away_win_prob"]
        for odds_row in odds_by_matchup.get((ht, at), ()):
            for side, team, opp, prob, price in (
                ("Home", ht, at, hp, odds_row.get("home_price")),
                ("Away", at, ht, ap, odds_row.get("away_price")),
            ):
                if price is None:
                    continue
                ev = calculate_ev(prob, price)
                mkt_prob = american_to_implied_prob(price)
                if ev is None or mkt_prob is None:
                    continue
                if ev > ev_cutoff and prob <= mkt_prob * MONEYLINE_MAX_DIVERGENCE:
                    opportunities.append({
                        "game_id": odds_row.get("game_id"),
                        "commence_time": odds_row.get("commence_time"),
                        "team": team,
                        "opponent": opp,
                        "bet_type": "Moneyline",
                        "side": side,
                        "model_prob": prob,
                        "market_prob": mkt_prob,
                        "odds": price,
                        "expected_value": ev,
                        "kelly_size": calculate_kelly_criterion(prob, price),
                        "bookmaker": odds_row["bookmaker"],
                        "edge": prob - mkt_prob,
                    })

    if not opportunities:
        return pd.DataFrame()
    return pd.DataFrame(opportunities).sort_values("expected_value", ascending=False)


def format_ev_output(opportunities_df):
    """Format EV opportunities DataFrame for CLI output."""
    if opportunities_df.empty:
        return "No +EV opportunities found."
    lines = ["=" * 60, "         +EV BETTING OPPORTUNITIES", "=" * 60]
    for opp in opportunities_df.to_dict("records"):
        lines.extend([
            "",
            "[+EV FOUND]",
            f"Game: {opp['team']} vs {opp['opponent']} ({opp['side']})",
            f"Model Win Probability ({opp['team']}): {opp['model_prob']:.1%}",
            f"Market Implied ({opp['team']}): {opp['market_prob']:.1%}",
            f"Edge: {opp['edge']:.1%}",
            f"Odds: {format_odds(opp['odds'])}",
            f"Expected Value: +{opp['expected_value']:.2f} per $1 bet",
            f"Kelly Bet Size: {opp['kelly_size']:.1%} of bankroll",
            f"Bookmaker: {opp['bookmaker']}",
            f"Recommended Bet: {opp['team']} {opp['bet_type']}",
            "-" * 40,
        ])
    lines.extend(["", f"Total opportunities found: {len(opportunities_df)}", "=" * 60])
    return "\n".join(lines)


def get_best_ev_by_game(opportunities_df):
    """Return the single highest-EV opportunity per game."""
    if opportunities_df.empty:
        return pd.DataFrame()
    best = opportunities_df.loc[opportunities_df.groupby("game_id")["expected_value"].idxmax()]
    return best.sort_values("expected_value", ascending=False)


def summarize_opportunities(opportunities_df):
    """Return summary statistics dict for an opportunities DataFrame."""
    if opportunities_df.empty:
        return {"total_opportunities": 0, "avg_ev": 0, "max_ev": 0, "total_edge": 0, "bookmakers": []}
    return {
        "total_opportunities": len(opportunities_df),
        "avg_ev": opportunities_df["expected_value"].mean(),
        "max_ev": opportunities_df["expected_value"].max(),
        "min_ev": opportunities_df["expected_value"].min(),
        "avg_edge": opportunities_df["edge"].mean(),
        "max_edge": opportunities_df["edge"].max(),
        "bookmakers": opportunities_df["bookmaker"].unique().tolist(),
        "games_with_ev": opportunities_df["game_id"].nunique(),
    }
