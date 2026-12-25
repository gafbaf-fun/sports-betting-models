"""
NBA-Only Learning Module (no Odds API calls).
Evaluates predictions against completed NBA games and updates calibration factors.
"""
from datetime import datetime
import os
import sys
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from model.calibration import calculate_prob_bin_factors
from model.database import get_connection, save_game_result
from model.nba_data import fetch_recent_game_results, fetch_team_stats
from model.predictor import predict_game
from model.utils import abbrev_to_team, team_to_abbrev  # noqa: F401


def learn_from_completed_games(days_back=7, verbose=True):
    """Learn from completed games using NBA stats only (zero Odds API quota)."""
    if verbose:
        print(f"\n=== NBA-Only Learning: Processing {days_back} days of data ===\n")

    team_stats_df = fetch_team_stats()
    if team_stats_df.empty:
        return {"error": "No team stats available"}

    completed_games = fetch_recent_game_results(days=days_back)
    if completed_games.empty:
        return {"error": "No completed games found", "games_processed": 0}

    stats = {
        "games_processed": 0, "predictions_saved": 0,
        "correct_predictions": 0, "incorrect_predictions": 0, "skipped": 0,
    }
    conn = get_connection()
    conn.execute("""
        CREATE TABLE IF NOT EXISTS prediction_outcomes (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            game_id TEXT UNIQUE, game_date DATE, home_team TEXT, away_team TEXT,
            model_prob REAL, predicted_winner TEXT, actual_winner TEXT,
            correct BOOLEAN, created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
        )
    """)
    conn.commit()

    for game in completed_games.to_dict("records"):
        hs, as_ = game.get("home_score"), game.get("away_score")
        if hs is None or as_ is None or hs == as_:
            stats["skipped"] += 1
            continue

        game_id = game.get("game_id")
        home_team, away_team = game.get("home_team"), game.get("away_team")
        game_date = str(game.get("game_date"))[:10] if game.get("game_date") else datetime.now().strftime("%Y-%m-%d")
        actual_winner = home_team if hs > as_ else away_team

        save_game_result({
            "game_id": game_id, "game_date": game_date, "home_team": home_team,
            "away_team": away_team, "home_score": int(hs), "away_score": int(as_), "winner": actual_winner,
        }, conn)

        pred = predict_game(team_to_abbrev(home_team), team_to_abbrev(away_team), team_stats_df)
        if not pred or "error" in pred:
            stats["skipped"] += 1
            continue

        home_prob = pred.get("home_win_prob", 0.5)
        predicted_winner = home_team if home_prob > 0.5 else away_team
        correct = predicted_winner == actual_winner
        stats["correct_predictions" if correct else "incorrect_predictions"] += 1

        conn.execute(
            """INSERT OR IGNORE INTO prediction_outcomes
               (game_id, game_date, home_team, away_team, model_prob,
                predicted_winner, actual_winner, correct, created_at)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)""",
            (game_id, game_date, home_team, away_team, home_prob, predicted_winner, actual_winner, correct, datetime.now()),
        )
        conn.commit()
        stats["predictions_saved"] += 1
        stats["games_processed"] += 1
        if verbose:
            print(f"  {'✓' if correct else '✗'} {away_team} @ {home_team}: predicted {predicted_winner} ({home_prob:.1%}), actual {actual_winner}")

    conn.close()
    if stats["predictions_saved"] > 0:
        try:
            _update_nba_calibration()
        except Exception as e:
            if verbose:
                print(f"Calibration update skipped: {e}")

    total = stats["correct_predictions"] + stats["incorrect_predictions"]
    stats["accuracy"] = stats["correct_predictions"] / total if total > 0 else 0
    if verbose:
        print(f"\n=== NBA-Only Learning Complete: {stats['games_processed']} games, {stats['accuracy']:.1%} accuracy ===")
    return stats


def _update_nba_calibration():
    """Update probability-bin calibration factors from prediction_outcomes."""
    conn = get_connection()
    try:
        # model_prob is the home team's win probability, so compare it with home wins.
        # `correct` says whether the predicted winner won, which is the opposite below 50%.
        df = pd.read_sql_query(
            """SELECT model_prob, actual_winner = home_team AS home_won
               FROM prediction_outcomes WHERE correct IS NOT NULL""",
            conn,
        )
        if not df.empty:
            calculate_prob_bin_factors(df, prob_col="model_prob", outcome_col="home_won", conn=conn)
    finally:
        conn.close()


def get_learning_stats():
    conn = get_connection()
    try:
        exists = conn.execute(
            "SELECT name FROM sqlite_master WHERE type='table' AND name='prediction_outcomes'"
        ).fetchone()
        if not exists:
            return {"total_predictions": 0, "accuracy": 0}
        row = conn.execute(
            "SELECT COUNT(*), SUM(CASE WHEN correct = 1 THEN 1 ELSE 0 END), AVG(model_prob) FROM prediction_outcomes"
        ).fetchone()
    finally:
        conn.close()
    total, correct, avg_prob = row[0] or 0, row[1] or 0, row[2] or 0.5
    return {
        "total_predictions": total,
        "correct_predictions": correct,
        "accuracy": correct / total if total > 0 else 0,
        "avg_model_probability": avg_prob,
    }


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Learn from completed NBA games (no Odds API)")
    parser.add_argument("--days", type=int, default=7)
    parser.add_argument("--stats", action="store_true")
    args = parser.parse_args()
    if args.stats:
        s = get_learning_stats()
        print(f"Total: {s['total_predictions']} | Accuracy: {s['accuracy']:.1%}")
    else:
        learn_from_completed_games(days_back=args.days)
