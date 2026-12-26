"""
Historical Learning Module for NBA Betting Model.
Fetches historical odds and game results to populate bet outcomes for calibration.
"""
from datetime import datetime, timedelta
import os
import sys
import time
import requests

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import DEFAULT_BOOKMAKER, EV_TRACKING_THRESHOLD, ODDS_API_BASE_URL, ODDS_API_KEY
from model.database import get_connection, resolve_bet, save_bet_outcome, save_game_result
from model.espn_sync import _eastern_game_date
from model.ev_calculator import calculate_ev
from model.nba_data import fetch_team_stats
from model.predictor import predict_game, predict_spread
from model.utils import calculate_bet_profit, team_to_abbrev


def fetch_historical_odds(date_str):
    url = f"{ODDS_API_BASE_URL}/historical/sports/basketball_nba/odds/"
    params = {
        "apiKey": ODDS_API_KEY, "regions": "us", "markets": "h2h,spreads",
        "date": date_str, "oddsFormat": "american",
    }
    try:
        resp = requests.get(url, params=params, timeout=30)
        resp.raise_for_status()
        return resp.json().get("data", [])
    except Exception as e:
        print(f"Error fetching historical odds for {date_str}: {e}")
        return []


MAX_SCORE_DAYS = 3  # the scores endpoint rejects a larger daysFrom


def fetch_historical_scores(date_str, days_from=3):
    url = f"{ODDS_API_BASE_URL}/sports/basketball_nba/scores/"
    try:
        resp = requests.get(url, params={"apiKey": ODDS_API_KEY, "daysFrom": days_from}, timeout=30)
        resp.raise_for_status()
        return resp.json()
    except Exception as e:
        print(f"Error fetching scores: {e}")
        return []


def _record_and_resolve_bet(conn, stats, bet_type, game_id, team, prediction, odds, prob, outcome, line=None):
    """Save a qualifying +EV historical bet and immediately resolve it."""
    if not odds or not prob:
        return
    ev = calculate_ev(prob, odds)
    if ev is None or ev < EV_TRACKING_THRESHOLD:
        return

    # Bets are resolved as soon as they are saved, so save_bet_outcome's check for
    # unresolved duplicates can't see one from an earlier, overlapping run.
    find_bet = """SELECT id, resolved_at FROM bet_outcomes
           WHERE game_id = ? AND team_or_player = ? AND bet_type = ?
           ORDER BY placed_at DESC LIMIT 1"""
    row = conn.execute(find_bet, (game_id, team, bet_type)).fetchone()
    if row and row[1] is not None:
        return

    if row is None:
        bet_data = {
            "bet_type": bet_type, "game_id": game_id, "team_or_player": team,
            "prediction": prediction, "odds": odds, "model_prob": prob,
            "expected_value": ev, "ev_threshold": EV_TRACKING_THRESHOLD,
        }
        if line is not None:
            bet_data["line"] = line
        save_bet_outcome(bet_data, conn)
        stats["bets_created"] += 1

    if outcome is None:
        result, profit = "push", 0.0
    else:
        result = "win" if outcome else "loss"
        profit = calculate_bet_profit(odds, won=outcome, stake=1.0)
        stats["wins" if outcome else "losses"] += 1

    row = row or conn.execute(find_bet, (game_id, team, bet_type)).fetchone()
    if row:
        resolve_bet(row[0], result, profit, conn)
        stats["bets_resolved"] += 1


def run_historical_learning(days_back=7, bookmaker_filter=None):
    """Fetch historical odds & results, generate predictions, and resolve bets."""
    bookmaker_filter = bookmaker_filter or DEFAULT_BOOKMAKER
    print(f"\n=== Historical Learning: Processing {days_back} days of data ===\n")

    if days_back > MAX_SCORE_DAYS:
        print(f"The Odds API only returns scores for the last {MAX_SCORE_DAYS} days; using {MAX_SCORE_DAYS}.")
        days_back = MAX_SCORE_DAYS

    team_stats_df = fetch_team_stats()
    if team_stats_df.empty:
        return {"error": "No team stats available"}

    completed = [g for g in fetch_historical_scores(datetime.now().isoformat(), days_from=days_back) if g.get("completed")]
    if not completed:
        return {"error": "No completed games found", "games_processed": 0}

    stats = {"games_processed": 0, "bets_created": 0, "bets_resolved": 0, "wins": 0, "losses": 0, "errors": 0}
    conn = get_connection()

    for game in completed:
        game_id = game.get("id")
        home_team, away_team = game.get("home_team"), game.get("away_team")
        commence_time = game.get("commence_time")
        scores = {s.get("name"): int(s.get("score", 0)) for s in game.get("scores", [])}
        home_score, away_score = scores.get(home_team), scores.get(away_team)
        if home_score is None or away_score is None:
            continue

        winner = home_team if home_score > away_score else (away_team if away_score > home_score else None)
        # Same US/Eastern date and abbreviations as espn_sync, so save_game_result
        # recognises a game that is already stored.
        game_date = _eastern_game_date(commence_time) or datetime.now().strftime("%Y-%m-%d")
        home_abbrev, away_abbrev = team_to_abbrev(home_team), team_to_abbrev(away_team)
        save_game_result({
            "game_id": game_id, "game_date": game_date, "home_team": home_abbrev,
            "away_team": away_abbrev, "home_score": home_score, "away_score": away_score,
            "winner": team_to_abbrev(winner),
        }, conn)

        try:
            commence_dt = datetime.fromisoformat(commence_time.replace("Z", "+00:00"))
            odds_time = (commence_dt - timedelta(hours=3)).strftime("%Y-%m-%dT%H:%M:%SZ")
        except Exception:
            continue

        time.sleep(0.2)
        hist_odds = fetch_historical_odds(odds_time)
        game_odds = next((g for g in hist_odds if g.get("id") == game_id), None) or next(
            (g for g in hist_odds if g.get("home_team") == home_team and g.get("away_team") == away_team), None
        )
        if not game_odds:
            stats["errors"] += 1
            continue

        bookmakers = game_odds.get("bookmakers", [])
        bm = next((b for b in bookmakers if bookmaker_filter.lower() in b.get("key", "").lower()), None) or (
            bookmakers[0] if bookmakers else None
        )
        if not bm:
            stats["errors"] += 1
            continue

        markets = {m.get("key"): m.get("outcomes", []) for m in bm.get("markets", [])}
        pred = predict_game(home_abbrev, away_abbrev, team_stats_df)
        if not pred or "error" in pred:
            stats["errors"] += 1
            continue

        if "h2h" in markets:
            h2h = {o.get("name"): o.get("price") for o in markets["h2h"]}
            _record_and_resolve_bet(
                conn, stats, "moneyline", game_id, home_team, "win",
                h2h.get(home_team), pred.get("home_win_prob", 0.5), winner == home_team,
            )
            _record_and_resolve_bet(
                conn, stats, "moneyline", game_id, away_team, "win",
                h2h.get(away_team), pred.get("away_win_prob", 0.5), winner == away_team,
            )

        if "spreads" in markets:
            sp_map = {o.get("name"): (o.get("point"), o.get("price")) for o in markets["spreads"]}
            h_sp, h_odds = sp_map.get(home_team, (None, None))
            a_sp, a_odds = sp_map.get(away_team, (None, None))
            if h_sp is not None and h_odds:
                sp_pred = predict_spread(home_abbrev, away_abbrev, h_sp, team_stats_df)
                if sp_pred and "error" not in sp_pred:
                    for team, margin, sp, odds, prob in (
                        (home_team, home_score - away_score, h_sp, h_odds, sp_pred.get("home_cover_prob", 0.5)),
                        (away_team, away_score - home_score, a_sp, a_odds, sp_pred.get("away_cover_prob", 0.5)),
                    ):
                        if sp is None or not odds:
                            continue
                        cm = margin + sp
                        outcome = True if cm > 0 else (False if cm < 0 else None)
                        _record_and_resolve_bet(conn, stats, "spread", game_id, team, "cover", odds, prob, outcome, line=sp)

        stats["games_processed"] += 1
        print(f"  Processed: {away_team} @ {home_team} ({game_date})")

    conn.close()
    try:
        from model.calibration import update_calibration_if_needed
        update_calibration_if_needed(newly_resolved=stats["bets_resolved"])
    except Exception as e:
        print(f"Calibration update skipped: {e}")

    print(f"\n=== Historical Learning Complete: {stats['games_processed']} games, {stats['wins']}W/{stats['losses']}L ===")
    return stats


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Run historical learning for NBA betting model")
    parser.add_argument("--days", type=int, default=7)
    parser.add_argument("--bookmaker", type=str, default=None)
    args = parser.parse_args()
    run_historical_learning(days_back=args.days, bookmaker_filter=args.bookmaker)
