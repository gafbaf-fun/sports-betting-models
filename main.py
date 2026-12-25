#!/usr/bin/env python3
"""
NBA Betting Model - Main Orchestration Script.
Syncs results, retrains when due, fetches live stats/odds, predicts games, and flags +EV bets.
"""
import argparse
from datetime import datetime, timezone
import json
import os
import sys
import time
import warnings
import pandas as pd
import schedule

warnings.filterwarnings("ignore")
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from config import (
    EV_THRESHOLD,
    EV_TRACKING_THRESHOLD,
    RETRAIN_FREQUENCY_DAYS,
    RETRAIN_LOOKBACK_DAYS,
    RETRAIN_MIN_NEW_GAMES,
    UPDATE_INTERVAL_MINUTES,
)
from model.calibration import CalibrationTracker
from model.database import (
    get_completed_games_since,
    get_connection,
    get_last_training_date,
    save_bet_outcome,
    save_ev_opportunity,
    save_odds,
    save_odds_snapshot,
    save_player_game_stats,
    save_team_stats,
)
from model.espn_sync import _eastern_game_date
from model.ev_calculator import find_ev_opportunities, format_ev_output, summarize_opportunities
from model.nba_data import fetch_recent_game_results, fetch_recent_player_box_scores, fetch_team_stats
from model.odds_data import fetch_nba_odds, get_consensus_odds
from model.outcome_tracker import resolve_pending_bets, sync_game_results_from_api
from model.predictor import predict_game
from model.utils import american_to_implied_prob, blend_game_probs


def print_header():
    print("\n" + "=" * 60)
    print("       NBA BETTING MODEL - +EV FINDER")
    print("=" * 60)
    print(f"  Started: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"  Update interval: Every {UPDATE_INTERVAL_MINUTES} minutes | EV Threshold: {EV_THRESHOLD}")
    print("=" * 60 + "\n")


def _live_latest_evaluation_path():
    return os.path.join(
        os.path.dirname(os.path.abspath(__file__)),
        "data",
        "models_backups",
        "latest_evaluation.json",
    )


def _latest_completed_live_evaluation(path=None):
    """Return the latest completed live evaluation report, or None.

    Filters to successful/completed gate decisions only (promote/rejected/
    insufficient_data/no_incumbent). Technical errors and publish failures
    are ignored so they do not suppress a retry.
    """
    if path is None:
        path = _live_latest_evaluation_path()
    try:
        with open(path) as f:
            report = json.load(f)
    except Exception:
        return None
    if not isinstance(report, dict):
        return None
    decision = report.get("decision") or report.get("outcome")
    if decision not in ("promote", "rejected", "insufficient_data", "no_incumbent"):
        return None
    return report


def should_retrain():
    """Count both time and new games from the latest completed evaluation."""
    baseline = get_last_training_date()
    report = _latest_completed_live_evaluation()
    if report and report.get("decision") in ("rejected", "insufficient_data", "promote"):
        try:
            evaluated = datetime.fromisoformat(report["evaluated_at"].replace("Z", "+00:00"))
            evaluated = evaluated.astimezone(timezone.utc).replace(tzinfo=None)
        except (KeyError, AttributeError, TypeError, ValueError):
            pass
        else:
            if evaluated <= datetime.utcnow() and (baseline is None or evaluated > baseline):
                baseline = evaluated
    return (baseline is None
            or (datetime.utcnow() - baseline).days >= RETRAIN_FREQUENCY_DAYS
            # Training history uses UTC, while save_game_result stores local wall time.
            or get_completed_games_since(
                baseline.replace(tzinfo=timezone.utc).astimezone().replace(tzinfo=None)
            ) >= RETRAIN_MIN_NEW_GAMES)


def check_and_retrain():
    """Retrain via the NBA promotion gate when retraining criteria are met.

    ``run_training`` routes incumbents through the common-holdout promotion
    gate (and only publishes on promotion, or bootstraps when no incumbent
    exists), so active models are never overwritten directly here.
    """
    if not should_retrain():
        return False
    print("\n[Model Retraining Check] Conditions met — retraining active models...")
    try:
        from model.train_models import run_training
        res = run_training(days_back=RETRAIN_LOOKBACK_DAYS, use_cache=True)
    except Exception as e:
        print(f"  Error during retraining: {e}")
        return False
    if not isinstance(res, dict):
        print(f"  Retraining skipped: unexpected training result {res!r}")
        return False
    tm = res.get("team_model") if isinstance(res.get("team_model"), dict) else {}
    decision = res.get("decision") or res.get("outcome")
    if tm.get("trained") or decision == "promote":
        cv = tm.get("cv_accuracy")
        cv_text = (
            f"{cv:.3f}"
            if isinstance(cv, (int, float)) and not isinstance(cv, bool)
            else "N/A"
        )
        backup = res.get("backup")
        if not backup and isinstance(res.get("promotion_gate"), dict):
            backup = res["promotion_gate"].get("backup")
        suffix = f" | Backup: {backup}" if backup else ""
        label = f" ({decision})" if decision else ""
        print(
            f"  Retrained successfully{label}! Samples: {tm.get('samples', 'N/A')} "
            f"| CV Acc: {cv_text}{suffix}"
        )
        return True
    reasons = res.get("errors") or res.get("reasons") or []
    if not reasons and isinstance(res.get("promotion_gate"), dict):
        reasons = res["promotion_gate"].get("reasons") or []
    if isinstance(reasons, (list, tuple)):
        reason_text = ", ".join(str(r) for r in reasons) or "unknown"
    else:
        reason_text = str(reasons)
    prefix = f"[{decision}] " if decision else ""
    print(f"  Retraining skipped: {prefix}{reason_text}")
    return False


def fetch_and_sync_game_results():
    """Sync recent game results and player box scores, then resolve pending bets."""
    print(f"\n[{datetime.now().strftime('%H:%M:%S')}] Syncing game results...")
    try:
        results = fetch_recent_game_results(days=2)
        if not results.empty:
            sync_game_results_from_api(results)
            print(f"  - Synced {len(results)} game results")

        try:
            player_stats = fetch_recent_player_box_scores(days=2)
            if not player_stats.empty:
                saved = save_player_game_stats(player_stats)
                if saved > 0:
                    print(f"  - Synced {saved} player stat lines")
        except Exception as e:
            print(f"  - Warning: Could not sync player stats: {e}")

        resolved = resolve_pending_bets()
        if resolved["resolved"] > 0:
            print(f"  - Resolved {resolved['resolved']} bets: {resolved['wins']}W/{resolved['losses']}L")
        return resolved["resolved"]
    except Exception as e:
        print(f"  - Warning: Could not sync game results: {e}")
        return 0


def fetch_all_data():
    print(f"\n[{datetime.now().strftime('%H:%M:%S')}] Fetching data...")
    try:
        team_stats = fetch_team_stats()
        print(f"  - Team stats: {len(team_stats)} teams")
    except Exception as e:
        print(f"  - Error fetching team stats: {e}")
        team_stats = pd.DataFrame()

    try:
        odds_df, remaining = fetch_nba_odds()
        if not odds_df.empty:
            print(f"  - Odds: {odds_df['game_id'].nunique()} games, {len(odds_df)} records | Remaining: {remaining}")
    except Exception as e:
        print(f"  - Error fetching odds: {e}")
        odds_df, remaining = pd.DataFrame(), 0

    return team_stats, odds_df, remaining


def generate_predictions(team_stats, odds_df, apply_calibration=True):
    """Generate calibrated & market-blended predictions for all games with odds."""
    if odds_df.empty or team_stats.empty:
        return pd.DataFrame()

    games = odds_df[["game_id", "home_team", "away_team", "commence_time"]].drop_duplicates()

    calibrator = None
    if apply_calibration:
        try:
            cal = CalibrationTracker()
            cal.load_factors()
            if cal.has_sufficient_data():
                calibrator = cal
                print("  [Calibration active]")
        except Exception:
            pass

    h2h = odds_df[odds_df["market_type"] == "h2h"] if "market_type" in odds_df.columns else odds_df
    odds_lookup = {r["game_id"]: (r.get("home_price"), r.get("away_price")) for r in h2h.to_dict("records")}

    predictions = []
    for game in games.to_dict("records"):
        home, away = game["home_team"], game["away_team"]
        pred = predict_game(home, away, team_stats)
        if pred is None:
            continue

        raw_hp, raw_ap = pred["home_win_prob"], pred["away_win_prob"]
        if calibrator:
            hp = calibrator.apply_calibration(raw_hp, team=home, bet_type="moneyline")
            ap = calibrator.apply_calibration(raw_ap, team=away, bet_type="moneyline")
            tot = hp + ap
            hp, ap = hp / tot, ap / tot
        else:
            hp, ap = raw_hp, raw_ap

        h_price, a_price = odds_lookup.get(game["game_id"], (None, None))
        hp, ap = blend_game_probs(
            hp, ap,
            american_to_implied_prob(h_price) if h_price else None,
            american_to_implied_prob(a_price) if a_price else None,
        )

        predictions.append({
            "game_id": game["game_id"],
            "commence_time": game["commence_time"],
            "home_team": home,
            "away_team": away,
            "home_win_prob": hp,
            "away_win_prob": ap,
            "raw_home_win_prob": raw_hp,
            "raw_away_win_prob": raw_ap,
            "predicted_winner": home if hp > ap else away,
            "confidence": max(hp, ap),
            "method": pred["method"],
            "calibration_applied": calibrator is not None,
        })
    return pd.DataFrame(predictions)


def display_predictions(predictions_df, odds_df):
    if predictions_df.empty:
        print("\nNo predictions to display.")
        return

    print("\n" + "=" * 70 + "\n                    GAME PREDICTIONS\n" + "=" * 70)
    consensus = get_consensus_odds(odds_df, "h2h")
    cons_map = {
        (r["home_team"], r["away_team"]): (r["consensus_home_prob"], r["consensus_away_prob"])
        for r in consensus.to_dict("records")
    } if not consensus.empty else {}

    for pred in predictions_df.to_dict("records"):
        home, away = pred["home_team"], pred["away_team"]
        hp, ap = pred["home_win_prob"], pred["away_win_prob"]
        mhp, map_ = cons_map.get((home, away), (None, None))
        print(f"\n{away} @ {home}\n" + "-" * 40)
        print(f"  {'Team':<8} {'Model':>10} {'Market':>10} {'Edge':>10}")
        for team, prob, mprob in ((home, hp, mhp), (away, ap, map_)):
            if mprob:
                print(f"  {team:<8} {prob:>9.1%} {mprob:>9.1%} {(prob - mprob):>+9.1%}")
            else:
                print(f"  {team:<8} {prob:>9.1%} {'N/A':>10} {'N/A':>10}")
        print(f"  Predicted Winner: {pred['predicted_winner']} ({pred['confidence']:.1%} confidence)")


def run_update():
    print("\n" + "#" * 60)
    print(f"# UPDATE CYCLE - {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print("#" * 60)

    fetch_and_sync_game_results()
    check_and_retrain()

    team_stats, odds_df, _ = fetch_all_data()
    if team_stats.empty or odds_df.empty:
        print("\nMissing team stats or odds. Skipping this cycle.")
        return

    try:
        conn = get_connection()
        save_team_stats(team_stats, conn)
        save_odds(odds_df, conn)
        save_odds_snapshot(odds_df, conn)
        conn.close()
    except Exception as e:
        print(f"Warning: Could not save to database: {e}")

    predictions = generate_predictions(team_stats, odds_df)
    if predictions.empty:
        print("\nNo predictions could be generated.")
        return

    display_predictions(predictions, odds_df)
    opportunities = find_ev_opportunities(predictions, odds_df, min_ev=EV_THRESHOLD)
    if opportunities.empty:
        print("\nNo +EV opportunities found at this time.")
    else:
        print(format_ev_output(opportunities))
        s = summarize_opportunities(opportunities)
        print(f"\nSummary: {s['total_opportunities']} bets | Avg EV +{s['avg_ev']:.3f} | Best +{s['max_ev']:.3f}")
        try:
            conn = get_connection()
            for opp in opportunities.to_dict("records"):
                save_ev_opportunity(opp, conn)
                if opp.get("expected_value", 0) >= EV_TRACKING_THRESHOLD:
                    save_bet_outcome({
                        "bet_type": "moneyline",
                        "game_id": opp.get("game_id"),
                        "game_date": _eastern_game_date(opp.get("commence_time")),
                        "team_or_player": opp.get("team"), "prediction": "win",
                        "odds": opp.get("odds"), "model_prob": opp.get("model_prob"),
                        "expected_value": opp.get("expected_value"), "ev_threshold": EV_TRACKING_THRESHOLD,
                    }, conn)
            conn.close()
        except Exception as e:
            print(f"Warning: Could not save opportunities: {e}")

    print(f"\nNext update in {UPDATE_INTERVAL_MINUTES} minutes...")


def run_once():
    print_header()
    run_update()
    print("\n[Single run completed]")


def run_continuous():
    print_header()
    run_update()
    schedule.every(UPDATE_INTERVAL_MINUTES).minutes.do(run_update)
    print("\n[Continuous mode active - Press Ctrl+C to stop]")
    try:
        while True:
            schedule.run_pending()
            time.sleep(1)
    except KeyboardInterrupt:
        print("\n\n[Stopped by user]")


def main():
    global UPDATE_INTERVAL_MINUTES
    parser = argparse.ArgumentParser(description="NBA Betting Model - +EV Finder")
    parser.add_argument("--once", action="store_true", help="Run once and exit")
    parser.add_argument("--interval", type=int, default=UPDATE_INTERVAL_MINUTES, help="Update interval in minutes")
    args = parser.parse_args()
    UPDATE_INTERVAL_MINUTES = args.interval
    run_once() if args.once else run_continuous()


if __name__ == "__main__":
    main()
