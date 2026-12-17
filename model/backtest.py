"""
Leak-Free Walk-Forward Backtesting, Hyperparameter Tuning & Historical Bet Replay.

Uses strictly date-aligned point-in-time features from `model.feature_store`
so every prediction on date `d` uses ONLY data from dates `< d`.

Usage:
    python3 model/backtest.py --all
    python3 model/backtest.py --team
    python3 model/backtest.py --props
    python3 model/backtest.py --replay
    python3 model/backtest.py --optimize
"""
import argparse
import os
import sqlite3
import sys
import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    brier_score_loss,
    log_loss,
    mean_absolute_error,
    root_mean_squared_error,
)

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import DATABASE_PATH, EV_THRESHOLDS, NBA_CURRENT_SEASON_YEAR, PROP_TO_STAT
from model.balldontlie_data import fetch_games
from model.database import get_connection
from model.ev_calculator import calculate_ev
from model.feature_store import (
    build_player_training_datasets,
    build_team_training_dataset,
    load_clean_game_results,
    load_clean_player_box_scores,
)
from model.model_trainer import (
    PlayerPropModelTrainer,
    TeamBetModelTrainer,
    date_grouped_walk_forward_splits,
    expected_calibration_error,
)
from model.utils import (
    american_to_decimal,
    american_to_implied_prob as implied_prob_from_american,
    calculate_bet_profit,
    normalize_player_name,
    team_to_abbrev,
)


class TeamBetBacktester:
    """Strictly leak-free chronological walk-forward backtester for TeamBetModelTrainer."""

    def __init__(self):
        self.calibration_data = []
        self.betting_results = []

    def run_backtest(self, games_df, box_scores_df=None, n_splits=5):
        print("=" * 68 + "\nWALK-FORWARD BACKTEST: TEAM WINNER & MARGIN MODELS\n" + "=" * 68)
        trainer_proto = TeamBetModelTrainer()
        X, y_w, y_m, meta = trainer_proto.prepare_training_data(games_df, box_scores_df)
        if X is None or len(X) < 100:
            print("Insufficient chronological team data for backtesting.")
            return None

        dates = meta["game_date"].to_numpy()
        splits = date_grouped_walk_forward_splits(dates, n_splits=n_splits, min_train_frac=0.25)
        print(f"Dataset: {len(X)} matchups ({dates.min()} -> {dates.max()}) | {len(splits)} walk-forward folds")

        all_probs, all_preds, all_actuals = [], [], []
        all_margins_pred, all_margins_act = [], []
        fold_results = []

        for fold, (tr, te) in enumerate(splits, 1):
            t = TeamBetModelTrainer()
            t.feature_columns = X.columns.tolist()
            t.core_features = trainer_proto.core_features
            t.train_winner_model(X.iloc[tr], y_w[tr], game_dates=dates[tr], n_splits=4)
            t.train_margin_model(X.iloc[tr], y_m[tr], game_dates=dates[tr], n_splits=4)

            fold_probs, fold_margins = [], []
            for idx in te:
                row_f = X.iloc[idx].to_dict()
                p = t.predict_winner({}, {}, matchup_features=row_f)["home_win_prob"]
                m = t.predict_margin(matchup_features=row_f)
                fold_probs.append(p)
                fold_margins.append(m)

            fp = np.asarray(fold_probs, dtype=float)
            fm = np.asarray(fold_margins, dtype=float)
            fy = y_w[te]
            fym = y_m[te]
            fpred = (fp > 0.5).astype(int)

            acc = float(accuracy_score(fy, fpred))
            brier = float(brier_score_loss(fy, fp))
            ll = float(log_loss(fy, np.clip(fp, 1e-4, 1 - 1e-4)))
            rmse = float(root_mean_squared_error(fym, fm))
            mae = float(mean_absolute_error(fym, fm))

            fold_results.append({
                "fold": fold,
                "date_range": f"{dates[te[0]]}..{dates[te[-1]]}",
                "train_size": len(tr),
                "test_size": len(te),
                "accuracy": acc,
                "brier": brier,
                "log_loss": ll,
                "margin_rmse": rmse,
                "margin_mae": mae,
            })
            print(
                f"  Fold {fold} ({dates[te[0]]}..{dates[te[-1]]}, n={len(te)}): "
                f"Acc={acc:.1%} | Brier={brier:.4f} | LL={ll:.4f} | Margin RMSE={rmse:.2f}"
            )

            all_probs.extend(fp.tolist())
            all_preds.extend(fpred.tolist())
            all_actuals.extend(fy.tolist())
            all_margins_pred.extend(fm.tolist())
            all_margins_act.extend(fym.tolist())
            for p_val, y_val in zip(fp, fy):
                self.calibration_data.append({"predicted_prob": float(p_val), "actual": int(y_val), "fold": fold})

        ap = np.asarray(all_probs)
        ay = np.asarray(all_actuals)
        am_p = np.asarray(all_margins_pred)
        am_y = np.asarray(all_margins_act)

        overall_acc = float(accuracy_score(ay, (ap > 0.5).astype(int)))
        overall_brier = float(brier_score_loss(ay, ap))
        overall_ll = float(log_loss(ay, np.clip(ap, 1e-4, 1 - 1e-4)))
        overall_ece = expected_calibration_error(ay, ap)
        overall_rmse = float(root_mean_squared_error(am_y, am_p))
        overall_mae = float(mean_absolute_error(am_y, am_p))

        print(
            f"\nOVERALL TEAM WALK-FORWARD (n={len(ay)}):\n"
            f"  Winner: Acc={overall_acc:.1%} | Brier={overall_brier:.4f} | "
            f"LogLoss={overall_ll:.4f} | ECE={overall_ece:.4f}\n"
            f"  Margin: RMSE={overall_rmse:.2f} | MAE={overall_mae:.2f} | "
            f"ResidStd={np.std(am_y - am_p, ddof=1):.2f}"
        )
        self._analyze_calibration()
        self._simulate_betting(ap, ay)
        return {
            "accuracy": overall_acc,
            "brier_score": overall_brier,
            "log_loss": overall_ll,
            "ece": overall_ece,
            "margin_rmse": overall_rmse,
            "margin_mae": overall_mae,
            "total_predictions": len(ay),
            "fold_results": fold_results,
        }

    def _analyze_calibration(self):
        print("\n--- TEAM CALIBRATION ANALYSIS ---")
        df = pd.DataFrame(self.calibration_data)
        df["prob_bin"] = pd.cut(df["predicted_prob"], bins=[0, 0.3, 0.4, 0.45, 0.5, 0.55, 0.6, 0.7, 1.0])
        cal = df.groupby("prob_bin", observed=False).agg({"predicted_prob": "mean", "actual": ["mean", "count"]}).round(3)
        cal.columns = ["avg_predicted", "actual_win_rate", "count"]
        print(cal)

    def _simulate_betting(self, probabilities, actuals, base_odds=-110):
        print(f"\n--- FLAT -110 SIMULATED FILTER CHECK (base odds: {base_odds}) ---")
        dec_odds = american_to_decimal(base_odds)
        imp_prob = implied_prob_from_american(base_odds)
        strategies = [
            ("Prob > 55%", None, 0.55),
            ("Prob > 60%", None, 0.60),
            ("Prob > 65%", None, 0.65),
            ("Edge > 5%", 0.05, None),
            ("Edge > 10%", 0.10, None),
        ]
        results = []
        for name, edge_thr, prob_thr in strategies:
            bets = wins = 0
            profit = 0.0
            for prob, actual in zip(probabilities, actuals):
                bet_prob, bet_won = (prob, actual == 1) if prob > 0.5 else (1 - prob, actual == 0)
                if (edge_thr is not None and bet_prob - imp_prob > edge_thr) or (prob_thr is not None and bet_prob > prob_thr):
                    bets += 1
                    if bet_won:
                        wins += 1
                        profit += dec_odds - 1
                    else:
                        profit -= 1
            if bets > 0:
                results.append({
                    "strategy": name, "bets": bets, "wins": wins,
                    "win_rate": wins / bets, "profit": profit, "roi": profit / bets * 100,
                })
        print(f"{'Strategy':<16} {'Bets':>6} {'Wins':>6} {'Win%':>8} {'Profit':>10} {'ROI':>8}")
        for r in results:
            print(f"{r['strategy']:<16} {r['bets']:>6} {r['wins']:>6} {r['win_rate']:>7.1%} ${r['profit']:>9.2f} {r['roi']:>7.1f}%")
        self.betting_results = results
        return results


class PlayerPropBacktester:
    """Strictly date-grouped chronological walk-forward backtester for all 4 player props."""

    def run_backtest(self, games_df, box_scores_df, n_splits=5):
        print("\n" + "=" * 68 + "\nWALK-FORWARD BACKTEST: TWO-STAGE PLAYER PROP MODELS\n" + "=" * 68)
        datasets = build_player_training_datasets(
            games_df, box_scores_df, prop_types=tuple(PlayerPropModelTrainer.PROP_TYPES), min_prior_games=5
        )
        summary = {}
        for pt in PlayerPropModelTrainer.PROP_TYPES:
            X, y, y_min, meta = datasets[pt]
            if X is None or len(X) < 200:
                continue
            trainer = PlayerPropModelTrainer()
            trainer.train_model(pt, X, y, y_min, meta["game_date"].to_numpy(), n_splits=n_splits, tune=False)
            summary[pt] = {
                "mae": trainer.cv_scores[pt],
                "rmse": trainer.cv_rmse[pt],
                "ou_brier": trainer.cv_ou_brier[pt],
                "samples": len(y),
            }
        return summary


class HistoricalBetReplay:
    """
    Strictly out-of-sample replay against real cached bets in `bet_outcomes` (2026-01-22..2026-03-16).
    Refits models weekly using ONLY cached games strictly BEFORE each week's start date,
    then scores each historical bet against its actual bookmaker line and American odds.
    """

    def run_replay(self, games_df=None, box_scores_df=None):
        print("\n" + "=" * 68 + "\nSTRICT OUT-OF-SAMPLE REPLAY ON HISTORICAL bet_outcomes\n" + "=" * 68)
        # Old-model paper bets were moved out of the live DB on 2026-12-08; replay reads the archive.
        archive = os.path.join(os.path.dirname(DATABASE_PATH), "legacy_performance_archive.db")
        conn = sqlite3.connect(archive) if os.path.exists(archive) else get_connection()
        try:
            bo = pd.read_sql_query(
                "SELECT * FROM bet_outcomes WHERE actual_result IN ('win', 'loss') ORDER BY placed_at ASC",
                conn,
            )
        finally:
            conn.close()

        if bo.empty:
            print("No resolved historical bets found in bet_outcomes.")
            return None

        games_df = games_df if games_df is not None else load_clean_game_results()
        box_scores_df = box_scores_df if box_scores_df is not None else load_clean_player_box_scores(games_df=games_df)

        # Pre-compute strictly point-in-time feature tables once (zero future leakage by construction)
        team_proto = TeamBetModelTrainer()
        X_team_all, y_w_all, y_m_all, meta_team_all = team_proto.prepare_training_data(games_df, box_scores_df)
        pds_all = build_player_training_datasets(
            games_df, box_scores_df, prop_types=tuple(PlayerPropModelTrainer.PROP_TYPES), min_prior_games=5
        )

        # Index team games by (team_abbrev, game_date >= placed_date)
        team_game_index = []
        for idx, r in meta_team_all.iterrows():
            team_game_index.append((r["game_date"], r["home_team"], r["away_team"], idx))
        team_game_index.sort(key=lambda x: x[0])

        # Index player games by (prop_type, norm_name) -> sorted list of (game_date, idx)
        player_game_index = {}
        for pt in PlayerPropModelTrainer.PROP_TYPES:
            Xp, yp, ymin, mp = pds_all[pt]
            by_p = {}
            for idx, r in mp.iterrows():
                by_p.setdefault(normalize_player_name(r["player_name"]), []).append((r["game_date"], idx))
            for k in by_p:
                by_p[k].sort(key=lambda x: x[0])
            player_game_index[pt] = by_p

        # Match each historical bet to its exact game index & actual game_date
        bo = bo.copy()
        bo["placed_date"] = bo["placed_at"].astype(str).str[:10]
        bo["won"] = (bo["actual_result"] == "win").astype(int)

        matched_rows = []
        for bet in bo.to_dict("records"):
            bt = bet["bet_type"]
            pdate = bet["placed_date"]
            odds = bet.get("odds")
            if odds is None or pd.isna(odds) or odds == 0:
                continue

            if bt in ("moneyline", "spread"):
                t_ab = team_to_abbrev(str(bet["team_or_player"]))
                hit = next(
                    (
                        (gd, ht, at, idx)
                        for gd, ht, at, idx in team_game_index
                        if gd >= pdate and (ht == t_ab or at == t_ab)
                        and (pd.to_datetime(gd) - pd.to_datetime(pdate)).days <= 2
                    ),
                    None,
                )
                if hit is None:
                    continue
                gd, ht, at, idx = hit
                matched_rows.append({
                    **bet,
                    "match_date": gd,
                    "match_idx": idx,
                    "is_home_bet": (t_ab == ht),
                })

            elif bt == "player_prop":
                pt = bet.get("prop_type")
                if pt not in player_game_index:
                    continue
                norm = normalize_player_name(str(bet["team_or_player"]))
                entries = player_game_index[pt].get(norm)
                if not entries:
                    # fallback last-name match
                    last = norm.split()[-1] if norm else ""
                    for k, v in player_game_index[pt].items():
                        if last and last in k:
                            entries = v
                            break
                if not entries:
                    continue
                hit = next(
                    (
                        (gd, idx)
                        for gd, idx in entries
                        if gd >= pdate and (pd.to_datetime(gd) - pd.to_datetime(pdate)).days <= 2
                    ),
                    None,
                )
                if hit is None:
                    continue
                gd, idx = hit
                matched_rows.append({
                    **bet,
                    "match_date": gd,
                    "match_idx": idx,
                    "is_home_bet": None,
                })

        mdf = pd.DataFrame(matched_rows)
        if mdf.empty:
            print("Could not match any historical bet_outcomes rows to cached games.")
            return None

        # Assign weekly refit buckets; train strictly on games < week_start
        mdf["week_bucket"] = pd.to_datetime(mdf["match_date"]).dt.to_period("W").apply(lambda p: p.start_time.strftime("%Y-%m-%d"))
        weeks = sorted(mdf["week_bucket"].unique())
        print(f"Matched {len(mdf)}/{len(bo)} historical bets across {len(weeks)} weekly out-of-sample buckets")

        team_dates = meta_team_all["game_date"].to_numpy()
        new_probs = np.full(len(mdf), np.nan)
        new_evs = np.full(len(mdf), np.nan)

        for wk in weeks:
            wk_mask = mdf["week_bucket"] == wk
            # Train team model strictly on games < wk
            tr_t = np.where(team_dates < wk)[0]
            team_m = None
            if len(tr_t) >= 100:
                team_m = TeamBetModelTrainer()
                team_m.feature_columns = X_team_all.columns.tolist()
                team_m.core_features = team_proto.core_features
                team_m.train_winner_model(X_team_all.iloc[tr_t], y_w_all[tr_t], game_dates=team_dates[tr_t], n_splits=4)
                team_m.train_margin_model(X_team_all.iloc[tr_t], y_m_all[tr_t], game_dates=team_dates[tr_t], n_splits=4)

            # Train player prop models strictly on games < wk
            prop_m = PlayerPropModelTrainer()
            needed_pts = set(mdf.loc[wk_mask & (mdf["bet_type"] == "player_prop"), "prop_type"].dropna().unique())
            for pt in sorted(needed_pts):
                Xp, yp, ymin, mp = pds_all[pt]
                pdates = mp["game_date"].to_numpy()
                tr_p = np.where(pdates < wk)[0]
                if len(tr_p) >= 200:
                    prop_m.train_model(pt, Xp.iloc[tr_p], yp[tr_p], ymin[tr_p], pdates[tr_p], n_splits=4, tune=False)

            # Score all bets in this week strictly out-of-sample
            for row_i, bet in mdf[wk_mask].iterrows():
                bt = bet["bet_type"]
                idx = int(bet["match_idx"])
                odds = float(bet["odds"])
                prob = None

                if bt == "moneyline" and team_m is not None:
                    feats = X_team_all.iloc[idx].to_dict()
                    res = team_m.predict_winner({}, {}, matchup_features=feats)
                    if res:
                        prob = res["home_win_prob"] if bet["is_home_bet"] else res["away_win_prob"]
                elif bt == "spread" and team_m is not None:
                    line = bet.get("line")
                    if line is not None and not pd.isna(line):
                        feats = X_team_all.iloc[idx].to_dict()
                        home_spread = float(line) if bet["is_home_bet"] else -float(line)
                        res = team_m.predict_spread_cover(home_spread, feats)
                        if res:
                            prob = res["home_cover_prob"] if bet["is_home_bet"] else res["away_cover_prob"]
                elif bt == "player_prop":
                    pt = bet["prop_type"]
                    line = bet.get("line")
                    if prop_m.is_trained.get(pt, False) and line is not None and not pd.isna(line):
                        Xp = pds_all[pt][0]
                        feats = Xp.iloc[idx].to_dict()
                        res = prop_m.predict_over_under_prob(pt, feats, float(line))
                        if res:
                            pred_dir = str(bet.get("prediction", "")).lower()
                            prob = res["over_prob"] if pred_dir == "over" else res["under_prob"]

                if prob is not None:
                    new_probs[row_i] = prob
                    ev = calculate_ev(prob, odds)
                    new_evs[row_i] = ev if ev is not None else np.nan

        mdf["new_prob"] = new_probs
        mdf["new_ev"] = new_evs
        scored = mdf.dropna(subset=["new_prob"]).copy()

        print("\n" + "-" * 96)
        print(
            f"{'Segment':<18} {'N':>5} {'Win%':>6} | "
            f"{'OldProb':>7} {'OldBrier':>8} {'OldGap':>7} | "
            f"{'NewProb':>7} {'NewBrier':>8} {'NewGap':>7} | {'New+EV ROI':>18}"
        )
        print("-" * 96)

        summary = {}
        segments = [("ALL", scored)]
        for bt in ("moneyline", "spread", "player_prop"):
            sub = scored[scored["bet_type"] == bt]
            if not sub.empty:
                segments.append((bt, sub))
        for pt in PlayerPropModelTrainer.PROP_TYPES:
            sub = scored[(scored["bet_type"] == "player_prop") & (scored["prop_type"] == pt)]
            if not sub.empty:
                segments.append((f"  prop:{pt}", sub))

        for label, sub in segments:
            y = sub["won"].to_numpy(dtype=float)
            op = np.clip(sub["model_prob"].to_numpy(dtype=float), 0.01, 0.99)
            np_ = np.clip(sub["new_prob"].to_numpy(dtype=float), 0.01, 0.99)

            wr = float(y.mean())
            ob = float(brier_score_loss(y, op))
            nb = float(brier_score_loss(y, np_))
            ogap = float(op.mean() - wr)
            ngap = float(np_.mean() - wr)

            # Evaluate ROI on subset the NEW model still considers +EV (>= 0.05)
            ev_sub = sub[sub["new_ev"] >= 0.05]
            if len(ev_sub) > 0:
                ev_profit = sum(
                    calculate_bet_profit(r["odds"], won=bool(r["won"]), stake=1.0)
                    for r in ev_sub.to_dict("records")
                )
                ev_roi_str = f"{ev_profit / len(ev_sub) * 100:+6.1f}% (n={len(ev_sub):>3})"
            else:
                ev_roi_str = "   N/A (n=  0)"

            print(
                f"{label:<18} {len(sub):>5} {wr:>5.1%} | "
                f"{op.mean():>6.1%} {ob:>8.4f} {ogap:>+6.1%} | "
                f"{np_.mean():>6.1%} {nb:>8.4f} {ngap:>+6.1%} | {ev_roi_str:>18}"
            )
            summary[label.strip()] = {
                "n": len(sub),
                "win_rate": wr,
                "old_brier": ob,
                "new_brier": nb,
                "old_cal_gap": ogap,
                "new_cal_gap": ngap,
            }
        print("-" * 96)
        return summary


def load_cached_games():
    return load_clean_game_results()


def sync_games_to_db():
    try:
        games_df = fetch_games(season=NBA_CURRENT_SEASON_YEAR)
        if games_df.empty:
            return False
        conn = get_connection()
        from model.database import save_game_result
        for g in games_df.to_dict("records"):
            save_game_result(g, conn=conn)
        conn.close()
        print(f"Synced {len(games_df)} games to database")
        return True
    except Exception as e:
        print(f"Sync error: {e}")
        return False


def run_full_backtest(use_cache=True):
    games_df = load_clean_game_results()
    box_df = load_clean_player_box_scores(games_df=games_df)
    if games_df.empty:
        print("No cached game data available for backtesting.")
        return None
    return TeamBetBacktester().run_backtest(games_df, box_df, n_splits=5)


def optimize_model_params(use_cache=True):
    """Run leak-free chronological hyperparameter tuning for team and player prop models."""
    from model.train_models import run_cached_training
    return run_cached_training(days_back=None, tune=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Leak-free walk-forward backtest & historical replay")
    parser.add_argument("--all", action="store_true", help="Run team, player prop, and historical bet replay")
    parser.add_argument("--team", action="store_true", help="Run team walk-forward backtest")
    parser.add_argument("--props", action="store_true", help="Run player prop walk-forward backtest")
    parser.add_argument("--replay", action="store_true", help="Run strict OOS replay on historical bet_outcomes")
    parser.add_argument("--optimize", action="store_true", help="Run chronological hyperparameter optimization")
    parser.add_argument("--sync", action="store_true", help="Sync games from BALLDONTLIE into SQLite")
    args = parser.parse_args()

    if args.sync:
        sync_games_to_db()

    if args.optimize:
        optimize_model_params()
    else:
        games = load_clean_game_results()
        box = load_clean_player_box_scores(games_df=games)
        run_default = not (args.all or args.team or args.props or args.replay)
        if args.all or args.team or run_default:
            TeamBetBacktester().run_backtest(games, box, n_splits=5)
        if args.all or args.props:
            PlayerPropBacktester().run_backtest(games, box, n_splits=5)
        if args.all or args.replay:
            HistoricalBetReplay().run_replay(games, box)
