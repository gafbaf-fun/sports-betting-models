"""
Model Training Module for NBA Betting Predictions.

Uses strictly date-aligned point-in-time features from `model.feature_store`,
chronological Date-Grouped Walk-Forward CV (scaling inside each fold),
regularized ensembles, out-of-fold temporal probability calibration,
two-stage minutes + player prop regression, and calibrated Over/Under
predictive distributions (heteroscedastic Normal + Negative Binomial).
"""
from datetime import datetime
import os
import sys
import joblib
import numpy as np
import pandas as pd
from scipy import stats as scipy_stats
from scipy.optimize import minimize, nnls
from scipy.special import expit, logit
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import HuberRegressor, LogisticRegression, Ridge
from sklearn.metrics import (
    accuracy_score,
    brier_score_loss,
    log_loss,
    mean_absolute_error,
    root_mean_squared_error,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier, XGBRegressor

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import PROP_TO_STAT

# Orthogonalized high-signal team features (reduces collinearity and variance)
TEAM_CORE_FEATURES = [
    "elo_diff",
    "net_srs_diff",
    "off_srs_diff",
    "def_srs_diff",
    "ewma15_momentum_diff",
    "momentum_diff",
    "luck_diff",
    "rest_diff",
    "b2b_advantage",
    "games_7d_diff",
    "home_altitude_adv",
    "split_margin_diff",
    "reb_margin_diff",
    "tov_margin_diff",
]
MARGIN_WINSORIZE_CAP = 25.0

# Pre-game features for Stage-1 expected minutes model
PLAYER_MINUTES_FEATURES = [
    "games_played",
    "season_min",
    "min_last_3",
    "min_last_5",
    "min_last_10",
    "min_ewma_fast",
    "min_ewma_slow",
    "min_std_10",
    "last_game_min",
    "min_trend",
    "starter_rate_10",
    "days_since_played",
    "returning_from_absence",
    "team_rest_days",
    "is_b2b",
    "is_3in4",
    "team_games_last_7d",
    "min_share_10",
    "team_expected_margin",
    "abs_expected_margin",
    "expected_game_total",
    "is_home",
    "season_progress",
]


def date_grouped_walk_forward_splits(game_dates, n_splits=5, min_train_frac=0.25):
    """
    Generate strictly chronological expanding-window (train_idx, test_idx) splits
    grouped by unique game_date so no two games on the same date ever span train & val.
    """
    dates = np.asarray(game_dates, dtype=str)
    uniq = np.array(sorted(np.unique(dates)))
    if len(uniq) < n_splits + 2:
        n_splits = max(2, len(uniq) - 2)
    start = max(1, int(len(uniq) * min_train_frac))
    bounds = np.linspace(start, len(uniq), n_splits + 1, dtype=int)
    splits = []
    for k in range(n_splits):
        if bounds[k] <= 0 or bounds[k + 1] <= bounds[k]:
            continue
        tr_end = uniq[bounds[k] - 1]
        te_end = uniq[bounds[k + 1] - 1]
        tr = np.where(dates <= tr_end)[0]
        te = np.where((dates > tr_end) & (dates <= te_end))[0]
        if len(tr) > 0 and len(te) > 0:
            splits.append((tr, te))
    return splits


def expected_calibration_error(y_true, y_prob, n_bins=8):
    """Compute weighted Expected Calibration Error (ECE)."""
    y_true = np.asarray(y_true, dtype=float)
    y_prob = np.asarray(y_prob, dtype=float)
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = len(y_true)
    if n == 0:
        return 0.0
    for i in range(n_bins):
        mask = (y_prob >= bins[i]) & (y_prob < bins[i + 1] if i < n_bins - 1 else y_prob <= bins[i + 1])
        cnt = int(mask.sum())
        if cnt > 0:
            ece += (cnt / n) * abs(float(y_true[mask].mean()) - float(y_prob[mask].mean()))
    return float(ece)


def _optimize_simplex_weights_logloss(prob_matrix, y_true):
    """Find non-negative weights summing to 1 minimizing log loss on OOF probabilities."""
    k = prob_matrix.shape[1]
    P = np.clip(prob_matrix, 1e-5, 1.0 - 1e-5)

    def obj(w):
        p = np.clip(P @ w, 1e-5, 1.0 - 1e-5)
        return float(log_loss(y_true, p))

    res = minimize(
        obj,
        x0=np.ones(k) / k,
        bounds=[(0.0, 1.0)] * k,
        constraints={"type": "eq", "fun": lambda w: np.sum(w) - 1.0},
        method="SLSQP",
    )
    w = res.x if res.success else (np.ones(k) / k)
    w = np.clip(w, 0.0, 1.0)
    return w / w.sum()


def _optimize_simplex_weights_rmse(pred_matrix, y_true):
    """Find non-negative weights summing to 1 minimizing RMSE on OOF predictions."""
    k = pred_matrix.shape[1]

    def obj(w):
        diff = y_true - (pred_matrix @ w)
        return float(np.sqrt(np.mean(diff ** 2)))

    res = minimize(
        obj,
        x0=np.ones(k) / k,
        bounds=[(0.0, 1.0)] * k,
        constraints={"type": "eq", "fun": lambda w: np.sum(w) - 1.0},
        method="SLSQP",
    )
    w = res.x if res.success else (np.ones(k) / k)
    w = np.clip(w, 0.0, 1.0)
    return w / w.sum()


def _fit_dispersion_model(y_true, y_pred, player_var):
    """
    Fit non-negative heteroscedastic variance model on OOF squared residuals:
        E[(y - y_hat)^2] ≈ c0 + c1 * max(y_hat, 0) + c2 * y_hat^2 + c3 * player_var
    Guarantees positive calibrated variance across all prediction scales.
    """
    sq_err = (np.asarray(y_true, dtype=float) - np.asarray(y_pred, dtype=float)) ** 2
    yp = np.clip(np.asarray(y_pred, dtype=float), 0.0, None)
    pv = np.clip(np.asarray(player_var, dtype=float), 0.0, None)
    A = np.column_stack([np.ones_like(yp), yp, yp ** 2, pv])
    coefs, _ = nnls(A, sq_err)
    # Safeguard against degenerate zero variance
    if coefs.sum() <= 1e-6:
        coefs = np.array([float(np.mean(sq_err)), 0.0, 0.0, 0.0])
    return {
        "coefs": coefs.tolist(),
        "oof_resid_std": float(np.sqrt(np.mean(sq_err))),
    }


def _predict_variance(dispersion_params, y_pred, player_var):
    c0, c1, c2, c3 = dispersion_params["coefs"]
    yp = max(float(y_pred), 0.0)
    pv = max(float(player_var), 0.0)
    var = c0 + c1 * yp + c2 * (yp ** 2) + c3 * pv
    return max(float(var), 0.25)


def _negbin_over_under_probs(mu, var, line):
    """
    Exact discrete Over / Under probabilities for a Negative Binomial (or Poisson
    when var <= mu) count random variable Y with mean `mu` and variance `var`.
    Over wins when Y > line  (i.e. Y >= floor(line) + 1)
    Under wins when Y < line (i.e. Y <= ceil(line) - 1)
    """
    mu = max(float(mu), 1e-3)
    var = float(var)
    k_over = int(np.floor(line))       # P(Y > line) = 1 - CDF(floor(line))
    k_under = int(np.ceil(line)) - 1   # P(Y < line) = CDF(ceil(line) - 1)

    if var > mu * 1.02:
        r = (mu ** 2) / (var - mu)
        p = r / (r + mu)
        p_over = float(1.0 - scipy_stats.nbinom.cdf(k_over, r, p))
        p_under = float(scipy_stats.nbinom.cdf(k_under, r, p)) if k_under >= 0 else 0.0
    else:
        p_over = float(1.0 - scipy_stats.poisson.cdf(k_over, mu))
        p_under = float(scipy_stats.poisson.cdf(k_under, mu)) if k_under >= 0 else 0.0

    # Normalize push mass (when line is an exact integer) for conditional win probs
    tot = p_over + p_under
    if tot > 0 and abs(line - round(line)) < 1e-6:
        p_over, p_under = p_over / tot, p_under / tot
    return float(np.clip(p_over, 0.02, 0.98)), float(np.clip(p_under, 0.02, 0.98))


def _normal_over_under_probs(mu, std, line):
    """Normal Over / Under probabilities with calibrated std."""
    std = max(float(std), 0.5)
    z = (float(line) - float(mu)) / std
    p_over = float(1.0 - scipy_stats.norm.cdf(z))
    p_under = float(scipy_stats.norm.cdf(z))
    return float(np.clip(p_over, 0.02, 0.98)), float(np.clip(p_under, 0.02, 0.98))


class TeamBetModelTrainer:
    """
    Date-aligned Team Winner & Point Margin trainer.
    - Winner: Ensemble of Core L2 LogisticRegression + Elo-residual XGBClassifier + Elo prob,
              with simplex-optimized weights & strictly out-of-fold Platt logit calibration.
    - Margin: Ensemble of Core Ridge + Core HuberRegressor + Elo expected margin,
              with empirically calibrated out-of-fold residual std for spread cover probabilities.
    """

    def __init__(self, model_dir="data/models"):
        self.model_dir = model_dir
        self.feature_columns = []
        self.core_features = list(TEAM_CORE_FEATURES)
        self.feature_params = {"elo_k": 18.0, "elo_hca": 60.0, "ridge_lambda": 12.0}

        # Winner ensemble components
        self.winner_lr_params = {"C": 0.1}
        self.winner_xgb_params = {
            "n_estimators": 80,
            "learning_rate": 0.02,
            "max_depth": 2,
            "min_child_weight": 25,
            "subsample": 0.7,
            "colsample_bytree": 0.6,
            "reg_alpha": 3.0,
            "reg_lambda": 10.0,
        }
        self.winner_lr = None
        self.winner_xgb = None
        self.winner_weights = np.array([0.45, 0.35, 0.20])  # [LR, XGB_EloBase, Elo]
        self.calibrator = None

        # Margin ensemble components
        self.margin_ridge_alpha = 500.0
        self.margin_huber_alpha = 100.0
        self.margin_ridge = None
        self.margin_huber = None
        self.margin_weights = np.array([0.50, 0.35, 0.15])  # [Ridge, Huber, EloMargin]
        self.margin_scale = 1.0
        self.margin_intercept = 0.0
        self.margin_residual_std = 15.0
        self._oof_winner_state = None

        # Backward-compatible attributes
        self.winner_model = None
        self.margin_model = None
        self.scaler = StandardScaler()

        # Walk-forward metrics
        self.cv_accuracy = 0.0
        self.cv_brier = 0.0
        self.cv_log_loss = 0.0
        self.cv_ece = 0.0
        self.cv_margin_rmse = 0.0
        self.cv_margin_mae = 0.0
        self.feature_importance = []
        self.is_trained = False

    def _select_core(self, X):
        cols = [c for c in self.core_features if c in X.columns]
        return cols if cols else list(X.columns)

    def _make_lr(self, C=None):
        c_val = C if C is not None else self.winner_lr_params["C"]
        return Pipeline([("sc", StandardScaler()), ("lr", LogisticRegression(C=c_val, max_iter=1000))])

    def _make_xgb_cls(self, params=None):
        p = dict(self.winner_xgb_params)
        if params:
            p.update(params)
        return XGBClassifier(**p, eval_metric="logloss", random_state=42, n_jobs=-1)

    def _make_ridge(self, alpha=None):
        a = alpha if alpha is not None else self.margin_ridge_alpha
        return Pipeline([("sc", StandardScaler()), ("ridge", Ridge(alpha=a))])

    def _make_huber(self, alpha=None):
        a = alpha if alpha is not None else self.margin_huber_alpha
        return Pipeline([("sc", StandardScaler()), ("huber", HuberRegressor(alpha=a, max_iter=500))])

    def prepare_training_data(self, games_df, box_scores_df=None, min_team_games=5):
        """Build strictly chronological point-in-time team dataset via feature_store."""
        from model.feature_store import build_team_training_dataset

        X, y_w, y_m, meta = build_team_training_dataset(
            games_df,
            box_scores_df=box_scores_df,
            min_team_games=min_team_games,
            elo_k=self.feature_params["elo_k"],
            elo_hca=self.feature_params["elo_hca"],
            ridge_lambda=self.feature_params["ridge_lambda"],
        )
        if X is not None:
            self.feature_columns = X.columns.tolist()
            self.core_features = self._select_core(X)
        return X, y_w, y_m, meta

    def tune_hyperparameters(self, games_df, box_scores_df=None, n_splits=5):
        """
        Chronological walk-forward hyperparameter tuning optimizing:
        - Feature engine Elo/SRS params (elo_k, elo_hca, ridge_lambda) on Log Loss
        - Winner LR C and XGB residual depth/reg/trees on OOF Log Loss
        - Margin Ridge & Huber alphas on OOF RMSE
        """
        from model.feature_store import build_team_training_dataset

        print("Tuning team feature & model hyperparameters (chronological walk-forward)...")
        best_ll = float("inf")
        best_fp = dict(self.feature_params)
        for elo_k, elo_hca, r_lam in (
            (16.0, 55.0, 10.0),
            (18.0, 60.0, 10.0),
            (18.0, 60.0, 14.0),
            (20.0, 65.0, 12.0),
            (22.0, 65.0, 12.0),
        ):
            X_try, yw_try, _, m_try = build_team_training_dataset(
                games_df, box_scores_df, elo_k=elo_k, elo_hca=elo_hca, ridge_lambda=r_lam
            )
            if X_try is None:
                continue
            sp = date_grouped_walk_forward_splits(m_try["game_date"].to_numpy(), n_splits=n_splits)
            p_elo = np.concatenate([X_try.iloc[te]["elo_win_prob"].to_numpy() for _, te in sp])
            y_oof = np.concatenate([yw_try[te] for _, te in sp])
            ll = float(log_loss(y_oof, np.clip(p_elo, 1e-4, 1 - 1e-4)))
            if ll < best_ll:
                best_ll = ll
                best_fp = {"elo_k": elo_k, "elo_hca": elo_hca, "ridge_lambda": r_lam}
        self.feature_params = best_fp
        print(f"  Best Elo/SRS params: {best_fp} (Elo OOF LogLoss={best_ll:.4f})")

        X, y_w, y_m, meta = self.prepare_training_data(games_df, box_scores_df)
        sp = date_grouped_walk_forward_splits(meta["game_date"].to_numpy(), n_splits=n_splits)
        core = self.core_features
        y_oof = np.concatenate([y_w[te] for _, te in sp])
        ym_oof = np.concatenate([y_m[te] for _, te in sp])

        # Tune LR C (less-crushing grid after feature orthogonalization)
        best_c, best_c_ll = self.winner_lr_params["C"], float("inf")
        for C in (0.03, 0.08, 0.2, 0.5, 1.0):
            ps = []
            for tr, te in sp:
                m = self._make_lr(C=C).fit(X.iloc[tr][core], y_w[tr])
                ps.append(m.predict_proba(X.iloc[te][core])[:, 1])
            ll = float(log_loss(y_oof, np.clip(np.concatenate(ps), 1e-4, 1 - 1e-4)))
            if ll < best_c_ll:
                best_c_ll, best_c = ll, C
        self.winner_lr_params = {"C": best_c}

        # Tune Elo-residual XGBClassifier
        best_xp, best_x_ll = dict(self.winner_xgb_params), float("inf")
        for n_est, lr, md, mcw, reg_l in (
            (60, 0.02, 2, 25, 10.0),
            (80, 0.02, 2, 25, 10.0),
            (100, 0.015, 2, 30, 15.0),
            (80, 0.02, 3, 30, 12.0),
            (120, 0.015, 2, 20, 10.0),
        ):
            cand = {
                "n_estimators": n_est,
                "learning_rate": lr,
                "max_depth": md,
                "min_child_weight": mcw,
                "subsample": 0.7,
                "colsample_bytree": 0.6,
                "reg_alpha": 3.0,
                "reg_lambda": reg_l,
            }
            ps = []
            for tr, te in sp:
                bm_tr = logit(np.clip(X.iloc[tr]["elo_win_prob"].to_numpy(), 0.02, 0.98))
                bm_te = logit(np.clip(X.iloc[te]["elo_win_prob"].to_numpy(), 0.02, 0.98))
                m = self._make_xgb_cls(cand).fit(X.iloc[tr][core], y_w[tr], base_margin=bm_tr)
                ps.append(m.predict_proba(X.iloc[te][core], base_margin=bm_te)[:, 1])
            ll = float(log_loss(y_oof, np.clip(np.concatenate(ps), 1e-4, 1 - 1e-4)))
            if ll < best_x_ll:
                best_x_ll, best_xp = ll, cand
        self.winner_xgb_params = best_xp

        # Tune Margin Ridge with winsorized targets (±25 pts caps garbage-time noise)
        best_ra, best_r_rmse = self.margin_ridge_alpha, float("inf")
        for alpha in (150.0, 300.0, 500.0, 800.0, 1200.0):
            ps = [
                self._make_ridge(alpha)
                .fit(X.iloc[tr][core], np.clip(y_m[tr], -MARGIN_WINSORIZE_CAP, MARGIN_WINSORIZE_CAP))
                .predict(X.iloc[te][core])
                for tr, te in sp
            ]
            rmse = float(root_mean_squared_error(ym_oof, np.concatenate(ps)))
            if rmse < best_r_rmse:
                best_r_rmse, best_ra = rmse, alpha
        self.margin_ridge_alpha = best_ra

        print(f"  Tuned Winner: LR C={best_c} (LL={best_c_ll:.4f}) | XGB_EloBase (LL={best_x_ll:.4f})")
        print(f"  Tuned Margin: Ridge_Winsorized alpha={best_ra} (RMSE={best_r_rmse:.3f})")
        return X, y_w, y_m, meta

    def train_winner_model(self, X, y, game_dates=None, n_splits=5):
        """Train winner ensemble using strictly chronological walk-forward CV + OOF logit calibration."""
        print("Training team winner ensemble (chronological walk-forward CV)...")
        self.feature_columns = X.columns.tolist()
        self.core_features = self._select_core(X)
        core = self.core_features

        if game_dates is None:
            game_dates = np.arange(len(X)).astype(str)
        splits = date_grouped_walk_forward_splits(game_dates, n_splits=n_splits)

        oof_lr, oof_xgb, oof_elo, oof_y = [], [], [], []
        for tr, te in splits:
            Xtr, Xte = X.iloc[tr][core], X.iloc[te][core]
            ytr = y[tr]
            bm_tr = logit(np.clip(X.iloc[tr]["elo_win_prob"].to_numpy(), 0.02, 0.98))
            bm_te = logit(np.clip(X.iloc[te]["elo_win_prob"].to_numpy(), 0.02, 0.98))

            lr = self._make_lr().fit(Xtr, ytr)
            xgb = self._make_xgb_cls().fit(Xtr, ytr, base_margin=bm_tr)

            oof_lr.append(lr.predict_proba(Xte)[:, 1])
            oof_xgb.append(xgb.predict_proba(Xte, base_margin=bm_te)[:, 1])
            oof_elo.append(X.iloc[te]["elo_win_prob"].to_numpy())
            oof_y.append(y[te])

        fold_P = [np.column_stack([oof_lr[k], oof_xgb[k], oof_elo[k]]) for k in range(len(oof_y))]
        P_oof = np.vstack(fold_P)
        y_oof = np.concatenate(oof_y)

        # Strictly nested expanding-window OOF weights + Platt logit calibration
        nested_raw_p, nested_cal_p, nested_y = [], [], []
        for k in range(1, len(fold_P)):
            P_prior = np.vstack(fold_P[:k])
            y_prior = np.concatenate(oof_y[:k])
            w_k = _optimize_simplex_weights_logloss(P_prior, y_prior)
            raw_prior = np.clip(P_prior @ w_k, 1e-4, 1.0 - 1e-4)
            raw_k = np.clip(fold_P[k] @ w_k, 1e-4, 1.0 - 1e-4)
            if len(y_prior) >= 40 and len(np.unique(y_prior)) == 2:
                cal_k = LogisticRegression(C=1.0)
                cal_k.fit(logit(raw_prior).reshape(-1, 1), y_prior)
                cal_p_k = np.clip(cal_k.predict_proba(logit(raw_k).reshape(-1, 1))[:, 1], 1e-4, 1.0 - 1e-4)
            else:
                cal_p_k = raw_k
            nested_raw_p.append(raw_k)
            nested_cal_p.append(cal_p_k)
            nested_y.append(oof_y[k])

        y_eval = np.concatenate(nested_y)
        raw_eval = np.concatenate(nested_raw_p)
        cal_eval = np.concatenate(nested_cal_p)

        raw_ll = float(log_loss(y_eval, raw_eval))
        cal_ll = float(log_loss(y_eval, cal_eval))

        # Fit production ensemble weights and calibrator on all OOF folds
        self.winner_weights = _optimize_simplex_weights_logloss(P_oof, y_oof)
        raw_oof = np.clip(P_oof @ self.winner_weights, 1e-4, 1.0 - 1e-4)
        if cal_ll <= raw_ll + 1e-4:
            self.calibrator = LogisticRegression(C=1.0).fit(logit(raw_oof).reshape(-1, 1), y_oof)
            eval_folds = nested_cal_p
            eval_p = cal_eval
        else:
            self.calibrator = None
            eval_folds = nested_raw_p
            eval_p = raw_eval

        self._oof_winner_state = {
            "n_samples": len(X),
            "n_splits": len(splits),
            "fold_probs": eval_folds,
            "fold_y": nested_y,
        }

        self.cv_accuracy = float(accuracy_score(y_eval, (eval_p > 0.5).astype(int)))
        self.cv_brier = float(brier_score_loss(y_eval, eval_p))
        self.cv_log_loss = float(log_loss(y_eval, np.clip(eval_p, 1e-4, 1.0 - 1e-4)))
        self.cv_ece = expected_calibration_error(y_eval, eval_p)

        print(f"  Ensemble weights [LR, XGB_Elo, Elo]: {np.round(self.winner_weights, 3).tolist()}")
        print(
            f"  Winner-Only Nested OOF (n={len(y_eval)}): Acc={self.cv_accuracy:.1%} | "
            f"Brier={self.cv_brier:.4f} | LogLoss={self.cv_log_loss:.4f} | ECE={self.cv_ece:.4f}"
        )

        # Fit final models on full chronological dataset
        bm_all = logit(np.clip(X["elo_win_prob"].to_numpy(), 0.02, 0.98))
        self.winner_lr = self._make_lr().fit(X[core], y)
        self.winner_xgb = self._make_xgb_cls().fit(X[core], y, base_margin=bm_all)
        self.winner_model = self.winner_xgb
        self.scaler.fit(X[core])

        # Feature importance from standardized LR coefficients + XGB importances
        lr_imp = np.abs(self.winner_lr.named_steps["lr"].coef_[0])
        lr_imp = lr_imp / max(lr_imp.sum(), 1e-9)
        xgb_imp = self.winner_xgb.feature_importances_
        xgb_imp = xgb_imp / max(xgb_imp.sum(), 1e-9)
        comb_imp = 0.5 * lr_imp + 0.5 * xgb_imp
        self.feature_importance = sorted(
            [(c, float(v)) for c, v in zip(core, comb_imp)],
            key=lambda x: x[1],
            reverse=True,
        )
        print("  Top 5 features:")
        for feat, imp in self.feature_importance[:5]:
            print(f"    {feat}: {imp:.3f}")

    def train_margin_model(self, X, y_margin, game_dates=None, n_splits=5):
        """Train margin ensemble (Ridge + Elo margin) and honestly score nested OOF margin & winner blend."""
        print("Training team margin ensemble (chronological walk-forward CV)...")
        core = self.core_features or self._select_core(X)
        if game_dates is None:
            game_dates = np.arange(len(X)).astype(str)
        splits = date_grouped_walk_forward_splits(game_dates, n_splits=n_splits)

        oof_r, oof_elo, oof_y = [], [], []
        for tr, te in splits:
            Xtr, Xte = X.iloc[tr][core], X.iloc[te][core]
            ytr_win = np.clip(y_margin[tr], -MARGIN_WINSORIZE_CAP, MARGIN_WINSORIZE_CAP)
            r = self._make_ridge().fit(Xtr, ytr_win)
            oof_r.append(r.predict(Xte))
            oof_elo.append(X.iloc[te]["elo_expected_margin"].to_numpy())
            oof_y.append(y_margin[te])

        fold_M = [np.column_stack([oof_r[k], oof_elo[k]]) for k in range(len(oof_y))]
        M_oof = np.vstack(fold_M)
        y_oof = np.concatenate(oof_y)

        # Strictly nested expanding-window OOF evaluation (weights & std fit only on prior folds)
        nested_m_preds, nested_m_y, nested_margin_probs = [], [], []
        for k in range(1, len(fold_M)):
            M_prior = np.vstack(fold_M[:k])
            ym_prior = np.concatenate(oof_y[:k])
            w_k = _optimize_simplex_weights_rmse(M_prior, ym_prior)
            pred_prior = M_prior @ w_k
            std_k = max(float(np.std(ym_prior - pred_prior, ddof=1)), 8.0) if len(ym_prior) > 2 else 15.0
            pred_k = fold_M[k] @ w_k
            nested_m_preds.append(pred_k)
            nested_m_y.append(oof_y[k])
            nested_margin_probs.append(np.clip(scipy_stats.norm.cdf(pred_k / std_k), 0.04, 0.96))

        # Production weights & residual std from all OOF folds; no unvalidated slope/intercept rescaling
        w_2 = _optimize_simplex_weights_rmse(M_oof, y_oof)
        self.margin_weights = np.array([w_2[0], 0.0, w_2[1]], dtype=float)
        self.margin_scale = 1.0
        self.margin_intercept = 0.0
        raw_oof = M_oof @ w_2
        self.margin_residual_std = float(np.std(y_oof - raw_oof, ddof=1))

        if nested_m_preds:
            ym_eval = np.concatenate(nested_m_y)
            pm_eval = np.concatenate(nested_m_preds)
        else:
            ym_eval = y_oof
            pm_eval = raw_oof

        self.cv_margin_rmse = float(root_mean_squared_error(ym_eval, pm_eval))
        self.cv_margin_mae = float(mean_absolute_error(ym_eval, pm_eval))

        print(f"  Margin weights [Ridge_Winsorized, Huber(dropped), EloMargin]: {np.round(self.margin_weights, 3).tolist()}")
        print(
            f"  Nested Walk-Forward OOF Margin (n={len(ym_eval)}): "
            f"RMSE={self.cv_margin_rmse:.2f} | MAE={self.cv_margin_mae:.2f} | "
            f"Calibrated Residual Std={self.margin_residual_std:.2f}"
        )

        # Score the 50/50 winner/margin blend that _predict_winner_from_features actually ships
        ws = self._oof_winner_state
        if (
            ws is not None
            and ws["n_samples"] == len(X)
            and ws["n_splits"] == len(splits)
            and len(ws["fold_probs"]) == len(nested_margin_probs)
            and all(len(wp) == len(mp) for wp, mp in zip(ws["fold_probs"], nested_margin_probs))
        ):
            blended_p = np.concatenate([
                np.clip(0.5 * np.clip(wp, 0.04, 0.96) + 0.5 * mp, 0.04, 0.96)
                for wp, mp in zip(ws["fold_probs"], nested_margin_probs)
            ])
            yw_eval = np.concatenate(ws["fold_y"])
            self.cv_accuracy = float(accuracy_score(yw_eval, (blended_p > 0.5).astype(int)))
            self.cv_brier = float(brier_score_loss(yw_eval, blended_p))
            self.cv_log_loss = float(log_loss(yw_eval, np.clip(blended_p, 1e-4, 1.0 - 1e-4)))
            self.cv_ece = expected_calibration_error(yw_eval, blended_p)
            print(
                f"  Blended Winner/Margin Nested Walk-Forward OOF (n={len(yw_eval)}): "
                f"Acc={self.cv_accuracy:.1%} | Brier={self.cv_brier:.4f} | "
                f"LogLoss={self.cv_log_loss:.4f} | ECE={self.cv_ece:.4f}"
            )

        # Fit final models on full dataset (winsorized targets for Ridge)
        y_win_all = np.clip(y_margin, -MARGIN_WINSORIZE_CAP, MARGIN_WINSORIZE_CAP)
        self.margin_ridge = self._make_ridge().fit(X[core], y_win_all)
        self.margin_huber = self.margin_ridge
        self.margin_model = self.margin_ridge
        self.is_trained = True

    def _predict_winner_from_features(self, features_dict):
        core = self.core_features
        X_df = pd.DataFrame([{c: float(features_dict.get(c, 0.0)) for c in core}])[core]
        elo_p = float(np.clip(features_dict.get("elo_win_prob", 0.5), 0.02, 0.98))
        bm = np.array([logit(elo_p)], dtype=float)

        p_lr = float(self.winner_lr.predict_proba(X_df)[0, 1])
        p_xgb = float(self.winner_xgb.predict_proba(X_df, base_margin=bm)[0, 1])
        raw_p = float(np.clip(
            self.winner_weights[0] * p_lr
            + self.winner_weights[1] * p_xgb
            + self.winner_weights[2] * elo_p,
            1e-4, 1.0 - 1e-4,
        ))
        if self.calibrator is not None:
            raw_p = float(self.calibrator.predict_proba([[logit(raw_p)]])[0, 1])
        win_p = float(np.clip(raw_p, 0.04, 0.96))

        # Blend with unbiased margin-implied win probability to keep ML and Spread consistent
        if self.margin_ridge is not None and self.margin_huber is not None:
            exp_m = self.predict_margin(matchup_features=features_dict)
            if exp_m is not None:
                std = max(float(self.margin_residual_std), 8.0)
                margin_p = float(np.clip(scipy_stats.norm.cdf(exp_m / std), 0.04, 0.96))
                win_p = float(np.clip(0.5 * win_p + 0.5 * margin_p, 0.04, 0.96))
        return win_p

    def predict_winner(self, home_stats, away_stats, injuries_df=None, matchup_features=None):
        """Predict home/away win probabilities using point-in-time matchup features + optional injuries."""
        if not self.is_trained:
            return None

        if matchup_features is not None and self.winner_lr is not None and self.winner_xgb is not None:
            try:
                baseline_prob = self._predict_winner_from_features(matchup_features)
            except Exception:
                baseline_prob = self._calculate_baseline_probability(home_stats or {}, away_stats or {})
        else:
            baseline_prob = self._calculate_baseline_probability(home_stats or {}, away_stats or {})

        injury_adj = 0.0
        if injuries_df is not None and not injuries_df.empty and home_stats and away_stats:
            try:
                from model.balldontlie_data import get_team_injury_impact
                h_imp = get_team_injury_impact(home_stats.get("team_abbrev", ""), injuries_df)
                a_imp = get_team_injury_impact(away_stats.get("team_abbrev", ""), injuries_df)
                injury_adj = a_imp - h_imp
            except Exception:
                pass

        home_prob = float(np.clip(baseline_prob + injury_adj, 0.04, 0.96))
        return {
            "home_win_prob": home_prob,
            "away_win_prob": 1.0 - home_prob,
            "baseline_prob": baseline_prob,
            "injury_adjustment": injury_adj,
        }

    def predict_margin(self, home_stats=None, away_stats=None, matchup_features=None):
        """Predict expected home point margin (home_score - away_score)."""
        if not self.is_trained or self.margin_ridge is None or self.margin_huber is None:
            return None
        if matchup_features is None:
            return None
        core = self.core_features
        X_df = pd.DataFrame([{c: float(matchup_features.get(c, 0.0)) for c in core}])[core]
        elo_m = float(matchup_features.get("elo_expected_margin", 0.0))
        p_r = float(self.margin_ridge.predict(X_df)[0])
        p_h = float(self.margin_huber.predict(X_df)[0])
        raw_m = float(
            self.margin_weights[0] * p_r
            + self.margin_weights[1] * p_h
            + self.margin_weights[2] * elo_m
        )
        return raw_m

    def predict_spread_cover(self, spread_point, matchup_features):
        """Predict spread cover probability using trained margin ensemble + calibrated OOF residual std."""
        expected_margin = self.predict_margin(matchup_features=matchup_features)
        if expected_margin is None:
            return None
        std = max(float(self.margin_residual_std), 8.0)
        # Home covers when actual_margin + spread_point > 0  <=>  actual_margin > -spread_point
        z = (-float(spread_point) - expected_margin) / std
        home_cover = float(np.clip(1.0 - scipy_stats.norm.cdf(z), 0.04, 0.96))
        return {
            "expected_margin": expected_margin,
            "margin_std": std,
            "home_cover_prob": home_cover,
            "away_cover_prob": 1.0 - home_cover,
        }

    def _calculate_baseline_probability(self, home_stats, away_stats):
        h_wp = float(home_stats.get("win_pct", 0.5) or 0.5)
        a_wp = float(away_stats.get("win_pct", 0.5) or 0.5)
        h_net = float(home_stats.get("net_rating", 0) or 0)
        a_net = float(away_stats.get("net_rating", 0) or 0)
        strength = (h_wp - a_wp) * 2.5 + (h_net - a_net) * 0.04 + 0.06
        return float(np.clip(expit(2.5 * strength), 0.05, 0.95))

    def save_models(self, path=None):
        path = path or self.model_dir
        os.makedirs(path, exist_ok=True)
        winner_bundle = {
            "version": 2,
            "winner_lr": self.winner_lr,
            "winner_xgb": self.winner_xgb,
            "winner_weights": self.winner_weights,
            "core_features": self.core_features,
            "feature_params": self.feature_params,
            "winner_lr_params": self.winner_lr_params,
            "winner_xgb_params": self.winner_xgb_params,
        }
        margin_bundle = {
            "version": 2,
            "margin_ridge": self.margin_ridge,
            "margin_huber": self.margin_huber,
            "margin_weights": self.margin_weights,
            "margin_scale": self.margin_scale,
            "margin_intercept": self.margin_intercept,
            "margin_residual_std": self.margin_residual_std,
            "core_features": self.core_features,
            "margin_ridge_alpha": self.margin_ridge_alpha,
            "margin_huber_alpha": self.margin_huber_alpha,
        }
        joblib.dump(winner_bundle, os.path.join(path, "team_winner_model.pkl"))
        joblib.dump(margin_bundle, os.path.join(path, "team_margin_model.pkl"))
        joblib.dump(self.scaler, os.path.join(path, "team_scaler.pkl"))
        joblib.dump(self.feature_columns, os.path.join(path, "team_feature_columns.pkl"))
        if self.calibrator is not None:
            joblib.dump(self.calibrator, os.path.join(path, "team_calibrator.pkl"))
        joblib.dump({
            "version": 2,
            "cv_accuracy": self.cv_accuracy,
            "cv_brier": self.cv_brier,
            "cv_log_loss": self.cv_log_loss,
            "cv_ece": self.cv_ece,
            "cv_margin_rmse": self.cv_margin_rmse,
            "cv_margin_mae": self.cv_margin_mae,
            "margin_residual_std": self.margin_residual_std,
            "feature_importance": self.feature_importance,
            "feature_params": self.feature_params,
            "winner_weights": self.winner_weights.tolist(),
            "margin_weights": self.margin_weights.tolist(),
            "trained_at": datetime.now().isoformat(),
            "has_calibrator": self.calibrator is not None,
        }, os.path.join(path, "team_model_metadata.pkl"))
        print(f"Team models saved to {path}")

    def load_models(self, path=None):
        path = path or self.model_dir
        try:
            wb = joblib.load(os.path.join(path, "team_winner_model.pkl"))
            mb = joblib.load(os.path.join(path, "team_margin_model.pkl"))
            self.scaler = joblib.load(os.path.join(path, "team_scaler.pkl"))
            self.feature_columns = joblib.load(os.path.join(path, "team_feature_columns.pkl"))
            meta = joblib.load(os.path.join(path, "team_model_metadata.pkl"))

            if isinstance(wb, dict) and wb.get("version") == 2:
                self.winner_lr = wb["winner_lr"]
                self.winner_xgb = wb["winner_xgb"]
                self.winner_model = self.winner_xgb
                self.winner_weights = np.asarray(wb["winner_weights"], dtype=float)
                self.core_features = wb["core_features"]
                self.feature_params = wb.get("feature_params", self.feature_params)
                self.winner_lr_params = wb.get("winner_lr_params", self.winner_lr_params)
                self.winner_xgb_params = wb.get("winner_xgb_params", self.winner_xgb_params)
            else:
                self.winner_model = wb

            if isinstance(mb, dict) and mb.get("version") == 2:
                self.margin_ridge = mb["margin_ridge"]
                self.margin_huber = mb["margin_huber"]
                self.margin_model = self.margin_ridge
                self.margin_weights = np.asarray(mb["margin_weights"], dtype=float)
                self.margin_scale = float(mb.get("margin_scale", 1.0))
                self.margin_intercept = float(mb.get("margin_intercept", 0.0))
                self.margin_residual_std = float(mb.get("margin_residual_std", 15.0))
            else:
                self.margin_model = mb

            self.cv_accuracy = float(meta.get("cv_accuracy", 0.0))
            self.cv_brier = float(meta.get("cv_brier", 0.0))
            self.cv_log_loss = float(meta.get("cv_log_loss", 0.0))
            self.cv_ece = float(meta.get("cv_ece", 0.0))
            self.cv_margin_rmse = float(meta.get("cv_margin_rmse", 0.0))
            self.cv_margin_mae = float(meta.get("cv_margin_mae", 0.0))
            self.feature_importance = meta.get("feature_importance", [])

            self.calibrator = None
            if meta.get("has_calibrator", False):
                self.calibrator = joblib.load(os.path.join(path, "team_calibrator.pkl"))
                if not callable(getattr(self.calibrator, "predict_proba", None)):
                    raise ValueError("Team metadata declares an invalid calibrator")
            self.is_trained = True
            return True
        except Exception as e:
            print(f"Could not load team models: {e}")
            return False


class PlayerPropModelTrainer:
    """
    Two-Stage Date-Aligned Player Prop Trainer:
    - Stage 1: Expected Minutes ensemble (Ridge + shallow XGBRegressor) trained with
               strict date-grouped walk-forward CV (OOF minutes injected into Stage 2).
    - Stage 2: Per-stat ensemble (Ridge + XGBRegressor + HistGradientBoostingRegressor)
               for Points, Rebounds, Assists, and 3-Pointers.
    - Uncertainty: Heteroscedastic OOF variance model + Negative Binomial (Points, Rebounds,
                   Assists, 3-Pointers) exact Over/Under probability estimation.
    """

    PROP_TYPES = ["Points", "Rebounds", "Assists", "3-Pointers"]
    STAT_MAP = {k: PROP_TO_STAT[k] for k in PROP_TYPES}
    COUNT_PROPS = {"Points", "Rebounds", "Assists", "3-Pointers"}

    def __init__(self, model_dir="data/models"):
        self.model_dir = model_dir
        self.minutes_features = list(PLAYER_MINUTES_FEATURES)
        self.minutes_ridge = None
        self.minutes_xgb = None
        self.minutes_weights = np.array([0.5, 0.5])
        self.minutes_cv_mae = 0.0

        self.models = {}            # prop_type -> bundle dict
        self.scalers = {}           # backward compatibility
        self.feature_columns = {}
        self.dispersion_models = {} # prop_type -> variance coefs
        self.prob_calibrators = {}  # prop_type -> Platt calibrator on OOF synthetic lines
        self.cv_scores = {}         # prop_type -> OOF MAE
        self.cv_rmse = {}           # prop_type -> OOF RMSE
        self.cv_ou_brier = {}       # prop_type -> OOF Over/Under Brier Score
        self.feature_importance = {}
        self.is_trained = {pt: False for pt in self.PROP_TYPES}

        # Default tuned hyperparameters per prop type (overridden by --tune)
        self.prop_hparams = {
            pt: {
                "ridge_alpha": 300.0,
                "xgb": {
                    "n_estimators": 220,
                    "learning_rate": 0.03,
                    "max_depth": 3,
                    "min_child_weight": 30,
                    "subsample": 0.7,
                    "colsample_bytree": 0.6,
                    "reg_alpha": 2.0,
                    "reg_lambda": 8.0,
                },
                "hgb": {
                    "max_iter": 180,
                    "learning_rate": 0.03,
                    "max_depth": 3,
                    "min_samples_leaf": 40,
                    "l2_regularization": 8.0,
                },
            }
            for pt in self.PROP_TYPES
        }

        # Dedicated heavily-regularized profile for low-count 3-Pointers
        self.prop_hparams["3-Pointers"] = {
            "ridge_alpha": 1500.0,
            "xgb": {
                "n_estimators": 160,
                "learning_rate": 0.02,
                "max_depth": 2,
                "min_child_weight": 60,
                "subsample": 0.7,
                "colsample_bytree": 0.6,
                "reg_alpha": 4.0,
                "reg_lambda": 20.0,
            },
            "hgb": {
                "max_iter": 140,
                "learning_rate": 0.02,
                "max_depth": 2,
                "min_samples_leaf": 60,
                "l2_regularization": 20.0,
            },
        }

    def _fit_minutes_pair(self, X_df, y_min):
        m_cols = [c for c in self.minutes_features if c in X_df.columns]
        mr = Pipeline([("sc", StandardScaler()), ("r", Ridge(alpha=150.0))]).fit(X_df[m_cols], y_min)
        mx = XGBRegressor(
            n_estimators=200, learning_rate=0.03, max_depth=3, min_child_weight=30,
            subsample=0.7, colsample_bytree=0.7, reg_alpha=2.0, reg_lambda=6.0,
            random_state=42, n_jobs=-1,
        ).fit(X_df[m_cols], y_min)
        return mr, mx, m_cols

    def _predict_minutes_pair(self, mr, mx, m_cols, X_df, weights=None):
        w = self.minutes_weights if weights is None else weights
        pr = mr.predict(X_df[m_cols])
        px = mx.predict(X_df[m_cols])
        return np.clip(w[0] * pr + w[1] * px, 1.0, 44.0)

    @staticmethod
    def _augment_with_minutes(X_df, pred_min):
        out = X_df.copy()
        out["pred_min"] = pred_min
        out["pred_min_x_rate_ewma"] = pred_min * out["per_min_ewma"].to_numpy(dtype=float)
        out["pred_min_x_rate_season"] = pred_min * out["per_min_season"].to_numpy(dtype=float)
        out["pred_min_x_rate_opp"] = out["pred_min_x_rate_ewma"] * out["opp_stat_allowed_rel"].to_numpy(dtype=float)
        return out

    def _fit_stage2_models(self, prop_type, X_tr, y_tr, hparams=None):
        hp = hparams or self.prop_hparams[prop_type]
        ridge = Pipeline([("sc", StandardScaler()), ("r", Ridge(alpha=hp["ridge_alpha"]))]).fit(X_tr, y_tr)
        xgb = XGBRegressor(**hp["xgb"], random_state=42, n_jobs=-1).fit(X_tr, y_tr)
        hgb = HistGradientBoostingRegressor(**hp["hgb"], random_state=42).fit(X_tr, y_tr)
        return ridge, xgb, hgb

    def _fit_ou_calibrator(self, prop_type, oof_y, oof_mu, oof_var, oof_season_avg, fold_ids=None):
        """
        Evaluate Over/Under probability calibration across realistic half-integer synthetic lines
        using nested expanding-window OOF validation. Uses temperature-only logit rescaling
        (fit_intercept=False) so extreme tails are softened without introducing an artificial
        Over/Under bias shift, and accepts calibration only if nested OOF Brier improves.
        """
        raw_probs, outcomes, line_folds = [], [], []
        if fold_ids is None:
            n_obs = len(oof_y)
            n_chunks = 5 if n_obs >= 100 else 1
            chunk_bounds = np.linspace(0, n_obs, n_chunks + 1, dtype=int)
            obs_folds = np.zeros(n_obs, dtype=int)
            for c_idx in range(n_chunks):
                obs_folds[chunk_bounds[c_idx]:chunk_bounds[c_idx + 1]] = c_idx
        else:
            obs_folds = np.asarray(fold_ids)

        # Use integer offsets around half-integer base_line so every synthetic line
        # is a realistic half-point sportsbook line (x.5) with zero integer-push bias.
        offsets = (-2.0, -1.0, 0.0, 1.0, 2.0) if prop_type == "Points" else (-1.0, 0.0, 1.0)
        for y_act, mu, var, savg, f_id in zip(oof_y, oof_mu, oof_var, oof_season_avg, obs_folds):
            base_line = np.floor(max(savg, 0.0)) + 0.5
            for off in offsets:
                line = base_line + off
                if line <= 0.0:
                    continue
                if abs(line - round(line)) < 1e-6 and y_act == line:
                    continue
                if prop_type in self.COUNT_PROPS:
                    p_over, _ = _negbin_over_under_probs(mu, var, line)
                else:
                    p_over, _ = _normal_over_under_probs(mu, np.sqrt(var), line)
                raw_probs.append(p_over)
                outcomes.append(1 if y_act > line else 0)
                line_folds.append(f_id)

        raw_probs = np.clip(np.asarray(raw_probs, dtype=float), 0.02, 0.98)
        outcomes = np.asarray(outcomes, dtype=int)
        line_folds = np.asarray(line_folds)
        raw_brier = float(brier_score_loss(outcomes, raw_probs))
        raw_ece = expected_calibration_error(outcomes, raw_probs)

        uniq_folds = sorted(np.unique(line_folds).tolist())
        if len(uniq_folds) < 2:
            return None, raw_brier, raw_ece

        nested_raw, nested_cal, nested_y = [], [], []
        for j in range(1, len(uniq_folds)):
            tr_m = line_folds < uniq_folds[j]
            te_m = line_folds == uniq_folds[j]
            if tr_m.sum() < 50 or te_m.sum() == 0 or len(np.unique(outcomes[tr_m])) < 2:
                continue
            cal_j = LogisticRegression(C=5.0, fit_intercept=False)
            cal_j.fit(logit(raw_probs[tr_m]).reshape(-1, 1), outcomes[tr_m])
            p_j = np.clip(cal_j.predict_proba(logit(raw_probs[te_m]).reshape(-1, 1))[:, 1], 0.02, 0.98)
            nested_raw.append(raw_probs[te_m])
            nested_cal.append(p_j)
            nested_y.append(outcomes[te_m])

        if not nested_y:
            return None, raw_brier, raw_ece

        ny = np.concatenate(nested_y)
        nr = np.concatenate(nested_raw)
        nc = np.concatenate(nested_cal)
        nest_raw_brier = float(brier_score_loss(ny, nr))
        nest_raw_ece = expected_calibration_error(ny, nr)
        nest_cal_brier = float(brier_score_loss(ny, nc))
        nest_cal_ece = expected_calibration_error(ny, nc)

        if nest_cal_brier < nest_raw_brier - 5e-5 and len(np.unique(outcomes)) == 2:
            cal = LogisticRegression(C=5.0, fit_intercept=False)
            cal.fit(logit(raw_probs).reshape(-1, 1), outcomes)
            return cal, nest_cal_brier, nest_cal_ece
        return None, nest_raw_brier, nest_raw_ece

    def tune_prop_hyperparameters(self, prop_type, X, y, y_min, game_dates, n_splits=5):
        """Tune Ridge alpha and XGB depth/reg per prop type on date-grouped walk-forward RMSE."""
        splits = date_grouped_walk_forward_splits(game_dates, n_splits=n_splits)
        # Pre-compute fold-safe minutes augmentation once
        fold_data = []
        for tr, te in splits:
            mr, mx, m_cols = self._fit_minutes_pair(X.iloc[tr], y_min[tr])
            pm_tr = self._predict_minutes_pair(mr, mx, m_cols, X.iloc[tr])
            pm_te = self._predict_minutes_pair(mr, mx, m_cols, X.iloc[te])
            fold_data.append((
                self._augment_with_minutes(X.iloc[tr], pm_tr), y[tr],
                self._augment_with_minutes(X.iloc[te], pm_te), y[te],
            ))
        y_oof = np.concatenate([fd[3] for fd in fold_data])

        best_ra, best_r_rmse = 300.0, float("inf")
        for alpha in (100.0, 300.0, 800.0, 1500.0):
            ps = [
                np.clip(
                    Pipeline([("sc", StandardScaler()), ("r", Ridge(alpha=alpha))]).fit(Xtr, ytr).predict(Xte),
                    0.0, None,
                )
                for Xtr, ytr, Xte, _ in fold_data
            ]
            rmse = float(root_mean_squared_error(y_oof, np.concatenate(ps)))
            if rmse < best_r_rmse:
                best_r_rmse, best_ra = rmse, alpha

        best_xgb = dict(self.prop_hparams[prop_type]["xgb"])
        best_x_rmse = float("inf")
        for n_est, lr, md, mcw, reg_l in (
            (180, 0.03, 3, 30, 8.0),
            (250, 0.025, 3, 40, 10.0),
            (200, 0.03, 2, 30, 8.0),
            (220, 0.025, 4, 50, 12.0),
        ):
            cand = {
                "n_estimators": n_est,
                "learning_rate": lr,
                "max_depth": md,
                "min_child_weight": mcw,
                "subsample": 0.7,
                "colsample_bytree": 0.6,
                "reg_alpha": 2.0,
                "reg_lambda": reg_l,
            }
            ps = [
                np.clip(XGBRegressor(**cand, random_state=42, n_jobs=-1).fit(Xtr, ytr).predict(Xte), 0.0, None)
                for Xtr, ytr, Xte, _ in fold_data
            ]
            rmse = float(root_mean_squared_error(y_oof, np.concatenate(ps)))
            if rmse < best_x_rmse:
                best_x_rmse, best_xgb = rmse, cand

        self.prop_hparams[prop_type]["ridge_alpha"] = best_ra
        self.prop_hparams[prop_type]["xgb"] = best_xgb
        print(f"  Tuned {prop_type}: Ridge alpha={best_ra} (RMSE={best_r_rmse:.3f}) | XGB depth={best_xgb['max_depth']} (RMSE={best_x_rmse:.3f})")

    def train_model(self, prop_type, X, y, y_min, game_dates, n_splits=5, tune=False):
        """Train Stage-1 minutes (shared) + Stage-2 prop ensemble + calibrated distribution."""
        print(f"Training {prop_type} prediction model (n={len(y)}, date-grouped walk-forward CV)...")
        if tune:
            self.tune_prop_hyperparameters(prop_type, X, y, y_min, game_dates, n_splits=n_splits)

        splits = date_grouped_walk_forward_splits(game_dates, n_splits=n_splits)

        # Evaluate Stage-1 minutes on first prop call (same player-games across all 4)
        oof_r, oof_x, oof_h, oof_y, oof_pvar, oof_savg = [], [], [], [], [], []
        oof_min_p, oof_min_y = [], []

        for tr, te in splits:
            mr, mx, m_cols = self._fit_minutes_pair(X.iloc[tr], y_min[tr])
            # Fit minutes blend weight on fold
            pm_tr = self._predict_minutes_pair(mr, mx, m_cols, X.iloc[tr])
            pm_te = self._predict_minutes_pair(mr, mx, m_cols, X.iloc[te])
            oof_min_p.append(pm_te)
            oof_min_y.append(y_min[te])

            Xtr_aug = self._augment_with_minutes(X.iloc[tr], pm_tr)
            Xte_aug = self._augment_with_minutes(X.iloc[te], pm_te)

            r_m, x_m, h_m = self._fit_stage2_models(prop_type, Xtr_aug, y[tr])
            oof_r.append(np.clip(r_m.predict(Xte_aug), 0.0, None))
            oof_x.append(np.clip(x_m.predict(Xte_aug), 0.0, None))
            oof_h.append(np.clip(h_m.predict(Xte_aug), 0.0, None))
            oof_y.append(y[te])
            oof_pvar.append(X.iloc[te]["season_std"].to_numpy(dtype=float) ** 2)
            oof_savg.append(X.iloc[te]["season_avg"].to_numpy(dtype=float))

        if self.minutes_cv_mae == 0.0:
            self.minutes_cv_mae = float(mean_absolute_error(np.concatenate(oof_min_y), np.concatenate(oof_min_p)))
            print(f"  Stage-1 Minutes Walk-Forward MAE: {self.minutes_cv_mae:.3f} min")

        fold_P = [np.column_stack([oof_r[k], oof_x[k], oof_h[k]]) for k in range(len(oof_y))]
        P_oof = np.vstack(fold_P)
        y_oof = np.concatenate(oof_y)
        pvar_oof = np.concatenate(oof_pvar)
        savg_oof = np.concatenate(oof_savg)

        # Strictly nested expanding-window OOF predictions for weights, dispersion, and O/U calibration
        nest_y_list, nest_mu_list, nest_var_list, nest_savg_list, nest_fid_list = [], [], [], [], []
        for k in range(1, len(fold_P)):
            P_pr = np.vstack(fold_P[:k])
            y_pr = np.concatenate(oof_y[:k])
            pv_pr = np.concatenate(oof_pvar[:k])
            w_k = _optimize_simplex_weights_rmse(P_pr, y_pr)
            mu_pr = np.clip(P_pr @ w_k, 0.0, None)
            disp_k = _fit_dispersion_model(y_pr, mu_pr, pv_pr)

            mu_k = np.clip(fold_P[k] @ w_k, 0.0, None)
            var_k = np.array([_predict_variance(disp_k, m, pv) for m, pv in zip(mu_k, oof_pvar[k])])
            nest_y_list.append(oof_y[k])
            nest_mu_list.append(mu_k)
            nest_var_list.append(var_k)
            nest_savg_list.append(oof_savg[k])
            nest_fid_list.append(np.full(len(oof_y[k]), k, dtype=int))

        weights = _optimize_simplex_weights_rmse(P_oof, y_oof)
        mu_oof = np.clip(P_oof @ weights, 0.0, None)
        disp = _fit_dispersion_model(y_oof, mu_oof, pvar_oof)

        if len(nest_y_list) >= 2:
            nest_y = np.concatenate(nest_y_list)
            nest_mu = np.concatenate(nest_mu_list)
            nest_var = np.concatenate(nest_var_list)
            nest_savg = np.concatenate(nest_savg_list)
            nest_fids = np.concatenate(nest_fid_list)
            mae = float(mean_absolute_error(nest_y, nest_mu))
            rmse = float(root_mean_squared_error(nest_y, nest_mu))
            naive_mae = float(mean_absolute_error(nest_y, nest_savg))
            ou_cal, ou_brier, ou_ece = self._fit_ou_calibrator(
                prop_type, nest_y, nest_mu, nest_var, nest_savg, fold_ids=nest_fids
            )
        else:
            var_oof = np.array([_predict_variance(disp, m, pv) for m, pv in zip(mu_oof, pvar_oof)])
            mae = float(mean_absolute_error(y_oof, mu_oof))
            rmse = float(root_mean_squared_error(y_oof, mu_oof))
            naive_mae = float(mean_absolute_error(y_oof, savg_oof))
            ou_cal, ou_brier, ou_ece = self._fit_ou_calibrator(prop_type, y_oof, mu_oof, var_oof, savg_oof)

        self.cv_scores[prop_type] = mae
        self.cv_rmse[prop_type] = rmse
        self.cv_ou_brier[prop_type] = ou_brier
        self.dispersion_models[prop_type] = disp
        self.prob_calibrators[prop_type] = ou_cal

        print(
            f"  Weights [Ridge, XGB, HGB]: {np.round(weights, 3).tolist()} | "
            f"Walk-Forward MAE={mae:.3f} (Naive={naive_mae:.3f}) | RMSE={rmse:.3f} | "
            f"O/U Brier={ou_brier:.4f} | O/U ECE={ou_ece:.4f}"
        )

        # Fit final Stage-1 minutes model (once) & final Stage-2 models on full data
        if self.minutes_ridge is None or self.minutes_xgb is None:
            self.minutes_ridge, self.minutes_xgb, m_cols = self._fit_minutes_pair(X, y_min)
            self.minutes_features = m_cols

        full_pred_min = self._predict_minutes_pair(self.minutes_ridge, self.minutes_xgb, self.minutes_features, X)
        X_full_aug = self._augment_with_minutes(X, full_pred_min)
        self.feature_columns[prop_type] = X_full_aug.columns.tolist()

        r_full, x_full, h_full = self._fit_stage2_models(prop_type, X_full_aug, y)
        self.models[prop_type] = {
            "version": 2,
            "ridge": r_full,
            "xgb": x_full,
            "hgb": h_full,
            "weights": weights,
            "dispersion": disp,
            "ou_calibrator": ou_cal,
            "hparams": self.prop_hparams[prop_type],
        }
        self.scalers[prop_type] = StandardScaler().fit(X_full_aug)
        self.feature_importance[prop_type] = sorted(
            [(c, float(v)) for c, v in zip(self.feature_columns[prop_type], x_full.feature_importances_)],
            key=lambda x: x[1],
            reverse=True,
        )
        self.is_trained[prop_type] = True
        print("  Top 3 features:")
        for feat, imp in self.feature_importance[prop_type][:3]:
            print(f"    {feat}: {imp:.3f}")

    def train_all_models(self, games_df, box_scores_df, min_prior_games=5, tune=False):
        """Build strictly point-in-time player datasets and train all 4 prop models."""
        from model.feature_store import build_player_training_datasets

        datasets = build_player_training_datasets(
            games_df, box_scores_df, prop_types=tuple(self.PROP_TYPES), min_prior_games=min_prior_games
        )
        for pt in self.PROP_TYPES:
            X, y, y_min, meta = datasets[pt]
            if X is not None and len(X) >= 100:
                self.train_model(pt, X, y, y_min, meta["game_date"].to_numpy(), tune=tune)
            else:
                print(f"  Insufficient data for {pt} (have {len(X) if X is not None else 0})")

    def predict(self, prop_type, features):
        """Predict conditional mean, calibrated std dev, and expected minutes for one player prop."""
        if not self.is_trained.get(prop_type, False):
            return None
        bundle = self.models[prop_type]
        if not isinstance(bundle, dict) or bundle.get("version") != 2:
            return None

        # Stage-1 expected minutes
        m_df = pd.DataFrame([{c: float(features.get(c, 0.0)) for c in self.minutes_features}])[self.minutes_features]
        pred_min = float(self._predict_minutes_pair(self.minutes_ridge, self.minutes_xgb, self.minutes_features, m_df)[0])

        # Stage-2 augmented feature vector
        aug = dict(features)
        per_min_ewma = float(features.get("per_min_ewma", 0.0))
        per_min_season = float(features.get("per_min_season", 0.0))
        opp_rel = float(features.get("opp_stat_allowed_rel", 1.0))
        aug["pred_min"] = pred_min
        aug["pred_min_x_rate_ewma"] = pred_min * per_min_ewma
        aug["pred_min_x_rate_season"] = pred_min * per_min_season
        aug["pred_min_x_rate_opp"] = aug["pred_min_x_rate_ewma"] * opp_rel

        cols = self.feature_columns[prop_type]
        X_df = pd.DataFrame([{c: float(aug.get(c, 0.0)) for c in cols}])[cols]
        w = bundle["weights"]
        p_r = float(bundle["ridge"].predict(X_df)[0])
        p_x = float(bundle["xgb"].predict(X_df)[0])
        p_h = float(bundle["hgb"].predict(X_df)[0])
        mean_pred = max(0.0, float(w[0] * p_r + w[1] * p_x + w[2] * p_h))

        p_var = float(features.get("season_std", mean_pred * 0.35)) ** 2
        pred_var = _predict_variance(bundle["dispersion"], mean_pred, p_var)
        std_pred = float(np.sqrt(pred_var))

        return {
            "predicted_value": mean_pred,
            "predicted_minutes": pred_min,
            "std_dev": std_pred,
            "variance": pred_var,
            "confidence": max(0.3, min(0.95, 1.0 - (std_pred / max(mean_pred + 1.0, 1.0)))),
        }

    def predict_over_under_prob(self, prop_type, features, line):
        """
        Compute calibrated Over & Under probabilities for a player prop line.
        Uses Negative Binomial for discrete count stats (Points, Rebounds, Assists, 3-Pointers)
        with optional nested-OOF temperature rescaling.
        """
        pred = self.predict(prop_type, features)
        if pred is None:
            return None

        mu = pred["predicted_value"]
        var = pred["variance"]
        if prop_type in self.COUNT_PROPS:
            p_over, p_under = _negbin_over_under_probs(mu, var, line)
        else:
            p_over, p_under = _normal_over_under_probs(mu, pred["std_dev"], line)

        cal = self.models[prop_type].get("ou_calibrator")
        if cal is not None:
            p_over = float(np.clip(cal.predict_proba([[logit(np.clip(p_over, 0.02, 0.98))]])[0, 1], 0.02, 0.98))
            p_under = 1.0 - p_over

        pred["over_prob"] = p_over
        pred["under_prob"] = p_under
        return pred

    def save_models(self, path=None):
        path = path or self.model_dir
        os.makedirs(path, exist_ok=True)
        for pt in self.PROP_TYPES:
            if self.is_trained.get(pt, False):
                prefix = pt.lower().replace("-", "")
                joblib.dump(self.models[pt], os.path.join(path, f"player_{prefix}_model.pkl"))
                joblib.dump(self.scalers[pt], os.path.join(path, f"player_{prefix}_scaler.pkl"))
                joblib.dump(self.feature_columns[pt], os.path.join(path, f"player_{prefix}_features.pkl"))

        joblib.dump({
            "minutes_ridge": self.minutes_ridge,
            "minutes_xgb": self.minutes_xgb,
            "minutes_weights": self.minutes_weights,
            "minutes_features": self.minutes_features,
            "minutes_cv_mae": self.minutes_cv_mae,
        }, os.path.join(path, "player_minutes_model.pkl"))

        joblib.dump({
            "version": 2,
            "cv_scores": self.cv_scores,
            "cv_rmse": self.cv_rmse,
            "cv_ou_brier": self.cv_ou_brier,
            "minutes_cv_mae": self.minutes_cv_mae,
            "feature_importance": self.feature_importance,
            "is_trained": self.is_trained,
            "trained_at": datetime.now().isoformat(),
        }, os.path.join(path, "player_model_metadata.pkl"))
        print(f"Player prop models saved to {path}")

    def load_models(self, path=None):
        path = path or self.model_dir
        try:
            meta = joblib.load(os.path.join(path, "player_model_metadata.pkl"))
            self.cv_scores = meta.get("cv_scores", {})
            self.cv_rmse = meta.get("cv_rmse", {})
            self.cv_ou_brier = meta.get("cv_ou_brier", {})
            self.minutes_cv_mae = float(meta.get("minutes_cv_mae", 0.0))
            self.feature_importance = meta.get("feature_importance", {})
            self.is_trained = meta.get("is_trained", {})

            min_path = os.path.join(path, "player_minutes_model.pkl")
            if os.path.exists(min_path):
                mb = joblib.load(min_path)
                self.minutes_ridge = mb["minutes_ridge"]
                self.minutes_xgb = mb["minutes_xgb"]
                self.minutes_weights = np.asarray(mb["minutes_weights"], dtype=float)
                self.minutes_features = mb["minutes_features"]

            for pt in self.PROP_TYPES:
                if self.is_trained.get(pt, False):
                    prefix = pt.lower().replace("-", "")
                    self.models[pt] = joblib.load(os.path.join(path, f"player_{prefix}_model.pkl"))
                    self.scalers[pt] = joblib.load(os.path.join(path, f"player_{prefix}_scaler.pkl"))
                    self.feature_columns[pt] = joblib.load(os.path.join(path, f"player_{prefix}_features.pkl"))
                    if isinstance(self.models[pt], dict):
                        self.dispersion_models[pt] = self.models[pt].get("dispersion")
                        self.prob_calibrators[pt] = self.models[pt].get("ou_calibrator")
            return True
        except Exception as e:
            print(f"Could not load player prop models: {e}")
            return False


def run_training_cycle(days_of_data=200, refresh_player_cache=True, tune=False):
    """Run periodic player cache refresh + full date-aligned model retraining."""
    from model.balldontlie_data import refresh_player_cache_from_recent_games
    from model.train_models import run_training

    if refresh_player_cache:
        try:
            updated = refresh_player_cache_from_recent_games(days=min(days_of_data, 7), force_refresh=True)
            print(f"Updated {updated} player season averages")
        except Exception as e:
            print(f"Player cache refresh skipped: {e}")
    return run_training(days_back=days_of_data, use_cache=True, tune=tune)


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Run NBA betting model training cycle")
    parser.add_argument("--days", type=int, default=200, help="Days of historical data (default: 200)")
    parser.add_argument("--no-cache-refresh", action="store_true", help="Skip refreshing player cache")
    parser.add_argument("--tune", action="store_true", help="Run walk-forward hyperparameter tuning")
    args = parser.parse_args()
    run_training_cycle(days_of_data=args.days, refresh_player_cache=not args.no_cache_refresh, tune=args.tune)
