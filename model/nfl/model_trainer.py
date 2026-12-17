"""
Signal A — pure NFL fundamentals ensemble.

Market prices are never inputs. Margin, total, and winner heads are fit with
week-grouped expanding walk-forward splits so games from the same week never
sit on both sides of a fold. Sample weights decay gently by season
(``0.85 ** (max_season - season)``).
"""
from datetime import datetime, timezone
import json
import os
import sys
import warnings

import joblib
import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import expit, logit
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import HuberRegressor, LogisticRegression, Ridge
from sklearn.metrics import log_loss
from sklearn.preprocessing import StandardScaler
from xgboost import XGBClassifier, XGBRegressor

_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

import config  # noqa: E402
from model.nfl.feature_store import NFL_SPREAD_FEATURES, NFL_TOTAL_FEATURES  # noqa: E402
from model.nfl.key_numbers import (  # noqa: E402
    DEFAULT_KEY_WEIGHTS,
    DEFAULT_MARGIN_STD,
    DEFAULT_TOTAL_STD,
    fit_margin_distribution,
    fit_total_distribution,
    moneyline_probs,
)

MARGIN_WINSOR = 28.0
TOTAL_WINSOR = (14.0, 76.0)
RIDGE_ALPHAS = (100.0, 300.0, 600.0, 1000.0, 1800.0)
HUBER_ALPHAS = (50.0, 150.0, 400.0)
LOGREG_C = (0.02, 0.05, 0.15, 0.4)
SEASON_DECAY = 0.85
_XGB_REG = dict(
    max_depth=2,
    min_child_weight=30,
    learning_rate=0.02,
    n_estimators=80,
    subsample=0.75,
    colsample_bytree=0.6,
    reg_alpha=5.0,
    reg_lambda=15.0,
    objective="reg:squarederror",
    random_state=42,
    n_jobs=1,
    tree_method="hist",
    verbosity=0,
)
_XGB_CLF = dict(_XGB_REG)
_XGB_CLF["objective"] = "binary:logistic"
_XGB_CLF["eval_metric"] = "logloss"
STATE_VERSION = 1


def week_grouped_walk_forward_splits(seasons, weeks, n_splits=5, min_train_frac=0.30):
    """Chronological expanding-window splits grouped by unique ``(season, week)``.

    No game from a validation week is ever included in that fold's training
    rows, and the two index sets are disjoint. Earlier weeks stay in train as
    the window expands.
    """
    seasons = np.asarray(seasons)
    weeks = np.asarray(weeks)
    if len(seasons) != len(weeks):
        raise ValueError("seasons and weeks must have the same length")
    if len(seasons) == 0:
        return []
    keys = seasons.astype(np.int64) * 100 + weeks.astype(np.int64)
    uniq = np.array(sorted(set(keys.tolist())), dtype=np.int64)
    if len(uniq) < 2:
        return []
    n_splits = int(n_splits)
    n_splits = max(1, min(n_splits, len(uniq) - 1))
    start = int(len(uniq) * float(min_train_frac))
    start = min(max(1, start), len(uniq) - 1)
    if len(uniq) - start < n_splits:
        start = max(1, len(uniq) - n_splits)
    bounds = np.round(np.linspace(start, len(uniq), n_splits + 1)).astype(int)
    splits = []
    for k in range(len(bounds) - 1):
        b0 = int(bounds[k])
        b1 = int(bounds[k + 1])
        if b1 <= b0 or b0 <= 0:
            continue
        tr_end = uniq[b0 - 1]
        te_end = uniq[min(b1, len(uniq)) - 1]
        tr = np.flatnonzero(keys <= tr_end)
        te = np.flatnonzero((keys > tr_end) & (keys <= te_end))
        if len(tr) and len(te):
            splits.append((tr, te))
    return splits


def expected_calibration_error(y_true, y_prob, n_bins=8):
    """Weighted expected calibration error on ``[0, 1]``."""
    y_true = np.asarray(y_true, dtype=float)
    y_prob = np.asarray(y_prob, dtype=float)
    mask = np.isfinite(y_true) & np.isfinite(y_prob)
    y_true = y_true[mask]
    y_prob = y_prob[mask]
    n = len(y_true)
    if n == 0:
        return 0.0
    bins = np.linspace(0.0, 1.0, int(n_bins) + 1)
    ece = 0.0
    for i in range(int(n_bins)):
        if i < n_bins - 1:
            in_bin = (y_prob >= bins[i]) & (y_prob < bins[i + 1])
        else:
            in_bin = (y_prob >= bins[i]) & (y_prob <= bins[i + 1])
        cnt = int(in_bin.sum())
        if cnt:
            ece += (cnt / n) * abs(float(y_true[in_bin].mean()) - float(y_prob[in_bin].mean()))
    return float(ece)


def season_recency_weights(seasons, decay=SEASON_DECAY):
    """``decay ** (max_season - season)``; the newest season in the vector weighs 1."""
    seasons = np.asarray(seasons, dtype=float)
    weights = np.ones(len(seasons), dtype=float)
    finite = np.isfinite(seasons)
    if not finite.any():
        return weights
    max_season = float(np.max(seasons[finite]))
    weights[finite] = decay ** (max_season - seasons[finite])
    return weights


def _logit(p):
    return logit(np.clip(np.asarray(p, dtype=float), 1e-4, 1.0 - 1e-4))


def _rmse(y_true, y_pred):
    err = np.asarray(y_true, dtype=float) - np.asarray(y_pred, dtype=float)
    return float(np.sqrt(np.mean(err ** 2)))


def _mae(y_true, y_pred):
    return float(np.mean(np.abs(np.asarray(y_true, dtype=float) - np.asarray(y_pred, dtype=float))))


def _optimize_simplex_weights(pred_matrix, y_true, objective="rmse"):
    """Non-negative weights summing to 1 minimizing OOF RMSE or log loss."""
    matrix = np.asarray(pred_matrix, dtype=float)
    y_true = np.asarray(y_true, dtype=float)
    k = matrix.shape[1]
    equal = np.ones(k) / k
    if k == 1 or len(y_true) < 5:
        return equal
    if objective == "logloss" and len(np.unique(y_true.astype(int))) < 2:
        return equal

    def obj(w):
        pred = matrix @ w
        if objective == "logloss":
            pred = np.clip(pred, 1e-5, 1.0 - 1e-5)
            return float(log_loss(y_true.astype(int), pred, labels=[0, 1]))
        return _rmse(y_true, pred)

    res = minimize(
        obj,
        x0=equal.copy(),
        bounds=[(0.0, 1.0)] * k,
        constraints={"type": "eq", "fun": lambda w: np.sum(w) - 1.0},
        method="SLSQP",
        options={"maxiter": 200, "ftol": 1e-10},
    )
    w = np.clip(res.x, 0.0, 1.0) if res.x is not None else equal.copy()
    if not np.isfinite(w).all() or w.sum() <= 0:
        return equal
    w = w / w.sum()
    try:
        if obj(w) > obj(equal) + 1e-8:
            return equal
    except ValueError:
        return equal
    return w


def _design_matrix(df, columns):
    data = np.zeros((len(df), len(columns)), dtype=float)
    for j, col in enumerate(columns):
        if col in df.columns:
            data[:, j] = pd.to_numeric(df[col], errors="coerce").to_numpy(dtype=float)
    return np.nan_to_num(data, nan=0.0, posinf=0.0, neginf=0.0)


def _meta_float(meta_df, name, default):
    if meta_df is None or name not in meta_df.columns:
        return np.full(len(meta_df), default, dtype=float)
    values = pd.to_numeric(meta_df[name], errors="coerce").to_numpy(dtype=float)
    return np.where(np.isfinite(values), values, default)


def _row_vector(features, columns):
    row = np.zeros((1, len(columns)), dtype=float)
    for j, col in enumerate(columns):
        value = features.get(col, 0.0) if isinstance(features, dict) else 0.0
        if value is None:
            value = 0.0
        try:
            value = float(value)
        except (TypeError, ValueError):
            value = 0.0
        if not np.isfinite(value):
            value = 0.0
        row[0, j] = value
    return row


def _new_regressor(kind, alpha, fit_intercept=True):
    if kind == "ridge":
        return Ridge(alpha=float(alpha), fit_intercept=bool(fit_intercept))
    return HuberRegressor(alpha=float(alpha), max_iter=250, epsilon=1.35, fit_intercept=bool(fit_intercept))


def _fit_scaled(kind, alpha, x_train, y_train, sample_weight, fit_intercept=True):
    """Standardize then fit. ``fit_intercept=False`` drops the constant term, so
    (on centred features) the model's mean prediction over training is zero."""
    scaler = StandardScaler()
    xs = scaler.fit_transform(x_train)
    model = _new_regressor(kind, alpha, fit_intercept=fit_intercept)
    model.fit(xs, y_train, sample_weight=sample_weight)
    return scaler, model


def _predict_scaled(pair, x):
    scaler, model = pair
    return np.asarray(model.predict(scaler.transform(x)), dtype=float)


def _positive_proba(model, x):
    proba = np.asarray(model.predict_proba(x), dtype=float)
    classes = [int(c) if float(c) in (0.0, 1.0) else c for c in list(model.classes_)]
    if 1 in classes:
        return proba[:, classes.index(1)]
    # Single-class fit: that class has probability 1.
    fill = 1.0 if classes and classes[0] == 1 else 0.0
    return np.full(len(x), fill, dtype=float)


def _make_xgb_reg():
    return XGBRegressor(**_XGB_REG)


def _make_xgb_clf():
    return XGBClassifier(**_XGB_CLF)


def _cache_scaled_folds(x, y, seasons, splits, y_transform):
    folds = []
    for tr, te in splits:
        scaler = StandardScaler()
        xtr = scaler.fit_transform(x[tr])
        xte = scaler.transform(x[te])
        folds.append({
            "tr": tr,
            "te": te,
            "xtr": xtr,
            "xte": xte,
            "ytr": y_transform(y[tr]),
            "wtr": season_recency_weights(seasons[tr]),
        })
    return folds


def _oof_scaled(kind, alpha, folds):
    pairs = []
    for fold in folds:
        model = _new_regressor(kind, alpha)
        model.fit(fold["xtr"], fold["ytr"], sample_weight=fold["wtr"])
        pairs.append((fold["te"], np.asarray(model.predict(fold["xte"]), dtype=float)))
    return pairs


def _concat_score(pairs, y):
    pred = np.concatenate([p for _, p in pairs])
    actual = np.concatenate([y[idx] for idx, _ in pairs])
    return _rmse(actual, pred)


def _tune_alpha(kind, alphas, folds, y):
    best_alpha, best_rmse = float(alphas[0]), float("inf")
    best_pairs = None
    for alpha in alphas:
        pairs = _oof_scaled(kind, alpha, folds)
        rmse = _concat_score(pairs, y)
        if rmse < best_rmse - 1e-9 or (abs(rmse - best_rmse) <= 1e-9 and alpha > best_alpha):
            best_alpha, best_rmse, best_pairs = float(alpha), float(rmse), pairs
    return best_alpha, best_rmse, best_pairs


def _nested_alpha_pairs(kind, alphas, folds, y):
    """Strictly nested alpha selection (no within-fit selection optimism).

    OOF predictions for fold ``i`` use the alpha with the lowest RMSE on folds
    ``0..i-1`` (fold 0 uses the middle grid alpha). The production alpha is the
    best across all folds. Returns ``(final_alpha, final_rmse, pairs, fold_alphas)``.
    """
    alphas = tuple(float(a) for a in alphas)
    default_alpha = alphas[len(alphas) // 2]
    cache = {alpha: _oof_scaled(kind, alpha, folds) for alpha in alphas}

    def best_on(fold_ids):
        fold_ids = list(fold_ids)
        best_alpha, best_rmse = None, float("inf")
        if not fold_ids:
            return default_alpha, float("nan")
        for alpha in alphas:
            rmse = _concat_score([cache[alpha][j] for j in fold_ids], y)
            if best_alpha is None or rmse < best_rmse - 1e-9 or (
                abs(rmse - best_rmse) <= 1e-9 and alpha > best_alpha
            ):
                best_alpha, best_rmse = alpha, float(rmse)
        return best_alpha, best_rmse

    pairs, fold_alphas = [], []
    for i in range(len(folds)):
        alpha_i = default_alpha if i == 0 else best_on(range(i))[0]
        fold_alphas.append(float(alpha_i))
        pairs.append(cache[alpha_i][i])
    final_alpha, final_rmse = best_on(range(len(folds)))
    return float(final_alpha), float(final_rmse), pairs, fold_alphas


def _xgb_reg_oof(x, y, seasons, splits, y_transform, base_margin=None):
    pairs = []
    for tr, te in splits:
        model = _make_xgb_reg()
        kwargs = {
            "sample_weight": season_recency_weights(seasons[tr]),
        }
        pred_kwargs = {}
        if base_margin is not None:
            kwargs["base_margin"] = np.asarray(base_margin[tr], dtype=float)
            pred_kwargs["base_margin"] = np.asarray(base_margin[te], dtype=float)
        model.fit(x[tr], y_transform(y[tr]), **kwargs)
        pairs.append((te, np.asarray(model.predict(x[te], **pred_kwargs), dtype=float)))
    return pairs


def _align_pairs(groups):
    """Stack component OOF columns that share validation indices."""
    anchor = groups[0]
    folded = []
    for i, (idx, _) in enumerate(anchor):
        cols = []
        for group in groups:
            idx_g, pred = group[i]
            if not np.array_equal(idx, idx_g):
                raise RuntimeError("Walk-forward folds are misaligned across ensemble members")
            cols.append(np.asarray(pred, dtype=float))
        folded.append((idx, np.column_stack(cols)))
    return folded


def _nested_regression_oof(n, folded, y):
    """Blend fold predictions with weights fit only on earlier folds.

    The first validation block uses equal weights (nothing earlier to fit on).
    Production weights are fit on every out-of-fold row.
    """
    oof = np.full(n, np.nan)
    if not folded:
        return oof, np.ones(1)
    k = folded[0][1].shape[1]
    for i, (idx, mat) in enumerate(folded):
        if i == 0:
            weights = np.ones(k) / k
        else:
            prior = np.vstack([folded[j][1] for j in range(i)])
            prior_y = np.concatenate([y[folded[j][0]] for j in range(i)])
            weights = _optimize_simplex_weights(prior, prior_y, objective="rmse")
        oof[idx] = mat @ weights
    all_mat = np.vstack([mat for _, mat in folded])
    all_y = np.concatenate([y[idx] for idx, _ in folded])
    production = _optimize_simplex_weights(all_mat, all_y, objective="rmse")
    return oof, production


def _fit_platt(probs, y):
    y = np.asarray(y, dtype=int)
    if len(y) < 30 or len(np.unique(y)) < 2:
        return None
    calibrator = LogisticRegression(C=1.0, solver="lbfgs", max_iter=500)
    calibrator.fit(_logit(probs).reshape(-1, 1), y)
    return calibrator


def _apply_platt(calibrator, probs):
    probs = np.clip(np.asarray(probs, dtype=float), 1e-4, 1.0 - 1e-4)
    if calibrator is None:
        return probs
    return np.asarray(calibrator.predict_proba(_logit(probs).reshape(-1, 1))[:, 1], dtype=float)


def _margin_win_prob(pred_margin, residual_std, key_weights):
    try:
        probs = moneyline_probs(float(pred_margin), float(residual_std), key_weights=key_weights)
        return float(probs["home_win"])
    except (ValueError, TypeError):
        return 0.5


def _safe_dist_margin(actual, predicted):
    mask = np.isfinite(actual) & np.isfinite(predicted)
    actual = np.asarray(actual, dtype=float)[mask]
    predicted = np.asarray(predicted, dtype=float)[mask]
    if len(actual) >= 50:
        try:
            return fit_margin_distribution(actual, predicted)
        except (ValueError, ArithmeticError):
            pass
    if len(actual) == 0:
        sigma = DEFAULT_MARGIN_STD
        rmse = None
        bias = 0.0
    else:
        resid = actual - predicted
        sigma = float(np.std(resid, ddof=1)) if len(actual) > 2 else DEFAULT_MARGIN_STD
        sigma = float(max(sigma, 1.0))
        rmse = float(np.sqrt(np.mean(resid ** 2)))
        bias = float(np.mean(resid))
    return {
        "residual_std": sigma,
        "key_weights": {int(k): float(v) for k, v in DEFAULT_KEY_WEIGHTS.items()},
        "bias": bias,
        "rmse": rmse,
        "n_games": int(len(actual)),
        "fallback": True,
    }


def _safe_dist_total(actual, predicted):
    mask = np.isfinite(actual) & np.isfinite(predicted)
    actual = np.asarray(actual, dtype=float)[mask]
    predicted = np.asarray(predicted, dtype=float)[mask]
    if len(actual) >= 50:
        try:
            return fit_total_distribution(actual, predicted)
        except (ValueError, ArithmeticError):
            pass
    if len(actual) == 0:
        sigma, rmse, bias = DEFAULT_TOTAL_STD, None, 0.0
    else:
        resid = actual - predicted
        sigma = float(max(np.std(resid, ddof=1) if len(actual) > 2 else DEFAULT_TOTAL_STD, 1.0))
        rmse = float(np.sqrt(np.mean(resid ** 2)))
        bias = float(np.mean(resid))
    return {
        "residual_std": sigma,
        "integer_weights": {},
        "bias": bias,
        "rmse": rmse,
        "n_games": int(len(actual)),
        "fallback": True,
    }


def _weight_dict(weights):
    if not weights:
        return {}
    return {int(float(k)): float(v) for k, v in dict(weights).items()}


def _jsonify(value):
    if isinstance(value, dict):
        return {str(k): _jsonify(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonify(v) for v in value]
    if isinstance(value, np.ndarray):
        return _jsonify(value.tolist())
    if isinstance(value, (np.floating, float)):
        value = float(value)
        return value if np.isfinite(value) else None
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.bool_, bool)):
        return bool(value)
    return value


def dump_json(path, payload):
    with open(path, "w", encoding="utf-8") as handle:
        json.dump(_jsonify(payload), handle, indent=2)
        handle.write("\n")


class NFLSignalATrainer:
    """Fundamentals-only margin, total, and winner ensembles."""

    def __init__(self, model_dir=None, verbose=True):
        self.model_dir = model_dir or config.NFL_MODEL_DIR
        self.verbose = verbose
        self.is_trained = False
        self.spread_columns = list(NFL_SPREAD_FEATURES)
        self.total_columns = list(NFL_TOTAL_FEATURES)
        self.margin_ridge = None
        self.margin_huber = None
        self.margin_xgb = None
        self.margin_weights = np.ones(4) / 4.0
        self.margin_dist = None
        self.total_ridge = None
        self.total_huber = None
        self.total_xgb = None
        self.total_weights = np.ones(3) / 3.0
        self.total_dist = None
        self.winner_lr = None
        self.winner_scaler = None
        self.winner_xgb = None
        self.winner_weights = np.ones(4) / 4.0
        self.winner_calibrator = None
        self.hyperparams = {}
        self.metrics = {}

    def _log(self, message):
        if self.verbose:
            print(message, flush=True)

    def fit(self, x_df, y_win, y_margin, y_total, meta_df):
        """Fit all three heads. Returns OOF predictions and an OOF metrics dict."""
        if len(x_df) != len(meta_df) or len(x_df) != len(y_margin) or len(x_df) != len(y_total):
            raise ValueError("X, targets, and meta_df must have the same number of rows")
        if "season" not in meta_df.columns or "week" not in meta_df.columns:
            raise ValueError("meta_df must include season and week")
        y_win = np.asarray(y_win, dtype=float)
        y_margin = np.asarray(y_margin, dtype=float)
        y_total = np.asarray(y_total, dtype=float)
        if "is_tie" in meta_df.columns:
            tie = pd.to_numeric(meta_df["is_tie"], errors="coerce").to_numpy(dtype=float)
            y_win = np.where(tie == 1, np.nan, y_win)
        seasons = _meta_float(meta_df, "season", np.nan)
        weeks = _meta_float(meta_df, "week", np.nan)
        if not np.isfinite(seasons).all() or not np.isfinite(weeks).all():
            raise ValueError("season and week must be finite on every row")
        elo_margin = _meta_float(meta_df, "elo_expected_margin", 0.0)
        elo_wp = np.clip(_meta_float(meta_df, "elo_win_prob", 0.5), 1e-4, 1.0 - 1e-4)
        x_spread = _design_matrix(x_df, self.spread_columns)
        x_total = _design_matrix(x_df, self.total_columns)
        n = len(x_df)
        splits = week_grouped_walk_forward_splits(seasons, weeks, n_splits=5, min_train_frac=0.30)
        if len(splits) < 2:
            raise RuntimeError("Need at least two week-grouped walk-forward folds to train Signal A")

        with warnings.catch_warnings():
            warnings.simplefilter("ignore", ConvergenceWarning)
            margin_oof, margin_weights = self._fit_margin(x_spread, y_margin, seasons, splits, elo_margin)
            total_oof, total_weights = self._fit_total(x_total, y_total, seasons, splits)
        self.margin_weights = margin_weights
        self.total_weights = total_weights
        # NOTE: ``margin_dist["bias"]`` (mean OOF residual) is DIAGNOSTIC ONLY and
        # is never added to ``pred_margin``: the 2020 (no-crowd) -> 2021+
        # home-field regime shift makes the pooled residual mean a poor
        # forward-looking correction.
        self.margin_dist = _safe_dist_margin(y_margin, margin_oof)
        self.total_dist = _safe_dist_total(y_total, total_oof)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", ConvergenceWarning)
            home_oof = self._fit_winner(
                x_spread, y_win, seasons, splits, elo_margin, elo_wp, margin_oof, y_margin=y_margin,
            )
        self._finalize_metrics(y_win, y_margin, y_total, margin_oof, total_oof, home_oof)
        self.is_trained = True
        self._log(
            "[signal A] OOF winner acc={acc:.1%} brier={brier:.4f} logloss={ll:.4f} ece={ece:.4f} | "
            "margin RMSE={mr:.2f} MAE={mm:.2f} | total RMSE={tr:.2f} MAE={tm:.2f}".format(
                acc=self.metrics.get("winner_accuracy") or 0.0,
                brier=self.metrics.get("winner_brier") or 0.0,
                ll=self.metrics.get("winner_log_loss") or 0.0,
                ece=self.metrics.get("winner_ece") or 0.0,
                mr=self.metrics.get("margin_rmse") or 0.0,
                mm=self.metrics.get("margin_mae") or 0.0,
                tr=self.metrics.get("total_rmse") or 0.0,
                tm=self.metrics.get("total_mae") or 0.0,
            )
        )
        oof = pd.DataFrame({
            "pred_margin": margin_oof,
            "pred_total": total_oof,
            "home_win_prob": home_oof,
            "away_win_prob": np.where(np.isfinite(home_oof), 1.0 - home_oof, np.nan),
        }, index=x_df.index)
        return {
            "oof": oof,
            "pred_margin": margin_oof,
            "pred_total": total_oof,
            "home_win_prob": home_oof,
            "metrics": dict(self.metrics),
            "margin_std": float(self.margin_dist["residual_std"]),
            "total_std": float(self.total_dist["residual_std"]),
            "margin_key_weights": _weight_dict(self.margin_dist.get("key_weights")),
            "total_key_weights": _weight_dict(self.total_dist.get("integer_weights")),
        }

    def _fit_margin(self, x, y, seasons, splits, elo_margin):
        self._log("[signal A] fitting margin ensemble")
        clip = lambda values: np.clip(np.asarray(values, dtype=float), -MARGIN_WINSOR, MARGIN_WINSOR)
        folds = _cache_scaled_folds(x, y, seasons, splits, clip)
        ridge_alpha, ridge_rmse, ridge_pairs, ridge_folds = _nested_alpha_pairs("ridge", RIDGE_ALPHAS, folds, y)
        huber_alpha, huber_rmse, huber_pairs, huber_folds = _nested_alpha_pairs("huber", HUBER_ALPHAS, folds, y)
        self.hyperparams["margin_ridge_fold_alphas"] = ridge_folds
        self.hyperparams["margin_huber_fold_alphas"] = huber_folds
        xgb_pairs = _xgb_reg_oof(x, y, seasons, splits, clip, base_margin=elo_margin)
        elo_pairs = [(idx, elo_margin[idx]) for idx, _ in ridge_pairs]
        folded = _align_pairs([ridge_pairs, huber_pairs, xgb_pairs, elo_pairs])
        oof, weights = _nested_regression_oof(len(y), folded, y)
        w_all = season_recency_weights(seasons)
        y_fit = clip(y)
        self.margin_ridge = _fit_scaled("ridge", ridge_alpha, x, y_fit, w_all)
        self.margin_huber = _fit_scaled("huber", huber_alpha, x, y_fit, w_all)
        self.margin_xgb = _make_xgb_reg()
        self.margin_xgb.fit(x, y_fit, sample_weight=w_all, base_margin=np.asarray(elo_margin, dtype=float))
        self.hyperparams["margin_ridge_alpha"] = ridge_alpha
        self.hyperparams["margin_huber_alpha"] = huber_alpha
        self._log(
            f"[signal A] margin ridge α={ridge_alpha:.0f} (RMSE {ridge_rmse:.2f}) "
            f"huber α={huber_alpha:.0f} (RMSE {huber_rmse:.2f}) "
            f"weights={np.round(weights, 3).tolist()}"
        )
        return oof, weights

    def _fit_total(self, x, y, seasons, splits):
        self._log("[signal A] fitting total ensemble")
        lo, hi = TOTAL_WINSOR
        clip = lambda values: np.clip(np.asarray(values, dtype=float), lo, hi)
        folds = _cache_scaled_folds(x, y, seasons, splits, clip)
        ridge_alpha, ridge_rmse, ridge_pairs, ridge_folds = _nested_alpha_pairs("ridge", RIDGE_ALPHAS, folds, y)
        huber_alpha, huber_rmse, huber_pairs, huber_folds = _nested_alpha_pairs("huber", HUBER_ALPHAS, folds, y)
        self.hyperparams["total_ridge_fold_alphas"] = ridge_folds
        self.hyperparams["total_huber_fold_alphas"] = huber_folds
        xgb_pairs = _xgb_reg_oof(x, y, seasons, splits, clip, base_margin=None)
        folded = _align_pairs([ridge_pairs, huber_pairs, xgb_pairs])
        oof, weights = _nested_regression_oof(len(y), folded, y)
        w_all = season_recency_weights(seasons)
        y_fit = clip(y)
        self.total_ridge = _fit_scaled("ridge", ridge_alpha, x, y_fit, w_all)
        self.total_huber = _fit_scaled("huber", huber_alpha, x, y_fit, w_all)
        self.total_xgb = _make_xgb_reg()
        self.total_xgb.fit(x, y_fit, sample_weight=w_all)
        self.hyperparams["total_ridge_alpha"] = ridge_alpha
        self.hyperparams["total_huber_alpha"] = huber_alpha
        self._log(
            f"[signal A] total ridge α={ridge_alpha:.0f} (RMSE {ridge_rmse:.2f}) "
            f"huber α={huber_alpha:.0f} (RMSE {huber_rmse:.2f}) "
            f"weights={np.round(weights, 3).tolist()}"
        )
        return oof, weights

    def _fit_winner(self, x, y_win, seasons, splits, elo_margin, elo_wp, margin_oof, y_margin=None):
        self._log("[signal A] fitting winner ensemble")
        valid = np.isfinite(y_win)
        y_bin = np.where(valid, y_win, 0.0)
        fold_idx = []
        for k, (tr, te) in enumerate(splits):
            tr_w = tr[valid[tr]]
            te_w = te[valid[te]]
            if len(tr_w) < 15 or len(te_w) == 0:
                continue
            scaler = StandardScaler()
            fold_idx.append({
                "k": k,
                "tr": tr_w,
                "te": te_w,
                "xtr": scaler.fit_transform(x[tr_w]),
                "xte": scaler.transform(x[te_w]),
                "ytr": y_bin[tr_w].astype(int),
                "wtr": season_recency_weights(seasons[tr_w]),
            })
        if len(fold_idx) < 2:
            raise RuntimeError("Not enough decisive games for the winner walk-forward")

        def _lr_oof(c_value):
            pairs = []
            for fold in fold_idx:
                if len(np.unique(fold["ytr"])) < 2:
                    pred = np.full(len(fold["te"]), float(np.mean(fold["ytr"])))
                else:
                    model = LogisticRegression(C=float(c_value), solver="lbfgs", max_iter=500)
                    model.fit(fold["xtr"], fold["ytr"], sample_weight=fold["wtr"])
                    pred = _positive_proba(model, fold["xte"])
                pairs.append((fold["te"], pred))
            return pairs

        # Strictly nested C: fold i uses the C with the best log loss on folds
        # 0..i-1 (fold 0 = middle grid C); production C uses every fold.
        c_cache = {float(c): _lr_oof(c) for c in LOGREG_C}
        default_c = float(LOGREG_C[len(LOGREG_C) // 2])

        def _best_c(fold_ids):
            fold_ids = list(fold_ids)
            best = (default_c, float("inf"))
            if not fold_ids:
                return best
            for c_value, pairs in c_cache.items():
                probs = np.clip(np.concatenate([pairs[j][1] for j in fold_ids]), 1e-5, 1 - 1e-5)
                actual = np.concatenate([y_bin[pairs[j][0]].astype(int) for j in fold_ids])
                if len(np.unique(actual)) < 2:
                    continue
                ll = float(log_loss(actual, probs, labels=[0, 1]))
                if ll < best[1]:
                    best = (float(c_value), ll)
            return best

        lr_pairs, fold_cs = [], []
        for i in range(len(fold_idx)):
            c_i = default_c if i == 0 else _best_c(range(i))[0]
            fold_cs.append(c_i)
            lr_pairs.append(c_cache[c_i][i])
        best_c, best_ll = _best_c(range(len(fold_idx)))
        self.hyperparams["winner_fold_C"] = fold_cs

        xgb_pairs = []
        for fold in fold_idx:
            model = _make_xgb_clf()
            base_tr = _logit(elo_wp[fold["tr"]])
            base_te = _logit(elo_wp[fold["te"]])
            if len(np.unique(fold["ytr"])) < 2:
                pred = np.full(len(fold["te"]), float(np.mean(fold["ytr"])))
            else:
                model.fit(
                    x[fold["tr"]], fold["ytr"],
                    sample_weight=fold["wtr"], base_margin=np.asarray(base_tr, dtype=float),
                )
                pred = np.asarray(
                    model.predict_proba(x[fold["te"]], base_margin=np.asarray(base_te, dtype=float))[:, 1],
                    dtype=float,
                )
            xgb_pairs.append((fold["te"], pred))

        elo_pairs = []
        implied_pairs = []
        for fold, (te, _) in zip(fold_idx, lr_pairs):
            # Fold-specific margin distribution fit only on earlier folds' OOF
            # margins (no peeking at this fold's residual spread).
            std, key_weights = DEFAULT_MARGIN_STD, DEFAULT_KEY_WEIGHTS
            if y_margin is not None and fold["k"] > 0:
                prior_rows = np.concatenate([splits[j][1] for j in range(fold["k"])])
                y_prior = np.asarray(y_margin, dtype=float)[prior_rows]
                m_prior = np.asarray(margin_oof, dtype=float)[prior_rows]
                ok = np.isfinite(y_prior) & np.isfinite(m_prior)
                if int(ok.sum()) >= 50:
                    dist = _safe_dist_margin(y_prior[ok], m_prior[ok])
                    std = float(dist["residual_std"])
                    key_weights = dist.get("key_weights") or DEFAULT_KEY_WEIGHTS
            elif y_margin is None:
                std = float(self.margin_dist["residual_std"])
                key_weights = self.margin_dist.get("key_weights")
            elo_pairs.append((te, elo_wp[te]))
            implied = np.array([
                _margin_win_prob(
                    margin_oof[i] if np.isfinite(margin_oof[i]) else elo_margin[i],
                    std,
                    key_weights,
                )
                for i in te
            ], dtype=float)
            implied_pairs.append((te, implied))
        folded = _align_pairs([lr_pairs, xgb_pairs, elo_pairs, implied_pairs])

        oof = np.full(len(y_win), np.nan)
        nested_p = []
        nested_y = []
        for i, (idx, mat) in enumerate(folded):
            if i == 0:
                weights = np.ones(mat.shape[1]) / mat.shape[1]
                calibrator = None
            else:
                prior = np.vstack([folded[j][1] for j in range(i)])
                prior_y = np.concatenate([y_bin[folded[j][0]].astype(int) for j in range(i)])
                weights = _optimize_simplex_weights(prior, prior_y, objective="logloss")
                raw_prior = np.clip(prior @ weights, 1e-4, 1 - 1e-4)
                calibrator = _fit_platt(raw_prior, prior_y)
            raw = np.clip(mat @ weights, 1e-4, 1 - 1e-4)
            calibrated = _apply_platt(calibrator, raw)
            oof[idx] = calibrated
            if i > 0:
                nested_p.append(calibrated)
                nested_y.append(y_bin[idx].astype(int))

        all_mat = np.vstack([mat for _, mat in folded])
        all_y = np.concatenate([y_bin[idx].astype(int) for idx, _ in folded])
        self.winner_weights = _optimize_simplex_weights(all_mat, all_y, objective="logloss")
        raw_all = np.clip(all_mat @ self.winner_weights, 1e-4, 1 - 1e-4)
        self.winner_calibrator = _fit_platt(raw_all, all_y)

        decisive = np.flatnonzero(valid)
        w_all = season_recency_weights(seasons[decisive])
        self.winner_scaler = StandardScaler()
        xs = self.winner_scaler.fit_transform(x[decisive])
        self.winner_lr = LogisticRegression(C=best_c, solver="lbfgs", max_iter=500)
        self.winner_lr.fit(xs, y_bin[decisive].astype(int), sample_weight=w_all)
        self.winner_xgb = _make_xgb_clf()
        self.winner_xgb.fit(
            x[decisive], y_bin[decisive].astype(int),
            sample_weight=w_all,
            base_margin=np.asarray(_logit(elo_wp[decisive]), dtype=float),
        )
        self.hyperparams["winner_C"] = best_c
        self._winner_nested = (nested_p, nested_y)
        self._log(
            f"[signal A] winner C={best_c} OOF logloss(raw LR)={best_ll:.4f} "
            f"weights={np.round(self.winner_weights, 3).tolist()}"
        )
        return oof

    def _finalize_metrics(self, y_win, y_margin, y_total, margin_oof, total_oof, home_oof):
        m_mask = np.isfinite(margin_oof) & np.isfinite(y_margin)
        t_mask = np.isfinite(total_oof) & np.isfinite(y_total)
        nested_p, nested_y = getattr(self, "_winner_nested", ([], []))
        if nested_p:
            probs = np.concatenate(nested_p)
            labels = np.concatenate(nested_y)
        else:
            w_mask = np.isfinite(home_oof) & np.isfinite(y_win)
            probs = home_oof[w_mask]
            labels = y_win[w_mask]
        metrics = {
            "n_games": int(len(y_margin)),
            "margin_n": int(m_mask.sum()),
            "margin_rmse": _rmse(y_margin[m_mask], margin_oof[m_mask]) if m_mask.any() else None,
            "margin_mae": _mae(y_margin[m_mask], margin_oof[m_mask]) if m_mask.any() else None,
            "total_n": int(t_mask.sum()),
            "total_rmse": _rmse(y_total[t_mask], total_oof[t_mask]) if t_mask.any() else None,
            "total_mae": _mae(y_total[t_mask], total_oof[t_mask]) if t_mask.any() else None,
            "margin_weights": [float(v) for v in self.margin_weights],
            "total_weights": [float(v) for v in self.total_weights],
            "winner_weights": [float(v) for v in self.winner_weights],
            "margin_std": float(self.margin_dist["residual_std"]),
            "total_std": float(self.total_dist["residual_std"]),
            "hyperparams": dict(self.hyperparams),
        }
        if len(labels):
            probs = np.clip(probs, 1e-4, 1 - 1e-4)
            metrics.update({
                "winner_n": int(len(labels)),
                "winner_accuracy": float(np.mean((probs >= 0.5) == (labels >= 0.5))),
                "winner_brier": float(np.mean((probs - labels) ** 2)),
                "winner_log_loss": float(log_loss(labels.astype(int), probs, labels=[0, 1])),
                "winner_ece": expected_calibration_error(labels, probs),
            })
        self.metrics = metrics

    def predict_row(self, features_dict, elo_expected_margin=None, elo_win_prob=None):
        """Point prediction for one matchup. Market odds are not read."""
        if not self.is_trained:
            raise RuntimeError("NFLSignalATrainer is not trained")
        features = features_dict or {}
        if elo_expected_margin is None:
            elo_expected_margin = features.get("elo_expected_margin", 0.0)
        if elo_win_prob is None:
            elo_win_prob = features.get("elo_win_prob", 0.5)
        try:
            elo_m = float(0.0 if elo_expected_margin is None else elo_expected_margin)
        except (TypeError, ValueError):
            elo_m = 0.0
        if not np.isfinite(elo_m):
            elo_m = 0.0
        try:
            elo_p = float(0.5 if elo_win_prob is None else elo_win_prob)
        except (TypeError, ValueError):
            elo_p = 0.5
        if not np.isfinite(elo_p):
            elo_p = 0.5
        elo_p = float(np.clip(elo_p, 1e-4, 1.0 - 1e-4))

        x_spread = _row_vector(features, self.spread_columns)
        x_total = _row_vector(features, self.total_columns)
        margin_parts = np.array([
            float(_predict_scaled(self.margin_ridge, x_spread)[0]),
            float(_predict_scaled(self.margin_huber, x_spread)[0]),
            float(self.margin_xgb.predict(x_spread, base_margin=np.array([elo_m], dtype=float))[0]),
            elo_m,
        ], dtype=float)
        total_parts = np.array([
            float(_predict_scaled(self.total_ridge, x_total)[0]),
            float(_predict_scaled(self.total_huber, x_total)[0]),
            float(self.total_xgb.predict(x_total)[0]),
        ], dtype=float)
        pred_margin = float(np.dot(self.margin_weights, margin_parts))
        pred_total = float(np.dot(self.total_weights, total_parts))
        margin_std = float(self.margin_dist["residual_std"])
        total_std = float(self.total_dist["residual_std"])
        margin_weights = _weight_dict(self.margin_dist.get("key_weights"))
        total_weights = _weight_dict(self.total_dist.get("integer_weights"))

        x_scaled = self.winner_scaler.transform(x_spread)
        p_lr = float(_positive_proba(self.winner_lr, x_scaled)[0])
        p_xgb = float(self.winner_xgb.predict_proba(
            x_spread, base_margin=np.array([float(_logit(elo_p))], dtype=float),
        )[0, 1])
        p_implied = _margin_win_prob(pred_margin, margin_std, margin_weights)
        raw = float(np.dot(self.winner_weights, np.array([p_lr, p_xgb, elo_p, p_implied], dtype=float)))
        home = float(_apply_platt(self.winner_calibrator, np.array([raw]))[0])
        home = float(np.clip(home, 1e-4, 1.0 - 1e-4))
        return {
            "pred_margin": pred_margin,
            "pred_total": pred_total,
            "home_win_prob": home,
            "away_win_prob": float(1.0 - home),
            "margin_std": margin_std,
            "total_std": total_std,
            "margin_key_weights": margin_weights,
            "total_key_weights": total_weights,
        }

    def save(self, model_dir=None):
        directory = model_dir or self.model_dir
        os.makedirs(directory, exist_ok=True)
        state = {
            "version": STATE_VERSION,
            "spread_columns": self.spread_columns,
            "total_columns": self.total_columns,
            "margin_ridge": self.margin_ridge,
            "margin_huber": self.margin_huber,
            "margin_xgb": self.margin_xgb,
            "margin_weights": np.asarray(self.margin_weights, dtype=float),
            "margin_dist": self.margin_dist,
            "total_ridge": self.total_ridge,
            "total_huber": self.total_huber,
            "total_xgb": self.total_xgb,
            "total_weights": np.asarray(self.total_weights, dtype=float),
            "total_dist": self.total_dist,
            "winner_lr": self.winner_lr,
            "winner_scaler": self.winner_scaler,
            "winner_xgb": self.winner_xgb,
            "winner_weights": np.asarray(self.winner_weights, dtype=float),
            "winner_calibrator": self.winner_calibrator,
            "hyperparams": self.hyperparams,
            "metrics": self.metrics,
        }
        model_path = os.path.join(directory, "nfl_signal_a.joblib")
        joblib.dump(state, model_path, compress=3)
        dump_json(os.path.join(directory, "nfl_signal_a_metadata.json"), {
            "model": "nfl_signal_a",
            "trained_at": datetime.now(timezone.utc).isoformat(),
            "hyperparams": self.hyperparams,
            "metrics": self.metrics,
            "margin_distribution": self.margin_dist,
            "total_distribution": self.total_dist,
            "spread_features": self.spread_columns,
            "total_features": self.total_columns,
        })
        self.model_dir = directory
        return model_path

    @classmethod
    def load(cls, model_dir=None):
        directory = model_dir or config.NFL_MODEL_DIR
        path = os.path.join(directory, "nfl_signal_a.joblib")
        if not os.path.exists(path):
            raise FileNotFoundError(
                f"NFL Signal A model not found at {path}. Train it with model/nfl/train_models.py."
            )
        state = joblib.load(path)
        model = cls(model_dir=directory, verbose=False)
        for key, value in state.items():
            if key == "version":
                continue
            setattr(model, key, value)
        model.margin_weights = np.asarray(model.margin_weights, dtype=float)
        model.total_weights = np.asarray(model.total_weights, dtype=float)
        model.winner_weights = np.asarray(model.winner_weights, dtype=float)
        model.is_trained = True
        return model
