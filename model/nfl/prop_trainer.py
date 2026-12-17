"""
Calibrated distributional NFL player-prop trainer (Phase 2, Milestone 2B).

One coherent monotonic distributional model per market in
``NFL_PROP_TYPES``:

* Passing Yards        -> ``student_t_pos`` (heteroskedastic Student-t)
* Rushing Yards        -> ``hurdle_gamma``  (P(y>0) x Gamma positive part)
* Receiving Yards      -> ``hurdle_gamma``
* Receptions           -> ``negbin``        (NegBin / exact Poisson)
* Passing TDs          -> ``negbin``
* Anytime TD           -> ``binary_td``     (calibrated Bernoulli)

All blend weights, dispersion/shape/df parameters and probability
calibrators are fit ONLY on strictly chronological expanding inner-OOF
predictions (week-grouped walk-forward folds inside the training seasons,
mirroring Phase 1 ``model.nfl.model_trainer``).  Random KFold and in-sample
residual fitting are never used.  Production artifacts land in
``data/models/nfl/props/`` (``prop_models.joblib`` + ``prop_metadata.json``)
and never touch the Phase 1 signal models.
"""
from datetime import datetime, timezone
import argparse
import math
import os
import sys
import warnings

import joblib
import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar
from scipy.special import gammaln, logit
from scipy import stats as _stats
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression, PoissonRegressor, Ridge
from sklearn.metrics import log_loss as _sk_log_loss
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

import config  # noqa: E402
from model.nfl.espn_props import NFL_PROP_TYPES  # noqa: E402
from model.nfl.model_trainer import (  # noqa: E402
    dump_json,
    expected_calibration_error,
    week_grouped_walk_forward_splits,
)
from model.nfl.prop_feature_store import (  # noqa: E402
    PROP_ELIGIBILITY_COLUMNS,
    PROP_FEATURE_COLUMNS,
    PROP_TARGET_COLUMNS,
)
from model.nfl.prop_predictor import _apply_platt as _apply_calibrator  # noqa: E402

RANDOM_STATE = 42
STATE_VERSION = 1

DISTRIBUTION_BY_PROP = {
    "Passing Yards": "student_t_pos",
    "Rushing Yards": "hurdle_gamma",
    "Receiving Yards": "hurdle_gamma",
    "Receptions": "negbin",
    "Passing TDs": "negbin",
    "Anytime TD": "binary_td",
}

_PASSING_PROPS = ("Passing Yards", "Passing TDs")
_POSITION_BUCKETS = ("QB", "RB", "WR", "TE")


def default_prop_model_dir():
    return os.path.join(config.NFL_MODEL_DIR, "props")


# ---------------------------------------------------------------------------
# Data helpers
# ---------------------------------------------------------------------------
def _design(df, columns):
    data = np.zeros((len(df), len(columns)), dtype=float)
    for j, col in enumerate(columns):
        if col in df.columns:
            data[:, j] = pd.to_numeric(df[col], errors="coerce").to_numpy(dtype=float)
    return np.nan_to_num(data, nan=0.0, posinf=0.0, neginf=0.0)


def _numeric(df, col, default=0.0):
    if col in df.columns:
        values = pd.to_numeric(df[col], errors="coerce").to_numpy(dtype=float)
        return np.where(np.isfinite(values), values, default)
    return np.full(len(df), default, dtype=float)


def population_mask(df, prop_type):
    """Pre-game population filter for one prop type (strictly pre-game)."""
    n = len(df)
    elig_col = PROP_ELIGIBILITY_COLUMNS[prop_type]
    if elig_col in df.columns:
        elig = pd.to_numeric(df[elig_col], errors="coerce").fillna(0).to_numpy(dtype=float)
        mask = elig == 1.0
    else:
        mask = np.ones(n, dtype=bool)
    if prop_type in _PASSING_PROPS:
        starting = _numeric(df, "is_starting_qb", 0.0)
        mask &= starting == 1.0
    return mask


def _splits_for(seasons, weeks):
    try:
        return week_grouped_walk_forward_splits(seasons, weeks, n_splits=5, min_train_frac=0.30)
    except Exception:
        return []


def _assemble(folded, n, col=0):
    out = np.full(n, np.nan)
    for idx, mat in folded:
        out[idx] = np.asarray(mat, dtype=float)[:, col] if mat.ndim == 2 else mat
    return out


def _rmse(y, p):
    return float(np.sqrt(np.mean((np.asarray(y, float) - np.asarray(p, float)) ** 2)))


def _mae(y, p):
    return float(np.mean(np.abs(np.asarray(y, float) - np.asarray(p, float))))


def _r2(y, p):
    y = np.asarray(y, float)
    p = np.asarray(p, float)
    ss_res = float(np.sum((y - p) ** 2))
    ss_tot = float(np.sum((y - np.mean(y)) ** 2))
    return float(1.0 - ss_res / ss_tot) if ss_tot > 0 else None


def _optimize_weights(pred_matrix, y_true, objective="rmse"):
    matrix = np.asarray(pred_matrix, dtype=float)
    y_true = np.asarray(y_true, dtype=float)
    k = matrix.shape[1]
    equal = np.ones(k) / k
    if k == 1 or len(y_true) < 5:
        return equal

    def obj(w):
        pred = matrix @ w
        if objective == "logloss":
            pred = np.clip(pred, 1e-5, 1.0 - 1e-5)
            if len(np.unique(y_true.astype(int))) < 2:
                return 0.0
            return float(_sk_log_loss(y_true.astype(int), pred, labels=[0, 1]))
        return _rmse(y_true, pred)

    from scipy.optimize import minimize

    res = minimize(
        obj, x0=equal.copy(), bounds=[(0.0, 1.0)] * k,
        constraints={"type": "eq", "fun": lambda w: np.sum(w) - 1.0},
        method="SLSQP", options={"maxiter": 200, "ftol": 1e-10},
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


def _nested_blend(folded, y, objective="rmse"):
    """Blend with weights fit only on earlier folds; production weights on all OOF.

    ``folded`` is a list of (val_idx, matrix) sharing validation indices.
    Returns (oof_array, production_weights).
    """
    y = np.asarray(y, dtype=float)
    n = len(y)
    oof = np.full(n, np.nan)
    if not folded:
        return oof, None
    k = folded[0][1].shape[1]

    def _obj_weights(mat, yv):
        if objective == "logloss":
            return _optimize_weights(mat, yv.astype(int), objective="logloss")
        return _optimize_weights(mat, yv, objective="rmse")

    for i, (idx, mat) in enumerate(folded):
        if i == 0:
            weights = np.ones(k) / k
        else:
            prior = np.vstack([folded[j][1] for j in range(i)])
            prior_y = np.concatenate([y[folded[j][0]] for j in range(i)])
            weights = _obj_weights(prior, prior_y)
        oof[idx] = mat @ weights
    all_mat = np.vstack([mat for _, mat in folded])
    all_y = np.concatenate([y[idx] for idx, _ in folded])
    production = _obj_weights(all_mat, all_y)
    return oof, production


def _fit_platt(probs, y):
    y = np.asarray(y, dtype=int)
    if len(y) < 30 or len(np.unique(y)) < 2:
        return None
    calibrator = LogisticRegression(C=1.0, solver="lbfgs", max_iter=500)
    calibrator.fit(logit(np.clip(np.asarray(probs, float), 1e-4, 1 - 1e-4)).reshape(-1, 1), y)
    return calibrator


# ---------------------------------------------------------------------------
# Base learners (deterministic, clean StandardScaler pipelines)
# ---------------------------------------------------------------------------
def _ridge_pipe(alpha=10.0):
    return Pipeline([("scaler", StandardScaler()), ("m", Ridge(alpha=float(alpha)))])


def _lr_pipe(C=1.0):
    return Pipeline([
        ("scaler", StandardScaler()),
        ("m", LogisticRegression(C=float(C), solver="lbfgs", max_iter=500)),
    ])


def _poisson_pipe(alpha=1.0):
    return Pipeline([
        ("scaler", StandardScaler()),
        ("m", PoissonRegressor(alpha=float(alpha), max_iter=300)),
    ])


def _hgb_reg(loss="squared_error"):
    return HistGradientBoostingRegressor(
        loss=loss, max_iter=150, max_depth=4, min_samples_leaf=30,
        l2_regularization=1.0, random_state=RANDOM_STATE, early_stopping=False,
    )


def _hgb_clf():
    return HistGradientBoostingClassifier(
        max_iter=150, max_depth=4, min_samples_leaf=30,
        l2_regularization=1.0, random_state=RANDOM_STATE, early_stopping=False,
    )


def _proba(model, x):
    proba = np.asarray(model.predict_proba(x), dtype=float)
    classes = [int(c) if float(c) in (0.0, 1.0) else c for c in list(model.classes_)]
    if 1 in classes:
        return proba[:, classes.index(1)]
    fill = 1.0 if classes and classes[0] == 1 else 0.0
    return np.full(len(x), fill, dtype=float)


# ---------------------------------------------------------------------------
# MLE helpers (fit strictly on OOF predictions)
# ---------------------------------------------------------------------------
def _fit_student_t_df(z):
    z = np.asarray(z, dtype=float)
    z = z[np.isfinite(z)]
    if len(z) < 30:
        return 8.0

    def nll(df):
        return float(-np.sum(_stats.t.logpdf(z, df)))

    try:
        res = minimize_scalar(nll, bounds=(4.0, 60.0), method="bounded")
        df = float(res.x)
    except Exception:
        return 8.0
    if not np.isfinite(df):
        return 8.0
    return float(min(max(df, 4.0), 60.0))


def _fit_gamma_shape(y_values, mu_values):
    y_values = np.asarray(y_values, dtype=float)
    mu_values = np.asarray(mu_values, dtype=float)
    ok = np.isfinite(y_values) & np.isfinite(mu_values) & (y_values > 0) & (mu_values > 0)
    y_values, mu_values = y_values[ok], mu_values[ok]
    if len(y_values) < 30:
        return None
    log_y = np.log(y_values)
    log_mu = np.log(mu_values)

    def nll(k):
        # theta_i = mu_i / k ; logpdf = (k-1)ln y - y/theta - k ln theta - lnGamma(k)
        ll = (k - 1.0) * log_y - y_values * k / mu_values - k * (log_mu - math.log(k)) - float(gammaln(k))
        return float(-np.sum(ll))

    try:
        res = minimize_scalar(nll, bounds=(0.05, 50.0), method="bounded")
        k = float(res.x)
    except Exception:
        return None
    if not np.isfinite(k):
        return None
    return float(min(max(k, 0.05), 50.0))


def _fit_student_t_scale_df(z):
    """Joint MLE for (scale_mult, df) on standardized OOF residuals z."""
    z = np.asarray(z, dtype=float)
    z = z[np.isfinite(z)]
    if len(z) < 30:
        return 1.0, 8.0
    from scipy.optimize import minimize

    def nll(params):
        log_scale, log_df = float(params[0]), float(params[1])
        scale = math.exp(log_scale)
        df = math.exp(log_df)
        vals = _stats.t.logpdf(z, df, loc=0.0, scale=scale)
        if not np.isfinite(vals).all():
            return 1e18
        return float(-np.sum(vals))

    try:
        res = minimize(
            nll, x0=np.array([0.0, math.log(8.0)]),
            bounds=[(math.log(0.3), math.log(3.0)), (math.log(4.0), math.log(60.0))],
            method="L-BFGS-B",
        )
        scale_mult = float(math.exp(float(res.x[0])))
        df = float(math.exp(float(res.x[1])))
    except Exception:
        return 1.0, _fit_student_t_df(z)
    if not (np.isfinite(scale_mult) and np.isfinite(df)):
        return 1.0, _fit_student_t_df(z)
    return float(min(max(scale_mult, 0.3), 3.0)), float(min(max(df, 4.0), 60.0))


def _gamma_power_shape(mu_values, k_bucket, beta, ref_mu):
    mu_values = np.asarray(mu_values, dtype=float)
    if ref_mu is None or not np.isfinite(ref_mu) or ref_mu <= 0:
        return np.clip(np.full(mu_values.shape, float(k_bucket), dtype=float), 0.5, 15.0)
    ratio = np.clip(mu_values, 1e-9, None) / float(ref_mu)
    return np.clip(float(k_bucket) * ratio ** float(beta), 0.5, 15.0)


def _fit_gamma_power_law(y_values, mu_values, ref_mu=None):
    """MLE (k_bucket, beta) with k(mu)=clip(k*(mu/ref)**beta,0.5,15).

    ``ref_mu`` defaults to median(mu) over the (positive) fit rows; callers
    fitting per-bucket shapes pass the global median so k_bucket is the
    shape at that common reference.  Returns (k_bucket, beta, ref_mu).
    """
    y_values = np.asarray(y_values, dtype=float)
    mu_values = np.asarray(mu_values, dtype=float)
    ok = np.isfinite(y_values) & np.isfinite(mu_values) & (y_values > 0) & (mu_values > 0)
    y_values, mu_values = y_values[ok], mu_values[ok]
    if len(y_values) < 30:
        return None, 0.0, (float(ref_mu) if ref_mu is not None else None)
    if ref_mu is None or not np.isfinite(ref_mu) or ref_mu <= 0:
        ref = float(np.median(mu_values))
    else:
        ref = float(ref_mu)
    k0 = _fit_gamma_shape(y_values, mu_values) or 2.0
    k0 = float(min(max(k0, 0.5), 15.0))
    log_y = np.log(y_values)
    log_mu = np.log(mu_values)
    log_ref = math.log(ref)

    def nll(params):
        log_k, beta = float(params[0]), float(params[1])
        k_ref = math.exp(log_k)
        k_i = np.clip(k_ref * np.exp(beta * (log_mu - log_ref)), 0.5, 15.0)
        ll = ((k_i - 1.0) * log_y - y_values * k_i / mu_values
              - k_i * (log_mu - np.log(k_i)) - gammaln(k_i))
        if not np.isfinite(ll).all():
            return 1e18
        return float(-np.sum(ll))

    from scipy.optimize import minimize

    try:
        res = minimize(
            nll, x0=np.array([math.log(k0), 0.0]),
            bounds=[(math.log(0.5), math.log(15.0)), (-1.5, 2.5)],
            method="L-BFGS-B",
        )
        k_bucket = float(math.exp(float(res.x[0])))
        beta = float(res.x[1])
        # Fall back to constant shape if the power law does not improve NLL.
        if not np.isfinite(k_bucket) or not np.isfinite(beta) or nll(res.x) > nll(np.array([math.log(k0), 0.0])) + 1e-6:
            return k0, 0.0, ref
    except Exception:
        return k0, 0.0, ref
    return float(min(max(k_bucket, 0.5), 15.0)), float(beta), ref


def _fit_negbin_r(y_values, mu_values):
    """MLE dispersion r on OOF counts; None (exact Poisson) when var <= mean or r > 500."""
    y_values = np.asarray(y_values, dtype=float)
    mu_values = np.asarray(mu_values, dtype=float)
    ok = np.isfinite(y_values) & np.isfinite(mu_values)
    y_values, mu_values = y_values[ok], np.clip(mu_values[ok], 1e-6, None)
    if len(y_values) < 30:
        return None
    if float(np.var(y_values)) <= float(np.mean(y_values)):
        return None

    def nll(log_r):
        r = math.exp(float(log_r))
        p_param = r / (r + mu_values)
        return float(-np.sum(_stats.nbinom.logpmf(y_values, r, p_param)))

    try:
        res = minimize_scalar(nll, bounds=(math.log(0.05), math.log(2000.0)), method="bounded")
        r = float(math.exp(float(res.x)))
    except Exception:
        return None
    if not np.isfinite(r) or r > 500.0:
        return None
    return float(r)


def _jsonable(value):
    if isinstance(value, dict):
        return {str(k): _jsonable(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_jsonable(v) for v in value]
    if isinstance(value, np.ndarray):
        return _jsonable(value.tolist())
    if isinstance(value, (np.floating, float)):
        out = float(value)
        return out if math.isfinite(out) else None
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.bool_, bool)):
        return bool(value)
    return value


# ---------------------------------------------------------------------------
# Trainer
# ---------------------------------------------------------------------------
class NFLPropModelTrainer:
    """One distributional model per NFL prop type, OOF-calibrated."""

    def __init__(self, model_dir=None, verbose=True):
        self.model_dir = model_dir or default_prop_model_dir()
        self.verbose = bool(verbose)
        self.bundles = {}
        self.metrics = {}
        self.training_seasons = []
        self.is_trained = False

    def _log(self, message):
        if self.verbose:
            print(message, flush=True)

    def fit(self, df):
        if df is None or len(df) == 0:
            raise ValueError("Training dataframe is empty")
        seasons_present = sorted({int(s) for s in _numeric(df, "season", np.nan) if np.isfinite(s)})
        self.training_seasons = seasons_present
        self.bundles, self.metrics = {}, {}
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", ConvergenceWarning)
            warnings.simplefilter("ignore", UserWarning)
            for prop_type in NFL_PROP_TYPES:
                self._fit_prop(df, prop_type)
        self.is_trained = True
        return self.metrics

    def _prep(self, df, prop_type):
        mask = population_mask(df, prop_type)
        sub = df.loc[mask].reset_index(drop=True)
        columns = list(PROP_FEATURE_COLUMNS[prop_type])
        X = _design(sub, columns)
        target_col = PROP_TARGET_COLUMNS[prop_type]
        y = _numeric(sub, target_col, np.nan)
        seasons = _numeric(sub, "season", np.nan)
        weeks = _numeric(sub, "week", 1.0)
        buckets = None
        if "position_bucket" in sub.columns:
            buckets = sub["position_bucket"].astype(object).to_numpy()
        return sub, X, y, seasons, weeks, buckets, columns

    def _fit_prop(self, df, prop_type):
        family = DISTRIBUTION_BY_PROP[prop_type]
        sub, X, y, seasons, weeks, buckets, columns = self._prep(df, prop_type)
        n = len(sub)
        self._log(f"[props] {prop_type} ({family}): population n={n}")
        if n < 40:
            self.bundles[prop_type] = None
            self.metrics[prop_type] = {"distribution": family, "n_train": int(n), "n_oof": 0}
            return
        if family == "student_t_pos":
            bundle, metrics = self._fit_passing_yards(sub, X, y, seasons, weeks, columns)
        elif family == "hurdle_gamma":
            bundle, metrics = self._fit_hurdle(sub, X, y, seasons, weeks, buckets, columns, prop_type)
        elif family == "negbin":
            bundle, metrics = self._fit_negbin(sub, X, y, seasons, weeks, buckets, columns, prop_type)
        else:
            bundle, metrics = self._fit_binary(sub, X, y, seasons, weeks, columns)
        self.bundles[prop_type] = bundle
        metrics.setdefault("distribution", family)
        metrics.setdefault("n_train", int(n))
        self.metrics[prop_type] = metrics

    # -- Passing Yards ------------------------------------------------------
    def _fit_passing_yards(self, sub, X, y, seasons, weeks, columns):
        # Gentle recency weights strictly within training seasons:
        # sample_weight = 0.80 ** (max_train_season - season).  In
        # walk-forward folds max_train_season < test season S by
        # construction; in production it is the latest training season.
        seasons_arr = np.asarray(seasons, dtype=float)
        finite_seasons = seasons_arr[np.isfinite(seasons_arr)]
        max_train_season = float(np.max(finite_seasons)) if len(finite_seasons) else 0.0
        recency_w = np.where(
            np.isfinite(seasons_arr),
            0.80 ** np.maximum(max_train_season - seasons_arr, 0.0),
            1.0,
        )

        def _fit_ridge(model, x_fit, y_fit, w_fit):
            try:
                model.fit(x_fit, y_fit, m__sample_weight=w_fit)
            except TypeError:
                model.fit(x_fit, y_fit, sample_weight=w_fit)
            return model

        splits = _splits_for(seasons, weeks)
        folded = []
        for tr, te in splits:
            ridge, hgb = _ridge_pipe(), _hgb_reg()
            _fit_ridge(ridge, X[tr], y[tr], recency_w[tr])
            hgb.fit(X[tr], y[tr], sample_weight=recency_w[tr])
            folded.append((te, np.column_stack([
                np.asarray(ridge.predict(X[te]), float),
                np.asarray(hgb.predict(X[te]), float),
            ])))
        mu_oof, weights = _nested_blend(folded, y, objective="rmse")
        if weights is None:
            weights = np.array([0.5, 0.5])
        valid = np.isfinite(mu_oof) & np.isfinite(y)
        # Heteroskedastic scale strictly on OOF residuals.  OLS target is
        # the unbiased sigma estimator |e| * sqrt(pi/2) (not raw MAE),
        # then (scale_mult, df) are fit jointly by Student-t MLE on
        # (y_oof - mu_oof) / raw_sigma_oof.
        scale_params = {"a": 55.0, "b": 0.0, "c": 0.0}
        scale_mult = 1.0
        df_t = 8.0
        if int(valid.sum()) >= 40:
            std8_all = _numeric(sub, "passing_yards_std8", 0.0)
            A = np.column_stack([np.ones(int(valid.sum())), mu_oof[valid], std8_all[valid]])
            target = np.abs(y[valid] - mu_oof[valid]) * math.sqrt(math.pi / 2.0)
            try:
                coef, *_ = np.linalg.lstsq(A, target, rcond=None)
                if np.isfinite(coef).all():
                    scale_params = {"a": float(coef[0]), "b": float(coef[1]), "c": float(coef[2])}
            except np.linalg.LinAlgError:
                pass
            sigma_oof = np.clip(
                scale_params["a"] + scale_params["b"] * mu_oof[valid] + scale_params["c"] * std8_all[valid],
                25.0, 120.0,
            )
            scale_mult, df_t = _fit_student_t_scale_df((y[valid] - mu_oof[valid]) / sigma_oof)
        ridge, hgb = _ridge_pipe(), _hgb_reg()
        _fit_ridge(ridge, X, y, recency_w)
        hgb.fit(X, y, sample_weight=recency_w)
        bundle = {
            "distribution": "student_t_pos",
            "feature_columns": list(columns),
            "ridge": ridge, "hgb": hgb,
            "weights": np.asarray(weights, dtype=float),
            "scale_params": scale_params,
            "scale_mult": float(scale_mult),
            "df": float(df_t),
        }
        metrics = {
            "n_oof": int(valid.sum()),
            "mae": _mae(y[valid], mu_oof[valid]) if valid.any() else None,
            "rmse": _rmse(y[valid], mu_oof[valid]) if valid.any() else None,
            "r2": _r2(y[valid], mu_oof[valid]) if valid.any() else None,
            "blend_weights": [float(v) for v in weights],
            "df": float(df_t),
            "scale_mult": float(scale_mult),
            "scale_params": {k: float(v) for k, v in scale_params.items()},
            "recency_weight_base": 0.80,
            "max_train_season": float(max_train_season),
        }
        return bundle, metrics

    # -- Rushing / Receiving Yards (hurdle + Gamma) -------------------------
    def _fit_hurdle(self, sub, X, y, seasons, weeks, buckets, columns, prop_type):
        n = len(y)
        y_bin = (y > 0).astype(int)
        splits = _splits_for(seasons, weeks)
        # p_pos OOF (all rows).
        folded_p = []
        folded_mu = []  # (val_idx, [log_pred_ridge, hgb_pois_pred]) on ALL val rows
        for tr, te in splits:
            lr, hgb_c = _lr_pipe(), _hgb_clf()
            if len(np.unique(y_bin[tr])) > 1:
                lr.fit(X[tr], y_bin[tr])
                hgb_c.fit(X[tr], y_bin[tr])
                p_mat = np.column_stack([_proba(lr, X[te]), _proba(hgb_c, X[te])])
            else:
                p_mat = np.column_stack([
                    np.full(len(te), float(np.mean(y_bin[tr]))),
                    np.full(len(te), float(np.mean(y_bin[tr]))),
                ])
            folded_p.append((te, p_mat))
            # mu_pos models trained ONLY on positive train rows, applied to all val rows.
            pos_tr = tr[y[tr] > 0]
            ridge_log, hgb_pois = _ridge_pipe(), _hgb_reg(loss="poisson")
            if len(pos_tr) >= 20:
                ridge_log.fit(X[pos_tr], np.log1p(y[pos_tr]))
                hgb_pois.fit(X[pos_tr], y[pos_tr])
                log_pred = np.asarray(ridge_log.predict(X[te]), float)
                pois_pred = np.asarray(hgb_pois.predict(X[te]), float)
            else:
                base = float(np.mean(y[pos_tr])) if len(pos_tr) else 1.0
                log_pred = np.full(len(te), math.log1p(max(base, 0.0)))
                pois_pred = np.full(len(te), base)
            folded_mu.append((te, np.column_stack([log_pred, pois_pred])))
        p_raw_oof, p_weights = _nested_blend(folded_p, y_bin.astype(float), objective="logloss")
        calibrator = None
        p_oof = np.full(n, np.nan)
        valid_p = np.isfinite(p_raw_oof)
        if int(valid_p.sum()) >= 30 and len(folded_p) >= 1:
            calibrator = _fit_platt(p_raw_oof[valid_p], y_bin[valid_p])
            p_oof[valid_p] = _apply_calibrator(calibrator, p_raw_oof[valid_p])
        elif valid_p.any():
            p_oof[valid_p] = p_raw_oof[valid_p]
        if p_weights is None:
            p_weights = np.array([0.5, 0.5])
        p_oof = np.where(np.isfinite(p_oof), np.clip(p_oof, 0.02, 0.995), np.nan)
        # Duan smearing from OOF positive rows.
        log_oof = _assemble(folded_mu, n, col=0) if folded_mu else np.full(n, np.nan)
        smearing = 1.0
        pos_oof = np.isfinite(log_oof) & (y > 0)
        if int(pos_oof.sum()) >= 20:
            smearing = float(np.mean(np.exp(np.log1p(y[pos_oof]) - log_oof[pos_oof])))
            if not np.isfinite(smearing) or smearing <= 0:
                smearing = 1.0
        # Blend mu_pos on positive OOF rows only (weights respect fold nesting).
        folded_bt = []
        for idx, mat in folded_mu:
            ridge_bt = np.maximum(1.0, np.exp(np.clip(mat[:, 0], -10, 20)) * smearing - 1.0)
            bt = np.column_stack([ridge_bt, mat[:, 1]])
            folded_bt.append((idx, bt))
        mu_pos_oof = np.full(n, np.nan)
        mu_weights = np.array([0.5, 0.5])
        if folded_bt:
            mu_oof_all, mu_weights_prod = _nested_blend_positive(folded_bt, y, n)
            mu_pos_oof = mu_oof_all
            if mu_weights_prod is not None:
                mu_weights = mu_weights_prod
        # Mean reconciliation scalar so E[p_pos * mu_pos] matches E[max(y,0)] OOF.
        recon = 1.0
        valid_both = np.isfinite(p_oof) & np.isfinite(mu_pos_oof) & np.isfinite(y)
        if int(valid_both.sum()) >= 30:
            pred_mean = float(np.mean(p_oof[valid_both] * mu_pos_oof[valid_both]))
            actual_mean = float(np.mean(np.maximum(y[valid_both], 0.0)))
            if pred_mean > 0:
                recon = float(np.clip(actual_mean / pred_mean, 0.8, 1.25))
        mu_pos_oof_adj = mu_pos_oof * recon
        # Mean-dependent power-law Gamma shapes, strictly on OOF positive
        # rows: shape_k(mu) = clip(k_bucket*(mu/ref_mu)**beta, 0.5, 15)
        # with ref_mu = median(mu_pos_oof) over positive OOF rows and
        # (k_bucket, beta) fit by Gamma MLE on (y_oof, mu_pos_oof).
        gamma_shapes = {}
        gamma_beta_by_bucket = {}
        pos_valid = valid_both & (y > 0) & np.isfinite(mu_pos_oof_adj) & (mu_pos_oof_adj > 0)
        if int(pos_valid.sum()) >= 30:
            gamma_ref_mu = float(np.median(mu_pos_oof_adj[pos_valid]))
        else:
            gamma_ref_mu = float(np.nanmedian(mu_pos_oof_adj)) if np.isfinite(mu_pos_oof_adj).any() else 1.0
            if not np.isfinite(gamma_ref_mu) or gamma_ref_mu <= 0:
                gamma_ref_mu = 1.0
        if int(pos_valid.sum()) >= 30:
            global_shape, global_beta, _ = _fit_gamma_power_law(
                y[pos_valid], mu_pos_oof_adj[pos_valid], ref_mu=gamma_ref_mu)
        else:
            global_shape, global_beta = None, 0.0
        if global_shape is None:
            global_shape = 2.0
            global_beta = 0.0
        gamma_shapes["global"] = float(global_shape)
        gamma_beta_by_bucket["global"] = float(global_beta)
        if buckets is not None:
            for bucket in _POSITION_BUCKETS:
                sel = pos_valid & (buckets == bucket)
                if int(sel.sum()) >= 30:
                    k_b, beta_b, _ = _fit_gamma_power_law(
                        y[sel], mu_pos_oof_adj[sel], ref_mu=gamma_ref_mu)
                    gamma_shapes[bucket] = float(k_b) if k_b is not None else float(global_shape)
                    gamma_beta_by_bucket[bucket] = float(beta_b) if k_b is not None else float(global_beta)
                else:
                    gamma_shapes[bucket] = float(global_shape)
                    gamma_beta_by_bucket[bucket] = float(global_beta)
        # Production fits.
        lr_full, hgb_c_full = _lr_pipe(), _hgb_clf()
        lr_full.fit(X, y_bin)
        hgb_c_full.fit(X, y_bin)
        pos_all = y > 0
        ridge_full, hgb_pois_full = _ridge_pipe(), _hgb_reg(loss="poisson")
        ridge_full.fit(X[pos_all], np.log1p(y[pos_all]))
        hgb_pois_full.fit(X[pos_all], y[pos_all])
        bundle = {
            "distribution": "hurdle_gamma",
            "feature_columns": list(columns),
            "p_pos_lr": lr_full, "p_pos_hgb": hgb_c_full,
            "p_pos_weights": np.asarray(p_weights, dtype=float),
            "p_pos_calibrator": calibrator,
            "mu_pos_ridge_log": ridge_full, "mu_pos_hgb": hgb_pois_full,
            "mu_pos_weights": np.asarray(mu_weights, dtype=float),
            "smearing": float(smearing),
            "mean_recon_scalar": float(recon),
            "gamma_shapes": {str(k): float(v) for k, v in gamma_shapes.items()},
            "gamma_shape_beta": float(gamma_beta_by_bucket.get("global", 0.0)),
            "gamma_shape_beta_by_bucket": {str(k): float(v) for k, v in gamma_beta_by_bucket.items()},
            "gamma_shape_ref_mu": float(gamma_ref_mu),
        }
        proj_oof = p_oof * mu_pos_oof_adj
        metrics = {
            "n_oof": int(valid_both.sum()),
            "mae": _mae(y[valid_both], proj_oof[valid_both]) if valid_both.any() else None,
            "rmse": _rmse(y[valid_both], proj_oof[valid_both]) if valid_both.any() else None,
            "r2": _r2(y[valid_both], proj_oof[valid_both]) if valid_both.any() else None,
            "mean_pred": float(np.mean(proj_oof[valid_both])) if valid_both.any() else None,
            "mean_actual_pos": float(np.mean(np.maximum(y[valid_both], 0.0))) if valid_both.any() else None,
            "p_pos_weights": [float(v) for v in p_weights],
            "mu_pos_weights": [float(v) for v in mu_weights],
            "smearing": float(smearing),
            "mean_recon_scalar": float(recon),
            "gamma_shapes": {str(k): float(v) for k, v in gamma_shapes.items()},
            "gamma_shape_beta": float(gamma_beta_by_bucket.get("global", 0.0)),
            "gamma_shape_beta_by_bucket": {str(k): float(v) for k, v in gamma_beta_by_bucket.items()},
            "gamma_shape_ref_mu": float(gamma_ref_mu),
        }
        return bundle, metrics

    # -- Receptions / Passing TDs (NegBin) ----------------------------------
    def _fit_negbin(self, sub, X, y_raw, seasons, weeks, buckets, columns, prop_type):
        y = np.clip(np.round(np.nan_to_num(y_raw, nan=0.0)), 0, None)
        splits = _splits_for(seasons, weeks)
        folded = []
        for tr, te in splits:
            pois, hgb = _poisson_pipe(), _hgb_reg(loss="poisson")
            pois.fit(X[tr], y[tr])
            hgb.fit(X[tr], y[tr])
            folded.append((te, np.column_stack([
                np.asarray(pois.predict(X[te]), float),
                np.asarray(hgb.predict(X[te]), float),
            ])))
        mu_oof, weights = _nested_blend(folded, y, objective="rmse")
        if weights is None:
            weights = np.array([0.5, 0.5])
        mu_oof = np.where(np.isfinite(mu_oof), np.clip(mu_oof, 0.02, None), np.nan)
        valid = np.isfinite(mu_oof)
        r_global = _fit_negbin_r(y[valid], mu_oof[valid]) if int(valid.sum()) >= 30 else None
        r_by_bucket = {}
        if prop_type == "Receptions" and buckets is not None:
            for bucket in _POSITION_BUCKETS:
                sel = valid & (buckets == bucket)
                if int(sel.sum()) >= 50:
                    r_by_bucket[bucket] = _fit_negbin_r(y[sel], mu_oof[sel])
                else:
                    r_by_bucket[bucket] = r_global
        pois_full, hgb_full = _poisson_pipe(), _hgb_reg(loss="poisson")
        pois_full.fit(X, y)
        hgb_full.fit(X, y)
        bundle = {
            "distribution": "negbin",
            "feature_columns": list(columns),
            "poisson": pois_full, "hgb": hgb_full,
            "weights": np.asarray(weights, dtype=float),
            "r_by_bucket": {str(k): (None if v is None else float(v)) for k, v in r_by_bucket.items()},
            "r_global": (None if r_global is None else float(r_global)),
        }
        metrics = {
            "n_oof": int(valid.sum()),
            "mae": _mae(y[valid], mu_oof[valid]) if valid.any() else None,
            "rmse": _rmse(y[valid], mu_oof[valid]) if valid.any() else None,
            "r2": _r2(y[valid], mu_oof[valid]) if valid.any() else None,
            "blend_weights": [float(v) for v in weights],
            "r_global": (None if r_global is None else float(r_global)),
            "r_by_bucket": {str(k): (None if v is None else float(v)) for k, v in r_by_bucket.items()},
        }
        return bundle, metrics

    # -- Anytime TD (binary with Poisson component) -------------------------
    def _fit_binary(self, sub, X, y_raw, seasons, weeks, columns):
        counts = _numeric(sub, "y_anytime_td_count", np.nan)
        y_bin = np.where(np.isfinite(y_raw), (np.asarray(y_raw, float) > 0).astype(int),
                         np.where(np.isfinite(counts), (counts > 0).astype(int), 0))
        counts = np.where(np.isfinite(counts), np.clip(counts, 0, None), y_bin.astype(float))
        splits = _splits_for(seasons, weeks)
        folded = []
        for tr, te in splits:
            lr, hgb_c, pois = _lr_pipe(), _hgb_clf(), _poisson_pipe()
            pois.fit(X[tr], counts[tr])
            mu_count = np.clip(np.asarray(pois.predict(X[te]), float), 0.0, None)
            p_pois = 1.0 - np.exp(-mu_count)
            if len(np.unique(y_bin[tr])) > 1:
                lr.fit(X[tr], y_bin[tr])
                hgb_c.fit(X[tr], y_bin[tr])
                cols = [_proba(lr, X[te]), _proba(hgb_c, X[te]), p_pois]
            else:
                base = float(np.mean(y_bin[tr]))
                cols = [np.full(len(te), base), np.full(len(te), base), p_pois]
            folded.append((te, np.column_stack(cols)))
        p_raw_oof, weights = _nested_blend(folded, y_bin.astype(float), objective="logloss")
        if weights is None:
            weights = np.array([1.0 / 3.0] * 3)
        calibrator = None
        p_oof = np.full(len(y_bin), np.nan)
        valid = np.isfinite(p_raw_oof)
        if int(valid.sum()) >= 30 and folded:
            calibrator = _fit_platt(p_raw_oof[valid], y_bin[valid])
            p_oof[valid] = _apply_calibrator(calibrator, p_raw_oof[valid])
        elif valid.any():
            p_oof[valid] = p_raw_oof[valid]
        p_oof = np.where(np.isfinite(p_oof), np.clip(p_oof, 0.005, 0.95), np.nan)
        lr_full, hgb_full, pois_full = _lr_pipe(), _hgb_clf(), _poisson_pipe()
        lr_full.fit(X, y_bin)
        hgb_full.fit(X, y_bin)
        pois_full.fit(X, counts)
        bundle = {
            "distribution": "binary_td",
            "feature_columns": list(columns),
            "lr": lr_full, "hgb": hgb_full, "poisson_count": pois_full,
            "weights": np.asarray(weights, dtype=float),
            "calibrator": calibrator,
        }
        metrics = {"n_oof": int(valid.sum())}
        if valid.any() and len(np.unique(y_bin[valid])) > 1:
            pv = np.clip(p_oof[valid], 1e-4, 1 - 1e-4)
            metrics.update({
                "brier": float(np.mean((pv - y_bin[valid]) ** 2)),
                "log_loss": float(_sk_log_loss(y_bin[valid].astype(int), pv, labels=[0, 1])),
                "ece": float(expected_calibration_error(y_bin[valid], pv)),
            })
        metrics["blend_weights"] = [float(v) for v in weights]
        return bundle, metrics

    # -- persistence ---------------------------------------------------------
    def metadata_dict(self):
        props = {}
        for prop_type in NFL_PROP_TYPES:
            bundle = self.bundles.get(prop_type)
            block = {"distribution": DISTRIBUTION_BY_PROP[prop_type],
                     "features": list(PROP_FEATURE_COLUMNS[prop_type]),
                     "metrics": _jsonable(self.metrics.get(prop_type, {}))}
            if isinstance(bundle, dict):
                params = {}
                for key in ("weights", "p_pos_weights", "mu_pos_weights", "scale_params",
                            "scale_mult", "df", "smearing", "mean_recon_scalar", "gamma_shapes",
                            "gamma_shape_beta", "gamma_shape_beta_by_bucket", "gamma_shape_ref_mu",
                            "r_by_bucket", "r_global"):
                    if key in bundle:
                        params[key] = _jsonable(bundle[key].tolist() if isinstance(bundle[key], np.ndarray) else bundle[key])
                block["distribution_params"] = params
            props[prop_type] = block
        return {
            "model": "nfl_props",
            "version": STATE_VERSION,
            "trained_at": datetime.now(timezone.utc).isoformat(),
            "training_seasons": [int(s) for s in self.training_seasons],
            "filters": {
                "Passing Yards": "elig_passing & is_starting_qb == 1.0",
                "Passing TDs": "elig_passing & is_starting_qb == 1.0",
                "Rushing Yards": "elig_rushing",
                "Receiving Yards": "elig_receiving",
                "Receptions": "elig_receiving",
                "Anytime TD": "elig_anytime_td",
            },
            "props": props,
        }

    def save(self, model_dir=None):
        return save_prop_models(self, model_dir=model_dir or self.model_dir)


def _nested_blend_positive(folded_bt, y, n):
    """Nested blend where weights minimize RMSE on positive rows of earlier folds."""
    oof = np.full(n, np.nan)
    if not folded_bt:
        return oof, None
    k = folded_bt[0][1].shape[1]
    for i, (idx, mat) in enumerate(folded_bt):
        if i == 0:
            weights = np.ones(k) / k
        else:
            prior_rows = []
            prior_mats = []
            for j in range(i):
                idx_j, mat_j = folded_bt[j]
                sel = y[idx_j] > 0
                if sel.any():
                    prior_rows.append(y[idx_j][sel])
                    prior_mats.append(mat_j[sel])
            if prior_mats:
                weights = _optimize_weights(np.vstack(prior_mats), np.concatenate(prior_rows), objective="rmse")
            else:
                weights = np.ones(k) / k
        oof[idx] = mat @ weights
    rows, mats = [], []
    for idx, mat in folded_bt:
        sel = y[idx] > 0
        if sel.any():
            rows.append(y[idx][sel])
            mats.append(mat[sel])
    if mats:
        production = _optimize_weights(np.vstack(mats), np.concatenate(rows), objective="rmse")
    else:
        production = np.ones(k) / k
    return oof, production


def save_prop_models(trainer, model_dir=None):
    """Persist prop bundles + metadata. Never touches Phase 1 signal artifacts."""
    directory = model_dir or getattr(trainer, "model_dir", None) or default_prop_model_dir()
    os.makedirs(directory, exist_ok=True)
    metadata = trainer.metadata_dict()
    state = {"version": STATE_VERSION, "bundles": trainer.bundles, "metadata": metadata}
    model_path = os.path.join(directory, "prop_models.joblib")
    joblib.dump(state, model_path, compress=3)
    dump_json(os.path.join(directory, "prop_metadata.json"), metadata)
    return model_path


def load_prop_models(model_dir=None):
    directory = model_dir or default_prop_model_dir()
    path = directory if str(directory).endswith(".joblib") else os.path.join(str(directory), "prop_models.joblib")
    if not os.path.exists(path):
        raise FileNotFoundError(f"NFL prop models not found at {path}. Train with model.nfl.prop_trainer --train.")
    state = joblib.load(path)
    trainer = NFLPropModelTrainer(model_dir=os.path.dirname(path) or directory, verbose=False)
    if isinstance(state, dict) and "bundles" in state:
        trainer.bundles = state.get("bundles") or {}
        meta = state.get("metadata") or {}
        trainer.metrics = {pt: (blk.get("metrics") or {}) for pt, blk in (meta.get("props") or {}).items()}
        trainer.training_seasons = list(meta.get("training_seasons") or [])
    elif isinstance(state, dict):
        trainer.bundles = state
    trainer.is_trained = bool(trainer.bundles)
    return trainer


def run_prop_training(db_path=None, model_dir=None, verbose=True):
    """Build the point-in-time dataset (read-only DB) and train production props."""
    from model.nfl.prop_feature_store import build_nfl_prop_training_dataset

    db_path = db_path or config.NFL_DATABASE_PATH
    print(f"[props] building point-in-time prop dataset from {db_path} (read-only)", flush=True)
    df = build_nfl_prop_training_dataset(db_path)
    print(f"[props] dataset rows={len(df)} seasons={sorted({int(s) for s in pd.to_numeric(df['season'], errors='coerce').dropna().unique()})}", flush=True)
    trainer = NFLPropModelTrainer(model_dir=model_dir, verbose=verbose)
    trainer.fit(df)
    path = save_prop_models(trainer, model_dir=model_dir)
    if verbose:
        print(f"[props] saved {path}", flush=True)
        for prop_type, metrics in trainer.metrics.items():
            print(f"[props] {prop_type}: {metrics}", flush=True)
    return trainer


def main(argv=None):
    parser = argparse.ArgumentParser(description="Train calibrated NFL player-prop models")
    parser.add_argument("--train", action="store_true", help="train production prop models")
    parser.add_argument("--db-path", default=None)
    parser.add_argument("--model-dir", default=None)
    args = parser.parse_args(argv)
    if not args.train:
        parser.error("--train is required")
    run_prop_training(db_path=args.db_path, model_dir=args.model_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
