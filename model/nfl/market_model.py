"""
Signal B — market-anchored residual model.

Trained on out-of-fold Signal A predictions plus the closing line. The spread
and total heads are intercept-free ridge residuals that may only nudge the
market by a few points; each head fits its OWN calibrated key-number
distribution on its nested out-of-fold residuals. The moneyline head is an
intercept-free, L2-regularized logistic residual with the de-vigged closing
price as a fixed ``logit`` offset, so with no learnable signal it collapses to
the market exactly.

Signal B trains on the post-warm-up subset of Signal A's out-of-fold
predictions (rows where Signal A produced a finite OOF margin and total); the
walk-forward folds are built on that subset so no fold is wasted on NaN rows.
"""
from datetime import datetime, timezone
import math
import os
import sys
import warnings

import joblib
import numpy as np
import pandas as pd
from sklearn.exceptions import ConvergenceWarning
from scipy.optimize import minimize
from sklearn.metrics import log_loss
from sklearn.preprocessing import StandardScaler

_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

import config  # noqa: E402
from model.nfl.feature_store import NFL_MARKET_RESIDUAL_FEATURES  # noqa: E402
from model.nfl.key_numbers import DEFAULT_MARGIN_STD, DEFAULT_TOTAL_STD, devig_two_way  # noqa: E402
from model.nfl.model_trainer import (  # noqa: E402
    STATE_VERSION,
    _design_matrix,
    _fit_scaled,
    _mae,
    _meta_float,
    _positive_proba,
    _predict_scaled,
    _rmse,
    _row_vector,
    _safe_dist_margin,
    _safe_dist_total,
    _weight_dict,
    dump_json,
    expected_calibration_error,
    season_recency_weights,
    week_grouped_walk_forward_splits,
)
from scipy.special import expit, logit  # noqa: E402

SPREAD_RIDGE_ALPHAS = (300.0, 800.0, 1500.0, 3000.0)
SPREAD_CLIP = 3.5
TOTAL_CLIP = 4.5
ML_RESIDUAL_C = (0.005, 0.02, 0.08)  # legacy (pre offset-logistic artifacts)
# L2 strengths for the offset-conditioned moneyline residual. ``inf`` = pure
# de-vigged market (w0 = 0, w_resid = 0) and is the conservative default.
ML_RESIDUAL_LAMBDAS = (25.0, 100.0, 400.0, 1600.0, float("inf"))
ML_ALPHAS = tuple(float(v) for v in np.linspace(0.0, 1.0, 11))
ML_BETAS = (0.0, 0.05, 0.10, 0.20)
RESIDUAL_LOGIT_CAP = 0.35
STD_FLOOR = 8.0


def coerce_american(value, default=None):
    """Return a finite American price, or ``default`` when the value is unusable."""
    try:
        odds = float(value)
    except (TypeError, ValueError):
        return default
    if not math.isfinite(odds) or abs(odds) < 100:
        return default
    return float(odds)


def _clip_logit(p):
    return logit(np.clip(np.asarray(p, dtype=float), 1e-4, 1.0 - 1e-4))


def _blend_probs(p_model, p_market, p_resid, alpha, beta):
    base = float(alpha) * _clip_logit(p_model) + (1.0 - float(alpha)) * _clip_logit(p_market)
    adj = float(beta) * _clip_logit(p_resid)
    adj = np.clip(adj, -RESIDUAL_LOGIT_CAP, RESIDUAL_LOGIT_CAP)
    return expit(base + adj)


def _extract_oof(oof_signal_a, n_rows):
    payload = {}
    frame = None
    if isinstance(oof_signal_a, pd.DataFrame):
        frame = oof_signal_a
        payload = dict(getattr(oof_signal_a, "attrs", {}) or {})
    elif isinstance(oof_signal_a, dict):
        payload = oof_signal_a
        if isinstance(oof_signal_a.get("oof"), pd.DataFrame):
            frame = oof_signal_a["oof"]
    else:
        raise TypeError("oof_signal_a must be the dict returned by NFLSignalATrainer.fit or a DataFrame")

    def column(name):
        if frame is not None and name in frame.columns:
            return pd.to_numeric(frame[name], errors="coerce").to_numpy(dtype=float)
        if name in payload:
            return np.asarray(payload[name], dtype=float)
        return np.full(n_rows, np.nan)

    pred_margin = column("pred_margin")
    pred_total = column("pred_total")
    home_win = column("home_win_prob")
    if len(pred_margin) != n_rows or len(pred_total) != n_rows or len(home_win) != n_rows:
        raise ValueError("Signal A out-of-fold predictions must align row-for-row with X_df")
    return {
        "pred_margin": pred_margin,
        "pred_total": pred_total,
        "home_win_prob": home_win,
        "margin_std": payload.get("margin_std"),
        "total_std": payload.get("total_std"),
        "margin_key_weights": payload.get("margin_key_weights") or {},
        "total_key_weights": payload.get("total_key_weights") or {},
    }


def _best_alpha(cache, market, actual, clip, fold_ids):
    best_alpha, best_rmse = None, float("inf")
    for alpha, folds in cache.items():
        preds, acts = [], []
        for i in fold_ids:
            idx, resid = folds[i]
            if len(idx) == 0:
                continue
            ok = np.isfinite(resid) & np.isfinite(market[idx]) & np.isfinite(actual[idx])
            if not np.any(ok):
                continue
            preds.append(market[idx][ok] + np.clip(resid[ok], -clip, clip))
            acts.append(actual[idx][ok])
        if not preds:
            continue
        rmse = _rmse(np.concatenate(acts), np.concatenate(preds))
        if best_alpha is None or rmse < best_rmse - 1e-9 or (
            abs(rmse - best_rmse) <= 1e-9 and alpha > best_alpha
        ):
            best_alpha, best_rmse = float(alpha), float(rmse)
    return best_alpha, best_rmse


class NFLSignalBTrainer:
    """Market-anchored spread, total, and moneyline heads."""

    def __init__(self, model_dir=None, verbose=True):
        self.model_dir = model_dir or config.NFL_MODEL_DIR
        self.verbose = verbose
        self.is_trained = False
        self.residual_columns = list(NFL_MARKET_RESIDUAL_FEATURES)
        self.spread_model = None
        self.total_model = None
        self.ml_residual = None
        self.spread_alpha = None
        self.total_alpha = None
        self.alpha_ml = 0.5
        self.beta_ml = 0.0
        self.spread_std = DEFAULT_MARGIN_STD
        self.total_std = DEFAULT_TOTAL_STD
        self.margin_key_weights = {}
        self.total_key_weights = {}
        self.margin_dist = None
        self.total_dist = None
        self.ml_lambda = float("inf")
        self.ml_fold_lambdas = []
        self.ml_is_market_only = True
        self.metrics = {}

    def _log(self, message):
        if self.verbose:
            print(message, flush=True)

    def fit(self, x_df, oof_signal_a, y_win, y_margin, y_total, meta_df):
        """Fit residual heads on OOF Signal A output and closing lines."""
        if len(x_df) != len(meta_df):
            raise ValueError("X_df and meta_df must have the same number of rows")
        y_win = np.asarray(y_win, dtype=float)
        y_margin = np.asarray(y_margin, dtype=float)
        y_total = np.asarray(y_total, dtype=float)
        if "is_tie" in meta_df.columns:
            tie = pd.to_numeric(meta_df["is_tie"], errors="coerce").to_numpy(dtype=float)
            y_win = np.where(tie == 1, np.nan, y_win)
        n = len(x_df)
        oof = _extract_oof(oof_signal_a, n)
        seasons = _meta_float(meta_df, "season", np.nan)
        weeks = _meta_float(meta_df, "week", np.nan)
        if not np.isfinite(seasons).all() or not np.isfinite(weeks).all():
            raise ValueError("meta_df season and week must be finite")
        # Folds are built on the finite Signal A OOF subset (post warm-up) and
        # mapped back to original row indices, so fold 0 is not wasted on the
        # NaN warm-up rows Signal A never scored out of fold.
        valid_base = np.isfinite(oof["pred_margin"]) & np.isfinite(oof["pred_total"])
        base_idx = np.flatnonzero(valid_base)
        sub_splits = week_grouped_walk_forward_splits(
            seasons[base_idx], weeks[base_idx], n_splits=5, min_train_frac=0.30,
        ) if len(base_idx) else []
        splits = [(base_idx[tr], base_idx[te]) for tr, te in sub_splits]
        if len(splits) < 2:
            raise RuntimeError("Need at least two week-grouped folds to train Signal B")
        x_resid = _design_matrix(x_df, self.residual_columns)
        self.margin_key_weights = {
            int(float(k)): float(v) for k, v in dict(oof.get("margin_key_weights") or {}).items()
        }
        self.total_key_weights = {
            int(float(k)): float(v) for k, v in dict(oof.get("total_key_weights") or {}).items()
        }

        with warnings.catch_warnings():
            warnings.simplefilter("ignore", ConvergenceWarning)
            spread_oof = self._fit_point_head(
                "spread", x_resid, seasons, splits,
                market=-_meta_float(meta_df, "spread_line", np.nan),
                signal=oof["pred_margin"],
                actual=y_margin,
                clip=SPREAD_CLIP,
                alphas=SPREAD_RIDGE_ALPHAS,
            )
            total_oof = self._fit_point_head(
                "total", x_resid, seasons, splits,
                market=_meta_float(meta_df, "total_line", np.nan),
                signal=oof["pred_total"],
                actual=y_total,
                clip=TOTAL_CLIP,
                alphas=SPREAD_RIDGE_ALPHAS,
            )
            home_oof = self._fit_moneyline(
                x_resid, seasons, splits, meta_df, oof["home_win_prob"], y_win,
            )
        self._score(y_win, y_margin, y_total, meta_df, spread_oof, total_oof, home_oof)
        self.is_trained = True
        self._log(
            "[signal B] spread RMSE={sr:.2f} (market {sm:.2f}) | total RMSE={tr:.2f} (market {tm:.2f}) | "
            "ML logloss={ll:.4f} ece={ece:.4f} shrink α={a:.2f} β={b:.2f}".format(
                sr=self.metrics.get("spread_rmse") or float("nan"),
                sm=self.metrics.get("market_spread_rmse") or float("nan"),
                tr=self.metrics.get("total_rmse") or float("nan"),
                tm=self.metrics.get("market_total_rmse") or float("nan"),
                ll=self.metrics.get("ml_log_loss") or float("nan"),
                ece=self.metrics.get("ml_ece") or float("nan"),
                a=self.alpha_ml,
                b=self.beta_ml,
            )
        )
        return {
            "pred_margin": spread_oof,
            "pred_total": total_oof,
            "home_win_prob": home_oof,
            "metrics": dict(self.metrics),
            "margin_std": float(self.spread_std),
            "total_std": float(self.total_std),
            "margin_key_weights": dict(self.margin_key_weights),
            "total_key_weights": dict(self.total_key_weights),
            "alpha_ml": float(self.alpha_ml),
            "beta_ml": float(self.beta_ml),
            "ml_market_only": bool(self.ml_is_market_only),
        }

    def _fit_point_head(self, name, x_resid, seasons, splits, market, signal, actual, clip, alphas):
        market = np.asarray(market, dtype=float)
        signal = np.asarray(signal, dtype=float)
        actual = np.asarray(actual, dtype=float)
        edge = signal - market
        y_resid = actual - market
        valid = np.isfinite(edge) & np.isfinite(y_resid) & np.isfinite(market) & np.isfinite(actual)
        x = np.column_stack([np.where(np.isfinite(edge), edge, 0.0), x_resid])
        cache = {}
        for alpha in alphas:
            folds = []
            for tr, te in splits:
                tr_v = tr[valid[tr]]
                te_v = te[valid[te]]
                if len(tr_v) < 20 or len(te_v) == 0:
                    folds.append((te_v, np.full(len(te_v), np.nan)))
                    continue
                fitted = _fit_scaled(
                    "ridge", alpha, x[tr_v], y_resid[tr_v], season_recency_weights(seasons[tr_v]),
                    fit_intercept=False,
                )
                folds.append((te_v, _predict_scaled(fitted, x[te_v])))
            cache[float(alpha)] = folds
        fold_count = len(next(iter(cache.values())))
        chosen, _ = _best_alpha(cache, market, actual, clip, range(fold_count))
        default_alpha = float(alphas[len(alphas) // 2])
        if chosen is None:
            chosen = default_alpha
        oof_resid = np.full(len(actual), np.nan)
        anchored = np.full(len(actual), np.nan)
        for i in range(fold_count):
            if i == 0:
                alpha_i = default_alpha
            else:
                alpha_i, _ = _best_alpha(cache, market, actual, clip, range(i))
                alpha_i = default_alpha if alpha_i is None else alpha_i
            idx, resid = cache[alpha_i][i]
            if len(idx) == 0:
                continue
            oof_resid[idx] = resid
            ok = np.isfinite(resid) & np.isfinite(market[idx])
            anchored[idx[ok]] = market[idx][ok] + np.clip(resid[ok], -clip, clip)
        if valid.sum() >= 20:
            # Intercept-free: the residual head cannot bank a constant (e.g. a
            # sample-specific home-field bias) on top of the closing number.
            fitted = _fit_scaled(
                "ridge", chosen, x[valid], y_resid[valid], season_recency_weights(seasons[valid]),
                fit_intercept=False,
            )
        else:
            fitted = None
        if name == "spread":
            self.spread_model = fitted
            self.spread_alpha = float(chosen)
            # Signal B's OWN calibrated key-number distribution, fit on its
            # nested out-of-fold anchored predictions.
            dist = _safe_dist_margin(actual, anchored)
            self.margin_dist = dist
            self.spread_std = float(max(float(dist["residual_std"]), STD_FLOOR))
            fitted_weights = _weight_dict(dist.get("key_weights"))
            if fitted_weights:
                self.margin_key_weights = fitted_weights
        else:
            self.total_model = fitted
            self.total_alpha = float(chosen)
            dist = _safe_dist_total(actual, anchored)
            self.total_dist = dist
            self.total_std = float(max(float(dist["residual_std"]), STD_FLOOR))
            fitted_weights = _weight_dict(dist.get("integer_weights"))
            if fitted_weights:
                self.total_key_weights = fitted_weights
        self._log(f"[signal B] {name} ridge α={chosen:.0f} clip=±{clip} std={self.spread_std if name == 'spread' else self.total_std:.2f}")
        return anchored

    def _fit_moneyline(self, x_resid, seasons, splits, meta_df, p_signal, y_win):
        """Offset-conditioned logistic residual on top of the de-vigged close.

        ``eta = logit(p_market) + clip(w0 * (logit(p_A) - logit(p_market)) + z @ w,
        -RESIDUAL_LOGIT_CAP, +RESIDUAL_LOGIT_CAP)`` with ``0 <= w0 <= 1``, no
        intercept, and L2 penalty ``0.5 * lam * (w0**2 + |w|**2)``. ``lam`` is
        chosen strictly on earlier folds for each OOF fold (fold 0 = ``inf`` =
        pure market) and on all folds for the production refit.
        """
        home_ml = _meta_float(meta_df, "home_moneyline", np.nan)
        away_ml = _meta_float(meta_df, "away_moneyline", np.nan)
        p_market = np.full(len(y_win), np.nan)
        for i in range(len(y_win)):
            left = coerce_american(home_ml[i])
            right = coerce_american(away_ml[i])
            if left is None or right is None:
                continue
            try:
                p_market[i], _ = devig_two_way(left, right)
            except (ValueError, ArithmeticError):
                continue
        p_signal = np.asarray(p_signal, dtype=float)
        valid = np.isfinite(p_signal) & np.isfinite(p_market) & np.isfinite(y_win)
        y_bin = np.where(np.isfinite(y_win), y_win, 0.0).astype(float)
        offset = np.where(valid, _clip_logit(np.where(valid, p_market, 0.5)), 0.0)
        delta = np.where(valid, _clip_logit(np.where(valid, p_signal, 0.5)) - offset, 0.0)
        lambdas = tuple(float(v) for v in ML_RESIDUAL_LAMBDAS)

        # cache[lam][i] = (te_rows, probs) for fold i trained on its own train rows
        cache = {lam: [] for lam in lambdas}
        for tr, te in splits:
            tr_v = tr[valid[tr]]
            te_v = te[valid[te]]
            for lam in lambdas:
                if len(te_v) == 0:
                    cache[lam].append((te_v, np.array([], dtype=float)))
                    continue
                if lam == float("inf") or len(tr_v) < 20 or len(np.unique(y_bin[tr_v])) < 2:
                    cache[lam].append((te_v, expit(offset[te_v])))
                    continue
                scaler = StandardScaler().fit(x_resid[tr_v])
                w0, w_resid = _fit_offset_logistic(
                    delta[tr_v], scaler.transform(x_resid[tr_v]), offset[tr_v], y_bin[tr_v],
                    season_recency_weights(seasons[tr_v]), lam,
                )
                probs = _offset_logistic_predict(
                    delta[te_v], scaler.transform(x_resid[te_v]), offset[te_v], w0, w_resid,
                )
                cache[lam].append((te_v, probs))

        def _choose(fold_ids):
            best_lam, best_ll = float("inf"), float("inf")
            for lam in lambdas:
                probs, labels = [], []
                for i in fold_ids:
                    idx, pred = cache[lam][i]
                    if len(idx):
                        probs.append(pred)
                        labels.append(y_bin[idx])
                if not labels:
                    continue
                labels = np.concatenate(labels).astype(int)
                if len(np.unique(labels)) < 2:
                    continue
                ll = float(log_loss(labels, np.clip(np.concatenate(probs), 1e-4, 1 - 1e-4), labels=[0, 1]))
                # Ties go to the more conservative (larger) lambda.
                if ll < best_ll - 1e-12 or (abs(ll - best_ll) <= 1e-12 and lam > best_lam):
                    best_lam, best_ll = lam, ll
            return best_lam

        oof = np.full(len(y_win), np.nan)
        fold_lams = []
        for i in range(len(splits)):
            lam_i = float("inf") if i == 0 else _choose(range(i))
            fold_lams.append(lam_i)
            idx, pred = cache[lam_i][i]
            if len(idx):
                oof[idx] = pred
        best_lam = _choose(range(len(splits)))

        use = np.flatnonzero(valid)
        w0, w_resid = 0.0, np.zeros(x_resid.shape[1], dtype=float)
        scaler = None
        if best_lam != float("inf") and len(use) >= 20 and len(np.unique(y_bin[use])) == 2:
            scaler = StandardScaler().fit(x_resid[use])
            w0, w_resid = _fit_offset_logistic(
                delta[use], scaler.transform(x_resid[use]), offset[use], y_bin[use],
                season_recency_weights(seasons[use]), best_lam,
            )
        w_norm = float(np.linalg.norm(w_resid))
        self.ml_lambda = float(best_lam)
        self.ml_fold_lambdas = [float(v) for v in fold_lams]
        self.ml_is_market_only = bool(best_lam == float("inf") or scaler is None or (w0 < 1e-6 and w_norm < 1e-6))
        if self.ml_is_market_only:
            self.ml_residual = None
            self.alpha_ml, self.beta_ml = 0.0, 0.0
        else:
            self.ml_residual = (scaler, float(w0), np.asarray(w_resid, dtype=float))
            self.alpha_ml, self.beta_ml = float(w0), w_norm
        self._log(
            f"[signal B] moneyline offset-logistic lambda={best_lam} w0={self.alpha_ml:.3f} "
            f"|w|={self.beta_ml:.3f} market_only={self.ml_is_market_only}"
        )
        return oof

    def _score(self, y_win, y_margin, y_total, meta_df, spread_oof, total_oof, home_oof):
        market_margin = -_meta_float(meta_df, "spread_line", np.nan)
        market_total = _meta_float(meta_df, "total_line", np.nan)
        s_mask = np.isfinite(spread_oof) & np.isfinite(y_margin)
        t_mask = np.isfinite(total_oof) & np.isfinite(y_total)
        m_mask = np.isfinite(market_margin) & np.isfinite(y_margin)
        mt_mask = np.isfinite(market_total) & np.isfinite(y_total)
        metrics = {
            "spread_n": int(s_mask.sum()),
            "spread_rmse": _rmse(y_margin[s_mask], spread_oof[s_mask]) if s_mask.any() else None,
            "spread_mae": _mae(y_margin[s_mask], spread_oof[s_mask]) if s_mask.any() else None,
            "market_spread_rmse": _rmse(y_margin[m_mask], market_margin[m_mask]) if m_mask.any() else None,
            "market_spread_mae": _mae(y_margin[m_mask], market_margin[m_mask]) if m_mask.any() else None,
            "total_n": int(t_mask.sum()),
            "total_rmse": _rmse(y_total[t_mask], total_oof[t_mask]) if t_mask.any() else None,
            "total_mae": _mae(y_total[t_mask], total_oof[t_mask]) if t_mask.any() else None,
            "market_total_rmse": _rmse(y_total[mt_mask], market_total[mt_mask]) if mt_mask.any() else None,
            "market_total_mae": _mae(y_total[mt_mask], market_total[mt_mask]) if mt_mask.any() else None,
            "spread_alpha": self.spread_alpha,
            "total_alpha": self.total_alpha,
            "spread_std": float(self.spread_std),
            "total_std": float(self.total_std),
            "alpha_ml": float(self.alpha_ml),
            "beta_ml": float(self.beta_ml),
            "ml_lambda": _json_lambda(self.ml_lambda),
            "ml_market_only": bool(self.ml_is_market_only),
        }
        w_mask = np.isfinite(home_oof) & np.isfinite(y_win)
        if w_mask.any() and len(np.unique(y_win[w_mask].astype(int))) >= 1:
            probs = np.clip(home_oof[w_mask], 1e-4, 1 - 1e-4)
            labels = y_win[w_mask]
            metrics.update({
                "ml_n": int(w_mask.sum()),
                "ml_accuracy": float(np.mean((probs >= 0.5) == (labels >= 0.5))),
                "ml_brier": float(np.mean((probs - labels) ** 2)),
                "ml_log_loss": float(log_loss(labels.astype(int), probs, labels=[0, 1])) if len(np.unique(labels.astype(int))) > 1 else None,
                "ml_ece": expected_calibration_error(labels, probs),
            })
        self.metrics = metrics

    def predict_row(self, features_dict, signal_a_pred, odds_dict):
        """Anchor Signal A to the posted market. Missing prices fall back to Signal A."""
        if not self.is_trained:
            raise RuntimeError("NFLSignalBTrainer is not trained")
        signal = signal_a_pred or {}
        odds = odds_dict or {}

        def _num(value, default):
            try:
                out = float(default if value is None else value)
            except (TypeError, ValueError):
                out = float(default)
            return out if math.isfinite(out) else float(default)

        home = _num(signal.get("home_win_prob"), 0.5)
        home = float(np.clip(home, 1e-4, 1.0 - 1e-4))
        result = {
            "pred_margin": _num(signal.get("pred_margin"), 0.0),
            "pred_total": _num(signal.get("pred_total"), 44.0),
            "home_win_prob": home,
            "away_win_prob": float(1.0 - home),
            "margin_std": _num(signal.get("margin_std"), DEFAULT_MARGIN_STD),
            "total_std": _num(signal.get("total_std"), DEFAULT_TOTAL_STD),
            "margin_key_weights": signal.get("margin_key_weights") or dict(self.margin_key_weights),
            "total_key_weights": signal.get("total_key_weights") or dict(self.total_key_weights),
            "anchored_spread": False,
            "anchored_total": False,
            "anchored_moneyline": False,
        }
        features = features_dict or {}
        spread = _finite_or_none(odds.get("spread_line"))
        if self.spread_model is not None and spread is not None:
            mkt_margin = -float(spread)
            edge = result["pred_margin"] - mkt_margin
            resid = float(_predict_scaled(self.spread_model, _edge_row(features, self.residual_columns, edge))[0])
            result["pred_margin"] = mkt_margin + float(np.clip(resid, -SPREAD_CLIP, SPREAD_CLIP))
            result["margin_std"] = float(self.spread_std)
            result["margin_key_weights"] = dict(self.margin_key_weights) or signal.get("margin_key_weights") or {}
            result["anchored_spread"] = True
        total_line = _finite_or_none(odds.get("total_line"))
        if self.total_model is not None and total_line is not None:
            edge = result["pred_total"] - float(total_line)
            resid = float(_predict_scaled(self.total_model, _edge_row(features, self.residual_columns, edge))[0])
            result["pred_total"] = float(total_line) + float(np.clip(resid, -TOTAL_CLIP, TOTAL_CLIP))
            result["total_std"] = float(self.total_std)
            result["total_key_weights"] = dict(self.total_key_weights) or signal.get("total_key_weights") or {}
            result["anchored_total"] = True
        home_ml = coerce_american(odds.get("home_moneyline"))
        away_ml = coerce_american(odds.get("away_moneyline"))
        if home_ml is not None and away_ml is not None:
            try:
                p_market, _ = devig_two_way(home_ml, away_ml)
            except (ValueError, ArithmeticError):
                p_market = None
            if p_market is not None:
                result["home_win_prob"] = float(np.clip(
                    self._moneyline_prob(features, result["home_win_prob"], p_market), 1e-4, 1.0 - 1e-4,
                ))
                result["anchored_moneyline"] = True
        result["away_win_prob"] = float(1.0 - result["home_win_prob"])
        result["ml_market_only"] = bool(self.ml_is_market_only)
        return result

    def _moneyline_prob(self, features, p_signal, p_market):
        residual = self.ml_residual
        if residual is None or self.ml_is_market_only:
            return float(p_market)
        if len(residual) == 2:
            # Legacy artifact: (scaler, LogisticRegression) + alpha/beta blend.
            scaler, model = residual
            z = _row_vector(features, self.residual_columns)
            p_resid = float(_positive_proba(model, scaler.transform(z))[0])
            return float(_blend_probs(p_signal, p_market, p_resid, self.alpha_ml, self.beta_ml))
        scaler, w0, w_resid = residual
        z = scaler.transform(_row_vector(features, self.residual_columns))
        offset = _clip_logit(np.array([p_market]))
        delta = _clip_logit(np.array([p_signal])) - offset
        return float(_offset_logistic_predict(delta, z, offset, w0, w_resid)[0])

    def save(self, model_dir=None):
        directory = model_dir or self.model_dir
        os.makedirs(directory, exist_ok=True)
        state = {
            "version": STATE_VERSION,
            "residual_columns": self.residual_columns,
            "spread_model": self.spread_model,
            "total_model": self.total_model,
            "ml_residual": self.ml_residual,
            "spread_alpha": self.spread_alpha,
            "total_alpha": self.total_alpha,
            "alpha_ml": self.alpha_ml,
            "beta_ml": self.beta_ml,
            "ml_lambda": self.ml_lambda,
            "ml_fold_lambdas": self.ml_fold_lambdas,
            "ml_is_market_only": self.ml_is_market_only,
            "spread_std": self.spread_std,
            "total_std": self.total_std,
            "margin_key_weights": self.margin_key_weights,
            "total_key_weights": self.total_key_weights,
            "margin_dist": self.margin_dist,
            "total_dist": self.total_dist,
            "metrics": self.metrics,
        }
        path = os.path.join(directory, "nfl_signal_b.joblib")
        joblib.dump(state, path, compress=3)
        dump_json(os.path.join(directory, "nfl_signal_b_metadata.json"), {
            "model": "nfl_signal_b",
            "trained_at": datetime.now(timezone.utc).isoformat(),
            "metrics": self.metrics,
            "alpha_ml": self.alpha_ml,
            "beta_ml": self.beta_ml,
            "ml_lambda": _json_lambda(self.ml_lambda),
            "ml_fold_lambdas": [_json_lambda(v) for v in (self.ml_fold_lambdas or [])],
            "ml_market_only": bool(self.ml_is_market_only),
            "margin_distribution": self.margin_dist,
            "total_distribution": self.total_dist,
            "spread_alpha": self.spread_alpha,
            "total_alpha": self.total_alpha,
            "spread_std": self.spread_std,
            "total_std": self.total_std,
            "margin_key_weights": self.margin_key_weights,
            "total_key_weights": self.total_key_weights,
            "residual_features": self.residual_columns,
        })
        self.model_dir = directory
        return path

    @classmethod
    def load(cls, model_dir=None):
        directory = model_dir or config.NFL_MODEL_DIR
        path = os.path.join(directory, "nfl_signal_b.joblib")
        if not os.path.exists(path):
            raise FileNotFoundError(
                f"NFL Signal B model not found at {path}. Train it with model/nfl/train_models.py."
            )
        state = joblib.load(path)
        model = cls(model_dir=directory, verbose=False)
        for key, value in state.items():
            if key == "version":
                continue
            setattr(model, key, value)
        if "ml_is_market_only" not in state:
            # Old artifact (LogisticRegression residual + alpha/beta blend).
            model.ml_is_market_only = bool(
                float(model.alpha_ml or 0.0) == 0.0 and float(model.beta_ml or 0.0) == 0.0
            )
        model.is_trained = True
        return model


def _residual_std(actual, predicted, default=DEFAULT_MARGIN_STD):
    mask = np.isfinite(actual) & np.isfinite(predicted)
    if int(mask.sum()) < 3:
        return float(default)
    sigma = float(np.std(np.asarray(actual)[mask] - np.asarray(predicted)[mask], ddof=1))
    if not math.isfinite(sigma):
        return float(default)
    return float(max(sigma, STD_FLOOR))


def _finite_or_none(value):
    try:
        out = float(value)
    except (TypeError, ValueError):
        return None
    return out if math.isfinite(out) else None


def _edge_row(features, columns, edge):
    row = _row_vector(features, columns)
    return np.column_stack([np.array([[float(edge)]], dtype=float), row])


def _json_lambda(value):
    """JSON-safe lambda (``inf`` -> ``"inf"``)."""
    if value is None:
        return None
    value = float(value)
    return "inf" if math.isinf(value) else value


def _offset_logistic_predict(delta, z, offset, w0, w_resid):
    adj = float(w0) * np.asarray(delta, dtype=float) + np.asarray(z, dtype=float) @ np.asarray(w_resid, dtype=float)
    adj = np.clip(adj, -RESIDUAL_LOGIT_CAP, RESIDUAL_LOGIT_CAP)
    return expit(np.asarray(offset, dtype=float) + adj)


def _fit_offset_logistic(delta, z, offset, y, sample_weight, lam):
    """Intercept-free L2 logistic residual with a fixed ``logit(p_market)`` offset.

    Returns ``(w0, w_resid)``. ``lam = inf`` returns the pure-market solution.
    """
    z = np.asarray(z, dtype=float)
    k = z.shape[1]
    if not np.isfinite(lam):
        return 0.0, np.zeros(k, dtype=float)
    delta = np.asarray(delta, dtype=float)
    offset = np.asarray(offset, dtype=float)
    y = np.asarray(y, dtype=float)
    sw = np.asarray(sample_weight, dtype=float)
    design = np.column_stack([delta, z])
    lam = float(lam)

    def objective(theta):
        raw = design @ theta
        inside = (np.abs(raw) < RESIDUAL_LOGIT_CAP).astype(float)
        eta = offset + np.clip(raw, -RESIDUAL_LOGIT_CAP, RESIDUAL_LOGIT_CAP)
        # log(1 + e^eta) - y * eta, numerically stable
        nll = np.sum(sw * (np.logaddexp(0.0, eta) - y * eta))
        grad_eta = sw * (expit(eta) - y) * inside
        grad = design.T @ grad_eta + lam * theta
        return float(nll + 0.5 * lam * float(theta @ theta)), grad

    theta0 = np.zeros(k + 1, dtype=float)
    bounds = [(0.0, 1.0)] + [(None, None)] * k
    res = minimize(objective, theta0, jac=True, method="L-BFGS-B", bounds=bounds,
                   options={"maxiter": 500})
    theta = res.x if res.x is not None and np.all(np.isfinite(res.x)) else theta0
    return float(theta[0]), np.asarray(theta[1:], dtype=float)
