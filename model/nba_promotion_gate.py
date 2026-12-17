"""
NBA common model holdout promotion gate.

Semantics (fail-closed by design):

1. The active (incumbent) NBA common models live in ``data/models`` (team
   winner/margin bundles plus the four player prop models).  NFL models under
   ``data/models/nfl`` and unrelated files are never touched by this gate.
2. The incumbent cutoffs come from the active model metadata
   (``team_model_metadata.pkl``, ``player_model_metadata.pkl``).  Both files
   are required; each may carry ``data_max_date`` (preferred) or
   ``trained_at``; the incumbent cutoff is the latest of the two.
3. ``plan_holdout_split`` splits the cached game dates after the incumbent
   cutoff: the earliest new date(s) are reserved for challenger training
   (the challenger is trained only on data <= the training max date, so the
   holdout rows are unseen by both incumbent and challenger), and the
   remaining (latest) dates must satisfy the minimum game / prop-row
   minimums.
4. Incumbent and challenger are evaluated on identical holdout feature rows
   with no leakage: team winner Brier score, team margin RMSE/MAE, and the
   four player props (MAE/RMSE of predicted vs actual counts).
5. The challenger must not be worse than the incumbent on any metric (ties
   allowed) and must be strictly better on at least one.  Only then are the
   active models backed up, the full history refit, and the new models
   published (NFL and unrelated contents preserved).
6. Any structural problem (missing/corrupt metadata, missing backup, failed
   publish) fails closed: the active models are never overwritten.

Usage (from the project root)::

    /usr/bin/python3 -c "from model.train_models import run_promotion_gate; run_promotion_gate()"

or via the CLI flag added to ``model/train_models.py``: ``--gate``.
"""

from __future__ import annotations

import copy
import os
import shutil
import sys
import tempfile
from datetime import datetime, timezone

import joblib
import numpy as np
import pandas as pd

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

from model.feature_store import (
    build_player_training_datasets,
    load_clean_game_results,
    load_clean_player_box_scores,
)
from model.model_trainer import PlayerPropModelTrainer, TeamBetModelTrainer
from model.nba_training_run import guarded_training, verify_incumbent

MODELS_DIR = os.path.join(_ROOT, "data", "models")
BACKUP_DIR = os.path.join(_ROOT, "data", "models_backups")

# Fail-closed minimums for the common holdout.
MIN_HOLDOUT_GAMES = 10
MIN_HOLDOUT_PROP_ROWS = 10

# Minimum rows required for a (pre-cutoff) team training run.
MIN_TEAM_TRAIN_ROWS = 50

TEAM_META_FILENAME = "team_model_metadata.pkl"
PLAYER_META_FILENAME = "player_model_metadata.pkl"
CALIBRATOR_FILENAME = "team_calibrator.pkl"


# ---------------------------------------------------------------------------
# Small helpers
# ---------------------------------------------------------------------------
def _load_meta(path):
    """Load a joblib metadata dict, returning None on any failure."""
    try:
        obj = joblib.load(path)
    except Exception:
        return None
    return obj if isinstance(obj, dict) else None


def _date_str(dt):
    """Normalize a datetime (or date-like) to an ISO ``YYYY-MM-DD`` string."""
    if isinstance(dt, datetime):
        if dt.tzinfo is not None:
            dt = dt.astimezone(timezone.utc)
        return dt.date().isoformat()
    return str(dt)[:10]


def _parse_date_value(raw):
    """Parse a date-like value; returns a datetime or None."""
    if raw is None:
        return None
    raw = str(raw).strip()
    try:
        return datetime.strptime(raw[:10], "%Y-%m-%d")
    except (TypeError, ValueError):
        pass
    try:
        dt = datetime.fromisoformat(raw.replace("Z", "+00:00"))
    except (TypeError, ValueError):
        return None
    if dt.tzinfo is not None:
        dt = dt.astimezone(timezone.utc)
    return dt


def _meta_cutoff(meta):
    """Extract the cutoff datetime from one model metadata dict."""
    raw = meta.get("data_max_date")
    if raw:
        dt = _parse_date_value(raw)
        if dt is not None:
            return dt
    return _parse_date_value(meta.get("trained_at"))


def _max_game_date_str(games_df):
    if games_df is None or games_df.empty or "game_date" not in games_df.columns:
        return None
    vals = games_df["game_date"].dropna().astype(str)
    if vals.empty:
        return None
    return vals.str[:10].max()


# ---------------------------------------------------------------------------
# Canonical NBA common model file list
# ---------------------------------------------------------------------------
def nba_common_model_files():
    """File names of the NBA common models managed by this gate."""
    files = [
        "team_winner_model.pkl",
        "team_margin_model.pkl",
        "team_scaler.pkl",
        "team_feature_columns.pkl",
        "team_calibrator.pkl",
        "team_model_metadata.pkl",
        "player_minutes_model.pkl",
        "player_model_metadata.pkl",
    ]
    for pt in PlayerPropModelTrainer.PROP_TYPES:
        prefix = pt.lower().replace("-", "")
        files.append(f"player_{prefix}_model.pkl")
        files.append(f"player_{prefix}_scaler.pkl")
        files.append(f"player_{prefix}_features.pkl")
    return files


# ---------------------------------------------------------------------------
# Incumbent cutoff parsing / validation
# ---------------------------------------------------------------------------
def parse_incumbent_cutoffs(models_dir):
    """Parse both incumbent metadata files.

    Returns ``{"team": dt, "player": dt, "cutoff": dt}`` or None when
    either metadata file is missing/unreadable or lacks a cutoff.
    """
    team_path = os.path.join(models_dir, TEAM_META_FILENAME)
    player_path = os.path.join(models_dir, PLAYER_META_FILENAME)
    if not os.path.isfile(team_path) or not os.path.isfile(player_path):
        return None
    team_meta = _load_meta(team_path)
    player_meta = _load_meta(player_path)
    if not isinstance(team_meta, dict) or not isinstance(player_meta, dict):
        return None
    team_dt = _meta_cutoff(team_meta)
    player_dt = _meta_cutoff(player_meta)
    if team_dt is None or player_dt is None:
        return None
    return {"team": team_dt, "player": player_dt, "cutoff": max(team_dt, player_dt)}


def parse_incumbent_trained_at(models_dir):
    """Backwards-compatible alias for the incumbent cutoff datetime."""
    cutoffs = parse_incumbent_cutoffs(models_dir)
    if cutoffs is None:
        return None
    return cutoffs["cutoff"]


def _validate_incumbent_metadata(models_dir):
    """Validate the incumbent metadata/calibrator.

    Returns (cutoffs, None) or (None, reason).
    """
    team_path = os.path.join(models_dir, TEAM_META_FILENAME)
    player_path = os.path.join(models_dir, PLAYER_META_FILENAME)
    if not os.path.isfile(team_path):
        return None, f"missing incumbent metadata file: {TEAM_META_FILENAME}"
    team_meta = _load_meta(team_path)
    if team_meta is None:
        return None, f"unreadable incumbent metadata file: {TEAM_META_FILENAME}"
    if _meta_cutoff(team_meta) is None:
        return None, (
            f"{TEAM_META_FILENAME} has no parseable data_max_date or trained_at"
        )
    if not os.path.isfile(player_path):
        return None, f"missing incumbent metadata file: {PLAYER_META_FILENAME}"
    player_meta = _load_meta(player_path)
    if player_meta is None:
        return None, f"unreadable incumbent metadata file: {PLAYER_META_FILENAME}"
    if _meta_cutoff(player_meta) is None:
        return None, (
            f"{PLAYER_META_FILENAME} has no parseable data_max_date or trained_at"
        )
    team_dt = _meta_cutoff(team_meta)
    player_dt = _meta_cutoff(player_meta)
    if team_meta.get("has_calibrator") and not os.path.exists(
        os.path.join(models_dir, CALIBRATOR_FILENAME)
    ):
        return None, f"missing required staged file: {CALIBRATOR_FILENAME}"
    cutoffs = {"team": team_dt, "player": player_dt,
               "cutoff": max(team_dt, player_dt)}
    return cutoffs, None


# ---------------------------------------------------------------------------
# Holdout selection (fail-closed)
# ---------------------------------------------------------------------------
def select_holdout_games(games_df, cutoff, min_games=MIN_HOLDOUT_GAMES):
    """Return (holdout_games_df, None) or (None, reason).

    The holdout is every cached game with ``game_date`` strictly after the
    incumbent cutoff.
    """
    cutoff_str = _date_str(cutoff)
    if games_df is None or games_df.empty:
        return None, "no cached game results"
    dates = games_df["game_date"].astype(str).str[:10]
    mask = dates > cutoff_str
    n = int(mask.sum())
    if n < min_games:
        return None, (
            f"insufficient new data: {n} cached games after incumbent cutoff "
            f"{cutoff_str} (need {min_games})"
        )
    return games_df[mask], None


def select_holdout_team_rows(X, y_w, y_m, meta, cutoff):
    """Select the holdout team-dataset rows (identical for both models).

    Returns (X_sel, y_w_sel, y_m_sel) or None when no rows are selected.
    """
    if X is None or meta is None:
        return None
    cutoff_str = _date_str(cutoff)
    mask = np.asarray([str(d)[:10] > cutoff_str for d in meta["game_date"]])
    idx = np.where(mask)[0]
    if len(idx) == 0:
        return None
    X_sel = X.iloc[idx].reset_index(drop=True)
    y_w_sel = np.asarray(y_w)[idx]
    y_m_sel = np.asarray(y_m)[idx]
    return X_sel, y_w_sel, y_m_sel


def select_holdout_prop_rows(datasets, cutoff, min_rows=MIN_HOLDOUT_PROP_ROWS):
    """Select holdout rows per prop type from the built prop datasets.

    Returns (selection, None) where selection maps prop_type ->
    (X_sel, y_sel), or (None, reason).
    """
    cutoff_str = _date_str(cutoff)
    selection = {}
    for pt in PlayerPropModelTrainer.PROP_TYPES:
        if pt not in datasets:
            return None, f"no prop dataset for {pt}"
        X, y, _y_min, meta = datasets[pt]
        if X is None or meta is None:
            return None, f"no prop dataset for {pt}"
        mask = np.asarray([str(d)[:10] > cutoff_str for d in meta["game_date"]])
        idx = np.where(mask)[0]
        if len(idx) < min_rows:
            return None, (
                f"insufficient new data for {pt}: {len(idx)} holdout rows "
                f"(need {min_rows})"
            )
        selection[pt] = (X.iloc[idx].reset_index(drop=True), np.asarray(y)[idx])
    return selection, None


# ---------------------------------------------------------------------------
# Holdout split planning
# ---------------------------------------------------------------------------
def plan_holdout_split(games, cutoff, prop_counts=None, min_games=MIN_HOLDOUT_GAMES,
                       min_prop_rows=MIN_HOLDOUT_PROP_ROWS):
    """Plan the common holdout.

    The earliest new date(s) after ``cutoff`` are reserved for challenger
    training (at least one new date must remain); the latest suffix is the
    holdout and must satisfy ``min_games`` games and ``min_prop_rows``
    rows per prop stat.

    Returns (plan, None) or (None, reason).
    """
    cutoff_str = _date_str(cutoff)
    if games is None or games.empty or "game_date" not in games.columns:
        return None, "insufficient new data: no cached game dates"
    counts = games["game_date"].astype(str).str[:10].value_counts()
    all_dates = sorted(counts.index.tolist())
    new_dates = [d for d in all_dates if d > cutoff_str]
    if not new_dates:
        return None, "insufficient new data: no new dates after cutoff"

    if prop_counts is None:
        prop_types = list(PlayerPropModelTrainer.PROP_TYPES)
    else:
        prop_types = list(prop_counts.keys()) or list(PlayerPropModelTrainer.PROP_TYPES)
    check_props = prop_counts is not None

    for k in range(len(new_dates) - 1, 0, -1):
        holdout_dates = new_dates[k:]
        holdout_games = int(sum(int(counts[d]) for d in holdout_dates))
        if holdout_games < min_games:
            continue
        prop_totals = {}
        prop_ok = True
        if check_props:
            for pt in prop_types:
                table = (prop_counts or {}).get(pt) or {}
                total = int(sum(int(table.get(d, 0)) for d in holdout_dates))
                if total < min_prop_rows:
                    prop_ok = False
                    break
                prop_totals[pt] = total
        if not prop_ok:
            continue
        train_dates = new_dates[:k]
        plan = {
            "holdout_dates": holdout_dates,
            "train_max_date": train_dates[-1],
            "train_new_dates": train_dates,
            "holdout_games": holdout_games,
            "holdout_prop_rows": prop_totals,
        }
        return plan, None

    first_pt = prop_types[0] if prop_types else "Points"
    return None, (
        f"insufficient new data: no holdout suffix with >= {min_games} games "
        f"and >= {min_prop_rows} prop rows for {first_pt}"
    )


def _prop_date_counts(datasets):
    """Per-prop, per-date row counts from the built prop datasets."""
    counts = {}
    for pt in PlayerPropModelTrainer.PROP_TYPES:
        table = {}
        if pt in datasets:
            entry = datasets[pt]
            if len(entry) >= 4:
                meta = entry[3]
                if meta is not None and "game_date" in meta.columns:
                    for d, n in meta["game_date"].value_counts().items():
                        table[str(d)[:10]] = int(n)
        counts[pt] = table
    return counts


# ---------------------------------------------------------------------------
# Team holdout alignment between incumbent and candidate selections
# ---------------------------------------------------------------------------
def _align_team_holdout_selections(inc_sel, cand_sel):
    """Align two holdout team selections (same rows, possibly reordered).

    Each selection is ``(X, y_w, y_m, meta)``. Returns the two selections
    reordered to a common (incumbent) order. Raises ValueError on key or
    target mismatch.
    """
    inc_X, inc_y_w, inc_y_m, inc_meta = inc_sel
    cand_X, cand_y_w, cand_y_m, cand_meta = cand_sel

    inc_ids = ([str(g) for g in inc_meta["game_id"].tolist()]
               if "game_id" in inc_meta.columns else [])
    cand_ids = ([str(g) for g in cand_meta["game_id"].tolist()]
                if "game_id" in cand_meta.columns else [])
    if set(inc_ids) != set(cand_ids):
        raise ValueError("holdout key mismatch between incumbent and candidate selections")
    if len(inc_ids) != len(set(inc_ids)):
        raise ValueError("duplicate game_id in incumbent holdout selection")

    inc_pos = {g: i for i, g in enumerate(inc_ids)}
    cand_pos = {g: i for i, g in enumerate(cand_ids)}

    order = inc_ids
    inc_idx = [inc_pos[g] for g in order]
    cand_idx = [cand_pos[g] for g in order]

    inc_y_w = np.asarray(inc_y_w)
    inc_y_m = np.asarray(inc_y_m, dtype=float)
    cand_y_w = np.asarray(cand_y_w)
    cand_y_m = np.asarray(cand_y_m, dtype=float)

    for i, g in enumerate(order):
        if int(inc_y_w[inc_idx[i]]) != int(cand_y_w[cand_idx[i]]):
            raise ValueError(f"target mismatch for game {g}: winner")
        if not np.allclose(inc_y_m[inc_idx[i]], cand_y_m[cand_idx[i]]):
            raise ValueError(f"target mismatch for game {g}: margin")

    X_inc = inc_X.iloc[inc_idx].reset_index(drop=True)
    X_cand = cand_X.iloc[cand_idx].reset_index(drop=True)
    meta_inc = inc_meta.iloc[inc_idx].reset_index(drop=True)
    meta_cand = cand_meta.iloc[cand_idx].reset_index(drop=True)
    return (X_inc, inc_y_w[inc_idx], inc_y_m[inc_idx], meta_inc), \
           (X_cand, cand_y_w[cand_idx], cand_y_m[cand_idx], meta_cand)


# ---------------------------------------------------------------------------
# Staged validation helpers
# ---------------------------------------------------------------------------
def _record_data_max_date(models_dir, date):
    """Record `date` as data_max_date in both incumbent metadata files."""
    for name in (TEAM_META_FILENAME, PLAYER_META_FILENAME):
        path = os.path.join(models_dir, name)
        meta = _load_meta(path)
        if not isinstance(meta, dict):
            raise ValueError(f"missing or unreadable {name}")
        meta["data_max_date"] = date
        joblib.dump(meta, path)


def _validate_staged_metadata(staging_dir):
    """Validate the staged metadata files (both required; the calibrator
    is required only when the team metadata declares it)."""
    for name in (TEAM_META_FILENAME, PLAYER_META_FILENAME):
        path = os.path.join(staging_dir, name)
        if not os.path.exists(path):
            raise ValueError(f"missing required staged file: {name}")
        meta = _load_meta(path)
        if not isinstance(meta, dict):
            raise ValueError(f"staged {name} must be a dict")
    team_meta = _load_meta(os.path.join(staging_dir, TEAM_META_FILENAME))
    if team_meta.get("has_calibrator") and not os.path.exists(
        os.path.join(staging_dir, CALIBRATOR_FILENAME)
    ):
        raise ValueError(f"missing required staged file: {CALIBRATOR_FILENAME}")


def _require_backup(backup):
    """Require a valid backup directory."""
    if not backup or not os.path.isdir(backup):
        raise ValueError(f"backup directory not found: {backup}")
    return backup


# ---------------------------------------------------------------------------
# Metrics
# ---------------------------------------------------------------------------
def team_eval_metrics(trainer, X, y_winner, y_margin):
    """Brier / margin error of `trainer` on the shared holdout team rows."""
    from sklearn.metrics import brier_score_loss

    n = len(X)
    if n == 0:
        raise ValueError("no holdout team rows to evaluate")
    probs, margins = [], []
    for i in range(n):
        f = {c: float(X.iloc[i][c]) for c in X.columns}
        p = trainer._predict_winner_from_features(f)
        if p is None:
            raise ValueError(f"team winner prediction unavailable on row {i}")
        m = trainer.predict_margin(matchup_features=f)
        if m is None:
            raise ValueError(f"team margin prediction unavailable on row {i}")
        if not 0 <= float(p) <= 1 or not np.isfinite(float(m)):
            raise ValueError(f"invalid team prediction on row {i}")
        probs.append(float(p))
        margins.append(float(m))

    y_w = np.asarray(y_winner).astype(int)
    y_m = np.asarray(y_margin, dtype=float)
    if len(y_w) != n or len(y_m) != n:
        raise ValueError("target length mismatch")
    p = np.clip(np.asarray(probs, dtype=float), 1e-6, 1.0 - 1e-6)
    brier = float(brier_score_loss(y_w, p))
    err = np.asarray(margins, dtype=float) - y_m
    rmse = float(np.sqrt(np.mean(err ** 2)))
    mae = float(np.mean(np.abs(err)))
    return {
        "team_winner_brier": brier,
        "team_margin_rmse": rmse,
        "team_margin_mae": mae,
        "n_team_rows": n,
    }


def prop_eval_metrics(trainer, prop_type, X, y):
    """MAE/RMSE of `trainer`'s predictions vs actual values for one prop."""
    n = len(X)
    if n == 0:
        raise ValueError(f"no holdout rows for {prop_type}")
    vals = []
    for i in range(n):
        f = {c: float(X.iloc[i][c]) for c in X.columns}
        pred = trainer.predict(prop_type, f)
        if pred is None or pred.get("predicted_value") is None:
            raise ValueError(f"{prop_type} model did not predict row {i}")
        if not np.isfinite(float(pred["predicted_value"])):
            raise ValueError(f"invalid {prop_type} prediction on row {i}")
        vals.append(float(pred["predicted_value"]))
    actual = np.asarray(y, dtype=float)
    if len(actual) != n:
        raise ValueError(f"{prop_type} target length mismatch")
    err = np.asarray(vals, dtype=float) - actual
    return {
        "mae": float(np.mean(np.abs(err))),
        "rmse": float(np.sqrt(np.mean(err ** 2))),
        "n_rows": n,
    }


def evaluate_promotion(metrics_cand, metrics_inc, tol=1e-9):
    """Strict promotion rule.

    The candidate must not be worse than the incumbent on any metric
    (ties allowed) and must be strictly better on at least one.
    Returns (ok, failures).
    """
    checks = [
        ("team_winner_brier", metrics_cand["team_winner_brier"], metrics_inc["team_winner_brier"]),
        ("team_margin_rmse", metrics_cand["team_margin_rmse"], metrics_inc["team_margin_rmse"]),
        ("team_margin_mae", metrics_cand["team_margin_mae"], metrics_inc["team_margin_mae"]),
    ]
    for pt in PlayerPropModelTrainer.PROP_TYPES:
        checks.append((f"prop:{pt}.mae",
                       metrics_cand["props"][pt]["mae"], metrics_inc["props"][pt]["mae"]))
        checks.append((f"prop:{pt}.rmse",
                       metrics_cand["props"][pt]["rmse"], metrics_inc["props"][pt]["rmse"]))

    failures = []
    any_improvement = False
    for name, cand_val, inc_val in checks:
        if not np.isfinite(cand_val) or not np.isfinite(inc_val):
            failures.append(name)
        elif cand_val > inc_val + tol:
            failures.append(name)
        elif cand_val < inc_val - tol:
            any_improvement = True
    if not any_improvement:
        failures.append("no_strict_improvement")
    return (len(failures) == 0), failures


# ---------------------------------------------------------------------------
# Training (candidate pre-cutoff; refit full history)
# ---------------------------------------------------------------------------
_TEAM_PARAM_ATTRS = (
    "feature_params",
    "winner_lr_params",
    "winner_xgb_params",
    "margin_ridge_alpha",
    "margin_huber_alpha",
    "core_features",
)

_PROP_PARAM_ATTRS = ("prop_hparams",)


def _snapshot_tuned_params(team_trainer, prop_trainer):
    """Deep-copy the actual tuned params from the (already tuned) trainers.

    Must be captured from the training trainers *before* they are saved and
    reloaded: ``load_models`` does not restore every tuned attribute (e.g.
    the team margin alphas and ``prop_hparams``), so the reloaded trainers
    cannot be trusted to still carry the tuned values.
    """
    team = {}
    if team_trainer is not None:
        for attr in _TEAM_PARAM_ATTRS:
            if hasattr(team_trainer, attr):
                team[attr] = copy.deepcopy(getattr(team_trainer, attr))
    props = {}
    if prop_trainer is not None:
        for attr in _PROP_PARAM_ATTRS:
            if hasattr(prop_trainer, attr):
                props[attr] = copy.deepcopy(getattr(prop_trainer, attr))
    return {"team": team, "props": props}


def _apply_tuned_params(team_trainer, prop_trainer, snapshot):
    """Write a snapshot from :func:`_snapshot_tuned_params` onto trainers."""
    if not snapshot:
        return
    team_params = snapshot.get("team") or {}
    if team_trainer is not None:
        for attr, value in team_params.items():
            setattr(team_trainer, attr, copy.deepcopy(value))
    prop_params = snapshot.get("props") or {}
    if prop_trainer is not None:
        for attr, value in prop_params.items():
            setattr(prop_trainer, attr, copy.deepcopy(value))


def _fit_team_models(trainer, games_df, box_df, min_rows=MIN_TEAM_TRAIN_ROWS,
                       tune=False):
    if tune:
        X, y_w, y_m, meta = trainer.tune_hyperparameters(games_df, box_df)
    else:
        X, y_w, y_m, meta = trainer.prepare_training_data(games_df, box_df)
    if X is None or len(X) < min_rows:
        raise ValueError(
            f"insufficient team training rows ({0 if X is None else len(X)} < {min_rows})"
        )
    game_dates = meta["game_date"].to_numpy()
    trainer.train_winner_model(X, y_w, game_dates=game_dates)
    trainer.train_margin_model(X, y_m, game_dates=game_dates)


def _fit_prop_models(prop_trainer, games_df, box_df, tune=False):
    prop_trainer.train_all_models(games_df, box_df, min_prior_games=5, tune=tune)
    for pt in PlayerPropModelTrainer.PROP_TYPES:
        if not prop_trainer.is_trained.get(pt, False):
            raise ValueError(f"model missing trained model for {pt}")


def train_candidate_pre_cutoff(games_df, box_df, cutoff, workdir, tune=False):
    """Train the challenger in `workdir` using only data <= cutoff.

    The holdout rows (date > cutoff) are therefore unseen by the
    challenger. Tuning (when enabled) happens on this pre-cutoff training
    window only. The actual tuned team/prop params are snapshotted from the
    training trainers before the saved models are reloaded (reload does not
    restore every tuned attribute), applied onto the reloaded trainers, and
    also returned so a full-history refit can reuse them without retuning.

    Returns (team_trainer, prop_trainer, tuned_params) loaded back from
    `workdir`, where `tuned_params` is a :func:`_snapshot_tuned_params`
    snapshot.
    """
    cutoff_str = _date_str(cutoff)
    if box_df is None:
        box_df = pd.DataFrame()
    pre_games = games_df[games_df["game_date"].astype(str).str[:10] <= cutoff_str]
    if "game_date" in box_df.columns:
        pre_box = box_df[box_df["game_date"].astype(str).str[:10] <= cutoff_str]
    else:
        pre_box = box_df

    team_trainer = TeamBetModelTrainer(model_dir=workdir)
    _fit_team_models(team_trainer, pre_games, pre_box, tune=tune)
    team_trainer.save_models()

    prop_trainer = PlayerPropModelTrainer(model_dir=workdir)
    _fit_prop_models(prop_trainer, pre_games, pre_box, tune=tune)
    prop_trainer.save_models()

    # Snapshot the actual tuned params before reload (see helper docstring).
    tuned_params = _snapshot_tuned_params(team_trainer, prop_trainer)

    cand_team = TeamBetModelTrainer()
    if not cand_team.load_models(workdir):
        raise ValueError("could not reload challenger team models from temp dir")
    cand_props = PlayerPropModelTrainer()
    if not cand_props.load_models(workdir):
        raise ValueError("could not reload challenger prop models from temp dir")
    _apply_tuned_params(cand_team, cand_props, tuned_params)
    return cand_team, cand_props, tuned_params


def load_incumbent_models(models_dir):
    """Load the incumbent team and prop trainers from the active model dir."""
    team_trainer = TeamBetModelTrainer()
    if not team_trainer.load_models(models_dir):
        raise ValueError("could not load incumbent team models")
    prop_trainer = PlayerPropModelTrainer()
    if not prop_trainer.load_models(models_dir):
        raise ValueError("could not load incumbent prop models")
    return team_trainer, prop_trainer


def refit_full_history(games_df, box_df, workdir, tuned_params=None):
    """Refit the NBA common models on the full cached history in `workdir`.

    When `tuned_params` (a :func:`_snapshot_tuned_params` snapshot captured
    from the pre-cutoff challenger trainers) is given, it is applied to the
    fresh trainers before fitting and the models are refit *without*
    retuning, so the full-history refit reuses the exact hyperparameters
    that were tuned on the challenger training window.
    """
    team_trainer = TeamBetModelTrainer(model_dir=workdir)
    prop_trainer = PlayerPropModelTrainer(model_dir=workdir)
    _apply_tuned_params(team_trainer, prop_trainer, tuned_params)

    _fit_team_models(team_trainer, games_df, box_df, tune=False)
    team_trainer.save_models()

    _fit_prop_models(prop_trainer, games_df, box_df, tune=False)
    prop_trainer.save_models()
    return team_trainer, prop_trainer


# ---------------------------------------------------------------------------
# Backup / publish (NFL and unrelated contents preserved)
# ---------------------------------------------------------------------------
def backup_active_models(models_dir, backup_dir):
    """Back up the active models using the existing dated-backup helper.

    Pruning is deferred to publish time so failed publish attempts never
    delete older good backups; identical existing backups are reused to
    avoid accumulating duplicate snapshots across retries.
    """
    from model.train_models import backup_existing_models

    return backup_existing_models(
        models_dir, backup_dir, prune=False, reuse_identical=True,
    )


def publish_nba_models(staging_dir, models_dir):
    """Require validation and rollback support for every publication."""
    from model.nba_publish import publish_nba_models_safely
    publish_nba_models_safely(staging_dir, models_dir)


def _cv_summary(team, props):
    return {
        "team": {key: getattr(team, key, None) for key in (
            "cv_accuracy", "cv_brier", "cv_log_loss", "cv_ece",
            "cv_margin_rmse", "cv_margin_mae")},
        "props": {key: getattr(props, key, None) for key in (
            "minutes_cv_mae", "cv_scores", "cv_rmse", "cv_ou_brier")},
    }


def _team_holdout_selection(trainer, games_df, box_df, cutoff):
    """Build one model's holdout team selection with its own feature params.

    ``prepare_training_data`` builds features from
    ``trainer.feature_params`` (e.g. the incumbent's loaded params vs the
    challenger's tuned params), so incumbent and candidate each get rows
    built the way that trainer itself was trained. Returns
    ``(X_sel, y_w_sel, y_m_sel, meta_sel)`` with meta retained so the
    incumbent/candidate selections can be aligned with
    :func:`_align_team_holdout_selections`. Raises ValueError when no
    holdout rows are selected.
    """
    # prepare_training_data assigns columns on its receiver. Preserve the saved feature order.
    X, y_w, y_m, meta = copy.copy(trainer).prepare_training_data(games_df, box_df)
    if X is None or meta is None:
        raise ValueError("could not build holdout team dataset")
    sel = select_holdout_team_rows(X, y_w, y_m, meta, cutoff)
    if sel is None:
        raise ValueError("no holdout team rows after cutoff")
    X_sel, y_w_sel, y_m_sel = sel
    cutoff_str = _date_str(cutoff)
    mask = np.asarray([str(d)[:10] > cutoff_str for d in meta["game_date"]])
    idx = np.where(mask)[0]
    meta_sel = meta.iloc[idx].reset_index(drop=True)
    return X_sel, y_w_sel, y_m_sel, meta_sel


def _evaluate_model_set(trainer, X, y_w, y_m, prop_selection, prop_trainer):
    """Compute incumbent/candidate metrics on identical holdout rows."""
    metrics = team_eval_metrics(trainer, X, y_w, y_m)
    metrics["props"] = {}
    for pt in PlayerPropModelTrainer.PROP_TYPES:
        Xp, yp = prop_selection[pt]
        metrics["props"][pt] = prop_eval_metrics(prop_trainer, pt, Xp, yp)
    return metrics


# ---------------------------------------------------------------------------
# Orchestration
# ---------------------------------------------------------------------------
def _result_template():
    return {
        "decision": "rejected",
        "reasons": [],
        "metrics": {},
        "holdout": None,
        "backup": None,
        "published": False,
        "dates": None,
        "cv": None,
        "technical_error": None,
    }


def _run_nba_promotion_gate(models_dir, backup_dir, games_df=None, box_df=None,
                            verbose=True, min_holdout_games=MIN_HOLDOUT_GAMES,
                            min_prop_rows=MIN_HOLDOUT_PROP_ROWS, tune=False):
    """Run the NBA common holdout promotion gate.

    The active models are only overwritten when the candidate beats the
    incumbent on every common-holdout metric.
    """
    models_dir = models_dir or MODELS_DIR
    if backup_dir is None:
        backup_dir = os.path.join(
            os.path.dirname(os.path.abspath(models_dir)), "models_backups"
        )

    result = _result_template()

    def _fail(reason, decision="error"):
        result["decision"] = decision
        result["reasons"] = [reason]
        if verbose:
            print(f"  Promotion gate FAILED ({decision}): {reason}")
        return result

    # 1. Incumbent presence.
    canonical_files = nba_common_model_files()
    if not any(os.path.exists(os.path.join(models_dir, f)) for f in canonical_files):
        return _fail(
            "no active NBA common models found: both team_model_metadata.pkl and "
            "player_model_metadata.pkl with data_max_date or trained_at are required",
            decision="no_incumbent",
        )

    # 2. Incumbent metadata validation.
    cutoffs, reason = _validate_incumbent_metadata(models_dir)
    if cutoffs is None:
        return _fail(reason, decision="error")
    cutoff = cutoffs["cutoff"]

    result["dates"] = {"cutoff": _date_str(cutoff)}

    # 3. Cache data.
    if games_df is None:
        games_df = load_clean_game_results()
    if box_df is None:
        if games_df is not None and not games_df.empty:
            box_df = load_clean_player_box_scores(games_df=games_df)
        if box_df is None:
            box_df = pd.DataFrame()
    if games_df is None or games_df.empty:
        return _fail("no cached game results", decision="insufficient_data")

    # 4. Game-date-level holdout plan (min games only; prop rows are
    #    checked once the prop datasets are built).
    plan, plan_reason = plan_holdout_split(
        games_df, cutoff,
        min_games=min_holdout_games, min_prop_rows=min_prop_rows,
    )
    if plan is None:
        return _fail(plan_reason, decision="insufficient_data")

    # 5. Build the full-history datasets (needed for prop counts and for
    #    the identical holdout rows).
    try:
        datasets = build_player_training_datasets(
            games_df, box_df,
            prop_types=tuple(PlayerPropModelTrainer.PROP_TYPES),
            min_prior_games=5,
        )
        for pt in PlayerPropModelTrainer.PROP_TYPES:
            if pt not in datasets or datasets[pt][0] is None:
                raise ValueError(f"no prop dataset for {pt}")
    except Exception as exc:
        return _fail(f"holdout feature construction failed: {exc}")

    # 6. Re-plan with prop row minimums.
    prop_counts = _prop_date_counts(datasets)
    plan, plan_reason = plan_holdout_split(
        games_df, cutoff, prop_counts=prop_counts,
        min_games=min_holdout_games, min_prop_rows=min_prop_rows,
    )
    if plan is None:
        return _fail(plan_reason, decision="insufficient_data")
    train_max_date = plan["train_max_date"]

    # 7. Train the challenger in a temp dir on pre-cutoff data only
    #    (data <= train_max_date).
    workdir = tempfile.mkdtemp(prefix="nba_gate_candidate_")
    try:
        cand_team, cand_props, tuned_params = train_candidate_pre_cutoff(
            games_df, box_df, train_max_date, workdir, tune=tune
        )
    except Exception as exc:
        shutil.rmtree(workdir, ignore_errors=True)
        return _fail(f"challenger training on pre-cutoff data failed: {exc}")
    if verbose:
        print(f"  Challenger trained in temp ({workdir}) on pre-cutoff data only")

    # 8. Select identical holdout rows and evaluate incumbent vs candidate.
    #    Team features are built separately per trainer (each trainer's own
    #    feature_params), then the selections are aligned on game keys with
    #    targets verified identical before either model is scored.
    try:
        prop_selection, reason = select_holdout_prop_rows(
            datasets, train_max_date, min_rows=min_prop_rows
        )
        if prop_selection is None:
            raise ValueError(reason)

        inc_team, inc_props = load_incumbent_models(models_dir)
        inc_sel = _team_holdout_selection(
            inc_team, games_df, box_df, train_max_date
        )
        cand_sel = _team_holdout_selection(
            cand_team, games_df, box_df, train_max_date
        )
        inc_sel, cand_sel = _align_team_holdout_selections(inc_sel, cand_sel)
        X_inc, y_w_inc, y_m_inc, _meta_inc = inc_sel
        X_cand, y_w_cand, y_m_cand, _meta_cand = cand_sel

        inc_metrics = _evaluate_model_set(
            inc_team, X_inc, y_w_inc, y_m_inc, prop_selection, inc_props
        )
        cand_metrics = _evaluate_model_set(
            cand_team, X_cand, y_w_cand, y_m_cand, prop_selection, cand_props
        )
    except Exception as exc:
        shutil.rmtree(workdir, ignore_errors=True)
        return _fail(f"holdout evaluation failed: {exc}")

    metrics = {"incumbent": inc_metrics, "candidate": cand_metrics}
    result["cv"] = {"incumbent": _cv_summary(inc_team, inc_props),
                    "candidate": _cv_summary(cand_team, cand_props)}
    result["metrics"] = metrics
    result["holdout"] = {
        "games": int(plan["holdout_games"]),
        "team_rows": int(len(X_inc)),
        "prop_rows": {pt: int(len(prop_selection[pt][0])) for pt in prop_selection},
    }
    result["dates"] = {
        "cutoff": _date_str(cutoff),
        "train_max_date": train_max_date,
        "holdout_dates": list(plan["holdout_dates"]),
    }

    ok, failures = evaluate_promotion(cand_metrics, inc_metrics)
    if not ok:
        result["decision"] = "rejected"
        result["reasons"] = failures
        if verbose:
            print("  Promotion gate REJECTED: candidate does not beat incumbent on: "
                  + ", ".join(failures))
        shutil.rmtree(workdir, ignore_errors=True)
        return result

    if verbose:
        print("  Promotion gate PASSED: candidate beats incumbent on all "
              "common-holdout metrics")

    # 9. Promote: backup, refit full history, publish safely.
    result["decision"] = "promote"
    backup_path = None
    staging_dir = None
    try:
        backup_path = backup_active_models(models_dir, backup_dir)
        result["backup"] = backup_path
        _require_backup(backup_path)
        staging_dir = tempfile.mkdtemp(prefix="nba_gate_staging_")
        refit_full_history(games_df, box_df, staging_dir, tuned_params=tuned_params)
        data_max = _max_game_date_str(games_df)
        if data_max is None:
            raise ValueError("could not determine data_max_date for staged models")
        _record_data_max_date(staging_dir, data_max)
        _validate_staged_metadata(staging_dir)
        verify_incumbent(models_dir)
        publish_nba_models(staging_dir, models_dir)
        result["published"] = True
        # Prune old backups only after a successful publish. Failed publish
        # attempts must never delete older good backups.
        try:
            from model.train_models import backup_existing_models as _prune_backups

            _prune_backups(models_dir, backup_dir, prune=True, create=False)
        except Exception:
            pass
        shutil.rmtree(staging_dir, ignore_errors=True)
        if verbose:
            print(f"  Promoted: backup={backup_path}")
    except Exception as exc:
        shutil.rmtree(workdir, ignore_errors=True)
        if staging_dir:
            shutil.rmtree(staging_dir, ignore_errors=True)
        result["decision"] = "publish_failed"
        result["reasons"] = [f"promotion publish failed: {exc}"]
        if verbose:
            print(f"  Promotion gate FAILED during publish: {exc}")
        return result

    shutil.rmtree(workdir, ignore_errors=True)
    if verbose:
        print("  NBA common models published (NFL and unrelated contents preserved)")
    return result


# The guarded runner: the wrapper binds models_dir/backup_dir and then calls
# the implementation with (models_dir, backup_dir, *args, **kwargs).
run_nba_promotion_gate = guarded_training(_run_nba_promotion_gate)


def run_promotion_gate(models_dir=None, backup_dir=None, **kwargs):
    """Thin wrapper used by ``model/train_models.py``."""
    return run_nba_promotion_gate(models_dir=models_dir, backup_dir=backup_dir, **kwargs)
