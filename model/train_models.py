"""
Model Training Script for NBA Betting Predictions (No Odds API calls).

Trains strictly date-aligned, leak-free team winner/margin models and two-stage
player prop models using `model.feature_store` and chronological walk-forward CV.

Usage:
    python3 model/train_models.py --cached
    python3 model/train_models.py --cached --tune
    python3 model/train_models.py --days 200 --cached --tune
    python3 model/train_models.py --cached --espn          # ESPN sync, then train
"""
import argparse
from datetime import datetime, timedelta
import os
import shutil
import sys
import tempfile
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from model.balldontlie_data import fetch_recent_games, fetch_recent_player_box_scores
from model.database import get_connection, save_game_result, save_model_training_record, save_player_game_stats
from model.feature_store import load_clean_game_results, load_clean_player_box_scores
from model.model_trainer import PlayerPropModelTrainer, TeamBetModelTrainer
from model.espn_sync import DEFAULT_ESPN_SEASON, sync_espn_season
from model.nba_publish import promotion_lock
from model.nba_promotion_gate import (
    _record_data_max_date, _max_game_date_str,
    nba_common_model_files,
    parse_incumbent_trained_at,
    publish_nba_models,
    run_nba_promotion_gate,
)

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODELS_DIR = os.path.join(PROJECT_ROOT, "data", "models")
MODELS_BACKUP_DIR = os.path.join(PROJECT_ROOT, "data", "models_backups")
MAX_MODEL_BACKUPS = 5


def backup_existing_models(models_dir=MODELS_DIR, backup_dir=MODELS_BACKUP_DIR,
                           max_backups=MAX_MODEL_BACKUPS, *, prune=True,
                           reuse_identical=False, create=True):
    """Copy current trained models into a new dated folder under `backup_dir`.

    Each call creates `backup_dir/models_YYYYMMDD_HHMMSS[_ffffff]/` (a
    microsecond suffix avoids collisions within the same second, so names sort
    chronologically) and prunes all but the
    `max_backups` most recent backups. Returns the new backup path, or None if
    there was nothing to back up.

    When ``reuse_identical`` is True, an existing dated backup whose contents are
    verified identical to ``models_dir`` is reused instead of creating a duplicate
    snapshot. When ``prune`` is False, pruning is deferred (the caller is
    responsible for pruning after a successful publish). When ``create`` is False,
    no backup is created and only pruning is performed.
    """
    def _dirs_identical(a, b):
        try:
            a_names = sorted(os.listdir(a))
            b_names = sorted(os.listdir(b))
        except OSError:
            return False
        if a_names != b_names:
            return False
        for name in a_names:
            pa, pb = os.path.join(a, name), os.path.join(b, name)
            a_dir, b_dir = os.path.isdir(pa), os.path.isdir(pb)
            if a_dir != b_dir:
                return False
            if a_dir:
                if not _dirs_identical(pa, pb):
                    return False
            else:
                try:
                    if os.path.getsize(pa) != os.path.getsize(pb):
                        return False
                    with open(pa, "rb") as fa, open(pb, "rb") as fb:
                        if fa.read() != fb.read():
                            return False
                except OSError:
                    return False
        return True

    def _prune_backups():
        if max_backups and max_backups > 0 and os.path.isdir(backup_dir):
            backups = sorted(
                d for d in os.listdir(backup_dir)
                if d.startswith("models_") and os.path.isdir(os.path.join(backup_dir, d))
            )
            for old in backups[:-max_backups]:
                shutil.rmtree(os.path.join(backup_dir, old), ignore_errors=True)

    if not create:
        _prune_backups()
        return None

    if not os.path.isdir(models_dir) or not os.listdir(models_dir):
        return None
    os.makedirs(backup_dir, exist_ok=True)

    if reuse_identical and os.path.isdir(backup_dir):
        # Reuse a verified identical dated backup for retries (prefer latest).
        existing = sorted(
            d for d in os.listdir(backup_dir)
            if d.startswith("models_") and os.path.isdir(os.path.join(backup_dir, d))
        )
        # Only the latest backup can be reused safely. An older matching
        # version may itself fall outside the retention window after publish.
        for name in existing[-1:]:
            candidate = os.path.join(backup_dir, name)
            if _dirs_identical(models_dir, candidate):
                if prune:
                    _prune_backups()
                return candidate

    now = datetime.now()
    base = f"models_{now.strftime('%Y%m%d_%H%M%S')}"
    # Names sort chronologically: if this second was already used, append microseconds.
    if any(d == base or d.startswith(base + "_") for d in os.listdir(backup_dir)):
        base = f"{base}_{now.strftime('%f')}"
    dest = os.path.join(backup_dir, base)
    counter = 1
    while os.path.exists(dest):
        dest = os.path.join(backup_dir, f"{base}_{counter:02d}")
        counter += 1
    shutil.copytree(models_dir, dest)
    print(f"  Backed up existing models: {models_dir} -> {dest}")

    if prune:
        _prune_backups()
    return dest


def _has_nba_incumbent(models_dir):
    """Return True when any canonical NBA common model file exists."""
    if not models_dir or not os.path.isdir(models_dir):
        return False
    try:
        names = list(nba_common_model_files())
    except Exception:
        names = [
            "team_winner_model.pkl", "team_margin_model.pkl", "team_scaler.pkl",
            "team_feature_columns.pkl", "team_calibrator.pkl", "team_model_metadata.pkl",
            "player_minutes_model.pkl", "player_model_metadata.pkl",
        ]
        for pt in ("Points", "Rebounds", "Assists", "3-Pointers"):
            prefix = pt.lower().replace("-", "")
            names += [
                f"player_{prefix}_model.pkl",
                f"player_{prefix}_scaler.pkl",
                f"player_{prefix}_features.pkl",
            ]
    return any(os.path.exists(os.path.join(models_dir, name)) for name in names)


def _load_model_metadata(models_dir, filename):
    """Load a joblib metadata dict from ``models_dir`` ({} on any failure)."""
    if not models_dir:
        return {}
    try:
        import joblib

        obj = joblib.load(os.path.join(models_dir, filename))
    except Exception:
        return {}
    return obj if isinstance(obj, dict) else {}


def _numeric(value):
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _fmt_metric(value, digits=4):
    num = _numeric(value)
    return "N/A" if num is None else f"{num:.{digits}f}"


def _games_date_range(games_df):
    if games_df is None:
        return None, None
    try:
        if games_df.empty or "game_date" not in games_df.columns:
            return None, None
        return (
            str(games_df["game_date"].min())[:10],
            str(games_df["game_date"].max())[:10],
        )
    except Exception:
        return None, None


def _is_technical_gate_failure(gate_result):
    """True when a gate/training result denotes a technical failure.

    Clean gate verdicts (promote / rejected on metrics / insufficient new
    data / no incumbent) are not technical errors; failures the gate was
    unable to complete (its ``... failed: ...`` reasons) are.
    """
    if not isinstance(gate_result, dict):
        return True
    if gate_result.get("technical_error"):
        return True
    if str(gate_result.get("decision") or "").lower() in ("error", "publish_failed"):
        return True
    reasons = gate_result.get("reasons") or gate_result.get("errors") or []
    if isinstance(reasons, str):
        reasons = [reasons]
    for reason in reasons or []:
        text = str(reason).lower()
        if "failed" in text or "exception" in text or "traceback" in text:
            return True
    return False


def _report_promotion_outcome(gate_result, models_dir=None, games_df=None,
                              cutoff=None, cv_metrics=None, verbose=True):
    """Print outcome, both holdout metric sets, dates, backup and CV."""
    if not verbose:
        return
    if not isinstance(gate_result, dict):
        print(f"Promotion outcome: error (invalid gate result: {gate_result!r})")
        return
    decision = gate_result.get("decision") or gate_result.get("outcome") or "unknown"
    print(f"Promotion outcome: {decision}")

    reasons = gate_result.get("reasons") or gate_result.get("errors") or []
    if isinstance(reasons, str):
        reasons = [reasons]
    if reasons:
        print(f"  Reasons: {', '.join(str(r) for r in reasons)}")

    if cutoff is not None:
        print(f"  Incumbent cutoff (trained_at): {cutoff}")
    start, end = _games_date_range(games_df)
    if start is not None:
        try:
            n_games = len(games_df)
        except Exception:
            n_games = "?"
        print(f"  Data dates: {start} -> {end} ({n_games} games)")

    gate_dates = gate_result.get("dates")
    if isinstance(gate_dates, dict) and gate_dates:
        parts = []
        for key in ("cutoff", "incumbent_team_cutoff", "incumbent_player_cutoff",
                    "data_max_date", "train_max_date", "holdout_start",
                    "holdout_end", "new_date_count"):
            if gate_dates.get(key) is not None:
                parts.append(f"{key}={gate_dates[key]}")
        for key, value in gate_dates.items():
            if key not in ("cutoff", "incumbent_team_cutoff", "incumbent_player_cutoff",
                           "data_max_date", "train_max_date", "holdout_start",
                           "holdout_end", "new_date_count") and value is not None:
                parts.append(f"{key}={value}")
        if parts:
            print(f"  Dates: {', '.join(parts)}")

    holdout = gate_result.get("holdout")
    if isinstance(holdout, dict) and holdout:
        print(f"  Holdout: {holdout}")

    backup = gate_result.get("backup")
    print(f"  Backup: {backup if backup else 'none'}")

    metrics = gate_result.get("metrics") if isinstance(gate_result.get("metrics"), dict) else {}
    inc = metrics.get("incumbent") or gate_result.get("incumbent_metrics") or {}
    cand = metrics.get("candidate") or gate_result.get("candidate_metrics") or {}
    for label, m in (("Incumbent", inc), ("Candidate", cand)):
        if not isinstance(m, dict) or not m:
            print(f"  {label} metrics: unavailable")
            continue
        print(
            f"  {label} metrics: Brier={_fmt_metric(m.get('team_winner_brier'))} | "
            f"MarginRMSE={_fmt_metric(m.get('team_margin_rmse'), 2)} | "
            f"MarginMAE={_fmt_metric(m.get('team_margin_mae'), 2)}"
        )
        props = m.get("props") if isinstance(m.get("props"), dict) else {}
        for pt in sorted(props):
            pm = props.get(pt) or {}
            print(
                f"    {pt}: MAE={_fmt_metric(pm.get('mae'), 3)} | "
                f"RMSE={_fmt_metric(pm.get('rmse'), 3)}"
            )

    gate_cv = gate_result.get("cv")
    if isinstance(gate_cv, dict) and gate_cv:
        for label in ("incumbent", "candidate"):
            entry = gate_cv.get(label)
            if not isinstance(entry, dict) or not entry:
                continue
            team_cv = entry.get("team") if isinstance(entry.get("team"), dict) else entry
            print(
                f"  {label.capitalize()} CV: "
                f"Accuracy={_fmt_metric(team_cv.get('cv_accuracy'), 3)} | "
                f"Brier={_fmt_metric(team_cv.get('cv_brier'))} | "
                f"LogLoss={_fmt_metric(team_cv.get('cv_log_loss'))} | "
                f"ECE={_fmt_metric(team_cv.get('cv_ece'))} | "
                f"MarginRMSE={_fmt_metric(team_cv.get('cv_margin_rmse'), 2)} | "
                f"MarginMAE={_fmt_metric(team_cv.get('cv_margin_mae'), 2)}"
            )
            props_cv = entry.get("props") if isinstance(entry.get("props"), dict) else {}
            if props_cv.get("minutes_cv_mae") is not None:
                print(f"    {label} props CV minutes MAE={_fmt_metric(props_cv.get('minutes_cv_mae'), 3)}")

    cv = dict(cv_metrics or {})
    if models_dir:
        meta = _load_model_metadata(models_dir, "team_model_metadata.pkl")
        for key in ("cv_accuracy", "cv_brier", "cv_log_loss", "cv_ece",
                    "cv_margin_rmse", "cv_margin_mae", "margin_residual_std"):
            if key not in cv and meta.get(key) is not None:
                cv[key] = meta.get(key)
    if cv:
        parts = []
        if cv.get("cv_accuracy") is not None:
            parts.append(f"Accuracy={_fmt_metric(cv.get('cv_accuracy'), 3)}")
        if cv.get("cv_brier") is not None:
            parts.append(f"Brier={_fmt_metric(cv.get('cv_brier'))}")
        if cv.get("cv_log_loss") is not None:
            parts.append(f"LogLoss={_fmt_metric(cv.get('cv_log_loss'))}")
        if cv.get("cv_ece") is not None:
            parts.append(f"ECE={_fmt_metric(cv.get('cv_ece'))}")
        if cv.get("cv_margin_rmse") is not None:
            parts.append(f"MarginRMSE={_fmt_metric(cv.get('cv_margin_rmse'), 2)}")
        if cv.get("cv_margin_mae") is not None:
            parts.append(f"MarginMAE={_fmt_metric(cv.get('cv_margin_mae'), 2)}")
        print(f"  Active team CV: {' | '.join(parts) if parts else cv}")
    else:
        print("  Active team CV: unavailable")
    if models_dir:
        player = _load_model_metadata(models_dir, "player_model_metadata.pkl")
        for stat, mae in (player.get("cv_scores") or {}).items():
            rmse = (player.get("cv_rmse") or {}).get(stat)
            brier = (player.get("cv_ou_brier") or {}).get(stat)
            print(f"  Active {stat} CV: MAE={_fmt_metric(mae, 3)} | "
                  f"RMSE={_fmt_metric(rmse, 3)} | O/U Brier={_fmt_metric(brier)}")


def _record_promotion_training(cv_accuracy, training_samples, days_back, mode,
                               tune, decision, backup, gate_result):
    """Persist a training-history row; only called after a publish."""
    cand = {}
    if isinstance(gate_result, dict):
        metrics = gate_result.get("metrics") if isinstance(gate_result.get("metrics"), dict) else {}
        cand = metrics.get("candidate") or {}
    notes_parts = [f"{decision} via NBA promotion gate ({mode}, tune={tune})"]
    if backup:
        notes_parts.append(f"backup={backup}")
    if isinstance(cand, dict) and cand.get("team_winner_brier") is not None:
        notes_parts.append(f"holdout Brier={_fmt_metric(cand.get('team_winner_brier'))}")
    try:
        save_model_training_record(
            model_type="date_aligned_team_ensemble",
            training_samples=int(training_samples or 0),
            cv_accuracy=float(_numeric(cv_accuracy) if _numeric(cv_accuracy) is not None else 0.0),
            lookback_days=int(days_back or 365),
            notes=" | ".join(notes_parts),
        )
    except Exception as exc:
        print(f"Warning: NBA models published but training history could not be recorded: {exc}")


def _promoted_team_model_result(models_dir, gate_result, games_df):
    meta = _load_model_metadata(models_dir, "team_model_metadata.pkl")
    cv_accuracy = _numeric(meta.get("cv_accuracy"))
    if cv_accuracy is None and isinstance(gate_result, dict):
        gate_cv = gate_result.get("cv") if isinstance(gate_result.get("cv"), dict) else {}
        cand_cv = gate_cv.get("candidate") if isinstance(gate_cv.get("candidate"), dict) else {}
        cand_team_cv = cand_cv.get("team") if isinstance(cand_cv.get("team"), dict) else cand_cv
        cv_accuracy = _numeric(cand_team_cv.get("cv_accuracy"))
    if cv_accuracy is None and isinstance(gate_result, dict):
        cv_accuracy = _numeric(gate_result.get("cv_accuracy"))
    if cv_accuracy is None:
        cv_accuracy = 0.0
    samples = 0
    try:
        if games_df is not None:
            samples = len(games_df)
    except Exception:
        samples = 0
    if not samples and isinstance(gate_result, dict):
        holdout = gate_result.get("holdout") or {}
        if isinstance(holdout, dict):
            samples = int(_numeric(holdout.get("team_rows")) or 0)
    metrics = {}
    if isinstance(gate_result, dict) and isinstance(gate_result.get("metrics"), dict):
        metrics = gate_result["metrics"].get("candidate") or {}
    try:
        importance = list(meta.get("feature_importance") or [])[:10]
    except Exception:
        importance = []
    cv = {
        key: meta.get(key)
        for key in ("cv_accuracy", "cv_brier", "cv_log_loss", "cv_ece",
                    "cv_margin_rmse", "cv_margin_mae", "margin_residual_std")
        if meta.get(key) is not None
    }
    if isinstance(gate_result, dict) and isinstance(gate_result.get("cv"), dict):
        cand_cv = gate_result["cv"].get("candidate") or {}
        if isinstance(cand_cv, dict):
            cand_team_cv = cand_cv.get("team") if isinstance(cand_cv.get("team"), dict) else cand_cv
            for key in ("cv_brier", "cv_log_loss", "cv_ece",
                        "cv_margin_rmse", "cv_margin_mae", "margin_residual_std"):
                if cv.get(key) is None and cand_team_cv.get(key) is not None:
                    cv[key] = cand_team_cv.get(key)
    cv["cv_accuracy"] = cv_accuracy
    return {
        "cv_accuracy": cv_accuracy,
        "cv_brier": cv.get("cv_brier"),
        "cv_log_loss": cv.get("cv_log_loss"),
        "cv_ece": cv.get("cv_ece"),
        "cv_margin_rmse": cv.get("cv_margin_rmse"),
        "cv_margin_mae": cv.get("cv_margin_mae"),
        "margin_residual_std": cv.get("margin_residual_std"),
        "feature_importance": importance,
        "samples": samples,
        "trained": True,
        "cv": cv,
        "holdout_metrics": metrics,
    }


def _promoted_player_model_result(models_dir, gate_result):
    meta = _load_model_metadata(models_dir, "player_model_metadata.pkl")
    holdout_props = {}
    if isinstance(gate_result, dict) and isinstance(gate_result.get("metrics"), dict):
        cand = gate_result["metrics"].get("candidate") or {}
        if isinstance(cand, dict):
            holdout_props = cand.get("props") or {}
    gate_props_cv = {}
    if isinstance(gate_result, dict) and isinstance(gate_result.get("cv"), dict):
        cand_cv = gate_result["cv"].get("candidate") or {}
        if isinstance(cand_cv, dict) and isinstance(cand_cv.get("props"), dict):
            gate_props_cv = cand_cv["props"]
    return {
        "minutes_cv_mae": meta.get("minutes_cv_mae") if meta.get("minutes_cv_mae") is not None else gate_props_cv.get("minutes_cv_mae"),
        "cv_scores": meta.get("cv_scores") or gate_props_cv.get("cv_scores") or {},
        "cv_rmse": meta.get("cv_rmse") or gate_props_cv.get("cv_rmse") or {},
        "cv_ou_brier": meta.get("cv_ou_brier") or gate_props_cv.get("cv_ou_brier") or {},
        "feature_importance": meta.get("feature_importance") or {},
        "trained": True,
        "holdout_metrics": holdout_props,
    }


def _bootstrap_team_result(team_trainer, samples):
    try:
        importance = list(getattr(team_trainer, "feature_importance", []) or [])[:10]
    except Exception:
        importance = []
    cv_accuracy = _numeric(getattr(team_trainer, "cv_accuracy", None))
    cv = {
        "cv_accuracy": cv_accuracy if cv_accuracy is not None else 0.0,
        "cv_brier": getattr(team_trainer, "cv_brier", None),
        "cv_log_loss": getattr(team_trainer, "cv_log_loss", None),
        "cv_ece": getattr(team_trainer, "cv_ece", None),
        "cv_margin_rmse": getattr(team_trainer, "cv_margin_rmse", None),
        "cv_margin_mae": getattr(team_trainer, "cv_margin_mae", None),
        "margin_residual_std": getattr(team_trainer, "margin_residual_std", None),
    }
    return {
        "cv_accuracy": cv["cv_accuracy"],
        "cv_brier": cv["cv_brier"],
        "cv_log_loss": cv["cv_log_loss"],
        "cv_ece": cv["cv_ece"],
        "cv_margin_rmse": cv["cv_margin_rmse"],
        "cv_margin_mae": cv["cv_margin_mae"],
        "margin_residual_std": cv["margin_residual_std"],
        "feature_importance": importance,
        "samples": samples,
        "trained": True,
        "cv": cv,
    }


def _bootstrap_player_result(prop_trainer):
    return {
        "minutes_cv_mae": getattr(prop_trainer, "minutes_cv_mae", None),
        "cv_scores": getattr(prop_trainer, "cv_scores", {}) or {},
        "cv_rmse": getattr(prop_trainer, "cv_rmse", {}) or {},
        "cv_ou_brier": getattr(prop_trainer, "cv_ou_brier", {}) or {},
        "feature_importance": getattr(prop_trainer, "feature_importance", {}) or {},
        "trained": bool(getattr(prop_trainer, "is_trained", None)),
    }


def _bootstrap_initial_models(games_df, box_scores_df, models_dir, tune=False, verbose=True):
    """Train initial NBA models into a temp dir and publish them safely.

    Only called when no incumbent NBA models exist. Returns
    ``(published, team_result, player_result, errors, technical_error)``;
    on any failure nothing is published into ``models_dir``.
    """
    errors = []
    staging_dir = tempfile.mkdtemp(prefix="nba_bootstrap_")
    try:
        if verbose:
            print(f"  No incumbent NBA models; bootstrapping into temp dir {staging_dir}")
        team_trainer = TeamBetModelTrainer(model_dir=staging_dir)
        if tune:
            X_team, y_winner, y_margin, meta_team = team_trainer.tune_hyperparameters(
                games_df, box_scores_df
            )
        else:
            X_team, y_winner, y_margin, meta_team = team_trainer.prepare_training_data(
                games_df, box_scores_df
            )
        try:
            n_team = len(X_team) if X_team is not None else 0
        except Exception:
            n_team = 0
        if X_team is None or n_team < 50:
            errors.append("Insufficient team training data")
            return False, {"trained": False}, {"trained": False}, errors, None

        game_dates = meta_team["game_date"].to_numpy()
        team_trainer.train_winner_model(X_team, y_winner, game_dates=game_dates)
        team_trainer.train_margin_model(X_team, y_margin, game_dates=game_dates)
        team_trainer.save_models()

        if box_scores_df is None or box_scores_df.empty:
            errors.append("Insufficient player box-score data for prop training")
            return False, {"trained": False}, {"trained": False}, errors, None

        prop_trainer = PlayerPropModelTrainer(model_dir=staging_dir)
        prop_trainer.train_all_models(
            games_df, box_scores_df, min_prior_games=5, tune=tune
        )
        is_trained = getattr(prop_trainer, "is_trained", None)
        if isinstance(is_trained, dict):
            try:
                prop_types = list(PlayerPropModelTrainer.PROP_TYPES)
            except Exception:
                prop_types = ["Points", "Rebounds", "Assists", "3-Pointers"]
            missing = [pt for pt in prop_types if not is_trained.get(pt, False)]
            if missing:
                errors.append(
                    "Bootstrap prop training incomplete for: " + ", ".join(missing)
                )
                return False, {"trained": False}, {"trained": False}, errors, None
        prop_trainer.save_models()

        last_game = _max_game_date_str(games_df)
        if last_game is None:
            raise ValueError("Missing training game dates")
        _record_data_max_date(staging_dir, last_game)

        # Two fresh installs can both train before either one publishes.
        with promotion_lock(models_dir):
            if _has_nba_incumbent(models_dir):
                errors.append(
                    "Refusing bootstrap publish: incumbent NBA models exist in "
                    f"{models_dir}"
                )
                return False, {"trained": False}, {"trained": False}, errors, None

            publish_nba_models(staging_dir, models_dir)
        return (
            True,
            _bootstrap_team_result(team_trainer, n_team),
            _bootstrap_player_result(prop_trainer),
            errors,
            None,
        )
    except Exception as exc:
        errors.append(f"Bootstrap training/publish failed: {exc}")
        return False, {"trained": False}, {"trained": False}, errors, str(exc)
    finally:
        shutil.rmtree(staging_dir, ignore_errors=True)


def _run_espn_sync(espn_season=DEFAULT_ESPN_SEASON):
    """Run the ESPN season sync; never raises."""
    try:
        summary = sync_espn_season(espn_season=espn_season, verbose=False)
        print(
            f"  ESPN sync: {summary['new_games_inserted']} new games, "
            f"{summary['player_rows_inserted']} player rows, "
            f"{summary['duplicate_games_skipped']} duplicates skipped, "
            f"{len(summary['errors'])} errors"
        )
        return summary
    except Exception as e:
        print(f"  ESPN sync failed: {e}")
        return None


def enrich_team_stats_with_rest(team_stats_df):
    """Add current rest_days and is_b2b columns based on each team's most recent completed game."""
    gr = load_clean_game_results()
    today = datetime.now().date()
    rest_map = {}
    if not gr.empty:
        last_game = {}
        for row in gr.to_dict("records"):
            last_game[row["home_team"]] = row["game_date"]
            last_game[row["away_team"]] = row["game_date"]
        for team, last_date in last_game.items():
            rest_map[team] = min(max((today - pd.to_datetime(last_date).date()).days, 1), 7)

    df = team_stats_df.copy()
    df["rest_days"] = df["team_abbrev"].map(rest_map).fillna(3).astype(float)
    df["is_b2b"] = (df["rest_days"] <= 1).astype(float)
    return df


def load_cached_game_results(days=None, anchor_to_max_date=True):
    """Load deduplicated, chronologically sorted (ASC) game results from SQLite."""
    return load_clean_game_results(days=days, anchor_to_max_date=anchor_to_max_date)


def load_cached_player_box_scores(days=None, games_df=None, anchor_to_max_date=True):
    """Load DNP-filtered, date-aligned played player box scores from SQLite."""
    return load_clean_player_box_scores(games_df=games_df, days=days, anchor_to_max_date=anchor_to_max_date)


def _sync_recent_api_data_into_cache(days_back):
    """Refresh recent completed games & player box scores into SQLite.

    Uses BallDontLie first; if either fetch raises OR returns no rows, falls back
    to the ESPN season sync (which only inserts what is missing).
    """
    need_espn = False
    try:
        recent_games = fetch_recent_games(days=min(days_back, 14))
        if recent_games is None or recent_games.empty:
            need_espn = True
            print("  Games API sync returned no games")
        else:
            conn = get_connection()
            try:
                for g in recent_games.to_dict("records"):
                    save_game_result(g, conn=conn)
            finally:
                conn.close()
    except Exception as e:
        need_espn = True
        print(f"  Games API sync failed: {e}")

    try:
        recent_box = fetch_recent_player_box_scores(days=min(days_back, 14))
        if recent_box is None or recent_box.empty:
            need_espn = True
            print("  Box scores API sync returned no rows")
        else:
            save_player_game_stats(recent_box)
    except Exception as e:
        need_espn = True
        print(f"  Box scores API sync failed: {e}")

    if need_espn:
        print("  Falling back to ESPN sync...")
        _run_espn_sync()
    return need_espn


def run_training(days_back=None, use_cache=True, tune=False, verbose=True, espn_sync=False,
                 espn_season=DEFAULT_ESPN_SEASON, models_dir=None, backup_dir=None,
                 games_df=None, box_df=None, **gate_kwargs):
    """
    Unified date-aligned training pipeline (cached DB or API refresh + DB).

    When incumbent NBA models exist this routes through
    ``run_nba_promotion_gate`` (temp challenger -> common-holdout evaluation
    -> backup/refit/publish only on promotion) and never overwrites the
    active models directly. Only when no incumbent exists at all does it
    bootstrap initial models into a temp dir and publish them safely.
    A model-training history record is written only after a publish.
    """
    if models_dir is None and "model_dir" in gate_kwargs:
        models_dir = gate_kwargs.pop("model_dir")
    else:
        gate_kwargs.pop("model_dir", None)
    resolved_models_dir = models_dir or MODELS_DIR

    mode = "CACHED DATA" if use_cache else "API REFRESH + CACHED DATA"
    window_desc = f"Last {days_back} days (anchored to cache max date)" if days_back else "Full cached history"
    if verbose:
        print("=" * 68)
        print(f"NBA DATE-ALIGNED MODEL TRAINING ({mode})")
        print(f"Window: {window_desc} | Hyperparameter Tuning: {'ON' if tune else 'OFF'}")
        print("=" * 68)

    results = {
        "team_model": {},
        "player_models": {},
        "errors": [],
        "decision": None,
        "outcome": None,
        "promotion_gate": None,
        "gate_result": None,
        "metrics": {},
        "dates": {},
        "cv": {},
        "backup": None,
        "holdout": None,
        "published": False,
        "bootstrap": False,
        "bootstrap_attempted": False,
        "trained": False,
        "technical_error": None,
    }

    if espn_sync:
        if verbose:
            print(f"\nSyncing ESPN season {espn_season} into cache...")
        _run_espn_sync(espn_season)
    if not use_cache:
        _sync_recent_api_data_into_cache(days_back or 14)

    # --- Phase 1: Load Clean, Deduplicated, Date-Aligned Data ---
    if games_df is None:
        games_df = load_clean_game_results(days=days_back, anchor_to_max_date=True)
    if games_df is None or games_df.empty:
        msg = "No cached game results found"
        results["errors"].append(msg)
        results["decision"] = "insufficient_data"
        results["outcome"] = "insufficient_data"
        results["technical_error"] = msg
        results["team_model"] = {"trained": False}
        results["player_models"] = {"trained": False}
        if verbose:
            print(f"\n{msg}")
        return results

    if box_df is None:
        box_scores_df = load_clean_player_box_scores(
            games_df=games_df, days=days_back, anchor_to_max_date=True
        )
    else:
        box_scores_df = box_df
    if box_scores_df is None:
        box_scores_df = pd.DataFrame()

    if verbose:
        start, end = _games_date_range(games_df)
        print(f"\nLoaded {len(games_df)} deduplicated games ({start} -> {end})")
        try:
            n_players = (
                box_scores_df["player_name"].nunique()
                if not box_scores_df.empty and "player_name" in box_scores_df.columns
                else 0
            )
        except Exception:
            n_players = 0
        print(f"Loaded {len(box_scores_df)} played player box-score rows ({n_players} unique players)")

    try:
        cutoff = parse_incumbent_trained_at(resolved_models_dir)
    except Exception:
        cutoff = None

    # --- Phase 2: Promotion gate (all incumbents) / safe bootstrap (empty) ---
    try:
        gate_result = run_nba_promotion_gate(
            models_dir=resolved_models_dir,
            backup_dir=backup_dir,
            games_df=games_df,
            box_df=box_scores_df,
            tune=tune,
            verbose=verbose,
            **gate_kwargs,
        )
    except Exception as exc:
        msg = f"Promotion gate failed: {exc}"
        results["errors"].append(msg)
        results["decision"] = "error"
        results["outcome"] = "error"
        results["technical_error"] = str(exc)
        results["team_model"] = {"trained": False}
        results["player_models"] = {"trained": False}
        if verbose:
            print(f"\n{msg}")
        return results

    if not isinstance(gate_result, dict):
        msg = f"Promotion gate failed: invalid gate result {gate_result!r}"
        results["errors"].append(msg)
        results["decision"] = "error"
        results["outcome"] = "error"
        results["technical_error"] = msg
        results["team_model"] = {"trained": False}
        results["player_models"] = {"trained": False}
        if verbose:
            print(f"\n{msg}")
        return results

    results["promotion_gate"] = gate_result
    results["gate_result"] = gate_result
    decision = gate_result.get("decision") or gate_result.get("outcome")
    metrics = gate_result.get("metrics") if isinstance(gate_result.get("metrics"), dict) else {}
    results["metrics"] = metrics
    results["dates"] = gate_result.get("dates") if isinstance(gate_result.get("dates"), dict) else {}
    results["cv"] = gate_result.get("cv") if isinstance(gate_result.get("cv"), dict) else {}
    results["backup"] = gate_result.get("backup")
    results["holdout"] = gate_result.get("holdout")
    reasons = gate_result.get("reasons") or []
    if isinstance(reasons, str):
        reasons = [reasons]

    # --- Bootstrap: only on a genuine no-incumbent verdict ---
    if decision == "no_incumbent":
        results["bootstrap_attempted"] = True
        if _has_nba_incumbent(resolved_models_dir):
            msg = (
                "Promotion gate reported no_incumbent but incumbent NBA models "
                f"exist in {resolved_models_dir}; refusing bootstrap overwrite"
            )
            results["errors"].append(msg)
            results["decision"] = "rejected"
            results["outcome"] = "rejected"
            results["technical_error"] = msg
            results["team_model"] = {"trained": False}
            results["player_models"] = {"trained": False}
            _report_promotion_outcome(
                dict(gate_result, decision="rejected", reasons=[msg]),
                models_dir=resolved_models_dir, games_df=games_df,
                cutoff=cutoff, verbose=verbose,
            )
            return results

        published, team_result, player_result, boot_errors, tech = (
            _bootstrap_initial_models(
                games_df, box_scores_df, resolved_models_dir,
                tune=tune, verbose=verbose,
            )
        )
        results["errors"].extend(boot_errors)
        if not published:
            results["decision"] = "error" if tech else "rejected"
            results["outcome"] = results["decision"]
            results["technical_error"] = tech or "; ".join(boot_errors) or "Bootstrap failed"
            results["team_model"] = team_result or {"trained": False}
            results["player_models"] = player_result or {"trained": False}
            _report_promotion_outcome(
                dict(gate_result, decision=results["decision"], reasons=boot_errors),
                models_dir=resolved_models_dir, games_df=games_df,
                cutoff=cutoff, verbose=verbose,
            )
            return results

        results["decision"] = "promote"
        results["outcome"] = "promote"
        results["published"] = True
        results["bootstrap"] = True
        results["trained"] = True
        results["team_model"] = team_result
        results["player_models"] = player_result
        if team_result.get("cv"):
            results["cv"] = team_result["cv"]
        _start, _end = _games_date_range(games_df)
        if _end and not results["dates"]:
            results["dates"] = {"data_max_date": _end}
        _record_promotion_training(
            cv_accuracy=team_result.get("cv_accuracy"),
            training_samples=team_result.get("samples"),
            days_back=days_back, mode=mode, tune=tune,
            decision="promote (bootstrap)", backup=None, gate_result=gate_result,
        )
        _report_promotion_outcome(
            dict(gate_result, decision="promote", reasons=["bootstrap: initial models published"]),
            models_dir=resolved_models_dir, games_df=games_df,
            cutoff=cutoff, cv_metrics=team_result.get("cv"), verbose=verbose,
        )
        return results

    # --- Incumbent gate verdicts ---
    results["decision"] = decision
    results["outcome"] = decision

    if decision == "promote" and gate_result.get("published") is not False:
        team_result = _promoted_team_model_result(resolved_models_dir, gate_result, games_df)
        player_result = _promoted_player_model_result(resolved_models_dir, gate_result)
        results["published"] = True
        results["trained"] = True
        results["team_model"] = team_result
        results["player_models"] = player_result
        _record_promotion_training(
            cv_accuracy=team_result.get("cv_accuracy"),
            training_samples=team_result.get("samples"),
            days_back=days_back, mode=mode, tune=tune,
            decision="promote", backup=gate_result.get("backup"),
            gate_result=gate_result,
        )
        _report_promotion_outcome(
            gate_result, models_dir=resolved_models_dir, games_df=games_df,
            cutoff=cutoff, cv_metrics=team_result.get("cv"), verbose=verbose,
        )
        return results

    results["published"] = False
    results["trained"] = False
    results["team_model"] = {"trained": False}
    results["player_models"] = {"trained": False}
    error_list = [str(r) for r in reasons] if reasons else [
        f"Promotion gate decision: {decision}" if decision else "Promotion gate failed"
    ]
    results["errors"].extend(error_list)
    if _is_technical_gate_failure(gate_result) or decision not in (
        "promote", "rejected", "insufficient_data", "no_incumbent",
        "error", "publish_failed",
    ) or (decision == "promote" and gate_result.get("published") is False):
        results["technical_error"] = (
            gate_result.get("technical_error")
            or "Promotion gate failed: decision=promote but models were not published"
            if decision == "promote" and gate_result.get("published") is False
            else gate_result.get("technical_error") or "; ".join(error_list)
        )
    _report_promotion_outcome(
        gate_result, models_dir=resolved_models_dir, games_df=games_df,
        cutoff=cutoff, verbose=verbose,
    )
    return results


def run_full_training(days_back=None, tune=False, verbose=True, models_dir=None,
                      backup_dir=None, **kwargs):
    return run_training(
        days_back=days_back, use_cache=False, tune=tune, verbose=verbose,
        models_dir=models_dir, backup_dir=backup_dir, **kwargs,
    )


def run_promotion_gate(models_dir=MODELS_DIR, backup_dir=None, games_df=None,
                       box_df=None, tune=False, verbose=True, **kwargs):
    """Run the NBA common holdout promotion gate.

    Trains a challenger in a temp dir on pre-cutoff data only, evaluates
    incumbent vs challenger on the common holdout (team winner Brier,
    team margin error, and the four player props), and only promotes
    (backup -> refit full history -> publish) when the candidate beats
    the incumbent on every metric. ``backup_dir=None`` lets the gate
    derive its default backup directory from ``models_dir``.
    """
    return run_nba_promotion_gate(
        models_dir=models_dir,
        backup_dir=backup_dir,
        games_df=games_df,
        box_df=box_df,
        tune=tune,
        verbose=verbose,
        **kwargs,
    )


def run_cached_training(days_back=None, tune=False, verbose=True, models_dir=None,
                        backup_dir=None, **kwargs):
    return run_training(
        days_back=days_back, use_cache=True, tune=tune, verbose=verbose,
        models_dir=models_dir, backup_dir=backup_dir, **kwargs,
    )


def quick_train(verbose=True, models_dir=None, backup_dir=None, **kwargs):
    return run_training(
        days_back=60, use_cache=True, tune=False, verbose=verbose,
        models_dir=models_dir, backup_dir=backup_dir, **kwargs,
    )


def _build_parser():
    parser = argparse.ArgumentParser(description="Train date-aligned NBA betting prediction models")
    parser.add_argument("--days", type=int, default=None, help="Optional lookback days anchored to cache max date")
    parser.add_argument("--quick", action="store_true", help="Quick 60-day cached training")
    parser.add_argument("--cached", action="store_true", help="Use only cached database data")
    parser.add_argument("--tune", action="store_true", help="Run walk-forward hyperparameter tuning")
    parser.add_argument("--espn", action="store_true",
                        help="Sync completed games/box scores from ESPN into the cache before training")
    parser.add_argument("--espn-season", type=int, default=DEFAULT_ESPN_SEASON,
                        help="ESPN season year for --espn (2027 = 2026-27)")
    parser.add_argument("--gate", action="store_true",
                        help="Evaluate cached NBA models using the standard promotion gate")
    return parser


def _cli_exit_code(result):
    """0 for a completed promotion/rejection; nonzero on technical error."""
    if not isinstance(result, dict):
        return 1
    if result.get("technical_error"):
        return 1
    decision = result.get("decision") or result.get("outcome")
    if decision in ("error", "publish_failed"):
        return 1
    if decision == "promote":
        team = result.get("team_model") if isinstance(result.get("team_model"), dict) else {}
        if result.get("published") is False and not team.get("trained"):
            return 1
        return 0
    if decision in ("rejected", "insufficient_data", "no_incumbent"):
        return 1 if _is_technical_gate_failure(result) else 0
    team = result.get("team_model") if isinstance(result.get("team_model"), dict) else {}
    if team.get("trained"):
        return 0
    if result.get("errors"):
        return 1
    return 0


def _run_gate_cli(args):
    """``--gate`` path: route through the normal training flow (gate + history)."""
    result = run_training(
        days_back=getattr(args, "days", None),
        use_cache=True,
        tune=bool(getattr(args, "tune", False)),
        verbose=True,
        espn_sync=bool(getattr(args, "espn", False)),
        espn_season=getattr(args, "espn_season", DEFAULT_ESPN_SEASON),
        models_dir=MODELS_DIR,
        backup_dir=None,
    )
    return _cli_exit_code(result)


def main(argv=None):
    """CLI entry point. Returns a process exit code (nonzero on technical error)."""
    args = _build_parser().parse_args(argv)
    espn_kwargs = {"espn_sync": args.espn, "espn_season": args.espn_season}

    # Avoid silent ignored CLI flags.
    mode_flags = [name for name, on in (
        ("--gate", args.gate),
        ("--quick", args.quick),
        ("--cached", args.cached),
    ) if on]
    if len(mode_flags) > 1:
        print(f"Error: conflicting mode flags: {', '.join(mode_flags)}")
        return 2
    if args.quick and args.days is not None:
        print("Error: --days cannot be used with --quick (quick training uses a fixed 60-day window)")
        return 2
    if args.quick and args.tune:
        print("Error: --tune cannot be used with --quick")
        return 2
    if args.espn_season != DEFAULT_ESPN_SEASON and not args.espn:
        print("Error: --espn-season requires --espn")
        return 2

    try:
        if args.gate:
            return _run_gate_cli(args)
        if args.quick:
            result = quick_train(**espn_kwargs)
        elif args.cached:
            result = run_cached_training(days_back=args.days, tune=args.tune, **espn_kwargs)
        else:
            result = run_full_training(days_back=args.days, tune=args.tune, **espn_kwargs)
    except Exception as exc:
        print(f"Error during training: {exc}")
        return 1
    return _cli_exit_code(result)


if __name__ == "__main__":
    sys.exit(main())
