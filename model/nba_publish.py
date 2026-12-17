"""Safe publish helpers for NBA common model promotion.

This module owns the atomic publish mechanics used by the promotion gate:
validation of staged artifacts, smoke testing, atomic per-file replace,
rollback on any BaseException, and a publish lock / digest for the
orchestrator.
"""

from __future__ import annotations

import fcntl
import hashlib
import math
import os
import shutil
import tempfile
from contextlib import contextmanager


def _nba_common_model_files():
    # Local import to avoid circular import at module load time.
    from model.nba_promotion_gate import nba_common_model_files

    return list(nba_common_model_files())


def _atomic_copy(src, dst):
    dst_dir = os.path.dirname(os.path.abspath(dst))
    os.makedirs(dst_dir, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix=".nba_publish_", dir=dst_dir)
    os.close(fd)
    try:
        shutil.copyfile(src, tmp)
        try:
            shutil.copymode(src, tmp)
        except OSError:
            pass
        os.replace(tmp, dst)
    except BaseException:
        try:
            os.unlink(tmp)
        except OSError:
            pass
        raise


def _load_joblib(path):
    import joblib

    return joblib.load(path)


def _is_metadata_file(name):
    return name.endswith("_model_metadata.pkl")


def _required_staged_files(staging_dir):
    """Return (required, optional_missing) or raise ValueError.

    Calibrator is optional unless team metadata declares it present.
    All other canonical NBA model files are required.
    """
    names = _nba_common_model_files()
    required = []
    calibrator_name = "team_calibrator.pkl"

    team_meta_path = os.path.join(staging_dir, "team_model_metadata.pkl")
    player_meta_path = os.path.join(staging_dir, "player_model_metadata.pkl")
    # Metadata files themselves are required.
    for meta_path, label in ((team_meta_path, "team_model_metadata.pkl"),
                            (player_meta_path, "player_model_metadata.pkl")):
        if not os.path.exists(meta_path):
            raise ValueError(f"missing required staged file: {label}")

    try:
        team_meta = _load_joblib(team_meta_path)
    except Exception as exc:
        raise ValueError(f"unreadable staged team metadata: {exc}") from exc
    if not isinstance(team_meta, dict):
        raise ValueError("staged team metadata must be a dict")

    try:
        player_meta = _load_joblib(player_meta_path)
    except Exception as exc:
        raise ValueError(f"unreadable staged player metadata: {exc}") from exc
    if not isinstance(player_meta, dict):
        raise ValueError("staged player metadata must be a dict")

    calibrator_declared = bool(team_meta.get("has_calibrator"))
    for name in names:
        if name == calibrator_name and not calibrator_declared:
            # Optional when not declared by metadata.
            continue
        required.append(name)

    missing = [name for name in required if not os.path.exists(os.path.join(staging_dir, name))]
    if missing:
        raise ValueError("missing required staged file(s): " + ", ".join(sorted(missing)))

    # If declared, the presence check above already enforced it. Keep explicit.
    if calibrator_declared and not os.path.exists(os.path.join(staging_dir, calibrator_name)):
        raise ValueError(f"missing required staged file: {calibrator_name}")

    # Return ordered list: non-metadata first, metadata last.
    non_meta = [n for n in required if not _is_metadata_file(n)]
    meta = [n for n in required if _is_metadata_file(n)]
    ordered = non_meta + meta

    return ordered, team_meta, player_meta


def _smoke_test_staged_models(staging_dir):
    """Reload staged models and run a minimal prediction smoke test."""
    from model.model_trainer import PlayerPropModelTrainer, TeamBetModelTrainer

    team = TeamBetModelTrainer()
    if not team.load_models(staging_dir):
        raise ValueError("staged team models failed to load")
    if not team.feature_columns:
        raise ValueError("staged team models missing feature columns")

    team_features = {c: 0.0 for c in team.feature_columns}
    # Use a neutral/realistic-ish row to avoid pathological math in some models.
    for key in ("elo_win_prob", "home_elo_win_prob"):
        if key in team_features:
            team_features[key] = 0.5
    winner_prob = team._predict_winner_from_features(team_features)
    if winner_prob is None:
        raise ValueError("staged team model smoke test: winner prediction unavailable")
    winner_prob = float(winner_prob)
    if not (0.0 <= winner_prob <= 1.0):
        raise ValueError(f"staged team model smoke test: invalid winner prob {winner_prob}")

    margin = team.predict_margin(matchup_features=team_features)
    if margin is None or not math.isfinite(float(margin)):
        raise ValueError("staged team model smoke test: margin prediction unavailable")
    float(margin)  # ensure numeric

    props = PlayerPropModelTrainer()
    if not props.load_models(staging_dir):
        raise ValueError("staged player prop models failed to load")

    for pt in PlayerPropModelTrainer.PROP_TYPES:
        if not props.is_trained.get(pt, False):
            raise ValueError(f"staged player model smoke test: {pt} not marked trained")
        cols = props.feature_columns.get(pt)
        if not cols:
            raise ValueError(f"staged player model smoke test: {pt} missing feature columns")
        feat = {c: 0.0 for c in cols}
        # Provide a few common sane defaults where present.
        defaults = {
            "min_avg": 30.0, "min_last5": 30.0, "min_last10": 30.0,
            "pts_avg": 10.0, "reb_avg": 4.0, "ast_avg": 3.0, "threes_avg": 1.0,
            "pts_last5": 10.0, "reb_last5": 4.0, "ast_last5": 3.0, "threes_last5": 1.0,
            "games_played": 20.0, "rest_days": 2.0,
        }
        for k, v in defaults.items():
            if k in feat:
                feat[k] = v
        pred = props.predict(pt, feat)
        if pred is None or pred.get("predicted_value") is None:
            raise ValueError(f"staged player model smoke test: {pt} prediction unavailable")
        if not math.isfinite(float(pred["predicted_value"])):
            raise ValueError(f"Nonfinite {pt} prediction")


def _snapshot_existing(models_dir, names):
    """Snapshot existing NBA files by name.

    Returns (snapshot_dir, existed_names).
    """
    snapshot_dir = tempfile.mkdtemp(prefix="nba_publish_snapshot_")
    existed = []
    for name in names:
        src = os.path.join(models_dir, name)
        if os.path.exists(src):
            _atomic_copy(src, os.path.join(snapshot_dir, name))
            existed.append(name)
    return snapshot_dir, set(existed)


def _restore_snapshot(models_dir, snapshot_dir, existed, names):
    """Restore only named NBA files from snapshot; remove newly introduced ones."""
    errors = []
    for name in names:
        dst = os.path.join(models_dir, name)
        snap = os.path.join(snapshot_dir, name)
        try:
            if name in existed:
                if not os.path.exists(snap):
                    errors.append(f"snapshot missing for {name}")
                    continue
                _atomic_copy(snap, dst)
            else:
                if os.path.exists(dst):
                    os.remove(dst)
        except Exception as exc:
            errors.append(f"{name}: {exc}")
    if errors:
        raise RuntimeError("rollback incomplete: " + "; ".join(errors))


def publish_nba_models_safely(staging_dir, models_dir):
    """Atomically publish validated NBA common model files.

    - Validates all required staged files (calibrator optional per metadata,
      validated present when declared).
    - Reloads staged models and smoke tests predictions.
    - Publishes non-metadata files first, metadata last, via per-file atomic
      replace.
    - On any BaseException, restores only NBA files from a temporary snapshot
      and removes newly introduced NBA files. NFL/unrelated files are untouched.
    """
    staging_dir = os.path.abspath(staging_dir)
    models_dir = os.path.abspath(models_dir)
    if not os.path.isdir(staging_dir):
        raise ValueError(f"staging_dir does not exist: {staging_dir}")
    os.makedirs(models_dir, exist_ok=True)

    publish_names, _team_meta, _player_meta = _required_staged_files(staging_dir)
    _smoke_test_staged_models(staging_dir)

    affected = list(publish_names)
    calibrator = "team_calibrator.pkl"
    if calibrator not in affected:
        affected.append(calibrator)
    snapshot_dir, existed = _snapshot_existing(models_dir, affected)
    try:
        if calibrator not in publish_names and os.path.exists(os.path.join(models_dir, calibrator)):
            os.remove(os.path.join(models_dir, calibrator))
        # Publish non-metadata first, metadata last (publish_names is already ordered).
        for name in publish_names:
            src = os.path.join(staging_dir, name)
            _atomic_copy(src, os.path.join(models_dir, name))
    except BaseException:
        try:
            _restore_snapshot(models_dir, snapshot_dir, existed, affected)
        finally:
            shutil.rmtree(snapshot_dir, ignore_errors=True)
        raise
    else:
        shutil.rmtree(snapshot_dir, ignore_errors=True)


def model_digest(models_dir):
    """Return a stable SHA-256 digest of NBA common model files in models_dir.

    Hashes canonical NBA file names and contents (or a missing marker) in sorted
    order so callers can detect changes to the published NBA model set.
    """
    models_dir = os.path.abspath(models_dir)
    h = hashlib.sha256()
    for name in sorted(_nba_common_model_files()):
        h.update(name.encode("utf-8"))
        h.update(b"\0")
        path = os.path.join(models_dir, name)
        if os.path.exists(path):
            with open(path, "rb") as f:
                for chunk in iter(lambda: f.read(1024 * 1024), b""):
                    h.update(chunk)
        else:
            h.update(b"<missing>")
        h.update(b"\n")
    return h.hexdigest()


@contextmanager
def promotion_lock(models_dir):
    """Exclusive lock for NBA model promotion/publish operations.

    Uses fcntl.flock on a lock file adjacent to models_dir. The orchestrator
    acquires this lock and can compare model_digest() before/after work.
    """
    models_dir = os.path.abspath(models_dir)
    os.makedirs(models_dir, exist_ok=True)
    lock_path = models_dir + ".nba_promotion.lock"
    with open(lock_path, "a+") as lock_file:
        fcntl.flock(lock_file.fileno(), fcntl.LOCK_EX)
        try:
            yield lock_path
        finally:
            fcntl.flock(lock_file.fileno(), fcntl.LOCK_UN)
