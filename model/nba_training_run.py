"""Protect a full NBA evaluation and retain its decision outside the model bundle."""
import json
import os
import tempfile
from contextvars import ContextVar
from datetime import datetime, timezone
from functools import wraps
from pathlib import Path

_expected = ContextVar("nba_incumbent_digest", default=None)


def verify_incumbent(models_dir):
    from model.nba_publish import model_digest
    expected = _expected.get()
    if expected is not None and model_digest(models_dir) != expected:
        raise RuntimeError("Active NBA models changed during evaluation. Publication cancelled.")


def _save_report(path, report):
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile("w", dir=path.parent, delete=False) as f:
        try:
            json.dump(report, f, indent=2, default=str, allow_nan=False)
            f.write("\n")
            f.flush()
            os.replace(f.name, path)
        finally:
            Path(f.name).unlink(missing_ok=True)


def guarded_training(fn):
    @wraps(fn)
    def run(models_dir=None, backup_dir=None, *args, **kwargs):
        from model.nba_publish import model_digest, promotion_lock
        from model.nba_promotion_gate import MODELS_DIR
        models_dir = os.path.abspath(models_dir or MODELS_DIR)
        if backup_dir is None:
            # A custom evaluation path must never prune the live model backups.
            backup_dir = (os.path.join(os.path.dirname(models_dir), "models_backups")
                          if os.path.basename(models_dir) == "models" else models_dir + "_backups")
        with promotion_lock(models_dir):
            token = _expected.set(model_digest(models_dir))
            try:
                result = fn(models_dir, backup_dir, *args, **kwargs)
            finally:
                _expected.reset(token)
            report = dict(result, evaluated_at=datetime.now(timezone.utc).isoformat(),
                          tune=bool(kwargs.get("tune", False)))
            if result.get("published"):
                report["publication"] = "Full-history refit after holdout evaluation"
            if not result.get("metrics") and models_dir != os.path.abspath(MODELS_DIR):
                return result
            try:
                _save_report(Path(backup_dir) / "latest_evaluation.json", report)
            except (OSError, TypeError, ValueError) as exc:
                print(f"Could not save NBA evaluation report: {exc}")
            return result
    return run
