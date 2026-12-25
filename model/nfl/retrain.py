"""Safe weekly NFL model retrain: challenger training + guard + promotion.

Usage:
    /usr/bin/python3 -m model.nfl.retrain [--dry-run] [--force]
        [--rollback [ARCHIVE_ID]] [--list-archives]
        [--kinds team,props] [--db-path PATH] [--model-dir PATH] [--json]

Challengers are trained into ``<model_dir>/../nfl_staging/<timestamp>/`` and
only promoted (per kind, independently) after integrity, data-sanity,
quality and stability guards pass.  Promotion archives the current champion
to ``<model_dir>/../nfl_archive/<timestamp>/`` first and replaces live files
atomically per file.  Backtest/go-live artifacts are never touched.

Process caching: a running dashboard/process keeps the model it loaded at
startup in memory until restarted, so it continues scoring with the old
model after a promotion.  Restart the dashboard to pick up a promoted model.

Backtest/go-live verdicts are tied to the backtest runs that produced them
and are NOT re-evaluated by retraining; promotion here does not refresh or
re-validate those artifacts.

Crash safety: promotion/rollback writes ``<model_dir>/.promotion_in_progress``
before copying live files and removes it afterwards.  If a run finds that
marker it refuses to proceed (exit 1); inspect the marker, then either roll
back with ``--rollback <archive_id from marker>`` or remove it with
``--clear-marker`` after manual inspection.
"""
from __future__ import annotations

import argparse
import contextlib
import fcntl
import hashlib
import json
import math
import os
import shutil
import sqlite3
import sys
import tempfile
import time
from datetime import datetime, timezone

_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

import config  # noqa: E402

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------
METRIC_TOLERANCE = 0.02          # 2% relative worsening allowed on headline metrics
STABILITY_MARGIN_MAX = 1.0       # mean |d margin| (pts) reject threshold
STABILITY_WIN_PROB_MAX = 0.03    # mean |d win prob| reject threshold
STABILITY_PROP_REL_MAX = 0.10    # mean |d proj_mean| / |champion mean proj| per prop type
MAX_ARCHIVES = 8                 # kept per kind (back-compat name)
MAX_ARCHIVES_PER_KIND = 8
MAX_PRE_ROLLBACK_ARCHIVES = 4    # per kind, counted separately
STAGING_MAX_AGE_DAYS = 7
LOCK_FILENAME = ".nfl_retrain.lock"
MARKER_FILENAME = ".promotion_in_progress"

TEAM_FILES = [
    "nfl_signal_a.joblib",
    "nfl_signal_a_metadata.json",
    "nfl_signal_b.joblib",
    "nfl_signal_b_metadata.json",
]
PROP_FILES = [
    "props/prop_models.joblib",
    "props/prop_metadata.json",
]
KIND_FILES = {"team": TEAM_FILES, "props": PROP_FILES}
PROTECTED_FILES = {
    "BACKTEST_REPORT.md",
    "backtest_report.json",
    "PROP_BACKTEST_REPORT.md",
    "prop_backtest_summary.json",
}
TEAM_METRIC_KEYS = (
    "margin_rmse", "margin_mae", "total_rmse", "total_mae",
    "win_log_loss", "win_brier",
)
PROP_METRIC_NAMES = ("rmse", "mae", "log_loss", "brier")


# ---------------------------------------------------------------------------
# Small helpers
# ---------------------------------------------------------------------------
def _utc_now():
    return datetime.now(timezone.utc)


def _timestamp(dt=None):
    dt = dt or _utc_now()
    return dt.strftime("%Y%m%dT%H%M%S_%fZ")


def _finite(value):
    try:
        if value is None:
            return None
        out = float(value)
    except (TypeError, ValueError):
        return None
    return out if math.isfinite(out) else None


def _sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _read_json(path):
    try:
        with open(path, encoding="utf-8") as handle:
            payload = json.load(handle)
    except (OSError, ValueError):
        return None
    return payload if isinstance(payload, dict) else None


def _write_json(path, payload):
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix=".tmp.", suffix=".json", dir=os.path.dirname(os.path.abspath(path)))
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            json.dump(payload, handle, indent=2, default=str)
            handle.write("\n")
        os.chmod(tmp, 0o644)  # mkstemp creates 0600; model files are world-readable
        os.replace(tmp, path)
    except BaseException:
        try:
            os.unlink(tmp)
        except OSError:
            pass
        raise


def _atomic_copy(src, dst):
    dst_dir = os.path.dirname(os.path.abspath(dst))
    os.makedirs(dst_dir, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix=".tmp.", dir=dst_dir)
    os.close(fd)
    try:
        shutil.copyfile(src, tmp)
        try:
            os.chmod(tmp, os.stat(src).st_mode & 0o7777)
        except OSError:
            pass
        os.replace(tmp, dst)
    except BaseException:
        try:
            os.unlink(tmp)
        except OSError:
            pass
        raise


def _lock_path(model_dir):
    parent = os.path.dirname(os.path.abspath(model_dir))
    return os.path.join(parent, LOCK_FILENAME)


class _RetrainLock:
    """Non-blocking exclusive fcntl lock held for a whole retrain/rollback."""

    def __init__(self, model_dir):
        self.path = _lock_path(model_dir)
        self.handle = None

    def __enter__(self):
        os.makedirs(os.path.dirname(self.path), exist_ok=True)
        self.handle = open(self.path, "a+")
        try:
            fcntl.flock(self.handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as exc:
            self.handle.close()
            self.handle = None
            raise RuntimeError(f"another retrain holds the lock ({self.path}): {exc}") from exc
        return self

    def __exit__(self, *exc):
        if self.handle is not None:
            try:
                fcntl.flock(self.handle.fileno(), fcntl.LOCK_UN)
            finally:
                self.handle.close()
                self.handle = None
        return False


def _staging_root(model_dir):
    return os.path.join(os.path.dirname(os.path.abspath(model_dir)), "nfl_staging")


def _archive_root(model_dir):
    return os.path.join(os.path.dirname(os.path.abspath(model_dir)), "nfl_archive")


def _marker_path(model_dir):
    return os.path.join(os.path.abspath(model_dir), MARKER_FILENAME)


def _write_marker(model_dir, kind, archive_id):
    payload = {"kind": kind, "archive_id": archive_id,
               "timestamp": _utc_now().isoformat()}
    _write_json(_marker_path(model_dir), payload)
    return payload


def _clear_marker(model_dir):
    try:
        os.unlink(_marker_path(model_dir))
        return True
    except OSError:
        return False


def _check_no_promotion_marker(model_dir):
    path = _marker_path(model_dir)
    if os.path.exists(path):
        payload = _read_json(path) or {}
        aid = payload.get("archive_id") or "<archive_id from marker>"
        raise RuntimeError(
            f"promotion in progress marker exists ({path}); a previous promotion "
            f"may have been interrupted. Run --rollback {aid} to restore the "
            f"pre-promotion files (rollback is allowed while the marker exists "
            f"and clears it), or remove the marker with --clear-marker after "
            f"manual inspection."
        )


def _preflight_db(db_path):
    """Verify the DB is readable. Opens normally (may create WAL sidecars)
    with query_only, so a WAL DB without sidecars works in mode=ro later."""
    if not db_path or not os.path.exists(db_path):
        raise RuntimeError(f"database preflight failed: DB not found: {db_path}")
    try:
        con = sqlite3.connect(os.path.abspath(db_path))
        try:
            con.execute("PRAGMA query_only=ON")
            con.execute("SELECT 1 FROM sqlite_master LIMIT 1").fetchone()
        finally:
            con.close()
    except sqlite3.Error as exc:
        raise RuntimeError(
            f"database preflight failed for {db_path}: {exc}") from exc


def _sweep_stale_staging(model_dir, max_age_days=STAGING_MAX_AGE_DAYS, now=None):
    root = _staging_root(model_dir)
    removed = []
    if not os.path.isdir(root):
        return removed
    cutoff = (now or time.time()) - max_age_days * 86400
    for name in os.listdir(root):
        path = os.path.join(root, name)
        if not os.path.isdir(path):
            continue
        try:
            mtime = os.path.getmtime(path)
        except OSError:
            continue
        if mtime < cutoff:
            shutil.rmtree(path, ignore_errors=True)
            removed.append(path)
    return removed


# ---------------------------------------------------------------------------
# Challenger training (module-level so tests can monkeypatch)
# ---------------------------------------------------------------------------
def train_team_challenger(db_path, staging_dir):
    """Train team models exactly as production, into the staging dir."""
    from model.nfl.train_models import train_production

    return train_production(db_path=db_path, model_dir=staging_dir)


def train_prop_challenger(db_path, staging_dir):
    """Train prop models exactly as production, into ``<staging>/props``.

    ``staging_dir`` is the staging root (sibling layout mirrors the live
    model dir, so props land in ``staging_dir/props/``).
    """
    from model.nfl.prop_trainer import run_prop_training

    trainer = run_prop_training(db_path=db_path, model_dir=os.path.join(staging_dir, "props"), verbose=False)
    metrics = getattr(trainer, "metrics", None)
    return {"metrics": metrics if isinstance(metrics, dict) else {}}


# ---------------------------------------------------------------------------
# Real loaders / sample prediction (module-level so tests can monkeypatch)
# ---------------------------------------------------------------------------
def load_team_predictor(model_dir, db_path=None):
    from model.nfl.predictor import NFLPredictor

    return NFLPredictor(db_path=db_path, model_dir=model_dir)


def load_prop_predictor(model_dir, db_path=None):
    from model.nfl.prop_predictor import NFLPropPredictor

    return NFLPropPredictor.load(model_dir=model_dir)


def _db_ro(db_path):
    return sqlite3.connect(f"file:{os.path.abspath(db_path)}?mode=ro", uri=True)


def team_sample_games(db_path=None, limit=16, today=None):
    """Earliest upcoming (unplayed, gameday >= today) slate, else most
    recent completed week."""
    if not db_path or not os.path.exists(db_path):
        return []
    today_str = (today or _utc_now().date().isoformat())
    if not isinstance(today_str, str):
        today_str = today_str.isoformat()
    today_str = today_str[:10]
    try:
        con = _db_ro(db_path)
        try:
            first = con.execute(
                "SELECT season, week FROM nfl_games "
                "WHERE home_score IS NULL AND gameday IS NOT NULL AND date(gameday) >= date(?) "
                "ORDER BY season ASC, week ASC, gameday ASC LIMIT 1",
                (today_str,),
            ).fetchone()
            if first is not None:
                rows = con.execute(
                    "SELECT season, week, home_team, away_team, gameday FROM nfl_games "
                    "WHERE home_score IS NULL AND season=? AND week=? "
                    "ORDER BY gameday ASC, home_team ASC, away_team ASC LIMIT ?",
                    (first[0], first[1], limit),
                ).fetchall()
            else:
                last = con.execute(
                    "SELECT season, week FROM nfl_games WHERE home_score IS NOT NULL "
                    "ORDER BY season DESC, week DESC, gameday DESC LIMIT 1"
                ).fetchone()
                if last is None:
                    return []
                rows = con.execute(
                    "SELECT season, week, home_team, away_team, gameday FROM nfl_games "
                    "WHERE home_score IS NOT NULL AND season=? AND week=? "
                    "ORDER BY gameday DESC, home_team ASC, away_team ASC LIMIT ?",
                    (last[0], last[1], limit),
                ).fetchall()
        finally:
            con.close()
    except sqlite3.Error:
        return []
    return [
        {"season": r[0], "week": r[1], "home_team": r[2], "away_team": r[3], "gameday": r[4]}
        for r in rows
    ]


PROP_SAMPLE_PER_TYPE = 40
STABILITY_PROP_MIN_N = 15


def _spread_per_type(rows, per_type):
    """Up to ``per_type`` rows per prop type, round-robin across games so the
    sample isn't one game's props. Deterministic for a given row order."""
    by_type = {}
    for row in rows:
        by_type.setdefault(row.get("prop_type"), {}).setdefault(row.get("game_id"), []).append(row)
    out = []
    for ptype in sorted(by_type, key=lambda t: str(t)):
        games = by_type[ptype]
        queues = [list(games[g]) for g in sorted(games, key=lambda g: str(g))]
        picked = []
        while queues and len(picked) < per_type:
            nxt = []
            for q in queues:
                if len(picked) >= per_type:
                    break
                picked.append(q.pop(0))
                if q:
                    nxt.append(q)
            queues = nxt
        out.extend(picked)
    return out


def prop_sample_rows(db_path=None, limit=None, per_type=PROP_SAMPLE_PER_TYPE):
    """Latest prop snapshot main-line rows, read-only, spread per prop type
    across games (``limit`` optionally caps the total)."""
    if not db_path or not os.path.exists(db_path):
        return []
    try:
        con = _db_ro(db_path)
        con.row_factory = sqlite3.Row
        try:
            cols = {r[1] for r in con.execute("PRAGMA table_info(nfl_prop_snapshots)")}
            stable = "season DESC, week DESC, game_id ASC, prop_type ASC, player_id ASC, line ASC"
            if "snapshot_time" in cols:
                latest_time = con.execute(
                    "SELECT MAX(snapshot_time) FROM nfl_prop_snapshots"
                ).fetchone()[0]
                if latest_time is None:
                    return []
                rows = con.execute(
                    "SELECT * FROM nfl_prop_snapshots WHERE snapshot_time=? "
                    "AND coalesce(is_alternate,0)=0 "
                    "ORDER BY snapshot_time DESC, " + stable.replace("season DESC, week DESC, ", ""),
                    (latest_time,),
                ).fetchall()
            else:
                latest = con.execute(
                    "SELECT season, week FROM nfl_prop_snapshots ORDER BY season DESC, week DESC LIMIT 1"
                ).fetchone()
                if latest is None:
                    return []
                rows = con.execute(
                    "SELECT * FROM nfl_prop_snapshots WHERE season=? AND week=? AND coalesce(is_alternate,0)=0 "
                    "ORDER BY " + stable,
                    (latest["season"], latest["week"]),
                ).fetchall()
        finally:
            con.close()
    except sqlite3.Error:
        return []
    sampled = _spread_per_type([dict(r) for r in rows], per_type)
    return sampled[:limit] if limit else sampled


def _extract_team_pred(result):
    if not isinstance(result, dict):
        return None
    signal = result.get("signal_a") if isinstance(result.get("signal_a"), dict) else result
    return {
        "pred_margin": _finite(signal.get("pred_margin")),
        "pred_total": _finite(signal.get("pred_total")),
        "home_win_prob": _finite(signal.get("home_win_prob")),
    }


def predict_team_sample(predictor, games):
    """Predict ``games`` with a team predictor; returns list of point dicts."""
    if predictor is None or not games:
        return []
    if hasattr(predictor, "predict_team_sample"):
        raw = predictor.predict_team_sample(games)
        out = []
        for item in raw or []:
            extracted = _extract_team_pred(item) if isinstance(item, dict) else None
            out.append(extracted if extracted is not None else item)
        return out
    if hasattr(predictor, "predict_game"):
        out = []
        for game in games:
            result = predictor.predict_game(
                game.get("home_team"), game.get("away_team"),
                game.get("season"), game.get("week"),
                game_meta={
                    k: game.get(k) for k in ("neutral_site", "indoor", "venue_name", "gameday", "gametime")
                    if game.get(k) is not None
                } or None,
            )
            out.append(_extract_team_pred(result))
        return out
    if hasattr(predictor, "signal_a") and hasattr(predictor.signal_a, "predict_row"):
        out = []
        for _game in games:
            out.append(_extract_team_pred(predictor.signal_a.predict_row({})))
        return out
    raise TypeError(f"team predictor {type(predictor).__name__} has no prediction method")


def _extract_prop_mean(item):
    if isinstance(item, dict):
        return _finite(item.get("proj_mean", item.get("mean", item.get("projection"))))
    return _finite(item)


def predict_prop_sample(predictor, rows, db_path=None):
    """Project ``rows`` with a prop predictor; returns list of proj_mean floats/None."""
    if predictor is None or not rows:
        return []
    if hasattr(predictor, "predict_prop_sample"):
        return [_extract_prop_mean(x) for x in (predictor.predict_prop_sample(rows) or [])]
    if hasattr(predictor, "price_rows"):
        import pandas as pd

        scored = predictor.price_rows(pd.DataFrame(rows), db_path=db_path)
        if hasattr(scored, "to_dict"):
            records = scored.to_dict(orient="records")
        else:
            records = list(scored or [])
        return [_extract_prop_mean(r) for r in records]
    # Real NFLPropPredictor: full featurize+price path.
    from model.nfl.prop_predictor import NFLPropPredictor, predict_nfl_props
    import pandas as pd

    if isinstance(predictor, NFLPropPredictor):
        scored = predict_nfl_props(
            pd.DataFrame(rows), db_path=db_path,
            model_dir=getattr(predictor, "model_dir", None), predictor=predictor,
        )
        records = scored.to_dict(orient="records") if hasattr(scored, "to_dict") else list(scored or [])
        return [_extract_prop_mean(r) for r in records]
    if hasattr(predictor, "predict_dist_spec"):
        out = []
        for row in rows:
            prop_type = row.get("prop_type") if isinstance(row, dict) else None
            spec = predictor.predict_dist_spec(prop_type, row or {}, position_bucket=row.get("position"))
            out.append(_finite((spec or {}).get("mu")) if spec else None)
        return out
    raise TypeError(f"prop predictor {type(predictor).__name__} has no prediction method")


# ---------------------------------------------------------------------------
# Metadata / metrics extraction
# ---------------------------------------------------------------------------
def _team_metadata(model_dir):
    meta_a = _read_json(os.path.join(model_dir, "nfl_signal_a_metadata.json")) or {}
    meta_b = _read_json(os.path.join(model_dir, "nfl_signal_b_metadata.json")) or {}
    return meta_a, meta_b


def _canonical_team_metrics(model_dir):
    meta_a, meta_b = _team_metadata(model_dir)
    ma = meta_a.get("metrics") or {}
    mb = meta_b.get("metrics") or {}
    canonical = {
        "margin_rmse": ma.get("margin_rmse", mb.get("spread_rmse")),
        "margin_mae": ma.get("margin_mae", mb.get("spread_mae")),
        "total_rmse": ma.get("total_rmse", mb.get("total_rmse")),
        "total_mae": ma.get("total_mae", mb.get("total_mae")),
        "win_log_loss": ma.get("winner_log_loss", mb.get("ml_log_loss")),
        "win_brier": ma.get("winner_brier", mb.get("ml_brier")),
    }
    if mb.get("spread_rmse") is not None:
        canonical["b_spread_rmse"] = mb.get("spread_rmse")
    if mb.get("total_rmse") is not None and ma.get("total_rmse") is not None:
        canonical["b_total_rmse"] = mb.get("total_rmse")
    if mb.get("ml_log_loss") is not None and ma.get("winner_log_loss") is not None:
        canonical["b_win_log_loss"] = mb.get("ml_log_loss")
    if mb.get("ml_brier") is not None and ma.get("winner_brier") is not None:
        canonical["b_win_brier"] = mb.get("ml_brier")
    return {k: _finite(v) for k, v in canonical.items() if _finite(v) is not None}, meta_a, meta_b


def _canonical_prop_metrics(model_dir):
    meta = _read_json(os.path.join(model_dir, "props", "prop_metadata.json")) or {}
    out = {}
    for prop_type, block in (meta.get("props") or {}).items():
        metrics = (block or {}).get("metrics") or {}
        for name in PROP_METRIC_NAMES:
            value = _finite(metrics.get(name))
            if value is not None:
                out[f"{prop_type}:{name}"] = value
    return out, meta


def _find_count(values):
    """First plausible training-count value among nested dicts (given in order)."""
    keys = ("n_games", "n_train_games", "training_games", "completed_games",
            "n_training_games", "n_rows", "n_train", "n_oof", "n_samples")
    for source in values:
        if not isinstance(source, dict):
            continue
        for key in keys:
            value = _finite(source.get(key))
            if value is not None:
                return int(value)
    return None


def _find_latest_date(values):
    keys = ("latest_training_date", "latest_game_date", "latest_date",
            "max_gameday", "max_training_date", "latest_gameday", "max_date")
    for source in values:
        if not isinstance(source, dict):
            continue
        for key in keys:
            value = source.get(key)
            if value:
                return str(value)[:10]
    return None


def _team_data_facts(model_dir):
    _metrics, meta_a, meta_b = _canonical_team_metrics(model_dir)
    ma, mb = meta_a.get("metrics") or {}, meta_b.get("metrics") or {}
    count = _find_count([ma, meta_a, mb, meta_b])
    latest = _find_latest_date([ma, meta_a, mb, meta_b])
    version = meta_a.get("model_version") or meta_b.get("model_version")
    return {"n": count, "latest_date": latest, "model_version": version,
            "trained_at": meta_a.get("trained_at") or meta_b.get("trained_at")}


def _prop_data_facts(model_dir):
    meta = _read_json(os.path.join(model_dir, "props", "prop_metadata.json")) or {}
    total = 0
    found = False
    for block in (meta.get("props") or {}).values():
        metrics = (block or {}).get("metrics") or {}
        n = _finite(metrics.get("n_train"))
        if n is None:
            n = _find_count([metrics, block or {}])
        if n is not None:
            total += int(n)
            found = True
    latest = _find_latest_date([meta])
    return {"n": total if found else _find_count([meta]),
            "latest_date": latest,
            "model_version": meta.get("model_version"),
            "trained_at": meta.get("trained_at")}


def _db_completed_facts(db_path):
    """(completed count, latest gameday) read-only; (None, None) if unavailable."""
    if not db_path or not os.path.exists(db_path):
        return None, None
    try:
        con = _db_ro(db_path)
        try:
            row = con.execute(
                "SELECT COUNT(*), MAX(gameday) FROM nfl_games WHERE home_score IS NOT NULL"
            ).fetchone()
        finally:
            con.close()
    except sqlite3.Error:
        return None, None
    return (int(row[0]) if row and row[0] is not None else None,
            str(row[1])[:10] if row and row[1] else None)


def _worse_by_more_than(champion, challenger, tolerance=METRIC_TOLERANCE):
    """Relative worsening of ``challenger`` vs ``champion`` (lower is better)."""
    if champion == 0:
        return challenger > 1e-9
    return (challenger - champion) / abs(champion) > tolerance


def _finite_list(values):
    return [v for v in values if _finite(v) is not None]


def _mean_abs_diff(a_vals, b_vals):
    diffs = []
    for a, b in zip(a_vals or [], b_vals or []):
        fa, fb = _finite(a), _finite(b)
        if fa is not None and fb is not None:
            diffs.append(abs(fa - fb))
    if not diffs:
        return None, None
    return float(sum(diffs) / len(diffs)), float(max(diffs))


# ---------------------------------------------------------------------------
# Guard checks
# ---------------------------------------------------------------------------
def _check_integrity(kind, staging_dir, db_path):
    details = {"missing": [], "errors": []}
    for rel in KIND_FILES[kind]:
        if not os.path.exists(os.path.join(staging_dir, rel)):
            details["missing"].append(rel)
    if details["missing"]:
        details["errors"].append(f"missing artifacts: {', '.join(details['missing'])}")
        return False, details, None, None
    try:
        if kind == "team":
            predictor = load_team_predictor(staging_dir, db_path)
            games = team_sample_games(db_path)
            preds = predict_team_sample(predictor, games)
            details["n_sample"] = len(games)
            details["n_predictions"] = len([p for p in preds if p])
            bad = [p for p in preds if p and (
                _finite(p.get("pred_margin")) is None
                or _finite(p.get("pred_total")) is None
                or _finite(p.get("home_win_prob")) is None)]
            if games and (not preds or bad):
                details["errors"].append("non-finite team predictions on sample games")
                return False, details, predictor, preds
        else:
            predictor = load_prop_predictor(staging_dir, db_path)
            rows = prop_sample_rows(db_path)
            preds = predict_prop_sample(predictor, rows, db_path)
            details["n_sample"] = len(rows)
            details["n_predictions"] = len(_finite_list(preds))
            if rows and (not preds or len(_finite_list(preds)) != len(rows)):
                # Prop rows with no bundle legitimately yield None; only fail
                # when nothing finite was produced at all.
                if not _finite_list(preds):
                    details["errors"].append("non-finite prop projections on sample rows")
                    return False, details, predictor, preds
    except Exception as exc:  # corrupt artifact / unloadable model
        details["errors"].append(f"loader/prediction failed: {type(exc).__name__}: {exc}")
        return False, details, None, None
    return True, details, predictor, preds


def _check_data(kind, champion_dir, staging_dir, db_path, train_result=None):
    details = {}
    if kind == "team":
        champ = _team_data_facts(champion_dir)
        chall = _team_data_facts(staging_dir)
        # Train-result counts (e.g. train_production return) supplement metadata.
        res_metrics = {}
        if isinstance(train_result, dict):
            res_metrics = train_result.get("signal_a") or train_result.get("metrics") or {}
        if chall["n"] is None:
            chall["n"] = _find_count([res_metrics if isinstance(res_metrics, dict) else {}])
    else:
        champ = _prop_data_facts(champion_dir)
        chall = _prop_data_facts(staging_dir)
        if chall["n"] is None and isinstance(train_result, dict):
            metrics = train_result.get("metrics") or {}
            total = sum(int(_finite((m or {}).get("n_train")) or 0) for m in metrics.values()
                        if _finite((m or {}).get("n_train")) is not None)
            chall["n"] = total or None
    details["champion_n"] = champ["n"]
    details["challenger_n"] = chall["n"]
    details["champion_latest_date"] = champ["latest_date"]
    details["challenger_latest_date"] = chall["latest_date"]
    reasons = []
    if champ["n"] is not None:
        if chall["n"] is None:
            reasons.append("challenger training count not recorded (champion used "
                           f"{champ['n']})")
        elif chall["n"] < champ["n"]:
            reasons.append(f"challenger trained on {chall['n']} rows/games < champion's {champ['n']}")
    else:
        details["note"] = "champion training count not recorded; count check skipped"
    if champ["latest_date"]:
        if chall["latest_date"] is None:
            # Fall back to the DB's latest completed game for the challenger.
            _n, db_latest = _db_completed_facts(db_path)
            chall["latest_date"] = db_latest
            details["challenger_latest_date"] = db_latest
        if chall["latest_date"] is not None and str(chall["latest_date"])[:10] < str(champ["latest_date"])[:10]:
            reasons.append(f"challenger latest training date {chall['latest_date']} older than "
                           f"champion's {champ['latest_date']}")
    return (not reasons), details, reasons


def _check_quality(kind, champion_dir, staging_dir):
    if kind == "team":
        champ_metrics, _a, _b = _canonical_team_metrics(champion_dir)
        chall_metrics, _a2, _b2 = _canonical_team_metrics(staging_dir)
    else:
        champ_metrics, _m = _canonical_prop_metrics(champion_dir)
        chall_metrics, _m2 = _canonical_prop_metrics(staging_dir)
    details = {"champion": champ_metrics, "challenger": chall_metrics, "comparisons": {}}
    reasons = []
    compared = 0
    # Prop types present in champion metadata must exist in challenger.
    if kind == "props":
        champ_meta = _read_json(os.path.join(champion_dir, "props", "prop_metadata.json")) or {}
        chall_meta = _read_json(os.path.join(staging_dir, "props", "prop_metadata.json")) or {}
        champ_types = set((champ_meta.get("props") or {}).keys())
        chall_types = set((chall_meta.get("props") or {}).keys())
        for ptype in sorted(champ_types - chall_types):
            reasons.append(f"prop type {ptype!r} present in champion but absent in challenger")
        details["champion_prop_types"] = sorted(champ_types)
        details["challenger_prop_types"] = sorted(chall_types)
    for key, champ_val in champ_metrics.items():
        chall_val = chall_metrics.get(key)
        if chall_val is None or _finite(chall_val) is None:
            details["comparisons"][key] = {
                "champion": champ_val, "challenger": chall_val,
                "relative_change": None, "worse_beyond_tolerance": True,
                "missing_or_nonfinite_challenger": True,
            }
            reasons.append(
                f"{key} missing or non-finite in challenger (champion {champ_val})")
            continue
        compared += 1
        rel = (chall_val - champ_val) / abs(champ_val) if champ_val != 0 else None
        details["comparisons"][key] = {
            "champion": champ_val, "challenger": chall_val,
            "relative_change": rel,
            "worse_beyond_tolerance": _worse_by_more_than(champ_val, chall_val),
        }
        if _worse_by_more_than(champ_val, chall_val):
            reasons.append(
                f"{key} regressed {champ_val} -> {chall_val} "
                f"({(rel * 100 if rel is not None else float('inf')):.1f}% worse, tolerance {METRIC_TOLERANCE:.0%})"
            )
    if not champ_metrics:
        note = ("quality check passed by default: champion itself has no metrics at all")
        details["note"] = note
        # Passed by default only when champion has no metrics; state in reasons.
        return True, details, [note], champ_metrics, chall_metrics
    return (not reasons), details, reasons, champ_metrics, chall_metrics


def _check_stability(kind, champion_dir, staging_dir, db_path, chall_predictor, chall_preds):
    details = {"n": 0}
    champ_exists = any(os.path.exists(os.path.join(champion_dir, rel)) for rel in KIND_FILES[kind])
    if not champ_exists:
        details["note"] = "no champion artifacts; stability check skipped"
        return True, details, []
    try:
        if kind == "team":
            games = team_sample_games(db_path)
            if not games:
                details["note"] = "no sample games available; stability check skipped"
                return True, details, []
            champ_predictor = load_team_predictor(champion_dir, db_path)
            champ_preds = predict_team_sample(champ_predictor, games)
            if chall_preds is None:
                chall_preds = predict_team_sample(chall_predictor, games)
            margin_mean, margin_max = _mean_abs_diff(
                [p.get("pred_margin") for p in (champ_preds or []) if p],
                [p.get("pred_margin") for p in (chall_preds or []) if p])
            total_mean, total_max = _mean_abs_diff(
                [p.get("pred_total") for p in (champ_preds or []) if p],
                [p.get("pred_total") for p in (chall_preds or []) if p])
            prob_mean, prob_max = _mean_abs_diff(
                [p.get("home_win_prob") for p in (champ_preds or []) if p],
                [p.get("home_win_prob") for p in (chall_preds or []) if p])
            details.update({
                "n": len(games),
                "margin_mean_abs": margin_mean, "margin_max_abs": margin_max,
                "total_mean_abs": total_mean, "total_max_abs": total_max,
                "win_prob_mean_abs": prob_mean, "win_prob_max_abs": prob_max,
            })
            reasons = []
            if margin_mean is not None and margin_mean > STABILITY_MARGIN_MAX:
                reasons.append(f"stability: mean |d margin| {margin_mean:.2f} > {STABILITY_MARGIN_MAX}")
            if prob_mean is not None and prob_mean > STABILITY_WIN_PROB_MAX:
                reasons.append(f"stability: mean |d win prob| {prob_mean:.3f} > {STABILITY_WIN_PROB_MAX}")
            return (not reasons), details, reasons
        rows = prop_sample_rows(db_path)
        if not rows:
            details["note"] = "no prop sample rows available; stability check skipped"
            return True, details, []
        champ_predictor = load_prop_predictor(champion_dir, db_path)
        champ_preds = predict_prop_sample(champ_predictor, rows, db_path)
        if chall_preds is None:
            chall_preds = predict_prop_sample(chall_predictor, rows, db_path)
        mean_abs, max_abs = _mean_abs_diff(champ_preds, chall_preds)
        details.update({"n": len(rows), "proj_mean_abs": mean_abs, "proj_mean_max_abs": max_abs})
        reasons = []
        per_type = {}
        types = [r.get("prop_type") if isinstance(r, dict) else None for r in rows]
        for ptype in sorted({t for t in types if t is not None}):
            idx = [i for i, t in enumerate(types) if t == ptype]
            champ_vals = [champ_preds[i] if i < len(champ_preds or []) else None for i in idx]
            chall_vals = [chall_preds[i] if i < len(chall_preds or []) else None for i in idx]
            m_abs, mx_abs = _mean_abs_diff(champ_vals, chall_vals)
            finite_champ = _finite_list(champ_vals)
            champ_mean = (sum(finite_champ) / len(finite_champ)) if finite_champ else None
            rel = None
            if m_abs is not None and champ_mean is not None and abs(champ_mean) > 1e-9:
                rel = m_abs / abs(champ_mean)
            entry = {
                "n": len(idx), "mean_abs_diff": m_abs, "max_abs_diff": mx_abs,
                "champion_mean": champ_mean, "relative_mean_abs_diff": rel,
            }
            per_type[str(ptype)] = entry
            if finite_champ and not _finite_list(chall_vals):
                reasons.append(f"stability: props {ptype!r} challenger produced no finite projections")
                continue
            if rel is None:
                entry["note"] = "champion mean ~0 or no paired values; relative check skipped"
                continue
            if len(idx) < STABILITY_PROP_MIN_N:
                entry["note"] = f"n<{STABILITY_PROP_MIN_N}; too few rows for the relative check"
                continue
            if rel > STABILITY_PROP_REL_MAX:
                reasons.append(
                    f"stability: props {ptype!r} mean |d proj_mean| {m_abs:.4f} "
                    f"is {rel:.1%} of champion mean {champ_mean:.4f} > {STABILITY_PROP_REL_MAX:.0%}")
        # Rows without prop_type: fall back to overall relative check.
        if not per_type:
            finite_champ = _finite_list(champ_preds)
            champ_mean = (sum(finite_champ) / len(finite_champ)) if finite_champ else None
            if mean_abs is not None and champ_mean and abs(champ_mean) > 1e-9:
                rel = mean_abs / abs(champ_mean)
                per_type["<all>"] = {"n": len(rows), "mean_abs_diff": mean_abs,
                                     "max_abs_diff": max_abs, "champion_mean": champ_mean,
                                     "relative_mean_abs_diff": rel}
                if rel > STABILITY_PROP_REL_MAX:
                    reasons.append(
                        f"stability: props mean |d proj_mean| {mean_abs:.4f} is {rel:.1%} "
                        f"of champion mean {champ_mean:.4f} > {STABILITY_PROP_REL_MAX:.0%}")
        details["per_prop_type"] = per_type
        return (not reasons), details, reasons
    except Exception as exc:
        details["error"] = f"{type(exc).__name__}: {exc}"
        return False, details, [f"stability check failed: {details['error']}"]


# ---------------------------------------------------------------------------
# Archive / promote / rollback
# ---------------------------------------------------------------------------
def _archive_id(ts, kind):
    return f"{ts}_{kind}"


def _archive_current(model_dir, kind, reason, extra=None):
    """Copy current live files of ``kind`` into a new archive dir; return manifest."""
    ts = _timestamp()
    aid = _archive_id(ts, kind)
    adir = os.path.join(_archive_root(model_dir), aid)
    os.makedirs(adir, exist_ok=True)
    files = {}
    for rel in KIND_FILES[kind]:
        src = os.path.join(model_dir, rel)
        if os.path.exists(src):
            dst = os.path.join(adir, rel)
            os.makedirs(os.path.dirname(dst), exist_ok=True)
            shutil.copyfile(src, dst)
            files[rel] = {"sha256": _sha256(src), "size": os.path.getsize(src)}
        else:
            files[rel] = {"missing": True}
    if kind == "team":
        metrics, _a, _b = _canonical_team_metrics(model_dir)
        facts = _team_data_facts(model_dir)
    else:
        metrics, _m = _canonical_prop_metrics(model_dir)
        facts = _prop_data_facts(model_dir)
    manifest = {
        "archive_id": aid, "timestamp": ts, "kind": kind, "reason": reason,
        "model_version": facts.get("model_version"), "trained_at": facts.get("trained_at"),
        "metrics": metrics, "files": files,
    }
    if extra:
        manifest.update(extra)
    _write_json(os.path.join(adir, "manifest.json"), manifest)
    return manifest


def _prune_archives(model_dir, keep=None):
    """Keep 8 archives per kind; pre-rollback archives separately (keep 4)."""
    root = _archive_root(model_dir)
    if not os.path.isdir(root):
        return []
    entries = sorted(
        name for name in os.listdir(root) if os.path.isdir(os.path.join(root, name)))
    groups = {}
    for name in entries:
        manifest = _read_json(os.path.join(root, name, "manifest.json")) or {}
        kind = manifest.get("kind")
        if not kind:
            for suffix in ("team", "props"):
                if name.endswith("_" + suffix):
                    kind = suffix
                    break
        kind = kind or "unknown"
        reason = str(manifest.get("reason") or "")
        is_pre = "pre-rollback" in reason
        key = (kind, is_pre)
        groups.setdefault(key, []).append(name)
    removed = []
    for (kind, is_pre), names in groups.items():
        limit = MAX_PRE_ROLLBACK_ARCHIVES if is_pre else MAX_ARCHIVES_PER_KIND
        names_sorted = sorted(names)
        while len(names_sorted) > limit:
            victim = names_sorted.pop(0)
            shutil.rmtree(os.path.join(root, victim), ignore_errors=True)
            removed.append(victim)
    return removed


def _append_history(model_dir, record):
    root = _archive_root(model_dir)
    os.makedirs(root, exist_ok=True)
    record = {"timestamp": _utc_now().isoformat(), **record}
    with open(os.path.join(root, "retrain_history.jsonl"), "a", encoding="utf-8") as handle:
        handle.write(json.dumps(record, default=str) + "\n")


def _stamp_metadata(staging_dir, kind, model_version):
    now_iso = _utc_now().isoformat()
    if kind == "team":
        rels = ["nfl_signal_a_metadata.json", "nfl_signal_b_metadata.json"]
    else:
        rels = ["props/prop_metadata.json"]
    for rel in rels:
        path = os.path.join(staging_dir, rel)
        payload = _read_json(path)
        if payload is None:
            payload = {}
        # Keep trainer's trained_at if present; record promotion separately.
        if not payload.get("trained_at"):
            payload["trained_at"] = now_iso
        payload["promoted_at"] = now_iso
        payload["model_version"] = model_version
        _write_json(path, payload)
    return now_iso


def _promote_kind(model_dir, staging_dir, kind, reason, metrics=None):
    """Archive champion, stamp challenger, atomically replace live files."""
    assert not (set(KIND_FILES[kind]) & PROTECTED_FILES)
    archive = _archive_current(model_dir, kind, reason=reason, extra={"metrics_at_archive": metrics})
    date_str = _utc_now().strftime("%Y%m%d-%H%M")
    prefix = "team" if kind == "team" else "props"
    model_version = f"{prefix}_{date_str}"
    _stamp_metadata(staging_dir, kind, model_version)
    _write_marker(model_dir, kind, archive["archive_id"])
    try:
        for rel in KIND_FILES[kind]:
            src = os.path.join(staging_dir, rel)
            if os.path.exists(src):
                _atomic_copy(src, os.path.join(model_dir, rel))
    except BaseException:
        # Put the champion back; keep the marker only if that also fails.
        try:
            _restore_archive_files(os.path.join(_archive_root(model_dir), archive["archive_id"]),
                                   kind, model_dir)
        except Exception:
            raise
        _clear_marker(model_dir)
        raise
    _clear_marker(model_dir)
    _prune_archives(model_dir)
    return archive, model_version


# ---------------------------------------------------------------------------
# Per-kind evaluation
# ---------------------------------------------------------------------------
def _evaluate_kind(kind, model_dir, staging_dir, db_path, force=False):
    result = {
        "kind": kind, "decision": "rejected", "would_promote": False,
        "reasons": [], "checks": {}, "force_applied": False,
        "champion_metrics": {}, "challenger_metrics": {}, "stability": {},
        "model_version": None, "archive_id": None,
    }
    train_result = None
    train_fn = train_team_challenger if kind == "team" else train_prop_challenger
    with contextlib.redirect_stdout(sys.stderr):
        train_fn(db_path, staging_dir)  # raises on failure (handled by caller)

    ok, details, chall_predictor, chall_preds = _check_integrity(kind, staging_dir, db_path)
    result["checks"]["integrity"] = {"pass": ok, **details}
    if not ok:
        result["reasons"].extend(details.get("errors") or ["integrity check failed"])
        # Still surface metrics for the report when readable.
        try:
            _q_ok, _qd, _qr, cm, hm = _check_quality(kind, model_dir, staging_dir)
            result["champion_metrics"], result["challenger_metrics"] = cm, hm
        except Exception:
            pass
        return result

    ok_data, data_details, data_reasons = _check_data(kind, model_dir, staging_dir, db_path)
    result["checks"]["data_sanity"] = {"pass": ok_data, **data_details}
    result["reasons"].extend(data_reasons)

    ok_q, q_details, q_reasons, champ_metrics, chall_metrics = _check_quality(kind, model_dir, staging_dir)
    result["checks"]["quality"] = {"pass": ok_q, **q_details}
    result["champion_metrics"] = champ_metrics
    result["challenger_metrics"] = chall_metrics
    result["reasons"].extend(q_reasons)

    ok_s, s_details, s_reasons = _check_stability(kind, model_dir, staging_dir, db_path,
                                                  chall_predictor, chall_preds)
    result["checks"]["stability"] = {"pass": ok_s, **s_details}
    result["stability"] = s_details
    if not ok_s:
        if force:
            result["force_applied"] = True
            result["checks"]["stability"]["forced"] = True
            result["reasons"].append(f"stability breach overridden by --force: {'; '.join(s_reasons)}")
        else:
            result["reasons"].extend(s_reasons)

    hard_fail = (
        not result["checks"]["integrity"]["pass"]
        or not ok_data
        or not ok_q
        or (not ok_s and not force)
    )
    result["would_promote"] = not hard_fail
    result["decision"] = "promote" if result["would_promote"] else "rejected"
    return result


def run_retrain(db_path=None, model_dir=None, kinds=("team", "props"),
                dry_run=False, force=False, record=False):
    """Train challengers, guard, and (unless dry-run) promote per kind.

    Returns (report_dict, exit_code). Raises RuntimeError if the lock is held,
    a promotion marker exists, or the DB preflight fails.
    """
    db_path = os.path.abspath(db_path or config.NFL_DATABASE_PATH)
    model_dir = os.path.abspath(model_dir or config.NFL_MODEL_DIR)
    _check_no_promotion_marker(model_dir)
    _preflight_db(db_path)
    _sweep_stale_staging(model_dir)
    kinds = tuple(k for k in kinds if k in KIND_FILES)
    ts = _timestamp()
    staging_dir = os.path.join(_staging_root(model_dir), ts)
    os.makedirs(staging_dir, exist_ok=True)
    report = {
        "timestamp": _utc_now().isoformat(), "staging_dir": staging_dir,
        "dry_run": bool(dry_run), "force": bool(force), "kinds": {},
        "staging_kept": None, "errors": [], "history_preview": [],
    }
    failed = False
    keep_staging = False
    try:
        with _RetrainLock(model_dir):
            for kind in kinds:
                try:
                    kind_result = _evaluate_kind(kind, model_dir, staging_dir, db_path, force=force)
                except Exception as exc:
                    failed = True
                    kind_result = {
                        "kind": kind, "decision": "error", "would_promote": False,
                        "reasons": [f"training/evaluation failed: {type(exc).__name__}: {exc}"],
                        "checks": {}, "force_applied": False,
                        "champion_metrics": {}, "challenger_metrics": {},
                        "stability": {}, "model_version": None, "archive_id": None,
                    }
                    report["errors"].append(f"{kind}: {kind_result['reasons'][0]}")
                if kind_result.get("would_promote") and not dry_run:
                    try:
                        archive, model_version = _promote_kind(
                            model_dir, staging_dir, kind,
                            reason="retrain promotion",
                            metrics={"champion": kind_result.get("champion_metrics"),
                                     "challenger": kind_result.get("challenger_metrics")},
                        )
                        kind_result["decision"] = "promoted"
                        kind_result["archive_id"] = archive["archive_id"]
                        kind_result["model_version"] = model_version
                    except Exception as exc:
                        failed = True
                        kind_result["decision"] = "error"
                        kind_result["reasons"] = list(kind_result.get("reasons") or []) + [
                            f"promotion failed: {type(exc).__name__}: {exc}"]
                        report["errors"].append(f"{kind}: {kind_result['reasons'][-1]}")
                elif kind_result.get("would_promote") and dry_run:
                    kind_result["decision"] = "dry_run_would_promote"
                kind_result.setdefault("timestamp", report["timestamp"])
                report["kinds"][kind] = kind_result
                history_record = {
                    "kind": kind, "decision": kind_result["decision"],
                    "reasons": kind_result.get("reasons") or [],
                    "reason": "; ".join(kind_result.get("reasons") or []) or kind_result["decision"],
                    "dry_run": bool(dry_run), "force": bool(force),
                    "model_version": kind_result.get("model_version"),
                    "archive_id": kind_result.get("archive_id"),
                    "metrics": {"champion": kind_result.get("champion_metrics"),
                                "challenger": kind_result.get("challenger_metrics")},
                    "stability": kind_result.get("stability") or {},
                }
                if dry_run and not record:
                    line = json.dumps({"timestamp": _utc_now().isoformat(), **history_record}, default=str)
                    report["history_preview"].append(history_record)
                    print(f"[dry-run] would append history: {line}", file=sys.stderr)
                else:
                    _append_history(model_dir, history_record)
    except RuntimeError:
        raise
    finally:
        if failed:
            keep_staging = True
            report["staging_kept"] = staging_dir
        if not keep_staging:
            shutil.rmtree(staging_dir, ignore_errors=True)
            try:
                os.rmdir(_staging_root(model_dir))
            except OSError:
                pass
    return report, (1 if failed else 0)


# ---------------------------------------------------------------------------
# Rollback / list
# ---------------------------------------------------------------------------
def _verify_archive(adir):
    manifest_path = os.path.join(adir, "manifest.json")
    if not os.path.exists(manifest_path):
        return False, ["manifest missing"]
    manifest = _read_json(manifest_path)
    if manifest is None:
        return False, ["manifest unreadable"]
    errors = []
    files = manifest.get("files") or {}
    if not files:
        errors.append("manifest has no files")
    for rel, info in files.items():
        if not isinstance(info, dict) or info.get("missing"):
            continue
        path = os.path.join(adir, rel)
        if not os.path.exists(path):
            errors.append(f"archived file missing: {rel}")
        elif info.get("sha256") and _sha256(path) != info["sha256"]:
            errors.append(f"sha256 mismatch: {rel}")
    return (not errors), errors


def list_archives(model_dir=None):
    model_dir = os.path.abspath(model_dir or config.NFL_MODEL_DIR)
    root = _archive_root(model_dir)
    out = []
    if os.path.isdir(root):
        for name in sorted(os.listdir(root)):
            adir = os.path.join(root, name)
            if not os.path.isdir(adir):
                continue
            manifest = _read_json(os.path.join(adir, "manifest.json")) or {}
            valid, verr = _verify_archive(adir)
            out.append({
                "archive_id": name,
                "timestamp": manifest.get("timestamp") or name,
                "kind": manifest.get("kind"),
                "model_version": manifest.get("model_version"),
                "reason": manifest.get("reason"),
                "files": sorted((manifest.get("files") or {}).keys()),
                "valid": valid,
                "errors": verr,
            })
    return out


def _restore_archive_files(adir, kind, model_dir):
    restored = []
    for rel in KIND_FILES.get(kind, []):
        src = os.path.join(adir, rel)
        if os.path.exists(src):
            _atomic_copy(src, os.path.join(model_dir, rel))
            restored.append(rel)
    return restored


def _load_test_kind(kind, model_dir, db_path=None):
    with contextlib.redirect_stdout(sys.stderr):
        if kind == "team":
            return load_team_predictor(model_dir, db_path)
        return load_prop_predictor(model_dir, db_path)


def run_rollback(model_dir=None, archive_id=None, db_path=None):
    """Archive current files, verify+restore the given/latest valid archive,
    load-test it, and restore the pre-rollback archive if that fails."""
    model_dir = os.path.abspath(model_dir or config.NFL_MODEL_DIR)
    # No marker check here: rollback is the recovery path for an interrupted
    # promotion. It writes its own marker and clears it on success.
    root = _archive_root(model_dir)
    archives = list_archives(model_dir)
    valid_archives = [a for a in archives if a.get("valid")]
    if archive_id:
        match = next((a for a in archives if a["archive_id"] == archive_id), None)
        if match is None:
            matches = [a for a in archives if archive_id in a["archive_id"]]
            if len(matches) == 1:
                match = matches[0]
        if match is None:
            raise FileNotFoundError(f"archive not found: {archive_id}")
        if not match.get("valid"):
            raise ValueError(f"archive {match['archive_id']} failed verification: "
                             f"{'; '.join(match.get('errors') or [])}")
    else:
        if not valid_archives:
            raise FileNotFoundError("no valid archives available for rollback")
        match = valid_archives[-1]
    aid = match["archive_id"]
    adir = os.path.join(root, aid)
    ok, errors = _verify_archive(adir)
    if not ok:
        raise ValueError(f"archive {aid} failed verification: {'; '.join(errors)}")
    kind = match.get("kind") or "team"
    with _RetrainLock(model_dir):
        pre = _archive_current(model_dir, kind, reason=f"pre-rollback (restoring {aid})")
        pre_dir = os.path.join(root, pre["archive_id"])
        _write_marker(model_dir, kind, aid)
        restored = _restore_archive_files(adir, kind, model_dir)
        try:
            _load_test_kind(kind, model_dir, db_path)
        except Exception as exc:
            # Restore pre-rollback files, clear marker, fail.
            _restore_archive_files(pre_dir, kind, model_dir)
            _clear_marker(model_dir)
            raise RuntimeError(
                f"rollback load test failed ({type(exc).__name__}: {exc}); "
                f"restored pre-rollback archive {pre['archive_id']}") from exc
        _clear_marker(model_dir)
        _prune_archives(model_dir)
        _append_history(model_dir, {
            "kind": kind, "decision": "rolled_back", "reason": f"restored {aid}",
            "reasons": [f"restored {aid}"], "archive_id": aid,
            "pre_rollback_archive_id": pre["archive_id"], "restored_files": restored,
            "metrics": {"champion": {}, "challenger": {}}, "stability": {},
        })
    return {"archive_id": aid, "kind": kind, "pre_rollback_archive_id": pre["archive_id"],
            "restored_files": restored, "model_version": match.get("model_version")}


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def _parse_kinds(value):
    if not value:
        return ("team", "props")
    kinds = tuple(k.strip().lower() for k in str(value).split(",") if k.strip())
    for kind in kinds:
        if kind not in KIND_FILES:
            raise ValueError(f"unknown kind {kind!r} (expected team, props)")
    return kinds


def _print_summary(report):
    print(f"NFL retrain {report.get('timestamp')} dry_run={report.get('dry_run')} force={report.get('force')}")
    for kind, result in (report.get("kinds") or {}).items():
        print(f"  {kind}: {result.get('decision')} model_version={result.get('model_version')} "
              f"archive={result.get('archive_id')}")
        for reason in result.get("reasons") or []:
            print(f"    - {reason}")
        stab = result.get("stability") or {}
        if stab:
            print(f"    stability: {stab}")
    if report.get("staging_kept"):
        print(f"  staging kept for inspection: {report['staging_kept']}")
    for err in report.get("errors") or []:
        print(f"  error: {err}")


def main(argv=None):
    parser = argparse.ArgumentParser(description="Safe weekly NFL model retrain")
    parser.add_argument("--dry-run", action="store_true", help="train + evaluate, never promote")
    parser.add_argument("--force", action="store_true", help="override stability breaches only")
    parser.add_argument("--rollback", nargs="?", const="__latest__", default=None,
                        metavar="ARCHIVE_ID", help="restore latest (or given) archive")
    parser.add_argument("--list-archives", action="store_true")
    parser.add_argument("--record", action="store_true",
                        help="in dry-run, still write retrain_history.jsonl")
    parser.add_argument("--clear-marker", action="store_true",
                        help="remove .promotion_in_progress after manual inspection")
    parser.add_argument("--kinds", default=None, help="comma list: team,props")
    parser.add_argument("--db-path", "--db", dest="db_path", default=None)
    parser.add_argument("--model-dir", default=None)
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args(argv)
    model_dir = args.model_dir or config.NFL_MODEL_DIR
    try:
        kinds = _parse_kinds(args.kinds)
    except ValueError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    try:
        if args.clear_marker:
            removed = _clear_marker(model_dir)
            payload = {"cleared": removed, "marker": _marker_path(model_dir)}
            if args.json:
                print(json.dumps(payload, indent=2, default=str))
            else:
                print(f"promotion marker {'removed' if removed else 'not present'}")
            return 0
        if args.list_archives:
            archives = list_archives(model_dir)
            if args.json:
                print(json.dumps({"archives": archives}, indent=2, default=str))
            else:
                for a in archives:
                    print(f"{a['archive_id']} kind={a['kind']} version={a['model_version']} "
                          f"reason={a['reason']}")
                if not archives:
                    print("no archives")
            return 0
        if args.rollback is not None:
            aid = None if args.rollback == "__latest__" else args.rollback
            with contextlib.redirect_stdout(sys.stderr):
                result = run_rollback(model_dir=model_dir, archive_id=aid, db_path=args.db_path)
            if args.json:
                print(json.dumps(result, indent=2, default=str))
            else:
                print(f"rolled back from {result['archive_id']} (pre-rollback archive "
                      f"{result['pre_rollback_archive_id']}); restored {result['restored_files']}")
            return 0
        if args.json:
            with contextlib.redirect_stdout(sys.stderr):
                report, code = run_retrain(db_path=args.db_path, model_dir=model_dir,
                                           kinds=kinds, dry_run=args.dry_run,
                                           force=args.force, record=args.record)
        else:
            report, code = run_retrain(db_path=args.db_path, model_dir=model_dir,
                                       kinds=kinds, dry_run=args.dry_run,
                                       force=args.force, record=args.record)
    except Exception as exc:
        print(f"error: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 1
    if args.json:
        print(json.dumps(report, indent=2, default=str))
    else:
        _print_summary(report)
    return code


if __name__ == "__main__":
    raise SystemExit(main())
