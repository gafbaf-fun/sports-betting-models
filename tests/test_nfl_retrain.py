"""Hermetic tests for model.nfl.retrain (temp dirs/DBs, fake trainers)."""
import fcntl
import hashlib
import io
import itertools
import json
import os
import shutil
import sqlite3
import tempfile
import time
import unittest
from contextlib import redirect_stderr, redirect_stdout
from datetime import datetime, timedelta, timezone
from unittest import mock

from model.nfl import clv_tracker, retrain


def _sha(path):
    with open(path, "rb") as fh:
        return hashlib.sha256(fh.read()).hexdigest()


def _write(path, content):
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    mode = "wb" if isinstance(content, bytes) else "w"
    with open(path, mode) as fh:
        fh.write(content)


def _team_meta_a(**over):
    metrics = {
        "n_games": 100, "margin_rmse": 10.0, "margin_mae": 8.0,
        "total_rmse": 11.0, "total_mae": 9.0,
        "winner_log_loss": 0.60, "winner_brier": 0.20,
    }
    metrics.update(over)
    return {"model": "nfl_signal_a", "trained_at": "2026-12-01T00:00:00+00:00",
            "latest_training_date": "2026-12-01", "metrics": metrics}


def _team_meta_b(**over):
    metrics = {
        "spread_rmse": 10.1, "spread_mae": 8.1, "total_rmse": 11.1, "total_mae": 9.1,
        "ml_log_loss": 0.61, "ml_brier": 0.21,
    }
    metrics.update(over)
    return {"model": "nfl_signal_b", "trained_at": "2026-12-01T00:00:00+00:00",
            "latest_training_date": "2026-12-01", "metrics": metrics}


def _prop_meta(rmse=10.0, n_train=500, latest="2026-12-01"):
    return {
        "model": "nfl_props", "trained_at": "2026-12-01T00:00:00+00:00",
        "latest_training_date": latest,
        "props": {
            "Passing Yards": {"metrics": {"rmse": rmse, "mae": 8.0, "n_train": n_train}},
            "Anytime TD": {"metrics": {"log_loss": 0.5, "brier": 0.15, "n_train": n_train}},
        },
    }


class FakeTeamPredictor:
    def __init__(self, margin_shift=0.0, prob_shift=0.0):
        self.margin_shift = margin_shift
        self.prob_shift = prob_shift

    def predict_game(self, home, away, season, week, **kw):
        return {"signal_a": {
            "pred_margin": 3.0 + self.margin_shift,
            "pred_total": 44.0,
            "home_win_prob": 0.55 + self.prob_shift,
        }, "signal_b": {}}


class FakePropPredictor:
    def __init__(self, shift=0.0):
        self.shift = shift

    def predict_prop_sample(self, rows):
        return [100.0 + self.shift for _ in rows]


class RetrainBase(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp(prefix="nfl_retrain_test_")
        self.addCleanup(lambda: __import__("shutil").rmtree(self.tmp, ignore_errors=True))
        self.model_dir = os.path.join(self.tmp, "models", "nfl")
        self.db_path = os.path.join(self.tmp, "nfl.db")
        self._make_db()
        self._make_champion()
        self.state = {
            "team_train": {},          # overrides for challenger A metrics
            "team_n": 120, "team_latest": "2026-12-08",
            "prop_rmse": 10.0, "prop_n": 600, "prop_latest": "2026-12-08",
            "margin_shift": 0.0, "prob_shift": 0.0, "prop_shift": 0.0,
            "corrupt_team": False, "omit_team_b": False, "counter": 0,
            "omit_prop_type": False, "fail_load_on_live": False,
            "raise_keyboard_interrupt": False,
        }
        clock = itertools.count()
        base_now = datetime(2026, 12, 10, 12, 0, tzinfo=timezone.utc)
        p1 = mock.patch.object(retrain, "train_team_challenger", self._fake_team_train)
        p2 = mock.patch.object(retrain, "train_prop_challenger", self._fake_prop_train)
        p3 = mock.patch.object(retrain, "load_team_predictor", self._fake_load_team)
        p4 = mock.patch.object(retrain, "load_prop_predictor", self._fake_load_prop)
        p5 = mock.patch.object(
            retrain, "_utc_now",
            side_effect=lambda: base_now + timedelta(seconds=next(clock)),
        )
        for p in (p1, p2, p3, p4, p5):
            p.start()
            self.addCleanup(p.stop)

    # -- fixtures -------------------------------------------------------
    def _make_db(self):
        con = sqlite3.connect(self.db_path)
        con.execute("CREATE TABLE nfl_games (season INT, week INT, home_team TEXT, "
                    "away_team TEXT, gameday TEXT, home_score REAL, away_score REAL)")
        con.executemany(
            "INSERT INTO nfl_games VALUES (2026,15,?,?, '2026-12-15', NULL, NULL)",
            [("KC", "BUF"), ("PHI", "DAL")])
        con.execute("CREATE TABLE nfl_prop_snapshots (season INT, week INT, prop_type TEXT, "
                    "is_alternate INT, game_id TEXT, player_id TEXT, line REAL)")
        con.executemany(
            "INSERT INTO nfl_prop_snapshots VALUES (2026,15,'Passing Yards',0,?,?,250.5)",
            [(f"g{i % 4}", f"p{i}") for i in range(20)])
        con.commit()
        con.close()

    def _make_champion(self):
        _write(os.path.join(self.model_dir, "nfl_signal_a.joblib"), b"champion-a")
        _write(os.path.join(self.model_dir, "nfl_signal_b.joblib"), b"champion-b")
        _write(os.path.join(self.model_dir, "nfl_signal_a_metadata.json"),
               json.dumps(_team_meta_a()))
        _write(os.path.join(self.model_dir, "nfl_signal_b_metadata.json"),
               json.dumps(_team_meta_b()))
        _write(os.path.join(self.model_dir, "props", "prop_models.joblib"), b"champion-props")
        _write(os.path.join(self.model_dir, "props", "prop_metadata.json"),
               json.dumps(_prop_meta()))
        for name in retrain.PROTECTED_FILES:
            _write(os.path.join(self.model_dir, name), f"protected-{name}")

    # -- fakes ----------------------------------------------------------
    def _fake_team_train(self, db_path, staging_dir):
        if self.state.get("raise_keyboard_interrupt"):
            raise KeyboardInterrupt()
        self.state["counter"] += 1
        tag = f"challenger-{self.state['counter']}".encode()
        _write(os.path.join(staging_dir, "nfl_signal_a.joblib"), b"A-" + tag)
        if not self.state["omit_team_b"]:
            _write(os.path.join(staging_dir, "nfl_signal_b.joblib"), b"B-" + tag)
        meta_a = _team_meta_a(n_games=self.state["team_n"], **self.state["team_train"])
        meta_a["latest_training_date"] = self.state["team_latest"]
        _write(os.path.join(staging_dir, "nfl_signal_a_metadata.json"), json.dumps(meta_a))
        meta_b = _team_meta_b()
        meta_b["latest_training_date"] = self.state["team_latest"]
        _write(os.path.join(staging_dir, "nfl_signal_b_metadata.json"), json.dumps(meta_b))
        return {"signal_a": meta_a["metrics"]}

    def _fake_prop_train(self, db_path, staging_dir):
        self.state["counter"] += 1
        tag = f"challenger-props-{self.state['counter']}".encode()
        _write(os.path.join(staging_dir, "props", "prop_models.joblib"), tag)
        prop_meta = _prop_meta(rmse=self.state["prop_rmse"],
                               n_train=self.state["prop_n"],
                               latest=self.state["prop_latest"])
        if self.state.get("omit_prop_type"):
            prop_meta["props"].pop("Anytime TD", None)
        _write(os.path.join(staging_dir, "props", "prop_metadata.json"),
               json.dumps(prop_meta))
        return {"metrics": {}}

    def _fake_load_team(self, model_dir, db_path=None):
        if self.state.get("fail_load_on_live") and "nfl_staging" not in str(model_dir):
            raise ValueError("load test boom")
        if self.state["corrupt_team"] and "nfl_staging" in str(model_dir):
            raise ValueError("corrupt artifact")
        if "nfl_staging" in str(model_dir):
            return FakeTeamPredictor(self.state["margin_shift"], self.state["prob_shift"])
        return FakeTeamPredictor()

    def _fake_load_prop(self, model_dir, db_path=None):
        if "nfl_staging" in str(model_dir):
            return FakePropPredictor(self.state["prop_shift"])
        return FakePropPredictor()

    # -- helpers --------------------------------------------------------
    def run_it(self, **kw):
        kw.setdefault("db_path", self.db_path)
        kw.setdefault("model_dir", self.model_dir)
        return retrain.run_retrain(**kw)

    def live_bytes(self, rel):
        with open(os.path.join(self.model_dir, rel), "rb") as fh:
            return fh.read()

    def archive_dirs(self):
        root = retrain._archive_root(self.model_dir)
        if not os.path.isdir(root):
            return []
        return sorted(d for d in os.listdir(root) if os.path.isdir(os.path.join(root, d)))

    def protected_hashes(self):
        return {n: _sha(os.path.join(self.model_dir, n)) for n in retrain.PROTECTED_FILES}


class TestRetrain(RetrainBase):
    def test_prop_sample_features_use_the_requested_db(self):
        from model.nfl.database import upsert_games
        from model.nfl.prop_feature_store import NFLPropFeatureEngine
        from model.nfl.prop_predictor import NFLPropPredictor

        db_path = os.path.join(self.tmp, "other.db")
        upsert_games([{"game_id": "g", "season": 2026, "week": 15, "gameday": "2026-12-15",
                       "home_team": "KC", "away_team": "BUF"}], db_path=db_path)
        used = []
        real_fit = NFLPropFeatureEngine.fit_from_db

        def fit(engine, db_path=None, **kw):
            used.append(db_path)
            return real_fit(engine, db_path=db_path, **kw)

        rows = [{"game_id": "g", "player_id": "p", "position": "WR", "prop_type": "Receptions",
                 "line": 3.5, "team": "KC", "opponent": "BUF", "season": 2026, "week": 15}]
        missing = os.path.join(self.tmp, "missing-default.db")
        with mock.patch("config.NFL_DATABASE_PATH", missing), \
                mock.patch.object(NFLPropFeatureEngine, "fit_from_db", fit):
            preds = retrain.predict_prop_sample(NFLPropPredictor(bundles={}), rows, db_path)
        self.assertEqual(used, [db_path])
        self.assertEqual(len(preds), 1)
        self.assertFalse(os.path.exists(missing))

    def test_promote_path(self):
        before_protected = self.protected_hashes()
        report, code = self.run_it()
        self.assertEqual(code, 0)
        self.assertEqual(report["kinds"]["team"]["decision"], "promoted")
        self.assertEqual(report["kinds"]["props"]["decision"], "promoted")
        # live files replaced
        self.assertTrue(self.live_bytes("nfl_signal_a.joblib").startswith(b"A-"))
        self.assertTrue(self.live_bytes("props/prop_models.joblib").startswith(b"challenger-props-"))
        # metadata stamped
        meta = json.loads(self.live_bytes("nfl_signal_a_metadata.json"))
        self.assertRegex(meta["model_version"], r"^team_\d{8}-\d{4}$")
        self.assertEqual(meta["trained_at"], "2026-12-01T00:00:00+00:00")
        self.assertIn("promoted_at", meta)
        pmeta = json.loads(self.live_bytes("props/prop_metadata.json"))
        self.assertRegex(pmeta["model_version"], r"^props_\d{8}-\d{4}$")
        self.assertEqual(pmeta["trained_at"], "2026-12-01T00:00:00+00:00")
        self.assertIn("promoted_at", pmeta)
        # archives with manifests holding champion hashes
        archives = self.archive_dirs()
        self.assertEqual(len(archives), 2)
        for aid in archives:
            manifest = json.load(open(os.path.join(retrain._archive_root(self.model_dir), aid, "manifest.json")))
            self.assertIn("files", manifest)
            self.assertNotIn("BACKTEST_REPORT.md", json.dumps(manifest["files"]))
        # history lines
        hist = [json.loads(l) for l in open(os.path.join(
            retrain._archive_root(self.model_dir), "retrain_history.jsonl"))]
        self.assertEqual({h["kind"] for h in hist}, {"team", "props"})
        self.assertTrue(all(h["decision"] == "promoted" for h in hist))
        # protected untouched, staging cleaned
        self.assertEqual(self.protected_hashes(), before_protected)
        self.assertFalse(os.path.exists(report["staging_dir"]))

    def test_reject_on_metric_regression(self):
        self.state["team_train"] = {"margin_rmse": 11.0}  # +10% > 2%
        report, code = self.run_it(kinds=("team",))
        self.assertEqual(code, 0)
        self.assertEqual(report["kinds"]["team"]["decision"], "rejected")
        self.assertEqual(self.live_bytes("nfl_signal_a.joblib"), b"champion-a")

    def test_reject_on_data_sanity(self):
        self.state["team_n"] = 50  # < champion 100
        report, _ = self.run_it(kinds=("team",))
        self.assertEqual(report["kinds"]["team"]["decision"], "rejected")
        self.assertTrue(any("trained on 50" in r for r in report["kinds"]["team"]["reasons"]))

    def test_reject_on_stability_and_force_overrides_stability_only(self):
        self.state["margin_shift"] = 10.0
        report, _ = self.run_it(kinds=("team",))
        self.assertEqual(report["kinds"]["team"]["decision"], "rejected")
        self.assertEqual(self.live_bytes("nfl_signal_a.joblib"), b"champion-a")
        # --force overrides stability
        report, _ = self.run_it(kinds=("team",), force=True)
        self.assertEqual(report["kinds"]["team"]["decision"], "promoted")
        self.assertTrue(report["kinds"]["team"]["force_applied"])

    def test_force_does_not_override_integrity(self):
        self.state["corrupt_team"] = True
        report, _ = self.run_it(kinds=("team",), force=True)
        self.assertEqual(report["kinds"]["team"]["decision"], "rejected")
        self.assertEqual(self.live_bytes("nfl_signal_a.joblib"), b"champion-a")

    def test_integrity_missing_artifact_leaves_live_untouched(self):
        self.state["omit_team_b"] = True
        report, code = self.run_it(kinds=("team",))
        self.assertEqual(code, 0)
        self.assertEqual(report["kinds"]["team"]["decision"], "rejected")
        self.assertEqual(self.live_bytes("nfl_signal_a.joblib"), b"champion-a")

    def test_dry_run_never_promotes(self):
        with redirect_stderr(io.StringIO()):
            report, code = self.run_it(dry_run=True)
        self.assertEqual(code, 0)
        self.assertEqual(report["kinds"]["team"]["decision"], "dry_run_would_promote")
        self.assertEqual(self.live_bytes("nfl_signal_a.joblib"), b"champion-a")
        self.assertEqual(self.archive_dirs(), [])
        hist_path = os.path.join(retrain._archive_root(self.model_dir), "retrain_history.jsonl")
        self.assertFalse(os.path.exists(hist_path))
        self.assertEqual(len(report.get("history_preview") or []), 2)
        # --record writes history even in dry-run
        with redirect_stderr(io.StringIO()):
            self.run_it(dry_run=True, record=True)
        self.assertTrue(os.path.exists(hist_path))

    def test_backtest_artifacts_never_modified(self):
        before = self.protected_hashes()
        self.run_it()
        self.assertEqual(self.protected_hashes(), before)

    def test_rollback_restores_and_is_undoable(self):
        self.run_it(kinds=("team",))
        self.assertTrue(self.live_bytes("nfl_signal_a.joblib").startswith(b"A-"))
        result = retrain.run_rollback(model_dir=self.model_dir)
        self.assertEqual(self.live_bytes("nfl_signal_a.joblib"), b"champion-a")
        # undo the rollback via its pre-rollback archive
        retrain.run_rollback(model_dir=self.model_dir,
                             archive_id=result["pre_rollback_archive_id"])
        self.assertTrue(self.live_bytes("nfl_signal_a.joblib").startswith(b"A-"))

    def test_list_archives(self):
        self.run_it(kinds=("team",))
        archives = retrain.list_archives(self.model_dir)
        self.assertEqual(len(archives), 1)
        self.assertEqual(archives[0]["kind"], "team")
        self.assertIn("timestamp", archives[0])

    def test_archive_pruning_keeps_8(self):
        for _ in range(9):
            report, code = self.run_it(kinds=("team",))
            self.assertEqual(code, 0)
            self.assertEqual(report["kinds"]["team"]["decision"], "promoted")
        self.assertEqual(len(self.archive_dirs()), 8)

    def test_lock_prevents_concurrent_run(self):
        lock_path = retrain._lock_path(self.model_dir)
        os.makedirs(os.path.dirname(lock_path), exist_ok=True)
        with open(lock_path, "a+") as handle:
            fcntl.flock(handle.fileno(), fcntl.LOCK_EX)
            code = retrain.main(["--model-dir", self.model_dir, "--db-path", self.db_path,
                                 "--kinds", "team"])
            self.assertEqual(code, 1)
        self.assertEqual(self.live_bytes("nfl_signal_a.joblib"), b"champion-a")

    def test_kinds_decided_independently(self):
        self.state["prop_rmse"] = 20.0  # props regress, team fine
        report, _ = self.run_it()
        self.assertEqual(report["kinds"]["team"]["decision"], "promoted")
        self.assertEqual(report["kinds"]["props"]["decision"], "rejected")
        self.assertTrue(self.live_bytes("nfl_signal_a.joblib").startswith(b"A-"))
        self.assertEqual(self.live_bytes("props/prop_models.joblib"), b"champion-props")

    def test_cli_json_and_exit_codes(self):
        orig_train = self._fake_team_train

        def noisy_train(db_path, staging_dir):
            print("TRAINER PROGRESS NOISE")
            return orig_train(db_path, staging_dir)

        with mock.patch.object(retrain, "train_team_challenger", noisy_train):
            out = io.StringIO()
            with redirect_stdout(out), redirect_stderr(io.StringIO()):
                code = retrain.main(["--model-dir", self.model_dir, "--db-path", self.db_path,
                                     "--kinds", "team", "--json"])
        self.assertEqual(code, 0)
        payload = json.loads(out.getvalue())  # must be valid JSON despite trainer prints
        self.assertIn("kinds", payload)

    # -- reviewer items -------------------------------------------------
    def test_team_sample_earliest_unplayed_week(self):
        db = os.path.join(self.tmp, "multi.db")
        con = sqlite3.connect(db)
        con.execute("CREATE TABLE nfl_games (season INT, week INT, home_team TEXT, "
                    "away_team TEXT, gameday TEXT, home_score REAL, away_score REAL)")
        for wk in (18, 16, 14, 15):
            con.execute("INSERT INTO nfl_games VALUES (2026,?, 'KC','BUF',?,NULL,NULL)",
                        (wk, f"2026-12-{10 + wk}"))
        con.commit(); con.close()
        games = retrain.team_sample_games(db, today="2026-12-11")
        self.assertTrue(games)
        self.assertEqual({g["week"] for g in games}, {14})

    def test_team_sample_no_unplayed_fallback_recent_completed(self):
        db = os.path.join(self.tmp, "done.db")
        con = sqlite3.connect(db)
        con.execute("CREATE TABLE nfl_games (season INT, week INT, home_team TEXT, "
                    "away_team TEXT, gameday TEXT, home_score REAL, away_score REAL)")
        con.executemany("INSERT INTO nfl_games VALUES (?,?,?,?,?,10,7)",
                        [(2026, 17, "KC", "BUF", "2026-12-27"),
                         (2026, 18, "PHI", "DAL", "2027-01-03"),
                         (2025, 18, "A", "B", "2026-01-01")])
        con.commit(); con.close()
        games = retrain.team_sample_games(db, today="2027-02-01")
        self.assertEqual({g["week"] for g in games}, {18})
        self.assertEqual({g["season"] for g in games}, {2026})

    def test_prop_sample_latest_snapshot_deterministic(self):
        db = os.path.join(self.tmp, "props.db")
        con = sqlite3.connect(db)
        con.execute("CREATE TABLE nfl_prop_snapshots (season INT, week INT, prop_type TEXT, "
                    "is_alternate INT, game_id TEXT, player_id TEXT, line REAL, snapshot_time TEXT)")
        con.executemany("INSERT INTO nfl_prop_snapshots VALUES (2026,15,'Passing Yards',0,?,?,250,'2026-12-10T00:00:00')",
                        [("g2", "p2"), ("g1", "p1")])
        con.executemany("INSERT INTO nfl_prop_snapshots VALUES (2026,15,'Passing Yards',0,?,?,250,'2026-12-11T00:00:00')",
                        [("g9", "p9"), ("g8", "p8")])
        con.commit(); con.close()
        rows = retrain.prop_sample_rows(db)
        self.assertEqual([r["game_id"] for r in rows], ["g8", "g9"])

    def test_quality_missing_metric_fails(self):
        self.state["team_train"] = {"margin_rmse": None}
        report, _ = self.run_it(kinds=("team",))
        self.assertEqual(report["kinds"]["team"]["decision"], "rejected")
        self.assertTrue(any("margin_rmse" in r and "missing" in r
                            for r in report["kinds"]["team"]["reasons"]))

    def test_quality_champion_no_metrics_passes_by_default_stated(self):
        _write(os.path.join(self.model_dir, "nfl_signal_a_metadata.json"), json.dumps({"metrics": {}}))
        _write(os.path.join(self.model_dir, "nfl_signal_b_metadata.json"), json.dumps({"metrics": {}}))
        ok, details, reasons, _c, _h = retrain._check_quality("team", self.model_dir, self.model_dir)
        self.assertTrue(ok)
        self.assertTrue(any("passed by default" in r for r in reasons))

    def test_prop_type_absent_fails_quality(self):
        self.state["omit_prop_type"] = True
        report, _ = self.run_it(kinds=("props",))
        self.assertEqual(report["kinds"]["props"]["decision"], "rejected")
        self.assertTrue(any("Anytime TD" in r for r in report["kinds"]["props"]["reasons"]))

    def test_props_stability_relative_limit(self):
        self.assertEqual(retrain.STABILITY_MARGIN_MAX, 1.0)
        self.assertEqual(retrain.STABILITY_WIN_PROB_MAX, 0.03)
        self.state["prop_shift"] = 20.0  # 20% of champion mean 100
        report, _ = self.run_it(kinds=("props",))
        self.assertEqual(report["kinds"]["props"]["decision"], "rejected")
        self.assertTrue(any("stability" in r for r in report["kinds"]["props"]["reasons"]))
        report, _ = self.run_it(kinds=("props",), force=True)
        self.assertEqual(report["kinds"]["props"]["decision"], "promoted")

    def test_db_preflight_fresh_copy_no_sidecars(self):
        import shutil as _sh
        fresh_dir = os.path.join(self.tmp, "fresh")
        os.makedirs(fresh_dir)
        fresh_db = os.path.join(fresh_dir, "copy.db")
        _sh.copyfile(self.db_path, fresh_db)
        self.assertFalse(os.path.exists(fresh_db + "-wal"))
        retrain._preflight_db(fresh_db)  # must not raise
        report, code = self.run_it(db_path=fresh_db, kinds=("team",))
        self.assertEqual(code, 0)
        self.assertEqual(report["kinds"]["team"]["decision"], "promoted")

    def test_rollback_allowed_while_marker_present(self):
        report, _ = self.run_it(kinds=("team",))
        self.assertEqual(report["kinds"]["team"]["decision"], "promoted")
        _write(retrain._marker_path(self.model_dir),
               json.dumps({"kind": "team", "archive_id": "XYZ_team", "timestamp": "2026-12-11"}))
        with self.assertRaises(RuntimeError):
            self.run_it(kinds=("team",))
        retrain.run_rollback(model_dir=self.model_dir)  # recovery path works
        self.assertFalse(os.path.exists(retrain._marker_path(self.model_dir)))

    def test_failed_promotion_copy_restores_champion(self):
        self._make_champion() if hasattr(self, "_make_champion") else None
        live = os.path.join(self.model_dir, "nfl_signal_a.joblib")
        before = open(live, "rb").read() if os.path.exists(live) else None
        real_copy = retrain._atomic_copy
        calls = {"n": 0}
        def flaky(src, dst):
            into_live = os.path.dirname(os.path.abspath(dst)) == os.path.abspath(self.model_dir) \
                and "staging" in os.path.abspath(src)
            if into_live:
                calls["n"] += 1
                if calls["n"] == 2:
                    raise OSError("disk full")
            return real_copy(src, dst)
        retrain._atomic_copy = flaky
        try:
            report, code = self.run_it(kinds=("team",))
        except Exception:
            report, code = None, 1
        finally:
            retrain._atomic_copy = real_copy
        self.assertEqual(calls["n"], 2)  # the failure was actually hit
        self.assertFalse(os.path.exists(retrain._marker_path(self.model_dir)))
        self.assertIsNotNone(before)
        with open(live, "rb") as fh:
            self.assertEqual(fh.read(), before)

    def test_prop_sample_spreads_across_games_per_type(self):
        rows = [{"prop_type": t, "game_id": f"g{g}", "player_id": f"{t}{g}{k}"}
                for t in ("A", "B") for g in range(5) for k in range(10)]
        out = retrain._spread_per_type(rows, 12)
        a = [r for r in out if r["prop_type"] == "A"]
        self.assertEqual(len(a), 12)
        self.assertEqual(len({r["game_id"] for r in a}), 5)

    def test_metadata_written_world_readable(self):
        path = os.path.join(self.tmp, "m.json")
        retrain._write_json(path, {"a": 1})
        self.assertEqual(os.stat(path).st_mode & 0o777, 0o644)

    def test_marker_blocks_run_and_clear_marker(self):
        _write(retrain._marker_path(self.model_dir),
               json.dumps({"kind": "team", "archive_id": "XYZ_team", "timestamp": "2026-12-11"}))
        with self.assertRaises(RuntimeError):
            self.run_it(kinds=("team",))
        code = retrain.main(["--model-dir", self.model_dir, "--clear-marker"])
        self.assertEqual(code, 0)
        self.assertFalse(os.path.exists(retrain._marker_path(self.model_dir)))
        report, _ = self.run_it(kinds=("team",))
        self.assertEqual(report["kinds"]["team"]["decision"], "promoted")

    def test_rollback_rejects_corrupt_archive(self):
        self.run_it(kinds=("team",))
        aid = self.archive_dirs()[0]
        target = os.path.join(retrain._archive_root(self.model_dir), aid, "nfl_signal_a.joblib")
        _write(target, b"tampered")
        before = self.live_bytes("nfl_signal_a.joblib")
        with self.assertRaises(ValueError):
            retrain.run_rollback(model_dir=self.model_dir, archive_id=aid)
        self.assertEqual(self.live_bytes("nfl_signal_a.joblib"), before)

    def test_rollback_skips_invalid_latest_archive(self):
        self.run_it(kinds=("team",))
        bogus = os.path.join(retrain._archive_root(self.model_dir), "zzzz_team")
        os.makedirs(bogus, exist_ok=True)
        _write(os.path.join(bogus, "nfl_signal_a.joblib"), b"bogus")
        result = retrain.run_rollback(model_dir=self.model_dir)
        self.assertNotEqual(result["archive_id"], "zzzz_team")
        self.assertEqual(self.live_bytes("nfl_signal_a.joblib"), b"champion-a")

    def test_rollback_load_test_failure_restores_pre_rollback(self):
        self.run_it(kinds=("team",))
        promoted = self.live_bytes("nfl_signal_a.joblib")
        self.state["fail_load_on_live"] = True
        with self.assertRaises(RuntimeError):
            retrain.run_rollback(model_dir=self.model_dir)
        self.assertEqual(self.live_bytes("nfl_signal_a.joblib"), promoted)
        self.assertFalse(os.path.exists(retrain._marker_path(self.model_dir)))

    def test_stale_staging_swept(self):
        old = os.path.join(retrain._staging_root(self.model_dir), "20000101T000000_old")
        os.makedirs(old, exist_ok=True)
        old_ts = time.time() - 8 * 86400
        os.utime(old, (old_ts, old_ts))
        self.run_it(kinds=("team",))
        self.assertFalse(os.path.exists(old))

    def test_keyboard_interrupt_cleans_staging(self):
        self.state["raise_keyboard_interrupt"] = True
        with self.assertRaises(KeyboardInterrupt):
            self.run_it(kinds=("team",))
        root = retrain._staging_root(self.model_dir)
        leftovers = os.listdir(root) if os.path.isdir(root) else []
        self.assertEqual(leftovers, [])

    def test_prune_per_kind_and_pre_rollback_separate(self):
        # 4 pre-rollback archives beyond limit should prune to 4, team normal to 8
        self.run_it(kinds=("team",))
        root = retrain._archive_root(self.model_dir)
        for i in range(6):
            name = f"2026010{i}T000000_000000Z_team"
            adir = os.path.join(root, name)
            os.makedirs(adir, exist_ok=True)
            _write(os.path.join(adir, "manifest.json"),
                   json.dumps({"archive_id": name, "kind": "team",
                               "reason": "pre-rollback (restoring x)", "files": {}}))
        retrain._prune_archives(self.model_dir)
        pre = [d for d in self.archive_dirs()
               if "pre-rollback" in (json.load(open(os.path.join(root, d, "manifest.json"))).get("reason") or "")]
        self.assertEqual(len(pre), 4)


class TestClvModelVersion(RetrainBase):
    def _game(self):
        return {"game_id": "g1", "season": 2026, "week": 15,
                "home_team": "KC", "away_team": "BUF",
                "signal_a": {"pred_margin": 3.0, "pred_total": 44.0, "home_win_prob": 0.55},
                "signal_b": {"pred_margin": 1.0, "pred_total": 43.0, "home_win_prob": 0.52}}

    def test_records_loaded_model_version_from_metadata(self):
        _write(os.path.join(self.model_dir, "nfl_signal_a_metadata.json"),
               json.dumps({"model_version": "team_20261211"}))
        row = clv_tracker._prediction_from_game(self._game(), 2026, 15, 0.5,
                                                model_dir=self.model_dir)
        self.assertEqual(row["model_version"], "team_20261211")

    def test_records_game_payload_model_version(self):
        game = self._game()
        game["model_version"] = "team_20261218"
        row = clv_tracker._prediction_from_game(game, 2026, 15, 0.5,
                                                model_dir=self.model_dir)
        self.assertEqual(row["model_version"], "team_20261218")

    def test_loaded_predictor_version_wins_over_disk(self):
        _write(os.path.join(self.model_dir, "nfl_signal_a_metadata.json"),
               json.dumps({"model_version": "team_disk_newer"}))
        row = clv_tracker._prediction_from_game(
            self._game(), 2026, 15, 0.5, model_dir=self.model_dir,
            loaded_model_version="team_at_load_time")
        self.assertEqual(row["model_version"], "team_at_load_time")

    def test_falls_back_to_phase1(self):
        empty = os.path.join(self.tmp, "empty_models")
        os.makedirs(empty, exist_ok=True)
        import config as app_config
        with mock.patch.object(app_config, "NFL_MODEL_DIR", empty):
            row = clv_tracker._prediction_from_game(self._game(), 2026, 15, 0.5,
                                                    model_dir=empty)
        self.assertEqual(row["model_version"], "phase1_dual_signal")


if __name__ == "__main__":
    unittest.main()
