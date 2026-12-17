"""Offline tests for immutable NFL reception pair capture (temp DBs only)."""
from __future__ import annotations

import json
import os
import sqlite3
import sys
import tempfile
import unittest

import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from model.nfl.prop_feature_store import NFL_PROP_FEATURES
from model.nfl.prop_predictor import price_prop_line
from model.nfl.reception_capture import save_pairs

DEFAULT_SPEC = {"distribution": "negbin", "mu": 4.2, "r": 3.0}
CAPTURED = "2026-12-14T12:00:00Z"


def _make_row(**changes):
    """Build one scored-row dict whose odds fields are production-consistent."""
    spec = changes.pop("spec", dict(DEFAULT_SPEC))
    line = changes.pop("line", 5.0)
    over_price = changes.pop("over_price", -115.0)
    under_price = changes.pop("under_price", -105.0)
    odds_estimated = changes.pop("odds_estimated", False)
    priced = price_prop_line(
        spec, line,
        over_price=over_price,
        under_price=under_price,
        odds_estimated=bool(odds_estimated),
    )
    row = {
        "game_id": "2026_14_NYJ_BUF",
        "player_id": "00-0036322",
        "player_name": "Test Receiver",
        "team": "NYJ",
        "opponent": "BUF",
        "season": 2026,
        "week": 14,
        "prop_type": "Receptions",
        "is_alternate": False,
        "over_only": False,
        "line": line,
        "over_price": over_price,
        "under_price": under_price,
        "odds_estimated": odds_estimated,
        "pricing_mode": priced["pricing_mode"],
        "p_over": priced["p_over"],
        "p_under": priced["p_under"],
        "p_push": priced["p_push"],
        "commence_time": "2026-12-14T18:00:00Z",
        "last_updated": "2026-12-14T11:59:00Z",
        "espn_event_id": "401",
        "bookmaker": "DraftKings",
        "best_over_book": "DraftKings",
        "best_under_book": "DraftKings",
        "reception_spec": spec,
        "prior_games": 8.0,
        "in_training_population": True,
        "elig_receiving": 1.0,
    }
    for name in NFL_PROP_FEATURES:
        row[name] = 1.0
    row["targets_ewma8"] = changes.pop("targets_ewma8", 7.0)
    row["prior_games"] = changes.pop("prior_games", 8.0)
    row.update(changes)
    return row


class ReceptionCaptureTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.db_path = os.path.join(tmp.name, "nfl.db")

    def _save(self, rows, captured_at=CAPTURED, source="espn"):
        frame = rows if isinstance(rows, pd.DataFrame) else pd.DataFrame(list(rows))
        return save_pairs(
            frame,
            db_path=self.db_path,
            captured_at=captured_at,
            model_version="props-v1",
            model_hash="deadbeef",
            source=source,
        )

    def _rows(self):
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        try:
            return [dict(row) for row in conn.execute(
                "SELECT * FROM nfl_reception_pairs ORDER BY id")]
        finally:
            conn.close()

    # -- push, shadow multiplier and baseline agreement -------------------
    def test_integer_line_push_and_shadow_multiplier(self):
        row = _make_row(line=5.0)
        self.assertEqual(self._save([row]), 1)
        saved = self._rows()[0]

        self.assertEqual(saved["experiment"], "receptions_v1")
        self.assertEqual(saved["real_quote"], 1)
        self.assertEqual(saved["pricing_mode"], "LIVE_BOOK_ODDS")
        self.assertEqual(saved["odds_estimated"], 0)
        self.assertEqual(saved["high_usage"], 1)
        self.assertEqual(saved["multiplier"], 1.5)
        self.assertAlmostEqual(saved["mu"], 4.2)
        self.assertAlmostEqual(saved["r"], 3.0)
        self.assertEqual(saved["model_version"], "props-v1")
        self.assertEqual(saved["model_hash"], "deadbeef")
        self.assertEqual(saved["provider_updated_at"], "2026-12-14T11:59:00Z")
        self.assertEqual(saved["espn_event_id"], "401")
        self.assertEqual(saved["eligible"], 1)
        self.assertAlmostEqual(saved["prior_games"], 8.0)

        # A whole-number line carries a real push mass in both forecasts.
        self.assertGreater(saved["base_push"], 0.0)
        self.assertGreater(saved["shadow_push"], 0.0)
        self.assertAlmostEqual(
            saved["base_over"] + saved["base_under"] + saved["base_push"], 1.0, places=9)
        self.assertAlmostEqual(
            saved["shadow_over"] + saved["shadow_under"] + saved["shadow_push"], 1.0, places=9)
        # 1.5x the finite negbin size concentrates outcomes around the same mu.
        self.assertGreater(saved["shadow_push"], saved["base_push"])
        self.assertLess(saved["shadow_over"], saved["base_over"])
        # Baseline is the production pricing output, not a reimplementation.
        self.assertAlmostEqual(saved["base_over"], row["p_over"], places=9)

    def test_low_usage_and_poisson_remain_unchanged(self):
        low = _make_row(player_id="p-low", targets_ewma8=5.9)
        poisson = _make_row(
            player_id="p-poisson", targets_ewma8=9.0,
            spec={"distribution": "negbin", "mu": 4.2, "r": None},
        )
        self.assertEqual(self._save([low, poisson]), 2)
        saved = {row["player_id"]: row for row in self._rows()}

        self.assertEqual(saved["p-low"]["high_usage"], 0)
        self.assertEqual(saved["p-low"]["multiplier"], 1.0)
        for key in ("over", "under", "push"):
            self.assertAlmostEqual(
                saved["p-low"]["shadow_" + key], saved["p-low"]["base_" + key], places=12)

        self.assertEqual(saved["p-poisson"]["high_usage"], 1)
        self.assertEqual(saved["p-poisson"]["multiplier"], 1.0)
        self.assertIsNone(saved["p-poisson"]["r"])
        for key in ("over", "under", "push"):
            self.assertAlmostEqual(
                saved["p-poisson"]["shadow_" + key],
                saved["p-poisson"]["base_" + key],
                places=12,
            )

    # -- quote provenance -------------------------------------------------
    def test_real_quote_requires_strict_provenance(self):
        rows = [
            _make_row(player_id="p-real"),
            _make_row(player_id="p-estimated", odds_estimated=True),
            _make_row(player_id="p-unknown", odds_estimated=None),
            _make_row(player_id="p-inferred", price_inferred=True),
            _make_row(
                player_id="p-split", bookmaker="A",
                best_over_book="A", best_under_book="B",
            ),
            _make_row(
                player_id="p-nobook", bookmaker=None,
                best_over_book=None, best_under_book=None,
            ),
            _make_row(player_id="p-onesided", under_price=None),
            _make_row(player_id="p-unpriced", over_price=None, under_price=None),
            _make_row(player_id="p-contradict", pricing_mode="FAIR_ODDS_ONLY"),
        ]
        self.assertEqual(self._save(rows), len(rows))
        saved = {row["player_id"]: row for row in self._rows()}

        self.assertEqual(saved["p-real"]["real_quote"], 1)
        self.assertEqual(saved["p-estimated"]["real_quote"], 0)
        self.assertEqual(saved["p-estimated"]["pricing_mode"], "ESTIMATED_MAIN_ODDS")
        self.assertEqual(saved["p-estimated"]["odds_estimated"], 1)
        self.assertEqual(saved["p-unknown"]["real_quote"], 0)
        self.assertIsNone(saved["p-unknown"]["odds_estimated"])
        self.assertEqual(saved["p-inferred"]["real_quote"], 0)
        self.assertEqual(saved["p-inferred"]["price_inferred"], 1)
        self.assertEqual(saved["p-split"]["real_quote"], 0)
        self.assertEqual(saved["p-nobook"]["real_quote"], 0)
        self.assertIsNone(saved["p-nobook"]["bookmaker"])
        self.assertEqual(saved["p-onesided"]["real_quote"], 0)
        self.assertIsNone(saved["p-onesided"]["under_price"])
        self.assertEqual(saved["p-unpriced"]["real_quote"], 0)
        self.assertEqual(saved["p-unpriced"]["pricing_mode"], "FAIR_ODDS_ONLY")
        self.assertEqual(saved["p-contradict"]["real_quote"], 0)
        self.assertEqual(saved["p-contradict"]["pricing_mode"], "FAIR_ODDS_ONLY")

        # Unknown/estimated quotes are preserved for accuracy work.
        self.assertEqual(len(saved), len(rows))

    def test_rejects_baseline_that_disagrees_with_scored(self):
        row = _make_row(p_over=0.999)
        self.assertEqual(self._save([row]), 0)
        self.assertEqual(self._rows(), [])

    # -- idempotency and immutability -------------------------------------
    def test_same_snapshot_is_idempotent_and_immutable(self):
        row = _make_row()
        self.assertEqual(self._save([row]), 1)
        self.assertEqual(self._save([row]), 0)
        self.assertEqual(len(self._rows()), 1)

        # Re-running with changed model inputs cannot rewrite the snapshot.
        changed = _make_row(targets_ewma8=5.0)
        self.assertEqual(self._save([changed]), 0)
        saved = self._rows()[0]
        self.assertAlmostEqual(saved["targets_ewma8"], 7.0)
        self.assertEqual(saved["high_usage"], 1)
        self.assertEqual(saved["multiplier"], 1.5)

        # Every component of the quote-snapshot key creates a new row.
        self.assertEqual(self._save([_make_row(bookmaker="FanDuel")]), 1)
        self.assertEqual(
            self._save([_make_row()], captured_at="2026-12-14T12:00:01Z"), 1)
        self.assertEqual(self._save([_make_row()], source="manual"), 1)
        self.assertEqual(len(self._rows()), 4)

    def test_empty_input_still_creates_table(self):
        self.assertEqual(self._save(pd.DataFrame()), 0)
        conn = sqlite3.connect(self.db_path)
        try:
            exists = conn.execute(
                "SELECT 1 FROM sqlite_master WHERE type='table' "
                "AND name='nfl_reception_pairs'"
            ).fetchone()
        finally:
            conn.close()
        self.assertIsNotNone(exists)

    # -- pregame cutoff and late filtering --------------------------------
    def test_cutoff_and_late_rows_are_dropped(self):
        rows = [
            _make_row(player_id="p-equal", commence_time="2026-12-14T12:00:00Z"),
            _make_row(player_id="p-late", commence_time="2026-12-14T11:00:00Z"),
            _make_row(player_id="p-badtime", commence_time="not-a-time"),
            _make_row(player_id="p-naive", commence_time="2026-12-14T19:00:00"),
            _make_row(player_id="p-offset", commence_time="2026-12-14T19:00:00-05:00"),
        ]
        self.assertEqual(self._save(rows), 2)
        saved = {row["player_id"]: row for row in self._rows()}
        self.assertEqual(set(saved), {"p-naive", "p-offset"})
        self.assertEqual(saved["p-naive"]["captured_at"], "2026-12-14T12:00:00+00:00")
        self.assertEqual(saved["p-naive"]["commence_time"], "2026-12-14T19:00:00+00:00")
        self.assertEqual(saved["p-offset"]["commence_time"], "2026-12-15T00:00:00+00:00")

        # An offset captured_at is normalized to UTC before comparison.
        self.assertEqual(
            self._save(
                [_make_row(player_id="p-captured-offset")],
                captured_at="2026-12-14T07:00:00-05:00",
            ),
            1,
        )
        rows = self._rows()
        self.assertEqual(
            [row for row in rows if row["player_id"] == "p-captured-offset"][0]["captured_at"],
            "2026-12-14T12:00:00+00:00",
        )

    # -- scope: main-only, canonical ids, valid distributions -------------
    def test_non_main_and_invalid_rows_are_dropped(self):
        rows = [
            _make_row(player_id="p-valid"),
            _make_row(player_id="p-alt", is_alternate=True),
            _make_row(player_id="p-overonly", over_only=True),
            _make_row(player_id="p-wrongprop", prop_type="Receiving Yards"),
            _make_row(player_id="p-stubgame", game_id="espn_nfl_401"),
            _make_row(player_id=None),
            _make_row(player_id="p-nospec", spec=None),
            _make_row(
                player_id="p-wrongdist",
                spec={"distribution": "student_t_pos", "mu": 4.0, "sigma": 2.0, "df": 8.0},
            ),
            _make_row(player_id="p-mu0", spec={"distribution": "negbin", "mu": 0.0, "r": 3.0}),
            _make_row(player_id="p-muinf", spec={"distribution": "negbin", "mu": float("inf"), "r": 3.0}),
            _make_row(player_id="p-r0", spec={"distribution": "negbin", "mu": 4.2, "r": 0.0}),
            _make_row(player_id="p-rinf", spec={"distribution": "negbin", "mu": 4.2, "r": float("inf")}),
            _make_row(player_id="p-rneg", spec={"distribution": "negbin", "mu": 4.2, "r": "-2"}),
            _make_row(player_id="p-noline", line=None),
            _make_row(player_id="p-negline", line=-1.0),
        ]
        self.assertEqual(self._save(rows), 1)
        self.assertEqual([row["player_id"] for row in self._rows()], ["p-valid"])

    # -- feature audit and training eligibility ---------------------------
    def test_feature_audit_and_eligibility(self):
        rows = [
            _make_row(player_id="p-eligible"),
            _make_row(player_id="p-notpop", in_training_population=False),
            _make_row(player_id="p-noprior", prior_games=0.0),
            _make_row(player_id="p-notelig", elig_receiving=0.0),
        ]
        self.assertEqual(self._save(rows), 4)
        saved = {row["player_id"]: row for row in self._rows()}

        self.assertEqual(saved["p-eligible"]["eligible"], 1)
        self.assertEqual(saved["p-notpop"]["eligible"], 0)
        self.assertEqual(saved["p-noprior"]["eligible"], 0)
        self.assertEqual(saved["p-notelig"]["eligible"], 0)

        payload = json.loads(saved["p-eligible"]["features_json"])
        self.assertLessEqual(set(payload), set(NFL_PROP_FEATURES))
        self.assertNotIn("elig_receiving", payload)
        self.assertTrue(all(value is None or isinstance(value, (int, float))
                            for value in payload.values()))
        self.assertFalse(any(isinstance(value, float) and value != value
                             for value in payload.values()))
        self.assertEqual(len(saved["p-eligible"]["feature_hash"]), 32)
        self.assertEqual(
            saved["p-eligible"]["feature_hash"],
            saved["p-notpop"]["feature_hash"],
        )

        # The audit hash tracks the model inputs.
        self.assertEqual(self._save(
            [_make_row(player_id="p-newhash")],
            captured_at="2026-12-14T12:00:01Z",
        ), 1)
        newer = [row for row in self._rows() if row["player_id"] == "p-newhash"][0]
        changed = _make_row(player_id="p-newhash2", targets_ewma8=6.5)
        self.assertEqual(self._save([changed], captured_at="2026-12-14T12:00:02Z"), 1)
        changed_row = [row for row in self._rows() if row["player_id"] == "p-newhash2"][0]
        self.assertNotEqual(newer["feature_hash"], changed_row["feature_hash"])


if __name__ == "__main__":
    unittest.main()
