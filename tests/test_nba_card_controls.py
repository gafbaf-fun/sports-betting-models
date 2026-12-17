"""Check the NBA scheduled CLI uses the same controls as the dashboard."""
import io
import unittest
from contextlib import redirect_stdout
from unittest.mock import patch

from dashboard.prefs import normalize_prefs
from model import daily_card


class ScheduledCardControls(unittest.TestCase):
    def test_dashboard_controls_and_archive(self):
        for enabled in (False, True):
            with self.subTest(enabled=enabled):
                prefs = normalize_prefs(dict(parlay_enabled=enabled, parlay_stake=3,
                                             max_props=0, max_teams=2))
                scored = {"candidates": [{"id": "example"}]}
                card = {"picks": []}
                with patch("dashboard.prefs.load_prefs", return_value=prefs), \
                     patch.object(daily_card, "score_slate", return_value=scored), \
                     patch.object(daily_card, "assemble_card", return_value=card) as build, \
                     patch.object(daily_card, "save_card"), \
                     patch.object(daily_card, "save_scored_slate"), \
                     patch("model.nba_opportunities.archive_slate") as archive, \
                     redirect_stdout(io.StringIO()):
                    rc = daily_card.main(["--save", "--dashboard-controls", "--json",
                                          "--whole-dollars", "--account-balance", "100"])
                self.assertEqual(rc, 0)
                archive.assert_called_once_with(scored, card, official=False)
                args = build.call_args.kwargs
                self.assertEqual(args["parlay_stake"], 3 if enabled else 0)
                self.assertEqual((args["max_props"], args["max_teams"]), (0, 2))

    def test_grade_opportunities_independent_of_ledger(self):
        with patch("model.nba_opportunities.settle_opportunities", return_value={"errors": 0}) as grade, \
             patch.object(daily_card, "settle_pending_bets") as settle, \
             patch.object(daily_card, "build_daily_card") as build, \
             redirect_stdout(io.StringIO()):
            self.assertEqual(daily_card.main(["--settle-opportunities", "--no-card"]), 0)
        grade.assert_called_once_with()
        settle.assert_not_called()
        build.assert_not_called()

    def test_archive_failure_preserves_card_and_returns_error(self):
        from contextlib import redirect_stderr
        with patch.object(daily_card, "score_slate", return_value={"candidates": []}), \
             patch.object(daily_card, "assemble_card", return_value={"picks": []}), \
             patch.object(daily_card, "save_card") as save, \
             patch.object(daily_card, "save_scored_slate") as save_slate, \
             patch("model.nba_opportunities.archive_slate", side_effect=OSError("locked")) as archive, \
             redirect_stdout(io.StringIO()) as output, redirect_stderr(io.StringIO()) as warnings:
            rc = daily_card.main(["--save", "--official", "--account-balance", "100", "--json"])
        self.assertEqual(rc, 1)
        save.assert_called_once()
        save_slate.assert_called_once()
        self.assertTrue(archive.call_args.kwargs["official"])
        self.assertIn("locked", warnings.getvalue())
        self.assertIn('"picks": []', output.getvalue())

    def test_grading_errors_return_nonzero(self):
        with patch("model.nba_opportunities.settle_opportunities", return_value={"errors": 1}), \
             redirect_stdout(io.StringIO()):
            self.assertEqual(daily_card.main(["--settle-opportunities", "--no-card"]), 1)

    def test_grading_failure_still_builds_card(self):
        from contextlib import redirect_stderr
        with patch("model.nba_opportunities.settle_opportunities", side_effect=OSError("locked")), \
             patch.object(daily_card, "build_daily_card", return_value={}) as build, \
             redirect_stdout(io.StringIO()), redirect_stderr(io.StringIO()) as warnings:
            rc = daily_card.main(["--settle-opportunities", "--account-balance", "100", "--json"])
        self.assertEqual(rc, 1)
        build.assert_called_once()
        self.assertIn("locked", warnings.getvalue())

    def test_legacy_stake_does_not_opt_in(self):
        old = normalize_prefs({"parlay_stake": 1})
        self.assertFalse(old["parlay_enabled"])
        self.assertEqual(old["max_props"], 1)
        self.assertEqual(old["max_teams"], 8)

class ArchiveFilters(unittest.TestCase):
    def test_selected_scope_ignores_alternatives_and_repeated_prices(self):
        from model.nba_opportunities import archive_slate, calibration_report
        from tempfile import TemporaryDirectory
        from pathlib import Path

        with TemporaryDirectory() as tmp:
            db = str(Path(tmp) / "history.db")
            pick = {"id": "A", "game_id": "g1", "selection": "A over 1.5",
                    "bet_type": "player_prop", "prop_type": "Assists", "pick_type": "over",
                    "odds": 110, "model_prob": .55, "ev": .155}
            alternative = dict(pick, id="B", selection="B over 1.5", prop_type="Points")
            slate = dict(slate_date="2026-12-01", generated_at="2026-12-01T16:00:00Z",
                         candidates=[pick, alternative])
            card = {"picks": [pick], "diversified_picks": [alternative]}
            archive_slate(slate, card, db)
            archive_slate(dict(slate, generated_at="2026-12-01T15:00:00Z",
                               candidates=[dict(pick, model_prob=.60)]), card, db)
            summary = calibration_report(db, scope="picked")[0]
            self.assertEqual(summary["count"], 1)
            self.assertAlmostEqual(summary["avg_model_prob"], .55)
            self.assertEqual(calibration_report(db, market="Points", scope="picked")[0]["count"], 0)
            self.assertEqual(calibration_report(db, market="Points", scope="positive")[0]["count"], 1)

    def test_official_price_is_immutable_across_dashboard_refreshes(self):
        from model.nba_opportunities import archive_slate, calibration_report
        from tempfile import TemporaryDirectory
        from pathlib import Path
        import sqlite3
        with TemporaryDirectory() as tmp:
            db = str(Path(tmp) / "history.db")
            pick = dict(id="original", game_id="G", bet_type="moneyline",
                        team="NYK", selection="NYK ML", pick_type="win",
                        odds=115, model_prob=.53, ev=.1395)
            slate = dict(slate_date="2026-12-01", generated_at="2026-12-01T20:00:00Z",
                         candidates=[pick])
            archive_slate(slate, {"picks": [pick]}, db, official=True)
            archive_slate(slate, {"picks": []}, db)
            self.assertEqual(calibration_report(db, scope="picked")[0]["count"], 1)
            later = dict(slate, generated_at="2026-12-01T21:00:00Z",
                         candidates=[dict(pick, odds=100, ev=.06)])
            archive_slate(later, {"picks": []}, db)
            with sqlite3.connect(db) as conn:
                rows = conn.execute("SELECT odds FROM nba_opportunities WHERE card_official=1").fetchall()
            self.assertEqual(rows, [(115,)])
            official = calibration_report(db, scope="official")[0]
            self.assertEqual(official["count"], 1)
            self.assertAlmostEqual(official["avg_ev"], .1395)
            self.assertAlmostEqual(calibration_report(db, scope="positive")[0]["avg_ev"], .06)
            archive_slate(dict(later, generated_at="2026-12-01T22:00:00Z",
                               candidates=[dict(pick, ev=-.10)]), None, db)
            self.assertEqual(calibration_report(db, scope="positive")[0]["count"], 0)
            self.assertEqual(calibration_report(db, scope="official")[0]["count"], 1)
            archive_slate(later, {"picks": []}, db, official=True)
            self.assertEqual(calibration_report(db, scope="official")[0]["count"], 1)
            with sqlite3.connect(db) as conn:
                rows = conn.execute("SELECT odds FROM nba_opportunities WHERE card_official=1").fetchall()
            self.assertEqual(rows, [(115,)])

    def test_comparison_uses_identical_rows_for_market_and_estimate(self):
        from model.nba_opportunities import _metric_row
        rows = [
            dict(actual_result="WIN", raw_model_prob=.75, model_prob=.625,
                 novig_market_prob=.50, profit_loss=1),
            dict(actual_result="LOSS", raw_model_prob=.65, model_prob=.65,
                 novig_market_prob=None, profit_loss=-1),
        ]
        report = _metric_row("market", "Points", rows)
        self.assertEqual(report["comparison_count"], 1)
        self.assertEqual(report["graded_count"], 2)
        self.assertEqual(report["raw_brier"], .25 ** 2)
        self.assertEqual(report["market_brier"], .50 ** 2)
        self.assertEqual(report["brier"], .375 ** 2)
        self.assertEqual(report["actual_win_rate"], 1)
        self.assertEqual(report["flat_stake_roi"], 0)

    def test_dashboard_official_and_excluded_views(self):
        from tempfile import TemporaryDirectory
        from pathlib import Path
        from model.nba_opportunities import archive_slate
        from streamlit.testing.v1 import AppTest
        with TemporaryDirectory() as tmp:
            db = str(Path(tmp) / "history.db")
            candidate = dict(id="alpha", game_id="game", bet_type="player_prop",
                             prop_type="Rebounds", selection="A Over 6.5 Rebounds",
                             odds=-110, model_prob=.59, raw_model_prob=.68,
                             novig_market_prob=.50, ev=.126)
            reject = dict(candidate, id="beta", selection="B Under 2.5 Assists",
                          prop_type="Assists", exclude_from_auto=True)
            archive_slate(dict(slate_date="2026-12-12", candidates=[candidate, reject]),
                          {"picks": [candidate]}, db, official=True)
            with patch("model.nba_opportunities.DATABASE_PATH", db):
                at = AppTest.from_string("from dashboard.nba_card import show_calibration\nshow_calibration()").run()
                self.assertEqual(list(at.exception), [])
                self.assertEqual(at.selectbox[0].value, "official")
                self.assertEqual(at.dataframe[0].value["Market"].tolist(), ["Rebounds"])
                at.selectbox[0].set_value("excluded").run()
                self.assertEqual(list(at.exception), [])
                self.assertEqual(at.dataframe[0].value["Market"].tolist(), ["Assists"])
