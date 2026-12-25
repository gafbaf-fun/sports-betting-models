"""Unit tests for the NFL odds snapshot and CLV tracker. Temp DBs only."""
from __future__ import annotations

import io
import json
import os
import sys
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from datetime import datetime, timezone
from unittest.mock import patch

import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from model.nfl.clv_tracker import (
    capture_nfl_odds_snapshot,
    compute_clv_report,
    compute_line_movement,
    filter_pregame_odds_df,
    main,
    render_clv_report_markdown,
)
from model.nfl.database import load_odds_snapshots, load_predictions, save_prediction, upsert_games
from model.nfl.key_numbers import devig_two_way


NOW = datetime(2026, 12, 10, 18, 0, tzinfo=timezone.utc)
FUTURE = "2026-12-15T01:15:00Z"
PAST = "2026-12-10T17:00:00Z"
GAME = "2026_14_NYJ_BUF"


def _odds_row(game_id, market, status="STATUS_SCHEDULED", commence=FUTURE, **extra):
    row = {
        "game_id": game_id,
        "espn_event_id": "401",
        "season": 2026,
        "week": 14,
        "commence_time": commence,
        "home_team": extra.pop("home_team", "BUF"),
        "away_team": extra.pop("away_team", "NYJ"),
        "bookmaker": extra.pop("bookmaker", "DraftKings"),
        "market_type": market,
        "home_price": -110,
        "away_price": -110,
        "spread_point": None,
        "total_point": None,
        "status": status,
    }
    row.update(extra)
    return row


def _frame(rows):
    return pd.DataFrame(rows)


class TestFilterPregameOdds(unittest.TestCase):
    def test_drops_live_final_halftime_and_kicked_off(self):
        frame = _frame([
            _odds_row(GAME, "spreads", status="STATUS_SCHEDULED", commence=FUTURE, spread_point=-3.0),
            _odds_row("LIVE", "spreads", status="STATUS_IN_PROGRESS", commence=FUTURE, spread_point=-3.0),
            _odds_row("FINAL", "spreads", status="STATUS_FINAL", commence=FUTURE, spread_point=-7.0),
            _odds_row("HALF", "spreads", status="STATUS_HALFTIME", commence=FUTURE, spread_point=-1.0),
            _odds_row("ENDQ", "h2h", status="STATUS_END_PERIOD", commence=FUTURE),
            _odds_row("KICKED", "totals", status="STATUS_SCHEDULED", commence=PAST, total_point=44.5),
            _odds_row("WORD", "spreads", status="Final", commence=FUTURE, spread_point=-2.5),
            _odds_row("OPEN", "h2h", status=None, commence=FUTURE),
        ])
        kept = filter_pregame_odds_df(frame, now=NOW)
        self.assertEqual(set(kept["game_id"]), {GAME, "OPEN"})
        self.assertEqual(len(kept), 2)
        scheduled = kept[kept["game_id"] == GAME].iloc[0]
        self.assertEqual(scheduled["status"], "STATUS_SCHEDULED")
        self.assertEqual(float(scheduled["spread_point"]), -3.0)

    def test_empty_frame_stays_empty(self):
        kept = filter_pregame_odds_df(_frame([]), now=NOW)
        self.assertTrue(kept.empty)
        self.assertTrue(filter_pregame_odds_df(None, now=NOW).empty)


class TestCaptureSnapshot(unittest.TestCase):
    def _db(self, tmp):
        return os.path.join(tmp, "nfl.db")

    def _pregame_frame(self):
        return _frame([
            _odds_row(GAME, "spreads", spread_point=-3.0, home_price=-110, away_price=-110),
            _odds_row(GAME, "totals", total_point=44.5, home_price=-105, away_price=-115),
            _odds_row(GAME, "h2h", home_price=-150, away_price=130),
            _odds_row("LIVE", "spreads", status="STATUS_IN_PROGRESS", spread_point=-6.0),
            _odds_row("KICKED", "h2h", status="STATUS_SCHEDULED", commence=PAST, home_price=-120, away_price=100),
        ])

    def _scored(self):
        return {
            "season": 2026,
            "week": 14,
            "games": [{
                "game_id": GAME,
                "season": 2026,
                "week": 14,
                "home_team": "BUF",
                "away_team": "NYJ",
                "signal_a": {"pred_margin": 6.5, "pred_total": 47.0, "home_win_prob": 0.64},
                "signal_b": {"pred_margin": 4.0, "pred_total": 45.0, "home_win_prob": 0.58},
            }],
        }

    def test_saves_odds_and_predictions(self):
        with tempfile.TemporaryDirectory() as tmp:
            db = self._db(tmp)
            with patch("model.nfl.clv_tracker.score_nfl_slate", return_value=self._scored()) as score, \
                 patch("model.nfl.clv_tracker.fetch_espn_nfl_odds") as fetch:
                summary = capture_nfl_odds_snapshot(
                    odds_df=self._pregame_frame(), db_path=db, now=NOW, with_predictions=True,
                )
            fetch.assert_not_called()
            score.assert_called_once()
            self.assertFalse(score.call_args.kwargs["save_snapshots"])
            self.assertEqual(score.call_args.kwargs["db_path"], db)
            self.assertEqual(summary["games_captured"], 1)
            self.assertEqual(summary["odds_rows_saved"], 3)
            self.assertEqual(summary["predictions_saved"], 1)
            self.assertEqual(summary["live_rows_skipped"], 2)
            self.assertEqual(summary["season"], 2026)
            self.assertEqual(summary["week"], 14)
            snaps = load_odds_snapshots(db_path=db)
            self.assertEqual(len(snaps), 3)
            self.assertEqual(set(snaps["game_id"]), {GAME})
            self.assertEqual(snaps["snapshot_time"].nunique(), 1)
            self.assertNotIn("LIVE", set(snaps["game_id"]))
            preds = load_predictions(db_path=db)
            self.assertEqual(len(preds), 1)
            pred = preds.iloc[0]
            self.assertEqual(pred["game_id"], GAME)
            self.assertAlmostEqual(pred["pred_margin"], 6.5)
            self.assertAlmostEqual(pred["pred_total"], 47.0)
            self.assertAlmostEqual(pred["signal_a_home_prob"], 0.64)
            self.assertAlmostEqual(pred["signal_b_home_prob"], 0.58)
            self.assertAlmostEqual(pred["consensus_home_prob"], 0.61)
            self.assertEqual(pred["model_version"], "phase1_dual_signal")

    def test_odds_saved_when_scoring_raises(self):
        with tempfile.TemporaryDirectory() as tmp:
            db = self._db(tmp)
            stderr = io.StringIO()
            with patch("model.nfl.clv_tracker.score_nfl_slate", side_effect=RuntimeError("model down")), \
                 redirect_stderr(stderr):
                summary = capture_nfl_odds_snapshot(
                    odds_df=self._pregame_frame(), db_path=db, now=NOW, with_predictions=True,
                )
            self.assertEqual(summary["odds_rows_saved"], 3)
            self.assertEqual(summary["predictions_saved"], 0)
            self.assertEqual(summary["games_captured"], 1)
            self.assertIn("model down", stderr.getvalue())
            self.assertEqual(len(load_odds_snapshots(db_path=db)), 3)
            self.assertTrue(load_predictions(db_path=db).empty)

    def test_fetch_defaults_do_not_persist_inside_the_fetcher(self):
        with tempfile.TemporaryDirectory() as tmp:
            db = self._db(tmp)
            fetched = _frame([_odds_row(GAME, "h2h", home_price=-150, away_price=130)])
            with patch("model.nfl.clv_tracker.fetch_espn_nfl_odds", return_value=(fetched, "ESPN Free")) as fetch, \
                 patch("model.nfl.clv_tracker.score_nfl_slate", return_value={"games": []}):
                summary = capture_nfl_odds_snapshot(
                    season=2026, week=14, season_type=2, db_path=db, now=NOW,
                )
            kwargs = fetch.call_args.kwargs
            self.assertFalse(kwargs["include_completed"])
            self.assertFalse(kwargs["save_snapshots"])
            self.assertEqual(kwargs["season"], 2026)
            self.assertEqual(kwargs["week"], 14)
            self.assertEqual(summary["odds_rows_saved"], 1)
            self.assertEqual(summary["predictions_saved"], 0)

    def test_no_predictions_skips_scoring(self):
        with tempfile.TemporaryDirectory() as tmp:
            db = self._db(tmp)
            with patch("model.nfl.clv_tracker.score_nfl_slate") as score:
                summary = capture_nfl_odds_snapshot(
                    odds_df=_frame([_odds_row(GAME, "h2h")]),
                    db_path=db, now=NOW, with_predictions=False,
                )
            score.assert_not_called()
            self.assertEqual(summary["predictions_saved"], 0)
            self.assertEqual(summary["odds_rows_saved"], 1)


class TestLineMovement(unittest.TestCase):
    def test_open_to_close_spread_total_and_moneyline(self):
        with tempfile.TemporaryDirectory() as tmp:
            db = os.path.join(tmp, "nfl.db")
            times = [
                "2026-12-08T14:00:00+00:00",
                "2026-12-10T18:00:00+00:00",
                "2026-12-14T17:00:00+00:00",
            ]
            spreads = [(-3.0, -110, -110), (-3.5, -112, -108), (-4.5, -115, -105)]
            totals = [(44.5, -110, -110), (45.0, -108, -112), (46.0, -105, -115)]
            moneylines = [(-150, 130), (-160, 140), (-170, 150)]
            rows = []
            for stamp, spread, total, money in zip(times, spreads, totals, moneylines):
                rows.append({
                    "game_id": GAME, "season": 2026, "week": 14, "snapshot_time": stamp,
                    "home_team": "BUF", "away_team": "NYJ", "bookmaker": "DraftKings",
                    "market_type": "spreads", "home_price": spread[1], "away_price": spread[2],
                    "spread_point": spread[0],
                })
                rows.append({
                    "game_id": GAME, "season": 2026, "week": 14, "snapshot_time": stamp,
                    "home_team": "BUF", "away_team": "NYJ", "bookmaker": "DraftKings",
                    "market_type": "totals", "home_price": total[1], "away_price": total[2],
                    "total_point": total[0],
                })
                rows.append({
                    "game_id": GAME, "season": 2026, "week": 14, "snapshot_time": stamp,
                    "home_team": "BUF", "away_team": "NYJ", "bookmaker": "DraftKings",
                    "market_type": "h2h", "home_price": money[0], "away_price": money[1],
                })
            rows.append({
                "game_id": GAME, "season": 2026, "week": 14, "snapshot_time": times[0],
                "home_team": "BUF", "away_team": "NYJ", "bookmaker": "FanDuel",
                "market_type": "spreads", "home_price": -110, "away_price": -110,
                "spread_point": -2.5,
            })
            from model.nfl.database import save_odds_snapshots
            save_odds_snapshots(rows, db_path=db)

            movement = compute_line_movement(season=2026, week=14, db_path=db)
            by_key = {(row["bookmaker"], row["market_type"]): row for row in movement}
            spread = by_key[("DraftKings", "spreads")]
            self.assertEqual(spread["n_snapshots"], 3)
            self.assertEqual(spread["open_time"], times[0])
            self.assertEqual(spread["close_time"], times[-1])
            self.assertAlmostEqual(spread["open_spread"], -3.0)
            self.assertAlmostEqual(spread["close_spread"], -4.5)
            self.assertAlmostEqual(spread["spread_move"], -1.5)
            self.assertAlmostEqual(spread["open_home_devig"], devig_two_way(-110, -110)[0])
            self.assertAlmostEqual(spread["close_home_devig"], devig_two_way(-115, -105)[0])

            total = by_key[("DraftKings", "totals")]
            self.assertAlmostEqual(total["open_total"], 44.5)
            self.assertAlmostEqual(total["close_total"], 46.0)
            self.assertAlmostEqual(total["total_move"], 1.5)
            self.assertAlmostEqual(total["open_over_devig"], devig_two_way(-110, -110)[0])
            self.assertAlmostEqual(total["close_over_devig"], devig_two_way(-105, -115)[0])

            money = by_key[("DraftKings", "h2h")]
            open_home = devig_two_way(-150, 130)[0]
            close_home = devig_two_way(-170, 150)[0]
            self.assertEqual(money["open_home_price"], -150)
            self.assertEqual(money["close_home_price"], -170)
            self.assertEqual(money["open_away_price"], 130)
            self.assertEqual(money["close_away_price"], 150)
            self.assertAlmostEqual(money["open_home_devig"], open_home)
            self.assertAlmostEqual(money["close_home_devig"], close_home)
            self.assertAlmostEqual(money["home_prob_move"], close_home - open_home)

            other = by_key[("FanDuel", "spreads")]
            self.assertEqual(other["n_snapshots"], 1)
            self.assertAlmostEqual(other["open_spread"], -2.5)
            self.assertAlmostEqual(other["spread_move"], 0.0)


def _snap(game_id, market, stamp, **extra):
    row = {
        "game_id": game_id,
        "season": 2026,
        "week": 14,
        "snapshot_time": stamp,
        "home_team": extra.pop("home", "BUF"),
        "away_team": extra.pop("away", "NYJ"),
        "bookmaker": "DraftKings",
        "market_type": market,
        "home_price": extra.pop("home_price", -110),
        "away_price": extra.pop("away_price", -110),
    }
    row.update(extra)
    return row


def _predict(game_id, **extra):
    row = {
        "game_id": game_id,
        "season": 2026,
        "week": 14,
        "home_team": "BUF",
        "away_team": "NYJ",
        "pred_margin": extra.pop("pred_margin", 0.0),
        "pred_total": extra.pop("pred_total", 44.0),
        "signal_a_home_prob": extra.pop("signal_a_home_prob", 0.5),
        "signal_b_home_prob": 0.5,
        "consensus_home_prob": 0.5,
        "model_version": "phase1_dual_signal",
    }
    row.update(extra)
    return row


class TestClvReport(unittest.TestCase):
    def test_sign_conventions_and_logged_bets(self):
        open_t = "2026-12-08T14:00:00+00:00"
        close_t = "2026-12-14T17:00:00+00:00"
        # Home prices chosen so de-vigged home prob is clearly away from 0.70 / 0.40.
        home_open_ml = (-150, 130)
        home_close_better = (-180, 155)
        home_close_worse = (-110, -110)
        away_open_ml = (-150, 130)
        away_close_better = (-120, 100)
        away_close_worse = (-200, 170)

        cases = [
            # game, market rows (open, close), prediction overrides, expected
            ("HOME_POS", "spreads",
             {"spread_point": -3.0}, {"spread_point": -4.5},
             {"pred_margin": 7.0}, {"lean": "home", "clv_points": 1.5}),
            ("HOME_NEG", "spreads",
             {"spread_point": -4.5}, {"spread_point": -3.0},
             {"pred_margin": 8.0}, {"lean": "home", "clv_points": -1.5}),
            ("AWAY_POS", "spreads",
             {"spread_point": -3.0}, {"spread_point": -1.5},
             {"pred_margin": 1.0}, {"lean": "away", "clv_points": 1.5}),
            ("AWAY_NEG", "spreads",
             {"spread_point": -1.5}, {"spread_point": -3.0},
             {"pred_margin": 0.0}, {"lean": "away", "clv_points": -1.5}),
            ("OVER_POS", "totals",
             {"total_point": 44.5}, {"total_point": 47.0},
             {"pred_total": 50.0}, {"lean": "over", "clv_points": 2.5}),
            ("OVER_NEG", "totals",
             {"total_point": 47.0}, {"total_point": 44.5},
             {"pred_total": 51.0}, {"lean": "over", "clv_points": -2.5}),
            ("UNDER_POS", "totals",
             {"total_point": 47.0}, {"total_point": 44.5},
             {"pred_total": 40.0}, {"lean": "under", "clv_points": 2.5}),
            ("UNDER_NEG", "totals",
             {"total_point": 44.5}, {"total_point": 47.0},
             {"pred_total": 41.0}, {"lean": "under", "clv_points": -2.5}),
            ("ML_HOME_POS", "h2h",
             {"home_price": home_open_ml[0], "away_price": home_open_ml[1]},
             {"home_price": home_close_better[0], "away_price": home_close_better[1]},
             {"signal_a_home_prob": 0.70}, {"lean": "home"}),
            ("ML_HOME_NEG", "h2h",
             {"home_price": home_open_ml[0], "away_price": home_open_ml[1]},
             {"home_price": home_close_worse[0], "away_price": home_close_worse[1]},
             {"signal_a_home_prob": 0.70}, {"lean": "home"}),
            ("ML_AWAY_POS", "h2h",
             {"home_price": away_open_ml[0], "away_price": away_open_ml[1]},
             {"home_price": away_close_better[0], "away_price": away_close_better[1]},
             {"signal_a_home_prob": 0.40}, {"lean": "away"}),
            ("ML_AWAY_NEG", "h2h",
             {"home_price": away_open_ml[0], "away_price": away_open_ml[1]},
             {"home_price": away_close_worse[0], "away_price": away_close_worse[1]},
             {"signal_a_home_prob": 0.40}, {"lean": "away"}),
        ]

        with tempfile.TemporaryDirectory() as tmp:
            db = os.path.join(tmp, "nfl.db")
            ledger = os.path.join(tmp, "ledger.json")
            from model.nfl.database import save_odds_snapshots
            snaps = []
            for game_id, market, open_extra, close_extra, _pred, _expected in cases:
                snaps.append(_snap(game_id, market, open_t, **open_extra))
                snaps.append(_snap(game_id, market, close_t, **close_extra))
            save_odds_snapshots(snaps, db_path=db)
            # Later prediction must lose to the earliest row.
            save_prediction(_predict("HOME_POS", pred_margin=7.0), db_path=db)
            save_prediction(_predict("HOME_POS", pred_margin=-20.0), db_path=db)
            for game_id, _market, _open, _close, pred, _expected in cases:
                if game_id == "HOME_POS":
                    continue
                save_prediction(_predict(game_id, **pred), db_path=db)

            ledger_payload = {
                "bets": [
                    {
                        "bet_id": "nfl-home",
                        "sport": "nfl",
                        "nfl_game_id": "HOME_POS",
                        "bet_type": "spread",
                        "side": "home",
                        "line": -3.0,
                        "selection": "BUF -3",
                    },
                    {
                        "bet_id": "nba-ignore",
                        "sport": "nba",
                        "nfl_game_id": "HOME_POS",
                        "bet_type": "spread",
                        "side": "home",
                        "line": -3.0,
                    },
                    {
                        "bet_id": "parlay",
                        "sport": "nfl",
                        "nfl_game_id": "HOME_POS",
                        "bet_type": "parlay",
                        "selection": "BUF -3 + other",
                    },
                    {
                        "bet_id": "other-game",
                        "sport": "nfl",
                        "nfl_game_id": "NOT_IN_SNAPSHOTS",
                        "bet_type": "spread",
                        "side": "home",
                        "line": -3.0,
                    },
                ]
            }
            with open(ledger, "w", encoding="utf-8") as handle:
                json.dump(ledger_payload, handle)

            report = compute_clv_report(season=2026, week=14, db_path=db, ledger_path=ledger)
            by_id = {}
            for market_rows in report["details"].values():
                for row in market_rows:
                    by_id[row["game_id"]] = row

            self.assertEqual(by_id["HOME_POS"]["lean"], "home")
            self.assertAlmostEqual(by_id["HOME_POS"]["clv_points"], 1.5)
            self.assertTrue(by_id["HOME_POS"]["beat_close"])
            self.assertAlmostEqual(by_id["HOME_NEG"]["clv_points"], -1.5)
            self.assertFalse(by_id["HOME_NEG"]["beat_close"])
            self.assertEqual(by_id["AWAY_POS"]["lean"], "away")
            self.assertAlmostEqual(by_id["AWAY_POS"]["clv_points"], 1.5)
            self.assertEqual(by_id["AWAY_NEG"]["lean"], "away")
            self.assertAlmostEqual(by_id["AWAY_NEG"]["clv_points"], -1.5)
            self.assertEqual(by_id["OVER_POS"]["lean"], "over")
            self.assertAlmostEqual(by_id["OVER_POS"]["clv_points"], 2.5)
            self.assertEqual(by_id["OVER_NEG"]["lean"], "over")
            self.assertAlmostEqual(by_id["OVER_NEG"]["clv_points"], -2.5)
            self.assertEqual(by_id["UNDER_POS"]["lean"], "under")
            self.assertAlmostEqual(by_id["UNDER_POS"]["clv_points"], 2.5)
            self.assertEqual(by_id["UNDER_NEG"]["lean"], "under")
            self.assertAlmostEqual(by_id["UNDER_NEG"]["clv_points"], -2.5)

            for game_id, positive in (
                ("ML_HOME_POS", True),
                ("ML_HOME_NEG", False),
                ("ML_AWAY_POS", True),
                ("ML_AWAY_NEG", False),
            ):
                self.assertEqual(by_id[game_id]["lean"], "home" if "HOME" in game_id else "away")
                self.assertGreater(by_id[game_id]["clv_prob"], 0 if positive else -1)
                if positive:
                    self.assertGreater(by_id[game_id]["clv_prob"], 0)
                    self.assertTrue(by_id[game_id]["beat_close"])
                else:
                    self.assertLess(by_id[game_id]["clv_prob"], 0)
                    self.assertFalse(by_id[game_id]["beat_close"])

            spread = report["markets"]["spread"]
            self.assertEqual(spread["games"], 4)
            self.assertAlmostEqual(spread["avg_clv_points"], 0.0)
            self.assertAlmostEqual(spread["beat_close_rate"], 0.5)
            self.assertEqual(spread["moved_games"], 4)
            self.assertIsNone(spread["avg_clv_prob"])
            total = report["markets"]["total"]
            self.assertEqual(total["games"], 4)
            self.assertAlmostEqual(total["avg_clv_points"], 0.0)
            self.assertAlmostEqual(total["beat_close_rate"], 0.5)
            money = report["markets"]["moneyline"]
            self.assertEqual(money["games"], 4)
            self.assertIsNone(money["avg_clv_points"])
            self.assertAlmostEqual(money["beat_close_rate"], 0.5)
            self.assertGreater(money["avg_clv_prob"], -1)
            self.assertIsNotNone(money["avg_clv_prob"])

            logged = report["logged_bets"]
            self.assertEqual(logged["matched"], 1)
            self.assertEqual(len(logged["rows"]), 1)
            self.assertEqual(logged["rows"][0]["bet_id"], "nfl-home")
            self.assertAlmostEqual(logged["rows"][0]["clv_points"], 1.5)
            self.assertTrue(logged["rows"][0]["beat_close"])
            self.assertEqual(logged["markets"]["spread"]["games"], 1)
            self.assertAlmostEqual(logged["markets"]["spread"]["avg_clv_points"], 1.5)
            self.assertAlmostEqual(logged["markets"]["spread"]["beat_close_rate"], 1.0)

            text = render_clv_report_markdown(report)
            self.assertIn("# NFL Odds & CLV — 2026 Week 14", text)
            self.assertIn("## Spread", text)
            self.assertIn("## Total", text)
            self.assertIn("## Moneyline", text)
            self.assertIn("## Logged NFL bets", text)
            self.assertIn("home", text)
            self.assertIn("+1.5", text)
            self.assertIn("BUF -3", text)
            self.assertIn("beat close", text)

    def test_final_game_closing_line_fallback(self):
        with tempfile.TemporaryDirectory() as tmp:
            db = os.path.join(tmp, "nfl.db")
            from model.nfl.database import save_odds_snapshots
            save_odds_snapshots([
                _snap("FINAL_GAME", "spreads", "2026-12-08T14:00:00+00:00", spread_point=-3.0),
                _snap("FINAL_GAME", "totals", "2026-12-08T14:00:00+00:00", total_point=44.0),
                _snap("FINAL_GAME", "h2h", "2026-12-08T14:00:00+00:00", home_price=-150, away_price=130),
            ], db_path=db)
            save_prediction(_predict(
                "FINAL_GAME", pred_margin=10.0, pred_total=50.0, signal_a_home_prob=0.80,
            ), db_path=db)
            upsert_games([{
                "game_id": "FINAL_GAME",
                "season": 2026,
                "week": 14,
                "home_team": "BUF",
                "away_team": "NYJ",
                "home_score": 31,
                "away_score": 17,
                "spread_line": -6.0,
                "total_line": 47.5,
                "home_moneyline": -280,
                "away_moneyline": 230,
            }], db_path=db)
            report = compute_clv_report(db_path=db, ledger_path=os.path.join(tmp, "missing.json"))
            spread = report["details"]["spread"][0]
            self.assertEqual(spread["close_source"], "nfl_games")
            self.assertAlmostEqual(spread["open_line"], -3.0)
            self.assertAlmostEqual(spread["close_line"], -6.0)
            self.assertAlmostEqual(spread["clv_points"], 3.0)
            total = report["details"]["total"][0]
            self.assertEqual(total["close_source"], "nfl_games")
            self.assertAlmostEqual(total["clv_points"], 3.5)
            money = report["details"]["moneyline"][0]
            self.assertEqual(money["close_source"], "nfl_games")
            official = devig_two_way(-280, 230)[0]
            self.assertAlmostEqual(money["close_home_devig"], official)
            self.assertGreater(money["clv_prob"], 0)

    def test_empty_database(self):
        with tempfile.TemporaryDirectory() as tmp:
            db = os.path.join(tmp, "empty.db")
            self.assertEqual(compute_line_movement(db_path=db), [])
            report = compute_clv_report(db_path=db, ledger_path=os.path.join(tmp, "nope.json"))
            for market in ("spread", "total", "moneyline"):
                self.assertEqual(report["markets"][market]["games"], 0)
                self.assertIsNone(report["markets"][market]["avg_clv_points"] if market != "moneyline"
                                  else report["markets"][market]["avg_clv_prob"])
                self.assertEqual(report["markets"][market]["moved_games"], 0)
            self.assertEqual(report["logged_bets"]["matched"], 0)
            text = render_clv_report_markdown(report)
            self.assertIn("## Spread", text)
            self.assertIn("0 games", text)
            self.assertIn("0 matched", text)
            stdout = io.StringIO()
            with redirect_stdout(stdout):
                code = main(["--report", "--json", "--quiet", "--db-path", db])
            self.assertEqual(code, 0)
            payload = json.loads(stdout.getvalue())
            self.assertEqual(payload["markets"]["spread"]["games"], 0)


class TestRenderMarkdown(unittest.TestCase):
    def test_readable_sections(self):
        report = {
            "season": 2026,
            "week": 14,
            "markets": {
                "spread": {
                    "games": 1, "avg_clv_points": 1.5, "avg_clv_prob": None,
                    "beat_close_rate": 1.0, "moved_games": 1,
                },
                "total": {
                    "games": 0, "avg_clv_points": None, "avg_clv_prob": None,
                    "beat_close_rate": None, "moved_games": 0,
                },
                "moneyline": {
                    "games": 1, "avg_clv_points": None, "avg_clv_prob": 0.03,
                    "beat_close_rate": 1.0, "moved_games": 1,
                },
            },
            "details": {
                "spread": [{
                    "matchup": "NYJ @ BUF", "lean": "home",
                    "open_line": -3.0, "close_line": -4.5, "clv_points": 1.5,
                }],
                "total": [],
                "moneyline": [{
                    "matchup": "NYJ @ BUF", "lean": "home",
                    "open_line": 0.58, "close_line": 0.61, "clv_prob": 0.03,
                }],
            },
            "logged_bets": {"matched": 0, "rows": [], "markets": {}},
        }
        text = render_clv_report_markdown(report)
        self.assertIn("2026 Week 14", text)
        self.assertIn("NYJ @ BUF", text)
        self.assertIn("+1.5", text)
        self.assertIn("100%", text)
        self.assertIn("+3.0%", text)
        self.assertIn("0 games", text)
        self.assertTrue(text.endswith("\n"))
        self.assertNotIn("None", text)


class TestPropModelVersion(unittest.TestCase):
    def test_default_model_dir_reads_config_nfl_model_dir(self):
        import config as app_config
        from model.nfl.clv_tracker import _prop_model_version, _prop_prediction_rows

        with tempfile.TemporaryDirectory() as tmp:
            props_dir = os.path.join(tmp, "props")
            os.makedirs(props_dir, exist_ok=True)
            with open(os.path.join(props_dir, "prop_metadata.json"), "w", encoding="utf-8") as handle:
                json.dump({"version": 1, "model_version": "props_20261222-1430"}, handle)
            with patch.object(app_config, "NFL_MODEL_DIR", tmp):
                self.assertEqual(_prop_model_version(None), "props_20261222-1430")
                rows = _prop_prediction_rows(
                    [{
                        "game_id": GAME,
                        "player_id": "00-0036900",
                        "prop_type": "Passing Yards",
                        "line": 250.5,
                        "p_over": 0.55,
                        "p_under": 0.45,
                        "p_push": 0.0,
                    }],
                    snapshot_time="2026-12-10T18:00:00+00:00",
                    model_dir=None,
                )
                self.assertEqual(len(rows), 1)
                self.assertEqual(rows[0]["model_version"], "props_20261222-1430")

    def test_propline_capture_uses_prop_metadata_version_when_attr_is_none(self):
        import config as app_config
        from model.nfl import propline

        with tempfile.TemporaryDirectory() as tmp:
            props_dir = os.path.join(tmp, "props")
            os.makedirs(props_dir, exist_ok=True)
            with open(os.path.join(props_dir, "prop_metadata.json"), "w", encoding="utf-8") as handle:
                json.dump({"model_version": "props_20261222-1430"}, handle)
            scored = pd.DataFrame([{"game_id": GAME, "player_id": "p1"}])
            scored.attrs["model_hash"] = "abc123"
            scored.attrs["model_version"] = None
            parsed = pd.DataFrame([{"game_id": GAME, "player_id": "p1"}])
            captured_kwargs = {}

            def _fake_save(df, **kwargs):
                captured_kwargs.update(kwargs)
                return 1

            with patch.object(app_config, "NFL_MODEL_DIR", tmp), \
                 patch.object(propline, "fetch", return_value=([{"id": "ev1"}], 10)), \
                 patch.object(propline, "parse", return_value=parsed), \
                 patch("model.nfl.prop_predictor.predict_nfl_props", return_value=scored), \
                 patch("model.nfl.reception_capture.save_pairs", side_effect=_fake_save):
                res = propline.capture(
                    db_path=os.path.join(tmp, "nfl.db"),
                    model_dir=None,
                    context={"game_meta_by_id": {GAME: {}}, "injuries_by_team": {}, "weather_by_game": {}},
                )
            self.assertEqual(res["saved"], 1)
            self.assertEqual(captured_kwargs["model_version"], "props_20261222-1430")


class TestLoggedMoneylineClv(unittest.TestCase):
    def test_logged_moneyline_uses_taken_odds_not_open_snapshot(self):
        from model.nfl.database import save_odds_snapshots
        from model.nfl.key_numbers import american_to_implied

        open_t = "2026-12-08T14:00:00+00:00"
        close_t = "2026-12-14T17:00:00+00:00"
        with tempfile.TemporaryDirectory() as tmp:
            db = os.path.join(tmp, "nfl.db")
            ledger = os.path.join(tmp, "ledger.json")
            save_odds_snapshots([
                _snap("ML_GAME", "h2h", open_t, home_price=-150, away_price=130),
                _snap("ML_GAME", "h2h", close_t, home_price=-180, away_price=155),
            ], db_path=db)
            ledger_payload = {
                "bets": [
                    {
                        "bet_id": "ml-at-close",
                        "sport": "nfl",
                        "nfl_game_id": "ML_GAME",
                        "bet_type": "moneyline",
                        "side": "home",
                        "selection": "BUF ML",
                        "odds": -180,
                    },
                    {
                        "bet_id": "ml-early-home",
                        "sport": "nfl",
                        "nfl_game_id": "ML_GAME",
                        "bet_type": "moneyline",
                        "side": "home",
                        "selection": "BUF ML",
                        "odds": -130,
                    },
                    {
                        "bet_id": "ml-early-away",
                        "sport": "nfl",
                        "nfl_game_id": "ML_GAME",
                        "bet_type": "moneyline",
                        "side": "away",
                        "selection": "NYJ ML",
                        "odds": 190,
                    },
                    {
                        "bet_id": "ml-no-odds",
                        "sport": "nfl",
                        "nfl_game_id": "ML_GAME",
                        "bet_type": "moneyline",
                        "side": "home",
                        "selection": "BUF ML",
                    },
                ]
            }
            with open(ledger, "w", encoding="utf-8") as handle:
                json.dump(ledger_payload, handle)

            report = compute_clv_report(season=2026, week=14, db_path=db, ledger_path=ledger)
            rows = {r["bet_id"]: r for r in report["logged_bets"]["rows"]}
            self.assertEqual(set(rows), {"ml-at-close", "ml-early-home", "ml-early-away"})

            close_home, close_away = devig_two_way(-180, 155)
            # Bet taken at closing price must NOT be credited with the open-to-close move.
            at_close = rows["ml-at-close"]
            self.assertAlmostEqual(at_close["open_line"], american_to_implied(-180))
            self.assertAlmostEqual(at_close["close_line"], close_home)
            self.assertAlmostEqual(at_close["clv_prob"], close_home - american_to_implied(-180))
            self.assertLess(at_close["clv_prob"], 0.0)
            self.assertFalse(at_close["beat_close"])

            # Sharp early prices beat the fair close.
            early_home = rows["ml-early-home"]
            self.assertAlmostEqual(early_home["open_line"], american_to_implied(-130))
            self.assertAlmostEqual(early_home["clv_prob"], close_home - american_to_implied(-130))
            self.assertTrue(early_home["beat_close"])

            early_away = rows["ml-early-away"]
            self.assertAlmostEqual(early_away["open_line"], american_to_implied(190))
            self.assertAlmostEqual(early_away["close_line"], close_away)
            self.assertAlmostEqual(early_away["clv_prob"], close_away - american_to_implied(190))
            self.assertTrue(early_away["beat_close"])


if __name__ == "__main__":
    unittest.main()
