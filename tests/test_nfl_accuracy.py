"""Milestone 5-A accuracy log/report-card tests. Temp DBs only, no network."""
from __future__ import annotations
import io, json, os, sqlite3, sys, tempfile, unittest
from contextlib import redirect_stderr, redirect_stdout
from datetime import datetime, timezone
from unittest.mock import patch
import pandas as pd
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from model.nfl import clv_tracker
from model.nfl.accuracy import (backfill_backtest_predictions, grade_prop_predictions,
    grade_team_predictions, main as accuracy_main, render_accuracy_markdown, summarize_accuracy)
from model.nfl.clv_tracker import capture_nfl_odds_snapshot
from model.nfl.database import (create_tables, get_connection, load_predictions,
    load_prop_predictions, save_prediction, save_prop_predictions, upsert_games, upsert_player_week_stats)

NOW = datetime(2026, 12, 10, 18, 0, tzinfo=timezone.utc)
FUTURE = "2026-12-15T01:15:00Z"
GAME = "2026_14_NYJ_BUF"

def _odds_row(game_id, market, **extra):
    row = {"game_id": game_id, "espn_event_id": "401", "season": 2026, "week": 14,
           "commence_time": FUTURE, "home_team": "BUF", "away_team": "NYJ",
           "bookmaker": "DraftKings", "market_type": market, "home_price": -110,
           "away_price": -110, "spread_point": None, "total_point": None, "status": "STATUS_SCHEDULED"}
    row.update(extra); return row

def _game(db, gid=GAME, home_score=24, away_score=17, spread=-3.0, total_line=44.5, week=14, season=2026, **extra):
    upsert_games([{"game_id": gid, "season": season, "week": week, "home_team": extra.pop("home_team","BUF"),
                   "away_team": extra.pop("away_team","NYJ"), "home_score": home_score, "away_score": away_score,
                   "spread_line": spread, "total_line": total_line, "div_game": extra.pop("div_game",0),
                   "roof": extra.pop("roof","outdoors"), "wind": extra.pop("wind",5.0),
                   "home_rest": extra.pop("home_rest",7), "away_rest": extra.pop("away_rest",7), **extra}], db_path=db)

def _pred(db, gid=GAME, margin=10.0, total=48.0, prob=0.7, season=2026, week=14, **extra):
    row = {"game_id": gid, "season": season, "week": week, "home_team": "BUF", "away_team": "NYJ",
           "pred_margin": margin, "pred_total": total, "signal_a_home_prob": prob,
           "signal_b_home_prob": prob, "consensus_home_prob": prob, "model_version": "test",
           "features": {"elo_diff": 12.34567, "wind_mph": 5.0}, "market_spread": -3.0,
           "market_total": 44.5, "market_home_prob": 0.62, "source": "live"}
    row.update(extra); return save_prediction(row, db_path=db)

class TestSchemaMigration(unittest.TestCase):
    def test_old_schema_migrated_preserves_rows(self):
        with tempfile.TemporaryDirectory() as tmp:
            db = os.path.join(tmp, "old.db")
            conn = sqlite3.connect(db)
            conn.execute("""CREATE TABLE nfl_predictions (
                id INTEGER PRIMARY KEY AUTOINCREMENT, game_id TEXT, season INTEGER, week INTEGER,
                home_team TEXT, away_team TEXT, pred_margin REAL, pred_total REAL,
                signal_a_home_prob REAL, signal_b_home_prob REAL, consensus_home_prob REAL,
                model_version TEXT, created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP)""")
            conn.execute("INSERT INTO nfl_predictions (game_id,pred_margin) VALUES ('OLD', 3.0)")
            conn.commit(); conn.close()
            c = get_connection(db); create_tables(c); c.close()
            df = load_predictions(db_path=db)
            self.assertEqual(len(df), 1)
            for col in ("feature_hash","market_spread","market_total","market_home_prob","source","consensus_margin","consensus_total"):
                self.assertNotIn("features_json", df.columns)
                self.assertIn(col, df.columns)
            self.assertEqual(df.iloc[0]["game_id"], "OLD")
            self.assertEqual(df.iloc[0]["source"], "live")

    def test_save_prop_predictions_idempotent_and_features_rounded(self):
        with tempfile.TemporaryDirectory() as tmp:
            db = os.path.join(tmp, "x.db")
            row = {"source":"live","model_version":"v1","created_at":"2026-12-10T00:00:00+00:00",
                   "game_id":GAME,"season":2026,"week":14,"player_id":"p1","player_name":"Josh Allen",
                   "team":"BUF","prop_type":"Passing Yards","line":250.5,"proj_mean":260.0,
                   "p_over":0.5,"p_under":0.45,"p_push":0.05,"features":{"x":1.234567}}
            self.assertEqual(save_prop_predictions([row], db_path=db), 1)
            self.assertEqual(save_prop_predictions([row], db_path=db), 0)
            df = load_prop_predictions(db_path=db)
            self.assertEqual(len(df),1)
            feats = df.iloc[0]["features"]
            self.assertAlmostEqual(feats["x"], 1.2346)
            self.assertTrue(str(df.iloc[0]["feature_hash"]))

class TestLiveCapture(unittest.TestCase):
    def _frame(self):
        return pd.DataFrame([
            _odds_row(GAME,"spreads",spread_point=-3.0),
            _odds_row(GAME,"totals",total_point=44.5,home_price=-105,away_price=-115),
            _odds_row(GAME,"h2h",home_price=-150,away_price=130)])
    def _scored(self):
        return {"games":[{"game_id":GAME,"season":2026,"week":14,"home_team":"BUF","away_team":"NYJ",
            "signal_a":{"pred_margin":6.5,"pred_total":47.0,"home_win_prob":0.64},
            "signal_b":{"pred_margin":4.0,"pred_total":45.0,"home_win_prob":0.58},
            "features":{"elo_diff":42.123456}}]}
    def _props_df(self):
        return pd.DataFrame([
            {"game_id":GAME,"espn_event_id":"401","season":2026,"week":14,"player_id":"p1","player_name":"Josh Allen",
             "team":"BUF","position":"QB","prop_type":"Passing Yards","is_alternate":0,"line":250.5,
             "commence_time":FUTURE,"status":"STATUS_SCHEDULED"},
            {"game_id":GAME,"espn_event_id":"401","season":2026,"week":14,"player_id":"p1","player_name":"Josh Allen",
             "team":"BUF","position":"QB","prop_type":"Passing Yards","is_alternate":1,"line":299.5,
             "commence_time":FUTURE,"status":"STATUS_SCHEDULED"}])
    def test_capture_stores_features_market_and_props(self):
        with tempfile.TemporaryDirectory() as tmp:
            db = os.path.join(tmp,"n.db")
            scored_props = pd.DataFrame([
                {"game_id":GAME,"season":2026,"week":14,"player_id":"p1","player_name":"Josh Allen","team":"BUF",
                 "position":"QB","prop_type":"Passing Yards","is_alternate":0,"line":250.5,"proj_mean":261.0,
                 "proj_median":258.0,"proj_std":40.0,"p_over":0.55,"p_under":0.4,"p_push":0.05,
                 "min_profitable_over_odds":-105.0,"min_profitable_under_odds":120.0,"over_price":-110,"under_price":-110,
                 "odds_estimated":0,"passing_yards_ewma8":245.123456}])
            with patch("model.nfl.clv_tracker.score_nfl_slate", return_value=self._scored()), \
                 patch.object(clv_tracker, "_call_fetch_nfl_player_props", return_value=(self._props_df(),)), \
                 patch("model.nfl.prop_card.fetch_espn_nfl_weather", return_value={}), \
                 patch("model.nfl.prop_card.fetch_espn_nfl_injuries", return_value={}), \
                 patch("model.nfl.clv_tracker.predict_nfl_props", return_value=scored_props) as pp:
                summary = capture_nfl_odds_snapshot(odds_df=self._frame(), db_path=db, now=NOW, with_props=True)
            self.assertEqual(summary["prop_predictions_saved"], 1)
            preds = load_predictions(db_path=db)
            pred = preds.iloc[0]
            self.assertAlmostEqual(pred["market_spread"], -3.0)
            self.assertAlmostEqual(pred["market_total"], 44.5)
            self.assertIsNotNone(pred["market_home_prob"])
            self.assertAlmostEqual(pred["features"]["elo_diff"], 42.1235)
            self.assertIn("game_meta_by_id", pp.call_args.kwargs)
            self.assertIn("weather_by_game", pp.call_args.kwargs)
            self.assertIn("injuries_by_team", pp.call_args.kwargs)
            self.assertEqual(pred["source"], "live")
            props = load_prop_predictions(source="live", db_path=db)
            self.assertEqual(len(props),1)
            self.assertEqual(props.iloc[0]["line"], 250.5)
            self.assertEqual(props.iloc[0]["proj_mean"], 261.0)

    def test_prop_scoring_failure_is_fault_isolated(self):
        with tempfile.TemporaryDirectory() as tmp:
            db = os.path.join(tmp,"n.db")
            err = io.StringIO()
            with patch("model.nfl.clv_tracker.score_nfl_slate", return_value=self._scored()), \
                 patch.object(clv_tracker, "_call_fetch_nfl_player_props", return_value=self._props_df()), \
                 patch("model.nfl.prop_card.fetch_espn_nfl_weather", return_value={}), \
                 patch("model.nfl.prop_card.fetch_espn_nfl_injuries", return_value={}), \
                 patch("model.nfl.clv_tracker.predict_nfl_props", side_effect=RuntimeError("prop boom")), \
                 redirect_stderr(err):
                summary = capture_nfl_odds_snapshot(odds_df=self._frame(), db_path=db, now=NOW, with_props=True)
            self.assertEqual(summary["odds_rows_saved"], 3)
            self.assertEqual(summary["prop_predictions_saved"], 0)
            self.assertIn("prop boom", err.getvalue())
            self.assertTrue(load_prop_predictions(db_path=db).empty)

class TestGrading(unittest.TestCase):
    def test_team_grading_math_push_and_closer(self):
        with tempfile.TemporaryDirectory() as tmp:
            db = os.path.join(tmp,"n.db"); _game(db)  # BUF 24-17 margin 7 total 41, spread -3 total 44.5
            _pred(db, margin=10.0, total=48.0, prob=0.7)  # margin_error -3, market err 7-3=4 => closer; ATS home but win; OU over but loss
            _pred(db, gid="PUSHGAME", margin=3.0, total=44.5, prob=0.55)
            _game(db, gid="PUSHGAME", home_score=20, away_score=17)  # margin 3: ats push (pred==market), ou pick none
            graded = grade_team_predictions(db, source="all")
            self.assertEqual(len(graded),2)
            g = graded[graded["game_id"]==GAME].iloc[0]
            self.assertAlmostEqual(g["margin_error"], -3.0)
            self.assertAlmostEqual(g["total_error"], -7.0)
            self.assertAlmostEqual(g["market_margin_error"], 4.0)
            self.assertTrue(bool(g["model_closer_than_market"]))
            self.assertEqual(g["ats_pick"], "home"); self.assertEqual(g["ats_result"], "win")
            self.assertEqual(g["ou_pick"], "over"); self.assertEqual(g["ou_result"], "loss")
            pg = graded[graded["game_id"]=="PUSHGAME"].iloc[0]
            self.assertIsNone(pg["ats_result"])  # model == market -> no pick, not a push
            self.assertTrue(bool(pg["ats_no_pick"]))
            self.assertTrue(bool(pg["ou_no_pick"]))
            summary = summarize_accuracy(graded, pd.DataFrame())
            self.assertEqual(summary["team"]["margin"]["n"],2)
            self.assertAlmostEqual(summary["team"]["margin"]["mae"], 1.5)
            self.assertTrue(summary["team"]["margin"]["low_sample"])
            cal = summary["team"]["calibration"]
            self.assertEqual(len(cal),10)
            bucket70 = [c for c in cal if c["bucket"]=="70-80%"][0]
            self.assertEqual(bucket70["n"],1)
            self.assertAlmostEqual(bucket70["actual_rate"],1.0)
            # Brier for prob .7 outcome1 = .09 ; .55 outcome1=.2025 avg .14625
            self.assertAlmostEqual(summary["team"]["home_win"]["brier"], (0.09+0.2025)/2, places=6)
            json.dumps(summary)  # serializable

    def test_latest_vs_earliest(self):
        with tempfile.TemporaryDirectory() as tmp:
            db=os.path.join(tmp,"n.db"); _game(db)
            # save in order; created_at defaults now same second -> id tiebreak latest picks higher id
            _pred(db, margin=1.0); _pred(db, margin=9.0)
            latest = grade_team_predictions(db, source="live", which="latest")
            earliest = grade_team_predictions(db, source="live", which="earliest")
            self.assertAlmostEqual(latest.iloc[0]["pred_margin"],9.0)
            self.assertAlmostEqual(earliest.iloc[0]["pred_margin"],1.0)

    def test_prop_grading_and_ungradeable(self):
        with tempfile.TemporaryDirectory() as tmp:
            db=os.path.join(tmp,"n.db"); _game(db)
            upsert_player_week_stats([{"game_id":GAME,"season":2026,"week":14,"player_id":"p1","player_name":"Josh Allen",
                "position":"QB","team":"BUF","passing_yards":280.0,"rushing_tds":1,"receiving_tds":0,"receptions":0}], db_path=db)
            rows=[{"source":"live","model_version":"v","game_id":GAME,"season":2026,"week":14,"player_id":"p1",
                   "player_name":"Josh Allen","team":"BUF","position":"QB","prop_type":"Passing Yards","line":250.5,
                   "proj_mean":260.0,"proj_std":40.0,"p_over":0.6,"p_under":0.35,"p_push":0.05,"features":{"passing_yards_ewma8":240.0}},
                  {"source":"live","model_version":"v","game_id":GAME,"season":2026,"week":14,"player_id":"p1",
                   "player_name":"Josh Allen","team":"BUF","position":"QB","prop_type":"Rushing+Receiving Yards","line":50.5,
                   "proj_mean":55.0,"proj_std":10.0,"p_over":0.5,"p_under":0.5,"p_push":0.0},
                  {"source":"live","model_version":"v","game_id":GAME,"season":2026,"week":14,"player_id":"p1",
                   "player_name":"Josh Allen","team":"BUF","position":"QB","prop_type":"Anytime TD","line":0.5,
                   "proj_mean":0.4,"proj_std":0.5,"p_over":0.4,"p_under":0.6,"p_push":0.0}]
            save_prop_predictions(rows, db_path=db)
            graded = grade_prop_predictions(db, source="live")
            self.assertEqual(len(graded),2)  # combo excluded
            self.assertEqual(graded.attrs["ungradeable_excluded"],1)
            passing = graded[graded["prop_type"]=="Passing Yards"].iloc[0]
            self.assertAlmostEqual(passing["error"],20.0)
            self.assertEqual(passing["hit_over"],1); self.assertEqual(passing["model_side_won"],1)
            anytime = graded[graded["prop_type"]=="Anytime TD"].iloc[0]
            self.assertAlmostEqual(anytime["actual"],1.0)  # binarized derived TDs
            self.assertEqual(anytime["model_side"], "over")  # never under
            self.assertTrue(pd.isna(anytime["model_side_won"]))
            summary = summarize_accuracy(pd.DataFrame(), graded)
            self.assertEqual(summary["n_prop_ungradeable"],1)
            self.assertIn("Passing Yards", summary["props"]["by_type"])
            json.dumps(summary)

    def test_factor_analysis_planted_and_constant(self):
        rows=[]
        for i in range(120):
            rows.append({"game_id":f"G{i}","season":2024,"week":1,"home_team":"BUF","away_team":"NYJ",
                "pred_margin":0.0,"actual_margin":float(i%20-10),"margin_error":float(i%20-10),
                "pred_total":44.0,"actual_total":44.0,"total_error":0.0,
                "pred_home_prob":0.5,"home_win":1,"market_spread":-3.0,"market_total":44.0,"market_margin":3.0,
                "market_margin_error":0.0,"market_total_error":0.0,
                "model_closer_than_market":True,"model_closer_than_market_total":True,
                "ats_result":"win","ou_result":"loss",
                "wind":5.0,"div_game":0,"roof":"outdoors","features":{"planted":float(i%20-10),"const_col":3.0},
                "planted":float(i%20-10),"const_col":3.0})
        summary = summarize_accuracy(pd.DataFrame(rows), pd.DataFrame())
        facs = summary["factor_analysis"]["team"]
        planted = [f for f in facs if f["feature"]=="planted" and f["error"]=="margin_error"]
        self.assertTrue(planted)
        self.assertAlmostEqual(planted[0]["rho"],1.0,places=6)
        self.assertLess(planted[0]["p_value"],0.05)
        self.assertIn("ABOVE", planted[0]["interpretation"])
        self.assertFalse(any(f["feature"]=="const_col" for f in facs))

class TestBackfillReplaceAndCLI(unittest.TestCase):
    def test_backfill_replace_never_deletes_live(self):
        import model.nfl.accuracy as acc
        with tempfile.TemporaryDirectory() as tmp:
            db=os.path.join(tmp,"n.db"); _game(db)
            _pred(db, source="live")
            _pred(db, gid="OLD_BT", source="backtest", season=2026)
            def fake_rows(db_path, seasons=None):
                return [{"game_id": GAME, "season": 2026, "week": 14, "home_team": "BUF", "away_team": "NYJ",
                         "pred_margin": 5.0, "pred_total": 45.0, "consensus_margin": 4.0, "consensus_total": 44.0,
                         "signal_a_home_prob": 0.6, "signal_b_home_prob": 0.55, "consensus_home_prob": 0.57,
                         "model_version": "walkforward_v1", "features": {"elo_diff": 1.0},
                         "market_spread": -3.0, "market_total": 44.5, "market_home_prob": 0.6, "source": "backtest"}]
            with patch.object(acc, "_backfill_team_rows", side_effect=fake_rows):
                counts = backfill_backtest_predictions(db, seasons=[2026], kinds=("team",))
            self.assertEqual(counts["team"], 1)
            preds = load_predictions(db_path=db)
            bt = preds[preds["source"]=="backtest"]
            self.assertEqual(len(bt), 1)  # OLD_BT replaced, live kept
            self.assertAlmostEqual(bt.iloc[0]["pred_margin"], 5.0)
            self.assertAlmostEqual(bt.iloc[0]["consensus_margin"], 4.0)

    def test_cli_empty_db(self):
        with tempfile.TemporaryDirectory() as tmp:
            db=os.path.join(tmp,"empty.db")
            out=io.StringIO()
            with redirect_stdout(out):
                code = accuracy_main(["--db-path",db])
            self.assertEqual(code,0)
            self.assertIn("no graded predictions yet", out.getvalue())
            out2=io.StringIO()
            with redirect_stdout(out2):
                code = accuracy_main(["--db-path",db,"--json"])
            payload=json.loads(out2.getvalue())
            self.assertEqual(payload["n_team_games"],0)


import numpy as np
import model.nfl.accuracy as acc_module
from model.nfl.accuracy import _bh_qvalues, _prop_residual_factor

def _set_created(db, row_id, ts):
    conn = sqlite3.connect(db); conn.execute("UPDATE nfl_predictions SET created_at=? WHERE id=?", (ts, row_id)); conn.commit(); conn.close()

def _prop_row(**over):
    row = {"source":"live","model_version":"v","created_at":"2026-12-10T00:00:00+00:00","game_id":GAME,
           "season":2026,"week":14,"player_id":"p1","player_name":"Josh Allen","team":"BUF","position":"QB",
           "prop_type":"Passing Yards","line":250.5,"proj_mean":260.0,"proj_std":40.0,"p_over":0.6,"p_under":0.4,
           "p_push":0.0,"over_price":-110,"under_price":-110,"odds_estimated":0,"features":{"x":1.0}}
    row.update(over); return row

class TestReviewFixes(unittest.TestCase):
    def test_bh_qvalues(self):
        q = _bh_qvalues([0.001, 0.01, 0.5])
        self.assertLess(q[0], q[1]); self.assertLess(q[1], q[2]); self.assertLess(q[0], 0.01)
        self.assertEqual(_bh_qvalues([]), [])

    def test_anytime_binarized_over_only_and_calibration(self):
        with tempfile.TemporaryDirectory() as tmp:
            db=os.path.join(tmp,"n.db"); _game(db)
            upsert_player_week_stats([{"game_id":GAME,"season":2026,"week":14,"player_id":"p1","player_name":"J",
                "position":"RB","team":"BUF","rushing_tds":2,"receiving_tds":1}], db_path=db)
            save_prop_predictions([_prop_row(prop_type="Anytime TD", line=0.5, p_over=0.3, p_under=0.7,
                proj_mean=0.3, over_price=200, odds_estimated=0)], db_path=db)
            graded = grade_prop_predictions(db, source="live")
            r = graded.iloc[0]
            self.assertEqual(r["actual"], 1.0)  # binarized from 3 TDs
            self.assertEqual(r["model_side"], "over")
            summary = summarize_accuracy(pd.DataFrame(), graded)
            blk = summary["props"]["by_type"]["Anytime TD"]
            self.assertIsNone(blk["mae"])
            self.assertEqual(blk["profitability"]["n"], 0)  # over-only excluded
            self.assertIn("anytime_td", blk)
            self.assertIsNotNone(blk["anytime_td"]["brier"])
            self.assertEqual(summary["biggest_misses"]["props"], [])

    def test_real_price_vs_estimated_separation(self):
        with tempfile.TemporaryDirectory() as tmp:
            db=os.path.join(tmp,"n.db"); _game(db)
            upsert_player_week_stats([{"game_id":GAME,"season":2026,"week":14,"player_id":"p1","player_name":"J",
                "position":"QB","team":"BUF","passing_yards":280.0},
                {"game_id":GAME,"season":2026,"week":14,"player_id":"p2","player_name":"J2",
                "position":"QB","team":"BUF","passing_yards":280.0}], db_path=db)
            rows=[_prop_row(over_price=-110, odds_estimated=0),
                  _prop_row(player_id="p2", line=300.5, over_price=-115, under_price=-115, odds_estimated=1)]
            save_prop_predictions(rows, db_path=db)
            graded = grade_prop_predictions(db, source="live")
            summary = summarize_accuracy(pd.DataFrame(), graded)
            blk = summary["props"]["by_type"]["Passing Yards"]
            prof = blk["profitability"]
            self.assertEqual(prof["n"], 1); self.assertAlmostEqual(prof["hit_rate"], 1.0)
            self.assertAlmostEqual(prof["mean_break_even"], 1/1.9090909, places=5)
            self.assertAlmostEqual(prof["roi_flat"], 0.9090909, places=5)
            self.assertEqual(blk["direction_vs_line"]["n"], 1)
            md = render_accuracy_markdown(summary)
            self.assertIn("Direction vs the line (informational, no real prices; not a profitability measure)", md)
            self.assertIn("Profitability (REAL prices only", md)
            json.dumps(summary)

    def test_dedupe_on_line_move(self):
        with tempfile.TemporaryDirectory() as tmp:
            db=os.path.join(tmp,"n.db"); _game(db)
            upsert_player_week_stats([{"game_id":GAME,"season":2026,"week":14,"player_id":"p1","player_name":"J",
                "position":"QB","team":"BUF","passing_yards":280.0}], db_path=db)
            save_prop_predictions([_prop_row(created_at="2026-12-10T00:00:00+00:00", line=250.5),
                                   _prop_row(created_at="2026-12-11T00:00:00+00:00", line=260.5)], db_path=db)
            graded = grade_prop_predictions(db, source="live", which="latest")
            self.assertEqual(len(graded), 1); self.assertAlmostEqual(graded.iloc[0]["line"], 260.5)

    def test_feature_dedupe_and_reconstruction(self):
        with tempfile.TemporaryDirectory() as tmp:
            db=os.path.join(tmp,"n.db")
            save_prop_predictions([_prop_row(), _prop_row(player_id="p2", line=260.5)], db_path=db)
            conn = sqlite3.connect(db)
            nsets = conn.execute("SELECT COUNT(*) FROM nfl_feature_sets").fetchone()[0]
            nschemas = conn.execute("SELECT COUNT(*) FROM nfl_feature_schemas").fetchone()[0]
            conn.close()
            self.assertEqual(nsets, 1); self.assertEqual(nschemas, 1)
            df = load_prop_predictions(db_path=db)
            self.assertEqual(len(df), 2)
            for _, r in df.iterrows(): self.assertAlmostEqual(r["features"]["x"], 1.0)

    def test_live_skip_unchanged(self):
        with tempfile.TemporaryDirectory() as tmp:
            db=os.path.join(tmp,"n.db")
            self.assertEqual(save_prop_predictions([_prop_row(created_at="2026-12-10T00:00:00+00:00")], db_path=db), 1)
            self.assertEqual(save_prop_predictions([_prop_row(created_at="2026-12-11T00:00:00+00:00")], db_path=db), 0)
            self.assertEqual(save_prop_predictions([_prop_row(created_at="2026-12-12T00:00:00+00:00", line=260.5)], db_path=db), 1)

    def test_live_skip_unchanged_respects_model_version_and_prob(self):
        with tempfile.TemporaryDirectory() as tmp:
            db=os.path.join(tmp,"n.db")
            self.assertEqual(save_prop_predictions([_prop_row(created_at="2026-12-10T00:00:00+00:00", model_version="v1")], db_path=db), 1)
            self.assertEqual(save_prop_predictions([_prop_row(created_at="2026-12-11T00:00:00+00:00", model_version="v2")], db_path=db), 1)
            self.assertEqual(save_prop_predictions([_prop_row(created_at="2026-12-12T00:00:00+00:00", model_version="v2", p_over=0.31)], db_path=db), 1)

    def test_direction_vs_line_excludes_synthetic(self):
        with tempfile.TemporaryDirectory() as tmp:
            db=os.path.join(tmp,"n.db"); _game(db)
            upsert_player_week_stats([{"game_id":GAME,"season":2026,"week":14,"player_id":"p1","player_name":"J",
                "position":"QB","team":"BUF","passing_yards":280.0}], db_path=db)
            save_prop_predictions([_prop_row(source="backtest", line_kind="synthetic", over_price=None,
                                             under_price=None, odds_estimated=1)], db_path=db)
            graded = grade_prop_predictions(db, source="backtest")
            self.assertEqual(len(graded), 1)
            summary = summarize_accuracy(pd.DataFrame(), graded)
            self.assertEqual(summary["props"]["by_type"]["Passing Yards"]["direction_vs_line"]["n"], 0)

    def test_pre_kickoff_timestamp_filter(self):
        with tempfile.TemporaryDirectory() as tmp:
            db=os.path.join(tmp,"n.db")
            _game(db, gameday="2026-12-13", gametime="13:00")  # 13:00 ET = 18:00 UTC
            rid1 = _pred(db, gid=GAME)
            _set_created(db, rid1, "2026-12-13T19:00:00+00:00")  # after kickoff UTC -> excluded
            rid2 = _pred(db, gid="G2")
            _game(db, gid="G2", gameday="2026-12-13", gametime="13:00")
            _set_created(db, rid2, "2026-12-13T17:00:00+00:00")  # before -> kept
            graded = grade_team_predictions(db, source="live")
            self.assertEqual(set(graded["game_id"]), {"G2"})

    def test_source_all_prefers_live(self):
        with tempfile.TemporaryDirectory() as tmp:
            db=os.path.join(tmp,"n.db"); _game(db)
            _pred(db, margin=3.0, source="backtest")
            _pred(db, margin=9.0, source="live")
            graded = grade_team_predictions(db, source="all")
            self.assertEqual(len(graded), 1); self.assertAlmostEqual(graded.iloc[0]["pred_margin"], 9.0)

    def test_backfill_failure_leaves_rows_intact(self):
        with tempfile.TemporaryDirectory() as tmp:
            db=os.path.join(tmp,"n.db"); _game(db)
            _pred(db, gid="OLD_BT", source="backtest")
            with patch.object(acc_module, "_backfill_team_rows", side_effect=RuntimeError("boom")):
                with self.assertRaises(RuntimeError):
                    backfill_backtest_predictions(db, seasons=[2026], kinds=("team",))
                out = io.StringIO()
                with redirect_stdout(out), redirect_stderr(io.StringIO()):
                    # CLI path uses kinds default (team+props); team raises first
                    code = acc_module.main(["--db-path", db, "--backfill"])
                self.assertEqual(code, 1)
            preds = load_predictions(db_path=db)
            self.assertIn("OLD_BT", set(preds["game_id"]))

    def test_backfill_season_scoped(self):
        with tempfile.TemporaryDirectory() as tmp:
            db=os.path.join(tmp,"n.db"); _game(db)
            _pred(db, gid="BT2023", source="backtest", season=2023)
            _pred(db, gid="BT2024OLD", source="backtest", season=2024)
            def fake(db_path, seasons=None):
                return [{"game_id": GAME, "season": 2024, "week": 14, "home_team": "BUF", "away_team": "NYJ",
                         "pred_margin": 5.0, "pred_total": 45.0, "model_version": "v", "source": "backtest"}]
            with patch.object(acc_module, "_backfill_team_rows", side_effect=fake):
                backfill_backtest_predictions(db, seasons=[2024], kinds=("team",))
            preds = load_predictions(db_path=db)
            self.assertIn("BT2023", set(preds["game_id"]))
            self.assertNotIn("BT2024OLD", set(preds["game_id"]))

    def test_no_leakage_train_seasons_before_test(self):
        import model.nfl.feature_store as fs, model.nfl.model_trainer as mt, model.nfl.market_model as mm
        recorded = {}
        class FakeA:
            def __init__(self, verbose=False): pass
            def fit(self, x, yw, ym, yt, meta):
                recorded["train_seasons"] = sorted(set(int(s) for s in meta["season"])); return None
            def predict_row(self, feats, elo_m, elo_p):
                return {"pred_margin": 5.0, "pred_total": 45.0, "home_win_prob": 0.6}
        class FakeB:
            def __init__(self, verbose=False): pass
            def fit(self, x, oof, yw, ym, yt, meta): recorded["b_train"] = sorted(set(int(s) for s in meta["season"]))
            def predict_row(self, feats, sig_a, odds): return {"pred_margin": 5.0, "pred_total": 45.0, "home_win_prob": 0.6}
        ntr, nte = 90, 10
        meta = pd.DataFrame({
            "season": [2023]*ntr + [2024]*nte, "week": [1]*(ntr+nte),
            "game_id": [f"G{i}" for i in range(ntr+nte)],
            "home_team": ["BUF"]*(ntr+nte), "away_team": ["NYJ"]*(ntr+nte),
            "elo_expected_margin": [0.0]*(ntr+nte), "elo_win_prob": [0.5]*(ntr+nte),
            "spread_line": [-3.0]*(ntr+nte), "total_line": [44.5]*(ntr+nte),
            "home_moneyline": [-150.0]*(ntr+nte), "away_moneyline": [130.0]*(ntr+nte)})
        x_df = pd.DataFrame({"f1": np.arange(ntr+nte, dtype=float)})
        y = np.zeros(ntr+nte)
        # altering 2024 outcomes (y arrays) must not change trainer fit inputs; fit sees only train rows
        with patch.object(fs, "build_nfl_training_dataset", return_value=(x_df, y, y.copy(), y.copy(), meta)), \
             patch.object(mt, "NFLSignalATrainer", FakeA), patch.object(mm, "NFLSignalBTrainer", FakeB):
            rows = acc_module._backfill_team_rows("unused.db", seasons=[2024])
        self.assertEqual(recorded["train_seasons"], [2023])
        self.assertEqual(len(rows), nte)
        self.assertTrue(all(r["season"] == 2024 for r in rows))

    def _sim_props(self, planted=False):
        rng = np.random.default_rng(7)
        n = 400
        x = rng.normal(0, 10, n)
        p = 1/(1+np.exp(-(-0.5 + 0.08*x)))
        true_p = p.copy()
        if planted:
            true_p = np.clip(p + np.where(x > np.median(x), 0.25, -0.05), 0.01, 0.99)
        hit = (rng.random(n) < true_p).astype(float)
        rows=[]
        for i in range(n):
            rows.append({"game_id": f"G{i}", "season": 2024, "week": 1, "player_id": f"P{i}",
                         "player_name": "P", "team": "BUF", "position": "QB", "prop_type": "Passing Yards",
                         "source": "live", "line": 250.5, "line_kind": "book", "over_only": False,
                         "is_binary_td": False, "p_over": float(p[i]), "p_under": float(1-p[i]), "p_push": 0.0,
                         "hit_over": float(hit[i]), "is_push": False, "actual": 260.0, "actual_raw": 260.0,
                         "proj_mean": 260.0, "proj_std": 40.0, "error": 10.0, "model_side": "over",
                         "model_side_prob": float(p[i]), "model_side_won": float(hit[i]==1),
                         "has_real_price": False, "break_even": None, "profit_flat": None,
                         "myfeat": float(x[i]), "features": {"myfeat": float(x[i])}})
        return pd.DataFrame(rows)

    def test_prop_factor_calibrated_not_flagged(self):
        facs = _prop_residual_factor(self._sim_props(planted=False))
        _apply = acc_module._apply_bh(facs, lambda r: "all")
        f = [x for x in facs if x["feature"]=="myfeat"][0]
        self.assertFalse(f["significant"])
        self.assertTrue(f["quintiles"])

    def test_prop_factor_planted_flagged(self):
        facs = _prop_residual_factor(self._sim_props(planted=True))
        acc_module._apply_bh(facs, lambda r: "all")
        f = [x for x in facs if x["feature"]=="myfeat"][0]
        self.assertTrue(f["significant"])
        summary = summarize_accuracy(pd.DataFrame(), self._sim_props(planted=True))
        pf = [x for x in summary["factor_analysis"]["props"] if x["feature"]=="myfeat"][0]
        self.assertTrue(pf["significant"])
        self.assertIn("MORE", pf["interpretation"])


class TestSaveLoadSummary(unittest.TestCase):
    def test_round_trip_atomic_and_corrupt(self):
        from model.nfl.accuracy import load_accuracy_summary, save_accuracy_summary
        with tempfile.TemporaryDirectory() as tmp:
            db = os.path.join(tmp, "n.db"); _game(db); _pred(db)
            out = os.path.join(tmp, "nested", "summary.json")
            payload = save_accuracy_summary(db_path=db, out_path=out, sources=("live", "backtest"))
            self.assertIn("generated_at", payload)
            self.assertEqual(set(payload["sources"]), {"live", "backtest"})
            loaded = load_accuracy_summary(out)
            self.assertEqual(loaded["sources"]["live"]["n_team_games"], 1)
            # atomic: no temp leftovers in dest dir
            self.assertEqual(os.listdir(os.path.dirname(out)), ["summary.json"])
            self.assertIsNone(load_accuracy_summary(os.path.join(tmp, "missing.json")))
            bad = os.path.join(tmp, "bad.json")
            with open(bad, "w") as fh: fh.write("{not json")
            self.assertIsNone(load_accuracy_summary(bad))
            with open(bad, "w") as fh: fh.write(json.dumps([1, 2]))
            self.assertIsNone(load_accuracy_summary(bad))
            # overwrite still works atomically
            save_accuracy_summary(db_path=db, out_path=out, sources=("live",))
            self.assertEqual(set(load_accuracy_summary(out)["sources"]), {"live"})
            self.assertEqual(os.listdir(os.path.dirname(out)), ["summary.json"])

    def test_missing_db_raises_and_empty_overwrite_refused(self):
        import sqlite3
        from model.nfl.accuracy import save_accuracy_summary
        with tempfile.TemporaryDirectory() as tmp:
            out = os.path.join(tmp, "s.json")
            with self.assertRaises(FileNotFoundError):
                save_accuracy_summary(db_path=os.path.join(tmp, "nope.db"), out_path=out, sources=("live",))
            self.assertFalse(os.path.exists(out))
            db = os.path.join(tmp, "n.db"); _game(db); _pred(db)
            save_accuracy_summary(db_path=db, out_path=out, sources=("live",))
            with open(out, encoding="utf-8") as fh:
                before = fh.read()
            empty_db = os.path.join(tmp, "empty.db")
            sqlite3.connect(empty_db).close()
            with self.assertRaises(ValueError) as cm:
                save_accuracy_summary(db_path=empty_db, out_path=out, sources=("live", "backtest"))
            self.assertIn("refusing to replace a non-empty accuracy summary with an empty one", str(cm.exception))
            with open(out, encoding="utf-8") as fh:
                self.assertEqual(fh.read(), before)

    def test_strict_json_sanitize(self):
        import math
        from model.nfl.accuracy import _sanitize_for_json
        cleaned = _sanitize_for_json({"a": float("nan"), "b": [float("inf"), -float("inf"), 1.5], "c": {"d": float("nan")}})
        self.assertEqual(cleaned, {"a": None, "b": [None, None, 1.5], "c": {"d": None}})
        json.dumps(cleaned, allow_nan=False)

    def test_notable_features_ranking(self):
        rows = []
        for i in range(20):
            is_miss = i == 19
            rows.append({"game_id": f"G{i}", "season": 2024, "week": 1, "home_team": "BUF", "away_team": "NYJ",
                         "pred_margin": 0.0, "actual_margin": 50.0 if is_miss else 0.0,
                         "margin_error": 50.0 if is_miss else 0.0,
                         "pred_total": 44.0, "actual_total": 44.0, "total_error": 0.0,
                         "pred_home_prob": 0.5, "home_win": 1, "market_spread": -3.0, "market_total": 44.0,
                         "market_margin": 3.0, "market_margin_error": 0.0, "market_total_error": 0.0,
                         "model_closer_than_market": True, "model_closer_than_market_total": True,
                         "ats_result": "win", "ou_result": "loss",
                         "rare_feat": 1000.0 if is_miss else float(i), "const_feat": 1.0, "aaa_feat": 0.0,
                         "features": {"rare_feat": 1000.0 if is_miss else float(i), "const_feat": 1.0, "aaa_feat": 0.0}})
        summary = summarize_accuracy(pd.DataFrame(rows), pd.DataFrame())
        miss = summary["biggest_misses"]["team"][0]
        self.assertIn("features", miss)
        self.assertTrue(miss["notable_features"])
        top = miss["notable_features"][0]
        self.assertEqual(top["feature"], "rare_feat")
        self.assertEqual(top["value"], 1000.0)
        self.assertAlmostEqual(top["typical"], 9.5)

    def test_prop_typical_stats_grouped_by_type_and_position(self):
        from model.nfl.accuracy import _grouped_typical_stats, _notable_features
        rows = []
        for i in range(40):
            rows.append({"prop_type": "Receiving Yards", "position": "WR",
                         "features": {"usage": 80.0 + i % 5, "is_wr": 1.0}})
            rows.append({"prop_type": "Rushing Yards", "position": "RB",
                         "features": {"usage": 5.0 + i % 5, "is_wr": 0.0}})
        for i in range(5):  # tiny TE group -> falls back to prop type
            rows.append({"prop_type": "Receiving Yards", "position": "TE",
                         "features": {"usage": 40.0, "is_wr": 0.0}})
        frame = pd.DataFrame(rows); cache = {}
        wr = _grouped_typical_stats(frame, {"prop_type": "Receiving Yards", "position": "WR"}, cache)
        self.assertAlmostEqual(wr["usage"]["median"], 82.0)
        te = _grouped_typical_stats(frame, {"prop_type": "Receiving Yards", "position": "TE"}, cache)
        self.assertEqual(te["usage"]["median"], 82.0)  # type-level fallback (45 rows)
        notable = _notable_features({"usage": 82.0, "is_wr": 1.0}, wr)
        self.assertNotIn("is_wr", [n["feature"] for n in notable])

    def test_cli_save_flag(self):
        with tempfile.TemporaryDirectory() as tmp:
            db = os.path.join(tmp, "n.db"); _game(db); _pred(db)
            out = os.path.join(tmp, "s.json")
            buf = io.StringIO()
            with redirect_stdout(buf):
                code = accuracy_main(["--db-path", db, "--save", "--out", out])
            self.assertEqual(code, 0)
            self.assertTrue(os.path.exists(out))
            from model.nfl.accuracy import load_accuracy_summary
            self.assertEqual(load_accuracy_summary(out)["sources"]["live"]["n_team_games"], 1)


if __name__=="__main__":
    unittest.main()
