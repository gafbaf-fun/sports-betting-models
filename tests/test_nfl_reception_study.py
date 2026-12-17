import json
from contextlib import closing
from datetime import datetime, timedelta, timezone
from pathlib import Path
import sqlite3
import tempfile
import unittest
from unittest.mock import patch, Mock

import pandas as pd

from model.nfl import propline, reception_study as study
from model.nfl.database import get_connection
from model.nfl.prop_predictor import distribution_probs

NOW = datetime(2026, 12, 12, 13, tzinfo=timezone.utc)
KICK = "2026-12-13T18:00:00Z"
GAME = "2026_14_KC_CIN"
PID = "00-1234567"


def event():
    outcomes = [dict(name=side, price=price, point=4.5, player_id="espn:123",
                     player_team="KC Chiefs", last_seen_at=NOW.isoformat())
                for side, price in (("Over", 105), ("Under", -120))]
    market = dict(key="player_receptions", line_type="main", last_update=NOW.isoformat(),
                  outcomes=outcomes)
    return dict(sport_key="football_nfl", live=False, id="abc", home_team="Cincinnati Bengals",
                away_team="Kansas City Chiefs", commence_time=KICK,
                bookmakers=[dict(key="draftkings", markets=[market])])


class ForwardStudy(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.db = str(Path(temp.name) / "study.db")
        with closing(get_connection(self.db)) as c, c:
            c.execute("""INSERT INTO nfl_games(game_id,season,week,home_team,away_team,gameday,gametime,
                         espn_event_id) VALUES (?,2026,14,'CIN','KC','2026-12-13','13:00','12345')""", (GAME,))
            c.execute("""INSERT INTO nfl_player_roster_map(season,gsis_id,espn_id,team,position,full_name)
                         VALUES (2026,?,'123','KC','TE','Test Player')""", (PID,))

    def test_provider(self):
        self.assertFalse(study.report(self.db))
        frame = propline.parse([event()], self.db, NOW)
        self.assertEqual(frame.player_id.to_list(), [PID])
        self.assertEqual(frame.over_price.item(), 105)
        for key, value in (("live", True), ("home_team", "Buffalo Bills"), ("commence_time", "bad")):
            self.assertTrue(propline.parse([dict(event(), **{key: value})], self.db, NOW).empty)
        self.assertTrue(propline.parse([event(), event()], self.db, NOW).empty)
        self.assertTrue(propline.parse([event()], self.db, NOW + timedelta(hours=1)).empty)
        for field, value in (("point", 5.5), ("price", 0), ("player_id", None), ("name", "Under")):
            e = event()
            e["bookmakers"][0]["markets"][0]["outcomes"][0][field] = value
            self.assertTrue(propline.parse([e], self.db, NOW).empty)

    def test_single_request(self):
        response = Mock(status_code=200, headers={"X-Daily-Remaining": "997"})
        response.json.return_value = [event()]
        with patch.dict("os.environ", PROPLINE_API_KEY="example"), patch.object(
                propline.requests, "get", return_value=response) as get:
            self.assertEqual(propline.fetch(), ([event()], "997"))
            self.assertEqual(get.call_count, 1)
            self.assertNotIn("example", get.call_args.args[0])
            self.assertFalse(get.call_args.kwargs["allow_redirects"])
            response.status_code = 429
            with self.assertRaisesRegex(ValueError, "429"):
                propline.fetch()

    def save(self, time=NOW, source="propline"):
        from model.nfl.reception_capture import save_pairs
        frame = propline.parse([event()], self.db, NOW)
        spec = dict(distribution="negbin", mu=5., r=4.)
        frame["reception_spec"] = [spec]
        frame["targets_ewma8"] = 7.
        frame["in_training_population"] = True
        frame["prior_games"] = 15
        frame["pricing_mode"] = "LIVE_BOOK_ODDS"
        if source == "espn":
            frame["odds_estimated"] = True
            frame["pricing_mode"] = "ESTIMATED_MAIN_ODDS"
        for key, value in distribution_probs(spec, 4.5).items():
            frame[key] = value
        return save_pairs(frame, db_path=self.db, captured_at=time.isoformat(), model_version="test",
                          model_hash="a" * 64, source=source)

    def test_full_lifecycle(self):
        self.assertEqual(self.save(), 1)
        self.assertEqual(self.save(), 0)
        self.assertEqual(self.save(NOW + timedelta(minutes=2), "espn"), 1)
        with patch.object(study, "_now", return_value=NOW + timedelta(minutes=4)):
            data = study.report(self.db)
            self.assertEqual(data["real_quotes"], 1)
            key, = data["upcoming"]
            with self.assertRaises(ValueError):
                study.save_manual(key, "Test", 4., -105, 55, self.db)
            study.save_manual(key, "Test", 4., -105, -115, self.db)
            self.assertEqual(study.report(self.db)["real_quotes"], 2)
        with patch.object(study, "_now", return_value=NOW + timedelta(days=2)):
            with self.assertRaises(ValueError):
                study.save_manual(key, "Test", 4., -105, -115, self.db)
            self.assertIsNone(study.report(self.db)["accuracy"])
            with closing(sqlite3.connect(self.db)) as db, db:
                db.execute("UPDATE nfl_games SET home_score=27,away_score=24")
                db.execute("""INSERT INTO nfl_player_week_stats
                    (game_id,player_id,team,opponent,season,week,receptions,offense_snaps)
                    VALUES (?,?,'KC','CIN',2026,14,0,0)""", (GAME, PID))
            self.assertIsNone(study.report(self.db)["priced"])
            with closing(sqlite3.connect(self.db)) as db, db:
                db.execute("UPDATE nfl_player_week_stats SET receptions=4,offense_snaps=41")
            report = study.report(self.db)
            json.dumps(report, allow_nan=False)
            for name in ("accuracy", "priced", "propline", "manual"):
                self.assertEqual(report[name]["n"], 1)
            self.assertIsNone(report["espn"])
            automatic, = [r for r in report["audit"] if r["price_sample"]]
            self.assertEqual(automatic["source"], "propline")
            priced, = [r for r in report["audit"] if r["source"] == "manual"]
            self.assertFalse(priced["price_sample"])
            from scipy.stats import nbinom
            self.assertAlmostEqual(priced["shadow_count_loss"], -nbinom.logpmf(4, 6, 6/11))
            self.assertEqual(priced["outcome"], "push")
            self.assertGreater(priced["shadow_push"], 0)
            self.assertEqual(priced["base_profit"], 0.)
            self.assertEqual(priced["forecast_at"], study._utc(priced["forecast_at"]).isoformat())
            with closing(sqlite3.connect(self.db)) as db, db:
                db.execute("UPDATE nfl_player_week_stats SET receptions=0")
            self.assertEqual(study.report(self.db)["audit"][0]["actual"], 0)

    def test_dashboard_manual_entry(self):
        from streamlit.testing.v1 import AppTest
        self.save()
        ui = AppTest.from_string(f"from dashboard.nfl_receptions import render\nrender({self.db!r})")
        with patch.object(study, "_now", return_value=NOW + timedelta(minutes=4)):
            ui.run()
            self.assertFalse(ui.exception)
            for field, value in zip(ui.text_input, ("Sportsbook", "-115", "+100")):
                field.set_value(value)
            ui.button[0].click().run()
            self.assertFalse(ui.exception)
            self.assertEqual(study.report(self.db)["real_quotes"], 2)

    def test_scheduler_calls_provider_once_and_isolates_failure(self):
        from model.nfl import clv_tracker
        with patch.dict("os.environ", PROPLINE_API_KEY="dummy"), patch.object(
                clv_tracker, "fetch_espn_nfl_odds", return_value=(pd.DataFrame(), "espn")), patch.object(
                propline, "capture", return_value={"saved": 8}) as fetch:
            args = dict(db_path=self.db, with_props=True)
            result = clv_tracker.capture_nfl_odds_snapshot(**args)
            self.assertEqual(result["reception_pairs_saved"], 8)
            clv_tracker.capture_nfl_odds_snapshot(odds_df=pd.DataFrame(), **args)
            clv_tracker.capture_nfl_odds_snapshot(now=NOW, **args)
            self.assertEqual(fetch.call_count, 1)
            fetch.side_effect = ValueError("quota")
            result = clv_tracker.capture_nfl_odds_snapshot(**args)
            self.assertEqual(result["propline"]["error"], "ValueError")

    def test_espn_inferred_prices_never_count_for_profit(self):
        from model.nfl import clv_tracker
        frame = propline.parse([event()], self.db, NOW)
        frame.attrs.update(rows_saved=1, inferred_prices=(True,))
        odds = frame.assign(market_type="spreads", spread_point=-1.5)
        def score(props, **kwargs):
            self.assertTrue(kwargs["capture_receptions"])
            spec = dict(distribution="negbin", mu=4., r=3.)
            out = props.assign(reception_spec=[spec], targets_ewma8=7., prior_games=12.,
                               in_training_population=True, pricing_mode="LIVE_BOOK_ODDS",
                               **distribution_probs(spec, 4.5))
            out.attrs["model_hash"] = "c" * 64
            return out
        ctx = dict(game_meta_by_id={}, injuries_by_team={}, weather_by_game={})
        with patch.object(clv_tracker, "_call_fetch_nfl_player_props", return_value=(frame, "espn")), \
             patch("model.nfl.prop_card.build_prop_slate_context", return_value=ctx), \
             patch.object(clv_tracker, "predict_nfl_props", side_effect=score):
            result = clv_tracker.capture_nfl_odds_snapshot(
                db_path=self.db, odds_df=odds, now=NOW, with_props=True, with_predictions=False)
        self.assertEqual(result["reception_pairs_saved"], 1)
        self.assertEqual(study.report(self.db)["real_quotes"], 0)

    def test_immutable_and_stale(self):
        self.assertEqual(self.save(NOW + timedelta(hours=1)), 1)
        result = study.report(self.db)
        self.assertEqual(result["real_quotes"], 0)
        self.assertEqual(result["capture_log"][0]["inserted"], 1)
        with closing(sqlite3.connect(self.db)) as db:
            for sql in ("DELETE FROM nfl_reception_pairs", "UPDATE nfl_reception_pairs SET line=6"):
                with self.assertRaisesRegex(sqlite3.IntegrityError, "append-only"):
                    db.execute(sql)

    def test_missing_participation_withholds_interval(self):
        self.save()
        saved = study.report(self.db)["audit"][0]
        rows = [dict(saved, week=i+1, actual=3, status="graded", player_id=str(i),
                     base_count_loss=2., shadow_count_loss=1.9) for i in range(12)]
        result = study._summary(rows)
        self.assertLess(result["count_ci95"][1], 0.)
        self.assertLess(result["player_ci95"][1], 0.)
        rows.append(dict(saved, status="unconfirmed participation"))
        incomplete = study._summary(rows)
        self.assertEqual(incomplete["unresolved"], 1)
        self.assertIsNone(incomplete["count_ci95"])
        self.assertIsNone(incomplete["units_ci95"])

    def test_load_fingerprints_the_scored_artifact(self):
        import hashlib
        import joblib
        from model.nfl.prop_predictor import NFLPropPredictor
        folder = Path(self.db).parent
        path = folder / "prop_models.joblib"
        joblib.dump({"bundles": {"Receptions": {"test": 2}}}, path)
        predictor = NFLPropPredictor.load(model_dir=folder, fingerprint=True)
        self.assertEqual(predictor.artifact_hash, hashlib.sha256(path.read_bytes()).hexdigest())
        self.assertEqual(predictor.bundles["Receptions"]["test"], 2)
