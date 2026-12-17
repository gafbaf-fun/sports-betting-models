"""Tests for capturing scored NBA detail-page predictions into the archive.

Pure builder/capture tests use a temp SQLite DB. AppTest runs stub the data
loaders and predictors (counting predictor calls, so a re-predict would fail),
force the archive into a temp DB via session state, and include one AppTest
with no forced path to prove the live DB is never touched under AppTest.
No network, no real data or ledger access.
"""
import os
import sqlite3
import tempfile
import unittest
from unittest.mock import patch

from dashboard.nba_opportunity_capture import (
    build_prop_slate,
    build_slate,
    build_team_slate,
    capture_prop_predictions,
    capture_slate,
    capture_team_predictions,
    prop_candidates,
    slate_fingerprint,
    team_candidates,
)

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
GENERATED_AT = "2099-06-15T12:00:00+00:00"


def _team_preds():
    return [
        {
            "game_id": "g1", "commence_time": "2099-06-15T23:00:00Z",
            "game_date": "2099-06-15", "is_live": False,
            "home_team": "AAA", "away_team": "BBB",
            "home_win_prob": 0.50, "away_win_prob": 0.50,
            "home_raw_win_prob": 0.60, "away_raw_win_prob": 0.40,
            "home_odds": -110, "away_odds": -110,
            "home_market_prob": 110 / 210, "away_market_prob": 110 / 210,
            "home_edge": -0.0238, "away_edge": -0.0238,
            "home_ev": -0.045, "away_ev": -0.045,
            "spread_point": -4.5, "expected_margin": 5.0,
            "home_cover_prob": 0.48, "away_cover_prob": 0.52,
            "home_spread_odds": -110, "away_spread_odds": -115,
            "home_spread_ev": -0.08, "away_spread_ev": -0.01,
            "home_spread_edge": -0.04, "away_spread_edge": 0.0,
        },
        {
            "game_id": "g2-live", "commence_time": "2099-06-15T23:00:00Z",
            "game_date": "2099-06-15", "is_live": True,
            "home_team": "CCC", "away_team": "DDD",
            "home_win_prob": 0.90, "away_win_prob": 0.10,
            "home_odds": -500, "away_odds": 300,
            "home_market_prob": 0.80, "away_market_prob": 0.20,
            "home_edge": 0.10, "away_edge": -0.10,
            "home_ev": 0.12, "away_ev": -0.10,
        },
    ]


def _priced(line, over_odds=-110, under_odds=-110, needs_review=False, **kw):
    row = {
        "line": line,
        "over_prob": 0.59, "under_prob": 0.41,
        "over_raw_prob": 0.68, "under_raw_prob": 0.32,
        "over_novig_prob": 0.50, "under_novig_prob": 0.50,
        "over_market_prob": 110 / 210, "under_market_prob": 110 / 210,
        "over_odds": over_odds, "under_odds": under_odds,
        "over_ev": 0.13, "under_ev": -0.20,
        "best_ev": 0.13,
        "needs_review": needs_review,
        "review_reasons": ["model/market disagreement"] if needs_review else [],
        "predicted_value": 22.0,
        "method": "stub",
    }
    row.update(kw)
    return row


def _prop_pred(**overrides):
    pred = {
        "player_name": "Clean Player", "prop_type": "Points", "line": 20.5,
        "team": "AAA", "opponent": "BBB", "home_team": "AAA", "away_team": "BBB",
        "game_id": "g1", "commence_time": "2099-06-15T23:00:00Z",
        "game_date": "2099-06-15", "predicted_value": 22.0, "method": "stub",
        "over_odds": -110, "under_odds": -110,
        "over_prob": 0.59, "under_prob": 0.41,
        "over_raw_prob": 0.68, "under_raw_prob": 0.32,
        "over_novig_prob": 0.50, "under_novig_prob": 0.50,
        "over_market_prob": 110 / 210, "under_market_prob": 110 / 210,
        "over_ev": 0.13, "under_ev": -0.20,
        "best_ev": 0.13, "needs_review": False,
        "scored_alternates": [
            _priced(21.5),                                   # clean +EV alternate
            _priced(24.5, needs_review=True),                # reviewed alternate
            _priced(19.5, over_odds=-50, over_ev=-0.9,
                    under_ev=-0.9, best_ev=-0.9),            # invalid American over price
        ],
    }
    pred.update(overrides)
    return pred


class TeamBuilderTests(unittest.TestCase):
    def test_pregame_both_sides_captured_even_when_ev_rejected(self):
        cands = team_candidates(_team_preds())
        self.assertEqual(
            [c["selection"] for c in cands],
            ["AAA ML", "BBB ML", "AAA -4.5", "BBB +4.5"],
        )
        ml, spread = cands[0], cands[2]
        self.assertEqual((ml["bet_type"], ml["pick_type"], ml["line"]), ("moneyline", "win", None))
        self.assertAlmostEqual(ml["raw_model_prob"], 0.60)
        self.assertAlmostEqual(ml["novig_market_prob"], 0.50)
        self.assertAlmostEqual(ml["ev"], -0.045)  # rejected odds are still captured
        self.assertEqual((spread["bet_type"], spread["expected_margin"]), ("spread", 5.0))
        self.assertAlmostEqual(spread["ev"], -0.08)

    def test_live_game_is_never_captured(self):
        sels = [c["selection"] for c in team_candidates(_team_preds())]
        self.assertNotIn("CCC ML", sels)
        self.assertNotIn("DDD ML", sels)

    def test_team_injury_context_from_loaded_injuries(self):
        injuries = {
            "AAA": [{"player": "A One", "status": "Questionable"}],
            "BBB": [{"player": "B Two", "status": "Out"}],
        }
        ml = team_candidates(_team_preds()[:1], injuries)[0]
        self.assertIn("AAA GTD: A One (Questionable)", ml["injury_flag"])
        self.assertIn("BBB Out: B Two", ml["injury_note"])
        self.assertEqual(ml["team_injuries"]["BBB"], ["B Two (Out)"])


class PropBuilderTests(unittest.TestCase):
    def test_main_and_every_alternate_side_captured_including_rejected(self):
        candidates, out_players = prop_candidates([_prop_pred()])
        self.assertEqual(out_players, [])
        self.assertEqual(
            [c["selection"] for c in candidates],
            [
                "Clean Player Over 20.5 Points", "Clean Player Under 20.5 Points",
                "Clean Player Over 21.5 Points", "Clean Player Under 21.5 Points",
                "Clean Player Over 24.5 Points", "Clean Player Under 24.5 Points",
                # Over 19.5 carries the invalid American price -50: skipped.
                "Clean Player Under 19.5 Points",
            ],
        )
        reviewed = candidates[4]
        self.assertTrue(reviewed["exclude_from_auto"])
        # The valid-priced under side of that line is still captured
        # even though its EV was rejected.
        rejected = candidates[6]
        self.assertEqual(rejected["pick_type"], "under")
        self.assertEqual(rejected["odds"], -110)
        self.assertAlmostEqual(rejected["ev"], -0.9)

    def test_unpriced_side_skipped_but_priced_side_of_reviewed_line_kept(self):
        candidates, _ = prop_candidates([_prop_pred(
            player_name="Missing Price Player", line=18.5, under_odds=None,
            needs_review=True, scored_alternates=[])])
        self.assertEqual([c["selection"] for c in candidates],
                         ["Missing Price Player Over 18.5 Points"])
        self.assertTrue(candidates[0]["exclude_from_auto"])

    def test_out_player_goes_to_out_players(self):
        candidates, out_players = prop_candidates([_prop_pred(
            player_name="Out Player", injury_status="Out",
            injury_comment="ankle", scored_alternates=[])])
        self.assertEqual(candidates, [])
        self.assertEqual(
            [c["selection"] for c in out_players],
            ["Out Player Over 20.5 Points", "Out Player Under 20.5 Points"],
        )
        self.assertEqual(out_players[0]["injury_status"], "Out")
        self.assertIn("Out Player Out - ankle", out_players[0]["injury_flag"])

    def test_fallback_to_display_alternates_and_dedupe(self):
        pred = _prop_pred()
        alt = _priced(21.5)
        del pred["scored_alternates"]
        pred["ev_alternates"] = [alt]
        pred["review_alternates"] = [dict(alt), _priced(24.5, needs_review=True)]
        candidates, _ = prop_candidates([pred, pred])  # same scored pred twice
        sels = [c["selection"] for c in candidates]
        self.assertEqual(len(sels), len(set(sels)))
        self.assertEqual(sels.count("Clean Player Over 21.5 Points"), 1)
        self.assertIn("Clean Player Over 24.5 Points", sels)


class InvalidAmericanPriceTests(unittest.TestCase):
    """Prices like +50 are not American odds and must never be archived."""

    def test_team_sides_with_invalid_prices_skipped_valid_sides_kept(self):
        pred = dict(_team_preds()[0], home_odds=50, away_odds=100,
                    home_spread_odds=-99, away_spread_odds=-100)
        cands = team_candidates([pred])
        self.assertEqual([c["selection"] for c in cands], ["BBB ML", "BBB +4.5"])
        self.assertEqual([c["odds"] for c in cands], [100, -100])  # +/-100 are valid

    def test_every_invalid_team_price_skipped(self):
        for bad in (50, -50, 0, 99, -99, 1):
            with self.subTest(odds=bad):
                pred = dict(_team_preds()[0], home_odds=bad)
                sels = [c["selection"] for c in team_candidates([pred])]
                self.assertNotIn("AAA ML", sels)
                self.assertIn("BBB ML", sels)

    def test_prop_sides_with_invalid_prices_skipped(self):
        candidates, _ = prop_candidates([_prop_pred(
            player_name="Bad Price Player", over_odds=50, under_odds=-110,
            scored_alternates=[])])
        self.assertEqual([c["selection"] for c in candidates],
                         ["Bad Price Player Under 20.5 Points"])

        candidates, _ = prop_candidates([_prop_pred(
            player_name="Bad Price Player", over_odds=50, under_odds=99,
            scored_alternates=[])])
        self.assertEqual(candidates, [])

        candidates, _ = prop_candidates([_prop_pred(
            player_name="Boundary Player", over_odds=100, under_odds=-100,
            scored_alternates=[])])
        self.assertEqual([c["odds"] for c in candidates], [100, -100])

    def test_invalid_only_slate_never_archives(self):
        pred = dict(_team_preds()[0], home_odds=50, away_odds=-50,
                    home_spread_odds=99, away_spread_odds=-99)
        with patch("model.nba_opportunities.archive_slate") as archive:
            self.assertIsNone(capture_team_predictions([pred], db_path="unused.db"))
        archive.assert_not_called()

    def test_build_and_capture_slate_drop_invalid_prices(self):
        bad = {"game_date": "2099-06-15", "selection": "Bad +50", "odds": 50}
        good = {"game_date": "2099-06-15", "selection": "Good +100", "odds": 100}
        slate = build_slate([bad, good], generated_at=GENERATED_AT)
        self.assertEqual([c["selection"] for c in slate["candidates"]], ["Good +100"])

        manual = {"generated_at": GENERATED_AT, "slate_date": "2099-06-15",
                  "source": "test", "candidates": [bad, good], "out_players": []}
        with patch("model.nba_opportunities.archive_slate") as archive:
            archive.return_value = {"inserted": 1}
            capture_slate(manual)
        archived = archive.call_args.args[0]
        self.assertEqual([c["selection"] for c in archived["candidates"]], ["Good +100"])


class CleanAlternateReviewFlagTests(unittest.TestCase):
    """A clean alternate must not inherit the main line's review flags."""

    def test_clean_alternate_gets_no_main_flags_reviewed_keeps_its_own(self):
        pred = _prop_pred(
            needs_review=True, review_flags=["main flag"],
            minutes_flags=["main minutes"], review_reasons=["main reason"],
            scored_alternates=[
                _priced(21.5),  # clean alternate, no review_flags of its own
                _priced(24.5, needs_review=True, review_flags=["alt flag"]),
            ])
        candidates, _ = prop_candidates([pred])
        by_sel = {c["selection"]: c for c in candidates}

        main = by_sel["Clean Player Over 20.5 Points"]
        self.assertEqual(main["prop_flags"], ["main flag"])
        self.assertTrue(main["exclude_from_auto"])
        self.assertEqual(main["exclude_reason"], "main reason")

        clean = by_sel["Clean Player Over 21.5 Points"]
        self.assertEqual(clean["prop_flags"], [])
        self.assertFalse(clean["exclude_from_auto"])
        self.assertIsNone(clean["exclude_reason"])

        reviewed = by_sel["Clean Player Over 24.5 Points"]
        self.assertEqual(reviewed["prop_flags"], ["alt flag"])
        self.assertTrue(reviewed["exclude_from_auto"])
        self.assertEqual(reviewed["exclude_reason"], "model/market disagreement")

    def test_alternate_without_review_keys_does_not_inherit_main_review_state(self):
        alt = _priced(21.5)
        del alt["needs_review"]
        pred = _prop_pred(
            needs_review=True, review_flags=["main flag"],
            review_reasons=["main reason"], scored_alternates=[alt])
        candidates, _ = prop_candidates([pred])
        by_sel = {c["selection"]: c for c in candidates}
        clean = by_sel["Clean Player Over 21.5 Points"]
        self.assertEqual(clean["prop_flags"], [])
        self.assertFalse(clean["exclude_from_auto"])
        self.assertIsNone(clean["exclude_reason"])

    def test_main_legacy_minutes_flags_fallback_not_shared_with_alternate(self):
        pred = _prop_pred(minutes_flags=["main minutes"],
                          scored_alternates=[_priced(21.5)])
        candidates, _ = prop_candidates([pred])
        by_sel = {c["selection"]: c for c in candidates}
        self.assertEqual(by_sel["Clean Player Over 20.5 Points"]["prop_flags"],
                         ["main minutes"])
        self.assertEqual(by_sel["Clean Player Over 21.5 Points"]["prop_flags"], [])


class CaptureTests(unittest.TestCase):
    def test_capture_calls_archive_slate_with_no_card(self):
        slate = build_team_slate(_team_preds(), generated_at=GENERATED_AT)
        with patch("model.nba_opportunities.archive_slate") as archive:
            archive.return_value = {"inserted": 4}
            capture_slate(slate)
        archive.assert_called_once_with(slate)
        self.assertNotIn("card", archive.call_args.kwargs)

        with patch("model.nba_opportunities.archive_slate") as archive:
            capture_slate(slate, db_path="some.db")
        archive.assert_called_once_with(slate, db_path="some.db")

    def test_empty_slate_never_archives(self):
        with patch("model.nba_opportunities.archive_slate") as archive:
            self.assertIsNone(capture_slate(build_team_slate([], generated_at=GENERATED_AT)))
            self.assertIsNone(capture_team_predictions([], db_path="unused.db"))
        archive.assert_not_called()

    def test_archive_to_temp_db_is_idempotent_and_cardless(self):
        with tempfile.TemporaryDirectory() as td:
            db = os.path.join(td, "history.db")
            slate = build_team_slate(_team_preds(), generated_at=GENERATED_AT)
            first = capture_slate(slate, db_path=db)
            second = capture_slate(slate, db_path=db)
            self.assertEqual((first["inserted"], second["inserted"]), (4, 0))
            self.assertEqual(second["duplicates"], 4)

            result = capture_prop_predictions(
                [_prop_pred(), _prop_pred(player_name="Out Player", injury_status="Out",
                                          scored_alternates=[])],
                db_path=db, generated_at=GENERATED_AT)
            self.assertEqual(result["inserted"], 9)  # 7 candidates + 2 out-player sides

            conn = sqlite3.connect(db)
            conn.row_factory = sqlite3.Row
            rows = [dict(r) for r in conn.execute("SELECT * FROM nba_opportunities")]
            conn.close()
            self.assertEqual(len(rows), 13)
            self.assertTrue(all(r["card_picked"] == 0 and r["card_official"] == 0 for r in rows))
            by_sel = {r["selection"]: r for r in rows}
            self.assertEqual(by_sel["Out Player Over 20.5 Points"]["candidate_source"], "out_player")
            self.assertEqual(by_sel["Out Player Over 20.5 Points"]["is_out_player"], 1)
            # The invalid -50 American price is never archived.
            self.assertNotIn("Clean Player Over 19.5 Points", by_sel)
            self.assertEqual(by_sel["Clean Player Under 19.5 Points"]["odds"], -110)

    def test_fingerprint_ignores_generated_at_only(self):
        slate = build_team_slate(_team_preds(), generated_at=GENERATED_AT)
        later = dict(slate, generated_at="2099-06-16T12:00:00+00:00")
        self.assertEqual(slate_fingerprint(slate), slate_fingerprint(later))
        moved = build_team_slate(_team_preds(), generated_at=GENERATED_AT)
        moved["candidates"][0] = dict(moved["candidates"][0], odds=-120)
        self.assertNotEqual(slate_fingerprint(slate), slate_fingerprint(moved))


def _apptest():
    try:
        from streamlit.testing.v1 import AppTest
    except Exception as e:  # pragma: no cover
        raise unittest.SkipTest(f"AppTest unavailable: {e}")
    return AppTest


def _sport_stubs():
    """AppTest script prefix stubbing the page-level data loaders."""
    return f"""
import sys
sys.path.insert(0, {REPO!r})
import streamlit as st
import dashboard.app as app
import model.predictor as predictor_mod
app._get_active_sport = lambda: "nba"
app.load_slate_injuries = lambda: {{}}
"""


class PropPageCaptureAppTest(unittest.TestCase):
    def test_archives_rejected_main_alternates_and_out_player_once(self):
        AppTest = _apptest()
        with tempfile.TemporaryDirectory() as td:
            db = os.path.join(td, "history.db")
            count_path = os.path.join(td, "predict_calls.txt")
            script_path = os.path.join(td, "script.py")
            script = _sport_stubs() + f"""
st.session_state["nba_opportunities_db_path"] = {db!r}
app.has_tipped_off = lambda _t: False

PROPS = __import__("pandas").DataFrame([
    {{"game_id": "g1", "player_name": "Clean Player", "team": "AAA", "prop_type": "Points",
      "line": 20.5, "over_price": -110, "under_price": -110, "commence_time": "2099-06-15T23:00:00Z",
      "home_team": "AAA", "away_team": "BBB",
      "alternates": [{{"line": 21.5, "over_price": -110, "under_price": -110}},
                     {{"line": 24.5, "over_price": -110, "under_price": -110}},
                     {{"line": 19.5, "over_price": -110, "under_price": -110}}]}},
    {{"game_id": "g1", "player_name": "Rejected Player", "team": "AAA", "prop_type": "Points",
      "line": 15.5, "over_price": -110, "under_price": -110, "commence_time": "2099-06-15T23:00:00Z",
      "home_team": "AAA", "away_team": "BBB", "alternates": []}},
    {{"game_id": "g1", "player_name": "Out Player", "team": "BBB", "prop_type": "Points",
      "line": 10.5, "over_price": -110, "under_price": -110, "commence_time": "2099-06-15T23:00:00Z",
      "home_team": "AAA", "away_team": "BBB", "alternates": []}},
    {{"game_id": "g1", "player_name": "Missing Price Player", "team": "AAA", "prop_type": "Points",
      "line": 18.5, "over_price": -110, "under_price": None, "commence_time": "2099-06-15T23:00:00Z",
      "home_team": "AAA", "away_team": "BBB", "alternates": []}},
])
app.load_player_props_data = lambda: (PROPS, __import__("pandas").DataFrame(), __import__("pandas").DataFrame(), "ESPN Free")
app.get_player_injury_status = lambda name="", *a, **k: ({{"status": "Out", "comment": "ankle"}} if name == "Out Player" else None)

class StubPredictor:
    def load_player_stats(self, df):
        pass

predictor_mod.PlayerStatPredictor = StubPredictor
PREDS = {{
    ("Clean Player", 20.5): (0.68, 0.32, -110, -110),
    ("Clean Player", 21.5): (0.69, 0.31, -110, -110),
    ("Clean Player", 24.5): (0.80, 0.20, -110, -110),
    ("Clean Player", 19.5): (0.50, 0.50, -110, -110),
    ("Rejected Player", 15.5): (0.50, 0.50, -110, -110),
    ("Out Player", 10.5): (0.68, 0.32, -110, -110),
    ("Missing Price Player", 18.5): (0.60, 0.40, -110, None),
}}

def fake_predict(player_name=None, prop_type=None, line=None, **kwargs):
    with open({count_path!r}, "a") as fh:
        fh.write("call\\n")
    over, under, op, up = PREDS[(player_name, float(line))]
    return {{
        "player_name": player_name, "prop_type": prop_type, "line": line,
        "predicted_value": float(line) + 1.5, "over_prob": over, "under_prob": under,
        "over_odds": op, "under_odds": up, "best_odds": op,
        "over_market_prob": 0.5, "under_market_prob": 0.5,
        "over_ev": 0.0, "under_ev": 0.0, "recommendation": "PASS", "best_ev": 0.0,
        "edge": 0.0, "method": "stub",
    }}

predictor_mod.predict_player_prop = fake_predict
app.page_player_props()
"""
            with open(script_path, "w", encoding="utf-8") as fh:
                fh.write(script)
            import dashboard.app as _app
            import model.predictor as _pred

            saved = (
                _pred.predict_player_prop, _pred.PlayerStatPredictor,
                _app._get_active_sport, _app.load_slate_injuries, _app.has_tipped_off,
                _app.load_player_props_data, _app.get_player_injury_status,
            )
            try:
                at = AppTest.from_file(script_path, default_timeout=90).run()
                self.assertEqual([str(e.value) for e in at.exception], [])

                # 7 scored lines (4 mains + 3 alternates): the capture hook must
                # not re-predict, so exactly one predict call per scored line.
                with open(count_path) as fh:
                    self.assertEqual(len(fh.readlines()), 7)

                def rows_now():
                    conn = sqlite3.connect(db)
                    conn.row_factory = sqlite3.Row
                    got = [dict(r) for r in conn.execute("SELECT * FROM nba_opportunities")]
                    conn.close()
                    return got

                rows = rows_now()
                self.assertEqual(len(rows), 13)
                self.assertTrue(all(r["card_picked"] == 0 and r["card_official"] == 0 for r in rows))
                sels = {r["selection"] for r in rows}
                # Below-threshold main and rejected alternate are captured too.
                self.assertIn("Rejected Player Over 15.5 Points", sels)
                self.assertIn("Clean Player Over 19.5 Points", sels)
                self.assertIn("Clean Player Under 24.5 Points", sels)  # reviewed alternate
                self.assertIn("Missing Price Player Over 18.5 Points", sels)
                self.assertNotIn("Missing Price Player Under 18.5 Points", sels)  # never priced
                out_row = next(r for r in rows if r["selection"] == "Out Player Over 10.5 Points")
                self.assertEqual(out_row["candidate_source"], "out_player")

                # A Streamlit rerun re-scores for display but must not duplicate the archive.
                at.run()
                self.assertEqual([str(e.value) for e in at.exception], [])
                self.assertEqual(len(rows_now()), 13)
            finally:
                (_pred.predict_player_prop, _pred.PlayerStatPredictor,
                 _app._get_active_sport, _app.load_slate_injuries, _app.has_tipped_off,
                 _app.load_player_props_data, _app.get_player_injury_status) = saved


class TeamPageCaptureAppTest(unittest.TestCase):
    def test_archives_pregame_team_sides_once(self):
        AppTest = _apptest()
        with tempfile.TemporaryDirectory() as td:
            db = os.path.join(td, "history.db")
            count_path = os.path.join(td, "predict_calls.txt")
            script_path = os.path.join(td, "script.py")
            script = _sport_stubs() + f"""
st.session_state["nba_opportunities_db_path"] = {db!r}
pd = __import__("pandas")
ODDS = pd.DataFrame([
    {{"game_id": "g1", "market_type": "h2h", "home_team": "AAA", "away_team": "BBB",
      "commence_time": "2099-06-15T23:00:00Z", "home_price": -110, "away_price": -110, "spread_point": None}},
    {{"game_id": "g1", "market_type": "spreads", "home_team": "AAA", "away_team": "BBB",
      "commence_time": "2099-06-15T23:00:00Z", "home_price": -110, "away_price": -110, "spread_point": -4.5}},
    {{"game_id": "g2", "market_type": "h2h", "home_team": "CCC", "away_team": "DDD",
      "commence_time": "2020-01-01T23:00:00Z", "home_price": -500, "away_price": 300, "spread_point": None}},
])
app.load_team_data = lambda: (pd.DataFrame(), ODDS, "ESPN Free")

def fake_predict_game(home, away, *a, **k):
    with open({count_path!r}, "a") as fh:
        fh.write("game\\n")
    return {{"home_win_prob": 0.50, "away_win_prob": 0.50, "method": "stub"}}

def fake_predict_spread(home, away, point, *a, **k):
    with open({count_path!r}, "a") as fh:
        fh.write("spread\\n")
    return {{"home_cover_prob": 0.48, "away_cover_prob": 0.52, "expected_margin": 5.0, "method": "stub"}}

predictor_mod.predict_game = fake_predict_game
predictor_mod.predict_spread = fake_predict_spread
app.page_team_bets()
"""
            with open(script_path, "w", encoding="utf-8") as fh:
                fh.write(script)
            import dashboard.app as _app
            import model.predictor as _pred

            saved = (
                _pred.predict_game, _pred.predict_spread,
                _app._get_active_sport, _app.load_slate_injuries, _app.load_team_data,
            )
            try:
                at = AppTest.from_file(script_path, default_timeout=90).run()
                self.assertEqual([str(e.value) for e in at.exception], [])

                with open(count_path) as fh:
                    calls = fh.readlines()
                # One game prediction per game + one spread: capture adds none.
                self.assertEqual(calls.count("game\n"), 2)
                self.assertEqual(calls.count("spread\n"), 1)

                def rows_now():
                    conn = sqlite3.connect(db)
                    conn.row_factory = sqlite3.Row
                    got = [dict(r) for r in conn.execute("SELECT * FROM nba_opportunities")]
                    conn.close()
                    return got

                rows = rows_now()
                self.assertEqual({r["selection"] for r in rows},
                                 {"AAA ML", "BBB ML", "AAA -4.5", "BBB +4.5"})
                self.assertTrue(all(r["card_picked"] == 0 and r["card_official"] == 0 for r in rows))
                self.assertTrue(all(r["ev"] < 0 for r in rows))  # rejected odds captured

                at.run()
                self.assertEqual([str(e.value) for e in at.exception], [])
                self.assertEqual(len(rows_now()), 4)  # rerun does not duplicate
            finally:
                (_pred.predict_game, _pred.predict_spread,
                 _app._get_active_sport, _app.load_slate_injuries, _app.load_team_data) = saved


class AppTestIsolationTests(unittest.TestCase):
    def test_apptest_without_forced_db_never_archives(self):
        AppTest = _apptest()
        with tempfile.TemporaryDirectory() as td:
            marker = os.path.join(td, "archive_called.txt")
            script_path = os.path.join(td, "script.py")
            script = _sport_stubs() + f"""
import os as _os
_os.environ.pop("NBA_OPPORTUNITIES_DB_PATH", None)
import model.nba_opportunities as opp_mod

def _boom(*a, **k):
    with open({marker!r}, "w") as fh:
        fh.write("called")
    raise AssertionError("archive_slate must not run under AppTest without a forced DB")

opp_mod.archive_slate = _boom
app.has_tipped_off = lambda _t: False
pd = __import__("pandas")
PROPS = pd.DataFrame([
    {{"game_id": "g1", "player_name": "Clean Player", "team": "AAA", "prop_type": "Points",
      "line": 20.5, "over_price": -110, "under_price": -110, "commence_time": "2099-06-15T23:00:00Z",
      "home_team": "AAA", "away_team": "BBB", "alternates": []}},
])
app.load_player_props_data = lambda: (PROPS, pd.DataFrame(), pd.DataFrame(), "ESPN Free")
app.get_player_injury_status = lambda *a, **k: None

class StubPredictor:
    def load_player_stats(self, df):
        pass

predictor_mod.PlayerStatPredictor = StubPredictor

def fake_predict(player_name=None, prop_type=None, line=None, **kwargs):
    return {{"player_name": player_name, "prop_type": prop_type, "line": line,
            "predicted_value": 22.0, "over_prob": 0.68, "under_prob": 0.32,
            "over_odds": -110, "under_odds": -110, "best_odds": -110,
            "over_market_prob": 0.5, "under_market_prob": 0.5,
            "over_ev": 0.2, "under_ev": -0.1, "recommendation": "OVER", "best_ev": 0.2,
            "edge": 0.1, "method": "stub"}}

predictor_mod.predict_player_prop = fake_predict
app.page_player_props()
"""
            with open(script_path, "w", encoding="utf-8") as fh:
                fh.write(script)
            # AppTest scripts run in-process: restore every stubbed attribute.
            import dashboard.app as _app
            import model.nba_opportunities as _opp
            import model.predictor as _pred

            saved = (
                _opp.archive_slate, _pred.predict_player_prop, _pred.PlayerStatPredictor,
                _app._get_active_sport, _app.load_slate_injuries, _app.has_tipped_off,
                _app.load_player_props_data, _app.get_player_injury_status,
            )
            try:
                at = AppTest.from_file(script_path, default_timeout=90).run()
                self.assertEqual([str(e.value) for e in at.exception], [])
            finally:
                (_opp.archive_slate, _pred.predict_player_prop, _pred.PlayerStatPredictor,
                 _app._get_active_sport, _app.load_slate_injuries, _app.has_tipped_off,
                 _app.load_player_props_data, _app.get_player_injury_status) = saved
            self.assertFalse(os.path.exists(marker))


if __name__ == "__main__":
    unittest.main()
