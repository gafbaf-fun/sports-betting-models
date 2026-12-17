"""Isolated tests for the NFL Player Props dashboard page (Phase 2, Milestone 4).

Hermetic by construction: temp ledger/slate paths, mocked ESPN scoring and
mocked ledger writes. Nothing here touches data/account.json,
data/bet_tracker.json, the SQLite DBs, dashboard prefs, or data/models/.
"""
from datetime import datetime, timedelta, timezone
import json
import os
import tempfile
import unittest
from unittest.mock import patch

from dashboard import nfl_views
from model import ai_analyst
from model import daily_bet_tracker

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
_ORIGINAL_PROPS_CACHE_FN = nfl_views._get_scored_nfl_props_cached
_ORIGINAL_AI_FNS = {
    name: getattr(ai_analyst, name)
    for name in ("get_public_analyst_status", "get_analyst_status",
                 "generate_slate_briefing", "scout_matchup", "ask_betting_analyst")
}
_ORIGINAL_NFL_VIEW_FNS = {
    name: getattr(nfl_views, name)
    for name in ("load_nfl_scored_slate", "score_nfl_slate", "assemble_nfl_prop_card",
                 "save_nfl_scored_props", "log_nfl_prop_bet",
                 "_score_nfl_props_live_cached", "_assemble_nfl_prop_card_cached",
                 "_get_nfl_prop_card_cached")
}
_ORIGINAL_PATHS = (nfl_views.NFL_SCORED_PROPS_PATH, daily_bet_tracker.TRACKER_PATH)
FUTURE = (datetime.now(timezone.utc) + timedelta(days=9)).replace(microsecond=0)
FUTURE_ISO = FUTURE.isoformat().replace("+00:00", "Z")


def _lean(**overrides):
    row = {
        "game_id": "2026_15_NYJ_BUF",
        "nfl_game_id": "2026_15_NYJ_BUF",
        "season": 2026,
        "week": 15,
        "commence_time": FUTURE_ISO,
        "matchup": "NYJ @ BUF",
        "player_name": "Josh Allen",
        "team": "BUF",
        "opponent": "NYJ",
        "prop_type": "Passing Yards",
        "line": 245.5,
        "display_line": "245.5",
        "is_alternate": False,
        "over_only": False,
        "side": "over",
        "selection": "Josh Allen Over 245.5 Passing Yards",
        "model_prob": 0.58,
        "p_over": 0.58,
        "p_under": 0.40,
        "p_push": 0.02,
        "fair_over_odds": -130,
        "fair_under_odds": 110,
        "odds": -115,
        "over_price": -115,
        "under_price": -115,
        "ev": 0.07,
        "over_ev": 0.07,
        "under_ev": -0.04,
        "pricing_mode": "ESTIMATED_MAIN_ODDS",
        "pricing_badge": "[EST -115]",
        "model_status": "INFORMATIONAL-ONLY",
        "is_informational": True,
        "odds_estimated": True,
        "injury_status": "Questionable",
        "bookmaker": "ESPN",
        "proj_mean": 252.3,
        "proj_median": 248.0,
    }
    row.update(overrides)
    return row


def _fair(**overrides):
    row = _lean(
        player_name="James Cook",
        prop_type="Rushing Yards",
        line=65.5,
        display_line="65.5",
        selection="James Cook Over 65.5 Rushing Yards",
        model_prob=0.53,
        p_over=0.53,
        p_under=0.47,
        fair_over_odds=-106,
        odds=-106,
        ev=None,
        over_ev=None,
        under_ev=None,
        pricing_mode="FAIR_ODDS_ONLY",
        pricing_badge="[FAIR ODDS ONLY]",
        odds_estimated=True,
        injury_status=None,
        target_odds=-105,
    )
    row.update(overrides)
    return row


def _fake_card():
    lean = _lean()
    rung_main = dict(lean)
    rung_alt = _lean(
        line=275.5, display_line="275.5", is_alternate=True,
        p_over=0.41, model_prob=0.41, fair_over_odds=144, ev=0.02, over_ev=0.02,
    )
    return {
        "sport": "nfl",
        "season": 2026,
        "week": 15,
        "source": "test-espn",
        "go_live_markets": {"Passing Yards": "INFORMATIONAL-ONLY"},
        "informational_only": True,
        "go_live_banner": "CALIBRATED / INFORMATIONAL-ONLY — no prop market is GO-LIVE.",
        "live_games_skipped": [],
        "actionable_picks": [],
        "priced_leans": [lean],
        "fair_odds_shopping": [_fair()],
        "passed_over": [{"selection": "Passed Player", "reason": "filtered"}],
        "ladders": [{
            "game_id": "2026_15_NYJ_BUF",
            "matchup": "NYJ @ BUF",
            "commence_time": FUTURE_ISO,
            "player_name": "Josh Allen",
            "team": "BUF",
            "opponent": "NYJ",
            "prop_type": "Passing Yards",
            "proj_mean": 252.3,
            "proj_median": 248.0,
            "main_line": rung_main,
            "rungs": [rung_main, rung_alt],
        }],
    }


def _ledger_bets():
    return [
        {"bet_id": "p1", "sport": "nfl", "bet_type": "player_prop",
         "season": 2026, "week": 15, "stake": 20.0, "status": "PENDING"},
        {"bet_id": "p2", "sport": "NFL", "bet_type": "player_prop",
         "game_id": "2026_15_KC_BUF", "stake": 5.0, "status": "WIN"},
        {"bet_id": "p3", "sport": "nfl", "bet_type": "player_prop",
         "season": 2026, "week": 14, "stake": 99.0, "status": "PENDING"},
        {"bet_id": "n1", "sport": "nba", "bet_type": "player_prop",
         "season": 2026, "week": 15, "stake": 50.0, "status": "PENDING"},
        {"bet_id": "t1", "sport": "nfl", "bet_type": "moneyline",
         "season": 2026, "week": 15, "stake": 30.0, "status": "PENDING"},
        {"bet_id": "p4", "sport": "nfl", "bet_type": "player_prop",
         "season": 2025, "week": 15, "stake": 77.0, "status": "PENDING"},
    ]


class TestPropRowHelpers(unittest.TestCase):
    def test_format_row_shows_est_fair_and_badges(self):
        est = nfl_views.format_nfl_prop_row(_lean())
        self.assertEqual(est["Player"], "Josh Allen")
        self.assertEqual(est["Team vs Opp"], "BUF vs NYJ")
        self.assertEqual(est["Prop Type"], "Passing Yards")
        self.assertEqual(est["Line"], "245.5")
        self.assertEqual(est["Side"], "Over")
        self.assertEqual(est["Model Prob"], "58.0%")
        self.assertIn("-130", est["Fair Odds"])
        self.assertIn("-115 (est.)", est["Book Odds"])
        self.assertEqual(est["EV"], "+7.0%")
        self.assertIn("INFO-ONLY", est["Badges"])
        self.assertIn("Est. odds", est["Badges"])
        self.assertIn("Questionable", est["Badges"])

        fair = nfl_views.format_nfl_prop_row(_fair())
        self.assertEqual(fair["Book Odds"], "—")
        self.assertIn("[FAIR ODDS ONLY]", fair["Badges"])
        self.assertIn("INFO-ONLY", fair["Badges"])

        atd = nfl_views.format_nfl_prop_row(_lean(
            prop_type="Anytime TD", over_only=True, side="over",
            p_over=0.45, model_prob=0.45, injury_status=None,
        ))
        self.assertIn("Over-only", atd["Badges"])

    def test_badges_skip_healthy_injury_and_go_live(self):
        live = _lean(model_status="GO-LIVE", is_informational=False,
                     pricing_mode="LIVE_BOOK_ODDS", pricing_badge="[LIVE -115]",
                     odds_estimated=False, injury_status="Active")
        badges = nfl_views.nfl_prop_badges(live)
        self.assertNotIn("INFO-ONLY", badges)
        self.assertNotIn("Est. odds", badges)
        self.assertNotIn("Active", badges)

    def test_sort_and_filter(self):
        rows = [
            _lean(player_name="Low Ev", ev=0.01, over_ev=0.01),
            _lean(player_name="High Ev", ev=0.12, over_ev=0.12),
            _fair(),
            _lean(player_name="Other Game", ev=0.09, over_ev=0.09,
                  matchup="KC @ DEN", team="DEN", opponent="KC", injury_status=None),
            _lean(player_name="Rush", ev=0.05, over_ev=0.05,
                  prop_type="Rushing Yards", injury_status=None),
        ]
        ordered = nfl_views.sort_nfl_prop_rows(rows)
        self.assertEqual(ordered[0]["player_name"], "High Ev")
        self.assertEqual(ordered[1]["player_name"], "Other Game")
        self.assertIsNone(nfl_views._prop_ev_value(ordered[-1]))  # unpriced fair row last

        by_type = nfl_views.filter_nfl_prop_rows(rows, prop_types=["Rushing Yards"])
        self.assertEqual({r["player_name"] for r in by_type}, {"James Cook", "Rush"})

        by_game = nfl_views.filter_nfl_prop_rows(rows, game="KC @ DEN")
        self.assertEqual([r["player_name"] for r in by_game], ["Other Game"])

        by_ev = nfl_views.filter_nfl_prop_rows(rows, min_ev=0.06)
        self.assertEqual({r["player_name"] for r in by_ev}, {"High Ev", "Other Game"})

        # Hide-questionable drops only the Questionable rows.
        visible = nfl_views.filter_nfl_prop_rows(rows, hide_questionable=True)
        self.assertNotIn("Josh Allen", {r["player_name"] for r in visible})
        self.assertIn("James Cook", {r["player_name"] for r in visible})

    def test_alt_ladder_rows(self):
        ladder = _fake_card()["ladders"][0]
        rows = nfl_views.format_alt_line_ladder_rows(ladder)
        self.assertEqual([r["Line"] for r in rows], ["245.5", "275.5"])
        self.assertEqual(rows[0]["P(Over)"], "58.0%")
        self.assertIn("-115 (est.)", rows[0]["Book Odds"])


class TestExistingWeekStake(unittest.TestCase):
    def test_compute_from_bets(self):
        self.assertEqual(
            nfl_views.compute_nfl_prop_week_stake(_ledger_bets(), 2026, 15), 25.0,
        )
        self.assertEqual(
            nfl_views.compute_nfl_prop_week_stake(_ledger_bets(), 2026, 14), 99.0,
        )
        self.assertEqual(nfl_views.compute_nfl_prop_week_stake([], 2026, 15), 0.0)
        self.assertEqual(nfl_views.compute_nfl_prop_week_stake(_ledger_bets(), None, 15), 0.0)
        self.assertEqual(nfl_views.compute_nfl_prop_week_stake(None, 2026, 15), 0.0)

    def test_load_from_temp_ledger(self):
        with tempfile.TemporaryDirectory() as td:
            path = os.path.join(td, "bet_tracker.json")
            with open(path, "w", encoding="utf-8") as handle:
                json.dump({"bets": _ledger_bets()}, handle)
            with patch.object(daily_bet_tracker, "TRACKER_PATH", path):
                self.assertEqual(
                    nfl_views.load_existing_nfl_prop_week_stake(2026, 15), 25.0,
                )
            with patch.object(daily_bet_tracker, "TRACKER_PATH", os.path.join(td, "missing.json")):
                self.assertEqual(
                    nfl_views.load_existing_nfl_prop_week_stake(2026, 15), 0.0,
                )


class TestSavedSlateLoader(unittest.TestCase):
    def test_fresh_stale_corrupt_and_missing(self):
        now = datetime(2026, 12, 10, 18, 0, tzinfo=timezone.utc)
        with tempfile.TemporaryDirectory() as td:
            path = os.path.join(td, "nfl_scored_props.json")
            self.assertIsNone(nfl_views._load_saved_nfl_props_slate(path=path, now=now))

            fresh = {"generated_at": "2026-12-10T17:45:00+00:00", "props": []}
            with open(path, "w", encoding="utf-8") as handle:
                json.dump(fresh, handle)
            self.assertEqual(nfl_views._load_saved_nfl_props_slate(path=path, now=now), fresh)

            stale = {"generated_at": "2026-12-10T10:00:00+00:00", "props": []}
            with open(path, "w", encoding="utf-8") as handle:
                json.dump(stale, handle)
            self.assertIsNone(nfl_views._load_saved_nfl_props_slate(path=path, now=now))
            self.assertEqual(
                nfl_views._load_saved_nfl_props_slate(path=path, now=now, allow_stale=True),
                stale,
            )

            with open(path, "w", encoding="utf-8") as handle:
                handle.write("{not json")
            self.assertIsNone(nfl_views._load_saved_nfl_props_slate(path=path, now=now))
            self.assertIsNone(
                nfl_views._load_saved_nfl_props_slate(path=path, now=now, allow_stale=True),
            )


class TestLogHandler(unittest.TestCase):
    def test_passes_bankroll_odds_and_book_explicitly(self):
        record = {"selection": "Josh Allen Over 245.5 Passing Yards", "stake": 15.0, "odds": -120}
        with patch.object(nfl_views, "build_nfl_prop_bet_record", return_value=record) as build, \
                patch.object(nfl_views, "log_nfl_prop_bet", return_value=True) as log:
            ok, message = nfl_views.log_nfl_prop_from_row(
                _lean(), 15.0, 200.0, odds=-120, bookmaker="DraftKings", side="over",
            )
        self.assertTrue(ok)
        self.assertIn("Logged", message)
        self.assertEqual(build.call_args.kwargs["odds"], -120)
        self.assertEqual(build.call_args.kwargs["bookmaker"], "DraftKings")
        self.assertEqual(build.call_args.kwargs["side"], "over")
        self.assertEqual(log.call_args.kwargs["bankroll"], 200.0)
        self.assertIs(log.call_args.args[0], record)

    def test_value_error_surfaces_without_crashing(self):
        with patch.object(nfl_views, "build_nfl_prop_bet_record",
                          return_value={"selection": "X", "stake": 15.0}) as build, \
                patch.object(nfl_views, "log_nfl_prop_bet",
                             side_effect=ValueError(
                                 "Weekly NFL prop exposure would exceed cap: $25.00 + $15.00 > $50.00"
                             )):
            ok, message = nfl_views.log_nfl_prop_from_row(_lean(), 15.0, 200.0, odds=-110)
        self.assertFalse(ok)
        self.assertIn("exceed cap", message)

        with patch.object(nfl_views, "build_nfl_prop_bet_record",
                          side_effect=ValueError("Manual odds required for estimated or fair pricing")):
            ok, message = nfl_views.log_nfl_prop_from_row(_lean(), 15.0, 200.0)
        self.assertFalse(ok)
        self.assertIn("Manual odds required", message)

    def test_missing_bankroll_does_not_call_log(self):
        with patch.object(nfl_views, "log_nfl_prop_bet") as log:
            ok, message = nfl_views.log_nfl_prop_from_row(_lean(), 15.0, None, odds=-110)
        self.assertFalse(ok)
        self.assertIn("Account balance is not set", message)
        log.assert_not_called()


class TestAnalystPropContext(unittest.TestCase):
    def setUp(self):
        # Earlier AppTest suites stub ai_analyst functions in-process and do
        # not restore them; re-pin the real functions captured at import.
        for _name, _fn in _ORIGINAL_AI_FNS.items():
            setattr(ai_analyst, _name, _fn)

    def tearDown(self):
        for _name, _fn in _ORIGINAL_AI_FNS.items():
            setattr(ai_analyst, _name, _fn)

    def test_builder_labels_sorts_and_limits(self):
        rows = [
            _lean(player_name="Low", ev=0.01),
            _lean(player_name="High", ev=0.15),
            _fair(player_name="Fair Guy"),
        ]
        text = ai_analyst.build_nfl_prop_context({"priced_leans": rows}, limit=2)
        lines = text.splitlines()
        self.assertIn("INFORMATIONAL-ONLY", lines[0])
        self.assertIn("unvalidated", lines[0])
        self.assertEqual(len(lines), 3)  # header + 2 rows (limit enforced)
        self.assertIn("High", lines[1])
        self.assertIn("fair odds -130", lines[1])
        self.assertIn("[INFO-ONLY]", lines[1])
        self.assertNotIn("Fair Guy", text)  # unpriced fair row sorts after priced leans

        one = ai_analyst.build_nfl_prop_context(rows, limit=10)
        self.assertIn("Fair Guy", one)
        self.assertIn("[INFO-ONLY]", one)
        self.assertEqual(ai_analyst.build_nfl_prop_context(None), "")
        self.assertEqual(ai_analyst.build_nfl_prop_context({}), "")

    def test_builder_truncates_within_max_chars(self):
        rows = [_lean(player_name=f"A Very Long Player Name Number {i} With Extra Text", ev=0.1 - i * 0.001)
                for i in range(10)]
        text = ai_analyst.build_nfl_prop_context(rows, limit=10, max_chars=400)
        self.assertLessEqual(len(text), 400)
        self.assertTrue(text.startswith("NFL Player Props (INFORMATIONAL-ONLY"))
        self.assertIn("INFO-ONLY", text)

    def test_briefing_includes_prop_context_only_when_given(self):
        fake = {"text": "ok", "citations": [], "interaction_id": "x"}
        with patch.object(ai_analyst, "_run_public_interaction", return_value=fake) as run:
            ai_analyst.generate_slate_briefing(
                [], [], use_google_search=False, sport="nfl",
                player_prop_context={"priced_leans": [_lean()]},
            )
            ai_analyst.generate_slate_briefing([], [], use_google_search=False, sport="nfl")
        with_props = run.call_args_list[0].args[0]
        without = run.call_args_list[1].args[0]
        self.assertIn("Josh Allen", with_props)
        self.assertIn("INFO-ONLY", with_props)
        self.assertIn("informational/unvalidated only", with_props)
        self.assertNotIn("Josh Allen", without)
        self.assertIn("Moneyline +EV Bets: None above threshold.", without)

    def test_ask_includes_prop_context_once_not_on_followups(self):
        fake = {"text": "ok", "citations": [], "interaction_id": "x"}
        with patch.object(ai_analyst, "_run_public_interaction", return_value=fake) as run:
            ai_analyst.ask_betting_analyst(
                "Any prop traps?", sport="nfl", player_prop_context=[_lean()],
            )
            # Follow-ups must not re-prepend the prop block every turn.
            ai_analyst.ask_betting_analyst(
                "Any prop traps?", previous_interaction_id="prev", sport="nfl",
                player_prop_context=[_lean()],
            )
            # NBA ignores NFL prop context entirely.
            ai_analyst.ask_betting_analyst(
                "Any prop traps?", sport="nba", player_prop_context=[_lean()],
            )
        self.assertIn("Josh Allen", run.call_args_list[0].args[0])
        self.assertIn("[INFO-ONLY]", run.call_args_list[0].args[0])
        self.assertEqual(run.call_args_list[1].args[0], "Any prop traps?")
        self.assertNotIn("Josh Allen", run.call_args_list[2].args[0])


def _apptest():
    try:
        from streamlit.testing.v1 import AppTest
        return AppTest
    except Exception as exc:  # pragma: no cover
        raise unittest.SkipTest(f"AppTest unavailable: {exc}")


def _markdown(at):
    parts = [getattr(el, "value", "") or "" for el in list(at.markdown) + list(at.warning) + list(at.info) + list(at.error) + list(at.success)]
    for frame in list(at.dataframe):
        try:
            parts.append(frame.value.to_string())
        except Exception:
            parts.append(str(getattr(frame, "value", "")))
    return "\n".join(parts)


def _exceptions(at):
    return [str(e.value) for e in at.exception]


def _by_key_prefix(elements, prefix):
    """First AppTest element whose widget key starts with ``prefix``."""
    return next(el for el in elements if str(getattr(el, "key", "")).startswith(prefix))


class TestPropsPage(unittest.TestCase):
    def tearDown(self):
        # AppTest scripts run in-process and stub module attributes; restore
        # every stubbed name/path so nothing leaks into other test files.
        nfl_views._get_scored_nfl_props_cached = _ORIGINAL_PROPS_CACHE_FN
        for _name, _fn in _ORIGINAL_AI_FNS.items():
            setattr(ai_analyst, _name, _fn)
        for _name, _fn in _ORIGINAL_NFL_VIEW_FNS.items():
            setattr(nfl_views, _name, _fn)
        nfl_views.NFL_SCORED_PROPS_PATH, daily_bet_tracker.TRACKER_PATH = _ORIGINAL_PATHS
        for _fn_name in ("_assemble_nfl_prop_card_cached", "_score_nfl_props_live_cached"):
            _clear = getattr(getattr(nfl_views, _fn_name, None), "clear", None)
            if callable(_clear):
                try:
                    _clear()
                except Exception:
                    pass

    def test_refresh_scores_logs_with_bankroll_via_temp_paths(self):
        AppTest = _apptest()
        with tempfile.TemporaryDirectory() as td:
            slate_path = os.path.join(td, "nfl_scored_props.json")
            tracker_path = os.path.join(td, "bet_tracker.json")
            capture_path = os.path.join(td, "capture.json")
            lame = _fake_card()
            ledger = {"bets": _ledger_bets()}
            with open(tracker_path, "w", encoding="utf-8") as handle:
                json.dump(ledger, handle)
            script = f"""
import json, sys
sys.path.insert(0, {REPO!r})
import streamlit as st
st.cache_data.clear()
import dashboard.nfl_views as nfl_views
from model import daily_bet_tracker
daily_bet_tracker.TRACKER_PATH = {tracker_path!r}
nfl_views.NFL_SCORED_PROPS_PATH = {slate_path!r}
_CARD = {lame!r}
def _score(**kwargs):
    with open({capture_path!r}, "a", encoding="utf-8") as handle:
        handle.write(json.dumps({{"fn": "score", "save_snapshots": kwargs.get("save_snapshots")}} ) + "\\n")
    return {{"generated_at": "2026-12-10T18:00:00+00:00", "season": 2026, "week": 15, "source": "test-espn", "props": [], "slate": []}}
def _assemble(slate, **kwargs):
    with open({capture_path!r}, "a", encoding="utf-8") as handle:
        handle.write(json.dumps({{"fn": "assemble", "existing_week_stake": kwargs.get("existing_week_stake"), "bankroll": kwargs.get("bankroll"), "skip_questionable": kwargs.get("skip_questionable")}} ) + "\\n")
    return _CARD
def _log(record, **kwargs):
    with open({capture_path!r}, "a", encoding="utf-8") as handle:
        handle.write(json.dumps({{"fn": "log", "bankroll": kwargs.get("bankroll"), "odds": record.get("odds"), "bookmaker": record.get("bookmaker"), "stake": record.get("stake")}} ) + "\\n")
    return True
nfl_views.score_nfl_props_slate = _score
nfl_views.assemble_nfl_prop_card = _assemble
nfl_views.save_nfl_scored_props = lambda scored: None
nfl_views.log_nfl_prop_bet = _log
def _acct():
    return 200.0
nfl_views.render_nfl_player_props_page(lambda info: None, _acct)
"""
            at = AppTest.from_string(script, default_timeout=90).run()
            self.assertEqual(_exceptions(at), [])
            text = _markdown(at)
            # No saved slate on tick 0: banner + empty state, no scoring yet.
            self.assertIn("INFORMATIONAL-ONLY", text)
            self.assertIn("Props covered:", text)
            self.assertNotIn("Phase 2", text)
            self.assertIn("Passing Yards", text)
            self.assertIn("Anytime TD", text)
            self.assertIn("Game Totals", text)
            self.assertIn("No saved NFL props slate", text)
            self.assertTrue(any(b.label == "Refresh props" for b in at.button))
            self.assertFalse(os.path.exists(capture_path))

            next(b for b in at.button if b.label == "Refresh props").click().run()
            self.assertEqual(_exceptions(at), [])
            text = _markdown(at)
            self.assertIn("Josh Allen", text)
            self.assertIn("INFO-ONLY", text)
            self.assertIn("James Cook", text)
            self.assertIn("[FAIR ODDS ONLY]", text)
            self.assertIn("Est. odds", text)
            self.assertIn("Questionable", text)
            self.assertTrue(any(b.label == "Log bet" for b in at.button))

            with open(capture_path, encoding="utf-8") as handle:
                entries = [json.loads(line) for line in handle]
            score_entry = next(e for e in entries if e["fn"] == "score")
            self.assertEqual(score_entry["save_snapshots"], False)
            assemble_entry = next(e for e in entries if e["fn"] == "assemble")
            self.assertEqual(assemble_entry["existing_week_stake"], 25.0)
            self.assertEqual(assemble_entry["bankroll"], 200.0)

            first_log = next(b for b in at.button if b.label == "Log bet")
            first_log.click().run()
            self.assertEqual(_exceptions(at), [])
            _by_key_prefix(at.number_input, "nfl_prop_log_stake_").set_value(15.0).run()
            _by_key_prefix(at.number_input, "nfl_prop_log_odds_").set_value(-120).run()
            _by_key_prefix(at.text_input, "nfl_prop_log_book_").set_value("DraftKings").run()
            self.assertEqual(_exceptions(at), [])
            next(b for b in at.button if b.label == "Log prop bet").click().run()
            self.assertEqual(_exceptions(at), [])
            self.assertIn("Logged", _markdown(at))
            with open(capture_path, encoding="utf-8") as handle:
                entries = [json.loads(line) for line in handle]
            log_entries = [e for e in entries if e["fn"] == "log"]
            self.assertEqual(len(log_entries), 1)
            self.assertEqual(log_entries[0]["bankroll"], 200.0)
            self.assertEqual(log_entries[0]["odds"], -120)
            self.assertEqual(log_entries[0]["bookmaker"], "DraftKings")
            self.assertEqual(log_entries[0]["stake"], 15.0)

    def test_live_failure_falls_back_to_saved_slate(self):
        AppTest = _apptest()
        with tempfile.TemporaryDirectory() as td:
            slate_path = os.path.join(td, "nfl_scored_props.json")
            tracker_path = os.path.join(td, "bet_tracker.json")
            with open(tracker_path, "w", encoding="utf-8") as handle:
                json.dump({"bets": []}, handle)
            with open(slate_path, "w", encoding="utf-8") as handle:
                json.dump({
                    "generated_at": "2020-01-01T00:00:00+00:00",
                    "season": 2026, "week": 15, "source": "saved-test", "props": [],
                }, handle)
            card = _fake_card()
            script = f"""
import json, sys
sys.path.insert(0, {REPO!r})
import streamlit as st
st.cache_data.clear()
import dashboard.nfl_views as nfl_views
from model import daily_bet_tracker
daily_bet_tracker.TRACKER_PATH = {tracker_path!r}
nfl_views.NFL_SCORED_PROPS_PATH = {slate_path!r}
_CARD = {card!r}
def _score(**kwargs):
    raise RuntimeError("espn down")
nfl_views.score_nfl_props_slate = _score
nfl_views.assemble_nfl_prop_card = lambda slate, **kw: _CARD
nfl_views.save_nfl_scored_props = lambda scored: None
nfl_views.log_nfl_prop_bet = lambda record, **kw: True
nfl_views.render_nfl_player_props_page(lambda info: None, lambda: 200.0)
"""
            at = AppTest.from_string(script, default_timeout=90).run()
            self.assertEqual(_exceptions(at), [])
            text = _markdown(at)
            self.assertIn("stale", text)
            self.assertIn("Josh Allen", text)

            next(b for b in at.button if b.label == "Refresh props").click().run()
            self.assertEqual(_exceptions(at), [])
            text = _markdown(at)
            self.assertIn("Live props refresh failed (espn down)", text)
            self.assertIn("Josh Allen", text)

    def test_zz_ai_page_passes_prop_context_to_briefing(self):
        AppTest = _apptest()
        with tempfile.TemporaryDirectory() as td:
            capture_path = os.path.join(td, "ai_capture.json")
            tracker_path = os.path.join(td, "bet_tracker.json")
            with open(tracker_path, "w", encoding="utf-8") as handle:
                json.dump({"bets": []}, handle)
            card = _fake_card()
            team_slate = {"games": [], "candidates": [], "slate": [], "injuries": {}}
            script = f"""
import json, sys
sys.path.insert(0, {REPO!r})
import streamlit as st
st.cache_data.clear()
import dashboard.nfl_views as nfl_views
import model.ai_analyst as ai
from model import daily_bet_tracker
daily_bet_tracker.TRACKER_PATH = {tracker_path!r}
_CARD = {card!r}
def _brief(*args, **kwargs):
    ctx = kwargs.get("player_prop_context") or ""
    with open({capture_path!r}, "w", encoding="utf-8") as handle:
        json.dump({{"prop_context": ctx, "sport": kwargs.get("sport")}}, handle)
    return {{"text": "brief", "citations": []}}
ai.get_public_analyst_status = lambda: {{"configured": True, "label": "Test Analyst"}}
ai.get_analyst_status = lambda: {{"supports_search": False}}
ai.generate_slate_briefing = _brief
ai.scout_matchup = lambda *a, **k: {{"text": "scout", "citations": []}}
ai.ask_betting_analyst = lambda *a, **k: {{"text": "chat", "citations": [], "interaction_id": "x"}}
nfl_views.load_nfl_scored_slate = lambda **kw: {team_slate!r}
nfl_views.score_nfl_slate = lambda **kw: (_ for _ in ()).throw(RuntimeError("network"))
nfl_views._get_scored_nfl_props_cached = lambda tick, use_saved=False, saved_only=False: ({{"season": 2026, "week": 15, "props": []}}, "saved", None)
nfl_views.assemble_nfl_prop_card = lambda slate, **kw: _CARD
nfl_views.render_nfl_ai_analyst_page(lambda c: "- src")
"""
            try:
                at = AppTest.from_string(script, default_timeout=90).run()
                self.assertEqual(_exceptions(at), [])
                next(b for b in at.button if b.label == "Generate Slate Briefing").click().run()
                self.assertEqual(_exceptions(at), [])
                with open(capture_path, encoding="utf-8") as handle:
                    captured = json.load(handle)
                self.assertEqual(captured["sport"], "nfl")
                self.assertIn("INFO-ONLY", captured["prop_context"])
                self.assertIn("Josh Allen", captured["prop_context"])
                self.assertIn("unvalidated", captured["prop_context"])
            finally:
                # AppTest scripts run in-process; do not leak the stubs.
                nfl_views._get_scored_nfl_props_cached = _ORIGINAL_PROPS_CACHE_FN
                for _name, _fn in _ORIGINAL_AI_FNS.items():
                    setattr(ai_analyst, _name, _fn)
                for _name, _fn in _ORIGINAL_NFL_VIEW_FNS.items():
                    setattr(nfl_views, _name, _fn)


if __name__ == "__main__":
    unittest.main()
