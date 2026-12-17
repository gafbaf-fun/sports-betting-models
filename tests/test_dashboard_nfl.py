"""Isolated dashboard tests for the multi-sport NFL pages.

Every AppTest redirects prefs, the account file, the ledger, and SQLite into a
temp directory and stubs slate loading so nothing touches live data or the network.
"""
from datetime import datetime, timedelta, timezone
import importlib
import json
import os
import tempfile
import unittest

from dashboard import nfl_views, theme
from model.daily_card import american_to_decimal

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FUTURE = (datetime.now(timezone.utc) + timedelta(days=9)).replace(microsecond=0)
FUTURE_ISO = FUTURE.isoformat().replace("+00:00", "Z")
FUTURE_DATE = "2099-06-15"


def _go_live(verdict="INFORMATIONAL-ONLY"):
    return {
        market: {"verdict": verdict, "ece": 0.04, "reason": "test", "recommended_threshold": 0.04}
        for market in ("moneyline", "spread", "total")
    }


def _quote(ev, odds=-110, p_win=0.56):
    return {
        "p_win": p_win, "p_loss": round(1 - p_win, 4), "p_push": 0.0,
        "ev": ev, "odds": odds, "mkt_prob": 0.52, "model_prob": p_win,
    }


def _candidate(game_id, market, side, ev, selection, **extra):
    home = extra.pop("home", "BUF")
    away = extra.pop("away", "NYJ")
    return {
        "id": f"NFL_{game_id}_{market}_{side}".upper(),
        "sport": "nfl",
        "game_id": game_id,
        "nfl_game_id": game_id,
        "season": 2026,
        "week": 15,
        "commence_time": FUTURE_ISO,
        "game_date": FUTURE_DATE,
        "home_team": home,
        "away_team": away,
        "matchup": f"{away} @ {home}",
        "bet_type": market,
        "pick_type": {"spread": "cover", "moneyline": "win"}.get(market, side),
        "side": side,
        "team": home if side in ("home",) else (away if side == "away" else home),
        "opponent": away if side == "home" else home,
        "selection": selection,
        "line": extra.pop("line", -3.5 if market == "spread" else (44.5 if market == "total" else None)),
        "odds": -110,
        "decimal_odds": round(american_to_decimal(-110), 4),
        "model_prob": 0.56,
        "market_prob": 0.52,
        "edge": 0.04,
        "ev": ev,
        "ev_a": extra.pop("ev_a", ev - 0.01),
        "ev_b": extra.pop("ev_b", ev),
        "consensus_passed": extra.pop("consensus_passed", True),
        "block_reasons": extra.pop("block_reasons", []),
        "has_questionable_qb": False,
        "market_verdict": "INFORMATIONAL-ONLY",
        "qb_flags": extra.pop("qb_flags", {"away_qb_out": True, "home_qb_questionable": False}),
        "weather": extra.pop("weather", {"indoor": False, "temp": 32, "wind": 14, "precip_pct": 20}),
        "indoor": extra.pop("indoor", False),
        **extra,
    }


def _game(game_id="2026_15_NYJ_BUF", home="BUF", away="NYJ", indoor=True):
    weather = {"indoor": indoor, "temp": None if indoor else 32, "wind": None if indoor else 14,
               "precip_pct": 0 if indoor else 20}
    return {
        "game_id": game_id,
        "espn_event_id": "401000",
        "season": 2026,
        "week": 15,
        "commence_time": FUTURE_ISO,
        "game_date": FUTURE_DATE,
        "home_team": home,
        "away_team": away,
        "matchup": f"{away} @ {home}",
        "status": "upcoming",
        "neutral_site": False,
        "indoor": indoor,
        "venue_name": "Highmark Stadium",
        "weather": weather,
        "signal_a": {"home_win_prob": 0.62, "away_win_prob": 0.38, "pred_margin": 6.5, "pred_total": 45.0},
        "signal_b": {"home_win_prob": 0.60, "away_win_prob": 0.40, "pred_margin": 5.5, "pred_total": 44.0},
        "qb_flags": {"home_qb_out": False, "away_qb_questionable": True, "home_qb_ir": False},
        "qb_context": {"home_qb_name": "Josh Allen", "away_qb_name": "Justin Fields"},
        "team_injuries": {
            away: [{"player": "Justin Fields", "position": "QB", "status": "Questionable", "is_qb": True}],
            home: [],
        },
        "odds": {
            "home_moneyline": -180, "away_moneyline": 155,
            "spread_line": -3.5, "home_spread_odds": -110, "away_spread_odds": -110,
            "total_line": 44.5, "over_odds": -105, "under_odds": -115,
        },
        "quotes_a": {
            "moneyline": {"home": _quote(0.04, -180, 0.66), "away": _quote(-0.02, 155, 0.34)},
            "spread": {"home": _quote(0.05), "away": _quote(-0.03)},
            "total": {"over": _quote(0.06, -105, 0.55), "under": _quote(-0.01, -115, 0.45)},
        },
        "quotes_b": {
            "moneyline": {"home": _quote(0.05, -180, 0.64), "away": _quote(-0.01, 155, 0.36)},
            "spread": {"home": _quote(0.08), "away": _quote(-0.02)},
            "total": {"over": _quote(0.07, -105, 0.54), "under": _quote(0.01, -115, 0.46)},
        },
        "consensus": {
            "spread": {"consensus_passed": True, "side": "home", "block_reasons": []},
            "total": {"consensus_passed": False, "side": "over", "block_reasons": ["below_threshold"]},
            "moneyline": {"consensus_passed": True, "side": "home", "block_reasons": []},
        },
    }


def consensus_scored():
    buf = _candidate("2026_15_NYJ_BUF", "spread", "home", 0.08, "BUF -3.5", qb_flags={"away_qb_out": True})
    kc = _candidate(
        "2026_15_DEN_KC", "moneyline", "home", 0.07, "KC ML",
        home="KC", away="DEN", qb_flags={"home_qb_doubtful": True},
        weather={"indoor": True, "temp": 70, "wind": 0, "precip_pct": 0}, indoor=True,
    )
    slate = []
    for pick in (buf, kc):
        slate.append({
            "game_id": pick["game_id"], "commence_time": pick["commence_time"],
            "home_team": pick["home_team"], "away_team": pick["away_team"],
            "matchup": pick["matchup"], "game_date": pick["game_date"],
            "status": "upcoming", "indoor": pick["indoor"], "weather": pick["weather"],
            "neutral_site": False, "venue_name": "Test Stadium", "season": 2026, "week": 15,
        })
    return {
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "sport": "nfl", "season": 2026, "week": 15, "slate_date": FUTURE_DATE,
        "source": "test", "go_live_status": _go_live(),
        "slate": slate, "games": [], "injuries": {}, "weather_by_event": {},
        "candidates": [buf, kc],
    }


def empty_consensus_scored():
    lean = _candidate(
        "2026_15_NYJ_BUF", "spread", "home", 0.06, "BUF -3.5",
        consensus_passed=False, block_reasons=["signals_disagree"],
    )
    payload = consensus_scored()
    payload["candidates"] = [lean]
    payload["slate"] = payload["slate"][:1]
    return payload


def team_scored():
    game = _game()
    candidate = _candidate("2026_15_NYJ_BUF", "spread", "home", 0.08, "BUF -3.5")
    return {
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "sport": "nfl", "season": 2026, "week": 15, "slate_date": FUTURE_DATE,
        "source": "test", "go_live_status": _go_live(),
        "slate": [{
            "game_id": game["game_id"], "commence_time": game["commence_time"],
            "home_team": "BUF", "away_team": "NYJ", "matchup": "NYJ @ BUF",
            "game_date": FUTURE_DATE, "status": "upcoming", "indoor": True,
            "season": 2026, "week": 15,
        }],
        "games": [game],
        "injuries": game["team_injuries"],
        "weather_by_event": {},
        "candidates": [candidate, _candidate(
            "2026_15_NYJ_BUF", "total", "over", 0.04, "NYJ @ BUF Over 44.5",
            consensus_passed=False, block_reasons=["below_threshold"], line=44.5,
        )],
    }


def _markdown(at):
    parts = [getattr(el, "value", "") or "" for el in list(at.markdown) + list(at.warning) + list(at.info)]
    for frame in list(at.dataframe):
        try:
            parts.append(frame.value.to_string())
        except Exception:
            parts.append(str(getattr(frame, "value", "")))
    return "\n".join(parts)


def _exceptions(at):
    return [str(e.value) for e in at.exception]


class TestNflPureHelpers(unittest.TestCase):
    def test_theme_sport_pills_and_switcher(self):
        css = theme._CSS
        self.assertIn(".gd-pill.nba", css)
        self.assertIn(".gd-pill.nfl", css)
        self.assertIn(".gd-pill.warn", css)
        self.assertIn(".st-key-gd_sport_switcher", css)
        self.assertTrue(callable(theme.inject_theme))
        self.assertTrue(callable(theme.pill))

    def test_weather_badge_dome_outdoor_and_empty(self):
        dome = nfl_views.format_nfl_weather_badge({"indoor": True, "weather": {"temp": 10, "wind": 20}})
        self.assertIn("Dome", dome)
        self.assertNotIn("20 mph", dome)
        forced = nfl_views.format_nfl_weather_badge({"temp": 10, "wind": 20}, indoor=True)
        self.assertIn("Dome", forced)
        outdoor = nfl_views.format_nfl_weather_badge({"wind": 14, "temp": 32, "precip_pct": 20})
        self.assertIn("14 mph", outdoor)
        self.assertIn("32°F", outdoor)
        self.assertIn("20%", outdoor)
        self.assertIn("🌬️", outdoor)
        dry = nfl_views.format_nfl_weather_badge({"wind": 14, "temp": 32, "precip_pct": 0})
        self.assertIn("14 mph", dry)
        self.assertNotIn("%", dry.replace("gd-pill", ""))
        self.assertIn("Outdoor", nfl_views.format_nfl_weather_badge({}))
        self.assertIn("Outdoor", nfl_views.format_nfl_weather_badge(None))
        self.assertIn("Outdoor", nfl_views.format_nfl_weather_badge({"indoor": False, "weather": {}}))

    def test_qb_warning_badges_skip_healthy(self):
        flags = {
            "home_qb_out": False,
            "home_qb_doubtful": False,
            "home_qb_questionable": False,
            "home_qb_ir": True,
            "away_qb_out": True,
            "away_qb_doubtful": False,
            "away_qb_questionable": True,
            "away_qb_ir": False,
        }
        badges = nfl_views.format_qb_warning_badges(flags)
        self.assertEqual(badges, ["Home QB Injured Reserve", "Away QB Out", "Away QB Questionable"])
        self.assertEqual(nfl_views.format_qb_warning_badges({
            "home_qb_out": False, "away_qb_questionable": False,
        }), [])
        self.assertEqual(nfl_views.format_qb_warning_badges(None), [])
        self.assertIn("Doubtful", nfl_views.format_qb_warning_badges({"away": "Doubtful"})[0])

    def test_scout_context_scales_ev_and_copies_fields(self):
        game = _game()
        ctx = nfl_views.build_nfl_scout_context(game)
        self.assertEqual(ctx["week"], 15)
        self.assertEqual(ctx["commence_time"], FUTURE_ISO)
        self.assertFalse(ctx["neutral_site"])
        self.assertTrue(ctx["indoor"])
        self.assertEqual(ctx["venue_name"], "Highmark Stadium")
        self.assertEqual(ctx["home_qb_name"], "Josh Allen")
        self.assertEqual(ctx["away_qb_name"], "Justin Fields")
        self.assertEqual(ctx["signal_a_home_prob"], 0.62)
        self.assertEqual(ctx["signal_b_home_prob"], 0.60)
        self.assertEqual(ctx["pred_margin"], 6.5)
        self.assertEqual(ctx["spread_point"], -3.5)
        self.assertEqual(ctx["pred_total"], 45.0)
        self.assertEqual(ctx["total_point"], 44.5)
        self.assertEqual(ctx["home_odds"], -180)
        self.assertEqual(ctx["away_odds"], 155)
        self.assertAlmostEqual(ctx["home_ev"], 5.0)
        self.assertAlmostEqual(ctx["away_ev"], -1.0)
        self.assertAlmostEqual(ctx["spread_ev"], 8.0)  # consensus home side 0.08 * 100
        self.assertEqual(ctx["spread_ev_side"], "BUF -3.5")
        self.assertAlmostEqual(ctx["over_ev"], 7.0)
        self.assertAlmostEqual(ctx["under_ev"], 1.0)
        self.assertIn("away_qb_questionable", ctx["qb_flags"])

    def test_briefing_candidates_split_and_scale(self):
        scored = {
            "candidates": [
                _candidate("g1", "moneyline", "home", 0.05, "BUF ML", consensus_passed=True),
                _candidate("g1", "spread", "home", 0.04, "BUF -3", consensus_passed=False, block_reasons=["x"]),
                _candidate("g2", "total", "over", 0.09, "Over 44.5", consensus_passed=True, line=44.5),
                _candidate("g3", "moneyline", "away", -0.02, "NYJ ML", consensus_passed=False),
            ]
        }
        ev_bets, spread_bets, total_bets = nfl_views.extract_nfl_briefing_candidates(scored)
        self.assertEqual([b["selection"] for b in ev_bets], ["BUF ML"])
        self.assertEqual(spread_bets, [])
        self.assertEqual([b["selection"] for b in total_bets], ["Over 44.5"])
        self.assertEqual(total_bets[0]["pick"], "Over")
        self.assertAlmostEqual(ev_bets[0]["ev"], 5.0)
        self.assertAlmostEqual(total_bets[0]["ev"], 9.0)
        self.assertTrue(ev_bets[0]["consensus_only"])
        self.assertTrue(total_bets[0]["consensus_only"])

        leans_only = {
            "candidates": [
                _candidate("g1", "spread", "away", 0.03, "NYJ +3.5", consensus_passed=False, block_reasons=["signals_disagree"]),
                _candidate("g1", "total", "under", 0.02, "Under 44.5", consensus_passed=False, line=44.5),
            ]
        }
        ev_bets, spread_bets, total_bets = nfl_views.extract_nfl_briefing_candidates(leans_only)
        self.assertEqual(ev_bets, [])
        self.assertEqual(len(spread_bets), 1)
        self.assertEqual(len(total_bets), 1)
        self.assertFalse(spread_bets[0]["consensus_only"])
        self.assertAlmostEqual(spread_bets[0]["ev"], 3.0)

    def test_dialog_bet_info_is_nfl_dollars(self):
        info = nfl_views.build_nfl_dialog_bet_info(
            _candidate("g9", "spread", "home", 0.05, "BUF -3.5", line=-3.5),
        )
        self.assertEqual(info["sport"], "nfl")
        self.assertEqual(info["bet_type"], "spread")
        self.assertEqual(info["game_id"], "g9")
        self.assertEqual(info["team_or_player"], "BUF -3.5")
        self.assertEqual(info["prediction"], "cover")
        self.assertEqual(info["line"], -3.5)
        self.assertAlmostEqual(info["model_ev"], 0.05)
        total = nfl_views.build_nfl_dialog_bet_info(
            _candidate("g9", "total", "over", 0.02, "Over 44.5", line=44.5),
        )
        self.assertEqual(total["bet_type"], "total")
        self.assertEqual(total["prediction"], "over")
        self.assertAlmostEqual(total["model_ev"], 0.02)
        missing = nfl_views.build_nfl_dialog_bet_info({"bet_type": "moneyline", "selection": "BUF ML"})
        self.assertIsNone(missing["model_ev"])

    def test_qb_name_prefers_assumed_starter_and_skips_out(self):
        game = {
            "home_team": "NE",
            "away_team": "MIN",
            "home_qb_name": "Drake Maye",
            "qb_context": {
                "home_assumed_qb_name": "T.DeVito",
                "away_assumed_qb_name": "K.Cousins",
                "home_qb_starter_out_fallback": True,
                "away_assumed_starter_injury_status": "Questionable",
            },
            "team_injuries": {
                "NE": [{"player": "Drake Maye", "position": "QB", "status": "Out", "is_qb": True}],
                "MIN": [{"player": "J.J. McCarthy", "position": "QB", "status": "Injured Reserve", "is_qb": True}],
            },
        }
        self.assertEqual(nfl_views._qb_name(game, "home"), "T.DeVito")
        self.assertEqual(nfl_views._qb_name(game, "away"), "K.Cousins")
        ctx = nfl_views.build_nfl_scout_context(game)
        self.assertEqual(ctx["home_qb_name"], "T.DeVito")
        self.assertEqual(ctx["away_qb_name"], "K.Cousins")
        self.assertTrue(ctx["home_starter_out_fallback"])
        self.assertEqual(ctx["away_assumed_starter_injury_status"], "Questionable")
        self.assertIsNone(ctx["indoor"])
        benched = {
            "home_team": "NE",
            "qb_context": {},
            "team_injuries": {
                "NE": [
                    {"player": "Drake Maye", "position": "QB", "status": "Out", "is_qb": True},
                    {"player": "Backup", "position": "QB", "status": "PUP", "is_qb": True},
                ],
            },
        }
        self.assertIsNone(nfl_views._qb_name(benched, "home"))
        questionable = {
            "away_team": "NYJ",
            "team_injuries": {
                "NYJ": [{"player": "Justin Fields", "position": "QB", "status": "Questionable", "is_qb": True}],
            },
        }
        self.assertEqual(nfl_views._qb_name(questionable, "away"), "Justin Fields")

    def test_injury_alias_and_best_ev_scope(self):
        merged = nfl_views._nfl_game_injuries(
            {"home_team": "WSH", "away_team": " lar "},
            {"WAS": [{"player": "A"}], "LA": [{"player": "B"}], "NE": [{"player": "C"}]},
        )
        self.assertEqual(set(merged), {"WAS", "LA"})
        mixed = nfl_views._nfl_game_injuries(
            {"home_team": "ne", "away_team": " min "},
            {"NE": [{"player": "Maye"}], "MIN": [{"player": "Cousins"}]},
        )
        self.assertEqual(set(mixed), {"NE", "MIN"})
        today = datetime.now(nfl_views._ET).strftime("%Y-%m-%d")
        scored = {
            "candidates": [
                _candidate("today", "spread", "home", 0.12, "BUF -3", game_date=today),
                _candidate("later", "moneyline", "away", 0.40, "NYJ ML", game_date="2099-01-01"),
            ]
        }
        self.assertAlmostEqual(nfl_views._best_signal_b_ev(scored, "week", "all"), 0.40)
        self.assertAlmostEqual(nfl_views._best_signal_b_ev(scored, "today", "all"), 0.12)
        self.assertAlmostEqual(nfl_views._best_signal_b_ev(scored, "today", "spread"), 0.12)
        self.assertIsNone(nfl_views._best_signal_b_ev(scored, "today", "moneyline"))
        self.assertAlmostEqual(nfl_views._best_signal_b_ev(scored, "week", "moneyline"), 0.40)

    def test_briefing_injuries_stay_on_candidate_teams(self):
        injuries = {"NE": [1], "MIN": [2], "KC": [3], "WSH": [4]}
        bets = [{"team": "NE", "opponent": "MIN"}]
        scoped = nfl_views._injuries_for_briefing(injuries, bets, [], [])
        self.assertEqual(set(scoped), {"NE", "MIN"})
        alias = nfl_views._injuries_for_briefing(
            {"WAS": [1], "LA": [2], "KC": [3]},
            [{"team": "WSH", "opponent": "LAR"}],
            [],
            [],
        )
        self.assertEqual(set(alias), {"WAS", "LA"})
        self.assertEqual(
            nfl_views._injuries_for_briefing(injuries, [], [], []),
            injuries,
        )


def _apptest():
    try:
        from streamlit.testing.v1 import AppTest
        return AppTest
    except Exception as exc:  # pragma: no cover
        raise unittest.SkipTest(f"AppTest unavailable: {exc}")


# Every module attribute the AppTest scripts in this file may monkeypatch.
# Scripts run in-process, so a leaked stub silently poisons later test
# files (e.g. tests.test_ai_analyst run after this file).
_SNAPSHOT_SPECS = (
    ("dashboard.nfl_views", (
        "load_nfl_scored_slate", "save_nfl_scored_slate", "score_nfl_slate",
        "assemble_nfl_card", "log_nfl_card_bets",
        "score_nfl_props_slate", "save_nfl_scored_props",
        "assemble_nfl_prop_card", "log_nfl_prop_bet",
        "_get_scored_nfl_props_cached", "_get_scored_nfl_slate_cached",
        "_score_nfl_props_live_cached", "_assemble_nfl_prop_card_cached",
        "NFL_SCORED_PROPS_PATH",
    )),
    ("model.ai_analyst", (
        "get_public_analyst_status", "get_analyst_status", "scout_matchup",
        "generate_slate_briefing", "ask_betting_analyst",
    )),
    ("dashboard.app", (
        "score_slate", "load_scored_slate", "save_scored_slate", "assemble_card",
        "settle_pending_bets", "resolve_user_pending_bets",
        "load_team_data", "load_slate_injuries",
        "page_card", "page_team_bets", "page_player_props", "page_performance",
        "page_my_bets", "page_ai_analyst", "_render_account_card",
    )),
    ("dashboard.prefs", ("PREFS_PATH",)),
    ("model.account", ("ACCOUNT_PATH",)),
    ("model.daily_bet_tracker", ("TRACKER_PATH",)),
    ("model.database", ("DATABASE_PATH", "get_user_performance", "_INITIALIZED_DBS")),
    ("model.nfl.weekly_card", ("fetch_espn_nfl_scores",)),
)


class _AppTestBase(unittest.TestCase):
    """Snapshot every module attribute AppTest scripts may stub, restore after."""

    def setUp(self):
        super().setUp()
        snapshots = []
        for module_name, names in _SNAPSHOT_SPECS:
            try:
                module = importlib.import_module(module_name)
            except Exception:
                continue
            for name in names:
                if not hasattr(module, name):
                    continue
                value = getattr(module, name)
                if isinstance(value, set):  # e.g. database._INITIALIZED_DBS
                    value = set(value)
                snapshots.append((module, name, value))
        self.addCleanup(self._restore_module_snapshots, snapshots)
        self.addCleanup(self._clear_prop_caches)

    @staticmethod
    def _restore_module_snapshots(snapshots):
        for module, name, value in reversed(snapshots):
            current = getattr(module, name, None)
            if isinstance(value, set) and isinstance(current, set):
                current.clear()
                current.update(value)
            else:
                setattr(module, name, value)

    @staticmethod
    def _clear_prop_caches():
        for fn_name in (
            "_assemble_nfl_prop_card_cached", "_score_nfl_props_live_cached",
            "_get_scored_nfl_slate_cached",
        ):
            clear = getattr(getattr(nfl_views, fn_name, None), "clear", None)
            if callable(clear):
                try:
                    clear()
                except Exception:
                    pass
        registry = getattr(nfl_views, "_PROP_SLATE_REGISTRY", None)
        if isinstance(registry, dict):
            registry.clear()


class TestNflCardPage(_AppTestBase):
    def test_consensus_card_edits_and_log(self):
        AppTest = _apptest()
        with tempfile.TemporaryDirectory() as td:
            prefs_path = os.path.join(td, "dashboard_prefs.json")
            account_path = os.path.join(td, "account.json")
            tracker_path = os.path.join(td, "bet_tracker.json")
            db_path = os.path.join(td, "bets.db")
            script = f"""
import sys
sys.path.insert(0, {REPO!r})
import streamlit as st
st.cache_data.clear()

import dashboard.app as app
import dashboard.nfl_views as nfl_views
import dashboard.prefs as prefs_mod
from model import account as account_mod
from model import daily_bet_tracker
import model.database as database

prefs_mod.PREFS_PATH = {prefs_path!r}
account_mod.ACCOUNT_PATH = {account_path!r}
daily_bet_tracker.TRACKER_PATH = {tracker_path!r}
database.DATABASE_PATH = {db_path!r}

prefs_mod.save_prefs({{
    "bankroll": 88, "n_picks": 4, "parlay_stake": 1.0, "min_ev_pct": 5,
    "sizing_method": "growth", "diversify": False, "dk_mode": True, "whole_dollars": True,
}}, {prefs_path!r})

_SLATE = {consensus_scored()!r}
def _load(**kwargs):
    return _SLATE
def _no_score(**kwargs):
    raise RuntimeError("score_nfl_slate must not run in this test")
nfl_views.load_nfl_scored_slate = _load
nfl_views.score_nfl_slate = _no_score
nfl_views.save_nfl_scored_slate = lambda scored: None
app._render_account_card() if False else None
nfl_views.render_nfl_card_page(app._render_account_card)
"""
            at = AppTest.from_string(script, default_timeout=90).run()
            self.assertEqual(_exceptions(at), [])
            text = _markdown(at)
            self.assertIn("INFORMATIONAL-ONLY", text)
            self.assertIn("BUF -3.5", text)
            self.assertIn("[INFO-ONLY]", text)
            self.assertTrue(any(b.label == "Log NFL bets" for b in at.button))

            next(b for b in at.button if b.label == "Log NFL bets").click().run()
            self.assertEqual(_exceptions(at), [])
            with open(tracker_path, encoding="utf-8") as handle:
                logged = json.load(handle)["bets"]
            self.assertTrue(logged)
            self.assertTrue(all(b.get("sport") == "nfl" for b in logged))
            self.assertTrue(any(b.get("selection") == "BUF -3.5" for b in logged))

            def disk():
                with open(prefs_path, encoding="utf-8") as handle:
                    return json.load(handle)

            for value in (40, 45, 50, 20):
                at.slider(key="nfl_card_bankroll").set_value(value).run()
                self.assertEqual(_exceptions(at), [])
                self.assertEqual(at.slider(key="nfl_card_bankroll").value, value)
            for value in (4, 5, 6, 2):
                at.slider(key="nfl_card_n_picks").set_value(value).run()
                self.assertEqual(_exceptions(at), [])
            for value in (8, 9, 3):
                at.slider(key="nfl_card_min_ev_pct").set_value(value).run()
                self.assertEqual(_exceptions(at), [])
            for value in ("today", "week"):
                at.radio(key="nfl_card_slate_scope").set_value(value).run()
                self.assertEqual(_exceptions(at), [])
            current = bool(at.checkbox(key="nfl_card_skip_questionable_qb").value)
            for value in (not current, current):
                at.checkbox(key="nfl_card_skip_questionable_qb").set_value(value).run()
                self.assertEqual(_exceptions(at), [])

            saved = disk()
            self.assertEqual(saved["bankroll"], 88)
            self.assertEqual(saved["n_picks"], 4)
            self.assertEqual(saved["nfl"]["bankroll"], 20)
            self.assertEqual(saved["nfl"]["n_picks"], 2)
            self.assertEqual(saved["nfl"]["min_ev_pct"], 3)
            self.assertEqual(saved["nfl"]["slate_scope"], "week")
            self.assertEqual(saved["nfl"]["skip_questionable_qb"], current)
            self.assertNotIn("nfl_card_bankroll", saved)

    def test_empty_consensus_shows_leans(self):
        AppTest = _apptest()
        with tempfile.TemporaryDirectory() as td:
            prefs_path = os.path.join(td, "prefs.json")
            account_path = os.path.join(td, "account.json")
            tracker_path = os.path.join(td, "tracker.json")
            script = f"""
import sys
sys.path.insert(0, {REPO!r})
import streamlit as st
st.cache_data.clear()
import dashboard.app as app
import dashboard.nfl_views as nfl_views
import dashboard.prefs as prefs_mod
from model import account as account_mod
from model import daily_bet_tracker
prefs_mod.PREFS_PATH = {prefs_path!r}
account_mod.ACCOUNT_PATH = {account_path!r}
daily_bet_tracker.TRACKER_PATH = {tracker_path!r}
_SLATE = {empty_consensus_scored()!r}
nfl_views.load_nfl_scored_slate = lambda **kw: _SLATE
nfl_views.score_nfl_slate = lambda **kw: (_ for _ in ()).throw(RuntimeError("network"))
nfl_views.save_nfl_scored_slate = lambda scored: None
nfl_views.render_nfl_card_page(app._render_account_card)
"""
            at = AppTest.from_string(script, default_timeout=90).run()
            self.assertEqual(_exceptions(at), [])
            text = _markdown(at)
            self.assertIn("INFORMATIONAL-ONLY", text)
            self.assertIn("Dual-Signal", text)
            self.assertIn("Top Model Leans", text)
            frames = list(at.dataframe)
            self.assertTrue(frames)
            columns = set(frames[0].value.columns)
            self.assertTrue({"Selection", "Market", "Odds", "Signal A EV", "Signal B EV", "Block Reasons"} <= columns)
            self.assertIn("signals_disagree", " ".join(frames[0].value["Block Reasons"].astype(str)))


class TestNflTeamAndPropsAndAnalyst(_AppTestBase):
    def test_team_bets_three_markets(self):
        AppTest = _apptest()
        with tempfile.TemporaryDirectory() as td:
            dialog_path = os.path.join(td, "dialog.json")
            script = f"""
import sys, json
sys.path.insert(0, {REPO!r})
import streamlit as st
st.cache_data.clear()
import dashboard.nfl_views as nfl_views
_SLATE = {team_scored()!r}
nfl_views.load_nfl_scored_slate = lambda **kw: _SLATE
nfl_views.score_nfl_slate = lambda **kw: (_ for _ in ()).throw(RuntimeError("network"))
nfl_views.save_nfl_scored_slate = lambda scored: None
def _dialog(info):
    with open({dialog_path!r}, "w", encoding="utf-8") as handle:
        json.dump(info, handle)
nfl_views.render_nfl_team_bets_page(_dialog)
"""
            at = AppTest.from_string(script, default_timeout=90).run()
            self.assertEqual(_exceptions(at), [])
            text = _markdown(at)
            self.assertIn("Moneyline", text)
            self.assertIn("Spread", text)
            self.assertIn("Game Total", text)
            self.assertIn("Dome", text)
            self.assertIn("Questionable", text)
            self.assertIn("NYJ @ BUF", text)
            next(b for b in at.button if "Add to My Bets" in b.label).click().run()
            self.assertEqual(_exceptions(at), [])
            with open(dialog_path, encoding="utf-8") as handle:
                info = json.load(handle)
            self.assertEqual(info["sport"], "nfl")
            self.assertEqual(info["bet_type"], "spread")
            self.assertAlmostEqual(info["model_ev"], 0.08)

    def test_player_props_informational_empty_state(self):
        AppTest = _apptest()
        with tempfile.TemporaryDirectory() as td:
            tracker_path = os.path.join(td, "bet_tracker.json")
            slate_path = os.path.join(td, "nfl_scored_props.json")  # missing: no-slate state
            with open(tracker_path, "w", encoding="utf-8") as handle:
                json.dump({"bets": []}, handle)
            script = f"""
import sys
sys.path.insert(0, {REPO!r})
import streamlit as st
st.cache_data.clear()
import dashboard.nfl_views as nfl_views
from model import daily_bet_tracker
daily_bet_tracker.TRACKER_PATH = {tracker_path!r}
nfl_views.NFL_SCORED_PROPS_PATH = {slate_path!r}
nfl_views.score_nfl_props_slate = lambda **kw: (_ for _ in ()).throw(RuntimeError("network"))
nfl_views.save_nfl_scored_props = lambda scored: None
nfl_views.render_nfl_player_props_page(lambda info: None, lambda: 200.0)
"""
            at = AppTest.from_string(script, default_timeout=60).run()
            self.assertEqual(_exceptions(at), [])
            text = _markdown(at)
            self.assertIn("INFORMATIONAL-ONLY", text)
            self.assertIn("Props covered:", text)
            self.assertNotIn("Phase 2", text)
            self.assertIn("Passing Yards", text)
            self.assertIn("Anytime TD", text)
            self.assertIn("Game Totals", text)
            self.assertIn("No saved NFL props slate found yet", text)
            self.assertIn("No NFL prop rows on this slate yet", text)
            self.assertTrue(any(b.label == "Refresh props" for b in at.button))

    def test_ai_analyst_uses_nfl_and_leaves_nba_state(self):
        AppTest = _apptest()
        with tempfile.TemporaryDirectory() as td:
            log_path = os.path.join(td, "ai_log.json")
            game_repr = repr(_game())
            go_repr = repr(_go_live())
            ml_repr = repr(_candidate("2026_15_NYJ_BUF", "moneyline", "home", 0.05, "BUF ML"))
            sp_repr = repr(_candidate("2026_15_NYJ_BUF", "spread", "home", 0.08, "BUF -3.5"))
            tot_repr = repr(_candidate("2026_15_NYJ_BUF", "total", "over", 0.04, "Over 44.5", line=44.5))
            script = f"""
import json, os, sys
sys.path.insert(0, {REPO!r})
import streamlit as st
st.cache_data.clear()
import dashboard.nfl_views as nfl_views
import model.ai_analyst as ai

st.session_state["ai_scout_result"] = {{"text": "nba-keep"}}
st.session_state["ai_chat_history"] = [{{"role": "user", "content": "nba-keep"}}]
st.session_state["ai_briefing_result"] = {{"text": "nba-brief"}}
st.session_state["ai_matchup_select"] = "nba-select"

def _note(entry):
    existing = []
    if os.path.exists({log_path!r}):
        with open({log_path!r}, encoding="utf-8") as handle:
            existing = json.load(handle)
    existing.append(entry)
    with open({log_path!r}, "w", encoding="utf-8") as handle:
        json.dump(existing, handle)
def _scout(*args, **kwargs):
    _note({{"fn": "scout", "sport": kwargs.get("sport"), "args": [str(a) for a in args[:2]]}})
    return {{"text": "nfl scout", "citations": []}}
def _brief(*args, **kwargs):
    totals = kwargs.get("total_ev_bets")
    injuries = kwargs.get("injuries_by_team") or {{}}
    _note({{
        "fn": "brief", "sport": kwargs.get("sport"),
        "total_passed": totals is not None,
        "n_totals": len(totals or []),
        "injury_teams": sorted(str(team) for team in injuries),
    }})
    return {{"text": "nfl briefing", "citations": []}}
ai.get_public_analyst_status = lambda: {{"configured": True, "label": "Test Analyst"}}
ai.get_analyst_status = lambda: {{"supports_search": False}}
ai.scout_matchup = _scout
ai.generate_slate_briefing = _brief
ai.ask_betting_analyst = lambda *a, **k: {{"text": "chat", "citations": [], "interaction_id": "x"}}
nfl_views.NFL_SCORED_PROPS_PATH = {log_path!r} + ".props.json"
nfl_views.score_nfl_props_slate = lambda **kw: (_ for _ in ()).throw(RuntimeError("network"))
nfl_views.save_nfl_scored_props = lambda scored: None

game = {game_repr}
slate = {{
    "generated_at": "2026-12-10T18:00:00+00:00",
    "season": 2026, "week": 15, "source": "test",
    "go_live_status": {go_repr},
    "games": [game],
    "slate": [],
    "injuries": {{**game["team_injuries"], "KC": [{{"player": "Extra"}}], "DEN": [{{"player": "Extra2"}}], "WSH": [{{"player": "Alias"}}]}},
    "candidates": [
        {ml_repr},
        {sp_repr},
        {tot_repr},
    ],
}}
nfl_views.load_nfl_scored_slate = lambda **kw: slate
nfl_views.score_nfl_slate = lambda **kw: (_ for _ in ()).throw(RuntimeError("network"))
nfl_views.render_nfl_ai_analyst_page(lambda c: "- src")
"""
            at = AppTest.from_string(script, default_timeout=90).run()
            self.assertEqual(_exceptions(at), [])
            next(b for b in at.button if b.label == "Scout Matchup").click().run()
            self.assertEqual(_exceptions(at), [])
            next(b for b in at.button if b.label == "Generate Slate Briefing").click().run()
            self.assertEqual(_exceptions(at), [])
            with open(log_path, encoding="utf-8") as handle:
                log = json.load(handle)
            scout = next(row for row in log if row["fn"] == "scout")
            brief = next(row for row in log if row["fn"] == "brief")
            self.assertEqual(scout["sport"], "nfl")
            self.assertEqual(brief["sport"], "nfl")
            self.assertTrue(brief["total_passed"])
            self.assertGreaterEqual(brief["n_totals"], 1)
            self.assertEqual(brief["injury_teams"], ["BUF", "NYJ"])
            self.assertEqual(at.session_state["ai_scout_result"]["text"], "nba-keep")
            self.assertEqual(at.session_state["ai_chat_history"][0]["content"], "nba-keep")
            self.assertEqual(at.session_state["ai_briefing_result"]["text"], "nba-brief")
            self.assertEqual(at.session_state["ai_matchup_select"], "nba-select")
            self.assertIn("nfl scout", at.session_state["nfl_ai_scout_result"]["text"])


class TestMultiSportPages(_AppTestBase):
    def test_performance_filters_sports(self):
        AppTest = _apptest()
        with tempfile.TemporaryDirectory() as td:
            tracker_path = os.path.join(td, "bet_tracker.json")
            account_path = os.path.join(td, "account.json")
            ledger = {
                "bets": [
                    {"bet_id": "nba1", "sport": "nba", "selection": "Lakers ML", "bet_type": "moneyline",
                     "game_date": "2026-12-01", "odds": -110, "stake": 10, "status": "WIN",
                     "profit_loss": 9.09, "model_prob": 0.6, "settled_at": "2026-12-02"},
                    {"bet_id": "nfl1", "sport": "nfl", "selection": "BUF -3", "bet_type": "spread",
                     "game_date": "2026-12-08", "odds": -110, "stake": 20, "status": "LOSS",
                     "profit_loss": -20, "model_prob": 0.55, "settled_at": "2026-12-09"},
                    {"bet_id": "nflp", "sport": "nfl", "selection": "KC ML pending", "bet_type": "moneyline",
                     "game_date": "2026-12-20", "odds": -150, "stake": 15, "status": "PENDING",
                     "model_prob": None},
                    {"bet_id": "nbap", "sport": "nba", "selection": "BOS ML pending", "bet_type": "moneyline",
                     "game_date": "2026-12-20", "odds": -120, "stake": 12, "status": "PENDING",
                     "model_prob": 0.58},
                ]
            }
            with open(tracker_path, "w", encoding="utf-8") as handle:
                json.dump(ledger, handle)
            script = f"""
import sys
sys.path.insert(0, {REPO!r})
import dashboard.app as app
from model import daily_bet_tracker
from model import account as account_mod
daily_bet_tracker.TRACKER_PATH = {tracker_path!r}
account_mod.ACCOUNT_PATH = {account_path!r}
app.page_performance()
"""
            at = AppTest.from_string(script, default_timeout=60).run()
            self.assertEqual(_exceptions(at), [])
            text = _markdown(at)
            self.assertIn("By Sport", text)
            self.assertIn("Lakers ML", text)
            self.assertIn("KC ML pending", text)
            self.assertIn("—", text)

            at.radio(key="perf_sport_filter").set_value("nfl").run()
            self.assertEqual(_exceptions(at), [])
            text = _markdown(at)
            self.assertIn("BUF -3", text)
            self.assertIn("KC ML pending", text)
            self.assertNotIn("Lakers ML", text)
            self.assertNotIn("By Sport", text)

            at.radio(key="perf_sport_filter").set_value("nba").run()
            self.assertEqual(_exceptions(at), [])
            text = _markdown(at)
            self.assertIn("Lakers ML", text)
            self.assertIn("BOS ML pending", text)
            self.assertNotIn("KC ML pending", text)

    def test_my_bets_filters_and_both_settlers(self):
        AppTest = _apptest()
        with tempfile.TemporaryDirectory() as td:
            tracker_path = os.path.join(td, "bet_tracker.json")
            account_path = os.path.join(td, "account.json")
            db_path = os.path.join(td, "bets.db")
            flag_path = os.path.join(td, "settle_flags.txt")
            ledger = {
                "bets": [
                    {"bet_id": "nba-open", "sport": "nba", "selection": "Lakers ML", "bet_type": "moneyline",
                     "team": "LAL", "game_date": "2099-01-01", "odds": -110, "stake": 10,
                     "status": "PENDING", "model_prob": 0.55, "decimal_odds": 1.91},
                    {"bet_id": "nfl-open", "sport": "nfl", "selection": "KC ML", "bet_type": "moneyline",
                     "team": "KC", "home_team": "BUF", "away_team": "KC", "game_date": "2099-01-02",
                     "odds": -110, "stake": 15, "status": "PENDING", "week": 18, "season": 2026,
                     "model_prob": 0.52, "decimal_odds": 1.91},
                ]
            }
            with open(tracker_path, "w", encoding="utf-8") as handle:
                json.dump(ledger, handle)
            script = f"""
import sys
sys.path.insert(0, {REPO!r})
import pandas as pd
import dashboard.app as app
from model import account as account_mod
from model import daily_bet_tracker
import model.database as database
from model.nfl import weekly_card

account_mod.ACCOUNT_PATH = {account_path!r}
daily_bet_tracker.TRACKER_PATH = {tracker_path!r}
database.DATABASE_PATH = {db_path!r}
database._INITIALIZED_DBS.discard({db_path!r})

database.save_user_bet({{
    "bet_type": "moneyline", "game_id": "nba-row", "team_or_player": "Celtics",
    "prediction": "win", "stake": 10, "odds": -110, "model_prob": 0.6, "model_ev": 4.0,
    "sport": "nba",
}})
database.save_user_bet({{
    "bet_type": "spread", "game_id": "nfl-row", "team_or_player": "Chiefs",
    "prediction": "cover", "line": -3.5, "stake": 20, "odds": -110, "model_prob": 0.57,
    "model_ev": 6.0, "sport": "nfl",
}})
database.save_user_bet({{
    "bet_type": "total", "game_id": "nfl-total", "team_or_player": "Bills total",
    "prediction": "over", "line": 44.5, "stake": 5, "odds": -105, "model_prob": 0.54,
    "model_ev": 3.0, "sport": "nfl",
}})
database.save_user_bet({{
    "bet_type": "spread", "game_id": "mia-spread", "team_or_player": "MIA -3.5",
    "prediction": "cover", "line": -3.5, "stake": 10, "odds": -110, "model_prob": 0.55,
    "model_ev": 0.04, "sport": "nba",
}})
database.save_user_bet({{
    "bet_type": "total", "game_id": "mia-total", "team_or_player": "BUF @ MIA Over 47.5",
    "prediction": "over", "line": 47.5, "stake": 10, "odds": -110, "model_prob": 0.55,
    "model_ev": 0.03, "sport": "nba",
}})
conn = database.get_connection()
conn.execute("UPDATE user_bets SET actual_result='win', profit_loss=8.0, resolved_at=datetime('now') WHERE team_or_player='Celtics'")
conn.commit()
conn.close()

def _nba(*args, **kwargs):
    with open({flag_path!r}, "a", encoding="utf-8") as handle:
        handle.write("nba\\n")
    return app_settle_nba(*args, **kwargs)
app_settle_nba = app.settle_pending_bets
app.settle_pending_bets = _nba

def _scores(*args, **kwargs):
    with open({flag_path!r}, "a", encoding="utf-8") as handle:
        handle.write("nfl-fetch\\n")
    return pd.DataFrame()
weekly_card.fetch_espn_nfl_scores = _scores
app.resolve_user_pending_bets = lambda: {{"resolved": 0}}
app.page_my_bets()
"""
            at = AppTest.from_string(script, default_timeout=90).run()
            self.assertEqual(_exceptions(at), [])
            with open(flag_path, encoding="utf-8") as handle:
                flags = handle.read()
            self.assertIn("nba", flags)
            self.assertIn("nfl-fetch", flags)
            text = _markdown(at)
            self.assertIn("Celtics", text)
            self.assertIn("Chiefs", text)
            self.assertIn("Spread", text)
            self.assertIn("-3.5", text)
            self.assertIn("MIA -3.5", text)
            self.assertNotIn("MIA -3.5 Spread -3.5", text)
            self.assertIn("BUF @ MIA Over 47.5", text)
            self.assertNotIn("Over 47.5 OVER", text)
            self.assertNotIn("OVER 47.5", text)

            at.radio(key="my_bets_sport_filter").set_value("nfl").run()
            self.assertEqual(_exceptions(at), [])
            text = _markdown(at)
            self.assertIn("Chiefs", text)
            self.assertIn("Bills total", text)
            self.assertNotIn("Celtics", text)
            self.assertIn("44.5", text)
            self.assertIn("OVER", text)

            at.radio(key="my_bets_sport_filter").set_value("nba").run()
            self.assertEqual(_exceptions(at), [])
            text = _markdown(at)
            self.assertIn("Celtics", text)
            self.assertNotIn("Chiefs", text)

    def test_page_card_routes_on_sport(self):
        AppTest = _apptest()
        with tempfile.TemporaryDirectory() as td:
            prefs_path = os.path.join(td, "prefs.json")
            account_path = os.path.join(td, "account.json")
            tracker_path = os.path.join(td, "tracker.json")
            script = f"""
import sys
sys.path.insert(0, {REPO!r})
import streamlit as st
st.cache_data.clear()
import dashboard.app as app
import dashboard.nfl_views as nfl_views
import dashboard.prefs as prefs_mod
from model import account as account_mod
from model import daily_bet_tracker

prefs_mod.PREFS_PATH = {prefs_path!r}
account_mod.ACCOUNT_PATH = {account_path!r}
daily_bet_tracker.TRACKER_PATH = {tracker_path!r}

app.score_slate = lambda include_threes=False: {{
    "generated_at": "2026-12-09T12:00:00", "source": "test", "slate_date": "2026-12-09",
    "slate": [], "candidates": [],
}}
app.load_scored_slate = lambda **kw: None
app.save_scored_slate = lambda scored: None
app.assemble_card = lambda scored, **kw: {{"picks": [], "sizing": None}}
_SLATE = {empty_consensus_scored()!r}
nfl_views.load_nfl_scored_slate = lambda **kw: _SLATE
nfl_views.score_nfl_slate = lambda **kw: (_ for _ in ()).throw(RuntimeError("network"))
nfl_views.save_nfl_scored_slate = lambda scored: None

if st.session_state.get("sport") != "nfl":
    st.session_state["sport"] = "nba"
app.page_card()
"""
            at = AppTest.from_string(script, default_timeout=90).run()
            self.assertEqual(_exceptions(at), [])
            self.assertIsNotNone(at.slider(key="card_bankroll"))
            at.slider(key="card_bankroll").set_value(80).run()
            self.assertEqual(at.slider(key="card_bankroll").value, 80)

            at.session_state["sport"] = "nfl"
            at.run()
            self.assertEqual(_exceptions(at), [])
            self.assertIsNotNone(at.slider(key="nfl_card_bankroll"))
            text = _markdown(at)
            self.assertIn("Weekly NFL", text)

            at.session_state["sport"] = "nba"
            at.run()
            self.assertEqual(_exceptions(at), [])
            self.assertEqual(at.slider(key="card_bankroll").value, 80)


class TestAuditRegressions(_AppTestBase):
    def test_team_bets_best_ev_follows_scope_and_market(self):
        AppTest = _apptest()
        today = datetime.now(nfl_views._ET).strftime("%Y-%m-%d")
        today_pick = _candidate("today-g", "spread", "home", 0.12, "BUF -3.5", game_date=today)
        later_pick = _candidate("later-g", "moneyline", "away", 0.40, "NYJ ML", game_date="2099-01-01")
        game = _game()
        game_today = dict(game)
        game_today["game_date"] = today
        game_later = dict(game)
        game_later["game_id"] = "later-g"
        game_later["game_date"] = "2099-01-01"
        slate = {
            "generated_at": "2026-12-10T18:00:00+00:00",
            "sport": "nfl", "season": 2026, "week": 15, "source": "test",
            "go_live_status": _go_live(),
            "slate": [game_today, game_later],
            "games": [game_today, game_later],
            "injuries": {},
            "candidates": [today_pick, later_pick],
        }
        script = f"""
import sys
sys.path.insert(0, {REPO!r})
import streamlit as st
st.cache_data.clear()
import dashboard.nfl_views as nfl_views
_SLATE = {slate!r}
nfl_views.load_nfl_scored_slate = lambda **kw: _SLATE
nfl_views.score_nfl_slate = lambda **kw: (_ for _ in ()).throw(RuntimeError("network"))
nfl_views.save_nfl_scored_slate = lambda scored: None
nfl_views.render_nfl_team_bets_page(lambda info: None)
"""
        at = AppTest.from_string(script, default_timeout=90).run()
        self.assertEqual(_exceptions(at), [])
        best = next(m for m in at.metric if m.label == "Best Signal B EV")
        self.assertEqual(best.value, "+40.0%")
        at.radio(key="nfl_team_slate_scope").set_value("today").run()
        self.assertEqual(_exceptions(at), [])
        best = next(m for m in at.metric if m.label == "Best Signal B EV")
        self.assertEqual(best.value, "+12.0%")
        at.radio(key="nfl_team_market_filter").set_value("moneyline").run()
        self.assertEqual(_exceptions(at), [])
        best = next(m for m in at.metric if m.label == "Best Signal B EV")
        self.assertEqual(best.value, "None")

    def test_custom_teams_normalize_aliases(self):
        AppTest = _apptest()
        import model.ai_analyst as ai
        saved_ai = (ai.scout_matchup, ai.get_public_analyst_status, ai.get_analyst_status)
        with tempfile.TemporaryDirectory() as td:
            log_path = os.path.join(td, "scout.json")
            script = f"""
import json, sys
sys.path.insert(0, {REPO!r})
import streamlit as st
st.cache_data.clear()
import dashboard.nfl_views as nfl_views
import model.ai_analyst as ai
slate = {{
    "games": [], "candidates": [], "slate": [],
    "injuries": {{
        "WAS": [{{"player": "Jayden Daniels", "position": "QB", "status": "Questionable"}}],
        "LA": [{{"player": "Matthew Stafford", "position": "QB", "status": "Active"}}],
        "NE": [{{"player": "Drake Maye", "position": "QB", "status": "Out"}}],
    }},
}}
def _scout(*args, **kwargs):
    with open({log_path!r}, "w", encoding="utf-8") as handle:
        json.dump({{
            "home": args[0], "away": args[1],
            "key": f"{{args[1]}}@{{args[0]}}",
            "injuries": sorted((kwargs.get("injuries_by_team") or {{}})),
        }}, handle)
    return {{"text": "scouted", "citations": []}}
ai.get_public_analyst_status = lambda: {{"configured": True, "label": "Test Analyst"}}
ai.get_analyst_status = lambda: {{"supports_search": False}}
ai.scout_matchup = _scout
nfl_views.load_nfl_scored_slate = lambda **kw: slate
nfl_views.score_nfl_slate = lambda **kw: (_ for _ in ()).throw(RuntimeError("network"))
nfl_views.NFL_SCORED_PROPS_PATH = {log_path!r} + ".props.json"
nfl_views.score_nfl_props_slate = lambda **kw: (_ for _ in ()).throw(RuntimeError("network"))
nfl_views.render_nfl_ai_analyst_page(lambda c: "- src")
"""
            try:
                at = AppTest.from_string(script, default_timeout=90).run()
                self.assertEqual(_exceptions(at), [])
                at.text_input(key="nfl_ai_custom_away").set_value("wsh").run()
                at.text_input(key="nfl_ai_custom_home").set_value("lar").run()
                next(b for b in at.button if b.label == "Scout Matchup").click().run()
                self.assertEqual(_exceptions(at), [])
                with open(log_path, encoding="utf-8") as handle:
                    logged = json.load(handle)
                self.assertEqual(logged["away"], "WAS")
                self.assertEqual(logged["home"], "LA")
                self.assertEqual(logged["injuries"], ["LA", "WAS"])
                self.assertEqual(at.session_state["nfl_ai_scout_key"], "WAS@LA")
            finally:
                ai.scout_matchup, ai.get_public_analyst_status, ai.get_analyst_status = saved_ai

    def test_info_only_card_still_shows_qb_alert(self):
        AppTest = _apptest()
        script = f"""
import sys
sys.path.insert(0, {REPO!r})
import dashboard.nfl_views as nfl_views
pick = {{
    "selection": "BUF -3.5",
    "matchup": "NYJ @ BUF",
    "commence_time": {FUTURE_ISO!r},
    "odds": -110,
    "ev_a": 0.01,
    "ev_b": 0.02,
    "market_verdict": "INFORMATIONAL-ONLY",
    "injury_flag": True,
    "qb_flags": {{"home_qb_out": False, "away_qb_out": False}},
    "weather": {{"indoor": True}},
}}
nfl_views._render_pick_cards([pick], {{"legs": []}})
"""
        at = AppTest.from_string(script, default_timeout=60).run()
        self.assertEqual(_exceptions(at), [])
        text = _markdown(at)
        self.assertIn("[INFO-ONLY]", text)
        self.assertIn("QB alert", text)

    def test_nba_briefing_requests_nba_performance(self):
        AppTest = _apptest()
        import dashboard.app as app
        import model.ai_analyst as ai
        import model.database as database
        saved = (
            database.get_user_performance,
            app.load_team_data,
            app.load_slate_injuries,
            ai.generate_slate_briefing,
            ai.scout_matchup,
            ai.get_public_analyst_status,
            ai.get_analyst_status,
        )
        with tempfile.TemporaryDirectory() as td:
            flag = os.path.join(td, "perf.json")
            script = f"""
import json, sys
sys.path.insert(0, {REPO!r})
import streamlit as st
st.cache_data.clear()
import dashboard.app as app
import model.ai_analyst as ai
import model.database as database
st.session_state["sport"] = "nba"
ai.get_public_analyst_status = lambda: {{"configured": True, "label": "Test Analyst"}}
ai.get_analyst_status = lambda: {{"supports_search": False}}
ai.generate_slate_briefing = lambda *a, **k: {{"text": "nba brief", "citations": []}}
ai.scout_matchup = lambda *a, **k: {{"text": "scout", "citations": []}}
def _perf(*args, **kwargs):
    with open({flag!r}, "w", encoding="utf-8") as handle:
        json.dump({{"sport": kwargs.get("sport")}}, handle)
    return {{"total_bets": 1, "win_rate": 50.0, "roi": 1.0}}
database.get_user_performance = _perf
app.load_team_data = lambda: (_ for _ in ()).throw(RuntimeError("offline"))
app.load_slate_injuries = lambda: {{}}
app.page_ai_analyst()
"""
            try:
                at = AppTest.from_string(script, default_timeout=90).run()
                self.assertEqual(_exceptions(at), [])
                next(b for b in at.button if b.label == "Generate Slate Briefing").click().run()
                self.assertEqual(_exceptions(at), [])
                with open(flag, encoding="utf-8") as handle:
                    self.assertEqual(json.load(handle)["sport"], "nba")
            finally:
                (
                    database.get_user_performance,
                    app.load_team_data,
                    app.load_slate_injuries,
                    ai.generate_slate_briefing,
                    ai.scout_matchup,
                    ai.get_public_analyst_status,
                    ai.get_analyst_status,
                ) = saved

    def test_sport_switcher_follows_radio_and_session(self):
        AppTest = _apptest()
        import dashboard.app as app
        page_names = (
            "page_card", "page_team_bets", "page_player_props",
            "page_performance", "page_my_bets", "page_ai_analyst",
        )
        saved_pages = {name: getattr(app, name) for name in page_names}
        with tempfile.TemporaryDirectory() as td:
            prefs_path = os.path.join(td, "prefs.json")
            script = f"""
import sys
sys.path.insert(0, {REPO!r})
import streamlit as st
import dashboard.app as app
import dashboard.prefs as prefs_mod
prefs_mod.PREFS_PATH = {prefs_path!r}
def page_card():
    st.write("active-sport=" + str(st.session_state.get("sport")))
def page_team_bets():
    st.write("team")
def page_player_props():
    st.write("props")
def page_performance():
    st.write("perf")
def page_my_bets():
    st.write("bets")
def page_ai_analyst():
    st.write("ai")
app.page_card = page_card
app.page_team_bets = page_team_bets
app.page_player_props = page_player_props
app.page_performance = page_performance
app.page_my_bets = page_my_bets
app.page_ai_analyst = page_ai_analyst
app.main()
"""
            try:
                at = AppTest.from_string(script, default_timeout=90).run()
                self.assertEqual(_exceptions(at), [])
                self.assertEqual(at.radio(key="sport_switcher").value, "nba")
                self.assertEqual(at.session_state["sport"], "nba")
                at.radio(key="sport_switcher").set_value("nfl").run()
                self.assertEqual(_exceptions(at), [])
                self.assertEqual(at.session_state["sport"], "nfl")
                self.assertEqual(at.radio(key="sport_switcher").value, "nfl")
                at.session_state["sport"] = "nba"
                at.run()
                self.assertEqual(_exceptions(at), [])
                self.assertEqual(at.session_state["sport"], "nba")
                self.assertEqual(at.radio(key="sport_switcher").value, "nba")
            finally:
                for name, fn in saved_pages.items():
                    setattr(app, name, fn)


if __name__ == "__main__":
    unittest.main()
