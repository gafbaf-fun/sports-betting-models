"""Zero-network tests for the NFL weekly card, ledger tagging, and settlement guard."""
from datetime import datetime, timedelta, timezone
import json
import os
import sqlite3
import tempfile
import unittest
from unittest.mock import patch

import pandas as pd

from model import account, daily_bet_tracker
from model.daily_card import american_to_decimal, settle_pending_bets
from model.database import create_tables
from model.nfl import weekly_card
from model.nfl.weekly_card import (
    assemble_nfl_card,
    build_nfl_ledger_entries,
    grade_nfl_single,
    load_nfl_go_live_status,
    load_nfl_scored_slate,
    log_nfl_card_bets,
    render_nfl_card_markdown,
    save_nfl_scored_slate,
    score_nfl_slate,
    select_nfl_top_picks,
    settle_nfl_pending_bets,
)

NOW = datetime(2026, 12, 10, 18, 0, tzinfo=timezone.utc)  # 1:00 PM ET
FUTURE = "2026-12-14T18:00:00Z"  # Monday night, still that Eastern date
TODAY = "2026-12-10T23:30:00Z"    # 6:30 PM ET on the 10th
PAST = "2026-12-10T16:00:00Z"     # already kicked
TODAY_DATE = "2026-12-10"
WEEK_DATE = "2026-12-14"


def _go_live(verdict="INFORMATIONAL-ONLY"):
    return {
        market: {
            "verdict": verdict,
            "ece": 0.05,
            "reason": "test gate",
            "recommended_threshold": 0.04,
        }
        for market in ("moneyline", "spread", "total")
    }


def _quote(ev, p_win=0.55, mkt=0.52, odds=-110):
    p_loss = round(1.0 - p_win, 6)
    return {
        "p_win": p_win,
        "p_loss": p_loss,
        "p_push": 0.0,
        "ev": ev,
        "odds": odds,
        "mkt_prob": mkt,
        "model_prob": p_win,
    }


def _candidate(game_id, market, side, ev, commence=FUTURE, game_date=WEEK_DATE, **extra):
    home, away = extra.pop("home", "BUF"), extra.pop("away", "NYJ")
    return {
        "id": f"NFL_{game_id}_{market}_{side}".upper(),
        "sport": "nfl",
        "game_id": game_id,
        "nfl_game_id": game_id,
        "season": 2026,
        "week": 14,
        "commence_time": commence,
        "game_date": game_date,
        "home_team": home,
        "away_team": away,
        "matchup": f"{away} @ {home}",
        "bet_type": market,
        "pick_type": "cover" if market == "spread" else ("win" if market == "moneyline" else side),
        "side": side,
        "team": home if side == "home" else (away if side == "away" else None),
        "opponent": away if side == "home" else (home if side == "away" else None),
        "selection": extra.pop("selection", f"{game_id} {market} {side}"),
        "line": -3.0 if market == "spread" else (44.5 if market == "total" else None),
        "odds": -110,
        "decimal_odds": round(american_to_decimal(-110), 4),
        "model_prob": 0.55,
        "raw_model_prob": 0.56,
        "novig_market_prob": 0.52,
        "market_prob": 1.0 / american_to_decimal(-110),
        "ev": ev,
        "ev_a": extra.pop("ev_a", ev),
        "ev_b": extra.pop("ev_b", ev),
        "consensus_passed": extra.pop("consensus_passed", True),
        "block_reasons": extra.pop("block_reasons", []),
        "has_questionable_qb": extra.pop("has_questionable_qb", False),
        "qb_starter_unconfirmed": extra.pop("qb_starter_unconfirmed", False),
        "injury_flag": extra.pop("injury_flag", None),
        **extra,
    }


def _slate_game(game_id, commence, home="BUF", away="NYJ"):
    return {
        "game_id": game_id,
        "espn_event_id": game_id,
        "season": 2026,
        "week": 14,
        "commence_time": commence,
        "home_team": home,
        "away_team": away,
        "matchup": f"{away} @ {home}",
        "game_date": weekly_card.eastern_date(commence),
        "neutral_site": False,
        "indoor": False,
        "venue_name": "Test Field",
        "status": "upcoming",
    }


def _scored(candidates, slate=None, games=None, **extra):
    payload = {
        "generated_at": NOW.isoformat(timespec="seconds"),
        "sport": "nfl",
        "season": 2026,
        "week": 14,
        "slate_date": WEEK_DATE,
        "source": "test",
        "go_live_status": _go_live(),
        "slate": slate if slate is not None else [
            _slate_game(c["game_id"], c["commence_time"], c["home_team"], c["away_team"])
            for c in candidates
        ],
        "games": games if games is not None else [],
        "injuries": {},
        "weather_by_event": {},
        "candidates": candidates,
    }
    payload.update(extra)
    return payload


def _spread_game(ev_a, ev_b, qb_flags=None, consensus_passed=False):
    """A stored game whose quotes are re-gated; the baked consensus is stale on purpose."""
    return {
        "game_id": "2026_14_NYJ_BUF",
        "espn_event_id": "g1",
        "season": 2026,
        "week": 14,
        "commence_time": FUTURE,
        "game_date": WEEK_DATE,
        "home_team": "BUF",
        "away_team": "NYJ",
        "matchup": "NYJ @ BUF",
        "signal_a": {"pred_margin": 4.0, "pred_total": 44.0, "home_win_prob": 0.6, "away_win_prob": 0.4},
        "signal_b": {"pred_margin": 4.0, "pred_total": 44.0, "home_win_prob": 0.58, "away_win_prob": 0.42},
        "odds": {
            "spread_line": -4.0,
            "home_spread_odds": -110,
            "away_spread_odds": -110,
        },
        "quotes_a": {"spread": {"home": _quote(ev_a), "away": _quote(-0.04)}, "total": None, "moneyline": None},
        "quotes_b": {"spread": {"home": _quote(ev_b), "away": _quote(-0.03)}, "total": None, "moneyline": None},
        "qb_flags": qb_flags or {},
        "qb_context": {},
        "diagnostics": {},
        "consensus": {
            "spread": {
                "consensus_passed": consensus_passed,
                "side": "home",
                "block_reasons": ["below_threshold"],
                "hook_penalty": 0.0,
            },
            "has_questionable_qb": False,
            "qb_starter_unconfirmed": False,
            "warnings": [],
        },
        "weather": {"indoor": False, "temp": 28, "wind": 18, "precip_pct": 20, "condition": "Snow"},
        "venue_name": "Highmark Stadium",
        "neutral_site": False,
        "team_injuries": {},
    }


class ScoringTests(unittest.TestCase):
    def test_scores_upcoming_sides_and_skips_kickoff(self):
        rows = []
        for game_id, commence, event in (
            ("2026_14_NYJ_BUF", FUTURE, "1001"),
            ("2026_14_MIA_KC", PAST, "1002"),
        ):
            home, away = game_id.split("_")[3], game_id.split("_")[2]
            base = {
                "game_id": game_id, "espn_event_id": event, "season": 2026, "week": 14,
                "commence_time": commence, "home_team": home, "away_team": away,
                "neutral_site": False, "indoor": home == "KC", "venue_name": "Stadium",
                "status": "STATUS_SCHEDULED",
            }
            rows.append({**base, "market_type": "spreads", "home_price": -110, "away_price": -110, "spread_point": -3.0})
            rows.append({**base, "market_type": "h2h", "home_price": -150, "away_price": 130})
            rows.append({**base, "market_type": "totals", "home_price": -110, "away_price": -110, "total_point": 44.5})
        odds = pd.DataFrame(rows)

        def predict(home, away, season, week, odds_dict=None, game_meta=None, weather=None, injuries_by_team=None):
            return {
                "signal_a": {
                    "home_win_prob": 0.62, "away_win_prob": 0.38,
                    "pred_margin": 3.0, "pred_total": 45.0, "margin_std": 13.0, "total_std": 13.0,
                },
                "signal_b": {
                    "home_win_prob": 0.58, "away_win_prob": 0.42,
                    "pred_margin": 2.4, "pred_total": 44.2, "margin_std": 13.0, "total_std": 13.0,
                },
                "diagnostics": {"qb_flags": {}, "qb_context": {}},
            }

        with tempfile.TemporaryDirectory() as tmp, \
                patch.object(weekly_card, "fetch_espn_nfl_odds", side_effect=AssertionError("network")), \
                patch.object(weekly_card, "fetch_espn_nfl_injuries", side_effect=AssertionError("network")), \
                patch.object(weekly_card, "fetch_espn_nfl_weather", side_effect=AssertionError("network")):
            scored = score_nfl_slate(
                odds_df=odds, injuries_by_team={}, weather_by_event={"1001": {"indoor": False, "temp": 30, "wind": 12}},
                save_snapshots=False, model_dir=tmp, now=NOW, predict_game_fn=predict,
            )
        self.assertEqual(scored["sport"], "nfl")
        self.assertEqual(scored["season"], 2026)
        self.assertEqual(scored["week"], 14)
        live = [g for g in scored["slate"] if g["status"] == "live"]
        self.assertEqual([g["game_id"] for g in live], ["2026_14_MIA_KC"])
        self.assertTrue(all(c["nfl_game_id"] == "2026_14_NYJ_BUF" for c in scored["candidates"]))
        self.assertGreaterEqual(len(scored["candidates"]), 3)
        spread = next(c for c in scored["candidates"] if c["bet_type"] == "spread" and c["side"] == "home")
        self.assertEqual(spread["id"], "NFL_2026_14_NYJ_BUF_SPREAD_HOME")
        self.assertEqual(spread["sport"], "nfl")
        self.assertEqual(spread["selection"], "BUF -3")
        self.assertEqual(spread["pick_type"], "cover")
        self.assertEqual(spread["team"], "BUF")
        total = next(c for c in scored["candidates"] if c["bet_type"] == "total" and c["side"] == "over")
        self.assertEqual(total["selection"], "NYJ @ BUF Over 44.5")
        self.assertIsNone(total["team"])
        ml = next(c for c in scored["candidates"] if c["bet_type"] == "moneyline" and c["side"] == "home")
        self.assertEqual(ml["selection"], "BUF ML")
        self.assertIsNone(ml["line"])
        game = scored["games"][0]
        self.assertIn("quotes_a", game)
        self.assertIn("quotes_b", game)
        self.assertEqual(game["odds"]["spread_line"], -3.0)
        self.assertTrue(all(row["verdict"] == "INFORMATIONAL-ONLY" for row in scored["go_live_status"].values()))

    def test_retractable_roof_indoor_overrides_outdoor_weather(self):
        from model.nfl.feature_store import _weather_features

        roofs = ("DAL", "ARI", "ATL", "HOU", "IND")
        outdoor = {
            "indoor": False, "temp": 30.0, "wind": 18.0, "precip_pct": 40.0,
            "condition": "Cold", "venue": "Retractable", "grass": False, "outdoor_temp": 30.0,
        }
        rows = []
        for home in roofs:
            base = {
                "game_id": f"2026_14_NYJ_{home}", "espn_event_id": home, "season": 2026, "week": 14,
                "commence_time": FUTURE, "home_team": home, "away_team": "NYJ",
                "neutral_site": False, "indoor": True, "venue_name": "Retractable",
                "status": "STATUS_SCHEDULED",
            }
            rows.append({**base, "market_type": "spreads", "home_price": -110, "away_price": -110, "spread_point": -3.0})
            rows.append({**base, "market_type": "h2h", "home_price": -150, "away_price": 130})
            rows.append({**base, "market_type": "totals", "home_price": -110, "away_price": -110, "total_point": 44.5})
        seen = {}

        def predict(home, away, season, week, odds_dict=None, game_meta=None, weather=None, injuries_by_team=None):
            seen[home] = {"weather": weather, "game_meta": game_meta}
            return {
                "signal_a": {
                    "home_win_prob": 0.62, "away_win_prob": 0.38,
                    "pred_margin": 3.0, "pred_total": 45.0, "margin_std": 13.0, "total_std": 13.0,
                },
                "signal_b": {
                    "home_win_prob": 0.58, "away_win_prob": 0.42,
                    "pred_margin": 2.4, "pred_total": 44.2, "margin_std": 13.0, "total_std": 13.0,
                },
                "diagnostics": {"qb_flags": {}, "qb_context": {}},
            }

        with tempfile.TemporaryDirectory() as tmp, \
                patch.object(weekly_card, "fetch_espn_nfl_odds", side_effect=AssertionError("network")), \
                patch.object(weekly_card, "fetch_espn_nfl_injuries", side_effect=AssertionError("network")), \
                patch.object(weekly_card, "fetch_espn_nfl_weather", side_effect=AssertionError("network")):
            scored = score_nfl_slate(
                odds_df=pd.DataFrame(rows),
                injuries_by_team={},
                weather_by_event={home: outdoor for home in roofs},
                save_snapshots=False, model_dir=tmp, now=NOW, predict_game_fn=predict,
            )
        self.assertEqual(outdoor["indoor"], False)
        self.assertEqual(outdoor["temp"], 30.0)
        self.assertEqual(outdoor["wind"], 18.0)
        for home in roofs:
            weather = seen[home]["weather"]
            self.assertEqual(weather["indoor"], True, home)
            self.assertEqual(weather["temp"], 70.0, home)
            self.assertEqual(weather["wind"], 0.0, home)
            self.assertEqual(weather["precip_pct"], 0.0, home)
            self.assertEqual(weather["condition"], "Cold", home)
            self.assertEqual(weather["venue"], "Retractable", home)
            self.assertEqual(weather["grass"], False, home)
            self.assertEqual(weather["outdoor_temp"], 30.0, home)
            self.assertTrue(seen[home]["game_meta"]["indoor"], home)
            feats = _weather_features(
                {"indoor": weather["indoor"], "temp": weather["temp"], "wind": weather["wind"]},
                home, False, 0.5,
            )
            self.assertEqual(feats["is_dome"], 1.0, home)
            self.assertEqual(feats["wind_mph"], 0.0, home)
            self.assertEqual(feats["temp_below_35"], 0.0, home)
        stored = {game["home_team"]: game["weather"] for game in scored["games"]}
        for home in roofs:
            self.assertEqual(stored[home]["indoor"], True, home)
            self.assertEqual(stored[home]["temp"], 70.0, home)
            self.assertEqual(stored[home]["wind"], 0.0, home)

    def test_playoff_week_is_mapped_before_espn_odds_fetch(self):
        captured = {}

        def fake_odds(season=None, week=None, season_type=None, include_completed=False,
                      save_snapshots=True, db_path=None):
            captured.update(season=season, week=week, season_type=season_type)
            return pd.DataFrame(), "test"

        with tempfile.TemporaryDirectory() as tmp, \
                patch.object(weekly_card, "fetch_espn_nfl_odds", side_effect=fake_odds), \
                patch.object(weekly_card, "fetch_espn_nfl_injuries", side_effect=AssertionError("network")), \
                patch.object(weekly_card, "fetch_espn_nfl_weather", side_effect=AssertionError("network")):
            scored = score_nfl_slate(
                season=2026, week=19, save_snapshots=False, model_dir=tmp, now=NOW,
                predict_game_fn=lambda *args, **kwargs: None,
            )
        self.assertEqual(captured, {"season": 2026, "week": 1, "season_type": 3})
        self.assertEqual(scored["season"], 2026)
        self.assertEqual(scored["week"], 19)

    def test_go_live_missing_and_corrupt(self):
        with tempfile.TemporaryDirectory() as tmp:
            missing = load_nfl_go_live_status(tmp)
            self.assertEqual(set(missing), {"moneyline", "spread", "total"})
            self.assertTrue(all(row["verdict"] == "INFORMATIONAL-ONLY" for row in missing.values()))
            path = os.path.join(tmp, "backtest_report.json")
            with open(path, "w") as handle:
                handle.write("{not json")
            self.assertEqual(load_nfl_go_live_status(tmp)["spread"]["verdict"], "INFORMATIONAL-ONLY")
            with open(path, "w") as handle:
                json.dump({"go_live": {"spread": {
                    "verdict": "GO-LIVE", "ece": 0.01, "reason": "cleared", "recommended_threshold": 0.03,
                }}}, handle)
            loaded = load_nfl_go_live_status(tmp)
            self.assertEqual(loaded["spread"]["verdict"], "GO-LIVE")
            self.assertEqual(loaded["spread"]["recommended_threshold"], 0.03)
            self.assertEqual(loaded["moneyline"]["verdict"], "INFORMATIONAL-ONLY")


class AssembleTests(unittest.TestCase):
    def _card(self, candidates, **kwargs):
        games = kwargs.pop("games", [])
        slate = kwargs.pop("slate", None)
        return assemble_nfl_card(
            _scored(candidates, slate=slate, games=games),
            bankroll=kwargs.pop("bankroll", 50),
            parlay_stake=kwargs.pop("parlay_stake", 1),
            n_picks=kwargs.pop("n_picks", 3),
            min_ev=kwargs.pop("min_ev", 0.04),
            account_balance=kwargs.pop("account_balance", 1000),
            now=NOW,
            **kwargs,
        )

    def test_kickoff_and_slate_scope(self):
        candidates = [
            _candidate("LIVE", "spread", "home", 0.20, commence=PAST, game_date=TODAY_DATE, home="KC", away="MIA"),
            _candidate("TODAY", "spread", "home", 0.12, commence=TODAY, game_date=TODAY_DATE, home="BUF", away="NYJ"),
            _candidate("SUN", "spread", "home", 0.09, commence=FUTURE, game_date=WEEK_DATE, home="DAL", away="PHI"),
        ]
        week = self._card(candidates, slate_scope="week")
        self.assertEqual([p["nfl_game_id"] for p in week["picks"]], ["TODAY", "SUN"])
        self.assertIn("MIA @ KC", week["live_games_skipped"])
        today = self._card(candidates, slate_scope="today")
        self.assertEqual([p["nfl_game_id"] for p in today["picks"]], ["TODAY"])
        self.assertTrue(weekly_card.has_tipped_off(PAST, NOW))
        self.assertFalse(weekly_card.has_tipped_off(TODAY, NOW))

    def test_questionable_qb_toggle_and_consensus_pass_over(self):
        candidates = [
            _candidate("G1", "spread", "home", 0.11, has_questionable_qb=True, injury_flag="Questionable QB"),
            _candidate(
                "G2", "spread", "home", 0.02, ev_a=0.09, ev_b=0.02, consensus_passed=False,
                block_reasons=["below_threshold", "side_disagreement"],
            ),
            _candidate("G3", "spread", "home", 0.07),
        ]
        skipped = self._card(candidates, skip_questionable_qb=True)
        self.assertEqual([p["nfl_game_id"] for p in skipped["picks"]], ["G3"])
        flagged = next(p for p in skipped["passed_over"] if p["nfl_game_id"] == "G1")
        self.assertEqual(flagged["reason"], "Questionable QB flagged (skip_questionable_qb enabled)")
        blocked = next(p for p in skipped["passed_over"] if p["nfl_game_id"] == "G2")
        self.assertIn("below the EV threshold", blocked["reason"])
        self.assertIn("Signal B disagrees", blocked["reason"])
        kept = self._card(candidates, skip_questionable_qb=False)
        self.assertEqual(kept["picks"][0]["nfl_game_id"], "G1")
        leans = kept["top_leans"]
        self.assertLessEqual(len(leans), 5)
        self.assertTrue(all(row["is_lean"] for row in leans))
        self.assertGreaterEqual(leans[0]["ev_b"], leans[-1]["ev_b"])

    def test_dynamic_min_ev_refilters_from_quotes(self):
        game = _spread_game(ev_a=0.08, ev_b=0.02, consensus_passed=False)
        slate = [_slate_game(game["game_id"], FUTURE, "BUF", "NYJ")]
        loose = assemble_nfl_card(
            _scored([], slate=slate, games=[game]), min_ev=0.01, now=NOW, account_balance=1000,
        )
        tight = assemble_nfl_card(
            _scored([], slate=slate, games=[game]), min_ev=0.04, now=NOW, account_balance=1000,
        )
        self.assertEqual([p["side"] for p in loose["picks"]], ["home"])
        self.assertTrue(loose["picks"][0]["consensus_passed"])
        self.assertEqual(tight["picks"], [])
        self.assertTrue(tight["passed_over"])
        self.assertIn("below the EV threshold", tight["passed_over"][0]["reason"])
        self.assertEqual(loose["settings"]["min_ev"], 0.01)

    def test_questionable_qb_from_live_flags(self):
        game = _spread_game(0.08, 0.08, qb_flags={"home_qb_questionable": True})
        slate = [_slate_game(game["game_id"], FUTURE, "BUF", "NYJ")]
        base = _scored([], slate=slate, games=[game])
        skipped = assemble_nfl_card(base, min_ev=0.04, skip_questionable_qb=True, now=NOW, account_balance=1000)
        allowed = assemble_nfl_card(base, min_ev=0.04, skip_questionable_qb=False, now=NOW, account_balance=1000)
        self.assertEqual(skipped["picks"], [])
        self.assertEqual(
            skipped["passed_over"][0]["reason"],
            "Questionable QB flagged (skip_questionable_qb enabled)",
        )
        self.assertEqual(allowed["picks"][0]["side"], "home")

    def test_diversify_never_takes_two_markets_from_one_game(self):
        candidates = [
            _candidate("G1", "spread", "home", 0.20),
            _candidate("G1", "spread", "away", 0.19),
            _candidate("G1", "total", "over", 0.15),
            _candidate("G2", "spread", "home", 0.10, home="KC", away="DEN"),
        ]
        strict = select_nfl_top_picks(candidates, n=3, diversify=True)
        self.assertEqual([(c["nfl_game_id"], c["bet_type"], c["side"]) for c in strict], [
            ("G1", "spread", "home"),
            ("G2", "spread", "home"),
        ])
        relaxed = select_nfl_top_picks(candidates, n=3, diversify=False)
        self.assertEqual([(c["nfl_game_id"], c["bet_type"], c["side"]) for c in relaxed], [
            ("G1", "spread", "home"),
            ("G1", "total", "over"),
            ("G2", "spread", "home"),
        ])
        card = self._card(candidates, diversify=True)
        self.assertEqual(card["selected_mode"], "diversified")
        self.assertEqual(len({p["nfl_game_id"] for p in card["picks"]}), len(card["picks"]))
        self.assertEqual(len(card["diversified_picks"]), 2)
        self.assertEqual(len(card["overall_picks"]), 3)

    def test_require_consensus_can_be_disabled(self):
        candidates = [_candidate(
            "G1", "spread", "home", 0.06, ev_a=0.02, ev_b=0.06, consensus_passed=False,
            block_reasons=["below_threshold"],
        )]
        gated = self._card(candidates, require_consensus=True)
        self.assertEqual(gated["picks"], [])
        self.assertTrue(gated["passed_over"])
        opened = self._card(candidates, require_consensus=False)
        self.assertEqual(len(opened["picks"]), 1)
        unconfirmed = self._card(
            [_candidate("G1", "spread", "home", 0.08, consensus_passed=False, qb_starter_unconfirmed=True,
                        block_reasons=["qb_starter_unconfirmed"])],
            require_consensus=False,
        )
        self.assertEqual(unconfirmed["picks"], [])
        self.assertIn("QB starter unconfirmed", unconfirmed["passed_over"][0]["reason"])

    def test_whole_dollar_growth_parlay_and_one_pick_fallback(self):
        pair = [
            _candidate("G1", "spread", "home", 0.08, home="BUF", away="NYJ"),
            _candidate("G2", "total", "over", 0.06, home="KC", away="DEN"),
        ]
        card = self._card(pair, n_picks=3, parlay_stake=1, whole_dollars=True)
        sizing = card["sizing"]
        self.assertNotIn("error", sizing)
        self.assertTrue(sizing["whole_dollars"])
        self.assertEqual(sizing["parlay"]["stake"], 1.0)
        stakes = [leg["stake"] for leg in sizing["legs"]]
        self.assertTrue(all(float(s).is_integer() for s in stakes))
        self.assertEqual(sum(stakes) + sizing["parlay"]["stake"], sizing["bankroll"])
        self.assertIn(sizing["method_used"], ("growth", "equal"))
        entries = build_nfl_ledger_entries(card["picks"], sizing, placed_at="2026-12-10T18:00:00")
        self.assertEqual(len(entries), 3)
        self.assertTrue(all(row["sport"] == "nfl" and row["status"] == "PENDING" for row in entries))
        self.assertEqual(entries[-1]["bet_type"], "parlay")
        self.assertEqual(len(entries[-1]["legs"]), 2)
        self.assertIsNone(entries[0]["actual_result"])
        self.assertIsNone(entries[0]["profit_loss"])
        no_parlay = build_nfl_ledger_entries(
            card["picks"], {**sizing, "parlay": {**sizing["parlay"], "stake": 0}},
        )
        self.assertTrue(all(row["bet_type"] != "parlay" for row in no_parlay))

        lone = self._card([pair[0]], n_picks=3, whole_dollars=True)
        one = lone["sizing"]
        self.assertEqual(one["legs"][0]["stake"], 16.0)
        self.assertIn("1/3", one["fallback_reason"])
        self.assertEqual(one["parlay"]["stake"], 0.0)
        self.assertIsNone(one["goal_k"])

    def test_ledger_entries_reject_missing_sizing(self):
        pick = _candidate("G1", "spread", "home", 0.08, selection="BUF -3")
        self.assertEqual(build_nfl_ledger_entries([], {"legs": [{"selection": "BUF -3", "stake": 1}]}), [])
        self.assertEqual(build_nfl_ledger_entries(None, None), [])
        for sizing in (None, {"error": "no bankroll", "legs": [{"selection": "BUF -3"}]}, {"legs": []}, "nope"):
            with self.assertRaises(ValueError) as ctx:
                build_nfl_ledger_entries([pick], sizing)
            self.assertIn("Valid sizing is required", str(ctx.exception))

    def test_markdown_banner_leans_and_empty_state(self):
        candidates = [_candidate(
            "G2", "spread", "home", 0.02, ev_a=0.08, ev_b=0.02, consensus_passed=False,
            block_reasons=["below_threshold"], selection="NYJ +4",
        )]
        card = self._card(candidates)
        text = render_nfl_card_markdown(card)
        self.assertIn("INFORMATIONAL-ONLY", text)
        self.assertIn("No bets cleared the consensus gate", text)
        self.assertIn("Diagnostic top leans", text)
        self.assertIn("NYJ +4", text)
        self.assertIn("below the EV threshold", text)
        self.assertIn("DOME", render_nfl_card_markdown(assemble_nfl_card(
            _scored([], slate=[{
                **_slate_game("DOME", FUTURE, "MIN", "DET"),
                "indoor": True,
                "weather": {"indoor": True},
            }]),
            now=NOW,
        )))

    def test_markdown_labels_info_only_picks_and_signal_b_ev(self):
        card = {
            "week": 14,
            "slate_date": WEEK_DATE,
            "source": "test",
            "generated_at": NOW.isoformat(timespec="seconds"),
            "settings": {"min_ev": 0.04, "slate_scope": "week"},
            "selected_mode": "diversified",
            "n_picks": 2,
            "eligible_count": 2,
            "candidates_scored": 2,
            "all_markets_informational": False,
            "go_live_status": {
                "spread": {"verdict": "INFORMATIONAL-ONLY", "reason": "ece"},
                "moneyline": {"verdict": "GO", "reason": "cleared"},
                "total": {"verdict": "GO"},
            },
            "slate": [],
            "injuries": {},
            "picks": [
                {
                    "selection": "BUF -3", "matchup": "NYJ @ BUF", "odds": -110,
                    "model_prob": 0.55, "market_prob": 0.52, "ev": 0.08,
                    "market_verdict": "INFORMATIONAL-ONLY",
                },
                {
                    "selection": "BUF ML", "matchup": "NYJ @ BUF", "odds": -150,
                    "model_prob": 0.60, "market_prob": 0.58, "ev": 0.05,
                    "market_verdict": "GO",
                },
            ],
            "passed_over": [
                {"selection": "NYJ +3", "ev": 0.021, "ev_b": 0.021, "reason": "below the EV threshold"},
            ],
        }
        text = render_nfl_card_markdown(card)
        self.assertIn("**BUF -3** [INFO-ONLY]", text)
        self.assertNotIn("**BUF ML** [INFO-ONLY]", text)
        self.assertIn("(EV B +2.1%)", text)


class ScoredSlateStoreTests(unittest.TestCase):
    def test_atomic_save_load_expiry_and_week_mismatch(self):
        scored = _scored([_candidate("G1", "spread", "home", 0.05)])
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "slate.json")
            save_nfl_scored_slate(scored, path)
            self.assertFalse(any(name.endswith(".tmp") for name in os.listdir(tmp)))
            loaded = load_nfl_scored_slate(path, max_age_minutes=30, season=2026, week=14, now=NOW)
            self.assertEqual(loaded["week"], 14)
            self.assertIsNone(load_nfl_scored_slate(path, season=2026, week=15, now=NOW))
            self.assertIsNotNone(load_nfl_scored_slate(path, season=2020, week=None, now=NOW))
            later = NOW + timedelta(minutes=31)
            self.assertIsNone(load_nfl_scored_slate(path, now=later))
            future = dict(scored)
            future["generated_at"] = (NOW + timedelta(minutes=5)).isoformat()
            save_nfl_scored_slate(future, path)
            self.assertIsNone(load_nfl_scored_slate(path, now=NOW))
            with open(path, "w") as handle:
                handle.write("{")
            self.assertIsNone(load_nfl_scored_slate(path, now=NOW))
            self.assertIsNone(load_nfl_scored_slate(os.path.join(tmp, "missing.json")))


class LedgerTests(unittest.TestCase):
    def test_log_tags_nfl_and_dedups_sqlite(self):
        picks = [
            _candidate("G1", "spread", "home", 0.08, selection="BUF -3"),
            _candidate("G2", "total", "over", 0.06, selection="DEN @ KC Over 44.5", home="KC", away="DEN"),
        ]
        card = assemble_nfl_card(
            _scored(picks), bankroll=50, parlay_stake=1, n_picks=2, min_ev=0.04,
            account_balance=1000, now=NOW, whole_dollars=True,
        )
        with tempfile.TemporaryDirectory() as tmp:
            tracker = os.path.join(tmp, "bet_tracker.json")
            db_path = os.path.join(tmp, "bets.db")
            with patch.object(daily_bet_tracker, "TRACKER_PATH", tracker), \
                    patch("model.database.DATABASE_PATH", db_path):
                added = log_nfl_card_bets(card["picks"], card["sizing"])
                again = log_nfl_card_bets(card["picks"], card["sizing"])
            self.assertEqual(again, [])
            self.assertGreaterEqual(len(added), 2)
            with open(tracker) as handle:
                bets = json.load(handle)["bets"]
            self.assertTrue(all(b["sport"] == "nfl" for b in bets))
            self.assertTrue(all(b.get("nfl_game_id") for b in bets if b["bet_type"] != "parlay"))
            self.assertIn("parlay", {b["bet_type"] for b in bets})
            conn = sqlite3.connect(db_path)
            try:
                rows = conn.execute("SELECT game_id, sport, actual_result FROM user_bets").fetchall()
            finally:
                conn.close()
            self.assertEqual(len(rows), len(added))
            self.assertTrue(all(sport == "nfl" and actual is None for _, sport, actual in rows))
            self.assertEqual({row[0] for row in rows}, set(added))


def _bet(bet_id, market, side, line, team, matchup, **extra):
    return {
        "bet_id": bet_id,
        "sport": "nfl",
        "nfl_game_id": extra.pop("nfl_game_id", bet_id),
        "season": extra.pop("season", 2026),
        "week": extra.pop("week", 14),
        "side": side,
        "bet_type": market,
        "pick_type": "cover" if market == "spread" else ("win" if market == "moneyline" else side),
        "selection": extra.pop("selection", f"{team or matchup} {market}"),
        "team": team,
        "matchup": matchup,
        "game_date": extra.pop("game_date", "2026-12-14"),
        "commence_time": extra.pop("commence_time", "2026-12-14T18:00:00Z"),
        "line": line,
        "odds": -110,
        "stake": extra.pop("stake", 10.0),
        "status": "PENDING",
        "actual_result": None,
        "profit_loss": None,
        **extra,
    }


def _score_row(game_id, home, away, home_score, away_score, completed=True, week=14, commence="2026-12-14T18:00:00Z"):
    return {
        "game_id": game_id, "espn_event_id": game_id, "season": 2026, "week": week,
        "commence_time": commence, "home_team": home, "away_team": away,
        "home_score": home_score, "away_score": away_score,
        "status": "STATUS_FINAL" if completed else "STATUS_SCHEDULED",
        "completed": completed,
        "result": None if home_score is None else home_score - away_score,
        "total": None if home_score is None else home_score + away_score,
    }


class SettlementTests(unittest.TestCase):
    def test_grades_markets_parlays_fallbacks_and_leaves_unfinal(self):
        bets = [
            _bet("SPREAD_WIN", "spread", "home", -3.0, "KC", "DEN @ KC", selection="KC -3"),
            _bet("SPREAD_LOSS", "spread", "away", 3.0, "DEN", "DEN @ KC", selection="DEN +3", nfl_game_id="SPREAD_WIN"),
            _bet("SPREAD_PUSH", "spread", "home", -7.0, "KC", "DEN @ KC", selection="KC -7", nfl_game_id="SPREAD_WIN"),
            _bet("TOTAL_WIN", "total", "over", 36.5, None, "NYJ @ BUF", selection="NYJ @ BUF Over 36.5"),
            _bet("TOTAL_LOSS", "total", "under", 36.5, None, "NYJ @ BUF", selection="NYJ @ BUF Under 36.5",
                 nfl_game_id="TOTAL_WIN"),
            _bet("TOTAL_PUSH", "total", "over", 37.0, None, "NYJ @ BUF", selection="NYJ @ BUF Over 37",
                 nfl_game_id="TOTAL_WIN"),
            _bet("ML_WIN", "moneyline", "home", None, "PHI", "DAL @ PHI", selection="PHI ML"),
            _bet("ML_LOSS", "moneyline", "away", None, "DAL", "DAL @ PHI", selection="DAL ML", nfl_game_id="ML_WIN"),
            _bet("ML_PUSH", "moneyline", "home", None, "GB", "CHI @ GB", selection="GB ML"),
            _bet("PENDING", "spread", "home", -3.0, "SEA", "ARI @ SEA", selection="SEA -3"),
            _bet("BY_WEEK", "spread", "away", 3.0, "LAC", "LAC @ LV", selection="LAC +3", nfl_game_id=None),
            _bet("BY_DATE", "spread", "home", -3.0, "SF", "SEA @ SF", selection="SF -3",
                 nfl_game_id=None, season=None, week=None),
        ]
        bets.extend([
            {**_bet("PARLAY_WIN", "parlay", None, None, None, "DEN @ KC | NYJ @ BUF", stake=1.0),
             "legs": ["SPREAD_WIN", "TOTAL_PUSH"], "decimal_odds": 4.0, "nfl_game_id": "SPREAD_WIN"},
            {**_bet("PARLAY_LOSS", "parlay", None, None, None, "DEN @ KC", stake=1.0),
             "legs": ["SPREAD_WIN", "SPREAD_LOSS"], "nfl_game_id": "SPREAD_WIN"},
            {**_bet("PARLAY_PUSH", "parlay", None, None, None, "x", stake=1.0),
             "legs": ["SPREAD_PUSH", "TOTAL_PUSH"], "nfl_game_id": "SPREAD_WIN"},
            {**_bet("PARLAY_PEND", "parlay", None, None, None, "x", stake=1.0),
             "legs": ["SPREAD_WIN", "PENDING"], "nfl_game_id": "SPREAD_WIN"},
        ])
        for bet in bets:
            if bet["bet_type"] != "parlay":
                bet["decimal_odds"] = round(american_to_decimal(-110), 4)
        scores = pd.DataFrame([
            _score_row("SPREAD_WIN", "KC", "DEN", 24, 17),          # margin +7
            _score_row("TOTAL_WIN", "BUF", "NYJ", 20, 17),          # total 37
            _score_row("ML_WIN", "PHI", "DAL", 21, 14),
            _score_row("ML_PUSH", "GB", "CHI", 14, 14),
            _score_row("PENDING", "SEA", "ARI", None, None, completed=False),
            _score_row("OTHER_WEEK", "LV", "LAC", 30, 10),         # week/team fallback
            _score_row("OTHER_DATE", "SF", "SEA", 27, 7, commence="2026-12-14T21:00:00Z"),
        ])
        # The week fallback row is the NYJ/BUF game; date fallback is SF/SEA.
        win_profit = round(10 * (american_to_decimal(-110) - 1), 2)
        self.assertEqual(grade_nfl_single(bets[0], scores)[0], "WIN")
        self.assertEqual(grade_nfl_single(bets[9], scores), None)

        with tempfile.TemporaryDirectory() as tmp:
            ledger_path = os.path.join(tmp, "bet_tracker.json")
            account_path = os.path.join(tmp, "account.json")
            db_path = os.path.join(tmp, "bets.db")
            with open(ledger_path, "w") as handle:
                json.dump({"bets": bets}, handle)
            conn = sqlite3.connect(db_path)
            create_tables(conn)
            for bet in bets:
                conn.execute(
                    "INSERT INTO user_bets (bet_type, game_id, team_or_player, stake, odds, sport) VALUES (?, ?, ?, ?, ?, ?)",
                    (bet["bet_type"], bet["bet_id"], bet["selection"], bet["stake"], bet["odds"], "nfl"),
                )
            conn.commit()
            account.set_balance(500.0, "deposit", path=account_path, ledger_bets=[])
            with patch.object(weekly_card, "fetch_espn_nfl_scores", side_effect=AssertionError("network")):
                summary = settle_nfl_pending_bets(
                    scores_df=scores, conn=conn, ledger_path=ledger_path,
                    account_path=account_path, verbose=False,
                )
            with open(ledger_path) as handle:
                graded = {b["bet_id"]: b for b in json.load(handle)["bets"]}
            expect = {
                "SPREAD_WIN": "WIN", "SPREAD_LOSS": "LOSS", "SPREAD_PUSH": "PUSH",
                "TOTAL_WIN": "WIN", "TOTAL_LOSS": "LOSS", "TOTAL_PUSH": "PUSH",
                "ML_WIN": "WIN", "ML_LOSS": "LOSS", "ML_PUSH": "PUSH",
                "PENDING": "PENDING", "BY_WEEK": "LOSS", "BY_DATE": "WIN",
                "PARLAY_WIN": "WIN", "PARLAY_LOSS": "LOSS", "PARLAY_PUSH": "PUSH",
                "PARLAY_PEND": "PENDING",
            }
            for bet_id, status in expect.items():
                self.assertEqual(graded[bet_id]["status"], status, bet_id)
            self.assertAlmostEqual(graded["SPREAD_WIN"]["profit_loss"], win_profit, places=2)
            self.assertEqual(graded["SPREAD_PUSH"]["profit_loss"], 0.0)
            self.assertEqual(graded["ML_PUSH"]["profit_loss"], 0.0)
            self.assertEqual(graded["SPREAD_LOSS"]["profit_loss"], -10.0)
            # Push-reduced: only the winning single's decimal remains.
            self.assertAlmostEqual(
                graded["PARLAY_WIN"]["profit_loss"],
                round(1 * (american_to_decimal(-110) - 1), 2),
                places=2,
            )
            self.assertEqual(graded["PARLAY_PUSH"]["profit_loss"], 0.0)
            self.assertEqual(graded["PARLAY_LOSS"]["profit_loss"], -1.0)
            self.assertEqual(summary["pending"], 2)
            pending_row = conn.execute(
                "SELECT actual_result FROM user_bets WHERE game_id = 'PENDING'"
            ).fetchone()
            self.assertIsNone(pending_row[0])
            win_row = conn.execute(
                "SELECT actual_result, profit_loss FROM user_bets WHERE game_id = 'SPREAD_WIN'"
            ).fetchone()
            self.assertEqual(win_row[0], "win")
            applied = account.get_balance(account_path)
            again = settle_nfl_pending_bets(
                scores_df=scores, conn=conn, ledger_path=ledger_path,
                account_path=account_path, verbose=False,
            )
            self.assertEqual(again["settled"], 0)
            self.assertEqual(again["account_applied"], 0)
            self.assertEqual(account.get_balance(account_path), applied)
            conn.close()

    def test_one_failed_score_fetch_does_not_block_other_weeks(self):
        bets = [
            _bet("WK14", "spread", "home", -3.0, "KC", "DEN @ KC", week=14),
            _bet("WK15", "spread", "home", -3.0, "BUF", "NYJ @ BUF", week=15,
                 commence_time="2026-12-21T18:00:00Z", game_date="2026-12-21"),
        ]
        good = pd.DataFrame([_score_row("WK15", "BUF", "NYJ", 27, 10, week=15, commence="2026-12-21T18:00:00Z")])

        def fetch(season=None, week=None, season_type=None):
            if week == 14:
                raise RuntimeError("espn down")
            return good

        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "ledger.json")
            with open(path, "w") as handle:
                json.dump({"bets": bets}, handle)
            conn = sqlite3.connect(os.path.join(tmp, "bets.db"))
            create_tables(conn)
            with patch.object(weekly_card, "fetch_espn_nfl_scores", side_effect=fetch):
                summary = settle_nfl_pending_bets(conn=conn, ledger_path=path, verbose=False)
            conn.close()
        self.assertEqual(summary["wins"], 1)
        self.assertEqual(summary["pending"], 1)

    def test_playoff_week_mapping(self):
        self.assertEqual(weekly_card._espn_score_query(2026, 14), (2026, 14, 2))
        self.assertEqual(weekly_card._espn_score_query(2026, 19), (2026, 1, 3))
        self.assertEqual(weekly_card._espn_score_query(2026, 22), (2026, 5, 3))
        self.assertEqual(weekly_card._espn_score_query(2020, 18), (2020, 1, 3))
        self.assertEqual(weekly_card._espn_score_query(2020, 17), (2020, 17, 2))
        self.assertEqual(weekly_card._espn_score_query(2026, None), (None, None, None))

    def test_manual_bets_grade_from_pick_type_and_selection(self):
        scores = pd.DataFrame([_score_row("DENKC", "KC", "DEN", 27, 14)])
        cases = [
            {
                "bet_type": "total", "pick_type": "over", "matchup": "DEN @ KC",
                "season": 2026, "week": 14, "line": 40.5,
                "selection": "DEN @ KC Over 40.5",
            },
            {
                "bet_type": "spread", "matchup": "DEN @ KC",
                "season": 2026, "week": 14, "line": -3.0, "selection": "KC -3",
            },
            {
                "bet_type": "moneyline", "matchup": "DEN @ KC",
                "season": 2026, "week": 14, "selection": "KC ML",
            },
            {
                "bet_type": "total", "matchup": "DEN @ KC",
                "season": 2026, "week": 14, "selection": "DEN @ KC Under 50.5",
            },
        ]
        for bet in cases:
            graded = grade_nfl_single(bet, scores)
            self.assertIsNotNone(graded, bet)
            self.assertEqual(graded[0], "WIN", bet["selection"])


class CrossSportSettlementTests(unittest.TestCase):
    def test_nba_and_nfl_settle_only_their_own_min_bets(self):
        """Shared abbreviation MIN must not let one settler grade the other sport."""
        nba = {
            "bet_id": "NBA_MIN", "sport": "nba", "game_date": "2026-12-14", "matchup": "MIN @ CLE",
            "bet_type": "spread", "pick_type": "cover", "selection": "MIN -4.5", "team": "MIN",
            "line": -4.5, "odds": -110, "stake": 10.0, "status": "PENDING",
            "actual_result": None, "profit_loss": None,
        }
        nfl = _bet(
            "NFL_MIN", "spread", "home", -4.5, "MIN", "GB @ MIN",
            selection="MIN -4.5", nfl_game_id="2026_14_GB_MIN",
        )
        scores = pd.DataFrame([_score_row("2026_14_GB_MIN", "MIN", "GB", 10, 24)])
        win_profit = round(10 * (american_to_decimal(-110) - 1), 2)
        with tempfile.TemporaryDirectory() as tmp:
            ledger_path = os.path.join(tmp, "bet_tracker.json")
            account_path = os.path.join(tmp, "account.json")
            conn = sqlite3.connect(os.path.join(tmp, "nba.db"))
            create_tables(conn)
            conn.execute(
                "INSERT INTO game_results (game_id, game_date, home_team, away_team, home_score, away_score, winner)"
                " VALUES ('nba1', '2026-12-14', 'CLE', 'MIN', 100, 120, 'MIN')"
            )
            for bet in (nba, nfl):
                conn.execute(
                    "INSERT INTO user_bets (bet_type, game_id, team_or_player, stake, odds, sport) VALUES (?, ?, ?, ?, ?, ?)",
                    (bet["bet_type"], bet["bet_id"], bet["selection"], bet["stake"], bet["odds"], bet["sport"]),
                )
            conn.commit()
            with open(ledger_path, "w") as handle:
                json.dump({"bets": [nba, nfl]}, handle)
            account.set_balance(100.0, "deposit", path=account_path, ledger_bets=[])

            nba_summary = settle_pending_bets(
                conn=conn, ledger_path=ledger_path, verbose=False, account_path=account_path,
            )
            with open(ledger_path) as handle:
                after_nba = {b["bet_id"]: b for b in json.load(handle)["bets"]}
            self.assertEqual(after_nba["NBA_MIN"]["status"], "WIN")
            self.assertAlmostEqual(after_nba["NBA_MIN"]["profit_loss"], win_profit, places=2)
            self.assertEqual(after_nba["NFL_MIN"]["status"], "PENDING")
            self.assertIsNone(after_nba["NFL_MIN"]["profit_loss"])
            self.assertEqual(nba_summary["pending"], 0)
            self.assertEqual(nba_summary["total_pending"], 1)
            nfl_sqlite = conn.execute(
                "SELECT actual_result FROM user_bets WHERE game_id = 'NFL_MIN'"
            ).fetchone()
            self.assertIsNone(nfl_sqlite[0])
            self.assertAlmostEqual(account.get_balance(account_path), 100.0 + win_profit, places=2)

            nfl_summary = settle_nfl_pending_bets(
                scores_df=scores, conn=conn, ledger_path=ledger_path,
                account_path=account_path, verbose=False,
            )
            with open(ledger_path) as handle:
                after_nfl = {b["bet_id"]: b for b in json.load(handle)["bets"]}
            self.assertEqual(after_nfl["NFL_MIN"]["status"], "LOSS")
            self.assertEqual(after_nfl["NFL_MIN"]["profit_loss"], -10.0)
            self.assertEqual(after_nfl["NBA_MIN"]["status"], "WIN")
            self.assertAlmostEqual(after_nfl["NBA_MIN"]["profit_loss"], win_profit, places=2)
            self.assertEqual(nfl_summary["pending"], 0)
            self.assertEqual(nfl_summary["settled"], 1)
            nba_sqlite = conn.execute(
                "SELECT actual_result FROM user_bets WHERE game_id = 'NBA_MIN'"
            ).fetchone()
            nfl_sqlite = conn.execute(
                "SELECT actual_result, profit_loss FROM user_bets WHERE game_id = 'NFL_MIN'"
            ).fetchone()
            self.assertEqual(nba_sqlite[0], "win")
            self.assertEqual(nfl_sqlite[0], "loss")
            self.assertAlmostEqual(account.get_balance(account_path), 100.0 + win_profit - 10.0, places=2)
            again = settle_nfl_pending_bets(
                scores_df=scores, conn=conn, ledger_path=ledger_path,
                account_path=account_path, verbose=False,
            )
            self.assertEqual(again["account_applied"], 0)
            self.assertAlmostEqual(account.get_balance(account_path), 100.0 + win_profit - 10.0, places=2)
            conn.close()


class CliTests(unittest.TestCase):
    def test_settle_only_does_not_build_a_card(self):
        with patch.object(weekly_card, "settle_nfl_pending_bets", return_value={"settled": 0, "pending": 0}) as settle, \
                patch.object(weekly_card, "score_nfl_slate", side_effect=AssertionError("scored")):
            code = weekly_card.main(["--settle", "--no-card"])
        self.assertEqual(code, 0)
        settle.assert_called_once()


if __name__ == "__main__":
    unittest.main()
