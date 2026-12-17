"""Phase 2 Milestone 3: NFL prop card, ladders, ledger, and settlement.

Zero-network unit tests (temp DBs / temp JSON / mocks) cover alt-line
ladder grouping, the honest two-tier card, shared-ledger logging, and
automated ESPN boxscore settlement (direct grading, weekly-card wiring,
and standalone ``user_bets`` settlement) including DNP voids, active
zero-yard players via DB snaps, manual-bet parsing, and bidirectional
cross-sport isolation. One live read-only smoke test (Week 14 event
401873109) skips when the feed/models are unavailable.
"""

import contextlib
import hashlib
import io
import json
import os
import sqlite3
import tempfile
import unittest
from datetime import datetime, timedelta, timezone
from unittest.mock import patch

import pandas as pd

import config
from model import account, outcome_tracker
from model.daily_card import american_to_decimal
from model.database import create_tables
from model.nfl import prop_card, weekly_card
from model.nfl.database import upsert_player_week_stats
from model.nfl.data_sync import normalize_nfl_player_name
from model.nfl.espn_props import best_lines_by_player_prop
from model.nfl.prop_card import (
    assemble_nfl_prop_card,
    build_alt_line_ladders,
    build_nfl_prop_bet_record,
    grade_nfl_prop,
    log_nfl_prop_bet,
    normalize_nfl_prop_type,
    render_nfl_prop_card_markdown,
    save_nfl_prop_card,
    score_nfl_props_slate,
    settle_nfl_user_bets,
)

NOW = datetime(2026, 12, 10, 18, 0, tzinfo=timezone.utc)
FUTURE = "2026-12-14T18:00:00Z"
PAST = "2026-12-10T16:00:00Z"
GAME = "2026_14_MIN_NE"
ESPN1 = "401873109"
GAME2 = "2026_14_NYJ_BUF"
ESPN2 = "401873110"
DATE = "2026-12-14"
CAL = "CALIBRATED / INFORMATIONAL-ONLY"


# ---------------------------------------------------------------------------
# Factories
# ---------------------------------------------------------------------------
def _scored_row(**overrides):
    row = {
        "game_id": GAME,
        "espn_event_id": ESPN1,
        "season": 2026,
        "week": 14,
        "commence_time": FUTURE,
        "game_date": DATE,
        "home_team": "NE",
        "away_team": "MIN",
        "status": "STATUS_SCHEDULED",
        "player_id": "00-ALPHA",
        "espn_player_id": "111",
        "player_name": "Alpha Receiver",
        "position": "WR",
        "team": "MIN",
        "opponent": "NE",
        "bookmaker": "DraftKings",
        "prop_type": "Passing Yards",
        "is_alternate": False,
        "over_only": False,
        "line": 224.5,
        "display_line": "224.5",
        "over_price": -115.0,
        "under_price": -115.0,
        "odds_estimated": True,
        "pricing_mode": "ESTIMATED_MAIN_ODDS",
        "model_status": CAL,
        "in_training_population": True,
        "prior_games": 10.0,
        "injury_status": None,
        "proj_mean": 260.0,
        "proj_median": 255.0,
        "proj_std": 55.0,
        "p_over": 0.60,
        "p_under": 0.40,
        "p_push": 0.0,
        "fair_over_odds": -150.0,
        "fair_under_odds": 150.0,
        "min_profitable_over_odds": -135.0,
        "min_profitable_under_odds": 165.0,
        "over_ev": 0.12,
        "under_ev": -0.08,
        "best_side": None,
        "best_ev": 0.12,
        "kelly_stake_frac": 0.0,
        "model_prob": 0.60,
        "model_ev": 0.12,
    }
    row.update(overrides)
    return row


def _fair_row(**overrides):
    base = _scored_row(
        is_alternate=True, over_only=True, line=259.5, display_line="260+",
        over_price=None, under_price=None, odds_estimated=True,
        pricing_mode="FAIR_ODDS_ONLY", p_over=0.48, p_under=0.52,
        fair_over_odds=108.0, fair_under_odds=None,
        min_profitable_over_odds=125.0, min_profitable_under_odds=None,
        over_ev=None, under_ev=None, best_ev=None, model_prob=0.48, model_ev=None,
    )
    base.update(overrides)
    return base


def _go_row(**overrides):
    base = _scored_row(
        pricing_mode="LIVE_BOOK_ODDS", odds_estimated=False, model_status="GO-LIVE",
        over_price=-110.0, under_price=-110.0, best_side="over",
        kelly_stake_frac=0.03,
    )
    base.update(overrides)
    return base


def _slate(rows, **extra):
    payload = {
        "sport": "nfl",
        "season": 2026,
        "week": 14,
        "slate_date": DATE,
        "source": "test",
        "generated_at": NOW.isoformat(timespec="seconds"),
        "go_live_markets": {"Passing Yards": CAL, "Receiving Yards": CAL},
        "informational_only": True,
        "live_games_skipped": [],
        "props_df": pd.DataFrame(rows),
        "props": rows,
        "injuries": {},
    }
    payload.update(extra)
    return payload


def _stats(espn_id="111", player_id="00-ALPHA", name="Alpha Receiver", **fields):
    stats = {
        "espn_player_id": str(espn_id),
        "espn_id": str(espn_id),
        "player_id": player_id,
        "gsis_id": player_id,
        "player_name": name,
        "display_name": name,
        "norm_name": normalize_nfl_player_name(name),
        "normalized_name": normalize_nfl_player_name(name),
        "position": "QB",
        "team": "MIN",
        "active_in_boxscore": True,
        "played_snaps": True,
        "listed_out": False,
        "dnp": False,
        "injury_status": None,
        "passing_yards": 0,
        "passing_tds": 0,
        "completions": 0,
        "attempts": 0,
        "interceptions": 0,
        "rushing_yards": 0,
        "rushing_tds": 0,
        "carries": 0,
        "receiving_yards": 0,
        "receiving_tds": 0,
        "receptions": 0,
        "targets": 0,
        "kick_return_tds": 0,
        "punt_return_tds": 0,
        "defensive_tds": 0,
        "defensive_tds_raw": 0,
        "interception_tds": 0,
        "fumble_recovery_tds": 0,
        "anytime_tds": 0,
    }
    stats.update(fields)
    return stats


def _lookup(stats):
    return {
        str(stats.get("espn_player_id")): stats,
        str(stats.get("player_id")): stats,
        stats.get("norm_name"): stats,
    }


def _score_row(game_id=GAME, espn=ESPN1, home="NE", away="MIN", home_score=27, away_score=20,
               completed=True, commence=FUTURE, week=14):
    return {
        "game_id": game_id, "espn_event_id": espn, "season": 2026, "week": week,
        "commence_time": commence, "home_team": home, "away_team": away,
        "home_score": home_score if completed else None,
        "away_score": away_score if completed else None,
        "status": "STATUS_FINAL" if completed else "STATUS_SCHEDULED",
        "completed": completed,
        "result": (home_score - away_score) if completed else None,
        "total": (home_score + away_score) if completed else None,
    }


def _prop_bet(**overrides):
    bet = {
        "bet_id": "PROP1",
        "sport": "nfl",
        "bet_type": "player_prop",
        "nfl_game_id": GAME,
        "game_id": GAME,
        "espn_event_id": ESPN1,
        "season": 2026,
        "week": 14,
        "game_date": DATE,
        "commence_time": FUTURE,
        "matchup": "MIN @ NE",
        "player_id": "00-ALPHA",
        "espn_player_id": "111",
        "player_name": "Alpha Receiver",
        "team": "MIN",
        "opponent": "NE",
        "position": "QB",
        "prop_type": "Passing Yards",
        "is_alternate": False,
        "line": 224.5,
        "display_line": "224.5",
        "side": "over",
        "pick_type": "over",
        "prediction": "over",
        "selection": "Alpha Receiver Over 224.5 Passing Yards",
        "team_or_player": "Alpha Receiver",
        "odds": -110,
        "decimal_odds": round(american_to_decimal(-110), 4),
        "stake": 10.0,
        "status": "PENDING",
        "actual_result": None,
        "profit_loss": None,
    }
    bet.update(overrides)
    return bet


# ---------------------------------------------------------------------------
# Ladders
# ---------------------------------------------------------------------------
class LadderTests(unittest.TestCase):
    def test_grouping_ascending_main_best_priced_and_sweet_spot(self):
        rows = [
            _fair_row(line=299.5, display_line="300+", p_over=0.30, p_under=0.70,
                      fair_over_odds=233.0, min_profitable_over_odds=260.0),
            _scored_row(),  # main estimated, ev +0.12
            _fair_row(),    # 260+ p .48
            _fair_row(line=199.5, display_line="200+", p_over=0.75, p_under=0.25,
                      fair_over_odds=-300.0, min_profitable_over_odds=-260.0),
            _scored_row(line=224.5, display_line="225+", is_alternate=True, over_only=True,
                        pricing_mode="LIVE_BOOK_ODDS", odds_estimated=False,
                        over_price=-105.0, under_price=None, over_ev=0.02, under_ev=None,
                        best_ev=0.02, bookmaker="BookTwo"),
        ]
        ladders = build_alt_line_ladders(rows)
        self.assertEqual(len(ladders), 1)
        ladder = ladders[0]
        self.assertEqual(ladder["player_name"], "Alpha Receiver")
        self.assertEqual(ladder["game_id"], GAME)
        self.assertEqual(ladder["espn_player_id"], "111")
        self.assertEqual(ladder["proj_mean"], 260.0)
        self.assertTrue(ladder["in_training_population"])
        self.assertEqual([r["line"] for r in ladder["rungs"]], [199.5, 224.5, 224.5, 259.5, 299.5])
        self.assertIsNotNone(ladder["main_line"])
        self.assertFalse(ladder["main_line"]["is_alternate"])
        self.assertEqual(ladder["main_line"]["display_line"], "224.5")
        # LIVE rung preferred over the higher-EV estimated main line.
        best = ladder["best_priced_rung"]
        self.assertEqual(best["pricing_mode"], "LIVE_BOOK_ODDS")
        self.assertEqual(best["display_line"], "225+")
        self.assertEqual(best["game_id"], GAME)
        self.assertEqual(best["commence_time"], FUTURE)
        self.assertEqual(best["best_over_book"], "BookTwo")
        self.assertTrue(best["over_only"])
        self.assertEqual(best["side"], "over")
        self.assertAlmostEqual(best["ev"], 0.02)
        # Sweet spot: in [0.30, 0.70], closest p_over to 0.50.
        sweet = ladder["sweet_spot_milestone"]
        self.assertEqual(sweet["display_line"], "260+")
        self.assertAlmostEqual(sweet["p_over"], 0.48)
        self.assertEqual(sweet["fair_over_odds"], 108.0)
        self.assertEqual(sweet["min_profitable_over_odds"], 125.0)

    def test_sweet_spot_falls_back_to_closest_overall(self):
        rows = [
            _fair_row(line=299.5, display_line="300+", p_over=0.10),
            _fair_row(line=274.5, display_line="275+", p_over=0.20),
        ]
        ladder = build_alt_line_ladders(rows)[0]
        self.assertEqual(ladder["sweet_spot_milestone"]["display_line"], "275+")
        self.assertIsNone(ladder["main_line"])
        # Never fabricated on FAIR_ODDS_ONLY-only ladders.
        self.assertIsNone(ladder["best_priced_rung"])

    def test_unresolved_players_never_collapse_but_named_ones_merge(self):
        ghost = [
            _scored_row(player_id=None, espn_player_id=None, player_name=None, line=100.5),
            _scored_row(player_id=None, espn_player_id=None, player_name=None, line=200.5),
        ]
        self.assertEqual(len(build_alt_line_ladders(ghost)), 2)
        named = [
            _scored_row(player_id=None, espn_player_id=None, line=100.5),
            _scored_row(player_id=None, espn_player_id=None, line=200.5),
        ]
        self.assertEqual(len(build_alt_line_ladders(named)), 1)

    def test_best_lines_keeps_main_and_milestone_at_same_line_separate(self):
        rows = [
            _scored_row(line=224.5, display_line="224.5", is_alternate=False,
                        over_price=-110.0, under_price=-110.0, bookmaker="DK"),
            _scored_row(line=224.5, display_line="225+", is_alternate=True, over_only=True,
                        over_price=-105.0, under_price=None, bookmaker="DK"),
            _scored_row(line=224.5, display_line="224.5", is_alternate=False,
                        over_price=-105.0, under_price=-115.0, bookmaker="BookTwo"),
        ]
        best = best_lines_by_player_prop(pd.DataFrame(rows))
        self.assertEqual(len(best), 2)
        main = best[best["is_alternate"] == False].iloc[0]  # noqa: E712
        self.assertEqual(main["best_over_price"], -105.0)
        self.assertEqual(main["best_over_book"], "BookTwo")
        self.assertEqual(main["best_under_price"], -110.0)


# ---------------------------------------------------------------------------
# Card assembly
# ---------------------------------------------------------------------------
class AssembleTests(unittest.TestCase):
    def test_informational_card_has_no_actionable_stake(self):
        rows = [
            _scored_row(),  # ESTIMATED main, raw EV +12%
            _fair_row(),
            _scored_row(player_id="00-BETA", espn_player_id="222", player_name="Beta Runner",
                        team="NE", opponent="MIN", position="RB", prop_type="Anytime TD",
                        is_alternate=False, over_only=True, line=0.5, display_line="Anytime TD",
                        over_price=None, under_price=None, odds_estimated=True,
                        pricing_mode="FAIR_ODDS_ONLY", p_over=0.45, p_under=0.55,
                        fair_over_odds=122.0, min_profitable_over_odds=140.0,
                        over_ev=None, under_ev=None, best_ev=None),
            _fair_row(player_id="00-OUT", espn_player_id="333", player_name="Out Player",
                      injury_status="Out"),
        ]
        card = assemble_nfl_prop_card(_slate(rows), bankroll=100.0, now=NOW)
        self.assertEqual(card["actionable_picks"], [])
        self.assertEqual(card["total_recommended_stake"], 0.0)
        self.assertTrue(card["informational_only"])
        self.assertIn("INFORMATIONAL-ONLY", card["go_live_banner"])
        self.assertIn("GO-LIVE", card["go_live_banner"])
        self.assertEqual(len(card["priced_leans"]), 1)
        lean = card["priced_leans"][0]
        self.assertEqual(lean["stake"], 0.0)
        self.assertTrue(lean["is_informational"])
        self.assertEqual(lean["pricing_badge"], "[EST -115]")
        self.assertEqual(lean["selection"], "Alpha Receiver Over 224.5 Passing Yards")
        fair_names = [t["player_name"] for t in card["fair_odds_shopping"]]
        self.assertIn("Alpha Receiver", fair_names)
        self.assertIn("Beta Runner", fair_names)
        self.assertNotIn("Out Player", fair_names)
        for target in card["fair_odds_shopping"]:
            self.assertEqual(target["stake"], 0.0)
            self.assertTrue(target["is_informational"])
            self.assertEqual(target["pricing_badge"], "[FAIR ODDS ONLY]")
            self.assertIsNotNone(target["fair_over_odds"])
            self.assertIsNotNone(target["min_profitable_over_odds"])
        text = render_nfl_prop_card_markdown(card)
        self.assertIn("INFORMATIONAL-ONLY", text)
        self.assertIn("[EST -115]", text)
        self.assertIn("[FAIR ODDS ONLY]", text)

    def _go_rows(self):
        return [
            _go_row(player_id="00-A", espn_player_id="101", player_name="Alpha QB",
                    prop_type="Passing Yards", line=224.5, display_line="224.5",
                    over_ev=0.12, best_ev=0.12, kelly_stake_frac=0.04),
            _go_row(player_id="00-A", espn_player_id="101", player_name="Alpha QB",
                    prop_type="Passing Yards", line=259.5, display_line="260+",
                    is_alternate=True, over_only=True, over_price=140.0, under_price=None,
                    over_ev=0.18, under_ev=None, best_ev=0.18, kelly_stake_frac=0.05),
            _go_row(player_id="00-A", espn_player_id="101", player_name="Alpha QB",
                    prop_type="Receptions", line=5.5, display_line="5.5", position="QB",
                    over_ev=0.10, best_ev=0.10, kelly_stake_frac=0.03),
            _go_row(player_id="00-B", espn_player_id="102", player_name="Beta WR",
                    prop_type="Receiving Yards", line=84.5, display_line="84.5",
                    over_ev=0.11, best_ev=0.11, kelly_stake_frac=0.03),
            _go_row(player_id="00-C", espn_player_id="103", player_name="Gamma RB",
                    prop_type="Rushing Yards", line=49.5, display_line="49.5",
                    over_ev=0.09, best_ev=0.09, kelly_stake_frac=0.03),
            _go_row(player_id="00-D", espn_player_id="104", player_name="Delta TE",
                    game_id=GAME2, espn_event_id=ESPN2, home_team="BUF", away_team="NYJ",
                    team="NYJ", opponent="BUF", matchup="NYJ @ BUF",
                    prop_type="Receiving Yards", line=44.5, display_line="44.5",
                    position="TE", over_ev=0.20, best_ev=0.20, kelly_stake_frac=0.04,
                    injury_status="Questionable"),
            _go_row(player_id="00-E", espn_player_id="105", player_name="Echo RB",
                    game_id=GAME2, espn_event_id=ESPN2, home_team="BUF", away_team="NYJ",
                    team="NYJ", opponent="BUF", matchup="NYJ @ BUF",
                    prop_type="Rushing Yards", line=39.5, display_line="39.5",
                    over_ev=0.20, best_ev=0.20, kelly_stake_frac=0.04, injury_status="Out"),
            _go_row(player_id="00-F", espn_player_id="106", player_name="Foxtrot WR",
                    game_id=GAME2, espn_event_id=ESPN2, home_team="BUF", away_team="NYJ",
                    team="NYJ", opponent="BUF", matchup="NYJ @ BUF",
                    prop_type="Receiving Yards", line=54.5, display_line="54.5",
                    over_ev=0.20, best_ev=0.20, kelly_stake_frac=0.04, prior_games=0.0),
            _go_row(player_id="00-G", espn_player_id="107", player_name="Golf WR",
                    game_id=GAME2, espn_event_id=ESPN2, home_team="BUF", away_team="NYJ",
                    team="NYJ", opponent="BUF", matchup="NYJ @ BUF",
                    prop_type="Receiving Yards", line=64.5, display_line="64.5",
                    over_ev=0.20, best_ev=0.20, kelly_stake_frac=0.04,
                    in_training_population=False),
            _go_row(player_id="00-H", espn_player_id="108", player_name="Hotel QB",
                    game_id=GAME2, espn_event_id=ESPN2, home_team="BUF", away_team="NYJ",
                    team="BUF", opponent="NYJ", matchup="NYJ @ BUF",
                    prop_type="Passing TDs", line=1.5, display_line="1.5", position="QB",
                    over_ev=0.08, best_ev=0.08, kelly_stake_frac=0.02),
        ]

    def test_go_live_actionable_diversified_sized_and_filtered(self):
        rows = self._go_rows()
        slate = _slate(rows, go_live_markets={"Passing Yards": "GO-LIVE"},
                       informational_only=False)
        card = assemble_nfl_prop_card(slate, bankroll=100.0, now=NOW)
        picks = card["actionable_picks"]
        self.assertEqual([p["player_name"] for p in picks],
                         ["Alpha QB", "Beta WR", "Hotel QB"])
        # Best EV rung (260+ alt, kelly 5%) wins for Alpha; whole dollars.
        self.assertEqual(picks[0]["line"], 259.5)
        self.assertEqual(picks[0]["display_line"], "260+")
        self.assertEqual(picks[0]["stake"], 5.0)
        self.assertEqual([p["stake"] for p in picks], [5.0, 3.0, 2.0])
        self.assertTrue(all(float(p["stake"]).is_integer() for p in picks))
        self.assertTrue(all(float(p["stake"]) <= 25.0 for p in picks))
        self.assertEqual(card["total_recommended_stake"], 10.0)
        self.assertFalse(card["informational_only"])
        reasons = {}
        for entry in card["passed_over"]:
            reasons.setdefault(entry["player_name"], []).append(entry["reason"])
        self.assertTrue(any("best-EV rung" in r for r in reasons["Alpha QB"]))
        self.assertTrue(any("per-player cap" in r for r in reasons["Alpha QB"]))
        self.assertTrue(any("per-game cap" in r for r in reasons["Gamma RB"]))
        self.assertTrue(any("Questionable" in r for r in reasons["Delta TE"]))
        self.assertTrue(any("Out" in r for r in reasons["Echo RB"]))
        self.assertTrue(any("prior games" in r for r in reasons["Foxtrot WR"]))
        self.assertTrue(any("out of training population" in r for r in reasons["Golf WR"]))

        allowed = assemble_nfl_prop_card(slate, bankroll=100.0, now=NOW, skip_questionable=False)
        self.assertIn("Delta TE", [p["player_name"] for p in allowed["actionable_picks"]])

        one_per_game = assemble_nfl_prop_card(slate, bankroll=100.0, now=NOW, max_per_game=1)
        self.assertEqual([p["player_name"] for p in one_per_game["actionable_picks"]],
                         ["Alpha QB", "Hotel QB"])

    def test_kelly_stake_capped_at_weekly_exposure(self):
        rows = [_go_row(kelly_stake_frac=0.50, over_ev=0.20, best_ev=0.20)]
        card = assemble_nfl_prop_card(_slate(rows), bankroll=100.0, now=NOW)
        self.assertEqual(len(card["actionable_picks"]), 1)
        self.assertEqual(card["actionable_picks"][0]["stake"], 25.0)

    def test_save_card_atomic_round_trip(self):
        card = assemble_nfl_prop_card(_slate([_scored_row()]), bankroll=100.0, now=NOW)
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "nfl_prop_card.json")
            save_nfl_prop_card(card, path)
            with open(path) as handle:
                loaded = json.load(handle)
            self.assertEqual(loaded["sport"], "nfl")
            self.assertEqual(loaded["total_recommended_stake"], 0.0)
            self.assertFalse(any(n.endswith(".tmp") for n in os.listdir(tmp)))


# ---------------------------------------------------------------------------
# Ledger logging
# ---------------------------------------------------------------------------
class LedgerTests(unittest.TestCase):
    def test_build_record_is_canonical_and_deterministic(self):
        row = _scored_row()
        record = build_nfl_prop_bet_record(row, 5.0, side="over", odds=-110, bookmaker="FanDuel")
        again = build_nfl_prop_bet_record(dict(row), 10.0, side="over", odds=-110, bookmaker="FanDuel")
        self.assertEqual(record["bet_id"], again["bet_id"])
        self.assertTrue(record["bet_id"].startswith("NFL_PROP_"))
        self.assertEqual(record["sport"], "nfl")
        self.assertEqual(record["bet_type"], "player_prop")
        self.assertEqual(record["status"], "PENDING")
        self.assertEqual(record["nfl_game_id"], GAME)
        self.assertEqual(record["game_id"], GAME)
        self.assertEqual(record["espn_event_id"], ESPN1)
        self.assertEqual(record["season"], 2026)
        self.assertEqual(record["week"], 14)
        self.assertEqual(record["player_name"], "Alpha Receiver")
        self.assertEqual(record["prop_type"], "Passing Yards")
        self.assertEqual(record["line"], 224.5)
        self.assertEqual(record["side"], "over")
        self.assertEqual(record["odds"], -110)
        self.assertEqual(record["stake"], 5.0)
        self.assertEqual(record["bookmaker"], "FanDuel")
        self.assertEqual(record["pricing_mode"], "ESTIMATED_MAIN_ODDS")
        self.assertIsNone(record["actual_result"])
        self.assertIsNone(record["profit_loss"])

    def test_log_dedups_and_syncs_sqlite(self):
        record = build_nfl_prop_bet_record(_scored_row(), 5.0, side="over", odds=-110)
        with tempfile.TemporaryDirectory() as tmp:
            ledger_path = os.path.join(tmp, "bet_tracker.json")
            conn = sqlite3.connect(os.path.join(tmp, "bets.db"))
            create_tables(conn)
            try:
                self.assertTrue(log_nfl_prop_bet(record, ledger_path=ledger_path, conn=conn, now=NOW))
                self.assertFalse(log_nfl_prop_bet(record, ledger_path=ledger_path, conn=conn, now=NOW))
                with open(ledger_path) as handle:
                    bets = json.load(handle)["bets"]
                self.assertEqual(len(bets), 1)
                self.assertEqual(bets[0]["sport"], "nfl")
                self.assertEqual(bets[0]["bet_type"], "player_prop")
                row = conn.execute(
                    """SELECT bet_type, game_id, team_or_player, prop_type, line,
                              prediction, stake, odds, model_prob, model_ev, sport
                       FROM user_bets"""
                ).fetchone()
                self.assertAlmostEqual(row[9], 0.60 * (100 / 110) - 0.40)
                self.assertEqual(row[:9] + row[10:], ("player_prop", record["bet_id"], "Alpha Receiver",
                                       "Passing Yards", 224.5, "over", 5.0, -110.0,
                                       0.60, "nfl"))
                count = conn.execute("SELECT COUNT(*) FROM user_bets").fetchone()[0]
                self.assertEqual(count, 1)
            finally:
                conn.close()


# ---------------------------------------------------------------------------
# Slate scoring (mocked predictor / feeds)
# ---------------------------------------------------------------------------
class ScoreSlateTests(unittest.TestCase):
    def _fake_predict(self, captured):
        def fake(props_df, game_meta_by_id=None, injuries_by_team=None,
                 weather_by_game=None, db_path=None, model_dir=None,
                 allow_informational_stakes=False, **kwargs):
            captured["df"] = props_df.copy()
            captured["weather"] = weather_by_game
            captured["meta"] = game_meta_by_id
            captured["allow"] = allow_informational_stakes
            out = props_df.copy().reset_index(drop=True)
            for col in ("proj_mean", "proj_median", "proj_std", "p_over", "p_under",
                        "p_push", "fair_over_odds", "fair_under_odds",
                        "min_profitable_over_odds", "min_profitable_under_odds",
                        "over_ev", "under_ev", "best_side", "best_ev",
                        "kelly_stake_frac", "pricing_mode", "model_status",
                        "in_training_population", "prior_games"):
                if col not in out.columns:
                    out[col] = None
            out["proj_mean"] = 260.0
            out["p_over"] = 0.55
            out["p_under"] = 0.45
            out["model_status"] = CAL
            out["in_training_population"] = True
            out["prior_games"] = 10.0
            out["best_side"] = None
            out["kelly_stake_frac"] = 0.0
            priced = out["over_price"].notna() | out["under_price"].notna()
            out.loc[priced, "pricing_mode"] = "ESTIMATED_MAIN_ODDS"
            out.loc[priced, "over_ev"] = 0.10
            out.loc[~priced, "pricing_mode"] = "FAIR_ODDS_ONLY"
            out.loc[~priced, "over_ev"] = None
            return out
        return fake

    def test_score_filters_live_best_lines_weather_and_injury(self):
        main_dk = _scored_row(bookmaker="DraftKings", over_price=-110.0, under_price=-110.0)
        main_b2 = _scored_row(bookmaker="BookTwo", over_price=-105.0, under_price=-115.0)
        milestone = _fair_row()
        live = _scored_row(game_id="2026_14_MIA_KC", espn_event_id="999", home_team="KC",
                           away_team="MIA", matchup="MIA @ KC", commence_time=PAST,
                           player_id="00-LIVE", espn_player_id="999", player_name="Live Player")
        raw = pd.DataFrame([main_dk, main_b2, milestone, live])
        odds = pd.DataFrame([
            {"game_id": GAME, "espn_event_id": ESPN1, "season": 2026, "week": 14,
             "commence_time": FUTURE, "home_team": "NE", "away_team": "MIN",
             "market_type": "spreads", "spread_point": -3.0, "indoor": True,
             "neutral_site": False, "venue_name": "Dome-ish"},
            {"game_id": GAME, "espn_event_id": ESPN1, "season": 2026, "week": 14,
             "commence_time": FUTURE, "home_team": "NE", "away_team": "MIN",
             "market_type": "totals", "total_point": 44.5, "indoor": True,
             "neutral_site": False, "venue_name": "Dome-ish"},
        ])
        outdoor = {"indoor": False, "temp": 30.0, "wind": 18.0, "precip_pct": 40.0,
                   "condition": "Cold"}
        captured = {}
        with tempfile.TemporaryDirectory() as tmp, \
                patch.object(prop_card, "fetch_espn_nfl_odds", side_effect=AssertionError("network")), \
                patch.object(prop_card, "fetch_nfl_player_props", side_effect=AssertionError("network")), \
                patch.object(prop_card, "predict_nfl_props", self._fake_predict(captured)):
            scored = score_nfl_props_slate(
                season=2026, week=14, props_df=raw, odds_df=odds,
                injuries_by_team={"MIN": [{"player": "Alpha Receiver", "espn_id": "111",
                                            "status": "Questionable"}]},
                weather_by_game={GAME: outdoor}, save_snapshots=False,
                model_dir=tmp, now=NOW,
            )
        self.assertEqual(scored["live_games_skipped"], ["MIA @ KC"])
        self.assertFalse(captured["allow"])
        # Non-mutating indoor normalization, identical to weekly_card.
        self.assertEqual(outdoor["temp"], 30.0)
        self.assertFalse(outdoor["indoor"])
        weather = captured["weather"][GAME]
        self.assertTrue(weather["indoor"])
        self.assertEqual(weather["temp"], 70.0)
        self.assertEqual(weather["wind"], 0.0)
        self.assertEqual(weather["precip_pct"], 0.0)
        self.assertEqual(weather["condition"], "Cold")
        # Best-line shopping collapsed the two books into one priced main row.
        seen = captured["df"]
        self.assertEqual(len(seen), 2)
        main = seen[seen["is_alternate"] == False].iloc[0]  # noqa: E712
        self.assertEqual(main["over_price"], -105.0)
        self.assertEqual(main["best_over_book"], "BookTwo")
        self.assertEqual(main["best_under_price"], -110.0)
        # Scored output: only upcoming rows, injury surfaced, honest verdicts.
        self.assertEqual(len(scored["props"]), 2)
        self.assertTrue(all(r["injury_status"] == "Questionable" for r in scored["props"]))
        self.assertEqual(scored["go_live_markets"], {"Passing Yards": CAL})
        self.assertTrue(scored["informational_only"])
        self.assertEqual(scored["season"], 2026)
        self.assertEqual(scored["week"], 14)
        self.assertEqual(scored["slate_date"], DATE)
        self.assertEqual(len(scored["ladders"]), 1)
        self.assertEqual(len(scored["ladders"][0]["rungs"]), 2)

    def test_score_graceful_fallback_when_odds_and_injuries_fail(self):
        raw = pd.DataFrame([_scored_row()])
        captured = {}
        with tempfile.TemporaryDirectory() as tmp, \
                patch.object(prop_card, "fetch_espn_nfl_odds", side_effect=RuntimeError("down")), \
                patch.object(prop_card, "fetch_espn_nfl_injuries", side_effect=RuntimeError("down")), \
                patch.object(prop_card, "predict_nfl_props", self._fake_predict(captured)):
            scored = score_nfl_props_slate(
                props_df=raw, odds_df=None, injuries_by_team=None,
                weather_by_game=None, save_snapshots=False, model_dir=tmp, now=NOW,
            )
        self.assertEqual(len(scored["props"]), 1)
        self.assertIsNone(scored["props"][0]["injury_status"])
        self.assertEqual(scored["injuries"], {})


# ---------------------------------------------------------------------------
# Settlement: direct grading
# ---------------------------------------------------------------------------
class GradePropTests(unittest.TestCase):
    def _scores(self, completed=True, game_id=GAME, espn=ESPN1):
        return pd.DataFrame([_score_row(game_id=game_id, espn=espn, completed=completed)])

    def test_normalize_shorthands(self):
        cases = {
            "Pass Yds": "Passing Yards",
            "Rush Yds": "Rushing Yards",
            "Rec Yds": "Receiving Yards",
            "Rec": "Receptions",
            "ATD": "Anytime TD",
            "Anytime Touchdown": "Anytime TD",
            "Pass TDs": "Passing TDs",
            "passing_yards": "Passing Yards",
            "Points": None,
            "": None,
            None: None,
        }
        for raw, expected in cases.items():
            self.assertEqual(normalize_nfl_prop_type(raw), expected, raw)

    def test_over_under_and_exact_push(self):
        stats = _stats(passing_yards=260, passing_tds=2)
        box = {ESPN1: _lookup(stats)}
        scores = self._scores()
        win = grade_nfl_prop(_prop_bet(), scores, box)
        self.assertEqual(win["status"], "WIN")
        self.assertEqual(win["actual"], 260.0)
        self.assertAlmostEqual(win["profit_loss"], 9.09, places=2)
        loss = grade_nfl_prop(_prop_bet(side="under", pick_type="under", prediction="under"), scores, box)
        self.assertEqual(loss["status"], "LOSS")
        self.assertEqual(loss["profit_loss"], -10.0)
        push = grade_nfl_prop(_prop_bet(line=260.0, display_line="260"), scores, box)
        self.assertEqual(push["status"], "PUSH")
        self.assertEqual(push["profit_loss"], 0.0)
        self.assertIsNone(grade_nfl_prop(_prop_bet(), self._scores(completed=False), box))
        self.assertIsNone(grade_nfl_prop(_prop_bet(sport="nba"), scores, box))
        self.assertIsNone(grade_nfl_prop(_prop_bet(bet_type="spread"), scores, box))

    def test_milestone_160_plus_boundary(self):
        stats = _stats(passing_yards=160)
        box = {ESPN1: _lookup(stats)}
        bet = _prop_bet(line=159.5, display_line="160+", is_alternate=True)
        self.assertEqual(grade_nfl_prop(bet, self._scores(), box)["status"], "WIN")
        stats159 = _stats(passing_yards=159)
        loss = grade_nfl_prop(bet, self._scores(), {ESPN1: _lookup(stats159)})
        self.assertEqual(loss["status"], "LOSS")

    def test_anytime_td_excludes_passing_tds(self):
        stats = _stats(passing_yards=260, passing_tds=2, anytime_tds=0)
        box = {ESPN1: _lookup(stats)}
        over = _prop_bet(prop_type="Anytime TD", line=0.5, display_line="Anytime TD", over_only=True)
        self.assertEqual(grade_nfl_prop(over, self._scores(), box)["status"], "LOSS")
        under = _prop_bet(prop_type="ATD", line=0.5, display_line="Anytime TD",
                          side="under", pick_type="under", prediction="under")
        self.assertEqual(grade_nfl_prop(under, self._scores(), box)["status"], "WIN")
        scored_td = _stats(passing_tds=2, anytime_tds=1, rushing_tds=1)
        self.assertEqual(
            grade_nfl_prop(over, self._scores(), {ESPN1: _lookup(scored_td)})["status"], "WIN")

    def test_dnp_voids_as_push(self):
        graded = grade_nfl_prop(_prop_bet(), self._scores(), {ESPN1: {"111": {"dnp": True}}})
        self.assertEqual(graded["status"], "PUSH")
        self.assertEqual(graded["profit_loss"], 0.0)
        self.assertEqual(graded["detail"], "Alpha Receiver — DNP / Void (stake refunded)")
        self.assertEqual(graded["meta"]["void_reason"], "DNP")
        self.assertIsNone(graded["meta"]["actual"])
        self.assertTrue(graded["meta"]["dnp"])

    def test_active_zero_via_db_snaps_read_only(self):
        with tempfile.TemporaryDirectory() as tmp:
            db = os.path.join(tmp, "nfl.db")
            upsert_player_week_stats([{
                "game_id": GAME, "season": 2026, "week": 14, "season_type": "REG",
                "player_id": "00-WHITE", "player_display_name": "Blake Whiteheart",
                "player_name": "B.Whiteheart", "position": "TE", "team": "NE",
                "opponent": "MIN", "espn_id": "4362018",
                "offense_snaps": 26.0, "st_snaps": 15.0,
            }], db_path=db)
            bet = _prop_bet(player_id="00-WHITE", espn_player_id="4362018",
                            player_name="Blake Whiteheart", prop_type="Receiving Yards",
                            line=49.5, display_line="49.5",
                            selection="Blake Whiteheart Over 49.5 Receiving Yards")
            box = {ESPN1: _lookup(_stats())}
            over = grade_nfl_prop(bet, self._scores(), box, db_path=db)
            self.assertEqual(over["status"], "LOSS")
            self.assertEqual(over["actual"], 0.0)
            self.assertFalse(over["meta"]["dnp"])
            under_bet = {**bet, "side": "under", "pick_type": "under", "prediction": "under"}
            under = grade_nfl_prop(under_bet, self._scores(), box, db_path=db)
            self.assertEqual(under["status"], "WIN")
            self.assertEqual(under["actual"], 0.0)
            self.assertIsNone(grade_nfl_prop(bet, self._scores(), box))
            self.assertIsNone(grade_nfl_prop(bet, self._scores(), {ESPN1: {}}, db_path=db))

    def test_manual_fallback_parsing(self):
        stats = _stats(passing_yards=260, passing_tds=2, anytime_tds=0)
        box = {ESPN1: _lookup(stats)}

        manual = _prop_bet()
        for field in ("side", "line", "prop_type", "player_name", "player_id",
                      "espn_player_id", "display_line", "prediction", "pick_type"):
            manual.pop(field, None)
        manual["selection"] = "Alpha Receiver Over 224.5 Passing Yards"
        manual["team_or_player"] = "Alpha Receiver"
        graded = grade_nfl_prop(manual, self._scores(), box)
        self.assertEqual(graded["status"], "WIN")
        self.assertEqual(graded["meta"]["prop_type"], "Passing Yards")

        milestone = _prop_bet()
        for field in ("side", "line", "prop_type", "player_name", "player_id",
                      "espn_player_id", "display_line", "prediction", "pick_type"):
            milestone.pop(field, None)
        milestone["selection"] = "Alpha Receiver 260+ Passing Yards"
        milestone["team_or_player"] = "Alpha Receiver"
        graded_m = grade_nfl_prop(milestone, self._scores(), box)
        self.assertEqual(graded_m["meta"]["line"], 259.5)
        self.assertEqual(graded_m["meta"]["side"], "over")
        self.assertEqual(graded_m["status"], "WIN")

        anytime = _prop_bet()
        for field in ("side", "line", "prop_type", "player_name", "player_id",
                      "espn_player_id", "display_line", "prediction", "pick_type"):
            anytime.pop(field, None)
        anytime["selection"] = "Alpha Receiver Anytime TD"
        anytime["team_or_player"] = "Alpha Receiver"
        graded_a = grade_nfl_prop(anytime, self._scores(), box)
        self.assertEqual(graded_a["meta"]["prop_type"], "Anytime TD")
        self.assertEqual(graded_a["meta"]["line"], 0.5)
        self.assertEqual(graded_a["status"], "LOSS")  # passing TDs do not count

        shorthand = _prop_bet(prop_type="Pass Yds")
        self.assertEqual(grade_nfl_prop(shorthand, self._scores(), box)["status"], "WIN")


# ---------------------------------------------------------------------------
# Settlement: weekly-card wiring
# ---------------------------------------------------------------------------
class WeeklySettlementTests(unittest.TestCase):
    def _run_weekly(self, bets, scores, boxscores, tmp, extra_kwargs=None):
        ledger_path = os.path.join(tmp, "bet_tracker.json")
        account_path = os.path.join(tmp, "account.json")
        conn = sqlite3.connect(os.path.join(tmp, "bets.db"))
        create_tables(conn)
        for bet in bets:
            conn.execute(
                """INSERT INTO user_bets (bet_type, game_id, team_or_player, stake, odds, sport)
                   VALUES (?, ?, ?, ?, ?, ?)""",
                (bet["bet_type"], bet["bet_id"], bet.get("selection") or bet["bet_id"],
                 bet.get("stake", 10.0), bet.get("odds", -110), bet.get("sport", "nfl")),
            )
        conn.commit()
        with open(ledger_path, "w") as handle:
            json.dump({"bets": bets}, handle)
        account.set_balance(100.0, "deposit", path=account_path, ledger_bets=[])
        kwargs = dict(scores_df=scores, conn=conn, ledger_path=ledger_path,
                      account_path=account_path, verbose=False)
        if boxscores is not None:
            kwargs["boxscores_by_event"] = boxscores
        if extra_kwargs:
            kwargs.update(extra_kwargs)
        summary = weekly_card.settle_nfl_pending_bets(**kwargs)
        with open(ledger_path) as handle:
            graded = {b["bet_id"]: b for b in json.load(handle)["bets"]}
        return summary, graded, conn, account_path

    def test_weekly_settles_props_dnp_and_reduced_parlay(self):
        alpha = _lookup(_stats(passing_yards=260, passing_tds=2))
        scores = pd.DataFrame([
            _score_row(),
            _score_row(game_id=GAME2, espn=ESPN2, home="BUF", away="NYJ",
                       home_score=24, away_score=17),
        ])
        box = {ESPN1: alpha, ESPN2: {"222": {"player_name": "Beta Runner", "dnp": True}}}
        prop_win = _prop_bet(bet_id="PROP_WIN")
        prop_dnp = _prop_bet(
            bet_id="PROP_DNP", nfl_game_id=GAME2, game_id=GAME2, espn_event_id=ESPN2,
            player_id="00-BETA", espn_player_id="222", player_name="Beta Runner",
            team="NYJ", opponent="BUF", matchup="NYJ @ BUF", position="RB",
            prop_type="Receiving Yards", line=49.5, display_line="49.5",
            selection="Beta Runner Over 49.5 Receiving Yards", team_or_player="Beta Runner",
        )
        spread = {
            "bet_id": "SPREAD_WIN", "sport": "nfl", "bet_type": "spread", "side": "home",
            "pick_type": "cover", "nfl_game_id": GAME, "game_id": GAME, "season": 2026,
            "week": 14, "team": "NE", "matchup": "MIN @ NE", "selection": "NE -3",
            "line": -3.0, "odds": -110, "decimal_odds": round(american_to_decimal(-110), 4),
            "stake": 10.0, "status": "PENDING", "actual_result": None, "profit_loss": None,
        }
        nba = _prop_bet(bet_id="NBA_PROP", sport="nba", selection="Alpha Receiver Over 20.5 Points")
        parlay = {
            "bet_id": "PARLAY_2LEG", "sport": "nfl", "bet_type": "parlay", "side": None,
            "pick_type": "2-leg parlay", "selection": "PROP_WIN + PROP_DNP",
            "legs": ["PROP_WIN", "PROP_DNP"], "line": None, "odds": 500,
            "decimal_odds": 6.0, "stake": 1.0, "status": "PENDING",
            "actual_result": None, "profit_loss": None,
        }
        bets = [prop_win, prop_dnp, spread, nba, parlay]
        win_profit = round(10 * (american_to_decimal(-110) - 1), 2)
        with tempfile.TemporaryDirectory() as tmp:
            summary, graded, conn, account_path = self._run_weekly(bets, scores, box, tmp)
            try:
                self.assertEqual(graded["PROP_WIN"]["status"], "WIN")
                self.assertEqual(graded["PROP_WIN"]["actual_stat"], 260.0)
                self.assertAlmostEqual(graded["PROP_WIN"]["profit_loss"], win_profit, places=2)
                self.assertEqual(graded["PROP_DNP"]["status"], "PUSH")
                self.assertIsNone(graded["PROP_DNP"]["actual_stat"])
                self.assertEqual(graded["PROP_DNP"]["void_reason"], "DNP")
                self.assertEqual(graded["PROP_DNP"]["profit_loss"], 0.0)
                self.assertEqual(graded["SPREAD_WIN"]["status"], "WIN")
                self.assertEqual(graded["PARLAY_2LEG"]["status"], "WIN")
                self.assertAlmostEqual(
                    graded["PARLAY_2LEG"]["profit_loss"],
                    round(1.0 * (american_to_decimal(-110) - 1), 2), places=2)
                self.assertEqual(graded["NBA_PROP"]["status"], "PENDING")
                rows = dict(conn.execute(
                    "SELECT game_id, actual_result FROM user_bets").fetchall())
                self.assertEqual(rows["PROP_WIN"], "win")
                self.assertEqual(rows["PROP_DNP"], "push")
                self.assertIsNone(rows["NBA_PROP"])
                expected_balance = round(100.0 + win_profit + 0.0 + win_profit
                                         + round(american_to_decimal(-110) - 1, 2), 2)
                self.assertAlmostEqual(account.get_balance(account_path), expected_balance, places=2)
                self.assertEqual(summary["settled"], 4)
            finally:
                conn.close()

    def test_weekly_autofetches_boxscores_once(self):
        alpha = _lookup(_stats(passing_yards=260, passing_tds=2))
        bets = [_prop_bet(bet_id="PROP_AUTO")]
        scores = pd.DataFrame([_score_row()])
        with tempfile.TemporaryDirectory() as tmp:
            with patch.object(weekly_card, "fetch_espn_nfl_player_boxscores",
                              return_value={ESPN1: alpha}) as fetch:
                summary, graded, conn, _path = self._run_weekly(bets, scores, None, tmp)
            try:
                fetch.assert_called_once()
                called_ids = fetch.call_args.args[0]
                self.assertEqual(list(called_ids), [ESPN1])
                self.assertEqual(graded["PROP_AUTO"]["status"], "WIN")
                self.assertEqual(summary["settled"], 1)
            finally:
                conn.close()


# ---------------------------------------------------------------------------
# Settlement: standalone user_bets + cross-sport isolation
# ---------------------------------------------------------------------------
class SettleUserBetsTests(unittest.TestCase):
    def test_settle_nfl_user_bets_only_touches_nfl_rows(self):
        alpha = _lookup(_stats(passing_yards=260, passing_tds=2))
        scores = pd.DataFrame([
            _score_row(),
            _score_row(game_id=GAME2, espn=ESPN2, home="BUF", away="NYJ",
                       home_score=24, away_score=17),
        ])
        box = {ESPN1: alpha, ESPN2: {"222": {"player_name": "Beta Runner", "dnp": True}}, GAME: alpha, GAME2: {}}
        with tempfile.TemporaryDirectory() as tmp:
            db_path = os.path.join(tmp, "bets.db")
            conn = sqlite3.connect(db_path)
            create_tables(conn)
            rows = [
                ("player_prop", GAME, "Alpha Receiver", "Passing Yards", 224.5, "over", 10, -110, "nfl"),
                ("player_prop", GAME2, "Beta Runner", "Receiving Yards", 49.5, "over", 10, -110, "nfl"),
                ("moneyline", GAME, "NE", None, None, "home", 10, -110, "nfl"),
                ("player_prop", GAME, "Alpha Receiver", "Passing Yards", 224.5, "over", 10, -110, "nba"),
                ("moneyline", "nba1", "MIA", None, None, "win", 10, -110, "nba"),
            ]
            conn.executemany(
                """INSERT INTO user_bets
                   (bet_type, game_id, team_or_player, prop_type, line, prediction,
                    stake, odds, sport, placed_at)
                   VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, '2026-12-13T12:00:00')""",
                rows,
            )
            conn.commit()
            summary = settle_nfl_user_bets(
                scores_df=scores, boxscores_by_event=box, conn=conn, nfl_db_path=None)
            self.assertEqual(summary["settled"], 3)
            self.assertEqual(summary["wins"], 2)
            self.assertEqual(summary["pushes"], 1)
            self.assertEqual(summary["pending"], 0)
            by_game = {}
            for game_id, actual, profit, resolved in conn.execute(
                    "SELECT game_id, actual_result, profit_loss, resolved_at FROM user_bets ORDER BY id"):
                by_game.setdefault(game_id, []).append((actual, profit, resolved))
            # NFL prop win, DNP push, NFL moneyline win.
            self.assertEqual(by_game[GAME][0][0], "win")
            self.assertAlmostEqual(by_game[GAME][0][1], 9.09, places=2)
            self.assertEqual(by_game[GAME2][0], ("push", 0.0, by_game[GAME2][0][2]))
            self.assertIsNotNone(by_game[GAME2][0][2])
            self.assertEqual(by_game[GAME][1][0], "win")  # moneyline row settled too
            # NBA rows untouched (second GAME row + nba1).
            self.assertEqual(by_game[GAME][2], (None, None, None))
            self.assertEqual(by_game["nba1"], [(None, None, None)])
            conn.close()

    def test_cross_sport_isolation_both_directions(self):
        alpha = _lookup(_stats(passing_yards=260, passing_tds=2))
        scores = pd.DataFrame([_score_row()])
        box = {ESPN1: alpha, GAME: alpha}
        with tempfile.TemporaryDirectory() as tmp:
            db_path = os.path.join(tmp, "settle.db")
            conn = sqlite3.connect(db_path)
            create_tables(conn)
            conn.execute(
                """INSERT INTO game_results
                   (game_id, game_date, home_team, away_team, home_score, away_score, winner)
                   VALUES ('nba-mia', '2026-12-02', 'MIA', 'BOS', 110, 100, 'MIA')"""
            )
            conn.executemany(
                """INSERT INTO user_bets
                   (bet_type, game_id, team_or_player, prop_type, line, prediction,
                    stake, odds, model_prob, model_ev, sport, placed_at)
                   VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, '2026-12-01T12:00:00')""",
                [
                    ("moneyline", "nba-mia-bet", "MIA", None, None, "win", 10, -110, None, None, "nba"),
                    ("player_prop", GAME, "Alpha Receiver", "Passing Yards", 224.5, "over", 10, -110, 0.6, 0.1, "nfl"),
                    ("player_prop", "nba-prop-bet", "Alpha Receiver", "Points", 20.5, "over", 10, -110, None, None, "nba"),
                ],
            )
            conn.commit()
            conn.close()

            def _connect():
                return sqlite3.connect(db_path)

            # NBA legacy resolver settles only the NBA moneyline.
            with patch.object(outcome_tracker, "get_connection", _connect), \
                    patch.object(outcome_tracker, "_ledger_bet_ids", return_value=set()):
                result = outcome_tracker.resolve_user_pending_bets()
            self.assertEqual(result["resolved"], 1)

            conn = sqlite3.connect(db_path)
            rows = {r[0]: r[1] for r in conn.execute(
                "SELECT game_id, actual_result FROM user_bets").fetchall()}
            self.assertEqual(rows["nba-mia-bet"], "win")
            self.assertIsNone(rows[GAME])  # NFL prop untouched by NBA resolver
            self.assertIsNone(rows["nba-prop-bet"])

            # NFL standalone settler grades the NFL prop and nothing else.
            summary = settle_nfl_user_bets(
                scores_df=scores, boxscores_by_event=box, conn=conn, nfl_db_path=None)
            self.assertEqual(summary["settled"], 1)
            rows = {r[0]: r[1] for r in conn.execute(
                "SELECT game_id, actual_result FROM user_bets").fetchall()}
            self.assertEqual(rows[GAME], "win")
            self.assertEqual(rows["nba-mia-bet"], "win")  # unchanged
            self.assertIsNone(rows["nba-prop-bet"])       # still pending for NBA
            conn.close()


class CliTests(unittest.TestCase):
    def test_cli_json_with_no_snapshots(self):
        fake_scored = _slate([_scored_row()])
        out = io.StringIO()
        def noisy_score(**_):
            print("Live feed progress")
            return fake_scored
        with patch.object(prop_card, "score_nfl_props_slate", side_effect=noisy_score) as score_mock, \
                contextlib.redirect_stdout(out), contextlib.redirect_stderr(io.StringIO()):
            code = prop_card.main(["--json", "--no-snapshots"])
        self.assertEqual(code, 0)
        self.assertFalse(score_mock.call_args.kwargs["save_snapshots"])
        payload = json.loads(out.getvalue())
        self.assertEqual(payload["actionable_picks"], [])
        self.assertIn("INFORMATIONAL-ONLY", payload["go_live_banner"])

    def test_cli_settle_only(self):
        out = io.StringIO()
        with patch.object(weekly_card, "settle_nfl_pending_bets",
                          return_value={"settled": 1, "wins": 1, "losses": 0, "pushes": 0,
                                        "pending": 0}) as settle_mock, \
                patch.object(prop_card, "score_nfl_props_slate",
                             side_effect=AssertionError("card should not build")) as score_mock, \
                contextlib.redirect_stdout(out):
            code = prop_card.main(["--settle", "--no-card"])
        self.assertEqual(code, 0)
        settle_mock.assert_called_once_with(verbose=False, include_manual=True)
        score_mock.assert_not_called()
        self.assertIn("Settled 1 NFL", out.getvalue())


# ---------------------------------------------------------------------------
# Live read-only smoke test (skips when feed/models unavailable)
# ---------------------------------------------------------------------------
def _sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


class LiveSmokeTests(unittest.TestCase):
    def test_week14_event_prop_card_read_only(self):
        from model.nfl.espn_props import fetch_espn_nfl_props

        db_path = "data/nfl_model.db"
        if not os.path.exists(db_path):
            self.skipTest("production NFL DB not present")
        watched = [
            "data/account.json", "data/bet_tracker.json", "data/betting_model.db",
            "data/dashboard_prefs.json", "data/nfl_model.db",
            "data/models/nfl/nfl_signal_a.joblib", "data/models/nfl/nfl_signal_b.joblib",
            "data/models/nfl/props/prop_models.joblib",
        ]
        before = {p: _sha256(p) for p in watched if os.path.exists(p)}
        try:
            props_df, _label = fetch_espn_nfl_props(
                event_ids=["401873109"], save_snapshots=False, db_path=db_path)
        except Exception as exc:
            self.skipTest(f"live ESPN props fetch unavailable: {exc}")
        if props_df is None or len(props_df) == 0:
            self.skipTest("no live props returned for event 401873109")
        if "espn_event_id" in props_df.columns:
            subset = props_df[props_df["espn_event_id"].astype(str) == "401873109"]
            if len(subset):
                props_df = subset.reset_index(drop=True)
        commences = [str(c) for c in props_df.get("commence_time", []) if c]
        if not commences:
            self.skipTest("event 401873109 has no commence_time in feed")
        try:
            commence_dt = datetime.fromisoformat(commences[0].replace("Z", "+00:00"))
        except ValueError:
            self.skipTest("unparseable commence_time in feed")
        if commence_dt.tzinfo is None:
            commence_dt = commence_dt.replace(tzinfo=timezone.utc)
        before_kickoff = commence_dt - timedelta(days=1)

        try:
            scored = score_nfl_props_slate(
                season=2026, week=14, props_df=props_df, odds_df=pd.DataFrame(),
                injuries_by_team={}, weather_by_game={},
                save_snapshots=False, db_path=db_path, now=before_kickoff,
            )
        except FileNotFoundError:
            self.skipTest("production prop models not trained yet")
        card = assemble_nfl_prop_card(scored, bankroll=100.0)
        self.assertEqual(card["actionable_picks"], [])
        self.assertEqual(card["total_recommended_stake"], 0.0)
        self.assertTrue(card["ladders"])
        self.assertTrue(card["priced_leans"])
        self.assertTrue(card["fair_odds_shopping"])
        text = render_nfl_prop_card_markdown(card)
        self.assertIn("NFL Prop Card", text)
        self.assertIn("INFORMATIONAL-ONLY", text)
        after = {p: _sha256(p) for p in before}
        self.assertEqual(before, after)


if __name__ == "__main__":
    unittest.main()
