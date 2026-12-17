"""Offline NFL settlement regressions. No shared databases or accounts."""
import json
from pathlib import Path
import sqlite3
import tempfile
import unittest
from unittest.mock import patch

import pandas as pd

from model import account, daily_bet_tracker, database
from model.nfl import espn_props, prop_card, weekly_card

GAME = "2023_04_MIN_NE"
EVENT = "401"
SCORES = pd.DataFrame([dict(game_id=GAME, espn_event_id=EVENT, completed=True,
                            home_score=14, away_score=10, home_team="NE", away_team="MIN")])
BET = dict(sport="nfl", game_id=GAME, bet_type="player_prop", bet_id="leg",
           selection="Cooper Rush 160+ Passing Yds", status="PENDING")
PLAYER = dict(player_name="Cooper Rush", espn_id="12", passing_yards=160,
              rushing_yards=10, receiving_yards=1, anytime_tds=0)
BOX = {EVENT: {"12": PLAYER}}


class SettlementTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.path = Path(directory.name) / "ledger.json"
        self.conn = sqlite3.connect(":memory:")
        self.addCleanup(self.conn.close)
        database.create_tables(self.conn)

    def grade(self, box=BOX, **kwargs):
        return prop_card.grade_nfl_prop(dict(BET, **kwargs), SCORES, box)

    def test_manual_markets_and_stat_only(self):
        for selection in ("Cooper Rush 160+ Passing Yds", "Cooper Rush Over 9.5 Rushing Yds",
                          "Cooper Rush Under 2.5 Receiving Yds", "Cooper Rush No Anytime TD"):
            with self.subTest(selection=selection):
                result = self.grade(selection=selection)
                self.assertEqual(result["status"], "WIN")
                self.assertIsNone(result["profit_loss"])
        self.assertEqual(self.grade({EVENT: {"12": dict(PLAYER, passing_yards=159)}})["status"], "LOSS")

    def test_unsupported_or_unidentified(self):
        for selection in ("Cooper Rush Over 2.5 Rush + Rec Yds", "Cooper Rush Over 2.5 Tackles",
                          "Over 2.5 Passing Yds"):
            self.assertIsNone(self.grade(selection=selection))
        self.assertIsNone(self.grade(prop_type="Unknown"))
        self.assertIsNone(self.grade(nfl_game_id="2023_04_NYJ_BUF"))
        self.assertIsNone(self.grade({EVENT: {"12": dict(PLAYER, passing_yards="bad")}}))
        self.assertEqual(self.grade(game_id=EVENT)["status"], "WIN")
        self.assertIsNone(self.grade(espn_player_id="13"))
        self.assertIsNone(self.grade(espn_event_id="999"))
        self.assertIsNone(self.grade({EVENT: {"12": dict(PLAYER, event_id="999")}}))
        self.assertIsNone(self.grade({EVENT: {"12": dict(PLAYER, passing_yards=None)}}))

    def test_same_name_different_ids(self):
        athletes = [dict(athlete=dict(id=key, displayName="Cooper Rush"), stats=[yards])
                    for key, yards in (("12", "160"), ("13", "100"))]
        players = [dict(statistics=[dict(name="passing", labels=["YDS"], athletes=athletes)])]
        lookup = espn_props.parse_espn_nfl_player_boxscore(players)
        self.assertIsNone(self.grade({EVENT: lookup}))
        self.assertEqual(self.grade({EVENT: lookup}, espn_player_id="13")["status"], "LOSS")

    def test_missing_boxscore_and_failed_fetch_hold_parlay_even_with_loss(self):
        bets = [BET, dict(BET, bet_id="lost", status="LOSS"),
                dict(BET, bet_type="parlay", bet_id="par", legs=["leg", "lost"], stake=5, odds=200)]
        self.path.write_text(json.dumps(dict(bets=bets)))
        with patch.object(database, "get_connection") as connect, patch.object(account, "apply_settled_bets") as apply, \
                patch.object(weekly_card, "fetch_espn_nfl_player_boxscores", side_effect=TimeoutError):
            for box in (None, {}, {EVENT: {}}, {"999": BOX[EVENT]}, {EVENT: {"12": {}}},
                        {EVENT: {"13": dict(player_name="Other", passing_yards=10)}}):
                result = weekly_card.settle_nfl_pending_bets(
                    SCORES, ledger_path=self.path, boxscores_by_event=box, verbose=False)
                self.assertEqual(result["pending"], 2)
            connect.assert_not_called()
            apply.assert_not_called()

    def test_stat_only_leg_and_invalid_money(self):
        bets = [BET, dict(BET, bet_type="parlay", bet_id="par", legs=["leg"], stake=5, odds=200)]
        for index, (stake, odds) in enumerate(((-5, 100), (5, 0), (5, 99), (5, None), ("nan", 100))):
            bets.append(dict(BET, bet_id=str(index), stake=stake, odds=odds))
        self.path.write_text(json.dumps(dict(bets=bets)))
        result = weekly_card.settle_nfl_pending_bets(
            SCORES, ledger_path=self.path, boxscores_by_event=BOX, verbose=False)
        self.assertEqual([d["profit_loss"] for d in result["details"]], [0, 10])
        self.assertEqual(result["pending"], 5)

    def test_dashboard_default_db_and_sport_isolation(self):
        db = self.path.with_suffix(".db")
        with sqlite3.connect(db) as snaps:
            snaps.execute("CREATE TABLE nfl_player_week_stats(game_id, player_display_name, offense_snaps)")
            snaps.execute("INSERT INTO nfl_player_week_stats VALUES (?, 'Cooper Rush', 1)", (GAME,))
        snaps.close()
        before = db.read_bytes()
        self.path.write_text(json.dumps(dict(bets=[dict(BET, stake=5, odds=100)])))
        self.conn.executemany("INSERT INTO user_bets(bet_type, game_id, stake, odds, sport) "
                              "VALUES ('player_prop', 'leg', 5, 100, ?)", [("nfl",), ("nba",)])
        with patch.object(daily_bet_tracker, "TRACKER_PATH", self.path), \
                patch.object(weekly_card.config, "NFL_DATABASE_PATH", str(db)), \
                patch.object(account, "apply_settled_bets"):
            result = weekly_card.settle_nfl_pending_bets(
                SCORES, conn=self.conn, boxscores_by_event={EVENT: {"9": {"passing_yards": 20}}}, verbose=False)
        self.assertEqual(result["details"][0]["actual_stat"], 0)
        self.assertEqual(db.read_bytes(), before)
        self.assertEqual(dict(self.conn.execute("SELECT sport, actual_result FROM user_bets")),
                         {"nba": None, "nfl": "loss"})

    def test_historical_embedded_id_and_invalid_odds(self):
        for odds in (100, 0):
            self.conn.execute("INSERT INTO user_bets(bet_type, game_id, team_or_player, prop_type, "
                              "prediction, line, stake, odds, sport) VALUES "
                              "('player_prop', ?, 'Cooper Rush', 'Passing Yds', 'over', 150, 5, ?, 'nfl')",
                              (f"prop_{GAME}_12", odds))
        with patch.object(weekly_card, "fetch_espn_nfl_scores", return_value=SCORES) as fetch:
            result = prop_card.settle_nfl_user_bets(conn=self.conn, boxscores_by_event=BOX)
        fetch.assert_called_once_with(season=2023, week=4, season_type=2)
        self.assertEqual((result["wins"], result["pending"]), (1, 1))

    def test_combined_run_only_grades_standalone_rows_outside_the_ledger(self):
        for key in (GAME, f"NFL_PROP_{GAME}_MAIN_12"):
            database.save_user_bet(dict(
                bet_type="player_prop", game_id=key, team_or_player="Cooper Rush",
                prop_type="Passing Yards", prediction="over", line=150, stake=5, odds=100, sport="nfl"
            ), conn=self.conn)
        with patch.object(database, "get_connection", side_effect=AssertionError):
            result = weekly_card.settle_nfl_pending_bets(
                SCORES, conn=self.conn, ledger_path=self.path, boxscores_by_event=BOX,
                include_manual=True, verbose=False,
            )
        self.assertEqual((result["manual_settled"], result["settled"]), (1, 0))
        self.assertEqual(list(self.conn.execute("SELECT actual_result FROM user_bets ORDER BY id")),
                         [("win",), (None,)])

    def test_fetch_quarantines_wrong_and_empty_events(self):
        payload = {"header": {"id": "999"}, "players": [
            {"statistics": [{"name": "passing", "labels": ["YDS"], "athletes": [
                {"athlete": {"id": "12", "displayName": "Cooper Rush"}, "stats": ["160"]}]}]}]}
        with patch.object(espn_props, "fetch_espn_nfl_event_details",
                          return_value=[payload, {"header": {"id": "402"}}, None]):
            self.assertEqual(espn_props.fetch_espn_nfl_player_boxscores(
                [EVENT, "402", "403"], roster_map={}), {EVENT: {}, "402": {}, "403": {}})
