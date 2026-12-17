"""Grading/gate hardening regressions for model.nfl.prop_card.

Covers: combo-prop detection, structured-field precedence over the
free-text milestone scan, period qualifiers, booking provenance,
cumulative weekly exposure (locked ledger + card budget), the kickoff
gate, injury/estimated/Anytime-TD fail-closed filters, and the
standalone-only settlement default. Temp ledgers/DBs only; no network.
"""
import inspect
import json
import os
import sqlite3
import tempfile
import unittest
from datetime import datetime, timezone
from unittest.mock import patch

import pandas as pd

from model import daily_bet_tracker
from model.database import create_tables
from model.nfl import prop_card as pc
from model.nfl.prop_card import (
    assemble_nfl_prop_card,
    build_nfl_prop_bet_record,
    grade_nfl_prop,
    log_nfl_prop_bet,
    settle_nfl_user_bets,
)

NOW = datetime(2026, 12, 11, 18, 0, tzinfo=timezone.utc)
FUTURE = "2026-12-14T18:00:00Z"
PAST = "2026-12-10T16:00:00Z"
GAME = "2026_14_MIN_NE"
ESPN = "401873109"
DATE = "2026-12-14"


def _stats(**fields):
    stats = dict(
        player_name="Alpha Receiver", espn_id="111", player_id="00-ALPHA",
        passing_yards=260, passing_tds=2, completions=20, attempts=30,
        rushing_yards=10, rushing_tds=0, carries=4,
        receiving_yards=80, receiving_tds=1, receptions=8, targets=10,
        anytime_tds=1,
    )
    stats.update(fields)
    return stats


BOX = {ESPN: {"111": _stats()}}
SCORES = pd.DataFrame([dict(game_id=GAME, espn_event_id=ESPN, completed=True,
                            home_score=27, away_score=20, home_team="NE",
                            away_team="MIN", season=2026, week=14)])


def _manual_bet(selection, **extra):
    bet = dict(sport="nfl", bet_type="player_prop", bet_id="LEG1",
               game_id=GAME, nfl_game_id=GAME, espn_event_id=ESPN,
               season=2026, week=14, selection=selection, status="PENDING",
               stake=10.0, odds=-110)
    bet.update(extra)
    return bet


def _row(**overrides):
    row = dict(
        game_id=GAME, nfl_game_id=GAME, espn_event_id=ESPN, season=2026, week=14,
        commence_time=FUTURE, game_date=DATE, matchup="MIN @ NE",
        home_team="NE", away_team="MIN",
        player_id="00-ALPHA", espn_player_id="111", player_name="Alpha Receiver",
        team="MIN", opponent="NE", position="WR", prop_type="Receiving Yards",
        line=45.5, display_line="45.5", side="over", best_side="over",
        over_price=-110.0, under_price=-110.0, odds=-110.0, odds_estimated=False,
        pricing_mode="LIVE_BOOK_ODDS", model_status="GO-LIVE",
        is_alternate=False, over_only=False,
        p_over=0.60, p_under=0.40, p_push=0.0,
        fair_over_odds=-150.0, fair_under_odds=150.0, fair_odds=-150.0,
        over_ev=0.12, under_ev=-0.08, best_ev=0.12, model_prob=0.60,
        kelly_stake_frac=0.03, in_training_population=True, prior_games=10.0,
        best_over_book="FanDuel", best_under_book="DraftKings",
        bookmaker="FanDuel", platform="FanDuel",
    )
    row.update(overrides)
    return row


def _go_row(**overrides):
    base = _row(prop_type="Passing Yards", line=224.5, display_line="224.5",
                over_ev=0.20, under_ev=-0.10, best_ev=0.20, kelly_stake_frac=0.18)
    base.update(overrides)
    return base


def _slate(rows):
    return {
        "sport": "nfl", "season": 2026, "week": 14, "slate_date": DATE,
        "source": "test", "generated_at": NOW.isoformat(timespec="seconds"),
        "go_live_markets": {"Passing Yards": "GO-LIVE"},
        "informational_only": False, "live_games_skipped": [],
        "props_df": pd.DataFrame(rows), "props": rows, "injuries": {},
    }


def _assemble(*rows, **settings):
    return assemble_nfl_prop_card(_slate(list(rows)), now=NOW, **settings)


class ComboGradingTests(unittest.TestCase):
    def test_distinct_stat_combos_are_ungradeable(self):
        selections = [
            "Alpha Receiver Over 80.5 Receptions + Receiving Yards",
            "Alpha Receiver Over 100.5 Receptions + Rushing Yards",
            "Alpha Receiver Over 80.5 Receiving Yards + Receptions",
            "Alpha Receiver Over 250.5 Passing Yards and Rushing Yards",
            "Alpha Receiver Over 80.5 Rushing Yards & Receiving Yards",
            "Alpha Receiver Over 80.5 Rushing Yards / Receiving Yards",
            "Alpha Receiver Over 30.5 Completions + Passing Yards",
            "Alpha Receiver Over 45.5 Rush Attempts + Rushing Yards",
            "Cooper Rush Over 2.5 Rush + Rec Yds",
        ]
        for selection in selections:
            with self.subTest(selection=selection):
                bet = _manual_bet(selection)
                bet.pop("espn_event_id", None)
                self.assertIsNone(grade_nfl_prop(bet, SCORES, BOX))

    def test_combo_text_overrides_structured_prop_type(self):
        bet = _manual_bet(
            "Alpha Receiver Over 80.5 Receptions + Receiving Yards",
            prop_type="Receiving Yards", line=80.5, side="over",
            display_line="80.5", player_name="Alpha Receiver",
            player_id="00-ALPHA", espn_player_id="111")
        self.assertIsNone(grade_nfl_prop(bet, SCORES, BOX))

    def test_single_stats_still_grade(self):
        for selection, expected in [
            ("Alpha Receiver Over 224.5 Passing Yards", "WIN"),
            ("Alpha Receiver Over 45.5 Receiving Yards", "WIN"),
            ("Alpha Receiver Over 7.5 Receptions", "WIN"),
            ("Alpha Receiver Under 7.5 Receptions", "LOSS"),
        ]:
            with self.subTest(selection=selection):
                graded = grade_nfl_prop(_manual_bet(selection), SCORES, BOX)
                self.assertIsNotNone(graded)
                self.assertEqual(graded["status"], expected)

    def test_unsupported_single_stat_stays_ungradeable(self):
        self.assertIsNone(grade_nfl_prop(
            _manual_bet("Alpha Receiver Over 20.5 Completions"), SCORES, BOX))


class MilestonePrecedenceTests(unittest.TestCase):
    def test_structured_line_wins_over_odds_milestone_lookalike(self):
        bet = _manual_bet(
            "Alpha Receiver Over 45.5 Receiving Yards -110 +105",
            side="over", line=45.5, prop_type="Receiving Yards",
            display_line="45.5", player_name="Alpha Receiver",
            player_id="00-ALPHA", espn_player_id="111")
        graded = grade_nfl_prop(bet, SCORES, BOX)
        self.assertIsNotNone(graded)
        self.assertEqual(graded["meta"]["line"], 45.5)
        self.assertEqual(graded["status"], "WIN")  # 80 receiving yards

    def test_structured_under_wins_over_milestone_text(self):
        bet = _manual_bet(
            "Alpha Receiver Under 45.5 Receiving Yards 85+",
            side="under", line=45.5, prop_type="Receiving Yards",
            display_line="45.5", player_name="Alpha Receiver",
            player_id="00-ALPHA", espn_player_id="111")
        graded = grade_nfl_prop(bet, SCORES, BOX)
        self.assertEqual(graded["meta"]["side"], "under")
        self.assertEqual(graded["meta"]["line"], 45.5)

    def test_odds_tokens_never_read_as_milestone_without_structured_line(self):
        bet = _manual_bet("Alpha Receiver Receiving Yards -110 +105")
        self.assertIsNone(grade_nfl_prop(bet, SCORES, BOX))

    def test_genuine_manual_milestone_still_grades(self):
        graded = grade_nfl_prop(
            _manual_bet("Alpha Receiver 260+ Passing Yards"), SCORES, BOX)
        self.assertIsNotNone(graded)
        self.assertEqual(graded["meta"]["line"], 259.5)
        self.assertEqual(graded["status"], "WIN")


class PeriodQualifierTests(unittest.TestCase):
    def test_period_markets_are_ungradeable(self):
        selections = [
            "Alpha Receiver Over 45.5 Receiving Yards 1H",
            "Alpha Receiver Over 45.5 Receiving Yards 2H",
            "Alpha Receiver Over 45.5 Receiving Yards 1Q",
            "Alpha Receiver Over 45.5 Receiving Yards 2Q",
            "Alpha Receiver Over 45.5 Receiving Yards 3Q",
            "Alpha Receiver Over 45.5 Receiving Yards 4Q",
            "Alpha Receiver Over 45.5 Receiving Yards Q1",
            "Alpha Receiver Over 45.5 Receiving Yards Q1-Q3",
            "Alpha Receiver Over 45.5 Receiving Yards Q1-Q4",
            "Alpha Receiver First Half Over 45.5 Receiving Yards",
            "Alpha Receiver Over 45.5 Receiving Yards First Quarter",
            "Alpha Receiver Over 25.5 Longest Receiving Yards",
            "Alpha Receiver First TD Scorer",
            "Alpha Receiver First Touchdown",
        ]
        for selection in selections:
            with self.subTest(selection=selection):
                self.assertIsNone(grade_nfl_prop(_manual_bet(selection), SCORES, BOX))

    def test_period_text_overrides_structured_fields(self):
        bet = _manual_bet(
            "Alpha Receiver Over 45.5 Receiving Yards 1H",
            side="over", line=45.5, prop_type="Receiving Yards",
            player_name="Alpha Receiver", player_id="00-ALPHA",
            espn_player_id="111")
        self.assertIsNone(grade_nfl_prop(bet, SCORES, BOX))

    def test_full_game_text_unaffected(self):
        bet = _manual_bet("Alpha Receiver Over 45.5 Receiving Yards")
        self.assertEqual(grade_nfl_prop(bet, SCORES, BOX)["status"], "WIN")


class BookingProvenanceTests(unittest.TestCase):
    def test_manual_odds_override_without_book_is_manual(self):
        ticket = build_nfl_prop_bet_record(_row(), 5.0, side="over", odds=-110)
        self.assertEqual(ticket["bookmaker"], "Manual")
        self.assertEqual(ticket["platform"], "Manual")
        self.assertEqual(ticket["odds_source"], "manual")

    def test_manual_odds_with_explicit_book_keeps_book(self):
        ticket = build_nfl_prop_bet_record(
            _row(), 5.0, side="over", odds=-110, bookmaker="FanDuel")
        self.assertEqual(ticket["bookmaker"], "FanDuel")
        self.assertEqual(ticket["platform"], "FanDuel")

    def test_manual_ticket_round_trips(self):
        ticket = build_nfl_prop_bet_record(_row(), 5.0, side="over", odds=-110)
        self.assertEqual(build_nfl_prop_bet_record(ticket, 5.0), ticket)

    def test_unchanged_side_keeps_shopped_book(self):
        ticket = build_nfl_prop_bet_record(_row(), 5.0)
        self.assertEqual(ticket["bookmaker"], "FanDuel")

    def test_flipped_side_uses_own_book(self):
        ticket = build_nfl_prop_bet_record(_row(), 5.0, side="under")
        self.assertEqual(ticket["bookmaker"], "DraftKings")
        self.assertEqual(ticket["platform"], "DraftKings")
        self.assertEqual(ticket["odds"], -110.0)

    def test_flipped_side_without_book_leaves_book_empty(self):
        row = _row(best_under_book=None)
        ticket = build_nfl_prop_bet_record(row, 5.0, side="under")
        self.assertIsNone(ticket["bookmaker"])
        self.assertIsNone(ticket["platform"])

    def test_flipped_side_without_price_raises(self):
        row = _row(best_under_book=None, under_price=None)
        with self.assertRaises(ValueError):
            build_nfl_prop_bet_record(row, 5.0, side="under")

    def test_flipped_side_manual_override_is_manual_not_other_book(self):
        row = _row(best_under_book=None)
        ticket = build_nfl_prop_bet_record(row, 5.0, side="under", odds=120)
        self.assertEqual(ticket["bookmaker"], "Manual")
        self.assertEqual(ticket["odds"], 120)


class LedgerGateTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.path = os.path.join(self.tmp.name, "ledger.json")
        self.db = os.path.join(self.tmp.name, "bets.db")

    def _conn(self):
        conn = sqlite3.connect(self.db)
        create_tables(conn)
        self.addCleanup(conn.close)
        return conn

    def _ticket(self, stake=5.0, **overrides):
        return build_nfl_prop_bet_record(_row(**overrides), stake,
                                         side="over", odds=-110)

    def _bets(self):
        with open(self.path) as handle:
            return json.load(handle)["bets"]

    # --- Finding 5: cumulative weekly exposure ---
    def test_cumulative_weekly_cap_across_runs(self):
        conn = self._conn()
        first = self._ticket(15.0, player_id="00-A", player_name="A One")
        second = self._ticket(15.0, player_id="00-B", player_name="B Two")
        third = self._ticket(10.0, player_id="00-C", player_name="C Three")
        self.assertTrue(log_nfl_prop_bet(first, self.path, conn,
                                         bankroll=100.0, now=NOW))
        with self.assertRaises(ValueError):
            log_nfl_prop_bet(second, self.path, conn, bankroll=100.0, now=NOW)
        self.assertEqual(len(self._bets()), 1)
        self.assertTrue(log_nfl_prop_bet(third, self.path, conn,
                                         bankroll=100.0, now=NOW))
        self.assertEqual(len(self._bets()), 2)

    def test_settled_stakes_count_toward_cap(self):
        settled = dict(self._ticket(20.0), status="WIN")
        with open(self.path, "w") as handle:
            json.dump({"bets": [settled]}, handle)
        with self.assertRaises(ValueError):
            log_nfl_prop_bet(self._ticket(10.0, player_id="00-B",
                                          player_name="B Two"),
                             self.path, self._conn(), bankroll=100.0, now=NOW)
        self.assertTrue(log_nfl_prop_bet(
            self._ticket(5.0, player_id="00-B", player_name="B Two"),
            self.path, self._conn(), bankroll=100.0, now=NOW))

    def test_other_week_and_other_sport_do_not_count(self):
        other_week = dict(self._ticket(20.0), week=13,
                          game_id="2026_13_MIN_NE", nfl_game_id="2026_13_MIN_NE")
        nba = dict(self._ticket(20.0, player_id="00-Z", player_name="Zed"),
                   sport="nba")
        with open(self.path, "w") as handle:
            json.dump({"bets": [other_week, nba]}, handle)
        self.assertTrue(log_nfl_prop_bet(
            self._ticket(25.0, player_id="00-B", player_name="B Two"),
            self.path, self._conn(), bankroll=100.0, now=NOW))

    def test_week_derived_from_canonical_game_id(self):
        existing = self._ticket(20.0)
        for key in ("season", "week"):
            existing.pop(key, None)
        with open(self.path, "w") as handle:
            json.dump({"bets": [existing]}, handle)
        with self.assertRaises(ValueError):
            log_nfl_prop_bet(self._ticket(10.0, player_id="00-B",
                                          player_name="B Two"),
                             self.path, self._conn(), bankroll=100.0, now=NOW)

    def test_duplicate_relog_not_double_counted(self):
        conn = self._conn()
        ticket = self._ticket(20.0)
        self.assertTrue(log_nfl_prop_bet(ticket, self.path, conn,
                                         bankroll=100.0, now=NOW))
        self.assertFalse(log_nfl_prop_bet(ticket, self.path, conn,
                                          bankroll=100.0, now=NOW))
        self.assertEqual(len(self._bets()), 1)

    def test_custom_path_without_bankroll_skips_cap(self):
        conn = self._conn()
        big = self._ticket(100.0, player_id="00-A", player_name="A One")
        big2 = self._ticket(100.0, player_id="00-B", player_name="B Two")
        self.assertTrue(log_nfl_prop_bet(big, self.path, conn, now=NOW))
        self.assertTrue(log_nfl_prop_bet(big2, self.path, conn, now=NOW))

    def test_default_path_reads_account_balance(self):
        conn = self._conn()
        first = self._ticket(20.0, player_id="00-A", player_name="A One")
        second = self._ticket(10.0, player_id="00-B", player_name="B Two")
        with patch.object(daily_bet_tracker, "TRACKER_PATH", self.path), \
                patch("model.account.get_balance", return_value=100.0):
            self.assertTrue(log_nfl_prop_bet(first, conn=conn, now=NOW))
            with self.assertRaises(ValueError):
                log_nfl_prop_bet(second, conn=conn, now=NOW)
        self.assertEqual(len(self._bets()), 1)

    def test_card_existing_week_stake_eats_budget(self):
        rows = [_go_row(player_id=str(i), game_id=str(i)) for i in range(4)]
        base = _assemble(*rows, bankroll=100.0)
        self.assertEqual([p["stake"] for p in base["picks"]], [18, 7])
        reduced = _assemble(*rows, bankroll=100.0, existing_week_stake=20.0)
        self.assertEqual([p["stake"] for p in reduced["picks"]], [5])
        self.assertEqual(reduced["settings"]["existing_week_stake"], 20.0)
        exhausted = _assemble(*rows, bankroll=100.0, existing_week_stake=25.0)
        self.assertEqual(exhausted["picks"], [])

    # --- Finding 6: kickoff gate ---
    def test_past_kickoff_rejected_unless_allow_past(self):
        conn = self._conn()
        past = self._ticket(5.0, commence_time=PAST)
        with self.assertRaises(ValueError):
            log_nfl_prop_bet(past, self.path, conn, bankroll=100.0, now=NOW)
        self.assertFalse(os.path.exists(self.path))
        self.assertTrue(log_nfl_prop_bet(past, self.path, conn,
                                         bankroll=100.0, now=NOW,
                                         allow_past=True))

    def test_unparseable_and_missing_kickoff_rejected(self):
        conn = self._conn()
        for marker in ("not-a-date", None):
            with self.subTest(marker=marker):
                ticket = self._ticket(5.0, commence_time=marker)
                with self.assertRaises(ValueError):
                    log_nfl_prop_bet(ticket, self.path, conn,
                                     bankroll=100.0, now=NOW)
        self.assertFalse(os.path.exists(self.path))


class InjuryFlagTests(unittest.TestCase):
    def test_healthy_allowlist(self):
        for status in (None, "", "Active", "Healthy", "Probable", "active",
                       "none", "STATUS_SCHEDULED"):
            with self.subTest(status=status):
                self.assertIsNone(pc._injury_block_reason(status))

    def test_blockers_fail_closed(self):
        for status in ("Suspended", "PUP", "Reserve/NFI", "Reserve/COVID",
                       "Injured Reserve", "IR", "Out", "Doubtful"):
            with self.subTest(status=status):
                self.assertIsNotNone(pc._injury_block_reason(status))
                self.assertIsNotNone(
                    pc._injury_block_reason(status, skip_questionable=False))

    def test_questionable_only_blocks_when_skipped(self):
        self.assertEqual(pc._injury_block_reason("Questionable"), "Questionable")
        self.assertIsNone(pc._injury_block_reason(
            "Questionable", skip_questionable=False))

    def test_blocked_statuses_never_surface_as_picks(self):
        for status in ("Suspended", "PUP", "Reserve/NFI", "Reserve/COVID",
                       "Injured Reserve"):
            with self.subTest(status=status):
                card = _assemble(_go_row(injury_status=status), bankroll=100.0)
                self.assertEqual(card["picks"], [])
                self.assertEqual(card["priced_leans"], [])
                self.assertEqual(card["fair_odds_shopping"], [])

    def test_bare_suspended_status_field_blocks(self):
        row = _go_row(status="Suspended", injury_status=None)
        card = _assemble(row, bankroll=100.0)
        self.assertEqual(card["picks"], [])

    def test_healthy_statuses_still_pick(self):
        for status in (None, "Active", "Healthy", "Probable"):
            with self.subTest(status=status):
                card = _assemble(_go_row(injury_status=status), bankroll=100.0)
                self.assertEqual(len(card["picks"]), 1)

    def test_unparseable_odds_estimated_blocks_actionable(self):
        for marker in ("maybe", None, float("nan")):
            with self.subTest(marker=marker):
                card = _assemble(_go_row(odds_estimated=marker), bankroll=100.0)
                self.assertEqual(card["picks"], [])
                self.assertEqual(len(card["priced_leans"]), 1)
                self.assertTrue(card["priced_leans"][0]["pricing_badge"]
                                .startswith("[EST"))

    def test_clear_false_odds_estimated_still_actionable(self):
        for marker in (False, "false", 0):
            with self.subTest(marker=marker):
                card = _assemble(_go_row(odds_estimated=marker), bankroll=100.0)
                self.assertEqual(len(card["picks"]), 1)

    def test_unparseable_estimated_requires_manual_odds_on_build(self):
        with self.assertRaises(ValueError):
            build_nfl_prop_bet_record(_row(odds_estimated="maybe"), 5.0)
        ticket = build_nfl_prop_bet_record(
            _row(odds_estimated="maybe"), 5.0, odds=-110)
        self.assertTrue(ticket["source_odds_estimated"])
        self.assertFalse(ticket["odds_estimated"])

    def test_anytime_td_without_flag_defaults_over_only(self):
        row = _go_row(prop_type="Anytime TD", line=0.5, display_line="Anytime TD",
                      under_ev=0.50, best_ev=0.50, best_side="under",
                      under_price=150.0, over_price=140.0, over_ev=0.10)
        row.pop("over_only", None)
        raw = pc._raw_best(row)
        self.assertEqual(raw["side"], "over")
        self.assertTrue(pc._over_only_value(row))
        ladder = pc.build_alt_line_ladders([row])[0]
        self.assertTrue(ladder["rungs"][0]["over_only"])
        self.assertIsNone(ladder["rungs"][0]["under_ev"])
        card = _assemble(row, bankroll=100.0)
        for lean in card["priced_leans"]:
            self.assertNotIn("No Anytime TD", lean["selection"])

    def test_anytime_td_explicit_under_flag_respected(self):
        row = _go_row(prop_type="Anytime TD", line=0.5, display_line="Anytime TD",
                      over_only=False, under_ev=0.50, best_ev=0.50,
                      best_side="under", under_price=150.0, over_price=140.0,
                      over_ev=0.10)
        self.assertEqual(pc._raw_best(row)["side"], "under")
        self.assertFalse(pc._over_only_value(row))


class StandaloneSettlementTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.conn = sqlite3.connect(":memory:")
        self.addCleanup(self.conn.close)
        create_tables(self.conn)

    def _insert(self, game_id):
        self.conn.execute(
            """INSERT INTO user_bets
               (bet_type, game_id, team_or_player, prop_type, line, prediction,
                stake, odds, sport, placed_at)
               VALUES ('player_prop', ?, 'Alpha Receiver', 'Passing Yards',
                       224.5, 'over', 10, -110, 'nfl', '2026-12-13T12:00:00')""",
            (game_id,),
        )
        self.conn.commit()

    def test_default_is_standalone_only(self):
        default = inspect.signature(settle_nfl_user_bets) \
            .parameters["standalone_only"].default
        self.assertIs(default, True)

    def test_mirrored_rows_skipped_by_default_settled_on_request(self):
        mirrored = "NFL_PROP_2026_14_MIN_NE_00_ALPHA_PASSING_YARDS_MAIN_OVER_224_5"
        self._insert(mirrored)
        box = {ESPN: {"111": _stats()}}
        summary = settle_nfl_user_bets(scores_df=SCORES,
                                       boxscores_by_event=box, conn=self.conn,
                                       nfl_db_path=None)
        self.assertEqual(summary["settled"], 0)
        self.assertEqual(summary["pending"], 1)
        summary = settle_nfl_user_bets(scores_df=SCORES,
                                       boxscores_by_event=box, conn=self.conn,
                                       nfl_db_path=None, standalone_only=False)
        self.assertEqual(summary["settled"], 1)

    def test_standalone_rows_settle_by_default(self):
        self._insert(GAME)
        box = {ESPN: {"111": _stats()}}
        summary = settle_nfl_user_bets(scores_df=SCORES,
                                       boxscores_by_event=box, conn=self.conn,
                                       nfl_db_path=None)
        self.assertEqual(summary["settled"], 1)
        self.assertEqual(summary["wins"], 1)


if __name__ == "__main__":
    unittest.main()
