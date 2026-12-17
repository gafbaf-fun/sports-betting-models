import os
import sqlite3
import sys
import tempfile
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from model.database import create_tables
from model.nba_opportunities import archive_slate, settle_opportunities


def _make_db():
    fd, path = tempfile.mkstemp(suffix=".db")
    os.close(fd)
    conn = sqlite3.connect(path)
    create_tables(conn)
    conn.commit()
    conn.close()
    return path


def _prop_candidate(**overrides):
    base = {
        "id": "20260305_JALEN_WILLIAMS_OVER_19_5_POINTS",
        "game_id": "espn_3001",
        "game_date": "2026-03-05",
        "matchup": "BOS @ OKC",
        "bet_type": "player_prop",
        "pick_type": "over",
        "selection": "Jalen Williams Over 19.5 Points",
        "team": "OKC",
        "opponent": "BOS",
        "home_team": "OKC",
        "away_team": "BOS",
        "player_name": "Jalen Williams",
        "prop_type": "Points",
        "line": 19.5,
        "odds": -110,
        "model_prob": 0.58,
        "raw_model_prob": 0.58,
        "market_prob": 0.52,
        "ev": 0.08,
    }
    base.update(overrides)
    return base


def _team_candidate(**overrides):
    base = {
        "id": "20260305_OKC_ML",
        "game_id": "espn_3001",
        "game_date": "2026-03-05",
        "matchup": "BOS @ OKC",
        "bet_type": "moneyline",
        "pick_type": "win",
        "selection": "OKC ML",
        "team": "OKC",
        "opponent": "BOS",
        "home_team": "OKC",
        "away_team": "BOS",
        "line": None,
        "odds": -120,
        "model_prob": 0.60,
        "raw_model_prob": 0.60,
        "market_prob": 0.55,
        "ev": 0.05,
    }
    base.update(overrides)
    return base


class SettlementHardeningTests(unittest.TestCase):
    def test_postponed_game_date_mismatch_is_not_graded(self):
        db = _make_db()
        try:
            slate = {
                "generated_at": "2026-03-05T12:00:00-05:00",
                "slate_date": "2026-03-05",
                "source": "test",
                "candidates": [_team_candidate(), _prop_candidate()],
                "out_players": [],
            }
            archive_slate(slate, db_path=db)

            conn = sqlite3.connect(db)
            # Same game_id but actual game happened on a different date (postponed).
            conn.execute(
                """INSERT INTO game_results (game_id, game_date, home_team, away_team, home_score, away_score, winner)
                   VALUES (?, ?, ?, ?, ?, ?, ?)""",
                ("espn_3001", "2026-03-06", "OKC", "BOS", 120, 100, "OKC"),
            )
            conn.execute(
                """INSERT INTO player_game_stats
                   (game_id, game_date, player_name, player_id, team, pts, reb, ast, fg3m, blk, stl, tov, min)
                   VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                ("espn_3001", "2026-03-06", "Jalen Williams", "jw1", "OKC", 30, 5, 4, 2, 0, 1, 2, "35:00"),
            )
            conn.commit()
            conn.close()

            summary = settle_opportunities(db_path=db)
            self.assertEqual(summary["settled"], 0)
            self.assertEqual(summary["dnp"], 0)
            self.assertEqual(summary["pending"], 2)
            self.assertEqual(summary["errors"], 0)

            conn = sqlite3.connect(db)
            conn.row_factory = sqlite3.Row
            rows = {r["selection"]: dict(r) for r in conn.execute("SELECT * FROM nba_opportunities").fetchall()}
            conn.close()

            for sel in ("OKC ML", "Jalen Williams Over 19.5 Points"):
                self.assertIn(rows[sel]["actual_result"], (None, "PENDING"))
                self.assertIn("game_date_mismatch", rows[sel]["grade_note"] or "")
                self.assertIsNone(rows[sel]["settled_at"])
        finally:
            os.unlink(db)

    def test_unrelated_same_date_rows_do_not_grade_or_dnp(self):
        db = _make_db()
        try:
            slate = {
                "generated_at": "2026-03-05T12:00:00-05:00",
                "slate_date": "2026-03-05",
                "source": "test",
                "candidates": [_prop_candidate()],
                "out_players": [],
            }
            archive_slate(slate, db_path=db)

            conn = sqlite3.connect(db)
            # The specific game is final but has no box-score rows synced.
            conn.execute(
                """INSERT INTO game_results (game_id, game_date, home_team, away_team, home_score, away_score, winner)
                   VALUES (?, ?, ?, ?, ?, ?, ?)""",
                ("espn_3001", "2026-03-05", "OKC", "BOS", 111, 109, "OKC"),
            )
            # Unrelated same-date game has a player with same name and a box score.
            conn.execute(
                """INSERT INTO game_results (game_id, game_date, home_team, away_team, home_score, away_score, winner)
                   VALUES (?, ?, ?, ?, ?, ?, ?)""",
                ("espn_9999", "2026-03-05", "LAL", "PHX", 120, 118, "LAL"),
            )
            conn.execute(
                """INSERT INTO player_game_stats
                   (game_id, game_date, player_name, player_id, team, pts, reb, ast, fg3m, blk, stl, tov, min)
                   VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                ("espn_9999", "2026-03-05", "Jalen Williams", "jw_other", "OKC", 35, 7, 6, 3, 1, 2, 2, "38:00"),
            )
            conn.commit()
            conn.close()

            summary = settle_opportunities(db_path=db)
            self.assertEqual(summary["settled"], 0)
            self.assertEqual(summary["dnp"], 0)
            self.assertEqual(summary["pending"], 1)

            conn = sqlite3.connect(db)
            conn.row_factory = sqlite3.Row
            row = conn.execute("SELECT * FROM nba_opportunities").fetchone()
            conn.close()

            self.assertIn(row["actual_result"], (None, "PENDING"))
            self.assertEqual(row["grade_note"], "boxscore_not_synced")
            self.assertIsNone(row["actual_stat"])
        finally:
            os.unlink(db)

    def test_exact_normalized_match_before_loose_unique_fallback(self):
        db = _make_db()
        try:
            slate = {
                "generated_at": "2026-03-05T12:00:00-05:00",
                "slate_date": "2026-03-05",
                "source": "test",
                "candidates": [
                    _prop_candidate(
                        id="exact_match",
                        selection="Mike Smith Over 24.5 Points",
                        player_name="Mike Smith",
                        line=24.5,
                    ),
                    _prop_candidate(
                        id="loose_unique",
                        selection="Alex Smith Over 10.5 Points",
                        player_name="Alex Smith",
                        prop_type="Points",
                        line=10.5,
                    ),
                ],
                "out_players": [],
            }
            archive_slate(slate, db_path=db)

            conn = sqlite3.connect(db)
            conn.execute(
                """INSERT INTO game_results (game_id, game_date, home_team, away_team, home_score, away_score, winner)
                   VALUES (?, ?, ?, ?, ?, ?, ?)""",
                ("espn_3001", "2026-03-05", "OKC", "BOS", 111, 109, "OKC"),
            )
            # Exact normalized match should win over a loose/prefix candidate.
            conn.execute(
                """INSERT INTO player_game_stats
                   (game_id, game_date, player_name, player_id, team, pts, reb, ast, fg3m, blk, stl, tov, min)
                   VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                ("espn_3001", "2026-03-05", "Mike Smith", "ms1", "OKC", 30, 4, 3, 2, 0, 1, 1, "34:00"),
            )
            conn.execute(
                """INSERT INTO player_game_stats
                   (game_id, game_date, player_name, player_id, team, pts, reb, ast, fg3m, blk, stl, tov, min)
                   VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                ("espn_3001", "2026-03-05", "Michael Smith", "ms2", "OKC", 2, 1, 0, 0, 0, 0, 0, "5:00"),
            )
            # Loose unique fallback (first-name prefix, same last name) should match.
            conn.execute(
                """INSERT INTO player_game_stats
                   (game_id, game_date, player_name, player_id, team, pts, reb, ast, fg3m, blk, stl, tov, min)
                   VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                ("espn_3001", "2026-03-05", "Alexander Smith", "as1", "OKC", 14, 2, 3, 1, 0, 0, 1, "28:00"),
            )
            conn.commit()
            conn.close()

            summary = settle_opportunities(db_path=db)
            self.assertEqual(summary["errors"], 0)
            self.assertEqual(summary["settled"], 2)

            conn = sqlite3.connect(db)
            conn.row_factory = sqlite3.Row
            rows = {r["selection"]: dict(r) for r in conn.execute("SELECT * FROM nba_opportunities").fetchall()}
            conn.close()

            self.assertEqual(rows["Mike Smith Over 24.5 Points"]["actual_result"], "WIN")
            self.assertEqual(rows["Mike Smith Over 24.5 Points"]["actual_stat"], 30.0)
            self.assertEqual(rows["Alex Smith Over 10.5 Points"]["actual_result"], "WIN")
            self.assertEqual(rows["Alex Smith Over 10.5 Points"]["actual_stat"], 14.0)
        finally:
            os.unlink(db)

    def test_ambiguous_name_and_team_mismatch_do_not_grade(self):
        db = _make_db()
        try:
            slate = {
                "generated_at": "2026-03-05T12:00:00-05:00",
                "slate_date": "2026-03-05",
                "source": "test",
                "candidates": [
                    _prop_candidate(
                        id="ambiguous",
                        selection="John Allen Over 10.5 Points",
                        player_name="John Allen",
                        line=10.5,
                    ),
                    _prop_candidate(
                        id="team_mismatch",
                        selection="Marcus Morris Over 8.5 Points",
                        player_name="Marcus Morris",
                        team="OKC",
                        line=8.5,
                    ),
                ],
                "out_players": [],
            }
            archive_slate(slate, db_path=db)

            conn = sqlite3.connect(db)
            conn.execute(
                """INSERT INTO game_results (game_id, game_date, home_team, away_team, home_score, away_score, winner)
                   VALUES (?, ?, ?, ?, ?, ?, ?)""",
                ("espn_3001", "2026-03-05", "OKC", "BOS", 111, 109, "OKC"),
            )
            # Two plausible loose matches for John Allen -> ambiguous.
            conn.execute(
                """INSERT INTO player_game_stats
                   (game_id, game_date, player_name, player_id, team, pts, reb, ast, fg3m, blk, stl, tov, min)
                   VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                ("espn_3001", "2026-03-05", "Johnny Allen", "ja1", "OKC", 15, 3, 2, 1, 0, 0, 1, "30:00"),
            )
            conn.execute(
                """INSERT INTO player_game_stats
                   (game_id, game_date, player_name, player_id, team, pts, reb, ast, fg3m, blk, stl, tov, min)
                   VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                ("espn_3001", "2026-03-05", "Johnathan Allen", "ja2", "OKC", 12, 4, 1, 0, 0, 1, 1, "25:00"),
            )
            # Same exact name but different team than the row's team -> mismatch.
            conn.execute(
                """INSERT INTO player_game_stats
                   (game_id, game_date, player_name, player_id, team, pts, reb, ast, fg3m, blk, stl, tov, min)
                   VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                ("espn_3001", "2026-03-05", "Marcus Morris", "mm1", "BOS", 20, 5, 2, 2, 0, 0, 1, "32:00"),
            )
            conn.commit()
            conn.close()

            summary = settle_opportunities(db_path=db)
            self.assertEqual(summary["settled"], 0)
            self.assertEqual(summary["pending"], 2)

            conn = sqlite3.connect(db)
            conn.row_factory = sqlite3.Row
            rows = {r["selection"]: dict(r) for r in conn.execute("SELECT * FROM nba_opportunities").fetchall()}
            conn.close()

            self.assertIn(rows["John Allen Over 10.5 Points"]["actual_result"], (None, "PENDING"))
            self.assertEqual(rows["John Allen Over 10.5 Points"]["grade_note"], "ambiguous_player_name_match")
            self.assertIn(rows["Marcus Morris Over 8.5 Points"]["actual_result"], (None, "PENDING"))
            self.assertEqual(rows["Marcus Morris Over 8.5 Points"]["grade_note"], "player_team_mismatch")
        finally:
            os.unlink(db)

    def test_invalid_inputs_count_as_errors_and_notes_are_updated(self):
        db = _make_db()
        try:
            slate = {
                "generated_at": "2026-03-05T12:00:00-05:00",
                "slate_date": "2026-03-05",
                "source": "test",
                "candidates": [
                    _team_candidate(id="bad_ml_odds", selection="OKC ML bad odds", odds=0),
                    _team_candidate(id="bad_spread_line", selection="OKC -bad", bet_type="spread", pick_type="cover", line=None),
                    _prop_candidate(id="bad_prop_odds", selection="Jalen Williams Over 19.5 Points bad odds", odds="oops"),
                    _prop_candidate(id="missing_prop_line", selection="Jalen Williams Over missing", line=None),
                ],
                "out_players": [],
            }
            archive_slate(slate, db_path=db)

            conn = sqlite3.connect(db)
            # Pre-existing pending note should be replaced/updated on pending re-grade.
            conn.execute("UPDATE nba_opportunities SET grade_note = 'old_note' WHERE selection = 'OKC ML bad odds'")
            conn.execute(
                """INSERT INTO game_results (game_id, game_date, home_team, away_team, home_score, away_score, winner)
                   VALUES (?, ?, ?, ?, ?, ?, ?)""",
                ("espn_3001", "2026-03-05", "OKC", "BOS", 111, 109, "OKC"),
            )
            conn.execute(
                """INSERT INTO player_game_stats
                   (game_id, game_date, player_name, player_id, team, pts, reb, ast, fg3m, blk, stl, tov, min)
                   VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                ("espn_3001", "2026-03-05", "Jalen Williams", "jw1", "OKC", 30, 5, 4, 2, 0, 1, 2, "35:00"),
            )
            conn.commit()
            conn.close()

            summary = settle_opportunities(db_path=db)
            self.assertEqual(summary["settled"], 0)
            self.assertEqual(summary["pending"], 4)
            self.assertGreaterEqual(summary["errors"], 4)

            conn = sqlite3.connect(db)
            conn.row_factory = sqlite3.Row
            rows = {r["selection"]: dict(r) for r in conn.execute("SELECT * FROM nba_opportunities").fetchall()}
            conn.close()

            self.assertEqual(rows["OKC ML bad odds"]["grade_note"], "invalid_odds")
            self.assertEqual(rows["OKC -bad"]["grade_note"], "missing_line")
            self.assertEqual(rows["Jalen Williams Over 19.5 Points bad odds"]["grade_note"], "invalid_odds")
            self.assertEqual(rows["Jalen Williams Over missing"]["grade_note"], "missing_line")
            for row in rows.values():
                self.assertIn(row["actual_result"], (None, "PENDING"))
                self.assertIsNone(row["settled_at"])
        finally:
            os.unlink(db)

    def test_missing_or_unsupported_game_data_is_pending_with_note(self):
        db = _make_db()
        try:
            slate = {
                "generated_at": "2026-03-05T12:00:00-05:00",
                "slate_date": "2026-03-05",
                "source": "test",
                "candidates": [
                    _team_candidate(id="no_game", selection="OKC ML no game", game_id="espn_missing"),
                    _prop_candidate(id="no_game_prop", selection="Jalen Williams Over 19.5 Points no game", game_id="espn_missing"),
                ],
                "out_players": [],
            }
            archive_slate(slate, db_path=db)

            summary = settle_opportunities(db_path=db)
            self.assertEqual(summary["settled"], 0)
            self.assertEqual(summary["pending"], 2)
            self.assertEqual(summary["errors"], 0)

            conn = sqlite3.connect(db)
            conn.row_factory = sqlite3.Row
            rows = {r["selection"]: dict(r) for r in conn.execute("SELECT * FROM nba_opportunities").fetchall()}
            conn.close()

            for row in rows.values():
                self.assertIn(row["actual_result"], (None, "PENDING"))
                self.assertIn((row["grade_note"] or ""), ("game_unmatched", "missing_game_results_table"))

        finally:
            os.unlink(db)


if __name__ == "__main__":
    unittest.main()
