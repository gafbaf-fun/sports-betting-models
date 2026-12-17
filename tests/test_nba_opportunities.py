import os
import sqlite3
import sys
import tempfile
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from model.database import create_tables
from model.nba_opportunities import archive_slate, calibration_report, settle_opportunities


def _make_db():
    fd, path = tempfile.mkstemp(suffix=".db")
    os.close(fd)
    conn = sqlite3.connect(path)
    create_tables(conn)
    conn.commit()
    conn.close()
    return path


def _sample_slate(generated_at="2026-03-01T12:00:00-05:00", slate_date="2026-03-01"):
    return {
        "generated_at": generated_at,
        "slate_date": slate_date,
        "source": "DraftKings via ESPN (test)",
        "candidates": [
            {
                "id": f"{slate_date.replace('-', '')}_NYK_ML",
                "game_id": "espn_1001",
                "matchup": "BOS @ NYK",
                "commence_time": f"{slate_date}T23:00:00Z",
                "game_date": slate_date,
                "bet_type": "moneyline",
                "pick_type": "win",
                "selection": "NYK ML",
                "team": "NYK",
                "opponent": "BOS",
                "home_team": "NYK",
                "away_team": "BOS",
                "line": None,
                "odds": -130,
                "decimal_odds": 1.7692,
                "model_prob": 0.60,
                "raw_model_prob": 0.58,
                "market_prob": 0.565,
                "novig_market_prob": 0.555,
                "edge": 0.035,
                "ev": 0.0615,
                "method": "logreg",
                "injury_flag": None,
            },
            {
                "id": f"{slate_date.replace('-', '')}_BOS_PLUS_3_5",
                "game_id": "espn_1001",
                "matchup": "BOS @ NYK",
                "commence_time": f"{slate_date}T23:00:00Z",
                "game_date": slate_date,
                "bet_type": "spread",
                "pick_type": "cover",
                "selection": "BOS +3.5",
                "team": "BOS",
                "opponent": "NYK",
                "home_team": "NYK",
                "away_team": "BOS",
                "line": 3.5,
                "odds": -110,
                "decimal_odds": 1.9091,
                "model_prob": 0.54,
                "raw_model_prob": 0.54,
                "market_prob": 0.5238,
                "novig_market_prob": 0.5,
                "edge": 0.0162,
                "ev": 0.0309,
                "method": "ridge",
                "expected_margin": -2.1,
            },
            {
                "id": f"{slate_date.replace('-', '')}_JAYSON_TATUM_OVER_27_5_POINTS",
                "game_id": "espn_1001",
                "matchup": "BOS @ NYK",
                "commence_time": f"{slate_date}T23:00:00Z",
                "game_date": slate_date,
                "bet_type": "player_prop",
                "pick_type": "over",
                "selection": "Jayson Tatum Over 27.5 Points",
                "team": "BOS",
                "opponent": "NYK",
                "home_team": "NYK",
                "away_team": "BOS",
                "player_name": "Jayson Tatum",
                "prop_type": "Points",
                "line": 27.5,
                "odds": -115,
                "decimal_odds": 1.8696,
                "model_prob": 0.57,
                "raw_model_prob": 0.57,
                "market_prob": 0.535,
                "novig_market_prob": 0.52,
                "edge": 0.035,
                "ev": 0.065,
                "predicted_value": 29.1,
                "method": "bayes",
            },
        ],
        "out_players": [
            {
                "id": f"{slate_date.replace('-', '')}_KRISTAPS_PORZINGIS_OVER_18_5_POINTS",
                "game_id": "espn_1001",
                "matchup": "BOS @ NYK",
                "commence_time": f"{slate_date}T23:00:00Z",
                "game_date": slate_date,
                "bet_type": "player_prop",
                "pick_type": "over",
                "selection": "Kristaps Porzingis Over 18.5 Points",
                "team": "BOS",
                "opponent": "NYK",
                "home_team": "NYK",
                "away_team": "BOS",
                "player_name": "Kristaps Porzingis",
                "prop_type": "Points",
                "line": 18.5,
                "odds": -120,
                "decimal_odds": 1.8333,
                "model_prob": 0.62,
                "raw_model_prob": 0.62,
                "market_prob": 0.545,
                "novig_market_prob": 0.53,
                "edge": 0.075,
                "ev": 0.136,
                "injury_status": "Out",
                "injury_flag": "Kristaps Porzingis Out - ankle",
            }
        ],
    }


class OpportunityTests(unittest.TestCase):
    def test_archive_is_idempotent_and_captures_fields(self):
        db = _make_db()
        try:
            slate = _sample_slate()
            card = {"selected_mode": "overall", "picks": [slate["candidates"][0]]}

            first = archive_slate(slate, card=card, db_path=db)
            second = archive_slate(slate, card=card, db_path=db)

            assert first["archived"] == 4
            assert first["inserted"] == 4
            assert second["inserted"] == 0
            assert second["duplicates"] == 4

            conn = sqlite3.connect(db)
            conn.row_factory = sqlite3.Row
            rows = conn.execute("SELECT * FROM nba_opportunities ORDER BY id").fetchall()
            conn.close()

            assert len(rows) == 4
            by_sel = {r["selection"]: dict(r) for r in rows}

            ml = by_sel["NYK ML"]
            assert ml["candidate_source"] == "candidate"
            assert ml["card_picked"] == 1
            assert ml["model_prob"] == 0.60
            assert ml["raw_model_prob"] == 0.58
            assert ml["market_prob"] == 0.565
            assert ml["novig_market_prob"] == 0.555
            assert ml["odds"] == -130
            assert ml["ev"] == 0.0615
            assert ml["slate_date"] == "2026-03-01"
            assert ml["generated_at"] == "2026-03-01T12:00:00-05:00"
            assert "logreg" in (ml["diagnostics_json"] or "")

            out = by_sel["Kristaps Porzingis Over 18.5 Points"]
            assert out["candidate_source"] == "out_player"
            assert out["is_out_player"] == 1
            assert out["injury_status"] == "Out"
            assert out["raw_model_prob"] == 0.62
            assert out["model_prob"] == 0.62
        finally:
            os.unlink(db)


    def test_repeat_refresh_does_not_inflate_report(self):
        db = _make_db()
        try:
            slate1 = _sample_slate(generated_at="2026-03-01T12:00:00-05:00")
            slate2 = _sample_slate(generated_at="2026-03-01T12:10:00-05:00")  # refresh, same picks
            # Change odds/prob slightly to simulate market movement refresh.
            slate2["candidates"][0] = dict(slate2["candidates"][0], odds=-135, model_prob=0.605, ev=0.052)
            archive_slate(slate1, db_path=db)
            archive_slate(slate2, db_path=db)

            conn = sqlite3.connect(db)
            total = conn.execute("SELECT COUNT(*) FROM nba_opportunities").fetchone()[0]
            conn.close()
            # Second refresh inserts new rows (different opportunity_key because odds/prob changed),
            # but report must dedupe by logical key.
            assert total == 8

            report = calibration_report(db_path=db)
            overall = next(r for r in report if r["group_by"] == "overall" and r["group_key"] == "all")
            assert overall["count"] == 4  # not 8
        finally:
            os.unlink(db)


    def test_settle_moneyline_spread_and_prop_outcomes(self):
        db = _make_db()
        try:
            slate = _sample_slate()
            archive_slate(slate, db_path=db)

            conn = sqlite3.connect(db)
            conn.execute(
                """INSERT INTO game_results (game_id, game_date, home_team, away_team, home_score, away_score, winner)
                   VALUES (?, ?, ?, ?, ?, ?, ?)""",
                ("espn_1001", "2026-03-01", "NYK", "BOS", 110, 105, "NYK"),
            )
            # Tatum played and scored 30 (over 27.5) -> WIN
            conn.execute(
                """INSERT INTO player_game_stats
                   (game_id, game_date, player_name, player_id, team, pts, reb, ast, fg3m, blk, stl, tov, min)
                   VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                ("espn_1001", "2026-03-01", "Jayson Tatum", "jt1", "BOS", 30, 8, 5, 3, 1, 1, 2, "36:00"),
            )
            # Porzingis Out/DNP - no row; but box score exists for game so he should be DNP.
            conn.commit()
            conn.close()

            summary = settle_opportunities(db_path=db)
            assert summary["settled"] == 4
            assert summary["wins"] >= 2  # ML win, prop over win
            assert summary["losses"] >= 1  # BOS +3.5 loses (lost by 5, +3.5 => -1.5)
            assert summary["dnp"] == 1

            conn = sqlite3.connect(db)
            conn.row_factory = sqlite3.Row
            rows = {r["selection"]: dict(r) for r in conn.execute("SELECT * FROM nba_opportunities").fetchall()}
            conn.close()

            assert rows["NYK ML"]["actual_result"] == "WIN"
            assert rows["NYK ML"]["profit_loss"] > 0
            assert rows["BOS +3.5"]["actual_result"] == "LOSS"
            assert rows["BOS +3.5"]["profit_loss"] == -1.0
            assert rows["Jayson Tatum Over 27.5 Points"]["actual_result"] == "WIN"
            assert rows["Jayson Tatum Over 27.5 Points"]["actual_stat"] == 30.0
            assert rows["Kristaps Porzingis Over 18.5 Points"]["actual_result"] == "DNP"
            assert rows["Kristaps Porzingis Over 18.5 Points"]["profit_loss"] == 0.0
        finally:
            os.unlink(db)


    def test_push_pending_and_normalized_name_grading(self):
        db = _make_db()
        try:
            slate = {
                "generated_at": "2026-03-02T12:00:00-05:00",
                "slate_date": "2026-03-02",
                "source": "test",
                "candidates": [
                    {
                        "id": "20260302_LAL_MINUS_3_0",
                        "game_id": "espn_2001",
                        "game_date": "2026-03-02",
                        "matchup": "PHX @ LAL",
                        "bet_type": "spread",
                        "pick_type": "cover",
                        "selection": "LAL -3.0",
                        "team": "LAL",
                        "opponent": "PHX",
                        "home_team": "LAL",
                        "away_team": "PHX",
                        "line": -3.0,
                        "odds": -110,
                        "model_prob": 0.52,
                        "raw_model_prob": 0.52,
                        "market_prob": 0.5,
                        "ev": 0.01,
                    },
                    {
                        "id": "20260302_LUKA_UNDER_31_5_POINTS",
                        "game_id": "espn_2001",
                        "game_date": "2026-03-02",
                        "matchup": "PHX @ LAL",
                        "bet_type": "player_prop",
                        "pick_type": "under",
                        "selection": "Luka Doncic Under 31.5 Points",
                        "team": "LAL",
                        "opponent": "PHX",
                        "home_team": "LAL",
                        "away_team": "PHX",
                        "player_name": "Luka Doncic",
                        "prop_type": "Points",
                        "line": 31.5,
                        "odds": -110,
                        "model_prob": 0.55,
                        "raw_model_prob": 0.55,
                        "market_prob": 0.5,
                        "ev": 0.05,
                    },
                    {
                        "id": "20260302_PENDING_ML",
                        "game_id": "espn_2002",
                        "game_date": "2026-03-02",
                        "matchup": "MIA @ NYK",
                        "bet_type": "moneyline",
                        "pick_type": "win",
                        "selection": "MIA ML",
                        "team": "MIA",
                        "opponent": "NYK",
                        "home_team": "NYK",
                        "away_team": "MIA",
                        "line": None,
                        "odds": 120,
                        "model_prob": 0.48,
                        "raw_model_prob": 0.46,
                        "market_prob": 0.45,
                        "ev": 0.056,
                    },
                ],
                "out_players": [],
            }
            archive_slate(slate, db_path=db)

            conn = sqlite3.connect(db)
            # Final game: LAL wins by exactly 3 => spread push.
            conn.execute(
                """INSERT INTO game_results (game_id, game_date, home_team, away_team, home_score, away_score, winner)
                   VALUES (?, ?, ?, ?, ?, ?, ?)""",
                ("espn_2001", "2026-03-02", "LAL", "PHX", 103, 100, "LAL"),
            )
            # Luka stored with accent/suffix in box score name; should normalize-match.
            conn.execute(
                """INSERT INTO player_game_stats
                   (game_id, game_date, player_name, player_id, team, pts, reb, ast, fg3m, blk, stl, tov, min)
                   VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                ("espn_2001", "2026-03-02", "Luka Dončić Jr.", "ld77", "LAL", 28, 7, 9, 2, 0, 1, 4, "35:12"),
            )
            conn.commit()
            conn.close()

            summary = settle_opportunities(db_path=db)
            assert summary["settled"] == 2
            assert summary["pushes"] == 1
            assert summary["wins"] == 1
            assert summary["pending"] == 1

            conn = sqlite3.connect(db)
            conn.row_factory = sqlite3.Row
            rows = {r["selection"]: dict(r) for r in conn.execute("SELECT * FROM nba_opportunities").fetchall()}
            conn.close()

            assert rows["LAL -3.0"]["actual_result"] == "PUSH"
            assert rows["LAL -3.0"]["profit_loss"] == 0.0
            assert rows["Luka Doncic Under 31.5 Points"]["actual_result"] == "WIN"
            assert rows["Luka Doncic Under 31.5 Points"]["actual_stat"] == 28.0
            assert rows["MIA ML"]["actual_result"] is None or rows["MIA ML"]["actual_result"] == "PENDING"
        finally:
            os.unlink(db)


    def test_calibration_report_shape_and_metrics(self):
        db = _make_db()
        try:
            slate = _sample_slate()
            archive_slate(slate, db_path=db)

            conn = sqlite3.connect(db)
            conn.execute(
                """INSERT INTO game_results (game_id, game_date, home_team, away_team, home_score, away_score, winner)
                   VALUES (?, ?, ?, ?, ?, ?, ?)""",
                ("espn_1001", "2026-03-01", "NYK", "BOS", 110, 105, "NYK"),
            )
            conn.execute(
                """INSERT INTO player_game_stats
                   (game_id, game_date, player_name, player_id, team, pts, reb, ast, fg3m, blk, stl, tov, min)
                   VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                ("espn_1001", "2026-03-01", "Jayson Tatum", "jt1", "BOS", 30, 8, 5, 3, 1, 1, 2, "36:00"),
            )
            conn.commit()
            conn.close()
            settle_opportunities(db_path=db)

            report = calibration_report(db_path=db)
            assert isinstance(report, list)
            assert report
            assert all(isinstance(r, dict) for r in report)

            required = {
                "group_by", "group_key", "count", "graded_count", "win_count", "loss_count",
                "push_count", "dnp_count", "pending_count", "expected_win_rate", "actual_win_rate",
                "brier", "flat_stake_roi",
            }
            for row in report:
                assert required.issubset(row.keys())

            overall = next(r for r in report if r["group_by"] == "overall")
            assert overall["count"] == 4
            assert overall["graded_count"] == 3  # ml win, spread loss, prop win; dnp excluded
            assert overall["dnp_count"] == 1
            assert overall["actual_win_rate"] is not None
            assert overall["expected_win_rate"] is not None
            assert overall["brier"] is not None
            assert overall["flat_stake_roi"] is not None

            group_bys = {r["group_by"] for r in report}
            assert "market" in group_bys
            assert "prop_type" in group_bys
            assert "prob_bucket" in group_bys
            assert "ev_bucket" in group_bys
            assert "market_prop" in group_bys

            # Deduped refresh should not change counts.
            slate2 = _sample_slate(generated_at="2026-03-01T12:30:00-05:00")
            archive_slate(slate2, db_path=db)
            report2 = calibration_report(db_path=db)
            overall2 = next(r for r in report2 if r["group_by"] == "overall")
            assert overall2["count"] == 4
        finally:
            os.unlink(db)


    def test_detail_page_snapshot_does_not_erase_picked_attribution(self):
        db = _make_db()
        try:
            slate = _sample_slate()
            card = {"selected_mode": "overall", "picks": [slate["candidates"][0]]}
            archive_slate(slate, card=card, db_path=db)

            # Detail-page style archive: no card, later timestamp, slightly different price.
            detail = _sample_slate(generated_at="2026-03-01T12:30:00-05:00")
            detail["candidates"][0] = dict(detail["candidates"][0], odds=-135, model_prob=0.605, ev=0.052)
            detail["candidates"][1] = dict(detail["candidates"][1], odds=-115, ev=0.02)
            archive_slate(detail, db_path=db)  # no card

            picked = calibration_report(db_path=db, scope="picked")
            overall = next(r for r in picked if r["group_by"] == "overall")
            self.assertEqual(overall["count"], 1)

            # The latest snapshot wins for pricing, but picked attribution comes from the card snapshot.
            all_rows = calibration_report(db_path=db, scope="all")
            all_overall = next(r for r in all_rows if r["group_by"] == "overall")
            self.assertEqual(all_overall["count"], 4)

            # Verify the representative row kept latest price but preserved picked flag.
            conn = sqlite3.connect(db)
            conn.row_factory = sqlite3.Row
            raw = conn.execute("SELECT * FROM nba_opportunities ORDER BY id").fetchall()
            conn.close()
            nyk = [dict(r) for r in raw if r["selection"] == "NYK ML"]
            self.assertEqual(len(nyk), 2)
            latest = max(nyk, key=lambda r: (r["generated_at"], r["id"]))
            self.assertEqual(latest["card_picked"], 0)  # detail snapshot row itself is unpicked
            self.assertAlmostEqual(latest["odds"], -135.0)

            # But the picked scope still finds it (overlay from card-associated snapshot).
            picked_prop = calibration_report(db_path=db, scope="picked")
            self.assertEqual(next(r for r in picked_prop if r["group_by"] == "overall")["count"], 1)

            # A later card-associated snapshot that unpicks should win over the older picked one.
            card2 = {"selected_mode": "overall", "picks": [slate["candidates"][1]]}
            rerender = _sample_slate(generated_at="2026-03-01T12:40:00-05:00")
            archive_slate(rerender, card=card2, db_path=db)
            picked2 = calibration_report(db_path=db, scope="picked")
            overall2 = next(r for r in picked2 if r["group_by"] == "overall")
            self.assertEqual(overall2["count"], 1)
            # Now the picked one should be BOS +3.5, not NYK ML.
            # Confirm NYK ML is no longer picked.
            conn = sqlite3.connect(db)
            conn.row_factory = sqlite3.Row
            # Use calibration report scopes as proxy: picked count stayed 1 but identity changed.
            conn.close()
            picked_market = [r for r in picked2 if r["group_by"] == "market"]
            markets = {r["group_key"] for r in picked_market}
            self.assertIn("spread", markets)
            self.assertNotIn("moneyline", markets)
        finally:
            os.unlink(db)


    def test_official_rerun_preserves_original_on_empty_and_started_games(self):
        db = _make_db()
        try:
            slate = _sample_slate(generated_at="2026-03-01T12:00:00-05:00")
            # Initial official archive happens before games start.
            pre_start_nyk = dict(slate["candidates"][0], commence_time="2026-03-01T18:30:00Z")
            pre_start_bos = dict(slate["candidates"][1], game_id="espn_1002", commence_time="2026-03-01T23:30:00Z")
            slate["candidates"] = [pre_start_nyk, pre_start_bos, slate["candidates"][2]]
            card = {"selected_mode": "overall", "picks": [pre_start_nyk, pre_start_bos]}
            # The first save must precede tipoff. Later reruns happen after it.
            from datetime import datetime, timezone
            from unittest.mock import patch
            with patch("model.nba_opportunities.datetime", wraps=datetime) as clock:
                clock.now.return_value = datetime(2026, 3, 1, 17, tzinfo=timezone.utc)
                archive_slate(slate, card=card, db_path=db, official=True)

            conn = sqlite3.connect(db)
            conn.row_factory = sqlite3.Row
            orig = {r["selection"]: dict(r) for r in conn.execute(
                "SELECT selection, odds, opportunity_key, card_official FROM nba_opportunities WHERE card_official=1"
            ).fetchall()}
            conn.close()
            self.assertEqual(set(orig.keys()), {"NYK ML", "BOS +3.5"})
            orig_nyk_key = orig["NYK ML"]["opportunity_key"]
            orig_bos_key = orig["BOS +3.5"]["opportunity_key"]

            # Empty official rerun (no picks) should preserve originals.
            empty_rerun = _sample_slate(generated_at="2026-03-01T13:00:00-05:00")
            empty_rerun["candidates"] = [pre_start_nyk, pre_start_bos, empty_rerun["candidates"][2]]
            archive_slate(empty_rerun, card={"selected_mode": "overall", "picks": []}, db_path=db, official=True)

            conn = sqlite3.connect(db)
            conn.row_factory = sqlite3.Row
            after_empty = {r["selection"]: dict(r) for r in conn.execute(
                "SELECT selection, odds, opportunity_key, card_official FROM nba_opportunities WHERE card_official=1"
            ).fetchall()}
            conn.close()
            self.assertEqual(set(after_empty.keys()), {"NYK ML", "BOS +3.5"})
            self.assertEqual(after_empty["NYK ML"]["opportunity_key"], orig_nyk_key)
            self.assertEqual(after_empty["BOS +3.5"]["opportunity_key"], orig_bos_key)

            # Rerun after NYK has started: started game keeps original, future game may update.
            rerun = _sample_slate(generated_at="2026-03-01T14:00:00-05:00")
            started_nyk = dict(rerun["candidates"][0], commence_time="2026-03-01T18:30:00Z", odds=-150, ev=0.01)
            future_bos = dict(rerun["candidates"][1], game_id="espn_1002", commence_time="2026-03-01T23:30:00Z", odds=-105, ev=0.04)
            rerun["candidates"] = [started_nyk, future_bos, rerun["candidates"][2]]
            with patch("model.nba_opportunities.datetime", wraps=datetime) as clock:
                clock.now.return_value = datetime(2026, 3, 1, 19, tzinfo=timezone.utc)
                archive_slate(rerun, card={"selected_mode": "overall", "picks": [started_nyk, future_bos]}, db_path=db, official=True)

            conn = sqlite3.connect(db)
            conn.row_factory = sqlite3.Row
            after = {r["selection"]: dict(r) for r in conn.execute(
                "SELECT selection, odds, opportunity_key, card_official, commence_time FROM nba_opportunities WHERE card_official=1"
            ).fetchall()}
            all_nyk = [dict(r) for r in conn.execute(
                "SELECT opportunity_key, odds, card_official FROM nba_opportunities WHERE selection='NYK ML' ORDER BY id"
            ).fetchall()]
            all_bos = [dict(r) for r in conn.execute(
                "SELECT opportunity_key, odds, card_official FROM nba_opportunities WHERE selection='BOS +3.5' ORDER BY id"
            ).fetchall()]
            conn.close()

            # Started game preserved at original price.
            self.assertEqual(after["NYK ML"]["opportunity_key"], orig_nyk_key)
            self.assertAlmostEqual(after["NYK ML"]["odds"], -130.0)
            # New started-game snapshot must not become official (no multiple prices).
            self.assertEqual(sum(1 for r in all_nyk if r["card_official"] == 1), 1)

            # Future game updated to new price, but only one official row for that pick.
            self.assertAlmostEqual(after["BOS +3.5"]["odds"], -105.0)
            self.assertNotEqual(after["BOS +3.5"]["opportunity_key"], orig_bos_key)
            self.assertEqual(sum(1 for r in all_bos if r["card_official"] == 1), 1)
        finally:
            os.unlink(db)
