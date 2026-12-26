"""SQLite fixtures for NBA opportunity tests."""

import os
import sqlite3
import tempfile

from model.database import create_tables
from model.nba_opportunities import archive_slate


def make_db(with_tables=True):
    fd, path = tempfile.mkstemp(suffix=".db")
    os.close(fd)
    if with_tables:
        conn = sqlite3.connect(path)
        create_tables(conn)
        conn.commit()
        conn.close()
    return path


def insert_game(conn, *values):
    conn.execute(
        """INSERT INTO game_results (game_id, game_date, home_team, away_team, home_score, away_score, winner)
       VALUES (?, ?, ?, ?, ?, ?, ?)""",
        values,
    )


def insert_player_stats(conn, *values):
    conn.execute(
        """INSERT INTO player_game_stats
       (game_id, game_date, player_name, player_id, team, pts, reb, ast, fg3m, blk, stl, tov, min)
       VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
        values,
    )


def rows_by_selection(db):
    conn = sqlite3.connect(db)
    conn.row_factory = sqlite3.Row
    rows = {r["selection"]: dict(r) for r in conn.execute("SELECT * FROM nba_opportunities").fetchall()}
    conn.close()
    return rows


def archive(db, candidates, slate_date):
    archive_slate(
        {
            "generated_at": f"{slate_date}T12:00:00-05:00",
            "slate_date": str(slate_date),
            "source": "test",
            "candidates": candidates,
            "out_players": [],
        },
        db_path=db,
    )
