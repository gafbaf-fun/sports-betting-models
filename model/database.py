"""
SQLite database module for caching NBA stats, odds, bets, and calibration data.
"""
from contextlib import contextmanager
from datetime import datetime, timedelta
import os
import sqlite3
import sys
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import DATABASE_PATH, NBA_CURRENT_SEASON_YEAR
from model.utils import american_to_implied_prob, is_valid_minutes

_INITIALIZED_DBS = set()
_ALLOWED_STAT_COLS = {"pts", "reb", "ast", "fg3m", "blk", "stl", "tov", "min"}

_TABLE_DDLS = (
    """CREATE TABLE IF NOT EXISTS team_stats (
        id INTEGER PRIMARY KEY AUTOINCREMENT, team_id INTEGER, team_name TEXT,
        team_abbrev TEXT, season TEXT, games_played INTEGER, wins INTEGER, losses INTEGER,
        win_pct REAL, pts REAL, fgm REAL, fga REAL, fg_pct REAL, fg3m REAL, fg3a REAL,
        fg3_pct REAL, ftm REAL, fta REAL, ft_pct REAL, oreb REAL, dreb REAL, reb REAL,
        ast REAL, tov REAL, stl REAL, blk REAL, plus_minus REAL, off_rating REAL,
        def_rating REAL, net_rating REAL, pace REAL, fetched_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
    )""",
    """CREATE TABLE IF NOT EXISTS player_stats (
        id INTEGER PRIMARY KEY AUTOINCREMENT, player_id INTEGER, player_name TEXT,
        team_id INTEGER, team_abbrev TEXT, season TEXT, games_played INTEGER, minutes REAL,
        pts REAL, fgm REAL, fga REAL, fg_pct REAL, fg3m REAL, fg3a REAL, fg3_pct REAL,
        ftm REAL, fta REAL, ft_pct REAL, oreb REAL, dreb REAL, reb REAL, ast REAL,
        tov REAL, stl REAL, blk REAL, plus_minus REAL, usage_pct REAL,
        fetched_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
    )""",
    """CREATE TABLE IF NOT EXISTS game_results (
        id INTEGER PRIMARY KEY AUTOINCREMENT, game_id TEXT UNIQUE, game_date DATE,
        home_team TEXT, away_team TEXT, home_score INTEGER, away_score INTEGER,
        winner TEXT, fetched_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
    )""",
    """CREATE TABLE IF NOT EXISTS odds (
        id INTEGER PRIMARY KEY AUTOINCREMENT, game_id TEXT, commence_time TIMESTAMP,
        home_team TEXT, away_team TEXT, home_team_full TEXT, away_team_full TEXT,
        bookmaker TEXT, market_type TEXT, home_price REAL, away_price REAL,
        spread_point REAL, total_point REAL, over_price REAL, under_price REAL,
        fetched_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
    )""",
    """CREATE TABLE IF NOT EXISTS predictions (
        id INTEGER PRIMARY KEY AUTOINCREMENT, game_id TEXT, game_date DATE,
        home_team TEXT, away_team TEXT, home_win_prob REAL, away_win_prob REAL,
        predicted_winner TEXT, model_version TEXT, created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
    )""",
    """CREATE TABLE IF NOT EXISTS ev_opportunities (
        id INTEGER PRIMARY KEY AUTOINCREMENT, game_id TEXT, game_date DATE,
        team TEXT, opponent TEXT, bet_type TEXT, model_prob REAL, market_prob REAL,
        odds REAL, expected_value REAL, bookmaker TEXT, flagged_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
    )""",
    """CREATE TABLE IF NOT EXISTS odds_snapshots (
        id INTEGER PRIMARY KEY AUTOINCREMENT, game_id TEXT,
        snapshot_time TIMESTAMP DEFAULT CURRENT_TIMESTAMP, home_team TEXT, away_team TEXT,
        bookmaker TEXT, market_type TEXT, home_price REAL, away_price REAL,
        home_implied_prob REAL, away_implied_prob REAL, spread_point REAL, total_point REAL,
        UNIQUE(game_id, bookmaker, market_type, snapshot_time)
    )""",
    """CREATE TABLE IF NOT EXISTS player_prop_odds (
        id INTEGER PRIMARY KEY AUTOINCREMENT, game_id TEXT, player_name TEXT, team TEXT,
        prop_type TEXT, line REAL, over_price REAL, under_price REAL, bookmaker TEXT,
        fetched_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
    )""",
    """CREATE TABLE IF NOT EXISTS bet_outcomes (
        id INTEGER PRIMARY KEY AUTOINCREMENT, bet_type TEXT, game_id TEXT,
        game_date DATE, team_or_player TEXT, prediction TEXT, odds REAL, model_prob REAL,
        expected_value REAL, actual_result TEXT, correct BOOLEAN, profit_loss REAL,
        placed_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP, resolved_at TIMESTAMP,
        ev_threshold REAL, prop_type TEXT, line REAL
    )""",
    """CREATE TABLE IF NOT EXISTS calibration_data (
        id INTEGER PRIMARY KEY AUTOINCREMENT, calibration_type TEXT, category TEXT,
        sample_count INTEGER, predicted_prob_avg REAL, actual_win_rate REAL,
        calibration_factor REAL, last_updated TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
        UNIQUE(calibration_type, category)
    )""",
    """CREATE TABLE IF NOT EXISTS model_training_history (
        id INTEGER PRIMARY KEY AUTOINCREMENT, trained_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
        model_type TEXT, training_samples INTEGER, cv_accuracy REAL,
        lookback_days INTEGER, notes TEXT
    )""",
    """CREATE TABLE IF NOT EXISTS user_bets (
        id INTEGER PRIMARY KEY AUTOINCREMENT, bet_type TEXT, game_id TEXT,
        game_date DATE, team_or_player TEXT, prop_type TEXT, line REAL, prediction TEXT, stake REAL,
        odds REAL, model_prob REAL, model_ev REAL, actual_result TEXT, profit_loss REAL,
        closing_odds REAL, closing_implied_prob REAL, clv REAL,
        sport TEXT DEFAULT 'nba',
        placed_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP, resolved_at TIMESTAMP
    )""",
    """CREATE TABLE IF NOT EXISTS player_game_stats (
        id INTEGER PRIMARY KEY AUTOINCREMENT, game_id TEXT, game_date DATE,
        player_name TEXT, player_id TEXT, team TEXT, pts INTEGER, reb INTEGER, ast INTEGER,
        fg3m INTEGER, blk INTEGER, stl INTEGER, tov INTEGER, min TEXT,
        fetched_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP, UNIQUE(game_id, player_id)
    )""",
    """CREATE TABLE IF NOT EXISTS player_season_averages (
        id INTEGER PRIMARY KEY AUTOINCREMENT, player_id INTEGER, player_name TEXT,
        team_abbrev TEXT, season INTEGER, games_played INTEGER, pts REAL, reb REAL,
        ast REAL, fg3m REAL, fg3a REAL, blk REAL, stl REAL, tov REAL, min REAL,
        fgm REAL, fga REAL, ftm REAL, fta REAL, fg_pct REAL, fg3_pct REAL, ft_pct REAL,
        oreb REAL, dreb REAL, fetched_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
        UNIQUE(player_id, season)
    )""",
)

_INDEX_DDLS = (
    "CREATE INDEX IF NOT EXISTS idx_pgs_date ON player_game_stats(game_date)",
    "CREATE INDEX IF NOT EXISTS idx_pgs_player ON player_game_stats(player_name)",
    "CREATE INDEX IF NOT EXISTS idx_gr_date ON game_results(game_date)",
    "CREATE INDEX IF NOT EXISTS idx_bo_resolved ON bet_outcomes(resolved_at)",
    "CREATE INDEX IF NOT EXISTS idx_bo_dedup ON bet_outcomes(bet_type, team_or_player, placed_at)",
    "CREATE INDEX IF NOT EXISTS idx_odds_snap_game ON odds_snapshots(game_id, market_type)",
)


def get_connection():
    """Get SQLite connection, initializing schema & indexes once per database path."""
    os.makedirs(os.path.dirname(DATABASE_PATH), exist_ok=True)
    conn = sqlite3.connect(DATABASE_PATH)
    if DATABASE_PATH not in _INITIALIZED_DBS:
        create_tables(conn)
        _INITIALIZED_DBS.add(DATABASE_PATH)
    return conn


@contextmanager
def _db_session(conn=None):
    """Yield an existing connection or open and guarantee-close a new one."""
    owns = conn is None
    if owns:
        conn = get_connection()
    try:
        yield conn
    finally:
        if owns:
            conn.close()


def create_tables(conn):
    """Create all tables, migrations, pragmas, and indexes if missing."""
    cursor = conn.cursor()
    cursor.execute("PRAGMA journal_mode=WAL")
    cursor.execute("PRAGMA synchronous=NORMAL")
    for ddl in _TABLE_DDLS:
        cursor.execute(ddl)

    # Migrations for older databases missing prop_type / line / game_date on bet_outcomes
    existing_cols = {r[1] for r in cursor.execute("PRAGMA table_info(bet_outcomes)").fetchall()}
    if "prop_type" not in existing_cols:
        cursor.execute("ALTER TABLE bet_outcomes ADD COLUMN prop_type TEXT")
    if "line" not in existing_cols:
        cursor.execute("ALTER TABLE bet_outcomes ADD COLUMN line REAL")
    if "game_date" not in existing_cols:
        cursor.execute("ALTER TABLE bet_outcomes ADD COLUMN game_date DATE")

    # Migrations for CLV tracking on user_bets
    user_bet_cols = {r[1] for r in cursor.execute("PRAGMA table_info(user_bets)").fetchall()}
    for clv_col, clv_type in (
        ("closing_odds", "REAL"),
        ("closing_implied_prob", "REAL"),
        ("clv", "REAL"),
        ("sport", "TEXT DEFAULT 'nba'"),
        ("game_date", "DATE"),
    ):
        if clv_col not in user_bet_cols:
            try:
                cursor.execute(f"ALTER TABLE user_bets ADD COLUMN {clv_col} {clv_type}")
            except sqlite3.OperationalError:
                # Column already exists (e.g. concurrent startup) - safe to ignore.
                pass

    for idx_ddl in _INDEX_DDLS:
        cursor.execute(idx_ddl)
    conn.commit()


def _append_df(table, df, conn=None):
    """Append a DataFrame with fetched_at timestamp to a table."""
    if df is None or df.empty:
        return
    with _db_session(conn) as c:
        out = df.copy()
        out["fetched_at"] = datetime.now()
        out.to_sql(table, c, if_exists="append", index=False)


def _get_latest(table, conn=None):
    """Fetch rows matching the latest fetched_at timestamp from a table."""
    with _db_session(conn) as c:
        return pd.read_sql_query(
            f"SELECT * FROM {table} WHERE fetched_at = (SELECT MAX(fetched_at) FROM {table})",
            c,
        )


def save_team_stats(df, conn=None):
    _append_df("team_stats", df, conn)


def save_player_stats(df, conn=None):
    _append_df("player_stats", df, conn)


def save_odds(df, conn=None):
    _append_df("odds", df, conn)


def save_player_prop_odds(props_df, conn=None):
    _append_df("player_prop_odds", props_df, conn)


def get_latest_team_stats(conn=None):
    return _get_latest("team_stats", conn)


def get_latest_team_stats_deduped(conn=None):
    """Return latest team_stats row per team_abbrev (ordered by fetched_at DESC)."""
    with _db_session(conn) as c:
        df = pd.read_sql_query("SELECT * FROM team_stats ORDER BY fetched_at DESC", c)
    if not df.empty and "team_abbrev" in df.columns:
        df = df.drop_duplicates(subset=["team_abbrev"], keep="first")
    return df


def get_latest_player_stats(conn=None):
    return _get_latest("player_stats", conn)


def get_latest_odds(conn=None):
    return _get_latest("odds", conn)


def get_latest_player_props(conn=None):
    return _get_latest("player_prop_odds", conn)


def save_prediction(prediction_data, conn=None):
    with _db_session(conn) as c:
        c.execute(
            """INSERT INTO predictions
               (game_id, game_date, home_team, away_team, home_win_prob,
                away_win_prob, predicted_winner, model_version)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?)""",
            (
                prediction_data.get("game_id"),
                prediction_data.get("game_date"),
                prediction_data.get("home_team"),
                prediction_data.get("away_team"),
                prediction_data.get("home_win_prob"),
                prediction_data.get("away_win_prob"),
                prediction_data.get("predicted_winner"),
                prediction_data.get("model_version", "v1"),
            ),
        )
        c.commit()


def save_ev_opportunity(ev_data, conn=None):
    with _db_session(conn) as c:
        c.execute(
            """INSERT INTO ev_opportunities
               (game_id, game_date, team, opponent, bet_type, model_prob,
                market_prob, odds, expected_value, bookmaker)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
            (
                ev_data.get("game_id"),
                ev_data.get("game_date"),
                ev_data.get("team"),
                ev_data.get("opponent"),
                ev_data.get("bet_type"),
                ev_data.get("model_prob"),
                ev_data.get("market_prob"),
                ev_data.get("odds"),
                ev_data.get("expected_value"),
                ev_data.get("bookmaker"),
            ),
        )
        c.commit()


def get_ev_opportunities(limit=50, conn=None):
    with _db_session(conn) as c:
        return pd.read_sql_query(
            "SELECT * FROM ev_opportunities ORDER BY flagged_at DESC LIMIT ?",
            c,
            params=(int(limit),),
        )


def clear_old_data(days=7, conn=None):
    with _db_session(conn) as c:
        modifier = f"-{int(days)} days"
        for table in ("team_stats", "player_stats", "odds"):
            c.execute(f"DELETE FROM {table} WHERE fetched_at < datetime('now', ?)", (modifier,))
        c.commit()


# ============================================
# Historical Odds Snapshot Functions
# ============================================

def save_odds_snapshot(odds_df, conn=None):
    """Save current odds as a snapshot for historical line movement tracking."""
    if odds_df is None or odds_df.empty:
        return
    snapshot_time = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    rows = []
    for row in odds_df.to_dict("records"):
        hp, ap = row.get("home_price"), row.get("away_price")
        rows.append((
            row.get("game_id"), snapshot_time, row.get("home_team"), row.get("away_team"),
            row.get("bookmaker"), row.get("market_type"), hp, ap,
            american_to_implied_prob(hp), american_to_implied_prob(ap),
            row.get("spread_point"), row.get("total_point"),
        ))
    with _db_session(conn) as c:
        c.executemany(
            """INSERT OR IGNORE INTO odds_snapshots
               (game_id, snapshot_time, home_team, away_team, bookmaker, market_type,
                home_price, away_price, home_implied_prob, away_implied_prob, spread_point, total_point)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
            rows,
        )
        c.commit()


def get_odds_history(game_id, market_type="h2h", conn=None):
    with _db_session(conn) as c:
        return pd.read_sql_query(
            "SELECT * FROM odds_snapshots WHERE game_id = ? AND market_type = ? ORDER BY snapshot_time ASC",
            c,
            params=(game_id, market_type),
        )


def get_line_movement(game_id, conn=None):
    history = get_odds_history(game_id, "h2h", conn)
    if history.empty or len(history) < 2:
        return None
    first, last = history.iloc[0], history.iloc[-1]
    return {
        "game_id": game_id,
        "home_team": first["home_team"],
        "away_team": first["away_team"],
        "opening_home_odds": first["home_price"],
        "opening_away_odds": first["away_price"],
        "current_home_odds": last["home_price"],
        "current_away_odds": last["away_price"],
        "home_movement": (last["home_price"] - first["home_price"]) if first["home_price"] and last["home_price"] else 0,
        "away_movement": (last["away_price"] - first["away_price"]) if first["away_price"] and last["away_price"] else 0,
        "snapshots": len(history),
        "first_seen": first["snapshot_time"],
        "last_seen": last["snapshot_time"],
    }


# ============================================
# Player Game Stats Functions
# ============================================

def save_player_game_stats(stats_df, conn=None):
    """Batch-save player box score stats (skipping DNP rows and duplicates)."""
    if stats_df is None or stats_df.empty:
        return 0
    now = datetime.now()
    rows = []
    for row in stats_df.to_dict("records"):
        if not is_valid_minutes(row.get("min")):
            continue
        rows.append((
            row.get("game_id"), row.get("game_date"), row.get("player_name"),
            row.get("player_id"), row.get("team"),
            row.get("pts", 0), row.get("reb", 0), row.get("ast", 0),
            row.get("fg3m", 0), row.get("blk", 0), row.get("stl", 0),
            row.get("tov", row.get("turnover", 0)), row.get("min", "0"), now,
        ))
    if not rows:
        return 0
    with _db_session(conn) as c:
        before = c.total_changes
        c.executemany(
            """INSERT OR IGNORE INTO player_game_stats
               (game_id, game_date, player_name, player_id, team,
                pts, reb, ast, fg3m, blk, stl, tov, min, fetched_at)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
            rows,
        )
        c.commit()
        return c.total_changes - before


def get_player_stat_for_game(player_name, game_date, stat_type, conn=None):
    if stat_type not in _ALLOWED_STAT_COLS:
        raise ValueError(f"Unsupported stat column: {stat_type}")
    if hasattr(game_date, "strftime"):
        game_date = game_date.strftime("%Y-%m-%d")
    with _db_session(conn) as c:
        row = c.execute(
            f"SELECT {stat_type} FROM player_game_stats WHERE player_name LIKE ? AND game_date >= date(?) ORDER BY game_date ASC LIMIT 1",
            (f"%{player_name}%", game_date),
        ).fetchone()
    return row[0] if row else None


def get_player_stats_for_date(game_date, conn=None):
    if hasattr(game_date, "strftime"):
        game_date = game_date.strftime("%Y-%m-%d")
    with _db_session(conn) as c:
        return pd.read_sql_query(
            "SELECT * FROM player_game_stats WHERE game_date = ? ORDER BY player_name",
            c,
            params=(game_date,),
        )


# ============================================
# Bet Outcome Tracking Functions
# ============================================

def save_bet_outcome(bet_data, conn=None):
    """Save a +EV bet for tracking, skipping duplicates placed within 24h."""
    bet_type = bet_data.get("bet_type")
    with _db_session(conn) as c:
        if bet_type == "player_prop":
            dup = c.execute(
                """SELECT id FROM bet_outcomes
                   WHERE bet_type = ? AND team_or_player = ? AND prediction = ?
                     AND prop_type = ? AND ABS(COALESCE(line, 0) - ?) < 0.5
                     AND ABS(odds - ?) < 10 AND placed_at > datetime('now', '-1 day')
                     AND actual_result IS NULL""",
                (
                    bet_type, bet_data.get("team_or_player"), bet_data.get("prediction"),
                    bet_data.get("prop_type"), bet_data.get("line", 0), bet_data.get("odds", 0),
                ),
            ).fetchone()
        else:
            dup = c.execute(
                """SELECT id FROM bet_outcomes
                   WHERE bet_type = ? AND team_or_player = ? AND prediction = ?
                     AND ABS(odds - ?) < 10 AND placed_at > datetime('now', '-1 day')
                     AND actual_result IS NULL""",
                (bet_type, bet_data.get("team_or_player"), bet_data.get("prediction"), bet_data.get("odds", 0)),
            ).fetchone()
        if dup is not None:
            return
        c.execute(
            """INSERT INTO bet_outcomes
               (bet_type, game_id, game_date, team_or_player, prediction, odds, model_prob,
                expected_value, ev_threshold, prop_type, line, placed_at)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
            (
                bet_type, bet_data.get("game_id"), bet_data.get("game_date"),
                bet_data.get("team_or_player"),
                bet_data.get("prediction"), bet_data.get("odds"), bet_data.get("model_prob"),
                bet_data.get("expected_value"), bet_data.get("ev_threshold", 0.10),
                bet_data.get("prop_type"), bet_data.get("line"), datetime.now(),
            ),
        )
        c.commit()


def get_pending_bets(conn=None):
    with _db_session(conn) as c:
        return pd.read_sql_query(
            "SELECT * FROM bet_outcomes WHERE resolved_at IS NULL ORDER BY placed_at DESC", c
        )


def get_pending_bets_for_display(conn=None):
    with _db_session(conn) as c:
        df = pd.read_sql_query(
            """SELECT bet_type, team_or_player, prediction, odds,
                      model_prob, expected_value, placed_at, game_id
               FROM bet_outcomes WHERE resolved_at IS NULL ORDER BY placed_at DESC""",
            c,
        )
    return [] if df.empty else df.to_dict("records")


def resolve_bet(bet_id, result, profit_loss, conn=None):
    with _db_session(conn) as c:
        c.execute(
            "UPDATE bet_outcomes SET actual_result = ?, correct = ?, profit_loss = ?, resolved_at = ? WHERE id = ?",
            (result, result == "win", profit_loss, datetime.now(), bet_id),
        )
        c.commit()


def get_performance_metrics(ev_threshold=0.10, conn=None):
    with _db_session(conn) as c:
        df = pd.read_sql_query(
            "SELECT * FROM bet_outcomes WHERE resolved_at IS NOT NULL AND expected_value >= ?",
            c,
            params=(ev_threshold,),
        )
    if df.empty:
        return {
            "total_bets": 0, "wins": 0, "losses": 0, "pushes": 0,
            "win_rate": 0, "roi": 0, "total_profit": 0, "avg_odds": 0,
        }
    wins = int((df["actual_result"] == "win").sum())
    losses = int((df["actual_result"] == "loss").sum())
    pushes = int((df["actual_result"] == "push").sum())
    total = wins + losses
    total_profit = df["profit_loss"].sum()
    total_wagered = int((df["actual_result"] != "push").sum())
    return {
        "total_bets": len(df),
        "wins": wins,
        "losses": losses,
        "pushes": pushes,
        "win_rate": wins / total if total > 0 else 0,
        "roi": (total_profit / total_wagered * 100) if total_wagered > 0 else 0,
        "total_profit": total_profit,
        "avg_odds": df["odds"].mean(),
        "avg_ev": df["expected_value"].mean(),
    }


def get_recent_results(limit=20, conn=None):
    with _db_session(conn) as c:
        return pd.read_sql_query(
            "SELECT * FROM bet_outcomes WHERE resolved_at IS NOT NULL ORDER BY resolved_at DESC LIMIT ?",
            c,
            params=(int(limit),),
        )


def get_performance_by_ev_range(conn=None):
    query = """
        SELECT
            CASE
                WHEN expected_value >= 0.50 THEN '$0.50+'
                WHEN expected_value >= 0.20 THEN '$0.20-$0.50'
                WHEN expected_value >= 0.10 THEN '$0.10-$0.20'
                ELSE 'Under $0.10'
            END as ev_range,
            COUNT(*) as total_bets,
            SUM(CASE WHEN actual_result = 'win' THEN 1 ELSE 0 END) as wins,
            SUM(CASE WHEN actual_result = 'loss' THEN 1 ELSE 0 END) as losses,
            SUM(profit_loss) as total_profit,
            AVG(profit_loss) as avg_profit
        FROM bet_outcomes
        WHERE resolved_at IS NOT NULL
        GROUP BY ev_range
        ORDER BY MIN(expected_value) DESC
    """
    with _db_session(conn) as c:
        df = pd.read_sql_query(query, c)
    if not df.empty:
        denom = df["wins"] + df["losses"]
        df["win_rate"] = df["wins"] / denom
        df["roi"] = (df["total_profit"] / denom) * 100
    return df


def get_bet_history_for_chart(bet_type=None, conn=None):
    with _db_session(conn) as c:
        if bet_type:
            return pd.read_sql_query(
                "SELECT resolved_at, profit_loss, bet_type FROM bet_outcomes WHERE resolved_at IS NOT NULL AND bet_type = ? ORDER BY resolved_at ASC",
                c,
                params=(bet_type,),
            )
        return pd.read_sql_query(
            "SELECT resolved_at, profit_loss, bet_type FROM bet_outcomes WHERE resolved_at IS NOT NULL ORDER BY resolved_at ASC",
            c,
        )


def get_resolved_bets_for_calibration(conn=None):
    with _db_session(conn) as c:
        return pd.read_sql_query(
            """SELECT model_prob, correct, bet_type, team_or_player, actual_result, resolved_at
               FROM bet_outcomes
               WHERE resolved_at IS NOT NULL AND actual_result IN ('win', 'loss')
               ORDER BY resolved_at ASC""",
            c,
        )


def save_calibration_factor(
    calibration_type, category, sample_count,
    predicted_prob_avg, actual_win_rate, calibration_factor, conn=None
):
    with _db_session(conn) as c:
        c.execute(
            """INSERT OR REPLACE INTO calibration_data
               (calibration_type, category, sample_count, predicted_prob_avg,
                actual_win_rate, calibration_factor, last_updated)
               VALUES (?, ?, ?, ?, ?, ?, ?)""",
            (
                calibration_type, category, sample_count,
                predicted_prob_avg, actual_win_rate, calibration_factor, datetime.now(),
            ),
        )
        c.commit()


def get_calibration_factors(conn=None):
    with _db_session(conn) as c:
        return pd.read_sql_query(
            """SELECT calibration_type, category, sample_count,
                      predicted_prob_avg, actual_win_rate, calibration_factor, last_updated
               FROM calibration_data ORDER BY calibration_type, category""",
            c,
        )


def get_resolved_bet_count(conn=None):
    with _db_session(conn) as c:
        return c.execute("SELECT COUNT(*) FROM bet_outcomes WHERE resolved_at IS NOT NULL").fetchone()[0]


def save_model_training_record(model_type, training_samples, cv_accuracy, lookback_days, notes=None, conn=None):
    with _db_session(conn) as c:
        c.execute(
            """INSERT INTO model_training_history
               (model_type, training_samples, cv_accuracy, lookback_days, notes)
               VALUES (?, ?, ?, ?, ?)""",
            (model_type, training_samples, cv_accuracy, lookback_days, notes),
        )
        c.commit()


def get_last_training_date(conn=None):
    with _db_session(conn) as c:
        row = c.execute(
            "SELECT trained_at FROM model_training_history ORDER BY trained_at DESC LIMIT 1"
        ).fetchone()
    return datetime.fromisoformat(row[0]) if row else None


def get_completed_games_since(since_date, conn=None):
    with _db_session(conn) as c:
        return c.execute(
            "SELECT COUNT(*) FROM game_results WHERE fetched_at >= ?", (since_date,)
        ).fetchone()[0]


def save_game_result(game_data, conn=None):
    game_id = game_data.get("game_id")
    game_date = game_data.get("game_date")
    date_prefix = str(game_date)[:10] if game_date else None
    home_team = game_data.get("home_team")
    away_team = game_data.get("away_team")
    home_score = game_data.get("home_score")
    away_score = game_data.get("away_score")
    winner = game_data.get("winner")
    now = datetime.now()

    with _db_session(conn) as c:
        existing = None
        if date_prefix and home_team and away_team:
            existing = c.execute(
                """SELECT rowid FROM game_results
                   WHERE substr(game_date, 1, 10) = ? AND home_team = ? AND away_team = ?
                   LIMIT 1""",
                (date_prefix, home_team, away_team),
            ).fetchone()
        if existing is None and game_id is not None:
            existing = c.execute(
                "SELECT rowid FROM game_results WHERE game_id = ? LIMIT 1",
                (game_id,),
            ).fetchone()

        if existing is not None:
            c.execute(
                """UPDATE game_results
                   SET home_score = COALESCE(?, home_score),
                       away_score = COALESCE(?, away_score),
                       winner = COALESCE(?, winner),
                       fetched_at = ?
                   WHERE rowid = ?""",
                (home_score, away_score, winner, now, existing[0]),
            )
        else:
            c.execute(
                """INSERT INTO game_results
                   (game_id, game_date, home_team, away_team, home_score, away_score, winner, fetched_at)
                   VALUES (?, ?, ?, ?, ?, ?, ?, ?)""",
                (game_id, game_date, home_team, away_team, home_score, away_score, winner, now),
            )
        c.commit()


def get_game_result(game_id, conn=None):
    with _db_session(conn) as c:
        cur = c.execute("SELECT * FROM game_results WHERE game_id = ? LIMIT 1", (game_id,))
        row = cur.fetchone()
        if not row:
            return None
        return dict(zip([d[0] for d in cur.description], row))


# ============================================
# User Bet Functions
# ============================================

def _query_sport(sport):
    """Lowercased sport filter, or None when the caller wants every sport.

    Whitespace is stripped. Non-strings are coerced. ``''`` and ``'all'`` mean
    no filter. An empty/whitespace value is not itself a sport key.
    """
    if sport is None:
        return None
    key = str(sport).strip().lower()
    if key in ("", "all"):
        return None
    return key


def save_user_bet(bet_data, conn=None):
    sport = str(bet_data.get("sport") or "nba").strip().lower() or "nba"
    with _db_session(conn) as c:
        c.execute(
            """INSERT INTO user_bets
               (bet_type, game_id, game_date, team_or_player, prop_type, line, prediction,
                stake, odds, model_prob, model_ev, sport, placed_at)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
            (
                bet_data.get("bet_type"), bet_data.get("game_id"),
                bet_data.get("game_date"),
                bet_data.get("team_or_player"), bet_data.get("prop_type"),
                bet_data.get("line"), bet_data.get("prediction"),
                bet_data.get("stake"), bet_data.get("odds"),
                bet_data.get("model_prob"), bet_data.get("model_ev"),
                sport, datetime.now(),
            ),
        )
        c.commit()


def get_user_bets(resolved=None, conn=None, sport=None):
    sport_filter = ""
    params = []
    sport_key = _query_sport(sport)
    if sport_key:
        sport_filter = " AND LOWER(COALESCE(sport, 'nba')) = ?"
        params.append(sport_key)
    if resolved is None:
        query = f"SELECT * FROM user_bets WHERE 1=1{sport_filter} ORDER BY placed_at DESC"
    elif resolved:
        query = f"SELECT * FROM user_bets WHERE resolved_at IS NOT NULL{sport_filter} ORDER BY resolved_at DESC"
    else:
        query = f"SELECT * FROM user_bets WHERE resolved_at IS NULL{sport_filter} ORDER BY placed_at DESC"
    with _db_session(conn) as c:
        return pd.read_sql_query(query, c, params=params)


def get_user_performance(conn=None, sport=None):
    sport_filter = ""
    params = []
    sport_key = _query_sport(sport)
    if sport_key:
        sport_filter = " AND LOWER(COALESCE(sport, 'nba')) = ?"
        params.append(sport_key)
    with _db_session(conn) as c:
        row = c.execute(
            f"""SELECT COUNT(*),
                      SUM(CASE WHEN actual_result = 'win' THEN 1 ELSE 0 END),
                      SUM(CASE WHEN actual_result = 'loss' THEN 1 ELSE 0 END),
                      SUM(stake), SUM(profit_loss)
               FROM user_bets WHERE resolved_at IS NOT NULL{sport_filter}""",
            params,
        ).fetchone()
        pending_row = c.execute(
            f"SELECT COUNT(*), SUM(stake) FROM user_bets WHERE resolved_at IS NULL{sport_filter}",
            params,
        ).fetchone()

    total_bets, wins, losses = row[0] or 0, row[1] or 0, row[2] or 0
    total_staked, total_profit = row[3] or 0, row[4] or 0
    return {
        "total_bets": total_bets,
        "wins": wins,
        "losses": losses,
        "win_rate": (wins / total_bets * 100) if total_bets > 0 else 0,
        "total_staked": total_staked,
        "total_profit": total_profit,
        "roi": (total_profit / total_staked * 100) if total_staked > 0 else 0,
        "pending_count": pending_row[0] or 0,
        "pending_stake": pending_row[1] or 0,
    }


def resolve_user_bet(bet_id, result, profit_loss, conn=None):
    with _db_session(conn) as c:
        c.execute(
            "UPDATE user_bets SET actual_result = ?, profit_loss = ?, resolved_at = ? WHERE id = ?",
            (result, profit_loss, datetime.now(), bet_id),
        )
        c.commit()


def get_user_bets_for_chart(conn=None, sport=None):
    sport_filter = ""
    params = []
    sport_key = _query_sport(sport)
    if sport_key:
        sport_filter = " AND LOWER(COALESCE(sport, 'nba')) = ?"
        params.append(sport_key)
    with _db_session(conn) as c:
        return pd.read_sql_query(
            f"SELECT resolved_at, profit_loss, stake FROM user_bets WHERE resolved_at IS NOT NULL{sport_filter} ORDER BY resolved_at ASC",
            c,
            params=params,
        )


# ============================================
# Player Season Averages Functions
# ============================================

def save_player_season_average(player_data, conn=None):
    with _db_session(conn) as c:
        c.execute(
            """INSERT OR REPLACE INTO player_season_averages
               (player_id, player_name, team_abbrev, season, games_played,
                pts, reb, ast, fg3m, fg3a, blk, stl, tov, min,
                fgm, fga, ftm, fta, fg_pct, fg3_pct, ft_pct, oreb, dreb, fetched_at)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
            (
                player_data.get("player_id"), player_data.get("player_name"),
                player_data.get("team_abbrev"), player_data.get("season", NBA_CURRENT_SEASON_YEAR),
                player_data.get("games_played"), player_data.get("pts"),
                player_data.get("reb"), player_data.get("ast"),
                player_data.get("fg3m"), player_data.get("fg3a"),
                player_data.get("blk"), player_data.get("stl"),
                player_data.get("tov") or player_data.get("turnover"),
                player_data.get("min"), player_data.get("fgm"), player_data.get("fga"),
                player_data.get("ftm"), player_data.get("fta"),
                player_data.get("fg_pct"), player_data.get("fg3_pct"),
                player_data.get("ft_pct"), player_data.get("oreb"),
                player_data.get("dreb"), datetime.now(),
            ),
        )
        c.commit()


def get_player_season_average(player_name, season=NBA_CURRENT_SEASON_YEAR, conn=None):
    with _db_session(conn) as c:
        cur = c.execute(
            """SELECT * FROM player_season_averages
               WHERE player_name LIKE ? AND season = ? ORDER BY fetched_at DESC LIMIT 1""",
            (f"%{player_name}%", season),
        )
        row = cur.fetchone()
        if not row:
            return None
        return dict(zip([d[0] for d in cur.description], row))


def get_cached_season_averages(season=NBA_CURRENT_SEASON_YEAR, max_age_hours=24, conn=None):
    with _db_session(conn) as c:
        return pd.read_sql_query(
            "SELECT * FROM player_season_averages WHERE season = ? AND fetched_at > datetime('now', ?)",
            c,
            params=(season, f"-{int(max_age_hours)} hours"),
        )


def get_stale_player_ids(season=NBA_CURRENT_SEASON_YEAR, max_age_hours=24, conn=None):
    with _db_session(conn) as c:
        rows = c.execute(
            "SELECT player_id, player_name FROM player_season_averages WHERE season = ? AND fetched_at <= datetime('now', ?)",
            (season, f"-{int(max_age_hours)} hours"),
        ).fetchall()
    return [(r[0], r[1]) for r in rows]


def get_recent_active_players_from_db(days=7, conn=None):
    cutoff = (datetime.now() - timedelta(days=days)).strftime("%Y-%m-%d")
    with _db_session(conn) as c:
        df = pd.read_sql_query(
            """SELECT DISTINCT player_id, player_name, team
               FROM player_game_stats
               WHERE game_date >= ? AND min IS NOT NULL AND min != '00:00' AND min != '0'""",
            c,
            params=(cutoff,),
        )
    if df.empty:
        return []
    return df.rename(columns={"team": "team_abbrev"}).to_dict("records")


if __name__ == "__main__":
    conn = get_connection()
    print(f"Database ready at: {DATABASE_PATH}")
    conn.close()
