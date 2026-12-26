"""
Outcome tracking module for NBA betting model.
Resolves pending model/user bets.
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import PROP_TO_STAT
from model.database import (
    get_connection,
    get_game_result,
    get_pending_bets,
    get_user_bets,
    resolve_bet,
    resolve_user_bet,
    save_game_result,
)
from model.utils import calculate_bet_profit, normalize_player_name


def _clean_text(value):
    if value is None or (isinstance(value, float) and value != value):
        return None
    text = str(value).strip()
    return text or None


def _find_team_game_result(conn, team, placed_at, game_id=None, check_game_id_first=True, game_date=None):
    """Look up the completed game for team matching its game_id or game_date.

    Falls back to the first completed game on or after placed_at only for older
    rows saved without a game_date (and without an unfinished ESPN game_id).
    """
    gid = _clean_text(game_id)
    gdate = _clean_text(game_date)
    if gdate:
        gdate = gdate[:10]

    if check_game_id_first and gid:
        res = get_game_result(gid, conn)
        if res is not None:
            return res if res.get("winner") is not None else None
        if not gdate and gid.startswith("espn_"):
            return None

    if gdate:
        cur = conn.execute(
            """SELECT * FROM game_results
               WHERE (home_team = ? OR away_team = ?) AND winner IS NOT NULL
                 AND DATE(game_date) = DATE(?)
               ORDER BY game_date ASC LIMIT 1""",
            (team, team, gdate),
        )
        row = cur.fetchone()
        return dict(zip([d[0] for d in cur.description], row)) if row else None

    cur = conn.execute(
        """SELECT * FROM game_results
           WHERE (home_team = ? OR away_team = ?) AND winner IS NOT NULL
             AND DATE(game_date) >= DATE(?)
           ORDER BY game_date ASC LIMIT 1""",
        (team, team, placed_at or ""),
    )
    row = cur.fetchone()
    return dict(zip([d[0] for d in cur.description], row)) if row else None


def _load_player_stats_index(conn, pending_df):
    """Pre-load player_game_stats once from the earliest pending player_prop date."""
    prop_bets = pending_df[pending_df["bet_type"] == "player_prop"]
    if prop_bets.empty:
        return []
    min_placed = str(prop_bets["placed_at"].dropna().min() or "")[:10]
    cur = conn.execute(
        "SELECT * FROM player_game_stats WHERE game_date >= date(?) ORDER BY game_date ASC",
        (min_placed,),
    )
    cols = [d[0] for d in cur.description]
    rows = []
    for raw in cur.fetchall():
        d = dict(zip(cols, raw))
        rows.append((str(d.get("game_date") or "")[:10], normalize_player_name(d.get("player_name", "")), d))
    return rows


def _evaluate_bet(bet, conn, player_stats_index, is_user=False):
    """
    Evaluate a single pending bet.
    Returns: True (win), False (loss), 'push', or None (still pending / unresolved).
    """
    sport = bet.get("sport")
    if sport is not None and not (isinstance(sport, float) and sport != sport):
        if str(sport).strip().lower() not in ("", "nba"):
            return None
    bet_type = bet["bet_type"]
    team_or_player = bet["team_or_player"]
    prediction = bet.get("prediction", "win")
    placed_at = str(bet.get("placed_at") or "")
    placed_date = placed_at[:10]

    if bet_type == "moneyline":
        result = _find_team_game_result(
            conn, team_or_player, placed_at,
            game_id=bet.get("game_id"), check_game_id_first=True, game_date=bet.get("game_date"),
        )
        if result is None:
            return None
        winner = result.get("winner")
        if not winner:
            hs, as_ = result.get("home_score", 0), result.get("away_score", 0)
            winner = result.get("home_team") if hs > as_ else (result.get("away_team") if as_ > hs else None)
            if winner is None:
                return "push" if is_user else False
        return team_or_player == winner

    if bet_type == "spread":
        result = _find_team_game_result(
            conn, team_or_player, placed_at,
            game_id=bet.get("game_id"), check_game_id_first=True, game_date=bet.get("game_date"),
        )
        if result is None:
            return None
        hs, as_ = result.get("home_score", 0) or 0, result.get("away_score", 0) or 0
        margin = (hs - as_) if team_or_player == result.get("home_team") else (as_ - hs)
        cover_margin = margin + (bet.get("line") or 0)
        return True if cover_margin > 0 else (False if cover_margin < 0 else "push")

    if bet_type == "player_prop":
        stat_col = PROP_TO_STAT.get(bet.get("prop_type", "Points"), "pts")
        line = bet.get("line") or 0
        norm = normalize_player_name(team_or_player)
        if not norm:
            return None
        # Use the bet's own game when it is known. Rows saved without an ESPN id
        # or a date fall back to the player's first box score since placement.
        gid = _clean_text(bet.get("game_id")) or ""
        gdate = (_clean_text(bet.get("game_date")) or "")[:10]
        own_game = bool(gdate) or gid.startswith("espn_")
        matches = [
            (row_date, row) for row_date, db_norm, row in player_stats_index
            if db_norm == norm and (
                (str(row.get("game_id")) == gid or row_date == gdate) if own_game else row_date >= placed_date
            )
        ]
        # Two same-named players on that date can't be told apart: leave it pending.
        if not matches or len({r.get("team") for d, r in matches if d == matches[0][0]}) > 1:
            return None
        stat_row = matches[0][1]
        actual = stat_row.get(stat_col, 0) or 0
        if prediction in ("over", "under") and actual == line:
            return "push"
        if prediction == "over":
            return actual > line
        if prediction == "under":
            return actual < line
        return None if is_user else False

    return None


def _ledger_bet_ids():
    """Ledger bet ids, or None if the ledger can't be read (caller then skips user bets)."""
    try:
        from model.daily_bet_tracker import load_ledger
        return {str(b.get("bet_id")) for b in load_ledger().get("bets") or [] if b.get("bet_id")}
    except Exception:
        return None


def _resolve_pending_table(is_user=False):
    """Unified resolver for bet_outcomes (is_user=False) and user_bets (is_user=True)."""
    conn = get_connection()
    try:
        pending = get_user_bets(resolved=False, conn=conn, sport="nba") if is_user else get_pending_bets(conn)
    except Exception:
        conn.close()
        return {"resolved": 0, "wins": 0, "losses": 0}

    if pending.empty:
        conn.close()
        return {"resolved": 0, "wins": 0, "losses": 0}

    if is_user:
        # Rows mirrored from data/bet_tracker.json (game_id == ledger bet_id) are graded
        # by daily_card.settle_pending_bets. This legacy resolver misreads their
        # "ATL ML" / "Player Under X Stat" labels, so leave them alone.
        ledger_ids = _ledger_bet_ids()
        if ledger_ids is None:
            # Can't tell which rows belong to the ledger; grading them here could mis-settle them.
            conn.close()
            return {"resolved": 0, "wins": 0, "losses": 0}
        if ledger_ids:
            pending = pending[~pending["game_id"].astype(str).isin(ledger_ids)]
        if pending.empty:
            conn.close()
            return {"resolved": 0, "wins": 0, "losses": 0}

    resolver = resolve_user_bet if is_user else resolve_bet
    player_stats_index = _load_player_stats_index(conn, pending)
    resolved_count = win_count = loss_count = 0

    for bet in pending.to_dict("records"):
        outcome = _evaluate_bet(bet, conn, player_stats_index, is_user=is_user)
        if outcome is None:
            continue
        if outcome == "push":
            resolver(bet["id"], "push", 0.0, conn)
            resolved_count += 1
            continue

        stake = float(bet["stake"]) if is_user else 1.0
        profit = calculate_bet_profit(bet["odds"], won=bool(outcome), stake=stake)
        resolver(bet["id"], "win" if outcome else "loss", profit, conn)
        resolved_count += 1
        if outcome:
            win_count += 1
        else:
            loss_count += 1

    conn.close()

    if not is_user and resolved_count > 0:
        try:
            from model.calibration import update_calibration_if_needed
            update_calibration_if_needed(newly_resolved=resolved_count)
        except Exception:
            pass

    return {"resolved": resolved_count, "wins": win_count, "losses": loss_count}


def resolve_pending_bets():
    """Resolve pending model-tracked bets against completed games & player box scores."""
    return _resolve_pending_table(is_user=False)


def resolve_user_pending_bets():
    """Resolve pending user-placed bets against completed games & player box scores."""
    return _resolve_pending_table(is_user=True)


def sync_game_results_from_api(games_df):
    if games_df.empty:
        return
    conn = get_connection()
    try:
        for game in games_df.to_dict("records"):
            hs, as_ = game.get("home_score"), game.get("away_score")
            data = {
                "game_id": game.get("game_id"),
                "game_date": game.get("game_date"),
                "home_team": game.get("home_team"),
                "away_team": game.get("away_team"),
                "home_score": hs,
                "away_score": as_,
                "status": game.get("status", "Final"),
            }
            if hs and as_:
                data["winner"] = data["home_team"] if hs > as_ else data["away_team"]
            save_game_result(data, conn)
    finally:
        conn.close()
