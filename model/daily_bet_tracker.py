"""
Daily Bet & Profitability Tracker for the NBA Betting Model.
Logs daily singles + 3-leg parlay into both SQLite (`user_bets`) and a structured
JSON ledger (`data/bet_tracker.json`), grades completed games, and reports overall P&L & ROI.

`data/bet_performance_log.json` is the dated record of real bets. The daily job
writes one entry per slate after settlement so model performance is the money
actually staked, not the model's own probabilities.
"""
from contextlib import contextmanager
from datetime import datetime, timedelta, timezone
import fcntl
import json
import os
import sys
import tempfile

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from model.database import get_connection

DATA_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data")
TRACKER_PATH = os.path.join(DATA_DIR, "bet_tracker.json")
PERFORMANCE_LOG_PATH = os.path.join(DATA_DIR, "bet_performance_log.json")

_BET_LOG_FIELDS = (
    "bet_id", "selection", "bet_type", "matchup", "odds", "stake",
    "status", "actual_result", "profit_loss", "model_prob", "model_ev",
    "sport",
)


def american_to_decimal(odds):
    odds = float(odds)
    if odds > 0:
        return 1.0 + (odds / 100.0)
    return 1.0 + (100.0 / abs(odds))


def decimal_to_american(dec):
    dec = float(dec)
    if dec >= 2.0:
        return round((dec - 1.0) * 100.0)
    return round(-100.0 / (dec - 1.0))


def normalize_sport(sport):
    """Return 'nba' or 'nfl' (default 'nba' for legacy/missing values)."""
    s = str(sport or "nba").strip().lower()
    return "nfl" if s == "nfl" else "nba"


def filter_bets_by_sport(bets, sport=None):
    """Filter bets by sport. Returns all bets if sport is None, '', or 'all'.

    Whitespace is stripped and non-strings (such as ``5``) are coerced before
    the comparison, so a padded ``' nfl '`` or ``' all '`` still means what it says.
    """
    if sport is None:
        return bets
    key = str(sport).strip().lower()
    if key in ("", "all"):
        return bets
    target = normalize_sport(key)
    return [b for b in bets if normalize_sport(b.get("sport")) == target]


def calc_profit(stake, odds, result):
    """Return net profit/loss for result in ('WIN', 'LOSS', 'PUSH')."""
    if result == "WIN":
        return round(float(stake) * (american_to_decimal(odds) - 1.0), 2)
    if result == "LOSS":
        return round(-float(stake), 2)
    return 0.0


@contextmanager
def ledger_lock(path=None):
    """Hold an exclusive advisory lock for a read-modify-write of a ledger.

    Locks the sidecar ``<path>.lock`` (never the ledger itself, which is
    replaced atomically). Every writer of the shared ledger, NBA or NFL,
    must hold this lock across its read and write. Not reentrant: do not
    nest it for the same path, or the second acquire deadlocks.
    """
    path = os.path.abspath(path or TRACKER_PATH)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(f"{path}.lock", "a") as handle:
        fcntl.flock(handle.fileno(), fcntl.LOCK_EX)
        try:
            yield
        finally:
            fcntl.flock(handle.fileno(), fcntl.LOCK_UN)


def load_ledger():
    if os.path.exists(TRACKER_PATH):
        with open(TRACKER_PATH, "r") as f:
            return json.load(f)
    return {"created_at": datetime.now().isoformat(), "bets": []}


def save_ledger(ledger):
    """Write the ledger atomically (temp file in the same dir + os.replace).

    Callers doing a read-modify-write must hold ``ledger_lock`` across the
    load and this save; the atomic replace only prevents torn files, it
    does not by itself stop lost updates.
    """
    directory = os.path.dirname(TRACKER_PATH) or "."
    os.makedirs(directory, exist_ok=True)
    ledger["updated_at"] = datetime.now().isoformat()
    fd, tmp = tempfile.mkstemp(prefix=".bet_tracker.", suffix=".tmp", dir=directory)
    try:
        with os.fdopen(fd, "w") as f:
            json.dump(ledger, f, indent=2)
        # mkstemp creates 0600; preserve the existing ledger's mode (or
        # default to 0644 for a new ledger) instead of silently tightening it.
        try:
            mode = os.stat(TRACKER_PATH).st_mode & 0o7777 if os.path.exists(TRACKER_PATH) else 0o644
        except OSError:
            mode = 0o644
        os.chmod(tmp, mode)
        os.replace(tmp, TRACKER_PATH)
    except BaseException:
        try:
            os.unlink(tmp)
        except OSError:
            pass
        raise


def _ensure_user_bet_row(conn, bet_entry):
    """Insert a `user_bets` mirror row for `bet_entry` if not already present.

    Idempotent on `(game_id, sport)`. Returns True if a row was inserted.
    """
    bet_id = bet_entry.get("bet_id")
    sport = normalize_sport(bet_entry.get("sport"))
    if bet_id is not None:
        existing = conn.execute(
            "SELECT 1 FROM user_bets WHERE game_id = ? AND LOWER(COALESCE(sport, 'nba')) = ? LIMIT 1",
            (bet_id, sport),
        ).fetchone()
        if existing is not None:
            return False

    status = bet_entry.get("status")
    actual_result = status.lower() if status in ("WIN", "LOSS", "PUSH") else None
    profit_loss = bet_entry.get("profit_loss") if actual_result is not None else None
    resolved_at = None
    if actual_result is not None:
        resolved_at = bet_entry.get("settled_at") or bet_entry.get("resolved_at") or datetime.now().isoformat()
    conn.execute(
        """INSERT INTO user_bets
           (bet_type, game_id, team_or_player, prop_type, line, prediction,
            stake, odds, model_prob, model_ev, sport, actual_result, profit_loss, placed_at, resolved_at)
           VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
        (
            bet_entry.get("bet_type"), bet_id, bet_entry.get("selection"),
            bet_entry.get("matchup"), bet_entry.get("line"), bet_entry.get("pick_type"),
            bet_entry.get("stake"), bet_entry.get("odds"), bet_entry.get("model_prob"),
            bet_entry.get("model_ev"), sport, actual_result, profit_loss,
            bet_entry.get("placed_at"), resolved_at,
        ),
    )
    return True


def log_bet(bet_entry, sync_sqlite=True):
    # Normalize and default sport
    sport = normalize_sport(bet_entry.get("sport"))
    bet_entry = dict(bet_entry)
    bet_entry["sport"] = sport

    with ledger_lock(TRACKER_PATH):
        ledger = load_ledger()
        if not isinstance(ledger, dict):
            # Refuse to clobber a malformed (e.g. list-typed) ledger file.
            raise ValueError(
                "Invalid tracker format: ledger must be a JSON object; "
                "refusing to overwrite malformed ledger")
        bets = ledger.get("bets")
        if bets is None:
            bets = []
            ledger["bets"] = bets
        elif not isinstance(bets, list):
            raise ValueError(
                "Invalid tracker format: bets must be a list; "
                "refusing to overwrite malformed ledger")
        # Deduplicate by bet_id (non-dict entries are skipped and preserved).
        existing = next(
            (b for b in bets if isinstance(b, dict) and b.get("bet_id") == bet_entry.get("bet_id")),
            None,
        )
        if existing is None:
            bets.append(bet_entry)
        if not sync_sqlite:
            if existing is None:
                save_ledger(ledger)
            return existing is None

        # Keep the insert invisible to the standalone resolver until the ledger
        # owns this id. On a crash, retry from the original ledger terms.
        conn = get_connection()
        try:
            inserted = _ensure_user_bet_row(conn, existing if existing is not None else bet_entry)
            if existing is None:
                save_ledger(ledger)
            if inserted:
                conn.commit()
            return existing is None or inserted
        finally:
            conn.close()


def record_closing_odds(bet_id, closing_odds, sync_sqlite=True):
    """Record closing American odds and Closing Line Value (CLV) for a logged bet.

    Updates both the JSON ledger and the matching `user_bets` row(s) in SQLite
    (`user_bets.game_id` stores the ledger's bet_id). Returns True if the bet was found.
    """
    with ledger_lock(TRACKER_PATH):
        ledger = load_ledger()
        # A non-dict ledger / non-list bets reads as empty: not found, no
        # raise, and the malformed file is left untouched. Non-dict entries
        # are skipped here and preserved unchanged on write below.
        if not isinstance(ledger, dict):
            return False
        bets = ledger.get("bets")
        if not isinstance(bets, list):
            return False
        bet = next(
            (b for b in bets if isinstance(b, dict) and b.get("bet_id") == bet_id),
            None,
        )
        if bet is None:
            return False

        try:
            bet_dec = float(bet.get("decimal_odds") or american_to_decimal(bet["odds"]))
        except (KeyError, TypeError, ValueError):
            # Junk ledger entry with no usable price: skip gracefully,
            # leaving the ledger untouched.
            return False
        close_dec = american_to_decimal(closing_odds)
        closing_implied_prob = round(1.0 / close_dec, 4)
        # Positive CLV means we got a better price than the closing line
        clv = round((bet_dec / close_dec) - 1.0, 4)

        bet["closing_odds"] = float(closing_odds)
        bet["closing_implied_prob"] = closing_implied_prob
        bet["clv"] = clv
        save_ledger(ledger)

    if sync_sqlite:
        conn = get_connection()
        try:
            cur = conn.execute(
                "UPDATE user_bets SET closing_odds = ?, closing_implied_prob = ?, clv = ? WHERE game_id = ?",
                (float(closing_odds), closing_implied_prob, clv, bet_id),
            )
            conn.commit()
            if cur.rowcount == 0:
                print(f"  Note: no user_bets row in SQLite for bet_id={bet_id}; JSON ledger updated only")
        finally:
            conn.close()
    return True


def _eastern_today():
    try:
        from zoneinfo import ZoneInfo
        tz = ZoneInfo("America/New_York")
    except Exception:
        tz = timezone(timedelta(hours=-5))
    return datetime.now(tz).date()


def previous_slate_date(on_date=None):
    """US/Eastern calendar date of the slate the daily job should grade."""
    day = on_date or _eastern_today()
    return (day - timedelta(days=1)).isoformat()


def summarize_bets(bets, sport=None):
    bets = filter_bets_by_sport(bets, sport)
    settled = [b for b in bets if b.get("status") in ("WIN", "LOSS", "PUSH")]
    pending = [b for b in bets if b.get("status") == "PENDING"]

    total_staked = sum(float(b["stake"]) for b in bets)
    settled_staked = sum(float(b["stake"]) for b in settled)
    total_pnl = sum(float(b.get("profit_loss") or 0.0) for b in settled)
    wins = sum(1 for b in settled if b["status"] == "WIN")
    losses = sum(1 for b in settled if b["status"] == "LOSS")
    pushes = sum(1 for b in settled if b["status"] == "PUSH")
    roi = (total_pnl / settled_staked) if settled_staked > 0 else 0.0
    clvs = [b["clv"] for b in bets if b.get("clv") is not None]
    avg_clv = round(sum(clvs) / len(clvs), 4) if clvs else None

    return {
        "total_bets": len(bets),
        "pending_bets": len(pending),
        "settled_bets": len(settled),
        "record": f"{wins}-{losses}" + (f"-{pushes}" if pushes else ""),
        "total_staked": round(total_staked, 2),
        "pending_stake": round(sum(float(b["stake"]) for b in pending), 2),
        "settled_staked": round(settled_staked, 2),
        "net_profit_loss": round(total_pnl, 2),
        "roi": round(roi, 4),
        "clv_tracked_bets": len(clvs),
        "avg_clv": avg_clv,
    }


def summarize_ledger(sport=None):
    return summarize_bets(load_ledger()["bets"], sport)


_BET_TYPE_LABELS = {"moneyline": "Moneyline", "spread": "Spread", "player_prop": "Player prop", "parlay": "Parlay", "total": "Total"}


def _group_row(label_key, label, bets):
    s = summarize_bets(bets)
    return {
        label_key: label,
        "Record": s["record"],
        "Staked": round(s["settled_staked"], 2),
        "Net": round(s["net_profit_loss"], 2),
        "ROI": f"{s['roi']:+.1%}",
        "Pending": s["pending_bets"],
    }


def ledger_performance(bets=None, sport=None):
    """Real-bet performance from the ledger, shaped for the dashboard."""
    all_bets = load_ledger()["bets"] if bets is None else bets
    bets = filter_bets_by_sport(all_bets, sport)
    totals = summarize_bets(bets)
    settled = [b for b in bets if b.get("status") in ("WIN", "LOSS", "PUSH")]
    wins = sum(b["status"] == "WIN" for b in settled)
    losses = sum(b["status"] == "LOSS" for b in settled)
    totals["win_rate"] = wins / (wins + losses) if wins + losses else 0.0

    dates = sorted({str(b.get("game_date") or "")[:10] for b in bets})
    by_slate = [_group_row("Slate", d, [b for b in bets if str(b.get("game_date") or "")[:10] == d]) for d in dates]
    types = [t for t in _BET_TYPE_LABELS if any(b.get("bet_type") == t for b in bets)]
    types += sorted({b.get("bet_type") for b in bets} - set(types) - {None})
    by_type = [_group_row("Type", _BET_TYPE_LABELS.get(t, t), [b for b in bets if b.get("bet_type") == t]) for t in types]

    # By sport breakdown
    by_sport = []
    for s in ("NBA", "NFL"):
        sport_bets = [b for b in bets if normalize_sport(b.get("sport")).upper() == s]
        if sport_bets:
            by_sport.append(_group_row("Sport", s, sport_bets))

    ordered = sorted(settled, key=lambda b: (str(b.get("game_date") or ""), str(b.get("settled_at") or ""), b["bet_id"]))
    running = 0.0
    cumulative = []
    for b in ordered:
        running += float(b.get("profit_loss") or 0.0)
        cumulative.append({"bet": len(cumulative) + 1, "cumulative_profit": round(running, 2)})

    return {
        "bets": bets,
        "totals": totals,
        "by_slate": by_slate,
        "by_type": by_type,
        "by_sport": by_sport,
        "pending": [
            {"selection": b.get("selection"), "game_date": b.get("game_date"), "odds": b.get("odds"),
             "stake": float(b.get("stake") or 0),
             "model_prob": None if b.get("model_prob") is None else float(b.get("model_prob")),
             "sport": normalize_sport(b.get("sport"))}
            for b in bets if b.get("status") == "PENDING"
        ],
        "settled": [
            {"Date": b.get("game_date"), "Bet": b.get("selection"), "Odds": b.get("odds"),
             "Stake": float(b.get("stake") or 0), "Result": b.get("status"),
             "Detail": b.get("actual_result"), "Net": b.get("profit_loss"),
             "Sport": normalize_sport(b.get("sport")).upper()}
            for b in reversed(ordered)
        ],
        "cumulative": cumulative,
    }


def _compact_bet(bet):
    return {key: bet.get(key) for key in _BET_LOG_FIELDS}


def slate_result_record(game_date, bets):
    """Real-money result for one slate, plus the ledger's running totals."""
    slate = [b for b in bets if str(b.get("game_date") or "")[:10] == game_date]
    day = summarize_bets(slate)
    return {
        "slate_date": game_date,
        "logged_at": datetime.now().isoformat(timespec="seconds"),
        "bets": [_compact_bet(b) for b in slate],
        "day": {
            "bets": day["total_bets"],
            "settled": day["settled_bets"],
            "pending": day["pending_bets"],
            "record": day["record"],
            "settled_staked": day["settled_staked"],
            "pending_stake": day["pending_stake"],
            "net_profit_loss": day["net_profit_loss"],
            "roi": day["roi"],
        },
        # Running totals as of this slate, so backfilled entries aren't inflated by later bets.
        "running": summarize_bets([b for b in bets if str(b.get("game_date") or "")[:10] <= game_date]),
    }


def format_slate_result(record):
    day = record["day"]
    running = record["running"]
    lines = [f"=== Real bet results {record['slate_date']} ==="]
    if not record["bets"]:
        lines.append("No real bets logged for this slate.")
    for bet in record["bets"]:
        status = bet.get("status") or "UNKNOWN"
        pnl = bet.get("profit_loss")
        pnl_text = "pending" if status == "PENDING" or pnl is None else f"{float(pnl):+.2f}"
        result = bet.get("actual_result") or ""
        result_text = f"  ({result})" if result else ""
        lines.append(
            f"{status:7} {pnl_text:>8}  stake ${float(bet.get('stake') or 0):.2f}  "
            f"{bet.get('selection')}{result_text}"
        )
    lines.append(
        f"Day {day['record']} | settled stake ${day['settled_staked']:.2f} | "
        f"net ${day['net_profit_loss']:+.2f} | ROI {day['roi']:+.1%} | "
        f"pending {day['pending']} (${day['pending_stake']:.2f})"
    )
    lines.append(
        f"Running {running['record']} | settled stake ${running['settled_staked']:.2f} | "
        f"net ${running['net_profit_loss']:+.2f} | ROI {running['roi']:+.1%} | "
        f"pending {running['pending_bets']}"
    )
    return "\n".join(lines)


def log_previous_slate_results(game_date=None, log_path=None, verbose=True):
    """Upsert one slate's real results into the performance log.

    Defaults to yesterday in US/Eastern, which is the slate the 8 AM job
    has just settled. Re-running the same date replaces that entry.
    """
    game_date = game_date or previous_slate_date()
    record = slate_result_record(game_date, load_ledger().get("bets") or [])
    path = log_path or PERFORMANCE_LOG_PATH
    os.makedirs(os.path.dirname(path), exist_ok=True)
    if os.path.exists(path):
        with open(path) as f:
            log = json.load(f)
    else:
        log = {"entries": []}
    entries = [e for e in log.get("entries") or [] if e.get("slate_date") != game_date]
    entries.append(record)
    entries.sort(key=lambda e: e.get("slate_date") or "")
    payload = {"updated_at": record["logged_at"], "entries": entries}
    tmp = f"{path}.tmp"
    with open(tmp, "w") as f:
        json.dump(payload, f, indent=2)
    os.replace(tmp, path)
    if verbose:
        print(format_slate_result(record))
        print(f"Logged to {path}")
    return record


def log_unlogged_slates(log_path=None, through_date=None, verbose=True):
    """Log yesterday's slate plus any earlier slate that is missing from the
    performance log or was logged while bets were still pending.

    Keeps the log complete when a daily run is skipped or a bet settles late.
    """
    through_date = through_date or previous_slate_date()
    path = log_path or PERFORMANCE_LOG_PATH
    logged = {}
    if os.path.exists(path):
        with open(path) as f:
            for entry in json.load(f).get("entries") or []:
                logged[entry.get("slate_date")] = entry
    slate_dates = {str(b.get("game_date") or "")[:10] for b in load_ledger().get("bets") or []}
    slate_dates = {d for d in slate_dates if d and d < through_date}
    to_log = sorted(
        d for d in slate_dates
        if d not in logged or (logged[d].get("day") or {}).get("pending")
    )
    if to_log:
        # Later entries hold running totals that include these slates, so redo them too.
        to_log = sorted({*to_log, *(d for d in logged if d and to_log[0] < d < through_date)})
    if through_date not in to_log:
        to_log.append(through_date)
    return [log_previous_slate_results(d, log_path=path, verbose=verbose) for d in to_log]


def log_dec6_slate():
    now_iso = datetime.now().isoformat()
    singles = [
        {
            "bet_id": "2026-12-06_SAC_SPREAD",
            "game_date": "2026-12-06",
            "matchup": "SAC @ DEN",
            "bet_type": "spread",
            "pick_type": "cover",
            "selection": "SAC +14.5",
            "line": 14.5,
            "odds": -110,
            "stake": 10.0,
            "potential_profit": calc_profit(10.0, -110, "WIN"),
            "model_prob": 0.6290,
            "model_ev": 0.2015,
            "status": "PENDING",
            "actual_result": None,
            "profit_loss": None,
            "placed_at": now_iso,
        },
        {
            "bet_id": "2026-12-06_OKC_SPREAD",
            "game_date": "2026-12-06",
            "matchup": "LAL @ OKC",
            "bet_type": "spread",
            "pick_type": "cover",
            "selection": "OKC +2.5",
            "line": 2.5,
            "odds": -110,
            "stake": 10.0,
            "potential_profit": calc_profit(10.0, -110, "WIN"),
            "model_prob": 0.5935,
            "model_ev": 0.1332,
            "status": "PENDING",
            "actual_result": None,
            "profit_loss": None,
            "placed_at": now_iso,
        },
        {
            "bet_id": "2026-12-06_MIN_ML",
            "game_date": "2026-12-06",
            "matchup": "LAC @ MIN",
            "bet_type": "moneyline",
            "pick_type": "win",
            "selection": "MIN ML",
            "line": None,
            "odds": -290,
            "stake": 10.0,
            "potential_profit": calc_profit(10.0, -290, "WIN"),
            "model_prob": 0.8216,
            "model_ev": 0.1049,
            "status": "PENDING",
            "actual_result": None,
            "profit_loss": None,
            "placed_at": now_iso,
        },
    ]

    parlay_dec = 1.0
    parlay_prob = 1.0
    for s in singles:
        parlay_dec *= american_to_decimal(s["odds"])
        parlay_prob *= s["model_prob"]
    parlay_odds = decimal_to_american(parlay_dec)
    parlay_ev = round(parlay_prob * parlay_dec - 1.0, 4)

    parlay = {
        "bet_id": "2026-12-06_PARLAY_3LEG",
        "game_date": "2026-12-06",
        "matchup": "SAC @ DEN | LAL @ OKC | LAC @ MIN",
        "bet_type": "parlay",
        "pick_type": "3-leg parlay",
        "selection": "SAC +14.5 + OKC +2.5 + MIN ML",
        "legs": [s["bet_id"] for s in singles],
        "line": None,
        "odds": parlay_odds,
        "decimal_odds": round(parlay_dec, 4),
        "stake": 5.0,
        "potential_profit": round(5.0 * (parlay_dec - 1.0), 2),
        "model_prob": round(parlay_prob, 4),
        "model_ev": parlay_ev,
        "status": "PENDING",
        "actual_result": None,
        "profit_loss": None,
        "placed_at": now_iso,
    }

    added = 0
    for b in singles + [parlay]:
        if log_bet(b):
            added += 1
    print(f"Logged {added} new bets for 2026-12-06.")
    print(json.dumps(summarize_ledger(), indent=2))


def main(argv=None):
    import argparse

    parser = argparse.ArgumentParser(description="Daily bet ledger: summary, CLV recording, slate logging")
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--summary", action="store_true", help="Print ledger P&L / ROI / CLV summary (default)")
    group.add_argument("--record-clv", nargs=2, metavar=("BET_ID", "CLOSING_ODDS"),
                       help="Record closing American odds (e.g. -115) for a bet and compute CLV")
    group.add_argument("--log-dec6-slate", action="store_true", help="Log the 2026-12-06 slate (one-off)")
    group.add_argument("--log-results", nargs="?", const="", metavar="DATE",
                       help="Write a slate's real results to the performance log (default: yesterday ET)")
    args = parser.parse_args(argv)

    if args.record_clv:
        bet_id, odds_str = args.record_clv
        try:
            closing_odds = float(odds_str)
        except ValueError:
            parser.error(f"CLOSING_ODDS must be numeric American odds, got {odds_str!r}")
        if not record_closing_odds(bet_id, closing_odds):
            print(f"Bet not found in ledger: {bet_id}")
            return 1
        bet = next(b for b in load_ledger()["bets"] if b.get("bet_id") == bet_id)
        print(json.dumps({k: bet.get(k) for k in ("bet_id", "odds", "closing_odds",
                                                    "closing_implied_prob", "clv")}, indent=2))
        return 0
    if args.log_dec6_slate:
        log_dec6_slate()
        return 0
    if args.log_results is not None:
        if args.log_results:
            log_previous_slate_results(game_date=args.log_results)
        else:
            log_unlogged_slates()
        return 0

    print(json.dumps(summarize_ledger(), indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
