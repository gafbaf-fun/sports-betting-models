"""Prospective receptions comparison. No ledger, staking or model updates."""
from collections import Counter
from contextlib import closing
from datetime import datetime, timezone
import json
import math
from pathlib import Path
import sqlite3
from zoneinfo import ZoneInfo

from .database import _resolve_path
from .prop_predictor import distribution_probs
from .reception_metrics import _cluster_bootstrap, compare, grade
from .reception_capture import EXPERIMENT, protect_history

ET = ZoneInfo("America/New_York")


def _now():
    return datetime.now(timezone.utc)


def _utc(value):
    ts = datetime.fromisoformat(value.replace("Z", "+00:00"))
    if ts.tzinfo is None:
        raise ValueError("Missing timezone")
    return ts.astimezone(timezone.utc)


def _exists(db, table):
    return db.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name=?", (table,)).fetchone()


def _join(db):
    """Read the current official result on each run, including stat corrections."""
    if not _exists(db, "nfl_reception_pairs"):
        return []
    manual = _exists(db, "nfl_reception_manual")
    sql = """
        SELECT p.*, g.home_team, g.away_team, g.home_score, g.away_score,
               g.gameday, g.gametime, s.receptions, s.targets, s.offense_snaps,
               s.updated_at AS stats_updated_at
        FROM nfl_reception_pairs p
        LEFT JOIN nfl_games g ON g.game_id=p.game_id AND g.season=p.season AND g.week=p.week
        LEFT JOIN nfl_player_week_stats s ON s.game_id=p.game_id AND s.player_id=p.player_id
            AND s.season=p.season AND s.week=p.week AND s.team=p.team AND s.opponent=p.opponent
        WHERE p.experiment=? AND p.source IN ('espn','propline')
    """
    rows = [dict(r) for r in db.execute(sql, (EXPERIMENT,))]
    for row in rows:
        row["forecast_at"] = row["captured_at"]
    if manual:
        # The parent is immutable. Store only quote-specific fields separately.
        parents = {_parent_key(r): r for r in rows}
        for record in db.execute("SELECT * FROM nfl_reception_manual WHERE experiment=?", (EXPERIMENT,)):
            original = parents.get(record["parent_key"])
            if original:
                rows.append(dict(original, **json.loads(record["quote_json"])))
    return rows


def _parent_key(row):
    return json.dumps([row[k] for k in ("experiment", "source", "game_id", "player_id", "captured_at",
                                         "bookmaker", "line", "model_hash", "feature_hash")])


def _status(row, now):
    if {row["team"], row["opponent"]} != {row["home_team"], row["away_team"]} or not row["team"]:
        return "unmatched game"
    try:
        schedule = datetime.strptime(f"{row['gameday']} {row['gametime']}", "%Y-%m-%d %H:%M").replace(tzinfo=ET)
        cutoff = min(schedule, _utc(row["commence_time"]))
        if not _utc(row["forecast_at"]) <= _utc(row["captured_at"]) < cutoff:
            return "late"
    except (ValueError, TypeError, AttributeError):
        return "unknown kickoff"
    if now < cutoff and row["home_score"] is None and row["away_score"] is None:
        return "pregame"
    if now < schedule or row["home_score"] is None or row["away_score"] is None:
        return "pending game"
    y = row["receptions"]
    if y is None or y < 0 or not float(y).is_integer():
        return "pending stats"
    if not (y > 0 or (row["offense_snaps"] or 0) > 0 or (row["targets"] or 0) > 0):
        return "unconfirmed participation"
    row["actual"] = int(y)
    return "graded"


def _latest(rows):
    # Ignore conflicting main lines within a single provider snapshot.
    rows = list(rows)
    seen = Counter((r["game_id"], r["player_id"], r["captured_at"], r["source"]) for r in rows)
    result = {}
    for row in sorted(rows, key=lambda r: (_utc(r["captured_at"]), r["source"])):
        if seen[row["game_id"], row["player_id"], row["captured_at"], row["source"]] == 1:
            result[row["game_id"], row["player_id"]] = row
    return list(result.values())


def _count_loss(row, model):
    """Negative log probability of the exact count, including zero."""
    y, mu, size = row["actual"], row["mu"], row["r"]
    if size is None:
        return mu - y * math.log(mu) + math.lgamma(y + 1)
    if model == "shadow":
        size *= row["multiplier"]
    return (math.lgamma(size) + math.lgamma(y + 1) - math.lgamma(size + y)
            + size * math.log1p(mu / size) + y * math.log1p(size / mu))


def _summary(sample, high=True):
    selected = [r for r in sample if r["eligible"] and (not high or r["multiplier"] != 1)]
    graded = [r for r in selected if r["status"] == "graded"]
    if not graded:
        return None
    result = compare(graded)
    for name in ("base", "shadow"):
        result[name]["count_loss"] = sum(r[name + "_count_loss"] for r in graded) / len(graded)
    differences = [r["shadow_count_loss"] - r["base_count_loss"] for r in graded]
    result["count_delta"] = sum(differences) / len(graded)
    unresolved = sum(r["status"] != "graded" and r["status"] != "pregame" for r in selected)
    result["unresolved"] = unresolved
    result["count_ci95"] = result["player_ci95"] = None
    if result["weeks"] < 12 or unresolved / (len(graded) + unresolved) > .05:
        result["units_ci95"] = result["brier_ci95"] = None
    else:
        result["count_ci95"] = _cluster_bootstrap(differences, [(r["season"], r["week"]) for r in graded])
        result["player_ci95"] = _cluster_bootstrap(differences, [r["player_id"] for r in graded])
    return result


def _implied(price):
    return 100 / (100 + price) if price > 0 else -price / (100 - price)


def save_manual(parent_key, bookmaker, line, over_price, under_price, db_path=None):
    """Reprice the latest frozen distribution at a manually observed main line."""
    book = str(bookmaker or "").strip()
    if not book or book.lower() in {"unknown", "none", "nan"} or len(book) > 80:
        raise ValueError("Enter the sportsbook name.")
    try:
        line, over, under = map(float, (line, over_price, under_price))
    except (TypeError, ValueError):
        raise ValueError("Enter a receptions line and both American prices.") from None
    if not math.isfinite(line) or line < 0 or not (2 * line).is_integer():
        raise ValueError("Use a nonnegative whole or half reception line.")
    if not all(p.is_integer() and abs(p) >= 100 for p in (over, under)):
        raise ValueError("Both American prices must be whole numbers of magnitude 100 or more.")
    uri = Path(_resolve_path(db_path)).resolve().as_uri() + "?mode=rw"
    with closing(sqlite3.connect(uri, uri=True)) as db, db:
        db.row_factory = sqlite3.Row
        db.execute("BEGIN IMMEDIATE")
        latest = _latest(r for r in _join(db) if r["source"] != "manual")
        parent = next((r for r in latest if _parent_key(r) == parent_key), None)
        if parent is None or _status(parent, _now()) != "pregame":
            raise ValueError("This forecast changed or the game started. Refresh before entering prices.")
        quote = dict(source="manual", bookmaker=book, line=line, over_price=over, under_price=under,
                     real_quote=1, odds_estimated=0, price_inferred=0, pricing_mode="LIVE_BOOK_ODDS",
                     provider_updated_at=None, propline_event_id=None, provider_seen_at=None)
        for prefix, multiplier in (("base", 1), ("shadow", parent["multiplier"])):
            size = parent["r"]
            spec = dict(distribution="negbin", mu=parent["mu"], r=size * multiplier if size else None)
            probs = distribution_probs(spec, line)
            for side in ("over", "under", "push"):
                quote[prefix + "_" + side] = probs["p_" + side]
        db.execute("""CREATE TABLE IF NOT EXISTS nfl_reception_manual (
            experiment TEXT NOT NULL, parent_key TEXT NOT NULL, quote_json TEXT NOT NULL,
            captured_at TEXT NOT NULL, PRIMARY KEY(parent_key,captured_at))""")
        protect_history(db, "nfl_reception_manual")
        stamp = _now()
        if _status(parent, stamp) != "pregame":
            raise ValueError("The game has started.")
        quote.update(captured_at=stamp.isoformat(), fresh_quote=None, observed_at=stamp.isoformat(),
                     parent_id=parent["id"], id="manual:" + stamp.isoformat())
        db.execute("INSERT INTO nfl_reception_manual VALUES (?,?,?,?)",
                   (EXPERIMENT, parent_key, json.dumps(quote, allow_nan=False), stamp.isoformat()))


def report(db_path=None):
    """One last scheduled line for accuracy and one last real quote for paper trading."""
    path = Path(_resolve_path(db_path)).resolve()
    if not path.exists():
        return {}
    with closing(sqlite3.connect(path.as_uri() + "?mode=ro", uri=True)) as db:
        db.row_factory = sqlite3.Row
        db.execute("BEGIN")
        rows = _join(db)
        logs = [dict(r) for r in db.execute(
            "SELECT * FROM nfl_reception_capture_log ORDER BY captured_at DESC LIMIT 10"
        )] if _exists(db, "nfl_reception_capture_log") else []
    if not rows:
        return {}
    now = _now()
    for row in rows:
        row["status"] = _status(row, now)
        if row["real_quote"]:
            a, b = _implied(row["over_price"]), _implied(row["under_price"])
            row["market_over_given_no_push"] = a / (a + b)
            row["overround"] = a + b - 1
        if row["status"] == "graded":
            row.update(grade(row))
            for name in ("base", "shadow"):
                row[name + "_count_loss"] = _count_loss(row, name)
    scheduled = _latest(r for r in rows if r["source"] != "manual")
    pending = [r for r in scheduled if r["status"] == "pregame"]
    valid = [r for r in rows if r["status"] not in ("late", "unmatched game", "unknown kickoff")]
    accuracy = _latest(r for r in valid if r["source"] != "manual")
    real = _latest(r for r in valid if r["real_quote"] and r["source"] != "manual")
    for key, selected in (("accuracy_sample", accuracy), ("price_sample", real)):
        chosen = {id(r) for r in selected}
        for r in rows:
            r[key] = id(r) in chosen
    by_source = {src: dict(Counter(r["status"] for r in _latest(r for r in rows if r["source"] == src)))
                 for src in {r["source"] for r in rows}}
    # Freeze the confirmatory window even if the dashboard runs in later seasons.
    primary = _summary([r for r in accuracy if r["season"] < 2027 or
                        (r["season"] == 2027 and r["week"] <= 18)])
    decision = "Collecting through the 2027 regular season"
    if now >= datetime(2028, 2, 1, tzinfo=timezone.utc):
        decision = "Insufficient evidence to change the forecast"
        if (primary and primary["n"] >= 500 and primary["weeks"] >= 12
                and primary["count_ci95"] and primary["player_ci95"]
                and max(primary["count_ci95"][1], primary["player_ci95"][1]) < 0
                and primary["brier_delta"] <= 0 and primary["log_loss_delta"] <= 0):
            decision = "Alternative qualifies for human review only"
    return dict(capture_log=logs, primary=primary, decision=decision, snapshots=len(rows), real_quotes=sum(bool(r["real_quote"]) for r in rows),
                by_source=by_source, coverage=dict(Counter(r["status"] for r in scheduled)),
                upcoming={_parent_key(r): r for r in pending}, audit=rows,
                accuracy=_summary(accuracy), priced=_summary(real),
                all_accuracy=_summary(accuracy, False), all_priced=_summary(real, False),
                manual=_summary(_latest(r for r in valid if r["source"] == "manual")),
                all_manual=_summary(_latest(r for r in valid if r["source"] == "manual"), False),
                propline=_summary(_latest(r for r in valid if r["source"] == "propline" and r["real_quote"])),
                espn=_summary(_latest(r for r in valid if r["source"] == "espn" and r["real_quote"])))
