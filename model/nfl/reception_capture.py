"""Immutable capture of NFL reception over/under pairs for ``receptions_v1``.

The receptions dispersion experiment changes only the negative-binomial
spread for high-usage receivers.  For every scored main Receptions line this
module records *both* the production baseline (unchanged ``r``) and a shadow
forecast (``r * 1.5`` when the player's eight-game targets EWMA is at least
six), at the same mean and the same line.  Nothing in the production model is
modified; the shadow columns exist only for prospective evaluation.

Integrity rules:

* only main ``Receptions`` rows with a canonical game id, a player id, no
  alternates and a valid ``negbin`` distribution are captured;
* ``captured_at`` must be strictly before the kickoff, both normalized to UTC;
* baseline probabilities are recomputed with the production
  :func:`model.nfl.prop_predictor.price_prop_line` and must agree with the
  scored row, otherwise the row is rejected;
* rows are written once.  ``INSERT OR IGNORE`` against a UNIQUE quote
  snapshot ``(game_id, player_id, bookmaker, line, source, captured_at)``
  makes repeat calls idempotent and leaves saved rows immutable.

Estimated or otherwise unknown prices are still kept for forecast-accuracy
work, but ``real_quote`` is 0 unless the row carries an explicit
``odds_estimated=False``, ``pricing_mode='LIVE_BOOK_ODDS'``, both valid
American prices and a single named bookmaker (and is not ``price_inferred``).
"""
from __future__ import annotations

from datetime import datetime, timezone
from collections import Counter
import hashlib
import json
import math
import numbers
import os
import re
import sqlite3

import numpy as np
import pandas as pd

from model.nfl.prop_feature_store import NFL_PROP_FEATURES
from model.nfl.prop_predictor import price_prop_line

EXPERIMENT = "receptions_v1"
HIGH_USAGE_TARGETS_EWMA8 = 6.0
HIGH_USAGE_MULTIPLIER = 1.5
PROBABILITY_TOLERANCE = 1e-6

_CANONICAL_GAME_ID_RE = re.compile(r"^\d{4}_\d{2}_[A-Z]{2,3}_[A-Z]{2,3}$")
_NEGBIN_ALIASES = {"negbin", "negative_binomial", "poisson"}
_TRUE_TOKENS = {"true", "1", "1.0", "yes", "y", "t"}
_FALSE_TOKENS = {"false", "0", "0.0", "no", "n", "f"}
_MISSING_TEXT = {"", "nan", "none", "nat", "<na>", "null"}

# Required experiment columns first, then the traceability extras.
_COLUMNS = (
    "game_id", "player_id", "team", "opponent", "player_name", "season", "week",
    "captured_at", "commence_time", "source", "bookmaker", "line", "over_price",
    "under_price", "real_quote", "targets_ewma8", "high_usage", "mu", "r",
    "multiplier", "base_over", "base_under", "base_push", "shadow_over",
    "shadow_under", "shadow_push", "model_version", "model_hash", "experiment",
    "feature_hash", "features_json",
    # Provider / training traceability.
    "provider_updated_at", "espn_event_id", "eligible", "pricing_mode",
    "odds_estimated", "price_inferred", "prior_games",
    "espn_player_id", "propline_event_id", "provider_seen_at", "fresh_quote",
)

_TABLE_DDL = """
CREATE TABLE IF NOT EXISTS nfl_reception_pairs (
    id INTEGER PRIMARY KEY,
    game_id TEXT NOT NULL,
    player_id TEXT NOT NULL,
    team TEXT,
    opponent TEXT,
    player_name TEXT,
    season INTEGER,
    week INTEGER,
    captured_at TEXT NOT NULL,
    commence_time TEXT NOT NULL,
    source TEXT NOT NULL,
    bookmaker TEXT,
    line REAL NOT NULL,
    over_price REAL,
    under_price REAL,
    real_quote INTEGER NOT NULL,
    targets_ewma8 REAL,
    high_usage INTEGER NOT NULL,
    mu REAL NOT NULL,
    r REAL,
    multiplier REAL NOT NULL,
    base_over REAL NOT NULL,
    base_under REAL NOT NULL,
    base_push REAL NOT NULL,
    shadow_over REAL NOT NULL,
    shadow_under REAL NOT NULL,
    shadow_push REAL NOT NULL,
    model_version TEXT,
    model_hash TEXT,
    experiment TEXT NOT NULL,
    feature_hash TEXT,
    features_json TEXT,
    provider_updated_at TEXT,
    espn_event_id TEXT,
    eligible INTEGER NOT NULL,
    pricing_mode TEXT,
    odds_estimated INTEGER,
    price_inferred INTEGER,
    prior_games REAL,
    espn_player_id TEXT,
    propline_event_id TEXT,
    provider_seen_at TEXT,
    fresh_quote INTEGER NOT NULL
)
"""

# SQLite UNIQUE treats NULL != NULL, so the bookmaker is coalesced into the
# snapshot key.  A line captured without a book can still not be duplicated.
_UNIQUE_INDEX_DDL = """
CREATE UNIQUE INDEX IF NOT EXISTS ux_nfl_reception_pairs_quote
ON nfl_reception_pairs (
    game_id, player_id, COALESCE(bookmaker, ''), line, source, captured_at
)
"""

_INSERT_SQL = (
    "INSERT OR IGNORE INTO nfl_reception_pairs ({columns}) VALUES ({marks})".format(
        columns=", ".join(_COLUMNS),
        marks=", ".join("?" for _ in _COLUMNS),
    )
)


# ---------------------------------------------------------------------------
# Scalar helpers
# ---------------------------------------------------------------------------
def _finite(value):
    """Return a finite float or None (pandas/numpy scalars accepted)."""
    if value is None:
        return None
    if isinstance(value, (bool, np.bool_)):
        return None
    if isinstance(value, str):
        text = value.strip()
        if not text or text.lower() in _MISSING_TEXT:
            return None
        value = text
    try:
        number = float(value)
    except (TypeError, ValueError, OverflowError):
        return None
    if not math.isfinite(number):
        return None
    return number


def _as_int(value):
    number = _finite(value)
    if number is None:
        return None
    rounded = round(number)
    if abs(number - rounded) > 1e-6:
        return None
    return int(rounded)


def _text(value):
    """Return stripped text or None, rejecting pandas/NaN placeholders."""
    if value is None:
        return None
    if isinstance(value, str):
        text = value.strip()
        return None if text.lower() in _MISSING_TEXT else text
    if isinstance(value, (bool, np.bool_)):
        return "true" if bool(value) else "false"
    try:
        if value is pd.NaT or pd.isna(value) is True:
            return None
    except (TypeError, ValueError):
        pass
    try:
        text = str(value).strip()
    except Exception:
        return None
    return None if text.lower() in _MISSING_TEXT else text


def _tri_flag(value):
    """Tri-state 0/1 flag; None means the value was absent or unrecognized.

    ``None`` is intentionally distinct from an explicit false so that a quote
    with unreported provenance can never be promoted to a real quote.
    """
    if value is None:
        return None
    if isinstance(value, str):
        text = value.strip().lower()
        if text in _FALSE_TOKENS:
            return 0
        if text in _TRUE_TOKENS:
            return 1
        return None
    if isinstance(value, (bool, np.bool_)):
        return 1 if bool(value) else 0
    if isinstance(value, numbers.Integral):
        return 1 if int(value) != 0 else 0
    if isinstance(value, numbers.Real):
        number = float(value)
        if not math.isfinite(number):
            return None
        return 1 if number != 0.0 else 0
    return None


def _valid_american(value):
    """A usable American price (finite, ``abs >= 100``) or None."""
    price = _finite(value)
    if price is None or abs(price) < 100.0:
        return None
    return float(price)


def _first_text(record, *keys):
    """First non-missing text value for ``keys`` (NaN never short-circuits)."""
    for key in keys:
        value = _text(record.get(key))
        if value is not None:
            return value
    return None


def _parse_utc(value):
    """Parse ISO-8601 into an aware UTC datetime; naive input is UTC."""
    if isinstance(value, datetime):
        parsed = value
    else:
        text = _text(value)
        if text is None:
            return None
        try:
            parsed = datetime.fromisoformat(
                text.replace("Z", "+00:00").replace("z", "+00:00"))
        except (TypeError, ValueError):
            # Python 3.9 rejects nanosecond fractions that pandas timestamps
            # can carry; fall back to pandas only for that last resort.
            try:
                parsed = pd.Timestamp(text).to_pydatetime()
            except (TypeError, ValueError):
                return None
    try:
        if pd.isna(parsed):
            return None
    except (TypeError, ValueError):
        pass
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=timezone.utc)
    return parsed.astimezone(timezone.utc)


def _json_scalar(value):
    """Convert one feature value to a JSON-safe primitive (no NaN/Inf)."""
    if value is None:
        return None
    if isinstance(value, (bool, np.bool_)):
        return int(bool(value))
    if isinstance(value, numbers.Integral):
        return int(value)
    if isinstance(value, numbers.Real):
        number = float(value)
        return number if math.isfinite(number) else None
    if isinstance(value, str):
        return value
    text = _text(value)
    return text


def _feature_audit(record):
    """Return ``(feature_hash, features_json)`` from the model feature list."""
    features = {}
    for name in NFL_PROP_FEATURES:
        if name in record:
            features[name] = _json_scalar(record.get(name))
    if not features:
        return None, None
    payload = json.dumps(
        features, sort_keys=True, separators=(",", ":"), allow_nan=False,
    )
    feature_hash = hashlib.sha256(payload.encode("utf-8")).hexdigest()[:32]
    return feature_hash, payload


def _training_eligible(record):
    """1 only for rows in the saved prediction's training population."""
    if _tri_flag(record.get("in_training_population")) != 1:
        return 0
    if _tri_flag(record.get("elig_receiving")) == 0:
        return 0
    prior_games = _finite(record.get("prior_games"))
    if prior_games is None or prior_games <= 0:
        return 0
    return 1


def _single_book(record):
    """One named bookmaker for the pair, or None when ambiguous/missing."""
    books = []
    for key in ("best_over_book", "best_under_book"):
        book = _text(record.get(key))
        if book is not None and book not in books:
            books.append(book)
    if len(books) > 1:
        return None
    bookmaker = _text(record.get("bookmaker"))
    if bookmaker is None or bookmaker.lower() in {"unknown", "n/a"}:
        return None
    if books and bookmaker != books[0]:
        return None
    return bookmaker


def _is_real_quote(record, over_price, under_price, pricing_mode, base_mode):
    """Strict provenance gate for a genuine, profit-evaluable book quote."""
    if _tri_flag(record.get("odds_estimated")) != 0:
        return False
    if _tri_flag(record.get("price_inferred")) == 1:
        return False
    if over_price is None or under_price is None:
        return False
    if pricing_mode != "LIVE_BOOK_ODDS" or base_mode != "LIVE_BOOK_ODDS":
        return False
    return _single_book(record) is not None


def _scored_probability(record, key, base):
    """Compare one scored probability against the recomputed baseline."""
    scored = _finite(record.get(key))
    expected = _finite(base.get(key))
    if scored is None or expected is None:
        return False
    return abs(scored - expected) <= PROBABILITY_TOLERANCE


# ---------------------------------------------------------------------------
# Row construction
# ---------------------------------------------------------------------------
def _pair_row(record, captured_dt, captured_text, source, model_version, model_hash):
    """Build one insert row dict, or a rejection reason."""
    prop_type = _text(record.get("prop_type"))
    if prop_type is None or prop_type.lower() != "receptions":
        return "other market"
    if _tri_flag(record.get("is_alternate")) != 0:
        return "alternate or unknown"
    # Main reception lines are two-way; one-sided rows are milestones in
    # disguise and are never captured.
    if _tri_flag(record.get("over_only")) == 1:
        return "one sided"

    game_id = _text(record.get("game_id"))
    if game_id is None or _CANONICAL_GAME_ID_RE.match(game_id) is None:
        return "invalid game"
    player_id = _first_text(record, "player_id", "gsis_id")
    if player_id is None:
        return "unknown player"

    line = _finite(record.get("line"))
    if line is None or line < 0 or not (line * 2).is_integer():
        return "invalid line"

    commence_dt = _parse_utc(record.get("commence_time"))
    if commence_dt is None or not captured_dt < commence_dt:
        return "kickoff cutoff"

    spec = record.get("reception_spec")
    if not isinstance(spec, dict):
        return "missing specification"
    family = str(spec.get("distribution") or "").strip().lower()
    if family not in _NEGBIN_ALIASES:
        return "unknown distribution"
    mu = _finite(spec.get("mu"))
    if mu is None or mu <= 0:
        return "invalid mean"
    raw_r = spec.get("r")
    r = None if raw_r is None else _finite(raw_r)
    if raw_r is not None and (r is None or r <= 0):
        return "invalid size"

    over_price = _valid_american(record.get("over_price"))
    under_price = _valid_american(record.get("under_price"))
    estimated = _tri_flag(record.get("odds_estimated"))

    base = price_prop_line(
        spec, line,
        over_price=over_price,
        under_price=under_price,
        over_only=False,
        odds_estimated=bool(estimated),
    )
    for key in ("p_over", "p_under", "p_push"):
        if not _scored_probability(record, key, base):
            return "baseline mismatch"
    base_over = _finite(base.get("p_over"))
    base_under = _finite(base.get("p_under"))
    base_push = _finite(base.get("p_push"))
    if base_over is None or base_under is None or base_push is None:
        return "invalid baseline"

    targets = _finite(record.get("targets_ewma8"))
    high_usage = bool(targets is not None and targets >= HIGH_USAGE_TARGETS_EWMA8)
    multiplier = 1.0
    shadow_r = r
    if high_usage and r is not None:
        multiplier = HIGH_USAGE_MULTIPLIER
        shadow_r = r * HIGH_USAGE_MULTIPLIER

    shadow_spec = dict(spec)
    shadow_spec["r"] = shadow_r
    shadow = price_prop_line(
        shadow_spec, line,
        over_price=over_price,
        under_price=under_price,
        over_only=False,
        odds_estimated=bool(estimated),
    )
    shadow_over = _finite(shadow.get("p_over"))
    shadow_under = _finite(shadow.get("p_under"))
    shadow_push = _finite(shadow.get("p_push"))
    if shadow_over is None or shadow_under is None or shadow_push is None:
        return "invalid alternative"

    row_mode = _text(record.get("pricing_mode"))
    base_mode = _text(base.get("pricing_mode"))
    pricing_mode = row_mode.upper() if row_mode else None
    real_quote = 1 if _is_real_quote(
        record, over_price, under_price, pricing_mode, base_mode,
    ) else 0

    feature_hash, features_json = _feature_audit(record)
    provider_updated_at = _first_text(
        record, "provider_updated_at", "last_updated", "updated_at")
    espn_event_id = _first_text(record, "espn_event_id", "event_id")
    seen = _text(record.get("provider_seen_at")) or provider_updated_at
    seen_dt = _parse_utc(seen)
    fresh = seen_dt is not None and 0 <= (captured_dt - seen_dt).total_seconds() <= 1800
    if not fresh:
        real_quote = 0

    return {
        "game_id": game_id,
        "player_id": player_id,
        "team": _text(record.get("team")),
        "opponent": _text(record.get("opponent")),
        "player_name": _text(record.get("player_name")),
        "season": _as_int(record.get("season")),
        "week": _as_int(record.get("week")),
        "captured_at": captured_text,
        "commence_time": commence_dt.isoformat(),
        "source": source,
        "bookmaker": _text(record.get("bookmaker")),
        "line": line,
        "over_price": over_price,
        "under_price": under_price,
        "real_quote": real_quote,
        "targets_ewma8": targets,
        "high_usage": 1 if high_usage else 0,
        "mu": mu,
        "r": r,
        "multiplier": multiplier,
        "base_over": base_over,
        "base_under": base_under,
        "base_push": base_push,
        "shadow_over": shadow_over,
        "shadow_under": shadow_under,
        "shadow_push": shadow_push,
        "model_version": _text(model_version),
        "model_hash": _text(model_hash),
        "experiment": EXPERIMENT,
        "feature_hash": feature_hash,
        "features_json": features_json,
        "provider_updated_at": provider_updated_at,
        "provider_seen_at": seen,
        "fresh_quote": int(fresh),
        "espn_player_id": _text(record.get("espn_player_id")),
        "propline_event_id": _text(record.get("propline_event_id")),
        "espn_event_id": espn_event_id,
        "eligible": _training_eligible(record),
        "pricing_mode": pricing_mode,
        "odds_estimated": estimated,
        "price_inferred": _tri_flag(record.get("price_inferred")),
        "prior_games": _finite(record.get("prior_games")),
    }


# ---------------------------------------------------------------------------
# Persistence
# ---------------------------------------------------------------------------
def protect_history(conn, table):
    if table not in {"nfl_reception_pairs", "nfl_reception_manual"}:
        raise ValueError("Invalid history table")
    for op in ("UPDATE", "DELETE"):
        conn.execute(f"""CREATE TRIGGER IF NOT EXISTS protect_{table}_{op}
                         BEFORE {op} ON {table}
                         BEGIN SELECT RAISE(ABORT, 'append-only reception study'); END""")


def _ensure_schema(conn):
    conn.execute(_TABLE_DDL)
    conn.execute(_UNIQUE_INDEX_DDL)
    protect_history(conn, "nfl_reception_pairs")
    conn.execute("""CREATE TABLE IF NOT EXISTS nfl_reception_capture_log (
        captured_at TEXT, source TEXT, inserted INTEGER, duplicates INTEGER,
        rejected_json TEXT, PRIMARY KEY(captured_at, source))""")


def save_pairs(scored, *, db_path, captured_at, model_version, model_hash, source):
    """Persist reception baseline/shadow pairs for one quote snapshot.

    ``scored`` is the ``predict_nfl_props(..., capture_receptions=True)``
    DataFrame.  ``captured_at`` is the snapshot time (ISO-8601; naive input
    is treated as UTC) and must be strictly before each row's kickoff.
    Returns the number of newly inserted rows; re-running with the same
    snapshot returns 0 and never modifies saved rows.
    """
    if not db_path:
        raise ValueError("db_path is required")
    captured_dt = _parse_utc(captured_at)
    if captured_dt is None:
        raise ValueError("captured_at must be an ISO-8601 timestamp")
    source_text = _text(source)
    if source_text is None:
        raise ValueError("source is required")
    source_text = source_text.lower()
    captured_text = captured_dt.isoformat()

    if scored is None:
        records = []
    elif isinstance(scored, pd.DataFrame):
        records = scored.to_dict(orient="records") if not scored.empty else []
    elif isinstance(scored, dict):
        records = [dict(scored)]
    else:
        records = [dict(record) for record in scored if isinstance(record, dict)]

    rows = []
    rejected = Counter()
    for record in records:
        try:
            row = _pair_row(
                record, captured_dt, captured_text, source_text,
                model_version, model_hash,
            )
        except (ValueError, TypeError, OverflowError) as exc:
            rejected[type(exc).__name__] += 1
            continue
        if isinstance(row, str):
            if row != "other market":
                rejected[row] += 1
        else:
            rows.append(tuple(row[column] for column in _COLUMNS))

    path = str(db_path)
    if path != ":memory:":
        path = os.path.expanduser(path)
        parent = os.path.dirname(os.path.abspath(path))
        if parent:
            os.makedirs(parent, exist_ok=True)
    conn = sqlite3.connect(path, timeout=30)
    try:
        conn.execute("PRAGMA busy_timeout=30000")
        _ensure_schema(conn)
        inserted = 0
        for values in rows:
            cursor = conn.execute(_INSERT_SQL, values)
            inserted += int(cursor.rowcount)
        conn.execute("INSERT OR IGNORE INTO nfl_reception_capture_log VALUES (?,?,?,?,?)",
                     (captured_text, source_text, inserted, len(rows) - inserted, json.dumps(rejected)))
        conn.commit()
    finally:
        conn.close()
    return int(inserted)
