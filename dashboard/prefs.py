"""Dashboard preferences (persisted to JSON).

Stored in ``data/dashboard_prefs.json`` by default. All values are validated/
clamped on load so corrupted or old prefs don't break the UI.
"""
from __future__ import annotations

import json
import os
import tempfile
from typing import Any, Dict, Optional

# Repo root is one level above this file (dashboard/).
_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PREFS_PATH = os.path.join(_REPO_ROOT, "data", "dashboard_prefs.json")

DEFAULT_PREFS: Dict[str, Any] = {
    "bankroll": 35,
    "n_picks": 3,
    "parlay_stake": 1.0,
    "parlay_enabled": False,
    "max_props": 1,
    "max_teams": 8,
    "min_ev_pct": 5,
    "sizing_method": "growth",
    "diversify": False,
    "dk_mode": True,
    "whole_dollars": True,
}

DEFAULT_NFL_PREFS: Dict[str, Any] = {
    "bankroll": 50,
    "n_picks": 3,
    "parlay_stake": 1.0,
    "min_ev_pct": 4,
    "sizing_method": "growth",
    "diversify": True,
    "dk_mode": True,
    "whole_dollars": True,
    "slate_scope": "week",
    "skip_questionable_qb": True,
}


def _coerce_bool(value: Any, default: bool) -> bool:
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        return bool(value)
    if isinstance(value, str):
        v = value.strip().lower()
        if v in ("1", "true", "yes", "y", "on"):
            return True
        if v in ("0", "false", "no", "n", "off"):
            return False
    return default


def _coerce_int(value: Any, default: int, lo: int, hi: int) -> int:
    try:
        n = int(value)
    except (TypeError, ValueError, OverflowError):
        return default
    return max(lo, min(hi, n))


def _round_half_up(value: float) -> float:
    """Round to nearest whole dollar, half up (DraftKings-friendly)."""
    if value >= 0:
        return float(int(value + 0.5))
    return -float(int(-value + 0.5))


def _coerce_float(value: Any, default: float, lo: float, hi: float) -> float:
    try:
        n = float(value)
    except (TypeError, ValueError, OverflowError):
        return default
    if n != n:  # NaN
        return default
    return max(lo, min(hi, n))


def normalize_prefs(raw: Optional[Dict[str, Any]]) -> Dict[str, Any]:
    """Return a prefs dict with defaults applied, validated/clamped."""
    raw = raw if isinstance(raw, dict) else {}
    prefs: Dict[str, Any] = dict(DEFAULT_PREFS)

    prefs["parlay_enabled"] = _coerce_bool(raw.get("parlay_enabled"), False)
    for key in ("max_props", "max_teams"):
        prefs[key] = _coerce_int(raw.get(key), DEFAULT_PREFS[key], 0, 8)
    prefs["bankroll"] = _coerce_int(raw.get("bankroll"), DEFAULT_PREFS["bankroll"], 20, 200)
    prefs["n_picks"] = _coerce_int(raw.get("n_picks"), DEFAULT_PREFS["n_picks"], 2, 8)
    prefs["parlay_stake"] = _coerce_float(
        raw.get("parlay_stake"), float(DEFAULT_PREFS["parlay_stake"]), 0.0, 10_000.0
    )
    # DraftKings Predictions takes whole dollars for the parlay kicker; in cents mode
    # the UI allows cents, so keep them (rounded to the cent).
    if _coerce_bool(raw.get("whole_dollars"), DEFAULT_PREFS["whole_dollars"]):
        prefs["parlay_stake"] = _round_half_up(float(prefs["parlay_stake"]))
    else:
        prefs["parlay_stake"] = round(float(prefs["parlay_stake"]), 2)
    prefs["parlay_stake"] = max(0.0, min(10_000.0, float(prefs["parlay_stake"])))
    # Also clamp parlay_stake to be < bankroll conceptually? We'll enforce in UI,
    # but here just keep numeric sanity: parlay_stake must be < bankroll is a UI rule.
    if prefs["parlay_stake"] >= float(prefs["bankroll"]):
        prefs["parlay_stake"] = max(0.0, float(prefs["bankroll"]) - 1.0)

    prefs["min_ev_pct"] = _coerce_int(raw.get("min_ev_pct"), DEFAULT_PREFS["min_ev_pct"], 0, 100)
    sizing = raw.get("sizing_method")
    if sizing in ("growth", "equal"):
        prefs["sizing_method"] = sizing
    else:
        prefs["sizing_method"] = DEFAULT_PREFS["sizing_method"]

    prefs["diversify"] = _coerce_bool(raw.get("diversify"), DEFAULT_PREFS["diversify"])
    prefs["dk_mode"] = _coerce_bool(raw.get("dk_mode"), DEFAULT_PREFS["dk_mode"])
    prefs["whole_dollars"] = _coerce_bool(
        raw.get("whole_dollars"), DEFAULT_PREFS["whole_dollars"]
    )
    return prefs


def normalize_nfl_prefs(raw: Optional[Dict[str, Any]]) -> Dict[str, Any]:
    """Return an NFL prefs dict with defaults applied, validated/clamped."""
    raw = raw if isinstance(raw, dict) else {}
    prefs: Dict[str, Any] = dict(DEFAULT_NFL_PREFS)

    prefs["bankroll"] = _coerce_int(raw.get("bankroll"), DEFAULT_NFL_PREFS["bankroll"], 20, 500)
    prefs["n_picks"] = _coerce_int(raw.get("n_picks"), DEFAULT_NFL_PREFS["n_picks"], 2, 8)
    prefs["parlay_stake"] = _coerce_float(
        raw.get("parlay_stake"), float(DEFAULT_NFL_PREFS["parlay_stake"]), 0.0, 10_000.0
    )
    if _coerce_bool(raw.get("whole_dollars"), DEFAULT_NFL_PREFS["whole_dollars"]):
        prefs["parlay_stake"] = _round_half_up(float(prefs["parlay_stake"]))
    else:
        prefs["parlay_stake"] = round(float(prefs["parlay_stake"]), 2)
    prefs["parlay_stake"] = max(0.0, min(10_000.0, float(prefs["parlay_stake"])))
    if prefs["parlay_stake"] >= float(prefs["bankroll"]):
        prefs["parlay_stake"] = max(0.0, float(prefs["bankroll"]) - 1.0)

    prefs["min_ev_pct"] = _coerce_int(raw.get("min_ev_pct"), DEFAULT_NFL_PREFS["min_ev_pct"], 0, 100)
    sizing = raw.get("sizing_method")
    if sizing in ("growth", "equal"):
        prefs["sizing_method"] = sizing
    else:
        prefs["sizing_method"] = DEFAULT_NFL_PREFS["sizing_method"]

    prefs["diversify"] = _coerce_bool(raw.get("diversify"), DEFAULT_NFL_PREFS["diversify"])
    prefs["dk_mode"] = _coerce_bool(raw.get("dk_mode"), DEFAULT_NFL_PREFS["dk_mode"])
    prefs["whole_dollars"] = _coerce_bool(
        raw.get("whole_dollars"), DEFAULT_NFL_PREFS["whole_dollars"]
    )

    slate_scope = raw.get("slate_scope")
    if slate_scope in ("week", "today"):
        prefs["slate_scope"] = slate_scope
    else:
        prefs["slate_scope"] = DEFAULT_NFL_PREFS["slate_scope"]

    prefs["skip_questionable_qb"] = _coerce_bool(
        raw.get("skip_questionable_qb"), DEFAULT_NFL_PREFS["skip_questionable_qb"]
    )
    return prefs


def load_prefs(path: Optional[str] = None) -> Dict[str, Any]:
    """Load prefs from JSON file, returning defaults if missing/corrupt."""
    p = path or PREFS_PATH
    if not os.path.exists(p):
        return normalize_prefs({})
    try:
        with open(p, "r", encoding="utf-8") as f:
            data = json.load(f)
    except Exception:
        return normalize_prefs({})
    return normalize_prefs(data if isinstance(data, dict) else {})


def save_prefs(prefs: Dict[str, Any], path: Optional[str] = None) -> str:
    """Atomically write prefs JSON. Ignores unknown keys. Returns the path."""
    p = path or PREFS_PATH
    os.makedirs(os.path.dirname(p) or ".", exist_ok=True)
    normalized = normalize_prefs(prefs)
    # Keep only known keys
    out = {k: normalized[k] for k in DEFAULT_PREFS.keys()}

    # Preserve existing "nfl" sub-dict if present on disk (multi-sport support)
    if os.path.exists(p):
        try:
            with open(p, "r", encoding="utf-8") as f:
                existing = json.load(f)
            if isinstance(existing, dict) and isinstance(existing.get("nfl"), dict):
                out["nfl"] = normalize_nfl_prefs(existing["nfl"])
        except Exception:
            pass

    dirn = os.path.dirname(p) or "."
    fd, tmp = tempfile.mkstemp(prefix=".prefs_", suffix=".json", dir=dirn)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            json.dump(out, f, indent=2)
            f.write("\n")
        os.replace(tmp, p)
    finally:
        try:
            if os.path.exists(tmp):
                os.remove(tmp)
        except Exception:
            pass
    return p


def load_sport_prefs(sport: str = "nba", path: Optional[str] = None) -> Dict[str, Any]:
    """Load prefs for a specific sport. NBA uses top-level keys, NFL uses 'nfl' sub-dict."""
    p = path or PREFS_PATH
    sport = (sport or "nba").strip().lower()
    if sport == "nfl":
        if not os.path.exists(p):
            return normalize_nfl_prefs({})
        try:
            with open(p, "r", encoding="utf-8") as f:
                data = json.load(f)
        except Exception:
            return normalize_nfl_prefs({})
        if not isinstance(data, dict):
            return normalize_nfl_prefs({})
        return normalize_nfl_prefs(data.get("nfl") if isinstance(data.get("nfl"), dict) else {})
    # Default: NBA
    return load_prefs(p)


def save_sport_prefs(sport: str, prefs: Dict[str, Any], path: Optional[str] = None) -> str:
    """Save prefs for a specific sport, preserving the other sport's prefs."""
    p = path or PREFS_PATH
    sport = str(sport or "nba").strip().lower()
    if sport not in ("nba", "nfl"):
        raise ValueError(f"Unsupported sport: {sport!r}")
    os.makedirs(os.path.dirname(p) or ".", exist_ok=True)

    # Load existing full file to preserve the other sport's data
    existing: Dict[str, Any] = {}
    if os.path.exists(p):
        try:
            with open(p, "r", encoding="utf-8") as f:
                existing = json.load(f)
            if not isinstance(existing, dict):
                existing = {}
        except Exception:
            existing = {}

    if sport == "nfl":
        # Preserve NBA top-level keys, update nfl sub-dict
        nba_out = {k: normalize_prefs(existing)[k] for k in DEFAULT_PREFS.keys()}
        out = dict(nba_out)
        out["nfl"] = normalize_nfl_prefs(prefs)
    else:
        # Save NBA top-level keys, preserve existing nfl sub-dict
        normalized = normalize_prefs(prefs)
        out = {k: normalized[k] for k in DEFAULT_PREFS.keys()}
        if isinstance(existing.get("nfl"), dict):
            out["nfl"] = normalize_nfl_prefs(existing["nfl"])

    dirn = os.path.dirname(p) or "."
    fd, tmp = tempfile.mkstemp(prefix=".prefs_", suffix=".json", dir=dirn)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            json.dump(out, f, indent=2)
            f.write("\n")
        os.replace(tmp, p)
    finally:
        try:
            if os.path.exists(tmp):
                os.remove(tmp)
        except Exception:
            pass
    return p
