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


def _normalize_shared(raw: Dict[str, Any], defaults: Dict[str, Any], max_bankroll: int) -> Dict[str, Any]:
    """Defaults plus the validated keys that both sports share."""
    prefs: Dict[str, Any] = dict(defaults)
    prefs["bankroll"] = _coerce_int(raw.get("bankroll"), defaults["bankroll"], 20, max_bankroll)
    prefs["n_picks"] = _coerce_int(raw.get("n_picks"), defaults["n_picks"], 2, 8)
    prefs["parlay_stake"] = _coerce_float(
        raw.get("parlay_stake"), float(defaults["parlay_stake"]), 0.0, 10_000.0
    )
    # DraftKings Predictions takes whole dollars for the parlay kicker; in cents mode
    # the UI allows cents, so keep them (rounded to the cent).
    if _coerce_bool(raw.get("whole_dollars"), defaults["whole_dollars"]):
        prefs["parlay_stake"] = _round_half_up(float(prefs["parlay_stake"]))
    else:
        prefs["parlay_stake"] = round(float(prefs["parlay_stake"]), 2)
    if prefs["parlay_stake"] >= float(prefs["bankroll"]):
        prefs["parlay_stake"] = max(0.0, float(prefs["bankroll"]) - 1.0)

    prefs["min_ev_pct"] = _coerce_int(raw.get("min_ev_pct"), defaults["min_ev_pct"], 0, 100)
    sizing = raw.get("sizing_method")
    if sizing in ("growth", "equal"):
        prefs["sizing_method"] = sizing

    for key in ("diversify", "whole_dollars"):
        prefs[key] = _coerce_bool(raw.get(key), defaults[key])
    return prefs


def normalize_prefs(raw: Optional[Dict[str, Any]]) -> Dict[str, Any]:
    """Return a prefs dict with defaults applied, validated/clamped."""
    raw = raw if isinstance(raw, dict) else {}
    prefs = _normalize_shared(raw, DEFAULT_PREFS, 200)
    for key in ("parlay_enabled", "dk_mode"):
        prefs[key] = _coerce_bool(raw.get(key), DEFAULT_PREFS[key])
    for key in ("max_props", "max_teams"):
        prefs[key] = _coerce_int(raw.get(key), DEFAULT_PREFS[key], 0, 8)
    return prefs


def normalize_nfl_prefs(raw: Optional[Dict[str, Any]]) -> Dict[str, Any]:
    """Return an NFL prefs dict with defaults applied, validated/clamped."""
    raw = raw if isinstance(raw, dict) else {}
    prefs = _normalize_shared(raw, DEFAULT_NFL_PREFS, 500)
    slate_scope = raw.get("slate_scope")
    if slate_scope in ("week", "today"):
        prefs["slate_scope"] = slate_scope
    prefs["skip_questionable_qb"] = _coerce_bool(
        raw.get("skip_questionable_qb"), DEFAULT_NFL_PREFS["skip_questionable_qb"]
    )
    return prefs


def _read_prefs(path: str) -> Dict[str, Any]:
    """The saved prefs file as a dict, or {} when missing/corrupt."""
    try:
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
    except Exception:
        return {}
    return data if isinstance(data, dict) else {}


def load_prefs(path: Optional[str] = None) -> Dict[str, Any]:
    """Load prefs from JSON file, returning defaults if missing/corrupt."""
    return normalize_prefs(_read_prefs(path or PREFS_PATH))


def save_prefs(prefs: Dict[str, Any], path: Optional[str] = None) -> str:
    """Atomically write prefs JSON. Ignores unknown keys. Returns the path."""
    return save_sport_prefs("nba", prefs, path)


def load_sport_prefs(sport: str = "nba", path: Optional[str] = None) -> Dict[str, Any]:
    """Load prefs for a specific sport. NBA uses top-level keys, NFL uses 'nfl' sub-dict."""
    p = path or PREFS_PATH
    sport = (sport or "nba").strip().lower()
    if sport == "nfl":
        return normalize_nfl_prefs(_read_prefs(p).get("nfl"))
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
    existing = _read_prefs(p)

    if sport == "nfl":
        # Preserve NBA top-level keys, update nfl sub-dict
        out = normalize_prefs(existing)
        out["nfl"] = normalize_nfl_prefs(prefs)
    else:
        # Save NBA top-level keys, preserve existing nfl sub-dict
        out = normalize_prefs(prefs)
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
