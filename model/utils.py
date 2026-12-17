"""
Shared pure utility functions for NBA Betting Model.
Centralizes odds math, market blending, team/player name normalization,
and safe numeric/minute parsing to eliminate cross-module duplication.
"""
import math
import re
import unicodedata
from config import TEAM_NAME_TO_ABBREV, ABBREV_TO_TEAM

_SUFFIX_RE = re.compile(r"\s+(Jr\.?|Sr\.?|II|III|IV|V)$", re.IGNORECASE)
_DNP_VALUES = {"", "0", "00", "00:00", "0:00", "none", "nan"}


def american_to_decimal(american_odds):
    """Convert American odds (e.g., -150, +130) to decimal odds."""
    if american_odds is None or (isinstance(american_odds, float) and math.isnan(american_odds)):
        return None
    if american_odds == 0:
        return None
    return (american_odds / 100) + 1 if american_odds > 0 else (100 / abs(american_odds)) + 1


def american_to_implied_prob(american_odds):
    """Convert American odds to implied probability (0-1)."""
    if american_odds is None or (isinstance(american_odds, float) and math.isnan(american_odds)):
        return None
    if american_odds == 0:
        return None
    if american_odds < 0:
        return abs(american_odds) / (abs(american_odds) + 100)
    return 100 / (american_odds + 100)


def calculate_bet_profit(odds, won, stake=1.0):
    """Calculate net profit/loss for a winning or losing bet at American odds."""
    if not won:
        return -float(stake)
    return float(stake) * (odds / 100 if odds > 0 else 100 / abs(odds))


def blend_with_market(model_prob, market_implied_prob):
    """
    Blend model probability toward market-implied probability.
    Market weight scales linearly with market confidence (15% at 50/50 -> 60% at extremes).
    """
    if not market_implied_prob or market_implied_prob <= 0:
        return model_prob
    market_confidence = abs(market_implied_prob - 0.5) * 2
    market_weight = 0.15 + 0.45 * market_confidence
    return (1 - market_weight) * model_prob + market_weight * market_implied_prob


def blend_game_probs(home_prob, away_prob, home_market_prob, away_market_prob):
    """Blend home/away probabilities with market implied probs and re-normalize to sum to 1."""
    if not (home_market_prob and away_market_prob):
        return home_prob, away_prob
    hb = blend_with_market(home_prob, home_market_prob)
    ab = blend_with_market(away_prob, away_market_prob)
    total = hb + ab
    return (hb / total, ab / total) if total > 0 else (home_prob, away_prob)


def format_odds(odds):
    """Format American odds for display (e.g., '+130', '-110', 'N/A')."""
    if odds is None:
        return "N/A"
    try:
        if math.isnan(odds):
            return "N/A"
    except (TypeError, ValueError):
        pass
    val = int(odds)
    return f"+{val}" if val > 0 else str(val)


def safe_float(val, default=0.0):
    """Safely convert a value (including None/NaN/str) to float."""
    if val is None:
        return float(default)
    try:
        f = float(val)
        return float(default) if math.isnan(f) else f
    except (TypeError, ValueError):
        return float(default)


def team_to_abbrev(team_name):
    """Convert full or variant team name to 3-letter abbreviation."""
    return TEAM_NAME_TO_ABBREV.get(team_name, team_name)


def abbrev_to_team(abbrev):
    """Convert 3-letter abbreviation to canonical full team name."""
    return ABBREV_TO_TEAM.get(abbrev, abbrev)


def normalize_player_name(name):
    """Strip suffixes and diacritics and lowercase for fuzzy player matching."""
    if not name:
        return ""
    cleaned = _SUFFIX_RE.sub("", str(name))
    ascii_name = unicodedata.normalize("NFKD", cleaned).encode("ASCII", "ignore").decode("ASCII")
    return ascii_name.lower().strip()


def is_valid_minutes(min_val):
    """Return True if a box-score minutes value represents actual playing time (> 0 min)."""
    if min_val is None:
        return False
    s = str(min_val).strip().lower()
    if s in _DNP_VALUES:
        return False
    return parse_minutes(min_val) > 0.0


def parse_minutes(min_val):
    """Parse NBA minutes ('MM:SS', numeric string, or float) to decimal minutes."""
    if min_val is None:
        return 0.0
    if isinstance(min_val, str) and ":" in min_val:
        parts = min_val.split(":")
        try:
            return int(parts[0]) + int(parts[1]) / 60.0 if len(parts) == 2 else 0.0
        except ValueError:
            return 0.0
    return safe_float(min_val, 0.0)
