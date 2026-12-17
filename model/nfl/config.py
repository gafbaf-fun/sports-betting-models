"""
NFL-specific constants: canonical teams (nflverse abbreviations), stadiums,
divisions, positional injury weights, and Consensus Gate configuration.

Canonical abbreviations follow nflverse:
    ARI ATL BAL BUF CAR CHI CIN CLE DAL DEN DET GB HOU IND JAX KC
    LA LAC LV MIA MIN NE NO NYG NYJ PHI PIT SEA SF TB TEN WAS
"""
import math
from collections import namedtuple

# ---------------------------------------------------------------------------
# Teams
# ---------------------------------------------------------------------------
NFL_TEAMS = (
    "ARI", "ATL", "BAL", "BUF", "CAR", "CHI", "CIN", "CLE",
    "DAL", "DEN", "DET", "GB", "HOU", "IND", "JAX", "KC",
    "LA", "LAC", "LV", "MIA", "MIN", "NE", "NO", "NYG",
    "NYJ", "PHI", "PIT", "SEA", "SF", "TB", "TEN", "WAS",
)

# Canonical abbrev -> current full team name
NFL_ABBREV_TO_TEAM = {
    "ARI": "Arizona Cardinals",
    "ATL": "Atlanta Falcons",
    "BAL": "Baltimore Ravens",
    "BUF": "Buffalo Bills",
    "CAR": "Carolina Panthers",
    "CHI": "Chicago Bears",
    "CIN": "Cincinnati Bengals",
    "CLE": "Cleveland Browns",
    "DAL": "Dallas Cowboys",
    "DEN": "Denver Broncos",
    "DET": "Detroit Lions",
    "GB": "Green Bay Packers",
    "HOU": "Houston Texans",
    "IND": "Indianapolis Colts",
    "JAX": "Jacksonville Jaguars",
    "KC": "Kansas City Chiefs",
    "LA": "Los Angeles Rams",
    "LAC": "Los Angeles Chargers",
    "LV": "Las Vegas Raiders",
    "MIA": "Miami Dolphins",
    "MIN": "Minnesota Vikings",
    "NE": "New England Patriots",
    "NO": "New Orleans Saints",
    "NYG": "New York Giants",
    "NYJ": "New York Jets",
    "PHI": "Philadelphia Eagles",
    "PIT": "Pittsburgh Steelers",
    "SEA": "Seattle Seahawks",
    "SF": "San Francisco 49ers",
    "TB": "Tampa Bay Buccaneers",
    "TEN": "Tennessee Titans",
    "WAS": "Washington Commanders",
}

# Full team name (current + historical + common variants) -> canonical abbrev
NFL_TEAM_ABBREV_MAP = {
    **{name: abbrev for abbrev, name in NFL_ABBREV_TO_TEAM.items()},
    # Historical names / relocations
    "Washington Football Team": "WAS",
    "Washington Redskins": "WAS",
    "Washington": "WAS",
    "Oakland Raiders": "LV",
    "St. Louis Rams": "LA",
    "St Louis Rams": "LA",
    "San Diego Chargers": "LAC",
    "Houston Oilers": "TEN",
    "Tennessee Oilers": "TEN",
    # Common short spellings
    "LA Rams": "LA",
    "LA Chargers": "LAC",
    "Tampa Bay Bucs": "TB",
    "San Francisco Niners": "SF",
}

# Non-canonical abbreviation (ESPN, PFR, historical) -> canonical abbrev
NFL_ABBREV_ALIASES = {
    "WSH": "WAS",
    "LAR": "LA",
    "JAC": "JAX",
    "OAK": "LV",
    "LVR": "LV",
    "SD": "LAC",
    "SDG": "LAC",
    "STL": "LA",
    "SL": "LA",
    "BLT": "BAL",
    "CLV": "CLE",
    "HST": "HOU",
    "ARZ": "ARI",
    "GNB": "GB",
    "KAN": "KC",
    "NWE": "NE",
    "NOR": "NO",
    "SFO": "SF",
    "TAM": "TB",
}

_NAME_LOOKUP_UPPER = {name.upper(): abbrev for name, abbrev in NFL_TEAM_ABBREV_MAP.items()}


def normalize_nfl_team_abbrev(abbrev):
    """Return the canonical nflverse abbreviation for an abbrev or team name.

    Accepts canonical codes (``"KC"``), ESPN/historical aliases (``"WSH"``,
    ``"LAR"``, ``"OAK"``...), and full team names (``"Oakland Raiders"``).
    Case/whitespace insensitive. Returns ``None`` when unrecognized.
    """
    if abbrev is None:
        return None
    key = str(abbrev).strip().upper()
    if not key:
        return None
    if key in NFL_ABBREV_TO_TEAM:
        return key
    if key in NFL_ABBREV_ALIASES:
        return NFL_ABBREV_ALIASES[key]
    return _NAME_LOOKUP_UPPER.get(key)


def _require_team(team):
    canon = normalize_nfl_team_abbrev(team)
    if canon is None:
        raise ValueError(f"Unknown NFL team: {team!r}")
    return canon


# ---------------------------------------------------------------------------
# Stadiums
# ---------------------------------------------------------------------------
# tz_offset_et: hours relative to US Eastern (ET=0, CT=-1, MT=-2, PT=-3).
# Arizona does not observe DST: it matches PT (-3) in Sep-early Nov and MT (-2)
# afterward; we use -2 (majority of late-season/playoff games).
Stadium = namedtuple("Stadium", ["roof_type", "altitude_ft", "lat", "lon", "tz_offset_et"])

ROOF_TYPES = ("dome", "retractable", "outdoors")

NFL_STADIUMS = {
    "ARI": Stadium("retractable", 1070, 33.5276, -112.2626, -2),  # State Farm Stadium
    "ATL": Stadium("retractable", 1050, 33.7554, -84.4008, 0),    # Mercedes-Benz Stadium
    "BAL": Stadium("outdoors", 50, 39.2780, -76.6227, 0),         # M&T Bank Stadium
    "BUF": Stadium("outdoors", 640, 42.7738, -78.7870, 0),        # Highmark Stadium
    "CAR": Stadium("outdoors", 750, 35.2258, -80.8528, 0),        # Bank of America Stadium
    "CHI": Stadium("outdoors", 600, 41.8623, -87.6167, -1),       # Soldier Field
    "CIN": Stadium("outdoors", 490, 39.0955, -84.5161, 0),        # Paycor Stadium
    "CLE": Stadium("outdoors", 580, 41.5061, -81.6995, 0),        # Huntington Bank Field
    "DAL": Stadium("retractable", 600, 32.7473, -97.0945, -1),    # AT&T Stadium
    "DEN": Stadium("outdoors", 5280, 39.7439, -105.0201, -2),     # Empower Field at Mile High
    "DET": Stadium("dome", 600, 42.3400, -83.0456, 0),            # Ford Field
    "GB": Stadium("outdoors", 640, 44.5013, -88.0622, -1),        # Lambeau Field
    "HOU": Stadium("retractable", 50, 29.6847, -95.4107, -1),     # NRG Stadium
    "IND": Stadium("retractable", 715, 39.7601, -86.1639, 0),     # Lucas Oil Stadium
    "JAX": Stadium("outdoors", 15, 30.3239, -81.6373, 0),         # EverBank Stadium
    "KC": Stadium("outdoors", 880, 39.0489, -94.4839, -1),        # GEHA Field at Arrowhead
    "LA": Stadium("dome", 100, 33.9535, -118.3392, -3),           # SoFi Stadium
    "LAC": Stadium("dome", 100, 33.9535, -118.3392, -3),          # SoFi Stadium
    "LV": Stadium("dome", 2000, 36.0909, -115.1833, -3),          # Allegiant Stadium
    "MIA": Stadium("outdoors", 10, 25.9580, -80.2389, 0),         # Hard Rock Stadium
    "MIN": Stadium("dome", 830, 44.9737, -93.2581, -1),           # U.S. Bank Stadium
    "NE": Stadium("outdoors", 290, 42.0909, -71.2643, 0),         # Gillette Stadium
    "NO": Stadium("dome", 10, 29.9511, -90.0812, -1),             # Caesars Superdome
    "NYG": Stadium("outdoors", 10, 40.8135, -74.0745, 0),         # MetLife Stadium
    "NYJ": Stadium("outdoors", 10, 40.8135, -74.0745, 0),         # MetLife Stadium
    "PHI": Stadium("outdoors", 40, 39.9008, -75.1675, 0),         # Lincoln Financial Field
    "PIT": Stadium("outdoors", 730, 40.4468, -80.0158, 0),        # Acrisure Stadium
    "SEA": Stadium("outdoors", 20, 47.5952, -122.3316, -3),       # Lumen Field
    "SF": Stadium("outdoors", 30, 37.4030, -121.9700, -3),        # Levi's Stadium
    "TB": Stadium("outdoors", 30, 27.9759, -82.5033, 0),          # Raymond James Stadium
    "TEN": Stadium("outdoors", 450, 36.1665, -86.7713, -1),       # Nissan Stadium
    "WAS": Stadium("outdoors", 200, 38.9076, -76.8645, 0),        # Northwest Stadium
}

_EARTH_RADIUS_MILES = 3958.8


def haversine_miles(team_a, team_b):
    """Great-circle distance (miles) between two teams' home stadiums."""
    a = NFL_STADIUMS[_require_team(team_a)]
    b = NFL_STADIUMS[_require_team(team_b)]
    lat1, lon1, lat2, lon2 = map(math.radians, (a.lat, a.lon, b.lat, b.lon))
    dlat, dlon = lat2 - lat1, lon2 - lon1
    h = math.sin(dlat / 2) ** 2 + math.cos(lat1) * math.cos(lat2) * math.sin(dlon / 2) ** 2
    return 2 * _EARTH_RADIUS_MILES * math.asin(min(1.0, math.sqrt(h)))


def timezone_diff(away_team, home_team):
    """Hours the away team shifts to play at the home stadium (home tz - away tz).

    Positive = away team travels east (e.g., SF at NYJ -> +3, an early body-clock
    kickoff for the West Coast team); negative = travels west.
    """
    away = NFL_STADIUMS[_require_team(away_team)]
    home = NFL_STADIUMS[_require_team(home_team)]
    return home.tz_offset_et - away.tz_offset_et


# ---------------------------------------------------------------------------
# Divisions
# ---------------------------------------------------------------------------
_DIVISION_MEMBERS = {
    ("AFC", "East"): ("BUF", "MIA", "NE", "NYJ"),
    ("AFC", "North"): ("BAL", "CIN", "CLE", "PIT"),
    ("AFC", "South"): ("HOU", "IND", "JAX", "TEN"),
    ("AFC", "West"): ("DEN", "KC", "LAC", "LV"),
    ("NFC", "East"): ("DAL", "NYG", "PHI", "WAS"),
    ("NFC", "North"): ("CHI", "DET", "GB", "MIN"),
    ("NFC", "South"): ("ATL", "CAR", "NO", "TB"),
    ("NFC", "West"): ("ARI", "LA", "SEA", "SF"),
}

# team -> (conference, division)
NFL_DIVISIONS = {
    team: conf_div for conf_div, teams in _DIVISION_MEMBERS.items() for team in teams
}


def is_divisional_matchup(team_a, team_b):
    """True if both teams play in the same division (aliases accepted)."""
    a, b = normalize_nfl_team_abbrev(team_a), normalize_nfl_team_abbrev(team_b)
    if a is None or b is None or a == b:
        return False
    return NFL_DIVISIONS[a] == NFL_DIVISIONS[b]


def is_conference_matchup(team_a, team_b):
    """True if both teams play in the same conference."""
    a, b = normalize_nfl_team_abbrev(team_a), normalize_nfl_team_abbrev(team_b)
    if a is None or b is None or a == b:
        return False
    return NFL_DIVISIONS[a][0] == NFL_DIVISIONS[b][0]


# ---------------------------------------------------------------------------
# Positional injury importance (non-QB; QBs are modeled explicitly via EPA)
# ---------------------------------------------------------------------------
# Approximate point-spread impact of losing an average healthy starter at the
# position. Initial priors; refined empirically once injury features are fit.
NFL_POSITION_WEIGHTS = {
    # Offensive line
    "LT": 0.80, "OT": 0.60, "T": 0.60, "RT": 0.50,
    "G": 0.30, "OG": 0.30, "LG": 0.30, "RG": 0.30, "C": 0.35, "OL": 0.35,
    # Skill positions
    "WR": 0.60, "TE": 0.40, "RB": 0.30, "FB": 0.05,
    # Pass rush / defensive line
    "EDGE": 0.70, "DE": 0.60, "OLB": 0.50,
    "DT": 0.40, "DL": 0.40, "NT": 0.30,
    # Back seven
    "CB": 0.55, "S": 0.35, "FS": 0.35, "SS": 0.35, "DB": 0.40,
    "LB": 0.30, "ILB": 0.30, "MLB": 0.30,
    # Specialists
    "K": 0.25, "P": 0.10, "LS": 0.05,
}


def position_weight(position, default=0.10):
    """Return the injury importance weight for a roster position (QB excluded)."""
    if position is None:
        return default
    return NFL_POSITION_WEIGHTS.get(str(position).strip().upper(), default)


# ---------------------------------------------------------------------------
# Consensus Gate configuration
# ---------------------------------------------------------------------------
# Max ratio between model and de-vigged market win probability before a pick is
# treated as a likely data/model error rather than an edge.
NFL_MAX_PROB_DIVERGENCE = 1.45
# Max absolute gap (points) between model fair spread and market spread.
NFL_MAX_SPREAD_DIVERGENCE = 5.5
# Max absolute gap (points) between model total and market total.
NFL_MAX_TOTAL_DIVERGENCE = 7.0
# Extra EV required when on the bad side of a key-number hook (e.g., -3.5, +2.5).
NFL_KEY_NUMBER_BAD_SIDE_BUFFER = 0.015
# First season used for model training (post-2020 rules/scoring environment).
NFL_TRAINING_START_SEASON = 2020
