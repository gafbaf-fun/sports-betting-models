"""
Configuration module for the multi-sport Betting Model (NBA & NFL).

NBA settings are the original top-level symbols (unchanged). NFL settings are
prefixed with ``NFL_``; sport-specific NFL constants (teams, stadiums,
divisions, consensus-gate knobs) live in ``model/nfl/config.py``.
"""
import os
from datetime import datetime
from dotenv import load_dotenv

load_dotenv()

# API Keys
ODDS_API_KEY = os.getenv("ODDS_API_KEY")
BALLDONTLIE_API_KEY = os.getenv("BALLDONTLIE_API_KEY")
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")
GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-4-hydrogen")

# API Endpoints
ODDS_API_BASE_URL = "https://api.the-odds-api.com/v4"
ODDS_API_NBA_ENDPOINT = f"{ODDS_API_BASE_URL}/sports/basketball_nba/odds/"

# Database
DATABASE_PATH = os.path.join(os.path.dirname(__file__), "data", "betting_model.db")

# Model Settings
ROLLING_WINDOW = 5
MIN_GAMES_FOR_PREDICTION = 10

# EV Thresholds
EV_THRESHOLD = 0.0
MONEYLINE_EV_THRESHOLD = 0.03
MONEYLINE_MAX_DIVERGENCE = 1.5
EV_TRACKING_THRESHOLD = 0.10
PLAYER_PROP_EV_THRESHOLD = 0.50

# Tiered dashboard EV thresholds based on historical profitability
EV_THRESHOLDS = {
    'moneyline': 0.08,
    'spread': 0.15,
    'player_prop': {
        'Rebounds': 0.08,
        'Points': 0.12,
        'Assists': 0.12,
        '3-Pointers': 0.12,
    },
}
PROFITABLE_PROP_TYPES = ['Rebounds']

# Update Frequency (in minutes)
UPDATE_INTERVAL_MINUTES = 5


def _get_current_nba_season():
    """Return current NBA season string (e.g., '2025-26'). NBA season runs Oct-June."""
    now = datetime.now()
    year = now.year if now.month >= 10 else now.year - 1
    return f"{year}-{str(year + 1)[-2:]}"


# NBA API Settings
NBA_CURRENT_SEASON = _get_current_nba_season()
NBA_CURRENT_SEASON_YEAR = int(os.getenv("NBA_SEASON_YEAR", NBA_CURRENT_SEASON.split("-")[0]))
NBA_SEASON_TYPE = "Regular Season"

# Odds API Settings
ODDS_REGIONS = "us"
ODDS_MARKETS = "h2h,spreads,totals"
DEFAULT_BOOKMAKER = "DraftKings"
ODDS_SOURCE = os.getenv("ODDS_SOURCE", "espn")  # "espn" (free) or "odds_api"

# AI analyst
ANALYST_PROVIDER = os.getenv("ANALYST_PROVIDER", "opencode_cli")  # "opencode_cli", "openai_compat" or "gemini"
OPENCODE_MODEL = os.getenv("OPENCODE_MODEL", "opencode/deepseek-v4.1-flash-free")
OPENAI_COMPAT_BASE_URL = os.getenv("OPENAI_COMPAT_BASE_URL", "https://openrouter.ai/api/v1")
OPENAI_COMPAT_API_KEY = os.getenv("OPENAI_COMPAT_API_KEY", "")
OPENAI_COMPAT_MODEL = os.getenv("OPENAI_COMPAT_MODEL", "deepseek/deepseek-chat-v3-0324:free")

# Player prop markets
PLAYER_PROP_MAIN_MARKETS = "player_points,player_rebounds,player_assists,player_threes"
PLAYER_PROP_ALTERNATE_MARKETS = (
    "player_points_alternate,player_rebounds_alternate,"
    "player_assists_alternate,player_threes_alternate"
)
PLAYER_PROP_MARKETS = PLAYER_PROP_MAIN_MARKETS

# Prop type mappings (API market key -> display name)
PROP_TYPE_MAP = {
    "player_points": "Points",
    "player_points_alternate": "Points",
    "player_rebounds": "Rebounds",
    "player_rebounds_alternate": "Rebounds",
    "player_assists": "Assists",
    "player_assists_alternate": "Assists",
    "player_threes": "3-Pointers",
    "player_threes_alternate": "3-Pointers",
    "player_blocks": "Blocks",
    "player_steals": "Steals",
    "player_turnovers": "Turnovers",
}

# Prop display name -> box score stat column
PROP_TO_STAT = {
    "Points": "pts",
    "Rebounds": "reb",
    "Assists": "ast",
    "3-Pointers": "fg3m",
    "Blocks": "blk",
    "Steals": "stl",
    "Turnovers": "tov",
}

# Calibration settings
CALIBRATION_MIN_SAMPLES = 20
CALIBRATION_UPDATE_FREQUENCY = 10
PROB_BINS = [0.0, 0.35, 0.45, 0.55, 0.65, 0.75, 1.0]

# Model retraining settings
RETRAIN_FREQUENCY_DAYS = 7
RETRAIN_MIN_NEW_GAMES = 50
RETRAIN_LOOKBACK_DAYS = 200

# Team name mappings (NBA API name -> standard abbreviation)
TEAM_ABBREV_MAP = {
    "Atlanta Hawks": "ATL",
    "Boston Celtics": "BOS",
    "Brooklyn Nets": "BKN",
    "Charlotte Hornets": "CHA",
    "Chicago Bulls": "CHI",
    "Cleveland Cavaliers": "CLE",
    "Dallas Mavericks": "DAL",
    "Denver Nuggets": "DEN",
    "Detroit Pistons": "DET",
    "Golden State Warriors": "GSW",
    "Houston Rockets": "HOU",
    "Indiana Pacers": "IND",
    "LA Clippers": "LAC",
    "Los Angeles Lakers": "LAL",
    "Memphis Grizzlies": "MEM",
    "Miami Heat": "MIA",
    "Milwaukee Bucks": "MIL",
    "Minnesota Timberwolves": "MIN",
    "New Orleans Pelicans": "NOP",
    "New York Knicks": "NYK",
    "Oklahoma City Thunder": "OKC",
    "Orlando Magic": "ORL",
    "Philadelphia 76ers": "PHI",
    "Phoenix Suns": "PHX",
    "Portland Trail Blazers": "POR",
    "Sacramento Kings": "SAC",
    "San Antonio Spurs": "SAS",
    "Toronto Raptors": "TOR",
    "Utah Jazz": "UTA",
    "Washington Wizards": "WAS",
}

# Reverse mapping (canonical)
ABBREV_TO_TEAM = {v: k for k, v in TEAM_ABBREV_MAP.items()}

# Extended lookup including Odds API spelling variants
TEAM_NAME_TO_ABBREV = {
    **TEAM_ABBREV_MAP,
    "Los Angeles Clippers": "LAC",
    "LA Lakers": "LAL",
}


# ---------------------------------------------------------------------------
# NFL settings (additive; NBA behavior above is unchanged)
# ---------------------------------------------------------------------------
NFL_DATABASE_PATH = os.path.join(os.path.dirname(__file__), "data", "nfl_model.db")
NFL_CACHE_DIR = os.path.join(os.path.dirname(__file__), "data", "nfl_cache")
NFL_MODEL_DIR = os.path.join(os.path.dirname(__file__), "data", "models", "nfl")


def _get_current_nfl_season():
    """Return current NFL season year (e.g., 2026). NFL season runs Sep-Feb."""
    now = datetime.now()
    return now.year if now.month >= 8 else now.year - 1


NFL_CURRENT_SEASON_YEAR = int(os.getenv("NFL_SEASON_YEAR", _get_current_nfl_season()))

# Initial NFL EV thresholds (to be tuned empirically by the Milestone 2
# walk-forward backtest).
NFL_EV_THRESHOLDS = {
    "moneyline": 0.04,
    "spread": 0.04,
    "total": 0.04,
}
