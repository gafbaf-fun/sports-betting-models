"""
Unit tests for model.nfl.espn_odds — 100% mocked HTTP, no live calls.
"""
from __future__ import annotations

import json
import os
import sys
import tempfile
import unittest
from datetime import datetime, timezone
from unittest.mock import patch, MagicMock

import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

# Import after path setup
from model.nfl.espn_odds import (
    ESPN_NFL_BASE,
    ESPN_NFL_CORE_BASE,
    BOOKMAKER,
    PROVIDER_ID,
    SOURCE_LABEL,
    USER_AGENT,
    NFL_ODDS_COLUMNS,
    _SKIP_STATUSES,
    _fetch_json,
    _try_get_json,
    _fetch_many,
    _parse_american,
    _parse_line,
    _utc_iso,
    _event_status_name,
    _extract_week_info,
    _parse_competitors,
    _draftkings_odds,
    _close,
    _parse_matchup_odds,
    _canonical_nfl_week,
    fetch_espn_nfl_scoreboard,
    fetch_espn_nfl_odds,
    _parse_injury_comment,
    fetch_espn_nfl_event_details,
    _parse_injuries_from_summary,
    fetch_espn_nfl_injuries,
    _parse_weather_from_scoreboard,
    _parse_weather_from_summary,
    fetch_espn_nfl_weather,
    get_qb_injury_flags,
    fetch_espn_nfl_scores,
)
from model.nfl.config import normalize_nfl_team_abbrev, NFL_ABBREV_TO_TEAM, NFL_STADIUMS
from model.nfl.database import save_odds_snapshots, load_odds_snapshots, create_tables, get_connection


# ──────────────────────────────────────────────────────────────────────────────
# Test fixtures (matching espn_probe_sample.json structure)
# ──────────────────────────────────────────────────────────────────────────────
FIXTURE_SCOREBOARD = {
    "leagues": [{"id": "28", "name": "National Football League"}],
    "season": {"type": 2, "year": 2026},
    "week": {"number": 14, "teamsOnBye": ["DAL", "ARI"]},
    "events": [
        # Event 1: Away favorite (MIN @ NE) - home is NE, away is MIN, spread +4.5 (home dog)
        {
            "id": "401873109",
            "name": "Minnesota Vikings at New England Patriots",
            "date": "2026-12-11T01:15Z",
            "status": {
                "type": {"id": "1", "name": "STATUS_SCHEDULED", "state": "pre", "completed": False}
            },
            "weather": {"displayValue": "Intermittent clouds", "temperature": 36},
            "competitions": [{
                "neutralSite": False,
                "venue": {"id": "3738", "fullName": "Gillette Stadium", "indoor": False},
                "competitors": [
                    {"homeAway": "home", "team": {"abbreviation": "NE", "displayName": "New England Patriots", "id": "17"}, "score": "0"},
                    {"homeAway": "away", "team": {"abbreviation": "MIN", "displayName": "Minnesota Vikings", "id": "16"}, "score": "0"}
                ],
                "odds": [{
                    "provider": {"id": "100", "name": "DraftKings"},
                    "details": "MIN -4.5",
                    "overUnder": 39.5,
                    "spread": 4.5,
                    "homeTeamOdds": {"favorite": False, "underdog": True, "moneyLine": 189, "spreadOdds": -104.0},
                    "awayTeamOdds": {"favorite": True, "underdog": False, "moneyLine": -228, "spreadOdds": -115.0},
                    "moneyline": {
                        "home": {"close": {"odds": "+189"}}, "away": {"close": {"odds": "-228"}}
                    },
                    "pointSpread": {
                        "home": {"close": {"line": "+4.5", "odds": "-104"}},
                        "away": {"close": {"line": "-4.5", "odds": "-115"}}
                    },
                    "total": {
                        "over": {"close": {"line": "o39.5", "odds": "-115"}},
                        "under": {"close": {"line": "u39.5", "odds": "-104"}}
                    }
                }]
            }]
        },
        # Event 2: Home favorite (ATL @ CLE) - home is CLE, away is ATL, spread -3.0 (home fav)
        {
            "id": "401873110",
            "name": "Atlanta Falcons at Cleveland Browns",
            "date": "2026-12-13T18:00Z",
            "status": {
                "type": {"id": "1", "name": "STATUS_SCHEDULED", "state": "pre", "completed": False}
            },
            "weather": {"displayValue": "Rain", "temperature": 51},
            "competitions": [{
                "neutralSite": False,
                "venue": {"id": "3679", "fullName": "Huntington Bank Field", "indoor": False},
                "competitors": [
                    {"homeAway": "home", "team": {"abbreviation": "CLE", "displayName": "Cleveland Browns", "id": "5"}, "score": "0"},
                    {"homeAway": "away", "team": {"abbreviation": "ATL", "displayName": "Atlanta Falcons", "id": "1"}, "score": "0"}
                ],
                "odds": [{
                    "provider": {"id": "100", "name": "DraftKings"},
                    "details": "CLE -3",
                    "overUnder": 35.5,
                    "spread": -3.0,
                    "homeTeamOdds": {"favorite": True, "underdog": False, "moneyLine": -178, "spreadOdds": -121.0},
                    "awayTeamOdds": {"favorite": False, "underdog": True, "moneyLine": 150, "spreadOdds": 101.0},
                    "moneyline": {
                        "home": {"close": {"odds": "-178"}}, "away": {"close": {"odds": "+150"}}
                    },
                    "pointSpread": {
                        "home": {"close": {"line": "-3", "odds": "-121"}},
                        "away": {"close": {"line": "+3", "odds": "+101"}}
                    },
                    "total": {
                        "over": {"close": {"line": "o35.5", "odds": "-113"}},
                        "under": {"close": {"line": "u35.5", "odds": "-106"}}
                    }
                }]
            }]
        },
        # Event 3: Reversed competitor order (home at index 1)
        {
            "id": "401873111",
            "name": "Los Angeles Rams at San Francisco 49ers",
            "date": "2026-12-14T20:00Z",
            "status": {
                "type": {"id": "1", "name": "STATUS_SCHEDULED", "state": "pre", "completed": False}
            },
            "competitions": [{
                "neutralSite": False,
                "venue": {"id": "3740", "fullName": "Levi's Stadium", "indoor": False},
                "competitors": [
                    {"homeAway": "away", "team": {"abbreviation": "LAR", "displayName": "Los Angeles Rams", "id": "13"}, "score": "0"},
                    {"homeAway": "home", "team": {"abbreviation": "SF", "displayName": "San Francisco 49ers", "id": "25"}, "score": "0"}
                ],
                "odds": [{
                    "provider": {"id": "100", "name": "DraftKings"},
                    "details": "SF -6.5",
                    "overUnder": 44.5,
                    "spread": -6.5,
                    "homeTeamOdds": {"favorite": True, "underdog": False, "moneyLine": -275, "spreadOdds": -110.0},
                    "awayTeamOdds": {"favorite": False, "underdog": True, "moneyLine": 220, "spreadOdds": -110.0},
                    "moneyline": {"home": {"close": {"odds": "-275"}}, "away": {"close": {"odds": "+220"}}},
                    "pointSpread": {"home": {"close": {"line": "-6.5", "odds": "-110"}}, "away": {"close": {"line": "+6.5", "odds": "-110"}}},
                    "total": {"over": {"close": {"line": "o44.5", "odds": "-110"}}, "under": {"close": {"line": "u44.5", "odds": "-110"}}}
                }]
            }]
        },
        # Event 4: Completed game (should be skipped by default)
        {
            "id": "401873112",
            "name": "Kansas City Chiefs at Buffalo Bills",
            "date": "2026-12-08T18:00Z",
            "status": {
                "type": {"id": "3", "name": "STATUS_FINAL", "state": "post", "completed": True}
            },
            "competitions": [{
                "competitors": [
                    {"homeAway": "home", "team": {"abbreviation": "BUF", "displayName": "Buffalo Bills", "id": "2"}, "score": "24"},
                    {"homeAway": "away", "team": {"abbreviation": "KC", "displayName": "Kansas City Chiefs", "id": "12"}, "score": "20"}
                ],
                "odds": [{
                    "provider": {"id": "100", "name": "DraftKings"},
                    "details": "BUF -2.5",
                    "overUnder": 47.5,
                    "spread": -2.5,
                    "moneyline": {"home": {"close": {"odds": "-135"}}, "away": {"close": {"odds": "+115"}}},
                    "pointSpread": {"home": {"close": {"line": "-2.5", "odds": "-110"}}, "away": {"close": {"line": "+2.5", "odds": "-110"}}},
                    "total": {"over": {"close": {"line": "o47.5", "odds": "-110"}}, "under": {"close": {"line": "u47.5", "odds": "-110"}}}
                }]
            }]
        },
        # Event 5: Dome game (indoor)
        {
            "id": "401873113",
            "name": "Detroit Lions at Minnesota Vikings",
            "date": "2026-12-15T01:00Z",
            "status": {
                "type": {"id": "1", "name": "STATUS_SCHEDULED", "state": "pre", "completed": False}
            },
            "weather": {"displayValue": "Snow", "temperature": 20},
            "competitions": [{
                "neutralSite": False,
                "venue": {"id": "3742", "fullName": "U.S. Bank Stadium", "indoor": True},
                "competitors": [
                    {"homeAway": "home", "team": {"abbreviation": "MIN", "displayName": "Minnesota Vikings", "id": "16"}, "score": "0"},
                    {"homeAway": "away", "team": {"abbreviation": "DET", "displayName": "Detroit Lions", "id": "11"}, "score": "0"}
                ],
                "odds": [{
                    "provider": {"id": "100", "name": "DraftKings"},
                    "details": "MIN -3",
                    "overUnder": 48.5,
                    "spread": -3.0,
                    "moneyline": {"home": {"close": {"odds": "-160"}}, "away": {"close": {"odds": "+135"}}},
                    "pointSpread": {"home": {"close": {"line": "-3", "odds": "-110"}}, "away": {"close": {"line": "+3", "odds": "-110"}}},
                    "total": {"over": {"close": {"line": "o48.5", "odds": "-110"}}, "under": {"close": {"line": "u48.5", "odds": "-110"}}}
                }]
            }]
        }
    ]
}

FIXTURE_SUMMARY_INJURIES = {
    "injuries": [
        {
            "team": {"abbreviation": "NE", "id": "17"},
            "injuries": [
                {
                    "status": "Out",
                    "date": "2026-12-09T19:52Z",
                    "athlete": {"id": "4431452", "displayName": "Drake Maye", "position": {"abbreviation": "QB"}},
                    "type": {"id": "4", "name": "INJURY_STATUS_OUT"},
                    "details": {"type": "Lower Leg", "location": "Leg", "detail": "Fracture", "side": "Right", "returnDate": "2027-01-03"}
                },
                {
                    "status": "Questionable",
                    "date": "2026-12-09T19:52Z",
                    "athlete": {"id": "4047646", "displayName": "A.J. Brown", "position": {"abbreviation": "WR"}},
                    "type": {"id": "5", "name": "INJURY_STATUS_IR"},
                    "details": {"type": "Knee", "location": "Knee", "detail": "Sprain", "side": "Left"}
                }
            ]
        },
        {
            "team": {"abbreviation": "MIN", "id": "16"},
            "injuries": [
                {
                    "status": "Doubtful",
                    "date": "2026-12-09T19:52Z",
                    "athlete": {"id": "12345", "displayName": "Sam Darnold", "position": {"abbreviation": "QB"}},
                    "details": {"detail": "Concussion protocol"}
                }
            ]
        }
    ],
    "gameInfo": {
        "venue": {"fullName": "Gillette Stadium", "grass": False},
        "weather": {"temperature": 36, "gust": 6, "precipitation": 7, "displayValue": "Intermittent clouds"}
    }
}

FIXTURE_SUMMARY_DOME = {
    "gameInfo": {
        "venue": {"fullName": "U.S. Bank Stadium", "grass": True},
        "weather": {"temperature": 20, "gust": 15, "precipitation": 50, "displayValue": "Snow"}
    }
}

# Postseason fixtures (2025 season, 18-week regular season)
FIXTURE_POSTSEASON_2025_WC = {
    "leagues": [{"id": "28", "name": "National Football League"}],
    "season": {"type": 3, "year": 2025},
    "week": {"number": 1},
    "events": [
        {
            "id": "500000001",
            "name": "Los Angeles Chargers at Houston Texans",
            "date": "2026-01-11T21:30Z",
            "status": {"type": {"id": "1", "name": "STATUS_SCHEDULED", "state": "pre", "completed": False}},
            "competitions": [{
                "neutralSite": False,
                "venue": {"id": "3742", "fullName": "NRG Stadium", "indoor": False},
                "competitors": [
                    {"homeAway": "home", "team": {"abbreviation": "HOU", "displayName": "Houston Texans", "id": "18"}, "score": "0"},
                    {"homeAway": "away", "team": {"abbreviation": "LAC", "displayName": "Los Angeles Chargers", "id": "14"}, "score": "0"}
                ],
                "odds": [{
                    "provider": {"id": "100", "name": "DraftKings"},
                    "details": "HOU -2.5",
                    "overUnder": 41.5,
                    "spread": -2.5,
                    "moneyline": {"home": {"close": {"odds": "-145"}}, "away": {"close": {"odds": "+125"}}},
                    "pointSpread": {"home": {"close": {"line": "-2.5", "odds": "-110"}}, "away": {"close": {"line": "+2.5", "odds": "-110"}}},
                    "total": {"over": {"close": {"line": "o41.5", "odds": "-110"}}, "under": {"close": {"line": "u41.5", "odds": "-110"}}}
                }]
            }]
        },
        {
            "id": "500000002",
            "name": "Los Angeles Rams at Minnesota Vikings",
            "date": "2026-01-12T01:00Z",
            "status": {"type": {"id": "1", "name": "STATUS_SCHEDULED", "state": "pre", "completed": False}},
            "competitions": [{
                "neutralSite": False,
                "venue": {"id": "3743", "fullName": "U.S. Bank Stadium", "indoor": True},
                "competitors": [
                    {"homeAway": "home", "team": {"abbreviation": "MIN", "displayName": "Minnesota Vikings", "id": "16"}, "score": "0"},
                    {"homeAway": "away", "team": {"abbreviation": "LAR", "displayName": "Los Angeles Rams", "id": "13"}, "score": "0"}
                ],
                "odds": [{
                    "provider": {"id": "100", "name": "DraftKings"},
                    "details": "MIN -3",
                    "overUnder": 43.5,
                    "spread": -3.0,
                    "moneyline": {"home": {"close": {"odds": "-155"}}, "away": {"close": {"odds": "+130"}}},
                    "pointSpread": {"home": {"close": {"line": "-3", "odds": "-110"}}, "away": {"close": {"line": "+3", "odds": "-110"}}},
                    "total": {"over": {"close": {"line": "o43.5", "odds": "-110"}}, "under": {"close": {"line": "u43.5", "odds": "-110"}}}
                }]
            }]
        }
    ]
}

FIXTURE_POSTSEASON_2025_SB = {
    "leagues": [{"id": "28", "name": "National Football League"}],
    "season": {"type": 3, "year": 2025},
    "week": {"number": 5},
    "events": [
        {
            "id": "500000010",
            "name": "Kansas City Chiefs at Philadelphia Eagles",
            "date": "2026-02-09T23:30Z",
            "status": {"type": {"id": "1", "name": "STATUS_SCHEDULED", "state": "pre", "completed": False}},
            "competitions": [{
                "neutralSite": True,
                "venue": {"id": "3750", "fullName": "Caesars Superdome", "indoor": True},
                "competitors": [
                    {"homeAway": "home", "team": {"abbreviation": "PHI", "displayName": "Philadelphia Eagles", "id": "21"}, "score": "0"},
                    {"homeAway": "away", "team": {"abbreviation": "KC", "displayName": "Kansas City Chiefs", "id": "12"}, "score": "0"}
                ],
                "odds": [{
                    "provider": {"id": "100", "name": "DraftKings"},
                    "details": "PHI -1.5",
                    "overUnder": 48.5,
                    "spread": -1.5,
                    "moneyline": {"home": {"close": {"odds": "-125"}}, "away": {"close": {"odds": "+105"}}},
                    "pointSpread": {"home": {"close": {"line": "-1.5", "odds": "-110"}}, "away": {"close": {"line": "+1.5", "odds": "-110"}}},
                    "total": {"over": {"close": {"line": "o48.5", "odds": "-110"}}, "under": {"close": {"line": "u48.5", "odds": "-110"}}}
                }]
            }]
        }
    ]
}

# 2020 postseason (17-week regular season)
FIXTURE_POSTSEASON_2020_WC = {
    "leagues": [{"id": "28", "name": "National Football League"}],
    "season": {"type": 3, "year": 2020},
    "week": {"number": 1},
    "events": [
        {
            "id": "400000001",
            "name": "Baltimore Ravens at Tennessee Titans",
            "date": "2021-01-10T18:00Z",
            "status": {"type": {"id": "1", "name": "STATUS_SCHEDULED", "state": "pre", "completed": False}},
            "competitions": [{
                "neutralSite": False,
                "venue": {"id": "3730", "fullName": "Nissan Stadium", "indoor": False},
                "competitors": [
                    {"homeAway": "home", "team": {"abbreviation": "TEN", "displayName": "Tennessee Titans", "id": "10"}, "score": "0"},
                    {"homeAway": "away", "team": {"abbreviation": "BAL", "displayName": "Baltimore Ravens", "id": "3"}, "score": "0"}
                ],
                "odds": [{
                    "provider": {"id": "100", "name": "DraftKings"},
                    "details": "TEN -3.5",
                    "overUnder": 50.5,
                    "spread": -3.5,
                    "moneyline": {"home": {"close": {"odds": "-185"}}, "away": {"close": {"odds": "+155"}}},
                    "pointSpread": {"home": {"close": {"line": "-3.5", "odds": "-110"}}, "away": {"close": {"line": "+3.5", "odds": "-110"}}},
                    "total": {"over": {"close": {"line": "o50.5", "odds": "-110"}}, "under": {"close": {"line": "u50.5", "odds": "-110"}}}
                }]
            }]
        }
    ]
}

# Pro Bowl fixture (should be skipped)
FIXTURE_PROBOWL_2025 = {
    "leagues": [{"id": "28", "name": "National Football League"}],
    "season": {"type": 3, "year": 2025},
    "week": {"number": 4},
    "events": [
        {
            "id": "500000020",
            "name": "AFC at NFC",
            "date": "2026-02-02T20:00Z",
            "status": {"type": {"id": "1", "name": "STATUS_SCHEDULED", "state": "pre", "completed": False}},
            "competitions": [{
                "neutralSite": True,
                "venue": {"id": "3750", "fullName": "Camping World Stadium", "indoor": False},
                "competitors": [
                    {"homeAway": "home", "team": {"abbreviation": "NFC", "displayName": "NFC", "id": "99"}, "score": "0"},
                    {"homeAway": "away", "team": {"abbreviation": "AFC", "displayName": "AFC", "id": "98"}, "score": "0"}
                ],
                "odds": []
            }]
        }
    ]
}

# Preseason fixture (should be skipped)
FIXTURE_PRESEASON_2025 = {
    "leagues": [{"id": "28", "name": "National Football League"}],
    "season": {"type": 1, "year": 2025},
    "week": {"number": 1},
    "events": [
        {
            "id": "500000030",
            "name": "New England Patriots at New York Giants",
            "date": "2025-08-08T23:00Z",
            "status": {"type": {"id": "1", "name": "STATUS_SCHEDULED", "state": "pre", "completed": False}},
            "competitions": [{
                "neutralSite": False,
                "venue": {"id": "3745", "fullName": "MetLife Stadium", "indoor": False},
                "competitors": [
                    {"homeAway": "home", "team": {"abbreviation": "NYG", "displayName": "New York Giants", "id": "24"}, "score": "0"},
                    {"homeAway": "away", "team": {"abbreviation": "NE", "displayName": "New England Patriots", "id": "17"}, "score": "0"}
                ],
                "odds": [{
                    "provider": {"id": "100", "name": "DraftKings"},
                    "details": "NYG -2.5",
                    "overUnder": 35.5,
                    "spread": -2.5,
                    "moneyline": {"home": {"close": {"odds": "-145"}}, "away": {"close": {"odds": "+125"}}},
                    "pointSpread": {"home": {"close": {"line": "-2.5", "odds": "-110"}}, "away": {"close": {"line": "+2.5", "odds": "-110"}}},
                    "total": {"over": {"close": {"line": "o35.5", "odds": "-110"}}, "under": {"close": {"line": "u35.5", "odds": "-110"}}}
                }]
            }]
        }
    ]
}

# Weather fixtures for dome fallback testing
FIXTURE_SUMMARY_DET_DOME = {
    "header": {
        "competitions": [{
            "neutralSite": False,
            "competitors": [
                {"homeAway": "home", "team": {"abbreviation": "DET", "displayName": "Detroit Lions", "id": "11"}},
                {"homeAway": "away", "team": {"abbreviation": "GB", "displayName": "Green Bay Packers", "id": "15"}}
            ]
        }]
    },
    "gameInfo": {
        "venue": {"fullName": "Ford Field", "grass": False},
        "weather": {"temperature": 15, "gust": 10, "precipitation": 20, "displayValue": "Snow"}
    }
}

FIXTURE_SUMMARY_LV_DOME = {
    "header": {
        "competitions": [{
            "neutralSite": False,
            "competitors": [
                {"homeAway": "home", "team": {"abbreviation": "LV", "displayName": "Las Vegas Raiders", "id": "19"}},
                {"homeAway": "away", "team": {"abbreviation": "KC", "displayName": "Kansas City Chiefs", "id": "12"}}
            ]
        }]
    },
    "gameInfo": {
        "venue": {"fullName": "Allegiant Stadium", "grass": True},
        "weather": {"temperature": 45, "gust": 5, "precipitation": 0, "displayValue": "Clear"}
    }
}

FIXTURE_SUMMARY_NEUTRAL_SITE = {
    "header": {
        "competitions": [{
            "neutralSite": True,
            "competitors": [
                {"homeAway": "home", "team": {"abbreviation": "KC", "displayName": "Kansas City Chiefs", "id": "12"}},
                {"homeAway": "away", "team": {"abbreviation": "SF", "displayName": "San Francisco 49ers", "id": "25"}}
            ]
        }]
    },
    "gameInfo": {
        "venue": {"fullName": "Allegiant Stadium", "grass": True},
        "weather": {"temperature": 45, "gust": 5, "precipitation": 0, "displayValue": "Clear"}
    }
}

FIXTURE_SUMMARY_OUTDOOR_NO_WEATHER = {
    "header": {
        "competitions": [{
            "neutralSite": False,
            "competitors": [
                {"homeAway": "home", "team": {"abbreviation": "GB", "displayName": "Green Bay Packers", "id": "15"}},
                {"homeAway": "away", "team": {"abbreviation": "CHI", "displayName": "Chicago Bears", "id": "8"}}
            ]
        }]
    },
    "gameInfo": {
        "venue": {"fullName": "Lambeau Field", "grass": True},
        "weather": {}
    }
}


class TestParseHelpers(unittest.TestCase):
    """Test low-level parsing helpers."""

    def test_parse_american(self):
        self.assertEqual(_parse_american("+189"), 189)
        self.assertEqual(_parse_american("-228"), -228)
        self.assertEqual(_parse_american("EVEN"), 100)
        self.assertEqual(_parse_american(189), 189)
        self.assertIsNone(_parse_american(None))
        self.assertIsNone(_parse_american("invalid"))

    def test_parse_line(self):
        self.assertEqual(_parse_line("+4.5"), 4.5)
        self.assertEqual(_parse_line("-3"), -3.0)
        self.assertEqual(_parse_line("PK"), 0.0)
        self.assertEqual(_parse_line("o39.5"), 39.5)
        self.assertEqual(_parse_line("u39.5"), 39.5)
        self.assertIsNone(_parse_line(None))

    def test_utc_iso(self):
        self.assertEqual(_utc_iso("2026-12-11T01:15Z"), "2026-12-11T01:15:00Z")
        self.assertEqual(_utc_iso("2026-12-11T01:15:00+00:00"), "2026-12-11T01:15:00Z")
        self.assertIsNone(_utc_iso(None))

    def test_event_status_name(self):
        event = {"status": {"type": {"name": "STATUS_SCHEDULED"}}}
        self.assertEqual(_event_status_name(event), "STATUS_SCHEDULED")
        event2 = {"competitions": [{"status": {"type": {"name": "STATUS_FINAL"}}}]}
        self.assertEqual(_event_status_name(event2), "STATUS_FINAL")
        self.assertIsNone(_event_status_name({}))

    def test_extract_week_info(self):
        info = _extract_week_info(FIXTURE_SCOREBOARD)
        self.assertEqual(info["season"], 2026)
        self.assertEqual(info["season_type"], 2)
        self.assertEqual(info["week"], 14)
        self.assertEqual(info["teams_on_bye"], ["DAL", "ARI"])

    def test_parse_competitors(self):
        comp = FIXTURE_SCOREBOARD["events"][0]["competitions"][0]
        home, away = _parse_competitors(comp)
        self.assertEqual(home["abbrev"], "NE")
        self.assertEqual(away["abbrev"], "MIN")

    def test_parse_competitors_reversed_order(self):
        """Home at index 1 should still parse correctly."""
        comp = FIXTURE_SCOREBOARD["events"][2]["competitions"][0]
        home, away = _parse_competitors(comp)
        self.assertEqual(home["abbrev"], "SF")
        self.assertEqual(away["abbrev"], "LA")  # ESPN uses LAR, normalized to LA

    def test_draftkings_odds(self):
        comp = FIXTURE_SCOREBOARD["events"][0]["competitions"][0]
        odds = _draftkings_odds(comp)
        self.assertIsNotNone(odds)
        self.assertEqual(odds["provider"]["id"], "100")

    def test_close(self):
        odds = FIXTURE_SCOREBOARD["events"][0]["competitions"][0]["odds"][0]
        close = _close(odds, "moneyline", "home")
        self.assertEqual(close.get("odds"), "+189")


class TestScoreboard(unittest.TestCase):
    """Test scoreboard fetching and week info."""

    @patch("model.nfl.espn_odds._fetch_json")
    def test_fetch_espn_nfl_scoreboard_no_params(self, mock_fetch):
        mock_fetch.return_value = FIXTURE_SCOREBOARD
        board = fetch_espn_nfl_scoreboard()
        self.assertEqual(board["season"]["year"], 2026)
        mock_fetch.assert_called_once_with(f"{ESPN_NFL_BASE}/scoreboard")

    @patch("model.nfl.espn_odds._fetch_json")
    def test_fetch_espn_nfl_scoreboard_with_params(self, mock_fetch):
        mock_fetch.return_value = FIXTURE_SCOREBOARD
        board = fetch_espn_nfl_scoreboard(season=2026, week=14, season_type=2)
        self.assertEqual(board["season"]["year"], 2026)
        # Verify URL has query params
        called_url = mock_fetch.call_args[0][0]
        self.assertIn("dates=2026", called_url)
        self.assertIn("seasontype=2", called_url)
        self.assertIn("week=14", called_url)


class TestOddsParsing(unittest.TestCase):
    """Test DraftKings odds parsing for all market types."""

    def test_parse_matchup_odds_away_favorite(self):
        """Event 1: MIN @ NE, MIN favored by 4.5 (home spread = +4.5)."""
        event = FIXTURE_SCOREBOARD["events"][0]
        rows = _parse_matchup_odds(event, season=2026, week=14, season_type=2, include_completed=False)
        self.assertEqual(len(rows), 3)  # h2h, spreads, totals

        # Check game_id format
        self.assertEqual(rows[0]["game_id"], "2026_14_MIN_NE")
        self.assertEqual(rows[0]["espn_event_id"], "401873109")
        self.assertEqual(rows[0]["home_team"], "NE")
        self.assertEqual(rows[0]["away_team"], "MIN")

        # Find each market type
        h2h = next(r for r in rows if r["market_type"] == "h2h")
        spr = next(r for r in rows if r["market_type"] == "spreads")
        tot = next(r for r in rows if r["market_type"] == "totals")

        # Moneyline: home +189, away -228
        self.assertEqual(h2h["home_price"], 189)
        self.assertEqual(h2h["away_price"], -228)

        # Spread: home +4.5 (home dog), home_price -104, away_price -115
        self.assertEqual(spr["spread_point"], 4.5)
        self.assertEqual(spr["home_price"], -104)
        self.assertEqual(spr["away_price"], -115)

        # Totals: 39.5, over -115, under -104
        self.assertEqual(tot["total_point"], 39.5)
        self.assertEqual(tot["home_price"], -115)  # over
        self.assertEqual(tot["away_price"], -104)  # under

    def test_parse_matchup_odds_home_favorite(self):
        """Event 2: ATL @ CLE, CLE favored by 3 (home spread = -3.0)."""
        event = FIXTURE_SCOREBOARD["events"][1]
        rows = _parse_matchup_odds(event, season=2026, week=14, season_type=2, include_completed=False)
        spr = next(r for r in rows if r["market_type"] == "spreads")
        self.assertEqual(spr["spread_point"], -3.0)
        self.assertEqual(spr["home_price"], -121)
        self.assertEqual(spr["away_price"], 101)

    def test_parse_matchup_odds_reversed_competitors(self):
        """Event 3: Competitors reversed (home at index 1)."""
        event = FIXTURE_SCOREBOARD["events"][2]
        rows = _parse_matchup_odds(event, season=2026, week=14, season_type=2, include_completed=False)
        self.assertEqual(len(rows), 3)
        # Should correctly identify SF as home, LAR (normalized to LA) as away
        self.assertEqual(rows[0]["home_team"], "SF")
        self.assertEqual(rows[0]["away_team"], "LA")  # LAR -> LA normalization
        spr = next(r for r in rows if r["market_type"] == "spreads")
        self.assertEqual(spr["spread_point"], -6.5)  # SF favored by 6.5

    def test_parse_matchup_odds_completed_skipped_by_default(self):
        """Event 4: Completed game should be skipped unless include_completed=True."""
        event = FIXTURE_SCOREBOARD["events"][3]
        rows_default = _parse_matchup_odds(event, season=2026, week=14, season_type=2, include_completed=False)
        self.assertEqual(len(rows_default), 0)
        rows_included = _parse_matchup_odds(event, season=2026, week=14, season_type=2, include_completed=True)
        self.assertEqual(len(rows_included), 3)

    def test_parse_matchup_odds_dome_indoor(self):
        """Event 5: Indoor game should have indoor=True."""
        event = FIXTURE_SCOREBOARD["events"][4]
        rows = _parse_matchup_odds(event, season=2026, week=14, season_type=2, include_completed=False)
        self.assertTrue(all(r["indoor"] for r in rows))
        self.assertEqual(rows[0]["venue_name"], "U.S. Bank Stadium")


class TestFetchOdds(unittest.TestCase):
    """Test fetch_espn_nfl_odds end-to-end with mocked HTTP."""

    @patch("model.nfl.espn_odds._fetch_json")
    def test_fetch_espn_nfl_odds_basic(self, mock_fetch):
        mock_fetch.return_value = FIXTURE_SCOREBOARD
        df, src = fetch_espn_nfl_odds(season=2026, week=14)
        self.assertEqual(src, SOURCE_LABEL)
        self.assertEqual(len(df), 12)  # 4 games * 3 markets (4th game has no odds, 5th game included)
        self.assertListEqual(list(df.columns), NFL_ODDS_COLUMNS)

        # Verify all expected game_ids present
        game_ids = df["game_id"].unique()
        self.assertIn("2026_14_MIN_NE", game_ids)
        self.assertIn("2026_14_ATL_CLE", game_ids)
        self.assertIn("2026_14_LA_SF", game_ids)  # LAR normalized to LA
        self.assertIn("2026_14_DET_MIN", game_ids)

    @patch("model.nfl.espn_odds._fetch_json")
    def test_fetch_espn_nfl_odds_uses_scoreboard_season_week(self, mock_fetch):
        """If season/week not passed, should extract from scoreboard."""
        mock_fetch.return_value = FIXTURE_SCOREBOARD
        df, _ = fetch_espn_nfl_odds()  # No params
        self.assertEqual(df["season"].iloc[0], 2026)
        self.assertEqual(df["week"].iloc[0], 14)

    @patch("model.nfl.espn_odds._fetch_json")
    @patch("model.nfl.espn_odds.save_odds_snapshots")
    def test_fetch_espn_nfl_odds_save_snapshots(self, mock_save, mock_fetch):
        mock_fetch.return_value = FIXTURE_SCOREBOARD
        with tempfile.NamedTemporaryFile(suffix=".db", delete=False) as f:
            db_path = f.name
        try:
            fetch_espn_nfl_odds(season=2026, week=14, save_snapshots=True, db_path=db_path)
            mock_save.assert_called_once()
            # Verify snapshots passed have correct structure (implied probs added inside save_odds_snapshots)
            snapshots = mock_save.call_args[0][0]
            self.assertEqual(len(snapshots), 12)
            # home_implied_prob is added inside save_odds_snapshots, not in the raw rows
            self.assertNotIn("home_implied_prob", snapshots[0])
        finally:
            os.unlink(db_path)


class TestInjuries(unittest.TestCase):
    """Test injury parsing."""

    def test_parse_injury_comment_with_details(self):
        """NFL ESPN injuries often lack shortComment; should fall back to details."""
        inj = FIXTURE_SUMMARY_INJURIES["injuries"][0]["injuries"][0]  # Drake Maye
        comment = _parse_injury_comment(inj)
        self.assertIn("Right", comment)
        self.assertIn("Lower Leg", comment)
        self.assertIn("Fracture", comment)
        self.assertIn("est. return 2027-01-03", comment)

    def test_parse_injury_comment_with_short_comment(self):
        """If shortComment exists, should use it."""
        inj = {"shortComment": "Out for season", "details": {"detail": "Shoulder"}}
        comment = _parse_injury_comment(inj)
        self.assertEqual(comment, "Out for season")

    @patch("model.nfl.espn_odds._fetch_many")
    def test_fetch_espn_nfl_event_details(self, mock_fetch_many):
        mock_fetch_many.return_value = [FIXTURE_SUMMARY_INJURIES, FIXTURE_SUMMARY_DOME]
        payloads = fetch_espn_nfl_event_details(["401873109", "401873113"])
        self.assertEqual(len(payloads), 2)
        mock_fetch_many.assert_called_once()
        urls = mock_fetch_many.call_args[0][0]
        self.assertIn("summary?event=401873109", urls[0])
        self.assertIn("summary?event=401873113", urls[1])

    def test_parse_injuries_from_summary(self):
        injuries = _parse_injuries_from_summary(FIXTURE_SUMMARY_INJURIES)
        self.assertIn("NE", injuries)
        self.assertIn("MIN", injuries)
        self.assertEqual(len(injuries["NE"]), 2)
        self.assertEqual(len(injuries["MIN"]), 1)

        # Check Drake Maye (QB, Out)
        maye = next(i for i in injuries["NE"] if i["player"] == "Drake Maye")
        self.assertEqual(maye["position"], "QB")
        self.assertEqual(maye["status"], "Out")
        self.assertTrue(maye["is_qb"])
        self.assertEqual(maye["espn_id"], "4431452")

        # Check A.J. Brown (WR, Questionable)
        brown = next(i for i in injuries["NE"] if i["player"] == "A.J. Brown")
        self.assertEqual(brown["position"], "WR")
        self.assertFalse(brown["is_qb"])

        # Check Sam Darnold (MIN, QB, Doubtful)
        darnold = injuries["MIN"][0]
        self.assertEqual(darnold["player"], "Sam Darnold")
        self.assertTrue(darnold["is_qb"])
        self.assertEqual(darnold["status"], "Doubtful")

    @patch("model.nfl.espn_odds.fetch_espn_nfl_event_details")
    def test_fetch_espn_nfl_injuries(self, mock_fetch_details):
        mock_fetch_details.return_value = [FIXTURE_SUMMARY_INJURIES]
        injuries = fetch_espn_nfl_injuries(event_ids=["401873109"])
        self.assertIn("NE", injuries)
        self.assertIn("MIN", injuries)

    def test_get_qb_injury_flags(self):
        injuries = {
            "NE": [
                {"player": "Drake Maye", "position": "QB", "status": "Out", "is_qb": True},
                {"player": "A.J. Brown", "position": "WR", "status": "Questionable", "is_qb": False},
            ],
            "MIN": [
                {"player": "Sam Darnold", "position": "QB", "status": "Doubtful", "is_qb": True},
            ],
        }
        flags = get_qb_injury_flags("NE", "MIN", injuries)
        self.assertTrue(flags["home_qb_out"])
        self.assertFalse(flags["home_qb_doubtful"])
        self.assertFalse(flags["home_qb_questionable"])
        self.assertFalse(flags["home_qb_ir"])
        self.assertFalse(flags["away_qb_out"])
        self.assertTrue(flags["away_qb_doubtful"])
        self.assertFalse(flags["away_qb_questionable"])
        self.assertFalse(flags["away_qb_ir"])


class TestWeather(unittest.TestCase):
    """Test enriched weather parsing with dome handling."""

    def test_parse_weather_from_scoreboard(self):
        event = FIXTURE_SCOREBOARD["events"][0]
        weather = _parse_weather_from_scoreboard(event)
        self.assertFalse(weather["indoor"])
        self.assertEqual(weather["temp"], 36)
        self.assertEqual(weather["condition"], "Intermittent clouds")

    def test_parse_weather_from_scoreboard_dome(self):
        event = FIXTURE_SCOREBOARD["events"][4]  # Indoor game
        weather = _parse_weather_from_scoreboard(event)
        self.assertTrue(weather["indoor"])
        self.assertEqual(weather["temp"], 20)

    def test_parse_weather_from_summary_outdoor(self):
        weather = _parse_weather_from_summary(FIXTURE_SUMMARY_INJURIES, indoor=False)
        self.assertFalse(weather["indoor"])
        self.assertEqual(weather["temp"], 36)
        self.assertEqual(weather["wind"], 6.0)
        self.assertEqual(weather["precip_pct"], 7.0)
        self.assertFalse(weather["grass"])

    def test_parse_weather_from_summary_indoor_overrides_wind_precip(self):
        """Indoor games: wind and precip_pct should be 0.0 for game-play purposes, temp=70.0."""
        weather = _parse_weather_from_summary(FIXTURE_SUMMARY_DOME, indoor=True)
        self.assertTrue(weather["indoor"])
        self.assertEqual(weather["temp"], 70.0)  # normalized to 70F for modeling
        self.assertEqual(weather["outdoor_temp"], 20.0)  # raw outdoor temp preserved
        self.assertEqual(weather["wind"], 0.0)  # overridden
        self.assertEqual(weather["precip_pct"], 0.0)  # overridden
        self.assertEqual(weather["condition"], "Snow")
        self.assertTrue(weather["grass"])

    @patch("model.nfl.espn_odds.fetch_espn_nfl_event_details")
    def test_fetch_espn_nfl_weather(self, mock_fetch_details):
        mock_fetch_details.return_value = [FIXTURE_SUMMARY_INJURIES, FIXTURE_SUMMARY_DOME]
        weather = fetch_espn_nfl_weather(
            ["401873109", "401873113"],
            scoreboard=FIXTURE_SCOREBOARD
        )
        self.assertIn("401873109", weather)
        self.assertIn("401873113", weather)
        self.assertFalse(weather["401873109"]["indoor"])
        self.assertTrue(weather["401873113"]["indoor"])
        self.assertEqual(weather["401873113"]["wind"], 0.0)
        self.assertEqual(weather["401873113"]["precip_pct"], 0.0)


class TestScores(unittest.TestCase):
    """Test fetch_espn_nfl_scores for automated settlement."""

    @patch("model.nfl.espn_odds._fetch_json")
    def test_fetch_espn_nfl_scores(self, mock_fetch):
        mock_fetch.return_value = FIXTURE_SCOREBOARD
        df = fetch_espn_nfl_scores(season=2026, week=14)
        self.assertEqual(len(df), 5)  # All 5 events

        # Check completed game (Event 4: KC @ BUF)
        completed = df[df["espn_event_id"] == "401873112"].iloc[0]
        self.assertTrue(completed["completed"])
        self.assertEqual(completed["home_team"], "BUF")
        self.assertEqual(completed["away_team"], "KC")
        self.assertEqual(completed["home_score"], 24)
        self.assertEqual(completed["away_score"], 20)
        self.assertEqual(completed["result"], 4)   # 24 - 20
        self.assertEqual(completed["total"], 44)   # 24 + 20

        # Check scheduled games
        scheduled = df[df["espn_event_id"] == "401873109"].iloc[0]
        self.assertFalse(scheduled["completed"])
        import pandas as pd
        self.assertTrue(pd.isna(scheduled["home_score"]))
        self.assertTrue(pd.isna(scheduled["result"]))

        # Verify game_id format matches nflverse
        self.assertEqual(completed["game_id"], "2026_14_KC_BUF")


class TestNormalization(unittest.TestCase):
    """Test team abbreviation normalization (LAR->LA, WSH->WAS)."""

    def test_normalize_nfl_team_abbrev(self):
        self.assertEqual(normalize_nfl_team_abbrev("LAR"), "LA")
        self.assertEqual(normalize_nfl_team_abbrev("WSH"), "WAS")
        self.assertEqual(normalize_nfl_team_abbrev("JAC"), "JAX")
        self.assertEqual(normalize_nfl_team_abbrev("OAK"), "LV")
        self.assertEqual(normalize_nfl_team_abbrev("SD"), "LAC")
        self.assertEqual(normalize_nfl_team_abbrev("STL"), "LA")
        self.assertEqual(normalize_nfl_team_abbrev("ARI"), "ARI")  # canonical unchanged
        self.assertIsNone(normalize_nfl_team_abbrev("XYZ"))

    def test_game_id_matches_nflverse(self):
        """Canonical game_id should match nflverse format exactly."""
        # 2026 Week 14: MIN @ NE -> game_id = 2026_14_MIN_NE
        event = FIXTURE_SCOREBOARD["events"][0]
        rows = _parse_matchup_odds(event, season=2026, week=14, season_type=2, include_completed=False)
        self.assertEqual(rows[0]["game_id"], "2026_14_MIN_NE")

        # LAR @ SF -> LAR normalizes to LA, game_id = 2026_14_LA_SF
        event2 = FIXTURE_SCOREBOARD["events"][2]
        rows2 = _parse_matchup_odds(event2, season=2026, week=14, season_type=2, include_completed=False)
        self.assertEqual(rows2[0]["game_id"], "2026_14_LA_SF")


class TestThreadPoolFetcher(unittest.TestCase):
    """Test _fetch_many concurrency."""

    @patch("model.nfl.espn_odds._try_get_json")
    def test_fetch_many(self, mock_try_get):
        mock_try_get.side_effect = [{"a": 1}, {"b": 2}, None]
        urls = ["url1", "url2", "url3"]
        results = _fetch_many(urls)
        self.assertEqual(len(results), 3)
        self.assertEqual(results[0], {"a": 1})
        self.assertEqual(results[1], {"b": 2})
        self.assertIsNone(results[2])
        self.assertEqual(mock_try_get.call_count, 3)


class TestCanonicalWeek(unittest.TestCase):
    """Test _canonical_nfl_week mapping for regular season and postseason."""

    def test_regular_season(self):
        self.assertEqual(_canonical_nfl_week(2025, 1, 2), 1)
        self.assertEqual(_canonical_nfl_week(2025, 18, 2), 18)
        self.assertEqual(_canonical_nfl_week(2020, 17, 2), 17)

    def test_postseason_2021_plus(self):
        # 2021+: WC=19, DIV=20, CONF=21, SB=22
        self.assertEqual(_canonical_nfl_week(2025, 1, 3), 19)   # Wild Card
        self.assertEqual(_canonical_nfl_week(2025, 2, 3), 20)   # Divisional
        self.assertEqual(_canonical_nfl_week(2025, 3, 3), 21)   # Conference
        self.assertEqual(_canonical_nfl_week(2025, 5, 3), 22)   # Super Bowl
        # Invalid playoff week
        self.assertIsNone(_canonical_nfl_week(2025, 4, 3))  # Pro Bowl
        self.assertIsNone(_canonical_nfl_week(2025, 6, 3))

    def test_postseason_2020_and_prior(self):
        # 2020 and prior: WC=18, DIV=19, CONF=20, SB=21
        self.assertEqual(_canonical_nfl_week(2020, 1, 3), 18)   # Wild Card
        self.assertEqual(_canonical_nfl_week(2020, 2, 3), 19)   # Divisional
        self.assertEqual(_canonical_nfl_week(2020, 3, 3), 20)   # Conference
        self.assertEqual(_canonical_nfl_week(2020, 5, 3), 21)   # Super Bowl
        # Pro Bowl
        self.assertIsNone(_canonical_nfl_week(2020, 4, 3))

    def test_preseason_returns_none(self):
        self.assertIsNone(_canonical_nfl_week(2025, 1, 1))
        self.assertIsNone(_canonical_nfl_week(2025, 2, 1))
        self.assertIsNone(_canonical_nfl_week(2025, 3, 1))

    def test_none_inputs_return_none(self):
        self.assertIsNone(_canonical_nfl_week(None, 1, 2))
        self.assertIsNone(_canonical_nfl_week(2025, None, 2))
        self.assertIsNone(_canonical_nfl_week(2025, 1, None))
        self.assertIsNone(_canonical_nfl_week(None, None, None))


class TestPostseasonGameIdMapping(unittest.TestCase):
    """Test that postseason game_ids use canonical nflverse week numbers."""

    @patch("model.nfl.espn_odds._fetch_json")
    def test_2025_wild_card_week1_maps_to_week19(self, mock_fetch):
        mock_fetch.return_value = FIXTURE_POSTSEASON_2025_WC
        df, _ = fetch_espn_nfl_odds(season=2025, week=1, season_type=3)
        # Should have 2 games * 3 markets = 6 rows
        self.assertEqual(len(df), 6)
        game_ids = df["game_id"].unique()
        # LAC @ HOU -> LAC is already canonical (Los Angeles Chargers), game_id = 2025_19_LAC_HOU
        self.assertIn("2025_19_LAC_HOU", game_ids)
        # LAR @ MIN -> LAR normalizes to LA, game_id = 2025_19_LA_MIN
        self.assertIn("2025_19_LA_MIN", game_ids)
        # Verify canonical week stored in output
        self.assertTrue(all(df["week"] == 19))

    @patch("model.nfl.espn_odds._fetch_json")
    def test_2025_super_bowl_week5_maps_to_week22(self, mock_fetch):
        mock_fetch.return_value = FIXTURE_POSTSEASON_2025_SB
        df, _ = fetch_espn_nfl_odds(season=2025, week=5, season_type=3)
        self.assertEqual(len(df), 3)
        game_ids = df["game_id"].unique()
        # KC @ PHI (neutral site) -> 2025_22_KC_PHI
        self.assertIn("2025_22_KC_PHI", game_ids)
        self.assertTrue(all(df["week"] == 22))

    @patch("model.nfl.espn_odds._fetch_json")
    def test_2020_wild_card_week1_maps_to_week18(self, mock_fetch):
        mock_fetch.return_value = FIXTURE_POSTSEASON_2020_WC
        df, _ = fetch_espn_nfl_odds(season=2020, week=1, season_type=3)
        self.assertEqual(len(df), 3)
        game_ids = df["game_id"].unique()
        # BAL @ TEN -> 2020_18_BAL_TEN
        self.assertIn("2020_18_BAL_TEN", game_ids)
        self.assertTrue(all(df["week"] == 18))

    @patch("model.nfl.espn_odds._fetch_json")
    def test_pro_bowl_week4_skipped(self, mock_fetch):
        mock_fetch.return_value = FIXTURE_PROBOWL_2025
        df, _ = fetch_espn_nfl_odds(season=2025, week=4, season_type=3)
        # Pro Bowl should be skipped entirely (no valid teams, no odds)
        self.assertEqual(len(df), 0)

    @patch("model.nfl.espn_odds._fetch_json")
    def test_preseason_skipped(self, mock_fetch):
        mock_fetch.return_value = FIXTURE_PRESEASON_2025
        df, _ = fetch_espn_nfl_odds(season=2025, week=1, season_type=1)
        # Preseason should be skipped
        self.assertEqual(len(df), 0)

    @patch("model.nfl.espn_odds._fetch_json")
    def test_fetch_espn_nfl_scores_postseason_canonical_week(self, mock_fetch):
        mock_fetch.return_value = FIXTURE_POSTSEASON_2025_WC
        df = fetch_espn_nfl_scores(season=2025, week=1, season_type=3)
        self.assertEqual(len(df), 2)
        game_ids = df["game_id"].unique()
        self.assertIn("2025_19_LAC_HOU", game_ids)
        self.assertIn("2025_19_LA_MIN", game_ids)
        self.assertTrue(all(df["week"] == 19))


class TestWeatherDomeFallback(unittest.TestCase):
    """Test fetch_espn_nfl_weather dome fallback via NFL_STADIUMS."""

    @patch("model.nfl.espn_odds.fetch_espn_nfl_event_details")
    def test_dome_fallback_det_via_stadiums(self, mock_fetch_details):
        """DET dome detected via NFL_STADIUMS when scoreboard=None."""
        mock_fetch_details.return_value = [FIXTURE_SUMMARY_DET_DOME]
        weather = fetch_espn_nfl_weather(["401873109"], scoreboard=None)
        self.assertIn("401873109", weather)
        w = weather["401873109"]
        self.assertTrue(w["indoor"])
        self.assertEqual(w["temp"], 70.0)
        self.assertEqual(w["wind"], 0.0)
        self.assertEqual(w["precip_pct"], 0.0)
        self.assertEqual(w["outdoor_temp"], 15.0)
        self.assertEqual(w["condition"], "Snow")

    @patch("model.nfl.espn_odds.fetch_espn_nfl_event_details")
    def test_dome_fallback_lv_via_stadiums(self, mock_fetch_details):
        """LV dome detected via NFL_STADIUMS when scoreboard=None."""
        mock_fetch_details.return_value = [FIXTURE_SUMMARY_LV_DOME]
        weather = fetch_espn_nfl_weather(["401873110"], scoreboard=None)
        w = weather["401873110"]
        self.assertTrue(w["indoor"])
        self.assertEqual(w["temp"], 70.0)
        self.assertEqual(w["wind"], 0.0)
        self.assertEqual(w["precip_pct"], 0.0)
        self.assertEqual(w["outdoor_temp"], 45.0)

    @patch("model.nfl.espn_odds.fetch_espn_nfl_event_details")
    def test_neutral_site_uses_stadium_indoor_flag_not_fallback(self, mock_fetch_details):
        """Neutral site at dome stadium should use scoreboard indoor flag, not home team fallback."""
        # Scoreboard says indoor=False (neutral site), but stadium is dome
        mock_fetch_details.return_value = [FIXTURE_SUMMARY_NEUTRAL_SITE]
        scoreboard = {
            "events": [{
                "id": "401873111",
                "competitions": [{
                    "neutralSite": True,
                    "venue": {"indoor": False},
                    "competitors": [
                        {"homeAway": "home", "team": {"abbreviation": "KC", "displayName": "Kansas City Chiefs"}},
                        {"homeAway": "away", "team": {"abbreviation": "SF", "displayName": "San Francisco 49ers"}}
                    ]
                }]
            }]
        }
        weather = fetch_espn_nfl_weather(["401873111"], scoreboard=scoreboard)
        w = weather["401873111"]
        # Should use scoreboard's indoor=False, not fallback to LV dome
        self.assertFalse(w["indoor"])

    def test_outdoor_gust_zero_is_calm(self):
        """A recorded gust of 0 is calm air, including when sustained wind is also present."""
        no_wind_key = _parse_weather_from_summary({
            "gameInfo": {
                "weather": {"temperature": 72, "gust": 0, "precipitation": 0, "displayValue": "Clear"},
                "venue": {"fullName": "Outdoor Stadium", "grass": True},
            }
        }, indoor=False)
        self.assertEqual(no_wind_key["wind"], 0.0)
        self.assertIsNotNone(no_wind_key["wind"])

        gust_beats_wind = _parse_weather_from_summary({
            "gameInfo": {
                "weather": {"temperature": 72, "gust": 0, "wind": 12, "precipitation": 0, "displayValue": "Clear"},
                "venue": {"fullName": "Outdoor Stadium"},
            }
        }, indoor=False)
        self.assertEqual(gust_beats_wind["wind"], 0.0)

    @patch("model.nfl.espn_odds.fetch_espn_nfl_event_details")
    def test_outdoor_no_weather_fields(self, mock_fetch_details):
        """Outdoor game with no weather fields should have None temp/wind/precip."""
        mock_fetch_details.return_value = [FIXTURE_SUMMARY_OUTDOOR_NO_WEATHER]
        weather = fetch_espn_nfl_weather(["401873112"], scoreboard=None)
        w = weather["401873112"]
        self.assertFalse(w["indoor"])
        self.assertIsNone(w["temp"])
        self.assertIsNone(w["wind"])
        self.assertIsNone(w["precip_pct"])
        self.assertIsNone(w["outdoor_temp"])

    def test_parse_weather_from_summary_docstring_mentions_gust(self):
        """Verify docstring documents that ESPN exposes gust not sustained wind."""
        self.assertIn("gust", _parse_weather_from_summary.__doc__)
        self.assertIn("not sustained wind", _parse_weather_from_summary.__doc__)


class TestQBInjuryFlagsNormalization(unittest.TestCase):
    """Test get_qb_injury_flags normalizes team abbreviations."""

    def test_lar_wsh_normalized_to_la_was(self):
        injuries = {
            "LA": [
                {"player": "Matthew Stafford", "position": "QB", "status": "Questionable", "is_qb": True},
            ],
            "WAS": [
                {"player": "Jayden Daniels", "position": "QB", "status": "Out", "is_qb": True},
            ],
        }
        # Pass non-canonical abbreviations
        flags = get_qb_injury_flags("LAR", "WSH", injuries)
        self.assertTrue(flags["home_qb_questionable"])
        self.assertFalse(flags["home_qb_out"])
        self.assertTrue(flags["away_qb_out"])
        self.assertFalse(flags["away_qb_questionable"])

    def test_unknown_team_returns_false_flags(self):
        injuries = {"LA": [{"player": "Stafford", "position": "QB", "status": "Out", "is_qb": True}]}
        flags = get_qb_injury_flags("XYZ", "ABC", injuries)
        # Both teams not in injuries dict -> all False
        for v in flags.values():
            self.assertFalse(v)


class TestOddsSnapshotPersistence(unittest.TestCase):
    """Test end-to-end odds snapshot save/load with real SQLite DB."""

    def setUp(self):
        self.temp_dir = tempfile.TemporaryDirectory()
        self.db_path = os.path.join(self.temp_dir.name, "test_nfl_model.db")
        # Create tables
        conn = get_connection(self.db_path)
        create_tables(conn)
        conn.close()

    def tearDown(self):
        self.temp_dir.cleanup()

    def test_fetch_espn_nfl_odds_save_snapshots_real_db(self):
        """Test save_snapshots=True persists to DB and load_odds_snapshots reloads correctly."""
        with patch("model.nfl.espn_odds._fetch_json") as mock_fetch:
            mock_fetch.return_value = FIXTURE_SCOREBOARD
            df, _ = fetch_espn_nfl_odds(season=2026, week=14, save_snapshots=True, db_path=self.db_path)

        # Reload from DB
        loaded = load_odds_snapshots(season=2026, week=14, db_path=self.db_path)
        self.assertEqual(len(loaded), len(df))
        self.assertListEqual(list(loaded.columns), [
            "id", "game_id", "espn_event_id", "season", "week", "snapshot_time",
            "home_team", "away_team", "bookmaker", "market_type",
            "home_price", "away_price", "spread_point", "total_point",
            "home_implied_prob", "away_implied_prob"
        ])

        # Verify implied probs were calculated
        for _, row in loaded.iterrows():
            self.assertIsNotNone(row["home_implied_prob"])
            self.assertIsNotNone(row["away_implied_prob"])
            self.assertGreater(row["home_implied_prob"], 0)
            self.assertLess(row["home_implied_prob"], 1)

        # Verify specific game_id mapping
        game_ids = loaded["game_id"].unique()
        self.assertIn("2026_14_MIN_NE", game_ids)
        self.assertIn("2026_14_ATL_CLE", game_ids)
        self.assertIn("2026_14_LA_SF", game_ids)
        self.assertIn("2026_14_DET_MIN", game_ids)

        # Verify market types
        for gid in game_ids:
            markets = loaded[loaded["game_id"] == gid]["market_type"].unique()
            self.assertEqual(set(markets), {"h2h", "spreads", "totals"})

    def test_fetch_espn_nfl_odds_postseason_save_snapshots_real_db(self):
        """Test postseason odds snapshots use canonical week and persist correctly."""
        with patch("model.nfl.espn_odds._fetch_json") as mock_fetch:
            mock_fetch.return_value = FIXTURE_POSTSEASON_2025_WC
            df, _ = fetch_espn_nfl_odds(season=2025, week=1, season_type=3, save_snapshots=True, db_path=self.db_path)

        loaded = load_odds_snapshots(season=2025, week=19, db_path=self.db_path)
        self.assertEqual(len(loaded), 6)  # 2 games * 3 markets
        self.assertTrue(all(loaded["week"] == 19))
        game_ids = loaded["game_id"].unique()
        self.assertIn("2025_19_LAC_HOU", game_ids)
        self.assertIn("2025_19_LA_MIN", game_ids)


if __name__ == "__main__":
    unittest.main(verbosity=2)