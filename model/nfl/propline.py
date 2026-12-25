"""Free PropLine NFL main receptions market, restricted to the shadow study."""
from collections import Counter, defaultdict
from contextlib import closing
from datetime import datetime, timedelta, timezone
import math
import os
from pathlib import Path
import sqlite3

import pandas as pd
import requests

from .config import normalize_nfl_team_abbrev as team
from .database import _resolve_path
from .reception_study import ET, _utc

URL = "https://api.prop-line.com/v1/sports/football_nfl/odds"


def fetch():
    key = os.environ.get("PROPLINE_API_KEY", "").strip()
    if not key:
        return [], None
    # A single league request. Never forward credentials to a redirect.
    response = requests.get(URL, headers={"X-API-Key": key},
                            params={"markets": "player_receptions", "oddsFormat": "american"},
                            allow_redirects=False, timeout=(5, 25))
    if response.status_code != 200:
        raise ValueError(f"PropLine HTTP {response.status_code}")
    data = response.json()
    if not isinstance(data, list):
        raise ValueError("Unexpected PropLine response")
    return data, response.headers.get("X-Daily-Remaining")


def _market(market, game, players, now):
    if (market.get("key") != "player_receptions" or market.get("line_type") != "main"
            or market.get("period") or market.get("suspended_at")):
        return
    outcomes = market.get("outcomes") or []
    sides = {o.get("name"): o for o in outcomes}
    if len(outcomes) != 2 or set(sides) != {"Over", "Under"}:
        return
    over, under = sides["Over"], sides["Under"]
    identifier = over["player_id"]
    if not identifier.startswith("espn:") or identifier != under["player_id"]:
        return
    espn_id = identifier.split(":")[1]
    matched = players.get((game["season"], espn_id), [])
    if len(matched) != 1:
        return
    player = matched[0]
    club = team(player["team"])
    if club not in (game["home_team"], game["away_team"]):
        return
    line = float(over["point"])
    if line < 0 or not (2 * line).is_integer() or line != float(under["point"]):
        return
    timestamps = []
    for o in outcomes:
        price = float(o["price"])
        if not math.isfinite(price) or abs(price) < 100 or not price.is_integer() or o.get("suspended_at"):
            return
        raw_team = str(o.get("player_team") or "")
        provider_team = team(raw_team) or team(raw_team.split(" ")[0])
        if provider_team and provider_team != club:
            return
        seen = _utc(o.get("last_seen_at") or market["last_update"])
        timestamps.append(seen)
        if not timedelta(0) <= now - seen <= timedelta(minutes=30):
            return
    return dict(player_id=player["gsis_id"], espn_player_id=espn_id, player_name=player["full_name"],
                position=player["position"], team=club,
                opponent=game["away_team"] if club == game["home_team"] else game["home_team"],
                bookmaker="DraftKings", prop_type="Receptions", is_alternate=False, over_only=False,
                line=line, display_line=str(line), over_price=float(over["price"]),
                under_price=float(under["price"]), odds_estimated=False, price_inferred=False,
                provider_seen_at=min(timestamps).isoformat(), last_updated=market["last_update"])


def parse(events, db_path, now):
    """Resolve only exact schedule and roster matches. Discard ambiguous main lines."""
    uri = Path(_resolve_path(db_path)).resolve().as_uri() + "?mode=ro"
    players = defaultdict(list)
    games = {}
    with closing(sqlite3.connect(uri, uri=True)) as db:
        db.row_factory = sqlite3.Row
        for row in db.execute("""SELECT game_id, season, week, home_team, away_team, espn_event_id,
                                 gameday, gametime FROM nfl_games
                                 WHERE home_score IS NULL AND away_score IS NULL"""):
            try:
                stamp = datetime.strptime(f"{row['gameday']} {row['gametime']}", "%Y-%m-%d %H:%M")
            except ValueError:
                continue
            games[row["home_team"], row["away_team"], stamp.replace(tzinfo=ET)] = dict(row)
        for row in db.execute("SELECT * FROM nfl_player_roster_map WHERE espn_id IS NOT NULL"):
            players[row["season"], str(row["espn_id"])].append(row)
    result = []
    for event in events:
        if (event.get("sport_key") != "football_nfl" or event.get("live") is not False
                or event.get("is_outright") or not event.get("id")):
            continue
        try:
            start = _utc(event["commence_time"])
        except (ValueError, KeyError, AttributeError):
            continue
        game = games.get((team(event.get("home_team")), team(event.get("away_team")), start))
        if not game or start <= now:
            continue
        for book in event.get("bookmakers") or []:
            if book.get("key") != "draftkings":
                continue
            for market in book.get("markets") or []:
                try:
                    row = _market(market, game, players, now)
                except (KeyError, TypeError, ValueError, AttributeError):
                    continue
                if row:
                    result.append(dict(game, **row, commence_time=start.isoformat(),
                                       status="STATUS_SCHEDULED", propline_event_id=str(event["id"])))
    counts = Counter((r["game_id"], r["player_id"]) for r in result)
    return pd.DataFrame([r for r in result if counts[r["game_id"], r["player_id"]] == 1])


def capture(db_path=None, model_dir=None, odds=None, context=None):
    from .clv_tracker import _prop_model_version
    from .prop_card import build_prop_slate_context
    from .prop_predictor import predict_nfl_props
    from .reception_capture import save_pairs

    events, remaining = fetch()
    result = dict(remaining=remaining, saved=0, matched=0, events=len(events))
    if not events:
        return result
    props = parse(events, db_path, datetime.now(timezone.utc))
    result["matched"] = len(props)
    if props.empty:
        return result
    if context is None or not set(props.game_id).issubset(context["game_meta_by_id"]):
        context = build_prop_slate_context(props.to_dict("records"), odds_records=odds, db_path=db_path)
    scored = predict_nfl_props(props, db_path=db_path, model_dir=model_dir, capture_receptions=True,
                               **{k: context[k] for k in ("game_meta_by_id", "injuries_by_team", "weather_by_game")})
    result["saved"] = save_pairs(scored, db_path=_resolve_path(db_path),
        captured_at=datetime.now(timezone.utc).isoformat(), source="propline",
        model_hash=scored.attrs["model_hash"],
        model_version=scored.attrs.get("model_version") or _prop_model_version(model_dir))
    return result
