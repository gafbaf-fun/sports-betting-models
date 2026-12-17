"""
Compile fresh Basketball-Reference 2026-27 NBA stats (fetched via Gemini API)
into a local JSON cache (data/bref_cache_2026_27.json) and sync into SQLite
(data/betting_model.db) for model training and live inference.
"""
from datetime import datetime
import hashlib
import json
import os
import sys
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from config import ABBREV_TO_TEAM
from model.database import get_connection, save_team_stats
from model.utils import team_to_abbrev

BREF_TO_STD = {
    "BRK": "BKN",
    "CHO": "CHA",
    "PHO": "PHX",
    "NJN": "BKN",
    "NOH": "NOP",
    "SEA": "OKC",
}


def norm_abbrev(ab):
    if not ab:
        return ab
    s = str(ab).strip().upper()
    s = BREF_TO_STD.get(s, s)
    return team_to_abbrev(s)


def extract_gemini_json(path):
    with open(path, "r") as f:
        raw = json.load(f)
    txt = "".join(
        c.get("text", "")
        for s in raw.get("steps", [])
        if s.get("type") == "model_output"
        for c in s.get("content", [])
        if c.get("type") == "text"
    ).strip()
    if txt.startswith("```"):
        txt = txt.split("\n", 1)[1].rsplit("```", 1)[0].strip()
    return json.loads(txt)


def compile_and_save_cache(scratch_dir, out_json_path):
    teams_data = extract_gemini_json(os.path.join(scratch_dir, "bref_teams_raw.json"))
    oct_data = extract_gemini_json(os.path.join(scratch_dir, "bref_oct_raw.json"))
    nov_data = extract_gemini_json(os.path.join(scratch_dir, "bref_nov_raw.json"))
    sched_data = extract_gemini_json(os.path.join(scratch_dir, "bref_schedule_raw.json"))

    # 1. Normalize teams
    teams = []
    for t in teams_data.get("teams", []):
        ab = norm_abbrev(t.get("team_abbrev") or t.get("team_name"))
        row = dict(t)
        row["team_abbrev"] = ab
        row["team_name"] = ABBREV_TO_TEAM.get(ab, t.get("team_name", ab))
        teams.append(row)

    # 2. Combine & deduplicate 2026-27 completed games
    all_games_raw = (
        oct_data.get("games", [])
        + nov_data.get("games", [])
        + sched_data.get("recent_games_dec_2026", [])
    )
    seen = set()
    games = []
    for g in all_games_raw:
        gd = str(g.get("game_date", ""))[:10]
        ht = norm_abbrev(g.get("home_team"))
        at = norm_abbrev(g.get("away_team"))
        hs = g.get("home_score")
        as_ = g.get("away_score")
        if not gd or not ht or not at or hs is None or as_ is None:
            continue
        hs, as_ = int(round(float(hs))), int(round(float(as_)))
        if hs == as_:
            continue
        key = (gd, ht, at)
        if key in seen:
            continue
        seen.add(key)
        games.append({
            "game_date": gd,
            "season": 2026,
            "home_team": ht,
            "home_team_name": ABBREV_TO_TEAM.get(ht, ht),
            "away_team": at,
            "away_team_name": ABBREV_TO_TEAM.get(at, at),
            "home_score": hs,
            "away_score": as_,
            "winner": ht if hs > as_ else at,
            "margin": hs - as_,
        })
    games.sort(key=lambda x: (x["game_date"], x["home_team"], x["away_team"]))

    # 3. Normalize tomorrow's games
    tomorrows_games = []
    for g in sched_data.get("tomorrows_games", []):
        row = dict(g)
        row["home_abbrev"] = norm_abbrev(g.get("home_abbrev") or g.get("home_team"))
        row["away_abbrev"] = norm_abbrev(g.get("away_abbrev") or g.get("away_team"))
        tomorrows_games.append(row)

    cache_obj = {
        "compiled_at": datetime.now().isoformat(),
        "source": "https://www.basketball-reference.com (via Gemini API url_context + google_search)",
        "source_urls": teams_data.get("source_urls", []),
        "as_of_date": teams_data.get("as_of_date", "2026-12-05"),
        "season": "2026-27",
        "tables_found": teams_data.get("tables_found", []),
        "team_count": len(teams),
        "completed_games_count": len(games),
        "completed_games_date_range": [games[0]["game_date"], games[-1]["game_date"]] if games else [],
        "target_bet_date": sched_data.get("target_date", "2026-12-06"),
        "teams": teams,
        "completed_games": games,
        "tomorrows_games": tomorrows_games,
    }

    os.makedirs(os.path.dirname(out_json_path), exist_ok=True)
    with open(out_json_path, "w") as f:
        json.dump(cache_obj, f, indent=2)
    print(f"Saved JSON cache: {out_json_path}")
    print(f"  Teams: {len(teams)} | Completed 2026-27 games: {len(games)} ({cache_obj['completed_games_date_range']}) | Tomorrow's games: {len(tomorrows_games)}")

    # 4. Sync into SQLite betting_model.db
    conn = get_connection()
    try:
        # Insert fresh team_stats snapshot
        ts_rows = []
        for idx, t in enumerate(teams, start=1):
            gp = int(t.get("wins", 0)) + int(t.get("losses", 0))
            ts_rows.append({
                "team_id": idx,
                "team_name": t["team_name"],
                "team_abbrev": t["team_abbrev"],
                "season": "2026-27",
                "games_played": gp,
                "wins": int(t.get("wins", 0)),
                "losses": int(t.get("losses", 0)),
                "win_pct": float(t.get("win_pct", 0.5)),
                "pts": float(t.get("pts", 112.0)),
                "fgm": None,
                "fga": None,
                "fg_pct": float(t.get("fg_pct", 0.46)),
                "fg3m": float(t.get("fg3m", 13.0)),
                "fg3a": None,
                "fg3_pct": float(t.get("fg3_pct", 0.36)),
                "ftm": None,
                "fta": None,
                "ft_pct": float(t.get("ft_pct", 0.78)),
                "oreb": None,
                "dreb": None,
                "reb": float(t.get("reb", 44.0)),
                "ast": float(t.get("ast", 26.0)),
                "tov": float(t.get("tov", 14.0)),
                "stl": float(t.get("stl", 7.8)),
                "blk": float(t.get("blk", 5.0)),
                "plus_minus": round(float(t.get("pts", 112.0)) - float(t.get("opp_pts", 112.0)), 2),
                "off_rating": float(t.get("off_rating", 114.0)),
                "def_rating": float(t.get("def_rating", 114.0)),
                "net_rating": float(t.get("net_rating", 0.0)),
                "pace": float(t.get("pace", 99.0)),
            })
        save_team_stats(pd.DataFrame(ts_rows), conn=conn)

        # Upsert 2026-27 game_results (deduplicate against existing rows)
        cur = conn.cursor()
        existing = {
            (str(r[0])[:10], norm_abbrev(r[1]), norm_abbrev(r[2]))
            for r in cur.execute("SELECT game_date, home_team, away_team FROM game_results").fetchall()
        }
        inserted = 0
        now_str = datetime.now().isoformat()
        for g in games:
            key = (g["game_date"], g["home_team"], g["away_team"])
            if key in existing:
                continue
            gid = int(hashlib.md5(f"{key}".encode()).hexdigest()[:12], 16)
            cur.execute(
                """INSERT INTO game_results
                   (game_id, game_date, season, home_team_id, home_team, home_team_name,
                    away_team_id, away_team, away_team_name, home_score, away_score,
                    winner, margin, fetched_at)
                   VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                (
                    gid, g["game_date"], 2026, None, g["home_team"], g["home_team_name"],
                    None, g["away_team"], g["away_team_name"], float(g["home_score"]),
                    float(g["away_score"]), g["winner"], float(g["margin"]), now_str,
                ),
            )
            existing.add(key)
            inserted += 1
        conn.commit()
        total_games = cur.execute("SELECT COUNT(*) FROM game_results").fetchone()[0]
        print(f"Synced SQLite DB: inserted {inserted} new 2026-27 games (total game_results={total_games}), updated 30 team_stats rows.")
    finally:
        conn.close()


if __name__ == "__main__":
    import sys

    repo_root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    scratch = (
        sys.argv[1]
        if len(sys.argv) > 1
        else os.environ.get("BREF_SCRATCH_DIR", os.path.join(repo_root, "data", "bref_scratch"))
    )
    out = os.path.join(repo_root, "data", "bref_cache_2026_27.json")
    compile_and_save_cache(scratch, out)
