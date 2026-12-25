"""Sports Betting Dashboard - NBA betting with DraftKings odds via free ESPN feeds (see config.DEFAULT_BOOKMAKER).
Run with: streamlit run dashboard/app.py
"""
from __future__ import annotations

from datetime import datetime
import os
import sys
import time
from typing import Any, Dict, List, Optional

import pandas as pd
import pytz
import streamlit as st

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from config import DEFAULT_BOOKMAKER, EV_THRESHOLDS, PROP_TYPE_MAP, PROFITABLE_PROP_TYPES
from dashboard.prefs import DEFAULT_PREFS, load_prefs, save_prefs
from dashboard import nfl_views, theme
from dashboard.nba_opportunity_capture import (
    build_prop_slate,
    build_team_slate,
    capture_slate,
    slate_fingerprint,
)
from dashboard.theme import card as ui_card, esc, html_block, money_class, pill, section
from model.daily_card import (
    assemble_card,
    eastern_date,
    has_tipped_off,
    load_scored_slate,
    log_card_bets,
    save_scored_slate,
    score_slate,
    settle_pending_bets,
)
from model.nfl.weekly_card import settle_nfl_pending_bets
from model.database import (
    get_user_bets,
    get_user_bets_for_chart,
    get_user_performance,
    save_user_bet,
)
from model.espn_odds import (
    compute_local_player_season_averages,
    compute_local_team_stats,
    fetch_espn_injuries,
    get_player_injury_status,
)
from model.ev_calculator import calculate_ev, calculate_kelly_criterion
from model.outcome_tracker import resolve_user_pending_bets
from model.odds_data import fetch_nba_odds, fetch_player_props
from model.daily_bet_tracker import ledger_performance
from model.utils import american_to_implied_prob, blend_game_probs, format_odds, safe_float

st.set_page_config(
    page_title=theme.APP_TITLE,
    page_icon="⚡",
    layout="wide",
    initial_sidebar_state="auto",  # the slim icon rail on desktop; collapsed on phones
)

theme.inject_theme()

_LOCAL_TZ = pytz.timezone("America/New_York")


def _money(value):
    """Signed dollars: +$1.23 / -$6.55."""
    value = float(value)
    return f"{'-' if value < 0 else '+'}${abs(value):,.2f}"


def _stake_amount_label(value):
    return f"${float(value or 0):,.2f}"


def _on_set_balance():
    """Set-balance form callback (runs before the page renders)."""
    from model import account as account_mod

    new_bal = float(st.session_state.get("set_bal_input") or 0.0)
    include_pending = bool(st.session_state.get("set_bal_include_pending", True))
    try:
        # No ledger snapshot: set_balance re-reads the ledger inside the account lock,
        # so a settle that happens while the page is open can't be double-counted.
        balance = account_mod.set_balance(new_bal, reason="dashboard set",
                                          include_pending=include_pending)
    except Exception as e:
        st.session_state["acct_flash_error"] = f"Could not set balance: {e}"
        return
    added = round(float(balance) - new_bal, 2)
    if include_pending and added > 0:
        msg = f"DraftKings balance ${new_bal:,.2f} + ${added:,.2f} open stakes = ${balance:,.2f}"
    elif include_pending:
        msg = f"Balance set to ${balance:,.2f}"
    elif added > 0:
        msg = (f"Balance set to ${balance:,.2f}: tonight's bets treated as paid; "
               f"${added:,.2f} in future-dated open stakes added")
    else:
        msg = f"Balance set to ${balance:,.2f} (open stakes not added)"
    st.session_state["acct_flash"] = msg
    _reset_balance_form("set")


def _on_adjust_balance():
    """Manual-adjustment form callback (runs before the page renders)."""
    from model import account as account_mod

    amount = st.session_state.get("adj_amt") or 0.0
    reason = str(st.session_state.get("adj_reason") or "").strip()
    if not reason:
        st.session_state["acct_flash_error"] = "Reason is required for a manual adjustment."
        return
    try:
        new_total = account_mod.adjust_balance(amount, reason=reason)
    except Exception as e:
        st.session_state["acct_flash_error"] = f"Could not adjust balance: {e}"
        return
    st.session_state["acct_flash"] = f"Adjusted by {_money(amount)} — balance now ${new_total:,.2f}"
    _reset_balance_form("adjust")


_BALANCE_FORM_KEYS = {
    "set": ("set_bal_input", "set_bal_include_pending"),
    "adjust": ("adj_amt", "adj_reason"),
}


def _reset_balance_form(form):
    """Clear only the submitted form's fields; the other form keeps what was typed.

    (The set-balance pre-fill still refreshes after an adjustment via ``_set_bal_seed``.)
    """
    for key in _BALANCE_FORM_KEYS[form]:
        st.session_state.pop(key, None)


def _citation_md(c):
    """One Sources bullet; citations whose link was withheld render as plain text."""
    title = c.get("title") or c.get("url") or "Source"
    return f"- [{title}]({c['url']})" if c.get("url") else f"- {title}"


def format_time(commence_time):
    try:
        utc = datetime.fromisoformat(str(commence_time).replace("Z", "+00:00"))
        s = utc.astimezone(_LOCAL_TZ).strftime("%I:%M %p ET").lstrip("0")
        return s
    except Exception:
        return commence_time


def _sport_key(value, default="nba"):
    key = str(value or default).strip().lower()
    return key if key in ("nba", "nfl") else default


def _bet_market_blurb(bet_info):
    bet_type = str(bet_info.get("bet_type") or "moneyline")
    if bet_info.get("prop_type"):
        line = bet_info.get("line")
        line_txt = "" if line is None else f" {line}"
        return f"{bet_info['prop_type']} {str(bet_info.get('prediction') or '').upper()}{line_txt}"
    line = bet_info.get("line")
    has_line = line is not None and not (isinstance(line, float) and pd.isna(line))
    if bet_type == "spread":
        return f"Spread {float(line):+g}" if has_line else "Spread"
    if bet_type == "total":
        pred = str(bet_info.get("prediction") or "").upper()
        return f"Total {pred} {float(line):g}".strip() if has_line else f"Total {pred}".strip()
    if bet_type == "player_prop":
        return "Player prop"
    if bet_type == "parlay":
        return "Parlay"
    return "Moneyline"


@st.dialog("Add Bet")
def show_bet_dialog(bet_info):
    sport = _sport_key(bet_info.get("sport"), "nba")
    html_block(pill("NFL" if sport == "nfl" else "NBA", sport))
    st.markdown(f"**{bet_info.get('team_or_player', 'Unknown')}**")
    st.markdown(_bet_market_blurb(bet_info))

    stake = st.number_input("Stake ($)", min_value=1.0, value=10.0, step=5.0)
    actual_odds = st.number_input("Actual Odds", value=int(bet_info.get("odds", -110)), step=5)

    col1, col2 = st.columns(2)
    with col1:
        if st.button("Add Bet", width="stretch"):
            save_user_bet({
                "bet_type": bet_info.get("bet_type", "moneyline"),
                "game_id": bet_info.get("game_id"),
                "game_date": bet_info.get("game_date"),
                "team_or_player": bet_info.get("team_or_player"),
                "prop_type": bet_info.get("prop_type"),
                "line": bet_info.get("line"),
                "prediction": bet_info.get("prediction", "win"),
                "stake": stake,
                "odds": actual_odds,
                "model_prob": bet_info.get("model_prob"),
                "model_ev": bet_info.get("model_ev"),
                "sport": sport,
            })
            st.success(f"Added ${stake:.2f} bet!")
            st.rerun()
    with col2:
        if st.button("Cancel", width="stretch"):
            st.rerun()


def _load_db_team_stats():
    try:
        from model.database import get_latest_team_stats_deduped
        return get_latest_team_stats_deduped()
    except Exception as e:
        print(f"Database team stats load failed: {e}")
        return pd.DataFrame()


def _load_local_team_stats():
    try:
        stats = compute_local_team_stats()
        if stats is not None and not stats.empty:
            return stats
    except Exception as e:
        print(f"Local team stats failed: {e}")
    return _load_db_team_stats()


@st.cache_data(ttl=1200)
def load_team_data():
    team_stats = _load_local_team_stats()
    try:
        odds_df, remaining = fetch_nba_odds()
    except Exception as e:
        print(f"Error fetching odds: {e}")
        odds_df, remaining = pd.DataFrame(), 0
    return team_stats, odds_df, remaining


@st.cache_data(ttl=1200)
def load_player_props_data():
    try:
        props_df, remaining = fetch_player_props()
    except Exception as e:
        print(f"Error fetching player props: {e}")
        props_df, remaining = pd.DataFrame(), 0
    try:
        player_stats = compute_local_player_season_averages()
    except Exception as e:
        print(f"Local player averages failed: {e}")
        player_stats = pd.DataFrame()
    return props_df, player_stats, _load_local_team_stats(), remaining


@st.cache_data(ttl=1200, show_spinner=False)
def load_injuries(event_ids):
    if not event_ids:
        return {}
    try:
        return fetch_espn_injuries(event_ids=list(event_ids))
    except Exception as e:
        print(f"Error fetching ESPN injuries: {e}")
        return {}


def _event_ids(*frames):
    ids = set()
    for df in frames:
        if df is not None and not df.empty and "game_id" in df.columns:
            ids.update(str(g).replace("espn_", "") for g in df["game_id"].dropna().unique())
    return tuple(sorted(i for i in ids if i.isdigit()))


def load_slate_injuries():
    _, odds_df, _ = load_team_data()
    props_df = load_player_props_data()[0]
    return load_injuries(_event_ids(odds_df, props_df))


def _source_label(remaining):
    if remaining == "ESPN Free":
        return f"Source: {DEFAULT_BOOKMAKER} via ESPN (Free)"
    return f"API requests remaining: {remaining}"


def _injury_badge(status):
    st_l = str(status or "").strip().lower()
    if not st_l:
        return ""
    icon = "🔴" if st_l == "out" else ("🟠" if st_l == "doubtful" else "🟡")
    return f"{icon} {status}"


def _team_injury_line(team, injuries_by_team):
    rows = (injuries_by_team or {}).get(team) or []
    if not rows:
        return f"**{team}**: no injuries reported"
    return f"**{team}**: " + ", ".join(f"{r.get('player')} {_injury_badge(r.get('status'))}" for r in rows)


def _render_matchup_injuries(away, home, injuries_by_team):
    with st.expander(f"🩹 Injuries — {away} @ {home}", expanded=False):
        st.markdown(_team_injury_line(away, injuries_by_team))
        st.markdown(_team_injury_line(home, injuries_by_team))


def _render_side_line(label, odds, prob_label, prob, edge, ev):
    ev_str = f"+${ev:.2f}" if ev > 0 else f"-${abs(ev):.2f}"
    ev_pill = pill(f"EV {ev_str}", "ev" if ev > 0 else ("neg" if edge <= 0 else "info"))
    html_block(
        f'<div class="gd-row"><span><b>{esc(label)}</b> '
        f'<span class="gd-muted">{esc(format_odds(odds))}</span></span>{ev_pill}</div>'
        f'<div class="gd-muted" style="margin-bottom:.45rem">{esc(prob_label)}: {prob:.0%}'
        + (" · <span style='color:#6fd0f7;font-weight:600'>+EV</span>" if ev > 0 else "")
        + "</div>"
    )


def _render_recommended_column(title, tag_html, caption, df, bet_type, key_prefix):
    html_block(f'<div class="gd-row"><span class="gd-section">{esc(title)}</span>{tag_html}</div>')
    st.caption(caption)
    if df.empty:
        st.info(f"No +EV {bet_type} bets found.")
        return
    st.caption(f"{len(df)} +EV bets")
    is_spread = bet_type == "spread"
    for idx, bet in enumerate(df.head(5).to_dict("records"), 1):
        with ui_card(f"gdcard_rec_{key_prefix}_{idx}"):
            line_str = f"{bet['line']:+.1f} " if (is_spread and bet.get("line")) else ""
            metric_lbl = f"Cover {bet['model_prob']:.1%}" if is_spread else f"Edge {bet['edge']:.1%}"
            ev_pill = pill(f"EV +${bet['ev']:.2f}")
            html_block(
                f'<div class="gd-row"><span class="gd-name">#{idx} {esc(bet["team"])}</span>'
                f'<span class="gd-big">{esc(format_odds(bet["odds"]))}</span></div>'
                f'<div class="gd-muted">{esc(line_str)}vs {esc(bet["opponent"])} · '
                f'{esc(format_time(bet["commence_time"]))}</div>'
                f'<div class="gd-row" style="margin:.35rem 0 .7rem">'
                f'<span class="gd-muted">{esc(metric_lbl)}</span>{ev_pill}</div>'
            )
            if st.button("➕ Add", key=f"add_{key_prefix}_{bet['team']}_{idx}", width="stretch"):
                show_bet_dialog({
                    "bet_type": bet_type,
                    "game_id": bet.get("game_id"),
                    "game_date": bet.get("game_date"),
                    "team_or_player": bet["team"],
                    "prop_type": None,
                    "line": bet.get("line"),
                    "prediction": "cover" if is_spread else "win",
                    "odds": bet["odds"],
                    "model_prob": bet["model_prob"],
                    "model_ev": bet["ev"],
                })


def _render_kpi_row(perf):
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Total Bets", perf["total_bets"])
    c2.metric("Win Rate", f"{perf.get('win_rate', 0):.1f}%")
    roi = perf.get("roi", 0)
    c3.metric("ROI", f"{roi:+.1f}%", delta=f"{roi:.1f}%" if roi != 0 else None)
    c4.metric("Total Profit", _money(perf.get("total_profit", 0) or 0))


def _render_profit_chart(df, empty_msg):
    if df.empty:
        st.info(empty_msg)
    else:
        x = "bet" if "bet" in df.columns else None
        if x is None:
            df = df.reset_index().rename(columns={"index": "bet"})
            x = "bet"
        theme.profit_chart(df, x, "cumulative_profit", "Q", "Bet #")


def _compute_team_predictions(team_stats, odds_df):
    from model.predictor import predict_game, predict_spread
    if odds_df.empty:
        return [], [], []

    h2h_odds = odds_df[odds_df["market_type"] == "h2h"]
    spread_odds = odds_df[odds_df["market_type"] == "spreads"]
    if h2h_odds.empty:
        return [], [], []

    games = (
        h2h_odds[["game_id", "home_team", "away_team", "commence_time", "home_price", "away_price"]]
        .drop_duplicates()
        .sort_values("commence_time")
    )
    if not spread_odds.empty:
        sp = spread_odds[["game_id", "home_price", "away_price", "spread_point"]].rename(
            columns={"home_price": "home_spread_price", "away_price": "away_spread_price"}
        )
        games = games.merge(sp, on="game_id", how="left")

    all_preds = []
    for game in games.to_dict("records"):
        game_date = eastern_date(game["commence_time"])
        pred = predict_game(
            game["home_team"], game["away_team"], team_stats, include_injuries=False, game_date=game_date
        )
        if not pred:
            continue
        h_odds, a_odds = game["home_price"], game["away_price"]
        h_mkt, a_mkt = american_to_implied_prob(h_odds), american_to_implied_prob(a_odds)
        h_prob, a_prob = blend_game_probs(pred["home_win_prob"], pred["away_win_prob"], h_mkt, a_mkt)

        row = {
            "game_id": game["game_id"], "commence_time": game["commence_time"],
            "game_date": game_date, "is_live": has_tipped_off(game["commence_time"]),
            "home_team": game["home_team"], "away_team": game["away_team"],
            "home_win_prob": h_prob, "away_win_prob": a_prob,
            "home_raw_win_prob": pred["home_win_prob"], "away_raw_win_prob": pred["away_win_prob"],
            "home_odds": h_odds, "away_odds": a_odds,
            "home_market_prob": h_mkt, "away_market_prob": a_mkt,
            "home_edge": h_prob - h_mkt if h_mkt else 0,
            "away_edge": a_prob - a_mkt if a_mkt else 0,
            "home_ev": calculate_ev(h_prob, h_odds) or 0,
            "away_ev": calculate_ev(a_prob, a_odds) or 0,
            "home_kelly": calculate_kelly_criterion(h_prob, h_odds),
            "away_kelly": calculate_kelly_criterion(a_prob, a_odds),
            "predicted_winner": game["home_team"] if h_prob > a_prob else game["away_team"],
        }

        sp_pt = game.get("spread_point")
        if pd.notna(sp_pt):
            sp_pred = predict_spread(game["home_team"], game["away_team"], sp_pt, team_stats, game_date=game_date)
            if sp_pred:
                h_sp_o, a_sp_o = game.get("home_spread_price"), game.get("away_spread_price")
                h_sp_m = american_to_implied_prob(h_sp_o) if h_sp_o else 0.5
                a_sp_m = american_to_implied_prob(a_sp_o) if a_sp_o else 0.5
                row.update({
                    "spread_point": sp_pt,
                    "expected_margin": sp_pred["expected_margin"],
                    "home_cover_prob": sp_pred["home_cover_prob"],
                    "away_cover_prob": sp_pred["away_cover_prob"],
                    "home_spread_odds": h_sp_o,
                    "away_spread_odds": a_sp_o,
                    "home_spread_ev": (calculate_ev(sp_pred["home_cover_prob"], h_sp_o) or 0) if h_sp_o else 0,
                    "away_spread_ev": (calculate_ev(sp_pred["away_cover_prob"], a_sp_o) or 0) if a_sp_o else 0,
                    "home_spread_edge": sp_pred["home_cover_prob"] - h_sp_m,
                    "away_spread_edge": sp_pred["away_cover_prob"] - a_sp_m,
                })
        all_preds.append(row)

    ml_thr, sp_thr = EV_THRESHOLDS["moneyline"], EV_THRESHOLDS["spread"]
    ev_bets, spread_ev_bets = [], []
    for pred in all_preds:
        if pred["is_live"]:
            continue
        for side, prefix, team, opp in (("Home", "home", pred["home_team"], pred["away_team"]),
                                        ("Away", "away", pred["away_team"], pred["home_team"])):
            if pred[f"{prefix}_ev"] >= ml_thr:
                ev_bets.append({
                    "game_id": pred["game_id"], "game_date": pred["game_date"],
                    "team": team, "opponent": opp, "side": side, "bet_type": "moneyline",
                    "odds": pred[f"{prefix}_odds"], "model_prob": pred[f"{prefix}_win_prob"],
                    "market_prob": pred[f"{prefix}_market_prob"], "edge": pred[f"{prefix}_edge"],
                    "ev": pred[f"{prefix}_ev"], "kelly": pred[f"{prefix}_kelly"],
                    "commence_time": pred["commence_time"], "line": None,
                })
            sp_ev = pred.get(f"{prefix}_spread_ev")
            if sp_ev is not None and sp_ev >= sp_thr:
                sp_odds = pred[f"{prefix}_spread_odds"]
                sp_prob = pred[f"{prefix}_cover_prob"]
                spread_ev_bets.append({
                    "game_id": pred["game_id"], "game_date": pred["game_date"],
                    "team": team, "opponent": opp, "side": side, "bet_type": "spread",
                    "odds": sp_odds, "model_prob": sp_prob, "edge": pred[f"{prefix}_spread_edge"],
                    "ev": sp_ev, "kelly": calculate_kelly_criterion(sp_prob, sp_odds),
                    "commence_time": pred["commence_time"],
                    "line": pred["spread_point"] if side == "Home" else -pred["spread_point"],
                })

    return all_preds, ev_bets, spread_ev_bets


def _is_streamlit_apptest():
    """True under Streamlit's AppTest runner (existing dashboard tests)."""
    try:
        return bool(st.config.get_option("global.appTest"))
    except Exception:
        return False


def _capture_detail_slate(slate):
    """Archive scored detail-page candidates with no card, once per snapshot.

    Reuses the predictions the detail page already scored for display (no
    re-fetch, no re-predict) and skips an unchanged snapshot already archived
    in this session, so Streamlit reruns do not duplicate archives. AppTests
    never touch the live DB unless a test forces a temp DB path via session
    state (``nba_opportunities_db_path``) or the ``NBA_OPPORTUNITIES_DB_PATH``
    environment variable.
    """
    if not slate or not (slate.get("candidates") or slate.get("out_players")):
        return None
    forced_db = st.session_state.get("nba_opportunities_db_path") or os.environ.get("NBA_OPPORTUNITIES_DB_PATH")
    if not forced_db and _is_streamlit_apptest():
        return None
    fingerprint = slate_fingerprint(slate)
    seen = st.session_state.get("nba_detail_archive_seen")
    if not isinstance(seen, set):
        seen = set(seen or ())
        st.session_state["nba_detail_archive_seen"] = seen
    if fingerprint in seen:
        return None
    try:
        result = capture_slate(slate, db_path=forced_db or None)
    except Exception as exc:
        st.warning(f"NBA forecasts could not be archived. {exc}")
        return None
    seen.add(fingerprint)
    st.session_state["nba_detail_archive_seen"] = seen
    return result


def _get_active_sport():
    """Active sport for page routing. Missing/unknown values stay on NBA."""
    return "nfl" if st.session_state.get("sport") == "nfl" else "nba"


def _open_stakes_by_sport(ledger_bets, exclude_ids=None):
    from model.daily_bet_tracker import normalize_sport

    excluded = set(exclude_ids or ())
    totals = {"nba": 0.0, "nfl": 0.0}
    for bet in ledger_bets or []:
        if str(bet.get("status") or "").upper() != "PENDING":
            continue
        if bet.get("bet_id") in excluded:
            continue
        sport = normalize_sport(bet.get("sport"))
        totals[sport] = round(totals.get(sport, 0.0) + float(bet.get("stake") or 0.0), 2)
    return totals


def _render_account_card():
    """Shared balance card. Returns the loaded balance, or None when it is unset."""
    from model import account as account_mod

    acct = account_mod.load_account()
    bal = acct.get("balance")
    try:
        ledger_bets = account_mod.load_ledger_bets()
    except Exception:
        ledger_bets = []
    # Skip pending bets already declared final+paid, matching set_balance.
    excluded = acct.get("applied_bet_ids") or []
    pending = account_mod.pending_stakes(ledger_bets, exclude_ids=excluded)
    by_sport = _open_stakes_by_sport(ledger_bets, excluded)
    with ui_card("gdcard_account"):
        section("Account balance")
        # Form submits are handled in on_click callbacks (below), which run before this
        # page renders: the metric shows the new balance without st.rerun(), and the
        # result message is passed along in session state.
        _flash = st.session_state.pop("acct_flash", None)
        if _flash:
            st.success(_flash)
        _flash_error = st.session_state.pop("acct_flash_error", None)
        if _flash_error:
            st.error(_flash_error)
        default_bal = 0.0
        if acct.get("corrupt"):
            st.error("The account file (data/account.json) is corrupt, so the balance can't be read. "
                     "Fix or remove it, then set the balance again. Sizing uses equal payout until then.")
        elif bal is None:
            st.info("Account balance is not set. Growth sizing needs your real balance; using equal payout behavior when unset.")
        else:
            with st.container(key="kpi_balance"):
                st.metric("Current balance", f"${bal:,.2f}")
            if pending:
                nba_open = by_sport.get("nba") or 0.0
                nfl_open = by_sport.get("nfl") or 0.0
                if nba_open > 0 and nfl_open > 0:
                    stake_txt = (
                        f"${pending:,.2f} in open stakes "
                        f"(${nba_open:,.2f} NBA + ${nfl_open:,.2f} NFL)"
                    )
                elif nfl_open > 0:
                    stake_txt = f"${pending:,.2f} in open NFL stakes"
                else:
                    stake_txt = f"${pending:,.2f} in open NBA stakes"
                st.caption(
                    f"Includes {stake_txt} "
                    f"(DraftKings balance would be ${bal - pending:,.2f}).".replace("$", "\\$")
                )
            # The stored balance is pre-bet, so pre-fill the DraftKings (post-stake) view.
            default_bal = max(0.0, round(float(bal) - pending, 2))
        # Re-seed the field whenever the pre-fill changes (bets logged, a settle, a set or
        # adjust); otherwise a stale typed/pre-filled value could be resubmitted.
        if st.session_state.get("_set_bal_seed") != round(float(default_bal), 2):
            st.session_state.pop("set_bal_input", None)
            st.session_state["_set_bal_seed"] = round(float(default_bal), 2)
        with st.form("set_balance_form", clear_on_submit=False):
            # Stacked: balance, open-stakes checkbox, then a full-width submit button.
            sb_col1 = sb_col2 = st.container()
            sb_col1.number_input(
                "DraftKings balance ($)",
                min_value=0.0,
                value=float(default_bal),
                step=1.0,
                # Fixed key; re-seeded above when the pre-fill changes and after set/adjust.
                key="set_bal_input",
                help="Enter the DraftKings balance shown in the app.",
            )
            st.checkbox(
                "Add stakes of open NBA and NFL bets (uncheck only if ALL of tonight's bets are final "
                "and DraftKings has paid them)",
                value=True,
                key="set_bal_include_pending",
                help=(
                    "DraftKings excludes open stakes. Checked: add the stakes of open NBA and NFL bets. "
                    "Uncheck only if ALL of tonight's bets are final and DraftKings has paid "
                    "them: open bets dated today or earlier are then treated as paid (no stake "
                    "added, and the morning settle won't count them again). Bets for future "
                    "dates are still counted as open."
                ),
            )
            sb_col2.form_submit_button("Set balance", on_click=_on_set_balance, type="primary", width="stretch")
        if bal is None:
            st.caption("Set the account balance first to enable manual adjustments.")
        else:
            with st.expander("Manual adjustment (other sports, deposits)"):
                with st.form("adj_balance_form", clear_on_submit=False):
                    st.number_input("Amount (positive deposit, negative withdrawal)", value=0.0, step=1.0, key="adj_amt")
                    st.text_input("Reason", value="", key="adj_reason")
                    st.form_submit_button("Apply adjustment", on_click=_on_adjust_balance)
    return bal


# ===== Page: Top +EV Card =====
def page_card():
    if _get_active_sport() == "nfl":
        return nfl_views.render_nfl_card_page(_render_account_card)
    # Filled with the slate date, sizing method and goal once the card is assembled.
    hero_slot = st.empty()
    hero_slot.markdown(theme.hero_html(
        "Today's Top +EV Card", "Today's Top +EV Card",
        "Top N pre-game +EV picks from the trained models, sized by your preferences. "
        "Selections are remembered.",
    ), unsafe_allow_html=True)

    prefs = st.session_state.get("prefs", load_prefs())
    st.session_state["prefs"] = prefs
    # Seed each control's session state from the saved prefs instead of passing
    # `value=`/`index=`: a changing default alters widget identity (dropping every
    # second interaction), and a frozen default resets controls after visiting
    # another page (Streamlit forgets widget state for pages not rendered).
    _card_widget_prefs = {
        "card_bankroll": ("bankroll", lambda v: int(v)),
        "card_n_picks": ("n_picks", lambda v: int(v)),
        "card_parlay_enabled": ("parlay_enabled", bool),
        "card_max_props": ("max_props", int),
        "card_max_teams": ("max_teams", int),
        "card_parlay_stake": ("parlay_stake", lambda v: min(float(v), 199.0) if float(v) > 0 else 1.0),
        "card_min_ev_pct": ("min_ev_pct", lambda v: int(v)),
        "card_diversify": ("diversify", lambda v: bool(v)),
        "card_dk_mode": ("dk_mode", lambda v: bool(v)),
        "card_sizing_method": ("sizing_method", lambda v: v if v in ("growth", "equal") else "growth"),
        "card_whole_dollars": ("whole_dollars", lambda v: bool(v)),
    }
    _defaults = DEFAULT_PREFS
    for _key, (_pref, _coerce) in _card_widget_prefs.items():
        if _key not in st.session_state:
            _raw = st.session_state["prefs"].get(_pref, _defaults.get(_pref))
            try:
                st.session_state[_key] = _coerce(_raw)
            except (TypeError, ValueError):
                st.session_state[_key] = _coerce(_defaults.get(_pref))

    # Controls (each in its own compact card)
    c1, c2, c3, c4 = st.columns(4, gap="small")
    with c1, ui_card("gdcard_ctl_bankroll"):
        bankroll_val = st.slider(
            "Bankroll ($)", min_value=20, max_value=200, step=1, key="card_bankroll"
        )
    with c2, ui_card("gdcard_ctl_n_picks"):
        n_picks_val = st.slider("Number of bets", min_value=2, max_value=8, step=1, key="card_n_picks")
    with c3, ui_card("gdcard_ctl_parlay"):
        # Keep max_value constant: deriving it from the bankroll slider changes the
        # widget identity whenever the bankroll moves, resetting the parlay input.
        # The bankroll-vs-parlay check below validates the value.
        parlay_enabled = st.toggle("Include parlay", key="card_parlay_enabled",
                                   help="Requires at least two picks. Off keeps the budget for singles.")
        saved_stake = st.number_input(
            "Parlay kicker ($)", min_value=0.0, max_value=199.0,  # bankroll max (200) minus 1
            step=1.0, key="card_parlay_stake", disabled=not parlay_enabled,
        )
        parlay_stake_val = saved_stake if parlay_enabled else 0.0
    with c4, ui_card("gdcard_ctl_min_ev"):
        min_ev_pct_val = st.slider("Minimum EV %", min_value=0, max_value=100, step=1, key="card_min_ev_pct")

    c5, c6, c7, c8 = st.columns(4, gap="small")
    with c5, ui_card("gdcard_ctl_sizing"):
        sizing_method_val = st.radio(
            "Sizing method",
            options=["growth", "equal"],
            format_func=lambda x: "Growth-optimal (recommended)" if x == "growth" else "Equal payout",
            horizontal=True,
            key="card_sizing_method",
        )
    with c6, ui_card("gdcard_ctl_whole"):
        whole_dollars_val = st.checkbox(
            "Whole-dollar stakes",
            help="Round each single's stake to a whole dollar (DraftKings-friendly).",
            key="card_whole_dollars",
        )
    with c7, ui_card("gdcard_ctl_diversify"):
        diversify_val = st.checkbox("Prefer different games", key="card_diversify")
    with c8, ui_card("gdcard_ctl_dk"):
        dk_mode_val = st.checkbox("DraftKings Predictions mode (no 3-Pointers)", key="card_dk_mode")

    props_col, teams_col = st.columns(2)
    with props_col:
        max_props = st.slider("Maximum player props", 0, 8, key="card_max_props")
    with teams_col:
        max_teams = st.slider("Maximum team bets", 0, 8, key="card_max_teams")
    st.caption("The card may have fewer picks when limits apply. The NBA daily job uses these limits and the parlay toggle.")
    # Persist prefs when changed
    new_prefs = {
        "bankroll": int(bankroll_val),
        "n_picks": int(n_picks_val),
        "parlay_stake": float(saved_stake),
        "parlay_enabled": parlay_enabled,
        "max_props": max_props,
        "max_teams": max_teams,
        "min_ev_pct": int(min_ev_pct_val),
        "sizing_method": str(sizing_method_val),
        "diversify": bool(diversify_val),
        "dk_mode": bool(dk_mode_val),
        "whole_dollars": bool(whole_dollars_val),
    }
    if new_prefs != {k: st.session_state["prefs"].get(k) for k in new_prefs.keys()}:
        st.session_state["prefs"] = {**st.session_state["prefs"], **new_prefs}
        try:
            save_prefs(st.session_state["prefs"])
        except Exception as e:
            st.warning(f"Could not save prefs: {e}")

    col_main, col_side = st.columns([3, 1.1], gap="medium")
    with col_side:
        bal = _render_account_card()

    with col_main:
        if parlay_enabled and saved_stake <= 0:
            st.error("Enter a positive parlay stake compatible with the selected rounding.")
            return
        if parlay_enabled and whole_dollars_val and not float(saved_stake).is_integer():
            st.warning("Saved parlay stake is fractional with whole-dollar sizing; omitting parlay and building singles only.")
            parlay_stake_val = 0.0
        if parlay_stake_val > 0 and bankroll_val - parlay_stake_val < n_picks_val * (1 if whole_dollars_val else 0.01):
            st.warning("The parlay would leave too little for singles. This card uses singles only.")
            parlay_stake_val = 0.0

        include_threes = not bool(dk_mode_val)
        min_ev = float(min_ev_pct_val) / 100.0

        # A model promotion must invalidate both the Streamlit and disk caches.
        from model.predictor import model_revision
        @st.cache_data(ttl=1200, show_spinner=False)
        def _get_scored_slate_cached(include_threes_flag: bool, refresh_tick: int, use_saved: bool, revision):
            # A saved slate (written by the 3 PM job or an earlier load) makes the first load instant.
            if use_saved:
                saved = load_scored_slate(max_age_minutes=30, include_threes=include_threes_flag)
                if saved is not None:
                    generated = datetime.fromisoformat(saved["generated_at"].replace("Z", "+00:00"))
                    if generated.timestamp() >= max(revision) / 1e9:
                        return saved, "saved"
            # Score fresh
            scored = score_slate(include_threes=include_threes_flag)
            # Only persist the DK-mode slate (include_threes False). The 3 PM job writes
            # this file; rescores with 3-pointers included must not overwrite it.
            if not include_threes_flag:
                try:
                    save_scored_slate(scored)
                except Exception:
                    pass
            return scored, "fresh"

        refresh_tick = int(st.session_state.get("card_refresh_tick", 0))
        # After Refresh, rescore from live data instead of reusing the saved slate.
        use_saved = refresh_tick == 0
        with st.spinner("Scoring today's slate (about 10-20 seconds when not cached)..."):
            try:
                scored, src_mode = _get_scored_slate_cached(include_threes, refresh_tick, use_saved, model_revision())
            except Exception as e:
                st.error(f"Could not score/load slate: {e}")
                return

        slate_ts = str(scored.get("generated_at") or "")
        try:
            _ts = datetime.fromisoformat(slate_ts.replace("Z", "+00:00"))
            if _ts.tzinfo is not None:
                _ts = _ts.astimezone(pytz.timezone("US/Eastern"))
            slate_ts = _ts.strftime("%I:%M %p ET").lstrip("0")
        except ValueError:
            pass
        st.caption(f"Slate scored at {slate_ts} · {scored.get('source', '')}"
                   + (" · saved slate (press Refresh to rescan live odds)" if src_mode == "saved" else ""))
        if not any((c or {}).get("bet_type") == "player_prop" for c in (scored.get("candidates") or [])):
            st.caption("Player props aren't posted yet for this slate (DraftKings usually posts them "
                       "the day of the games); the card uses team bets only for now. Press Refresh later.")

        try:
            card = assemble_card(
                scored,
                bankroll=float(bankroll_val),
                parlay_stake=float(parlay_stake_val),
                max_props=max_props, max_teams=max_teams,
                n_picks=int(n_picks_val),
                min_ev=float(min_ev),
                diversify=bool(diversify_val),
                sizing_method=str(sizing_method_val),
                account_balance=bal,
                whole_dollars=bool(whole_dollars_val),
            )
        except Exception as e:
            st.error(f"Could not assemble card: {e}")
            return

        st.caption(
            f"slate {card.get('slate_date','')} · {card.get('eligible_count',0)} of {card.get('candidates_scored',0)} candidates ≥ {min_ev_pct_val}% EV"
        )
        if card.get("slate"):
            st.markdown(" · ".join(
                f"{format_time(g['commence_time'])} **{g['matchup']}**" + (" :red[🔴 LIVE]" if g.get("status") == "live" else "")
                for g in card["slate"]
            ))
        if card.get("live_games_skipped"):
            st.warning("🔴 Already tipped off (skipped — pre-game models only): " + ", ".join(card["live_games_skipped"]))

        from dashboard.nba_card import show_rankings
        show_rankings(scored, card)
        picks = card.get("picks") or []
        if not picks:
            st.info("No pre-game bets meet the current EV, review and exposure limits.")
            return

        _slate_date = str(card.get("slate_date") or "")
        _today = datetime.now(pytz.timezone("US/Eastern")).strftime("%Y-%m-%d")
        _when = "Today's"
        if _slate_date and _slate_date != _today:
            try:
                _when = datetime.strptime(_slate_date, "%Y-%m-%d").strftime("%a %b %-d") + " —"
            except ValueError:
                _when = f"{_slate_date} —"
        _card_title = f"{_when} Top {len(picks)} +EV Card"
        hero_slot.markdown(theme.hero_html("Today's Top +EV Card", _card_title), unsafe_allow_html=True)
        if len(picks) < int(n_picks_val):
            st.info(
                f"Only {len(picks)} of the {int(n_picks_val)} requested bets met EV, review and exposure limits. "
                f"Lower 'Minimum EV %' or loosen exposure limits to see more."
            )
        _sz_preview = card.get("sizing") or {}
        _whole_preview = bool(_sz_preview.get("whole_dollars"))
        _legs_preview = _sz_preview.get("legs") or []
        # Legs follow pick order; match by position when they line up, else by selection.
        if len(_legs_preview) == len(picks) and all(
            leg.get("selection") == pk.get("selection") for leg, pk in zip(_legs_preview, picks)
        ):
            _stakes_in_order = [leg.get("stake") for leg in _legs_preview]
        else:
            _by_sel = {leg.get("selection"): leg.get("stake") for leg in _legs_preview}
            _stakes_in_order = [_by_sel.get(pk.get("selection")) for pk in picks]
        _per_row = 3 if len(picks) != 4 else 2
        for _row_start in range(0, len(picks), _per_row):
            _cols = st.columns(_per_row, gap="small")
            for _offset, p in enumerate(picks[_row_start:_row_start + _per_row]):
                i = _row_start + _offset + 1
                if p.get("injury_status"):
                    _inj = pill(_injury_badge(p.get("injury_status")), "pending")
                elif p.get("injury_flag"):
                    _inj = pill("⚠️ Flag", "pending")
                else:
                    _inj = pill("✅ Clear", "win")
                _stake = _stakes_in_order[i - 1]
                if _stake is None:
                    _stake_html = ""
                else:
                    _stake_txt = f"${float(_stake):,.0f}" if _whole_preview else f"${float(_stake):.2f}"
                    _stake_html = f'<span class="gd-big">{esc(_stake_txt)} <span class="gd-muted">stake</span></span>'
                _ev = float(p.get("ev") or 0)
                with _cols[_offset], ui_card(f"gdcard_pick_{i}"):
                    html_block(
                        f'<div class="gd-row"><span class="gd-label">Pick #{i}</span>{_inj}</div>'
                        f'<div class="gd-name" style="margin:.2rem 0 .1rem">{esc(p.get("selection"))}</div>'
                        f'<div class="gd-muted">{esc(p.get("matchup"))} · {esc(format_time(p.get("commence_time")))}</div>'
                        f'<div class="gd-muted" style="margin-top:.35rem">DraftKings odds: '
                        f'<b style="color:#e6edf5">{esc(format_odds(p.get("odds")))}</b></div>'
                        f'<div class="gd-muted">Estimate {float(p.get("model_prob") or 0):.1%} vs break-even '
                        f'{float(p.get("market_prob") or 0):.1%}</div>'
                        f'<div class="gd-row" style="margin-top:.55rem">'
                        f'{pill(f"{_ev:+.1%} EV", "ev" if _ev > 0 else "neg")}{_stake_html}</div>'
                    )

        for p in picks:
            if p.get("prop_flags"):
                st.caption(f"Review **{p.get('selection')}** — {', '.join(p['prop_flags'])}")
            if p.get("injury_flag"):
                st.caption(f"⚠️ **{p.get('selection')}** — {p.get('injury_flag')}")
            if p.get("injury_note"):
                st.caption(f"🩹 **{p.get('selection')}** — {p.get('injury_note')}")
        for p in (card.get("passed_over") or [])[:5]:
            st.caption(f"⛔ Passed over **{p.get('selection')}** (EV {p.get('ev',0):+.1%}): {p.get('reason')}")

        sz = card.get("sizing")
        if not sz or sz.get("error"):
            st.warning(f"Sizing unavailable: {(sz or {}).get('error', 'no picks')}")
            return

        method_used = sz.get("method_used") or sz.get("method") or "equal"
        method_names = {"growth": "Growth-optimal", "equal": "Equal payout"}
        if len(sz.get("legs") or []) == 1:
            section(f"Sizing — {_stake_amount_label(sz.get('singles_budget', 0))} on 1 pick "
                    f"(of your ${float(bankroll_val):.2f} bankroll)")
        elif not sz.get("parlay_stake"):
            section(f"Sizing — ${sz.get('singles_budget',0):.2f} singles")
        else:
            section(f"Sizing — ${sz.get('bankroll',0):.2f} bankroll (${sz.get('singles_budget',0):.2f} singles + ${sz.get('parlay_stake',0):.2f} parlay)")
        st.caption(f"Method: **{method_names.get(method_used, method_used)}**")
        if sz.get("fallback_reason") and sz.get("method") != method_used and len(sz.get("legs") or []) != 1:
            st.warning(f"Using equal payout instead of growth-optimal: {sz.get('fallback_reason')}.")

        whole = bool(sz.get("whole_dollars"))

        def _stake_str(value):
            value = float(value or 0)
            return f"${value:,.0f}" if whole else f"${value:.2f}"

        size_rows = []
        for leg in sz.get("legs") or []:
            f1 = leg.get("min_decimal_odds")
            f1s = f"{f1:.2f}x" if f1 else "—"
            f2 = leg.get("min_decimal_odds_goal")
            # min_decimal_odds_goal can be None or 1.01 meaning any
            if f2 == 1.01:
                f2s = "any"
            elif f2:
                f2s = f"{f2:.2f}x"
            else:
                f2s = "—"
            # show higher of min_decimal_odds and min_decimal_odds_goal conceptually? The spec says:
            # "Don't take below" = the higher of min_decimal_odds and min_decimal_odds_goal
            try:
                f1n = float(f1) if f1 is not None else None
            except Exception:
                f1n = None
            try:
                f2n = float(f2) if f2 is not None and f2 != 1.01 else (1.01 if f2 == 1.01 else None)
            except Exception:
                f2n = None
            if f1n is not None and f2n is not None:
                dont_take = f"{max(f1n,f2n):.2f}x"
            elif f1n is not None:
                dont_take = f"{f1n:.2f}x"
            elif f2 == 1.01:
                dont_take = "any"
            elif f2n is not None:
                dont_take = f"{f2n:.2f}x"
            else:
                dont_take = "—"

            size_rows.append({
                "Pick": leg.get("selection"),
                "Odds (American)": format_odds(leg.get("odds")),
                "Decimal": f"{leg.get('decimal_odds',0):.2f}x",
                "Stake": _stake_str(leg.get("stake")),
                "Equal stake": _stake_str(leg.get("equal_stake")),
                "Pays": f"${leg.get('payout',0):.2f}",
                "Don't take below": dont_take,
            })
        par = sz.get("parlay") or {}
        if par.get("stake"):
            size_rows.append({
                "Pick": f"Parlay ({len(sz.get('legs') or [])} legs)",
                "Odds (American)": format_odds(par.get("american_odds")),
                "Decimal": f"{par.get('decimal_odds',0):.2f}x",
                "Stake": _stake_str(par.get("stake")),
                "Equal stake": "—",
                "Pays": f"${par.get('payout',0):.2f}",
                "Don't take below": "—",
            })
        st.dataframe(pd.DataFrame(size_rows), hide_index=True, width="stretch")

        # Headline: goal/guarantee
        goal_k = sz.get("goal_k")
        goal_ladder = sz.get("goal_ladder") or []
        n_legs = len(sz.get("legs") or [])
        mwp = sz.get("min_winners_for_profit")
        _hero_meta = (
            f"<b>{esc(method_names.get(method_used, method_used))}</b> sizing · "
            f"<b>${float(bankroll_val):,.0f}</b> bankroll"
        )
        if n_legs > 1 and mwp is not None:
            _hero_meta += f" · Profitable whenever at least <b>{int(mwp)} of {n_legs}</b> win"
        hero_slot.markdown(theme.hero_html("Today's Top +EV Card", _card_title, _hero_meta),
                           unsafe_allow_html=True)
        min_profit = float(sz.get("min_profit", 1) or 0)
        summary = sz.get("outcome_summary") or []

        def _worst_net(k):
            row = next((r for r in summary if r.get("k") == k), None)
            worst = row.get("min_net") if row else None
            return None if worst is None else float(worst)

        if n_legs == 1:
            st.warning("⚠️ " + (sz.get("fallback_reason") or
                                "Only 1 pick met EV, review and exposure limits; no winner-count guarantee") + ".")
        elif mwp == 1:
            st.success(f"**Even 1 winner out of {n_legs} is profitable at these prices.**")
        elif mwp is not None:
            st.markdown(f"**Profitable whenever at least {mwp} of {n_legs} win.**")
        if n_legs == 1:
            pass
        elif goal_k is not None:
            missed = sorted(k for k in goal_ladder if k < goal_k)
            if missed:
                skipped = missed[0]
                worst = _worst_net(skipped)
                if worst is not None and worst > 0:
                    st.info(
                        f"Goal: {skipped} of {n_legs} winners profit but can't guarantee the "
                        f"${min_profit:.0f} minimum (worst case {_money(worst)}); "
                        f"any {goal_k} of {n_legs} is guaranteed."
                    )
                else:
                    worst_text = f" (worst case {_money(worst)})" if worst is not None else ""
                    st.info(
                        f"Goal: {skipped} of {n_legs} winners can lose{worst_text}; "
                        f"any {goal_k} of {n_legs} is guaranteed (at least ${min_profit:.0f} profit)."
                    )
            else:
                st.success(f"Goal met: any {goal_k} of {n_legs} winners is guaranteed profit "
                           f"(at least ${min_profit:.0f}).")
        else:
            tried = " or ".join(f"{k} of {n_legs}" for k in goal_ladder) or "a majority"
            profitable_majority = [
                r for r in summary
                if r.get("k") is not None and int(r["k"]) >= 2
                and int(r["k"]) * 2 > n_legs
                and r.get("min_net") is not None and float(r["min_net"]) > 0
            ]
            if profitable_majority:
                best = min(profitable_majority, key=lambda r: int(r["k"]))
                st.warning(
                    f"No winner count guarantees the ${min_profit:.0f} minimum at these prices: "
                    f"{best['k']} of {n_legs} winners still profit (worst case "
                    f"{_money(float(best['min_net']))}), but nothing is guaranteed. "
                    f"Check the outcome table before betting."
                )
            else:
                st.warning(f"No winner-count guarantee at these prices (tried {tried}). Check the outcome table before betting.")

        # Outcome metrics
        section("Outcome metrics (by number of winners)")
        summary = sz.get("outcome_summary") or []
        if summary:
            srows, _tints = [], []
            for row in summary:
                mn = row.get("min_net")
                mx = row.get("max_net")
                if mn is None or mx is None:
                    netr = "—"
                elif abs(float(mn) - float(mx)) < 1e-9:
                    netr = f"{_money(mn)}"
                else:
                    netr = f"{_money(mn)} to {_money(mx)}"
                pb = row.get("prob_blended")
                _tints.append(
                    "rgba(34,197,94,.13)" if mn is not None and float(mn) > 0
                    else ("rgba(239,68,68,.13)" if mx is not None and float(mx) < 0 else "")
                )
                srows.append({
                    "Winners": row.get("label"),
                    "Net range": netr,
                    "Blended prob": f"{pb:.1%}" if pb is not None else "—",
                })
            _out_df = pd.DataFrame(srows)

            def _tint_row(r):
                tint = _tints[r.name]
                return [f"background-color: {tint}" if tint else ""] * len(r)

            st.dataframe(_out_df.style.apply(_tint_row, axis=1), hide_index=True, width="stretch")
        if sz.get("expected_net") is not None:
            st.caption(f"Model expected net: {_money(sz.get('expected_net'))}")
        if sz.get("expected_net_blended") is not None:
            st.caption(f"Blended expected net: {_money(sz.get('expected_net_blended'))}")

        # Comparison
        eq = sz.get("equal_payout_comparison") or {}
        if eq.get("stakes"):
            with st.expander("Growth-optimal vs equal payout"):
                def _worst_at(summary, k):
                    row = next((r for r in summary or [] if r.get("k") == k), None)
                    return f"{_money(row['min_net'])}" if row and row.get("min_net") is not None else "—"
                k_cmp = goal_k or (n_legs // 2 + 1)
                legs = sz.get("legs") or []
                cmp_rows = []
                for name, stakes, exp_m, exp_b, summary in (
                    ("This card", [l.get("stake", 0) for l in legs], sz.get("expected_net"),
                     sz.get("expected_net_blended"), sz.get("outcome_summary")),
                    ("Equal payout", eq.get("stakes") or [], eq.get("expected_net"),
                     eq.get("expected_net_blended"), eq.get("outcome_summary")),
                ):
                    row = {"Sizing": name}
                    for leg, stake in zip(legs, stakes):
                        row[leg.get("selection")] = _stake_str(stake)
                    row["Expected net (model)"] = f"{_money(exp_m)}" if exp_m is not None else "—"
                    row["Expected net (blended)"] = f"{_money(exp_b)}" if exp_b is not None else "—"
                    row[f"Worst with {k_cmp} of {n_legs}"] = _worst_at(summary, k_cmp)
                    cmp_rows.append(row)
                st.dataframe(pd.DataFrame(cmp_rows), hide_index=True, width="stretch")
                st.caption("Blended = halfway between the model's probability and the market's no-vig probability.")

        # Log bets
        n_bets = len(picks) + (1 if (par.get("stake") or 0) > 0 and len(picks) >= 2 else 0)
        if st.button(f"Log all bets ({n_bets} entries)", type="primary", key="log_all_bets_btn"):
            try:
                added = log_card_bets(picks, sz)
                if added:
                    st.success(f"Logged: {', '.join(added)}")
                else:
                    st.info("No new bets logged (already present?).")
            except Exception as e:
                st.error(f"Could not log bets: {e}")


# ===== Page: Team Bets =====
def page_team_bets():
    if _get_active_sport() == "nfl":
        return nfl_views.render_nfl_team_bets_page(show_bet_dialog)
    from model.predictor import predict_game, predict_spread

    with st.spinner("Loading team data..."):
        try:
            team_stats, odds_df, remaining = load_team_data()
        except Exception as e:
            st.error(f"Error loading data: {e}")
            return

    if odds_df.empty:
        st.warning("No games available right now. Check back closer to game time.")
        st.info(_source_label(remaining))
        return

    injuries_by_team = load_slate_injuries()
    all_preds, ev_bets, spread_ev_bets = _compute_team_predictions(team_stats, odds_df)
    if not all_preds:
        st.warning("Could not generate predictions.")
        return

    # Archive every scored pre-game team side (even below the +EV thresholds)
    # from the predictions already computed above, with no card attached.
    try:
        _capture_detail_slate(build_team_slate(all_preds, injuries_by_team))
    except Exception as exc:
        st.warning(f"NBA forecasts could not be archived. {exc}")

    ml_thr, sp_thr = EV_THRESHOLDS["moneyline"], EV_THRESHOLDS["spread"]

    ev_bets_df = pd.DataFrame(ev_bets).sort_values("ev", ascending=False) if ev_bets else pd.DataFrame()
    spread_ev_bets_df = pd.DataFrame(spread_ev_bets).sort_values("ev", ascending=False) if spread_ev_bets else pd.DataFrame()

    best_ev = max([0] + [b["ev"] for b in ev_bets + spread_ev_bets])
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Games Today", len(all_preds))
    c2.metric("+EV Bets", len(ev_bets) + len(spread_ev_bets))
    c3.metric("Best EV", f"+${best_ev:.2f}" if best_ev > 0 else "None")
    c4.metric("Live / Upcoming", f"{sum(p['is_live'] for p in all_preds)} / {sum(not p['is_live'] for p in all_preds)}")
    st.caption(_source_label(remaining))

    col_games, col_bets = st.columns([3, 2], gap="medium")
    with col_games:
        section("Today's Games", "Sorted by tip-off time")
        for g_idx, pred in enumerate(all_preds):
            home, away = pred["home_team"], pred["away_team"]
            with ui_card(f"gdcard_game_{g_idx}"):
                live_html = (
                    pill("🔴 LIVE", "live")
                    + ' <span class="gd-muted">pre-game prices only, excluded from +EV</span>'
                ) if pred["is_live"] else ""
                html_block(
                    f'<div class="gd-row" style="margin-bottom:.5rem">'
                    f'<span class="gd-name">{esc(away)} @ {esc(home)}</span>'
                    f'<span><span class="gd-muted">{esc(format_time(pred["commence_time"]))}</span> {live_html}</span></div>'
                )
                col_ml, col_spread = st.columns(2, gap="small")
                with col_ml, ui_card(f"gdcard_game_{g_idx}_ml"):
                    html_block('<div class="gd-label" style="margin-bottom:.3rem">Moneyline</div>')
                    _render_side_line(home, pred["home_odds"], "Win", pred["home_win_prob"], pred["home_edge"], pred["home_ev"])
                    _render_side_line(away, pred["away_odds"], "Win", pred["away_win_prob"], pred["away_edge"], pred["away_ev"])
                with col_spread, ui_card(f"gdcard_game_{g_idx}_sp"):
                    html_block('<div class="gd-label" style="margin-bottom:.3rem">Spread</div>')
                    sp_pt = pred.get("spread_point")
                    if sp_pt is not None and pd.notna(sp_pt):
                        _render_side_line(f"{home} {sp_pt:+.1f}", pred.get("home_spread_odds"), "Cover",
                                          pred.get("home_cover_prob", 0.5), pred.get("home_spread_edge", 0), pred.get("home_spread_ev", 0))
                        _render_side_line(f"{away} {-sp_pt:+.1f}", pred.get("away_spread_odds"), "Cover",
                                          pred.get("away_cover_prob", 0.5), pred.get("away_spread_edge", 0), pred.get("away_spread_ev", 0))
                    else:
                        st.caption("Not available")
                html_block(
                    f'<div class="gd-muted" style="margin:.5rem 0 .3rem">Pick: '
                    f'<b style="color:#e6edf5">{esc(pred["predicted_winner"])}</b> · '
                    f'Margin: {pred.get("expected_margin", 0):+.1f}</div>'
                )
                _render_matchup_injuries(away, home, injuries_by_team)

    with col_bets:
        section("Recommended Bets")
        col_ml_b, col_sp_b = st.columns(2, gap="small")
        with col_ml_b:
            _render_recommended_column(
                "Moneyline", pill("✓ Profitable", "win"), f"Min EV: ${ml_thr:.2f}",
                ev_bets_df, "moneyline", "ml",
            )
        with col_sp_b:
            _render_recommended_column(
                "Spread", pill("⚠ High Threshold", "pending"), f"Min EV: ${sp_thr:.2f} (historically losing)",
                spread_ev_bets_df, "spread", "spread",
            )


# ===== Page: Player Props =====
def page_player_props():
    if _get_active_sport() == "nfl":
        return nfl_views.render_nfl_player_props_page(show_bet_dialog, _render_account_card)
    from model.predictor import PlayerStatPredictor, predict_player_prop
    from dashboard.player_props import BLEND_WEIGHT, MAX_DISAGREEMENT, apply_pricing

    section("Player Props")
    with ui_card("gdcard_pp_controls"):
        col1, col2, col3, col4 = st.columns(4, gap="medium", vertical_alignment="center")
        prop_options = ["All"] + list(dict.fromkeys(PROP_TYPE_MAP.values()))
        prop_filter = col1.selectbox("Prop Type", prop_options, key="prop_filter")
        min_ev = col2.slider("Minimum EV", 0.0, 0.50, 0.0, 0.05, key="min_ev_pp")
        profitable_only = col3.checkbox(
            "Profitable types only", value=False,
            help="Show only Rebounds (historically profitable).",
            key="profitable_only_pp",
        )
        hide_threes = col4.checkbox(
            "Hide 3-Pointers (DK Predictions mode)", value=True, key="hide_threes_pp",
        )

    with st.spinner("Loading player props..."):
        props_df, player_stats, team_stats, remaining = load_player_props_data()

    if props_df.empty:
        st.warning("No player props available right now.")
        st.info(_source_label(remaining))
        return

    injuries_by_team = load_slate_injuries()
    if hide_threes:
        props_df = props_df[props_df["prop_type"] != "3-Pointers"]
    live_games = {
        g for g, t in props_df[["game_id", "commence_time"]].drop_duplicates().itertuples(index=False)
        if has_tipped_off(t)
    }
    if live_games:
        st.warning(f"🔴 {len(live_games)} game(s) already tipped off — excluded from pre-game +EV list.")
        props_df = props_df[~props_df["game_id"].isin(live_games)]

    main_count = int(props_df["line"].notna().sum()) if "line" in props_df.columns else 0
    alt_count = sum(len(a) for a in props_df.get("alternates", []) if isinstance(a, list))
    st.caption(f"Found {main_count} main lines, {alt_count} alternates | {_source_label(remaining)}")
    st.caption(
        f"Pricing matches the +EV card: {BLEND_WEIGHT:.0%} raw model probability and "
        f"{(1 - BLEND_WEIGHT):.0%} no-vig market probability. Lines where the two disagree by "
        f"{MAX_DISAGREEMENT * 100:.0f}+ points, or where a fair price is missing, are held for review "
        f"and excluded from +EV."
    )

    predictor = PlayerStatPredictor()
    if not player_stats.empty:
        predictor.load_player_stats(player_stats)

    prop_predictions = []
    # Every scored main/alternate line, kept for opportunity capture even when
    # the display filters below drop it from prop_predictions.
    scored_for_archive = []
    for prop in props_df.to_dict("records"):
        ptype = prop.get("prop_type", "")
        if (prop_filter != "All" and ptype != prop_filter) or (profitable_only and ptype not in PROFITABLE_PROP_TYPES):
            continue
        if pd.isna(prop.get("line")):
            continue

        is_home_player = prop.get("team", "") == prop.get("home_team", "")
        opponent = prop.get("away_team", "") if is_home_player else prop.get("home_team", "")
        game_date = eastern_date(prop.get("commence_time"))
        main_pred = predict_player_prop(
            player_name=prop.get("player_name", ""), prop_type=ptype, line=prop.get("line", 0),
            over_odds=prop.get("over_price"), under_odds=prop.get("under_price"),
            player_predictor=predictor, player_stats_df=player_stats,
            opponent_team=opponent, team_stats_df=team_stats, is_home=is_home_player,
            game_date=game_date,
        )
        if not main_pred:
            continue
        main_pred = apply_pricing(main_pred, prop.get("over_price"), prop.get("under_price"))

        injury = get_player_injury_status(prop.get("player_name", ""), injuries_by_team) or {}
        main_pred.update({
            "game_time": prop.get("commence_time", ""),
            "game_id": prop.get("game_id"),
            "commence_time": prop.get("commence_time", ""),
            "game_date": game_date,
            "matchup": f"{prop.get('away_team', '')} @ {prop.get('home_team', '')}",
            "opponent": opponent,
            "home_team": prop.get("home_team", ""),
            "away_team": prop.get("away_team", ""),
            "team": prop.get("team", ""),
            "injury_status": injury.get("status"),
            "injury_comment": injury.get("comment"),
        })

        prop_thr = EV_THRESHOLDS["player_prop"].get(ptype, 0.12)
        ev_alternates = []
        review_alternates = []
        scored_alternates = []
        for alt in (prop.get("alternates") if isinstance(prop.get("alternates"), list) else ()):
            if alt.get("line") is None:
                continue
            alt_pred = predict_player_prop(
                player_name=prop.get("player_name", ""), prop_type=ptype, line=alt["line"],
                over_odds=alt.get("over_price"), under_odds=alt.get("under_price"),
                player_predictor=predictor, player_stats_df=player_stats,
                opponent_team=opponent, team_stats_df=team_stats, is_home=is_home_player,
                game_date=game_date,
            )
            if not alt_pred:
                continue
            alt_pred = apply_pricing(alt_pred, alt.get("over_price"), alt.get("under_price"))
            alt_row = {
                "line": alt["line"], "over_odds": alt.get("over_price"), "under_odds": alt.get("under_price"),
                "over_prob": alt_pred.get("over_prob"), "under_prob": alt_pred.get("under_prob"),
                "over_raw_prob": alt_pred.get("over_raw_prob"), "under_raw_prob": alt_pred.get("under_raw_prob"),
                "over_novig_prob": alt_pred.get("over_novig_prob"),
                "under_novig_prob": alt_pred.get("under_novig_prob"),
                "over_market_prob": alt_pred.get("over_market_prob"),
                "under_market_prob": alt_pred.get("under_market_prob"),
                "over_ev": safe_float(alt_pred.get("over_ev")), "under_ev": safe_float(alt_pred.get("under_ev")),
                "best_ev": safe_float(alt_pred.get("best_ev")),
                "recommendation": alt_pred.get("recommendation", "PASS"),
                "needs_review": bool(alt_pred.get("needs_review")),
                "review_reasons": list(alt_pred.get("review_reasons") or []),
                "review_flags": list(alt_pred.get("review_flags") or []),
                "exclude_reasons": list(alt_pred.get("exclude_reasons") or []),
                "fair_prices_missing": bool(alt_pred.get("fair_prices_missing")),
                "disagreement_pp": alt_pred.get("disagreement_pp"),
                "predicted_value": alt_pred.get("predicted_value"),
                "predicted_minutes": alt_pred.get("predicted_minutes"),
                "method": alt_pred.get("method"),
                "uncertainty": alt_pred.get("uncertainty", ""),
            }
            scored_alternates.append(alt_row)
            if alt_row["needs_review"]:
                review_alternates.append(alt_row)
            elif alt_row["best_ev"] >= prop_thr:
                ev_alternates.append(alt_row)
        main_pred["ev_alternates"] = ev_alternates
        main_pred["review_alternates"] = review_alternates
        main_pred["scored_alternates"] = scored_alternates
        scored_for_archive.append(main_pred)
        if main_pred.get("best_ev", 0) >= min_ev or ev_alternates:
            prop_predictions.append(main_pred)

    # Archive every scored pre-game prop side (main and alternate, even lines
    # the Minimum EV / +EV / review display filters dropped) from the
    # predictions already computed above, with no card attached.
    try:
        _capture_detail_slate(build_prop_slate(scored_for_archive, injuries_by_team))
    except Exception as exc:
        st.warning(f"NBA forecasts could not be archived. {exc}")

    if not prop_predictions:
        st.info("No player props match your criteria.")
        return

    def _clean_ranking_ev(prop_row):
        # Rank by highest clean EV only; a held main's EV must never affect ranking.
        main_ev = 0.0 if prop_row.get("needs_review") else safe_float(prop_row.get("best_ev"))
        alt_ev = max((safe_float(a.get("best_ev")) for a in (prop_row.get("ev_alternates") or [])), default=0.0)
        return max(main_ev, alt_ev)

    prop_predictions.sort(key=_clean_ranking_ev, reverse=True)
    ev_props = [
        p for p in prop_predictions
        if str(p.get("injury_status") or "").lower() != "out"
        and (
            (
                not p.get("needs_review")
                and (p.get("best_ev", 0) >= EV_THRESHOLDS["player_prop"].get(p.get("prop_type", ""), 0.12)
                     or p.get("ev_alternates"))
            )
            # A reviewed main line must not hide its clean alternates.
            or (p.get("needs_review") and p.get("ev_alternates"))
        )
    ]
    review_props = [
        p for p in prop_predictions
        if str(p.get("injury_status") or "").lower() != "out"
        and (p.get("needs_review") or p.get("review_alternates"))
    ]
    review_lines = (
        sum(1 for p in review_props if p.get("needs_review"))
        + sum(len(p.get("review_alternates") or []) for p in review_props)
    )
    out_players = sorted({p["player_name"] for p in prop_predictions if str(p.get("injury_status") or "").lower() == "out"})
    if out_players:
        html_block('<div style="color:#f87171;font-size:.88rem;margin:.2rem 0 .4rem">● Listed Out by ESPN '
                   '(excluded from +EV list): ' + esc(", ".join(out_players)) + "</div>")

    if review_props:
        with st.expander(f"⚠️ Needs review — excluded from +EV ({review_lines} line(s))"):
            st.caption(
                "The raw model and no-vig market disagree by at least "
                f"{MAX_DISAGREEMENT * 100:.0f} points, or a fair price is missing. These lines stay "
                "visible here but are never recommended until the numbers line up."
            )
            for p in review_props[:20]:
                reasons = p.get("review_reasons") or []
                if reasons:
                    st.markdown(f"**{p['player_name']}** · {p['prop_type']} {p['line']} — " + "; ".join(reasons))
                for alt in p.get("review_alternates") or []:
                    st.caption(
                        f"Alt {alt['line']}: " + "; ".join(alt.get("review_reasons") or ["needs review"])
                    )

    if ev_props:
        section(f"+EV Player Props ({len(ev_props)} found)")
        if review_props:
            st.caption(f"{review_lines} line(s) held for review are not counted above.")
        _shown = ev_props[:20]
        for _row_start in range(0, len(_shown), 2):
            _grid = st.columns(2, gap="small")
            for _offset, prop in enumerate(_shown[_row_start:_row_start + 2]):
                idx = _row_start + _offset + 1
                main_reviewed = bool(prop.get("needs_review"))
                rec = "PASS" if main_reviewed else prop.get("recommendation", "PASS")
                best_ev = safe_float(prop.get("best_ev"))
                over_ev, under_ev = safe_float(prop.get("over_ev")), safe_float(prop.get("under_ev"))
                over_prob, under_prob = safe_float(prop.get("over_prob"), 0.5), safe_float(prop.get("under_prob"), 0.5)
                over_raw, under_raw = prop.get("over_raw_prob"), prop.get("under_raw_prob")
                over_fair, under_fair = prop.get("over_novig_prob"), prop.get("under_novig_prob")
                over_detail = (
                    f"raw {over_raw:.1%} · no-vig {over_fair:.1%}"
                    if over_raw is not None and over_fair is not None else "fair price unavailable"
                )
                under_detail = (
                    f"raw {under_raw:.1%} · no-vig {under_fair:.1%}"
                    if under_raw is not None and under_fair is not None else "fair price unavailable"
                )
                ev_alts = prop.get("ev_alternates", [])
                with _grid[_offset], ui_card(f"gdcard_prop_{idx}"):
                    badge = _injury_badge(prop.get("injury_status"))
                    if main_reviewed:
                        ev_pill = pill("⚠ main held for review", "pending")
                    else:
                        ev_pill = pill(f"+${best_ev:.2f} EV", "ev") if best_ev > 0 else pill(f"${best_ev:.2f}", "neg")
                    alts_pill = f" {pill(f'+{len(ev_alts)} alt(s)', 'info')}" if ev_alts else ""
                    html_block(
                        f'<div class="gd-row"><span class="gd-name">#{idx} {esc(prop["player_name"])}'
                        f' <span class="gd-muted">· {esc(prop.get("team", ""))}</span></span>'
                        f'<span>{ev_pill}{alts_pill}</span></div>'
                        f'<div class="gd-big" style="margin:.15rem 0">{esc(prop["prop_type"])} '
                        f'<span class="gd-muted" style="font-weight:500">{esc(badge)}</span></div>'
                        f'<div class="gd-muted">Line <b style="color:#e6edf5">{esc(prop["line"])}</b> · '
                        f'Proj <b style="color:#e6edf5">{prop["predicted_value"]:.1f}</b> · '
                        f'Edge {prop["edge"]:.1%} · {esc(format_time(prop.get("game_time", "")))}</div>'
                    )
                    if main_reviewed:
                        st.caption(
                            "⚠️ Main line held for review (never recommended): "
                            + "; ".join(prop.get("review_reasons") or ["needs review"])
                        )
                    if prop.get("minutes_flags"):
                        st.caption("🕒 Minutes watch: " + "; ".join(prop["minutes_flags"]))
                    if badge:
                        st.caption(f"⚠️ ESPN injury report: {prop['injury_status']} — {prop.get('injury_comment') or 'no detail'}")
                    team_outs = [
                        r.get("player") for r in injuries_by_team.get(prop.get("team"), [])
                        if str(r.get("status") or "").lower() == "out" and r.get("player") != prop["player_name"]
                    ]
                    if team_outs:
                        st.caption(f"🩹 {prop.get('team')} teammates Out: {', '.join(team_outs)}")
                    st.markdown(
                        f"**OVER** {format_odds(prop.get('over_odds'))} | Estimate: {over_prob:.1%} "
                        f"({over_detail}) | EV: ${over_ev:+.2f}{' ⬅️' if rec == 'OVER' else ''}"
                    )
                    st.markdown(
                        f"**UNDER** {format_odds(prop.get('under_odds'))} | Estimate: {under_prob:.1%} "
                        f"({under_detail}) | EV: ${under_ev:+.2f}{' ⬅️' if rec == 'UNDER' else ''}"
                    )
                    for alt in ev_alts[:3]:
                        ar = alt.get("recommendation", "PASS")
                        ao = alt["over_odds"] if ar == "OVER" else alt["under_odds"]
                        ap = safe_float(alt.get("over_prob") if ar == "OVER" else alt.get("under_prob"), 0.5)
                        alt_raw = alt.get("over_raw_prob") if ar == "OVER" else alt.get("under_raw_prob")
                        alt_fair = alt.get("over_novig_prob") if ar == "OVER" else alt.get("under_novig_prob")
                        alt_detail = (
                            f"raw {alt_raw:.1%} · no-vig {alt_fair:.1%}"
                            if alt_raw is not None and alt_fair is not None else "fair price unavailable"
                        )
                        st.markdown(
                            f"📈 **+EV Alt:** {ar} {alt['line']} @ {format_odds(ao)} | Estimate: {ap:.1%} "
                            f"({alt_detail}) | EV: :green[+${alt['best_ev']:.2f}]"
                        )
                    alt_reviews = prop.get("review_alternates") or []
                    if alt_reviews:
                        st.caption(
                            f"⚠️ {len(alt_reviews)} alternate line(s) held for review and excluded: "
                            + "; ".join(
                                f"{a['line']} ({'; '.join(a.get('review_reasons') or ['needs review'])})"
                                for a in alt_reviews[:3]
                            )
                        )
                    if not main_reviewed and rec in ("OVER", "UNDER") and st.button(
                        "➕ Add to My Bets", key=f"add_prop_{prop['player_name']}_{prop['prop_type']}_{idx}",
                        type="primary",
                    ):
                        show_bet_dialog({
                            "bet_type": "player_prop",
                            "game_id": prop.get("game_id"),
                            "game_date": prop.get("game_date"),
                            "team_or_player": prop["player_name"], "prop_type": prop["prop_type"],
                            "line": prop["line"], "prediction": rec.lower(),
                            "odds": prop["over_odds"] if rec == "OVER" else prop["under_odds"],
                            "model_prob": over_prob if rec == "OVER" else under_prob,
                            "model_ev": best_ev,
                        })
    else:
        st.info("No +EV player props found. All props have negative expected value.")

    with st.expander(f"View All Props ({len(prop_predictions)})"):
        for p in prop_predictions:
            over_missing, under_missing = p.get("over_ev") is None, p.get("under_ev") is None
            oe, ue = safe_float(p.get("over_ev")), safe_float(p.get("under_ev"))
            o_txt = f"${oe:+.2f}" if not over_missing else "n/a"
            u_txt = f"${ue:+.2f}" if not under_missing else "n/a"
            o_color = "gray" if over_missing else ("green" if oe > 0 else "red")
            u_color = "gray" if under_missing else ("green" if ue > 0 else "red")
            alts = len(p.get("ev_alternates", []))
            review = (
                " | ⚠️ review" if p.get("needs_review")
                else (" | ⚠️ alt review" if p.get("review_alternates") else "")
            )
            rec_label = "PASS" if p.get("needs_review") else p.get("recommendation", "PASS")
            st.markdown(
                f"**{p['player_name']}** {_injury_badge(p.get('injury_status'))} - {p['prop_type']} | Line: {p['line']} | Pred: {p['predicted_value']:.1f} | "
                f"O: :{o_color}[{o_txt}] / U: :{u_color}[{u_txt}] | "
                f"Rec: **{rec_label}**{f' | +{alts} alts' if alts else ''}{review}"
            )
            if p.get("needs_review"):
                st.caption("Review: " + "; ".join(p.get("review_reasons") or []))


# ===== Page: Performance =====
def page_performance():
    section(
        "Model Performance",
        "Real bets placed from the updated model (from Dec 6, 2026), from data/bet_tracker.json. "
        "Older paper-tracked results are archived in data/legacy_performance_archive.db.",
    )
    sport_filter = st.radio(
        "Sport",
        options=["all", "nba", "nfl"],
        format_func=lambda s: {"all": "All Sports", "nba": "NBA", "nfl": "NFL"}[s],
        horizontal=True,
        key="perf_sport_filter",
    )
    if sport_filter != "nfl":
        from dashboard.nba_card import show_calibration
        show_calibration()
    try:
        perf = ledger_performance(sport=None if sport_filter == "all" else sport_filter)
    except Exception as e:
        st.warning(f"Could not load the bet ledger: {e}")
        if sport_filter == "nfl":
            nfl_views.render_nfl_model_accuracy_section()
        return

    totals = perf["totals"]
    _render_kpi_row({
        "total_bets": totals["settled_bets"],
        "win_rate": totals["win_rate"] * 100,
        "roi": totals["roi"] * 100,
        "total_profit": totals["net_profit_loss"],
    })
    st.caption(
        f"Record {totals['record']} | settled stake \\${totals['settled_staked']:.2f} | "
        f"{totals['pending_bets']} pending (\\${totals['pending_stake']:.2f})"
    )

    if not perf["bets"]:
        st.info("No real bets tracked yet.")
        if sport_filter == "nfl":
            nfl_views.render_nfl_model_accuracy_section()
        return

    with ui_card("gdcard_perf_chart"):
        section("Cumulative Profit")
        _render_profit_chart(pd.DataFrame(perf["cumulative"]), "Chart will populate as bets are settled.")

    col_slate, col_type = st.columns(2, gap="medium")
    with col_slate, ui_card("gdcard_perf_slate"):
        section("By Slate")
        st.dataframe(pd.DataFrame(perf["by_slate"]), hide_index=True, width="stretch")
    with col_type, ui_card("gdcard_perf_type"):
        section("By Bet Type")
        st.dataframe(pd.DataFrame(perf["by_type"]), hide_index=True, width="stretch")

    if sport_filter == "all" and perf.get("by_sport"):
        with ui_card("gdcard_perf_sport"):
            section("By Sport")
            st.dataframe(pd.DataFrame(perf["by_sport"]), hide_index=True, width="stretch")

    def _pending_prob(bet):
        prob = bet.get("model_prob")
        if prob is None:
            return "—"
        try:
            return f"{float(prob):.1%}"
        except (TypeError, ValueError):
            return "—"

    col_pend, col_settled = st.columns([2, 3], gap="medium")
    if perf["pending"]:
        with col_pend, ui_card("gdcard_perf_pending"):
            section("Pending Bets")
            html_block("".join(
                f'<div class="gd-list-row"><span>{pill("NFL" if str(b.get("sport") or "nba").lower() == "nfl" else "NBA", "nfl" if str(b.get("sport") or "nba").lower() == "nfl" else "nba")} '
                f'<b>{esc(b["selection"])}</b>'
                f'<div class="gd-muted">{esc(b["game_date"])} · model {_pending_prob(b)}</div></span>'
                f'<span class="gd-right"><span>{esc(format_odds(b["odds"]))}</span>'
                f'<span>${b["stake"]:.2f}</span>{pill("PENDING", "pending")}</span></div>'
                for b in perf["pending"]
            ))

    with (col_settled if perf["pending"] else st.container()), ui_card("gdcard_perf_settled"):
        section("All Settled Bets")
        if perf["settled"]:
            _settled_df = pd.DataFrame(perf["settled"])
            _result_colors = {"WIN": "color: #4ade80; font-weight: 600",
                              "LOSS": "color: #f87171; font-weight: 600",
                              "PUSH": "color: #cbd5e1; font-weight: 600"}
            _styled = _settled_df.style.format(precision=2)
            if "Result" in _settled_df.columns:
                _styled = _styled.map(lambda v: _result_colors.get(str(v).upper(), ""), subset=["Result"])
            st.dataframe(_styled, hide_index=True, width="stretch")
        else:
            st.info("No settled bets yet.")

    if sport_filter == "nfl":
        nfl_views.render_nfl_model_accuracy_section()


# ===== Page: My Bets =====
def page_my_bets():
    from model import account as account_mod

    section("My Bets", "Track your actual placed bets and personal performance")
    sport_filter = st.radio(
        "Sport",
        options=["all", "nba", "nfl"],
        format_func=lambda s: {"all": "All Sports", "nba": "NBA", "nfl": "NFL"}[s],
        horizontal=True,
        key="my_bets_sport_filter",
    )
    sport_arg = None if sport_filter == "all" else sport_filter

    try:
        settled = settle_pending_bets(verbose=False)
        if settled.get("settled", 0) > 0:
            st.info(f"Settled {settled['settled']} NBA ledger bet(s): {settled.get('wins',0)}W-{settled.get('losses',0)}L-{settled.get('pushes',0)}P")
        if settled.get("account_error"):
            st.error(f"Account balance not updated: {settled['account_error']}")
    except Exception as e:
        st.error(f"NBA settlement failed: {e}")

    try:
        settled_nfl = settle_nfl_pending_bets(verbose=False)
        if settled_nfl.get("settled", 0) > 0:
            st.info(
                f"Settled {settled_nfl['settled']} NFL ledger bet(s): "
                f"{settled_nfl.get('wins',0)}W-{settled_nfl.get('losses',0)}L-{settled_nfl.get('pushes',0)}P"
            )
        if settled_nfl.get("account_error"):
            st.error(f"Account balance not updated after NFL settlement: {settled_nfl['account_error']}")
    except Exception as e:
        st.error(f"NFL settlement failed: {e}")

    try:
        resolved = resolve_user_pending_bets()
        if resolved.get("resolved", 0) > 0:
            st.info(f"Resolved {resolved['resolved']} bet(s) ({resolved.get('wins',0)} wins, {resolved.get('losses',0)} losses)")
    except Exception as e:
        st.info(f"Could not resolve pending My Bets rows: {e}")

    try:
        perf = get_user_performance(sport=sport_arg)
    except Exception:
        perf = {
            "total_bets": 0, "wins": 0, "losses": 0, "win_rate": 0,
            "total_staked": 0, "total_profit": 0, "roi": 0, "pending_count": 0, "pending_stake": 0,
        }

    # Show account balance KPI
    acct_state = account_mod.load_account()
    bal = acct_state.get("balance")
    bal_str = "Unreadable" if acct_state.get("corrupt") else (
        f"${bal:,.2f}" if bal is not None else "Not set")
    c0, c1, c2, c3, c4 = st.columns(5)
    with c0, st.container(key="kpi_balance"):
        st.metric("Account balance", bal_str)
    c1.metric("Total Bets", perf["total_bets"])
    c2.metric("Win Rate", f"{perf.get('win_rate', 0):.1f}%")
    roi = perf.get("roi", 0)
    c3.metric("ROI", f"{roi:+.1f}%", delta=f"{roi:.1f}%" if roi != 0 else None)
    c4.metric("Total Profit", _money(perf.get("total_profit", 0) or 0))

    def _line_in_label(label, line):
        try:
            number = float(line)
        except (TypeError, ValueError):
            return False
        text = str(label or "")
        return f"{number:+g}" in text or f"{number:g}" in text

    def _prop_info(b):
        label = str(b.get("team_or_player") or "")
        if b.get("prop_type"):
            return (
                f" {b['prop_type']} {str(b['prediction']).upper()}"
                + (f" {b['line']:g}" if pd.notna(b.get("line")) else "")
            )
        bet_type = str(b.get("bet_type") or "")
        line = b.get("line")
        has_line = line is not None and not (isinstance(line, float) and pd.isna(line))
        if bet_type == "spread":
            if has_line and _line_in_label(label, line):
                return ""
            return f" Spread {float(line):+g}" if has_line else " Spread"
        if bet_type == "total":
            pred = str(b.get("prediction") or "").upper()
            pred_present = bool(pred) and pred.lower() in label.lower()
            line_present = has_line and _line_in_label(label, line)
            if pred_present and (line_present or not has_line):
                return ""
            if has_line and line_present:
                return f" {pred}".rstrip() if pred and not pred_present else ""
            if has_line:
                return f" {pred} {float(line):g}".rstrip()
            return f" {pred}".rstrip()
        if bet_type == "moneyline":
            return " Moneyline"
        if bet_type == "parlay":
            return " Parlay"
        return ""

    def _sport_pill(b):
        sport = _sport_key(b.get("sport"), "nba")
        return pill("NFL" if sport == "nfl" else "NBA", sport)

    col_left, col_right = st.columns(2, gap="medium")
    with col_left:
        with ui_card("gdcard_my_pending"):
            section("Pending Bets")
            try:
                pending_df = get_user_bets(resolved=False, sport=sport_arg)
                if pending_df.empty:
                    st.info("No pending bets. Add bets from the Team Bets or Player Props tabs.")
                else:
                    html_block(
                        f'<div class="gd-section-sub">{len(pending_df)} bet(s) awaiting results '
                        f'(${perf.get("pending_stake", 0):.2f} at risk)</div>'
                    )
                    html_block("".join(
                        f'<div class="gd-list-row"><span>{_sport_pill(b)} <b>{esc(b.get("team_or_player"))}</b>{esc(_prop_info(b))}'
                        f'<div class="gd-muted">EV: ${float(b.get("model_ev") or 0):.2f}</div></span>'
                        f'<span class="gd-right"><span>{esc(format_odds(b.get("odds")))}</span>'
                        f'<span>${float(b.get("stake") or 0):.2f}</span>{pill("PENDING", "pending")}</span></div>'
                        for b in pending_df.to_dict("records")
                    ))
            except Exception:
                st.info("No pending bets.")

        with ui_card("gdcard_my_chart"):
            section("My Cumulative Profit")
            try:
                chart_df = get_user_bets_for_chart(sport=sport_arg)
                if chart_df.empty:
                    st.info("Chart will populate as your bets are resolved.")
                else:
                    chart_df["resolved_at"] = pd.to_datetime(chart_df["resolved_at"])
                    chart_df["cumulative_profit"] = chart_df["profit_loss"].cumsum()
                    theme.profit_chart(chart_df[["resolved_at", "cumulative_profit"]], "resolved_at",
                                       "cumulative_profit", "T", "Resolved")
            except Exception:
                st.info("Chart will populate as your bets are resolved.")

    with col_right, ui_card("gdcard_my_history"):
        section("Bet History")
        try:
            resolved_df = get_user_bets(resolved=True, sport=sport_arg)
            if resolved_df.empty:
                st.info("No resolved bets yet.")
            else:
                rows_html = []
                for b in resolved_df.head(20).to_dict("records"):
                    res, profit = b.get("actual_result"), b.get("profit_loss", 0)
                    kind = "win" if res == "win" else ("loss" if res == "loss" else "void")
                    label = "WIN" if res == "win" else ("LOSS" if res == "loss" else str(res or "PUSH").upper())
                    rows_html.append(
                        f'<div class="gd-list-row"><span>{_sport_pill(b)} <b>{esc(b.get("team_or_player"))}</b>{esc(_prop_info(b))}'
                        f'<div class="gd-muted">{esc(format_odds(b.get("odds")))} · stake ${float(b.get("stake") or 0):.2f}</div></span>'
                        f'<span class="gd-right">{pill(label, kind)}'
                        f'<span class="{money_class(profit)}">{esc(_money(profit or 0))}</span></span></div>'
                    )
                html_block("".join(rows_html))
        except Exception:
            st.info("No bet history available.")


# ===== Page: AI Analyst =====
def page_ai_analyst():
    if _get_active_sport() == "nfl":
        return nfl_views.render_nfl_ai_analyst_page(_citation_md)
    from model.ai_analyst import (
        ask_betting_analyst,
        generate_slate_briefing,
        get_public_analyst_status,
        get_analyst_status,
        is_analyst_configured,
        scout_matchup,
    )

    pub = get_public_analyst_status()
    _pub_label = pub.get("label", "AI Analyst")
    section("AI Analyst", _pub_label if _pub_label != "AI Analyst" else None)

    if not pub.get("configured", False):
        st.info(pub.get("setup_hint", "AI Analyst is not configured."))
        return

    # Only show search toggle if internal status says supports_search (no vendor/model names)
    try:
        internal = get_analyst_status()
        supports_search = bool(internal.get("supports_search"))
    except Exception:
        supports_search = False

    use_search = False
    if supports_search:
        use_search = st.toggle("Ground with live web search", value=True)
    else:
        st.caption("Live ESPN injury reports are injected into scouting and briefing automatically.")

    try:
        injuries_by_team = load_slate_injuries()
    except Exception:
        injuries_by_team = {}

    all_preds, ev_bets, spread_ev_bets = [], [], []
    try:
        team_stats, odds_df, _ = load_team_data()
        all_preds, ev_bets, spread_ev_bets = _compute_team_predictions(team_stats, odds_df)
    except Exception:
        pass

    col_scout, col_brief = st.columns(2, gap="medium")

    with col_scout, ui_card("gdcard_ai_scout"):
        section("Matchup Scout")
        selected_pred = None
        if all_preds:
            labels = [f"{p['away_team']} @ {p['home_team']} ({format_time(p['commence_time'])})" for p in all_preds]
            choice = st.selectbox("Select today's game", labels, key="ai_matchup_select")
            selected_pred = all_preds[labels.index(choice)]
            home_team, away_team = selected_pred["home_team"], selected_pred["away_team"]
        else:
            c_away, c_home = st.columns(2)
            away_team = c_away.text_input("Away Team", value="BOS", key="ai_custom_away")
            home_team = c_home.text_input("Home Team", value="LAL", key="ai_custom_home")

        if st.button("Scout Matchup", width="stretch", type="primary"):
            with st.spinner(f"Scouting {away_team} @ {home_team}..."):
                try:
                    game_injuries = {
                        t: injuries_by_team[t] for t in (str(away_team).upper(), str(home_team).upper())
                        if t in injuries_by_team
                    }
                    res = scout_matchup(
                        home_team, away_team, selected_pred, use_google_search=use_search,
                        injuries_by_team=game_injuries or None,
                    )
                    st.session_state["ai_scout_result"] = res
                    st.session_state["ai_scout_key"] = f"{away_team}@{home_team}"
                except Exception as e:
                    st.error(f"Scout failed: {e}")

        if st.session_state.get("ai_scout_result") and st.session_state.get("ai_scout_key") == f"{away_team}@{home_team}":
            res = st.session_state["ai_scout_result"]
            st.markdown(res.get("text", ""))
            cites = res.get("citations") or []
            if cites:
                with st.expander(f"Sources ({len(cites)})"):
                    for c in cites:
                        st.markdown(_citation_md(c))

    with col_brief, ui_card("gdcard_ai_brief"):
        section("Tonight's +EV Slate Briefing")
        st.caption(f"{len(ev_bets)} +EV moneylines | {len(spread_ev_bets)} +EV spreads above threshold")
        if st.button("Generate Slate Briefing", width="stretch", type="primary"):
            with st.spinner("Analyzing tonight's +EV slate..."):
                try:
                    perf = None
                    try:
                        from model.database import get_user_performance
                        perf = get_user_performance(sport="nba")
                    except Exception:
                        pass
                    res = generate_slate_briefing(
                        ev_bets, spread_ev_bets, perf_summary=perf, use_google_search=use_search,
                        injuries_by_team=injuries_by_team or None,
                    )
                    st.session_state["ai_briefing_result"] = res
                except Exception as e:
                    st.error(f"Briefing failed: {e}")

        if st.session_state.get("ai_briefing_result"):
            res = st.session_state["ai_briefing_result"]
            st.markdown(res.get("text", ""))
            cites = res.get("citations") or []
            if cites:
                with st.expander(f"Sources ({len(cites)})"):
                    for c in cites:
                        st.markdown(_citation_md(c))

    with ui_card("gdcard_ai_chat"):
        hdr_col, clr_col = st.columns([4, 1], vertical_alignment="center")
        with hdr_col:
            section("Ask the Analyst")
        with clr_col:
            if st.button("Clear Chat", width="stretch"):
                st.session_state["ai_chat_history"] = []
                st.session_state["ai_interaction_id"] = None
                st.rerun()

        if "ai_chat_history" not in st.session_state:
            st.session_state["ai_chat_history"] = []

        # Messages render in this container so new replies appear above the input box.
        chat_box = st.container()
        for msg in st.session_state["ai_chat_history"]:
            with chat_box, st.chat_message(msg["role"]):
                st.markdown(msg.get("content", ""))
                if msg.get("citations"):
                    with st.expander(f"Sources ({len(msg['citations'])})"):
                        for c in msg["citations"]:
                            st.markdown(_citation_md(c))

        if prompt := st.chat_input("Ask about tonight's injuries, a player prop, or bankroll strategy..."):
            st.session_state["ai_chat_history"].append({"role": "user", "content": prompt})
            with chat_box, st.chat_message("user"):
                st.markdown(prompt)

            context_lines = []
            if ev_bets:
                context_lines.append("Top +EV ML: " + ", ".join(f"{b['team']} (+${b['ev']:.2f})" for b in ev_bets[:5]))
            if spread_ev_bets:
                context_lines.append("Top +EV Spread: " + ", ".join(f"{b['team']} {b['line']:+.1f} (+${b['ev']:.2f})" for b in spread_ev_bets[:5]))

            with chat_box, st.chat_message("assistant"):
                with st.spinner("Thinking..."):
                    try:
                        res = ask_betting_analyst(
                            prompt,
                            context_summary="\n".join(context_lines),
                            previous_interaction_id=st.session_state.get("ai_interaction_id"),
                            use_google_search=use_search,
                        )
                        st.markdown(res.get("text", ""))
                        cites = res.get("citations") or []
                        if cites:
                            with st.expander(f"Sources ({len(cites)})"):
                                for c in cites:
                                    st.markdown(_citation_md(c))
                        st.session_state["ai_interaction_id"] = res.get("interaction_id")
                        st.session_state["ai_chat_history"].append({
                            "role": "assistant",
                            "content": res.get("text", ""),
                            "citations": cites,
                        })
                    except Exception as e:
                        st.error(f"Analyst error: {e}")


# Icons for the slim left rail (same six pages as the top navigation).
_RAIL_ICONS = (
    ":material/space_dashboard:",
    ":material/groups:",
    ":material/person:",
    ":material/trending_up:",
    ":material/receipt_long:",
    ":material/insights:",
)


def _on_sport_switch():
    """Keep the page sport in step with the header radio."""
    st.session_state["sport"] = _sport_key(st.session_state.get("sport_switcher"), "nba")


def main():
    if "sport" not in st.session_state:
        st.session_state["sport"] = _sport_key(st.query_params.get("sport"), "nba")
    else:
        st.session_state["sport"] = _sport_key(st.session_state.get("sport"), "nba")
    # Sync before the widget so programmatic sport changes and radio clicks agree.
    st.session_state["sport_switcher"] = st.session_state["sport"]

    # Header + sport switcher + refresh
    col_title, col_sport, col_refresh = st.columns([4.2, 1.4, 0.9], vertical_alignment="center")
    with col_title:
        theme.header(
            f"🏀 NBA / 🏈 NFL · {DEFAULT_BOOKMAKER} via ESPN (Free) | "
            f"Updated: {datetime.now().strftime('%I:%M %p').lstrip('0')}"
        )
    with col_sport:
        with st.container(key="gd_sport_switcher"):
            st.radio(
                "Sport",
                options=["nba", "nfl"],
                format_func=lambda s: "🏀 NBA" if s == "nba" else "🏈 NFL",
                horizontal=True,
                label_visibility="collapsed",
                key="sport_switcher",
                on_change=_on_sport_switch,
            )
        sport_choice = st.session_state.get("sport")
        if st.query_params.get("sport") != sport_choice:
            st.query_params["sport"] = sport_choice
    with col_refresh:
        if st.button("Refresh", icon=":material/refresh:", width="stretch"):
            st.session_state["card_refresh_tick"] = int(st.session_state.get("card_refresh_tick", 0)) + 1
            st.cache_data.clear()
            st.rerun()

    # Init prefs in session
    if "prefs" not in st.session_state:
        st.session_state["prefs"] = load_prefs()
    if "card_refresh_tick" not in st.session_state:
        st.session_state["card_refresh_tick"] = 0

    # Multipage nav
    pages = [
        st.Page(page_card, title="Top +EV Card", default=True),
        st.Page(page_team_bets, title="Team Bets"),
        st.Page(page_player_props, title="Player Props"),
        st.Page(page_performance, title="Performance"),
        st.Page(page_my_bets, title="My Bets"),
        st.Page(page_ai_analyst, title="AI Analyst"),
    ]
    nav = st.navigation(pages, position="top")

    # Slim icon rail mirroring the top navigation; the current page is highlighted.
    with st.sidebar:
        theme.rail_logo()
        for i, (page, icon) in enumerate(zip(pages, _RAIL_ICONS)):
            active = page.url_path == nav.url_path
            with st.container(key="rail_active" if active else f"rail_{i}"):
                st.page_link(page, label=page.title, icon=icon, help=page.title, width="stretch")

    nav.run()

    theme.footer([
        f"Odds & injuries: {DEFAULT_BOOKMAKER} via ESPN (free) | "
        "NBA: date-aligned XGBoost ensembles | NFL: Dual-Signal Elo/SRS/Ensemble + Key Numbers",
        "Performance tracks real bets logged in the shared multi-sport bet ledger",
    ])


if __name__ == "__main__":
    main()
