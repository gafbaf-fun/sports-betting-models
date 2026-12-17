"""Read-only study dashboard with an explicit manual quote form."""
import json

import pandas as pd
import streamlit as st

from model.nfl.reception_study import report, save_manual


@st.cache_data(ttl=60, max_entries=2, show_spinner=False)
def _cached_report(db_path):
    return report(db_path)


def _manual(upcoming, db_path):
    if not upcoming:
        st.caption("Manual prices become available when a pregame forecast is saved.")
        return
    def label(key):
        r = upcoming[key]
        return f"{r['game_id']} · {r['player_name']} ({r['team']}) · {r['line']:g} catches"
    key = st.selectbox("Pregame forecast", sorted(upcoming, key=label), format_func=label,
                       key="receptions_manual_player")
    row = upcoming[key]
    st.caption(f"Forecast saved {row['forecast_at']} · kickoff {row['commence_time']}. "
               "Enter both prices from the same book at the same time. This only records a quote.")
    with st.form("receptions_quote_" + key, clear_on_submit=True):
        book = st.text_input("Sportsbook")
        line = st.number_input("Main receptions line", min_value=0., value=float(row["line"]), step=.5)
        over = st.text_input("Over · American odds", placeholder="−110")
        under = st.text_input("Under · American odds", placeholder="+105")
        if st.form_submit_button("Save observed quote"):
            try:
                save_manual(key, book, line, over.replace("−", "-"), under.replace("−", "-"), db_path)
            except ValueError as exc:
                st.error(str(exc))
            else:
                _cached_report.clear()
                st.session_state["receptions_saved"] = True
                st.rerun()


def _comparison(block, priced):
    if not block:
        st.caption("Waiting for matched results." if not priced else
                   "Waiting for results with confirmed two-sided prices.")
        return
    rows = []
    for field, name in (("base", "Current"), ("shadow", "Alternative")):
        m = block[field]
        row = {"Forecast": name}
        if priced:
            row.update({"Picks": m["bets"], "Wins": m["wins"], "Losses": m["losses"],
                        "Pushes": m["pushes"], "Net units": round(m["units"], 3),
                        "ROI": "—" if m["roi"] is None else f"{m['roi']:.2%}"})
        else:
            row.update({"Count loss": round(m["count_loss"], 6), "Brier": round(m["brier"], 6), "Log loss": round(m["log_loss"], 6),
                        "Over bias": f"{m['bias_over']:+.2%}"})
        rows.append(row)
    st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch")
    if priced:
        st.caption(f"The models made different decisions on {block['different_decisions']} of "
                   f"{block['n']} opportunities across {block['weeks']} weeks.")
    metric = "units" if priced else "count"
    delta = block[metric + "_delta"]
    ci = block[metric + "_ci95"]
    uncertainty = (f"95% interval [{ci[0]:+.6f}, {ci[1]:+.6f}]" if ci else
                   "Interval withheld for limited weeks or incomplete outcomes")
    unit = "net units per opportunity" if priced else "exact-count log loss"
    if not priced and block["player_ci95"]:
        lo, hi = block["player_ci95"]
        st.caption(f"Player-clustered sensitivity interval [{lo:+.6f}, {hi:+.6f}]")
    st.caption(f"{block['n']} player-games · alternative minus current {delta:+.6f} {unit} · {uncertainty}")


def render(db_path=None):
    with st.expander("Receptions · forward comparison and manual prices"):
        st.caption("The alternative narrows the forecast for players averaging at least six targets "
                   "by eight-game EWMA. Both forecasts use the same line. No wagers are placed.")
        try:
            data = _cached_report(db_path)
        except Exception as exc:
            st.warning(f"Receptions comparison unavailable ({type(exc).__name__}).")
            return
        if not data:
            st.info("Waiting for the first pregame receptions snapshot.")
            return
        if st.session_state.pop("receptions_saved", False):
            st.success("Saved the paired quote. No bet was logged.")
        manual = sum(r["source"] == "manual" for r in data["audit"])
        st.write(f"**{data['snapshots'] - manual:,}** automatic snapshots · "
                 f"**{data['real_quotes'] - manual:,}** with two-sided prices · **{manual:,}** manual entries")
        st.caption("Latest scheduled snapshot per player-game · " +
                   " · ".join(f"{k} {v}" for k, v in data["coverage"].items()))
        for src, counts in sorted(data["by_source"].items()):
            st.caption(src.upper() + " · " + " · ".join(f"{k} {v}" for k, v in counts.items()))
        scope = st.selectbox("Evaluation group", ["High usage", "All eligible players"], key="reception_scope")
        prefix = "" if scope == "High usage" else "all_"
        st.caption(data["decision"] + ". Count loss measures how much "
                   "probability the model assigned to the exact number of catches.")
        st.markdown("**Forecast accuracy** · lower scores are better")
        st.caption("Last automatic pregame line per player-game, including lines without verified prices.")
        _comparison(data[prefix + "accuracy"], False)
        st.markdown("**Simulated returns** · one unit per positive-EV selection")
        st.caption("Last automatic two-sided quote per player-game. Manual prices are separate. Passes earn zero and pushes refund the stake. "
                   "Manually selected quotes may introduce selection bias.")
        choices = {"Automatic prices": prefix + "priced", "Manual · self-reported": prefix + "manual"}
        if not prefix:
            choices.update({"PropLine · DraftKings": "propline", "ESPN": "espn"})
        source = st.selectbox("Price source", list(choices), key="reception_price_source")
        _comparison(data[choices[source]], True)
        st.markdown("**Record a manual price**")
        _manual(data["upcoming"], db_path)
        st.markdown("**Quote history**")
        if data["capture_log"] and st.checkbox("Show capture checks", key="receptions_capture_checks"):
            st.dataframe(pd.DataFrame(data["capture_log"]), hide_index=True, width="stretch")
        frame = pd.DataFrame(data["audit"]).sort_values("captured_at", ascending=False)
        cols = ["captured_at", "source", "bookmaker", "game_id", "player_name", "line", "over_price",
                "under_price", "real_quote", "base_over", "shadow_over", "status", "actual"]
        st.dataframe(frame.reindex(columns=cols).head(100), hide_index=True, width="stretch")
        if st.checkbox("Prepare full audit export", key="receptions_export"):
            st.download_button("Download all forecasts and results", json.dumps(data["audit"], allow_nan=False),
                               file_name="receptions_forward.json", mime="application/json")
