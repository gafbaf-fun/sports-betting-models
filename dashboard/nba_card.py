"""NBA forecast diagnostics, kept separate from the real-money ledger."""
import pandas as pd
import streamlit as st


def show_rankings(scored, card):
    if scored.get("candidates") or scored.get("out_players"):
        try:
            from model.nba_opportunities import archive_slate
            archive_slate(scored, card)
        except Exception as exc:
            st.warning(f"NBA forecasts could not be archived. {exc}")

    with st.expander("Team and player rankings · review flags"):
        st.caption("Props use equal weights for the model and the market after removing the bookmaker margin. "
                   "A gap of 20 percentage points or more requires review.")
        for title, key in (("Team bets", "team_ranked"), ("Player props", "prop_ranked"),
                           ("Review only", "passed_over")):
            rows = card.get(key) or []
            if key == "prop_ranked":
                rows = [row for row in rows if not row.get("exclude_from_auto")]
            st.markdown(f"**{title} ({len(rows)})**")
            if not rows:
                continue
            data = []
            for row in rows:
                values = {"Selection": row.get("selection"), "Odds": row.get("odds")}
                for label, field in (("Raw", "raw_model_prob"), ("Market", "novig_market_prob"),
                                     ("Adjusted", "model_prob"), ("EV", "ev")):
                    value = row.get(field)
                    values[label] = f"{value:.1%}" if value is not None else "—"
                values["Notes"] = " · ".join(filter(None, [
                    ", ".join(row.get("prop_flags") or []) or row.get("reason"), row.get("injury_flag")
                ]))
                data.append(values)
            st.dataframe(pd.DataFrame(data), hide_index=True, width="stretch")


def show_calibration():
    with st.expander("NBA forecast calibration · includes unplaced bets"):
        st.caption("These are hypothetical results at the recorded price with one unit per bet. "
                   "Small samples and multiple markets on the same game can distort results.")
        scopes = [
            ("official", "Official saved card"),
            ("picked", "Selected card picks"),
            ("positive", "All positive EV"),
            ("unpicked", "Unpicked sides"),
            ("excluded", "Auto-excluded sides"),
            ("all", "All scored sides, including rejects"),
        ]
        scope = st.selectbox("Forecasts", [key for key, _label in scopes],
                             format_func=dict(scopes).get)
        market = st.selectbox("Market", [None, "moneyline", "spread", "player_prop",
                                         "Points", "Rebounds", "Assists", "3-Pointers"],
                              format_func=lambda x: (x or "All markets").replace("_", " ").title())
        try:
            from model.nba_opportunities import calibration_report
            report = calibration_report(scope=scope, market=market)
        except Exception as exc:
            st.warning(f"Could not load NBA forecast history. {exc}")
            return
        if not report or not report[0]["count"]:
            st.info("No forecasts for this filter yet. The morning sync grades completed games.")
            return
        st.caption("The official card uses its original prices. Other filters use the latest price per line. "
                   "Selections describe generated cards. The ledger records actual bets. Both sides can appear in all forecasts. "
                   "Brier scores and expected rates compare the raw model, blended estimate and fair market "
                   "on the same graded rows. Lower Brier scores indicate smaller probability errors.")
        frame = pd.DataFrame(report)
        for label, group in (("Market", "market_prop"), ("Estimated probability", "prob_bucket"),
                             ("Estimated EV", "ev_bucket")):
            table = frame[frame.group_by == group].copy()
            if table.empty:
                continue
            fields = {"group_key": label, "graded_count": "Graded",
                      "comparison_count": "Compared", "pending_count": "Pending",
                      "actual_win_rate": "Won",
                      "raw_expected_win_rate": "Expected raw",
                      "expected_win_rate": "Expected blend",
                      "market_expected_win_rate": "Expected market",
                      "raw_brier": "Brier raw", "brier": "Brier blend",
                      "market_brier": "Brier market",
                      "flat_stake_roi": "ROI", "push_count": "Pushes", "dnp_count": "DNP"}
            for name in ("expected_win_rate", "raw_expected_win_rate", "market_expected_win_rate",
                         "actual_win_rate", "flat_stake_roi"):
                table[name] = table[name].map(lambda x: "—" if pd.isna(x) else f"{x:.1%}")
            for name in ("brier", "raw_brier", "market_brier"):
                table[name] = table[name].map(lambda x: "—" if pd.isna(x) else f"{x:.3f}")
            table["group_key"] = table["group_key"].str.replace("player_prop:", "", regex=False)
            st.dataframe(table[list(fields)].rename(columns=fields), hide_index=True, width="stretch")
