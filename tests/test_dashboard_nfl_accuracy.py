"""Milestone 5-C dashboard accuracy view tests. Hermetic temp paths only."""
import json
import os
import tempfile
import unittest

from dashboard import nfl_views

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

_ORIGINAL = {
    name: getattr(nfl_views, name)
    for name in ("save_accuracy_summary", "load_accuracy_summary", "NFL_ACCURACY_SUMMARY_PATH", "ACCURACY_SUMMARY_PATH")
    if hasattr(nfl_views, name)
}


def _restore():
    for name, value in _ORIGINAL.items():
        setattr(nfl_views, name, value)


def _apptest():
    try:
        from streamlit.testing.v1 import AppTest
        return AppTest
    except Exception as exc:
        raise unittest.SkipTest(f"AppTest unavailable: {exc}")


def _exceptions(at):
    return [str(e.value) for e in getattr(at, "exception", [])]


def _all_text(at):
    parts = []
    for attr in ("markdown", "warning", "info", "error", "success", "caption", "metric"):
        try:
            elements = getattr(at, attr, []) or []
        except Exception:
            elements = []
        for el in elements:
            parts.append(getattr(el, "value", "") or "")
            parts.append(getattr(el, "label", "") or "")
            parts.append(getattr(el, "help", "") or "")
    # dataframe contents
    try:
        for df_el in getattr(at, "dataframe", []) or []:
            try:
                parts.append(df_el.value.to_string())
            except Exception:
                pass
    except Exception:
        pass
    return "\n".join(parts)


def _summary(n_games=3, prof_n=0, missing=False):
    if missing:
        return {
            "n_team_games": 0, "n_prop_predictions": 0,
            "team": {"n": 0},
            "props": {"overall": {"n": 0, "profitability": {"n": 0}, "direction_vs_line": {"n": 0, "hit_rate": None}}, "by_type": {}},
            "biggest_misses": {"team": [], "props": []},
            "factor_analysis": {"team": [], "props": []},
            "segments": {"team": {}},
        }
    record = {"wins": 60, "losses": 40, "pushes": 0, "record": "60-40-0", "n": 100, "hit_rate": 0.6, "low_sample": False}
    team_record = {**record, "n": n_games, "low_sample": n_games < 20}
    return {
        "n_team_games": n_games, "n_prop_predictions": 10, "n_prop_ungradeable": 0,
        "team": {
            "n": n_games,
            "margin": {"n": n_games, "mae": 5.2, "bias": 0.4, "rmse": 7.0, "low_sample": n_games < 20},
            "total": {"n": n_games, "mae": 8.1, "bias": -1.0, "rmse": 10.0, "low_sample": n_games < 20},
            "market_margin_mae": 5.9, "market_total_mae": 9.0,
            "home_win": {"n": n_games, "brier": 0.19, "log_loss": 0.55, "accuracy": 0.65, "low_sample": False},
            "calibration": [
                {"bucket": "40-50%", "n": 80, "mean_predicted": 0.45, "actual_rate": 0.44, "low_sample": False},
                {"bucket": "80-90%", "n": 3, "mean_predicted": 0.85, "actual_rate": float("nan"), "low_sample": True},
            ],
            "ats": {"overall": team_record, "by_disagreement": {"3.0": {**record, "record": "6-2-0", "hit_rate": 0.75, "n": 8}}},
            "ou": {"overall": {**team_record, "hit_rate": 0.5}, "by_disagreement": {"4.0": {**record, "hit_rate": 0.55, "n": 20}}},
        },
        "props": {
            "overall": {"n": 10, "profitability": {"n": prof_n, "hit_rate": 0.6, "mean_break_even": 0.524, "roi_flat": 0.1},
                        "direction_vs_line": {"n": 5, "hit_rate": 0.6, "low_sample": True}},
            "by_type": {
                "Passing Yards": {"n": 7, "mae": 25.0, "bias": -4.0, "profitability": {"n": prof_n}},
                "Anytime TD": {"n": 3, "mae": None, "bias": None,
                               "anytime_td": {"n": 3, "mean_p_over": 0.191, "scored_td_rate": 0.192, "brier": 0.15}},
                "Rushing Yards": {"n": 25, "mae": 20.0, "bias": 0.04, "profitability": {"n": prof_n}},
            },
        },
        "biggest_misses": {"team": [{
            "game_id": "G1", "away_team": "NYJ", "home_team": "BUF",
            "pred_margin": 14.0, "actual_margin": -7.0, "margin_error": -21.0,
            "features": {f"feat_{i:02d}_x": float(i) for i in range(15)} | {"opp_pass_yards_allowed": 300.0},
        }], "props": []},
        "factor_analysis": {
            "team": [{"feature": "wind", "error": "margin_error", "significant": True, "rho": 0.3,
                      "interpretation": "When wind is high, actual margin tends to be BELOW prediction <b>x</b>."}] +
                    [{"feature": f"f{i}", "error": "margin_error", "significant": True, "rho": 0.1,
                      "interpretation": f"extra factor {i}"} for i in range(7)],
            "props": [{"feature": "target_share", "prop_type": "Passing Yards", "group": "Passing Yards",
                       "significant": True, "corr": -0.2,
                       "interpretation": "When target share is high (Passing Yards), the over hits LESS often than the model expects."},
                      {"feature": "tiny_feat", "prop_type": "Rushing Yards", "group": "Rushing Yards",
                       "significant": True, "corr": 0.05,
                       "interpretation": "Tiny factor lead."}],
        },
        "factor_analysis_team_meta": {"margin_error": {"factors_tested": 12, "significant": 8}},
        "factor_analysis_props_meta": {"Passing Yards": {"factors_tested": 9, "significant": 1}},
        "segments": {"team": {"roof": {"dome": {"n": 40, "mean_signed_error": 1.5, "mae": 4.0, "bias": 1.5, "low_sample": False},
                                       "outdoor": {"n": 5, "mean_signed_error": 2.5, "mae": 6.0, "bias": 2.5, "low_sample": True}}}, "props": {}},
    }


def _write_payload(path, live_games=3, prof_n=0, generated_at="2026-12-10T18:00:00+00:00"):
    payload = {"generated_at": generated_at,
               "sources": {"live": _summary(n_games=live_games, prof_n=prof_n),
                           "backtest": _summary(n_games=1600, prof_n=prof_n)}}
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(payload, fh)
    return payload


def _section_script(td, payload_name="acc.json"):
    acc = os.path.join(td, payload_name)
    capture = os.path.join(td, "capture.json")
    return f"""
import json, sys
sys.path.insert(0, {REPO!r})
import streamlit as st
st.cache_data.clear()
import dashboard.nfl_views as nfl_views
_orig_path = nfl_views.NFL_ACCURACY_SUMMARY_PATH
_orig_save = nfl_views.save_accuracy_summary
nfl_views.NFL_ACCURACY_SUMMARY_PATH = {acc!r}
def _save(out_path=None, **kw):
    with open({capture!r}, "a", encoding="utf-8") as fh:
        fh.write(json.dumps({{"out_path": out_path}}) + "\\n")
    return {{"generated_at": "2026-12-10T18:00:00+00:00", "sources": {{}}}}
nfl_views.save_accuracy_summary = _save
st.session_state.setdefault("nfl_accuracy_source", "live")
try:
    nfl_views.render_nfl_model_accuracy_section()
finally:
    nfl_views.NFL_ACCURACY_SUMMARY_PATH = _orig_path
    nfl_views.save_accuracy_summary = _orig_save
""", capture


def _perf_script(td):
    acc = os.path.join(td, "acc.json")
    return f"""
import json, sys
sys.path.insert(0, {REPO!r})
import streamlit as st
st.cache_data.clear()
import dashboard.app as app
import dashboard.nfl_views as nfl_views
_orig = {{
    "path": nfl_views.NFL_ACCURACY_SUMMARY_PATH,
    "save": nfl_views.save_accuracy_summary,
    "ledger": app.ledger_performance,
    "page": app.page_performance,
}}
nfl_views.NFL_ACCURACY_SUMMARY_PATH = {acc!r}
nfl_views.save_accuracy_summary = lambda out_path=None, **kw: None

def _perf(sport=None):
    return {{"totals": {{"settled_bets": 0, "win_rate": 0.0, "roi": 0.0, "net_profit_loss": 0.0,
                        "record": "0-0-0", "settled_staked": 0.0, "pending_bets": 0, "pending_stake": 0.0}},
             "bets": [], "cumulative": [], "by_slate": [], "by_type": [], "by_sport": [], "pending": [], "settled": []}}
app.ledger_performance = _perf
try:
    app.page_performance()
finally:
    app.ledger_performance = _orig["ledger"]
    app.page_performance = _orig["page"]
    nfl_views.NFL_ACCURACY_SUMMARY_PATH = _orig["path"]
    nfl_views.save_accuracy_summary = _orig["save"]
"""


class TestAccuracySection(unittest.TestCase):
    def tearDown(self):
        _restore()

    def test_missing_file_message_and_button(self):
        AppTest = _apptest()
        with tempfile.TemporaryDirectory() as td:
            script, _cap = _section_script(td, "missing.json")
            at = AppTest.from_string(script, default_timeout=60).run()
            self.assertEqual(_exceptions(at), [])
            text = _all_text(at)
            self.assertIn("Model Accuracy (predictions vs actual results)", text)
            self.assertIn("No saved accuracy summary yet", text)
            self.assertTrue(any(b.label == "Recompute now" for b in at.button))

    def test_recompute_button_calls_saver_with_temp_path(self):
        AppTest = _apptest()
        with tempfile.TemporaryDirectory() as td:
            acc = os.path.join(td, "acc.json")
            _write_payload(acc)
            script, capture = _section_script(td)
            at = AppTest.from_string(script, default_timeout=60).run()
            self.assertEqual(_exceptions(at), [])
            btn = next(b for b in at.button if b.label == "Recompute now")
            btn.click().run()
            self.assertEqual(_exceptions(at), [])
            with open(capture, encoding="utf-8") as fh:
                entries = [json.loads(l) for l in fh if l.strip()]
            self.assertEqual(entries[-1]["out_path"], acc)

    def test_full_render_live_low_sample_and_profitability_zero(self):
        AppTest = _apptest()
        with tempfile.TemporaryDirectory() as td:
            _write_payload(os.path.join(td, "acc.json"), live_games=3, prof_n=0)
            script, _cap = _section_script(td)
            at = AppTest.from_string(script, default_timeout=60).run()
            self.assertEqual(_exceptions(at), [])
            text = _all_text(at)
            self.assertIn("Last updated", text)
            self.assertIn("3 games graded so far; numbers become meaningful after ~50 games", text)
            self.assertIn("On average the model's predicted margin was off by 5.2 points; the closing spread was off by 5.9 points", text)
            self.assertIn("52.4%", text)
            self.assertIn("0.25 = coin flip", text)
            self.assertIn("Anytime TD calibration", text)
            self.assertIn("model said 19.1%", text)
            self.assertIn("actual 19.2%", text)
            self.assertIn("Profitability (real prices only)", text)
            self.assertIn("No graded props with real sportsbook prices yet: profitability can't be measured until real prices are logged", text)
            self.assertIn("Direction vs the line (informational, not a profitability measure)", text)
            self.assertIn("What the model gets wrong", text)
            self.assertIn("These are leads to investigate, not proof: 21 factors were tested", text)
            self.assertIn("… and 3 more", text)
            self.assertIn("positive bias = the home team did better than the model predicted", text.lower())
            # live view: sportsbook lines captured before kickoff; backtest-only notes absent
            self.assertIn("lines are the sportsbook lines captured before kickoff", text)
            self.assertNotIn("only include players who played", text)
            # low-sample markers: KPI tiles, disagreement/prop/segment tables
            self.assertIn("(low sample: n=3)", text)
            self.assertIn("low sample", text)
            # prop bias wording for tiny bias
            self.assertIn("about right on average", text)
            # factor effect sizes
            self.assertIn("(small effect)", text)
            self.assertIn("(very small effect)", text)
            # biggest miss expander features readable (fallback alphabetical) + escaped interpretation
            self.assertIn("feat 00 x", text)
            self.assertIn("&lt;b&gt;x&lt;/b&gt;", text)
            self.assertNotIn("<b>x</b>", text)
            # backtest view shows the closing-line / players-who-played notes
            at.radio(key="nfl_accuracy_source").set_value("backtest").run()
            self.assertEqual(_exceptions(at), [])
            backtest_text = _all_text(at)
            self.assertIn("closing lines", backtest_text)
            self.assertIn("only include players who played", backtest_text)

    def test_missing_fields_do_not_crash(self):
        AppTest = _apptest()
        with tempfile.TemporaryDirectory() as td:
            path = os.path.join(td, "acc.json")
            payload = {"generated_at": None, "sources": {"live": _summary(missing=True), "backtest": {}}}
            with open(path, "w", encoding="utf-8") as fh:
                json.dump(payload, fh)
            script, _cap = _section_script(td)
            at = AppTest.from_string(script, default_timeout=60).run()
            self.assertEqual(_exceptions(at), [])
            self.assertIn("0 games graded so far; numbers become meaningful after ~50 games", _all_text(at))

    def test_stale_warning_and_notable_features_and_low_profitability(self):
        from datetime import datetime, timedelta, timezone
        AppTest = _apptest()
        with tempfile.TemporaryDirectory() as td:
            old = (datetime.now(timezone.utc) - timedelta(days=20)).isoformat()
            acc = os.path.join(td, "acc.json")
            payload = _write_payload(acc, live_games=3, prof_n=3, generated_at=old)
            payload["sources"]["live"]["biggest_misses"]["team"][0]["notable_features"] = [
                {"feature": "home_qb_adj_elo", "value": 1650.0, "typical": 1500.0, "score": 9.0},
                {"feature": "wind", "value": 2.0, "typical": 10.0, "score": 1.0},
            ]
            with open(acc, "w", encoding="utf-8") as fh:
                json.dump(payload, fh)
            script, _cap = _section_script(td)
            at = AppTest.from_string(script, default_timeout=60).run()
            self.assertEqual(_exceptions(at), [])
            text = _all_text(at)
            self.assertIn("This report is 20 days old; press Recompute now to refresh.", text)
            self.assertIn("home qb adj elo", text)
            self.assertIn("1650 (typical 1500)", text)
            self.assertIn("(low sample: n=3)", text)

    def test_ledger_failure_still_renders_nfl_accuracy(self):
        AppTest = _apptest()
        with tempfile.TemporaryDirectory() as td:
            acc = os.path.join(td, "acc.json")
            _write_payload(acc)
            script = f"""
import sys
sys.path.insert(0, {REPO!r})
import streamlit as st
st.cache_data.clear()
import dashboard.app as app
import dashboard.nfl_views as nfl_views
_orig = (nfl_views.NFL_ACCURACY_SUMMARY_PATH, nfl_views.save_accuracy_summary,
         app.ledger_performance, app.page_performance)
nfl_views.NFL_ACCURACY_SUMMARY_PATH = {acc!r}
nfl_views.save_accuracy_summary = lambda out_path=None, **kw: None
def _boom(sport=None):
    raise RuntimeError("ledger boom")
app.ledger_performance = _boom
try:
    app.page_performance()
finally:
    (nfl_views.NFL_ACCURACY_SUMMARY_PATH, nfl_views.save_accuracy_summary,
     app.ledger_performance, app.page_performance) = _orig
"""
            at = AppTest.from_string(script, default_timeout=60).run()
            at.radio(key="perf_sport_filter").set_value("nfl").run()
            self.assertEqual(_exceptions(at), [])
            text = _all_text(at)
            self.assertIn("Could not load the bet ledger", text)
            self.assertIn("Model Accuracy (predictions vs actual results)", text)

    def test_performance_page_visibility_by_sport(self):
        AppTest = _apptest()
        with tempfile.TemporaryDirectory() as td:
            _write_payload(os.path.join(td, "acc.json"))
            at = AppTest.from_string(_perf_script(td), default_timeout=60).run()
            self.assertEqual(_exceptions(at), [])
            # default filter is "all" -> hidden
            self.assertNotIn("Model Accuracy (predictions vs actual results)", _all_text(at))
            at.radio(key="perf_sport_filter").set_value("nba").run()
            self.assertEqual(_exceptions(at), [])
            self.assertNotIn("Model Accuracy (predictions vs actual results)", _all_text(at))
            at.radio(key="perf_sport_filter").set_value("nfl").run()
            self.assertEqual(_exceptions(at), [])
            self.assertIn("Model Accuracy (predictions vs actual results)", _all_text(at))


if __name__ == "__main__":
    unittest.main()
