"""Cache/refresh regression tests for the NFL Player Props page (F1-F4).

Hermetic: temp ledger/slate paths, stubbed scoring/assembly/logging, no
network. Nothing here touches the real account, ledger, DBs, prefs, models,
or ``data/nfl_scored_props.json``.
"""
from datetime import datetime, timedelta, timezone
import json
import os
import tempfile
import unittest

from dashboard import nfl_views
from model import ai_analyst
from model import daily_bet_tracker

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FUTURE_ISO = (datetime.now(timezone.utc) + timedelta(days=9)).replace(microsecond=0).isoformat().replace("+00:00", "Z")

_ORIGINAL_VIEWS = {
    name: getattr(nfl_views, name)
    for name in ("score_nfl_props_slate", "save_nfl_scored_props",
                 "assemble_nfl_prop_card", "log_nfl_prop_bet",
                 "_score_nfl_props_live_cached", "_assemble_nfl_prop_card_cached",
                 "_get_scored_nfl_props_cached", "_get_scored_nfl_slate_cached")
}
_ORIGINAL_PATHS = (nfl_views.NFL_SCORED_PROPS_PATH, daily_bet_tracker.TRACKER_PATH)
# AppTest scripts run in-process and stub model.ai_analyst attributes; snapshot
# them so _restore_modules() can undo the stubs (test-order isolation).
_ORIGINAL_AI = {
    name: getattr(ai_analyst, name)
    for name in ("get_public_analyst_status", "get_analyst_status",
                 "generate_slate_briefing", "scout_matchup",
                 "ask_betting_analyst", "build_nfl_prop_context")
    if hasattr(ai_analyst, name)
}


def _restore_modules():
    for name, fn in _ORIGINAL_VIEWS.items():
        setattr(nfl_views, name, fn)
    for name, fn in _ORIGINAL_AI.items():
        setattr(ai_analyst, name, fn)
    nfl_views.NFL_SCORED_PROPS_PATH, daily_bet_tracker.TRACKER_PATH = _ORIGINAL_PATHS
    for name in ("_assemble_nfl_prop_card_cached", "_score_nfl_props_live_cached"):
        clear = getattr(getattr(nfl_views, name, None), "clear", None)
        if callable(clear):
            try:
                clear()
            except Exception:
                pass


def _clear_caches():
    for name in ("_assemble_nfl_prop_card_cached", "_score_nfl_props_live_cached"):
        clear = getattr(getattr(nfl_views, name, None), "clear", None)
        if callable(clear):
            clear()


def _estimated_row(**overrides):
    row = {
        "game_id": "2026_15_NYJ_BUF", "nfl_game_id": "2026_15_NYJ_BUF",
        "season": 2026, "week": 15, "commence_time": FUTURE_ISO,
        "matchup": "NYJ @ BUF", "player_name": "Josh Allen",
        "team": "BUF", "opponent": "NYJ", "prop_type": "Passing Yards",
        "line": 245.5, "display_line": "245.5", "is_alternate": False,
        "over_only": False, "side": "over",
        "selection": "Josh Allen Over 245.5 Passing Yards",
        "model_prob": 0.58, "p_over": 0.58, "p_under": 0.40, "p_push": 0.02,
        "fair_over_odds": -130, "fair_under_odds": 110, "odds": -115,
        "over_price": -115, "under_price": -115, "ev": 0.07,
        "over_ev": 0.07, "under_ev": -0.04,
        "pricing_mode": "ESTIMATED_MAIN_ODDS", "pricing_badge": "[EST -115]",
        "model_status": "INFORMATIONAL-ONLY", "is_informational": True,
        "odds_estimated": True, "injury_status": "Questionable",
        "bookmaker": "ESPN", "proj_mean": 252.3, "proj_median": 248.0,
    }
    row.update(overrides)
    return row


def _real_row(**overrides):
    row = _estimated_row(
        odds=-120, over_price=-120, under_price=105,
        pricing_mode="LIVE_BOOK_ODDS", pricing_badge="[LIVE -120]",
        model_status="GO-LIVE", is_informational=False, odds_estimated=False,
        injury_status="Active", best_over_price=-120,
        best_over_book="DraftKings", best_under_price=105,
        best_under_book="FanDuel",
    )
    row.update(overrides)
    return row


def _fake_card(week=15, passed_over=None):
    return {
        "sport": "nfl", "season": 2026, "week": week, "source": "test-espn",
        "go_live_markets": {"Passing Yards": "INFORMATIONAL-ONLY"},
        "informational_only": True, "live_games_skipped": [],
        "actionable_picks": [], "priced_leans": [_estimated_row()],
        "fair_odds_shopping": [], "passed_over": passed_over or [],
        "ladders": [{
            "game_id": "2026_15_NYJ_BUF", "matchup": "NYJ @ BUF",
            "commence_time": FUTURE_ISO, "player_name": "Josh Allen",
            "team": "BUF", "opponent": "NYJ", "prop_type": "Passing Yards",
            "proj_mean": 252.3, "proj_median": 248.0,
            "main_line": _estimated_row(), "rungs": [_estimated_row()],
        }],
    }


def _apptest():
    try:
        from streamlit.testing.v1 import AppTest
        return AppTest
    except Exception as exc:  # pragma: no cover
        raise unittest.SkipTest(f"AppTest unavailable: {exc}")


def _exceptions(at):
    return [str(e.value) for e in at.exception]


def _all_text(at):
    parts = []
    for attr in ("markdown", "warning", "info", "error", "success", "caption"):
        try:
            elements = getattr(at, attr, []) or []
        except Exception:
            elements = []
        for el in elements:
            parts.append(getattr(el, "value", "") or "")
    return "\n".join(parts)


def _entries(path):
    if not os.path.exists(path):
        return []
    with open(path, encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def _by_prefix(elements, prefix):
    return next(el for el in elements if str(getattr(el, "key", "")).startswith(prefix))


def _button(at, label):
    return next(b for b in at.button if b.label == label)


def _props_page_script(td, week, capture, clear_cache_once=False, passed_over=None):
    slate_path = os.path.join(td, "nfl_scored_props.json")
    tracker_path = os.path.join(td, "bet_tracker.json")
    card = _fake_card(week=week, passed_over=passed_over)
    clear_block = (
        'if not st.session_state.get("_cache_cleared_once"):\n'
        '    st.cache_data.clear()\n'
        '    st.session_state["_cache_cleared_once"] = True\n'
        if clear_cache_once else ""
    )
    return f"""
import json, sys
sys.path.insert(0, {REPO!r})
import streamlit as st
{clear_block}import dashboard.nfl_views as nfl_views
from model import daily_bet_tracker
daily_bet_tracker.TRACKER_PATH = {tracker_path!r}
nfl_views.NFL_SCORED_PROPS_PATH = {slate_path!r}
_CARD = {card!r}
def _score(**kwargs):
    with open({capture!r}, "a", encoding="utf-8") as handle:
        handle.write(json.dumps({{"fn": "score", "week": {week}}}) + "\\n")
    return {{"generated_at": "2026-12-10T18:00:00+00:00", "season": 2026, "week": {week}, "source": "test-espn", "props": [], "slate": []}}
nfl_views.score_nfl_props_slate = _score
nfl_views.assemble_nfl_prop_card = lambda slate, **kw: _CARD
nfl_views.save_nfl_scored_props = lambda scored: None
nfl_views.log_nfl_prop_bet = lambda record, **kw: True
nfl_views.render_nfl_player_props_page(lambda info: None, lambda: 200.0)
"""


class TestF1RefreshNonce(unittest.TestCase):
    def tearDown(self):
        _restore_modules()

    def test_direct_calls_keyed_on_nonce_not_tick(self):
        calls = []

        def _score(**kwargs):
            calls.append(kwargs)
            week = 15 if len(calls) == 1 else 16
            return {"season": 2026, "week": week, "props": []}

        with tempfile.TemporaryDirectory() as td:
            _clear_caches()
            nfl_views.NFL_SCORED_PROPS_PATH = os.path.join(td, "missing.json")
            nfl_views.score_nfl_props_slate = _score
            nfl_views.save_nfl_scored_props = lambda scored: None
            # Tick 0: saved-slate path only, no scoring.
            slate, mode, _err = nfl_views._get_scored_nfl_props_cached(0, True)
            self.assertEqual(mode, "none")
            self.assertEqual(calls, [])
            # First nonce: scores once (week 15); rerun with same nonce reuses.
            slate, mode, _err = nfl_views._get_scored_nfl_props_cached(
                1, False, refresh_nonce="nonce-a",
            )
            self.assertEqual((slate["week"], mode), (15, "fresh"))
            slate2, _m, _e = nfl_views._get_scored_nfl_props_cached(
                1, False, refresh_nonce="nonce-a",
            )
            self.assertEqual(slate2["week"], 15)
            self.assertEqual(len(calls), 1)
            # A second session's first Refresh (its own tick 1, new nonce)
            # must re-score rather than serve nonce-a's cached slate.
            slate3, _m, _e = nfl_views._get_scored_nfl_props_cached(
                1, False, refresh_nonce="nonce-b",
            )
            self.assertEqual(slate3["week"], 16)
            self.assertEqual(len(calls), 2)
            # And nonce-a is still cached independently.
            slate4, _m, _e = nfl_views._get_scored_nfl_props_cached(
                1, False, refresh_nonce="nonce-a",
            )
            self.assertEqual(slate4["week"], 15)
            self.assertEqual(len(calls), 2)

    def test_two_sessions_each_refresh_click_scores_once(self):
        AppTest = _apptest()
        with tempfile.TemporaryDirectory() as td:
            tracker = os.path.join(td, "bet_tracker.json")
            with open(tracker, "w", encoding="utf-8") as handle:
                json.dump({"bets": []}, handle)
            capture1 = os.path.join(td, "s1.json")
            capture2 = os.path.join(td, "s2.json")

            # Session 1: scorer returns week 15.
            at1 = AppTest.from_string(
                _props_page_script(td, 15, capture1, clear_cache_once=True),
                default_timeout=90,
            ).run()
            self.assertEqual(_exceptions(at1), [])
            self.assertEqual(_entries(capture1), [])  # no network on load
            _button(at1, "Refresh props").click().run()
            self.assertEqual(_exceptions(at1), [])
            self.assertEqual(len(_entries(capture1)), 1)
            self.assertIn("Week 15", _all_text(at1))
            # Rerun without clicking: scorer not called again.
            at1.run()
            self.assertEqual(_exceptions(at1), [])
            self.assertEqual(len(_entries(capture1)), 1)

            # Session 2 (fresh AppTest/session_state, cache NOT cleared):
            # scorer now returns week 16. Its first Refresh (tick 1 again)
            # must call the scorer and show week 16.
            at2 = AppTest.from_string(
                _props_page_script(td, 16, capture2, clear_cache_once=False),
                default_timeout=90,
            ).run()
            self.assertEqual(_exceptions(at2), [])
            self.assertEqual(_entries(capture2), [])
            _button(at2, "Refresh props").click().run()
            self.assertEqual(_exceptions(at2), [])
            self.assertEqual(len(_entries(capture2)), 1)
            self.assertIn("Week 16", _all_text(at2))
            at2.run()
            self.assertEqual(_exceptions(at2), [])
            self.assertEqual(len(_entries(capture2)), 1)


class TestF2TimeBucket(unittest.TestCase):
    def tearDown(self):
        _restore_modules()

    def test_later_bucket_reassembles_and_kicked_off_game_drops_out(self):
        kickoff = datetime(2026, 12, 13, 18, 0, tzinfo=timezone.utc)
        before = kickoff - timedelta(minutes=2)
        after = kickoff + timedelta(minutes=1)
        calls = []

        def _assemble(slate, **kwargs):
            now = kwargs.get("now")
            if isinstance(now, str):
                now = datetime.fromisoformat(now.replace("Z", "+00:00"))
            calls.append(now)
            row = _estimated_row()
            if now is not None and now < kickoff:
                return {"priced_leans": [row], "passed_over": []}
            return {"priced_leans": [], "passed_over": [
                {"selection": row["selection"], "reason": "game already started"},
            ]}

        slate = {"season": 2026, "week": 15, "props": [_estimated_row()]}
        _clear_caches()
        nfl_views.assemble_nfl_prop_card = _assemble
        card1 = nfl_views._get_nfl_prop_card_cached(slate, now=before)
        self.assertEqual(len(card1["priced_leans"]), 1)
        # Same minute bucket: cached, assembler not called again.
        card1b = nfl_views._get_nfl_prop_card_cached(
            slate, now=before + timedelta(seconds=30),
        )
        self.assertEqual(len(calls), 1)
        self.assertEqual(len(card1b["priced_leans"]), 1)
        # Later bucket, past kickoff: re-assembled; game leaves priced leans.
        card2 = nfl_views._get_nfl_prop_card_cached(slate, now=after)
        self.assertEqual(len(calls), 2)
        self.assertEqual(card2["priced_leans"], [])
        self.assertEqual(card2["passed_over"][0]["reason"], "game already started")
        # The now handed to the assembler is the bucket start, matching the key.
        self.assertEqual(calls[0], before.replace(second=0, microsecond=0))
        bucket, bucket_dt = nfl_views._prop_card_time_bucket(now=after)
        self.assertEqual(bucket, int(after.timestamp() // 60))
        self.assertEqual(bucket_dt, after.replace(second=0, microsecond=0))


class TestF3NoRegistry(unittest.TestCase):
    def tearDown(self):
        _restore_modules()

    def test_registry_removed_and_assembler_always_gets_real_slate(self):
        self.assertFalse(hasattr(nfl_views, "_PROP_SLATE_REGISTRY"))
        seen = []

        def _assemble(slate, **kwargs):
            seen.append(dict(slate) if isinstance(slate, dict) else slate)
            return {"week_seen": (slate or {}).get("week")}

        _clear_caches()
        nfl_views.assemble_nfl_prop_card = _assemble
        fixed_now = datetime(2026, 12, 13, 12, 0, tzinfo=timezone.utc)
        # Many distinct slates (old registry evicted after 8): each
        # assembly must receive exactly the slate that was passed in.
        for week in range(15, 26):
            slate = {"season": 2026, "week": week, "props": []}
            card = nfl_views._get_nfl_prop_card_cached(slate, now=fixed_now)
            self.assertEqual(card["week_seen"], week)
        self.assertEqual([s.get("week") for s in seen], list(range(15, 26)))
        # Cached repeat of an early slate still resolves to its real card.
        again = nfl_views._get_nfl_prop_card_cached(
            {"season": 2026, "week": 15, "props": []}, now=fixed_now,
        )
        self.assertEqual(again["week_seen"], 15)
        self.assertEqual(len(seen), 11)  # cache hit, no spurious empty assembly
        # An explicit empty slate is passed through as {} (not a registry miss).
        empty = nfl_views._get_nfl_prop_card_cached({}, now=fixed_now)
        self.assertIsNone(empty["week_seen"])
        self.assertEqual(seen[-1], {})


class TestF4aLogFormReset(unittest.TestCase):
    def tearDown(self):
        _restore_modules()

    def _run_form(self, td, log_return):
        AppTest = _apptest()
        capture = os.path.join(td, "capture.json")
        row = _estimated_row()
        script = f"""
import json, sys
sys.path.insert(0, {REPO!r})
import streamlit as st
st.cache_data.clear()
import dashboard.nfl_views as nfl_views
_ROW = {row!r}
def _log(record, **kwargs):
    with open({capture!r}, "a", encoding="utf-8") as handle:
        handle.write(json.dumps({{"fn": "log", "odds": record.get("odds")}}) + "\\n")
    return {log_return!r}
nfl_views.log_nfl_prop_bet = _log
nfl_views._flush_pending_prop_log_clear()
if not st.session_state.get("_form_init_done"):
    st.session_state["nfl_prop_log_target"] = dict(_ROW)
    st.session_state["_form_init_done"] = True
_target = st.session_state.get("nfl_prop_log_target")
if isinstance(_target, dict) and _target:
    nfl_views._render_nfl_prop_log_form(_target, 200.0)
"""
        at = AppTest.from_string(script, default_timeout=90).run()
        self.assertEqual(_exceptions(at), [])
        _by_prefix(at.number_input, "nfl_prop_log_odds_").set_value(-125).run()
        self.assertEqual(_exceptions(at), [])
        _button(at, "Log prop bet").click().run()
        self.assertEqual(_exceptions(at), [])
        return at, capture, row

    def test_success_clears_form_and_shows_once(self):
        with tempfile.TemporaryDirectory() as td:
            at, capture, row = self._run_form(td, True)
            self.assertEqual(len(_entries(capture)), 1)
            # Success shown once on the submit run.
            self.assertEqual(_all_text(at).count("Logged Josh Allen"), 1)
            # Next run: deferred widget reset applied, form gone (target
            # was dropped at submit), success not repeated, no re-log.
            at.run()
            self.assertEqual(_exceptions(at), [])
            self.assertNotIn("Logged Josh Allen", _all_text(at))
            self.assertFalse(any(b.label == "Log prop bet" for b in at.button))
            self.assertEqual(len(_entries(capture)), 1)
            # Reopening the same target starts from fresh defaults.
            at.session_state["nfl_prop_log_target"] = dict(row)
            at.run()
            self.assertEqual(_exceptions(at), [])
            self.assertIsNone(_by_prefix(at.number_input, "nfl_prop_log_odds_").value)
            self.assertEqual(_by_prefix(at.number_input, "nfl_prop_log_stake_").value, 10.0)

    def test_already_logged_shows_info_not_success_and_does_not_double_log(self):
        with tempfile.TemporaryDirectory() as td:
            at, capture, _row = self._run_form(td, False)
            # log_nfl_prop_bet returned False (dedup): one recorded call,
            # an "already on the ledger" info notice, no success banner,
            # and the form is cleared so it cannot be submitted twice.
            self.assertEqual(len(_entries(capture)), 1)
            infos = "\n".join(getattr(el, "value", "") or "" for el in at.info)
            self.assertIn("already on the ledger", infos)
            successes = "\n".join(getattr(el, "value", "") or "" for el in at.success)
            self.assertNotIn("Logged Josh Allen", successes)
            at.run()
            self.assertEqual(_exceptions(at), [])
            self.assertFalse(any(b.label == "Log prop bet" for b in at.button))
            self.assertEqual(len(_entries(capture)), 1)


class TestF4bEvText(unittest.TestCase):
    def tearDown(self):
        _restore_modules()

    def test_ev_text_marks_estimated_like_pill(self):
        self.assertEqual(nfl_views._prop_ev_text(_estimated_row()), "est. +7.0%")
        self.assertEqual(nfl_views._prop_ev_text(_real_row()), "+7.0%")
        fair = _estimated_row(
            ev=None, over_ev=None, under_ev=None,
            pricing_mode="FAIR_ODDS_ONLY", pricing_badge="[FAIR ODDS ONLY]",
        )
        self.assertEqual(nfl_views._prop_ev_text(fair), "—")

    def test_ladder_ev_column_marks_estimated(self):
        ladder = {"rungs": [_estimated_row(), _real_row(player_name="James Cook")]}
        rows = nfl_views.format_alt_line_ladder_rows(ladder)
        self.assertEqual(rows[0]["EV"], "est. +7.0%")
        self.assertEqual(rows[1]["EV"], "+7.0%")


class TestF4cAnalystStaleSlate(unittest.TestCase):
    def tearDown(self):
        _restore_modules()

    def test_stale_reason_age_and_week(self):
        now = datetime(2026, 12, 13, 18, 0, tzinfo=timezone.utc)
        fresh15 = {"generated_at": now.isoformat(), "season": 2026, "week": 15, "props": []}
        self.assertIsNone(nfl_views._saved_prop_slate_stale_reason(
            fresh15, current_season=2026, current_week=15, now=now,
        ))
        old15 = dict(fresh15, generated_at=(now - timedelta(hours=25)).isoformat())
        reason = nfl_views._saved_prop_slate_stale_reason(
            old15, current_season=2026, current_week=15, now=now,
        )
        self.assertIn("24 hours", reason)
        # Fresh but wrong week.
        reason = nfl_views._saved_prop_slate_stale_reason(
            fresh15, current_season=2026, current_week=16, now=now,
        )
        self.assertIn("week 15", reason)
        # No timestamp + unknown current week: not declared stale (keeps
        # saved-only stub slates with no generated_at working).
        self.assertIsNone(nfl_views._saved_prop_slate_stale_reason(
            {"season": 2026, "week": 15, "props": []}, now=now,
        ))
        # No timestamp but known different week: stale on week alone.
        self.assertIsNotNone(nfl_views._saved_prop_slate_stale_reason(
            {"season": 2026, "week": 15, "props": []},
            current_season=2026, current_week=16, now=now,
        ))

    def test_analyst_page_passes_no_context_for_stale_slate(self):
        AppTest = _apptest()
        with tempfile.TemporaryDirectory() as td:
            capture = os.path.join(td, "capture.json")
            slate_path = os.path.join(td, "nfl_scored_props.json")
            tracker_path = os.path.join(td, "bet_tracker.json")
            with open(tracker_path, "w", encoding="utf-8") as handle:
                json.dump({"bets": []}, handle)
            old_gen = (datetime.now(timezone.utc) - timedelta(days=2)).isoformat()
            with open(slate_path, "w", encoding="utf-8") as handle:
                json.dump({
                    "generated_at": old_gen, "season": 2026, "week": 15,
                    "source": "saved-test", "props": [],
                }, handle)
            card = _fake_card(week=15)
            script = f"""
import json, sys
sys.path.insert(0, {REPO!r})
import streamlit as st
st.cache_data.clear()
import dashboard.nfl_views as nfl_views
import model.ai_analyst as ai
from model import daily_bet_tracker
daily_bet_tracker.TRACKER_PATH = {tracker_path!r}
nfl_views.NFL_SCORED_PROPS_PATH = {slate_path!r}
_CARD = {card!r}
def _note(entry):
    with open({capture!r}, "a", encoding="utf-8") as handle:
        handle.write(json.dumps(entry) + "\\n")
def _brief(*args, **kwargs):
    _note({{"fn": "brief", "prop_context": kwargs.get("player_prop_context") or ""}})
    return {{"text": "brief", "citations": []}}
def _assemble(slate, **kw):
    _note({{"fn": "assemble"}})
    return _CARD
ai.get_public_analyst_status = lambda: {{"configured": True, "label": "Test Analyst"}}
ai.get_analyst_status = lambda: {{"supports_search": False}}
ai.generate_slate_briefing = _brief
ai.scout_matchup = lambda *a, **k: {{"text": "scout", "citations": []}}
ai.ask_betting_analyst = lambda *a, **k: {{"text": "chat", "citations": [], "interaction_id": "x"}}
nfl_views._get_scored_nfl_slate_cached = lambda tick, use_saved=False: ({{"season": 2026, "week": 16, "games": [], "candidates": [], "slate": [], "injuries": {{}}}}, "saved")
nfl_views.assemble_nfl_prop_card = _assemble
nfl_views.render_nfl_ai_analyst_page(lambda c: "- src")
"""
            at = AppTest.from_string(script, default_timeout=90).run()
            self.assertEqual(_exceptions(at), [])
            self.assertIn("prop context unavailable", _all_text(at).lower())
            _button(at, "Generate Slate Briefing").click().run()
            self.assertEqual(_exceptions(at), [])
            entries = _entries(capture)
            brief = next(e for e in entries if e.get("fn") == "brief")
            self.assertEqual(brief["prop_context"], "")
            self.assertFalse(any(e.get("fn") == "assemble" for e in entries))


class TestF4dTimestamp(unittest.TestCase):
    def tearDown(self):
        _restore_modules()

    def test_nan_none_and_garbage(self):
        self.assertEqual(nfl_views._format_prop_timestamp(None), "—")
        self.assertEqual(nfl_views._format_prop_timestamp(float("nan")), "—")
        self.assertEqual(nfl_views._format_prop_timestamp("nan"), "—")
        self.assertEqual(nfl_views._format_prop_timestamp("NaT"), "—")
        self.assertEqual(nfl_views._format_prop_timestamp(""), "—")
        formatted = nfl_views._format_prop_timestamp("2026-12-13T18:30:00+00:00")
        self.assertNotEqual(formatted, "—")
        self.assertNotIn("nan", formatted.lower())
        self.assertEqual(nfl_views._format_prop_timestamp("not-a-date"), "not-a-date")


class TestF4ePassedOverEscaping(unittest.TestCase):
    def tearDown(self):
        _restore_modules()

    def test_selection_and_reason_escaped(self):
        AppTest = _apptest()
        with tempfile.TemporaryDirectory() as td:
            tracker = os.path.join(td, "bet_tracker.json")
            with open(tracker, "w", encoding="utf-8") as handle:
                json.dump({"bets": []}, handle)
            capture = os.path.join(td, "capture.json")
            evil = [{
                "selection": "<script>alert(1)</script>",
                "reason": "<b>bad</b> & **md**",
            }]
            at = AppTest.from_string(
                _props_page_script(td, 15, capture, clear_cache_once=True, passed_over=evil),
                default_timeout=90,
            ).run()
            self.assertEqual(_exceptions(at), [])
            _button(at, "Refresh props").click().run()
            self.assertEqual(_exceptions(at), [])
            text = _all_text(at)
            self.assertIn("&lt;script&gt;", text)
            self.assertIn("&lt;b&gt;bad&lt;/b&gt;", text)
            self.assertNotIn("<script>alert(1)</script>", text)


if __name__ == "__main__":
    unittest.main()
