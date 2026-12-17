import json
import os
import sys
import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from model import ai_analyst


def _make_mock_interaction(text="Mock analysis", interaction_id=None, citations=None):
    """Build a fake generate_content response (interaction_id is ignored; ids are generated)."""
    chunks = [SimpleNamespace(web=SimpleNamespace(title=c["title"], uri=c["url"])) for c in (citations or [])]
    parts = [SimpleNamespace(text="internal reasoning", thought=True), SimpleNamespace(text=text, thought=None)]
    content = SimpleNamespace(role="model", parts=parts)
    cand = SimpleNamespace(content=content, grounding_metadata=SimpleNamespace(grounding_chunks=chunks),
                           finish_reason="STOP")
    return SimpleNamespace(candidates=[cand])


def _opencode_stdout(*chunks):
    lines = [
        json.dumps({"type": "step_start", "part": {"type": "step-start"}}),
    ]
    for chunk in chunks:
        lines.append(json.dumps({"type": "text", "part": {"type": "text", "text": chunk}}))
    lines.append(json.dumps({"type": "step_finish", "part": {"type": "step-finish", "reason": "stop"}}))
    return "\n".join(lines) + "\n"


def _completed(stdout, returncode=0, stderr=""):
    return SimpleNamespace(returncode=returncode, stdout=stdout, stderr=stderr)


def _openai_response(text):
    response = MagicMock()
    response.raise_for_status.return_value = None
    response.json.return_value = {"choices": [{"message": {"content": text}}]}
    return response


class TestAIAnalyst(unittest.TestCase):
    def setUp(self):
        ai_analyst._CHAT_HISTORY.clear()

    def test_get_gemini_api_key_ignores_placeholder(self):
        with patch.dict(os.environ, {"GEMINI_API_KEY": "your_gemini_api_key_here"}, clear=False):
            with patch.object(ai_analyst.config, "GEMINI_API_KEY", None):
                self.assertIsNone(ai_analyst.get_gemini_api_key())

    def test_get_active_provider_prefers_config_then_env_then_default(self):
        with patch.object(ai_analyst.config, "ANALYST_PROVIDER", "Gemini", create=True):
            self.assertEqual(ai_analyst.get_active_provider(), "gemini")
        with patch.object(ai_analyst.config, "ANALYST_PROVIDER", "", create=True):
            with patch.dict(os.environ, {"ANALYST_PROVIDER": "openai_compat"}):
                self.assertEqual(ai_analyst.get_active_provider(), "openai_compat")
        with patch.object(ai_analyst.config, "ANALYST_PROVIDER", "", create=True):
            env = {k: v for k, v in os.environ.items() if k != "ANALYST_PROVIDER"}
            with patch.dict(os.environ, env, clear=True):
                self.assertEqual(ai_analyst.get_active_provider(), "opencode_cli")

    def test_scout_matchup_calls_interactions_with_google_search_and_citations(self):
        mock_client = MagicMock()
        mock_client.models.generate_content.return_value = _make_mock_interaction(
            text="BOS is healthy; LAL has AD questionable.",
            interaction_id="int_scout_1",
            citations=[
                {"title": "ESPN Injuries", "url": "https://espn.com/nba/injuries"},
                {"title": "ESPN Injuries", "url": "https://espn.com/nba/injuries"},  # duplicate
            ],
        )

        with patch.object(ai_analyst.config, "ANALYST_PROVIDER", "gemini", create=True):
            with patch.object(ai_analyst, "_get_client", return_value=mock_client):
                res = ai_analyst.scout_matchup(
                    "LAL",
                    "BOS",
                    game_context={
                        "home_win_prob": 0.44,
                        "away_win_prob": 0.56,
                        "home_odds": 135,
                        "away_odds": -155,
                        "home_ev": 3.3,
                        "away_ev": -2.1,
                        "spread_point": 3.5,
                        "expected_margin": -2.8,
                    },
                    use_google_search=True,
                )

        self.assertEqual(res["text"], "BOS is healthy; LAL has AD questionable.")
        self.assertTrue(res["interaction_id"])
        self.assertEqual(len(res["citations"]), 1)
        self.assertEqual(res["citations"][0]["url"], "https://espn.com/nba/injuries")

        kwargs = mock_client.models.generate_content.call_args.kwargs
        self.assertEqual(kwargs["model"], "gemini-4-hydrogen")
        cfg = kwargs["config"]
        self.assertEqual(len(cfg.tools), 1)
        self.assertIsNotNone(cfg.tools[0].google_search)
        self.assertIn("BOS @ LAL", kwargs["contents"][-1].parts[0].text)
        self.assertTrue(cfg.system_instruction)

    def test_ask_betting_analyst_replays_history_for_follow_ups(self):
        mock_client = MagicMock()
        mock_client.models.generate_content.side_effect = [
            _make_mock_interaction(text="First answer"),
            _make_mock_interaction(text="Follow-up answer"),
        ]

        with patch.object(ai_analyst.config, "ANALYST_PROVIDER", "gemini", create=True):
            with patch.object(ai_analyst, "_get_client", return_value=mock_client):
                first = ai_analyst.ask_betting_analyst(
                    "Who is out tonight?", context_summary="Top +EV ML: BOS (+$5.20)", use_google_search=False
                )
                second = ai_analyst.ask_betting_analyst(
                    "What about their back-to-back?",
                    previous_interaction_id=first["interaction_id"],
                    use_google_search=False,
                )

        self.assertEqual(first["text"], "First answer")  # thought parts are excluded
        self.assertEqual(second["text"], "Follow-up answer")
        self.assertNotEqual(first["interaction_id"], second["interaction_id"])
        kwargs = mock_client.models.generate_content.call_args.kwargs
        contents = kwargs["contents"]
        self.assertEqual([c.role for c in contents], ["user", "model", "user"])
        self.assertIn("Top +EV ML", contents[0].parts[0].text)
        self.assertEqual(contents[2].parts[0].text, "What about their back-to-back?")
        self.assertFalse(kwargs["config"].tools)

    def test_empty_response_raises(self):
        mock_client = MagicMock()
        mock_client.models.generate_content.return_value = _make_mock_interaction(text="")
        with patch.object(ai_analyst.config, "ANALYST_PROVIDER", "gemini", create=True):
            with patch.object(ai_analyst, "_get_client", return_value=mock_client):
                with self.assertRaises(RuntimeError):
                    ai_analyst.ask_betting_analyst("hi", use_google_search=False)

    def test_generate_slate_briefing_formats_ev_bets(self):
        mock_client = MagicMock()
        mock_client.models.generate_content.return_value = _make_mock_interaction(
            text="Slate summary",
            interaction_id="int_slate_1",
        )

        ev_bets = [{"team": "BOS", "opponent": "LAL", "odds": -150, "model_prob": 0.65, "edge": 0.05, "ev": 8.5}]
        spread_bets = [{"team": "NYK", "opponent": "MIA", "line": -4.5, "odds": -110, "model_prob": 0.58, "ev": 10.7}]

        with patch.object(ai_analyst.config, "ANALYST_PROVIDER", "gemini", create=True):
            with patch.object(ai_analyst, "_get_client", return_value=mock_client):
                res = ai_analyst.generate_slate_briefing(
                    ev_bets, spread_bets, perf_summary={"total_bets": 12, "win_rate": 58.3, "roi": 7.4}
                )

        self.assertEqual(res["text"], "Slate summary")
        kwargs = mock_client.models.generate_content.call_args.kwargs
        prompt = kwargs["contents"][-1].parts[0].text
        self.assertIn("BOS vs LAL", prompt)
        self.assertIn("NYK -4.5 vs MIA", prompt)
        self.assertIn("ROI +7.4%", prompt)

    def test_opencode_cli_parses_json_replays_history_and_injects_injuries(self):
        first = _completed(_opencode_stdout("AD is out."))
        second = _completed(_opencode_stdout("Still ", "out."))
        injuries = {
            "LAL": [{
                "athlete": {"displayName": "Anthony Davis", "position": {"abbreviation": "PF"}},
                "status": "Out",
                "details": {"side": "Left", "type": "Knee", "detail": "Sprain"},
                "shortComment": "Davis will not play.",
            }],
            "BOS": [],
        }

        with patch.object(ai_analyst.config, "ANALYST_PROVIDER", "opencode_cli", create=True):
            with patch.object(ai_analyst, "_find_opencode_bin", return_value="/fake/opencode"):
                with patch("model.ai_analyst.subprocess.run", side_effect=[first, second]) as run:
                    scout = ai_analyst.scout_matchup(
                        "LAL", "BOS", use_google_search=False, injuries_by_team=injuries
                    )
                    follow = ai_analyst.ask_betting_analyst(
                        "Does that change the spread?",
                        previous_interaction_id=scout["interaction_id"],
                        use_google_search=False,
                    )

        self.assertEqual(scout["text"], "AD is out.")
        self.assertEqual(scout["citations"], [])
        self.assertEqual(follow["text"], "Still out.")
        self.assertNotEqual(scout["interaction_id"], follow["interaction_id"])

        first_cmd = run.call_args_list[0].args[0]
        self.assertEqual(
            first_cmd[:6],
            ["/fake/opencode", "run", "-m", "opencode/deepseek-v4.1-flash-free", "--format", "json"],
        )
        self.assertEqual(first_cmd[6], "--archived")
        self.assertIn("Anthony Davis (PF) — Out (Left, Knee, Sprain)", first_cmd[7])
        self.assertIn("Davis will not play.", first_cmd[7])
        self.assertIn("BOS:", first_cmd[7])
        self.assertIn("None listed", first_cmd[7])
        self.assertEqual(run.call_args_list[0].kwargs["timeout"], 90)

        follow_prompt = run.call_args_list[1].args[0][-1]
        self.assertIn("User: ", follow_prompt)
        self.assertIn("AD is out.", follow_prompt)
        self.assertIn("Does that change the spread?", follow_prompt)

    def test_opencode_plain_stdout_fallback(self):
        with patch.object(ai_analyst.config, "ANALYST_PROVIDER", "opencode_cli", create=True):
            with patch.object(ai_analyst, "_find_opencode_bin", return_value="/fake/opencode"):
                with patch("model.ai_analyst.subprocess.run", return_value=_completed("Plain OK\n")):
                    res = ai_analyst.ask_betting_analyst("Reply with OK", use_google_search=False)
        self.assertEqual(res["text"], "Plain OK")
        self.assertEqual(res["citations"], [])

    def test_opencode_nonzero_exit_raises(self):
        with patch.object(ai_analyst.config, "ANALYST_PROVIDER", "opencode_cli", create=True):
            with patch.object(ai_analyst, "_find_opencode_bin", return_value="/fake/opencode"):
                with patch(
                    "model.ai_analyst.subprocess.run",
                    return_value=_completed("", returncode=1, stderr="model missing"),
                ):
                    with self.assertRaises(RuntimeError):
                        ai_analyst.ask_betting_analyst("hi", use_google_search=False)

    def test_openai_compat_posts_messages_and_replays_history(self):
        injuries = [{
            "team": {"abbreviation": "NYK"},
            "injuries": [{
                "player_name": "Jalen Brunson",
                "status": "Questionable",
                "description": "ankle soreness",
            }],
        }]
        with patch.object(ai_analyst.config, "ANALYST_PROVIDER", "openai_compat", create=True):
            with patch.object(ai_analyst.config, "ANALYST_MODEL", "deepseek/deepseek-chat:free", create=True):
                with patch.object(ai_analyst.config, "ANALYST_BASE_URL", "https://openrouter.ai/api/v1", create=True):
                    with patch.dict(os.environ, {"ANALYST_API_KEY": "sk-test"}, clear=False):
                        with patch("model.ai_analyst.requests.post", side_effect=[
                            _openai_response("Brunson is a game-time decision."),
                            _openai_response("Lean under if he sits."),
                        ]) as post:
                            briefing = ai_analyst.generate_slate_briefing(
                                [{"team": "NYK", "opponent": "MIA", "odds": -120, "model_prob": 0.6, "edge": 0.04, "ev": 5}],
                                [],
                                injuries_by_team=injuries,
                                use_google_search=False,
                            )
                            follow = ai_analyst.ask_betting_analyst(
                                "What if he is ruled out?",
                                previous_interaction_id=briefing["interaction_id"],
                            )

        self.assertEqual(briefing["text"], "Brunson is a game-time decision.")
        self.assertEqual(briefing["citations"], [])
        self.assertEqual(follow["text"], "Lean under if he sits.")

        first = post.call_args_list[0]
        self.assertEqual(first.args[0], "https://openrouter.ai/api/v1/chat/completions")
        self.assertEqual(first.kwargs["headers"]["Authorization"], "Bearer sk-test")
        body = first.kwargs["json"]
        self.assertEqual(body["model"], "deepseek/deepseek-chat:free")
        self.assertEqual(body["messages"][0]["role"], "system")
        self.assertIn("Jalen Brunson — Questionable", body["messages"][-1]["content"])
        self.assertIn("NYK vs MIA", body["messages"][-1]["content"])

        follow_messages = post.call_args_list[1].kwargs["json"]["messages"]
        self.assertEqual(
            [m["role"] for m in follow_messages],
            ["system", "user", "assistant", "user"],
        )
        self.assertEqual(follow_messages[2]["content"], "Brunson is a game-time decision.")
        self.assertEqual(follow_messages[3]["content"], "What if he is ruled out?")

    def test_identity_rule_reaches_gemini_and_follow_ups(self):
        mock_client = MagicMock()
        mock_client.models.generate_content.side_effect = [
            _make_mock_interaction(text="First answer"),
            _make_mock_interaction(text="Follow-up answer"),
        ]
        with patch.object(ai_analyst.config, "ANALYST_PROVIDER", "gemini", create=True):
            with patch.object(ai_analyst, "_get_client", return_value=mock_client):
                first = ai_analyst.ask_betting_analyst("hi", use_google_search=False)
                ai_analyst.ask_betting_analyst(
                    "more",
                    previous_interaction_id=first["interaction_id"],
                    use_google_search=False,
                )

        self.assertEqual(mock_client.models.generate_content.call_count, 2)
        for call in mock_client.models.generate_content.call_args_list:
            self.assertIn(
                "Never state, confirm, or speculate",
                call.kwargs["config"].system_instruction,
            )

    def test_identity_rule_reaches_openai_compat_and_follow_ups(self):
        with patch.object(ai_analyst.config, "ANALYST_PROVIDER", "openai_compat", create=True):
            with patch.dict(os.environ, {"ANALYST_API_KEY": "sk-test"}, clear=False):
                with patch("model.ai_analyst.requests.post", side_effect=[
                    _openai_response("First answer"),
                    _openai_response("Follow-up answer"),
                ]) as post:
                    first = ai_analyst.ask_betting_analyst("hi", use_google_search=False)
                    ai_analyst.ask_betting_analyst(
                        "more",
                        previous_interaction_id=first["interaction_id"],
                        use_google_search=False,
                    )

        self.assertEqual(post.call_count, 2)
        for call in post.call_args_list:
            system = call.kwargs["json"]["messages"][0]
            self.assertEqual(system["role"], "system")
            self.assertIn("Never state, confirm, or speculate", system["content"])

    def test_identity_rule_reaches_opencode_and_follow_ups(self):
        with patch.object(ai_analyst.config, "ANALYST_PROVIDER", "opencode_cli", create=True):
            with patch.object(ai_analyst, "_find_opencode_bin", return_value="/fake/opencode"):
                with patch("model.ai_analyst.subprocess.run", side_effect=[
                    _completed(_opencode_stdout("First answer")),
                    _completed(_opencode_stdout("Follow-up answer")),
                ]) as run:
                    first = ai_analyst.ask_betting_analyst("hi", use_google_search=False)
                    ai_analyst.ask_betting_analyst(
                        "more",
                        previous_interaction_id=first["interaction_id"],
                        use_google_search=False,
                    )

        self.assertEqual(run.call_count, 2)
        for call in run.call_args_list:
            self.assertIn("Never state, confirm, or speculate", call.args[0][-1])

    def test_get_public_analyst_status_hides_backend_names(self):
        with patch.object(ai_analyst.config, "ANALYST_PROVIDER", "opencode_cli", create=True):
            with patch.object(ai_analyst, "_find_opencode_bin", return_value="/fake/opencode"):
                ready = ai_analyst.get_public_analyst_status()
            with patch.object(ai_analyst, "_find_opencode_bin", return_value=None):
                missing = ai_analyst.get_public_analyst_status()

        self.assertEqual(set(ready), {"configured", "label", "setup_hint"})
        self.assertEqual(ready["label"], "AI Analyst")
        self.assertTrue(ready["configured"])
        self.assertFalse(missing["configured"])
        self.assertIn("analyst_provider", missing["setup_hint"].lower())
        text = (json.dumps(ready) + json.dumps(missing)).lower()
        for name in ("opencode", "deepseek", "gemini", "openrouter", "openai", "google", "cli"):
            self.assertNotIn(name, text)

    def test_public_functions_raise_generic_errors(self):
        calls = [
            lambda: ai_analyst.scout_matchup("LAL", "BOS", use_google_search=False),
            lambda: ai_analyst.generate_slate_briefing([], [], use_google_search=False),
            lambda: ai_analyst.ask_betting_analyst("hi", use_google_search=False),
        ]
        for exc in (RuntimeError("Gemini via OpenCode deepseek failed"), ValueError("openai error")):
            with patch.object(ai_analyst, "_run_interaction", side_effect=exc):
                for call in calls:
                    with self.assertRaises(RuntimeError) as ctx:
                        call()
                    message = str(ctx.exception).lower()
                    self.assertIn("ai analyst", message)
                    for name in (
                        "opencode", "deepseek", "gemini", "openrouter", "openai", "google", "cli",
                    ):
                        self.assertNotIn(name, message)

    def test_get_analyst_status_for_each_provider(self):
        with patch.object(ai_analyst.config, "ANALYST_PROVIDER", "opencode_cli", create=True):
            with patch.object(ai_analyst, "_find_opencode_bin", return_value="/fake/opencode"):
                ready = ai_analyst.get_analyst_status()
            with patch.object(ai_analyst, "_find_opencode_bin", return_value=None):
                missing = ai_analyst.get_analyst_status()
        self.assertEqual(ready["provider"], "opencode_cli")
        self.assertEqual(ready["model"], "opencode/deepseek-v4.1-flash-free")
        self.assertTrue(ready["configured"])
        self.assertFalse(ready["supports_search"])
        self.assertIn("DeepSeek", ready["label"])
        self.assertFalse(missing["configured"])

        with patch.object(ai_analyst.config, "ANALYST_PROVIDER", "openai_compat", create=True):
            with patch.dict(os.environ, {"OPENROUTER_API_KEY": "your_openrouter_api_key_here"}, clear=False):
                with patch.object(ai_analyst.config, "ANALYST_API_KEY", None, create=True):
                    with patch.object(ai_analyst.config, "OPENROUTER_API_KEY", None, create=True):
                        env = os.environ.copy()
                        env["OPENROUTER_API_KEY"] = "your_openrouter_api_key_here"
                        env.pop("ANALYST_API_KEY", None)
                        env.pop("OPENAI_API_KEY", None)
                        with patch.dict(os.environ, env, clear=True):
                            placeholder = ai_analyst.get_analyst_status()
            with patch.dict(os.environ, {"ANALYST_API_KEY": "sk-live"}, clear=False):
                live = ai_analyst.get_analyst_status()
        self.assertFalse(placeholder["configured"])
        self.assertTrue(live["configured"])
        self.assertEqual(live["provider"], "openai_compat")
        self.assertFalse(live["supports_search"])

        with patch.object(ai_analyst.config, "ANALYST_PROVIDER", "gemini", create=True):
            with patch.object(ai_analyst, "is_gemini_configured", return_value=True):
                gemini = ai_analyst.get_analyst_status()
        self.assertEqual(gemini["provider"], "gemini")
        self.assertTrue(gemini["configured"])
        self.assertTrue(gemini["supports_search"])
        self.assertEqual(gemini["model"], "gemini-4-hydrogen")


class TestNFLAIAnalyst(unittest.TestCase):
    def setUp(self):
        ai_analyst._CHAT_HISTORY.clear()

    def test_system_instruction_selection_and_identity_redaction(self):
        identity_rule = (
            "Never state, confirm, or speculate about which AI model, vendor, provider, "
            "or tool powers you"
        )
        self.assertEqual(ai_analyst._system_instruction(), ai_analyst._ANALYST_SYSTEM_INSTRUCTION)
        self.assertEqual(ai_analyst._system_instruction("nba"), ai_analyst._ANALYST_SYSTEM_INSTRUCTION)
        self.assertEqual(
            ai_analyst._system_instruction(sport="nfl"), ai_analyst._NFL_ANALYST_SYSTEM_INSTRUCTION
        )
        self.assertIn(identity_rule, ai_analyst._ANALYST_SYSTEM_INSTRUCTION)
        self.assertIn(identity_rule, ai_analyst._NFL_ANALYST_SYSTEM_INSTRUCTION)
        nfl_instruction = ai_analyst._NFL_ANALYST_SYSTEM_INSTRUCTION
        for phrase in (
            "Dual-Signal Consensus Elo/EPA/XGBoost",
            "QB-adjusted Elo",
            "opponent-adjusted EPA/play",
            "key-number distributions on 3 & 7",
            "weather",
            "rest",
            "bye",
            "short weeks",
            "positional injuries",
            "line movement",
        ):
            self.assertIn(phrase, nfl_instruction)

    def test_run_interaction_threads_sport_to_backend_helpers(self):
        fake = {"text": "ok", "citations": [], "interaction_id": "x"}
        with patch.object(ai_analyst.config, "ANALYST_PROVIDER", "gemini", create=True):
            with patch.object(ai_analyst, "_run_gemini", return_value=fake) as run_gemini:
                ai_analyst._run_interaction("hi")
                ai_analyst._run_interaction("hi", sport="nfl")
        self.assertEqual(run_gemini.call_args_list[0].args[1], ai_analyst._ANALYST_SYSTEM_INSTRUCTION)
        self.assertEqual(run_gemini.call_args_list[0].kwargs["sport"], "nba")
        self.assertEqual(
            run_gemini.call_args_list[1].args[1], ai_analyst._NFL_ANALYST_SYSTEM_INSTRUCTION
        )
        self.assertEqual(run_gemini.call_args_list[1].kwargs["sport"], "nfl")
        self.assertIs(ai_analyst._call_gemini, ai_analyst._run_gemini)
        self.assertIs(ai_analyst._call_openai_compat, ai_analyst._run_openai_compat)
        self.assertIs(ai_analyst._call_opencode_cli, ai_analyst._run_opencode)

    def test_ask_betting_analyst_passes_sport_nfl(self):
        fake = {"text": "ok", "citations": [], "interaction_id": "x"}
        with patch.object(ai_analyst, "_run_interaction", return_value=fake) as run_interaction:
            ai_analyst._run_public_interaction("hi", sport="nfl")
            self.assertEqual(run_interaction.call_args.kwargs["sport"], "nfl")
        with patch.object(ai_analyst, "_run_public_interaction", return_value=fake) as run_public:
            ai_analyst.ask_betting_analyst("Who starts at QB?", sport="nfl")
            ai_analyst.ask_betting_analyst("Who is out tonight?")
        self.assertEqual(run_public.call_args_list[0].kwargs["sport"], "nfl")
        self.assertEqual(run_public.call_args_list[1].kwargs["sport"], "nba")

    def test_scout_matchup_nfl_formats_weather_qb_signals_totals_and_injuries(self):
        injuries = {
            "KC": [{
                "athlete": {"displayName": "Travis Kelce", "position": {"abbreviation": "TE"}},
                "status": "Questionable",
                "details": {"side": "Left", "type": "Ankle", "detail": "Sprain"},
                "comment": "Kelce was limited in practice.",
            }],
            "BUF": [{
                "athlete": {"displayName": "Matt Milano", "position": {"abbreviation": "LB"}},
                "status": "Out",
                "details": {"type": "Pectoral", "detail": "Strain"},
                "shortComment": "Milano will not play.",
            }],
        }
        fake = {"text": "ok", "citations": [], "interaction_id": "x"}
        with patch.object(ai_analyst, "_run_public_interaction", return_value=fake) as run_public:
            ai_analyst.scout_matchup(
                "KC",
                "BUF",
                game_context={
                    "week": 7,
                    "commence_time": "Sunday 4:25 PM ET",
                    "neutral_site": True,
                    "venue": "Highmark Stadium",
                    "roof": "outdoors",
                    "indoor": False,
                    "temp": 28,
                    "wind": 18,
                    "precip_pct": 40,
                    "home_qb_name": "Patrick Mahomes",
                    "away_qb_name": "Josh Allen",
                    "qb_flags": {
                        "home": "Mahomes - Questionable (ankle)",
                        "away": "Allen - Probable (shoulder)",
                    },
                    "home_rest": 10,
                    "away_rest": 4,
                    "home_post_bye": True,
                    "away_short_week": True,
                    "is_short_week": True,
                    "is_divisional": True,
                    "signal_a_home_prob": 0.60,
                    "signal_b_home_prob": 0.55,
                    "consensus_home_prob": 0.575,
                    "home_odds": -160,
                    "away_odds": 140,
                    "pred_margin": 4.2,
                    "spread_point": -3.5,
                    "pred_total": 47.5,
                    "total_point": 45.5,
                    "home_ev": 6.25,
                    "away_ev": -1.5,
                    "spread_ev": 4.1,
                    "total_ev": 5.3,
                },
                use_google_search=False,
                injuries_by_team=injuries,
                sport="nfl",
            )

        prompt = run_public.call_args.args[0]
        self.assertEqual(run_public.call_args.kwargs["sport"], "nfl")
        self.assertIn("Analyze this NFL matchup", prompt)
        self.assertIn("Week 7", prompt)
        self.assertIn("Kickoff: Sunday 4:25 PM ET", prompt)
        self.assertIn("Neutral Site: Yes", prompt)
        self.assertIn("Highmark Stadium", prompt)
        self.assertIn("Weather:", prompt)
        self.assertIn("temp 28°F", prompt)
        self.assertIn("wind 18 mph", prompt)
        self.assertIn("precip 40%", prompt)
        self.assertIn("Starting QBs:", prompt)
        self.assertIn("Patrick Mahomes", prompt)
        self.assertIn("Josh Allen", prompt)
        self.assertIn("QB Injury Flags:", prompt)
        self.assertIn("Questionable (ankle)", prompt)
        self.assertIn("Probable (shoulder)", prompt)
        self.assertIn("Rest:", prompt)
        self.assertIn("KC 10 days", prompt)
        self.assertIn("BUF 4 days", prompt)
        self.assertIn("Bye Week:", prompt)
        self.assertIn("Short Week: Yes", prompt)
        self.assertIn("Divisional Game: Yes", prompt)
        self.assertIn("Signal A Win Probabilities: KC 60.0% vs BUF 40.0%", prompt)
        self.assertIn("Signal B Win Probabilities: KC 55.0% vs BUF 45.0%", prompt)
        self.assertIn("Consensus Win Probabilities: KC 57.5% vs BUF 42.5%", prompt)
        self.assertIn("DraftKings Moneyline: KC -160 | BUF +140", prompt)
        self.assertIn("Projected Margin: +4.2", prompt)
        self.assertIn("DraftKings Spread: KC -3.5", prompt)
        self.assertIn("Projected Total: 47.5", prompt)
        self.assertIn("DraftKings Over/Under: 45.5", prompt)
        self.assertIn("Consensus EV ($100):", prompt)
        self.assertIn("KC moneyline +$6.25", prompt)
        self.assertIn("BUF moneyline -$1.50", prompt)
        self.assertIn("Spread +$4.10", prompt)
        self.assertIn("Total +$5.30", prompt)
        self.assertIn("Travis Kelce (TE) — Questionable (Left, Ankle, Sprain)", prompt)
        self.assertIn("Kelce was limited in practice.", prompt)
        self.assertIn("Matt Milano (LB) — Out (Pectoral, Strain)", prompt)
        self.assertIn("1. **QB & Injury Report**", prompt)
        self.assertIn("2. **Weather, Venue & Situational Edge**", prompt)
        self.assertIn("3. **Key Numbers & Dual-Signal Model Check**", prompt)
        self.assertIn("4. **Bottom Line**", prompt)

    def test_scout_matchup_nfl_indoor_dome_venue(self):
        fake = {"text": "ok", "citations": [], "interaction_id": "x"}
        with patch.object(ai_analyst, "_run_public_interaction", return_value=fake) as run_public:
            ai_analyst.scout_matchup(
                "LAR",
                "PHI",
                game_context={
                    "week": 12,
                    "venue": "SoFi Stadium",
                    "roof": "dome",
                    "indoor": True,
                    "temp": 70,
                    "wind": 0,
                    "precip_pct": 0,
                    "home_qb_name": "Matthew Stafford",
                    "away_qb_name": "Jalen Hurts",
                },
                use_google_search=False,
                sport="nfl",
            )
        prompt = run_public.call_args.args[0]
        self.assertIn("Venue/Roof: SoFi Stadium — Indoor/Dome", prompt)
        self.assertNotIn("Weather:", prompt)
        self.assertNotIn("temp 70", prompt)

    def test_generate_slate_briefing_nfl_includes_totals(self):
        fake = {"text": "ok", "citations": [], "interaction_id": "x"}
        ev_bets = [{"team": "KC", "opponent": "BUF", "odds": -160, "model_prob": 0.62, "edge": 0.05, "ev": 6.2}]
        spread_bets = [{"team": "KC", "opponent": "BUF", "line": -3.5, "odds": -110, "model_prob": 0.57, "ev": 4.4}]
        total_bets = [{
            "team": "KC", "opponent": "BUF", "pick": "Over", "line": 47.5,
            "odds": -110, "model_prob": 0.58, "edge": 0.06, "ev": 7.4,
        }]
        with patch.object(ai_analyst, "_run_public_interaction", return_value=fake) as run_public:
            ai_analyst.generate_slate_briefing(
                ev_bets,
                spread_bets,
                use_google_search=False,
                total_ev_bets=total_bets,
                sport="nfl",
            )
            ai_analyst.generate_slate_briefing([], [], use_google_search=False, sport="nfl")

        prompt = run_public.call_args_list[0].args[0]
        self.assertEqual(run_public.call_args_list[0].kwargs["sport"], "nfl")
        self.assertIn("This Week's NFL +EV Model Candidates (EV per $100):", prompt)
        self.assertIn("Moneyline +EV Bets:", prompt)
        self.assertIn("KC vs BUF (-160)", prompt)
        self.assertIn("Spread +EV Bets:", prompt)
        self.assertIn("KC -3.5 vs BUF", prompt)
        self.assertIn("Game Totals (Over/Under) +EV Bets:", prompt)
        self.assertIn("Over 47.5", prompt)
        self.assertIn("Model 58.0%", prompt)
        self.assertIn("EV +$7.40", prompt)
        self.assertIn("QB injury", prompt)
        self.assertIn("weather/roof", prompt)
        self.assertIn("key numbers 3 and 7", prompt)
        self.assertIn("short-week", prompt)
        empty_prompt = run_public.call_args_list[1].args[0]
        self.assertIn("Game Totals (Over/Under) +EV Bets: None above threshold.", empty_prompt)

    def test_nfl_system_instruction_reaches_gemini(self):
        mock_client = MagicMock()
        mock_client.models.generate_content.return_value = _make_mock_interaction(text="NFL scout")
        with patch.object(ai_analyst.config, "ANALYST_PROVIDER", "gemini", create=True):
            with patch.object(ai_analyst, "_get_client", return_value=mock_client):
                ai_analyst.scout_matchup(
                    "KC", "BUF", game_context={"week": 7}, use_google_search=False, sport="nfl"
                )
        cfg = mock_client.models.generate_content.call_args.kwargs["config"]
        self.assertEqual(cfg.system_instruction, ai_analyst._NFL_ANALYST_SYSTEM_INSTRUCTION)
        self.assertIn("Never state, confirm, or speculate", cfg.system_instruction)

    def test_nfl_system_instruction_reaches_openai_compat(self):
        with patch.object(ai_analyst.config, "ANALYST_PROVIDER", "openai_compat", create=True):
            with patch.dict(os.environ, {"ANALYST_API_KEY": "sk-test"}, clear=False):
                with patch("model.ai_analyst.requests.post", return_value=_openai_response("ok")) as post:
                    ai_analyst.ask_betting_analyst("Who starts at QB?", sport="nfl")
        system = post.call_args.kwargs["json"]["messages"][0]
        self.assertEqual(system["content"], ai_analyst._NFL_ANALYST_SYSTEM_INSTRUCTION)
        self.assertIn("Never state, confirm, or speculate", system["content"])

    def test_nfl_system_instruction_reaches_opencode_cli(self):
        with patch.object(ai_analyst.config, "ANALYST_PROVIDER", "opencode_cli", create=True):
            with patch.object(ai_analyst, "_find_opencode_bin", return_value="/fake/opencode"):
                with patch(
                    "model.ai_analyst.subprocess.run",
                    return_value=_completed(_opencode_stdout("ok")),
                ) as run:
                    ai_analyst.ask_betting_analyst("Who starts at QB?", sport="nfl")
        full_prompt = run.call_args.args[0][-1]
        self.assertIn(ai_analyst._NFL_ANALYST_SYSTEM_INSTRUCTION, full_prompt)
        self.assertIn("Never state, confirm, or speculate", full_prompt)
        self.assertNotIn("Elo/SRS/XGBoost", full_prompt)

    def test_qb_flags_skip_false_and_label_true_statuses(self):
        flags = {
            "home_qb_out": True,
            "home_qb_doubtful": False,
            "home_qb_questionable": False,
            "home_qb_ir": False,
            "away_qb_out": False,
            "away_qb_doubtful": False,
            "away_qb_questionable": True,
            "away_qb_ir": False,
        }
        text = ai_analyst._format_qb_flags(flags, "NE", "MIN")
        self.assertIn("NE: QB Out", text)
        self.assertIn("MIN: QB Questionable", text)
        self.assertNotIn("False", text)
        self.assertEqual(
            ai_analyst._format_qb_flags({
                "home_qb_out": False, "away_qb_out": False, "home_qb_ir": False,
            }, "NE", "MIN"),
            "",
        )
        ir = ai_analyst._format_qb_flags({"home_qb_ir": True, "away_qb_out": False}, "NE", "MIN")
        self.assertEqual(ir, "NE: QB Injured Reserve")

    def test_scout_annotates_fallback_qb_spread_side_and_signed_ev(self):
        fake = {"text": "ok", "citations": [], "interaction_id": "x"}
        injuries = {
            "NE": [{"player": "Drake Maye", "position": "QB", "status": "Out"}],
        }
        with patch.object(ai_analyst, "_run_public_interaction", return_value=fake) as run_public:
            ai_analyst.scout_matchup(
                "NE",
                "MIN",
                game_context={
                    "home_qb_name": "T.DeVito",
                    "away_qb_name": "K.Cousins",
                    "home_starter_out_fallback": True,
                    "away_assumed_starter_injury_status": "Questionable",
                    "qb_flags": {
                        "home_qb_out": True,
                        "away_qb_questionable": False,
                        "home_qb_doubtful": False,
                    },
                    "home_odds": -110,
                    "away_odds": 190,
                    "pred_total": 44,
                    "spread_ev": -6.96,
                    "spread_ev_side": "NE +4.5",
                    "away_ev": 4.5,
                    "indoor": None,
                },
                use_google_search=False,
                injuries_by_team=injuries,
                sport="nfl",
            )
        prompt = run_public.call_args.args[0]
        self.assertIn("Starting QBs: NE T.DeVito (backup/fallback) | MIN K.Cousins (Questionable)", prompt)
        self.assertIn("NE: QB Out", prompt)
        self.assertNotIn("False", prompt.split("QB Injury Flags:")[-1].split("\n", 1)[0])
        self.assertNotIn("Drake Maye", prompt.split("Starting QBs:")[0])
        self.assertIn("- Drake Maye (QB) — Out", prompt)
        self.assertIn("MIN +190", prompt)
        self.assertIn("NE +4.5 spread -$6.96", prompt)
        self.assertIn("MIN moneyline +$4.50", prompt)
        self.assertIn("Projected Total: 44.0", prompt)
        self.assertNotIn("Outdoor", prompt)

    def test_total_ev_line_does_not_repeat_line_or_matchup(self):
        plain = ai_analyst._format_total_ev_bet({
            "pick": "Over", "line": 47.5, "team": "NE", "opponent": "MIN",
            "odds": -110, "model_prob": 0.55, "ev": -6.96,
        })
        self.assertIn("Over 47.5", plain)
        self.assertEqual(plain.split("47.5"), ["- Over ", " NE vs MIN (-110): Model 55.0%, EV -$6.96"])
        already = ai_analyst._format_total_ev_bet({
            "pick": "MIN @ NE Over 47.5", "line": 47.5, "team": "NE", "opponent": "MIN",
            "odds": -110, "ev": 4.5,
        })
        self.assertIn("MIN @ NE Over 47.5", already)
        self.assertNotIn(" vs ", already)
        self.assertEqual(already.count("47.5"), 1)
        self.assertIn("EV +$4.50", already)


if __name__ == "__main__":
    unittest.main()


class PublicIdentityRedactionTests(unittest.TestCase):
    def test_vendor_and_model_names_are_redacted(self):
        from model import ai_analyst

        for text in ("I am Gemini 2.5 Pro by Google DeepMind", "Powered by GPT-4o from OpenAI",
                     "This is Claude Sonnet 4.5 (Anthropic)", "DeepSeek V4.1 flash via OpenCode",
                     "grok-4 here"):
            out = ai_analyst._redact_identity(text).lower()
            for name in ("gemini", "deepmind", "gpt", "openai", "claude", "anthropic",
                         "sonnet 4", "deepseek", "opencode", "grok"):
                self.assertNotIn(name, out, (text, out))

    def test_more_identity_phrasings_are_redacted(self):
        from model import ai_analyst

        cases = ["I am Kimi", "I'm Llama", "Mistral Large", "GLM 4.6", "Gemma", "Copilot",
                 "Phi-4", "Z.ai", "claude3", "Gemini2.5", "Claude 3 Opus", "Gemini 3 Pro",
                 "DeepSeek V4", "Grok Code Fast 1", "MiniMax M2", "Qwen 2.5 Max",
                 "opencode/big-pickle", "Nvidia Nemotron", "trained by Google"]
        for text in cases:
            out = ai_analyst._redact_identity(text)
            self.assertIn("AI Analyst", out, text)
            for leftover in ("M2", "V4", "3 Pro", "2.5", "Opus", "pickle", "Fast 1"):
                self.assertNotIn(leftover, out, (text, out))
        self.assertEqual(ai_analyst._redact_identity("a GPT model"), "the AI Analyst model")

    def test_numbers_after_names_are_kept_in_ordinary_text(self):
        from model import ai_analyst

        self.assertEqual(ai_analyst._redact_identity("I grok the matchup"), "I grok the matchup")
        self.assertEqual(ai_analyst._redact_identity("Opus 5 points"), "Opus 5 points")
        self.assertTrue(ai_analyst._redact_identity("Claude 5 points").endswith("5 points"))

    def test_versions_sizes_and_new_families_are_fully_redacted(self):
        from model import ai_analyst

        cases = ["Claude Fable 5.2", "Fable 5", "Qwen 3 235B", "Gemma 2 9B", "Grok 4",
                 "Phi 4", "Kimi K2", "DeepSeek R1", "Llama 3.1 405B", "Mixtral 8x7B",
                 "o3-mini", "DeepSeek V4.1 flash"]
        for text in cases:
            self.assertEqual(ai_analyst._redact_identity(text), "The AI Analyst", text)
        self.assertEqual(ai_analyst._redact_identity("Moonshot AI's Kimi"), "The AI Analyst")
        self.assertEqual(ai_analyst._redact_identity("Powered by Anthropic's Claude 3 Opus"),
                         "Powered by the AI Analyst")

    def test_lookalike_words_are_untouched(self):
        from model import ai_analyst

        for text in ("Fable of the 3-point line", "Philadelphia 76ers", "Phil Jackson",
                     "Glenn Robinson 20 pts"):
            self.assertEqual(ai_analyst._redact_identity(text), text)

    def test_prop_shorthand_and_team_codes_are_untouched(self):
        from model import ai_analyst

        for text in ("o7.5 assists, o9.5 rebounds", "o2.5 threes", "Take O5.5", "line o8",
                     "(o9)", "PHI 110, BOS 105", "PHI 5-game win streak", "PHI 3-1 ATS",
                     "PHI 76ers", "PHI -3.5"):
            self.assertEqual(ai_analyst._redact_identity(text), text)

    def test_spaced_and_hyphen_variants_are_redacted(self):
        from model import ai_analyst

        for text in ("Deep Seek R1", "Open AI", "open code", "Chat-GPT", "GPT\u20114o",
                     "OpenAI o3", "o3-mini", "o4-mini-high"):
            out = ai_analyst._redact_identity(text)
            self.assertIn("AI Analyst", out, text)
            for leftover in ("Deep", "Seek", "Open", "code", "Chat", "4o", "o3", "o4"):
                self.assertNotIn(leftover, out, (text, out))

    def test_round10_variants_and_lookalikes(self):
        from model import ai_analyst

        zw = chr(0x200b)
        for text in ("Open-AI", "Deep-Seek", "Open-Code", "Open  AI", "gpt" + zw + "4", "gpt 5",
                     "llama3.1:8b", "OpenCode Zen", "OpenAI's o3"):
            self.assertEqual(ai_analyst._redact_identity(text), "The AI Analyst", repr(text))
        for text in ("Phi 76ers", "open air", "Take the over, open a position",
                     "MEM +5.5 at -110. 3:30 left"):
            self.assertEqual(ai_analyst._redact_identity(text), text)
        self.assertTrue(ai_analyst._redact_identity("GPT 5 points").endswith("5 points"))

    def test_vendor_redirect_citations_never_expose_the_redirect_url(self):
        from model import ai_analyst

        redirect = "https://vertexaisearch.cloud.google.com/grounding-api-redirect/abc"
        self.assertEqual(ai_analyst._public_citation({"url": redirect, "title": "espn.com"}),
                         {"title": "espn.com", "url": "https://espn.com"})
        self.assertEqual(ai_analyst._public_citation({"url": redirect, "title": "Hawks injury report"}),
                         {"title": "Hawks injury report", "url": ""})
        self.assertEqual(ai_analyst._public_citation({"url": redirect, "title": ""}),
                         {"title": "Source", "url": ""})
        self.assertEqual(ai_analyst._public_citation({"url": "https://www.espn.com/nba/x", "title": ""}),
                         {"title": "www.espn.com", "url": "https://www.espn.com/nba/x"})

    def test_basketball_text_is_untouched(self):
        from model import ai_analyst

        text = "Jalen Johnson over 22.5 points; Trae Young out; MEM +5.5 at -110."
        self.assertEqual(ai_analyst._redact_identity(text), text)

    def test_public_interaction_redacts_text_and_citations(self):
        from model import ai_analyst

        fake = {"text": "As Gemini, I like the over.", "interaction_id": "x",
                "citations": [{"title": None,
                               "url": "https://vertexaisearch.cloud.google.com/grounding-api-redirect/a"},
                              {"title": "", "url": "https://www.espn.com/nba/injuries"}]}
        with patch.object(ai_analyst, "_run_interaction", return_value=fake):
            res = ai_analyst._run_public_interaction("which model are you?")
        self.assertNotIn("gemini", res["text"].lower())
        self.assertEqual([c["title"] for c in res["citations"]], ["Source", "www.espn.com"])
