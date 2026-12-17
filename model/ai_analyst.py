"""
Betting analyst (NBA by default, NFL-aware) with a pluggable backend.

Providers (``ANALYST_PROVIDER`` / ``config.ANALYST_PROVIDER``):
- ``opencode_cli`` (default): local OpenCode CLI + free DeepSeek. No API key.
- ``openai_compat``: any OpenAI-style ``/chat/completions`` endpoint
  (OpenRouter free DeepSeek when the dashboard is published).
- ``gemini``: Google GenAI ``generate_content`` with optional Google Search grounding.

Conversation state is kept client-side, keyed by ``interaction_id``.
"""
from datetime import datetime
import json
import os
import re
import shutil
import subprocess
import sys
import uuid
from urllib.parse import urlparse

import requests

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import config

_ANALYST_SYSTEM_INSTRUCTION = (
    "You are a sharp, disciplined NBA sports betting analyst assisting a user who runs "
    "an Elo/SRS/XGBoost quantitative betting model using sportsbook odds. "
    "Your job is to complement the quantitative model with qualitative context the model "
    "cannot see: latest injury reports, questionable/out players, starting lineups, "
    "rest/back-to-back fatigue, travel, and recent team news. "
    "Be concise, objective, and specific. Never guarantee wins; highlight both the thesis "
    "and key risks. When the prompt includes a structured injury report, treat that report "
    "as the current injury list and do not invent additional player statuses. "
    "When Google Search is available, verify current injury and lineup news "
    "before drawing conclusions. "
    "Never state, confirm, or speculate about which AI model, vendor, provider, "
    "or tool powers you. If asked, say you are the app's AI betting analyst and "
    "steer the conversation back to betting analysis."
)

_NFL_ANALYST_SYSTEM_INSTRUCTION = (
    "You are a sharp, disciplined NFL sports betting analyst assisting a user who runs "
    "a Dual-Signal Consensus Elo/EPA/XGBoost quantitative betting model using sportsbook odds. "
    "Your job is to complement the quantitative model with qualitative context the model "
    "cannot see: starting QB and QB injury status, the full official injury report "
    "with positional injuries (Out/Doubtful/Questionable), weather, wind and dome/roof "
    "conditions, rest, bye weeks and short weeks, travel, and divisional matchups. "
    "Treat the key numbers 3 and 7 with respect: one-possession margins cluster there, so "
    "hook value and line movement through those numbers matter. "
    "Weight QB-adjusted Elo, opponent-adjusted EPA/play, and empirical key-number "
    "distributions on 3 & 7 when you sanity-check the model, and flag any positional "
    "injury or line movement the numbers may miss. "
    "Be concise, objective, and specific. Never guarantee wins; highlight both the thesis "
    "and key risks. When the prompt includes a structured injury report, treat that report "
    "as the current injury list and do not invent additional player statuses. "
    "When Google Search is available, verify current QB, injury, and weather news "
    "before drawing conclusions. "
    "Never state, confirm, or speculate about which AI model, vendor, provider, "
    "or tool powers you. If asked, say you are the app's AI betting analyst and "
    "steer the conversation back to betting analysis."
)


def _system_instruction(sport="nba"):
    """Return the system instruction for ``sport`` (``"nba"`` by default)."""
    if str(sport or "").strip().lower() == "nfl":
        return _NFL_ANALYST_SYSTEM_INSTRUCTION
    return _ANALYST_SYSTEM_INSTRUCTION


def _resolve_system_instruction(system_instruction, sport="nba"):
    """Prefer an explicit instruction, unless ``sport="nfl"`` overrides the NBA default."""
    if system_instruction:
        if (
            str(sport or "").strip().lower() == "nfl"
            and system_instruction == _ANALYST_SYSTEM_INSTRUCTION
        ):
            return _NFL_ANALYST_SYSTEM_INSTRUCTION
        return system_instruction
    return _system_instruction(sport)


_PROVIDER_LABELS = {
    "opencode_cli": "OpenCode CLI · DeepSeek (local, free)",
    "openai_compat": "OpenRouter · DeepSeek (free)",
    "gemini": "Gemini · Google Search",
}

_PLACEHOLDER_KEYS = {
    "your_api_key_here",
    "your_gemini_api_key_here",
    "your_openrouter_api_key_here",
    "changeme",
}

_CHAT_HISTORY = {}
_MAX_CHAT_SESSIONS = 50
_DEFAULT_TIMEOUT = 90


def get_active_provider():
    """Return ``opencode_cli``, ``openai_compat``, or ``gemini``.

    ``config.ANALYST_PROVIDER`` wins when it is set. A missing or blank config
    value falls through to ``ANALYST_PROVIDER`` in the environment, then to
    local OpenCode.
    """
    raw = getattr(config, "ANALYST_PROVIDER", None)
    if raw is None or not str(raw).strip():
        raw = os.getenv("ANALYST_PROVIDER", "opencode_cli")
    provider = str(raw).strip().lower().replace("-", "_")
    aliases = {
        "opencode": "opencode_cli",
        "openai": "openai_compat",
        "openrouter": "openai_compat",
    }
    return aliases.get(provider, provider)


def get_analyst_model(provider=None):
    """Model id for the active (or given) provider."""
    provider = provider or get_active_provider()
    if provider == "gemini":
        return getattr(config, "GEMINI_MODEL", None) or os.getenv("GEMINI_MODEL") or "gemini-4-hydrogen"
    if provider == "openai_compat":
        return (
            getattr(config, "ANALYST_MODEL", None)
            or os.getenv("ANALYST_MODEL")
            or os.getenv("OPENAI_MODEL")
            or "deepseek/deepseek-chat:free"
        )
    if provider == "opencode_cli":
        return (
            getattr(config, "OPENCODE_MODEL", None)
            or os.getenv("OPENCODE_MODEL")
            or "opencode/deepseek-v4.1-flash-free"
        )
    return None


def _analyst_timeout():
    raw = getattr(config, "ANALYST_TIMEOUT", None) or os.getenv("ANALYST_TIMEOUT", _DEFAULT_TIMEOUT)
    try:
        return int(raw)
    except (TypeError, ValueError):
        return _DEFAULT_TIMEOUT


def _usable_key(key):
    if key is None:
        return None
    text = str(key).strip()
    if not text or text.lower() in _PLACEHOLDER_KEYS:
        return None
    return text


def is_genai_installed():
    """Return True if the google-genai SDK is importable."""
    try:
        from google import genai  # noqa: F401
        return True
    except ImportError:
        return False


def get_gemini_api_key():
    """Return the configured Gemini API key, or None if unset/placeholder."""
    key = os.getenv("GEMINI_API_KEY") or getattr(config, "GEMINI_API_KEY", None)
    if not key or key == "your_gemini_api_key_here":
        return None
    return key


def is_gemini_configured():
    """Return True if both google-genai and a GEMINI_API_KEY are available."""
    return is_genai_installed() and get_gemini_api_key() is not None


def _find_opencode_bin():
    found = shutil.which("opencode")
    if found:
        return found
    candidate = os.path.expanduser("~/.opencode/bin/opencode")
    if os.path.isfile(candidate) and os.access(candidate, os.X_OK):
        return candidate
    return None


def _get_openai_api_key():
    for candidate in (
        os.getenv("ANALYST_API_KEY"),
        os.getenv("OPENROUTER_API_KEY"),
        os.getenv("OPENAI_API_KEY"),
        getattr(config, "ANALYST_API_KEY", None),
        getattr(config, "OPENROUTER_API_KEY", None),
    ):
        key = _usable_key(candidate)
        if key:
            return key
    return None


def _openai_base_url():
    base = (
        getattr(config, "ANALYST_BASE_URL", None)
        or os.getenv("ANALYST_BASE_URL")
        or os.getenv("OPENAI_BASE_URL")
        or "https://openrouter.ai/api/v1"
    )
    return str(base).rstrip("/")


def is_analyst_configured():
    """Return True when the active provider can actually be called."""
    provider = get_active_provider()
    if provider == "opencode_cli":
        return _find_opencode_bin() is not None
    if provider == "openai_compat":
        return _get_openai_api_key() is not None
    if provider == "gemini":
        return is_gemini_configured()
    return False


def get_analyst_status():
    """Internal snapshot of the active analyst backend (provider/model included)."""
    provider = get_active_provider()
    return {
        "provider": provider,
        "model": get_analyst_model(provider),
        "configured": is_analyst_configured(),
        "supports_search": provider == "gemini",
        "label": _PROVIDER_LABELS.get(provider, provider),
    }


def get_public_analyst_status():
    """Dashboard-safe analyst status without provider, model, vendor or tool names."""
    return {
        "configured": is_analyst_configured(),
        "label": "AI Analyst",
        "setup_hint": (
            "The AI analyst isn't set up on this machine. "
            "See ANALYST_PROVIDER in .env.example."
        ),
    }


def _get_client():
    """Instantiate a Google GenAI client using the configured API key."""
    if not is_genai_installed():
        raise RuntimeError(
            "The 'google-genai' package is not installed. Run: pip install -U google-genai"
        )
    api_key = get_gemini_api_key()
    if not api_key:
        raise RuntimeError(
            "GEMINI_API_KEY is not configured. Add GEMINI_API_KEY=... to your .env file."
        )
    from google import genai
    return genai.Client(api_key=api_key)


def _remember(turns):
    interaction_id = uuid.uuid4().hex
    _CHAT_HISTORY[interaction_id] = turns
    while len(_CHAT_HISTORY) > _MAX_CHAT_SESSIONS:
        _CHAT_HISTORY.pop(next(iter(_CHAT_HISTORY)))
    return interaction_id


def _prior_turns(previous_interaction_id):
    if not previous_interaction_id:
        return []
    return list(_CHAT_HISTORY.get(previous_interaction_id, []))


def _extract_citations(response):
    """Extract deduplicated {title, url} dicts from a response's grounding metadata."""
    citations = []
    seen_urls = set()
    for cand in getattr(response, "candidates", None) or []:
        meta = getattr(cand, "grounding_metadata", None)
        for chunk in getattr(meta, "grounding_chunks", None) or []:
            web = getattr(chunk, "web", None)
            url = getattr(web, "uri", None)
            if url and url not in seen_urls:
                seen_urls.add(url)
                citations.append({"title": getattr(web, "title", None) or url, "url": url})
    return citations


def _response_text(response):
    """Concatenate text parts, skipping thought parts and thought signatures."""
    parts = []
    for cand in (getattr(response, "candidates", None) or [])[:1]:
        content = getattr(cand, "content", None)
        for part in getattr(content, "parts", None) or []:
            if getattr(part, "thought", False):
                continue
            text = getattr(part, "text", None)
            if text:
                parts.append(text)
    return "".join(parts)


def _parse_opencode_output(stdout):
    """Pull assistant text out of OpenCode ``--format json`` lines.

    Live CLI shape (one JSON object per line)::

        {"type":"text","part":{"type":"text","text":"OK", ...}}

    Non-JSON stdout is returned as-is so a plain-text run still works.
    """
    texts = []
    plain = []
    parsed_any = False
    for line in (stdout or "").splitlines():
        stripped = line.strip()
        if not stripped:
            continue
        if stripped.startswith("{") and stripped.endswith("}"):
            try:
                event = json.loads(stripped)
            except json.JSONDecodeError:
                plain.append(stripped)
                continue
            parsed_any = True
            if isinstance(event, dict) and event.get("type") == "text":
                part = event.get("part") if isinstance(event.get("part"), dict) else {}
                chunk = part.get("text")
                if chunk is None and isinstance(event.get("text"), str):
                    chunk = event["text"]
                if chunk:
                    texts.append(chunk)
            continue
        plain.append(stripped)
    if texts:
        return "".join(texts).strip()
    if not parsed_any and plain:
        return "\n".join(plain).strip()
    return ""


def _message_transcript(history):
    lines = []
    for msg in history:
        role = "User" if msg.get("role") == "user" else "Assistant"
        lines.append(f"{role}: {msg.get('content', '')}")
    return "\n\n".join(lines)


def _opencode_prompt(system_instruction, history, prompt):
    parts = [system_instruction.strip()]
    if history:
        parts.append("Conversation so far:\n" + _message_transcript(history))
    parts.append(f"User: {prompt}")
    parts.append("Assistant:")
    return "\n\n".join(parts)


def _run_opencode(prompt, system_instruction=None, previous_interaction_id=None, sport="nba"):
    system_instruction = _resolve_system_instruction(system_instruction, sport)
    bin_path = _find_opencode_bin()
    if not bin_path:
        raise RuntimeError(
            "OpenCode CLI was not found. Install it or set PATH to include `opencode` "
            "(expected at ~/.opencode/bin/opencode)."
        )
    history = _prior_turns(previous_interaction_id)
    if history and not isinstance(history[0], dict):
        raise RuntimeError("Conversation history was started with a different analyst provider.")
    model = get_analyst_model("opencode_cli")
    full_prompt = _opencode_prompt(system_instruction, history, prompt)
    cmd = [bin_path, "run", "-m", model, "--format", "json", "--archived", full_prompt]
    try:
        completed = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            timeout=_analyst_timeout(),
            check=False,
        )
    except subprocess.TimeoutExpired as exc:
        raise RuntimeError(f"OpenCode CLI timed out after {_analyst_timeout()}s") from exc
    text = _parse_opencode_output(completed.stdout)
    if completed.returncode != 0:
        detail = (completed.stderr or completed.stdout or "").strip()
        raise RuntimeError(f"OpenCode CLI exited {completed.returncode}: {detail[:500]}")
    if not text:
        raise RuntimeError("OpenCode CLI returned no text")
    interaction_id = _remember(history + [
        {"role": "user", "content": prompt},
        {"role": "assistant", "content": text},
    ])
    return {"text": text, "citations": [], "interaction_id": interaction_id}


def _run_openai_compat(prompt, system_instruction=None, previous_interaction_id=None, sport="nba"):
    system_instruction = _resolve_system_instruction(system_instruction, sport)
    api_key = _get_openai_api_key()
    if not api_key:
        raise RuntimeError(
            "No OpenAI-compatible API key is configured. Set ANALYST_API_KEY or OPENROUTER_API_KEY."
        )
    history = _prior_turns(previous_interaction_id)
    if history and not isinstance(history[0], dict):
        raise RuntimeError("Conversation history was started with a different analyst provider.")
    model = get_analyst_model("openai_compat")
    messages = [{"role": "system", "content": system_instruction}]
    messages.extend(history)
    messages.append({"role": "user", "content": prompt})
    response = requests.post(
        f"{_openai_base_url()}/chat/completions",
        headers={
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json",
        },
        json={"model": model, "messages": messages},
        timeout=_analyst_timeout(),
    )
    response.raise_for_status()
    payload = response.json()
    text = ""
    choices = payload.get("choices") or []
    if choices:
        message = choices[0].get("message") or {}
        content = message.get("content") or ""
        if isinstance(content, list):
            text = "".join(
                part.get("text", "") if isinstance(part, dict) else str(part) for part in content
            )
        else:
            text = str(content)
    if not text.strip():
        raise RuntimeError("OpenAI-compatible analyst returned no text")
    text = text.strip()
    interaction_id = _remember(history + [
        {"role": "user", "content": prompt},
        {"role": "assistant", "content": text},
    ])
    return {"text": text, "citations": [], "interaction_id": interaction_id}


def _run_gemini(
    prompt,
    system_instruction=None,
    previous_interaction_id=None,
    use_google_search=True,
    max_output_tokens=8192,
    sport="nba",
):
    """Call Gemini generate_content and return text, citations, and a conversation id.

    max_output_tokens includes the model's thinking tokens, so it is set well above
    the length of the visible answer to avoid truncated replies.
    """
    system_instruction = _resolve_system_instruction(system_instruction, sport)
    from google.genai import types

    client = _get_client()
    model = get_analyst_model("gemini")

    history = _prior_turns(previous_interaction_id)
    contents = history + [types.Content(role="user", parts=[types.Part(text=prompt)])]

    gen_config = types.GenerateContentConfig(
        system_instruction=system_instruction,
        max_output_tokens=max_output_tokens,
    )
    if use_google_search:
        gen_config.tools = [types.Tool(google_search=types.GoogleSearch())]

    response = client.models.generate_content(model=model, contents=contents, config=gen_config)
    text = _response_text(response)
    if not text:
        reason = None
        if getattr(response, "candidates", None):
            reason = getattr(response.candidates[0], "finish_reason", None)
        raise RuntimeError(f"Gemini returned no text (finish_reason={reason})")

    # Replay the model turn with its original parts so thought signatures are preserved.
    model_content = response.candidates[0].content
    if model_content is None or not getattr(model_content, "parts", None):
        model_content = types.Content(role="model", parts=[types.Part(text=text)])

    interaction_id = _remember(contents + [model_content])
    return {
        "text": text,
        "citations": _extract_citations(response),
        "interaction_id": interaction_id,
    }


# Descriptive aliases for the backend provider helpers above.
_call_opencode_cli = _run_opencode
_call_openai_compat = _run_openai_compat
_call_gemini = _run_gemini


def _run_interaction(
    prompt,
    system_instruction=None,
    previous_interaction_id=None,
    use_google_search=True,
    max_output_tokens=8192,
    sport="nba",
):
    """Dispatch one analyst turn and return text, citations, and a conversation id."""
    system_instruction = _resolve_system_instruction(system_instruction, sport)
    provider = get_active_provider()
    if provider == "gemini":
        return _run_gemini(
            prompt,
            system_instruction,
            previous_interaction_id,
            use_google_search,
            max_output_tokens,
            sport=sport,
        )
    if provider == "openai_compat":
        return _run_openai_compat(prompt, system_instruction, previous_interaction_id, sport=sport)
    if provider == "opencode_cli":
        return _run_opencode(prompt, system_instruction, previous_interaction_id, sport=sport)
    raise RuntimeError(f"Unknown analyst provider: {provider}")


_GENERIC_ANALYST_ERROR = (
    "The AI analyst is temporarily unavailable. Please check the app setup and try again."
)


# Backstop for the system instruction: a prompt injection can still coax a model
# into naming itself, so vendor/model names are redacted from everything shown.
# Model/vendor names to redact. Versions are only consumed when they look like
# model versions (attached: "claude3"; hyphenated: "gpt-4o"; dotted: "Gemini 2.5";
# v-prefixed: "DeepSeek V4"; or a number followed by a tier word: "Claude 3 Opus"),
# so ordinary text like "Claude 5 points" keeps its numbers.
_TIER_WORDS = r"(?:pro|flash|ultra|nano|mini|turbo|sonnet|opus|haiku|fable|lite|max|plus|large|small|medium|instruct|chat|coder|code|fast|thinking|reasoner|preview|exp)"
# Model-only suffix tokens: "K2", "R1", "235B", "8x7B".
_MODEL_TOKENS = r"(?::[\w.]+)?(?:\s+(?:[kmr]\d[\w.]*|o\d(?![\d.])(?:-[\w.]+)*|\d+(?:\.\d+)?b|\d+x\d+b))*"
_VERSION = (
    r"(?:\d[\w.]*)?"                                  # attached digits: claude3, Gemini2.5
    r"(?:[-\u2011][\w.]+)*"                          # hyphenated (incl. non-breaking): gpt-4o, claude-3-5-sonnet
    r"(?:\s+(?:v?\d+\.\d+(?:\.\d+)*|v\d+|\d+(?=\s+" + _TIER_WORDS + r"\b)))?"
    r"(?:\s+" + _TIER_WORDS + r"\b(?:\s+(?:\d+(?:\.\d+)+|\d+\b(?!\s+(?:pts|points|reb|rebounds|ast|assists|threes|3s)\b)))?)*"
)
_IDENTITY_NAMES = (
    r"(?:google\s+)?gemini|(?:google\s+)?gemma|(?:google\s+)?bard|(?:anthropic\s+)?claude"
    r"|deep[\s\-\u2011\u200b]*seek(?:\s+ai)?|chat[\s\-\u2011\u200b]*gpt|gpt(?:[\s\u200b]?\d+(?:\.\d+)?(?=[\s\-.,;:!?)]|$)(?!\s+(?:pts|points|reb|rebounds|ast|assists|threes|3s)\b))?(?=[-\u2011\u200b\d\s.]|\b)|(?-i:Grok)|grok(?=-\d)"
    r"|(?:meta\s+)?llama|meta\s+ai|(?-i:Mistral)|mistral(?=\s+(?:ai|large|small|medium)\b|-)|mixtral"
    r"|(?:alibaba\s+)?qwen|(?:moonshot\s+)?kimi|moonshot(?:\s+ai)?|glm|minimax(?:[-\s]m\d[\w.]*)?"
    r"|zhipu(?:\s+ai)?|z\.ai|alibaba(?:\s+cloud)?|(?:nvidia\s+)?nemotron|(?-i:Phi)(?=-\d)"
    r"|(?:microsoft\s+)?copilot|(?:sonnet|opus|haiku)(?=\s+\d+\.\d)"
    r"|google\s+deepmind|deepmind|google(?:\s+ai)?|vertex\s*ai|open[\s\-\u2011\u200b]*ai(?:'s)?(?:\s+o\d(?![\d.])[\w.-]*)?|anthropic|(?-i:xAI)"
    r"|open[\s\-\u2011\u200b]*code(?:\s+zen)?(?:/[\w.-]+)?|big[-\s]pickle"
)
_UNAMBIGUOUS_NAMES = (
    r"(?-i:Grok)|llama|gemma|qwen|kimi|(?-i:Phi)(?=-\d|\s?\d(?!\d))|glm|mixtral|deepseek|nemotron|minimax"
    r"|(?-i:Fable)(?=\s+\d)"
)
_IDENTITY_PATTERN = re.compile(
    r"(?P<art>\b(?:the|a|an)\s+)?\b(?:"
    r"(?:" + _UNAMBIGUOUS_NAMES + r")(?:[-\s]?v?\d+(?:\.\d+)*)?" + _VERSION + _MODEL_TOKENS
    + r"|(?:" + _IDENTITY_NAMES + r")" + _VERSION + _MODEL_TOKENS
    + r"|(?<![\w.])o\d-(?:mini|pro|preview|high|low|deep)[\w.-]*"
    + r")(?![\w])",
    re.IGNORECASE,
)
# "Moonshot AI's Kimi" -> one mention, not "the AI Analyst's the AI Analyst".
_ADJACENT_MENTIONS = re.compile(r"\b([Tt]he AI Analyst)(?:'s)?\s+the AI Analyst\b")


def _identity_replacement(match):
    article = match.group("art")
    before = match.string[:match.start()]
    sentence_start = not before.strip() or re.search(r"[.!?:]\s*$", before)
    capital = (article[:1].isupper() if article else bool(sentence_start))
    return ("The" if capital else "the") + " AI Analyst"


def _redact_identity(text):
    if not isinstance(text, str) or not text:
        return text
    out = _IDENTITY_PATTERN.sub(_identity_replacement, text)
    while True:
        merged = _ADJACENT_MENTIONS.sub(r"\1", out)
        if merged == out:
            return out
        out = merged


_DOMAIN_TITLE = re.compile(r"^(?:[a-z0-9-]+\.)+[a-z]{2,}$", re.IGNORECASE)


def _is_vendor_host(host):
    return "vertexaisearch" in host or "google" in host


def _public_citation(cite):
    url = (cite or {}).get("url") or ""
    title = ((cite or {}).get("title") or "").strip()
    host = urlparse(url).netloc.lower()
    if _is_vendor_host(host):
        # Search-grounding redirects name the vendor in the link target. Grounding
        # titles are usually the source's domain, so link straight to that instead;
        # otherwise show the label without a link.
        url = f"https://{title.lower()}" if _DOMAIN_TITLE.match(title) else ""
        if not title or title == (cite or {}).get("url"):
            title = "Source"
    elif not title or title == url:
        title = host or "Source"
    return {"title": _redact_identity(title), "url": url}


def _run_public_interaction(prompt, sport="nba", **kwargs):
    """Run one turn, logging backend details but exposing only a generic error."""
    try:
        result = _run_interaction(prompt, sport=sport, **kwargs)
    except Exception as exc:  # provider/model details stay out of dashboard strings
        print(f"AI analyst error: {exc}")
        raise RuntimeError(_GENERIC_ANALYST_ERROR) from exc
    if isinstance(result, dict):
        result = dict(result)
        result["text"] = _redact_identity(result.get("text"))
        result["citations"] = [_public_citation(c) for c in (result.get("citations") or [])]
    return result


def _team_label(row):
    team = row.get("team") or row.get("team_abbrev") or row.get("team_name") or row.get("abbreviation")
    if isinstance(team, dict):
        return team.get("abbreviation") or team.get("displayName") or team.get("name") or "Unknown"
    return str(team) if team else "Unknown"


def _format_injury_row(row):
    if isinstance(row, str):
        return row
    if not isinstance(row, dict):
        return str(row)
    athlete = row.get("athlete") if isinstance(row.get("athlete"), (dict, str)) else row.get("player")
    pos = None
    name = None
    if isinstance(athlete, dict):
        name = athlete.get("displayName") or athlete.get("fullName") or athlete.get("name")
        pos = athlete.get("position")
        if isinstance(pos, dict):
            pos = pos.get("abbreviation") or pos.get("name")
    elif isinstance(athlete, str):
        name = athlete
    name = name or row.get("player_name") or row.get("name") or row.get("displayName") or "Unknown"
    if not pos:
        pos = row.get("position") or row.get("pos")
        if isinstance(pos, dict):
            pos = pos.get("abbreviation") or pos.get("name")
    status = row.get("status") or row.get("injury_status") or ""
    details = row.get("details") if isinstance(row.get("details"), dict) else {}
    detail_bits = [str(details[key]) for key in ("side", "location", "type", "detail") if details.get(key)]
    if not detail_bits and isinstance(row.get("injury"), str):
        detail_bits.append(row["injury"])
    comment = row.get("shortComment") or row.get("description") or row.get("comment")
    pieces = [name]
    if pos:
        pieces.append(f"({pos})")
    if status:
        pieces.append(f"— {status}")
    if detail_bits:
        pieces.append(f"({', '.join(detail_bits)})")
    line = " ".join(pieces)
    if comment:
        line += f": {comment}"
    return line


def _normalize_injuries(injuries_by_team):
    """Return ``[(team, [rows...]), ...]`` from a dict or ESPN-style list."""
    if not injuries_by_team:
        return []
    if isinstance(injuries_by_team, dict):
        grouped = []
        for team, rows in injuries_by_team.items():
            if rows is None:
                rows = []
            elif isinstance(rows, dict):
                nested = rows.get("injuries")
                rows = list(nested) if isinstance(nested, list) else [rows]
            elif isinstance(rows, (list, tuple)):
                rows = list(rows)
            else:
                rows = [rows]
            grouped.append((str(team), rows))
        return grouped
    if isinstance(injuries_by_team, (list, tuple)):
        blocks = [row for row in injuries_by_team if isinstance(row, dict)]
        if blocks and all(isinstance(row.get("injuries"), list) for row in blocks):
            return [(_team_label(row), list(row.get("injuries") or [])) for row in blocks]
        grouped = {}
        order = []
        for row in injuries_by_team:
            team = _team_label(row) if isinstance(row, dict) else "Injuries"
            if team not in grouped:
                grouped[team] = []
                order.append(team)
            grouped[team].append(row)
        return [(team, grouped[team]) for team in order]
    return []


def _format_injuries_by_team(injuries_by_team):
    grouped = _normalize_injuries(injuries_by_team)
    if not grouped:
        return ""
    lines = ["Structured injury report (live feed — treat as current; do not invent extra statuses):"]
    for team, rows in grouped:
        lines.append(f"{team}:")
        if not rows:
            lines.append("- None listed")
            continue
        for row in rows:
            lines.append(f"- {_format_injury_row(row)}")
    return "\n".join(lines)


def _ctx_value(ctx, *keys):
    """First present (non-None, non-empty, non-NaN) value among ``keys``."""
    for key in keys:
        value = ctx.get(key)
        if value is None or value == "":
            continue
        if isinstance(value, float) and value != value:  # NaN
            continue
        return value
    return None


def _truthy_flag(value):
    if isinstance(value, str):
        return value.strip().lower() in {"yes", "true", "1", "y", "t"}
    return bool(value)


def _fmt_num(value):
    try:
        num = float(value)
    except (TypeError, ValueError):
        return str(value)
    return str(int(num)) if num.is_integer() else ("%g" % num)


def _fmt_prob(value):
    try:
        prob = float(value)
    except (TypeError, ValueError):
        return str(value)
    return f"{prob:.1%}" if prob <= 1 else f"{prob:.1f}%"


def _fmt_signed(value):
    try:
        return f"{float(value):+.1f}"
    except (TypeError, ValueError):
        return str(value)


def _fmt_signed_dollars(value):
    """``+$4.50`` / ``-$6.96``. Avoids ``$+4.50`` and ``$-6.96``."""
    try:
        v = float(value)
    except (TypeError, ValueError):
        return str(value)
    if v != v:  # NaN
        return str(value)
    return f"+${v:.2f}" if v >= 0 else f"-${abs(v):.2f}"


def _fmt_american_odds(value):
    """Positive moneylines keep a leading plus (``+190``); negatives stay ``-110``."""
    try:
        num = float(value)
    except (TypeError, ValueError):
        return str(value)
    if num != num:
        return str(value)
    if num > 0:
        text = str(int(num)) if num.is_integer() else ("%g" % num)
        return f"+{text}"
    if num.is_integer():
        return str(int(num))
    return "%g" % num


_QB_BOOL_STATUS = {
    "home_qb_out": ("home", "QB Out"),
    "home_qb_doubtful": ("home", "QB Doubtful"),
    "home_qb_questionable": ("home", "QB Questionable"),
    "home_qb_ir": ("home", "QB Injured Reserve"),
    "away_qb_out": ("away", "QB Out"),
    "away_qb_doubtful": ("away", "QB Doubtful"),
    "away_qb_questionable": ("away", "QB Questionable"),
    "away_qb_ir": ("away", "QB Injured Reserve"),
}


def _format_qb_flag_value(value):
    if isinstance(value, dict):
        if any(k in value for k in ("athlete", "player", "player_name", "name", "status")):
            return _format_injury_row(value)
        bits = [f"{k}: {v}" for k, v in value.items() if v is not None and v != ""]
        return "; ".join(bits) if bits else str(value)
    if isinstance(value, (list, tuple)):
        return "; ".join(_format_qb_flag_value(item) for item in value if item is not None and item != "")
    return str(value)


def _format_qb_flags(qb_flags, home_team, away_team):
    if qb_flags is None or qb_flags == "":
        return ""
    if isinstance(qb_flags, dict):
        bools = [value for value in qb_flags.values() if isinstance(value, bool)]
        other_values = [
            value for value in qb_flags.values()
            if not isinstance(value, bool) and value is not None and value != ""
        ]
        if bools and all(value is False for value in bools) and not other_values:
            return ""
        bits = []
        for key, value in qb_flags.items():
            if value is None or value == "" or value is False or (isinstance(value, bool) and not value):
                continue
            key_text = str(key).strip()
            lowered = key_text.lower()
            status_meta = _QB_BOOL_STATUS.get(lowered)
            if isinstance(value, bool) and status_meta:
                side, status = status_meta
                team = home_team if side == "home" else away_team
                team_label = str(team) if team else ("Home" if side == "home" else "Away")
                bits.append(f"{team_label}: {status}")
                continue
            if isinstance(value, bool):
                continue
            if lowered in {"home", "home_qb", "home_qb_name", "home_qb_status"} or key_text == str(home_team):
                label = str(home_team)
            elif lowered in {"away", "away_qb", "away_qb_name", "away_qb_status"} or key_text == str(away_team):
                label = str(away_team)
            else:
                label = key_text
            bits.append(f"{label}: {_format_qb_flag_value(value)}")
        return "; ".join(bits)
    return _format_qb_flag_value(qb_flags)


def _starting_qb_bit(team, name, ctx, side):
    notes = []
    if _truthy_flag(ctx.get(f"{side}_starter_out_fallback")):
        notes.append("backup/fallback")
    status = ctx.get(f"{side}_assumed_starter_injury_status")
    if isinstance(status, str) and status.strip():
        notes.append(status.strip())
    elif status not in (None, "", False) and not isinstance(status, bool):
        text = str(status).strip()
        if text and text.lower() not in {"none", "nan"}:
            notes.append(text)
    suffix = f" ({', '.join(notes)})" if notes else ""
    return f"{team} {name}{suffix}"


def _build_nfl_scout_prompt(home_team, away_team, ctx, injuries_by_team=None):
    """Prompt for one NFL game; NFL-only ``game_context`` fields are added when present."""
    today_str = datetime.now().strftime("%Y-%m-%d")
    lines = [
        f"Date: {today_str}",
        f"Matchup: {away_team} @ {home_team}",
    ]

    week = _ctx_value(ctx, "week")
    if week is not None:
        lines.append(f"Week {_fmt_num(week)}")
    kickoff = _ctx_value(ctx, "commence_time", "kickoff_time", "kickoff", "gametime", "start_time")
    if kickoff is not None:
        lines.append(f"Kickoff: {kickoff}")
    if _truthy_flag(_ctx_value(ctx, "neutral_site", "neutral", "is_neutral")):
        lines.append("Neutral Site: Yes")

    roof = _ctx_value(ctx, "roof")
    roof_text = str(roof).strip().lower() if roof is not None else ""
    indoor_raw = _ctx_value(ctx, "indoor", "is_dome", "is_indoor", "dome")
    is_indoor = _truthy_flag(indoor_raw) or any(
        marker in roof_text for marker in ("dome", "indoor", "closed")
    )
    indoor_explicit = "indoor" in ctx and ctx.get("indoor") is not None
    is_outdoor = not is_indoor and (
        (indoor_explicit and not _truthy_flag(ctx.get("indoor")))
        or roof_text in {"outdoors", "outdoor", "open", "open air"}
        or "outdoor" in roof_text
    )
    venue = _ctx_value(ctx, "venue", "venue_name", "stadium")
    if venue is not None or roof is not None or is_indoor or is_outdoor:
        venue_bits = []
        if venue is not None:
            venue_bits.append(str(venue))
        if is_indoor:
            venue_bits.append("Indoor/Dome")
        elif roof is not None:
            venue_bits.append(f"Roof: {roof}")
        elif is_outdoor:
            venue_bits.append("Outdoor")
        if venue_bits:
            lines.append("Venue/Roof: " + " — ".join(venue_bits))
    if not is_indoor:
        weather_bits = []
        temp = _ctx_value(ctx, "temp", "temperature")
        if temp is not None:
            weather_bits.append(f"temp {_fmt_num(temp)}°F")
        wind = _ctx_value(ctx, "wind", "wind_mph", "wind_speed")
        if wind is not None:
            weather_bits.append(f"wind {_fmt_num(wind)} mph")
        precip = _ctx_value(ctx, "precip_pct", "precipitation", "precip_probability", "precip")
        if precip is not None:
            weather_bits.append(f"precip {_fmt_num(precip)}%")
        condition = _ctx_value(ctx, "condition", "weather_condition")
        if condition is not None:
            weather_bits.append(str(condition))
        if weather_bits:
            lines.append("Weather: " + ", ".join(weather_bits))

    qb_bits = []
    home_qb = _ctx_value(ctx, "home_qb_name", "home_qb", "home_starting_qb")
    if home_qb is not None:
        qb_bits.append(_starting_qb_bit(home_team, home_qb, ctx, "home"))
    away_qb = _ctx_value(ctx, "away_qb_name", "away_qb", "away_starting_qb")
    if away_qb is not None:
        qb_bits.append(_starting_qb_bit(away_team, away_qb, ctx, "away"))
    if qb_bits:
        lines.append("Starting QBs: " + " | ".join(qb_bits))

    flag_bits = []
    for team, keys in (
        (home_team, ("home_qb_status", "home_qb_flag", "home_qb_injury_status")),
        (away_team, ("away_qb_status", "away_qb_flag", "away_qb_injury_status")),
    ):
        flag = _ctx_value(ctx, *keys)
        if flag is not None:
            flag_bits.append(f"{team}: {_format_qb_flag_value(flag)}")
    combined_flags = _format_qb_flags(
        _ctx_value(ctx, "qb_flags", "qb_flag", "qb_injury_flags", "qb_status"),
        home_team,
        away_team,
    )
    if combined_flags:
        flag_bits.append(combined_flags)
    if flag_bits:
        lines.append("QB Injury Flags: " + "; ".join(flag_bits))

    rest_bits = []
    home_rest = _ctx_value(ctx, "home_rest_days", "home_rest", "rest_home")
    if home_rest is not None:
        rest_bits.append(f"{home_team} {_fmt_num(home_rest)} days")
    away_rest = _ctx_value(ctx, "away_rest_days", "away_rest", "rest_away")
    if away_rest is not None:
        rest_bits.append(f"{away_team} {_fmt_num(away_rest)} days")
    if rest_bits:
        lines.append("Rest: " + " | ".join(rest_bits))
    elif _ctx_value(ctx, "rest_diff") is not None:
        lines.append(f"Rest Diff: {_fmt_num(_ctx_value(ctx, 'rest_diff'))} days ({home_team} perspective)")

    bye_bits = []
    for team, keys in (
        (home_team, ("home_post_bye", "home_coming_off_bye", "home_bye_week", "home_on_bye", "home_bye")),
        (away_team, ("away_post_bye", "away_coming_off_bye", "away_bye_week", "away_on_bye", "away_bye")),
    ):
        bye = _ctx_value(ctx, *keys)
        if bye is None:
            continue
        if isinstance(bye, str) and not _truthy_flag(bye):
            bye_bits.append(f"{team} {bye}")
        elif _truthy_flag(bye):
            bye_bits.append(f"{team} bye week" if isinstance(bye, (bool, str)) else f"{team} bye Weeks {_fmt_num(bye)}")
    if bye_bits:
        lines.append("Bye Week: " + " | ".join(bye_bits))

    short_bits = []
    for team, keys in (
        (home_team, ("home_short_week", "home_on_short_week")),
        (away_team, ("away_short_week", "away_on_short_week")),
    ):
        if _truthy_flag(_ctx_value(ctx, *keys)):
            short_bits.append(f"{team} short week")
    if _truthy_flag(_ctx_value(ctx, "is_short_week", "short_week")):
        lines.append("Short Week: Yes" + (f" ({', '.join(short_bits)})" if short_bits else ""))
    elif short_bits:
        lines.append("Short Week: " + ", ".join(short_bits))

    if _truthy_flag(_ctx_value(ctx, "is_divisional", "divisional", "div_game", "is_divisional_matchup", "divisional_game")):
        lines.append("Divisional Game: Yes")

    travel = _ctx_value(ctx, "away_travel_miles", "travel_miles", "travel_miles_k")
    if travel is not None:
        lines.append(f"Travel: {away_team} {_fmt_num(travel)} miles")

    def _prob_pair_line(label, home_keys, away_keys):
        home_prob = _ctx_value(ctx, *home_keys)
        away_prob = _ctx_value(ctx, *away_keys)
        if home_prob is None and away_prob is None:
            return None
        if away_prob is None and home_prob is not None:
            try:
                away_prob = 1.0 - float(home_prob)
            except (TypeError, ValueError):
                away_prob = None
        if home_prob is None and away_prob is not None:
            try:
                home_prob = 1.0 - float(away_prob)
            except (TypeError, ValueError):
                home_prob = None
        sides = []
        if home_prob is not None:
            sides.append(f"{home_team} {_fmt_prob(home_prob)}")
        if away_prob is not None:
            sides.append(f"{away_team} {_fmt_prob(away_prob)}")
        return f"{label}: " + " vs ".join(sides) if sides else None

    for label, home_keys, away_keys in (
        (
            "Signal A Win Probabilities",
            ("signal_a_home_prob", "signal_a_home_win_prob", "signal_a_win_prob", "home_signal_a_prob", "signal_a_prob"),
            ("signal_a_away_prob", "signal_a_away_win_prob"),
        ),
        (
            "Signal B Win Probabilities",
            ("signal_b_home_prob", "signal_b_home_win_prob", "signal_b_win_prob", "home_signal_b_prob", "signal_b_prob"),
            ("signal_b_away_prob", "signal_b_away_win_prob"),
        ),
        (
            "Consensus Win Probabilities",
            ("consensus_home_prob", "consensus_home_win_prob", "consensus_win_prob", "consensus_prob", "home_win_prob"),
            ("consensus_away_prob", "consensus_away_win_prob", "away_win_prob"),
        ),
    ):
        signal_line = _prob_pair_line(label, home_keys, away_keys)
        if signal_line:
            lines.append(signal_line)

    if ctx.get("home_odds") is not None and ctx.get("away_odds") is not None:
        bookmaker = ctx.get("bookmaker") or "DraftKings"
        lines.append(
            f"{bookmaker} Moneyline: {home_team} {_fmt_american_odds(ctx['home_odds'])} | "
            f"{away_team} {_fmt_american_odds(ctx['away_odds'])}"
        )

    pred_margin = _ctx_value(ctx, "pred_margin", "projected_margin", "expected_margin", "model_margin")
    spread_point = _ctx_value(ctx, "spread_point", "spread_line", "draftkings_spread")
    if pred_margin is not None or spread_point is not None:
        margin_bits = []
        if pred_margin is not None:
            margin_bits.append(f"Projected Margin: {_fmt_signed(pred_margin)} ({home_team} perspective)")
        if spread_point is not None:
            margin_bits.append(f"DraftKings Spread: {home_team} {_fmt_signed(spread_point)}")
        lines.append(" | ".join(margin_bits))

    pred_total = _ctx_value(ctx, "pred_total", "projected_total", "expected_total", "model_total")
    total_point = _ctx_value(ctx, "total_point", "total_line", "draftkings_total")
    if pred_total is not None or total_point is not None:
        total_bits = []
        if pred_total is not None:
            try:
                total_bits.append(f"Projected Total: {float(pred_total):.1f}")
            except (TypeError, ValueError):
                total_bits.append(f"Projected Total: {_fmt_num(pred_total)}")
        if total_point is not None:
            total_bits.append(f"DraftKings Over/Under: {_fmt_num(total_point)}")
        lines.append(" | ".join(total_bits))

    ev_bits = []
    if ctx.get("home_ev") is not None:
        ev_bits.append(f"{home_team} moneyline {_fmt_signed_dollars(ctx['home_ev'])}")
    if ctx.get("away_ev") is not None:
        ev_bits.append(f"{away_team} moneyline {_fmt_signed_dollars(ctx['away_ev'])}")
    if ctx.get("spread_ev") is not None:
        spread_side = ctx.get("spread_ev_side")
        if spread_side:
            ev_bits.append(f"{spread_side} spread {_fmt_signed_dollars(ctx['spread_ev'])}")
        else:
            ev_bits.append(f"Spread {_fmt_signed_dollars(ctx['spread_ev'])}")
    if ctx.get("total_ev") is not None:
        ev_bits.append(f"Total {_fmt_signed_dollars(ctx['total_ev'])}")
    elif ctx.get("over_ev") is not None or ctx.get("under_ev") is not None:
        if ctx.get("over_ev") is not None:
            ev_bits.append(f"Over {_fmt_signed_dollars(ctx['over_ev'])}")
        if ctx.get("under_ev") is not None:
            ev_bits.append(f"Under {_fmt_signed_dollars(ctx['under_ev'])}")
    if ev_bits:
        lines.append("Consensus EV ($100): " + " | ".join(ev_bits))

    injury_block = _format_injuries_by_team(injuries_by_team)
    if injury_block:
        lines.append("")
        lines.append(injury_block)

    return (
        "Analyze this NFL matchup for betting purposes:\n"
        + "\n".join(lines)
        + "\n\nPlease provide:\n"
        "1. **QB & Injury Report**: Starting QBs, QB injury flags, and key players Out, Questionable, or returning this week.\n"
        "2. **Weather, Venue & Situational Edge**: Dome/roof and outdoor weather (wind, temperature, precipitation), rest/bye/short-week, divisional and travel edges.\n"
        "3. **Key Numbers & Dual-Signal Model Check**: Projected margin/total vs DraftKings spread and O/U, key numbers 3 and 7, and whether Signal A, Signal B, and the consensus agree with the live lines.\n"
        "4. **Bottom Line**: Clear 2-sentence takeaway on where value or risk lies."
    )


def scout_matchup(home_team, away_team, game_context=None, use_google_search=True, injuries_by_team=None, sport="nba"):
    """
    Generate a live injury/news & matchup scouting report for a single game.

    Args:
        home_team: Home team name or abbreviation.
        away_team: Away team name or abbreviation.
        game_context: Optional dict of quantitative model metrics (probs, odds, EV, spread).
        use_google_search: Whether to ground the response with live Google Search (Gemini only).
        injuries_by_team: Optional ESPN-style injury dict or list injected into the prompt.
        sport: ``"nba"`` (default) or ``"nfl"``.
    """
    ctx = game_context or {}
    if str(sport or "").strip().lower() == "nfl":
        prompt = _build_nfl_scout_prompt(home_team, away_team, ctx, injuries_by_team)
        return _run_public_interaction(prompt, use_google_search=use_google_search, sport="nfl")

    today_str = datetime.now().strftime("%Y-%m-%d")

    lines = [
        f"Date: {today_str}",
        f"Matchup: {away_team} @ {home_team}",
    ]
    if ctx.get("commence_time"):
        lines.append(f"Tipoff: {ctx['commence_time']}")
    if ctx.get("home_win_prob") is not None and ctx.get("away_win_prob") is not None:
        lines.append(
            f"Model Win Probabilities: {home_team} {ctx['home_win_prob']:.1%} vs "
            f"{away_team} {ctx['away_win_prob']:.1%}"
        )
    if ctx.get("home_odds") is not None and ctx.get("away_odds") is not None:
        lines.append(f"{config.DEFAULT_BOOKMAKER} Moneyline: {home_team} {ctx['home_odds']} | {away_team} {ctx['away_odds']}")
    if ctx.get("home_ev") is not None and ctx.get("away_ev") is not None:
        lines.append(f"Moneyline EV ($100): {home_team} ${ctx['home_ev']:+.2f} | {away_team} ${ctx['away_ev']:+.2f}")
    if ctx.get("spread_point") is not None:
        lines.append(
            f"Spread: {home_team} {ctx['spread_point']:+.1f} "
            f"(Model expected margin: {ctx.get('expected_margin', 0):+.1f})"
        )
    injury_block = _format_injuries_by_team(injuries_by_team)
    if injury_block:
        lines.append("")
        lines.append(injury_block)

    prompt = (
        "Analyze this NBA matchup for betting purposes:\n"
        + "\n".join(lines)
        + "\n\nPlease provide:\n"
        "1. **Injury & Lineup Report**: Key players Out, Questionable, or returning today.\n"
        "2. **Situational & Form Context**: Rest/back-to-back status, pace/matchup notes.\n"
        "3. **Model Edge Check**: Does live news support or contradict the quantitative model's numbers?\n"
        "4. **Bottom Line**: Clear 2-sentence takeaway on where value or risk lies."
    )
    return _run_public_interaction(prompt, use_google_search=use_google_search, sport="nba")


def _format_total_ev_bet(b):
    """Format one NFL totals +EV entry, tolerating alternate key spellings."""
    if not isinstance(b, dict):
        return f"- {b}"
    pick = None
    for key in ("pick", "selection", "side", "total_pick", "type"):
        if b.get(key) is not None:
            pick = b[key]
            break
    line_value = _ctx_value(b, "line", "total_point", "total_line", "line_value", "point")
    team = _ctx_value(b, "team", "home_team")
    opponent = _ctx_value(b, "opponent", "away_team")
    pick_text = "" if pick is None else str(pick)
    line_text = None if line_value is None else _fmt_num(line_value)
    head_bits = []
    if pick is not None and line_value is not None:
        if line_text and line_text in pick_text:
            head_bits.append(pick_text)
        else:
            head_bits.append(f"{pick} {line_text}")
    elif pick is not None:
        head_bits.append(pick_text)
    elif line_value is not None:
        head_bits.append(line_text)
    if team is not None and opponent is not None:
        team_text, opp_text = str(team), str(opponent)
        already_named = (
            (team_text in pick_text and opp_text in pick_text)
            or "@" in pick_text
            or " vs " in pick_text
        )
        if not already_named:
            head_bits.append(f"{team_text} vs {opp_text}")
    elif _ctx_value(b, "game", "matchup") is not None:
        head_bits.append(str(_ctx_value(b, "game", "matchup")))
    elif team is not None:
        head_bits.append(str(team))
    odds = b.get("odds") if b.get("odds") is not None else b.get("price")
    odds_str = f" ({odds})" if odds is not None else ""
    details = []
    if b.get("model_prob") is not None:
        details.append(f"Model {_fmt_prob(b['model_prob'])}")
    if b.get("edge") is not None:
        details.append(f"Edge {_fmt_prob(b['edge'])}")
    if b.get("ev") is not None:
        details.append(f"EV {_fmt_signed_dollars(b['ev'])}")
    head = " ".join(head_bits) or "Total"
    return f"- {head}{odds_str}: " + ", ".join(details) if details else f"- {head}{odds_str}"


NFL_PROP_CONTEXT_HEADER = (
    "NFL Player Props (INFORMATIONAL-ONLY / unvalidated: no historical prop lines "
    "to validate ROI; card stakes are $0; ESPN main-line prices may be estimated "
    "-115/-115 — treat as tracking/shopping context, not staking edges):"
)


def _nfl_prop_number(row, *keys):
    for key in keys:
        value = row.get(key)
        if value is None or value == "":
            continue
        try:
            number = float(value)
        except (TypeError, ValueError):
            continue
        if number != number:  # NaN
            continue
        return number
    return None


def _nfl_prop_ev(row):
    direct = _nfl_prop_number(row, "ev", "model_ev", "best_ev")
    if direct is not None:
        return direct
    candidates = []
    over_ev = _nfl_prop_number(row, "over_ev")
    if over_ev is not None:
        candidates.append(over_ev)
    if not row.get("over_only"):
        under_ev = _nfl_prop_number(row, "under_ev")
        if under_ev is not None:
            candidates.append(under_ev)
    return max(candidates) if candidates else None


def _nfl_prop_side(row):
    side = str(row.get("side") or row.get("best_side") or "").strip().lower()
    if side in ("over", "under"):
        return side
    over_ev = _nfl_prop_number(row, "over_ev")
    under_ev = _nfl_prop_number(row, "under_ev")
    if over_ev is not None and under_ev is not None and not row.get("over_only"):
        return "over" if over_ev >= under_ev else "under"
    if over_ev is not None or row.get("over_only"):
        return "over"
    return None


def _nfl_prop_prob(row):
    side = _nfl_prop_side(row)
    if side == "over":
        prob = _nfl_prop_number(row, "p_over", "model_prob")
        if prob is not None:
            return prob
    elif side == "under":
        prob = _nfl_prop_number(row, "p_under", "model_prob")
        if prob is not None:
            return prob
    return _nfl_prop_number(row, "model_prob", "p_over")


def _nfl_prop_fair_odds(row):
    side = _nfl_prop_side(row)
    if side == "under":
        fair = _nfl_prop_number(row, "fair_under_odds", "fair_odds", "fair_over_odds")
    else:
        fair = _nfl_prop_number(row, "fair_over_odds", "fair_odds", "fair_under_odds")
    return fair


def _extract_nfl_prop_rows(props):
    """Prop rows from a card dict, a scored slate dict, or a plain row list."""
    rows = []
    if props is None:
        return rows
    if isinstance(props, (list, tuple)):
        candidates = [r for r in props if isinstance(r, dict)]
    elif isinstance(props, dict):
        candidates = []
        for tier in ("actionable_picks", "priced_leans", "fair_odds_shopping"):
            candidates.extend(r for r in (props.get(tier) or []) if isinstance(r, dict))
        if not candidates:
            for key in ("props", "props_df", "rows", "candidates"):
                value = props.get(key)
                if isinstance(value, (list, tuple)):
                    candidates = [r for r in value if isinstance(r, dict)]
                    break
        if not candidates:
            for ladder in props.get("ladders") or []:
                if not isinstance(ladder, dict):
                    continue
                main = ladder.get("main_line")
                if isinstance(main, dict):
                    candidates.append(dict(main))
    elif hasattr(props, "to_dict"):  # DataFrame-like
        try:
            candidates = [r for r in props.to_dict("records") if isinstance(r, dict)]
        except Exception:
            candidates = []
    else:
        return rows
    seen = set()
    for row in candidates:
        key = (
            str(row.get("player_name") or row.get("player_display_name") or row.get("name") or ""),
            str(row.get("prop_type") or ""),
            str(row.get("line") or row.get("display_line") or ""),
            str(_nfl_prop_side(row) or ""),
        )
        if key in seen:
            continue
        seen.add(key)
        rows.append(row)
    return rows


def format_nfl_prop_context_row(row):
    """One compact, INFO-ONLY-labelled line for a single NFL prop row."""
    row = row if isinstance(row, dict) else {}
    player = (row.get("player_name") or row.get("player_display_name") or row.get("name")
              or row.get("selection") or "Player")
    team, opponent = row.get("team"), row.get("opponent")
    matchup_bits = []
    if team and opponent:
        matchup_bits.append(f"{team} vs {opponent}")
    elif row.get("matchup"):
        matchup_bits.append(str(row.get("matchup")))
    elif team:
        matchup_bits.append(str(team))
    prop_type = row.get("prop_type") or ""
    line_value = _nfl_prop_number(row, "line")
    if line_value is not None:
        line_text = _fmt_num(line_value)
    else:
        line_text = str(row.get("display_line") or "").strip()
        if line_text.lower() in ("nan", "<na>", "nat"):
            line_text = ""
    side = _nfl_prop_side(row)
    head_bits = [str(player)]
    if matchup_bits:
        head_bits.append(f"({matchup_bits[0]})")
    tail_bits = [str(prop_type)] if prop_type else []
    if line_text:
        tail_bits.append(line_text)
    if side:
        tail_bits.append(side.title())
    details = []
    prob = _nfl_prop_prob(row)
    if prob is not None:
        details.append(f"model {_fmt_prob(prob)}")
    fair = _nfl_prop_fair_odds(row)
    if fair is not None:
        details.append(f"fair odds {_fmt_american_odds(fair)}")
    status = str(row.get("model_status") or "").strip().upper()
    badge = str(row.get("pricing_badge") or "").upper()
    if row.get("is_informational") or status != "GO-LIVE" or "[INFO" in badge:
        details.append("[INFO-ONLY]")
    head = " ".join(head_bits + tail_bits).strip()
    return f"- {head}: " + ", ".join(details) if details else f"- {head}"


def build_nfl_prop_context(props=None, limit=10, max_chars=1400):
    """Compact INFO-ONLY prop block for analyst prompts (truncated, sorted by EV)."""
    rows = _extract_nfl_prop_rows(props)
    if not rows:
        return ""

    def _sort_key(row):
        ev = _nfl_prop_ev(row)
        prob = _nfl_prop_prob(row)
        return (
            -(ev if ev is not None else float("-inf")),
            -(prob if prob is not None else float("-inf")),
            str(row.get("player_name") or row.get("name") or ""),
        )

    rows = sorted(rows, key=_sort_key)[:max(int(limit or 0), 0)]
    lines = [format_nfl_prop_context_row(row) for row in rows]
    max_chars = max(int(max_chars or 0), 0)
    while lines and len("\n".join([NFL_PROP_CONTEXT_HEADER] + lines)) > max_chars:
        lines.pop()
    if not lines:
        return ""
    text = "\n".join([NFL_PROP_CONTEXT_HEADER] + lines)
    return text[:max_chars] if max_chars and len(text) > max_chars else text


def _coerce_nfl_prop_context(player_prop_context, limit=10, max_chars=1400):
    if player_prop_context is None or player_prop_context == "" or player_prop_context == [] or player_prop_context == {}:
        return ""
    if isinstance(player_prop_context, str):
        text = player_prop_context.strip()
        if not text:
            return ""
        if "INFO-ONLY" not in text:
            text = f"{NFL_PROP_CONTEXT_HEADER}\n{text}"
        cap = max(int(max_chars or 0), 0)
        return text[:cap] if cap and len(text) > cap else text
    return build_nfl_prop_context(player_prop_context, limit=limit, max_chars=max_chars)


def generate_slate_briefing(
    ev_bets,
    spread_ev_bets,
    perf_summary=None,
    use_google_search=True,
    injuries_by_team=None,
    total_ev_bets=None,
    sport="nba",
    player_prop_context=None,
):
    """
    Summarize tonight's top +EV moneylines and spreads with live news caveats.

    With ``sport="nfl"``, also includes game totals (Over/Under) +EV plays.
    """
    if str(sport or "").strip().lower() == "nfl":
        today_str = datetime.now().strftime("%Y-%m-%d")
        sections = [f"Date: {today_str}", "This Week's NFL +EV Model Candidates (EV per $100):"]

        if ev_bets:
            sections.append("\nMoneyline +EV Bets:")
            for b in ev_bets[:8]:
                sections.append(
                    f"- {b['team']} vs {b['opponent']} ({b.get('odds')}): "
                    f"Model {b.get('model_prob', 0):.1%}, Edge {b.get('edge', 0):.1%}, "
                    f"EV {_fmt_signed_dollars(b.get('ev', 0))}"
                )
        else:
            sections.append("\nMoneyline +EV Bets: None above threshold.")

        if spread_ev_bets:
            sections.append("\nSpread +EV Bets:")
            for b in spread_ev_bets[:8]:
                line_str = f"{b['line']:+.1f}" if b.get("line") is not None else ""
                sections.append(
                    f"- {b['team']} {line_str} vs {b['opponent']} ({b.get('odds')}): "
                    f"Cover {b.get('model_prob', 0):.1%}, EV {_fmt_signed_dollars(b.get('ev', 0))}"
                )
        else:
            sections.append("\nSpread +EV Bets: None above threshold.")

        if total_ev_bets:
            sections.append("\nGame Totals (Over/Under) +EV Bets:")
            for b in total_ev_bets[:8]:
                sections.append(_format_total_ev_bet(b))
        else:
            sections.append("\nGame Totals (Over/Under) +EV Bets: None above threshold.")

        prop_block = _coerce_nfl_prop_context(player_prop_context)
        if prop_block:
            sections.append("\n" + prop_block)

        if perf_summary:
            sections.append(
                f"\nUser Recent Tracked Performance: {perf_summary.get('total_bets', 0)} bets, "
                f"Win Rate {perf_summary.get('win_rate', 0):.1f}%, ROI {perf_summary.get('roi', 0):+.1f}%"
            )

        injury_block = _format_injuries_by_team(injuries_by_team)
        if injury_block:
            sections.append("\n" + injury_block)

        prompt = (
            "\n".join(sections)
            + ("\nTreat NFL player props as informational/unvalidated only; do not present them as actionable staking edges.\n" if prop_block else "")
            + "\n\nCreate a concise NFL Slate Briefing:\n"
            "1. Highlight the strongest 2-3 plays and check starting QB / QB injury news, weather/roof, and rest/bye/short-week edges.\n"
            "2. Flag any potential traps (e.g., QB questionable or limited, bad outdoor weather for passing/kicking, key numbers 3 and 7, divisional lookahead, heavy public steam).\n"
            "3. Give a brief bankroll/sizing reminder tailored to this week's slate."
        )
        return _run_public_interaction(prompt, use_google_search=use_google_search, sport="nfl")

    today_str = datetime.now().strftime("%Y-%m-%d")
    sections = [f"Date: {today_str}", f"Tonight's +EV Model Candidates ({config.DEFAULT_BOOKMAKER}):"]

    if ev_bets:
        sections.append("\nMoneyline +EV Bets:")
        for b in ev_bets[:8]:
            sections.append(
                f"- {b['team']} vs {b['opponent']} ({b.get('odds')}): "
                f"Model {b.get('model_prob', 0):.1%}, Edge {b.get('edge', 0):.1%}, EV +${b.get('ev', 0):.2f}"
            )
    else:
        sections.append("\nMoneyline +EV Bets: None above threshold.")

    if spread_ev_bets:
        sections.append("\nSpread +EV Bets:")
        for b in spread_ev_bets[:8]:
            line_str = f"{b['line']:+.1f}" if b.get("line") is not None else ""
            sections.append(
                f"- {b['team']} {line_str} vs {b['opponent']} ({b.get('odds')}): "
                f"Cover {b.get('model_prob', 0):.1%}, EV +${b.get('ev', 0):.2f}"
            )
    else:
        sections.append("\nSpread +EV Bets: None above threshold.")

    if perf_summary:
        sections.append(
            f"\nUser Recent Tracked Performance: {perf_summary.get('total_bets', 0)} bets, "
            f"Win Rate {perf_summary.get('win_rate', 0):.1f}%, ROI {perf_summary.get('roi', 0):+.1f}%"
        )

    injury_block = _format_injuries_by_team(injuries_by_team)
    if injury_block:
        sections.append("\n" + injury_block)

    prompt = (
        "\n".join(sections)
        + "\n\nCreate a concise Slate Briefing:\n"
        "1. Highlight the strongest 2-3 plays and verify if any major injury/rest news impacts them.\n"
        "2. Flag any potential traps (e.g., star questionable, back-to-back, heavy public steam).\n"
        "3. Give a brief bankroll/sizing reminder tailored to today's slate."
    )
    return _run_public_interaction(prompt, use_google_search=use_google_search, sport="nba")


def ask_betting_analyst(
    question,
    context_summary="",
    previous_interaction_id=None,
    use_google_search=True,
    sport="nba",
    player_prop_context=None,
):
    """
    Ask a follow-up or ad-hoc question in a stateful multi-turn analyst chat.
    """
    if previous_interaction_id:
        prompt = question
    else:
        prompt = (
            f"Current Dashboard Context:\n{context_summary}\n\nUser Question: {question}"
            if context_summary
            else question
        )
    # NFL prop context is first-turn-only (the interaction/state already
    # carries it on follow-ups) and is ignored entirely for the NBA.
    is_nfl = str(sport or "").strip().lower() == "nfl"
    prop_block = (
        _coerce_nfl_prop_context(player_prop_context)
        if is_nfl and not previous_interaction_id
        else ""
    )
    if prop_block:
        prompt = f"{prop_block}\n\n{prompt}"

    return _run_public_interaction(
        prompt,
        previous_interaction_id=previous_interaction_id,
        use_google_search=use_google_search,
        sport=sport,
    )
