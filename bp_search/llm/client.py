"""LLM client abstraction. The only backend is ClaudeAgentClient (a genuine
tool-using agent; see agent_client.py).

There is a single entry point, `run_role`: it runs one tool-using agent loop and
returns the final text; callers parse the structured result with extract_json.
"""
from __future__ import annotations

import json
import os
import re
from typing import Protocol


class LLMError(Exception):
    pass


class RateLimitError(LLMError):
    """Transient failure caused by rate limiting, quota or overload. The SDK often
    collapses it into a contradictory result (is_error + empty errors +
    subtype=success) raised through asyncio.run (text like "Claude Code returned an
    error result: success"); it may also mention overloaded/429/rate limit directly.
    It is kept separate from ordinary glitches because it deserves a longer
    exponential backoff (inside agent_client), and the caller (main_loop) counts
    consecutive rate-limit failures to trigger a circuit-breaker cool-down instead
    of continuing to hammer a throttled API."""


def mcp_server_profile(role: str) -> str:
    """Map a fine-grained log role to its minimal MCP visibility profile; unknown
    roles get no tools."""
    role = str(role or "")
    if role == "worker":
        return "worker"
    if role.startswith("researcher_"):
        return "researcher"
    if role in ("curator_summarize", "curator_synthesize"):
        return "curator"
    return "none"


class LLMClient(Protocol):
    # Single role entry point (tools optional): ClaudeAgentClient runs a tool-using
    # agent loop. wall_timeout_s overrides the wall-clock limit for this call
    # (None = client-wide value); worker sessions (probe_score runs distance probes
    # and decoding) take much longer than other roles, so the limit is relaxed per
    # call rather than globally.
    def run_role(self, *, system: str, user: str, model: str,
                 role: str = "generic",
                 allowed_tools: list[str] | None = None,
                 max_turns: int = 6,
                 max_budget_usd: float | None = None,
                 effort: str | None = None,
                 wall_timeout_s: float | None = None) -> str: ...


# --------------------------------------------------------------------------- #
# JSON extraction                                                             #
# --------------------------------------------------------------------------- #
# Fences with any language tag are consumed whole. Matching only json/untagged
# fences would pair the closing ``` of a ```python block with the opening of a
# later ```json block, losing the JSON block entirely, and the balanced-bracket
# fallback would then pick up a `[]` from the Python code.
_FENCE = re.compile(r"```[ \t]*([\w+.-]*)[^\n]*\n(.*?)```", re.S)
_JSON_TAGS = ("", "json", "jsonc", "json5")


def extract_json(text: str):
    """Extract JSON from an LLM reply. The last valid json/untagged fence wins (the
    final answer comes at the end; earlier fences may be illustrative snippets);
    otherwise, after removing code blocks in other languages, return the first
    balanced bracket block in the remaining text."""
    fences = list(_FENCE.finditer(text))
    for m in reversed(fences):
        if m.group(1).lower() not in _JSON_TAGS:
            continue
        try:
            return json.loads(m.group(2))
        except json.JSONDecodeError:
            continue
    for m in reversed(fences):
        if m.group(1).lower() not in _JSON_TAGS:
            text = text[:m.start()] + text[m.end():]
    # Try the bracket type that appears first (so [{...}] is not captured by the
    # inner {})
    pairs = sorted((("{", "}"), ("[", "]")),
                   key=lambda p: (text.find(p[0]) < 0, text.find(p[0])))
    for opener, closer in pairs:
        start = text.find(opener)
        while start != -1:
            depth = 0
            in_str, esc = False, False
            for i in range(start, len(text)):
                ch = text[i]
                if in_str:
                    if esc:
                        esc = False
                    elif ch == "\\":
                        esc = True
                    elif ch == '"':
                        in_str = False
                    continue
                if ch == '"':
                    in_str = True
                elif ch == opener:
                    depth += 1
                elif ch == closer:
                    depth -= 1
                    if depth == 0:
                        try:
                            return json.loads(text[start:i + 1])
                        except json.JSONDecodeError:
                            break
            start = text.find(opener, start + 1)
    raise LLMError("no valid JSON found in the reply "
                   f"(first 200 chars: {text[:200]!r})")


# --------------------------------------------------------------------------- #
# Factory                                                                     #
# --------------------------------------------------------------------------- #
def make_client(provider: str, log_path: str | None = None,
                full_log: bool = False, max_attempts: int = 2,
                retry_backoff_s: float = 2.0, ratelimit_backoff_s: float = 20.0,
                wall_timeout_s: float = 600.0,
                transcript: bool = True,
                builtin_tools: bool = False,
                builtin_roles: tuple[str, ...] = (),
                builtin_web: bool = True):
    if provider == "claude_agent":
        if not (os.environ.get("ANTHROPIC_API_KEY")
                or os.environ.get("ANTHROPIC_AUTH_TOKEN")):
            raise LLMError("provider=claude_agent requires ANTHROPIC_API_KEY / "
                           "ANTHROPIC_AUTH_TOKEN")
        from bp_search.llm.agent_client import ClaudeAgentClient
        return ClaudeAgentClient(log_path=log_path, full_log=full_log,
                                 max_attempts=max_attempts,
                                 retry_backoff_s=retry_backoff_s,
                                 ratelimit_backoff_s=ratelimit_backoff_s,
                                 wall_timeout_s=wall_timeout_s,
                                 transcript=transcript,
                                 builtin_tools=builtin_tools,
                                 builtin_roles=tuple(builtin_roles),
                                 builtin_web=builtin_web)
    raise ValueError(f"unknown LLM provider: {provider!r} "
                     "(only claude_agent is supported)")
