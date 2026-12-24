"""ClaudeAgentClient: runs one role as a genuine agent (Claude Agent SDK /
"Claude Code").

Two built-in tool modes (builtin_tools, config key agent_builtin_tools):
- False (default): all built-in file/Bash/web tools are disabled; only the
  Researchers can go online, through their dedicated literature MCP servers.
- True: the usual Claude Code built-in tools are enabled (Bash/Read/Write/Edit/
  Glob/Grep/NotebookEdit/WebSearch/WebFetch). builtin_roles restricts which role
  profiles get them (empty = all roles); with builtin_web=False, WebSearch/WebFetch
  are left out and the Bash sandbox has no network (e.g. built-in tools for the
  curator and researchers only, offline). Each call runs with
  cwd=<run_dir>/agent_workspace/<call_id>/ and PYTHONPATH pointing at the
  repository. Tool-level deny rules allow writes only to this run's
  agent_workspace/ and reads only of bp_search/families/qec_score/refs/config.toml
  and this run's directory. Sub-agents, scheduling, worktrees and cross-session
  messages stay disabled (a sub-agent would break the single-call protocol of
  exactly one init + one result). Bash additionally runs in Claude Code's native OS
  sandbox (bubblewrap on Linux): it can write only to this call's workspace, the
  Read deny rules apply as well, and it has its own PID namespace (it cannot see or
  kill the main process). There are no hard resource limits, only lenient
  backstops (leftover processes are killed when the call ends, priority is
  lowered, and the largest agent process is killed when the machine is nearly out
  of memory).
Both modes disable the CLI's auto-memory injection and session persistence
(~/.claude/projects) to prevent leakage across calls/runs. In both modes recipe
validity and performance are still judged by the fixed Repair / Evaluator.
Custom MCP tools are attached per role by main_loop once gm/sandbox exist: the
Worker, Curator and Researchers each receive only their minimal server schema;
curator_settle and unknown roles get no MCP at all. The allowed_tools of each
run_role call remains a second-level call allowlist.

Async-to-sync bridge: the SDK is asyncio-based and starts one claude subprocess
per query, whereas the framework is multi-threaded and synchronous. Each worker
thread runs one agent call to completion with asyncio.run, so the main loop / GM /
Scheduler need no changes.

This module is imported lazily by make_client only when provider=claude_agent.
"""
from __future__ import annotations

import asyncio
import glob
import importlib.metadata
import json
import os
import re
import shutil
import signal
import sys
import tempfile
import threading
import time
import uuid
from urllib.parse import urlparse

from claude_agent_sdk import ClaudeAgentOptions, query
from claude_agent_sdk.types import (
    AssistantMessage, ResultMessage, ServerToolResultBlock, ServerToolUseBlock,
    SystemMessage, TextBlock, ThinkingBlock, ToolResultBlock, ToolUseBlock,
    UserMessage,
)

from bp_search.llm.client import (LLMError, RateLimitError, extract_json,
                                  mcp_server_profile)
from bp_search.llm.prompts import builtin_tools_doc

# Signature strings of rate limiting/overload/quota errors. The SDK collapses rate
# limiting into a contradictory result (is_error + empty errors + subtype=success,
# text "...error result: success"); it may also mention overloaded/429/rate
# limit/quota directly. A match is treated as rate limiting: longer backoff +
# circuit breaker upstream (see RateLimitError). Matching is deliberately lenient:
# retrying a rate limit as a glitch is harmless, and mistaking a glitch for a rate
# limit only costs some extra sleep, so the costs are symmetric and small.
_RATE_LIMIT_MARKERS = (
    "error result: success", "rate limit", "rate_limit", "ratelimit",
    "overloaded", "429", "too many requests", "quota", "resource_exhausted",
    # Gateway/server 5xx errors are treated as rate limiting too: otherwise a
    # prolonged service outage would not trigger the circuit breaker, calls would
    # fail instantly in a tight loop, and council meetings would fail their quorum
    # without being reconvened.
    "api error: 5", "service unavailable", "bad gateway",
    "gateway timeout", "server-side issue", "529",
)


def _looks_rate_limited(exc: object) -> bool:
    """Classify an exception as rate limiting if its text contains any rate-limit
    signature. Pure function, testable offline."""
    s = str(exc).lower()
    return any(m in s for m in _RATE_LIMIT_MARKERS)


# Explicitly disable all built-in tools (the allowed_tools allowlist + dontAsk
# already block them; this is a second safeguard).
_BUILTIN_TOOLS = [
    "Read", "Write", "Edit", "MultiEdit", "NotebookEdit", "Bash", "BashOutput",
    "KillBash", "Glob", "Grep", "WebSearch", "WebFetch", "Task", "TodoWrite",
    "SlashCommand", "ExitPlanMode", "CronCreate", "CronDelete", "CronList",
    "EnterWorktree", "ExitWorktree", "ListMcpResourcesTool",
    "ReadMcpResourceDirTool", "ReadMcpResourceTool", "ReportFindings",
    "ScheduleWakeup", "SendMessage", "Skill", "TaskCreate", "TaskGet",
    "TaskList", "TaskUpdate", "Workflow",
]

# Built-in tools enabled when builtin_tools=True. BashOutput/KillShell/KillBash/
# MultiEdit/TodoWrite are names from older CLI versions (newer ones merged them into
# TaskOutput/TaskStop/Edit or removed them); the CLI silently ignores unknown names.
_ENABLED_BUILTIN_TOOLS = [
    "Bash", "Read", "Write", "Edit", "Glob", "Grep", "NotebookEdit",
    "WebSearch", "WebFetch", "TaskOutput", "TaskStop",
    "BashOutput", "KillShell", "KillBash", "MultiEdit", "TodoWrite",
]
# Still disabled when built-in tools are enabled: sub-agents (Task/Agent: their
# extra init/result event streams break the single-call protocol), scheduling/
# wake-ups, worktrees, cross-session messages, skills/workflows, and interactive
# questions/plan mode (runs are unattended).
_STILL_DISALLOWED = ([t for t in _BUILTIN_TOOLS if t not in _ENABLED_BUILTIN_TOOLS]
                     + ["Agent", "ListAgents", "AskUserQuestion", "EnterPlanMode"])
# Online tools removed from the enabled set and disabled when builtin_web=False
# (the Bash sandbox then has no network either).
_WEB_TOOLS = ("WebSearch", "WebFetch")
_BUILTIN_PROFILES = ("worker", "curator", "researcher")

_REPO_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
# Repository entries readable by agents (everything else is Read-denied, so every
# run starts from a clean slate).
_REPO_READABLE = ("bp_search", "families", "qec_score", "refs", "config.toml")
# Run-directory entries hidden from agents: the full conversations of other calls.
# agent_logs/ is written in real time (stage-A experts reading each other's logs
# would no longer be independent); llm_calls*.jsonl reaches hundreds of MB (a
# single Grep could flood the context).
_RUN_HIDDEN = ("agent_logs", "llm_calls*")
# Home-directory entries that are always Read-denied: CLI sessions/memory (which
# may contain results of other searches), other AI tools, credentials, shell history.
_HOME_PRIVATE = (".claude", ".claude.json", ".claude.json.backup", ".codex", ".cursor",
                 ".copilot", ".ssh", ".gnupg", ".git-credentials",
                 ".bash_history", ".zsh_history", ".python_history")

# CLI settings shared by both modes: disable auto-memory (the CLI injects
# ~/.claude/projects/<repo>/memory/MEMORY.md, keyed by the git root, into every
# call, and setting_sources=[] does not prevent it); do not persist sessions to
# ~/.claude/projects (one file per call wastes disk and is a side channel readable
# across calls).
_CLI_ENV = {"CLAUDE_CODE_DISABLE_AUTO_MEMORY": "1"}
_CLI_EXTRA_ARGS = {"no-session-persistence": None}

# The CLI bundled with older SDKs does not know newer models: it bills them at
# fallback prices with a 32k output cap, so max_budget_usd trips early.
_MIN_SDK_VERSION = "0.2.160"      # keep in sync with requirements.txt

# OS-level sandbox for Bash (native to Claude Code, bubblewrap on Linux): writes only
# to cwd (the workspace), reads subject to the Read deny rules, own PID namespace.
# The model cannot request to leave the sandbox; if the sandbox cannot start, the
# call fails instead of running unsandboxed.
# web=True: full network access except the LLM API (Bash inherits the auth env and
# must not call the model directly, bypassing max_budget_usd);
# web=False: empty allowlist + strictAllowlist (hosts not on the allowlist are
# refused without asking), i.e. no network at all.
# No hard CPU/memory/time limits (lenient backstops in _watchdog_tick).
def _sandbox_settings(web: bool = True) -> dict:
    relay = urlparse(os.environ.get("ANTHROPIC_BASE_URL", "")).hostname
    api_hosts = {"api.anthropic.com"} | ({relay} if relay else set())
    network = {"allowedDomains": ["*"] if web else [], "deniedDomains": sorted(api_hosts)}
    if not web:
        network["strictAllowlist"] = True
    return {
        "enabled": True,
        "failIfUnavailable": True,
        "autoAllowBashIfSandboxed": True,
        "allowUnsandboxedCommands": False,
        "network": network,
    }

_CALL_TAG = "BP_AGENT_CALL"       # injected into the CLI env and inherited by Bash descendants; cleanup/watchdog identify processes by it
_AGENT_NICE = 10                  # lower agent process priority so the scoring pool/distance verification get CPU first
_WATCH_INTERVAL_S = 15.0
_LOW_MEM_BYTES = 4 << 30          # act only when machine MemAvailable < max(4 GiB, 3% of MemTotal)
_LOW_MEM_FRAC = 0.03
_KILL_MIN_RSS = 1 << 30           # only kill agent processes with RSS >= 1 GiB


def _version_tuple(v: str) -> tuple[int, ...]:
    return tuple(int(x) for x in re.findall(r"\d+", v)[:3])


def check_agent_runtime(builtin_tools: bool) -> dict:
    """SDK version gate + sandbox dependency check when builtin_tools is on; raises
    RuntimeError if either fails. Returns the {"sdk", "cli"} versions (the SDK always
    uses its bundled CLI) for the run manifest."""
    sdk = importlib.metadata.version("claude-agent-sdk")
    if _version_tuple(sdk) < _version_tuple(_MIN_SDK_VERSION):
        raise RuntimeError(
            f"claude-agent-sdk {sdk} < {_MIN_SDK_VERSION}: its bundled CLI misprices new "
            "models and caps output, so max_budget_usd trips early; "
            f"pip install -U 'claude-agent-sdk>={_MIN_SDK_VERSION}'")
    try:
        from claude_agent_sdk._cli_version import __cli_version__ as cli
    except ImportError:
        cli = None
    if builtin_tools and sys.platform.startswith("linux"):
        missing = [b for b in ("bwrap", "socat") if not shutil.which(b)]
        if missing:
            raise RuntimeError(
                f"agent_builtin_tools needs the Bash sandbox dependencies {missing} on PATH")
    return {"sdk": sdk, "cli": cli}


def _tagged_pids(call_id: str | None = None) -> list[int]:
    """Processes of this user whose environ contains BP_AGENT_CALL (=call_id; None =
    any call). Processes are identified by environ rather than by process tree, so
    orphans detached via setsid/nohup/double fork are included. Returns [] without
    /proc (non-Linux)."""
    exact = f"{_CALL_TAG}={call_id}".encode() if call_id else None
    prefix = f"{_CALL_TAG}=".encode()
    me = os.getpid()
    try:
        names = os.listdir("/proc")
    except OSError:
        return []
    out = []
    for name in names:
        if not name.isdigit() or int(name) == me:
            continue
        try:
            with open(f"/proc/{name}/environ", "rb") as f:
                env = f.read().split(b"\0")
        except OSError:
            continue
        if (exact in env) if exact else any(e.startswith(prefix) for e in env):
            out.append(int(name))
    return out


def _signal_all(pids, sig) -> None:
    for pid in pids:
        try:
            os.kill(pid, sig)
        except OSError:
            pass


def _reap_call(call_id: str, grace_s: float = 2.0) -> int:
    """Kill all processes left over by a finished call (TERM first, KILL after
    grace_s); returns the number of processes found."""
    pids = _tagged_pids(call_id)
    if not pids:
        return 0
    _signal_all(pids, signal.SIGTERM)
    deadline = time.monotonic() + grace_s
    while (left := _tagged_pids(call_id)) and time.monotonic() < deadline:
        time.sleep(0.2)
    _signal_all(left, signal.SIGKILL)
    return len(pids)


def _rss(pid: int) -> int:
    try:
        with open(f"/proc/{pid}/statm") as f:
            return int(f.read().split()[1]) * os.sysconf("SC_PAGE_SIZE")
    except (OSError, ValueError, IndexError):
        return 0


def _meminfo() -> tuple[int, int]:
    vals = {}
    with open("/proc/meminfo") as f:
        for line in f:
            key, _, rest = line.partition(":")
            if key in ("MemTotal", "MemAvailable"):
                vals[key] = int(rest.split()[0]) * 1024
    return vals["MemTotal"], vals["MemAvailable"]


def _watchdog_tick() -> int | None:
    """One round of lenient backstops: renice agent processes to >= _AGENT_NICE; when
    the machine is nearly out of memory, SIGKILL the largest agent process
    (RSS >= _KILL_MIN_RSS) so the OOM killer does not hit the main process/scoring
    pool. Returns the killed pid."""
    pids = _tagged_pids()
    for pid in pids:
        try:
            if os.getpriority(os.PRIO_PROCESS, pid) < _AGENT_NICE:
                os.setpriority(os.PRIO_PROCESS, pid, _AGENT_NICE)
        except OSError:
            pass
    if not pids:
        return None
    total, avail = _meminfo()
    if avail >= max(_LOW_MEM_BYTES, _LOW_MEM_FRAC * total):
        return None
    victim = max(pids, key=_rss)
    rss = _rss(victim)
    if rss < _KILL_MIN_RSS:
        return None
    _signal_all([victim], signal.SIGKILL)
    print(f"[agent watchdog] MemAvailable={avail >> 20}MiB: SIGKILL agent process "
          f"pid={victim} rss={rss >> 20}MiB", file=sys.stderr, flush=True)
    return victim


_watchdog_lock = threading.Lock()
_watchdog_started = False


def _ensure_watchdog() -> None:
    """Process-wide singleton daemon thread. Timing uses Event.wait because tests
    monkeypatch time.sleep."""
    global _watchdog_started
    with _watchdog_lock:
        if _watchdog_started or not os.path.isfile("/proc/meminfo"):
            return
        _watchdog_started = True

    def loop() -> None:
        tick = threading.Event()
        while not tick.wait(_WATCH_INTERVAL_S):
            try:
                _watchdog_tick()
            except Exception:
                pass

    threading.Thread(target=loop, name="agent-proc-watchdog", daemon=True).start()


def _within(path: str, root: str) -> bool:
    try:
        return os.path.commonpath([path, root]) == root
    except ValueError:                    # different drives (Windows)
        return False


def _deny_except(base: str, keeps) -> list[str]:
    """All branches of the base directory tree except keeps and their ancestor
    chains (absolute paths).

    Only directories leading to a keep are descended into; all other sibling
    entries are returned as whole branches. If no keep lies inside base, returns
    [base] (deny everything); if base itself is a keep, returns []."""
    base = os.path.abspath(base)
    inside = {os.path.abspath(k) for k in keeps}
    inside = {k for k in inside if _within(k, base)}
    if base in inside:
        return []
    if not inside:
        return [base]
    out: list[str] = []

    def walk(d: str) -> None:
        try:
            names = sorted(os.listdir(d))
        except OSError:
            return
        for name in names:
            p = os.path.join(d, name)
            if p in inside:
                continue
            if any(_within(k, p) for k in inside):
                walk(p)
            else:
                out.append(p)

    walk(base)
    return out


def _rule_path(path: str) -> str:
    """Absolute path -> path in a permission rule (gitignore syntax; the `//` prefix
    means an absolute filesystem path). gitignore metacharacters are escaped so file
    names are not treated as wildcards."""
    p = path.replace(os.sep, "/")
    p = re.sub(r"([*?\[\]\\!#])", r"\\\1", p) if os.sep == "/" else p
    return "//" + p.lstrip("/")


def _path_rules(tool: str, path: str) -> list[str]:
    """Deny rules for an existing entry: a file -> itself; a directory -> itself +
    the whole /** branch."""
    p = _rule_path(path)
    if os.path.isdir(path):
        return [f"{tool}({p})", f"{tool}({p}/**)"]
    return [f"{tool}({p})"]


def _new_file_rules(base: str, target: str) -> list[str]:
    """Edit deny rules for new dotted file names in every directory on the
    base -> target path chain.

    Existing entries are denied as whole branches by _deny_except. New files in the
    directories on the chain cannot be expressed as "everything except one
    subdirectory" (`D/*` would, by gitignore parent-directory semantics, also deny the
    subdirectory on the chain), so `D/*.*` is denied instead; this cannot affect the
    workspace as long as the next name on the chain has no dot (levels whose name
    contains a dot are skipped). It prevents accidents such as a new *.py in the
    repository root shadowing an import, or a new *.json(l) file in the run
    directory pre-empting a state file."""
    base, target = os.path.abspath(base), os.path.abspath(target)
    if base == target or not _within(target, base):
        return []
    rules, d = [], base
    for part in os.path.relpath(target, base).split(os.sep):
        if "." not in part:
            rules.append(f"Edit({_rule_path(d)}/*.*)")
        d = os.path.join(d, part)
    return rules


def _builtin_guard_rules(repo_root: str, run_dir: str | None,
                         workspace: str, home: str | None = None) -> list[str]:
    """Deny rules (Edit rules also govern Write/NotebookEdit; Read rules also govern
    Glob/Grep and the Bash sandbox). Writes: inside the repository and run
    directory only the agent_workspace/ containing the workspace remains writable.
    Reads: inside the repository only _REPO_READABLE and this run's directory
    (minus _RUN_HIDDEN) remain readable; _HOME_PRIVATE entries in the home directory
    are all denied. Recomputed for every call (the run directory gains new files
    while running)."""
    home = os.path.expanduser("~") if home is None else home
    private = [p for p in (os.path.join(home, e) for e in _HOME_PRIVATE)
               if os.path.lexists(p)]
    ws_root = os.path.dirname(os.path.abspath(workspace))
    no_edit = set(_deny_except(repo_root, [ws_root]))
    new_file = _new_file_rules(repo_root, ws_root)
    keep_read = [os.path.join(repo_root, e) for e in _REPO_READABLE]
    hidden: list[str] = []
    if run_dir:
        no_edit |= set(_deny_except(run_dir, [ws_root]))
        if not _within(os.path.abspath(run_dir), os.path.abspath(repo_root)):
            new_file += _new_file_rules(run_dir, ws_root)
        keep_read.append(run_dir)
        hidden = [p for pat in _RUN_HIDDEN
                  for p in sorted(glob.glob(os.path.join(glob.escape(run_dir), pat)))]
    no_read = set(_deny_except(repo_root, keep_read)) | set(private) | set(hidden)
    return ([r for p in sorted(no_edit) for r in _path_rules("Edit", p)]
            + new_file
            + [r for p in sorted(no_read) for r in _path_rules("Read", p)])


def _final_text(result_text: str | None, texts: list[str]) -> tuple[str, str]:
    """Return (final text, source). ResultMessage.result is preferred; if it contains
    no parsable JSON (the session ended with a tool_use and result holds only an
    opening remark, which would silently record zero proposals), the most recent
    assistant text containing JSON is taken, searching backwards; if there is none,
    fall back to result (or, if empty, all texts concatenated)."""
    for source, text in ([("result", result_text)]
                         + [("earlier_text", t) for t in reversed(texts)]):
        if text and text.strip():
            try:
                extract_json(text)
            except LLMError:
                continue
            return text.strip(), source
    return ((result_text or "").strip() or "\n".join(texts).strip()), "result"


class _DeterministicError(Exception):
    """Explicit CLI error (is_error with a meaningful subtype, e.g. error_max_turns/
    error_during_execution): retrying would not help and would only burn budget, so
    it is marked as non-retryable and raised directly for the caller to skip
    gracefully."""


# --------------------------------------------------------------------------- #
# Event-stream transcript serialization: SDK messages/blocks are written faithfully #
# as one JSON event per line, for turn-by-turn inspection                        #
# (system/init -> assistant/user -> tool_use/tool_result -> result). SDK blocks    #
# are dataclasses without a `type` field, so it is added here by class.           #
# --------------------------------------------------------------------------- #
_TRANSCRIPT_BLOCK_CAP = 6000   # character cap per text block/tool result when full_log=false


def _trunc(s: str, cap: int | None) -> str:
    if cap is None or not isinstance(s, str) or len(s) <= cap:
        return s
    return s[:cap] + f"…(+{len(s) - cap} chars)"


def _block_to_dict(b, cap: int | None) -> dict:
    """One content block -> dict with a type field. Large texts (text/thinking/
    tool_result) are truncated to cap; tool inputs (usually small) are kept as the
    original dict for reuse."""
    if isinstance(b, TextBlock):
        return {"type": "text", "text": _trunc(b.text, cap)}
    if isinstance(b, ThinkingBlock):
        return {"type": "thinking", "thinking": _trunc(b.thinking, cap)}
    if isinstance(b, ToolUseBlock):
        return {"type": "tool_use", "name": b.name, "id": b.id, "input": b.input}
    if isinstance(b, ServerToolUseBlock):
        return {"type": "server_tool_use", "name": str(b.name),
                "id": b.id, "input": b.input}
    if isinstance(b, ToolResultBlock):
        c = b.content
        if isinstance(c, list):
            c = " ".join(x.get("text", "") if isinstance(x, dict) else str(x)
                         for x in c)
        return {"type": "tool_result", "tool_use_id": b.tool_use_id,
                "content": _trunc("" if c is None else str(c), cap),
                "is_error": bool(b.is_error) if b.is_error is not None else False}
    if isinstance(b, ServerToolResultBlock):
        return {"type": "server_tool_result", "tool_use_id": b.tool_use_id,
                "content": _trunc(str(b.content), cap)}
    return {"type": b.__class__.__name__, "repr": _trunc(str(b), cap)}


def _msg_to_dict(msg, cap: int | None) -> dict:
    """One SDK message -> one JSONL event dict."""
    if isinstance(msg, AssistantMessage):
        return {"type": "assistant",
                "content": [_block_to_dict(b, cap) for b in msg.content],
                "model": getattr(msg, "model", None),
                "stop_reason": getattr(msg, "stop_reason", None)}
    if isinstance(msg, UserMessage):
        c = msg.content
        c = ([_block_to_dict(b, cap) for b in c] if isinstance(c, list)
             else _trunc(c, cap))
        return {"type": "user", "content": c}
    if isinstance(msg, SystemMessage):
        return {"type": "system", "subtype": getattr(msg, "subtype", None),
                "data": getattr(msg, "data", None)}
    if isinstance(msg, ResultMessage):
        return {"type": "result", "subtype": getattr(msg, "subtype", None),
                "num_turns": getattr(msg, "num_turns", None),
                "duration_ms": getattr(msg, "duration_ms", None),
                "total_cost_usd": getattr(msg, "total_cost_usd", None),
                "is_error": getattr(msg, "is_error", None)}
    return {"type": msg.__class__.__name__}


class ClaudeAgentClient:
    """Tool-using agent client. mcp_servers are injected by main_loop through
    set_mcp_servers (they close over gm/sandbox, so they can only be attached once
    those exist); the per-role allowed_tools allowlist is passed to run_role."""

    def __init__(self, log_path: str | None = None, full_log: bool = False,
                 max_attempts: int = 2, retry_backoff_s: float = 2.0,
                 ratelimit_backoff_s: float = 20.0, wall_timeout_s: float = 600.0,
                 transcript: bool = True, builtin_tools: bool = False,
                 builtin_roles: tuple[str, ...] = (), builtin_web: bool = True):
        self.runtime = check_agent_runtime(bool(builtin_tools))
        self._log_path = log_path
        # True = enable the usual built-in tools (see module docstring); False = all disabled.
        self._builtin_tools = bool(builtin_tools)
        unknown = sorted(set(builtin_roles) - set(_BUILTIN_PROFILES))
        if unknown:
            raise ValueError(f"unknown builtin tool role profiles: {unknown}")
        # Role profiles that get built-in tools; empty = all roles (tool-less roles
        # with profile=none never get them).
        self._builtin_roles = tuple(builtin_roles) or _BUILTIN_PROFILES
        self._builtin_web = bool(builtin_web)
        self._full_log = bool(full_log)   # true = do not truncate system/user/response
        self._transcript = bool(transcript)   # write each call's full event stream to agent_logs/
        self._log_lock = threading.Lock()
        # The call_id of each run_role is thread-local: _job runs in a thread pool and
        # several roles share one client instance, so a plain attribute would get
        # mixed up across threads; a caller (the worker) reading it back on the same
        # thread gets the right value.
        self._tls = threading.local()
        self._mcp_servers: dict = {}      # {"qec": McpSdkServerConfig}; no tools by default
        # None = legacy set_mcp_servers shared by all roles; dict = minimal exposure
        # per role, empty set for unknown roles.
        self._role_mcp_servers: dict[str, dict] | None = None
        # Bounded retries for transient SDK/CLI failures (non-zero subprocess exit,
        # connection glitches, the contradictory CLI result is_error + empty errors +
        # subtype=success); deterministic failures are not retried.
        self._max_attempts = max(1, int(max_attempts))
        self._retry_backoff = float(retry_backoff_s)
        # Backoff base for rate limits: on a rate-limit signature the backoff is
        # exponential (base*2^attempt), much longer than the linear backoff for
        # ordinary glitches; hammering a rate limit only makes it worse, so the
        # backoff gives the API time to recover, together with the circuit breaker
        # in main_loop.
        self._ratelimit_backoff = float(ratelimit_backoff_s)
        # Hard wall-clock limit per call, wrapped around the asyncio-side query()
        # stream, so a CLI subprocess stuck on rate limiting/network cannot block the
        # main loop forever without succeeding or failing (<=0 disables it). A
        # timeout is retried with backoff like a transient failure.
        self._wall_timeout = float(wall_timeout_s)
        # call_ids of in-flight calls; after close(), new calls are refused and the
        # processes of in-flight calls are killed (used at the end of a run).
        self._inflight: set[str] = set()
        self._inflight_lock = threading.Lock()
        self._closed = False

    def close(self) -> int:
        """End of run: from now on run_role always raises LLMError, and all processes
        of still in-flight calls are killed.

        Wrap-up gives an in-flight council meeting only 120 s; an expert call that
        exceeds it should be discarded, but it lives in a concurrent.futures thread
        pool, and the interpreter joins those threads on exit, so the process would
        hang until the expert finishes (possibly more than an hour). Killing the
        subprocesses makes the call end with an exception and the thread exit.
        Returns the number of killed processes."""
        with self._inflight_lock:
            self._closed = True
            pending = list(self._inflight)
        return sum(_reap_call(call_id) for call_id in pending)

    def set_mcp_servers(self, servers: dict) -> None:
        """Legacy compatibility entry point: all roles share the servers; new code
        should use set_role_mcp_servers."""
        self._mcp_servers = dict(servers or {})
        self._role_mcp_servers = None

    def set_role_mcp_servers(self, servers_by_profile: dict[str, dict]) -> None:
        """Fix the minimal server set per worker/curator/researcher profile.

        Each run_role passes only the matching set to ClaudeAgentOptions, so tools
        outside the allowlist are not merely uncallable: they do not even appear in
        that role's MCP tool discovery."""
        allowed = {"worker", "curator", "researcher", "none"}
        unknown = sorted(set(servers_by_profile or {}) - allowed)
        if unknown:
            raise ValueError(f"unknown MCP role profiles: {unknown}")
        self._role_mcp_servers = {
            profile: dict(servers or {})
            for profile, servers in (servers_by_profile or {}).items()
        }
        self._role_mcp_servers.setdefault("none", {})

    def _mcp_servers_for_role(self, role: str) -> dict:
        if self._role_mcp_servers is None:
            return self._mcp_servers
        return self._role_mcp_servers.get(mcp_server_profile(role), {})

    @property
    def last_call_id(self) -> str | None:
        """call_id of this thread's most recent run_role (written into the Node by
        main_loop for cross-referencing)."""
        return getattr(self._tls, "last_call_id", None)

    def _transcript_path(self, call_id: str) -> str | None:
        """Path of this call's event-stream file,
        <run_dir>/agent_logs/agent_<call_id>.jsonl; None if transcripts are off or
        there is no LLM log path."""
        if not (self._transcript and self._log_path):
            return None
        run_dir = os.path.dirname(self._log_path)
        return os.path.join(run_dir, "agent_logs", f"agent_{call_id}.jsonl")

    def _builtin_session(self, call_id: str, system: str,
                         allowed_tools: list[str],
                         limits: dict | None = None) -> tuple[dict, str]:
        """builtin_tools=True: create this call's private workspace and return
        (the built-in-tool fields for ClaudeAgentOptions, the system prompt with the
        built-in tool documentation appended). limits = this call's turn/budget/
        wall-clock limits, written into the documentation so each role knows its
        remaining allowance."""
        run_dir = (os.path.dirname(os.path.abspath(self._log_path))
                   if self._log_path else None)
        ws_parent = (os.path.join(run_dir, "agent_workspace") if run_dir
                     else os.path.join(tempfile.gettempdir(), "bp_search_agent_workspace"))
        workspace = os.path.join(ws_parent, call_id)
        os.makedirs(workspace, exist_ok=True)
        if run_dir:                       # create them first so the Read deny rules cover them (see _RUN_HIDDEN)
            os.makedirs(os.path.join(run_dir, "agent_logs"), exist_ok=True)
            open(self._log_path, "a", encoding="utf-8").close()
        _ensure_watchdog()
        pythonpath = os.pathsep.join(
            p for p in (_REPO_ROOT, os.environ.get("PYTHONPATH", "")) if p)
        # Path deny rules go through the --settings JSON: --disallowedTools is
        # comma-joined, so paths containing commas would be split. If too long (Linux
        # limits a single argument to 128 KB), write it to a file and pass the path
        # (the CLI reads it only once at startup).
        settings = json.dumps({
            "permissions": {"deny": _builtin_guard_rules(_REPO_ROOT, run_dir, workspace)},
            "sandbox": _sandbox_settings(self._builtin_web),
        }, ensure_ascii=False)
        if len(settings.encode("utf-8")) > 100_000:
            path = os.path.join(ws_parent, f".{call_id}.settings.json")
            with open(path, "w", encoding="utf-8") as f:
                f.write(settings)
            settings = path
        enabled = [t for t in _ENABLED_BUILTIN_TOOLS
                   if self._builtin_web or t not in _WEB_TOOLS]
        fields = {
            "tools": enabled,
            "allowed_tools": enabled + list(allowed_tools),
            "disallowed_tools": (list(_STILL_DISALLOWED)
                                 + ([] if self._builtin_web else list(_WEB_TOOLS))),
            "cwd": workspace,
            # /tmp is read-only inside the sandbox; the CLI sets Bash's TMPDIR to
            # CLAUDE_CODE_TMPDIR/claude-<uid> (writable). The default is
            # /tmp/claude-<uid>, shared by everything running under the uid; here it
            # is one directory per call, deleted afterwards. It must be a short path
            # (the CLI creates the network proxy's unix socket under it, limited to
            # 108 bytes, so it cannot go inside the workspace).
            "env": {"PYTHONPATH": pythonpath, "PYTHONDONTWRITEBYTECODE": "1",
                    "CLAUDE_CODE_TMPDIR": os.path.join(
                        tempfile.gettempdir(), "bp_agent", call_id)},
            "settings": settings,
        }
        system = system.rstrip() + "\n\n" + builtin_tools_doc(
            workspace=workspace, repo_root=_REPO_ROOT,
            run_dir=run_dir or "(none: this client has no run directory)",
            python=sys.executable, web=self._builtin_web, **(limits or {}))
        return fields, system

    # Single role entry point: run the agent once and return the final text (the
    # caller parses it with extract_json).
    def run_role(self, *, system: str, user: str, model: str,
                 role: str = "generic",
                 allowed_tools: list[str] | None = None,
                 max_turns: int = 6,
                 max_budget_usd: float | None = None,
                 effort: str | None = None,
                 wall_timeout_s: float | None = None) -> str:
        # Unique id of this call (shared by its llm_calls.jsonl line, its event stream
        # in agent_logs/ and, with built-in tools, agent_workspace/<call_id>/),
        # exposed to the caller thread-locally (worker -> Node.llm_call_id).
        call_id = "call-" + uuid.uuid4().hex[:12]
        self._tls.last_call_id = call_id
        transcript_path = self._transcript_path(call_id)

        tool_fields = {
            "tools": [],                  # keep Claude Code built-in tool definitions out of the context; MCP tools are unaffected
            "allowed_tools": list(allowed_tools or []),
            "disallowed_tools": _BUILTIN_TOOLS,
        }
        # Tool-less roles (profile=none, e.g. curator_settle, which only judges
        # existing results while the scoring pool is already closed at wrap-up) get
        # no built-in tools, consistent with their MCP setting; neither do roles
        # outside builtin_roles.
        if self._builtin_tools and mcp_server_profile(role) in self._builtin_roles:
            tool_fields, system = self._builtin_session(
                call_id, system, list(allowed_tools or []),
                limits={"max_turns": max_turns, "max_budget_usd": max_budget_usd,
                        "wall_timeout_s": (wall_timeout_s if wall_timeout_s is not None
                                           else self._wall_timeout)})
        env = {**_CLI_ENV, _CALL_TAG: call_id, **tool_fields.pop("env", {})}
        options = ClaudeAgentOptions(
            model=model,
            system_prompt=system,
            mcp_servers=self._mcp_servers_for_role(role),
            strict_mcp_config=True,       # use only the role-level servers passed here; no user/global MCP
            permission_mode="dontAsk",     # tools outside the allowlist are refused without a permission prompt (unattended)
            setting_sources=[],            # do not load project CLAUDE.md / settings / skills
            max_turns=max_turns,
            max_budget_usd=max_budget_usd,
            effort=(effort or None),       # reasoning effort: low/medium/high/max; ""/None = SDK default (high)
            env=env,
            extra_args=dict(_CLI_EXTRA_ARGS),
            **tool_fields,
        )

        # Bounded retries: transient failures (SDK/CLI glitches, e.g. a non-zero exit
        # with is_error + empty errors + subtype=success) are mostly one-off and
        # recover after a backoff. Deterministic failures (is_error with an explicit
        # subtype, e.g. error_max_turns) are not retried, since retrying would only
        # burn budget; they are raised directly for the caller (council/curator etc.)
        # to skip gracefully.
        last_err: Exception | None = None
        reaped = 0
        cli_tmp = env.get("CLAUDE_CODE_TMPDIR")
        for attempt in range(self._max_attempts):
            t0 = time.time()
            if cli_tmp:
                os.makedirs(cli_tmp, exist_ok=True)
            with self._inflight_lock:
                if self._closed:
                    raise LLMError("agent client closed (run shutting down); no new calls")
                self._inflight.add(call_id)
            try:
                try:
                    result, tool_calls, texts, init_count, result_count = asyncio.run(
                        self._arun_guarded(user, options, transcript_path,
                                           wall_timeout_s))
                finally:                  # after each attempt, clean up this call's leftover background/orphan processes and temp dir
                    with self._inflight_lock:
                        self._inflight.discard(call_id)
                    reaped += _reap_call(call_id)
                    if cli_tmp:
                        shutil.rmtree(cli_tmp, ignore_errors=True)
                if init_count != 1 or result_count != 1:
                    raise _DeterministicError(
                        "agent protocol contamination: expected exactly one init "
                        f"and one ResultMessage, got init={init_count}, "
                        f"result={result_count}")
                if result is None:
                    raise LLMError("agent returned no ResultMessage")
                if getattr(result, "is_error", False):
                    subtype = getattr(result, "subtype", None)
                    detail = (result.result or "")[:300]
                    # an explicit subtype (not success/empty) = deterministic failure,
                    # no retry; otherwise retry as a transient glitch
                    if subtype and str(subtype).lower() not in ("success", "none", ""):
                        raise _DeterministicError(f"agent error ({subtype}): {detail}")
                    raise LLMError(f"agent error ({subtype}): {detail}")
                text, text_source = _final_text(result.result, texts)
                if not text:
                    raise LLMError("agent returned an empty result")
            except _DeterministicError as e:
                raise LLMError(str(e)) from e
            except Exception as e:            # transient failure: back off and retry if attempts remain
                if self._closed:              # call killed by close(): no backoff, no retry
                    raise LLMError("agent client closed (run shutting down); "
                                   "in-flight call terminated") from e
                rate_limited = _looks_rate_limited(e)
                if rate_limited:              # rate limit: wrap as RateLimitError so the caller's circuit breaker recognizes it
                    last_err = (e if isinstance(e, RateLimitError)
                                else RateLimitError(f"agent rate limited: {type(e).__name__}: {e}"))
                else:
                    last_err = (e if isinstance(e, LLMError)
                                else LLMError(f"agent call failed: {type(e).__name__}: {e}"))
                if attempt + 1 < self._max_attempts:
                    # rate limits: exponential backoff (base*2^attempt, long);
                    # ordinary glitches: linear backoff (base*(attempt+1), short)
                    delay = (self._ratelimit_backoff * (2 ** attempt) if rate_limited
                             else self._retry_backoff * (attempt + 1))
                    time.sleep(delay)
                    continue
                raise last_err from e
            # success
            self._log(role=role, model=model, system=system, user=user,
                      response=text, seconds=time.time() - t0,
                      num_turns=getattr(result, "num_turns", None),
                      cost_usd=getattr(result, "total_cost_usd", None),
                      tool_calls=tool_calls,
                      stop_reason=getattr(result, "stop_reason", None),
                      attempts=attempt + 1, call_id=call_id,
                      **({"reaped_procs": reaped} if reaped else {}),
                      **({"final_text_source": text_source}
                         if text_source != "result" else {}))
            return text
        raise last_err if last_err else LLMError("agent call failed: unknown")  # unreachable fallback

    # ------------------------------------------------------------------ #
    async def _arun_guarded(self, prompt: str, options: ClaudeAgentOptions,
                            transcript_path: str | None = None,
                            wall_timeout_s: float | None = None):
        """Wrap _arun in a wall-clock limit. On timeout the coroutine is cancelled, the
        query() generator's aclose() closes the transport and kills the claude
        subprocess, and an error is raised that the caller handles as a transient
        failure (backoff and retry). wall_timeout_s overrides the limit for this call
        (e.g. long worker sessions); None uses the instance-wide value; a final
        value <= 0 means no limit."""
        timeout = (wall_timeout_s if wall_timeout_s is not None
                   else self._wall_timeout)
        if timeout and timeout > 0:
            try:
                return await asyncio.wait_for(
                    self._arun(prompt, options, transcript_path),
                    timeout=timeout)
            except asyncio.TimeoutError as e:
                raise LLMError(
                    f"agent wall-clock timeout (>{timeout:.0f}s): call cancelled") from e
        return await self._arun(prompt, options, transcript_path)

    # ------------------------------------------------------------------ #
    async def _arun(self, prompt: str, options: ClaudeAgentOptions,
                    transcript_path: str | None = None):
        tool_calls: list[str] = []
        texts: list[str] = []
        result = None
        init_count = 0
        result_count = 0
        cap = None if self._full_log else _TRANSCRIPT_BLOCK_CAP
        tf = None
        if transcript_path:                # one file per call (unique call_id) -> no lock needed
            try:
                os.makedirs(os.path.dirname(transcript_path), exist_ok=True)
                tf = open(transcript_path, "w", encoding="utf-8")
            except OSError:
                tf = None
        stream = query(prompt=prompt, options=options)
        try:
            async for msg in stream:
                if isinstance(msg, AssistantMessage):
                    for b in msg.content:
                        if isinstance(b, ToolUseBlock):
                            tool_calls.append(b.name)
                        elif isinstance(b, TextBlock):
                            texts.append(b.text)
                elif isinstance(msg, ResultMessage):
                    result = msg
                    result_count += 1
                elif (isinstance(msg, SystemMessage)
                      and getattr(msg, "subtype", None) == "init"):
                    init_count += 1
                if tf is not None:         # write and flush each message so a running call can be watched live
                    try:
                        tf.write(json.dumps(_msg_to_dict(msg, cap),
                                            ensure_ascii=False, default=str) + "\n")
                        tf.flush()
                    except Exception:
                        pass
                # The first ResultMessage is this call's answer; stop the stream at
                # once (closing the CLI). A background task finishing after the answer
                # would make the CLI start another round (a second init/result), and the
                # whole call would then be rejected as protocol contamination.
                if isinstance(msg, ResultMessage):
                    break
        finally:
            await stream.aclose()
            if tf is not None:
                tf.close()
        return result, tool_calls, texts, init_count, result_count

    def _log(self, **rec) -> None:
        if not self._log_path:
            return
        if not self._full_log:            # truncated by default to save disk; full_log=true records everything (for debugging)
            rec["system"] = rec["system"][:400]
            rec["user"] = rec["user"][-4000:]
            rec["response"] = rec["response"][:6000]
        rec["ts"] = time.strftime("%Y-%m-%d %H:%M:%S")
        with self._log_lock:
            with open(self._log_path, "a", encoding="utf-8") as f:
                f.write(json.dumps(rec, ensure_ascii=False, default=str) + "\n")
