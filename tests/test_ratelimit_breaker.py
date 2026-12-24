"""Rate-limit resilience: detection of rate-limit error signatures, the dedicated exponential
backoff with RateLimitError, and the main loop's circuit-breaker cooldown logic. Fully offline:
asyncio.run and time.sleep are monkeypatched, no SDK subprocess is started.
"""
import pytest

from bp_search.llm.agent_client import _looks_rate_limited
from bp_search.llm.client import LLMError, RateLimitError
from bp_search.main_loop import SearchRun


# --------------------------------------------------------------------------- #
# Rate-limit signature detection                                              #
# --------------------------------------------------------------------------- #
def test_looks_rate_limited_signatures():
    # The contradictory result the SDK reports when it collapses a rate limit
    assert _looks_rate_limited(Exception("Claude Code returned an error result: success"))
    assert _looks_rate_limited(Exception("Error: overloaded_error"))
    assert _looks_rate_limited(Exception("HTTP 429 Too Many Requests"))
    assert _looks_rate_limited(RuntimeError("rate limit exceeded"))
    assert _looks_rate_limited(Exception("quota exceeded"))
    assert _looks_rate_limited(Exception("RESOURCE_EXHAUSTED"))
    # Gateway/server 5xx errors
    assert _looks_rate_limited(LLMError(
        "agent error (success): API Error: 503 Service Unavailable. This is a "
        "server-side issue, usually temporary"))
    assert _looks_rate_limited(Exception("API Error: 502 Bad Gateway"))
    assert _looks_rate_limited(Exception("504 Gateway Timeout"))
    assert _looks_rate_limited(Exception("Service Unavailable"))
    assert _looks_rate_limited(Exception("API Error: 529 overloaded"))
    # Not rate limits: ordinary transient or deterministic errors must not be misclassified
    assert not _looks_rate_limited(Exception("agent returned an empty result"))
    assert not _looks_rate_limited(ValueError("bad json from worker"))
    assert not _looks_rate_limited(Exception("connection reset by peer"))


# --------------------------------------------------------------------------- #
# run_role: rate limits raise RateLimitError with exponential backoff; other   #
# transient errors use linear backoff and raise plain LLMError                 #
# --------------------------------------------------------------------------- #
def _client(monkeypatch, exc, **kw):
    """Build a ClaudeAgentClient whose asyncio.run always raises exc and whose time.sleep is
    a recorder. Returns (client, sleeps, calls). The SDK is never started."""
    from bp_search.llm import agent_client as ac
    client = ac.ClaudeAgentClient(**kw)
    calls = {"n": 0}

    def fake_run(coro):
        coro.close()                # close the un-awaited coroutine to avoid a "never awaited" warning
        calls["n"] += 1
        raise exc

    sleeps = []
    monkeypatch.setattr(ac.asyncio, "run", fake_run)
    monkeypatch.setattr(ac.time, "sleep", lambda s: sleeps.append(s))
    return client, sleeps, calls


def test_run_role_rate_limit_raises_and_exponential_backoff(monkeypatch):
    client, sleeps, calls = _client(
        monkeypatch, Exception("Claude Code returned an error result: success"),
        max_attempts=3, retry_backoff_s=2.0, ratelimit_backoff_s=10.0)
    with pytest.raises(RateLimitError):
        client.run_role(system="s", user="u", model="m", role="worker")
    assert calls["n"] == 3                       # all max_attempts are used
    # Rate-limit backoff base·2^attempt: 10·2^0=10, 10·2^1=20 (no sleep after the last attempt)
    assert sleeps == [10.0, 20.0]


def test_run_role_transient_nonratelimit_linear_backoff(monkeypatch):
    client, sleeps, calls = _client(
        monkeypatch, Exception("connection reset by peer"),
        max_attempts=2, retry_backoff_s=3.0, ratelimit_backoff_s=10.0)
    with pytest.raises(LLMError) as ei:
        client.run_role(system="s", user="u", model="m", role="worker")
    assert not isinstance(ei.value, RateLimitError)   # non-rate-limit errors are not escalated
    assert sleeps == [3.0]                            # linear backoff base·(attempt+1)=3·1


def test_run_role_uses_only_explicit_mcp_and_hides_builtin_tools(monkeypatch):
    from types import SimpleNamespace

    from bp_search.llm import agent_client as ac

    captured = {}

    def fake_options(**kwargs):
        captured.update(kwargs)
        return object()

    def fake_run(coro):
        coro.close()
        return SimpleNamespace(result="{}", is_error=False), [], [], 1, 1

    monkeypatch.setattr(ac, "ClaudeAgentOptions", fake_options)
    monkeypatch.setattr(ac.asyncio, "run", fake_run)
    client = ac.ClaudeAgentClient(max_attempts=1)
    client.set_role_mcp_servers({"worker": {"qec": object()}, "none": {}})

    assert client.run_role(
        system="s", user="u", model="m", role="worker",
        allowed_tools=["mcp__qec__check_build"],
    ) == "{}"
    assert captured["strict_mcp_config"] is True
    assert captured["tools"] == []
    assert set(captured["mcp_servers"]) == {"qec"}
    assert captured["allowed_tools"] == ["mcp__qec__check_build"]
    assert "Read" in captured["disallowed_tools"]
    assert captured["permission_mode"] == "dontAsk"
    # Both modes disable auto-memory injection and session persistence, and tag the CLI with
    # the call id (used to clean up leftover processes)
    assert captured["env"] == {"CLAUDE_CODE_DISABLE_AUTO_MEMORY": "1",
                               "BP_AGENT_CALL": client.last_call_id}
    assert captured["extra_args"] == {"no-session-persistence": None}
    assert "settings" not in captured and "cwd" not in captured


def test_run_role_builtin_tools_workspace_and_path_guards(monkeypatch, tmp_path):
    import json
    import os
    from types import SimpleNamespace

    from bp_search.llm import agent_client as ac

    repo = tmp_path / "repo"
    for rel in ("bp_search/x.py", "reports/ranking.md", "runs/old/lessons.json"):
        (repo / rel).parent.mkdir(parents=True, exist_ok=True)
        (repo / rel).write_text("x", encoding="utf-8")
    run_dir = repo / "runs" / "discovery"
    run_dir.mkdir()
    (run_dir / "nodes.jsonl").write_text("", encoding="utf-8")
    monkeypatch.setattr(ac, "_REPO_ROOT", str(repo))
    home = tmp_path / "home"
    (home / ".claude" / "projects").mkdir(parents=True)
    (home / ".zsh_history").write_text("x", encoding="utf-8")
    monkeypatch.setenv("HOME", str(home))
    monkeypatch.setenv("ANTHROPIC_BASE_URL", "https://relay.example.com/v1")

    captured = {}

    def fake_options(**kwargs):
        captured.update(kwargs)
        return object()

    def fake_run(coro):
        coro.close()
        return SimpleNamespace(result="{}", is_error=False), [], [], 1, 1

    monkeypatch.setattr(ac, "ClaudeAgentOptions", fake_options)
    monkeypatch.setattr(ac.asyncio, "run", fake_run)
    client = ac.ClaudeAgentClient(max_attempts=1, builtin_tools=True,
                                  log_path=str(run_dir / "llm_calls.jsonl"))
    client.set_role_mcp_servers({"worker": {"qec": object()}, "none": {}})
    assert client.run_role(
        system="s", user="u", model="m", role="worker",
        allowed_tools=["mcp__qec__check_build"],
    ) == "{}"

    for tool in ("Bash", "Read", "Write", "Edit", "Glob", "Grep", "WebSearch", "WebFetch"):
        assert tool in captured["tools"]
        assert tool in captured["allowed_tools"]
        assert tool not in captured["disallowed_tools"]
    assert "mcp__qec__check_build" in captured["allowed_tools"]
    assert {"Task", "Agent", "SendMessage", "CronCreate"} <= set(captured["disallowed_tools"])
    assert set(captured["mcp_servers"]) == {"qec"}
    assert captured["permission_mode"] == "dontAsk"

    workspace = str(run_dir / "agent_workspace" / client.last_call_id)
    assert captured["cwd"] == workspace and os.path.isdir(workspace)
    env = captured["env"]
    assert env["PYTHONPATH"].split(os.pathsep)[0] == str(repo)
    assert env["BP_AGENT_CALL"] == client.last_call_id
    assert env["CLAUDE_CODE_DISABLE_AUTO_MEMORY"] == "1"
    # Per-call private CLI temp directory: short path (Unix sockets are limited to 108 bytes),
    # removed after the call
    assert env["CLAUDE_CODE_TMPDIR"].endswith(os.path.join("bp_agent", client.last_call_id))
    assert len(env["CLAUDE_CODE_TMPDIR"]) < 60
    assert not os.path.exists(env["CLAUDE_CODE_TMPDIR"])
    assert f"Working directory: {workspace}" in captured["system_prompt"]

    settings = json.loads(captured["settings"])
    sandbox = settings["sandbox"]
    assert sandbox["enabled"] and sandbox["failIfUnavailable"]
    assert sandbox["autoAllowBashIfSandboxed"]
    assert sandbox["allowUnsandboxedCommands"] is False
    assert sandbox["network"]["allowedDomains"] == ["*"]
    assert {"relay.example.com", "api.anthropic.com"} <= set(sandbox["network"]["deniedDomains"])

    deny = settings["permissions"]["deny"]
    rule = ac._rule_path
    assert f"Read({rule(str(home / '.claude'))}/**)" in deny
    assert f"Read({rule(str(home / '.zsh_history'))})" in deny
    assert not any(".ssh" in r for r in deny)          # no rule for paths that do not exist
    assert f"Edit({rule(str(repo / 'bp_search'))})" in deny
    assert f"Edit({rule(str(run_dir / 'nodes.jsonl'))})" in deny
    assert f"Read({rule(str(repo / 'reports'))}/**)" in deny
    assert f"Read({rule(str(repo / 'runs' / 'old'))}/**)" in deny
    assert f"Read({rule(str(repo / 'bp_search'))})" not in deny
    assert not any(workspace.replace(os.sep, "/") in r or
                   rule(str(run_dir / "agent_workspace")) + ")" in r for r in deny)


def test_check_agent_runtime_gates_sdk_version_and_sandbox_deps(monkeypatch):
    from bp_search.llm import agent_client as ac

    real_version = ac.importlib.metadata.version
    monkeypatch.setattr(ac.importlib.metadata, "version", lambda pkg: (
        "0.2.113" if pkg == "claude-agent-sdk" else real_version(pkg)))
    with pytest.raises(RuntimeError, match="0.2.113 < 0.2.160"):
        ac.check_agent_runtime(False)

    monkeypatch.setattr(ac.importlib.metadata, "version", lambda pkg: (
        "0.2.160" if pkg == "claude-agent-sdk" else real_version(pkg)))
    assert ac.check_agent_runtime(False)["sdk"] == "0.2.160"
    monkeypatch.setattr(ac.sys, "platform", "linux")
    monkeypatch.setattr(ac.shutil, "which", lambda name: None)
    assert ac.check_agent_runtime(False)["sdk"] == "0.2.160"   # no sandbox needed without built-in tools
    with pytest.raises(RuntimeError, match="bwrap"):
        ac.check_agent_runtime(True)


@pytest.mark.skipif(not __import__("os").path.isdir("/proc"), reason="needs /proc")
def test_reap_call_kills_detached_tagged_processes_only():
    import os
    import subprocess

    from bp_search.llm import agent_client as ac

    tagged = subprocess.Popen(["sleep", "60"], start_new_session=True,
                              env={**os.environ, "BP_AGENT_CALL": "call-reaptest01"})
    other = subprocess.Popen(["sleep", "60"], start_new_session=True,
                             env={**os.environ, "BP_AGENT_CALL": "call-reaptest02"})
    try:
        assert ac._tagged_pids("call-reaptest01") == [tagged.pid]
        assert ac._reap_call("call-reaptest01") == 1
        assert tagged.wait(timeout=5) is not None
        assert other.poll() is None                     # processes of other calls are untouched
        assert ac._reap_call("call-reaptest01") == 0
    finally:
        for proc in (tagged, other):
            proc.kill()
            proc.wait()


def test_watchdog_renices_and_kills_largest_only_when_memory_critical(monkeypatch):
    from bp_search.llm import agent_client as ac

    gib = 1 << 30
    rss = {101: 2 * gib, 102: 5 * gib}
    niced, killed = [], []
    monkeypatch.setattr(ac, "_tagged_pids", lambda call_id=None: list(rss))
    monkeypatch.setattr(ac, "_rss", lambda pid: rss[pid])
    monkeypatch.setattr(ac.os, "getpriority", lambda which, pid: 0)
    monkeypatch.setattr(ac.os, "setpriority", lambda which, pid, prio: niced.append((pid, prio)))
    monkeypatch.setattr(ac, "_signal_all", lambda pids, sig: killed.extend(pids))

    monkeypatch.setattr(ac, "_meminfo", lambda: (256 * gib, 40 * gib))
    assert ac._watchdog_tick() is None                  # ample memory: only lower the priority
    assert niced == [(101, ac._AGENT_NICE), (102, ac._AGENT_NICE)] and killed == []

    monkeypatch.setattr(ac, "_meminfo", lambda: (256 * gib, 3 * gib))
    assert ac._watchdog_tick() == 102 and killed == [102]

    rss.update({101: gib // 2, 102: gib // 4})          # all small: do not kill agents for memory used by others
    killed.clear()
    assert ac._watchdog_tick() is None and killed == []


def test_arun_stops_at_first_result_message(monkeypatch):
    import asyncio

    from claude_agent_sdk.types import ResultMessage, SystemMessage

    from bp_search.llm import agent_client as ac

    def result():
        return ResultMessage(subtype="success", duration_ms=1, duration_api_ms=1,
                             is_error=False, num_turns=1, session_id="s",
                             total_cost_usd=0.0, result="{}")

    closed = []

    async def fake_query(**_kwargs):
        try:
            yield SystemMessage(subtype="init", data={})
            yield result()
            # A background task finishing after the answer makes the CLI start another turn:
            # it must not be read
            yield SystemMessage(subtype="init", data={})
            yield result()
        finally:
            closed.append(True)

    monkeypatch.setattr(ac, "query", fake_query)
    client = ac.ClaudeAgentClient(max_attempts=1)
    res, _tools, _texts, inits, results = asyncio.run(client._arun("u", object()))
    assert (inits, results) == (1, 1) and res.result == "{}"
    assert closed == [True]


def test_final_text_falls_back_to_latest_text_with_json():
    from bp_search.llm import agent_client as ac

    # The session ends with a tool_use: result holds only the opening line, the JSON is in an
    # earlier assistant text
    texts = ["I'll verify the key facts first.", 'Draft:\n```json\n{"proposals": [1]}\n```',
             'Final:\n```json\n{"proposals": [2]}\n```', "Now let me double-check…"]
    text, source = ac._final_text("I'll verify the key facts first.", texts)
    assert source == "earlier_text" and '"proposals": [2]' in text
    assert ac._final_text('{"a": 1}', texts) == ('{"a": 1}', "result")
    # No JSON anywhere: fall back to the joined texts and let the caller report the error
    assert ac._final_text("", ["no json", "still none"]) == ("no json\nstill none", "result")


def test_toolless_role_gets_no_builtin_tools_and_others_see_their_limits(monkeypatch, tmp_path):
    import json
    from types import SimpleNamespace

    from bp_search.llm import agent_client as ac

    run_dir = tmp_path / "run"
    run_dir.mkdir()
    monkeypatch.setattr(ac, "_REPO_ROOT", str(tmp_path / "repo"))
    (tmp_path / "repo").mkdir()
    captured = []

    def fake_options(**kwargs):
        captured.append(kwargs)
        return object()

    def fake_run(coro):
        coro.close()
        return SimpleNamespace(result="{}", is_error=False), [], [], 1, 1

    monkeypatch.setattr(ac, "ClaudeAgentOptions", fake_options)
    monkeypatch.setattr(ac.asyncio, "run", fake_run)
    client = ac.ClaudeAgentClient(max_attempts=1, builtin_tools=True, wall_timeout_s=600.0,
                                  log_path=str(run_dir / "llm_calls.jsonl"))
    client.set_role_mcp_servers({"curator": {"qec": object()}, "none": {}})

    client.run_role(system="settle", user="u", model="m", role="curator_settle")
    settle = captured[-1]
    assert settle["tools"] == [] and "Bash" in settle["disallowed_tools"]
    assert "cwd" not in settle and "settings" not in settle
    assert settle["system_prompt"] == "settle"

    client.run_role(system="s", user="u", model="m", role="curator_summarize",
                    max_turns=40, max_budget_usd=40.0)
    summ = captured[-1]
    assert "Bash" in summ["tools"]
    assert ("Limits of this call: at most 40 turns, $40 of model usage, "
            "10 minutes wall clock") in summ["system_prompt"]
    # Full transcripts of other calls are unreadable to the agent (keeps the first council stage
    # independent and stops Grep from flooding the context)
    deny = json.loads(summ["settings"])["permissions"]["deny"]
    rule = ac._rule_path
    assert f"Read({rule(str(run_dir / 'agent_logs'))}/**)" in deny
    assert f"Read({rule(str(run_dir / 'llm_calls.jsonl'))})" in deny


# --------------------------------------------------------------------------- #
# Circuit-breaker cooldown logic (_cooldown_delay)                            #
# --------------------------------------------------------------------------- #
def test_cooldown_delay_threshold_growth_and_cap():
    f = SearchRun._cooldown_delay
    # Below the threshold -> no cooldown
    assert f(0, 4, 60.0, 900.0) == 0.0
    assert f(3, 4, 60.0, 900.0) == 0.0
    # From the threshold on, exponential growth in the excess count: base·2^over
    assert f(4, 4, 60.0, 900.0) == 60.0     # over=0
    assert f(5, 4, 60.0, 900.0) == 120.0    # over=1
    assert f(6, 4, 60.0, 900.0) == 240.0    # over=2
    assert f(7, 4, 60.0, 900.0) == 480.0    # over=3
    # Capped at cap
    assert f(8, 4, 60.0, 900.0) == 900.0    # 960 -> capped at 900
    assert f(50, 4, 60.0, 900.0) == 900.0
    # threshold<=0 disables the breaker
    assert f(100, 0, 60.0, 900.0) == 0.0


@pytest.mark.skipif(not __import__("os").path.isdir("/proc"), reason="needs /proc")
def test_close_kills_inflight_call_and_refuses_new_ones(monkeypatch):
    """Shutdown close() kills the CLI process of an in-flight call (without backoff retries) and
    refuses all later calls."""
    import os
    import subprocess
    import threading

    from bp_search.llm import agent_client as ac

    client = ac.ClaudeAgentClient(max_attempts=3, transcript=False)
    started = threading.Event()
    calls = {"n": 0}

    def fake_run(coro):             # a hung CLI: a child process tagged with this call, returns only when killed
        coro.close()
        calls["n"] += 1
        proc = subprocess.Popen(["sleep", "60"], start_new_session=True, env={
            **os.environ, "BP_AGENT_CALL": client.last_call_id})
        started.set()
        proc.wait()
        raise Exception("Claude Code process exited with code -15")

    monkeypatch.setattr(ac.asyncio, "run", fake_run)
    errors = []

    def call():
        try:
            client.run_role(system="s", user="u", model="m", role="researcher_decoding")
        except LLMError as e:
            errors.append(str(e))

    t = threading.Thread(target=call)
    t.start()
    assert started.wait(timeout=10)
    assert client.close() == 1
    t.join(timeout=10)
    assert not t.is_alive()
    assert calls["n"] == 1 and "agent client closed" in errors[0]
    with pytest.raises(LLMError, match="agent client closed"):
        client.run_role(system="s", user="u", model="m", role="worker")
    assert calls["n"] == 1
