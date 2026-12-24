"""Agent session transcripts: event-stream serialization (capture side) and linking of
calls to Nodes.

The serialization test needs claude_agent_sdk (importorskip; skipped in a plain venv);
the Node tests run fully offline.
"""
import json
import os

import pytest

from bp_search.models import Node


# --------------------------------------------------------------------------- #
# 1. Event-stream serialization (agent_client._msg_to_dict / _block_to_dict)  #
# --------------------------------------------------------------------------- #
def test_msg_to_dict_serializes_blocks_with_type():
    pytest.importorskip("claude_agent_sdk")
    from claude_agent_sdk.types import (
        AssistantMessage, ResultMessage, SystemMessage, TextBlock,
        ToolResultBlock, ToolUseBlock, UserMessage,
    )
    from bp_search.llm.agent_client import _block_to_dict, _msg_to_dict

    am = AssistantMessage(
        content=[TextBlock(text="hi"),
                 ToolUseBlock(id="t1", name="check_build", input={"a": 1})],
        model="claude-sonnet-5")
    d = _msg_to_dict(am, None)
    assert d["type"] == "assistant" and d["model"] == "claude-sonnet-5"
    assert d["content"][0] == {"type": "text", "text": "hi"}
    assert d["content"][1] == {"type": "tool_use", "name": "check_build",
                               "id": "t1", "input": {"a": 1}}

    um = UserMessage(content=[ToolResultBlock(
        tool_use_id="t1", content="ok", is_error=False)])
    du = _msg_to_dict(um, None)
    assert du["type"] == "user"
    assert du["content"][0]["type"] == "tool_result"
    assert du["content"][0]["content"] == "ok"

    sm = SystemMessage(subtype="init", data={"model": "m", "tools": ["check_build"]})
    assert _msg_to_dict(sm, None) == {
        "type": "system", "subtype": "init",
        "data": {"model": "m", "tools": ["check_build"]}}

    rm = ResultMessage(subtype="success", duration_ms=3400, duration_api_ms=100,
                       is_error=False, num_turns=2, session_id="s",
                       total_cost_usd=0.05)
    dr = _msg_to_dict(rm, None)
    assert dr["type"] == "result" and dr["num_turns"] == 2
    assert dr["total_cost_usd"] == 0.05

    # The length cap truncates only large text blocks (text/thinking/tool_result);
    # tool inputs are kept unchanged
    long = _block_to_dict(TextBlock(text="x" * 100), 10)
    assert long["text"].startswith("x" * 10) and "…" in long["text"]
    tr = _block_to_dict(ToolResultBlock(tool_use_id="t", content="y" * 100), 10)
    assert tr["content"].startswith("y" * 10) and "…" in tr["content"]


# --------------------------------------------------------------------------- #
# 2. Node <-> call_id link (backward compatible with older nodes.jsonl)        #
# --------------------------------------------------------------------------- #
def test_node_llm_call_id_roundtrip():
    n = Node(spec={"a": 1}, generate_src="x", llm_call_id="call-xyz")
    d = n.to_dict()
    assert d["llm_call_id"] == "call-xyz"
    assert Node.from_dict(d).llm_call_id == "call-xyz"
    # Older records without the field -> None, no error
    old = {k: v for k, v in d.items() if k != "llm_call_id"}
    assert Node.from_dict(old).llm_call_id is None


def test_worker_picks_up_last_call_id():
    """Worker.generate reads the id of this call from client.last_call_id and stores it
    in WorkerOutput."""
    from bp_search.llm.worker import Worker
    from bp_search.models import TaskUnit

    spec = {"construction": "coset_orbit_balanced_product", "group_family": "D_m"}
    src = "def build(t):\n    return {}\n"

    class _Stub:
        last_call_id = "call-deadbeef"

        def run_role(self, **_kw):
            return json.dumps({"spec": spec, "generate_src": src, "notes": ""})

    task = TaskUnit(kind="auto_refine", level="L1", parents=[])
    out = Worker(_Stub(), model="stub").generate(task, [])
    assert out.call_id == "call-deadbeef"
