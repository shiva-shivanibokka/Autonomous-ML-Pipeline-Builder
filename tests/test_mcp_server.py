"""Tests for the stdio MCP server.

Two of these are design guards rather than behaviour tests: that every tool
stays read-only, and that no tool appears which starts a paid run. Both are
claims the server's own docstring makes, and both are the kind of claim that
quietly stops being true when someone adds a convenience tool.
"""

from __future__ import annotations

import ast
import json
import subprocess
import sys
from pathlib import Path

from mcp_server import server as srv

REPO = Path(__file__).resolve().parents[1]


def _drive(*requests: dict) -> list[dict]:
    """Run the server as a real subprocess over stdio and collect replies."""
    stdin = "\n".join(json.dumps(r) for r in requests) + "\n"
    proc = subprocess.run(
        [sys.executable, "-I", str(REPO / "mcp_server" / "server.py")],
        input=stdin,
        capture_output=True,
        text=True,
        timeout=240,
        cwd=str(REPO),
    )
    assert proc.returncode == 0, f"server exited {proc.returncode}: {proc.stderr[:400]}"
    return [json.loads(ln) for ln in proc.stdout.splitlines() if ln.strip()]


# ── protocol ─────────────────────────────────────────────────────────────────


def test_initialize_reports_protocol_and_server_info():
    (reply,) = _drive({"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {}})
    assert reply["id"] == 1
    assert reply["result"]["protocolVersion"] == srv.PROTOCOL_VERSION
    assert reply["result"]["serverInfo"]["name"] == "ml-pipeline-builder"
    assert "tools" in reply["result"]["capabilities"]


def test_a_notification_gets_no_reply():
    """A notification has no id, so a reply would be unroutable."""
    replies = _drive(
        {"jsonrpc": "2.0", "id": 1, "method": "initialize", "params": {}},
        {"jsonrpc": "2.0", "method": "notifications/initialized"},
        {"jsonrpc": "2.0", "id": 2, "method": "ping"},
    )
    assert [r["id"] for r in replies] == [1, 2], "the notification was answered"


def test_a_malformed_frame_is_a_parse_error_with_a_null_id():
    proc = subprocess.run(
        [sys.executable, "-I", str(REPO / "mcp_server" / "server.py")],
        input="this is not json\n",
        capture_output=True,
        text=True,
        timeout=240,
        cwd=str(REPO),
    )
    reply = json.loads(proc.stdout.strip())
    assert reply["error"]["code"] == -32700
    assert reply["id"] is None, "the id is unknowable when the frame did not parse"


def test_a_malformed_frame_does_not_stop_the_server():
    replies = _drive(
        {"jsonrpc": "2.0", "id": 1, "method": "ping"},
    )
    assert replies  # sanity
    proc = subprocess.run(
        [sys.executable, "-I", str(REPO / "mcp_server" / "server.py")],
        input='garbage\n{"jsonrpc":"2.0","id":9,"method":"ping"}\n',
        capture_output=True,
        text=True,
        timeout=240,
        cwd=str(REPO),
    )
    ids = [json.loads(ln)["id"] for ln in proc.stdout.splitlines() if ln.strip()]
    assert 9 in ids, "the server stopped after a bad frame"


def test_an_unknown_method_with_an_id_is_method_not_found():
    (reply,) = _drive({"jsonrpc": "2.0", "id": 7, "method": "frobnicate"})
    assert reply["error"]["code"] == -32601


# ── tools ────────────────────────────────────────────────────────────────────


def test_tools_list_returns_every_tool_with_a_schema():
    (reply,) = _drive({"jsonrpc": "2.0", "id": 1, "method": "tools/list"})
    tools = reply["result"]["tools"]
    assert {t["name"] for t in tools} == set(srv.TOOLS)
    for t in tools:
        assert t["description"].strip(), f"{t['name']} has no description"
        assert t["inputSchema"]["type"] == "object"


def test_a_real_tool_call_over_stdio_returns_both_shapes():
    """The happy path, driven as a client would drive it.

    Nothing covered this before: _drive was used only for initialize, ping,
    tools/list and the three error cases. Deleting `structuredContent` from
    _call_tool's return broke no test at all, so the dual-shape contract a
    client depends on was entirely unpinned.
    """
    (reply,) = _drive(
        {
            "jsonrpc": "2.0",
            "id": 7,
            "method": "tools/call",
            "params": {"name": "get_leakage_report", "arguments": {}},
        }
    )
    assert reply["id"] == 7
    result = reply["result"]
    assert result.get("isError") is not True, result

    # Both shapes, not one: text for a model to read, structured for code.
    assert result["content"], "a tool result must carry readable content"
    assert result["content"][0]["type"] == "text"
    assert "structuredContent" in result, (
        "the structured payload is the half a client parses; text alone makes "
        "every caller re-parse prose"
    )

    structured = result["structuredContent"]
    assert structured["fits_in_product_code"] >= 1
    # The text half must carry the same facts, not a summary of them.
    assert "fits_in_product_code" in result["content"][0]["text"]


def test_the_leakage_tool_agrees_with_the_hook_that_guards_the_rule():
    """Same scanner, same keys -- so the two sets can be compared, not counted.

    This test exists because the first version of the tool used a regex for
    ".fit(" and reported three hits: two were the words ".fit()" inside a
    prompt string and a docstring, and the third was the one real fit it
    happened to catch. known-fits.json also holds three keys -- three
    different ones. The counts matched and the sets were disjoint, so reading
    one against the other produced a confident all-clear.
    """
    (reply,) = _drive(
        {
            "jsonrpc": "2.0",
            "id": 1,
            "method": "tools/call",
            "params": {"name": "get_leakage_report", "arguments": {}},
        }
    )
    structured = reply["result"]["structuredContent"]

    known = json.loads(
        (REPO / ".claude" / "hooks" / "known-fits.json").read_text(encoding="utf-8")
    )
    allowed = set(known.get("allowed", {}))
    reported = {f["key"] for f in structured["fits"]}

    assert reported == allowed, (
        "the tool and known-fits.json disagree about which fits exist.\n"
        f"  only the tool reports: {sorted(reported - allowed)}\n"
        f"  only the file lists:   {sorted(allowed - reported)}"
    )
    assert structured["without_a_reason_on_record"] == []
    assert structured["listed_but_no_longer_in_the_code"] == []


def test_every_tool_is_read_only():
    """The server's docstring claims this. If it stops being true, say so."""
    not_read_only = [
        name
        for name, spec in srv.TOOLS.items()
        if not spec["annotations"].get("readOnlyHint")
    ]
    assert not not_read_only, (
        f"{not_read_only} are not marked read-only. The server's docstring says "
        "every tool is safe and that nothing needs a confirmation argument. "
        "Either revise that reasoning or mark the tool honestly."
    )


def test_no_tool_starts_a_paid_run():
    """The deliberate exclusion, pinned -- by what the server CAN reach.

    Starting a run trains models and calls paid APIs. MCP gives this server no
    way to ask a human first, so starting stays on the HTTP API where a person
    is pressing the button.

    An earlier version of this test searched tool NAMES for the substrings
    "start", "train", "deploy" and "launch". A tool named `execute_pipeline`
    contains none of them and would have passed. It tested the naming
    convention, not the property -- and the property is that this module has no
    way to begin a run at all.

    So: the server imports only the run store and the token ledger. Neither can
    start anything. If an import of `agents` or of the graph appears here, the
    capability exists whatever the tool is called, and that is the moment to
    look.
    """
    source = (REPO / "mcp_server" / "server.py").read_text(encoding="utf-8")
    tree = ast.parse(source)
    imported: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.ImportFrom) and node.module:
            imported.add(node.module)
        elif isinstance(node, ast.Import):
            imported.update(a.name for a in node.names)
    reachable = sorted(
        m
        for m in imported
        if m.split(".")[0] in {"agents", "graph"} or m.endswith("graph")
    )
    assert not reachable, (
        f"mcp_server.server imports {reachable}. A tool call cannot ask a human "
        "for permission to spend money; keep starting on the HTTP API."
    )

    # And every tool says so in the one field a client reads.
    not_declared = sorted(
        name
        for name, spec in srv.TOOLS.items()
        if spec["annotations"].get("readOnlyHint") is not True
    )
    assert not not_declared, (
        f"{not_declared} do not declare readOnlyHint. A client that trusts the "
        "annotation would be trusting nothing."
    )


def test_an_unknown_tool_is_a_tool_error_not_a_protocol_error():
    """The model should see it and choose again, not have the call fail under it."""
    (reply,) = _drive(
        {
            "jsonrpc": "2.0",
            "id": 1,
            "method": "tools/call",
            "params": {"name": "nope", "arguments": {}},
        }
    )
    assert "error" not in reply, "an unknown tool must not be a JSON-RPC error"
    assert reply["result"]["isError"] is True
    assert "Available" in reply["result"]["content"][0]["text"]


def test_bad_arguments_are_reported_not_raised():
    (reply,) = _drive(
        {
            "jsonrpc": "2.0",
            "id": 1,
            "method": "tools/call",
            "params": {"name": "get_run_status", "arguments": {"wrong": 1}},
        }
    )
    assert reply["result"]["isError"] is True
    assert "Bad arguments" in reply["result"]["content"][0]["text"]


def test_a_handler_that_raises_does_not_kill_the_server(monkeypatch):
    def boom():
        raise RuntimeError("deliberate")

    monkeypatch.setitem(srv.TOOLS["get_token_spend"], "handler", boom)
    out = srv._call_tool({"name": "get_token_spend", "arguments": {}})
    assert out["isError"] is True
    assert "deliberate" in out["content"][0]["text"]


def test_an_unknown_run_says_it_cannot_tell_expired_from_unknown():
    out = srv._get_run_status("definitely-not-a-run-id")
    assert out["found"] is False
    assert "swept" in out["note"]


def test_get_run_result_always_carries_the_selection_basis():
    """A winner without its basis is two different facts wearing one sentence."""
    out = srv._get_run_result("definitely-not-a-run-id")
    assert "found" in out

    class _FakeStore:
        def get(self, _id):
            return {
                "status": "complete",
                "state": {
                    "evaluation_result": {
                        "winner_model": "xgboost",
                        "ranking": ["xgboost", "rf"],
                        "primary_metric": "f1_weighted",
                        "selection_basis": "holdout",
                    }
                },
            }

    srv._store = _FakeStore()
    try:
        out = srv._get_run_result("r1")
    finally:
        srv._store = None

    assert out["winner_model"] == "xgboost"
    assert out["selection_basis"] == "holdout"
    assert "test split" in out["selection_basis_means"].lower(), (
        "a holdout-selected winner must say so in words, not just in a code"
    )


def test_the_leakage_report_reads_the_reasons_on_record():
    """Every fit reported must carry the reason recorded for it.

    The old assertion was `fits_in_product_code >= 1` plus "the file loaded".
    Both held while the tool was reporting two prose mentions and one real
    fit, none of whose keys matched the file. Asserting on the pairing is the
    only version of this test that could have failed then.
    """
    out = srv._get_leakage_report()
    assert out["fits_in_product_code"] >= 1
    assert out["fits"], "no fits reported at all"
    for fit in out["fits"]:
        assert fit["reason"], (
            f"{fit['key']} is reported with no reason on record -- either it "
            "is a new fit that needs reviewing, or the key shape has drifted "
            "from known-fits.json"
        )
    assert "not proof" in out["note"]


def test_the_token_spend_tool_states_its_own_scope():
    """Process-scoped. Saying so beats letting a caller assume otherwise."""
    out = srv._get_token_spend()
    assert "this server process only" in out["scope"]
    assert "per_node" in out and "totals" in out


def test_list_runs_clamps_a_silly_limit():
    assert _list_runs_limit(0) >= 1
    assert _list_runs_limit(10_000) <= 100


def _list_runs_limit(limit: int) -> int:
    class _Counting:
        def __init__(self):
            self.seen = None

        def list_recent(self, n):
            self.seen = n
            return []

    store = _Counting()
    srv._store = store
    try:
        srv._list_runs(limit)
    finally:
        srv._store = None
    return store.seen
