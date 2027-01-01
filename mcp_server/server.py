"""A stdio MCP server over this pipeline's run history.

Hand-rolled JSON-RPC 2.0 on stdin/stdout, no SDK. The repo already depends on
LangChain, LangGraph, sklearn, FastAPI and MLflow; an MCP SDK would be a sixth
framework for roughly 150 lines of protocol, and the protocol is small enough
to read in one sitting. The trade is deliberate: no SDK means no SDK bug
surface and no version pin, at the cost of writing the framing by hand.

WHAT IS NOT HERE, AND WHY
-------------------------
There is no `start_pipeline` tool. The pipeline trains models, calls paid APIs
and takes minutes, and a tool call is the wrong shape for all three:

  - a tool call that bills the user is a tool call that should have asked a
    human, and MCP has no way for this server to ask;
  - a tool that returns after several minutes reads as a hang to the caller;
  - an agent retrying a timed-out call would start a second paid run.

Starting a run stays on the HTTP API, where a person is on the other end of the
button. Every tool below is read-only in the sense that matters -- none of
them starts work, spends money, or changes a run -- which is why `readOnlyHint`
is true on all five.

One honest caveat, because "read-only" invites the reader to stop thinking:
opening the run store calls `RunStore._init()`, which runs
`CREATE TABLE IF NOT EXISTS`, so the first `list_runs` on a fresh checkout
creates `runs.db` where none existed. No read path sweeps -- `_sweep()` is
reached only from `create()`, which no tool here calls -- so nothing is ever
deleted. But a tool that writes a file is not literally read-only, and saying
"a server whose every tool is safe is a server nobody has to think about"
while one of them creates a database was the kind of round-number confidence
this repo exists to distrust.

WHAT IT DELIBERATELY SURFACES
-----------------------------
`get_run_result` always returns `selection_basis` alongside the winner, and
says in its own description what the two values mean. Above 50,000 training
rows this pipeline skips cross-validation and picks the winner on the holdout
set; "model X won" is the same sentence either way. An agent reading results
through this server cannot quote a winner without being handed how it was
chosen -- the one thing a caller would otherwise have to know to ask for.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any, Callable

REPO = Path(__file__).resolve().parents[1]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from core.store import RunStore  # noqa: E402
from core.token_ledger import get_ledger  # noqa: E402

PROTOCOL_VERSION = "2025-06-18"
SERVER_INFO = {"name": "ml-pipeline-builder", "version": "1.0.0"}

_store: RunStore | None = None


def store() -> RunStore:
    global _store
    if _store is None:
        _store = RunStore(REPO / "runs.db")
    return _store


# ── tools ────────────────────────────────────────────────────────────────────


def _list_runs(limit: int = 20) -> dict:
    limit = max(1, min(int(limit), 100))
    runs = store().list_recent(limit)
    return {"count": len(runs), "runs": runs}


def _get_run_status(pipeline_id: str) -> dict:
    record = store().get(pipeline_id)
    if record is None:
        # Not an error with a stack trace -- a fact the caller can act on. The
        # store sweeps runs after 24h, so "gone" and "never existed" look the
        # same from here, and saying so is better than implying it never ran.
        return {
            "pipeline_id": pipeline_id,
            "found": False,
            "note": (
                "No run with that id. Rows older than 24 hours are swept when "
                "the NEXT run is created, not on a timer, so an id older than "
                "that may still resolve if the server has been idle. "
                "so this is either an unknown id or an expired one; this server "
                "cannot tell which."
            ),
        }
    state = record.get("state") or {}
    return {
        "pipeline_id": pipeline_id,
        "found": True,
        "status": record.get("status"),
        "current_step": state.get("current_step", "pending"),
        "error": record.get("error"),
        "log_count": len(state.get("logs") or []),
    }


def _get_run_result(pipeline_id: str) -> dict:
    record = store().get(pipeline_id)
    if record is None:
        return {"pipeline_id": pipeline_id, "found": False}
    state = record.get("state") or {}
    ev = state.get("evaluation_result") or {}
    basis = ev.get("selection_basis")
    return {
        "pipeline_id": pipeline_id,
        "found": True,
        "status": record.get("status"),
        "winner_model": ev.get("winner_model"),
        "ranking": ev.get("ranking"),
        "primary_metric": ev.get("primary_metric"),
        "selection_basis": basis,
        "selection_basis_means": {
            "cv": "ranked on cross-validation over the training split",
            "holdout": (
                "ranked on the TEST split, because cross-validation was skipped "
                "(over 50,000 training rows). The winner was chosen using data "
                "it was then scored on."
            ),
        }.get(basis, "not recorded for this run"),
        "comparison_table": ev.get("comparison_table"),
        "bias_warnings": ev.get("bias_warnings"),
    }


def _get_token_spend() -> dict:
    """Per-node token spend for this process.

    Note the scope in the reply rather than leaving the caller to assume: the
    ledger is process-wide, so over stdio it reflects THIS server process,
    which makes no LLM calls at all. It is useful when the server is imported
    alongside a pipeline run, and honest about reading empty otherwise.
    """
    ledger = get_ledger()
    return {
        "scope": (
            "this server process only. The MCP server makes no LLM calls, so "
            "this reads empty unless a pipeline ran in the same process."
        ),
        "per_node": ledger.snapshot(),
        "totals": ledger.totals(),
        "table": ledger.table(),
    }


def _load_fit_scanner():
    """Import the AST fit-scanner the PostToolUse hook already uses.

    Loaded by path because the hooks directory is not a package. Importing it
    rather than re-implementing it is the whole point: the first version of
    this tool used a regex for a literal ".fit(" and was wrong twice over: it
    matched `.fit()` written in prose inside a prompt string and a docstring,
    and it could not match a `.fit_transform(` call at all, so it missed the
    `core/rag/retriever.py` site that has a reason on record.

    Both the regex and the reasons file happened to hold three entries, so the
    tool's own invitation to read the count against the reasons produced a
    confident all-clear over two disjoint sets. A wrong count that disagrees
    gets noticed; a wrong count that agrees does not.
    """
    import importlib.util

    hook = REPO / ".claude" / "hooks" / "new-fits-need-a-reason.py"
    spec = importlib.util.spec_from_file_location("_fit_scanner", hook)
    if spec is None or spec.loader is None:
        return None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _get_leakage_report() -> dict:
    """Every fitting call in product code, against the reasons on record.

    Uses the same AST scanner and the same key shape as the hook that guards
    the rule, so the keys here can be compared with known-fits.json directly
    instead of by eye.
    """
    scanner = _load_fit_scanner()
    if scanner is None:
        return {
            "error": "could not load .claude/hooks/new-fits-need-a-reason.py",
            "note": "Without the scanner this tool would have to guess. It does not.",
        }

    known_path = REPO / ".claude" / "hooks" / "known-fits.json"
    try:
        known = json.loads(known_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        known = None
    allowed = (known or {}).get("allowed", {}) if isinstance(known, dict) else {}

    unreadable: list[str] = []
    found: dict[str, list[int]] = {}
    for folder in scanner.WATCHED:
        base = REPO / folder
        if not base.exists():
            continue
        for path in sorted(base.rglob("*.py")):
            for key, lines in scanner.fits_in(path, REPO, unreadable).items():
                found.setdefault(key, []).extend(lines)

    unexplained = sorted(k for k in found if k not in allowed)
    stale = sorted(k for k in allowed if k not in found)

    # The hook's own predicate, imported rather than re-derived. This tool had
    # every line number in its payload and never compared their length, so it
    # reported a clean bill on a second fit added inside a blessed scope --
    # which is the exact case the hook refuses the edit for. An agent asking
    # this tool got "nothing to see" about something it had just been blocked
    # on, and nothing reconciled the two answers.
    if not hasattr(scanner, "multi_site_blessed"):
        return {
            "error": (
                "the fit scanner has no multi_site_blessed(); this tool will "
                "not answer about leakage with half the hook's rule"
            ),
            "note": "Restore it in .claude/hooks/new-fits-need-a-reason.py.",
        }
    multi = scanner.multi_site_blessed(found, allowed)

    return {
        "fits_in_product_code": len(found),
        "fits": [
            {"key": k, "lines": sorted(v), "reason": allowed.get(k)}
            for k, v in sorted(found.items())
        ],
        "without_a_reason_on_record": unexplained,
        "blessed_but_now_more_than_one_call_site": [
            {"key": k, "lines": v, "reason_written_about_one_fit": allowed.get(k)}
            for k, v in sorted(multi.items())
        ],
        "listed_but_no_longer_in_the_code": stale,
        "unreadable_files": unreadable,
        "folders_scanned": list(scanner.WATCHED),
        "note": (
            "A fit with no reason on record is not proof of a leak, and a reason "
            "on record is not proof there is none. Read it against ADR 0002. "
            "Keys match known-fits.json exactly, so the two sets can be compared "
            "rather than counted. blessed_but_now_more_than_one_call_site is the "
            "same rule the PostToolUse hook blocks on, imported from it: a "
            "non-empty list there means an edit would be refused, so this tool "
            "and that hook cannot disagree."
        ),
    }


TOOLS: dict[str, dict[str, Any]] = {
    "list_runs": {
        "handler": _list_runs,
        "description": (
            "Recent pipeline runs, newest first: id, status and timestamps. "
            "Does not return run payloads, which carry fitted models and whole "
            "dataframes. Use get_run_status or get_run_result for one run."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "limit": {
                    "type": "integer",
                    "description": "How many runs to return, 1-100. Default 20.",
                    "minimum": 1,
                    "maximum": 100,
                }
            },
        },
        "annotations": {"readOnlyHint": True, "idempotentHint": True},
    },
    "get_run_status": {
        "handler": _get_run_status,
        "description": (
            "Current status of one run: which agent is executing, any error, "
            "and how many log lines it has produced. Returns found=false for an "
            "unknown or expired id (rows over 24 hours old are swept when the "
            "next run is created, not on a timer)."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "pipeline_id": {
                    "type": "string",
                    "description": "The id returned when the run was started.",
                }
            },
            "required": ["pipeline_id"],
        },
        "annotations": {"readOnlyHint": True, "idempotentHint": True},
    },
    "get_run_result": {
        "handler": _get_run_result,
        "description": (
            "The outcome of a finished run: winning model, ranking, the metric "
            "it was ranked on, and selection_basis. selection_basis is "
            "'cv' (ranked on cross-validation over the training split) or "
            "'holdout' (cross-validation was skipped above 50,000 rows, so the "
            "winner was picked on the test split). Quote a winner only together "
            "with its basis -- the two cases read identically otherwise."
        ),
        "inputSchema": {
            "type": "object",
            "properties": {
                "pipeline_id": {"type": "string", "description": "The run's id."}
            },
            "required": ["pipeline_id"],
        },
        "annotations": {"readOnlyHint": True, "idempotentHint": True},
    },
    "get_token_spend": {
        "handler": _get_token_spend,
        "description": (
            "Per-graph-node token spend recorded by core.token_ledger. Nodes "
            "whose calls reported no usage show null rather than 0, so an "
            "unmeasured node cannot be mistaken for a free one. Process-scoped: "
            "reads empty unless a pipeline ran in this process."
        ),
        "inputSchema": {"type": "object", "properties": {}},
        "annotations": {"readOnlyHint": True, "idempotentHint": True},
    },
    "get_leakage_report": {
        "handler": _get_leakage_report,
        "description": (
            "Every `.fit(` in product code with its location, alongside the "
            "reasons recorded in .claude/hooks/known-fits.json. An inventory to "
            "read against ADR 0002, not a verdict on whether the rule holds."
        ),
        "inputSchema": {"type": "object", "properties": {}},
        "annotations": {"readOnlyHint": True, "idempotentHint": True},
    },
}


# ── JSON-RPC framing ─────────────────────────────────────────────────────────


def _result(request_id: Any, payload: dict) -> dict:
    return {"jsonrpc": "2.0", "id": request_id, "result": payload}


def _error(request_id: Any, code: int, message: str) -> dict:
    return {"jsonrpc": "2.0", "id": request_id, "error": {"code": code, "message": message}}


def _tool_list() -> dict:
    return {
        "tools": [
            {
                "name": name,
                "description": spec["description"],
                "inputSchema": spec["inputSchema"],
                "annotations": spec["annotations"],
            }
            for name, spec in TOOLS.items()
        ]
    }


def _call_tool(params: dict) -> dict:
    name = params.get("name")
    spec = TOOLS.get(name or "")
    if spec is None:
        # A tool error, not a protocol error: the model should see it and pick
        # another tool rather than the call failing underneath it.
        return {
            "content": [
                {
                    "type": "text",
                    "text": f"No tool named {name!r}. Available: "
                    f"{', '.join(sorted(TOOLS))}.",
                }
            ],
            "isError": True,
        }
    # `or {}` rather than a None check turned an EMPTY wrong type into an
    # empty right one: `"arguments": []` is falsy, so it became `{}` and the
    # tool ran as if no arguments had been sent. A wrong type is worth saying
    # out loud whether or not it happens to be empty.
    args = params.get("arguments")
    if args is None:
        args = {}
    if not isinstance(args, dict):
        return {
            "content": [
                {
                    "type": "text",
                    "text": f"Bad arguments for {name}: expected an object, got "
                    f"{type(args).__name__}.",
                }
            ],
            "isError": True,
        }
    handler: Callable[..., dict] = spec["handler"]
    try:
        payload = handler(**args)
    except TypeError as exc:
        return {
            "content": [
                {"type": "text", "text": f"Bad arguments for {name}: {exc}"}
            ],
            "isError": True,
        }
    except Exception as exc:  # noqa: BLE001 - a tool must not kill the server
        return {
            "content": [{"type": "text", "text": f"{name} failed: {exc}"}],
            "isError": True,
        }
    text = json.dumps(payload, indent=2, default=str)
    return {"content": [{"type": "text", "text": text}], "structuredContent": payload}


def handle(request: dict) -> dict | None:
    """Return the reply for one request, or None for a notification.

    The id check comes FIRST, before any dispatch. An earlier version
    dispatched on `method` and only checked for a missing id at the end, so a
    notification naming a known method was answered with `{"id": null, ...}` --
    which JSON-RPC forbids ("The Server MUST NOT reply to a Notification") and
    which a client cannot route. Worse, `tools/call` sent as a notification
    ran the tool and then replied. Read-only tools made that harmless here;
    the ordering was wrong regardless, and would not have stayed harmless.
    """
    method = request.get("method")
    request_id = request.get("id")
    params = request.get("params")
    if params is None:
        params = {}

    if request_id is None:
        # A notification. Nothing to reply to, and nothing is dispatched: the
        # only notifications this server expects are lifecycle ones that need
        # no work. A notification that names a real method is a client bug,
        # and silently doing the work would hide it.
        return None

    if method == "initialize":
        return _result(
            request_id,
            {
                "protocolVersion": PROTOCOL_VERSION,
                "capabilities": {"tools": {"listChanged": False}},
                "serverInfo": SERVER_INFO,
            },
        )
    if method == "tools/list":
        return _result(request_id, _tool_list())
    if method == "tools/call":
        # JSON-RPC allows `params` to be an ARRAY. This read it as an object
        # unconditionally, so `"params": []` raised AttributeError out of
        # `handle`, out of the read loop, and killed the process: the next
        # `ping` on the same stdin got no reply at all, and a client waiting
        # on it waits forever. Measured -- exit 1, zero replies after.
        if not isinstance(params, dict):
            return _error(
                request_id,
                -32602,
                f"Invalid params: tools/call takes an object, got "
                f"{type(params).__name__}",
            )
        return _result(request_id, _call_tool(params))
    if method == "ping":
        return _result(request_id, {})
    return _error(request_id, -32601, f"Method not found: {method}")


def main() -> int:
    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        try:
            request = json.loads(line)
        except json.JSONDecodeError:
            # -32700 with a null id, per JSON-RPC: the id is unknowable when
            # the frame did not parse, and inventing one is worse than null.
            print(json.dumps(_error(None, -32700, "Parse error")), flush=True)
            continue
        if not isinstance(request, dict):
            print(json.dumps(_error(None, -32600, "Invalid Request")), flush=True)
            continue
        try:
            reply = handle(request)
        except Exception as exc:  # noqa: BLE001
            # A tool must not kill the server, and neither must the dispatcher.
            # `_call_tool` already had this guard; `handle` did not, so a
            # malformed frame that got past the shape checks took the whole
            # process down and every later request on this stdin with it.
            # Failing one request is recoverable; failing silently forever is
            # not.
            reply = _error(
                request.get("id"), -32603, f"Internal error: {type(exc).__name__}: {exc}"
            )
        if reply is not None:
            print(json.dumps(reply, default=str), flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
