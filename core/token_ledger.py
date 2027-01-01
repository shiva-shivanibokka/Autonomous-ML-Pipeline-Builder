"""
core.token_ledger — what each graph node actually spent.

Why this exists
---------------
This repo already makes a cost decision: `get_codegen_llm()` routes the
high-volume code-generation, feature-engineering and deployment agents to
the cheap model for each
provider (Haiku, gpt-4o-mini, llama-8b) while the planning agents get the
expensive one. That split was a guess. Nothing measured whether it saved
anything, which node dominated a run, or whether prompt caching ever hit.

So the question "where do the tokens go?" had no answer, and any answer given
would have been a reconstruction from the prompt code rather than a reading
from the run.

How it attributes
-----------------
Accounting is wrapped around the two provider factories, not added to the
seven agents. Three reasons:

  - An agent cannot forget to account. If someone adds an eighth agent
    tomorrow, it is measured the moment it calls `get_llm()`.
  - No agent has to know its own name, or that a ledger exists.
  - The alternative -- a decorator each agent applies -- is a check that
    silently stops covering new code, which is the failure this repo keeps
    finding elsewhere.

The node name comes from a ContextVar that `pipeline.graph` sets as it enters
each node. A call made outside any node is recorded under "unattributed"
rather than dropped or guessed, because a call nobody can place is a fact
worth seeing.

What it refuses to do
---------------------
If a provider returns no `usage_metadata`, the call is recorded with
`tokens=None` and counted under `calls_without_usage`. It is NOT recorded as
zero. A zero would read as "this node was free" and average into the totals as
though it had been measured; `None` reads as "nobody knows", which is the
truth. The same rule is why `cache_read_tokens` is None rather than 0 for
providers that do not report cache detail -- OpenAI and Groq do not, so a 0%
cache rate there would be an artefact of the provider, not of the prompt.
"""

from __future__ import annotations

import threading
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field
from typing import Any, Iterator, Optional

#: The graph node currently executing. `pipeline.graph` sets this; nothing else
#: should. Default names the honest answer rather than a plausible one.
_current_node: ContextVar[str] = ContextVar("current_node", default="unattributed")

UNATTRIBUTED = "unattributed"


def _count(value: Any) -> Optional[int]:
    """A token count, or None when the value is not one.

    Strict on purpose. A provider that sends `"n/a"`, a float, or a negative
    number has not reported a count, and coercing it -- `int("n/a")` raises,
    `int(10.9)` silently floors, `-500` sums into a smaller total -- turns a
    provider bug into a wrong number here. None means "not a count"; the caller
    files it as unmeasured.
    """
    if isinstance(value, bool):  # bool is an int; a flag is not a count
        return None
    if isinstance(value, int):
        return value if value >= 0 else None
    if isinstance(value, float) and value.is_integer() and value >= 0:
        return int(value)
    return None


@dataclass
class NodeSpend:
    """One graph node's running total.

    Each field tracks whether it was ever actually reported, separately. A
    provider that sends input_tokens and omits output_tokens has measured half
    a call, and saying so beats reporting the other half as zero -- which is
    what an earlier version of this class did, while its own docstring said it
    refused to.
    """

    calls: int = 0
    calls_without_usage: int = 0
    input_tokens: int = 0
    output_tokens: int = 0
    cache_read_tokens: int = 0
    cache_write_tokens: int = 0
    #: Per-field: has any call on this node actually reported this number?
    #: While False the matching total is not zero-because-none, it is unknown.
    input_seen: bool = False
    output_seen: bool = False
    cache_detail_seen: bool = False
    models: set[str] = field(default_factory=set)

    @property
    def measured_calls(self) -> int:
        return self.calls - self.calls_without_usage

    def as_dict(self) -> dict[str, Any]:
        """Serialisable form. Unknown stays None, never 0 -- per field."""
        total: Optional[int] = None
        if self.input_seen and self.output_seen:
            total = self.input_tokens + self.output_tokens
        return {
            "calls": self.calls,
            "measured_calls": self.measured_calls,
            "calls_without_usage": self.calls_without_usage,
            "input_tokens": self.input_tokens if self.input_seen else None,
            "output_tokens": self.output_tokens if self.output_seen else None,
            # None unless BOTH halves were reported: a total built from one of
            # them reads as a complete figure and is not one.
            "total_tokens": total,
            "cache_read_tokens": (
                self.cache_read_tokens if self.cache_detail_seen else None
            ),
            "cache_write_tokens": (
                self.cache_write_tokens if self.cache_detail_seen else None
            ),
            "models": sorted(self.models),
        }


class Ledger:
    """Per-node token totals for this PROCESS, not for one run.

    Said precisely because an earlier docstring said "one pipeline run" and
    that was false: `_LEDGER` is process-global, the API server runs pipelines
    concurrently in a thread pool, and nothing resets it between them. Two
    overlapping runs share these totals. `reset_ledger()` exists for tests; in
    the server there is no safe moment to call it, because another run may be
    in flight.

    Per-run attribution would mean carrying a ledger through `AgentState`. That
    is not done, and until it is, the only honest label for these numbers is
    cumulative -- which is how `api/main.py` logs them.

    Thread-safe: the training agent fans out to threads, and two sub-agents
    finishing at once must not lose a call.
    """

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._per_node: dict[str, NodeSpend] = {}

    def record(self, usage: Optional[dict], model: str = "") -> None:
        """Record one completed call against the node in context.

        NEVER raises. This runs after a paid call has already completed, in the
        same call path as the reply, so an exception here would throw away a
        result the user has been billed for. An observability layer that can
        take down the thing it observes is worse than no observability layer.
        Anything it cannot make sense of is filed as unmeasured, which is both
        true and visible.
        """
        try:
            self._record(usage, model)
        except Exception:  # noqa: BLE001 - see the docstring; must not propagate
            try:
                with self._lock:
                    spend = self._per_node.setdefault(_current_node.get(), NodeSpend())
                    spend.calls += 1
                    spend.calls_without_usage += 1
            except Exception:  # noqa: BLE001,S110 - see the record() docstring
                # Last resort. If even filing the call as unmeasured fails,
                # the alternative is raising into a path that already spent
                # the user's money. Losing one row of accounting is cheaper
                # than losing the reply it was accounting for.
                pass

    def _record(self, usage: Optional[dict], model: str = "") -> None:
        node = _current_node.get()
        with self._lock:
            spend = self._per_node.setdefault(node, NodeSpend())
            spend.calls += 1
            if model:
                spend.models.add(model)
            if not isinstance(usage, dict) or not usage:
                spend.calls_without_usage += 1
                return

            got_in = _count(usage.get("input_tokens"))
            got_out = _count(usage.get("output_tokens"))
            if got_in is None and got_out is None:
                # A usage dict that carries no usable number is no measurement.
                spend.calls_without_usage += 1
                return
            if got_in is not None:
                spend.input_tokens += got_in
                spend.input_seen = True
            if got_out is not None:
                spend.output_tokens += got_out
                spend.output_seen = True

            detail = usage.get("input_token_details")
            if isinstance(detail, dict) and detail:
                read = _count(detail.get("cache_read"))
                created = _count(detail.get("cache_creation"))
                if read is not None or created is not None:
                    spend.cache_detail_seen = True
                    spend.cache_read_tokens += read or 0
                    spend.cache_write_tokens += created or 0

    def snapshot(self) -> dict[str, dict[str, Any]]:
        with self._lock:
            return {node: s.as_dict() for node, s in sorted(self._per_node.items())}

    def totals(self) -> dict[str, Any]:
        """Run totals, with the same per-field honesty as a single node.

        A sum is reported only when EVERY node that measured anything measured
        that field. Mixing providers is the case this guards: Anthropic reports
        cache detail and OpenAI does not, so adding them would quietly count
        the OpenAI nodes as a 0% cache rate -- exactly the artefact the
        per-node code is careful to avoid, reintroduced one level up.
        """
        with self._lock:
            spends = list(self._per_node.values())

        measured = [s for s in spends if s.measured_calls]
        all_in = bool(measured) and all(s.input_seen for s in measured)
        all_out = bool(measured) and all(s.output_seen for s in measured)
        all_cache = bool(measured) and all(s.cache_detail_seen for s in measured)
        some_cache = any(s.cache_detail_seen for s in measured)

        return {
            "nodes": len(spends),
            "calls": sum(s.calls for s in spends),
            "measured_calls": sum(s.measured_calls for s in spends),
            "calls_without_usage": sum(s.calls_without_usage for s in spends),
            "input_tokens": sum(s.input_tokens for s in measured) if all_in else None,
            "output_tokens": sum(s.output_tokens for s in measured) if all_out else None,
            "total_tokens": (
                sum(s.input_tokens + s.output_tokens for s in measured)
                if (all_in and all_out)
                else None
            ),
            "cache_read_tokens": (
                sum(s.cache_read_tokens for s in measured) if all_cache else None
            ),
            #: Measured at `:208`, reported per node at `:123`, and absent from
            #: this dict until a review looked for it. Cache WRITES are the
            #: expensive half on Anthropic -- dropping them from the run total
            #: while keeping reads makes the cache look free. A measurement
            #: taken and then discarded is worse than one never taken, because
            #: the per-node rows say it exists.
            "cache_write_tokens": (
                sum(s.cache_write_tokens for s in measured) if all_cache else None
            ),
            #: True when SOME but not all nodes reported cache detail, so the
            #: Nones above mean "cannot be summed", not "no cache".
            "cache_detail_partial": bool(some_cache and not all_cache),
        }

    def table(self) -> str:
        """A short text table, for a log line or the end of a run."""
        rows = self.snapshot()
        if not rows:
            return "no LLM calls recorded"
        width = max(len(n) for n in rows)
        out = [f"{'node':<{width}}  {'calls':>5}  {'in':>8}  {'out':>8}  {'cache':>8}"]
        for node, r in rows.items():
            def cell(v: Any) -> str:
                return "   ?" if v is None else f"{v:,}"
            out.append(
                f"{node:<{width}}  {r['calls']:>5}  {cell(r['input_tokens']):>8}  "
                f"{cell(r['output_tokens']):>8}  {cell(r['cache_read_tokens']):>8}"
            )
        t = self.totals()
        unmeasured = t["calls_without_usage"]
        if unmeasured:
            out.append(
                f"({unmeasured} of {t['calls']} calls reported no usage; their "
                f"tokens are unknown, not zero)"
            )
        return "\n".join(out)


#: One ledger per process. The API server builds a fresh graph per run, so a
#: per-run ledger would need threading through state; a process-wide ledger
#: with explicit reset is honest about being process-wide.
_LEDGER = Ledger()


def get_ledger() -> Ledger:
    return _LEDGER


def reset_ledger() -> Ledger:
    """Start a new run's accounting. Returns the fresh ledger."""
    global _LEDGER
    _LEDGER = Ledger()
    return _LEDGER


@contextmanager
def attribute_to(node: str) -> Iterator[None]:
    """Attribute every LLM call made inside this block to `node`."""
    token = _current_node.set(node)
    try:
        yield
    finally:
        _current_node.reset(token)


def current_node() -> str:
    return _current_node.get()
