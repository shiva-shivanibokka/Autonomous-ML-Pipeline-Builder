"""Tests for core.token_ledger and the accounting proxy in core.providers.

The point of these is not that addition works. It is that the two things this
design could get silently wrong stay wrong-proof:

  - an unmeasured call must never read as a free one;
  - the two caveats written in the code comments must stay true of the code.

The last two tests read source rather than behaviour on purpose. They are the
cheapest way to notice that a comment has drifted from the thing it describes,
which is the failure this repo keeps finding in its own documents.
"""

from __future__ import annotations

import asyncio
import re
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from core.providers import _Accounted
from core.token_ledger import (
    UNATTRIBUTED,
    Ledger,
    attribute_to,
    current_node,
    get_ledger,
    reset_ledger,
)

REPO = Path(__file__).resolve().parents[1]

USAGE = {"input_tokens": 1000, "output_tokens": 200, "total_tokens": 1200}
USAGE_WITH_CACHE = {
    "input_tokens": 1000,
    "output_tokens": 200,
    "total_tokens": 1200,
    "input_token_details": {"cache_read": 800, "cache_creation": 0},
}


class _FakeReply:
    def __init__(self, usage=None):
        self.content = "hello"
        if usage is not None:
            self.usage_metadata = usage


class _FakeModel:
    """Stands in for ChatAnthropic / ChatOpenAI."""

    def __init__(self, usage=None):
        self._usage = usage
        self.model = "fake-model-1"
        self.calls = 0

    def invoke(self, *_a, **_k):
        self.calls += 1
        return _FakeReply(self._usage)

    async def ainvoke(self, *_a, **_k):
        self.calls += 1
        return _FakeReply(self._usage)

    def some_other_method(self):
        return "delegated"


# ── the ledger itself ────────────────────────────────────────────────────────


def test_a_call_is_attributed_to_the_node_in_context():
    led = Ledger()
    with attribute_to("evaluator"):
        led.record(USAGE, "m")
    snap = led.snapshot()
    assert list(snap) == ["evaluator"]
    assert snap["evaluator"]["input_tokens"] == 1000
    assert snap["evaluator"]["output_tokens"] == 200


def test_a_call_outside_any_node_is_named_not_dropped():
    """A call nobody can place is a fact worth seeing, not one to discard."""
    led = Ledger()
    led.record(USAGE, "m")
    assert list(led.snapshot()) == [UNATTRIBUTED]
    assert led.totals()["calls"] == 1


def test_an_unmeasured_call_reads_as_unknown_not_as_zero():
    """The whole reason this module exists. A zero would average in as data."""
    led = Ledger()
    with attribute_to("orchestrator"):
        led.record(None, "m")

    row = led.snapshot()["orchestrator"]
    assert row["calls"] == 1
    assert row["calls_without_usage"] == 1
    assert row["measured_calls"] == 0
    assert row["input_tokens"] is None, "an unmeasured call must not read as 0 tokens"
    assert row["output_tokens"] is None
    assert row["total_tokens"] is None
    assert led.totals()["total_tokens"] is None


def test_a_node_with_both_kinds_of_call_still_reports_the_measured_part():
    led = Ledger()
    with attribute_to("evaluator"):
        led.record(USAGE, "m")
        led.record(None, "m")
    row = led.snapshot()["evaluator"]
    assert row["calls"] == 2
    assert row["calls_without_usage"] == 1
    assert row["input_tokens"] == 1000


def test_cache_tokens_are_unknown_when_the_provider_does_not_say():
    """OpenAI and Groq report no cache detail. 0% cache would be an artefact."""
    led = Ledger()
    with attribute_to("code_generator"):
        led.record(USAGE, "gpt-4o-mini")
    assert led.snapshot()["code_generator"]["cache_read_tokens"] is None
    assert led.totals()["cache_read_tokens"] is None


def test_cache_tokens_are_counted_when_the_provider_does_say():
    led = Ledger()
    with attribute_to("orchestrator"):
        led.record(USAGE_WITH_CACHE, "claude-sonnet-5")
    assert led.snapshot()["orchestrator"]["cache_read_tokens"] == 800


def test_the_table_marks_unknown_cells_rather_than_printing_zero():
    led = Ledger()
    with attribute_to("orchestrator"):
        led.record(None, "m")
    table = led.table()
    assert "?" in table
    assert "reported no usage" in table
    assert "unknown, not zero" in table


def test_concurrent_records_do_not_lose_calls():
    """Two sub-agents finishing at once must both count, fully.

    The first version of this test ran 200 records across 8 threads and
    asserted on the call count. Replacing `self._lock` with
    `contextlib.nullcontext()` -- removing thread safety outright -- left it
    passing: under the GIL, `calls += 1` at that volume never actually loses
    an increment, so the test pinned nothing.

    This version widens the critical section deliberately. `_count` is patched
    to sleep, which puts a real pause between reading and writing
    `input_tokens` INSIDE the locked block. Without the lock, threads
    interleave there and the sum comes out short. Verified by mutation: with
    nullcontext this fails, with the lock it passes.
    """
    import core.token_ledger as ledger_module

    led = reset_ledger()
    real_count = ledger_module._count

    class _SlowInt(int):
        """An int whose addition is slow, from the RIGHT-hand side.

        This is the whole trick. Sleeping inside `_count` does nothing: the
        read-modify-write of `spend.input_tokens` happens after it returns and
        is over in nanoseconds. Python tries the REFLECTED operation first when
        the right operand is a subclass of the left, so `spend.input_tokens +=
        got_in` calls `_SlowInt.__radd__` -- putting the sleep between the read
        and the write, which is exactly the window the lock protects.
        """

        def __radd__(self, other):
            time.sleep(0.002)
            return int(other) + int(self)

    def _slow_count(value):
        counted = real_count(value)
        return None if counted is None else _SlowInt(counted)

    threads = 8
    per_thread = 15
    usage = {"input_tokens": 100, "output_tokens": 10}

    ledger_module._count = _slow_count
    try:
        with ThreadPoolExecutor(max_workers=threads) as pool:
            futures = []
            for _ in range(threads):

                def _work():
                    # One node on purpose: every thread contends for the same
                    # NodeSpend, which is the case the lock exists for.
                    with attribute_to("model_trainer"):
                        for _ in range(per_thread):
                            led.record(dict(usage), "fake-model")

                futures.append(pool.submit(_work))
            for fut in futures:
                fut.result()
    finally:
        ledger_module._count = real_count

    spend = led.snapshot()["model_trainer"]
    expected_calls = threads * per_thread
    assert spend["calls"] == expected_calls, (
        f"lost calls: {spend['calls']} of {expected_calls}"
    )
    assert spend["input_tokens"] == expected_calls * 100, (
        f"lost token updates: {spend['input_tokens']} of {expected_calls * 100} "
        "-- an increment was read and written by two threads at once"
    )
    assert spend["output_tokens"] == expected_calls * 10


def test_attribution_is_restored_after_the_block():
    with attribute_to("evaluator"):
        assert current_node() == "evaluator"
    assert current_node() == UNATTRIBUTED


def test_reset_starts_a_fresh_run():
    with attribute_to("orchestrator"):
        get_ledger().record(USAGE, "m")
    assert reset_ledger().totals()["calls"] == 0


# ── the proxy ────────────────────────────────────────────────────────────────


def test_the_proxy_records_without_changing_the_reply():
    led = reset_ledger()
    inner = _FakeModel(USAGE)
    model = _Accounted(inner, "fake-model-1")

    with attribute_to("data_analyst"):
        reply = model.invoke("prompt")

    assert reply.content == "hello", "the proxy must not alter the reply"
    assert inner.calls == 1, "the real model must still be called exactly once"
    assert led.snapshot()["data_analyst"]["input_tokens"] == 1000


def test_the_proxy_records_async_calls_too():
    """Driven with asyncio.run rather than pytest-asyncio.

    The marker version of this test passed only because the author's
    environment happened to carry pytest-asyncio; requirements-dev.txt pins
    pytest 8.2.2 and does not list it, so on CI the coroutine was never
    awaited and the test reported as a warning instead of a result. A test
    that silently does not run is worse than no test, and adding a dependency
    for one await is a poor trade.
    """
    led = reset_ledger()
    model = _Accounted(_FakeModel(USAGE), "fake-model-1")

    async def _go():
        with attribute_to("evaluator"):
            await model.ainvoke("prompt")

    asyncio.run(_go())
    assert led.snapshot()["evaluator"]["calls"] == 1


def test_the_proxy_delegates_everything_else():
    model = _Accounted(_FakeModel(USAGE), "fake-model-1")
    assert model.model == "fake-model-1"
    assert model.some_other_method() == "delegated"


def test_a_reply_without_usage_metadata_does_not_crash_the_call():
    """A provider that reports nothing must not take the pipeline down."""
    led = reset_ledger()
    model = _Accounted(_FakeModel(None), "fake-model-1")
    with attribute_to("orchestrator"):
        reply = model.invoke("prompt")
    assert reply.content == "hello"
    assert led.snapshot()["orchestrator"]["calls_without_usage"] == 1


# ── the two caveats, pinned against the source ───────────────────────────────


def test_model_trainer_still_makes_no_llm_calls():
    """graph.py's caveat depends on this.

    ContextVars do not cross into the threads model_trainer fans out to, so an
    LLM call added there would be filed as "unattributed" instead of under
    model_trainer. That is fine while there are none. This test is how the
    caveat stops being true out loud instead of quietly.
    """
    src = (REPO / "agents" / "model_trainer.py").read_text(encoding="utf-8")
    offenders = re.findall(r"\.invoke\(|\.ainvoke\(|get_llm\(|get_codegen_llm\(", src)
    assert not offenders, (
        "model_trainer now makes LLM calls "
        f"({sorted(set(offenders))}), which the attribution caveat in "
        "pipeline/graph.py says it does not. Either propagate the context into "
        "run_in_executor (contextvars.copy_context().run) or update the caveat."
    )


#: Paid or provider-touching calls that do NOT go through core.providers, with
#: the reason each is known and accepted. Same shape as known-fits.json: a
#: baseline, so a NEW bypass fails while the documented ones do not.
#:
#: This list exists because a review found the first entry. CLAUDE.md claimed
#: "an agent cannot forget to account", which was true only of chat calls made
#: through get_llm().
KNOWN_UNACCOUNTED = {
    "core/rag/retriever.py": (
        "builds a raw OpenAI client for embeddings (client.embeddings.create). "
        "Embeddings are not chat completions and never pass through get_llm, "
        "so the ledger does not see them. Accepted, and it is PAID: the corpus "
        "is embedded once per index build, not per request."
    ),
    "eval_sop/llm.py": (
        "CachedChat builds its own OpenAI-protocol client pointed at a local "
        "Ollama base_url with api_key='not-needed' and an on-disk cache. Free "
        "and offline by design; routing it through get_llm would give it the "
        "paid providers it exists to avoid."
    ),
    "eval_sop/bench.py": (
        "patches agents.*.get_llm with CachedChat instances, deliberately "
        "replacing the provider factory so the eval runs offline. Bypassing "
        "the proxy is the point of it."
    ),
}

#: Methods that exist on a LangChain chat model and build a new Runnable from
#: it, so a call through the result never reaches _Accounted.invoke.
#:
#: `stream`, `astream`, `batch`, `abatch` and `generate` are deliberately NOT
#: here. A compiled LangGraph has `.stream()` too, and `pipeline/runner.py`
#: uses it to stream GRAPH STATE, not model output. No regex over source can
#: tell `graph.stream(...)` from `model.stream(...)` -- they are the same
#: eight characters. Including them produced two false positives and would
#: have trained the next reader to widen the assert rather than look.
#:
#: What this test therefore does NOT cover, stated plainly: a direct
#: `model.stream(...)` / `.batch(...)` call. Nothing does that today; if
#: streaming is ever added, `_Accounted` needs a `stream` override and this
#: comment needs deleting.
_RUNNABLE_BUILDERS = (
    r"\.with_structured_output\(",
    r"\.bind_tools\(",
    r"\.with_retry\(",
    r"\.with_fallbacks\(",
    r"\.with_config\(",
    r"\.pipe\(",
)

#: Reaching a provider SDK without the factory at all. Unambiguous: nothing
#: else in this repo constructs these.
_RAW_SDK = (
    r"\bOpenAI\(",
    r"\bAnthropic\(",
    r"\banthropic\.",
    r"\bopenai\.",
)

_BUILDERS = re.compile("|".join(_RUNNABLE_BUILDERS))
_SDK = re.compile("|".join(_RAW_SDK))

#: Every folder that can make a paid call. The first version scanned four and
#: missed sandbox, eval_sop, scripts and mcp_server.
_SCANNED_FOLDERS = (
    "agents",
    "core",
    "pipeline",
    "api",
    "sandbox",
    "eval_sop",
    "scripts",
    "mcp_server",
)

#: Written with chr() so the prefixes do not terminate this file.
_PROSE_PREFIXES = ("#", chr(34) * 3, chr(39) * 3, "*", "-", ">")


def _code_lines(text: str):
    """Yield (lineno, line) for lines that are not obviously prose.

    Crude: it skips comment lines, bullet lines and lines that open a
    docstring, and it strips any text after a `#`. It does NOT track whether a
    line sits inside a multi-line docstring, which is why `_looks_quoted`
    below also checks for the pattern appearing inside quotes or backticks.
    """
    for i, raw in enumerate(text.splitlines(), start=1):
        stripped = raw.strip()
        if not stripped or stripped.startswith(_PROSE_PREFIXES):
            continue
        yield i, raw.split("#", 1)[0]


def _looks_quoted(line: str, pattern: re.Pattern) -> bool:
    """Whether every match on this line sits inside a string or backticks.

    `pipeline/graph.py` has a docstring line reading ".invoke() / .stream()".
    Prose about a method is not a call to it.
    """
    for m in pattern.finditer(line):
        before = line[: m.start()]
        if before.count("`") % 2 == 0 and before.count('"') % 2 == 0 and before.count("'") % 2 == 0:
            return False
    return True


def test_no_new_path_escapes_token_accounting():
    """Every provider call either goes through the proxy or is on the list.

    The first version scanned four folders for three patterns and exempted the
    whole of providers.py. It missed four folders, most of the
    Runnable-building methods, and -- the one that mattered -- the raw OpenAI
    client in core/rag/retriever.py that spends money on embeddings today.

    providers.py is exempt from the raw-SDK check only: constructing the real
    models is that file's job. It is still checked for Runnable builders, so
    an escape added in the file that defines the proxy stays visible.
    """
    hits: list[str] = []
    for folder in _SCANNED_FOLDERS:
        base = REPO / folder
        if not base.exists():
            continue
        for path in sorted(base.rglob("*.py")):
            rel = path.relative_to(REPO).as_posix()
            if rel in KNOWN_UNACCOUNTED:
                continue
            text = path.read_text(encoding="utf-8")
            for i, line in _code_lines(text):
                for label, pattern in (("runnable", _BUILDERS), ("raw sdk", _SDK)):
                    if label == "raw sdk" and rel == "core/providers.py":
                        continue
                    if pattern.search(line) and not _looks_quoted(line, pattern):
                        hits.append(f"{rel}:{i}  [{label}]  {line.strip()[:84]}")

    assert not hits, (
        "these reach a provider without going through core.providers' "
        "accounting proxy:\n  "
        + "\n  ".join(hits)
        + "\n\nEither route it through get_llm(), or add the file to "
        "KNOWN_UNACCOUNTED with the reason it is acceptable -- and update the "
        "'Where the tokens go' section of CLAUDE.md, which must not claim more "
        "coverage than this list allows."
    )


def test_the_known_unaccounted_list_is_not_stale():
    """A file that no longer bypasses anything should come off the list."""
    stale = []
    for rel in KNOWN_UNACCOUNTED:
        path = REPO / rel
        if not path.exists():
            stale.append(f"{rel} (file is gone)")
            continue
        text = path.read_text(encoding="utf-8")
        reaches = any(
            (_BUILDERS.search(line) and not _looks_quoted(line, _BUILDERS))
            or (_SDK.search(line) and not _looks_quoted(line, _SDK))
            or "get_llm" in line
            for _, line in _code_lines(text)
        )
        if not reaches:
            stale.append(f"{rel} (no longer bypasses accounting)")
    assert not stale, f"KNOWN_UNACCOUNTED is out of date: {stale}"


def test_every_graph_node_is_wrapped_for_attribution():
    """A node added without _attributed would spend tokens nobody can place."""
    lines = [
        ln.strip()
        for ln in (REPO / "pipeline" / "graph.py")
        .read_text(encoding="utf-8")
        .splitlines()
        if "add_node(" in ln
    ]
    assert len(lines) == 7, f"expected 7 nodes, found {len(lines)}"
    bare = [ln for ln in lines if "_attributed(" not in ln]
    assert not bare, f"these nodes are not wrapped for attribution: {bare}"


def test_the_attribution_wrapper_actually_attributes():
    """`test_every_graph_node_is_wrapped_for_attribution` reads source text.

    It asserts that each `add_node(` line mentions `_attributed(`. That is the
    call SITE. It says nothing about the wrapper doing anything: gut
    `_attributed`'s body to `return fn` and every `add_node` line still reads
    the same, the text check still passes, and every LLM call in the run lands
    in the unattributed bucket with nothing anywhere complaining.

    So the behaviour is driven here: inside the wrapper, and only inside it,
    `current_node()` is the node's own name.
    """
    from pipeline.graph import _attributed
    from core.token_ledger import current_node

    seen: list[str] = []
    wrapped = _attributed("evaluator", lambda state: seen.append(current_node()))

    outside_before = current_node()
    wrapped({})
    outside_after = current_node()

    assert seen == ["evaluator"], (
        f"the wrapper did not attribute the call; current_node() was {seen!r} "
        "inside it. Every node is wrapped and none of them is attributed."
    )
    assert outside_after == outside_before, (
        "the wrapper leaked its node name past its own block; a later call "
        "would be filed under the wrong agent"
    )


def test_a_measured_field_is_not_dropped_from_the_run_total():
    """Every per-node numeric field has to appear in `totals()`.

    `cache_write_tokens` was measured, reported per node, and silently absent
    from the run total -- so a run's cache looked free, because reads were
    summed and writes were not. Checked against the per-node dict rather than a
    hand-written list, so the next field added is covered by arriving.
    """
    ledger = Ledger()
    with attribute_to("orchestrator"):
        ledger.record(
            {
                "input_tokens": 100,
                "output_tokens": 20,
                "total_tokens": 120,
                "input_token_details": {"cache_read": 7, "cache_creation": 9},
            }
        )

    rows = ledger.snapshot()
    per_node = rows["orchestrator"]
    totals = ledger.totals()

    token_fields = {k for k in per_node if k.endswith("_tokens")}
    missing = sorted(f for f in token_fields if f not in totals)
    assert not missing, (
        f"{missing} are measured per node and never summed into the run total. "
        "A measurement taken and then discarded is worse than one never taken."
    )
    assert totals["cache_write_tokens"] == 9
    assert totals["cache_read_tokens"] == 7
