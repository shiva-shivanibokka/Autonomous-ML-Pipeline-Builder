# Working on this repo with an AI harness

What the harness caught, what it missed, and what had to be checked by hand.
Episodes are dated and specific; none of them is a general observation about AI
coding. The point of keeping it is that the misses are more instructive than
the hits, and they are the ones nobody writes down.

## Where it runs

The Python backend and the Next.js console are both worked on in **VS Code**,
with **Claude Code** driving multi-file changes from the terminal. The
project-root `CLAUDE.md` is the instruction file, `.claude/hooks/` holds the
guards, and `.claude/skills/` holds the two procedures worth repeating. The sibling `inline-fim` plugin targets JetBrains IDEs, but it is written in
VS Code too: the only JetBrains IDE involved there is the sandbox IntelliJ that
`./gradlew runIde` downloads and launches to exercise the plugin. No JetBrains
IDE is used as an editor, on that repo or this one.

## 2026-12-31 — the repo's own guard caught a stale number before a human did

Adding the token ledger brought 17 new tests. `tests/test_doc_claims.py`
immediately failed: `README.md` (three places), `CLAUDE.md` and
`check-the-leakage-rule/SKILL.md` all still said **116 tests**, and the suite
now collected **133**. The MCP server's 16 took it to **149**, and the repairs
below to **152** — each step caught by the same test.

(An earlier draft of this paragraph said "33 new tests ... now collected 133".
33 is the two files combined and 133 is the milestone after the first; both
numbers were real, in a sentence that could not be true. Worth leaving on the
record in a document about getting numbers wrong.)

Nothing else would have caught that. The numbers were not wrong when written,
they were wrong *afterwards*, and a document that was right last month reads
exactly like one that is right now. A reviewer skims "116 automated tests" and
moves on, because there is nothing about the sentence to doubt.

That test is the cheapest thing in the repo and it has now paid for itself
twice. The pattern worth copying is not "test the docs" but **make a document's
claim executable wherever it is a number**.

## 2026-12-31 — a guard I wrote passed when it should have failed

The new `test_every_graph_node_is_wrapped_for_attribution` was meant to fail if
a graph node were added without the attribution wrapper. First version:

```python
bare = re.findall(r'add_node\(\s*"([a-z_]+)"\s*,\s*(?!_attributed)', src)
assert not bare
```

It reported all seven nodes as unwrapped, when all seven were wrapped. `\s*`
matched zero characters so that the negative lookahead could succeed against
the space before `_attributed`. The regex was never going to work in either
direction: it would have reported a violation forever, and once someone
"fixed" it by loosening the assert it would have reported none forever.

It was only caught because the guard was run against code already known to be
correct. A guard that has never been shown to go green on good input and red on
bad input is not a guard; it is a line in a test file. The replacement checks
line-by-line for `_attributed(` and was then verified both ways: it passes on
the real graph, and fails when one node is deliberately unwrapped.

The general version of this, and the reason it is recorded here: **the harness
is confident about regexes and cannot run them in its head.** Everything it
writes that encodes a rule has to be executed against a known-bad example
before it is believed.

## 2026-12-31 — an assumption about ContextVars that had to be measured

Attribution uses a `ContextVar` set per graph node. `model_trainer` fans out
through `loop.run_in_executor`, and the question was whether the context
follows.

It does not. Measured, not assumed:

```
plain ThreadPoolExecutor.submit  -> DEFAULT   (context not inherited)
contextvars.copy_context().run   -> set-in-main
```

`asyncio.to_thread` copies context; `loop.run_in_executor` does not, and the
two read as interchangeable. Had this gone unchecked, a future LLM call in a
training sub-agent would have been filed under `unattributed` while the ledger
still looked complete.

Two decisions came out of it rather than one: the caveat is written at
`_attributed` in `pipeline/graph.py`, **and**
`test_model_trainer_still_makes_no_llm_calls` asserts the condition the caveat
depends on. A comment alone would have rotted silently the first time someone
added a call there.

## What the harness has been reliably good and bad at here

**Good:** multi-file edits that have to stay consistent — the ledger, the
provider wrapper, the seven graph nodes and the tests landed in one pass
without drift. Also good at writing the honest version of a docstring when the
limitation is pointed out to it.

**Bad, consistently:** anything where it has to predict what code will do
instead of running it. Regexes, context propagation, and its own test counts.
Every error in this file is that same error.

The working rule this repo has settled on: **the harness proposes, the
interpreter decides.** Any claim it makes about behaviour gets executed before
it is written down, and anything that encodes a rule gets a known-bad input
before it is trusted.


## 2026-12-31 — the review that found the same mistake this file warns about

Everything above was written, and then an adversarial review of the same change
found nine defects. Three are worth recording, because of what they have in
common.

**The leakage tool used a regex and reported a confident all-clear.** The MCP
server's `get_leakage_report` scanned for a literal `.fit(`. It returned three
hits: two were the words `.fit()` written inside a prompt string and a
docstring, and one was a real fit. `known-fits.json` also holds three keys —
three *different* ones, because `\.fit\(` cannot match `.fit_transform(`, so
the tool could not see two of the real sites at all. Two disjoint sets of three,
and the tool's own text invited the reader to compare the count with the
reasons. **A wrong number that disagrees gets noticed; a wrong number that
agrees does not.** The repo already contained a correct AST scanner, in
`.claude/hooks/new-fits-need-a-reason.py`. The fix was to import it. The whole
mistake sits two files away from the sentence above about regexes.

**The accounting layer could destroy a paid reply.** `Ledger.record` ran
`int(usage.get("input_tokens") or 0)` outside any try/except, in the return
path of every LLM call. A provider sending `"n/a"` would raise `ValueError`
*after* the call had been billed, throwing away the answer. An observability
layer that can take down the thing it observes is worse than no observability
layer. It now cannot raise, by construction.

**Two of my new tests could not fail.** Removing the lock from the ledger left
the thread-safety test green: 200 increments under the GIL never actually lose
one, so the test pinned nothing. Deleting `structuredContent` from every tool
reply broke nothing either, because no test drove a successful tool call. Both
now fail when mutated — the first by making addition itself slow from the
right-hand side, so the sleep lands *between* the read and the write.

The common thread, and the reason all three survived my own checking: each was
a **checker that reported clean**. Not one of them broke. The regex ran and
returned a number. The accounting ran and raised only on inputs I had not
thought of. The tests ran and passed. In every case the log said the check had
happened, which is the one piece of evidence that cannot distinguish a check
that works from a check that cannot fail.

So the rule the heading above states — show the guard red before believing it —
is not a step you perform once. I performed it on three guards in this change
and skipped it on three others, and a reviewer found exactly those three. The
honest version is narrower: **a guard you have not personally watched fail is
not yet a guard, and writing that sentence down does not exempt you from it.**
