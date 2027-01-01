# Autonomous ML Pipeline Builder

Seven LangGraph agents take a CSV and a sentence of plain English and hand back
a trained model plus a FastAPI service that serves it. Python backend, Next.js
console on top.

## Where things are

- `agents/` — one file per agent, plus `state.py`, the shared `AgentState`
- `pipeline/graph.py` — the wiring and the order the agents run in
- `core/` — `config.py` (settings), `providers.py` (LLM clients), `rag/retriever.py`, `mlops/tracking.py`
- `sandbox/executor.py` — runs the code the agents generate, and the retry-on-traceback loop
- `knowledge/` — the retrieval corpus, one topic per `.md` file
- `eval_sop/` — the measured evaluation. Its write-up is `RESULTS.md`, at the repo root
- `web/` — the Next.js console
- `mcp_server/server.py` — a read-only stdio MCP server over the run history
- `core/token_ledger.py` — per-node token accounting, wrapped around `providers.py`
- `docs/adr/` — the two decisions worth writing down

## The one rule that must never break

**Preprocessing is fit on training data only.** That is ADR 0002 and it is the
claim this project rests on. In practice: every candidate model goes in as
`Pipeline([("prep", clone(preprocessor)), ("model", estimator)])` and is
cross-validated before the final fit, so the preprocessor is re-fit inside each
fold. Call `.fit()` on the full `X` anywhere and the claim is gone — quietly,
with every test still green. Right now exactly one estimator is fitted on data
in product code, `model_trainer.py:584`. The only other fits are a
`LabelEncoder` on the target (`:743` — a relabelling, not a statistic) and the
TF-IDF index over `knowledge/` (`retriever.py:103`). Keep that list short.

**Four things this rule does not cover.** Say so plainly rather than letting
the sentence above stand alone — an earlier draft of this file did, and it was
overstating.

1. It cannot catch a leaky feature the Feature Engineer invented, and nothing
   checks for one at run time (defect 1 below).
2. `scale_pos` — the class-imbalance weight handed to every model — is computed
   from the **whole** label column before the split (`model_trainer.py:749-754`,
   split at `:829`). `RESULTS.md` lists this under test-set-dependent choices.
3. Above 50,000 training rows CV is skipped and `cv_mean` is **`None`**, with
   `cv_metric` set to `"skipped(n>cap)"` (`model_trainer.py:538`). This file
   said "a hard-coded `0.0`" at a line number that is not the one — backwards
   in a way that matters, because `0.0` is a score a model could legitimately
   have and `None` is the absence of one. `_cv_is_valid` treats it as absent,
   which is the behaviour you want; the doc described the bug rather than the
   code. The correction then landed on `:274`, which is inside an
   `LGBMRegressor(...)` constructor — the same mistake, in the bullet whose
   point is that mistake. Every line reference in this file was re-checked against
   the current source in the commit that wrote this sentence. They all moved
   once in that same commit, because `coerce_numeric_text` grew by 130 lines
   above them — which is the whole reason a line number in prose goes stale.
   Check one before quoting it; `grep` for the code, not the number. When no model has a valid CV score the
   evaluator ranks on the
   **holdout** metric as a last resort (`evaluator.py:79-96`), so a large
   dataset picks its winner on the test set. `selection_basis()` reports which
   happened — read it before quoting a winner.
4. **`_build_preprocessor` routes to numeric or one-hot by dtype, and the
   trainer now changes the dtype first.** Two shapes in this project's own demo
   dataset break dtype routing: a continuous amount stored as text
   (`TotalCharges` holds blank strings, so it is object dtype) and a unique
   identifier (`customerID`). Both went to `OneHotEncoder(max_categories=20)`,
   which keeps 19 values and collapses the rest. Measured on the committed demo
   model: P(churn) is **identical** for TotalCharges 0.00 through 3000 — a 0.00
   point spread, a feature in the schema, the request model and the OpenAPI
   spec that cannot move the answer.

   **The routing is changed.** An earlier version of this bullet said it was
   not, which was wrong the day it was written: `coerce_numeric_text`
   (`model_trainer.py`, run in `run_model_trainer` before `_build_preprocessor`)
   moves a column out of the one-hot branch and onto the numeric one. It
   converts an object column when ≥95% of its non-blank values parse as
   numbers, it has more than 20 distinct values, no value parses to `inf`, and
   no value is zero-padded. It deliberately leaves alone: flags and ratings
   written as digits (20 or fewer levels — one-hot keeps every level, so
   nothing is lost), columns holding an `inf` token (converting them crashed
   the fit), and zip codes, account numbers and any other zero-padded code
   (`"02151"` → `2151.0` loses the zero, and `"007"` and `"7"` merge). It does
   **not** leave alone years, phone numbers and `YYYYMMDD` dates — those parse
   as plain numbers and nothing here can tell them from an amount. That is why
   `column_routing()` names every converted column in the run log: the rule
   cannot make that call and a person reading the log can. Read the log before
   quoting a feature as used.

   `feature_schema` is captured **after** the conversion, so the served OpenAPI
   type matches the branch the column was fitted on. Captured before it, a
   converted column was advertised as `"string"` and a blank `TotalCharges` —
   the exact value that made the column object dtype, present for every
   tenure-0 customer — served a 500 out of `SimpleImputer(strategy="median")`.

## The hook that watches the rule

`.claude/hooks/new-fits-need-a-reason.py` runs after an `Edit`, `Write`,
`Bash`, `PowerShell` or `NotebookEdit` call and compares the fits in `agents/`, `core/`,
`pipeline/`, `api/` and `sandbox/` against `.claude/hooks/known-fits.json`,
which lists the three legitimate ones with a sentence each on why they are
safe. A fit in a place that is not on that list gets reported to me. `Bash` is
in there because edits here are often made with `sed` or a heredoc, and a hook
that does not run is indistinguishable from one that finds nothing; it costs
about 150ms a call, so drop it from the matcher if that becomes annoying.

The matcher used to read `Edit|Write|MultiEdit|Bash`. `MultiEdit` is not a
tool this harness exposes, so that was a dead entry, and `PowerShell` was
missing -- which on Windows is a separate tool from `Bash`, so the heredoc
rationale above had a hole on the exact machine this repo is developed on.

**It watches for new fit _sites_, not for leaks.** It compares the set of
places that fit something, and -- since this was fixed -- how many sites share
one place. It used to key on path::scope::method alone and store a single line
number, so a second fit added inside an already-blessed scope collapsed into
the first and was invisible; a `.fit(pd.concat([X_train, X_test]))` planted
beside the legitimate fit produced no output at all. Keys still carry no line
numbers, so edits above a fit still do not disturb the baseline. Change what an allowed place fits —

```
-  pipe.fit(X_train, y_train)
+  pipe.fit(pd.concat([X_train, X_test]), y_all)
```

— and the key is unchanged, so this hook says nothing. Moving the split below
the fit is equally invisible. That is the likeliest real regression in this
repo, and nothing automated guards it: read the diff. Nor does the hook judge a
fit, since a fit leaks only if it sees rows it should not. It makes me look.

If you add a fit, add the key with a reason. If you cannot write the reason,
that is the answer. If the baseline file goes missing the hook says so loudly
rather than passing silently, because a safety net that looks installed and
is not is worse than none.

## Single sources of truth

| Thing | Lives in |
|---|---|
| Every env var and default | `core/config.py`, read through `settings` |
| The shape of pipeline state | `agents/state.py` |
| Which agents run, in what order | `pipeline/graph.py` |
| Evaluation datasets | `eval_sop/datasets.json` **and** `datasets_robustness.json` — two live manifests, picked by a flag |

Two places read `os.environ` directly on purpose: `sandbox/executor.py:205`
builds the child process an allowlisted environment, and `eval_sop/` pins
thread counts and scrubs keys before benchmarking. `scripts/record_demo_run.py:106`
reads an API key directly and arguably should not.

## Commands

```
pytest -q                          # 161 tests: 160 pass, 1 skips without the E2B extra
ruff check .                       # lint
uvicorn api.main:app --reload --port 8000
docker compose up --build          # whole stack: mlflow, api, web
```

The tests do not need `ALLOW_LOCAL_EXEC` set in your shell — the ones that
touch the sandbox set the flag in code themselves. CI sets it anyway, along
with `EXECUTION_BACKEND=subprocess`.

CI has **three** gates, not one: lint + pytest, a `docker build` that then
imports `api.main` inside the image, and `npm run build` in `web/`, which is
where TypeScript is type-checked. Touching the Dockerfile or `web/` means two
of those you cannot see from a passing `pytest`.

## Environment

CI runs Python 3.11 with the pins in `requirements.txt`. There is no venv in
the checkout, so a local `pytest` uses whatever interpreter is on PATH with
whatever versions it has. Check the pin before blaming the code.

On host execution: the executor refuses to run generated code **on this host**
unless `ALLOW_LOCAL_EXEC` is set. It does not refuse to run it at all —
`EXECUTION_BACKEND` defaults to `e2b`, and with a key present the code runs in
the cloud sandbox regardless of that flag.

## Two known defects. Do not quietly fix them

Both are stated in the README and measured in `RESULTS.md`, on purpose.

1. `leakage_warnings` is hard-coded to `[]` (`feature_engineer.py:172`). The
   field a reader takes for a leakage audit is always empty.
2. XGBoost drops out on any target not coded `0..K−1` — 1/2, or 1/2/3 — because
   the trainer label-encodes only string targets (`model_trainer.py:742`). The
   failure is logged, but the run's status stays success and it finishes one
   candidate short of its plan.

The second is deferred for a reason: label-encoding every target changes every
`sys_fixed` number in `RESULTS.md` and needs a full re-run. Fix it as its own
piece of work, with the re-run, not as a drive-by.

## Where the tokens go

`core/token_ledger.py` records what each graph node spent. Accounting is
wrapped around the two factories in `core/providers.py`, not added to the seven
agents, so an agent cannot forget to account for a **chat** call and a new
agent is measured by the line that creates its model. The node name comes from
a ContextVar that `pipeline/graph.py` sets as it enters each node — the agents
do not know their own names and do not need to.

**What it does not see.** An earlier version of this section said "an agent
cannot forget to account", full stop. That was true only of calls routed
through `get_llm()`. `core/rag/retriever.py` builds its own OpenAI client and
pays for embeddings the ledger never sees. The proxy also overrides only
`invoke`/`ainvoke`, so anything built from the model — `with_structured_output`,
`bind_tools`, `.pipe()` — would escape it. Nothing does that today.
`tests/test_token_ledger.py::KNOWN_UNACCOUNTED` is the list of accepted
exceptions, with a reason each, and the test beside it fails on a new one. If
you add to that list, edit this paragraph too: it must not claim more coverage
than the list allows.

**Where to read it.** `api/main.py` logs `token_spend_cumulative` at the end of
every run, and the MCP server exposes `get_token_spend`. Both are labelled
cumulative, and that word is load-bearing: `_LEDGER` is process-global, runs
execute concurrently in a thread pool, and nothing resets it between them, so
two overlapping runs share the totals. Per-run attribution would mean carrying
a ledger through `AgentState`; it is not there. `reset_ledger()` is for tests —
in the server there is no safe moment to call it. Note also that the MCP server
is a separate process that makes no LLM calls, so its `get_token_spend` reports
that process, which is usually empty; the tool says so itself.

**An unmeasured call is not a free call.** When a provider returns no
`usage_metadata`, the call is counted under `calls_without_usage` and the token
figures read `None`, never `0`. A zero would average into the totals as though
it had been measured. The same rule covers cache tokens: OpenAI and Groq report
no cache detail, so a 0% cache rate there would be an artefact of the provider
rather than a fact about the prompt, and it reads `None` instead.

Two caveats are load-bearing and both are pinned by tests rather than left as
comments:

- ContextVars do not cross into a plain thread, and `loop.run_in_executor`
  does not copy context. An LLM call added inside `model_trainer`'s fan-out
  would land in `unattributed`. `model_trainer` makes no LLM calls today, and
  `test_model_trainer_still_makes_no_llm_calls` is what makes that stop being
  true out loud.
- `with_structured_output`, `bind_tools` and `|` composition return the inner
  model, so calls through them are not accounted. Nothing uses them, and
  `test_nothing_builds_a_runnable_that_would_escape_accounting` keeps it that
  way.

## The MCP server, and the tool that is not in it

`mcp_server/server.py` is a hand-rolled stdio JSON-RPC server — no SDK, because
the protocol is ~150 lines and this repo already carries five frameworks. Five
tools, all read-only: `list_runs`, `get_run_status`, `get_run_result`,
`get_token_spend`, `get_leakage_report`.

**There is no `start_pipeline` tool, on purpose.** Starting a run trains models,
calls paid APIs and takes minutes. A tool call that bills the user is one that
should have asked a human first, and MCP gives the server no way to ask; a call
that returns after several minutes reads as a hang; and an agent retrying a
timed-out call would start a second paid run. Starting stays on the HTTP API,
where a person is pressing the button. `test_no_tool_starts_a_paid_run` fails if
that changes without the reasoning changing.

`get_run_result` always returns `selection_basis` and spells out what it means,
because "model X won" is the same sentence whether the winner was chosen on
cross-validation or on the test split. A caller should not have to know to ask.

## When the context is about to be compacted

`.claude/hooks/survive-compaction.py` writes the summary instructions. It does
not restate the leakage rule or the layout — this file is re-read from disk
afterwards, so repeating it buys nothing. It spends the one lever on what gets
lost instead: which claims were run versus read, **which carve-out on the
leakage rule was in play**, any `.fit(` added and whether it has a reason on
record, and whether `selection_basis` was read before a winner was named.

The carve-outs are the reason it exists. The rule compresses to one line and
its four exceptions compress to nothing, which is exactly how an earlier draft
of this file came to overstate the claim.

## Working with the harness itself

`docs/working-with-ai-tools.md` records what the harness caught on this repo and
what it got wrong — a stale test count its own guard caught, a regex guard that
passed when it should have failed, and a ContextVar assumption that had to be
measured. The working rule that came out of it: **the harness proposes, the
interpreter decides.** Any claim about behaviour is executed before it is
written down, and anything encoding a rule gets a known-bad input before it is
trusted.

## Git

Commit straight to `main`. No branches. Don't push or open a PR unless I ask.

## How we work

Split the task into components and write the list down before starting. Build
one. Then review it adversarially — fresh eyes, assume the prose is wrong until
the code says otherwise, verify each finding by running it — and only then
start the next. A fix that was never run is not a fix.
