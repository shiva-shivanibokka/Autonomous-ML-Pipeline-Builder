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
- `docs/adr/` — the two decisions worth writing down

## The one rule that must never break

**Preprocessing is fit on training data only.** That is ADR 0002 and it is the
claim this project rests on. In practice: every candidate model goes in as
`Pipeline([("prep", clone(preprocessor)), ("model", estimator)])` and is
cross-validated before the final fit, so the preprocessor is re-fit inside each
fold. Call `.fit()` on the full `X` anywhere and the claim is gone — quietly,
with every test still green. Right now exactly one estimator is fitted on data
in product code, `model_trainer.py:311`. The only other fits are a
`LabelEncoder` on the target (`:476` — a relabelling, not a statistic) and the
TF-IDF index over `knowledge/` (`retriever.py:103`). Keep that list short.

**Three things this rule does not cover.** Say so plainly rather than letting
the sentence above stand alone — an earlier draft of this file did, and it was
overstating.

1. It cannot catch a leaky feature the Feature Engineer invented, and nothing
   checks for one at run time (defect 1 below).
2. `scale_pos` — the class-imbalance weight handed to every model — is computed
   from the **whole** label column before the split (`model_trainer.py:482-487`,
   split at `:454`). `RESULTS.md` lists this under test-set-dependent choices.
3. Above 50,000 training rows CV is skipped and `cv_mean` is a hard-coded `0.0`
   (`model_trainer.py:264`). When no model has a valid CV score the evaluator
   ranks on the **holdout** metric instead (`evaluator.py:88-96`), so a large
   dataset picks its winner on the test set. `selection_basis()` reports which
   happened — read it before quoting a winner.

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
pytest -q                          # 116 tests: 115 pass, 1 skips without the E2B extra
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
   the trainer label-encodes only string targets (`model_trainer.py:475`). The
   failure is logged, but the run's status stays success and it finishes one
   candidate short of its plan.

The second is deferred for a reason: label-encoding every target changes every
`sys_fixed` number in `RESULTS.md` and needs a full re-run. Fix it as its own
piece of work, with the re-run, not as a drive-by.

## Git

Commit straight to `main`. No branches. Don't push or open a PR unless I ask.

## How we work

Split the task into components and write the list down before starting. Build
one. Then review it adversarially — fresh eyes, assume the prose is wrong until
the code says otherwise, verify each finding by running it — and only then
start the next. A fix that was never run is not a fix.
