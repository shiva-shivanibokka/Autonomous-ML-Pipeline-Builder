---
name: re-run-the-eval
description: Re-run the eval_sop benchmark or re-read its results before quoting, changing or trusting any number from RESULTS.md. Use when asked what the evaluation showed, whether the agent pipeline beat the LLM-free one, for an AUC, a delta, a p-value, a win/loss count or a failure count, when adding an arm, a dataset or a seed, when a fix changes a sys_fixed number, and whenever a result needs regenerating or a claim in RESULTS.md needs checking.
---

# Re-run the eval, and read it honestly

The headline is a **negative result**: with a local 7B model the agent pipeline
failed on 9 of 15 datasets, and on the 6 that finished it was no better than the
same pipeline with the LLM steps removed. Nothing here is designed to make that
look better, and neither should you.

## Read before you run

Most questions do not need a re-run. `eval_sop/results/summary.json` and
`summary.md` are committed and current. Regenerate them from the committed
runs without touching a model or the network:

```
python eval_sop/analyze.py                               # main, 15 datasets
python eval_sop/analyze.py eval_sop/results/robustness    # replication, 16
```

Both overwrite git-tracked files, and on unchanged inputs the output is
byte-identical. This only re-summarises fixed inputs — it says nothing about
whether a *benchmark* re-run reproduces. For that, see Environment below.

## The one thing that will mislead you

Every pairwise comparison is reported in **three** failure modes, and they do
not agree. `sys_llm` vs `sys_fixed`, from the committed summary:

| mode | a failed run scores | n | Δ AUC | Holm p |
|---|---|---|---|---|
| `completed` | excluded — dataset dropped if any seed failed | 6 | −0.0115 | 0.469 |
| `imputed` | 0.5 | 15 | **−0.2351** | **0.0009** |
| `fallback_fixed` | `sys_fixed`'s own AUC, seed for seed | 15 | −0.0046 | 0.348 |

`RESULTS.md` quotes `completed`: Δ = −0.012, Holm p = 0.47.

**Do not quote `imputed` as evidence the LLM pipeline models worse.** Its
p = 0.0009 is driven almost entirely by 9 datasets scoring 0.5 because the run
crashed; excluding the failures leaves exactly the `completed` result. The
failure rate is a real and serious finding about reliability, and a false one
about AUC. Say which mode a number came from, every time.

**`fallback_fixed`'s n = 15 is not 15 datasets of evidence.** All 9 failures
failed on all three seeds, so those datasets become exact zeros — the record
says `ties: 9`. The mean is arithmetically the `completed` result diluted:
−0.011501 × 6/15 = −0.004600, to the digit. Same six differences, nine
engineered ties. It answers "what does the user end up with" — rerun without
the LLM and you get `sys_fixed` — but it adds no datasets, and it hides that
the user paid 27 crashed runs to arrive there.

## Running the benchmark

`requirements.txt` is not enough: **`openml`, `flaml` and `scipy` are missing
from both requirements files.** `bench.py:376` imports `flaml` unconditionally
before any arm dispatch, so without it every run crashes whatever `--arms` you
pass, and `analyze.py:23` needs `scipy`.

```
pip install openml flaml scipy
python eval_sop/fetch_datasets.py            # rewrites the committed datasets.json
mkdir -p eval_sop/results/scratch
python -m eval_sop.bench --arms sys_fixed lgbm --seeds 0 1 2 \
    --out eval_sop/results/scratch/runs_mine.jsonl
python eval_sop/analyze.py eval_sop/results/scratch
```

The scratch directory is the point — see trap 1. For the 16-dataset set:
`fetch_datasets.py --robustness` and `--datasets-meta datasets_robustness.json`.

Selectable arms are **seven**: `logreg`, `lgbm`, `xgb`, `flaml`, `sys_fixed`,
`sys_fixed_trainw`, `sys_llm`. `flaml11` is **not** one — it is produced by
`--arms flaml --flaml-budget 11 --flaml-arm-name flaml11`. The eight-name
`ARMS` list in `analyze.py:27` is a display order for recorded names, not a
selectable set. Passing an unrecognised arm does not fail loudly: the
`ValueError` at `bench.py:408` is swallowed by the handler below it and written
to `--out` as records with `ok: False`, so you get 45 fabricated failures that
`per_arm` reports as a 45/45 failure rate.

`--skip-done` resumes by reading the keys already in `--out`.

**The LLM arm mostly replays from the committed cache**, because prompts never
include the split seed — which is also why seeds 1 and 2 are not independent
LLM samples: **15 LLM outcomes exist, not 45.** But the replay is not total:
the self-correction prompts quoted absolute local paths, those were scrubbed
from the cache in `ed021eb`, and **11 of the 61 entries no longer re-hash to
their stored key** (all `codegen`). Those calls miss and need a live model, and
10 of 15 datasets used more than one feature-engineering attempt. Never promise
a clean offline replay of `sys_llm`.

## Three traps in the analysis

1. **`analyze.py:50` globs `runs*.jsonl` and de-duplicates last-wins** on
   `(arm, dataset, seed)`. A file named `runs_mine.jsonl` dropped in
   `eval_sop/results/` sorts *after* `runs_fixed_and_simple.jsonl` and silently
   replaces the committed `sys_fixed` and `lgbm` rows — the arms behind the
   headline — and `analyze.py` then overwrites the tracked summary with the
   contaminated result. Write runs to `eval_sop/results/scratch/` instead; the
   glob never reaches a subdirectory. If you have already contaminated it:
   `git checkout eval_sop/results/`.
   Note what the `archive_` prefix on
   `archive_runs_fixed_and_simple_split_across_days.jsonl` is and is not: that
   file is excluded *because it lacks* the `runs` prefix, and it is the
   pre-determinism-check copy of a two-day split session, kept deliberately.
   Nothing was ever overwritten — `results/determinism_check.txt` reads
   `common 135 auc mismatches 0 []`.
2. **Holm is corrected within each (family, mode) pair** — `analyze.py:138`,
   families `llm` / `non_llm` / `sensitivity` at `:132`. Not jointly across the
   three modes. Adding a comparison to a family moves the corrected p-values of
   everything else in it.
3. **A re-run after a code fix is not comparable to the committed numbers.**
   The XGBoost 1/2-target defect is deliberately unfixed for this reason, but
   state its blast radius accurately: the xgboost candidate errored inside
   `sys_fixed` on **5 of 15** datasets (`candidate_model_failures`), so label
   encoding changes `sys_fixed`/`sys_fixed_trainw` on those 5 — enough to move
   the aggregates and the pairwise tests — and not on the other 10, where the
   target was already 0..K−1. The standalone `xgb` arm is unaffected entirely;
   `arm_sklearn` already calls `encode_y` (`bench.py:99`). The advice stands:
   re-run everything and replace the numbers together.

## Environment

The committed numbers were produced on Python 3.12.3 with **sklearn 1.8.0,
lightgbm 4.6.0, xgboost 3.2.0, flaml 2.3.6, pandas 2.3.3, numpy 2.5.3** — all
*newer* than `requirements.txt` pins (1.4.2 / 4.3.0 / 2.0.3 / 2.2.2 / 1.26.4).
Install from `requirements.txt`, re-run, and your AUCs will differ for that
reason alone. Every run record carries a `versions` dict (`bench.py:381-383`);
compare yours against it **before** calling a difference a finding. Thread
counts are pinned by `BENCH_THREADS` (`bench.py:47-52`, default 1), though
`sys_fixed` and `sys_llm` still train three candidates concurrently.

## What to report

- Name the mode. "Δ = −0.012 (completed, n = 6)" not "Δ = −0.012".
- Say whether a difference is a result or a version drift, and show the
  `versions` comparison that settles it.
- If a run produced new numbers, list every file carrying the stale figure.
- A null result is a result. The point of this evaluation is that it did not
  find a win; reporting that plainly is the work, not a failure of it.
