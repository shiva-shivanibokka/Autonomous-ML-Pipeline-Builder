---
name: re-run-the-eval
description: Re-run the eval_sop benchmark or re-read its results before quoting, changing or trusting any number from RESULTS.md. Use when asked what the evaluation showed, whether the agent pipeline beat the LLM-free one, for an AUC, a delta, a p-value, a win/loss count or a failure count, when adding an arm, a dataset or a seed, when a fix changes a sys_fixed number, and whenever a result needs regenerating or a claim in RESULTS.md needs checking.
---

# Re-run the eval, and read it honestly

The headline is a **negative result**: with a local 7B model the agent pipeline
failed on 9 of 15 datasets, and on the 6 that finished it was no better than
the same pipeline with the LLM steps removed. Nothing here is designed to make
that look better, and neither should you.

## Read before you run

Most questions do not need a re-run. `eval_sop/results/summary.json` and
`summary.md` are committed and current. Regenerate them from the committed
runs without touching a model or the network:

```
python eval_sop/analyze.py                          # main results
python eval_sop/analyze.py eval_sop/results/robustness   # the 16-dataset replication
```

Both overwrite git-tracked files. That is fine when the inputs have not
changed — the output should be byte-identical. If it is not, something changed
and that is the finding.

## The one thing that will mislead you

Every pairwise comparison is reported in **three** failure modes, and they do
not agree. The same `sys_llm` vs `sys_fixed` test, from the committed summary:

| mode | what a failed run scores | n | Δ AUC | Holm p |
|---|---|---|---|---|
| `completed` | excluded — dataset dropped if any seed failed | 6 | −0.0115 | 0.469 |
| `imputed` | 0.5 | 15 | **−0.2351** | **0.0009** |
| `fallback_fixed` | the `sys_fixed` AUC for that dataset and seed | 15 | −0.0046 | 0.348 |

`RESULTS.md` quotes `completed`: Δ = −0.012, Holm p = 0.47.

**Do not quote `imputed` as evidence the LLM pipeline is worse at modelling.**
Its p = 0.0009 is driven almost entirely by 9 datasets scoring 0.5 because the
run crashed. It measures the failure rate, which is a real and serious finding
— but it is a finding about reliability, not about AUC, and presenting it as
the latter would be the single easiest way to overstate this evaluation. Say
which mode a number came from, every time.

`fallback_fixed` is the honest answer to "what does a user actually get" —
rerun without the LLM and you get `sys_fixed` — and it still shows no win.

## Running the benchmark

```
pip install openml                                  # not in requirements.txt
python eval_sop/fetch_datasets.py                   # eval_sop/data/ is git-ignored
python -m eval_sop.bench --arms sys_fixed lgbm --seeds 0 1 2 --out eval_sop/results/runs_mine.jsonl
python eval_sop/analyze.py
```

Arms: `logreg`, `lgbm`, `xgb`, `flaml`, `flaml11`, `sys_fixed`,
`sys_fixed_trainw`, `sys_llm`. `--skip-done` resumes by reading the keys
already in `--out`, so an interrupted run continues rather than restarting.

**The LLM arm does not need a live model.** `eval_sop/results/llm_cache.jsonl`
is committed, and the prompts never include the split seed, so the LLM arm
replays exactly from cache. That is also why seeds 1 and 2 are not independent
LLM samples: only **15** LLM outcomes exist, not 45. The reported seed variance
is split and model-RNG variance only. Never describe the LLM arm as "3 seeds"
of evidence.

## Three traps in the analysis

1. **`analyze.py` globs `runs*.jsonl` and de-duplicates last-wins** on
   `(arm, dataset, seed)`. Any file you drop in `eval_sop/results/` whose name
   starts with `runs` silently joins the analysis and can overwrite existing
   rows. This has already bitten someone: the file
   `archive_runs_fixed_and_simple_split_across_days.jsonl` carries that prefix
   so the glob skips it. Write a new run to a name you have checked, and after
   any run confirm `n_datasets`, `seeds` and `arms` in `summary.json` are what
   you expect before reading anything else.
2. **Holm correction is applied within pre-declared families** — `llm`,
   `non_llm`, and a `sensitivity` pair reported on its own. Adding a comparison
   to a family changes the corrected p-values of everything else in it. If you
   add a pair, say so and re-state the family, rather than quoting one p-value
   as though it were unaffected.
3. **A re-run after a code fix is not comparable to the committed numbers.**
   The XGBoost 1/2-target defect is deliberately unfixed for this reason: label
   encoding every target changes every `sys_fixed` number and needs the whole
   benchmark re-run. If you fix it, re-run everything and replace the numbers
   together — a half-updated `RESULTS.md` is worse than the known defect.

## What to report

- Name the mode. "Δ = −0.012 (completed)" not "Δ = −0.012".
- Give n. Six datasets is six datasets.
- If a run produced new numbers, say whether `RESULTS.md` still matches them,
  and if it does not, list every file that carries the stale figure.
- A null result is a result. The point of this evaluation is that it did not
  find a win; reporting that plainly is the work, not a failure of it.
