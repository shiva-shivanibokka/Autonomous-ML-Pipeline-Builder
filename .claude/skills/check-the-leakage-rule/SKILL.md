---
name: check-the-leakage-rule
description: Check whether this pipeline leaks test data into its results or into the code it ships, before claiming a score is trustworthy. Use after touching agents/model_trainer.py, agents/evaluator.py, agents/feature_engineer.py, agents/data_analyst.py or agents/code_generator.py, after changing preprocessing, the train/test split, cross-validation, scale_pos_weight, class_weight, the dataset profile or winner selection, and whenever asked whether this pipeline leaks, whether ADR 0002 still holds, or whether a generated pipeline.py is safe to hand someone.
---

# Check the leakage rule

ADR 0002 says preprocessing is fit on training data only. That rule is real and
it holds — but it covers one component, and this project has four places where
test rows can reach a decision. Answer the narrow question and the broad one
separately, and say which you answered.

Two things to know before starting:

- **The code's comments are not evidence.** `model_trainer.py:489-490` says "No
  leakage" directly *below* `scale_pos`, which is computed from the whole label
  column three lines above it. The comment is about the lines after it. A
  reader skimming for reassurance finds it anyway.
- **A leak needs no `fit()`.** `(df[c] - df[c].mean()) / df[c].std()`,
  `groupby(target).transform('mean')`, a `quantile` cut, `fillna(median)` —
  none of these call `fit`, and two of them are exactly what the audit's own
  positive controls plant. Do not treat step 2 as the whole search.

## 1. Diff first

```
git diff HEAD -- agents/ pipeline/ core/
```

The rule is broken by one-line changes that leave all 161 tests green, so read
the change before running anything. If the diff is empty, nothing below can
have regressed — go straight to step 5 if the question is about a generated
artifact.

## 2. The fit tripwire

```
grep -rn "\.fit(\|fit_transform\|fit_predict\|partial_fit\|fit_resample" --include=*.py --exclude=code_generator.py agents/ pipeline/ core/ api/ sandbox/
```

`code_generator.py` is excluded because it IS the gate: it names every one of
these methods in its prompt text, its docstrings and the set it matches on, so
including it returns eleven lines of the gate describing itself. Without the
exclusion this command returns fourteen, and the instruction below then
produces eleven false findings. It did: the count was right when the skill was
written (`cfbc004`) and the commits that hardened the gate pushed it to 14.

Three lines are expected:

| Line | What it is |
|---|---|
| `model_trainer.py:311` | `pipe.fit(X_train, y_train)` — the only estimator fitted on data |
| `model_trainer.py:476` | `LabelEncoder` on the target — a relabelling, not a statistic |
| `retriever.py:103` | TF-IDF over `knowledge/` — nothing to do with the dataset |

A fourth line is a finding: work out what it is fitted on and whether that
happens before `train_test_split` (`model_trainer.py:496`).

This is a tripwire for an added sklearn fit, nothing more. It does not cover
`eval_sop/` (three real fits live there), `scripts/`, `web/`, or any code the
agents generate at run time.

## 3. What whole-dataset quantity reaches a decision

This is the actual check. The question is not "what is fitted" but "what number
computed over all rows goes on to influence anything". Four already do. None is
a bug; all four are disclosed in `RESULTS.md` under test-set-dependent choices.
Know them so you can tell a fifth from the four.

| Quantity | Where | Reaches |
|---|---|---|
| `scale_pos` | `model_trainer.py:482-487` | `scale_pos_weight` / `class_weight` on every model |
| `is_imbalanced`, `class_ratio` | `data_analyst.py:99-109` | the dataset profile → interpolated into the Feature Engineer's prompt (`feature_engineer.py:67,87`) and the Code Generator's (`code_generator.py:111`) |
| `missing_pct` | `data_analyst.py:71` | the same profile, the same prompts |
| outlier flags (`quantile`) | `data_analyst.py:81` | the same profile, the same prompts |

The `data_analyst` ones matter more than `scale_pos`, not less: a statistic over
the test labels shapes the *code* that then preprocesses the data, which is a
longer causal chain than a hyperparameter.

One more sits in that stretch and is benign: `_build_preprocessor(X)`
(`model_trainer.py:491`, five lines before the split) reads the full frame's
dtypes to decide which columns are numeric or categorical. It fits nothing. The
exposure is schema-level only — a column whose dtype is decided by a test-row
value lands in a different branch. Note it, don't report it as a leak.

## 4. Winner selection, and the correctness tests

```
pytest -q tests/test_graph_e2e.py::test_selection_uses_cv_not_holdout tests/test_graph_e2e.py::test_one_failed_cv_does_not_send_selection_to_the_test_set
pytest -q tests/test_ml_pipeline.py
```

First pair: ~10s. Second: 2 tests, ~60s, and they fit real models, so they
catch a broken Pipeline a mocked test would not.

Both of the first pair must pass. Selection falling back to the holdout metric
is a live path, not hypothetical: `evaluator.py:88-96` ranks on
`metrics[primary_metric]` when no model has a valid CV score, and CV is skipped
outright above 50,000 rows (`model_trainer.py:264`). If you changed either file,
confirm `selection_basis()` (`evaluator.py:100`) still reports `"holdout"` there
— a silent `"cv"` is worse than the fallback itself.

## 5. The code this thing ships

Steps 1–4 are about the trainer. `pipeline.py`, the readable script the Code
Generator emits, does **not** inherit the trainer's guarantee — it is generated
text. What constrains it is `leakage_violations()` in `code_generator.py`: an
AST walk that names any fit outside `train()`, run on every generated script,
with one corrective round-trip and a loud log line if the script still fits
outside `train()`.

To check a script yourself:

```
python -c "import sys; from agents.code_generator import leakage_violations; print(leakage_violations(open(sys.argv[1],encoding='utf-8').read()) or 'clean')" <path>
```

The gate is narrow on purpose: a statistic written in plain pandas fits nothing
and cannot be told from a log line, so it is not caught. Read the script for
that yourself.

It used to leak, and the committed demo artifact still does:
`web/public/demo/artifacts/pipeline.py:162` fits a `StandardScaler` on every
row inside `preprocess(df)`, with the split not until `:380`. That artifact is
kept as recorded rather than hand-edited. The cause was the prompt, which
mandated `preprocess(df)` → `train(X_train, y_train)` and never mentioned
leakage; it now requires an unfitted `ColumnTransformer` fitted only inside
`train()`, the grounding retrieval pulls `knowledge/data_leakage.md`, and the
gate above checks the result. `tests/test_regressions.py` pins all three, and
runs the gate over that leaky committed artifact — it flags it.

`model.pkl` was never affected: it is the leakage-safe sklearn `Pipeline`.

So when reading any generated `pipeline.py` — including a fresh one — check
where the split sits relative to every transform that learns a parameter. The
prompt plus the gate make the right shape likely; neither makes it certain.

## 6. The generated feature code

`leakage_warnings` is hard-coded to `[]` (`feature_engineer.py:172`), so the
run's own audit field is always empty. The real audit is `eval_sop/`:

```
pip install openml                         # not in requirements.txt
python eval_sop/fetch_datasets.py          # needs network; eval_sop/data/ is git-ignored
python -m eval_sop.leakage_audit           # audits real generated FE code
python -m eval_sop.leakage_audit_controls  # proves the detector fires
```

Both audit commands **overwrite git-tracked files** in `eval_sop/results/` that
`RESULTS.md` cites. Run them on a clean tree and `git checkout eval_sop/results`
afterwards, or you will quietly dirty the committed evidence.

Reading the controls: the two leaky ones must show `cross_row_dependence: true`
and `per_row_ratio (safe)` must come back clean. The fourth control,
`drop_duplicates (row change)`, shows `cross_row_dependence: false` — that is
the detector's blind spot, not a pass. `leakage_audit.py:104-116` sets
`value_diff_cols` to `None` whenever `row_change` is true, which forces
`cross_row_dependence` to `False`. **`cross_row_dependence` means nothing unless
`row_change` is false.** A script that both leaks and changes the row count
comes back clean.

An all-clean audit is the result to distrust. Check the controls fired before
believing a null.

## What to report

Name the steps you ran. Do not write "the rule holds" — write which rule.

- Steps 1–4 green → "preprocessing inside the trainer cannot see the test fold."
- That is **not** "this pipeline does not leak." Four whole-dataset statistics
  reach downstream decisions (step 3), the shipped `pipeline.py` global-scales
  (step 5), and the generated feature code is unchecked at run time (step 6).

The gap between those two sentences is the whole point of this file.
