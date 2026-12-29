# A prompt is not a guardrail

Notes for the next engineer working on this project with an AI coding tool —
and for anyone whose system asks a model to follow a rule that matters.

This project generates machine-learning pipelines. Its central promise is that
the generated code does not leak: that nothing learned from the test split
reaches the training split. That promise was written down carefully, in an ADR
and in the generator's prompt, and it was broken in the artifact this
repository offered for download.

The lesson: **an instruction in a prompt is a wish. A rule you can enforce is a
rule. If a constraint matters, write the check.**

---

## What happened here

Open `web/public/demo/artifacts/pipeline.py` — a real generated pipeline,
committed as the demo, downloadable for months — and read line 162:

```python
def preprocess(df: pd.DataFrame) -> Tuple[pd.DataFrame, list, list]:
    ...
    numeric_cols_present = [col for col in NUMERIC_COLUMNS if col in df.columns]
    if numeric_cols_present:
        scaler = StandardScaler()
        df[numeric_cols_present] = scaler.fit_transform(df[numeric_cols_present])
```

`fit_transform` on the whole dataframe, inside `preprocess`, before any split
exists. The scaler learns the mean and standard deviation of every row —
including the rows the model will later be evaluated on. Every metric that
pipeline produced was optimistic, by an amount nobody can now recover.

This is the first thing a reviewer checks in an ML codebase, and it was in the
flagship artifact of a project whose selling point is that it does not happen.

The prompt said not to. The ADR said not to. Both were read by a language
model that then wrote `fit_transform` anyway, because that is what
preprocessing code usually looks like in its training data, and nothing
downstream disagreed.

---

## Why the test suite was green

The suite was green throughout — 92 collected at the commit before the fix,
91 passing and one skipped without the E2B extra. It tested the generator: that
it returned code, that the code parsed, that the expected sections were present,
that the graph wired up. All of that was true. (It has since grown to 108, in
steps recorded in `CLAUDE.md`.)

What no test could express was *what the generated code must not do*, because
the constraint was never written as an assertion anywhere — only as English, in
a prompt, addressed to a model. The suite was testing that the machine
produced output. The defect was in what the output said.

Notice the structural trap. The prompt is the specification, and the prompt is
not executable. There is no step between "the model read the instruction" and
"the instruction was followed". Everyone assumes that step exists.

---

## What catches it now

`leakage_violations()` in `agents/code_generator.py`. It parses the generated
code into an AST, walks it, and names every fitting call that happens outside
`train()`. Run it against the artifact that shipped:

```bash
python -c "
from agents.code_generator import leakage_violations
print(leakage_violations(open('web/public/demo/artifacts/pipeline.py').read()))
"
```

```
['line 162: fit_transform() in preprocess - fits outside train()']
```

That is the point worth absorbing. The check is tested against the real defect
that shipped, not against a toy example written after the fact. A guard whose
only test is a case you invented to pass it is a guard you do not know the
strength of.

Why an AST and not a grep: because the ways to fit a model are many, and
`grep fit` matches comments, strings, and the word "benefit". The walk knows
about `fit`, `fit_transform`, `fit_predict`, `partial_fit`, `fit_resample`, the
bare sklearn helpers like `scale` and `quantile_transform` that fit implicitly
with no `.fit` anywhere in sight, and the difference between a method on a
class you are defining and a call on an estimator.

It also knows what is *allowed*, and getting that right took a second pass:
commit `17637a7` closed four holes an independent review found. The allow-rules
and the reasoning for each live as comments on `leakage_violations()` in
`agents/code_generator.py`; read those, not the skill, which covers auditing the
product pipeline rather than the gate's internals.

---

## The rule, and how to apply it to your own work

For each instruction you give a model, ask one question: **what happens if it
ignores this?**

- *Nothing much* — leave it in the prompt. Tone, formatting, style, preference.
- *Something you would catch immediately* — leave it in the prompt. A compile
  error, a failed type check, an obviously wrong answer.
- *Something that ships quietly and is expensive to discover* — **write the
  check.** This is the pile people underfill.

Leakage is the archetype of the third pile: invisible in the output, invisible
in the tests, visible only as metrics that are too good, which nobody
investigates because good metrics are what success looks like.

Practical notes from building the check here:

- **Enforce at the boundary where the model's output enters your system.** Not
  deeper. Generated code gets checked the moment it is generated, before it is
  written to disk, shown to a user, or stored as an artifact.
- **Fail loudly, and keep the evidence.** The violation message names the line
  and the enclosing function, so a reader can go and look rather than trust
  the verdict.
- **Test the guard against the real defect.** If you have a shipped example,
  that is your fixture. If you do not, write the bad code yourself before you
  write the check, and make sure the check fails on it first.
- **Expect the first version to have holes.** This one whitelisted any
  function named `fit_transform`, so a module-level `def fit_transform(df)`
  exempted its own body. It missed bare `scale(df)` entirely. It flagged
  `LabelEncoder().fit_transform(y)` on the target, which is not leakage, and a
  false positive on correct code is worse than silence because it teaches people
  to ignore the warning.

---

## Where this reasoning went wrong even after the check existed

The check was written, tested, and then a review found something worse than any
of the holes: **the correction path could replace a whole script with a
fragment.**

When the gate found violations, the generator asked the model to fix the code
and accepted the result if it parsed and had fewer violations. A reply of:

```python
def train(X, y):
    return 1
```

parses, has zero violations, and beats a two-violation original. The log would
then read "no fit outside train()" — a true statement about a file that is no
longer a pipeline. The guard would have reported success while deleting the
product.

`_is_a_whole_script()` now requires the correction to retain the required
definitions and at least half the original length.

The transferable part: **a check that compares a new artifact against an old
one on a single axis can be satisfied by destroying the artifact.** When you
add a guard, ask what the cheapest way to pass it is, and then check that the
cheapest way is not available.

A second miss, recorded because it is the more embarrassing kind: the hook that
watches for new fitting calls sits beside a skill that says "the rule is
broken by one-line changes that leave all 108 tests green", and the hook's own
earlier docstring claimed that scope for itself. The canonical such change — re-pointing an existing, allowed fit at the
full dataframe — is invisible to it. The documentation claimed a scope the
mechanism did not have. That is now stated literally in `CLAUDE.md`, in
`.claude/hooks/known-fits.json`, and in the hook's own docstring: it watches for
new fit *sites*, and a reviewer must read the diff for the rest.

---

## What this does not cover

- **The gate reads generated code, not the data flowing through it.**
  `data_analyst.py` computes whole-column statistics that reach both
  generators' prompts; no AST check sees that.
- **The hook has a documented blind spot**, above. Nothing automated catches an
  existing allowed fit being re-aimed at the full frame.
- **Two defects are deliberately left unfixed** and documented in `CLAUDE.md`.
  Only the second carries the re-run rationale: label-encoding every target
  changes every `sys_fixed` figure in `RESULTS.md`. The first —
  `leakage_warnings` hard-coded to `[]` (`feature_engineer.py:172`) — is simply
  not fixed, and the field a reader takes for a leakage audit is always empty.
  Read that section before "tidying" either.
- **A clean gate is not a correct pipeline.** It means one specific class of
  error is absent.

---

## The same discipline, in two other repositories

- **[Autonomous-Research-Report-Agent](https://github.com/shiva-shivanibokka/Autonomous-Research-Report-Agent)**
  — three of four quality scores were the model's estimate of quantities its
  own prompt defined as arithmetic, and one shipped demonstrably wrong. Fixed by
  counting those three and labelling the fourth, which is a real judgement:
  *compute what is countable.*
- **[CodePilot-SWE](https://github.com/shiva-shivanibokka/CodePilot-SWE)** —
  published benchmark figures were restated from prose and memory. An external
  audit checked them against committed data and made four findings — three
  figures it could not re-derive and one undisclosed caveat. Fixed with a single
  re-derivation command: *recompute every number you publish.* Read that one
  for how the audit's own correction went wrong.

Enforce the rule, count what is countable, re-derive what you publish. The same
instinct each time — **the model talks, the code decides.**
