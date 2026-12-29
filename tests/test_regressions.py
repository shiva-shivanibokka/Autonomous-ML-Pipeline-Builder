"""
tests.test_regressions — one test per bug that shipped.

The E2B tests deserve a word. The E2B backend is the only execution backend
production allows, and it had never been exercised: CI runs the subprocess
backend, so 45 green tests said nothing about the code path the app refuses to
boot without. These tests cover it without a network call or an E2B account, by
checking the two things that were actually wrong — the package's call surface,
and how a failed execution is turned into text.
"""

import json
import pathlib
import sys

import pytest

from core.store import RunStore
from sandbox.executor import (
    _execute_subprocess,
    _format_execution_error,
    _output_csv_for,
    _rewrite_path_constant,
)

# ── E2B: the pinned package must expose what executor.py calls ────────────────


def test_e2b_package_exposes_the_api_the_executor_calls():
    """
    requirements.txt pinned e2b-code-interpreter==0.0.10 — yanked on PyPI —
    while sandbox/executor.py was written against the v1+ API. The pinned
    package exported CodeInterpreter with exec_cell()/.process/.filesystem;
    the code calls Sandbox with run_code()/.commands/.files. Nothing failed
    in CI because CI never touches this backend.
    """
    e2b = pytest.importorskip(
        "e2b_code_interpreter", reason="E2B extra not installed in this environment"
    )

    assert hasattr(e2b, "Sandbox"), (
        "e2b_code_interpreter has no Sandbox — the pin is on a version whose "
        "API does not match sandbox/executor.py"
    )
    for attr in ("run_code", "commands", "files", "kill"):
        assert hasattr(e2b.Sandbox, attr), f"Sandbox.{attr} missing from this version"


class _FakeExecutionError:
    """Mirrors e2b's ExecutionError: a single object, never a list."""

    name = "ValueError"
    value = "could not convert string to float: 'abc'"
    traceback = 'Traceback (most recent call last):\n  File "<cell>", line 3'


def test_execution_error_is_rendered_not_iterated():
    """
    The old code did `"\\n".join(str(e) for e in (execution.error or []))`.
    With no error that is harmlessly empty; with an error it raises TypeError —
    so the sandbox blew up on exactly the failures the self-correction loop was
    built to recover from.
    """
    text = _format_execution_error(_FakeExecutionError())
    assert "ValueError" in text
    assert "could not convert" in text
    assert "Traceback" in text


def test_no_execution_error_renders_empty():
    assert _format_execution_error(None) == ""


# ── Subprocess backend ────────────────────────────────────────────────────────


@pytest.mark.parametrize(
    "declaration",
    [
        "INPUT_CSV_PATH = '/data/input.csv'",
        'INPUT_CSV_PATH = "/data/input.csv"',
        "INPUT_CSV_PATH='/data/input.csv'",
        "INPUT_CSV_PATH  =  '/data/input.csv'",
    ],
)
def test_csv_path_is_injected_whatever_quotes_the_model_used(declaration):
    """
    Injection used to be an exact-string replace against single quotes. Any
    other spelling silently did nothing, the script went looking for
    /data/input.csv on the host, and the self-correction loop then spent three
    LLM calls trying to fix a bug that belonged to the harness.
    """
    code = f"{declaration}\nimport pandas as pd\n"
    out = _rewrite_path_constant(code, "INPUT_CSV_PATH", "/tmp/real.csv")

    assert "/data/input.csv" not in out
    assert "/tmp/real.csv" in out


def test_missing_declaration_is_added_rather_than_ignored():
    out = _rewrite_path_constant("import pandas as pd\n", "INPUT_CSV_PATH", "/tmp/a.csv")
    assert out.startswith("INPUT_CSV_PATH = '/tmp/a.csv'")


def test_only_the_first_declaration_is_rewritten():
    code = "INPUT_CSV_PATH = '/data/input.csv'\nprint(INPUT_CSV_PATH)\n"
    out = _rewrite_path_constant(code, "INPUT_CSV_PATH", "/tmp/a.csv")
    assert out.count("INPUT_CSV_PATH") == 2  # the assignment and the print


def test_generated_code_runs_under_this_interpreter():
    """
    The subprocess backend invoked bare "python". Inside a venv that is the
    wrong interpreter, and on a slim container or most Linux hosts there is no
    "python" on PATH at all — the sandbox simply could not start.
    """
    result = _execute_subprocess("import sys; print(sys.executable)", "", 60)
    assert result["success"], result["stderr"]
    assert result["stdout"].strip() == sys.executable


@pytest.mark.parametrize(
    "csv_path,expected_tail",
    [
        ("/tmp/data.csv", "data_processed.csv"),
        # `csv_path.replace(".csv", "_processed.csv")` rewrote EVERY occurrence,
        # so a ".csv" in a parent directory got mangled too.
        ("/a.csv.d/b.csv", "b_processed.csv"),
        ("", ""),  # no CSV supplied — must not raise
    ],
)
def test_output_csv_path_is_derived_safely(csv_path, expected_tail):
    out = _output_csv_for(csv_path)
    if expected_tail:
        assert out.endswith(expected_tail)
        assert "a.csv.d" not in out or "/a.csv.d/" in out.replace("\\", "/")
    else:
        assert out == ""


# ── Run store ─────────────────────────────────────────────────────────────────


def test_update_on_an_unknown_id_persists_instead_of_vanishing(tmp_path):
    """
    update() built a record when the row was missing and then ran an UPDATE
    that matched nothing, so the write was dropped silently. That is the path a
    crashing run takes to report itself failed after a TTL sweep.
    """
    store = RunStore(db_path=tmp_path / "runs.db")
    store.update("deadbeef" * 4, 1000.0, status="failed", error="worker died")

    record = store.get("deadbeef" * 4)
    assert record is not None, "the failure write disappeared"
    assert record["status"] == "failed"
    assert record["error"] == "worker died"


def test_update_preserves_created_at_so_the_ttl_still_expires_it(tmp_path):
    store = RunStore(db_path=tmp_path / "runs.db", ttl_seconds=100)
    store.create("a" * 32, 1000.0)
    store.update("a" * 32, 1050.0, status="running")

    # A later create triggers the sweep; the old run is past its TTL by then.
    store.create("b" * 32, 2000.0)
    assert store.get("a" * 32) is None, "updating a run reset its age"


# ── Shared LLM output parsing ─────────────────────────────────────────────────


@pytest.mark.parametrize(
    "raw",
    [
        '{"a": 1}',
        'Here is the JSON: {"a": 1}',
        # Greedy `\{.*\}` under DOTALL spanned from the first brace to the last,
        # so a closing sentence with a brace in it broke the parse. The
        # orchestrator raises when its plan will not parse — one stray brace
        # failed the entire run at step 1.
        '{"a": 1}\nNote: set {b} later.',
        '{"a": 1}\n{"b": 2}',
        '```json\n{"a": 1}\n```',
    ],
)
def test_json_survives_prose_on_either_side(raw):
    from core.llm_utils import extract_json, strip_fences

    assert json.loads(extract_json(strip_fences(raw))) == {"a": 1}


def test_nested_json_is_extracted_whole():
    from core.llm_utils import extract_json

    got = json.loads(extract_json('text {"a": {"b": [1, 2]}} tail {x}'))
    assert got == {"a": {"b": [1, 2]}}


def test_text_with_no_json_is_returned_for_a_clear_error():
    from core.llm_utils import extract_json

    assert extract_json("sorry, I cannot help") == "sorry, I cannot help"


# ── Generated deployment artifacts ────────────────────────────────────────────


def test_generated_api_types_categoricals_as_strings_not_floats():
    """
    The deployment agent typed every feature as float, categoricals included,
    in both the LLM prompt and the OpenAPI spec — while model_trainer had
    already recorded the real dtypes in feature_schema. The served pipeline
    expects raw strings for those columns, so the generated request model
    contradicted the model it was serving.
    """
    from agents.deployment_agent import _feature_fields, _generate_openapi_spec

    state = {
        "feature_schema": [
            {"name": "age", "dtype": "int64"},
            {"name": "income", "dtype": "float64"},
            {"name": "city", "dtype": "object"},
            {"name": "is_member", "dtype": "bool"},
        ]
    }
    spec = _generate_openapi_spec(
        "lightgbm", "classification", _feature_fields(state), "churn"
    )
    props = spec["paths"]["/predict"]["post"]["requestBody"]["content"][
        "application/json"
    ]["schema"]["properties"]

    assert props["age"]["type"] == "integer"
    assert props["income"]["type"] == "number"
    assert props["city"]["type"] == "string"
    assert props["is_member"]["type"] == "boolean"


def test_every_feature_reaches_the_spec():
    """`feature_names[:20]` silently produced a spec missing later columns."""
    from agents.deployment_agent import _feature_fields, _generate_openapi_spec

    state = {
        "feature_schema": [
            {"name": f"f{i}", "dtype": "float64"} for i in range(30)
        ]
    }
    spec = _generate_openapi_spec("xgboost", "regression", _feature_fields(state), "y")
    props = spec["paths"]["/predict"]["post"]["requestBody"]["content"][
        "application/json"
    ]["schema"]["properties"]

    assert len(props) == 30


def test_generated_dockerfile_runs_as_non_root():
    """The repo's own image is non-root; the one it hands users should be too."""
    from agents.deployment_agent import DOCKERFILE_TEMPLATE

    assert "USER appuser" in DOCKERFILE_TEMPLATE


# ── RAG context budget ────────────────────────────────────────────────────────


def test_one_oversized_doc_does_not_wipe_out_the_context():
    """
    The budget loop used `break`, so a single doc grown past max_chars returned
    no grounding at all for any query that ranked it first.
    """
    from core.rag import retriever

    class _KB:
        def retrieve(self, query, k=3):
            return [
                {"title": "big", "source": "big.md", "text": "x" * 5000},
                {"title": "small", "source": "small.md", "text": "useful guidance"},
            ]

    original = retriever.get_knowledge_base
    retriever.get_knowledge_base = lambda: _KB()
    try:
        ctx = retriever.retrieve_context("anything", max_chars=1800)
    finally:
        retriever.get_knowledge_base = original

    assert "useful guidance" in ctx


# ── Generated code artifacts must be code, not JSON ───────────────────────────


CODE_SAMPLE = "import os\nprint(1)\n"


@pytest.mark.parametrize(
    "wrapper",
    [
        lambda c: c,
        lambda c: json.dumps({"code": c}),
        lambda c: json.dumps({"pipeline.py": c}),
        lambda c: "```python\n" + c + "```",
        lambda c: "```json\n" + json.dumps({"code": c}) + "\n```",
    ],
)
def test_source_is_recovered_from_a_json_wrapped_reply(wrapper):
    """
    build_system_prompt appended "Respond ONLY with valid JSON" to every agent
    prompt, including the two that ask for raw Python. The model obeyed the
    JSON rule, so the pipeline.py and fastapi_endpoint.py in the downloadable
    "runnable bundle" were JSON documents with a .py name.
    """
    from core.llm_utils import extract_code

    assert extract_code(wrapper(CODE_SAMPLE)).strip() == CODE_SAMPLE.strip()


def test_unwrapping_never_mangles_code_that_merely_contains_a_dict():
    """Being wrong in this direction would corrupt working source."""
    from core.llm_utils import extract_code

    src = 'CONFIG = {"a": 1}\nprint(CONFIG)\n'
    assert extract_code(src).strip() == src.strip()


def test_code_prompts_do_not_demand_json():
    from agents.code_generator import PIPELINE_CODE_PROMPT
    from agents.deployment_agent import FASTAPI_PROMPT

    for prompt in (PIPELINE_CODE_PROMPT, FASTAPI_PROMPT):
        assert "valid JSON" not in prompt
        assert "raw file contents" in prompt


def test_schema_prompts_still_demand_json():
    from agents.data_analyst import SYSTEM_PROMPT

    assert "valid JSON" in SYSTEM_PROMPT


def test_trailing_fenced_block_after_the_module_is_cut():
    """
    Observed on a real run: the model wrote pipeline.py, then appended a fenced
    list of pinned requirements. strip_fences only helps when a fence wraps the
    whole reply, so the .py artifact carried a requirements block from line 499
    and would not parse.
    """
    import ast

    from core.llm_utils import extract_code

    reply = (
        "import os\n\n\ndef main():\n    return 1\n\n"
        "```\nscikit-learn==1.3.0\nlightgbm==4.0.0\n```\n"
    )
    out = extract_code(reply)
    ast.parse(out)  # raises if the fence survived
    assert "scikit-learn==1.3.0" not in out
    assert "def main" in out


def test_a_module_that_already_parses_is_left_alone():
    """Never cut working code — including a fence inside a docstring."""
    from core.llm_utils import extract_code

    src = 'def f():\n    """Usage:\n\n    ```\n    f()\n    ```\n    """\n    return 1\n'
    assert extract_code(src).strip() == src.strip()


# ── SHAP explainability ───────────────────────────────────────────────────────


def test_multiclass_shap_values_are_reduced_to_one_matrix():
    """
    Older SHAP returned a list per class and the code sliced [1]. Newer SHAP
    returns a single (samples, features, classes) ndarray, which is not a list,
    so the slice never ran and a 3-D array reached summary_plot — which reads
    3-D as *interaction* values and drew a one-feature interaction chart instead
    of the ranked feature-importance summary. It still looked like a plot, so
    nothing caught it until someone looked at the picture.
    """
    import numpy as np

    from agents.evaluator import _positive_class_values

    # New shap: 3-D ndarray.
    arr = np.zeros((10, 4, 2))
    arr[:, :, 1] = 7.0
    out = _positive_class_values(arr)
    assert out.ndim == 2 and out.shape == (10, 4)
    assert (out == 7.0).all(), "took the wrong class slice"

    # Old shap: list of per-class arrays.
    out = _positive_class_values([np.zeros((10, 4)), np.full((10, 4), 7.0)])
    assert out.shape == (10, 4) and (out == 7.0).all()

    # Regression / single output: already 2-D, left alone.
    out = _positive_class_values(np.full((10, 4), 3.0))
    assert out.shape == (10, 4) and (out == 3.0).all()


def test_shap_plot_palette_matches_the_console():
    """The plot is embedded in a dark page; a white figure looks pasted on."""
    from agents.evaluator import _PLOT_ACCENT, _PLOT_BG

    css = pathlib.Path(__file__).resolve().parents[1] / "web" / "app" / "globals.css"
    text = css.read_text(encoding="utf-8")
    assert _PLOT_BG in text, "plot background is not one of the CSS tokens"
    assert _PLOT_ACCENT in text, "plot accent is not one of the CSS tokens"


# ── The generated pipeline.py used to leak ───────────────────────────────────


def test_the_codegen_grounding_retrieves_the_leakage_doc():
    """
    The script the user downloads global-scaled before splitting, and nothing
    in its prompt said not to. Two things let that happen: the mandated shape
    was `preprocess(df)` then split, and this retrieval asked only about
    serving and serialisation, so knowledge/data_leakage.md never reached the
    model that wrote the script.

    Asserting the query string contains the word "leakage" would be
    decoration — it could not fail for any query that still retrieves the
    wrong documents.

    This calls retrieve_context, the function the agent actually calls, not
    the retriever underneath it. The difference is load-bearing: a first
    version of this test asserted on retrieve().ranking, and retrieve_context
    applies an 1800-character budget on top of that ranking, skipping any
    block that would overflow it. Lower the budget below this doc's 964
    characters, or let the doc grow past 1800, and the agent receives no
    grounding at all while the ranking is untouched — green test, zero
    grounding. Pinning the returned string closes that.
    """
    from agents.code_generator import GROUNDING_QUERY
    from core.rag import retrieve_context

    grounding = retrieve_context(
        GROUNDING_QUERY.format(task_type="classification"), k=2
    )
    assert "data leakage" in grounding.lower(), (
        "the leakage doc is not reaching the prompt that writes pipeline.py; "
        f"got {grounding[:200]!r}"
    )


def test_the_codegen_prompt_fits_only_inside_the_pipeline():
    """
    The prompt must not go back to asking for `preprocess(df)` applied to the
    whole frame. It now mandates an unfitted ColumnTransformer plus a fit that
    happens only inside `train()`, and says so in words as well.

    Checked as two conditions, because either alone is weak: the shape has to
    be there, and the old shape has to be gone.
    """
    from agents.code_generator import PIPELINE_CODE_PROMPT

    assert "build_preprocessor(X)" in PIPELINE_CODE_PROMPT
    assert "must not call fit or fit_transform" in PIPELINE_CODE_PROMPT
    assert "splits into train/test FIRST" in PIPELINE_CODE_PROMPT
    # Keyed to the function name, not to a whole sentence. The first version
    # of this line matched one byte-exact sentence, so a reversion worded even
    # slightly differently would have passed it.
    assert "preprocess(df)" not in PIPELINE_CODE_PROMPT, (
        "the old shape is back; mandating preprocess(df) is what produced the "
        "global scaler in the shipped script"
    )


# ── The AST gate on generated code ───────────────────────────────────────────

_CLEAN_SCRIPT = '''
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split

def build_preprocessor(X):
    return ColumnTransformer([("num", StandardScaler(), list(X.columns))])

def train(X_train, y_train):
    pipe = Pipeline([("prep", build_preprocessor(X_train)),
                     ("model", RandomForestClassifier())])
    pipe.fit(X_train, y_train)
    return pipe

def main():
    df = pd.read_csv("in.csv")
    X, y = df.drop(columns=["t"]), df["t"]
    X_train, X_test, y_train, y_test = train_test_split(X, y)
    model = train(X_train, y_train)
'''


def test_the_gate_flags_the_pipeline_this_repo_actually_shipped():
    """
    The real artifact, not a fixture. The recorded demo's pipeline.py fits a
    StandardScaler on every row inside preprocess(), with the split 218 lines
    later, and it was downloadable from the live console for months.

    A gate that cannot catch the bug it was written for is decoration, so this
    runs it over that exact file. If the artifact is ever regenerated by the
    fixed prompt this test should start failing — at which point delete it and
    say so in the README, rather than weakening the gate.
    """
    from agents.code_generator import leakage_violations

    shipped = (
        pathlib.Path(__file__).resolve().parents[1]
        / "web" / "public" / "demo" / "artifacts" / "pipeline.py"
    )
    violations = leakage_violations(shipped.read_text(encoding="utf-8"))
    assert violations, "the gate missed the leak it exists to catch"
    assert any("preprocess" in v for v in violations), (
        f"expected the fit inside preprocess() to be named; got {violations}"
    )


def test_the_gate_passes_the_shape_the_prompt_asks_for():
    """The contract's own shape must not trip the gate, or it gets switched off."""
    from agents.code_generator import leakage_violations

    assert leakage_violations(_CLEAN_SCRIPT) == []


def test_the_gate_allows_a_transformer_fitting_inside_its_own_fit():
    """
    A script may define its own sklearn-style transformer. One that fits inside
    its own `fit()` is correct — the Pipeline calls it per fold — so flagging it
    would reject the pattern the prompt is trying to encourage.
    """
    from agents.code_generator import leakage_violations

    code = '''
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.preprocessing import StandardScaler

class Scaled(BaseEstimator, TransformerMixin):
    def fit(self, X, y=None):
        self._inner = StandardScaler()
        self._inner.fit(X)
        return self

    def transform(self, X):
        return self._inner.transform(X)
'''
    assert leakage_violations(code) == []


def test_the_gate_names_a_module_level_fit():
    """The worst case: fitted at import, on whatever frame is in scope."""
    from agents.code_generator import leakage_violations

    code = (
        "import pandas as pd\n"
        "from sklearn.preprocessing import StandardScaler\n"
        "df = pd.read_csv('in.csv')\n"
        "df[:] = StandardScaler().fit_transform(df)\n"
    )
    violations = leakage_violations(code)
    assert len(violations) == 1
    assert "line 4" in violations[0] and "module level" in violations[0]


def test_the_code_generator_actually_runs_the_gate(tmp_path, monkeypatch):
    """
    The gate being importable is not the same as the gate running. This drives
    the node with a fake LLM that returns a leaky script and asserts the run's
    own logs say so — if the call is ever deleted from run_code_generator, the
    unit tests above all still pass and this one does not.
    """
    import agents.code_generator as cg

    leaky = (
        "import pandas as pd\n"
        "from sklearn.preprocessing import StandardScaler\n"
        "def preprocess(df):\n"
        "    return StandardScaler().fit_transform(df)\n"
    )

    class _Resp:
        content = leaky

    class _FakeLLM:
        def __init__(self):
            self.calls = 0

        def invoke(self, messages):
            self.calls += 1
            return _Resp()  # never improves, so the warning must survive

    fake = _FakeLLM()
    monkeypatch.setattr(cg, "get_codegen_llm", lambda **kw: fake)
    monkeypatch.setattr(
        "sandbox.executor.execute_with_retry",
        lambda **kw: {"success": True, "stdout": "SYNTAX_OK", "final_code": "",
                      "attempts": 1, "last_error": "", "output_csv_path": ""},
    )

    out = cg.run_code_generator({
        "provider": "anthropic",
        "api_key": "not-a-real-key",
        "output_dir": str(tmp_path),
        "csv_path": "",
        "evaluation_result": {"winner_model": "random_forest"},
        "dataset_profile": {"task_type": "classification", "target_column": "t"},
        "feature_result": {},
        "model_results": {"random_forest": {"metrics": {"auc": 0.8}}},
        "logs": [],
    })

    joined = "\n".join(out["logs"])
    assert "Leakage gate" in joined, f"the gate did not run; logs were:\n{joined}"
    assert "WARNING" in joined and "still fits outside train()" in joined
    assert fake.calls >= 2, "the corrective round-trip was not attempted"


def test_a_correction_that_does_not_parse_is_rejected(tmp_path, monkeypatch):
    """
    leakage_violations() reports an unparseable script as exactly ONE violation
    ("the script does not parse"). So a correction that is syntactically broken
    scores 1 against an original's 2, which reads as an improvement to a bare
    count comparison — and would be shipped.

    This drives the node with an original that has two violations and a
    "correction" that is garbage, and asserts the garbage is not what comes out.
    """
    import agents.code_generator as cg

    two_violations = (
        "import pandas as pd\n"
        "from sklearn.preprocessing import StandardScaler\n"
        "def preprocess(df):\n"
        "    df = StandardScaler().fit_transform(df)\n"
        "    return StandardScaler().fit_transform(df)\n"
    )
    assert len(cg.leakage_violations(two_violations)) == 2
    garbage = "def train(X, y)\n    return 1\n"
    assert len(cg.leakage_violations(garbage)) == 1, "premise of this test"

    class _Resp:
        def __init__(self, content):
            self.content = content

    class _FakeLLM:
        def __init__(self):
            self.calls = 0

        def invoke(self, messages):
            self.calls += 1
            return _Resp(two_violations if self.calls == 1 else garbage)

    monkeypatch.setattr(cg, "get_codegen_llm", lambda **kw: _FakeLLM())
    monkeypatch.setattr(
        "sandbox.executor.execute_with_retry",
        lambda **kw: {"success": True, "stdout": "SYNTAX_OK", "final_code": "",
                      "attempts": 1, "last_error": "", "output_csv_path": ""},
    )

    out = cg.run_code_generator({
        "provider": "anthropic",
        "api_key": "not-a-real-key",
        "output_dir": str(tmp_path),
        "csv_path": "",
        "evaluation_result": {"winner_model": "random_forest"},
        "dataset_profile": {"task_type": "classification", "target_column": "t"},
        "feature_result": {},
        "model_results": {"random_forest": {"metrics": {"auc": 0.8}}},
        "logs": [],
    })

    shipped = out["deployment_artifacts"]["pipeline_code"]
    assert shipped.strip() != garbage.strip(), (
        "a correction that does not parse was accepted as an improvement"
    )
    import ast as _ast
    _ast.parse(shipped)  # whatever shipped must at least be Python


def test_the_gate_catches_statistics_that_never_say_fit():
    """
    sklearn's module-level helpers compute column statistics across every row
    they are handed and contain no `fit` anywhere. They read as stateless
    one-liners, which is why a model writes them, and the first version of the
    gate — which only looked at `.fit*` attribute calls — returned clean for
    all of them.
    """
    from agents.code_generator import leakage_violations

    bare = (
        "from sklearn.preprocessing import scale\n"
        "def preprocess(df):\n"
        "    df['a'] = scale(df['a'])\n"
        "    return df\n"
    )
    attr = (
        "import sklearn.preprocessing as skp\n"
        "def preprocess(df):\n"
        "    return skp.quantile_transform(df)\n"
    )
    assert leakage_violations(bare), "a bare-name fitting function slipped through"
    assert leakage_violations(attr), "a module-qualified one slipped through"


def test_only_a_class_method_may_fit_itself():
    """
    The transformer exemption must be for a transformer, not for any function
    that happens to be called `fit_transform`. The first version matched on the
    name alone, so a module-level `def fit_transform(df)` whitelisted its own
    body and everything it called — a one-line rename defeated the gate.
    """
    from agents.code_generator import leakage_violations

    method = (
        "from sklearn.preprocessing import StandardScaler\n"
        "class T:\n"
        "    def fit(self, X, y=None):\n"
        "        self.s = StandardScaler()\n"
        "        self.s.fit(X)\n"
        "        return self\n"
    )
    bare_function = (
        "from sklearn.preprocessing import StandardScaler\n"
        "def fit_transform(df):\n"
        "    return StandardScaler().fit_transform(df)\n"
    )
    assert leakage_violations(method) == [], "a real transformer was flagged"
    assert leakage_violations(bare_function), "the name-only loophole is open"


def test_relabelling_the_target_is_not_a_violation():
    """
    LabelEncoder().fit_transform(y) on the full target column learns a class
    vocabulary, not a statistic — the trainer does exactly this at
    model_trainer.py:434. Flagging it burns a corrective round-trip and prints
    a leakage warning over a correct script, which is how a gate gets switched
    off.
    """
    from agents.code_generator import leakage_violations

    code = (
        "from sklearn.preprocessing import LabelEncoder\n"
        "def main():\n"
        "    y = LabelEncoder().fit_transform(df['target'])\n"
    )
    assert leakage_violations(code) == []


def test_a_correction_that_is_only_a_fragment_is_rejected(tmp_path, monkeypatch):
    """
    "Return ONLY the corrected code" very often gets back only the function
    that changed. A two-line `def train(X, y): return 1` parses, has zero
    violations, beats a two-violation original on count, and would replace the
    whole script — after which the run log reports it clean.
    """
    import agents.code_generator as cg

    original = (
        "import pandas as pd\n"
        "from sklearn.preprocessing import StandardScaler\n"
        "def preprocess(df):\n"
        "    df = StandardScaler().fit_transform(df)\n"
        "    return StandardScaler().fit_transform(df)\n"
        "def train(X_train, y_train):\n"
        "    return None\n"
        "def evaluate(model, X_test, y_test):\n"
        "    return {}\n"
        "def main():\n"
        "    pass\n"
    )
    fragment = "def train(X, y):\n    return 1\n"
    assert len(cg.leakage_violations(original)) == 2, "premise"
    assert cg.leakage_violations(fragment) == [], "premise: the fragment looks clean"

    class _Resp:
        def __init__(self, content):
            self.content = content

    class _FakeLLM:
        def __init__(self):
            self.calls = 0

        def invoke(self, messages):
            self.calls += 1
            return _Resp(original if self.calls == 1 else fragment)

    monkeypatch.setattr(cg, "get_codegen_llm", lambda **kw: _FakeLLM())
    monkeypatch.setattr(
        "sandbox.executor.execute_with_retry",
        lambda **kw: {"success": True, "stdout": "SYNTAX_OK", "final_code": "",
                      "attempts": 1, "last_error": "", "output_csv_path": ""},
    )

    out = cg.run_code_generator({
        "provider": "anthropic",
        "api_key": "not-a-real-key",
        "output_dir": str(tmp_path),
        "csv_path": "",
        "evaluation_result": {"winner_model": "random_forest"},
        "dataset_profile": {"task_type": "classification", "target_column": "t"},
        "feature_result": {},
        "model_results": {"random_forest": {"metrics": {"auc": 0.8}}},
        "logs": [],
    })

    shipped = out["deployment_artifacts"]["pipeline_code"]
    assert shipped.strip() != fragment.strip(), "a fragment replaced the whole script"
    assert "WARNING" in "\n".join(out["logs"]), (
        "the original still leaks, so the run must say so rather than report clean"
    )


def test_the_bundle_can_install_what_the_endpoint_imports():
    """
    The bundle ships one requirements.txt covering both pipeline.py and
    fastapi_endpoint.py, and the generated Dockerfile installs only that file
    before running the endpoint. It listed the eight training packages and none
    of the serving ones, so `docker build` succeeded and the container died on
    `import fastapi`.

    Keyed to the prompt, which is the source of truth for what the endpoint
    will import -- not to a hand-written list that can drift from it.
    """
    import re

    from agents.code_generator import REQUIREMENTS_TEMPLATE
    from agents.deployment_agent import FASTAPI_PROMPT

    mandated = re.search(r"Imports: ([^\n]+)", FASTAPI_PROMPT)
    assert mandated, "the prompt no longer states which libraries it mandates"
    libs = {lib.strip() for lib in mandated.group(1).split(",") if lib.strip()}
    libs.add("prometheus_client")  # item 7 of the same prompt

    pinned = {
        line.split(">=")[0].split("==")[0].strip().replace("-", "_").lower()
        for line in REQUIREMENTS_TEMPLATE.splitlines()
        if line.strip()
    }
    missing = {lib for lib in libs if lib.replace("-", "_").lower() not in pinned}
    assert not missing, (
        f"the endpoint will import {sorted(missing)} and requirements.txt does "
        f"not install them, so the container cannot start"
    )


def test_the_demo_endpoints_imports_are_all_installable():
    """
    The same check against a real generated artifact rather than the prompt:
    whatever the model actually emitted must be installable.
    """
    import ast
    import pathlib
    import sys

    from agents.code_generator import REQUIREMENTS_TEMPLATE

    endpoint = pathlib.Path("web/public/demo/artifacts/fastapi_endpoint.py")
    if not endpoint.exists():
        pytest.skip("the recorded demo bundle is not present")

    tree = ast.parse(endpoint.read_text(encoding="utf-8"))
    roots = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            roots.update(a.name.split(".")[0] for a in node.names)
        elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
            roots.add(node.module.split(".")[0])

    third_party = {r for r in roots if r not in sys.stdlib_module_names}
    pinned = {
        line.split(">=")[0].split("==")[0].strip().replace("-", "_").lower()
        for line in REQUIREMENTS_TEMPLATE.splitlines()
        if line.strip()
    }
    missing = {r for r in third_party if r.replace("-", "_").lower() not in pinned}
    assert not missing, f"the recorded endpoint imports uninstallable {sorted(missing)}"


def test_an_identifier_column_does_not_become_a_feature():
    """
    customerID reached the shipped model.pkl's feature_names_in_ and was
    one-hot encoded, although the demo's own business problem says it is an
    identifier and feature_engineer.py:42 instructs the model to drop such
    columns. The prompt asked and was ignored.
    """
    import pandas as pd

    from agents.model_trainer import _identifier_columns

    df = pd.DataFrame(
        {
            "customerID": [f"ID-{i}" for i in range(20)],  # all distinct, object
            "plan": ["a", "b"] * 10,  # repeats: a real categorical
            "charges": [float(i) * 1.5 for i in range(20)],  # all distinct, numeric
        }
    )
    dropped = _identifier_columns(df)
    assert "customerID" in dropped, "a per-row-unique string column is not a feature"
    assert "plan" not in dropped, "a repeating categorical was dropped"
    assert "charges" not in dropped, (
        "an all-distinct NUMERIC column is a continuous measurement, not an "
        "identifier -- dropping it would silently remove signal"
    )
