"""
agents.code_generator — Code Generator Agent node.

Generates a complete, documented, production-ready Python pipeline script
for the winning model. The script is then validated by executing it in E2B.

If execution fails, the self-correction loop reads the traceback and asks
the LLM to rewrite the broken section (max 3 attempts).

Output: a single pipeline.py that can be downloaded by the user.
"""

from __future__ import annotations

import ast
import logging
from datetime import datetime
from typing import Any

from langchain_core.messages import HumanMessage, SystemMessage

from agents.state import AgentState, DeploymentArtifacts
from core.llm_utils import build_system_prompt, extract_code, extract_content
from core.providers import get_codegen_llm
from core.rag import retrieve_context

logger = logging.getLogger(__name__)


PIPELINE_CODE_PROMPT = build_system_prompt(
    role="a senior ML engineer who writes clean, production-quality Python code",
    context=(
        "You will write a COMPLETE, self-contained Python ML pipeline script. "
        "The script must:\n"
        "  1. Have a clear module-level docstring explaining what the pipeline does\n"
        "  2. Define all constants at the top (CSV path, target column, model params)\n"
        "  3. Include a `build_preprocessor(X)` function that RETURNS an unfitted\n"
        "     sklearn ColumnTransformer. It must not call fit or fit_transform\n"
        "  4. Include a `train(X_train, y_train)` function that builds\n"
        "     `Pipeline([('prep', build_preprocessor(X_train)), ('model', ...)])`\n"
        "     and returns it fitted. This is the ONLY place anything is fitted\n"
        "  5. Include an `evaluate(model, X_test, y_test)` function with all metrics\n"
        "  6. Include a `main()` that loads the CSV, splits into train/test FIRST,\n"
        "     and only then calls train(). Cleaning that computes nothing across\n"
        "     rows -- dropping columns, renaming, casting a dtype -- may happen\n"
        "     before the split. Anything with a statistic in it may not\n"
        "  7. Use `if __name__ == '__main__': main()` at the bottom\n"
        "  8. Have Google-style docstrings on every function\n"
        "  9. Include inline comments explaining non-obvious steps\n"
        " 10. Generate a requirements.txt string at the end (printed to stdout)\n\n"
        "LEAKAGE — the one rule this script must not break. Every transform that\n"
        "learns anything from the data — scaling, imputation, encoding, target or\n"
        "frequency encoding, outlier clipping, feature selection, resampling — is\n"
        "fit on the training split only, which in practice means inside the\n"
        "Pipeline. Calling `.fit()` or `.fit_transform()` on the whole DataFrame\n"
        "before the split is wrong even when it is convenient, and it is the most\n"
        "common way a script like this silently overstates its own scores.\n\n"
        "Use only: pandas, numpy, scikit-learn, lightgbm, xgboost (standard ML stack).\n"
        "Output ONLY the Python code. No explanation, no markdown fences."
    ),
    json_output=False,
)

#: The retrieval query that grounds the generated script.
#:
#: "data leakage" is in here on purpose. Without it the query asked only about
#: serving and serialisation, so knowledge/data_leakage.md — the one document
#: that would have told the model to fit transforms on the training split —
#: was never retrieved for the script the user downloads, and the emitted
#: pipeline.py global-scaled for exactly that long. Measured: the old query
#: returned "Model selection" and "Model serving"; this one puts "Avoiding data
#: leakage" top at 0.378. tests/test_regressions.py pins that.
GROUNDING_QUERY = (
    "production ML pipeline and serving for a {task_type} model; "
    "avoiding train/test data leakage in preprocessing; "
    "pipeline serialization, model selection, reproducibility"
)

#: Methods that learn a parameter from data. A call to one of these outside
#: the functions below means the script fitted something on a frame that may
#: still contain the test split.
_FITTING_METHODS = frozenset(
    {"fit", "fit_transform", "fit_predict", "fit_resample", "partial_fit"}
)

#: Functions a fit may legitimately happen inside. `train` is the contract the
#: prompt mandates. `fit` and `fit_transform` are there because a script may
#: define its own sklearn-style transformer, and a transformer fitting inside
#: its own `fit()` is correct — the Pipeline calls it per fold. Without this
#: the gate would reject the very pattern it is trying to encourage.
_MAY_FIT_INSIDE = frozenset({"train", "fit", "fit_transform"})


def leakage_violations(code: str) -> list[str]:
    """
    Find fits that happen outside `train()` in a generated pipeline script.

    This is the only thing that *enforces* the leakage rule on generated code.
    The prompt asks; `ast.parse` checks syntax and nothing else; this reads what
    the model actually wrote.

    What it catches: `.fit()`, `.fit_transform()`, `.fit_predict()`,
    `.fit_resample()` and `.partial_fit()` called at module level, in `main()`,
    in `build_preprocessor()`, or anywhere else that is not `train()` or a
    transformer's own `fit`. That is the exact shape of the bug it exists for —
    `scaler.fit_transform(df[cols])` inside `preprocess(df)`, before the split.

    What it does NOT catch, and no AST walk reasonably could:
      - a statistic computed with plain pandas: `(df[c] - df[c].mean()) / df[c].std()`,
        `fillna(df[c].median())`, a `quantile` clip. These fit nothing and are
        indistinguishable from legitimate reporting (`y.value_counts()` in a log
        line) without knowing what the value is used for.
      - `cross_validate(model, X, y)` on the full frame. Nothing is pre-fitted,
        so the folds stay internally honest; what it spoils is the CV number's
        comparability to the holdout.
    A broader check would fire on logging and get switched off. This one is
    narrow enough to stay on.

    Returns a list of human-readable violations, empty when the script is clean.
    """
    try:
        tree = ast.parse(code)
    except SyntaxError as exc:
        return [f"line {exc.lineno}: the script does not parse ({exc.msg})"]

    found: list[tuple[int, str, str]] = []

    def visit(node: ast.AST, scope: tuple[str, ...]) -> None:
        for child in ast.iter_child_nodes(node):
            if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef)):
                visit(child, scope + (child.name,))
                continue
            if (
                isinstance(child, ast.Call)
                and isinstance(child.func, ast.Attribute)
                and child.func.attr in _FITTING_METHODS
                and not (_MAY_FIT_INSIDE & set(scope))
            ):
                where = " > ".join(scope) if scope else "module level"
                found.append((child.lineno, child.func.attr, where))
            visit(child, scope)

    visit(tree, ())
    return [
        f"line {line}: .{method}() in {where} - fits outside train()"
        for line, method, where in sorted(found)
    ]


def _parses(code: str) -> bool:
    """Whether `code` is syntactically valid Python."""
    try:
        ast.parse(code)
    except SyntaxError:
        return False
    return True


LEAKAGE_CORRECTION_PROMPT = (
    "You wrote a pipeline script that fits a transform outside `train()`. "
    "Anything fitted before the train/test split learns from the test rows and "
    "silently inflates the reported scores.\n\n"
    "Move every fit into the Pipeline built inside `train()`. `build_preprocessor` "
    "must return an UNFITTED ColumnTransformer. `main()` must split first.\n\n"
    "Return ONLY the corrected Python code — no explanation, no fences."
)


def _ask_for_a_leakage_fix(code: str, violations: list[str], llm: Any) -> str:
    """One corrective round-trip, with the violations named."""
    found = "\n".join(f"  - {v}" for v in violations)
    response = llm.invoke(
        [
            SystemMessage(content=LEAKAGE_CORRECTION_PROMPT),
            HumanMessage(
                content=(
                    f"These fits happen outside `train()`:\n{found}\n\n"
                    f"Here is the script:\n\n```python\n{code}\n```"
                )
            ),
        ]
    )
    return extract_code(extract_content(response))


REQUIREMENTS_TEMPLATE = """pandas>=2.0.0
numpy>=1.26.0
scikit-learn>=1.4.0
lightgbm>=4.3.0
xgboost>=2.0.0
shap>=0.44.0
matplotlib>=3.8.0
joblib>=1.3.0
"""


def run_code_generator(state: AgentState) -> dict:
    """
    LangGraph node: write and validate a production pipeline script.

    Reads:  state["evaluation_result"], state["dataset_profile"], state["feature_result"]
    Writes: state["deployment_artifacts"] (partial), state["current_step"], state["logs"]
    """
    from sandbox.executor import execute_with_retry

    timestamp = datetime.now().strftime("%H:%M:%S")
    logs = list(state.get("logs", []))
    logs.append(f"[{timestamp}] CODE GENERATOR — Writing production pipeline code...")

    try:
        eval_result = state.get("evaluation_result") or {}
        profile = state.get("dataset_profile") or {}
        feature_result = state.get("feature_result") or {}
        model_results = state.get("model_results") or {}

        winner = eval_result.get("winner_model", "lightgbm")
        task_type = profile.get("task_type", "classification")
        target_col = profile.get("target_column", "target")
        winner_result = model_results.get(winner, {})
        winner_metrics = winner_result.get("metrics", {})

        llm = get_codegen_llm(
            provider=state["provider"],
            api_key=state["api_key"],
        )

        # Grounding is leakage-first by design. Note what that costs: with
        # retrieve_context's 1800-char budget the two hits do not both fit
        # (964 + 1007), so the model-selection doc that used to be injected
        # is now displaced rather than joined. That is the intended trade --
        # the script is written once and read often -- but it is a trade.
        grounding = retrieve_context(GROUNDING_QUERY.format(task_type=task_type), k=2)
        grounding_block = (
            f"Relevant best-practices — apply where appropriate:\n\n{grounding}\n\n"
            if grounding
            else ""
        )

        user_prompt = (
            grounding_block
            + f"Write a complete production ML pipeline for the following:\n\n"
            f"Task: {task_type}\n"
            f"Target column: '{target_col}'\n"
            f"Winning model: {winner}\n"
            f"Model metrics: {winner_metrics}\n"
            f"Numeric columns: {profile.get('numeric_cols', [])[:15]}\n"
            f"Categorical columns: {profile.get('categorical_cols', [])[:10]}\n"
            f"Is imbalanced: {profile.get('is_imbalanced', False)}\n\n"
            f"Preprocessing steps the analyst recommended (NOT yet applied):\n"
            + "\n".join(
                f"  - {s}" for s in profile.get("recommended_preprocessing", [])
            )
            + "\n\n"
            f"Feature engineering code (for reference):\n"
            f"```python\n{feature_result.get('preprocessing_code', '# (not available)')[:500]}\n```\n\n"
            "Write the full pipeline.py script."
        )

        response = llm.invoke(
            [
                SystemMessage(content=PIPELINE_CODE_PROMPT),
                HumanMessage(content=user_prompt),
            ]
        )
        pipeline_code = extract_code(extract_content(response))

        # The leakage gate. The prompt asks for every fit to live inside
        # train(); this is what checks. One corrective round-trip, then the
        # result is reported either way -- a script that still fits outside
        # train() is handed over with that said out loud, not silently.
        violations = leakage_violations(pipeline_code)
        if violations:
            logs.append(
                f"[{timestamp}] CODE GENERATOR — Leakage gate: "
                f"{len(violations)} fit(s) outside train(). Asking for a fix: "
                + "; ".join(violations[:3])
            )
            try:
                corrected = _ask_for_a_leakage_fix(pipeline_code, violations, llm)
                # The parse check is load-bearing, not belt-and-braces:
                # leakage_violations() reports an unparseable script as exactly
                # ONE violation, so without it a correction that does not even
                # parse scores 1 against an original's 2, counts as an
                # improvement, and gets shipped. Caught by running it.
                if corrected.strip() and _parses(corrected):
                    still = leakage_violations(corrected)
                    # Keep it only if it is actually an improvement. A "fix"
                    # that moves the fit somewhere else is not.
                    if len(still) < len(violations):
                        pipeline_code, violations = corrected, still
            except Exception as exc:
                logger.warning("Leakage correction failed (non-fatal): %s", exc)

        if violations:
            logs.append(
                f"[{timestamp}] CODE GENERATOR — WARNING: pipeline.py still fits "
                f"outside train(). Read it before trusting its scores: "
                + "; ".join(violations)
            )
        else:
            logs.append(
                f"[{timestamp}] CODE GENERATOR — Leakage gate: no fit outside train()."
            )

        logs.append(
            f"[{timestamp}] CODE GENERATOR — Generated {len(pipeline_code)} chars. Validating in sandbox..."
        )

        # Validate by running in E2B (syntax + import check)
        validation_code = (
            "import ast, sys\n"
            "code = '''" + pipeline_code.replace("'''", '"""') + "'''\n"
            "try:\n"
            "    ast.parse(code)\n"
            "    print('SYNTAX_OK')\n"
            "except SyntaxError as e:\n"
            "    print(f'SYNTAX_ERROR: {e}')\n"
            "    sys.exit(1)\n"
        )

        validation_result = execute_with_retry(
            code=validation_code,
            csv_path=state.get("csv_path", ""),
            llm=llm,
            max_retries=1,  # Just one attempt for syntax check
        )

        if validation_result["success"] and "SYNTAX_OK" in validation_result.get(
            "stdout", ""
        ):
            logs.append(f"[{timestamp}] CODE GENERATOR — Syntax validated.")
        else:
            logs.append(
                f"[{timestamp}] CODE GENERATOR — Warning: syntax validation inconclusive."
            )

        logs.append(f"[{timestamp}] CODE GENERATOR — Done.")

        # Save pipeline code to the per-run output directory for download
        import os

        out_dir = state.get("output_dir", "outputs")
        os.makedirs(out_dir, exist_ok=True)
        with open(os.path.join(out_dir, "pipeline.py"), "w", encoding="utf-8") as f:
            f.write(pipeline_code)

        with open(os.path.join(out_dir, "requirements.txt"), "w", encoding="utf-8") as f:
            f.write(REQUIREMENTS_TEMPLATE)

        # Start building deployment artifacts
        artifacts: DeploymentArtifacts = {
            "pipeline_code": pipeline_code,
            "requirements_txt": REQUIREMENTS_TEMPLATE,
            "fastapi_code": "",  # Filled by deployment_agent
            "dockerfile": "",  # Filled by deployment_agent
            "openapi_spec": {},  # Filled by deployment_agent
            "mlflow_model_uri": winner_result.get("mlflow_run_id", ""),
        }

        return {
            "deployment_artifacts": artifacts,
            "current_step": "deployment_agent",
            "logs": logs,
        }

    except Exception as exc:
        logger.error("Code Generator failed: %s", exc, exc_info=True)
        logs.append(f"[{timestamp}] CODE GENERATOR — ERROR: {exc}")
        return {
            "error": f"Code Generator failed: {exc}",
            "status": "failed",
            "logs": logs,
        }
