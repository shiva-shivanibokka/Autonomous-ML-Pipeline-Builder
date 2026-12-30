"""
agents.state — the single source of truth for pipeline state.

Every LangGraph node receives the full AgentState and returns a partial
dict of updated fields. Only changed fields need to be returned.

Design decisions:
  - TypedDict (not Pydantic BaseModel) — required by LangGraph for state schema
  - All fields are Optional so nodes can safely update subsets
  - `logs` is a list[str] — each agent appends its own log lines
  - `model_results` is a dict keyed by model name — parallel sub-agents
    each write their own key without interfering with each other
"""

from __future__ import annotations

from typing import Any, Optional

from typing_extensions import TypedDict


class ModelResult(TypedDict, total=False):
    """Result from a single model training sub-agent."""

    model_name: str
    model_object: Any  # The fitted sklearn Pipeline (prep + model); not serialised in state
    params: dict[str, Any]
    metrics: dict[str, float]  # holdout: auc, f1, precision, recall, rmse, r2, etc.
    cv_mean: float | None  # CV score mean (leakage-free); None when not run
    cv_std: float  # cross-validation score std
    cv_metric: str  # which scorer the CV used (e.g. "f1_weighted", "r2")
    feature_importance: dict[str, float]  # feature_name → importance score
    train_time_seconds: float
    memory_mb: float
    mlflow_run_id: str
    error: Optional[str]  # Set if training failed


class DatasetProfile(TypedDict, total=False):
    """Structured output from the Data Analyst Agent."""

    n_rows: int
    n_cols: int
    target_column: str
    task_type: str  # "classification" | "regression" | "time_series"
    is_imbalanced: bool
    class_ratio: Optional[float]  # minority / majority for classification
    missing_pct: dict[str, float]  # column → % missing
    numeric_cols: list[str]
    categorical_cols: list[str]
    datetime_cols: list[str]
    high_cardinality_cols: list[str]
    outlier_cols: list[str]
    recommended_preprocessing: list[str]  # Human-readable recommendations
    notes: str


class FeatureEngineeringResult(TypedDict, total=False):
    """Structured output from the Feature Engineer Agent."""

    preprocessing_code: str  # Python code string (executed in E2B)
    new_features_created: list[str]
    dropped_columns: list[str]
    leakage_warnings: list[str]  # Any data leakage risks flagged
    transformed_csv_path: str  # Local path of the processed CSV (never the raw input)
    attempts: int  # Sandbox attempts used, including self-corrections


class EvaluationResult(TypedDict, total=False):
    """Structured output from the Evaluator Agent."""

    winner_model: str
    ranking: list[str]  # model names ordered best → worst
    justification: str
    primary_metric: str  # The metric used to pick the winner
    selection_basis: str  # "cv" (CV on the training split) or "holdout" (row-cap fallback)
    shap_plot_path: str
    bias_warnings: list[str]
    comparison_table: list[dict[str, Any]]


class DeploymentArtifacts(TypedDict, total=False):
    """Generated code artifacts from the Code Generator + Deployment Agents."""

    pipeline_code: str  # Full production-ready pipeline.py
    requirements_txt: str
    fastapi_code: str  # FastAPI inference endpoint
    dockerfile: str
    openapi_spec: dict[str, Any]
    mlflow_model_uri: str


class OrchestratorPlan(TypedDict, total=False):
    """The orchestrator's plan, read by the trainer and evaluator."""

    task_type: str
    primary_metric: str
    target_column: str
    suggested_models: list[str]


class AgentState(TypedDict, total=False):
    """
    The complete pipeline state passed between all LangGraph nodes.

    Append-only fields (logs, model_results) are updated by each agent.
    All other fields are set once by the responsible agent and then read-only.
    """

    # ── User inputs ────────────────────────────────────────────────────────────
    csv_path: str  # Local path to the uploaded CSV
    business_problem: str  # Plain English problem description
    provider: str  # LLM provider ("anthropic", "openai", "groq")
    api_key: str  # User-supplied API key
    model_name: str  # LLM model name

    # ── Pipeline control ───────────────────────────────────────────────────────
    pipeline_id: str  # UUID for this run (for FastAPI tracking)
    output_dir: str  # Per-run artifact directory (outputs/<pipeline_id>)
    status: str  # "running" | "completed" | "failed"
    current_step: str  # Human-readable current agent name
    error: Optional[str]  # Set if any agent fails fatally
    random_seed: int  # Seed for the holdout split, CV folds and model RNGs (default 42)

    # ── Agent outputs ──────────────────────────────────────────────────────────
    # Must be a declared key: LangGraph drops any key a node returns that is not
    # in the state schema. It used to be returned as "_orchestrator_plan", which
    # was silently discarded, so the trainer and evaluator always fell back to
    # their hard-coded defaults and the LLM's model/metric choice did nothing.
    orchestrator_plan: Optional[OrchestratorPlan]
    dataset_profile: Optional[DatasetProfile]
    feature_result: Optional[FeatureEngineeringResult]
    model_results: dict[str, ModelResult]  # model_name → result
    feature_schema: list[dict[str, str]]  # raw input columns [{name, dtype}] for inference
    shap_sample: list[dict[str, Any]]  # held-out test rows (raw features) for SHAP
    evaluation_result: Optional[EvaluationResult]
    deployment_artifacts: Optional[DeploymentArtifacts]

    # ── Streaming log ─────────────────────────────────────────────────────────
    logs: list[str]  # Append-only: every agent adds lines here
