"""
agents.deployment_agent — Deployment Agent node.

Generates three deployment artifacts for the winning model:
  1. fastapi_endpoint.py  — async FastAPI inference endpoint with health check,
                            request validation, and prediction logging
  2. Dockerfile           — minimal production Dockerfile for the API service
  3. openapi_spec.json    — machine-readable API schema

All artifacts are written to outputs/ for the user to download.
"""

from __future__ import annotations

import json
import logging
import os
from datetime import datetime

from langchain_core.messages import HumanMessage, SystemMessage

from agents.state import AgentState
from core.llm_utils import build_system_prompt, extract_code, extract_content
from core.providers import get_codegen_llm

logger = logging.getLogger(__name__)


FASTAPI_PROMPT = build_system_prompt(
    role="a senior backend engineer who writes production FastAPI ML serving code",
    context=(
        "You will write a complete FastAPI inference endpoint script. "
        "The script must include:\n"
        "  1. Imports: fastapi, uvicorn, pydantic, joblib, pandas, numpy\n"
        "  2. A Pydantic request model with all feature fields typed correctly\n"
        "  3. A Pydantic response model with: prediction, probability (if classification), model_version\n"
        "  4. A lifespan context manager that loads the model from 'model.pkl' at startup\n"
        "  5. POST /predict endpoint with async def and proper error handling\n"
        "  6. GET /health endpoint returning {'status': 'ok', 'model_loaded': bool}\n"
        "  7. Prometheus counter for prediction count (prometheus_client)\n"
        "  8. Structured logging with timestamp, input hash, prediction, latency\n"
        "  9. if __name__ == '__main__': uvicorn.run(...) at the bottom\n\n"
        "CRITICAL -- do not convert or coerce any feature value. The model in "
        "model.pkl is a fitted sklearn Pipeline whose first step is a "
        "ColumnTransformer that routed each column by the dtype it had AT "
        "TRAINING TIME. Build the DataFrame from the request fields exactly as "
        "they arrive, with the types given below, and let the pipeline do every "
        "conversion, imputation and encoding. The dtypes below are the ones "
        "the pipeline was fitted with, AFTER the trainer converted any column "
        "that held numbers as text, so a column listed as `str` really was "
        "one-hot encoded as text: casting it to float before calling predict "
        "hands the encoder a value it has never seen, which silently becomes "
        "the 'infrequent' bucket. Do not supply a "
        "fallback value for a field that fails to parse -- reject the request "
        "with a 422 instead. A wrong number is indistinguishable from a right "
        "one once it is in the frame.\n\n"
        "Output ONLY the Python code. No explanation, no fences."
    ),
    json_output=False,
)

DOCKERFILE_TEMPLATE = """FROM python:3.11-slim

WORKDIR /app

# Install system dependencies
RUN apt-get update && apt-get install -y --no-install-recommends \\
    gcc g++ curl \\
    && rm -rf /var/lib/apt/lists/*

# Install Python dependencies
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Copy application code and model
COPY fastapi_endpoint.py .
COPY pipeline.py .
COPY model.pkl .

# Run as a non-root user
RUN useradd --create-home --uid 1000 appuser && chown -R appuser:appuser /app
USER appuser

# Health check
HEALTHCHECK --interval=30s --timeout=10s --start-period=5s --retries=3 \\
    CMD curl -f http://localhost:8000/health || exit 1

EXPOSE 8000

CMD ["python", "fastapi_endpoint.py"]
"""


def _json_type(dtype: str) -> str:
    """Map a pandas dtype string onto a JSON Schema type."""
    d = dtype.lower()
    if d.startswith("bool"):
        return "boolean"
    if d.startswith(("int", "uint")):
        return "integer"
    if d.startswith("float"):
        return "number"
    return "string"  # object, category, datetime — all arrive as strings


def _python_type(dtype: str) -> str:
    return {"boolean": "bool", "integer": "int", "number": "float", "string": "str"}[
        _json_type(dtype)
    ]


def _feature_fields(state: AgentState) -> list[dict[str, str]]:
    """
    The raw input columns the served pipeline expects, with their real dtypes.

    model_trainer captures this from X before any preprocessing, precisely so
    the serving layer knows what raw input looks like. The deployment agent used
    to ignore it and rebuild the list from the profile's column names instead,
    typing every field — categorical ones included — as float.
    """
    schema = state.get("feature_schema") or []
    if schema:
        return [
            {"name": str(f["name"]), "dtype": str(f.get("dtype", "object"))}
            for f in schema
        ]

    # Fallback for older runs with no feature_schema in state.
    profile = state.get("dataset_profile", {}) or {}
    return [{"name": c, "dtype": "float64"} for c in profile.get("numeric_cols", [])] + [
        {"name": c, "dtype": "object"} for c in profile.get("categorical_cols", [])
    ]


def _generate_openapi_spec(
    model_name: str, task_type: str, features: list[dict[str, str]], target_col: str
) -> dict:
    """Generate a minimal OpenAPI 3.0 spec for the inference endpoint."""
    properties = {
        f["name"]: {
            "type": _json_type(f["dtype"]),
            "description": f"Feature: {f['name']} ({f['dtype']})",
        }
        for f in features
    }

    response_props = {
        "prediction": {"type": "number" if task_type == "regression" else "integer"},
        "model_version": {"type": "string"},
    }
    if task_type == "classification":
        response_props["probability"] = {
            "type": "number",
            "description": "Probability of the positive class",
        }

    return {
        "openapi": "3.0.0",
        "info": {
            "title": f"{model_name.title()} ML Inference API",
            "version": "1.0.0",
            "description": f"AutoML-generated inference endpoint for {task_type} on '{target_col}'",
        },
        "paths": {
            "/predict": {
                "post": {
                    "summary": "Run inference",
                    "requestBody": {
                        "required": True,
                        "content": {
                            "application/json": {
                                "schema": {
                                    "type": "object",
                                    "properties": properties,
                                }
                            }
                        },
                    },
                    "responses": {
                        "200": {
                            "description": "Successful prediction",
                            "content": {
                                "application/json": {
                                    "schema": {
                                        "type": "object",
                                        "properties": response_props,
                                    }
                                }
                            },
                        },
                        "422": {"description": "Validation error"},
                        "500": {"description": "Internal server error"},
                    },
                }
            },
            "/health": {
                "get": {
                    "summary": "Health check",
                    "responses": {
                        "200": {
                            "description": "Service is healthy",
                            "content": {
                                "application/json": {
                                    "schema": {
                                        "type": "object",
                                        "properties": {
                                            "status": {"type": "string"},
                                            "model_loaded": {"type": "boolean"},
                                        },
                                    }
                                }
                            },
                        }
                    },
                }
            },
        },
    }


def run_deployment_agent(state: AgentState) -> dict:
    """
    LangGraph node: generate FastAPI endpoint, Dockerfile, and OpenAPI spec.

    Reads:  state["deployment_artifacts"], state["evaluation_result"], state["dataset_profile"]
    Writes: state["deployment_artifacts"] (completed), state["status"], state["logs"]
    """
    timestamp = datetime.now().strftime("%H:%M:%S")
    logs = list(state.get("logs", []))
    logs.append(
        f"[{timestamp}] DEPLOYMENT AGENT — Generating API endpoint and Dockerfile..."
    )

    try:
        eval_result = state.get("evaluation_result") or {}
        profile = state.get("dataset_profile") or {}
        artifacts = dict(state.get("deployment_artifacts") or {})

        winner = eval_result.get("winner_model", "model")
        task_type = profile.get("task_type", "classification")
        target_col = profile.get("target_column", "target")
        features = _feature_fields(state)

        llm = get_codegen_llm(
            provider=state["provider"],
            api_key=state["api_key"],
        )

        # Every field, with its real type. Truncating to the first 15 produced a
        # request model missing the rest of the columns the pipeline needs.
        feature_type_list = ", ".join(
            f"{f['name']}: {_python_type(f['dtype'])}" for f in features
        )

        user_prompt = (
            f"Generate a FastAPI inference endpoint for this model:\n\n"
            f"Model: {winner} ({task_type})\n"
            f"Target column: '{target_col}'\n"
            f"Input features, with the dtype each had when the pipeline was "
            f"fitted: {feature_type_list}\n"
            f"Model is loaded from: model.pkl (joblib)\n\n"
            f"Pass these through to the model unchanged. Any conversion the "
            f"model needs is already inside the pipeline.\n\n"
            f"Write the complete fastapi_endpoint.py."
        )

        response = llm.invoke(
            [
                SystemMessage(content=FASTAPI_PROMPT),
                HumanMessage(content=user_prompt),
            ]
        )
        fastapi_code = extract_code(extract_content(response))

        # Generate OpenAPI spec
        openapi_spec = _generate_openapi_spec(
            winner, task_type, features, target_col
        )

        # Write all artifacts to the per-run output directory
        out_dir = state.get("output_dir", "outputs")
        os.makedirs(out_dir, exist_ok=True)

        with open(os.path.join(out_dir, "fastapi_endpoint.py"), "w", encoding="utf-8") as f:
            f.write(fastapi_code)

        with open(os.path.join(out_dir, "Dockerfile"), "w", encoding="utf-8") as f:
            f.write(DOCKERFILE_TEMPLATE)

        with open(os.path.join(out_dir, "openapi_spec.json"), "w", encoding="utf-8") as f:
            json.dump(openapi_spec, f, indent=2)

        logs.append(f"[{timestamp}] DEPLOYMENT AGENT — FastAPI endpoint generated.")
        logs.append(f"[{timestamp}] DEPLOYMENT AGENT — Dockerfile generated.")
        logs.append(f"[{timestamp}] DEPLOYMENT AGENT — OpenAPI spec generated.")
        logs.append(f"[{timestamp}] DEPLOYMENT AGENT — All artifacts saved to outputs/")
        logs.append(f"[{timestamp}] DEPLOYMENT AGENT — Done.")
        logs.append(
            f"[{timestamp}] PIPELINE COMPLETE — Winner: {winner} | Task: {task_type}"
        )

        # Update artifacts
        artifacts["fastapi_code"] = fastapi_code
        artifacts["dockerfile"] = DOCKERFILE_TEMPLATE
        artifacts["openapi_spec"] = openapi_spec

        return {
            "deployment_artifacts": artifacts,
            "status": "completed",
            "current_step": "done",
            "logs": logs,
        }

    except Exception as exc:
        logger.error("Deployment Agent failed: %s", exc, exc_info=True)
        logs.append(f"[{timestamp}] DEPLOYMENT AGENT — ERROR: {exc}")
        return {
            "error": f"Deployment Agent failed: {exc}",
            "status": "failed",
            "logs": logs,
        }
