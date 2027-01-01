"""
agents.model_trainer — Parallel Model Training Sub-Agents node.

Spawns one sub-agent per model using asyncio.gather() for true parallel execution.
Each sub-agent trains its model, computes metrics, and writes its result to
state["model_results"][model_name].

Models trained (based on task type from Orchestrator):
  Classification: LightGBM, XGBoost, RandomForest, MLP, LogisticRegression
  Regression:     LightGBM, XGBoost, RandomForest, MLP, LinearRegression

All training is done locally (not in E2B) — the sandbox is only for generated code.
Model objects are stored in state for the Evaluator Agent to access.
"""

from __future__ import annotations

import asyncio
import logging
import re
import time
import tracemalloc
from collections.abc import Iterable
from datetime import datetime
from typing import Any

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    mean_absolute_percentage_error,
    mean_squared_error,
    precision_score,
    r2_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import (
    KFold,
    StratifiedKFold,
    cross_val_score,
    train_test_split,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import LabelEncoder, OneHotEncoder, StandardScaler

from agents.state import AgentState, ModelResult
from core.mlops.tracking import log_comparison_table, log_training_run

logger = logging.getLogger(__name__)

# Above this many training rows we skip cross-validation to keep runs snappy.
# ponytail: fixed threshold; make it configurable if large datasets become common.
_CV_ROW_CAP = 50_000


#: `OneHotEncoder(max_categories=...)`. Named because the routing report below
#: has to compare against the same number the encoder is given.
MAX_ONEHOT_CATEGORIES = 20

#: Above this share of distinct values a column is an identifier, not a
#: category. `customerID` in the demo dataset is 1.0.
IDENTIFIER_DISTINCT_SHARE = 0.9


def column_routing(
    X: pd.DataFrame, converted_from_text: Iterable[str] | None = None
) -> dict[str, Any]:
    """How every column will be encoded, and where that is not representing it.

    `_build_preprocessor` routes by DTYPE ALONE, which is the right default and
    silently wrong for two shapes this project's own demo dataset contains:

    * **A continuous amount stored as text.** `TotalCharges` arrives as object
      dtype because it holds blank strings, so it goes to the one-hot branch.
      With `max_categories=20` the fitted encoder keeps 19 exact strings and
      sends everything else to `_infrequent`. The NUMBER is then gone. Measured
      on the committed demo model: P(churn) is *identical* for TotalCharges
      0.00, 100, 500, 1000, 1397.47, 2000 and 3000 -- a 0.00 point spread. The
      feature is in the schema, in the request model and in the OpenAPI spec,
      and it cannot move the answer.
    * **A unique identifier.** `customerID` is one value per row. This one IS
      handled -- `_identifier_columns` drops it before the preprocessor is
      built -- and it is still reported here, because the rule is exact
      equality (`nunique == len`) and a column that is 99.9% distinct falls
      through it.

    The first shape is the one that was live. `_identifier_columns` spares a
    near-unique column on purpose, reasoning that dropping a continuous
    measurement is worse than keeping it -- and `TotalCharges` is named in that
    docstring as the example. The reasoning is right and the conclusion was
    incomplete: KEEPING it meant one-hot encoding it, and a third option was
    never on the table. `numeric_looking_text_columns` is that third option.

    What this function adds is that none of it was VISIBLE: `max_categories`
    truncated silently, and a run log that lists row counts and metrics said
    nothing about a feature having been flattened out of existence. A default
    is not a measurement; this function measures.

    Call this AFTER `coerce_numeric_text` and pass it that call's converted
    columns. A converted column is numeric by the time this runs, so it is
    indistinguishable here from one that arrived numeric -- and the conversion
    is the thing a reader most needs named, because the routing rule cannot
    tell a zip code from an amount. `converted_from_text` carries those names
    and `numeric_text_left_as_categorical` carries the ones that looked numeric
    and were deliberately not converted, with the reason each.
    """
    numeric = X.select_dtypes(include=[np.number]).columns.tolist()
    categorical = X.select_dtypes(exclude=[np.number]).columns.tolist()
    rows = len(X)
    truncated: list[dict[str, Any]] = []
    identifiers: list[dict[str, Any]] = []
    for col in categorical:
        distinct = int(X[col].nunique(dropna=True))
        if rows and distinct / rows >= IDENTIFIER_DISTINCT_SHARE:
            identifiers.append({"column": col, "distinct": distinct, "rows": rows})
        if distinct > MAX_ONEHOT_CATEGORIES:
            truncated.append(
                {
                    "column": col,
                    "distinct": distinct,
                    "kept": MAX_ONEHOT_CATEGORIES - 1,
                    # What sklearn actually calls the bucket. `_infrequent` was
                    # a guess and names no feature the encoder produces, so
                    # grepping the fitted model for it found nothing.
                    "rest_collapsed_into": f"{col}_infrequent_sklearn",
                }
            )
    return {
        "numeric": numeric,
        "categorical": categorical,
        "one_hot_truncated": truncated,
        "near_unique_treated_as_categorical": identifiers,
        "converted_from_text": sorted(str(c) for c in (converted_from_text or [])),
        "numeric_text_left_as_categorical": _numeric_text_scan(X)[1],
    }


#: Share of non-blank values that must parse as numbers before a text column
#: is treated as a number stored as text.
NUMERIC_TEXT_PARSE_SHARE = 0.95

#: A stripped value that is a `0` followed by another digit. `"02151"`,
#: `"000000001"`, `"007"`. The zero carries meaning in the source file and
#: `float()` throws it away, so such a column is never converted.
_ZERO_PADDED = re.compile(r"^[+-]?0\d")


def _numeric_text_scan(
    X: pd.DataFrame,
) -> tuple[dict[str, dict[str, Any]], dict[str, dict[str, Any]]]:
    """(columns to convert, columns that look numeric and are left as text).

    One pass, two answers, because the second is the interesting one: a column
    that reads as a number and is deliberately not treated as one has to say
    why, or the next reader re-opens the question. The reasons are:

    * `non_finite` -- the parse produced `inf` or `-inf`. `pd.to_numeric`
      accepts `"inf"`, `"-inf"`, `"Inf"` and `"INFINITY"`. Converting such a
      column turns a run that worked into a crash: `StandardScaler` raises
      `ValueError: Input X contains infinity`, and
      `SimpleImputer(strategy="median")` does not rescue it because `inf` is
      not `NaN`. Mapping the token to `NaN` instead would discard a value the
      file actually held, so the column stays categorical and the encoder
      represents the token as the string it is.
    * `zero_padded` -- some value is a `0` followed by another digit. A zip
      code `"02151"` becomes `2151.0`, an account number `"000000001"` becomes
      `1.0`, and `"007"` and `"7"` become the same value. The padding is part
      of the identifier; losing it is the one thing this whole routine exists
      to avoid.
    * `one_hot_keeps_every_level` -- no more than `MAX_ONEHOT_CATEGORIES`
      distinct values, so nothing is lost either way. Reported for
      completeness, not as a problem.

    Years, phone numbers and `20240101`-style dates pass every one of these
    tests and ARE converted. There is no rule here that can tell a year from an
    amount, and guessing from the column name would be worse than converting:
    it would be wrong silently, in both directions. The answer is the run log --
    `column_routing` names every converted column so a person reading the log
    sees it and can say so.
    """
    convert: dict[str, dict[str, Any]] = {}
    left_alone: dict[str, dict[str, Any]] = {}
    for col in X.select_dtypes(exclude=[np.number]).columns:
        series = X[col]
        if not pd.api.types.is_object_dtype(series) and not isinstance(
            series.dtype, pd.StringDtype
        ):
            continue
        text = series.astype("string").str.strip()
        non_blank = text[(text != "") & text.notna()]
        if non_blank.empty:
            continue
        parsed = pd.to_numeric(non_blank, errors="coerce")
        share = float(parsed.notna().mean())
        if share < NUMERIC_TEXT_PARSE_SHARE:
            continue
        name = str(col)
        values = parsed.dropna()
        non_finite = int((~np.isfinite(np.asarray(values, dtype="float64"))).sum())
        if non_finite:
            left_alone[name] = {
                "reason": "non_finite",
                "non_finite_values": non_finite,
                "detail": (
                    "parses to inf/-inf, which the scaler rejects outright; "
                    "left as text rather than quietly turned into NaN"
                ),
            }
            continue
        padded = int(non_blank[non_blank.str.match(_ZERO_PADDED)].shape[0])
        if padded:
            left_alone[name] = {
                "reason": "zero_padded",
                "zero_padded_values": padded,
                "detail": (
                    "leading zeros carry meaning here (zip code, account "
                    "number, padded code) and float() would drop them"
                ),
            }
            continue
        distinct = int(values.nunique())
        if distinct <= MAX_ONEHOT_CATEGORIES:
            left_alone[name] = {
                "reason": "one_hot_keeps_every_level",
                "distinct_values": distinct,
                "detail": "nothing is lost by encoding it as text",
            }
            continue
        convert[name] = {
            "parsed_share": round(share, 4),
            "blank_or_unparseable": int(len(series) - int(parsed.notna().sum())),
            "distinct_values": distinct,
        }
    return convert, left_alone


def numeric_looking_text_columns(X: pd.DataFrame) -> dict[str, dict[str, Any]]:
    """Object-dtype columns that are numbers written as text.

    `TotalCharges` in the demo dataset is object dtype for one reason: it holds
    blank strings for customers whose tenure is 0. Every other value parses as
    a float. The recorded Data Analyst agent said exactly this and recommended
    "coerce errors to NaN then impute (e.g. median)"; the generated
    `pipeline.py` did it; the TRAINER did not, because it routes by dtype and
    object dtype means categorical.

    So the fitted model one-hot encoded a continuous amount. With
    `max_categories=20` that keeps 19 exact strings and collapses the rest, and
    at serve time an unseen amount contributes nothing at all. Measured on the
    committed demo model: P(churn) is identical for TotalCharges 0.00, 100,
    500, 1000, 1397.47, 2000 and 3000 -- a 0.00 point spread across the whole
    range. The feature is in the schema, the request model and the OpenAPI
    spec, and it cannot move the answer.

    The test is deliberately conservative, and the line it draws is the one
    that matters: convert only when one-hot encoding would LOSE information and
    converting would not. A column qualifies when at least
    `NUMERIC_TEXT_PARSE_SHARE` of its non-blank values parse, it has more than
    `MAX_ONEHOT_CATEGORIES` distinct values, no value parses to `inf`, and no
    value is zero-padded. Below the distinct threshold the encoder keeps every
    level, so the column is represented faithfully either way and there is
    nothing to fix -- a flag written as "0"/"1" or a rating written as "1".."5"
    is left exactly as it was. Above it the encoder keeps 19 and throws the
    rest away, which for a measurement is not an encoding at all.

    The last two conditions were missing from the first version of this
    function and each one of them was a defect it introduced. `inf` crashed the
    fit; a leading zero silently merged "007" with "7". `_numeric_text_scan` is
    where they live, with the reasoning, and it also returns the columns it
    declined so the run log can say so.

    Blanks become NaN, which the numeric branch's median imputer then fills:
    the same treatment the Data Analyst asked for and the generated
    `pipeline.py` already performed.
    """
    return _numeric_text_scan(X)[0]


def coerce_numeric_text(X: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, dict[str, Any]]]:
    """`X` with numbers-stored-as-text converted, and what was converted.

    Returns a copy. Unparseable values become NaN on purpose -- the numeric
    branch imputes with the median, which is what the column needed in the
    first place.

    "Nothing is dropped" was claimed here before `_numeric_text_scan` grew its
    last two conditions, and it was false twice over: `"inf"` parses, so a
    column holding that token converted and then crashed the fit outright, and
    `float("02151")` is `2151.0`, so zip codes and padded account numbers lost
    their leading zeros and `"007"` merged with `"7"`. Those columns are not
    converted at all now. With them out, the claim holds: every value a
    converted column holds is either the number it spelled or a blank the
    median imputer fills.
    """
    found = numeric_looking_text_columns(X)
    if not found:
        return X, {}
    out = X.copy()
    for col in found:
        # float64, not pandas' nullable Float64: `select_dtypes` accepts both,
        # but SimpleImputer and StandardScaler are written against numpy and a
        # `pd.NA` in an extension array is not a `np.nan` to them.
        out[col] = pd.to_numeric(
            out[col].astype("string").str.strip(), errors="coerce"
        ).astype("float64")
    return out, found


def _build_preprocessor(X: pd.DataFrame) -> ColumnTransformer:
    """
    Build a leakage-safe preprocessing transformer.

    Numeric   → median impute + standardize.
    Categorical → most-frequent impute + one-hot (unknown categories ignored).

    Fit happens inside each model's Pipeline on the training fold ONLY, so the
    test set never influences imputation statistics, scaling, or encoding.

    Routing is by dtype alone. `column_routing()` says where that is not
    representing the column, and `run_model_trainer` puts its answer in the run
    log -- read that before quoting a feature as used.
    """
    numeric_cols = X.select_dtypes(include=[np.number]).columns.tolist()
    categorical_cols = X.select_dtypes(exclude=[np.number]).columns.tolist()

    numeric_pipe = Pipeline(
        [("impute", SimpleImputer(strategy="median")), ("scale", StandardScaler())]
    )
    categorical_pipe = Pipeline(
        [
            ("impute", SimpleImputer(strategy="most_frequent")),
            (
                "onehot",
                OneHotEncoder(
                    handle_unknown="ignore", max_categories=MAX_ONEHOT_CATEGORIES
                ),
            ),
        ]
    )
    return ColumnTransformer(
        [
            ("num", numeric_pipe, numeric_cols),
            ("cat", categorical_pipe, categorical_cols),
        ],
        remainder="drop",
    )


# ── Model factories ────────────────────────────────────────────────────────────


def _make_model(model_name: str, task_type: str, scale_pos: float, seed: int = 42) -> Any:
    """Return a freshly instantiated estimator. `scale_pos` weights the positive class."""
    is_imbalanced = scale_pos > 1

    if model_name == "lightgbm":
        import lightgbm as lgb

        if task_type == "classification":
            return lgb.LGBMClassifier(
                n_estimators=300,
                learning_rate=0.05,
                max_depth=6,
                num_leaves=31,
                subsample=0.8,
                colsample_bytree=0.8,
                scale_pos_weight=scale_pos,
                random_state=seed,
                verbose=-1,
            )
        return lgb.LGBMRegressor(
            n_estimators=300,
            learning_rate=0.05,
            max_depth=6,
            num_leaves=31,
            subsample=0.8,
            colsample_bytree=0.8,
            random_state=seed,
            verbose=-1,
        )

    if model_name == "xgboost":
        from xgboost import XGBClassifier, XGBRegressor

        if task_type == "classification":
            return XGBClassifier(
                n_estimators=300,
                learning_rate=0.05,
                max_depth=6,
                subsample=0.8,
                colsample_bytree=0.8,
                scale_pos_weight=scale_pos,
                eval_metric="logloss",
                # use_label_encoder was removed in xgboost 2.x — passing it now errors.
                random_state=seed,
                verbosity=0,
            )
        return XGBRegressor(
            n_estimators=300,
            learning_rate=0.05,
            max_depth=6,
            subsample=0.8,
            colsample_bytree=0.8,
            random_state=seed,
            verbosity=0,
        )

    if model_name == "random_forest":
        from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor

        kwargs = dict(
            n_estimators=200,
            max_depth=10,
            min_samples_leaf=5,
            n_jobs=-1,
            random_state=seed,
        )
        if task_type == "classification":
            kwargs["class_weight"] = "balanced" if is_imbalanced else None
            return RandomForestClassifier(**kwargs)
        return RandomForestRegressor(**kwargs)

    if model_name == "mlp":
        from sklearn.neural_network import MLPClassifier, MLPRegressor

        kwargs = dict(
            hidden_layer_sizes=(128, 64),
            max_iter=300,
            early_stopping=True,
            random_state=seed,
        )
        if task_type == "classification":
            return MLPClassifier(**kwargs)
        return MLPRegressor(**kwargs)

    if model_name in ("logistic_regression", "linear_regression"):
        if task_type == "classification":
            from sklearn.linear_model import LogisticRegression

            return LogisticRegression(
                max_iter=1000,
                class_weight="balanced" if is_imbalanced else None,
                random_state=seed,
            )
        from sklearn.linear_model import Ridge

        return Ridge(alpha=1.0)

    raise ValueError(f"Unknown model: {model_name}")


def _compute_metrics(
    model: Any, X_test: np.ndarray, y_test: np.ndarray, task_type: str
) -> dict[str, float]:
    """Compute evaluation metrics appropriate for the task type."""
    metrics = {}

    if task_type == "classification":
        y_pred = model.predict(X_test)
        metrics["accuracy"] = round(accuracy_score(y_test, y_pred), 4)
        metrics["f1"] = round(
            f1_score(y_test, y_pred, average="weighted", zero_division=0), 4
        )
        metrics["precision"] = round(
            precision_score(y_test, y_pred, average="weighted", zero_division=0), 4
        )
        metrics["recall"] = round(
            recall_score(y_test, y_pred, average="weighted", zero_division=0), 4
        )
        try:
            y_proba = model.predict_proba(X_test)
            if y_proba.shape[1] == 2:
                metrics["auc"] = round(roc_auc_score(y_test, y_proba[:, 1]), 4)
            else:
                metrics["auc"] = round(
                    roc_auc_score(y_test, y_proba, multi_class="ovr"), 4
                )
        except Exception:
            metrics["auc"] = 0.0
    else:
        y_pred = model.predict(X_test)
        metrics["rmse"] = round(np.sqrt(mean_squared_error(y_test, y_pred)), 4)
        metrics["r2"] = round(r2_score(y_test, y_pred), 4)
        try:
            metrics["mape"] = round(mean_absolute_percentage_error(y_test, y_pred), 4)
        except Exception:
            metrics["mape"] = 0.0

    return metrics


# sklearn scorer for each primary metric. CV is the model-selection signal, so
# it must score the SAME metric the evaluator ranks on (it used to be
# f1_weighted regardless of the plan, while selection used holdout AUC).
# Neg-scorers keep "higher is better" for every metric.
_CV_SCORERS = {
    "f1": "f1_weighted",
    "rmse": "neg_root_mean_squared_error",
    "r2": "r2",
    "mape": "neg_mean_absolute_percentage_error",
}


def cv_scorer_for(primary_metric: str, task_type: str, n_classes: int) -> str:
    """Return the sklearn scoring string used to cross-validate `primary_metric`."""
    if primary_metric == "auc":
        return "roc_auc" if n_classes <= 2 else "roc_auc_ovr"
    if primary_metric in _CV_SCORERS:
        return _CV_SCORERS[primary_metric]
    if task_type == "classification":
        return "roc_auc" if n_classes <= 2 else "roc_auc_ovr"
    return "neg_root_mean_squared_error"


def _cross_validate(
    pipe: Pipeline,
    X_train,
    y_train,
    task_type: str,
    primary_metric: str = "",
    seed: int = 42,
) -> tuple[float | None, float | None, str]:
    """Leakage-free CV score (prep is re-fit inside each fold). Skips huge datasets.

    Returns `None` for the score when no CV was run. It used to return 0.0,
    which the evaluator copied into comparison_table and the console rendered
    as a number in ordinary styling -- so every model on a dataset above the
    row cap showed cv = 0, unmarked. `cv_metric` is the only field that says
    "skipped" or "failed", and the console keeps only numeric columns, so it
    is structurally unable to display it. For a regression run the harm is
    worse: with neg_root_mean_squared_error, 0.0 is the BEST attainable score.
    """
    if len(X_train) > _CV_ROW_CAP:
        return None, None, "skipped(n>cap)"
    n_classes = len(np.unique(y_train)) if task_type == "classification" else 0
    scorer = cv_scorer_for(primary_metric, task_type, n_classes)
    if task_type == "classification":
        splitter = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
    else:
        splitter = KFold(n_splits=5, shuffle=True, random_state=seed)
    try:
        scores = cross_val_score(pipe, X_train, y_train, cv=splitter, scoring=scorer, n_jobs=1)
        return round(float(scores.mean()), 4), round(float(scores.std()), 4), scorer
    except Exception as exc:
        logger.warning("CV failed for a model (non-fatal): %s", exc)
        return None, None, f"failed:{scorer}"


async def _train_single_model(
    model_name: str,
    preprocessor: ColumnTransformer,
    X_train: pd.DataFrame,
    X_test: pd.DataFrame,
    y_train: np.ndarray,
    y_test: np.ndarray,
    task_type: str,
    scale_pos: float,
    provider: str,
    primary_metric: str = "",
    seed: int = 42,
) -> tuple[str, ModelResult]:
    """Train one model (prep+estimator Pipeline) asynchronously. Returns (name, ModelResult)."""
    loop = asyncio.get_running_loop()

    def _train():
        start = time.time()
        tracemalloc.start()

        # Each model gets its OWN cloned preprocessor so the fit is per-pipeline.
        from sklearn.base import clone

        estimator = _make_model(model_name, task_type, scale_pos, seed)
        pipe = Pipeline([("prep", clone(preprocessor)), ("model", estimator)])

        # Cross-validate BEFORE the final fit (prep re-fit inside every fold → no leakage).
        cv_mean, cv_std, cv_metric = _cross_validate(
            pipe, X_train, y_train, task_type, primary_metric, seed
        )

        pipe.fit(X_train, y_train)

        elapsed = time.time() - start
        _, peak_mem = tracemalloc.get_traced_memory()
        tracemalloc.stop()

        metrics = _compute_metrics(pipe, X_test, y_test, task_type)

        # Feature importance mapped onto the transformed feature names.
        fi = {}
        try:
            feat_names = pipe.named_steps["prep"].get_feature_names_out().tolist()
            model = pipe.named_steps["model"]
            if hasattr(model, "feature_importances_"):
                fi = dict(zip(feat_names, model.feature_importances_.tolist()))
            elif hasattr(model, "coef_"):
                coef = model.coef_
                if coef.ndim > 1:
                    coef = np.abs(coef).mean(axis=0)
                fi = dict(zip(feat_names, np.ravel(coef).tolist()))
        except Exception:
            fi = {}

        # Log to MLflow
        try:
            run_id = log_training_run(
                model=pipe,
                model_name=model_name,
                params={"task_type": task_type, "scale_pos_weight": scale_pos},
                metrics={**metrics, "cv_mean": cv_mean, "cv_std": cv_std},
                tags={"agent": "model_trainer", "provider": provider},
                register=False,
            )
        except Exception:
            run_id = ""

        return ModelResult(
            model_name=model_name,
            model_object=pipe,
            params={"task_type": task_type},
            metrics=metrics,
            cv_mean=cv_mean,
            cv_std=cv_std,
            cv_metric=cv_metric,
            feature_importance=fi,
            train_time_seconds=round(elapsed, 2),
            memory_mb=round(peak_mem / 1024 / 1024, 2),
            mlflow_run_id=run_id,
            error=None,
        )

    try:
        result = await loop.run_in_executor(None, _train)
        return model_name, result
    except Exception as exc:
        logger.error("Training %s failed: %s", model_name, exc, exc_info=True)
        return model_name, ModelResult(
            model_name=model_name,
            model_object=None,
            params={},
            metrics={},
            cv_mean=None,
            cv_std=0.0,
            cv_metric="",
            feature_importance={},
            train_time_seconds=0.0,
            memory_mb=0.0,
            mlflow_run_id="",
            error=str(exc),
        )


def _identifier_columns(X: pd.DataFrame) -> list[str]:
    """
    Columns that identify a row rather than describe it.

    Deliberately narrow: non-numeric AND every value distinct. Such a column
    cannot generalise -- one-hot encoding it produces one indicator per
    training row and nothing that transfers to an unseen row.

    A numeric all-distinct column is NOT included. A continuous measurement is
    usually all-distinct too (TotalCharges in the demo dataset very nearly is),
    and dropping it would throw away a real feature. A false positive here is
    worse than a false negative, because it silently removes signal.

    feature_engineer.py:42 already instructs the model to drop obvious ID
    columns. The recorded demo shows it does not always comply: customerID
    reached model.pkl's feature_names_in_ and was one-hot encoded, although
    run.json's own business problem says "customerID is an identifier, not a
    feature". The prompt asks; this decides.
    """
    n = len(X)
    if n < 2:
        return []
    return [
        str(c)
        for c in X.columns
        if not pd.api.types.is_numeric_dtype(X[c])
        and X[c].nunique(dropna=False) == n
    ]


def run_model_trainer(state: AgentState) -> dict:
    """
    LangGraph node: train all models in parallel with asyncio.gather().

    Reads:  state["feature_result"], state["dataset_profile"]
    Writes: state["model_results"], state["current_step"], state["logs"]
    """
    timestamp = datetime.now().strftime("%H:%M:%S")
    logs = list(state.get("logs", []))

    try:
        plan = state.get("orchestrator_plan") or {}
        profile = state.get("dataset_profile") or {}
        feature_result = state.get("feature_result") or {}
        seed = int(state.get("random_seed", 42))

        task_type = profile.get("task_type", "classification")
        target_col = profile.get("target_column", "")
        suggested_models = plan.get(
            "suggested_models", ["lightgbm", "xgboost", "random_forest"]
        )
        primary_metric = plan.get(
            "primary_metric", "auc" if task_type == "classification" else "rmse"
        )

        logs.append(
            f"[{timestamp}] MODEL TRAINER — Training {len(suggested_models)} models in parallel: {suggested_models}"
        )

        # Load the processed CSV
        csv_path = feature_result.get("transformed_csv_path") or state.get(
            "csv_path", ""
        )
        df = pd.read_csv(csv_path)

        if target_col not in df.columns:
            raise ValueError(
                f"Target column '{target_col}' not found. Columns: {df.columns.tolist()}"
            )

        X = df.drop(columns=[target_col])
        y = df[target_col]

        # Before the schema is captured, so the served request model does not
        # ask a caller for an identifier either.
        identifiers = _identifier_columns(X)
        if identifiers:
            X = X.drop(columns=identifiers)
            logs.append(
                f"[{datetime.now().isoformat()}] Model Trainer: dropped "
                f"{len(identifiers)} identifier column(s) -- every value "
                f"distinct and non-numeric, so nothing to learn: "
                f"{', '.join(identifiers)}"
            )

        # Encode target if classification
        if task_type == "classification" and y.dtype == object:
            y = pd.Series(LabelEncoder().fit_transform(y), index=y.index)

        y_arr = np.asarray(y)

        # Compute a real positive-class weight for imbalanced binary problems
        # (replaces the old hardcoded 10). 1.0 = no reweighting.
        scale_pos = 1.0
        if task_type == "classification":
            classes, counts = np.unique(y_arr, return_counts=True)
            if len(classes) == 2:
                neg, pos = counts.max(), counts.min()
                scale_pos = round(float(neg) / float(pos), 3) if pos else 1.0

        # Preprocessing (imputation/scaling/encoding) is fit INSIDE each model's
        # Pipeline on the training fold only — never on the test set. No leakage.
        # A number stored as text is a number. Without this it reached the
        # one-hot branch and its value could not affect a prediction at all.
        # See `numeric_looking_text_columns` for the measurement.
        X, converted = coerce_numeric_text(X)
        for col, info in sorted(converted.items()):
            logs.append(
                f"[{timestamp}] MODEL TRAINER — '{col}' held numbers as text "
                f"({info['parsed_share']:.1%} of non-blank values parse, "
                f"{info['distinct_values']} distinct). Converted to numeric; "
                f"{info['blank_or_unparseable']} blank or unparseable value(s) "
                f"become NaN and are median-imputed. Left as text it would have "
                f"been one-hot encoded and its value could not reach the model."
            )

        # Capture the input schema AFTER the conversion above, because the
        # conversion is part of how the pipeline was fitted. Captured before
        # it, a converted column was advertised as `object` -> OpenAPI
        # `"string"`, and the generated endpoint built a frame of strings for a
        # column whose fitted branch is SimpleImputer(strategy="median"). A
        # real amount still worked -- sklearn casts "1397.47" -- but a blank,
        # which is the exact value that made the column object dtype and is
        # present for every tenure-0 customer, raised `Cannot use median
        # strategy with non-numeric data` and served a 500.
        feature_schema = [
            {"name": str(c), "dtype": str(X[c].dtype)} for c in X.columns
        ]

        preprocessor = _build_preprocessor(X)

        # What dtype-based routing is about to do, said out loud. See
        # `column_routing`: this was silent, and a continuous amount stored as
        # text was being flattened into 19 arbitrary string levels with nothing
        # anywhere reporting it.
        routing = column_routing(X, converted_from_text=converted)
        if routing["converted_from_text"]:
            # Named again, together, because no rule here can tell a year or a
            # phone number from an amount and a reader can. Converting those is
            # usually harmless and occasionally wrong; either way it is not
            # something anyone should have to infer from a dtype.
            logs.append(
                f"[{timestamp}] MODEL TRAINER — converted from text to numeric: "
                f"{', '.join(routing['converted_from_text'])}. These are now on "
                f"the numeric branch (median impute + scale). Check the list: a "
                f"year, a phone number or a YYYYMMDD date parses as a number and "
                f"is treated as one."
            )
        for col, info in sorted(routing["numeric_text_left_as_categorical"].items()):
            if info["reason"] == "one_hot_keeps_every_level":
                continue
            logs.append(
                f"[{timestamp}] MODEL TRAINER — '{col}' reads as numbers but is "
                f"being left as text ({info['reason']}): {info['detail']}."
            )
        for item in routing["one_hot_truncated"]:
            logs.append(
                f"[{timestamp}] MODEL TRAINER — WARNING: '{item['column']}' has "
                f"{item['distinct']} distinct values and is being ONE-HOT encoded; "
                f"only {item['kept']} are kept and the rest collapse into "
                f"{item['rest_collapsed_into']}. If this is a number stored as "
                f"text, its value cannot reach the model."
            )
        for item in routing["near_unique_treated_as_categorical"]:
            logs.append(
                f"[{timestamp}] MODEL TRAINER — WARNING: '{item['column']}' has "
                f"{item['distinct']} distinct values across {item['rows']} rows, so "
                f"it is an identifier, not a category. It is still being encoded."
            )

        # Train/test holdout split — DataFrames preserved so the ColumnTransformer
        # can address columns by name.
        stratify = y_arr if (task_type == "classification" and len(np.unique(y_arr)) > 1) else None
        X_train, X_test, y_train, y_test = train_test_split(
            X, y_arr, test_size=0.2, random_state=seed, stratify=stratify
        )

        logs.append(
            f"[{timestamp}] MODEL TRAINER — Train: {len(X_train)}, Test: {len(X_test)} rows"
            + (f" | scale_pos_weight={scale_pos}" if scale_pos != 1.0 else "")
        )

        # Run all models in parallel
        async def _train_all():
            tasks = [
                _train_single_model(
                    model_name=m,
                    preprocessor=preprocessor,
                    X_train=X_train,
                    X_test=X_test,
                    y_train=y_train,
                    y_test=y_test,
                    task_type=task_type,
                    scale_pos=scale_pos,
                    provider=state["provider"],
                    primary_metric=primary_metric,
                    seed=seed,
                )
                for m in suggested_models
            ]
            return await asyncio.gather(*tasks)

        results_list = asyncio.run(_train_all())
        model_results = {name: result for name, result in results_list}

        # Bounded sample of the HELD-OUT test set for SHAP (raw features → the
        # winning Pipeline transforms it downstream). Explains on unseen data.
        shap_sample = X_test.head(200).to_dict("records")

        # Log results
        for name, result in model_results.items():
            if result.get("error"):
                logs.append(
                    f"[{timestamp}] MODEL TRAINER — {name.upper()}: FAILED — {result['error']}"
                )
            else:
                metrics_str = ", ".join(
                    f"{k}={v}" for k, v in result["metrics"].items()
                )
                cv_str = (
                    f" | CV {result['cv_metric']}={result['cv_mean']}±{result['cv_std']}"
                    if result.get("cv_metric") and not result["cv_metric"].startswith("skipped")
                    else ""
                )
                logs.append(
                    f"[{timestamp}] MODEL TRAINER — {name.upper()}: {metrics_str}{cv_str} ({result['train_time_seconds']}s)"
                )

        # Log comparison to MLflow
        try:
            comparison_rows = [
                {
                    "model": name,
                    **result["metrics"],
                    "train_time_s": result["train_time_seconds"],
                }
                for name, result in model_results.items()
                if not result.get("error")
            ]
            log_comparison_table(comparison_rows)
        except Exception as exc:
            # MLflow logging is best-effort — a tracking-server hiccup must not
            # fail a training run that already succeeded. But it gets logged.
            logger.warning("MLflow comparison table not logged: %s", exc)

        logs.append(f"[{timestamp}] MODEL TRAINER — Done.")

        return {
            "model_results": model_results,
            "column_routing": routing,
            "feature_schema": feature_schema,
            "shap_sample": shap_sample,
            "current_step": "evaluator",
            "logs": logs,
        }

    except Exception as exc:
        logger.error("Model Trainer failed: %s", exc, exc_info=True)
        logs.append(f"[{timestamp}] MODEL TRAINER — ERROR: {exc}")
        return {
            "error": f"Model Trainer failed: {exc}",
            "status": "failed",
            "logs": logs,
        }
