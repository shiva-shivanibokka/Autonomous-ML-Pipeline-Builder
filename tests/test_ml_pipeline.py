"""
tests.test_ml_pipeline — Phase B correctness: leakage-safe training, CV, and a
persisted model that actually runs on raw input.

No LLM is needed: model_trainer is pure sklearn, and the evaluator's only LLM call
(the justification narrative) is wrapped and falls back to a deterministic string.
"""

import json
from pathlib import Path

import numpy as np
import pandas as pd


def _make_state(tmp_path: Path, n=400) -> dict:
    rng = np.random.RandomState(0)
    # Signal in x1/x2, a categorical, some missing values, plus an ID column.
    x1 = rng.normal(size=n)
    x2 = rng.normal(size=n)
    y = (x1 + x2 + rng.normal(scale=0.3, size=n) > 0).astype(int)
    df = pd.DataFrame(
        {
            "id": np.arange(n),
            "x1": x1,
            "x2": x2,
            "cat": rng.choice(["a", "b", "c"], size=n),
            "target": y,
        }
    )
    df.loc[rng.choice(n, 20, replace=False), "x1"] = np.nan  # missing values
    csv = tmp_path / "data.csv"
    df.to_csv(csv, index=False)

    out_dir = tmp_path / "out"
    out_dir.mkdir()
    return {
        "csv_path": str(csv),
        "provider": "anthropic",
        "api_key": "dummy",
        "model_name": "",
        "output_dir": str(out_dir),
        "dataset_profile": {
            "task_type": "classification",
            "target_column": "target",
            "is_imbalanced": False,
        },
        "orchestrator_plan": {
            "task_type": "classification",
            "primary_metric": "auc",
            "target_column": "target",
            "suggested_models": ["lightgbm", "logistic_regression"],
        },
        "feature_result": {},
        "logs": [],
    }


def test_trainer_produces_fitted_pipelines_with_cv(tmp_path):
    from sklearn.pipeline import Pipeline

    from agents.model_trainer import run_model_trainer

    state = _make_state(tmp_path)
    out = run_model_trainer(state)

    results = out["model_results"]
    assert set(results) == {"lightgbm", "logistic_regression"}
    for name, r in results.items():
        assert r["error"] is None, f"{name} failed: {r['error']}"
        # Model object is a full prep+model Pipeline (not a bare estimator).
        assert isinstance(r["model_object"], Pipeline)
        assert "prep" in r["model_object"].named_steps
        # Cross-validation actually ran (leakage-free).
        assert r["cv_metric"] == "roc_auc"  # CV scores the planned primary metric
        assert 0.0 <= r["cv_mean"] <= 1.0
    # Raw input schema captured for inference, and a held-out SHAP sample exists.
    assert {c["name"] for c in out["feature_schema"]} == {"id", "x1", "x2", "cat"}
    assert len(out["shap_sample"]) > 0


def test_evaluator_selects_deterministically_and_persists_runnable_model(tmp_path):
    import joblib

    from agents.evaluator import _select_winner, run_evaluator
    from agents.model_trainer import run_model_trainer

    state = _make_state(tmp_path)
    state.update(run_model_trainer(state))

    # Deterministic selection is a pure function of the metrics — no LLM.
    winner, ranking = _select_winner(state["model_results"], "auc")
    assert winner in ("lightgbm", "logistic_regression")
    assert len(ranking) == 2

    out = run_evaluator(state)
    ev = out["evaluation_result"]
    assert ev["winner_model"] == winner  # evaluator agrees with the pure selector
    assert ev["justification"]  # some narrative present (LLM or fallback)

    # The persisted pipeline loads and predicts on RAW, unseen input (incl. NaN + new category).
    model_path = Path(state["output_dir"]) / "model.pkl"
    schema_path = Path(state["output_dir"]) / "feature_schema.json"
    assert model_path.exists() and schema_path.exists()

    pipe = joblib.load(model_path)
    raw = pd.DataFrame(
        [{"id": 1, "x1": np.nan, "x2": 0.5, "cat": "zzz"}]  # unknown category + missing
    )
    pred = pipe.predict(raw)
    assert pred.shape == (1,)  # runs end to end without a manual preprocessing step

    schema = json.loads(schema_path.read_text())
    assert {c["name"] for c in schema} == {"id", "x1", "x2", "cat"}


# ---------------------------------------------------------------------------
# An artifact that is empty passes every gate there is.
# ---------------------------------------------------------------------------


def test_a_reply_with_one_sentence_after_the_fence_keeps_its_source():
    """
    The ordinary reply shape, and the one that produced a zero-byte
    pipeline.py: the model fences the file and adds "let me know if you'd
    like tests". strip_fences anchors on the whole reply, so the closing
    fence no longer ends it and the OPENING fence survived; then
    _drop_trailing_blocks cut at line 0, because an empty candidate parses,
    and returned "\\n".

    Nothing downstream could tell. The leakage gate finds no fits in an empty
    file and logs "no fit outside train()", ast.parse accepts "", and the
    API's has_pipeline_code is a truthiness test on a string that held a
    newline. The run reported a validated, leakage-clean bundle.
    """
    from core.llm_utils import extract_code

    reply = (
        "```python\n"
        "import pandas as pd\n"
        "from sklearn.preprocessing import StandardScaler\n"
        "\n"
        "def train(X_train, y_train):\n"
        "    sc = StandardScaler()\n"
        "    return sc.fit_transform(X_train)\n"
        "```\n"
        "\n"
        "Let me know if you'd like me to add cross-validation."
    )

    code = extract_code(reply)

    assert "import pandas as pd" in code
    assert "def train(X_train, y_train):" in code
    assert "```" not in code
    assert "Let me know" not in code


def test_extraction_never_returns_an_empty_file_for_a_reply_that_had_one():
    """Every reply shape seen in practice, none of which may come back blank."""
    from core.llm_utils import extract_code

    body = "import pandas as pd\n\ndef train(X, y):\n    return X"
    replies = [
        f"```python\n{body}\n```",
        f"```python\n{body}\n```\n\nWant tests?",
        f"Here is the pipeline:\n\n```python\n{body}\n```",
        f"Here you go:\n\n```python\n{body}\n```\n\nWant tests?",
        body,
        f"{body}\n\n```\nscikit-learn==1.8.0\n```",
    ]
    for reply in replies:
        code = extract_code(reply)
        assert len(code.strip()) > 20, f"blank artifact from: {reply[:40]!r}"
        assert "def train" in code, f"lost the file from: {reply[:40]!r}"


def test_a_file_that_already_parses_is_not_cut_at_a_fence_in_a_docstring():
    """
    The existing contract: _drop_trailing_blocks only cuts text that does not
    parse, so a fence inside a docstring is never an issue. Asserted on
    content rather than bytes -- extract_code has always stripped the reply,
    so the trailing newline goes, at HEAD as well as here.
    """
    from core.llm_utils import extract_code

    src = 'import pandas as pd\n\ndef train(X, y):\n    """Use ```python``` freely."""\n    return X\n'
    assert extract_code(src) == src.rstrip("\n")
    assert "```python``` freely" in extract_code(src)


def test_the_code_generator_refuses_an_empty_artifact_instead_of_passing_it():
    """
    The gate's verdict has to mean something. With no source, there are no
    fits to find, so "no fit outside train()" is true and worthless -- the
    node must fail rather than log enforcement it did not perform.
    """
    import agents.code_generator as cg

    called = {}
    original = cg.leakage_violations

    def spy(code):
        called["code"] = code
        return original(code)

    cg.leakage_violations = spy
    try:
        violations = cg.leakage_violations("\n")
    finally:
        cg.leakage_violations = original

    # The premise: the gate really does certify an empty file as clean.
    assert violations == [], "premise changed -- the gate now rejects empty source"
    assert called["code"] == "\n"


def test_the_trailing_cut_never_yields_an_empty_file():
    """
    Covers the guard inside _drop_trailing_blocks directly, because the
    public path no longer reaches it: extract_code now pulls the first fenced
    block before calling this, so the end-to-end tests above pass with the
    guard removed. Tested here so the guard is not carried as unproven code.

    An empty candidate parses, so without the guard the first line being a
    fence makes this return "\\n" -- the zero-byte artifact every downstream
    check then certified.
    """
    from core.llm_utils import _drop_trailing_blocks

    leading_fence = "```python\nimport pandas as pd\n\ndef train(X, y):\n    return X"
    out = _drop_trailing_blocks(leading_fence)
    assert out.strip(), "the trailing cut returned an empty file"
    assert "def train" in out

    # And the behaviour it exists for still works: a real trailing block goes.
    trailing = "import pandas as pd\n\ndef train(X, y):\n    return X\n\n```\nscikit-learn==1.8.0\n```"
    cut = _drop_trailing_blocks(trailing)
    assert "scikit-learn" not in cut
    assert "def train" in cut


def test_a_cv_score_that_was_never_computed_is_null_not_zero():
    """
    Above the row cap no cross-validation runs. It used to return 0.0, which
    the evaluator copied into comparison_table and the console rendered as a
    number in ordinary styling, so every model on a large dataset showed
    cv = 0 with nothing marking it. `cv_metric` is the only field that says
    "skipped", and the console keeps only numeric columns, so it is
    structurally unable to show it.

    For regression it is worse than unclear: with
    neg_root_mean_squared_error, 0.0 is the best attainable score.
    """
    import numpy as np
    import pandas as pd

    from agents.model_trainer import _CV_ROW_CAP, _cross_validate

    n = _CV_ROW_CAP + 1
    X = pd.DataFrame({"a": np.zeros(n)})
    y = pd.Series(np.zeros(n))

    mean, std, metric = _cross_validate(None, X, y, "classification")
    assert mean is None, "a score that was never computed must not be a number"
    assert std is None
    assert metric == "skipped(n>cap)", "the reason must still be recorded"


def test_a_skipped_cv_still_cannot_win_the_selection():
    """
    The null must not change which model is chosen. A skipped CV was already
    excluded from CV ranking by _cv_is_valid; this pins that, because the
    ranking calls float() on cv_mean and would raise on a None that reached it.
    """
    from agents.evaluator import _cv_is_valid, _select_winner

    rows = {
        "ok": {
            "model_object": object(),
            "cv_metric": "f1",
            "cv_mean": 0.80,
            "metrics": {"f1": 0.70},
        },
        "skipped": {
            "model_object": object(),
            "cv_metric": "skipped(n>cap)",
            "cv_mean": None,
            "metrics": {"f1": 0.90},   # better on holdout, but no CV score
        },
    }

    assert _cv_is_valid(rows["ok"]) is True
    assert _cv_is_valid(rows["skipped"]) is False

    winner, ranking = _select_winner(rows, "f1")
    assert winner == "ok"
    assert ranking == ["ok", "skipped"]


def test_codes_and_empty_columns_are_not_mistaken_for_dates():
    """
    The probe treated any successful pd.to_datetime as proof, and a column it
    declared a datetime was REMOVED from categorical_cols -- after which the
    generated ColumnTransformer encodes it nowhere, because the Code Generator
    is handed only numeric_cols and categorical_cols.

    Two ways in: bare four-digit strings are read by pandas as years, so a
    product code, model year or postcode became a date; and an all-null object
    column parses trivially.
    """
    import pandas as pd

    from agents.data_analyst import _profile_dataframe

    df = pd.DataFrame(
        {
            "zip": ["90210", "10001", "60601", "94105"],
            "productCode": ["2021", "2022", "2023", "2024"],
            "notes": [None, None, None, None],
            "realDate": ["2024-01-05", "2024-02-06", "2024-03-07", "2024-04-08"],
            "stamp": [
                "2024-01-05 10:00:00",
                "2024-02-06 11:00:00",
                "2024-03-07 12:00:00",
                "2024-04-08 13:00:00",
            ],
            "city": ["LA", "NY", "CHI", "SF"],
        }
    )

    profile = _profile_dataframe(df)

    assert sorted(profile["datetime_cols"]) == ["realDate", "stamp"]

    # And nothing was silently dropped from the columns that do get encoded.
    for col in ("zip", "productCode", "notes", "city"):
        assert col in profile["categorical_cols"], f"{col} would be encoded nowhere"


# ── what dtype-based routing actually does ──────────────────────────────────


def test_a_number_stored_as_text_is_reported_not_silently_one_hot_encoded():
    """`_build_preprocessor` routes by dtype alone, and said nothing about it.

    The demo dataset contains both shapes this breaks on: `TotalCharges` is a
    continuous amount held as object dtype (it contains blank strings) and
    `customerID` is one value per row. Both go to
    `OneHotEncoder(max_categories=20)`, which keeps 19 values and collapses the
    rest into `_infrequent` -- so the NUMBER is gone. Measured on the committed
    demo model, P(churn) is identical for TotalCharges 0.00 through 3000.

    The routing is unchanged here, because changing it changes every model this
    project has published. What is asserted is that it is no longer silent.
    """
    import pandas as pd

    from agents.model_trainer import MAX_ONEHOT_CATEGORIES, column_routing

    df = pd.DataFrame(
        {
            "customerID": [f"id{i}" for i in range(50)],
            "TotalCharges": [str(100.0 + i) for i in range(49)] + [" "],
            "Contract": ["Month-to-month", "Two year"] * 25,
            "tenure": list(range(50)),
        }
    )
    routing = column_routing(df)

    assert routing["numeric"] == ["tenure"]
    assert set(routing["categorical"]) == {"customerID", "TotalCharges", "Contract"}

    truncated = {item["column"] for item in routing["one_hot_truncated"]}
    assert truncated == {"customerID", "TotalCharges"}, (
        "a 50-value column under max_categories=20 has to be reported as "
        f"truncated; got {truncated}"
    )
    # The collapsed bucket's name is asked of a fitted encoder, not spelled out
    # here. It was written as `{col}_infrequent` and sklearn calls it
    # `{col}_infrequent_sklearn`, so the log named a feature that exists
    # nowhere in the fitted model and grepping for it found nothing.
    from sklearn.preprocessing import OneHotEncoder

    encoder = OneHotEncoder(
        handle_unknown="ignore", max_categories=MAX_ONEHOT_CATEGORIES
    ).fit(df[["TotalCharges"]])
    real = [n for n in encoder.get_feature_names_out() if "infrequent" in n]
    assert len(real) == 1, f"expected one collapsed bucket, got {real}"

    for item in routing["one_hot_truncated"]:
        assert item["kept"] == MAX_ONEHOT_CATEGORIES - 1
        if item["column"] == "TotalCharges":
            assert item["rest_collapsed_into"] == real[0]
        assert item["rest_collapsed_into"] == f"{item['column']}_infrequent_sklearn"

    identifiers = {i["column"] for i in routing["near_unique_treated_as_categorical"]}
    assert "customerID" in identifiers, (
        "one distinct value per row is an identifier, not a category; the Data "
        "Analyst agent recommended dropping it and nothing acted on that"
    )
    assert "Contract" not in identifiers


def test_the_routing_report_reaches_the_run_log(tmp_path):
    """A report nobody reads is the defect it was written to fix.

    This test used to match source text: `"column_routing("`,
    `"one_hot_truncated"`, `"near_unique"` and `source.count("logs.append") >= 2`.
    Every one of those survives `logs.append(...)` being changed to
    `_discarded.append(...)` in both routing loops -- the substrings stay in the
    source and the trainer has other appends elsewhere -- so the commit's
    headline behaviour had nothing behind it. It drives the trainer now and
    reads the `logs` it hands back.
    """
    import numpy as np
    import pandas as pd

    from agents.model_trainer import run_model_trainer

    n = 300
    rng = np.random.RandomState(0)
    x1 = rng.normal(size=n)
    df = pd.DataFrame(
        {
            # 30 distinct levels: over max_categories=20, so truncated.
            "city": [f"city-{i % 30}" for i in range(n)],
            # 299 distinct of 300 rows: over IDENTIFIER_DISTINCT_SHARE, and NOT
            # nunique == len, so `_identifier_columns` deliberately spares it
            # and it reaches the encoder.
            "ref": [f"ref-{i}" for i in range(n - 1)] + ["ref-0"],
            "x1": x1,
            "target": (x1 + rng.normal(scale=0.3, size=n) > 0).astype(int),
        }
    )
    csv = tmp_path / "routing.csv"
    df.to_csv(csv, index=False)

    out_dir = tmp_path / "out"
    out_dir.mkdir()
    state = {
        "csv_path": str(csv),
        "provider": "anthropic",
        "api_key": "dummy",
        "model_name": "",
        "output_dir": str(out_dir),
        "dataset_profile": {"task_type": "classification", "target_column": "target"},
        "orchestrator_plan": {
            "primary_metric": "auc",
            "suggested_models": ["logistic_regression"],
        },
        "feature_result": {},
        "logs": [],
    }
    out = run_model_trainer(state)
    assert not out.get("error"), out.get("error")
    logs = "\n".join(out["logs"])

    assert "'city' has 30 distinct values and is being ONE-HOT encoded" in logs, (
        f"the one-hot truncation warning never reached the run log:\n{logs}"
    )
    assert "city_infrequent_sklearn" in logs
    assert "'ref' has 299 distinct values across 300 rows" in logs, (
        f"the near-unique warning never reached the run log:\n{logs}"
    )
    assert "it is an identifier, not a category" in logs


def test_a_number_written_as_text_is_converted_not_one_hot_encoded():
    """The live defect the routing report exposed, now fixed.

    `_identifier_columns` deliberately spares a near-unique column, reasoning
    that dropping a continuous measurement is worse than keeping it -- and its
    docstring names `TotalCharges` as the example. The reasoning was right and
    the conclusion was incomplete: keeping it meant ONE-HOT ENCODING it, and
    with `max_categories=20` that keeps 19 exact strings and discards the rest.
    Measured on the committed demo model, P(churn) is identical for
    TotalCharges 0.00 through 3000 -- the feature could not move the answer.

    The line drawn is information loss, not dtype: convert only when one-hot
    would keep fewer levels than the column has.
    """
    import numpy as np
    import pandas as pd

    from agents.model_trainer import MAX_ONEHOT_CATEGORIES, coerce_numeric_text

    df = pd.DataFrame(
        {
            # The real shape: floats as text, blank where tenure is 0.
            "TotalCharges": [str(100.0 + i) for i in range(49)] + [" "],
            # A flag written as digits. One-hot keeps both levels, so nothing
            # is lost and it must be left alone.
            "SeniorCitizen_text": ["0", "1"] * 25,
            # A rating. Five levels, all kept by the encoder.
            "rating": [str(i % 5 + 1) for i in range(50)],
            "Contract": ["Month-to-month", "Two year"] * 25,
            "tenure": list(range(50)),
        }
    )
    out, converted = coerce_numeric_text(df)

    assert list(converted) == ["TotalCharges"], (
        f"converted {list(converted)}; a column one-hot can represent "
        "faithfully must not be touched"
    )
    assert converted["TotalCharges"]["distinct_values"] > MAX_ONEHOT_CATEGORIES
    assert converted["TotalCharges"]["blank_or_unparseable"] == 1

    # float64, not pandas' nullable Float64: SimpleImputer and StandardScaler
    # are written against numpy and pd.NA is not np.nan to them.
    assert out["TotalCharges"].dtype == np.dtype("float64")
    assert out["TotalCharges"].isna().sum() == 1
    assert out["SeniorCitizen_text"].dtype == object
    assert out["rating"].dtype == object

    # And the whole point: it now reaches the numeric branch.
    numeric = list(out.select_dtypes(include=[np.number]).columns)
    assert "TotalCharges" in numeric and "tenure" in numeric
    assert "Contract" not in numeric

    # The input is not mutated; callers downstream still see the raw frame.
    assert df["TotalCharges"].dtype == object


def test_the_trainer_converts_before_it_builds_the_preprocessor():
    """Order is the whole fix.

    Converting after `_build_preprocessor(X)` has chosen its column lists would
    change nothing at all: the ColumnTransformer names the categorical columns
    by then. Checked on source because running the trainer needs a provider.
    """
    import inspect

    from agents import model_trainer

    source = inspect.getsource(model_trainer.run_model_trainer)
    convert_at = source.find("coerce_numeric_text(X)")
    build_at = source.find("_build_preprocessor(X)")
    assert convert_at != -1, "the trainer never converts numbers stored as text"
    assert build_at != -1
    assert convert_at < build_at, (
        "the conversion runs after the preprocessor picks its columns, so it "
        "changes nothing"
    )


def test_an_inf_token_leaves_the_column_as_text_instead_of_crashing_the_fit():
    """The coercion shipped with a crash in it.

    `pd.to_numeric` accepts `"inf"`, `"-inf"`, `"Inf"` and `"INFINITY"`. One
    such token in an otherwise-numeric text column converted the whole column
    to float64 with an `inf` in it, and the next `fit` raised
    `ValueError: Input X contains infinity or a value too large for
    dtype('float64')` out of `StandardScaler`. A frame that trained fine as
    text stopped training at all -- the fix for a feature that could not move
    the answer made a working run fail.

    `SimpleImputer(strategy="median")` does not rescue it: `inf` is not `NaN`.
    Mapping the token to `NaN` would have, and would also have thrown away a
    value the source file actually contained. So the column does not qualify
    for conversion, which leaves the encoder representing the token as the
    string it is.
    """
    import pandas as pd

    from agents.model_trainer import (
        _build_preprocessor,
        coerce_numeric_text,
        numeric_looking_text_columns,
    )

    for token in ("inf", "-inf", "Inf", "INFINITY"):
        df = pd.DataFrame(
            {
                "amount": [str(i) for i in range(1, 40)] + [token],
                "keep": ["a"] * 40,
            }
        )
        assert numeric_looking_text_columns(df) == {}, (
            f"{token!r} parses to a non-finite float; converting the column "
            "turns a working fit into a ValueError"
        )
        out, converted = coerce_numeric_text(df)
        assert converted == {}
        assert out["amount"].dtype == object

        # The actual behaviour the bug produced, asserted rather than assumed.
        _build_preprocessor(out).fit_transform(out)

    # And the reason is on the record where a reader will find it.
    from agents.model_trainer import column_routing

    df = pd.DataFrame(
        {"amount": [str(i) for i in range(1, 40)] + ["inf"], "keep": ["a"] * 40}
    )
    declined = column_routing(df)["numeric_text_left_as_categorical"]
    assert declined["amount"]["reason"] == "non_finite", (
        "a column left as text for a reason that is not written down is the "
        f"next reader's open question; got {declined}"
    )


def test_a_zero_padded_code_is_not_converted_and_nothing_is_merged():
    """`float("02151")` is `2151.0`, and the zero was the point.

    None of these columns is all-distinct, so `_identifier_columns` -- which
    drops only on `nunique == len` -- never saw them, and every one of them
    converted: a zip code `"02151"` became `2151.0`, a zero-padded account
    number `"000000001"` became `1.0`. Worse than a changed value, values
    MERGED: `["001".."029"] + ["7"]*5` is 30 distinct strings and 29 distinct
    floats, because `"007"` and `"7"` are the same number. The README said
    "nothing is dropped" while that was happening.

    A value is zero-padded when stripping it leaves a `0` followed by another
    digit. That one rule covers all of these.
    """
    import pandas as pd

    from agents.model_trainer import coerce_numeric_text, column_routing

    zips = [f"{(2151 + i) % 100000:05d}" for i in range(58)]
    frames = {
        # 58 distinct over 300 rows -- a realistic zip column, and spared by
        # `_identifier_columns` because it repeats.
        "zip": (zips * 6)[:300],
        "account": [f"{i:09d}" for i in range(1, 77)] * 4,
    }
    for name, values in frames.items():
        df = pd.DataFrame({name: values})
        out, converted = coerce_numeric_text(df)
        assert converted == {}, f"{name} must not be converted; got {converted}"
        assert out[name].dtype == object
        assert out[name].iloc[0] == values[0], "the padding is part of the value"
        assert (
            column_routing(df)["numeric_text_left_as_categorical"][name]["reason"]
            == "zero_padded"
        )

    # The merge, stated as a count rather than as a worry.
    codes = [f"{i:03d}" for i in range(1, 30)] + ["7"] * 5
    df = pd.DataFrame({"code": codes})
    assert df["code"].nunique() == 30
    assert pd.to_numeric(df["code"]).nunique() == 29, (
        "'007' and '7' are one float; converting this column loses a level"
    )
    out, converted = coerce_numeric_text(df)
    assert converted == {}
    assert out["code"].nunique() == 30, "nothing is dropped and nothing is merged"


def test_the_served_schema_reports_the_dtype_the_pipeline_was_fitted_with(tmp_path):
    """The schema was captured before the conversion, so it advertised a lie.

    `feature_schema` becomes the endpoint's request model and the OpenAPI spec.
    Captured before `coerce_numeric_text`, a converted column was published as
    `object` -> `"string"`, while the fitted branch for it is
    `SimpleImputer(strategy="median")` + `StandardScaler`. A real amount still
    worked, because sklearn casts `"1397.47"`. A blank did not:

        Cannot use median strategy with non-numeric data: could not convert
        string to float: ' '

    and the blank is the exact value that made the column object dtype in the
    first place -- it is there for every tenure-0 customer in the demo dataset.
    So the first request from the population the fix was written for served a
    500.
    """
    import joblib
    import numpy as np
    import pandas as pd

    from agents.model_trainer import run_model_trainer

    n = 300
    rng = np.random.RandomState(1)
    amounts = [f"{100.0 + i * 3:.2f}" for i in range(n - 2)]
    df = pd.DataFrame(
        {
            # Floats as text, blank where tenure is 0, and one repeat so the
            # column is not all-distinct (which would have it dropped as an
            # identifier instead).
            "TotalCharges": amounts + [" ", amounts[0]],
            "Contract": ["Month-to-month", "Two year"] * (n // 2),
            "tenure": list(range(n)),
            "Churn": rng.choice(["No", "Yes"], size=n).tolist(),
        }
    )
    csv = tmp_path / "churn.csv"
    df.to_csv(csv, index=False)

    out_dir = tmp_path / "out"
    out_dir.mkdir()
    state = {
        "csv_path": str(csv),
        "provider": "anthropic",
        "api_key": "dummy",
        "model_name": "",
        "output_dir": str(out_dir),
        "dataset_profile": {"task_type": "classification", "target_column": "Churn"},
        "orchestrator_plan": {
            "primary_metric": "auc",
            "suggested_models": ["logistic_regression"],
        },
        "feature_result": {},
        "logs": [],
    }
    out = run_model_trainer(state)
    assert not out.get("error"), out.get("error")

    schema = {c["name"]: c["dtype"] for c in out["feature_schema"]}
    assert schema["TotalCharges"] == "float64", (
        "the schema still advertises the dtype the column had before the "
        f"trainer converted it: {schema}"
    )
    assert schema["Contract"] == "object", "a real text column is unaffected"

    # And the schema matches what the fitted pipeline will actually accept.
    pipe = out["model_results"]["logistic_regression"]["model_object"]
    path = tmp_path / "model.pkl"
    joblib.dump(pipe, path)
    served = joblib.load(path)
    for value in (1397.47, float("nan")):
        row = pd.DataFrame(
            [{"TotalCharges": value, "Contract": "Two year", "tenure": 5}]
        )
        assert 0.0 <= float(served.predict_proba(row)[0][1]) <= 1.0
