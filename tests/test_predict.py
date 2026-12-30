"""Tests for input validation, churn prediction and prediction explanations."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from src.config import DECISION_THRESHOLD, FEATURE_COLS
from src.predict import (
    build_customer_frame,
    classify_risk,
    explain_prediction,
    format_feature_value,
    load_artifacts,
    predict_churn,
    validate_customer_input,
)


# ---------------------------------------------------------------------------
# Fixtures
# ---------------------------------------------------------------------------
@pytest.fixture(scope="module")
def artifacts(trained_dir):
    return load_artifacts(trained_dir["models_dir"])


@pytest.fixture(scope="module")
def model(artifacts):
    return artifacts[0]


@pytest.fixture(scope="module")
def metadata(artifacts):
    return artifacts[1]


def valid_customer(metadata: dict) -> dict:
    """A customer built from the saved typical profile (always within valid ranges)."""
    reference = metadata["reference_profile"]
    return {
        "Gender": reference["Gender"],
        "Tenure Months": int(round(float(reference["Tenure Months"]))),
        "Contract": reference["Contract"],
        "Payment Method": reference["Payment Method"],
        "Monthly Charges": float(reference["Monthly Charges"]),
        "Total Charges": float(reference["Total Charges"]),
    }


def profile_customer(metadata: dict, tenure: float, contract: str, payment: str, monthly_fraction: float) -> dict:
    """Build a valid customer inside the training-data limits."""
    schema = metadata["input_schema"]
    numeric = schema["numeric"]
    categorical = schema["categorical"]

    def pick(options: list[str], preferred: str) -> str:
        return preferred if preferred in options else options[0]

    monthly_low = float(numeric["Monthly Charges"]["min"])
    monthly_high = float(numeric["Monthly Charges"]["max"])
    monthly = round(monthly_low + (monthly_high - monthly_low) * monthly_fraction, 2)

    tenure_low = float(numeric["Tenure Months"]["min"])
    tenure_high = float(numeric["Tenure Months"]["max"])
    tenure_value = min(max(float(tenure), tenure_low), tenure_high)

    total_low = float(numeric["Total Charges"]["min"])
    total_high = float(numeric["Total Charges"]["max"])
    total = round(min(max(tenure_value * monthly, total_low), total_high), 2)

    return {
        "Gender": categorical["Gender"][0],
        "Tenure Months": int(round(tenure_value)),
        "Contract": pick(categorical["Contract"], contract),
        "Payment Method": pick(categorical["Payment Method"], payment),
        "Monthly Charges": monthly,
        "Total Charges": total,
    }


# ---------------------------------------------------------------------------
# Loading artefacts
# ---------------------------------------------------------------------------
def test_load_artifacts(model, metadata):
    assert hasattr(model, "predict_proba")
    assert metadata["best_model"] in metadata["models"]
    assert set(metadata["input_schema"]["numeric"]) == {
        "Tenure Months",
        "Monthly Charges",
        "Total Charges",
    }
    assert set(metadata["input_schema"]["categorical"]) == {
        "Gender",
        "Contract",
        "Payment Method",
    }


def test_load_artifacts_missing_folder_raises(tmp_path):
    with pytest.raises(FileNotFoundError, match="src.train"):
        load_artifacts(tmp_path / "missing_models")


# ---------------------------------------------------------------------------
# Validation
# ---------------------------------------------------------------------------
def test_validate_accepts_valid_customer(metadata):
    customer = valid_customer(metadata)
    assert validate_customer_input(customer, metadata["input_schema"]) == []


def test_validate_accepts_numeric_strings(metadata):
    customer = valid_customer(metadata)
    customer["Tenure Months"] = "12"
    customer["Monthly Charges"] = "70.50"
    customer["Total Charges"] = "846.00"
    assert validate_customer_input(customer, metadata["input_schema"]) == []


@pytest.mark.parametrize(
    ("field", "value", "expected_fragment"),
    [
        ("Tenure Months", -3, "Tenure Months must be between"),
        ("Tenure Months", 100, "Tenure Months must be between"),
        ("Tenure Months", 12.5, "whole number"),
        ("Tenure Months", True, "Tenure Months must be a number"),
        ("Tenure Months", "abc", "Tenure Months must be a number"),
        ("Monthly Charges", 500.0, "Monthly Charges must be between"),
        ("Monthly Charges", "abc", "Monthly Charges must be a number"),
        ("Total Charges", -1, "Total Charges must be between"),
        ("Total Charges", float("nan"), "Total Charges is required"),
        ("Total Charges", pd.NA, "Total Charges is required"),
        ("Monthly Charges", np.float32("nan"), "Monthly Charges is required"),
        ("Monthly Charges", pd.NaT, "Monthly Charges is required"),
        ("Gender", "Unknown", "Gender must be one of"),
        ("Gender", pd.NA, "Gender is required"),
        ("Contract", "", "Contract is required"),
        ("Payment Method", None, "Payment Method is required"),
    ],
)
def test_validate_rejects_bad_values(metadata, field, value, expected_fragment):
    customer = valid_customer(metadata)
    customer[field] = value

    errors = validate_customer_input(customer, metadata["input_schema"])

    assert isinstance(errors, list) and errors
    assert any(expected_fragment in error for error in errors), errors


def test_validate_reports_missing_fields(metadata):
    customer = valid_customer(metadata)
    customer.pop("Gender")
    customer.pop("Monthly Charges")

    errors = validate_customer_input(customer, metadata["input_schema"])

    assert any("Gender is required" in error for error in errors)
    assert any("Monthly Charges is required" in error for error in errors)


def test_validate_rejects_invalid_schema_input(metadata):
    assert validate_customer_input(valid_customer(metadata), {}) == [
        "The input schema does not define any fields."
    ]
    assert validate_customer_input(["not", "a", "dict"], metadata["input_schema"]) == [
        "Customer details must be provided as a dictionary."
    ]


# ---------------------------------------------------------------------------
# Prediction
# ---------------------------------------------------------------------------
def test_build_customer_frame(metadata):
    customer = valid_customer(metadata)
    frame = build_customer_frame(customer)
    assert frame.shape == (1, len(FEATURE_COLS))
    assert list(frame.columns) == FEATURE_COLS
    assert np.isfinite(frame[["Tenure Months", "Monthly Charges", "Total Charges"]].to_numpy()).all()


def test_build_customer_frame_missing_field_raises(metadata):
    customer = valid_customer(metadata)
    customer.pop("Contract")
    with pytest.raises(ValueError, match="Contract"):
        build_customer_frame(customer)


def test_classify_risk_boundaries():
    assert classify_risk(0.0) == "Low"
    assert classify_risk(0.2999) == "Low"
    assert classify_risk(0.30) == "Moderate"
    assert classify_risk(0.5999) == "Moderate"
    assert classify_risk(0.60) == "High"
    assert classify_risk(1.0) == "High"


def test_predict_churn_returns_consistent_output(model, metadata):
    customer = valid_customer(metadata)

    result = predict_churn(model, customer)

    probability = result["churn_probability"]
    assert 0.0 <= probability <= 1.0
    assert result["stay_probability"] == pytest.approx(1.0 - probability)
    assert result["decision_threshold"] == DECISION_THRESHOLD
    assert result["prediction"] == (1 if probability >= DECISION_THRESHOLD else 0)
    assert result["will_churn"] is (probability >= DECISION_THRESHOLD)
    assert result["result"] == ("Churn" if result["will_churn"] else "Stay")
    assert result["risk_level"] == classify_risk(probability)

    # Prediction is deterministic for the same input
    assert predict_churn(model, customer) == result


def test_predict_churn_uses_inclusive_threshold_at_exact_tie(metadata):
    class TieModel:
        classes_ = np.array([0, 1])

        def predict_proba(self, frame):
            return np.tile([0.5, 0.5], (len(frame), 1))

    result = predict_churn(TieModel(), valid_customer(metadata))

    assert result["churn_probability"] == 0.5
    assert result["prediction"] == 1
    assert result["result"] == "Churn"
    assert result["will_churn"] is True
    assert result["risk_level"] == "Moderate"


def test_financially_loyal_profile_scores_lower_than_at_risk_profile(model, metadata):
    schema = metadata["input_schema"]
    loyal = profile_customer(
        metadata,
        tenure=1_000_000,
        contract="Two year",
        payment="Credit card (automatic)",
        monthly_fraction=0.0,
    )
    at_risk = profile_customer(
        metadata,
        tenure=0,
        contract="Month-to-month",
        payment="Electronic check",
        monthly_fraction=1.0,
    )

    assert validate_customer_input(loyal, schema) == []
    assert validate_customer_input(at_risk, schema) == []

    loyal_result = predict_churn(model, loyal)
    risk_result = predict_churn(model, at_risk)

    assert loyal_result["churn_probability"] < risk_result["churn_probability"] - 0.15
    assert loyal_result["result"] == "Stay"
    assert risk_result["result"] == "Churn"


# ---------------------------------------------------------------------------
# Explanations
# ---------------------------------------------------------------------------
def test_explain_prediction_structure_and_directions(model, metadata):
    customer = valid_customer(metadata)
    customer["Contract"] = "Two year"
    customer["Tenure Months"] = int(metadata["input_schema"]["numeric"]["Tenure Months"]["max"])

    impacts = explain_prediction(model, customer, metadata["reference_profile"])

    assert list(impacts.columns) == ["feature", "value", "reference_value", "impact", "direction"]
    assert len(impacts) == len(FEATURE_COLS)
    assert sorted(impacts["feature"].tolist()) == sorted(FEATURE_COLS)
    assert np.isfinite(impacts["impact"]).all()

    absolute = impacts["impact"].abs().to_numpy()
    assert np.all(absolute[:-1] >= absolute[1:] - 1e-9)  # sorted by absolute impact

    for _, row in impacts.iterrows():
        if row["impact"] > 0:
            assert row["direction"] == "increases"
        elif row["impact"] < 0:
            assert row["direction"] == "decreases"
        else:
            assert row["direction"] == "neutral"

    # A long-tenure two-year contract should lower risk relative to a typical customer.
    contract_row = impacts.loc[impacts["feature"] == "Contract"].iloc[0]
    assert contract_row["impact"] < 0


def test_explain_prediction_is_zero_for_the_typical_customer(model, metadata):
    reference = metadata["reference_profile"]
    typical = {
        "Gender": reference["Gender"],
        "Tenure Months": int(round(reference["Tenure Months"])),
        "Contract": reference["Contract"],
        "Payment Method": reference["Payment Method"],
        "Monthly Charges": float(reference["Monthly Charges"]),
        "Total Charges": float(reference["Total Charges"]),
    }

    impacts = explain_prediction(model, typical, reference)

    assert np.allclose(impacts["impact"].to_numpy(), 0.0, atol=1e-9)
    assert (impacts["direction"] == "neutral").all()


def test_explain_prediction_missing_reference_raises(model, metadata):
    customer = valid_customer(metadata)
    incomplete_reference = dict(metadata["reference_profile"])
    incomplete_reference.pop("Gender")

    with pytest.raises(ValueError, match="Gender"):
        explain_prediction(model, customer, incomplete_reference)


def test_format_feature_value():
    assert format_feature_value("Tenure Months", 12) == "12 months"
    assert format_feature_value("Monthly Charges", 70.5) == "$70.50"
    assert format_feature_value("Total Charges", 1397.5) == "$1,397.50"
    assert format_feature_value("Total Charges", 1234.567) == "$1,234.57"
    assert format_feature_value("Contract", "Two year") == "Two year"
