"""Prediction, input validation and local explanation helpers.

Used by the Streamlit dashboard and by the test-suite.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from src.config import (
    CATEGORICAL_FEATURES,
    DECISION_THRESHOLD,
    FEATURE_COLS,
    METADATA_PATH,
    MODELS_DIR,
    NUMERIC_FEATURES,
    RISK_HIGH_FROM,
    RISK_LOW_BELOW,
)

BEST_MODEL_FILENAME = "best_model.joblib"
METADATA_FILENAME = "model_metadata.json"


# ---------------------------------------------------------------------------
# Loading saved artefacts
# ---------------------------------------------------------------------------
def load_artifacts(models_dir: Path | str = MODELS_DIR):
    """Load the saved best model pipeline and its metadata JSON file."""
    models_dir = Path(models_dir)
    model_path = models_dir / BEST_MODEL_FILENAME
    metadata_path = models_dir / METADATA_FILENAME

    missing = [str(path) for path in (model_path, metadata_path) if not path.exists()]
    if missing:
        raise FileNotFoundError(
            "Model artefacts were not found: " + ", ".join(missing) + "\n"
            "Run 'python -m src.train' first to train and save the models."
        )

    model = joblib.load(model_path)
    with open(metadata_path, "r", encoding="utf-8") as file:
        metadata = json.load(file)
    return model, metadata


# ---------------------------------------------------------------------------
# Input validation
# ---------------------------------------------------------------------------
def _is_missing(value) -> bool:
    """Return True for None, empty/whitespace text and NA-like scalars.

    Handles None, ``float('nan')``, ``np.float32('nan')``, ``pd.NA``, ``pd.NaT``
    and empty strings.  Container values (lists, dicts, arrays) are not treated
    as missing; validation reports them as the wrong type instead.
    """
    if value is None:
        return True
    if isinstance(value, str):
        return value.strip() == ""
    if isinstance(value, (bool, int, float, complex, np.number)):
        try:
            return bool(pd.isna(value))
        except (TypeError, ValueError):
            return False
    if isinstance(value, (list, tuple, dict, set, np.ndarray, pd.Series, pd.Index)):
        return False
    try:
        result = pd.isna(value)
    except (TypeError, ValueError):
        return False
    return bool(result) if isinstance(result, (bool, np.bool_)) else False


def validate_customer_input(customer: dict, schema: dict) -> list[str]:
    """Validate manually entered customer details.

    Returns a list of user-friendly error messages (empty list = valid).
    Numeric limits and allowed categories come from the training data.
    """
    if not isinstance(customer, dict):
        return ["Customer details must be provided as a dictionary."]
    if not isinstance(schema, dict):
        return ["The input schema is missing or invalid."]

    numeric = schema.get("numeric", {})
    categorical = schema.get("categorical", {})
    if not numeric and not categorical:
        return ["The input schema does not define any fields."]

    errors: list[str] = []

    for column, limits in numeric.items():
        value = customer.get(column)
        if _is_missing(value):
            errors.append(f"{column} is required.")
            continue
        if isinstance(value, bool):
            errors.append(f"{column} must be a number.")
            continue

        try:
            number = float(value)
        except (TypeError, ValueError):
            errors.append(f"{column} must be a number (got '{value}').")
            continue

        if not math.isfinite(number):
            errors.append(f"{column} must be a finite number.")
            continue

        low, high = float(limits["min"]), float(limits["max"])
        if number < low or number > high:
            errors.append(
                f"{column} must be between {low:g} and {high:g} (got {number:g})."
            )
            continue

        if column == "Tenure Months" and not number.is_integer():
            errors.append("Tenure Months must be a whole number of months.")
        if number < 0:
            errors.append(f"{column} cannot be negative.")

    for column, options in categorical.items():
        value = customer.get(column)
        if _is_missing(value):
            errors.append(f"{column} is required.")
            continue
        text = str(value).strip()
        if text not in options:
            errors.append(
                f"{column} must be one of: {', '.join(options)} (got '{value}')."
            )

    return errors


# ---------------------------------------------------------------------------
# Prediction
# ---------------------------------------------------------------------------
def build_customer_frame(customer: dict) -> pd.DataFrame:
    """Convert a validated customer dictionary into a one-row DataFrame."""
    missing = [column for column in FEATURE_COLS if column not in customer]
    if missing:
        raise ValueError("Missing customer fields: " + ", ".join(missing))

    tenure = float(customer["Tenure Months"])
    row = {
        "Tenure Months": int(tenure) if tenure.is_integer() else tenure,
        "Monthly Charges": float(customer["Monthly Charges"]),
        "Total Charges": float(customer["Total Charges"]),
        "Gender": str(customer["Gender"]).strip(),
        "Contract": str(customer["Contract"]).strip(),
        "Payment Method": str(customer["Payment Method"]).strip(),
    }
    return pd.DataFrame([row], columns=FEATURE_COLS)


def _churn_probability(model, frame: pd.DataFrame) -> float:
    """Return P(churn = 1) for a feature DataFrame."""
    probabilities = model.predict_proba(frame)[0]
    classes = list(model.classes_)
    churn_index = classes.index(1) if 1 in classes else 1
    return float(probabilities[churn_index])


def classify_risk(probability: float) -> str:
    """Group a churn probability into a simple Low / Moderate / High band."""
    if probability < RISK_LOW_BELOW:
        return "Low"
    if probability < RISK_HIGH_FROM:
        return "Moderate"
    return "High"


def predict_churn(model, customer: dict) -> dict:
    """Predict churn for one customer and return label, probability and risk."""
    frame = build_customer_frame(customer)
    churn_probability = _churn_probability(model, frame)
    will_churn = churn_probability >= DECISION_THRESHOLD

    return {
        "churn_probability": churn_probability,
        "stay_probability": 1.0 - churn_probability,
        "prediction": 1 if will_churn else 0,
        "result": "Churn" if will_churn else "Stay",
        "will_churn": bool(will_churn),
        "risk_level": classify_risk(churn_probability),
        "decision_threshold": DECISION_THRESHOLD,
    }


# ---------------------------------------------------------------------------
# Local explanation
# ---------------------------------------------------------------------------
def explain_prediction(model, customer: dict, reference_profile: dict) -> pd.DataFrame:
    """Explain one prediction using a simple, model-agnostic method.

    For every factor, the customer's value is replaced by the "typical"
    customer's value (training median for numbers, most-frequent category for
    text) and the churn probability is recalculated.

    ``impact`` = (actual churn probability - churn probability without this
    factor) * 100, in percentage points.  Positive impacts push the prediction
    towards churn; negative impacts push it towards staying.  Interactions
    between features mean the impacts do not have to add up exactly.
    """
    frame = build_customer_frame(customer)
    base_probability = _churn_probability(model, frame)
    rows = []

    for feature in FEATURE_COLS:
        if feature not in reference_profile:
            raise ValueError(f"Reference profile is missing '{feature}'.")

        reference_value = reference_profile[feature]
        perturbed = frame.copy()
        if feature in NUMERIC_FEATURES:
            perturbed[feature] = float(reference_value)
        else:
            perturbed[feature] = str(reference_value)

        perturbed_probability = _churn_probability(model, perturbed)
        impact = (base_probability - perturbed_probability) * 100.0

        if impact > 0:
            direction = "increases"
        elif impact < 0:
            direction = "decreases"
        else:
            direction = "neutral"

        rows.append(
            {
                "feature": feature,
                "value": frame.iloc[0][feature],
                "reference_value": reference_value,
                "impact": impact,
                "direction": direction,
            }
        )

    impacts = pd.DataFrame(rows)
    impacts = impacts.reindex(impacts["impact"].abs().sort_values(ascending=False).index)
    return impacts.reset_index(drop=True)


def format_feature_value(feature: str, value) -> str:
    """Human-friendly formatting for a feature value."""
    if feature == "Tenure Months":
        return f"{int(round(float(value)))} months"
    if feature in ("Monthly Charges", "Total Charges"):
        return f"${float(value):,.2f}"
    return str(value)
