"""Tests for loading, cleaning and preprocessing the churn data."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split

from src.config import (
    CATEGORICAL_FEATURES,
    FEATURE_COLS,
    NUMERIC_FEATURES,
    ORIGINAL_DATA_PATH,
    ORIGINAL_SHEET_NAME,
    TARGET_COL,
    TEN_COLUMNS,
)
from src.preprocessing import (
    build_input_schema,
    build_model_pipeline,
    build_preprocessor,
    build_reference_profile,
    clean_data,
    get_data_quality_report,
    load_data,
    split_features_target,
)


def _raw_sample() -> pd.DataFrame:
    """A tiny raw sample that contains typical data-quality problems."""
    return pd.DataFrame(
        [
            {
                "CustomerID": "A1",
                "Gender": "Female",
                "Tenure Months": 2,
                "Contract": "Month-to-month",
                "Payment Method": "Electronic check",
                "Monthly Charges": 70.7,
                "Total Charges": 151.65,
                "Churn Label": "Yes",
                "Churn Value": 1,
                "Churn Reason": "Moved",
            },
            {
                "CustomerID": "A2",
                "Gender": " Male ",
                "Tenure Months": 0,
                "Contract": "Two year",
                "Payment Method": "Mailed check",
                "Monthly Charges": 52.55,
                "Total Charges": "   ",
                "Churn Label": "No",
                "Churn Value": 0,
                "Churn Reason": None,
            },
            {
                # Exact duplicate of row A1
                "CustomerID": "A1",
                "Gender": "Female",
                "Tenure Months": 2,
                "Contract": "Month-to-month",
                "Payment Method": "Electronic check",
                "Monthly Charges": 70.7,
                "Total Charges": 151.65,
                "Churn Label": "Yes",
                "Churn Value": 1,
                "Churn Reason": "Moved",
            },
            {
                "CustomerID": "A4",
                "Gender": None,
                "Tenure Months": 5,
                "Contract": "One year",
                "Payment Method": "Credit card (automatic)",
                "Monthly Charges": "bad",
                "Total Charges": "100",
                "Churn Label": "No",
                "Churn Value": 0,
                "Churn Reason": None,
            },
            {
                # Invalid target -> row must be dropped
                "CustomerID": "A5",
                "Gender": "Male",
                "Tenure Months": 10,
                "Contract": "Two year",
                "Payment Method": "Mailed check",
                "Monthly Charges": 40.0,
                "Total Charges": 400.0,
                "Churn Label": "?",
                "Churn Value": "not-a-number",
                "Churn Reason": None,
            },
        ]
    )


# ---------------------------------------------------------------------------
# Loading
# ---------------------------------------------------------------------------
def test_load_data_shape_and_columns(raw_df):
    assert raw_df.shape == (7043, 10)
    assert list(raw_df.columns) == TEN_COLUMNS


def test_load_data_missing_file_raises(tmp_path):
    with pytest.raises(FileNotFoundError, match="Dataset not found"):
        load_data(tmp_path / "does_not_exist.xlsx")


def test_working_dataset_matches_original_sheet(raw_df):
    if not ORIGINAL_DATA_PATH.exists():
        pytest.skip("Original workbook is not available in this environment.")
    original = pd.read_excel(ORIGINAL_DATA_PATH, sheet_name=ORIGINAL_SHEET_NAME)
    original.columns = [str(column).strip() for column in original.columns]
    pd.testing.assert_frame_equal(raw_df, original, check_dtype=False)


# ---------------------------------------------------------------------------
# Cleaning
# ---------------------------------------------------------------------------
def test_clean_real_data(clean_df):
    assert len(clean_df) == 7043
    assert clean_df.duplicated().sum() == 0
    assert clean_df[TARGET_COL].isin([0, 1]).all()
    assert pd.api.types.is_numeric_dtype(clean_df["Total Charges"])
    assert pd.api.types.is_numeric_dtype(clean_df["Monthly Charges"])
    assert clean_df["Total Charges"].isna().sum() == 0

    # All 11 blank Total Charges belong to 0-tenure customers and become 0.00.
    new_customers = clean_df[clean_df["Tenure Months"] == 0]
    assert len(new_customers) == 11
    assert (new_customers["Total Charges"] == 0.0).all()

    # Text columns have no leading/trailing whitespace left.
    for column in CATEGORICAL_FEATURES:
        values = clean_df[column].astype(str)
        assert (values == values.str.strip()).all()

    # Churn rate is 26.54% in this dataset (1,869 churned / 7,043 customers).
    assert int(clean_df[TARGET_COL].sum()) == 1869
    assert clean_df[TARGET_COL].mean() == pytest.approx(0.26537, abs=1e-4)


def test_clean_data_handles_missing_duplicates_and_bad_values():
    cleaned = clean_data(_raw_sample())

    assert len(cleaned) == 3  # duplicate row and invalid-target row removed
    assert cleaned["CustomerID"].tolist() == ["A1", "A2", "A4"]
    assert cleaned[TARGET_COL].tolist() == [1, 0, 0]

    # Whitespace stripped and blank Total Charges for tenure 0 filled with 0.0
    row_a2 = cleaned.loc[cleaned["CustomerID"] == "A2"].iloc[0]
    assert row_a2["Gender"] == "Male"
    assert row_a2["Total Charges"] == 0.0

    # Non-numeric "bad" monthly charge becomes NaN (imputed later by the pipeline)
    row_a4 = cleaned.loc[cleaned["CustomerID"] == "A4"].iloc[0]
    assert pd.isna(row_a4["Monthly Charges"])
    assert row_a4["Total Charges"] == 100.0


def test_clean_data_requires_all_columns():
    broken = _raw_sample().drop(columns=["Contract"])
    with pytest.raises(ValueError, match="Contract"):
        clean_data(broken)


def test_data_quality_report(raw_df, clean_df):
    report = get_data_quality_report(raw_df, clean_df)

    assert report["raw_rows"] == 7043
    assert report["clean_rows"] == 7043
    assert report["duplicate_rows_raw"] == 0
    assert report["non_numeric_total_charges"] == 11
    assert report["total_charges_filled"] == 11
    assert report["churners"] == 1869
    assert report["stayers"] == 5174
    assert report["churn_rate"] == pytest.approx(0.26537, abs=1e-4)
    # Only Churn Reason remains blank after cleaning (expected - post-churn field)
    assert report["missing_values_clean"] == {"Churn Reason": 5174}


# ---------------------------------------------------------------------------
# Feature / target split
# ---------------------------------------------------------------------------
def test_split_features_target(clean_df):
    X, y = split_features_target(clean_df)
    assert list(X.columns) == FEATURE_COLS
    assert len(X) == len(y) == 7043
    assert y.name == TARGET_COL
    for leaky_column in ["CustomerID", "Churn Label", "Churn Reason", "Churn Value"]:
        assert leaky_column not in X.columns


# ---------------------------------------------------------------------------
# Preprocessing pipeline
# ---------------------------------------------------------------------------
def test_preprocessor_fit_transform_and_unseen_categories(clean_df):
    X, y = split_features_target(clean_df)
    X_train, X_test, _, _ = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    preprocessor = build_preprocessor()
    assert not hasattr(preprocessor, "transformers_")  # unfitted at this point

    transformed = preprocessor.fit_transform(X_train)
    names = list(preprocessor.get_feature_names_out())

    assert transformed.shape[0] == len(X_train)
    assert transformed.shape[1] == len(names)
    assert names[: len(NUMERIC_FEATURES)] == NUMERIC_FEATURES
    assert np.isfinite(transformed).all()

    for expected in [
        "Gender_Female",
        "Gender_Male",
        "Contract_Month-to-month",
        "Contract_One year",
        "Contract_Two year",
        "Payment Method_Electronic check",
    ]:
        assert expected in names

    # StandardScaler was fitted on the training rows -> numeric columns have mean 0, std 1.
    assert np.allclose(transformed[:, :3].mean(axis=0), 0.0, atol=1e-6)
    assert np.allclose(transformed[:, :3].std(axis=0), 1.0, atol=1e-6)

    # Unseen categories must be ignored gracefully instead of raising an error.
    X_unseen = X_test.head(3).copy()
    X_unseen["Contract"] = "Lifetime contract"
    X_unseen["Payment Method"] = "Crypto wallet"
    transformed_unseen = preprocessor.transform(X_unseen)
    assert transformed_unseen.shape == (3, len(names))
    assert np.isfinite(transformed_unseen).all()


def test_model_pipeline_keeps_preprocessor_unfitted_until_fit(clean_df):
    X, y = split_features_target(clean_df)
    pipeline = build_model_pipeline(LogisticRegression(max_iter=1000))

    preprocessor = pipeline.named_steps["preprocessor"]
    assert not hasattr(preprocessor, "transformers_")

    pipeline.fit(X, y)
    assert hasattr(preprocessor, "transformers_")
    assert pipeline.predict_proba(X.head(5)).shape == (5, 2)

    # The numeric imputer statistics equal training medians (fitted on training data).
    imputer = preprocessor.named_transformers_["num"].named_steps["imputer"]
    expected_medians = X[NUMERIC_FEATURES].median().to_numpy()
    assert np.allclose(imputer.statistics_, expected_medians)


def test_input_schema_and_reference_profile(clean_df):
    X, _ = split_features_target(clean_df)
    schema = build_input_schema(X)
    profile = build_reference_profile(X)

    assert set(schema["numeric"]) == set(NUMERIC_FEATURES)
    assert set(schema["categorical"]) == set(CATEGORICAL_FEATURES)
    assert schema["feature_columns"] == FEATURE_COLS

    assert schema["numeric"]["Tenure Months"]["min"] == 0.0
    assert schema["numeric"]["Tenure Months"]["max"] == 72.0
    assert schema["numeric"]["Monthly Charges"]["min"] == pytest.approx(18.25)
    assert schema["numeric"]["Monthly Charges"]["max"] == pytest.approx(118.75)
    assert schema["numeric"]["Total Charges"]["max"] == pytest.approx(8684.8)

    for column in NUMERIC_FEATURES:
        limits = schema["numeric"][column]
        assert limits["min"] <= limits["median"] <= limits["max"]

    for column in CATEGORICAL_FEATURES:
        assert schema["categorical"][column] == sorted(X[column].dropna().unique().tolist())

    assert list(profile.keys()) == FEATURE_COLS
    assert profile["Contract"] == "Month-to-month"
    assert profile["Tenure Months"] == 29.0
    assert profile["Gender"] in schema["categorical"]["Gender"]
    for column in NUMERIC_FEATURES:
        limits = schema["numeric"][column]
        assert limits["min"] <= profile[column] <= limits["max"]
