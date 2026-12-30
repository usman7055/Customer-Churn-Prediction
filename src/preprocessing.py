"""Data loading, cleaning and preprocessing pipelines.

Design notes
------------
* ``load_data`` reads the Excel workbook and validates its columns.
* ``clean_data`` fixes data quality problems (whitespace, wrong dtypes,
  blank Total Charges for brand-new customers, duplicate rows).
* ``build_preprocessor`` returns an *unfitted* scikit-learn ColumnTransformer
  that imputes, encodes and scales.  It is always fitted on the training split
  only (inside a Pipeline), which prevents data leakage from the test set.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.config import (
    CATEGORICAL_FEATURES,
    DATA_PATH,
    DROPPED_COLUMNS,
    FEATURE_COLS,
    NUMERIC_FEATURES,
    TARGET_COL,
    TEN_COLUMNS,
)


# ---------------------------------------------------------------------------
# Loading and cleaning
# ---------------------------------------------------------------------------
def load_data(path: Path | str = DATA_PATH, sheet_name: str | int = 0) -> pd.DataFrame:
    """Load the churn dataset from an Excel file and validate its columns."""
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(
            f"Dataset not found at: {path}\n"
            "Run 'python -m src.prepare_data' to create it from the original workbook."
        )

    df = pd.read_excel(path, sheet_name=sheet_name, engine="openpyxl")
    df.columns = [str(column).strip() for column in df.columns]

    missing_columns = [column for column in TEN_COLUMNS if column not in df.columns]
    if missing_columns:
        raise ValueError(
            "The dataset is missing required columns: " + ", ".join(missing_columns)
        )
    return df


def clean_data(df: pd.DataFrame) -> pd.DataFrame:
    """Clean the raw churn data and return a new DataFrame.

    Steps
    -----
    1. Strip leading/trailing spaces from column names and text values.
    2. Convert numeric columns to numbers (bad text becomes missing).
    3. Fill missing ``Total Charges`` with 0 for customers with 0 tenure
       (new customers have no billing history yet).
    4. Drop rows with an invalid/missing target and exact duplicate rows.
    """
    if not isinstance(df, pd.DataFrame):
        raise TypeError("clean_data expects a pandas DataFrame.")

    data = df.copy()
    data.columns = [str(column).strip() for column in data.columns]

    missing_columns = [column for column in TEN_COLUMNS if column not in data.columns]
    if missing_columns:
        raise ValueError(
            "The dataset is missing required columns: " + ", ".join(missing_columns)
        )

    # 1. Whitespace in text cells (e.g. " " in Total Charges) becomes empty text.
    for column in data.columns:
        data[column] = data[column].map(
            lambda value: value.strip() if isinstance(value, str) else value
        )

    # 2. Force numeric columns; blank/invalid text becomes NaN.
    numeric_columns = ["Tenure Months", "Monthly Charges", "Total Charges", "Churn Value"]
    for column in numeric_columns:
        data[column] = pd.to_numeric(data[column], errors="coerce")

    # 3. Domain rule: a customer with 0 tenure has not been billed yet.
    new_customer = data["Tenure Months"].eq(0) & data["Total Charges"].isna()
    data.loc[new_customer, "Total Charges"] = 0.0

    # 4. Target must be 0 or 1; remove rows we cannot learn from.
    data = data.dropna(subset=[TARGET_COL])
    data = data[data[TARGET_COL].isin([0, 1])].copy()
    data[TARGET_COL] = data[TARGET_COL].astype(int)

    # 5. Remove exact duplicate records.
    data = data.drop_duplicates().reset_index(drop=True)
    return data


def get_data_quality_report(
    raw_df: pd.DataFrame, clean_df: pd.DataFrame | None = None
) -> dict:
    """Summarise data-quality issues found in the raw data (for the dashboard)."""
    raw = raw_df.copy()
    raw.columns = [str(column).strip() for column in raw.columns]

    report: dict = {
        "raw_rows": int(len(raw)),
        "raw_columns": int(raw.shape[1]),
        "duplicate_rows_raw": int(raw.duplicated().sum()),
        "missing_values_raw": {
            str(column): int(count)
            for column, count in raw.isna().sum().items()
            if int(count) > 0
        },
        "missing_cells_raw": int(raw.isna().sum().sum()),
    }

    if "Total Charges" in raw.columns:
        numeric_total = pd.to_numeric(raw["Total Charges"], errors="coerce")
        report["non_numeric_total_charges"] = int(numeric_total.isna().sum())
    else:
        report["non_numeric_total_charges"] = 0

    if clean_df is not None:
        clean_total_missing = (
            int(pd.to_numeric(clean_df["Total Charges"], errors="coerce").isna().sum())
            if "Total Charges" in clean_df.columns
            else 0
        )
        report.update(
            {
                "clean_rows": int(len(clean_df)),
                "clean_columns": int(clean_df.shape[1]),
                "rows_removed": int(len(raw) - len(clean_df)),
                "total_charges_filled": int(
                    report["non_numeric_total_charges"] - clean_total_missing
                ),
                "missing_values_clean": {
                    str(column): int(count)
                    for column, count in clean_df.isna().sum().items()
                    if int(count) > 0
                },
            }
        )
        if TARGET_COL in clean_df.columns:
            churners = int(clean_df[TARGET_COL].sum())
            total = int(len(clean_df))
            report.update(
                {
                    "churners": churners,
                    "stayers": total - churners,
                    "churn_rate": float(churners / total) if total else 0.0,
                }
            )
    return report


def split_features_target(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    """Split a cleaned DataFrame into model features (X) and target (y)."""
    missing_columns = [
        column for column in FEATURE_COLS + [TARGET_COL] if column not in df.columns
    ]
    if missing_columns:
        raise ValueError(
            "Cannot build features; missing columns: " + ", ".join(missing_columns)
        )

    X = df[FEATURE_COLS].copy()
    y = df[TARGET_COL].astype(int).copy()
    return X, y


# ---------------------------------------------------------------------------
# Preprocessing pipeline
# ---------------------------------------------------------------------------
def build_preprocessor() -> ColumnTransformer:
    """Create the (unfitted) preprocessing transformer.

    * Numeric features: median imputation (learned on training data) + scaling.
    * Categorical features: most-frequent imputation + one-hot encoding.
      ``handle_unknown="ignore"`` makes the model safe for unseen categories.
    """
    numeric_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler()),
        ]
    )
    categorical_pipeline = Pipeline(
        steps=[
            ("imputer", SimpleImputer(strategy="most_frequent")),
            (
                "onehot",
                OneHotEncoder(handle_unknown="ignore", sparse_output=False),
            ),
        ]
    )

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", numeric_pipeline, NUMERIC_FEATURES),
            ("cat", categorical_pipeline, CATEGORICAL_FEATURES),
        ],
        remainder="drop",
        verbose_feature_names_out=False,
    )
    return preprocessor


def build_model_pipeline(estimator) -> Pipeline:
    """Wrap an estimator and a fresh preprocessor in a single Pipeline.

    Fitting the pipeline fits the imputers, scaler and encoder on the training
    data only, so no information from the test set leaks into training.
    """
    return Pipeline(
        steps=[
            ("preprocessor", build_preprocessor()),
            ("model", estimator),
        ]
    )


# ---------------------------------------------------------------------------
# Input schema / reference profile used by the dashboard
# ---------------------------------------------------------------------------
def build_input_schema(X_train: pd.DataFrame) -> dict:
    """Describe valid input values using statistics from the supplied features.

    The training routine passes the full cleaned feature matrix so that every
    real customer passes UI validation, including values that only occur in the
    test split.  This is a UI input schema only and never reaches the model as
    a feature, so it does not leak test information into training.
    """
    numeric: dict[str, dict] = {}
    for column in NUMERIC_FEATURES:
        series = pd.to_numeric(X_train[column], errors="coerce").dropna()
        numeric[column] = {
            "min": float(series.min()),
            "max": float(series.max()),
            "median": float(series.median()),
            "mean": float(series.mean()),
        }

    categorical: dict[str, list[str]] = {}
    for column in CATEGORICAL_FEATURES:
        values = X_train[column].dropna().astype(str).str.strip().unique().tolist()
        categorical[column] = sorted(values)

    return {
        "numeric": numeric,
        "categorical": categorical,
        "feature_columns": list(FEATURE_COLS),
        "dropped_columns": list(DROPPED_COLUMNS),
    }


def build_reference_profile(X_train: pd.DataFrame) -> dict:
    """Build a 'typical customer' profile (median numeric, most-frequent category).

    It is used to explain individual predictions: each factor's impact is how
    much the churn probability changes when that factor is replaced by the
    typical value, holding all other inputs fixed.
    """
    profile: dict = {}
    for column in NUMERIC_FEATURES:
        median_value = float(pd.to_numeric(X_train[column], errors="coerce").median())
        if column == "Tenure Months":
            median_value = float(round(median_value))
        profile[column] = median_value

    for column in CATEGORICAL_FEATURES:
        modes = X_train[column].dropna().astype(str).mode()
        if modes.empty:
            raise ValueError(f"Cannot compute a typical value for '{column}'.")
        profile[column] = str(modes.iloc[0])

    return profile
