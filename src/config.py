"""Central configuration for the Customer Churn Prediction System.

All paths are resolved relative to the project root so the project works on
Windows and Ubuntu without any code changes.
"""

from __future__ import annotations

from pathlib import Path

# ---------------------------------------------------------------------------
# Project paths
# ---------------------------------------------------------------------------
ROOT_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT_DIR / "data"
MODELS_DIR = ROOT_DIR / "models"
REPORTS_DIR = ROOT_DIR / "reports"
FIGURES_DIR = REPORTS_DIR / "figures"

# Original workbook that already exists in the project (never modified).
ORIGINAL_DATA_PATH = ROOT_DIR / "Telco_customer_churn (1).xlsx"
ORIGINAL_SHEET_NAME = "Sheet1"  # the 10-column reduced dataset inside the workbook

# The 10-column working copy created from the original workbook's Sheet1.
DATA_PATH = DATA_DIR / "Telco_Customer_Churn_Reduced_10_Columns.xlsx"
DATA_SHEET_NAME = "Telco_Churn"

# Saved artefacts (created by `python -m src.train`)
BEST_MODEL_PATH = MODELS_DIR / "best_model.joblib"
PREPROCESSOR_PATH = MODELS_DIR / "preprocessing.joblib"
METADATA_PATH = MODELS_DIR / "model_metadata.json"
COMPARISON_PATH = MODELS_DIR / "model_comparison.csv"

# ---------------------------------------------------------------------------
# Dataset schema
# ---------------------------------------------------------------------------
TEN_COLUMNS = [
    "CustomerID",
    "Gender",
    "Tenure Months",
    "Contract",
    "Payment Method",
    "Monthly Charges",
    "Total Charges",
    "Churn Label",
    "Churn Value",
    "Churn Reason",
]

TARGET_COL = "Churn Value"          # 1 = churned, 0 = stayed
TARGET_LABEL_COL = "Churn Label"    # "Yes" / "No" (duplicate of target, not a feature)
ID_COL = "CustomerID"
CHURN_REASON_COL = "Churn Reason"   # only known AFTER a customer churns

NUMERIC_FEATURES = ["Tenure Months", "Monthly Charges", "Total Charges"]
CATEGORICAL_FEATURES = ["Gender", "Contract", "Payment Method"]
FEATURE_COLS = NUMERIC_FEATURES + CATEGORICAL_FEATURES

# Columns intentionally excluded from the model (see README for reasons).
DROPPED_COLUMNS = [ID_COL, TARGET_LABEL_COL, TARGET_COL, CHURN_REASON_COL]

# ---------------------------------------------------------------------------
# Training settings
# ---------------------------------------------------------------------------
RANDOM_STATE = 42
TEST_SIZE = 0.20

MODEL_SLUGS = {
    "Logistic Regression": "logistic_regression",
    "Decision Tree": "decision_tree",
    "Random Forest": "random_forest",
}

METRIC_COLUMNS = ["Accuracy", "Precision", "Recall", "F1-Score", "ROC-AUC"]

# ---------------------------------------------------------------------------
# Prediction / UI settings
# ---------------------------------------------------------------------------
DECISION_THRESHOLD = 0.50   # probability >= 0.50 -> predicted to churn
RISK_LOW_BELOW = 0.30       # probability < 0.30 -> "Low" risk
RISK_HIGH_FROM = 0.60       # probability >= 0.60 -> "High" risk
