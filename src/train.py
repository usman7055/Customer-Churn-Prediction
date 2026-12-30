"""Train, evaluate, compare and save the churn prediction models.

Run from the project root:
    python -m src.train

What it does
------------
1. Loads and cleans the dataset.
2. Splits it 80/20 with stratification (random_state=42).
3. Trains Logistic Regression, Decision Tree and Random Forest pipelines.
4. Evaluates Accuracy, Precision, Recall, F1-score and ROC-AUC on the test set.
5. Selects the best model by F1-score (recall, ROC-AUC, accuracy as tie-breaks).
6. Saves every trained pipeline, the best model, the fitted preprocessing
   pipeline, metadata (JSON) and the comparison table (CSV) to ``models/``.
"""

from __future__ import annotations

import json
from datetime import datetime
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier

from src.config import (
    DATA_PATH,
    DECISION_THRESHOLD,
    FIGURES_DIR,
    METRIC_COLUMNS,
    MODEL_SLUGS,
    MODELS_DIR,
    RANDOM_STATE,
    ROOT_DIR,
    TARGET_COL,
    TEST_SIZE,
)
from src.preprocessing import (
    build_input_schema,
    build_model_pipeline,
    build_reference_profile,
    clean_data,
    get_data_quality_report,
    load_data,
    split_features_target,
)


# ---------------------------------------------------------------------------
# Models
# ---------------------------------------------------------------------------
def build_models() -> dict:
    """Return fresh, unfitted estimators for the three required models."""
    return {
        "Logistic Regression": LogisticRegression(
            max_iter=1000,
            random_state=RANDOM_STATE,
        ),
        "Decision Tree": DecisionTreeClassifier(
            max_depth=5,
            min_samples_leaf=10,
            random_state=RANDOM_STATE,
        ),
        "Random Forest": RandomForestClassifier(
            n_estimators=300,
            random_state=RANDOM_STATE,
            n_jobs=-1,
        ),
    }


# ---------------------------------------------------------------------------
# Evaluation helpers
# ---------------------------------------------------------------------------
def split_data(X: pd.DataFrame, y: pd.Series):
    """Stratified 80/20 train-test split (same class ratio in both parts)."""
    return train_test_split(
        X,
        y,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
        stratify=y,
    )


def evaluate_predictions(y_true, y_pred, y_proba) -> dict:
    """Compute all comparison metrics plus confusion matrix and ROC curve.

    Precision, Recall and F1 refer to the positive class (churned customers).
    """
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    y_proba = np.asarray(y_proba)

    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    report = classification_report(
        y_true,
        y_pred,
        labels=[0, 1],
        target_names=["Stayed", "Churned"],
        output_dict=True,
        zero_division=0,
    )
    fpr, tpr, _ = roc_curve(y_true, y_proba)

    metrics = {
        "Accuracy": float(accuracy_score(y_true, y_pred)),
        "Precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "Recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "F1-Score": float(f1_score(y_true, y_pred, zero_division=0)),
        "ROC-AUC": float(roc_auc_score(y_true, y_proba)),
    }

    return {
        "metrics": metrics,
        "confusion_matrix": cm.tolist(),
        "classification_report": report,
        "roc_curve": {
            "fpr": [round(float(value), 4) for value in fpr],
            "tpr": [round(float(value), 4) for value in tpr],
        },
    }


def get_feature_importance(pipeline) -> dict[str, float]:
    """Return built-in feature importances, normalised to sum to 1.

    * Linear models: absolute value of the coefficients.
    * Tree models: impurity-based feature importances.
    The preprocessor is inside the pipeline, so names include one-hot columns
    (for example ``Contract_Month-to-month``).
    """
    preprocessor = pipeline.named_steps["preprocessor"]
    model = pipeline.named_steps["model"]
    feature_names = [str(name) for name in preprocessor.get_feature_names_out()]

    if hasattr(model, "feature_importances_"):
        raw_values = np.asarray(model.feature_importances_, dtype=float)
    elif hasattr(model, "coef_"):
        raw_values = np.abs(np.asarray(model.coef_, dtype=float)).ravel()
    else:
        return {}

    total = raw_values.sum()
    if total <= 0:
        return {name: 0.0 for name in feature_names}

    weights = raw_values / total
    order = np.argsort(weights)[::-1]
    return {feature_names[index]: float(weights[index]) for index in order}


def fit_and_evaluate_models(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_test: pd.DataFrame,
    y_test: pd.Series,
    models: dict | None = None,
) -> dict:
    """Fit every model pipeline on the training set and evaluate on the test set."""
    models = build_models() if models is None else models
    results: dict = {}

    for name, estimator in models.items():
        pipeline = build_model_pipeline(clone(estimator))
        pipeline.fit(X_train, y_train)  # preprocessor is fitted on training data only

        # Apply the documented rule (churn when probability >= threshold)
        # instead of estimator.predict(), whose argmax tie-break at exactly
        # 0.50 would disagree with the dashboard for even-sized ensembles.
        y_proba = pipeline.predict_proba(X_test)[:, 1]
        y_pred = (y_proba >= DECISION_THRESHOLD).astype(int)
        evaluation = evaluate_predictions(y_test, y_pred, y_proba)

        evaluation["pipeline"] = pipeline
        train_proba = pipeline.predict_proba(X_train)[:, 1]
        train_pred = (train_proba >= DECISION_THRESHOLD).astype(int)
        evaluation["train_accuracy"] = float(accuracy_score(y_train, train_pred))
        evaluation["feature_importance"] = get_feature_importance(pipeline)
        results[name] = evaluation

    return results


def select_best_model(results: dict) -> str:
    """Pick the best model: highest F1, then recall, ROC-AUC and accuracy."""
    def ranking_key(item):
        name, result = item
        metrics = result["metrics"]
        return (
            metrics["F1-Score"],
            metrics["Recall"],
            metrics["ROC-AUC"],
            metrics["Accuracy"],
            name,  # deterministic last resort
        )

    return max(results.items(), key=ranking_key)[0]


def build_comparison_frame(results: dict) -> pd.DataFrame:
    """Create a Model x Metric table from the training results."""
    rows = {
        name: {metric: result["metrics"][metric] for metric in METRIC_COLUMNS}
        for name, result in results.items()
    }
    frame = pd.DataFrame.from_dict(rows, orient="index", columns=METRIC_COLUMNS)
    frame.index.name = "Model"
    return frame


# ---------------------------------------------------------------------------
# Serialisation helpers
# ---------------------------------------------------------------------------
def _to_json_friendly(value):
    """Recursively convert numpy types to plain Python types for JSON."""
    if isinstance(value, dict):
        return {str(key): _to_json_friendly(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_to_json_friendly(item) for item in value]
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, np.floating):
        return float(value)
    if isinstance(value, np.ndarray):
        return value.tolist()
    return value


def _round_floats(value, digits: int = 4):
    if isinstance(value, dict):
        return {key: _round_floats(item, digits) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_round_floats(item, digits) for item in value]
    if isinstance(value, float):
        return round(value, digits)
    return value


def _relative_path(path: Path) -> str:
    try:
        return str(Path(path).resolve().relative_to(ROOT_DIR))
    except ValueError:
        return str(path)


# ---------------------------------------------------------------------------
# Main training routine
# ---------------------------------------------------------------------------
def run_training(
    data_path: Path | str = DATA_PATH,
    models_dir: Path | str = MODELS_DIR,
    figures_dir: Path | str | None = None,
    save_figures: bool = True,
    verbose: bool = True,
) -> dict:
    """Run the full training workflow and return the saved metadata."""
    data_path = Path(data_path)
    models_dir = Path(models_dir)
    models_dir.mkdir(parents=True, exist_ok=True)

    # 1. Data -------------------------------------------------------------
    raw_df = load_data(data_path)
    clean_df = clean_data(raw_df)
    quality_report = get_data_quality_report(raw_df, clean_df)
    X, y = split_features_target(clean_df)

    # 2. Split ------------------------------------------------------------
    X_train, X_test, y_train, y_test = split_data(X, y)

    # 3. Train and evaluate ------------------------------------------------
    results = fit_and_evaluate_models(X_train, y_train, X_test, y_test)
    best_model_name = select_best_model(results)
    best_pipeline = results[best_model_name]["pipeline"]

    # 4. Save models and preprocessor -------------------------------------
    for name, result in results.items():
        joblib.dump(
            result["pipeline"],
            models_dir / f"{MODEL_SLUGS[name]}.joblib",
            compress=3,
        )
    joblib.dump(best_pipeline, models_dir / "best_model.joblib", compress=3)
    joblib.dump(best_pipeline.named_steps["preprocessor"], models_dir / "preprocessing.joblib", compress=3)

    comparison = build_comparison_frame(results)
    comparison.to_csv(models_dir / "model_comparison.csv", float_format="%.4f")

    # 5. Metadata used by the dashboard ------------------------------------
    metadata = {
        "created_at": datetime.now().astimezone().isoformat(timespec="seconds"),
        "dataset": {
            "name": "Telco Customer Churn - Reduced (10 columns)",
            "working_file": _relative_path(data_path),
            "records": int(len(clean_df)),
            "columns": int(clean_df.shape[1]),
            "features": list(X.columns),
            "numeric_features": ["Tenure Months", "Monthly Charges", "Total Charges"],
            "categorical_features": ["Gender", "Contract", "Payment Method"],
            "target": TARGET_COL,
            "dropped_columns": ["CustomerID", "Churn Label", "Churn Value", "Churn Reason"],
            "churners": int(quality_report.get("churners", 0)),
            "stayers": int(quality_report.get("stayers", 0)),
            "churn_rate": float(quality_report.get("churn_rate", 0.0)),
            "quality": quality_report,
        },
        "training": {
            "test_size": TEST_SIZE,
            "random_state": RANDOM_STATE,
            "stratified": True,
            "train_rows": int(len(X_train)),
            "test_rows": int(len(X_test)),
            "train_churn_rate": float(y_train.mean()),
            "test_churn_rate": float(y_test.mean()),
            "models": {
                name: str(result["pipeline"].named_steps["model"])
                for name, result in results.items()
            },
        },
        "models": {
            name: {
                "metrics": {metric: round(result["metrics"][metric], 4) for metric in METRIC_COLUMNS},
                "confusion_matrix": result["confusion_matrix"],
                "classification_report": _round_floats(
                    _to_json_friendly(result["classification_report"])
                ),
                "roc_curve": result["roc_curve"],
                "feature_importance": {
                    feature: round(weight, 4)
                    for feature, weight in result["feature_importance"].items()
                },
                "train_accuracy": round(result["train_accuracy"], 4),
                "file": f"{MODEL_SLUGS[name]}.joblib",
            }
            for name, result in results.items()
        },
        "metrics_columns": list(METRIC_COLUMNS),
        "best_model": best_model_name,
        "best_model_file": "best_model.joblib",
        "preprocessor_file": "preprocessing.joblib",
        "comparison_file": "model_comparison.csv",
        "selection_rule": (
            "Highest test F1-score; ties are broken by recall, then ROC-AUC, then accuracy."
        ),
        # UI validation bounds come from the full cleaned dataset so every real
        # customer is accepted, even values that only occur in the test split.
        "input_schema": build_input_schema(X),
        # The "typical customer" baseline for explanations is the training median/mode.
        "reference_profile": build_reference_profile(X_train),
    }

    with open(models_dir / "model_metadata.json", "w", encoding="utf-8") as file:
        json.dump(_to_json_friendly(metadata), file, indent=2)

    # 6. Optional: save EDA figures (reports/figures) ----------------------
    saved_figures: list[Path] = []
    if save_figures:
        from src.visualization import save_eda_figures

        target_dir = Path(figures_dir) if figures_dir is not None else FIGURES_DIR
        saved_figures = save_eda_figures(clean_df, target_dir)

    if verbose:
        print("=" * 62)
        print("CUSTOMER CHURN MODEL TRAINING COMPLETE")
        print("=" * 62)
        print(f"Dataset : {len(clean_df):,} records | {clean_df.shape[1]} columns")
        print(f"Features: {', '.join(X.columns)}")
        print(f"Split   : {len(X_train):,} train / {len(X_test):,} test (stratified 80/20)")
        print("")
        print("Test-set performance:")
        print(comparison.round(4).to_string())
        print("")
        print(f"Best model: {best_model_name}")
        print(f"Selection : {metadata['selection_rule']}")
        print("")
        print(f"Saved models : {models_dir}")
        if save_figures:
            print(f"Saved figures: {target_dir if figures_dir is not None else FIGURES_DIR}")
        print("=" * 62)

    return metadata


if __name__ == "__main__":
    run_training()
