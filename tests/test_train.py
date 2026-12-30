"""Tests for model building, evaluation, selection and the training routine."""

from __future__ import annotations

import json

import joblib
import numpy as np
import pandas as pd
import pytest
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score
from sklearn.tree import DecisionTreeClassifier

from src.config import (
    BEST_MODEL_PATH,
    COMPARISON_PATH,
    DECISION_THRESHOLD,
    METADATA_PATH,
    METRIC_COLUMNS,
    MODEL_SLUGS,
    PREPROCESSOR_PATH,
)
from src.preprocessing import split_features_target
from src.train import (
    build_comparison_frame,
    build_models,
    evaluate_predictions,
    fit_and_evaluate_models,
    get_feature_importance,
    select_best_model,
    split_data,
)


def test_build_models_returns_three_required_models():
    models = build_models()
    assert list(models.keys()) == ["Logistic Regression", "Decision Tree", "Random Forest"]
    assert isinstance(models["Logistic Regression"], LogisticRegression)
    assert isinstance(models["Decision Tree"], DecisionTreeClassifier)
    assert isinstance(models["Random Forest"], RandomForestClassifier)


def test_split_data_is_stratified_80_20(clean_df):
    X, y = split_features_target(clean_df)
    X_train, X_test, y_train, y_test = split_data(X, y)

    assert len(X_train) == 5634
    assert len(X_test) == 1409
    assert len(X_train) + len(X_test) == 7043
    assert len(set(X_train.index) & set(X_test.index)) == 0

    overall_rate = y.mean()
    assert y_train.mean() == pytest.approx(overall_rate, abs=0.002)
    assert y_test.mean() == pytest.approx(overall_rate, abs=0.005)


def test_evaluate_predictions_perfect_classifier():
    y_true = [0, 0, 1, 1]
    y_pred = [0, 0, 1, 1]
    y_proba = [0.1, 0.2, 0.8, 0.9]

    evaluation = evaluate_predictions(y_true, y_pred, y_proba)

    assert evaluation["metrics"] == {
        "Accuracy": 1.0,
        "Precision": 1.0,
        "Recall": 1.0,
        "F1-Score": 1.0,
        "ROC-AUC": 1.0,
    }
    assert evaluation["confusion_matrix"] == [[2, 0], [0, 2]]

    report = evaluation["classification_report"]
    assert report["Churned"]["recall"] == 1.0
    assert report["Stayed"]["support"] == 2
    assert set(evaluation["roc_curve"]) == {"fpr", "tpr"}
    assert evaluation["roc_curve"]["tpr"][0] == 0.0
    assert evaluation["roc_curve"]["tpr"][-1] == 1.0


def test_evaluate_predictions_known_errors():
    # One false positive and one false negative out of four customers.
    y_true = [0, 0, 1, 1]
    y_pred = [0, 1, 0, 1]
    y_proba = [0.1, 0.6, 0.4, 0.9]

    evaluation = evaluate_predictions(y_true, y_pred, y_proba)
    metrics = evaluation["metrics"]

    assert evaluation["confusion_matrix"] == [[1, 1], [1, 1]]
    assert metrics["Accuracy"] == pytest.approx(0.5)
    assert metrics["Precision"] == pytest.approx(0.5)
    assert metrics["Recall"] == pytest.approx(0.5)
    assert metrics["F1-Score"] == pytest.approx(0.5)
    assert 0.5 < metrics["ROC-AUC"] < 1.0


def _fake_result(f1, recall, roc_auc=0.80, accuracy=0.80):
    return {
        "metrics": {
            "Accuracy": accuracy,
            "Precision": 0.6,
            "Recall": recall,
            "F1-Score": f1,
            "ROC-AUC": roc_auc,
        }
    }


def test_select_best_model_uses_f1_then_recall():
    results = {
        "Model A": _fake_result(0.60, 0.50, 0.90),
        "Model B": _fake_result(0.50, 0.80, 0.85),
        "Model C": _fake_result(0.60, 0.65, 0.80),
    }
    # Model C ties Model A on F1 but has higher recall -> C wins.
    assert select_best_model(results) == "Model C"


def test_select_best_model_uses_roc_auc_then_accuracy_as_later_tie_breakers():
    results = {
        "Model A": _fake_result(0.60, 0.60, 0.80, 0.85),
        "Model B": _fake_result(0.60, 0.60, 0.84, 0.80),
    }
    assert select_best_model(results) == "Model B"

    results["Model B"] = _fake_result(0.60, 0.60, 0.84, 0.75)
    results["Model A"] = _fake_result(0.60, 0.60, 0.84, 0.82)
    assert select_best_model(results) == "Model A"


def test_fit_and_evaluate_models_and_feature_importance(clean_df):
    X, y = split_features_target(clean_df)
    X_train, X_test, y_train, y_test = split_data(X, y)

    results = fit_and_evaluate_models(X_train, y_train, X_test, y_test)

    assert list(results.keys()) == ["Logistic Regression", "Decision Tree", "Random Forest"]
    for name, result in results.items():
        metrics = result["metrics"]
        assert set(metrics.keys()) == set(METRIC_COLUMNS)
        for metric_name, value in metrics.items():
            assert 0.0 <= value <= 1.0, f"{name} {metric_name} out of range"
        assert np.asarray(result["confusion_matrix"]).shape == (2, 2)
        assert int(np.asarray(result["confusion_matrix"]).sum()) == len(y_test)

        importance = result["feature_importance"]
        assert len(importance) > 0
        assert sum(importance.values()) == pytest.approx(1.0, abs=1e-6)
        assert all(0.0 <= weight <= 1.0 for weight in importance.values())

        # Metrics, confusion matrix and train accuracy follow the documented
        # rule: churn when probability >= 0.50 (even at an exact 0.50 tie).
        pipeline = result["pipeline"]
        test_proba = pipeline.predict_proba(X_test)[:, 1]
        test_pred = (test_proba >= DECISION_THRESHOLD).astype(int)
        expected_eval = evaluate_predictions(y_test, test_pred, test_proba)
        assert result["confusion_matrix"] == expected_eval["confusion_matrix"]
        for metric_name in METRIC_COLUMNS:
            assert metrics[metric_name] == pytest.approx(
                expected_eval["metrics"][metric_name], abs=1e-12
            )
        train_proba = pipeline.predict_proba(X_train)[:, 1]
        train_pred = (train_proba >= DECISION_THRESHOLD).astype(int)
        assert result["train_accuracy"] == pytest.approx(
            accuracy_score(y_train, train_pred), abs=1e-12
        )

        # Pipeline includes its own fitted preprocessor
        assert "preprocessor" in pipeline.named_steps
        assert "model" in pipeline.named_steps
        assert get_feature_importance(pipeline) == importance

    comparison = build_comparison_frame(results)
    assert list(comparison.columns) == METRIC_COLUMNS
    assert list(comparison.index) == list(results.keys())


def test_run_training_saves_all_artifacts(trained_dir):
    models_dir = trained_dir["models_dir"]
    metadata = trained_dir["metadata"]

    for filename in [
        "best_model.joblib",
        "preprocessing.joblib",
        "model_metadata.json",
        "model_comparison.csv",
        *(f"{slug}.joblib" for slug in MODEL_SLUGS.values()),
    ]:
        path = models_dir / filename
        assert path.exists(), f"Missing artifact: {filename}"
        assert path.stat().st_size > 0

    # Metadata structure
    assert metadata["best_model"] in metadata["models"]
    assert set(metadata["models"]) == set(MODEL_SLUGS)
    for name, model_info in metadata["models"].items():
        assert set(model_info["metrics"]) == set(METRIC_COLUMNS)
        for value in model_info["metrics"].values():
            assert 0.0 <= value <= 1.0
        assert np.asarray(model_info["confusion_matrix"]).shape == (2, 2)
        assert model_info["classification_report"]["Churned"]["recall"] == pytest.approx(
            model_info["metrics"]["Recall"], abs=1e-3
        )

    # Best model matches the documented selection rule
    assert metadata["best_model"] == select_best_model(metadata["models"])
    training = metadata["training"]
    assert training["train_rows"] + training["test_rows"] == trained_dir["rows"]
    assert training["test_rows"] == trained_dir["test_rows"]
    assert training["stratified"] is True

    # Reload saved artefacts and check they work
    best_model = joblib.load(models_dir / "best_model.joblib")
    preprocessor = joblib.load(models_dir / "preprocessing.joblib")
    assert hasattr(best_model, "predict_proba")
    assert hasattr(preprocessor, "transform")
    assert hasattr(preprocessor, "transformers_")

    metadata_from_disk = json.loads((models_dir / "model_metadata.json").read_text(encoding="utf-8"))
    assert metadata_from_disk["best_model"] == metadata["best_model"]
    assert set(metadata_from_disk["input_schema"]["numeric"]) == {
        "Tenure Months",
        "Monthly Charges",
        "Total Charges",
    }

    comparison = pd.read_csv(models_dir / "model_comparison.csv", index_col=0)
    assert list(comparison.columns) == METRIC_COLUMNS
    for name in MODEL_SLUGS:
        for metric in METRIC_COLUMNS:
            assert comparison.loc[name, metric] == pytest.approx(
                metadata["models"][name]["metrics"][metric], abs=1e-4
            )


@pytest.mark.skipif(
    not (BEST_MODEL_PATH.exists() and PREPROCESSOR_PATH.exists() and COMPARISON_PATH.exists()),
    reason="Production artefacts have not been trained yet (run python -m src.train).",
)
def test_production_artifacts_are_consistent():
    metadata = json.loads(METADATA_PATH.read_text(encoding="utf-8"))

    assert metadata["dataset"]["records"] == 7043
    assert metadata["dataset"]["churners"] == 1869
    assert metadata["training"]["train_rows"] == 5634
    assert metadata["training"]["test_rows"] == 1409
    assert metadata["best_model"] in metadata["models"]
    assert metadata["best_model"] == select_best_model(metadata["models"])

    comparison = pd.read_csv(COMPARISON_PATH, index_col=0)
    assert list(comparison.columns) == METRIC_COLUMNS
    assert set(comparison.index) == set(MODEL_SLUGS)

    best_model = joblib.load(BEST_MODEL_PATH)
    assert hasattr(best_model, "predict_proba")
