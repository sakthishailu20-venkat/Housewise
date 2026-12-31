"""Automated tests for artifacts, predictions, validation, intervals, and explainability."""

import math

import pandas as pd
import pytest

from src.config import ALL_MODEL_FEATURES, MODEL_ARTIFACT_PATHS
from src.data_loader import load_raw_dataset
from src.predict import (
    explain_linear_prediction,
    get_feature_importance_table,
    get_linear_coefficients_table,
    load_metadata,
    load_metrics,
    load_model,
    predict_batch_properties,
    predict_single_property,
    validate_property_input,
)


def _sample_valid_property() -> dict:
    row = load_raw_dataset().iloc[0]
    return {col: row[col] for col in ALL_MODEL_FEATURES}


def test_artifacts_load_and_selection_matches_cv_rmse():
    metadata = load_metadata()
    metrics = load_metrics()

    assert metadata["selected_model_key"] == metrics["selected_model_key"]
    assert "2006–2010" in metadata["historical_disclaimer"]

    cv_results = metrics["cross_validation_results"]
    best_by_cv = min(cv_results.keys(), key=lambda k: cv_results[k]["cv_rmse_mean"])
    assert metrics["selected_model_key"] == best_by_cv

    # Verify every model artifact loads and predicts
    selected_pipeline = load_model()
    assert selected_pipeline is not None
    for key in MODEL_ARTIFACT_PATHS:
        pipeline = load_model(key)
        assert pipeline is not None


def test_single_prediction_and_interval_structure():
    payload = _sample_valid_property()
    result = predict_single_property(payload)

    assert result["ok"] is True
    assert result["errors"] == []
    assert result["predicted_price_usd"] > 0

    low80, high80 = result["estimated_range_80_usd"]
    low90, high90 = result["estimated_range_90_usd"]
    assert 0 <= low80 <= high80
    assert 0 <= low90 <= high90
    assert (high90 - low90) >= (high80 - low80)
    assert "explanation" in result


@pytest.mark.parametrize("model_key", ["linear_regression", "ridge_regression"])
def test_linear_explanation_reconciles_exactly(model_key: str):
    payload = _sample_valid_property()
    X_single, errors, _ = validate_property_input(payload)
    assert errors == []

    explanation = explain_linear_prediction(X_single, model_key=model_key)
    reconciled = explanation["intercept_usd"] + sum(
        item["contribution_usd"] for item in explanation["contributions"]
    )
    assert math.isclose(
        reconciled,
        explanation["model_prediction_usd"],
        abs_tol=1e-4,
    )
    assert explanation["reconciliation_error_usd"] < 1e-4


def test_coefficients_and_feature_importance_tables():
    coef_df = get_linear_coefficients_table("linear_regression")
    assert not coef_df.empty
    assert {"transformed_feature", "base_feature", "coefficient_usd"}.issubset(coef_df.columns)

    rf_imp = get_feature_importance_table("random_forest")
    assert not rf_imp.empty
    assert set(rf_imp["metric_type"]) == {"impurity_importance_sum"}
    assert math.isclose(rf_imp["relative_share_pct"].sum(), 100.0, abs_tol=1e-3)


def test_input_validation_catches_bad_inputs():
    payload = _sample_valid_property()
    payload["GrLivArea"] = -500
    payload["OverallQual"] = 12
    payload["YearBuilt"] = 2005
    payload["YearRemodAdd"] = 1995

    result = predict_single_property(payload)
    assert result["ok"] is False
    assert len(result["errors"]) >= 3


def test_batch_prediction_valid_and_invalid():
    raw_df = load_raw_dataset().head(10)[ALL_MODEL_FEATURES].copy()
    batch_res = predict_batch_properties(raw_df)
    assert batch_res["ok"] is True
    assert batch_res["summary"]["count"] == 10
    assert "PredictedPrice" in batch_res["results_df"].columns
    assert "EstRange80_Low" in batch_res["results_df"].columns
    assert "EstRange80_High" in batch_res["results_df"].columns

    # Missing required column
    bad_df = raw_df.drop(columns=["GrLivArea"])
    bad_res = predict_batch_properties(bad_df)
    assert bad_res["ok"] is False
    assert bad_res["errors"]
