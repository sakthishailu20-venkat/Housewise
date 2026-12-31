"""Reproducible model training, cross-validation selection, and artifact persistence."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression, RidgeCV
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import KFold, cross_val_predict, cross_validate, train_test_split
from sklearn.pipeline import Pipeline

from src.config import (
    ALL_MODEL_FEATURES,
    ARTIFACTS_DIR,
    CATEGORICAL_FEATURES,
    CV_FOLDS,
    FEATURE_LABELS,
    HISTORICAL_DISCLAIMER,
    METADATA_PATH,
    METRICS_PATH,
    MODEL_ARTIFACT_PATHS,
    NUMERIC_FEATURES,
    RANDOM_STATE,
    SELECTED_MODEL_PATH,
    TARGET_COLUMN,
    TEST_SIZE,
)
from src.data_loader import load_raw_dataset
from src.preprocessing import (
    build_preprocessor,
    clean_dataset,
    extract_features_and_target,
)

MODEL_DISPLAY_NAMES = {
    "linear_regression": "Linear Regression (Baseline)",
    "ridge_regression": "Ridge Regression (Regularized Linear)",
    "random_forest": "Random Forest Regressor",
}


def compute_regression_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    """Compute actual MAE, RMSE, and R^2 on dollar-scale predictions."""
    mae = float(mean_absolute_error(y_true, y_pred))
    rmse = float(np.sqrt(mean_squared_error(y_true, y_pred)))
    r2 = float(r2_score(y_true, y_pred))
    return {"mae": mae, "rmse": rmse, "r2": r2}


def compute_cv_residual_intervals(
    y_train: np.ndarray,
    oof_predictions: np.ndarray,
) -> dict[str, Any]:
    """Compute estimated prediction interval offsets from out-of-fold CV residuals.

    Residuals are defined as ``residual = y_true - y_pred`` on out-of-fold
    training predictions. Final test-set errors are NEVER used here.
    """
    residuals = np.asarray(y_train, dtype=float) - np.asarray(oof_predictions, dtype=float)
    q05, q10, q90, q95 = np.quantile(residuals, [0.05, 0.10, 0.90, 0.95])
    return {
        "method": "empirical_cv_residual_quantiles",
        "source": "out-of-fold training residuals (5-fold CV; test set excluded)",
        "residual_mean": float(np.mean(residuals)),
        "residual_std": float(np.std(residuals, ddof=1)),
        "interval_80": {
            "lower_offset": float(q10),
            "upper_offset": float(q90),
            "nominal_coverage": 0.80,
        },
        "interval_90": {
            "lower_offset": float(q05),
            "upper_offset": float(q95),
            "nominal_coverage": 0.90,
        },
        "note": (
            "Estimated prediction ranges are derived from historical cross-validation "
            "errors and reflect uncertainty around the estimate — not guaranteed property "
            "valuations or formal confidence bounds for individual current-market homes."
        ),
    }


def build_candidate_pipelines() -> dict[str, Pipeline]:
    """Build unfitted pipelines for baseline and comparison models."""
    return {
        "linear_regression": Pipeline(
            steps=[
                ("preprocessor", build_preprocessor()),
                ("model", LinearRegression()),
            ]
        ),
        "ridge_regression": Pipeline(
            steps=[
                ("preprocessor", build_preprocessor()),
                (
                    "model",
                    RidgeCV(alphas=[0.1, 1.0, 5.0, 10.0, 25.0, 50.0, 100.0]),
                ),
            ]
        ),
        "random_forest": Pipeline(
            steps=[
                ("preprocessor", build_preprocessor()),
                (
                    "model",
                    RandomForestRegressor(
                        n_estimators=200,
                        random_state=RANDOM_STATE,
                        n_jobs=-1,
                    ),
                ),
            ]
        ),
    }


def build_training_metadata(
    X_train: pd.DataFrame,
    y_train: pd.Series,
    selected_model_key: str,
) -> dict[str, Any]:
    """Collect schema, category options, and numeric bounds strictly from X_train."""
    numeric_stats: dict[str, dict[str, float]] = {}
    for col in NUMERIC_FEATURES:
        series = pd.to_numeric(X_train[col], errors="coerce").dropna()
        numeric_stats[col] = {
            "min": float(series.min()),
            "p01": float(series.quantile(0.01)),
            "median": float(series.median()),
            "mean": float(series.mean()),
            "p99": float(series.quantile(0.99)),
            "max": float(series.max()),
        }

    categorical_options: dict[str, list[str]] = {}
    categorical_modes: dict[str, str] = {}
    for col in CATEGORICAL_FEATURES:
        values = X_train[col].dropna().astype(str)
        categorical_options[col] = sorted(values.unique().tolist())
        categorical_modes[col] = str(values.mode().iloc[0])

    return {
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "dataset_source": "OpenML house_prices v1 (Ames Housing, 2006–2010)",
        "historical_disclaimer": HISTORICAL_DISCLAIMER,
        "target_column": TARGET_COLUMN,
        "target_train_summary": {
            "min": float(y_train.min()),
            "median": float(y_train.median()),
            "mean": float(y_train.mean()),
            "max": float(y_train.max()),
            "std": float(y_train.std()),
        },
        "random_state": RANDOM_STATE,
        "test_size": TEST_SIZE,
        "cv_folds": CV_FOLDS,
        "numeric_features": NUMERIC_FEATURES,
        "categorical_features": CATEGORICAL_FEATURES,
        "all_features": ALL_MODEL_FEATURES,
        "feature_labels": FEATURE_LABELS,
        "numeric_stats": numeric_stats,
        "categorical_options": categorical_options,
        "categorical_modes": categorical_modes,
        "selected_model_key": selected_model_key,
        "model_display_names": MODEL_DISPLAY_NAMES,
    }


def train_and_evaluate() -> dict[str, Any]:
    """Run the full Phase 2 ML workflow and persist all artifacts."""
    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)

    raw_df = load_raw_dataset()
    cleaned_df = clean_dataset(raw_df)
    X, y = extract_features_and_target(cleaned_df)

    # Single reproducible 80/20 split — test set stays untouched until final evaluation
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
    )

    cv = KFold(n_splits=CV_FOLDS, shuffle=True, random_state=RANDOM_STATE)
    candidates = build_candidate_pipelines()
    scoring = {
        "mae": "neg_mean_absolute_error",
        "rmse": "neg_root_mean_squared_error",
        "r2": "r2",
    }

    cv_results: dict[str, dict[str, Any]] = {}
    interval_calibration: dict[str, dict[str, Any]] = {}

    for key, pipeline in candidates.items():
        scores = cross_validate(
            pipeline,
            X_train,
            y_train,
            cv=cv,
            scoring=scoring,
            n_jobs=-1,
        )
        oof_preds = cross_val_predict(
            pipeline,
            X_train,
            y_train,
            cv=cv,
            n_jobs=-1,
        )
        oof_metrics = compute_regression_metrics(y_train.to_numpy(), oof_preds)

        cv_results[key] = {
            "display_name": MODEL_DISPLAY_NAMES[key],
            "cv_mae_mean": float(-np.mean(scores["test_mae"])),
            "cv_mae_std": float(np.std(scores["test_mae"])),
            "cv_rmse_mean": float(-np.mean(scores["test_rmse"])),
            "cv_rmse_std": float(np.std(scores["test_rmse"])),
            "cv_r2_mean": float(np.mean(scores["test_r2"])),
            "cv_r2_std": float(np.std(scores["test_r2"])),
            "oof_metrics": oof_metrics,
        }
        interval_calibration[key] = compute_cv_residual_intervals(
            y_train.to_numpy(),
            oof_preds,
        )

    # Select model EXCLUSIVELY using training cross-validation mean RMSE
    selected_model_key = min(
        cv_results.keys(),
        key=lambda k: cv_results[k]["cv_rmse_mean"],
    )

    # Fit all candidate pipelines on full training data and persist
    fitted_models: dict[str, Pipeline] = {}
    for key, pipeline in candidates.items():
        pipeline.fit(X_train, y_train)
        fitted_models[key] = pipeline
        joblib.dump(pipeline, MODEL_ARTIFACT_PATHS[key])

    # Save selected model separately for convenient default loading
    joblib.dump(fitted_models[selected_model_key], SELECTED_MODEL_PATH)

    # Record RidgeCV chosen alpha for transparency
    ridge_alpha = float(fitted_models["ridge_regression"].named_steps["model"].alpha_)

    # Final evaluation on the untouched test set (NOT used for selection!)
    y_test_arr = y_test.to_numpy(dtype=float)
    final_test_metrics: dict[str, dict[str, Any]] = {}
    diagnostics: dict[str, dict[str, list[float]]] = {}

    for key, fitted_pipeline in fitted_models.items():
        y_pred_test = fitted_pipeline.predict(X_test)
        test_metrics = compute_regression_metrics(y_test_arr, y_pred_test)
        final_test_metrics[key] = {
            "display_name": MODEL_DISPLAY_NAMES[key],
            "role": (
                "selected_model"
                if key == selected_model_key
                else ("mandatory_baseline" if key == "linear_regression" else "comparison_reference")
            ),
            **test_metrics,
        }
        diagnostics[key] = {
            "y_test_actual": [float(v) for v in y_test_arr],
            "y_test_predicted": [float(v) for v in y_pred_test],
            "residuals": [float(a - p) for a, p in zip(y_test_arr, y_pred_test)],
        }

    metadata = build_training_metadata(X_train, y_train, selected_model_key)
    metadata["ridge_selected_alpha"] = ridge_alpha

    metrics_payload = {
        "created_at_utc": metadata["created_at_utc"],
        "split_info": {
            "total_rows_after_cleaning": int(len(cleaned_df)),
            "train_rows": int(len(X_train)),
            "test_rows": int(len(X_test)),
            "test_size": TEST_SIZE,
            "cv_folds": CV_FOLDS,
            "random_state": RANDOM_STATE,
        },
        "selection_criterion": "lowest mean 5-fold cross-validation RMSE on training data",
        "selected_model_key": selected_model_key,
        "selected_model_name": MODEL_DISPLAY_NAMES[selected_model_key],
        "ridge_selected_alpha": ridge_alpha,
        "cross_validation_results": cv_results,
        "prediction_intervals": interval_calibration,
        "final_test_metrics": final_test_metrics,
        "diagnostics": diagnostics,
    }

    with open(METADATA_PATH, "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2)

    with open(METRICS_PATH, "w", encoding="utf-8") as f:
        json.dump(metrics_payload, f, indent=2)

    return metrics_payload


if __name__ == "__main__":
    results = train_and_evaluate()
    summary = {
        "split_info": results["split_info"],
        "selected_model_key": results["selected_model_key"],
        "selection_criterion": results["selection_criterion"],
        "ridge_selected_alpha": results["ridge_selected_alpha"],
        "cross_validation_results": results["cross_validation_results"],
        "selected_model_intervals": results["prediction_intervals"][results["selected_model_key"]],
        "final_test_metrics": results["final_test_metrics"],
    }
    print(json.dumps(summary, indent=2))
