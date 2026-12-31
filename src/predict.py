"""Artifact loading, input validation, prediction, and exact explainability."""

from __future__ import annotations

import json
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.pipeline import Pipeline

from src.config import (
    ALL_MODEL_FEATURES,
    CATEGORICAL_FEATURES,
    FEATURE_LABELS,
    METADATA_PATH,
    METRICS_PATH,
    MODEL_ARTIFACT_PATHS,
    NUMERIC_FEATURES,
    SELECTED_MODEL_PATH,
)
from src.preprocessing import get_base_feature_from_transformed


def load_metadata() -> dict[str, Any]:
    """Load persisted training metadata JSON."""
    if not METADATA_PATH.exists():
        raise FileNotFoundError(f"Metadata file not found at {METADATA_PATH}. Run src.train first.")
    with open(METADATA_PATH, "r", encoding="utf-8") as f:
        return json.load(f)


def load_metrics() -> dict[str, Any]:
    """Load persisted evaluation metrics JSON."""
    if not METRICS_PATH.exists():
        raise FileNotFoundError(f"Metrics file not found at {METRICS_PATH}. Run src.train first.")
    with open(METRICS_PATH, "r", encoding="utf-8") as f:
        return json.load(f)


def load_model(model_key: str | None = None) -> Pipeline:
    """Load a fitted sklearn Pipeline artifact from disk.

    If ``model_key`` is None, loads the CV-selected best model.
    """
    if model_key is None:
        path = SELECTED_MODEL_PATH
    elif model_key in MODEL_ARTIFACT_PATHS:
        path = MODEL_ARTIFACT_PATHS[model_key]
    else:
        raise ValueError(
            f"Unknown model key '{model_key}'. Choose from {list(MODEL_ARTIFACT_PATHS.keys())}."
        )

    if not path.exists():
        raise FileNotFoundError(f"Model artifact not found at {path}. Run src.train first.")
    return joblib.load(path)


def validate_property_input(
    payload: dict[str, Any],
    metadata: dict[str, Any] | None = None,
) -> tuple[pd.DataFrame, list[str], list[str]]:
    """Validate and normalize a single property input dictionary.

    Returns
    -------
    (df, errors, warnings)
        ``df`` is a single-row DataFrame ordered by ``ALL_MODEL_FEATURES``.
        If ``errors`` is non-empty, prediction should not proceed.
    """
    if metadata is None:
        metadata = load_metadata()

    errors: list[str] = []
    warnings: list[str] = []
    normalized: dict[str, Any] = {}

    missing = [col for col in ALL_MODEL_FEATURES if col not in payload or payload[col] is None]
    if missing:
        errors.append(f"Missing required features: {', '.join(missing)}")

    # Numeric checks
    for col in NUMERIC_FEATURES:
        if col not in payload or payload[col] is None:
            continue
        raw_val = payload[col]
        try:
            val = float(raw_val)
            if not np.isfinite(val):
                raise ValueError("non-finite")
        except (TypeError, ValueError):
            errors.append(f"{FEATURE_LABELS.get(col, col)} must be a valid finite number.")
            continue

        if col in {"OverallQual", "OverallCond"} and not (1 <= val <= 10):
            errors.append(f"{FEATURE_LABELS.get(col, col)} must be between 1 and 10.")
        elif col in {"YearBuilt", "YearRemodAdd"} and not (1800 <= val <= 2026):
            errors.append(f"{FEATURE_LABELS.get(col, col)} must be between 1800 and 2026.")
        elif val < 0:
            errors.append(f"{FEATURE_LABELS.get(col, col)} cannot be negative.")
        elif col == "GrLivArea" and val <= 0:
            errors.append("Living Area Above Grade (GrLivArea) must be greater than 0.")
        elif col == "LotArea" and val <= 0:
            errors.append("Lot Area (LotArea) must be greater than 0.")

        stats = metadata["numeric_stats"].get(col)
        if stats and (val < stats["min"] or val > stats["max"]):
            warnings.append(
                f"{FEATURE_LABELS.get(col, col)} ({val:,.0f}) is outside the training range "
                f"[{stats['min']:,.0f}, {stats['max']:,.0f}]; estimate may extrapolate."
            )

        normalized[col] = val

    # Cross-field check
    if "YearBuilt" in normalized and "YearRemodAdd" in normalized:
        if normalized["YearRemodAdd"] < normalized["YearBuilt"]:
            errors.append("Year Remodeled cannot be earlier than Year Built.")

    # Categorical checks
    for col in CATEGORICAL_FEATURES:
        if col not in payload or payload[col] is None:
            continue
        val = str(payload[col]).strip()
        if not val:
            errors.append(f"{FEATURE_LABELS.get(col, col)} cannot be empty.")
            continue
        valid_options = metadata["categorical_options"].get(col, [])
        if valid_options and val not in valid_options:
            warnings.append(
                f"Unseen category '{val}' for {FEATURE_LABELS.get(col, col)}; "
                "one-hot encoder will treat it as an unknown baseline category."
            )
        normalized[col] = val

    ordered_row = {col: normalized.get(col, np.nan) for col in ALL_MODEL_FEATURES}
    df = pd.DataFrame([ordered_row], columns=ALL_MODEL_FEATURES)
    return df, errors, warnings


def validate_batch_dataframe(
    df: pd.DataFrame,
    metadata: dict[str, Any] | None = None,
) -> tuple[pd.DataFrame, list[str], list[str]]:
    """Validate an uploaded batch CSV dataframe for required columns and values."""
    if metadata is None:
        metadata = load_metadata()

    errors: list[str] = []
    warnings: list[str] = []

    if df.empty:
        return df.copy(), ["Uploaded CSV contains no rows."], warnings

    missing_cols = [c for c in ALL_MODEL_FEATURES if c not in df.columns]
    if missing_cols:
        errors.append(f"Missing required columns: {', '.join(missing_cols)}")
        return df.copy(), errors, warnings

    prepared = df[ALL_MODEL_FEATURES].copy()

    for col in NUMERIC_FEATURES:
        coerced = pd.to_numeric(prepared[col], errors="coerce")
        non_numeric_count = int(prepared[col].notna().sum() - coerced.notna().sum())
        if non_numeric_count > 0:
            warnings.append(
                f"Column '{col}' has {non_numeric_count} non-numeric value(s) "
                "that will be median-imputed."
            )
        missing_count = int(coerced.isna().sum())
        if missing_count > 0:
            warnings.append(
                f"Column '{col}' has {missing_count} missing value(s); "
                "training median will be used."
            )
        neg_count = int((coerced < 0).sum())
        if neg_count > 0:
            errors.append(f"Column '{col}' contains {neg_count} negative value(s).")
        prepared[col] = coerced

    for col in CATEGORICAL_FEATURES:
        missing_count = int(prepared[col].isna().sum())
        if missing_count > 0:
            warnings.append(
                f"Column '{col}' has {missing_count} missing value(s); "
                "training mode will be used."
            )
        mask = prepared[col].notna()
        prepared.loc[mask, col] = prepared.loc[mask, col].astype(str).str.strip()
        valid_options = set(metadata["categorical_options"].get(col, []))
        if valid_options:
            unseen = sorted(set(prepared.loc[mask, col].unique()) - valid_options)
            if unseen:
                warnings.append(
                    f"Column '{col}' contains unseen categories: {', '.join(unseen[:5])} "
                    "(handled safely as unknown baseline)."
                )

    return prepared, errors, warnings


def _is_linear_estimator(estimator: Any) -> bool:
    return hasattr(estimator, "coef_") and hasattr(estimator, "intercept_")


def get_linear_coefficients_table(model_key: str = "linear_regression") -> pd.DataFrame:
    """Return exact fitted coefficients from a linear model pipeline.

    Note: Numeric features are standardized (z-scored) before fitting, so
    numeric coefficients represent USD change per +1 standard deviation.
    Categorical coefficients represent USD difference relative to the omitted
    baseline / zeroed dummy reference.
    """
    pipeline = load_model(model_key)
    estimator = pipeline.named_steps["model"]
    if not _is_linear_estimator(estimator):
        raise ValueError(f"Model '{model_key}' does not expose linear coefficients.")

    preprocessor = pipeline.named_steps["preprocessor"]
    transformed_names = preprocessor.get_feature_names_out()
    coefs = np.asarray(estimator.coef_, dtype=float)

    rows = []
    for name, coef in zip(transformed_names, coefs):
        base = get_base_feature_from_transformed(name)
        is_numeric = name.startswith("num__")
        rows.append(
            {
                "transformed_feature": name,
                "base_feature": base,
                "feature_type": "numeric_standardized" if is_numeric else "categorical_onehot",
                "coefficient_usd": float(coef),
                "abs_coefficient": float(abs(coef)),
            }
        )

    return pd.DataFrame(rows).sort_values("abs_coefficient", ascending=False).reset_index(drop=True)


def get_feature_importance_table(model_key: str = "random_forest") -> pd.DataFrame:
    """Return global feature importances aggregated to original input features.

    For tree-based models (Random Forest), uses impurity-based ``feature_importances_``.
    For linear models, aggregates ``|coef_|`` across each feature's transformed columns
    and clearly labels the metric type.
    """
    pipeline = load_model(model_key)
    preprocessor = pipeline.named_steps["preprocessor"]
    estimator = pipeline.named_steps["model"]
    transformed_names = preprocessor.get_feature_names_out()

    if hasattr(estimator, "feature_importances_"):
        raw_scores = np.asarray(estimator.feature_importances_, dtype=float)
        metric_type = "impurity_importance_sum"
    elif _is_linear_estimator(estimator):
        raw_scores = np.abs(np.asarray(estimator.coef_, dtype=float))
        metric_type = "abs_coefficient_sum"
    else:
        raise ValueError(f"Model '{model_key}' does not support feature importance extraction.")

    grouped: dict[str, float] = {}
    for name, score in zip(transformed_names, raw_scores):
        base = get_base_feature_from_transformed(name)
        grouped[base] = grouped.get(base, 0.0) + float(score)

    total = sum(grouped.values()) or 1.0
    rows = [
        {
            "feature": feat,
            "label": FEATURE_LABELS.get(feat, feat),
            "importance": val,
            "relative_share_pct": (val / total) * 100.0,
            "metric_type": metric_type,
        }
        for feat, val in grouped.items()
    ]
    return pd.DataFrame(rows).sort_values("importance", ascending=False).reset_index(drop=True)


def explain_linear_prediction(
    X_single: pd.DataFrame,
    model_key: str = "linear_regression",
) -> dict[str, Any]:
    """Compute exact additive per-feature contributions for a single property.

    Mathematically reconciles:
        ``intercept + sum(contribution[f] for f in features) == predicted_price``
    """
    pipeline = load_model(model_key)
    estimator = pipeline.named_steps["model"]
    if not _is_linear_estimator(estimator):
        raise ValueError(
            f"Exact additive coefficient explanation is only valid for linear models, "
            f"not '{model_key}'."
        )

    preprocessor = pipeline.named_steps["preprocessor"]
    X_trans = preprocessor.transform(X_single)
    transformed_names = preprocessor.get_feature_names_out()
    coefs = np.asarray(estimator.coef_, dtype=float)
    intercept = float(estimator.intercept_)

    term_values = np.asarray(X_trans[0], dtype=float) * coefs
    grouped_contributions: dict[str, float] = {feat: 0.0 for feat in ALL_MODEL_FEATURES}
    for name, term in zip(transformed_names, term_values):
        base = get_base_feature_from_transformed(name)
        grouped_contributions[base] = grouped_contributions.get(base, 0.0) + float(term)

    predicted_price = float(pipeline.predict(X_single)[0])
    reconciled_sum = intercept + sum(grouped_contributions.values())
    reconciliation_error = float(abs(predicted_price - reconciled_sum))

    items = [
        {
            "feature": feat,
            "label": FEATURE_LABELS.get(feat, feat),
            "input_value": X_single.iloc[0][feat],
            "contribution_usd": float(val),
        }
        for feat, val in grouped_contributions.items()
    ]
    items.sort(key=lambda r: abs(r["contribution_usd"]), reverse=True)

    return {
        "model_key": model_key,
        "explanation_type": "exact_linear_additive_decomposition",
        "intercept_usd": intercept,
        "contributions": items,
        "contribution_sum_usd": float(sum(grouped_contributions.values())),
        "reconciled_prediction_usd": float(reconciled_sum),
        "model_prediction_usd": predicted_price,
        "reconciliation_error_usd": reconciliation_error,
        "baseline_note": (
            "The intercept represents the model's baseline predicted price when all "
            "numeric features are at their training-set mean (standardized to 0) and "
            "all categorical indicator columns are 0. Each feature contribution shows "
            "the exact USD adjustment added to that baseline for this property."
        ),
    }


def predict_single_property(
    payload: dict[str, Any],
    model_key: str | None = None,
    include_explanation: bool = True,
) -> dict[str, Any]:
    """Validate input, predict property price, attach CV-based range and explanation."""
    metadata = load_metadata()
    metrics = load_metrics()
    active_key = model_key or metrics["selected_model_key"]

    X_single, errors, warnings = validate_property_input(payload, metadata=metadata)
    if errors:
        return {
            "ok": False,
            "errors": errors,
            "warnings": warnings,
        }

    pipeline = load_model(active_key)
    raw_prediction = float(pipeline.predict(X_single)[0])
    predicted_price = max(0.0, raw_prediction)

    interval_info = metrics["prediction_intervals"][active_key]
    q80 = interval_info["interval_80"]
    q90 = interval_info["interval_90"]

    range_80 = (
        max(0.0, predicted_price + q80["lower_offset"]),
        max(0.0, predicted_price + q80["upper_offset"]),
    )
    range_90 = (
        max(0.0, predicted_price + q90["lower_offset"]),
        max(0.0, predicted_price + q90["upper_offset"]),
    )

    result: dict[str, Any] = {
        "ok": True,
        "model_key": active_key,
        "model_name": metadata["model_display_names"][active_key],
        "predicted_price_usd": predicted_price,
        "raw_prediction_usd": raw_prediction,
        "estimated_range_80_usd": range_80,
        "estimated_range_90_usd": range_90,
        "interval_note": interval_info["note"],
        "warnings": warnings,
        "errors": [],
        "historical_disclaimer": metadata["historical_disclaimer"],
    }

    if include_explanation:
        if _is_linear_estimator(pipeline.named_steps["model"]):
            result["explanation"] = explain_linear_prediction(X_single, model_key=active_key)
        else:
            # Tree model: do not fabricate additive linear contributions for RF;
            # provide paired Linear Regression exact decomposition clearly labeled.
            result["explanation"] = explain_linear_prediction(
                X_single,
                model_key="linear_regression",
            )
            result["explanation"]["companion_note"] = (
                "The selected model is a tree-based Random Forest, which does not expose "
                "additive linear coefficients. The exact USD breakdown shown here comes "
                "from the paired Linear Regression baseline for directional interpretability."
            )

    return result


def predict_batch_properties(
    df: pd.DataFrame,
    model_key: str | None = None,
) -> dict[str, Any]:
    """Validate and predict prices for a batch CSV dataframe."""
    metadata = load_metadata()
    metrics = load_metrics()
    active_key = model_key or metrics["selected_model_key"]

    prepared, errors, warnings = validate_batch_dataframe(df, metadata=metadata)
    if errors:
        return {
            "ok": False,
            "errors": errors,
            "warnings": warnings,
            "results_df": None,
        }

    pipeline = load_model(active_key)
    preds = np.maximum(0.0, pipeline.predict(prepared))
    q80 = metrics["prediction_intervals"][active_key]["interval_80"]

    out_df = df.copy()
    out_df["PredictedPrice"] = np.round(preds, 2)
    out_df["EstRange80_Low"] = np.round(np.maximum(0.0, preds + q80["lower_offset"]), 2)
    out_df["EstRange80_High"] = np.round(np.maximum(0.0, preds + q80["upper_offset"]), 2)

    return {
        "ok": True,
        "model_key": active_key,
        "model_name": metadata["model_display_names"][active_key],
        "errors": [],
        "warnings": warnings,
        "results_df": out_df,
        "summary": {
            "count": int(len(out_df)),
            "min": float(preds.min()),
            "median": float(np.median(preds)),
            "mean": float(preds.mean()),
            "max": float(preds.max()),
        },
        "historical_disclaimer": metadata["historical_disclaimer"],
    }
