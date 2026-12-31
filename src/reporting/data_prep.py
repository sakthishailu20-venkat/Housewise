"""Report data preparation, validation, and real summary statistics."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any

import numpy as np
import pandas as pd

from src.config import ALL_MODEL_FEATURES, FEATURE_LABELS, HISTORICAL_DISCLAIMER
from src.predict import load_metadata, load_metrics

CURRENCY_CODE = "USD"
REQUIRED_PRICE_COLUMN = "PredictedPrice"
INTERVAL_COLUMNS = (
    "EstRange80_Low",
    "EstRange80_High",
    "EstRange90_Low",
    "EstRange90_High",
)


class ReportValidationError(ValueError):
    """Raised when report input data, predictions, or metadata are invalid."""


@dataclass
class ReportContext:
    """Validated, normalized data bundle shared across CSV, Excel, and PDF exporters."""

    report_title: str
    generated_at_utc: str
    model_key: str
    model_name: str
    currency: str
    historical_disclaimer: str
    data: pd.DataFrame
    input_columns: list[str]
    summary_stats: dict[str, Any]
    insights: list[str]
    metadata: dict[str, Any]
    metrics: dict[str, Any]
    explanation: dict[str, Any] | None = None
    feature_importance: list[dict[str, Any]] = field(default_factory=list)


def _format_utc_timestamp(ts: datetime | str | None = None) -> str:
    if ts is None:
        return datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
    if isinstance(ts, datetime):
        if ts.tzinfo is None:
            ts = ts.replace(tzinfo=timezone.utc)
        return ts.astimezone(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
    text = str(ts).strip()
    if not text:
        return datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC")
    return text


def _load_and_validate_model_info(
    metadata: dict[str, Any] | None = None,
    metrics: dict[str, Any] | None = None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    try:
        meta = metadata if metadata is not None else load_metadata()
        met = metrics if metrics is not None else load_metrics()
    except FileNotFoundError as exc:
        raise ReportValidationError(f"Model metadata or metrics unavailable: {exc}") from exc

    if not isinstance(meta, dict) or not meta:
        raise ReportValidationError("Model metadata must be a non-empty dictionary.")
    if not isinstance(met, dict) or not met:
        raise ReportValidationError("Model metrics must be a non-empty dictionary.")

    required_met_keys = ("selected_model_key", "cross_validation_results", "final_test_metrics")
    missing_met = [k for k in required_met_keys if k not in met]
    if missing_met:
        raise ReportValidationError(
            f"Model metrics missing required keys: {', '.join(missing_met)}"
        )

    return meta, met


def _apply_interval_columns_from_metrics(
    df: pd.DataFrame,
    model_key: str,
    metrics: dict[str, Any],
) -> pd.DataFrame:
    """Populate missing 80%/90% CV-residual interval columns strictly from metrics."""
    out = df.copy()
    intervals_map = metrics.get("prediction_intervals", {})
    if model_key not in intervals_map:
        return out

    info = intervals_map[model_key]
    preds = pd.to_numeric(out[REQUIRED_PRICE_COLUMN], errors="coerce")

    if "EstRange80_Low" not in out.columns or "EstRange80_High" not in out.columns:
        q80 = info["interval_80"]
        out["EstRange80_Low"] = np.round(np.maximum(0.0, preds + float(q80["lower_offset"])), 2)
        out["EstRange80_High"] = np.round(np.maximum(0.0, preds + float(q80["upper_offset"])), 2)

    if "EstRange90_Low" not in out.columns or "EstRange90_High" not in out.columns:
        q90 = info["interval_90"]
        out["EstRange90_Low"] = np.round(np.maximum(0.0, preds + float(q90["lower_offset"])), 2)
        out["EstRange90_High"] = np.round(np.maximum(0.0, preds + float(q90["upper_offset"])), 2)

    return out


def build_report_dataframe_from_single(
    property_input: dict[str, Any],
    prediction_result: dict[str, Any],
    property_id: str = "PROP-001",
    timestamp_utc: datetime | str | None = None,
) -> pd.DataFrame:
    """Convert a single-property input dict + Phase 2 prediction dict to a report DataFrame."""
    if not isinstance(property_input, dict) or not property_input:
        raise ReportValidationError("Property input must be a non-empty dictionary.")
    if not isinstance(prediction_result, dict) or not prediction_result.get("ok"):
        errors = prediction_result.get("errors", []) if isinstance(prediction_result, dict) else []
        detail = "; ".join(errors) if errors else "prediction result is invalid or failed."
        raise ReportValidationError(f"Cannot build report from failed prediction: {detail}")

    row: dict[str, Any] = {"PropertyID": str(property_id).strip() or "PROP-001"}
    for key, val in property_input.items():
        row[key] = val

    low80, high80 = prediction_result["estimated_range_80_usd"]
    low90, high90 = prediction_result["estimated_range_90_usd"]

    row["PredictedPrice"] = round(float(prediction_result["predicted_price_usd"]), 2)
    row["EstRange80_Low"] = round(float(low80), 2)
    row["EstRange80_High"] = round(float(high80), 2)
    row["EstRange90_Low"] = round(float(low90), 2)
    row["EstRange90_High"] = round(float(high90), 2)
    row["ModelKey"] = str(prediction_result.get("model_key", ""))
    row["ModelName"] = str(prediction_result.get("model_name", ""))
    row["GeneratedAtUTC"] = _format_utc_timestamp(timestamp_utc)
    row["Currency"] = CURRENCY_CODE

    return pd.DataFrame([row])


def build_report_dataframe_from_batch(
    batch_result: dict[str, Any],
    metrics: dict[str, Any] | None = None,
    timestamp_utc: datetime | str | None = None,
) -> pd.DataFrame:
    """Convert a Phase 2 ``predict_batch_properties()`` result dict to a report DataFrame."""
    if not isinstance(batch_result, dict) or not batch_result.get("ok"):
        errors = batch_result.get("errors", []) if isinstance(batch_result, dict) else []
        detail = "; ".join(errors) if errors else "batch prediction result is invalid or failed."
        raise ReportValidationError(f"Cannot build report from failed batch result: {detail}")

    results_df = batch_result.get("results_df")
    if not isinstance(results_df, pd.DataFrame) or results_df.empty:
        raise ReportValidationError("Batch prediction result contains an empty DataFrame.")

    _, met = _load_and_validate_model_info(metrics=metrics)
    model_key = str(batch_result.get("model_key") or met["selected_model_key"])
    out = _apply_interval_columns_from_metrics(results_df, model_key=model_key, metrics=met)

    if "PropertyID" not in out.columns:
        out.insert(0, "PropertyID", [f"PROP-{i + 1:03d}" for i in range(len(out))])

    out["ModelKey"] = model_key
    out["ModelName"] = str(batch_result.get("model_name", model_key))
    out["GeneratedAtUTC"] = _format_utc_timestamp(timestamp_utc)
    out["Currency"] = CURRENCY_CODE
    return out.reset_index(drop=True)


def _describe_property_brief(row: pd.Series) -> str:
    """Build a concise factual property description from available columns."""
    parts: list[str] = []
    if "Neighborhood" in row.index and pd.notna(row["Neighborhood"]):
        parts.append(str(row["Neighborhood"]))
    if "GrLivArea" in row.index and pd.notna(row["GrLivArea"]):
        parts.append(f"{float(row['GrLivArea']):,.0f} sq ft")
    if "BedroomAbvGr" in row.index and pd.notna(row["BedroomAbvGr"]):
        parts.append(f"{int(round(float(row['BedroomAbvGr'])))} bd")
    if "FullBath" in row.index and pd.notna(row["FullBath"]):
        parts.append(f"{int(round(float(row['FullBath'])))} ba")
    if "OverallQual" in row.index and pd.notna(row["OverallQual"]):
        parts.append(f"Qual {int(round(float(row['OverallQual'])))}/10")
    return " · ".join(parts) if parts else "Details unavailable"


def compute_summary_stats_and_insights(
    df: pd.DataFrame,
) -> tuple[dict[str, Any], list[str]]:
    """Compute exact summary statistics and factual insights from report predictions."""
    prices = df[REQUIRED_PRICE_COLUMN].astype(float)
    count = int(len(df))
    mean_price = float(prices.mean())
    median_price = float(prices.median())
    min_price = float(prices.min())
    max_price = float(prices.max())
    spread = float(max_price - min_price)
    std_price = float(prices.std(ddof=1)) if count > 1 else 0.0

    max_idx = prices.idxmax()
    min_idx = prices.idxmin()
    highest_row = df.loc[max_idx]
    lowest_row = df.loc[min_idx]

    avg_w80 = float((df["EstRange80_High"] - df["EstRange80_Low"]).mean())
    avg_w90 = float((df["EstRange90_High"] - df["EstRange90_Low"]).mean())

    stats: dict[str, Any] = {
        "count": count,
        "mean_price": mean_price,
        "median_price": median_price,
        "min_price": min_price,
        "max_price": max_price,
        "price_spread": spread,
        "std_price": std_price,
        "avg_range_80_width": avg_w80,
        "avg_range_90_width": avg_w90,
        "highest_property": {
            "property_id": str(highest_row["PropertyID"]),
            "predicted_price": float(highest_row[REQUIRED_PRICE_COLUMN]),
            "summary": _describe_property_brief(highest_row),
        },
        "lowest_property": {
            "property_id": str(lowest_row["PropertyID"]),
            "predicted_price": float(lowest_row[REQUIRED_PRICE_COLUMN]),
            "summary": _describe_property_brief(lowest_row),
        },
    }

    insights: list[str] = []
    if count == 1:
        insights.append(
            f"Single property estimate ({highest_row['PropertyID']}): "
            f"${mean_price:,.2f} USD with an 80% historical error range of "
            f"${float(highest_row['EstRange80_Low']):,.2f}–"
            f"${float(highest_row['EstRange80_High']):,.2f}."
        )
    else:
        insights.append(
            f"Analyzed {count} properties with a mean predicted value of "
            f"${mean_price:,.2f} and median of ${median_price:,.2f} USD."
        )
        insights.append(
            f"Highest estimate: {stats['highest_property']['property_id']} at "
            f"${max_price:,.2f} ({stats['highest_property']['summary']})."
        )
        insights.append(
            f"Lowest estimate: {stats['lowest_property']['property_id']} at "
            f"${min_price:,.2f} ({stats['lowest_property']['summary']})."
        )
        insights.append(
            f"Valuation spread across submitted properties is ${spread:,.2f} USD "
            f"(std dev: ${std_price:,.2f})."
        )
        if "Neighborhood" in df.columns and df["Neighborhood"].nunique(dropna=True) > 1:
            top_nb = df.groupby("Neighborhood")[REQUIRED_PRICE_COLUMN].mean().sort_values(ascending=False)
            insights.append(
                f"Highest average predicted neighborhood in this batch: "
                f"{top_nb.index[0]} (${float(top_nb.iloc[0]):,.2f})."
            )

    insights.append(
        f"Average estimated uncertainty band width: ${avg_w80:,.2f} (80% interval) "
        f"and ${avg_w90:,.2f} (90% interval), calibrated from 5-fold CV training residuals."
    )

    return stats, insights


def validate_and_normalize_report_data(
    df: pd.DataFrame,
    report_title: str = "HouseWise Property Valuation Report",
    model_key: str | None = None,
    metadata: dict[str, Any] | None = None,
    metrics: dict[str, Any] | None = None,
    generated_at: datetime | str | None = None,
    explanation: dict[str, Any] | None = None,
    feature_importance: list[dict[str, Any]] | None = None,
) -> ReportContext:
    """Validate prediction DataFrame + metadata and return a normalized ``ReportContext``."""
    if not isinstance(df, pd.DataFrame):
        raise ReportValidationError("Report data must be a pandas DataFrame.")
    if df.empty:
        raise ReportValidationError("Cannot generate a report from an empty dataset.")

    meta, met = _load_and_validate_model_info(metadata=metadata, metrics=metrics)

    work = df.copy().reset_index(drop=True)

    # Determine active model key
    inferred_key = None
    if "ModelKey" in work.columns and work["ModelKey"].dropna().astype(str).str.strip().any():
        inferred_key = str(work["ModelKey"].dropna().iloc[0]).strip()
    active_model_key = str(model_key or inferred_key or met["selected_model_key"])

    display_names = meta.get("model_display_names", {})
    model_name = str(display_names.get(active_model_key, active_model_key))

    # Validate PredictedPrice
    if REQUIRED_PRICE_COLUMN not in work.columns:
        raise ReportValidationError(f"Missing required column: '{REQUIRED_PRICE_COLUMN}'.")

    pred_series = pd.to_numeric(work[REQUIRED_PRICE_COLUMN], errors="coerce")
    if pred_series.isna().any() or not np.isfinite(pred_series).all():
        raise ReportValidationError("Column 'PredictedPrice' contains missing, non-numeric, or infinite values.")
    if (pred_series < 0).any():
        raise ReportValidationError("Column 'PredictedPrice' contains negative values.")
    work[REQUIRED_PRICE_COLUMN] = pred_series.astype(float)

    # Auto-populate missing CV-residual intervals only if not provided at all
    work = _apply_interval_columns_from_metrics(work, model_key=active_model_key, metrics=met)

    # Validate all 4 interval columns
    missing_intervals = [c for c in INTERVAL_COLUMNS if c not in work.columns]
    if missing_intervals:
        raise ReportValidationError(
            f"Missing required prediction interval columns: {', '.join(missing_intervals)}"
        )

    for col in INTERVAL_COLUMNS:
        series = pd.to_numeric(work[col], errors="coerce")
        if series.isna().any() or not np.isfinite(series).all():
            raise ReportValidationError(
                f"Interval column '{col}' contains missing, non-numeric, or infinite values."
            )
        if (series < 0).any():
            raise ReportValidationError(f"Interval column '{col}' contains negative values.")
        work[col] = series.astype(float)

    tol = 0.05  # tolerance for 2-decimal rounding
    if (work["EstRange80_Low"] > work["EstRange80_High"] + tol).any():
        raise ReportValidationError("Invalid 80% interval: lower bound exceeds upper bound.")
    if (work["EstRange90_Low"] > work["EstRange90_High"] + tol).any():
        raise ReportValidationError("Invalid 90% interval: lower bound exceeds upper bound.")
    if (work["PredictedPrice"] < work["EstRange80_Low"] - tol).any() or (
        work["PredictedPrice"] > work["EstRange80_High"] + tol
    ).any():
        raise ReportValidationError("Invalid 80% interval: PredictedPrice falls outside bounds.")
    if (work["PredictedPrice"] < work["EstRange90_Low"] - tol).any() or (
        work["PredictedPrice"] > work["EstRange90_High"] + tol
    ).any():
        raise ReportValidationError("Invalid 90% interval: PredictedPrice falls outside bounds.")

    # Assign PropertyID if missing
    if "PropertyID" not in work.columns:
        work.insert(0, "PropertyID", [f"PROP-{i + 1:03d}" for i in range(len(work))])
    else:
        work["PropertyID"] = work["PropertyID"].fillna("").astype(str).str.strip()
        empty_mask = work["PropertyID"] == ""
        if empty_mask.any():
            work.loc[empty_mask, "PropertyID"] = [
                f"PROP-{idx + 1:03d}" for idx in work.index[empty_mask]
            ]

    ts_str = _format_utc_timestamp(generated_at)
    work["ModelKey"] = active_model_key
    work["ModelName"] = model_name
    if "GeneratedAtUTC" not in work.columns:
        work["GeneratedAtUTC"] = ts_str
    work["Currency"] = CURRENCY_CODE

    reserved_cols = {
        "PropertyID",
        REQUIRED_PRICE_COLUMN,
        *INTERVAL_COLUMNS,
        "ModelKey",
        "ModelName",
        "GeneratedAtUTC",
        "Currency",
    }
    input_columns = [c for c in work.columns if c not in reserved_cols]
    # Order known Ames features first, preserving any extra user columns right after
    ordered_known = [c for c in ALL_MODEL_FEATURES if c in input_columns]
    extra_cols = [c for c in input_columns if c not in ordered_known]
    input_columns = ordered_known + extra_cols

    summary_stats, insights = compute_summary_stats_and_insights(work)
    disclaimer = str(meta.get("historical_disclaimer") or HISTORICAL_DISCLAIMER)

    return ReportContext(
        report_title=str(report_title).strip() or "HouseWise Property Valuation Report",
        generated_at_utc=ts_str,
        model_key=active_model_key,
        model_name=model_name,
        currency=CURRENCY_CODE,
        historical_disclaimer=disclaimer,
        data=work,
        input_columns=input_columns,
        summary_stats=summary_stats,
        insights=insights,
        metadata=meta,
        metrics=met,
        explanation=explanation,
        feature_importance=feature_importance or [],
    )


def get_display_label(column_name: str) -> str:
    """Return a clean human-readable column label for Excel and PDF tables."""
    custom = {
        "PropertyID": "Property ID",
        "PredictedPrice": "Predicted Price (USD)",
        "EstRange80_Low": "80% Range Low (USD)",
        "EstRange80_High": "80% Range High (USD)",
        "EstRange90_Low": "90% Range Low (USD)",
        "EstRange90_High": "90% Range High (USD)",
        "ModelKey": "Model Key",
        "ModelName": "Model Name",
        "GeneratedAtUTC": "Generated At (UTC)",
        "Currency": "Currency",
    }
    if column_name in custom:
        return custom[column_name]
    return FEATURE_LABELS.get(column_name, column_name)
