"""UTF-8 CSV report exporter for single and batch property predictions."""

from __future__ import annotations

from datetime import datetime
from typing import Any

import pandas as pd

from src.reporting.data_prep import (
    INTERVAL_COLUMNS,
    REQUIRED_PRICE_COLUMN,
    validate_and_normalize_report_data,
)


def generate_csv_report(
    df: pd.DataFrame,
    model_key: str | None = None,
    metadata: dict[str, Any] | None = None,
    metrics: dict[str, Any] | None = None,
    generated_at: datetime | str | None = None,
) -> bytes:
    """Validate prediction data and export an Excel-compatible UTF-8-SIG CSV as bytes.

    Preserves all original property input columns alongside prediction outputs,
    80%/90% estimated ranges, model metadata, currency, and generation timestamp.
    """
    ctx = validate_and_normalize_report_data(
        df=df,
        model_key=model_key,
        metadata=metadata,
        metrics=metrics,
        generated_at=generated_at,
    )

    ordered_cols = [
        "PropertyID",
        *ctx.input_columns,
        REQUIRED_PRICE_COLUMN,
        *INTERVAL_COLUMNS,
        "Currency",
        "ModelKey",
        "ModelName",
        "GeneratedAtUTC",
    ]
    export_df = ctx.data[ordered_cols].copy()

    # Keep numeric prediction/range values cleanly rounded to 2 decimals
    for col in (REQUIRED_PRICE_COLUMN, *INTERVAL_COLUMNS):
        export_df[col] = export_df[col].astype(float).round(2)

    return export_df.to_csv(index=False).encode("utf-8-sig")
