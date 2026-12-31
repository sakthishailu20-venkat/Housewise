"""Dataset loading and basic verification for HouseWise."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd
from sklearn.datasets import fetch_openml

from src.config import (
    DATASET_NAME,
    DATASET_VERSION,
    ID_COLUMN,
    RAW_DATA_DIR,
    RAW_DATA_PATH,
    TARGET_COLUMN,
)


def fetch_and_cache_dataset(
    output_path: Path = RAW_DATA_PATH,
    force_refresh: bool = False,
) -> pd.DataFrame:
    """Fetch the Ames Housing dataset from OpenML and cache it locally as CSV.

    Parameters
    ----------
    output_path:
        Destination CSV file path.
    force_refresh:
        If True, re-download from OpenML even if the local cache exists.

    Returns
    -------
    pd.DataFrame
        Full raw dataset including the target column ``SalePrice``.
    """
    if output_path.exists() and not force_refresh:
        return pd.read_csv(output_path)

    RAW_DATA_DIR.mkdir(parents=True, exist_ok=True)
    bunch = fetch_openml(
        name=DATASET_NAME,
        version=DATASET_VERSION,
        as_frame=True,
        parser="auto",
    )
    df = bunch.frame.copy()
    if TARGET_COLUMN not in df.columns and bunch.target is not None:
        df[TARGET_COLUMN] = bunch.target

    df.to_csv(output_path, index=False)
    return df


def load_raw_dataset(path: Path = RAW_DATA_PATH) -> pd.DataFrame:
    """Load the cached raw dataset, fetching it if it does not yet exist."""
    if not path.exists():
        return fetch_and_cache_dataset(output_path=path)
    return pd.read_csv(path)


def inspect_dataset(df: pd.DataFrame) -> dict[str, Any]:
    """Compute real summary diagnostics for the raw dataset."""
    missing_counts = df.isna().sum()
    missing_nonzero = (
        missing_counts[missing_counts > 0]
        .sort_values(ascending=False)
        .to_dict()
    )

    feature_cols = [c for c in df.columns if c not in {TARGET_COLUMN, ID_COLUMN}]
    numeric_cols = df[feature_cols].select_dtypes(include="number").columns.tolist()
    categorical_cols = [c for c in feature_cols if c not in numeric_cols]

    dup_full = int(df.duplicated().sum())
    dup_no_id = (
        int(df.drop(columns=[ID_COLUMN]).duplicated().sum())
        if ID_COLUMN in df.columns
        else dup_full
    )

    target_series = df[TARGET_COLUMN] if TARGET_COLUMN in df.columns else None
    target_stats = (
        {
            "count": int(target_series.count()),
            "missing": int(target_series.isna().sum()),
            "min": float(target_series.min()),
            "median": float(target_series.median()),
            "mean": float(target_series.mean()),
            "max": float(target_series.max()),
            "std": float(target_series.std()),
        }
        if target_series is not None
        else {}
    )

    return {
        "rows": int(df.shape[0]),
        "columns": int(df.shape[1]),
        "has_id_column": ID_COLUMN in df.columns,
        "target_column": TARGET_COLUMN if TARGET_COLUMN in df.columns else None,
        "target_stats": target_stats,
        "feature_count": len(feature_cols),
        "numeric_features": numeric_cols,
        "categorical_features": categorical_cols,
        "missing_by_column": {k: int(v) for k, v in missing_nonzero.items()},
        "duplicate_rows_full": dup_full,
        "duplicate_rows_excluding_id": dup_no_id,
    }


if __name__ == "__main__":
    import json

    dataset = fetch_and_cache_dataset()
    report = inspect_dataset(dataset)
    print(json.dumps(report, indent=2))
