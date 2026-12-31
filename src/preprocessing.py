"""Leakage-safe preprocessing pipeline for HouseWise."""

from __future__ import annotations

from typing import Sequence

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from src.config import (
    ALL_MODEL_FEATURES,
    CATEGORICAL_FEATURES,
    ID_COLUMN,
    NUMERIC_FEATURES,
    TARGET_COLUMN,
)


def clean_dataset(df: pd.DataFrame) -> pd.DataFrame:
    """Clean raw Ames Housing dataframe without leaking target or test statistics.

    Operations are strictly row-local:
    - Drop exact duplicate rows (excluding ``Id`` if present).
    - Drop rows where ``SalePrice`` is missing or non-positive.
    - Strip whitespace from string/categorical feature values.
    """
    cleaned = df.copy()

    # Remove exact duplicates (ignore Id column when checking duplicates)
    dedup_subset = [c for c in cleaned.columns if c != ID_COLUMN]
    cleaned = cleaned.drop_duplicates(subset=dedup_subset).reset_index(drop=True)

    # Ensure valid target when present (training/evaluation data)
    if TARGET_COLUMN in cleaned.columns:
        cleaned[TARGET_COLUMN] = pd.to_numeric(cleaned[TARGET_COLUMN], errors="coerce")
        cleaned = cleaned[cleaned[TARGET_COLUMN].notna() & (cleaned[TARGET_COLUMN] > 0)].reset_index(
            drop=True
        )

    # Normalize string whitespace in categorical columns
    for col in CATEGORICAL_FEATURES:
        if col in cleaned.columns:
            mask = cleaned[col].notna()
            cleaned.loc[mask, col] = cleaned.loc[mask, col].astype(str).str.strip()

    return cleaned


def extract_features_and_target(
    df: pd.DataFrame,
    feature_columns: Sequence[str] = ALL_MODEL_FEATURES,
) -> tuple[pd.DataFrame, pd.Series]:
    """Select curated modeling columns and target series from cleaned dataframe."""
    missing_cols = [c for c in feature_columns if c not in df.columns]
    if missing_cols:
        raise ValueError(f"Missing required feature columns: {missing_cols}")
    if TARGET_COLUMN not in df.columns:
        raise ValueError(f"Missing target column: '{TARGET_COLUMN}'")

    X = df[list(feature_columns)].copy()
    y = pd.to_numeric(df[TARGET_COLUMN], errors="raise").astype(float).copy()
    return X, y


def build_preprocessor(
    numeric_features: Sequence[str] = NUMERIC_FEATURES,
    categorical_features: Sequence[str] = CATEGORICAL_FEATURES,
) -> ColumnTransformer:
    """Create an unfitted, leakage-safe ColumnTransformer.

    - Numeric features: median imputation -> standard scaling.
    - Categorical features: most-frequent imputation -> one-hot encoding
      with ``handle_unknown='ignore'`` so unseen categories at prediction time
      never crash the pipeline.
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
                "encoder",
                OneHotEncoder(handle_unknown="ignore", sparse_output=False),
            ),
        ]
    )

    return ColumnTransformer(
        transformers=[
            ("num", numeric_pipeline, list(numeric_features)),
            ("cat", categorical_pipeline, list(categorical_features)),
        ],
        remainder="drop",
        verbose_feature_names_out=True,
    )


def get_base_feature_from_transformed(transformed_name: str) -> str:
    """Map a ``ColumnTransformer`` output name back to its original input feature.

    Examples
    --------
    >>> get_base_feature_from_transformed("num__GrLivArea")
    'GrLivArea'
    >>> get_base_feature_from_transformed("cat__Neighborhood_NAmes")
    'Neighborhood'
    """
    if transformed_name.startswith("num__"):
        return transformed_name[len("num__") :]

    if transformed_name.startswith("cat__"):
        stripped = transformed_name[len("cat__") :]
        for col in sorted(CATEGORICAL_FEATURES, key=len, reverse=True):
            prefix = f"{col}_"
            if stripped.startswith(prefix):
                return col
        return stripped

    return transformed_name
