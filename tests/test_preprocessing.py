"""Automated tests for data loading and leakage-safe preprocessing."""

import numpy as np
import pandas as pd

from src.config import ALL_MODEL_FEATURES, CATEGORICAL_FEATURES, NUMERIC_FEATURES, TARGET_COLUMN
from src.data_loader import load_raw_dataset
from src.preprocessing import (
    build_preprocessor,
    clean_dataset,
    extract_features_and_target,
    get_base_feature_from_transformed,
)


def test_raw_dataset_and_clean_invariants():
    raw_df = load_raw_dataset()
    assert len(raw_df) == 1460
    assert TARGET_COLUMN in raw_df.columns
    for col in ALL_MODEL_FEATURES:
        assert col in raw_df.columns

    cleaned = clean_dataset(raw_df)
    assert len(cleaned) == len(raw_df)
    assert cleaned[TARGET_COLUMN].isna().sum() == 0
    assert (cleaned[TARGET_COLUMN] > 0).all()

    X, y = extract_features_and_target(cleaned)
    assert list(X.columns) == ALL_MODEL_FEATURES
    assert len(X) == len(y) == len(cleaned)


def test_clean_dataset_drops_duplicates_and_invalid_targets():
    raw_df = load_raw_dataset().head(5).copy()
    dup_df = pd.concat([raw_df, raw_df.iloc[[0]]], ignore_index=True)
    dup_df.loc[len(dup_df) - 1, "Id"] = 99999  # Different Id, identical features/target
    dup_df.loc[1, TARGET_COLUMN] = -100.0

    cleaned = clean_dataset(dup_df)
    assert len(cleaned) == 4  # 1 duplicate dropped + 1 negative target dropped


def test_preprocessor_handles_missing_and_unseen_categories():
    raw_df = load_raw_dataset()
    cleaned = clean_dataset(raw_df)
    X, _ = extract_features_and_target(cleaned)

    preprocessor = build_preprocessor()
    X_train_fit = preprocessor.fit_transform(X.iloc[:100])
    assert np.isfinite(X_train_fit).all()

    # Create edge-case rows with missing numeric, missing categorical, and unseen category
    edge = X.iloc[100:103].copy()
    edge.iloc[0, edge.columns.get_loc(NUMERIC_FEATURES[0])] = np.nan
    edge.iloc[1, edge.columns.get_loc(CATEGORICAL_FEATURES[0])] = np.nan
    edge.iloc[2, edge.columns.get_loc(CATEGORICAL_FEATURES[0])] = "BrandNewNeighborhoodXYZ"

    transformed = preprocessor.transform(edge)
    assert transformed.shape[0] == 3
    assert transformed.shape[1] == X_train_fit.shape[1]
    assert np.isfinite(transformed).all()


def test_base_feature_name_mapping():
    assert get_base_feature_from_transformed("num__GrLivArea") == "GrLivArea"
    assert get_base_feature_from_transformed("cat__Neighborhood_NAmes") == "Neighborhood"
    assert get_base_feature_from_transformed("cat__KitchenQual_TA") == "KitchenQual"
