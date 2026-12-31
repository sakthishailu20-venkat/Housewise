"""Central configuration for HouseWise."""

from pathlib import Path

# Project paths
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = PROJECT_ROOT / "data"
RAW_DATA_DIR = DATA_DIR / "raw"
PROCESSED_DATA_DIR = DATA_DIR / "processed"
ARTIFACTS_DIR = PROJECT_ROOT / "artifacts"

RAW_DATA_PATH = RAW_DATA_DIR / "ames_housing_raw.csv"
DATASET_NAME = "house_prices"
DATASET_VERSION = 1
TARGET_COLUMN = "SalePrice"
ID_COLUMN = "Id"

# Artifact paths
SELECTED_MODEL_PATH = ARTIFACTS_DIR / "selected_model.joblib"
LINEAR_MODEL_PATH = ARTIFACTS_DIR / "linear_regression.joblib"
RIDGE_MODEL_PATH = ARTIFACTS_DIR / "ridge_regression.joblib"
RF_MODEL_PATH = ARTIFACTS_DIR / "random_forest.joblib"
METRICS_PATH = ARTIFACTS_DIR / "metrics.json"
METADATA_PATH = ARTIFACTS_DIR / "metadata.json"

MODEL_ARTIFACT_PATHS = {
    "linear_regression": LINEAR_MODEL_PATH,
    "ridge_regression": RIDGE_MODEL_PATH,
    "random_forest": RF_MODEL_PATH,
}

# Reproducibility settings
RANDOM_STATE = 42
TEST_SIZE = 0.20
CV_FOLDS = 5

# Curated, genuine Ames Housing columns (zero missing values in source data,
# user-enterable, and free of exact linear duplicates for clean OLS inference).
NUMERIC_FEATURES = [
    "LotArea",
    "OverallQual",
    "OverallCond",
    "YearBuilt",
    "YearRemodAdd",
    "TotalBsmtSF",
    "GrLivArea",
    "FullBath",
    "HalfBath",
    "BedroomAbvGr",
    "TotRmsAbvGrd",
    "Fireplaces",
    "GarageCars",
    "GarageArea",
]

CATEGORICAL_FEATURES = [
    "Neighborhood",
    "HouseStyle",
    "KitchenQual",
    "ExterQual",
]

ALL_MODEL_FEATURES = NUMERIC_FEATURES + CATEGORICAL_FEATURES

FEATURE_LABELS = {
    "LotArea": "Lot Area (sq ft)",
    "OverallQual": "Overall Quality (1–10)",
    "OverallCond": "Overall Condition (1–10)",
    "YearBuilt": "Year Built",
    "YearRemodAdd": "Year Remodeled",
    "TotalBsmtSF": "Basement Area (sq ft)",
    "GrLivArea": "Living Area Above Grade (sq ft)",
    "FullBath": "Full Bathrooms",
    "HalfBath": "Half Bathrooms",
    "BedroomAbvGr": "Bedrooms Above Grade",
    "TotRmsAbvGrd": "Total Rooms Above Grade",
    "Fireplaces": "Fireplaces",
    "GarageCars": "Garage Capacity (cars)",
    "GarageArea": "Garage Area (sq ft)",
    "Neighborhood": "Neighborhood",
    "HouseStyle": "House Style",
    "KitchenQual": "Kitchen Quality",
    "ExterQual": "Exterior Quality",
}

HISTORICAL_DISCLAIMER = (
    "Educational Property Valuation Tool: This model is trained on the historical "
    "Ames Housing dataset (residential property sales in Ames, Iowa from 2006–2010). "
    "Estimates reflect historical patterns only and do NOT represent current real-estate "
    "market values or formal appraisals."
)
