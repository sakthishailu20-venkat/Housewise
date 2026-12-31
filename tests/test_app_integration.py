"""UI and integration tests for the HouseWise Streamlit application."""

from pathlib import Path

import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

from app.pages.batch import _split_valid_and_rejected_rows
from src.config import ALL_MODEL_FEATURES
from src.data_loader import load_raw_dataset

APP_PATH = str(Path(__file__).resolve().parent.parent / "app" / "main.py")


@pytest.mark.parametrize(
    "page_name",
    [
        "Overview",
        "Intelligent Predictor",
        "Property Explorer",
        "Model Intelligence",
        "Batch Prediction",
        "Reports",
    ],
)
def test_all_six_modules_render_without_exception(page_name: str):
    at = AppTest.from_file(APP_PATH, default_timeout=30)
    at.run()
    assert not at.exception, f"Initial load failed: {at.exception}"

    nav = at.sidebar.radio(key="hw_nav_selection")
    nav.set_value(page_name).run()
    assert not at.exception, f"Module '{page_name}' raised exception: {at.exception}"


def test_predictor_submission_populates_session_history_and_reports():
    at = AppTest.from_file(APP_PATH, default_timeout=30)
    at.run()
    at.sidebar.radio(key="hw_nav_selection").set_value("Intelligent Predictor").run()
    assert not at.exception

    # Submit the default pre-filled valid property form
    assert len(at.button) >= 1
    at.button[0].click().run()
    assert not at.exception
    assert len(at.session_state["prediction_history"]) == 1
    assert "latest_prediction" in at.session_state

    # Navigate to Reports and verify Individual tab renders cleanly with the saved prediction
    at.sidebar.radio(key="hw_nav_selection").set_value("Reports").run()
    assert not at.exception


def test_batch_row_validation_separates_invalid_rows():
    df = load_raw_dataset().head(5)[ALL_MODEL_FEATURES].copy()
    df.loc[1, "GrLivArea"] = -250
    df.loc[3, "OverallQual"] = 15

    valid_df, rejected_df, schema_errors = _split_valid_and_rejected_rows(df)
    assert schema_errors == []
    assert len(valid_df) == 3
    assert len(rejected_df) == 2
    assert "RejectionReason" in rejected_df.columns

    # Missing required column triggers schema error
    bad_df = df.drop(columns=["LotArea"])
    valid_df2, _, schema_errors2 = _split_valid_and_rejected_rows(bad_df)
    assert valid_df2.empty
    assert len(schema_errors2) == 1
