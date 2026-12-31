"""Automated tests for HouseWise reporting & document generation engine."""

from io import BytesIO
import math

import pandas as pd
import pytest
from openpyxl import load_workbook

from src.config import ALL_MODEL_FEATURES
from src.data_loader import load_raw_dataset
from src.predict import (
    get_feature_importance_table,
    predict_batch_properties,
    predict_single_property,
)
from src.reporting import (
    ReportValidationError,
    build_report_dataframe_from_batch,
    build_report_dataframe_from_single,
    generate_csv_report,
    generate_excel_report,
    generate_pdf_report,
    validate_and_normalize_report_data,
)


def _single_prediction_bundle():
    row = load_raw_dataset().iloc[0]
    prop = {col: row[col] for col in ALL_MODEL_FEATURES}
    pred = predict_single_property(prop)
    df = build_report_dataframe_from_single(prop, pred, property_id="HW-101")
    return df, pred


def _batch_prediction_df(n: int = 8) -> pd.DataFrame:
    raw = load_raw_dataset().head(n)[ALL_MODEL_FEATURES].copy()
    batch_res = predict_batch_properties(raw)
    assert batch_res["ok"] is True
    return build_report_dataframe_from_batch(batch_res)


def test_csv_report_single_and_batch_contents():
    single_df, pred = _single_prediction_bundle()
    csv_bytes = generate_csv_report(single_df)
    assert csv_bytes.startswith(b"\xef\xbb\xbf")  # UTF-8-SIG BOM for Excel

    parsed = pd.read_csv(BytesIO(csv_bytes), encoding="utf-8-sig")
    assert len(parsed) == 1
    assert parsed.loc[0, "PropertyID"] == "HW-101"
    assert math.isclose(
        parsed.loc[0, "PredictedPrice"],
        round(pred["predicted_price_usd"], 2),
        abs_tol=0.01,
    )
    for col in ALL_MODEL_FEATURES:
        assert col in parsed.columns
    for col in ("EstRange80_Low", "EstRange80_High", "EstRange90_Low", "EstRange90_High", "Currency", "ModelName", "GeneratedAtUTC"):
        assert col in parsed.columns
    assert parsed.loc[0, "Currency"] == "USD"

    batch_df = _batch_prediction_df(6)
    batch_csv = generate_csv_report(batch_df)
    parsed_batch = pd.read_csv(BytesIO(batch_csv), encoding="utf-8-sig")
    assert len(parsed_batch) == 6
    assert (parsed_batch["EstRange80_Low"] <= parsed_batch["PredictedPrice"]).all()
    assert (parsed_batch["PredictedPrice"] <= parsed_batch["EstRange80_High"]).all()


def test_excel_workbook_structure_values_and_disclaimer():
    batch_df = _batch_prediction_df(5)
    xlsx_bytes = generate_excel_report(batch_df, report_title="Phase 3 Test Batch Report")
    wb = load_workbook(BytesIO(xlsx_bytes))

    assert wb.sheetnames == [
        "Executive Summary",
        "Prediction Results",
        "Property Details",
        "Model Information",
    ]

    ws_summary = wb["Executive Summary"]
    # Verify real computed summary stats are present
    all_summary_text = " ".join(
        str(cell.value)
        for row in ws_summary.iter_rows()
        for cell in row
        if cell.value is not None
    )
    assert "2006–2010" in all_summary_text
    assert "Ames Housing" in all_summary_text

    # Average predicted price in Executive Summary row 6 col B
    expected_mean = float(batch_df["PredictedPrice"].mean())
    assert ws_summary["B5"].value == 5  # Total Properties Analyzed
    assert math.isclose(float(ws_summary["B6"].value), expected_mean, abs_tol=0.01)

    # Prediction Results sheet has currency format, freeze panes, and auto filter
    ws_preds = wb["Prediction Results"]
    assert ws_preds.auto_filter.ref is not None
    assert ws_preds.freeze_panes is not None
    assert ws_preds.max_row >= 9  # banner + header + 5 rows


def test_pdf_report_single_and_multi_property_valid_bytes():
    single_df, pred = _single_prediction_bundle()
    fi = get_feature_importance_table(pred["model_key"]).to_dict(orient="records")
    single_pdf = generate_pdf_report(
        single_df,
        report_title="Single Property Valuation",
        explanation=pred["explanation"],
        feature_importance=fi,
    )
    assert single_pdf.startswith(b"%PDF-")
    assert single_pdf.rstrip().endswith(b"%%EOF")
    assert len(single_pdf) > 3000

    batch_df = _batch_prediction_df(12)
    multi_pdf = generate_pdf_report(
        batch_df,
        report_title="Portfolio Valuation Report",
        feature_importance=fi,
    )
    assert multi_pdf.startswith(b"%PDF-")
    assert multi_pdf.rstrip().endswith(b"%%EOF")
    assert len(multi_pdf) > 4000


def test_summary_stats_and_disclaimer_in_context():
    batch_df = _batch_prediction_df(4)
    ctx = validate_and_normalize_report_data(batch_df)

    assert ctx.summary_stats["count"] == 4
    assert math.isclose(ctx.summary_stats["mean_price"], batch_df["PredictedPrice"].mean(), abs_tol=0.01)
    assert math.isclose(ctx.summary_stats["min_price"], batch_df["PredictedPrice"].min(), abs_tol=0.01)
    assert math.isclose(ctx.summary_stats["max_price"], batch_df["PredictedPrice"].max(), abs_tol=0.01)
    assert "2006–2010" in ctx.historical_disclaimer
    assert len(ctx.insights) >= 3


def test_validation_rejects_empty_and_invalid_report_inputs():
    with pytest.raises(ReportValidationError):
        generate_csv_report(pd.DataFrame())

    bad_df, _ = _single_prediction_bundle()
    neg = bad_df.copy()
    neg.loc[0, "PredictedPrice"] = -5000
    with pytest.raises(ReportValidationError):
        generate_excel_report(neg)

    inverted = bad_df.copy()
    inverted.loc[0, "EstRange80_Low"] = 999999
    inverted.loc[0, "EstRange80_High"] = 100
    with pytest.raises(ReportValidationError):
        generate_pdf_report(inverted)

    missing_price = bad_df.drop(columns=["PredictedPrice"])
    with pytest.raises(ReportValidationError):
        validate_and_normalize_report_data(missing_price)

    outside_band = bad_df.copy()
    outside_band.loc[0, "EstRange90_High"] = float(outside_band.loc[0, "PredictedPrice"]) - 5000
    with pytest.raises(ReportValidationError):
        validate_and_normalize_report_data(outside_band)
