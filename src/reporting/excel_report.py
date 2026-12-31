"""Multi-sheet, professionally styled Excel workbook generator (openpyxl)."""

from __future__ import annotations

from datetime import datetime
from io import BytesIO
from typing import Any

import pandas as pd
from openpyxl import Workbook
from openpyxl.styles import Alignment, Border, Font, PatternFill, Side
from openpyxl.utils import get_column_letter

from src.reporting.data_prep import (
    INTERVAL_COLUMNS,
    REQUIRED_PRICE_COLUMN,
    ReportContext,
    get_display_label,
    validate_and_normalize_report_data,
)

# Deep plum, lavender & ivory visual identity
COLOR_PLUM_DARK = "2D1B3D"
COLOR_PLUM_MID = "4A2E66"
COLOR_LAVENDER_SOFT = "EDE7F6"
COLOR_LAVENDER_ROW = "F6F3FA"
COLOR_IVORY = "FAF8F5"
COLOR_BORDER = "D5CBE2"
COLOR_TEXT_DARK = "2C2630"
COLOR_TEXT_MUTED = "5E5468"
COLOR_WHITE = "FFFFFF"
COLOR_HIGHLIGHT = "E4DAF2"

FONT_FAMILY = "Calibri"
CURRENCY_FMT = "$#,##0.00"
INT_FMT = "#,##0"
DEC_FMT = "0.0000"

THIN_SIDE = Side(style="thin", color=COLOR_BORDER)
CELL_BORDER = Border(left=THIN_SIDE, right=THIN_SIDE, top=THIN_SIDE, bottom=THIN_SIDE)
HEADER_BORDER = Border(
    left=Side(style="thin", color=COLOR_PLUM_MID),
    right=Side(style="thin", color=COLOR_PLUM_MID),
    top=Side(style="thin", color=COLOR_PLUM_DARK),
    bottom=Side(style="medium", color=COLOR_PLUM_DARK),
)

FILL_PLUM = PatternFill("solid", fgColor=COLOR_PLUM_DARK)
FILL_SECTION = PatternFill("solid", fgColor=COLOR_PLUM_MID)
FILL_LAVENDER = PatternFill("solid", fgColor=COLOR_LAVENDER_SOFT)
FILL_ALT_ROW = PatternFill("solid", fgColor=COLOR_LAVENDER_ROW)
FILL_HIGHLIGHT = PatternFill("solid", fgColor=COLOR_HIGHLIGHT)
FILL_IVORY = PatternFill("solid", fgColor=COLOR_IVORY)
FILL_WHITE = PatternFill("solid", fgColor=COLOR_WHITE)


def _auto_fit_columns(ws, max_width: int = 38, min_width: int = 12) -> None:
    for col_idx in range(1, ws.max_column + 1):
        letter = get_column_letter(col_idx)
        max_len = min_width
        for row_idx in range(1, ws.max_row + 1):
            cell = ws.cell(row=row_idx, column=col_idx)
            if cell.value is None:
                continue
            # Skip merged title banners from inflating column A
            if any(rng.min_row == row_idx and rng.max_col > rng.min_col for rng in ws.merged_cells.ranges):
                continue
            text = str(cell.value)
            max_len = max(max_len, min(len(text) + 3, max_width))
        ws.column_dimensions[letter].width = max_len


def _write_title_banner(ws, title: str, subtitle: str, num_cols: int) -> int:
    ws.merge_cells(start_row=1, start_column=1, end_row=1, end_column=num_cols)
    t_cell = ws.cell(row=1, column=1, value=title)
    t_cell.font = Font(name=FONT_FAMILY, size=16, bold=True, color=COLOR_WHITE)
    t_cell.fill = FILL_PLUM
    t_cell.alignment = Alignment(horizontal="left", vertical="center", indent=1)
    ws.row_dimensions[1].height = 34

    ws.merge_cells(start_row=2, start_column=1, end_row=2, end_column=num_cols)
    s_cell = ws.cell(row=2, column=1, value=subtitle)
    s_cell.font = Font(name=FONT_FAMILY, size=10, italic=True, color=COLOR_PLUM_DARK)
    s_cell.fill = FILL_LAVENDER
    s_cell.alignment = Alignment(horizontal="left", vertical="center", indent=1)
    ws.row_dimensions[2].height = 22
    return 4


def _write_section_header(ws, row: int, text: str, num_cols: int) -> int:
    ws.merge_cells(start_row=row, start_column=1, end_row=row, end_column=num_cols)
    cell = ws.cell(row=row, column=1, value=text)
    cell.font = Font(name=FONT_FAMILY, size=11, bold=True, color=COLOR_WHITE)
    cell.fill = FILL_SECTION
    cell.alignment = Alignment(horizontal="left", vertical="center", indent=1)
    ws.row_dimensions[row].height = 24
    return row + 1


def _build_executive_summary_sheet(ws, ctx: ReportContext) -> None:
    ws.views.sheetView[0].showGridLines = False
    stats = ctx.summary_stats
    num_cols = 4

    row = _write_title_banner(
        ws,
        title=f"HouseWise — {ctx.report_title}",
        subtitle=f"Generated {ctx.generated_at_utc}  |  Model: {ctx.model_name}  |  Currency: {ctx.currency}",
        num_cols=num_cols,
    )

    row = _write_section_header(ws, row, "Valuation Summary", num_cols)
    summary_rows = [
        ("Total Properties Analyzed", stats["count"], INT_FMT),
        ("Average Predicted Price", stats["mean_price"], CURRENCY_FMT),
        ("Median Predicted Price", stats["median_price"], CURRENCY_FMT),
        ("Lowest Predicted Price", stats["min_price"], CURRENCY_FMT),
        ("Highest Predicted Price", stats["max_price"], CURRENCY_FMT),
        ("Valuation Spread (Max − Min)", stats["price_spread"], CURRENCY_FMT),
        ("Avg. 80% Range Width", stats["avg_range_80_width"], CURRENCY_FMT),
        ("Avg. 90% Range Width", stats["avg_range_90_width"], CURRENCY_FMT),
    ]
    for idx, (label, val, fmt) in enumerate(summary_rows):
        fill = FILL_ALT_ROW if idx % 2 else FILL_WHITE
        c_lbl = ws.cell(row=row, column=1, value=label)
        c_lbl.font = Font(name=FONT_FAMILY, size=10, bold=True, color=COLOR_TEXT_DARK)
        c_lbl.fill = fill
        c_lbl.border = CELL_BORDER
        c_lbl.alignment = Alignment(horizontal="left", vertical="center", indent=1)

        ws.merge_cells(start_row=row, start_column=2, end_row=row, end_column=num_cols)
        c_val = ws.cell(row=row, column=2, value=val)
        c_val.font = Font(
            name=FONT_FAMILY,
            size=10,
            bold=(label in {"Average Predicted Price", "Total Properties Analyzed"}),
            color=COLOR_PLUM_DARK,
        )
        c_val.fill = FILL_HIGHLIGHT if label == "Average Predicted Price" else fill
        c_val.number_format = fmt
        c_val.border = CELL_BORDER
        c_val.alignment = Alignment(horizontal="right", vertical="center")
        for col in range(3, num_cols + 1):
            ws.cell(row=row, column=col).border = CELL_BORDER
        ws.row_dimensions[row].height = 20
        row += 1

    row += 1
    row = _write_section_header(ws, row, "Notable Property Highlights", num_cols)
    highlight_rows = [
        ("Highest Estimate", stats["highest_property"]),
        ("Lowest Estimate", stats["lowest_property"]),
    ]
    headers = ["Category", "Property ID", "Predicted Price", "Key Characteristics"]
    for col_idx, h in enumerate(headers, start=1):
        cell = ws.cell(row=row, column=col_idx, value=h)
        cell.font = Font(name=FONT_FAMILY, size=10, bold=True, color=COLOR_PLUM_DARK)
        cell.fill = FILL_LAVENDER
        cell.border = HEADER_BORDER
        cell.alignment = Alignment(horizontal="left" if col_idx != 3 else "right", vertical="center")
    ws.row_dimensions[row].height = 22
    row += 1

    for idx, (cat, info) in enumerate(highlight_rows):
        fill = FILL_ALT_ROW if idx % 2 else FILL_WHITE
        vals = [cat, info["property_id"], info["predicted_price"], info["summary"]]
        for col_idx, val in enumerate(vals, start=1):
            cell = ws.cell(row=row, column=col_idx, value=val)
            cell.font = Font(name=FONT_FAMILY, size=10, color=COLOR_TEXT_DARK)
            cell.fill = fill
            cell.border = CELL_BORDER
            if col_idx == 3:
                cell.number_format = CURRENCY_FMT
                cell.alignment = Alignment(horizontal="right", vertical="center")
            else:
                cell.alignment = Alignment(horizontal="left", vertical="center")
        ws.row_dimensions[row].height = 20
        row += 1

    row += 1
    row = _write_section_header(ws, row, "Computed Analytical Insights", num_cols)
    for insight in ctx.insights:
        ws.merge_cells(start_row=row, start_column=1, end_row=row, end_column=num_cols)
        cell = ws.cell(row=row, column=1, value=f"• {insight}")
        cell.font = Font(name=FONT_FAMILY, size=10, color=COLOR_TEXT_DARK)
        cell.fill = FILL_WHITE
        cell.border = CELL_BORDER
        cell.alignment = Alignment(horizontal="left", vertical="center", wrap_text=True, indent=1)
        ws.row_dimensions[row].height = 24
        row += 1

    row += 1
    row = _write_section_header(ws, row, "Model & Historical Dataset Disclaimer", num_cols)
    ws.merge_cells(start_row=row, start_column=1, end_row=row, end_column=num_cols)
    d_cell = ws.cell(row=row, column=1, value=ctx.historical_disclaimer)
    d_cell.font = Font(name=FONT_FAMILY, size=9, italic=True, color=COLOR_TEXT_MUTED)
    d_cell.fill = FILL_IVORY
    d_cell.border = CELL_BORDER
    d_cell.alignment = Alignment(horizontal="left", vertical="center", wrap_text=True, indent=1)
    ws.row_dimensions[row].height = 42

    ws.column_dimensions["A"].width = 30
    ws.column_dimensions["B"].width = 18
    ws.column_dimensions["C"].width = 20
    ws.column_dimensions["D"].width = 46


def _write_dataframe_sheet(
    ws,
    title: str,
    subtitle: str,
    df: pd.DataFrame,
    currency_cols: set[str] | None = None,
    highlight_col: str | None = None,
) -> None:
    currency_cols = currency_cols or set()
    num_cols = max(len(df.columns), 1)
    start_row = _write_title_banner(ws, title=title, subtitle=subtitle, num_cols=num_cols)

    header_row = start_row
    for col_idx, col_name in enumerate(df.columns, start=1):
        cell = ws.cell(row=header_row, column=col_idx, value=get_display_label(col_name))
        cell.font = Font(name=FONT_FAMILY, size=10, bold=True, color=COLOR_WHITE)
        cell.fill = FILL_SECTION
        cell.border = HEADER_BORDER
        cell.alignment = Alignment(horizontal="center", vertical="center", wrap_text=True)
    ws.row_dimensions[header_row].height = 28

    for r_offset, (_, data_row) in enumerate(df.iterrows()):
        excel_row = header_row + 1 + r_offset
        base_fill = FILL_ALT_ROW if r_offset % 2 else FILL_WHITE
        for col_idx, col_name in enumerate(df.columns, start=1):
            val = data_row[col_name]
            if pd.isna(val):
                val = None
            cell = ws.cell(row=excel_row, column=col_idx, value=val)
            is_hl = col_name == highlight_col
            cell.fill = FILL_HIGHLIGHT if is_hl else base_fill
            cell.font = Font(
                name=FONT_FAMILY,
                size=10,
                bold=is_hl,
                color=COLOR_PLUM_DARK if is_hl else COLOR_TEXT_DARK,
            )
            cell.border = CELL_BORDER

            if col_name in currency_cols and val is not None:
                cell.number_format = CURRENCY_FMT
                cell.alignment = Alignment(horizontal="right", vertical="center")
            elif isinstance(val, (int, float)) and col_name not in {"YearBuilt", "YearRemodAdd"}:
                cell.number_format = INT_FMT if float(val).is_integer() else "0.00"
                cell.alignment = Alignment(horizontal="right", vertical="center")
            else:
                cell.alignment = Alignment(horizontal="left", vertical="center")
        ws.row_dimensions[excel_row].height = 20

    last_row = header_row + len(df)
    last_col_letter = get_column_letter(num_cols)
    ws.auto_filter.ref = f"A{header_row}:{last_col_letter}{last_row}"
    ws.freeze_panes = f"A{header_row + 1}"
    _auto_fit_columns(ws)


def _build_model_information_sheet(ws, ctx: ReportContext) -> None:
    ws.views.sheetView[0].showGridLines = False
    met = ctx.metrics
    split = met.get("split_info", {})
    num_cols = 5

    row = _write_title_banner(
        ws,
        title="Model Information & Evaluation Metrics",
        subtitle=f"Dataset: {ctx.metadata.get('dataset_source', 'Ames Housing (2006–2010)')}",
        num_cols=num_cols,
    )

    row = _write_section_header(ws, row, "Model Selection & Split Configuration", num_cols)
    info_items = [
        ("Active Report Model", ctx.model_name),
        ("CV-Selected Model", met.get("selected_model_name", ctx.model_name)),
        ("Selection Criterion", met.get("selection_criterion", "")),
        ("Total Cleaned Rows", split.get("total_rows_after_cleaning", "")),
        ("Training / Test Split", f"{split.get('train_rows', '')} train / {split.get('test_rows', '')} test"),
        ("Cross-Validation Folds", split.get("cv_folds", "")),
        ("Random State", split.get("random_state", "")),
    ]
    for idx, (label, val) in enumerate(info_items):
        fill = FILL_ALT_ROW if idx % 2 else FILL_WHITE
        c_lbl = ws.cell(row=row, column=1, value=label)
        c_lbl.font = Font(name=FONT_FAMILY, size=10, bold=True, color=COLOR_TEXT_DARK)
        c_lbl.fill = fill
        c_lbl.border = CELL_BORDER
        ws.merge_cells(start_row=row, start_column=2, end_row=row, end_column=num_cols)
        c_val = ws.cell(row=row, column=2, value=val)
        c_val.font = Font(name=FONT_FAMILY, size=10, color=COLOR_TEXT_DARK)
        c_val.fill = fill
        c_val.border = CELL_BORDER
        for c in range(3, num_cols + 1):
            ws.cell(row=row, column=c).border = CELL_BORDER
        ws.row_dimensions[row].height = 20
        row += 1

    row += 1
    row = _write_section_header(ws, row, "Cross-Validation Results (Training Set Only)", num_cols)
    cv_headers = ["Model", "CV MAE (Mean)", "CV RMSE (Mean)", "CV RMSE (Std)", "CV R² (Mean)"]
    for col_idx, h in enumerate(cv_headers, start=1):
        cell = ws.cell(row=row, column=col_idx, value=h)
        cell.font = Font(name=FONT_FAMILY, size=10, bold=True, color=COLOR_PLUM_DARK)
        cell.fill = FILL_LAVENDER
        cell.border = HEADER_BORDER
        cell.alignment = Alignment(horizontal="left" if col_idx == 1 else "right", vertical="center")
    ws.row_dimensions[row].height = 22
    row += 1

    for idx, (key, res) in enumerate(met.get("cross_validation_results", {}).items()):
        is_sel = key == met.get("selected_model_key")
        fill = FILL_HIGHLIGHT if is_sel else (FILL_ALT_ROW if idx % 2 else FILL_WHITE)
        vals = [
            res.get("display_name", key),
            res.get("cv_mae_mean"),
            res.get("cv_rmse_mean"),
            res.get("cv_rmse_std"),
            res.get("cv_r2_mean"),
        ]
        for col_idx, val in enumerate(vals, start=1):
            cell = ws.cell(row=row, column=col_idx, value=val)
            cell.fill = fill
            cell.font = Font(name=FONT_FAMILY, size=10, bold=is_sel, color=COLOR_TEXT_DARK)
            cell.border = CELL_BORDER
            if col_idx in (2, 3, 4):
                cell.number_format = CURRENCY_FMT
                cell.alignment = Alignment(horizontal="right", vertical="center")
            elif col_idx == 5:
                cell.number_format = DEC_FMT
                cell.alignment = Alignment(horizontal="right", vertical="center")
        ws.row_dimensions[row].height = 20
        row += 1

    row += 1
    row = _write_section_header(ws, row, "Final Untouched Test-Set Metrics", num_cols)
    test_headers = ["Model", "Role", "Test MAE", "Test RMSE", "Test R²"]
    for col_idx, h in enumerate(test_headers, start=1):
        cell = ws.cell(row=row, column=col_idx, value=h)
        cell.font = Font(name=FONT_FAMILY, size=10, bold=True, color=COLOR_PLUM_DARK)
        cell.fill = FILL_LAVENDER
        cell.border = HEADER_BORDER
        cell.alignment = Alignment(horizontal="left" if col_idx <= 2 else "right", vertical="center")
    ws.row_dimensions[row].height = 22
    row += 1

    for idx, (key, res) in enumerate(met.get("final_test_metrics", {}).items()):
        is_sel = key == met.get("selected_model_key")
        fill = FILL_HIGHLIGHT if is_sel else (FILL_ALT_ROW if idx % 2 else FILL_WHITE)
        vals = [
            res.get("display_name", key),
            res.get("role", ""),
            res.get("mae"),
            res.get("rmse"),
            res.get("r2"),
        ]
        for col_idx, val in enumerate(vals, start=1):
            cell = ws.cell(row=row, column=col_idx, value=val)
            cell.fill = fill
            cell.font = Font(name=FONT_FAMILY, size=10, bold=is_sel, color=COLOR_TEXT_DARK)
            cell.border = CELL_BORDER
            if col_idx in (3, 4):
                cell.number_format = CURRENCY_FMT
                cell.alignment = Alignment(horizontal="right", vertical="center")
            elif col_idx == 5:
                cell.number_format = DEC_FMT
                cell.alignment = Alignment(horizontal="right", vertical="center")
        ws.row_dimensions[row].height = 20
        row += 1

    row += 1
    row = _write_section_header(ws, row, "Prediction Interval Methodology", num_cols)
    interval_info = met.get("prediction_intervals", {}).get(ctx.model_key, {})
    interval_note = (
        f"Method: {interval_info.get('method', 'N/A')} | "
        f"Source: {interval_info.get('source', 'N/A')} | "
        f"Note: {interval_info.get('note', '')}"
    )
    ws.merge_cells(start_row=row, start_column=1, end_row=row, end_column=num_cols)
    n_cell = ws.cell(row=row, column=1, value=interval_note)
    n_cell.font = Font(name=FONT_FAMILY, size=9, color=COLOR_TEXT_DARK)
    n_cell.fill = FILL_IVORY
    n_cell.border = CELL_BORDER
    n_cell.alignment = Alignment(horizontal="left", vertical="center", wrap_text=True, indent=1)
    ws.row_dimensions[row].height = 42

    _auto_fit_columns(ws, max_width=40)


def generate_excel_report(
    df: pd.DataFrame,
    report_title: str = "Property Valuation Report",
    model_key: str | None = None,
    metadata: dict[str, Any] | None = None,
    metrics: dict[str, Any] | None = None,
    generated_at: datetime | str | None = None,
) -> bytes:
    """Generate a polished 4-sheet Excel workbook (``.xlsx``) and return its bytes."""
    ctx = validate_and_normalize_report_data(
        df=df,
        report_title=report_title,
        model_key=model_key,
        metadata=metadata,
        metrics=metrics,
        generated_at=generated_at,
    )

    wb = Workbook()

    # Sheet 1 — Executive Summary
    ws_summary = wb.active
    ws_summary.title = "Executive Summary"
    _build_executive_summary_sheet(ws_summary, ctx)

    # Sheet 2 — Prediction Results
    ws_preds = wb.create_sheet("Prediction Results")
    key_context_cols = [
        c
        for c in ("Neighborhood", "GrLivArea", "OverallQual", "YearBuilt", "BedroomAbvGr", "FullBath", "GarageCars")
        if c in ctx.input_columns
    ]
    pred_cols = [
        "PropertyID",
        *key_context_cols,
        REQUIRED_PRICE_COLUMN,
        *INTERVAL_COLUMNS,
        "ModelName",
        "GeneratedAtUTC",
    ]
    _write_dataframe_sheet(
        ws_preds,
        title="Prediction Results",
        subtitle=f"{ctx.summary_stats['count']} properties evaluated · All values in {ctx.currency}",
        df=ctx.data[pred_cols],
        currency_cols={REQUIRED_PRICE_COLUMN, *INTERVAL_COLUMNS},
        highlight_col=REQUIRED_PRICE_COLUMN,
    )

    # Sheet 3 — Property Details
    ws_details = wb.create_sheet("Property Details")
    detail_cols = ["PropertyID", *ctx.input_columns]
    _write_dataframe_sheet(
        ws_details,
        title="Property Details",
        subtitle="Complete preserved property input attributes",
        df=ctx.data[detail_cols],
    )

    # Sheet 4 — Model Information
    ws_model = wb.create_sheet("Model Information")
    _build_model_information_sheet(ws_model, ctx)

    buffer = BytesIO()
    wb.save(buffer)
    return buffer.getvalue()
