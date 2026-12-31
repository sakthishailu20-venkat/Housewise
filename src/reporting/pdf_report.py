"""Premium multi-page PDF property analytics report generator (ReportLab)."""

from __future__ import annotations

from datetime import datetime
from io import BytesIO
from typing import Any
from xml.sax.saxutils import escape

import pandas as pd
from reportlab.lib import colors
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import inch
from reportlab.pdfgen import canvas
from reportlab.platypus import (
    HRFlowable,
    KeepTogether,
    PageBreak,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)

from src.reporting.data_prep import (
    REQUIRED_PRICE_COLUMN,
    ReportContext,
    get_display_label,
    validate_and_normalize_report_data,
)

# Deep plum, lavender & ivory palette
PLUM_DARK = colors.HexColor("#2D1B3D")
PLUM_MID = colors.HexColor("#4A2E66")
LAVENDER_ACCENT = colors.HexColor("#8B6FB0")
LAVENDER_SOFT = colors.HexColor("#EDE7F6")
LAVENDER_ROW = colors.HexColor("#F6F3FA")
IVORY_BG = colors.HexColor("#FAF8F5")
BORDER_COLOR = colors.HexColor("#D5CBE2")
TEXT_DARK = colors.HexColor("#2C2630")
TEXT_MUTED = colors.HexColor("#61566B")
WHITE = colors.white


class _NumberedCanvas(canvas.Canvas):
    """Two-pass canvas adding consistent headers, footers, and 'Page X of Y'."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._saved_page_states: list[dict[str, Any]] = []

    def showPage(self):
        self._saved_page_states.append(dict(self.__dict__))
        self._startPage()

    def save(self):
        total_pages = len(self._saved_page_states)
        for state in self._saved_page_states:
            self.__dict__.update(state)
            self._draw_chrome(total_pages)
            super().showPage()
        super().save()

    def _draw_chrome(self, total_pages: int) -> None:
        page_num = self._pageNumber
        width, height = letter

        self.saveState()
        # Subtle running header on pages 2+
        if page_num > 1:
            self.setStrokeColor(BORDER_COLOR)
            self.setLineWidth(0.6)
            self.line(0.65 * inch, height - 0.52 * inch, width - 0.65 * inch, height - 0.52 * inch)
            self.setFont("Helvetica-Bold", 8)
            self.setFillColor(PLUM_MID)
            self.drawString(0.65 * inch, height - 0.45 * inch, "HOUSEWISE")
            self.setFont("Helvetica", 8)
            self.setFillColor(TEXT_MUTED)
            self.drawRightString(
                width - 0.65 * inch,
                height - 0.45 * inch,
                "Intelligent Property Valuation Report",
            )

        # Running footer on every page
        self.setStrokeColor(BORDER_COLOR)
        self.setLineWidth(0.6)
        self.line(0.65 * inch, 0.55 * inch, width - 0.65 * inch, 0.55 * inch)
        self.setFont("Helvetica", 7.5)
        self.setFillColor(TEXT_MUTED)
        self.drawString(
            0.65 * inch,
            0.37 * inch,
            "Educational estimate based on historical Ames Housing data (2006–2010) · USD",
        )
        self.drawRightString(
            width - 0.65 * inch,
            0.37 * inch,
            f"Page {page_num} of {total_pages}",
        )
        self.restoreState()


def _styles() -> dict[str, ParagraphStyle]:
    base = getSampleStyleSheet()
    return {
        "brand": ParagraphStyle(
            "HWBrand",
            parent=base["Normal"],
            fontName="Helvetica-Bold",
            fontSize=10,
            textColor=colors.HexColor("#DCD0EC"),
            leading=12,
        ),
        "cover_title": ParagraphStyle(
            "HWCoverTitle",
            parent=base["Title"],
            fontName="Helvetica-Bold",
            fontSize=22,
            textColor=WHITE,
            alignment=0,
            leading=26,
            spaceAfter=6,
        ),
        "cover_sub": ParagraphStyle(
            "HWCoverSub",
            parent=base["Normal"],
            fontName="Helvetica",
            fontSize=10,
            textColor=colors.HexColor("#EAE2F4"),
            leading=14,
        ),
        "h2": ParagraphStyle(
            "HWH2",
            parent=base["Heading2"],
            fontName="Helvetica-Bold",
            fontSize=13,
            textColor=PLUM_DARK,
            spaceBefore=14,
            spaceAfter=6,
            keepWithNext=True,
        ),
        "body": ParagraphStyle(
            "HWBody",
            parent=base["Normal"],
            fontName="Helvetica",
            fontSize=9,
            textColor=TEXT_DARK,
            leading=13,
        ),
        "small": ParagraphStyle(
            "HWSmall",
            parent=base["Normal"],
            fontName="Helvetica",
            fontSize=7.8,
            textColor=TEXT_MUTED,
            leading=10.5,
        ),
        "kpi_label": ParagraphStyle(
            "HWKpiLabel",
            parent=base["Normal"],
            fontName="Helvetica-Bold",
            fontSize=7.2,
            textColor=TEXT_MUTED,
            leading=9,
        ),
        "kpi_value": ParagraphStyle(
            "HWKpiValue",
            parent=base["Normal"],
            fontName="Helvetica-Bold",
            fontSize=13,
            textColor=PLUM_DARK,
            leading=16,
        ),
        "disclaimer": ParagraphStyle(
            "HWDisclaimer",
            parent=base["Normal"],
            fontName="Helvetica-Oblique",
            fontSize=8.3,
            textColor=TEXT_DARK,
            leading=12,
        ),
        "table_cell": ParagraphStyle(
            "HWTableCell",
            parent=base["Normal"],
            fontName="Helvetica",
            fontSize=7.6,
            textColor=TEXT_DARK,
            leading=9.6,
        ),
        "table_hdr": ParagraphStyle(
            "HWTableHdr",
            parent=base["Normal"],
            fontName="Helvetica-Bold",
            fontSize=7.6,
            textColor=WHITE,
            leading=9.6,
        ),
    }


def _build_kpi_row(stats: dict[str, Any], st: dict[str, ParagraphStyle], content_width: float) -> Table:
    cards = [
        ("PROPERTIES", f"{stats['count']:,}"),
        ("AVERAGE ESTIMATE", f"${stats['mean_price']:,.0f}"),
        ("LOWEST ESTIMATE", f"${stats['min_price']:,.0f}"),
        ("HIGHEST ESTIMATE", f"${stats['max_price']:,.0f}"),
    ]
    cells = [
        [Paragraph(label, st["kpi_label"]), Paragraph(value, st["kpi_value"])]
        for label, value in cards
    ]
    card_w = content_width / 4.0
    tbl = Table([cells], colWidths=[card_w] * 4)
    tbl.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, -1), IVORY_BG),
                ("BOX", (0, 0), (-1, -1), 0.75, BORDER_COLOR),
                ("INNERGRID", (0, 0), (-1, -1), 0.75, BORDER_COLOR),
                ("LINEABOVE", (0, 0), (-1, 0), 2.5, LAVENDER_ACCENT),
                ("TOPPADDING", (0, 0), (-1, -1), 9),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 9),
                ("LEFTPADDING", (0, 0), (-1, -1), 10),
                ("RIGHTPADDING", (0, 0), (-1, -1), 10),
                ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
            ]
        )
    )
    return tbl


def _build_single_property_section(
    ctx: ReportContext,
    st: dict[str, ParagraphStyle],
    content_width: float,
) -> list[Any]:
    row = ctx.data.iloc[0]
    elements: list[Any] = []

    val_data = [
        [
            Paragraph("Metric", st["table_hdr"]),
            Paragraph("Value (USD)", st["table_hdr"]),
            Paragraph("Interpretation", st["table_hdr"]),
        ],
        [
            Paragraph("Predicted Selling Price", st["table_cell"]),
            Paragraph(f"<b>${float(row[REQUIRED_PRICE_COLUMN]):,.2f}</b>", st["table_cell"]),
            Paragraph("Point estimate from the trained model", st["table_cell"]),
        ],
        [
            Paragraph("80% Estimated Range", st["table_cell"]),
            Paragraph(
                f"${float(row['EstRange80_Low']):,.2f} – ${float(row['EstRange80_High']):,.2f}",
                st["table_cell"],
            ),
            Paragraph("Historical 5-fold CV residual band (10th–90th pct)", st["table_cell"]),
        ],
        [
            Paragraph("90% Estimated Range", st["table_cell"]),
            Paragraph(
                f"${float(row['EstRange90_Low']):,.2f} – ${float(row['EstRange90_High']):,.2f}",
                st["table_cell"],
            ),
            Paragraph("Wider historical CV residual band (5th–95th pct)", st["table_cell"]),
        ],
    ]
    val_tbl = Table(val_data, colWidths=[content_width * 0.28, content_width * 0.34, content_width * 0.38])
    val_tbl.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), PLUM_MID),
                ("ROWBACKGROUNDS", (0, 1), (-1, -1), [WHITE, LAVENDER_ROW]),
                ("GRID", (0, 0), (-1, -1), 0.5, BORDER_COLOR),
                ("TOPPADDING", (0, 0), (-1, -1), 6),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 6),
                ("LEFTPADDING", (0, 0), (-1, -1), 8),
                ("RIGHTPADDING", (0, 0), (-1, -1), 8),
            ]
        )
    )
    elements.append(val_tbl)
    elements.append(Spacer(1, 10))

    # Two-column paired attribute grid
    attr_pairs: list[list[Any]] = [
        [
            Paragraph("Attribute", st["table_hdr"]),
            Paragraph("Value", st["table_hdr"]),
            Paragraph("Attribute", st["table_hdr"]),
            Paragraph("Value", st["table_hdr"]),
        ]
    ]
    cols = ctx.input_columns
    for i in range(0, len(cols), 2):
        left_col = cols[i]
        left_val = "" if pd.isna(row[left_col]) else str(row[left_col])
        if i + 1 < len(cols):
            right_col = cols[i + 1]
            right_lbl = escape(get_display_label(right_col))
            right_val = "" if pd.isna(row[right_col]) else str(row[right_col])
        else:
            right_lbl, right_val = "", ""
        attr_pairs.append(
            [
                Paragraph(escape(get_display_label(left_col)), st["table_cell"]),
                Paragraph(escape(left_val), st["table_cell"]),
                Paragraph(right_lbl, st["table_cell"]),
                Paragraph(escape(right_val), st["table_cell"]),
            ]
        )

    attr_tbl = Table(
        attr_pairs,
        colWidths=[content_width * 0.30, content_width * 0.20, content_width * 0.30, content_width * 0.20],
        repeatRows=1,
    )
    attr_tbl.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), PLUM_MID),
                ("ROWBACKGROUNDS", (0, 1), (-1, -1), [WHITE, LAVENDER_ROW]),
                ("GRID", (0, 0), (-1, -1), 0.45, BORDER_COLOR),
                ("TOPPADDING", (0, 0), (-1, -1), 4.5),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 4.5),
                ("LEFTPADDING", (0, 0), (-1, -1), 6),
                ("RIGHTPADDING", (0, 0), (-1, -1), 6),
            ]
        )
    )
    elements.append(attr_tbl)

    # Optional additive linear explanation breakdown
    if ctx.explanation and ctx.explanation.get("contributions"):
        elements.append(Spacer(1, 10))
        note = ctx.explanation.get("companion_note") or ctx.explanation.get("baseline_note", "")
        elements.append(Paragraph("<b>Directional Feature Contribution Breakdown</b>", st["body"]))
        if note:
            elements.append(Paragraph(escape(note), st["small"]))
            elements.append(Spacer(1, 4))

        top_items = ctx.explanation["contributions"][:8]
        exp_rows = [
            [
                Paragraph("Feature", st["table_hdr"]),
                Paragraph("Input", st["table_hdr"]),
                Paragraph("Contribution (USD)", st["table_hdr"]),
            ],
            [
                Paragraph("Model Baseline Intercept", st["table_cell"]),
                Paragraph("—", st["table_cell"]),
                Paragraph(f"${float(ctx.explanation['intercept_usd']):,.2f}", st["table_cell"]),
            ],
        ]
        for item in top_items:
            val_usd = float(item["contribution_usd"])
            sign = "+" if val_usd >= 0 else "−"
            exp_rows.append(
                [
                    Paragraph(escape(str(item["label"])), st["table_cell"]),
                    Paragraph(escape(str(item["input_value"])), st["table_cell"]),
                    Paragraph(f"{sign}${abs(val_usd):,.2f}", st["table_cell"]),
                ]
            )
        exp_tbl = Table(exp_rows, colWidths=[content_width * 0.48, content_width * 0.24, content_width * 0.28])
        exp_tbl.setStyle(
            TableStyle(
                [
                    ("BACKGROUND", (0, 0), (-1, 0), PLUM_DARK),
                    ("ROWBACKGROUNDS", (0, 1), (-1, -1), [LAVENDER_SOFT, WHITE]),
                    ("GRID", (0, 0), (-1, -1), 0.45, BORDER_COLOR),
                    ("TOPPADDING", (0, 0), (-1, -1), 4),
                    ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
                    ("LEFTPADDING", (0, 0), (-1, -1), 6),
                    ("RIGHTPADDING", (0, 0), (-1, -1), 6),
                ]
            )
        )
        elements.append(exp_tbl)

    return elements


def _build_multi_property_section(
    ctx: ReportContext,
    st: dict[str, ParagraphStyle],
    content_width: float,
) -> list[Any]:
    headers = [
        Paragraph("Property ID", st["table_hdr"]),
        Paragraph("Neighborhood", st["table_hdr"]),
        Paragraph("Living Area", st["table_hdr"]),
        Paragraph("Qual", st["table_hdr"]),
        Paragraph("Predicted Price", st["table_hdr"]),
        Paragraph("80% Est. Range", st["table_hdr"]),
        Paragraph("90% Est. Range", st["table_hdr"]),
    ]
    rows = [headers]
    for _, r in ctx.data.iterrows():
        nb = escape(str(r["Neighborhood"])) if "Neighborhood" in r.index and pd.notna(r["Neighborhood"]) else "—"
        area = f"{float(r['GrLivArea']):,.0f}" if "GrLivArea" in r.index and pd.notna(r["GrLivArea"]) else "—"
        qual = f"{int(round(float(r['OverallQual'])))}" if "OverallQual" in r.index and pd.notna(r["OverallQual"]) else "—"
        rows.append(
            [
                Paragraph(escape(str(r["PropertyID"])), st["table_cell"]),
                Paragraph(nb, st["table_cell"]),
                Paragraph(area, st["table_cell"]),
                Paragraph(qual, st["table_cell"]),
                Paragraph(f"<b>${float(r[REQUIRED_PRICE_COLUMN]):,.0f}</b>", st["table_cell"]),
                Paragraph(f"${float(r['EstRange80_Low']):,.0f}–${float(r['EstRange80_High']):,.0f}", st["table_cell"]),
                Paragraph(f"${float(r['EstRange90_Low']):,.0f}–${float(r['EstRange90_High']):,.0f}", st["table_cell"]),
            ]
        )

    widths = [
        content_width * 0.12,
        content_width * 0.14,
        content_width * 0.10,
        content_width * 0.06,
        content_width * 0.15,
        content_width * 0.215,
        content_width * 0.215,
    ]
    tbl = Table(rows, colWidths=widths, repeatRows=1)
    tbl.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), PLUM_MID),
                ("ROWBACKGROUNDS", (0, 1), (-1, -1), [WHITE, LAVENDER_ROW]),
                ("GRID", (0, 0), (-1, -1), 0.45, BORDER_COLOR),
                ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                ("TOPPADDING", (0, 0), (-1, -1), 4.5),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 4.5),
                ("LEFTPADDING", (0, 0), (-1, -1), 5),
                ("RIGHTPADDING", (0, 0), (-1, -1), 5),
            ]
        )
    )
    return [tbl]


def generate_pdf_report(
    df: pd.DataFrame,
    report_title: str = "Property Valuation Report",
    model_key: str | None = None,
    metadata: dict[str, Any] | None = None,
    metrics: dict[str, Any] | None = None,
    generated_at: datetime | str | None = None,
    explanation: dict[str, Any] | None = None,
    feature_importance: list[dict[str, Any]] | None = None,
) -> bytes:
    """Generate a multi-page, publication-quality PDF analytics report as bytes."""
    ctx = validate_and_normalize_report_data(
        df=df,
        report_title=report_title,
        model_key=model_key,
        metadata=metadata,
        metrics=metrics,
        generated_at=generated_at,
        explanation=explanation,
        feature_importance=feature_importance,
    )

    buffer = BytesIO()
    margin = 0.65 * inch
    doc = SimpleDocTemplate(
        buffer,
        pagesize=letter,
        leftMargin=margin,
        rightMargin=margin,
        topMargin=0.72 * inch,
        bottomMargin=0.72 * inch,
        title=f"HouseWise — {ctx.report_title}",
        author="HouseWise Analytics",
    )
    content_width = letter[0] - 2 * margin
    st = _styles()
    story: list[Any] = []

    # Cover / Header Banner
    banner_content = [
        [Paragraph("HOUSEWISE  ·  INTELLIGENT PROPERTY VALUATION", st["brand"])],
        [Paragraph(escape(ctx.report_title), st["cover_title"])],
        [
            Paragraph(
                f"Generated: {escape(ctx.generated_at_utc)} &nbsp;|&nbsp; "
                f"Model: {escape(ctx.model_name)} &nbsp;|&nbsp; "
                f"Scope: {ctx.summary_stats['count']} {'Property' if ctx.summary_stats['count'] == 1 else 'Properties'} ({ctx.currency})",
                st["cover_sub"],
            )
        ],
    ]
    banner = Table(banner_content, colWidths=[content_width])
    banner.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, -1), PLUM_DARK),
                ("TOPPADDING", (0, 0), (0, 0), 16),
                ("BOTTOMPADDING", (0, -1), (0, -1), 16),
                ("LEFTPADDING", (0, 0), (-1, -1), 18),
                ("RIGHTPADDING", (0, 0), (-1, -1), 18),
                ("LINEBELOW", (0, -1), (-1, -1), 4, LAVENDER_ACCENT),
            ]
        )
    )
    story.append(banner)
    story.append(Spacer(1, 12))

    story.append(
        Paragraph(
            "This analytics report summarizes model-estimated residential property values, "
            "statistically calibrated uncertainty ranges, and supporting evaluation metrics "
            "generated by the HouseWise machine learning pipeline.",
            st["body"],
        )
    )
    story.append(Spacer(1, 10))
    story.append(_build_kpi_row(ctx.summary_stats, st, content_width))

    # Executive Summary
    story.append(Paragraph("Executive Summary", st["h2"]))
    for insight in ctx.insights:
        story.append(Paragraph(f"• {escape(insight)}", st["body"]))
        story.append(Spacer(1, 3))

    # Property Prediction Details
    story.append(Paragraph("Property Prediction Details", st["h2"]))
    if ctx.summary_stats["count"] == 1:
        story.extend(_build_single_property_section(ctx, st, content_width))
    else:
        story.extend(_build_multi_property_section(ctx, st, content_width))

    # Model Insights on clean page break for multi-property reports
    if ctx.summary_stats["count"] > 1:
        story.append(PageBreak())
    else:
        story.append(Spacer(1, 12))

    story.append(Paragraph("Model Insights & Evaluation", st["h2"]))
    split = ctx.metrics.get("split_info", {})
    story.append(
        Paragraph(
            f"<b>Active Model:</b> {escape(ctx.model_name)} &nbsp;|&nbsp; "
            f"<b>Selection Criterion:</b> {escape(str(ctx.metrics.get('selection_criterion', 'CV RMSE')))} &nbsp;|&nbsp; "
            f"<b>Split:</b> {split.get('train_rows', '—')} train / {split.get('test_rows', '—')} untouched test "
            f"({split.get('cv_folds', 5)}-fold CV).",
            st["body"],
        )
    )
    story.append(Spacer(1, 6))

    eval_rows = [
        [
            Paragraph("Model", st["table_hdr"]),
            Paragraph("CV MAE", st["table_hdr"]),
            Paragraph("CV RMSE", st["table_hdr"]),
            Paragraph("CV R²", st["table_hdr"]),
            Paragraph("Test MAE", st["table_hdr"]),
            Paragraph("Test RMSE", st["table_hdr"]),
            Paragraph("Test R²", st["table_hdr"]),
        ]
    ]
    cv_map = ctx.metrics.get("cross_validation_results", {})
    test_map = ctx.metrics.get("final_test_metrics", {})
    for key, cv_res in cv_map.items():
        t_res = test_map.get(key, {})
        eval_rows.append(
            [
                Paragraph(escape(str(cv_res.get("display_name", key))), st["table_cell"]),
                Paragraph(f"${float(cv_res.get('cv_mae_mean', 0)):,.0f}", st["table_cell"]),
                Paragraph(f"${float(cv_res.get('cv_rmse_mean', 0)):,.0f}", st["table_cell"]),
                Paragraph(f"{float(cv_res.get('cv_r2_mean', 0)):.4f}", st["table_cell"]),
                Paragraph(f"${float(t_res.get('mae', 0)):,.0f}", st["table_cell"]),
                Paragraph(f"${float(t_res.get('rmse', 0)):,.0f}", st["table_cell"]),
                Paragraph(f"{float(t_res.get('r2', 0)):.4f}", st["table_cell"]),
            ]
        )

    eval_tbl = Table(
        eval_rows,
        colWidths=[
            content_width * 0.28,
            content_width * 0.12,
            content_width * 0.12,
            content_width * 0.10,
            content_width * 0.13,
            content_width * 0.13,
            content_width * 0.12,
        ],
        repeatRows=1,
    )
    eval_tbl.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), PLUM_MID),
                ("ROWBACKGROUNDS", (0, 1), (-1, -1), [WHITE, LAVENDER_ROW]),
                ("GRID", (0, 0), (-1, -1), 0.45, BORDER_COLOR),
                ("TOPPADDING", (0, 0), (-1, -1), 5),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
                ("LEFTPADDING", (0, 0), (-1, -1), 5),
                ("RIGHTPADDING", (0, 0), (-1, -1), 5),
            ]
        )
    )
    story.append(eval_tbl)
    story.append(Spacer(1, 8))

    # Prediction uncertainty note
    interval_info = ctx.metrics.get("prediction_intervals", {}).get(ctx.model_key, {})
    if interval_info:
        story.append(
            Paragraph(
                f"<b>Prediction Uncertainty:</b> {escape(str(interval_info.get('note', '')))} "
                f"(Calibrated on out-of-fold 5-fold CV training residuals; "
                f"residual std dev: ${float(interval_info.get('residual_std', 0)):,.2f}.)",
                st["small"],
            )
        )
        story.append(Spacer(1, 8))

    # Optional global feature importance table
    if ctx.feature_importance:
        story.append(Paragraph("Top Global Feature Influences", st["h2"]))
        fi_rows = [
            [
                Paragraph("Feature", st["table_hdr"]),
                Paragraph("Relative Share", st["table_hdr"]),
                Paragraph("Metric Type", st["table_hdr"]),
            ]
        ]
        for item in ctx.feature_importance[:8]:
            fi_rows.append(
                [
                    Paragraph(escape(str(item.get("label", item.get("feature", "")))), st["table_cell"]),
                    Paragraph(f"{float(item.get('relative_share_pct', 0)):.1f}%", st["table_cell"]),
                    Paragraph(escape(str(item.get("metric_type", ""))), st["table_cell"]),
                ]
            )
        fi_tbl = Table(fi_rows, colWidths=[content_width * 0.44, content_width * 0.20, content_width * 0.36])
        fi_tbl.setStyle(
            TableStyle(
                [
                    ("BACKGROUND", (0, 0), (-1, 0), PLUM_MID),
                    ("ROWBACKGROUNDS", (0, 1), (-1, -1), [WHITE, LAVENDER_ROW]),
                    ("GRID", (0, 0), (-1, -1), 0.45, BORDER_COLOR),
                    ("TOPPADDING", (0, 0), (-1, -1), 4.5),
                    ("BOTTOMPADDING", (0, 0), (-1, -1), 4.5),
                    ("LEFTPADDING", (0, 0), (-1, -1), 6),
                    ("RIGHTPADDING", (0, 0), (-1, -1), 6),
                ]
            )
        )
        story.append(fi_tbl)
        story.append(Spacer(1, 10))

    # Historical Disclaimer Callout
    disclaimer_box = KeepTogether(
        [
            HRFlowable(width="100%", thickness=0.8, color=BORDER_COLOR, spaceBefore=6, spaceAfter=8),
            Table(
                [
                    [
                        Paragraph(
                            "<b>IMPORTANT HISTORICAL DATASET DISCLAIMER</b><br/>"
                            "This report uses a machine learning model trained on the historical "
                            "<b>Ames Housing dataset (residential sales from 2006–2010 in Ames, Iowa, USA)</b>. "
                            "All estimates are strictly <b>educational</b> and do <b>not</b> represent current "
                            "real-estate market valuations, financial advice, formal appraisals, or guaranteed "
                            "selling prices.",
                            st["disclaimer"],
                        )
                    ]
                ],
                colWidths=[content_width],
                style=TableStyle(
                    [
                        ("BACKGROUND", (0, 0), (-1, -1), IVORY_BG),
                        ("BOX", (0, 0), (-1, -1), 0.8, BORDER_COLOR),
                        ("LINEBEFORE", (0, 0), (0, -1), 3.5, PLUM_DARK),
                        ("TOPPADDING", (0, 0), (-1, -1), 9),
                        ("BOTTOMPADDING", (0, 0), (-1, -1), 9),
                        ("LEFTPADDING", (0, 0), (-1, -1), 12),
                        ("RIGHTPADDING", (0, 0), (-1, -1), 12),
                    ]
                ),
            ),
        ]
    )
    story.append(disclaimer_box)

    doc.build(story, canvasmaker=_NumberedCanvas)
    return buffer.getvalue()
