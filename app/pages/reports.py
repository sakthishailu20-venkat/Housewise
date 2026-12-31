"""Module 6: Unified Reports & Document Export Center."""

from __future__ import annotations

import streamlit as st

from app.components import (
    format_usd,
    get_cached_metadata,
    render_disclaimer,
    render_empty_state,
    render_hero,
    render_section_header,
)
from src.predict import get_feature_importance_table
from src.reporting import (
    build_report_dataframe_from_single,
    generate_csv_report,
    generate_excel_report,
    generate_pdf_report,
)


def render_reports_page() -> None:
    metadata = get_cached_metadata()

    render_hero(
        eyebrow="HOUSEWISE | PROPERTY INTELLIGENCE",
        title="Reports & Exports",
        subtitle=(
            "Generate and download publication-ready CSV, multi-sheet Excel, and branded PDF "
            "valuation reports from your session predictions and batch uploads — powered directly "
            "by the HouseWise reporting engine."
        ),
        pills=[
            "Individual & Portfolio Reports",
            "UTF-8 CSV · 4-Sheet Excel · PDF",
        ],
    )

    render_disclaimer(metadata["historical_disclaimer"])

    tab_single, tab_batch = st.tabs(["Individual Property Reports", "Batch Prediction Reports"])

    with tab_single:
        history = st.session_state.get("prediction_history", [])
        if not history:
            render_empty_state(
                "No individual predictions available yet",
                "Open the Intelligent Predictor module and run a property estimate to unlock CSV, Excel, and PDF individual reports.",
            )
        else:
            render_section_header(
                "Export an Individual Valuation Report",
                f"{len(history)} saved session valuation(s) available.",
            )
            labels = [
                f"{h['property_id']} — {h['input']['Neighborhood']} · {format_usd(h['result']['predicted_price_usd'])} ({h['timestamp_utc']})"
                for h in reversed(history)
            ]
            selected_idx = st.selectbox("Select Session Prediction", range(len(labels)), format_func=lambda i: labels[i])
            entry = list(reversed(history))[selected_idx]

            report_df = build_report_dataframe_from_single(
                property_input=entry["input"],
                prediction_result=entry["result"],
                property_id=entry["property_id"],
                timestamp_utc=entry["timestamp_utc"],
            )
            fi_records = get_feature_importance_table(entry["result"]["model_key"]).to_dict(orient="records")
            title = f"Property Valuation — {entry['property_id']}"

            c1, c2, c3 = st.columns(3)
            with c1:
                st.download_button(
                    "Download Individual CSV",
                    data=generate_csv_report(report_df),
                    file_name=f"housewise_{entry['property_id'].lower()}.csv",
                    mime="text/csv",
                    key="rep_ind_csv",
                )
            with c2:
                st.download_button(
                    "Download Individual Excel (.xlsx)",
                    data=generate_excel_report(report_df, report_title=title),
                    file_name=f"housewise_{entry['property_id'].lower()}.xlsx",
                    mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                    key="rep_ind_xlsx",
                )
            with c3:
                st.download_button(
                    "Download Individual PDF",
                    data=generate_pdf_report(
                        report_df,
                        report_title=title,
                        explanation=entry["result"].get("explanation"),
                        feature_importance=fi_records,
                    ),
                    file_name=f"housewise_{entry['property_id'].lower()}.pdf",
                    mime="application/pdf",
                    key="rep_ind_pdf",
                )

    with tab_batch:
        if "latest_batch_report_df" not in st.session_state:
            render_empty_state(
                "No batch predictions available yet",
                "Open the Batch Prediction module, upload a property CSV, and run batch valuation to generate multi-property reports here.",
            )
        else:
            batch_df = st.session_state["latest_batch_report_df"]
            batch_meta = st.session_state["latest_batch_meta"]
            render_section_header(
                "Export Latest Batch Valuation Report",
                f"{len(batch_df)} scored property record(s) from '{batch_meta['filename']}' · Model: {batch_meta['model_name']}.",
            )
            fi_records = get_feature_importance_table(batch_meta["model_key"]).to_dict(orient="records")
            title = "Portfolio Batch Valuation Report"

            b1, b2, b3 = st.columns(3)
            with b1:
                st.download_button(
                    "Download Batch CSV",
                    data=generate_csv_report(batch_df),
                    file_name="housewise_portfolio_report.csv",
                    mime="text/csv",
                    key="rep_batch_csv",
                )
            with b2:
                st.download_button(
                    "Download Batch Excel (.xlsx)",
                    data=generate_excel_report(batch_df, report_title=title),
                    file_name="housewise_portfolio_report.xlsx",
                    mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                    key="rep_batch_xlsx",
                )
            with b3:
                st.download_button(
                    "Download Batch PDF",
                    data=generate_pdf_report(
                        batch_df,
                        report_title=title,
                        feature_importance=fi_records,
                    ),
                    file_name="housewise_portfolio_report.pdf",
                    mime="application/pdf",
                    key="rep_batch_pdf",
                )
