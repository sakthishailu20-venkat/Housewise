"""Module 5: Batch CSV Prediction & Validation."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from app.components import (
    format_usd,
    get_cached_metadata,
    get_cached_metrics,
    get_cleaned_housing_data,
    render_disclaimer,
    render_empty_state,
    render_hero,
    render_kpi_card,
    render_section_header,
)
from src.config import ALL_MODEL_FEATURES, NUMERIC_FEATURES
from src.predict import get_feature_importance_table, predict_batch_properties
from src.reporting import (
    build_report_dataframe_from_batch,
    generate_csv_report,
    generate_excel_report,
    generate_pdf_report,
)


def _build_template_csv_bytes() -> bytes:
    sample_df = get_cleaned_housing_data()[ALL_MODEL_FEATURES].head(5).copy()
    sample_df.insert(0, "PropertyID", [f"SAMPLE-{i + 1:03d}" for i in range(len(sample_df))])
    return sample_df.to_csv(index=False).encode("utf-8-sig")


def _split_valid_and_rejected_rows(df: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, list[str]]:
    """Separate rows with hard validation errors (negative numeric values) without crashing."""
    missing_cols = [c for c in ALL_MODEL_FEATURES if c not in df.columns]
    if missing_cols:
        return pd.DataFrame(), df.copy(), [f"Missing required column(s): {', '.join(missing_cols)}"]

    invalid_mask = pd.Series(False, index=df.index)
    reasons: list[str] = [""] * len(df)

    for col in NUMERIC_FEATURES:
        coerced = pd.to_numeric(df[col], errors="coerce")
        neg_mask = coerced < 0
        for pos in df.index[neg_mask]:
            invalid_mask.loc[pos] = True
            idx_num = df.index.get_loc(pos)
            reasons[idx_num] = (reasons[idx_num] + f"; {col} cannot be negative").strip("; ")

        if col in {"OverallQual", "OverallCond"}:
            out_range = coerced.notna() & ((coerced < 1) | (coerced > 10))
            for pos in df.index[out_range]:
                invalid_mask.loc[pos] = True
                idx_num = df.index.get_loc(pos)
                reasons[idx_num] = (reasons[idx_num] + f"; {col} must be 1–10").strip("; ")

    valid_df = df.loc[~invalid_mask].copy().reset_index(drop=True)
    rejected_df = df.loc[invalid_mask].copy()
    if not rejected_df.empty:
        rejected_df["RejectionReason"] = [
            reasons[df.index.get_loc(pos)] for pos in rejected_df.index
        ]
        rejected_df = rejected_df.reset_index(drop=True)

    return valid_df, rejected_df, []


def render_batch_page() -> None:
    metadata = get_cached_metadata()
    metrics = get_cached_metrics()
    model_names = metadata["model_display_names"]
    selected_key = metrics["selected_model_key"]

    render_hero(
        eyebrow="HOUSEWISE | PROPERTY INTELLIGENCE",
        title="Batch Prediction",
        subtitle=(
            "Upload a CSV file containing multiple properties to validate schemas, "
            "predict prices with 80% & 90% CV-calibrated uncertainty ranges, "
            "and export complete CSV, Excel, or PDF valuation reports."
        ),
        pills=[
            "Schema & Row Validation",
            "Template CSV Included",
            "Batch CSV / Excel / PDF",
        ],
    )

    render_disclaimer(metadata["historical_disclaimer"])

    # Template download & model selector
    t1, t2 = st.columns([1.4, 1.0])
    with t1:
        model_keys = list(model_names.keys())
        active_model_key = st.selectbox(
            "Batch Valuation Model",
            options=model_keys,
            index=model_keys.index(selected_key),
            format_func=lambda k: f"{model_names[k]}" + (" — CV Selected" if k == selected_key else ""),
        )
    with t2:
        st.markdown("<div style='height:1.65rem'></div>", unsafe_allow_html=True)
        st.download_button(
            "Download Sample CSV Template (5 Properties)",
            data=_build_template_csv_bytes(),
            file_name="housewise_batch_template.csv",
            mime="text/csv",
        )

    uploaded = st.file_uploader(
        "Upload Property CSV File",
        type=["csv"],
        help=f"Required columns ({len(ALL_MODEL_FEATURES)}): {', '.join(ALL_MODEL_FEATURES)}",
    )

    if uploaded is None:
        if "latest_batch_report_df" not in st.session_state:
            render_empty_state(
                "No CSV uploaded yet",
                "Download the sample CSV template above, customize or upload your own property CSV, and HouseWise will validate and score every valid row.",
            )
            return
    else:
        try:
            raw_upload_df = pd.read_csv(uploaded)
        except Exception as exc:
            st.error(f"Could not read the uploaded CSV file: {exc}")
            return

        if raw_upload_df.empty:
            st.error("The uploaded CSV file contains no rows.")
            return

        render_section_header("Uploaded Data Preview", f"{len(raw_upload_df)} row(s) detected in '{uploaded.name}'.")
        st.dataframe(raw_upload_df.head(15), use_container_width=True, hide_index=True)

        valid_df, rejected_df, schema_errors = _split_valid_and_rejected_rows(raw_upload_df)
        if schema_errors:
            for err in schema_errors:
                st.error(err)
            return

        if st.button("Run Batch Valuation", type="primary"):
            if valid_df.empty:
                st.error("All uploaded rows failed validation; no predictions could be generated.")
                if not rejected_df.empty:
                    st.dataframe(rejected_df, use_container_width=True, hide_index=True)
                return

            with st.spinner(f"Scoring {len(valid_df)} valid property record(s)..."):
                batch_res = predict_batch_properties(valid_df, model_key=active_model_key)

            if not batch_res["ok"]:
                for err in batch_res["errors"]:
                    st.error(err)
                return

            report_df = build_report_dataframe_from_batch(batch_res)
            st.session_state["latest_batch_report_df"] = report_df
            st.session_state["latest_batch_meta"] = {
                "filename": uploaded.name,
                "valid_count": len(valid_df),
                "rejected_count": len(rejected_df),
                "rejected_df": rejected_df,
                "warnings": batch_res.get("warnings", []),
                "model_key": batch_res["model_key"],
                "model_name": batch_res["model_name"],
            }
            st.success(f"Batch valuation complete: {len(valid_df)} succeeded, {len(rejected_df)} rejected.")

    # Render latest batch results if available
    if "latest_batch_report_df" not in st.session_state:
        return

    report_df = st.session_state["latest_batch_report_df"]
    meta = st.session_state["latest_batch_meta"]

    for warn in meta.get("warnings", []):
        st.warning(warn)

    k1, k2, k3, k4 = st.columns(4)
    with k1:
        render_kpi_card("Successful Predictions", f"{meta['valid_count']:,}", f"File: {meta['filename']}")
    with k2:
        render_kpi_card("Rejected Rows", f"{meta['rejected_count']:,}", "Validation issues")
    with k3:
        render_kpi_card("Average Predicted Price", format_usd(report_df["PredictedPrice"].mean()))
    with k4:
        render_kpi_card(
            "Price Range",
            f"{format_usd(report_df['PredictedPrice'].min())}",
            f"to {format_usd(report_df['PredictedPrice'].max())}",
        )

    if meta["rejected_count"] > 0 and not meta["rejected_df"].empty:
        with st.expander(f"View {meta['rejected_count']} Rejected Row(s)"):
            st.dataframe(meta["rejected_df"], use_container_width=True, hide_index=True)

    render_section_header("Batch Prediction Results", f"Model: {meta['model_name']} · 80% & 90% CV-calibrated ranges included.")
    preview_cols = [
        c for c in ("PropertyID", "Neighborhood", "GrLivArea", "OverallQual", "PredictedPrice", "EstRange80_Low", "EstRange80_High", "EstRange90_Low", "EstRange90_High")
        if c in report_df.columns
    ]
    st.dataframe(
        report_df[preview_cols].style.format(
            {
                "PredictedPrice": "${:,.2f}",
                "EstRange80_Low": "${:,.2f}",
                "EstRange80_High": "${:,.2f}",
                "EstRange90_Low": "${:,.2f}",
                "EstRange90_High": "${:,.2f}",
                "GrLivArea": "{:,.0f}",
            }
        ),
        use_container_width=True,
        hide_index=True,
    )

    # Batch Export Buttons (reusing Phase 3 reporting engine)
    render_section_header("Export Batch Reports", "Generated directly by the Phase 3 HouseWise reporting engine.")
    fi_records = get_feature_importance_table(meta["model_key"]).to_dict(orient="records")
    csv_bytes = generate_csv_report(report_df)
    xlsx_bytes = generate_excel_report(report_df, report_title="Batch Property Valuation Report")
    pdf_bytes = generate_pdf_report(
        report_df,
        report_title="Batch Property Valuation Report",
        feature_importance=fi_records,
    )

    e1, e2, e3 = st.columns(3)
    with e1:
        st.download_button(
            "Download Batch CSV",
            data=csv_bytes,
            file_name="housewise_batch_predictions.csv",
            mime="text/csv",
        )
    with e2:
        st.download_button(
            "Download Batch Excel (.xlsx)",
            data=xlsx_bytes,
            file_name="housewise_batch_predictions.xlsx",
            mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
        )
    with e3:
        st.download_button(
            "Download Batch PDF Report",
            data=pdf_bytes,
            file_name="housewise_batch_predictions.pdf",
            mime="application/pdf",
        )
