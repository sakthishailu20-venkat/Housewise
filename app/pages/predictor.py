"""Module 2: Intelligent Price Predictor with Explainability, What-If & History."""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any

import pandas as pd
import plotly.express as px
import streamlit as st

from app.components import (
    format_usd,
    get_cached_metadata,
    get_cached_metrics,
    render_disclaimer,
    render_empty_state,
    render_hero,
    render_section_header,
    render_valuation_card,
)
from app.styles import AUBERGINE, SOFT_LAVENDER, style_plotly_figure
from src.config import ALL_MODEL_FEATURES, FEATURE_LABELS
from src.predict import get_feature_importance_table, predict_single_property
from src.reporting import (
    build_report_dataframe_from_single,
    generate_csv_report,
    generate_excel_report,
    generate_pdf_report,
)


def _default_input_from_metadata(metadata: dict[str, Any]) -> dict[str, Any]:
    stats = metadata["numeric_stats"]
    modes = metadata["categorical_modes"]
    return {
        "GrLivArea": int(round(stats["GrLivArea"]["median"])),
        "LotArea": int(round(stats["LotArea"]["median"])),
        "OverallQual": int(round(stats["OverallQual"]["median"])),
        "OverallCond": int(round(stats["OverallCond"]["median"])),
        "YearBuilt": int(round(stats["YearBuilt"]["median"])),
        "YearRemodAdd": max(
            int(round(stats["YearBuilt"]["median"])),
            int(round(stats["YearRemodAdd"]["median"])),
        ),
        "TotalBsmtSF": int(round(stats["TotalBsmtSF"]["median"])),
        "BedroomAbvGr": int(round(stats["BedroomAbvGr"]["median"])),
        "FullBath": int(round(stats["FullBath"]["median"])),
        "HalfBath": int(round(stats["HalfBath"]["median"])),
        "TotRmsAbvGrd": int(round(stats["TotRmsAbvGrd"]["median"])),
        "Fireplaces": int(round(stats["Fireplaces"]["median"])),
        "GarageCars": int(round(stats["GarageCars"]["median"])),
        "GarageArea": int(round(stats["GarageArea"]["median"])),
        "Neighborhood": modes["Neighborhood"],
        "HouseStyle": modes["HouseStyle"],
        "KitchenQual": modes["KitchenQual"],
        "ExterQual": modes["ExterQual"],
    }


def _render_explanation_section(result: dict[str, Any]) -> None:
    exp = result.get("explanation")
    if not exp:
        return

    is_companion = "companion_note" in exp
    if is_companion:
        st.info(exp["companion_note"])
        render_section_header(
            "Global Feature Importance (Random Forest) vs. Linear Reference",
            "Tree models report global impurity importance rather than exact additive linear coefficients.",
        )
        tab_fi, tab_lin = st.tabs(["Random Forest Global Importance", "Paired Linear Breakdown (Reference)"])
        with tab_fi:
            fi_df = get_feature_importance_table(result["model_key"]).head(10).sort_values("relative_share_pct")
            fig_fi = px.bar(
                fi_df,
                x="relative_share_pct",
                y="label",
                orientation="h",
                color_discrete_sequence=[AUBERGINE],
                labels={"relative_share_pct": "Relative Importance Share (%)", "label": ""},
            )
            st.plotly_chart(
                style_plotly_figure(fig_fi, "Top 10 Global Feature Influences (Impurity-Based)", height=340),
                use_container_width=True,
            )
        with tab_lin:
            _plot_linear_contributions(exp)
    else:
        render_section_header(
            "Exact Additive Linear Explanation",
            f"Baseline intercept: {format_usd(exp['intercept_usd'], 2)} · Reconciliation error: {format_usd(exp['reconciliation_error_usd'], 4)}",
        )
        st.caption(exp["baseline_note"])
        _plot_linear_contributions(exp)


def _plot_linear_contributions(exp: dict[str, Any]) -> None:
    contribs = pd.DataFrame(exp["contributions"]).head(10).copy()
    contribs["direction"] = contribs["contribution_usd"].apply(
        lambda v: "Increases Estimate" if v >= 0 else "Decreases Estimate"
    )
    contribs = contribs.sort_values("contribution_usd")

    fig = px.bar(
        contribs,
        x="contribution_usd",
        y="label",
        orientation="h",
        color="direction",
        color_discrete_map={
            "Increases Estimate": AUBERGINE,
            "Decreases Estimate": SOFT_LAVENDER,
        },
        labels={"contribution_usd": "Contribution vs. Baseline (USD)", "label": "", "direction": ""},
    )
    fig.update_xaxes(tickprefix="$", tickformat=",.0f")
    fig.add_vline(x=0, line_color="#998CA8", line_width=1)
    st.plotly_chart(
        style_plotly_figure(fig, "Top 10 Feature Contributions to Linear Estimate", height=340),
        use_container_width=True,
    )
    st.caption(
        f"Intercept ({format_usd(exp['intercept_usd'], 2)}) + "
        f"sum of all 18 feature adjustments ({format_usd(exp['contribution_sum_usd'], 2)}) = "
        f"**{format_usd(exp['reconciled_prediction_usd'], 2)}**."
    )


def _render_single_downloads(entry: dict[str, Any]) -> None:
    prop_id = entry["property_id"]
    report_df = build_report_dataframe_from_single(
        property_input=entry["input"],
        prediction_result=entry["result"],
        property_id=prop_id,
        timestamp_utc=entry["timestamp_utc"],
    )
    fi_records = get_feature_importance_table(entry["result"]["model_key"]).to_dict(orient="records")

    csv_bytes = generate_csv_report(report_df)
    xlsx_bytes = generate_excel_report(report_df, report_title=f"Property Valuation — {prop_id}")
    pdf_bytes = generate_pdf_report(
        report_df,
        report_title=f"Property Valuation — {prop_id}",
        explanation=entry["result"].get("explanation"),
        feature_importance=fi_records,
    )

    d1, d2, d3 = st.columns(3)
    with d1:
        st.download_button(
            "Download CSV Report",
            data=csv_bytes,
            file_name=f"housewise_{prop_id.lower()}.csv",
            mime="text/csv",
            key=f"dl_csv_{prop_id}",
        )
    with d2:
        st.download_button(
            "Download Excel Report",
            data=xlsx_bytes,
            file_name=f"housewise_{prop_id.lower()}.xlsx",
            mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
            key=f"dl_xlsx_{prop_id}",
        )
    with d3:
        st.download_button(
            "Download PDF Report",
            data=pdf_bytes,
            file_name=f"housewise_{prop_id.lower()}.pdf",
            mime="application/pdf",
            key=f"dl_pdf_{prop_id}",
        )


def render_predictor_page() -> None:
    metadata = get_cached_metadata()
    metrics = get_cached_metrics()
    defaults = _default_input_from_metadata(metadata)
    cat_opts = metadata["categorical_options"]
    model_names = metadata["model_display_names"]
    selected_default_key = metrics["selected_model_key"]

    render_hero(
        eyebrow="HOUSEWISE | PROPERTY INTELLIGENCE",
        title="Property Price Predictor",
        subtitle=(
            "Configure residential property attributes to compute a validated valuation estimate, "
            "CV-calibrated 80% & 90% uncertainty bands, model-appropriate explanations, "
            "and interactive What-If scenarios."
        ),
        pills=[
            "18 Verified Features",
            "80% & 90% CV Ranges",
            "What-If Simulator",
            "Instant PDF / Excel / CSV",
        ],
    )

    # Model choice
    model_keys = list(model_names.keys())
    default_idx = model_keys.index(selected_default_key) if selected_default_key in model_keys else 0
    active_model_key = st.selectbox(
        "Valuation Model",
        options=model_keys,
        index=default_idx,
        format_func=lambda k: f"{model_names[k]}" + (" — CV Selected" if k == selected_default_key else ""),
        help="Defaults to the model selected by lowest 5-fold cross-validation RMSE on training data.",
    )

    # Property Input Form
    with st.form("hw_predictor_form"):
        st.markdown("#### Size & Space")
        s1, s2, s3, s4 = st.columns(4)
        gr_liv_area = s1.number_input("Living Area Above Grade (sq ft)", min_value=200, max_value=10000, value=defaults["GrLivArea"], step=50)
        lot_area = s2.number_input("Lot Area (sq ft)", min_value=1000, max_value=250000, value=defaults["LotArea"], step=250)
        total_bsmt_sf = s3.number_input("Basement Area (sq ft)", min_value=0, max_value=7000, value=defaults["TotalBsmtSF"], step=50)
        garage_area = s4.number_input("Garage Area (sq ft)", min_value=0, max_value=2000, value=defaults["GarageArea"], step=20)

        st.markdown("#### Rooms, Layout & Garage")
        r1, r2, r3, r4, r5 = st.columns(5)
        bedrooms = r1.number_input("Bedrooms", min_value=0, max_value=12, value=defaults["BedroomAbvGr"], step=1)
        full_bath = r2.number_input("Full Bathrooms", min_value=0, max_value=6, value=defaults["FullBath"], step=1)
        half_bath = r3.number_input("Half Bathrooms", min_value=0, max_value=4, value=defaults["HalfBath"], step=1)
        tot_rooms = r4.number_input("Total Rooms", min_value=1, max_value=20, value=defaults["TotRmsAbvGrd"], step=1)
        garage_cars = r5.number_input("Garage Cars", min_value=0, max_value=6, value=defaults["GarageCars"], step=1)

        st.markdown("#### Quality, Age & Location")
        q1, q2, q3, q4 = st.columns(4)
        overall_qual = q1.slider("Overall Quality (1–10)", 1, 10, defaults["OverallQual"])
        overall_cond = q2.slider("Overall Condition (1–10)", 1, 10, defaults["OverallCond"])
        year_built = q3.number_input("Year Built", min_value=1870, max_value=2026, value=defaults["YearBuilt"], step=1)
        year_remod = q4.number_input("Year Remodeled", min_value=1870, max_value=2026, value=defaults["YearRemodAdd"], step=1)

        l1, l2, l3, l4, l5 = st.columns(5)
        neighborhood = l1.selectbox("Neighborhood", options=cat_opts["Neighborhood"], index=cat_opts["Neighborhood"].index(defaults["Neighborhood"]))
        house_style = l2.selectbox("House Style", options=cat_opts["HouseStyle"], index=cat_opts["HouseStyle"].index(defaults["HouseStyle"]))
        kitchen_qual = l3.selectbox("Kitchen Quality", options=cat_opts["KitchenQual"], index=cat_opts["KitchenQual"].index(defaults["KitchenQual"]), help="Ex=Excellent, Gd=Good, TA=Typical/Average, Fa=Fair")
        exter_qual = l4.selectbox("Exterior Quality", options=cat_opts["ExterQual"], index=cat_opts["ExterQual"].index(defaults["ExterQual"]), help="Ex=Excellent, Gd=Good, TA=Typical/Average, Fa=Fair")
        fireplaces = l5.number_input("Fireplaces", min_value=0, max_value=5, value=defaults["Fireplaces"], step=1)

        submitted = st.form_submit_button("Calculate Property Estimate", use_container_width=True)

    if submitted:
        payload = {
            "LotArea": lot_area,
            "OverallQual": overall_qual,
            "OverallCond": overall_cond,
            "YearBuilt": year_built,
            "YearRemodAdd": year_remod,
            "TotalBsmtSF": total_bsmt_sf,
            "GrLivArea": gr_liv_area,
            "FullBath": full_bath,
            "HalfBath": half_bath,
            "BedroomAbvGr": bedrooms,
            "TotRmsAbvGrd": tot_rooms,
            "Fireplaces": fireplaces,
            "GarageCars": garage_cars,
            "GarageArea": garage_area,
            "Neighborhood": neighborhood,
            "HouseStyle": house_style,
            "KitchenQual": kitchen_qual,
            "ExterQual": exter_qual,
        }
        with st.spinner("Running valuation model and explanation engine..."):
            result = predict_single_property(payload, model_key=active_model_key, include_explanation=True)

        if not result["ok"]:
            for err in result["errors"]:
                st.error(err)
        else:
            history = st.session_state.setdefault("prediction_history", [])
            prop_id = f"PRED-{len(history) + 1:03d}"
            entry = {
                "property_id": prop_id,
                "timestamp_utc": datetime.now(timezone.utc).strftime("%Y-%m-%d %H:%M:%S UTC"),
                "input": payload,
                "result": result,
            }
            history.append(entry)
            st.session_state["latest_prediction"] = entry
            st.success(f"Estimate calculated and saved to session history as {prop_id}.")

    # Show latest prediction
    latest = st.session_state.get("latest_prediction")
    if not latest:
        render_empty_state(
            "No valuation generated yet",
            "Adjust the property characteristics above and select 'Calculate Property Estimate' to view predicted value, uncertainty ranges, explanations, and What-If scenarios.",
        )
        return

    res = latest["result"]
    for warn in res.get("warnings", []):
        st.warning(warn)

    render_valuation_card(
        predicted_price=res["predicted_price_usd"],
        range_80=res["estimated_range_80_usd"],
        range_90=res["estimated_range_90_usd"],
        model_name=res["model_name"],
        subtitle=f"{latest['property_id']} · Estimated Historical Valuation",
    )
    st.caption(res["interval_note"])
    render_disclaimer(res["historical_disclaimer"])

    _render_single_downloads(latest)
    _render_explanation_section(res)

    # Interactive What-If Analysis
    render_section_header(
        "Interactive What-If Analysis",
        "Adjust key property levers below to see the exact impact relative to your current baseline estimate.",
    )
    base_input = latest["input"]
    w1, w2, w3, w4 = st.columns(4)
    what_area = w1.slider(
        "Adjusted Living Area (sq ft)",
        min_value=max(400, int(base_input["GrLivArea"]) - 1200),
        max_value=int(base_input["GrLivArea"]) + 1500,
        value=int(base_input["GrLivArea"]),
        step=50,
    )
    what_qual = w2.slider("Adjusted Overall Quality", 1, 10, int(base_input["OverallQual"]))
    what_garage = w3.slider("Adjusted Garage Cars", 0, 5, int(base_input["GarageCars"]))
    what_kitchen = w4.selectbox(
        "Adjusted Kitchen Quality",
        options=cat_opts["KitchenQual"],
        index=cat_opts["KitchenQual"].index(base_input["KitchenQual"]),
    )

    what_payload = dict(base_input)
    what_payload["GrLivArea"] = what_area
    what_payload["OverallQual"] = what_qual
    what_payload["GarageCars"] = what_garage
    what_payload["KitchenQual"] = what_kitchen

    what_res = predict_single_property(what_payload, model_key=res["model_key"], include_explanation=False)
    if what_res["ok"]:
        delta = what_res["predicted_price_usd"] - res["predicted_price_usd"]
        pct = (delta / res["predicted_price_usd"] * 100.0) if res["predicted_price_usd"] else 0.0
        wc1, wc2, wc3 = st.columns(3)
        wc1.metric("Baseline Estimate", format_usd(res["predicted_price_usd"]))
        wc2.metric("What-If Estimate", format_usd(what_res["predicted_price_usd"]), delta=f"{delta:+,.0f} ({pct:+.1f}%)")
        wc3.metric("What-If 80% Range", f"{format_usd(what_res['estimated_range_80_usd'][0])} – {format_usd(what_res['estimated_range_80_usd'][1])}")

    # Session Prediction History
    history = st.session_state.get("prediction_history", [])
    if history:
        render_section_header(
            "Session Prediction History",
            f"{len(history)} valuation(s) saved during this browser session.",
        )
        hist_rows = [
            {
                "Property ID": h["property_id"],
                "Timestamp (UTC)": h["timestamp_utc"],
                "Neighborhood": h["input"]["Neighborhood"],
                "Living Area": int(h["input"]["GrLivArea"]),
                "Quality": int(h["input"]["OverallQual"]),
                "Model": h["result"]["model_name"],
                "Predicted Price": h["result"]["predicted_price_usd"],
            }
            for h in reversed(history)
        ]
        hist_df = pd.DataFrame(hist_rows)
        st.dataframe(
            hist_df.style.format({"Predicted Price": "${:,.0f}", "Living Area": "{:,.0f}"}),
            use_container_width=True,
            hide_index=True,
        )
        if st.button("Clear Prediction History"):
            st.session_state["prediction_history"] = []
            st.session_state.pop("latest_prediction", None)
            st.rerun()
