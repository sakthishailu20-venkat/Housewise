"""Module 1: Executive Overview Dashboard."""

from __future__ import annotations

import plotly.express as px
import streamlit as st

from app.components import (
    format_usd,
    get_cached_metadata,
    get_cached_metrics,
    get_cleaned_housing_data,
    render_disclaimer,
    render_hero,
    render_kpi_card,
    render_section_header,
)
from app.styles import AUBERGINE, PALE_LAVENDER, ROYAL_PURPLE, SOFT_LAVENDER, style_plotly_figure
from src.config import TARGET_COLUMN


def render_overview_page() -> None:
    df = get_cleaned_housing_data()
    metadata = get_cached_metadata()
    metrics = get_cached_metrics()

    selected_key = metrics["selected_model_key"]
    selected_name = metrics["selected_model_name"]
    selected_test = metrics["final_test_metrics"][selected_key]
    selected_cv = metrics["cross_validation_results"][selected_key]
    prices = df[TARGET_COLUMN]

    render_hero(
        eyebrow="HOUSEWISE | PROPERTY INTELLIGENCE",
        title="Intelligent House Price Prediction",
        subtitle=(
            "Explore 1,460 historical residential sales from Ames, Iowa (2006–2010), "
            "evaluate market value drivers, and generate explainable valuation estimates "
            "backed by cross-validated machine learning."
        ),
        pills=[
            f"{len(df):,} Historical Sales",
            f"{df['Neighborhood'].nunique()} Neighborhoods",
            f"CV Winner: {selected_name.split(' (')[0]}",
            f"Test R² {selected_test['r2']:.4f}",
        ],
    )

    render_disclaimer(metadata["historical_disclaimer"])

    # Historical Market KPIs
    render_section_header(
        "Historical Dataset Snapshot (2006–2010)",
        f"Source: {metadata['dataset_source']} · All values reported in USD.",
    )
    c1, c2, c3, c4, c5 = st.columns(5)
    with c1:
        render_kpi_card("Records Analyzed", f"{len(df):,}", f"{df['Neighborhood'].nunique()} neighborhoods")
    with c2:
        render_kpi_card("Average Sale Price", format_usd(prices.mean()), "Historical mean")
    with c3:
        render_kpi_card("Median Sale Price", format_usd(prices.median()), "50th percentile")
    with c4:
        render_kpi_card("Minimum Sale Price", format_usd(prices.min()), "Lowest recorded sale")
    with c5:
        render_kpi_card("Maximum Sale Price", format_usd(prices.max()), "Highest recorded sale")

    # Charts Row 1
    st.markdown("<div style='height:0.6rem'></div>", unsafe_allow_html=True)
    col_left, col_right = st.columns(2)

    with col_left:
        fig_dist = px.histogram(
            df,
            x=TARGET_COLUMN,
            nbins=36,
            color_discrete_sequence=[AUBERGINE],
            labels={TARGET_COLUMN: "Sale Price (USD)", "count": "Properties"},
        )
        fig_dist.add_vline(
            x=float(prices.median()),
            line_dash="dash",
            line_color=SOFT_LAVENDER,
            annotation_text=f"Median {format_usd(prices.median())}",
            annotation_position="top right",
            annotation_font=dict(color=AUBERGINE, size=10.5),
        )
        fig_dist.update_layout(bargap=0.06, showlegend=False)
        fig_dist.update_xaxes(tickprefix="$", tickformat=",.0f")
        st.plotly_chart(
            style_plotly_figure(fig_dist, "Historical Sale Price Distribution", height=350),
            use_container_width=True,
        )

    with col_right:
        nb_stats = (
            df.groupby("Neighborhood")[TARGET_COLUMN]
            .agg(["median", "count"])
            .sort_values("median", ascending=True)
            .tail(12)
            .reset_index()
        )
        fig_nb = px.bar(
            nb_stats,
            x="median",
            y="Neighborhood",
            orientation="h",
            color="median",
            color_continuous_scale=[PALE_LAVENDER, SOFT_LAVENDER, ROYAL_PURPLE, AUBERGINE],
            hover_data={"count": True, "median": ":$,.0f"},
            labels={"median": "Median Sale Price (USD)", "Neighborhood": ""},
        )
        fig_nb.update_layout(coloraxis_showscale=False)
        fig_nb.update_xaxes(tickprefix="$", tickformat=",.0f")
        st.plotly_chart(
            style_plotly_figure(fig_nb, "Top 12 Neighborhoods by Median Sale Price", height=350),
            use_container_width=True,
        )

    # Quality & Living Area analysis
    render_section_header(
        "Quality & Living Area Relationship",
        "Above-grade living area and overall material quality are primary historical value drivers.",
    )
    q_left, q_right = st.columns(2)

    with q_left:
        fig_scatter = px.scatter(
            df,
            x="GrLivArea",
            y=TARGET_COLUMN,
            color="OverallQual",
            color_continuous_scale=["#D8CAE8", SOFT_LAVENDER, ROYAL_PURPLE, AUBERGINE],
            opacity=0.72,
            hover_data=["Neighborhood", "YearBuilt", "BedroomAbvGr", "FullBath"],
            labels={
                "GrLivArea": "Above-Grade Living Area (sq ft)",
                TARGET_COLUMN: "Sale Price (USD)",
                "OverallQual": "Quality",
            },
        )
        fig_scatter.update_yaxes(tickprefix="$", tickformat=",.0f")
        fig_scatter.update_xaxes(tickformat=",.0f")
        st.plotly_chart(
            style_plotly_figure(fig_scatter, "Living Area vs. Sale Price (by Quality)", height=350),
            use_container_width=True,
        )

    with q_right:
        qual_stats = (
            df.groupby("OverallQual")[TARGET_COLUMN]
            .agg(["median", "count"])
            .reset_index()
        )
        fig_qual = px.bar(
            qual_stats,
            x="OverallQual",
            y="median",
            color_discrete_sequence=[ROYAL_PURPLE],
            hover_data={"count": True, "median": ":$,.0f"},
            labels={"OverallQual": "Overall Quality Rating (1–10)", "median": "Median Sale Price (USD)"},
        )
        fig_qual.update_yaxes(tickprefix="$", tickformat=",.0f")
        fig_qual.update_xaxes(dtick=1)
        st.plotly_chart(
            style_plotly_figure(fig_qual, "Median Sale Price by Overall Quality", height=350),
            use_container_width=True,
        )

    # Selected Model Performance Scorecards
    render_section_header(
        "Selected Model Performance Summary",
        f"Active model: {selected_name} · Selected strictly by lowest 5-fold CV RMSE on training data.",
    )
    m1, m2, m3, m4 = st.columns(4)
    with m1:
        render_kpi_card("Selected Model", selected_name.split(" ")[0] + " " + selected_name.split(" ")[1], "CV RMSE Winner")
    with m2:
        render_kpi_card("Test R² Score", f"{selected_test['r2']:.4f}", f"CV R²: {selected_cv['cv_r2_mean']:.4f}")
    with m3:
        render_kpi_card("Test MAE", format_usd(selected_test["mae"]), f"CV MAE: {format_usd(selected_cv['cv_mae_mean'])}")
    with m4:
        render_kpi_card("Test RMSE", format_usd(selected_test["rmse"]), f"CV RMSE: {format_usd(selected_cv['cv_rmse_mean'])}")
