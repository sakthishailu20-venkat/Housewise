"""Module 4: Model Intelligence & Diagnostics."""

from __future__ import annotations

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from app.components import (
    format_usd,
    get_cached_metadata,
    get_cached_metrics,
    render_disclaimer,
    render_hero,
    render_kpi_card,
    render_section_header,
)
from app.styles import AUBERGINE, ROYAL_PURPLE, SOFT_LAVENDER, style_plotly_figure
from src.predict import get_feature_importance_table, get_linear_coefficients_table


def render_intelligence_page() -> None:
    metadata = get_cached_metadata()
    metrics = get_cached_metrics()

    selected_key = metrics["selected_model_key"]
    split = metrics["split_info"]
    cv_results = metrics["cross_validation_results"]
    test_results = metrics["final_test_metrics"]

    render_hero(
        eyebrow="HOUSEWISE | PROPERTY INTELLIGENCE",
        title="Model Intelligence",
        subtitle=(
            "Inspect actual cross-validation comparison results (training set only) alongside "
            "final untouched test-set performance, residual diagnostics, feature importances, "
            "and standardized linear coefficients."
        ),
        pills=[
            "5-Fold Training CV",
            "Untouched Test Split",
            "3 Candidate Models",
        ],
    )

    render_disclaimer(metadata["historical_disclaimer"])

    # Split & selection KPIs
    s1, s2, s3, s4 = st.columns(4)
    with s1:
        render_kpi_card("Selected Model", metrics["selected_model_name"].split(" (")[0], "Lowest 5-fold CV RMSE")
    with s2:
        render_kpi_card("Training Split", f"{split['train_rows']:,} rows", f"{split['cv_folds']}-fold CV performed here")
    with s3:
        render_kpi_card("Untouched Test Split", f"{split['test_rows']:,} rows", "Final evaluation only")
    with s4:
        render_kpi_card("Ridge Alpha", f"{metrics.get('ridge_selected_alpha', '—')}", "Selected inside RidgeCV")

    # Separate CV vs Test Tables
    render_section_header(
        "Cross-Validation Comparison (Model Selection Stage — Training Data Only)",
        f"Selection criterion: {metrics['selection_criterion']}.",
    )
    cv_rows = [
        {
            "Model": res["display_name"],
            "CV MAE (Mean)": res["cv_mae_mean"],
            "CV MAE (Std)": res["cv_mae_std"],
            "CV RMSE (Mean)": res["cv_rmse_mean"],
            "CV RMSE (Std)": res["cv_rmse_std"],
            "CV R² (Mean)": res["cv_r2_mean"],
            "Selected": "Yes" if key == selected_key else "No",
        }
        for key, res in cv_results.items()
    ]
    st.dataframe(
        pd.DataFrame(cv_rows).style.format(
            {
                "CV MAE (Mean)": "${:,.2f}",
                "CV MAE (Std)": "${:,.2f}",
                "CV RMSE (Mean)": "${:,.2f}",
                "CV RMSE (Std)": "${:,.2f}",
                "CV R² (Mean)": "{:.4f}",
            }
        ),
        use_container_width=True,
        hide_index=True,
    )

    render_section_header(
        "Final Untouched Test-Set Evaluation",
        "Test errors were computed once after selection and were never used to tune or calibrate intervals.",
    )
    test_rows = [
        {
            "Model": res["display_name"],
            "Role": res["role"].replace("_", " ").title(),
            "Test MAE": res["mae"],
            "Test RMSE": res["rmse"],
            "Test R²": res["r2"],
        }
        for res in test_results.values()
    ]
    st.dataframe(
        pd.DataFrame(test_rows).style.format(
            {
                "Test MAE": "${:,.2f}",
                "Test RMSE": "${:,.2f}",
                "Test R²": "{:.4f}",
            }
        ),
        use_container_width=True,
        hide_index=True,
    )

    # Diagnostic Viewer
    render_section_header(
        "Interactive Residual & Prediction Diagnostics",
        "Choose a trained model to inspect its untouched test-set diagnostic plots.",
    )
    model_keys = list(metadata["model_display_names"].keys())
    inspect_key = st.selectbox(
        "Inspect Diagnostics For",
        options=model_keys,
        index=model_keys.index(selected_key),
        format_func=lambda k: metadata["model_display_names"][k],
    )

    diag = metrics["diagnostics"][inspect_key]
    y_actual = diag["y_test_actual"]
    y_pred = diag["y_test_predicted"]
    residuals = diag["residuals"]

    d1, d2 = st.columns(2)
    with d1:
        lo = min(min(y_actual), min(y_pred))
        hi = max(max(y_actual), max(y_pred))
        fig_avp = go.Figure()
        fig_avp.add_trace(
            go.Scatter(
                x=y_actual,
                y=y_pred,
                mode="markers",
                marker=dict(color=AUBERGINE, size=6.5, opacity=0.68),
                name="Test Properties",
                hovertemplate="Actual: $%{x:,.0f}<br>Predicted: $%{y:,.0f}<extra></extra>",
            )
        )
        fig_avp.add_trace(
            go.Scatter(
                x=[lo, hi],
                y=[lo, hi],
                mode="lines",
                line=dict(color=SOFT_LAVENDER, dash="dash", width=2),
                name="Ideal y = x",
            )
        )
        fig_avp.update_xaxes(title="Actual Sale Price (USD)", tickprefix="$", tickformat=",.0f")
        fig_avp.update_yaxes(title="Predicted Sale Price (USD)", tickprefix="$", tickformat=",.0f")
        st.plotly_chart(
            style_plotly_figure(fig_avp, "Actual vs. Predicted (Untouched Test Set)", height=350),
            use_container_width=True,
        )

    with d2:
        fig_res = go.Figure()
        fig_res.add_trace(
            go.Scatter(
                x=y_pred,
                y=residuals,
                mode="markers",
                marker=dict(color=ROYAL_PURPLE, size=6.5, opacity=0.68),
                hovertemplate="Predicted: $%{x:,.0f}<br>Residual: $%{y:,.0f}<extra></extra>",
                name="Residuals",
            )
        )
        fig_res.add_hline(y=0, line_dash="dash", line_color=SOFT_LAVENDER, line_width=2)
        fig_res.update_xaxes(title="Predicted Price (USD)", tickprefix="$", tickformat=",.0f")
        fig_res.update_yaxes(title="Residual (Actual − Predicted)", tickprefix="$", tickformat=",.0f")
        st.plotly_chart(
            style_plotly_figure(fig_res, "Residuals vs. Predicted Price", height=350),
            use_container_width=True,
        )

    fig_rhist = px.histogram(
        x=residuals,
        nbins=32,
        color_discrete_sequence=[SOFT_LAVENDER],
        labels={"x": "Residual: Actual − Predicted (USD)", "count": "Properties"},
    )
    fig_rhist.add_vline(x=0, line_dash="dash", line_color=AUBERGINE)
    fig_rhist.update_xaxes(tickprefix="$", tickformat=",.0f")
    st.plotly_chart(
        style_plotly_figure(fig_rhist, "Residual Distribution (Untouched Test Set)", height=300),
        use_container_width=True,
    )

    # Prediction interval summary for inspected model
    pi = metrics["prediction_intervals"][inspect_key]
    st.caption(
        f"**CV-Residual Prediction Interval Calibration ({inspect_key}):** "
        f"Source: {pi['source']} · Residual Mean: {format_usd(pi['residual_mean'], 2)} · "
        f"Residual Std: {format_usd(pi['residual_std'], 2)} · "
        f"80% offsets: [{format_usd(pi['interval_80']['lower_offset'], 0)}, {format_usd(pi['interval_80']['upper_offset'], 0)}] · "
        f"90% offsets: [{format_usd(pi['interval_90']['lower_offset'], 0)}, {format_usd(pi['interval_90']['upper_offset'], 0)}]."
    )

    # Feature Importance vs Linear Coefficients
    render_section_header(
        "Global Feature Importance & Linear Coefficients",
        "Clearly distinguished: tree impurity importance measures split gain, whereas linear coefficients measure USD change per +1 std dev (or category indicator).",
    )
    tab_rf, tab_coef = st.tabs(["Global Feature Importance (Random Forest)", "Standardized Coefficients (Linear / Ridge)"])

    with tab_rf:
        rf_imp = get_feature_importance_table("random_forest")
        fig_imp = px.bar(
            rf_imp.head(14).sort_values("relative_share_pct"),
            x="relative_share_pct",
            y="label",
            orientation="h",
            color_discrete_sequence=[AUBERGINE],
            labels={"relative_share_pct": "Relative Importance (%)", "label": ""},
        )
        st.plotly_chart(
            style_plotly_figure(fig_imp, "Random Forest Global Feature Importances (Impurity-Based)", height=400),
            use_container_width=True,
        )

    with tab_coef:
        lin_key = st.radio(
            "Linear Model",
            options=["linear_regression", "ridge_regression"],
            horizontal=True,
            format_func=lambda k: metadata["model_display_names"][k],
        )
        coef_df = get_linear_coefficients_table(lin_key)
        top_coef = coef_df.head(16).sort_values("coefficient_usd").copy()
        top_coef["Sign"] = top_coef["coefficient_usd"].apply(lambda v: "Positive" if v >= 0 else "Negative")
        fig_coef = px.bar(
            top_coef,
            x="coefficient_usd",
            y="transformed_feature",
            orientation="h",
            color="Sign",
            color_discrete_map={"Positive": AUBERGINE, "Negative": SOFT_LAVENDER},
            labels={"coefficient_usd": "Coefficient (USD)", "transformed_feature": ""},
        )
        fig_coef.update_xaxes(tickprefix="$", tickformat=",.0f")
        fig_coef.add_vline(x=0, line_color="#998CA8")
        st.plotly_chart(
            style_plotly_figure(fig_coef, f"Top 16 Coefficients — {metadata['model_display_names'][lin_key]}", height=440),
            use_container_width=True,
        )
        st.dataframe(coef_df, use_container_width=True, hide_index=True)
