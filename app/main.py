"""HouseWise — Intelligent House Price Prediction System (Streamlit entry point)."""

from __future__ import annotations

import sys
from pathlib import Path

import streamlit as st

# Ensure project root is importable when running `streamlit run app/main.py`
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from app.components import artifacts_ready, get_cached_metrics
from app.pages.batch import render_batch_page
from app.pages.explorer import render_explorer_page
from app.pages.intelligence import render_intelligence_page
from app.pages.overview import render_overview_page
from app.pages.predictor import render_predictor_page
from app.pages.reports import render_reports_page
from app.styles import inject_global_styles

NAV_ITEMS = {
    "Overview": render_overview_page,
    "Intelligent Predictor": render_predictor_page,
    "Property Explorer": render_explorer_page,
    "Model Intelligence": render_intelligence_page,
    "Batch Prediction": render_batch_page,
    "Reports": render_reports_page,
}

_BRAND_ICON_SVG = (
    '<svg width="26" height="26" viewBox="0 0 28 28" fill="none" '
    'xmlns="http://www.w3.org/2000/svg" style="flex-shrink:0;display:block;">'
    '<rect width="28" height="28" rx="7" fill="#593A78"/>'
    '<path d="M6.5 14.5L14 8L21.5 14.5" stroke="#FAF8F5" stroke-width="1.8" '
    'stroke-linecap="round" stroke-linejoin="round"/>'
    '<path d="M9 13.5V20.5H19V13.5" stroke="#EAE2F2" stroke-width="1.6" '
    'stroke-linecap="round" stroke-linejoin="round"/>'
    '<circle cx="14" cy="16.8" r="1.6" fill="#A78BC4"/>'
    "</svg>"
)


def main() -> None:
    st.set_page_config(
        page_title="HouseWise — Property Intelligence",
        page_icon="◆",
        layout="wide",
        initial_sidebar_state="expanded",
    )
    inject_global_styles()

    st.session_state.setdefault("prediction_history", [])

    with st.sidebar:
        brand_html = (
            '<div class="hw-brand-wrap">'
            '<div class="hw-brand-eyebrow">HOUSEWISE | PROPERTY INTELLIGENCE</div>'
            f'<div class="hw-brand-mark">{_BRAND_ICON_SVG}'
            '<span class="hw-brand-title">HouseWise</span></div>'
            '<div class="hw-brand-sub">Luxury Valuation &amp; Market Analytics</div>'
            "</div>"
        )
        st.markdown(brand_html, unsafe_allow_html=True)

        selected_page = st.radio(
            "Workspace",
            options=list(NAV_ITEMS.keys()),
            index=0,
            key="hw_nav_selection",
        )

    ready, missing = artifacts_ready()
    if not ready:
        st.error(
            "Required model artifacts are missing. Run `python -m src.train` from the "
            "project root to train and persist the HouseWise ML pipeline."
        )
        st.code("\n".join(missing), language="text")
        st.stop()

    metrics = get_cached_metrics()
    with st.sidebar:
        hist_count = len(st.session_state.get("prediction_history", []))
        sel_name = metrics["selected_model_name"]
        sel_r2 = metrics["final_test_metrics"][metrics["selected_model_key"]]["r2"]
        sel_rmse = metrics["final_test_metrics"][metrics["selected_model_key"]]["rmse"]
        st.markdown(
            f"""
            <div class="hw-sidebar-panel">
                <div class="hw-sidebar-panel-label">Active Valuation Engine</div>
                <div class="hw-sidebar-panel-model">{sel_name}</div>
                <div class="hw-sidebar-stat-row">
                    <span>Test R² Score</span><strong>{sel_r2:.4f}</strong>
                </div>
                <div class="hw-sidebar-stat-row">
                    <span>Test RMSE</span><strong>${sel_rmse:,.0f}</strong>
                </div>
                <div class="hw-sidebar-stat-row">
                    <span>Session Valuations</span><strong>{hist_count}</strong>
                </div>
                <div class="hw-sidebar-footnote">
                    Ames Housing Dataset (2006–2010)<br/>
                    Educational estimates &middot; USD
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    NAV_ITEMS[selected_page]()


if __name__ == "__main__":
    main()
