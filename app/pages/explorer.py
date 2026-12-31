"""Module 3: Property Explorer & Two-Property Comparison."""

from __future__ import annotations

import pandas as pd
import plotly.express as px
import streamlit as st

from app.components import (
    format_usd,
    get_cached_metadata,
    get_cleaned_housing_data,
    render_disclaimer,
    render_empty_state,
    render_hero,
    render_kpi_card,
    render_section_header,
)
from app.styles import AUBERGINE, SOFT_LAVENDER, style_plotly_figure
from src.config import ALL_MODEL_FEATURES, FEATURE_LABELS, ID_COLUMN, TARGET_COLUMN


def _build_comparison_table(label_a: str, prop_a: dict, price_a: float, label_b: str, prop_b: dict, price_b: float) -> pd.DataFrame:
    rows = [
        {
            "Attribute": "Price (Historical / Predicted)",
            label_a: format_usd(price_a),
            label_b: format_usd(price_b),
            "Difference (A − B)": format_usd(price_a - price_b),
        }
    ]
    for col in ALL_MODEL_FEATURES:
        va = prop_a.get(col)
        vb = prop_b.get(col)
        if isinstance(va, (int, float)) and isinstance(vb, (int, float)) and col not in {"YearBuilt", "YearRemodAdd"}:
            diff_str = f"{va - vb:+,.0f}"
            va_str = f"{va:,.0f}"
            vb_str = f"{vb:,.0f}"
        elif isinstance(va, (int, float)) and isinstance(vb, (int, float)):
            diff_str = f"{int(va) - int(vb):+d} yrs"
            va_str = f"{int(va)}"
            vb_str = f"{int(vb)}"
        else:
            diff_str = "Same" if str(va) == str(vb) else "Different"
            va_str = str(va)
            vb_str = str(vb)

        rows.append(
            {
                "Attribute": FEATURE_LABELS.get(col, col),
                label_a: va_str,
                label_b: vb_str,
                "Difference (A − B)": diff_str,
            }
        )
    return pd.DataFrame(rows)


def render_explorer_page() -> None:
    df = get_cleaned_housing_data()
    metadata = get_cached_metadata()

    render_hero(
        eyebrow="HOUSEWISE | PROPERTY INTELLIGENCE",
        title="Property Explorer",
        subtitle=(
            "Search and filter genuine Ames Housing records (2006–2010), analyze neighborhood "
            "and quality dynamics, and compare any two historical or predicted properties side by side."
        ),
        pills=[
            f"{len(df):,} Searchable Sales",
            "Multi-Criteria Filters",
            "2-Property Comparison",
        ],
    )

    render_disclaimer(metadata["historical_disclaimer"])

    # Filter bar
    with st.expander("Search & Filter Controls", expanded=True):
        f1, f2, f3, f4 = st.columns(4)
        all_nbs = sorted(df["Neighborhood"].dropna().unique().tolist())
        sel_nbs = f1.multiselect("Neighborhoods", options=all_nbs, default=[])

        min_p, max_p = int(df[TARGET_COLUMN].min()), int(df[TARGET_COLUMN].max())
        price_range = f2.slider("Sale Price Range (USD)", min_p, max_p, (min_p, max_p), step=5000)

        min_a, max_a = int(df["GrLivArea"].min()), int(df["GrLivArea"].max())
        area_range = f3.slider("Living Area (sq ft)", min_a, max_a, (min_a, max_a), step=100)

        qual_range = f4.slider("Overall Quality", 1, 10, (1, 10))

        search_q = st.text_input("Search by Property ID, Neighborhood, or House Style", placeholder="e.g. CollgCr, 2Story, or 15")

    filtered = df[
        df[TARGET_COLUMN].between(price_range[0], price_range[1])
        & df["GrLivArea"].between(area_range[0], area_range[1])
        & df["OverallQual"].between(qual_range[0], qual_range[1])
    ].copy()
    if sel_nbs:
        filtered = filtered[filtered["Neighborhood"].isin(sel_nbs)]
    if search_q.strip():
        q = search_q.strip().lower()
        filtered = filtered[
            filtered[ID_COLUMN].astype(str).str.lower().str.contains(q)
            | filtered["Neighborhood"].astype(str).str.lower().str.contains(q)
            | filtered["HouseStyle"].astype(str).str.lower().str.contains(q)
        ]

    if filtered.empty:
        render_empty_state(
            "No properties match the current filters",
            "Relax one or more price, area, quality, or neighborhood filters to view historical records.",
        )
        return

    # KPI strip
    k1, k2, k3, k4 = st.columns(4)
    with k1:
        render_kpi_card("Matching Properties", f"{len(filtered):,}", f"of {len(df):,} total records")
    with k2:
        render_kpi_card("Average Price", format_usd(filtered[TARGET_COLUMN].mean()))
    with k3:
        render_kpi_card("Median Living Area", f"{filtered['GrLivArea'].median():,.0f} sq ft")
    with k4:
        render_kpi_card("Average Quality", f"{filtered['OverallQual'].mean():.1f} / 10")

    # Charts
    st.markdown("<div style='height:0.5rem'></div>", unsafe_allow_html=True)
    ch1, ch2 = st.columns(2)
    with ch1:
        fig_hist = px.histogram(
            filtered,
            x=TARGET_COLUMN,
            nbins=28,
            color_discrete_sequence=[AUBERGINE],
            labels={TARGET_COLUMN: "Sale Price (USD)"},
        )
        fig_hist.update_xaxes(tickprefix="$", tickformat=",.0f")
        st.plotly_chart(
            style_plotly_figure(fig_hist, "Filtered Sale Price Distribution", height=320),
            use_container_width=True,
        )
    with ch2:
        top_nbs = (
            filtered.groupby("Neighborhood")[TARGET_COLUMN]
            .median()
            .sort_values(ascending=False)
            .head(10)
            .index.tolist()
        )
        fig_box = px.box(
            filtered[filtered["Neighborhood"].isin(top_nbs)],
            x="Neighborhood",
            y=TARGET_COLUMN,
            color_discrete_sequence=[SOFT_LAVENDER],
            labels={TARGET_COLUMN: "Sale Price (USD)", "Neighborhood": ""},
        )
        fig_box.update_yaxes(tickprefix="$", tickformat=",.0f")
        fig_box.update_xaxes(tickangle=-30)
        st.plotly_chart(
            style_plotly_figure(fig_box, "Neighborhood Price Spread (Top 10 Filtered)", height=320),
            use_container_width=True,
        )

    # Filtered Data Table
    render_section_header("Filtered Property Records", "Showing core modeling features and historical SalePrice.")
    display_cols = [ID_COLUMN, TARGET_COLUMN, "Neighborhood", "HouseStyle", "GrLivArea", "LotArea", "OverallQual", "YearBuilt", "BedroomAbvGr", "FullBath", "GarageCars", "KitchenQual"]
    st.dataframe(
        filtered[display_cols].head(250).style.format({TARGET_COLUMN: "${:,.0f}", "GrLivArea": "{:,.0f}", "LotArea": "{:,.0f}"}),
        use_container_width=True,
        hide_index=True,
    )

    # Side-by-Side Two-Property Comparison
    render_section_header(
        "Two-Property Side-by-Side Comparison",
        "Compare any two historical records — or compare a historical home against one of your session predictions.",
    )
    options: dict[str, tuple[dict, float, str]] = {}
    for _, row in filtered.head(120).iterrows():
        lbl = f"Historical #{int(row[ID_COLUMN])} — {row['Neighborhood']} ({format_usd(row[TARGET_COLUMN])})"
        options[lbl] = ({c: row[c] for c in ALL_MODEL_FEATURES}, float(row[TARGET_COLUMN]), "Historical Sale")

    for entry in st.session_state.get("prediction_history", []):
        lbl = f"Predicted {entry['property_id']} — {entry['input']['Neighborhood']} ({format_usd(entry['result']['predicted_price_usd'])})"
        options[lbl] = (entry["input"], float(entry["result"]["predicted_price_usd"]), "Predicted Estimate")

    opt_keys = list(options.keys())
    if len(opt_keys) < 2:
        st.info("Select at least two matching records (or generate a prediction) to run a comparison.")
        return

    c_a, c_b = st.columns(2)
    choice_a = c_a.selectbox("Property A", options=opt_keys, index=0)
    choice_b = c_b.selectbox("Property B", options=opt_keys, index=min(1, len(opt_keys) - 1))

    prop_a, price_a, kind_a = options[choice_a]
    prop_b, price_b, kind_b = options[choice_b]

    comp_df = _build_comparison_table(
        f"Property A ({kind_a})", prop_a, price_a,
        f"Property B ({kind_b})", prop_b, price_b,
    )
    st.dataframe(comp_df, use_container_width=True, hide_index=True)
