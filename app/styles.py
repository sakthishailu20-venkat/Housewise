"""Luxury real-estate intelligence design system for HouseWise."""

from __future__ import annotations

import plotly.graph_objects as go
import streamlit as st

# Official HouseWise Color System
AUBERGINE = "#24152F"
RICH_PLUM = "#392047"
ROYAL_PURPLE = "#593A78"
SOFT_LAVENDER = "#A78BC4"
PALE_LAVENDER = "#EAE2F2"
LAVENDER_TINT = "#F5F0FA"
WARM_IVORY = "#FAF8F5"
PURE_WHITE = "#FFFFFF"
TEXT_PRIMARY = "#292333"
TEXT_SECONDARY = "#777181"
BORDER_SUBTLE = "#E4DAEE"
BORDER_STRONG = "#CFC0DF"

PLOTLY_SEQUENCE = [
    AUBERGINE,
    ROYAL_PURPLE,
    SOFT_LAVENDER,
    RICH_PLUM,
    "#7D5EA1",
    "#C5B2DA",
]


def inject_global_styles() -> None:
    """Inject refined SaaS-grade CSS for the HouseWise Property Intelligence UI."""
    st.markdown(
        f"""
        <style>
        @import url('https://fonts.googleapis.com/css2?family=DM+Sans:ital,opsz,wght@0,9..40,400;0,9..40,500;0,9..40,600;0,9..40,700&family=Playfair+Display:wght@500;600;700&display=swap');

        /* ---------- Base Typography & Canvas ---------- */
        html, body, .stApp {{
            font-family: 'DM Sans', -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif;
            color: {TEXT_PRIMARY};
            background-color: {WARM_IVORY};
        }}

        [data-testid="stHeader"] {{
            background-color: rgba(250, 248, 245, 0.85);
            backdrop-filter: blur(8px);
        }}

        /* Wide, balanced SaaS desktop container */
        .block-container,
        [data-testid="stMainBlockContainer"] {{
            max-width: 1680px !important;
            width: 100% !important;
            padding-top: 1.4rem !important;
            padding-bottom: 3rem !important;
            padding-left: 2.25rem !important;
            padding-right: 2.25rem !important;
        }}

        /* Default headings on LIGHT surfaces only */
        [data-testid="stMain"] h1,
        [data-testid="stMain"] h2,
        [data-testid="stMain"] h3,
        [data-testid="stMain"] h4 {{
            color: {AUBERGINE};
            letter-spacing: -0.015em;
        }}

        [data-testid="stMain"] p,
        [data-testid="stMain"] li {{
            color: {TEXT_PRIMARY};
        }}

        /* ---------- Sidebar (Deep Aubergine SaaS Nav) ---------- */
        section[data-testid="stSidebar"] {{
            background: linear-gradient(180deg, {AUBERGINE} 0%, #2E1A3B 60%, {RICH_PLUM} 100%) !important;
            border-right: 1px solid rgba(255, 255, 255, 0.08);
            min-width: 265px !important;
            max-width: 295px !important;
        }}

        section[data-testid="stSidebar"] [data-testid="stSidebarContent"] {{
            padding: 1.25rem 1.05rem 1.5rem 1.05rem;
        }}

        section[data-testid="stSidebar"] p,
        section[data-testid="stSidebar"] span,
        section[data-testid="stSidebar"] label,
        section[data-testid="stSidebar"] div {{
            color: {WARM_IVORY};
        }}

        .hw-brand-wrap {{
            padding: 0.25rem 0.2rem 1.15rem 0.2rem;
            border-bottom: 1px solid rgba(234, 226, 242, 0.14);
            margin-bottom: 1.15rem;
        }}

        .hw-brand-eyebrow {{
            font-size: 0.65rem;
            font-weight: 700;
            letter-spacing: 0.18em;
            text-transform: uppercase;
            color: {SOFT_LAVENDER} !important;
        }}

        .hw-brand-mark {{
            display: flex;
            align-items: center;
            gap: 0.55rem;
            margin-top: 0.35rem;
        }}

        .hw-brand-title {{
            font-family: 'Playfair Display', Georgia, serif;
            font-size: 1.62rem;
            font-weight: 700;
            color: {WARM_IVORY} !important;
            letter-spacing: -0.01em;
            line-height: 1.1;
        }}

        .hw-brand-sub {{
            font-size: 0.77rem;
            color: #D9CEE6 !important;
            margin-top: 0.3rem;
        }}

        /* Sidebar radio group styled as crisp SaaS nav items */
        section[data-testid="stSidebar"] .stRadio > label {{
            font-size: 0.66rem !important;
            font-weight: 700 !important;
            text-transform: uppercase !important;
            letter-spacing: 0.14em !important;
            color: {SOFT_LAVENDER} !important;
            padding-left: 0.25rem;
            margin-bottom: 0.55rem !important;
        }}

        section[data-testid="stSidebar"] div[role="radiogroup"] {{
            gap: 0.3rem;
        }}

        section[data-testid="stSidebar"] div[role="radiogroup"] label {{
            background: transparent;
            border: 1px solid transparent;
            border-left: 3px solid transparent;
            border-radius: 7px;
            padding: 0.62rem 0.85rem;
            transition: all 0.16s ease;
            cursor: pointer;
            margin: 0;
        }}

        section[data-testid="stSidebar"] div[role="radiogroup"] label p {{
            font-size: 0.9rem !important;
            font-weight: 500 !important;
            color: #E7DFEF !important;
            margin: 0 !important;
        }}

        section[data-testid="stSidebar"] div[role="radiogroup"] label:hover {{
            background: rgba(167, 139, 196, 0.14);
            border-color: rgba(167, 139, 196, 0.22);
        }}

        section[data-testid="stSidebar"] div[role="radiogroup"] label:hover p {{
            color: {PURE_WHITE} !important;
        }}

        section[data-testid="stSidebar"] div[role="radiogroup"] label:has(input:checked) {{
            background: rgba(89, 58, 120, 0.68);
            border-color: rgba(167, 139, 196, 0.35);
            border-left: 3px solid {SOFT_LAVENDER};
            box-shadow: 0 3px 10px rgba(0, 0, 0, 0.22);
        }}

        section[data-testid="stSidebar"] div[role="radiogroup"] label:has(input:checked) p {{
            color: {PURE_WHITE} !important;
            font-weight: 600 !important;
        }}

        section[data-testid="stSidebar"] div[role="radiogroup"] input[type="radio"] + div {{
            display: none !important;
        }}

        /* Sidebar bottom model panel */
        .hw-sidebar-panel {{
            background: rgba(255, 255, 255, 0.055);
            border: 1px solid rgba(234, 226, 242, 0.14);
            border-top: 2px solid {SOFT_LAVENDER};
            border-radius: 10px;
            padding: 0.95rem 1rem;
            margin-top: 1.5rem;
        }}

        .hw-sidebar-panel-label {{
            font-size: 0.64rem;
            font-weight: 700;
            letter-spacing: 0.14em;
            text-transform: uppercase;
            color: {SOFT_LAVENDER} !important;
            margin-bottom: 0.35rem;
        }}

        .hw-sidebar-panel-model {{
            font-size: 0.92rem;
            font-weight: 600;
            color: {PURE_WHITE} !important;
            margin-bottom: 0.6rem;
            line-height: 1.3;
        }}

        .hw-sidebar-stat-row {{
            display: flex;
            justify-content: space-between;
            font-size: 0.78rem;
            color: #DCD2E8 !important;
            padding: 0.24rem 0;
            border-top: 1px solid rgba(234, 226, 242, 0.10);
        }}

        .hw-sidebar-stat-row strong {{
            color: {PURE_WHITE} !important;
            font-weight: 600;
        }}

        .hw-sidebar-footnote {{
            margin-top: 0.65rem;
            padding-top: 0.5rem;
            border-top: 1px solid rgba(234, 226, 242, 0.10);
            font-size: 0.70rem;
            color: #C7B9D9 !important;
            line-height: 1.4;
        }}

        /* ---------- Hero Section (Explicit High-Contrast Ivory on Aubergine) ---------- */
        .hw-hero {{
            position: relative;
            overflow: hidden;
            background: linear-gradient(128deg, {AUBERGINE} 0%, {RICH_PLUM} 58%, {ROYAL_PURPLE} 100%);
            border-radius: 14px;
            padding: 2.1rem 2.4rem;
            margin-bottom: 1.3rem;
            border-bottom: 3px solid {SOFT_LAVENDER};
            box-shadow: 0 10px 28px rgba(36, 21, 47, 0.14);
        }}

        .hw-hero-content {{
            position: relative;
            z-index: 2;
            max-width: 780px;
        }}

        .hw-hero-decor {{
            position: absolute;
            right: -12px;
            top: 0;
            bottom: 0;
            width: 340px;
            z-index: 1;
            opacity: 0.22;
            pointer-events: none;
        }}

        /* High-specificity overrides so Streamlit NEVER forces dark heading color */
        [data-testid="stMain"] .hw-hero .hw-hero-eyebrow,
        .hw-hero .hw-hero-eyebrow {{
            font-size: 0.70rem !important;
            font-weight: 700 !important;
            letter-spacing: 0.18em !important;
            text-transform: uppercase !important;
            color: {SOFT_LAVENDER} !important;
            margin: 0 0 0.55rem 0 !important;
        }}

        [data-testid="stMain"] .hw-hero h1.hw-hero-title,
        [data-testid="stMarkdownContainer"] .hw-hero h1,
        .hw-hero h1.hw-hero-title {{
            font-family: 'Playfair Display', Georgia, serif !important;
            font-size: 2.15rem !important;
            font-weight: 700 !important;
            color: {WARM_IVORY} !important;
            margin: 0 0 0.55rem 0 !important;
            padding: 0 !important;
            line-height: 1.18 !important;
            letter-spacing: -0.01em !important;
        }}

        [data-testid="stMain"] .hw-hero p.hw-hero-subtitle,
        [data-testid="stMarkdownContainer"] .hw-hero p,
        .hw-hero p.hw-hero-subtitle {{
            font-size: 0.96rem !important;
            color: #EAE2F2 !important;
            margin: 0 !important;
            line-height: 1.56 !important;
            font-weight: 400 !important;
        }}

        .hw-hero-meta {{
            margin-top: 1.1rem;
            display: flex;
            flex-wrap: wrap;
            gap: 0.6rem;
        }}

        .hw-hero-pill {{
            display: inline-block;
            background: rgba(255, 255, 255, 0.10);
            border: 1px solid rgba(234, 226, 242, 0.24);
            color: {WARM_IVORY} !important;
            border-radius: 999px;
            padding: 0.26rem 0.78rem;
            font-size: 0.72rem;
            font-weight: 600;
            letter-spacing: 0.03em;
        }}

        /* ---------- Section Headers ---------- */
        .hw-section-hdr {{
            border-left: 3px solid {ROYAL_PURPLE};
            padding-left: 0.85rem;
            margin: 1.65rem 0 0.95rem 0;
        }}

        [data-testid="stMain"] .hw-section-hdr h3 {{
            margin: 0 !important;
            padding: 0 !important;
            font-size: 1.14rem !important;
            font-weight: 700 !important;
            color: {AUBERGINE} !important;
        }}

        [data-testid="stMain"] .hw-section-hdr p {{
            margin: 0.22rem 0 0 0 !important;
            font-size: 0.85rem !important;
            color: {TEXT_SECONDARY} !important;
        }}

        /* ---------- KPI Cards ---------- */
        .hw-kpi-card {{
            background: {PURE_WHITE};
            border: 1px solid {BORDER_SUBTLE};
            border-top: 3px solid {SOFT_LAVENDER};
            border-radius: 10px;
            padding: 1.05rem 1.2rem;
            box-shadow: 0 2px 10px rgba(36, 21, 47, 0.04);
            transition: transform 0.16s ease, box-shadow 0.16s ease, border-color 0.16s ease;
            height: 100%;
            min-height: 112px;
            display: flex;
            flex-direction: column;
            justify-content: space-between;
        }}

        .hw-kpi-card:hover {{
            transform: translateY(-2px);
            box-shadow: 0 8px 20px rgba(36, 21, 47, 0.08);
            border-top-color: {ROYAL_PURPLE};
        }}

        .hw-kpi-label {{
            font-size: 0.69rem;
            font-weight: 700;
            letter-spacing: 0.10em;
            text-transform: uppercase;
            color: {TEXT_SECONDARY};
            margin-bottom: 0.45rem;
        }}

        .hw-kpi-value {{
            font-size: 1.54rem;
            font-weight: 700;
            color: {AUBERGINE};
            line-height: 1.18;
            letter-spacing: -0.02em;
        }}

        .hw-kpi-note {{
            font-size: 0.77rem;
            color: {TEXT_SECONDARY};
            margin-top: 0.45rem;
        }}

        /* ---------- Prominent Valuation Result Card ---------- */
        .hw-valuation-card {{
            background: linear-gradient(130deg, {AUBERGINE} 0%, {RICH_PLUM} 60%, {ROYAL_PURPLE} 100%);
            border-radius: 12px;
            padding: 1.65rem 1.95rem;
            border-bottom: 3px solid {SOFT_LAVENDER};
            box-shadow: 0 10px 26px rgba(36, 21, 47, 0.16);
            margin-bottom: 0.9rem;
        }}

        .hw-valuation-eyebrow {{
            font-size: 0.70rem;
            letter-spacing: 0.14em;
            text-transform: uppercase;
            color: {SOFT_LAVENDER} !important;
            font-weight: 700;
        }}

        .hw-valuation-price {{
            font-family: 'Playfair Display', Georgia, serif;
            font-size: 2.5rem;
            font-weight: 700;
            color: {WARM_IVORY} !important;
            margin: 0.3rem 0 0.75rem 0;
            line-height: 1.15;
        }}

        .hw-valuation-ranges {{
            display: flex;
            flex-wrap: wrap;
            gap: 1.4rem;
            padding-top: 0.75rem;
            border-top: 1px solid rgba(234, 226, 242, 0.18);
            font-size: 0.85rem;
            color: #EAE2F2 !important;
        }}

        .hw-valuation-ranges strong {{
            color: {WARM_IVORY} !important;
        }}

        /* ---------- Subtle Info Banners & Empty States ---------- */
        .hw-disclaimer {{
            background: {PALE_LAVENDER};
            border: 1px solid {BORDER_STRONG};
            border-left: 3.5px solid {ROYAL_PURPLE};
            border-radius: 8px;
            padding: 0.78rem 1.05rem;
            font-size: 0.82rem;
            color: {TEXT_PRIMARY};
            line-height: 1.5;
            margin: 0.6rem 0 1.15rem 0;
        }}

        .hw-empty {{
            background: {PURE_WHITE};
            border: 1px dashed {SOFT_LAVENDER};
            border-radius: 12px;
            padding: 2.4rem 1.8rem;
            text-align: center;
            color: {TEXT_SECONDARY};
            margin: 1rem 0;
        }}

        [data-testid="stMain"] .hw-empty h4 {{
            color: {AUBERGINE} !important;
            margin: 0 0 0.4rem 0 !important;
            font-size: 1.06rem !important;
        }}

        .hw-surface {{
            background: {PURE_WHITE};
            border: 1px solid {BORDER_SUBTLE};
            border-radius: 10px;
            padding: 1.15rem 1.35rem;
            box-shadow: 0 2px 10px rgba(36, 21, 47, 0.04);
            margin-bottom: 1rem;
        }}

        /* ---------- Chart Containers ---------- */
        [data-testid="stPlotlyChart"] {{
            background: {PURE_WHITE};
            border: 1px solid {BORDER_SUBTLE};
            border-radius: 10px;
            padding: 0.45rem 0.55rem 0.25rem 0.55rem;
            box-shadow: 0 2px 10px rgba(36, 21, 47, 0.035);
        }}

        /* ---------- Forms, Inputs, Expanders, Tabs ---------- */
        [data-testid="stForm"] {{
            background: {PURE_WHITE};
            border: 1px solid {BORDER_SUBTLE};
            border-radius: 12px;
            padding: 1.35rem 1.5rem 1.45rem 1.5rem;
            box-shadow: 0 2px 12px rgba(36, 21, 47, 0.04);
        }}

        [data-testid="stExpander"] {{
            background: {PURE_WHITE};
            border: 1px solid {BORDER_SUBTLE} !important;
            border-radius: 10px !important;
            box-shadow: 0 2px 8px rgba(36, 21, 47, 0.03);
        }}

        [data-testid="stDataFrame"] {{
            border: 1px solid {BORDER_SUBTLE};
            border-radius: 10px;
            overflow: hidden;
        }}

        .stButton > button[kind="primary"],
        .stFormSubmitButton > button {{
            background: linear-gradient(135deg, {AUBERGINE} 0%, {ROYAL_PURPLE} 100%) !important;
            color: {PURE_WHITE} !important;
            border: 1px solid {AUBERGINE} !important;
            border-radius: 8px !important;
            font-weight: 600 !important;
            padding: 0.58rem 1.35rem !important;
            transition: opacity 0.16s ease, transform 0.12s ease !important;
        }}

        .stButton > button[kind="primary"]:hover,
        .stFormSubmitButton > button:hover {{
            opacity: 0.92 !important;
            transform: translateY(-1px) !important;
        }}

        .stDownloadButton > button {{
            background-color: {PURE_WHITE} !important;
            color: {AUBERGINE} !important;
            border: 1px solid {BORDER_STRONG} !important;
            border-radius: 8px !important;
            font-weight: 600 !important;
            padding: 0.5rem 1rem !important;
            width: 100%;
            transition: all 0.15s ease !important;
        }}

        .stDownloadButton > button:hover {{
            background-color: {PALE_LAVENDER} !important;
            border-color: {ROYAL_PURPLE} !important;
            color: {AUBERGINE} !important;
        }}

        .stTabs [data-baseweb="tab-list"] {{
            gap: 0.45rem;
            border-bottom: 1px solid {BORDER_SUBTLE};
            padding-bottom: 0.15rem;
        }}

        .stTabs [data-baseweb="tab"] {{
            border-radius: 8px 8px 0 0;
            padding: 0.52rem 1.1rem;
            color: {TEXT_SECONDARY};
            font-weight: 500;
            background: transparent;
        }}

        .stTabs [aria-selected="true"] {{
            background-color: {PALE_LAVENDER} !important;
            color: {AUBERGINE} !important;
            font-weight: 700 !important;
            border-bottom: 2px solid {ROYAL_PURPLE} !important;
        }}

        /* Subtle responsive adjustments */
        @media (max-width: 900px) {{
            .block-container,
            [data-testid="stMainBlockContainer"] {{
                padding-left: 1rem !important;
                padding-right: 1rem !important;
            }}
            .hw-hero {{ padding: 1.4rem 1.3rem; }}
            [data-testid="stMain"] .hw-hero h1.hw-hero-title {{ font-size: 1.55rem !important; }}
            .hw-hero-decor {{ display: none; }}
            .hw-valuation-price {{ font-size: 1.95rem; }}
        }}
        </style>
        """,
        unsafe_allow_html=True,
    )


def style_plotly_figure(fig: go.Figure, title: str | None = None, height: int = 360) -> go.Figure:
    """Apply consistent HouseWise luxury purple/lavender styling to Plotly figures."""
    fig.update_layout(
        title=dict(
            text=f"<b>{title}</b>" if title else "",
            font=dict(family="DM Sans, sans-serif", size=13.5, color=AUBERGINE),
            x=0.015,
            xanchor="left",
            y=0.96,
        )
        if title
        else None,
        font=dict(family="DM Sans, sans-serif", size=11.5, color=TEXT_PRIMARY),
        paper_bgcolor=PURE_WHITE,
        plot_bgcolor=PURE_WHITE,
        height=height,
        margin=dict(l=52, r=24, t=54 if title else 24, b=48),
        hoverlabel=dict(bgcolor=AUBERGINE, font_color=WARM_IVORY, font_size=11.5, bordercolor=SOFT_LAVENDER),
        colorway=PLOTLY_SEQUENCE,
        legend=dict(
            bgcolor="rgba(255,255,255,0.92)",
            bordercolor=BORDER_SUBTLE,
            borderwidth=1,
            font=dict(size=10.5, color=TEXT_PRIMARY),
        ),
    )
    fig.update_xaxes(
        showgrid=True,
        gridcolor="#F1ECF7",
        linecolor=BORDER_STRONG,
        tickfont=dict(color=TEXT_SECONDARY, size=10.5),
        title_font=dict(color=TEXT_PRIMARY, size=11.5),
        zeroline=False,
    )
    fig.update_yaxes(
        showgrid=True,
        gridcolor="#F1ECF7",
        linecolor=BORDER_STRONG,
        tickfont=dict(color=TEXT_SECONDARY, size=10.5),
        title_font=dict(color=TEXT_PRIMARY, size=11.5),
        zeroline=False,
    )
    return fig
