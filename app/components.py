"""Reusable luxury UI components and cached loaders for HouseWise."""

from __future__ import annotations

from html import escape
from typing import Any

import pandas as pd
import streamlit as st

from src.config import (
    ARTIFACTS_DIR,
    METADATA_PATH,
    METRICS_PATH,
    SELECTED_MODEL_PATH,
)
from src.data_loader import load_raw_dataset
from src.predict import load_metadata, load_metrics
from src.preprocessing import clean_dataset

# Subtle inline architectural line-art watermark for the hero banner
_HERO_ARCHITECTURAL_SVG = (
    '<svg viewBox="0 0 360 240" fill="none" xmlns="http://www.w3.org/2000/svg" '
    'preserveAspectRatio="xMaxYMid slice">'
    '<path d="M40 240V92L115 48L190 92V240" stroke="#EAE2F2" stroke-width="1.2"/>'
    '<path d="M165 240V64L250 18L335 64V240" stroke="#A78BC4" stroke-width="1.2"/>'
    '<path d="M90 240V145H145V240" stroke="#EAE2F2" stroke-width="0.9"/>'
    '<path d="M215 240V128H290V240" stroke="#EAE2F2" stroke-width="0.9"/>'
    '<line x1="250" y1="18" x2="250" y2="240" stroke="#EAE2F2" stroke-width="0.6" stroke-dasharray="4 4"/>'
    '<line x1="115" y1="48" x2="115" y2="240" stroke="#EAE2F2" stroke-width="0.6" stroke-dasharray="4 4"/>'
    '<circle cx="250" cy="78" r="24" stroke="#A78BC4" stroke-width="0.9"/>'
    '<line x1="0" y1="180" x2="360" y2="180" stroke="#EAE2F2" stroke-width="0.5"/>'
    '<line x1="0" y1="120" x2="360" y2="120" stroke="#EAE2F2" stroke-width="0.5"/>'
    '<line x1="0" y1="60" x2="360" y2="60" stroke="#EAE2F2" stroke-width="0.4"/>'
    "</svg>"
)


def format_usd(value: float, decimals: int = 0) -> str:
    """Format numeric USD currency cleanly."""
    if decimals == 0:
        return f"${value:,.0f}"
    return f"${value:,.{decimals}f}"


def artifacts_ready() -> tuple[bool, list[str]]:
    """Check whether required Phase 2 model artifacts are present on disk."""
    missing = []
    for path in (SELECTED_MODEL_PATH, METADATA_PATH, METRICS_PATH):
        if not path.exists():
            missing.append(str(path.relative_to(ARTIFACTS_DIR.parent)))
    return len(missing) == 0, missing


@st.cache_data(show_spinner=False)
def get_cleaned_housing_data() -> pd.DataFrame:
    """Load and clean the cached Ames Housing dataset once per session."""
    return clean_dataset(load_raw_dataset())


@st.cache_data(show_spinner=False)
def get_cached_metadata() -> dict[str, Any]:
    """Load persisted training metadata JSON."""
    return load_metadata()


@st.cache_data(show_spinner=False)
def get_cached_metrics() -> dict[str, Any]:
    """Load persisted evaluation metrics JSON."""
    return load_metrics()


def render_hero(
    eyebrow: str,
    title: str,
    subtitle: str,
    pills: list[str] | None = None,
) -> None:
    """Render a high-contrast aubergine-to-plum hero with architectural watermark."""
    pills_html = ""
    if pills:
        items = "".join(f'<span class="hw-hero-pill">{escape(p)}</span>' for p in pills)
        pills_html = f'<div class="hw-hero-meta">{items}</div>'

    hero_html = (
        '<div class="hw-hero">'
        f'<div class="hw-hero-decor">{_HERO_ARCHITECTURAL_SVG}</div>'
        '<div class="hw-hero-content">'
        f'<div class="hw-hero-eyebrow">{escape(eyebrow)}</div>'
        f'<h1 class="hw-hero-title">{escape(title)}</h1>'
        f'<p class="hw-hero-subtitle">{escape(subtitle)}</p>'
        f"{pills_html}"
        "</div>"
        "</div>"
    )
    st.markdown(hero_html, unsafe_allow_html=True)


def render_section_header(title: str, description: str = "") -> None:
    desc_html = f"<p>{escape(description)}</p>" if description else ""
    st.markdown(
        f"""
        <div class="hw-section-hdr">
            <h3>{escape(title)}</h3>
            {desc_html}
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_kpi_card(label: str, value: str, note: str = "") -> None:
    note_html = f'<div class="hw-kpi-note">{escape(note)}</div>' if note else ""
    st.markdown(
        f"""
        <div class="hw-kpi-card">
            <div>
                <div class="hw-kpi-label">{escape(label)}</div>
                <div class="hw-kpi-value">{escape(value)}</div>
            </div>
            {note_html}
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_disclaimer(text: str) -> None:
    st.markdown(
        f'<div class="hw-disclaimer"><strong>Historical Data Notice:</strong> {escape(text)}</div>',
        unsafe_allow_html=True,
    )


def render_empty_state(title: str, message: str) -> None:
    st.markdown(
        f"""
        <div class="hw-empty">
            <h4>{escape(title)}</h4>
            <p style="margin:0; font-size:0.88rem; color:#777181;">{escape(message)}</p>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_valuation_card(
    predicted_price: float,
    range_80: tuple[float, float],
    range_90: tuple[float, float],
    model_name: str,
    subtitle: str = "Estimated Historical Valuation",
) -> None:
    st.markdown(
        f"""
        <div class="hw-valuation-card">
            <div class="hw-valuation-eyebrow">{escape(subtitle)} &middot; {escape(model_name)}</div>
            <div class="hw-valuation-price">{format_usd(predicted_price)}</div>
            <div class="hw-valuation-ranges">
                <span><strong>80% Estimated Range:</strong> {format_usd(range_80[0])} &ndash; {format_usd(range_80[1])}</span>
                <span><strong>90% Estimated Range:</strong> {format_usd(range_90[0])} &ndash; {format_usd(range_90[1])}</span>
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )
