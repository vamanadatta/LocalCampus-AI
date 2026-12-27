"""Shared Streamlit UI styling and theme helpers for LocalCampus AI.

Provides a clean SaaS-style visual design with blue/purple accents and a
light/dark mode toggle stored in `st.session_state`.
"""

from __future__ import annotations

import streamlit as st

import config
from modules.local_llm import get_llm_status
from modules.metrics import get_system_ram_snapshot


def apply_theme() -> str:
    """Render the sidebar theme toggle and inject matching CSS. Returns 'light' or 'dark'."""
    if "theme_mode" not in st.session_state:
        st.session_state["theme_mode"] = "Light"

    with st.sidebar:
        st.markdown(
            f"""
            <div style="padding: 6px 0 12px 0;">
              <div style="font-size: 1.35rem; font-weight: 800;
                          background: linear-gradient(90deg, #2563EB, #7C3AED);
                          -webkit-background-clip: text; -webkit-text-fill-color: transparent;">
                {config.APP_NAME}
              </div>
              <div style="font-size: 0.78rem; opacity: 0.75;">
                {config.APP_TAGLINE}
              </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        theme = st.radio(
            "Appearance",
            options=["Light", "Dark"],
            horizontal=True,
            key="theme_mode",
        )

    is_dark = theme == "Dark"
    bg = "#0F172A" if is_dark else "#F8FAFC"
    card_bg = "#1E293B" if is_dark else "#FFFFFF"
    text = "#F1F5F9" if is_dark else "#0F172A"
    subtext = "#94A3B8" if is_dark else "#475569"
    border = "#334155" if is_dark else "#E2E8F0"
    sidebar_bg = "#0B1120" if is_dark else "#FFFFFF"

    st.markdown(
        f"""
        <style>
        .stApp {{
            background-color: {bg};
            color: {text};
        }}
        section[data-testid="stSidebar"] {{
            background-color: {sidebar_bg};
            border-right: 1px solid {border};
        }}
        .lc-hero {{
            background: linear-gradient(135deg, #2563EB 0%, #6D28D9 100%);
            padding: 1.75rem 2rem;
            border-radius: 16px;
            color: #FFFFFF;
            margin-bottom: 1.25rem;
            box-shadow: 0 10px 25px rgba(37, 99, 235, 0.18);
        }}
        .lc-hero h1 {{
            margin: 0;
            font-size: 2rem;
            font-weight: 800;
            color: #FFFFFF !important;
        }}
        .lc-hero p {{
            margin: 0.45rem 0 0 0;
            font-size: 1rem;
            color: #E0E7FF !important;
        }}
        .lc-card {{
            background-color: {card_bg};
            border: 1px solid {border};
            border-radius: 14px;
            padding: 1.15rem 1.25rem;
            margin-bottom: 0.85rem;
            color: {text};
        }}
        .lc-card h3, .lc-card h4 {{
            margin-top: 0;
            color: {text};
        }}
        .lc-muted {{
            color: {subtext};
            font-size: 0.88rem;
        }}
        .lc-badge {{
            display: inline-block;
            padding: 0.2rem 0.6rem;
            border-radius: 999px;
            font-size: 0.75rem;
            font-weight: 600;
            background: rgba(79, 70, 229, 0.14);
            color: {"#C4B5FD" if is_dark else "#4338CA"};
            margin-right: 0.35rem;
        }}
        .lc-badge-ok {{
            background: rgba(16, 185, 129, 0.16);
            color: {"#6EE7B7" if is_dark else "#047857"};
        }}
        .lc-badge-warn {{
            background: rgba(245, 158, 11, 0.18);
            color: {"#FCD34D" if is_dark else "#B45309"};
        }}
        .lc-citation {{
            background-color: {card_bg};
            border-left: 4px solid #6D28D9;
            border-top: 1px solid {border};
            border-right: 1px solid {border};
            border-bottom: 1px solid {border};
            border-radius: 8px;
            padding: 0.75rem 1rem;
            margin: 0.45rem 0;
            font-size: 0.88rem;
            color: {text};
        }}
        .stButton > button {{
            border-radius: 10px;
            font-weight: 600;
        }}
        </style>
        """,
        unsafe_allow_html=True,
    )
    return theme.lower()


def render_sidebar_system_status() -> None:
    """Show compact local model & RAM health metrics in the sidebar."""
    llm_info = get_llm_status()
    ram = get_system_ram_snapshot()

    with st.sidebar:
        st.divider()
        st.markdown("##### Local System Status")
        if llm_info["ready"]:
            st.success(f"LLM Ready: {llm_info['active_backend']}")
        else:
            st.warning(
                f"LLM Not Ready: {llm_info['active_backend']}. "
                "Run `bash scripts/download_model.sh` to fetch Qwen2.5-3B-Instruct Q4_K_M."
            )

        st.caption(
            f"RAM: {ram['used_gb']:.1f} / {ram['total_gb']:.1f} GB "
            f"({ram['percent']:.0f}%) • App: {ram['process_mb']:.0f} MB"
        )
        st.progress(min(1.0, ram["percent"] / 100.0))
        st.caption("Inference: 100% Local CPU • No Cloud APIs")
