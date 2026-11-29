"""
Shared look for the LumanGuide Streamlit app.

Colours, fonts and radii come from .streamlit/config.toml, so both the light
and dark themes work. The CSS here only adds layout and a few small pieces
(brand row, hero text, source pills) and inherits colour from the theme.
"""

import base64
from pathlib import Path

import streamlit as st

ICON_PATH = Path(__file__).resolve().parent.parent / "assets" / "lumanguide_icon.svg"
_ICON_URI = "data:image/svg+xml;base64," + base64.b64encode(ICON_PATH.read_bytes()).decode()

_BASE_CSS = """
header[data-testid="stHeader"] { background: transparent; }
.block-container { padding-top: 2rem; }

.lg-brand { display: flex; align-items: center; gap: 10px; font-weight: 600; font-size: 1rem; letter-spacing: -0.01em; }
.lg-brand img { width: 26px; height: 26px; border-radius: 6px; }

.lg-sources { display: flex; flex-wrap: wrap; gap: 6px; margin: 0.25rem 0 0.5rem; }
.lg-pill {
  display: inline-flex; align-items: center; gap: 6px;
  padding: 1px 10px; border: 1px solid rgba(128, 128, 128, 0.32); border-radius: 999px;
  font-size: 0.78rem; line-height: 1.6;
}
.lg-pill::before { content: ""; width: 6px; height: 6px; border-radius: 50%; background: #10b981; }
"""

_LANDING_CSS = """
section[data-testid="stSidebar"], [data-testid="stSidebarCollapsedControl"], [data-testid="collapsedControl"] { display: none !important; }
.block-container { max-width: 1120px; padding-top: 2.5rem; }

.lg-h1 {
  margin: 3.5rem 0 1.1rem; padding: 0;
  font-size: clamp(2.1rem, 1.4rem + 2vw, 3rem); font-weight: 650; line-height: 1.08; letter-spacing: -0.035em;
  text-wrap: balance !important;
}
.lg-h1 .lg-soft { opacity: 0.55; }
.lg-lead { max-width: 34rem; margin: 0 0 2.25rem; font-size: 1.08rem; line-height: 1.6; opacity: 0.75; }

.lg-features { display: grid; gap: 1.15rem; margin: 0 0 2.25rem; padding: 0; list-style: none; }
.lg-features li { display: grid; grid-template-columns: 22px 1fr; gap: 12px; margin: 0; }
.lg-features svg { margin-top: 3px; color: #059669; }
.lg-features .t { font-weight: 600; }
.lg-features .d { font-size: 0.94rem; line-height: 1.5; opacity: 0.7; }

.lg-status { display: inline-flex; align-items: center; gap: 8px; font-size: 0.85rem; opacity: 0.8; }
.lg-dot { width: 8px; height: 8px; border-radius: 50%; background: #10b981; }
.lg-dot.off { background: #e5484d; }
.lg-auth-gap { height: 3.5rem; }
"""

_CHAT_CSS = """
.block-container { max-width: 880px; padding-bottom: 7rem; }
/* Match the pinned chat box to the conversation column (Streamlit sets its own width). */
[data-testid="stBottomBlockContainer"] { max-width: 880px !important; margin: 0 auto !important; }
.lg-empty { margin: 9vh 0 1.75rem; text-align: center; }
.lg-empty h2 { margin: 0 0 0.4rem; padding: 0; font-size: 1.7rem; letter-spacing: -0.02em; }
.lg-empty p { margin: 0; opacity: 0.7; }
.lg-side-label { margin: 0.25rem 0 0.35rem; font-size: 0.8rem; font-weight: 600; letter-spacing: 0.01em; opacity: 0.65; }
"""


def apply_theme(page: str) -> None:
    """Inject the page CSS. ``page`` is "landing" or "chat"."""
    extra = _LANDING_CSS if page == "landing" else _CHAT_CSS
    st.markdown(f"<style>{_BASE_CSS}{extra}</style>", unsafe_allow_html=True)


def brand(text: str = "LumanGuide") -> None:
    st.markdown(
        f'<div class="lg-brand"><img src="{_ICON_URI}" alt="" />{text}</div>',
        unsafe_allow_html=True,
    )
