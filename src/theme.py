"""KU-inspired app colors and lightweight visual styling."""

import streamlit as st

KU_BLUE = "#0051BA"
DARK_BLUE = "#003171"
CRIMSON = "#E8000D"
DARK_CRIMSON = "#B90009"
WHITE = "#FFFFFF"
LIGHT_BLUE_GREY = "#F3F6FB"
DARK_TEXT = "#1B2A41"
MUTED_TEXT = "#526174"
GREY = "#667085"
GREY_BACKGROUND = "#E9EEF5"


def apply_theme() -> None:
    """Apply a small set of layout and component styles."""
    st.markdown(
        f"""<style>
        .block-container {{ max-width: 1200px; padding: 1.5rem 5rem 2rem; }}
        .ku-header-line {{ height: 3px; background: {CRIMSON}; margin: 0 0 1.15rem; }}
        .ku-status-bar {{ background: {LIGHT_BLUE_GREY}; border: 1px solid {KU_BLUE};
            border-radius: .55rem; color: {DARK_TEXT}; padding: .55rem .85rem;
            margin-bottom: 1.25rem; font-size: .9rem; }}
        .ku-hero {{ background: {DARK_BLUE}; color: {WHITE}; border-radius: .8rem;
            padding: 1.5rem 1.7rem; margin: .25rem 0 1rem; border-bottom: 4px solid {CRIMSON}; }}
        .ku-hero h1 {{ color: {WHITE}; margin: 0 0 .35rem; }}
        .ku-hero p {{ color: {WHITE}; margin: 0; }}
        .ku-step-badge {{ display: inline-block; background: {CRIMSON}; color: {WHITE};
            border-radius: 999px; padding: .16rem .55rem; font-size: .75rem; font-weight: 700; }}
        .ku-pill {{ display: inline-block; border-radius: 999px; padding: .16rem .55rem;
            font-size: .72rem; font-weight: 700; }}
        .ku-pill-ready {{ background: {KU_BLUE}; color: {WHITE}; }}
        .ku-pill-planned {{ background: {GREY_BACKGROUND}; color: {DARK_TEXT}; }}
        .ku-card-title {{ color: {DARK_BLUE}; font-weight: 700; font-size: 1.05rem; margin: .4rem 0; }}
        .ku-card-description {{ color: {DARK_TEXT}; line-height: 1.35rem; min-height: 2.7rem;
            display: -webkit-box; -webkit-line-clamp: 2; -webkit-box-orient: vertical; overflow: hidden; }}
        .ku-muted {{ color: {MUTED_TEXT}; }}
        [class*="st-key-home-tile-muted-"] {{ opacity: .48; }}
        .ku-page-step {{ color: {DARK_CRIMSON}; font-size: .78rem; font-weight: 800;
            letter-spacing: .04em; text-transform: uppercase; margin-bottom: -.7rem; }}
        .ku-learn-box {{ color: {DARK_TEXT}; }}
        .st-key-previous-step-nav, .st-key-next-step-nav {{ position: fixed; top: 50%;
            transform: translateY(-50%); z-index: 1000; width: 44px; }}
        .st-key-previous-step-nav {{ left: .75rem; }}
        .st-key-next-step-nav {{ right: .75rem; }}
        .st-key-previous-step-nav [data-testid="stPageLink"] a,
        .st-key-next-step-nav [data-testid="stPageLink"] a {{ width: 44px; min-height: 72px;
            padding: .4rem .15rem; box-sizing: border-box; display: flex; flex-direction: column;
            justify-content: center; align-items: center; gap: .2rem; border-radius: 999px;
            color: {WHITE}; background: {KU_BLUE}; text-align: center; text-decoration: none; }}
        .st-key-previous-step-nav [data-testid="stPageLink"] a:hover,
        .st-key-next-step-nav [data-testid="stPageLink"] a:hover {{ background: {DARK_BLUE}; color: {WHITE}; }}
        .st-key-previous-step-nav [data-testid="stPageLink"] p,
        .st-key-next-step-nav [data-testid="stPageLink"] p {{ color: {WHITE}; font-size: .64rem;
            line-height: .85rem; margin: 0; overflow-wrap: anywhere; }}
        @media (max-width: 700px) {{
            .block-container {{ padding-left: 3rem; padding-right: 3rem; }}
            .st-key-previous-step-nav, .st-key-next-step-nav {{ width: 36px; }}
            .st-key-previous-step-nav [data-testid="stPageLink"] a,
            .st-key-next-step-nav [data-testid="stPageLink"] a {{ width: 36px; min-height: 56px; }}
            .st-key-previous-step-nav [data-testid="stPageLink"] p,
            .st-key-next-step-nav [data-testid="stPageLink"] p {{ display: none; }}
        }}
        </style>""",
        unsafe_allow_html=True,
    )
