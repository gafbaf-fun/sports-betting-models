"""Visual theme for Sports Betting Dashboard: CSS and small HTML helpers.

Presentation only. Nothing here reads or changes data, widget keys or app state.
Cards are plain ``st.container(key="gdcard_...")`` blocks styled through the
``st-key-gdcard_*`` class Streamlit gives keyed containers.
"""
from __future__ import annotations

import html
from contextlib import contextmanager

import streamlit as st

APP_TITLE = "Sports Betting Dashboard"

ACCENT = "#2bb5f2"
BG = "#0d121c"
CARD = "#121a28"
BORDER = "#24304a"
MUTED = "#8b9bb4"

LOGO_SVG = (
    '<svg width="30" height="30" viewBox="0 0 32 32" fill="none" xmlns="http://www.w3.org/2000/svg">'
    '<circle cx="16" cy="16" r="13" stroke="#2bb5f2" stroke-width="2.2"/>'
    '<path d="M3.5 16h25M16 3c-4 3.5-4 22.5 0 26M16 3c4 3.5 4 22.5 0 26" stroke="#2bb5f2" '
    'stroke-width="1.6" opacity=".55"/>'
    '<path d="M18.5 6.5 11 17.5h5l-2.5 8 8-11.5h-5l2-7.5z" fill="#2bb5f2" stroke="#0d121c" '
    'stroke-width="1.2" stroke-linejoin="round"/></svg>'
)

_CSS = f"""
<style>
#MainMenu {{visibility: hidden;}}
[data-testid="stAppDeployButton"] {{ display: none !important; }}
footer {{visibility: hidden;}}
.stApp {{
  background: radial-gradient(1200px 500px at 20% -10%, #13203a 0%, {BG} 55%) fixed;
}}
[data-testid="stAppHeader"] {{
  background: #0b111b;
  border-bottom: 1px solid #1c263a;
}}
[data-testid="stMainBlockContainer"] {{
  padding-top: 4.2rem;
  max-width: 1500px;
}}

/* ---- top navigation: dot separators, cyan underline on the active page ---- */
[data-testid="stTopNavLinkContainer"] {{ position: relative; }}
[data-testid="stTopNavLinkContainer"]:not(:first-child)::before {{
  content: "\\2022";
  color: #3a4864;
  position: absolute;
  left: -0.55rem;
  top: 50%;
  transform: translateY(-50%);
  font-size: .8rem;
}}
[data-testid="stTopNavLink"] {{
  border-radius: 0 !important;
  background: transparent !important;
}}
[data-testid="stTopNavLink"] span, [data-testid="stTopNavLink"] p {{
  color: {MUTED} !important;
  font-weight: 500;
}}
[data-testid="stTopNavLink"]:hover span, [data-testid="stTopNavLink"]:hover p {{ color: #e6edf5 !important; }}
[data-testid="stTopNavLink"][aria-current="page"] {{
  box-shadow: inset 0 -2px 0 {ACCENT};
}}
[data-testid="stTopNavLink"][aria-current="page"] span,
[data-testid="stTopNavLink"][aria-current="page"] p {{
  color: #ffffff !important;
  font-weight: 600;
}}

/* ---- slim icon rail (sidebar), desktop only: phones keep Streamlit's normal
   collapsible sidebar with labels so navigation can always be dismissed ---- */
@media (min-width: 768px) {{
  section[data-testid="stSidebar"] {{
    width: 76px !important;
    min-width: 76px !important;
    max-width: 76px !important;
    border-right: 1px solid #1c263a;
  }}
  section[data-testid="stSidebar"] > div {{ width: 76px !important; }}
  [data-testid="stSidebarCollapseButton"], [data-testid="stSidebarHeader"] {{ display: none !important; }}
  [data-testid="stSidebarUserContent"] {{ padding: 1rem .55rem !important; }}
  section[data-testid="stSidebar"] [data-testid="stPageLink"],
  section[data-testid="stSidebar"] [data-testid="stPageLink"] > div {{ width: 100% !important; }}
  section[data-testid="stSidebar"] [data-testid="stPageLink-NavLink"] {{
    width: 48px !important;
    min-width: 48px !important;
    height: 44px;
    display: flex !important;
    align-items: center;
    justify-content: center;
    padding: 0 !important;
    border-radius: 10px;
    margin: .15rem auto !important;
  }}
  section[data-testid="stSidebar"] [data-testid="stPageLink-NavLink"] p {{ display: none; }}
  section[data-testid="stSidebar"] [data-testid="stPageLink-NavLink"] span {{ margin: 0 !important; }}
}}
/* Phones: Streamlit moves the top nav into the sidebar, so hide the duplicate rail. */
@media (max-width: 767px) {{
  section[data-testid="stSidebar"] [data-testid="stPageLink"], .gd-rail-logo {{ display: none !important; }}
}}
@media (max-width: 480px) {{
  .gd-list-row {{ flex-wrap: wrap; }}
}}
section[data-testid="stSidebar"] [data-testid="stPageLink-NavLink"] span {{ color: {MUTED} !important; }}
section[data-testid="stSidebar"] [data-testid="stPageLink-NavLink"]:hover {{ background: #141c2b; }}
section[data-testid="stSidebar"] .st-key-rail_active [data-testid="stPageLink-NavLink"] {{
  background: rgba(43,181,242,.16);
  outline: 1px solid rgba(43,181,242,.45);
}}
section[data-testid="stSidebar"] .st-key-rail_active [data-testid="stPageLink-NavLink"] span,
section[data-testid="stSidebar"] .st-key-rail_active [data-testid="stPageLink-NavLink"] p {{
  color: {ACCENT} !important;
}}
.gd-rail-logo {{ display: flex; justify-content: center; margin: .1rem 0 1.1rem; }}

/* ---- app header ---- */
.gd-header {{ display: flex; align-items: center; gap: .8rem; }}
.gd-header h1 {{
  font-size: 1.55rem !important; font-weight: 700 !important; margin: 0 !important;
  padding: 0 !important; color: #fff; line-height: 1.2;
}}
.gd-header .gd-sub {{ color: {MUTED}; font-size: .85rem; margin-top: .1rem; }}

/* ---- cards ---- */
[class*="st-key-gdcard_"] {{
  background: {CARD};
  border: 1px solid {BORDER};
  border-radius: 10px;
  padding: 1rem 1.1rem;
}}
[class*="st-key-gdcard_"] [class*="st-key-gdcard_"] {{ background: #0f1622; }}
[data-testid="stMetric"] {{
  background: {CARD};
  border: 1px solid {BORDER};
  border-radius: 10px;
  padding: .85rem 1rem;
}}
[data-testid="stMetricLabel"] p {{ color: {MUTED} !important; font-size: .85rem !important; }}
[data-testid="stMetricValue"] {{ font-size: 1.75rem !important; font-weight: 700 !important; color: #fff; }}
.st-key-kpi_balance [data-testid="stMetric"], .st-key-kpi_accent [data-testid="stMetric"] {{
  border-color: {ACCENT};
  background: linear-gradient(135deg, #10283a 0%, {CARD} 70%);
  box-shadow: 0 0 0 1px rgba(43,181,242,.25), 0 0 18px rgba(43,181,242,.15);
}}
.st-key-kpi_balance [data-testid="stMetricValue"], .st-key-kpi_accent [data-testid="stMetricValue"] {{ color: {ACCENT}; }}

/* ---- hero banner ---- */
.gd-hero {{
  border: 1px solid {ACCENT};
  border-radius: 10px;
  padding: 1.15rem 1.4rem;
  background: linear-gradient(100deg, #0f1a2b 0%, #0f2536 60%, #0e3142 100%);
  box-shadow: 0 0 0 1px rgba(43,181,242,.18), 0 0 28px rgba(43,181,242,.14);
  margin-bottom: 1rem;
}}
.gd-hero .gd-kicker {{
  color: {ACCENT}; font-size: .78rem; font-weight: 700; letter-spacing: .08em; text-transform: uppercase;
}}
.gd-hero .gd-title {{ color: #fff; font-size: 1.75rem; font-weight: 700; margin: .2rem 0 .25rem; }}
.gd-hero .gd-meta {{ color: {MUTED}; font-size: .95rem; }}
.gd-hero .gd-meta b {{ color: {ACCENT}; font-weight: 600; }}

/* ---- section headings ---- */
.gd-section {{ color: #fff; font-size: 1.12rem; font-weight: 650; margin: .2rem 0 .1rem; }}
.gd-section-sub {{ color: {MUTED}; font-size: .85rem; margin-bottom: .35rem; }}
.gd-row {{ display: flex; align-items: center; justify-content: space-between; gap: .6rem; }}
.gd-name {{ color: #fff; font-weight: 650; font-size: 1.02rem; }}
.gd-big {{ color: #fff; font-weight: 700; font-size: 1.15rem; }}
.gd-muted {{ color: {MUTED}; font-size: .86rem; }}
.gd-label {{ color: {MUTED}; font-size: .74rem; text-transform: uppercase; letter-spacing: .06em; }}

/* ---- pills ---- */
.gd-pill {{
  display: inline-block; padding: .12rem .55rem; border-radius: 999px; font-size: .76rem;
  font-weight: 650; line-height: 1.35; white-space: nowrap; border: 1px solid transparent;
}}
.gd-pill.ev {{ background: rgba(43,181,242,.15); color: #6fd0f7; border-color: rgba(43,181,242,.45); }}
.gd-pill.neg {{ background: rgba(239,68,68,.12); color: #f87171; border-color: rgba(239,68,68,.35); }}
.gd-pill.win {{ background: rgba(34,197,94,.14); color: #4ade80; border-color: rgba(34,197,94,.4); }}
.gd-pill.loss {{ background: rgba(239,68,68,.14); color: #f87171; border-color: rgba(239,68,68,.4); }}
.gd-pill.pending {{ background: rgba(245,158,11,.14); color: #fbbf24; border-color: rgba(245,158,11,.4); }}
.gd-pill.void {{ background: rgba(148,163,184,.14); color: #cbd5e1; border-color: rgba(148,163,184,.35); }}
.gd-pill.live {{ background: rgba(239,68,68,.18); color: #fca5a5; border-color: rgba(239,68,68,.5); }}
.gd-pill.info {{ background: rgba(148,163,184,.10); color: #cbd5e1; border-color: {BORDER}; }}
.gd-pill.nba {{ background: rgba(43,181,242,.15); color: #6fd0f7; border-color: rgba(43,181,242,.45); }}
.gd-pill.nfl {{ background: rgba(34,197,94,.14); color: #4ade80; border-color: rgba(34,197,94,.4); }}
.gd-pill.warn {{ background: rgba(245,158,11,.16); color: #fbbf24; border-color: rgba(245,158,11,.5); }}

/* ---- list rows (pending / history) ---- */
.gd-list-row {{
  display: flex; align-items: center; justify-content: space-between; gap: .8rem;
  padding: .55rem .1rem; border-bottom: 1px solid #1c263a;
}}
.gd-list-row:last-child {{ border-bottom: none; }}
.gd-list-row .gd-right {{ display: flex; align-items: center; gap: .9rem; white-space: nowrap; }}
.gd-pos {{ color: #4ade80; font-weight: 600; }}
.gd-neg {{ color: #f87171; font-weight: 600; }}
.gd-zero {{ color: #cbd5e1; font-weight: 600; }}

/* ---- widgets ---- */
[data-testid="stBaseButton-primary"], [data-testid="stBaseButton-primaryFormSubmit"] {{
  background: {ACCENT} !important; border-color: {ACCENT} !important; color: #06121c !important;
  font-weight: 650 !important;
}}
[data-testid="stBaseButton-primary"]:hover, [data-testid="stBaseButton-primaryFormSubmit"]:hover {{
  background: #52c4f5 !important; border-color: #52c4f5 !important;
}}
[data-testid="stBaseButton-secondary"], [data-testid="stBaseButton-secondaryFormSubmit"] {{
  background: transparent !important; border: 1px solid #2c3a55 !important; color: #d6e6f5 !important;
}}
[data-testid="stBaseButton-secondary"]:hover, [data-testid="stBaseButton-secondaryFormSubmit"]:hover {{
  border-color: {ACCENT} !important; color: #fff !important;
}}
[data-testid="stExpander"] details {{
  background: #0f1622; border: 1px solid {BORDER} !important; border-radius: 10px;
}}
[data-testid="stExpander"] summary p {{ font-weight: 600; }}
[data-testid="stForm"] {{ border: none !important; padding: 0 !important; }}
[data-testid="stChatMessageAvatarAssistant"] {{ background: {ACCENT} !important; color: #06121c !important; }}
[data-testid="stChatMessageAvatarUser"] {{ background: #2c3a55 !important; color: #e6edf5 !important; }}
[data-testid="stChatMessageContent"] {{ padding-right: .6rem; }}
[data-testid="stChatMessage"] {{
  background: #0f1622; border: 1px solid {BORDER}; border-radius: 10px;
}}
[data-testid="stCaptionContainer"] {{ color: {MUTED}; }}
hr {{ border-color: #1c263a !important; }}

/* ---- header sport switcher: compact dark segmented pill, no widget label ---- */
.st-key-gd_sport_switcher {{
  background: #0f1622;
  border: 1px solid {BORDER};
  border-radius: 999px;
  padding: .16rem;
}}
.st-key-gd_sport_switcher [data-testid="stWidgetLabel"],
.st-key-gd_sport_switcher label[data-testid="stWidgetLabel"] {{
  display: none !important;
  height: 0 !important;
  margin: 0 !important;
  padding: 0 !important;
}}
.st-key-gd_sport_switcher [data-testid="stRadio"] {{
  background: transparent;
}}
.st-key-gd_sport_switcher div[role="radiogroup"] {{
  display: flex !important;
  flex-direction: row !important;
  gap: .12rem !important;
  align-items: center;
  background: transparent !important;
  border: none !important;
  padding: 0 !important;
  min-height: 0 !important;
}}
.st-key-gd_sport_switcher div[role="radiogroup"] > label {{
  margin: 0 !important;
  padding: .28rem .72rem !important;
  border-radius: 999px !important;
  background: transparent !important;
  border: 1px solid transparent !important;
  min-height: 0 !important;
  flex: 1 1 auto;
  justify-content: center;
}}
.st-key-gd_sport_switcher div[role="radiogroup"] > label p {{
  font-size: .82rem !important;
  font-weight: 650 !important;
  color: {MUTED} !important;
}}
.st-key-gd_sport_switcher div[role="radiogroup"] > label:has(input:checked),
.st-key-gd_sport_switcher div[role="radiogroup"] > label[aria-checked="true"] {{
  background: rgba(43,181,242,.18) !important;
  border-color: rgba(43,181,242,.45) !important;
}}
.st-key-gd_sport_switcher div[role="radiogroup"] > label:has(input:checked) p,
.st-key-gd_sport_switcher div[role="radiogroup"] > label[aria-checked="true"] p {{
  color: #ffffff !important;
}}
.st-key-gd_sport_switcher div[role="radiogroup"] input {{
  position: absolute !important;
  opacity: 0 !important;
  width: 0 !important;
  height: 0 !important;
  pointer-events: none !important;
}}

.gd-footer {{
  text-align: center; color: #5d6b84; font-size: 12px; padding: 1.4rem 0 .4rem;
  border-top: 1px solid #1c263a; margin-top: 1.6rem;
}}
</style>
"""


def inject_theme():
    st.markdown(_CSS, unsafe_allow_html=True)


def esc(value):
    return html.escape(str(value if value is not None else ""))


def pill(text, kind="ev"):
    return f'<span class="gd-pill {kind}">{esc(text)}</span>'


def money_class(value):
    try:
        v = float(value or 0)
    except (TypeError, ValueError):
        v = 0.0
    return "gd-pos" if v > 0 else ("gd-neg" if v < 0 else "gd-zero")


def html_block(markup):
    st.markdown(markup, unsafe_allow_html=True)


def hero_html(kicker, title, meta_html=""):
    """Glowing banner markup. ``meta_html`` may contain <b> highlights (already escaped)."""
    return (
        f'<div class="gd-hero"><div class="gd-kicker">{esc(kicker)}</div>'
        f'<div class="gd-title">{esc(title)}</div>'
        + (f'<div class="gd-meta">{meta_html}</div>' if meta_html else "")
        + "</div>"
    )


def hero(kicker, title, meta_html=""):
    html_block(hero_html(kicker, title, meta_html))


def section(title, sub=None):
    html_block(
        f'<div class="gd-section">{esc(title)}</div>'
        + (f'<div class="gd-section-sub">{esc(sub)}</div>' if sub else "")
    )


@contextmanager
def card(key):
    """A styled card: ``with card("gdcard_account"): ...``. Keys must start with gdcard_
    (a unique prefix: widget keys such as ``card_bankroll`` must not pick up card styling)."""
    with st.container(key=key):
        yield


def header(subtitle):
    html_block(
        f'<div class="gd-header">{LOGO_SVG}<div><h1>{esc(APP_TITLE)}</h1>'
        f'<div class="gd-sub">{esc(subtitle)}</div></div></div>'
    )


def rail_logo():
    html_block(f'<div class="gd-rail-logo">{LOGO_SVG}</div>')


def profit_chart(df, x, y, x_type="Q", x_title=""):
    """Cyan line with a soft gradient fill (cumulative profit)."""
    import altair as alt

    gradient = alt.Gradient(
        gradient="linear",
        stops=[alt.GradientStop(color="rgba(43,181,242,0.02)", offset=0),
               alt.GradientStop(color="rgba(43,181,242,0.38)", offset=1)],
        x1=1, x2=1, y1=1, y2=0,
    )
    base = alt.Chart(df).encode(
        x=alt.X(f"{x}:{x_type}", title=x_title,
                axis=alt.Axis(format="d", tickMinStep=1) if x_type == "Q"
                else alt.Axis(format="%b %d", tickCount="day")),
        y=alt.Y(f"{y}:Q", title="Profit ($)", stack=None),
        tooltip=[alt.Tooltip(f"{x}:{x_type}", title=x_title or x),
                 alt.Tooltip(f"{y}:Q", title="Profit ($)", format="+.2f")],
    )
    chart = (
        base.mark_area(color=gradient, interpolate="linear")
        + base.mark_line(color=ACCENT, strokeWidth=2.5, interpolate="linear")
        + base.mark_point(color=ACCENT, filled=True, size=28)
    ).properties(height=280, width="container").configure(background="transparent")
    st.altair_chart(chart, use_container_width=True)


def footer(lines):
    html_block('<div class="gd-footer">' + "<br>".join(esc(l) for l in lines) + "</div>")
