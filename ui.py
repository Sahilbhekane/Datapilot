"""Front-end helpers: styling, landing page, progress tracker, gauge. Pure presentation, no cleaning logic.

Styling is theme-neutral on purpose: text always inherits Streamlit's own colour, and boxes are faint tints of that
same colour over whatever background Streamlit is showing, so everything stays readable in light and dark mode."""
import html

import plotly.graph_objects as go
import streamlit as st

ACCENT = "#6366F1"

KINDS = {  # issue kind -> label
    "duplicates": "Duplicates",
    "missing": "Missing values",
    "numeric_text": "Numbers as text",
    "date_text": "Dates as text",
    "inconsistent_text": "Inconsistent text",
    "whitespace": "Extra spaces",
    "outliers": "Outliers",
}
RANK = {k: i for i, k in enumerate(KINDS)}
DOTS = {"high": ":red[●]", "medium": ":orange[●]", "low": ":blue[●]", "info": ":gray[●]"}
SEVERITY_LEGEND = ":red[●] High  &nbsp; :orange[●] Medium  &nbsp; :blue[●] Low  &nbsp; :gray[●] For review"


def severity(issue: dict, n_rows: int) -> str:
    kind, pct = issue["kind"], issue["count"] / max(n_rows, 1) * 100
    if kind == "missing":
        return "high" if pct > 5 else "medium"
    if kind == "duplicates":
        return "high" if pct > 1 else "medium"
    if kind in ("numeric_text", "date_text"):
        return "medium"
    if kind == "outliers":
        return "info"
    return "low"


CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap');
html, body, [class*="css"], .stMarkdown { font-family: 'Inter', system-ui, -apple-system, 'Segoe UI', sans-serif; }
.block-container { padding-top: 3.4rem; max-width: 1240px; }
footer { visibility: hidden; }
[data-testid="stSidebar"] { border-right: 1px solid color-mix(in srgb, currentColor 14%, transparent); }

.dp-brand { display: flex; align-items: center; gap: .6rem; font-weight: 700; font-size: 1.3rem; letter-spacing: -.01em; }
.dp-logo { width: 30px; height: 30px; border-radius: 8px; background: linear-gradient(135deg,#4F46E5,#7C3AED); color: #fff;
           display: grid; place-items: center; font-size: 1rem; font-weight: 700; }
.dp-tag { opacity: .65; font-size: .82rem; margin: .2rem 0 1rem; }

.dp-hero { background: linear-gradient(135deg,#4F46E5 0%,#7C3AED 100%); padding: 2.4rem 2.6rem; border-radius: 18px; margin-bottom: 1.4rem; }
.dp-hero, .dp-hero h1, .dp-hero p, .dp-hero span { color: #fff !important; }
.dp-hero h1 { font-size: 2.7rem; margin: .5rem 0 .4rem; padding: 0; letter-spacing: -.02em; }
.dp-hero p { font-size: 1.1rem; opacity: .93; max-width: 680px; margin: 0; line-height: 1.55; }
.dp-pill { display: inline-block; background: rgba(255,255,255,.18); padding: .25rem .8rem; border-radius: 999px; font-size: .8rem; font-weight: 500; }

.dp-card { background: color-mix(in srgb, currentColor 4%, transparent); border: 1px solid color-mix(in srgb, currentColor 16%, transparent);
           border-radius: 14px; padding: 1.3rem 1.4rem; height: 100%; }
.dp-num { color: #6366F1; font-weight: 700; letter-spacing: .1em; font-size: .8rem; }
.dp-card h4 { margin: .35rem 0 .3rem; padding: 0; font-size: 1.05rem; }
.dp-card p { opacity: .75; font-size: .92rem; margin: 0; line-height: 1.55; }

.dp-head { display: flex; align-items: baseline; gap: .8rem; flex-wrap: wrap; margin-bottom: .2rem; }
.dp-head h2 { margin: 0; padding: 0; font-size: 1.6rem; letter-spacing: -.01em; }
.dp-head span { opacity: .65; font-size: .9rem; }

.dp-steps { display: flex; gap: .55rem; margin: .6rem 0 1.2rem; flex-wrap: wrap; }
.dp-step { flex: 1; min-width: 160px; display: flex; align-items: center; gap: .65rem; padding: .65rem .9rem; border-radius: 12px;
           border: 1px solid color-mix(in srgb, currentColor 16%, transparent); font-size: .86rem; opacity: .72; }
.dp-step .n { width: 26px; height: 26px; border-radius: 50%; display: grid; place-items: center; flex: none; font-weight: 600; font-size: .8rem;
              background: color-mix(in srgb, currentColor 16%, transparent); }
.dp-step small { display: block; font-size: .74rem; opacity: .8; }
.dp-step.done { opacity: 1; background: rgba(34,197,94,.12); border-color: rgba(34,197,94,.5); }
.dp-step.done .n { background: #22C55E; color: #fff; }
.dp-step.active { opacity: 1; font-weight: 600; background: rgba(99,102,241,.14); border-color: rgba(99,102,241,.6); }
.dp-step.active .n { background: #6366F1; color: #fff; }

.dp-chip { display: inline-block; padding: .22rem .7rem; border-radius: 999px; background: rgba(99,102,241,.14);
           border: 1px solid rgba(99,102,241,.35); font-size: .82rem; font-weight: 500; margin: 0 .4rem .4rem 0; }
.dp-note { opacity: .7; font-size: .85rem; }

button[kind="primary"], [data-testid="stBaseButton-primary"] { background-color: #4F46E5; border-color: #4F46E5; color: #fff; border-radius: 10px; font-weight: 600; }
button[kind="primary"]:hover, [data-testid="stBaseButton-primary"]:hover { background-color: #4338CA; border-color: #4338CA; color: #fff; }
button[kind="secondary"] { border-radius: 10px; }
.stTabs [data-baseweb="tab-list"] { gap: .3rem; }
.stTabs [data-baseweb="tab"] { height: 2.7rem; padding: 0 1rem; font-weight: 500; }
.stTabs [aria-selected="true"] { color: #6366F1 !important; }
.stTabs [data-baseweb="tab-highlight"] { background-color: #6366F1 !important; }
[data-testid="stExpander"] { border-radius: 12px; border: 1px solid color-mix(in srgb, currentColor 16%, transparent); }
[data-testid="stExpander"] summary { font-weight: 500; }
</style>
"""


def inject_css():
    st.markdown(CSS, unsafe_allow_html=True)


def brand():
    st.sidebar.markdown('<div class="dp-brand"><span class="dp-logo">D</span>DataPilot</div>'
                        '<div class="dp-tag">Your data. Your decisions.</div>', unsafe_allow_html=True)


def hero():
    st.markdown(
        '<div class="dp-hero"><span class="dp-pill">AI recommends · You decide · Nothing changes silently</span>'
        "<h1>Clean data like an analyst.</h1>"
        "<p>Upload a messy spreadsheet. DataPilot finds the problems, explains each one, "
        "previews every change and waits for your approval. Every step can be undone.</p></div>",
        unsafe_allow_html=True,
    )


def feature_cards():
    cards = [
        ("01", "Detect", "Missing values, duplicates, bad types, inconsistent text and outliers, found automatically."),
        ("02", "Decide", "Each issue comes with options and a before/after preview. You pick, then press Apply."),
        ("03", "Deliver", "Export clean CSV, Excel or Parquet, a report, a replayable recipe and a runnable Python pipeline."),
    ]
    for col, (num, title, text) in zip(st.columns(3, gap="medium"), cards):
        col.markdown(f'<div class="dp-card"><div class="dp-num">{num}</div><h4>{title}</h4><p>{text}</p></div>', unsafe_allow_html=True)


def dataset_header(name: str, rows: int, cols: int):
    st.markdown(f'<div class="dp-head"><h2>{html.escape(name)}</h2><span>{rows:,} rows · {cols} columns</span></div>', unsafe_allow_html=True)


def tracker(n_issues: int, n_fixes: int):
    stage = 2 if n_fixes else 1
    items = [
        ("Import", "Dataset loaded"),
        ("Review", f"{n_issues} issue(s) found"),
        ("Clean", f"{n_fixes} fix(es) applied"),
        ("Export", "Download results"),
    ]
    out = []
    for i, (t, sub) in enumerate(items):
        cls = "done" if i < stage else ("active" if i == stage else "")
        mark = "✓" if i < stage else str(i + 1)
        out.append(f'<div class="dp-step {cls}"><div class="n">{mark}</div><div>{t}<small>{html.escape(sub)}</small></div></div>')
    st.markdown(f'<div class="dp-steps">{"".join(out)}</div>', unsafe_allow_html=True)


def chips(counts: dict):
    st.markdown("".join(f'<span class="dp-chip">{KINDS[k]} · {n}</span>' for k, n in counts.items()), unsafe_allow_html=True)


def gauge(score: float, before: float):
    fig = go.Figure(go.Indicator(
        mode="gauge+number+delta", value=score,
        delta={"reference": before, "valueformat": ".1f"},
        number={"font": {"size": 34}},
        gauge={"axis": {"range": [0, 100], "tickwidth": 0}, "bar": {"color": ACCENT, "thickness": 0.28},
               "bgcolor": "rgba(0,0,0,0)", "borderwidth": 0,
               "steps": [{"range": [0, 60], "color": "#FEE2E2"}, {"range": [60, 85], "color": "#FEF3C7"},
                         {"range": [85, 100], "color": "#DCFCE7"}]},
    ))
    fig.update_layout(height=170, margin=dict(l=34, r=34, t=18, b=0), paper_bgcolor="rgba(0,0,0,0)")
    return fig
