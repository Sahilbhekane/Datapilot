"""Plotly figures for DataPilot. Each function returns a figure, or None when there is nothing to show."""
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go

BEFORE, AFTER, ACCENT = "#94A3B8", "#6366F1", "#6366F1"


def _tidy(fig, height=320):
    fig.update_layout(height=height, margin=dict(l=10, r=10, t=50, b=10), legend_title_text="",
                      paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                      font=dict(family="Inter, system-ui, sans-serif", size=13), colorway=[ACCENT, "#94A3B8", "#F59E0B"],
                      title=dict(font=dict(size=15)))
    fig.update_xaxes(gridcolor="rgba(148,163,184,.25)"); fig.update_yaxes(gridcolor="rgba(148,163,184,.25)")
    return fig


def missing_bar(df: pd.DataFrame):
    m = df.isna().sum()
    m = m[m > 0].sort_values()
    if m.empty:
        return None
    fig = px.bar(x=m.values, y=m.index.astype(str), orientation="h", title="Missing values per column", color_discrete_sequence=[ACCENT],
                 labels={"x": "Missing values", "y": ""})
    return _tidy(fig, max(240, 32 * len(m) + 110))


def distribution(df: pd.DataFrame, col, bounds=None):
    s = df[col].dropna()
    if s.empty:
        return None
    fig = px.histogram(s.to_frame(str(col)), x=str(col), marginal="box", title=f"Distribution of {col}", color_discrete_sequence=[ACCENT])
    if bounds is not None:
        for b in bounds:
            fig.add_vline(x=float(b), line_dash="dash", line_color="crimson")
    return _tidy(fig, 360)


def value_counts_bar(series: pd.Series, title: str, top: int = 15):
    vc = series.dropna().astype(str).value_counts().head(top).sort_values()
    if vc.empty:
        return None
    fig = px.bar(x=vc.values, y=vc.index, orientation="h", title=title, color_discrete_sequence=[ACCENT], labels={"x": "Rows", "y": ""})
    return _tidy(fig, max(220, 28 * len(vc) + 100))


def score_breakdown(before: dict, after: dict):
    names = ["completeness", "uniqueness", "consistency", "score"]
    labels = ["Completeness", "Uniqueness", "Consistency", "Overall"]
    fig = go.Figure([
        go.Bar(name="Before", x=labels, y=[before[n] for n in names], marker_color=BEFORE),
        go.Bar(name="After", x=labels, y=[after[n] for n in names], marker_color=AFTER),
    ])
    fig.update_layout(barmode="group", title="Data quality (0-100)", yaxis_range=[0, 100])
    return _tidy(fig)


def before_after_missing(before: pd.DataFrame, after: pd.DataFrame):
    cols = [c for c in before.columns if before[c].isna().sum() or (c in after.columns and after[c].isna().sum())]
    if not cols:
        return None
    b = [int(before[c].isna().sum()) for c in cols]
    a = [int(after[c].isna().sum()) if c in after.columns else 0 for c in cols]
    fig = go.Figure([
        go.Bar(name="Before", x=[str(c) for c in cols], y=b, marker_color=BEFORE),
        go.Bar(name="After", x=[str(c) for c in cols], y=a, marker_color=AFTER),
    ])
    fig.update_layout(barmode="group", title="Missing values: before vs after")
    return _tidy(fig)


def overlay_hist(before: pd.DataFrame, after: pd.DataFrame, col):
    if col not in before.columns or col not in after.columns:
        return None
    fig = go.Figure([
        go.Histogram(x=before[col].dropna(), name="Before", opacity=0.6, marker_color=BEFORE),
        go.Histogram(x=after[col].dropna(), name="After", opacity=0.6, marker_color=AFTER),
    ])
    fig.update_layout(barmode="overlay", title=f"{col}: before vs after")
    return _tidy(fig)


def join_bar(rep: dict):
    fig = go.Figure(go.Bar(
        x=[rep["matched_left"], rep["unmatched_left"], rep["unmatched_right"]],
        y=["Your rows that match", "Your rows with no match", "Other table: rows with no match"],
        orientation="h", marker_color=[ACCENT, "#F59E0B", "#94A3B8"]))
    fig.update_layout(title="Join match overview", showlegend=False, yaxis_autorange="reversed")
    return _tidy(fig, 230)
