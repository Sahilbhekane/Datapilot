"""Standalone HTML cleaning report (charts load Plotly from a CDN)."""
import html
from datetime import datetime

import pandas as pd

import engine as E
import viz as V


def build_html_report(original: pd.DataFrame, cleaned: pd.DataFrame, labels: list[str],
                      ob: dict | None = None, cb: dict | None = None) -> str:
    ob = ob or E.quality_breakdown(original)
    cb = cb or E.quality_breakdown(cleaned)
    charts, first = [], True
    for fig in (V.score_breakdown(ob, cb), V.before_after_missing(original, cleaned)):
        if fig is not None:
            charts.append(fig.to_html(full_html=False, include_plotlyjs="cdn" if first else False))
            first = False
    ops = "".join(f"<li>{html.escape(l)}</li>" for l in labels) or "<li>No operations performed.</li>"
    left = E.detect_issues(cleaned)
    remaining = "".join(f"<li>{html.escape(i['text'])}</li>" for i in left) or "<li>None detected.</li>"
    return f"""<!doctype html><html><head><meta charset="utf-8"><title>DataPilot report</title>
<style>body{{font-family:system-ui,sans-serif;max-width:900px;margin:2rem auto;padding:0 1rem;color:#222}}
.k{{display:flex;gap:1rem;flex-wrap:wrap}}.k div{{border:1px solid #ddd;border-radius:8px;padding:.8rem 1.2rem}}
.k b{{display:block;font-size:1.6rem}}h1{{margin-bottom:0}}small{{color:#777}}</style></head><body>
<h1>DataPilot cleaning report</h1><small>Generated {datetime.now():%Y-%m-%d %H:%M}</small>
<div class="k"><div><b>{ob['score']} → {cb['score']}</b>Quality score</div>
<div><b>{len(original)} → {len(cleaned)}</b>Rows</div>
<div><b>{original.shape[1]} → {cleaned.shape[1]}</b>Columns</div>
<div><b>{int(original.isna().sum().sum())} → {int(cleaned.isna().sum().sum())}</b>Missing cells</div></div>
{''.join(charts)}<h2>Operations performed</h2><ol>{ops}</ol>
<h2>Issues still detected</h2><ul>{remaining}</ul></body></html>"""
