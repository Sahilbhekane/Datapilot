"""DataPilot cleaning engine: detection, options, operations, preview, export.
Pure pandas, no UI, so it can be unit-tested and reused (CLI, API, Streamlit)."""
from __future__ import annotations

import io
import re
import warnings

import numpy as np
import pandas as pd


# ---------- Loading & profiling ----------
def load_file(file) -> pd.DataFrame:
    name = file.name.lower()
    if name.endswith(".csv"):
        return pd.read_csv(file)
    if name.endswith((".xlsx", ".xls")):
        return pd.read_excel(file)
    raise ValueError("Unsupported file type. Upload CSV or Excel.")


def profile(df: pd.DataFrame) -> dict:
    return {
        "rows": len(df),
        "cols": df.shape[1],
        "size_kb": round(df.memory_usage(deep=True).sum() / 1024, 1),
    }


def column_summary(df: pd.DataFrame) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "dtype": df.dtypes.astype(str),
            "missing": df.isna().sum(),
            "unique": df.nunique(),
            "sample": [str(df[c].dropna().iloc[0]) if df[c].notna().any() else "" for c in df.columns],
        }
    )


# ---------- Issue detection ----------
def _text_cols(df):
    return [c for c in df.columns if pd.api.types.is_string_dtype(df[c]) or df[c].dtype == object]


def _iqr_bounds(s: pd.Series):
    q1, q3 = s.quantile(0.25), s.quantile(0.75)
    iqr = q3 - q1
    return q1 - 1.5 * iqr, q3 + 1.5 * iqr


_CURRENCY_RE = re.compile(r"(?i)(?<![a-z])(?:rs|inr|usd|eur|gbp)\.?(?![a-z])|[$€£¥₹]")


def _parse_one(v):
    if v is None or v is pd.NA:
        return np.nan
    t = str(v).strip()
    if not t:
        return np.nan
    neg = bool(re.fullmatch(r"\(.*\)", t))  # accounting negative: (300)
    if neg:
        t = t[1:-1]
    t = re.sub(r"[,\s%]", "", _CURRENCY_RE.sub("", t))
    try:
        x = float(t)
    except ValueError:
        return np.nan
    if not np.isfinite(x):
        return np.nan
    return -x if neg else x


def parse_numeric_text(s: pd.Series) -> pd.Series:
    """Parse numbers stored as text: handles $ € £ ¥ ₹ and Rs/INR/USD prefixes, thousands separators
    (incl. Indian 1,00,000), %, spaces and accounting negatives like (300). Unparseable -> NaN.
    Uses Python's re (not pandas' regex engine) so behaviour is identical across pandas versions.
    Note: '45%' becomes 45, not 0.45."""
    return pd.to_numeric(s.map(_parse_one), errors="coerce").astype("float64")


def _has_leading_zeros(s: pd.Series) -> bool:
    """IDs, zip codes and phone numbers like 00123 must not be turned into numbers."""
    return bool(s.str.match(r"^\s*0\d+\s*$").mean() > 0.05)


def parse_dates(s: pd.Series, dayfirst: bool = False) -> pd.Series:
    """Parse mixed-format date strings. ISO dates (2026-11-10) are never day-first swapped."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        t = s.astype("string").str.strip()
        iso = t.str.match(r"^\d{4}-\d{1,2}-\d{1,2}", na=False)
        dt = pd.Series(pd.NaT, index=t.index, dtype="datetime64[ns]")
        if iso.any():
            dt[iso] = pd.to_datetime(t[iso], errors="coerce", format="mixed", dayfirst=False)
        if (~iso).any():
            dt[~iso] = pd.to_datetime(t[~iso], errors="coerce", format="mixed", dayfirst=dayfirst)
    return dt


def suggest_mapping(series: pd.Series) -> dict:
    """Suggest a canonical spelling for every distinct value: merges case variants and
    unambiguous 1-2 letter abbreviations (M -> Male) into the most common spelling."""
    vals = series.dropna().astype(str).str.strip()
    vals = vals[vals != ""]
    if vals.empty:
        return {}
    lower = vals.str.lower()
    rep = vals.groupby(lower).agg(lambda x: x.value_counts().idxmax())
    kc = lower.value_counts()
    target = {}
    for k in kc.index:
        t = k
        if len(k) <= 2:
            cands = [w for w in kc.index if len(w) > len(k) and w.startswith(k)]
            if len(cands) == 1:
                t = cands[0]
        target[k] = rep[t]
    return {v: target[v.lower()] for v in vals.unique()}


OUTLIER_METHODS = {
    "iqr": "IQR rule (1.5×IQR)",
    "zscore": "Z-score (mean ± 3 std)",
    "mad": "Modified Z-score (median/MAD, robust to extreme values)",
}


def outlier_bounds(s: pd.Series, method: str = "iqr"):
    """Lower/upper bounds for a numeric series. Falls back to IQR if the spread is zero."""
    if method == "zscore":
        sd = s.std()
        if sd and not np.isnan(sd):
            return s.mean() - 3 * sd, s.mean() + 3 * sd
    elif method == "mad":
        med = s.median()
        mad = (s - med).abs().median()
        if mad:
            d = 3.5 * mad / 0.6745
            return med - d, med + d
    return _iqr_bounds(s)


def detect_issues(df: pd.DataFrame) -> list[dict]:
    issues = []

    def add(kind, column, count, text, hint):
        issues.append(dict(id=f"{kind}::{column}", kind=kind, column=column, count=int(count), text=text, hint=hint))

    for c in df.columns:
        n = df[c].isna().sum()
        if n:
            add("missing", c, n, f"{n} missing values in '{c}'", "Missing values can bias averages and break downstream joins.")

    d = df.duplicated().sum()
    if d:
        add("duplicates", None, d, f"{d} duplicate rows", "Exact duplicate rows usually come from double entry or bad merges.")

    for c in _text_cols(df):
        s = df[c].dropna().astype(str)
        if s.empty:
            continue

        ws = (s != s.str.strip().str.replace(r"\s+", " ", regex=True)).sum()
        if ws:
            add("whitespace", c, ws, f"{ws} values in '{c}' have extra spaces", "Leading/trailing/double spaces make identical values look different.")

        nums = parse_numeric_text(s)
        if nums.notna().mean() > 0.9 and not _has_leading_zeros(s):
            add("numeric_text", c, len(s), f"'{c}' looks numeric but is stored as text",
                "Text numbers can't be summed or sorted. Currency symbols, commas and % signs will be stripped.")
            continue

        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            try:
                parsed = pd.to_datetime(s, errors="coerce", format="mixed")
            except Exception:
                parsed = pd.Series(dtype="datetime64[ns]")
        if len(parsed) and parsed.notna().mean() > 0.9 and s.str.contains(r"\d").all():
            add("date_text", c, len(s), f"'{c}' contains dates stored as text", "Dates as text often mix formats (DD/MM vs MM/DD).")
            continue

        stripped = s.str.strip()
        if stripped.nunique() <= max(50, 0.05 * len(s)):
            changed = {k: v for k, v in suggest_mapping(stripped).items() if k != v}
            if changed:
                ex = ", ".join(f"{k}→{v}" for k, v in list(changed.items())[:4])
                add("inconsistent_text", c, len(changed), f"{len(changed)} inconsistent spellings in '{c}' (e.g. {ex})",
                    "Different cases or abbreviations (M vs Male) are counted as separate categories.")

    for c in df.select_dtypes(include="number").columns:
        s = df[c].dropna()
        if s.nunique() < 5:
            continue
        lo, hi = _iqr_bounds(s)
        n = ((s < lo) | (s > hi)).sum()
        if n:
            add("outliers", c, n, f"{n} possible outliers in '{c}'", f"Values outside {lo:.2f} to {hi:.2f} (1.5×IQR rule). They may be real, so review before removing.")

    return issues


def quality_breakdown(df: pd.DataFrame, issues: list | None = None) -> dict:
    """Measurable, rule-based quality metrics (0-100). No AI judgment involved."""
    if df.empty:
        return dict(completeness=0.0, uniqueness=0.0, consistency=0.0, score=0.0)
    completeness = 1 - df.isna().sum().sum() / df.size
    uniqueness = 1 - df.duplicated().sum() / len(df)
    fmt_kinds = {"whitespace", "numeric_text", "date_text", "inconsistent_text"}
    bad_cols = {i["column"] for i in (issues if issues is not None else detect_issues(df)) if i["kind"] in fmt_kinds}
    consistency = 1 - len(bad_cols) / df.shape[1]
    return dict(
        completeness=round(100 * completeness, 1),
        uniqueness=round(100 * uniqueness, 1),
        consistency=round(100 * consistency, 1),
        score=round(100 * (0.4 * completeness + 0.3 * uniqueness + 0.3 * consistency), 1),
    )


def quality_score(df: pd.DataFrame) -> float:
    return quality_breakdown(df)["score"]


# ---------- Options offered to the user ----------
OPTIONS = {
    "missing": [
        ("drop_rows", "Remove rows with missing values"),
        ("fill_mean", "Fill with the mean"),
        ("fill_median", "Fill with the median"),
        ("fill_mode", "Fill with the most common value"),
        ("fill_custom", "Fill with a custom value"),
        ("ignore", "Leave unchanged"),
    ],
    "duplicates": [
        ("keep_first", "Remove duplicates, keep first occurrence"),
        ("keep_last", "Remove duplicates, keep last occurrence"),
        ("drop_all", "Remove every copy (keep none)"),
        ("ignore", "Ignore"),
    ],
    "whitespace": [("trim", "Trim and collapse spaces"), ("ignore", "Ignore")],
    "numeric_text": [("to_numeric", "Convert to numbers (unparseable become empty)"), ("ignore", "Ignore")],
    "date_text": [
        ("date_dayfirst", "Convert to dates, read ambiguous ones as DD/MM"),
        ("date_monthfirst", "Convert to dates, read ambiguous ones as MM/DD"),
        ("ignore", "Ignore"),
    ],
    "inconsistent_text": [
        ("map_values", "Review and edit suggested value mapping"),
        ("most_common", "Use the most common spelling of each value"),
        ("title", "Title Case"),
        ("upper", "UPPER CASE"),
        ("lower", "lower case"),
        ("ignore", "Ignore"),
    ],
    "outliers": [
        ("cap", "Cap values at the IQR bounds"),
        ("remove", "Remove rows with outliers"),
        ("ignore", "Leave unchanged"),
    ],
}


def options_for(issue: dict, df: pd.DataFrame):
    opts = list(OPTIONS[issue["kind"]])
    if issue["kind"] == "missing" and not pd.api.types.is_numeric_dtype(df[issue["column"]]):
        opts = [o for o in opts if o[0] not in ("fill_mean", "fill_median")]
    return opts


# ---------- Operations (always return a NEW dataframe) ----------
def apply_op(df: pd.DataFrame, kind: str, column, action: str, value=None, tables: dict | None = None) -> pd.DataFrame:
    if kind == "transform":  # column tools, joins, reshaping: see transforms.py
        import transforms as T
        return T.apply_transform(df, action, value, tables)
    out = df.copy()
    if action == "ignore":
        return out

    if kind == "missing":
        if action == "drop_rows":
            return out.dropna(subset=[column])
        if action == "fill_mean":
            out[column] = out[column].fillna(out[column].mean())
        elif action == "fill_median":
            out[column] = out[column].fillna(out[column].median())
        elif action == "fill_mode":
            out[column] = out[column].fillna(out[column].mode().iloc[0])
        elif action == "fill_custom":
            if value in (None, ""):
                raise ValueError("Enter a custom value first.")
            if pd.api.types.is_numeric_dtype(out[column]):
                value = pd.to_numeric(value)
            out[column] = out[column].fillna(value)

    elif kind == "duplicates":
        keep = {"keep_first": "first", "keep_last": "last", "drop_all": False}[action]
        out = out.drop_duplicates(keep=keep)

    elif kind == "whitespace":
        out[column] = out[column].map(lambda v: re.sub(r"\s+", " ", v).strip() if isinstance(v, str) else v)

    elif kind == "numeric_text":
        out[column] = parse_numeric_text(out[column])

    elif kind == "date_text":
        out[column] = parse_dates(out[column], action == "date_dayfirst").dt.strftime(value or "%Y-%m-%d")

    elif kind == "inconsistent_text":
        stripped = out[column].astype("string").str.strip()
        if action == "map_values":
            out[column] = stripped.map(value or {}).fillna(stripped)
        elif action == "most_common":
            key = stripped.str.lower()
            canon = stripped.groupby(key).agg(lambda x: x.value_counts().idxmax())
            out[column] = key.map(canon)
        else:
            out[column] = getattr(stripped.str, action)()

    elif kind == "outliers":
        lo, hi = outlier_bounds(out[column].dropna(), value or "iqr")
        if action == "cap":
            out[column] = out[column].clip(lo, hi)
        elif action == "remove":
            out = out[out[column].isna() | out[column].between(lo, hi)]

    elif kind == "drop_columns":
        out = out.drop(columns=column)

    return out


# ---------- Recipes (replayable cleaning steps) ----------
def op_record(kind, column, action, value=None, label="") -> dict:
    return dict(kind=kind, column=column, action=action, value=value, label=label)


def _apply_recorded(cur: pd.DataFrame, op: dict, tables: dict | None) -> pd.DataFrame:
    """Validate and apply one recorded op (shared by replay_recipe and run_recipe)."""
    kind, col, action = op["kind"], op.get("column"), op["action"]
    if kind == "transform":
        return apply_op(cur, kind, None, action, op.get("value"), tables)
    valid = {"drop_columns": {"drop"}}.get(kind) or {a for a, _ in OPTIONS.get(kind, [])}
    if action not in valid:
        raise ValueError(f"unknown action '{action}' for '{kind}'")
    cols = col if isinstance(col, list) else [col]
    missing = [c for c in cols if c is not None and c not in cur.columns]
    if missing:
        raise ValueError(f"column(s) not found: {missing}")
    return apply_op(cur, kind, col, action, op.get("value"))


def _op_label(op) -> str:
    return op.get("label", "?") if isinstance(op, dict) else "?"


def replay_recipe(df: pd.DataFrame, ops: list[dict], tables: dict | None = None):
    """Apply recorded ops in order. Returns (steps, errors); steps = [(before, after, op)].
    Steps that cannot run on this dataset (e.g. missing column or table) are skipped and reported."""
    steps, errors, cur = [], [], df
    for n, op in enumerate(ops, 1):
        try:
            nxt = _apply_recorded(cur, op, tables)
        except Exception as e:  # noqa: BLE001
            errors.append(f"Step {n} ({_op_label(op)}): {e}")
            continue
        steps.append((cur, nxt, op))
        cur = nxt
    return steps, errors


def run_recipe(df: pd.DataFrame, ops: list[dict], tables: dict | None = None):
    """Like replay_recipe but keeps no intermediate copies, so it is safe for big data.
    Returns (final_df, errors, applied_count)."""
    errors, applied, cur = [], 0, df
    for n, op in enumerate(ops, 1):
        try:
            cur = _apply_recorded(cur, op, tables)
            applied += 1
        except Exception as e:  # noqa: BLE001
            errors.append(f"Step {n} ({_op_label(op)}): {e}")
    return cur, errors, applied


def recipe_to_json(ops: list[dict]) -> str:
    import json
    return json.dumps({"version": 1, "ops": ops}, indent=2, default=str)


def recipe_from_json(text: str) -> list[dict]:
    import json
    data = json.loads(text)
    ops = data.get("ops") if isinstance(data, dict) else None
    if not isinstance(ops, list) or not all(isinstance(o, dict) for o in ops):
        raise ValueError("Not a DataPilot recipe file.")
    return ops


# ---------- Preview ----------
def preview(before: pd.DataFrame, after: pd.DataFrame, column):
    """Return (message, dataframe) describing what would change."""
    if list(after.columns) != list(before.columns):
        gone = [c for c in before.columns if c not in after.columns]
        return f"Columns removed: {', '.join(map(str, gone))}", pd.DataFrame()
    if len(after) != len(before):
        removed = before.loc[~before.index.isin(after.index)]
        return f"{len(removed)} rows would be removed", removed
    if column is None:
        return "No changes", pd.DataFrame()
    b = before[column].astype("string")
    a = after[column].astype("string")
    mask = b.fillna("∅") != a.fillna("∅")
    diff = pd.DataFrame({"Original": b[mask], "Proposed": a[mask]})
    return f"{int(mask.sum())} values would change", diff


# ---------- Export ----------
def to_csv_bytes(df: pd.DataFrame) -> bytes:
    return df.to_csv(index=False).encode("utf-8")


def to_excel_bytes(df: pd.DataFrame, highlight: bool = True) -> bytes:
    """Formatted workbook: styled header, freeze panes, filters, widths, number formats,
    and (optionally) yellow = still empty, orange = possible outlier."""
    from openpyxl.styles import Font, PatternFill
    from openpyxl.utils import get_column_letter

    yellow = PatternFill("solid", fgColor="FFF2CC")
    orange = PatternFill("solid", fgColor="F8CBAD")
    do_hl = highlight and df.size <= 500_000
    buf = io.BytesIO()
    with pd.ExcelWriter(buf, engine="openpyxl") as xw:
        df.to_excel(xw, index=False, sheet_name="Cleaned")
        ws = xw.sheets["Cleaned"]
        for cell in ws[1]:
            cell.font = Font(bold=True, color="FFFFFF")
            cell.fill = PatternFill("solid", fgColor="1F4E78")
        ws.freeze_panes = "A2"
        ws.auto_filter.ref = ws.dimensions
        for j, col in enumerate(df.columns, start=1):
            s = df[col]
            width = max([len(str(col))] + [len(str(v)) for v in s.head(200).dropna()]) + 2
            ws.column_dimensions[get_column_letter(j)].width = min(width, 50)
            is_num = pd.api.types.is_numeric_dtype(s) and not pd.api.types.is_bool_dtype(s)
            fmt, bounds = None, None
            if is_num:
                whole = pd.api.types.is_integer_dtype(s) or bool((s.dropna() % 1 == 0).all())
                is_id = re.search(r"(^|_|\s)(id|code|year|zip|pin)($|_|\s)", str(col).lower())
                fmt = "0" if (whole and is_id) else ("#,##0" if whole else "#,##0.00")
                if do_hl and s.nunique() >= 5:
                    bounds = _iqr_bounds(s.dropna())
            for i, v in enumerate(s.tolist(), start=2):
                cell = ws.cell(row=i, column=j)
                if fmt and not pd.isna(v):
                    cell.number_format = fmt
                if do_hl:
                    if pd.isna(v) or (isinstance(v, str) and v.strip() == ""):
                        cell.fill = yellow
                    elif bounds and (v < bounds[0] or v > bounds[1]):
                        cell.fill = orange
        if do_hl:
            leg = xw.book.create_sheet("Legend")
            leg["A1"], leg["A1"].fill = "Yellow = value is still empty", yellow
            leg["A2"], leg["A2"].fill = "Orange = possible outlier (1.5×IQR rule)", orange
            leg.column_dimensions["A"].width = 45
    return buf.getvalue()


def build_report(original: pd.DataFrame, cleaned: pd.DataFrame, labels: list[str]) -> str:
    lines = [
        "DataPilot cleaning report",
        "=" * 25,
        f"Rows: {len(original)} -> {len(cleaned)}",
        f"Missing cells: {int(original.isna().sum().sum())} -> {int(cleaned.isna().sum().sum())}",
        f"Quality score: {quality_score(original)} -> {quality_score(cleaned)}",
        "",
        "Operations performed:",
    ]
    lines += [f"{i}. {t}" for i, t in enumerate(labels, 1)] or ["(none)"]
    return "\n".join(lines)
