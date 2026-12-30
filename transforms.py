"""DataPilot transforms: column tools, row filters, combining tables and reshaping.

Every transform is a plain dict of parameters, so it can be previewed, undone, saved in a recipe and
exported as Python. Helpers marked 'standalone' depend only on pandas/numpy/re and are copied verbatim
into exported scripts (see codegen.py), so the script behaves exactly like the app."""
from __future__ import annotations

import operator
import re
from collections import Counter

import numpy as np
import pandas as pd

import engine as E

PRESETS = {
    "number": r"(-?\d[\d,]*\.?\d*)",
    "email": r"([\w.+-]+@[\w-]+\.[\w.-]+)",
    "email_domain": r"@([\w.-]+)",
    "digits": r"(\d+)",
    "year": r"\b(\d{4})\b",
    "first_word": r"^\s*(\S+)",
}
CONDITIONS = ["==", "!=", ">", ">=", "<", "<=", "contains", "startswith", "endswith", "in", "isna", "notna"]
AGG_FUNCS = ["sum", "mean", "median", "min", "max", "count", "nunique", "std"]
NUMERIC_AGGS = {"sum", "mean", "median", "std"}
DATE_PARTS = ["year", "month", "day", "weekday", "quarter", "week", "month_name", "day_name", "year_month"]
JOIN_HOWS = {"left": "Keep all my rows (left join)", "inner": "Only rows that match (inner)",
             "right": "Keep all rows of the other table (right)", "outer": "Keep everything (outer)"}
BOOL_MAP = {"true": True, "yes": True, "y": True, "t": True, "1": True,
            "false": False, "no": False, "n": False, "f": False, "0": False}
_NULL = "__datapilot_null__"


# ---------------- standalone helpers (copied into exported scripts) ----------------
def _mask(s, op, value):
    """Boolean mask for a condition on a column. Text comparisons ignore case and edge spaces."""
    if op == "isna":
        return s.isna()
    if op == "notna":
        return s.notna()
    if op in ("contains", "startswith", "endswith", "in"):
        t = s.astype("string").str.strip().str.lower()
        v = str(value).strip().lower()
        if op == "contains":
            m = t.str.contains(v, regex=False)
        elif op == "startswith":
            m = t.str.startswith(v)
        elif op == "endswith":
            m = t.str.endswith(v)
        else:
            m = t.isin([x.strip().lower() for x in str(value).split(",")])
        return m.fillna(False).astype(bool)
    fns = {"==": operator.eq, "!=": operator.ne, ">": operator.gt, ">=": operator.ge, "<": operator.lt, "<=": operator.le}
    if op not in fns:
        raise ValueError(f"unknown condition '{op}'")
    if pd.api.types.is_numeric_dtype(s) and not pd.api.types.is_bool_dtype(s):
        try:
            v = float(value)
        except (TypeError, ValueError):
            raise ValueError("this column is numeric, so the value must be a number")
        x = s
    elif pd.api.types.is_datetime64_any_dtype(s):
        v, x = pd.to_datetime(value), s
    else:
        x, v = s.astype("string").str.strip().str.lower(), str(value).strip().lower()
    return fns[op](x, v).fillna(op == "!=").astype(bool)


def extract_first(s, pattern):
    """First regex match (group 1 if the pattern has a group, else the whole match) as text."""
    rx = re.compile(pattern)

    def one(v):
        if v is None or v is pd.NA or (isinstance(v, float) and np.isnan(v)):
            return None
        m = rx.search(str(v))
        if not m:
            return None
        return m.group(1) if rx.groups else m.group(0)

    return s.map(one).astype("string")


def split_series(s, delim, max_parts, strip=True):
    """Split text into up to max_parts columns (returned as a DataFrame of text)."""
    rows = [(v.split(delim, max_parts - 1) if isinstance(v, str) else []) for v in s.tolist()]
    width = max([len(r) for r in rows] + [1])
    parts = pd.DataFrame([r + [None] * (width - len(r)) for r in rows], index=s.index, columns=range(width)).astype("string")
    return parts.apply(lambda c: c.str.strip()) if strip else parts


def _typed(v):
    if isinstance(v, (int, float)) and not isinstance(v, bool):
        return v
    t = str(v).strip()
    try:
        f = float(t)
    except ValueError:
        return str(v)
    return int(f) if f.is_integer() and "." not in t and "e" not in t.lower() else f


def conditional_column(mask, then, otherwise, index):
    """IF(mask, then, otherwise). Numbers stay numeric; mixed text/number becomes text."""
    a, b = _typed(then), _typed(otherwise)
    if isinstance(a, str) != isinstance(b, str):
        a, b = str(a), str(b)
    out = pd.Series(np.where(mask.to_numpy(), a, b), index=index)
    return out.astype("string") if isinstance(a, str) else out


def date_part(dt, part):
    d = dt.dt
    if part == "year":
        return d.year.astype("Int64")
    if part == "month":
        return d.month.astype("Int64")
    if part == "day":
        return d.day.astype("Int64")
    if part == "weekday":  # Monday = 0
        return d.weekday.astype("Int64")
    if part == "quarter":
        return d.quarter.astype("Int64")
    if part == "week":
        return d.isocalendar().week.astype("Int64")
    if part == "month_name":
        return d.month_name().astype("string")
    if part == "day_name":
        return d.day_name().astype("string")
    if part == "year_month":
        return d.strftime("%Y-%m").astype("string")
    raise ValueError(f"unknown date part '{part}'")


def safe_merge(left, right, how, left_on, right_on, suffix):
    """Merge where empty keys never match each other (plain pandas matches NaN with NaN)."""
    l = left.copy()
    had_nulls = []
    for c in left_on:
        m = l[c].isna()
        if m.any():
            l[c] = l[c].astype(object)
            l.loc[m, c] = [f"{_NULL}{i}" for i in range(int(m.sum()))]
            had_nulls.append(c)
    r = right
    if had_nulls:
        r = right.copy()
        for c in right_on:
            r[c] = r[c].astype(object)
    out = l.merge(r, how=how, left_on=list(left_on), right_on=list(right_on), suffixes=("", suffix))
    for c in had_nulls:
        if c in out.columns:
            bad = out[c].astype(str).str.startswith(_NULL)
            if bad.any():
                out[c] = out[c].where(~bad, np.nan).infer_objects()
    return out


def group_table(df, by, aggs, count_rows=True):
    """Group-by summary. aggs = {column: [functions]}; adds a 'rows' count column."""
    g = df.groupby(list(by), dropna=False)
    spec = {f"{c}_{f}": pd.NamedAgg(column=c, aggfunc=f) for c, fs in aggs.items() for f in fs}
    if not spec:
        return g.size().reset_index(name="rows")
    out = g.agg(**spec).reset_index()
    if count_rows:
        out.insert(len(by), "rows", g.size().to_numpy())
    return out


def pivot_flat(df, index, columns, values, agg):
    out = pd.pivot_table(df, index=list(index), columns=columns, values=values, aggfunc=agg)
    if out.shape[1] > 200:
        raise ValueError(f"pivot would create {out.shape[1]} columns (limit 200). Pick a column with fewer distinct values.")
    out.columns = [str(c) for c in out.columns]
    return out.reset_index()


# ---------------- validation helpers ----------------
def _need(df, cols):
    cols = [cols] if not isinstance(cols, (list, tuple)) else list(cols)
    if not cols:
        raise ValueError("choose at least one column")
    missing = [c for c in cols if c not in df.columns]
    if missing:
        raise ValueError(f"column(s) not found: {missing}")
    return cols


def _new_name(df, name):
    name = (name or "").strip()
    if not name:
        raise ValueError("enter a name for the new column")
    if name in df.columns:
        raise ValueError(f"a column named '{name}' already exists")
    return name


def _table(tables, name):
    if not name or name not in (tables or {}):
        raise ValueError(f"table '{name}' is not loaded. Add it from the sidebar first.")
    return tables[name]


def _kind(s):
    if pd.api.types.is_bool_dtype(s):
        return "bool"
    if pd.api.types.is_numeric_dtype(s):
        return "number"
    if pd.api.types.is_datetime64_any_dtype(s):
        return "date"
    return "text"


def _check_keys(left, right, lo, ro):
    if len(lo) != len(ro):
        raise ValueError("choose the same number of key columns on both sides")
    for a, b in zip(lo, ro):
        ka, kb = _kind(left[a]), _kind(right[b])
        if ka != kb:
            raise ValueError(f"key types differ: '{a}' is {ka} but '{b}' is {kb}. Convert one with 'Change type' first.")


# ---------------- operations ----------------
def _rename(df, p, tables):
    mp = {k: v for k, v in (p.get("mapping") or {}).items() if v and k != v}
    if not mp:
        raise ValueError("type at least one new name")
    _need(df, list(mp))
    out = df.rename(columns=mp)
    if out.columns.duplicated().any():
        raise ValueError("that would create duplicate column names")
    return out


def _change_type(df, p, tables):
    (col,) = _need(df, p.get("column"))
    to, out, s = p.get("to"), df.copy(), df[p["column"]]
    if to == "int":
        out[col] = E.parse_numeric_text(s).round().astype("Int64")
    elif to == "float":
        out[col] = E.parse_numeric_text(s)
    elif to == "text":
        out[col] = s.astype("string")
    elif to == "date":
        out[col] = E.parse_dates(s, bool(p.get("dayfirst", False)))
    elif to == "bool":
        out[col] = s.astype("string").str.strip().str.lower().map(BOOL_MAP).astype("boolean")
    elif to == "category":
        out[col] = s.astype("category")
    else:
        raise ValueError("choose a target type")
    return out


def _split(df, p, tables):
    (col,) = _need(df, p.get("column"))
    delim, n = p.get("delimiter"), int(p.get("max_parts", 2))
    if not delim:
        raise ValueError("enter a delimiter")
    if not 2 <= n <= 10:
        raise ValueError("parts must be between 2 and 10")
    parts = split_series(df[col], delim, n, bool(p.get("strip", True)))
    names = p.get("names") or [f"{col}_{i + 1}" for i in range(parts.shape[1])]
    if len(names) != parts.shape[1]:
        raise ValueError(f"this split produces {parts.shape[1]} columns but you gave {len(names)} names")
    for nm in names:
        _new_name(df, nm)
    if len(set(names)) != len(names):
        raise ValueError("new column names must be different")
    out, pos = df.copy(), list(df.columns).index(col) + 1
    for i, nm in enumerate(names):
        out.insert(pos + i, nm, parts.iloc[:, i].array)
    return out if p.get("keep_original", True) else out.drop(columns=[col])


def _extract(df, p, tables):
    (col,) = _need(df, p.get("column"))
    pat = PRESETS.get(p.get("pattern"), p.get("pattern"))
    if not pat or len(pat) > 200:
        raise ValueError("enter a pattern (max 200 characters)")
    try:
        re.compile(pat)
    except re.error as e:
        raise ValueError(f"invalid pattern: {e}")
    out = df.copy()
    out[_new_name(df, p.get("new_column"))] = extract_first(df[col], pat)
    return out


_EXPR_OK = re.compile(r"^[\w\s+\-*/%().,<>=!&|~`'\"]+$")


def _derive_expression(df, p, tables):
    expr, name = (p.get("expr") or "").strip(), _new_name(df, p.get("new_column"))
    if not expr or not _EXPR_OK.match(expr) or "__" in expr:
        raise ValueError("expression may only use column names (in `backticks` if they contain spaces), numbers and + - * / % ( ) comparisons")
    out = df.copy()
    out[name] = df.eval(expr)
    return out


def _derive_date_part(df, p, tables):
    (col,) = _need(df, p.get("column"))
    if p.get("part") not in DATE_PARTS:
        raise ValueError("choose a date part")
    out = df.copy()
    out[_new_name(df, p.get("new_column"))] = date_part(E.parse_dates(df[col], bool(p.get("dayfirst", False))), p["part"])
    return out


def _derive_concat(df, p, tables):
    cols = _need(df, p.get("columns"))
    if len(cols) < 2:
        raise ValueError("choose at least two columns")
    sep, name = p.get("separator", " "), _new_name(df, p.get("new_column"))
    res = df[cols[0]].astype("string").fillna("")
    for c in cols[1:]:
        res = res + sep + df[c].astype("string").fillna("")
    out = df.copy()
    out[name] = res
    return out


def _derive_bin(df, p, tables):
    (col,) = _need(df, p.get("column"))
    name, labels = _new_name(df, p.get("new_column")), p.get("labels") or None
    num = pd.to_numeric(df[col], errors="coerce")
    out = df.copy()
    if p.get("quantiles"):
        out[name] = pd.qcut(num, q=int(p["quantiles"]), duplicates="drop").astype("string")
    else:
        edges = [float(x) for x in (p.get("edges") or [])]
        if len(edges) < 2 or any(b <= a for a, b in zip(edges, edges[1:])):
            raise ValueError("give at least 2 increasing bin edges")
        if labels and len(labels) != len(edges) - 1:
            raise ValueError(f"{len(edges)} edges make {len(edges) - 1} bins, but you gave {len(labels)} labels")
        out[name] = pd.cut(num, bins=edges, labels=labels, right=bool(p.get("right", True)), include_lowest=True).astype("string")
    return out


def _derive_conditional(df, p, tables):
    (col,) = _need(df, p.get("column"))
    if p.get("op") not in CONDITIONS:
        raise ValueError("choose a condition")
    name = _new_name(df, p.get("new_column"))
    out = df.copy()
    out[name] = conditional_column(_mask(df[col], p["op"], p.get("value")), p.get("then", ""), p.get("otherwise", ""), df.index)
    return out


def _filter_rows(df, p, tables):
    (col,) = _need(df, p.get("column"))
    m = _mask(df[col], p.get("op"), p.get("value"))
    return df[m] if p.get("keep", True) else df[~m]


def _drop_columns(df, p, tables):
    cols = _need(df, p.get("columns"))
    if len(set(cols)) >= df.shape[1]:
        raise ValueError("cannot drop every column")
    return df.drop(columns=cols)


def _append(df, p, tables):
    other, name = _table(tables, p.get("table")), p.get("table")
    parts = [df, other]
    if p.get("add_source"):
        _new_name(df, "source_table")
        parts = [df.assign(source_table="current"), other.assign(source_table=name)]
    return pd.concat(parts, ignore_index=True, sort=False)


def _join(df, p, tables):
    other, name = _table(tables, p.get("table")), p.get("table")
    how = p.get("how", "left")
    if how not in JOIN_HOWS:
        raise ValueError("choose a join type")
    lo, ro = _need(df, p.get("left_on")), _need(other, p.get("right_on"))
    _check_keys(df, other, lo, ro)
    return safe_merge(df, other, how, lo, ro, f"_{name}")


def _group_by(df, p, tables):
    by, aggs = _need(df, p.get("by")), p.get("aggs") or {}
    for c, fs in aggs.items():
        _need(df, c)
        bad = [f for f in fs if f not in AGG_FUNCS]
        if bad:
            raise ValueError(f"unknown function(s): {bad}")
        if NUMERIC_AGGS & set(fs) and not pd.api.types.is_numeric_dtype(df[c]):
            raise ValueError(f"'{c}' is not numeric, so sum/mean/median/std can't be used. Use count, nunique, min or max.")
    if not aggs and not p.get("count_rows", True):
        raise ValueError("choose at least one summary")
    return group_table(df, by, aggs, bool(p.get("count_rows", True)))


def _pivot(df, p, tables):
    index, (col,), (val,) = _need(df, p.get("index")), _need(df, p.get("columns")), _need(df, p.get("values"))
    if p.get("agg") not in AGG_FUNCS:
        raise ValueError("choose an aggregation")
    return pivot_flat(df, index, col, val, p["agg"])


def _unpivot(df, p, tables):
    ids, vals = _need(df, p.get("id_vars")), _need(df, p.get("value_vars"))
    if set(ids) & set(vals):
        raise ValueError("a column can't be both an ID and a value column")
    return df.melt(id_vars=ids, value_vars=vals, var_name=p.get("var_name") or "variable", value_name=p.get("value_name") or "value")


def _fuzzy_dedupe(df, p, tables):
    from fuzzy import fuzzy_dedupe_mask
    cols = _need(df, p.get("columns"))
    keep, thr = p.get("keep", "first"), float(p.get("threshold", 0.9))
    if keep not in ("first", "most_complete"):
        raise ValueError("keep must be 'first' or 'most_complete'")
    if not 0.5 <= thr <= 1:
        raise ValueError("threshold must be between 0.5 and 1")
    return df[fuzzy_dedupe_mask(df, cols, thr, keep)]


def _mask_pii(df, p, tables):
    from semantic import mask_series
    (col,) = _need(df, p.get("column"))
    if p.get("method", "partial") not in ("partial", "hash", "redact"):
        raise ValueError("method must be partial, hash or redact")
    out = df.copy()
    out[col] = mask_series(df[col], p.get("method", "partial"), int(p.get("keep", 4)), p.get("salt", ""))
    return out


def _validate_flag(df, p, tables):
    import semantic as S
    (col,) = _need(df, p.get("column"))
    if p.get("kind") not in S.KINDS:
        raise ValueError("choose a type to validate against")
    out = df.copy()
    out[_new_name(df, p.get("new_column"))] = S.validate_series(df[col], p["kind"])
    return out


def _apply_contract(df, p, tables):
    import contracts as C
    rules = p.get("rules") or []
    if not rules:
        raise ValueError("add at least one rule")
    report = C.check_contract(df, rules)
    broken = report[report["status"] == "error"]
    if len(broken):
        raise ValueError("; ".join(f"rule '{r.rule}' cannot run ({r.detail})" for r in broken.itertuples()))
    if p.get("mode", "flag") == "drop":
        return df[C.contract_pass_mask(df, rules).to_numpy()]
    out = df.copy()
    out[_new_name(df, p.get("new_column") or "dq_issues")] = C.flag_violations(df, rules)
    return out


_APPLY = {
    "rename": _rename, "change_type": _change_type, "split_column": _split, "extract": _extract,
    "derive_expression": _derive_expression, "derive_date_part": _derive_date_part, "derive_concat": _derive_concat,
    "derive_bin": _derive_bin, "derive_conditional": _derive_conditional, "filter_rows": _filter_rows,
    "drop_columns": _drop_columns, "append": _append, "join": _join, "group_by": _group_by,
    "pivot": _pivot, "unpivot": _unpivot, "fuzzy_dedupe": _fuzzy_dedupe, "mask": _mask_pii,
    "validate_flag": _validate_flag, "apply_contract": _apply_contract,
}


def apply_transform(df: pd.DataFrame, name: str, params: dict | None, tables: dict | None = None) -> pd.DataFrame:
    fn = _APPLY.get(name)
    if fn is None:
        raise ValueError(f"unknown transform '{name}'")
    return fn(df, params or {}, tables or {})


def summarize(before: pd.DataFrame, after: pd.DataFrame) -> dict:
    return dict(
        rows=(len(before), len(after)), cols=(before.shape[1], after.shape[1]),
        added=[c for c in after.columns if c not in before.columns],
        removed=[c for c in before.columns if c not in after.columns],
    )


# ---------------- join assistant ----------------
def suggest_join_keys(left: pd.DataFrame, right: pd.DataFrame, top: int = 5) -> list[dict]:
    """Rank column pairs that look like join keys, by value overlap (+ bonus for same name / unique right side)."""
    def vals(s):
        return set(s.dropna().astype(str).str.strip().unique()[:20000])

    out = []
    for lc in list(left.columns)[:40]:
        for rc in list(right.columns)[:40]:
            if _kind(left[lc]) != _kind(right[rc]) or _kind(left[lc]) == "bool":
                continue
            lv, rv = vals(left[lc]), vals(right[rc])
            if not lv or not rv:
                continue
            overlap = len(lv & rv) / min(len(lv), len(rv))
            if overlap < 0.3:
                continue
            r_unique = right[rc].dropna().nunique() / max(right[rc].notna().sum(), 1)
            score = overlap + (0.15 if str(lc).lower() == str(rc).lower() else 0) + (0.1 if r_unique >= 0.99 else 0)
            out.append(dict(left=lc, right=rc, overlap=round(overlap, 3), right_unique=round(r_unique, 3), score=score))
    return sorted(out, key=lambda d: -d["score"])[:top]


def join_report(left: pd.DataFrame, right: pd.DataFrame, how: str, lo: list, ro: list) -> dict:
    """What a join would do, before doing it: match rate, orphans, duplicate keys, resulting rows."""
    def keys(df, cols):
        return list(df[cols].itertuples(index=False, name=None))

    def null(t):
        return any(pd.isna(x) for x in t)

    lk, rk = keys(left, lo), keys(right, ro)
    lc = Counter(t for t in lk if not null(t))
    rc = Counter(t for t in rk if not null(t))
    matched_l = sum(c for t, c in lc.items() if t in rc)
    matched_r = sum(c for t, c in rc.items() if t in lc)
    pairs = sum(c * rc[t] for t, c in lc.items() if t in rc)
    un_l, un_r = len(lk) - matched_l, len(rk) - matched_r
    result = {"inner": pairs, "left": pairs + un_l, "right": pairs + un_r, "outer": pairs + un_l + un_r}[how]
    norm = None
    if all(_kind(left[c]) == "text" for c in lo):
        def n(t):
            return tuple(str(x).strip().lower() for x in t)
        rn = {n(t) for t in rc}
        norm = sum(c for t, c in lc.items() if n(t) in rn) / max(len(left), 1)
    return dict(
        left_rows=len(left), right_rows=len(right), matched_left=matched_l, unmatched_left=un_l, unmatched_right=un_r,
        match_rate=matched_l / max(len(left), 1), left_null_keys=sum(null(t) for t in lk), right_null_keys=sum(null(t) for t in rk),
        dup_right_rows=sum(c for c in rc.values() if c > 1), dup_left_rows=sum(c for c in lc.values() if c > 1),
        result_rows=result, normalized_match_rate=norm,
    )


# ---------------- labels for history ----------------
def describe(name: str, p: dict) -> str:
    j = lambda v: ", ".join(map(str, v))
    d = {
        "rename": lambda: f"Rename columns ({j(p['mapping'])})",
        "change_type": lambda: f"Change '{p['column']}' to {p['to']}",
        "split_column": lambda: f"Split '{p['column']}' on '{p['delimiter']}'",
        "extract": lambda: f"Extract {p['pattern'] if p['pattern'] in PRESETS else 'pattern'} from '{p['column']}' into '{p['new_column']}'",
        "derive_expression": lambda: f"New column '{p['new_column']}' = {p['expr']}",
        "derive_date_part": lambda: f"New column '{p['new_column']}' = {p['part']} of '{p['column']}'",
        "derive_concat": lambda: f"New column '{p['new_column']}' = {j(p['columns'])} joined",
        "derive_bin": lambda: f"New column '{p['new_column']}' = bins of '{p['column']}'",
        "derive_conditional": lambda: f"New column '{p['new_column']}' = IF '{p['column']}' {p['op']} {p.get('value', '')}",
        "filter_rows": lambda: f"{'Keep' if p.get('keep', True) else 'Remove'} rows where '{p['column']}' {p['op']} {p.get('value', '')}".strip(),
        "drop_columns": lambda: f"Drop columns: {j(p['columns'])}",
        "append": lambda: f"Append table '{p['table']}'",
        "join": lambda: f"Join '{p['table']}' ({p['how']}) on {j(p['left_on'])} = {j(p['right_on'])}",
        "group_by": lambda: f"Group by {j(p['by'])}",
        "pivot": lambda: f"Pivot {p['values']} by {p['columns']} ({p['agg']})",
        "unpivot": lambda: f"Unpivot {len(p['value_vars'])} columns",
        "fuzzy_dedupe": lambda: f"Remove near-duplicate rows on {j(p['columns'])} (≥{float(p.get('threshold', 0.9)):.0%} similar, keep {p.get('keep', 'first')})",
        "mask": lambda: f"Mask '{p['column']}' ({p.get('method', 'partial')})",
        "validate_flag": lambda: f"Flag invalid {p['kind']} values in '{p['column']}'",
        "apply_contract": lambda: f"{'Remove rows breaking' if p.get('mode') == 'drop' else 'Flag rows breaking'} {len(p['rules'])} rule(s)",
    }
    try:
        return d[name]()
    except Exception:  # noqa: BLE001
        return name.replace("_", " ").capitalize()
