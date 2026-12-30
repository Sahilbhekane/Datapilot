"""Data contracts: named rules (including cross-column rules) that can be checked, learned from clean data,
saved as JSON and re-run on any new file. Functions marked standalone are copied into exported scripts."""
import json
import re

import numpy as np
import pandas as pd

import semantic as S
from engine import parse_dates
from semantic import validate_series
from transforms import CONDITIONS, _EXPR_OK, _mask

RULE_FIELDS = {
    "not_null": ["column"], "unique": ["columns"], "range": ["column"], "allowed": ["column", "values"],
    "regex": ["column", "pattern"], "expression": ["expr"], "date_order": ["first", "second"],
    "required_if": ["column", "if_column", "op"], "semantic": ["column", "kind"],
}
RULE_LABELS = {
    "not_null": "Required (no empty values)", "unique": "Unique", "range": "Number range", "allowed": "Allowed values",
    "regex": "Matches pattern", "expression": "Formula must be true", "date_order": "Date A must not be after date B",
    "required_if": "Required when another column matches", "semantic": "Valid email / phone / PAN / Aadhaar...",
}


def evaluate_rule(df, rule):  # standalone
    """Boolean Series: True where the row passes the rule. Empty values pass every rule except not_null, required_if
    and expression (a comparison with an empty value is False, so pair formulas with a not_null rule if needed)."""
    t = rule["type"]
    if t == "not_null":
        return df[rule["column"]].notna()
    if t == "unique":
        cols = list(rule["columns"])
        return ~df.duplicated(subset=cols, keep=False) | df[cols].isna().any(axis=1)
    if t == "range":
        col = df[rule["column"]]
        x = pd.to_numeric(col, errors="coerce")
        bad = x.isna() & col.notna()
        if rule.get("min") is not None:
            bad = bad | (x < float(rule["min"]))
        if rule.get("max") is not None:
            bad = bad | (x > float(rule["max"]))
        return ~bad
    if t == "allowed":
        col = df[rule["column"]]
        vals = [str(v).strip().lower() for v in rule["values"]]
        return (col.isna() | col.astype("string").str.strip().str.lower().isin(vals)).fillna(False).astype(bool)
    if t == "regex":
        col, pat = df[rule["column"]], rule["pattern"]
        return col.map(lambda v: v is None or v is pd.NA or (isinstance(v, float) and np.isnan(v))
                       or re.fullmatch(pat, str(v).strip()) is not None).astype(bool)
    if t == "expression":
        return df.eval(rule["expr"]).fillna(False).astype(bool)
    if t == "date_order":
        a = parse_dates(df[rule["first"]], bool(rule.get("dayfirst", False)))
        b = parse_dates(df[rule["second"]], bool(rule.get("dayfirst", False)))
        return ~(a > b).fillna(False).astype(bool)
    if t == "required_if":
        return ~_mask(df[rule["if_column"]], rule["op"], rule.get("value")) | df[rule["column"]].notna()
    if t == "semantic":
        return validate_series(df[rule["column"]], rule["kind"])
    raise ValueError(f"unknown rule type '{t}'")


def contract_pass_mask(df, rules):  # standalone
    ok = pd.Series(True, index=df.index)
    for r in rules:
        ok = ok & evaluate_rule(df, r)
    return ok


def flag_violations(df, rules):  # standalone
    """Text column naming every rule a row breaks ('' when it passes everything)."""
    out = np.full(len(df), "", dtype=object)
    for r in rules:
        ok = evaluate_rule(df, r).to_numpy()
        out = np.where(ok, out, np.where(out == "", r["name"], out + "; " + r["name"]))
    return pd.Series(out, index=df.index).astype("string")


# ---------------- validation, reports, learning (app only) ----------------
def validate_rule(rule: dict) -> dict:
    if not isinstance(rule, dict) or rule.get("type") not in RULE_FIELDS:
        raise ValueError(f"unknown rule type: {rule.get('type') if isinstance(rule, dict) else rule!r}")
    if not str(rule.get("name", "")).strip():
        raise ValueError("every rule needs a name")
    missing = [k for k in RULE_FIELDS[rule["type"]] if rule.get(k) in (None, "", [])]
    if missing:
        raise ValueError(f"rule '{rule['name']}' is missing: {', '.join(missing)}")
    t = rule["type"]
    if t == "regex":
        try:
            re.compile(rule["pattern"])
        except re.error as e:
            raise ValueError(f"rule '{rule['name']}': invalid pattern ({e})")
    if t == "expression" and (not _EXPR_OK.match(rule["expr"]) or "__" in rule["expr"]):
        raise ValueError(f"rule '{rule['name']}': expression may only use column names, numbers and + - * / % ( ) comparisons & | ~")
    if t == "semantic" and rule["kind"] not in S.KINDS:
        raise ValueError(f"rule '{rule['name']}': unknown type '{rule['kind']}'")
    if t == "required_if" and rule["op"] not in CONDITIONS:
        raise ValueError(f"rule '{rule['name']}': unknown condition '{rule['op']}'")
    if t == "range":
        if rule.get("min") is None and rule.get("max") is None:
            raise ValueError(f"rule '{rule['name']}': give a minimum, a maximum or both")
        for k in ("min", "max"):
            if rule.get(k) is not None:
                float(rule[k])
    return rule


def check_contract(df: pd.DataFrame, rules: list[dict]) -> pd.DataFrame:
    rows = []
    for r in rules:
        try:
            validate_rule(r)
            ok = evaluate_rule(df, r)
            bad = ~ok
            n = int(bad.sum())
            sample = ", ".join(str(i) for i in df.index[bad.to_numpy()][:5])
            rows.append(dict(rule=r["name"], type=RULE_LABELS[r["type"]], violations=n,
                             pct=round(100 * n / max(len(df), 1), 2), status="pass" if n == 0 else "fail",
                             detail=f"first rows: {sample}" if n else ""))
        except Exception as e:  # noqa: BLE001
            rows.append(dict(rule=r.get("name", "?"), type=RULE_LABELS.get(r.get("type"), "?"), violations=None,
                             pct=None, status="error", detail=f"{type(e).__name__}: {e}"))
    return pd.DataFrame(rows, columns=["rule", "type", "violations", "pct", "status", "detail"])


def contract_to_json(rules: list[dict]) -> str:
    return json.dumps({"version": 1, "rules": rules}, indent=2, default=str)


def contract_from_json(text: str) -> list[dict]:
    data = json.loads(text)
    rules = data.get("rules") if isinstance(data, dict) else None
    if not isinstance(rules, list):
        raise ValueError("Not a DataPilot contract file.")
    return [validate_rule(r) for r in rules]


_PAIRS = [("start", "end"), ("from", "to"), ("begin", "finish"), ("joined", "left"), ("join", "exit")]


def suggest_rules(df: pd.DataFrame, max_rules: int = 40) -> list[dict]:
    """Learn a starter contract from the data. Treat it as a draft: ranges come from what was observed."""
    rules, n = [], len(df)

    def add(**r):
        if len(rules) < max_rules:
            rules.append(r)

    for c in df.columns:
        if df[c].notna().all() and n >= 5:
            add(name=f"{c} is required", type="not_null", column=c)
    for c in df.columns:
        s = df[c].dropna()
        id_like = re.search(r"(^|_|\s)(id|code|key|email)($|_|\s)", str(c).lower()) is not None
        if n >= 20 and len(s) == n and s.nunique() == n and (id_like or not pd.api.types.is_float_dtype(s)):
            add(name=f"{c} is unique", type="unique", columns=[c])
    for d in S.detect_types(df):
        add(name=f"{d['column']} is a valid {d['label'].lower()}", type="semantic", column=d["column"], kind=d["kind"])
    for c in df.select_dtypes(include="number").columns:
        s = df[c].dropna()
        if len(s) >= 10 and not re.search(r"(^|_|\s)(id|code|zip|pin)($|_|\s)", str(c).lower()) and s.nunique() > 2:
            add(name=f"{c} between {s.min():g} and {s.max():g}", type="range", column=c, min=float(s.min()), max=float(s.max()))
    for c in df.columns:
        s = df[c].dropna()
        if n >= 20 and (pd.api.types.is_string_dtype(s) or s.dtype == object) and 2 <= s.nunique() <= 12 and s.map(lambda v: isinstance(v, str)).all():
            vals = sorted({str(v).strip() for v in s})
            add(name=f"{c} is one of {len(vals)} known values", type="allowed", column=c, values=vals)
    low = {str(c).lower(): c for c in df.columns}
    for a_key, b_key in _PAIRS:
        for la, a in low.items():
            if a_key in la:
                b = low.get(la.replace(a_key, b_key, 1))
                if b is not None and a != b:
                    da, db = parse_dates(df[a]), parse_dates(df[b])
                    both = da.notna() & db.notna()
                    if both.mean() > 0.5 and (da[both] <= db[both]).mean() >= 0.95:
                        add(name=f"{a} is not after {b}", type="date_order", first=a, second=b, dayfirst=False)
    return rules
