"""Export a DataPilot session as a standalone pandas script.

Readable one-liners are generated for simple steps; the few complex helpers (number parsing, date parsing,
null-safe merge...) are copied verbatim from the app's own source, so the script is guaranteed to behave
the same as the app. tests/test_codegen.py runs generated scripts and compares them with the app's output."""
from __future__ import annotations

import inspect
import math

import contracts as CT
import engine as E
import fuzzy as FZ
import semantic as SM
import transforms as T

# helper -> (source, dependencies)
HELPERS = {
    "_iqr_bounds": (E._iqr_bounds, []),
    "outlier_bounds": (E.outlier_bounds, ["_iqr_bounds"]),
    "_CURRENCY_RE": (f"_CURRENCY_RE = re.compile({E._CURRENCY_RE.pattern!r})", []),
    "_parse_one": (E._parse_one, ["_CURRENCY_RE"]),
    "parse_numeric_text": (E.parse_numeric_text, ["_parse_one"]),
    "parse_dates": (E.parse_dates, []),
    "_mask": (T._mask, []),
    "extract_first": (T.extract_first, []),
    "split_series": (T.split_series, []),
    "_typed": (T._typed, []),
    "conditional_column": (T.conditional_column, ["_typed"]),
    "date_part": (T.date_part, []),
    "_NULL": (f"_NULL = {T._NULL!r}", []),
    "safe_merge": (T.safe_merge, ["_NULL"]),
    "group_table": (T.group_table, []),
    "pivot_flat": (T.pivot_flat, []),
    "_imp_fuzzy": ("import difflib\nimport unicodedata\nfrom collections import Counter, defaultdict", []),
    "_imp_hashlib": ("import hashlib", []),
    "normalize_text": (FZ.normalize_text, ["_imp_fuzzy"]),
    "fuzzy_clusters": (FZ.fuzzy_clusters, ["normalize_text"]),
    "fuzzy_dedupe_mask": (FZ.fuzzy_dedupe_mask, ["fuzzy_clusters"]),
    "_VERHOEFF": (f"_VERHOEFF_D = {SM._VERHOEFF_D!r}\n_VERHOEFF_P = {SM._VERHOEFF_P!r}", []),
    "luhn_valid": (SM.luhn_valid, []),
    "verhoeff_valid": (SM.verhoeff_valid, ["_VERHOEFF"]),
    "validate_series": (SM.validate_series, ["luhn_valid", "verhoeff_valid"]),
    "mask_series": (SM.mask_series, ["_imp_hashlib"]),
    "evaluate_rule": (CT.evaluate_rule, ["parse_dates", "_mask", "validate_series"]),
    "contract_pass_mask": (CT.contract_pass_mask, ["evaluate_rule"]),
    "flag_violations": (CT.flag_violations, ["evaluate_rule"]),
}


def _py(v) -> str:
    """repr() that stays valid Python for inf/nan and nested containers."""
    if isinstance(v, float) and not math.isfinite(v):
        return f'float("{v}")'
    if isinstance(v, (list, tuple)):
        return "[" + ", ".join(_py(x) for x in v) + "]"
    if isinstance(v, dict):
        return "{" + ", ".join(f"{_py(k)}: {_py(x)}" for k, x in v.items()) + "}"
    return repr(v)


def _src(name: str) -> str:
    obj = HELPERS[name][0]
    return obj if isinstance(obj, str) else inspect.getsource(obj).rstrip()


def _cleaning(op) -> tuple[str, list[str]]:
    kind, c, a, v = op["kind"], op.get("column"), op["action"], op.get("value")
    C = _py(c)
    col = f"df[{C}]"
    if kind == "missing":
        if a == "drop_rows":
            return f"df = df.dropna(subset=[{C}])", []
        if a in ("fill_mean", "fill_median"):
            return f"{col} = {col}.fillna({col}.{a[5:]}())", []
        if a == "fill_mode":
            return f"{col} = {col}.fillna({col}.mode().iloc[0])", []
        if a == "fill_custom":
            return (f"_v = {_py(v)}\nif pd.api.types.is_numeric_dtype({col}):\n    _v = pd.to_numeric(_v)\n{col} = {col}.fillna(_v)"), []
    if kind == "duplicates":
        keep = {"keep_first": "first", "keep_last": "last", "drop_all": False}[a]
        return f"df = df.drop_duplicates(keep={keep!r})", []
    if kind == "whitespace":
        return f'{col} = {col}.map(lambda v: re.sub(r"\\s+", " ", v).strip() if isinstance(v, str) else v)', []
    if kind == "numeric_text":
        return f"{col} = parse_numeric_text({col})", ["parse_numeric_text"]
    if kind == "date_text":
        return f"{col} = parse_dates({col}, dayfirst={a == 'date_dayfirst'}).dt.strftime({(v or '%Y-%m-%d')!r})", ["parse_dates"]
    if kind == "inconsistent_text":
        pre = f'_s = {col}.astype("string").str.strip()\n'
        if a == "map_values":
            return pre + f"{col} = _s.map({_py(v or {})}).fillna(_s)", []
        if a == "most_common":
            return pre + f"_key = _s.str.lower()\n{col} = _key.map(_s.groupby(_key).agg(lambda x: x.value_counts().idxmax()))", []
        return pre + f"{col} = _s.str.{a}()", []
    if kind == "outliers":
        lines = f'_lo, _hi = outlier_bounds({col}.dropna(), {(v or "iqr")!r})\n'
        if a == "cap":
            return lines + f"{col} = {col}.clip(_lo, _hi)", ["outlier_bounds"]
        return lines + f"df = df[{col}.isna() | {col}.between(_lo, _hi)]", ["outlier_bounds"]
    if kind == "drop_columns":
        return f"df = df.drop(columns={_py(c)})", []
    raise ValueError(f"cannot export step of kind '{kind}'")


def _transform(name: str, p: dict) -> tuple[str, list[str]]:
    P = lambda k, d=None: p.get(k, d)  # noqa: E731
    if name == "rename":
        return f"df = df.rename(columns={_py({k: v for k, v in p['mapping'].items() if v and k != v})})", []
    if name == "change_type":
        c, to = _py(p["column"]), p["to"]
        col = f"df[{c}]"
        expr = {
            "int": (f'parse_numeric_text({col}).round().astype("Int64")', ["parse_numeric_text"]),
            "float": (f"parse_numeric_text({col})", ["parse_numeric_text"]),
            "text": (f'{col}.astype("string")', []),
            "date": (f"parse_dates({col}, {bool(P('dayfirst', False))})", ["parse_dates"]),
            "bool": (f'{col}.astype("string").str.strip().str.lower().map({_py(T.BOOL_MAP)}).astype("boolean")', []),
            "category": (f'{col}.astype("category")', []),
        }[to]
        return f"{col} = {expr[0]}", expr[1]
    if name == "split_column":
        c = _py(p["column"])
        names = _py(p["names"]) if p.get("names") else f'[f"{{{c}}}_{{i + 1}}" for i in range(_parts.shape[1])]'
        code = (f"_parts = split_series(df[{c}], {_py(p['delimiter'])}, {int(P('max_parts', 2))}, {bool(P('strip', True))})\n"
                f"_names = {names}\n_pos = list(df.columns).index({c}) + 1\n"
                f"for _i, _n in enumerate(_names):\n    df.insert(_pos + _i, _n, _parts.iloc[:, _i].array)")
        if not P("keep_original", True):
            code += f"\ndf = df.drop(columns=[{c}])"
        return code, ["split_series"]
    if name == "extract":
        pat = T.PRESETS.get(p["pattern"], p["pattern"])
        return f"df[{_py(p['new_column'])}] = extract_first(df[{_py(p['column'])}], {pat!r})", ["extract_first"]
    if name == "derive_expression":
        return f"df[{_py(p['new_column'])}] = df.eval({p['expr']!r})", []
    if name == "derive_date_part":
        return (f"df[{_py(p['new_column'])}] = date_part(parse_dates(df[{_py(p['column'])}], {bool(P('dayfirst', False))}), {p['part']!r})",
                ["date_part", "parse_dates"])
    if name == "derive_concat":
        cols = p["columns"]
        code = f'_s = df[{_py(cols[0])}].astype("string").fillna("")\n'
        for c in cols[1:]:
            code += f'_s = _s + {_py(P("separator", " "))} + df[{_py(c)}].astype("string").fillna("")\n'
        return code + f"df[{_py(p['new_column'])}] = _s", []
    if name == "derive_bin":
        c, n = _py(p["column"]), _py(p["new_column"])
        num = f'pd.to_numeric(df[{c}], errors="coerce")'
        if p.get("quantiles"):
            return f'df[{n}] = pd.qcut({num}, q={int(p["quantiles"])}, duplicates="drop").astype("string")', []
        edges = [float(x) for x in p["edges"]]
        return (f'df[{n}] = pd.cut({num}, bins={_py(edges)}, labels={_py(p.get("labels") or None)}, '
                f'right={bool(P("right", True))}, include_lowest=True).astype("string")'), []
    if name == "derive_conditional":
        return (f"_m = _mask(df[{_py(p['column'])}], {p['op']!r}, {_py(P('value'))})\n"
                f"df[{_py(p['new_column'])}] = conditional_column(_m, {_py(P('then', ''))}, {_py(P('otherwise', ''))}, df.index)"), ["_mask", "conditional_column"]
    if name == "filter_rows":
        neg = "" if P("keep", True) else "~"
        return f"df = df[{neg}_mask(df[{_py(p['column'])}], {p['op']!r}, {_py(P('value'))})]", ["_mask"]
    if name == "drop_columns":
        return f"df = df.drop(columns={_py(p['columns'])})", []
    if name == "append":
        t = _py(p["table"])
        if P("add_source"):
            return (f'df = pd.concat([df.assign(source_table="current"), tables[{t}].assign(source_table={t})], ignore_index=True, sort=False)'), []
        return f"df = pd.concat([df, tables[{t}]], ignore_index=True, sort=False)", []
    if name == "join":
        return (f"df = safe_merge(df, tables[{_py(p['table'])}], {p['how']!r}, {_py(p['left_on'])}, {_py(p['right_on'])}, "
                f"{('_' + p['table'])!r})"), ["safe_merge"]
    if name == "group_by":
        return f"df = group_table(df, {_py(p['by'])}, {_py(P('aggs', {}))}, {bool(P('count_rows', True))})", ["group_table"]
    if name == "pivot":
        return f"df = pivot_flat(df, {_py(p['index'])}, {_py(p['columns'])}, {_py(p['values'])}, {p['agg']!r})", ["pivot_flat"]
    if name == "unpivot":
        return (f"df = df.melt(id_vars={_py(p['id_vars'])}, value_vars={_py(p['value_vars'])}, "
                f"var_name={(P('var_name') or 'variable')!r}, value_name={(P('value_name') or 'value')!r})"), []
    if name == "fuzzy_dedupe":
        return (f"df = df[fuzzy_dedupe_mask(df, {_py(p['columns'])}, {float(P('threshold', 0.9))!r}, {P('keep', 'first')!r})]"), ["fuzzy_dedupe_mask"]
    if name == "mask":
        return (f"df[{_py(p['column'])}] = mask_series(df[{_py(p['column'])}], {P('method', 'partial')!r}, {int(P('keep', 4))}, {P('salt', '')!r})"), ["mask_series"]
    if name == "validate_flag":
        return f"df[{_py(p['new_column'])}] = validate_series(df[{_py(p['column'])}], {p['kind']!r})", ["validate_series"]
    if name == "apply_contract":
        if P("mode", "flag") == "drop":
            return f"df = df[contract_pass_mask(df, {_py(p['rules'])}).to_numpy()]", ["contract_pass_mask"]
        return f"df[{_py(P('new_column') or 'dq_issues')}] = flag_violations(df, {_py(p['rules'])})", ["flag_violations"]
    raise ValueError(f"cannot export transform '{name}'")


_IO_HELPERS = '''def load_table(path):
    p = str(path).lower()
    if p.endswith((".xlsx", ".xls")):
        return pd.read_excel(path)
    if p.endswith((".parquet", ".pq")):
        return pd.read_parquet(path)  # needs pyarrow
    return pd.read_csv(path)


def save_table(df, path):
    p = str(path).lower()
    if p.endswith(".xlsx"):
        df.to_excel(path, index=False)
    elif p.endswith((".parquet", ".pq")):
        df.to_parquet(path, index=False)  # needs pyarrow
    else:
        df.to_csv(path, index=False)'''


def _order(needed: list[str]) -> list[str]:
    order, seen = [], set()

    def visit(name):
        if name in seen:
            return
        seen.add(name)
        for d in HELPERS[name][1]:
            visit(d)
        order.append(name)

    for name in needed:
        visit(name)
    return order


def _loader(source: str) -> str:
    return "pd.read_excel" if source.lower().endswith((".xlsx", ".xls")) else "pd.read_csv"


def to_python(ops: list[dict], source: str = "your_data.csv", tables_init: str = "{}", cli: bool = False) -> str:
    """Standalone script reproducing the session. cli=True adds command-line arguments:
    python script.py INPUT -o OUTPUT --table NAME=PATH. (tables_init is for tests.)"""
    blocks, needed, used_tables = [], [], []
    for n, op in enumerate(ops, 1):
        code, deps = _transform(op["action"], op.get("value") or {}) if op["kind"] == "transform" else _cleaning(op)
        label = " ".join(str(op.get("label") or op["kind"]).split())
        blocks.append(f"# {n}. {label}\n{code}")
        needed += deps
        if op["kind"] == "transform" and op["action"] in ("join", "append"):
            used_tables.append(op["value"]["table"])
    helpers = "\n\n\n".join(_src(n) for n in _order(needed))
    doc = '"""Generated by DataPilot: reproduces your cleaning session with plain pandas."""\n'
    imports = "import operator\nimport re\nimport warnings\n" + ("import argparse\n" if cli else "") + "\nimport numpy as np\nimport pandas as pd\n"
    if cli:
        uniq = list(dict.fromkeys(used_tables))
        usage = f"python datapilot_cleaning.py INPUT -o OUTPUT" + "".join(f" --table {t}=PATH" for t in uniq)
        doc = f'"""Generated by DataPilot: reproduces your cleaning session with plain pandas.\n\nUsage:  {usage}\n"""\n'
        load = (f"parser = argparse.ArgumentParser(description='DataPilot cleaning pipeline')\n"
                f"parser.add_argument('input', nargs='?', default={source!r}, help='file to clean (.csv, .xlsx, .parquet)')\n"
                "parser.add_argument('-o', '--output', default='cleaned.csv', help='where to write the result')\n"
                "parser.add_argument('--table', action='append', default=[], metavar='NAME=PATH', help='other table used by a join/append (repeatable)')\n"
                "args = parser.parse_args()\n"
                "tables = {name: load_table(path) for name, path in (t.split('=', 1) for t in args.table)}\n"
                f"for _name in {uniq!r}:\n    if _name not in tables:\n        parser.error(f'this pipeline needs --table {{_name}}=PATH')\n"
                "df = load_table(args.input)\n")
        tail = "\n\nsave_table(df, args.output)\nprint(f'Wrote {args.output}: {len(df):,} rows x {df.shape[1]} columns')\n"
        helpers = (helpers + "\n\n\n" if helpers else "") + _IO_HELPERS
    else:
        load = (f"df = {_loader(source)}({source!r})\n"
                f"tables = {tables_init}  # other tables used by joins/appends, e.g. tables['customers'] = pd.read_csv('customers.csv')\n")
        tail = '\n\ndf.to_csv("cleaned.csv", index=False)\nprint(df.shape)\n'
    return (doc + imports + ("\n\n# ---- helpers (copied from DataPilot) ----\n" + helpers + "\n" if helpers else "") +
            "\n\n# ---- your cleaning steps ----\n" + load + "\n" + "\n\n".join(blocks) + tail)


def to_validation_script(rules: list[dict], source: str = "your_data.csv") -> str:
    """Standalone data-quality gate: checks a file against the contract and exits 1 if any rule fails (CI-friendly)."""
    needed = ["evaluate_rule"]
    helpers = "\n\n\n".join(_src(n) for n in _order(needed)) + "\n\n\n" + _IO_HELPERS
    return (
        '"""Generated by DataPilot: data-quality gate.\n\nUsage:  python datapilot_validate.py INPUT\n'
        'Exit status 0 = every rule passed, 1 = at least one rule failed or could not run.\n"""\n'
        "import argparse\nimport operator\nimport re\nimport sys\nimport warnings\n\nimport numpy as np\nimport pandas as pd\n\n\n"
        "# ---- helpers (copied from DataPilot) ----\n" + helpers + "\n\n\n"
        f"RULES = {_py(rules)}\n\n"
        "parser = argparse.ArgumentParser(description='DataPilot data-quality gate')\n"
        f"parser.add_argument('input', nargs='?', default={source!r}, help='file to check')\n"
        "args = parser.parse_args()\n"
        "df = load_table(args.input)\n\n"
        "failed = 0\nfor rule in RULES:\n"
        "    try:\n        bad = int((~evaluate_rule(df, rule)).sum())\n"
        "    except Exception as exc:  # a rule that cannot run counts as a failure\n"
        "        print(f\"ERROR  {rule['name']}: {exc}\")\n        failed += 1\n        continue\n"
        "    print(f\"{'PASS' if bad == 0 else 'FAIL'}   {rule['name']}  ({bad} of {len(df)} rows)\")\n"
        "    failed += bad > 0\n"
        "print(f'{len(RULES) - failed} of {len(RULES)} rules passed')\n"
        "sys.exit(1 if failed else 0)\n"
    )
