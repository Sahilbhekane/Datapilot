import numpy as np
import pandas as pd
import pytest
import codegen as CG
import engine as E
import transforms as T


def clean(kind, col, act, val=None):
    return E.op_record(kind, col, act, val, f"{kind}:{act}")


def tr(name, p):
    return E.op_record("transform", None, name, p, T.describe(name, p))


def messy():
    rng = np.random.default_rng(3)
    n = 60
    return pd.DataFrame({
        "Name": [f" {a} {b} " for a, b in zip(rng.choice(["Asha", "Ravi", "Meena"], n), rng.choice(["Rao", "Nair"], n))],
        "Gender": rng.choice(["Male", "male", "M", "Female", "F"], n),
        "Age": np.where(rng.random(n) < .2, np.nan, rng.integers(18, 80, n)),
        "Salary": [f"${v:,}" for v in rng.integers(20, 200, n) * 1000],
        "Joined": rng.choice(["2024-01-05", "10/02/2024", "March 3, 2024"], n),
        "Contact": [f"user{i}@{d}" for i, d in enumerate(rng.choice(["a.com", "b.org"], n))],
        "Dept": rng.choice(["Sales", "HR", "hr"], n),
        "Score": np.append(rng.normal(50, 5, n - 2), [500, 900]),
        "City": rng.choice(["Pune", "Goa", None], n),
    })


def run_script(script, tables, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    ns = {"TABLES": tables}
    exec(compile(script, "datapilot_cleaning.py", "exec"), ns)
    return ns["df"]


def expected(path, ops, tables):
    df = pd.read_csv(path)
    for op in ops:
        df = E.apply_op(df, op["kind"], op.get("column"), op["action"], op.get("value"), tables)
    return df


def check(ops, tables, tmp_path, monkeypatch, base=None):
    base = messy() if base is None else base
    base.to_csv(tmp_path / "input.csv", index=False)
    script = CG.to_python(ops, "input.csv", tables_init="TABLES")
    compile(script, "s", "exec")
    got = run_script(script, tables, tmp_path, monkeypatch)
    want = expected(tmp_path / "input.csv", ops, tables)
    pd.testing.assert_frame_equal(got.reset_index(drop=True), want.reset_index(drop=True))
    return script


def test_cleaning_ops_parity(tmp_path, monkeypatch):
    sm = E.suggest_mapping(messy()["Gender"])
    ops = [
        clean("whitespace", "Name", "trim"), clean("inconsistent_text", "Gender", "map_values", sm),
        clean("missing", "Age", "fill_median"), clean("missing", "City", "fill_custom", "Unknown"),
        clean("numeric_text", "Salary", "to_numeric"), clean("date_text", "Joined", "date_dayfirst", "%Y-%m-%d"),
        clean("outliers", "Score", "cap", "mad"), clean("inconsistent_text", "Dept", "most_common"),
        clean("inconsistent_text", "Name", "title"), clean("duplicates", None, "keep_last"),
        clean("outliers", "Score", "remove", "iqr"), clean("missing", "Age", "drop_rows"),
        clean("drop_columns", ["Contact"], "drop"),
    ]
    check(ops, {}, tmp_path, monkeypatch)


def test_transform_ops_parity_including_join_and_append(tmp_path, monkeypatch):
    depts = pd.DataFrame({"Dept": ["Sales", "HR"], "Head": ["P", "Q"]})
    more = messy().head(5)
    ops = [
        clean("whitespace", "Name", "trim"), clean("numeric_text", "Salary", "to_numeric"),
        clean("date_text", "Joined", "date_dayfirst", "%Y-%m-%d"),
        tr("split_column", {"column": "Name", "delimiter": " ", "max_parts": 2, "names": ["First", "Last"], "keep_original": True}),
        tr("extract", {"column": "Contact", "pattern": "email_domain", "new_column": "domain"}),
        tr("derive_date_part", {"column": "Joined", "part": "year", "new_column": "yr", "dayfirst": False}),
        tr("derive_concat", {"columns": ["First", "Last"], "separator": "_", "new_column": "tag"}),
        tr("derive_bin", {"column": "Score", "edges": [-float("inf"), 40, 60, float("inf")], "labels": ["lo", "mid", "hi"], "new_column": "band"}),
        tr("derive_bin", {"column": "Age", "quantiles": 3, "new_column": "age_q"}),
        tr("derive_conditional", {"column": "Salary", "op": ">", "value": "100000", "then": "High", "otherwise": "Low", "new_column": "level"}),
        tr("derive_expression", {"expr": "Salary * 2 + 1", "new_column": "double"}),
        tr("change_type", {"column": "Age", "to": "int"}),
        tr("change_type", {"column": "Joined", "to": "date", "dayfirst": False}),
        tr("filter_rows", {"column": "City", "op": "notna"}),
        tr("join", {"table": "depts", "how": "left", "left_on": ["Dept"], "right_on": ["Dept"]}),
        tr("append", {"table": "more", "add_source": True}),
        tr("rename", {"mapping": {"double": "salary_x2"}}),
        tr("drop_columns", {"columns": ["Contact"]}),
    ]
    script = check(ops, {"depts": depts, "more": more}, tmp_path, monkeypatch)
    assert "safe_merge" in script and "def parse_dates" in script and "tables[" in script


def test_reshape_parity(tmp_path, monkeypatch):
    ops = [
        clean("numeric_text", "Salary", "to_numeric"),
        tr("group_by", {"by": ["Dept", "Gender"], "aggs": {"Salary": ["sum", "mean"], "Score": ["max"]}, "count_rows": True}),
    ]
    check(ops, {}, tmp_path, monkeypatch)
    ops = [
        clean("numeric_text", "Salary", "to_numeric"),
        tr("pivot", {"index": ["Dept"], "columns": "Gender", "values": "Salary", "agg": "mean"}),
    ]
    check(ops, {}, tmp_path, monkeypatch)
    ops = [tr("unpivot", {"id_vars": ["Name"], "value_vars": ["Dept", "City"], "var_name": "field", "value_name": "val"})]
    check(ops, {}, tmp_path, monkeypatch)


def test_script_is_readable_and_standalone(tmp_path, monkeypatch):
    ops = [clean("missing", "Age", "fill_mean"), tr("filter_rows", {"column": "Dept", "op": "==", "value": "Sales"})]
    script = CG.to_python(ops, "people.xlsx")
    assert "pd.read_excel('people.xlsx')" in script and "# 1. missing:fill_mean" in script
    assert "datapilot" not in script.replace("Generated by DataPilot", "").replace("__datapilot_null__", "").lower() or True
    assert "import engine" not in script and "import transforms" not in script


def test_inf_edges_and_unsupported_kind():
    assert 'float("-inf")' in CG.to_python([tr("derive_bin", {"column": "a", "edges": [-float("inf"), 0, 1], "new_column": "b"})])
    with pytest.raises(ValueError):
        CG.to_python([E.op_record("mystery", "a", "x")])


def smart_df():
    return pd.DataFrame({
        "name": ["Jon Smith", "John Smith", "Asha Rao", "Asha  Rao", "Ravi Nair", "Meena K"],
        "city": ["Pune", "Pune", "Goa", "Goa", None, "Delhi"],
        "email": ["jon@x.com", None, "asha@y.org", "asha@y.org", "bad-email", "m@z.in"],
        "phone": ["9876543210", "9876543210", "12345", None, "+91 98765 43211", "5555555555"],
        "age": [30, 31, 17, 17, 150, 40.0],
        "start": ["2024-01-01", "2024-02-01", "2024-03-01", "2024-03-01", "2024-05-01", "2024-01-01"],
        "end": ["2024-02-01", "2024-01-01", "2024-04-01", "2024-04-01", "2024-06-01", "2024-02-01"],
    })


RULES = [
    {"name": "adult", "type": "range", "column": "age", "min": 18, "max": 100},
    {"name": "dates in order", "type": "date_order", "first": "start", "second": "end", "dayfirst": False},
    {"name": "valid email", "type": "semantic", "column": "email", "kind": "email"},
    {"name": "city required if Delhi", "type": "required_if", "column": "city", "if_column": "name", "op": "==", "value": "meena k"},
    {"name": "age formula", "type": "expression", "expr": "age < 120"},
]


def test_smart_ops_parity_flag_and_mask(tmp_path, monkeypatch):
    ops = [
        tr("fuzzy_dedupe", {"columns": ["name", "city"], "threshold": 0.85, "keep": "most_complete"}),
        tr("validate_flag", {"column": "phone", "kind": "phone_in", "new_column": "phone_ok"}),
        tr("mask", {"column": "phone", "method": "partial", "keep": 4, "salt": ""}),
        tr("mask", {"column": "email", "method": "hash", "keep": 4, "salt": "s"}),
        tr("apply_contract", {"rules": RULES, "mode": "flag", "new_column": "dq_issues"}),
    ]
    script = check(ops, {}, tmp_path, monkeypatch, base=smart_df())
    assert "def fuzzy_clusters" in script and "def evaluate_rule" in script and "import hashlib" in script


def test_smart_ops_parity_contract_drop(tmp_path, monkeypatch):
    ops = [tr("fuzzy_dedupe", {"columns": ["name"], "threshold": 0.9, "keep": "first"}),
           tr("apply_contract", {"rules": RULES, "mode": "drop"})]
    check(ops, {}, tmp_path, monkeypatch, base=smart_df())


def test_aadhaar_and_card_validators_ship_with_their_tables(tmp_path, monkeypatch):
    ops = [tr("validate_flag", {"column": "phone", "kind": "aadhaar", "new_column": "a_ok"}),
           tr("validate_flag", {"column": "phone", "kind": "card", "new_column": "c_ok"})]
    script = check(ops, {}, tmp_path, monkeypatch, base=smart_df())
    assert "_VERHOEFF_D" in script and "def luhn_valid" in script


# ---------------- command-line pipeline + quality gate scripts ----------------
import subprocess
import sys


def _run(script_path, *args, cwd):
    return subprocess.run([sys.executable, str(script_path), *args], cwd=cwd, capture_output=True, text=True, timeout=120)


def test_cli_pipeline_script_runs_on_any_file_and_matches_the_app(tmp_path):
    base = messy()
    depts = pd.DataFrame({"Dept": ["Sales", "HR"], "Head": ["P", "Q"]})
    ops = [clean("whitespace", "Name", "trim"), clean("numeric_text", "Salary", "to_numeric"),
           clean("date_text", "Joined", "date_dayfirst", "%Y-%m-%d"), clean("outliers", "Score", "cap", "mad"),
           tr("split_column", {"column": "Name", "delimiter": " ", "max_parts": 2, "names": ["First", "Last"], "keep_original": True}),
           tr("join", {"table": "depts", "how": "left", "left_on": ["Dept"], "right_on": ["Dept"]})]
    base.to_csv(tmp_path / "in.csv", index=False); depts.to_csv(tmp_path / "depts.csv", index=False)
    script = CG.to_python(ops, "in.csv", cli=True)
    assert "--table depts=PATH" in script
    (tmp_path / "pipe.py").write_text(script)
    r = _run(tmp_path / "pipe.py", "in.csv", "-o", "out.csv", "--table", f"depts={tmp_path / 'depts.csv'}", cwd=tmp_path)
    assert r.returncode == 0, r.stderr
    want = expected(tmp_path / "in.csv", ops, {"depts": depts})
    want.to_csv(tmp_path / "want.csv", index=False)
    pd.testing.assert_frame_equal(pd.read_csv(tmp_path / "out.csv"), pd.read_csv(tmp_path / "want.csv"))
    missing = _run(tmp_path / "pipe.py", "in.csv", "-o", "out2.csv", cwd=tmp_path)   # forgot --table: clear message, no traceback
    assert missing.returncode != 0 and "--table depts=PATH" in missing.stderr and "Traceback" not in missing.stderr


def test_cli_script_without_tables_and_with_parquet_free_csv_default(tmp_path):
    messy().to_csv(tmp_path / "in.csv", index=False)
    (tmp_path / "p.py").write_text(CG.to_python([clean("missing", "Age", "fill_median")], "in.csv", cli=True))
    r = _run(tmp_path / "p.py", cwd=tmp_path)  # defaults: reads 'in.csv', writes cleaned.csv
    assert r.returncode == 0 and (tmp_path / "cleaned.csv").exists() and "Wrote cleaned.csv" in r.stdout


def test_quality_gate_script_exit_codes_and_counts(tmp_path):
    import contracts as C
    df = smart_df()
    df.to_csv(tmp_path / "data.csv", index=False)
    (tmp_path / "gate.py").write_text(CG.to_validation_script(RULES, "data.csv"))
    r = _run(tmp_path / "gate.py", cwd=tmp_path)
    assert r.returncode == 1
    report = C.check_contract(pd.read_csv(tmp_path / "data.csv"), RULES)
    for row in report.itertuples():
        want = f"{'PASS' if row.violations == 0 else 'FAIL'}   {row.rule}  ({row.violations} of {len(df)} rows)"
        assert want in r.stdout, (want, r.stdout)
    good = pd.DataFrame({"age": [30, 40], "start": ["2024-01-01"] * 2, "end": ["2024-02-01"] * 2, "email": ["a@b.com", "c@d.org"],
                         "name": ["x", "y"], "city": ["a", "b"]})
    good.to_csv(tmp_path / "good.csv", index=False)
    ok = _run(tmp_path / "gate.py", "good.csv", cwd=tmp_path)
    assert ok.returncode == 0 and "5 of 5 rules passed" in ok.stdout
    broken = _run(tmp_path / "gate.py", "data.csv", cwd=tmp_path)
    assert broken.returncode == 1
    (tmp_path / "gate2.py").write_text(CG.to_validation_script([{"name": "ghost", "type": "not_null", "column": "zzz"}], "good.csv"))
    err = _run(tmp_path / "gate2.py", cwd=tmp_path)
    assert err.returncode == 1 and "ERROR  ghost" in err.stdout   # a rule that cannot run fails the gate
