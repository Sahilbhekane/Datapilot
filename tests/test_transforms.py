import numpy as np
import pandas as pd
import pytest
import engine as E
import transforms as T


def tr(df, name, p, tables=None):
    return T.apply_transform(df, name, p, tables)


def test_split_inserts_after_original_and_checks_names():
    df = pd.DataFrame({"Name": ["Asha Rao", "Ravi", None], "x": [1, 2, 3]})
    out = tr(df, "split_column", {"column": "Name", "delimiter": " ", "max_parts": 2})
    assert list(out.columns) == ["Name", "Name_1", "Name_2", "x"]
    assert out["Name_2"].tolist()[:1] == ["Rao"] and pd.isna(out["Name_2"].iloc[1])
    with pytest.raises(ValueError, match="names"):
        tr(df, "split_column", {"column": "Name", "delimiter": " ", "names": ["only_one"]})
    with pytest.raises(ValueError, match="already exists"):
        tr(df, "split_column", {"column": "Name", "delimiter": " ", "names": ["x", "y"]})
    assert "Name" not in tr(df, "split_column", {"column": "Name", "delimiter": " ", "keep_original": False}).columns


def test_extract_presets_and_bad_regex():
    df = pd.DataFrame({"c": ["mail a.b@site.org now", "none", None]})
    out = tr(df, "extract", {"column": "c", "pattern": "email_domain", "new_column": "d"})
    assert out["d"].tolist()[0] == "site.org" and out["d"].isna().tolist()[1:] == [True, True]
    with pytest.raises(ValueError, match="invalid pattern"):
        tr(df, "extract", {"column": "c", "pattern": "(unclosed", "new_column": "z"})


def test_expression_is_restricted():
    df = pd.DataFrame({"a": [1, 2], "b": [3, 4]})
    assert tr(df, "derive_expression", {"expr": "a * 10 + b", "new_column": "c"})["c"].tolist() == [13, 24]
    for bad in ["__import__('os')", "a.__class__", "a; b", "a[0]"]:
        with pytest.raises(ValueError):
            tr(df, "derive_expression", {"expr": bad, "new_column": "c"})


def test_conditional_bins_and_filter():
    df = pd.DataFrame({"age": [10, 40, 80, None], "city": ["Pune ", "pune", "Goa", None]})
    out = tr(df, "derive_conditional", {"column": "city", "op": "==", "value": "PUNE", "then": "yes", "otherwise": "no", "new_column": "p"})
    assert out["p"].tolist() == ["yes", "yes", "no", "no"]  # case/space-insensitive, empty -> otherwise
    out = tr(df, "derive_bin", {"column": "age", "edges": [0, 18, 65, float("inf")], "labels": ["kid", "adult", "senior"], "new_column": "b"})
    assert out["b"].tolist()[:3] == ["kid", "adult", "senior"] and pd.isna(out["b"].iloc[3])
    assert len(tr(df, "filter_rows", {"column": "age", "op": ">", "value": "20", "keep": True})) == 2
    assert len(tr(df, "filter_rows", {"column": "age", "op": ">", "value": "20", "keep": False})) == 2
    with pytest.raises(ValueError, match="must be a number"):
        tr(df, "filter_rows", {"column": "age", "op": ">", "value": "abc"})


def test_change_type_and_date_part():
    df = pd.DataFrame({"n": ["1,200", "30", None, "x"], "d": ["2024-01-05", "10/02/2024", None, "bad"], "f": ["yes", "No", "maybe", None]})
    assert tr(df, "change_type", {"column": "n", "to": "int"})["n"].tolist()[:2] == [1200, 30]
    assert tr(df, "change_type", {"column": "f", "to": "bool"})["f"].tolist()[:2] == [True, False]
    out = tr(df, "derive_date_part", {"column": "d", "part": "month", "new_column": "m", "dayfirst": True})
    assert out["m"].tolist()[:2] == [1, 2]  # dayfirst: 10/02 is 10 February and pd.isna(out["m"].iloc[3])


def test_join_null_keys_never_match_and_reports():
    left = pd.DataFrame({"k": [1, 2, None, None], "v": list("abcd")})
    right = pd.DataFrame({"k": [1, None], "w": ["X", "Y"]})
    out = tr(left, "join", {"table": "r", "how": "left", "left_on": ["k"], "right_on": ["k"]}, {"r": right})
    assert len(out) == 4 and out["w"].tolist() == ["X", None, None, None] or out["w"].isna().sum() == 3
    assert out["k"].isna().sum() == 2  # sentinels restored to empty
    rep = T.join_report(left, right, "left", ["k"], ["k"])
    assert rep["matched_left"] == 1 and rep["left_null_keys"] == 2 and rep["result_rows"] == 4


def test_join_row_explosion_is_reported_and_type_mismatch_blocked():
    left = pd.DataFrame({"k": [1, 1], "a": [1, 2]}); right = pd.DataFrame({"k": [1, 1, 1], "b": [1, 2, 3]})
    rep = T.join_report(left, right, "inner", ["k"], ["k"])
    assert rep["result_rows"] == 6 == len(tr(left, "join", {"table": "r", "how": "inner", "left_on": ["k"], "right_on": ["k"]}, {"r": right}))
    assert rep["dup_right_rows"] == 3
    with pytest.raises(ValueError, match="key types differ"):
        tr(left, "join", {"table": "r", "how": "left", "left_on": ["k"], "right_on": ["b"]}, {"r": right.assign(b=["a", "b", "c"])})
    with pytest.raises(ValueError, match="not loaded"):
        tr(left, "join", {"table": "nope", "how": "left", "left_on": ["k"], "right_on": ["k"]}, {})


def test_join_normalized_match_rate_exposes_case_and_space_mismatch():
    left = pd.DataFrame({"d": ["Sales", "HR ", "hr"]}); right = pd.DataFrame({"d": ["Sales", "HR"]})
    rep = T.join_report(left, right, "left", ["d"], ["d"])
    assert rep["match_rate"] == pytest.approx(1 / 3) and rep["normalized_match_rate"] == 1.0


def test_suggest_join_keys_finds_the_id_pair():
    left = pd.DataFrame({"cust": [1, 2, 3, 4], "amount": [5.0, 6, 7, 8]})
    right = pd.DataFrame({"customer_id": [1, 2, 3, 4, 5], "name": list("abcde")})
    top = T.suggest_join_keys(left, right)[0]
    assert (top["left"], top["right"]) == ("cust", "customer_id") and top["overlap"] == 1.0


def test_append_group_pivot_unpivot():
    a = pd.DataFrame({"g": ["x", "y", "x"], "h": ["p", "p", "q"], "v": [1, 2, 3]})
    b = pd.DataFrame({"g": ["z"], "v": [9], "extra": [1]})
    out = tr(a, "append", {"table": "b", "add_source": True}, {"b": b})
    assert len(out) == 4 and "extra" in out.columns and out["source_table"].tolist()[-1] == "b"
    g = tr(a, "group_by", {"by": ["g"], "aggs": {"v": ["sum", "mean"]}, "count_rows": True})
    assert g.set_index("g").loc["x", ["v_sum", "rows"]].tolist() == [4, 2]
    with pytest.raises(ValueError, match="not numeric"):
        tr(a, "group_by", {"by": ["g"], "aggs": {"h": ["sum"]}})
    pv = tr(a, "pivot", {"index": ["g"], "columns": "h", "values": "v", "agg": "sum"})
    assert set(pv.columns) == {"g", "p", "q"}
    un = tr(pv, "unpivot", {"id_vars": ["g"], "value_vars": ["p", "q"], "var_name": "h", "value_name": "v"})
    assert len(un) == 4


def test_rename_and_drop_guards():
    df = pd.DataFrame({"a": [1], "b": [2]})
    assert list(tr(df, "rename", {"mapping": {"a": "z"}}).columns) == ["z", "b"]
    with pytest.raises(ValueError, match="duplicate"):
        tr(df, "rename", {"mapping": {"a": "b"}})
    with pytest.raises(ValueError, match="every column"):
        tr(df, "drop_columns", {"columns": ["a", "b"]})


def test_transform_ops_work_through_engine_and_recipes():
    df = pd.DataFrame({"a": [1, 2]}); tables = {"t": pd.DataFrame({"a": [1], "z": ["k"]})}
    op = E.op_record("transform", None, "join", {"table": "t", "how": "left", "left_on": ["a"], "right_on": ["a"]}, "join")
    steps, errs = E.replay_recipe(df, E.recipe_from_json(E.recipe_to_json([op])), tables)
    assert not errs and steps[0][1]["z"].tolist()[0] == "k"
    steps, errs = E.replay_recipe(df, [op], {})  # table missing -> skipped and reported, no crash
    assert not steps and "not loaded" in errs[0]
