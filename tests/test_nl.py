import json
import pandas as pd
import pytest
import engine as E
import nl as N


@pytest.fixture
def df():
    return pd.DataFrame({"Name": ["a", "b"], "Age": [20.0, None], "Gender": ["M", "F"]})


def test_valid_plan_resolves_columns_case_insensitively(df):
    steps, errs = N.validate_plan(df, {"steps": [{"op": "fill_missing", "column": "age", "method": "median"}]})
    assert not errs and steps[0]["column"] == "Age" and steps[0]["action"] == "fill_median"


@pytest.mark.parametrize("step", [
    {"op": "__import__('os').system('rm -rf /')"},
    {"op": "fill_missing", "column": "Nope", "method": "mean"},
    {"op": "fill_missing", "column": "Name", "method": "mean"},
    {"op": "drop_columns", "columns": ["Name", "Age", "Gender"]},
    {"op": "standardize_case", "column": "Age", "style": "upper"},
    {"op": "to_date", "column": "Name", "format": "%Q%"},
    "not a dict",
])
def test_bad_steps_are_rejected_not_executed(df, step):
    steps, errs = N.validate_plan(df, {"steps": [step]})
    assert steps == [] and len(errs) == 1


def test_plan_from_fenced_json_and_run(df):
    fake = lambda s, u: "```json\n" + json.dumps({"steps": [
        {"op": "map_values", "column": "Gender", "mapping": {"M": "Male", "F": "Female"}},
        {"op": "fill_missing", "column": "Age", "method": "mean"}]}) + "\n```"
    raw = N.plan_from_text(df, "tidy up", fake)
    steps, errs = N.validate_plan(df, raw)
    res = N.run_plan(df, steps)
    assert not errs and res[-1]["after"]["Gender"].tolist() == ["Male", "Female"]
    assert res[-1]["after"]["Age"].isna().sum() == 0


def test_schema_sent_to_llm_has_no_full_data():
    big = pd.DataFrame({"x": [f"secret{i}" for i in range(100)]})
    assert len(N.schema_for_llm(big)[0]["samples"]) <= 5


def test_recommend_validates_against_available_options(df):
    issue = {"id": "missing::Name", "kind": "missing", "column": "Name", "text": "t"}
    assert N.recommend(df, issue, lambda s, u: '{"action":"fill_mode","reason":"text column"}')[0] == "fill_mode"
    with pytest.raises(ValueError):  # mean isn't offered for text columns
        N.recommend(df, issue, lambda s, u: '{"action":"fill_mean","reason":"x"}')


# ---------------- natural-language access to the transform tools ----------------
def _frame():
    return pd.DataFrame({"Name": ["Asha Rao", "Ravi Nair", "Meena K"], "Salary": [50000, 120000, 80000],
                         "Dept": ["Sales", "HR", "Sales"], "Joined": ["2024-01-05", "2023-03-10", "2022-07-01"]})


def _tables():
    return {"depts": pd.DataFrame({"Dept": ["Sales", "HR"], "Head": ["P", "Q"]})}


def _plan(*steps):
    return {"steps": list(steps)}


def test_nl_transform_steps_validate_run_and_record_replayable_ops():
    df, tables = _frame(), _tables()
    raw = _plan(
        {"op": "transform", "name": "split_column", "params": {"column": "Name", "delimiter": " ", "max_parts": 2, "names": ["First", "Last"]}},
        {"op": "transform", "name": "derive_conditional", "params": {"column": "Salary", "op": ">", "value": "70000", "then": "High", "otherwise": "Low", "new_column": "band"}},
        {"op": "transform", "name": "join", "params": {"table": "depts", "how": "left", "left_on": ["Dept"], "right_on": ["Dept"]}},
        {"op": "transform", "name": "derive_date_part", "params": {"column": "Joined", "part": "year", "new_column": "yr"}},
    )
    steps, errs = N.validate_plan(df, raw, tables)
    assert not errs and [s["kind"] for s in steps] == ["transform"] * 4
    res = N.run_plan(df, steps, tables)
    assert all("error" not in r for r in res)
    out = res[-1]["after"]
    assert out["band"].tolist() == ["Low", "High", "High"] and out["Head"].tolist() == ["P", "Q", "P"] and out["yr"].tolist() == [2024, 2023, 2022]
    ops = [E.op_record(s["kind"], s["column"], s["action"], s["value"], s["summary"]) for s in steps]   # what the app stores
    replayed, rerrs = E.replay_recipe(df, E.recipe_from_json(E.recipe_to_json(ops)), tables)
    assert not rerrs
    pd.testing.assert_frame_equal(replayed[-1][1], out)
    assert "rows" in res[0]["msg"] and not res[0]["diff"].empty


@pytest.mark.parametrize("step", [
    {"op": "transform", "name": "os_system", "params": {}},                                                  # not a known transform
    {"op": "transform", "name": "extract", "params": {"column": "Name", "pattern": r"(a+)+$", "new_column": "x"}},  # custom regex refused
    {"op": "transform", "name": "group_by", "params": {"by": ["Dept"], "aggs": {"Name": ["sum"]}}},          # sum of text
    {"op": "transform", "name": "split_column", "params": {"column": "Nope", "delimiter": " "}},             # unknown column
    {"op": "transform", "name": "join", "params": {"table": "ghost", "how": "left", "left_on": ["Dept"], "right_on": ["Dept"]}},
    {"op": "transform", "name": "derive_expression", "params": {"expr": "__import__('os').system('x')", "new_column": "z"}},
    {"op": "transform", "name": "rename", "params": "not an object"},
])
def test_nl_transform_bad_steps_rejected_before_anything_runs(step):
    steps, errs = N.validate_plan(_frame(), _plan(step), _tables())
    assert steps == [] and len(errs) == 1


def test_nl_mask_never_accepts_a_salt_from_the_model_and_bins_accept_infinity():
    df = _frame()
    steps, errs = N.validate_plan(df, _plan(
        {"op": "transform", "name": "mask", "params": {"column": "Name", "method": "hash", "salt": "model-invented"}},
        {"op": "transform", "name": "derive_bin", "params": {"column": "Salary", "edges": [float("-inf"), 60000, float("inf")], "labels": ["lo", "hi"], "new_column": "b"}}))
    assert not errs and "salt" not in steps[0]["value"]


def test_nl_plan_request_lists_other_tables_and_the_prompt_documents_transforms():
    seen = {}
    def fake(system, user):
        seen["system"], seen["user"] = system, user
        return '{"steps": []}'
    N.plan_from_text(_frame(), "join departments", fake, _tables())
    payload = json.loads(seen["user"])
    assert payload["tables"] == {"depts": ["Dept", "Head"]}
    assert "split_column" in seen["system"] and "fuzzy_dedupe" in seen["system"] and "ONE OF number" in seen["system"]
