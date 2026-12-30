import io
import numpy as np
import pandas as pd
import pytest
import engine as E
import report as R
import sources as S
import viz as V


class FakeResp:
    def __init__(self, body, ctype="text/csv; charset=utf-8"):
        self.body, self.headers = body, {"Content-Type": ctype}
    def __enter__(self): return self
    def __exit__(self, *a): return False
    def read(self, n=-1): return self.body


def test_sheet_url_parsing_and_host_restriction():
    u = S.sheets_csv_url("https://docs.google.com/spreadsheets/d/AbC_123-x/edit#gid=42")
    assert u == "https://docs.google.com/spreadsheets/d/AbC_123-x/export?format=csv&gid=42"
    for bad in ["https://evil.com/spreadsheets/d/abc/edit", "http://docs.google.com/spreadsheets/d/abc",
                "https://docs.google.com/document/d/abc", "https://docs.google.com/spreadsheets/d/abc/edit?gid=1;rm"]:
        with pytest.raises(ValueError):
            S.sheets_csv_url(bad)


def test_sheet_load_ok_and_private_sheet_message():
    ok = S.load_google_sheet("https://docs.google.com/spreadsheets/d/abc/edit", opener=lambda u, timeout: FakeResp(b"a,b\n1,2\n"))
    assert ok.shape == (1, 2)
    with pytest.raises(ValueError, match="private"):
        S.load_google_sheet("https://docs.google.com/spreadsheets/d/abc/edit",
                            opener=lambda u, timeout: FakeResp(b"<html>", "text/html"))


def test_outlier_methods_agree_on_obvious_outlier_and_mad_is_robust():
    s = pd.Series([10, 11, 12, 13, 14, 12, 11, 10, 13, 900, 950])
    for m in ("iqr", "mad"):
        assert E.outlier_bounds(s, m)[1] < 900
    # two huge values inflate the std, so the z-score bound masks them (classic z-score weakness)
    assert E.outlier_bounds(s, "zscore")[1] > 900


def test_outlier_cap_uses_selected_method():
    df = pd.DataFrame({"x": [10, 11, 12, 13, 14, 12, 11, 10, 13, 900]})
    out = E.apply_op(df, "outliers", "x", "cap", "mad")
    assert out["x"].max() < 100 and len(out) == len(df)
    assert len(E.apply_op(df, "outliers", "x", "remove", "iqr")) == 9


def test_quality_breakdown_consistent_with_score():
    df = pd.DataFrame({"a": [1, 1, None], "b": ["x", "x", "y"]})
    bd = E.quality_breakdown(df)
    assert bd["score"] == E.quality_score(df) and 0 <= bd["completeness"] <= 100


def test_recipe_roundtrip_replays_identically_on_new_file():
    raw = pd.DataFrame({"G": ["M", "male", "F", None], "Age": [20.0, None, 40.0, 30.0]})
    ops, cur = [], raw
    for kind, col, act, val in [("inconsistent_text", "G", "map_values", {"M": "Male", "male": "Male", "F": "Female"}),
                                ("missing", "Age", "fill_median", None)]:
        ops.append(E.op_record(kind, col, act, val, f"{kind}:{act}"))
        cur = E.apply_op(cur, kind, col, act, val)
    restored = E.recipe_from_json(E.recipe_to_json(ops))
    steps, errs = E.replay_recipe(raw, restored)
    assert not errs
    pd.testing.assert_frame_equal(steps[-1][1], cur)


def test_recipe_skips_bad_steps_and_rejects_garbage():
    df = pd.DataFrame({"a": [1, None]})
    ops = [E.op_record("missing", "nope", "fill_mean"), E.op_record("missing", "a", "rm_rf"),
           E.op_record("missing", "a", "fill_mean")]
    steps, errs = E.replay_recipe(df, ops)
    assert len(steps) == 1 and len(errs) == 2
    with pytest.raises(ValueError):
        E.recipe_from_json('{"hello": 1}')


def test_viz_functions_return_figures_or_none():
    df = pd.DataFrame({"x": [1.0, 2, 3, 4, 100], "g": ["a", "A", "b", None, "b"]})
    assert V.missing_bar(df) is not None and V.missing_bar(df.dropna()) is None
    assert V.distribution(df, "x", (0, 10)) is not None
    assert V.value_counts_bar(df["g"], "t") is not None
    assert V.overlay_hist(df, df, "x") is not None
    assert V.score_breakdown(E.quality_breakdown(df), E.quality_breakdown(df.dropna())) is not None


def test_html_report_escapes_labels():
    df = pd.DataFrame({"a": [1, None]})
    html = R.build_html_report(df, df.dropna(), ["<script>alert(1)</script>"])
    assert "<script>alert(1)</script>" not in html and "&lt;script&gt;" in html


def test_parse_numeric_text_currency_percent_negatives():
    s = pd.Series(["$1,200.00", "45%", "(300)", "₹1,00,000", "Rs. 500", " 12 ", "abc", None, "€ 7"])
    out = E.parse_numeric_text(s).tolist()
    assert out[:6] == [1200.0, 45.0, -300.0, 100000.0, 500.0, 12.0]
    assert np.isnan(out[6]) and np.isnan(out[7]) and out[8] == 7.0


def test_price_column_is_detected_and_converted_keeping_missing():
    df = pd.DataFrame({"Price": ["$1,200.00", "$950.50", None, "$2,000.00"] * 5})
    assert any(i["kind"] == "numeric_text" for i in E.detect_issues(df))
    out = E.apply_op(df, "numeric_text", "Price", "to_numeric")
    assert out["Price"].iloc[0] == 1200.0 and pd.isna(out["Price"].iloc[2]) and pd.api.types.is_numeric_dtype(out["Price"])


def test_ids_with_leading_zeros_are_not_flagged_as_numbers():
    df = pd.DataFrame({"Zip": ["00123", "04567", "01234", "98765"] * 5})
    assert not any(i["kind"] == "numeric_text" for i in E.detect_issues(df))
