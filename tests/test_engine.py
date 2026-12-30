import io
import numpy as np
import pandas as pd
import openpyxl
import engine as E


def messy():
    return pd.DataFrame({
        "Name": [" Asha", "Ravi ", "Meena", "Ravi ", " Asha"],
        "Gender": ["Male", "male", "M", "Female", "F"],
        "Age": [25, np.nan, 31, 28, 25],
        "Joined": ["10/11/2026", "2026-11-10", "November 10, 2026", "01/02/2025", "10/11/2026"],
    })


def test_detects_expected_kinds():
    df = pd.concat([messy(), messy().iloc[[0]]], ignore_index=True)  # adds one exact duplicate row
    kinds = {i["kind"] for i in E.detect_issues(df)}
    assert {"missing", "whitespace", "inconsistent_text", "date_text", "duplicates"} <= kinds


def test_suggest_mapping_merges_case_and_abbreviations():
    m = E.suggest_mapping(pd.Series(["Male", "male", "M", "Female", "F", "f"]))
    assert m["M"] == "Male" and m["male"] == "Male" and m["F"] == "Female" and m["f"] == "Female"


def test_map_values_op_and_nulls_preserved():
    df = pd.DataFrame({"G": ["M", "F", None]})
    out = E.apply_op(df, "inconsistent_text", "G", "map_values", {"M": "Male", "F": "Female"})
    assert out["G"].tolist()[:2] == ["Male", "Female"] and pd.isna(out["G"].iloc[2])


def test_dayfirst_never_swaps_iso_dates():
    df = pd.DataFrame({"D": ["10/11/2026", "2026-11-10"]})
    assert E.apply_op(df, "date_text", "D", "date_dayfirst")["D"].tolist() == ["2026-11-10", "2026-11-10"]
    assert E.apply_op(df, "date_text", "D", "date_monthfirst")["D"].tolist() == ["2026-10-11", "2026-11-10"]


def test_ops_never_mutate_input():
    df = messy(); snap = df.copy()
    E.apply_op(df, "missing", "Age", "fill_median")
    E.apply_op(df, "duplicates", None, "keep_first")
    pd.testing.assert_frame_equal(df, snap)


def test_drop_columns_and_preview():
    df = messy()
    out = E.apply_op(df, "drop_columns", ["Age"], "drop")
    assert "Age" not in out.columns and "removed" in E.preview(df, out, ["Age"])[0]


def test_excel_export_formats_and_highlights():
    df = pd.DataFrame({"Employee_ID": range(1, 11), "Score": [10, 11, 12, 13, 14, 12, 11, 10, 13, 900],
                       "City": ["A"] * 9 + [None]})
    wb = openpyxl.load_workbook(io.BytesIO(E.to_excel_bytes(df)))
    ws = wb["Cleaned"]
    assert ws.freeze_panes == "A2" and ws["A2"].number_format == "0"
    assert ws["B11"].fill.fgColor.rgb.endswith("F8CBAD") and ws["C11"].fill.fgColor.rgb.endswith("FFF2CC")
