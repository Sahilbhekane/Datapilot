import duckdb
import numpy as np
import pandas as pd
import pytest
import bigdata as B
import engine as E


@pytest.fixture
def big_csv(tmp_path):
    rng = np.random.default_rng(5)
    n = 40_000
    df = pd.DataFrame({
        "id": np.arange(n),
        "city": rng.choice(["Pune", "pune ", "Goa", "Delhi"], n),
        "amount": [f"${v:,}" for v in rng.integers(10, 5000, n)],
        "qty": rng.integers(1, 9, n).astype(object),
        "score": rng.normal(50, 5, n),
    })
    df.loc[n - 3, "qty"] = "n/a"          # a dirty value deep in the file: must not break type detection
    df.loc[10, "score"] = np.nan
    df = pd.concat([df, df.iloc[:25]], ignore_index=True)  # 25 exact duplicates
    p = tmp_path / "orders.csv"
    df.to_csv(p, index=False)
    return p


def ops():
    return [
        E.op_record("whitespace", "city", "trim", None, "trim city"),
        E.op_record("inconsistent_text", "city", "title", None, "title case"),
        E.op_record("numeric_text", "amount", "to_numeric", None, "amount to numbers"),
        E.op_record("numeric_text", "qty", "to_numeric", None, "qty to numbers"),
        E.op_record("missing", "score", "fill_median", None, "fill score"),
        E.op_record("duplicates", None, "keep_first", None, "dedupe"),
    ]


def test_file_info_and_dirty_values_do_not_break_loading(big_csv):
    info = B.file_info(str(big_csv))
    assert info["rows"] == 40_025 and info["cols"] == 5 and info["fits_in_memory"] and info["size_mb"] > 0
    full = B.load_full(str(big_csv))
    assert len(full) == 40_025 and pd.api.types.is_string_dtype(full["qty"])  # text because of 'n/a', not a crash
    assert pd.api.types.is_numeric_dtype(full["score"])


def test_sampling_modes(big_csv):
    s1, total = B.sample_frame(str(big_csv), 5_000, "random", seed=1)
    s2, _ = B.sample_frame(str(big_csv), 5_000, "random", seed=1)
    s3, _ = B.sample_frame(str(big_csv), 5_000, "random", seed=2)
    assert total == 40_025 and len(s1) == 5_000 and s1.equals(s2) and not s1.equals(s3)
    first, _ = B.sample_frame(str(big_csv), 100, "first")
    assert first["id"].tolist() == list(range(100))
    whole, _ = B.sample_frame(str(big_csv), 1_000_000)
    assert len(whole) == total  # file smaller than the sample size: load everything


def test_run_recipe_matches_replay_and_keeps_no_intermediates(big_csv):
    df = B.load_full(str(big_csv))
    steps, errs = E.replay_recipe(df, ops())
    final, errs2, applied = E.run_recipe(df, ops())
    assert not errs and not errs2 and applied == 6
    pd.testing.assert_frame_equal(steps[-1][1], final)
    # a bad step is skipped and reported, and later steps still run
    bad = ops()[:2] + [E.op_record("missing", "nope", "fill_mean", None, "ghost")] + ops()[2:]
    final3, errs3, applied3 = E.run_recipe(df, bad)
    assert len(errs3) == 1 and "ghost" in errs3[0] and applied3 == 6


def test_run_on_file_end_to_end_csv_and_parquet(big_csv, tmp_path):
    rules = [{"name": "amount positive", "type": "range", "column": "amount", "min": 0}]
    res = B.run_on_file(str(big_csv), ops(), str(tmp_path / "out" / "clean.csv"), rules=rules)
    assert res["rows_in"] == 40_025 and res["rows_out"] == 40_000 and res["applied"] == 6 and res["skipped"] == 0
    assert res["report"].loc[0, "status"] == "pass" and res["out_mb"] > 0
    out = pd.read_csv(res["out_path"])
    assert len(out) == 40_000 and set(out["city"]) == {"Pune", "Goa", "Delhi"} and out["amount"].dtype.kind in "if"
    res2 = B.run_on_file(str(big_csv), ops(), str(tmp_path / "clean.parquet"))
    back = duckdb.read_parquet(res2["out_path"]).df()
    assert len(back) == 40_000 and back["city"].nunique() == 3


def test_sample_recipe_scales_to_full_file(big_csv):
    """The point of sample-then-run: stats like medians are recomputed on the FULL data, not copied from the sample."""
    sample, _ = B.sample_frame(str(big_csv), 2_000, "random", seed=3)
    op = [E.op_record("missing", "score", "fill_median", None, "fill")]
    full = B.load_full(str(big_csv))
    out, _, _ = E.run_recipe(full, op)
    assert out["score"].isna().sum() == 0 and out.loc[10, "score"] == pytest.approx(full["score"].median())
    assert out.loc[10, "score"] != sample["score"].median()


def test_path_and_format_validation(tmp_path):
    with pytest.raises(ValueError, match="not found"):
        B.file_info(str(tmp_path / "nope.csv"))
    f = tmp_path / "x.xlsx"; f.write_bytes(b"x")
    with pytest.raises(ValueError, match="csv"):
        B.file_info(str(f))
    with pytest.raises(ValueError, match="csv or .parquet"):
        B.save_frame(pd.DataFrame({"a": [1]}), str(tmp_path / "o.txt2"))
    assert len(B.to_parquet_bytes(pd.DataFrame({"a": [1, 2]}))) > 0


def test_permission_errors_get_a_plain_explanation(big_csv, tmp_path, monkeypatch):
    from pathlib import Path
    real_open = Path.open

    def blocked(self, *a, **k):
        if self.name == "orders.csv":
            raise PermissionError(1, "Operation not permitted")
        return real_open(self, *a, **k)

    monkeypatch.setattr(Path, "open", blocked)
    with pytest.raises(ValueError, match="Full Disk Access") as e:
        B.file_info(str(big_csv))
    assert "Finder" in str(e.value) and "orders.csv" in str(e.value)
    monkeypatch.undo()
    assert B.file_info(str(big_csv))["rows"] > 0   # unaffected when access is fine


def test_unwritable_output_folder_is_explained(tmp_path, monkeypatch):
    from pathlib import Path
    def denied(self, *a, **k):
        raise PermissionError(1, "Operation not permitted")
    monkeypatch.setattr(Path, "touch", denied)
    with pytest.raises(ValueError, match="Cannot write"):
        B.save_frame(pd.DataFrame({"a": [1]}), str(tmp_path / "x.csv"))
