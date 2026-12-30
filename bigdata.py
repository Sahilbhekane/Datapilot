"""Big-file support with DuckDB: inspect, sample, and fully load CSV/Parquet files from disk without uploading.
Workflow: clean a representative sample interactively, then run the recorded recipe on the whole file."""
from __future__ import annotations

import os
import time
from pathlib import Path

import duckdb
import pandas as pd

import engine as E

CSV_SUFFIXES = {".csv", ".tsv", ".txt"}
PARQUET_SUFFIXES = {".parquet", ".pq"}


_PERMISSION_HELP = (
    "The operating system is not letting DataPilot read this file ('Operation not permitted'). On a Mac this usually happens "
    "with files in Downloads, Desktop or Documents. Fix it in one of two ways: (1) in Finder, drag the file into another folder "
    "such as ~/datasets and use that path, or (2) give your terminal app Full Disk Access (System Settings > Privacy & Security > "
    "Full Disk Access), quit and reopen the terminal, and start DataPilot again. Small files can also just use 'Upload file'."
)


def _check_readable(p: Path) -> None:
    """Open the file from Python first, so a permission problem gets a clear explanation instead of a raw engine error."""
    try:
        with p.open("rb") as f:
            f.read(1)
    except PermissionError as e:
        raise ValueError(f"{_PERMISSION_HELP}\nFile: {p}") from e


def resolve(path: str) -> Path:
    p = Path(os.path.expanduser(str(path).strip())).resolve()
    if not p.is_file():
        raise ValueError(f"File not found: {p}")
    if p.suffix.lower() not in CSV_SUFFIXES | PARQUET_SUFFIXES:
        raise ValueError("Use a .csv, .tsv or .parquet file.")
    _check_readable(p)
    return p


def _relation(con, p: Path):
    if p.suffix.lower() in PARQUET_SUFFIXES:
        rel = con.read_parquet(str(p))
    else:
        # sample_size=-1: look at every row before choosing column types, so a few dirty values make a column text
        # (like pandas) instead of failing halfway through the file.
        rel = con.read_csv(str(p), sample_size=-1)
    rel.create_view("src", replace=True)
    return rel


def machine_memory_bytes() -> int | None:
    try:
        return os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES")
    except (ValueError, OSError, AttributeError):
        return None


def file_info(path: str) -> dict:
    p = resolve(path)
    con = duckdb.connect()
    try:
        _relation(con, p)
        rows = con.sql("SELECT count(*) FROM src").fetchall()[0][0]
        cols = len(con.sql("SELECT * FROM src LIMIT 0").columns)
    finally:
        con.close()
    size = p.stat().st_size
    mem = machine_memory_bytes()
    est = size * 8  # CSV text typically needs several times its size as pandas objects
    return dict(path=str(p), name=p.name, size_mb=round(size / 1e6, 1), rows=int(rows), cols=cols,
                est_full_mb=round(est / 1e6), memory_mb=round(mem / 1e6) if mem else None,
                fits_in_memory=(mem is None or est < 0.7 * mem))


def sample_frame(path: str, n: int = 50_000, how: str = "random", seed: int = 7):
    """Return (sample_dataframe, total_rows). 'random' is a reservoir sample; 'first' takes the first n rows."""
    p = resolve(path)
    n = int(n)
    con = duckdb.connect()
    try:
        rel = _relation(con, p)
        total = con.sql("SELECT count(*) FROM src").fetchall()[0][0]
        if total <= n:
            return rel.df(), int(total)
        if how == "first":
            return con.sql(f"SELECT * FROM src LIMIT {n}").df(), int(total)
        return con.sql(f"SELECT * FROM src USING SAMPLE {n} ROWS (reservoir, {int(seed)})").df(), int(total)
    finally:
        con.close()


def load_full(path: str) -> pd.DataFrame:
    p = resolve(path)
    con = duckdb.connect()
    try:
        return _relation(con, p).df()
    finally:
        con.close()


def save_frame(df: pd.DataFrame, path: str) -> Path:
    out = Path(os.path.expanduser(str(path).strip())).resolve()
    if out.suffix.lower() not in CSV_SUFFIXES | PARQUET_SUFFIXES:
        raise ValueError("Output must end in .csv or .parquet")
    try:
        out.parent.mkdir(parents=True, exist_ok=True)
        out.parent.joinpath(".datapilot_write_test").touch()
        out.parent.joinpath(".datapilot_write_test").unlink()
    except PermissionError as e:
        raise ValueError(f"Cannot write to {out.parent}. Choose another folder (for example ~/datasets). "
                         "On a Mac, Downloads/Desktop/Documents may need Full Disk Access for your terminal.") from e
    con = duckdb.connect()
    try:
        rel = con.from_df(df)
        if out.suffix.lower() in PARQUET_SUFFIXES:
            rel.write_parquet(str(out))
        else:
            rel.write_csv(str(out))
    finally:
        con.close()
    return out


def to_parquet_bytes(df: pd.DataFrame) -> bytes:
    import tempfile
    with tempfile.TemporaryDirectory() as d:
        return save_frame(df, str(Path(d) / "out.parquet")).read_bytes()


def run_on_file(path: str, ops: list[dict], out_path: str, tables: dict | None = None, rules: list[dict] | None = None) -> dict:
    """Load the whole file, apply the recorded steps (no intermediate copies), save, optionally check a contract."""
    t0 = time.time()
    df = load_full(path)
    rows_in = len(df)
    final, errors, applied = E.run_recipe(df, ops, tables)
    del df
    report = None
    if rules:
        import contracts as C
        report = C.check_contract(final, rules)
    out = save_frame(final, out_path)
    return dict(rows_in=rows_in, rows_out=len(final), cols_out=final.shape[1], applied=applied, skipped=len(errors), errors=errors,
                seconds=round(time.time() - t0, 1), out_path=str(out), out_mb=round(out.stat().st_size / 1e6, 1), report=report)
