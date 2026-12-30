# DataPilot

[![tests](https://github.com/Sahilbhekane/datapilot/actions/workflows/tests.yml/badge.svg)](https://github.com/Sahilbhekane/datapilot/actions/workflows/tests.yml)
![Python](https://img.shields.io/badge/python-3.11%2B-blue)
![License](https://img.shields.io/badge/license-MIT-green)

**A data-cleaning assistant that works like a careful analyst: it finds the problems, explains each one, previews every change, and waits for your approval.**

Most "AI cleans your data" tools change a sheet and ask you to trust the result. DataPilot is built the other way round: a deterministic cleaning engine does the work, an optional language model only *proposes* steps, and every step is validated, previewed, undoable and exportable as plain Python.

![DataPilot landing page](docs/screenshots/01-landing.png)

## What it does

| Area | Capabilities |
|---|---|
| **Detect** | Missing values, exact duplicates, numbers and dates stored as text (currency, `%`, accounting negatives, Indian digit grouping), extra spaces, inconsistent spellings and abbreviations, outliers (IQR, z-score, median/MAD). A 0 to 100 quality score is computed from measurable checks. |
| **Fix, with approval** | Each issue offers options and a before/after preview. Nothing changes until you press Apply, and every step can be undone. |
| **Transform** | Rename, change type, split, extract, formula / date-part / concatenated / binned / IF columns, row filters, joins and appends (with a join assistant), group-by, pivot, unpivot. |
| **Smart clean** | Near-duplicate values and rows (typos, punctuation), detection, validation and masking of emails, Indian phone numbers, PAN, Aadhaar (checksum), cards (Luhn), GSTIN and more, plus cross-column rules saved as a reusable **data contract**. |
| **Scale** | Open a big CSV or Parquet file by path, clean a representative sample interactively, then run the same steps on the full file with DuckDB doing the loading. |
| **Reproduce** | Export the session as a recipe (JSON), a runnable **Python pipeline** with command-line arguments, and a standalone **quality gate** script that exits with status 1 when rules fail (CI-friendly). |
| **AI (optional)** | Recommends an option per issue and turns plain-English requests into validated steps. |

## Screenshots

**Every issue gets options and a preview before anything changes**

![Issue preview](docs/screenshots/02-issues-preview.png)

**Join assistant: suggested keys, match rate and a warning if rows would multiply**

![Join assistant](docs/screenshots/03-join-assistant.png)

**Data contracts: rules learned or written by hand, checked on every file**

![Data contract](docs/screenshots/04-data-contract.png)

## Quick start

Requires Python 3.11 or newer.

```bash
git clone https://github.com/Sahilbhekane/datapilot.git
cd datapilot
python3 -m venv .venv
source .venv/bin/activate          # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python launch.py
```

The app opens at <http://localhost:8501>. Click **Try with sample data** to see it work, or upload your own CSV or Excel file.

`launch.py` runs Streamlit from the project folder and recreates `.streamlit/config.toml` if it is missing. `streamlit run app.py` also works from inside the folder.

## Typical workflow

1. **Load** a file, a shared Google Sheet, or a big file by path.
2. **Review** the issues, sorted by importance. Open one, pick an option, check the preview, press **Apply**.
3. **Transform** the data with the spreadsheet-style tools (join another table, split a column, filter rows...).
4. **Check rules**: add cross-column rules or let DataPilot suggest a starting contract, then clean first and suggest again so the contract describes how data *should* look.
5. **Export** the cleaned data and the pipeline that produced it.

## Pipelines and quality gates

The Export tab produces scripts that run without the app:

```bash
# re-run the exact cleaning steps on any file
python datapilot_cleaning.py new_data.csv -o cleaned.csv --table departments=departments.csv

# fail a build if the data breaks the contract
python datapilot_validate.py cleaned.csv     # prints PASS/FAIL per rule, exit status 1 on failure
```

A generated script contains readable pandas for simple steps and verbatim copies of DataPilot's own helper functions for the complex ones, so it behaves exactly like the app. The test suite runs the generated scripts as real programs and compares their output with the app's.

## Large files

Choose **Large file** in the sidebar and type the path to a CSV or Parquet file. DataPilot inspects it with DuckDB (nothing is uploaded), loads a working sample (10,000 to 250,000 rows), and you clean the sample as usual. **Export → Run on the full file** then applies the recorded steps to every row. Statistics such as medians and outlier limits are recomputed on the full data; mappings and rules built on the sample are applied as written.

As a reference point, a 2-million-row, 90 MB CSV went through six cleaning steps in about 14 seconds with roughly 0.9 GB of memory in a test environment.

## AI features (optional)

Add an Anthropic API key under **AI settings** (or set `ANTHROPIC_API_KEY`) to enable per-issue recommendations and the **Ask DataPilot** tab. The default model is `claude-sonnet-5-5`; override it with `DATAPILOT_MODEL`.

The AI is deliberately boxed in:

- It sees only column names, types, a few sample values and summary statistics, never the full dataset.
- It returns a JSON plan made of whitelisted operations. Each step is validated against your real columns and tables, dry-run on a small slice, and rejected if anything is off (unknown operation, missing column, custom regex, invalid parameters).
- Accepted steps run through the same engine as the buttons, with a preview and undo. The model never writes or executes code.

Without a key the whole app still works.

## Project layout

| File | Role |
|---|---|
| `app.py` | Streamlit interface |
| `ui.py`, `viz.py` | Styling, layout helpers, Plotly charts |
| `engine.py` | Detection, cleaning operations, quality score, recipes |
| `transforms.py` | Column tools, joins, reshaping, join assistant |
| `fuzzy.py`, `semantic.py`, `contracts.py` | Near-duplicate matching, personal-data detection and masking, data contracts |
| `bigdata.py` | DuckDB loading, sampling and full-file runs |
| `codegen.py` | Python pipeline and quality-gate script generation |
| `nl.py` | Natural-language planning with validation |
| `sources.py`, `report.py`, `launch.py` | Google Sheets loading, HTML report, launcher |
| `tests/` | Unit, integration and script-parity tests |

## Tests

```bash
pip install -r requirements-dev.txt
python -m pytest
```

The suite runs on Python 3.11 and 3.12 in CI. It includes end-to-end checks that execute the exported scripts and compare them with the app's results.

## Limitations

- Single-user, local app: there are no accounts or hosted multi-user mode.
- The interactive session and the full-file run hold the data in memory (one working copy at a time for full runs), so files much larger than a third of your RAM will not fit.
- Near-duplicate matching compares characters. Different names for the same thing (for example Bangalore and Bengaluru) need the manual mapping table.
- Suggested rules and mappings describe the data as it is when you ask, mistakes included. Review them before saving a contract.
- Google Sheets loading works for sheets shared as "anyone with the link can view".

## Roadmap

- Hosted version with authentication (FastAPI backend plus a web front end).
- SQL export of cleaning pipelines.
- More data sources and a command-line interface for running recipes in batch.

## License

MIT. See [LICENSE](LICENSE).
