import functools
import os
import re
from pathlib import Path

import pandas as pd
import streamlit as st

import engine as E
import nl as N
import bigdata as B
import codegen as CG
import contracts as C
import fuzzy as F
import report as R
import semantic as SM
import sources as S
import transforms as T
import ui
import viz as V

SAMPLE = Path(__file__).parent / "sample_messy_employees.csv"
DEMO_DEPTS = pd.DataFrame({"Department": ["Sales", "Engineering", "HR", "Finance"],
                           "Manager": ["Priya", "Arjun", "Meena", "Rahul"], "Budget_Lakhs": [120, 450, 60, 90]})

st.set_page_config(page_title="DataPilot", page_icon=":material/analytics:", layout="wide")
ui.inject_css()

ss = st.session_state
for k, v in dict(original=None, df=None, history=[], file_key=None, name="", version=0, issues=[], issues_ver=-1,
                 bd={}, orig_bd={}, plan=None, recs={}, tables={}, rules=[], fuzzy=None, sem=[], sem_ver=-1, big=None, big_info=None, big_result=None).items():
    ss.setdefault(k, v)
# history entries: (dataframe_before, label, op_record)


def set_df(new_df):
    ss.df = new_df
    ss.version += 1


def start_session(new_df, key, name):
    ss.original, ss.history, ss.plan, ss.recs, ss.file_key, ss.name = new_df, [], None, {}, key, name
    ss.tables, ss.big, ss.big_result = {}, None, None
    set_df(new_df.copy())
    ss.orig_bd = E.quality_breakdown(new_df)


def push(before, label, op):
    ss.history.append((before, label, op))


# ================= Sidebar =================
ui.brand()
if not (Path.cwd() / ".streamlit" / "config.toml").exists():
    st.sidebar.caption("Theme file not found. Start with `python launch.py` from the datapilot folder for the full look.")
source = st.sidebar.segmented_control("Data source", ["Upload", "Sheet", "Large file"], default="Upload", key="src") or "Upload"
if source == "Upload":
    up = st.sidebar.file_uploader("CSV or Excel", type=["csv", "xlsx", "xls"], label_visibility="collapsed")
    if up is not None and ss.file_key != ("file", up.name, up.size):
        try:
            start_session(E.load_file(up), ("file", up.name, up.size), up.name)
        except Exception as e:
            st.sidebar.error(f"Could not read file: {e}")
elif source == "Sheet":
    url = st.sidebar.text_input("Sheet link", placeholder="https://docs.google.com/spreadsheets/d/…",
                                help="The sheet must be shared as 'Anyone with the link can view'.")
    if st.sidebar.button("Load sheet", disabled=not url, width="stretch"):
        try:
            start_session(S.load_google_sheet(url), ("sheet", url), "Google Sheet")
        except Exception as e:
            st.sidebar.error(str(e))
else:  # Large file: read from disk with DuckDB, work on a sample, run the steps on everything at the end
    big_path = st.sidebar.text_input("Path to a CSV or Parquet file on this computer", key="big_path",
                                     placeholder="/Users/you/data/orders.csv", help="Nothing is uploaded: DuckDB reads the file where it is.")
    if st.sidebar.button("Inspect file", disabled=not big_path.strip(), width="stretch", key="big_inspect"):
        try:
            with st.spinner("Scanning file…"):
                ss.big_info = dict(entered=big_path, **B.file_info(big_path))
        except Exception as e:
            ss.big_info = None
            st.sidebar.error(str(e))
    bi = ss.big_info if ss.big_info and ss.big_info["entered"] == big_path else None
    if bi:
        st.sidebar.caption(f"**{bi['name']}** · {bi['rows']:,} rows × {bi['cols']} columns · {bi['size_mb']} MB")
        if not bi["fits_in_memory"]:
            st.sidebar.warning(f"Running on the full file may need about {bi['est_full_mb']:,} MB of memory; this computer has about "
                               f"{bi['memory_mb']:,} MB. The sample workflow still works.")
        n_sample = st.sidebar.select_slider("Working sample (rows)", [10_000, 25_000, 50_000, 100_000, 250_000], value=50_000, key="big_n")
        how = st.sidebar.radio("Sample", ["random", "first"], horizontal=True, key="big_how",
                               format_func={"random": "Random rows", "first": "First rows"}.get)
        if st.sidebar.button("Load working sample", type="primary", width="stretch", key="big_load"):
            try:
                with st.spinner("Sampling…"):
                    sample_df, total = B.sample_frame(bi["path"], n_sample, how)
                start_session(sample_df, ("big", bi["path"], n_sample, how), bi["name"])
                ss.big = dict(path=bi["path"], rows=total, sample=len(sample_df), how=how, fits=bi["fits_in_memory"],
                              est_full_mb=bi["est_full_mb"], memory_mb=bi["memory_mb"])
                st.rerun()
            except Exception as e:
                st.sidebar.error(str(e))

with st.sidebar.expander("AI settings"):
    api_key = st.text_input("Anthropic API key", type="password") or os.getenv("ANTHROPIC_API_KEY")
    st.caption("Optional. Enables recommendations and natural-language commands. "
               "AI sees only column names, types and a few sample values, never the full dataset.")
llm = functools.partial(N.call_llm, api_key=api_key) if api_key else None

# ================= Landing =================
if ss.df is None:
    ui.hero()
    c1, c2 = st.columns([1, 3])
    if c1.button("Try with sample data", type="primary", width="stretch", disabled=not SAMPLE.exists()):
        start_session(pd.read_csv(SAMPLE), ("sample",), "sample_messy_employees.csv")
        ss.tables["departments"] = DEMO_DEPTS.copy()
        st.rerun()
    c2.markdown('<p class="dp-note" style="margin-top:.6rem">…or upload a CSV / Excel file, load a Google Sheet, or open a big file by its path, from the sidebar.</p>',
                unsafe_allow_html=True)
    st.write("")
    ui.feature_cards()
    st.stop()

df = ss.df
if ss.issues_ver != ss.version:  # detection is cached per dataset version
    ss.issues = E.detect_issues(df)
    ss.bd = E.quality_breakdown(df, ss.issues)
    ss.issues_ver = ss.version

# ================= Sidebar: score & controls =================
st.sidebar.divider()
st.sidebar.markdown("**Data quality**")
st.sidebar.plotly_chart(ui.gauge(ss.bd["score"], ss.orig_bd["score"]), width="stretch", config={"displayModeBar": False})
u1, u2 = st.sidebar.columns(2)
if u1.button("Undo", disabled=not ss.history, width="stretch"):
    set_df(ss.history.pop()[0])
    st.rerun()
if u2.button("Reset", disabled=not ss.history, width="stretch"):
    ss.history = []
    set_df(ss.original.copy())
    st.rerun()
with st.sidebar.expander("Apply a saved recipe"):
    rf = st.file_uploader("Recipe (.json)", type=["json"], key="recipe_up")
    if st.button("Run recipe", disabled=rf is None, width="stretch"):
        try:
            steps, errs = E.replay_recipe(df, E.recipe_from_json(rf.getvalue().decode("utf-8")), ss.tables)
            for before, _, op in steps:
                push(before, f"Recipe: {op.get('label', op['kind'])}", op)
            if steps:
                set_df(steps[-1][1])
            for e in errs:
                st.warning(e)
            if steps:
                st.success(f"Applied {len(steps)} step(s).")
        except Exception as e:
            st.error(f"Invalid recipe: {e}")

with st.sidebar.expander("Add table (for joins & appends)"):
    tf = st.file_uploader("CSV or Excel", type=["csv", "xlsx", "xls"], key="tbl_up")
    tname = st.text_input("Table name", key="tbl_name", placeholder="customers")
    if st.button("Add table", disabled=tf is None or not tname.strip(), width="stretch"):
        try:
            ss.tables[re.sub(r"\W+", "_", tname.strip())] = E.load_file(tf)
            st.rerun()
        except Exception as e:
            st.error(f"Could not read table: {e}")
    for _n, _t in list(ss.tables.items()):
        c1, c2 = st.columns([5, 1])
        c1.caption(f"**{_n}** · {len(_t):,} rows × {_t.shape[1]} cols")
        c2.button("✕", key=f"rm_{_n}", on_click=lambda n=_n: ss.tables.pop(n, None))


def tr_apply(name, params, key):
    """Shared preview + Apply for every transform."""
    label = T.describe(name, params)
    try:
        after = E.apply_op(df, "transform", None, name, params, tables=ss.tables)
    except Exception as e:
        st.warning(str(e))
        return
    sm = T.summarize(df, after)
    m = st.columns(3)
    m[0].metric("Rows", f"{sm['rows'][0]:,} → {sm['rows'][1]:,}")
    m[1].metric("Columns", f"{sm['cols'][0]} → {sm['cols'][1]}")
    m[2].metric("Columns added / removed", f"+{len(sm['added'])} / −{len(sm['removed'])}")
    focus = (sm["added"] + [c for c in after.columns if c not in sm["added"]])[:8]
    st.dataframe(after.loc[:, ~after.columns.duplicated()][focus].head(8), width="stretch")
    if st.button("Apply", type="primary", width="stretch", key=f"tr_ok_{key}"):
        push(df, label, E.op_record("transform", None, name, params, label))
        set_df(after)
        st.rerun()


# ================= Header =================
ui.dataset_header(ss.name, len(df), df.shape[1])
ui.tracker(len(ss.issues), len(ss.history))
if ss.big:
    if ss.big["sample"] >= ss.big["rows"]:
        st.caption(f"Large-file mode: the whole file ({ss.big['rows']:,} rows) fits in the working sample.")
    else:
        st.info(f"Working on a {'random sample' if ss.big['how'] == 'random' else 'slice from the start'} of **{ss.big['sample']:,}** rows "
                f"out of **{ss.big['rows']:,}**. Clean here as usual, then run your steps on the whole file from the **Export** tab.")
tab_over, tab_fix, tab_tr, tab_ai, tab_cmp, tab_hist, tab_export = st.tabs(
    ["Overview", f"Issues ({len(ss.issues)})", "Transform", "Ask DataPilot", "Compare", "History", "Export"])

# ---------- Overview ----------
with tab_over:
    k = st.columns(5)
    k[0].metric("Rows", f"{len(df):,}", border=True)
    k[1].metric("Columns", df.shape[1], border=True)
    k[2].metric("Missing cells", f"{int(df.isna().sum().sum()):,}", border=True)
    k[3].metric("Duplicate rows", int(df.duplicated().sum()), border=True)
    gain = round(ss.bd["score"] - ss.orig_bd["score"], 1)
    k[4].metric("Quality score", f"{ss.bd['score']}", f"{gain:+.1f}" if gain else None, border=True)
    left, right = st.columns(2)
    with left, st.container(border=True):
        fig = V.missing_bar(df)
        if fig:
            st.plotly_chart(fig, width="stretch")
        else:
            st.success("No missing values.")
    with right, st.container(border=True):
        nums = sorted(df.select_dtypes(include="number").columns,
                      key=lambda c: bool(re.search(r"(^|_|\s)(id|code|zip|pin)($|_|\s)", str(c).lower())))
        if nums:
            col = st.selectbox("Distribution of", nums, key="ov_col")
            fig = V.distribution(df, col)
            if fig:
                st.plotly_chart(fig, width="stretch")
        else:
            st.info("No numeric columns.")
    st.subheader("Columns")
    cs = E.column_summary(df)
    cs["missing %"] = (cs["missing"] / max(len(df), 1) * 100).round(1)
    st.dataframe(cs[["dtype", "missing", "missing %", "unique", "sample"]], width="stretch",
                 column_config={"missing %": st.column_config.ProgressColumn("Missing %", min_value=0, max_value=100, format="%.1f%%")})
    st.subheader("Sample records")
    st.dataframe(df.head(20), width="stretch")

# ---------- Issues & suggestions ----------
with tab_fix:
    issues = sorted(ss.issues, key=lambda i: (ui.RANK[i["kind"]], str(i["column"])))
    if not issues:
        st.success("No issues detected. Your dataset looks clean.")
    else:
        counts = {}
        for i in issues:
            counts[i["kind"]] = counts.get(i["kind"], 0) + 1
        st.write(f"**{len(issues)} potential issues.** Nothing changes until you press **Apply**.")
        ui.chips(counts)
        st.caption(ui.SEVERITY_LEGEND)
        chosen = st.pills("Filter by type", list(counts), selection_mode="multi", key=f"flt_{ss.version}",
                          format_func=lambda k: ui.KINDS[k])
        issues = [i for i in issues if not chosen or i["kind"] in chosen]
    for issue in issues:
        iid, kind, col = issue["id"], issue["kind"], issue["column"]
        dot = ui.DOTS[ui.severity(issue, len(df))]
        with st.expander(f"{dot}  {issue['text']}"):
            opts = E.options_for(issue, df)
            labels = dict(opts)
            left, right = st.columns([5, 6], gap="large")
            value, err = None, None
            with left:
                st.caption(issue["hint"])
                if llm and st.button("Recommend an option", key=f"rec_{iid}"):
                    try:
                        ss.recs[f"{ss.version}:{iid}"] = N.recommend(df, issue, llm)
                    except Exception as e:
                        st.warning(f"AI recommendation failed: {e}")
                rec = ss.recs.get(f"{ss.version}:{iid}")
                if rec:
                    st.info(f"**Recommended: {labels[rec[0]]}.** {rec[1]}")
                action = st.radio("What would you like to do?", [a for a, _ in opts],
                                  format_func=lambda a, labels=labels: labels[a], key=f"act_{iid}_{ss.version}")
                if action == "fill_custom":
                    value = st.text_input("Custom value", key=f"val_{iid}")
                elif action == "map_values":
                    sm = E.suggest_mapping(df[col])
                    uniq = list(dict.fromkeys(df[col].dropna().astype(str).str.strip()))
                    base = pd.DataFrame({"Current value": uniq, "Replace with": [sm.get(u, u) for u in uniq]})
                    edited = st.data_editor(base, key=f"map_{iid}_{ss.version}", disabled=["Current value"],
                                            hide_index=True, width="stretch")
                    value = {a: (b if b else a) for a, b in zip(edited["Current value"], edited["Replace with"])}
                if kind == "date_text" and action != "ignore":
                    value = st.text_input("Output format", "%Y-%m-%d", key=f"fmt_{iid}")
                if kind == "outliers":
                    value = st.selectbox("Detection method", list(E.OUTLIER_METHODS), format_func=E.OUTLIER_METHODS.get,
                                         key=f"meth_{iid}_{ss.version}")
            after = None
            if action != "ignore":
                try:
                    after = E.apply_op(df, kind, col, action, value)
                except Exception as e:
                    err = str(e)
            with right:
                if kind == "outliers":
                    fig = V.distribution(df, col, E.outlier_bounds(df[col].dropna(), value))
                    if fig:
                        st.plotly_chart(fig, width="stretch", key=f"dist_{iid}_{ss.version}")
                if action == "ignore":
                    st.info("No change will be made. This issue stays flagged.")
                elif err:
                    st.warning(err)
                else:
                    msg, diff = E.preview(df, after, col)
                    st.markdown(f"**Preview:** {msg}")
                    if kind == "inconsistent_text":
                        c1, c2 = st.columns(2)
                        for c, frame, title in ((c1, df, "Before"), (c2, after, "After")):
                            fig = V.value_counts_bar(frame[col], title)
                            if fig:
                                c.plotly_chart(fig, width="stretch", key=f"vc_{title}_{iid}_{ss.version}")
                    st.dataframe(diff.head(15), width="stretch")
                    if st.button("Apply this fix", type="primary", width="stretch", key=f"btn_{iid}"):
                        label = f"{issue['text']} → {labels[action]}"
                        push(df, label, E.op_record(kind, col, action, value, label))
                        set_df(after)
                        st.rerun()

# ---------- Transform (column tools, combine, reshape) ----------
with tab_tr:
    st.caption("Spreadsheet-style power tools. Every change is previewed first, can be undone, and is saved in your recipe and exported Python script.")
    cols = list(df.columns)
    text_cols = [c for c in cols if pd.api.types.is_string_dtype(df[c]) or df[c].dtype == object]
    num_cols = list(df.select_dtypes(include="number").columns)
    group = st.segmented_control("Tool group", ["Columns", "Rows", "Combine tables", "Reshape", "Smart clean"], default="Columns", key="tr_group") or "Columns"

    if group == "Columns":
        tool = st.selectbox("Tool", ["Rename columns", "Change type", "Split column", "Extract from text", "New column: formula",
                                     "New column: date part", "New column: join text", "New column: bins", "New column: IF condition",
                                     "Drop columns"], key="tr_tool_c")
        if tool == "Rename columns":
            ed = st.data_editor(pd.DataFrame({"Current name": cols, "New name": cols}), key=f"tr_ren_{ss.version}",
                                disabled=["Current name"], hide_index=True, width="stretch")
            mp = {a: b for a, b in zip(ed["Current name"], ed["New name"]) if b and a != b}
            if mp:
                tr_apply("rename", {"mapping": mp}, "ren")
            else:
                st.info("Edit a name in the table to preview.")
        elif tool == "Change type":
            c1, c2 = st.columns(2)
            col = c1.selectbox("Column", cols, key="tr_ct_col")
            to = c2.selectbox("Convert to", ["int", "float", "text", "date", "bool", "category"], key="tr_ct_to",
                              format_func=lambda x: {"int": "Whole number", "float": "Decimal number", "text": "Text", "date": "Date",
                                                     "bool": "Yes/No (boolean)", "category": "Category"}[x])
            dayfirst = st.checkbox("Read ambiguous dates as day/month (10/02 = 10 Feb)", key="tr_ct_df") if to == "date" else False
            tr_apply("change_type", {"column": col, "to": to, "dayfirst": dayfirst}, "ct")
        elif tool == "Split column":
            c1, c2, c3 = st.columns([3, 2, 2])
            col = c1.selectbox("Column to split", text_cols or cols, key="tr_sp_col")
            delim = c2.text_input("Split on", ",", key="tr_sp_d")
            n = int(c3.number_input("Max parts", 2, 10, 2, key="tr_sp_n"))
            names = st.text_input("New column names (optional, comma-separated)", key="tr_sp_names", placeholder="First, Last")
            keep = st.checkbox("Keep the original column", True, key="tr_sp_keep")
            tr_apply("split_column", {"column": col, "delimiter": delim, "max_parts": n, "keep_original": keep,
                                      "names": [x.strip() for x in names.split(",") if x.strip()] or None}, "sp")
        elif tool == "Extract from text":
            c1, c2 = st.columns(2)
            col = c1.selectbox("Column", text_cols or cols, key="tr_ex_col")
            preset = c2.selectbox("What to extract", list(T.PRESETS) + ["custom regex"], key="tr_ex_p")
            pat = st.text_input("Regex (use one group to capture)", key="tr_ex_re") if preset == "custom regex" else preset
            new = st.text_input("New column name", f"{col}_extracted", key=f"tr_ex_new_{col}")
            if pat:
                tr_apply("extract", {"column": col, "pattern": pat, "new_column": new}, "ex")
            else:
                st.info("Enter a pattern.")
        elif tool == "New column: formula":
            st.caption("Use column names; put `backticks` around names with spaces. Example: Salary * 12 or `Base Pay` + Bonus")
            expr = st.text_input("Formula", key="tr_fx_e", placeholder="Salary * 12")
            new = st.text_input("New column name", key="tr_fx_n")
            if expr and new:
                tr_apply("derive_expression", {"expr": expr, "new_column": new}, "fx")
            else:
                st.info("Enter a formula and a name.")
        elif tool == "New column: date part":
            c1, c2 = st.columns(2)
            col = c1.selectbox("Date column", cols, key="tr_dp_col")
            part = c2.selectbox("Extract", T.DATE_PARTS, key="tr_dp_part")
            new = st.text_input("New column name", f"{col}_{part}", key=f"tr_dp_new_{col}_{part}")
            dayfirst = st.checkbox("Read ambiguous dates as day/month", key="tr_dp_df")
            tr_apply("derive_date_part", {"column": col, "part": part, "new_column": new, "dayfirst": dayfirst}, "dp")
        elif tool == "New column: join text":
            sel = st.multiselect("Columns to join (in order)", cols, key="tr_cc_cols")
            c1, c2 = st.columns(2)
            sep = c1.text_input("Separator", " ", key="tr_cc_sep")
            new = c2.text_input("New column name", key="tr_cc_new")
            if len(sel) > 1 and new:
                tr_apply("derive_concat", {"columns": sel, "separator": sep, "new_column": new}, "cc")
            else:
                st.info("Pick two or more columns and a name.")
        elif tool == "New column: bins":
            col = st.selectbox("Numeric column", num_cols or cols, key="tr_bn_col")
            mode = st.radio("Bins", ["Custom edges", "Equal-size groups"], horizontal=True, key="tr_bn_mode")
            new = st.text_input("New column name", f"{col}_band", key=f"tr_bn_new_{col}")
            if mode == "Custom edges":
                edges_txt = st.text_input("Edges, comma-separated (use -inf / inf for open ends)", "0, 18, 35, 60, inf", key="tr_bn_e")
                labels_txt = st.text_input("Labels (optional, one per bin)", key="tr_bn_l", placeholder="Child, Young, Adult, Senior")
                try:
                    edges = [float(x) for x in edges_txt.split(",") if x.strip()]
                    labels = [x.strip() for x in labels_txt.split(",") if x.strip()] or None
                    tr_apply("derive_bin", {"column": col, "edges": edges, "labels": labels, "new_column": new}, "bn")
                except ValueError:
                    st.warning("Edges must be numbers.")
            else:
                q = int(st.number_input("Number of groups", 2, 10, 4, key="tr_bn_q"))
                tr_apply("derive_bin", {"column": col, "quantiles": q, "new_column": new}, "bnq")
        elif tool == "New column: IF condition":
            c1, c2, c3 = st.columns([3, 2, 3])
            col = c1.selectbox("If column", cols, key="tr_if_col")
            op = c2.selectbox("is", T.CONDITIONS, key="tr_if_op")
            val = c3.text_input("value", key="tr_if_val", disabled=op in ("isna", "notna"), placeholder="comma-separated for 'in'")
            c4, c5, c6 = st.columns(3)
            then, other = c4.text_input("then", key="tr_if_then"), c5.text_input("otherwise", key="tr_if_else")
            new = c6.text_input("New column name", key="tr_if_new")
            if new:
                tr_apply("derive_conditional", {"column": col, "op": op, "value": val, "then": then, "otherwise": other, "new_column": new}, "if")
            else:
                st.info("Enter a name for the new column.")
        else:
            sel = st.multiselect("Columns to drop", cols, key="tr_dc")
            if sel:
                tr_apply("drop_columns", {"columns": sel}, "dc")
            else:
                st.info("Choose columns to drop.")

    elif group == "Rows":
        st.markdown("**Filter rows** (text comparisons ignore case and extra spaces, like Excel)")
        c1, c2, c3 = st.columns([3, 2, 3])
        col = c1.selectbox("Column", cols, key="tr_fr_col")
        op = c2.selectbox("is", T.CONDITIONS, key="tr_fr_op")
        val = c3.text_input("value", key="tr_fr_val", disabled=op in ("isna", "notna"))
        keep = st.radio("Action", ["Keep matching rows", "Remove matching rows"], horizontal=True, key="tr_fr_keep") == "Keep matching rows"
        if op in ("isna", "notna") or val != "":
            tr_apply("filter_rows", {"column": col, "op": op, "value": val, "keep": keep}, "fr")
        else:
            st.info("Enter a value to compare with.")

    elif group == "Combine tables":
        if not ss.tables:
            st.info("Add another table first: **Add table** in the sidebar (CSV or Excel).")
        else:
            c1, c2 = st.columns([2, 3])
            name = c1.selectbox("Other table", list(ss.tables), key="tr_ct_tbl")
            other = ss.tables[name]
            kind = c2.radio("What do you want to do?", ["Join (add columns by matching a key)", "Append (stack rows)"], key="tr_cmb")
            if kind.startswith("Append"):
                only_mine = [c for c in cols if c not in other.columns]
                only_other = [c for c in other.columns if c not in cols]
                st.caption(f"Columns only in your data: {only_mine or 'none'} · only in '{name}': {only_other or 'none'} (filled with empty values)")
                tr_apply("append", {"table": name, "add_source": st.checkbox("Add a 'source_table' column", key="tr_ap_src")}, "ap")
            else:
                sugg = T.suggest_join_keys(df, other)
                opts = [f"{s['left']} ↔ {s['right']}  ·  {s['overlap']:.0%} of values overlap" for s in sugg] + ["Choose keys manually"]
                pick = st.radio("Join keys (suggested from your data)", opts, key=f"tr_jk_{name}")
                if pick == opts[-1]:
                    k1, k2 = st.columns(2)
                    lo = k1.multiselect("Key column(s) in your data", cols, key=f"tr_jl_{name}")
                    ro = k2.multiselect(f"Key column(s) in '{name}'", list(other.columns), key=f"tr_jr_{name}")
                else:
                    sg = sugg[opts.index(pick)]
                    lo, ro = [sg["left"]], [sg["right"]]
                how = st.selectbox("Keep", list(T.JOIN_HOWS), format_func=T.JOIN_HOWS.get, key="tr_jh")
                if lo and ro and len(lo) == len(ro):
                    rp = T.join_report(df, other, how, lo, ro)
                    m = st.columns(4)
                    m[0].metric("Your rows matched", f"{rp['match_rate']:.0%}")
                    m[1].metric("Your rows unmatched", f"{rp['unmatched_left']:,}")
                    m[2].metric(f"'{name}' rows unmatched", f"{rp['unmatched_right']:,}")
                    m[3].metric("Result rows", f"{rp['result_rows']:,}")
                    if rp["normalized_match_rate"] is not None and rp["normalized_match_rate"] > rp["match_rate"] + 0.001:
                        st.warning(f"{rp['normalized_match_rate']:.0%} would match if capitalisation and extra spaces were ignored. "
                                   "Fix those keys first (Issues tab → Extra spaces / Inconsistent text).")
                    if rp["dup_right_rows"] and how in ("left", "inner"):
                        st.warning(f"{rp['dup_right_rows']:,} rows in '{name}' share a key, so matching rows will be duplicated "
                                   f"(result has {rp['result_rows'] - len(df):+,} rows vs yours).")
                    if rp["left_null_keys"] or rp["right_null_keys"]:
                        st.info(f"Empty keys never match each other ({rp['left_null_keys']} in your data, {rp['right_null_keys']} in '{name}').")
                    st.plotly_chart(V.join_bar(rp), width="stretch", key=f"joinbar_{name}_{ss.version}")
                    tr_apply("join", {"table": name, "how": how, "left_on": lo, "right_on": ro}, "jn")
                else:
                    st.info("Choose the same number of key columns on both sides.")

    elif group == "Smart clean":
        tool = st.selectbox("Tool", ["Near-duplicate values", "Near-duplicate rows", "Privacy & validation", "Rules & data contract"], key="tr_tool_s")

        if tool == "Near-duplicate values":
            c1, c2 = st.columns([3, 2])
            col = c1.selectbox("Column", text_cols or cols, key="fz_col")
            thr = c2.slider("Similarity threshold", 0.70, 0.99, 0.88, 0.01, key="fz_thr")
            st.caption("Finds spellings that differ by typos or punctuation (Jon / John Smith). Different words for the same thing "
                       "(Bangalore / Bengaluru) are not similar as text: map those by hand in the Issues tab.")
            if st.button("Find similar values", key="fz_find"):
                try:
                    ss.fuzzy = dict(key=(ss.version, col, thr), clusters=F.cluster_report(df[col], thr))
                except ValueError as e:
                    ss.fuzzy = None
                    st.warning(str(e))
            res = ss.fuzzy if ss.fuzzy and ss.fuzzy["key"] == (ss.version, col, thr) else None
            if res is None:
                st.info("Press the button to search this column.")
            elif not res["clusters"]:
                st.success("No similar spellings found at this threshold.")
            else:
                rows = [{"Current value": m["value"], "Rows": m["count"], "Similarity": m["similarity"], "Replace with": cl["canonical"]}
                        for cl in res["clusters"] for m in cl["members"]]
                st.write(f"**{len(res['clusters'])} group(s) of similar values.** Edit *Replace with* if the suggested spelling is wrong.")
                ed = st.data_editor(pd.DataFrame(rows), key=f"fz_ed_{ss.version}_{col}_{thr}", hide_index=True, width="stretch",
                                    disabled=["Current value", "Rows", "Similarity"])
                mapping = {a: b for a, b in zip(ed["Current value"], ed["Replace with"]) if b and a != b}
                if mapping:
                    n_rows = int(ed.loc[ed["Current value"].isin(list(mapping)), "Rows"].sum())
                    st.markdown(f"**Preview:** {len(mapping)} spellings ({n_rows:,} rows) will change.")
                    if st.button("Apply", type="primary", width="stretch", key="fz_apply"):
                        label = f"Merge {len(mapping)} similar spellings in '{col}'"
                        after = E.apply_op(df, "inconsistent_text", col, "map_values", mapping)
                        push(df, label, E.op_record("inconsistent_text", col, "map_values", mapping, label))
                        set_df(after)
                        st.rerun()
                else:
                    st.info("Every value maps to itself. Change *Replace with* to merge spellings.")

        elif tool == "Near-duplicate rows":
            keys = st.multiselect("Rows are the same record when these columns match", cols, key="fr_keys", placeholder="e.g. Name, City")
            c1, c2 = st.columns(2)
            thr = c1.slider("Similarity threshold", 0.70, 0.99, 0.90, 0.01, key="fr_thr")
            keep = c2.radio("Which row to keep", ["first", "most_complete"], horizontal=True, key="fr_keep",
                            format_func={"first": "The first one", "most_complete": "The most complete one"}.get)
            if not keys:
                st.info("Choose the columns that identify a record, for example Name and City.")
            elif st.toggle("Run preview (can take a few seconds on big files)", key="fr_run"):
                try:
                    keep_mask = F.fuzzy_dedupe_mask(df, keys, thr, keep)
                except ValueError as e:
                    st.warning(str(e))
                else:
                    removed = df[~keep_mask]
                    m = st.columns(3)
                    m[0].metric("Rows", f"{len(df):,} → {int(keep_mask.sum()):,}")
                    m[1].metric("Near-duplicates found", f"{len(removed):,}")
                    m[2].metric("Share of data", f"{len(removed) / max(len(df), 1):.1%}")
                    if len(removed):
                        st.caption("Rows that would be removed:")
                        st.dataframe(removed.head(20), width="stretch")
                        params = {"columns": keys, "threshold": float(thr), "keep": keep}
                        if st.button("Apply", type="primary", width="stretch", key="fr_apply"):
                            label = T.describe("fuzzy_dedupe", params)
                            after = E.apply_op(df, "transform", None, "fuzzy_dedupe", params)
                            push(df, label, E.op_record("transform", None, "fuzzy_dedupe", params, label))
                            set_df(after)
                            st.rerun()
                    else:
                        st.success("No near-duplicate rows at this threshold.")

        elif tool == "Privacy & validation":
            if ss.sem_ver != ss.version:
                ss.sem, ss.sem_ver = SM.detect_types(df), ss.version
            det = ss.sem
            if det:
                st.dataframe(pd.DataFrame([{"Column": d["column"], "Looks like": d["label"], "Personal data": "yes" if d["pii"] else "no",
                                            "Valid": f"{d['valid_rate']:.0%}", "Invalid values": d["invalid_count"]} for d in det]),
                             hide_index=True, width="stretch")
            else:
                st.success("No emails, phone numbers, PAN, Aadhaar, card numbers or similar detected.")
            by_name = SM.personal_by_name(df, exclude=[d["column"] for d in det])
            if by_name:
                st.warning(f"Columns that look personal from their name: {', '.join(map(str, by_name))}. "
                           "Consider masking or dropping them before sharing the file.")
            st.divider()
            first = det[0]["column"] if det else (by_name[0] if by_name else cols[0])
            col = st.selectbox("Column to work on", cols, index=cols.index(first), key="sm_col")
            guess = next((d["kind"] for d in det if d["column"] == col), "email")
            action = st.radio("Action", ["Flag invalid values", "Mask / anonymise"], horizontal=True, key="sm_act")
            if action == "Flag invalid values":
                kinds = list(SM.KINDS)
                kind = st.selectbox("Validate as", kinds, index=kinds.index(guess), format_func=lambda k: SM.KINDS[k][0], key=f"sm_kind_{col}")
                new = st.text_input("New column name", f"{col}_valid", key=f"sm_new_{col}")
                tr_apply("validate_flag", {"column": col, "kind": kind, "new_column": new}, "vf")
            else:
                method = st.radio("Method", ["partial", "hash", "redact"], horizontal=True, key="sm_method", format_func={
                    "partial": "Keep last characters (******3210)", "hash": "One-way hash (stable, still joinable)", "redact": "Replace with [REDACTED]"}.get)
                keep_n = int(st.number_input("Characters to keep", 0, 8, 4, key="sm_keep")) if method == "partial" else 4
                salt = st.text_input("Salt (optional)", key="sm_salt", help="Makes hashes unguessable. It is saved in your recipe and exported script.") if method == "hash" else ""
                tr_apply("mask", {"column": col, "method": method, "keep": keep_n, "salt": salt}, "mk")

        else:  # Rules & data contract
            st.caption("Rules check values and relationships between columns (for example start date before end date). "
                       "Save them as a contract and re-run the same checks on every new file.")
            st.info("Suggested rules describe the data **as it is now**, including its mistakes (a messy Gender column becomes "
                    "\"8 allowed values\"). For a contract of how data *should* look, clean first, then suggest. Review and edit before saving.")
            b1, b2 = st.columns(2)
            if b1.button("Suggest rules from this data", width="stretch", key="ru_suggest"):
                have = {r["name"] for r in ss.rules}
                new_rules = [r for r in C.suggest_rules(df) if r["name"] not in have]
                ss.rules = ss.rules + new_rules
                st.toast(f"Added {len(new_rules)} suggested rule(s). Review them: ranges come from what was observed.")
            with b2:
                up_c = st.file_uploader("Load a contract (.json)", type=["json"], key="ct_up", label_visibility="collapsed")
                if up_c is not None and st.button("Load contract", width="stretch", key="ct_load"):
                    try:
                        ss.rules = C.contract_from_json(up_c.getvalue().decode("utf-8"))
                        st.rerun()
                    except Exception as e:
                        st.error(f"Invalid contract: {e}")
            with st.expander("Add a rule", expanded=not ss.rules):
                rtype = st.selectbox("Rule type", list(C.RULE_LABELS), format_func=C.RULE_LABELS.get, key="ru_type")
                r, auto = {"type": rtype}, ""
                if rtype == "not_null":
                    r["column"] = st.selectbox("Column", cols, key="ru_c1"); auto = f"{r['column']} is required"
                elif rtype == "unique":
                    r["columns"] = st.multiselect("Column(s) that must be unique together", cols, key="ru_cs"); auto = f"{', '.join(map(str, r['columns']))} is unique"
                elif rtype == "range":
                    r["column"] = st.selectbox("Column", num_cols or cols, key="ru_c2")
                    a, b = st.columns(2)
                    lo, hi = a.text_input("Minimum", key="ru_min"), b.text_input("Maximum", key="ru_max")
                    try:
                        r["min"], r["max"] = (float(lo) if lo.strip() else None), (float(hi) if hi.strip() else None)
                    except ValueError:
                        st.warning("Minimum and maximum must be numbers.")
                    auto = f"{r['column']} between {lo or '…'} and {hi or '…'}"
                elif rtype == "allowed":
                    r["column"] = st.selectbox("Column", cols, key="ru_c3")
                    r["values"] = [v.strip() for v in st.text_input("Allowed values, comma-separated", key="ru_vals").split(",") if v.strip()]
                    auto = f"{r['column']} is one of {len(r['values'])} allowed values"
                elif rtype == "regex":
                    r["column"] = st.selectbox("Column", cols, key="ru_c4"); r["pattern"] = st.text_input("Pattern (must match the whole value)", key="ru_pat")
                    auto = f"{r['column']} matches pattern"
                elif rtype == "expression":
                    r["expr"] = st.text_input("Formula that must be true", key="ru_expr", placeholder="Salary > 0 & Age >= 18"); auto = f"Formula: {r['expr']}"
                elif rtype == "date_order":
                    a, b, c = st.columns(3)
                    r["first"], r["second"] = a.selectbox("Earlier date", cols, key="ru_d1"), b.selectbox("Later date", cols, index=min(1, len(cols) - 1), key="ru_d2")
                    r["dayfirst"] = c.checkbox("Day first", key="ru_dd"); auto = f"{r['first']} is not after {r['second']}"
                elif rtype == "required_if":
                    a, b, c, d = st.columns(4)
                    r["column"], r["if_column"] = a.selectbox("This column is required", cols, key="ru_r1"), b.selectbox("when column", cols, key="ru_r2")
                    r["op"], r["value"] = c.selectbox("is", T.CONDITIONS, key="ru_r3"), d.text_input("value", key="ru_r4")
                    auto = f"{r['column']} required when {r['if_column']} {r['op']} {r['value']}"
                else:
                    a, b = st.columns(2)
                    r["column"] = a.selectbox("Column", cols, key="ru_s1")
                    r["kind"] = b.selectbox("Must be a valid", list(SM.KINDS), format_func=lambda k: SM.KINDS[k][0], key="ru_s2")
                    auto = f"{r['column']} is a valid {SM.KINDS[r['kind']][0].lower()}"
                name = st.text_input("Rule name", auto, key=f"ru_name_{rtype}_{abs(hash(auto))}")
                if st.button("Add rule", type="primary", key="ru_add"):
                    try:
                        ss.rules = ss.rules + [C.validate_rule({**r, "name": name})]
                        st.rerun()
                    except Exception as e:
                        st.error(str(e))
            if ss.rules:
                rep = C.check_contract(df, ss.rules)
                shown = rep.assign(status=rep["status"].map({"pass": "Pass", "fail": "Fail", "error": "Error"}))
                st.dataframe(shown, hide_index=True, width="stretch",
                             column_config={"pct": st.column_config.ProgressColumn("% rows", min_value=0, max_value=100, format="%.1f%%")})
                m = st.columns(3)
                m[0].metric("Rules passing", f"{int((rep['status'] == 'pass').sum())} / {len(rep)}")
                m[1].metric("Failing", int((rep["status"] == "fail").sum()))
                m[2].metric("Rules that can't run", int((rep["status"] == "error").sum()))
                dl1, dl2 = st.columns(2)
                dl1.download_button("Download contract (.json)", C.contract_to_json(ss.rules), "data_contract.json", "application/json", width="stretch")
                gone = dl2.multiselect("Remove rules", [r["name"] for r in ss.rules], key="ru_rm", label_visibility="collapsed", placeholder="Remove rules…")
                if gone and st.button("Remove selected", key="ru_rm_btn"):
                    ss.rules = [r for r in ss.rules if r["name"] not in gone]
                    st.rerun()
                mode = st.radio("When rows break a rule", ["flag", "drop"], horizontal=True, key="ru_mode",
                                format_func={"flag": "Flag them (adds a 'dq_issues' column)", "drop": "Remove them"}.get)
                tr_apply("apply_contract", {"rules": [dict(r) for r in ss.rules], "mode": mode, "new_column": "dq_issues"}, "ct")
            else:
                st.info("No rules yet. Add one above, load a contract, or let DataPilot suggest rules from this data.")

    else:  # Reshape
        st.caption("These replace your working dataset with a new table. You can always undo.")
        tool = st.selectbox("Tool", ["Group by (summary table)", "Pivot", "Unpivot (wide to long)"], key="tr_tool_r")
        if tool.startswith("Group"):
            by = st.multiselect("Group by", cols, key="tr_gb_by")
            c1, c2 = st.columns(2)
            vals = c1.multiselect("Summarise columns", [c for c in cols if c not in by], default=[c for c in num_cols[:1] if c not in by], key="tr_gb_vals")
            funcs = c2.multiselect("Using", T.AGG_FUNCS, default=["sum"], key="tr_gb_f")
            cnt = st.checkbox("Add a row count", True, key="tr_gb_cnt")
            if by:
                tr_apply("group_by", {"by": by, "aggs": {c: funcs for c in vals} if funcs else {}, "count_rows": cnt}, "gb")
            else:
                st.info("Pick at least one column to group by.")
        elif tool == "Pivot":
            idx = st.multiselect("Rows", cols, key="tr_pv_i")
            c1, c2, c3 = st.columns(3)
            pc = c1.selectbox("Columns", [c for c in cols if c not in idx], key="tr_pv_c")
            pv = c2.selectbox("Values", num_cols or cols, key="tr_pv_v")
            agg = c3.selectbox("Aggregate", T.AGG_FUNCS, key="tr_pv_a")
            if idx:
                tr_apply("pivot", {"index": idx, "columns": pc, "values": pv, "agg": agg}, "pv")
            else:
                st.info("Pick the row columns.")
        else:
            ids = st.multiselect("Columns to keep as is (IDs)", cols, key="tr_uv_i")
            vals = st.multiselect("Columns to unpivot", [c for c in cols if c not in ids], default=[c for c in cols if c not in ids], key=f"tr_uv_v_{'|'.join(map(str, ids))}")
            c1, c2 = st.columns(2)
            vn, vl = c1.text_input("Name column", "variable", key="tr_uv_n"), c2.text_input("Value column", "value", key="tr_uv_l")
            if ids and vals:
                tr_apply("unpivot", {"id_vars": ids, "value_vars": vals, "var_name": vn, "value_name": vl}, "uv")
            else:
                st.info("Pick ID columns and columns to unpivot.")

# ---------- Ask DataPilot (natural language) ----------
with tab_ai:
    if llm is None:
        st.info("Add your Anthropic API key under **AI settings** in the sidebar to use natural-language commands.")
    examples = []
    miss = [i["column"] for i in ss.issues if i["kind"] == "missing"]
    if miss:
        examples.append(f"Fill missing {miss[0]} with the most common value")
    txt = [c for c in df.columns if pd.api.types.is_string_dtype(df[c])]
    if txt:
        examples.append(f"Convert {txt[0]} to Title Case")
    if nums := list(df.select_dtypes(include="number").columns):
        examples.append(f"Cap {nums[-1]} outliers using the robust method")
    examples.append("Remove duplicate rows, keep the first")

    def _use_example():
        if ss.get("nl_ex"):
            ss["nl_cmd"] = ss["nl_ex"]
    st.pills("Try an example", examples, key="nl_ex", on_change=_use_example)
    cmd = st.text_input("Tell DataPilot what to do", key="nl_cmd", placeholder="e.g. map M to Male and F to Female in Gender")
    if st.button("Plan it", type="primary", disabled=llm is None or not cmd):
        try:
            raw = N.plan_from_text(df, cmd, llm, ss.tables)
            steps, errors = N.validate_plan(df, raw, ss.tables)
            ss.plan = dict(version=ss.version, steps=steps, errors=errors, message=raw.get("message"))
        except Exception as e:
            ss.plan = None
            st.error(f"Could not build a plan: {e}")
    plan = ss.plan if ss.plan and ss.plan["version"] == ss.version else None
    if plan:
        if plan["message"]:
            st.info(plan["message"])
        for err in plan["errors"]:
            st.warning(f"Rejected: {err}")
        results = N.run_plan(df, plan["steps"], ss.tables)
        for n, r in enumerate(results, 1):
            with st.container(border=True):
                st.markdown(f"**Step {n} · {r['step']['summary']}**")
                if "error" in r:
                    st.error(r["error"])
                else:
                    st.caption(r["msg"])
                    if not r["diff"].empty:
                        st.dataframe(r["diff"].head(10), width="stretch")
        ok = bool(results) and all("error" not in r for r in results)
        if st.button("Apply all steps", type="primary", disabled=not ok):
            for r in results:
                s = r["step"]
                push(r["before"], f"AI: {s['summary']}", E.op_record(s["kind"], s["column"], s["action"], s["value"], s["summary"]))
            set_df(results[-1]["after"])
            ss.plan = None
            st.rerun()

# ---------- Compare ----------
with tab_cmp:
    if not ss.history:
        st.info("Apply some fixes to see before/after comparisons.")
    with st.container(border=True):
        st.plotly_chart(V.score_breakdown(ss.orig_bd, ss.bd), width="stretch")
    with st.container(border=True):
        fig = V.before_after_missing(ss.original, df)
        if fig:
            st.plotly_chart(fig, width="stretch")
        else:
            st.success("No missing values before or after.")
    common = [c for c in ss.original.select_dtypes(include="number").columns if c in df.columns and pd.api.types.is_numeric_dtype(df[c])]
    if common:
        with st.container(border=True):
            col = st.selectbox("Compare distribution of", common, key="cmp_col")
            fig = V.overlay_hist(ss.original, df, col)
            if fig:
                st.plotly_chart(fig, width="stretch")

# ---------- History ----------
with tab_hist:
    if not ss.history:
        st.info("No operations yet. Fixes you apply will be listed here and can be undone from the sidebar.")
    for i, (_, label, _) in enumerate(ss.history, 1):
        st.markdown(f"**{i}.** {label}")

# ---------- Export ----------
with tab_export:
    st.markdown(f"**{len(ss.original):,} → {len(df):,} rows** · quality **{ss.orig_bd['score']} → {ss.bd['score']}**"
                + (" (working sample)" if ss.big and ss.big["sample"] < ss.big["rows"] else ""))

    if ss.big and ss.big["sample"] < ss.big["rows"]:
        with st.container(border=True):
            st.markdown("#### Run your steps on the full file")
            st.caption(f"Applies your {len(ss.history)} recorded step(s) to all {ss.big['rows']:,} rows of the original file. Statistics such as medians "
                       "and outlier limits are recomputed on the full data, while mappings and rules you built on the sample are applied as written.")
            if not ss.big["fits"]:
                st.warning(f"This may need about {ss.big['est_full_mb']:,} MB of memory (this computer has about {ss.big['memory_mb']:,} MB).")
            default_out = str(Path(ss.big["path"]).with_name(Path(ss.big["path"]).stem + "_cleaned.csv"))
            out_path = st.text_input("Save the result as (.csv or .parquet)", default_out, key=f"big_out_{ss.big['path']}",
                                     help="Parquet is smaller and faster to reload.")
            if not ss.history:
                st.info("Apply at least one fix first.")
            if st.button("Run on full file", type="primary", disabled=not ss.history or not out_path.strip(), key="big_run"):
                try:
                    with st.spinner(f"Cleaning {ss.big['rows']:,} rows…"):
                        ss.big_result = B.run_on_file(ss.big["path"], [h[2] for h in ss.history], out_path, tables=ss.tables,
                                                      rules=[dict(r) for r in ss.rules] or None)
                except Exception as e:
                    ss.big_result = None
                    st.error(f"Run failed: {e}")
            res = ss.big_result
            if res:
                m = st.columns(5)
                m[0].metric("Rows in", f"{res['rows_in']:,}")
                m[1].metric("Rows out", f"{res['rows_out']:,}")
                m[2].metric("Steps applied", f"{res['applied']}" + (f" ({res['skipped']} skipped)" if res["skipped"] else ""))
                m[3].metric("Time", f"{res['seconds']} s")
                m[4].metric("File size", f"{res['out_mb']} MB")
                st.success(f"Saved to {res['out_path']}")
                for err in res["errors"]:
                    st.warning(err)
                if res["report"] is not None:
                    st.markdown("**Data contract on the full result**")
                    st.dataframe(res["report"], hide_index=True, width="stretch")

    hl = st.toggle("Highlight empty cells (yellow) and possible outliers (orange) in Excel", value=True)
    if st.toggle("Generate export files", help="Builds the files on demand so the app stays fast."):
        labels_log = [h[1] for h in ss.history]
        ops_log = [h[2] for h in ss.history]
        gate = (lambda: CG.to_validation_script([dict(r) for r in ss.rules], ss.name)) if ss.rules else None
        items = [
            ("", "CSV", "Cleaned data, plain text.", lambda: E.to_csv_bytes(df), "cleaned.csv", "text/csv"),
            ("", "Excel", "Formatted, filters, frozen header.", lambda: E.to_excel_bytes(df, highlight=hl), "cleaned.xlsx",
             "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"),
            ("", "Parquet", "Compact, typed, fast to reload.", lambda: B.to_parquet_bytes(df), "cleaned.parquet", "application/octet-stream"),
            ("", "HTML report", "Before/after charts and steps.", lambda: R.build_html_report(ss.original, df, labels_log, ss.orig_bd, ss.bd),
             "cleaning_report.html", "text/html"),
            ("", "Text report", "Plain summary of operations.", lambda: E.build_report(ss.original, df, labels_log), "cleaning_report.txt", "text/plain"),
            ("", "Recipe", "Replay these steps on a similar file.", lambda: E.recipe_to_json(ops_log), "cleaning_recipe.json", "application/json"),
            ("", "Pipeline script", "Run on any file: script.py in.csv -o out.csv", lambda: CG.to_python(ops_log, ss.name, cli=True),
             "datapilot_cleaning.py", "text/x-python"),
            ("", "Quality gate", "Checks a file against your rules; exits 1 on failure." if gate else "Add rules in Transform → Smart clean first.", gate,
             "datapilot_validate.py", "text/x-python"),
        ]
        for start in range(0, len(items), 4):
            for col, (ic, name, desc, make, fname, mime) in zip(st.columns(4), items[start:start + 4]):
                with col, st.container(border=True, height=175):
                    st.markdown(f"**{name}**")
                    st.caption(desc)
                    if make is not None:
                        st.download_button("Download", make(), fname, mime, key=f"dl_{name}", width="stretch")
