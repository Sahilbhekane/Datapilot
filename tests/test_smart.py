import numpy as np
import pandas as pd
import pytest
import contracts as C
import fuzzy as F
import semantic as S
import transforms as T


def verhoeff_make(payload: str) -> str:
    inv = [0, 4, 3, 2, 1, 5, 6, 7, 8, 9]
    c = 0
    for i, ch in enumerate(reversed(payload)):
        c = S._VERHOEFF_D[c][S._VERHOEFF_P[(i + 1) % 8][int(ch)]]
    return payload + str(inv[c])


# ---------- fuzzy ----------
def test_fuzzy_clusters_group_typos_and_pick_most_common_canonical():
    vals = ["Jon Smith"] * 3 + ["John Smith"] * 5 + ["Jhon Smith"] + ["Priya Nair"] * 2 + ["priya nair."] + ["Arjun Rao", None, "  "]
    cl = F.fuzzy_clusters(vals, 0.88)
    assert [[v for v, _ in c] for c in cl] == [["John Smith", "Jon Smith", "Jhon Smith"], ["Priya Nair", "priya nair."]]
    assert F.fuzzy_clusters(["Delhi", "Mumbai", "Chennai"], 0.88) == []


def test_fuzzy_threshold_and_limits():
    assert F.fuzzy_clusters(["Bangalore", "Banglore"], 0.99) == []
    assert len(F.fuzzy_clusters(["Bangalore", "Banglore"], 0.85)) == 1
    assert F.fuzzy_clusters(["Bangalore", "Bengaluru"], 0.85) == []  # different transliterations: needs the manual mapping table
    with pytest.raises(ValueError, match="too many"):
        F.fuzzy_clusters([f"v{i}" for i in range(50)], 0.9, max_unique=10)


def test_fuzzy_dedupe_first_vs_most_complete():
    df = pd.DataFrame({"name": ["Jon Smith", "John Smith", "Asha Rao", "Jon Smith"], "city": ["Pune", "Pune", None, "Pune"],
                       "phone": [None, "9876543210", "1111111111", None]})
    first = df[F.fuzzy_dedupe_mask(df, ["name", "city"], 0.85, "first")]
    best = df[F.fuzzy_dedupe_mask(df, ["name", "city"], 0.85, "most_complete")]
    assert first.index.tolist() == [0, 2] and best.index.tolist() == [1, 2]
    empty = pd.DataFrame({"a": [None, None], "b": [None, None]})
    assert F.fuzzy_dedupe_mask(empty, ["a", "b"], 0.9).all()  # empty keys are never merged together


def test_cluster_report_and_transform_op():
    s = pd.Series(["Pune ", "Pune", "Puna", "Goa"])
    rep = F.cluster_report(s, 0.7)
    assert rep[0]["canonical"] == "Pune" and {m["value"] for m in rep[0]["members"]} == {"Pune", "Puna"}
    df = pd.DataFrame({"n": ["Jon Smith", "John Smith"], "x": [1, 2]})
    out = T.apply_transform(df, "fuzzy_dedupe", {"columns": ["n"], "threshold": 0.85, "keep": "first"})
    assert len(out) == 1


# ---------- semantic ----------
def test_validators():
    v = lambda vals, k: S.validate_series(pd.Series(vals), k).tolist()  # noqa: E731
    assert v(["a.b@site.co.in", "bad@", "x y@z.com", None], "email") == [True, False, False, True]
    assert v(["+91 98765 43210", "09876543210", "9876543210", 9876543210.0, "12345", "5876543210", "98765abc10"], "phone_in") == [True, True, True, True, False, False, False]
    assert v(["ABCDE1234F", "abcde1234f", "ABCDE12345"], "pan") == [True, True, False]
    assert v(["4111 1111 1111 1111", "4111111111111112"], "card") == [True, False]
    assert v(["560001", "060001", "56000"], "pin_in") == [True, False, False]
    assert v(["27AAPFU0939F1ZV", "27AAPFU0939F1XV"], "gstin") == [True, False]
    assert v(["192.168.1.1", "256.1.1.1"], "ipv4") == [True, False]
    good = verhoeff_make("23412341234")
    bad = good[:-1] + str((int(good[-1]) + 1) % 10)
    assert v([good, bad, "123412341234"], "aadhaar") == [True, False, False]
    assert v([good[:4] + " " + good[4:8] + " " + good[8:]], "aadhaar") == [True]


def test_mask_methods_keep_missing_and_never_leak_short_values():
    s = pd.Series(["9876543210", "asha@site.com", None, "12"])
    assert S.mask_series(s, "partial", 4).tolist()[:2] == ["******3210", "a***@site.com"]
    assert S.mask_series(s, "partial", 4).tolist()[3] == "**" and pd.isna(S.mask_series(s, "partial", 4).iloc[2])
    h1, h2 = S.mask_series(s, "hash", salt="x"), S.mask_series(s, "hash", salt="x")
    assert h1.tolist() == h2.tolist() and "9876543210" not in h1.iloc[0] and len(h1.iloc[0]) == 12
    assert S.mask_series(s, "hash", salt="y").iloc[0] != h1.iloc[0]
    assert S.mask_series(s, "redact").tolist()[0] == "[REDACTED]"


def test_detect_types_uses_validity_and_hints_to_avoid_false_positives():
    n = 30
    df = pd.DataFrame({
        "contact_email": [f"u{i}@x.com" for i in range(n)],
        "mobile": [f"98765{i:05d}" for i in range(n)],
        "order_no": [100000 + i for i in range(n)],      # 6 digits but not a PIN: no hint, not valid-looking
        "pan_no": ["ABCDE1234F"] * n,
        "notes": ["hello world"] * n,
    })
    found = {d["column"]: d["kind"] for d in S.detect_types(df)}
    assert found == {"contact_email": "email", "mobile": "phone_in", "pan_no": "pan"}  # 6-digit order_no is not a PIN
    assert {d["column"]: d["kind"] for d in S.detect_types(df.rename(columns={"order_no": "pincode"}))}["pincode"] == "pin_in"
    assert S.personal_by_name(pd.DataFrame({"First_Name": [1], "address": [1], "dob": [1], "qty": [1]})) == ["First_Name", "address", "dob"]


def test_validate_flag_and_mask_transforms():
    df = pd.DataFrame({"e": ["a@b.com", "oops", None]})
    out = T.apply_transform(df, "validate_flag", {"column": "e", "kind": "email", "new_column": "e_ok"})
    assert out["e_ok"].tolist() == [True, False, True]
    assert T.apply_transform(df, "mask", {"column": "e", "method": "redact"})["e"].tolist()[:2] == ["[REDACTED]"] * 2


# ---------- contracts ----------
def sample_df():
    return pd.DataFrame({
        "id": [1, 2, 3, 3, 5], "age": [25, 17, 130, 40, None], "status": ["open", "Closed", "weird", "open", "open"],
        "start": ["2024-01-01", "2024-03-01", "2024-02-01", None, "2024-01-01"],
        "end": ["2024-02-01", "2024-01-01", "2024-03-01", "2024-05-01", "2024-01-02"],
        "email": ["a@b.com", "bad", "c@d.org", "e@f.io", None],
        "closed_on": [None, "2024-04-01", None, None, None],
    })


def rule(**r):
    return C.validate_rule(r)


def test_each_rule_type_flags_the_right_rows():
    df = sample_df()
    ev = lambda r: (~C.evaluate_rule(df, r)).to_numpy().nonzero()[0].tolist()  # noqa: E731
    assert ev(rule(name="a", type="not_null", column="age")) == [4]
    assert ev(rule(name="b", type="unique", columns=["id"])) == [2, 3]
    assert ev(rule(name="c", type="range", column="age", min=18, max=100)) == [1, 2]
    assert ev(rule(name="d", type="allowed", column="status", values=["open", "closed"])) == [2]
    assert ev(rule(name="e", type="regex", column="email", pattern=r"[^@]+@[^@]+\.\w+")) == [1]
    assert ev(rule(name="f", type="expression", expr="age >= 18")) == [1, 4]  # an empty age makes the comparison False
    assert ev(rule(name="g", type="date_order", first="start", second="end")) == [1]
    assert ev(rule(name="h", type="required_if", column="closed_on", if_column="status", op="==", value="closed")) == []
    assert ev(rule(name="i", type="semantic", column="email", kind="email")) == [1]


def test_expression_rule_nan_comparison_is_a_failure_not_a_crash():
    df = pd.DataFrame({"age": [20.0, np.nan]})
    assert C.evaluate_rule(df, rule(name="x", type="expression", expr="age >= 18")).tolist() == [True, False]


def test_validate_rule_rejects_bad_rules():
    for bad in [dict(name="x", type="nope"), dict(name="", type="not_null", column="a"), dict(name="x", type="range", column="a"),
                dict(name="x", type="regex", column="a", pattern="(unclosed"), dict(name="x", type="expression", expr="__import__('os')"),
                dict(name="x", type="semantic", column="a", kind="zzz"), dict(name="x", type="allowed", column="a", values=[])]:
        with pytest.raises(ValueError):
            C.validate_rule(bad)


def test_check_contract_report_and_error_rows():
    rep = C.check_contract(sample_df(), [rule(name="age ok", type="range", column="age", min=18, max=100),
                                         rule(name="ghost", type="not_null", column="nope")])
    assert rep.loc[0, ["violations", "status"]].tolist() == [2, "fail"] and rep.loc[1, "status"] == "error"


def test_flag_and_drop_contract_transforms():
    df = sample_df()
    rules = [rule(name="adult", type="range", column="age", min=18, max=100), rule(name="unique id", type="unique", columns=["id"])]
    out = T.apply_transform(df, "apply_contract", {"rules": rules, "mode": "flag"})
    assert out["dq_issues"].tolist() == ["", "adult", "adult; unique id", "unique id", ""]
    assert T.apply_transform(df, "apply_contract", {"rules": rules, "mode": "drop"}).index.tolist() == [0, 4]
    with pytest.raises(ValueError, match="cannot run"):
        T.apply_transform(df, "apply_contract", {"rules": [rule(name="g", type="not_null", column="zzz")]})


def test_contract_json_roundtrip_and_suggested_rules_pass_on_their_own_data():
    rng = np.random.default_rng(0)
    n = 60
    df = pd.DataFrame({"id": range(n), "age": rng.integers(20, 60, n), "dept": rng.choice(["a", "b", "c"], n),
                       "start_date": pd.date_range("2024-01-01", periods=n).strftime("%Y-%m-%d"),
                       "end_date": pd.date_range("2024-03-01", periods=n).strftime("%Y-%m-%d"),
                       "email": [f"u{i}@x.com" for i in range(n)]})
    rules = C.suggest_rules(df)
    kinds = {r["type"] for r in rules}
    assert {"not_null", "unique", "range", "allowed", "date_order", "semantic"} <= kinds
    assert (C.check_contract(df, rules)["status"] == "pass").all()
    again = C.contract_from_json(C.contract_to_json(rules))
    assert again == rules
    bad = df.copy(); bad.loc[0, "age"] = 999; bad.loc[1, "dept"] = "zzz"
    rep = C.check_contract(bad, again)
    assert (rep["status"] == "fail").sum() >= 2  # new data drifting from the learned contract is caught
    with pytest.raises(ValueError):
        C.contract_from_json('{"hello": 1}')
