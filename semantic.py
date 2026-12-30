"""Semantic types (email, phone, PAN, Aadhaar, cards...), validation and masking of personal data.
Functions marked standalone are copied verbatim into exported scripts."""
import hashlib
import re

import numpy as np
import pandas as pd

KINDS = {  # kind: (label, is_personal_data)
    "email": ("Email address", True), "phone_in": ("Phone number (India)", True), "pan": ("PAN card number", True),
    "aadhaar": ("Aadhaar number", True), "card": ("Payment card number", True), "ipv4": ("IP address", True),
    "pin_in": ("PIN code (India)", False), "url": ("URL", False), "gstin": ("GSTIN", False),
}
AMBIGUOUS = {"phone_in", "aadhaar", "card", "pin_in"}  # all-digit types: need a column-name hint or mostly-valid values
NAME_HINTS = {
    "email": r"mail", "phone_in": r"phone|mobile|contact|cell|tel", "pan": r"(^|_|\s)pan($|_|\s)", "aadhaar": r"aadhaar|aadhar|uid",
    "card": r"card|cc_?num", "ipv4": r"(^|_|\s)ip($|_|\s)", "pin_in": r"pin|zip|postal", "url": r"url|link|website", "gstin": r"gst",
}
PERSONAL_NAME_HINT = re.compile(r"(^|_|\s)(name|first_?name|last_?name|surname|address|dob|birth\w*)($|_|\s)", re.I)

_VERHOEFF_D = [[0, 1, 2, 3, 4, 5, 6, 7, 8, 9], [1, 2, 3, 4, 0, 6, 7, 8, 9, 5], [2, 3, 4, 0, 1, 7, 8, 9, 5, 6],
               [3, 4, 0, 1, 2, 8, 9, 5, 6, 7], [4, 0, 1, 2, 3, 9, 5, 6, 7, 8], [5, 9, 8, 7, 6, 0, 4, 3, 2, 1],
               [6, 5, 9, 8, 7, 1, 0, 4, 3, 2], [7, 6, 5, 9, 8, 2, 1, 0, 4, 3], [8, 7, 6, 5, 9, 3, 2, 1, 0, 4],
               [9, 8, 7, 6, 5, 4, 3, 2, 1, 0]]
_VERHOEFF_P = [[0, 1, 2, 3, 4, 5, 6, 7, 8, 9], [1, 5, 7, 6, 2, 8, 3, 0, 9, 4], [5, 8, 0, 3, 7, 9, 6, 1, 4, 2],
               [8, 9, 1, 6, 0, 4, 3, 5, 2, 7], [9, 4, 5, 3, 1, 2, 6, 8, 7, 0], [4, 2, 8, 6, 5, 7, 3, 9, 0, 1],
               [2, 7, 9, 3, 8, 0, 6, 4, 1, 5], [7, 0, 4, 6, 9, 1, 3, 2, 5, 8]]


def luhn_valid(num):  # standalone
    total, alt = 0, False
    for ch in reversed(num):
        d = int(ch)
        if alt:
            d = d * 2 - 9 if d * 2 > 9 else d * 2
        total += d
        alt = not alt
    return total % 10 == 0


def verhoeff_valid(num):  # standalone (needs _VERHOEFF_D / _VERHOEFF_P)
    c = 0
    for i, ch in enumerate(reversed(num)):
        c = _VERHOEFF_D[c][_VERHOEFF_P[i % 8][int(ch)]]
    return c == 0


def validate_series(s, kind):  # standalone
    """True where a value is valid for the type (empty values count as valid; use a not-null rule for those)."""
    pats = {
        "email": r"[\w.+-]+@[\w-]+(\.[\w-]+)+", "pan": r"[A-Z]{5}\d{4}[A-Z]", "pin_in": r"[1-9]\d{5}", "url": r"https?://\S+",
        "ipv4": r"(?:(?:25[0-5]|2[0-4]\d|1?\d?\d)\.){3}(?:25[0-5]|2[0-4]\d|1?\d?\d)",
        "gstin": r"\d{2}[A-Z]{5}\d{4}[A-Z][1-9A-Z]Z[0-9A-Z]",
    }

    def ok(v):
        if v is None or v is pd.NA or (isinstance(v, float) and np.isnan(v)):
            return True
        t = str(int(v)) if isinstance(v, float) and v.is_integer() else str(v).strip()
        if kind in ("pan", "gstin"):
            t = t.upper()
        if kind in pats:
            return re.fullmatch(pats[kind], t) is not None
        if kind == "phone_in":
            if re.search(r"[A-Za-z]", t):
                return False
            d = re.sub(r"\D", "", t)
            if len(d) == 12 and d.startswith("91"):
                d = d[2:]
            elif len(d) == 11 and d.startswith("0"):
                d = d[1:]
            return len(d) == 10 and d[0] in "6789"
        d = re.sub(r"[\s-]", "", t)
        if kind == "aadhaar":
            return re.fullmatch(r"[2-9]\d{11}", d) is not None and verhoeff_valid(d)
        if kind == "card":
            return re.fullmatch(r"\d{13,19}", d) is not None and luhn_valid(d)
        raise ValueError(f"unknown type '{kind}'")

    return s.map(ok).astype(bool)


def mask_series(s, method="partial", keep=4, salt=""):  # standalone
    """Anonymise values. partial: ****3210 (emails: a***@domain), hash: stable 12-char SHA-256, redact: [REDACTED]."""
    def one(v):
        if v is None or v is pd.NA or (isinstance(v, float) and np.isnan(v)):
            return None
        t = str(int(v)) if isinstance(v, float) and v.is_integer() else str(v)
        if method == "hash":
            return hashlib.sha256((salt + t).encode("utf-8")).hexdigest()[:12]
        if method == "redact":
            return "[REDACTED]"
        if "@" in t:
            name, _, domain = t.partition("@")
            return name[:1] + "***@" + domain
        k = max(int(keep), 0)
        return "*" * len(t) if len(t) <= k else "*" * (len(t) - k) + (t[-k:] if k else "")

    return s.map(one).astype("string")


# ---------------- detection (app only) ----------------
def _text(v):
    return str(int(v)) if isinstance(v, float) and v.is_integer() else str(v).strip()


def _shape(kind, t):
    d = re.sub(r"\D", "", t)
    if kind == "email":
        return "@" in t
    if kind == "phone_in":
        return 10 <= len(d) <= 13 and not re.search(r"[A-Za-z]", t)
    if kind == "pan":
        return len(t) == 10 and t.isalnum() and t[:5].isalpha()
    if kind == "aadhaar":
        return len(d) == 12 and re.fullmatch(r"[\d\s-]+", t) is not None
    if kind == "card":
        return 13 <= len(d) <= 19 and re.fullmatch(r"[\d\s-]+", t) is not None
    if kind == "pin_in":
        return re.fullmatch(r"\d{6}", t) is not None
    if kind == "url":
        return re.match(r"https?://", t, re.I) is not None
    if kind == "ipv4":
        parts = t.split(".")
        return len(parts) == 4 and all(p.isdigit() for p in parts)
    return len(t) == 15 and t.isalnum()  # gstin


def detect_types(df: pd.DataFrame, sample: int = 2000, min_share: float = 0.6) -> list[dict]:
    """Find columns that look like emails, phones, PAN, Aadhaar... Returns one best guess per column."""
    out = []
    for c in df.columns:
        full = df[c].dropna()
        if full.empty or pd.api.types.is_bool_dtype(full) or pd.api.types.is_datetime64_any_dtype(full):
            continue
        txt = pd.Series([_text(v) for v in full.head(sample).tolist()])
        best = None
        for kind in KINDS:
            shape = float(np.mean([_shape(kind, t) for t in txt]))
            if shape < min_share:
                continue
            valid = float(validate_series(txt, kind).mean())
            hint = re.search(NAME_HINTS[kind], str(c), re.I) is not None
            if kind == "pin_in" and not hint:  # no check digit, so any 6-digit number "looks valid": need a name hint
                continue
            if kind in AMBIGUOUS and not hint and valid < 0.8:
                continue
            score = valid + 0.2 * hint + 0.01 * shape
            if best is None or score > best[0]:
                best = (score, kind, shape, valid, hint)
        if best:
            _, kind, shape, valid, hint = best
            invalid = int((~validate_series(full, kind)).sum())
            out.append(dict(column=c, kind=kind, label=KINDS[kind][0], pii=KINDS[kind][1], shape_rate=round(shape, 3),
                            valid_rate=round(valid, 3), invalid_count=invalid, name_hint=hint))
    return out


def personal_by_name(df: pd.DataFrame, exclude=()) -> list:
    """Columns that look personal from their name alone (name, address, date of birth...)."""
    return [c for c in df.columns if c not in exclude and PERSONAL_NAME_HINT.search(str(c))]
