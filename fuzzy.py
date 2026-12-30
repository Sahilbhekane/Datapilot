"""Near-duplicate matching with the standard library only (difflib). Functions marked standalone are copied
verbatim into exported scripts."""
import difflib
import re
import unicodedata
from collections import Counter, defaultdict

import numpy as np
import pandas as pd


def normalize_text(v):  # standalone
    """Lower-case, strip accents and punctuation, collapse spaces: 'Jón  Smith.' -> 'jon smith'."""
    t = unicodedata.normalize("NFKD", str(v))
    t = "".join(ch for ch in t if not unicodedata.combining(ch)).lower()
    return " ".join(re.sub(r"[^a-z0-9]+", " ", t).split())


def fuzzy_clusters(values, threshold=0.88, max_unique=4000):  # standalone
    """Group similar strings. Returns clusters (size > 1) of (value, count), most common first.
    Candidate pairs come from blocks (same first two or last two letters), so it scales to thousands of values."""
    counts = Counter(v for v in values if isinstance(v, str) and v.strip())
    uniq = list(counts)
    if len(uniq) > max_unique:
        raise ValueError(f"{len(uniq)} distinct values is too many for similarity matching (limit {max_unique}).")
    norm = {u: normalize_text(u) for u in uniq}
    parent = {u: u for u in uniq}

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    blocks = defaultdict(list)
    for u in uniq:
        n = norm[u].replace(" ", "")
        if n:
            blocks["f" + n[:2]].append(u)
            blocks["l" + n[-2:]].append(u)
    done = set()
    for members in blocks.values():
        if len(members) > 300:  # huge block: compare only close neighbours in sorted order
            members = sorted(members, key=lambda u: norm[u])
            pairs = ((members[i], members[j]) for i in range(len(members)) for j in range(i + 1, min(i + 40, len(members))))
        else:
            pairs = ((members[i], members[j]) for i in range(len(members)) for j in range(i + 1, len(members)))
        for a, b in pairs:
            if (a, b) in done or (b, a) in done:
                continue
            done.add((a, b))
            if norm[a] == norm[b]:
                score = 1.0
            else:
                sm = difflib.SequenceMatcher(None, norm[a], norm[b])
                if sm.real_quick_ratio() < threshold or sm.quick_ratio() < threshold:
                    continue
                score = sm.ratio()
            if score >= threshold:
                parent[find(a)] = find(b)
    groups = defaultdict(list)
    for u in uniq:
        groups[find(u)].append((u, counts[u]))
    clusters = [sorted(g, key=lambda x: (-x[1], -len(x[0]), x[0])) for g in groups.values() if len(g) > 1]
    return sorted(clusters, key=lambda g: -sum(c for _, c in g))


def fuzzy_dedupe_mask(df, columns, threshold=0.9, keep="first"):  # standalone
    """Boolean keep-mask: rows whose key columns match (exactly or approximately) are duplicates.
    keep='first' keeps the earliest row, 'most_complete' keeps the row with the fewest empty cells."""
    if len(df) == 0:
        return np.ones(0, dtype=bool)
    cols = list(columns)
    key = df[cols[0]].astype("string").fillna("")
    for c in cols[1:]:
        key = key + " | " + df[c].astype("string").fillna("")
    keys = key.tolist()
    clusters = fuzzy_clusters(keys, threshold, max_unique=6000)
    cid_of = {v: i for i, cl in enumerate(clusters) for v, _ in cl}
    cids = [("e", i) if not k.replace("|", "").strip() else (("c", cid_of[k]) if k in cid_of else ("k", k))
            for i, k in enumerate(keys)]
    mask = np.zeros(len(keys), dtype=bool)
    if keep == "most_complete":
        score = df.notna().sum(axis=1).to_numpy()
        best = {}
        for i, c in enumerate(cids):
            if c not in best or score[i] > score[best[c]]:
                best[c] = i
        mask[list(best.values())] = True
    else:
        seen = set()
        for i, c in enumerate(cids):
            if c not in seen:
                seen.add(c)
                mask[i] = True
    return mask


def cluster_report(series: pd.Series, threshold: float = 0.88) -> list[dict]:
    """UI helper: clusters with each member's similarity to the suggested canonical spelling."""
    vals = series.dropna().astype(str).str.strip()
    out = []
    for cl in fuzzy_clusters(vals.tolist(), threshold):
        canon = cl[0][0]
        members = [dict(value=v, count=c, similarity=1.0 if v == canon else round(
            difflib.SequenceMatcher(None, normalize_text(v), normalize_text(canon)).ratio(), 3)) for v, c in cl]
        out.append(dict(canonical=canon, members=members))
    return out
