"""Data sources beyond local files. Google Sheets: works for sheets shared as
'Anyone with the link can view' (no credentials stored). Private sheets need OAuth (not included)."""
import io
import re
import urllib.parse
import urllib.request

import pandas as pd

MAX_BYTES = 50 * 1024 * 1024


def sheets_csv_url(url: str) -> str:
    p = urllib.parse.urlparse(url.strip())
    if p.scheme != "https" or p.netloc != "docs.google.com":
        raise ValueError("Enter a https://docs.google.com/spreadsheets/... link.")
    m = re.search(r"/spreadsheets/d/([A-Za-z0-9_-]+)", p.path)
    if not m:
        raise ValueError("That doesn't look like a Google Sheets link.")
    gid = (urllib.parse.parse_qs(p.query).get("gid") or urllib.parse.parse_qs(p.fragment).get("gid") or ["0"])[0]
    if not gid.isdigit():
        raise ValueError("Invalid sheet tab id (gid).")
    return f"https://docs.google.com/spreadsheets/d/{m.group(1)}/export?format=csv&gid={gid}"


def load_google_sheet(url: str, timeout: int = 20, opener=urllib.request.urlopen) -> pd.DataFrame:
    csv_url = sheets_csv_url(url)
    try:
        with opener(csv_url, timeout=timeout) as r:
            ctype = r.headers.get("Content-Type", "")
            data = r.read(MAX_BYTES + 1)
    except Exception as e:  # noqa: BLE001
        raise ValueError(f"Could not reach Google Sheets ({e}). Is the sheet shared as 'Anyone with the link can view'?") from e
    if "csv" not in ctype.lower():
        raise ValueError("Google returned a sign-in page, so the sheet is private. Set sharing to 'Anyone with the link can view'.")
    if len(data) > MAX_BYTES:
        raise ValueError("Sheet is larger than 50 MB.")
    return pd.read_csv(io.BytesIO(data))
