"""Start DataPilot from anywhere:  python launch.py

It runs Streamlit from this folder (so the theme file is found) and recreates .streamlit/config.toml
if it went missing, e.g. when files were downloaded one by one. Extra arguments are passed to Streamlit."""
import importlib.util
import os
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
CONFIG = """[theme]
font = "sans serif"

[theme.light]
primaryColor = "#4F46E5"
backgroundColor = "#F8FAFC"
secondaryBackgroundColor = "#EEF2FF"
textColor = "#0F172A"

[theme.dark]
primaryColor = "#6366F1"
backgroundColor = "#0F172A"
secondaryBackgroundColor = "#1E293B"
textColor = "#E2E8F0"

[server]
maxUploadSize = 200

[browser]
gatherUsageStats = false
"""


def main() -> int:
    os.chdir(HERE)
    cfg = HERE / ".streamlit" / "config.toml"
    if not cfg.exists():
        cfg.parent.mkdir(exist_ok=True)
        cfg.write_text(CONFIG)
        print("Created .streamlit/config.toml (theme settings).")
    missing = [m for m in ("streamlit", "pandas", "plotly", "openpyxl") if importlib.util.find_spec(m) is None]
    if missing:
        print(f"Missing packages: {', '.join(missing)}\nRun:  pip install -r requirements.txt")
        return 1
    return subprocess.call([sys.executable, "-m", "streamlit", "run", "app.py", *sys.argv[1:]])


if __name__ == "__main__":
    sys.exit(main())
