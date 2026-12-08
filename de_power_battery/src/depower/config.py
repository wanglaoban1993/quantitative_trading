from __future__ import annotations

import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT / "data"
DB_PATH = DATA_DIR / "market.duckdb"
FIG_DIR = ROOT / "reports" / "figures"

TZ_LOCAL = "Europe/Berlin"
ZONE = "DE-LU"  # German-Luxembourg bidding zone

# SDAC day-ahead moved from 60-minute to 15-minute products on 2025-10-01.
DA_15MIN_START = "2025-09-30 22:00"  # 2025-10-01 00:00 Europe/Berlin in UTC


def _load_dotenv(path: Path = ROOT / ".env") -> None:
    """Minimal .env reader (no extra dependency). Real environment variables win."""
    if not path.exists():
        return
    for line in path.read_text().splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        os.environ.setdefault(k.strip(), v.strip().strip("\"'"))


def entsoe_token() -> str:
    _load_dotenv()
    token = os.environ.get("ENTSOE_API_TOKEN", "")
    if not token:
        raise RuntimeError("ENTSOE_API_TOKEN not set (see .env.example)")
    return token
