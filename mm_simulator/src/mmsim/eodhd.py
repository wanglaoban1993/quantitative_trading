"""Minimal EODHD client: daily bars and intraday bars, with an on-disk response cache.

The API key is read from the environment (EODHD_API_KEY) or from a config.yaml that has an
`eodhd_api_key:` line. It is never printed, never put in a cache file name or cache
contents, and error messages are built without the request URL.

What the data is: OHLCV bars. There are no quotes, trades or order books, so nothing here
can identify fills, queue position or adverse selection. It supports calibrating price
volatility and rough spread proxies only.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import time
import urllib.error
import urllib.parse
import urllib.request
from datetime import datetime, timedelta, timezone
from pathlib import Path

import pandas as pd

BASE = "https://eodhd.com/api/"
_KEY_LINE = re.compile(r"^\s*eodhd_api_key\s*:\s*['\"]?([^'\"\s#]+)")


def find_key(config_path: str | os.PathLike | None = None) -> str:
    """Key from $EODHD_API_KEY, else from `config_path`, else from the nearest config.yaml
    in the current directory or a parent that contains an eodhd_api_key line."""
    env = os.environ.get("EODHD_API_KEY")
    if env:
        return env.strip()
    candidates = [Path(config_path)] if config_path else [
        d / "config.yaml" for d in [Path.cwd(), *Path.cwd().parents]]
    for path in candidates:
        if path.is_file():
            for line in path.read_text().splitlines():
                m = _KEY_LINE.match(line)
                if m:
                    return m.group(1)
    raise RuntimeError("no EODHD key: set EODHD_API_KEY or pass a config.yaml with "
                       "an eodhd_api_key line")


class EodhdClient:
    def __init__(self, key: str, cache_dir: str | os.PathLike = "data/raw",
                 pause_seconds: float = 0.0):
        self._key = key
        self.cache_dir = Path(cache_dir)
        self.pause_seconds = pause_seconds
        self.network_calls = 0

    # The only function that touches the network (tests replace it).
    def _fetch(self, url: str):
        with urllib.request.urlopen(
                urllib.request.Request(url, headers={"User-Agent": "python-client"}),
                timeout=60) as r:
            return json.load(r)

    def _get(self, path: str, params: dict):
        # cache key from path + params WITHOUT the token
        ident = path + "?" + urllib.parse.urlencode(sorted(params.items()))
        cache = self.cache_dir / (hashlib.sha1(ident.encode()).hexdigest() + ".json")
        if cache.exists():
            return json.loads(cache.read_text())
        url = BASE + path + "?" + urllib.parse.urlencode({**params, "api_token": self._key,
                                                          "fmt": "json"})
        try:
            data = self._fetch(url)
        except urllib.error.HTTPError as e:
            raise RuntimeError(f"EODHD request failed: {path} -> HTTP {e.code}") from None
        except Exception as e:
            raise RuntimeError(f"EODHD request failed: {path} ({type(e).__name__})") from None
        self.network_calls += 1
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        cache.write_text(json.dumps(data))
        if self.pause_seconds:
            time.sleep(self.pause_seconds)
        return data

    def eod(self, symbol: str, start: str = "2015-01-01") -> pd.DataFrame:
        rows = self._get(f"eod/{symbol}", {"from": start})
        df = pd.DataFrame(rows)
        df["date"] = pd.to_datetime(df["date"])
        return df.sort_values("date").reset_index(drop=True)

    def intraday(self, symbol: str, interval: str, start: str, end: str,
                 chunk_days: int = 90) -> pd.DataFrame:
        """Intraday bars between two dates (UTC, 'YYYY-MM-DD'), fetched in chunks."""
        t0 = datetime.fromisoformat(start).replace(tzinfo=timezone.utc)
        t1 = datetime.fromisoformat(end).replace(tzinfo=timezone.utc)
        frames = []
        cur = t0
        while cur < t1:
            nxt = min(cur + timedelta(days=chunk_days), t1)
            rows = self._get(f"intraday/{symbol}", {
                "interval": interval, "from": int(cur.timestamp()), "to": int(nxt.timestamp())})
            if rows:
                frames.append(pd.DataFrame(rows))
            cur = nxt
        if not frames:
            return pd.DataFrame()
        df = pd.concat(frames, ignore_index=True)
        df["dt"] = pd.to_datetime(df["datetime"])
        return (df.drop_duplicates("dt").sort_values("dt").reset_index(drop=True)
                [["dt", "open", "high", "low", "close", "volume"]])
