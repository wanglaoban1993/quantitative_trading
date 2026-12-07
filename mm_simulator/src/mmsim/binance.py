"""Binance public market data (data.binance.vision): USD-M futures bookTicker + aggTrades.

No API key. Files are downloaded, checked against the SHA-256 that Binance publishes next
to each file, and processed in a streaming pass so memory does not grow with file size
(one ETHUSDT bookTicker day is 80-230 MB zipped, tens of millions of rows).

AVAILABILITY (checked when this was written): bookTicker history ends 2024-03-30,
aggTrades continues to 2025-02-18. Only days where both exist can be used, so any
calibration is from early 2024, not from today's market.

Per day we keep, instead of the raw ticks:
  events   one row per taker order (aggTrades rows with the same millisecond and side are
           merged), with the best bid/ask that was in force STRICTLY BEFORE it
  grids    best bid and ask on a 100 ms grid (value at the end of each bin)
"""
from __future__ import annotations

import hashlib
import re
import urllib.request
import zipfile
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

BASE = "https://data.binance.vision/data/futures/um/daily"
KINDS = ("bookTicker", "aggTrades")
GRID_MS = 100
_SYMBOL = re.compile(r"^[A-Z0-9]{3,20}$")
_DAY = re.compile(r"^\d{4}-\d{2}-\d{2}$")


def _check(symbol: str, day: str) -> None:
    if not _SYMBOL.match(symbol):
        raise ValueError(f"bad symbol: {symbol!r}")
    if not _DAY.match(day):
        raise ValueError(f"bad day: {day!r}")
    datetime.strptime(day, "%Y-%m-%d")


def url(kind: str, symbol: str, day: str) -> str:
    if kind not in KINDS:
        raise ValueError(f"bad kind: {kind!r}")
    _check(symbol, day)
    return f"{BASE}/{kind}/{symbol}/{symbol}-{kind}-{day}.zip"


def sha256_of(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def download(kind: str, symbol: str, day: str, dest: Path) -> Path:
    """Download one daily zip into `dest` and verify its SHA-256. Re-uses a file already
    there if it verifies. Raises if the checksum does not match."""
    u = url(kind, symbol, day)
    dest.mkdir(parents=True, exist_ok=True)
    path = dest / f"{symbol}-{kind}-{day}.zip"
    expected = urllib.request.urlopen(u + ".CHECKSUM", timeout=60).read().decode().split()[0]
    if path.exists() and sha256_of(path) == expected:
        return path
    tmp = path.with_suffix(".part")
    with urllib.request.urlopen(u, timeout=120) as r, open(tmp, "wb") as f:
        while block := r.read(1 << 20):
            f.write(block)
    if sha256_of(tmp) != expected:
        tmp.unlink()
        raise RuntimeError(f"checksum mismatch for {path.name}")
    tmp.rename(path)
    return path


def read_agg_trades(zip_path: Path) -> pd.DataFrame:
    """aggTrades -> columns time_ms (int64), price, qty, taker_buy (bool)."""
    with zipfile.ZipFile(zip_path) as z:
        with z.open(z.namelist()[0]) as f:
            df = pd.read_csv(f, usecols=["price", "quantity", "transact_time", "is_buyer_maker"],
                             dtype={"price": "float64", "quantity": "float64",
                                    "transact_time": "int64"},
                             true_values=["true", "True"], false_values=["false", "False"])
    out = pd.DataFrame({"time_ms": df["transact_time"], "price": df["price"],
                        "qty": df["quantity"], "taker_buy": ~df["is_buyer_maker"].astype(bool)})
    return out.sort_values("time_ms", kind="stable").reset_index(drop=True)


def merge_into_events(trades: pd.DataFrame) -> pd.DataFrame:
    """One row per taker order: rows with the same millisecond and side are one order that
    swept several price levels. `px_far` is the worst (farthest) price it reached: the max
    for a buy, the min for a sell."""
    g = trades.groupby(["time_ms", "taker_buy"], sort=True)
    ev = g.agg(px_far_max=("price", "max"), px_far_min=("price", "min"),
               qty=("qty", "sum"), n_rows=("price", "size")).reset_index()
    ev["px_far"] = np.where(ev["taker_buy"], ev["px_far_max"], ev["px_far_min"])
    return ev.drop(columns=["px_far_max", "px_far_min"]).sort_values(
        "time_ms", kind="stable").reset_index(drop=True)


def _attach_prior_quote(events: pd.DataFrame, quotes: pd.DataFrame) -> pd.DataFrame:
    """For each event, the last quote strictly before it. Events before the first quote get NaN."""
    return pd.merge_asof(events.sort_values("time_ms"), quotes.sort_values("time_ms"),
                         on="time_ms", direction="backward", allow_exact_matches=False)


def process_day(book_zip: Path, trades_zip: Path, chunk_rows: int = 2_000_000) -> dict:
    """Streaming pass over one day. Returns {'events', 'bid100', 'ask100', 'day_start_ms',
    'n_quotes', 'n_nonmonotone'}."""
    trades = read_agg_trades(trades_zip)
    events = merge_into_events(trades)
    day_start = (int(events["time_ms"].iloc[0]) // 86_400_000) * 86_400_000
    n_bins = 86_400_000 // GRID_MS
    bid_end = np.full(n_bins, np.nan)
    ask_end = np.full(n_bins, np.nan)

    done, parts, carry = 0, [], None
    n_quotes = n_nonmono = 0
    last_q = None
    with zipfile.ZipFile(book_zip) as z, z.open(z.namelist()[0]) as f:
        reader = pd.read_csv(f, usecols=["best_bid_price", "best_ask_price", "transaction_time"],
                             dtype={"best_bid_price": "float64", "best_ask_price": "float64",
                                    "transaction_time": "int64"}, chunksize=chunk_rows)
        for chunk in reader:
            q = chunk.rename(columns={"best_bid_price": "bid", "best_ask_price": "ask",
                                      "transaction_time": "time_ms"})
            n_quotes += len(q)
            t = q["time_ms"].to_numpy()
            n_nonmono += int((np.diff(t) < 0).sum())
            q = q.sort_values("time_ms", kind="stable")
            # 100 ms grid: last update in each bin (later chunks overwrite earlier ones)
            bins = (q["time_ms"].to_numpy() - day_start) // GRID_MS
            ok = (bins >= 0) & (bins < n_bins)
            lastpos = pd.Series(np.arange(len(q))[ok]).groupby(bins[ok]).last()
            bid_end[lastpos.index.to_numpy()] = q["bid"].to_numpy()[lastpos.to_numpy()]
            ask_end[lastpos.index.to_numpy()] = q["ask"].to_numpy()[lastpos.to_numpy()]
            # events up to this chunk's last quote time, matched against carry + chunk
            qq = q if carry is None else pd.concat([carry, q], ignore_index=True)
            hi = int(qq["time_ms"].iloc[-1])
            upto = int(np.searchsorted(events["time_ms"].to_numpy(), hi, side="right"))
            if upto > done:
                parts.append(_attach_prior_quote(events.iloc[done:upto],
                                                 qq.rename(columns={"bid": "bid_prev",
                                                                    "ask": "ask_prev"})))
                done = upto
            carry = qq.iloc[[-1]]
            last_q = carry
    if done < len(events):  # events after the last quote of the day
        parts.append(_attach_prior_quote(events.iloc[done:], last_q.rename(
            columns={"bid": "bid_prev", "ask": "ask_prev"})))
    ev = pd.concat(parts, ignore_index=True).dropna(subset=["bid_prev", "ask_prev"])
    ev = ev.drop(columns=["time_ms_y"], errors="ignore")
    bid = pd.Series(bid_end).ffill().to_numpy()
    ask = pd.Series(ask_end).ffill().to_numpy()
    return {"events": ev.reset_index(drop=True), "bid100": bid, "ask100": ask,
            "day_start_ms": day_start, "n_quotes": n_quotes, "n_nonmonotone": n_nonmono}


def day_label(day_start_ms: int) -> str:
    return datetime.fromtimestamp(day_start_ms / 1000, tz=timezone.utc).strftime("%Y-%m-%d")


def load_replay_events(book_zip: Path, trades_zip: Path) -> dict:
    """Quotes (with best-quote sizes) and raw aggTrades rows merged into one event stream for
    the replay backtest (see backtest.py). Trades are NOT merged into orders here: queue
    consumption needs every print."""
    from .backtest import build_events
    tr = read_agg_trades(trades_zip)
    with zipfile.ZipFile(book_zip) as z, z.open(z.namelist()[0]) as f:
        q = pd.read_csv(f, usecols=["best_bid_price", "best_bid_qty", "best_ask_price",
                                    "best_ask_qty", "transaction_time"],
                        dtype={"best_bid_price": "float64", "best_bid_qty": "float64",
                               "best_ask_price": "float64", "best_ask_qty": "float64",
                               "transaction_time": "int64"})
    q = q.sort_values("transaction_time", kind="stable")
    return build_events(q["transaction_time"].to_numpy(), q["best_bid_price"].to_numpy(),
                        q["best_bid_qty"].to_numpy(), q["best_ask_price"].to_numpy(),
                        q["best_ask_qty"].to_numpy(), tr["time_ms"].to_numpy(),
                        tr["price"].to_numpy(), tr["qty"].to_numpy(),
                        tr["taker_buy"].to_numpy())
