"""Features and labels for a short-horizon mid-price direction model (Level-1 data only).

Everything lives on a regular time grid (default 100 ms bins, one bin = [g*grid, (g+1)*grid)
after the day start). The features of bin g use ONLY events that happened before the bin
starts, so a score computed for bin g can be acted on at any time inside that bin without
look-ahead. The label of bin g is the sign of the mid change from the start of the bin to
`horizon` later: -1 down, 0 unchanged, +1 up (NaN if the book is unknown). On real ETHUSDT
data about 3/4 of the 1 s windows are unchanged, so "no move" is a real outcome, not noise.

Features (all scale-free or in bps so that days are comparable):
  spread_ticks, imb (best-level size imbalance), log_size, micro_bps (microprice minus mid),
  ret_{100ms,1s,10s,60s}_bps (past mid change), vol_{10s,60s}_bps (std of 100 ms mid changes),
  flow_imb_{1s,10s} (signed taker volume / total), log_vol_{1s,10s}, ntr_1s (trades),
  nq_1s (quote updates), d_imb_1s (change of imb over the last second).
"""
from __future__ import annotations

import numba as nb
import numpy as np

DAY_MS = 86_400_000
FEATURE_NAMES = ["spread_ticks", "imb", "log_size", "micro_bps",
                 "ret_100ms_bps", "ret_1s_bps", "ret_10s_bps", "ret_60s_bps",
                 "vol_10s_bps", "vol_60s_bps", "flow_imb_1s", "flow_imb_10s",
                 "log_vol_1s", "log_vol_10s", "ntr_1s", "nq_1s", "d_imb_1s"]
WARMUP_S = 60  # rows earlier than this after the start have no full 60 s history


@nb.njit(cache=True)
def _grid_state(t, kind, a, b, c, d, day_start, grid_ms, n_bins):
    """State of the book BEFORE each bin starts, plus per-bin trade and quote counts."""
    S = np.full((4, n_bins + 1), np.nan)  # bid, bid qty, ask, ask qty
    buy = np.zeros(n_bins); sell = np.zeros(n_bins)
    ntr = np.zeros(n_bins); nq = np.zeros(n_bins)
    bid = np.nan; bq = np.nan; ask = np.nan; aq = np.nan
    nxt = 0
    for i in range(t.shape[0]):
        bi = int(np.floor((t[i] - day_start) / grid_ms))
        if bi >= n_bins:
            break
        while nxt <= bi:
            S[0, nxt] = bid; S[1, nxt] = bq; S[2, nxt] = ask; S[3, nxt] = aq
            nxt += 1
        if kind[i] == 1:
            bid = a[i]; bq = b[i]; ask = c[i]; aq = d[i]
            if bi >= 0:
                nq[bi] += 1.0
        elif bi >= 0:
            ntr[bi] += 1.0
            if c[i] > 0.5:
                buy[bi] += b[i]
            else:
                sell[bi] += b[i]
    while nxt <= n_bins:
        S[0, nxt] = bid; S[1, nxt] = bq; S[2, nxt] = ask; S[3, nxt] = aq
        nxt += 1
    return S, buy, sell, ntr, nq


def _window(x: np.ndarray, k: int) -> np.ndarray:
    """Sum of x over the k bins before each bin start g (bins g-k .. g-1); length len(x)+1."""
    cs = np.concatenate([[0.0], np.cumsum(x)])
    g = np.arange(len(cs))
    return cs - cs[np.maximum(g - k, 0)]


def build_day(ev: dict, day_start_ms: float, grid_ms: int = 100, horizon_ms: int = 1000,
              tick: float = 0.01, n_bins: int | None = None) -> dict:
    """Features for every bin of the day, label for every bin that has one.

    Returns X (n_bins x n_features, float32; NaN where the book or history is missing),
    y (float32: +1 mid up, -1 mid down, 0 unchanged, NaN unknown), mid (float64 at bin starts, length
    n_bins + 1), and names.
    """
    n_bins = DAY_MS // grid_ms if n_bins is None else int(n_bins)
    H = horizon_ms // grid_ms
    S, buy, sell, ntr, nq = _grid_state(ev["t"], ev["kind"], ev["a"], ev["b"], ev["c"], ev["d"],
                                        float(day_start_ms), float(grid_ms), n_bins)
    bid, bq, ask, aq = S
    ok = np.isfinite(bid) & np.isfinite(ask) & (ask > bid) & ((bq + aq) > 0)
    bid = np.where(ok, bid, np.nan); ask = np.where(ok, ask, np.nan)
    mid = (bid + ask) / 2.0
    tot = np.where(ok, bq + aq, np.nan)
    imb = (bq - aq) / tot
    micro = ((ask * bq + bid * aq) / tot - mid) / mid * 1e4

    def past_ret(k):
        r = np.full_like(mid, np.nan)
        r[k:] = (mid[k:] / mid[:-k] - 1.0) * 1e4
        return r

    dm = np.full_like(mid, np.nan)           # 100 ms mid change in bps, ending at bin start
    dm[1:] = (mid[1:] / mid[:-1] - 1.0) * 1e4
    dm0 = np.nan_to_num(dm)

    def vol(k):
        n = _window(np.ones(len(dm0) - 1), k)  # number of bins in the window (at the edges < k)
        s1 = _window(dm0[1:], k); s2 = _window(dm0[1:] ** 2, k)
        v = s2 / np.maximum(n, 1) - (s1 / np.maximum(n, 1)) ** 2
        return np.sqrt(np.maximum(v, 0.0))

    def flow(k):
        b_, s_ = _window(buy, k), _window(sell, k)
        v = b_ + s_
        return np.where(v > 0, (b_ - s_) / np.where(v > 0, v, 1.0), 0.0), v

    f1, v1 = flow(10); f10, v10 = flow(100)
    d_imb = np.full_like(mid, np.nan); d_imb[10:] = imb[10:] - imb[:-10]
    cols = [(ask - bid) / tick, imb, np.log(tot), micro,
            past_ret(1), past_ret(10), past_ret(100), past_ret(600),
            vol(100), vol(600), f1, f10, np.log1p(v1), np.log1p(v10),
            _window(ntr, 10), _window(nq, 10), d_imb]
    X = np.stack([c[:n_bins] for c in cols], axis=1).astype(np.float32)
    X[: WARMUP_S * 1000 // grid_ms] = np.nan
    X[~np.isfinite(cols[7][:n_bins]) | ~ok[:n_bins]] = np.nan  # needs the book now and 60 s ago

    y = np.full(n_bins, np.nan, dtype=np.float32)
    fut = mid[H:H + n_bins]
    n = len(fut)
    delta = fut - mid[:n]
    y[:n] = np.sign(delta)
    return {"X": X, "y": y, "mid": mid, "names": list(FEATURE_NAMES), "grid_ms": grid_ms}


def direction_auc(y: np.ndarray, score: np.ndarray) -> float:
    """AUC of `score` for up vs. down among the rows where the mid DID move. Careful: this
    conditions on a future outcome, so it measures directional information, not tradability."""
    y = np.asarray(y, float)
    m = np.isfinite(y) & (y != 0)
    return auc((y[m] > 0).astype(float), np.asarray(score, float)[m])


def auc(y: np.ndarray, score: np.ndarray) -> float:
    """Rank-based ROC AUC (ties get average ranks); NaN if one class is missing."""
    y = np.asarray(y, float); s = np.asarray(score, float)
    m = np.isfinite(y) & np.isfinite(s)
    y, s = y[m], s[m]
    n1 = int((y == 1).sum()); n0 = int((y == 0).sum())
    if n1 == 0 or n0 == 0:
        return float("nan")
    order = np.argsort(s, kind="mergesort")
    ss = s[order]
    ranks = np.empty(len(s))
    # average ranks over ties
    uniq, start, counts = np.unique(ss, return_index=True, return_counts=True)
    avg = start + (counts + 1) / 2.0
    ranks[order] = np.repeat(avg, counts)
    return float((ranks[y == 1].sum() - n1 * (n1 + 1) / 2.0) / (n1 * n0))
