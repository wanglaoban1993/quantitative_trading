"""Market-microstructure calibration from quote + trade data (Binance futures).

Estimated here, and NOT available from bar data:
  * fill intensity  lambda(d) = A * exp(-k d)  for a quote d away from the mid
  * adverse selection: how far the mid moves in the taker's direction after a trade
  * the quoted spread and the volatility per sqrt(second)

lambda(d) is a TOUCH intensity: events per second in which a taker order reached a price
at least d from the mid. It ignores queue position: a real resting order is filled only
if the takers also eat through the volume ahead of it, so true fill rates are lower by an
unknown factor in (0, 1]. bookTicker has only the top of the book, so that factor cannot
be estimated here.

Near the touch the intensity is not a single exponential: most takers hit the best price
and the rate drops sharply one tick away. The exponential is therefore fitted only beyond
`d_lo`, and its A is an extrapolation to d = 0, not the touch rate.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

GRID_MS = 100
HOUR_MS = 3_600_000


# ---------------------------------------------------------------- basic series
def mid_grid(day: dict) -> np.ndarray:
    return (day["bid100"] + day["ask100"]) / 2.0


def tick_size(day: dict) -> float:
    """Smallest positive step between distinct ask prices (price tick)."""
    u = np.unique(np.round(day["ask100"], 8))
    return float(np.round(np.diff(u).min(), 8))


def event_distance(ev: pd.DataFrame) -> pd.DataFrame:
    """Distance of the farthest price a taker reached from the prior mid, signed so a buy
    that lifts offers above the mid is positive. `stale` marks events that traded INSIDE
    the recorded spread, which can only happen when the quote timestamp lags the trade."""
    mid = (ev["bid_prev"] + ev["ask_prev"]) / 2
    raw = np.where(ev["taker_buy"], ev["px_far"] - mid, mid - ev["px_far"])
    half = (ev["ask_prev"] - ev["bid_prev"]) / 2
    out = ev.copy()
    out["mid_prev"] = mid
    out["half_spread"] = half
    out["dist"] = np.maximum(raw, 0.0)
    out["stale"] = raw < half - 1e-9
    out["sign"] = np.where(ev["taker_buy"], 1.0, -1.0)
    return out


def sigma_per_sqrt_s(mid: np.ndarray, step_s: int = 1) -> dict:
    """Volatility of the mid per sqrt(second) from changes over `step_s` seconds, plus
    random-walk checks (lag-1 autocorrelation and variance ratios of 1-second changes)."""
    m = mid[:: step_s * 1000 // GRID_MS]
    dm = np.diff(m)
    out = {"sigma": float(np.sqrt(np.mean(dm**2) / step_s)),
           "autocorr_lag1": float(np.corrcoef(dm[1:], dm[:-1])[0, 1])}
    v1 = dm.var()
    for q in (5, 30, 60):
        sums = np.convolve(dm, np.ones(q), mode="valid")
        out[f"VR{q}"] = float(sums.var() / (q * v1))
    return out


# ---------------------------------------------------------------- touch intensity
def block_counts(ev: pd.DataFrame, day_start_ms: int, d_grid: np.ndarray) -> np.ndarray:
    """counts[h, side, j] = number of events in hour h on `side` (0 sell, 1 buy) whose
    distance reached at least d_grid[j]."""
    hour = ((ev["time_ms"].to_numpy() - day_start_ms) // HOUR_MS).astype(int)
    side = ev["taker_buy"].to_numpy().astype(int)
    reach = np.searchsorted(d_grid, ev["dist"].to_numpy() + 1e-9, side="right")  # #grid pts <= dist
    n_h = int(hour.max()) + 1 if len(hour) else 0
    counts = np.zeros((max(n_h, 24), 2, len(d_grid)))
    flat = np.bincount((hour * 2 + side) * (len(d_grid) + 1) + reach,
                       minlength=counts.shape[0] * 2 * (len(d_grid) + 1))
    flat = flat.reshape(counts.shape[0], 2, len(d_grid) + 1)
    # an event with reach r is counted at grid points 0..r-1
    return np.flip(np.cumsum(np.flip(flat[:, :, 1:], axis=2), axis=2), axis=2).astype(float)


@dataclass
class ExpFit:
    A: float
    k: float
    r2: float
    n_points: int


def fit_exponential(d_grid: np.ndarray, counts: np.ndarray, duration_s: float,
                    d_lo: float, d_hi: float, min_count: int = 100) -> ExpFit | None:
    """Weighted least squares of ln(rate) on d over grid points in [d_lo, d_hi] with at
    least `min_count` events (weights = counts, the inverse variance of ln N for Poisson
    counts). Standard errors from this fit are NOT used: cumulative counts are nested, so
    points are strongly dependent. Use bootstrap_fit for uncertainty."""
    sel = (d_grid >= d_lo - 1e-12) & (d_grid <= d_hi + 1e-12) & (counts >= min_count)
    if sel.sum() < 4:
        return None
    x, y, w = d_grid[sel], np.log(counts[sel] / duration_s), counts[sel]
    xm, ym = np.average(x, weights=w), np.average(y, weights=w)
    slope = np.sum(w * (x - xm) * (y - ym)) / np.sum(w * (x - xm) ** 2)
    icpt = ym - slope * xm
    resid = y - (icpt + slope * x)
    r2 = 1 - np.sum(w * resid**2) / np.sum(w * (y - ym) ** 2)
    return ExpFit(A=float(np.exp(icpt)), k=float(-slope), r2=float(r2), n_points=int(sel.sum()))


def bootstrap_fit(blocks: np.ndarray, d_grid: np.ndarray, d_lo: float, d_hi: float,
                  block_seconds: float = 3600.0, n_boot: int = 500, seed: int = 0,
                  min_count: int = 100) -> dict:
    """Resample hour blocks with replacement (blocks: [n_blocks, side, j]); refit per-side
    and average the two sides' A (per-side intensity, as in the model) and k."""
    rng = np.random.default_rng(seed)
    n = blocks.shape[0]
    As, ks = [], []
    for _ in range(n_boot):
        idx = rng.integers(0, n, n)
        tot = blocks[idx].sum(axis=0)  # [side, j]
        fits = [fit_exponential(d_grid, tot[s], n * block_seconds, d_lo, d_hi, min_count)
                for s in (0, 1)]
        if all(fits):
            As.append(np.mean([f.A for f in fits]))
            ks.append(np.mean([f.k for f in fits]))
    q = lambda a: tuple(np.quantile(a, [0.025, 0.975])) if len(a) else (np.nan, np.nan)
    return {"A_ci": q(As), "k_ci": q(ks), "n_ok": len(As)}


# ---------------------------------------------------------------- adverse selection
def markouts(ev: pd.DataFrame, mid: np.ndarray, day_start_ms: int, horizons_s) -> pd.DataFrame:
    """Per event: sign * (mid at t + h  -  mid before the trade). Positive means the mid
    moved the way the taker traded (the maker, who took the other side, lost that much on
    top of the half-spread it earned). Returns per-event columns m_<h> (NaN near day end).

    mid at t + h is read from the 100 ms grid at the bin BEFORE t + h (no look-ahead)."""
    out = {}
    t = ev["time_ms"].to_numpy() - day_start_ms
    for h in horizons_s:
        idx = (t + int(h * 1000)) // GRID_MS - 1
        ok = idx < len(mid)
        m = np.full(len(ev), np.nan)
        m[ok] = ev["sign"].to_numpy()[ok] * (mid[idx[ok]] - ev["mid_prev"].to_numpy()[ok])
        out[f"m_{h}"] = m
    return pd.DataFrame(out, index=ev.index)


def implied_informed_strength(taker_move: float, sigma: float, h_s: float) -> float:
    """In the model an informed taker with foresight over h earns on average
    (2*rho - 1) * sigma * sqrt(h) * sqrt(2/pi) in the direction of the trade, and a share
    pi of flow is informed, so  taker_move = pi * (2*rho - 1) * sigma * sqrt(h) * sqrt(2/pi).
    Returns pi * (2*rho - 1): the product the data can identify. A value above 1 means the
    model's informed-flow mechanism cannot produce a move this large at this horizon."""
    return float(taker_move / (sigma * np.sqrt(h_s) * np.sqrt(2 / np.pi)))


# ---------------------------------------------------------------- what a passive maker earns
def net_pnl_table(M: pd.DataFrame, seconds: float, d_qs, horizons_s) -> pd.DataFrame:
    """A maker quoting BOTH sides at distance d_q from the mid is filled by every event that
    reaches at least d_q (touch logic: no queue, no fees or rebates). Per fill it earns d_q
    and its inventory is then marked at the mid h seconds later, so
        net(d_q, h) = d_q - E[taker move over h | event reached >= d_q].
    `M` needs columns dist and m_<h>. Rates are per second."""
    rows = []
    for dq in d_qs:
        s = M[M["dist"] >= dq - 1e-9]
        lam = len(s) / seconds / 2.0  # per side
        r = {"d_q": dq, "fills_per_s_per_side": lam}
        for h in horizons_s:
            net = dq - s[f"m_{h}"].mean()
            r[f"net_per_fill_{h}s"] = net
            r[f"pnl_per_s_{h}s"] = 2 * lam * net
        r["share_fills_with_net_gt0_10s"] = float(((dq - s["m_10"]) > 0).mean()) \
            if "m_10" in s else float("nan")
        rows.append(r)
    return pd.DataFrame(rows)


def hourly_toxicity(M: pd.DataFrame, day_mids: dict, h_s: float, d_q: float) -> pd.DataFrame:
    """Per (day, hour): mean taker move at horizon h for events reaching >= d_q, divided by
    the benchmark an informed taker with foresight h would earn at THAT hour's volatility,
    sigma_hour * sqrt(h) * sqrt(2/pi). Values near 0: fills carry no information;
    near 1: as if every fill were from a trader who knew the next h seconds."""
    rows = []
    for day, g in M.groupby("day"):
        mid = day_mids[day]["mid"]
        for hour, gh in g.groupby("hour"):
            gh = gh[gh["dist"] >= d_q - 1e-9]  # only the fills a maker at d_q would get
            seg = mid[hour * 36000:(hour + 1) * 36000: 10]  # 1-second samples in that hour
            if len(seg) < 600 or len(gh) < 30:
                continue
            sig = float(np.sqrt(np.mean(np.diff(seg) ** 2)))
            move = float(gh[f"m_{h_s:g}"].mean())
            rows.append({"day": day, "hour": int(hour), "n": len(gh), "sigma": sig,
                         "move": move,
                         "ratio": move / (sig * np.sqrt(h_s) * np.sqrt(2 / np.pi))})
    return pd.DataFrame(rows)


def gamma_for_ratio(k: float, sigma: float, T: float, ratio: float = 0.268,
                    iters: int = 50) -> float:
    """gamma such that gamma * sigma^2 * T / (average AS spread) = ratio, i.e. the
    inventory skew per unit relative to the spread matches a reference setting
    (0.268 is the paper's example). Fixed-point iteration, the spread depends on gamma.
    A CHOICE of risk aversion, not an estimate."""
    spread = 2.0 / k
    g = 0.0
    for _ in range(iters):
        g = ratio * spread / (sigma**2 * T)
        spread = g * sigma**2 * T / 2 + (2.0 / g) * np.log1p(g / k)
    return float(g)
