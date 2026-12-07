"""Calibrate the simulator's scale from bar data, and say what bar data cannot identify.

From OHLCV bars we can estimate:
  * price volatility per sqrt(trading day) from intraday returns (within-day only: the
    overnight gap is excluded because the simulator models a trading session),
  * the intraday volatility profile (U-shape),
  * departures from a random walk (autocorrelation, variance ratios),
  * rough spread proxies: Roll (from return autocovariance) and Corwin-Schultz (from
    consecutive high/low ranges).
From bars we CANNOT estimate: fill intensity A and decay k (need trades and quotes),
adverse selection or informed share (need signed trades), queue position.

The spread proxies are crude. Roll breaks down when the autocovariance is positive;
Corwin-Schultz is biased by discrete prices and stale bars. Treat them as order-of-
magnitude, not measurements.
"""
from __future__ import annotations

from dataclasses import replace

import numpy as np
import pandas as pd

from .model import optimal_spread
from .sim import SimParams


# ---------------------------------------------------------------- bars -> returns
def clean_bars(bars: pd.DataFrame) -> pd.DataFrame:
    """Drop bars with missing prices (EODHD returns all-NaN rows for intervals without
    trades, e.g. the first bar of many days) and treat missing volume as 0.

    A return across a dropped bar spans several intervals; realised variance stays
    additive, so sums of squared returns are still right. Naively diff-ing a close
    series that still contains NaN would instead throw away the NEXT return too."""
    df = bars.dropna(subset=["open", "high", "low", "close"]).copy()
    df["volume"] = df["volume"].fillna(0)
    return df.reset_index(drop=True)


def intraday_returns(bars: pd.DataFrame) -> pd.DataFrame:
    """Log returns of consecutive closes WITHIN a day. Columns: dt, date, r, dp (price change)."""
    df = clean_bars(bars)
    df["date"] = df["dt"].dt.normalize()
    df["r"] = np.log(df["close"]).diff()
    df["dp"] = df["close"].diff()
    same_day = df["date"] == df["date"].shift()
    out = df.loc[same_day & df["r"].notna(), ["dt", "date", "r", "dp"]]
    return out.reset_index(drop=True)


def daily_variance(rets: pd.DataFrame) -> pd.Series:
    """Per-day sum of squared intraday log returns (realised variance, return units)."""
    return rets.groupby("date")["r"].apply(lambda x: float((x**2).sum()))


def sigma_per_day(rets: pd.DataFrame, s0: float = 100.0) -> float:
    """Price volatility per sqrt(trading day) for a price level s0: s0 * sqrt(mean realised var)."""
    return float(s0 * np.sqrt(daily_variance(rets).mean()))


def vol_profile(rets: pd.DataFrame, minutes: int = 30) -> pd.Series:
    """Share of intraday variance in each time-of-day bucket (sums to 1)."""
    t = rets["dt"].dt
    bucket = (t.hour * 60 + t.minute) // minutes * minutes
    v = (rets["r"] ** 2).groupby(bucket).sum()
    v.index = [f"{h // 60:02d}:{h % 60:02d}" for h in v.index]
    return v / v.sum()


# ---------------------------------------------------------------- random-walk checks
def autocorrelations(rets: pd.DataFrame, max_lag: int = 5) -> pd.Series:
    """Within-day autocorrelation of returns at lags 1..max_lag (pairs never span days)."""
    out = {}
    r = rets["r"].to_numpy()
    d = rets["date"].to_numpy()
    for lag in range(1, max_lag + 1):
        ok = d[lag:] == d[:-lag]
        a, b = r[lag:][ok], r[:-lag][ok]
        out[lag] = float(np.corrcoef(a, b)[0, 1])
    return pd.Series(out, name="autocorr")


def variance_ratio(rets: pd.DataFrame, q: int) -> tuple[float, float]:
    """Variance ratio VR(q) = Var(q-bar return) / (q * Var(1-bar return)), overlapping
    windows inside each day. Returns (VR, naive z-score against VR=1).

    The z-score assumes homoskedastic returns, which intraday data are not (U-shaped
    volatility): it overstates significance. Use it to rank, not to test."""
    r1 = rets["r"].to_numpy()
    sums = []
    for _, g in rets.groupby("date")["r"]:
        x = g.to_numpy()
        if len(x) >= q:
            sums.append(np.convolve(x, np.ones(q), mode="valid"))
    rq = np.concatenate(sums)
    vr = rq.var(ddof=1) / (q * r1.var(ddof=1))
    n = len(r1)
    se = np.sqrt(2 * (2 * q - 1) * (q - 1) / (3 * q * n))
    return float(vr), float((vr - 1) / se)


# ---------------------------------------------------------------- spread proxies
def roll_spread_relative(rets: pd.DataFrame, mean_price: float) -> float:
    """Roll (1984): spread = 2 * sqrt(-cov(dp_t, dp_{t-1})), relative to the mean price.
    NaN if the autocovariance is not negative (the estimator is undefined)."""
    dp = rets["dp"].to_numpy()
    d = rets["date"].to_numpy()
    ok = d[1:] == d[:-1]
    a, b = dp[1:][ok], dp[:-1][ok]
    cov = float(np.mean((a - a.mean()) * (b - b.mean())))
    return float(2 * np.sqrt(-cov) / mean_price) if cov < 0 else float("nan")


def corwin_schultz(high: np.ndarray, low: np.ndarray, same_group: np.ndarray | None = None
                   ) -> float:
    """Mean Corwin-Schultz (2012) relative spread from consecutive high/low pairs.
    Negative single-pair estimates are floored at 0. `same_group` (len n-1, bool) marks
    pairs that may be used (e.g. both bars on one day for intraday bars)."""
    h, l = np.asarray(high, float), np.asarray(low, float)
    hl = np.log(h / l)
    beta = hl[:-1] ** 2 + hl[1:] ** 2
    gamma = np.log(np.maximum(h[:-1], h[1:]) / np.minimum(l[:-1], l[1:])) ** 2
    k = 3 - 2 * np.sqrt(2)
    alpha = (np.sqrt(2 * beta) - np.sqrt(beta)) / k - np.sqrt(gamma / k)
    s = 2 * (np.exp(alpha) - 1) / (1 + np.exp(alpha))
    ok = np.isfinite(s)
    s = np.maximum(np.where(ok, s, 0.0), 0.0)
    if same_group is not None:
        ok &= np.asarray(same_group, bool)
    return float(np.mean(s[ok]))


def corwin_schultz_daily(eod: pd.DataFrame) -> float:
    return corwin_schultz(eod["high"].to_numpy(), eod["low"].to_numpy())


def corwin_schultz_intraday(bars: pd.DataFrame) -> float:
    """Only pairs of ADJACENT bars on the same day are used (a missing bar between two
    bars breaks the two-period logic the estimator relies on)."""
    df = clean_bars(bars)
    date = df["dt"].dt.normalize().to_numpy()
    step = df["dt"].diff().dt.total_seconds().to_numpy()[1:]
    adjacent = (date[1:] == date[:-1]) & (step == np.nanmin(step[step > 0]))
    return corwin_schultz(df["high"].to_numpy(), df["low"].to_numpy(), adjacent)


# ---------------------------------------------------------------- simulator parameters
def solve_k_for_spread(target_spread: float, gamma: float, sigma: float, T: float = 1.0
                       ) -> float | None:
    """k such that the time-averaged AS quoted spread equals target_spread:
        gamma*sigma^2*T/2 + (2/gamma)*ln(1 + gamma/k) = target.
    Decreasing in k, found by bisection. None if the target is below the k -> inf limit
    gamma*sigma^2*T/2 (no k reproduces it at this gamma)."""
    floor = gamma * sigma**2 * T / 2
    if target_spread <= floor:
        return None
    f = lambda k: floor + (2.0 / gamma) * np.log1p(gamma / k) - target_spread
    lo, hi = 1e-6, 1e9
    for _ in range(200):
        mid = np.sqrt(lo * hi)
        lo, hi = (mid, hi) if f(mid) > 0 else (lo, mid)
    return float(np.sqrt(lo * hi))


def calibrated_params(s0: float, sigma_day: float, spread_rel: float,
                      reference: SimParams | None = None) -> tuple[SimParams, dict] | None:
    """SimParams at the data's price scale. CHOICES, not estimates:
      * s0, sigma: from the data.
      * gamma: scaled so the inventory skew per unit, gamma*sigma^2*T, relative to the
        spread target equals the reference (paper) setting. Without this, the paper's
        gamma = 0.1 would be wildly off at a different price scale.
      * k: chosen so the AS quoted spread matches `spread_rel * s0`.
      * A: left at the reference value (cannot be estimated from bars).
    Returns None if no k can match the spread."""
    ref = reference or SimParams()
    ref_spread = (ref.gamma * ref.sigma**2 * ref.T / 2
                  + (2 / ref.gamma) * np.log1p(ref.gamma / ref.k))
    target = spread_rel * s0
    ratio = ref.gamma * ref.sigma**2 * ref.T / ref_spread
    gamma = ratio * target / (sigma_day**2 * ref.T)
    k = solve_k_for_spread(target, gamma, sigma_day, ref.T)
    if k is None:
        return None
    p = replace(ref, s0=s0, sigma=sigma_day, gamma=gamma, k=k)
    return p, {"target_spread_price": target, "gamma_choice": gamma, "k_matched": k}


def dimensionless_scale(p: SimParams) -> dict:
    """Unit-free ratios that decide how the simulator behaves."""
    spread = float(np.mean(optimal_spread(p.gamma, p.sigma, p.k,
                                          np.linspace(0, p.T, 50))))
    return {"avg_AS_spread_price": spread,
            "avg_AS_spread_bps_of_price": 1e4 * spread / p.s0,
            "daily_move_over_spread": p.sigma * np.sqrt(p.T) / spread}
