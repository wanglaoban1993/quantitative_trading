"""Turn price forecasts into battery dispatch and compare strategies on identical days."""
from __future__ import annotations

import numpy as np
import pandas as pd

from ..battery.optimizer import Battery, optimize_day, revenue


def _full_days(df: pd.DataFrame) -> dict:
    """day -> (index, actual prices) for days with 23-25 complete hourly prices."""
    days = {}
    for day, g in df.dropna(subset=["price"]).groupby(df["day"].dt.date):
        if 23 <= len(g) <= 25:
            days[day] = (g.index, g["price"].to_numpy())
    return days


def common_days(df: pd.DataFrame, preds: dict[str, pd.Series]) -> dict:
    """Days where the actual price and every strategy's forecast are complete (no NaN, same length)."""
    out = {}
    for day, (idx, p) in _full_days(df).items():
        vecs = {}
        for name, ps in preds.items():
            v = ps.reindex(idx).to_numpy()
            if len(v) != len(p) or np.isnan(v).any():
                break
            vecs[name] = v
        else:
            out[day] = (idx, p, vecs)
    return out


def evaluate(df: pd.DataFrame, preds: dict[str, pd.Series], bat: Battery) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return (daily revenue per strategy incl. 'perfect', row-level actual vs forecasts) on common days."""
    rev_rows, pt_rows = [], []
    for day, (idx, p, vecs) in common_days(df, preds).items():
        row = {"day": day, "perfect": optimize_day(p, 1.0, bat)["revenue_eur"]}
        for name, v in vecs.items():
            row[name] = revenue(optimize_day(v, 1.0, bat), p, 1.0)
        rev_rows.append(row)
        pt = pd.DataFrame(vecs, index=idx).assign(actual=p, day=day)
        pt_rows.append(pt)
    if not rev_rows:
        return pd.DataFrame(), pd.DataFrame()
    return pd.DataFrame(rev_rows).set_index("day"), pd.concat(pt_rows)


def accuracy(points: pd.DataFrame, names: list[str]) -> pd.DataFrame:
    """Hourly MAE / RMSE, and 'shape MAE': error after removing each day's mean (what arbitrage actually uses)."""
    rows = []
    day_mean_actual = points.groupby("day")["actual"].transform("mean")
    for n in names:
        err = points[n] - points["actual"]
        shape_err = (points[n] - points.groupby("day")[n].transform("mean")) - (points["actual"] - day_mean_actual)
        rows.append({"strategy": n, "mae": err.abs().mean(), "rmse": float(np.sqrt((err ** 2).mean())),
                     "shape_mae": shape_err.abs().mean()})
    return pd.DataFrame(rows).set_index("strategy")


def summarise_periods(rev: pd.DataFrame, power_mw: float, last_year_split: bool = True) -> pd.DataFrame:
    """k EUR/MW/year and share of perfect foresight, per calendar year (+ split of the latest year at 1 Oct)."""
    r = rev.copy()
    r.index = pd.to_datetime(r.index)
    names = [c for c in r.columns if c != "perfect"]
    periods = {str(y): r[r.index.year == y] for y in sorted(set(r.index.year))}
    if last_year_split:
        y = r.index.max().year
        periods[f"{y} Jan-Sep"] = r[(r.index.year == y) & (r.index.month < 10)]
        periods[f"{y} Oct-"] = r[(r.index.year == y) & (r.index.month >= 10)]
    periods["all"] = r
    rows = []
    for label, g in periods.items():
        if g.empty:
            continue
        row = {"period": label, "days": len(g), "perfect_k": g["perfect"].mean() * 365 / power_mw / 1e3}
        for n in names:
            row[f"{n}_k"] = g[n].mean() * 365 / power_mw / 1e3
            row[f"{n}_share"] = g[n].sum() / g["perfect"].sum()
        rows.append(row)
    return pd.DataFrame(rows).set_index("period")


def paired_block_bootstrap(a: pd.Series, b: pd.Series, block: int = 7, n_boot: int = 2000, seed: int = 0) -> dict:
    """Mean of (a - b) per day with a 95 % interval from a moving-block bootstrap over days.

    Blocks of consecutive days keep the autocorrelation of daily revenues, which a plain bootstrap would ignore.
    """
    d = (a - b).dropna().to_numpy()
    n = len(d)
    rng = np.random.default_rng(seed)
    n_blocks = int(np.ceil(n / block))
    means = np.empty(n_boot)
    for i in range(n_boot):
        starts = rng.integers(0, n - block + 1, n_blocks)
        means[i] = np.concatenate([d[s:s + block] for s in starts])[:n].mean()
    lo, hi = np.percentile(means, [2.5, 97.5])
    return {"mean": float(d.mean()), "lo": float(lo), "hi": float(hi), "n": n}
