"""Compare Energy-Charts and ENTSO-E data stored in the same DuckDB."""
from __future__ import annotations

import numpy as np
import pandas as pd

A, B = "energy_charts", "entsoe"


def compare_prices(a: pd.DataFrame, b: pd.DataFrame, tol: float = 0.01) -> dict:
    """a, b: columns ts_utc, price_eur_mwh. Join on timestamp; report agreement and the worst offenders."""
    j = a.merge(b, on="ts_utc", suffixes=("_a", "_b")).dropna()
    if j.empty:
        return {"n": 0}
    j["diff"] = j["price_eur_mwh_a"] - j["price_eur_mwh_b"]
    only_a, only_b = len(a) - len(j), len(b) - len(j)
    worst = j.reindex(j["diff"].abs().sort_values(ascending=False).index).head(5)
    return {
        "n": len(j), "only_in_a": only_a, "only_in_b": only_b,
        "share_diff_gt_tol": float((j["diff"].abs() > tol).mean()),
        "max_abs_diff": float(j["diff"].abs().max()),
        "mean_a": float(j["price_eur_mwh_a"].mean()), "mean_b": float(j["price_eur_mwh_b"].mean()),
        "worst": worst[["ts_utc", "price_eur_mwh_a", "price_eur_mwh_b"]],
    }


def compare_series(a: pd.DataFrame, b: pd.DataFrame) -> dict:
    """a, b: columns ts_utc, mw. Level ratio, correlation and relative MAE on the common index."""
    j = a.merge(b, on="ts_utc", suffixes=("_a", "_b")).dropna()
    if j.empty or j["mw_b"].mean() == 0:
        return {"n": 0}
    return {
        "n": len(j),
        "mean_ratio_a_over_b": float(j["mw_a"].mean() / j["mw_b"].mean()),
        "corr": float(j["mw_a"].corr(j["mw_b"])),
        "rel_mae": float((j["mw_a"] - j["mw_b"]).abs().mean() / j["mw_b"].mean()),
    }


def _hourly(df: pd.DataFrame, col: str) -> pd.DataFrame:
    """Average to hourly so 60- and 15-minute data compare on one grid."""
    s = df.set_index(pd.to_datetime(df["ts_utc"], utc=True))[col].resample("1h").mean()
    return s.rename(col).reset_index().dropna()


def run(con) -> str:
    lines = ["# Cross-check: Energy-Charts vs ENTSO-E (DE-LU)", ""]
    q = "SELECT ts_utc, price_eur_mwh FROM day_ahead_price WHERE source=? ORDER BY ts_utc"
    pa, pb = con.execute(q, [A]).df(), con.execute(q, [B]).df()
    if pb.empty:
        return "No ENTSO-E data in the database. Run: python -m depower.cli ingest --source entsoe"

    r = compare_prices(pa, pb)
    lines += ["## Day-ahead price (native resolution, joined on timestamp)",
              f"- compared points: {r['n']:,}  (only in Energy-Charts: {r['only_in_a']:,}, only in ENTSO-E: {r['only_in_b']:,})",
              f"- share differing by more than 0.01 EUR/MWh: {r['share_diff_gt_tol']:.2%}",
              f"- max absolute difference: {r['max_abs_diff']:.2f} EUR/MWh",
              f"- mean price: Energy-Charts {r['mean_a']:.2f}, ENTSO-E {r['mean_b']:.2f}", ""]
    if r["max_abs_diff"] > 0.01:
        lines += ["Largest differences:", "```", r["worst"].to_string(index=False), "```", ""]

    # monthly means side by side, for the sanity check of unusual price levels
    m = lambda d, n: d.set_index(pd.to_datetime(d["ts_utc"], utc=True))["price_eur_mwh"].resample("MS").mean().rename(n)
    monthly = pd.concat([m(pa, "energy_charts"), m(pb, "entsoe")], axis=1).tail(14).round(1)
    monthly.index = monthly.index.strftime("%Y-%m")
    lines += ["## Monthly mean price, last 14 months (EUR/MWh)", "```", monthly.to_string(), "```", ""]

    g = "SELECT ts_utc, mw FROM generation WHERE source=? AND psr=? AND kind=? ORDER BY ts_utc"
    lines += ["## Generation / forecast (hourly means; ratio = Energy-Charts / ENTSO-E)",
              "| series | kind | points | mean ratio | corr | rel. MAE |", "|---|---|---|---|---|---|"]
    for psr in ("solar", "wind_onshore", "wind_offshore"):
        for kind in ("actual", "forecast"):
            ga = _hourly(con.execute(g, [A, psr, kind]).df(), "mw")
            gb = _hourly(con.execute(g, [B, psr, kind]).df(), "mw")
            c = compare_series(ga, gb)
            if c["n"]:
                lines.append(f"| {psr} | {kind} | {c['n']:,} | {c['mean_ratio_a_over_b']:.3f} | {c['corr']:.4f} | {c['rel_mae']:.2%} |")
            else:
                lines.append(f"| {psr} | {kind} | 0 | - | - | - |")
    lines += ["", "Interpretation: a ratio near 1 and correlation near 1 mean the sources agree. Systematic ratio != 1 "
              "usually reflects definition differences (e.g. net public vs aggregated generation), not errors."]
    return "\n".join(lines)
