from __future__ import annotations

import pandas as pd

from .sim import SimResult


def summarize(results: dict[str, SimResult]) -> pd.DataFrame:
    rows = {}
    for name, r in results.items():
        rows[name] = {
            "mean_wealth": r.wealth.mean(),
            "std_wealth": r.wealth.std(ddof=1),
            "mean_over_std": r.wealth.mean() / r.wealth.std(ddof=1),
            "mean_final_inventory": r.inventory.mean(),
            "std_final_inventory": r.inventory.std(ddof=1),
            "mean_inventory_std_over_time": r.inv_std_path.mean(),
            "mean_fills": r.n_fills.mean(),
            "avg_quoted_spread": r.avg_spread,
        }
    return pd.DataFrame(rows).T
