"""Single-day battery dispatch as a linear program (scipy HiGHS).

Decision variables per step t: charge c_t [MW], discharge d_t [MW], state of charge s_t [MWh].
maximise   sum_t price_t * (d_t - c_t) * dt
subject to s_{t+1} = s_t + eta_c * c_t * dt - d_t * dt / eta_d
           0 <= c_t, d_t <= power_mw ;  0 <= s_t <= energy_mwh
           s_0 = s_T = soc_init * energy_mwh (battery ends the day as it started)
           sum_t d_t * dt <= max_cycles * energy_mwh   (throughput / degradation limit)
No binary variable is needed to forbid simultaneous charging and discharging: with
eta < 1 doing both only burns energy, so it is never optimal. This holds when prices are
not extremely negative combined with free curtailment; revisit if you add other revenue.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy.optimize import linprog


@dataclass(frozen=True)
class Battery:
    power_mw: float = 10.0
    energy_mwh: float = 20.0
    round_trip_eff: float = 0.90
    max_cycles_per_day: float = 1.0  # full-equivalent discharge cycles
    soc_init: float = 0.5  # fraction of energy_mwh

    @property
    def eta(self) -> float:
        return self.round_trip_eff ** 0.5  # symmetric charge / discharge efficiency


def optimize_day(prices: np.ndarray, dt_hours: float, bat: Battery) -> dict:
    """Return optimal dispatch for the given price vector (EUR/MWh)."""
    p = np.asarray(prices, dtype=float)
    n = len(p)
    # variable layout: [c_0..c_{n-1}, d_0..d_{n-1}, s_1..s_{n}]  (s_0 is fixed)
    nv = 3 * n
    cost = np.concatenate([p * dt_hours, -p * dt_hours, np.zeros(n)])  # minimise -revenue

    # SoC dynamics: s_{t+1} - s_t - eta*dt*c_t + dt/eta*d_t = 0
    a_eq = np.zeros((n, nv))
    b_eq = np.zeros(n)
    s0 = bat.soc_init * bat.energy_mwh
    for t in range(n):
        a_eq[t, t] = -bat.eta * dt_hours
        a_eq[t, n + t] = dt_hours / bat.eta
        a_eq[t, 2 * n + t] = 1.0
        if t > 0:
            a_eq[t, 2 * n + t - 1] = -1.0
        else:
            b_eq[t] = s0

    # throughput limit
    a_ub = np.zeros((1, nv))
    a_ub[0, n : 2 * n] = dt_hours
    b_ub = [bat.max_cycles_per_day * bat.energy_mwh]

    bounds = (
        [(0, bat.power_mw)] * n
        + [(0, bat.power_mw)] * n
        + [(0, bat.energy_mwh)] * (n - 1)
        + [(s0, s0)]  # terminal SoC = initial SoC
    )
    res = linprog(cost, A_ub=a_ub, b_ub=b_ub, A_eq=a_eq, b_eq=b_eq, bounds=bounds, method="highs")
    if not res.success:
        raise RuntimeError(f"LP failed: {res.message}")
    c, d, s = res.x[:n], res.x[n : 2 * n], res.x[2 * n :]
    return {"charge_mw": c, "discharge_mw": d, "soc_mwh": s, "revenue_eur": float(-res.fun)}


def revenue(dispatch: dict, actual_prices: np.ndarray, dt_hours: float) -> float:
    """Value a dispatch plan at actual prices (used when the plan was built on forecasts)."""
    net = dispatch["discharge_mw"] - dispatch["charge_mw"]
    return float(np.sum(net * np.asarray(actual_prices) * dt_hours))
