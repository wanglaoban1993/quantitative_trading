"""Discrete-time simulation of a single market maker.

Market model (Avellaneda-Stoikov, plus optional informed flow):
  * mid price: arithmetic Brownian motion, dS = sigma dW
  * a quote at distance d from mid faces total order-arrival intensity
    lambda(d) = A exp(-k d) per side; per step the fill probability is
    1 - exp(-lambda dt). Bid and ask can both fill in the same step (one unit each).
  * wealth at T = cash + q * S_T (inventory marked to the final mid).

Informed flow (pi_informed > 0): a fraction pi of order flow comes from traders who
know the sign of the mid-price change over the next `horizon_steps` steps.
  * uninformed flow: intensity (1 - pi) * A exp(-k d) on each side, independent of price
  * informed flow:   intensity 2 * pi * A exp(-k d) on ONE side per step: buys if their
    signal says "up", sells if "down". The signal is correct with probability rho
    (rho = 1 perfect foresight, rho = 0.5 no information).
  The factor 2 keeps the *average* total intensity per side at A exp(-k d) for every pi,
  so changing pi changes the composition of flow, not (to first order) its volume. The
  per-step fill probability 1 - exp(-lambda dt) saturates slightly, so realised volume
  falls by a few percent at high pi; the change in profit is dominated by adverse
  selection, not by volume.

Regime switching (p.regime): pi follows a two-state Markov chain (RegimeParams), the same
for every strategy under a given seed.

Still not modelled: queue position, fees, latency, informed flow that the maker can
detect or react to.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable

import numpy as np

from .model import as_quote_distances, symmetric_quote_distances


@dataclass(frozen=True)
class RegimeParams:
    """Two-state Markov switching of the informed share: calm (pi_low) <-> toxic (pi_high).

    Each step a calm path turns toxic with probability p_enter, a toxic path turns calm
    with probability p_exit. Mean toxic duration is 1/p_exit steps, mean calm duration
    1/p_enter. Paths start from the stationary distribution.
    """
    pi_low: float = 0.1
    pi_high: float = 0.8
    p_enter: float = 1 / 120
    p_exit: float = 1 / 40

    def __post_init__(self) -> None:
        for name in ("pi_low", "pi_high"):
            if not 0.0 <= getattr(self, name) <= 1.0:
                raise ValueError(f"{name} must be in [0, 1]")
        for name in ("p_enter", "p_exit"):
            if not 0.0 <= getattr(self, name) <= 1.0:
                raise ValueError(f"{name} must be in [0, 1]")
        if self.p_enter + self.p_exit <= 0:
            raise ValueError("p_enter + p_exit must be > 0")

    @property
    def toxic_fraction(self) -> float:
        return self.p_enter / (self.p_enter + self.p_exit)

    @property
    def mean_pi(self) -> float:
        f = self.toxic_fraction
        return f * self.pi_high + (1 - f) * self.pi_low

    @classmethod
    def from_duration(cls, toxic_duration: float, toxic_fraction: float = 0.25,
                      pi_low: float = 0.1, pi_high: float = 0.8) -> "RegimeParams":
        """Regime with the given mean toxic duration (steps) and long-run toxic fraction."""
        p_exit = 1.0 / toxic_duration
        p_enter = toxic_fraction * p_exit / (1.0 - toxic_fraction)
        return cls(pi_low, pi_high, p_enter, p_exit)


@dataclass(frozen=True)
class SimParams:
    s0: float = 100.0
    sigma: float = 2.0
    T: float = 1.0
    dt: float = 0.005
    gamma: float = 0.1
    k: float = 1.5
    A: float = 140.0
    q_max: int | None = None      # |inventory| limit; None = unlimited
    pi_informed: float = 0.0      # fraction of order flow that is informed, in [0, 1]
    rho: float = 1.0              # P(informed signal is correct), in [0.5, 1]
    horizon_steps: int = 10       # how far ahead the informed traders see
    regime: RegimeParams | None = None  # if set, time-varying pi; pi_informed is ignored

    def __post_init__(self) -> None:
        if not 0.0 <= self.pi_informed <= 1.0:
            raise ValueError("pi_informed must be in [0, 1]")
        if not 0.5 <= self.rho <= 1.0:
            raise ValueError("rho must be in [0.5, 1]")
        if self.horizon_steps < 1:
            raise ValueError("horizon_steps must be >= 1")

    @property
    def n_steps(self) -> int:
        return int(round(self.T / self.dt))


@dataclass
class SimResult:
    wealth: np.ndarray        # (n_paths,) final cash + q * S_T
    inventory: np.ndarray     # (n_paths,) final inventory
    n_fills: np.ndarray       # (n_paths,) total fills
    inv_std_path: np.ndarray  # (n_paths,) std of inventory over time, per path
    avg_spread: float         # mean quoted full spread over all steps and paths
    trace: dict = field(default_factory=dict)  # path 0: t, mid, q, bid, ask
    # Mean signed mid move over the next `horizon_steps` after a fill, in the maker's
    # favour (buy fill: S[i+h]-S[i]; sell fill: S[i]-S[i+h]). About 0 without informed
    # flow, negative under adverse selection.
    markout_per_fill: float = 0.0
    # Whatever the strategy chooses to report via `diagnostics()` (see adaptive.py).
    diagnostics: dict = field(default_factory=dict)
    # (n_steps, n_paths) informed share in force at each step; None without a regime
    # (then it is the constant pi_informed).
    pi_true: np.ndarray | None = None


QuoteFn = Callable[[np.ndarray, float], tuple[np.ndarray, np.ndarray]]
# A quote function is called as quote_fn(q, tau) -> (bid_dist, ask_dist). It may also be a
# stateful object with any of these optional hooks (duck-typed):
#   reset(n_paths)                  before the first step
#   update(markout_sum, count)      each step, BEFORE quoting, with the markouts of the fills
#                                   from `horizon_steps` ago (per-path arrays). Those fills
#                                   have just become observable; nothing later is revealed.
#   peek_pi(pi_t)                   ORACLES ONLY: the true informed share now, per path
#   diagnostics() -> dict           after the last step


def as_strategy(p: SimParams) -> QuoteFn:
    return lambda q, tau: as_quote_distances(q, p.gamma, p.sigma, p.k, tau)


def symmetric_strategy(half_spread: float) -> QuoteFn:
    return lambda q, tau: symmetric_quote_distances(q, half_spread)


def simulate(p: SimParams, quote_fn: QuoteFn, n_paths: int, seed: int = 0,
             record_trace: bool = True) -> SimResult:
    """Run n_paths independent paths. The same seed gives the same price paths
    and the same uniform draws, so strategies are compared on common random numbers.
    The informed-signal draws come last, so pi_informed = 0 reproduces the
    pure Avellaneda-Stoikov random stream."""
    rng = np.random.default_rng(seed)
    n = p.n_steps
    shocks = rng.standard_normal((n, n_paths))
    u_bid = rng.random((n, n_paths))
    u_ask = rng.random((n, n_paths))
    u_correct = rng.random((n, n_paths))
    pi_grid = None
    if p.regime is not None:
        r = p.regime
        u_regime = rng.random((n + 1, n_paths))  # drawn last: other streams unchanged
        toxic = u_regime[0] < r.toxic_fraction
        toxic_hist = np.empty((n, n_paths), dtype=bool)
        for i in range(n):
            toxic_hist[i] = toxic
            u = u_regime[i + 1]
            toxic = np.where(toxic, u >= r.p_exit, u < r.p_enter)
        pi_grid = np.where(toxic_hist, r.pi_high, r.pi_low)

    # Whole price path up front: the informed traders need to look ahead.
    steps = np.vstack([np.full((1, n_paths), p.s0), p.sigma * np.sqrt(p.dt) * shocks])
    path = np.cumsum(steps, axis=0)                       # (n+1, n_paths), path[0] = s0
    ahead = np.minimum(np.arange(n) + p.horizon_steps, n)
    future_move = path[ahead] - path[:n]                  # (n, n_paths)
    informed_buys = (future_move > 0) == (u_correct < p.rho)  # signal says "up"

    reset = getattr(quote_fn, "reset", None)
    update = getattr(quote_fn, "update", None)
    peek_pi = getattr(quote_fn, "peek_pi", None)
    if reset is not None:
        reset(n_paths)
    if update is not None:
        buy_hist = np.zeros((n, n_paths), dtype=np.int8)
        sell_hist = np.zeros((n, n_paths), dtype=np.int8)

    q = np.zeros(n_paths, dtype=int)
    cash = np.zeros(n_paths)
    fills = np.zeros(n_paths, dtype=int)
    q_sum = np.zeros(n_paths)
    q_sq_sum = np.zeros(n_paths)
    spread_sum = 0.0
    markout_sum = 0.0
    trace = ({"t": [], "mid": [], "q": [], "bid": [], "ask": [], "pi": []}
             if record_trace else {})

    for i in range(n):
        s = path[i]
        tau = p.T - i * p.dt
        if update is not None and i >= p.horizon_steps:
            j = i - p.horizon_steps  # fills at step j reveal their markout now: path[i] is known
            net = buy_hist[j].astype(int) - sell_hist[j].astype(int)
            count = buy_hist[j].astype(int) + sell_hist[j].astype(int)
            update(net * (path[i] - path[j]), count)
        pi_i = p.pi_informed if pi_grid is None else pi_grid[i]
        if peek_pi is not None:
            peek_pi(np.broadcast_to(pi_i, (n_paths,)).copy())
        bd, ad = quote_fn(q.astype(float), tau)
        bid, ask = s - bd, s + ad
        spread_sum += float(np.mean(bd + ad))

        base_bid = p.A * np.exp(-p.k * bd)
        base_ask = p.A * np.exp(-p.k * ad)
        # We buy (bid hit) from sellers; we sell (ask lifted) to buyers.
        lam_bid = (1 - pi_i) * base_bid + np.where(
            informed_buys[i], 0.0, 2 * pi_i * base_bid)
        lam_ask = (1 - pi_i) * base_ask + np.where(
            informed_buys[i], 2 * pi_i * base_ask, 0.0)
        hit_bid = u_bid[i] < 1.0 - np.exp(-lam_bid * p.dt)
        hit_ask = u_ask[i] < 1.0 - np.exp(-lam_ask * p.dt)
        if p.q_max is not None:
            hit_bid &= q < p.q_max
            hit_ask &= q > -p.q_max

        if update is not None:
            buy_hist[i] = hit_bid
            sell_hist[i] = hit_ask
        cash += np.where(hit_ask, ask, 0.0) - np.where(hit_bid, bid, 0.0)
        q = q + hit_bid.astype(int) - hit_ask.astype(int)
        fills += hit_bid.astype(int) + hit_ask.astype(int)
        markout_sum += float(np.sum(future_move[i] * (hit_bid.astype(int) - hit_ask.astype(int))))
        q_sum += q
        q_sq_sum += q.astype(float) ** 2

        if record_trace:
            trace["t"].append(i * p.dt)
            trace["mid"].append(s[0]); trace["q"].append(q[0])
            trace["bid"].append(bid[0]); trace["ask"].append(ask[0])
            trace["pi"].append(float(np.broadcast_to(pi_i, (n_paths,))[0]))

    wealth = cash + q * path[n]
    mean_q = q_sum / n
    inv_std = np.sqrt(np.maximum(q_sq_sum / n - mean_q**2, 0.0))
    total_fills = fills.sum()
    return SimResult(wealth, q, fills, inv_std, spread_sum / n,
                     {key: np.array(v) for key, v in trace.items()},
                     markout_sum / total_fills if total_fills else 0.0,
                     getattr(quote_fn, "diagnostics", lambda: {})(), pi_grid)
