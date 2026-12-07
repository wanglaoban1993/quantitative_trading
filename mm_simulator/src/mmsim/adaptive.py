"""A market maker that estimates the informed share from its own markouts and widens.

What the maker observes. A fill at step j reveals its markout (mid move over the next
`horizon_steps` steps, signed in the maker's favour) only at step j + horizon_steps.
The simulator hands over those matured markouts and nothing else, so the estimate is
causal and lags by the horizon.

Estimator. Informed flow costs the maker, per informed fill, on average
    c = (2*rho - 1) * sigma * sqrt(horizon * dt) * sqrt(2 / pi)        (informed_edge)
because an informed trader trades in the direction of a move whose absolute size has
mean sigma*sqrt(h*dt)*sqrt(2/pi) (half-normal), and is right with probability rho.
A share pi_hat of fills being informed gives a mean markout of about -pi_hat * c, hence
    pi_hat = clip(-m_hat / c, 0, 1),
with m_hat = (sum of matured markouts) / (matured fills + prior_count). The prior count
shrinks m_hat toward 0 (no adverse selection) when few fills have matured.

ASSUMPTIONS the maker is given: rho and horizon_steps (they enter c). It does not know pi.
The first-order relation ignores saturation of the fill probability and the way informed
fills concentrate on one side, so pi_hat is biased (low when pi is high); the study
reports that bias instead of correcting it.

Rule. Both quotes are pushed away from the mid by  theta * pi_hat * c, i.e. theta times
the estimated expected adverse-selection loss per fill (the Glosten-Milgrom break-even
widening at theta = 1), on top of the Avellaneda-Stoikov quotes and inventory skew.
"""
from __future__ import annotations

import numpy as np

from .model import as_quote_distances
from .sim import SimParams


def half_life_to_decay(half_life_steps: float | None) -> float:
    """Per-step multiplier so that a markout's weight halves after `half_life_steps`.
    None or inf means no forgetting (decay = 1, a plain cumulative estimate)."""
    if half_life_steps is None or np.isinf(half_life_steps):
        return 1.0
    return float(0.5 ** (1.0 / half_life_steps))


def informed_edge(p: SimParams) -> float:
    """Expected adverse-selection loss per informed fill, in price units."""
    return (2 * p.rho - 1) * p.sigma * np.sqrt(p.horizon_steps * p.dt) * np.sqrt(2 / np.pi)


def widened(quote_fn, w: float):
    """Static widening: push both quotes w further from the mid."""
    def fn(q, tau):
        bd, ad = quote_fn(q, tau)
        return bd + w, ad + w
    return fn


class MarkoutAdaptiveAS:
    """AS quotes + widening by theta * (estimated expected loss per fill)."""

    def __init__(self, p: SimParams, theta: float = 1.0, prior_count: float = 20.0,
                 decay: float = 1.0, keep_history: bool = False):
        self.p, self.theta, self.prior_count = p, theta, prior_count
        self.decay, self.keep_history = decay, keep_history
        self.c = informed_edge(p)
        self.reset(0)

    def reset(self, n_paths: int) -> None:
        self.markout_sum = np.zeros(n_paths)
        self.count = np.zeros(n_paths)
        self._pi_hat_mean: list[float] = []
        self._pi_hat_path0: list[float] = []
        self._pi_hat_hist: list[np.ndarray] = []
        self._addon_mean: list[float] = []

    def update(self, markout_sum: np.ndarray, count: np.ndarray) -> None:
        # exponential forgetting: older markouts and fills count for less. decay = 1
        # reproduces the plain cumulative estimate exactly.
        self.markout_sum = self.markout_sum * self.decay + markout_sum
        self.count = self.count * self.decay + count

    def pi_hat(self) -> np.ndarray:
        m_hat = self.markout_sum / (self.count + self.prior_count)
        return np.clip(-m_hat / self.c, 0.0, 1.0) if self.c > 0 else np.zeros_like(m_hat)

    def __call__(self, q, tau):
        bd, ad = as_quote_distances(q, self.p.gamma, self.p.sigma, self.p.k, tau)
        pi_hat = self.pi_hat()
        addon = self.theta * pi_hat * self.c
        self._pi_hat_mean.append(float(pi_hat.mean()))
        self._pi_hat_path0.append(float(pi_hat[0]))
        if self.keep_history:
            self._pi_hat_hist.append(pi_hat.copy())
        self._addon_mean.append(float(addon.mean()))
        return bd + addon, ad + addon

    def diagnostics(self) -> dict:
        d = {"pi_hat_final": self.pi_hat(),
             "pi_hat_mean_t": np.array(self._pi_hat_mean),
             "pi_hat_path0_t": np.array(self._pi_hat_path0),
             "mean_addon": float(np.mean(self._addon_mean))}
        if self.keep_history:
            d["pi_hat_hist"] = np.array(self._pi_hat_hist)  # (n_steps, n_paths)
        return d


class OracleTimingAS:
    """BENCHMARK ONLY. Widens by theta * pi_{t-lag} * c using the TRUE informed share,
    which the simulator reveals through peek_pi. No real maker can do this; it measures
    what knowing the regime would be worth.

    lag = 0: knows the regime right now. lag = horizon_steps: knows it exactly, but only
    as it was `horizon_steps` ago, the same delay a markout-based estimate suffers.
    Comparing the two isolates the cost of the DELAY from the cost of NOISE in the
    estimate."""

    def __init__(self, p: SimParams, theta: float = 1.0, lag: int = 0):
        self.p, self.theta, self.lag, self.c = p, theta, lag, informed_edge(p)
        self.reset(0)

    def reset(self, n_paths: int) -> None:
        self._hist: list[np.ndarray] = []

    def peek_pi(self, pi_t: np.ndarray) -> None:
        self._hist.append(pi_t)

    def __call__(self, q, tau):
        bd, ad = as_quote_distances(q, self.p.gamma, self.p.sigma, self.p.k, tau)
        pi_seen = self._hist[max(len(self._hist) - 1 - self.lag, 0)]
        addon = self.theta * pi_seen * self.c
        return bd + addon, ad + addon
