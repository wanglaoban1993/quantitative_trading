"""Closed-form Avellaneda-Stoikov (2008) quotes.

Notation (paper):
    s      mid price
    q      signed inventory (units)
    gamma  risk aversion
    sigma  mid-price volatility (arithmetic Brownian motion, price units / sqrt(time))
    k      decay of fill intensity with quote distance: lambda(d) = A * exp(-k d)
    tau    time remaining, T - t

reservation price  r = s - q * gamma * sigma^2 * tau
optimal full spread  delta = gamma * sigma^2 * tau + (2 / gamma) * ln(1 + gamma / k)
"""
from __future__ import annotations

import numpy as np


def reservation_price(s, q, gamma: float, sigma: float, tau):
    return s - q * gamma * sigma**2 * tau


def optimal_spread(gamma: float, sigma: float, k: float, tau):
    return gamma * sigma**2 * tau + (2.0 / gamma) * np.log1p(gamma / k)


def as_quote_distances(q, gamma: float, sigma: float, k: float, tau):
    """Distances (bid_dist, ask_dist) of the bid/ask from the *mid* price.

    bid = s - bid_dist, ask = s + ask_dist. Long inventory (q > 0) pushes both
    quotes down: the bid moves away from mid, the ask moves toward it.
    Distances are clipped at 0 so the maker never quotes through the mid.
    """
    half = 0.5 * optimal_spread(gamma, sigma, k, tau)
    skew = q * gamma * sigma**2 * tau  # = s - r
    bid_dist = np.maximum(half + skew, 0.0)
    ask_dist = np.maximum(half - skew, 0.0)
    return bid_dist, ask_dist


def symmetric_quote_distances(q, half_spread: float):
    """Baseline: fixed half-spread each side, ignores inventory."""
    d = np.full_like(np.asarray(q, dtype=float), half_spread)
    return d, d.copy()
