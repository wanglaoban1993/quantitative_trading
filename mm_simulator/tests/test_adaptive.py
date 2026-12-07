from dataclasses import replace

import numpy as np
import pytest

from mmsim.adaptive import MarkoutAdaptiveAS, informed_edge, widened
from mmsim.model import as_quote_distances
from mmsim.sim import SimParams, as_strategy, simulate, symmetric_strategy


def test_informed_edge_hand_computed():
    # sigma=2, h=10, dt=0.005, rho=1: 2 * sqrt(0.05) * sqrt(2/pi)
    assert informed_edge(SimParams()) == pytest.approx(0.356825, rel=1e-5)


def test_informed_edge_matches_markout_when_all_flow_is_informed():
    # pi=1, rho=1: every fill is informed, so markout per fill is about -c
    r = simulate(SimParams(pi_informed=1.0), symmetric_strategy(0.75), 3000, 0,
                 record_trace=False)
    assert r.markout_per_fill == pytest.approx(-informed_edge(SimParams()), rel=0.05)


def test_informed_edge_zero_for_coin_flip_signal():
    assert informed_edge(SimParams(rho=0.5)) == 0.0


def test_widened_adds_exactly_w_to_both_sides():
    p = SimParams()
    b0, a0 = as_strategy(p)(np.array([1.0]), 0.5)
    b1, a1 = widened(as_strategy(p), 0.1)(np.array([1.0]), 0.5)
    assert b1 == pytest.approx(b0 + 0.1) and a1 == pytest.approx(a0 + 0.1)


def test_theta_zero_reproduces_plain_as_exactly():
    p = replace(SimParams(gamma=0.03), pi_informed=0.4)
    a = simulate(p, as_strategy(p), 300, 0, record_trace=False)
    b = simulate(p, MarkoutAdaptiveAS(p, theta=0.0), 300, 0, record_trace=False)
    assert np.array_equal(a.wealth, b.wealth)


class _Recorder:
    """Quotes constant distances and records what the simulator tells it, and when."""
    def __init__(self):
        self.calls = 0
        self.first_update_step = None
        self.matured_count = 0
        self.total_count_seen = 0

    def reset(self, n_paths):
        self.calls = 0

    def update(self, markout_sum, count):
        if count.sum() > 0 and self.first_update_step is None:
            self.first_update_step = self.calls  # update runs before this step's quotes
        self.matured_count += int(count.sum())

    def __call__(self, q, tau):
        self.calls += 1
        return np.full(q.shape, 0.3), np.full(q.shape, 0.3)


def test_markouts_are_revealed_only_after_the_horizon():
    p = SimParams(horizon_steps=10)
    rec = _Recorder()
    r = simulate(p, rec, 200, 0, record_trace=False)
    assert rec.first_update_step is not None and rec.first_update_step >= p.horizon_steps
    # fills in the last `horizon` steps never mature, so the maker sees at most all fills
    assert rec.matured_count <= int(r.n_fills.sum())


def test_informed_flow_raises_estimate_monotonically_and_clean_flow_stays_low():
    est = []
    for pi in (0.0, 0.4, 0.8):
        p = replace(SimParams(gamma=0.03), pi_informed=pi)
        s = MarkoutAdaptiveAS(p)
        r = simulate(p, s, 2000, 0, record_trace=False)
        est.append(r.diagnostics["pi_hat_final"].mean())
    assert est[0] < 0.1 < est[1] < est[2] <= 1.0


def test_adaptive_widens_more_when_flow_is_more_informed():
    spreads = []
    for pi in (0.0, 0.8):
        p = replace(SimParams(gamma=0.03), pi_informed=pi)
        spreads.append(simulate(p, MarkoutAdaptiveAS(p, 2.0), 2000, 0,
                                record_trace=False).avg_spread)
    assert spreads[1] > spreads[0]


def test_widening_does_not_depend_on_assumed_rho_while_estimate_is_unclipped():
    # addon = theta * pi_hat * c = theta * (-m_hat): c cancels, so a wrong belief about
    # rho changes pi_hat as a number but not the quotes, on every path where pi_hat < 1.
    # A path whose pi_hat reaches the cap of 1 under the smaller c can differ, so require
    # near-total (not total) agreement.
    world = replace(SimParams(gamma=0.03), pi_informed=0.2)
    a = simulate(world, MarkoutAdaptiveAS(world, 1.0), 500, 0, record_trace=False)
    b = simulate(world, MarkoutAdaptiveAS(replace(world, rho=0.8), 1.0), 500, 0,
                 record_trace=False)
    assert np.isclose(a.wealth, b.wealth).mean() >= 0.99
    assert abs(a.wealth.mean() - b.wealth.mean()) < 0.05
    assert b.diagnostics["pi_hat_final"].mean() > a.diagnostics["pi_hat_final"].mean()
