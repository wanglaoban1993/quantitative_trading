import numpy as np
import pytest

from mmsim.sim import SimParams, as_strategy, simulate, symmetric_strategy
from mmsim.sweep import best_gamma, certainty_equivalent, gamma_sweep


def _sym(p, n=2000, seed=0, half=0.75):
    return simulate(p, symmetric_strategy(half), n, seed, record_trace=False)


def test_params_validated():
    with pytest.raises(ValueError):
        SimParams(pi_informed=1.2)
    with pytest.raises(ValueError):
        SimParams(rho=0.4)
    with pytest.raises(ValueError):
        SimParams(horizon_steps=0)


def test_rho_is_irrelevant_without_informed_flow():
    a = _sym(SimParams(pi_informed=0.0, rho=1.0), n=200)
    b = _sym(SimParams(pi_informed=0.0, rho=0.5), n=200)
    assert np.array_equal(a.wealth, b.wealth)


def test_no_adverse_selection_without_informed_flow():
    assert abs(_sym(SimParams()).markout_per_fill) < 0.01


def test_informed_flow_gives_negative_markout():
    assert _sym(SimParams(pi_informed=0.5, rho=1.0)).markout_per_fill < -0.05


def test_coin_flip_signal_gives_no_adverse_selection():
    # rho = 0.5: informed traders know nothing, so fills carry no information
    assert abs(_sym(SimParams(pi_informed=0.5, rho=0.5)).markout_per_fill) < 0.01


def test_symmetric_wealth_falls_with_informed_share():
    w = [_sym(SimParams(pi_informed=pi)).wealth.mean() for pi in (0.0, 0.3, 0.6)]
    assert w[0] > w[1] > w[2]


def test_informed_share_changes_composition_not_volume():
    # first-order invariance; saturation of 1-exp(-lambda dt) allows a few percent
    f0 = _sym(SimParams(pi_informed=0.0), n=3000).n_fills.mean()
    f5 = _sym(SimParams(pi_informed=0.5, rho=0.5), n=3000).n_fills.mean()
    assert f5 == pytest.approx(f0, rel=0.05)


def test_certainty_equivalent_constant_and_normal():
    assert certainty_equivalent(np.full(100, 7.0), 0.1) == pytest.approx(7.0)
    w = np.random.default_rng(0).normal(10.0, 2.0, 400_000)
    assert certainty_equivalent(w, 0.1) == pytest.approx(10.0 - 0.1 * 4.0 / 2, abs=0.02)


def test_sweep_shape_and_best_gamma():
    grid = gamma_sweep(SimParams(), [0.0, 0.5], [0.05, 0.1, 0.2], 300, 0, 0.1)
    assert len(grid) == 6
    best = best_gamma(grid)
    assert len(best) == 2
    for pi, sub in grid.groupby("pi"):
        assert best.loc[best.pi == pi, "ce"].iloc[0] == sub["ce"].max()


def test_as_quotes_do_not_depend_on_informed_share():
    # the maker's formula is blind to pi: quoted spread is identical at the first step
    p0, p1 = SimParams(pi_informed=0.0), SimParams(pi_informed=0.8)
    r0 = simulate(p0, as_strategy(p0), 10, 0)
    r1 = simulate(p1, as_strategy(p1), 10, 0)
    assert r0.trace["bid"][0] == r1.trace["bid"][0]
    assert r0.trace["ask"][0] == r1.trace["ask"][0]
