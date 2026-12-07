import numpy as np

from mmsim.sim import SimParams, as_strategy, simulate, symmetric_strategy


def test_same_seed_is_deterministic():
    p = SimParams()
    a = simulate(p, as_strategy(p), 50, seed=3)
    b = simulate(p, as_strategy(p), 50, seed=3)
    assert np.array_equal(a.wealth, b.wealth)


def test_inventory_equals_buys_minus_sells_parity():
    # fills = buys + sells and inventory = buys - sells, so they share parity
    p = SimParams()
    r = simulate(p, as_strategy(p), 200, seed=1)
    assert np.all((r.n_fills - r.inventory) % 2 == 0)


def test_inventory_limit_is_respected():
    p = SimParams(q_max=3)
    r = simulate(p, symmetric_strategy(0.2), 300, seed=2)  # tight quotes -> many fills
    assert np.abs(r.inventory).max() <= 3
    assert r.inv_std_path.max() <= 3


def test_wide_quotes_mean_no_fills_and_zero_pnl():
    p = SimParams()
    r = simulate(p, symmetric_strategy(1e3), 50, seed=0)
    assert r.n_fills.sum() == 0
    assert np.all(r.wealth == 0.0)


def test_as_controls_inventory_better_than_symmetric_at_same_spread():
    p = SimParams()
    as_res = simulate(p, as_strategy(p), 1500, seed=0, record_trace=False)
    sym = simulate(p, symmetric_strategy(as_res.avg_spread / 2), 1500, seed=0,
                   record_trace=False)
    assert as_res.inventory.std() < sym.inventory.std()
    assert as_res.wealth.std() < sym.wealth.std()
