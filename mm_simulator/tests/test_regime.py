from dataclasses import replace

import numpy as np
import pytest

from mmsim.adaptive import MarkoutAdaptiveAS, OracleTimingAS, half_life_to_decay
from mmsim.sim import RegimeParams, SimParams, as_strategy, simulate, symmetric_strategy


def test_regime_params_validated():
    with pytest.raises(ValueError):
        RegimeParams(pi_high=1.5)
    with pytest.raises(ValueError):
        RegimeParams(p_enter=-0.1)
    with pytest.raises(ValueError):
        RegimeParams(p_enter=0.0, p_exit=0.0)


def test_from_duration_gives_requested_duration_and_fraction():
    r = RegimeParams.from_duration(40, toxic_fraction=0.25)
    assert 1 / r.p_exit == pytest.approx(40)
    assert r.toxic_fraction == pytest.approx(0.25)
    assert r.mean_pi == pytest.approx(0.25 * r.pi_high + 0.75 * r.pi_low)


def test_simulated_regime_matches_stationary_fraction_and_duration():
    r = RegimeParams.from_duration(40, toxic_fraction=0.25)
    p = replace(SimParams(), regime=r)
    res = simulate(p, symmetric_strategy(0.75), 4000, 0, record_trace=False)
    toxic = res.pi_true == r.pi_high
    assert toxic.mean() == pytest.approx(0.25, abs=0.02)
    # mean run length of toxic episodes (episodes already running at step 0 are censored
    # on the left and the horizon censors on the right; allow generous slack)
    flips_out = (toxic[:-1] & ~toxic[1:]).sum()
    assert toxic[:-1].sum() / flips_out == pytest.approx(40, rel=0.25)


def test_no_regime_leaves_streams_and_results_unchanged():
    # Drawing the regime stream last must not disturb the existing streams.
    p = SimParams()
    base = simulate(p, as_strategy(p), 200, 5, record_trace=False)
    again = simulate(replace(p, regime=None), as_strategy(p), 200, 5, record_trace=False)
    assert np.array_equal(base.wealth, again.wealth)
    assert base.pi_true is None


def test_degenerate_regime_equals_constant_pi():
    # pi_low == pi_high: the chain is irrelevant and results equal a constant pi
    r = RegimeParams(pi_low=0.4, pi_high=0.4)
    const = simulate(SimParams(pi_informed=0.4), symmetric_strategy(0.75), 300, 2,
                     record_trace=False)
    reg = simulate(replace(SimParams(), regime=r), symmetric_strategy(0.75), 300, 2,
                   record_trace=False)
    assert np.array_equal(const.wealth, reg.wealth)


def test_toxic_periods_cost_more_than_calm_periods():
    # same strategy and seed: more time in the toxic state, lower wealth
    low = replace(SimParams(), regime=RegimeParams.from_duration(40, 0.1))
    high = replace(SimParams(), regime=RegimeParams.from_duration(40, 0.6))
    w_low = simulate(low, symmetric_strategy(0.75), 2000, 0, record_trace=False).wealth.mean()
    w_high = simulate(high, symmetric_strategy(0.75), 2000, 0, record_trace=False).wealth.mean()
    assert w_low > w_high


def test_half_life_to_decay():
    assert half_life_to_decay(None) == 1.0
    assert half_life_to_decay(float("inf")) == 1.0
    assert half_life_to_decay(10) ** 10 == pytest.approx(0.5)


def test_decay_one_is_exactly_the_cumulative_estimate():
    p = replace(SimParams(gamma=0.03), regime=RegimeParams.from_duration(40))
    a = simulate(p, MarkoutAdaptiveAS(p, 2.0), 200, 0, record_trace=False)
    b = simulate(p, MarkoutAdaptiveAS(p, 2.0, decay=1.0), 200, 0, record_trace=False)
    assert np.array_equal(a.wealth, b.wealth)


def test_forgetting_makes_estimate_react_faster_to_regime_change():
    # after a switch the old evidence fades: with forgetting the estimate is more
    # responsive, i.e. more correlated with the true current pi
    p = replace(SimParams(gamma=0.03), regime=RegimeParams.from_duration(80))
    corrs = []
    for decay in (1.0, half_life_to_decay(40)):
        s = MarkoutAdaptiveAS(p, 2.0, decay=decay, keep_history=True)
        r = simulate(p, s, 2000, 0, record_trace=False)
        corrs.append(np.corrcoef(r.diagnostics["pi_hat_hist"].ravel(), r.pi_true.ravel())[0, 1])
    assert corrs[1] > corrs[0] > 0


def test_oracle_widening_tracks_true_pi_and_lag_delays_it():
    p = replace(SimParams(gamma=0.03), regime=RegimeParams.from_duration(40))
    now, lagged = OracleTimingAS(p, 1.0, lag=0), OracleTimingAS(p, 1.0, lag=10)
    now.reset(3); lagged.reset(3)
    q = np.zeros(3)
    seq = [np.full(3, 0.1)] * 5 + [np.full(3, 0.8)] * 20
    out_now, out_lag = [], []
    for pi_t in seq:
        now.peek_pi(pi_t); lagged.peek_pi(pi_t)
        out_now.append(now(q, 0.5)[0][0]); out_lag.append(lagged(q, 0.5)[0][0])
    # right after the switch (index 5) the instant oracle widens, the lagged one does not
    assert out_now[5] > out_now[4]
    assert out_lag[5] == pytest.approx(out_lag[4])
    # once the delay has passed (index 15), both agree
    assert out_lag[15] == pytest.approx(out_now[15])


def test_oracle_peek_is_only_available_to_oracles():
    # the markout-based maker has no peek hook: it cannot see the true pi
    p = SimParams()
    assert not hasattr(MarkoutAdaptiveAS(p), "peek_pi")
