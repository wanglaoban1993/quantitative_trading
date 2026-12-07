import numpy as np
import pytest

from mmsim.model import as_quote_distances, optimal_spread, reservation_price


def test_reservation_price_equals_mid_when_flat():
    assert reservation_price(100.0, 0, 0.1, 2.0, 0.7) == 100.0


def test_reservation_price_hand_computed():
    # s=100, q=3, gamma=0.1, sigma=2, tau=0.5 -> 100 - 3*0.1*4*0.5 = 99.4
    assert reservation_price(100.0, 3, 0.1, 2.0, 0.5) == pytest.approx(99.4)


def test_optimal_spread_hand_computed():
    # gamma=0.1, sigma=2, k=1.5, tau=1: 0.1*4*1 + 20*ln(1+0.1/1.5)
    expected = 0.4 + 20.0 * np.log(1.0 + 0.1 / 1.5)
    assert optimal_spread(0.1, 2.0, 1.5, 1.0) == pytest.approx(expected)


def test_spread_at_terminal_time_is_pure_liquidity_term():
    assert optimal_spread(0.1, 2.0, 1.5, 0.0) == pytest.approx(20.0 * np.log1p(0.1 / 1.5))


def test_flat_inventory_quotes_are_symmetric():
    b, a = as_quote_distances(0, 0.1, 2.0, 1.5, 0.5)
    assert b == pytest.approx(a)


def test_long_inventory_moves_bid_away_and_ask_closer():
    b0, a0 = as_quote_distances(0, 0.1, 2.0, 1.5, 0.5)
    b, a = as_quote_distances(1, 0.1, 2.0, 1.5, 0.5)  # skew 0.2 < half-spread
    assert b > b0 and a < a0
    assert b + a == pytest.approx(b0 + a0)  # skew shifts quotes, spread unchanged


def test_distances_never_negative():
    b, a = as_quote_distances(1000, 0.1, 2.0, 1.5, 1.0)
    assert b >= 0 and a >= 0


def test_large_inventory_clips_ask_at_mid():
    # q=5 -> skew 1.0 > half-spread ~0.745: ask sits at the mid, not through it
    b, a = as_quote_distances(5, 0.1, 2.0, 1.5, 0.5)
    assert a == 0.0 and b > 0
