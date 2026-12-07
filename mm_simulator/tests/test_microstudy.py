import json

import pytest

from mmsim.microstudy import load_params, relative_grids, sign_check
from mmsim.sim import SimParams


def _params_file(tmp_path, **over):
    d = {"sim_params": {"s0": 3500.0, "sigma": 0.32, "T": 60.0, "dt": 0.2, "gamma": 0.01,
                        "k": 9.0, "A": 0.9},
         "informed": {"pi": 1.0, "rho": 1.0, "horizon_steps": 13}}
    d["sim_params"].update(over)
    p = tmp_path / "cal.json"
    p.write_text(json.dumps(d))
    return p


def test_load_params_round_trip(tmp_path):
    base, meta = load_params(_params_file(tmp_path))
    assert base.sigma == 0.32 and base.k == 9.0 and base.A == 0.9 and base.dt == 0.2
    assert base.horizon_steps == 13 and base.rho == 1.0
    assert meta["informed"]["pi"] == 1.0


def test_relative_grids_include_the_calibrated_gamma_and_zero_width():
    base = SimParams(gamma=0.01)
    gammas, widths, thetas = relative_grids(base, d_star=0.13)
    assert 0.01 in gammas and widths[0] == 0.0 and sorted(gammas) == gammas
    assert max(widths) > 5 * 0.13


def test_sign_check_flips_sign_under_measured_toxicity(tmp_path):
    base, _ = load_params(_params_file(tmp_path))
    sc = sign_check(base, pi_measured=1.0, n_paths=400, seed=0)
    native, toxic = sc.iloc[0], sc.iloc[1]
    assert native["net_per_fill"] > 0 > toxic["net_per_fill"]
    assert abs(native["markout_per_fill"]) < 0.02
    assert toxic["markout_per_fill"] < -0.2
