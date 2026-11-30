"""Inverse model for J and the H2SO4 production rate (sensitivities/dunne_nuc/inverse_j.py)."""
import numpy as np
import pytest

from sensitivities.dunne_nuc import inverse_j as ij


def test_fitted_p_chemistry_and_sulfur_budget():
    ij.check_chemistry(log=lambda *_: None)


@pytest.fixture(scope='module')
def twin():
    xk = ij.GRIDS[40]()
    truth, state0 = ij.make_truth(xk, 10.0, 2, 60.0)
    return xk, truth, state0


def test_two_window_twin_recovers_j_and_p(twin):
    xk, truth, state0 = twin
    res = ij.invert(truth, state0, xk, 2, 60.0, window_h=1, maxit=40, log=lambda *_: None)
    assert np.all(np.isfinite(res['jac']))
    assert np.all(np.isfinite(res['theta']))
    # 8% noise, start 10x off. Two windows constrain J weakly (the last one only
    # through the final hour): J within 4x (it was 2.9x off at worst), P within 2.5x.
    assert np.all(np.abs(np.log(res['J'] / res['J_true'])) < np.log(4.0)), (res['J'], res['J_true'])
    assert np.all(np.abs(np.log(res['P'] / res['P_true'])) < np.log(2.5)), (res['P'], res['P_true'])


def test_jacobian_finite_oh_mode(twin):
    xk, truth, state0 = twin
    res = ij.invert(truth, state0, xk, 2, 60.0, window_h=1, p_mode='oh', maxit=3,
                    log=lambda *_: None)
    assert np.all(np.isfinite(res['jac']))
    assert res['jac'].shape[1] == 2     # lnJ only
