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


# ---------------------------------------------------------------- real data (--obs)
import os

from sensitivities.dunne_nuc import sabre_obs as so
from sensitivities.dunne_nuc.sabre_bins import rebin_to_sabre, nmass_cumulative

needs_obs = pytest.mark.skipif(not os.path.isdir(os.path.join(so.OBS_DIR, so.SUBDIRS['sd'])),
                               reason="obs_SABRE/ not present")


@needs_obs
def test_obs_segment_shapes_and_masks():
    seg = ij.obs_segment('20230314', hours=(22.0, 25.0))
    assert seg['nobs'] == 3 and seg['y']['dndlog'].shape == (3, so.N_BINS)
    assert seg['y']['nmass'].shape == (3, 5) and np.all(seg['valid']['nmass'] == 1)
    assert 200 < seg['cond']['temp'] < 240 and 5e3 < seg['cond']['pres'] < 2e4
    assert np.all(np.isfinite(seg['y']['dndlog'])) and np.isfinite(seg['dndlog0']).all()
    with pytest.raises(ValueError):                 # shorter than one bin
        ij.obs_segment('20230314', hours=(22.0, 22.5))


@needs_obs
def test_state_from_obs_conserves_number_and_roundtrips():
    xk = ij.GRIDS[40]()
    seg = ij.obs_segment('20230314', hours=(22.0, 25.0))
    f = so.stp_to_ambient(seg['cond']['pres'] / 100.0, seg['cond']['temp'])
    Nk, Mk, Gc = ij.state_from_obs(xk, seg['dndlog0'], seg['edges_m'], f, 0.01, seg['cond'])
    # model bins span 1.7 nm-17.5 um, the data 2.83 nm-2.5 um: all observed number is placed
    tot_obs = so.n_above(seg['dndlog0'][None], so.EDGES_NM[0])[0] * f
    assert float(Nk.sum()) / ij.BOXVOL == pytest.approx(tot_obs, rel=5e-3)
    back = np.asarray(nmass_cumulative(Nk, Mk, xk, ij.BOXVOL, cutoffs=np.array([53e-9])))[0]
    want = so.n_above(seg['dndlog0'][None], 53.0)[0] * f
    assert back == pytest.approx(want, rel=0.1)     # model bins are coarser than the data bins
    assert float(Gc[ij.SRTSO2]) > 0


@needs_obs
def test_fit_obs_smoke():
    seg = ij.obs_segment('20230314', hours=(22.0, 25.0))
    res = ij.fit_obs(seg, ij.GRIDS[40](), maxit=2, log=lambda *_: None)
    assert np.all(np.isfinite(res['jac'])) and np.all(np.isfinite(res['theta']))
    assert res['jac'].shape[1] == 2 * 3 and res['y_model']['dndlog'].shape == (3, so.N_BINS)


def test_twin_default_grid_unchanged():
    sel = ij.obs_selection('both')
    assert len(sel[1]) == 63 and len(sel[0]) == 5
    nm, sb = ij.obs_selection('sabre', (3.0, 100.0), edges=so.EDGES_M, tol=0.03)
    assert len(nm) == 0 and 25 <= len(sb) <= 34


@needs_obs
def test_stratosphere_screen_and_n2o_check():
    f = so.load_flight('20230314')
    m = f['stratosphere']
    assert m.dtype == bool and 0.9 < m.mean() <= 1.0            # a high-latitude flight
    f2 = so.load_flight('20230209')                             # Houston: mostly below the tropopause
    assert f2['stratosphere'].mean() < 0.2
    assert np.all(f['P_hpa'][m] <= f['raqms']['tropopause_pressure'][m])
    seg = ij.obs_segment('20230314', hours=(22.0, 25.0))
    assert seg['n2o_sd'] > 10.0 and seg['strat_dropped'] == pytest.approx(0.0, abs=0.05)
    seg_all = ij.obs_segment('20230314', hours=(22.0, 25.0), stratosphere=False)
    assert seg_all['nobs'] == seg['nobs']


# ------------------------------------------------------------ organics in the clusters
def test_insert_clusters_organic_fraction():
    from sensitivities.dunne_nuc.common import insert_clusters, lognormal_state, BOXVOL, NUC_PARAMS
    from tomas_jax.physics import nucleation as nuc
    from tomas_jax.core.config import SRTSO4, SRTORG_NUC
    xk = ij.GRIDS[40]()
    Nk, Mk, Gc = lognormal_state(xk)
    Gc = Gc.at[SRTSO4].set(1e-3)                      # plenty of H2SO4 [kg/cell]
    mnuc = nuc._cluster_mass(NUC_PARAMS)
    N1, M1, G1, cl = insert_clusters(Nk, Mk, Gc, 1.0, 10.0, BOXVOL, mnuc, 0.5)
    dN = float(N1[0] - Nk[0])
    assert dN == pytest.approx(1.0 * BOXVOL * 10.0)
    assert float(M1[0, SRTORG_NUC] - Mk[0, SRTORG_NUC]) == pytest.approx(0.5 * dN * mnuc)
    assert float(M1[0, SRTSO4] - Mk[0, SRTSO4]) == pytest.approx(0.5 * dN * mnuc)
    assert float(Gc[SRTSO4] - G1[SRTSO4]) == pytest.approx(0.5 * dN * mnuc)   # gas depletion only for sulfate
    assert not bool(cl)


def test_state_from_obs_with_organics_keeps_number_and_fraction():
    import numpy as np
    from tomas_jax.core.config import SRTSO4, SRTORG_NUC
    xk = ij.GRIDS[40]()
    dnd = np.full(so.N_BINS, 50.0)
    cond = dict(temp=219.0, pres=8800.0, rh=0.02, alpha=1.0)
    Nk0, Mk0, _ = ij.state_from_obs(xk, dnd, so.EDGES_M, 0.1, 0.01, cond)
    Nk1, Mk1, _ = ij.state_from_obs(xk, dnd, so.EDGES_M, 0.1, 0.01, cond, org_frac=0.5, rho_org=1300.0)
    org = np.asarray(Mk1[:, SRTORG_NUC]); so4 = np.asarray(Mk1[:, SRTSO4])
    np.testing.assert_allclose(org, so4, rtol=1e-12)                 # 50 % each
    assert float(Nk1.sum()) / float(Nk0.sum()) == pytest.approx(1.0, rel=0.05)   # number is observed number
    assert np.all(np.asarray(Mk0[:, SRTORG_NUC]) == 0.0)


def test_runner_org_changes_sparse_density_and_ceiling_inputs():
    xk = ij.GRIDS[40]()
    _, _, Gc = ij.lognormal_state(xk, so2=1e7)
    Nk, Mk, _ = ij.lognormal_state(xk, n_total=100.0)
    th = np.array([np.log(1e-3), np.log(1.0)])
    r0 = ij.make_inverse_runner(xk, 60, 60, obs_steps=60)
    r1 = ij.make_inverse_runner(xk, 60, 60, obs_steps=60, org_frac=0.5)       # density unchanged
    r2 = ij.make_inverse_runner(xk, 60, 60, obs_steps=60, org_frac=0.5, rho_org=1300.0)
    y0, a0 = r0(th, Nk, Mk, Gc)
    y1, a1 = r1(th, Nk, Mk, Gc)
    y2, a2 = r2(th, Nk, Mk, Gc)
    assert np.all(np.isfinite(y2['dndlog'])) and np.all(np.isfinite(y2['nmass']))
    # half the cluster mass is organic: less sulfate leaves the gas, so more H2SO4 remains
    assert float(a1['h2so4'][0]) > float(a0['h2so4'][0])
    # the lighter mixture (1500 kg/m3) makes larger particles: the observed size distribution moves
    assert not np.allclose(np.asarray(y2['dndlog']), np.asarray(y1['dndlog']))


def test_nmass_kernel_runner_matches_operator():
    import jax.numpy as jnp
    from sensitivities.dunne_nuc.sabre_bins import nmass_from_dndlog
    xk = ij.GRIDS[40]()
    Nk, Mk, Gc = ij.lognormal_state(xk, n_total=100.0, so2=1e7)
    th = np.array([np.log(1e-3), np.log(1.0)])
    r = ij.make_inverse_runner(xk, 60, 60, obs_steps=60, nmass_kernel=True)
    y, _ = r(th, Nk, Mk, Gc)
    np.testing.assert_allclose(np.asarray(y['nmass']), np.asarray(nmass_from_dndlog(y['dndlog'])), rtol=1e-12)
