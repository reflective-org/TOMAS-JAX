"""make_step(process_diag=True): per-process dry-mass counters, and the merged
nuc_org_mass_frac handling (single source of truth, incl. the gas-substep path).

Contract: with process_diag=True the step always returns (Nk, Mk, Gc, info),
info['nuc_kg' | 'cond_kg' | 'coag_growth_kg'] being float64 scalars [kg/cell]
summed over every application in the call. Dry mass = Mk summed over every
column except SRTH2O. process_diag=False is bitwise unchanged.
"""
import jax.numpy as jnp
import numpy as np
import pytest

import tomas_jax.solvers.condensation as cond
from tomas_jax.core.config import (
    NBINS, ICOMP, N_GAS_SPECIES, SRTSO4, SRTORGLAST, SRTH2O,
    MW_H2SO4, AVOGADRO,
)
from tomas_jax.physics.nucleation import nucleation_step, _MNUC
from tomas_jax.solvers.condensation import make_step

BOXVOL = 1e6
ENV = (278.0, 101325.0, BOXVOL, 0.5, 1.0)       # temp, pres, boxvol, rh, alpha
NUC_KW = dict(org_conc=1e7, nh3_conc=1e9, fion=3.0)
COAG_SOLVERS = ['euler_fixed', 'euler_adaptive', 'heun_adaptive']
INFO_KEYS = {'nuc_kg', 'cond_kg', 'coag_growth_kg'}


def _gc(h2so4_molec_cm3):
    return jnp.zeros(N_GAS_SPECIES).at[SRTSO4].set(
        h2so4_molec_cm3 * BOXVOL * MW_H2SO4 / 1000.0 / AVOGADRO)


@pytest.fixture
def state(xk):
    Nk = jnp.ones(NBINS) * 1e6
    m = jnp.sqrt(xk[:-1] * xk[1:])
    Mk = jnp.zeros((NBINS, ICOMP)).at[:, SRTSO4].set(0.95 * Nk * m)
    Mk = Mk.at[:, SRTORGLAST].set(0.05 * Nk * m)
    return Nk, Mk, _gc(1e7), xk


@pytest.fixture
def pop_state(xk):
    """Dense small-particle population (bins 0-29), top bins essentially
    empty so coagulation cannot overflow mass out of the grid."""
    i = jnp.arange(NBINS)
    Nk = jnp.where(i < 30, 3e11, 1e-3)
    m = jnp.sqrt(xk[:-1] * xk[1:])
    Mk = jnp.zeros((NBINS, ICOMP)).at[:, SRTSO4].set(0.95 * Nk * m)
    Mk = Mk.at[:, SRTORGLAST].set(0.05 * Nk * m)
    return Nk, Mk, _gc(1e7), xk


def _eq(a, b):
    for x, y in zip(a, b):
        np.testing.assert_array_equal(np.asarray(x), np.asarray(y))


def _call(step, st, dt, **kw):
    Nk, Mk, Gc, xk = st
    return step(Nk, Mk, Gc, xk, *ENV[:3], ENV[3], ENV[4], dt, **NUC_KW, **kw)


# ------------------------------------------------------------------ bitwise

@pytest.mark.parametrize('gas_substep', [None, 'adaptive'])
def test_process_diag_false_is_bitwise_default(state, gas_substep):
    procs = ['nucleation', 'coagulation', 'condensation']
    kw = dict(gas_substep=gas_substep) if gas_substep else {}
    a = _call(make_step(procs, **kw), state, 10.0)
    b = _call(make_step(procs, process_diag=False, **kw), state, 10.0)
    assert len(a) == len(b) == 3
    _eq(a, b)


@pytest.mark.parametrize('gas_substep', [None, 'adaptive'])
def test_process_diag_true_leaves_state_unchanged(state, gas_substep):
    procs = ['nucleation', 'coagulation', 'condensation']
    kw = dict(gas_substep=gas_substep) if gas_substep else {}
    a = _call(make_step(procs, **kw), state, 10.0)
    out = _call(make_step(procs, process_diag=True, **kw), state, 10.0)
    assert len(out) == 4 and INFO_KEYS <= set(out[3])
    _eq(a, out[:3])
    for k in INFO_KEYS:
        assert out[3][k].dtype == jnp.float64


def test_adaptive_info_carries_substep_keys(state):
    out = _call(make_step(['nucleation', 'coagulation', 'condensation'],
                          gas_substep='adaptive', process_diag=True),
                state, 10.0)
    for k in ('n_sub', 'n_coag', 'dt_min', 'hit_cap', 'dt_capped', 'n_floor',
              'knuc_dt_max', 'coag_dt_left'):
        assert k in out[3]


# -------------------------------------------------------- mass bookkeeping

@pytest.mark.parametrize('gas_substep', [None, 'adaptive'])
@pytest.mark.parametrize('procs', [['nucleation', 'condensation'],
                                   ['nucleation', 'coagulation', 'condensation']])
def test_nuc_plus_cond_equals_dry_mass_change(pop_state, gas_substep, procs):
    kw = dict(gas_substep=gas_substep) if gas_substep else {}
    Nk, Mk, Gc, xk = pop_state
    # heun_adaptive conserves coagulated mass to round-off; the fixed Euler
    # scheme does not (~2e-6 of the total here), which is not what is tested
    _, Mk1, _, info = _call(
        make_step(procs, process_diag=True, coag_solver='heun_adaptive', **kw),
        pop_state, 10.0)
    # per-element difference first (summing Mk loses the tiny delta)
    D = Mk1 - Mk
    d = float(jnp.sum(D) - jnp.sum(D[:, SRTH2O]))
    nc = float(info['nuc_kg'] + info['cond_kg'])
    assert float(info['nuc_kg']) > 0.0 and float(info['cond_kg']) > 0.0
    # cancellation floor: the total dry mass is ~1e9 times the delta
    atol = 50 * np.finfo(float).eps * float(jnp.sum(Mk))
    np.testing.assert_allclose(nc, d, rtol=1e-9, atol=atol)


def test_switched_off_counters_zero(state):
    out = _call(make_step(['coagulation'], process_diag=True), state, 10.0)
    assert float(out[3]['nuc_kg']) == 0.0 and float(out[3]['cond_kg']) == 0.0
    out = _call(make_step(['nucleation', 'condensation'], process_diag=True),
                state, 10.0)
    assert float(out[3]['coag_growth_kg']) == 0.0


@pytest.mark.parametrize('solver', COAG_SOLVERS)
@pytest.mark.parametrize('gas_substep', [None, 'adaptive'])
def test_coag_growth_nonnegative(pop_state, solver, gas_substep):
    kw = dict(gas_substep=gas_substep) if gas_substep else {}
    procs = ['coagulation'] if not gas_substep else ['nucleation',
                                                     'coagulation']
    out = _call(make_step(procs, coag_solver=solver, process_diag=True, **kw),
                pop_state, 60.0)
    g = float(out[3]['coag_growth_kg'])
    assert g >= 0.0
    assert g > 0.0          # populated bins coagulate into larger ones


# ------------------------------------------------------- bin-resolved arrays

BIN_KEYS = ('nuc_bin_kg', 'cond_bin_kg', 'coag_gain_bin_kg', 'coag_loss_bin_kg')


@pytest.mark.parametrize('solver', COAG_SOLVERS)
@pytest.mark.parametrize('gas_substep', [None, 'adaptive'])
def test_bin_resolved_invariants(pop_state, solver, gas_substep):
    kw = dict(gas_substep=gas_substep) if gas_substep else {}
    out = _call(make_step(['nucleation', 'coagulation', 'condensation'],
                          coag_solver=solver, process_diag=True, **kw),
                pop_state, 60.0)
    info = out[3]
    for k in BIN_KEYS:
        assert info[k].shape == (NBINS,) and info[k].dtype == jnp.float64
    for scal, arr in (('nuc_kg', 'nuc_bin_kg'), ('cond_kg', 'cond_bin_kg'),
                      ('coag_growth_kg', 'coag_gain_bin_kg')):
        np.testing.assert_allclose(float(info[scal]), float(jnp.sum(info[arr])),
                                   rtol=1e-10)
        assert float(info[scal]) > 0.0
    assert bool(jnp.all(info['coag_gain_bin_kg'] >= 0.0))
    assert bool(jnp.all(info['coag_loss_bin_kg'] >= 0.0))
    assert float(jnp.sum(info['coag_loss_bin_kg'])) > 0.0


@pytest.mark.parametrize('gas_substep', [None, 'adaptive'])
def test_coag_gain_minus_loss_is_zero(pop_state, gas_substep):
    kw = dict(gas_substep=gas_substep) if gas_substep else {}
    procs = ['coagulation'] if not gas_substep else ['nucleation',
                                                     'coagulation']
    info = _call(make_step(procs, coag_solver='heun_adaptive',
                           process_diag=True, **kw), pop_state, 60.0)[3]
    g = float(jnp.sum(info['coag_gain_bin_kg']))
    l = float(jnp.sum(info['coag_loss_bin_kg']))
    # coagulation conserves dry mass per application, so gain == loss
    np.testing.assert_allclose(g - l, 0.0, atol=1e-9 * g)


def test_bin_arrays_zero_when_process_off(state):
    info = _call(make_step(['coagulation'], process_diag=True), state, 10.0)[3]
    assert float(jnp.max(jnp.abs(info['nuc_bin_kg']))) == 0.0
    assert float(jnp.max(jnp.abs(info['cond_bin_kg']))) == 0.0
    info = _call(make_step(['nucleation', 'condensation'], process_diag=True),
                 state, 10.0)[3]
    assert float(jnp.max(info['coag_gain_bin_kg'])) == 0.0
    assert float(jnp.max(info['coag_loss_bin_kg'])) == 0.0


def test_bin_resolved_under_vmap(pop_state):
    import jax
    Nk, Mk, Gc, xk = pop_state
    step = make_step(['nucleation', 'coagulation', 'condensation'],
                     coag_solver='heun_adaptive', process_diag=True)
    Nk2 = jnp.stack([Nk, 2.0 * Nk]); Mk2 = jnp.stack([Mk, 2.0 * Mk])
    Gc2 = jnp.stack([Gc, Gc])
    f = jax.vmap(lambda n, m, g: step(n, m, g, xk, *ENV[:3], ENV[3], ENV[4],
                                      30.0, **NUC_KW))
    info = f(Nk2, Mk2, Gc2)[3]
    assert info['nuc_bin_kg'].shape == (2, NBINS)
    np.testing.assert_allclose(np.asarray(info['cond_kg']),
                               np.asarray(jnp.sum(info['cond_bin_kg'], -1)),
                               rtol=1e-10)


# --------------------------------------------------- nuc_org_mass_frac = 0.0

def test_org_frac_zero_nucleation_step(state):
    Nk, Mk, Gc, xk = state
    Nk1, Mk1, _ = nucleation_step(Nk, Mk, Gc, xk, 278.0, 101325.0, BOXVOL,
                                  60.0, 1e7, 1e9, 3.0, nuc_org_mass_frac=0.0)
    dN = float(Nk1[0] - Nk[0])
    assert dN > 0.0
    np.testing.assert_array_equal(np.asarray(Mk1[:, SRTORGLAST]),
                                  np.asarray(Mk[:, SRTORGLAST]))
    np.testing.assert_allclose(float(Mk1[0, SRTSO4] - Mk[0, SRTSO4]),
                               dN * _MNUC, rtol=1e-12)


def test_org_frac_default_bitwise(state):
    """Omitted == nuc_org_mass_frac=0.1 == params.org_frac default."""
    Nk, Mk, Gc, xk = state
    args = (Nk, Mk, Gc, xk, 278.0, 101325.0, BOXVOL, 60.0, 1e7, 1e9, 3.0)
    _eq(nucleation_step(*args), nucleation_step(*args, nuc_org_mass_frac=0.1))
    st = make_step(['nucleation'])
    a = _call(st, state, 60.0)
    b = _call(st, state, 60.0, nuc_org_mass_frac=0.1)
    _eq(a, b)


@pytest.mark.parametrize('gas_substep', [None, 'adaptive'])
def test_org_frac_zero_through_make_step(state, gas_substep):
    kw = dict(gas_substep=gas_substep) if gas_substep else {}
    Nk, Mk, Gc, xk = state
    step = make_step(['nucleation'], process_diag=True, **kw)
    Nk1, Mk1, Gc1, info = _call(step, state, 10.0, nuc_org_mass_frac=0.0)
    np.testing.assert_array_equal(np.asarray(Mk1[:, SRTORGLAST]),
                                  np.asarray(Mk[:, SRTORGLAST]))
    dN = float(jnp.sum(Nk1) - jnp.sum(Nk))
    assert dN > 0.0
    # 100 % of the nucleated mass is SO4 (up to MNFIX moving it between bins)
    d_so4 = float(jnp.sum(Mk1[:, SRTSO4] - Mk[:, SRTSO4]))
    np.testing.assert_allclose(d_so4, float(info['nuc_kg']), rtol=1e-10)
    # kg-for-kg gas debit
    np.testing.assert_allclose(float(Gc[SRTSO4] - Gc1[SRTSO4]), d_so4,
                               rtol=1e-9)
    # with 0.1 only 90 % of the cluster mass is SO4, so less gas is used
    _, _, Gc2, _ = _call(step, state, 10.0, nuc_org_mass_frac=0.1)
    assert float(Gc[SRTSO4] - Gc2[SRTSO4]) < float(Gc[SRTSO4] - Gc1[SRTSO4])


def test_choose_gas_substep_sees_same_org_frac(state, monkeypatch):
    seen = []
    real = cond.choose_gas_substep

    def spy(*a, **k):
        p = a[11]['nucl_params'] if len(a) > 11 else k['nuc_kwargs']['nucl_params']
        seen.append(0.1 if p is None else p.org_frac)
        return real(*a, **k)

    monkeypatch.setattr(cond, 'choose_gas_substep', spy)
    step = make_step(['nucleation', 'condensation'], gas_substep='adaptive',
                     jit=False)
    for f in (0.0, 0.3):
        seen.clear()
        _call(step, state, 5.0, nuc_org_mass_frac=f)
        assert seen and all(v == f for v in seen)
    seen.clear()
    _call(step, state, 5.0)
    assert seen and all(v == 0.1 for v in seen)
