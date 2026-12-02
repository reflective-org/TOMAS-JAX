"""Van der Waals coagulation enhancement (Chan & Mozurkewich 2001):
make_step(...)(..., coag_hamaker=H) with static coag_vdw_form
('chan2001' = paper, 'carma-vdw' = CARMA/carma-jax form), in all three coag_solvers.

Opt-in: coag_hamaker=None must leave every path bit-identical. 'chan2001' is
the paper's whole kernel (Sceats interpolation, Eqs. 25-28, with the usual
Cunningham diffusivity), so its hamaker = 0 is the paper's hard-sphere kernel,
not TOMAS's; 'carma-vdw' is TOMAS's kernel with c -> c Einf/E0 and hamaker = 0 is
TOMAS's hard-sphere kernel."""
import jax
import jax.numpy as jnp
import numpy as np
import pytest

from tomas_jax.core.config import KB, NBINS, ICOMP, SRTSO4
from tomas_jax.physics.coagulation_kernel import (
    HAMAKER_H2SO4, VDW_FORMS, calc_coagulation_kernel, calc_single_kernel_element,
    calc_vdw_enhancement, check_vdw_form, calc_cunningham_diffusivity)
from tomas_jax.physics.properties import calc_air_properties
from tomas_jax.physics.gas_properties import calc_air_viscosity
from tomas_jax.solvers.condensation import make_step
from tomas_jax.solvers.diffrax import coag_euler_step, diffrax_step
from tomas_jax.solvers.euler import check_coag_hamaker, euler_step, heun_step
from sensitivities.dunne_nuc import common as c
from tests.test_coag_kernel_scale import (
    BOXVOL, ENV, KW, MODES, PROCS, SOLVERS, STUDY, _coag, _state)

H = HAMAKER_H2SO4


# ------------------------------------------------------------------ helpers

def _props(d, T, p, rho=1770.0):
    """Diameter, diffusivity and thermal speed of spheres of diameter d [m]
    in air at T [K], p [Pa] (Cunningham slip, mean free path from viscosity).
    Only used to place pairs in a chosen Knudsen regime."""
    d = jnp.asarray(d, dtype=jnp.float64)
    mu = calc_air_viscosity(T)
    lam = mu / (0.499 * p * jnp.sqrt(8 * 0.02897 / (jnp.pi * 8.314462 * T)))
    kn = 2 * lam / d
    cc = 1 + kn * (1.257 + 0.4 * jnp.exp(-1.1 / kn))
    m = rho * jnp.pi / 6 * d ** 3
    return d, KB * T * cc / (3 * jnp.pi * mu * d), jnp.sqrt(8 * KB * T / (jnp.pi * m))


def _pair_kn(Dpk, Dk, ck):
    """The kernel's own Knudsen number of the first pair (i=0, j=1)."""
    cp = jnp.sqrt(ck[0] ** 2 + ck[1] ** 2)
    return float(4 * (Dk[0] + Dk[1]) / (cp * (Dpk[0] + Dpk[1])))


def _ratio(d_nm, T, p, form, ham=H, rho=1770.0):
    """K_vdw / K_hardsphere for the equal-size pair of diameter d_nm, each
    form against its own hard-sphere kernel (the same form at hamaker = 0)."""
    Dp, D, ck = _props([d_nm * 1e-9] * 2, T, p, rho)
    k0 = calc_coagulation_kernel(Dp, D, ck, 1.0, T, 0.0, form, pres=p)[0, 1]
    k1 = calc_coagulation_kernel(Dp, D, ck, 1.0, T, ham, form, pres=p)[0, 1]
    E0, Einf = calc_vdw_enhancement(Dp, T, ham)
    return float(k1 / k0), float(E0[0, 1]), float(Einf[0, 1]), _pair_kn(Dp, D, ck)


# ------------------------------------------------- a. E0, Einf vs the paper

def test_E_at_Ared_16_matches_paper():
    """Chan & Mozurkewich 2001 Fig. 5: A' = 16 gives E(0) ~ 1.25 and
    E(inf) ~ 2.27 (read off the figure, so a loose 2%). For equal sizes
    4 Di Dj/(Di+Dj)^2 = 1, so A' = hamaker/kT."""
    T = 298.0
    E0, Einf = calc_vdw_enhancement(jnp.array([50e-9, 50e-9]), T, 16.0 * KB * T)
    assert float(E0[0, 1]) == pytest.approx(1.25, rel=0.02)
    assert float(Einf[0, 1]) == pytest.approx(2.27, rel=0.02)


def test_E_is_one_without_hamaker():
    Dp = jnp.array([2e-9, 30e-9, 1e-6])
    E0, Einf = calc_vdw_enhancement(Dp, 250.0, 0.0)
    np.testing.assert_array_equal(np.asarray(E0), np.ones((3, 3)))
    np.testing.assert_array_equal(np.asarray(Einf), np.ones((3, 3)))
    # 'carma-vdw' then equals TOMAS's hard-sphere kernel to round-off; 'chan2001'
    # is the paper's hard-sphere kernel (test_chan2001_matches_paper_formula)
    d, D, ck = _props([2e-9, 30e-9, 1e-6], 250.0, 1e5)
    k0 = calc_coagulation_kernel(d, D, ck, 1e6)
    k = calc_coagulation_kernel(d, D, ck, 1e6, 250.0, 0.0, 'carma-vdw')
    np.testing.assert_allclose(np.asarray(k), np.asarray(k0), rtol=1e-14)


def test_E_ordering_and_symmetry():
    Dp = jnp.array([2e-9, 10e-9, 100e-9, 1e-6])
    E0, Einf = calc_vdw_enhancement(Dp, 298.0, H)
    assert np.all(np.asarray(E0) > 1.0) and np.all(np.asarray(Einf) > np.asarray(E0))
    np.testing.assert_array_equal(np.asarray(E0), np.asarray(E0).T)
    # most unequal pair has the smallest A', so the smallest enhancement
    assert float(E0[0, 3]) < float(E0[1, 1]) and float(Einf[0, 3]) < float(Einf[1, 1])


# ---------------------------------------------------- b. kernel ratio limits

def test_kernel_limits_by_Knudsen_regime(capsys):
    """chan2001 -> E0 (continuum) and Einf (free molecular); carma -> 1 and
    Einf/E0. Regimes are set with pressure at 298 K and printed (Kn of the
    pair, from the kernel's own definition)."""
    cases = {
        # 100 um at 1 atm: Kn ~ 2e-3 (continuum). In the continuum the
        # diffusive Kn = 4(Di+Dj)/(c (Dpi+Dpj)) ~ 1/Dp does not fall with
        # pressure, so only size gets it there; the kernel function is
        # size-generic, so a 100 um pair is a valid probe.
        'continuum': (1.0e5, 298.0, 101325.0),
        # 2.31 nm (smallest TOMAS bin) at 1 Pa: Kn ~ 4e6 (free molecular)
        'free_molecular': (2.31, 298.0, 1.0),
    }
    out = {}
    for name, (d, T, p) in cases.items():
        for form in VDW_FORMS:
            out[name, form] = _ratio(d, T, p, form)
    kn_c = out['continuum', 'chan2001'][3]
    kn_f = out['free_molecular', 'chan2001'][3]
    print(f'continuum Kn = {kn_c:.3g}, free-molecular Kn = {kn_f:.3g}')
    assert kn_c < 5e-3 and kn_f > 1e3
    r, E0, Einf, _ = out['continuum', 'chan2001']
    assert r == pytest.approx(E0, rel=5e-3)
    r, E0, Einf, _ = out['free_molecular', 'chan2001']
    assert r == pytest.approx(Einf, rel=1e-3)
    r, E0, Einf, _ = out['continuum', 'carma-vdw']
    assert r == pytest.approx(1.0, rel=5e-3)
    r, E0, Einf, _ = out['free_molecular', 'carma-vdw']
    assert r == pytest.approx(Einf / E0, rel=1e-3)


def _paper_kernel(Dp, T, p, ck, ham):
    """Chan & Mozurkewich (2001) Eqs. 25-31 written out independently in
    numpy (pair kernel = 2x the paper's identical-particle k), with the
    Seinfeld & Pandis Eq. 9.34 Cunningham correction and TOMAS's air
    viscosity and mean free path."""
    Dp, ck = np.asarray(Dp), np.asarray(ck)
    mu, mfp = (float(x) for x in calc_air_properties(T, p))
    kn = 2 * mfp / Dp
    D = KB * T * (1 + kn * (1.257 + 0.4 * np.exp(-1.1 / kn))) / (3 * np.pi * mu * Dp)
    a_i, a_j = Dp[:, None] / 2, Dp[None, :] / 2
    Ared = ham / (KB * T) * 4 * a_i * a_j / (a_i + a_j) ** 2
    x = np.log1p(Ared)
    E0 = 1 + 0.0757 * x + 0.0015 * x ** 3
    Einf = 1 + np.sqrt(Ared / 3) / (1 + 0.0151 * np.sqrt(Ared)) - 0.186 * x - 0.0163 * x ** 3
    cij = np.sqrt(ck[:, None] ** 2 + ck[None, :] ** 2)
    kK = 2 * (np.pi / 2) * (a_i + a_j) ** 2 * cij * Einf                  # Eq. 25
    kD = 2 * 2 * np.pi * (a_i + a_j) * (D[:, None] + D[None, :]) * E0     # Eq. 26
    t = kK / (2 * kD)                                                     # Eq. 28
    return kK * (np.sqrt(1 + t ** 2) - t)                                 # Eq. 27


@pytest.mark.parametrize('T,p', [(298.0, 101325.0), (217.0, 5500.0), (190.0, 100.0)])
@pytest.mark.parametrize('ham', [H, 0.0])
def test_chan2001_matches_paper_formula(T, p, ham):
    """'chan2001' is Eqs. 25-31 of the paper, unequal pairs included; the
    Dk passed in is not used (it uses the Cunningham diffusivity)."""
    d, D, ck = _props([2.31e-9, 10e-9, 49e-9, 127e-9, 1e-6, 1e-5], T, p)
    # boxvol = 1e6 cm3 makes the returned kernel the pair kernel in m3/s
    k = np.asarray(calc_coagulation_kernel(d, D * 0.5, ck, 1e6, T, ham,
                                           'chan2001', pres=p))
    np.testing.assert_allclose(k, _paper_kernel(d, T, p, ck, ham), rtol=1e-11)


def test_chan2001_without_pres_raises():
    d, D, ck = _props([2e-9, 30e-9], 250.0, 1e5)
    with pytest.raises(ValueError, match='pres'):
        calc_coagulation_kernel(d, D, ck, 1e6, 250.0, H, 'chan2001')


def test_enhancement_between_limits_and_monotone_in_Kn():
    """Transition regime: ratio lies between the continuum and free-molecular
    limits and rises monotonically with Kn."""
    r = [_ratio(d, 298.0, 1e5, 'chan2001') for d in (5000.0, 950.0, 127.0, 49.0, 10.0)]
    vals = [x[0] for x in r]
    assert all(x[3] < y[3] for x, y in zip(r, r[1:]))          # Kn rises
    assert all(a < b for a, b in zip(vals, vals[1:]))
    assert r[0][1] * 0.99 < vals[0] and vals[-1] < r[0][2] * 1.001


def test_49_to_127nm_equal_size_enhancement_matches_paper_range():
    """Chan & Mozurkewich 2001: A = 6.4e-13 erg "gives enhancement factors of
    1.30-1.58 over the measured diameter range" (49-127 nm, 298 K, 1 atm).
    'chan2001' is their formula, so it lands in that range; 0.01 covers
    the rounding of their quoted range; particles at 72.5 wt% H2SO4, 1640 kg/m3."""
    lo, hi = 1.30 - 0.01, 1.58 + 0.01
    for d in (49.0, 80.0, 127.0):
        r = _ratio(d, 298.0, 101325.0, 'chan2001', rho=1640.0)[0]
        assert lo <= r <= hi, (d, r)
    assert _ratio(49.0, 298.0, 101325.0, 'chan2001')[0] > _ratio(127.0, 298.0, 101325.0, 'chan2001')[0]


def test_single_element_matches_matrix():
    d, D, ck = _props([2.31e-9, 20e-9, 300e-9], 217.0, 5500.0)
    for form in VDW_FORMS:
        K = calc_coagulation_kernel(d, D, ck, 1e6, 217.0, H, form, pres=5500.0)
        for i, j in ((0, 1), (1, 2), (2, 2)):
            k = calc_single_kernel_element(d[i], d[j], D[i], D[j], ck[i], ck[j],
                                           1e6, 217.0, H, form, pres=5500.0)
            assert float(k) == pytest.approx(float(K[i, j]), rel=1e-12)


# -------------------------------------------------- c. carma-jax cross-check

def _carma_formula(r1, r2, temp):
    """Verbatim from carma-jax src/carma/setup_ckern.py (a2dc083), with
    ham = 6.4e-13 erg and A' from radii (cgs-free: only the ratio matters)."""
    A1, A3, B0, B1, B3 = 0.0757, 0.0015, 0.0151, -0.186, -0.0163
    ham = 6.4e-13                       # erg
    kb_erg = 1.380649e-16               # erg/K; CARMA's temp1 is in K, ham/kT
    rp = r1 + r2
    hp = ham / (kb_erg * temp) * (4.0 * r1 * r2 / jnp.maximum(rp ** 2, 1e-300))
    hpln = jnp.log(1.0 + hp)
    Enot = 1.0 + A1 * hpln + A3 * hpln ** 3
    sqrt_hp = jnp.sqrt(jnp.maximum(hp, 0.0))
    Einf = (1.0 + jnp.sqrt(jnp.maximum(hp / 3.0, 0.0)) / (1.0 + B0 * sqrt_hp)
            + B1 * hpln + B3 * hpln ** 3)
    return Enot, Einf


def test_agrees_with_carma_jax_formula_to_roundoff():
    """Our E0/Einf equal carma-jax's inline expressions (CARMA's 6.4e-13 erg
    over k_B T in erg/K is the same A' as 6.4e-20 J over k_B T in J/K)."""
    Dp = jnp.array([1.7e-9, 2.31e-9, 8e-9, 50e-9, 400e-9, 3e-6, 1.7e-5])
    for T in (190.0, 217.0, 298.0):
        E0, Einf = calc_vdw_enhancement(Dp, T, H)
        r = Dp / 2
        e0, ei = _carma_formula(r[:, None], r[None, :], T)
        np.testing.assert_allclose(np.asarray(E0), np.asarray(e0), rtol=2e-6)
        np.testing.assert_allclose(np.asarray(Einf), np.asarray(ei), rtol=2e-6)
        # 2e-6: the two codes' k_B differ in the 7th digit (1.380649e-16 vs
        # the same value; Hamaker 6.4e-13 erg vs 6.4e-20 J are exact) -- the
        # constants agree, so this also bounds any formula slip.


def test_carma_form_cstick_equivalence():
    """carma-jax scales the thermal-speed term by cstick = Einf/E0 and
    multiplies nothing else: our 'carma-vdw' form is K_cont * beta(Kn E0/Einf),
    the same Dahneke kernel with c -> c Einf/E0."""
    d, D, ck = _props([5e-9, 70e-9], 298.0, 101325.0)
    E0, Einf = calc_vdw_enhancement(d, 298.0, H)
    s = Einf / E0
    k_scaled_c = calc_coagulation_kernel(d, D, ck * s[0, 1], 1e6)
    # all-pairs scaling by the (0,1) factor is exact for that pair only
    k = calc_coagulation_kernel(d, D, ck, 1e6, 298.0, H, 'carma-vdw')
    assert float(k[0, 1]) == pytest.approx(float(k_scaled_c[0, 1]), rel=1e-12)


# ---------------------------------------------- d. default is bit-identical

def test_kernel_default_is_bit_identical():
    d, D, ck = _props([2e-9, 30e-9, 1e-6], 250.0, 1e5)
    ref = calc_coagulation_kernel(d, D, ck, 1e6)
    for kw in (dict(hamaker=None), dict(temp=250.0), dict(vdw_form='carma-vdw')):
        np.testing.assert_array_equal(
            np.asarray(calc_coagulation_kernel(d, D, ck, 1e6, **kw)), np.asarray(ref))


@pytest.mark.parametrize('solver', SOLVERS)
@pytest.mark.parametrize('jit', [True, False])
@pytest.mark.parametrize('form', VDW_FORMS)
def test_hamaker_none_is_bit_identical(xk, solver, jit, form):
    Nk, Mk, Gc = _state(xk, MODES)
    ref = _coag(solver, jit=jit)(Nk, Mk, Gc, xk, *ENV)
    out = _coag(solver, jit=jit, coag_vdw_form=form)(
        Nk, Mk, Gc, xk, *ENV, coag_hamaker=None)
    for a, b in zip(ref, out):
        np.testing.assert_array_equal(np.asarray(a), np.asarray(b))


def _production_run(xk, nsteps, hamaker='absent', form='chan2001'):
    """heun_adaptive + adaptive gas sub-steps under jit(scan), as in
    test_coag_kernel_scale._production_run. hamaker 'absent' = not passed;
    otherwise passed through the scan as a traced argument."""
    step = make_step(PROCS, coag_solver='heun_adaptive', gas_substep='adaptive',
                     jit=False, coag_vdw_form=form, **STUDY)
    temp = 217.0
    state = c.lognormal_state(xk, so2=c.ppbv_to_molec(100.0, temp, c.STRAT['pres']))

    def run(state, h):
        kw = dict(KW) if isinstance(h, str) else dict(KW, coag_hamaker=h)

        def body(carry, _):
            return step(*carry, xk, temp, c.STRAT['pres'], c.BOXVOL,
                        c.STRAT['rh'], c.STRAT['alpha'], 60.0, **kw), None
        return jax.lax.scan(body, state, None, length=nsteps)[0]

    if isinstance(hamaker, str) or hamaker is None:
        return jax.jit(lambda st: run(st, hamaker))(state)
    return jax.jit(run)(state, hamaker)


def test_hamaker_none_bit_identical_production_config(xk):
    ref = _production_run(xk, 3)
    out = _production_run(xk, 3, hamaker=None)
    for a, b in zip(ref, out):
        np.testing.assert_array_equal(np.asarray(a), np.asarray(b))
    # and the knob reaches the coagulation in this path, in both forms
    sce = _production_run(xk, 3, hamaker=H)
    car = _production_run(xk, 3, hamaker=H, form='carma-vdw')
    n = [float(jnp.sum(x[0])) for x in (sce, car, ref)]
    assert n[0] < n[1] < n[2], n


def test_default_kernel_ignores_vdw_form():
    """A call without temp or hamaker ignores vdw_form (it is only read when
    hamaker is set), so an invalid form does not break the default path of the
    kernel function."""
    d, D, ck = _props([2e-9, 30e-9], 250.0, 1e5)
    ref = calc_coagulation_kernel(d, D, ck, 1e6)
    np.testing.assert_array_equal(
        np.asarray(calc_coagulation_kernel(d, D, ck, 1e6, vdw_form='chan2001')),
        np.asarray(ref))


# ------------------------------------------------------ e. hamaker = 0, 1x, 2x

@pytest.mark.parametrize('solver', SOLVERS)
def test_hamaker_zero_matches_none_to_roundoff(xk, solver):
    """'carma-vdw' at hamaker = 0 is TOMAS's hard-sphere kernel. ('chan2001' at 0
    is the paper's hard-sphere kernel, a different kernel by design.)"""
    Nk, Mk, Gc = _state(xk, MODES)
    step = _coag(solver, coag_vdw_form='carma-vdw')
    ref = step(Nk, Mk, Gc, xk, *ENV)
    out = step(Nk, Mk, Gc, xk, *ENV, coag_hamaker=0.0)
    # euler_adaptive picks sub-steps from the rates, so a 1-ulp difference in
    # K can flip a count; the answer still agrees far below solver tolerance.
    rtol = {'euler_fixed': 1e-12, 'euler_adaptive': 1e-9, 'heun_adaptive': 1e-9}[solver]
    for a, b in zip(ref[:2], out[:2]):
        np.testing.assert_allclose(np.asarray(b), np.asarray(a), rtol=rtol,
                                   atol=rtol * float(jnp.max(a)) * 1e-12)


@pytest.mark.parametrize('solver', SOLVERS)
def test_monotonic_in_hamaker_and_forms_ordered(xk, solver):
    Nk, Mk, Gc = _state(xk, MODES)
    N = {}
    for form in VDW_FORMS:
        step = _coag(solver, coag_vdw_form=form)
        N[form] = [float(jnp.sum(step(Nk, Mk, Gc, xk, *ENV, coag_hamaker=m * H)[0]))
                   for m in (0.0, 1.0, 2.0)]
        assert N[form][2] < N[form][1] < N[form][0], (form, N[form])
    assert N['chan2001'][1] < N['carma-vdw'][1] and N['chan2001'][2] < N['carma-vdw'][2], N
    # at 0: 'carma-vdw' = TOMAS hard spheres, 'chan2001' = the paper's hard spheres
    # (Cunningham diffusivity, Sceats interpolation): different kernels, close
    assert N['chan2001'][0] != N['carma-vdw'][0]
    assert N['chan2001'][0] == pytest.approx(N['carma-vdw'][0], rel=1e-3)


def test_solver_functions_take_hamaker_directly(xk):
    """The solver functions used outside make_step take coag_hamaker and
    coag_vdw_form; None is bit-identical, a value removes more particles."""
    Nk, Mk, _ = _state(xk, MODES)
    temp, pres = ENV[0], ENV[1]
    for fn, kw in ((coag_euler_step, dict(n_substeps=10)),
                   (euler_step, dict(recompute_kernel=True)),
                   (heun_step, {}),
                   (diffrax_step, dict(n_substeps=2))):
        ref = fn(Nk, Mk, xk, temp, pres, BOXVOL, 60.0, **kw)
        none = fn(Nk, Mk, xk, temp, pres, BOXVOL, 60.0, coag_hamaker=None, **kw)
        for x, y in zip(ref, none):
            np.testing.assert_array_equal(np.asarray(x), np.asarray(y))
        a = fn(Nk, Mk, xk, temp, pres, BOXVOL, 60.0, coag_hamaker=H, **kw)
        b = fn(Nk, Mk, xk, temp, pres, BOXVOL, 60.0, coag_hamaker=H,
               coag_vdw_form='carma-vdw', **kw)
        n0, na, nb = (float(jnp.sum(x[0])) for x in (ref, a, b))
        assert na < nb < n0, (fn.__name__, n0, na, nb)


# ---------------------------------------------------- f. conservation, jit, vmap

def test_mass_closes_with_overflow(xk):
    """M(0) = M(t) + cumulative top-bin overflow, with the enhancement on and
    particles in the top bins so the overflow is not zero."""
    i = np.arange(NBINS)
    n = np.maximum(1e4 * BOXVOL * np.exp(-0.5 * ((i - 30) / 3.0) ** 2), 1e-3)
    Nk = jnp.asarray(n)
    Mk = jnp.zeros((NBINS, ICOMP)).at[:, SRTSO4].set(Nk * jnp.sqrt(xk[:-1] * xk[1:]))
    M0 = float(jnp.sum(Mk))
    for form in VDW_FORMS:
        N1, M1, ovf = coag_euler_step(
            Nk, Mk, xk, 298.0, 101325.0, BOXVOL, 600.0, n_substeps=10,
            return_overflow=True, coag_hamaker=H, coag_vdw_form=form)
        ovf = float(jnp.sum(ovf))
        assert ovf > 0.0
        assert abs((float(jnp.sum(M1)) + ovf) / M0 - 1.0) < 1e-8, form


@pytest.mark.parametrize('solver', SOLVERS)
def test_new_value_does_not_retrace(xk, solver):
    Nk, Mk, Gc = _state(xk, MODES)
    inner = _coag(solver, jit=False)
    traces = []

    @jax.jit
    def f(Nk, Mk, Gc, h):
        traces.append(1)
        return inner(Nk, Mk, Gc, xk, *ENV, coag_hamaker=h)

    a = f(Nk, Mk, Gc, 0.5 * H)
    b = f(Nk, Mk, Gc, 2.0 * H)
    assert len(traces) == 1
    assert float(jnp.sum(b[0])) < float(jnp.sum(a[0]))
    f(Nk, Mk, Gc, jnp.float64(1.3 * H))     # strong type: one more trace
    f(Nk, Mk, Gc, jnp.float64(0.7 * H))
    assert len(traces) == 2

    step = _coag(solver)
    for m in (0.5, 2.0, 3.0):
        step(Nk, Mk, Gc, xk, *ENV, coag_hamaker=m * H)
    jitted = getattr(step, '_jitted', step)
    assert jitted._cache_size() == 1


def test_vmap_per_cell_hamaker(xk):
    """Production config vmapped over cells with a per-cell Hamaker constant;
    each cell equals its own unbatched run (round-off), 0 -> no enhancement."""
    step = make_step(PROCS, coag_solver='heun_adaptive', gas_substep='adaptive',
                     jit=False, cap_warnings=False, **STUDY)
    temp, pres = 217.0, c.STRAT['pres']
    state = c.lognormal_state(xk, so2=c.ppbv_to_molec(100.0, temp, pres))
    hs = jnp.array([0.0, 0.5 * H, H, 2.0 * H])

    def cell(h):
        return step(*state, xk, temp, pres, c.BOXVOL, c.STRAT['rh'],
                    c.STRAT['alpha'], 60.0, coag_hamaker=h, **KW)

    batched = jax.jit(jax.vmap(cell))(hs)
    single = jax.jit(cell)
    for i, h in enumerate(hs):
        ref = single(h)
        for x, y in zip(batched, ref):
            np.testing.assert_allclose(np.asarray(x[i]), np.asarray(y),
                                       rtol=1e-12, atol=1e-300)
    N = np.asarray(jnp.sum(batched[0], axis=1))
    assert N[0] > N[1] > N[2] > N[3], N


# ------------------------------------------------------------ g. derivative

@pytest.mark.parametrize('form', VDW_FORMS)
def test_jacfwd_wrt_hamaker_finite_and_matches_fd(xk, form):
    """d(total N)/d(hamaker) from jacfwd is finite at H and at 0 (the
    double-where in sqrt(A')) and agrees with a central difference."""
    Nk, Mk, Gc = _state(xk, MODES)
    step = _coag('euler_fixed', coag_vdw_form=form)

    def f(h):
        return step(Nk, Mk, Gc, xk, *ENV, coag_hamaker=h)[0].sum()

    g = float(jax.jacfwd(f)(H))
    assert np.isfinite(g) and g < 0.0
    eps = 1e-3 * H
    fd = (float(f(H + eps)) - float(f(H - eps))) / (2 * eps)
    assert g == pytest.approx(fd, rel=1e-5)
    # At exactly 0 the tangent is finite but is NOT the one-sided derivative:
    # sqrt(A') in Einf has an infinite slope there, which the double-where
    # drops (tangent 0 on that term). Only finiteness is promised.
    g0 = float(jax.jacfwd(f)(0.0))
    assert np.isfinite(g0)
    # E-factors themselves: no NaN tangent at Ared = 0
    t = jax.jacfwd(lambda h: calc_vdw_enhancement(jnp.array([2e-9, 40e-9]), 217.0, h))(0.0)
    assert all(np.all(np.isfinite(np.asarray(x))) for x in t)


# ------------------------------------------------------------ h. arguments

def test_invalid_vdw_form_raises(xk):
    for bad in ('Sceats', 'hard', '', None):
        with pytest.raises(ValueError, match='vdw_form'):
            check_vdw_form(bad)
    with pytest.raises(ValueError, match='vdw_form'):
        _coag('euler_fixed', coag_vdw_form='hard_sphere')
    d, D, ck = _props([2e-9, 30e-9], 250.0, 1e5)
    with pytest.raises(ValueError, match='vdw_form'):
        calc_coagulation_kernel(d, D, ck, 1e6, 250.0, H, 'bogus')


def test_hamaker_without_temp_raises():
    d, D, ck = _props([2e-9, 30e-9], 250.0, 1e5)
    with pytest.raises(ValueError, match='temp'):
        calc_coagulation_kernel(d, D, ck, 1e6, hamaker=H)


def test_negative_or_nonfinite_hamaker_rejected(xk):
    check_coag_hamaker(None)
    check_coag_hamaker(0.0)
    check_coag_hamaker(H)
    for bad in (-1e-20, float('nan'), float('inf'), np.array([H, -H])):
        with pytest.raises(ValueError, match='coag_hamaker'):
            check_coag_hamaker(bad)
    Nk, Mk, _ = _state(xk, MODES)
    for fn, kw in ((coag_euler_step, {}), (euler_step, {}), (heun_step, {}),
                   (diffrax_step, dict(n_substeps=1))):
        with pytest.raises(ValueError, match='coag_hamaker'):
            fn(Nk, Mk, xk, ENV[0], ENV[1], BOXVOL, 60.0, coag_hamaker=-1e-20, **kw)
    # a traced value passes the check (and must not break tracing)
    jax.jit(lambda h: check_coag_hamaker(h) or h)(H)


def test_kwarg_is_known(xk):
    """No 'unknown kwargs' warning for coag_hamaker."""
    import warnings
    Nk, Mk, Gc = _state(xk, MODES)
    with warnings.catch_warnings():
        warnings.simplefilter('error', UserWarning)
        _coag('euler_fixed', jit=False)(Nk, Mk, Gc, xk, *ENV, coag_hamaker=H)
