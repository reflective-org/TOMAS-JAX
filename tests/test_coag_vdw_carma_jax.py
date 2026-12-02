"""Chan & Mozurkewich (2001) van der Waals enhancement: TOMAS-JAX against the
carma-jax kernel (setup_ckern_jit, use_vw), ratios K_vdw / K_hs.

Both codes get the same radii, mass, density, temperature and pressure (the
TOMAS 40-bin grid, pure sulfate with calc_density; CARMA in CGS with its
Sutherland viscosity and the Hamaker constant it hardcodes, 6.4e-13 erg =
HAMAKER_H2SO4). The comparison is of ratios, so the hard-sphere kernel each
code uses cancels to first order; it does not cancel exactly, because both
the Fuchs/Dahneke transition and the form of the reduced Hamaker term
differ (below). TOMAS vdw_form='carma-vdw' reproduces what carma-jax computes
(K_cont beta(Kn E0/Einf), no E0 factor). 'chan2001' is the paper's own
kernel (Sceats interpolation, usual Cunningham diffusivity) and is compared
against its own hard-sphere kernel.

Measured (40 bins, pure H2SO4 particles, 2.3 nm to 15 um dry, pairs of all
bins):

* Gravitational term: CARMA's cgr is negligible for bins <= 20 (kernel
  change <= 2.4e-5 for Dp <= ~0.25 um) but not over the whole grid (kernel
  change up to 380x for 15 um pairs, ratio change up to 0.011 at 298 K and
  0.019 at 217 K). It is removed (vf = 0) for the comparison, so the
  Brownian term is compared alone; the test checks both facts.
* Hard-sphere shape, CARMA / TOMAS Brownian kernel: 1.0002-1.006 for bins
  0-5 (Dp <= 7 nm), growing to 1.0-2.05 over the grid (CARMA's Fuchs delta
  against TOMAS's Dahneke beta; 1.6 for equal 15 um pairs in the continuum
  limit, where both should agree; a carma-jax/Fortran property, not ours).
* Ratio difference |K_vdw/K_hs (CARMA) - K_vdw/K_hs (TOMAS carma form)|:
  298 K / 101325 Pa max 0.209 (0.038 for bins 0-5, 0.209 bins 6-13, 0.165
  bins 14-23, 0.038 bins 24-39); 217 K / 5500 Pa max 0.236 (0.0004, 0.058,
  0.236, 0.148). Largest where the transition regime sits (Dp ~ 10-400 nm,
  and shifted with pressure). Ratios themselves span 1.00-1.82 (298 K) and
  1.00-1.90 (217 K), so the tolerances below are loose (0.25 overall) but
  pin the agreement in the free-molecular limit (bins 0-5, 0.06 at 298 K,
  1e-3 at 217 K) and the ratio shape.
* chan2001 ratio / (carma-jax ratio * E0): 1 within 0.030 (298 K) and 0.0031
  (217 K) in the free-molecular bins 0-5; 0.874-0.999 over the grid.
"""
import numpy as np
import pytest

import jax.numpy as jnp

from tomas_jax.core.config import make_grid, ICOMP, NBINS, SRTSO4
from tomas_jax.physics.properties import calc_particle_properties
from tomas_jax.physics.coagulation_kernel import (
    calc_coagulation_kernel, calc_vdw_enhancement, HAMAKER_H2SO4)

pytest.importorskip(
    "carma", reason="carma-jax not installed: uv sync --extra validation")
from carma.setup_ckern import setup_ckern_jit  # noqa: E402
from carma.setup_vf import setup_vf_jit  # noqa: E402

CASES = [(298.0, 101325.0), (217.0, 5500.0)]
# Measured max |ratio difference| per case and bin block (see docstring),
# with ~20% headroom: (overall, bins 0-5)
RATIO_TOL = {298.0: (0.25, 0.06), 217.0: (0.28, 1e-3)}
_CACHE = {}


def _kernels(T, P):
    if (T, P) in _CACHE:
        return _CACHE[(T, P)]
    xk = np.asarray(make_grid())
    xm = np.sqrt(xk[:-1] * xk[1:])                      # [kg] per particle
    Nk = jnp.full(NBINS, 1e3)
    Mk = jnp.zeros((NBINS, ICOMP)).at[:, SRTSO4].set(Nk * jnp.asarray(xm))
    Dpk, Dk, ck = calc_particle_properties(Nk, Mk, T, P)
    Dp = np.asarray(Dpk)
    rho = xm / (np.pi / 6.0 * Dp ** 3)                  # [kg/m3], same mass and Dp
    t = jnp.array([T])
    rhoa = jnp.array([P * 10.0 / (8.3143e7 / 28.966 * T)])   # g/cm3
    zmet = jnp.ones(1)
    rmu = 1.8325e-4 / (t + 120.0) * (296.16 + 120.0) * (t / 296.16) ** 1.5
    r = jnp.asarray(Dp / 2.0 * 100.0)[None, :, None]    # cm
    rhop = jnp.asarray(rho / 1000.0)[None, :, None]     # g/cm3
    one = jnp.ones((NBINS, 1))
    vf, re, bpm = setup_vf_jit(t, rhoa, zmet, rmu, r, rhop, one, one)
    rm = jnp.asarray(xm * 1e3)[:, None]                 # g

    def ck_(use_vw, vf_):
        K = setup_ckern_jit(t, rhoa, zmet, rmu, r, one, one, bpm, rm, re, vf_,
                            1.0, use_vw=use_vw)
        return np.asarray(K)[0, :, :, 0, 0]             # cm3/s

    vw = jnp.array([[True]])
    out = dict(
        Dp=Dp, Dpk=Dpk, Dk=Dk, ck=ck,
        hs_g=ck_(None, vf), vw_g=ck_(vw, vf),           # with gravity
        hs=ck_(None, vf * 0.0), vw=ck_(vw, vf * 0.0),   # Brownian only
        Kt=np.asarray(calc_coagulation_kernel(Dpk, Dk, ck, 1.0)),   # cm3/s
        Kc={f: np.asarray(calc_coagulation_kernel(
            Dpk, Dk, ck, 1.0, T, HAMAKER_H2SO4, f, pres=P)) for f in ('chan2001', 'carma-vdw')},
        Kc0=np.asarray(calc_coagulation_kernel(       # paper hard spheres
            Dpk, Dk, ck, 1.0, T, 0.0, 'chan2001', pres=P)),
    )
    _CACHE[(T, P)] = out
    return out


@pytest.mark.parametrize("T,P", CASES)
def test_gravity_term_negligible_for_small_bins(T, P):
    d = _kernels(T, P)
    g = np.abs(d['hs_g'] - d['hs']) / d['hs']
    assert g[:21, :21].max() < 1e-4                      # measured 2.3e-5
    assert g.max() > 1.0                                 # not negligible for 15 um pairs
    # effect on the ratio over the whole grid (measured 0.011 / 0.019)
    assert np.abs(d['vw_g'] / d['hs_g'] - d['vw'] / d['hs']).max() < 0.03


@pytest.mark.parametrize("T,P", CASES)
def test_hard_sphere_shape_difference_measured(T, P):
    d = _kernels(T, P)
    s = d['hs'] / d['Kt']
    # free-molecular bins agree to 1% (measured 1.0002-1.006), overall within 2.1
    assert np.abs(s[:6, :6] - 1.0).max() < 0.01
    assert 0.99 < s.min() and s.max() < 2.1             # measured 1.0 to 2.05


@pytest.mark.parametrize("T,P", CASES)
def test_ratio_matches_carma_jax(T, P):
    d = _kernels(T, P)
    rc = d['vw'] / d['hs']
    rt = d['Kc']['carma-vdw'] / d['Kt']
    tol_all, tol_small = RATIO_TOL[T]
    diff = np.abs(rc - rt)
    assert diff.max() < tol_all                          # measured 0.209 / 0.236
    assert diff[:6, :6].max() < tol_small                # measured 0.038 / 4e-4
    # both enhance, within the same envelope, and agree on the trend
    assert rc.min() >= 1.0 and rt.min() >= 1.0
    assert rc.max() < 2.0 and rt.max() < 2.0
    assert abs(rc.max() - rt.max()) < 0.01               # 1.819 vs 1.817 / 1.896 vs 1.896
    # small-particle pairs are enhanced more than 15 um pairs, in both
    assert np.diag(rt)[8:].max() > np.diag(rt)[-1]
    assert np.diag(rc)[8:].max() > np.diag(rc)[-1]


@pytest.mark.parametrize("T,P", CASES)
def test_chan2001_is_carma_jax_times_e0_in_free_molecular_limit(T, P):
    """'chan2001' (the paper's kernel, against its own hard spheres) is the
    enhancement CARMA would give with the E0 factor it omits. Exact only in
    the free-molecular limit (chan2001 -> Einf, carma-jax -> Einf/E0): bins 0-5
    measured 0.030 (298 K) and 0.0031 (217 K) off. Elsewhere the Sceats and
    CARMA Fuchs transitions differ: chan2001 / (carma-jax E0) measured
    0.882-0.999 (298 K) and 0.874-0.999 (217 K)."""
    d = _kernels(T, P)
    E0, _ = calc_vdw_enhancement(d['Dpk'], T, HAMAKER_H2SO4)
    x = (d['Kc']['chan2001'] / d['Kc0']) / (d['vw'] / d['hs'] * np.asarray(E0))
    tol_small = {298.0: 0.04, 217.0: 0.005}[T]
    assert np.abs(x[:6, :6] - 1.0).max() < tol_small
    assert 0.85 < x.min() and x.max() < 1.001
