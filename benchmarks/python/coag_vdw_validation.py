"""Van der Waals coagulation enhancement: TOMAS-JAX vs Chan & Mozurkewich (2001) and carma-jax.

Panel (a): the rate constant of Chan & Mozurkewich (2001, J. Aerosol Sci. 32,
321-339), Fig. 5, for equal-size H2SO4/H2O particles at 298 K and 1 atm,
radius 20-65 nm: digitized measurements (+-1 sigma), the paper's Sceats curve
with A = 6.4e-13 erg (Eqs. 25-31), the paper's Fuchs and Sceats hard-sphere
curves, and the TOMAS kernel with ``coag_vdw_form`` 'chan2001' (the paper's
kernel: Sceats interpolation, usual Cunningham diffusivity; it must reproduce
the paper curve) and 'carma-vdw', and as hard spheres (Dahneke form,
``coag_hamaker=None``). Enhancement factors are each form against its own hard
spheres: 'chan2001' at hamaker = 0, 'carma-vdw' against TOMAS's kernel.

Panel (b): enhancement factor K_vdw / K_hs against diameter 1.7 nm - 1 um for
equal pairs and for a 1.7 nm particle meeting a particle of diameter D, at
298 K / 101325 Pa and 217 K / 5500 Pa, both forms, with the ratio computed by
carma-jax's Brownian kernel overlaid, with the sqrt(2) in front of its Fuchs
delta removed (``_carma_brownian``, a line-for-line transcription of
``carma.setup_ckern.setup_ckern_jit``; with the sqrt(2) kept it must match
setup_ckern_jit to 1e-10, which the script checks).

Convention (panel a).  The paper writes every rate constant "as for
coagulation between identical particles" (Eq. 10: dM/dt contains -2 kC M^2,
so d[D]/dt = kC M^2).  Its Eq. 26 gives kD = 2 pi (ai+aj) Dij E(0), which for
ai = aj = a is 8 pi a D E(0): half the usual pair kernel K = 4 pi (ai+aj)
(Di+Dj).  TOMAS's kij (K_continuum = 2 pi (Dp_i+Dp_j)(D_i+D_j)) is the usual
K, so paper k = K_TOMAS / 2 (checked below against the Fuchs dotted line, ~0.9e-9
at 20 nm falling to ~0.65e-9 at 65 nm).

Usage (from the repository root, with carma-jax installed)::

    uv sync --extra dev --extra validation
    python -m benchmarks.python.coag_vdw_validation
"""
import os
import sys

import numpy as np

# carma-jax is needed by main() only; the data and paper formulas below are
# also imported by coag_vdw_alam.py, which must not depend on it.
try:
    import carma  # noqa: F401
    from carma.setup_ckern import setup_ckern_jit
    from carma.setup_vf import setup_vf_jit
    from carma.constants import BK as BK_CARMA, PI as PI_CARMA
    _CARMA_IMPORT_ERROR = None
except ImportError as e:  # pragma: no cover
    _CARMA_IMPORT_ERROR = e


def _require_carma():
    if _CARMA_IMPORT_ERROR is not None:
        raise ImportError(
            "carma-jax is required for coag_vdw_validation. "
            "Install it with `uv sync --extra dev --extra validation` "
            "(carma-jax @ git+https://github.com/reflective-org/carma-jax@a2dc083)."
        ) from _CARMA_IMPORT_ERROR

import jax.numpy as jnp
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from tomas_jax.core.config import KB, PI, R_GAS, MOLAR_MASS_AIR
from tomas_jax.physics.coagulation_kernel import (
    HAMAKER_H2SO4, VDW_A1, VDW_A3, VDW_B0, VDW_B1, VDW_B3,
    calc_coagulation_kernel, calc_vdw_enhancement)
from tomas_jax.physics.properties import calc_air_properties, calc_diffusivity_vectorized

OUT_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(
    os.path.abspath(__file__)))), "benchmarks", "results", "coag_vdw")

# ---------------------------------------------------------------------------
# Digitized measurements, Chan & Mozurkewich (2001) Fig. 5 (p. 333).
# APPROXIMATE: read from a 250 dpi render of the PDF by locating marker centres
# and error-bar caps (caps hidden under the fit curve were inferred from the
# symmetric bar, which every clearly visible bar is), typically +-0.01 in k and
# +-0.05 nm in radius.  k in 1e-9 cm^3/s, sigma = 1-sigma half bar.
# Marker: o = 72.5 wt%, s = 72.2 wt%, t = 71.7 wt% H2SO4.
# ---------------------------------------------------------------------------
FIG5_WT = {"o": 72.5, "s": 72.2, "t": 71.7}
FIG5_DATA = [
    # marker, radius [nm], k [1e-9 cm3/s], sigma
    ("o", 24.74, 2.671, 0.529),
    ("s", 24.46, 2.064, 0.175),
    ("o", 27.35, 2.544, 0.529),
    ("s", 28.77, 1.565, 0.170),
    ("o", 32.69, 1.631, 0.487),
    ("s", 32.50, 1.304, 0.100),
    ("o", 34.21, 1.652, 0.212),
    ("o", 34.41, 1.573, 0.290),
    ("o", 35.17, 1.435, 0.240),
    ("s", 35.72, 1.443, 0.147),
    ("s", 36.26, 1.454, 0.140),
    ("s", 38.29, 1.270, 0.107),
    ("o", 38.79, 1.106, 0.110),
    ("o", 39.99, 1.350, 0.160),
    ("o", 41.50, 1.045, 0.120),
    ("s", 42.30, 1.505, 0.404),
    ("t", 42.50, 0.866, 0.327),
    ("o", 43.60, 1.004, 0.088),
    ("o", 44.49, 1.074, 0.098),
    ("o", 45.07, 1.077, 0.090),
    ("o", 45.31, 1.243, 0.180),
    ("o", 48.00, 1.003, 0.080),
    ("t", 48.56, 1.003, 0.080),
    ("o", 51.31, 0.963, 0.076),
    ("o", 54.40, 0.900, 0.074),
    ("o", 56.01, 0.961, 0.079),
    ("o", 56.51, 0.938, 0.078),
    ("o", 57.41, 1.015, 0.160),
    ("o", 63.64, 1.014, 0.153),
]

VW_HAM_ERG = 6.4e-13        # erg, CARMA's hardcoded Hamaker constant (= HAMAKER_H2SO4)
RHO_PAPER = 1640.0          # kg/m3, 72.5 wt% H2SO4 at 298 K (thermal speed, mass)
RHO_GRID = 1770.0           # kg/m3, TOMAS grid density (panel b)
T_A, P_A = 298.0, 101325.0
CASES_B = [(298.0, 101325.0), (217.0, 5500.0)]
CM3_PER_M3 = 1.0e6
UNIT = 1.0e-9               # panel (a) y unit [cm3/s]


# ---------------------------------------------------------------------------
# Paper's own formulas (Eqs. 25-31) with Cunningham-corrected diffusivity
# ---------------------------------------------------------------------------
def air_props(T, P):
    eta = 1.716e-5 * (T / 273.15) ** 1.5 * (273.15 + 110.4) / (T + 110.4)   # Sutherland
    mfp = 2.0 * eta / (P * np.sqrt(8.0 * MOLAR_MASS_AIR / (np.pi * R_GAS * T)))
    return eta, mfp


def particle_D_c(Dp, T, P, rho):
    """Diffusivity with Cunningham correction (Allen & Raabe) and thermal speed."""
    eta, lam = air_props(T, P)
    kn = 2.0 * lam / Dp
    cc = 1.0 + kn * (1.257 + 0.4 * np.exp(-1.1 / kn))
    D = KB * T * cc / (3.0 * np.pi * eta * Dp)
    m = rho * np.pi / 6.0 * Dp ** 3
    c = np.sqrt(8.0 * KB * T / (np.pi * m))
    return D, c, m


def vdw_E(Ared):
    x = np.log1p(Ared)
    E0 = 1.0 + VDW_A1 * x + VDW_A3 * x ** 3
    sq = np.sqrt(Ared)
    Einf = 1.0 + np.sqrt(Ared / 3.0) / (1.0 + VDW_B0 * sq) + VDW_B1 * x + VDW_B3 * x ** 3
    return E0, Einf


def paper_sceats(a, T, P, rho, hamaker):
    """Eqs. 25-31 for ai = aj = a [m]; returns k [m3/s] (paper convention)."""
    D, c, _ = particle_D_c(2 * a, T, P, rho)
    Ared = hamaker / (KB * T) * 4 * a * a / (2 * a) ** 2
    E0, Einf = vdw_E(Ared) if hamaker > 0 else (1.0, 1.0)
    cij = np.sqrt(2.0) * c
    kK = (np.pi / 2.0) * (2 * a) ** 2 * cij * Einf          # Eq. 25
    kD = 2.0 * np.pi * (2 * a) * (2 * D) * E0               # Eq. 26
    psi = kK / (2.0 * kD)                                   # Eq. 28
    return kK * (np.sqrt(1.0 + psi ** 2) - psi)             # Eq. 27


def fuchs_hs(a, T, P, rho):
    """Fuchs (1964) hard-sphere k, identical-particle convention [m3/s] (= K/2)."""
    D, c, _ = particle_D_c(2 * a, T, P, rho)
    lam = 8.0 * D / (np.pi * c)
    g = (((2 * a + lam) ** 3 - (4 * a * a + lam ** 2) ** 1.5) / (6.0 * a * lam)) - 2 * a
    gij = np.sqrt(2.0) * g
    ra = 2 * a
    K = 4.0 * np.pi * ra * (2 * D) / (ra / (ra + gij) + 4.0 * (2 * D) / (np.sqrt(2.0) * c * ra))
    return 0.5 * K


# ---------------------------------------------------------------------------
# TOMAS kernel
# ---------------------------------------------------------------------------
def tomas_K(Dp, T, P, rho, hamaker=None, form="chan2001", boxvol=1.0):
    """Full kernel matrix [cm3/s for boxvol = 1] of particles of diameter Dp [m]."""
    Dp = jnp.asarray(Dp)
    mu, mfp = calc_air_properties(T, P)
    Dk = calc_diffusivity_vectorized(T, mu, Dp, mfp)
    mp = rho * PI / 6.0 * Dp ** 3
    ck = jnp.sqrt(8.0 * KB * T / (PI * mp))
    if hamaker is None:
        return np.asarray(calc_coagulation_kernel(Dp, Dk, ck, boxvol))
    return np.asarray(calc_coagulation_kernel(Dp, Dk, ck, boxvol, T, hamaker, form, pres=P))


# ---------------------------------------------------------------------------
# carma-jax Brownian enhancement ratio
# ---------------------------------------------------------------------------
def _carma_inputs(Dp, T, P, rho):
    """carma-jax inputs (CGS) for particles of diameter Dp [m]: NZ = NGROUP = 1,
    rrat = rprat = 1, bpm from setup_vf_jit, vf and re zeroed so the
    gravitational kernel drops out (Brownian part only)."""
    Dp = np.asarray(Dp, dtype=float)
    nb = len(Dp)
    t = jnp.array([T])
    rho_air_cgs = P * MOLAR_MASS_AIR / (R_GAS * T) * 1e-3       # g/cm3
    rhoa = jnp.array([rho_air_cgs])
    zmet = jnp.ones(1)
    eta = 1.716e-5 * (T / 273.15) ** 1.5 * (273.15 + 110.4) / (T + 110.4)
    rmu = jnp.array([eta * 10.0])                                # g/cm/s
    r_wet = jnp.asarray(Dp / 2 * 100.0).reshape(1, nb, 1)       # cm
    rhop = jnp.full((1, nb, 1), rho * 1e-3)                      # g/cm3
    rrat = jnp.ones((nb, 1))
    rprat = jnp.ones((nb, 1))
    rmass = jnp.asarray(rho * np.pi / 6 * Dp ** 3 * 1e3).reshape(nb, 1)   # g
    vf, re, bpm = setup_vf_jit(t, rhoa, zmet, rmu, r_wet, rhop, rrat, rprat)
    vf, re = jnp.zeros_like(vf), jnp.zeros_like(re)
    return (t, rhoa, zmet, rmu, r_wet, rrat, rprat, bpm, rmass, re, vf, 1.0)


def carma_ratio_jax(Dp, T, P, rho):
    """K_vdw / K_hs (Brownian part) from carma-jax setup_ckern_jit itself."""
    args = _carma_inputs(Dp, T, P, rho)
    k_vw = np.asarray(setup_ckern_jit(*args, use_vw=jnp.array([[True]])))[0, :, :, 0, 0]
    k_hs = np.asarray(setup_ckern_jit(*args, use_vw=None))[0, :, :, 0, 0]
    return k_vw / k_hs


def _carma_brownian(Dp, T, P, rho, use_vw, sqrt2):
    """carma-jax's Brownian kernel (setup_ckern.py, a2dc083) transcribed line
    for line for NZ = NGROUP = 1, with the factor in front of the Fuchs
    bracket selectable: sqrt2=True is carma-jax (and CARMA's setupckern.F90),
    delta = sqrt(2)/(6 r l) [(2r + l)^3 - (4r^2 + l^2)^(3/2)] - 2r;
    sqrt2=False drops the sqrt(2) (Jacobson 2005 Eq. 15.34 form)."""
    t, _, _, rmu, r_wet, _, _, bpm, rmass, _, _, cstick = _carma_inputs(Dp, T, P, rho)
    temp1 = BK_CARMA * t[0]
    r = r_wet[0, :, 0]
    diff = temp1 * bpm[0, :, 0] / (6.0 * PI_CARMA * rmu[0] * r)
    g = jnp.sqrt(8.0 * temp1 / (PI_CARMA * rmass[:, 0]))
    rlb = 8.0 * diff / (PI_CARMA * g)
    pre = jnp.sqrt(2.0) if sqrt2 else 1.0
    delt_p = (pre / (6.0 * r * rlb) * ((2.0 * r + rlb) ** 3
                                       - (4.0 * r ** 2 + rlb ** 2) ** 1.5) - 2.0 * r)
    r1, r2 = r[:, None], r[None, :]
    rp, dp = r1 + r2, diff[:, None] + diff[None, :]
    cst = cstick
    if use_vw:
        hp = VW_HAM_ERG / temp1 * (4.0 * r1 * r2 / rp ** 2)
        hpln = jnp.log(1.0 + hp)
        Enot = 1.0 + VDW_A1 * hpln + VDW_A3 * hpln ** 3
        Einf = (1.0 + jnp.sqrt(hp / 3.0) / (1.0 + VDW_B0 * jnp.sqrt(hp))
                + VDW_B1 * hpln + VDW_B3 * hpln ** 3)
        cst = Einf / Enot
    gg = jnp.sqrt(g[:, None] ** 2 + g[None, :] ** 2) * cst
    delt = jnp.sqrt(delt_p[:, None] ** 2 + delt_p[None, :] ** 2)
    return np.asarray(4.0 * PI_CARMA * rp * dp / (rp / (rp + delt) + 4.0 * dp / (gg * rp)))


def carma_ratio(Dp, T, P, rho, sqrt2=False):
    """K_vdw / K_hs of the transcribed carma-jax Brownian kernel; sqrt2=False
    (used in panel b) drops the sqrt(2) in the Fuchs delta."""
    return (_carma_brownian(Dp, T, P, rho, True, sqrt2)
            / _carma_brownian(Dp, T, P, rho, False, sqrt2))


# ---------------------------------------------------------------------------
def main():
    _require_carma()
    os.makedirs(OUT_DIR, exist_ok=True)
    data = np.array([(r, k, s) for _, r, k, s in FIG5_DATA])
    marks = [m for m, *_ in FIG5_DATA]
    if len(data) == 0 or not np.all(np.isfinite(data)):
        raise ValueError("digitized data table is empty or non-finite")
    rd, kd, sd = data.T

    # ----- panel (a) curves -------------------------------------------------
    r_nm = np.linspace(20.0, 65.0, 91)
    a = r_nm * 1e-9
    Dp = 2 * a
    to_unit = CM3_PER_M3 / UNIT                  # m3/s -> 1e-9 cm3/s
    curves = {}
    curves["paper_sceats_vdw"] = paper_sceats(a, T_A, P_A, RHO_PAPER, HAMAKER_H2SO4) * to_unit
    curves["paper_sceats_hs"] = paper_sceats(a, T_A, P_A, RHO_PAPER, 0.0) * to_unit
    curves["paper_fuchs_hs"] = fuchs_hs(a, T_A, P_A, RHO_PAPER) * to_unit

    def tomas_diag(Dp_arr, hamaker, form):
        # TOMAS K of equal pairs (the diagonal); paper k = K/2
        K = tomas_K(Dp_arr, T_A, P_A, RHO_PAPER, hamaker, form)
        return 0.5 * np.diag(K) / UNIT

    curves["tomas_chan2001"] = tomas_diag(Dp, HAMAKER_H2SO4, "chan2001")
    curves["tomas_carma"] = tomas_diag(Dp, HAMAKER_H2SO4, "carma-vdw")
    curves["tomas_hs"] = tomas_diag(Dp, None, "chan2001")
    curves["tomas_chan2001_hs"] = tomas_diag(Dp, 0.0, "chan2001")
    # carma-jax with vdW off (hard spheres), same particles; K/2 like the rest
    for s2, key in ((False, "carmajax_hs"), (True, "carmajax_hs_sqrt2")):
        curves[key] = 0.5 * np.diag(_carma_brownian(Dp, T_A, P_A, RHO_PAPER, False, s2)) / UNIT
    # carma-jax with vdW on: as released (sqrt(2), no E0), without sqrt(2), and
    # without sqrt(2) times the E0 it omits (equal sizes: E0 is one number per T)
    E0_eq = np.array([float(calc_vdw_enhancement(jnp.array([d, d]), T_A, HAMAKER_H2SO4)[0][0, 0])
                      for d in Dp])
    curves["carmajax_vdw_sqrt2"] = 0.5 * np.diag(_carma_brownian(Dp, T_A, P_A, RHO_PAPER, True, True)) / UNIT
    curves["carmajax_vdw"] = 0.5 * np.diag(_carma_brownian(Dp, T_A, P_A, RHO_PAPER, True, False)) / UNIT
    curves["carmajax_vdw_E0"] = curves["carmajax_vdw"] * E0_eq
    for key in ("carmajax_vdw_sqrt2", "carmajax_vdw", "carmajax_vdw_E0"):
        rel = curves[key] / curves["paper_sceats_vdw"]
        print(f"{key} (K/2): {curves[key][0]:.3f} / {curves[key][-1]:.3f} (20 / 65 nm); "
              f"/ paper curve {rel.min():.3f}-{rel.max():.3f}")
    print(f"carma-jax hard sphere (K/2), no sqrt(2): {curves['carmajax_hs'][0]:.3f} / "
          f"{curves['carmajax_hs'][-1]:.3f}; with sqrt(2): {curves['carmajax_hs_sqrt2'][0]:.3f} / "
          f"{curves['carmajax_hs_sqrt2'][-1]:.3f} (20 / 65 nm)")
    for k_, v in curves.items():
        if not np.all(np.isfinite(v)) or v.size == 0:
            raise ValueError(f"curve {k_} is empty or non-finite")

    # Convention check against the paper's dotted Fuchs line (text: ~0.9e-9 at
    # 20 nm falling to ~0.65e-9 at 65 nm; read from Fig. 5).
    f20, f65 = curves["paper_fuchs_hs"][0], curves["paper_fuchs_hs"][-1]
    print(f"Fuchs hard sphere (paper convention k = K/2): {f20:.3f} at 20 nm, {f65:.3f} at 65 nm "
          f"[1e-9 cm3/s]; paper Fig. 5 dotted line ~0.90 / ~0.65")
    print(f"Sceats hard sphere: {curves['paper_sceats_hs'][0]:.3f} / {curves['paper_sceats_hs'][-1]:.3f} "
          f"(Fig. 5 thin line ~1.03 / ~0.72)")
    print(f"Paper Sceats+vdW (A = 6.4e-13 erg): {curves['paper_sceats_vdw'][0]:.3f} / "
          f"{curves['paper_sceats_vdw'][-1]:.3f} (Fig. 5 thick line ~1.75 / ~0.92)")
    print(f"TOMAS Dahneke hard sphere (K/2): {curves['tomas_hs'][0]:.3f} / {curves['tomas_hs'][-1]:.3f}")

    # ----- table per measured point ----------------------------------------
    ad = rd * 1e-9
    paper_d = paper_sceats(ad, T_A, P_A, RHO_PAPER, HAMAKER_H2SO4) * to_unit
    chan2001_d = tomas_diag(2 * ad, HAMAKER_H2SO4, "chan2001")
    carma_d = tomas_diag(2 * ad, HAMAKER_H2SO4, "carma-vdw")
    hs_d = tomas_diag(2 * ad, None, "chan2001")
    fuchs_d = fuchs_hs(ad, T_A, P_A, RHO_PAPER) * to_unit
    chan2001hs_d = paper_sceats(ad, T_A, P_A, RHO_PAPER, 0.0) * to_unit
    print("\nPanel (a): per measured point (k in 1e-9 cm3/s; resid = (data - model)/sigma)")
    print(f"{'wt%':>5} {'r/nm':>6} {'k':>6} {'sig':>6} | {'paper':>6} {'TOMAS-sc':>8} {'sc/paper':>8} "
          f"{'res_paper':>9} {'res_sc':>7} | {'TOMAS-ca':>8} {'res_ca':>7} | {'TOMAS-hs':>8}")
    for i in range(len(rd)):
        print(f"{FIG5_WT[marks[i]]:5.1f} {rd[i]:6.2f} {kd[i]:6.3f} {sd[i]:6.3f} | "
              f"{paper_d[i]:6.3f} {chan2001_d[i]:8.3f} {chan2001_d[i]/paper_d[i]:8.3f} "
              f"{(kd[i]-paper_d[i])/sd[i]:9.2f} {(kd[i]-chan2001_d[i])/sd[i]:7.2f} | "
              f"{carma_d[i]:8.3f} {(kd[i]-carma_d[i])/sd[i]:7.2f} | {hs_d[i]:8.3f}")
    chi = {}
    for name, m in (("paper Sceats+vdW", paper_d), ("TOMAS 'chan2001'", chan2001_d),
                    ("TOMAS 'carma-vdw'", carma_d), ("TOMAS Dahneke hs", hs_d),
                    ("Fuchs hs (paper)", fuchs_d), ("Sceats hs (paper)", chan2001hs_d)):
        chi[name] = float(np.sum(((kd - m) / sd) ** 2))
    n = len(rd)
    print(f"\nchi-square vs digitized data (N = {n} points):")
    for name, c2 in chi.items():
        print(f"  {name:20s} chi2 = {c2:7.2f}  (chi2/N = {c2/n:5.2f})")
    ratio_sc = chan2001_d / paper_d
    print(f"TOMAS 'chan2001' / paper curve over the data radii: min {ratio_sc.min():.3f}, "
          f"max {ratio_sc.max():.3f}; over 20-65 nm: "
          f"{(curves['tomas_chan2001']/curves['paper_sceats_vdw']).min():.3f}-"
          f"{(curves['tomas_chan2001']/curves['paper_sceats_vdw']).max():.3f}")
    enh_paper = curves["paper_sceats_vdw"] / curves["paper_sceats_hs"]
    enh_tomas = curves["tomas_chan2001"] / curves["tomas_chan2001_hs"]
    print(f"Enhancement vs own hard spheres, 49-127 nm diameter (paper: 1.30-1.58): "
          f"paper formula {enh_paper[r_nm >= 24.5][0]:.3f}-{enh_paper[r_nm <= 63.5][-1]:.3f}, "
          f"TOMAS 'chan2001' {enh_tomas[r_nm >= 24.5][0]:.3f}-{enh_tomas[r_nm <= 63.5][-1]:.3f}, "
          f"TOMAS 'carma-vdw' {(curves['tomas_carma']/curves['tomas_hs'])[r_nm >= 24.5][0]:.3f}-"
          f"{(curves['tomas_carma']/curves['tomas_hs'])[r_nm <= 63.5][-1]:.3f}")

    # Fail loudly: bounds from the measured run (see docs/coagulation_vdw.md)
    def check(cond, msg):
        if not cond:
            raise AssertionError("coag_vdw_validation: " + msg)
    check(abs(f20 / 0.90 - 1) < 0.15, f"Fuchs convention at 20 nm {f20:.3f} not within 15% of ~0.90")
    check(abs(f65 / 0.65 - 1) < 0.15, f"Fuchs convention at 65 nm {f65:.3f} not within 15% of ~0.65")
    check(chi["paper Sceats+vdW"] / n < 2.0, "paper curve chi2/N >= 2 (digitization or reimplementation off)")
    check(abs(chi["TOMAS 'chan2001'"] - chi["paper Sceats+vdW"]) / n < 0.05,
          "TOMAS 'chan2001' chi2/N differs from the paper curve's by >= 0.05")
    check(chi["TOMAS 'chan2001'"] < chi["TOMAS Dahneke hs"], "'chan2001' no better than hard spheres")
    check(chi["TOMAS 'chan2001'"] < chi["TOMAS 'carma-vdw'"], "'chan2001' no better than 'carma-vdw'")
    # 'chan2001' is the paper's kernel: only TOMAS's viscosity power law
    # (Sutherland within 0.5%) separates it from the re-implemented curve
    check(0.995 <= ratio_sc.min() and ratio_sc.max() <= 1.002,
          f"TOMAS 'chan2001' / paper curve {ratio_sc.min():.4f}-{ratio_sc.max():.4f} outside 0.995-1.002")
    check(abs(enh_tomas[r_nm >= 24.5][0] - enh_paper[r_nm >= 24.5][0]) < 0.005
          and abs(enh_tomas[r_nm <= 63.5][-1] - enh_paper[r_nm <= 63.5][-1]) < 0.005,
          "TOMAS 'chan2001' enhancement differs from the paper formula by >= 0.005")

    # ----- panel (b) --------------------------------------------------------
    Dgrid = np.concatenate([[1.7e-9], np.logspace(np.log10(1.7e-9), -6, 120)[1:]])
    npz = {"r_nm": r_nm, "data_r_nm": rd, "data_k": kd, "data_sigma": sd,
           "data_marker": np.array(marks), "Dgrid": Dgrid}
    npz.update({f"a_{k_}": v for k_, v in curves.items()})
    b_rows = []
    fig_b = {}
    fig_c = {}
    fig_b_none = {}
    for (T, P) in CASES_B:
        tag = f"{int(T)}K_{int(P)}Pa"
        K_hs = {"carma-vdw": tomas_K(Dgrid, T, P, RHO_GRID),                       # TOMAS hard spheres
                "chan2001": tomas_K(Dgrid, T, P, RHO_GRID, 0.0, "chan2001")}  # paper hard spheres
        # Check the transcription: with the sqrt(2) it must be carma-jax itself
        r_jax = carma_ratio_jax(Dgrid, T, P, RHO_GRID)
        r_tr = carma_ratio(Dgrid, T, P, RHO_GRID, sqrt2=True)
        err = np.abs(r_tr / r_jax - 1.0).max()
        print(f"[{tag}] transcribed carma-jax kernel (with sqrt(2)) vs setup_ckern_jit: max rel {err:.1e}")
        if not err < 1e-10:
            raise AssertionError(f"carma-jax transcription differs from setup_ckern_jit by {err:.2e}")
        r_carma = carma_ratio(Dgrid, T, P, RHO_GRID, sqrt2=False)   # panel (b): no sqrt(2)
        # panel (c): vdW off, absolute hard-sphere kernels against carma-jax
        Kj = {s2: _carma_brownian(Dgrid, T, P, RHO_GRID, False, s2) for s2 in (False, True)}
        for name, num, s2 in (("tomas_hs", K_hs["carma-vdw"], False),
                              ("tomas_hs_sqrt2", K_hs["carma-vdw"], True),
                              ("chan2001_hs", K_hs["chan2001"], False)):
            R = num / Kj[s2]
            if not np.all(np.isfinite(R)):
                raise ValueError(f"non-finite panel (c) data {tag} {name}")
            for pair, sel in (("equal", np.diag(R)), ("1.7nm+D", R[0, :])):
                npz[f"c_{tag}_{name}_{pair}"] = sel
                fig_c[(tag, name, pair)] = sel
            print(f"[{tag}] vdW off, {name} / carma-jax{' (with sqrt 2)' if s2 else ' (no sqrt 2)'}: "
                  f"all pairs {R.min():.4f}-{R.max():.4f}, equal {np.diag(R).min():.4f}-"
                  f"{np.diag(R).max():.4f}")
        for pair, a_, b_ in (("equal", np.diag(r_carma), np.diag(r_jax)),
                             ("1.7nm+D", r_carma[0, :], r_jax[0, :])):
            npz[f"b_{tag}_carmajax_sqrt2_{pair}"] = b_
            print(f"[{tag}] {pair}: carma-jax ratio without/with sqrt(2): "
                  f"{(a_ / b_).min():.4f}-{(a_ / b_).max():.4f}")
        # CARMA-JAX as retrieved (vdW on, sqrt(2), no E0) over TOMAS hard spheres
        fig_b_none[(tag, "carma_asis")] = (
            _carma_brownian(Dgrid, T, P, RHO_GRID, True, True) / K_hs["carma-vdw"])
        for form in ("chan2001", "carma-vdw"):
            K_v = tomas_K(Dgrid, T, P, RHO_GRID, HAMAKER_H2SO4, form)
            R = K_v / K_hs[form]
            fig_b_none[(tag, form)] = K_v / K_hs["carma-vdw"]   # figure: vs coag_hamaker=None
            for pair, sel in (("equal", np.diag(R)), ("1.7nm+D", R[0, :])):
                npz[f"b_{tag}_{form}_{pair}"] = sel
                fig_b[(tag, form, pair)] = sel
        for pair, sel in (("equal", np.diag(r_carma)), ("1.7nm+D", r_carma[0, :])):
            npz[f"b_{tag}_carmajax_{pair}"] = sel
            fig_b[(tag, "carmajax", pair)] = sel
            ours = fig_b[(tag, "carma-vdw", pair)]
            if not (np.all(np.isfinite(sel)) and np.all(np.isfinite(ours))):
                raise ValueError(f"non-finite panel (b) data {tag} {pair}")
            for j in range(0, len(Dgrid), 12):
                b_rows.append((tag, pair, Dgrid[j], ours[j], sel[j], ours[j] / sel[j]))
            rel = ours / sel
            print(f"[{tag}] {pair}: TOMAS 'carma-vdw' / carma-jax (no sqrt 2)  min {rel.min():.4f}  max {rel.max():.4f}")
    print("\nPanel (b): TOMAS 'carma-vdw' ratio vs carma-jax ratio without sqrt(2) (every 12th diameter)")
    print(f"{'case':>16} {'pair':>8} {'D/nm':>9} {'TOMAS-carma':>12} {'carma-jax':>10} {'TOMAS/jax':>10}")
    for tag, pair, D, o, c_, rel in b_rows:
        print(f"{tag:>16} {pair:>8} {D*1e9:9.2f} {o:12.4f} {c_:10.4f} {rel:10.4f}")
    npz["Dgrid"] = Dgrid
    np.savez(os.path.join(OUT_DIR, "coag_vdw_curves.npz"), **npz)

    # ----- figure: (a) paper data and fit vs TOMAS; (b) TOMAS forms vs None --
    # carma-jax and the other hard-sphere forms are printed and saved above,
    # not plotted.
    C_CHAN, C_CARMA, C_HS = "#d95f02", "#7570b3", "#1b9e77"
    fig = plt.figure(figsize=(12, 9), constrained_layout=True)
    gs = fig.add_gridspec(2, 2)
    ax = fig.add_subplot(gs[0, :])
    shape = {"o": "o", "s": "s", "t": "^"}
    for m in "ost":
        sel = np.array([x == m for x in marks])
        ax.errorbar(rd[sel], kd[sel], yerr=sd[sel], fmt=shape[m], color="k", ms=5, capsize=2.5,
                    lw=1, label=f"Chan & Mozurkewich data, {FIG5_WT[m]} wt% (digitized, approx.)")
    ax.plot(r_nm, curves["paper_sceats_vdw"], color="0.6", lw=4, alpha=0.7,
            label="Chan & Mozurkewich fit (Sceats + vdW, A = 6.4e-13 erg)")
    ax.plot(r_nm, curves["tomas_chan2001"], color=C_CHAN, lw=1.8, ls="--",
            label="TOMAS 'chan2001'")
    ax.plot(r_nm, curves["carmajax_vdw_sqrt2"], color=C_CARMA, lw=1.8,
            label="CARMA-JAX (as retrieved: sqrt(2), no E0)")
    ax.plot(r_nm, curves["tomas_hs"], color=C_HS, lw=1.8, ls="-.",
            label="TOMAS hard sphere (coag_hamaker=None)")
    ax.set_xlim(20, 65); ax.set_ylim(0, 3.5)
    ax.set_xlabel("Radius [nm] (equal-size particles, 298 K, 1 atm)")
    ax.set_ylabel("Coagulation rate constant [1e-9 cm$^3$/s]\n(paper convention, K/2)")
    ax.set_title("(a) Chan & Mozurkewich (2001) Fig. 5")
    ax.legend(fontsize=8, ncol=2, loc="upper right")

    for col, (T, P) in enumerate(CASES_B):
        tag = f"{int(T)}K_{int(P)}Pa"
        axb = fig.add_subplot(gs[1, col])
        for form, c_, name in (("chan2001", C_CHAN, "TOMAS 'chan2001'"),):
            R = fig_b_none[(tag, form)]
            if not np.all(np.isfinite(R)):
                raise ValueError(f"non-finite panel (b) data {tag} {form}")
            axb.plot(Dgrid * 1e9, np.diag(R), color=c_, lw=2.2, label=f"{name}, equal sizes")
            axb.plot(Dgrid * 1e9, R[0, :], color=c_, lw=1.2, ls="--", label=f"{name}, 1.7 nm + D")
        Rj = fig_b_none[(tag, "carma_asis")]
        axb.plot(Dgrid * 1e9, np.diag(Rj), color=C_CARMA, lw=2.2, label="CARMA-JAX, equal sizes")
        axb.plot(Dgrid * 1e9, Rj[0, :], color=C_CARMA, lw=1.2, ls="--", label="CARMA-JAX, 1.7 nm + D")
        axb.axhline(1.0, color=C_HS, lw=1.5, ls="-.", label="TOMAS hard sphere (coag_hamaker=None)")
        axb.set_xscale("log")
        axb.set_xlabel("Diameter D [nm]")
        axb.set_ylabel("K / K_TOMAS(coag_hamaker=None)")
        axb.set_title(f"(b) {int(T)} K, {P/100:.0f} hPa")
        axb.legend(fontsize=8)
    png = os.path.join(OUT_DIR, "coag_vdw_validation.png")
    fig.savefig(png, dpi=150)
    print(f"\nwrote {png}\nwrote {os.path.join(OUT_DIR, 'coag_vdw_curves.npz')}")
    if not os.path.getsize(png) > 10000:
        raise RuntimeError("figure file suspiciously small")


if __name__ == "__main__":
    sys.exit(main())
