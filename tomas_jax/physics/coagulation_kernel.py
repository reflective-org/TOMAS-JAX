"""Coagulation kernel calculation with float64 precision.

Port of multicoag.f lines 194-205.
Refactored to use JAX broadcasting for high-performance XLA compilation.

References:
    Seinfeld & Pandis (S&P) "Atmospheric Chemistry and Physics"
    - Equation 12.46: Brownian coagulation coefficient
    - Equation 12.50: Non-continuum correction factor (beta)
    - Equation 12.51: Knudsen number
"""
import jax
# float64 enforced by core/config.py
import jax.numpy as jnp
from typing import Optional, Union

from ..core.config import KB, PI
from .properties import calc_air_properties

# Van der Waals enhancement, Chan & Mozurkewich (2001) Eqs. 29-31 (their fits
# to the Sceats theory; Sceats 1989 itself was not used):
# A' = A/(kT) 4 Di Dj/(Di+Dj)^2, x = ln(1+A'),
# E(0)   = 1 + A1 x + A3 x^3                               (continuum),
# E(inf) = 1 + sqrt(A'/3)/(1 + B0 sqrt(A')) + B1 x + B3 x^3 (free molecular).
VDW_A1 = 0.0757
VDW_A3 = 0.0015
VDW_B0 = 0.0151
VDW_B1 = -0.186
VDW_B3 = -0.0163
HAMAKER_H2SO4 = 6.4e-20   # [J] = 6.4e-13 erg, H2SO4/H2O (Chan & Mozurkewich 2001)
VDW_FORMS = ('chan2001', 'carma-vdw')


# Cunningham slip correction for the 'chan2001' kernel, Cc = 1 + Kn (A + B
# exp(-C/Kn)), Kn = 2 mfp/Dp (Seinfeld & Pandis 2016 Eq. 9.34, Allen & Raabe
# 1982). Chan & Mozurkewich do not name their correction; this is the usual
# one and reproduces their Fig. 5 curves. TOMAS's hard-sphere path keeps the
# Fortran Phillips (1975) form (properties.calc_diffusivity_vectorized).
CC_A = 1.257
CC_B = 0.4
CC_C = 1.1


def check_vdw_form(vdw_form):
    if vdw_form not in VDW_FORMS:
        raise ValueError(
            f"vdw_form must be one of {VDW_FORMS}, got {vdw_form!r}")


def calc_vdw_enhancement(Dpk, temp, hamaker):
    """Chan & Mozurkewich (2001) van der Waals enhancement factors.

    Args:
        Dpk: Particle diameters [m], shape (n,)
        temp: Temperature [K]
        hamaker: Hamaker constant [J] (HAMAKER_H2SO4 = 6.4e-20); scalar,
            may be traced.

    Returns:
        (E0, Einf): continuum and free-molecular enhancement, shape (n, n).
        Both are exactly 1 for hamaker = 0; the square roots use a
        double-where so tangents are finite there.
    """
    Di, Dj = Dpk[:, None], Dpk[None, :]
    Ared = hamaker / (KB * temp) * 4.0 * Di * Dj / jnp.square(Di + Dj)
    pos = Ared > 0.0
    safe = jnp.where(pos, Ared, 1.0)
    sq = jnp.where(pos, jnp.sqrt(safe), 0.0)
    x = jnp.log1p(Ared)
    E0 = 1.0 + VDW_A1 * x + VDW_A3 * x ** 3
    Einf = (1.0 + sq / jnp.sqrt(3.0) / (1.0 + VDW_B0 * sq)
            + VDW_B1 * x + VDW_B3 * x ** 3)
    return E0, Einf


def calc_cunningham_diffusivity(Dpk, temp, pres):
    """Particle diffusivity [m2/s] with the usual Cunningham correction
    (CC_A, CC_B, CC_C), air viscosity and mean free path from
    calc_air_properties. Used only by the 'chan2001' kernel."""
    mu, mfp = calc_air_properties(temp, pres)
    Kn = 2.0 * mfp / Dpk
    Cc = 1.0 + Kn * (CC_A + CC_B * jnp.exp(-CC_C / Kn))
    return KB * temp * Cc / (3.0 * PI * mu * Dpk)


def _vdw_kernel_phys(Dpk, Dk, ck, temp, pres, hamaker, vdw_form):
    """vdW-enhanced kernel [m3/s], shape (n, n) (see calc_coagulation_kernel)."""
    check_vdw_form(vdw_form)
    if temp is None:
        raise ValueError("hamaker requires temp")
    E0, Einf = calc_vdw_enhancement(Dpk, temp, hamaker)
    Dpk_i, Dpk_j = Dpk[:, None], Dpk[None, :]
    c_pair = jnp.sqrt(jnp.square(ck[:, None]) + jnp.square(ck[None, :]))
    if vdw_form == 'carma-vdw':
        # TOMAS Dahneke form with the thermal speed scaled by Einf/E0 (the
        # CARMA sticking-coefficient substitution), no E0 factor.
        Dij = Dk[:, None] + Dk[None, :]
        Kn = 4.0 * Dij / (c_pair * (Dpk_i + Dpk_j)) * E0 / Einf
        beta = (1.0 + Kn) / (1.0 + 2.0 * Kn * (1.0 + Kn))
        return 2.0 * jnp.pi * (Dpk_i + Dpk_j) * Dij * beta
    # 'chan2001': Chan & Mozurkewich (2001) Eqs. 25-28 (Sceats interpolation)
    # with the usual Cunningham diffusivity. The paper writes k for identical
    # particles, half the pair kernel used here, so K_K and K_D are 2x Eqs.
    # 25-26; t = K_K/(2 K_D) is unchanged. sqrt(1+t^2) - t is written as
    # 1/(sqrt(1+t^2) + t) to avoid cancellation in the continuum (large t).
    if pres is None:
        raise ValueError("vdw_form='chan2001' requires pres")
    D = calc_cunningham_diffusivity(Dpk, temp, pres)
    Dij = D[:, None] + D[None, :]
    Rij = 0.5 * (Dpk_i + Dpk_j)
    K_K = jnp.pi * jnp.square(Rij) * c_pair * Einf
    K_D = 4.0 * jnp.pi * Rij * Dij * E0
    t = K_K / (2.0 * K_D)
    return K_K / (jnp.sqrt(1.0 + jnp.square(t)) + t)


def calc_coagulation_kernel(
    Dpk: jnp.ndarray,
    Dk: jnp.ndarray,
    ck: jnp.ndarray,
    boxvol: Union[float, jnp.ndarray],
    temp: Optional[Union[float, jnp.ndarray]] = None,
    hamaker: Optional[Union[float, jnp.ndarray]] = None,
    vdw_form: str = 'chan2001',
    pres: Optional[Union[float, jnp.ndarray]] = None,
) -> jnp.ndarray:
    """Calculate coagulation kernel matrix for all bin pairs.

    Implements Brownian coagulation with non-continuum correction (Fuchs).
    Uses implicit broadcasting (O(1) memory overhead) instead of meshgrid.

    Args:
        Dpk: Particle diameters [m], shape (ibins,)
        Dk: Diffusivities [m²/s], shape (ibins,)
        ck: Mean thermal speeds [m/s], shape (ibins,)
        boxvol: Grid cell volume [cm³] (Scalar)
        temp: Temperature [K]; required with hamaker.
        hamaker: None (default) = hard spheres, the unchanged Fortran path.
            Otherwise a Hamaker constant [J] (traced scalar allowed) that
            adds the Chan & Mozurkewich (2001) van der Waals enhancement
            to every bin pair (docs/coagulation_vdw.md).
        vdw_form: Static. 'chan2001' (paper): the whole kernel of Chan &
            Mozurkewich (2001) Eqs. 25-31, Sceats transition interpolation
            with E0 K_D and Einf K_FM, and the usual Cunningham diffusivity
            (calc_cunningham_diffusivity; Dk is not used). hamaker = 0 gives
            the paper's hard-sphere kernel, not the TOMAS one. 'carma-vdw': TOMAS
            kernel K_cont beta(Kn E0/Einf) as CARMA/carma-jax compute it
            (no E0 factor).
        pres: Pressure [Pa]; required with vdw_form='chan2001'.

    Returns:
        kij: Coagulation kernel [s⁻¹], shape (ibins, ibins)
             Normalized by grid cell volume for use with total particle number.
    """
    # 1. Broadcasting Setup
    # Reshape arrays to (N, 1) and (1, N) to trigger implicit broadcasting
    # i represents rows (receiving bin), j represents columns (colliding bin)
    Dpk_i, Dpk_j = Dpk[:, None], Dpk[None, :]
    Dk_i, Dk_j = Dk[:, None], Dk[None, :]
    ck_i, ck_j = ck[:, None], ck[None, :]

    # 2. Physics Calculations (Seinfeld & Pandis Ch 12)
    
    # Denominator for Kn (Mean thermal speed of the pair)
    # S&P 12.51 denominator: sqrt(ci^2 + cj^2)
    # Use jnp.square for efficiency over jnp.power
    c_pair = jnp.sqrt(jnp.square(ck_i) + jnp.square(ck_j))
    
    # Knudsen number
    # Dpk > 0 guaranteed by properties.py (mp clamped to 1e-25 for empty bins).
    Kn = (4.0 * (Dk_i + Dk_j)) / (c_pair * (Dpk_i + Dpk_j))

    # Beta correction factor (Fuchs form)
    # S&P 12.50
    beta = (1.0 + Kn) / (1.0 + 2.0 * Kn * (1.0 + Kn))

    # Uncorrected Brownian kernel (Continuum limit)
    # S&P 12.46 (without beta)
    K_continuum = 2.0 * jnp.pi * (Dpk_i + Dpk_j) * (Dk_i + Dk_j)
    
    # Final Kernel [m³/s]
    kij_phys = K_continuum * beta

    if hamaker is not None:
        kij_phys = _vdw_kernel_phys(Dpk, Dk, ck, temp, pres, hamaker, vdw_form)
        return kij_phys * 1.0e6 / boxvol

    # 3. Unit Conversion
    # Convert m³/s -> cm³/s (factor 1e6)
    # Divide by boxvol [cm³] to get frequency [s⁻¹]
    kij = kij_phys * 1.0e6 / boxvol

    return kij


def calc_single_kernel_element(
    Dpk_i: float,
    Dpk_j: float,
    Dk_i: float,
    Dk_j: float,
    ck_i: float,
    ck_j: float,
    boxvol: float,
    temp=None,
    hamaker=None,
    vdw_form: str = 'chan2001',
    pres=None,
) -> float:
    """Calculate single coagulation kernel element for bins i and j.
    
    Scalar implementation for unit testing and verification.
    Mathematically identical to the vectorized version.
    """
    # S&P 12.51
    # OPTIMIZATION: Updated to use jnp.square to match vectorized version
    c_pair = jnp.sqrt(jnp.square(ck_i) + jnp.square(ck_j))
    
    Kn = (4.0 * (Dk_i + Dk_j)) / (c_pair * (Dpk_i + Dpk_j))

    # S&P 12.50
    beta = (1.0 + Kn) / (1.0 + 2.0 * Kn * (1.0 + Kn))

    # S&P 12.46
    K_cont = 2.0 * jnp.pi * (Dpk_i + Dpk_j) * (Dk_i + Dk_j)
    kij_phys = K_cont * beta

    if hamaker is not None:
        kij_phys = _vdw_kernel_phys(
            jnp.asarray([Dpk_i, Dpk_j]), jnp.asarray([Dk_i, Dk_j]),
            jnp.asarray([ck_i, ck_j]), temp, pres, hamaker, vdw_form)[0, 1]

    return kij_phys * 1.0e6 / boxvol