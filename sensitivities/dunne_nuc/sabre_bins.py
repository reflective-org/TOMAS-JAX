"""Map TOMAS-JAX size distributions onto SABRE measurement bins.

Source: Lyu et al. (2026), Science, doi:10.1126/science.adw8939, SuppMat
"Aerosol size distribution instruments" and "Data processing for particle
size distributions" (references/sabre/):

  - Inverted product: dN/dlogDp with 20 log-spaced intervals per decade,
    Dp from 0.003 to ~4 um (NMASS + UHSAS + CMASS combined).
  - NMASS: 5 cumulative CPC channels, minimum Dp 3, 8, 12, 27, 53 nm.
  - Sizes are dry (sample heated from ~220 K to >273 K; <10% water by mass,
    not corrected). Sizing is DES-calibrated (n = 1.44, close to H2SO4).
  - Inversion uncertainty in number: standard relative error < 8%,
    relative bias < +16% (Table S2).

Bin edges (2026-11-30). The paper gives no edge list. The SABRE AMP files name
the first bin by its centre, 3.0 nm, and SuppMat Fig. S19 draws the inversion
kernels at exactly 3.0 * 10^(i/20) nm (58 points per curve plus the first), so
the edges are 3 nm * 10^((i - 0.5)/20): first edge 2.83 nm, 63 bins to 4.0 um
(the paper's "0.003 to ~4.0 um"), the 12th edge at 10.0 nm. The files carry
the first 59 bins (to 2.52 um; CMASS reports up to 2.3 um). Before this date
the first edge was 3.0 nm (half a bin, 0.025 dex, too high; top edge 4.24 um).
Results saved before then are on the old edges. sabre_obs.EDGES_M is the same
grid.

NMASS channels. ``nmass_cumulative`` models them as sharp cutoffs at 3, 8, 12,
27 and 53 nm. The real counting efficiencies (Fig. S19, extracted to
data/nmass_kernel_s19.npz) are gradual: the 50 % points are 8.5, 8.5, 13.4, 26.7
and 53.3 nm on the bin-centre grid, and the "3 nm" channel counts 3 % at 3 nm and
29 % at 5 nm. ``nmass_from_dndlog`` applies the kernels to dN/dlogDp.

All functions are pure JAX, linear in Nk, and differentiable w.r.t. Nk
and Mk.
"""
import numpy as np
import jax.numpy as jnp

from tomas_jax.core.config import SRTSO4, SRTNH4, SRTH2O, SRTORG1, SRTORGLAST, PI
from tomas_jax.physics.density import calc_density
from tomas_jax.physics.radiative_forcing import h2so4_solution_density
from . import sabre_obs

SABRE_BINS_PER_DECADE = 20
SABRE_EDGES_M = 3e-9 * 10.0 ** ((np.arange(64) - 0.5) / SABRE_BINS_PER_DECADE)
SABRE_MID_M = np.sqrt(SABRE_EDGES_M[:-1] * SABRE_EDGES_M[1:])
NMASS_CUTOFFS_M = np.array([3.0, 8.0, 12.0, 27.0, 53.0]) * 1e-9
SABRE_NUMBER_REL_ERR = 0.08

# Nucleation-mode number N(2.8-10 nm): the first 11 SABRE bins (their 12th edge
# is 10.04 nm; it was 3-10.65 nm on the pre-2026-11-30 edges). Post-processed
# from dN/dlogDp, so it needs no rerun; add_nuc_mode_channel appends it after
# the NMASS channels.
NUC_MODE_EDGES_M = (SABRE_EDGES_M[0], SABRE_EDGES_M[11])
NUC_MODE_CH = len(NMASS_CUTOFFS_M)
NUC_MODE_LABEL = '2.8-10 nm'
RHO_WATER = 1000.0  # kg/m3


def dry_density(Mk, rho_org=None):
    """Per-bin dry particle density [kg/m3] from composition.

    rho_org (kg/m3, default None): density of the organic mass (SRTORG1..SRTORGLAST).
    None keeps the model convention, organics lumped with sulfate. A number makes
    NH4-free bins a volume mixture of acid (CRC H2SO4) and organics; bins with NH4
    still use calc_density (organics lumped).

    NH4-free bins (stratospheric sulfate): pure H2SO4 from the CRC table
    (h2so4_solution_density at 100 wt%, 1836 kg/m3). calc_density would give
    1902 here: it counts SO4 mass as H2SO4 (x 98/96), so dry particles sit
    at 102 wt%, and its Tang (1997) fit is ~3% above CRC near 100 wt%.

    Bins with NH4: calc_density, with the acid protons added as solute mass
    so the dry weight percent is 100, not above. Mass fractions are
    normalised per bin first, so calc_density's absolute-mass empty-bin
    fallback (< 1e-15 kg -> 1000 kg/m3, boxvol-dependent) does not fire for
    sparse but real bins. Organics are lumped with sulfate, as in the model.
    """
    Mk_dry = Mk.at[:, SRTH2O].set(0.0)
    tot = jnp.sum(Mk_dry, axis=1, keepdims=True)
    frac = Mk_dry / jnp.where(tot > 0.0, tot, 1.0)

    n_so4 = (frac[:, SRTSO4]
             + jnp.sum(frac[:, SRTORG1:SRTORGLAST + 1], axis=1)) / 96.0
    n_nh4 = frac[:, SRTNH4] / 18.0
    protons = jnp.maximum(2.0 * n_so4 - n_nh4, 0.0) * 1.0   # g/mol of H+
    rho_nh4 = calc_density(frac.at[:, SRTH2O].set(protons))

    rho_acid = h2so4_solution_density(100.0)
    if rho_org is not None:
        f_org = jnp.sum(frac[:, SRTORG1:SRTORGLAST + 1], axis=1)
        rho_acid = 1.0 / ((1.0 - f_org) / rho_acid + f_org / rho_org)
    return jnp.where(frac[:, SRTNH4] > 0.0, rho_nh4, rho_acid)


def model_bin_diameters(Mk, xk, water_frac=0.0, rho_org=None):
    """Lower/upper Dp [m] of each model bin.

    Uses dry mass edges xk and dry density. water_frac > 0 adds that mass
    fraction of water (volume-additive), to test the residual water left
    in SABRE's heated sample.
    """
    rho = dry_density(Mk, rho_org)
    grow = (1.0 + water_frac / (1.0 - water_frac) * rho / RHO_WATER) ** (1.0 / 3.0)
    d_lo = (6.0 * xk[:-1] / (PI * rho)) ** (1.0 / 3.0) * grow
    d_hi = (6.0 * xk[1:] / (PI * rho)) ** (1.0 / 3.0) * grow
    return d_lo, d_hi


def rebin_to_sabre(Nk, Mk, xk, boxvol, edges=SABRE_EDGES_M, water_frac=0.0, rho_org=None):
    """dN/dlogDp [cm-3] on the SABRE bins.

    Number is spread uniformly in log Dp within each model bin, and the
    overlap fraction with each SABRE bin is summed.
    """
    d_lo, d_hi = model_bin_diameters(Mk, xk, water_frac, rho_org)
    lo, hi = jnp.log(d_lo)[:, None], jnp.log(d_hi)[:, None]
    e = jnp.log(jnp.asarray(edges))
    overlap = jnp.clip(jnp.minimum(hi, e[None, 1:]) - jnp.maximum(lo, e[None, :-1]),
                       0.0, None) / (hi - lo)
    N = (Nk / boxvol) @ overlap
    return N / jnp.diff(jnp.log10(jnp.asarray(edges)))


def nmass_cumulative(Nk, Mk, xk, boxvol, cutoffs=NMASS_CUTOFFS_M, water_frac=0.0, rho_org=None):
    """N(Dp > cutoff) [cm-3] for each NMASS channel (sharp cutoffs)."""
    d_lo, d_hi = model_bin_diameters(Mk, xk, water_frac, rho_org)
    lo, hi = jnp.log(d_lo)[:, None], jnp.log(d_hi)[:, None]
    c = jnp.log(jnp.asarray(cutoffs))[None, :]
    above = jnp.clip((hi - c) / (hi - lo), 0.0, 1.0)
    return (Nk / boxvol) @ above


def nmass_from_dndlog(dndlog, kernel=None):
    """NMASS channel concentrations [cm-3] from dN/dlogDp on the SABRE bins.

    N_ch = sum_i eff_ch(D_i) * dN/dlogDp_i * dlog10 (0.05), with the Fig. S19
    counting efficiencies (``sabre_obs.NMASS_KERNEL`` unless ``kernel`` is given,
    shape (5, nbins)). Bins beyond the kernel (the model's top 4 SABRE bins, above
    2.52 um) count 0. Linear in dndlog; shape (..., nbins) -> (..., 5).
    """
    k = sabre_obs.NMASS_KERNEL if kernel is None else np.asarray(kernel)
    nb = dndlog.shape[-1]
    k = np.concatenate([k, np.zeros((k.shape[0], max(nb - k.shape[1], 0)))], axis=1)[:, :nb]
    return jnp.asarray(dndlog) @ jnp.asarray(k.T) / SABRE_BINS_PER_DECADE


def n_range(dndlog, lo, hi, edges=SABRE_EDGES_M, axis=-1):
    """N(lo < Dp < hi) [cm-3] from dN/dlogDp on the SABRE bins (numpy).

    lo and hi must be bin edges. Linear, so applying it to a saved Jacobian
    of dN/dlogDp gives the Jacobian of N. ``axis`` is the SABRE-bin axis.
    """
    e = np.asarray(edges)
    i0, i1 = (int(np.argmin(np.abs(np.log(e / x)))) for x in (lo, hi))
    if not (np.isclose(e[i0], lo, rtol=1e-9) and np.isclose(e[i1], hi, rtol=1e-9)
            and i1 > i0):
        raise ValueError(f"n_range: {lo:.4g}-{hi:.4g} m are not SABRE bin edges")
    w = np.zeros(len(e) - 1)
    w[i0:i1] = np.diff(np.log10(e))[i0:i1]
    return np.tensordot(np.asarray(dndlog), w, axes=([axis], [0]))


def add_nuc_mode_channel(d):
    """Copy of a saved result with N(3-10.65 nm) appended to the NMASS arrays.

    The new channel is index NUC_MODE_CH of nmass, nmass_s2, jac_nmass and
    jac_dir_nmass, whichever are present (dndlog: bins last; Jacobians:
    bins second to last).
    """
    d = dict(d)
    for s in ('', '_s2'):
        if f'dndlog{s}' in d:
            n = n_range(d[f'dndlog{s}'], *NUC_MODE_EDGES_M, axis=-1)
            d[f'nmass{s}'] = np.concatenate([d[f'nmass{s}'], n[..., None]], -1)
    for j in ('jac', 'jac_dir'):
        if f'{j}_dndlog' in d:
            n = n_range(d[f'{j}_dndlog'], *NUC_MODE_EDGES_M, axis=-2)
            d[f'{j}_nmass'] = np.concatenate([d[f'{j}_nmass'], n[..., None, :]], -2)
    return d
