"""SABRE-binned output operator (sensitivities/dunne_nuc/sabre_bins.py)."""
import jax
import jax.numpy as jnp
import numpy as np

from tomas_jax.core.config import make_grid, make_grid_80bin, XK0, PI, SRTSO4, SRTH2O
from sensitivities.dunne_nuc.common import lognormal_state, BOXVOL
from sensitivities.dunne_nuc.sabre_bins import (
    SABRE_EDGES_M, SABRE_MID_M, NMASS_CUTOFFS_M,
    dry_density, model_bin_diameters, rebin_to_sabre, nmass_cumulative, nmass_from_dndlog,
)

GRIDS = [make_grid(40, XK0, 2.0), make_grid_80bin()]


def _total_from_dndlog(dndlog):
    return float(jnp.sum(dndlog / 20.0))


def test_edges_match_paper():
    """Fig. S19 / the AMP files: first bin centred at 3.0 nm, 20 per decade, to ~4.0 um."""
    assert SABRE_EDGES_M.size == 64
    np.testing.assert_allclose(np.diff(np.log10(SABRE_EDGES_M)), 0.05)
    np.testing.assert_allclose(SABRE_MID_M[0], 3.0e-9, rtol=1e-12)
    np.testing.assert_allclose(SABRE_EDGES_M[0], 3e-9 / 10 ** 0.025, rtol=1e-12)   # 2.83 nm
    assert 3.9e-6 < SABRE_EDGES_M[-1] < 4.1e-6
    assert 10.0e-9 < SABRE_EDGES_M[11] < 10.1e-9      # nucleation channel 2.8-10 nm


def test_edges_equal_the_data_grid_and_kernel_axis():
    from sensitivities.dunne_nuc import sabre_obs as so
    np.testing.assert_allclose(SABRE_EDGES_M[:so.N_BINS + 1], so.EDGES_M, rtol=1e-12)
    np.testing.assert_allclose(SABRE_MID_M[:so.N_BINS] * 1e9, so.CENTRES_NM, rtol=1e-12)


def test_nmass_kernel_is_fig_s19():
    from sensitivities.dunne_nuc import sabre_obs as so
    k = so.NMASS_KERNEL
    d = so.CENTRES_NM
    assert k.shape == (5, 59) and k.min() >= 0.0 and k.max() <= 1.0
    # 50 % points read off the figure: 8.5, 8.5, 13.4, 26.7, 53.3 nm; the 3 nm channel is gradual
    half = [d[np.argmax(k[i] >= 0.5)] for i in range(5)]
    np.testing.assert_allclose(half, [8.5, 8.5, 13.4, 26.7, 53.3], rtol=0.02)
    assert 0.0 < k[0, 0] < 0.06 and 0.25 < k[0, 4] < 0.35      # 3 % at 3 nm, ~29 % at 5 nm
    assert np.all(k[4, d < 30] < 0.01)
    # a particle number at 100 nm is counted by every channel (kernel ~1 there)
    dnd = np.zeros(59)
    dnd[int(np.argmin(abs(d - 100)))] = 20.0           # 1 cm-3 in that bin
    np.testing.assert_allclose(np.array(nmass_from_dndlog(jnp.asarray(dnd))), 1.0, atol=0.01)


def test_dry_density_ignores_water_and_box_size():
    xk = GRIDS[0]
    _, Mk, _ = lognormal_state(xk)
    rho = dry_density(Mk)
    # pure H2SO4, CRC at 100 wt%, in every bin incl. sparse ones
    np.testing.assert_allclose(np.array(rho), 1836.0, rtol=1e-12)
    wet = Mk.at[:, SRTH2O].set(Mk[:, SRTSO4])
    np.testing.assert_allclose(np.array(dry_density(wet)), np.array(rho), rtol=1e-12)
    np.testing.assert_allclose(np.array(dry_density(Mk * 1e-12)), np.array(rho),
                               rtol=1e-12)


def test_dry_density_organics():
    from tomas_jax.core.config import SRTORG_NUC, ICOMP
    Mk = jnp.zeros((3, ICOMP)).at[:, SRTSO4].set(jnp.array([1.0, 0.5, 0.0])) \
                              .at[:, SRTORG_NUC].set(jnp.array([0.0, 0.5, 1.0]))
    np.testing.assert_allclose(np.array(dry_density(Mk)), 1836.0, rtol=1e-12)     # lumped, default
    rho = np.array(dry_density(Mk, rho_org=1300.0))
    np.testing.assert_allclose(rho[0], 1836.0, rtol=1e-12)
    np.testing.assert_allclose(rho[1], 1.0 / (0.5 / 1836.0 + 0.5 / 1300.0), rtol=1e-12)
    np.testing.assert_allclose(rho[2], 1300.0, rtol=1e-12)


def test_total_number_conserved():
    for xk in GRIDS:
        Nk, Mk, _ = lognormal_state(xk, n_total=10.0, gmd=100e-9, gsd=1.6)
        got = _total_from_dndlog(rebin_to_sabre(Nk, Mk, xk, BOXVOL))
        # model bins entirely inside 3 nm - 4.24 um
        d_lo, d_hi = model_bin_diameters(Mk, xk)
        inside = (d_lo >= SABRE_EDGES_M[0]) & (d_hi <= SABRE_EDGES_M[-1])
        expect = float(jnp.sum(jnp.where(inside, Nk, 0.0)) / BOXVOL)
        assert abs(got - expect) / expect < 1e-6


def test_lognormal_gmd_recovered():
    """With the init density, the SABRE-binned GMD is the input GMD."""
    for xk in GRIDS:
        Nk, Mk, _ = lognormal_state(xk, n_total=10.0, gmd=100e-9, gsd=1.6)
        dndlog = np.array(rebin_to_sabre(Nk, Mk, xk, BOXVOL))
        gmd = np.exp(np.sum(dndlog * np.log(SABRE_MID_M)) / np.sum(dndlog))
        # model density (~1890) vs init density (1770): Dp scaled by (1770/rho)^(1/3)
        rho = float(dry_density(Mk)[0])
        np.testing.assert_allclose(gmd, 100e-9 * (1770.0 / rho) ** (1 / 3), rtol=0.02)


def test_nmass_consistent_with_bins():
    xk = GRIDS[1]
    Nk, Mk, _ = lognormal_state(xk, n_total=10.0, gmd=100e-9, gsd=1.6)
    Nk = Nk.at[5].add(5e6)   # add a nucleation-mode spike (~4 nm)
    cum = np.array(nmass_cumulative(Nk, Mk, xk, BOXVOL))
    assert np.all(np.diff(cum) <= 0.0)
    # the first SABRE edge (2.83 nm) as a cutoff gives the sum of all SABRE bins
    first = nmass_cumulative(Nk, Mk, xk, BOXVOL, cutoffs=SABRE_EDGES_M[:1])
    np.testing.assert_allclose(
        float(first[0]), _total_from_dndlog(rebin_to_sabre(Nk, Mk, xk, BOXVOL)), rtol=1e-6)
    assert cum[0] < float(first[0])                      # 3 nm is inside the first bin


def test_ammonium_bins_capped_at_100_wt():
    """With NH4, calc_density path: dry (NH4)HSO4 sits at 100 wt%, not above."""
    from tomas_jax.core.config import ICOMP, SRTNH4
    Mk = jnp.zeros((1, ICOMP)).at[0, SRTSO4].set(96.0).at[0, SRTNH4].set(18.0)
    x = 100.0   # Tang (1997) ammonium bisulfate fit at 100 wt%
    expect = 1000.0 * (0.9971 + x * (5.87e-3 + x * (-1.89e-6 + x * 1.763e-7)))
    np.testing.assert_allclose(float(dry_density(Mk)[0]), expect, rtol=1e-12)


def test_water_frac_shifts_up():
    xk = GRIDS[1]
    Nk, Mk, _ = lognormal_state(xk)
    d0, _ = model_bin_diameters(Mk, xk)
    d1, _ = model_bin_diameters(Mk, xk, water_frac=0.1)
    ratio = np.array(d1 / d0)
    assert np.all(ratio > 1.0) and np.all(ratio < 1.1)


def test_differentiable_and_linear_in_Nk():
    xk = GRIDS[0]
    Nk, Mk, _ = lognormal_state(xk)
    J = jax.jacfwd(lambda n: rebin_to_sabre(n, Mk, xk, BOXVOL))(Nk)
    assert np.all(np.isfinite(np.array(J)))
    np.testing.assert_allclose(np.array(J @ Nk),
                               np.array(rebin_to_sabre(Nk, Mk, xk, BOXVOL)), rtol=1e-12)
    Jm = jax.jacfwd(lambda m: nmass_cumulative(Nk, m, xk, BOXVOL))(Mk)
    assert np.all(np.isfinite(np.array(Jm)))
