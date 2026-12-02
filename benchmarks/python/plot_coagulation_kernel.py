"""Plot the Brownian coagulation kernel K(Dp_i, Dp_j) used by TOMAS-JAX.

Evaluates tomas_jax.physics.coagulation_kernel.calc_coagulation_kernel (Fuchs
non-continuum correction, S&P 12.46/12.50) on a fine diameter grid of pure
sulfate particles, with boxvol = 1 cm^3 so the kernel is in cm^3/s.

Usage:
    python -m benchmarks.python.plot_coagulation_kernel [--temp 298] [--pres 101325]
"""
import argparse
import os

import numpy as np
import jax.numpy as jnp
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap, LogNorm

from tomas_jax.core import config  # noqa: F401  (enables float64)
from tomas_jax.core.config import ICOMP
from tomas_jax.physics.properties import calc_particle_properties
from tomas_jax.physics.coagulation_kernel import calc_coagulation_kernel

OUTDIR = os.path.join("benchmarks", "results", "coag_kernel")
RHO_SO4 = 1770.0  # kg/m^3, initial guess only; actual density from calc_density

# Single-hue sequential ramp (light -> dark blue)
SEQ = LinearSegmentedColormap.from_list(
    "blue_seq", ["#cde2fb", "#9ec5f4", "#6da7ec", "#3987e5",
                 "#256abf", "#184f95", "#0d366b"])
# Fixed-order categorical slots
CAT = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100"]


def kernel_on_grid(dp_m, temp, pres):
    """Return (Dpk, kij [cm^3/s]) for pure-sulfate particles of diameter dp_m."""
    n = dp_m.size
    mp = RHO_SO4 * np.pi / 6.0 * dp_m**3
    # Large Nk keeps every bin above calc_density's 1e-15 kg "empty bin" cutoff
    # (aerodens.f); the kernel itself is independent of Nk.
    n_per_bin = 1e12
    Nk = jnp.full(n, n_per_bin)
    Mk = jnp.zeros((n, ICOMP)).at[:, 0].set(mp * n_per_bin)
    Dpk, Dk, ck = calc_particle_properties(Nk, Mk, temp, pres)
    kij = calc_coagulation_kernel(Dpk, Dk, ck, 1.0)
    return np.asarray(Dpk), np.asarray(kij)


def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--temp", type=float, default=298.0)
    p.add_argument("--pres", type=float, default=101325.0)
    p.add_argument("--outdir", default=OUTDIR)
    p.add_argument("--map-only", action="store_true",
                   help="Plot only the K(Dp_i, Dp_j) map")
    p.add_argument("--label", default="",
                   help="Extra text for the title (e.g. location/season)")
    a = p.parse_args()

    dp_in = np.logspace(np.log10(1.7e-9), np.log10(20e-6), 300)
    Dpk, K = kernel_on_grid(dp_in, a.temp, a.pres)
    if not np.all(np.isfinite(K)) or np.any(K <= 0):
        raise RuntimeError("Kernel has non-finite or non-positive values")
    d_nm = Dpk * 1e9

    if a.map_only:
        fig, ax0 = plt.subplots(figsize=(6.5, 5.5), constrained_layout=True)
        ax1 = None
    else:
        fig, (ax0, ax1) = plt.subplots(1, 2, figsize=(12, 5),
                                       constrained_layout=True)

    # (a) full kernel map
    pcm = ax0.pcolormesh(d_nm, d_nm, K, cmap=SEQ, shading="auto",
                         norm=LogNorm(vmin=K.min(), vmax=K.max()))
    levels = 10.0 ** np.arange(np.ceil(np.log10(K.min())), np.log10(K.max()) + 1)
    cs = ax0.contour(d_nm, d_nm, K, levels=levels, colors="0.2",
                     linewidths=0.6, alpha=0.7)
    ax0.clabel(cs, fmt=lambda v: f"1e{int(np.log10(v))}", fontsize=8)
    ax0.set(xscale="log", yscale="log", aspect="equal",
            xlabel=r"$D_{p,j}$ [nm]", ylabel=r"$D_{p,i}$ [nm]",
            title="" if a.map_only else "(a) Coagulation kernel $K_{ij}$")
    fig.colorbar(pcm, ax=ax0, label=r"$K_{ij}$ [cm$^3$ s$^{-1}$]")

    title = (f"Brownian coagulation kernel (Fuchs), sulfate\n"
             f"T = {a.temp:.0f} K, p = {a.pres/100:.0f} hPa"
             + (f" ({a.label})" if a.label else ""))
    if a.map_only:
        ax0.set_title(title)
        for s in ("top", "right"):
            ax0.spines[s].set_visible(False)
        _save(fig, a.outdir, "coagulation_kernel_map.png", K)
        return

    # (b) slices: K vs Dp_j for fixed Dp_i
    for color, d_fix in zip(CAT, [2.0, 10.0, 100.0, 1000.0]):
        i = int(np.argmin(np.abs(d_nm - d_fix)))
        label = f"{d_fix:.0f} nm" if d_fix < 1000 else f"{d_fix/1e3:.0f} μm"
        ax1.plot(d_nm, K[i], color=color, lw=2, label=r"$D_{p,i}$ = " + label)
    ax1.set(xscale="log", yscale="log", xlabel=r"$D_{p,j}$ [nm]",
            ylabel=r"$K_{ij}$ [cm$^3$ s$^{-1}$]",
            title="(b) Kernel vs. collision partner size")
    ax1.grid(True, which="major", color="0.9", lw=0.6)
    ax1.legend(frameon=False)
    for ax in (ax0, ax1):
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)

    fig.suptitle(title.replace("\n", ", "))
    _save(fig, a.outdir, "coagulation_kernel.png", K)


def _save(fig, outdir, name, K):
    os.makedirs(outdir, exist_ok=True)
    path = os.path.join(outdir, name)
    fig.savefig(path, dpi=150)
    print(f"Saved {path}  (K range {K.min():.2e} – {K.max():.2e} cm^3/s)")


if __name__ == "__main__":
    main()
