"""Compare the 40-bin grid with a symmetric 2-D adaptive mesh for the coagulation kernel.

Top: the kernel as seen by the 40-bin mass-doubling grid (make_grid) and by a
2-D adaptive mesh limited to a maximum number of unique cells. Bottom:
|log10 K_cell - log10 K| for each. Each cell holds K at its centre.

Unique cells: K is symmetric (K_ij = K_ji), so a cell and its mirror across
the diagonal hold the same value and count once. An N-bin tensor grid has
N(N+1)/2 unique cells (40 bins -> 820, 80 bins -> 3240).

Symmetric adaptive mesh: the log10 Dp x log10 Dp square is sampled on a
1024 x 1024 fine mesh. Cells are either squares on the diagonal or rectangles
above it (with a mirrored copy below). Splitting a diagonal square at m gives
two diagonal squares plus one mirrored rectangle (+2 unique cells); splitting
a rectangle along either axis gives +1. Split positions are tried at 1/4..3/4
of the cell. Starting from one cell, the split with the largest drop in total
squared log10 K error per added unique cell is taken, while the budget allows.

Why adaptivity gains little for piecewise-constant cells: log10 K is V-shaped
across the diagonal with slopes of order 1-2 almost everywhere, so
|grad log10 K|, which sets the piecewise-constant error, is nearly uniform.

Fitted form (third column): the kernel is blended from its free-molecular
and slip-corrected continuum limits,
    K_fm = (pi/4) (D_i + D_j)^2 sqrt(c_i^2 + c_j^2)
    K_c  = 2 pi (D_i + D_j) (Dif_i + Dif_j)
    K    = (K_fm^-n + K_c^-n)^(-1/n)
with c, Dif and Phillips slip correction taken from calc_particle_properties
and n the single fitted parameter (least squares in log10 K; n ~ 1.34 for
217-298 K, 150-1013 hPa).

NOTE: the 2-D mesh is a *kernel* representation (e.g. a compressed K table).
A sectional model needs one 1-D size grid shared by both axes, so the mesh
cannot be used as TOMAS size bins directly.

Usage:
    python -m benchmarks.python.plot_coag_kernel_grids [--max-unique 20]
"""
import argparse
import os

import numpy as np
import jax.numpy as jnp
import matplotlib.pyplot as plt
from matplotlib.collections import PolyCollection
from matplotlib.colors import LinearSegmentedColormap, LogNorm, Normalize
from scipy.optimize import minimize_scalar

from tomas_jax.core.config import ICOMP, make_grid
from tomas_jax.physics.density import calc_density
from tomas_jax.physics.properties import calc_particle_properties
from .plot_coagulation_kernel import SEQ, kernel_on_grid

OUTDIR = os.path.join("benchmarks", "results", "coag_kernel")
NFINE = 1024  # fine cells per axis
SPLIT_FRACS = (0.25, 0.375, 0.5, 0.625, 0.75)
ERR_CMAP = LinearSegmentedColormap.from_list(
    "orange_seq", ["#fdeee6", "#f6b896", "#eb6834", "#b8461a", "#6e2608"])


def model_density():
    """Density [kg/m^3] the model assigns to pure sulfate particles."""
    Mk = jnp.zeros((1, ICOMP)).at[0, 0].set(1.0)
    return float(calc_density(Mk)[0])


def mass_to_dp(x, rho):
    return np.cbrt(6.0 * np.asarray(x) / (np.pi * rho))


def log_kernel_at_masses(x, temp, pres):
    """log10 K [cm^3/s] for all pairs of particle masses x [kg]."""
    _, K = kernel_on_grid(mass_to_dp(x, 1770.0), temp, pres)
    return np.log10(K)


def tensor_grid(x_edges, x_mid, temp, pres):
    """Centre-value kernel on a tensor grid, mapped onto the fine samples."""
    xc = np.sqrt(x_edges[:-1] * x_edges[1:])
    lKc = log_kernel_at_masses(xc, temp, pres)
    idx = np.clip(np.searchsorted(x_edges, x_mid) - 1, 0, xc.size - 1)
    return lKc, lKc[np.ix_(idx, idx)]


def symmetric_mesh(lK_vert, lK_mid, max_unique):
    """Greedy symmetric 2-D mesh with at most max_unique unique cells.

    Returns unique cells as (i0, i1, j0, j1, value) with i-range <= j-range
    (diagonal squares have i-range == j-range) and the full field on lK_mid.
    """
    def cell(i0, i1, j0, j1):
        c = lK_vert[(i0 + i1) // 2, (j0 + j1) // 2]
        w = 1.0 if (i0, i1) == (j0, j1) else 2.0   # mirrored copy
        sse = w * float(np.sum((lK_mid[i0:i1, j0:j1] - c) ** 2))
        return (i0, i1, j0, j1, c, sse)

    def cuts(a0, a1):
        return sorted({a0 + int(round(f * (a1 - a0))) for f in SPLIT_FRACS}
                      - {a0, a1})

    def best_split(cl):
        i0, i1, j0, j1, _, sse = cl
        best = None
        if (i0, i1) == (j0, j1):            # diagonal square: +2 unique
            for m in cuts(i0, i1):
                ch = [cell(i0, m, i0, m), cell(m, i1, m, i1), cell(i0, m, m, i1)]
                gain = (sse - sum(c[5] for c in ch)) / 2
                if best is None or gain > best[0]:
                    best = (gain, 2, ch)
        else:                               # mirrored rectangle: +1 unique
            for m in cuts(i0, i1):
                ch = [cell(i0, m, j0, j1), cell(m, i1, j0, j1)]
                gain = sse - sum(c[5] for c in ch)
                if best is None or gain > best[0]:
                    best = (gain, 1, ch)
            for m in cuts(j0, j1):
                ch = [cell(i0, i1, j0, m), cell(i0, i1, m, j1)]
                gain = sse - sum(c[5] for c in ch)
                if best is None or gain > best[0]:
                    best = (gain, 1, ch)
        return best

    leaves = [cell(0, NFINE, 0, NFINE)]
    splits = [best_split(leaves[0])]
    while True:
        room = max_unique - len(leaves)
        ok = [k for k, s in enumerate(splits) if s and s[1] <= room]
        if not ok:
            break
        k = max(ok, key=lambda k: splits[k][0])
        children = splits[k][2]
        leaves[k:k + 1] = children
        splits[k:k + 1] = [best_split(c) for c in children]

    field = np.empty_like(lK_mid)
    for i0, i1, j0, j1, c, _ in leaves:
        field[i0:i1, j0:j1] = c
        field[j0:j1, i0:i1] = c
    return [cl[:5] for cl in leaves], field


def blended_fit(x, temp, pres, lK):
    """Fit the limit-blend exponent n to log10 K on masses x; return (n, field)."""
    n_per_bin = 1e12  # keeps bins above calc_density's empty-bin cutoff
    Mk = jnp.zeros((x.size, ICOMP)).at[:, 0].set(x * n_per_bin)
    D, Dif, c = (np.asarray(v) for v in calc_particle_properties(
        jnp.full(x.size, n_per_bin), Mk, temp, pres))
    Dsum = D[:, None] + D[None, :]
    lKfm = np.log10(np.pi / 4 * Dsum**2 * np.hypot(c[:, None], c[None, :]) * 1e6)
    lKc = np.log10(2 * np.pi * Dsum * (Dif[:, None] + Dif[None, :]) * 1e6)

    def field(n):  # log10 of (Kfm^-n + Kc^-n)^(-1/n), computed stably
        lo = np.minimum(lKfm, lKc)
        return lo - np.log10(1 + 10 ** (-n * np.abs(lKfm - lKc))) / n

    r = minimize_scalar(lambda n: np.mean((field(n) - lK) ** 2),
                        bounds=(0.3, 4.0), method="bounded")
    return r.x, field(r.x)


def stats(field, lK_mid):
    err = np.abs(field - lK_mid)
    return err, np.sqrt(np.mean(err**2)), err.max()


def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--temp", type=float, default=217.2)
    p.add_argument("--pres", type=float, default=14950.0)
    p.add_argument("--label", default="~13 km, 60°N, Dec")
    p.add_argument("--max-unique", type=int, default=20,
                   help="Maximum unique (symmetry-reduced) cells in the 2-D mesh")
    p.add_argument("--outdir", default=OUTDIR)
    a = p.parse_args()

    rho = model_density()
    x40 = np.asarray(make_grid())
    x_vert = np.geomspace(x40[0], x40[-1], NFINE + 1)
    x_mid = np.sqrt(x_vert[:-1] * x_vert[1:])
    lK_vert = log_kernel_at_masses(x_vert, a.temp, a.pres)
    lK_mid = log_kernel_at_masses(x_mid, a.temp, a.pres)
    D_vert = mass_to_dp(x_vert, rho) * 1e9

    def rect(i0, i1, j0, j1, D):
        return [(D[j0], D[i0]), (D[j1], D[i0]), (D[j1], D[i1]), (D[j0], D[i1])]

    lKc, f40 = tensor_grid(x40, x_mid, a.temp, a.pres)
    D40 = mass_to_dp(x40, rho) * 1e9
    nb = lKc.shape[0]
    p40 = [rect(i, i + 1, j, j + 1, D40) for i in range(nb) for j in range(nb)]

    cells, fad = symmetric_mesh(lK_vert, lK_mid, a.max_unique)
    pad, vad = [], []
    for i0, i1, j0, j1, c in cells:
        pad.append(rect(i0, i1, j0, j1, D_vert)); vad.append(c)
        if (i0, i1) != (j0, j1):
            pad.append(rect(j0, j1, i0, i1, D_vert)); vad.append(c)

    reps = [("40-bin (mass ×2)", p40, lKc.ravel(), f40, nb * (nb + 1) // 2),
            ("2-D adaptive, symmetric", pad, np.array(vad), fad, len(cells))]

    n_fit, fblend = blended_fit(x_mid, a.temp, a.pres, lK_mid)
    berr = stats(fblend, lK_mid)

    knorm = LogNorm(vmin=10 ** lK_mid.min(), vmax=10 ** lK_mid.max())
    errs = [stats(r[3], lK_mid) for r in reps]
    enorm = Normalize(0.0, max(e[2] for e in errs))
    lim = (D_vert[0], D_vert[-1])

    fig, axes = plt.subplots(2, 3, figsize=(16, 10), constrained_layout=True)
    for k, ((name, polys, vals, _, nu), (err, rms, mx)) in enumerate(zip(reps, errs)):
        pc = PolyCollection(polys, array=10 ** vals, cmap=SEQ, norm=knorm,
                            edgecolors="white", linewidths=0.3 if k == 0 else 0.8)
        axes[0, k].add_collection(pc)
        axes[0, k].set_title(f"{name}\n{nu} unique cells ({len(polys)} total) · "
                             f"log10 K error RMS {rms:.3f}, max {mx:.2f}",
                             fontsize=10)
        epcm = axes[1, k].pcolormesh(D_vert, D_vert, err, cmap=ERR_CMAP,
                                     norm=enorm, rasterized=True)
        axes[1, k].set_title(f"|Δlog10 K|  ({name.split(' (')[0].split(',')[0]})",
                             fontsize=10)
    _, brms, bmx = berr
    axes[0, 2].pcolormesh(D_vert, D_vert, 10 ** fblend, cmap=SEQ, norm=knorm,
                          rasterized=True)
    axes[0, 2].set_title(f"Fitted form: limits blended, n = {n_fit:.3f}\n"
                         f"1 fitted parameter · log10 K error RMS {brms:.3f}, "
                         f"max {bmx:.3f}", fontsize=10)
    axes[1, 2].pcolormesh(D_vert, D_vert, berr[0], cmap=ERR_CMAP, norm=enorm,
                          rasterized=True)
    axes[1, 2].set_title("|Δlog10 K|  (fitted form, same colour scale)",
                         fontsize=10)

    for ax in axes.ravel():
        ax.set(xscale="log", yscale="log", aspect="equal", xlim=lim, ylim=lim,
               xlabel=r"$D_{p,j}$ [nm]", ylabel=r"$D_{p,i}$ [nm]")
    fig.colorbar(plt.cm.ScalarMappable(knorm, SEQ), ax=axes[0, 2], fraction=0.046,
                 pad=0.03, label=r"$K_{ij}$ [cm$^3$ s$^{-1}$]")
    fig.colorbar(epcm, ax=axes[1, 2], fraction=0.046, pad=0.03,
                 label=r"$|\log_{10}K_{\rm approx} - \log_{10}K|$")
    fig.suptitle(f"Coagulation kernel: 40-bin grid vs. 2-D adaptive mesh "
                 f"(≤{a.max_unique} unique cells) vs. fitted form\nT = {a.temp:.0f} K, "
                 f"p = {a.pres/100:.0f} hPa ({a.label})")

    os.makedirs(a.outdir, exist_ok=True)
    path = os.path.join(a.outdir, "coagulation_kernel_grids.png")
    fig.savefig(path, dpi=150)
    for (name, polys, _, _, nu), (_, rms, mx) in zip(reps, errs):
        print(f"{name:28s} unique={nu:4d} total={len(polys):5d}  "
              f"RMS={rms:.4f}  max={mx:.3f}")
    print(f"{'Fitted blend (n=' + format(n_fit, '.3f') + ')':28s} params=1"
          f"{'':18s}RMS={brms:.4f}  max={bmx:.3f}")
    print(f"Saved {path}")


if __name__ == "__main__":
    main()
