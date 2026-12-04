"""Check of coag_vdw_form='chan2001' against the Seinfeld & Pandis formulation.

Seinfeld & Pandis (Appendix 13.A), as written out by Jacobson & Seinfeld
(2004, Atmos. Environ. 38, 1839, Eqs. 7-11) and Svensmark et al. (ION-CAGE,
JGR 2020, Eqs. A.4-A.13): the unretarded Hamaker sphere-sphere potential

    E(r) = -A/6 [2 a_i a_j/(r^2 - (a_i+a_j)^2) + 2 a_i a_j/(r^2 - (a_i-a_j)^2)
                 + ln((r^2 - (a_i+a_j)^2)/(r^2 - (a_i-a_j)^2))],

the free-molecular enhancement of Marlow (1980, J. Chem. Phys. 73, 6284)

    W_k = -1/(2 R^2 kT) int_R^inf (E' + r E'') exp[-(r E'/2 + E)/kT] r^2 dr,

the continuum enhancement with Alam's viscous (hydrodynamic) correction

    W_c = [R int_R^inf (D_inf/D(r)) exp(E/kT) r^-2 dr]^-1,
    D_inf/D = 1 + 2.6 a_i a_j/R^2 sqrt(a_i a_j/(R (r - R))) + a_i a_j/(R (r - R)),

(R = a_i + a_j) and Alam's (1987) interpolation, which multiplies a
hard-sphere (Fuchs) kernel:

    V = W_c (1 + Kn_D) / (1 + (W_c/W_k) Kn_D),  Kn_D = 4 D_ij/(c_ij R).

With rho = r/R every factor depends only on A/kT and a_j/a_i. The integrals
are trapezoid sums in t = ln(rho - 1) (t in [-30, 16]); convergence is checked.

The potential is evaluated in s = rho - 1 so contact (s down to e^-30) is
exact in float64.

Output (benchmarks/results/coag_vdw/coag_vdw_alam.png and .npz, printed tables):
(a) Chan & Mozurkewich (2001) Fig. 5 data against 'chan2001' and S&P/Alam
    (V times the Fuchs hard-sphere k) at A = 6.4e-20 J and at each one's
    best-fit A; (b) the enhancement over each formulation's own hard spheres,
    1.7 nm - 1 um, equal and 1.7 nm + D pairs, 298 K / 1 atm and 217 K / 55 hPa;
    (c) the limit factors against the Chan & Mozurkewich fits: W_k vs E(inf),
    W_c without and with the viscous term vs E(0); (d) chi2/N against A.

Checks (fail loudly): quadrature converged; W_c without the viscous term
reproduces the E(0) fit (Chan & Mozurkewich state 0.8%); W_k(A/kT = 200,
equal) about 5 and V = 3.75 for two 10 nm particles (Kn_p = 4.5) at
A/kT = 200 (Jacobson & Seinfeld 2004, Fig. 3 text; 3.66 here, read from
their text, so +-0.15).

Usage (from the repository root):

    python -m benchmarks.python.coag_vdw_alam
"""
import os
import sys

import numpy as np
import jax
import jax.numpy as jnp
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from tomas_jax.core.config import KB
from tomas_jax.physics.coagulation_kernel import HAMAKER_H2SO4
from benchmarks.python.coag_vdw_validation import (
    FIG5_DATA, OUT_DIR, RHO_PAPER, RHO_GRID, T_A, P_A, CASES_B, UNIT,
    air_props, particle_D_c, vdw_E, paper_sceats, fuchs_hs, tomas_K)

T_GRID = np.linspace(-30.0, 16.0, 24001)     # t = ln(rho - 1)


# ---------------------------------------------------------------------------
# Enhancement factors (dimensionless: rho = r/R, al = a_i a_j/R^2, de = |a_i - a_j|/R)
# ---------------------------------------------------------------------------
def _phi(s, al):
    """-E/A for the Hamaker sphere-sphere potential, in s = rho - 1 (exact near
    contact: rho^2 - 1 = s (s + 2), rho^2 - de^2 = s (s + 2) + 4 al)."""
    p = s * (s + 2.0)
    q = p + 4.0 * al
    return (2 * al / p + 2 * al / q - jnp.log1p(4.0 * al / p)) / 6.0   # log(p/q), stable at both ends


_dphi = jax.jit(jax.vmap(jax.grad(_phi), (0, None)))          # d/ds = d/drho
_d2phi = jax.jit(jax.vmap(jax.grad(jax.grad(_phi)), (0, None)))
_phiv = jax.jit(jax.vmap(_phi, (0, None)))


def enhancement_factors(AkT, ratio, t=T_GRID):
    """(W_k, W_c with viscous term, W_c without) for A/kT and a_j/a_i."""
    al = ratio / (1.0 + ratio) ** 2
    s = np.exp(t)
    rho = 1.0 + s
    sj = jnp.asarray(s)
    p, p1, p2 = (np.asarray(f(sj, al)) for f in (_phiv, _dphi, _d2phi))
    u, u1, u2 = -AkT * p, -AkT * p1, -AkT * p2        # E/kT and its derivatives
    with np.errstate(over="ignore", under="ignore"):
        ek = np.exp(np.minimum(-(rho * u1 / 2.0 + u), 700.0))
        ec = np.exp(u)
    Wk = 0.5 * np.trapezoid(-(u1 + rho * u2) * rho ** 2 * ek * s, t)
    visc = 1.0 + 2.6 * al * np.sqrt(al / s) + al / s
    tail = 1.0 / rho[-1]     # int_{rho_max}^inf rho^-2 drho, where E and the viscous term vanish
    Wc = 1.0 / (np.trapezoid(visc * ec / rho ** 2 * s, t) + tail)
    Wc0 = 1.0 / (np.trapezoid(ec / rho ** 2 * s, t) + tail)
    return Wk, Wc, Wc0


def alam_V(Dp_i, Dp_j, T, P, rho_p, hamaker):
    """S&P/Alam enhancement V for a pair of diameters [m] (scalars)."""
    Di, ci, _ = particle_D_c(Dp_i, T, P, rho_p)
    Dj, cj, _ = particle_D_c(Dp_j, T, P, rho_p)
    R = 0.5 * (Dp_i + Dp_j)
    KnD = 4.0 * (Di + Dj) / (np.sqrt(ci ** 2 + cj ** 2) * R)
    Wk, Wc, _ = enhancement_factors(hamaker / (KB * T), Dp_j / Dp_i)
    return Wc * (1.0 + KnD) / (1.0 + Wc / Wk * KnD)


def V_from_KnD(Wk, Wc, KnD):
    return Wc * (1.0 + KnD) / (1.0 + Wc / Wk * KnD)


# ---------------------------------------------------------------------------
def main():
    os.makedirs(OUT_DIR, exist_ok=True)

    def check(cond, msg):
        if not cond:
            raise AssertionError("coag_vdw_alam: " + msg)

    # ----- quadrature convergence -------------------------------------------
    fine = np.linspace(-36.0, 22.0, 90001)
    for AkT, ratio in ((0.1, 1.0), (15.6, 1.0), (200.0, 1.0), (15.6, 0.0025), (15.6, 400.0)):
        a, b = enhancement_factors(AkT, ratio), enhancement_factors(AkT, ratio, fine)
        err = max(abs(x / y - 1.0) for x, y in zip(a, b))
        check(err < 1e-6, f"quadrature not converged at A/kT={AkT}, ratio={ratio}: {err:.1e}")
    print("quadrature: converged to < 1e-6 against a finer, wider grid")

    # ----- (c) limit factors vs the Chan & Mozurkewich fits (equal sizes) ----
    Ared = np.logspace(-2, 3, 41)
    Wk, Wc, Wc0 = np.array([enhancement_factors(A, 1.0) for A in Ared]).T
    E0, Einf = vdw_E(Ared)
    dev0 = np.abs(Wc0 / E0 - 1.0)
    print("\nEqual sizes, A' = A/kT: integral vs Chan & Mozurkewich fit")
    print(f"{'A_red':>8} {'W_k':>7} {'E_inf':>7} {'W_k/Einf':>8} | {'W_c0':>7} {'E0':>7} {'W_c0/E0':>8} | {'W_c visc':>8}")
    for i in range(0, len(Ared), 5):
        print(f"{Ared[i]:8.3g} {Wk[i]:7.3f} {Einf[i]:7.3f} {Wk[i]/Einf[i]:8.3f} | "
              f"{Wc0[i]:7.3f} {E0[i]:7.3f} {Wc0[i]/E0[i]:8.4f} | {Wc[i]:8.3f}")
    check(dev0.max() < 0.01, f"W_c (no viscous term) vs the E0 fit: {dev0.max():.4f} > 1%")
    print(f"W_c without viscous term / E0 fit: max deviation {dev0.max():.4f} (paper: fit within 0.8%)")
    print(f"W_k / E_inf fit: {np.min(Wk/Einf):.3f}-{np.max(Wk/Einf):.3f}")

    # ----- Jacobson & Seinfeld (2004) check points ---------------------------
    wk200, wc200, _ = enhancement_factors(200.0, 1.0)
    KnD_45 = np.pi / 2.0 * 4.5          # equal pair: Kn_D = (pi/2) Kn_p
    v10 = V_from_KnD(wk200, wc200, KnD_45)
    print(f"\nJacobson & Seinfeld 2004, A/kT = 200: W_k (equal) = {wk200:.3f} ('up to a factor "
          f"of five'); V at Kn_p = 4.5 (two 10 nm particles) = {v10:.3f} (text: about 3.75)")
    check(4.8 < wk200 < 5.5, f"W_k(200) = {wk200:.3f}, J&S: up to about 5")
    check(abs(v10 - 3.75) < 0.15, f"V(Kn_p = 4.5, A/kT = 200) = {v10:.3f}, J&S: about 3.75")

    # ----- (a), (d): Chan & Mozurkewich Fig. 5 ------------------------------
    data = np.array([(r, k, s) for _, r, k, s in FIG5_DATA])
    rd, kd, sd = data.T
    ad = rd * 1e-9
    to_unit = 1.0e6 / UNIT
    hs_d = np.array([fuchs_hs(a, T_A, P_A, RHO_PAPER) for a in ad]) * to_unit

    def k_alam(a_arr, A):
        return np.array([alam_V(2 * a, 2 * a, T_A, P_A, RHO_PAPER, A) * fuchs_hs(a, T_A, P_A, RHO_PAPER)
                         for a in a_arr]) * to_unit

    def k_chan(a_arr, A):
        return np.array([paper_sceats(a, T_A, P_A, RHO_PAPER, A) for a in a_arr]) * to_unit

    A_grid = np.logspace(np.log10(5e-21), np.log10(1e-18), 61)
    n = len(kd)
    chi = {name: np.array([np.sum(((kd - f(ad, A)) / sd) ** 2) for A in A_grid]) / n
           for name, f in (("chan2001", k_chan), ("S&P/Alam", k_alam))}
    best = {name: A_grid[np.argmin(c)] for name, c in chi.items()}
    chi_at = {name: np.sum(((kd - f(ad, HAMAKER_H2SO4)) / sd) ** 2) / n
              for name, f in (("chan2001", k_chan), ("S&P/Alam", k_alam))}
    chi_hs = np.sum(((kd - hs_d) / sd) ** 2) / n
    print("\nChan & Mozurkewich Fig. 5 (29 digitized points), chi2/N:")
    print(f"  Fuchs hard sphere                       {chi_hs:6.2f}")
    for name in chi:
        print(f"  {name:9s} at A = 6.4e-20 J           {chi_at[name]:6.2f}   best A = {best[name]:.2e} J "
              f"(A/kT = {best[name]/(KB*T_A):.1f}), chi2/N = {chi[name].min():.2f}")

    # ----- (b): enhancement over own hard spheres vs diameter ---------------
    Dgrid = np.concatenate([[1.7e-9], np.logspace(np.log10(1.7e-9), -6, 60)[1:]])
    panel_b = {}
    for (T, P) in CASES_B:
        tag = f"{int(T)}K_{int(P)}Pa"
        Kh = tomas_K(Dgrid, T, P, RHO_GRID, HAMAKER_H2SO4, "chan2001")
        K0 = tomas_K(Dgrid, T, P, RHO_GRID, 0.0, "chan2001")
        Rc = Kh / K0
        for pair, Di, ch in (("equal", Dgrid, np.diag(Rc)), ("1.7nm+D", np.full_like(Dgrid, Dgrid[0]), Rc[0, :])):
            va = np.array([alam_V(di, dj, T, P, RHO_GRID, HAMAKER_H2SO4) for di, dj in zip(Di, Dgrid)])
            vb = np.array([alam_V(di, dj, T, P, RHO_GRID, best["S&P/Alam"]) for di, dj in zip(Di, Dgrid)])
            if not (np.all(np.isfinite(va)) and np.all(np.isfinite(vb)) and np.all(np.isfinite(ch))):
                raise ValueError(f"non-finite panel (b) data {tag} {pair}")
            panel_b[(tag, pair)] = (ch, va, vb)
            print(f"[{tag}] {pair}: chan2001 {ch[0]:.3f} -> {ch[-1]:.3f}; S&P/Alam (6.4e-20) {va[0]:.3f} -> "
                  f"{va[-1]:.3f}, ratio {np.min(va/ch):.3f}-{np.max(va/ch):.3f}; S&P/Alam (best A) "
                  f"{vb[0]:.3f} -> {vb[-1]:.3f}, ratio {np.min(vb/ch):.3f}-{np.max(vb/ch):.3f}")

    # ----- save + figure -----------------------------------------------------
    npz = dict(Ared=Ared, Wk=Wk, Wc=Wc, Wc0=Wc0, E0_fit=E0, Einf_fit=Einf,
               A_grid=A_grid, chi_chan2001=chi["chan2001"], chi_alam=chi["S&P/Alam"],
               data_r_nm=rd, data_k=kd, data_sigma=sd, Dgrid=Dgrid)
    for (tag, pair), (ch, va, vb) in panel_b.items():
        npz[f"b_{tag}_{pair}_chan2001"] = ch
        npz[f"b_{tag}_{pair}_alam"] = va
        npz[f"b_{tag}_{pair}_alam_bestA"] = vb
    r_nm = np.linspace(20, 65, 91)
    a_m = r_nm * 1e-9
    curves = {
        "chan2001, A = 6.4e-20 J": (k_chan(a_m, HAMAKER_H2SO4), "#d95f02", "-", 1.8),
        # f"chan2001, best A = {best['chan2001']:.1e} J": (k_chan(a_m, best["chan2001"]), "#d95f02", ":"),
        # "S&P/Alam, A = 6.4e-20 J": (k_alam(a_m, HAMAKER_H2SO4), "#1f78b4", "-"),
        f"S&P/Alam, best A = {best['S&P/Alam']:.1e} J": (k_alam(a_m, best["S&P/Alam"]), "#33a02c", ":", 2.5),
        "Fuchs hard sphere": (np.array([fuchs_hs(a, T_A, P_A, RHO_PAPER) for a in a_m]) * to_unit, "0.4", "-.", 1.8),
    }
    for i, (lab, (y, _, _, _)) in enumerate(curves.items()):
        npz[f"a_curve{i}"] = y
    np.savez(os.path.join(OUT_DIR, "coag_vdw_alam.npz"), **npz)

    fig = plt.figure(figsize=(12, 12), constrained_layout=True)
    gs = fig.add_gridspec(3, 2)
    ax = fig.add_subplot(gs[0, :])
    ax.errorbar(rd, kd, yerr=sd, fmt="o", color="k", ms=4, capsize=2.5, lw=1,
                label="Chan & Mozurkewich data (digitized, approx.)")
    for lab, (y, c_, ls, lw) in curves.items():
        ax.plot(r_nm, y, color=c_, ls=ls, lw=lw, label=lab)
    ax.set_xlim(20, 65); ax.set_ylim(0, 3.5)
    ax.set_xlabel("Radius [nm] (equal-size particles, 298 K, 1 atm)")
    ax.set_ylabel("k [1e-9 cm$^3$/s] (paper convention, K/2)")
    ax.set_title("(a) Chan & Mozurkewich (2001) Fig. 5: chan2001 vs Seinfeld & Pandis / Alam")
    ax.legend(fontsize=8, ncol=2)

    for col, (T, P) in enumerate(CASES_B):
        tag = f"{int(T)}K_{int(P)}Pa"
        axb = fig.add_subplot(gs[1, col])
        for pair, lw, ls in (("equal", 2.2, "-"), ("1.7nm+D", 1.2, "--")):
            ch, va, vb = panel_b[(tag, pair)]
            axb.plot(Dgrid * 1e9, ch, color="#d95f02", lw=lw, ls=ls, label=f"chan2001, {pair}")
            # axb.plot(Dgrid * 1e9, va, color="#1f78b4", lw=lw, ls=ls, label=f"S&P/Alam, {pair}")
            axb.plot(Dgrid * 1e9, vb, color="#33a02c", lw=lw, ls=ls,
                     label=f"S&P/Alam, best A = {best['S&P/Alam']:.1e} J, {pair}")
        axb.axhline(1.0, color="0.7", lw=0.8)
        axb.set_xscale("log")
        axb.set_xlabel("Diameter D [nm]")
        axb.set_ylabel("K / K(own hard spheres)")
        axb.set_title(f"(b) {int(T)} K, {P/100:.0f} hPa")
        axb.legend(fontsize=7)

    axc = fig.add_subplot(gs[2, 0])
    axc.plot(Ared, Wk, color="#1f78b4", lw=2, label="W_k (Marlow 1980), free molecular")
    axc.plot(Ared, Einf, color="#d95f02", lw=2, label="E(inf) fit (chan2001)")
    axc.plot(Ared, Wc0, color="#1f78b4", lw=2, ls="--", label="W_c, no viscous term")
    axc.plot(Ared, E0, color="#d95f02", lw=1, ls=":", label="E(0) fit (chan2001)")
    axc.plot(Ared, Wc, color="#1f78b4", lw=1.2, ls="-.", label="W_c with viscous term (Alam)")
    axc.axhline(1.0, color="0.7", lw=0.8)
    axc.axvline(HAMAKER_H2SO4 / (KB * T_A), color="0.5", lw=0.8, ls=":")
    axc.set_xscale("log")
    axc.set_xlabel("A' = A/kT (equal sizes)")
    axc.set_ylabel("Enhancement factor")
    axc.set_title("(c) Limits: integrals vs Chan & Mozurkewich fits")
    axc.legend(fontsize=7)

    axd = fig.add_subplot(gs[2, 1])
    for name, c_ in (("chan2001", "#d95f02"), ("S&P/Alam", "#33a02c")):
        axd.plot(A_grid, chi[name], color=c_, lw=2, label=name)
    axd.axvline(HAMAKER_H2SO4, color="0.5", lw=0.8, ls=":", label="A = 6.4e-20 J")
    axd.axhline(chi_hs, color="0.4", lw=1, ls="-.", label="Fuchs hard sphere")
    axd.set_xscale("log"); axd.set_yscale("log")
    axd.set_xlabel("Hamaker constant A [J]")
    axd.set_ylabel("chi$^2$/N vs Fig. 5 data")
    axd.set_title("(d) Fit of A to the Chan & Mozurkewich  data")
    axd.legend(fontsize=8)

    png = os.path.join(OUT_DIR, "coag_vdw_alam.png")
    fig.savefig(png, dpi=150)
    if not os.path.getsize(png) > 10000:
        raise RuntimeError("figure file suspiciously small")
    print(f"\nwrote {png}\nwrote {os.path.join(OUT_DIR, 'coag_vdw_alam.npz')}")


if __name__ == "__main__":
    sys.exit(main())
