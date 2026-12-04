"""S&P/Alam vdW enhancement at physical Hamaker constants (molecular route, Hirschfelder).

Reuses coag_vdw_alam.py. A values (docs/coagulation_vdw.md, "Hamaker constants from
molecular constants"): 3.7e-20 (Lifshitz water), 6.4e-20 (Chan & Mozurkewich), 8e-20
(London water), 1.2e-19 (upper H2SO4/H2O proxy), plus the 7.7e-19 refit for reference.
Prints chi2/N against Fig. 5 and the enhancement over hard spheres; writes
benchmarks/results/coag_vdw/coag_vdw_alam_physical.{png,npz}.

    python -m benchmarks.python.coag_vdw_alam_physical
"""
import os
import sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from tomas_jax.core.config import KB
from tomas_jax.physics.coagulation_kernel import HAMAKER_H2SO4
from benchmarks.python.coag_vdw_validation import (
    FIG5_DATA, OUT_DIR, RHO_PAPER, RHO_GRID, T_A, P_A, CASES_B, UNIT, fuchs_hs, tomas_K)
from benchmarks.python.coag_vdw_alam import alam_V

A_PHYS = {"3.7e-20 (Lifshitz water)": 3.7e-20, "8e-20 (London water)": 8.0e-20,
          "1.2e-19 (upper H2SO4/H2O)": 1.2e-19}
A_REF = {"6.4e-20 (chan2001 fit)": HAMAKER_H2SO4, "7.7e-19 (S&P/Alam refit)": 7.7e-19}
ALL = {**A_PHYS, **A_REF}


def main():
    os.makedirs(OUT_DIR, exist_ok=True)
    data = np.array([(r, k, s) for _, r, k, s in FIG5_DATA])
    rd, kd, sd = data.T
    to_unit = 1.0e6 / UNIT
    hs = lambda a: fuchs_hs(a, T_A, P_A, RHO_PAPER) * to_unit
    k_alam = lambda a_arr, A: np.array([alam_V(2 * a, 2 * a, T_A, P_A, RHO_PAPER, A) * hs(a) for a in a_arr])
    n = len(kd)
    chi_hs = np.sum(((kd - np.array([hs(a * 1e-9) for a in rd])) / sd) ** 2) / n
    print(f"Fig. 5 chi2/N: Fuchs hard sphere {chi_hs:.2f}")
    out = {}
    for lab, A in ALL.items():
        chi = np.sum(((kd - k_alam(rd * 1e-9, A)) / sd) ** 2) / n
        print(f"  S&P/Alam A = {lab:28s} A/kT = {A/(KB*T_A):6.1f}  chi2/N = {chi:6.2f}")
        out[lab] = chi

    D = np.concatenate([[1.7e-9], np.logspace(np.log10(1.7e-9), -6, 40)[1:]])
    fig, axs = plt.subplots(1, 3, figsize=(16, 4.6), constrained_layout=True)
    r_nm = np.linspace(20, 65, 46)
    axs[0].errorbar(rd, kd, yerr=sd, fmt="ko", ms=3, capsize=2, label="data (digitized)")
    axs[0].plot(r_nm, [hs(a * 1e-9) for a in r_nm], "0.4", ls="-.", label="Fuchs hard sphere")
    cols = plt.cm.viridis(np.linspace(0, 0.9, len(ALL)))
    for (lab, A), c in zip(ALL.items(), cols):
        axs[0].plot(r_nm, k_alam(r_nm * 1e-9, A), color=c, label=f"S&P/Alam {lab}")
    axs[0].set(xlim=(20, 65), ylim=(0, 4), xlabel="Radius [nm]", ylabel="k [1e-9 cm3/s]",
               title="(a) Fig. 5, 298 K / 1 atm"); axs[0].legend(fontsize=6)
    npz = dict(D=D)
    for ax, (T, P) in zip(axs[1:], CASES_B):
        K0 = tomas_K(D, T, P, RHO_GRID, 0.0, "chan2001")
        Kc = np.diag(tomas_K(D, T, P, RHO_GRID, HAMAKER_H2SO4, "chan2001")) / np.diag(K0)
        ax.plot(D * 1e9, Kc, "#d95f02", lw=2.5, label="chan2001, A = 6.4e-20 J")
        for (lab, A), c in zip(ALL.items(), cols):
            v = np.array([alam_V(d, d, T, P, RHO_GRID, A) for d in D])
            ax.plot(D * 1e9, v, color=c, label=f"S&P/Alam {lab}")
            npz[f"V_{int(T)}K_{lab[:7]}"] = v
            print(f"[{int(T)} K, {P/100:.0f} hPa] equal pairs, A={lab:28s}: V(1.7nm) {v[0]:.2f}, V(10nm) "
                  f"{np.interp(10e-9, D, v):.2f}, V(1um) {v[-1]:.2f}; ratio to chan2001 {np.min(v/Kc):.2f}-{np.max(v/Kc):.2f}")
        ax.axhline(1, color="0.7", lw=0.8); ax.set_xscale("log")
        ax.set(xlabel="Diameter [nm] (equal pair)", ylabel="enhancement over own hard spheres",
               title=f"(b) {int(T)} K, {P/100:.0f} hPa"); ax.legend(fontsize=6)
    np.savez(os.path.join(OUT_DIR, "coag_vdw_alam_physical.npz"), **npz)
    png = os.path.join(OUT_DIR, "coag_vdw_alam_physical.png")
    fig.savefig(png, dpi=140)
    print("wrote", png)


if __name__ == "__main__":
    sys.exit(main())
