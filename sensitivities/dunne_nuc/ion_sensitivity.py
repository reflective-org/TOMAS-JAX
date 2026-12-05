"""Ion-pair production rate (fion) vs the overall Dunne 2016 nucleation rate.

Question: does a blanket x100 / x0.01 on the nucleation rate (`fn_scale`)
capture the uncertainty from the ion-pair production rate q?  fion enters only
the two ion-induced channels, ionc = sqrt(q/alpha_ion), so J_ion ~ q^0.5.

Step 2 (rate level, no box model): at stratospheric (T, P) levels, for the
whole CRAC:CRII range of ambient q (polar to tropics x solar minimum to
maximum, `crii_ion_production.py`), compute J_total, J_neutral, J_ion over an
H2SO4 grid, for both Dunne temperature fits (Table S1 'double_exp', Table S2
'single_exp') and NH3 = 0 / 100 pptv.  Reference q at each level is the
mid-latitude, 2008-solar-minimum value.  Reported:

  - ion fraction (Jbi + Jti) / J at the reference q
  - J(q) / J(q_ref): the equivalent fn_scale, against the 0.01 .. 100 band
  - the same for q = 0 and q_ref x 0.01 / x100 as bounds
  - Table S1 / S2 ratio, the other temperature-fit uncertainty

fion is per cm^3 of ambient air (see crii_ion_production.py).

Every result is computed twice: with the library's ionc = sqrt(q/alpha) (files
without suffix) and with Dunne's ion balance in which nucleation is the ion sink
so that J_ion <= q (`apply_cap`, files with suffix _cap).  The library itself is
unchanged.

    python -m sensitivities.dunne_nuc.ion_sensitivity [--smoke] [--plot-only]
"""
import argparse
import functools
import os

import numpy as np
import jax
import jax.numpy as jnp
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from tomas_jax.physics.nucleation import dunne_nucleation_rate
from sensitivities.dunne_nuc.common import air_density, ppbv_to_molec
from sensitivities.dunne_nuc.crii_ion_production import load as load_q

RESULTS = os.path.join(os.path.dirname(__file__), "results", "ion_sensitivity")
FORMS = ("double_exp", "single_exp")
NH3_PPTV = (0.0, 100.0)
H2SO4 = np.logspace(5, 8, 13)                 # molec/cm3
REF = "mid/min2008"                           # reference q case at every level
BAND = (0.01, 100.0)


def q_cases(level):
    """name -> ambient q [cm-3 s-1] for one level: CRII combinations + bounds."""
    q = dict(level["q"])
    ref = q[REF]
    q["zero"] = 0.0
    q["ref_x0.01"] = ref * 0.01
    q["ref_x100"] = ref * 100.0
    return q


def apply_cap(r, q, temp, mair):
    """Dunne 2016 SM Sect. 8 ion balance with nucleation as the ion sink.

    The library's ionc = sqrt(q/alpha) is the X -> 0 limit.  Dunne's steady state
    is n = (sqrt(X^2 + 4 alpha q) - X) / (2 alpha) with X = (Jbi + Jti) / n
    (the chamber wall and aerosol terms of X are left out: the paper gives no
    aerosol formula).  Since Jbi + Jti = k n for fixed H2SO4/NH3/T, X is the
    uncapped rate divided by the uncapped ionc, and J_ion = X n <= q follows
    exactly.  Only Jbi and Jti change.

    r: (case, h2so4, 5) library rates; q: (case,) ambient q.  Returns same shape.
    """
    alpha = 6e-8 * np.sqrt(300.0 / temp) + 6e-26 * mair * (300.0 / temp) ** 4
    q = np.asarray(q, float)[:, None]
    ionc0 = np.sqrt(q / alpha)
    j_ion0 = r[..., 3] + r[..., 4]
    with np.errstate(divide="ignore", invalid="ignore"):
        x = np.where(ionc0 > 0, j_ion0 / ionc0, 0.0)
    # same root as (sqrt(x^2 + 4 alpha q) - x) / (2 alpha), without the cancellation at large x
    n = 2.0 * q / (np.sqrt(x * x + 4.0 * alpha * q) + x)
    j_ion = x * n
    with np.errstate(divide="ignore", invalid="ignore"):
        s = np.where(j_ion0 > 0, j_ion / j_ion0, 1.0)
    out = r.copy()
    out[..., 3] = r[..., 3] * s
    out[..., 4] = r[..., 4] * s
    out[..., 0] = r[..., 1] + r[..., 2] + out[..., 3] + out[..., 4]
    return out


@functools.partial(jax.jit, static_argnames=("form",))
def _rates(temp, fion, h2so4, nh3, mair, form):
    f = jax.vmap(lambda t, q, h, n, m: jnp.stack(
        dunne_nucleation_rate(t, q, h, n, m, None, form)))
    return f(temp, fion, h2so4, nh3, mair)     # (N, 5): total, Jbn, Jtn, Jbi, Jti


def compute(smoke=False):
    data = load_q()
    levels = data["levels"]
    keys = list(levels)[:2] if smoke else list(levels)
    h2 = H2SO4[::6] if smoke else H2SO4
    out = {"levels": keys, "h2so4": h2, "nh3_pptv": np.array(NH3_PPTV)}
    for form in FORMS:
        for ik, k in enumerate(keys):
            lv = levels[k]
            cases = q_cases(lv)
            names = list(cases)
            T, P = lv["temp"], lv["pres"]
            mair = float(air_density(T, P))
            rows = []
            for nh3_p in NH3_PPTV:
                nh3 = float(ppbv_to_molec(nh3_p * 1e-3, T, P))
                grid = [(cases[n], h, nh3) for n in names for h in h2]
                q, h, n = (np.array(c) for c in zip(*grid))
                r = np.asarray(_rates(jnp.full_like(q, T), jnp.asarray(q), jnp.asarray(h),
                                      jnp.asarray(n), jnp.full_like(q, mair), form))
                rows.append(r.reshape(len(names), len(h2), 5))
            out[f"{form}/{k}/rates"] = np.stack(rows)           # (nh3, case, h2so4, 5)
            qv = np.array([cases[n] for n in names])
            out[f"{form}/{k}/rates_cap"] = np.stack(
                [apply_cap(x, qv, T, mair) for x in rows])      # J_ion <= q
            out[f"{form}/{k}/cases"] = np.array(names)
            out[f"{form}/{k}/q"] = np.array([cases[n] for n in names])
            out[f"{form}/{k}/T"] = T
            out[f"{form}/{k}/P"] = P
    return out


def checks(res):
    """Fail loudly: NaN, sqrt law, neutral independence of q."""
    for form in FORMS:
        for k in res["levels"]:
            r = res[f"{form}/{k}/rates"]
            names = list(res[f"{form}/{k}/cases"])
            if not np.all(np.isfinite(r)):
                raise RuntimeError(f"non-finite rate: {form} {k} km")
            a, b = names.index("ref_x0.01"), names.index("ref_x100")
            ref = names.index(REF)
            ion = lambda i: r[:, i, :, 3] + r[:, i, :, 4]
            neu = lambda i: r[:, i, :, 1] + r[:, i, :, 2]
            # q_ref x100 vs x0.01 -> 1e4 in q -> 1e2 in ionc
            m = ion(a) > 0
            if m.any():
                ratio = ion(b)[m] / ion(a)[m]
                if not np.allclose(ratio, 100.0, rtol=1e-9):
                    raise RuntimeError(f"sqrt law broken: {form} {k}: {ratio.min()} {ratio.max()}")
            for i in range(len(names)):
                if not np.allclose(neu(i), neu(ref), rtol=1e-12, atol=0):
                    raise RuntimeError(f"neutral J depends on q: {form} {k} {names[i]}")
            # capped variant: J_ion <= q (and <= uncapped), neutral unchanged, equal where ion << q
            rc = res[f"{form}/{k}/rates_cap"]
            q = res[f"{form}/{k}/q"]
            ionc_ = rc[..., 3] + rc[..., 4]
            if not np.all(np.isfinite(rc)):
                raise RuntimeError(f"non-finite capped rate: {form} {k} km")
            if np.any(ionc_ > q[None, :, None] * (1 + 1e-9)):
                raise RuntimeError(f"capped J_ion exceeds q: {form} {k} km")
            if np.any(ionc_ > (r[..., 3] + r[..., 4]) * (1 + 1e-9)):
                raise RuntimeError(f"capped J_ion exceeds uncapped: {form} {k} km")
            if not np.allclose(rc[..., 1] + rc[..., 2], r[..., 1] + r[..., 2], rtol=1e-12, atol=0):
                raise RuntimeError(f"cap changed neutral J: {form} {k} km")
            low = (r[..., 3] + r[..., 4]) < 1e-6 * q[None, :, None]
            if low.any() and not np.allclose(ionc_[low], (r[..., 3] + r[..., 4])[low], rtol=1e-4):
                raise RuntimeError(f"cap changed J_ion where J_ion << q: {form} {k} km")


def summary(res, suf=""):
    h2 = res["h2so4"]
    print(f"\n[{suf or '_uncapped'}] ref q = {REF}; band on J: {BAND[0]} .. {BAND[1]}")
    for form in FORMS:
        for ni, nh3 in enumerate(NH3_PPTV):
            print(f"\n=== {form}, NH3 = {nh3:g} pptv ===")
            print(f"{'km':>4} {'T':>6} {'q_ref':>6} {'q range':>13} | "
                  f"{'ion frac @ref (min..max over H2SO4)':>36} | "
                  f"{'J(q)/J(ref) CRII range: min .. max':>36} | {'q=0':>9} {'ref/100':>9} {'ref*100':>9}")
            for k in res["levels"]:
                r = res[f"{form}/{k}/rates{suf}"][ni]
                names = list(res[f"{form}/{k}/cases"])
                q = res[f"{form}/{k}/q"]
                ref = names.index(REF)
                jt = r[:, :, 0]
                with np.errstate(divide="ignore", invalid="ignore"):
                    ionfrac = (r[ref, :, 3] + r[ref, :, 4]) / jt[ref]
                    ratio = jt / jt[ref]
                crii = [i for i, n in enumerate(names) if "/" in n]
                lo, hi = ratio[crii].min(), ratio[crii].max()
                z, s, b = (names.index(x) for x in ("zero", "ref_x0.01", "ref_x100"))
                print(f"{k:>4} {res[f'{form}/{k}/T']:6.1f} {q[ref]:6.2f} "
                      f"{q[crii].min():5.1f}..{q[crii].max():5.1f} | "
                      f"{np.nanmin(ionfrac):16.3g} .. {np.nanmax(ionfrac):<16.3g} | "
                      f"{lo:16.3g} .. {hi:<16.3g} | "
                      f"{ratio[z].min():9.3g} {ratio[s].min():9.3g} {ratio[b].max():9.3g}")
    print("\nTable S1 / S2 total-J ratio at ref q, NH3 = 0 (min .. max over H2SO4):")
    for k in res["levels"]:
        a = res[f"double_exp/{k}/rates{suf}"][0]
        b = res[f"single_exp/{k}/rates{suf}"][0]
        names = list(res[f"double_exp/{k}/cases"])
        ref = names.index(REF)
        with np.errstate(divide="ignore", invalid="ignore"):
            rr = a[ref, :, 0] / b[ref, :, 0]
        print(f"{k:>4} km: {np.nanmin(rr):9.3g} .. {np.nanmax(rr):9.3g}")


def plot(res, suf=""):
    os.makedirs(RESULTS, exist_ok=True)
    h2 = res["h2so4"]
    keys = res["levels"]
    cols = plt.cm.viridis(np.linspace(0, 0.9, len(keys)))
    # 1: J(q)/J(ref) envelope over the CRII range vs the fn_scale band
    fig, axs = plt.subplots(len(NH3_PPTV), len(FORMS), figsize=(13, 7), sharex=True, sharey=True)
    for ni in range(len(NH3_PPTV)):
        for fi, form in enumerate(FORMS):
            ax = axs[ni, fi]
            for c, k in zip(cols, keys):
                r = res[f"{form}/{k}/rates{suf}"][ni]
                names = list(res[f"{form}/{k}/cases"])
                crii = [i for i, n in enumerate(names) if "/" in n]
                jt = r[:, :, 0]
                with np.errstate(divide="ignore", invalid="ignore"):
                    ratio = jt / jt[names.index(REF)]
                ax.fill_between(h2, ratio[crii].min(0), ratio[crii].max(0), color=c, alpha=0.35)
                ax.plot(h2, ratio[names.index("zero")], color=c, ls=":", lw=1)
                ax.plot([], [], color=c, label=f"{k} km")
            for b in BAND:
                ax.axhline(b, color="k", lw=1, ls="--")
            ax.set_xscale("log")
            ax.set_yscale("log")
            ax.set_ylim(5e-3, 2e2)
            ax.set_title(f"{form}, NH3 = {NH3_PPTV[ni]:g} pptv")
            if ni == len(NH3_PPTV) - 1:
                ax.set_xlabel("H2SO4 [molec cm$^{-3}$]")
            if fi == 0:
                ax.set_ylabel("J(q) / J(q$_{ref}$)")
    axs[0, 0].legend(fontsize=8, ncol=2)
    fig.suptitle("Total J over the CRII q range (bands) and q = 0 (dotted); dashed = x0.01 / x100 scaling")
    fig.tight_layout()
    fig.savefig(os.path.join(RESULTS, f"J_ratio_vs_fn_scale_band{suf}.png"), dpi=150)
    plt.close(fig)
    # 2: ion fraction at the reference q
    fig, axs = plt.subplots(1, len(FORMS), figsize=(13, 4.5), sharey=True)
    for fi, form in enumerate(FORMS):
        for c, k in zip(cols, keys):
            r = res[f"{form}/{k}/rates{suf}"][0]
            names = list(res[f"{form}/{k}/cases"])
            ref = names.index(REF)
            with np.errstate(divide="ignore", invalid="ignore"):
                axs[fi].plot(h2, (r[ref, :, 3] + r[ref, :, 4]) / r[ref, :, 0], color=c, label=f"{k} km")
        axs[fi].set_xscale("log")
        axs[fi].set_xlabel("H2SO4 [molec cm$^{-3}$]")
        axs[fi].set_title(f"{form}, NH3 = 0, q$_{{ref}}$")
    axs[0].set_ylabel("ion-induced fraction of J")
    axs[0].legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(RESULTS, f"ion_fraction{suf}.png"), dpi=150)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    ap.add_argument("--plot-only", action="store_true")
    a = ap.parse_args()
    path = os.path.join(RESULTS, "rates.npz")
    if a.plot_only:
        if not os.path.exists(path):
            raise FileNotFoundError(f"Missing NPZ: {path}. Run the study first.")
        res = dict(np.load(path, allow_pickle=False))
        res["levels"] = [str(x) for x in res["levels"]]
    else:
        res = compute(a.smoke)
        checks(res)
        os.makedirs(RESULTS, exist_ok=True)
        np.savez(path if not a.smoke else path.replace("rates", "rates_smoke"), **res)
    for suf in ("", "_cap"):
        summary(res, suf)
        plot(res, suf)


if __name__ == "__main__":
    main()
