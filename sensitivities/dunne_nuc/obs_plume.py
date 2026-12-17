"""Fit a short plume in a SABRE flight with one box, scanning the assumed plume age.

A crossing of a few 75 s windows is not a time series: the plume's age is unknown. The
box starts from the quiet air just before the plume (initial size distribution), takes
T, P, RH, SO2 and the OH prior from the plume windows, and is compared with the plume
windows after `age` minutes. J and P (one window of that length) are fitted for each
assumed age and organic fraction; the table shows how much of the answer is the age.

Default: the 2023-03-14 event at 25.35-25.38 h UTC (15.1 km, 106 hPa), where N(2.8-10 nm)
rises from ~0 to 5-8e3 cm-3 for two windows while SO2 rises from ~8 to ~40 pptv.

    python -m sensitivities.dunne_nuc.obs_plume [--ages 3 6 12 30 60] [--org-fracs 0 0.5]
"""
import os
import argparse

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from . import inverse_j as ij
from . import sabre_obs as so

FIGDIR = os.path.join(ij.RESULTS, 'figures')


def budget_p(date, plume, init, tau_min, org_frac=0.0, rho=1836.0):
    """P [cm-3 s-1] needed to make the plume's excess nucleation-mode volume (NAerosol
    V_Nucl, STP) as sulfuric acid in tau_min minutes: a lower bound on the H2SO4 supply
    (organics would add mass and need more). Also returns the excess volume in pptv."""
    f = so.load_flight(date)
    h = f['hours']
    pl = (h >= plume[0]) & (h <= plume[1])
    bg = (h >= init[0]) & (h <= init[1])
    dV = np.nanmean(f['V_Nucl_stp'][pl]) - np.nanmean(f['V_Nucl_stp'][bg])         # um3 cm-3 STP
    n_stp = 101325.0 / (8.314462 * 273.15) * 1e-6                                   # mol cm-3
    mol_stp = dV * 1e-12 * rho * 1e-3 / 98.0              # mol H2SO4 per cm3 of STP air (rho kg/m3 -> g/um3 1e-12)
    molec = mol_stp * 6.02214076e23 * np.nanmean(f['stp_to_amb'][pl])               # molecules per ambient cm3
    return molec / (tau_min * 60.0) / (1.0 - org_frac), mol_stp / n_stp * 1e12      # P; excess volume [pptv]


def fit_plume(date, plume, init, ages_min, org_fracs, sigma_ps=(0.5, 3.0), oh_prior='raqms', log=print):
    """Returns {(age_min, org_frac, sigma_p): result}. plume = (t0, t1) hours covering the plume windows."""
    tc = 0.5 * (plume[0] + plume[1])
    half_min = 0.5 * (plume[1] - plume[0]) * 60.0 + 0.2
    out = {}
    for age in ages_min:
        tau = age / 60.0
        for f in org_fracs:
            p0, _ = budget_p(date, plume, init, age, f)
            for sp in sigma_ps:
                seg_kw = dict(bin_h=tau, half_min=half_min, init_hours=init, cond_hours=plume)
                res = ij.run_obs(date, hours=(tc - tau, tc + 0.0125),
                                 name=f'plume_{date}_age{age:g}min_org{f:g}_sp{sp:g}', seg_kw=seg_kw,
                                 window_h=tau, oh_prior=oh_prior, org_frac=f, sigma_p=sp, p0=p0,
                                 log=lambda *_: None)
                out[(age, f, sp)] = res
                log(f"age {age:5.0f} min, org {f:.1f}, sigma_P {sp:3.1f}: J {res['J'][0]:9.3g}, P {res['P'][0]:9.3g} "
                    f"cm-3 s-1, implied OH {res['oh_implied'][0]:9.3g} (RAQMS {res['oh_raqms']:.2g}), "
                    f"J/ceiling {res['J_over_ceiling'][0]:6.2f}, clamp {res['aux_frac_clamp'][0]:.2f}, "
                    f"rms ln misfit nmass {res['misfit_rms_ln']['nmass']:.2f} dndlog {res['misfit_rms_ln']['dndlog']:.2f}, "
                    f"cost {res['cost_hist'][-1]:.3g}")
    return out


def fit_multistart(date, plume, init, ages_min, org_frac=0.5, sigma_ps=(0.5, 3.0),
                   j_starts=(1e-2, 1.0, 1e2, 1e4), p_mult=(0.1, 1.0, 10.0, 100.0),
                   oh_prior='raqms', log=print):
    """Multi-start fits: every (J start, P start = p_mult x budget P) per age and sigma_P.
    The J prior stays at the default centre (``j_prior``), only the start moves, so the
    cost is the same function in every start. Returns {(age, sigma_p, j0, pmult): result or
    the exception text}; results are saved under explicit names (plume_ms_*)."""
    tc = 0.5 * (plume[0] + plume[1])
    half_min = 0.5 * (plume[1] - plume[0]) * 60.0 + 0.2
    out = {}
    for age in ages_min:
        tau = age / 60.0
        pb, _ = budget_p(date, plume, init, age, org_frac)
        seg_kw = dict(bin_h=tau, half_min=half_min, init_hours=init, cond_hours=plume)
        seg = ij.obs_segment(date, hours=(tc - tau, tc + 0.0125), **seg_kw)
        jp = max(float(np.mean(seg['y']['nmass'][seg['valid']['nmass'][:, 0] > 0, 0])) / (3600.0 * tau), 1e-4)
        for sp in sigma_ps:
            for j0 in j_starts:
                for pm in p_mult:
                    key = (age, sp, j0, pm)
                    try:
                        out[key] = ij.run_obs(date, hours=(tc - tau, tc + 0.0125),
                                              name=f'plume_ms_{date}_age{age:g}_org{org_frac:g}_sp{sp:g}_j{j0:g}_p{pm:g}',
                                              seg_kw=seg_kw, window_h=tau, oh_prior=oh_prior, org_frac=org_frac,
                                              sigma_p=sp, p0=pb * pm, j0=j0, j_prior=jp, log=lambda *_: None)
                        r = out[key]
                        log(f"age {age:4.0f} sP {sp:3.1f} J0 {j0:7.0e} P0 {pm:6.1f}xbudget: cost {r['cost_hist'][-1]:10.4g} "
                            f"({len(r['cost_hist'])} it), J {r['J'][0]:9.3g}, P {r['P'][0]:9.3g}, OH {r['oh_implied'][0]:9.3g}, "
                            f"rms nmass {r['misfit_rms_ln']['nmass']:.2f}")
                    except Exception as e:           # a start that fails is reported, not dropped
                        out[key] = f'{type(e).__name__}: {e}'
                        log(f"age {age:4.0f} sP {sp:3.1f} J0 {j0:7.0e} P0 {pm:6.1f}xbudget: FAILED {out[key]}")
    return out


def plot(out, date, path, plume=(25.34, 25.385), init=(25.24, 25.335)):
    ages = sorted({k[0] for k in out})
    fs = sorted({k[1] for k in out})
    sps = sorted({k[2] for k in out})
    r0 = next(iter(out.values()))
    k1 = float(ij.calc_k1_so2_oh(r0['cond_T'], r0['cond_P'], 0.01))
    so2 = float(ij.ppbv_to_molec(r0['so2_ppbv'], r0['cond_T'], r0['cond_P']))
    fig, ax = plt.subplots(1, 3, figsize=(18, 5.2))
    labels = ['ch1 (3 nm)', 'ch2 (8)', 'ch3 (12)', 'ch4 (27)', 'ch5 (53)']
    best = {a_: min((out[(a_, f, sp)] for f in fs for sp in sps), key=lambda r: r['cost_hist'][-1]) for a_ in ages}
    ax[0].bar(np.arange(5), r0['y_obs']['nmass'][0], 0.8, color='0.85', edgecolor='k', label='observed (plume, 2 windows)')
    for i, a_ in enumerate(ages):
        ax[0].plot(np.arange(5), best[a_]['y_model']['nmass'][0], 'o-', ms=5, lw=1,
                   color=plt.cm.viridis(i / max(len(ages) - 1, 1)), label=f'best fit, age {a_:g} min')
    ax[0].set_yscale('log'); ax[0].set_xticks(np.arange(5)); ax[0].set_xticklabels(labels, rotation=20)
    ax[0].set_ylabel('NMASS channel (Fig. S19 kernels), STP [cm$^{-3}$]')
    ax[0].set_title('(a) channels: observed vs lowest-cost fit per age'); ax[0].legend(fontsize=7)
    for f in fs:
        for sp, ls in zip(sps, ('--', '-')):
            ax[1].loglog(ages, [out[(a_, f, sp)]['J'][0] for a_ in ages], 'o' + ls, ms=4,
                         label=f'J, org {f:g}, $\\sigma_P$ {sp:g}')
    ax[1].set_xlabel('assumed plume age [min]'); ax[1].set_ylabel('J [cm$^{-3}$ s$^{-1}$]')
    ax[1].set_title('(b) fitted J'); ax[1].legend(fontsize=7)
    for f in fs:
        for sp, ls in zip(sps, ('--', '-')):
            ax[2].loglog(ages, [out[(a_, f, sp)]['oh_implied'][0] for a_ in ages], 'o' + ls, ms=4,
                         label=f'fit, org {f:g}, $\\sigma_P$ {sp:g}')
    amin = np.array(ages, float)
    ax[2].loglog(amin, [budget_p(date, plume, init, a_, 0.0)[0] / (k1 * so2) for a_ in ages], 'k:', lw=2,
                 label='OH to make the excess nucleation-mode volume as H$_2$SO$_4$')
    ax[2].axhline(r0['oh_raqms'], color='gray', ls='-.', label='RAQMS OH')
    ax[2].set_xlabel('assumed plume age [min]'); ax[2].set_ylabel('implied OH [cm$^{-3}$]')
    ax[2].set_title('(c) OH implied by fitted P and measured SO$_2$ (k$_1$ = %.1e)' % k1); ax[2].legend(fontsize=7)
    fig.suptitle(f'SABRE {date}, plume at 25.35-25.38 h UTC, 15.1 km: one-box fits scanned over the assumed age '
                 f'(SO$_2$ {r0["so2_ppbv"] * 1e3:.0f} pptv, {r0["cond_T"]:.0f} K, {r0["cond_P"] / 100:.0f} hPa)')
    fig.tight_layout()
    os.makedirs(os.path.dirname(path), exist_ok=True)
    fig.savefig(path, dpi=130)
    return path


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument('--date', default='20230314')
    ap.add_argument('--plume', type=float, nargs=2, default=(25.34, 25.385), metavar=('T0', 'T1'))
    ap.add_argument('--init', type=float, nargs=2, default=(25.24, 25.335), metavar=('T0', 'T1'))
    ap.add_argument('--ages', type=float, nargs='+', default=[3, 6, 12, 30, 60], help='minutes')
    ap.add_argument('--org-fracs', type=float, nargs='+', default=[0.0, 0.5])
    ap.add_argument('--sigma-ps', type=float, nargs='+', default=[0.5, 3.0],
                    help='P prior widths [decades]: 0.5 respects the OH prior, 3 leaves P almost free')
    ap.add_argument('--oh-prior', default='raqms')
    ap.add_argument('--multistart', action='store_true', help='multi-start grid instead of the age scan')
    a = ap.parse_args()
    if a.multistart:
        fit_multistart(a.date, tuple(a.plume), tuple(a.init), a.ages, org_frac=a.org_fracs[-1],
                       sigma_ps=tuple(a.sigma_ps), oh_prior=a.oh_prior)
        raise SystemExit
    out = fit_plume(a.date, tuple(a.plume), tuple(a.init), a.ages, a.org_fracs,
                    sigma_ps=tuple(a.sigma_ps), oh_prior=a.oh_prior)
    print(plot(out, a.date, os.path.join(FIGDIR, f'plume_{a.date}.png'), tuple(a.plume), tuple(a.init)))
