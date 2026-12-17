"""Figures for the SABRE 2023-03-14 plume: flight diagnostics around the plume, and the
cost of every start of the multi-start fits (obs_plume --multistart).

    python -m sensitivities.dunne_nuc.plot_plume [--date 20230314]

Writes results/figures/plume_diagnostics_<date>.png, plume_multistart_<date>.png and
plume_psd_<date>.png (observed size distribution against the fits).
Raises if the flight data or the multi-start files are missing.
"""
import argparse
import glob
import os
import re

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

from . import inverse_j as ij
from . import sabre_obs as so

FIGDIR = os.path.join(ij.RESULTS, 'figures')
INK, MUTED = '#1f2328', '#6b7280'
BLUE, ORANGE = '#1f6fb2', '#d9822b'


def _shade(ax, init, plume):
    ax.axvspan(*init, color='0.85', lw=0)
    ax.axvspan(*plume, color='#f4c7a1', lw=0)


def diagnostics(date, path, t_range=(24.9, 25.7), plume=(25.34, 25.385), init=(25.24, 25.335)):
    f = so.load_flight(date)
    h = f['hours']
    m = (h >= t_range[0]) & (h <= t_range[1])
    n80 = so.n_above(np.nan_to_num(f['dndlog_stp']), 80.0)
    caps = f['caps_stp']['Ntot']
    panels = [
        ('(a) particle number (STP)', 'cm$^{-3}$', [('2.8-10 nm', f['n_nuc_stp'], BLUE), ('> 80 nm', n80, ORANGE)], True),
        ('(b) SO$_2$', 'pptv', [('SO$_2$', f['so2_pptv'], BLUE)], False),
        ('(c) N$_2$O (air-mass tracer)', 'ppb', [('N$_2$O', f['n2o_ppb'], BLUE)], False),
        ('(d) O$_3$', 'ppb', [('O$_3$', f['o3_ppb'], BLUE)], False),
        ('(e) CAPS-CAS coarse number, 0.5-50 $\\mu$m (STP)', 'cm$^{-3}$', [('CAPS Ntot', caps, BLUE)], False),
        ('(f) black carbon (ambient)', 'ng m$^{-3}$', [('BC', f['bc_amb_ng_m3'], BLUE)], False),
    ]
    fig, axs = plt.subplots(2, 3, figsize=(15, 7.2), sharex=True)
    for ax, (title, unit, series, log) in zip(axs.ravel(), panels):
        _shade(ax, init, plume)
        for lab, y, c in series:
            ax.plot(h[m], np.asarray(y)[m], '-o', ms=4, lw=1.2, color=c, label=lab, mec='white', mew=0.6)
        if log:
            ax.set_yscale('log')
        ax.set_title(title, loc='left', fontsize=10, color=INK)
        ax.set_ylabel(unit, color=MUTED)
        ax.grid(alpha=0.25, lw=0.5)
        ax.spines[['top', 'right']].set_visible(False)
        if len(series) > 1:
            ax.legend(frameon=False, fontsize=8, loc='center left')
    for ax in axs[1]:
        ax.set_xlabel('time [h UTC]', color=MUTED)
    axs[0, 0].text(np.mean(init), 0.97, 'init', transform=axs[0, 0].get_xaxis_transform(), ha='center', va='top', fontsize=8, color=MUTED)
    axs[0, 0].text(np.mean(plume), 0.97, 'plume', transform=axs[0, 0].get_xaxis_transform(), ha='center', va='top', fontsize=8, color='#a3541a')
    fig.suptitle(f'SABRE {date}: 75 s windows around the plume at {plume[0]}-{plume[1]} h '
                 f'(altitude {np.nanmean(f["alt_m"][(h >= plume[0]) & (h <= plume[1])]) / 1e3:.1f} km in the plume; shaded: init windows, plume)', fontsize=11, color=INK)
    fig.tight_layout()
    os.makedirs(os.path.dirname(path), exist_ok=True)
    fig.savefig(path, dpi=130)
    return path


def multistart(date, path, org=0.5):
    pat = os.path.join(ij.OUTDIR, f'plume_ms_{date}_age*_org{org:g}_sp*_j*_p*.npz')
    files = sorted(glob.glob(pat))
    if not files:
        raise FileNotFoundError(f"Missing multi-start files {pat}. Run obs_plume --multistart first.")
    rx = re.compile(r'age([\d.]+)_org[\d.]+_sp([\d.]+)_j([\d.e+-]+)_p([\d.e+-]+)\.npz')
    rows = []
    for fn in files:
        a, sp, j0, pm = (float(x) for x in rx.search(os.path.basename(fn)).groups())
        with np.load(fn, allow_pickle=True) as z:
            rows.append((a, sp, j0, pm, float(z['cost_hist'][-1]), float(z['oh_implied'][0])))
    rows = np.array(rows)
    ages = sorted(set(rows[:, 0]))
    sps = sorted(set(rows[:, 1]))
    pms = sorted(set(rows[:, 3]))
    cols = plt.cm.viridis(np.linspace(0.1, 0.85, len(pms)))
    fig, axs = plt.subplots(len(sps), len(ages), figsize=(15, 3.6 * len(sps)), squeeze=False)
    for i, sp in enumerate(sps):
        for k, a in enumerate(ages):
            ax = axs[i, k]
            sel = (rows[:, 0] == a) & (rows[:, 1] == sp)
            best = rows[sel, 4].min()
            for q, (pm, c) in enumerate(zip(pms, cols)):
                s = sel & (rows[:, 3] == pm)
                # the four P starts share each J start: offset them sideways so none hides another
                ax.plot(rows[s, 2] * 10 ** (0.12 * (q - 1.5)), rows[s, 4], 'o', ms=6, color=c, mec='white', mew=0.6,
                        label=f'P start {pm:g} x budget P')
            ax.axhline(best, color=INK, lw=0.8, ls=':')
            ax.text(0.02, 0.04, f'best {best:.3g}', transform=ax.transAxes, fontsize=8, color=INK)
            ax.set_xscale('log'); ax.set_yscale('log')
            ax.set_title(f'age {a:g} min, $\\sigma_P$ {sp:g}', loc='left', fontsize=10, color=INK)
            ax.grid(alpha=0.25, lw=0.5)
            ax.spines[['top', 'right']].set_visible(False)
            if k == 0:
                ax.set_ylabel('final cost', color=MUTED)
            if i == len(sps) - 1:
                ax.set_xlabel('J start [cm$^{-3}$ s$^{-1}$]', color=MUTED)
    h_, l_ = axs[0, 0].get_legend_handles_labels()
    fig.legend(h_, l_, loc='lower center', ncol=len(pms), frameon=False, fontsize=9)
    fig.suptitle(f'SABRE {date} plume, multi-start fits (organic fraction {org:g}): final cost of each of '
                 f'{len(rows)} starts; points at the same height reached the same minimum, the stalled one is the highest',
                 fontsize=10.5, color=INK)
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    fig.savefig(path, dpi=130)
    return path


def psd(date, path, org=0.5, plume=(25.34, 25.385), init=(25.24, 25.335), sabre_range_nm=(80.0, 1000.0)):
    """Observed plume dN/dlogDp (SABRE, STP) with the init windows and the lowest-cost
    multi-start fit at each assumed age."""
    files = sorted(glob.glob(os.path.join(ij.OUTDIR, f'plume_ms_{date}_age*_org{org:g}_sp*_j*_p*.npz')))
    if not files:
        raise FileNotFoundError("Missing multi-start files. Run obs_plume --multistart first.")
    best = {}
    for fn in files:
        a = float(re.search(r'age([\d.]+)_', fn).group(1))
        with np.load(fn, allow_pickle=True) as z:
            c = float(z['cost_hist'][-1])
            if a not in best or c < best[a][0]:
                best[a] = (c, z['y_model'].item()['dndlog'][0], z['y_obs'].item()['dndlog'][0],
                           z['edges_m'], z['y_model'].item()['nmass'][0], z['y_obs'].item()['nmass'][0])
    f = so.load_flight(date)
    h = f['hours']
    pl = (h >= plume[0]) & (h <= plume[1])
    ini = (h >= init[0]) & (h <= init[1])
    d_nm = np.asarray(f['centres_nm'])
    obs_pl = np.nanmean(f['dndlog_stp'][pl], 0)
    obs_in = np.nanmean(f['dndlog_stp'][ini], 0)
    fig, ax = plt.subplots(1, 2, figsize=(15, 5.6), gridspec_kw=dict(width_ratios=[2.2, 1]))
    a0 = ax[0]
    a0.axvspan(*sabre_range_nm, color='0.93', lw=0)
    a0.text(np.sqrt(np.prod(sabre_range_nm)), 0.97, 'bins fitted (80 nm-1 $\\mu$m)', transform=a0.get_xaxis_transform(),
            ha='center', va='top', fontsize=8, color=MUTED)
    a0.plot(d_nm, obs_in, '-', color='0.45', lw=1.4, label='init windows (observed)')
    a0.plot(d_nm, obs_pl, '-o', color=INK, lw=1.6, ms=4, label='plume (observed, 2 windows)')
    ages = sorted(best)
    cols = plt.cm.viridis(np.linspace(0.1, 0.85, len(ages)))
    for a, c in zip(ages, cols):
        a0.plot(d_nm, best[a][1], '--', color=c, lw=1.3, label=f'fit, age {a:g} min (cost {best[a][0]:.3g})')
    a0.set_xscale('log'); a0.set_yscale('log')
    a0.set_xlabel('dry diameter [nm]', color=MUTED); a0.set_ylabel('dN/dlogD$_p$ [cm$^{-3}$, STP]', color=MUTED)
    a0.set_title('(a) size distribution: observed and fitted (model rebinned to the SABRE bins)', loc='left', fontsize=10, color=INK)
    a0.set_xlim(d_nm[0] * 0.9, d_nm[-1] * 1.1)
    a0.legend(frameon=False, fontsize=8, loc='lower left')
    a0.grid(alpha=0.25, lw=0.5); a0.spines[['top', 'right']].set_visible(False)
    ch = np.arange(5)
    a1 = ax[1]
    a1.bar(ch, best[ages[0]][5], 0.8, color='0.85', edgecolor=INK, label='observed (plume)')
    for a, c in zip(ages, cols):
        a1.plot(ch, best[a][4], 'o-', ms=5, lw=1, color=c, label=f'fit, age {a:g} min')
    a1.set_yscale('log'); a1.set_xticks(ch); a1.set_xticklabels(['3 nm', '8', '12', '27', '53'])
    a1.set_ylabel('NMASS channel [cm$^{-3}$, STP]', color=MUTED)
    a1.set_title('(b) NMASS channels (below 80 nm the fit is set by these)', loc='left', fontsize=10, color=INK)
    a1.grid(alpha=0.25, lw=0.5); a1.spines[['top', 'right']].set_visible(False)
    fig.suptitle(f'SABRE {date} plume: observed size distribution against the lowest-cost multi-start fit at each assumed age '
                 f'(organic fraction {org:g})', fontsize=10.5, color=INK)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    return path


def nmass_inversion(c, amp, d_nm, lam, sig_rel=0.14, n_mc=1000, seed=0):
    """Smoothed non-negative inversion of the five NMASS channels c (cm-3, STP) for the
    dN/dlogDp below 80 nm, with the bins above 80 nm held at the AMP product (they are set
    by the UHSAS/CMASS and add the accumulation mode to the channels).

    Unknowns: the 29 AMP bins below 80 nm. Data: the channels minus the above-80 nm part.
    Penalty: lam * ||second difference||^2 on x / xs (xs = c1 / sum of ch1's weights).
    Monte Carlo (paper SM M3 without its Poisson term): every channel is multiplied by
    (1 + 0.1 g0)(1 + 0.1 g_j) with g standard normal, g0 shared (flow bias) and g_j per
    channel (response curve error), then inverted with the nominal kernel.
    Returns (x nominal, x draws (n_mc, nbins), chi2 of nominal, low-bin mask)."""
    from scipy.optimize import nnls
    low = d_nm < 80.0
    nl = int(low.sum())
    K = so.NMASS_KERNEL / so.BINS_PER_DECADE
    b = K[:, ~low] @ amp[~low]
    D = np.zeros((nl - 2, nl))
    for i in range(nl - 2):
        D[i, i], D[i, i + 1], D[i, i + 2] = 1.0, -2.0, 1.0
    xs = c[0] / K[0, low].sum()
    sig = sig_rel * c

    def solve(cc):
        A = np.vstack([(K[:, low] * xs) / sig[:, None], np.sqrt(lam) * D])
        y = np.concatenate([(cc - b) / sig, np.zeros(nl - 2)])
        x, _ = nnls(A, y)
        return x * xs, float(((A[:5] @ x - y[:5]) ** 2).sum())

    x0, chi2 = solve(c)
    rng = np.random.default_rng(seed)
    draws = np.array([solve(c * (1 + 0.1 * rng.standard_normal()) * (1 + 0.1 * rng.standard_normal(5)))[0]
                      for _ in range(n_mc)])
    return x0, draws, chi2, low


def psd_uncertainty(date, path, plume=(25.34, 25.385), lams=(10.0, 100.0, 300.0), lam_nom=100.0):
    f = so.load_flight(date)
    h = f['hours']
    pl = (h >= plume[0]) & (h <= plume[1])
    d = np.asarray(f['centres_nm'])
    amp = np.nanmean(f['dndlog_stp'][pl], 0)
    c = np.nanmean(f['nmass_k_stp'][pl], 0)
    x0, draws, chi2, low = nmass_inversion(c, amp, d, lam_nom)
    dl = d[low]
    lo95, lo68, hi68, hi95 = (np.percentile(draws, q, axis=0) for q in (2.5, 16, 84, 97.5))
    others = [nmass_inversion(c, amp, d, lm, n_mc=1)[0] for lm in lams]
    fig, ax = plt.subplots(1, 2, figsize=(15, 5.6), gridspec_kw=dict(width_ratios=[2.2, 1]))
    a0 = ax[0]
    a0.fill_between(dl, np.maximum(lo95, 1e-3), hi95, color=BLUE, alpha=0.15, lw=0, label='NMASS-only inversion, 95% (channel errors)')
    a0.fill_between(dl, np.maximum(lo68, 1e-3), hi68, color=BLUE, alpha=0.30, lw=0, label='68%')
    a0.plot(dl, np.maximum(x0, 1e-3), '-', color=BLUE, lw=1.6, label=f'nominal ($\\lambda$ = {lam_nom:g}, $\\chi^2$ = {chi2:.1f})')
    for lm, x in zip(lams, others):
        a0.plot(dl, np.maximum(x, 1e-3), ':', lw=1.0, color=ORANGE, label=f'$\\lambda$ = {lm:g}' if lm != lam_nom else None)
    a0.plot(d, amp, '-o', color=INK, lw=1.4, ms=3.5, label='AMP product (PI inversion, NMASS + UHSAS + CMASS)')
    a0.axvspan(80, 1000, color='0.93', lw=0, zorder=0)
    a0.set_xscale('log'); a0.set_yscale('log')
    a0.set_ylim(1e-1, 1e6); a0.set_xlim(d[0] * 0.9, 1500)
    a0.set_xlabel('dry diameter [nm]', color=MUTED); a0.set_ylabel('dN/dlogD$_p$ [cm$^{-3}$, STP]', color=MUTED)
    a0.set_title('(a) plume size distribution below 80 nm from the five NMASS channels alone', loc='left', fontsize=10, color=INK)
    a0.legend(frameon=False, fontsize=8, loc='lower left')
    a0.grid(alpha=0.25, lw=0.5); a0.spines[['top', 'right']].set_visible(False)
    mid = dl < 10.0
    n_mc = draws[:, mid].sum(1) * 0.05
    nn = np.array([n_mc.mean(), *np.percentile(n_mc, [2.5, 97.5])])
    n_amp = amp[d < 10.0].sum() * 0.05
    ax[1].hist(n_mc, bins=30, color=BLUE, alpha=0.6)
    ax[1].axvline(n_amp, color=INK, lw=1.4, label=f'AMP product {n_amp:.3g}')
    ax[1].axvline(x0[mid].sum() * 0.05, color=BLUE, lw=1.4, ls='--', label=f'nominal {x0[mid].sum() * 0.05:.3g}')
    ax[1].set_xlabel('N, 2.8-10 nm [cm$^{-3}$, STP]', color=MUTED); ax[1].set_ylabel('draws', color=MUTED)
    ax[1].set_title(f'(b) N(2.8-10 nm): {nn[0]:.3g} ({nn[1]:.3g}-{nn[2]:.3g})', loc='left', fontsize=10, color=INK)
    ax[1].legend(frameon=False, fontsize=8); ax[1].spines[['top', 'right']].set_visible(False)
    fig.suptitle(f'SABRE {date} plume: 1000 inversions of the five NMASS channels (10% flow bias, 10% response-curve error per channel); '
                 'above 80 nm held at the AMP product', fontsize=10, color=INK)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    return path


if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument('--date', default='20230314')
    a = ap.parse_args()
    print(diagnostics(a.date, os.path.join(FIGDIR, f'plume_diagnostics_{a.date}.png')))
    print(multistart(a.date, os.path.join(FIGDIR, f'plume_multistart_{a.date}.png')))
    print(psd(a.date, os.path.join(FIGDIR, f'plume_psd_{a.date}.png')))
    print(psd_uncertainty(a.date, os.path.join(FIGDIR, f'plume_psd_nmass_uncertainty_{a.date}.png')))
