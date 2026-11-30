"""Figures for the inverse-model twin experiments (results/inverse_j/*.npz).

    python -m sensitivities.dunne_nuc.plot_inverse_j

Writes inverse_j_recovery.png, inverse_j_identifiability.png,
inverse_j_oh_bias.png and inverse_j_high_j.png next to the NPZ files. Raises
if an NPZ is missing (run `inverse_j --suite` first).
"""
import os

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from .inverse_j import OUTDIR

C_TRUE, C_FIT, C_ALT = 'k', 'tab:blue', 'tab:orange'


def load(name):
    f = os.path.join(OUTDIR, f'{name}.npz')
    if not os.path.exists(f):
        raise FileNotFoundError(f"Missing NPZ: {f}. Run `python -m sensitivities.dunne_nuc.inverse_j --suite` first.")
    return dict(np.load(f))


def band(ax, x, d, key, sd_key, color, label):
    """Fitted parameter with a +-2 sigma band (sigma of ln)."""
    v, sd = d[key], d[sd_key]
    ax.plot(x, v, color=color, marker='o', ms=3, lw=1.2, label=label)
    ax.fill_between(x, v * np.exp(-2 * sd), v * np.exp(2 * sd), color=color, alpha=0.2, lw=0)


def hours(d):
    return np.arange(len(d['J'])) + 0.5


def fig_recovery():
    cases = [('recov_so2_1', 1), ('twin_so2_10', 10), ('recov_so2_100', 100), ('recov_so2_1000', 1000)]
    fig, axes = plt.subplots(2, 4, figsize=(16, 6.5), sharex='col')
    for c, (name, so2) in enumerate(cases):
        d = load(name)
        x = hours(d)
        for r, (key, tkey, sdk, lab) in enumerate([('J', 'J_true', 'sd_lnJ', 'J [cm$^{-3}$ s$^{-1}$]'),
                                                   ('P', 'P_true', 'sd_lnP', 'P [molec cm$^{-3}$ s$^{-1}$]')]):
            ax = axes[r, c]
            ax.step(x, d[tkey], where='mid', color=C_TRUE, lw=1.5, label='truth')
            band(ax, x, d, key, sdk, C_FIT, 'fit $\\pm2\\sigma$')
            ax.set_yscale('log')
            if c == 0:
                ax.set_ylabel(lab)
            if r == 0:
                ax.set_title(f'{so2:g} ppbv SO$_2$ ({int(len(x))} h); median |ln J err| '
                             f'{float(d["median_abs_lnJ_err"]):.2f}', fontsize=9)
            if r == 1:
                ax.set_xlabel('hour')
    axes[0, 0].legend(fontsize=8)
    fig.suptitle('Twin recovery of hourly J and P (both observation sets, start 10x too high)')
    fig.tight_layout()
    return fig


def fig_identifiability():
    sets = [('ident_nmass', 'NMASS only', C_ALT), ('ident_sabre', 'SABRE only', 'tab:green'),
            ('ident_both', 'both', C_FIT)]
    fig, axes = plt.subplots(1, 4, figsize=(17, 4))
    for name, lab, col in sets:
        d = load(name)
        x, a = hours(d), d['active']
        axes[0].plot(x, np.abs(np.log(d['J'] / d['J_true'])), color=col, label=lab)
        axes[1].plot(x, np.abs(np.log(d['P'] / d['P_true'])), color=col, label=lab)
        axes[2].plot(x, d['sd_lnJ'], color=col, label=lab)
        axes[3].plot(x[a], d['corr_JP'][a], color=col, label=f"{lab} (median {np.median(d['corr_JP'][a]):+.2f})")
    for ax, t in zip(axes, ['|ln(J fit / J true)|', '|ln(P fit / P true)|', '$\\sigma$(ln J) from the posterior',
                            'corr(ln J, ln P)']):
        ax.set_title(t, fontsize=10)
        ax.set_xlabel('hour')
    axes[3].axhline(0, color='k', lw=0.5)
    axes[3].set_ylim(-1, 1)
    axes[3].legend(fontsize=8)
    axes[0].legend(fontsize=8)
    fig.suptitle('Which observations separate J from P (100 ppbv SO$_2$, 24 h)')
    fig.tight_layout()
    return fig


def fig_oh_bias():
    fig, axes = plt.subplots(2, 2, figsize=(11, 7), sharex=True)
    for c, (m, lab) in enumerate([('oh3', 'truth OH x3'), ('oh0.33', 'truth OH x1/3')]):
        j, o = load(f'{m}_fit'), load(f'{m}_oh')
        x = hours(j)
        for r, (key, tkey, sdk, yl) in enumerate([('J', 'J_true', 'sd_lnJ', 'J [cm$^{-3}$ s$^{-1}$]'),
                                                  ('P', 'P_true', 'sd_lnP', 'P [molec cm$^{-3}$ s$^{-1}$]')]):
            ax = axes[r, c]
            ax.step(x, j[tkey], where='mid', color=C_TRUE, lw=1.5, label='truth')
            band(ax, x, j, key, sdk, C_FIT, f"joint fit (median |ln J err| {float(j['median_abs_lnJ_err']):.2f})"
                 if r == 0 else 'joint fit')
            ax.plot(x, o[key], color=C_ALT, marker='s', ms=3, lw=1.2,
                    label=(f"J only, P from default OH ({float(o['median_abs_lnJ_err']):.2f})"
                           if r == 0 else 'P from default OH'))
            ax.set_yscale('log')
            ax.set_ylabel(yl)
            if r == 0:
                ax.set_title(lab)
            if r == 1:
                ax.set_xlabel('hour')
            ax.legend(fontsize=8)
    fig.suptitle('Fitting P removes the bias from a wrong OH (100 ppbv SO$_2$, 24 h)')
    fig.tight_layout()
    return fig


def fig_high_j():
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), sharey=True)
    for ax, (name, title) in zip(axes, [('highJ_fit', 'joint fit'), ('highJ_oh', 'J only, P from default OH')]):
        d = load(name)
        x = hours(d)
        ax.step(x, d['J_true'], where='mid', color=C_TRUE, lw=1.5, label='prescribed J (truth)')
        ax.plot(x, d['P_true'] / 28.0, color='tab:red', ls='--', label='P$_{true}$/28 (ceiling the truth is clamped at)')
        ax.plot(x, d['J'], color=C_FIT, marker='o', ms=3, label='fit J')
        ax.plot(x, d['P'] / 28.0, color=C_ALT, marker='s', ms=3, label='fit P/28')
        ax.set_yscale('log')
        ax.set_xlabel('hour')
        ax.set_title(f'{title} (1000 ppbv, 6 h)', fontsize=10)
    axes[0].set_ylabel('cm$^{-3}$ s$^{-1}$')
    axes[0].legend(fontsize=7)
    fig.suptitle('J above the H$_2$SO$_4$ ceiling is not identified: P is recovered, J only bounded below by P/28')
    fig.tight_layout()
    return fig


def main():
    for name, fn in [('recovery', fig_recovery), ('identifiability', fig_identifiability),
                     ('oh_bias', fig_oh_bias), ('high_j', fig_high_j)]:
        fig = fn()
        out = os.path.join(OUTDIR, f'inverse_j_{name}.png')
        fig.savefig(out, dpi=140)
        plt.close(fig)
        print(f'wrote {out}')


if __name__ == '__main__':
    main()
