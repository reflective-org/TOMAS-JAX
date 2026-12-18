"""Figure for docs/adaptive_vs_gpu_fast_6h.md: wall time and PSD error vs SO2 for
heun_adaptive, euler_adaptive (adaptive-coag) and gpu-fast `run_fast`, single cell (top row)
and batch of 64 (bottom row). Reads the first results table of the doc, so the figure carries
the doc's numbers.

    python -m benchmarks.python.plot_adaptive_vs_gpu_fast_6h

Each curve is the median over the four scalings (nucleation x1/x100, kernel x1/x2), band min-max.
Writes benchmarks/results/adaptive_vs_gpu_fast_6h/adaptive_vs_gpu_fast_6h.png.
"""
import os

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

DOC = os.path.join('docs', 'adaptive_vs_gpu_fast_6h.md')
OUT = os.path.join('benchmarks', 'results', 'adaptive_vs_gpu_fast_6h')
SOLVERS = {'heun_adaptive': ('heun_adaptive', '#009E73', 'o', '-'),
           'euler_adaptive': ('euler_adaptive', '#D55E00', 'D', (0, (5, 2))),
           'fast': ('gpu-fast run_fast', '#CC79A7', '^', '-')}
COLS = [('wall', 'wall time to 6 h [s]'),
        ('l1', 'normalised-PSD L1 error vs reference (0-2)'),
        ('dn', '|N_tot relative error| vs reference')]


def read_table():
    if not os.path.exists(DOC):
        raise FileNotFoundError(f"Missing {DOC}")
    rows = []
    for line in open(DOC):
        p = [c.strip() for c in line.strip().strip('|').split('|')]
        if len(p) == 12 and p[4] in SOLVERS and p[3] in ('single', 'batch'):
            rows.append(dict(so2=float(p[0]), nuc=float(p[1]), ker=float(p[2]), mode=p[3],
                             solver=p[4], wall=float(p[6]), l1=float(p[8]), dn=abs(float(p[10]))))
    if len(rows) != 72:      # 3 SO2 x 4 scalings x 2 modes x 3 solvers
        raise ValueError(f"Expected 72 table rows (euler_fixed is not in the doc), got {len(rows)}")
    return rows


def main():
    rows = read_table()
    so2s = sorted({r['so2'] for r in rows})
    fig, axs = plt.subplots(2, 3, figsize=(13, 7), constrained_layout=True, sharex=True)
    for i, mode in enumerate(('single', 'batch')):
        for j, (key, ylabel) in enumerate(COLS):
            ax = axs[i, j]
            for sv, (_, col, mk, ls) in SOLVERS.items():
                med, lo, hi = [], [], []
                for s in so2s:
                    v = np.array([r[key] for r in rows
                                  if r['mode'] == mode and r['solver'] == sv and r['so2'] == s])
                    if len(v) != 4:
                        raise ValueError(f"{mode} {sv} SO2={s}: {len(v)} scalings, expected 4")
                    v = np.maximum(v, 1e-4)         # floor: log axis only
                    med.append(np.median(v)); lo.append(v.min()); hi.append(v.max())
                ax.plot(so2s, med, color=col, marker=mk, ls=ls, lw=2, ms=7, mec='white', mew=1.2)
                ax.fill_between(so2s, lo, hi, color=col, alpha=0.15, lw=0)
            ax.set_xscale('log'); ax.set_yscale('log')
            ax.grid(alpha=0.25, lw=0.6)
            for sp in ('top', 'right'):
                ax.spines[sp].set_visible(False)
            ax.set_ylabel(ylabel, fontsize=9)
            if i == 1:
                ax.set_xlabel('SO$_2$ [ppbv]')
            if key != 'wall':
                ax.set_ylim(1e-3 if key == 'l1' else 1e-4, 3 if key == 'l1' else 3)
        axs[i, 0].set_title('single cell' if mode == 'single' else 'batch of 64 cells',
                            loc='left', fontsize=10, fontweight='bold')
    axs[0, 0].legend(handles=[Line2D([], [], color=c, marker=m, ls=l, lw=2.5, ms=7, mec='white',
                                      label=n) for n, c, m, l in SOLVERS.values()],
                     frameon=False, fontsize=8, loc='upper left', title='Solver (colour)',
                     title_fontsize=8, alignment='left')
    fig.suptitle('Tropical 20 km cell, 6 h, dt 360 s, 40 bins, CPU: median (band: min-max) over '
                 'nucleation x1/x100 and kernel x1/x2', fontsize=10)
    os.makedirs(OUT, exist_ok=True)
    out = os.path.join(OUT, 'adaptive_vs_gpu_fast_6h.png')
    fig.savefig(out, dpi=200)
    print(f"wrote {out}")


if __name__ == '__main__':
    main()
