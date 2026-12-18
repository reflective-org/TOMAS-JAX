"""Figure for the GPU timing tables in docs/gpu_deployment.md (heun_adaptive + adaptive gas
sub-steps, vmapped chunks of 4096 cells, one H200, 6 h, dt 360 s, 40 bins).

    python -m benchmarks.python.plot_gpu_timing

Left: throughput (cells/s) against uniform SO2 (heun_cesm_gpu_batch.py). Middle and right (log time axis): time
per chunk ordering (heun_sort_gpu.py): uniform SO2 in levels 43-45 at 100 and 1 ppbv, and the
advected 10-100 ppbv patch. Labels give the speed-up against sorting by T. Reads the doc tables,
so the figure carries the doc's numbers. Writes benchmarks/results/gpu_timing/gpu_timing.png.
"""
import os

import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

DOC = os.path.join('docs', 'gpu_deployment.md')
OUT = os.path.join('benchmarks', 'results', 'gpu_timing')


def table(lines, header_start):
    """Rows (list of cell strings) of the markdown table whose header begins with header_start."""
    for i, ln in enumerate(lines):
        if ln.startswith(header_start):
            rows = []
            for ln2 in lines[i + 2:]:
                if not ln2.startswith('|'):
                    break
                rows.append([c.strip() for c in ln2.strip().strip('|').split('|')])
            if not rows:
                raise ValueError(f"Empty table after {header_start!r} in {DOC}")
            return rows
    raise ValueError(f"No table starting {header_start!r} in {DOC}")


def num(s):
    return float(s.replace(',', '').replace('x', ''))


def main():
    if not os.path.exists(DOC):
        raise FileNotFoundError(f"Missing {DOC}")
    lines = open(DOC).read().splitlines()
    thr = [(num(r[0]), num(r[1])) for r in table(lines, '| SO2 (ppbv) | cells/s')]
    uni = table(lines, '| ordering | 100 ppbv: s')
    adv = table(lines, '| ordering | time (s)')
    if len(thr) != 6 or len(uni) != 8 or len(adv) != 7:
        raise ValueError(f"Unexpected table sizes: {len(thr)}, {len(uni)}, {len(adv)}")

    fig, (a0, a1, a2) = plt.subplots(1, 3, figsize=(15, 5), constrained_layout=True,
                                     gridspec_kw={'width_ratios': [0.8, 1.25, 1]})
    so2, cps = zip(*thr)
    a0.plot(so2, cps, color='#0072B2', marker='o', lw=2, ms=7, mec='white', mew=1.2)
    for x, y in thr:
        a0.annotate(f'{y:,.0f}', (x, y), textcoords='offset points', xytext=(7, 6), fontsize=8)
    a0.set_xscale('log'); a0.set_yscale('log')
    a0.set_xlabel('uniform SO$_2$ [ppbv]'); a0.set_ylabel('throughput [cells/s]')
    a0.set_title('Throughput, 165,888 cells, T-sorted', fontsize=10, loc='left')

    def bars(ax, labels, series, title):
        y = np.arange(len(labels))[::-1]
        h = 0.8 / len(series)
        for k, (name, col, vals, ratios) in enumerate(series):
            ypos = y + 0.4 - h * (k + 0.5)
            ax.barh(ypos, vals, height=h * 0.92, color=col, label=name)
            for yy, v, r in zip(ypos, vals, ratios):
                ax.text(v * 1.05, yy, f'{r:g}x', va='center', fontsize=7)
        ax.set_yticks(y); ax.set_yticklabels(labels, fontsize=8)
        ax.set_xlabel('time to 6 h [s] (label: speed-up vs T)')
        ax.set_title(title, fontsize=10, loc='left')
        ax.set_xscale('log')
        ax.set_xlim(10, 1e4)      # bars start at the axis edge on a log scale

    labs = [r[0] for r in uni]
    bars(a1, labs, [('100 ppbv', '#0072B2', [num(r[1]) for r in uni], [num(r[2]) for r in uni]),
                    ('1 ppbv', '#E69F00', [num(r[4]) for r in uni], [num(r[5]) for r in uni])],
         'Chunk ordering: uniform SO$_2$ in levels 43-45 (1.33M cells)')
    a1.legend(frameon=False, fontsize=8, loc='lower right', title='SO$_2$ in levels 43-45',
              title_fontsize=8)
    bars(a2, [r[0] for r in adv],
         [('advected patch', '#009E73', [num(r[1]) for r in adv], [num(r[2]) for r in adv])],
         'Chunk ordering: advected 10-100 ppbv patch')
    for ax in (a0, a1, a2):
        ax.grid(alpha=0.25, lw=0.6)
        for sp in ('top', 'right'):
            ax.spines[sp].set_visible(False)
    fig.suptitle('GPU (one H200, shared node): heun_adaptive + adaptive gas sub-steps, '
                 'vmapped chunks of 4096, 6 h, dt 360 s, 40 bins', fontsize=10)
    os.makedirs(OUT, exist_ok=True)
    out = os.path.join(OUT, 'gpu_timing.png')
    fig.savefig(out, dpi=200)
    print(f"wrote {out}")


if __name__ == '__main__':
    main()
