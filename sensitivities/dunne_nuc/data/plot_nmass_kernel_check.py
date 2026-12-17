"""Figure: the extracted Fig. S19 kernels (data/nmass_kernel_s19.npz) against the printed figure.

(a) The SuppMat page rendered from the PDF, with the extracted points drawn on it
    (axes calibrated from the frame, as in extract_nmass_kernel.py).
(b) The same curves replotted from the npz file on equivalent axes.
(c) The 3-30 nm part, where the NMASS channels differ most from sharp cutoffs
    (dashes: the sharp cutoffs sabre_bins.nmass_cumulative assumes).

    uv run --no-project --with pymupdf --with matplotlib --with numpy python \\
        sensitivities/dunne_nuc/data/plot_nmass_kernel_check.py "<SuppMat pdf>" out.png
"""
import os
import sys

import numpy as np
import fitz
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

from extract_nmass_kernel import X_DEC, X_PT_PER_DEC, Y0, Y1

DPI = 300
here = os.path.dirname(os.path.abspath(__file__))
k = np.load(os.path.join(here, 'nmass_kernel_s19.npz'))
d = k['d_nm']
groups = [('NMASS', k['nmass'], 'k', '--'), ('UHSAS', k['uhsas'], '#999900', '-'),
          ('CMASS', k['cmass'], '#4060ff', ':')]

page = fitz.open(sys.argv[1])[26]
pix = page.get_pixmap(dpi=DPI)
img = np.frombuffer(pix.samples, np.uint8).reshape(pix.height, pix.width, pix.n)
s = DPI / 72.0
x_of = lambda nm: (X_DEC + X_PT_PER_DEC * np.log10(nm / 1e1)) * s            # nm -> pixel
y_of = lambda e: (Y0 - e * (Y0 - Y1)) * s
x0, x1 = int(100 * s), int(445 * s)
y0, y1 = int(80 * s), int(340 * s)

# numeric check against the raster: does printed ink lie within +-3 px of every extracted point?
ink = img[..., :3].min(axis=2) < 200
hit = n = 0
for name, eff, col, ls in groups:
    for i in range(5):
        for px, py in zip(x_of(d), y_of(eff[i])):
            ix, iy = int(round(px)), int(round(py))
            n += 1
            hit += bool(ink[iy - 3:iy + 4, ix - 3:ix + 4].any())
print(f'{hit}/{n} extracted points have printed ink within 3 px ({100 * hit / n:.1f} %)')

fig, ax = plt.subplots(1, 3, figsize=(18, 5.6), gridspec_kw=dict(width_ratios=[1.25, 1, 1]))
ax[0].imshow(img[y0:y1, x0:x1], extent=(x0, x1, y1, y0))
for name, eff, col, ls in groups:
    for i in range(5):
        ax[0].plot(x_of(d), y_of(eff[i]), 'o', ms=3.6, mfc='none', mec='red', mew=0.7)
ax[0].set_xlim(x0, x1); ax[0].set_ylim(y1, y0); ax[0].axis('off')
ax[0].set_title(f'(a) Fig. S19 as printed (page 27), extracted points in red\n'
                f'{hit}/{n} points have printed ink within 3 px')

for a in ax[1:]:
    for name, eff, col, ls in groups:
        for i in range(5):
            a.plot(d, eff[i], ls=ls, color=col if a is ax[1] else '0.8', lw=1.2,
                   label=name if (i == 0 and a is ax[1]) else None)
    a.set_xscale('log'); a.set_ylim(-0.02, 1.03); a.grid(alpha=0.3, which='both')
    a.set_xlabel('Diameter [nm]'); a.set_ylabel('Detection efficiency')
ax[1].set_xlim(3, 2600); ax[1].legend(loc='center right')
ax[1].set_title('(b) replotted from nmass_kernel_s19.npz')
ax[2].set_xlim(2.8, 80); ax[2].set_ylim(-0.02, 1.03)
for i, c in enumerate([3.0, 8.0, 12.0, 27.0, 53.0]):
    col = f'C{i}'
    ax[2].plot(d, k['nmass'][i], color=col, lw=1.6, label=f'NMASS ch{i + 1} (nominal {c:g} nm)')
    ax[2].plot([2.8, c, c, 80], [0, 0, 1, 1], color=col, ls=':', lw=1.0)
    j = int(np.argmax(k['nmass'][i] >= 0.5))
    ax[2].plot(d[j], k['nmass'][i][j], 'o', color=col, ms=5)
ax[2].legend(fontsize=8, loc='lower right')
ax[2].set_title('(c) NMASS channels vs sharp cutoffs (dotted)\ncircle: first bin with efficiency >= 50 %')
fig.suptitle('Lyu et al. (2026) SuppMat Fig. S19: extracted inversion kernels (59 points per curve at 3.0*10^(i/20) nm)', y=1.0)
fig.tight_layout()
out = sys.argv[2]
os.makedirs(os.path.dirname(os.path.abspath(out)), exist_ok=True)
fig.savefig(out, dpi=130)
print(out)
