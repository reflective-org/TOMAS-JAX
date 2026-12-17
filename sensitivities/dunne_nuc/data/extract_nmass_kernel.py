"""Extract the inversion kernels of Lyu et al. (2026) Fig. S19 from the SuppMat PDF.

The figure is vector graphics: 15 polylines (5 NMASS dashed, 5 UHSAS solid, 5 CMASS
dotted) of 59 points each, at the diameters 3.0 * 10**(i/20) nm (the inversion bin
centres of the SABRE AMP files). Axis calibration is read from the frame: the left
edge is 3.0 nm, the ticks 0.01, 0.1 and 1 um are 106.8 pt apart per decade, and the
efficiency axis runs from y = 317.6 (0) to y = 91.6 (1) on PDF page 27.

    uv run --no-project --with pymupdf python sensitivities/dunne_nuc/data/extract_nmass_kernel.py \\
        "references/sabre/Science - 2026 - Lyu - ... SuppMat.pdf"

writes nmass_kernel_s19.npz next to this file: d_nm (59), nmass / uhsas / cmass (5, 59)
counting efficiency per cumulative channel. Re-run it to check the file; the values
were verified against the rendered figure (NMASS 50 % points 7.8, 8.2, 13.1, 26.5 and
50.1 nm).
"""
import os
import sys

import numpy as np

X_DEC, X_PT_PER_DEC = 181.3, 106.8     # x of 0.01 um; points per decade
Y0, Y1 = 317.6, 91.6                    # y of efficiency 0 and 1
FIRST_CURVE, N_CURVES = 70, 15          # drawings 70-84 on page 27 (NMASS, UHSAS, CMASS)


def extract(pdf):
    import fitz                                    # pymupdf
    page = fitz.open(pdf)[26]
    dr = page.get_drawings()
    curves = []
    for i in range(FIRST_CURVE, FIRST_CURVE + N_CURVES):
        pts = []
        for it in dr[i]['items']:
            if it[0] == 'l':
                if not pts:
                    pts.append(it[1])
                pts.append(it[2])
        curves.append(np.array([(0.01 * 10 ** ((p.x - X_DEC) / X_PT_PER_DEC) * 1e3,
                                 (Y0 - p.y) / (Y0 - Y1)) for p in pts]))
    d = curves[0][:, 0]
    for c in curves:
        if c.shape != curves[0].shape or not np.allclose(c[:, 0], d):
            raise ValueError("curves do not share one 59-point diameter axis")
    expect = 3.0 * 10.0 ** (np.arange(len(d)) / 20.0)
    if not np.allclose(d / expect, 1.0, atol=5e-3):
        raise ValueError("curve points are not at the 20-per-decade bin centres")
    eff = np.clip(np.stack([c[:, 1] for c in curves]), 0.0, 1.0)
    return dict(d_nm=expect, nmass=eff[:5], uhsas=eff[5:10], cmass=eff[10:])


if __name__ == '__main__':
    out = extract(sys.argv[1])
    path = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'nmass_kernel_s19.npz')
    np.savez(path, **out)
    print(path, {k: v.shape for k, v in out.items()})
