"""Ambient ion-pair production rate q [cm^-3 s^-1] from the CRAC:CRII tables.

Why: `fion` in tomas_jax.physics.nucleation is the ion-pair production rate per
cm^3 of AMBIENT air (ionc = sqrt(fion/alpha_ion), alpha_ion from local T and
ambient Mair).  Cosmic-ray ionization tables are per GRAM of air, so q needs the
ambient air mass density; no "standard conditions" (273/288/298 K) enter.

Tables: Usoskin & Kovaltsov 2006 / Usoskin, Kovaltsov & Mironova 2010 (the
tables Dunne et al. 2016 use, their ref. 101), ion pairs g^-1 s^-1,
https://cosmicrays.oulu.fi/CRII/CRII_tables.zip.  Their layout: file
S_XXXXXX.RES = depth XXXXXX/100 g/cm2, first line = modulation potential phi
[MV], rows = geomagnetic cutoff rigidity Pc [GV].  Depth: 1033 g/cm2 at
101325 Pa (as in those papers); interpolation linear in Pc and phi, log in depth.
These are the 2006/2010 tables, not the CRAC:CRII_v3 (2024) update.

Check against Dunne et al. 2016 SM Fig. S12 (2008 solar minimum, 0-14 km, values
read from the colour bar): the ambient-density result lies inside the figure's
ranges (tropics 8-14 km ~10, high latitudes 20-50), which is the evidence that
Dunne's q is also per ambient cm^3 (the paper never states its basis).

Run (writes sensitivities/dunne_nuc/crii_q.json, committed so the study
does not need the tables):
    python -m sensitivities.dunne_nuc.crii_ion_production --tables DIR
phi: 271 MV = 2009 minimum, 346 = 2008 minimum (Dunne's reference year),
862 = 2001 (cycle-23 maximum), 1233 = 1990 (cycle-22 maximum); annual means of
Phi_mon_tab.txt in the zip.
"""
import argparse
import json
import math
import os

import numpy as np

R_GAS, M_AIR = 8.314462618, 28.964e-3      # J/mol/K, kg/mol
PHIS = {"min2009": 271.0, "min2008": 346.0, "max2001": 862.0, "max1990": 1233.0}
PCS = {"polar": 0.1, "mid": 3.0, "subtrop": 8.0, "tropics": 15.0}   # GV
DATA = os.path.join(os.path.dirname(__file__), "crii_q.json")


def depth_gcm2(pres):
    return pres / 101325.0 * 1033.0


def air_mass_density(temp, pres):
    """Ambient air mass density [g/cm3]."""
    return pres * M_AIR / (R_GAS * temp) * 1e-3


def isa(z_km):
    z = z_km * 1e3
    if z <= 11000:
        t = 288.15 - 0.0065 * z
        return t, 101325 * (t / 288.15) ** 5.255877
    if z <= 20000:
        t = 216.65
        return t, 22632.06 * math.exp(-9.80665 * (z - 11000) / (287.053 * t))
    t = 216.65 + 0.001 * (z - 20000)
    return t, 5474.889 * (t / 216.65) ** (-34.1632)


class Tables:
    def __init__(self, directory):
        self.d = directory
        self.grid = np.array(sorted(int(f[2:8]) / 100.0 for f in os.listdir(directory)
                                    if f.startswith("S_")))

    def _load(self, h):
        f = os.path.join(self.d, f"S_{int(round(h * 100)):06d}.RES")
        rows = [l.split() for l in open(f, errors="ignore") if l.strip()]
        phi = np.array(rows[0][1:], float)
        pc = np.array([r[0] for r in rows[1:]], float)
        return pc, phi, np.array([[float(x) for x in r[1:]] for r in rows[1:]])

    def per_gram(self, h, pc_gv, phi_mv):
        """Ion pairs g^-1 s^-1 at depth h [g/cm2]."""
        i = int(np.searchsorted(self.grid, h)) - 1
        out = []
        for hh in (self.grid[i], self.grid[i + 1]):
            pc, phi, tab = self._load(hh)
            col = [np.interp(phi_mv, phi, r) for r in tab]
            out.append(np.interp(pc_gv, pc, col))
        w = (math.log(h) - math.log(self.grid[i])) / (
            math.log(self.grid[i + 1]) - math.log(self.grid[i]))
        return math.exp((1 - w) * math.log(out[0]) + w * math.log(out[1]))

    def q_ambient(self, temp, pres, pc_gv, phi_mv):
        return self.per_gram(depth_gcm2(pres), pc_gv, phi_mv) * air_mass_density(temp, pres)


def build(tables_dir):
    from sensitivities.dunne_nuc.common import TROPICAL_AFGL
    tb = Tables(tables_dir)
    levels = dict(TROPICAL_AFGL)
    levels[30.0] = isa(30.0)             # not in TROPICAL_AFGL; ISA
    out = {"units": "cm-3 s-1, ambient air", "phi_mv": PHIS, "pc_gv": PCS, "levels": {}}
    for z, (t, p) in sorted(levels.items()):
        out["levels"][f"{z:g}"] = {
            "temp": t, "pres": p,
            "q": {f"{pn}/{fn}": tb.q_ambient(t, p, pc, phi)
                  for pn, pc in PCS.items() for fn, phi in PHIS.items()},
        }
    return out


def load():
    with open(DATA) as f:
        return json.load(f)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--tables", required=True, help="directory with S_XXXXXX.RES")
    a = ap.parse_args()
    res = build(a.tables)
    with open(DATA, "w") as f:
        json.dump(res, f, indent=1)
    for z, v in res["levels"].items():
        qs = v["q"]
        print(f"{z:>4} km  q {min(qs.values()):7.2f} .. {max(qs.values()):7.2f}")
