"""Box-model nucleation rate at a 20 km reference state for different ion-pair rates q.

Reference state: 210 K, 55 hPa, RH 3 %, SO2 = 20 pptv (held constant), NH3 = 0.  H2SO4
is not assumed: it comes from SO2 + OH in the AAAR driver's MCM chemistry with TUV-x
photolysis, and is removed by condensation and nucleation.  J is the Dunne 2016 rate
(Table S1, no J_ion <= q cap) that the aerosol step records; only `fion` (q) changes.

Two stages, because nothing in the gas chemistry depends on q (SO2, O3 held; no
heterogeneous chemistry; H2SO4 is a pure product):
1. `chemistry`: one `driver.run` with the observer, recording the H2SO4 formed in every
   coupling interval (counter SA) and OH.  Cached in results/ion_box/chem.npz.
2. `replay`: the aerosol step alone (`aerosol_outer_step`, the call the driver makes,
   same seed, water, nucleation inputs, 60 s intervals and micro-step caps) driven by that
   production for each q.  `--check` compares a replay with the full driver
   (chemistry + aerosol) over the first hours.

Departures from the library, in this script only:
* the driver reads TUV-x J at the SURFACE (0 km); `_tuvx_sza_table` is replaced by the
  same table at Z_KM (20 km) of the TUV-x profile (its own O3 / T / aerosol profile, not
  tuned to the reference state);
* stratospheric seed (about 10 cm-3); O3 / CH4 / CO held at assumed values (the mechanism
  has no stratospheric source for them).  Both are inputs: SEED, GASES.

Run (needs TUVX_JAX_ROOT and PYTHONPATH=<tuvx-jax checkout>):
    python -m sensitivities.dunne_nuc.ion_box --chemistry --days 3
    python -m sensitivities.dunne_nuc.ion_box --replay
    python -m sensitivities.dunne_nuc.ion_box --check
"""
import argparse
import os
import time
from datetime import datetime, timezone

import jax.numpy as jnp
import numpy as np

from tomas_jax.box import driver
from tomas_jax.box.aerosol_step import AerosolForcing, AerosolState, SOAParams, aerosol_outer_step
from tomas_jax.box.config import AerosolStepConfig
from tomas_jax.box.coupling import cm3_to_kg_cell, kg_cell_to_cm3, mass_grid
from tomas_jax.box.scenario import (Environment, Nucleation, Numerics, Photolysis, Processes,
                                    Scenario, Seed, SeedMode)
from tomas_jax.core.config import MW_H2SO4, SRTSO4
from tomas_jax.gaschem import photolysis as phot
from tomas_jax.gaschem.config import DHVAP_A_KJ
from tomas_jax.physics.water_equilibrium import equilibrate_water

RESULTS = os.path.join(os.path.dirname(__file__), "results", "ion_box")
CHEM = os.path.join(RESULTS, "chem.npz")
T_K, P_PA, RH, Z_KM = 210.0, 5500.0, 0.03, 20.0
GASES = {"SO2": 0.020, "O3": 5000.0, "CH4": 1700.0, "CO": 40.0}      # ppb
HELD = ("SO2", "O3", "CH4", "CO")
SEED = Seed(modes=(SeedMode(10.0, 120.0, 1.4),), organic_mass_fraction=0.0)
QS = (0.0, 3.0, 10.0, 30.0, 45.0, 100.0, 3000.0)
DT = 60.0                                   # coupling interval (the nucleation cap)
START = datetime(2026, 3, 20, 6, 0, tzinfo=timezone.utc)   # equinox, sunrise at lon 0


def _table_at_height(z_km):
    def table():
        from tuvx_photolysis import PhotolysisCalculator
        root = phot.tuvx_root()
        calc = PhotolysisCalculator.from_tuvx_json(root / phot.TUVX_CONFIG, data_root=root)
        needed = set(phot.TUVX_DIRECT.values()) | {k for k, _ in phot.TUVX_SPLIT.values()}
        grid = np.asarray(phot.TUVX_SZA_GRID_DEG, dtype=float)
        out = {k: np.zeros(grid.size) for k in needed}
        for i, sza in enumerate(grid):
            if sza >= 90.0:
                continue
            prof = calc.rate_constants_profile(float(sza), 1.0)
            for k in needed:
                out[k][i] = float(np.interp(z_km, calc.height_edges_km, prof[k]))
        return grid, out
    return table


def scenario(hours, q=30.0, chemistry_only=False):
    return Scenario(
        name="ref20km", duration_h=hours, start_utc=START,
        environment=Environment(T_K, P_PA, RH), seed=SEED,
        photolysis=Photolysis(mode="tuvx", latitude_deg=0.0, longitude_deg=0.0),
        gases_ppb=GASES, hold_constant=HELD,
        processes=Processes(chemistry=True, nucleation=not chemistry_only, coagulation=not chemistry_only,
                            soa_partitioning=False, h2so4_condensation=True),
        nucleation=Nucleation(ion_pairs_cm3_s=q, nh3_ppb=0.0, organic=False),
        numerics=Numerics(coupling_dt_s=DT, output_dt_s=600.0))


def chemistry(days):
    """Gas chemistry once: H2SO4 formed per interval [molec/cm3], OH and J(O1D) at outputs."""
    sa, tt = [], []

    def obs(t_s, snap):
        if t_s > 0:
            sa.append(snap["counters"]["SA"])
            tt.append(t_s)
    t0 = time.perf_counter()
    r = driver.run(scenario(24.0 * days, chemistry_only=True), observer=obs)
    print(f"chemistry: {len(sa)} intervals, {time.perf_counter() - t0:.0f} s", flush=True)
    os.makedirs(RESULTS, exist_ok=True)
    np.savez(CHEM, t_s=np.array(tt), sa_cm3=np.array(sa), out_t_h=np.array(r.time_h),
             oh=np.array(r.radicals_cm3["OH"]), h2o_check=np.array(r.h2so4_cm3),
             sza=np.array(r.photolysis.get("sza_deg", [])))


def replay(q, sa_cm3, hours=None):
    """Aerosol step alone with H2SO4 production sa_cm3[i] per interval; returns per-interval arrays."""
    cfg = AerosolStepConfig()
    boxvol = cfg.boxvol_cm3
    ts = driver.time_steps(scenario(1.0), cfg, True)
    assert ts.coupling_dt_s == DT, ts
    s = scenario(1.0, q)
    xk = mass_grid(s.numerics.nbins)
    nk, mk = driver._seed(s.seed, xk, boxvol)
    mk = np.asarray(equilibrate_water(jnp.asarray(mk), RH, T_K, cfg.water_scheme))
    state = AerosolState(jnp.asarray(nk), jnp.asarray(mk), jnp.zeros(driver.N_GAS_SPECIES),
                         jnp.asarray(xk), jnp.float64(T_K), jnp.float64(P_PA), jnp.float64(RH),
                         jnp.float64(boxvol))
    soa = SOAParams(jnp.asarray([1.0]), jnp.asarray([DHVAP_A_KJ]), jnp.asarray([200.0]),
                    jnp.float64(driver.ACCOMMODATION_ORGANIC))
    procs = driver._processes(s, False)
    M = P_PA / (1.380649e-23 * T_K) * 1e-6
    nh3 = 0.0
    n = len(sa_cm3) if hours is None else int(hours * 3600 / DT)
    zeros = jnp.zeros(nk.size)
    J, H, CS, N = (np.zeros(n) for _ in range(4))
    for i in range(n):
        rate = cm3_to_kg_cell(sa_cm3[i], MW_H2SO4, boxvol) / DT
        forcing = AerosolForcing(jnp.float64(rate), jnp.zeros(1), jnp.float64(0.0), zeros,
                                 nh3_conc=jnp.float64(nh3), fion=jnp.float64(q),
                                 org_conc=jnp.float64(0.0))
        state, diag = aerosol_outer_step(state, forcing, soa, DT, micro_dt=ts.micro_dt_s,
                                         processes=procs, cfg=cfg)
        J[i], CS[i], N[i] = float(diag.j_nuc), float(diag.cs_h2so4), float(np.asarray(state.Nk).sum() / boxvol)
        H[i] = float(kg_cell_to_cm3(np.asarray(state.Gc)[SRTSO4], MW_H2SO4, boxvol))
    return {"J": J, "h2so4": H, "cs": CS, "N": N}


def run_replays(qs):
    c = np.load(CHEM)
    out = {"q": np.array(qs), "t_s": c["t_s"], "sa_cm3": c["sa_cm3"]}
    for q in qs:
        t0 = time.perf_counter()
        r = replay(q, c["sa_cm3"])
        for k, v in r.items():
            out[f"{q:g}/{k}"] = v
        print(f"q={q:g}: {time.perf_counter() - t0:.0f} s", flush=True)
    np.savez(os.path.join(RESULTS, "replay.npz"), **out)


def check(hours):
    """Full driver (chemistry + aerosol) vs replay at q = 30, first `hours`."""
    r = driver.run(scenario(hours, 30.0))
    c = np.load(CHEM)
    rp = replay(30.0, c["sa_cm3"], hours)
    step = int(600 / DT)
    J_full = np.array(r.diagnostics["nucleation_rate_cm3_s"])[1:]
    H_full = np.array(r.h2so4_cm3)[1:]
    for j, (jf, hf) in enumerate(zip(J_full, H_full)):
        i = (j + 1) * step - 1
        print(f"t={(j + 1) / 6:5.2f} h  H2SO4 full {hf:.4e} replay {rp['h2so4'][i]:.4e}  "
              f"J full {jf:.4e} replay {rp['J'][i]:.4e}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--chemistry", action="store_true")
    ap.add_argument("--days", type=float, default=3.0)
    ap.add_argument("--replay", action="store_true")
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--check-hours", type=float, default=2.0)
    ap.add_argument("--q", type=float, nargs="+", default=list(QS))
    a = ap.parse_args()
    phot._tuvx_sza_table = _table_at_height(Z_KM)
    if a.chemistry:
        chemistry(a.days)
    if a.check:
        check(a.check_hours)
    if a.replay:
        run_replays(a.q)


if __name__ == "__main__":
    main()
