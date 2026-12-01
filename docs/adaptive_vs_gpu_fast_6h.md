# Adaptive-coag vs gpu-fast, 6 h tropical comparison (CPU)

Status: COMPLETE. All 96 runs finished (3 SO2 levels x 4 scalings x 2 modes x 4 solvers incl. `euler_fixed`);
the 24 cross-branch rows cover every case. Table regenerated with `build_table.py`.

## Method
- Case: AFGL tropical z = 20 km cell (T 206.7 K, P 5650 Pa), SO2 1 ppbv, 100 ppbv, 10 ppmv; OH 1e6, RH 2 %,
  sulfate only, 10 cm-3 background (GMD 100 nm, GSD 1.6), 40 bins, dt 360 s, 60 steps (6 h). Setup follows the
  `gas_substep` grid (`docs/gas_substep.md`).
- Scalings: baseline; nucleation x100 (`fn_scale` on both branches); kernel x2; both.
- Solvers: adaptive-coag `make_step` with `heun_adaptive`, `euler_adaptive`, `euler_fixed` (reference solver),
  and gpu-fast `run_fast` (XLA path, adaptive-capped Euler coagulation).
- Modes: `single` (one cell) and `batch64` (64 cells with T +-5 K, P +-10 %, SO2 factor 2 jitter, cell 0 nominal;
  all PSD metrics use cell 0). Timings are min of 3 reps after a warm-up call, all with `block_until_ready`. The compile column is defined differently per branch: for gpu-fast it is first call minus min rep; for adaptive-coag it is the raw first call (compile plus one execution), so it is NOT comparable and is dominated by run time at high SO2 (e.g. 330 s vs 323 s wall at 10 ppmv batch). Adaptive-coag batch runs use `mnfix_trim=False`; single-cell runs use the default, so batch and single adaptive configurations differ slightly.
  Separate subprocess per run, `JAX_PLATFORMS=cpu`, one at a time.
- PSD error vs a fixed-small-dt split-chemistry reference from the adaptive-coag full model (not the benchmarked `euler_fixed` row, which uses adaptive gas sub-stepping with dt 360 s). For the gpu-fast rows these columns measure model-plus-solver difference from the adaptive-coag reference, not solver error alone: normalized-PSD L1
  (range 0 to 2), max per-bin relative error over bins with N > 1e-3 of the peak bin, relative error in N_tot and
  total sulfate mass. Metrics code: `metrics.py` (GMD, GSD, N>10 nm and N>100 nm also in the CSV).
- Unscaled references: the on-disk `psd40_tropical/z20_*_ref_split.npz` (hour 6). Scaled references were generated
  with the same recipe as `ref_split`; dt = 0.25 s up to 100 ppbv and 0.1 s at 10 ppmv (same rule the on-disk refs
  use). Halving dt (0.125 s) at 100 ppbv, nucleation x100, kernel x2 changed N_tot by 1.8e-5 relative, and the
  unscaled 100 ppbv rerun reproduces the on-disk ref (`refs/validate_unscaled_100.json`).

Files (scratchpad): `results_table.csv` (all 96 rows incl. euler_fixed, all metrics), `cross_branch.csv`,
`results/psd_final/*_psd.npz` (final cell-0 Nk [cm-3], Mk, Dp, and the reference PSD), `results/matrix/*.json|npz`.

## Results (euler_fixed rows are in the CSV only)
The L1 / max-bin / dN_tot / dMass columns for `fast` rows include the physics differences listed in Caveats (no ion nucleation, 100 % SO4 clusters, 98/96 gas depletion, no gas sub-stepping), so they are not a pure solver error. dMass compares SO4 mass only and is affected by the different SO4/H2SO4 molecular-weight bookkeeping. Single-cell gpu-fast wall times of about 2 ms are dispatch-dominated, so the 2 to 5x single-cell speedups at 1 ppbv are weak evidence.
| SO2 (ppbv) | nuc x | kernel x | mode | solver | compile (s) | wall (s) | speedup vs heun | L1 PSD | max-bin rel | dN_tot | dMass |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | 1 | 1 | batch | euler_adaptive | 2.03 | 0.612 | 0.71 | 0.016 | 0.08 | -0.005 | +0.001 |
| 1 | 1 | 1 | batch | fast | 0.653 | 0.043 | 10.06 | 0.064 | 0.47 | +0.054 | -0.002 |
| 1 | 1 | 1 | batch | heun_adaptive | 1.87 | 0.432 | 1.00 | 0.012 | 0.08 | -0.003 | +0.001 |
| 1 | 1 | 1 | single | euler_adaptive | 1.42 | 0.00443 | 0.87 | 0.016 | 0.08 | -0.005 | +0.001 |
| 1 | 1 | 1 | single | fast | 0.599 | 0.00197 | 1.97 | 0.064 | 0.47 | +0.054 | -0.002 |
| 1 | 1 | 1 | single | heun_adaptive | 1.51 | 0.00387 | 1.00 | 0.012 | 0.08 | -0.003 | +0.001 |
| 1 | 1 | 2 | batch | euler_adaptive | 2.25 | 0.807 | 0.79 | 0.013 | 0.03 | -0.009 | +0.001 |
| 1 | 1 | 2 | batch | fast | 0.668 | 0.0508 | 12.58 | 0.074 | 0.38 | +0.037 | -0.003 |
| 1 | 1 | 2 | batch | heun_adaptive | 2.11 | 0.639 | 1.00 | 0.009 | 0.02 | -0.005 | +0.001 |
| 1 | 1 | 2 | single | euler_adaptive | 1.47 | 0.00529 | 0.86 | 0.013 | 0.03 | -0.009 | +0.001 |
| 1 | 1 | 2 | single | fast | 0.604 | 0.00199 | 2.29 | 0.074 | 0.66 | +0.027 | -0.003 |
| 1 | 1 | 2 | single | heun_adaptive | 1.52 | 0.00457 | 1.00 | 0.009 | 0.02 | -0.005 | +0.001 |
| 1 | 100 | 1 | batch | euler_adaptive | 3.05 | 1.64 | 0.80 | 0.009 | 0.14 | -0.007 | +0.000 |
| 1 | 100 | 1 | batch | fast | 0.66 | 0.0504 | 26.12 | 0.058 | 0.28 | +0.011 | -0.003 |
| 1 | 100 | 1 | batch | heun_adaptive | 2.78 | 1.32 | 1.00 | 0.004 | 0.07 | -0.002 | +0.000 |
| 1 | 100 | 1 | single | euler_adaptive | 1.44 | 0.0109 | 0.92 | 0.009 | 0.14 | -0.007 | +0.000 |
| 1 | 100 | 1 | single | fast | 0.604 | 0.00203 | 4.94 | 0.054 | 0.26 | +0.009 | -0.003 |
| 1 | 100 | 1 | single | heun_adaptive | 1.5 | 0.01 | 1.00 | 0.004 | 0.07 | -0.002 | +0.000 |
| 1 | 100 | 2 | batch | euler_adaptive | 3.22 | 1.74 | 0.81 | 0.010 | 0.21 | -0.010 | +0.000 |
| 1 | 100 | 2 | batch | fast | 0.68 | 0.0523 | 27.13 | 0.040 | 0.28 | -0.029 | -0.003 |
| 1 | 100 | 2 | batch | heun_adaptive | 2.91 | 1.42 | 1.00 | 0.005 | 0.14 | -0.004 | +0.000 |
| 1 | 100 | 2 | single | euler_adaptive | 1.45 | 0.012 | 0.93 | 0.010 | 0.21 | -0.010 | +0.000 |
| 1 | 100 | 2 | single | fast | 0.608 | 0.00219 | 5.12 | 0.040 | 0.38 | -0.029 | -0.003 |
| 1 | 100 | 2 | single | heun_adaptive | 1.51 | 0.0112 | 1.00 | 0.005 | 0.14 | -0.004 | +0.000 |
| 100 | 1 | 1 | batch | euler_adaptive | 11.9 | 10.5 | 0.96 | 0.004 | 0.01 | -0.005 | +0.000 |
| 100 | 1 | 1 | batch | fast | 0.673 | 0.203 | 49.59 | 0.175 | 1.38 | +0.772 | -0.014 |
| 100 | 1 | 1 | batch | heun_adaptive | 11.5 | 10 | 1.00 | 0.004 | 0.01 | -0.001 | +0.000 |
| 100 | 1 | 1 | single | euler_adaptive | 1.55 | 0.064 | 1.00 | 0.004 | 0.01 | -0.005 | +0.000 |
| 100 | 1 | 1 | single | fast | 0.605 | 0.00387 | 16.61 | 0.187 | 1.37 | +0.739 | -0.014 |
| 100 | 1 | 1 | single | heun_adaptive | 1.58 | 0.0642 | 1.00 | 0.004 | 0.01 | -0.001 | +0.000 |
| 100 | 1 | 2 | batch | euler_adaptive | 15.7 | 14.2 | 0.98 | 0.006 | 0.01 | -0.006 | +0.000 |
| 100 | 1 | 2 | batch | fast | 0.683 | 0.3 | 46.31 | 0.294 | 0.55 | +0.007 | -0.013 |
| 100 | 1 | 2 | batch | heun_adaptive | 15.5 | 13.9 | 1.00 | 0.004 | 0.00 | -0.001 | +0.000 |
| 100 | 1 | 2 | single | euler_adaptive | 1.53 | 0.0985 | 1.02 | 0.006 | 0.01 | -0.006 | +0.000 |
| 100 | 1 | 2 | single | fast | 0.6 | 0.00471 | 21.30 | 0.311 | 0.54 | -0.012 | -0.013 |
| 100 | 1 | 2 | single | heun_adaptive | 1.65 | 0.1 | 1.00 | 0.004 | 0.00 | -0.001 | +0.000 |
| 100 | 100 | 1 | batch | euler_adaptive | 35.4 | 33.8 | 0.99 | 0.006 | 0.01 | -0.007 | +0.000 |
| 100 | 100 | 1 | batch | fast | 0.671 | 0.214 | 156.88 | 0.218 | 0.38 | -0.095 | -0.017 |
| 100 | 100 | 1 | batch | heun_adaptive | 35 | 33.5 | 1.00 | 0.003 | 0.00 | -0.002 | +0.000 |
| 100 | 100 | 1 | single | euler_adaptive | 1.7 | 0.221 | 1.01 | 0.006 | 0.01 | -0.007 | +0.000 |
| 100 | 100 | 1 | single | fast | 0.617 | 0.00408 | 54.35 | 0.232 | 0.38 | -0.109 | -0.017 |
| 100 | 100 | 1 | single | heun_adaptive | 1.74 | 0.222 | 1.00 | 0.003 | 0.00 | -0.002 | +0.000 |
| 100 | 100 | 2 | batch | euler_adaptive | 39 | 37.4 | 0.99 | 0.007 | 0.02 | -0.010 | +0.000 |
| 100 | 100 | 2 | batch | fast | 0.688 | 0.33 | 112.43 | 0.330 | 0.49 | -0.308 | -0.017 |
| 100 | 100 | 2 | batch | heun_adaptive | 38.6 | 37.1 | 1.00 | 0.004 | 0.01 | -0.004 | +0.000 |
| 100 | 100 | 2 | single | euler_adaptive | 1.69 | 0.254 | 1.03 | 0.007 | 0.02 | -0.010 | +0.000 |
| 100 | 100 | 2 | single | fast | 0.6 | 0.00524 | 50.21 | 0.346 | 0.50 | -0.320 | -0.017 |
| 100 | 100 | 2 | single | heun_adaptive | 1.78 | 0.263 | 1.00 | 0.004 | 0.01 | -0.004 | +0.000 |
| 10000 | 1 | 1 | batch | euler_adaptive | 325 | 323 | 1.01 | 0.004 | 0.01 | -0.007 | +0.000 |
| 10000 | 1 | 1 | batch | fast | 0.705 | 9.48 | 34.51 | 1.654 | 2.23 | -0.886 | -0.020 |
| 10000 | 1 | 1 | batch | heun_adaptive | 331 | 327 | 1.00 | 0.002 | 0.00 | -0.002 | +0.000 |
| 10000 | 1 | 1 | single | euler_adaptive | 3.65 | 2.19 | 0.99 | 0.004 | 0.01 | -0.007 | +0.000 |
| 10000 | 1 | 1 | single | fast | 0.59 | 0.0848 | 25.71 | 1.657 | 2.23 | -0.886 | -0.020 |
| 10000 | 1 | 1 | single | heun_adaptive | 3.71 | 2.18 | 1.00 | 0.002 | 0.00 | -0.002 | +0.000 |
| 10000 | 1 | 2 | batch | euler_adaptive | 373 | 371 | 0.98 | 0.005 | 0.01 | -0.008 | +0.000 |
| 10000 | 1 | 2 | batch | fast | 0.714 | 18.6 | 19.60 | 1.790 | 3.67 | -0.940 | -0.020 |
| 10000 | 1 | 2 | batch | heun_adaptive | 366 | 365 | 1.00 | 0.002 | 0.00 | -0.003 | +0.000 |
| 10000 | 1 | 2 | single | euler_adaptive | 3.98 | 2.56 | 1.03 | 0.005 | 0.01 | -0.008 | +0.000 |
| 10000 | 1 | 2 | single | fast | 0.606 | 0.168 | 15.70 | 1.792 | 3.67 | -0.940 | -0.020 |
| 10000 | 1 | 2 | single | heun_adaptive | 4.11 | 2.63 | 1.00 | 0.002 | 0.00 | -0.003 | +0.000 |
| 10000 | 100 | 1 | batch | euler_adaptive | 1.14e+03 | 1.14e+03 | 1.01 | 0.005 | 0.01 | -0.010 | -0.000 |
| 10000 | 100 | 1 | batch | fast | 0.715 | 9.41 | 122.29 | 1.637 | 1.08 | -0.919 | -0.020 |
| 10000 | 100 | 1 | batch | heun_adaptive | 1.16e+03 | 1.15e+03 | 1.00 | 0.002 | 0.01 | -0.005 | -0.000 |
| 10000 | 100 | 1 | single | euler_adaptive | 8.64 | 7.14 | 0.97 | 0.005 | 0.01 | -0.010 | -0.000 |
| 10000 | 100 | 1 | single | fast | 0.645 | 0.0892 | 77.40 | 1.641 | 1.08 | -0.919 | -0.020 |
| 10000 | 100 | 1 | single | heun_adaptive | 8.56 | 6.9 | 1.00 | 0.002 | 0.01 | -0.005 | -0.000 |
| 10000 | 100 | 2 | batch | euler_adaptive | 1.23e+03 | 1.23e+03 | 1.00 | 0.004 | 0.01 | -0.008 | -0.000 |
| 10000 | 100 | 2 | batch | fast | 0.793 | 18.5 | 66.64 | 1.782 | 1.97 | -0.953 | -0.020 |
| 10000 | 100 | 2 | batch | heun_adaptive | 1.23e+03 | 1.23e+03 | 1.00 | 0.002 | 0.01 | -0.004 | -0.000 |
| 10000 | 100 | 2 | single | euler_adaptive | 9.2 | 7.73 | 0.99 | 0.004 | 0.01 | -0.008 | -0.000 |
| 10000 | 100 | 2 | single | fast | 0.597 | 0.168 | 45.37 | 1.783 | 1.97 | -0.953 | -0.020 |
| 10000 | 100 | 2 | single | heun_adaptive | 9.17 | 7.63 | 1.00 | 0.002 | 0.01 | -0.004 | -0.000 |

## gpu-fast vs adaptive heun directly (cell 0, same case)
| SO2 (ppbv) | nuc x | kernel x | mode | L1 PSD | N_tot ratio fast/heun | dGMD |
|---|---|---|---|---|---|---|
| 1 | 1 | 1 | batch | 0.060 | 1.057 | -0.011 |
| 1 | 1 | 1 | single | 0.060 | 1.057 | -0.011 |
| 1 | 1 | 2 | batch | 0.069 | 1.042 | -0.006 |
| 1 | 1 | 2 | single | 0.068 | 1.033 | -0.003 |
| 1 | 100 | 1 | batch | 0.057 | 1.013 | +0.003 |
| 1 | 100 | 1 | single | 0.052 | 1.012 | +0.004 |
| 1 | 100 | 2 | batch | 0.036 | 0.975 | +0.006 |
| 1 | 100 | 2 | single | 0.036 | 0.975 | +0.006 |
| 100 | 1 | 1 | batch | 0.171 | 1.774 | -0.027 |
| 100 | 1 | 1 | single | 0.184 | 1.741 | -0.022 |
| 100 | 1 | 2 | batch | 0.290 | 1.009 | +0.079 |
| 100 | 1 | 2 | single | 0.307 | 0.989 | +0.085 |
| 100 | 100 | 1 | batch | 0.215 | 0.907 | +0.074 |
| 100 | 100 | 1 | single | 0.229 | 0.893 | +0.079 |
| 100 | 100 | 2 | batch | 0.327 | 0.694 | +0.121 |
| 100 | 100 | 2 | single | 0.343 | 0.683 | +0.127 |
| 10000 | 1 | 1 | batch | 1.653 | 0.114 | +1.385 |
| 10000 | 1 | 1 | single | 1.656 | 0.114 | +1.391 |
| 10000 | 1 | 2 | batch | 1.789 | 0.061 | +2.015 |
| 10000 | 1 | 2 | single | 1.791 | 0.060 | +2.018 |
| 10000 | 100 | 1 | batch | 1.636 | 0.082 | +1.376 |
| 10000 | 100 | 1 | single | 1.640 | 0.081 | +1.382 |
| 10000 | 100 | 2 | batch | 1.781 | 0.047 | +2.005 |
| 10000 | 100 | 2 | single | 1.783 | 0.047 | +2.008 |

## Caveats
- CPU only (M-series, 6 performance cores), not GPU. gpu-fast is designed for GPU batches; adaptive vmapped loops
  run at the slowest cell, which explains the very large batch64 gap on CPU.
- Different physics scope: adaptive-coag is the full model (SO2 chemistry, Dunne nucleation incl. ion-induced J with fion 10, PPM condensation with adaptive gas sub-stepping f=0.1); gpu-fast is the reduced SO4/H2O model (Jbn only, no ion nucleation, 100 % SO4 clusters, S-conserving 98/96 depletion, one condensation/chemistry step per 360 s with capped sub-steps, one shared coagulation sub-step count across batch cells). The high-SO2 disagreement could come from the missing gas sub-stepping (operator-splitting error) as much as from reduced physics; this was not isolated. The two do NOT agree on the answer at high SO2.
  Baseline N_tot ratio fast/heun is 1.06 at 1 ppbv, 1.77 at 100 ppbv and 0.11 at 10 ppmv, so the speedups at
  100 ppbv and above compare different answers. The 1 ppbv case (L1 about 0.06) is the fairest comparison.
- gpu-fast uses branch `fast-coag-kernel-scale` (one commit on `gpu-fast`) for the kernel multiplier, with
  sub-step caps raised for 10 ppmv (`--coag-sub-cap 1000000 --cond-sub-cap 100000`); a first 10 ppmv attempt with
  default caps hit the cap and failed loudly (`results/matrix_fail_fast_single_so210000_n1_k1_cap64.json`).
- adaptive-coag nucleation scaling is applied to the Dunne J (see `bench_adaptive.py`); gpu-fast uses `fn_scale`.
- Adaptive-coag errors against the reference are small (L1 <= 0.017 everywhere); `euler_adaptive` and
  `heun_adaptive` run at about the same speed, and `euler_fixed` is slower in this configuration.
- The scaled references use a fixed small dt rather than a converged solution; the dt-halving check above is
  the only convergence evidence, and it was done at 100 ppbv only (not at 1 ppbv or 10 ppmv).
- gpu-fast timings at 10 ppmv use sub-step caps of 1e6/1e5 versus the defaults 64/40 at 1 and 100 ppbv, so the work per step differs between rows. Inputs (T, P, RH, OH, background PSD, SO2 ppbv to kg conversion, batch jitter) were checked and match between the two scripts; the only input-side difference is the nucleation/physics scope above.
- Single-cell and batch-64 gpu-fast N_tot in the table is cell 0 (the CSV also has batch median); the gpu-fast JSON itself reports a cell mean.
- The kernel x2 results at 100 ppbv are opposite in sign between branches (adaptive N_tot rises, fast falls) and the cause was not investigated.

## Branches
- adaptive-coag `2c77bff52ac35ebd3082b1f8d1584a153e9a549c`
- gpu-fast base `787c991e499342df2dc59c96470bd5f167537868`; fast-coag-kernel-scale `776320b8435d8f99b36a6acd4c06275a52456584`

## Verification checks
- Sulfur budget error max |err| over all 96 runs: 2.5e-10 (limit 1e-6 for fast, enforced in the runners).
  No NaN, no cap hits in finished runs (runners fail loudly; none other than the logged 10 ppmv default-cap fast failure).
- Timing spread: median/min - 1 <= 2.4 % for all runs with wall > 0.1 s (within-run reps; no separate repeat of the full matrix was done).
- Scaling directions on adaptive-coag: nucleation x100 raises N_tot at 1 and 100 ppbv; kernel x2 lowers it at 1 ppbv (1.35e5 to 1.02e5) and with nucleation x100 at 100 ppbv (1.82e6 to 1.44e6), but RAISES it at 100 ppbv baseline (7.7e5 to 8.5e5, unexplained). gpu-fast shows the expected decrease at 100 ppbv (1.34e6 to 8.4e5).
  At 10 ppmv gpu-fast N_tot is almost insensitive to nucleation x100 (1.57e6 vs 1.58e6, and 6.43e5 vs 6.44e5 with kernel x2) unlike adaptive-coag (1.38e7 to 1.94e7; 1.06e7 to 1.38e7 with kernel x2). Kernel x2 lowers N_tot at 10 ppmv on both branches.
- Baseline N_tot agreement within a few percent holds only at 1 ppbv (see caveats).
