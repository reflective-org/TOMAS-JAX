# Inverse model: J and H₂SO₄ production from SABRE size distributions

`sensitivities/dunne_nuc/inverse_j.py`. Fits hourly nucleation rate J and H₂SO₄ production rate P to the SABRE NMASS channels and dN/dlogDp, 40 bins, 217 K / 55 hPa. Built on `make_prescribed_j_runner` (`docs/prescribed_j.md`), which cannot go past the ceiling J ≈ P/28 because P is fixed by the OH chemistry. Original design plan and pass criteria: [`inverse_j_plan.md`](inverse_j_plan.md).

## Key takeaways

- **Synthetic data: the joint J and P fit works when SO₂ ≥ 100 ppbv and J is below the ceiling P/28** (J to about 10-20 %). It degrades at 1-10 ppbv, and the quoted uncertainties are too small.
- **Fit P together with J.** With P fixed from a wrong OH (×3 or ×⅓), J is off by a factor of about 5-15.
- **Real SABRE data (one flight, 2023-03-14): no reliable stratospheric J yet.** On a quiet cruise segment the fit gives J ≈ 0, consistent with Lyu et al. (2026), who saw no in situ nucleation, but the segment is not one air mass.
- **The plume on that flight is not explained by measured SO₂ and plausible OH.** Only an assumed age of 6 h fits reasonably (rms ln misfit 0.31), and it needs about 170× the RAQMS OH. J ranges from 0.28 to 1.4e4 cm⁻³ s⁻¹ over assumed ages of 6 h to 6 min.
- **Missing process:** the model has no primary or tropospheric particle source and no mixing, so such particles are absorbed into J. Background tropospheric air is an unlikely source for the plume; a fresh, concentrated one is more likely but not identified. Add this source before using SABRE data further (see Future work).

## When it works and when it does not

All rows except the last are from synthetic twin experiments (truth from the same forward model, 8% noise, start ×10 off in J and P). Details and numbers are in "Twin experiments" and "Real data" below.

| situation | verdict | what to expect |
|---|---|---|
| SO₂ ≥ 100 ppbv, J below the ceiling P/28 | **works** | J to ~10–20% (median \|ln J err\| 0.08–0.12), P to 2–4% |
| SO₂ ≈ 10 ppbv | **partly** | J to a factor ~1.7 (0.52), P to ~15% |
| SO₂ ≈ 1 ppbv | **poor** | J to a factor ~2.4 (0.89), P to a factor ~2 (0.67); few particles reach the sampled sizes |
| True OH differs from the default (×3, ×⅓) | **works with the joint fit** (J ln error 0.09–0.20); **fails with J only** (`--p-mode oh`, 1.5–2.7 = factor 4.6–15) | always fit P unless OH is known |
| NMASS only | **works, wider errors** | J–P correlation −0.80, P error 0.15; SABRE dN/dlogDp supplies most of the J–P separation |
| True J above P/28 (gas clamp fires) | **does not work** | J is not identified, only J ≥ P/28; the fit stays at its start value (19× too high in the test). P is still recovered (1%). Read J_fit/(P_fit/28) ≫ 1 as "lower bound only" |
| Quoted uncertainty | **not trustworthy** | truth within 2σ in 50–87% of active windows in the four recovery cases (target 90%, missed in all four); σ is a lower bound |
| Real SABRE data | **runs, J not reliable** | one flight tried (2023-03-14): J ≈ 0 on a quiet segment; plume J depends on the assumed age and the source is missing from the model |

Also not verified: the AD Jacobian against finite differences (the forward model jitters ~1%, so the check is inconclusive, see Checks), and 24 h at 1e3 ppbv (6 h only).

## Method

**Forward model** (`make_inverse_runner`). Per time window w, with constant J[w] [cm⁻³ s⁻¹] and P[w] [molec cm⁻³ s⁻¹], each step is:

1. SO₂ → H₂SO₄ at P·dt with no OH (`so2_to_h2so4`). Sulfur is conserved (MW_H₂SO₄/MW_SO₂). The conversion is clamped to the SO₂ left; the window is flagged (`aux_frac_so2_clamp`).
2. Clusters inserted at J (`common.insert_clusters`, shared with the prescribed-J runner) with adaptive sub-steps and MNFIX. Cluster mass comes out of the gas, so a J above P/28 hits the gas clamp.
3. Coagulation + PPM condensation (`ppm_tangent='frozen_shape'`).

Each hour it emits SABRE dN/dlogDp (63 bins, assumed edges) and the five NMASS channels. `p_mode='oh'` instead runs `so2_oxidation_step` with the default OH and fits J only (the earlier prescribed-J setup).

**Parameters.** θ = (ln J[w], ln P[w]), 2W values (W = 24 for 24 h at hourly windows).

**Cost.** Stacked residuals, minimised in the least-squares sense:

- Data: (ln(y_mod + f) − ln(y_obs + f)) / σ, with σ² = 0.08² + (f/(y_obs + f))², f = 1e-3 cm⁻³, so empty bins do not dominate. Observation sets `nmass`, `sabre` (optionally a size range), `both`.
- ln J ~ N(ln J₀, 1.5 decades).
- ln P ~ N(ln P_prior[w], 0.5 decade), P_prior[w] = k₁(T, p, RH)·[OH]·[SO₂] at the start of window w. The SO₂ is the model's, so P_prior depends on θ through earlier windows; the Jacobian includes that.
- First-difference smoothness of ln J and ln P (1 decade).

**Optimiser.** Levenberg–Marquardt in log space (step capped at one decade), Jacobian by `jax.jacfwd` over the whole residual. Posterior covariance (JᵀJ)⁻¹; reported are σ(ln J), σ(ln P) and the J–P correlation per window. Non-finite values raise. Diagnostics: per-window clamp fraction, mean H₂SO₄, J/(P/28), the implied OH = P/(k₁[SO₂]) with a flag outside 1e4–1e8 cm⁻³.

## Usage

```bash
python -m sensitivities.dunne_nuc.inverse_j --smoke              # 2 h, 2 windows
python -m sensitivities.dunne_nuc.inverse_j --checks             # items 5 and 6
python -m sensitivities.dunne_nuc.inverse_j --twin --so2 100 --obs-set both --hours 24
python -m sensitivities.dunne_nuc.inverse_j --suite [case ...] --hours 24
```

```bash
python -m sensitivities.dunne_nuc.inverse_j --obs 20230314 --obs-hours 22 25 --oh-prior raqms
```

Results go to `sensitivities/dunne_nuc/results/inverse_j/` (git-ignored). Tests: `tests/test_inverse_j.py`, `tests/test_sabre_obs.py`.

## Real data (`--obs YYYYMMDD`, 2026-11-30)

**Getting the data.** Download the SABRE 2023 WB-57 files from <https://csl.noaa.gov/projects/sabre/data.html> and place them in `obs_SABRE/<type>/<product>/` at the repo root (git-ignored, about 620 MB; layout in the `sabre_obs.py` docstring). Without them `--obs` does not run and the tests that need them are skipped.

Reader: `sabre_obs.py` (merges the products in `obs_SABRE/` onto the AMP 75 s windows; unit fixes and file layout in its docstring). `inverse_j.obs_segment` turns a flight segment into the inversion's observations, `fit_obs` fits them.

- **Time series from an aircraft record.** The box has no transport, so the segment is read as one air mass: the first 5 min (`init_min`) give the initial size distribution (`state_from_obs`: number per model bin = observed dN/dlogDp integrated over the bin's dry-diameter range), and observation k is the mean of the windows within ±10 min of start + k·`--obs-bin-h`. Bins with fewer than 2 windows are masked (residual 0).
- **Conditions** are the segment means of MMS P and T and DLH RHw (RH 0.02 when missing), not the fixed 217 K / 55 hPa. SO₂ is the LIF segment mean (floor 0.5 pptv; its zero uncertainty is ±2 pptv). `dt = dt_for(SO₂)` = 60 s.
- **STP.** The data are at STP. The model output is converted to STP with the segment-mean P and T (`y_scale`), so altitude changes inside the segment cancel in the comparison.
- **Stratosphere only.** Windows are dropped as in the SABRE paper (Lyu et al. 2026, SM M3): ambient pressure above the RAQMS tropopause pressure, or altitude > 12 km with H₂O > 5.5 ppmv (`sabre_obs.stratosphere_mask`; `--obs-all-air` keeps them). 0209 (Houston) keeps 8% of its windows, 0216 33%, the Alaska flights 94–99%.
- **Grid.** The 59 data bins (`sabre_obs.EDGES_M`, 2.83 nm–2.5 µm; since 2026-11-30 the first 59 bins of the model's SABRE grid, see below) are passed to `rebin_to_sabre(edges=)`; `obs_selection(edges=, tol=)` picks the range. NMASS channels are the sharp-cutoff integrals of the same distribution. By default (`--obs-set both`) the fit uses the five NMASS channels plus the dN/dlogDp bins of 80 nm–1 µm only: below about 80 nm the paper's inversion is constrained by just the five cumulative NMASS channels (3, 8, 12, 27, 53 nm), so its 20-per-decade bins there are interpolation, not independent data (SM M3). `--sabre-range LO HI` overrides the range.
- **Errors.** Per observation: sqrt(0.08² + rep²), rep = standard deviation of ln(y) over the windows in the bin (capped at 1), plus the counting floor. rep is representativeness (air-mass variability), not instrument error; it is 0.3–0.6 on typical segments, far above 8 %.
- **Priors.** J starts at N(>3 nm)/window length and its prior is centred there (σ 1.5 decades; it sits on the data, so keep it broad). P is centred on k1·OH·SO₂ with `--oh-prior default` (1e6), `raqms` (segment-mean RAQMS OH, at least 1e4) or a number. The implied OH, RAQMS OH and jNO₂ of the segment are saved with the result.
- **Warnings.** A segment with pressure sd > 15 %, N₂O sd > 10 ppb or cloud > 10 % of windows warns (one box cannot represent it). The paper averages in 10 ppbv N₂O bins; the quiet 0314 cruise (22–25 h) has N₂O 166 ± 18 ppb, so it is not one air mass either.

### SABRE bin edges and the NMASS channels (2026-11-30, SuppMat Fig. S19)

- **Edges.** The AMP files name the first bin by its centre, 3.0 nm, and Fig. S19 draws the inversion kernels at exactly 3.0·10^(i/20) nm. `sabre_bins.SABRE_EDGES_M` is now 3 nm·10^((i − 0.5)/20): first edge 2.83 nm, 63 bins to 4.0 µm (the paper's "0.003 to ~4.0 µm"), identical to `sabre_obs.EDGES_M` for the 59 bins in the files. It started at 3.0 nm before (half a bin high, top edge 4.24 µm). The nucleation-mode channel is now N(2.8–10 nm) (12th edge 10.05 nm; it was 3–10.65 nm). `tests/test_sabre_bins.py` pins all of this.
- **Kernels.** Fig. S19 is vector graphics; `data/extract_nmass_kernel.py` reads its 15 curves (5 NMASS, 5 UHSAS, 5 CMASS counting efficiencies at the 59 bin centres) into `data/nmass_kernel_s19.npz`. The NMASS channels are gradual, not sharp: 50 % points at 8.5, 8.5, 13.4, 26.7 and 53.3 nm, and the "3 nm" channel counts 3 % of particles at 3 nm, 29 % at 5 nm. `nmass_from_dndlog` applies them (N_ch = Σ eff·dN/dlogDp·0.05). On the strongest 0314 burst window the sharp "N(>3 nm)" is 62 000 cm⁻³ (STP) and the kernel channel 1 is 18 000. `make_inverse_runner(nmass_kernel=True)` and `--nmass-op kernel` (default for `--obs`; `sharp` for the old operator) use them on both the model and the data side. The data channels are still derived from the inverted distribution, not the raw CPC counts.

### Organics in the clusters (2026-11-30)

- `make_inverse_runner(org_frac=, rho_org=)`, `fit_obs`, `--org-frac` (default 0.5 for `--obs`, 0 reproduces the pure-sulfate model), `--rho-org` (1300 kg/m³, an assumption; the paper gives no organic density).
- **Clusters.** The inserted cluster keeps its total mass (xk[0]); sulfate is (1 − f) of it, organics f (slot `SRTORG_NUC`). A cluster takes 28 (1 − f) H₂SO₄ from the gas, so the ceiling is J ≤ P/(28 (1 − f)) (`J_over_ceiling`). The organic mass has no vapour source and is never depleted or condensed (the library's `insert_clusters` behaviour).
- **Initial particles.** `state_from_obs` gives every observed particle the same organic fraction f (the paper: about 50 %, more than 60 % at the smallest sizes).
- **Density.** With `rho_org`, NH4-free bins in the SABRE sizing are a volume mixture of H₂SO₄ (1836) and organics, and the dynamics density (`sparse_density`, which sets coagulation and the condensation sink for every sparse bin of this 1e6 cm³ box) becomes the same mixture of 1770 and `rho_org` (1500 at f = 0.5). Every particle is taken to have composition f; condensed sulfate later changes that, which the model does not track. The library's `calc_density` still lumps organics with sulfate (Fortran parity); it is not used for the sparse bins here.
- **Not modelled:** organic condensation or evaporation, hygroscopicity of the organics beyond the library's water scheme, the size dependence of the organic fraction.

### What the SABRE paper says about this problem (Lyu et al., Science 392, eadw8939, 2026; `references/sabre/`)

- **No in situ nucleation was seen.** Below 19 km, particles < 150 nm are a mode of organic-rich particles of tropospheric origin (about 50 % organic by mass, > 60 % at the smallest sizes; N₂O > 270 ppbv), or meteoric-sulfuric particles in the polar vortex (N₂O < 170 ppbv). The paper compares CESM2/CARMA, which makes particles < 15 nm by nucleation at N₂O > 250 ppbv, and states that the observations show no evidence for them. Its box model explains the decline in the small mode as coagulation (up to 400 days at 200 K, 100 hPa) and says condensation is minor (no vapour source below the OCS photolysis altitude).
- **So a fitted J of about zero is the expected answer on most of these segments**, and the pure-sulfate cluster (1.7 nm, no organics) assumed by the inversion is not the composition of the particles that are there. A nonzero J needs a segment with a nucleation-mode burst that no tropospheric mixing explains; the 0314 descent layer (10⁴ cm⁻³ STP of 3–10.65 nm at 14 km, N₂O 223 ppb, passes the stratosphere screen) is the candidate to examine, as a layer crossing, not a time series.
- **Instrument facts used here.** Windows are ±37 s around the UCATS N₂O sample (every 75 s). Sizes are dry: the sample is heated from about 220 K to above 273 K, water is < 10 % by mass afterwards and is not corrected (`sabre_bins` `water_frac` tests it); DES calibration (n = 1.44). Number uncertainty from 1000 Monte Carlo inversions: standard relative error 5.7–7.7 %, bias +3 to +16 % (Table S2; for integrated number, not per bin).
- **Not in the data:** H₂SO₄, OH. SO₂ (LIF) detection limit 1 pptv, accuracy ±10 % + 1 pptv.

Limits specific to aircraft data: samples in different places are not a time series (the 0314 "burst" of 10⁴ cm⁻³ at 25.3 h is a descent from 16 to 10 km through a layer, not nucleation in time); night flights (jNO₂ ≈ 0: 0214, 0216, 0218, 0311) have no photochemical H₂SO₄ source; H₂SO₄ and OH are not measured, so P rests on the OH prior. On a quiet 16 km cruise (0314, 22–25 h) the fit drives J to about 0 and leaves P at the prior, with ln misfit rms 0.43 (N channels) and 0.70 (dN/dlogDp): the data change from air-mass differences the box cannot make. Choose segments that follow an air mass or are stationary, and check the misfit before reading J.

## Plume on 2023-03-14 (`obs_plume.py`, 2026-11-30)

Two 75 s windows at 25.35-25.38 h UTC, 15.1 km, 222 K, 107 hPa carry a constant-altitude plume (not a descent layer): SO2 about 41 pptv (about 33 pptv above the surroundings), BC 0.32-0.35 ng m-3 against 0.05-0.2 before (a factor of 2-3 over a very small baseline, weak at 75 s resolution), NMASS 3 nm channel about 1.5e4 cm-3 (STP). `obs_plume.py` fits J and P for an assumed age (6, 30, 60, 360 min; initial state from the preceding windows 25.24-25.335 h, `init_hours`/`cond_hours`, `p0` from the sulfur budget) at organic fraction 0 and 0.5 and sigma_P 0.5 and 3.

- Sulfur budget: the excess nucleation-mode volume is 3.7 pptv H2SO4-equivalent, against 33 pptv excess SO2. Making it from SO2 + OH needs OH of about 2.5e8 (6 min), 2.5e7 (1 h), 4e6 (6 h) cm-3; RAQMS gives 3.6e5.
- Fits: rms ln misfit on the NMASS channels 0.67-3.3. Implied OH is 2.7-3.6e7 at 360 min, 1e9-3e9 at 60 min and up to 1.3e10 at 30 min, so it is not constrained by the data. Several fits stall at the prior when the nucleation clamp is active (local minima); J/ceiling is far below 1 for the converged fits. The channels 3 and 8 nm are reproduced only at some ages; the 12-53 nm channels sit at the background floor in every fit.
- Other products for the plume windows (checked 2026-11-30): the init windows 25.247-25.330 h are clean (SO2 7-10 pptv, 2.8-10 nm number 1-3 cm-3, same as the air before them). The plume is cloud-free (cloud indicator 0, CAPS coarse classes above the first 0) and very dry (RH over ice about 1.6 %, H2O 4.9-5.1 ppmv, so it passes the paper's stratosphere screen). UCATS N2O (197 and 201 ppb in the two plume samples, against 192-205 in the init windows) and SF6 (9.45 and 9.52, against 9.38-9.54 ppt) are within the scatter of the init windows. O3 is too in the first plume window (2168 ppb, against 2157-2198) but about 4 % lower in the second (2087 ppb). The large change comes only after the plume (25.392 h: N2O 261 ppb, O3 1371 ppb). So the plume lies in essentially the same stratospheric air, with at most about 5 % tropospheric air mixed in (from O3; see Future work). The smooth 3-8 ppb N2O rise in `n2o_ppb` (StratAge `N2O_UCATS_Interp`) is not seen in the raw samples. CAPS-CAS (0.6-50 um) shows the same size distribution and total N (2.6-2.7 cm-3 STP) as the windows before; the AMP number above 80 nm is also flat (54-58 cm-3), so only particles below about 80 nm are added. UCATS CO, CH4 and H2, the PALMS single-particle classes (no spectra from 25.15 to 25.40 h) and SOAP absorption are missing (NaN) for this flight at these times, so a combustion origin cannot be tested. PALMS non-refractory mass (3 min bins, ug per std m3, accumulation-to-coarse sizes only) exists for the 25.35-25.40 h bin that holds the plume: sulfate 0.71 (0.73-0.75 before), organic 0.022 (0.005-0.016 before; the bin also holds 15 s after the plume), so the plume does not change the sulfate mass and the organic rise is within about 2 sigma of the bin-to-bin scatter.
- Multi-start fits (`obs_plume --multistart`, 4 ages x sigma_P 0.5/3 x 4 J starts (1e-2..1e4) x 4 P starts (0.1..100 x the budget P), organic fraction 0.5; the J prior centre stays fixed via `j_prior`, only the start moves; 128 fits, none failed): the single-start fits above were partly stalled. In 5 of the 8 cases (6 and 30 min at both sigma_P, 60 min at sigma_P 0.5) the worst start stalls at the same kind of poor solution (cost 333, rms ln 3.3): P about 40, OH at the prior, nucleation clamp active, and J 41, 8.2 or 4.2 at 6, 30 or 60 min. In the other three (60 min at sigma_P 3, 360 min at both) no start stalls there; the three worst starts of each end at other poor solutions (cost 88-223, rms ln 1.0-2.5). Only 2-10 of 16 starts per case reach within 1 % of the best cost, with J scattered 1-3x among them, so the minimum is not unique. Best fits (sigma_P 3): age 6 min J 1.4e4, P 1.9e5, OH 2.3e9, rms 2.2; 30 min J 57, P 3.3e5, OH 6.0e9, rms 1.1; 60 min J 7.9, P 7.7e4, OH 1.4e9, rms 0.78; 360 min J 0.28, P 4.6e3, OH 6.4e7, rms 0.31 (sigma_P 0.5 gives the same picture at somewhat higher cost). Only the 6 h age reproduces the NMASS channels to within about 35 %. Implied OH exceeds RAQMS (3.6e5) by 170x at 6 h and by 3 to 4 orders of magnitude at shorter ages, so the conclusion above stands.
- What a non-H2SO4 source would need (budget level, no model run): the excess 2.8-10 nm number is 5.3e4 cm-3 STP = 6.9e3 cm-3 ambient (STP factor 0.13), mean Dp from V/N 6.8 nm, volume 8.8e-3 um3 cm-3 STP. J must be at least N/age (no coagulation loss): 19 cm-3 s-1 at 6 min, 3.8 at 30 min, 1.9 at 1 h, 0.32 at 6 h. The same volume is 3.7 pptv as H2SO4 or about 1.3 pptv (MW 200, 1300 kg m-3), 0.011 ug m-3 STP, as organics. Ion-induced nucleation cannot exceed the ion-pair rate q (one particle per ion pair, 4 cm-3 s-1 in the model default, higher at 15 km; an estimate from the literature, not computed here); it would have to run at close to q's full value for ages under about 30 min. Cosmic-ray ions are also uniform, so they cannot make the plume-to-air contrast (N 3 cm-3 outside) unless the condensable vapour is itself localised. The Dunne ion-induced mechanism needs H2SO4 as well.
- NMASS-only inversion uncertainty (`plot_plume.nmass_inversion`, `psd_uncertainty`, 2026-11-30): the AMP file carries no uncertainty ("varies substantially with size distribution, contact PIs") and the paper's SM Monte Carlo (1000 perturbed inversions, 10 % flow bias, Poisson counting, 10 % Gaussian error in each response curve) covers four other distributions, not this plume. This is our own estimate, not the PI's inversion (Markowski's Twomey variant is not available). The AMP bins above 80 nm are held fixed (UHSAS/CMASS); the 29 bins below are inverted from the five plume NMASS channels (kernel operator, Fig. S19) with a non-negative fit and a second-difference smoothness penalty on x/xs, lambda = 100 chosen so chi2 = 2.4 for the 5 channels (14 % per channel). Each of 1000 draws multiplies the channels by (1 + 0.1 g0)(1 + 0.1 g_j) (g0 shared flow bias, g_j per channel) and inverts with the nominal kernel; the Poisson term is left out (NMASS flow not known). The AMP product reproduces the channels exactly through the kernels. Results: N(2.8-10 nm) = 4.6e4 cm-3 STP, 95 % range 3.5-5.8e4 (the AMP product's 5.2e4 is inside, the nominal is 11 % below it), so the number the fits use is well constrained. Below 10 nm the inversion falls monotonically from 1.4e5 at 3 nm while the AMP product peaks near 1.5e5 at 5 nm: they agree within about 2x, and the peak is not required by the channels. From 15 to 30 nm the channels cannot tell a gap from the AMP product's dip to about 15 cm-3 (the nominal goes to zero above 15 nm and the 95 % band spans zero up), so that shape is set by the PI's smoothing. From 30 to 80 nm the nominal follows the AMP product to about 2x with a band of about 2x each way. Limits: only the channel-error terms and lambda = 10, 100, 300 are varied (lambda moves the nominal little below 15 nm); the penalty type, the size calibration and the shared-bias form are not varied.
- Reading: H2SO4 from the measured SO2 and plausible OH does not make these particles, and the plume's source is not identified (the BC rise is too small and noisy to support a combustion origin). This is consistent with the paper's finding of no in situ NPF, but it is not proof: one box, unknown age, no transport, poor fits.

## Twin experiments (2026-11-17)

Truth: the Dunne-scheme run (`make_runner`), 40 bins, 217 K / 55 hPa, background aerosol, dt = `run_map.dt_for(SO₂)` (60 s ≤ 10 ppbv, 10 s at 100, 2 s at 1e3). Observations get 8% log-normal noise. Start: J and P ×10 too high; the ln P prior is centred on the OH chemistry. "Active" windows: J_true > 1% of its maximum. "Within 2σ": |ln J_fit − ln J_true| < 2σ(ln J) from the posterior. `corr` is the median J–P correlation.

| case | SO₂ ppbv | h | obs | active | J within 2σ | median \|ln J err\| | median \|ln P err\| | corr | windows clamped |
|---|---|---|---|---|---|---|---|---|---|
| recov | 1 | 24 | both | 23 | 87% | 0.89 | 0.67 | +0.03 | 0 |
| recov | 10 | 24 | both | 24 | 79% | 0.52 | 0.14 | +0.16 | 0 |
| recov | 100 | 24 | both | 24 | 83% | 0.12 | 0.04 | −0.56 | 0 |
| recov | 1000 | 6 | both | 6 | 50% | 0.08 | 0.02 | −0.60 | 0 |
| ident | 100 | 24 | nmass | 24 | 100% | 0.18 | 0.15 | −0.80 | 0 |
| ident | 100 | 24 | sabre | 24 | 88% | 0.15 | 0.03 | −0.54 | 0 |
| OH ×3, joint fit | 100 | 24 | both | 24 | 88% | 0.09 | 0.03 | −0.75 | 0 |
| OH ×3, J only (`oh`) | 100 | 24 | both | 24 | 67% | 2.68 | 1.05 | – | 24 |
| OH ×⅓, joint fit | 100 | 24 | both | 24 | 92% | 0.20 | 0.08 | −0.04 | 0 |
| OH ×⅓, J only (`oh`) | 100 | 24 | both | 24 | 4% | 1.52 | 1.08 | – | 4 |
| J ×10 (above ceiling), joint fit | 1000 | 6 | both | 6 | 100% | 2.30 | 0.01 | 0.00 | 6 |
| J ×10 (above ceiling), J only (`oh`) | 1000 | 6 | both | 6 | 100% | 2.32 | 0.00 | – | 6 |

(The 100 ppbv `both` row is also the identifiability run with both observation sets.) The 1e3 ppbv cases use 6 h, not 24: at dt = 2 s a 24 h fit is about 30× the cost of a 60 s one. The 10 ppbv case needed 20 LM iterations to converge (cost 1089 after 15; the default cap is 40).

### What it shows

- **Recovery works to a factor 1.1–1.3 in J at ≥ 100 ppbv, and not at 1–10 ppbv.** At 1 and 10 ppbv the 24 h cases are 0.9 and 0.5 in ln J (a factor 2.4 and 1.7). Few particles reach the sampled sizes, so the data constrain J less. P is recovered to ~4% at 100 ppbv.
- **The 90% criterion is not met in any recovery case (79–87% at 1-100 ppbv, 50% at 1e3 ppbv, where there are only 6 windows).** The median error is small, so the point estimates are good, but the posterior σ is too small: the Gauss–Newton covariance assumes a smooth model, and the forward model is rough at the ~1% level (below). Treat σ(ln J) as a lower bound. The 100% (`nmass`) and 100% (J ×10) results are due to wide σ, not tight constraint.
- **Identifiability.** NMASS alone gives the strongest J–P correlation (−0.80) and the largest P error (0.15); SABRE alone −0.54 and 0.03; both −0.56 and 0.04. SABRE's size information is what separates J from P; adding NMASS to it does not reduce the correlation further. The OH-bias runs with P prior far from the truth show smaller correlations (−0.04 at OH ×⅓).
- **Fitting P removes the fixed-chemistry bias.** With the truth OH ×3 or ×⅓, the J-only fit is off by 2.68 and 1.52 in ln J (factors 15 and 4.6); the joint fit by 0.09 and 0.20. Where the fixed-P fit has the wrong P it is clamped in 24 and 4 windows.
- **Above the ceiling J is not identified; only J ≥ P/28 is.** In the J ×10 case at 1e3 ppbv the truth is clamped: it inserts about P/28 (3.9e4 cm⁻³ s⁻¹), not the nominal 7.2e4. Any J above P/28 gives the same output, the gradient with respect to J is 0, and the fit stays at its start (7.2e5, ×19 the ceiling). P is recovered to 1% in both fits. So the joint fit does not "recover J by raising P" in this twin, because the true P was already the default; it recovers P and reports J_fit/(P_fit/28) ≫ 1, which flags the lower-bound case. A test where the true P is above the OH chemistry value and J above the OH ceiling but below the new one was not run.
- **Implied OH** is inside 1e4–1e8 cm⁻³ in every case.

## Checks (`--checks`)

- **Chemistry consistency (5):** the fitted-P conversion divided by `so2_oxidation_step`'s equals (1 − e^−x)/x with x = k₁·OH·dt = 3.6e-5, to 1e-12. SO₂ is clamped to exactly the SO₂ left. SO₂ + H₂SO₄ + particulate SO₄ is conserved to 3e-14 relative over 120 steps.
- **Gradient (6): AD against FD does not agree.** For ln J and ln P of the first two windows, |AD − FD|/|FD| is 0.4–1.8 over FD half-steps 0.1, 0.05 and 0.02 (outputs above 1 cm⁻³, 66 of them), and it does not shrink with the step. The cause is FD noise, not (only) a wrong tangent: the response of the larger-size channels to a 0.5–2% change in θ jitters by ~1% (N(> 8 nm): 886, 883, 886, 873, 873 for ln J steps from −0.04 to −0.002), from the integer nucleation sub-step count and MNFIX bin selection, which AD cannot see (`CLAUDE.md`, "`make_step` AD"). The frozen-shape tangent is an approximation as well; the exact tangent differs by the same order. The LM fits still converge and recover the truth, so the Jacobian is useful for the search, but σ from it is optimistic. A cleaner check needs a smoother forward model (fixed sub-step count) or a regression-FD stencil as in `phase3_scenarios.py`.

## Limitations

- J and P constant within a window (hourly by default).
- Cluster size (1.7 nm) and composition (pure sulfate) fixed; no organics. A fit that needs J > P/28 at the P the growth implies says the nucleation assumptions are wrong, not that J is high.
- Twin runs use sharp NMASS cutoffs and pure-sulfate clusters; the real-data fit uses the Fig. S19 counting efficiencies and organic-rich particles (below). Twin results saved before 2026-11-30 are on the old bin edges (first edge 3.0 nm).
- P is fitted directly; OH is only a diagnostic (implied OH). Constant OH, no SO₂ titration.
- 40 bins only. 1e3 ppbv runs use dt = 2 s and 6 h.
- Runtime: 4–30 min per 24 h case at ≤ 100 ppbv (about 1500 s at 100 ppbv with 4 jobs in parallel on the machine); 10–30 min at 1e3 ppbv for 6 h.
- Real data: one box per segment, no transport or dilution; no check yet on a segment where the data are known to be Lagrangian.

## Future work: a primary or tropospheric particle source (SABRE data)

The inversion has no source of small particles other than J: no transport, mixing or emission. If SABRE data are used further, this should be addressed first, because particles that were emitted, or that formed in a concentrated plume before it diluted, are otherwise absorbed into J (and into P, as an implausibly high implied OH). A J fitted without such a term is an effective source, not a stratospheric nucleation rate.

- **Motivation.** Lyu et al. (2026) attribute the small-particle mode at N₂O > 270 ppbv to organic-rich particles of tropospheric origin (they do not call them anthropogenic). So far this enters only as the assumed organic fraction of the initial particles and clusters.
- **2023-03-14 plume.** Background tropospheric air mixed in is an unlikely explanation: N₂O shows no detectable tropospheric air and O₃ allows at most about 5 % (rough: assumed tropospheric end member 60 ppb O₃), which would then need about 1e6 cm⁻³ (STP) of nucleation-mode particles and 600-750 pptv SO₂, or more if the fraction is smaller. That points to a fresh, concentrated source. Aircraft exhaust is a candidate, not tested.
- **Proposed model change.** Add an initial pulse of small particles (number, size, organic fraction) and plume dilution toward the surrounding air, then compare fits with the pulse alone, J alone and both. Two 75 s windows may not separate the pulse from J, but the comparison would show whether J is needed at all.
- **Data choice.** Test the tropospheric mode itself on segments with N₂O > 270 ppbv, where the paper finds it, not on this plume (N₂O about 200 ppb).
