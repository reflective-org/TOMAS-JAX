# Design plan: inverse model for J and H₂SO₄ production from SABRE size distributions

> **Status: historical.** This is the original design plan, with its pass criteria as set before the results. It was carried out for synthetic (twin) experiments on 2026-11-17; real-data fits followed on 2026-11-30. Current method, results and limitations: [`inverse_j.md`](inverse_j.md). Where the outcome differed from the plan:
>
> | Planned | Outcome |
> |---|---|
> | Truth within 2σ in ≥ 90% of active windows | Not met in any recovery case (50–87%); σ is a lower bound |
> | Joint fit recovers J above the ceiling by raising P | It does not; only J ≥ P/28 is identified |
> | AD Jacobian matches central FD | Inconclusive: the forward model jitters by about 1% |
> | Recovery at 1, 100 and 1e3 ppbv SO₂, 24 h | 10 ppbv added; 1e3 ppbv run for 6 h only |
> | Sharp NMASS cutoffs, pure-sulfate clusters | Kept for twin runs; real-data fits use the Fig. S19 efficiencies and organics |

## Context

The prescribed-J study (`docs/prescribed_j.md`, `dlm` branch) differentiated SABRE-binned N with respect to a constant J, with H₂SO₄ produced only by SO₂ + OH. Each 1.7 nm cluster takes 28 H₂SO₄ molecules from the gas. So J has a ceiling of about P/28 (P = H₂SO₄ production rate), the clamp sets dN/dJ to 0 above it, and very high J cannot be reached.

For an inverse model, H₂SO₄ is not measured, so P is unknown too. It matters in three ways:
1. It caps J (the clamp).
2. It sets the growth rate. That decides how many 1.7 nm clusters survive to the 3 nm NMASS cutoff and the UHSAS range, and how fast the new mode moves through the SABRE bins.
3. With P held fixed, a wrong P would be absorbed into a biased J.

**Design decision:** estimate J and P together. J is an input applied directly, not computed from H₂SO₄. P is a second fitted parameter. Its prior mean is the default OH chemistry, P = k₁·[OH]·[SO₂] (see Cost function). Cluster mass still comes out of the gas phase, so the sulfur budget closes. P is not tied to J by a fixed ratio.

**How the data separate J and P:** J mainly sets how many new particles appear. P mainly sets how fast the new mode grows and how many particles reach the higher NMASS cutoffs and the UHSAS range. Hourly size distributions over time (NMASS 3/8/12/27/53 nm plus the 20-per-decade SABRE dN/dlogDp) constrain both. If the fit still needs J > P/28 at the P the growth implies, the model's nucleation assumptions are wrong (cluster size, organics). It is a finding, not something to fit away.

## Implementation

### 1. Forward model with free parameters: `sensitivities/dunne_nuc/inverse_j.py` (new)

`make_inverse_runner(xk, nsteps, window_steps, ...)` → `run(theta, Nk, Mk, Gc)`:
- `theta = (logJ[w], logP[w])`: piecewise-constant per time window `w`, hourly by default to match the SABRE hourly outputs. Log-space keeps both positive and puts J's many decades on an even footing.
- Each step:
  1. **SO₂ → H₂SO₄ at the fitted rate P, without OH.** Move `P[w]·dt` (molecules) from `Gc[SRTSO2]` to `Gc[SRTSO4]`. Convert with MW_H2SO4/MW_SO2, as `so2_oxidation_step` does, so sulfur is conserved. The OH chemistry step is skipped. SO₂ stays in the state and runs down as it is used.
     - If SO₂ would go negative, clamp the conversion to the SO₂ left and flag the window, the same way the nucleation clamp is handled. P cannot exceed the SO₂ supply.
     - Initial SO₂ is an input (measured, or a prior guess).
     - Outputs per window: remaining SO₂, which can be compared with a SO₂ measurement where one exists, and the implied OH = P / (k₁(T, p, RH)·[SO₂]) from `calc_k1_so2_oh`. Flag implied OH outside a plausible range (default 1e4–1e8 cm⁻³). It is a check on the fit, not a constraint.
  2. Insert clusters at `J[w]`. Reuse `insert` + `compute_nucleation_substeps` + `mnfix_jax` from `common.make_prescribed_j_runner`. Lift `insert` to module level and share it, so the logic isn't duplicated.
  3. Coagulation + condensation via `make_step([...], ppm_tangent='frozen_shape')`. Frozen-shape is needed because the exact PPM tangent blows up at low J and high growth (prescribed_j.md).
- Every hour, emit the observation operator. Reuse `sabre_bins.rebin_to_sabre` (UHSAS/SABRE dN/dlogDp) and `sabre_bins.nmass_cumulative` (NMASS channels), as `run_map.py` already does.
- Diagnostics: per-window clamp fraction, mean H₂SO₄, J/(P/28), and the Dunne J at the model H₂SO₄ for reference.

### 2. Cost function

Misfit in log space, so 8% relative error is the natural weight:
- `r = (log(y_mod + floor) − log(y_obs + floor)) / σ`, with σ = `SABRE_NUMBER_REL_ERR` (0.08) combined with a counting floor for nearly empty bins, so empty UHSAS/SABRE bins do not dominate the fit.
- Selectable observation sets: `nmass`, `sabre` (dN/dlogDp, size range set by bin edges), `both`. These are used for the identifiability tests.
- **logJ prior:** Gaussian and broad (σ ≈ 1–2 decades).
- **logP prior comes from the default OH chemistry (design decision):** for each window,
  - `P_prior[w] = k₁(T, p, RH)·[OH]_default·[SO₂]_w`
    - k₁ from `calc_k1_so2_oh`.
    - [OH]_default = `common.OH_CONC` (1e6 cm⁻³), or the diurnal OH option of `so2_chemistry`.
    - [SO₂]_w = the model's SO₂ at the start of the window. P_prior therefore drops as fitted P uses up SO₂, and it depends on θ through earlier windows, which enters the Jacobian.
  - The prior is `logP ~ N(log P_prior, σ_P)`. σ_P defaults to about 0.5 decade (`--sigma-logp`) to reflect OH uncertainty: titration by SO₂ at high SO₂, and diurnal and latitudinal variation.
  - Report `log(P/P_prior)` per window. This is the same as implied OH / default OH, and shows where the data push the chemistry.
  - Option `--p-mode oh` (σ_P → 0: P fixed to k₁·OH·SO₂, one parameter per window). This is the earlier prescribed-J setup, kept for comparison.
- A first-difference smoothness penalty across windows for each of logJ and logP.

### 3. Optimizer and uncertainty

- There are few parameters (2 × 24 = 48 for 24 h at hourly windows), so use the Jacobian in forward mode, `jax.jacfwd` (≡ vmap over 48 `jvp`s, the same machinery prescribed_j uses), plus Levenberg–Marquardt / Gauss–Newton in log space. Write it in about 60 lines of JAX/numpy. No new dependency.
- Posterior covariance `(JᵀWJ + C_prior⁻¹)⁻¹`. Report σ(logJ), σ(logP) and the J–P correlation per window. A correlation near ±1 means the data cannot separate them.
- Clamp handling: the gradient with respect to J is 0 when clamped, but the gradient with respect to P is positive. So the optimizer can still raise P to lift the ceiling. Flag the windows where the clamp fires in the final solution. Check the converged solution with FD (±2% per parameter, a few windows) as prescribed_j does. Fail loudly on non-finite values, per CLAUDE.md.

### 4. Driver/CLI

`python -m sensitivities.dunne_nuc.inverse_j` with `--twin` (synthetic test), `--obs PATH` (real SABRE data, later), `--obs-set {nmass,sabre,both}`, `--window-h`, `--grids 40`, `--smoke`. Results go to `sensitivities/dunne_nuc/results/inverse_j/` (git-ignored like the others).

## Verification (twin experiments, 217 K / 55 hPa Phase 2 conditions, 40 bins)

1. **Recovery:** the truth is the Dunne-scheme run (`make_runner`) at 1, 100 and 1e3 ppbv SO₂. Hourly J_true and P_true are recorded from it. Synthetic observations get 8% log-normal noise. Invert from a prior that is off by ×10 in both J and P. Pass if the truth is within 2σ in ≥ 90% of windows where nucleation is active.
2. **Identifiability:** repeat with `nmass` only, `sabre` only and `both`. Expect a strong J–P correlation with `nmass` only and lower with `both`. This addresses the original question in numbers.
3. **High-J case:** truth with J above the fixed-P ceiling (for example 10× J_ref at 1e3 ppbv, where prescribed_j clamped). Show that the joint inversion recovers it by raising P, and that a J-only inversion with P fixed at the prior fails or biases.
4. **Fixed-P bias test:** a truth run with OH ×3 and ×1/3 the default. Invert with `--p-mode oh` (J only) and with the joint fit, and report the J bias of each. This shows what fitting P buys over the earlier fixed-chemistry setup.
5. **Chemistry consistency:** with P = P_prior at every step, the fitted-P SO₂ → H₂SO₄ path matches `so2_oxidation_step` to within the first-order difference (exp(−k₁·OH·dt) against 1 − k₁·OH·dt). Sulfur (SO₂ + H₂SO₄ + particulate SO₄) is conserved to round-off.
6. **Gradient check:** AD Jacobian vs central FD at the solution for selected windows.
7. `--smoke` (2 h, 2 windows) as a quick test. Add `tests/test_inverse_j.py`: a 2-window twin on a short run recovers J and P within tolerance; the Jacobian is finite.

Run the full twin suite end to end before calling it done (CLAUDE.md benchmark rules). Run times are expected to be tens of minutes: 48 tangents per iteration × ~10 iterations × 1440 steps. If longer, give the user a `run_awake` command.

## Docs

- New `docs/inverse_j.md`: method, parameterization, cost, identifiability results, limitations (constant within a window, fixed cluster size/composition, sharp NMASS cutoffs, assumed SABRE edges, P fitted directly rather than from OH chemistry, so OH is only a diagnostic).
- Cross-link from `docs/prescribed_j.md` (the ceiling section) and add a PROGRESS.md entry. Add the new module to the CLAUDE.md file layout.
