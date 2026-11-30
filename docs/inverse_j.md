# Inverse model: J and H₂SO₄ production from SABRE size distributions

`sensitivities/dunne_nuc/inverse_j.py`. Fits hourly nucleation rate J and H₂SO₄ production rate P to the SABRE NMASS channels and dN/dlogDp, 40 bins, 217 K / 55 hPa. Built on `make_prescribed_j_runner` (`docs/prescribed_j.md`), which cannot go past the ceiling J ≈ P/28 because P is fixed by the OH chemistry.

## When it works and when it does not

Evidence is synthetic twin experiments only (truth from the same forward model, 8% noise, start ×10 off in J and P); nothing has been run on real SABRE data. Details and numbers are in "Twin experiments" below.

| situation | verdict | what to expect |
|---|---|---|
| SO₂ ≥ 100 ppbv, J below the ceiling P/28 | **works** | J to ~10–20% (median \|ln J err\| 0.08–0.12), P to 2–4% |
| SO₂ ≈ 10 ppbv | **partly** | J to a factor ~1.7 (0.52), P to ~15% |
| SO₂ ≈ 1 ppbv | **poor** | J to a factor ~2.4 (0.89), P to a factor ~2 (0.67); few particles reach the sampled sizes |
| True OH differs from the default (×3, ×⅓) | **works with the joint fit** (J ln error 0.09–0.20); **fails with J only** (`--p-mode oh`, 1.5–2.7 = factor 4.6–15) | always fit P unless OH is known |
| NMASS only | **works, wider errors** | J–P correlation −0.80, P error 0.15; SABRE dN/dlogDp supplies most of the J–P separation |
| True J above P/28 (gas clamp fires) | **does not work** | J is not identified, only J ≥ P/28; the fit stays at its start value (19× too high in the test). P is still recovered (1%). Read J_fit/(P_fit/28) ≫ 1 as "lower bound only" |
| Quoted uncertainty | **not trustworthy** | truth within 2σ in 79–88% of windows (target 90%, missed in every case); σ is a lower bound |
| Real SABRE data | **not tested** | `--obs` not implemented; SABRE bin edges assumed, NMASS cutoffs sharp |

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

Results go to `sensitivities/dunne_nuc/results/inverse_j/` (git-ignored). `--obs` (real SABRE files) is not implemented and raises. Tests: `tests/test_inverse_j.py`.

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
- **The 90% criterion is not met in most recovery cases (79–88%).** The median error is small, so the point estimates are good, but the posterior σ is too small: the Gauss–Newton covariance assumes a smooth model, and the forward model is rough at the ~1% level (below). Treat σ(ln J) as a lower bound. The 100% (`nmass`) and 100% (J ×10) results are due to wide σ, not tight constraint.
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
- NMASS channels are sharp cutoffs; SABRE bin edges are assumed (`sabre_bins.py`).
- P is fitted directly; OH is only a diagnostic (implied OH). Constant OH, no SO₂ titration.
- 40 bins only. 1e3 ppbv runs use dt = 2 s and 6 h.
- Runtime: 4–30 min per 24 h case at ≤ 100 ppbv (about 1500 s at 100 ppbv with 4 jobs in parallel on the machine); 10–30 min at 1e3 ppbv for 6 h.
- Real data (`--obs`) is not implemented.
