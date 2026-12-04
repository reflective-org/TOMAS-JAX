# Van der Waals Coagulation Enhancement

Opt-in enhancement of the Brownian coagulation kernel by van der Waals (vdW)
attraction between particles, after Chan & Mozurkewich (2001), using their
fits (Eqs. 29-31) to the Sceats (1989) theory. Everything Sceats-derived here
(the fits, and the transition interpolation of Eqs. 25-28 used for the paper
curve in the benchmark) is taken from Chan & Mozurkewich; Sceats (1989) was not
consulted directly. The default form, `chan2001`, is the paper's whole kernel:
Sceats' transition formula (Eqs. 25-28) with the usual Cunningham slip
correction, so it reproduces the paper's fitted curve. Default off:
`coag_hamaker=None` leaves every code path bit-identical to the Fortran-parity
hard-sphere kernel.

## Equations

Hamaker constant A [J] (`HAMAKER_H2SO4` = 6.4e-20 J = 6.4e-13 erg, H2SO4/H2O).
For a bin pair with particle diameters Dp_i, Dp_j:

    A' = A/(kT) * 4 Dp_i Dp_j / (Dp_i + Dp_j)^2
    x  = ln(1 + A')
    E0   = 1 + a1 x + a3 x^3                                      (continuum)
    Einf = 1 + sqrt(A'/3)/(1 + b0 sqrt(A')) + b1 x + b3 x^3       (free molecular)

a1 = 0.0757, a3 = 0.0015, b0 = 0.0151, b1 = -0.186, b3 = -0.0163
(`VDW_A1`, `VDW_A3`, `VDW_B0`, `VDW_B1`, `VDW_B3`). E0 = Einf = 1 at A = 0.
At A' = 16 the code gives E0 = 1.2486, Einf = 2.2802 (paper: about 1.25, 2.27).

Two forms (`coag_vdw_form`, static):

**`'chan2001'` (default): the paper's kernel.** With R = (Dp_i + Dp_j)/2,
c_ij = sqrt(c_i^2 + c_j^2) and D_ij = D_i + D_j:

    K_K = pi R^2 c_ij Einf                 (free molecular, 2x Eq. 25)
    K_D = 4 pi R D_ij E0                   (continuum, 2x Eq. 26)
    t   = K_K / (2 K_D)                    (Eq. 28)
    K   = K_K (sqrt(1 + t^2) - t)          (Eq. 27; coded as K_K/(sqrt(1+t^2)+t))

The paper writes k "as for coagulation between identical particles", half the
pair kernel TOMAS uses, so K_K and K_D are twice Eqs. 25-26 (t is unchanged).
D is the Stokes-Einstein diffusivity with the usual Cunningham correction,
Cc = 1 + Kn (1.257 + 0.4 exp(-1.1/Kn)), Kn = 2 mfp/Dp (Seinfeld & Pandis 2016
Eq. 9.34; `CC_A`, `CC_B`, `CC_C`, `calc_cunningham_diffusivity`). The paper does
not name its slip correction; this one reproduces its Fig. 5 curves. Air
viscosity and mean free path are TOMAS's (`calc_air_properties`, the multicoag.f
power law, within 0.5% of Sutherland). The diffusivity passed in (`Dk`,
Phillips 1975 slip, as in Fortran) is not used. Limits: E0 K_D (continuum) and
Einf K_K (free molecular). `pres` is required (`calc_coagulation_kernel(...,
pres=)`; the solvers pass it).

**`'carma-vdw'`: CARMA's substitution in the TOMAS kernel.** TOMAS's Dahneke form
K = 2 pi (Dp_i + Dp_j) D_ij beta(Kn), beta = (1 + Kn)/(1 + 2 Kn (1 + Kn)),
Kn = 4 D_ij/(c_ij (Dp_i + Dp_j)), with the thermal speed scaled by Einf/E0
(Kn -> Kn E0/Einf) and no E0 factor. Limits: K_D (continuum, unenhanced) and
(Einf/E0) K_FM. Uses TOMAS's own diffusivity, so `coag_hamaker=0.0` is TOMAS's
hard-sphere kernel.

Switching `chan2001` on therefore also changes the hard-sphere part of the
kernel: on the 40-bin grid the paper's hard-sphere kernel is 0.96-1.18x TOMAS's
at 298 K / 1 atm (largest for ~190 nm pairs) and 0.96-1.14x at 217 K / 55 hPa.

The enhancement is applied to every bin pair (TOMAS has one internally mixed
population), unlike CARMA's per-group `is_sulfate` mask.

### Why two forms

CARMA Fortran (ESCOMP/CARMA_base `setupckern.F90`, lines 268-290) comments
"set cstick to Einf/Eo, then multiply cbr kernel by Eo" but never multiplies by
Eo; carma-jax (commit a2dc083, `setup_ckern.py`) reproduces this. The
`'carma-vdw'` form is that behaviour (continuum limit unenhanced) in TOMAS's
kernel; `'chan2001'` is the paper's kernel. In the free-molecular limit the
two enhancements differ by exactly E0. Use `'chan2001'` unless comparing with
CARMA.

## Usage

```python
from tomas_jax.physics.coagulation_kernel import HAMAKER_H2SO4
step = make_step([...'coagulation'...], coag_vdw_form='chan2001')   # static factory arg
state = step(state, dt, ..., coag_hamaker=HAMAKER_H2SO4)          # traced step kwarg
```

- `coag_hamaker=None` (default): hard spheres, bit-identical.
- `coag_hamaker` is a runtime kwarg like `coag_kernel_scale`: a new value does
  not recompile; a Python float or 0-d array (per cell under `vmap`) is accepted.
- All three `coag_solver`s take it (`coag_euler_step`, `euler_step`,
  `heun_step`, also `diffrax_step`). `calc_coagulation_kernel(..., temp, hamaker,
  vdw_form, pres=)` and `calc_single_kernel_element` take `temp` (required with
  `hamaker`) and `pres` (required with `'chan2001'`).
- `check_coag_hamaker` raises for a concrete value that is negative or
  non-finite. The jitted default-layout `make_step` step receives it traced,
  so it cannot check; call the solver functions directly to get the ValueError.
- `coag_hamaker=0.0`: with `'carma-vdw'` it equals `None` to round-off (1e-12
  `euler_fixed`, 1e-9 adaptive solvers); with `'chan2001'` it is the paper's
  hard-sphere kernel, a different kernel from `None` (see above).

Enhancement for equal pairs, each form against its own hard spheres, from the
smallest TOMAS bin (Dp = 2.31 nm) to Dp = 1 um (pure sulfate, 1770 kg/m3):

| Condition | `chan2001` | CARMA-JAX |
|---|---|---|
| 298 K / 101325 Pa | 2.25 -> 1.25 | 1.82 -> 1.03 |
| 217 K / 5500 Pa | 2.43 -> 1.30 | 1.90 -> 1.10 |

CARMA-JAX is carma-jax's `setup_ckern_jit` as retrieved (sqrt(2) in the Fuchs
delta, no E0 factor) against its own hard spheres, at the same two diameters.

Against TOMAS's hard-sphere kernel (`None`), `chan2001` is 1.03-2.23x at 298 K
and 1.06-2.42x at 217 K over all pairs.

Mass closes with `return_overflow` to < 1e-8 as before; enhancement only
rescales kernels.

## Validation

- `tests/test_coag_vdw.py` (49 tests): paper values (E at A' = 16 within 2%,
  E = 1 at A = 0); `chan2001` against an independent numpy transcription of
  Eqs. 25-31 (unequal pairs, 3 T/P cases, hamaker = H and 0, rtol 1e-11);
  kernel limits in the continuum and free-molecular regimes; 49-127 nm
  equal-pair enhancement in the paper's 1.30-1.58 (+-0.01); bit-identical
  default; `'carma-vdw'` at zero Hamaker; no retrace, vmap, mass closure, tangent
  against central FD, argument errors.
- `tests/test_coag_vdw_carma_jax.py` (8 cases, skips without carma-jax):
  ratios K_vdw/K_hs of carma-jax (`setup_ckern_jit`, `use_vw`, vf = 0 so gravity
  drops out) against TOMAS `'carma-vdw'`, same radii, mass, density, T, P. Also
  `chan2001` (against its own hard spheres) / (carma-jax ratio x E0): within
  0.030 (298 K) and 0.0031 (217 K) of 1 in the free-molecular bins 0-5, where
  the only difference is CARMA's missing E0; 0.874-0.999 over the grid. Measured
  max |difference|: 298 K 0.209 (bins 0-5 0.038); 217 K 0.236 (bins 0-5
  0.0004). Tolerances: overall 0.25 (298 K) / 0.28 (217 K); bins 0-5 0.06 /
  1e-3; hard-sphere shape within 1% for bins 0-5. Max ratios agree to < 0.01
  (1.819 vs 1.817, 1.896 vs 1.896). The pairwise shape differs in the transition
  regime (Dp ~ 10-400 nm) because carma-jax uses a Fuchs transition form
  (with a sqrt(2) on the whole bracket in `delt_p`, making its hard-sphere
  Brownian kernel up to 1.6x TOMAS's for equal 15 um pairs; not checked against
  the Fortran). The reduced Hamaker constant is the same in all three codes:
  the paper's Eq. 31 is A' = A/(kT) 4 a_i a_j/(a_i+a_j)^2 with particle radii,
  carma-jax uses the radii form, and TOMAS's diameter form
  4 Dp_i Dp_j/(Dp_i+Dp_j)^2 (`calc_vdw_enhancement`) is the same ratio, so they
  agree for unequal pairs too. The carma-jax difference is only the
  transition-regime hard-sphere form.
- `benchmarks/python/coag_vdw_validation_v2.py` (same inputs and checks as
  `coag_vdw_validation.py`; outputs `*_v2.png`, `coag_vdw_curves_v2.npz`): panel
  (b) divides `chan2001` by its own hard-sphere kernel (A = 0), not by
  `coag_hamaker=None`, and shows CARMA-JAX as retrieved (sqrt(2), no E0)
  against its own hard spheres.
- `benchmarks/python/coag_vdw_validation.py` (`uv sync --extra dev --extra
  validation`) writes `benchmarks/results/coag_vdw/coag_vdw_validation.png` and
  `coag_vdw_curves.npz`. Panel (a): Chan & Mozurkewich Fig. 5 (equal H2SO4/H2O
  particles, 298 K, 1 atm, r = 20-65 nm; 29 digitized points, approximate:
  +-0.01 in k, +-0.05 nm in r, symmetric error bars assumed). The paper's k is
  half the standard pair kernel (Eq. 26, 25), so paper k = TOMAS K/2. The
  figure compares the data and the paper's fit with TOMAS `chan2001`, CARMA-JAX
  as retrieved and TOMAS hard spheres (`coag_hamaker=None`). Panel (b): K /
  K(`coag_hamaker=None`) vs diameter 1.7 nm - 1 um for `chan2001` and CARMA-JAX
  (its kernel over TOMAS's hard-sphere kernel), equal pairs
  and 1.7 nm + D, at 298 K / 1013 hPa and 217 K / 55 hPa. Against `None`,
  `chan2001` includes its change of hard-sphere kernel (the shoulder at
  100-300 nm at 298 K is the Sceats/Cunningham kernel being up to 1.18x
  TOMAS's there). The carma-jax and other hard-sphere comparisons below are
  printed and saved in the NPZ, not plotted.
  - TOMAS `chan2001` / the paper curve (re-implemented from Eqs. 25-31, rho =
    1640 kg/m3 for 72.5 wt%): 0.999-1.000 over 20-65 nm; the 0.1% is TOMAS's
    viscosity power law. The script asserts 0.995-1.002.
  - Enhancement vs own hard spheres over r = 24.5-63.5 nm (paper 1.30-1.58):
    paper formula 1.580-1.301, TOMAS `chan2001` 1.580-1.301, CARMA-JAX as
    retrieved 1.418-1.166.
  - chi2/N vs the 29 digitized points: paper Sceats + vdW 1.20, TOMAS
    `chan2001` 1.20, CARMA-JAX as retrieved (A = 6.4e-20 J) 2.34, TOMAS hard sphere
    12.65.
  - The re-implemented paper curves sit up to 10% from the lines as drawn in
    Fig. 5 (Fuchs 0.988 / 0.615 against ~0.90 / ~0.65 at r = 20 / 65 nm;
    Sceats + vdW 1.729 / 0.884 against ~1.75 / ~0.92), so a few % of the
    residuals come from the figure, not the model.
  - Panel (b) plots carma-jax's Brownian kernel with the sqrt(2) in front of
    its Fuchs delta removed (`_carma_brownian(..., sqrt2=False)`, the Jacobson
    2005 Eq. 15.34 form). The transcription with the sqrt(2) kept matches
    `setup_ckern_jit` to 8e-16 (asserted, 1e-10); the NPZ keeps the
    with-sqrt(2) ratios as `b_*_carmajax_sqrt2_*`. Removing the sqrt(2) lowers
    carma-jax's enhancement ratio by up to 6-7% for equal pairs (0.938 at
    298 K, 0.934 at 217 K) and up to 2% for 1.7 nm + D pairs.
  - TOMAS `carma-vdw` / carma-jax without sqrt(2): 0.91-1.00 for equal pairs
    (0.86-1.00 with it) and 0.96-1.00 (298 K) / 0.99-1.00 (217 K) for 1.7 nm
    + D pairs; what remains is the Dahneke vs Fuchs transition form.
    `tests/test_coag_vdw_carma_jax.py` still compares against carma-jax as
    released (with the sqrt(2)).
  - vdW off (hard spheres), absolute kernels, panel (a) and row (c), same
    particles in both codes. At 298 K / 1 atm, r = 20 / 65 nm (k = K/2,
    1e-9 cm3/s): carma-jax without sqrt(2) 0.994 / 0.622, which is our Fuchs
    re-implementation (0.988 / 0.615); with sqrt(2) 1.135 / 0.867, above both
    hard-sphere lines of Fig. 5. Over 1.7 nm - 1 um (row c): TOMAS's
    hard-sphere kernel / carma-jax without sqrt(2) 0.89-1.01 (298 K) and
    0.95-1.01 (217 K); with sqrt(2) 0.54-1.00 and 0.65-1.00. `chan2001` at
    A = 0 / carma-jax without sqrt(2): 0.94-1.11 at both conditions. All agree
    to < 0.5% in the free-molecular limit; the spread is the transition
    formula (Dahneke, Fuchs, Sceats) and the slip correction.
  - carma-jax with vdW on, panel (a), / the paper curve over r = 20-65 nm: as
    released (sqrt(2), no E0) 0.979-1.140; without sqrt(2) 0.776-0.808 (the
    missing E0, 1.25 here); without sqrt(2) and times E0 0.967-1.007 (the
    rest is Fuchs vs Sceats). The released code is near the fit only because
    the sqrt(2) inflates its hard-sphere kernel by about as much as the
    missing E0 takes away, with a different size dependence (2% low at 20 nm,
    14% high at 65 nm).

## Other formulations: Seinfeld & Pandis, Alam, Marlow

Seinfeld & Pandis (Appendix 13.A) do not use the Chan & Mozurkewich fits. As
written out by Jacobson & Seinfeld (2004, Eqs. 7-11) and copied by ION-CAGE
(Svensmark et al. 2020, Eqs. A.4-A.13), their formulation is:

    E(r) = -A/6 [2 a_i a_j/(r^2 - R^2) + 2 a_i a_j/(r^2 - (a_i - a_j)^2)
                 + ln((r^2 - R^2)/(r^2 - (a_i - a_j)^2))]          (Hamaker, unretarded)
    W_k  = -1/(2 R^2 kT) int_R^inf (E' + r E'') exp[-(r E'/2 + E)/kT] r^2 dr   (Marlow 1980)
    W_c  = [R int_R^inf (D_inf/D(r)) exp(E/kT) r^-2 dr]^-1                      (continuum)
    D_inf/D = 1 + 2.6 a_i a_j/R^2 sqrt(a_i a_j/(R (r - R))) + a_i a_j/(R (r - R))  (viscous)
    V    = W_c (1 + Kn_D)/(1 + (W_c/W_k) Kn_D),  Kn_D = 4 D_ij/(c_ij R)         (Alam 1987)

with R = a_i + a_j. V multiplies a Fuchs hard-sphere kernel. Jacobson & Seinfeld
use A/kT = 20-200.

`benchmarks/python/coag_vdw_alam.py` evaluates these integrals: trapezoid in
ln(r/R - 1), the potential in r/R - 1 so contact is exact in float64,
converged to 1e-11. It writes `benchmarks/results/coag_vdw/coag_vdw_alam.png`
and `.npz` and checks:
- W_c without the viscous term equals the Chan & Mozurkewich E(0) fit to 0.76%
  (they state 0.8%). Their E(0) is therefore the plain Hamaker continuum
  enhancement, with no viscous correction.
- W_k = 5.20 at A/kT = 200 (Jacobson & Seinfeld: "up to a factor of five").
  V = 3.66 for two 10 nm particles (Kn_p = 4.5) at A/kT = 200 (they say
  about 3.75).

What it shows:
- **Free-molecular limit.** Marlow's W_k is 1.4-25% above the E(inf) fit
  (16% at A' = 13, 21% at A' = 237). The two theories differ there, not only
  the fit.
- **Viscous term.** It lowers the continuum factor below 1 for A/kT < ~70
  (0.78 at A/kT = 15.6, -> 0 as A -> 0: without attraction the lubrication
  force stops contact). At the paper's A = 6.4e-20 J the S&P/Alam kernel is
  below the Fuchs hard sphere for large particles (0.81 at 1 um, 298 K /
  1 atm) and fits the Fig. 5 data no better than hard spheres (chi2/N 11.9).
- **The Hamaker constant depends on the formulation.** Fitted to the 29
  digitized Fig. 5 points:

  | Formulation | Best A [J] | A/kT | chi2/N |
  |---|---|---|---|
  | `chan2001` | 6.47e-20 | 15.7 | 1.20 |
  | S&P/Alam | 7.7e-19 | 187 | 0.93 |

  The `chan2001` refit recovers the paper's 6.4e-20 J, a check on the
  digitization. A Hamaker constant cannot be moved between the two forms:
  each A is only meaningful inside the formulation it was fitted with.
- **Both fit 49-127 nm, but they diverge at small sizes.** At their own
  best-fit A, the enhancement over each one's hard spheres is:

  | Condition | Smallest particles: `chan2001` | Smallest particles: S&P/Alam | 1 um equal pairs: `chan2001` | 1 um equal pairs: S&P/Alam |
  |---|---|---|---|---|
  | 298 K / 1 atm | 2.26 | 4.96 | 1.25 | 1.22 |
  | 217 K / 55 hPa | 2.43 | 5.57 | 1.30 | 1.38 |

  Across 1.7 nm - 1 um the S&P/Alam / `chan2001` ratio is 0.98-2.2 (298 K)
  and 1.06-2.3 (217 K), largest where both particles are a few nm. The
  Chan & Mozurkewich measurements (Kn_D ~ 0.25-0.9) cannot tell the two apart.
  The free-molecular regime, which sets nucleation-mode self-coagulation,
  is not constrained by any H2SO4/H2O data used here. This is the main
  uncertainty in the vdW enhancement for stratospheric runs.

**Hamaker constants from molecular constants (Hirschfelder et al. 1954).**
S&P cite Hirschfelder, Curtiss & Bird for the molecular constants behind A.
`references/physics/Hirschfelder-*.pdf` is a scan with no text layer; it was
OCR'd and read page by page, and each value below was re-read from the page
image by a second reader. The route is London's pairwise sum,
A = pi^2 C rho_i rho_j, with C the r^-6 coefficient (E = -C/r^6).
`benchmarks/python/hamaker_from_hirschfelder.py` does the arithmetic.

What the book has (printed pages):
- C = 4 eps sigma^6 is the r^-6 coefficient of the LJ potential (Eq. 13.3-39);
  London, like molecules: C = 3/4 alpha^2 h nu0 (Eq. 13.3-15); unlike:
  Eq. 13.3-14/28; Slater-Kirkwood Eq. 13.3-31; combining rules
  C_ab = sqrt(C_aa C_bb) (13.3-29), sigma_ab, eps_ab (3.6-8/9).
- Water has no 6-12 constants (it is not in Table I-A, p. 1110-1113). It has
  Stockmayer constants, eps/k = 380 K, sigma = 2.65 A (Table 3.10-1, p. 214;
  373 K, 2.68 A from Joule-Thomson, Table 3.10-3), and viscosity constants
  with the dipole term, 230.9 K, 2.824 A (Table 8.6-1, p. 599). Table 13.5-1
  (p. 988) gives water alpha = 1.48e-24 cm^3, h nu0 = 18 V and a dispersion
  coefficient of 47e-60 erg cm^6 (= 4.7e-78 J m^6).
- SO2: 252 K, 4.290 A (viscosity, Table I-A); alpha = 37.2e-25 cm^3
  (Table 13.2-3, p. 950).
- Table 13.3-1 (p. 966): the LJ coefficient 4 eps sigma^6 is 1.5-2.5x the
  calculated dispersion coefficient for every gas except H2 and He.
- **Not in the book:** H2SO4 or SO3 (any constant), Hamaker summation over
  volumes, Lifshitz theory for dielectric bodies, a Kirkwood-Muller formula
  as such, effective electron numbers or ionization energies for water or SO2,
  and non-additivity beyond a mention. The only macroscopic result is a
  molecule near a conducting wall (Casimir-Polder, Eq. 13.3-40, p. 967).

Resulting A for liquid water at 298 K (rho = 997 kg/m^3):

| Route | A [J] | A/kT |
|---|---|---|
| 4 eps sigma^6, Stockmayer 380 K, 2.65 A | 7.97e-20 | 19.4 |
| 4 eps sigma^6, Stockmayer (JT) 373 K, 2.68 A | 8.37e-20 | 20.3 |
| 4 eps sigma^6, viscosity 230.9 K, 2.824 A | 7.09e-20 | 17.2 |
| London 3/4 alpha^2 h nu0, book's alpha and 18 V | 5.19e-20 | 12.6 |
| Slater-Kirkwood, n0 = 8 (assumed) | 7.03e-20 | 17.1 |
| Lifshitz water (not from the book) | 3.7e-20 | 9.0 |

For H2SO4/H2O at 60-75 wt% (rho 1.50-1.67 g/cm^3) every number is a proxy
estimate, because the acid is absent: acid treated as water 3.4-4.7e-20 J; SO2
London with water 4.2-4.6e-20 J (SO2 ionization energy 12.3 eV from outside
the book); SO2 LJ with water 1.1-1.2e-19 J. The choice of proxy moves A by
2-5x; a central range is 4e-20 to 1.2e-19 J (A/kT 10-29).

Reading it against the fits:
- The `chan2001` fit, 6.4e-20 J (A/kT 15.7), sits inside the London range for
  water and the mixture proxies. The molecular route supports its order of
  magnitude.
- The S&P/Alam fit, 7.7e-19 J (A/kT 187), is 6-23x above every London
  estimate; nothing in Hirschfelder supports an A that large. Its fit is a
  formulation-dependent refit (above), not a physical Hamaker constant, so
  S&P/Alam with a physical A of ~1e-19 J would give a much weaker enhancement
  than the Chan & Mozurkewich data (the data constrain only Kn_D ~ 0.25-0.9).
- Caveats: pairwise London sums overestimate condensed-phase A (water: 1.4-2.3x
  Lifshitz), and 4 eps sigma^6 overstates the dispersion part (Table 13.3-1;
  the Stockmayer fits also absorb the dipole terms). A magnetic-susceptibility
  route (Eq. 13.3-30) gave 3.4e-19 J but needs chi from outside the book and was
  discarded.

**S&P/Alam at the physical A values** (`benchmarks/python/coag_vdw_alam_physical.py`,
equal pairs; V = enhancement over its own Fuchs hard sphere):

| A [J] (A/kT at 298 K) | chi2/N, Fig. 5 | V at 1.7 nm / 10 nm / 1 um, 298 K | same, 217 K / 55 hPa |
|---|---|---|---|
| 3.7e-20 (9.0) | 15.7 | 2.29 / 1.91 / 0.74 | 2.50 / 2.45 / 0.83 |
| 6.4e-20 (15.6) | 11.9 | 2.59 / 2.14 / 0.81 | 2.85 / 2.79 / 0.91 |
| 8e-20 (19.4) | 10.4 | 2.73 / 2.24 / 0.84 | 3.01 / 2.95 / 0.94 |
| 1.2e-19 (29.2) | 7.9 | 3.02 / 2.45 / 0.89 | 3.33 / 3.27 / 1.00 |
| 7.7e-19 (187, refit) | 0.93 | 4.97 / 3.83 / 1.22 | 5.58 / 5.43 / 1.38 |

(Fuchs hard sphere: chi2/N 12.1.) With an A in the molecular range the S&P/Alam
enhancement stays within 0.6-1.37x of `chan2001` at its own A = 6.4e-20 J
(1.7 nm - 1 um), instead of up to 2.3x with the refit, but it fits Fig. 5
no better than hard spheres until A reaches ~1e-19 J. The viscous term puts V
below 1 for micron-size pairs (0.74-0.89 at 298 K). The 7.7e-19 J fit is only
reachable by an A that is 6x above the molecular estimates, so the 2.3x spread
between the formulations at nucleation sizes is a formulation effect
that physical A values mostly remove.

**Size dependence and retardation (Marlow 1980b, 1981).** Marlow (1980b)
replaced the Hamaker potential for water droplets with the Lifshitz potential,
which has frequency-dependent retardation. He found retardation unimportant at
1 nm and dominant at 100 nm, for 1-1000 nm droplets at 0.1-10 atm. Marlow
(1981, Surface Science 106, 529; not accessed, only its citation and the
companion abstracts were read) treats the size effects of this potential on
collision rates. Applying it to H2SO4/H2O would need that mixture's dielectric
data. Chan & Mozurkewich estimated retardation at < 1% for their 49-127 nm
particles.

## Limitations

- No retardation (Casimir-Polder) correction: A is constant with size, which
  overestimates the enhancement for large (> ~100 nm) and strongly unequal pairs.
- One Hamaker constant for every bin and composition (H2SO4/H2O); no
  composition-dependent A for organic, NH4 or dust-containing particles.
- `chan2001` replaces TOMAS's hard-sphere kernel (Phillips slip, Dahneke
  interpolation) with the paper's (usual Cunningham slip, Sceats
  interpolation), which is 0.96-1.18x TOMAS's on the 40-bin grid, so turning
  it on changes more than the vdW factor. With the old TOMAS kernel and the
  enhancement scaled into it, the result sat 8-13% below the paper curve: 2-9%
  from the Phillips diffusivity, 2-7% from the Dahneke vs Sceats hard-sphere
  interpolation, and -4% to +2% from the enhancement itself.
- `'carma-vdw'` reproduces CARMA's enhancement only qualitatively (ratio shape
  differs by up to 0.24 in the transition regime; see Validation).
- Only the coagulation kernel changes; the condensation sink, gas sub-step
  criterion and nucleation are unaffected.
- Tangents: derivatives with respect to `coag_hamaker` are in units per Joule
  (dN/dA ~ 1e26 at the default); differentiate with respect to a multiplier,
  `coag_hamaker = m * HAMAKER_H2SO4`. At exactly A = 0 the tangent is finite but
  not the one-sided derivative (the double-where sets the infinite sqrt(A')
  slope to 0; about +1e31 with the wrong sign). The true slope at A = 0 is
  infinite (E_inf has a sqrt(A') term), so the derivative there is not usable;
  start gradient fits from a positive value. Away from 0 tangents match FD
  (rtol 1e-5).
- Only `make_step`, `euler_step`, `heun_step`, `coag_euler_step` and
  `diffrax_step` take `coag_hamaker`. The scan-fused legacy cores
  (`_combined_step_core`, `_full_step_core`, `run_full_scan`, `full_step_jax`),
  the legacy `solvers/coagulation_jax.py` step and `utils/diagnostics.py` call
  the kernel without it and always use hard spheres (same as
  `coag_kernel_scale`).
- Gradients stay blind to the sub-step counts of the adaptive solvers, as for
  every `make_step` AD.
