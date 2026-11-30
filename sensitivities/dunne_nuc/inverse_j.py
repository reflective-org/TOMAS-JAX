"""Inverse model: estimate J and the H2SO4 production rate P from size distributions.

Forward model (make_inverse_runner): per time window w, clusters are inserted
at a constant J[w] [cm-3 s-1] (the nucleation scheme is bypassed) and SO2 is
converted to H2SO4 at a constant rate P[w] [molec cm-3 s-1] (the OH chemistry
is bypassed). Coagulation and condensation follow (frozen-shape PPM tangent).
Hourly outputs are the SABRE dN/dlogDp and the NMASS channels.

Parameters theta = (ln J[w], ln P[w]); with p_mode='oh' only ln J (P from the
default OH chemistry through so2_oxidation_step). The cost is a log-space
misfit plus priors (ln J: broad Gaussian; ln P: centred on k1*[OH]*[SO2] at
the start of the window, a function of theta through the SO2 budget) and a
first-difference smoothness penalty. Levenberg-Marquardt on the forward-mode
Jacobian; posterior covariance (J'J)^-1 of the stacked residuals.

Usage::

    python -m sensitivities.dunne_nuc.inverse_j --smoke
    python -m sensitivities.dunne_nuc.inverse_j --twin --so2 100 --obs-set both
    python -m sensitivities.dunne_nuc.inverse_j --checks      # items 5 and 6
    python -m sensitivities.dunne_nuc.inverse_j --suite       # twin suite 1-4
"""
import os
import time
import json
import argparse

import numpy as np
import jax
import jax.numpy as jnp

from tomas_jax.core.config import (ICOMP_NODIAG, SRTSO4, SRTSO2, MW_H2SO4,
                                   MW_SO2, AVOGADRO)
from tomas_jax.core.mnfix_jax import mnfix_jax
from tomas_jax.physics import nucleation as nuc
from tomas_jax.physics.so2_chemistry import calc_k1_so2_oh
from tomas_jax.solvers.condensation import make_step
from .common import (STRAT, BOXVOL, OH_CONC, DT, NUC_PARAMS, SPARSE_DENSITY,
                     WATER_SCHEME, lognormal_state, make_runner,
                     make_prescribed_j_runner, insert_clusters, ppbv_to_molec)
from .run_map import GRIDS, dt_for
from .sabre_bins import (rebin_to_sabre, nmass_cumulative, SABRE_EDGES_M,
                         SABRE_NUMBER_REL_ERR)

RESULTS = os.path.join(os.path.dirname(__file__), 'results')
OUTDIR = os.path.join(RESULTS, 'inverse_j')
LN10 = np.log(10.0)
OH_RANGE = (1e4, 1e8)          # plausible OH [cm-3] for the implied-OH check
COUNT_FLOOR = 1e-3             # [cm-3] absolute error floor for empty bins


def molec_to_kg(c, boxvol=BOXVOL, mw=MW_SO2):
    return c * boxvol * (mw / 1000.0) / AVOGADRO


def kg_to_molec(m, boxvol=BOXVOL, mw=MW_SO2):
    return m / boxvol * 1000.0 / mw * AVOGADRO


def so2_to_h2so4(Gc, P, dt, boxvol=BOXVOL):
    """Convert P*dt molecules/cm3 of SO2 to H2SO4 (sulfur conserved).

    Clamped to the SO2 left. Returns Gc, clamped (True when SO2 limited it).
    """
    want = P * dt
    have = kg_to_molec(Gc[SRTSO2], boxvol)
    d_kg = molec_to_kg(jnp.minimum(want, have), boxvol)
    Gc = Gc.at[SRTSO2].add(-d_kg).at[SRTSO4].add(d_kg * (MW_H2SO4 / MW_SO2))
    return Gc, want > have


def make_inverse_runner(xk, nsteps, window_steps, obs_steps=None, cond=STRAT,
                        boxvol=BOXVOL, dt=DT, oh_conc=OH_CONC, p_mode='fit',
                        max_nuc_substeps=20, max_nucleation_frac=0.5,
                        sparse_density=SPARSE_DENSITY, water_scheme=WATER_SCHEME,
                        params=NUC_PARAMS, fion=10.0, ppm_tangent='frozen_shape',
                        return_state=False):
    """Build run(theta, Nk, Mk, Gc) -> (ys, aux) [+ final (Nk, Mk, Gc) if return_state].

    theta = concat(lnJ[W], lnP[W]) for p_mode='fit', lnJ[W] for 'oh'
    (W = nsteps // window_steps). ys: per observation (every obs_steps steps,
    default window_steps), dict(dndlog, nmass). aux: per window, dict(so2_start,
    so2_end, h2so4, J_scheme, frac_clamp, frac_so2_clamp, max_sub) with
    so2_* [molec cm-3] and h2so4 [molec cm-3] means over the window.
    """
    obs_steps = obs_steps or window_steps
    if nsteps % window_steps or window_steps % obs_steps:
        raise ValueError("nsteps, window_steps, obs_steps must nest")
    W, nobs = nsteps // window_steps, window_steps // obs_steps
    temp, pres, rh, alpha = (cond[k] for k in ('temp', 'pres', 'rh', 'alpha'))
    chem = make_step(['so2_chemistry'], jit=False)
    rest = make_step(['coagulation', 'condensation'], cond_method='ppm_jit',
                     sparse_density=sparse_density, water_scheme=water_scheme,
                     ppm_tangent=ppm_tangent, jit=False)
    mnuc = nuc._cluster_mass(params)

    def step(carry, J, P):
        Nk, Mk, Gc = carry
        if p_mode == 'fit':
            Gc, cl_so2 = so2_to_h2so4(Gc, P, dt, boxvol)
        else:
            Nk, Mk, Gc = chem(Nk, Mk, Gc, xk, temp, pres, boxvol, rh, alpha,
                              dt, oh_conc=oh_conc)
            cl_so2 = False
        J_scheme = nuc.ricco_dunne_nucleation_rate(
            Gc, temp, pres, boxvol, 0.0, 0.0, fion, params=params)
        n_sub = nuc.compute_nucleation_substeps(
            J, boxvol, dt, jnp.sum(Nk), max_nucleation_frac, max_nuc_substeps)

        def nuc_body(i, c):
            Nk_s, Mk_s, Gc_s, cl = c
            Nk_s, Mk_s, Gc_s, cl_s = insert_clusters(
                Nk_s, Mk_s, Gc_s, J, dt / n_sub, boxvol, mnuc, params.org_frac)
            Nk_s, Mk_s = mnfix_jax(Nk_s, Mk_s, xk, ICOMP_NODIAG)
            return Nk_s, Mk_s, Gc_s, cl | cl_s

        Nk, Mk, Gc, clamp = jax.lax.fori_loop(0, n_sub, nuc_body,
                                              (Nk, Mk, Gc, False))
        Nk, Mk, Gc = rest(Nk, Mk, Gc, xk, temp, pres, boxvol, rh, alpha, dt)
        d = dict(J=J_scheme, h2so4=kg_to_molec(Gc[SRTSO4], boxvol, MW_H2SO4),
                 clamp=clamp, so2_clamp=cl_so2, n_sub=n_sub)
        return (Nk, Mk, Gc), d

    def run(theta, Nk, Mk, Gc):
        lnJ = theta[:W]
        lnP = theta[W:2 * W] if p_mode == 'fit' else jnp.zeros(W)

        def window(carry, xs):
            lj, lp = xs
            J, P = jnp.exp(lj), jnp.exp(lp)
            so2_start = kg_to_molec(carry[2][SRTSO2], boxvol)

            def obs(c, _):
                c, d = jax.lax.scan(lambda cc, __: step(cc, J, P), c, None,
                                    length=obs_steps)
                Nk, Mk, _g = c
                y = dict(dndlog=rebin_to_sabre(Nk, Mk, xk, boxvol),
                         nmass=nmass_cumulative(Nk, Mk, xk, boxvol))
                return c, (y, d)

            c, (ys, d) = jax.lax.scan(obs, carry, None, length=nobs)
            aux = dict(so2_start=so2_start,
                       so2_end=kg_to_molec(c[2][SRTSO2], boxvol),
                       h2so4=jnp.mean(d['h2so4']), J_scheme=jnp.mean(d['J']),
                       frac_clamp=jnp.mean(d['clamp']),
                       frac_so2_clamp=jnp.mean(d['so2_clamp']),
                       max_sub=jnp.max(d['n_sub']))
            return c, (ys, aux)

        final, (ys, aux) = jax.lax.scan(window, (Nk, Mk, Gc), (lnJ, lnP))
        ys = jax.tree.map(lambda a: a.reshape(W * nobs, *a.shape[2:]), ys)
        return (ys, aux, final) if return_state else (ys, aux)

    run.W, run.nobs, run.p_mode = W, nobs, p_mode
    return run


# ---------------------------------------------------------------- truth / twin

def make_truth(xk, so2_ppbv, hours, dt, temp=217.0, oh_mult=1.0,
               j_mult=None):
    """Synthetic truth. Hourly y, J_true, P_true [per hour], clamp fraction.

    j_mult=None: the Dunne scheme (make_runner). j_mult=x: constant J = x * (24 h
    mean Dunne J), made with make_prescribed_j_runner (J above the ceiling for
    x large). OH = OH_CONC * oh_mult in both.
    """
    cond = dict(STRAT, temp=temp)
    steps = round(3600.0 / dt)
    Nk0, Mk0, Gc0 = lognormal_state(xk, so2=ppbv_to_molec(so2_ppbv, temp, cond['pres']))

    def sim(runner_hour, J_of_diag):
        def hour(carry, _):
            Nk, Mk, Gc, d = runner_hour(*carry)
            y = dict(dndlog=rebin_to_sabre(Nk, Mk, xk, BOXVOL),
                     nmass=nmass_cumulative(Nk, Mk, xk, BOXVOL))
            return (Nk, Mk, Gc), (y, J_of_diag(d), d['so2'][-1], jnp.mean(d['clamp']))
        so2_0 = kg_to_molec(Gc0[SRTSO2])
        _, (ys, J, so2_end, cl) = jax.lax.scan(hour, (Nk0, Mk0, Gc0), None, length=hours)
        so2 = jnp.concatenate([so2_0[None], so2_end])
        return ys, J, (so2[:-1] - so2[1:]) / 3600.0, cl

    dunne = make_runner(xk, steps, cond=cond, dt=dt, oh_conc=OH_CONC * oh_mult,
                        ppm_tangent='frozen_shape')
    f = jax.jit(lambda: sim(lambda N, M, G: dunne(NUC_PARAMS, N, M, G),
                            lambda d: jnp.mean(d['J'])))
    ys, J, P, cl = jax.block_until_ready(f())
    if j_mult is not None:
        Jc = float(jnp.mean(J)) * j_mult
        pj = make_prescribed_j_runner(xk, steps, cond=cond, dt=dt,
                                      oh_conc=OH_CONC * oh_mult,
                                      ppm_tangent='frozen_shape')
        ys, J, P, cl = jax.block_until_ready(jax.jit(
            lambda: sim(lambda N, M, G: pj(Jc, N, M, G),
                        lambda d: Jc + 0.0 * jnp.mean(d['J'])))())
    out = dict(y=jax.tree.map(np.asarray, ys), J=np.asarray(J), P=np.asarray(P),
               frac_clamp=np.asarray(cl), so2_0=float(kg_to_molec(Gc0[SRTSO2])))
    for k in ('J', 'P'):
        if not np.all(np.isfinite(out[k])):
            raise RuntimeError(f"truth: non-finite {k}")
    return out, (Nk0, Mk0, Gc0)


def add_noise(y, rng, rel=SABRE_NUMBER_REL_ERR):
    """Log-normal noise (sigma = rel in ln) on every observation."""
    return {k: v * np.exp(rel * rng.standard_normal(v.shape)) for k, v in y.items()}


# ------------------------------------------------------------------------ cost

def obs_selection(obs_set, sabre_range_nm=None):
    """Index arrays into nmass (5) and dndlog (63) for an observation set."""
    nm = np.arange(5) if obs_set in ('nmass', 'both') else np.array([], int)
    sb = np.arange(len(SABRE_EDGES_M) - 1)
    if sabre_range_nm is not None:
        lo, hi = (x * 1e-9 for x in sabre_range_nm)
        sb = sb[(SABRE_EDGES_M[:-1] >= lo * (1 - 1e-9)) & (SABRE_EDGES_M[1:] <= hi * (1 + 1e-9))]
    if obs_set not in ('sabre', 'both'):
        sb = np.array([], int)
    if len(nm) + len(sb) == 0:
        raise ValueError(f"obs_set={obs_set}: no observations selected")
    return nm, sb


def make_cost(run, Nk0, Mk0, Gc0, y_obs, sel, k1_oh, sigma_j=1.5, sigma_p=0.5,
              sigma_smooth=1.0, lnJ_prior=0.0, floor=COUNT_FLOOR,
              rel=SABRE_NUMBER_REL_ERR):
    """f(theta) -> (r, (r, aux)); r = stacked weighted residuals.

    sigma_* in decades (sigma_p, sigma_smooth also decades). k1_oh [s-1] is
    k1 * [OH]; P_prior[w] = k1_oh * SO2 at window start.
    """
    W, pm = run.W, run.p_mode
    nm, sb = sel
    yo = {'nmass': jnp.asarray(y_obs['nmass'])[:, nm],
          'dndlog': jnp.asarray(y_obs['dndlog'])[:, sb]}
    sig = {k: jnp.sqrt(rel ** 2 + (floor / (v + floor)) ** 2) for k, v in yo.items()}

    def f(theta):
        ys, aux = run(theta, Nk0, Mk0, Gc0)
        ym = {'nmass': ys['nmass'][:, nm], 'dndlog': ys['dndlog'][:, sb]}
        r = [((jnp.log(ym[k] + floor) - jnp.log(yo[k] + floor)) / sig[k]).ravel()
             for k in ('nmass', 'dndlog')]
        lnJ = theta[:W]
        r.append((lnJ - lnJ_prior) / (sigma_j * LN10))
        r.append(jnp.diff(lnJ) / (sigma_smooth * LN10))
        if pm == 'fit':
            lnP = theta[W:]
            p_prior = k1_oh * aux['so2_start']
            r.append((lnP - jnp.log(p_prior)) / (sigma_p * LN10))
            r.append(jnp.diff(lnP) / (sigma_smooth * LN10))
        r = jnp.concatenate(r)
        return r, (r, aux)
    return f


def lm_fit(f, theta0, maxit=15, lam=1e-2, max_step=LN10, rtol=1e-4, log=print):
    """Levenberg-Marquardt in log parameters on the jacfwd of f. Fails on NaN."""
    jf = jax.jit(jax.jacfwd(f, has_aux=True))
    ff = jax.jit(f)
    th = jnp.asarray(theta0)
    jac, (r, aux) = jf(th)
    cost = 0.5 * float(r @ r)
    hist = [cost]
    for it in range(maxit):
        if not (np.isfinite(cost) and np.all(np.isfinite(jac))):
            raise RuntimeError(f"lm_fit: non-finite cost/Jacobian at iteration {it}")
        A, g = np.asarray(jac.T @ jac), np.asarray(jac.T @ r)
        accepted = False
        for _ in range(12):
            step = -np.linalg.solve(A + lam * np.diag(np.diag(A) + 1e-12), g)
            step = np.clip(step, -max_step, max_step)
            r_try = ff(th + step)[0]
            c_try = 0.5 * float(r_try @ r_try)
            if np.isfinite(c_try) and c_try < cost:
                accepted = True
                break
            lam *= 10.0
        if not accepted:
            log(f"  it {it}: no descent step; stopping at cost {cost:.4g}")
            break
        th, drop = th + step, cost - c_try
        lam = max(lam / 5.0, 1e-8)
        jac, (r, aux) = jf(th)
        cost = 0.5 * float(r @ r)
        hist.append(cost)
        log(f"  it {it}: cost {cost:.5g} (-{drop:.3g}), |step|max {np.abs(step).max():.2f}, lam {lam:.1e}")
        if drop < rtol * cost:
            break
    return np.asarray(th), np.asarray(jac), np.asarray(r), aux, hist


def posterior(jac, W, p_mode):
    """sigma(lnJ), sigma(lnP), corr(lnJ, lnP) per window from (J'J)^-1."""
    cov = np.linalg.inv(jac.T @ jac)
    sd = np.sqrt(np.diag(cov))
    out = dict(sd_lnJ=sd[:W])
    if p_mode == 'fit':
        out['sd_lnP'] = sd[W:2 * W]
        out['corr_JP'] = np.array([cov[w, W + w] / (sd[w] * sd[W + w]) for w in range(W)])
    return out


# ----------------------------------------------------------------------- invert

def invert(truth, state0, xk, hours, dt, window_h=1, obs_set='both',
           sabre_range_nm=None, p_mode='fit', sigma_j=1.5, sigma_p=0.5,
           sigma_smooth=1.0, j_offset=10.0, p_offset=10.0, oh_prior_mult=1.0,
           temp=217.0, seed=0, maxit=40, log=print):
    """Fit one twin case. oh_prior_mult scales the prior OH (default chemistry = 1)."""
    cond = dict(STRAT, temp=temp)
    steps_h = round(3600.0 / dt)
    run = make_inverse_runner(xk, hours * steps_h, window_h * steps_h,
                              obs_steps=steps_h, cond=cond, dt=dt, p_mode=p_mode)
    W = run.W
    y_obs = add_noise(truth['y'], np.random.default_rng(seed))
    k1 = float(calc_k1_so2_oh(cond['temp'], cond['pres'], cond['rh']))
    k1_oh = k1 * OH_CONC * oh_prior_mult
    Jw = truth['J'].reshape(W, window_h).mean(1)
    Pw = truth['P'].reshape(W, window_h).mean(1)
    lnJ0 = np.log(Jw.mean() * j_offset)
    theta0 = np.full(W, lnJ0)
    if p_mode == 'fit':
        theta0 = np.concatenate([theta0, np.full(W, np.log(k1_oh * truth['so2_0'] * p_offset))])
    f = make_cost(run, *state0, y_obs, obs_selection(obs_set, sabre_range_nm), k1_oh,
                  sigma_j, sigma_p, sigma_smooth, lnJ_prior=lnJ0)
    t0 = time.time()
    th, jac, r, aux, hist = lm_fit(f, theta0, maxit=maxit, log=log)
    post = posterior(jac, W, p_mode)
    ys, aux = jax.jit(lambda t: run(t, *state0))(jnp.asarray(th))
    aux = {k: np.asarray(v) for k, v in aux.items()}
    if not all(np.all(np.isfinite(v)) for v in aux.values()):
        raise RuntimeError("non-finite diagnostics in the converged solution")
    J, P = np.exp(th[:W]), (np.exp(th[W:]) if p_mode == 'fit' else None)
    if P is None:                       # oh mode: implied P from the SO2 budget
        P = (aux['so2_start'] - aux['so2_end']) / (3600.0 * window_h)
    oh_impl = P / (k1 * np.maximum(0.5 * (aux['so2_start'] + aux['so2_end']), 1e-30))
    active = Jw > 0.01 * Jw.max()
    z = (th[:W] - np.log(Jw)) / post['sd_lnJ']
    res = dict(theta=th, J=J, P=P, J_true=Jw, P_true=Pw, active=active, z_J=z,
               oh_implied=oh_impl, oh_out_of_range=(oh_impl < OH_RANGE[0]) | (oh_impl > OH_RANGE[1]),
               cost_hist=np.array(hist), seconds=time.time() - t0, **post,
               **{f'aux_{k}': v for k, v in aux.items()})
    if p_mode == 'fit':
        res['z_P'] = (th[W:] - np.log(np.maximum(Pw, 1e-30))) / post['sd_lnP']
    res['frac_J_within_2sigma'] = float(np.mean(np.abs(z[active]) < 2.0))
    res['median_abs_lnJ_err'] = float(np.median(np.abs(th[:W] - np.log(Jw))[active]))
    res['J_over_ceiling'] = J / (P / 28.0)
    res['jac'] = jac
    return res


def summarize(name, res):
    a = res['active']
    s = (f"{name}: J within 2 sigma in {100 * res['frac_J_within_2sigma']:.0f}% of "
         f"{int(a.sum())} active windows; median |ln J err| {res['median_abs_lnJ_err']:.2f}; "
         f"clamp>1% in {int((res['aux_frac_clamp'] > 0.01).sum())} windows; "
         f"implied OH out of range in {int(res['oh_out_of_range'].sum())}; {res['seconds']:.0f} s")
    if 'corr_JP' in res:
        s += f"; median corr(J,P) {np.median(res['corr_JP'][a]):+.2f}"
    return s


def save(name, res):
    os.makedirs(OUTDIR, exist_ok=True)
    np.savez(os.path.join(OUTDIR, f'{name}.npz'), **res)


def run_case(name, so2_ppbv, hours=24, dt=None, truth_kw=None, log=print, **inv_kw):
    dt = dt or dt_for(so2_ppbv)
    xk = GRIDS[40]()
    t0 = time.time()
    truth, state0 = make_truth(xk, so2_ppbv, hours, dt, **(truth_kw or {}))
    log(f"{name}: truth {time.time() - t0:.0f} s, J_true {truth['J'].min():.3g}..{truth['J'].max():.3g}, "
        f"clamp frac max {truth['frac_clamp'].max():.2f}")
    res = invert(truth, state0, xk, hours, dt, log=log, **inv_kw)
    res['so2_ppbv'], res['dt'] = so2_ppbv, dt
    save(name, res)
    log(summarize(name, res))
    return res


# ------------------------------------------------------------------- checks 5/6

def check_chemistry(log=print):
    """5: fitted-P conversion vs so2_oxidation_step; sulfur conserved by the forward model."""
    from tomas_jax.physics.so2_chemistry import so2_oxidation_step
    temp, pres, rh = STRAT['temp'], STRAT['pres'], STRAT['rh']
    xk = GRIDS[40]()
    Nk, Mk, Gc = lognormal_state(xk, so2=ppbv_to_molec(10.0, temp, pres))
    k1 = float(calc_k1_so2_oh(temp, pres, rh))
    so2 = float(kg_to_molec(Gc[SRTSO2]))
    P = k1 * OH_CONC * so2
    Ga = so2_oxidation_step(Gc, temp, pres, BOXVOL, DT, OH_CONC, rh)
    Gb, _ = so2_to_h2so4(Gc, P, DT)
    da, db = float(Gc[SRTSO2] - Ga[SRTSO2]), float(Gc[SRTSO2] - Gb[SRTSO2])
    x = k1 * OH_CONC * DT
    diff = abs(da / db - (1 - np.exp(-x)) / x)
    log(f"check 5a: exp/linear conversion {da / db:.8f}, (1-e^-x)/x {(1 - np.exp(-x)) / x:.8f}, "
        f"diff {diff:.1e}, x = {x:.2e}")
    if diff > 1e-9:
        raise AssertionError("fitted-P conversion differs from so2_oxidation_step beyond first order")
    Gc2, cl = so2_to_h2so4(Gc, 10 * so2 / DT, DT)
    if not bool(cl) or abs(float(kg_to_molec(Gc2[SRTSO2]))) > 1e-6 * so2:
        raise AssertionError("SO2 clamp did not convert exactly the SO2 left")

    def sulfur(Mk_, Gc_):   # H2SO4-equivalent sulfur [kg]
        return (float(Gc_[SRTSO2]) * MW_H2SO4 / MW_SO2 + float(Gc_[SRTSO4])
                + float(jnp.sum(Mk_[:, SRTSO4])))
    run = make_inverse_runner(xk, 120, 60, obs_steps=60, return_state=True)
    th = jnp.array([np.log(1e-4)] * 2 + [np.log(P)] * 2)
    _, aux, (Nk1, Mk1, Gc1) = run(th, Nk, Mk, Gc)
    s0, s1 = sulfur(Mk, Gc), sulfur(Mk1, Gc1)
    log(f"check 5b: sulfur {s0:.8e} -> {s1:.8e} kg, rel change {abs(s1 / s0 - 1):.1e}; "
        f"nucleation clamp frac {float(aux['frac_clamp'].max()):.2f}")
    if abs(s1 / s0 - 1) > 1e-9:
        raise AssertionError("sulfur budget not conserved")


def check_gradient(truth, state0, xk, hours, dt, cols=None, deltas=(0.1, 0.05, 0.02),
                   min_value=1.0, log=print):
    """6: AD (jacfwd) vs central FD (+-delta in ln theta) of ln(y + floor), selected columns.

    Only outputs above min_value [cm-3] are compared. The forward model is not
    smooth at the 1% level (integer nucleation sub-step count, MNFIX bin
    selection, which AD cannot see), so FD at several deltas is reported
    instead of a pass/fail. Returns {column: [relative error per delta]}.
    """
    sh = round(3600.0 / dt)
    run = make_inverse_runner(xk, hours * sh, sh, obs_steps=sh, dt=dt)
    W = run.W
    th = np.concatenate([np.full(W, np.log(truth['J'].mean())),
                         np.full(W, np.log(max(truth['P'].mean(), 1e-30)))])
    leaves = lambda t: jax.tree.leaves(run(t, *state0)[0])
    y0 = np.concatenate([np.asarray(v).ravel() for v in leaves(jnp.asarray(th))])
    m = y0 > min_value
    out = lambda t: jnp.concatenate([jnp.log(v + COUNT_FLOOR).ravel() for v in leaves(t)])[m]
    jac = np.asarray(jax.jit(jax.jacfwd(out))(jnp.asarray(th)))
    if not np.all(np.isfinite(jac)):
        raise RuntimeError("check 6: non-finite Jacobian")
    fo = jax.jit(out)
    cols = cols if cols is not None else sorted({0, W - 1, W, 2 * W - 1})
    errs = {}
    for k in cols:
        errs[k] = []
        for d in deltas:
            e = np.zeros_like(th)
            e[k] = d
            fd = np.asarray(fo(jnp.asarray(th + e)) - fo(jnp.asarray(th - e))) / (2 * d)
            errs[k].append(float(np.linalg.norm(jac[:, k] - fd) / max(np.linalg.norm(fd), 1e-300)))
        log(f"check 6: {'lnJ' if k < W else 'lnP'}[{k % W}] |AD| {np.linalg.norm(jac[:, k]):.3g}, "
            f"|AD-FD|/|FD| at delta {deltas}: {['%.2f' % x for x in errs[k]]} ({int(m.sum())} outputs)")
    return errs


# ------------------------------------------------------------------------ CLI

def suite_cases():
    """Verification items 1-4 as (name, so2_ppbv, hours, truth_kw, invert_kw)."""
    c = []
    for so2 in (1.0, 100.0, 1e3):
        c.append((f'recov_so2_{so2:g}', so2, dict(), dict()))
    for o in ('nmass', 'sabre', 'both'):
        c.append((f'ident_{o}', 100.0, dict(), dict(obs_set=o)))
    for pm in ('fit', 'oh'):
        c.append((f'highJ_{pm}', 1e3, dict(j_mult=10.0), dict(p_mode=pm)))
    for m in (3.0, 1.0 / 3.0):
        for pm in ('fit', 'oh'):
            c.append((f'oh{m:.2g}_{pm}', 100.0, dict(oh_mult=m), dict(p_mode=pm)))
    return c


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument('--twin', action='store_true', help='one synthetic twin case')
    ap.add_argument('--obs', help='real SABRE data (not implemented yet)')
    ap.add_argument('--suite', nargs='*', help='twin suite 1-4 (optionally case names)')
    ap.add_argument('--checks', action='store_true', help='verification items 5 and 6')
    ap.add_argument('--smoke', action='store_true', help='2 h, 2 windows')
    ap.add_argument('--obs-set', choices=['nmass', 'sabre', 'both'], default='both')
    ap.add_argument('--sabre-range', type=float, nargs=2, metavar=('LO_NM', 'HI_NM'))
    ap.add_argument('--window-h', type=int, default=1)
    ap.add_argument('--grids', type=int, nargs='+', default=[40])
    ap.add_argument('--so2', type=float, default=100.0, help='ppbv')
    ap.add_argument('--hours', type=int, default=24)
    ap.add_argument('--dt', type=float, help='s (default dt_for(SO2))')
    ap.add_argument('--p-mode', choices=['fit', 'oh'], default='fit')
    ap.add_argument('--sigma-logj', type=float, default=1.5)
    ap.add_argument('--sigma-logp', type=float, default=0.5)
    ap.add_argument('--oh-mult', type=float, default=1.0, help='truth OH / default')
    ap.add_argument('--j-mult', type=float, help='truth: constant J = x * mean Dunne J')
    args = ap.parse_args()
    if args.obs:
        raise NotImplementedError("--obs: reading SABRE files is not implemented; use --twin")
    if args.grids != [40]:
        raise NotImplementedError("only the 40-bin grid is wired up")
    global OUTDIR
    if args.smoke:
        OUTDIR = os.path.join(RESULTS, 'inverse_j_smoke')
        res = run_case('smoke', 10.0, hours=2, dt=60.0, window_h=1, maxit=4)
        assert np.all(np.isfinite(res['jac']))
        return
    if args.checks:
        check_chemistry()
        xk = GRIDS[40]()
        truth, st = make_truth(xk, 10.0, 2, 60.0)
        check_gradient(truth, st, xk, 2, 60.0)
        return
    if args.suite is not None:
        for name, so2, tkw, ikw in suite_cases():
            if args.suite and name not in args.suite:
                continue
            run_case(name, so2, hours=args.hours, truth_kw=tkw, window_h=args.window_h, **ikw)
        return
    if args.twin:
        tkw = dict(oh_mult=args.oh_mult, j_mult=args.j_mult)
        run_case(f'twin_so2_{args.so2:g}', args.so2, hours=args.hours, dt=args.dt,
                 truth_kw=tkw, obs_set=args.obs_set, sabre_range_nm=args.sabre_range,
                 window_h=args.window_h, p_mode=args.p_mode, sigma_j=args.sigma_logj,
                 sigma_p=args.sigma_logp)
        return
    ap.error('choose --twin, --suite, --checks or --smoke')


if __name__ == '__main__':
    main()
