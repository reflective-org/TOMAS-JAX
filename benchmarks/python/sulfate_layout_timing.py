"""Timing of TOMAS_SPECIES=sulfate (ICOMP=3) against the default 44-column layout
for an SO4-only run (nucleation org_frac=0). Each layout runs in its own subprocess
(the layout is fixed at import).

    python -m benchmarks.python.sulfate_layout_timing [--steps 240] [--batch 256] [--reps 5]
"""
import argparse, json, os, subprocess, sys, textwrap

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

WORKER = textwrap.dedent('''
    import sys, json, time
    import numpy as np
    import jax, jax.numpy as jnp
    from tomas_jax.core.config import NBINS, ICOMP, N_GAS_SPECIES, SRTSO4, SRTSO2
    from tomas_jax.solvers.condensation import make_step
    from tomas_jax.physics.nucleation import DEFAULT_NUCLEATION_PARAMS
    a = json.loads(sys.argv[1]); steps, B, reps, coag = a["steps"], a["batch"], a["reps"], a["coag"]
    NUC = DEFAULT_NUCLEATION_PARAMS._replace(org_frac=0.0)
    BOXVOL, DT = 1e12, 60.0
    xk = jnp.asarray(1.4e-22 * 2.0 ** np.arange(NBINS + 1))
    procs = ["so2_chemistry", "nucleation", "coagulation", "condensation"]
    step = make_step(procs, coag_solver=coag, jit=False)
    def init(T, so2, n0):
        i = np.arange(NBINS)
        Nk = jnp.asarray(n0 * BOXVOL * np.exp(-0.5 * ((i - 12) / 4.0) ** 2))
        Mk = jnp.zeros((NBINS, ICOMP)).at[:, SRTSO4].set(Nk * xk[:NBINS])
        Gc = jnp.zeros(N_GAS_SPECIES).at[SRTSO4].set(1e-12).at[SRTSO2].set(so2)
        return Nk, Mk, Gc
    def run1(Nk, Mk, Gc, T, P, rh):
        def body(c, _):
            Nk, Mk, Gc = c
            r = step(Nk, Mk, Gc, xk, T, P, BOXVOL, rh, 1.0, DT, oh_conc=1e6,
                     org_conc=0.0, nh3_conc=0.0, nucl_params=NUC)
            return (r[0], r[1], r[2]), None
        c, _ = jax.lax.scan(body, (Nk, Mk, Gc), None, length=steps)
        return c
    def timeit(f, *args):
        jax.block_until_ready(f(*args))            # compile + warm
        ts = []
        for _ in range(reps):
            t = time.perf_counter(); jax.block_until_ready(f(*args)); ts.append(time.perf_counter() - t)
        return min(ts), float(np.median(ts))
    assert NBINS == 40, NBINS
    out = dict(NBINS=NBINS, ICOMP=ICOMP)
    Nk, Mk, Gc = init(215., 1e-8, 1e4)
    f1 = jax.jit(run1)
    t0 = time.perf_counter(); jax.block_until_ready(f1(Nk, Mk, Gc, 215., 3000., 0.2)); out["compile_single_s"] = time.perf_counter() - t0
    out["single_min_med"] = timeit(f1, Nk, Mk, Gc, 215., 3000., 0.2)
    out["single_Ntot"] = float(f1(Nk, Mk, Gc, 215., 3000., 0.2)[0].sum())
    rng = np.random.default_rng(0)
    Ts = jnp.asarray(rng.uniform(205, 230, B)); Ps = jnp.asarray(rng.uniform(1500, 5000, B))
    RH = jnp.asarray(rng.uniform(0.05, 0.5, B)); so2 = rng.uniform(-10, -6, B)
    st = [init(float(T), float(10 ** s), 1e4) for T, s in zip(Ts, so2)]
    NK = jnp.stack([s[0] for s in st]); MK = jnp.stack([s[1] for s in st]); GC = jnp.stack([s[2] for s in st])
    fb = jax.jit(jax.vmap(run1))
    out["batch"] = B
    out["batch_min_med"] = timeit(fb, NK, MK, GC, Ts, Ps, RH)
    print("RESULT" + json.dumps(out))
''')

def run(layout, args):
    env = dict(os.environ, JAX_PLATFORMS="cpu", PYTHONPATH=ROOT)
    env.pop("TOMAS_SPECIES", None)
    if layout == "sulfate":
        env["TOMAS_SPECIES"] = "sulfate"
    p = subprocess.run([sys.executable, "-c", WORKER, json.dumps(vars(args))], env=env, cwd=ROOT,
                       capture_output=True, text=True)
    if p.returncode:
        raise RuntimeError(p.stderr[-3000:])
    return json.loads([l for l in p.stdout.splitlines() if l.startswith("RESULT")][-1][6:])

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", type=int, default=240)
    ap.add_argument("--batch", type=int, default=256)
    ap.add_argument("--reps", type=int, default=5)
    ap.add_argument("--coag", default="euler_fixed")
    args = ap.parse_args()
    res = {l: run(l, args) for l in ("default", "sulfate")}
    for l, r in res.items():
        print(f"{l:8s} ICOMP={r['ICOMP']:2d} compile={r['compile_single_s']:.1f}s "
              f"single min/med={r['single_min_med'][0]:.3f}/{r['single_min_med'][1]:.3f}s "
              f"batch{r['batch']} min/med={r['batch_min_med'][0]:.3f}/{r['batch_min_med'][1]:.3f}s Ntot={r['single_Ntot']:.6e}")
    d, s = res["default"], res["sulfate"]
    print(f"speed-up single {d['single_min_med'][0]/s['single_min_med'][0]:.2f}x, "
          f"batch {d['batch_min_med'][0]/s['batch_min_med'][0]:.2f}x")
