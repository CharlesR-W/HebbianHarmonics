"""Part I, section 3 ("clusters"): every simulation and exact check behind the section's figures.
Canonical rule only (core.canonical_params: rectified growth, unit gains, no conductance floor). Rebuild from the repo
root (about 1 minute on 3 cores):
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 .venv/bin/python -m hebb.hebb1.clusters_runs

Writes site/data/hebb/clusters/{grid,phase,starts,big,checks}.json. A neuron is "lost" when it has no resolved-live path
to an input at the end of the run, a synapse being live when lambda*w exceeds the final drift (core.classify_synapses).
Its weights are still positive and its mixture is defined and stored; it belongs to no group.
"""
from dataclasses import asdict, replace
from itertools import product
import json
import multiprocessing as mp
import os
from pathlib import Path
import time

import numpy as np

from hebb import core
from hebb.big import common as cm
from hebb.perron2 import parts as pp

OUT = Path(__file__).resolve().parents[2] / 'site/data/hebb/clusters'
BASE = core.canonical_params()
RES, CHECK_EVERY, LIVE_TOL = 1e-7, 10, 1e-6
GRID = {'pair': ([1, 1, 1], [.6, 0, 0]), 'tilt': ([1, 1.6, 1], [.6, 0, 0]), 'tri': ([1, 1, 1], [.6, .3, .45])}
GRID_THETAS = (.15, .35, .55, .75)
PHASE_RHO = [round(-.45 + i * .15, 2) for i in range(10)]
PHASE_THETA = [round(.08 + i * .1, 2) for i in range(8)]
STARTS = {'ind': (np.eye(3), .4), 'pair': (core.cov3([1, 1, 1], [.6, 0, 0]), .5)}
STARTS_N, STARTS_SEEDS = 200, (1, 2, 3, 4, 5)
BIG_N = 200
BIG = {'blocks12': (cm.cov_block([4, 4, 4], .5, .1), (.3,)),
       'hier16': (cm.cov_hier((.8, .5, .25, .05), (2, 2, 2, 2)), (.2, .35, .65)),
       'ring16': (cm.cov_ring(16, 1.5), (.2, .3, .5))}


def r6(x):
    return float(f'{float(x):.6g}')


def solve(state, C, P, max_time=300., record=None):
    """Euler steps of the canonical rule until the projected drift is below RES or max_time. record(n, H) is called
    with the embedding of the weights each step starts from (n = 0, 1, ...)."""
    a, b, mi, mb = state
    limit = round(max_time / P.dt)
    r, H = np.inf, None
    for n in range(1, limit + 1):
        a, b, H = core.step(a, b, mi, mb, C, P, previous_H=H)
        if record:
            record(n - 1, H)
        if n % CHECK_EVERY == 0 or n == limit:
            r = core.stationarity(a, b, mi, mb, C, P)['r']
            if r < RES and n * P.dt > 2.5:
                break
    return (a, b, mi, mb, core.harmonic(a, b, P, previous_H=H)), n, r


def predicted(C, theta):
    return [dict(S=p['S'], h=p['h'], c=p['c'], margin=p['margin'], gap=p['gap'])
            for p in pp.enumerate_fast(C, theta, only_stable=True)]


def assess(state, C, P, r, parts, tol, start):
    """Groups of the resolved neurons (plan R10) against the predicted parts. A group 'sits on' a part when its mean
    mixture is within `tol` (sum of absolute differences) of it; a part is 'empty' when no group sits on it."""
    a, b, mi, mb, H = state
    # neurons whose input moments all start at or below theta (with zero lateral weights at the start): by the lemma of
    # section 2 their mixture stays fixed and no synapse to them ever grows, so they are lost for good
    below0 = (core.harmonic(start[0], start[1], P) @ C).max(1) <= P.theta
    cls = core.classify_synapses(a, b, mi, mb, P, r, tol=LIVE_TOL, previous_H=H)
    H = cls['H']
    unres = np.array(cls['lost_neurons'], int)
    keep = np.ones(len(H), bool); keep[unres] = False
    idx = np.flatnonzero(keep)
    labels = core.clusters_auto(H[idx])['labels'] if len(idx) else np.array([], int)
    A = C - P.theta
    groups = []
    for k in np.unique(labels):
        mem = idx[labels == k]; X = H[mem]; h = X.mean(0)
        kept = (cls['ib'][mem] == 2).mean(0) > .5
        groups.append(dict(n=len(mem), h=h, S=np.flatnonzero(kept).tolist(),
                           diam=float(np.abs(X[:, None] - X).sum(2).max())))
    groups.sort(key=lambda g: -g['n'])
    pred = np.array([q['h'] for q in parts]).reshape(-1, len(C))
    for g in groups:
        d = np.abs(pred - g['h']).sum(1) if len(pred) else np.array([np.inf])
        j = int(d.argmin())
        g['part'] = j if d[j] < tol else None
        g['dist'] = float(d[j])
        g['same_inputs'] = g['part'] is not None and g['S'] == parts[j]['S']
    filled = {g['part'] for g in groups if g['part'] is not None}
    gid = np.full(len(H), -1); gid[idx] = labels if len(idx) else gid[idx]
    iu = np.triu_indices(len(H), 1); live = cls['ii'][iu] == 2
    cross_live = int((live & (gid[iu[0]] != gid[iu[1]])).sum())        # live lateral edges between different groups / lost
    M = np.array([g['h'] for g in groups]).reshape(-1, len(C))
    between = M @ A @ M.T
    cross = float(between[np.triu_indices(len(M), 1)].max()) if len(M) > 1 else None
    no_live = ((cls['ii'] != 2).all(1) & (cls['ib'] != 2).all(1))          # no resolved-live synapse at all
    maxw = np.maximum(a.max(1), b.max(1))                                   # a lost neuron's largest remaining weight
    return dict(
        groups=[dict(n=g['n'], h=[r6(x) for x in g['h']], S=g['S'], part=g['part'], dist=r6(g['dist']),
                     same_inputs=g['same_inputs'], diam=r6(g['diam'])) for g in groups],
        n_below0=int(below0.sum()), lost_below0=int(below0[unres].sum()) if len(unres) else 0,
        max_diam=r6(max([g['diam'] for g in groups], default=0)),
        cross_live=cross_live, n_groups=len(groups), n_on=sum(g['part'] is not None for g in groups), n_parts=len(parts),
        n_empty=len(parts) - len(filled), empty=[j for j in range(len(parts)) if j not in filled],
        n_lost=int(len(unres)), n_no_live=int(no_live.sum()), n_frozen=len(cls['permanently_lost_neurons']),
        lost=unres.tolist(), lost_h=[[r6(x) for x in H[i]] for i in unres],
        lost_maxw=r6(maxw[unres].max()) if len(unres) else None,
        worst=r6(max([g['dist'] for g in groups], default=0)),
        max_between=None if cross is None else r6(cross), residual=r6(r))


def pack_parts(parts):
    return [dict(S=q['S'], h=[r6(x) for x in q['h']], c=r6(q['c']),
                 margin=None if not np.isfinite(q['margin']) else r6(q['margin']),
                 gap=None if not np.isfinite(q['gap']) else r6(q['gap'])) for q in parts]


# ------------------------------------------------------------------------------------------------ jobs
def job_grid(args):
    key, theta = args
    C = core.cov3(*GRID[key]); P = replace(BASE, theta=theta)
    start = core.create_state(60, 3, seed=0)
    parts = predicted(C, theta)
    path, steps = [], []

    def rec(n, H):                       # every 3rd neuron, dense early and sparse late (log-like time axis)
        if key == 'tri' and (n < 40 or (n < 400 and n % 10 == 0) or n % 100 == 0):
            path.append(np.round(H[::3], 4).tolist()); steps.append(n)
    end, n, r = solve(start, C, P, record=rec)
    out = dict(key=key, theta=theta, steps=n, t=r6(n * P.dt), converged=r < RES,
               parts=pack_parts(parts), **assess(end, C, P, r, parts, .05, start))
    if path:
        path.append(np.round(end[4][::3], 4).tolist()); steps.append(n)
        out['path'] = dict(every=3, steps=steps, H=path)
    return out


def job_phase(args):
    rho, theta = args
    C = core.cov3([1, 1, 1], [rho, .3, .3]); P = replace(BASE, theta=theta)
    parts = predicted(C, theta)
    start = core.create_state(60, 3, seed=0)
    end, n, r = solve(start, C, P)
    a = assess(end, C, P, r, parts, .1, start)
    return dict(rho=rho, theta=theta, steps=n, converged=r < RES, parts=pack_parts(parts),
                **{k: a[k] for k in ('groups', 'n_groups', 'n_on', 'n_parts', 'n_empty', 'n_lost',
                                     'n_frozen', 'lost_h', 'cross_live', 'worst', 'max_between', 'residual',
                                     'n_below0', 'lost_below0', 'max_diam')})


def job_starts(args):
    key, seed = args
    C, theta = STARTS[key]; P = replace(BASE, theta=theta)
    parts = predicted(C, theta)
    start = core.create_state(STARTS_N, 3, seed=seed)
    end, n, r = solve(start, C, P)
    a = assess(end, C, P, r, parts, .05, start)
    return dict(key=key, seed=seed, theta=theta, steps=n, converged=r < RES, parts=pack_parts(parts),
                **{k: a[k] for k in ('groups', 'n_groups', 'n_on', 'n_parts', 'n_empty', 'n_lost',
                                     'n_frozen', 'lost_h', 'cross_live', 'worst', 'max_between', 'residual',
                                     'n_below0', 'lost_below0', 'max_diam')})


def eig_cos(C, h):
    """Largest cosine of h with its projection on an eigenspace of C (repeated eigenvalues grouped)."""
    lam, V = np.linalg.eigh(C)
    best, k = 0., 0
    while k < len(lam):
        j = k
        while j + 1 < len(lam) and abs(lam[j + 1] - lam[k]) < 1e-8:
            j += 1
        best = max(best, float(np.linalg.norm(V[:, k:j + 1].T @ h) / np.linalg.norm(h)))
        k = j + 1
    return best


def job_big(args):
    key, theta = args
    C, _ = BIG[key]; P = replace(BASE, theta=theta)
    parts = predicted(C, theta)
    t0 = time.time()
    start = core.create_state(BIG_N, len(C), seed=0)
    H0 = core.harmonic(start[0], start[1], P)
    drive0 = float((H0 @ C).max())                 # the largest input drive at the start
    n_above0 = int(((H0 @ C).max(1) > theta).sum())  # neurons with some input drive above theta at the start
    end, n, r = solve(start, C, P, max_time=600.)
    a = assess(end, C, P, r, parts, .05, start)
    pred = np.array([q['h'] for q in parts]).reshape(-1, len(C))
    for g in a['groups']:
        h = np.array(g['h'])
        cos = pred @ h / (np.linalg.norm(pred, axis=1) * np.linalg.norm(h)) if len(pred) else np.array([0.])
        g['cos_part'] = r6(cos.max()); g['nearest'] = int(cos.argmax()); g['cos_eig'] = r6(eig_cos(C, h))
    return dict(key=key, theta=theta, steps=n, converged=r < RES, seconds=round(time.time() - t0, 1),
                start_max_drive=r6(drive0), start_n_above=n_above0,
                parts=pack_parts(parts), **a)


# ------------------------------------------------------------------------------------------------ exact checks
def tree_check(n_trees=16, n_theta=60):
    """The exact hierarchy statement, checked exhaustively: on random ultrametric covariances (unit variances, and
    unequal variances each at least every covariance in its row), at thresholds away from every level, the stable
    parts equal the maximal branches above the cut (= maximal cliques of the graph 'covary above theta'), less the
    single inputs whose variance is below theta."""
    res = []
    for seed in range(n_trees):
        rng = np.random.default_rng(1000 + seed)
        B = int(rng.integers(6, 12))
        S = pp.random_ultra(rng, B)
        Sv = S.copy()
        np.fill_diagonal(Sv, S.max(1, initial=0, where=~np.eye(B, dtype=bool)) + rng.uniform(0, .8, B))
        for kind, M in (('unit', S), ('var', Sv)):
            levels = np.unique(np.r_[M[np.triu_indices(B, 1)], np.diag(M)])
            n = fails = 0
            for th in (np.arange(n_theta) + .5) / n_theta * float(np.diag(M).max()):
                if np.abs(levels - th).min() < 1e-9:
                    continue
                _, st, comps, cliq = pp.compare(M, float(th))
                n += 1; fails += not (st == cliq == comps)
            res.append(dict(seed=seed, B=B, kind=kind, n_theta=n, fails=fails))
    return dict(n_trees=n_trees, B_min=min(r['B'] for r in res), B_max=max(r['B'] for r in res),
                n_checks=sum(r['n_theta'] for r in res), n_fail=sum(r['fails'] for r in res), runs=res)


def midpoint_example():
    """A positive eigenvector that is not the top one: two independent inputs, theta = 0.4. A group of copies at
    h = (1/2, 1/2) is a fixed point (A h = 0.2 h) but the Rayleigh quotient is higher at each corner. Measured: a
    network started at that fixed point plus a small perturbation."""
    C = np.eye(2); theta = .4; A = C - theta
    out = dict(C=C.tolist(), theta=theta, eig=np.linalg.eigvalsh(A).tolist(), h=[.5, .5],
               Ah=(A @ [.5, .5]).tolist(), R_mid=float(.5 * .5 * A.sum() / .5), R_corner=float(A[0, 0]))
    N = 10; P = replace(BASE, theta=theta)
    Mii = 1 - np.eye(N); Mib = np.ones((N, 2))
    c = .2; hh = .5                               # zero-floor equilibrium: w_ib = (A h)_b, w_ij = h^T A h
    Wib = np.full((N, 2), c * hh); Wii = Mii * float(np.array([.5, .5]) @ A @ [.5, .5])
    r0 = core.stationarity(Wii, Wib, Mii, Mib, C, P)['r']
    rng = np.random.default_rng(0)
    Wib1 = Wib * (1 + 1e-4 * rng.standard_normal(Wib.shape))
    end, n, r = solve((Wii, Wib1, Mii, Mib), C, P, max_time=600.)
    H = end[4]
    out.update(N=N, residual_at_fixed_point=r0, perturbation=1e-4, steps=n, residual=r,
               end_H=np.round(H, 6).tolist(), end_groups=sorted({tuple(np.round(x, 3)) for x in H}))
    return out


def norm_example():
    """Subtractive threshold (the canonical rule, input synapses only) against multiplicative normalisation, for 40
    uncoupled neurons from the same random starts (the 'tri' covariance at theta = 0.55)."""
    C = core.cov3(*GRID['tri']); theta = .55
    lam, V = np.linalg.eigh(C); v = V[:, -1] * np.sign(V[:, -1].sum()); v = v / v.sum()
    return dict(theta=theta, top_eigvec=v.tolist(), top_eigval=float(lam[-1]), eigvals=lam[::-1].tolist(),
                parts=pack_parts(predicted(C, theta)))


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    procs = int(os.environ.get('CL_PROCS', '3'))
    t0 = time.time()
    with mp.get_context('fork').Pool(procs) as pool:
        big = pool.map_async(job_big, [(k, th) for k, (_, ths) in BIG.items() for th in ths], chunksize=1)
        starts = pool.map_async(job_starts, list(product(STARTS, STARTS_SEEDS)), chunksize=1)
        grid = pool.map(job_grid, list(product(GRID, GRID_THETAS)), chunksize=1)
        print('grid', round(time.time() - t0), 's', flush=True)
        phase = pool.map(job_phase, list(product(PHASE_RHO, PHASE_THETA)), chunksize=4)
        print('phase', round(time.time() - t0), 's', flush=True)
        starts, big = starts.get(), big.get()
        print('starts, big', round(time.time() - t0), 's', flush=True)
    cfg = dict(script='hebb/hebb1/clusters_runs.py', params=asdict(BASE), target_drift=RES,
               live_tol=LIVE_TOL, start='core.create_state (W_IB ~ Exp(0.2), W_II = 0, complete wiring)')

    def write(name, obj):
        (OUT / f'{name}.json').write_text(json.dumps(obj, allow_nan=False, separators=(',', ':')) + '\n')

    write('grid', dict(config=dict(**cfg, N=60, seed=0, grid=GRID, thetas=GRID_THETAS, on_tol=.05), runs=grid))
    write('phase', dict(config=dict(**cfg, N=60, seed=0, variances=[1, 1, 1], r13=.3, r23=.3, rho=PHASE_RHO,
                                    thetas=PHASE_THETA, on_tol=.1), runs=phase))
    write('starts', dict(config=dict(**cfg, N=STARTS_N, seeds=STARTS_SEEDS, on_tol=.05,
                                     settings={k: dict(C=C.tolist(), theta=th) for k, (C, th) in STARTS.items()}), runs=starts))
    write('big', dict(config=dict(**cfg, N=BIG_N, seed=0, max_time=600, on_tol=.05),
                      covariances={k: dict(C=C.tolist(), eigvals=np.linalg.eigvalsh(C)[::-1].tolist(),
                                           eigvecs=np.linalg.eigh(C)[1][:, ::-1].T.round(6).tolist()) for k, (C, _) in BIG.items()},
                      runs=big))
    from hebb.hebb1 import compare
    write('checks', dict(tree=tree_check(), midpoint=midpoint_example(), norm=norm_example(),
                         two_neuron=compare.counterexample()))
    print('done', round(time.time() - t0), 's', flush=True)


if __name__ == '__main__':
    main()
