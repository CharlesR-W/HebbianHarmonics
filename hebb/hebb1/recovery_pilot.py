"""Section 4 (recovery): what the weights of trained networks say about the input second moment C.
Run from the repo root, on Modal (about one minute on 16 cores; this is how pilot.json was made):
uv run --with modal python -m modal run hebb/hebb1/recovery_modal.py
or locally (same output; WORKERS processes, default all cores; tens of minutes on a 4-core machine):
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 uv run --with cvxpy python -m hebb.hebb1.recovery_pilot

Canonical rule at zero floor (core.canonical_params: rect, unit gains, wmin = 0), mean field, zero-mean synthetic
inputs, so C is both the covariance and the second moment. C is held fixed; networks are trained from random starts at
several known theta and seeds until the projected drift is below r. Only those final weights are used (no transients).
With core.classify_synapses at drift bound r, from each network:
  live input synapse (lam w > r)    |(C h_i)_b - theta - lam w_ib| <= r
  live lateral synapse              |h_i^T C h_j - theta - lam w_ij| <= r
  dormant synapse (lam w <= r)      same moment <= theta + lam w + r
Synapses that touch a lost neuron (one that ended with no live synapse path to an input) are left out.
Unknowns: the B(B+1)/2 entries of the symmetric C, in the orthonormal basis of Sym(B) (so Euclidean = Frobenius).
Completion: the C >= 0 of least squared Frobenius norm inside those slabs and bounds (convex; cvxpy/Clarabel).
Sensitivity: the full pools are repeated with the drift target 100 times looser and 100 times tighter.
Writes site/data/hebb/recovery/pilot.json.
"""
from dataclasses import replace
import json
from pathlib import Path
import multiprocessing as mp
import os
import time

import numpy as np
import cvxpy as cp

from hebb import core

OUT = Path(__file__).resolve().parents[2] / 'site/data/hebb/recovery/pilot.json'
BASE = core.canonical_params()
RES_ALT = (1e-7, 1e-11)                                     # sensitivity: drift targets
RESES = (1e-9, *RES_ALT)
N, B = 40, 12
THETAS = [round(0.05 * k, 2) for k in range(1, 25)]          # 0.05 .. 1.20
SEEDS = list(range(10))
RES, MAX_TIME, CHECK_EVERY = 1e-9, 800, 20
LIVE_TOL = 1e-6
RANK_RTOL = 1e-6          # singular value / largest, of the row-normalised measurement matrix
SUBSETS = 12              # random threshold subsets per pool size
EXAMPLE = dict(seed=0)
WORKERS = int(os.environ.get('WORKERS', os.cpu_count() or 1))
EXAMPLE_THETAS = (0.25, 0.4, 0.6)
P_DIM = B * (B + 1) // 2
IU, JU = np.triu_indices(B)


def true_C():
    """Three branches of four inputs; within-branch correlation 0.7 / 0.5 / 0.35, between 0.1; log-normal variances."""
    br = np.repeat(np.arange(3), 4)
    rho = np.array([0.7, 0.5, 0.35])
    R = np.where(br[:, None] == br[None, :], rho[br][:, None], 0.1)
    np.fill_diagonal(R, 1.0)
    v = np.exp(np.random.default_rng(3).normal(0, 0.3, B)); v /= v.mean()
    return R * np.sqrt(np.outer(v, v)), dict(branches=br.tolist(), within=rho.tolist(), between=0.1,
                                             variances=v.tolist(), variance_rng='numpy default_rng(3) normal(0, 0.3), /mean')


def coords(C):
    return np.where(IU == JU, 1.0, np.sqrt(2)) * C[IU, JU]


def from_coords(x):
    C = np.zeros((B, B)); C[IU, JU] = x / np.where(IU == JU, 1.0, np.sqrt(2)); return C + np.triu(C, 1).T


VEC2COORDS = np.zeros((P_DIM, B * B))           # column-major vec(C) -> coords(C)
VEC2COORDS[np.arange(P_DIM), JU * B + IU] = np.where(IU == JU, 1.0, np.sqrt(2))


def row(M):
    """Coefficients of the functional C -> sum_uv C_uv M_uv in the orthonormal basis of Sym(B)."""
    return np.where(IU == JU, M[IU, JU], (M[IU, JU] + M[JU, IU]) / np.sqrt(2))


def solve(state, C, P, target=RES):
    a, b, mi, mb = state
    limit = round(MAX_TIME / P.dt); r = np.inf; H = None
    for n in range(1, limit + 1):
        a, b, H = core.step(a, b, mi, mb, C, P, previous_H=H)
        if n % CHECK_EVERY == 0 or n == limit:
            r = core.stationarity(a, b, mi, mb, C, P)['r']
            if r < target:
                break
    return (a, b, mi, mb), n, r, H


def train(C, theta, seed, res=RES, n_neurons=N):
    P = replace(BASE, theta=theta)
    start = core.create_state(n_neurons, B, seed=seed)
    # section 2's lemma (zero lateral weights at the start): every input moment at or below theta at the start
    # means the mixture never moves and no synapse to the neuron ever grows
    a0, b0 = start[0], start[1]
    assert not a0.any(), 'the lemma needs zero lateral weights at the start'
    quiet0 = ((b0 / b0.sum(1, keepdims=True)) @ C <= theta).all(1)
    (a, b, mi, mb), n, r, H0 = solve(start, C, P, res)
    cls = core.classify_synapses(a, b, mi, mb, P, r, tol=LIVE_TOL, previous_H=H0)
    H = cls['H']
    bad = set(cls['lost_neurons'])
    keep = np.array([i not in bad for i in range(n_neurons)])
    eq_rows, eq_y, in_rows, in_z, line = [], [], [], [], []
    for i in range(n_neurons):
        if not keep[i]:
            continue
        for bb in range(B):
            code = cls['ib'][i, bb]; m = float(H[i] @ C[:, bb])
            M = np.zeros((B, B)); M[bb] = H[i]
            if code == 2:
                eq_rows.append(row(M)); eq_y.append(theta + P.lam * b[i, bb])
            elif code == 4:
                in_rows.append(row(M)); in_z.append(theta + P.lam * b[i, bb] + r)
            if code in (2, 4):
                line.append((m - theta, P.lam * b[i, bb], int(code), 0))
        for j in range(i + 1, n_neurons):
            code = cls['ii'][i, j]
            if not keep[j] or code not in (2, 4):
                continue
            m = float(H[i] @ C @ H[j]); M = np.outer(H[i], H[j])
            if code == 2:
                eq_rows.append(row(M)); eq_y.append(theta + P.lam * a[i, j])
            else:
                in_rows.append(row(M)); in_z.append(theta + P.lam * a[i, j] + r)
            line.append((m - theta, P.lam * a[i, j], int(code), 1))
    # groups of resolved neurons (embedding clusters), their measured eigenpair and the true one
    groups = []
    if keep.any():
        idx = np.flatnonzero(keep); lab = core.clusters_auto(H[idx])['labels']
        for k in np.unique(lab):
            mem = idx[lab == k]; h = H[mem].mean(0); S = np.flatnonzero((cls['ib'][mem] == 2).any(0))
            c_meas = float(P.lam * b[mem].sum(1).mean())
            others = np.setdiff1d(idx, mem)       # isolated: no live lateral synapse to another resolved group
            isolated = not (cls['ii'][np.ix_(mem, others)] == 2).any() if len(others) else True
            A = C[np.ix_(S, S)] - theta
            ev, V = np.linalg.eigh(A); v = V[:, -1] * np.sign(V[:, -1].sum()); v = v / v.sum()
            groups.append(dict(n=int(len(mem)), members=mem.tolist(), S=S.tolist(), h=h.tolist(), c=c_meas,
                               w=b[mem].mean(0).tolist(), isolated=bool(isolated),
                               h_eq_w_over_a=float(np.abs(h - b[mem].mean(0) / b[mem].mean(0).sum()).sum()),
                               c_true_top=float(ev[-1]), h_true_top=v.tolist(),
                               h_l1_err=float(np.abs(h[S] - v).sum()), c_rel_err=float(abs(c_meas - ev[-1]) / ev[-1]),
                               spread_l1=float(np.abs(H[mem] - h).sum(1).max()),
                               offsupport_max=max((float(h @ C[:, x] - theta) for x in range(B) if x not in S),
                                                  default=None)))
    eq_rows, eq_y = np.array(eq_rows).reshape(-1, P_DIM), np.array(eq_y)
    in_rows, in_z = np.array(in_rows).reshape(-1, P_DIM), np.array(in_z)
    i, j = dedupe(eq_rows, eq_y), dedupe(in_rows, in_z)     # copies repeat the same equation
    return dict(theta=theta, seed=seed, res=res, n_neurons=n_neurons, steps=n, residual=float(r),
                converged=bool(r < res), n_unresolved=len(bad), n_lost_quiet_start=int(sum(quiet0[i] for i in bad)),
                n_quiet_start_not_lost=int(sum(quiet0[i] for i in range(n_neurons) if i not in bad)), n_eq_raw=len(eq_y), n_in_raw=len(in_z),
                eq_rows=eq_rows[i], eq_y=eq_y[i], eq_tol=float(r),
                in_rows=in_rows[j], in_z=in_z[j], line=line, groups=groups,
                H=H, Wib=b, Wii=a, keep=keep, cls=cls)


def stack(units):
    R = np.vstack([u['eq_rows'] for u in units]); y = np.concatenate([u['eq_y'] for u in units])
    tol = np.concatenate([np.full(len(u['eq_y']), u['eq_tol']) for u in units])
    G = np.vstack([u['in_rows'] for u in units]); z = np.concatenate([u['in_z'] for u in units])
    return R, y, tol, G, z


def spectrum(R):
    if not len(R):
        return np.zeros(0), 0, np.zeros((0, P_DIM))
    Rn = R / np.linalg.norm(R, axis=1, keepdims=True)
    _, s, Vt = np.linalg.svd(Rn, full_matrices=False)
    k = int((s > RANK_RTOL * s[0]).sum())
    return s, k, Vt[:k]


def dedupe(R, y, d=9):
    key = np.round(np.c_[R, y], d)
    _, first = np.unique(key, axis=0, return_index=True)
    return np.sort(first)


def _mx(a):
    return float(np.max(a)) if np.size(a) else None


def _mxs(vals):
    vals = [v for v in vals if v is not None]
    return max(vals) if vals else None


SV_LEVELS = (1e-2, 1e-4, 1e-6, 1e-8)


def complete(R, y, tol, G, z):
    """argmin ||C||_F  s.t. |<C,M_k> - y_k| <= tol_k,  <C,G_l> <= z_l,  C PSD."""
    i = dedupe(R, y); R, y, tol = R[i], y[i], tol[i]
    j = dedupe(G, z); G, z = G[j], z[j]
    X = cp.Variable((B, B), symmetric=True)
    x = VEC2COORDS @ cp.vec(X, order='F')
    cons = [X >> 0]
    if len(R):
        cons += [cp.abs(R @ x - y) <= tol]
    if len(G):
        cons += [G @ x <= z]
    prob = cp.Problem(cp.Minimize(cp.sum_squares(x)), cons)
    prob.solve(solver=cp.CLARABEL, tol_feas=1e-10, tol_gap_abs=1e-10, tol_gap_rel=1e-10)
    Ch = (X.value + X.value.T) / 2
    xc = coords(Ch)
    return Ch, dict(status=prob.status,
                    eq_resid=_mx(np.abs(R @ xc - y) - tol), eq_resid_abs=_mx(np.abs(R @ xc - y)),
                    ineq_viol=_mx(G @ xc - z),
                    min_eig=float(np.linalg.eigvalsh(Ch).min()), n_eq=int(len(R)), n_ineq=int(len(G)))


def pool_metrics(units, C, with_completion=True):
    R, y, tol, G, z = stack(units)
    s, k, V = spectrum(R)
    c0 = coords(C)
    proj = V.T @ (V @ c0) if k else np.zeros_like(c0)
    rel = s / s[0] if len(s) else s
    out = dict(rank=k, null_frac=float(np.linalg.norm(c0 - proj) / np.linalg.norm(c0)),
               sv=[float(v) for v in rel[:P_DIM]], n_sv={str(t): int((rel > t).sum()) for t in SV_LEVELS})
    if with_completion:
        Ch, chk = complete(R, y, tol, G, z)
        out.update(rel_err=float(np.linalg.norm(Ch - C) / np.linalg.norm(C)), check=chk, C_hat=Ch)
    return out


def counterexample():
    """One neuron, two inputs, w = (1/2, 1/2): fixed point for C1 = [[1,.4],[.4,1]] and C2 = 1.4 I at theta = 0.2."""
    th, lam = 0.2, 1.0
    out = dict(theta=th, lam=lam, w=[0.5, 0.5], cases=[])
    for name, C in (('C1', np.array([[1, .4], [.4, 1]])), ('C2', 1.4 * np.eye(2))):
        P = replace(BASE, theta=th, wmin=0.0)
        mi, mb = np.zeros((1, 1)), np.ones((1, 2))
        x = np.array([0.5, 0.5])

        def drift(w):
            _, f, *_ = core.drift(np.zeros((1, 1)), w.reshape(1, 2), mi, mb, C, P)
            return f.ravel()
        eps = 1e-6
        J = np.column_stack([(drift(x + eps * e) - drift(x - eps * e)) / (2 * eps) for e in np.eye(2)])
        h = core.harmonic(np.zeros((1, 1)), x.reshape(1, 2))[0]
        A = C - th
        out['cases'].append(dict(name=name, C=C.tolist(), Ch=(C @ h).tolist(), drift=drift(x).tolist(),
                                 eig_A=np.linalg.eigvalsh(A).tolist(), eig_C=np.linalg.eigvalsh(C).tolist(),
                                 c=float(lam * x.sum()), jacobian_eig=sorted(np.linalg.eigvals(J).real.tolist())))
    # the whole family with the same weights: C(b) = [[1.4-b, b],[b, 1.4-b]]
    out['family'] = dict(form='[[1.4-b, b], [b, 1.4-b]]', psd='b <= 0.7', top='b >= 0.2 (h is the top eigenvector of A)')
    return out


def one_hot_check():
    """One-hot features on 6 symbols: C = diag(p) (not centred). A live input synapse gives p_b = (theta + lam w_ib)/h_ib.
    p sums to one, so B - 1 numbers are free: one unread symbol follows from normalisation; for every unread symbol we
    also record the weakest-to-tightest dormant bound p_b <= min_i (theta + lam w_ib + r) / h_ib."""
    p = np.array([0.3, 0.22, 0.18, 0.14, 0.1, 0.06]); C = np.diag(p); th = 0.08; Bh = len(p)
    rows = []
    for seed in range(5):
        P = replace(BASE, theta=th)
        (a, b, mi, mb), n, r, H0 = solve(core.create_state(30, Bh, seed=seed), C, P)
        cls = core.classify_synapses(a, b, mi, mb, P, r, tol=LIVE_TOL, previous_H=H0); H = cls['H']
        live = np.argwhere(cls['ib'] == 2)
        est = {}
        for i, bb in live:
            est.setdefault(int(bb), []).append((th + P.lam * b[i, bb]) / H[i, bb])
        unread = [x for x in range(Bh) if x not in est]
        ok = np.isfinite(H).all(1)
        bound = {x: float(np.min((th + P.lam * b[ok, x] + r) / np.maximum(H[ok, x], 1e-300))) for x in unread}
        rows.append(dict(seed=seed, residual=float(r), max_support=int((cls['ib'] == 2).sum(1).max()),
                         symbols=sorted(est), p_hat={k: float(np.mean(v)) for k, v in est.items()},
                         max_err=float(max(abs(np.mean(v) - p[k]) for k, v in est.items())) if est else None,
                         unread=unread, dormant_bound=bound,
                         from_normalisation=(float(1 - sum(np.mean(v) for v in est.values())) if len(unread) == 1 else None)))
    return dict(p=p.tolist(), theta=th, N=30, runs=rows)


_UNITS, _C = {}, None


def _train_task(args):
    th, seed, res, n_neu = args
    return args, train(_C, th, seed, res, n_neu)


def _pool_task(args):
    res, ths, seeds, with_completion = args
    return pool_metrics([_UNITS[(res, t, s, N)] for t in ths for s in seeds], _C, with_completion)


def pmap(fn, items):
    """Map over a fork-started process pool (workers inherit _UNITS and _C)."""
    ctx = mp.get_context('fork')
    with ctx.Pool(WORKERS) as pool:
        return pool.map(fn, items, chunksize=1)


def control_Cs():
    """Second moments that are not the structured one: the structured C plus a small random symmetric part, and two
    Wishart matrices (core.cov_wishart, 12 degrees of freedom, mean variance 1)."""
    C0, _ = true_C(); out = []
    for seed in (1, 2):
        G = np.random.default_rng(100 + seed).normal(0, 1, (B, B)); S = (G + G.T) / 2
        Cp = C0 + 0.05 * S; ev, V = np.linalg.eigh(Cp)
        out.append((f'structured + 0.05 x random symmetric (rng {100 + seed})', (V * np.maximum(ev, 0.05)) @ V.T))
    for seed in (1, 2):
        out.append((f'Wishart, 12 dof, js seed {seed}', core.cov_wishart(B, seed=seed)))
    return out


def _control_train(args):
    ci, th, seed = args
    return args, train(CONTROLS[ci][1], th, seed)


CONTROLS = control_Cs()


def main():
    global _C
    t0 = time.time()
    C, cdesc = true_C(); _C = C
    tasks = [(th, s, fl, N) for fl in RESES for th in THETAS for s in SEEDS]
    tasks += [(th, s, RES, n) for n in (10, 20, 80) for th in THETAS for s in (0, 1, 2)]
    for (th, s, fl, n), u in pmap(_train_task, tasks):
        _UNITS[(fl, th, s, n)] = u
    print(f'trained {len(tasks)} networks on {WORKERS} workers ({time.time() - t0:.0f}s)', flush=True)
    units = {(fl, th, s): u for (fl, th, s, n), u in _UNITS.items() if n == N}
    f0 = RES
    rng = np.random.default_rng(0)

    # 1. pooling thresholds: one network per threshold (seed 0) and all seeds per threshold
    curves, jobs = {}, []
    for label, seeds in (('one', [0]), ('all', SEEDS)):
        for k in range(1, len(THETAS) + 1):
            subsets = [THETAS] if k == len(THETAS) else [sorted(rng.choice(THETAS, k, replace=False).tolist())
                                                         for _ in range(SUBSETS)]
            jobs += [(label, k, (f0, sub, seeds, True)) for sub in subsets]
    # 2. nested sequence for the frames (thresholds spread out first), both pool kinds, every drift target
    order = [0.4, 0.8, 0.2, 1.0, 0.6, 0.1, 0.3, 0.5, 0.7, 0.9, 1.1]
    order += [t for t in THETAS if t not in order]
    KS = (1, 2, 3, 5, 8, 12, len(THETAS))
    for label, seeds in (('one', [0]), ('all', SEEDS)):
        for fl in RESES:
            jobs += [(('frame', label, fl), k, (fl, order[:k], seeds, True)) for k in KS]
    # 3. pooling seeds at one threshold, and more neurons
    for th in (0.25, 0.4, 0.6):
        jobs += [(('seeds', th), k, (f0, [th], SEEDS[:k], False)) for k in (1, 2, 5, 10)]
    res = pmap(_pool_task, [j[2] for j in jobs])
    print(f'pooled {len(jobs)} sets ({time.time() - t0:.0f}s)', flush=True)
    for label in ('one', 'all'):
        rows = []
        for k in range(1, len(THETAS) + 1):
            ms = [m for (lb, kk, _), m in zip(jobs, res) if lb == label and kk == k]
            rows.append(dict(k=k, rank=[m['rank'] for m in ms], rel_err=[m['rel_err'] for m in ms],
                             null_frac=[m['null_frac'] for m in ms],
                             n_sv={str(t): [m['n_sv'][str(t)] for m in ms] for t in SV_LEVELS},
                             max_eq_resid=_mxs(m['check']['eq_resid'] for m in ms),
                             max_ineq_viol=_mxs(m['check']['ineq_viol'] for m in ms),
                             min_eig=min(m['check']['min_eig'] for m in ms),
                             status=sorted({m['check']['status'] for m in ms})))
        curves[label] = rows
        print(label, [(r['k'], max(r['rank']), round(float(np.mean(r['rel_err'])), 3)) for r in rows], flush=True)
    frames = {}
    for label in ('one', 'all'):
        for fl in RESES:
            fr = []
            for (lb, k, _), m in zip(jobs, res):
                if lb == ('frame', label, fl):
                    fr.append(dict(k=k, thetas=order[:k], rank=m['rank'], rel_err=m['rel_err'],
                                   null_frac=m['null_frac'], sv=m['sv'], check=m['check'],
                                   C_hat=np.round(m['C_hat'], 5).tolist() if fl == f0 else None))
            frames[label if fl == f0 else f'{label}_res{fl:g}'] = fr
    seeds_curve = [dict(theta=lb[1], seeds=k, rank=m['rank'], null_frac=m['null_frac'])
                   for (lb, k, _), m in zip(jobs, res) if lb[0] == 'seeds']
    neurons = []
    for n_neu in (10, 20, 40, 80):
        for th in (0.25, 0.4, 0.6):
            us = [_UNITS[(f0, th, s, n_neu)] for s in (0, 1, 2)]
            m = pool_metrics(us, C, with_completion=False)
            neurons.append(dict(N=n_neu, theta=th, seeds=3, rank=m['rank'], null_frac=m['null_frac'],
                                groups=sum(len(u['groups']) for u in us),
                                unresolved=sum(u['n_unresolved'] for u in us)))
    neurons_all = []
    for n_neu in (10, 20, 40, 80):
        m = pool_metrics([_UNITS[(f0, th, s, n_neu)] for th in THETAS for s in (0, 1, 2)], C)
        neurons_all.append(dict(N=n_neu, seeds=3, thetas='all', rank=m['rank'], rel_err=m['rel_err'],
                                null_frac=m['null_frac']))
    # 4a. control: other second moments, every threshold and seed pooled
    ctl_units = {}
    for (ci, th, s), u in pmap(_control_train, [(ci, th, s) for ci in range(len(CONTROLS)) for th in THETAS for s in SEEDS]):
        ctl_units.setdefault(ci, []).append(u)
    controls = []
    for ci, (name, Cc) in enumerate(CONTROLS):
        us = ctl_units[ci]
        m1 = pool_metrics([u for u in us if u['seed'] == 0], Cc)
        m = pool_metrics(us, Cc)
        controls.append(dict(name=name, min_eig=float(np.linalg.eigvalsh(Cc).min()),
                             one=dict(rank=m1['rank'], n_sv=m1['n_sv'], rel_err=m1['rel_err'], null_frac=m1['null_frac']),
                             all=dict(rank=m['rank'], n_sv=m['n_sv'], rel_err=m['rel_err'], null_frac=m['null_frac']),
                             unresolved=sum(u['n_unresolved'] for u in us), converged=sum(u['converged'] for u in us),
                             networks=len(us)))
    print('controls', controls, flush=True)
    # 4b. how much of the completion rests on near-exact equalities: relax every equality to |residual| <= tau
    precision = []
    for label, seeds in (('one', [0]), ('all', SEEDS)):
        R, y, tol, G, z = stack([units[(f0, t, s)] for t in THETAS for s in seeds])
        for tau in (None, 1e-6, 1e-4, 1e-3, 1e-2):
            Ch, chk = complete(R, y, tol if tau is None else np.maximum(tol, tau), G, z)
            precision.append(dict(pool=label, tau=tau, rel_err=float(np.linalg.norm(Ch - C) / np.linalg.norm(C)),
                                  status=chk['status']))
    print('seeds', seeds_curve, '\nneurons', neurons, neurons_all, flush=True)

    # 4. per-group eigenpairs, every network at every drift target
    group_rows = []
    for (res, th, seed), u in units.items():
        for g in u['groups']:
            group_rows.append(dict(res=res, theta=th, seed=seed, S=g['S'], n=g['n'], c=g['c'],
                                   c_true=g['c_true_top'], h_l1_err=g['h_l1_err'], c_rel_err=g['c_rel_err'],
                                   spread_l1=g['spread_l1'], offsupport_max=g['offsupport_max'],
                                   isolated=g['isolated'], h_eq_w_over_a=g['h_eq_w_over_a']))

    # 5. example networks (figure 1), seed EXAMPLE['seed'] at a few thresholds
    examples = []
    for th in EXAMPLE_THETAS:
        ex = units[(f0, th, EXAMPLE['seed'])]
        mex = pool_metrics([ex], C)
        grp = sorted(ex['groups'], key=lambda g: (-g['n'], g['S']))
        order_n = sorted(np.flatnonzero(ex['keep']).tolist(),
                         key=lambda i: next(k for k, g in enumerate(grp) if i in g['members']))
        order_n += [i for i in range(N) if not ex['keep'][i]]
        live_ib = int((ex['cls']['ib'] == 2)[ex['keep']].sum())
        live_ii = int(np.triu((ex['cls']['ii'] == 2) & np.outer(ex['keep'], ex['keep']), 1).sum())
        examples.append(dict(theta=th, seed=EXAMPLE['seed'], N=N, steps=ex['steps'], residual=ex['residual'],
                       n_unresolved=ex['n_unresolved'], order=order_n,
                       Wib=np.round(ex['Wib'], 6).tolist(), Wii=np.round(ex['Wii'], 6).tolist(),
                       H=np.round(ex['H'], 6).tolist(), live_ib=live_ib, live_ii=live_ii,
                       groups=[dict(S=g['S'], n=g['n'], members=g['members'], h=g['h'], c=g['c'], w=g['w'],
                                    isolated=g['isolated'],
                                    c_true=g['c_true_top'], h_true=g['h_true_top'],
                                    Ch=(C @ np.array(g['h'])).tolist()) for g in grp],
                       n_eq_rows=int(len(ex['eq_y'])), n_in_rows=int(len(ex['in_z'])),
                       rank=mex['rank'], rel_err=mex['rel_err'], null_frac=mex['null_frac'], sv=mex['sv'],
                       check=mex['check'], C_hat=np.round(mex['C_hat'], 6).tolist()))

    # 6. the rule's line: every resolved synapse of the example thresholds (seed 0), deduplicated
    line = []
    for th in THETAS:
        u = units[(f0, th, 0)]
        pts = {(round(x, 6), round(yv, 6), c, kind) for x, yv, c, kind in u['line']}
        line += [dict(theta=th, x=x, y=yv, code=c, lateral=kind) for x, yv, c, kind in sorted(pts)]
    raw = [q for th in THETAS for q in units[(f0, th, 0)]['line']]          # unrounded, for the stated deviations
    lin = np.array([[x, yv] for x, yv, c, _ in raw if c == 2]).reshape(-1, 2)
    pin = np.array([[x, yv] for x, yv, c, _ in raw if c == 4]).reshape(-1, 2)

    allu = list(units.values())
    summary = dict(
        networks=len(allu), converged=sum(u['converged'] for u in allu),
        max_residual=max(u['residual'] for u in allu),
        lost_neurons=sum(u['n_unresolved'] for u in allu if u['res'] == f0),
        networks_with_lost=sum(u['n_unresolved'] > 0 for u in allu if u['res'] == f0),
        lost_quiet_start=sum(u['n_lost_quiet_start'] for u in allu if u['res'] == f0),
        quiet_start_not_lost=sum(u['n_quiet_start_not_lost'] for u in allu if u['res'] == f0),
        networks_main=sum(u['res'] == f0 for u in allu),
        groups=len(group_rows), max_group_spread_l1=max(g['spread_l1'] for g in group_rows),
        max_h_l1_err=max(g['h_l1_err'] for g in group_rows), max_c_rel_err=max(g['c_rel_err'] for g in group_rows),
        max_offsupport=_mxs(g['offsupport_max'] for g in group_rows),
        rank_one_theta_max=max(curves['all'][0]['rank']),
        rank_all=frames['all'][-1]['rank'], rank_all_alt={f'{x:g}': frames[f'all_res{x:g}'][-1]['rank'] for x in RES_ALT},
        rel_err_all=frames['all'][-1]['rel_err'], rel_err_all_alt={f'{x:g}': frames[f'all_res{x:g}'][-1]['rel_err'] for x in RES_ALT},
        line_live_max_dev=float(np.abs(lin[:, 1] - lin[:, 0]).max()) if len(lin) else None,
        line_dormant_max_x=float(pin[:, 0].max()) if len(pin) else None,
        line_dormant_max_excess=float((pin[:, 0] - pin[:, 1]).max()) if len(pin) else None,
        groups_isolated=sum(g['isolated'] for g in group_rows),
        max_h_vs_w_over_a=max(g['h_eq_w_over_a'] for g in group_rows if g['isolated']),
        supports=sorted({tuple(g['S']) for g in group_rows if g['res'] == f0}),
    )
    summary['supports'] = [list(s) for s in summary['supports']]
    out = dict(config=dict(script='hebb/hebb1/recovery_pilot.py', params=dict(rule=BASE.rule, lam=BASE.lam,
               eta=BASE.eta, gamma=BASE.gamma, dt=BASE.dt), residual_targets=RESES, N=N, B=B, thetas=THETAS, seeds=SEEDS,
               target_drift=RES, max_time=MAX_TIME, live_tol=LIVE_TOL, rank_rtol=RANK_RTOL, subsets=SUBSETS,
               rng='core.create_state (mulberry32), p=1, ii_scale=0, ib_scale=0.2', C=cdesc,
               completion='argmin ||C||_F s.t. |equality residual| <= r, pinned inequalities, C PSD (cvxpy, Clarabel)'),
               C=np.round(C, 6).tolist(), unknowns=P_DIM, summary=summary, curves=curves, order=order,
               frames=frames, seeds_curve=seeds_curve, neurons=neurons,
               neurons_all=neurons_all, precision=precision, controls=controls, groups=group_rows, examples=examples, line=line,
               counterexample=counterexample(), one_hot=one_hot_check())
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(out, allow_nan=False, separators=(',', ':'), default=float) + '\n')
    print('summary', json.dumps(summary, default=float)[:2000])
    print(f'Wrote {OUT} in {time.time() - t0:.0f}s')


if __name__ == '__main__':
    main()
