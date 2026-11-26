"""Part I, section 5 ("spont"): spontaneous activity of networks trained to a fixed point of the canonical rule.
Rebuild from the repo root (about one minute on 3 cores):
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 uv run python -m hebb.hebb1.spont_runs     (or .venv/bin/python -m ...)

Writes site/data/hebb/spont/{sweep,show}.json.

Training: core.canonical_params() (rectified rule, unit gains, projected floor f), complete potential wiring, zero-mean
synthetic inputs (second moment C = Sigma), random start core.create_state, Euler steps until the projected drift is
below RES. Synapses are classified as in plan R10 (core.classify_synapses). Neurons with no resolved path to an input
are counted and left out: they get no mixture and no spontaneous statistic.

After training, the zero-floor reading of the network: resolved live synapses keep their weight, pinned ones are set to
0 (no unresolved synapse occurs in these runs; the count is stored). On the resolved neurons R:
    K = L_II (grounded Laplacian: K_ii = sum_j w_ij + sum_b w_ib, K_ij = -w_ij),  H = K^-1 W_IB.
Spontaneous state: weights frozen, inputs held at 0, independent white noise of equal strength T in every neuron,
    tau du = -K u dt + sqrt(2 T tau) dW   =>   C_sp = T K^-1  (units T = tau = 1 below).
Evoked second moment (inputs on, no neuron noise): C_ev = H C H^T.
At a zero-floor fixed point, for i != j:  -lambda T (C_sp^-1)_ij = lambda w_ij = [C_ev,ij - theta]_+   ("identity").
Groups: connected components of the resolved live lateral synapses. For an isolated group of n copies with mixture h,
input conductance a per member and lateral weight w between members (all equal at the fixed point),
    w = a |h|^2,   r_sp = w/(a + w) = 1/(1 + m),  m = 1/|h|^2,
    member variance T (a + w)/(a (a + n w)),  variance of the group mean T/(n a),  evoked variance theta + lambda a/m.
Each run is repeated at a second floor (FLOORS) and, for the showcases, the full floored network is compared with the
zero-floor reading.
"""
from dataclasses import replace
import json
import multiprocessing as mp
from pathlib import Path

import numpy as np
from scipy.sparse.csgraph import connected_components

from hebb import core

OUT = Path(__file__).resolve().parents[2] / 'site/data/hebb/spont'
BASE = core.canonical_params()
FLOORS = (BASE.wmin, 100 * BASE.wmin)
RES, CHECK_EVERY, MAX_TIME, LIVE_TOL, COPY_TOL = 1e-8, 10, 600., 1e-6, 1e-4
THETAS = (0.1, 0.2, 0.3, 0.45, 0.6)
SEEDS = (1, 2, 3)
N_SWEEP = 36

FAMILIES = {
    'blocks': ('blocks', lambda: core.cov_blocks((4, 4, 4), 0.5, 0.1)[0]),
    'blocks_uneven': ('blocks', lambda: core.cov_blocks((2, 4, 6), 0.6, 0.1, variances=np.array([2.0, 1.0, 0.6]))[0]),
    'blocks_tight': ('blocks', lambda: core.cov_blocks((3, 3, 3, 3), 0.8, 0.05)[0]),
    'hier': ('hierarchy', lambda: core.cov_hierarchical((2, 2, 3), (0.1, 0.35, 0.7))[0]),
    'power0': ('power-law spectrum', lambda: core.cov_power_law(12, 1.0, seed=0, nonneg=True)),
    'power1': ('power-law spectrum', lambda: core.cov_power_law(12, 1.0, seed=1, nonneg=True)),
    'power2': ('power-law spectrum', lambda: core.cov_power_law(12, 0.5, seed=2, nonneg=True)),
    'wishart0': ('Wishart', lambda: core.cov_wishart(12, seed=0)),
    'wishart1': ('Wishart', lambda: core.cov_wishart(12, dof=24, seed=1)),
}
SHOWCASES = [
    dict(id='blocks', label='three blocks of four correlated inputs', family='blocks', theta=0.3, N=30, seed=1),
    dict(id='uneven', label='blocks of 2, 4 and 6 inputs, unequal variances', family='blocks_uneven', theta=0.3, N=30, seed=1),
    dict(id='hier', label='12 inputs in a three-level hierarchy', family='hier', theta=0.3, N=36, seed=1),
    dict(id='hier_fine', label='the same hierarchy, higher threshold', family='hier', theta=0.45, N=36, seed=1),
]


def r6(x):
    return None if x is None else float(f'{float(x):.6g}')


def rnd(M, d=5):
    return np.round(np.asarray(M, float), d).tolist()


def corr(C):
    s = np.sqrt(np.diag(C))
    return C / np.outer(s, s)


def solve(state, C, P):
    a, b, mi, mb = state
    limit = round(MAX_TIME / P.dt)
    r = np.inf
    for n in range(1, limit + 1):
        a, b, _ = core.step(a, b, mi, mb, C, P)
        if n % CHECK_EVERY == 0 or n == limit:
            r = core.stationarity(a, b, mi, mb, C, P)['r']
            if r < RES and n * P.dt > 2.5:
                break
    return (a, b, mi, mb), n, r


def analyse(state, C, P, r):
    """Zero-floor reading of a trained network; returns (summary, matrices)."""
    a, b, mi, mb = state
    N = len(a)
    cls = core.classify_synapses(a, b, mi, mb, P, r, tol=LIVE_TOL)
    unres = np.array(cls['unresolved_neurons'], int)
    R = np.setdiff1d(np.arange(N), unres)
    n_code3 = int((np.triu(cls['ii'] == 3, 1)).sum() + (cls['ib'] == 3).sum())
    Wii = np.where(cls['ii'] == 2, a, 0.0) + np.where(cls['ii'] == 3, a, 0.0)
    Wib = np.where(cls['ib'] == 2, b, 0.0) + np.where(cls['ib'] == 3, b, 0.0)
    Wii, Wib = Wii[np.ix_(R, R)], Wib[R]
    n = len(R)
    out = dict(N=N, n_resolved=int(n), n_unresolved=int(len(unres)), n_unresolved_synapses=n_code3, residual=r6(r))
    if n == 0:
        return dict(out, groups=[], n_groups=0, n_single=0), None
    K = np.diag(Wii.sum(1) + Wib.sum(1)) - Wii
    H = np.linalg.solve(K, Wib)
    Csp = np.linalg.inv(K)                      # T = 1
    Cev = H @ C @ H.T
    off = ~np.eye(n, dtype=bool)
    lhs = -P.lam * np.linalg.inv(Csp)
    rhs = np.maximum(Cev - P.theta, 0.0)
    ident = float(np.abs(lhs - rhs)[off].max()) if n > 1 else 0.0
    _, lab = connected_components(Wii > 0, directed=False)
    sizes = np.bincount(lab)
    order = np.argsort(-sizes, kind='stable')               # groups by size, largest first
    rank = np.empty_like(order); rank[order] = np.arange(len(order))
    lab = rank[lab]
    Rsp, Rev = corr(Csp), corr(Cev)
    same = (lab[:, None] == lab[None, :]) & off
    diff = lab[:, None] != lab[None, :]
    A = C - P.theta
    groups = []
    for g in range(lab.max() + 1):
        m_ = lab == g
        k = int(m_.sum())
        Hg = H[m_]; h = Hg.mean(0)
        S = np.flatnonzero(Wib[m_].mean(0) > 0)
        ag = Wib[m_].sum(1)
        c = P.lam * float(ag.mean())
        Ah = A @ h
        rec = dict(n=k, h=[r6(x) for x in h], S=S.tolist(), m=r6(1 / (h @ h)), a=r6(ag.mean()), a_spread=r6(np.ptp(ag)),
                   c=r6(c), spread=r6(np.abs(Hg - h).sum(1).max()),
                   eig_res=r6(np.abs(Ah[S] - c * h[S]).max()),
                   off_max=r6(Ah[np.setdiff1d(np.arange(len(C)), S)].max()) if len(S) < len(C) else None,
                   ev_var=r6(np.diag(Cev)[m_].mean()), ev_var_pred=r6(P.theta + c / (1 / (h @ h))),
                   sp_var=r6(np.diag(Csp)[m_].mean()), sp_mean_var=r6(Csp[np.ix_(m_, m_)].mean()),
                   sp_mean_var_pred=r6(1 / (k * ag.mean())))
        if k >= 2:
            o = ~np.eye(k, dtype=bool)
            win = Wii[np.ix_(m_, m_)][o]
            w = float(win.mean()); aa = float(ag.mean())
            rs = Rsp[np.ix_(m_, m_)][o]
            rec.update(w=r6(w), w_spread=r6(np.ptp(win)), w_pred=r6(aa * (h @ h)),
                       r_sp=r6(rs.mean()), r_sp_min=r6(rs.min()), r_sp_max=r6(rs.max()),
                       r_ev=r6(Rev[np.ix_(m_, m_)][o].mean()), r_wa=r6(w / (aa + w)), r_pred=r6(1 / (1 + 1 / (h @ h))),
                       sp_var_pred=r6((aa + w) / (aa * (aa + k * w))))
        groups.append(rec)
    out.update(
        identity_err=r6(ident), n_groups=int(lab.max() + 1), n_single=int((sizes == 1).sum()),
        all_copies=bool(all(g['spread'] < COPY_TOL for g in groups)),
        r_sp_within=r6(Rsp[same].mean()) if same.any() else None,
        r_ev_within=r6(Rev[same].mean()) if same.any() else None,
        r_sp_between_absmax=r6(np.abs(Rsp[diff]).max()) if diff.any() else None,
        r_ev_between=r6(Rev[diff].mean()) if diff.any() else None,
        r_ev_between_absmax=r6(np.abs(Rev[diff]).max()) if diff.any() else None,
        groups=groups)
    return out, dict(R=R, lab=lab, K=K, H=H, Csp=Csp, Cev=Cev, Wib=Wib)


def train(C, N, theta, seed, floor):
    P = replace(BASE, theta=theta, wmin=floor)
    state, steps, r = solve(core.create_state(N, len(C), seed=seed), C, P)
    return state, P, steps, r


def sweep_unit(arg):
    fam, theta, seed, floor = arg
    C = FAMILIES[fam][1]()
    state, P, steps, r = train(C, N_SWEEP, theta, seed, floor)
    s, _ = analyse(state, C, P, r)
    return dict(family=fam, kind=FAMILIES[fam][0], theta=theta, seed=seed, floor=floor, steps=steps,
                t=r6(steps * P.dt), converged=bool(r < RES), **s)


def langevin(K, seed, reps=2000, dt=0.002, n_samp=60):
    """Euler-Maruyama for du = -K u dt + sqrt(2 dt) xi (T = tau = 1); sample covariance over reps x n_samp samples,
    after a burn-in of 10 slowest relaxation times (capped at 60), samples 2 relaxation times apart (capped at 2)."""
    slow = 1 / np.linalg.eigvalsh(K)[0]
    burn, every = int(np.ceil(min(10 * slow, 60) / dt)), int(np.ceil(min(2 * slow, 2) / dt))
    rng = np.random.default_rng([seed, 7])
    u = np.zeros((reps, len(K)))
    acc = np.zeros_like(K)
    s = np.sqrt(2 * dt)
    for t in range(burn + n_samp * every):
        u += -(u @ K) * dt + s * rng.standard_normal(u.shape)
        if t >= burn and (t - burn) % every == every - 1:
            acc += u.T @ u / reps
    return acc / n_samp, dict(reps=reps, dt=dt, burn_steps=burn, n_samples=n_samp, every=every)


def show_unit(sc):
    C = FAMILIES[sc['family']][1]()
    runs = {}
    for floor in FLOORS:
        state, P, steps, r = train(C, sc['N'], sc['theta'], sc['seed'], floor)
        s, x = analyse(state, C, P, r)
        # the full floored network (every neuron, every synapse at its final weight) against the zero-floor reading
        a, b, mi, mb = state
        Kf = np.diag(a.sum(1) + b.sum(1)) - a
        Csp_f = np.linalg.inv(Kf)[np.ix_(x['R'], x['R'])]
        Hf = core.harmonic(a, b)[x['R']]
        s['floored'] = dict(corr_sp_maxdiff=r6(np.abs(corr(Csp_f) - corr(x['Csp'])).max()),
                            corr_ev_maxdiff=r6(np.abs(corr(Hf @ C @ Hf.T) - corr(x['Cev'])).max()))
        runs[floor] = (s, x, steps)
    s, x, steps = runs[FLOORS[0]]
    o = np.lexsort((np.arange(len(x['lab'])), x['lab']))
    ix = np.ix_(o, o)
    Cl, cfg = langevin(x['K'][ix], sc['seed'])
    Ci = x['Csp'][ix]
    return dict(id=sc['id'], label=sc['label'], family=sc['family'], theta=sc['theta'], seed=sc['seed'], B=len(C),
                steps=steps, summary=s, summary_floor2=runs[FLOORS[1]][0],
                labels=x['lab'][o].tolist(), Sigma=rnd(C), H=rnd(x['H'][o], 6), K=rnd(x['K'][ix], 7),
                Csp=rnd(Ci, 6), Cev=rnd(x['Cev'][ix], 6),
                langevin=dict(cfg, rel_err=r6(np.linalg.norm(Cl - Ci) / np.linalg.norm(Ci)),
                              max_abs_corr_err=r6(np.abs(corr(Cl) - corr(Ci)).max())))


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    grid = [(f, th, sd, fl) for fl in FLOORS for f in FAMILIES for th in THETAS for sd in SEEDS]
    with mp.get_context('fork').Pool(3) as pool:
        sweep = pool.map(sweep_unit, grid, chunksize=4)
        shows = pool.map(show_unit, SHOWCASES, chunksize=1)
    meta = dict(
        script='hebb/hebb1/spont_runs.py',
        rule='core.canonical_params(): dw/dt = [E(u_i u_j) - theta]_+ - lambda w, lambda = 1, unit gains, dt = 0.05, '
             'projected floor f, complete potential wiring; start core.create_state(N, B, seed) (ib_scale 0.2)',
        floors=FLOORS, res=RES, live_tol=LIVE_TOL, copy_tol=COPY_TOL, thetas=THETAS, seeds=SEEDS, N_sweep=N_SWEEP,
        units='T = tau = 1; inputs zero-mean, so the second moment C equals the covariance Sigma',
        reading='zero-floor reading: resolved live synapses keep their weight, pinned synapses -> 0; neurons with no '
                'resolved path to an input are left out (counted in n_unresolved)',
        fields={
            'identity_err': 'max over resolved pairs i != j of |-lambda (C_sp^-1)_ij - [C_ev,ij - theta]_+|',
            'groups[]': 'connected components of resolved live lateral synapses, largest first: n, mean mixture h, '
                        'support S, m = 1/|h|^2, a (member-mean input conductance), c = lambda a, spread (max L1 of a '
                        'member from h), eig_res = max_S |(A h)_b - c h_b|, off_max = max off S of (A h)_b, w (mean '
                        'lateral weight between members), w_pred = a |h|^2, r_sp (mean pairwise correlation at rest), '
                        'r_pred = 1/(1 + m), r_wa = w/(a + w), r_ev (evoked), ev_var, sp_var (member variance at rest), '
                        'sp_mean_var (variance of the group mean at rest) with their predictions',
            'r_sp_between_absmax': 'largest |correlation at rest| between members of different groups (zero-floor reading)',
            'floored': 'showcases: max difference of the correlation matrices between the zero-floor reading and the '
                       'full floored network (all neurons, all synapses at their final weight), restricted to R',
            'langevin': 'Euler-Maruyama simulation of the zero-floor spontaneous dynamics; rel_err = Frobenius relative '
                        'error of the sample covariance against K^-1',
        })
    (OUT / 'sweep.json').write_text(json.dumps(dict(meta=meta, runs=sweep), separators=(',', ':')))
    (OUT / 'show.json').write_text(json.dumps(dict(meta=meta, showcases=shows), separators=(',', ':')))
    for fl in FLOORS:
        rs = [s for s in sweep if s['floor'] == fl]
        gs = [g for s in rs for g in s['groups'] if g['n'] >= 2]
        gap = np.array([abs(g['r_sp'] - g['r_pred']) for g in gs])
        print(f"floor {fl:g}: {len(rs)} runs, converged {sum(s['converged'] for s in rs)}, max residual "
              f"{max(s['residual'] for s in rs):.1e}, unresolved neurons {sum(s['n_unresolved'] for s in rs)}, "
              f"unresolved synapses {sum(s['n_unresolved_synapses'] for s in rs)}, all copies "
              f"{sum(s.get('all_copies', True) for s in rs)}, max identity err "
              f"{max(s.get('identity_err') or 0 for s in rs):.1e}, groups n>=2 {len(gs)}, |r_sp - 1/(1+m)| max "
              f"{gap.max():.1e}, m in [{min(g['m'] for g in gs):.2f}, {max(g['m'] for g in gs):.2f}]")
    for s in shows:
        print(s['id'], 'resolved', s['summary']['n_resolved'], 'unresolved', s['summary']['n_unresolved'], 'groups',
              [g['n'] for g in s['summary']['groups']], 'floored', s['summary']['floored'], 'langevin',
              s['langevin']['rel_err'])
    for f in ('sweep.json', 'show.json'):
        print(f, f"{(OUT / f).stat().st_size / 1024:.0f} kB")


if __name__ == '__main__':
    main()
