"""Part I, section 5 ("spont"): spontaneous activity of networks trained to a fixed point of the canonical rule.
Rebuild from the repo root (about two minutes on 3 cores):
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 uv run python -m hebb.hebb1.spont_runs     (or .venv/bin/python -m ...)

Writes site/data/hebb/spont/{sweep,show}.json.

Training: core.canonical_params() (rectified rule, unit gains, zero floor), complete potential wiring, zero-mean
synthetic inputs (second moment C = Sigma), random start core.create_state, Euler steps until the drift of every weight
is below RES. Synapses are classified at the final drift bound r (core.classify_synapses): resolved live (lambda w > r)
or dormant (lambda w <= r). A neuron that ends with no resolved live path to an input is "lost" (an
operational definition at the final drift r; its weights are still positive). Lost neurons are counted and left out;
the effect of leaving them out is measured with the actual final weights (field 'actual'), and the lost neurons covered
by section 2's lemma (input moments all at or below theta at the start, lateral weights starting at zero) are counted.

The network analysed: resolved live synapses keep their weight, dormant synapses (lambda w <= r) are set to 0, lost
neurons are removed. The difference from the actual final weights is measured (field 'actual'). On the kept neurons R:
    K = L_II (grounded Laplacian: K_ii = sum_{j != i} w_ij + sum_b w_ib, K_ij = -w_ij),  H = K^-1 W_IB.
Spontaneous state: weights frozen, inputs held at 0, independent white noise of equal strength T in every neuron,
    tau du = -K u dt + sqrt(2 T tau) dW   =>   C_sp = T K^-1  (units T = tau = 1 below).
Evoked second moment (inputs on, no neuron noise): C_ev = H C H^T.
At a fixed point, for i != j:  -lambda T (C_sp^-1)_ij = lambda w_ij = [C_ev,ij - theta]_+   ("identity").
Groups: connected components of the resolved live lateral synapses. For an isolated group of n copies with mixture h,
input conductance a per member and lateral weight w between members (all equal at the fixed point),
    w = a |h|^2,   r_sp = w/(a + w) = 1/(1 + m),  m = 1/|h|^2,
    member variance T (a + w)/(a (a + n w)),  variance of the group mean T/(n a),  evoked variance theta + lambda a/m.
Groups here are connected components of live lateral synapses, so no live synapse leaves a group: whether every
group is a set of exact copies (and so an isolated group of copies) is checked, not assumed.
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
RES, CHECK_EVERY, MAX_TIME, COPY_TOL = 1e-8, 10, 600., 1e-4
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
    r, H = np.inf, None
    for n in range(1, limit + 1):
        a, b, H = core.step(a, b, mi, mb, C, P, previous_H=H)
        if n % CHECK_EVERY == 0 or n == limit:
            r = core.stationarity(a, b, mi, mb, C, P)['r']
            if r < RES and n * P.dt > 2.5:
                break
    return (a, b, mi, mb), n, r, H


def analyse(state, C, P, r, Hprev):
    """Trained network with dormant synapses set to 0 and lost neurons removed; returns (summary, matrices)."""
    a, b, mi, mb = state
    N = len(a)
    cls = core.classify_synapses(a, b, mi, mb, P, r, previous_H=Hprev)
    lost = np.array(cls['lost_neurons'], int)
    R = np.setdiff1d(np.arange(N), lost)
    dormant = np.concatenate([a[np.triu(cls['ii'] == 4, 1)], b[cls['ib'] == 4]])
    Wii = np.where(cls['ii'] == 2, a, 0.0)[np.ix_(R, R)]
    Wib = np.where(cls['ib'] == 2, b, 0.0)[R]
    n = len(R)
    out = dict(N=N, n_resolved=int(n), n_lost=int(len(lost)), n_permanently_lost=len(cls['permanently_lost_neurons']),
               n_dormant=int(len(dormant)), max_dormant=r6(dormant.max()) if len(dormant) else 0.0, residual=r6(r))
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
    # the actual final weights: every synapse at its value; first on R alone, then with the lost neurons that still have
    # a positive path to an input eliminated exactly (Schur complement; exactly disconnected neurons cannot enter a
    # stationary covariance). The lost block is solved after symmetric diagonal scaling, since its weights are tiny.
    Ka = np.diag(a.sum(1) + b.sum(1)) - a
    KR = Ka[np.ix_(R, R)]
    act = dict(corr_sp_R=r6(np.abs(corr(np.linalg.inv(KR)) - Rsp).max()))
    L = np.setdiff1d(lost, cls['permanently_lost_neurons'])
    if len(L):
        KLL, KLR = Ka[np.ix_(L, L)], Ka[np.ix_(L, R)]
        d = 1 / np.sqrt(np.diag(KLL))
        X = d[:, None] * np.linalg.solve(d[:, None] * KLL * d[None, :], d[:, None] * KLR)
        act['corr_sp_all'] = r6(np.abs(corr(np.linalg.inv(KR - KLR.T @ X)) - Rsp).max())
        act['cond_lost_scaled'] = r6(np.linalg.cond(d[:, None] * KLL * d[None, :]))
    else:
        act['corr_sp_all'] = act['corr_sp_R']
    out['actual'] = act
    return out, dict(R=R, lab=lab, K=K, H=H, Csp=Csp, Cev=Cev, Wib=Wib)


def train(C, N, theta, seed):
    P = replace(BASE, theta=theta)
    state, steps, r, H = solve(core.create_state(N, len(C), seed=seed), C, P)
    return state, P, steps, r, H


def sweep_unit(arg):
    fam, theta, seed = arg
    C = FAMILIES[fam][1]()
    state, P, steps, r, H = train(C, N_SWEEP, theta, seed)
    s, _ = analyse(state, C, P, r, H)
    # section 2's lemma (lateral weights start at zero): a neuron whose input moments (C h_i)_b all start at or below
    # theta keeps its mixture and no synapse of it ever grows
    _, b0, _, _ = core.create_state(N_SWEEP, len(C), seed=seed)
    below = np.flatnonzero((b0 / b0.sum(1, keepdims=True) @ C).max(1) <= theta)
    lost = set(core.classify_synapses(*state, P, r, previous_H=H)['lost_neurons'])
    s.update(n_start_below=int(len(below)), n_lost_start_below=int(len(lost & set(below.tolist()))))
    return dict(family=fam, kind=FAMILIES[fam][0], theta=theta, seed=seed, steps=steps,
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
    state, P, steps, r, H = train(C, sc['N'], sc['theta'], sc['seed'])
    s, x = analyse(state, C, P, r, H)
    o = np.lexsort((np.arange(len(x['lab'])), x['lab']))
    ix = np.ix_(o, o)
    Cl, cfg = langevin(x['K'][ix], sc['seed'])
    Ci = x['Csp'][ix]
    return dict(id=sc['id'], label=sc['label'], family=sc['family'], theta=sc['theta'], seed=sc['seed'], B=len(C),
                steps=steps, summary=s,
                labels=x['lab'][o].tolist(), Sigma=rnd(C), H=rnd(x['H'][o], 6), K=rnd(x['K'][ix], 7),
                Csp=rnd(Ci, 6), Cev=rnd(x['Cev'][ix], 6),
                langevin=dict(cfg, rel_err=r6(np.linalg.norm(Cl - Ci) / np.linalg.norm(Ci)),
                              max_abs_corr_err=r6(np.abs(corr(Cl) - corr(Ci)).max())))


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    grid = [(f, th, sd) for f in FAMILIES for th in THETAS for sd in SEEDS]
    with mp.get_context('fork').Pool(3) as pool:
        sweep = pool.map(sweep_unit, grid, chunksize=4)
        shows = pool.map(show_unit, SHOWCASES, chunksize=1)
    meta = dict(
        script='hebb/hebb1/spont_runs.py',
        rule='core.canonical_params(): dw/dt = [E(u_i u_j) - theta]_+ - lambda w, lambda = 1, unit gains, dt = 0.05, '
             'zero floor, complete potential wiring; start core.create_state(N, B, seed) (ib_scale 0.2)',
        res=RES, copy_tol=COPY_TOL, thetas=THETAS, seeds=SEEDS, N_sweep=N_SWEEP,
        units='T = tau = 1; inputs zero-mean, so the second moment C equals the covariance Sigma',
        reading='resolved live synapses (lambda w > r) keep their weight, dormant ones (lambda w <= r) -> 0; lost neurons '
                '(no resolved live path to an input) are left out and counted in n_lost',
        n_lost='lost neurons (ended with no resolved live path to an input); n_dormant, max_dormant: number and largest '
               'weight of the dormant synapses set to 0; n_start_below: neurons whose input moments all start at or below '
               'theta (section 2 lemma: lost for good); n_lost_start_below: lost neurons of that kind',
        fields={
            'identity_err': 'max over resolved pairs i != j of |-lambda (C_sp^-1)_ij - [C_ev,ij - theta]_+|',
            'groups[]': 'connected components of resolved live lateral synapses, largest first: n, mean mixture h, '
                        'support S, m = 1/|h|^2, a (member-mean input conductance), c = lambda a, spread (max L1 of a '
                        'member from h), eig_res = max_S |(A h)_b - c h_b|, off_max = max off S of (A h)_b, w (mean '
                        'lateral weight between members), w_pred = a |h|^2, r_sp (mean pairwise correlation at rest), '
                        'r_pred = 1/(1 + m), r_wa = w/(a + w), r_ev (evoked), ev_var, sp_var (member variance at rest), '
                        'sp_mean_var (variance of the group mean at rest) with their predictions',
            'r_sp_between_absmax': 'largest |correlation at rest| between members of different groups',
            'actual': 'max change of the correlations at rest on R when the actual final weights are used instead: '
                      'corr_sp_R on R alone (dormant synapses kept), corr_sp_all with the lost neurons kept too '
                      '(eliminated by Schur complement; exactly disconnected ones excluded), cond_lost_scaled the condition number '
                      'of the diagonally scaled lost block',
            'langevin': 'Euler-Maruyama simulation of the spontaneous dynamics of the analysed network; rel_err = Frobenius relative '
                        'error of the sample covariance against K^-1',
        })
    (OUT / 'sweep.json').write_text(json.dumps(dict(meta=meta, runs=sweep), separators=(',', ':'), allow_nan=False))
    (OUT / 'show.json').write_text(json.dumps(dict(meta=meta, showcases=shows), separators=(',', ':'), allow_nan=False))
    rs = sweep
    gs = [g for s in rs for g in s['groups'] if g['n'] >= 2]
    gap = np.array([abs(g['r_sp'] - g['r_pred']) for g in gs])
    print(f"{len(rs)} runs, converged {sum(s['converged'] for s in rs)}, max residual {max(s['residual'] for s in rs):.1e}, "
          f"lost neurons {sum(s['n_lost'] for s in rs)} (exactly disconnected {sum(s['n_permanently_lost'] for s in rs)}), "
          f"max dormant weight {max(s['max_dormant'] for s in rs):.1e}, all copies {sum(s.get('all_copies', True) for s in rs)}, "
          f"max identity err {max(s.get('identity_err') or 0 for s in rs):.1e}, groups n>=2 {len(gs)}, "
          f"|r_sp - 1/(1+m)| max {gap.max():.1e}, m in [{min(g['m'] for g in gs):.2f}, {max(g['m'] for g in gs):.2f}], "
          f"actual: R {max(s['actual']['corr_sp_R'] for s in rs if 'actual' in s):.1e}, "
          f"all {max((s['actual']['corr_sp_all'] or 0) for s in rs if 'actual' in s):.1e}")
    for s in shows:
        print(s['id'], 'resolved', s['summary']['n_resolved'], 'groups',
              [g['n'] for g in s['summary']['groups']], 'lost', s['summary']['n_lost'], 'actual', s['summary']['actual'], 'langevin',
              s['langevin']['rel_err'])
    for f in ('sweep.json', 'show.json'):
        print(f, f"{(OUT / f).stat().st_size / 1024:.0f} kB")


if __name__ == '__main__':
    main()
