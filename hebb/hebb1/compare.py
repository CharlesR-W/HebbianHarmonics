"""Rebuild all Part I rule comparisons from the repo root:
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 uv run python -m hebb.hebb1.compare
"""
from dataclasses import asdict, replace
from itertools import product
import json
from pathlib import Path

import numpy as np
from hebb import core
from hebb.perron2.parts import enumerate_fast

OUT = Path(__file__).resolve().parents[2] / 'site/data/hebb/rule_compare.json'
BASE = core.canonical_params()
FLOORS = (0., 1e-8)
RES, MAX_TIME, CHECK_EVERY = 1e-7, 300, 10
LIVE_TOL, COPY_TOL, CROSS_TOL, END_TOL = 1e-6, 1e-4, 1e-8, 1e-4
GRID = {'pair': ([1, 1, 1], [.6, 0, 0]), 'tilt': ([1, 1.6, 1], [.6, 0, 0]),
        'tri': ([1, 1, 1], [.6, .3, .45])}
SEED_CASES = [('pair', .35), ('tilt', .55), ('tri', .15), ('tri', .75)]


def solve(state, C, P, max_time=MAX_TIME, target=RES, min_time=2.5):
    a, b, mi, mb = state
    limit = round(max_time / P.dt)
    for n in range(1, limit + 1):
        a, b, _ = core.step(a, b, mi, mb, C, P)
        if (n % CHECK_EVERY == 0 and n * P.dt > min_time) or n == limit:
            r = core.stationarity(a, b, mi, mb, C, P)['r']
            if r < target:
                break
    return (a, b, mi, mb), n, r


def assess(state, C, P, r, parts, ring_tol):
    a, b, mi, mb = state
    cls = core.classify_synapses(a, b, mi, mb, P, r, tol=LIVE_TOL)
    H = cls['H'] if P.wmin == 0 else core.harmonic(a, b, P)
    keep = np.ones(len(H), bool); keep[cls['unresolved_neurons']] = False
    H = H[keep]
    labels = core.clusters_auto(H)['labels'] if len(H) else np.array([], int)
    groups, max_diam = [], 0.
    for k in np.unique(labels):
        X = H[labels == k]; h = X.mean(0)
        groups.append(dict(n=len(X), h=h.tolist()))
        max_diam = max(max_diam, float(np.abs(X[:, None] - X).sum(2).max()))
    means = np.array([g['h'] for g in groups]).reshape(-1, len(C))
    pred = np.array([q['h'] for q in parts]).reshape(-1, len(C))
    d = abs(means[:, None] - pred).sum(2)
    worst = float(d.min(1).max()) if d.size else None
    empty = len(pred) - int((d < ring_tol).any(0).sum())
    between = means @ (C - P.theta) @ means.T
    cross = float(between[np.triu_indices(len(means), 1)].max()) if len(means) > 1 else None
    all_pinned = ((a <= P.wmin).all(1) & (b <= P.wmin).all(1)).sum()
    return dict(groups=groups, n_groups=len(groups), n_unresolved=len(cls['unresolved_neurons']), n_all_pinned=int(all_pinned),
                n_lost=len(cls['lost_neurons']) if P.wmin == 0 else None,
                n_permanently_lost=len(cls['permanently_lost_neurons']) if P.wmin == 0 else None,
                n_empty=empty, worst_l1=worst, all_on=worst is not None and worst < ring_tol,
                all_occupied=len(pred) > 0 and empty == 0, max_group_l1_diameter=max_diam,
                max_between_drive=cross, copies_nonpositive=bool(keep.all() and len(groups) and
                    max_diam <= COPY_TOL and (cross is None or cross <= CROSS_TOL)))


def cases():
    for key, theta in product(GRID, [.15, .35, .55, .75]):
        yield 'grid', key, theta, 0, core.cov3(*GRID[key])
    for rho, theta in product([round(-.45 + i * .15, 2) for i in range(10)],
                              [round(.08 + i * .1, 2) for i in range(8)]):
        yield 'phase', rho, theta, 0, core.cov3(corr=(rho, .3, .3))
    for (key, theta), seed in product(SEED_CASES, range(1, 11)):
        yield 'seeds', key, theta, seed, core.cov3(*GRID[key])


def uniform_distance(state1, state2):
    return float(max(np.max(np.abs(x-y)) for x, y in zip(state1[:2], state2[:2])))


def fp_map_error(state, C, P):
    a, b, mi, mb = state; HC = core.harmonic(a, b, P); m = HC @ C
    err = 0.
    for moment, mask in [(m @ HC.T, mi), (m, mb)]:
        D = moment[mask.astype(bool)] - P.theta
        err = max(err, float(np.abs(np.maximum(P.wmin, D / P.lam) -
                                    np.maximum(P.wmin, np.maximum(D, 0) / P.lam)).max()))
    return err


def counterexample():
    C = np.eye(2); x = np.array([3, 9, 1, 1, 9]) / 16
    mi = 1 - C; mb = np.ones((2, 2)); P = replace(BASE, theta=3/16, wmin=0.)
    state = lambda y: (mi*y[0], y[1:].reshape(2, 2), mi, mb)

    def drift(y):
        a, b, *_ = core.drift(*state(y), C, P)
        return np.r_[a[0, 1], b.ravel()]

    eps = 1e-6
    J = np.column_stack([(drift(x+eps*v)-drift(x-eps*v))/(2*eps) for v in np.eye(5)])
    ev, V = np.linalg.eig(J)
    H = core.harmonic(*state(x)[:2]); trials = []; directions = []
    for k in np.argsort(ev.real):
        if ev[k].real <= 0:
            continue
        v = V[:, k].real; v /= np.max(abs(v))
        v *= np.sign(v[np.flatnonzero(abs(v) > .1)[0]])
        directions.append(dict(eigenvalue=float(ev[k].real), v=v.tolist()))
        for floor, sign in product(FLOORS, (-1, 1)):
            p = replace(P, wmin=floor)
            # A saddle perturbation must be followed beyond its initially small drift.
            W, n, r = solve(state(x + sign*1e-4*v), C, p, min_time=80, target=1e-11)
            trials.append(dict(floor=floor, sign=sign, direction=len(directions)-1, steps=n, residual=r,
                               H=core.harmonic(*W[:2]).tolist(), Wii=W[0].tolist(), Wib=W[1].tolist()))
    return dict(C=C.tolist(), theta=P.theta, lam=P.lam, zero_floor_weights=x.tolist(),
                coordinates=['w01', 'w0b0', 'w0b1', 'w1b0', 'w1b1'], H=H.tolist(),
                between_drive=float(H[0] @ (C-P.theta) @ H[1]), drift=drift(x).tolist(),
                residual=core.stationarity(*state(x), C, P)['r'], difference_step=eps,
                jacobian=J.tolist(), eigenvalues_real=sorted(ev.real.tolist()),
                max_abs_imag=float(np.max(abs(ev.imag))), perturbation_linf=1e-4,
                unstable_directions=directions, perturbation_runs=trials)


def revival_sweep():
    """At the first dip record max_b (C h)_b-theta. This also bounds *every*
    lateral drive at frozen h, since another neuron's H is a probability vector."""
    N, B, cut = 60, 3, 1e-4
    rows = []; paired = []
    for rho, k, seed in product([0., .6], range(17), range(4)):
        theta = k/20; C = core.cov3(corr=(rho, 0, 0)); seen = []
        for floor in FLOORS:
            P = replace(BASE, wmin=floor, theta=theta)
            a, b, mi, mb = core.create_state(N, B, seed=seed)
            high = np.full(N, np.nan); recovered = np.zeros(N, bool)
            for n in range(1, 2001):
                peak = np.maximum(a.max(1), b.max(1)); dip = (peak < cut) & np.isnan(high)
                da, db, H, a, b = core.drift(a, b, mi, mb, C, P)
                if dip.any(): high[dip] = (H[dip] @ C).max(1) - theta
                recovered |= (~np.isnan(high)) & (peak > 10*cut)
                r = max(abs(np.where((a == floor) & (da < 0), 0., da)).max(),
                        abs(np.where((b == floor) & (db < 0), 0., db)).max())
                a = np.maximum(floor, a + P.dt*da)*mi; b = np.maximum(floor, b + P.dt*db)*mb
                if n > 2 and r < RES: break
            r = core.stationarity(a, b, mi, mb, C, P)['r']
            lost = core.classify_synapses(a,b,mi,mb,P,r)['unresolved_neurons']
            neg = np.flatnonzero(recovered & (high <= 0)).tolist()
            seen.append(set(neg))
            rows.append(dict(rho=rho, theta=theta, seed=seed, floor=floor, steps=n, residual=r,
                             dipped=int(np.isfinite(high).sum()), recovered=int(recovered.sum()),
                             no_positive_frozen_drive=neg, lost=lost))
        paired.append(len(seen[1] - seen[0]))
    summaries = []
    for floor in FLOORS:
        rs = [x for x in rows if x['floor'] == floor]
        sums = lambda name: sum(len(x[name]) if isinstance(x[name],list) else x[name] for x in rs)
        summaries.append(dict(floor=floor, runs=len(rs), dipped=sums('dipped'), recovered=sums('recovered'),
                              no_positive_frozen_drive=sums('no_positive_frozen_drive'),
                              affected_runs=sum(bool(x['no_positive_frozen_drive']) for x in rs), lost=sums('lost'),
                              converged=sum(x['residual']<RES for x in rs)))
    return dict(dip_below=cut, revival_above=10*cut, max_steps=2000, target_drift=RES,
                summary=summaries, floor_only_events=sum(paired), rows=rows)


def main():
    rows, pairs, dt_checks = [], [], []
    for suite, key, theta, seed, C in cases():
        start = core.create_state(60, 3, seed=seed); parts = enumerate_fast(C, theta, only_stable=True)
        ring_tol = .1 if suite == 'phase' else .05
        for floor in FLOORS:
            ends = {}; ids = dict(suite=suite, key=key, theta=theta, seed=seed, floor=floor)
            for rule in ('signed', 'rect'):
                P = replace(BASE, rule=rule, theta=theta, wmin=floor)
                end, n, r = solve(start, C, P)
                ends[rule] = end
                row = dict(**ids, rule=rule, steps=n, residual=r, converged=r < RES,
                           predicted=[dict(S=p['S'], h=p['h'].tolist()) for p in parts],
                           **assess(end, C, P, r, parts, ring_tol))
                rows.append(row)
            diff = uniform_distance(ends['signed'], ends['rect'])
            pairs.append(dict(**ids, weight_linf=diff, same=diff <= END_TOL,
                              both_converged=all(row['converged'] for row in rows[-2:]),
                              map_error=max(fp_map_error(e, C, P) for e in ends.values())))
            if suite == 'grid' and floor == BASE.wmin:
                p2 = replace(P, dt=P.dt/2); end2, n2, r2 = solve(start, C, p2)
                dt_checks.append(dict(**ids, half_dt=p2.dt, steps=n2, residual=r2,
                    weight_linf=uniform_distance(ends['rect'], end2), **assess(end2, C, p2, r2, parts, ring_tol)))
    summary = []
    for suite, floor, rule in product(('grid','phase','seeds'), FLOORS, ('signed','rect')):
        runs = [x for x in rows if (x['suite'], x['floor'], x['rule']) == (suite, floor, rule)]
        summary.append(dict(suite=suite, floor=floor, rule=rule, n=len(runs),
            converged=sum(x['converged'] for x in runs), on=sum(x['all_on'] for x in runs),
            occupied=sum(x['all_occupied'] for x in runs), groups=sum(x['n_groups'] for x in runs),
            predicted=sum(len(x['predicted']) for x in runs), empty=sum(x['n_empty'] for x in runs),
            lost=sum(x['n_lost'] for x in runs) if floor == 0 else None,
            permanently_lost=sum(x['n_permanently_lost'] for x in runs) if floor == 0 else None,
            unresolved=sum(x['n_unresolved'] for x in runs), copies=sum(x['converged'] and x['copies_nonpositive'] for x in runs),
            worst_l1=max(x['worst_l1'] for x in runs if x['worst_l1'] is not None),
            pairs_different=sum(not x['same'] and x['both_converged'] for x in pairs if (x['suite'],x['floor'])==(suite,floor))))
    pair_summary = []
    for floor in FLOORS:
        matched = [x for x in pairs if x['floor'] == floor and x['both_converged']]
        pair_summary.append(dict(floor=floor, n=len(matched), same=sum(x['same'] for x in matched),
                                 different=sum(not x['same'] for x in matched),
                                 map_error=max(x['map_error'] for x in matched)))
    out = dict(config=dict(script='hebb/hebb1/compare.py', params=asdict(BASE), floors=FLOORS, N=60, B=3,
        means=[0,0,0], p=1, ii_scale=0, ib_scale=.2, rng='core.create_state / mulberry32',
        grid=GRID, phase_variances=[1,1,1], phase_r13=.3, phase_r23=.3, seed_cases=SEED_CASES,
        target_drift=RES, max_time=MAX_TIME, check_every_steps=CHECK_EVERY, live_tol=LIVE_TOL,
        clustering='clusters_auto on resolved neurons only', grid_ring_l1=.05, phase_ring_l1=.1,
        copy_l1_diameter=COPY_TOL, between_drive_tol=CROSS_TOL, same_weights_linf=END_TOL),
        summary=summary, pair_summary=pair_summary, runs=rows, matched_pairs=pairs,
        half_step_grid=dt_checks, counterexample=counterexample(), revival=revival_sweep())
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text(json.dumps(out, allow_nan=False, separators=(',', ':')) + '\n')
    print('Wrote', OUT, 'with', len(rows), 'runs and', len(pairs), 'paired comparisons.')


if __name__ == '__main__':
    main()
