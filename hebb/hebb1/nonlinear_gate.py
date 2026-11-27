"""Section 6 gate (plan R5, R9, R10): is the isolated-group identity right, and what does training reach?

Units (each independent; run on Modal by hebb/hebb1/nonlinear_modal.py, or one at a time locally):
  iso    gate (i): solve the isolated-group equation exactly, build each solution as a network of 3 copies with
         zero floor, and measure E[g F], E[F^2], kappa and the between-group moments on an independent iid Gaussian
         bank of 2e6 inputs (no Stein's lemma in the measurement).
  limit  gate (i): the V = 0 limit (klo -> 0) of the exact solutions, against the linear parts.
  train  gate (ii): unrestricted training of N = 30 neurons from random starts under the canonical rule (zero floor,
         as in the engines) on a Gaussian bank (and, from the same start on the same inputs, the linear network);
         analysis of the end state. The same starts are also run with round 1's positive floor 1e-8 on every synapse,
         only to count revivals (hebb/hebb1/compare.py's measure) and compare end states.
  skew   non-Gaussian inputs with equal covariance (skewed up / Gaussian / skewed down), trained the same way.

Commands (repo root):
  OPENBLAS_NUM_THREADS=1 uv run python -m hebb.hebb1.nonlinear_gate unit '{"kind": "train", ...}'   # one unit
  OPENBLAS_NUM_THREADS=1 uv run python -m hebb.hebb1.nonlinear_gate assemble <dir of unit parts>     # -> site/data
"""
from dataclasses import asdict, replace
import json
import math
from pathlib import Path
import sys
import time

import numpy as np
from scipy.optimize import brentq

from hebb import core
from hebb.hebb1 import nonlinear_core as NC, nonlinear_theory as T
from hebb.perron2.parts import enumerate_fast

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / 'site/data/hebb/nonlinear'
GRID = {'pair': ([1, 1, 1], [.6, 0, 0]), 'tilt': ([1, 1.6, 1], [.6, 0, 0]), 'tri': ([1, 1, 1], [.6, .3, .45])}
SETTINGS = [('pair', .15), ('pair', .35), ('tilt', .15), ('tilt', .35), ('tilt', .55), ('tri', .15), ('tri', .35)]
BASE = core.canonical_params()                      # rect, lam = 1, wmin = 1e-8, dt = 0.05
N, S_BANK, EVAL_N = 30, 2048, 200_000
K_SOFT, K_HARD, T_SD = 3.0, 20.0, 0.4
RES, MAX_TIME, LIVE_TOL = 1e-7, 400.0, 1e-6
OLD_FLOOR = 1e-8              # the positive floor of round 1, rerun only to measure revivals (hebb/hebb1/compare.py)
SEEDS = (1, 2, 3)
SKEW_SIGNS = (1, 0, -1)


def sigma(key):
    return core.cov3(*GRID[key])


def pot_of(kind, n, seed):
    if kind == 'homog':
        return NC.make_pot(n, 'homog', klo=K_SOFT)
    if kind == 'hard':
        return NC.make_pot(n, 'homog', klo=K_HARD)
    if kind == 'heterog':
        return NC.make_pot(n, 'heterog', klo=K_SOFT, t_sd=T_SD, seed=seed)
    return NC.make_pot(n, 'linear')


def theory_pot(kind):
    return {'homog': T.TwoSlope(0.0, K_SOFT, 0.0), 'hard': T.TwoSlope(0.0, K_HARD, 0.0)}.get(kind)


def units():
    out = []
    for key, th in SETTINGS:
        for kind in ('homog', 'heterog'):
            for seed in SEEDS:
                out.append(dict(kind='train', key=key, theta=th, pot=kind, seed=seed, floor=BASE.wmin, dt=BASE.dt))
                out.append(dict(kind='train', key=key, theta=th, pot=kind, seed=seed, floor=OLD_FLOOR, dt=BASE.dt))
            out.append(dict(kind='train', key=key, theta=th, pot=kind, seed=1, floor=BASE.wmin, dt=BASE.dt / 2))
        out.append(dict(kind='train', key=key, theta=th, pot='hard', seed=1, floor=BASE.wmin, dt=BASE.dt))
    for th in (.35, .55):
        for seed in SEEDS:
            out.append(dict(kind='skew', theta=th, seed=seed, floor=BASE.wmin))
    for key, th, t, klo, khi in [('pair', .15, 0., K_SOFT, 0.), ('tilt', .35, 0., K_SOFT, 0.), ('tri', .15, 0., K_SOFT, 0.),
                                 ('tri', .15, .3, K_SOFT, 0.), ('tilt', .15, -.3, 2., .1), ('pair', .35, 0., K_HARD, 0.),
                                 ('pair', .15, 0., .01, 0.)]:
        out.append(dict(kind='iso', key=key, theta=th, t=t, klo=klo, khi=khi, seed=0))
    out.append(dict(kind='limit'))
    return out


def unit_name(u):
    return '_'.join(f'{k}{v}' for k, v in sorted(u.items()))


# ------------------------------------------------------------------------------------------------ helpers

def iid_gauss(Sigma, n, rng):
    return rng.standard_normal((n, len(Sigma))) @ np.linalg.cholesky(Sigma).T


def _r(x, d=7):
    return np.round(np.asarray(x, float), d).tolist()


def clean(o):
    """JSON-safe copy: numpy scalars and arrays to Python, non-finite floats to None."""
    if isinstance(o, dict):
        return {str(k): clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [clean(v) for v in o]
    if isinstance(o, np.ndarray):
        return clean(o.tolist())
    if isinstance(o, (np.bool_, bool)):
        return bool(o)
    if isinstance(o, (np.integer, int)):
        return int(o)
    if isinstance(o, (np.floating, float)):
        return float(o) if math.isfinite(o) else None
    return o


def solve_linear(state, C, P, max_time=MAX_TIME, target=RES, check_every=10, min_time=2.5):
    a, b, mi, mb = state
    limit = round(max_time / P.dt)
    r = np.inf
    for n in range(1, limit + 1):
        a, b, _ = core.step(a, b, mi, mb, C, P)
        if (n % check_every == 0 and n * P.dt > min_time) or n == limit:
            r = core.stationarity(a, b, mi, mb, C, P)['r']
            if r < target:
                break
    return (a, b, mi, mb), n, r


def eval_moments(Wii, Wib, pot, sampler, n, chunk=20_000):
    """E[F F^T], E[F g^T] on a fresh sample of n inputs (chunked)."""
    Cii = np.zeros((len(Wii),) * 2); Cib = np.zeros(Wib.shape); m = 0
    while m < n:
        G = sampler(min(chunk, n - m))
        U = NC.equilibrate(Wii, Wib, pot, G)
        Cii += U.T @ U; Cib += U.T @ G; m += len(G)
    return Cii / m, Cib / m


def drift_report(Wii, Wib, Mii, Mib, P, cls, Cii, Cib, r):
    """Fixed-point equations re-evaluated with other moments: resolved-live |moment - theta - lam w|, and for dormant
    (or pinned) synapses the excess moment - theta - lam w (should be <= r)."""
    out = {}
    for name, W, M, Cm, code in (('ii', Wii, Mii, Cii, cls['ii']), ('ib', Wib, Mib, Cib, cls['ib'])):
        live = code == 2
        pin = (code == 1) | (code == 4)
        if name == 'ii':
            live = np.triu(live, 1); pin = np.triu(pin, 1)
        out[f'live_{name}'] = int(live.sum())
        out[f'max_live_err_{name}'] = float(np.abs(Cm - P.theta - P.lam * W)[live].max()) if live.any() else None
        out[f'max_dormant_excess_{name}'] = float((Cm - P.theta - P.lam * W)[pin].max()) if pin.any() else None
    return out


def node_residual(Wii, Wib, pot, G, U, D=None):
    """max_i,s |dE/du_i| at the returned voltages, on the solver's accepted activity pattern (signs of D)."""
    d = Wii.sum(1) + Wib.sum(1)
    k = np.where((U - pot.t if D is None else D) < 0, pot.klo, pot.khi)
    return float(np.abs(U * d - U @ Wii + k * (U - pot.t) - G @ Wib.T).max())


def groups_of(hhat, keep):
    idx = np.flatnonzero(keep)
    if not len(idx):
        return []
    lab = core.clusters_auto(hhat[idx])['labels']
    gs = [idx[lab == k] for k in np.unique(lab)]
    return sorted(gs, key=lambda g: -len(g))


def rescaled_condition(Sigma, h, S, theta_eff):
    """How well h (sum 1, support S) satisfies the principal-submatrix condition of A_eff = Sigma - theta_eff 11^T:
    eigen-residual on S, Rayleigh value c, whether c is the top eigenvalue of A_eff[S,S], the off-support drive
    max (Sigma h)_b - theta_eff, and the L1 distance from h to the top eigenvector of A_eff[S,S] (if positive)."""
    B = len(Sigma)
    A = Sigma - theta_eff
    hS = h[S]
    v = A[np.ix_(S, S)] @ hS
    c = float(v @ hS / (hS @ hS))
    ev, V = np.linalg.eigh(A[np.ix_(S, S)])
    top = V[:, -1] * np.sign(V[:, -1].sum())
    dist, ht = None, None
    if top.min() > 0:
        ht = np.zeros(B); ht[S] = top / top.sum(); dist = float(np.abs(ht - h).sum())
    off = [b for b in range(B) if b not in S]
    return dict(c=c, eig_residual=float(np.abs(v - c * hS).max()), top_eig=float(ev[-1]),
                is_top=bool(abs(c - ev[-1]) <= 1e-3 * max(1.0, abs(ev[-1]))),
                off_drive=float((Sigma @ h)[off].max() - theta_eff) if off else None, dist_to_top=dist,
                top_h=_r(ht) if ht is not None else None)


def curves_for(Wii, Wib, pot, Sigma, h, members, nx=49):
    """Responses of the given neurons along the group's input direction: g(x) = x Sigma h / (h' Sigma h), so h.g = x."""
    s2 = float(h @ Sigma @ h)
    x = np.linspace(-3, 3, nx) * math.sqrt(s2)
    Gl = x[:, None] * (Sigma @ h)[None] / s2
    U = NC.equilibrate(Wii, Wib, pot, Gl)
    return dict(x=_r(x, 5), F=[_r(U[:, i], 5) for i in members])


# ------------------------------------------------------------------------------------------------ train

def analyse_nonlinear(state, G, P, pot, Sigma, r, tpot, eval_sampler, rng_seed):
    Wii, Wib, Mii, Mib = state
    U, Dist = NC.equilibrate(Wii, Wib, pot, G, return_distance=True)
    eq_res = node_residual(Wii, Wib, pot, G, U, Dist)
    S = len(G)
    Cii, Cib = U.T @ U / S, U.T @ G / S
    J = NC.local_embedding(Wii, Wib, pot, G, U, D=Dist)
    hbar = J.mean(0)
    m = hbar.sum(1)
    hhat = hbar / m[:, None]
    a = Wib.sum(1)
    wdir = Wib / a[:, None]
    cls = NC.classify(Wii, Wib, Mii, Mib, P, r, tol=LIVE_TOL)
    unres = np.zeros(N, bool); unres[cls['lost']] = True          # lost: no resolved-live path to an input
    dorm = (cls['ii'] == 4) | (cls['ii'] == 1) | (Mii == 0) | np.eye(N, dtype=bool)
    pinned_all = dorm.all(1) & ((cls['ib'] == 4) | (cls['ib'] == 1) | (Mib == 0)).all(1)
    gs = groups_of(hhat, ~unres)
    lab = -np.ones(N, int)
    parts = T.all_parts(Sigma, P.theta, P.lam, tpot, only_valid=True) if tpot is not None else None
    groups = []
    for k, idx in enumerate(gs):
        lab[idx] = k
        live_in = cls['ib'][idx] == 2
        Sg = [b for b in range(len(Sigma)) if live_in[:, b].mean() > 0.5]
        consistent = bool((live_in == live_in[0]).all())
        hh = hhat[idx].mean(0)
        hw = wdir[idx].mean(0)
        am, mm = float(a[idx].mean()), float(m[idx].mean())
        D = np.sqrt(np.maximum(((U[:, idx, None] - U[:, None, idx]) ** 2).mean(0), 0)).max() if len(idx) > 1 else 0.0
        te = P.theta / mm
        g = dict(n=int(len(idx)), members=idx.tolist(), support=Sg, support_consistent=consistent,
                 h=_r(hh), h_l1_diam=float(np.abs(hhat[idx][:, None] - hhat[idx][None]).sum(2).max()),
                 wdir=_r(hw), wdir_l1_diam=float(np.abs(wdir[idx][:, None] - wdir[idx][None]).sum(2).max()),
                 a=am, a_spread=float(a[idx].max() - a[idx].min()), gain=mm, gain_spread=float(m[idx].max() - m[idx].min()),
                 theta_eff=te, resp_diam=float(D), rms=float(np.sqrt((U[:, idx] ** 2).mean())),
                 mean_F=float(U[:, idx].mean()), lateral_within_live=int(np.triu(cls['ii'][np.ix_(idx, idx)] == 2, 1).sum()),
                 rescaled=rescaled_condition(Sigma, hh, Sg, te) if Sg else None)
        # per-neuron Stein identity (Gaussian inputs, any network): E[g F_i] = Sigma E[dF_i/dg]
        g['stein_bank_err'] = float(np.abs(Cib[idx] - hbar[idx] @ Sigma).max())
        if tpot is not None and Sg:
            s = math.sqrt(hw @ Sigma @ hw)
            kap = T.kappa(tpot, am, s)
            pred = np.maximum(kap * am * (Sigma @ hw) - P.theta, 0)
            res = float(np.abs(P.lam * am * hw - pred).max())
            g['identity'] = dict(kappa=float(kap), kappa_meas=mm / am, residual=res,
                                 residual_eq10=res / (kap * am))     # in the units of equation (10) as printed
            if parts:
                d = [float(np.abs(np.asarray(p['h']) - hw).sum()) for p in parts]
                j = int(np.argmin(d))
                g['nearest_part'] = dict(index=j, l1=d[j], l1_dot=float(np.abs(np.asarray(parts[j]['h']) - hh).sum()),
                                         a_pred=float(parts[j]['a']), a_diff=float(abs(parts[j]['a'] - am)),
                                         top=bool(parts[j]['top']), S=parts[j]['S'], theta_eff_pred=float(parts[j]['theta_eff']))
        groups.append(g)
    # between groups: lateral moments and synapse classes
    cross_m, cross_cls = None, {}
    if len(gs) > 1:
        mask = np.zeros((N, N), bool)
        for i, gi in enumerate(gs):
            for gj in gs[i + 1:]:
                mask[np.ix_(gi, gj)] = True
        cross_m = float(Cii[mask].max())
        cross_cls = {str(c): int((cls['ii'][mask] == c).sum()) for c in (1, 2, 3, 4)}
    # lost neurons (no resolved-live path to an input): decaying (every synapse dormant) or a laterally wired clique whose
    # input synapses are all dormant (its voltages are then held up by the potentials, not driven by the inputs)
    ui = np.flatnonzero(unres)
    unres_stats = None
    if len(ui):
        live_lat = np.triu(cls['ii'][np.ix_(ui, ui)] == 2, 1)
        off = ~np.eye(len(ui), dtype=bool)
        unres_stats = dict(n=int(len(ui)), all_dormant=int(pinned_all[ui].sum()), live_laterals_among=int(live_lat.sum()),
                           live_laterals_to_resolved=int((cls['ii'][np.ix_(ui, np.flatnonzero(~unres))] == 2).sum()),
                           mean_F=float(U[:, ui].mean()), sd_F=float(U[:, ui].std(0).mean()),
                           mean_FF=float(Cii[np.ix_(ui, ui)][off].mean()) if len(ui) > 1 else None,
                           max_input_moment=float(Cib[ui].max()), t_min=float(pot.t[ui].min()), t_max=float(pot.t[ui].max()),
                           max_t_all=float(pot.t.max()), input_conductance_max=float(a[ui].max()),
                           lateral_max=float(Wii[np.ix_(ui, ui)].max()) if len(ui) > 1 else 0.0,
                           above_tmax_fraction=float((Dist[:, ui] >= 0).all(1).mean()),
                           wdir=_r(wdir[ui].mean(0)), permanently_lost=int(np.isin(ui, cls['permanently_lost']).sum()))
        # the lost neurons wired to each other by live lateral synapses (a clique held up by its potentials)
        live_any = (cls['ii'][np.ix_(ui, ui)] == 2).any(1)
        ci = ui[live_any]
        if len(ci):
            lp = np.triu(cls['ii'][np.ix_(ci, ci)] == 2, 1)
            unres_stats['clique'] = dict(n=int(len(ci)), mean_F=float(U[:, ci].mean()), t_max=float(pot.t[ci].max()),
                                         live_pairs=int(lp.sum()), min_live_product=float(Cii[np.ix_(ci, ci)][lp].min()),
                                         max_input_moment=float(Cib[ci].max()), input_conductance_max=float(a[ci].max()),
                                         above_tmax_fraction=float((Dist[:, ci] >= 0).all(1).mean()),
                                         below_tmax_mean=float(np.mean(U[:, ci].mean(1) < pot.t[ci].max())))
    # predicted parts occupied
    occ = None
    if parts is not None:
        occ = []
        for p in parts:
            d = [np.abs(np.asarray(p['h']) - np.asarray(g['wdir'])).sum() for g in groups]
            occ.append(bool(d and min(d) < 1e-3))
    # independent evaluation bank
    Ce_ii, Ce_ib = eval_moments(Wii, Wib, pot, eval_sampler, EVAL_N)
    ev = drift_report(Wii, Wib, Mii, Mib, P, cls, Ce_ii, Ce_ib, r)
    bank = drift_report(Wii, Wib, Mii, Mib, P, cls, Cii, Cib, r)
    curves = []
    for g in groups:
        idx = g['members']
        pick = idx if len(idx) <= 8 else [idx[i] for i in np.linspace(0, len(idx) - 1, 8).round().astype(int)]
        if pot.t.any():
            pick = sorted(pick, key=lambda i: pot.t[i])
        curves.append(dict(members=[int(i) for i in pick], **curves_for(Wii, Wib, pot, Sigma, np.asarray(g['h']), pick)))
    return dict(groups=groups, n_groups=len(groups), n_lost=int(unres.sum()), n_all_dormant=int(pinned_all.sum()),
                n_permanently_lost=len(cls['permanently_lost']), node_residual=eq_res,
                lost=np.flatnonzero(unres).tolist(), lost_stats=unres_stats, labels=lab.tolist(),
                neurons=dict(hhat=_r(hhat, 6), wdir=_r(wdir, 6), a=_r(a, 6), gain=_r(m, 6), t=_r(pot.t, 6)),
                cross_moment_max=cross_m, cross_classes=cross_cls,
                predicted=[dict(S=p['S'], h=_r(p['h']), a=p['a'], theta_eff=p['theta_eff'], kappa_a=p['kappa'] * p['a'],
                                top=p['top'], gap=p['gap'], margin=p['margin'], EF=p['EF'], EF2=p['EF2']) for p in parts] if parts is not None else None,
                predicted_occupied=occ, bank_check=bank, eval_check=ev, curves=curves,
                classes=dict(ii={str(c): int(np.triu(cls['ii'] == c, 1).sum()) for c in (1, 2, 3, 4)},
                             ib={str(c): int((cls['ib'] == c).sum()) for c in (1, 2, 3, 4)}))


def analyse_linear(state, C, P, r, Sigma):
    Wii, Wib, Mii, Mib = state
    cls = core.classify_synapses(Wii, Wib, Mii, Mib, P, r, tol=LIVE_TOL)
    H = cls['H'] if P.wmin == 0 else core.harmonic(Wii, Wib)
    unres = np.zeros(len(H), bool); unres[cls['unresolved_neurons']] = True      # = lost_neurons at zero floor
    gs = groups_of(H, ~unres)
    parts = enumerate_fast(Sigma, P.theta, only_stable=True)
    groups = []
    for idx in gs:
        h = H[idx].mean(0)
        d = [float(np.abs(p['h'] - h).sum()) for p in parts]
        groups.append(dict(n=int(len(idx)), h=_r(h), a=float(Wib[idx].sum(1).mean()),
                           support=[int(b) for b in np.flatnonzero(h > 1e-6)], nearest_l1=min(d) if d else None))
    occ = [bool(any(np.abs(p['h'] - np.asarray(g['h'])).sum() < 1e-3 for g in groups)) for p in parts]
    lab = -np.ones(len(H), int)
    for k, idx in enumerate(gs):
        lab[idx] = k
    return dict(groups=groups, n_groups=len(groups), n_lost=int(unres.sum()), labels=lab.tolist(), H=_r(H, 6),
                predicted=[dict(S=p['S'], h=_r(p['h']), c=p['c']) for p in parts], predicted_occupied=occ)


def train_unit(u):
    Sigma = sigma(u['key'])
    G = NC.gauss_bank(Sigma, S_BANK, seed=u['seed'])
    P = replace(BASE, theta=u['theta'], wmin=u['floor'], dt=u['dt'])
    start = core.create_state(N, len(Sigma), seed=u['seed'])
    pot = pot_of(u['pot'], N, u['seed'])
    t0 = time.time()
    track = {}
    NC.STATS['fallback_samples'] = 0; NC.STATS['lu_fallbacks'] = 0
    st, n, r, _ = NC.train(start, G, P, pot, max_time=MAX_TIME, target=RES, track=track)
    secs = time.time() - t0
    rng = np.random.default_rng(10_000 + u['seed'])
    res = dict(unit=u, steps=n, time=n * P.dt, residual=r, converged=bool(r < RES), seconds=secs, revival=track,
               solver_fallback_samples=NC.STATS['fallback_samples'], solver_lu_fallbacks=NC.STATS['lu_fallbacks'],
               nonlinear=analyse_nonlinear(st, G, P, pot, Sigma, r, theory_pot(u['pot']),
                                           lambda k: iid_gauss(Sigma, k, rng), u['seed']))
    if u['floor'] == BASE.wmin and u['dt'] == BASE.dt and u['pot'] in ('homog', 'heterog'):
        lst, ln, lr = solve_linear(start, Sigma, P)
        res['linear'] = dict(steps=ln, residual=lr, converged=bool(lr < RES), **analyse_linear(lst, Sigma, P, lr, Sigma))
    return res


# ------------------------------------------------------------------------------------------------ skew

def skew_sample(n, rng, signs=SKEW_SIGNS):
    G = np.empty((n, len(signs)))
    for b, s in enumerate(signs):
        G[:, b] = rng.standard_normal(n) if s == 0 else s * (rng.exponential(1.0, n) - 1.0)
    return G


def single_input_a(p, theta, lam=1.0, k=K_SOFT):
    """Single-input group of copies (t = 0, khi = 0): lam a = p + (1 - p) a / (a + k) - theta, p = E[g^2; g > 0]."""
    f = lambda a: p + (1 - p) * a / (a + k) - theta - lam * a
    if f(1e-12) <= 0:
        return None
    return brentq(f, 1e-12, 10.0)


def skew_unit(u):
    G = NC.skew_bank(SKEW_SIGNS, S_BANK, seed=u['seed'])
    C = G.T @ G / len(G)
    P = replace(BASE, theta=u['theta'], wmin=u['floor'])
    start = core.create_state(N, 3, seed=u['seed'])
    pot = pot_of('homog', N, u['seed'])
    t0 = time.time()
    st, n, r, _ = NC.train(start, G, P, pot, max_time=MAX_TIME, target=RES)
    secs = time.time() - t0
    rng = np.random.default_rng(20_000 + u['seed'])
    nl = analyse_nonlinear(st, G, P, pot, C, r, None, lambda k: skew_sample(k, rng), u['seed'])
    lst, ln, lr = solve_linear(start, C, P)
    lin = analyse_linear(lst, C, P, lr, C)
    p_exact = [2 / math.e if s > 0 else (0.5 if s == 0 else 1 - 2 / math.e) for s in SKEW_SIGNS]
    p_bank = [float(np.mean(np.where(G[:, b] > 0, G[:, b] ** 2, 0))) for b in range(3)]
    pred = [dict(p=p, exists=bool(single_input_a(p, u['theta']) is not None), a=single_input_a(p, u['theta']))
            for p in p_exact]
    return dict(unit=u, steps=n, residual=r, converged=bool(r < RES), seconds=secs, nonlinear=nl,
                linear=dict(steps=ln, residual=lr, converged=bool(lr < RES), **lin),
                p_exact=p_exact, p_bank=p_bank, single_input=pred, bank_second_moment=_r(C))


# ------------------------------------------------------------------------------------------------ iso (gate i)

def iso_unit(u, M=2_000_000, chunk=200_000, n_copies=3):
    Sigma = sigma(u['key'])
    tp = T.TwoSlope(u['t'], u['klo'], u['khi'])
    th, lam = u['theta'], BASE.lam
    sols = T.all_parts(Sigma, th, lam, tp, only_valid=False)
    sols = [s for s in sols if s['a'] > 1e-3]           # the a = O(klo) branch is listed by 'limit'
    nets = []
    for s in sols:
        Wib = np.tile(s['w'], (n_copies, 1))
        wl = max(s['EF2'] - th, 0.0) / lam
        Wii = wl * (1 - np.eye(n_copies))
        nets.append((Wii, Wib, NC.Pot(np.full(n_copies, tp.t), np.full(n_copies, tp.klo), np.full(n_copies, tp.khi))))
    B = len(Sigma)
    k = len(sols)
    s1 = np.zeros((k, B)); s2 = np.zeros((k, B)); f2 = np.zeros(k); f4 = np.zeros(k); f1 = np.zeros(k)
    kap = np.zeros(k); copy_err = np.zeros(k); cross = np.zeros((k, k)); cross2 = np.zeros((k, k))
    rng = np.random.default_rng(777 + u['seed'])
    m, node_res = 0, 0.0
    while m < M:
        G = iid_gauss(Sigma, chunk, rng)
        Fs = []
        for j, (Wii, Wib, pot) in enumerate(nets):
            U = NC.equilibrate(Wii, Wib, pot, G)
            node_res = max(node_res, node_residual(Wii, Wib, pot, G, U))
            copy_err[j] = max(copy_err[j], float(np.abs(U - U[:, :1]).max()))
            F = U[:, 0]
            Fs.append(F)
            gF = G * F[:, None]
            s1[j] += gF.sum(0); s2[j] += (gF ** 2).sum(0)
            f1[j] += F.sum(); f2[j] += (F ** 2).sum(); f4[j] += (F ** 4).sum()
            kap[j] += (1 / (sols[j]['a'] + np.where(F < tp.t, tp.klo, tp.khi))).sum()
        Fs = np.array(Fs)
        cross += Fs @ Fs.T; cross2 += (Fs ** 2) @ (Fs ** 2).T
        m += chunk
    rows = []
    for j, s in enumerate(sols):
        EgF = s1[j] / M
        se = np.sqrt(np.maximum(s2[j] / M - EgF ** 2, 0) / M)
        on = np.isin(np.arange(B), s['S'])
        kap_hat = kap[j] / M
        rows.append(dict(S=s['S'], h=_r(s['h']), a=s['a'], theta_eff=s['theta_eff'], kappa=s['kappa'], kappa_a=s['kappa'] * s['a'],
                         top=s['top'], valid=s['valid'], margin=s['margin'],
                         analytic_drive=_r(s['drive']), measured_drive=_r(EgF - th), drive_se=_r(se),
                         on_support_z=float(np.abs((EgF - th - lam * s['w'])[on] / se[on]).max()),
                         on_support_err=float(np.abs((EgF - th - lam * s['w'])[on]).max()),
                         off_support=[dict(b=int(b), drive=float(EgF[b] - th), se=float(se[b])) for b in np.flatnonzero(~on)],
                         kappa_hat=kap_hat, kappa_rel_err=float(abs(kap_hat - s['kappa']) / s['kappa']),
                         stein_err=float(np.abs(EgF - kap_hat * Sigma @ s['w']).max()), stein_se=float(se.max()),
                         EF2=s['EF2'], EF2_hat=f2[j] / M, EF2_se=float(math.sqrt(max(f4[j] / M - (f2[j] / M) ** 2, 0) / M)),
                         EF=s['EF'], EF_hat=f1[j] / M, copy_max_diff=copy_err[j]))
    pairs = []
    for i in range(k):
        for j in range(i + 1, k):
            if not (sols[i]['valid'] and sols[j]['valid'] and sols[i]['top'] and sols[j]['top']):
                continue
            ex = T.between(Sigma, sols[i], tp, sols[j], tp)
            mc = cross[i, j] / M
            pairs.append(dict(r=i, s=j, S_r=sols[i]['S'], S_s=sols[j]['S'], exact=ex, measured=mc,
                              se=float(math.sqrt(max(cross2[i, j] / M - mc ** 2, 0) / M)), theta=th, dead=bool(ex <= th),
                              product_of_means=sols[i]['EF'] * sols[j]['EF']))
    return dict(unit=u, M=M, n_copies=n_copies, solutions=rows, between=pairs, node_residual=node_res)


def limit_unit(u):
    rows = []
    lin_pot = T.TwoSlope(0.0, 0.0, 0.0)
    for key, th in [('pair', .15), ('tilt', .35), ('tri', .35)]:
        Sigma = sigma(key)
        for klo in (3.0, 1.0, .3, .1, .03, .01, .003, .001, 0.0):
            for s in T.all_parts(Sigma, th, BASE.lam, T.TwoSlope(0.0, klo, 0.0), only_valid=False):
                # the linear solutions on the same support (positive eigenvectors of (Sigma - theta 11^T)_SS)
                lin = T.group_solutions(Sigma, th, BASE.lam, lin_pot, s['S'])
                d = [float(np.abs(p['h'] - s['h']).sum()) for p in lin]
                j = int(np.argmin(d)) if d else None
                rows.append(dict(key=key, theta=th, klo=klo, S=s['S'], h=_r(s['h']), a=s['a'], theta_eff=s['theta_eff'],
                                 kappa_a=s['kappa'] * s['a'], top=s['top'], valid=s['valid'], degenerate=bool(s.get('degenerate', False)),
                                 linear_l1=d[j] if d else None, linear_a=float(lin[j]['a']) if d else None,
                                 linear_valid=bool(lin[j]['valid']) if d else None))
    return dict(unit=u, rows=rows)


def run_unit(u):
    return {'train': train_unit, 'skew': skew_unit, 'iso': iso_unit, 'limit': limit_unit}[u['kind']](u)


# ------------------------------------------------------------------------------------------------ assemble

def make_headline(train, iso, limit, skew):
    """The numbers the page quotes, aggregated over units. Coverage is asserted, not assumed."""
    H = {}
    sols = [s for it in iso for s in it['solutions']]
    beyond, mism = 0, 0
    for s in sols:
        for o in s['off_support']:
            pred = s['analytic_drive'][o['b']]
            if abs(pred) > 3 * o['se']:
                beyond += 1
                mism += int((pred > 0) != (o['drive'] > 0))
    offs = [o['drive'] for s in sols if s['valid'] for o in s['off_support']]
    meas_z = [abs(o['drive']) / o['se'] for s in sols for o in s['off_support']]
    pairs = [p for it in iso for p in it['between']]
    H['iso'] = dict(cases=len(iso), candidates=len(sols), valid=sum(s['valid'] for s in sols),
                    valid_top=sum(s['valid'] and s['top'] for s in sols), M=iso[0]['M'], n_copies=iso[0]['n_copies'],
                    max_on_z=max(s['on_support_z'] for s in sols), max_on_err=max(s['on_support_err'] for s in sols),
                    max_kappa_rel=max(s['kappa_rel_err'] for s in sols), max_stein_err=max(s['stein_err'] for s in sols),
                    max_EF2_z=max(abs(s['EF2'] - s['EF2_hat']) / s['EF2_se'] for s in sols),
                    off_checked=sum(len(s['off_support']) for s in sols), off_beyond_3se=beyond, off_sign_mismatch=mism,
                    off_min_measured_z=min(meas_z), off_measured_beyond_3se=sum(z > 3 for z in meas_z),
                    valid_off_max=max(offs, default=None),
                    between=len(pairs), between_max_z=max((abs(p['exact'] - p['measured']) / p['se'] for p in pairs), default=None),
                    between_max=max((p['exact'] for p in pairs), default=None), between_all_dead=all(p['dead'] for p in pairs),
                    between_measured_max_excess=max((p['measured'] - p['theta'] for p in pairs), default=None),
                    copy_max_diff=max(s['copy_max_diff'] for s in sols), node_residual=max(it['node_residual'] for it in iso),
                    klo=sorted({it['unit']['klo'] for it in iso}), t=sorted({it['unit']['t'] for it in iso}),
                    khi=sorted({it['unit']['khi'] for it in iso}))
    rows = limit[0]['rows'] if limit else []
    lim = {}
    for r in rows:
        if r['key'] == 'pair' and r['theta'] == .15 and r['S'] == [0, 1] and r['a'] > 1e-2:
            lim[str(r['klo'])] = dict(theta_eff=r['theta_eff'], kappa_a=r['kappa_a'], a=r['a'], linear_a=r['linear_a'], l1=r['linear_l1'])
    per_k = {}
    for k in sorted({r['klo'] for r in rows}, reverse=True):
        rk = [r for r in rows if r['klo'] == k]
        big = [r for r in rk if r['a'] > 1e-2]
        small = [r for r in rk if r['a'] <= 1e-2]
        matched = [r for r in big if r['linear_l1'] is not None]
        per_k[str(k)] = dict(n=len(rk), big=len(big), small=len(small), big_without_linear=len(big) - len(matched),
                             big_valid_both=sum(bool(r['valid'] and r['linear_valid']) for r in matched),
                             degenerate=sum(r['degenerate'] for r in rk),
                             big_max_l1=max((r['linear_l1'] for r in matched), default=None),
                             big_max_a_rel=max((abs(r['a'] - r['linear_a']) / r['linear_a'] for r in matched), default=None),
                             small_max_a=max((r['a'] for r in small), default=None),
                             small_max_l1=max((r['linear_l1'] for r in small if r['linear_l1'] is not None), default=None))
    ex = max((r for r in rows if r['klo'] == .001 and r['a'] <= 1e-2 and r['linear_l1'] is not None), key=lambda r: r['linear_l1'], default=None)
    H['limit'] = dict(pair_015_S01=lim, per_k=per_k, settings=sorted({(r['key'], r['theta']) for r in rows}),
                      small_example=dict(key=ex['key'], theta=ex['theta'], S=ex['S'], a=ex['a'], h=ex['h'], l1=ex['linear_l1']) if ex else None)
    canon = [r for r in train if r['unit']['floor'] == BASE.wmin and r['unit']['dt'] == BASE.dt]
    for kind in ('homog', 'hard', 'heterog'):
        rs = [r for r in canon if r['unit']['pot'] == kind]
        gs = [g for r in rs for g in r['nonlinear']['groups']]
        assert all(g['rescaled'] for g in gs), 'a group without a resolved support'
        d = dict(runs=len(rs), converged=sum(r['converged'] for r in rs), groups=len(gs), max_steps=max(r['steps'] for r in rs),
                 max_residual=max(r['residual'] for r in rs), node_residual=max(r['nonlinear']['node_residual'] for r in rs),
                 lost=sum(r['nonlinear']['n_lost'] for r in rs), neurons=N * len(rs),
                 permanently_lost=sum(r['nonlinear']['n_permanently_lost'] for r in rs),
                 solver_fallback_samples=sum(r['solver_fallback_samples'] for r in rs),
                 max_resp_diam=max(g['resp_diam'] for g in gs), max_wdir_diam=max(g['wdir_l1_diam'] for g in gs),
                 max_h_diam=max(g['h_l1_diam'] for g in gs), rms_range=[min(g['rms'] for g in gs), max(g['rms'] for g in gs)],
                 max_gain_spread=max(g['gain_spread'] for g in gs),
                 max_eig_residual=max(g['rescaled']['eig_residual'] for g in gs),
                 max_dist_to_top=max(g['rescaled']['dist_to_top'] for g in gs if g['rescaled']['dist_to_top'] is not None),
                 multi_input_groups=sum(len(g['support']) > 1 for g in gs),
                 multi_max_dist_to_top=max((g['rescaled']['dist_to_top'] for g in gs if len(g['support']) > 1), default=None),
                 all_top=all(g['rescaled']['is_top'] for g in gs),
                 max_off_drive=max((g['rescaled']['off_drive'] for g in gs if g['rescaled']['off_drive'] is not None), default=None),
                 theta_eff_over_theta=[min(g['theta_eff'] / r['unit']['theta'] for r in rs for g in r['nonlinear']['groups']),
                                       max(g['theta_eff'] / r['unit']['theta'] for r in rs for g in r['nonlinear']['groups'])],
                 eval_max_live_err=max(x for r in rs for x in (r['nonlinear']['eval_check']['max_live_err_ib'], r['nonlinear']['eval_check']['max_live_err_ii']) if x is not None),
                 max_cross=max((r['nonlinear']['cross_moment_max'] for r in rs if r['nonlinear']['cross_moment_max'] is not None), default=None),
                 max_stein_bank_err=max(g['stein_bank_err'] for g in gs))
        if kind != 'heterog':
            assert all('identity' in g and 'nearest_part' in g for g in gs), 'a homogeneous group was not compared'
            occ_distinct, pred_distinct = set(), set()
            for r in rs:
                key = (r['unit']['key'], r['unit']['theta'])
                for p, o in zip(r['nonlinear']['predicted'], r['nonlinear']['predicted_occupied']):
                    if p['top']:
                        pred_distinct.add(key + (tuple(p['S']),))
                        if o:
                            occ_distinct.add(key + (tuple(p['S']),))
            d.update(max_identity_residual=max(g['identity']['residual_eq10'] for g in gs),
                     max_nearest_part_l1=max(max(g['nearest_part']['l1'], g['nearest_part']['l1_dot']) for g in gs),
                     max_a_diff=max(g['nearest_part']['a_diff'] for g in gs),
                     nearest_all_top=all(g['nearest_part']['top'] for g in gs),
                     max_kappa_meas_rel=max(abs(g['identity']['kappa_meas'] - g['identity']['kappa']) / g['identity']['kappa'] for g in gs),
                     predicted_valid_top=sum(sum(1 for p in r['nonlinear']['predicted'] if p['top']) for r in rs),
                     predicted_occupied=sum(sum(1 for p, o in zip(r['nonlinear']['predicted'], r['nonlinear']['predicted_occupied']) if p['top'] and o) for r in rs),
                     distinct_parts=len(pred_distinct), distinct_parts_occupied=len(occ_distinct))
        un = [(r['unit']['key'], r['unit']['theta'], r['unit']['seed'], r['nonlinear']['lost_stats']) for r in rs if r['nonlinear']['lost_stats']]
        d.update(lost_runs=[dict(key=k, theta=t, seed=s, **st) for k, t, s, st in un],
                 lost_all_dormant=sum(st['all_dormant'] for *_, st in un),
                 lost_in_cliques=sum(st['n'] - st['all_dormant'] for *_, st in un),
                 lost_thetas=sorted({t for _, t, _, _ in un}),
                 between_group_live=sum(int(r['nonlinear']['cross_classes'].get('2', 0)) for r in rs),
                 runs_with_lost=len(un))
        H[kind] = d
    lin = {(r['unit']['key'], r['unit']['theta'], r['unit']['seed']): r['linear'] for r in canon if 'linear' in r}
    H['linear'] = dict(runs=len(lin), lost=sum(x['n_lost'] for x in lin.values()), converged=sum(x['converged'] for x in lin.values()))
    # step check (seed 1, zero floor): same members, supports and lost neurons at dt / 2?
    def sig(r):
        nl = r['nonlinear']
        return (sorted((tuple(sorted(g['members'])), tuple(g['support'])) for g in nl['groups']), tuple(sorted(nl['lost'])))
    ref = {(r['unit']['key'], r['unit']['theta'], r['unit']['pot'], r['unit']['seed']): r for r in canon}
    dt_runs = dt_same = 0; max_change = 0.0
    for r in train:
        u = r['unit']
        if u['floor'] != BASE.wmin or u['dt'] == BASE.dt:
            continue
        r0 = ref[(u['key'], u['theta'], u['pot'], u['seed'])]
        dt_runs += 1
        if sig(r) == sig(r0):
            dt_same += 1
            m0 = {tuple(sorted(g['members'])): g['wdir'] for g in r0['nonlinear']['groups']}
            for g in r['nonlinear']['groups']:
                max_change = max(max_change, float(np.abs(np.subtract(g['wdir'], m0[tuple(sorted(g['members']))])).sum()))
    H['checks'] = dict(dt_runs=dt_runs, dt_same=dt_same, max_wdir_change=max_change, half_dt=BASE.dt / 2,
                       dt_pots=sorted({r['unit']['pot'] for r in train if r['unit']['dt'] != BASE.dt}))
    # the positive floor of round 1 against zero floor, same starts: revivals without a positive drive, and end states
    fl = {}
    for kind in ('homog', 'heterog'):
        e = dict(pairs=0, same_end=0, floor_revived_no_drive=0, floor_runs_affected=0, zero_revived_no_drive=0,
                 zero_runs_affected=0, floor_revived=0, zero_revived=0, floor_lost=0, zero_lost=0, differing=[])
        for r in train:
            u = r['unit']
            if u['pot'] != kind or u['floor'] != OLD_FLOOR:
                continue
            r0 = ref[(u['key'], u['theta'], u['pot'], u['seed'])]
            e['pairs'] += 1
            same = sig(r) == sig(r0)
            e['same_end'] += int(same)
            if not same:
                e['differing'].append(dict(key=u['key'], theta=u['theta'], seed=u['seed'],
                                           zero=[g['n'] for g in r0['nonlinear']['groups']] + [-r0['nonlinear']['n_lost']],
                                           floor=[g['n'] for g in r['nonlinear']['groups']] + [-r['nonlinear']['n_lost']]))
            for tag, x in (('floor', r), ('zero', r0)):
                nr = len(x['revival']['revived_without_positive_drive'])
                e[f'{tag}_revived_no_drive'] += nr; e[f'{tag}_runs_affected'] += int(nr > 0)
                e[f'{tag}_revived'] += len(x['revival']['revived']); e[f'{tag}_lost'] += x['nonlinear']['n_lost']
        fl[kind] = e
    H['floor_compare'] = dict(old_floor=OLD_FLOOR, **fl)
    sk = {}
    for r in skew:
        th = str(r['unit']['theta'])
        e = sk.setdefault(th, dict(runs=0, converged=0, rect=[0, 0, 0], lin=[0, 0, 0], rect_other=0, lin_other=0,
                                   rect_lost=0, lin_lost=0, rect_a=[[], [], []], pred=r['single_input'], p_exact=r['p_exact']))
        e['runs'] += 1; e['converged'] += int(r['converged'] and r['linear']['converged'])
        for g in r['nonlinear']['groups']:
            if len(g['support']) == 1:
                e['rect'][g['support'][0]] += g['n']; e['rect_a'][g['support'][0]].append(g['a'])
            else:
                e['rect_other'] += g['n']
        for g in r['linear']['groups']:
            if len(g['support']) == 1:
                e['lin'][g['support'][0]] += g['n']
            else:
                e['lin_other'] += g['n']
        e['rect_lost'] += r['nonlinear']['n_lost']; e['lin_lost'] += r['linear']['n_lost']
        e['eval_max_live_err'] = max(e.get('eval_max_live_err', 0), max(x for x in (r['nonlinear']['eval_check']['max_live_err_ib'],
                                                                                 r['nonlinear']['eval_check']['max_live_err_ii']) if x is not None))
        e['stein_violation'] = max(e.get('stein_violation', 0), max(g['stein_bank_err'] for g in r['nonlinear']['groups']))
        st = r['nonlinear']['lost_stats']
        if st:
            e['lost_all_dormant'] = e.get('lost_all_dormant', 0) + st['all_dormant']
            e['lost_live_laterals'] = e.get('lost_live_laterals', 0) + st['live_laterals_among']
            e['lost_max_input_moment'] = max(e.get('lost_max_input_moment', -1e9), st['max_input_moment'])
    for e in sk.values():
        e['rect_a'] = [[min(x), max(x)] if x else None for x in e['rect_a']]
    H['skew'] = sk
    return H


def assemble(parts_dir):
    parts = [json.loads(p.read_text()) for p in sorted(Path(parts_dir).glob('*.json')) if p.name != 'MANIFEST.json']
    res = [p['result'] if 'result' in p else p for p in parts]
    by = lambda kind: [r for r in res if r['unit']['kind'] == kind]
    train = by('train')
    summary = []
    for key, th in SETTINGS:
        for kind in ('homog', 'heterog', 'hard'):
            rs = [r for r in train if (r['unit']['key'], r['unit']['theta'], r['unit']['pot']) == (key, th, kind)
                  and r['unit']['floor'] == BASE.wmin and r['unit']['dt'] == BASE.dt]
            if not rs:
                continue
            row = dict(key=key, theta=th, pot=kind, runs=len(rs), converged=sum(r['converged'] for r in rs),
                       groups=[r['nonlinear']['n_groups'] for r in rs], lost=[r['nonlinear']['n_lost'] for r in rs],
                       max_group_resp_diam=max((g['resp_diam'] for r in rs for g in r['nonlinear']['groups']), default=None),
                       max_identity_residual=max((g['identity']['residual'] for r in rs for g in r['nonlinear']['groups'] if 'identity' in g), default=None),
                       max_nearest_part_l1=max((g['nearest_part']['l1'] for r in rs for g in r['nonlinear']['groups'] if 'nearest_part' in g), default=None),
                       max_rescaled_eig_residual=max((g['rescaled']['eig_residual'] for r in rs for g in r['nonlinear']['groups'] if g['rescaled']), default=None),
                       all_rescaled_top=all(g['rescaled']['is_top'] for r in rs for g in r['nonlinear']['groups'] if g['rescaled']),
                       max_rescaled_off_drive=max((g['rescaled']['off_drive'] for r in rs for g in r['nonlinear']['groups'] if g['rescaled'] and g['rescaled']['off_drive'] is not None), default=None),
                       max_cross_moment=max((r['nonlinear']['cross_moment_max'] for r in rs if r['nonlinear']['cross_moment_max'] is not None), default=None),
                       eval_max_live_err=max((x for r in rs for x in (r['nonlinear']['eval_check']['max_live_err_ib'],
                                                                       r['nonlinear']['eval_check']['max_live_err_ii']) if x is not None), default=None),
                       lost_detail=[r['nonlinear']['lost_stats'] for r in rs],
                       linear_groups=[r['linear']['n_groups'] for r in rs if 'linear' in r],
                       linear_lost=[r['linear']['n_lost'] for r in rs if 'linear' in r])
            summary.append(row)
    checks = [dict(key=r['unit']['key'], theta=r['unit']['theta'], pot=r['unit']['pot'], floor=r['unit']['floor'], dt=r['unit']['dt'],
                   converged=r['converged'], groups=[(g['n'], g['wdir']) for g in r['nonlinear']['groups']],
                   lost=r['nonlinear']['n_lost'])
              for r in train if r['unit']['seed'] == 1 and r['unit']['pot'] in ('homog', 'heterog')]
    headline = make_headline(train, by('iso'), by('limit'), by('skew'))
    config = dict(script='hebb/hebb1/nonlinear_gate.py', modal='hebb/hebb1/nonlinear_modal.py', params=asdict(BASE), N=N, B=3,
                  old_floor=OLD_FLOOR,
                  bank=dict(S=S_BANK, kind='scrambled Sobol, normal quantile, antithetic, whitened to exact Sigma'),
                  eval_bank=dict(S=EVAL_N, kind='iid'), potentials=dict(homog=dict(t=0, klo=K_SOFT, khi=0),
                  hard=dict(t=0, klo=K_HARD, khi=0), heterog=dict(t_sd=T_SD, klo=K_SOFT, khi=0)),
                  target_drift=RES, max_time=MAX_TIME, live_tol=LIVE_TOL, grid=GRID, settings=SETTINGS, seeds=SEEDS,
                  clustering='core.clusters_auto on the normalised mean local embedding of resolved neurons')
    OUT.mkdir(parents=True, exist_ok=True)
    gate = dict(config=config, headline=headline, summary=summary, seed1_checks=checks, iso=by('iso'), limit=by('limit')[0]['rows'] if by('limit') else [],
                skew=[dict(unit=r['unit'], converged=r['converged'], steps=r['steps'], p_exact=r['p_exact'], p_bank=r['p_bank'],
                           single_input=r['single_input'],
                           groups=[dict(n=g['n'], support=g['support'], wdir=g['wdir'], a=g['a']) for g in r['nonlinear']['groups']],
                           lost=r['nonlinear']['n_lost'], eval_check=r['nonlinear']['eval_check'],
                           linear=[dict(n=g['n'], support=g['support'], h=g['h']) for g in r['linear']['groups']],
                           linear_lost=r['linear']['n_lost']) for r in by('skew')])
    (OUT / 'gate.json').write_text(json.dumps(clean(gate), allow_nan=False, separators=(',', ':')) + '\n')
    train_rec = dict(config=config, train=[dict(unit=r['unit'], steps=r['steps'], residual=r['residual'], converged=r['converged'],
                                                nonlinear={k: v for k, v in r['nonlinear'].items() if k not in ('curves', 'neurons')},
                                                linear={k: v for k, v in r.get('linear', {}).items() if k != 'H'}) for r in train])
    (OUT / 'gate_runs.json').write_text(json.dumps(clean(train_rec), allow_nan=False, separators=(',', ':')) + '\n')
    # figure data: seed-1 runs at the canonical floor and step
    fig = []
    for r in train:
        u = r['unit']
        if u['seed'] == 1 and u['floor'] == BASE.wmin and u['dt'] == BASE.dt:
            nl = r['nonlinear']
            fig.append(dict(key=u['key'], theta=u['theta'], pot=u['pot'], Sigma=_r(sigma(u['key'])), steps=r['steps'],
                            residual=r['residual'], converged=r['converged'],
                            neurons=nl['neurons'], labels=nl['labels'], lost=nl['lost'],
                            groups=[{k: g[k] for k in ('n', 'support', 'h', 'wdir', 'a', 'gain', 'theta_eff', 'resp_diam', 'h_l1_diam', 'rescaled')}
                                    | ({'nearest_part': g['nearest_part']} if 'nearest_part' in g else {}) for g in nl['groups']],
                            predicted=nl['predicted'], curves=nl['curves'],
                            linear=dict(H=r['linear']['H'], labels=r['linear']['labels'], groups=r['linear']['groups'],
                                        predicted=r['linear']['predicted'], lost=r['linear']['n_lost']) if 'linear' in r else None))
    skew_fig = [r for r in by('skew') if r['unit']['seed'] == 1]
    (OUT / 'runs.json').write_text(json.dumps(clean(dict(config=config, runs=fig, skew=[dict(theta=r['unit']['theta'], p_exact=r['p_exact'],
        nonlinear=dict(neurons=r['nonlinear']['neurons'], labels=r['nonlinear']['labels'], groups=[{k: g[k] for k in ('n', 'support', 'h', 'wdir', 'a')} for g in r['nonlinear']['groups']], curves=r['nonlinear']['curves'], lost=r['nonlinear']['lost']),
        linear=dict(H=r['linear']['H'], labels=r['linear']['labels'], groups=r['linear']['groups'])) for r in skew_fig])),
        allow_nan=False, separators=(',', ':')) + '\n')
    print('wrote gate.json, gate_runs.json and runs.json in', OUT, 'from', len(res), 'parts')


if __name__ == '__main__':
    if sys.argv[1] == 'unit':
        print(json.dumps(run_unit(json.loads(sys.argv[2])), allow_nan=False)[:2000])
    elif sys.argv[1] == 'assemble':
        assemble(sys.argv[2])
    elif sys.argv[1] == 'list':
        for u in units():
            print(json.dumps(u))
