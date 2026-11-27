"""Nonlinear neurons from an on-site potential, trained with the canonical rule on every synapse.

    E(u; g)  = 1/2 sum_{i<j} w_ij (u_i - u_j)^2 + 1/2 sum_{i,b} w_ib (u_i - g_b)^2 + sum_i V_i(u_i)
    V_i(u)   = klo_i/2 (u - t_i)_-^2 + khi_i/2 (u - t_i)_+^2
    u = F(g) = argmin_u E(u; g)          (equilibrium: hebb/onsite.py's exact semismooth Newton solver)
    dw_ij/dt = [E_g(F_i F_j) - theta]_+ - lambda w_ij,   dw_ib/dt = [E_g(F_i g_b) - theta]_+ - lambda w_ib

Expectations are plain (uncentred) means over a fixed input bank G. Numerics: projected Euler with the
projected floor of plan R2 (w <- max(f, w + dt drift)) on every potential synapse, as in hebb/core.py's
canonical mode; only the equilibrium (and so the moments) differ from the linear engine. With every
klo = khi = 0 the drift equals core.drift(rule='rect') with C = G^T G / S (checked in selftest).

Selftest (repo root): OPENBLAS_NUM_THREADS=1 uv run python -m hebb.hebb1.nonlinear_core
"""
from dataclasses import dataclass, replace

import numpy as np
from scipy.special import ndtri
from scipy.stats import qmc

from hebb import core, onsite


@dataclass
class Pot:
    t: np.ndarray
    klo: np.ndarray
    khi: np.ndarray

    @property
    def linear(self):
        return not (np.any(self.klo) or np.any(self.khi))


def make_pot(N, kind='homog', klo=3.0, khi=0.0, t_sd=0.4, seed=0):
    """'linear' (V = 0), 'homog' (every neuron t = 0) or 'heterog' (t_i ~ N(0, t_sd^2), seeded)."""
    if kind == 'linear':
        return Pot(np.zeros(N), np.zeros(N), np.zeros(N))
    t = np.zeros(N) if kind == 'homog' else t_sd * np.random.default_rng(1000 + seed).standard_normal(N)
    return Pot(t, np.full(N, float(klo)), np.full(N, float(khi)))


def _sym_pow(M, p):
    lam, V = np.linalg.eigh(M)
    return (V * lam ** p) @ V.T


def gauss_bank(Sigma, S=2048, seed=0):
    """Zero-mean Gaussian bank with second moment exactly Sigma: scrambled Sobol points (S/2) mapped through
    the normal quantile, completed antithetically (so every odd moment of g vanishes), then whitened."""
    B = len(Sigma)
    U = qmc.Sobol(B, scramble=True, seed=seed).random(S // 2)
    Z = ndtri(np.clip(U, 1e-12, 1 - 1e-12))
    G = np.vstack([Z, -Z])
    M = G.T @ G / len(G)
    return G @ _sym_pow(M, -0.5) @ _sym_pow(Sigma, 0.5)


def skew_bank(signs, S=2048, seed=0):
    """Independent unit-variance zero-mean inputs, each +1 (centred Exp(1): skewed up), 0 (Gaussian) or -1
    (minus a centred Exp(1)). Scrambled Sobol through the quantile functions, then exactly centred and scaled."""
    B = len(signs)
    U = np.clip(qmc.Sobol(B, scramble=True, seed=seed).random(S), 1e-12, 1 - 1e-12)
    G = np.empty_like(U)
    for b, s in enumerate(signs):
        G[:, b] = ndtri(U[:, b]) if s == 0 else s * (-np.log1p(-U[:, b]) - 1.0)
    G -= G.mean(0)
    G /= np.sqrt((G * G).mean(0))
    return G


def equilibrate_ref(Wii, Wib, pot: Pot, G, U0=None):
    """hebb/onsite.py's solver, unchanged (the reference)."""
    net = onsite.Net(A=Wib, t=pot.t, klo=pot.klo, khi=pot.khi, W=Wii)
    return onsite.equilibrate(net, G, U0=U0)


def gth_solve(Wii, c, R):
    """Solve (diag(Wii 1 + c_s) - Wii) X_s = R_s for every sample s without cancellation (Grassmann-Taksar-Heyman /
    star-mesh elimination: every pivot is recomputed as the sum of the remaining conductances plus the anchor, so
    nothing nearly equal is ever subtracted). Wii (N, N) lateral conductances, c (m, N) conductances to fixed nodes
    (inputs and active potentials), R (m, N, q) the currents they inject. Accurate even when a strongly coupled set
    is anchored only by conductances many orders of magnitude smaller (a zero-floor network whose input synapses are
    decaying); a plain LU solve loses the common voltage of such a set."""
    m, N = c.shape
    A = np.broadcast_to(Wii, (m, N, N)).copy()
    c = c.astype(float, copy=True)
    R = R.astype(float, copy=True)
    for i in range(N):
        edge = A[:, i + 1:, i].copy()
        d = A[:, i, i + 1:].sum(1) + c[:, i]
        if not (d > 0).all():
            raise FloatingPointError('a neuron with no positive path to an input or an active potential')
        A[:, i, i + 1:] /= d[:, None]
        R[:, i] /= d[:, None]
        frac = c[:, i] / d
        if i + 1 < N:
            A[:, i + 1:, i + 1:] += edge[:, :, None] * A[:, i, None, i + 1:]
            j = np.arange(i + 1, N)
            A[:, j, j] = 0.0
            c[:, i + 1:] += edge * frac[:, None]
            R[:, i + 1:] += edge[:, :, None] * R[:, i, None, :]
    for i in range(N - 2, -1, -1):
        R[:, i] += np.einsum('mj,mjq->mq', A[:, i, i + 1:], R[:, i + 1:])
    return R


STATS = dict(fallback_samples=0, lu_fallbacks=0)


def equilibrate(Wii, Wib, pot: Pot, G, U0=None, full_steps=12, max_iter=200, return_distance=False):
    """Exact equilibrium by the semismooth Newton (active-set) iteration of hebb/onsite.py: on the current activity
    pattern (which neurons sit below their threshold) the node equations are the linear system
    (L + diag k) u = r + k t; its solution, computed by gth_solve (no cancellation when some anchors are tiny, as in
    a zero-floor network), is the full Newton step. A sample is accepted when that solution has the pattern it was
    solved with, which makes it the exact equilibrium up to roundoff (the acceptance test of onsite_engine.js). A gradient
    test would not do: with weak anchors a wrong common voltage leaves a tiny gradient. Full steps can cycle when a set
    of neurons is anchored only by tiny conductances; after full_steps those samples continue with an exact line search
    on the energy along the Newton direction (a descent method on a strictly convex function), and any still not
    accepted after max_iter finish with onsite.py's damped iteration (counted in STATS). With return_distance, also
    returns the signed distances D = u - t of the accepted solution, whose signs are the activity pattern; use them, not
    the rounded voltages, wherever the pattern matters (a neuron held at its threshold by its potential while only tiny
    conductances pull it has u - t far below the resolution of u)."""
    N, S = len(Wii), len(G)
    a = Wib.sum(1)
    rhs = G @ Wib.T
    if pot.linear:
        U = gth_solve(Wii, a[None], rhs.T[None])[0].T
        return (U, U - pot.t) if return_distance else U
    t, klo, khi = pot.t, pot.klo, pot.khi
    if U0 is None:
        kbar = 0.5 * (klo + khi)
        U = gth_solve(Wii, np.broadcast_to(a + kbar, (S, N)), (rhs + kbar * t)[..., None])[..., 0]
    else:
        U = U0.copy()
    dlat = Wii.sum(1)
    L = np.diag(dlat + a) - Wii
    pw = (np.int64(1) << np.arange(N, dtype=np.int64)) if N <= 62 else None
    diag = np.arange(N)

    B = Wib.shape[1]
    ct = (Wii * (t[None, :] - t[:, None])).sum(1)       # sum_j w_ij (t_j - t_i)

    def target(k, below, Gs):
        """Solve the node equations of the given activity pattern for v = u - t: (L + diag k_s) v_s = R_s with
        R_si = sum_b w_ib (g_sb - t_i) + sum_j w_ij (t_j - t_i), formed from exact differences, so the sign of a
        neuron's distance to its threshold is right even when that distance is far below the resolution of u (a
        neuron held at its threshold by its potential while only tiny conductances pull it). Where some neuron's anchor
        share (a_i + k_i)/(d_i + k_i) is below 1e-6, GTH harmonic weights instead (see below); otherwise LU (one factor
        per activity pattern when patterns are few, else one batched solve). Returns (u, v)."""
        gdiff = Gs[:, None, :] - t[None, :, None]                  # g_sb - t_i
        R = (Wib[None] * gdiff).sum(2) + ct
        Vv = np.empty_like(R)
        weak = ((a + k) < 1e-6 * (dlat + a + k)).any(1)
        if weak.any():
            # a strongly coupled set anchored only by tiny conductances: the shifted right side would carry O(1)
            # lateral terms whose rounding swamps the anchors, so take GTH harmonic weights H of the augmented network
            # (inputs and active potentials as fixed nodes) and v_i = sum_c H_ic (value_c - t_i) from exact differences
            kw = k[weak]; mw = len(kw)
            Rm = np.concatenate([np.broadcast_to(Wib, (mw, N, B)), kw[:, :, None] * np.eye(N)[None]], axis=2)
            Hh = gth_solve(Wii, a + kw, Rm)
            Vv[weak] = (Hh[..., :B] * gdiff[weak]).sum(2) + (Hh[..., B:] * (t[None, None, :] - t[None, :, None])).sum(2)
        idx_ok = np.flatnonzero(~weak)
        if len(idx_ok):
            kk, bb, RR = k[idx_ok], below[idx_ok], R[idx_ok]
            m = len(idx_ok)
            if pw is not None:
                uniq, inv = np.unique(bb.astype(np.int64) @ pw, return_inverse=True)
            try:
                if pw is None or len(uniq) * 4 > m:
                    M = np.broadcast_to(L, (m, N, N)).copy()
                    M[:, diag, diag] += kk
                    Y = np.linalg.solve(M, RR[..., None])[..., 0]
                else:
                    Y = np.empty_like(RR)
                    for j in range(len(uniq)):
                        sel = np.flatnonzero(inv == j)
                        M = L.copy()
                        M[diag, diag] += kk[sel[0]]
                        Y[sel] = np.linalg.solve(M, RR[sel].T).T
            except np.linalg.LinAlgError:        # an exactly singular LU pivot: solve those samples by GTH instead
                STATS['lu_fallbacks'] += 1
                Y = gth_solve(Wii, a + kk, RR[..., None])[..., 0]
            Vv[idx_ok] = Y
        return t + Vv, Vv

    B = Wib.shape[1]
    D = U - t                                    # signed distance to threshold; the activity pattern is D < 0
    pending = np.arange(S)
    for _ in range(full_steps):
        below = D[pending] < 0
        T, Dv = target(np.where(below, klo, khi), below, G[pending])
        U[pending] = T; D[pending] = Dv
        pending = pending[((Dv < 0) != below).any(1)]
        if not len(pending):
            return (U, D) if return_distance else U
    # full steps can cycle when a set of neurons is anchored only by tiny conductances; finish those samples with the
    # same Newton direction and an exact line search on the (strictly convex, piecewise quadratic) energy
    for _ in range(max_iter):
        Up = U[pending]
        below = D[pending] < 0
        T, Dv = target(np.where(below, klo, khi), below, G[pending])
        ok = ((Dv < 0) == below).all(1)
        U[pending[ok]] = T[ok]; D[pending[ok]] = Dv[ok]
        pending, Up, T, below = pending[~ok], Up[~ok], T[~ok], below[~ok]
        if not len(pending):
            return (U, D) if return_distance else U
        al = _exact_step(Wii, a, rhs[pending], pot, Up, T - Up)
        U[pending] = Up + al[:, None] * (T - Up)
        Dn = U[pending] - t
        # no progress means the iterate sits on a kink with the wrong side chosen: put those neurons on the other side
        stuck = al <= 1e-14
        if stuck.any():
            at = np.abs(Dn[stuck]) <= 1e-12 * np.maximum(1.0, np.abs(t))
            Dn[stuck] = np.where(at, np.where(below[stuck], 1e-300, -1e-300), Dn[stuck])
        D[pending] = Dn
    STATS['fallback_samples'] += len(pending)
    U[pending] = equilibrate_ref(Wii, Wib, pot, G[pending], U0=U[pending])
    D[pending] = U[pending] - t
    return (U, D) if return_distance else U


def _exact_step(Wii, a, rhs, pot, U, p):
    """argmin over alpha in [0, 1] of E(U + alpha p) for each row: phi'(alpha) = p.(L(U + alpha p) - rhs) +
    sum_i p_i V_i'(U_i + alpha p_i) is continuous, piecewise linear and non-decreasing; find its zero between the
    kinks. L products are formed from differences, sum_j w_ij (x_i - x_j) + a_i x_i, so a common mode anchored only by
    tiny conductances keeps its (tiny) curvature exactly."""
    t, klo, khi = pot.t, pot.klo, pot.khi
    Lx = lambda X: (Wii[None] * (X[:, :, None] - X[:, None, :])).sum(2) + a * X
    c0 = (p * (Lx(U) - rhs)).sum(1)
    c1 = (p * Lx(p)).sum(1)
    with np.errstate(divide='ignore', invalid='ignore'):
        br = (t - U) / p
    br = np.where((br > 0) & (br < 1) & np.isfinite(br), br, np.inf)
    cand = np.sort(np.concatenate([np.zeros((len(U), 1)), br, np.ones((len(U), 1))], 1), 1)
    cand = np.where(np.isfinite(cand), cand, 1.0)

    def slope(al):
        X = U[:, None, :] + al[:, :, None] * p[:, None, :]
        V = np.where(X - t < 0, klo, khi) * (X - t)
        return c0[:, None] + c1[:, None] * al + (p[:, None, :] * V).sum(2)

    ph = slope(cand)
    first = np.argmax(ph >= 0, axis=1)
    none = ~(ph >= 0).any(1)
    j = np.maximum(first, 1)
    r_ = np.arange(len(U))
    a0, a1, f0, f1 = cand[r_, j - 1], cand[r_, j], ph[r_, j - 1], ph[r_, j]
    with np.errstate(divide='ignore', invalid='ignore'):
        al = np.where(f1 > f0, a0 - f0 * (a1 - a0) / (f1 - f0), a1)
    al = np.where(first == 0, 0.0, al)
    al = np.where(none, 1.0, al)
    return np.clip(al, 0.0, 1.0)


def drift(Wii, Wib, Mii, Mib, G, P: core.Params, pot: Pot, U0=None):
    """(f_ii, f_ib, U, Wii_clipped, Wib_clipped, E[FF^T], E[F g^T]) at the floor-clipped weights."""
    Wii = np.maximum(Wii, P.wmin * Mii)
    Wib = np.maximum(Wib, P.wmin * Mib)
    U = equilibrate(Wii, Wib, pot, G, U0)
    S = len(G)
    Cii, Cib = U.T @ U / S, U.T @ G / S
    fii = (np.maximum(Cii - P.theta, 0) - P.lam * Wii) * Mii
    fib = (np.maximum(Cib - P.theta, 0) - P.lam * Wib) * Mib
    return fii, fib, U, Wii, Wib, Cii, Cib


def stationarity_from(fii, fib, Wc, Wbc, Mii, Mib, P):
    pii = np.where((Wc <= P.wmin) & (fii < 0), 0.0, np.abs(fii)) * Mii
    pib = np.where((Wbc <= P.wmin) & (fib < 0), 0.0, np.abs(fib)) * Mib
    return max(float(np.triu(pii, 1).max()) if Mii.any() else 0.0, float(pib.max()))


def train(state, G, P: core.Params, pot: Pot, max_time=300.0, target=1e-7, check_every=10, min_time=2.5, track=None):
    """Projected Euler from `state` (Wii, Wib, Mii, Mib) until the projected residual is below `target`.
    Returns (state, steps, residual, U). `track` (a dict) records revivals as in hebb/hebb1/compare.py: when a
    neuron's largest weight first falls below 1e-4, the largest of its drives (input and lateral) is stored; a neuron
    whose largest weight later exceeds 1e-3 again has revived."""
    Wii, Wib, Mii, Mib = state
    U = None
    limit = int(round(max_time / P.dt))
    r = np.inf
    N = len(Wii)
    if track is not None:
        high = np.full(N, np.nan); revived = np.zeros(N, bool)
    for n in range(1, limit + 1):
        fii, fib, U, Wc, Wbc, Cii, Cib = drift(Wii, Wib, Mii, Mib, G, P, pot, U)
        if track is not None:
            peak = np.maximum(Wc.max(1), Wbc.max(1))
            dip = (peak < 1e-4) & np.isnan(high)
            if dip.any():
                off = np.where(np.eye(N, dtype=bool), -np.inf, Cii)
                high[dip] = np.maximum(Cib[dip].max(1), off[dip].max(1)) - P.theta
            revived |= (~np.isnan(high)) & (peak > 1e-3)
        if (n % check_every == 0 and n * P.dt > min_time) or n == limit:
            r = stationarity_from(fii, fib, Wc, Wbc, Mii, Mib, P)
            if r < target:
                break
        Wii = np.maximum(P.wmin, Wc + P.dt * fii) * Mii
        Wib = np.maximum(P.wmin, Wbc + P.dt * fib) * Mib
    # residual at the returned weights
    fii, fib, U, Wc, Wbc, _, _ = drift(Wii, Wib, Mii, Mib, G, P, pot, U)
    r = stationarity_from(fii, fib, Wc, Wbc, Mii, Mib, P)
    if track is not None:
        track.update(dipped=int(np.isfinite(high).sum()), revived=np.flatnonzero(revived).tolist(),
                     revived_without_positive_drive=np.flatnonzero(revived & (high <= 0)).tolist())
    return (Wii, Wib, Mii, Mib), n, r, U


def local_embedding(Wii, Wib, pot: Pot, G, U, chunk=512, D=None):
    """dF/dg at every sample: J_s = (L_II + diag V''(u_s))^{-1} W_IB, shape (S, N, B). V'' = klo below t, khi above.
    Pass D, the signed distances from equilibrate(..., return_distance=True), so that the activity pattern is the
    solver's accepted one; without D it is rebuilt from U, which is wrong for a neuron rounded onto its threshold."""
    k = np.where((U - pot.t if D is None else D) < 0, pot.klo, pot.khi)
    a = Wib.sum(1)
    out = np.empty((len(G),) + Wib.shape)
    for s0 in range(0, len(G), chunk):
        kk = k[s0:s0 + chunk]
        out[s0:s0 + chunk] = gth_solve(Wii, a + kk, np.broadcast_to(Wib, (len(kk),) + Wib.shape))
    return out


def classify(Wii, Wib, Mii, Mib, P, r, tol=1e-6):
    """The engines' synapse codes and lost neurons (core.classify_synapses), without the linear mixture.
    Zero floor: 2 resolved live (lam w > r), 4 dormant. Positive floor: 1 pinned, 2 live, 3 unresolved.
    Lost: no resolved-live path to an input. Permanently lost: no strictly positive path to an input."""
    from scipy.sparse.csgraph import connected_components
    if P.wmin == 0:
        cii = np.where(Mii != 0, np.where(P.lam * Wii > r, 2, 4), 0).astype(np.uint8)
        cib = np.where(Mib != 0, np.where(P.lam * Wib > r, 2, 4), 0).astype(np.uint8)
    else:
        def codes(W, M):
            live = (W > P.wmin * (1 + tol)) & (P.lam * W > r)
            return np.where(M, np.where(W == P.wmin, 1, np.where(live, 2, 3)), 0).astype(np.uint8)
        cii, cib = codes(Wii, Mii), codes(Wib, Mib)
    np.fill_diagonal(cii, 0)
    _, labels = connected_components(cii == 2, directed=False)
    lost = ~np.isin(labels, np.unique(labels[(cib == 2).any(axis=1)]))
    return dict(ii=cii, ib=cib, lost=np.flatnonzero(lost).tolist(),
                permanently_lost=np.flatnonzero(~core._grounded(Wii, Wib)).tolist())


def _exact_rational(Wii, Wib, pot, g):
    """Reference for the selftest: the equilibrium of one stimulus in exact rational arithmetic, by trying every
    activity pattern (small N only)."""
    from fractions import Fraction as Fr
    from itertools import product
    N, B = Wib.shape
    W = [[Fr(float(Wii[i, j])) for j in range(N)] for i in range(N)]
    A = [[Fr(float(Wib[i, b])) for b in range(B)] for i in range(N)]
    gg = [Fr(float(x)) for x in g]
    t = [Fr(float(x)) for x in pot.t]
    for pat in product((False, True), repeat=N):
        k = [Fr(float(pot.klo[i] if pat[i] else pot.khi[i])) for i in range(N)]
        M = [[(sum(W[i]) + sum(A[i]) + k[i]) if i == j else -W[i][j] for j in range(N)] for i in range(N)]
        r = [sum(A[i][b] * gg[b] for b in range(B)) + k[i] * t[i] for i in range(N)]
        for c in range(N):                                # Gaussian elimination (M is an M-matrix: pivots positive)
            for i in range(c + 1, N):
                f = M[i][c] / M[c][c]
                M[i] = [M[i][j] - f * M[c][j] for j in range(N)]
                r[i] -= f * r[c]
        u = [Fr(0)] * N
        for i in reversed(range(N)):
            u[i] = (r[i] - sum(M[i][j] * u[j] for j in range(i + 1, N))) / M[i][i]
        if all((u[i] < t[i]) == pat[i] for i in range(N)):
            return np.array([float(x) for x in u])
    raise AssertionError('no consistent pattern')


def selftest():
    Sig = core.cov3([1, 1.3, 1], [.6, .2, 0])
    G = gauss_bank(Sig, 256, seed=3)
    assert np.allclose(G.T @ G / len(G), Sig) and np.allclose(G.mean(0), 0)
    st = core.create_state(8, 3, seed=2, ii_scale=0.3)
    P = replace(core.canonical_params(), theta=0.2)
    Wii, Wib, Mii, Mib = st
    f1 = drift(Wii, Wib, Mii, Mib, G, P, make_pot(8, 'linear'))
    f2 = core.drift(Wii, Wib, Mii, Mib, Sig, P)
    assert np.allclose(f1[0], f2[0], atol=1e-12) and np.allclose(f1[1], f2[1], atol=1e-12)
    pot = make_pot(8, 'heterog', seed=1)
    _, _, U, Wc, Wbc, _, _ = drift(Wii, Wib, Mii, Mib, G, P, pot)
    for p in (pot, make_pot(8, 'homog')):
        Ur = equilibrate_ref(Wc, Wbc, p, G)
        assert np.abs(equilibrate(Wc, Wbc, p, G) - Ur).max() < 1e-9
        Wg = Wc.copy(); Wg[:4, :4] = 0.4; np.fill_diagonal(Wg, 0)     # a coupled block: few patterns
        assert np.abs(equilibrate(Wg, Wbc, p, G, U0=Ur) - equilibrate_ref(Wg, Wbc, p, G, U0=Ur)).max() < 1e-9
    J = local_embedding(Wc, Wbc, pot, G, U)
    eps = 1e-6
    Up = equilibrate(Wc, Wbc, pot, G + eps * np.eye(3)[0], U)
    fd = (Up - U) / eps
    ok = np.abs(fd - J[:, :, 0]).max(1) < 1e-5                    # away from kinks
    assert ok.mean() > 0.95, ok.mean()
    assert (J >= -1e-12).all() and (J.sum(2) <= 1 + 1e-12).all()
    # weak anchors: a strongly coupled pair held only by 1e-14 input conductances (batteries off, above threshold)
    Wq = np.array([[0, .5], [.5, 0]]); Bq = np.array([[1e-14, 3e-14], [2e-14, 2e-14]])
    Gq = np.array([[1.0, 2.0], [-1.0, 0.5]])
    exact = Gq @ (Bq.sum(0) / Bq.sum())                  # common voltage: anchor-weighted mean of the inputs
    Uq = equilibrate(Wq, Bq, Pot(np.full(2, -5.0), np.full(2, 3.0), np.zeros(2)), Gq)
    assert np.abs(Uq - exact[:, None]).max() < 1e-6, (Uq, exact)
    # a clique anchored only by 1e-16 conductances, with spread thresholds (full Newton steps cycle here): the result
    # must reproduce itself when solved on its own activity pattern
    rng = np.random.default_rng(5)
    Wc4 = np.full((5, 5), 0.5); np.fill_diagonal(Wc4, 0)
    Bc4 = rng.random((5, 3)) * 1e-16
    pc4 = Pot(np.array([-0.7, -0.2, 0.1, 0.5, 0.85]), np.full(5, 3.0), np.zeros(5))
    Gc4 = rng.standard_normal((400, 3))
    U4 = equilibrate(Wc4, Bc4, pc4, Gc4)
    for s_ in range(0, 400, 20):                          # exact rational arithmetic over all 32 activity patterns
        ref = _exact_rational(Wc4, Bc4, pc4, Gc4[s_])
        assert np.abs(U4[s_] - ref).max() < 1e-9, (s_, U4[s_], ref)
    # a lone neuron whose weights have all decayed to ~1e-11, held at its threshold by its potential
    W3 = np.array([[0, .3, 1e-12], [.3, 0, 2e-12], [1e-12, 2e-12, 0]])
    B3 = np.array([[.4, .1, 0], [.1, .5, .2], [3e-11, 1e-11, 2e-11]])
    p3 = Pot(np.array([0.1, -0.2, -0.3]), np.full(3, 3.0), np.zeros(3))
    G3 = rng.standard_normal((200, 3))
    U3 = equilibrate(W3, B3, p3, G3)
    for s_ in range(0, 200, 10):
        ref = _exact_rational(W3, B3, p3, G3[s_])
        assert np.abs(U3[s_] - ref).max() < 1e-9, (s_, U3[s_], ref)
    # the Jacobian must use the accepted pattern: one neuron, threshold 1, input conductance 1e-18, klo = 3, inputs
    # below threshold: u = (1e-18 g + 3) / (3 + 1e-18) rounds to exactly 1, yet dF/dg = 1e-18 / (3 + 1e-18)
    W1, B1, p1 = np.zeros((1, 1)), np.array([[1e-18]]), Pot(np.array([1.0]), np.array([3.0]), np.array([0.0]))
    G1 = np.array([[0.25], [0.75]])
    U1, D1 = equilibrate(W1, B1, p1, G1, return_distance=True)
    assert (D1 < 0).all() and np.abs(local_embedding(W1, B1, p1, G1, U1, D=D1)).max() < 1e-12
    assert STATS['fallback_samples'] == 0
    print('nonlinear_core selftest ok')


if __name__ == '__main__':
    selftest()
