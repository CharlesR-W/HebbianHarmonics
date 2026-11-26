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


def equilibrate(Wii, Wib, pot: Pot, G, U0=None, tol=1e-10, max_iter=100):
    """The same semismooth Newton iteration as hebb/onsite.py (same start, same Newton step, same backtracking
    safeguard on max_i |dE/du_i|, same stopping test), organised for speed: on an activity pattern (which
    neurons sit below their threshold) the node equations are the linear system (L + diag k) u = r + k t, so
    samples that share a pattern share one Cholesky factor. Falls back to one batched solve when patterns
    are many. Exact up to roundoff; checked against equilibrate_ref in selftest."""
    N = len(Wii)
    d = Wii.sum(1) + Wib.sum(1)
    L = np.diag(d) - Wii
    rhs = G @ Wib.T
    if pot.linear:
        return np.linalg.solve(L, rhs.T).T
    t, klo, khi = pot.t, pot.klo, pot.khi
    if U0 is None:
        kbar = 0.5 * (klo + khi)
        U = np.linalg.solve(L + np.diag(kbar), (rhs + kbar * t).T).T
    else:
        U = U0.copy()

    def grad(U):
        below = U - t < 0
        k = np.where(below, klo, khi)
        return U @ L + k * (U - t) - rhs, k, below

    pw = (np.int64(1) << np.arange(N, dtype=np.int64)) if N <= 62 else None
    diag = np.arange(N)

    def target(k, below, R):
        """Solution of (L + diag k_s) u_s = R_s for every row s."""
        m = len(R)
        if pw is not None:
            codes = below.astype(np.int64) @ pw
            uniq, inv = np.unique(codes, return_inverse=True)
        if pw is None or len(uniq) * 4 > m:
            M = np.broadcast_to(L, (m, N, N)).copy()
            M[:, diag, diag] += k
            return np.linalg.solve(M, R[..., None])[..., 0]
        X = np.empty_like(R)
        for j in range(len(uniq)):
            idx = np.flatnonzero(inv == j)
            M = L.copy()
            M[diag, diag] += k[idx[0]]
            X[idx] = np.linalg.solve(M, R[idx].T).T
        return X

    g, k, below = grad(U)
    for _ in range(max_iter):
        gn = np.abs(g).max(1)
        act = np.flatnonzero(gn > tol)
        if not len(act):
            break
        Ua = U[act]
        dU = Ua - target(k[act], below[act], rhs[act] + k[act] * t)
        step = np.ones(len(act))
        for _ in range(30):
            Ut = U.copy()
            Ut[act] = Ua - step[:, None] * dU
            g2, k2, b2 = grad(Ut)
            worse = np.abs(g2[act]).max(1) > gn[act] * (1 + 1e-12)
            if not worse.any():
                break
            step[worse] *= 0.5
        U, g, k, below = Ut, g2, k2, b2
    return U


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


def train(state, G, P: core.Params, pot: Pot, max_time=300.0, target=1e-7, check_every=10, min_time=2.5):
    """Projected Euler from `state` (Wii, Wib, Mii, Mib) until the projected residual is below `target`.
    Returns (state, steps, residual, U)."""
    Wii, Wib, Mii, Mib = state
    U = None
    limit = int(round(max_time / P.dt))
    r = np.inf
    for n in range(1, limit + 1):
        fii, fib, U, Wc, Wbc, _, _ = drift(Wii, Wib, Mii, Mib, G, P, pot, U)
        if (n % check_every == 0 and n * P.dt > min_time) or n == limit:
            r = stationarity_from(fii, fib, Wc, Wbc, Mii, Mib, P)
            if r < target:
                break
        Wii = np.maximum(P.wmin, Wc + P.dt * fii) * Mii
        Wib = np.maximum(P.wmin, Wbc + P.dt * fib) * Mib
    # residual at the returned weights
    fii, fib, U, Wc, Wbc, _, _ = drift(Wii, Wib, Mii, Mib, G, P, pot, U)
    r = stationarity_from(fii, fib, Wc, Wbc, Mii, Mib, P)
    return (Wii, Wib, Mii, Mib), n, r, U


def local_embedding(Wii, Wib, pot: Pot, G, U):
    """dF/dg at every sample: J_s = (L_II + diag V''(u_s))^{-1} W_IB, shape (S, N, B). V'' = klo below t, khi above."""
    d = Wii.sum(1) + Wib.sum(1)
    L = np.diag(d) - Wii
    k = np.where(U - pot.t < 0, pot.klo, pot.khi)
    M = L[None] + k[:, :, None] * np.eye(len(d))[None]
    return np.linalg.solve(M, np.broadcast_to(Wib, (len(G),) + Wib.shape))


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
    print('nonlinear_core selftest ok')


if __name__ == '__main__':
    selftest()
