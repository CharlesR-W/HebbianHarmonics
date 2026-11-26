"""Nonlinear neurons from an on-site potential: the isolated group of copies (plan R5).

A group of identical copies with potential V, common input weights w (a = 1^T w > 0) and no live
lateral synapse to the rest of the network responds with F(g) = phi_a(w.g), phi_a = (a id + V')^{-1}.
For centred Gaussian inputs, Stein's lemma gives E[g F] = kappa Sigma w with kappa = E[phi_a'(w.g)], so at a
zero-floor fixed point h = w / a satisfies

    [(Sigma - theta_eff 1 1^T) h]_+ = (lambda / kappa) h,      theta_eff = theta / (kappa a),

with a and kappa part of the solution. This module solves that equation for the two-slope potential
V(u) = klo/2 (u - t)_-^2 + khi/2 (u - t)_+^2 (closed-form Gaussian moments): for t = 0 every root on a support is
an eigenvalue of a cubic matrix polynomial (exact characterisation; numerically, isolated roots are recovered, and
the solver is not certified for multiple roots or degenerate eigenspaces); for t != 0 by a scan in theta_eff with
Brent refinement (precise roots, but completeness is not certified). It also provides the Gaussian moments used
by the checks in nonlinear_gate.py. Nothing here samples: expectations are closed form, or for the cross moment
of two groups a fixed 2 x 400-point Gauss-Legendre rule over +-12 standard deviations of a smooth integrand.

Selftest (repo root): OPENBLAS_NUM_THREADS=1 uv run python -m hebb.hebb1.nonlinear_theory
"""
from dataclasses import dataclass
import itertools

import numpy as np
from scipy.optimize import brentq
from scipy.special import ndtr

SQ2PI = np.sqrt(2 * np.pi)


def npdf(z):
    return np.exp(-0.5 * np.asarray(z, float) ** 2) / SQ2PI


@dataclass(frozen=True)
class TwoSlope:
    """V(u) = klo/2 (u - t)_-^2 + khi/2 (u - t)_+^2 (convex for klo, khi >= 0). klo = khi = 0 is linear."""
    t: float = 0.0
    klo: float = 3.0
    khi: float = 0.0

    def V(self, u):
        x = np.asarray(u, float) - self.t
        return 0.5 * np.where(x < 0, self.klo, self.khi) * x * x

    def dV(self, u):
        x = np.asarray(u, float) - self.t
        return np.where(x < 0, self.klo, self.khi) * x

    def phi(self, a, x):
        """Voltage of an isolated neuron with input conductance a and input current x: a u + V'(u) = x."""
        x = np.asarray(x, float)
        return np.where(x >= a * self.t, (x + self.khi * self.t) / (a + self.khi), (x + self.klo * self.t) / (a + self.klo))

    def dphi(self, a, x):
        return np.where(np.asarray(x, float) >= a * self.t, 1 / (a + self.khi), 1 / (a + self.klo))

    def pieces(self, a):
        """phi_a(x) = alpha x + beta on x >= x0 ('hi') and on x < x0 ('lo'): (x0, (alpha_hi, beta_hi), (alpha_lo, beta_lo))."""
        return (a * self.t, (1 / (a + self.khi), self.khi * self.t / (a + self.khi)),
                (1 / (a + self.klo), self.klo * self.t / (a + self.klo)))


# ---------------------------------------------------------------- Gaussian moments of phi_a(x), x ~ N(m, v)

def _truncated(m, v, x0):
    """For x ~ N(m, v): P, E[x;.], E[x^2;.] on x >= x0 and on x < x0."""
    sd = np.sqrt(v)
    z = (x0 - m) / sd
    Phi_hi, pdf = 1 - ndtr(z), npdf(z)
    P = (Phi_hi, 1 - Phi_hi)
    E1 = (m * Phi_hi + sd * pdf, m * (1 - Phi_hi) - sd * pdf)
    # E[x^2; x >= x0] = (m^2 + v) Phi_hi + sd (m + x0) pdf
    E2hi = (m * m + v) * Phi_hi + sd * (m + x0) * pdf
    E2 = (E2hi, m * m + v - E2hi)
    return P, E1, E2


def moments(pot: TwoSlope, a, m, v):
    """E[phi_a(x)], E[phi_a(x)^2], E[phi_a'(x)] and E[x phi_a(x)] for x ~ N(m, v), v > 0."""
    x0, (ah, bh), (al, bl) = pot.pieces(a)
    P, E1, E2 = _truncated(m, v, x0)
    EF = ah * E1[0] + bh * P[0] + al * E1[1] + bl * P[1]
    EF2 = (ah * ah * E2[0] + 2 * ah * bh * E1[0] + bh * bh * P[0]
           + al * al * E2[1] + 2 * al * bl * E1[1] + bl * bl * P[1])
    Ed = ah * P[0] + al * P[1]
    ExF = ah * E2[0] + bh * E1[0] + al * E2[1] + bl * E1[1]
    return dict(EF=EF, EF2=EF2, kappa=Ed, ExF=ExF)


def kappa(pot: TwoSlope, a, s):
    """kappa = E[phi_a'(w.g)] for w.g ~ N(0, (a s)^2), s^2 = h^T Sigma h."""
    tau = pot.t / s
    return (1 - ndtr(tau)) / (a + pot.khi) + ndtr(tau) / (a + pot.klo)


def cross_moment(pot_r, a_r, pot_s, a_s, vx, vy, cxy, n=400):
    """E[phi_r(x) phi_s(y)] for (x, y) centred Gaussian with variances vx, vy and covariance cxy.
    Inner expectation over y | x in closed form; outer over x by Gauss-Legendre on both sides of the kink."""
    if vy <= 0 or vx <= 0:
        raise ValueError("positive variances expected")
    b = cxy / vx
    vc = max(vy - b * cxy, 1e-300)
    x0 = a_r * pot_r.t
    sx = np.sqrt(vx)
    nodes, weights = np.polynomial.legendre.leggauss(n)
    total = 0.0
    for lo, hi in ((-12 * sx, min(x0, 12 * sx)), (max(x0, -12 * sx), 12 * sx)):
        if hi <= lo:
            continue
        x = 0.5 * (hi - lo) * nodes + 0.5 * (hi + lo)
        wq = 0.5 * (hi - lo) * weights * np.exp(-0.5 * x * x / vx) / (sx * SQ2PI)
        inner = moments(pot_s, a_s, b * x, vc)['EF']
        total += float((wq * pot_r.phi(a_r, x) * inner).sum())
    return total


# ---------------------------------------------------------------- the isolated-group equation

def _a_from_kappa(pot, target, s):
    """Solve kappa(a, s) = target for a > 0. kappa = p/(a + khi) + q/(a + klo), p + q = 1, is strictly
    decreasing in a, so there is one root iff target < kappa(0+); it is the larger root of
    target a^2 + (target (khi + klo) - 1) a + target khi klo - p klo - q khi = 0. None if impossible."""
    if target <= 0 or not np.isfinite(target):
        return None
    tau = pot.t / s
    p = 1 - ndtr(tau)
    q = 1 - p
    k0 = (p / pot.khi if pot.khi > 0 else np.inf) + (q / pot.klo if pot.klo > 0 else np.inf)
    if not target < k0:
        return None
    A, Bq, Cq = target, target * (pot.khi + pot.klo) - 1, target * pot.khi * pot.klo - p * pot.klo - q * pot.khi
    disc = max(Bq * Bq - 4 * A * Cq, 0.0)
    a = (-Bq + np.sqrt(disc)) / (2 * A)
    return float(a) if a > 0 else None


def _poly_roots(Ss, theta, lam, klo, khi, imag_tol=1e-6, null_tol=1e-7):
    """t = 0: kappa a = a (2a + klo + khi) / (2 (a + klo)(a + khi)) does not depend on s, and the on-support equation
    (kappa a Ss - theta J - lam a I) h = 0 (sum h = 1, J = 11^T) times 2 (a + klo)(a + khi) is the cubic matrix
    polynomial P(a) h = 0 with
        P(a) = -2 lam a^3 I + a^2 (2 Ss - 2 theta J - 2 lam (klo + khi) I)
               + a ((klo + khi) Ss - 2 theta (klo + khi) J - 2 lam klo khi I) - 2 theta klo khi J.
    In exact arithmetic every solution's a is an eigenvalue of the companion linearisation. Numerically: eigenvalues with
    a small imaginary part are accepted (a double root splits into a +- i eps), the null vector of P(a) is taken from
    its SVD, and a null space of dimension > 1 is flagged as degenerate when one of the two vectors tried is positive.
    Not certified: a degenerate null space can contain positive vectors that neither tried vector finds, in which case
    the root is missed. Returns [(a, h, degenerate)]."""
    r = len(Ss)
    I, J = np.eye(r), np.ones((r, r))
    C = [-2 * theta * klo * khi * J,
         (klo + khi) * Ss - 2 * theta * (klo + khi) * J - 2 * lam * klo * khi * I,
         2 * Ss - 2 * theta * J - 2 * lam * (klo + khi) * I]
    M = np.zeros((3 * r, 3 * r))
    M[:r, r:2 * r] = I
    M[r:2 * r, 2 * r:] = I
    for j in range(3):                                   # -C3^{-1} C_j with C3 = -2 lam I
        M[2 * r:, j * r:(j + 1) * r] = C[j] / (2 * lam)
    ev, Z = np.linalg.eig(M)
    out = []
    for a, z in zip(ev, Z.T):
        if abs(a.imag) > imag_tol * max(1.0, abs(a)) or a.real <= 1e-14:
            continue
        a = float(a.real)
        P = C[0] + a * C[1] + a * a * C[2] - 2 * lam * a ** 3 * I
        U_, sv, Vt = np.linalg.svd(P)
        scale = max(np.abs(C[0]).max(), a * np.abs(C[1]).max(), a * a * np.abs(C[2]).max(), 2 * lam * a ** 3, 1e-300)
        nullity = int((sv <= null_tol * scale).sum())
        if nullity == 0:
            continue
        cands = [Vt[-1]]
        if nullity > 1:                                  # degenerate: also try the eigenvector the solver returned
            zz = z[:r] / z[:r][np.argmax(np.abs(z[:r]))]
            if np.abs(zz.imag).max() < 1e-6:
                cands.append(zz.real)
        for h in cands:
            h = h * (1 if h.sum() >= 0 else -1)
            if h.min() <= 1e-12 * np.abs(h).max():
                continue
            h = h / h.sum()
            if np.abs(P @ h).max() > 1e-6 * scale:
                continue
            if any(abs(a - b) <= 1e-7 * max(1.0, a) and np.abs(h - g).max() < 1e-6 for b, g, _ in out):
                break
            out.append((a, h, nullity > 1))
            break
    return out


def group_solutions(Sigma, theta, lam, pot: TwoSlope, S, ngrid=4000):
    """Every solution (h on support S, a) of the isolated-group equation with h_S > 0.

    t = 0: _poly_roots (every root in exact arithmetic; numerically isolated roots, not certified for multiple roots or
    degenerate eigenspaces). t != 0: for a trial theta_eff the candidates h are the positive
    eigenvectors of (Sigma - theta_eff 11^T)_SS with eigenvalue c > 0; then kappa(a, s) = lam / c fixes a, and the
    equation holds iff kappa a = theta / theta_eff. The residual is scanned on a grid of theta_eff per eigen-branch
    and every sign change refined (roots between two grid points of the same sign can be missed)."""
    S = list(S)
    Ss = Sigma[np.ix_(S, S)]
    r = len(S)
    linear = pot.klo == 0 and pot.khi == 0
    if not linear and pot.t == 0:
        if theta <= 0:
            raise ValueError("the nonlinear solver assumes theta > 0")
        out = []
        for a, hS, degenerate in _poly_roots(Ss, theta, lam, pot.klo, pot.khi):
            s = np.sqrt(hS @ Ss @ hS)
            kap = kappa(pot, a, s)
            te = theta / (kap * a)
            ev = np.linalg.eigvalsh(Ss - te)
            k = int(np.argmin(np.abs(ev - lam / kap)))
            sol = _finish(Sigma, theta, lam, pot, S, k, te, dict(h=hS, c=lam / kap, s=s, a=a))
            sol['degenerate'] = degenerate
            out.append(sol)
        return out

    def branch(te, k):
        ev, V = np.linalg.eigh(Ss - te)
        v = V[:, k] * (1 if V[:, k].sum() >= 0 else -1)
        if ev[k] <= 0 or v.min() <= 0:
            return None
        h = v / v.sum()
        s = np.sqrt(h @ Ss @ h)
        if linear:
            return dict(h=h, c=ev[k], s=s, a=ev[k] / lam, rho=0.0 if te == theta else np.nan)
        a = _a_from_kappa(pot, lam / ev[k], s)
        if a is None:
            return None
        return dict(h=h, c=ev[k], s=s, a=a, rho=lam / ev[k] * a - theta / te)

    out = []
    for k in range(r):
        if linear:
            b = branch(theta, k)
            if b is not None:
                out.append(_finish(Sigma, theta, lam, pot, S, k, theta, b))
            continue
        if theta <= 0:
            raise ValueError("the nonlinear solver assumes theta > 0")
        # kappa a <= 1, so theta_eff >= theta; c > 0 with h in the simplex needs theta_eff < h'Sigma h <= max Sigma_SS
        grid = np.linspace(theta, Ss.max() + 1e-9, ngrid)
        vals = []
        for te in grid:
            b = branch(te, k)
            vals.append(np.nan if b is None else b['rho'])
        vals = np.array(vals)
        for i in range(len(grid) - 1):
            v0, v1 = vals[i], vals[i + 1]
            if not (np.isfinite(v0) and np.isfinite(v1)) or v0 * v1 > 0:
                continue
            te = brentq(lambda x: branch(x, k)['rho'], grid[i], grid[i + 1], xtol=1e-15, rtol=1e-14)
            out.append(_finish(Sigma, theta, lam, pot, S, k, te, branch(te, k)))
    return out


def _finish(Sigma, theta, lam, pot, S, k, te, b):
    B = len(Sigma)
    h = np.zeros(B)
    h[S] = b['h']
    a = b['a']
    kap = kappa(pot, a, b['s'])
    drive = kap * a * (Sigma @ h) - theta                  # E[g_b F] - theta (Gaussian), all b
    off = [x for x in range(B) if x not in S]
    margin = float(-drive[off].max()) if off else np.inf     # > 0: every off-support synapse is dead
    Ss = Sigma[np.ix_(S, S)] - te
    ev = np.linalg.eigvalsh(Ss)
    gap = float(ev[-1] - ev[-2]) if len(S) > 1 else np.inf
    w = a * h
    m = moments(pot, a, 0.0, (a * b['s']) ** 2)
    return dict(S=list(S), h=h, a=a, w=w, kappa=kap, theta_eff=te, c=b['c'], s=b['s'], top=(k == len(S) - 1),
                gap=gap, margin=margin, valid=bool(margin >= 0), drive=drive,
                eq_residual=float(np.abs(np.where(np.isin(np.arange(B), S), drive - lam * w, 0)).max()),
                EF=float(m['EF']), EF2=float(m['EF2']))


def all_parts(Sigma, theta, lam, pot: TwoSlope, only_valid=True):
    """Solutions over every support. With only_valid, keep those whose off-support synapses are dead."""
    B = len(Sigma)
    out = []
    for r in range(1, B + 1):
        for S in itertools.combinations(range(B), r):
            for sol in group_solutions(Sigma, theta, lam, pot, S):
                if sol['valid'] or not only_valid:
                    out.append(sol)
    return out


def between(Sigma, sol_r, pot_r, sol_s, pot_s):
    """E[F_r F_s] for two isolated groups of copies (exact Gaussian; lateral synapse dead iff <= theta)."""
    wr, ws = sol_r['w'], sol_s['w']
    return cross_moment(pot_r, sol_r['a'], pot_s, sol_s['a'], wr @ Sigma @ wr, ws @ Sigma @ ws, wr @ Sigma @ ws)


# ---------------------------------------------------------------- non-Gaussian single-input groups

def single_input_drive(pot: TwoSlope, a, samples):
    """E[g phi_a(a g)] for a scalar input with the given (large) sample."""
    g = np.asarray(samples, float)
    return float(np.mean(g * pot.phi(a, a * g)))


def selftest():
    rng = np.random.default_rng(0)
    pot = TwoSlope(t=0.3, klo=2.0, khi=0.5)
    a, m, v = 0.7, 0.1, 1.3
    x = m + np.sqrt(v) * rng.standard_normal(2_000_000)
    F = pot.phi(a, x)
    mm = moments(pot, a, m, v)
    for key, mc in (('EF', F.mean()), ('EF2', (F * F).mean()), ('kappa', pot.dphi(a, x).mean()), ('ExF', (x * F).mean())):
        assert abs(mm[key] - mc) < 5e-3, (key, mm[key], mc)
    vx, vy, c = 1.2, 0.8, 0.5
    L = np.linalg.cholesky([[vx, c], [c, vy]])
    xy = rng.standard_normal((2_000_000, 2)) @ L.T
    p2 = TwoSlope(t=-0.2, klo=4.0, khi=0.0)
    mc = (pot.phi(a, xy[:, 0]) * p2.phi(0.4, xy[:, 1])).mean()
    assert abs(cross_moment(pot, a, p2, 0.4, vx, vy, c) - mc) < 5e-3
    # t = 0: the complete polynomial enumeration contains every root the scan finds
    Sig = np.array([[1, .6, .3], [.6, 1, .45], [.3, .45, 1]])
    for klo, khi, th in ((3., 0., .15), (3., 0., .35), (.003, 0., .35), (2., .3, .2)):
        pot0 = TwoSlope(0.0, klo, khi)
        for S in itertools.chain.from_iterable(itertools.combinations(range(3), r) for r in (1, 2, 3)):
            poly = group_solutions(Sig, th, 1.0, pot0, S)
            for sol in poly:
                assert sol['eq_residual'] < 1e-9, sol
            scan = _scan_only(Sig, th, 1.0, pot0, S)
            for x in scan:
                assert any(abs(x['a'] - y['a']) < 1e-7 * max(1, x['a']) and np.abs(x['h'] - y['h']).max() < 1e-6 for y in poly), (klo, S, x['a'])
    # a double root: one unit-variance input, lam = 1, klo = 1/32, theta = 25/32 gives (a - 3/32)^2 = 0
    dbl = group_solutions(np.array([[1.0]]), 25 / 32, 1.0, TwoSlope(0.0, 1 / 32, 0.0), [0])
    assert len(dbl) == 1 and abs(dbl[0]['a'] - 3 / 32) < 1e-6, dbl
    # a degenerate null space: Sigma = (I + theta J) / (5/8), klo = 3, theta = 1/4: every positive h with a = 1 solves
    Sd = (np.eye(3) + 0.25 * np.ones((3, 3))) / 0.625
    deg = [x for x in group_solutions(Sd, 0.25, 1.0, TwoSlope(0.0, 3.0, 0.0), [0, 1, 2]) if abs(x['a'] - 1) < 1e-6]
    assert deg and all(x['degenerate'] for x in deg), deg
    print('nonlinear_theory selftest ok')


def _scan_only(Sigma, theta, lam, pot, S):
    """The theta_eff scan alone (as used for t != 0), for the selftest."""
    shifted = TwoSlope(1e-300, pot.klo, pot.khi)     # t != 0 numerically, identical kappa
    return group_solutions(Sigma, theta, lam, shifted, S)


if __name__ == '__main__':
    selftest()
