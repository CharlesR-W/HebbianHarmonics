// Part I, sections 1 and 2: the model side of the small example network (no DOM, so every claim on the page can be
// checked under node). Adapted from the older page's ch_basics_model.js (not imported: old pages may be deleted).
// - The small network of section 1 (ten neurons, three inputs): its harmonic embedding H, the Green's function
//   L_II^{-1}, what happens to H when one synapse is changed, and voltages relaxing after the inputs jump.
// - Gaussian samples of the inputs for the "firing together" figure.

export const B = 3;

// ------------------------------------------------------------ small dense linear algebra
/** Solve M X = R for symmetric positive definite M (n x n, row-major, copied) and R (n x m). Returns X. */
export function solveSPD(M, n, R, m) {
  const L = Float64Array.from(M), X = Float64Array.from(R);
  for (let j = 0; j < n; j++) {
    let s = L[j * n + j];
    for (let k = 0; k < j; k++) s -= L[j * n + k] * L[j * n + k];
    if (!(s > 0)) throw new Error("solveSPD: matrix not positive definite");
    const d = Math.sqrt(s); L[j * n + j] = d;
    for (let i = j + 1; i < n; i++) {
      let t = L[i * n + j];
      for (let k = 0; k < j; k++) t -= L[i * n + k] * L[j * n + k];
      L[i * n + j] = t / d;
    }
  }
  for (let c = 0; c < m; c++) {
    for (let i = 0; i < n; i++) { let t = X[i * m + c]; for (let k = 0; k < i; k++) t -= L[i * n + k] * X[k * m + c]; X[i * m + c] = t / L[i * n + i]; }
    for (let i = n - 1; i >= 0; i--) { let t = X[i * m + c]; for (let k = i + 1; k < n; k++) t -= L[k * n + i] * X[k * m + c]; X[i * m + c] = t / L[i * n + i]; }
  }
  return X;
}

/** L_II = diag(d) - W, d_i = sum_j W_ij + sum_b A_ib (W: N x N symmetric lateral weights, A: N x B input weights). */
export function laplacianII(W, A, N, nB = B) {
  const M = new Float64Array(N * N);
  for (let i = 0; i < N; i++) {
    let d = 0;
    for (let j = 0; j < N; j++) if (j !== i) { d += W[i * N + j]; M[i * N + j] = -W[i * N + j]; }
    for (let b = 0; b < nB; b++) d += A[i * nB + b];
    M[i * N + i] = d;
  }
  return M;
}
/** Harmonic embedding H = L_II^{-1} W_IB (N x B). */
export const harmonic = (W, A, N, nB = B) => solveSPD(laplacianII(W, A, N, nB), N, A, nB);
/** G = L_II^{-1}: the Green's function with the inputs grounded. */
export function green(W, A, N, nB = B) {
  const I = new Float64Array(N * N); for (let i = 0; i < N; i++) I[i * N + i] = 1;
  return solveSPD(laplacianII(W, A, N, nB), N, I, N);
}

export const quadForm = (x, S, y = x, n = B) => { let q = 0; for (let a = 0; a < n; a++) for (let c = 0; c < n; c++) q += x[a] * S[a * n + c] * y[c]; return q; };
export const rowOf = (H, i, n = B) => Array.from(H.subarray ? H.subarray(i * n, i * n + n) : H.slice(i * n, i * n + n));

// ------------------------------------------------------------ the small network (section 1)
// Ten neurons and three inputs; the wiring of the older pages' example network (so readers of both see one network).
// Edge [a, b, w]: neurons 0..9, inputs "B0".."B2".
export const NS = 10;
export const EDGES = [["B0", 0, 3.2], [0, 1, 1], [0, 2, 1], [1, 2, 0.6], [1, 3, 1], [2, 3, 1],
  [1, 4, 1.2], [2, 5, 0.8], [3, 8, 1], [3, 9, 1], [4, 8, 0.7], [5, 9, 1.1], [4, 6, 1],
  [5, 7, 1], [6, "B2", 3.2], [7, "B1", 3.2], [8, 9, 0.8], [6, 8, 1], [7, 9, 1], ["B0", 1, 1.0],
  [4, "B2", 1.2], [5, "B1", 1.2]];

/** The small network as matrices {W (NS x NS), A (NS x 3)}; `extra` = {i, j, w} overrides one lateral synapse. */
export function smallNet(extra = null) {
  const W = new Float64Array(NS * NS), A = new Float64Array(NS * B);
  for (const [a, b, w] of EDGES) {
    const ai = typeof a === "number", bi = typeof b === "number";
    if (ai && bi) { W[a * NS + b] = w; W[b * NS + a] = w; }
    else if (ai) A[a * B + +b[1]] += w;
    else A[b * B + +a[1]] += w;
  }
  if (extra) { W[extra.i * NS + extra.j] = extra.w; W[extra.j * NS + extra.i] = extra.w; }
  return { W, A };
}
export const lateralW = (i, j) => smallNet().W[i * NS + j];

/** The harmonic embedding of the small network with synapse (i, j) set to w (or the original network). */
export function smallH(extra = null) { const { W, A } = smallNet(extra); return harmonic(W, A, NS); }

/** Effective resistance between neurons i and j with the inputs grounded, in the network with w_ij = w0:
 *  R = (e_i - e_j)' L_II^{-1} (e_i - e_j). Raising w_ij by dw shrinks h_i - h_j to (h_i - h_j)/(1 + dw R) and moves
 *  every neuron along that same direction (Sherman-Morrison). */
export function effRes(i, j, w0) {
  const { W, A } = smallNet({ i, j, w: w0 });
  const G = green(W, A, NS);
  return G[i * NS + i] + G[j * NS + j] - 2 * G[i * NS + j];
}

/** Relaxation tau du/dt = sum_j w_ij (u_j - u_i) + sum_b w_ib (g_b - u_i) (the downhill flow of the energy),
 *  integrated with explicit Euler substeps. In place; `rate` = 1/tau. */
export function makeRelaxer(rate) {
  const { W, A } = smallNet();
  const deg = new Float64Array(NS);
  for (let i = 0; i < NS; i++) { let d = 0; for (let j = 0; j < NS; j++) d += W[i * NS + j]; for (let b = 0; b < B; b++) d += A[i * B + b]; deg[i] = d; }
  const dmax = Math.max(...deg), hmax = 0.5 / (2 * dmax * rate);
  const du = new Float64Array(NS);
  return function relax(u, g, dt) {
    const n = Math.max(1, Math.ceil(dt / hmax)), h = dt / n;
    for (let s = 0; s < n; s++) {
      for (let i = 0; i < NS; i++) {
        let I = -deg[i] * u[i];
        for (let j = 0; j < NS; j++) I += W[i * NS + j] * u[j];
        for (let b = 0; b < B; b++) I += A[i * B + b] * g[b];
        du[i] = rate * I;
      }
      for (let i = 0; i < NS; i++) u[i] += h * du[i];
    }
    return u;
  };
}
/** Slowest relaxation rate of the small network (smallest eigenvalue of L_II), by inverse iteration. */
export function slowestRate() {
  const { W, A } = smallNet(), G = green(W, A, NS);
  let v = new Float64Array(NS).fill(1), lam = 0;
  for (let it = 0; it < 200; it++) {
    const x = new Float64Array(NS);
    for (let i = 0; i < NS; i++) for (let j = 0; j < NS; j++) x[i] += G[i * NS + j] * v[j];
    const nrm = Math.hypot(...x); lam = nrm / Math.hypot(...v); v = x.map(t => t / nrm);
  }
  return 1 / lam;
}

// ------------------------------------------------------------ random numbers and input samples
export function rng(seed) {
  let a = seed >>> 0;
  const uni = () => { a = (a + 0x6D2B79F5) >>> 0; let t = a; t = Math.imul(t ^ (t >>> 15), t | 1); t ^= t + Math.imul(t ^ (t >>> 7), t | 61); return ((t ^ (t >>> 14)) >>> 0) / 4294967296; };
  const normal = () => { let u = 0; while (u <= 1e-12) u = uni(); return Math.sqrt(-2 * Math.log(u)) * Math.cos(2 * Math.PI * uni()); };
  return { uni, normal };
}
/** Lower Cholesky factor of a 3 x 3 second-moment matrix (PSD, tiny ridge for safety). */
export function chol3(S) {
  const L = new Float64Array(9);
  for (let j = 0; j < 3; j++) {
    let s = S[j * 3 + j] + 1e-12; for (let k = 0; k < j; k++) s -= L[j * 3 + k] ** 2;
    L[j * 3 + j] = Math.sqrt(Math.max(s, 0));
    for (let i = j + 1; i < 3; i++) { let t = S[i * 3 + j]; for (let k = 0; k < j; k++) t -= L[i * 3 + k] * L[j * 3 + k]; L[i * 3 + j] = L[j * 3 + j] > 0 ? t / L[j * 3 + j] : 0; }
  }
  return L;
}
/** n standard normal 3-vectors (n x 3, row-major); the same for a given seed. */
export function normals3(n, seed) {
  const r = rng(seed), Z = new Float64Array(3 * n);
  for (let k = 0; k < 3 * n; k++) Z[k] = r.normal();
  return Z;
}
export function sigma3(r12 = 0, r13 = 0, r23 = 0) { return Float64Array.from([1, r12, r13, r12, 1, r23, r13, r23, 1]); }
