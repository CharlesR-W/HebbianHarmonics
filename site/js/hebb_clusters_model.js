// Part I, section "clusters": the maths behind the figures, no DOM. Exact enumeration of the parts of
// A = C − θ11ᵀ (adapted from the older page's port of hebb/big/common.py `enumerate_parts`, same tolerances), the
// four-input worked example, the presets of the tree figure, average-linkage dendrograms, R_θ.
import { eigh, makeRng, cov3 } from "./engine.js";

export const TOL = 1e-9;

// ------------------------------------------------------------------ one principal submatrix
// The top eigenpair of A_SS (A = C − θ11ᵀ, C a flat B×B array) and the three conditions of a candidate part.
// Returns {S, sub (|S|×|S| flat), c, gap, hS (top eigenvector, sign chosen so its sum is ≥ 0), positive, h (the mixture
// hS / sum, zero off S; null if not positive), Ah (A h over all inputs), outside: [{b, v}], ok: {pos, c, out}, pass,
// other: a positive eigenvector of A_SS that is not the top one ({vec, value}) or null}.
export function submatrix(C, B, theta, S) {
  const r = S.length, sub = new Float64Array(r * r);
  for (let a = 0; a < r; a++) for (let b = 0; b < r; b++) sub[a * r + b] = C[S[a] * B + S[b]] - theta;
  const { values, vectors } = eigh(sub, r);              // descending
  const col = k => { const v = Array.from({ length: r }, (_, a) => vectors[a * r + k]); const s = v.reduce((x, y) => x + y, 0); return s < 0 ? v.map(x => -x) : v; };
  const hS = col(0), c = values[0], gap = r > 1 ? values[0] - values[1] : Infinity;
  const positive = hS.every(x => x > TOL);
  let h = null, Ah = null;
  const outside = [];
  if (positive) {
    const s = hS.reduce((x, y) => x + y, 0);
    h = new Float64Array(B); S.forEach((b, a) => (h[b] = hS[a] / s));
    Ah = new Float64Array(B);
    for (let b = 0; b < B; b++) { let t = 0; for (let a = 0; a < B; a++) t += (C[b * B + a] - theta) * h[a]; Ah[b] = t; }
    for (let b = 0; b < B; b++) if (!S.includes(b)) outside.push({ b, v: Ah[b] });
  }
  let other = null;
  for (let k = 1; k < r; k++) { const v = col(k); if (v.every(x => x > TOL)) { const s = v.reduce((x, y) => x + y, 0); other = { vec: v.map(x => x / s), value: values[k] }; break; } }
  const ok = { pos: positive, c: c > TOL, out: positive ? outside.every(o => o.v < -TOL) : null, simple: gap > TOL };
  return { S, sub, c, gap, hS, positive, h, Ah, outside, ok, pass: ok.pos && ok.c && ok.out && ok.simple, other, values: Array.from(values) };
}

// every non-empty subset of 0..B-1, by size then lexicographically
export function subsets(B) {
  const out = [];
  for (let m = 1; m < 1 << B; m++) out.push([...Array(B).keys()].filter(b => (m >> b) & 1));
  return out.sort((a, b) => a.length - b.length || a.join().localeCompare(b.join()));
}

// The candidate parts: S whose top eigenvalue on A_SS is simple and positive with an all-positive eigenvector, and every
// input outside S strictly below threshold. Returns [{S, h (Float64Array B), c, margin, gap}].
export function stableParts(C, B, theta) {
  const out = [];
  for (const S of subsets(B)) {
    const q = submatrix(C, B, theta, S);
    if (q.pass) out.push({ S, h: q.h, c: q.c, gap: q.gap, margin: q.outside.length ? -Math.max(...q.outside.map(o => o.v)) : Infinity });
  }
  return out;
}

// ------------------------------------------------------------------ the four-input worked example
// Zero-mean inputs, so C = Σ_g. g₁ and g₂ covary strongly, g₃ a little with both, g₄ is quiet (variance 0.3 < θ).
export const EX = {
  B: 4, theta: 0.4,
  C: Float64Array.from([1, 0.7, 0.2, 0, 0.7, 1, 0.35, 0.05, 0.2, 0.35, 1, 0.1, 0, 0.05, 0.1, 0.3]),
};

// ------------------------------------------------------------------ three inputs
export const sigma3 = (variances, corr) => cov3({ variances, corr });
export const Rq = (C, B, theta, h) => {
  let n = 0, d = 0;
  for (let a = 0; a < B; a++) { d += h[a] * h[a]; for (let b = 0; b < B; b++) n += h[a] * (C[a * B + b] - theta) * h[b]; }
  return n / d;
};
export const l1 = (a, b) => { let s = 0; for (let i = 0; i < a.length; i++) s += Math.abs(a[i] - b[i]); return s; };

// ------------------------------------------------------------------ tree figure: presets (B = 8)
function hierarchy(B = 8, levels = [0.75, 0.45, 0.15]) {
  const S = new Float64Array(B * B);
  for (let i = 0; i < B; i++) for (let j = 0; j < B; j++) {
    if (i === j) { S[i * B + j] = 1; continue; }
    let l = 0, a = i, b = j;
    while (a !== b) { a >>= 1; b >>= 1; l++; }
    S[i * B + j] = levels[l - 1];
  }
  return S;
}
// the hierarchy plus a fixed seeded symmetric perturbation (uniform in [−amp, amp]), made PSD (eigenvalues ≥ 0.02)
// and rescaled to unit diagonal
function perturbed(S0, B, amp = 0.06, seed = 7) {
  const rng = makeRng(seed), S = S0.slice();
  for (let i = 0; i < B; i++) for (let j = i + 1; j < B; j++) { const d = amp * (2 * rng.uniform() - 1); S[i * B + j] += d; S[j * B + i] += d; }
  const { values, vectors } = eigh(S, B);
  if (values[B - 1] < 0.02) {
    S.fill(0);
    for (let k = 0; k < B; k++) { const l = Math.max(values[k], 0.02); for (let i = 0; i < B; i++) for (let j = 0; j < B; j++) S[i * B + j] += l * vectors[i * B + k] * vectors[j * B + k]; }
  }
  const d = Array.from({ length: B }, (_, i) => Math.sqrt(S[i * B + i]));
  for (let i = 0; i < B; i++) for (let j = 0; j < B; j++) S[i * B + j] = i === j ? 1 : S[i * B + j] / (d[i] * d[j]);
  return S;
}
function ring(B = 8, ell = 1.2) {
  const S = new Float64Array(B * B);
  for (let i = 0; i < B; i++) for (let j = 0; j < B; j++) { const d = Math.min(Math.abs(i - j), B - Math.abs(i - j)); S[i * B + j] = Math.exp(-(d * d) / (2 * ell * ell)); }
  return S;
}
export const TREE_PRESETS = [
  { id: "hier", label: "exact hierarchy", note: "Binary tree of depth 3, unit variances: covariance 0.75 between siblings, 0.45 within a group of four, 0.15 across the two halves." },
  { id: "hiern", label: "comparison: + noise", note: "The hierarchy plus a fixed symmetric perturbation (amplitude 0.06, seed 7), rescaled to unit variances: the tree is only approximate." },
  { id: "ring", label: "comparison: ring", note: "Eight inputs on a ring, $C_{bc} = \\exp(-d_{bc}^2/(2\\cdot 1.2^2))$ with $d$ the distance around the ring: there is no tree." },
];
export function treeSigma(id) {
  const B = 8;
  if (id === "hiern") return { B, C: perturbed(hierarchy(B), B) };
  if (id === "ring") return { B, C: ring(B) };
  return { B, C: hierarchy(B) };
}

// Average-linkage dendrogram on the correlations: {linkage: [[a, b, height, size]] (ids ≥ B are earlier merges; height
// = mean correlation between the merged groups, so heights fall up the tree), leafOrder}.
export function averageLinkage(C, B) {
  const R = new Float64Array(B * B);
  for (let i = 0; i < B; i++) for (let j = 0; j < B; j++) R[i * B + j] = C[i * B + j] / Math.sqrt(C[i * B + i] * C[j * B + j]);
  let groups = Array.from({ length: B }, (_, i) => ({ id: i, members: [i] }));
  const linkage = [];
  let next = B;
  while (groups.length > 1) {
    let best = -Infinity, bi = 0, bj = 1;
    for (let i = 0; i < groups.length; i++) for (let j = i + 1; j < groups.length; j++) {
      let s = 0;
      for (const a of groups[i].members) for (const b of groups[j].members) s += R[a * B + b];
      s /= groups[i].members.length * groups[j].members.length;
      if (s > best + 1e-12) { best = s; bi = i; bj = j; }
    }
    const g = { id: next++, members: [...groups[bi].members, ...groups[bj].members] };
    linkage.push([groups[bi].id, groups[bj].id, best, g.members.length]);
    groups = groups.filter((_, k) => k !== bi && k !== bj).concat([g]);
  }
  const leafOrder = [];
  const walk = id => { if (id < B) leafOrder.push(id); else { const [a, b] = linkage[id - B]; walk(a); walk(b); } };
  walk(B + linkage.length - 1);
  return { linkage, leafOrder };
}
// the branches whose internal merges all lie above θ, maximal (sorted member lists)
export function cutClusters(linkage, B, theta) {
  const members = id => (id < B ? [id] : [...members(linkage[id - B][0]), ...members(linkage[id - B][1])]);
  const out = [];
  const walk = id => { if (id < B || linkage[id - B][2] > theta) out.push(members(id).sort((x, y) => x - y)); else { walk(linkage[id - B][0]); walk(linkage[id - B][1]); } };
  walk(B + linkage.length - 1);
  return out;
}
export const keyOf = S => S.join(",");
