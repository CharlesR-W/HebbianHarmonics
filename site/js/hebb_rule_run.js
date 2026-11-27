// Part I, section "rule": the simulation behind the figure (no DOM, so it runs under node too).
// The canonical rule of engine.js at zero floor (canonicalParams(): rule 'rect', wmin = 0, dt = 0.05) on 60 neurons and
// three inputs, from lateral weights at zero and input weights ~ Exp(mean 0.2), with the exact second moment C.
// Lost neurons are engine.classifySynapses' lostNeurons at the end: no path of live synapses (lambda w above the final
// drift r) to an input. An operational, end-of-run label: their weights are still positive, so their mixtures are defined
// (engine.harmonic(s, P) includes them). `forGood` lists the neurons covered by the lemma in section 2's maths box.
import * as E from "./engine.js";

export const B = 3;
export const LEARN = { N: 60, ib: 0.2, tMax: 100, resTol: 1e-7 };
export const SAME_TOL = 2e-3;             // two mixtures count as one point when their L1 distance is below this
export const PRESETS = [
  { value: "indep", label: "independent", S: () => E.cov3({ variances: [1, 1, 1], corr: [0, 0, 0] }) },
  { value: "pair", label: "g₁, g₂ correlated (0.6)", S: () => E.cov3({ variances: [1, 1, 1], corr: [0.6, 0, 0] }) },
];

export function runLearn(p) {
  const { N } = LEARN, C = PRESETS.find(x => x.value === p.s).S();
  const Pm = { ...E.canonicalParams(), theta: p.theta };
  const A = C.map(x => x - p.theta);
  const s = E.createState({ N, B, seed: p.seed, iiScale: 0, ibScale: LEARN.ib });
  const frames = [], nTri = N * (N - 1) / 2;
  const snap = () => {
    const H = Float64Array.from(E.harmonic(s, Pm));
    const W = new Float32Array(nTri); let k = 0;
    for (let i = 0; i < N; i++) for (let j = i + 1; j < N; j++) W[k++] = s.Wii[i * N + j];
    frames.push({ t: s.t * Pm.dt, H, W });
  };
  snap();
  const steps = Math.round(LEARN.tMax / Pm.dt);
  let converged = false;
  for (let k = 1; k <= steps; k++) {
    E.step(s, C, Pm);
    if (k > 2 && s.resid < LEARN.resTol) { converged = true; break; }     // s.resid: drift of the weights before this step
    const every = k <= 40 ? 1 : k <= 200 ? 4 : 20;
    if (k % every === 0) snap();
  }
  if (frames[frames.length - 1].t < s.t * Pm.dt) snap();
  const r = E.stationarity(s, C, Pm).r;                    // drift bound at the final weights
  const cls = E.classifySynapses(s, Pm, r);
  const last = frames[frames.length - 1];
  last.H = Float64Array.from(cls.H);
  const lost = new Set(cls.lostNeurons);
  // the "lost for good" lemma (section 2's maths box): lateral weights start at zero, so a neuron whose input moments
  // (C h_i)_b all start at or below theta keeps its mixture and never grows a synapse
  const H0 = frames[0].H, forGood = [];
  for (let i = 0; i < N; i++) {
    let below = true;
    for (let b = 0; b < B && below; b++) { let m = 0; for (let c = 0; c < B; c++) m += C[b * B + c] * H0[i * B + c]; if (m > p.theta) below = false; }
    if (below) forGood.push(i);
  }
  // groups among the other neurons (single linkage on the mixtures, cut at the largest gap)
  const keep = []; for (let i = 0; i < N; i++) if (!lost.has(i)) keep.push(i);
  const groups = [];
  if (keep.length) {
    const Hk = new Float64Array(keep.length * B);
    keep.forEach((i, a) => { for (let b = 0; b < B; b++) Hk[a * B + b] = last.H[i * B + b]; });
    const cl = keep.length > 1 ? E.clustersAuto(Hk, keep.length, B) : { labels: [0] };
    const by = new Map();
    keep.forEach((i, a) => { const l = cl.labels[a]; if (!by.has(l)) by.set(l, []); by.get(l).push(i); });
    for (const mem of by.values()) {
      const h = [0, 0, 0]; for (const i of mem) for (let b = 0; b < B; b++) h[b] += last.H[i * B + b] / mem.length;
      let spread = 0;
      for (const i of mem) for (const j of mem) { let d = 0; for (let b = 0; b < B; b++) d += Math.abs(last.H[i * B + b] - last.H[j * B + b]); if (d > spread) spread = d; }
      groups.push({ mem, h, spread });
    }
    groups.sort((a, b) => b.mem.length - a.mem.length);
  }
  // the fixed-point identity (4) at the final weights, every neuron: largest entry of
  //   sum_b [(A h_i)_b]_+ (e_b - h_i) + sum_{j != i} [h_i' A h_j]_+ (h_j - h_i)
  let ident = 0;
  {
    const H = last.H, AH = new Float64Array(N * B);
    for (let i = 0; i < N; i++) for (let a = 0; a < B; a++) { let v = 0; for (let c = 0; c < B; c++) v += A[a * B + c] * H[i * B + c]; AH[i * B + a] = v; }
    for (let i = 0; i < N; i++) {
      const v = [0, 0, 0];
      for (let b = 0; b < B; b++) { const q = Math.max(0, AH[i * B + b]); for (let c = 0; c < B; c++) v[c] += q * ((c === b ? 1 : 0) - H[i * B + c]); }
      for (let j = 0; j < N; j++) {
        if (j === i) continue;
        let m = 0; for (let c = 0; c < B; c++) m += H[i * B + c] * AH[j * B + c];
        if (m > 0) for (let c = 0; c < B; c++) v[c] += m * (H[j * B + c] - H[i * B + c]);
      }
      for (let c = 0; c < B; c++) ident = Math.max(ident, Math.abs(v[c]));
    }
  }
  let wII = 0; for (const f of frames) for (let k = 0; k < nTri; k++) if (f.W[k] > wII) wII = f.W[k];
  return { frames, r, converged: converged || r < LEARN.resTol, tEnd: last.t, C, lost, forGood, permanentlyLost: cls.permanentlyLostNeurons.length, groups, ident, wmaxII: wII || 1, Pm };
}

// distinct points of a frame: [{h, n, members, lost}]; lost and other neurons are never merged into one point
export function points(f, N, isLost = () => false) {
  const reps = [];
  for (let i = 0; i < N; i++) {
    const h = [f.H[i * B], f.H[i * B + 1], f.H[i * B + 2]], lost = isLost(i);
    if (!(h[0] >= 0)) continue;                          // an undefined mixture (NaN) is not drawn
    const r = reps.find(q => q.lost === lost && Math.abs(q.h[0] - h[0]) + Math.abs(q.h[1] - h[1]) + Math.abs(q.h[2] - h[2]) < SAME_TOL);
    if (r) { r.n++; r.members.push(i); } else reps.push({ h, n: 1, members: [i], lost });
  }
  return reps;
}
