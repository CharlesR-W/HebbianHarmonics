// Part I, section "rule" (Hebb's rule in the embedding). One figure: the canonical rule (engine.js, rule 'rect',
// canonicalParams) run live on 60 neurons and three inputs, shown in the triangle (input space) next to the matrix of
// lateral weights, with a six-frame strip and a player. URL keys (namespaced rule.*): theta, s (input preset), seed.
// Neurons with no resolved path to an input at the end (engine.classifySynapses) are drawn as hollow grey rings while
// any of their synapses is well above the floor, and only counted afterwards, never as members of a group.
import * as ui from "./ui.js";
import { svgEl, heatmap } from "./charts.js";
import { P, mixBary } from "./palette.js";
import * as E from "./engine.js";
import * as D from "./hebb_model_draw.js";

const B = 3, INC = [0, 1, 2].map(b => P.cat[b]);
const bary = h => mixBary(h, INC);
const LEARN = { N: 60, ib: 0.2, tMax: 100, resTol: 1e-7 };
const PLACE_MIN = 1e-4;            // a neuron is placed in the triangle while its largest synapse exceeds this
const SAME_TOL = 2e-3;             // two mixtures count as one point when their L1 distance is below this
const PRESETS = [
  { value: "indep", label: "independent", S: () => E.cov3({ variances: [1, 1, 1], corr: [0, 0, 0] }) },
  { value: "pair", label: "g₁, g₂ correlated (0.6)", S: () => E.cov3({ variances: [1, 1, 1], corr: [0.6, 0, 0] }) },
];
const FILM_T = [0, 1.5, 2.5, 4, 8, null];      // null: the end of the run
const sup = n => String(n).replace(/[-0-9]/g, c => "⁻⁰¹²³⁴⁵⁶⁷⁸⁹"["-0123456789".indexOf(c)]);
const sci = x => { if (!(x > 0)) return "0"; const e = Math.floor(Math.log10(x)), m = x / 10 ** e; return `${m.toFixed(1)}×10${sup(e)}`; };

// ------------------------------------------------------------ the run
// The canonical rule on the neurons still connected (`alive`). A neuron whose every synapse has decayed below
// PLACE_MIN while none of its drives (A h_i)_b, h_i' A h_j is positive is decaying to zero in the model: all its
// weights shrink at the same rate, so its mixture stays put and it never comes back. With a positive floor it would
// instead be pulled back through its floor conductances to every other neuron once its weights reach the floor (a
// numerical artefact), so it is removed from the network here, its mixture frozen, and counted as lost.
function runLearn(p) {
  const { N } = LEARN, C = PRESETS.find(x => x.value === p.s).S();
  const Pm = { ...E.canonicalParams(), theta: p.theta };
  const A = C.map(x => x - p.theta);
  let s = E.createState({ N, B, seed: p.seed, iiScale: 0, ibScale: LEARN.ib });
  let alive = Array.from({ length: N }, (_, i) => i);
  const frozen = new Map();                                // removed neuron -> its mixture when removed
  const frames = [], nTri = N * (N - 1) / 2;
  let t = 0;
  const snap = () => {
    const n = alive.length, Hs = n ? E.harmonicFrom(s.Wii, s.Wib, n, B) : null;
    const H = new Float64Array(N * B), wfull = new Float64Array(N * N), wmax = new Float64Array(N);
    for (const [i, h] of frozen) for (let b = 0; b < B; b++) H[i * B + b] = h[b];
    alive.forEach((i, a) => {
      for (let b = 0; b < B; b++) { H[i * B + b] = Hs[a * B + b]; wmax[i] = Math.max(wmax[i], s.Wib[a * B + b]); }
      alive.forEach((j, c) => { const w = s.Wii[a * n + c]; wfull[i * N + j] = w; if (w > wmax[i]) wmax[i] = w; });
    });
    const W = new Float32Array(nTri); let k = 0;
    for (let i = 0; i < N; i++) for (let j = i + 1; j < N; j++) W[k++] = wfull[i * N + j];
    frames.push({ t, H, W, wmax });
  };
  // remove the neurons that are decaying to zero (see above); returns true if any was removed
  const prune = () => {
    const n = alive.length, cand = [];
    for (let a = 0; a < n; a++) {
      let m = 0; for (let b = 0; b < B; b++) m = Math.max(m, s.Wib[a * B + b]); for (let c = 0; c < n; c++) m = Math.max(m, s.Wii[a * n + c]);
      if (m < PLACE_MIN) cand.push(a);
    }
    if (!cand.length) return false;
    const H = E.harmonicFrom(s.Wii, s.Wib, n, B), AH = new Float64Array(n * B);
    for (let a = 0; a < n; a++) for (let b = 0; b < B; b++) { let v = 0; for (let c = 0; c < B; c++) v += A[b * B + c] * H[a * B + c]; AH[a * B + b] = v; }
    const out = cand.filter(a => {
      for (let b = 0; b < B; b++) if (AH[a * B + b] > 0) return false;
      for (let c = 0; c < n; c++) if (c !== a) { let v = 0; for (let b = 0; b < B; b++) v += AH[a * B + b] * H[c * B + b]; if (v > 0) return false; }
      return true;
    });
    if (!out.length) return false;
    const drop = new Set(out);
    out.forEach(a => frozen.set(alive[a], [H[a * B], H[a * B + 1], H[a * B + 2]]));
    const keep = []; for (let a = 0; a < n; a++) if (!drop.has(a)) keep.push(a);
    const m = keep.length;
    alive = keep.map(a => alive[a]);
    if (!m) return true;
    const sub = (M, cols, rowsIdx, colsIdx) => { const R = new Float64Array(rowsIdx.length * colsIdx.length); rowsIdx.forEach((a, x) => colsIdx.forEach((c, y) => { R[x * colsIdx.length + y] = M[a * cols + c]; })); return R; };
    const bIdx = [0, 1, 2];
    s = E.loadState({ N: m, B, Wii: sub(s.Wii, n, keep, keep), Wib: sub(s.Wib, B, keep, bIdx), Mii: sub(s.Mii, n, keep, keep), Mib: sub(s.Mib, B, keep, bIdx) });
    return true;
  };
  snap();
  const steps = Math.round(LEARN.tMax / Pm.dt);
  let converged = false;
  for (let k = 1; k <= steps && alive.length; k++) {
    E.step(s, C, Pm); t = k * Pm.dt;
    const pruned = prune();
    if (!pruned && k > 2 && s.resid < LEARN.resTol) { converged = true; break; }     // s.resid: drift of the weights before this step
    const every = k <= 40 ? 1 : k <= 200 ? 4 : 20;
    if (k % every === 0 || pruned) snap();
  }
  if (frames[frames.length - 1].t < t) snap();
  const n = alive.length;
  const r = n ? E.stationarity(s, C, Pm).r : 0;            // drift bound at the final weights
  const unres = new Set(frozen.keys());
  if (n) for (const a of E.classifySynapses(s, Pm, r).unresolvedNeurons) unres.add(alive[a]);
  const last = frames[frames.length - 1];
  // would the final network drive a removed neuron (at its frozen mixture) above threshold? (the model says no)
  let revive = 0;
  for (const [i, h] of frozen) {
    const Ah = [0, 1, 2].map(b => A[b * B] * h[0] + A[b * B + 1] * h[1] + A[b * B + 2] * h[2]);
    let best = Math.max(...Ah);
    for (const j of alive) if (!unres.has(j)) best = Math.max(best, Ah[0] * last.H[j * B] + Ah[1] * last.H[j * B + 1] + Ah[2] * last.H[j * B + 2]);
    if (best > 0) revive++;
  }
  // groups among the resolved neurons (single linkage on the mixtures, cut at the largest gap)
  const keep = []; for (let i = 0; i < N; i++) if (!unres.has(i)) keep.push(i);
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
  // the fixed-point identity with floored drives, at the final weights: max over neurons of the largest entry of
  //   sum_b max(lam f, q_ib)(e_b - h_i) + sum_{j != i} max(lam f, k_ij)(h_j - h_i)
  // (over the neurons still in the network)
  let ident = 0;
  {
    const H = last.H, lf = Pm.lam * Pm.wmin;
    const AH = new Float64Array(N * B);
    for (const i of alive) for (let a = 0; a < B; a++) { let v = 0; for (let c = 0; c < B; c++) v += A[a * B + c] * H[i * B + c]; AH[i * B + a] = v; }
    for (const i of alive) {
      const v = [0, 0, 0];
      for (let b = 0; b < B; b++) { const q = Math.max(lf, AH[i * B + b]); for (let c = 0; c < B; c++) v[c] += q * ((c === b ? 1 : 0) - H[i * B + c]); }
      for (const j of alive) {
        if (j === i) continue;
        let m = 0; for (let c = 0; c < B; c++) m += H[i * B + c] * AH[j * B + c];
        const k = Math.max(lf, m);
        for (let c = 0; c < B; c++) v[c] += k * (H[j * B + c] - H[i * B + c]);
      }
      for (let c = 0; c < B; c++) ident = Math.max(ident, Math.abs(v[c]));
    }
  }
  let wII = 0; for (const f of frames) for (let k = 0; k < nTri; k++) if (f.W[k] > wII) wII = f.W[k];
  return { frames, r, converged: converged || r < LEARN.resTol, tEnd: last.t, C, unres, removed: frozen.size, revive, groups, ident, wmaxII: wII || 1, Pm };
}

// distinct points among the placed neurons of a frame: [{h, n, members}]
function points(f, N, placed) {
  const reps = [];
  for (let i = 0; i < N; i++) {
    if (!placed(i)) continue;
    const h = [f.H[i * B], f.H[i * B + 1], f.H[i * B + 2]];
    const r = reps.find(q => Math.abs(q.h[0] - h[0]) + Math.abs(q.h[1] - h[1]) + Math.abs(q.h[2] - h[2]) < SAME_TOL);
    if (r) { r.n++; r.members.push(i); } else reps.push({ h, n: 1, members: [i] });
  }
  return reps;
}

// ------------------------------------------------------------ the figure
export async function init(root, ctx) {
  const slot = ctx.slot("learn"), details = ctx.slot("details"), N = LEARN.N;
  const p = { theta: Math.max(0, Math.min(0.8, ctx.param("theta", 0.4))), s: ctx.param("s", "indep"), seed: Math.max(0, Math.round(ctx.param("seed", 0))) };
  if (!PRESETS.some(x => x.value === p.s)) p.s = "indep";
  slot.replaceChildren();

  // controls
  const ctl = ui.h("div", { class: "hl-controls" }); slot.append(ctl);
  const thS = ui.slider({ label: "threshold $\\theta$", min: 0, max: 0.8, step: 0.01, value: p.theta, fmt: x => ui.fmtFixed(x, 2),
    onChange: x => set({ theta: x }) });
  const sSeg = ui.segmented({ label: "inputs", options: PRESETS.map(x => ({ value: x.value, label: x.label })), value: p.s, onChange: v => set({ s: v }) });
  const seedBtn = ui.h("button", { type: "button", class: "hl-btn", text: "new random start" });
  seedBtn.addEventListener("click", () => set({ seed: (p.seed + 1) % 100 }));
  ctl.append(thS.el, sSeg.el, ui.h("div", { class: "u-field" }, seedBtn));

  const strip = ui.h("div", { class: "hl-strip" }); slot.append(strip);
  const playBtn = ui.h("button", { type: "button", class: "u-play", "aria-label": "play" });
  const scrub = ui.h("input", { type: "range", class: "u-scrub", min: 0, max: 1, step: 1, value: 0, "aria-label": "training time" });
  const tLab = ui.h("span", { class: "hl-time" });
  slot.append(ui.h("div", { class: "hl-player" }, playBtn, scrub, tLab));
  const status = ui.h("div", { class: "hl-readout" }); slot.append(status);
  const pairEl = ui.h("div", { class: "space-pair" }); slot.append(pairEl);
  const left = D.panel(pairEl, "input", "input space"), right = ui.h("div", { class: "hm-panel" }); pairEl.append(right);
  const VW = 520, VH = 460, svg = D.svgRoot(left, VW, VH, "Neurons as points in the triangle of inputs");
  right.append(ui.h("div", { class: "chart-title", text: "Synapses between neurons (rows and columns: neurons sorted by their group at the end)" }));
  const box = ui.h("div"); right.append(box);
  let order = null;
  const hm = heatmap(box, { values: new Float32Array(N * N), rows: N, cols: N, map: "ink", range: [0, 1], size: 420, zlabel: "synapse weight $w_{ij}$",
    xlabel: "neuron j", ylabel: "neuron i", tooltip: (i, j, v) => `neurons ${order[i] + 1} and ${order[j] + 1}: w = ${ui.fmt(v, 3)}` });
  const T = D.triangle(svg, VW, VH - 30, { top: 26 });
  const gDots = svgEl("g", {}, svg), gLab = svgEl("g", {}, svg), gLost = svgEl("g", {}, svg);
  ui.legend({ parent: left, items: [
    { label: "a neuron at its mixture; a larger dot is a group of identical neurons", color: bary([0.6, 0.25, 0.15]), shape: "dot" },
    { label: "a neuron that loses every synapse, until it does", color: P.mute2, shape: "ring" }] });

  let run = null, idx = 0, playing = false, acc = 0;
  const placedIn = f => i => !run.unres.has(i) || f.wmax[i] > PLACE_MIN;
  const lostIn = f => { let n = 0; for (const i of run.unres) if (!(f.wmax[i] > PLACE_MIN)) n++; return n; };
  const radius = (n, r0) => (n > 1 ? r0 * (0.8 + 2.2 * Math.sqrt(n / N)) : r0);

  function drawDots(g, Tm, f, r0, sw, withLabels) {
    const pts = points(f, N, placedIn(f));
    for (const q of pts) {
      const [x, y] = Tm.at(q.h), dead = q.members.every(i => run.unres.has(i));
      if (dead) svgEl("circle", { cx: x, cy: y, r: r0 * 0.9, fill: "none", stroke: P.mute2, "stroke-width": sw * 1.8 }, g);
      else svgEl("circle", { cx: x, cy: y, r: radius(q.n, r0), fill: bary(q.h), stroke: P.fg, "stroke-width": sw }, g);
    }
    if (withLabels && pts.length <= 8) {
      const [gx, gy] = Tm.at([1 / 3, 1 / 3, 1 / 3]);
      for (const q of pts) {
        if (q.n < 2) continue;
        const [x, y] = Tm.at(q.h), dx = gx - x, dy = gy - y, n = Math.hypot(dx, dy) || 1, off = radius(q.n, r0) + 16;
        D.txt(gLab, x + dx / n * off, y + dy / n * off + 5, `${q.n}`, { "font-size": 15, "font-weight": 700, fill: P.fg, "text-anchor": "middle" });
      }
    }
    return pts;
  }

  function show(k) {
    idx = k; const f = run.frames[k]; scrub.value = k;
    const end = k === run.frames.length - 1;
    tLab.textContent = `t = ${ui.fmtFixed(f.t, 2)}`;
    gDots.replaceChildren(); gLab.replaceChildren(); gLost.replaceChildren();
    const pts = drawDots(gDots, T, f, 6, 0.8, true);
    const lost = lostIn(f);
    if (lost) {
      svgEl("circle", { cx: 26, cy: VH - 14, r: 5.5, fill: "none", stroke: P.mute2, "stroke-width": 1.8 }, gLost);
      D.txt(gLost, 38, VH - 9, `${lost} neuron${lost > 1 ? "s have" : " has"} lost every synapse: counted, not placed`, { "font-size": 14, fill: P.mute });
    }
    {
      const V = new Float32Array(N * N), at = new Int32Array(N); for (let a = 0; a < N; a++) at[order[a]] = a;
      let q = 0;
      for (let i = 0; i < N; i++) for (let j = i + 1; j < N; j++) { const w = f.W[q++]; V[at[i] * N + at[j]] = w; V[at[j] * N + at[i]] = w; }
      hm.update({ values: V, range: [0, run.wmaxII] });
    }
    if (end) {
      const g = run.groups, nL = run.unres.size;
      const spread = Math.max(0, ...g.map(x => x.spread));
      status.innerHTML = (run.converged ? `Settled at t = ${ui.fmtFixed(run.tEnd, 1)}: ` : `Stopped at t = ${ui.fmtFixed(run.tEnd, 0)}, still moving: `) +
        (g.length ? `<b>${g.length} group${g.length > 1 ? "s" : ""}</b> of ${g.map(x => x.mem.length).join(", ")} neurons, ` +
          `whose members' mixtures differ by at most ${sci(spread)}` : "no neuron kept a synapse") +
        (nL ? `; <b>${nL}</b> neuron${nL > 1 ? "s" : ""} lost every synapse.` : ".");
    } else {
      const live = pts.length;
      status.innerHTML = `t = ${ui.fmtFixed(f.t, 2)}: the neurons sit at <b>${live}</b> distinct mixture${live > 1 ? "s" : ""}` +
        (lost ? `; ${lost} neuron${lost > 1 ? "s have" : " has"} lost every synapse` : "") + ".";
    }
    strip.querySelectorAll(".hl-frame").forEach(el => el.classList.toggle("on", +el.dataset.k === k));
  }

  function buildStrip() {
    strip.replaceChildren();
    const fr = run.frames;
    FILM_T.forEach(tt => {
      let k = fr.length - 1;
      if (tt != null) { k = 0; for (let q = 0; q < fr.length; q++) if (Math.abs(fr[q].t - tt) < Math.abs(fr[k].t - tt)) k = q; }
      const f = fr[k], b = ui.h("button", { type: "button", class: "hl-frame", "data-k": k, "aria-label": `jump to t = ${ui.fmtFixed(f.t, 1)}` });
      const s = D.svgRoot(b, 220, 200, `the triangle at t = ${ui.fmtFixed(f.t, 1)}`);
      const Tt = D.triangle(s, 220, 200, { sq: 12, labels: false, top: 0 });
      const pts = drawDots(s, Tt, f, 3.4, 0.5, false);
      const nPts = pts.length;
      b.append(ui.h("div", { class: "hl-frame-t", text: `${tt == null ? `t = ${ui.fmtFixed(f.t, 1)} (end)` : `t = ${+f.t.toFixed(2)}`} · ${nPts} point${nPts > 1 ? "s" : ""}` }));
      b.addEventListener("click", () => { pause(); show(k); });
      strip.append(b);
    });
  }

  function onRun() {
    pause();
    thS.set(p.theta); sSeg.set(p.s);
    // order: groups by size, then the neurons that lost every synapse
    order = [];
    const gs = [];
    for (const g of run.groups) { gs.push({ start: order.length, end: order.length + g.mem.length, color: bary(g.h) }); order.push(...g.mem); }
    if (run.unres.size) { gs.push({ start: order.length, end: order.length + run.unres.size, color: P.mute2, label: "lost" }); order.push(...[...run.unres].sort((a, b) => a - b)); }
    hm.update({ groups: { rows: gs } });
    scrub.max = run.frames.length - 1;
    buildStrip();
    show(run.frames.length - 1);
    const pre = PRESETS.find(x => x.value === p.s), Pm = run.Pm;
    details.innerHTML = `<p>The rule (<a href="#hebb/hebb-rule-eq-rule">1</a>) on every synapse, lateral and input, with the exact second moment $C$ (no sampling): $N = ${N}$ neurons, three zero-mean inputs with unit variances (${pre.label}), $\\theta = ${ui.fmtFixed(p.theta, 2)}$, $\\lambda = 1$. ` +
      `Start (seed ${p.seed}): lateral weights at the floor, input weights drawn from an exponential distribution with mean ${LEARN.ib}. Projected Euler steps $w \\leftarrow \\max\\big(f,\\, w + dt\\,([D]_+ - \\lambda w)\\big)$ with $dt = ${Pm.dt}$ and floor $f = 10^{-8}$, a numerical device (the model has no floor); engine.js, <code>canonicalParams()</code>. ` +
      `The run ${run.converged ? "stopped" : "was cut off"} at $t = ${ui.fmtFixed(run.tEnd, 1)}$, where the largest weight drift is ${sci(run.r)}; with the floored drives, the fixed-point identity (<a href="#hebb/hebb-rule-eq-fp">4</a>) holds there to ${sci(run.ident)} for every neuron. ` +
      `<b>Lost neurons.</b> When every synapse of a neuron has decayed below $10^{-4}$ while none of its drives $(Ah_i)_b$, $h_i^\\top A h_j$ is positive, all its weights shrink at the same rate, so in the model (no floor) its mixture stays where it is and its weights decay towards zero, unless the rest of the network later drives it above $\\theta$. With a floor it would be pulled back once its weights reach the floor, through its floor conductances to every other neuron, so such a neuron is removed from the network at that moment and counted as lost. ${run.removed === 0 ? "No neuron was removed in this run" : `${run.removed} neuron${run.removed === 1 ? " was" : "s were"} removed in this run; ${run.revive === 0 ? `the final network ${run.removed === 1 ? "does not drive it" : "drives none of them"} above $\\theta$ at ${run.removed === 1 ? "its" : "their"} frozen mixture${run.removed === 1 ? "" : "s"}, as the model requires` : `the final network drives ${run.revive} of them above $\\theta$ at their frozen mixtures, so for those the removal is an approximation`}`}. ` +
      `${run.unres.size - run.removed > 0 ? `Another ${run.unres.size - run.removed} have no path of resolved live synapses to an input at the end (<code>classifySynapses</code>) and are also counted as lost. ` : ""}A lost neuron is drawn as a grey ring until it is removed, then only counted. ` +
      `Groups: single linkage on the mixtures of the other neurons, cut at the largest gap. Dots within $${SAME_TOL}$ of each other (sum of absolute differences of the mixtures) are drawn as one, with area growing with their number. The matrix shows the lateral weights on one scale for the whole run.</p>`;
    ui.renderMath(details);
  }

  function set(patch) {
    Object.assign(p, patch);
    ctx.setParams({ theta: p.theta, s: p.s, seed: p.seed });
    run = runLearn(p);
    onRun();
  }

  // player
  const ICON_PLAY = '<svg width="14" height="14" viewBox="0 0 14 14"><path d="M3 1.5v11l9-5.5z" fill="currentColor"/></svg>';
  const ICON_PAUSE = '<svg width="14" height="14" viewBox="0 0 14 14"><path d="M3 1.5h3v11H3zM8 1.5h3v11H8z" fill="currentColor"/></svg>';
  function pause() { playing = false; playBtn.innerHTML = ICON_PLAY; playBtn.setAttribute("aria-label", "play"); }
  function play() { if (idx >= run.frames.length - 1) show(0); playing = true; playBtn.innerHTML = ICON_PAUSE; playBtn.setAttribute("aria-label", "pause"); }
  playBtn.addEventListener("click", () => (playing ? pause() : play()));
  scrub.addEventListener("input", () => { pause(); show(+scrub.value); });
  ui.animate(slot, dt => {
    if (!playing || !ctx.visible) return;
    acc += dt * 30;
    if (acc < 1) return;
    const k = Math.min(run.frames.length - 1, idx + Math.floor(acc)); acc -= Math.floor(acc);
    show(k);
    if (k >= run.frames.length - 1) pause();
  });
  pause();

  ctx.onParams(q => {
    const th = q.get("theta"), s = q.get("s"), sd = q.get("seed"), patch = {};
    if (th != null && Number.isFinite(+th) && +th !== p.theta) patch.theta = Math.max(0, Math.min(0.8, +th));
    if (s && s !== p.s && PRESETS.some(x => x.value === s)) patch.s = s;
    if (sd != null && Number.isFinite(+sd) && +sd !== p.seed) patch.seed = Math.max(0, Math.round(+sd));
    if (Object.keys(patch).length) set(patch);
  });
  run = runLearn(p);
  onRun();
  slot.style.minHeight = "0";                          // the reserved space is no longer needed
}
