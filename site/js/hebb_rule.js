// Part I, section "rule" (Hebb's rule in the embedding). One figure: the canonical rule (engine.js at zero floor, see
// hebb_rule_run.js) run live on 60 neurons and three inputs, shown in the triangle (input space) next to the matrix of
// lateral weights, with a six-frame strip and a player. URL keys (namespaced rule.*): theta, s (input preset), seed.
// Lost neurons (engine.classifySynapses' lostNeurons: no live synapse path to an input at the end) are drawn as hollow
// grey rings at their mixture and counted, never as members of a group.
import * as ui from "./ui.js";
import { svgEl, heatmap } from "./charts.js";
import { P, mixBary } from "./palette.js";
import * as D from "./hebb_model_draw.js";
import { runLearn, points, LEARN, PRESETS, SAME_TOL } from "./hebb_rule_run.js";

const INC = [0, 1, 2].map(b => P.cat[b]);
const bary = h => mixBary(h, INC);
const FILM_T = [0, 1.5, 2.5, 4, 8, null];      // null: the end of the run
const sup = n => String(n).replace(/[-0-9]/g, c => "⁻⁰¹²³⁴⁵⁶⁷⁸⁹"["-0123456789".indexOf(c)]);
const sci = x => { if (!(x > 0)) return "0"; const e = Math.floor(Math.log10(x)), m = x / 10 ** e; return `${m.toFixed(1)}×10${sup(e)}`; };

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
    { label: "a neuron left with no live synapse path to an input: in no group", color: P.mute2, shape: "ring" }] });

  let run = null, idx = 0, playing = false, acc = 0;
  const radius = (n, r0) => (n > 1 ? r0 * (0.8 + 2.2 * Math.sqrt(n / N)) : r0);

  function drawDots(g, Tm, f, r0, sw, withLabels) {
    const pts = points(f, N, i => run.lost.has(i));
    for (const q of pts) {
      const [x, y] = Tm.at(q.h);
      if (q.lost) svgEl("circle", { cx: x, cy: y, r: r0 * 0.9, fill: "none", stroke: P.mute2, "stroke-width": sw * 1.8 }, g);
      else svgEl("circle", { cx: x, cy: y, r: radius(q.n, r0), fill: bary(q.h), stroke: P.fg, "stroke-width": sw }, g);
    }
    if (withLabels && pts.length <= 8) {
      const [gx, gy] = Tm.at([1 / 3, 1 / 3, 1 / 3]);
      for (const q of pts) {
        if (q.n < 2 || q.lost) continue;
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
    const lost = run.lost.size;
    if (lost) {
      svgEl("circle", { cx: 26, cy: VH - 14, r: 5.5, fill: "none", stroke: P.mute2, "stroke-width": 1.8 }, gLost);
      D.txt(gLost, 38, VH - 9, `${lost} neuron${lost > 1 ? "s end" : " ends"} with no live synapse path to an input`, { "font-size": 14, fill: P.mute });
    }
    {
      const V = new Float32Array(N * N), at = new Int32Array(N); for (let a = 0; a < N; a++) at[order[a]] = a;
      let q = 0;
      for (let i = 0; i < N; i++) for (let j = i + 1; j < N; j++) { const w = f.W[q++]; V[at[i] * N + at[j]] = w; V[at[j] * N + at[i]] = w; }
      hm.update({ values: V, range: [0, run.wmaxII] });
    }
    if (end) {
      const g = run.groups, nL = run.lost.size;
      const spread = Math.max(0, ...g.map(x => x.spread));
      status.innerHTML = (run.converged ? `Settled at t = ${ui.fmtFixed(run.tEnd, 1)}: ` : `Stopped at t = ${ui.fmtFixed(run.tEnd, 0)}, still moving: `) +
        (g.length ? `<b>${g.length} group${g.length > 1 ? "s" : ""}</b> of ${g.map(x => x.mem.length).join(", ")} neurons, ` +
          `whose members' mixtures differ by at most ${sci(spread)}` : "no neuron ended with a live synapse path to an input") +
        (nL ? `; <b>${nL}</b> neuron${nL > 1 ? "s" : ""} ended with no live synapse path to an input.` : ".");
    } else {
      const live = pts.filter(q => !q.lost).length;
      status.innerHTML = `t = ${ui.fmtFixed(f.t, 2)}: the neurons sit at <b>${live}</b> distinct mixture${live > 1 ? "s" : ""}${run.lost.size ? ", besides the grey rings" : ""}.`;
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
      const nPts = pts.filter(q => !q.lost).length;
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
    if (run.lost.size) { gs.push({ start: order.length, end: order.length + run.lost.size, color: P.mute2, label: "lost" }); order.push(...[...run.lost].sort((a, b) => a - b)); }
    hm.update({ groups: { rows: gs } });
    scrub.max = run.frames.length - 1;
    buildStrip();
    show(run.frames.length - 1);
    const pre = PRESETS.find(x => x.value === p.s), Pm = run.Pm;
    details.innerHTML = `<p>The rule (<a href="#hebb/hebb-rule-eq-rule">1</a>) on every synapse, lateral and input, with the exact second moment $C$ (no sampling): $N = ${N}$ neurons, three zero-mean inputs with unit variances (${pre.label}), $\\theta = ${ui.fmtFixed(p.theta, 2)}$, $\\lambda = 1$. ` +
      `Start (seed ${p.seed}): lateral weights zero, input weights drawn from an exponential distribution with mean ${LEARN.ib}. Euler steps $w \\leftarrow \\max\\big(0,\\, w + dt\\,([D]_+ - \\lambda w)\\big)$ with $dt = ${Pm.dt}$; engine.js, <code>canonicalParams()</code> (no floor). ` +
      `The run ${run.converged ? "stopped" : "was cut off"} at $t = ${ui.fmtFixed(run.tEnd, 1)}$, where the largest weight drift is $r = {}$${sci(run.r)}; the fixed-point identity (<a href="#hebb/hebb-rule-eq-fp">4</a>), measured separately, holds there to ${sci(run.ident)} in every entry for every neuron. ` +
      `<b>Lost neurons</b> (grey rings) are those with no path to an input through live synapses, synapses with $\\lambda w > r$, at the end of the run (<code>classifySynapses</code>); this is a label for the stopped run, and their input weights are still positive (${run.permanentlyLost ? `${run.permanentlyLost} exactly disconnected` : "none is exactly disconnected"}). ` +
      `${run.lost.size ? `${run.forGood.length === run.lost.size ? (run.lost.size === 1 ? "It" : `All ${run.lost.size}`) : `${run.forGood.length} of the ${run.lost.size}`} started with every input moment $(Ch_i)_b$ at or below $\\theta$, so by the <a href="#hebb/hebb-rule-lost">lemma in the maths box</a> ${run.forGood.length === 1 ? "it is" : "they are"} lost for good. ` : ""}` +
      `Groups: single linkage on the mixtures of the other neurons, cut at the largest gap; a group's members are copies to within the spread in the status line. Dots within $${SAME_TOL}$ of each other (sum of absolute differences of the mixtures) are drawn as one, with area growing with their number. The matrix shows the lateral weights on one scale for the whole run.</p>`;
    ui.renderMath(details);
  }

  function set(patch, write = true) {                // write = false: applying state that came from the URL
    Object.assign(p, patch);
    if (write) ctx.setParams({ theta: p.theta, s: p.s, seed: p.seed });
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
    const th = q.get("theta") ?? 0.4, s = q.get("s") ?? "indep", sd = q.get("seed") ?? 0, patch = {};     // a removed key restores the default
    if (Number.isFinite(+th) && +th !== p.theta) patch.theta = Math.max(0, Math.min(0.8, +th));
    if (s !== p.s && PRESETS.some(x => x.value === s)) patch.s = s;
    if (Number.isFinite(+sd) && +sd !== p.seed) patch.seed = Math.max(0, Math.round(+sd));
    if (Object.keys(patch).length) set(patch, false);
  });
  run = runLearn(p);
  onRun();
  slot.style.minHeight = "0";                          // the reserved space is no longer needed
}
