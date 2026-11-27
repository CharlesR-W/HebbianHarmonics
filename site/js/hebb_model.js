// Part I, section "model" (The model and the harmonic embedding). Three figures on the small example network:
//  1 embed  the same ten neurons in neuron space (pies on the wiring) and input space (the triangle), linked by hover,
//           with a voltage trace below: the inputs jump, the chosen neuron settles on h_i . g
//  2 cov    E[u_i u_j] = h_i' C h_j: two draggable mixtures and the scatter of their voltages
//  3 pull   (in a disclosure) one synapse pulls its two neurons together along straight lines in the triangle
// URL keys (namespaced model.*): n (chosen neuron, fig 1), cs (input preset, fig 2), pi, pj, pw (fig 3).
// Model code in hebb_model_net.js, drawing helpers in hebb_model_draw.js. Contract: DESIGN.md §2a.
import * as ui from "./ui.js";
import { svgEl, scatter } from "./charts.js";
import { P } from "./palette.js";
import * as M from "./hebb_model_net.js";
import * as D from "./hebb_model_draw.js";

const B = 3, SUB = D.SUBS, INC = [0, 1, 2].map(b => P.cat[b]);
const pct = x => `${Math.round(100 * x)}%`;
const f2 = x => ui.fmtFixed(x, 2);
// a mixture written out: "0.50 g1 + 0.20 g2 + 0.30 g3" (HTML, inputs coloured)
const mixHtml = h => h.map((v, b) => `${f2(v)}&thinsp;<b style="color:${INC[b]}">g${SUB[b]}</b>`).join(" + ");

export async function init(root, ctx) {
  figEmbed(ctx);
  figCov(ctx);
  figPull(ctx);
  root.querySelectorAll(".hm-slot").forEach(el => { el.style.minHeight = "0"; });     // the reserved space is no longer needed
}

// ============================================================ 1. neuron space, input space, and the voltage settling
function figEmbed(ctx) {
  const slot = ctx.slot("embed");
  slot.replaceChildren();
  const H = M.smallH(), hOf = i => M.rowOf(H, i);
  const pair = ui.h("div", { class: "space-pair" }); slot.append(pair);
  const left = D.panel(pair, "neuron", "neuron space"), right = D.panel(pair, "input", "input space");
  const sN = D.svgRoot(left, ...D.NET_VB, "The network, each neuron drawn as a pie of the three input colours");
  const sT = D.svgRoot(right, ...D.NET_VB, "The same neurons as points in the triangle of inputs");
  const L = D.netLayout();
  D.drawEdges(svgEl("g", {}, sN), L, { opacity: 0.28 });
  D.drawInputs(sN, L);
  const T = D.triangle(sT, ...D.NET_VB, { centre: true, top: 20 });
  const ringN = svgEl("circle", { r: 24, fill: "none", stroke: P.fg, "stroke-width": 2.5, opacity: 0 }, sN);
  const ringT = svgEl("circle", { r: 18, fill: "none", stroke: P.fg, "stroke-width": 2.5, opacity: 0 }, sT);
  const nodes = svgEl("g", {}, sN), dots = svgEl("g", {}, sT);

  // the voltage trace
  const read = ui.h("div", { class: "hm-readout" });
  const btn = ui.h("button", { type: "button", class: "hm-btn", text: "Pause" });
  slot.append(ui.h("div", { class: "hm-trace-head" }, read, btn));
  const traceBox = ui.h("div", { class: "hm-trace" }); slot.append(traceBox);
  const VR = 2.5;
  const TW = Math.max(340, Math.min(760, Math.round(slot.clientWidth || 760)));     // viewBox ~ on-screen size, so text stays legible on phones
  const trace = D.traceChart(traceBox, {
    span: 10, yr: [-VR, VR], width: TW, height: TW < 500 ? 200 : 190,
    series: [...INC.map(c => ({ color: c, width: 1.8, opacity: 0.75 })), { color: P.fg, width: 1.6, dash: "5 4" }, { color: P.fg, width: 3 }],
  });
  const leg = ui.legend({ parent: slot, items: [] });

  let sel = Math.round(ctx.param("n", 2)) - 1; if (!(sel >= 0 && sel < M.NS)) sel = 1;
  const target = (i, g) => { const h = hOf(i); return h[0] * g[0] + h[1] * g[1] + h[2] * g[2]; };
  function select(i) {
    sel = i;
    const [x, y] = L.int[i], [tx, ty] = T.at(hOf(i));
    ringN.setAttribute("cx", x); ringN.setAttribute("cy", y); ringN.setAttribute("opacity", 1);
    ringT.setAttribute("cx", tx); ringT.setAttribute("cy", ty); ringT.setAttribute("opacity", 1);
    read.innerHTML = `<b>Neuron ${i + 1}</b> settles at u<sub>${i + 1}</sub> = ${mixHtml(hOf(i))}`;
    leg.set([...[0, 1, 2].map(b => ({ label: `input g${SUB[b]}`, color: INC[b], shape: "line" })),
      { label: `neuron ${i + 1}`, color: P.fg, shape: "line" }, { label: `h<sub>${i + 1}</sub>ᵀg, where it settles`, color: P.fg, shape: "dash" }]);
    trace.clear(); for (const [t, g, u] of hist) trace.push(t, [g[0], g[1], g[2], target(i, g), u[i]]); trace.redraw();
  }
  const bind = (g, i) => {
    g.addEventListener("pointerenter", () => select(i));
    g.addEventListener("click", () => { select(i); ctx.setParams({ n: i + 1 }); });
  };
  L.int.forEach(([x, y], i) => {
    const g = svgEl("g", { style: "cursor:pointer" }, nodes);
    D.pie(g, x, y, 17, hOf(i));
    D.txt(g, x, y - 22, String(i + 1), { "text-anchor": "middle", "font-size": 13, fill: P.ink2 });
    svgEl("circle", { cx: x, cy: y, r: 22, fill: "transparent" }, g);
    bind(g, i);
  });
  for (let i = 0; i < M.NS; i++) {
    const [x, y] = T.at(hOf(i)), g = svgEl("g", { style: "cursor:pointer" }, dots);
    D.pie(g, x, y, 12, hOf(i));
    D.txt(g, x + 15, y - 7, String(i + 1), { "font-size": 13, fill: P.ink2 });
    svgEl("circle", { cx: x, cy: y, r: 15, fill: "transparent" }, g);
    bind(g, i);
  }

  // dynamics: inputs jump every HOLD seconds; tau du/dt = -(L_II u + L_IB g); the slowest mode decays in 0.3 s
  const HOLD = 2.5, relax = M.makeRelaxer(1 / (0.3 * M.slowestRate()));
  const rnd = M.rng(7), drawG = () => [0, 1, 2].map(() => Math.max(-2.4, Math.min(2.4, rnd.normal())));
  let t = 0, nextJump = 0, g = [0, 0, 0];
  const u = new Float64Array(M.NS), hist = [];
  function advance(dt) {
    if (t >= nextJump) { g = drawG(); nextJump += HOLD; }
    relax(u, g, dt); t += dt;
    hist.push([t, g.slice(), Float64Array.from(u)]);
    while (hist.length > 2 && hist[1][0] < t - 10) hist.shift();
    trace.push(t, [g[0], g[1], g[2], target(sel, g), u[sel]]);
  }
  for (let k = 0; k < 600; k++) advance(1 / 60);       // ten seconds of history, so the figure is never empty
  select(sel);
  ctx.onParams(q => { const k = Math.round(+(q.get("n") ?? 2)) - 1; if (k >= 0 && k < M.NS && k !== sel) select(k); });     // a removed key restores the default
  let playing = !ui.reducedMotion();
  const setBtn = () => { btn.textContent = playing ? "Pause" : "Play"; btn.setAttribute("aria-pressed", String(playing)); };
  btn.addEventListener("click", () => { playing = !playing; setBtn(); });
  setBtn();
  ui.animate(slot, dt => { if (!playing || !ctx.visible) return; advance(Math.min(dt, 0.1)); trace.redraw(); });
}

// ============================================================ 2. firing together = overlap of mixtures
const COV_PRESETS = [
  { value: "ind", label: "independent", S: M.sigma3(0, 0, 0) },
  { value: "pos", label: "g₁, g₂ correlated", S: M.sigma3(0.8, 0, 0) },
  { value: "neg", label: "g₁, g₂ anticorrelated", S: M.sigma3(-0.8, 0, 0) },
];
function figCov(ctx) {
  const slot = ctx.slot("cov"), NSAMP = 2000;
  slot.replaceChildren();
  let cs = ctx.param("cs", "ind"); if (!COV_PRESETS.some(p => p.value === cs)) cs = "ind";
  const hs = [[0.75, 0.15, 0.10], [0.35, 0.50, 0.15]], names = ["i", "j"];
  const two = ui.h("div", { class: "hm-two" }); slot.append(two);
  const left = D.panel(two, "input", "input space"), right = ui.h("div", { class: "hm-panel" }); two.append(right);
  const VW = 520, VH = 420;
  const svg = D.svgRoot(left, VW, VH, "Two draggable neurons in the triangle of inputs");
  const T = D.triangle(svg, VW, VH, { top: 26 });
  const gN = svgEl("g", {}, svg);
  const scBox = ui.h("div"); right.append(scBox);
  const read = ui.h("div", { class: "hm-readout" }); right.append(read);
  const seg = ui.segmented({ label: "inputs", options: COV_PRESETS.map(p => ({ value: p.value, label: p.label })), value: cs,
    onChange: v => { cs = v; ctx.setParams({ cs: v }); update(); } });
  slot.append(ui.h("div", { class: "hm-controls" }, seg.el));
  const Z = M.normals3(NSAMP, 11);
  const sc = scatter(scBox, { x: [], y: [], color: P.ink2, size: 1.8, xrange: [-3.2, 3.2], yrange: [-3.2, 3.2], equal: true, height: 360,
    xlabel: "voltage of neuron i", ylabel: "voltage of neuron j" });
  let G = null, S = null;
  function samples() {
    S = COV_PRESETS.find(p => p.value === cs).S; const Lc = M.chol3(S);
    G = new Float64Array(3 * NSAMP);
    for (let s = 0; s < NSAMP; s++) for (let a = 0; a < 3; a++) { let v = 0; for (let k = 0; k <= a; k++) v += Lc[a * 3 + k] * Z[3 * s + k]; G[3 * s + a] = v; }
  }
  function drawNeurons() {
    gN.replaceChildren();
    hs.forEach((h, k) => {
      const [x, y] = T.at(h), g = svgEl("g", { style: "cursor:grab" }, gN);
      svgEl("circle", { cx: x, cy: y, r: 24, fill: "transparent" }, g);
      D.pie(g, x, y, 17, h, { sw: 1.5 });
      D.txt(g, x + 22, y - 14, `neuron ${names[k]}`, { "font-size": 15, "font-weight": 700 });
      g.addEventListener("pointerdown", ev => startDrag(ev, k));
    });
  }
  let drag = null;
  function startDrag(ev, k) { drag = k; svg.setPointerCapture(ev.pointerId); ev.preventDefault(); }
  svg.addEventListener("pointermove", ev => { if (drag == null) return; const p = D.svgPoint(svg, ev); hs[drag] = T.inv(p.x, p.y); update(); });
  const end = () => { drag = null; };
  svg.addEventListener("pointerup", end); svg.addEventListener("pointercancel", end);
  function update() {
    if (S !== COV_PRESETS.find(p => p.value === cs).S) samples();
    drawNeurons();
    const x = new Float64Array(NSAMP), y = new Float64Array(NSAMP);
    let m = 0;
    for (let s = 0; s < NSAMP; s++) {
      let a = 0, c = 0; for (let b = 0; b < 3; b++) { a += hs[0][b] * G[3 * s + b]; c += hs[1][b] * G[3 * s + b]; }
      x[s] = a; y[s] = c; m += a * c;
    }
    m /= NSAMP;
    const pred = M.quadForm(hs[0], S, hs[1]);
    sc.update({ x: Array.from(x), y: Array.from(y) });
    read.innerHTML = `<div>h<sub>i</sub> = (${hs[0].map(f2).join(", ")}), h<sub>j</sub> = (${hs[1].map(f2).join(", ")})</div>` +
      `<div>average product of the ${ui.fmtInt(NSAMP)} dots: <b>${ui.fmtFixed(m, 3)}</b> · h<sub>i</sub><sup>⊤</sup>C h<sub>j</sub>: <b>${ui.fmtFixed(pred, 3)}</b></div>`;
  }
  update();
  ctx.onParams(q => { const v = q.get("cs") ?? "ind"; if (v !== cs && COV_PRESETS.some(x => x.value === v)) { cs = v; seg.set(v); update(); } });
}

// ============================================================ 3. one synapse pulls two neurons together
function figPull(ctx) {
  const slot = ctx.slot("pull");
  slot.replaceChildren();
  let pi = ctx.param("pi", 7) - 1, pj = ctx.param("pj", 8) - 1, w = Math.max(0, Math.min(10, ctx.param("pw", 2)));
  if (!(pi >= 0 && pi < M.NS && pj >= 0 && pj < M.NS && pi !== pj)) { pi = 6; pj = 7; }
  const H0 = M.smallH();                                   // the network as drawn in figure 1 (grey rings)
  const pairEl = ui.h("div", { class: "space-pair" }); slot.append(pairEl);
  const left = D.panel(pairEl, "neuron", "neuron space"), right = D.panel(pairEl, "input", "input space");
  const sN = D.svgRoot(left, ...D.NET_VB, "The network with one synapse highlighted"), sT = D.svgRoot(right, ...D.NET_VB, "The triangle, with the paths of the two chosen neurons");
  const L = D.netLayout();
  const gEdges = svgEl("g", {}, sN), gSyn = svgEl("g", {}, sN);
  D.drawInputs(sN, L);
  const gNodes = svgEl("g", {}, sN);
  const T = D.triangle(sT, ...D.NET_VB, { top: 20 });
  const gGhost = svgEl("g", {}, sT), gPath = svgEl("g", {}, sT), gDots = svgEl("g", {}, sT);
  const ctl = ui.h("div", { class: "hm-controls" }); slot.append(ctl);
  const pairLab = ui.h("div", { class: "hm-readout" });
  const sl = ui.slider({ label: "conductance $w$ of their synapse", min: 0, max: 10, step: 0.05, value: w, fmt: x => ui.fmtFixed(x, 2),
    onInput: x => { w = x; draw(); ctx.setParams({ pw: x }); } });
  ctl.append(sl.el, pairLab);
  const pick = k => {
    if (k === pi || k === pj) return;
    pi = pj; pj = k; draw(); ctx.setParams({ pi: pi + 1, pj: pj + 1 });
  };

  function draw() {
    const Hw = M.smallH({ i: pi, j: pj, w }), Hz = M.smallH({ i: pi, j: pj, w: 0 }), Hinf = M.smallH({ i: pi, j: pj, w: 1e7 });
    const R = M.effRes(pi, pj, 0), shrink = 1 / (1 + w * R);
    const hv = (Hm, i) => M.rowOf(Hm, i);
    gEdges.replaceChildren(); gSyn.replaceChildren(); gNodes.replaceChildren();
    M.EDGES.forEach(([a, b, c]) => {
      if ((a === pi && b === pj) || (a === pj && b === pi)) return;
      const [x1, y1] = D.posOf(L, a), [x2, y2] = D.posOf(L, b);
      svgEl("line", { x1, y1, x2, y2, stroke: P.edge, "stroke-width": Math.min(9, 4 * c), "stroke-linecap": "round", opacity: 0.28 }, gEdges);
    });
    const [x1, y1] = L.int[pi], [x2, y2] = L.int[pj];
    svgEl("line", { x1, y1, x2, y2, stroke: P.accent, "stroke-width": w > 0 ? Math.min(16, 1.5 + 4 * w) : 2, "stroke-linecap": "round",
      "stroke-dasharray": w > 0 ? null : "6 6", opacity: w > 0 ? 0.85 : 0.9 }, gSyn);
    L.int.forEach(([x, y], i) => {
      const g = svgEl("g", { style: "cursor:pointer" }, gNodes), on = i === pi || i === pj;
      if (on) svgEl("circle", { cx: x, cy: y, r: 23, fill: "none", stroke: P.accent, "stroke-width": 3 }, g);
      D.pie(g, x, y, 17, hv(Hw, i));
      D.txt(g, x, y - 23 - (on ? 4 : 0), String(i + 1), { "text-anchor": "middle", "font-size": 13, fill: on ? P.fg : P.ink2, "font-weight": on ? 700 : 400 });
      svgEl("circle", { cx: x, cy: y, r: 22, fill: "transparent" }, g);
      g.addEventListener("click", () => pick(i));
    });
    gGhost.replaceChildren(); gPath.replaceChildren(); gDots.replaceChildren();
    for (let i = 0; i < M.NS; i++) { const [x, y] = T.at(hv(H0, i)); svgEl("circle", { cx: x, cy: y, r: 5, fill: "none", stroke: P.mute2, "stroke-width": 1.2 }, gGhost); }
    const [mx, my] = T.at(hv(Hinf, pi));
    for (const i of [pi, pj]) {
      const [ax, ay] = T.at(hv(Hz, i));
      svgEl("line", { x1: ax, y1: ay, x2: mx, y2: my, stroke: P.accent, "stroke-width": 2, "stroke-dasharray": "5 5" }, gPath);
      svgEl("circle", { cx: ax, cy: ay, r: 3.5, fill: P.accent }, gPath);
    }
    svgEl("path", { d: `M${mx - 6},${my - 6}L${mx + 6},${my + 6}M${mx - 6},${my + 6}L${mx + 6},${my - 6}`, stroke: P.accent, "stroke-width": 2.5 }, gPath);
    for (let i = 0; i < M.NS; i++) {
      const on = i === pi || i === pj, [x, y] = T.at(hv(Hw, i)), g = svgEl("g", { style: "cursor:pointer" }, gDots);
      if (on) svgEl("circle", { cx: x, cy: y, r: 17, fill: "none", stroke: P.accent, "stroke-width": 3 }, g);
      D.pie(g, x, y, on ? 12 : 8, hv(Hw, i), { sw: on ? 1.2 : 0.8 });
      D.txt(g, x + (on ? 19 : 11), y - (on ? 9 : 6), String(i + 1), { "font-size": on ? 14 : 12, fill: on ? P.fg : P.mute, "font-weight": on ? 700 : 400 });
      svgEl("circle", { cx: x, cy: y, r: 14, fill: "transparent" }, g);
      g.addEventListener("click", () => pick(i));
    }
    const w0 = M.lateralW(pi, pj);
    pairLab.innerHTML = `Neurons <b>${pi + 1}</b> and <b>${pj + 1}</b>${w0 > 0 ? ` (wired with $w = ${w0}$ in the network above)` : " (not wired in the network above)"}: ` +
      (w > 0 ? `the gap between their mixtures is <b>${pct(shrink)}</b> of what it is with the synapse cut.` : "synapse cut; the dots at the ends of the dashed lines mark this state.");
    ui.renderMath(pairLab);
  }
  draw();
  ctx.onParams(q => {
    const a = Math.round(+(q.get("pi") ?? 7)) - 1, b = Math.round(+(q.get("pj") ?? 8)) - 1, x = q.get("pw") ?? 2;     // a removed key restores the default
    let ch = false;
    if (a >= 0 && a < M.NS && b >= 0 && b < M.NS && a !== b && (a !== pi || b !== pj)) { pi = a; pj = b; ch = true; }
    if (x != null && Number.isFinite(+x)) { const v = Math.max(0, Math.min(10, +x)); if (v !== w) { w = v; sl.set(v); ch = true; } }
    if (ch) draw();
  });
}
