// Part I, section 4 "recovery": what a trained network's weights say about the inputs' second moment C.
// Figure 1 replays one trained network per threshold (weights -> H -> what each group measures -> completion vs truth)
// and computes the two-matrices-same-weights example live. Figure 2 replays the pooling pilot. Data and every number:
// data/hebb/recovery/pilot.json (hebb/hebb1/recovery_pilot.py). Contract: DESIGN.md §2a.
import * as ui from "./ui.js";
import { heatmap, lineChart, svgEl } from "./charts.js";
import { P, catColor, colorOf } from "./palette.js";

const DATA = "data/hebb/recovery/pilot.json";
const SUBS = "₀₁₂₃₄₅₆₇₈₉";
const gl = b => "g" + String(b + 1).split("").map(c => SUBS[+c]).join("");
const pct = v => (Math.abs(v) < 0.01 && v !== 0 ? `${(100 * v).toPrecision(1)}%` : ui.fmtPct(v, Math.abs(v) < 0.1 ? 1 : 0));
const mean = a => a.reduce((s, x) => s + x, 0) / a.length;
const niceUp = x => { const e = 10 ** Math.floor(Math.log10(x)), m = x / e; return (m <= 1 ? 1 : m <= 1.5 ? 1.5 : m <= 2 ? 2 : m <= 2.5 ? 2.5 : m <= 3 ? 3 : m <= 4 ? 4 : m <= 5 ? 5 : m <= 6 ? 6 : m <= 8 ? 8 : 10) * e; };
const cRange = d => Math.ceil(10 * Math.max(...d.C.flat().map(Math.abs))) / 10;
let dataP = null;
const load = () => (dataP ||= fetch(DATA, { cache: "no-cache" }).then(r => { if (!r.ok) throw new Error(`${DATA}: HTTP ${r.status}`); return r.json(); }));

export async function init(root, ctx) {
  sameWeights(ctx.slot("same"));
  const d = await load();
  pipeline(ctx, d);
  pooling(ctx, d);
  linePlot(ctx, d);
  oneHot(ctx, d);
}

// ------------------------------------------------------------------------------ figure 1: one network, left to right
function pipeline(ctx, d) {
  const slot = ctx.slot("pipeline"); slot.replaceChildren();
  const B = d.config.B, unknowns = d.unknowns, ths = d.examples.map(e => e.theta);
  let th0 = ctx.param("theta", 0.4); if (!ths.includes(th0)) th0 = 0.4;
  const seg = ui.segmented({ label: "network trained at $\\theta =$", options: ths.map(t => ({ value: t, label: String(t) })), value: th0,
    onChange: t => { show(t); ctx.setParams({ theta: t === 0.4 ? null : t }); } });
  slot.append(ui.h("div", { class: "hr-controls" }, seg.el));

  const row1 = ui.h("div", { class: "hr-row1" }), row2 = ui.h("div", { class: "hr-row2" });
  const panel = (parent, kicker, title, cls = "") => {
    const body = ui.h("div", { class: "hr-body" });
    const p = ui.h("div", { class: "hr-panel " + cls }, ui.h("div", { class: "hr-head" }, ui.h("span", { class: "hr-kicker", text: kicker }), ui.h("span", { class: "hr-title", html: title })), body);
    parent.append(p); return body;
  };
  const arrow = (parent, label) => parent.append(ui.h("div", { class: "hr-arrow", html: `<span>${label}</span><b>→</b>` }));
  const bW = panel(row1, "learned", "weights: lateral | input", "hr-w");
  arrow(row1, "solve for<br>voltages");
  const bH = panel(row1, "computed", "mixtures $H$", "hr-h");
  arrow(row1, "fixed point<br>(1), (3)");
  const bM = panel(row1, "measured", "what each group gives", "hr-m");
  const down = ui.h("div", { class: "hr-down", html: "↓ the smallest second moment consistent with all of it, (6) in the maths below" });
  const bC = panel(row2, "chosen", "a completion $\\hat C$", "hr-c");
  arrow(row2, "compare");
  const bT = panel(row2, "actual", "true second moment $C$", "hr-c");
  const stat = ui.h("p", { class: "hr-stat" });
  slot.append(row1, down, row2, stat);

  const Cm = cRange(d);
  const covOpts = { map: "div", range: [-Cm, Cm], size: 230, rowLabels: [...Array(B)].map((_, b) => gl(b)), colLabels: [...Array(B)].map((_, b) => gl(b)), zlabel: "second moment $C_{ab}$" };
  let ex = null;
  const covTip = (i, j) => ui.tipRows(`${gl(i)}, ${gl(j)}`, [{ name: "completion", value: ui.fmt(ex.C_hat[i][j], 3) }, { name: "true", value: ui.fmt(d.C[i][j], 3) }]);
  const hC = heatmap(bC, { ...covOpts, tooltip: covTip });
  const hT = heatmap(bT, { ...covOpts, tooltip: covTip });
  let hW = null, hH = null, meas = null;

  function show(th) {
    ex = d.examples.find(e => e.theta === th) || d.examples[0];
    const N = ex.N, ord = ex.order, K = ex.groups.length;
    const gOf = new Int32Array(N).fill(-1);
    ex.groups.forEach((g, k) => g.members.forEach(i => { gOf[i] = k; }));
    // row groups, in display order
    const rg = []; let s = 0;
    ex.groups.forEach((g, k) => { rg.push({ start: s, end: s + g.n, color: catColor(k), label: `group ${k + 1}` }); s += g.n; });
    if (s < N) rg.push({ start: s, end: N, color: P.other, label: "lost" });
    const C2 = N + B, Wv = new Float32Array(N * C2), Hv = new Float32Array(N * B);
    let wmax = 0;
    for (let a = 0; a < N; a++) {
      const i = ord[a];
      for (let c = 0; c < N; c++) { const v = ex.Wii[i][ord[c]]; Wv[a * C2 + c] = v; wmax = Math.max(wmax, v); }
      for (let b = 0; b < B; b++) { const v = ex.Wib[i][b]; Wv[a * C2 + N + b] = v; wmax = Math.max(wmax, v); Hv[a * B + b] = ex.H[i][b]; }
    }
    const who = a => { const i = ord[a], k = gOf[i]; return `neuron ${i + 1}${k >= 0 ? ` (group ${k + 1})` : " (lost)"}`; };
    const wOpts = { values: Wv, rows: N, cols: C2, map: "ink", range: [0, niceUp(wmax)], size: 290, zlabel: "weight $w$",
      groups: { rows: rg, cols: [...rg.map(g => ({ ...g, label: "" })), { start: N, end: C2, color: P.ink2, label: "inputs" }] },
      xlabel: "neurons | inputs", ylabel: "neuron",
      tooltip: (a, c, v) => ui.tipRows(who(a), [{ name: c < N ? `to ${who(c)}` : `to input ${gl(c - N)}`, value: ui.fmt(v, 3) }]) };
    const hOpts = { values: Hv, rows: N, cols: B, map: "seq", range: [0, 1], square: false, size: 120, cellH: 290 / C2, zlabel: "share $h_{ib}$", ticks: [0, 1],
      groups: { rows: rg, cols: [] }, colLabels: [...Array(B)].map((_, b) => gl(b)), xlabel: "input",
      tooltip: (a, b, v) => ui.tipRows(who(a), [{ name: `share of ${gl(b)}`, value: ui.fmt(v, 3) }]) };
    if (!hW) { hW = heatmap(bW, wOpts); hH = heatmap(bH, hOpts); } else { hW.update(wOpts); hH.update(hOpts); }
    meas = measured(bM, ex, th, B, d.config.params.lam);
    hC.update({ values: ex.C_hat }); hT.update({ values: d.C });
    const unres = ex.n_unresolved ? ` and ${ex.n_unresolved} lost (ended with no live synapse path to an input; left out)` : "";
    stat.innerHTML = `${N} neurons: ${K} group${K === 1 ? "" : "s"} of copies${unres} · ${ui.fmtInt(ex.live_ib)} live input and ${ui.fmtInt(ex.live_ii)} live lateral synapses · `
      + `<b class="hr-big">${ex.rank}</b> independent equations for the <b>${unknowns}</b> unknowns · completion error ‖Ĉ − C‖/‖C‖ <b class="hr-big">${pct(ex.rel_err)}</b>`;
    const t1 = ctx.slot("title1");
    if (t1) t1.innerHTML = `The weights of a network trained at θ = ${th} give ${ex.rank} independent equations for the ${unknowns} entries of the inputs' second moment.`;
    details1(ctx, d, ex);
  }
  show(th0);
  ui.renderMath(slot);
  ctx.onParams(p => { const t = +(p.get("theta") ?? 0.4); if (ths.includes(t) && t !== seg.get()) { seg.set(t); show(t); } });
}

// what each group of copies measures: on its support (C h)_b = theta + lambda w_b (a bar); elsewhere only <= theta
function measured(el, ex, th, B, lam) {
  el.replaceChildren();
  const groups = ex.groups, W = 300, rowH = 54, top = 4, lw = 0, colW = (W - lw - 4) / B;
  const ys = groups.flatMap(g => g.S.map(b => th + lam * g.w[b]));
  const ymax = niceUp(1.05 * Math.max(th * 1.4, ...ys));
  const Hh = top + groups.length * rowH + 16;
  const svg = svgEl("svg", { viewBox: `0 0 ${W} ${Hh}`, class: "hr-meas", role: "img", "aria-label": "measured combinations per group" }, el);
  groups.forEach((g, k) => {
    const y0 = top + k * rowH + 12, base = y0 + rowH - 16, sc = v => base - (Math.max(v, 0) / ymax) * (rowH - 18);
    svgEl("circle", { cx: 4, cy: y0 - 5.5, r: 3.6, fill: catColor(k) }, svg);
    const lab = svgEl("text", { x: 11, y: y0 - 2, class: "hr-meas-lab" }, svg);
    lab.textContent = `group ${k + 1} · ${g.n} cop${g.n === 1 ? "y" : "ies"} · c = ${ui.fmt(g.c, 3)}`;
    svgEl("line", { x1: lw, x2: W, y1: base + .5, y2: base + .5, stroke: P.line }, svg);
    svgEl("line", { x1: lw, x2: W, y1: sc(th), y2: sc(th), stroke: P.mute2, "stroke-dasharray": "3 3" }, svg);
    for (let b = 0; b < B; b++) {
      const x = lw + 2 + b * colW, on = g.S.includes(b);
      const hit = svgEl("rect", { x, y: y0, width: colW, height: rowH - 16, fill: "transparent" }, svg);
      if (on) {
        const v = th + lam * g.w[b];
        svgEl("rect", { x: x + colW * .15, y: sc(v), width: colW * .7, height: base - sc(v), fill: catColor(k), opacity: .9 }, svg);
        hit.addEventListener("pointermove", ev => ui.showTip(ev.clientX, ev.clientY, ui.tipRows(`group ${k + 1}, input ${gl(b)}`, [
          { name: "θ + λw", value: ui.fmt(v, 4) }, { name: "true (Ch)", value: ui.fmt(g.Ch[b], 4) }, { name: "share h", value: ui.fmt(g.h[b], 3) }], "live input synapse: (Ch) = θ + λw to within the drift r")));
      } else {
        const yc = sc(th + lam * g.w[b] + ex.residual);      // the dormant bound, not the threshold
        svgEl("path", { d: `M${x + colW * .22},${yc}H${x + colW * .78}M${x + colW * .5},${yc}V${base}`, stroke: P.mute, "stroke-width": 1.2, "stroke-dasharray": null, fill: "none", opacity: .7 }, svg);
        hit.addEventListener("pointermove", ev => ui.showTip(ev.clientX, ev.clientY, ui.tipRows(`group ${k + 1}, input ${gl(b)}`, [
          { name: "known only", value: `≤ θ + λw + r = ${ui.fmt(th + lam * g.w[b] + ex.residual, 4)}` }, { name: "true (Ch)", value: ui.fmt(g.Ch[b], 4) }], "dormant synapse: a bound on a weighted average")));
      }
      hit.addEventListener("pointerleave", ui.hideTip);
      appendTop(svg, hit);
    }
  });
  // input labels under the last row
  for (let b = 0; b < B; b++) { const t = svgEl("text", { x: lw + 2 + (b + .5) * colW, y: Hh - 3, "text-anchor": "middle", class: "hr-meas-tick" }, svg); t.textContent = gl(b); }
  const key = ui.h("div", { class: "hr-meas-key", html: `bar: $\\theta + \\lambda w_b$, equal to $(Ch)_b$ within $r$ (live input) · cap: only $(Ch)_b \\le \\theta + \\lambda w_b + r$ (dormant; dashed line $\\theta$)` });
  el.append(key); ui.renderMath(key);
  return svg;
}
const appendTop = (svg, node) => svg.appendChild(node);   // hit areas above the marks

// ------------------------------------------------------------------------------ two second moments, same weights (live)
function sameWeights(slot) {
  if (!slot) return;
  slot.replaceChildren();
  const th = 0.2, lam = 1, w = [0.5, 0.5];
  const cases = [{ name: "C_1", C: [[1, 0.4], [0.4, 1]] }, { name: "C_2", C: [[1.4, 0], [0, 1.4]] }];
  const drift = (C, x) => { const a = x[0] + x[1], h = [x[0] / a, x[1] / a]; return [0, 1].map(b => Math.max(C[b][0] * h[0] + C[b][1] * h[1] - th, 0) - lam * x[b]); };
  const jac = C => {
    const e = 1e-6, J = [[0, 0], [0, 0]];
    for (let k = 0; k < 2; k++) { const p = w.slice(), m = w.slice(); p[k] += e; m[k] -= e; const fp = drift(C, p), fm = drift(C, m); for (let b = 0; b < 2; b++) J[b][k] = (fp[b] - fm[b]) / (2 * e); }
    return J;
  };
  const eig2 = M => { const tr = M[0][0] + M[1][1], det = M[0][0] * M[1][1] - M[0][1] * M[1][0], q = tr * tr / 4 - det; const s = Math.sqrt(Math.max(q, 0)); return [tr / 2 - s, tr / 2 + s]; };
  const f2 = v => ui.fmtFixed(v, 2);
  // the network: one neuron, two inputs
  const net = ui.h("div", { class: "hr-net" });
  const svg = svgEl("svg", { viewBox: "0 0 150 120", class: "hr-net-svg", role: "img", "aria-label": "one neuron with two input synapses of weight one half" }, net);
  [[30, 96], [120, 96]].forEach(([x, y], b) => {
    svgEl("line", { x1: 75, y1: 30, x2: x, y2: y - 9, stroke: P.fg, "stroke-width": 2.4, opacity: .55 }, svg);
    const t = svgEl("text", { x: (75 + x) / 2 + (b ? 8 : -8), y: 62, "text-anchor": b ? "start" : "end", class: "hr-net-w" }, svg); t.textContent = "w = ½";
    svgEl("rect", { x: x - 9, y: y - 9, width: 18, height: 18, fill: catColor(b), stroke: P.fg, "stroke-width": 1.2 }, svg);
    const l = svgEl("text", { x, y: y + 22, "text-anchor": "middle", class: "hr-net-lab" }, svg); l.textContent = gl(b);
  });
  svgEl("circle", { cx: 75, cy: 30, r: 11, fill: P.interior, stroke: P.surface, "stroke-width": 1.5 }, svg);
  net.append(ui.h("div", { class: "hr-net-cap", html: "the same weights<br>$\\theta = 0.2,\\ \\lambda = 1,\\ h = (\\tfrac12, \\tfrac12)$" }));
  const cards = cases.map(({ name, C }) => {
    const h = [0.5, 0.5], Ch = [C[0][0] * h[0] + C[0][1] * h[1], C[1][0] * h[0] + C[1][1] * h[1]];
    const wFix = Ch.map(v => Math.max(v - th, 0) / lam), res = Math.max(...drift(C, w).map(Math.abs));
    const A = C.map(r => r.map(v => v - th)), ev = eig2(A), c = (A[0][0] * h[0] + A[0][1] * h[1]) / h[0];
    const other = Math.abs(ev[0] - c) < 1e-9 ? ev[1] : ev[0], top = c >= other - 1e-12;
    const je = eig2(jac(C)), stable = Math.max(...je) < 0;
    const grid = ui.h("div", { class: "hr-mat" }, ...C.flat().map(v => ui.h("span", { style: { background: colorOf("div", v, -1.4, 1.4), color: Math.abs(v) > 0.9 ? "#fff" : P.fg }, text: f2(v) })));
    return ui.h("div", { class: "hr-case" },
      ui.h("div", { class: "hr-case-name", html: `$${name}$` }), grid,
      ui.h("div", { class: "hr-case-rows", html:
        `<div>$C h = (${f2(Ch[0])}, ${f2(Ch[1])})$, so $w = (${f2(wFix[0])}, ${f2(wFix[1])})$ <span class="hr-mute">(drift ${ui.fmt(res, 1)})</span></div>`
        + `<div>eigenvalues of $A$: <b>${f2(c)}</b> along $h$, ${f2(other)} across</div>`
        + `<div>measured $c = ${f2(c)}$ is the top one: <b class="${top ? "hr-yes" : "hr-no"}">${top ? "yes" : "no"}</b></div>`
        + `<div>fixed point <b class="${stable ? "hr-yes" : "hr-no"}">${stable ? "stable" : "unstable"}</b> <span class="hr-mute">(rates ${f2(je[0])}, ${f2(je[1])})</span></div>` }));
  });
  slot.append(ui.h("div", { class: "hr-same-row" }, net, ...cards));
  ui.renderMath(slot);
}

// ------------------------------------------------------------------------------ figure 2: pooling thresholds
function pooling(ctx, d) {
  const slot = ctx.slot("pool"); slot.replaceChildren();
  const B = d.config.B, unknowns = d.unknowns, nSeeds = d.config.seeds.length, nT = d.config.thetas.length;
  let mode = ctx.param("pool", "all"); if (!["one", "all"].includes(mode)) mode = "all";
  const seg = ui.segmented({ label: "networks trained per threshold", options: [{ value: "one", label: "1" }, { value: "all", label: String(nSeeds) }], value: mode,
    onChange: v => { mode = v; draw(); ctx.setParams({ pool: v === "all" ? null : v }); } });
  slot.append(ui.h("div", { class: "hr-controls" }, seg.el));
  const two = ui.h("div", { class: "hr-two" }), boxR = ui.h("div"), boxE = ui.h("div"); two.append(boxR, boxE); slot.append(two);
  const filmHead = ui.h("div", { class: "hr-film-head" }), film = ui.h("div", { class: "hr-film" });
  slot.append(filmHead, film);
  const rankC = lineChart(boxR, { series: [{ name: "independent equations", y: [0] }], xlabel: "thresholds pooled", ylabel: "independent equations", yrange: [0, unknowns + 6], height: 230,
    refs: [{ y: unknowns, label: `${unknowns} unknowns` }], xfmt: v => ui.fmtInt(v), yfmt: v => ui.fmtInt(v), xname: "thresholds" });
  const errC = lineChart(boxE, { series: [{ name: "completion error", y: [0] }], xlabel: "thresholds pooled", ylabel: "relative error", height: 230, yfmt: v => pct(v), xfmt: v => ui.fmtInt(v), xname: "thresholds" });
  const Cm = cRange(d);
  const ctlBox = ui.h("div", { class: "hr-ctl" });
  function draw() {
    const rows = d.curves[mode], ks = rows.map(r => r.k);
    const st = key => ({ m: rows.map(r => mean(r[key])), lo: rows.map(r => Math.min(...r[key])), hi: rows.map(r => Math.max(...r[key])) });
    const R = st("rank"), E = st("rel_err"), Nf = st("null_frac");
    rankC.update({ series: [{ name: "independent equations", x: ks, y: R.m, band: [R.lo, R.hi], color: catColor(0), dots: true }] });
    errC.update({ series: [
      { name: "completion error ‖Ĉ − C‖/‖C‖", x: ks, y: E.m, band: [E.lo, E.hi], color: catColor(0), dots: true },
      { name: "share of C invisible to the live measurements", x: ks, y: Nf.m, color: P.mute, dash: true }],
      yrange: [0, niceUp(1.05 * Math.max(...E.hi, ...Nf.m))] });
    const t2 = ctx.slot("title2");
    const wish = d.controls.filter(c => c.name.startsWith("Wishart")).map(c => c[mode].null_frac);
    if (t2) t2.innerHTML = `Pooling networks trained at ${nT} thresholds raises the independent equations from about ${Math.round(R.m[0])} to ${R.m[R.m.length - 1]} of the ${unknowns} unknowns.`;
    // the nested sequence of completions
    const frames = d.frames[mode];
    filmHead.innerHTML = `Completions as thresholds are added (${mode === "all" ? `${nSeeds} networks` : "one network"} per threshold), next to the truth`;
    film.replaceChildren();
    const cell = (M, head, foot, last) => {
      const box = ui.h("div", { class: "hr-film-cell" + (last ? " hr-film-true" : "") }, ui.h("div", { class: "hr-film-top", html: head }));
      const hm = ui.h("div", { class: "hr-film-map" }); box.append(hm, ui.h("div", { class: "hr-film-foot", html: foot }));
      film.append(box);
      heatmap(hm, { values: M, map: "div", range: [-Cm, Cm], size: last ? 128 : 96, colorbar: last, zlabel: "$C_{ab}$", ticks: [-Cm, 0, Cm],
        tooltip: (i, j, v) => ui.tipRows(`${gl(i)}, ${gl(j)}`, [{ name: last ? "true" : "completion", value: ui.fmt(v, 3) }, ...(last ? [] : [{ name: "true", value: ui.fmt(d.C[i][j], 3) }])]) });
    };
    frames.forEach(f => cell(f.C_hat, `${f.k} threshold${f.k === 1 ? "" : "s"}`, `rank <b>${f.rank}</b> · error <b>${pct(f.rel_err)}</b>`, false));
    cell(d.C, "true $C$", "&nbsp;", true);
    ui.renderMath(filmHead); ui.renderMath(film);
    // the same pooling for other second moments
    const rowsC = [{ name: "these inputs (above)", r: { rank: R.m[R.m.length - 1], rel_err: E.m[E.m.length - 1], null_frac: Nf.m[Nf.m.length - 1] } },
      ...d.controls.map((c, i) => ({ name: `(${i + 1}) ` + c.name.replace(/ \(rng \d+\)|, js seed \d+/, "").replace("structured + 0.05 x random symmetric", "these + a small random symmetric part").replace("Wishart, 12 dof", "random (Wishart, 12 degrees of freedom)"), r: c[mode] }))];
    ctlBox.innerHTML = `<div class="hr-film-head">Everything pooled (${nT} thresholds, ${mode === "all" ? `${nSeeds} networks` : "one network"} each), for other second moments: for random ones ${pct(Math.min(...wish))} to ${pct(Math.max(...wish))} of $C$ is invisible to the live measurements</div>
      <div class="table-scroll"><table class="data"><thead><tr><th>second moment</th><th class="num">independent equations</th><th class="num">share of $C$ invisible</th><th class="num">completion error</th></tr></thead><tbody>`
      + rowsC.map(x => `<tr><td>${x.name}</td><td class="num">${x.r.rank} of ${unknowns}</td><td class="num">${pct(x.r.null_frac)}</td><td class="num">${pct(x.r.rel_err)}</td></tr>`).join("") + `</tbody></table></div>`;
    slot.append(ctlBox); ui.renderMath(ctlBox);
  }
  draw();
  details2(ctx, d);
  ctx.onParams(p => { const v = p.get("pool") || "all"; if (v !== mode && ["one", "all"].includes(v)) { mode = v; seg.set(v); draw(); } });
}

// ------------------------------------------------------------------------------ disclosure: the rule's line
function linePlot(ctx, d) {
  const slot = ctx.slot("line"); if (!slot) return;
  const live = d.line.filter(p => p.code === 2), pin = d.line.filter(p => p.code === 4);
  const xs = d.line.map(p => p.x), xmin = Math.min(...xs), xmax = Math.max(...xs);
  lineChart(slot, { height: 300, xlabel: "measured second moment minus θ,  m − θ", ylabel: "λ × weight", xname: "m − θ",
    series: [
      { name: "the rule's fixed point, λw = [m − θ]₊", x: [xmin, 0, xmax], y: [0, 0, Math.max(xmax, 0)], color: P.fg, width: 1.2 },
      { name: "live synapse", x: live.map(p => p.x), y: live.map(p => p.y), points: true, r: 2.6, color: catColor(0) },
      { name: "dormant synapse (λw ≤ r)", x: pin.map(p => p.x), y: pin.map(p => p.y), points: true, r: 2.2, color: P.other },
    ] });
  const s = d.summary, note = ctx.slot("linenote");
  if (note) note.innerHTML = `Every synapse of the ${d.config.thetas.length} networks with seed 0 (one per threshold), copies merged, lost neurons left out: ${ui.fmtInt(live.length)} live synapses, largest distance from the line ${ui.fmt(s.line_live_max_dev, 2)}; ${ui.fmtInt(pin.length)} dormant synapses, all with $m - \\theta \\le$ ${ui.fmt(s.line_dormant_max_x, 2)}.`;
  if (note) ui.renderMath(note);
}

// ------------------------------------------------------------------------------ text filled from the data
function oneHot(ctx, d) {
  const el = ctx.slot("onehot"); if (!el) return;
  const o = d.one_hot, errs = o.runs.map(r => r.max_err).filter(v => v != null), seen = new Set(o.runs.flatMap(r => r.symbols));
  const unread = new Set(o.runs.flatMap(r => r.unread)), bounds = o.runs.flatMap(r => Object.entries(r.dormant_bound).map(([k, v]) => ({ b: +k, v })));
  const bTxt = [...unread].sort().map(b => `$p_{${b + 1}} = ${o.p[b]} \\le ${ui.fmt(Math.min(...bounds.filter(x => x.b === b).map(x => x.v)), 2)}$`).join(", ");
  el.innerHTML = `Checked numerically: in ${o.runs.length} trained networks of ${o.N} neurons on ${o.p.length} symbols ($\\theta = ${o.theta}$), every live input synapse gave its $p_b$ to within ${ui.fmt(Math.max(...errs), 1)}, and ${seen.size} of the ${o.p.length} symbols were read in at least one network. Where a network did not read a symbol, its dormant synapses gave only upper bounds (tightest over the networks: ${bTxt}).`;
  ui.renderMath(el);
}

function details1(ctx, d, ex) {
  const el = ctx.slot("details1"); if (!el) return;
  const c = d.config, cc = c.C, k = ex.check;
  el.innerHTML = `<p>Inputs: ${c.B} synthetic zero-mean inputs (so the second moment is the covariance) in three branches of four, correlation
    ${cc.within.join(", ")} within the branches and ${cc.between} between them, variances log-normal (σ = 0.3, rescaled to mean 1).
    Rule: the canonical rule of section 2 in mean field, $\\lambda = ${c.params.lam}$, Euler step ${c.params.dt}, no floor; ${ex.N} neurons from a random start
    (seed ${ex.seed}), run until the projected drift is below ${ui.fmt(c.target_drift, 1)} (this network: ${ui.fmtInt(ex.steps)} steps, drift ${ui.fmt(ex.residual, 2)}).
    Synapses with $\\lambda w > r$ are live, the rest dormant; neurons that ended with no live synapse path to an input (lost) are left out. Every group here is isolated
    (no live lateral synapse to another group), so each measures its own eigenpair (4).</p>
    <p>Independent equations: numerical rank of the matrix of measured combinations, each row scaled to unit length, counting singular values above
    ${ui.fmt(c.rank_rtol, 1)} of the largest (this network: ${k.n_eq} distinct equations, ${k.n_ineq} distinct bounds). Completion (6) solved with cvxpy (Clarabel), status “${k.status}”:
    largest equality residual ${ui.fmt(k.eq_resid_abs, 2)} (drift bound ${ui.fmt(ex.residual, 2)}), largest violation of a dormant bound ${ui.fmt(k.ineq_viol, 2)} (negative: every bound holds),
    smallest eigenvalue ${ui.fmt(k.min_eig, 2)}. ${pct(ex.null_frac)} of $C$ (Frobenius norm) is invisible to the live measurement directions.</p>
    <p>Two matrices, same weights: the panel computes $Ch$, the drift and the eigenvalues in your browser; the stability rates are the eigenvalues of the
    Jacobian of the rule for one neuron, by central differences.</p>
    <p>Data: <code>data/hebb/recovery/pilot.json</code>, made by <code>hebb/hebb1/recovery_pilot.py</code>.</p>`;
  ui.renderMath(el);
}

function details2(ctx, d) {
  const el = ctx.slot("details2"); if (!el) return;
  const c = d.config, s = d.summary, fr = d.frames, last = a => a[a.length - 1];
  const seedTxt = [...new Set(d.seeds_curve.map(r => r.theta))].map(t => {
    const r = d.seeds_curve.filter(x => x.theta === t); return `θ = ${t}: ${r.map(x => x.rank).join(" → ")}`;
  }).join("; ");
  const nTxt = d.neurons_all.map(r => `N = ${r.N}: rank ${r.rank}, error ${pct(r.rel_err)}`).join("; ");
  el.innerHTML = `<p>Thresholds $\\theta$ = ${c.thetas[0]} to ${last(c.thetas)} in steps of ${ui.fmt(c.thetas[1] - c.thetas[0], 2)} (${c.thetas.length} values), seeds ${c.seeds[0]} to ${last(c.seeds)},
    ${c.N} neurons, the same inputs and rule as the first figure, ${ui.fmtInt(s.networks)} trained networks in all (three drift targets), ${s.converged} below their target.
    For each number of thresholds, ${c.subsets} random sets of thresholds (all of them for the last point); the line is their mean, the band their range.
    “Share of $C$ invisible to the live measurements”: the norm of the part of $C$ orthogonal to every live measurement direction, over the norm of $C$
    (for exact equalities it would be the error of the equality-only solution; the plotted completion uses the finite-run slabs and bounds).</p>
    <p>Drift target: the plotted networks stop at ${ui.fmt(c.target_drift, 1)}; with ${Object.keys(s.rank_all_alt).map(k => `${ui.fmt(+k, 1)}: rank ${s.rank_all_alt[k]}, error ${pct(s.rel_err_all_alt[k])}`).join("; ")}
    (all thresholds and seeds; plotted: ${s.rank_all}, ${pct(s.rel_err_all)}). Over all ${ui.fmtInt(s.networks)} networks, every one of the ${ui.fmtInt(s.groups)} groups was a group of copies
    (largest spread within a group ${ui.fmt(s.max_group_spread_l1, 1)} in $L^1$) and isolated (${ui.fmtInt(s.groups_isolated)} of ${ui.fmtInt(s.groups)}), with $h = w/a$ to ${ui.fmt(s.max_h_vs_w_over_a, 1)};
    its $(c, h_S)$ matched the top eigenpair of $A_{SS}$ to ${ui.fmt(s.max_h_l1_err, 1)} in $h$ and ${ui.fmt(s.max_c_rel_err, 1)} relative in $c$.
    At the plotted target, ${ui.fmtInt(s.lost_neurons)} neurons in ${s.networks_with_lost} of ${s.networks_main} networks ended with no live synapse path to an input;
    all ${ui.fmtInt(s.lost_quiet_start)} had every input moment at or below $\\theta$ at the start, the case section 2 shows to be lost for good
    (and ${s.quiet_start_not_lost} such neurons ended otherwise).</p>
    <p>Other ways to get more equations. More seeds at one threshold (rank as seeds are added, 1 → 2 → 5 → 10): ${seedTxt}. More neurons (all thresholds,
    3 seeds each): ${nTxt}. Weights before convergence are not fixed points and are not used.</p>
    <p>How much rests on exact fixed points: relaxing every equality of the full pool to $|\\text{residual}| \\le \\tau$ gives completion errors
    ${d.precision.filter(x => x.pool === "all").map(x => `${x.tau == null ? "τ = r (as plotted)" : `τ = ${ui.fmt(x.tau, 1)}`}: ${pct(x.rel_err)}`).join(", ")} with ${c.seeds.length} networks per threshold, and
    ${d.precision.filter(x => x.pool === "one").map(x => `${x.tau == null ? "τ = r" : `τ = ${ui.fmt(x.tau, 1)}`}: ${pct(x.rel_err)}`).join(", ")} with one.
    Singular values of the full pool (${c.seeds.length} per threshold) above 10⁻², 10⁻⁴, 10⁻⁶, 10⁻⁸ of the largest: ${Object.values(last(d.curves.all).n_sv).map(v => v[0]).join(", ")}.</p>
    <p>Other second moments (table): the same pipeline, thresholds and seeds; “a small random symmetric part” adds 0.05 times a symmetric matrix
    of standard normal entries (eigenvalues raised to at least 0.05); the random ones are <code>core.cov_wishart(12)</code> with seeds 1 and 2.</p>`;
  ui.renderMath(el);
}
