// Part I, section "spont" (Spontaneous activity). Contract: DESIGN.md §2a.
//   hebb-spont-corr     correlation matrices, inputs on vs at rest, for one stored network (show.json)
//   hebb-spont-m        correlation of two members at rest against m = 1/|h|^2, every group of the sweep (sweep.json)
//   hebb-spont-traces   (inside a disclosure) activity traces simulated here from the stored K, H and Sigma
// Data: data/hebb/spont/{show,sweep}.json, written by hebb/hebb1/spont_runs.py. Every number in the text is read from
// those files. URL key: spont.net (the network shown in the first and third figures).
import * as ui from "./ui.js";
import { heatmap } from "./charts.js";
import { P, catColor, colorOf } from "./palette.js";
import { xyPlot, traces, TRACE } from "./hebb_spont_plot.js";

const D = "data/hebb/spont/";
const load = name => fetch(D + name + ".json").then(r => { if (!r.ok) throw new Error(`${name}.json: HTTP ${r.status}`); return r.json(); });
const KINDS = ["blocks", "hierarchy", "power-law spectrum", "Wishart"];
const kindColor = k => catColor(Math.max(0, KINDS.indexOf(k)));
const sci = x => {
  if (!(x > 0)) return "0";
  const e = Math.floor(Math.log10(x)), m = x / 10 ** e, ms = m.toFixed(1);
  return `${ms === "1.0" ? "" : ms + "×"}10<sup>${String(e).replace("-", "−")}</sup>`;
};
const median = v => { const s = [...v].sort((p, q) => p - q), n = s.length; return n % 2 ? s[(n - 1) / 2] : (s[n / 2 - 1] + s[n / 2]) / 2; };
const mean = v => v.reduce((s, x) => s + x, 0) / v.length;
const words = n => ["no", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten"][n] ?? ui.fmtInt(n);
const corrOf = C => C.map((row, i) => row.map((v, j) => v / Math.sqrt(C[i][i] * C[j][j])));

// groups of a stored network: labels are sorted, largest group first (label 0)
function groupsOf(s) {
  const g = [], L = s.labels;
  for (let i = 0, start = 0; i <= L.length; i++) if (i === L.length || L[i] !== L[start]) { g.push({ start, end: i, rank: L[start] }); start = i; }
  g.forEach(x => { x.color = catColor(x.rank); });
  return g;
}

function spearman(x, y) {
  const rank = v => {
    const o = v.map((_, i) => i).sort((p, q) => v[p] - v[q]), r = new Array(v.length);
    for (let k = 0; k < o.length;) { let e = k; while (e + 1 < o.length && Math.abs(v[o[e + 1]] - v[o[k]]) <= 1e-9 * Math.abs(v[o[k]])) e++; for (let q = k; q <= e; q++) r[o[q]] = (k + e) / 2; k = e + 1; }
    return r;
  };
  const a = rank(x), b = rank(y), ma = mean(a), mb = mean(b);
  let sab = 0, saa = 0, sbb = 0; a.forEach((_, i) => { sab += (a[i] - ma) * (b[i] - mb); saa += (a[i] - ma) ** 2; sbb += (b[i] - mb) ** 2; });
  return saa && sbb ? sab / Math.sqrt(saa * sbb) : NaN;
}

export async function init(root, ctx) {
  const fail = (el, e) => { console.error("hebb spont:", e); if (el) el.replaceChildren(ui.h("p", { class: "u-help", text: `Could not build this figure: ${e.message}` })); };
  const fill = (name, html) => { const el = ctx.slot(name); if (el) { el.innerHTML = html; ctx.renderMath(el); } };
  const whenOpen = (slotName, fn) => {
    const el = ctx.slot(slotName); if (!el) return;
    const outer = [];
    for (let d = el.closest("details"); d; d = d.parentElement?.closest("details")) outer.push(d);
    let done = false;
    const go = () => { if (done || !outer.every(d => d.open)) return; done = true; Promise.resolve().then(() => fn(el)).catch(e => fail(el, e)); };
    outer.forEach(d => d.addEventListener("toggle", go));
    go();
  };

  const [show, sweep] = await Promise.all([load("show"), load("sweep")]).catch(e => { fail(ctx.slot("corr"), e); fail(ctx.slot("m"), e); return [null, null]; });
  if (!show) return;
  const shows = show.showcases, meta = sweep.meta, RES = meta.res;
  const DEFAULT_NET = "blocks";
  let cur = shows.find(s => s.id === ctx.param("net", DEFAULT_NET)) || shows[0];

  // one picker per figure that shows a network, kept in step
  const pickers = [], views = [];
  const picker = parent => {
    const s = ui.select({ label: "network", parent, value: cur.id, options: shows.map(s => ({ value: s.id, label: s.label })),
      onChange: id => setNet(id, true) });
    pickers.push(s); return s;
  };
  const setNet = (id, write) => {
    const s = shows.find(x => x.id === id); if (!s) return;
    cur = s; pickers.forEach(p => p.set(id)); views.forEach(v => v.show(s)); details1(s);
    if (write) ctx.setParams({ net: id });
  };

  try { views.push(corrFigure(ctx.slot("corr"), picker)); } catch (e) { fail(ctx.slot("corr"), e); }
  const lostNote = `A <em>lost</em> neuron ended the run with no path of live synapses ($\\lambda w$ above the final
    drift) to an input; its input weights are small but positive. Lost neurons are left out (counted), and every other synapse
    with $\\lambda w$ below the final drift is set to zero`;
  const details1 = s => {
    const S = s.summary, L = s.langevin;
    fill("details1", `<p>Network: ${s.label}, $\\theta = ${s.theta}$, ${S.N} neurons, ${s.B} inputs, seed ${s.seed}; trained
      by the rule of section 2 (complete potential wiring, $\\lambda = 1$, exact second moments of zero-mean synthetic inputs,
      Euler steps of 0.05) for ${ui.fmtInt(s.steps)} steps, until no weight drifted faster than ${sci(RES)} per unit time.
      ${lostNote} (here ${S.n_lost ? `${words(S.n_lost)} lost neurons` : "no neuron was lost"}); with every final weight
      kept instead, no correlation at rest changes by more than ${sci(Math.max(S.actual.corr_sp_R, S.actual.corr_sp_all ?? 0))}.
      Inputs on: correlations of $HCH^\\top$; at rest: of $K^{-1}$ (equation 2 below). A noise-driven simulation of the
      network at rest (${ui.fmtInt(L.reps * L.n_samples)} samples, Euler step ${L.dt}$\\tau$) reproduces $K^{-1}$ to
      ${ui.fmtPct(L.rel_err, 1)} (relative Frobenius error). Data: <code>data/hebb/spont/show.json</code>, script
      <code>hebb/hebb1/spont_runs.py</code>.</p>`);
  };

  // sweep: every group with two or more members
  const runs = sweep.runs, kept = runs.filter(r => r.n_resolved > 1);
  const g0 = runs.flatMap(r => r.groups.filter(g => g.n >= 2).map(g => ({ ...g, kind: r.kind, theta: r.theta, family: r.family })));
  const allG = runs.flatMap(r => r.groups);
  try { mFigure(ctx.slot("m"), g0); } catch (e) { fail(ctx.slot("m"), e); }

  const maxIdent = Math.max(...kept.map(r => r.identity_err));
  const gap = Math.max(...g0.map(g => Math.abs(g.r_sp - g.r_pred)));
  const lemmaLost = runs.reduce((s, r) => s + r.n_lost_start_below, 0);
  const nLost = runs.reduce((s, r) => s + r.n_lost, 0), nNeur = runs.reduce((s, r) => s + r.N, 0);
  const thLost = [...new Set(runs.filter(r => r.n_lost).map(r => r.theta))].sort((p, q) => p - q);
  const dead = runs.filter(r => r.n_resolved === 0).length;
  const actual = Math.max(...kept.map(r => Math.max(r.actual.corr_sp_R, r.actual.corr_sp_all ?? 0)));
  const evB = runs.filter(r => r.r_ev_between != null);
  const evLo = Math.min(...evB.map(r => r.r_ev_between)), evHi = Math.max(...evB.map(r => r.r_ev_between));
  const spB = Math.max(...evB.map(r => r.r_sp_between_absmax));
  fill("ident", `in the ${kept.length} trained networks of the second figure with two or more neurons left, the two
    sides agree off the diagonal to within ${sci(maxIdent)}; the runs stop once no weight drifts faster than ${sci(RES)}.`);

  // loudness: within each network with three or more groups, rank correlation of driven and at-rest member variance
  const many = runs.filter(r => r.groups.length >= 3);
  const within = many.map(r => spearman(r.groups.map(g => g.ev_var), r.groups.map(g => g.sp_var)));
  const ok = within.filter(Number.isFinite), neg = ok.filter(x => x < 0).length;
  const same = v => v.every(x => Math.abs(x - v[0]) <= 1e-6 * Math.abs(v[0]));
  const tied = many.filter(r => same(r.groups.map(g => g.ev_var)) && !same(r.groups.map(g => g.sp_var))).length;
  fill("details2", `<p>${g0.length} groups with at least two members, from ${runs.length} networks of ${runs[0].N} neurons
    on 12 inputs: nine input second moments (blocks, a three-level hierarchy, power-law spectra, Wishart matrices) at
    $\\theta \\in \\{${meta.thetas.join(", ")}\\}$, ${words(meta.seeds.length)} random starts each, trained as in the first
    figure. Groups are the connected components of live lateral synapses, so no live synapse leaves a group; in every
    run every group (all ${allG.length}, including ${allG.length - g0.length} of one neuron) was also a set of copies
    (mixtures within ${sci(Math.max(...allG.map(g => g.spread)))} of each other): an observation about these runs, which
    makes them isolated groups of copies and so the setting of (6). $m = 1/|h|^2$ ranges from
    ${ui.fmtFixed(Math.min(...g0.map(g => g.m)), 2)} to ${ui.fmtFixed(Math.max(...g0.map(g => g.m)), 2)}; the largest
    distance from a dot to the line is ${gap > 0 ? sci(gap) : "below 10<sup>−6</sup>, the precision stored"}.</p>
    <p>${lostNote}: ${ui.fmtInt(nLost)} of the ${ui.fmtInt(nNeur)} neurons, all at $\\theta \\ge ${thLost[0]}$ (in
    ${words(dead)} networks, every neuron). ${lemmaLost === nLost ? "Every one" : `${ui.fmtInt(lemmaLost)}`} of them had all
    its input moments at or below $\\theta$ at the start, so by <a href="#hebb/hebb-rule-lost">section 2's lemma</a>
    it is lost for good${lemmaLost === nLost ? "" : "; the others were observed only to end the run lost"}. Keeping every
    final weight instead changes no correlation at rest by more than ${sci(actual)}.</p>
    <p>Loudness (equation 7): across the groups of one network, the rank correlation between a neuron's driven and at-rest
    variance is negative in ${neg} of the ${ok.length} networks with at least three groups where it is defined (median
    ${ui.fmtFixed(median(ok), 2)}); in ${words(tied)} more, symmetric inputs give every group the same driven variance
    and the groups still differ at rest. Between groups, the mean correlation with the inputs on
    ranged from ${ui.fmtFixed(evLo, 2)} to ${ui.fmtFixed(evHi, 2)} over the networks; at rest it is
    ${spB === 0 ? "exactly zero" : `at most ${sci(spB)}`}. Data: <code>data/hebb/spont/sweep.json</code>.</p>`);

  whenOpen("traces", el => {
    views.push(traces(el, picker, groupsOf)); views[views.length - 1].show(cur);
    fill("details3", `<p>Same network as the first figure. Inputs on: $u = Hg$ with $g(t)$ an Ornstein–Uhlenbeck process of
      second moment $C$ and unit time constant. At rest: equation (1) with $g = 0$, $T = \\tau = 1$, simulated here by Euler
      steps of at most ${TRACE.dt}$\\tau$ (shorter where the network is stiff), after a burn-in of ${TRACE.burn * TRACE.dt} time
      constants. Each group is drawn in units of its own standard deviation in that panel, since $T$ only sets the overall
      scale; traces are offset by group, and only groups with two or more members are drawn (at most four). The value of
      $r$ is the exact correlation ($HCH^\\top$ or $K^{-1}$), not that of the sample drawn.</p>`);
  });

  setNet(cur.id, false);
  ctx.onParams(p => { const id = p.get("net") ?? DEFAULT_NET; if (id !== cur.id) setNet(id, false); });
}

// ---------------------------------------------------------------- figure 1: correlation matrices
function corrFigure(el, picker) {
  const head = ui.h("div", { class: "hs-controls" }); picker(head);
  const status = ui.h("div", { class: "hs-status" });
  const mk = title => { const slot = ui.h("div"), sum = ui.h("div", { class: "hs-cmean" });
    return { slot, sum, box: ui.h("div", { class: "hs-panel" }, ui.h("div", { class: "chart-title", text: title }), sum, slot) }; };
  const a = mk("inputs on"), b = mk("inputs silent, own noise in each neuron (at rest)");
  el.replaceChildren(head, status, ui.h("div", { class: "space-pair" }, a.box, b.box));
  let cur = null;
  const opts = { map: "div", range: [-1, 1], size: 380, zlabel: "correlation", xlabel: "neuron (sorted by group)", ylabel: "neuron" };
  const tip = which => (i, j, v) => {
    const gi = cur.who[i], gj = cur.who[j];
    return ui.tipRows(`neurons ${i + 1} and ${j + 1}`, [
      { name: "groups", value: gi === gj ? `both in group ${gi + 1}` : `${gi + 1} and ${gj + 1}` },
      { name: `correlation, ${which}`, value: ui.fmtFixed(v, 3) }]);
  };
  const ha = heatmap(a.slot, { ...opts, tooltip: tip("inputs on") }), hb = heatmap(b.slot, { ...opts, tooltip: tip("at rest") });
  const sw = v => `<span class="swatch" style="--sw: ${colorOf("div", v, -1, 1)}; outline: 1px solid var(--line)"></span>`;
  const nw = html => `<span class="hs-nw">${html}</span>`;
  const meanLine = (w, bt) => `mean correlation: ${nw(`within a group ${w == null ? "<b>n/a</b>" : `${sw(w)}<b>${ui.fmtFixed(w, 2)}</b>`}`)}`
    + ` · ${nw(`between groups ${bt == null ? "<b>n/a</b>" : `${sw(bt)}<b>${ui.fmtFixed(Math.abs(bt) < 5e-3 ? 0 : bt, 2)}</b>`}`)}`;
  return { show(s) {
    const n = s.labels.length, U = s.summary.n_lost;
    const gs = groupsOf(s), bands = gs.map(g => ({ start: g.start, end: g.end, color: g.color }));
    cur = { who: s.labels };
    const Re = corrOf(s.Cev), Rs = corrOf(s.Csp);
    const avg = (R, same) => { const v = []; for (let i = 0; i < n; i++) for (let j = 0; j < n; j++) if (i !== j && (s.labels[i] === s.labels[j]) === same) v.push(R[i][j]); return v.length ? mean(v) : null; };
    ha.update({ values: Re, rows: n, cols: n, groups: { rows: bands } });
    hb.update({ values: Rs, rows: n, cols: n, groups: { rows: bands } });
    a.sum.innerHTML = meanLine(avg(Re, true), avg(Re, false));
    b.sum.innerHTML = meanLine(avg(Rs, true), avg(Rs, false));
    const sizes = gs.map(g => g.end - g.start);
    status.innerHTML = `${n} neurons in ${words(gs.length)} group${gs.length === 1 ? "" : "s"} of ${sizes.join(", ")}`
      + (U ? `; the other ${words(U)} of the ${n + U} neurons are lost (they ended the run with no live path to an input) and are not drawn` : "")
      + ".";
  } };
}

// ---------------------------------------------------------------- figure 2: correlation at rest against m
function mFigure(el, gs) {
  const mmax = Math.ceil(Math.max(...gs.map(g => g.m)));
  const xs = Array.from({ length: 160 }, (_, i) => 1 + (mmax - 1) * i / 159);
  const kinds = KINDS.filter(k => gs.some(g => g.kind === k));
  xyPlot(el, { height: 300, xrange: [1, mmax], yrange: [0, 0.55], xticks: [1, 2, 4, 6, 8, 10, 12].filter(v => v <= mmax),
    yticks: [0, 0.1, 0.2, 0.3, 0.4, 0.5], yfmt: v => ui.fmtFixed(v, 1),
    xlabel: "effective number of inputs in the group's mixture (m = 1/|h|²)", xshort: "effective number of inputs (m)",
    ylabel: "correlation of two members at rest", yshort: "correlation at rest",
    refs: [{ y: 0.5, label: "one input: ½" }],
    points: gs.map(g => ({ x: g.m, y: g.r_sp, color: kindColor(g.kind), d: g })),
    curves: [{ x: xs, y: xs.map(m => 1 / (1 + m)), color: P.fg, width: 1.4 }],
    legend: [...kinds.map(k => ({ label: k, color: kindColor(k), shape: "dot" })), { label: "$1/(1+m)$", color: P.fg, shape: "line" }],
    tip: (g, hidden) => ui.tipRows(`${g.kind} inputs, θ = ${g.theta}, ${g.n} neurons`, [
      { name: "effective inputs m", value: ui.fmtFixed(g.m, 3) },
      { name: "correlation at rest", value: ui.fmtFixed(g.r_sp, 4) },
      { name: "1/(1 + m)", value: ui.fmtFixed(g.r_pred, 4) }], hidden ? `${hidden} more group${hidden > 1 ? "s" : ""} on the same spot` : null) });
}
