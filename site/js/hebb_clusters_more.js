// Part I, section "clusters": the figures inside disclosures.
//   mountPhase   candidate parts over the plane of θ and the g₁–g₂ covariance, with 80 runs (data/hebb/clusters/phase.json)
//   mountTree    A = C − θ11ᵀ for 8 inputs with the candidate parts outlined, beside the correlation tree cut at θ (exact, here)
//   mountStarts  same settings, different random starts: same groups, different sizes (starts.json)
//   mountBig     12 to 16 inputs: each group's mixture against its part and against the eigenvectors of C (big.json)
import * as ui from "./ui.js";
import { hidpi, barMultiples } from "./charts.js";
import { P, colorOf, catColor, hexToRgb, rgbToCss } from "./palette.js";
import * as M from "./hebb_clusters_model.js";
import { svg, stext, fx, hstr, setName, FONT } from "./hebb_clusters_tri.js";

const tint = (hex, a) => rgbToCss(hexToRgb(hex).map(v => v * a + 255 * (1 - a)));
const SUBD = "₀₁₂₃₄₅₆₇₈₉";
const inputLabel = b => "g" + String(b + 1).split("").map(d => SUBD[d]).join("");

// ======================================================================= phase map
export function mountPhase(slot, ctx, data) {
  const runs = data.runs;
  const TH = [0.03, 0.85], RHO = [-0.5, 0.9], nx = 164, ny = 112;
  const sigmaAt = rho => M.sigma3([1, 1, 1], [rho, data.config.r13, data.config.r23]);
  // the set of candidate parts on a grid of cells
  const cls = new Int16Array(nx * ny), names = [], keys = new Map();
  for (let j = 0; j < ny; j++) {
    const rho = RHO[1] - (j + 0.5) / ny * (RHO[1] - RHO[0]), C = sigmaAt(rho);
    for (let i = 0; i < nx; i++) {
      const th = TH[0] + (i + 0.5) / nx * (TH[1] - TH[0]);
      const parts = M.stableParts(C, 3, th), key = parts.map(p => p.S.join("")).sort().join("|");
      if (!keys.has(key)) { keys.set(key, names.length); names.push({ key, parts: parts.map(p => p.S), n: 0 }); }
      const k = keys.get(key); cls[j * nx + i] = k; names[k].n++;
    }
  }
  const order = names.map((x, k) => k).sort((a, b) => names[b].n - names[a].n);
  const colorOfClass = new Map(order.map((k, r) => [k, tint(catColor((r + 3) % 8), 0.42)]));
  const nameOf = x => x.parts.length ? x.parts.map(S => setName(S)).join(" and ") : "no candidate";
  const box = ui.h("div", { class: "cp-map" });
  const cv = ui.h("canvas", { style: { display: "block", width: "100%" } });
  box.append(cv);
  const foot = ui.h("div", { class: "cl-foot" });
  ui.legend({ parent: foot, title: "Candidate parts:", items: order.filter(k => names[k].n > 30).map(k => ({ label: nameOf(names[k]), color: colorOfClass.get(k), shape: "square" })) });
  ui.legend({ parent: foot, items: [
    { label: "run: a group on every candidate", color: P.fg, shape: "dot" },
    { label: "run: groups on candidates, some candidates empty", color: P.fg, shape: "ring" }] });
  slot.replaceChildren(box, foot);
  const pad = { l: 52, r: 12, t: 10, b: 40 };
  let geo = null;
  function render() {
    const W = Math.floor(box.clientWidth); if (W <= 0) return;
    const H = Math.round(Math.min(420, Math.max(260, W * 0.62)));
    const g = hidpi(cv, W, H), pw = W - pad.l - pad.r, ph = H - pad.t - pad.b;
    const X = th => pad.l + (th - TH[0]) / (TH[1] - TH[0]) * pw, Y = rho => pad.t + (RHO[1] - rho) / (RHO[1] - RHO[0]) * ph;
    geo = { X, Y, W, H, pw, ph };
    g.clearRect(0, 0, W, H);
    const cw = pw / nx, ch = ph / ny;
    for (let j = 0; j < ny; j++) for (let i = 0; i < nx; i++) { g.fillStyle = colorOfClass.get(cls[j * nx + i]); g.fillRect(pad.l + i * cw, pad.t + j * ch, cw + 0.6, ch + 0.6); }
    g.strokeStyle = P.mute2; g.lineWidth = 1; g.strokeRect(pad.l, pad.t, pw, ph);
    g.fillStyle = P.ink2; g.font = `11.5px ${FONT}`; g.textAlign = "center"; g.textBaseline = "top";
    for (let t = 0.1; t <= 0.81; t += 0.1) g.fillText(fx(t, 1), X(t), pad.t + ph + 5);
    g.fillText("threshold θ", pad.l + pw / 2, pad.t + ph + 22);
    g.textAlign = "right"; g.textBaseline = "middle";
    for (const r of [-0.4, -0.2, 0, 0.2, 0.4, 0.6, 0.8]) g.fillText(fx(r, 1).replace("-", "−"), pad.l - 6, Y(r));
    g.save(); g.translate(12, pad.t + ph / 2); g.rotate(-Math.PI / 2); g.textAlign = "center"; g.fillText("covariance of g₁ and g₂", 0, 0); g.restore();
    for (const r of runs) {
      const x = X(r.theta), y = Y(r.rho), full = r.n_empty === 0;
      g.beginPath(); g.arc(x, y, 4.2, 0, 2 * Math.PI);
      if (full) { g.fillStyle = P.fg; g.fill(); } else { g.fillStyle = P.surface; g.fill(); g.lineWidth = 1.6; g.strokeStyle = P.fg; g.stroke(); }
      if (r.n_on < r.n_groups) { g.strokeStyle = P.accent; g.lineWidth = 2; g.beginPath(); g.moveTo(x - 5, y - 5); g.lineTo(x + 5, y + 5); g.moveTo(x + 5, y - 5); g.lineTo(x - 5, y + 5); g.stroke(); }
    }
  }
  new ResizeObserver(() => requestAnimationFrame(render)).observe(box);
  render();
  cv.addEventListener("pointermove", e => {
    if (!geo) return;
    const rc = cv.getBoundingClientRect(), x = e.clientX - rc.left, y = e.clientY - rc.top;
    let best = null, bd = 9;
    for (const r of runs) { const d = Math.hypot(geo.X(r.theta) - x, geo.Y(r.rho) - y); if (d < bd) { bd = d; best = r; } }
    if (!best) { ui.hideTip(); return; }
    const rows = best.parts.map((q, j) => ({ name: `candidate ${setName(q.S)} at ${hstr(q.h)}`, value: best.groups.some(g => g.part === j) ? "" : "empty" }));
    for (const g of best.groups) rows.push({ name: `${g.n} neurons at ${hstr(g.h)}`, value: g.part == null ? "off every candidate" : `${ui.fmt(g.dist, 2)} from its candidate` });
    if (best.n_lost) rows.push({ name: `${best.n_lost} lost neurons`, value: "no group" });
    ui.showTip(e.clientX, e.clientY, ui.tipRows(`θ = ${fx(best.theta)}, covariance ${fx(best.rho)}`, rows));
  });
  cv.addEventListener("pointerleave", () => ui.hideTip());
  const c = { runs: runs.length, conv: 0, allOn: 0, full: 0, empty: 0, parts: 0, lost: 0, lostRuns: 0, cross: 0, lostKind: 0, below0: 0, diam: 0 };
  for (const r of runs) { c.conv += r.converged; c.allOn += r.n_on === r.n_groups; c.full += r.n_empty === 0; c.empty += r.n_empty; c.parts += r.n_parts; c.lost += r.n_lost; c.lostRuns += r.n_lost > 0; c.cross += r.cross_live; c.lostKind += r.lost_below0; c.below0 += r.n_below0; c.diam = Math.max(c.diam, r.max_diam); }
  return c;
}

// ======================================================================= θ cuts the correlation tree
function rowRuns(S, pos) {
  const r = S.map(b => pos[b]).sort((a, b) => a - b), out = [];
  for (let i = 0; i < r.length;) { let j = i; while (j + 1 < r.length && r[j + 1] === r[j] + 1) j++; out.push([r[i], r[j]]); i = j + 1; }
  return out;
}
function supportName(S) {
  const s = [...S].sort((a, b) => a - b), parts = [];
  for (let i = 0; i < s.length;) {
    let j = i; while (j + 1 < s.length && s[j + 1] === s[j] + 1) j++;
    if (j - i >= 2) parts.push(`${inputLabel(s[i])}–${inputLabel(s[j])}`); else for (let k = i; k <= j; k++) parts.push(inputLabel(s[k]));
    i = j + 1;
  }
  return `{${parts.join(", ")}}`;
}
const FRAMES = [0.1, 0.3, 0.6, 0.85];      // between the merge levels 0.15 / 0.45 / 0.75 (at a level the strict test ties)
export function mountTree(slot, ctx) {
  const NOPART = P.ink2, ids = M.TREE_PRESETS.map(p => p.id), cache = {};
  const preset = id => {
    if (!cache[id]) { const { B, C } = M.treeSigma(id), { linkage, leafOrder } = M.averageLinkage(C, B), pos = new Array(B); leafOrder.forEach((b, r) => (pos[b] = r)); cache[id] = { id, B, C, linkage, leafOrder, pos }; }
    return cache[id];
  };
  const coloured = (parts, pos) => parts.map(p => ({ ...p, first: Math.min(...p.S.map(b => pos[b])) }))
    .sort((a, b) => a.first - b.first || a.S.length - b.S.length).map((p, k) => ({ ...p, k, color: catColor(k), key: M.keyOf(p.S) }));
  let pid = ctx.param("tp", "hier"); if (!ids.includes(pid)) pid = "hier";
  let theta = Math.min(0.99, Math.max(0, ctx.param("tt", 0.3)));
  const ctl = ui.h("div", { class: "ct-ctl" });
  const sl = ui.slider({ label: "threshold $\\theta$", min: 0, max: 0.99, step: 0.01, value: theta, fmt: x => fx(x), onInput: x => { theta = x; ctx.setParams({ tt: x }); draw(); } });
  const note = ui.h("div", { class: "u-help" });
  const setNote = id => { note.innerHTML = M.TREE_PRESETS.find(p => p.id === id)?.note || ""; ui.renderMath(note); };
  const seg = ui.segmented({ label: "inputs", options: M.TREE_PRESETS.map(p => ({ value: p.id, label: p.label })), value: pid, onChange: v => { pid = v; setNote(v); ctx.setParams({ tp: v }); draw(); } });
  seg.el.append(note); setNote(pid);
  ctl.append(sl.el, seg.el);
  const pA = ui.h("div"), pD = ui.h("div");
  pA.append(ui.h("div", { class: "cl-title", html: "$A = C - \\theta\\mathbf 1\\mathbf 1^\\top$: which pairs have $C_{ab} > \\theta$" }));
  pD.append(ui.h("div", { class: "cl-title", text: "The correlation tree, cut at θ" }));
  const svgA = svg("svg", { viewBox: "0 0 300 300", role: "img", "aria-label": "the matrix A" }, pA);
  const svgD = svg("svg", { viewBox: "0 0 300 300", role: "img", "aria-label": "dendrogram of the correlations" }, pD);
  const read = ui.h("p", { class: "cl-read" });
  const foot = ui.h("div", { class: "cl-foot" });
  ui.colorbar({ parent: foot, map: "div", range: [-1, 1], label: "$A_{bc} = C_{bc} - \\theta$", width: 220, ticks: [-1, -0.5, 0, 0.5, 1] });
  ui.legend({ parent: foot, items: [{ label: "candidate part (outline / branch, one colour each)", color: catColor(0), shape: "ring" },
    { label: "branch with no matching candidate", color: NOPART, shape: "dash" }, { label: "θ", color: P.accent, shape: "dash" }] });
  const strip = ui.h("div", { class: "ct-strip" });
  const frames = FRAMES.map(t => {
    const b = ui.h("button", { type: "button", class: "ct-frame", title: `show θ = ${fx(t)}` });
    const head = ui.h("div", { class: "ct-frame-head" }), sv = svg("svg", { viewBox: "0 0 300 300", role: "img", "aria-label": `A at theta ${t}` });
    b.append(head, sv); b.addEventListener("click", () => { theta = t; sl.set(t); ctx.setParams({ tt: t }); draw(); });
    strip.append(b);
    return { t, head, sv, b };
  });
  slot.replaceChildren(ctl, strip, ui.h("div", { class: "ct-panels" }, pA, pD), foot, read);
  ui.renderMath(slot);
  const L0 = 30, T0 = 30, SZ = 264;
  function matrix(el, pr, A, parts, labels = true) {
    el.replaceChildren();
    const B = pr.B, cs = SZ / B, g = svg("g", {}, el);
    for (let r = 0; r < B; r++) for (let c = 0; c < B; c++) {
      const i = pr.leafOrder[r], j = pr.leafOrder[c];
      svg("rect", { x: L0 + c * cs, y: T0 + r * cs, width: cs + 0.4, height: cs + 0.4, fill: colorOf("div", A[i * B + j], -1, 1), "data-i": i, "data-j": j }, g);
    }
    for (let k = 1; k < B; k++) {
      svg("line", { x1: L0 + k * cs, x2: L0 + k * cs, y1: T0, y2: T0 + SZ, stroke: P.surface, "stroke-width": 0.8, "pointer-events": "none" }, el);
      svg("line", { y1: T0 + k * cs, y2: T0 + k * cs, x1: L0, x2: L0 + SZ, stroke: P.surface, "stroke-width": 0.8, "pointer-events": "none" }, el);
    }
    for (let r = 0; r < B && labels; r++) {
      const lab = inputLabel(pr.leafOrder[r]);
      stext(el, L0 - 5, T0 + (r + 0.5) * cs + 4, lab, { "text-anchor": "end" });
      stext(el, L0 + (r + 0.5) * cs, T0 - 7, lab, { "text-anchor": "middle" });
    }
    for (const p of parts) {
      const runs = rowRuns(p.S, pr.pos);
      for (const [a0, a1] of runs) for (const [b0, b1] of runs)
        svg("rect", { x: L0 + b0 * cs + 1.5, y: T0 + a0 * cs + 1.5, width: (b1 - b0 + 1) * cs - 3, height: (a1 - a0 + 1) * cs - 3, fill: "none", stroke: p.color, "stroke-width": labels ? 3 : 9, rx: 2, "pointer-events": "none" }, el);
    }
  }
  let curA = null, curPr = null;
  svgA.addEventListener("mousemove", e => {
    const t = e.target; if (!curPr || !t.dataset || t.dataset.i == null) { ui.hideTip(); return; }
    const i = +t.dataset.i, j = +t.dataset.j, B = curPr.B;
    ui.showTip(e.clientX, e.clientY, ui.tipRows(`${inputLabel(i)}, ${inputLabel(j)}`, [{ name: "covariance C", value: ui.fmt(curPr.C[i * B + j]) }, { name: "A = C − θ", value: ui.fmt(curA[i * B + j]) }]));
  });
  svgA.addEventListener("mouseleave", () => ui.hideTip());
  function dendro(el, pr, parts) {
    el.replaceChildren();
    const B = pr.B, cs = SZ / B, lk = pr.linkage, yOf = v => T0 + 8 + (1 - v) * (SZ - 18);
    const xs = new Array(B + lk.length), ys = new Array(B + lk.length);
    for (let b = 0; b < B; b++) { xs[b] = L0 + (pr.pos[b] + 0.5) * cs; ys[b] = 1; }
    lk.forEach(([a, b, hgt], k) => { xs[B + k] = (xs[a] + xs[b]) / 2; ys[B + k] = hgt; });
    for (const v of [0, 0.25, 0.5, 0.75, 1]) {
      svg("line", { x1: L0 - 3, x2: L0 + SZ, y1: yOf(v), y2: yOf(v), stroke: P.line, "stroke-width": v === 0 ? 1 : 0.5 }, el);
      stext(el, L0 - 5, yOf(v) + 4, v === 0 ? "0" : String(v), { "text-anchor": "end", "font-size": 10, fill: P.mute });
    }
    stext(el, L0 + SZ, yOf(0) + 14, "height: mean correlation of the merged groups", { "text-anchor": "end", "font-size": 10, fill: P.mute });
    const partOf = new Map(parts.map(p => [p.key, p])), faint = P.mute2;
    const mem = id => (id < B ? [id] : [...mem(lk[id - B][0]), ...mem(lk[id - B][1])]);
    const seg = (x1, y1, x2, y2, col, w) => svg("line", { x1, y1, x2, y2, stroke: col, "stroke-width": w, "stroke-linecap": "round" }, el);
    function vert(x, yp, yn, col) {
      if (col && yn > theta) {
        const lo = Math.max(yp, theta);
        if (yp < theta) seg(x, yOf(yp), x, yOf(theta), faint, 1.3);
        const l = seg(x, yOf(lo), x, yOf(yn), col, 2.6); if (col === NOPART) l.setAttribute("stroke-dasharray", "4 3");
      } else seg(x, yOf(yp), x, yOf(yn), faint, 1.3);
    }
    function walk(id, yp, col) {
      const yn = ys[id];
      if (!col && yn > theta) { const S = mem(id).sort((a, b) => a - b), p = partOf.get(M.keyOf(S)); col = p ? p.color : NOPART; }
      vert(xs[id], yp, yn, col);
      if (id >= B) {
        const [a, b] = lk[id - B], on = col && yn > theta;
        const l = seg(xs[a], yOf(yn), xs[b], yOf(yn), on ? col : faint, on ? 2.6 : 1.3); if (on && col === NOPART) l.setAttribute("stroke-dasharray", "4 3");
        walk(a, yn, col); walk(b, yn, col);
      }
    }
    walk(B + lk.length - 1, 0, null);
    for (let b = 0; b < B; b++) stext(el, xs[b], T0 - 7, inputLabel(b), { "text-anchor": "middle" });
    svg("line", { x1: L0 - 3, x2: L0 + SZ, y1: yOf(theta), y2: yOf(theta), stroke: P.accent, "stroke-width": 1.6, "stroke-dasharray": "5 3" }, el);
    stext(el, L0 + SZ, yOf(theta) - 5, `θ = ${fx(theta)}`, { "text-anchor": "end", fill: P.accent, "font-weight": 600 });
  }
  function draw() {
    const pr = preset(pid), B = pr.B;
    for (const f of frames) {
      const parts = coloured(M.stableParts(pr.C, B, f.t), pr.pos);
      matrix(f.sv, pr, pr.C.map(v => v - f.t), parts, false);
      f.head.textContent = `θ = ${fx(f.t)}: ${parts.length} candidate${parts.length === 1 ? "" : "s"}`;
      f.b.classList.toggle("on", Math.abs(f.t - theta) < 1e-9);
    }
    const A = pr.C.map(v => v - theta), parts = coloured(M.stableParts(pr.C, B, theta), pr.pos);
    curA = A; curPr = pr;
    matrix(svgA, pr, A, parts); dendro(svgD, pr, parts);
    const cut = M.cutClusters(pr.linkage, B, theta).filter(S => S.every(b => pr.C[b * B + b] > theta));
    const partKeys = new Set(parts.map(p => p.key)), cutKeys = new Set(cut.map(M.keyOf));
    const same = cut.length === parts.length && parts.every(p => cutKeys.has(p.key)), n = parts.length;
    const level = pid === "hier" && [0.15, 0.45, 0.75].some(l => Math.abs(l - theta) < 1e-9);
    read.innerHTML = `<b>θ = ${fx(theta)}</b>${level ? " (exactly a merge level: outside drives tie θ, so the strict test certifies nothing there)" : ""}: ${n} certified candidate${n === 1 ? "" : "s"}${n ? ` (${parts.map(p => `<span class="swatch round" style="--sw:${p.color}"></span>${supportName(p.S)}`).join(", ")})` : ""}; ` +
      (same ? `exactly the ${cut.length} branch${cut.length === 1 ? "" : "es"} above the cut.` : `the branches above the cut are ${cut.map(S => supportName(S) + (partKeys.has(M.keyOf(S)) ? "" : " (not certified)")).join(", ") || "none"}.`);
  }
  draw();
  ctx.onParams(p => {
    const np = p.get("tp") ?? "hier", nt = p.get("tt") ?? 0.3;      // a removed key restores its default
    if (ids.includes(np) && np !== pid) { pid = np; seg.set(np); setNote(np); }
    if (Number.isFinite(+nt)) { theta = Math.min(0.99, Math.max(0, +nt)); sl.set(theta); }
    draw();
  });
}

// ======================================================================= random starts: same groups, different sizes
const PART_COL = { "0": catColor(0), "1": catColor(1), "2": catColor(2), "01": catColor(3) };
export function mountStarts(slot, ctx, data) {
  const N = data.config.N;
  const HEAD = { ind: "three independent inputs", pair: "g₁, g₂ covariance 0.6, g₃ independent" };
  const out = [];
  const used = new Set();
  for (const key of Object.keys(data.config.settings)) {
    const runs = data.runs.filter(r => r.key === key).sort((a, b) => a.seed - b.seed);
    const th = data.config.settings[key].theta;
    out.push(ui.h("div", { class: "cr-head", html: `${HEAD[key]}, $\\theta = ${th}$, ${N} neurons` }));
    for (const r of runs) {
      const bar = ui.h("div", { class: "cr-bar" });
      const segs = [...r.groups].sort((a, b) => a.S.join("").localeCompare(b.S.join("")));
      for (const g of segs) {
        const k = g.S.join(""); used.add(k);
        bar.append(ui.h("span", { class: "cr-seg", style: { flex: `${g.n} 0 0`, background: PART_COL[k] || P.ink2 }, text: String(g.n), title: `${g.n} neurons on ${setName(g.S)}` }));
      }
      if (r.n_lost) bar.append(ui.h("span", { class: "cr-seg dead", style: { flex: `${r.n_lost} 0 0` }, title: `${r.n_lost} lost neurons` }));
      out.push(ui.h("div", { class: "cr-row" }, ui.h("span", { class: "cr-lab", text: `start ${r.seed}` }), bar));
    }
  }
  const lg = ui.legend({ items: [...used].sort().map(k => ({ label: `group on ${setName(k.split("").map(Number))}`, color: PART_COL[k], shape: "square" }))
    .concat([{ label: "lost neurons (in no group)", color: P.other, shape: "square" }]) });
  lg.el.classList.add("chart-legend");
  slot.replaceChildren(...out, lg.el);
  ui.renderMath(slot);
  // summary: within each setting, is the set of groups (by inputs kept) the same in every run, and on candidate parts?
  const summ = {};
  for (const key of Object.keys(data.config.settings)) {
    const runs = data.runs.filter(r => r.key === key);
    const sets = new Set(runs.map(r => r.groups.map(g => g.S.join("")).sort().join("|")));
    const sizes = runs.map(r => r.groups.map(g => g.n));
    summ[key] = { sameGroups: sets.size === 1, allOn: runs.every(r => r.n_on === r.n_groups), conv: runs.every(r => r.converged),
      minLargest: Math.min(...sizes.map(s => Math.max(...s))), maxLargest: Math.max(...sizes.map(s => Math.max(...s))),
      lost: runs.map(r => r.n_lost), cross: runs.reduce((a, r) => a + r.cross_live, 0), nRuns: runs.length,
      lostKind: runs.reduce((a, r) => a + r.lost_below0, 0), lostAll: runs.reduce((a, r) => a + r.n_lost, 0), diam: Math.max(...runs.map(r => r.max_diam)) };
  }
  return summ;
}

// ======================================================================= more inputs: groups are parts, not eigenvectors
const BIG_NAME = { blocks12: "12 inputs in 3 blocks", hier16: "16 inputs, hierarchy", ring16: "16 inputs on a ring" };
export function mountBig(slot, ctx, data) {
  const runs = data.runs;
  const tbl = ui.h("table", { class: "data" });
  tbl.append(ui.h("tr", {}, ...["inputs", "θ", "candidate parts", "groups (neurons)", "group vs its candidate: lowest cosine", "group vs eigenvectors of C: highest cosine", "lost neurons"].map(t => ui.h("th", { text: t }))));
  for (const r of runs) {
    const cp = r.groups.length ? Math.min(...r.groups.map(g => g.cos_part)) : null, ce = r.groups.length ? Math.max(...r.groups.map(g => g.cos_eig)) : null;
    tbl.append(ui.h("tr", {}, ui.h("td", { text: BIG_NAME[r.key] }), ui.h("td", { class: "num", text: fx(r.theta) }), ui.h("td", { class: "num", text: String(r.n_parts) }),
      ui.h("td", { class: "num", text: r.groups.length ? `${r.n_groups} (${r.groups.map(g => g.n).join(", ")})` : "none" }),
      ui.h("td", { class: "num", text: cp == null ? "–" : ui.fmtFixed(cp, 4) }), ui.h("td", { class: "num", text: ce == null ? "–" : ui.fmtFixed(ce, 2) }),
      ui.h("td", { class: "num", text: `${r.n_lost} of ${data.config.N}` })));
  }
  const pick = runs.filter(r => r.groups.length > 1);
  let cur = pick.find(r => r.key === ctx.param("bk", "hier16") && Math.abs(r.theta - ctx.param("bt", 0.35)) < 1e-9) || pick[0];
  const sel = ui.select({ label: "run shown in the bars", options: pick.map(r => ({ value: `${r.key}@${r.theta}`, label: `${BIG_NAME[r.key]}, θ = ${fx(r.theta)}` })), value: `${cur.key}@${cur.theta}`,
    onChange: v => { cur = pick.find(r => `${r.key}@${r.theta}` === v); ctx.setParams({ bk: cur.key, bt: cur.theta }); draw(); } });
  const bars = ui.h("div"), eigs = ui.h("div");
  slot.replaceChildren(ui.h("div", { class: "table-scroll" }, tbl), sel.el, ui.h("div", { class: "cl-title", text: "Each group's mixture (bars) and its candidate part (dots)" }), bars,
    ui.h("div", { class: "cl-title", text: "The top four eigenvectors of C, for comparison (bars below zero are negative entries)" }), eigs);
  function draw() {
    const cv = data.covariances[cur.key], B = cv.C.length, labels = Array.from({ length: B }, (_, b) => inputLabel(b));
    barMultiples(bars, { labels, yrange: [0, Math.max(0.3, ...cur.groups.map(g => Math.max(...g.h))) * 1.05], valueName: "group mixture", overlayName: "candidate part", height: 84, panelWidth: 170, labelEvery: B > 12 ? 4 : 2,
      panels: cur.groups.map((g, k) => ({ title: `${g.n} neurons`, sub: `cos with candidate ${ui.fmtFixed(g.cos_part, 4)}; best eigenvector ${ui.fmtFixed(g.cos_eig, 2)}`, values: g.h, overlay: cur.parts[g.nearest].h, color: catColor(k) })) });
    // sign of each eigenvector: its sum positive (or, when the sum is zero, its first non-zero entry)
    const ev4 = cv.eigvecs.slice(0, 4).map(v => { const s = v.reduce((a, b) => a + b, 0), f = v.find(x => Math.abs(x) > 1e-6) || 1; return (Math.abs(s) > 1e-6 ? s : f) < 0 ? v.map(x => -x) : v; });
    const m = Math.max(...ev4.flat().map(Math.abs));
    barMultiples(eigs, { labels, yrange: [-m * 1.05, m * 1.05], valueName: "entry", height: 84, panelWidth: 170, labelEvery: B > 12 ? 4 : 2, legend: false,
      panels: ev4.map((v, k) => ({ title: `eigenvector ${k + 1}`, sub: `eigenvalue ${ui.fmtFixed(cv.eigvals[k], 2)}`, values: v, color: P.ink2 })) });
  }
  draw();
  ctx.onParams(p => {                                 // a removed key restores its default
    const k = p.get("bk") ?? "hier16", t = +(p.get("bt") ?? 0.35);
    const nx = pick.find(r => r.key === k && Math.abs(r.theta - t) < 1e-9) || pick[0];
    if (nx !== cur) { cur = nx; sel.set(`${cur.key}@${cur.theta}`); draw(); }
  });
  const withG = runs.filter(r => r.groups.length);
  return {
    nRuns: runs.length, nWith: withG.length, allOn: runs.every(r => r.n_on === r.n_groups), same: runs.every(r => r.groups.every(g => g.same_inputs)),
    minCosPart: Math.min(...withG.flatMap(r => r.groups.map(g => g.cos_part))), maxCosEig: Math.max(...withG.flatMap(r => r.groups.map(g => g.cos_eig))),
    dead: runs.filter(r => r.n_lost === data.config.N).map(r => `${BIG_NAME[r.key]} at θ = ${fx(r.theta)} (largest input drive at the start ${ui.fmtFixed(r.start_max_drive, 2)})`),
    lostKind: runs.reduce((a, r) => a + r.lost_below0, 0), lostAll: runs.reduce((a, r) => a + r.n_lost, 0), diam: Math.max(...runs.map(r => r.max_diam)),
    cross: runs.reduce((a, r) => a + r.cross_live, 0), conv: runs.every(r => r.converged),
  };
}
