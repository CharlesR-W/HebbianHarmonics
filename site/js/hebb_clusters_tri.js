// Part I, section "clusters": the three-input figures, drawn in the triangle of mixtures (input space).
//   mountGrid   figure 2: 12 finished runs of the canonical rule (data/hebb/clusters/grid.json) over the candidate parts
//   mountLand   inside the stability derivation: R_θ over the triangle with the same runs' paths and end points
//   mountNorm   inside the normalisation derivation: 40 uncoupled neurons, subtractive θ against multiplicative
//               normalisation, computed here
import * as ui from "./ui.js";
import { hidpi } from "./charts.js";
import { P, cmap, boundaryColor, mixBary } from "./palette.js";
import { makeRng } from "./engine.js";
import { Rq, l1, sigma3 } from "./hebb_clusters_model.js";

const NS = "http://www.w3.org/2000/svg";
export const FONT = "Inter, system-ui, sans-serif";
export const BCOL = [0, 1, 2].map(b => boundaryColor(b, 3));
export const GL = ["g₁", "g₂", "g₃"];
export const fx = (x, d = 2) => ui.fmtFixed(x, d);
export const hstr = h => `(${Array.from(h).slice(0, 3).map(x => fx(x)).join(", ")})`;
export const setName = S => `{${S.map(b => GL[b]).join(", ")}}`;
const plural = (n, one, many) => `${n} ${n === 1 ? one : many}`;

export function svg(tag, attrs = {}, parent) {
  const e = document.createElementNS(NS, tag);
  for (const [k, v] of Object.entries(attrs)) if (v != null) e.setAttribute(k, v);
  if (parent) parent.appendChild(e);
  return e;
}
export function stext(parent, x, y, s, attrs = {}) {
  const t = svg("text", { x, y, "font-size": 11, fill: P.ink2, "font-family": FONT, ...attrs }, parent);
  t.textContent = s;
  return t;
}
// triangle of mixtures in a W × H box: g₁ top, g₂ bottom left, g₃ bottom right
export function triGeom(W, H, pad = 22, dy = 0) {
  const side = Math.min(W - 2 * pad, (H - 2 * pad) / (Math.sqrt(3) / 2));
  const hgt = side * Math.sqrt(3) / 2, cx = W / 2, top = (H - hgt) / 2 + dy;
  const V = [[cx, top], [cx - side / 2, top + hgt], [cx + side / 2, top + hgt]];
  const at = h => { const s = h[0] + h[1] + h[2] || 1; return [(h[0] * V[0][0] + h[1] * V[1][0] + h[2] * V[2][0]) / s, (h[0] * V[0][1] + h[1] * V[1][1] + h[2] * V[2][1]) / s]; };
  const bary = (x, y) => {
    const [[x0, y0], [x1, y1], [x2, y2]] = V, d = (y1 - y2) * (x0 - x2) + (x2 - x1) * (y0 - y2);
    const a = ((y1 - y2) * (x - x2) + (x2 - x1) * (y - y2)) / d, b = ((y2 - y0) * (x - x2) + (x0 - x2) * (y - y2)) / d;
    return [a, b, 1 - a - b];
  };
  return { W, H, V, at, bary, side };
}
export const RING_R = 10;
export function drawFrame(el, G, { sq = 9, font = 12, gap = RING_R + 3 } = {}) {
  svg("path", { d: `M${G.V[0]}L${G.V[1]}L${G.V[2]}Z`, fill: "none", stroke: P.mute2, "stroke-width": 1.1 }, el);
  const cen = [(G.V[0][0] + G.V[1][0] + G.V[2][0]) / 3, (G.V[0][1] + G.V[1][1] + G.V[2][1]) / 3];
  G.V.forEach(([x, y], b) => {
    const dx = x - cen[0], dy = y - cen[1], n = Math.hypot(dx, dy), off = sq / 2 + gap, qx = x + off * dx / n, qy = y + off * dy / n;
    svg("rect", { x: qx - sq / 2, y: qy - sq / 2, width: sq, height: sq, rx: 1.5, fill: BCOL[b], stroke: P.fg, "stroke-width": 1 }, el);
    if (b === 0) stext(el, qx + sq / 2 + 4, qy + font / 3, GL[b], { "font-size": font, fill: P.fg, "font-weight": 600 });
    else stext(el, qx, qy + sq / 2 + font, GL[b], { "text-anchor": "middle", "font-size": font, fill: P.fg, "font-weight": 600 });
  });
}
export const groupRadius = (n, N) => 2.8 + 5.6 * Math.sqrt(n / N);

// ======================================================================= figure 2: the grid of runs
const ROWTXT = {
  pair: ["g₁, g₂ correlated", "covariance 0.6; g₃ independent"],
  tilt: ["… and g₂ louder", "as above, g₂ variance 1.6"],
  tri: ["all three correlated", "0.6 (g₁g₂), 0.45 (g₂g₃), 0.3 (g₁g₃)"],
};
// counts over a set of runs
export function gridCounts(runs) {
  const s = { runs: runs.length, conv: 0, groups: 0, on: 0, same: 0, parts: 0, empty: 0, lost: 0, worst: 0, lostRuns: 0, cross: 0, lostKind: 0, below0: 0, diam: 0 };
  for (const r of runs) {
    s.conv += r.converged; s.groups += r.n_groups; s.on += r.n_on; s.parts += r.n_parts; s.empty += r.n_empty;
    s.lost += r.n_lost; s.lostRuns += r.n_lost > 0; s.cross += r.cross_live; s.lostKind += r.lost_below0; s.below0 += r.n_below0; s.diam = Math.max(s.diam, r.max_diam);
    s.same += r.groups.filter(g => g.same_inputs).length; s.worst = Math.max(s.worst, r.worst);
  }
  return s;
}

export function mountGrid(slot, ctx, data) {
  const runs = data.runs;
  const thetas = data.config.thetas, keys = Object.keys(data.config.grid);
  const grid = ui.h("div", { class: "cg-grid" });
  grid.append(ui.h("div", { class: "cg-corner" }));
  for (const th of thetas) grid.append(ui.h("div", { class: "cg-col", text: `θ = ${fx(th)}` }));
  for (const key of keys) {
    grid.append(ui.h("div", { class: "cg-row" }, ui.h("b", { text: ROWTXT[key][0] }), ROWTXT[key][1]));
    for (const th of thetas) {
      const r = runs.find(x => x.key === key && Math.abs(x.theta - th) < 1e-9);
      const s = svg("svg", { viewBox: "0 0 200 200", role: "img", "aria-label": `${ROWTXT[key][0]}, theta ${th}: ${r.n_groups} groups, ${r.n_parts} candidate parts, ${r.n_lost} lost neurons` });
      const G = triGeom(200, 176, 30);
      drawFrame(s, G, { sq: 8, font: 12 });
      stext(s, 4, 14, `θ = ${fx(th)}`, { class: "cg-cellth", "font-size": 13, fill: P.fg, "font-weight": 600 });
      // lost neurons at their mixture (defined: their weights decay together), drawn small and muted, under everything
      for (const h of r.lost_h) { const [x, y] = G.at(h); svg("circle", { cx: x, cy: y, r: 2.6, fill: P.surface, stroke: P.mute2, "stroke-width": 1.1 }, s); }
      r.parts.forEach((q, j) => {
        const [x, y] = G.at(q.h);
        const empty = r.empty.includes(j);
        svg("circle", { cx: x, cy: y, r: RING_R, fill: "none", stroke: P.fg, "stroke-width": 1.5, "stroke-dasharray": empty ? "3 2.4" : null }, s);
      });
      for (const g of r.groups) {
        const [x, y] = G.at(g.h);
        svg("circle", { cx: x, cy: y, r: groupRadius(g.n, data.config.N), fill: mixBary(g.h, BCOL), stroke: P.surface, "stroke-width": 1.2 }, s);
      }
      if (r.n_lost) {
        svg("circle", { cx: 12, cy: 190, r: 3.2, fill: P.surface, stroke: P.mute2, "stroke-width": 1.3 }, s);
        stext(s, 20, 194, `${r.n_lost} lost`, { "font-size": 11.5, fill: P.mute });
      }
      s.addEventListener("pointermove", e => ui.showTip(e.clientX, e.clientY, tip(r, key)));
      s.addEventListener("pointerleave", () => ui.hideTip());
      grid.append(s);
    }
  }
  function tip(r, key) {
    const rows = r.parts.map((q, j) => ({ name: `candidate part ${setName(q.S)} at ${hstr(q.h)}`, value: r.empty.includes(j) ? "empty" : "" }));
    for (const g of r.groups) rows.push({ name: `${g.n} neurons at ${hstr(g.h)}, keeping ${setName(g.S)}`, value: `${ui.fmt(g.dist, 2)} from its part`, color: mixBary(g.h, BCOL) });
    if (r.n_lost) rows.push({ name: `${r.n_lost} lost neurons (ended with no live synapse path to an input)`, value: "no group", color: P.mute2 });
    return ui.tipRows(`${ROWTXT[key][0]}, θ = ${fx(r.theta)}`, rows, `Distance: sum of absolute differences of the mixtures. Converged at t = ${fx(r.t, 1)} (largest weight drift ${ui.fmt(r.residual, 2)}).`);
  }
  const key = ui.legend({ items: [
    { label: "candidate part: certified for an isolated group (dashed: no group on it)", color: P.fg, shape: "ring" },
    { label: "a group of near-copies at the end of the run; area ∝ its size", color: mixBary([0.5, 0.5, 0], BCOL), shape: "dot" },
    { label: "a lost neuron, at its mixture (count bottom left)", color: P.mute2, shape: "ring" }] });
  key.el.classList.add("chart-legend");
  slot.replaceChildren(grid, key.el);
  return gridCounts(runs);
}

// ======================================================================= the landscape R_θ (inside the stability derivation)
function canvasPanel(parent, aspect, draw, onMove) {
  const cv = ui.h("canvas");
  parent.append(cv);
  let W = 0;
  const render = () => { W = Math.floor(parent.clientWidth); if (W <= 0) return; const H = Math.round(W * aspect); const g = hidpi(cv, W, H); g.clearRect(0, 0, W, H); draw(g, W, H); };
  new ResizeObserver(() => { const w = Math.floor(parent.clientWidth); if (w > 0 && w !== W) requestAnimationFrame(render); }).observe(parent);
  if (onMove) {
    cv.addEventListener("pointermove", e => { const r = cv.getBoundingClientRect(); onMove(e, e.clientX - r.left, e.clientY - r.top, W, Math.round(W * aspect)); });
    cv.addEventListener("pointerleave", () => ui.hideTip());
  }
  render();
  return { render, cv };
}
function cframe(g, G, { sq = 9, font = 12, gap = 13 } = {}) {
  g.strokeStyle = P.mute2; g.lineWidth = 1.1;
  g.beginPath(); g.moveTo(...G.V[0]); g.lineTo(...G.V[1]); g.lineTo(...G.V[2]); g.closePath(); g.stroke();
  const cen = [(G.V[0][0] + G.V[1][0] + G.V[2][0]) / 3, (G.V[0][1] + G.V[1][1] + G.V[2][1]) / 3];
  g.font = `600 ${font}px ${FONT}`;
  G.V.forEach(([x, y], b) => {
    const dx = x - cen[0], dy = y - cen[1], n = Math.hypot(dx, dy), off = sq / 2 + gap, qx = x + off * dx / n, qy = y + off * dy / n;
    g.fillStyle = BCOL[b]; g.fillRect(qx - sq / 2, qy - sq / 2, sq, sq);
    g.strokeStyle = P.fg; g.lineWidth = 1; g.strokeRect(qx - sq / 2, qy - sq / 2, sq, sq);
    g.fillStyle = P.fg;
    if (b === 0) { g.textAlign = "left"; g.textBaseline = "middle"; g.fillText(GL[b], qx + sq / 2 + 4, qy); }
    else { g.textAlign = "center"; g.textBaseline = "top"; g.fillText(GL[b], qx, qy + sq / 2 + 2); }
  });
}
function cring(g, G, h, r = 10, dash = false) { const [x, y] = G.at(h); g.beginPath(); g.arc(x, y, r, 0, 2 * Math.PI); g.lineWidth = 1.6; g.strokeStyle = P.fg; g.setLineDash(dash ? [3, 2.4] : []); g.stroke(); g.setLineDash([]); }
function cdot(g, x, y, r, fill, stroke = P.surface) { g.beginPath(); g.arc(x, y, r, 0, 2 * Math.PI); g.fillStyle = fill; g.fill(); g.lineWidth = 1.2; g.strokeStyle = stroke; g.stroke(); }
function cstar(g, cx, cy, r) {
  g.beginPath();
  for (let k = 0; k < 10; k++) { const a = -Math.PI / 2 + k * Math.PI / 5, rr = k % 2 ? r * 0.45 : r; g[k ? "lineTo" : "moveTo"](cx + rr * Math.cos(a), cy + rr * Math.sin(a)); }
  g.closePath(); g.fillStyle = P.surface; g.fill(); g.lineWidth = 1.6; g.strokeStyle = P.fg; g.stroke();
}

export const LAND_RANGE = 1.6;
// local maxima of R_θ on the grid {i/m} of the triangle (edges and corners included)
export function gridMaxima(C, th, m) {
  const val = (i, j) => Rq(C, 3, th, [i / m, j / m, (m - i - j) / m]);
  const nb = [[1, 0], [-1, 0], [0, 1], [0, -1], [1, -1], [-1, 1]], out = [];
  for (let i = 0; i <= m; i++) for (let j = 0; j <= m - i; j++) {
    const v = val(i, j);
    if (nb.every(([a, b]) => { const p = i + a, q = j + b; return p < 0 || q < 0 || p + q > m || val(p, q) <= v + 1e-12; })) out.push([i / m, j / m, (m - i - j) / m]);
  }
  return out;
}
export function mountLand(slot, ctx, data) {
  const [v, r] = data.config.grid.tri, C = sigma3(v, r), div = cmap("div");
  const runs = data.config.thetas.map(th => data.runs.find(x => x.key === "tri" && Math.abs(x.theta - th) < 1e-9));
  const row = ui.h("div", { class: "cl-row", style: { "--cols": 2 } });
  const foot = ui.h("div", { class: "cl-foot" });
  ui.colorbar({ parent: foot, map: "div", range: [-LAND_RANGE, LAND_RANGE], ticks: [-1.5, -1, -0.5, 0, 0.5, 1, 1.5], width: 260, label: "$R_\\theta(h)$; contour lines every 0.1" });
  ui.legend({ parent: foot, items: [
    { label: "candidate part", color: P.fg, shape: "ring" },
    { label: "path of a neuron, start (dot) to end", color: P.fg, shape: "line" },
    { label: "group at the end of the run", color: mixBary([0.45, 0.45, 0.1], BCOL), shape: "dot" }] });
  const read = ui.h("p", { class: "cl-read" });
  slot.replaceChildren(row, foot, read);
  const geom = (W, H) => triGeom(W, H - 34, 30, 18);
  for (const run of runs) {
    const box = ui.h("div"); row.append(box);
    const st = { img: null, imgW: 0 };
    canvasPanel(box, 1.0, (g, W, H) => {
      const G = geom(W, H);
      if (!st.img || st.imgW !== W) {
        const dpr = Math.min(window.devicePixelRatio || 1, 2.5), w = Math.round(W * dpr), hh = Math.round(H * dpr);
        const off = document.createElement("canvas"); off.width = w; off.height = hh;
        const oc = off.getContext("2d"), im = oc.createImageData(w, hh), val = new Float32Array(w * hh).fill(NaN);
        for (let py = 0; py < hh; py++) for (let px = 0; px < w; px++) {
          const b = G.bary(px / dpr, py / dpr);
          if (b[0] < -0.002 || b[1] < -0.002 || b[2] < -0.002) continue;
          val[py * w + px] = Rq(C, 3, run.theta, b.map(x => Math.max(x, 0)));
        }
        for (let py = 0; py < hh; py++) for (let px = 0; px < w; px++) {
          const x = val[py * w + px]; if (!Number.isFinite(x)) continue;
          let [rr, gg, bb] = div(0.5 + 0.5 * Math.max(-1, Math.min(1, x / LAND_RANGE)));
          const band = Math.floor(x / 0.1), vr = val[py * w + px + 1], vd = val[(py + 1) * w + px];
          if ((Number.isFinite(vr) && Math.floor(vr / 0.1) !== band) || (Number.isFinite(vd) && Math.floor(vd / 0.1) !== band)) { const k = band === -1 ? 0.45 : 0.75; rr *= k; gg *= k; bb *= k; }
          const q = 4 * (py * w + px); im.data[q] = rr; im.data[q + 1] = gg; im.data[q + 2] = bb; im.data[q + 3] = 255;
        }
        oc.putImageData(im, 0, 0); st.img = off; st.imgW = W;
      }
      g.drawImage(st.img, 0, 0, W, H);
      cframe(g, G);
      g.fillStyle = P.fg; g.font = `600 12.5px ${FONT}`; g.textAlign = "center"; g.textBaseline = "top";
      g.fillText(`θ = ${fx(run.theta)}`, W / 2, 0);
      const path = run.path, every = path.every, nP = path.H[0].length;
      g.lineWidth = 1;
      for (let k = 0; k < nP; k++) {
        g.strokeStyle = run.lost.includes(k * every) ? "rgba(22,22,26,0.18)" : "rgba(22,22,26,0.5)";   // lost neurons faint
        g.beginPath();
        path.H.forEach((Hf, f) => { const [x, y] = G.at(Hf[k]); g[f ? "lineTo" : "moveTo"](x, y); });
        g.stroke();
        const [x0, y0] = G.at(path.H[0][k]);
        g.beginPath(); g.arc(x0, y0, 1.8, 0, 2 * Math.PI); g.fillStyle = P.fg; g.fill();
      }
      for (const gr of run.groups) { const [x, y] = G.at(gr.h); cdot(g, x, y, groupRadius(gr.n, data.config.N), mixBary(gr.h, BCOL)); }
      run.parts.forEach((q, j) => cring(g, G, q.h, 10, run.empty.includes(j)));
    }, (e, x, y, W, H) => {
      const b = geom(W, H).bary(x, y);
      if (Math.min(...b) < -0.01) { ui.hideTip(); return; }
      const hh = b.map(v => Math.max(0, v)), s = hh[0] + hh[1] + hh[2];
      ui.showTip(e.clientX, e.clientY, ui.tipRows(`θ = ${fx(run.theta)}`, [{ name: "mixture h", value: hstr(hh.map(v => v / s)) }, { name: "R_θ(h)", value: fx(Rq(C, 3, run.theta, hh), 3) }]));
    });
  }
  // check, computed here: the grid maxima of R_θ are the candidate parts
  let dmax = 0, ok = true;
  const per = runs.map(run => {
    const mx = gridMaxima(C, run.theta, 160);
    if (mx.length !== run.parts.length || !run.parts.every(q => mx.some(m => l1(q.h, m) < 0.05))) ok = false;
    for (const q of run.parts) dmax = Math.max(dmax, Math.min(...mx.map(m => l1(q.h, m))));
    return `${mx.length} at θ = ${fx(run.theta)}`;
  });
  read.innerHTML = `Checked here: on a grid of ${ui.fmtInt(161 * 162 / 2)} mixtures (spacing 1/160), the peaks of $R_\\theta$ ${ok ? "match the candidate parts one to one" : "<b>do not</b> all match the candidate parts"} (${per.join(", ")}); the largest distance from a part to its grid peak is ${ui.fmt(dmax, 2)}, the grid spacing.`;
  ui.renderMath(read);
}

// ======================================================================= subtractive θ against multiplicative normalisation
// One neuron with input synapses only, so h = w / 1ᵀw. Subtractive (the canonical rule): ẇ_b = [(Ch)_b − θ]_+ − w_b,
// no floor. Multiplicative: ẇ_b = (Ch)_b − α w_b with α = 1ᵀCh / 1ᵀw, which holds the total weight fixed.
export function singleNeuron(C, w0, mode, theta, { steps = 4000, dt = 0.05, record = 20 } = {}) {
  const w = w0.slice(), path = [];
  let drive = 0;
  for (let t = 0; t <= steps; t++) {
    const s = w[0] + w[1] + w[2], h = w.map(x => x / s);
    if (t % record === 0 || t === steps) path.push(h);
    const Ch = [0, 1, 2].map(a => C[a * 3] * h[0] + C[a * 3 + 1] * h[1] + C[a * 3 + 2] * h[2]);
    drive = Math.max(...Ch) - theta;
    if (mode === "sub") for (let b = 0; b < 3; b++) w[b] = Math.max(0, w[b] + dt * (Math.max(0, Ch[b] - theta) - w[b]));
    else { const al = (Ch[0] + Ch[1] + Ch[2]) / s; for (let b = 0; b < 3; b++) w[b] = Math.max(0, w[b] + dt * (Ch[b] - al * w[b])); }
  }
  // lost: at the end no input drive is above θ, so every weight only decays (and the mixture stays put)
  return { path, dead: mode === "sub" && drive <= 0 };
}
export function mountNorm(slot, ctx, grid, checks) {
  const nm = checks.norm, theta = nm.theta, [v, r] = grid.config.grid.tri, C = sigma3(v, r), rng = makeRng(3);
  const starts = Array.from({ length: 40 }, () => [0, 1, 2].map(() => rng.exponential(0.2)));
  const runs = { sub: starts.map(w => singleNeuron(C, w, "sub", theta)), mult: starts.map(w => singleNeuron(C, w, "mult", theta)) };
  const top = nm.top_eigvec;
  const row = ui.h("div", { class: "cl-row", style: { "--cols": 2 } });
  const TITLES = { sub: `Subtractive: θ = ${fx(theta)} taken from every synapse's growth (this page's rule)`, mult: "Multiplicative: each neuron's synapses scaled to a fixed total" };
  for (const mode of ["sub", "mult"]) {
    const box = ui.h("div");
    box.append(ui.h("div", { class: "cl-title", text: TITLES[mode] }));
    row.append(box);
    canvasPanel(box, 0.86, (g, W, H) => {
      const G = triGeom(W, H - 14, 34);
      cframe(g, G, { sq: 11, font: 14 });
      g.lineWidth = 1; g.strokeStyle = "rgba(22,22,26,0.32)";
      for (const p of runs[mode]) { if (p.dead) continue; g.beginPath(); p.path.forEach((h, f) => { const [x, y] = G.at(h); g[f ? "lineTo" : "moveTo"](x, y); }); g.stroke(); }
      for (const p of runs[mode]) { const [x, y] = G.at(p.path[0]); g.beginPath(); g.arc(x, y, 2, 0, 2 * Math.PI); g.fillStyle = P.mute; g.fill(); }
      if (mode === "sub") for (const q of nm.parts) cring(g, G, q.h, 12);
      else { const [x, y] = G.at(top); cstar(g, x, y, 13); }
      for (const p of runs[mode]) {
        const h = p.path[p.path.length - 1], [x, y] = G.at(h);
        if (p.dead) { g.beginPath(); g.arc(x, y, 4.5, 0, 2 * Math.PI); g.lineWidth = 1.6; g.strokeStyle = P.mute2; g.stroke(); }
        else cdot(g, x, y, 4.5, mixBary(h, BCOL));
      }
    });
  }
  const foot = ui.h("div", { class: "cl-foot" });
  ui.legend({ parent: foot, items: [
    { label: "start", color: P.mute, shape: "dot" }, { label: "path", color: P.fg, shape: "line" },
    { label: "end (colour: the mixture)", color: mixBary([0.5, 0.5, 0], BCOL), shape: "dot" },
    { label: "candidate part (left)", color: P.fg, shape: "ring" }, { label: "☆ top eigenvector of C (right)", color: "transparent", shape: "dot" }] });
  const ends = mode => { const m = new Map(); for (const p of runs[mode]) { if (p.dead) continue; const k = hstr(p.path[p.path.length - 1]); m.set(k, (m.get(k) || 0) + 1); } return [...m]; };
  const nDead = runs.sub.filter(p => p.dead).length;
  const read = ui.h("p", { class: "cl-read" });
  read.innerHTML = `Left: ${ends("sub").map(([k, n]) => `${n} neurons end at ${k}`).join(", ")}${nDead ? `; ${plural(nDead, "neuron is", "neurons are")} lost, every input drive below θ (grey ring, at its mixture)` : ""}. ` +
    `Right: ${ends("mult").map(([k, n]) => `${n} end at ${k}`).join(", ")}; the top eigenvector of $C$, scaled to sum to 1, is ${hstr(top)}.`;
  ui.renderMath(read);
  slot.replaceChildren(row, foot, read);
}
