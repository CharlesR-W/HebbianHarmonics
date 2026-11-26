// Part I, section "spont": two figure helpers (adapted from the older Spontaneous page, which this section must not
// import). xyPlot: dots over a curve, with ticks where asked and a tooltip for the nearest dot that counts the dots
// hidden under it. traces: activity of two members of each group with the inputs on and at rest, simulated here.
import * as ui from "./ui.js";
import { hidpi, svgEl, scale, niceTicks, logTicks } from "./charts.js";
import { P } from "./palette.js";

// o: {height, xrange, yrange, xticks?, yticks?, xfmt?, yfmt?, xlabel, ylabel, xshort?, yshort?, refs?: [{y, label}],
//     points: [{x, y, color, d}], r?, alpha?, curves: [{x: [], y: [], color, width?}], tip(d, hidden), legend}
export function xyPlot(el, o) {
  el.classList.add("chart");
  const host = ui.h("div"), lg = ui.legend({ items: o.legend || [] });
  lg.el.classList.add("chart-legend");
  el.replaceChildren(host, lg.el);
  const tx = (p, x, y, s, a = {}) => { const t = svgEl("text", { x, y, ...a }, p); t.textContent = s; return t; };
  const cid = "hebb-spont-clip-" + Math.random().toString(36).slice(2);
  let lastW = 0;
  function draw() {
    const W = Math.floor(el.clientWidth); if (!W || W === lastW) return; lastW = W;
    host.replaceChildren();
    const Hh = o.height, m = { l: 50, r: 12, t: 10, b: 40 }, R = o.r || 3.4;
    const X = scale("linear", o.xrange[0], o.xrange[1], m.l, W - m.r);
    const Y = scale("linear", o.yrange[0], o.yrange[1], Hh - m.b, m.t);
    const xt = o.xticks || niceTicks(o.xrange[0], o.xrange[1], Math.max(3, Math.round(W / 90)));
    const yt = o.yticks || niceTicks(o.yrange[0], o.yrange[1], Math.max(3, Math.round(Hh / 55)));
    const xf = o.xfmt || (v => ui.fmt(v)), yf = o.yfmt || (v => ui.fmt(v));
    const svg = svgEl("svg", { width: W, height: Hh, viewBox: `0 0 ${W} ${Hh}`, role: "img", "aria-label": o.ylabel }, host);
    const grid = svgEl("g", { class: "grid" }, svg), ax = svgEl("g", { class: "axis" }, svg);
    yt.forEach(v => { svgEl("line", { x1: m.l, x2: W - m.r, y1: Y(v), y2: Y(v) }, grid); tx(svg, m.l - 6, Y(v) + 3.5, yf(v), { "text-anchor": "end" }); });
    svgEl("line", { x1: m.l, x2: W - m.r, y1: Hh - m.b + .5, y2: Hh - m.b + .5 }, ax);
    xt.forEach(v => { svgEl("line", { x1: X(v), x2: X(v), y1: Hh - m.b, y2: Hh - m.b + 4 }, ax); tx(svg, X(v), Hh - m.b + 15, xf(v), { "text-anchor": "middle" }); });
    const fit = (t, short, room) => { if (short && t.getComputedTextLength() > room) t.textContent = short; };
    fit(tx(svg, (m.l + W - m.r) / 2, Hh - 4, o.xlabel, { "text-anchor": "middle", class: "ttl" }), o.xshort, W - m.l - 4);
    fit(tx(svg, 0, 0, o.ylabel, { "text-anchor": "middle", class: "ttl", transform: `translate(12,${(m.t + Hh - m.b) / 2}) rotate(-90)` }), o.yshort, Hh - m.b);
    const halo = { style: "paint-order: stroke; stroke: var(--surface); stroke-width: 3px; stroke-linejoin: round" };
    for (const r of o.refs || []) {
      svgEl("line", { x1: m.l, x2: W - m.r, y1: Y(r.y), y2: Y(r.y), stroke: P.mute2, "stroke-dasharray": "3 3" }, svg);
      tx(svg, W - m.r - 2, Y(r.y) - 5, r.label, { "text-anchor": "end", ...halo });
    }
    svgEl("rect", { x: m.l, y: m.t - R, width: W - m.l - m.r, height: Hh - m.t - m.b + 2 * R }, svgEl("clipPath", { id: cid }, svgEl("defs", {}, svg)));
    const plot = svgEl("g", { "clip-path": `url(#${cid})` }, svg);
    const pts = o.points.map(p => ({ ...p, px: X(p.x), py: Y(p.y) }));
    pts.forEach(p => svgEl("circle", { cx: p.px, cy: p.py, r: R, fill: p.color, "fill-opacity": o.alpha ?? .75, stroke: P.surface, "stroke-width": .75 }, plot));
    for (const c of o.curves || []) {
      let d = ""; c.x.forEach((xv, i) => { d += (d ? "L" : "M") + X(xv).toFixed(1) + "," + Y(c.y[i]).toFixed(1); });
      svgEl("path", { d, fill: "none", stroke: c.color, "stroke-width": c.width || 1.5, "stroke-linejoin": "round" }, plot);
    }
    const ring = svgEl("circle", { r: R + 3, fill: "none", stroke: P.fg, "stroke-width": 1.5, opacity: 0 }, svg);
    const hit = svgEl("rect", { x: m.l, y: m.t - R, width: W - m.l - m.r, height: Hh - m.t - m.b + 2 * R, fill: "transparent" }, svg);
    const off = () => { ring.setAttribute("opacity", 0); ui.hideTip(); };
    hit.addEventListener("pointermove", ev => {
      const bb = svg.getBoundingClientRect(), x = ev.clientX - bb.left, y = ev.clientY - bb.top;
      let best = null, bd = 22 * 22;
      for (const p of pts) { const dd = (p.px - x) ** 2 + (p.py - y) ** 2; if (dd < bd) { bd = dd; best = p; } }
      if (!best) return off();
      const hidden = pts.filter(p => p !== best && Math.abs(p.px - best.px) < 1.5 && Math.abs(p.py - best.py) < 1.5).length;
      ring.setAttribute("cx", best.px); ring.setAttribute("cy", best.py); ring.setAttribute("opacity", 1);
      ui.showTip(ev.clientX, ev.clientY, o.tip(best.d, hidden));
    });
    hit.addEventListener("pointerleave", off);
    lg.el.style.marginLeft = m.l + "px";
  }
  new ResizeObserver(draw).observe(el);
}

// ---------------------------------------------------------------- traces, driven and at rest
function mulberry(seed) {
  let a = seed >>> 0;
  return () => { a = (a + 0x6D2B79F5) >>> 0; let t = a; t = Math.imul(t ^ (t >>> 15), t | 1); t ^= t + Math.imul(t ^ (t >>> 7), t | 61); return ((t ^ (t >>> 14)) >>> 0) / 4294967296; };
}
function gauss(rnd) { let u = 0; while (u === 0) u = rnd(); return Math.sqrt(-2 * Math.log(u)) * Math.cos(2 * Math.PI * rnd()); }
function cholesky(A) {
  const n = A.length, L = A.map(() => new Float64Array(n));
  for (let i = 0; i < n; i++) for (let j = 0; j <= i; j++) {
    let s = A[i][j]; for (let k = 0; k < j; k++) s -= L[i][k] * L[j][k];
    L[i][j] = i === j ? Math.sqrt(Math.max(s, 1e-12)) : s / L[j][j];
  }
  return L;
}
export const TRACE = { steps: 2400, dt: 0.01, every: 6, burn: 400 };
// Driven: u = H g with g(t) an Ornstein-Uhlenbeck process of covariance Sigma and unit time constant. At rest:
// du = -K u dt + sqrt(2 dt) xi (T = tau = 1), Euler substeps with step * (bound on the largest eigenvalue of K) <= 0.04.
function simulate(show, seed) {
  const N = show.K.length, B = show.B, rnd = mulberry(seed), { steps, dt, every, burn } = TRACE;
  const n = steps / every, ev = Array.from({ length: N }, () => new Float32Array(n)), sp = Array.from({ length: N }, () => new Float32Array(n));
  const L = cholesky(show.Sigma), z = new Float64Array(B), g = new Float64Array(B), u = new Float64Array(N), du = new Float64Array(N);
  for (let b = 0; b < B; b++) z[b] = gauss(rnd);
  for (let i = 0; i < N; i++) u[i] = gauss(rnd) * Math.sqrt(show.Csp[i][i]);
  const s = Math.sqrt(2 * dt);
  const kmax = 2 * Math.max(...show.K.map((row, i) => row[i])), sub = Math.max(1, Math.ceil(dt * kmax / 0.04)), hs = dt / sub, ss = Math.sqrt(2 * hs);
  for (let t = 0; t < steps + burn; t++) {
    for (let b = 0; b < B; b++) z[b] += -z[b] * dt + s * gauss(rnd);
    for (let q = 0; q < sub; q++) {
      for (let i = 0; i < N; i++) { let k = 0; const Ki = show.K[i]; for (let j = 0; j < N; j++) k += Ki[j] * u[j]; du[i] = -k * hs + ss * gauss(rnd); }
      for (let i = 0; i < N; i++) u[i] += du[i];
    }
    const tt = t - burn;
    if (tt >= 0 && tt % every === 0) {
      for (let b = 0; b < B; b++) { let v = 0; for (let c = 0; c <= b; c++) v += L[b][c] * z[c]; g[b] = v; }
      const k = tt / every;
      for (let i = 0; i < N; i++) { let v = 0; const Hi = show.H[i]; for (let b = 0; b < B; b++) v += Hi[b] * g[b]; ev[i][k] = v; sp[i][k] = u[i]; }
    }
  }
  return { ev, sp, n };
}

// groups: [{start, end (exclusive), color, rank}] with at least two members, largest first
export function traces(el, picker, groupsOf) {
  const head = ui.h("div", { class: "hs-controls" });
  picker(head);
  let seed = 1, show = null;
  head.append(ui.h("button", { type: "button", class: "hs-btn", text: "new sample", onclick: () => { seed += 1; draw(); } }));
  const mk = title => { const cv = ui.h("canvas", { style: { display: "block", width: "100%" } }); return { cv, box: ui.h("div", { class: "hs-panel" }, ui.h("div", { class: "chart-title", text: title }), cv) }; };
  const a = mk("inputs on"), b = mk("inputs silent, own noise in each neuron (at rest)");
  const pair = ui.h("div", { class: "space-pair" }, a.box, b.box);
  const key = ui.legend({ items: [] });
  el.replaceChildren(head, pair, key.el);
  let sim = null, simKey = "", rows = [];
  const ROWH = 66, PER = 2, MAXG = 4;
  const rOf = (C, i, j) => C[i][j] / Math.sqrt(C[i][i] * C[j][j]);
  function draw() {
    if (!show) return;
    const k = `${show.id}:${seed}`; if (k !== simKey) { sim = simulate(show, seed); simKey = k; }
    rows = groupsOf(show).filter(g => g.end - g.start >= 2).slice(0, MAXG);
    key.set(rows.map(g => ({ label: `group ${g.rank + 1} (${g.end - g.start} neurons)`, color: g.color, shape: "line" })));
    for (const [pn, tr, C] of [[a, sim.ev, show.Cev], [b, sim.sp, show.Csp]]) {
      const W = Math.floor(pn.box.clientWidth); if (!W) continue;
      const Hh = rows.length * ROWH + 22, g = hidpi(pn.cv, W, Hh);
      g.clearRect(0, 0, W, Hh);
      const sq = ROWH - 14, rw = 56, x0 = 4, x1 = W - sq - rw - 14, sx0 = x1 + 10;
      const X = q => x0 + (x1 - x0) * q / (sim.n - 1), amp = ROWH / 6.5;
      g.font = "11.5px Inter, system-ui, sans-serif"; g.textBaseline = "middle";
      rows.forEach((gr, r) => {
        const y0 = r * ROWH + ROWH / 2 + 2, sd = Math.sqrt(C[gr.start][gr.start]);
        g.strokeStyle = P.line; g.lineWidth = 1; g.beginPath(); g.moveTo(x0, y0); g.lineTo(x1, y0); g.stroke();
        for (let q = PER - 1; q >= 0; q--) {
          const y = tr[gr.start + q];
          g.strokeStyle = gr.color; g.globalAlpha = q ? 0.5 : 0.95; g.lineWidth = 1.3; g.beginPath();
          for (let t = 0; t < sim.n; t++) { const yy = y0 - amp * y[t] / sd; if (t) g.lineTo(X(t), yy); else g.moveTo(X(t), yy); }
          g.stroke();
        }
        g.globalAlpha = 1;
        const sy0 = y0 - sq / 2, half = sq / 2, ext = 3.5;
        g.strokeStyle = P.line; g.strokeRect(sx0 + 0.5, sy0 + 0.5, sq, sq);
        g.fillStyle = gr.color; g.globalAlpha = 0.4;
        const u = tr[gr.start], v = tr[gr.start + 1];
        for (let t = 0; t < sim.n; t++) {
          const px = sx0 + half + half * Math.max(-1, Math.min(1, u[t] / sd / ext)), py = sy0 + half - half * Math.max(-1, Math.min(1, v[t] / sd / ext));
          g.fillRect(px - 1, py - 1, 2, 2);
        }
        g.globalAlpha = 1;
        g.fillStyle = P.fg; g.textAlign = "left";
        g.fillText(`r = ${ui.fmtFixed(rOf(C, gr.start, gr.start + 1), 2)}`, sx0 + sq + 8, y0);
      });
      g.fillStyle = P.mute; g.font = "11px Inter, system-ui, sans-serif"; g.textBaseline = "alphabetic";
      g.textAlign = "left"; g.fillText("time →", x0, Hh - 5);
      g.textAlign = "right"; g.fillText(`${ui.fmt(TRACE.steps * TRACE.dt, 2)} time constants`, x1, Hh - 5);
      g.textAlign = "left"; g.fillText("member 2 vs 1", sx0, Hh - 5);
    }
  }
  new ResizeObserver(draw).observe(pair);
  for (const [pn, which, name] of [[a, "Cev", "inputs on"], [b, "Csp", "at rest"]]) {
    pn.cv.addEventListener("pointermove", ev => {
      const gr = rows[Math.floor((ev.clientY - pn.cv.getBoundingClientRect().top - 2) / ROWH)];
      if (!gr || !show) return ui.hideTip();
      ui.showTip(ev.clientX, ev.clientY, ui.tipRows(`group ${gr.rank + 1}, ${gr.end - gr.start} neurons`,
        [{ name: `correlation of two members, ${name}`, value: ui.fmtFixed(rOf(show[which], gr.start, gr.start + 1), 3), color: gr.color }]));
    });
    pn.cv.addEventListener("pointerleave", () => ui.hideTip());
  }
  return { show(s) { show = s; draw(); } };
}
