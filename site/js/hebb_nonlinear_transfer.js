// Section "nonlinear", figure 1: the on-site potential, the response it gives, and its average slope kappa*a.
// Closed form for the two-slope potential V(u) = k/2 (u - t)_-^2 (k_hi = 0) of a neuron with input conductance a,
// isolated, driven along its input direction x = h.g ~ N(0, 1): u = phi_a(a x) = x above t, (a x + k t)/(a + k) below.
import * as ui from "./ui.js";
import { lineChart } from "./charts.js";
import { P, catColor } from "./palette.js";

const DEF = { k: 3, t: 0, a: 0.6 };
const SQ2PI = Math.sqrt(2 * Math.PI);
const pdf = z => Math.exp(-0.5 * z * z) / SQ2PI;
// standard normal CDF (Abramowitz-Stegun 7.1.26 via erf; |error| < 1.5e-7)
function Phi(z) {
  const x = Math.abs(z) / Math.SQRT2, t = 1 / (1 + 0.3275911 * x);
  const y = 1 - (((((1.061405429 * t - 1.453152027) * t) + 1.421413741) * t - 0.284496736) * t + 0.254829592) * t * Math.exp(-x * x);
  return z >= 0 ? 0.5 * (1 + y) : 0.5 * (1 - y);
}

// Gaussian quantities of the response F = phi_a(a x), x ~ N(0, 1) (k_hi = 0): kappa*a = P(x > t) + P(x < t) a/(a+k)
export function responseStats({ k, t, a }) {
  const r = a / (a + k), Pa = 1 - Phi(t), Pb = Phi(t);
  // E[F] = E[x; x>t] + E[(r x + (1-r) t); x<t]
  const EF = pdf(t) + r * (-pdf(t)) + (1 - r) * t * Pb;
  return { kappaA: Pa + Pb * r, EF, active: Pa };
}

export function transferFigure(slot, ctx) {
  slot.replaceChildren();
  const p = { k: ctx.param("k", DEF.k), t: ctx.param("t", DEF.t), a: ctx.param("a", DEF.a) };
  const write = () => ctx.setParams(Object.fromEntries(Object.entries(p).map(([key, v]) => [key, v === DEF[key] ? null : v])));
  const sk = ui.slider({ label: "stiffness below threshold $k$", min: 0, max: 20, step: 0.1, value: p.k, fmt: x => ui.fmtFixed(x, 1),
    onInput: x => { p.k = x; draw(); write(); } });
  const stt = ui.slider({ label: "threshold $t$", min: -1.5, max: 1.5, step: 0.05, value: p.t, fmt: x => ui.fmtFixed(x, 2),
    onInput: x => { p.t = x; draw(); write(); } });
  const sa = ui.slider({ label: "input conductance $a = \\sum_b w_{ib}$", min: 0.05, max: 5, log: true, sig: 2, value: p.a,
    fmt: x => ui.fmt(x, 2), onInput: x => { p.a = x; draw(); write(); } });
  const controls = ui.h("div", { class: "nl-controls" }, sk.el, stt.el, sa.el);
  const boxA = ui.h("div"), boxB = ui.h("div");
  const head = t => { const e = ui.h("div", { class: "chart-title", html: t }); return e; };
  const grid = ui.h("div", { class: "nl-pair" },
    ui.h("div", {}, head("(a) On-site potential $V(u)$"), boxA),
    ui.h("div", {}, head("(b) Response $u$ to the input $x = h\\cdot g$"), boxB));
  const readout = ui.h("p", { class: "nl-readout" });
  slot.append(controls, grid, readout);
  ui.renderMath(slot);

  const us = Array.from({ length: 241 }, (_, i) => -3 + 6 * i / 240);
  const xs = us;
  const pa = lineChart(boxA, { height: 230, xlabel: "voltage u", ylabel: "V(u)", series: [], legend: false });
  const pb = lineChart(boxB, { height: 230, xlabel: "input along the neuron's direction, x = h·g (sd units)", xname: "x", ylabel: "voltage u", series: [], legend: true });
  function draw() {
    const { k, t, a } = p, r = a / (a + k);
    const V = us.map(u => (u < t ? 0.5 * k * (u - t) ** 2 : 0));
    const Vmax = Math.min(Math.max(1, ...V), 8);
    pa.update({ yrange: [0, Vmax * 1.05], xrange: [-3, 3], series: [{ name: "V(u)", x: us, y: V, color: catColor(1), width: 2.2 }],
      refs: [{ x: t, label: "t" }] });
    const F = xs.map(x => (x >= t ? x : r * x + (1 - r) * t));
    const dens = xs.map(x => -3 + 2.2 * pdf(x) / pdf(0));        // the input density, drawn along the bottom
    pb.update({ xrange: [-3, 3], yrange: [-3, 3],
      series: [
        { name: "how often x occurs", x: xs, y: dens, color: P.mute2, width: 1, band: [xs.map(() => -3), dens] },
        { name: "linear neuron", x: xs, y: xs, color: P.mute, dash: true, width: 1.4 },
        { name: "this neuron", x: xs, y: F, color: catColor(1), width: 2.4 },
      ], refs: [{ x: t, label: "t" }],
      tooltip: xv => ui.tipRows(`x = ${ui.fmtFixed(xv, 2)}`, [{ name: "this neuron", value: ui.fmtFixed(xv >= t ? xv : r * xv + (1 - r) * t, 3), color: catColor(1) },
        { name: "linear neuron", value: ui.fmtFixed(xv, 3), color: P.mute }]) });
    const s = responseStats(p);
    readout.innerHTML = `Average slope $\\kappa a = ${ui.fmtFixed(s.kappaA, 3)}$: for Gaussian inputs the neuron's moment $\\mathbb E[g_b u]$ with ` +
      `each input is that fraction of a linear neuron's, so its input synapses see the threshold $\\theta/(\\kappa a) = ${ui.fmtFixed(1 / s.kappaA, 2)}\\,\\theta$. ` +
      `It is above threshold ${ui.fmtPct(s.active)} of the time and its mean response is $\\mathbb E[F] = ${ui.fmtFixed(s.EF, 3)}$` +
      (k === 0 ? " (with $k = 0$ it is linear)." : ".");
    ui.renderMath(readout);
  }
  draw();
  ctx.onParams(q => {
    for (const key of ["k", "t", "a"]) p[key] = q.has(key) ? +q.get(key) : DEF[key];
    sk.set(p.k); stt.set(p.t); sa.set(p.a); draw();
  });
}
