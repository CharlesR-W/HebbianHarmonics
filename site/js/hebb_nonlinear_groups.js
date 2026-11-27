// Section "nonlinear", figures 2 and 3: replay of the trained networks of hebb/hebb1/nonlinear_gate.py
// (data/hebb/nonlinear/runs.json for the pictures, gate.json for the numbers quoted in captions and details).
import * as ui from "./ui.js";
import { lineChart, barChart, svgEl } from "./charts.js";
import { P, boundaryColor, mixBary } from "./palette.js";

const SUB = "₁₂₃";
const gname = b => `g${SUB[b]}`;
const COV = { pair: "pair", tilt: "tilt", tri: "triangle" };
const COV_NOTE = {
  pair: "unit variances; $g_1, g_2$ correlated $0.6$, $g_3$ independent",
  tilt: "as pair, but $\\mathrm{Var}\\,g_2 = 1.6$",
  tri: "unit variances; correlations $0.6$ ($g_1 g_2$), $0.45$ ($g_2 g_3$), $0.3$ ($g_1 g_3$)",
};
export const SETTINGS = [["pair", 0.15], ["pair", 0.35], ["tilt", 0.15], ["tilt", 0.35], ["tilt", 0.55], ["tri", 0.15], ["tri", 0.35]];
const sid = (key, th) => `${key}-${th}`;
const POTS = [
  { value: "homog", label: "one threshold", title: "every neuron: t = 0, k = 3" },
  { value: "heterog", label: "spread thresholds", title: "t_i ~ N(0, 0.4²), k = 3" },
  { value: "hard", label: "stiff", title: "every neuron: t = 0, k = 20" },
];
const fx = (v, d = 3) => ui.fmtFixed(v, d);
const span = ([lo, hi], d = 3) => (fx(lo, d) === fx(hi, d) ? fx(lo, d) : `${fx(lo, d)}–${fx(hi, d)}`);
const mixLabel = h => {
  const on = h.map((v, b) => [v, b]).filter(([v]) => v > 1e-4);
  if (on.length === 1) return gname(on[0][1]);
  return "(" + on.map(([v, b]) => `${fx(v, 2)} ${gname(b)}`).join(" + ") + ")";
};

// barycentric coordinates -> SVG point in a triangle with g1 bottom left, g2 bottom right, g3 top
function triXY(h, W, H, pad) {
  const A = [pad, H - pad], B = [W - pad, H - pad], C = [W / 2, pad + (H - 2 * pad) * 0.02];
  return [h[0] * A[0] + h[1] * B[0] + h[2] * C[0], h[0] * A[1] + h[1] * B[1] + h[2] * C[1]];
}

export function groupsFigure(slot, detailsSlot, ctx, runsData, gate) {
  slot.replaceChildren();
  const bcols = [0, 1, 2].map(b => boundaryColor(b, 3));
  const runs = new Map(runsData.runs.map(r => [`${sid(r.key, r.theta)}|${r.pot}`, r]));
  let cur = { set: ctx.param("set", "pair-0.35"), pot: ctx.param("pot", "homog") };
  if (!SETTINGS.some(([k, t]) => sid(k, t) === cur.set)) cur.set = "pair-0.35";
  if (!POTS.some(p => p.value === cur.pot)) cur.pot = "homog";

  const setSel = ui.select({ label: "inputs and threshold", value: cur.set,
    options: SETTINGS.map(([k, t]) => ({ value: sid(k, t), label: `${COV[k]}, θ = ${t}` })),
    onChange: v => { cur.set = v; ctx.setParams({ set: v === "pair-0.35" ? null : v }); draw(); } });
  const potSeg = ui.segmented({ label: "potentials", options: POTS, value: cur.pot,
    onChange: v => { cur.pot = v; ctx.setParams({ pot: v === "homog" ? null : v }); draw(); } });
  const note = ui.h("p", { class: "u-help nl-cov-note" });
  const controls = ui.h("div", { class: "nl-controls" }, setSel.el, potSeg.el);
  const triBox = ui.h("div", { class: "nl-tri" }), curveBox = ui.h("div");
  const legendBox = ui.h("div", { class: "nl-legend" });
  const pair = ui.h("div", { class: "space-pair nl-pair" },
    ui.h("div", {}, ui.panelHead("Where each group takes its inputs from", "input"), triBox),
    ui.h("div", {}, ui.h("div", { class: "chart-title", text: "Responses along each group's input direction" }), curveBox));
  const readout = ui.h("div", { class: "nl-readout" });
  slot.append(controls, note, pair, legendBox, readout);
  const chart = lineChart(curveBox, { height: 260, xlabel: "input along the group's direction, h·g", xname: "h·g", ylabel: "voltage u", series: [], legend: false });

  function groupColor(g) { return mixBary(g.wdir, bcols); }

  function drawTriangle(run) {
    triBox.replaceChildren();
    const W = 340, H = 300, pad = 40;
    const svg = svgEl("svg", { viewBox: `0 0 ${W} ${H}`, class: "nl-tri-svg", role: "img", "aria-label": "triangle of input mixtures" }, triBox);
    const V = [[1, 0, 0], [0, 1, 0], [0, 0, 1]].map(h => triXY(h, W, H, pad));
    svgEl("path", { d: `M${V[0]}L${V[1]}L${V[2]}Z`, fill: "none", stroke: P.line, "stroke-width": 1.2 }, svg);
    const tip = (el, html) => { el.addEventListener("pointermove", ev => ui.showTip(ev.clientX, ev.clientY, html)); el.addEventListener("pointerleave", ui.hideTip); };
    // inputs: squares just outside their vertex (a group on one input sits exactly at the vertex)
    const cen = [(V[0][0] + V[1][0] + V[2][0]) / 3, (V[0][1] + V[1][1] + V[2][1]) / 3];
    V.forEach(([x, y], b) => {
      const dx = x - cen[0], dy = y - cen[1], n = Math.hypot(dx, dy), ox = x + 17 * dx / n, oy = y + 17 * dy / n;
      svgEl("rect", { x: ox - 5.5, y: oy - 5.5, width: 11, height: 11, fill: bcols[b], stroke: P.fg, "stroke-width": 1.1 }, svg);
      const t = svgEl("text", { x: ox + (b === 0 ? -9 : b === 1 ? 9 : 10), y: oy + 4, "text-anchor": b === 0 ? "end" : "start", class: "nl-vlabel" }, svg);
      t.textContent = gname(b);
    });
    // linear network's groups (diamonds)
    if (run.linear) for (const g of run.linear.groups) {
      const [x, y] = triXY(g.h, W, H, pad), r = 4 + 2.2 * Math.sqrt(g.n);
      const d = svgEl("path", { d: `M${x},${y - r}L${x + r},${y}L${x},${y + r}L${x - r},${y}Z`, fill: "none", stroke: P.fg, "stroke-width": 1.3, "stroke-dasharray": "3 2" }, svg);
      tip(d, ui.tipRows("Linear network", [{ name: "neurons", value: String(g.n) }, { name: "mixture h", value: mixLabel(g.h) }]));
    }
    // lost neurons (no live path to an input): muted crosses at their mean local embedding
    const un = run.lost || [];
    for (const i of un) {
      const [x, y] = triXY(run.neurons.hhat[i], W, H, pad);
      svgEl("path", { d: `M${x - 3},${y - 3}L${x + 3},${y + 3}M${x - 3},${y + 3}L${x + 3},${y - 3}`, stroke: P.mute2, "stroke-width": 1.2 }, svg);
    }
    // trained groups (filled dots)
    run.groups.forEach((g, k) => {
      const [x, y] = triXY(g.h, W, H, pad), r = 2.5 + 1.6 * Math.sqrt(g.n);
      const c = svgEl("circle", { cx: x, cy: y, r, fill: groupColor(g), stroke: P.surface, "stroke-width": 1.2, opacity: 0.95 }, svg);
      tip(c, ui.tipRows(`Group ${k + 1}: ${g.n} neuron${g.n > 1 ? "s" : ""}`, [
        { name: "mixture h", value: mixLabel(g.h) }, { name: "input conductance a", value: fx(g.a) },
        { name: "θ_eff = θ / average gain", value: fx(g.theta_eff) },
        { name: "response spread", value: ui.fmt(g.resp_diam, 2) }]));
    });
    // predictions: homogeneous potentials -> every valid top solution of (10); spread thresholds -> each group's own condition
    const rings = [];
    if (run.predicted) for (const p of run.predicted) if (p.top) rings.push({ h: p.h, label: `isolated-group equation: θ_eff = ${fx(p.theta_eff)}, a = ${fx(p.a)}` });
    if (!run.predicted) for (const g of run.groups) if (g.rescaled?.top_h) rings.push({ h: g.rescaled.top_h, label: `top eigenvector of (Σ − θ_eff 11ᵀ) on the group's support, θ_eff = θ / average gain = ${fx(g.theta_eff)}` });
    for (const q of rings) {
      const [x, y] = triXY(q.h, W, H, pad);
      const c = svgEl("circle", { cx: x, cy: y, r: 13, fill: "none", stroke: P.fg, "stroke-width": 1.4 }, svg);
      tip(c, ui.tipRows(run.predicted ? "Predicted" : "Consistency check, not a prediction", [{ name: "mixture h", value: mixLabel(q.h) }], q.label));
    }
    if (un.length) {
      const t = svgEl("text", { x: W - 4, y: 14, "text-anchor": "end", class: "nl-corner" }, svg);
      t.textContent = `× ${un.length} lost (no live path to an input)`;
    }
  }

  function drawCurves(run) {
    const series = [];
    let xmax = 0;
    run.curves.forEach((c, k) => {
      const col = groupColor(run.groups[k]);
      xmax = Math.max(xmax, Math.abs(c.x[0]), Math.abs(c.x[c.x.length - 1]));
      c.F.forEach((F, m) => series.push({ name: `group ${k + 1}, neuron ${c.members[m]}`, x: c.x, y: F, color: col, width: 1.8 }));
    });
    const lin = [-xmax, xmax];
    series.unshift({ name: "linear neuron, same mixture", x: lin, y: lin, color: P.mute, dash: true, width: 1.2 });
    const all = series.flatMap(s => s.y);
    chart.update({ series, xrange: [-xmax, xmax], yrange: [Math.min(...all) - 0.1, Math.max(...all) + 0.1],
      tooltip: xv => {
        const rows = run.curves.map((c, k) => {
          if (xv < c.x[0] || xv > c.x[c.x.length - 1]) return null;
          let bi = 0; c.x.forEach((x, i) => { if (Math.abs(x - xv) < Math.abs(c.x[bi] - xv)) bi = i; });
          const vals = c.F.map(F => F[bi]), lo = Math.min(...vals), hi = Math.max(...vals);
          return { name: `group ${k + 1} (${run.groups[k].n}) at h·g = ${fx(c.x[bi], 2)}`, value: hi - lo < 5e-4 ? fx(lo) : `${fx(lo)} to ${fx(hi)}`, color: groupColor(run.groups[k]) };
        }).filter(Boolean);
        return ui.tipRows(`h·g ≈ ${fx(xv, 2)}`, rows, "voltages of the plotted members; a linear neuron would sit at u = h·g");
      } });
  }

  function draw() {
    const run = runs.get(`${cur.set}|${cur.pot}`);
    const [key] = cur.set.split("-");
    note.innerHTML = `Inputs: ${COV_NOTE[key]}. ` + (cur.pot === "heterog" ? "Thresholds $t_i \\sim \\mathcal N(0, 0.4^2)$, $k = 3$." :
      cur.pot === "hard" ? "Every neuron $t = 0$, $k = 20$ (the linear network is not repeated here)." : "Every neuron $t = 0$, $k = 3$.");
    ui.renderMath(note);
    if (!run) { triBox.textContent = "no run"; return; }
    drawTriangle(run); drawCurves(run);
    const keyItem = (svg, label) => ui.h("span", { class: "nl-key", html: `<svg viewBox="0 0 16 16" width="16" height="16" aria-hidden="true">${svg}</svg>${label}` });
    legendBox.replaceChildren(
      keyItem(`<circle cx="8" cy="8" r="5.5" fill="${P.mute}"/>`, "trained rectifying neurons, one dot per group"),
      keyItem(`<circle cx="8" cy="8" r="6" fill="none" stroke="${P.fg}" stroke-width="1.4"/>`,
        run.predicted ? "valid top solutions of equation (10)" : "top eigenvector of each group's own block (a check, not a prediction)"),
      ...(run.linear ? [keyItem(`<path d="M8 1.5L14.5 8L8 14.5L1.5 8Z" fill="none" stroke="${P.fg}" stroke-width="1.3" stroke-dasharray="3 2"/>`, "linear network, same start and inputs")] : []),
      ...(run.lost.length ? [keyItem(`<path d="M4 4L12 12M4 12L12 4" stroke="${P.mute2}" stroke-width="1.4"/>`, "lost: no live path to an input")] : []));
    const gl = run.groups.map((g, k) => `<span class="swatch round" style="--sw:${groupColor(g)}"></span>${g.n} on ${mixLabel(g.h)}, $\\theta_{\\rm eff} = ${fx(g.theta_eff)}$` +
      (g.nearest_part ? ` (equation 10: ${fx(g.nearest_part.theta_eff_pred)})` : "")).join(" · ");
    const ll = run.linear ? run.linear.groups.map(g => `${g.n} on ${mixLabel(g.h)}`).join(", ") : null;
    readout.innerHTML = `<p>Rectifying, $\\theta = ${run.theta}$: ${gl || "no group"}` +
      (run.lost.length ? `; ${run.lost.length} lost (no live path to an input)` : "") + ".</p>" +
      (ll ? `<p>Linear network, same start and inputs: ${ll}${run.linear.lost ? `; ${run.linear.lost} lost` : ""}.</p>` : "");
    ui.renderMath(readout);
  }
  draw();
  ctx.onParams(q => {
    cur.set = q.get("set") || "pair-0.35"; cur.pot = q.get("pot") || "homog";
    setSel.set(cur.set); potSeg.set(cur.pot); draw();
  });
  if (detailsSlot) groupsDetails(detailsSlot, gate);
}

function groupsDetails(el, gate) {
  const H = gate.headline, c = gate.config;
  const e = x => ui.fmt(x, 2);
  const hom = H.homog, het = H.heterog, hard = H.hard, chk = H.checks;
  const cl = het.lost_runs.filter(u => u.clique).map(u => u.clique);
  const rng = (arr, f, d = 2) => `${fx(Math.min(...arr.map(f)), d)}–${fx(Math.max(...arr.map(f)), d)}`;
  const rows = gate.summary.filter(r => r.pot !== "hard").map(r => `<tr><td>${COV[r.key]}, θ = ${r.theta}</td><td>${r.pot === "homog" ? "one threshold" : "spread"}</td>` +
    `<td class="num">${r.groups.join(", ")}</td><td class="num">${r.lost.join(", ")}</td><td class="num">${r.linear_groups.join(", ")}</td><td class="num">${r.linear_lost.join(", ")}</td></tr>`).join("");
  el.innerHTML = `
  <p>Each run: $N = ${c.N}$ neurons, $B = 3$ inputs, complete potential wiring, the rule (<a href="#hebb/hebb-nonlinear-eq-rule">5</a>)
  with $\\lambda = ${c.params.lam}$ on a bank of ${ui.fmtInt(c.bank.S)} Gaussian stimuli (scrambled Sobol points, completed
  antithetically and whitened so that the bank's second moment is exactly $\\Sigma_g$), projected Euler with $dt = ${c.params.dt}$
  (weights kept non-negative, no minimum conductance) from a random start (seeds ${c.seeds.join(", ")}), stopped when the largest
  drift is below $${e(c.target_drift)}$. A synapse is live when $\\lambda w$ exceeds that drift and dormant otherwise; a neuron
  is lost when it ends with no path of live synapses to an input (the weights it started with are still positive). Equilibria are exact: semismooth Newton on the piecewise-linear
  node equations, each step solved without cancellation and accepted only when its activity pattern is self-consistent
  (largest node-equation residual at the end states ${e(Math.max(hom.node_residual, het.node_residual, hard.node_residual))}).
  Groups: single linkage on the normalised average local embedding $\\bar h_i/\\mathbf 1^\\top\\bar h_i$ of the neurons that are
  not lost; the dot is the group's mean of these. The linear network is trained from the same start on the same bank. The
  figure replays seed 1; its right panel shows up to eight members per group on the slice of stimuli
  $g = x\\,\\Sigma_g h/(h^\\top\\Sigma_g h)$, along which $h\\cdot g = x$.</p>
  <p><b>One threshold</b> ($t = 0$, $k_{lo} = 3$, $k_{hi} = 0$): ${hom.runs} runs (3 seeds × 7 settings), all converged,
  ${hom.groups} groups. Members are copies to numerical precision (largest root-mean-square difference between members'
  responses ${e(hom.max_resp_diam)}), and no live synapse joins two groups (${hom.between_group_live} in all runs), so every group
  is an isolated group of copies. Each satisfies (<a href="#hebb/hebb-nonlinear-eq-group">10</a>) to
  ${e(hom.max_identity_residual)} and lies within ${e(hom.max_nearest_part_l1)} (L1, both its mean input-weight direction and
  its plotted point) of a valid top solution, with conductance $a$ within ${e(hom.max_a_diff)} of it. Thresholds are raised by
  $\\theta_{\\rm eff}/\\theta = ${fx(hom.theta_eff_over_theta[0], 2)}$–$${fx(hom.theta_eff_over_theta[1], 2)}$
  (${fx(hard.theta_eff_over_theta[0], 2)}–${fx(hard.theta_eff_over_theta[1], 2)} with $k_{lo} = 20$, ${hard.runs} runs, seed 1,
  same checks to ${e(hard.max_nearest_part_l1)}). Counted per run, ${hom.predicted_occupied} of the ${hom.predicted_valid_top}
  valid top solutions get a group; of the ${hom.distinct_parts} distinct ones (setting and support), ${hom.distinct_parts_occupied}
  get a group in at least one seed. ${hom.lost} of ${hom.neurons} neurons end lost, in ${hom.runs_with_lost} runs, all at
  $\\theta = ${hom.lost_thetas.join("$ or $")}$. Every one of them ended with all its synapses dormant and its weights still
  decaying (its largest input moment at least ${fx(Math.min(...hom.lost_runs.map(u => u.theta - u.max_input_moment)), 2)}
  below $\\theta$).</p>
  <p><b>Spread thresholds</b> ($t_i \\sim \\mathcal N(0, ${c.potentials.heterog.t_sd}^2)$, $k_{lo} = 3$): ${het.runs} runs, all
  converged, ${het.groups} groups, again with no live synapse between groups. Members' normalised local embeddings nearly
  coincide (L1 spread at most ${fx(het.max_h_diam, 3)}), but their total gains differ by up to ${fx(het.max_gain_spread, 2)},
  their input-weight directions by up to ${fx(het.max_wdir_diam, 2)} (lateral synapses make up the difference) and their
  responses by up to ${fx(het.max_resp_diam, 2)} (root-mean-square responses ${fx(het.rms_range[0], 2)}–${fx(het.rms_range[1], 2)}).
  They are not copies, so (<a href="#hebb/hebb-nonlinear-eq-group">10</a>) does not apply; the rings here are built from each
  group's own trained support and average gain $\\mathbf 1^\\top\\bar h$ (in place of $\\kappa a$), as a consistency check rather
  than a prediction. For the ${het.multi_input_groups} groups on two or more inputs the dot lies within
  ${e(het.multi_max_dist_to_top)} (L1) of that ring (a group on a single input sits at the vertex by construction), and the ring
  is always the top eigenvector of its block.</p>
  <p>With spread thresholds ${het.lost} of ${het.neurons} neurons end lost, in ${het.runs_with_lost} runs at
  $\\theta = ${het.lost_thetas.join("$ or $")}$. ${het.lost_all_dormant} have every synapse dormant. The other ${het.lost_in_cliques}
  sit in ${cl.length} sets (of ${cl.map(u => u.n).join(", ")} neurons) wired to each other by live lateral synapses while every
  input synapse is dormant (input conductance at most ${e(Math.max(...cl.map(u => u.input_conductance_max)))} when the run
  stopped): the potentials hold them up. Below the highest threshold among its members a set is pulled up towards that
  threshold, which keeps the products of its wired members above $\\theta$ (at least ${rng(cl, u => u.min_live_product)};
  mean voltage ${rng(cl, u => u.mean_F)} against a highest threshold of ${rng(cl, u => u.t_max)}); only on the
  ${rng(cl, u => 100 * u.above_tmax_fraction, 0)}% of stimuli that lift every member above its threshold does a set follow the
  input mixture its decaying input synapses keep. At the end of the run every input moment was below $\\theta$ (at most
  ${fx(Math.max(...cl.map(u => u.max_input_moment)), 2)}). Such a set keeps a positive path to the inputs but no live one, so the derivation, which assumes a grounded network of live
  synapses, does not describe it.</p>
  <p><b>Linear network</b> on the same inputs: ${H.linear.runs} runs (one per setting and seed), all converged, ${H.linear.lost}
  lost neurons. <b>Checks:</b> at $dt = ${chk.half_dt}$ (${chk.dt_runs} runs, both potentials, seed 1), ${chk.dt_same} of
  ${chk.dt_runs} end with the same group memberships, supports and lost neurons. On an independent bank of
  ${ui.fmtInt(c.eval_bank.S)} iid Gaussian stimuli the fixed-point equation of every live synapse is off by at most
  ${fx(Math.max(hom.eval_max_live_err, het.eval_max_live_err), 3)}, an observed discrepancy that includes the finite-bank error
  of training, the sampling error of the independent bank and numerical tolerance. (With $t = 0$ the antithetic training bank
  makes (<a href="#hebb/hebb-nonlinear-eq-stein">9</a>) hold exactly on it for copies, so the independent bank is the real
  test.) Source: <code>hebb/hebb1/nonlinear_gate.py</code>, run on Modal by <code>nonlinear_modal.py</code>; data
  <code>data/hebb/nonlinear/</code>.</p>
  <div class="table-scroll"><table class="data"><thead><tr><th>inputs</th><th>thresholds</th><th>groups (3 seeds)</th><th>lost</th><th>linear: groups</th><th>linear: lost</th></tr></thead>
  <tbody>${rows}</tbody></table></div>`;
  ui.renderMath(el);
}

export function skewFigure(slot, detailsSlot, ctx, gate) {
  slot.replaceChildren();
  const S = gate.headline.skew;
  let th = ctx.param("skew", "0.35");
  if (!S[th]) th = "0.35";
  const seg = ui.segmented({ label: "threshold $\\theta$", options: Object.keys(S).map(k => ({ value: k, label: k })), value: th,
    onChange: v => { th = v; ctx.setParams({ skew: v === "0.35" ? null : v }); draw(); } });
  const box = ui.h("div"), out = ui.h("p", { class: "nl-readout" });
  slot.append(ui.h("div", { class: "nl-controls" }, seg.el), box, out);
  const labels = ["g₁ skewed up", "g₂ Gaussian", "g₃ skewed down", "lost"];
  const chart = barChart(box, { labels, height: 210, ylabel: "neurons (3 seeds)", series: [] });
  function draw() {
    const e = S[th];
    chart.update({ series: [
      { name: "linear", values: [...e.lin, e.lin_lost], color: P.mute },
      { name: "rectifying", values: [...e.rect, e.rect_lost], color: P.cat[1] },
    ], yrange: [0, 90] });
    const ex = e.pred.map((p, b) => `${gname(b)}: $p_${b + 1} = ${fx(p.p, 2)}$ ${p.exists ? `(a = ${fx(p.a)})` : "(none)"}`).join(", ");
    out.innerHTML = `At $\\theta = ${th}$ equation (<a href="#hebb/hebb-nonlinear-eq-skew">12</a>) allows rectifying copies on ${ex}.`;
    ui.renderMath(out);
  }
  draw();
  ctx.onParams(q => { th = q.get("skew") || "0.35"; if (!S[th]) th = "0.35"; seg.set(th); draw(); });
  if (detailsSlot) {
    const a = S["0.35"], b = S["0.55"], c = gate.config;
    detailsSlot.innerHTML = `<p>Inputs: $g_1 = X_1 - 1$, $g_2 \\sim \\mathcal N(0, 1)$, $g_3 = 1 - X_3$ with $X_b \\sim$ Exp(1), independent;
    training bank of ${ui.fmtInt(c.bank.S)} scrambled Sobol points through the quantile functions, exactly centred and scaled, so its
    second moment is the identity to sampling error. $N = ${c.N}$, one threshold ($t = 0$, $k_{lo} = 3$, $k_{hi} = 0$), $\\lambda = 1$,
    same random starts and stopping rule as the figure above; the linear network is trained on the same bank.
    ${a.converged + b.converged} of ${a.runs + b.runs} runs converged (rectifying and linear both). The trained single-input groups have $a$ = ${span(a.rect_a[0])} on $g_1$
    and ${span(a.rect_a[1])} on $g_2$ at $\\theta = 0.35$ (equation 12: ${fx(a.pred[0].a)} and ${fx(a.pred[1].a)}),
    ${span(b.rect_a[0])} on $g_1$ at $\\theta = 0.55$ (${fx(b.pred[0].a)}). Stein's identity fails for these skewed inputs:
    for the skewed groups $\\mathbb E[gF]$ differs from $C\\,\\mathbb E[\\nabla F]$ by up to ${fx(Math.max(a.stein_violation, b.stein_violation), 2)},
    against at most ${fx(gate.headline.heterog.max_stein_bank_err, 3)} in the Gaussian runs. Of the lost rectifying neurons
    (${a.rect_lost} at $\\theta = 0.35$, ${b.rect_lost} at $0.55$), ${(a.lost_all_dormant || 0) + (b.lost_all_dormant || 0)} have every
    synapse dormant, decaying.</p>`;
    ui.renderMath(detailsSlot);
  }
}
