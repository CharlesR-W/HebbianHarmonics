// Part I, section "clusters" (Clusters are top eigenvectors of principal submatrices). Contract: DESIGN.md §2a.
//   hebb-clusters-sub     worked example of a principal submatrix (hebb_clusters_sub.js), computed here
//   hebb-clusters-grid    12 runs of the canonical rule over the predicted parts (hebb_clusters_tri.js, grid.json)
//   disclosures           phase map, correlation tree, more inputs, random starts (hebb_clusters_more.js)
//   derivations           the landscape R_θ and the normalisation comparison (hebb_clusters_tri.js)
// Data: data/hebb/clusters/*.json, written by hebb/hebb1/clusters_runs.py. Figures inside closed <details> are built
// when first opened (a deep link opens them first).
import * as ui from "./ui.js";
import { mountSub } from "./hebb_clusters_sub.js";
import { mountGrid, mountLand, mountNorm, fx } from "./hebb_clusters_tri.js";
import { mountPhase, mountTree, mountStarts, mountBig } from "./hebb_clusters_more.js";

const D = "data/hebb/clusters/";
const cache = {};
const load = name => (cache[name] ??= fetch(D + name + ".json").then(r => { if (!r.ok) throw new Error(`${name}.json: HTTP ${r.status}`); return r.json(); }));
const sci = x => { const e = Math.round(Math.log10(x)); return Math.abs(x - 10 ** e) < 1e-12 * 10 ** e ? `10<sup>${String(e).replace("-", "−")}</sup>` : ui.fmt(x, 2); };
const plural = (n, one, many) => `${n} ${n === 1 ? one : many}`;

export async function init(root, ctx) {
  const fail = (el, e) => { console.error("hebb clusters:", e); if (el) el.replaceChildren(ui.h("p", { class: "u-help", text: `Could not build this figure: ${e.message}` })); };
  const fill = (name, html) => { const el = ctx.slot(name); if (el) { el.innerHTML = html; ctx.renderMath(el); } };
  // build `fn` now, or when the closed <details> around `slot` is first opened
  const whenOpen = (slotName, fn) => {
    const el = ctx.slot(slotName); if (!el) return;
    const outer = [];
    for (let d = el.closest("details"); d; d = d.parentElement?.closest("details")) outer.push(d);
    let done = false;
    const go = () => { if (done || !outer.every(d => d.open)) return; done = true; Promise.resolve().then(() => fn(el)).catch(e => fail(el, e)); };
    outer.forEach(d => d.addEventListener("toggle", go));
    go();
  };

  try { mountSub(ctx.slot("sub"), ctx); } catch (e) { fail(ctx.slot("sub"), e); }

  const grid = await load("grid").catch(e => { fail(ctx.slot("grid"), e); return null; });
  let gridStats = null;
  if (grid) {
    try {
      const { c0, c1, same } = mountGrid(ctx.slot("grid"), ctx, grid);
      gridStats = c0;
      const lost = c0.unres ? `${c0.unresRuns === 1 ? "in one run" : `in ${c0.unresRuns} runs`}, ${c0.unres} neurons ${c0.allFloor === c0.unres ? "lost every synapse" : "kept no live path to an input"} (grey ring)` : "no neuron lost all its synapses";
      fill("grid-counts", `${c0.on === c0.groups ? `All ${c0.groups}` : `${c0.on} of the ${c0.groups}`} groups sit on a ring${c0.same === c0.groups ? " and keep exactly its inputs" : ""}; ${c0.empty} of the ${c0.parts} rings stay empty (dashed); ${lost}.`);
      fill("grid-floor", `All ${c0.conv === c0.runs ? c0.runs : `${c0.conv} of ${c0.runs}`} runs converged; the largest distance from a group to its part is ${ui.fmt(c0.worst, 2)}. With the floor at ${sci(grid.config.floors[1])} instead of ${sci(grid.config.floors[0])} the counts are ${same ? "the same" : `different (${c1.on} of ${c1.groups} groups on a part, ${c1.empty} of ${c1.parts} parts empty, ${c1.unres} neurons without synapses)`}.`);
    } catch (e) { fail(ctx.slot("grid"), e); }
  }

  whenOpen("phase", async el => {
    const d = await load("phase"), c = mountPhase(el, ctx, d);
    fill("phase-counts", `Filled dots: a group on every predicted part (${c.full} of ${c.runs} runs); hollow: groups only on predicted parts, but ${c.empty} of the ${c.parts} predicted parts are empty across the plane. ${c.allOn === c.runs ? `In all ${c.runs} runs` : `In ${c.allOn} of ${c.runs} runs`} every group sat on a predicted part.`);
    fill("phase-floor", `All ${c.conv === c.runs ? c.runs : `${c.conv} of ${c.runs}`} runs converged. In ${c.unresRuns} runs some neurons lost every synapse (${c.unres} neurons in all, counted, not drawn). At the second floor the counts are ${c.same ? "the same in every run" : "different in some runs (see the data)"}.`);
  });
  whenOpen("tree", async el => {
    mountTree(el, ctx);
    const t = (await load("checks")).tree;
    fill("tree-check", `Checked exhaustively on ${t.n_trees} random hierarchies of ${t.B_min} to ${t.B_max} inputs, at ${ui.fmtInt(t.n_checks)} thresholds in all: the statement ${t.n_fail === 0 ? "held every time" : `failed ${t.n_fail} times`}.`);
  });
  whenOpen("big", async el => {
    const d = await load("big"), c = mountBig(el, ctx, d);
    fill("big-counts", `In the ${c.nWith} runs where groups formed, every group sits on a predicted part (cosine at least ${ui.fmtFixed(c.minCosPart, 4)})${c.same ? " and keeps exactly its inputs" : ""}; the best any group does against an eigenspace of $C$ is cosine ${ui.fmtFixed(c.maxCosEig, 2)}.${c.dead.length ? ` At ${c.dead.join(" and ")} every input drive started below θ and no neuron kept a live synapse.` : ""}${c.withUnres ? ` In ${c.belowMatch === c.withUnres ? `all ${c.withUnres}` : `${c.belowMatch} of the ${c.withUnres}`} runs where neurons lost their synapses, their number equals the number of neurons whose input drives all started below θ.` : ""}`);
    fill("big-floor", `Every run converged: ${d.runs.every(r => r.converged) ? "yes" : "no"}. At the second floor (${sci(d.config.floors[1])}) the counts are ${c.floorsAgree ? "the same" : "different (see the data)"}.`);
  });
  whenOpen("starts", async el => {
    const d = await load("starts"), s = mountStarts(el, ctx, d);
    const ks = Object.keys(s);
    const LABEL = { ind: "with independent inputs", pair: "with the correlated pair" };
    fill("starts-counts", ks.every(k => s[k].sameGroups && s[k].allOn) ? `In each setting every run forms the same groups, all on predicted parts; the largest group holds ${ks.map(k => `${s[k].minLargest} to ${s[k].maxLargest} neurons ${LABEL[k] || k}`).join(", and ")}.${ks.filter(k => Math.max(...s[k].unres) > 0).map(k => ` ${LABEL[k] ? LABEL[k][0].toUpperCase() + LABEL[k].slice(1) : k}, ${Math.min(...s[k].unres)} to ${Math.max(...s[k].unres)} neurons per run lost every synapse (grey).`).join("")}` : "In some runs the groups differ; see the data.");
    fill("starts-floor", `${ks.every(k => s[k].conv) ? "All runs converged." : "Not every run converged."} The same groups at the second floor (${sci(d.config.floors[1])}): ${ks.every(k => s[k].sameGroups) ? "yes" : "no"}.`);
  });
  whenOpen("land", async el => { mountLand(el, ctx, grid || await load("grid")); });
  whenOpen("norm", async el => { mountNorm(el, ctx, grid || await load("grid"), await load("checks")); });

  // numbers quoted inside the stability derivation
  load("checks").then(c => {
    const m = c.midpoint, ends = m.end_groups, single = ends.length === 1;
    fill("mid", `But it is not stable: nudged (relative size ${sci(m.perturbation)}), a group of ${m.N} such copies ${single ? `leaves it, and all ${m.N} end on ${ends[0][0] > 0.5 ? "$g_1$" : "$g_2$"} alone` : `ends at ${ends.map(e => `(${e.map(x => fx(x)).join(", ")})`).join(" and ")}`}.`);
    const t = c.two_neuron, ev = t.eigenvalues_real, pos = ev.filter(x => x > 0);
    const outcomes = new Set(t.perturbation_runs.map(r => (Math.abs(r.H[0][0] - r.H[1][0]) < 0.01 ? "same" : "split")));
    fill("two", `It is a fixed point (largest drift ${ui.fmt(t.residual, 1)}) and it is unstable: the Jacobian of the rule there has eigenvalues ${ev.map(x => ui.fmtFixed(x, 2)).join(", ")}, ${plural(pos.length, "positive one", "positive ones")}. Nudged along an unstable direction, the pair ends ${outcomes.has("same") && outcomes.has("split") ? "with both neurons on one input or one neuron on each" : outcomes.has("same") ? "with both neurons on one input" : "with one neuron on each input"}.`);
  }).catch(e => console.error("hebb clusters: checks", e));
}
