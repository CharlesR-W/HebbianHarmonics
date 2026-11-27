// Part I, section "clusters" (Clusters are top eigenvectors of principal submatrices). Contract: DESIGN.md §2a.
//   hebb-clusters-sub     worked example of a principal submatrix (hebb_clusters_sub.js), computed here
//   hebb-clusters-grid    12 runs of the canonical rule over the candidate parts (hebb_clusters_tri.js, grid.json)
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
// how many lost neurons were of the kind covered by section 2's lemma (every input moment at or below θ at the start)
const lostNote = (kind, all) => all ? ` ${kind === all ? `All ${all}` : `${kind} of the ${all}`} lost neurons started with every input moment at or below θ, the case in which section 2's lemma shows they stay lost.` : "";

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
  if (grid) {
    try {
      const c = mountGrid(ctx.slot("grid"), ctx, grid);
      const lost = c.lost ? `${c.lost} neurons in ${plural(c.lostRuns, "run", "runs")} are lost (grey)` : "no neuron is lost";
      fill("grid-counts", `${c.on === c.groups ? `All ${c.groups}` : `${c.on} of the ${c.groups}`} groups sit on a ring${c.same === c.groups ? ", with live synapses to exactly its inputs" : ""}${c.cross === 0 ? ", and no live synapse joins two groups" : ""}; ${c.empty} of the ${c.parts} rings stay empty (dashed), and ${lost}.`);
      fill("grid-more", `All ${c.conv === c.runs ? c.runs : `${c.conv} of ${c.runs}`} runs converged. The largest spread within a group is ${ui.fmt(c.diam, 2)} and the largest distance from a group to its ring ${ui.fmt(c.worst, 2)}.${lostNote(c.lostKind, c.lost)}`);
    } catch (e) { fail(ctx.slot("grid"), e); }
  }

  whenOpen("phase", async el => {
    const d = await load("phase"), c = mountPhase(el, ctx, d);
    fill("phase-counts", `Filled dots: a group on every candidate (${c.full} of ${c.runs} runs); hollow: some candidate empty (${c.empty} of ${c.parts} candidates over the plane); in ${c.allOn === c.runs ? `all ${c.runs}` : `${c.allOn} of ${c.runs}`} runs every group sat on a candidate${c.cross === 0 ? ", with no live synapse between groups" : ""}.`);
    fill("phase-more", `All ${c.conv === c.runs ? c.runs : `${c.conv} of ${c.runs}`} runs converged; the largest spread within a group is ${ui.fmt(c.diam, 2)}. In ${c.lostRuns} runs some neurons were lost (${c.lost} in all; hover a dot).${lostNote(c.lostKind, c.lost)}`);
  });
  whenOpen("tree", async el => {
    mountTree(el, ctx);
    const t = (await load("checks")).tree;
    fill("tree-check", `Checked exhaustively on ${t.n_trees} random hierarchies of ${t.B_min} to ${t.B_max} inputs, at ${ui.fmtInt(t.n_checks)} thresholds away from every level: the statement ${t.n_fail === 0 ? "held every time" : `failed ${t.n_fail} times`}.`);
  });
  whenOpen("big", async el => {
    const d = await load("big"), c = mountBig(el, ctx, d);
    fill("big-counts", `In the ${c.nWith} runs where groups formed, every group sits on a candidate (cosine at least ${ui.fmtFixed(c.minCosPart, 4)})${c.same ? " with live synapses to exactly its inputs" : ""}; the best any group does against an eigenspace of $C$ is cosine ${ui.fmtFixed(c.maxCosEig, 2)}.`);
    fill("big-more", `${c.conv ? "Every run converged." : "Not every run converged."}${c.cross === 0 ? " No live synapse joins two groups." : ""} The largest spread within a group is ${ui.fmt(c.diam, 2)}.${c.dead.length ? ` At ${c.dead.join(" and ")} every input drive started below θ and every neuron is lost.` : ""}${lostNote(c.lostKind, c.lostAll)}`);
  });
  whenOpen("starts", async el => {
    const d = await load("starts"), s = mountStarts(el, ctx, d);
    const ks = Object.keys(s);
    const LABEL = { ind: "with independent inputs", pair: "with the correlated pair" };
    fill("starts-counts", ks.every(k => s[k].sameGroups && s[k].allOn) ? `In each setting every run forms the same groups, all on candidates; the largest holds ${ks.map(k => `${s[k].minLargest} to ${s[k].maxLargest} neurons ${LABEL[k] || k}`).join(", and ")}.` : "In some runs the groups differ; see the data.");
    fill("starts-more", `${ks.every(k => s[k].conv) ? "All runs converged." : "Not every run converged."}${ks.every(k => s[k].cross === 0) ? " No live synapse joins two groups." : ""} The largest spread within a group is ${ui.fmt(Math.max(...ks.map(k => s[k].diam)), 2)}.${ks.filter(k => Math.max(...s[k].lost) > 0).map(k => ` ${LABEL[k] ? LABEL[k][0].toUpperCase() + LABEL[k].slice(1) : k}, ${Math.min(...s[k].lost)} to ${Math.max(...s[k].lost)} neurons per run are lost.`).join("")}${lostNote(ks.reduce((a, k) => a + s[k].lostKind, 0), ks.reduce((a, k) => a + s[k].lostAll, 0))}`);
  });
  whenOpen("land", async el => { mountLand(el, ctx, grid || await load("grid")); });
  whenOpen("norm", async el => { mountNorm(el, ctx, grid || await load("grid"), await load("checks")); });

  // numbers quoted inside the stability derivation
  load("checks").then(c => {
    const m = c.midpoint, ends = m.end_groups, single = ends.length === 1;
    fill("mid", `In a simulation it does not stay there: nudged (relative size ${sci(m.perturbation)}), a group of ${m.N} such copies ${single ? `leaves it, and all ${m.N} end on ${ends[0][0] > 0.5 ? "$g_1$" : "$g_2$"} alone` : `ends at ${ends.map(e => `(${e.map(x => fx(x)).join(", ")})`).join(" and ")}`}.`);
    const t = c.two_neuron, ev = t.eigenvalues_real, pos = ev.filter(x => x > 0);
    const outcomes = new Set(t.perturbation_runs.filter(r => r.floor === 0).map(r => (Math.abs(r.H[0][0] - r.H[1][0]) < 0.01 ? "same" : "split")));
    fill("two", `It is a fixed point (largest drift ${ui.fmt(t.residual, 1)}) and it is linearly unstable: the Jacobian of the rule there has eigenvalues ${ev.map(x => ui.fmtFixed(x, 2)).join(", ")}, ${plural(pos.length, "positive one", "positive ones")}. Nudged along an unstable direction, the pair ends ${outcomes.has("same") && outcomes.has("split") ? "with both neurons on one input or one neuron on each" : outcomes.has("same") ? "with both neurons on one input" : "with one neuron on each input"}.`);
  }).catch(e => console.error("hebb clusters: checks", e));
}
