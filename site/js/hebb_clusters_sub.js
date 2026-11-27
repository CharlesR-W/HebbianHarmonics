// Part I, section "clusters", figure 1: a worked example of a principal submatrix. A = C − θ11ᵀ for four inputs; the
// reader picks the set S of inputs a group keeps; the figure shows A_SS, its top eigenpair, and the three conditions
// of a candidate part (all-positive top eigenvector, positive eigenvalue, every input outside S below threshold).
import * as ui from "./ui.js";
import { P, colorOf, boundaryColor } from "./palette.js";
import { EX, submatrix, subsets } from "./hebb_clusters_model.js";

const SUB = "₀₁₂₃₄₅₆₇₈₉";
const gl = b => "g" + SUB[b + 1];
const gtex = b => `g_${b + 1}`;
const setName = S => `{${S.map(gl).join(", ")}}`;
const setTex = S => `\\{${S.map(gtex).join(", ")}\\}`;
const f2 = x => ui.fmtFixed(x, 2);
const f3 = x => ui.fmtFixed(x, 3);
const vec = v => `(${Array.from(v).map(f2).join(", ")})`;
const MARK = { yes: "✓", no: "✗", na: "–" };

// one-click examples from the default, each with what to notice
const TRY = [
  { id: "12", label: "{g₁, g₂}", note: "Passes: the top eigenvector of the $2\\times 2$ block is $(\\tfrac12, \\tfrac12)$, and $g_3, g_4$ are driven below $\\theta$." },
  { id: "123", label: "add g₃", note: "Rejected: $g_3$ covaries with $g_1$ by less than $\\theta$, a negative entry of $A_{SS}$, and the top eigenvector turns negative on $g_3$." },
  { id: "1", label: "drop g₂", note: "Rejected: $g_1$ alone would drive $g_2$ above threshold, $(Ah)_2 = 0.3 > 0$, so that synapse would grow back." },
  { id: "4", label: "{g₄}", note: "Rejected: $g_4$ is quiet (variance $0.3 < \\theta$), so its block, the single number $-0.1$, has a negative eigenvalue." },
  { id: "3", label: "{g₃}", note: "Passes: $g_3$ alone, with every other input below threshold." },
];
const parseS = s => [...new Set(String(s || "").split("").map(Number).filter(b => b >= 1 && b <= EX.B))].sort().map(b => b - 1);

export function mountSub(slot, ctx) {
  const { B, C, theta } = EX;
  let S = parseS(ctx.param("s", "12")); if (!S.length) S = [0, 1];
  const all = subsets(B).map(T => ({ T, q: submatrix(C, B, theta, T) }));
  const passing = all.filter(x => x.q.pass);

  const chips = ui.chips({ label: "Try", items: TRY, active: TRY.find(t => t.id === S.map(b => b + 1).join(""))?.id ?? null,
    onPick: t => { S = parseS(t.id); ctx.setParams({ s: t.id }); draw(); } });
  chips.el.classList.add("cs-try");

  // left: the full matrix with clickable input labels
  const left = ui.h("div", { class: "cs-panel" });
  const mHead = ui.h("div", { class: "cs-head", html: `$A = C - \\theta\\mathbf 1\\mathbf 1^\\top$, with $\\theta = ${theta}$` });
  const grid = ui.h("div", { class: "cs-mat", style: { "--n": B }, role: "table", "aria-label": "the matrix A" });
  const hint = ui.h("div", { class: "u-help", text: "Click an input to put it in S or take it out." });
  left.append(mHead, grid, hint);
  const toggles = [], cells = [];
  grid.append(ui.h("span", { class: "cs-corner" }));
  for (let b = 0; b < B; b++) toggles.push(btn(b, "col"));
  for (let a = 0; a < B; a++) {
    toggles.push(btn(a, "row"));
    for (let b = 0; b < B; b++) {
      const v = C[a * B + b] - theta;
      const c = ui.h("span", { class: "cs-cell", text: f2(v), style: { "--bgc": colorOf("div", v, -1, 1) } });
      c.addEventListener("pointermove", e => ui.showTip(e.clientX, e.clientY, ui.tipRows(`${gl(a)}, ${gl(b)}`,
        [{ name: "second moment C", value: f2(C[a * B + b]) }, { name: "A = C − θ", value: f2(v) }])));
      c.addEventListener("pointerleave", () => ui.hideTip());
      cells.push({ a, b, c }); grid.append(c);
    }
  }
  function btn(b, kind) {
    const el = ui.h("button", { type: "button", class: `cs-lab ${kind}`, title: `put ${gl(b)} in S or take it out` },
      ui.h("i", { class: "cs-sq", style: { "--sw": boundaryColor(b, B) } }), gl(b));
    el.addEventListener("click", () => {
      const T = S.includes(b) ? S.filter(x => x !== b) : [...S, b].sort();
      if (!T.length) return;
      S = T; const id = S.map(x => x + 1).join("");
      ctx.setParams({ s: id }); if (TRY.some(t => t.id === id)) chips.set(id); else chips.moved();
      draw();
    });
    grid.append(el);
    return { b, el };
  }

  // right: the submatrix, its top eigenpair, and the test input by input
  const right = ui.h("div", { class: "cs-panel" });
  const sHead = ui.h("div", { class: "cs-head" });
  const sub = ui.h("div", { class: "cs-mat small" });
  const eig = ui.h("div", { class: "cs-eig" });
  const table = ui.h("table", { class: "cs-test" });
  right.append(sHead, sub, eig, table);

  const checks = ui.h("ol", { class: "cs-checks" });
  const verdict = ui.h("p", { class: "cs-verdict" });
  const tally = ui.h("p", { class: "cs-tally" });
  slot.replaceChildren(chips.el, ui.h("div", { class: "cs-wrap" }, left, right), checks, verdict, tally);

  function draw() {
    const q = submatrix(C, B, theta, S), inS = b => S.includes(b);
    toggles.forEach(t => { t.el.classList.toggle("on", inS(t.b)); t.el.setAttribute("aria-pressed", String(inS(t.b))); });
    cells.forEach(({ a, b, c }) => c.classList.toggle("on", inS(a) && inS(b)));
    sHead.innerHTML = `The principal submatrix $A_{SS}$, $S = ${setTex(S)}$`;
    const r = S.length;
    sub.style.setProperty("--n", r);
    sub.replaceChildren(ui.h("span", { class: "cs-corner" }), ...S.map(b => ui.h("span", { class: "cs-lab col static", text: gl(b) })),
      ...S.flatMap((a, i) => [ui.h("span", { class: "cs-lab row static", text: gl(a) }),
        ...S.map((b, j) => ui.h("span", { class: "cs-cell on", text: f2(q.sub[i * r + j]), style: { "--bgc": colorOf("div", q.sub[i * r + j], -1, 1) } }))]));
    const tail = q.other ? ` $A_{SS}$ also has an all-positive eigenvector, $${vec(q.other.vec)}$, but for the smaller eigenvalue ${f2(q.other.value)}: see <a href="#hebb/hebb-clusters-deriv-stable">why the test uses the top one</a>.` : "";
    eig.innerHTML = q.positive
      ? `Top eigenvalue $c = ${f3(q.c)}$; top eigenvector $h_S = ${vec(q.hS.map(x => x / q.hS.reduce((s, y) => s + y, 0)))}$, scaled to sum to 1.${tail}`
      : `Top eigenvalue $c = ${f3(q.c)}$; top eigenvector $\\pm${vec(q.hS)}$, scaled to length 1: it takes both signs, so it is not a mixture.${tail}`;
    // the test input by input: on S, (Ah)_b = c h_b; off S, (Ah)_b must be below 0
    table.replaceChildren(ui.h("tr", {}, ui.h("th", { text: "input" }), ui.h("th", { html: "$h_b$" }), ui.h("th", { html: "$(Ah)_b = (Ch)_b - \\theta$" }), ui.h("th", { text: "" })));
    for (let b = 0; b < B; b++) {
      const row = ui.h("tr", { class: inS(b) ? "in" : "out" });
      const lab = ui.h("td", {}, ui.h("i", { class: "cs-sq", style: { "--sw": boundaryColor(b, B) } }), gl(b), inS(b) ? ui.h("span", { class: "cs-tag", text: "in S" }) : null);
      if (!q.positive) {
        row.append(lab, ui.h("td", { class: "num", text: "–" }), ui.h("td", { class: "num", text: "–" }), ui.h("td", { class: "cs-note", text: inS(b) ? "" : "no mixture to test" }));
      } else {
        const v = q.Ah[b];
        const note = inS(b) ? (q.c > 0 ? `= c·h_b, its synapse holds` : `= c·h_b ≤ 0: its synapse decays`) : v < 0 ? "below threshold: its synapse decays" : "above threshold: its synapse would grow";
        row.append(lab, ui.h("td", { class: "num", text: f3(q.h[b]) }), ui.h("td", { class: `num ${!inS(b) ? (v < 0 ? "good" : "bad") : ""}`, text: f3(v) }),
          ui.h("td", { class: "cs-note", text: note }));
      }
      table.append(row);
    }
    const mk = v => ui.h("span", { class: `cs-mk ${v === true ? "yes" : v === false ? "no" : "na"}`, text: v === true ? MARK.yes : v === false ? MARK.no : MARK.na });
    const off = q.outside, worst = off.length ? Math.max(...off.map(o => o.v)) : null;
    checks.replaceChildren(
      ui.h("li", {}, mk(q.ok.pos), ui.h("span", { html: `<b>All positive.</b> The top eigenvector of $A_{SS}$ has no negative or zero entry${r > 1 && !q.ok.simple ? " (and the top eigenvalue is repeated)" : ""}, so it is a mixture $h$ of the inputs in $S$.` })),
      ui.h("li", {}, mk(q.ok.c), ui.h("span", { html: `<b>Positive eigenvalue.</b> $c = ${f3(q.c)}$${q.ok.c ? " > 0" : " \\le 0"}: the group's input weights add up to $c/\\lambda$, which must be positive.` })),
      ui.h("li", {}, mk(q.ok.out), ui.h("span", { html: off.length === 0 && q.positive ? `<b>Nothing left outside.</b> $S$ holds every input, so there is no outside input to test.`
        : `<b>Every input outside $S$ below threshold.</b> ${q.positive ? `Largest $(Ah)_b$ off $S$: ${f3(worst)}${worst < 0 ? " < 0" : " > 0"}.` : "Not tested: without a mixture there is nothing to test."}` })));
    verdict.innerHTML = q.pass
      ? `<b>$S = ${setTex(S)}$ is a candidate.</b> An isolated group of copies with mixture $h = ${vec(q.h)}$ and input weights $w_b = c\\,h_b/\\lambda$ is at rest, and $h$ is a strict peak of the one-group score $R_\\theta$ of the derivations below. Whether training reaches it is a separate, empirical question.`
      : `<b>$S = ${setTex(S)}$ is not a candidate.</b> ` + (
        !q.ok.c ? `No group can rest on exactly these inputs: its input weights would add up to $c/\\lambda \\le 0$.`
        : !q.ok.pos ? `The top eigenvector is not a mixture. An isolated group on these inputs could rest only on a positive eigenvector that is not the top one, and that is not a peak of $R_\\theta$.`
        : !q.ok.out ? `An isolated group with this mixture is not at rest: an input outside $S$ has positive drive, so its synapse would grow.`
        : `The top eigenvalue is repeated, so $h$ is not a strict peak of $R_\\theta$.`);
    ui.renderMath(slot);
  }
  tally.innerHTML = `Of the ${all.length} choices of $S$, ${passing.length} pass: ` +
    passing.map(x => `<button type="button" class="u-link cs-pick" data-s="${x.T.map(b => b + 1).join("")}">${setName(x.T)}</button>`).join(" and ") + ".";
  tally.querySelectorAll(".cs-pick").forEach(b => b.addEventListener("click", () => {
    S = parseS(b.dataset.s); ctx.setParams({ s: b.dataset.s }); if (TRY.some(t => t.id === b.dataset.s)) chips.set(b.dataset.s); else chips.moved(); draw();
  }));
  draw();
  ctx.onParams(p => { const T = parseS(p.get("s") || "12"); if (T.length && T.join() !== S.join()) { S = T; const id = S.map(x => x + 1).join(""); if (TRY.some(t => t.id === id)) chips.set(id); else chips.moved(); draw(); } });
}
