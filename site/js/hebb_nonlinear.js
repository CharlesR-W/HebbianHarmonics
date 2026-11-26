// Part I, section "nonlinear": nonlinear neurons from an on-site potential. Contract: DESIGN.md §2a.
//   transfer  the potential, the response it gives and its average slope (live, closed form; hebb_nonlinear_transfer.js)
//   groups    trained rectifying networks against the isolated-group equation (replay; hebb_nonlinear_groups.js)
//   skew      non-Gaussian inputs with equal covariance (replay, inside a disclosure)
// Data: data/hebb/nonlinear/{runs,gate}.json, written by hebb/hebb1/nonlinear_gate.py.
import * as ui from "./ui.js";
import { transferFigure } from "./hebb_nonlinear_transfer.js";
import { groupsFigure, skewFigure } from "./hebb_nonlinear_groups.js";

const getJSON = async url => {
  const r = await fetch(url);
  if (!r.ok) throw new Error(`${url}: HTTP ${r.status}`);
  return r.json();
};

export async function init(root, ctx) {
  transferFigure(ctx.slot("transfer"), ctx);
  const [runs, gate] = await Promise.all([getJSON("data/hebb/nonlinear/runs.json"), getJSON("data/hebb/nonlinear/gate.json")]);
  groupsFigure(ctx.slot("groups"), ctx.slot("groups-details"), ctx, runs, gate);
  skewFigure(ctx.slot("skew"), ctx.slot("skew-details"), ctx, gate);
  fillNumbers(root, gate);
}

function fillNumbers(root, gate) {
  const H = gate.headline, I = H.iso, L = H.limit, e = x => ui.fmt(x, 2), f = (x, d = 3) => ui.fmtFixed(x, d);
  const lim = L.pair_015_S01, ks = ["3.0", "1.0", "0.1", "0.01"];
  const set = (key, html) => root.querySelectorAll(`[data-nl="${key}"]`).forEach(el => { el.innerHTML = html; ui.renderMath(el); });
  const pk = L.per_k, k3 = pk["0.001"], ex = L.small_example;
  set("iso-check", `We found ${I.candidates} positive on-support candidates of (<a href="#hebb/hebb-nonlinear-eq-group">10</a>)
    and (<a href="#hebb/hebb-nonlinear-eq-kappa">11</a>) with $a > 10^{-3}$ in ${I.cases} cases ($k_{lo}$ from ${I.klo[0]} to
    ${I.klo[I.klo.length - 1]}, $t$ from ${I.t[0]} to ${I.t[I.t.length - 1]}, $k_{hi}$ ${I.khi.join(" or ")}), ${I.valid} of which
    also pass every off-support inequality, built each as ${I.n_copies} copies with no other synapses, and measured them on an
    independent bank of ${ui.fmtInt(I.M)} iid Gaussian stimuli: voltages from the network solver, moments by averaging, no use
    of Stein's lemma. The copies respond identically (to ${e(I.copy_max_diff)}); the input equations hold to
    ${e(I.max_on_err)} (at most ${f(I.max_on_z, 1)} standard errors); $\\kappa$, estimated from how often the measured voltages
    fall on each side of $t$, matches (<a href="#hebb/hebb-nonlinear-eq-kappa">11</a>) to a relative ${e(I.max_kappa_rel)}, and
    (<a href="#hebb/hebb-nonlinear-eq-stein">9</a>) holds to ${e(I.max_stein_err)}. ${I.off_measured_beyond_3se === I.off_checked && !I.off_sign_mismatch
      ? `Every one of the ${I.off_checked} measured off-support drives lies at least ${f(I.off_min_measured_z, 0)} standard errors from
        zero, with the predicted sign.`
      : `Of the ${I.off_checked} measured off-support drives, ${I.off_measured_beyond_3se} lie more than three standard errors from
        zero; ${I.off_sign_mismatch} clearly predicted signs are wrong.`} For the ${I.between} pairs of valid top solutions the
    measured $\\langle F_r, F_s\\rangle$ matches its Gaussian value (a 400-point quadrature) to ${f(I.between_max_z, 1)} standard
    errors${I.between_measured_max_excess <= 0 ? `, and every measured value stays below $\\theta$ (smallest margin about ${f(-I.between_measured_max_excess, 3)})` : ""}.
    As $k_{lo} \\to 0$ the on-support candidates of the three limit settings fall into two families. In one, $a$ stays of
    order one: at $k_{lo} = 10^{-3}$ all ${k3.big} lie within ${e(k3.big_max_l1)} (L1) of the linear positive eigenvector on the
    same support (${k3.big_valid_both} of them also pass the off-support test, in both models), and on the pair $\\{g_1, g_2\\}$
    at $\\theta = 0.15$, $\\theta_{\\rm eff}$ is ${ks.map(k => f(lim[k].theta_eff, 4)).join(", ")} for
    $k_{lo} = ${ks.map(k => +k).join(", ")}$. In the other, $a$ is of the order of $k_{lo}$ (${k3.small} candidates at
    $k_{lo} = 10^{-3}$, all with $a \\le ${e(k3.small_max_a)}$): they lose their input conductance in the limit and their
    directions need not approach a linear one (for the triangle inputs at $\\theta = ${ex.theta}$ on all three inputs,
    $a = ${e(ex.a)}$ and L1 distance ${f(ex.l1, 2)}).`);
  const s = H.skew["0.35"];
  set("skew-check", `Trained on these three inputs at $\\theta = 0.35$ (three seeds, 90 neurons; figure in the disclosure
    above), rectifying networks put ${s.rect[0]}, ${s.rect[1]} and ${s.rect[2]} neurons on $g_1$, $g_2$, $g_3$ (${s.rect_lost} lost);
    linear ones ${s.lin[0]}, ${s.lin[1]} and ${s.lin[2]} (${s.lin_lost} lost).`);
}
