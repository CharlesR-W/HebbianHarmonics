// Part I, "Hebbian learning": one scrolling page assembled from six sections, each owned by its own author.
// Section <sec> = content/hebb_<sec>.html (an HTML fragment that starts with its <h2>) + js/hebb_<sec>.js (exports
// init(root, ctx)) + css/hebb_<sec>.css (linked from index.html). Contract: DESIGN.md §2a.
// All fragments are fetched up front (anchors exist and the page has its full height); a section's init runs when
// the section comes within about one viewport of the screen, or at once when a deep link targets something in it.
export const SECTIONS = [
  ["model", "The model and the harmonic embedding"],
  ["rule", "Hebb's rule in the embedding"],
  ["clusters", "Where groups sit: eigenvectors of principal submatrices"],
  ["recovery", "Reading the input statistics out of the weights"],
  ["spont", "Spontaneous activity"],
  ["nonlinear", "Nonlinear neurons from an on-site potential"],
];
const SEC_IDS = new Set(SECTIONS.map(s => s[0]));

const errorBox = (root, msg) => {
  const p = document.createElement("p"); p.className = "placeholder panel-error hebb-sec-error"; p.textContent = msg;
  root.append(p);
};

import { parseHash } from "./ui.js";

export async function init(panel, ctx) {
  const article = ctx.article;
  // section roots live in content/hebb.html; recreate any that are missing so a broken shell still shows the rest
  const roots = new Map();
  let prev = article.querySelector(".hebb-toc");
  for (const [sec] of SECTIONS) {
    let root = article.querySelector(`#hebb-${sec}`);
    if (!root) {
      root = document.createElement("section"); root.className = "hebb-sec"; root.id = `hebb-${sec}`;
      if (prev) prev.after(root); else article.append(root);
    }
    root.dataset.sec = sec; roots.set(sec, root); prev = root;
  }

  const loaded = new Map();     // sec -> true if its fragment arrived
  await Promise.all(SECTIONS.map(async ([sec, title]) => {
    const root = roots.get(sec);
    try {
      const r = await fetch(`content/hebb_${sec}.html`, { cache: "no-cache" });
      if (!r.ok) throw new Error(`content/hebb_${sec}.html: HTTP ${r.status}`);
      root.innerHTML = await r.text();
      loaded.set(sec, true);
    } catch (e) {
      console.error(`hebb section ${sec}:`, e);
      root.innerHTML = `<h2></h2>`; root.querySelector("h2").textContent = title;
      errorBox(root, `This section failed to load (${e.message}).`);
    }
    // the section heading links to the section itself
    const hd = root.querySelector("h2");
    if (hd && !hd.querySelector(":scope > .anchor")) {
      const a = document.createElement("a"); a.className = "anchor"; a.href = `#hebb/${root.id}`; a.textContent = "#";
      a.setAttribute("aria-label", "Link to this section"); hd.prepend(a);
    }
  }));

  // contents list, from the sections' own headings (authors may reword them)
  const toc = article.querySelector(".hebb-toc");
  if (toc) {
    const ol = document.createElement("ol");
    for (const [sec, title] of SECTIONS) {
      const hd = roots.get(sec).querySelector("h2"), li = document.createElement("li"), a = document.createElement("a");
      a.href = `#hebb/hebb-${sec}`;
      if (hd) { const c = hd.cloneNode(true); c.querySelectorAll(".anchor, .sidenote, .sn-ref").forEach(x => x.remove()); a.innerHTML = c.innerHTML.trim(); }
      else a.textContent = title;
      li.append(a); ol.append(li);
    }
    toc.querySelector("ol")?.remove(); toc.append(ol);
  }

  // lazy initialisation
  const started = new Map();
  const start = sec => {
    if (!started.has(sec)) started.set(sec, loaded.get(sec) ? run(sec) : Promise.resolve());
    return started.get(sec);
  };
  const run = async sec => {
    const root = roots.get(sec);
    root.dataset.state = "loading";
    try {
      const mod = await import(`./hebb_${sec}.js`);
      if (typeof mod.init === "function") await mod.init(root, sectionCtx(ctx, sec, root));
      root.dataset.state = "ready";
    } catch (e) {
      console.error(`hebb section ${sec}:`, e);
      root.dataset.state = "error";
      errorBox(root, `The interactive part of this section failed to load: ${e.message}`);
    }
    ctx.decorate(article);      // maths, heading anchors and side notes the section added
  };
  const io = new IntersectionObserver(es => es.forEach(e => {
    if (e.isIntersecting) { io.unobserve(e.target); start(e.target.dataset.sec); }
  }), { rootMargin: "100% 0px 100% 0px" });
  // on a cold deep link, start watching only after the router has scrolled, so the sections at the top do not init
  let watching = false;
  const watch = () => { if (!watching) { watching = true; roots.forEach(r => io.observe(r)); } };
  if (parseHash().anchor) setTimeout(watch, 3000); else watch();

  // a deep link (#hebb/<id>) initialises the section holding <id> before the router scrolls to it; an id that the
  // section's init will create is matched by its prefix hebb-<sec>-
  ctx.onAnchor(async id => {
    const el = article.querySelector(`#${CSS.escape(id)}`);
    let sec = el?.closest(".hebb-sec")?.dataset.sec;
    if (!sec) { const m = /^hebb-([a-z0-9]+)(?:-|$)/.exec(id); if (m && SEC_IDS.has(m[1])) sec = m[1]; }
    if (sec) await start(sec);
    requestAnimationFrame(() => requestAnimationFrame(watch));     // after the router's scroll
  });
}

// One ctx per section. URL keys are namespaced "<sec>.<key>" (#hebb?clusters.theta=0.2), so sections never collide;
// the section reads and writes its own keys without the prefix.
function sectionCtx(ctx, sec, root) {
  const pre = `${sec}.`;
  const own = p => { const q = new URLSearchParams(); for (const [k, v] of p) if (k.startsWith(pre)) q.set(k.slice(pre.length), v); return q; };
  const seen = [];     // per onParams handler: the section's state as last applied or written ({v})
  return {
    tab: ctx.tab, sec, root, panel: ctx.panel, article: ctx.article,
    prefix: `hebb-${sec}-`,
    id: name => `hebb-${sec}-${name}`,                                   // element ids and slot names: hebb-<sec>-<name>
    get params() { return own(ctx.params); },
    param: (name, fallback) => ctx.param(pre + name, fallback),
    setParams(obj, opts) { const o = {}; for (const [k, v] of Object.entries(obj)) o[pre + k] = v; ctx.setParams(o, opts); const v = own(ctx.params).toString(); seen.forEach(x => { x.v = v; }); },
    // fn(params) when this section's own keys change from outside (a link, back/forward), including removal: a
    // missing key means its default. Other sections' keys changing does not call it; re-clicking a link does.
    onParams: fn => {
      const last = { v: own(ctx.params).toString() }; seen.push(last);
      ctx.onParams((p, { force } = {}) => {
        const mine = own(p), str = mine.toString();
        if (str === last.v && !force) return;
        last.v = str; fn(mine);
      });
    },
    onShow: fn => ctx.onShow(fn),
    onHide: fn => ctx.onHide(fn),
    get visible() { return ctx.visible; },
    renderMath: el => ctx.renderMath(el),
    // slot("hebb-model-wiring") or slot("wiring"): the [data-slot] inside this section
    slot: name => root.querySelector(`[data-slot="${name}"]`) ?? root.querySelector(`[data-slot="hebb-${sec}-${name}"]`),
  };
}
