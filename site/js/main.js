// Page shell: hash router, lazy chapter loading, maths, side notes, heading anchors, per-chapter ctx.
// Hash grammar:  #<tab>            a chapter
//                #<tab>/<id>       scroll to the element with that id inside the chapter (closed <details> around
//                                  it, or the <details> it names, are opened first; see ctx.onAnchor)
//                #<tab>/<id>?k=v   both; writing state keeps the anchor
//                #<tab>?k=v&...    chapter state (read/write it through ctx, never directly)
//                #<id>             any id: finds the chapter holding it (after that chapter has loaded)
import { parseHash, renderMath, tabsMeta, tabAliases, retiredTabs, HOME_TAB } from "./ui.js";

const tabsById = new Map(tabsMeta.map(t => [t.id, t]));
// Anchors that moved or were removed: old deep links (#old/old-sim?tour=…, #talk/talk-hierarchy) go to the surviving
// place, always chapter-qualified so a cold load can lazy-load the chapter. [tab, anchor | null (chapter top)].
const anchorMoves = {
  old: { "old-watch": ["perron", "perron-sim"], "old-sim": ["perron", "perron-sim"], "old-collapse": ["perron", "perron-dynamics"],
    "old-parts": ["perron", "perron-parts"], "old-eq-part": ["perron", "perron-eq-part"] },
  perron: { "perron-cases": ["perron", "perron-parts"], "perron-collapse": ["perron", "perron-dynamics"], "perron-big": ["perron", "perron-which"],
    "perron-film3": ["perron", "perron-parts"], "perron-many": ["perron", "perron-which"], "perron-filmB": ["perron", "perron-which"] },
  talk: { "talk-hierarchy": ["talk", "talk-perron"], "talk-expansion": ["talk", "talk-readout"],
    "talk-nonlinear": ["talk", "talk-knobs"], "talk-energy": ["talk", "talk-rule"],
    "talk-c-readout": ["talk", "talk-readout"], "talk-c-readout-stat": ["talk", "talk-readout"] },
};
// Canonicalise renamed tabs and their anchor prefixes before resolving anchors that moved.
const at = (tab, anchor, qs) => `#${tab}${anchor ? "/" + anchor : ""}${qs}`;
function redirect() {
  const raw = location.hash.slice(1); if (!raw) return;
  let { tab, anchor, params } = parseHash();
  const qi = raw.indexOf("?"), qs = qi < 0 ? "" : raw.slice(qi);

  // Bare #tab-id anchors should work even before the chapter has loaded.
  if (!anchor && !tabsById.has(tab)) {
    const prefix = /^[a-z]+(?=-)/.exec(tab)?.[0];
    if (prefix && (tabsById.has(prefix) || Object.hasOwn(tabAliases, prefix) || Object.hasOwn(retiredTabs, prefix))) {
      anchor = tab; tab = prefix;
    }
  }
  if (Object.hasOwn(tabAliases, tab)) {
    const canonical = tabAliases[tab];
    if (anchor?.startsWith(`${tab}-`)) anchor = canonical + anchor.slice(tab.length);
    tab = canonical;
  }

  let to;
  if (Object.hasOwn(retiredTabs, tab)) to = at(retiredTabs[tab][0], retiredTabs[tab][1], "");
  else if (anchor && Object.hasOwn(anchorMoves[tab] ?? {}, anchor)) {
    const [destination, target] = anchorMoves[tab][anchor];
    to = at(destination, target, destination === "experiments" ? "" : qs);
  } else if (!anchor && tab === "old" && [...params.keys()].length) to = `#perron${qs}`;
  else if (tabsById.has(tab)) to = at(tab, anchor, qs);
  if (to && to !== location.hash) history.replaceState(history.state, "", to);
}

const chapters = {};          // tab -> { loaded: Promise, ctx }
let current = null;

// A panel is found by data-tab (its element id may keep an older name, e.g. #tab-readout for readout-old).
const panelOf = tab => document.querySelector(`.tab-panel[data-tab="${tab}"]`);

function decorate(root, tab) {
  // older pages keep linking to each other: their links to #readout mean the old viewer, now at #readout-old
  if (!tabsById.get(tab)?.nav) root.querySelectorAll('a[href^="#readout"]').forEach(a => {
    const href = a.getAttribute("href");
    if (/^#readout(?=$|[/?])/.test(href)) a.setAttribute("href", "#readout-old" + href.slice(8));
  });
  // heading anchors
  root.querySelectorAll("h2[id], h3[id]").forEach(hd => {
    if (hd.querySelector(":scope > .anchor")) return;
    const a = document.createElement("a"); a.className = "anchor"; a.href = `#${tab}/${hd.id}`; a.textContent = "#"; a.setAttribute("aria-label", "Link to this section");
    hd.prepend(a);
  });
  // side notes: numbered per chapter; margin notes on wide screens, tap-to-open below 1240 px
  let n = root.querySelectorAll(".sn-ref").length;
  root.querySelectorAll(".sidenote:not([data-sn])").forEach(sn => {
    n += 1; sn.dataset.sn = n;
    const b = document.createElement("button"); b.type = "button"; b.className = "sn-ref"; b.textContent = n; b.setAttribute("aria-label", `Side note ${n}`);
    const num = document.createElement("span"); num.className = "sn-num"; num.textContent = n; sn.prepend(num);
    sn.before(b);
    b.addEventListener("click", () => sn.classList.toggle("open"));
  });
  root.querySelectorAll("img:not([loading])").forEach(img => img.loading = "lazy");
  // derivation dropdowns: the summary is a flex row, so its content must be one flex item (maths would otherwise split it)
  root.querySelectorAll("details.deriv > summary").forEach(sm => {
    if (sm.querySelector(":scope > .deriv-title")) return;
    const t = document.createElement("span"); t.className = "deriv-title";
    while (sm.firstChild) t.appendChild(sm.firstChild);
    sm.appendChild(t);
  });
  renderMath(root);
}

function makeCtx(tab, panel) {
  const hooks = { show: [], hide: [], params: [], anchor: [] };
  const ctx = {
    tab, panel, article: panel.querySelector("article.prose"),
    // current chapter state from the URL (a fresh URLSearchParams each call)
    get params() { const h = parseHash(); return h.tab === tab ? h.params : new URLSearchParams(); },
    // typed read with a fallback: ctx.param("theta", 0.3) -> number; ctx.param("preset", "blocks") -> string
    param(name, fallback) {
      const v = ctx.params.get(name);
      if (v == null || v === "") return fallback;
      if (typeof fallback === "number") { const x = Number(v); return Number.isFinite(x) ? x : fallback; }
      if (typeof fallback === "boolean") return v === "1" || v === "true";
      return v;
    },
    // merge into the URL state; null/undefined deletes a key. Uses replaceState (no history entry, no hashchange)
    // unless {push: true}. Numbers are written with up to 4 significant digits, booleans as 1/0.
    // Ignored while another chapter is shown (an async callback must not rewrite the URL to a hidden chapter).
    setParams(obj, { push = false } = {}) {
      if (current !== tab) return;
      const p = ctx.params;
      for (const [k, v] of Object.entries(obj)) {
        if (v == null) p.delete(k);
        else p.set(k, typeof v === "number" ? String(+v.toPrecision(4)) : typeof v === "boolean" ? (v ? "1" : "0") : String(v));
      }
      const qs = p.toString(), { anchor } = parseHash();
      const url = `#${tab}${anchor ? "/" + anchor : ""}${qs ? "?" + qs : ""}`;     // the anchor survives
      if (url === location.hash) return;
      if (push) history.pushState(null, "", url); else history.replaceState(history.state, "", url);
      ctx._last = location.hash; ctx._qs = qs;
    },
    onShow(fn) { hooks.show.push(fn); if (current === tab) fn(); },
    onHide(fn) { hooks.hide.push(fn); },
    // fn(params, {force}) when the URL state changes from outside (a deep link clicked, back/forward) while this tab
    // is shown, including when keys were removed (then params lacks them: fall back to your defaults). force: the
    // reader re-clicked a link to the current state; re-apply it even if nothing changed. Make it idempotent.
    onParams(fn) { hooks.params.push(fn); },
    // async fn(anchorId) runs before the router looks up and scrolls to #<tab>/<anchorId>; use it to build the part
    // of the chapter that holds (or will create) that id. The router awaits every hook.
    onAnchor(fn) { hooks.anchor.push(fn); },
    get visible() { return current === tab && document.visibilityState === "visible"; },
    renderMath,
    // re-run the shell's decoration (heading anchors, side notes, maths) on content added after init
    decorate: el => decorate(el || panel.querySelector("article.prose"), tab),
    slot(name) { return panel.querySelector(`[data-slot="${name}"]`); },
    _hooks: hooks, _last: null, _qs: "",    // last full hash shown; query string the page currently reflects
  };
  return ctx;
}

async function loadChapter(tab) {
  if (chapters[tab]) return chapters[tab].loaded;
  const panel = panelOf(tab), article = panel.querySelector("article.prose");
  const ctx = makeCtx(tab, panel), src = tabsById.get(tab).src;
  const rec = chapters[tab] = { ctx };
  rec.loaded = (async () => {
    try {
      const r = await fetch(`content/${src}.html`, { cache: "no-cache" });
      if (!r.ok) throw new Error(`content/${src}.html: HTTP ${r.status}`);
      article.innerHTML = await r.text();
    } catch (e) {
      article.innerHTML = `<p class="placeholder">This chapter's text has not been written yet (${e.message}).</p>`;
    }
    decorate(article, tab);
    try {
      const mod = await import(`./ch_${src}.js`);
      ctx._qs = ctx.params.toString();             // the state init reads; the router dispatches only changes from it
      if (typeof mod.init === "function") await mod.init(panel, ctx);
      decorate(article, tab);          // the chapter may have added headings, maths or side notes
    } catch (e) {
      console.error(`chapter ${tab}:`, e);
      const box = document.createElement("div"); box.className = "placeholder panel-error";
      box.textContent = `The interactive part of this chapter failed to load: ${e.message}`;
      article.prepend(box);
    }
  })();
  return rec.loaded;
}

// Every navigation gets a number; work left over from an older navigation (a slow chapter or section load, a
// scheduled scroll) checks it after each await and gives up if a newer navigation has started.
let navGen = 0, tabClick = false;                    // tabClick: the reader just clicked a bare tab link (#tab)
async function route(opts) {
  const gen = ++navGen, stale = () => gen !== navGen, force = opts?.force === true, viaTab = tabClick;
  tabClick = false;
  releaseHold?.();                                   // a newer navigation cancels the previous scroll hold
  redirect();
  let { tab, anchor, params } = parseHash();
  if (!tabsById.has(tab)) {
    // a bare #id: look for it in the loaded chapters; otherwise the first chapter
    const el = tab && document.getElementById(tab), p = el && el.closest(".tab-panel");
    anchor = p ? tab : null; tab = p ? p.dataset.tab : HOME_TAB;
  }
  const changed = tab !== current, prev = current;
  if (changed && prev && chapters[prev]) chapters[prev].ctx._hooks.hide.forEach(f => f());
  current = tab;
  document.body.dataset.tab = tab;
  document.querySelectorAll(".tab-panel").forEach(p => p.hidden = p.dataset.tab !== tab);
  const meta = tabsById.get(tab), navTab = meta.nav ? tab : null;   // older pages select no tab
  document.body.dataset.older = meta.nav ? "0" : "1";
  document.querySelectorAll(".tablist a").forEach(a => a.setAttribute("aria-selected", String(a.dataset.tab === navTab)));
  document.title = meta.title;
  const firstLoad = !chapters[tab];
  await loadChapter(tab);
  if (stale()) return;                               // the reader moved on while it loaded
  const ctx = chapters[tab].ctx, qs = ctx.params.toString();   // re-read: a first init may have written its defaults
  if (viaTab && !firstLoad && !anchor && !params.toString() && !force && ctx._qs) {
    // returning to a page by clicking its bare tab link (#tab): put its last state (not its last anchor) back in the
    // URL, nothing to apply. Back/forward and typed addresses fall through and apply exactly what they carry.
    history.replaceState(history.state, "", `#${tab}?${ctx._qs}`);
  } else if (qs !== ctx._qs || force) {
    // any other link, back/forward: apply exactly the state it carries, so a removed key means that key's default
    ctx._qs = qs;
    ctx._hooks.params.forEach(f => f(new URLSearchParams(qs), { force }));
  }
  ctx._last = location.hash;
  if (changed) ctx._hooks.show.forEach(f => f());
  // keep the selected tab visible in the scrolling tab strip on phones
  if (navTab) document.querySelector(`.tablist a[data-tab="${navTab}"]`)?.scrollIntoView({ block: "nearest", inline: "nearest" });
  if (anchor) {
    for (const f of ctx._hooks.anchor) {
      try { await f(anchor); } catch (e) { console.error(`anchor ${anchor}:`, e); }
      if (stale()) return;
    }
  }
  const target = anchor && panelOf(tab).querySelector(`#${CSS.escape(anchor)}`);
  if (target) {
    // open the <details> the link names and every closed <details> around it, then land on it
    if (target.matches("details")) target.open = true;
    for (let d = target.parentElement?.closest("details"); d; d = d.parentElement?.closest("details")) d.open = true;
    requestAnimationFrame(() => { if (stale()) return; target.scrollIntoView({ block: "start" }); holdOn(target); });
  } else if (changed) window.scrollTo(0, 0);
}

// After a jump to an anchor, content above it can still grow (lazy sections, fonts, maths). Keep the target in place
// while the page settles: re-scroll on every size change of its chapter for up to 3 s, until the reader scrolls.
let releaseHold = null;
function holdOn(target) {
  releaseHold?.();
  const article = target.closest(".tab-panel"), t0 = performance.now();
  const ro = new ResizeObserver(() => { if (performance.now() - t0 < 3000) target.scrollIntoView({ block: "start" }); else release(); });
  const evs = ["wheel", "touchstart", "keydown", "pointerdown"];
  const release = () => { ro.disconnect(); evs.forEach(ev => removeEventListener(ev, release, true)); clearTimeout(timer); if (releaseHold === release) releaseHold = null; };
  evs.forEach(ev => addEventListener(ev, release, { capture: true, passive: true }));
  const timer = setTimeout(release, 3000);
  ro.observe(article);
  releaseHold = release;
}

window.addEventListener("hashchange", () => route());
// An in-page link to an anchor of the page being read (#tab/id, no state: contents list, heading anchors, "see the
// derivation") keeps the page's current state, so following it does not reset the figures. A link to the hash we are
// already on (e.g. a tour link clicked twice) still re-applies its state, and one to the current anchor scrolls again.
document.addEventListener("click", e => {
  const a = e.target.closest("a[href^='#']");
  if (!a || e.defaultPrevented || e.metaKey || e.ctrlKey || e.shiftKey || e.altKey || e.button) return;
  let href = a.getAttribute("href");
  tabClick = /^#[\w-]+$/.test(href) && href !== location.hash;
  if (!href.includes("?") && href.startsWith(`#${current}/`) && a.closest(".tab-panel")?.dataset.tab === current) {
    const h = parseHash(), qs = h.tab === current ? h.params.toString() : "";
    if (qs) { href += "?" + qs; e.preventDefault(); if (href !== location.hash) location.hash = href; else route(); return; }
  }
  if (href !== location.hash) return;
  if (href.includes("?")) { e.preventDefault(); route({ force: true }); }
  else if (href.includes("/")) { e.preventDefault(); route(); }
});
document.addEventListener("visibilitychange", () => {
  const c = current && chapters[current];
  if (!c) return;
  (document.visibilityState === "visible" ? c.ctx._hooks.show : c.ctx._hooks.hide).forEach(f => f());
});

function start() {
  if (window.renderMathInElement) route(); else window.addEventListener("load", () => route(), { once: true });
}
if (document.readyState === "loading") document.addEventListener("DOMContentLoaded", start); else start();
