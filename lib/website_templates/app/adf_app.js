/* ADF website app.
   Reads window.ADF_DATA (app/manifest.js, written by lib/adf_web_app.py) and
   draws one of its views: Home (the landing page: cases, years and links to
   every plot type), Explorer (whose first tab, Top plots, shows the
   favourites chosen with fave_plots in the ADF config file), Gallery, Grid,
   Compare, Mosaic and Run info.
   Gallery and Grid are hidden for now (see HIDDEN_VIEWS); their code is kept.
   Plain browser JavaScript with no build step, so the site also opens from disk. */
(function () {
  "use strict";
  const D = window.ADF_DATA;
  const SEASONS = D.seasons;
  const $ = id => document.getElementById(id);
  const esc = s => String(s).replace(/[&<>"']/g, c => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;", "'": "&#39;" }[c]));

  const store = {
    get(k, d) { try { const v = localStorage.getItem("adf." + k); return v === null ? d : v; } catch (e) { return d; } },
    set(k, v) { try { localStorage.setItem("adf." + k, v); } catch (e) { /* storage blocked */ } },
  };

  // ---------- data index ----------
  function seasonOrder(list) {
    return [...list].sort((a, b) => {
      const ia = SEASONS.indexOf(a), ib = SEASONS.indexOf(b);
      return (ia < 0 ? 99 : ia) - (ib < 0 ? 99 : ib) || String(a).localeCompare(String(b));
    });
  }
  // tree[ptype] = Map(category -> Map(var -> {season: plot}))
  function indexRun(run) {
    const tree = {}, vars = new Map();
    for (const p of run.plots) {
      const t = (tree[p.ptype] ||= new Map());
      const c = t.get(p.category) || t.set(p.category, new Map()).get(p.category);
      const v = c.get(p.var) || c.set(p.var, {}).get(p.var);
      v[p.season] = p;
      if (!vars.has(p.var)) vars.set(p.var, p.category);
    }
    // only plot types that have plots, in the order ADF made them
    const ptypes = run.ptypes.filter(p => tree[p]);
    return { run, tree, vars, ptypes };
  }
  const IDX = Object.fromEntries(D.runs.map(r => [r.id, indexRun(r)]));

  // ---------- related plots ----------
  // Plots of one variable go by different names in different plot types:
  // Q_200hpa (LatLon), Q and Q_logp (Zonal), Q_TapeRecorder (Special).
  // baseVars(run, name) gives the model variables a plot name stands for, and
  // two plots are related when those sets meet.
  // Names that cannot be parsed back to a variable: plot name -> variables.
  // Add a line here for a new case, e.g.  ENSO: ["TS"],  (case does not matter).
  // Write the plot name without its level or _logp suffix: "Wind", not "Wind_200hpa".
  // window.ADF_DATA.related, written by the ADF from the vector_name/vector_pair
  // entries of the variable defaults (Wind -> U, V), adds to or overrides these;
  // the vector lines below only cover sites built without it.
  const RELATED_ALIASES = Object.fromEntries(Object.entries(Object.assign({
    QBO: ["U"],
    Wind: ["U", "V"],
    Surface_Wind_Stress: ["TAUX", "TAUY"],
  }, D.related || {})).map(([k, v]) => [k.toUpperCase(), [].concat(v).map(x => String(x).toUpperCase())]));
  // trailing pieces that change how a variable is shown, not which variable it is
  const LEVEL_RE = /_\d+(\.\d+)?(hpa|mb|pa)$/i;
  const SUFFIX_RE = /_(logp|zm|zonal|meridional|vertical|profile)$/i;
  const levelOf = name => (String(name).match(LEVEL_RE) || [""])[0].slice(1).toLowerCase();
  function baseVars(runId, name) {
    let n = String(name).toUpperCase();
    for (let i = 0; i < 3; i++) n = n.replace(LEVEL_RE, "").replace(SUFFIX_RE, "");
    if (RELATED_ALIASES[n]) return new Set(RELATED_ALIASES[n]);
    const out = new Set([n]);
    // Q_TAPERECORDER -> Q, but only when Q is itself a plotted variable
    const head = n.split("_")[0];
    if (head !== n && IDX[runId].bases.has(head)) out.add(head);
    return out;
  }
  // every plot name in a run, stripped of levels and suffixes
  for (const id of Object.keys(IDX)) {
    IDX[id].bases = new Set();
    for (const v of IDX[id].vars.keys()) {
      let n = v.toUpperCase();
      for (let i = 0; i < 3; i++) n = n.replace(LEVEL_RE, "").replace(SUFFIX_RE, "");
      IDX[id].bases.add(n);
    }
  }
  // [{pt, v}] related to (pt0, v0), current plot first, then by plot type,
  // with the same name and then the same level ahead of the rest
  function relatedPlots(runId, pt0, v0) {
    const want = baseVars(runId, v0), lev = levelOf(v0), out = [];
    for (const pt of IDX[runId].ptypes) {
      const vs = varsOf(runId, pt).filter(v => v === v0 || [...baseVars(runId, v)].some(b => want.has(b)));
      const rank = v => (v === v0 ? 0 : lev && levelOf(v) === lev ? 1 : 2);
      vs.sort((a, b) => rank(a) - rank(b) || a.localeCompare(b, undefined, { numeric: true }));
      for (const v of vs) out.push({ pt, v });
    }
    return out;
  }
  const RUN_IDS = D.runs.map(r => r.id);
  // A multi-case site has one run per test case (all sharing the one baseline)
  // plus a "multi-case" run holding the plots and tables of every case at once.
  // "All cases" is the landing page; the Test dropdown lists it first, then
  // each test case's own comparison with the baseline.
  const MULTI = "multi-case";
  const TEST_IDS = [...RUN_IDS.filter(id => id === MULTI), ...RUN_IDS.filter(id => id !== MULTI)];

  function find(runId, ptype, v) {
    const t = IDX[runId]?.tree[ptype];
    if (t) for (const c of t.values()) if (c.has(v)) return c.get(v);
    return null;
  }
  function categoryOf(runId, ptype, v) {
    const t = IDX[runId]?.tree[ptype];
    if (t) for (const [cat, c] of t) if (c.has(v)) return cat;
    return null;
  }
  // seasons a plot type uses, ignoring one-off labels such as "plot"
  function ptypeSeasons(runId, ptype) {
    const s = new Set();
    for (const c of IDX[runId]?.tree[ptype]?.values() || []) for (const v of c.values()) for (const k of Object.keys(v)) if (SEASONS.includes(k)) s.add(k);
    return seasonOrder(s);
  }
  // the season buttons for one variable's plots: the plot type's seasons, so a
  // missing one shows as missing, unless the variable has none of them (QBO's
  // Amplitude and TimeSeries, say); then only the labels it has
  function varSeasons(runId, ptype, plots) {
    const own = Object.keys(plots || {}), pts = ptypeSeasons(runId, ptype);
    return seasonOrder(own.some(k => pts.includes(k)) ? new Set([...pts, ...own]) : own);
  }
  function allSeasons(runId, ptype) {
    const s = new Set();
    for (const c of IDX[runId]?.tree[ptype]?.values() || []) for (const v of c.values()) Object.keys(v).forEach(k => s.add(k));
    return seasonOrder(s);
  }
  function varsOf(runId, ptype) {
    const t = IDX[runId]?.tree[ptype];
    return t ? [...t.values()].flatMap(c => [...c.keys()]) : [];
  }
  // Zonal and meridional plots of a variable on pressure levels come in pairs:
  // <var> (linear pressure axis) and <var>_logp (log pressure).  Explorer
  // lists each pair once, under the linear name, with a Linear p / Log p switch.
  const LOGP = "_logp";
  // the log-pressure partner of v in a plot type, if it has one
  const logpOf = (runId, pt, v) => (find(runId, pt, v + LOGP) ? v + LOGP : null);
  // the linear partner of a <var>_logp name, if the plot type has it
  const linOf = (runId, pt, v) => {
    const b = String(v).endsWith(LOGP) ? v.slice(0, -LOGP.length) : null;
    return b && find(runId, pt, b) ? b : null;
  };
  // the variables Explorer lists: varsOf without the _logp half of each pair
  const listVars = (runId, pt) => varsOf(runId, pt).filter(v => !linOf(runId, pt, v));
  const ptl = p => String(p).replace(/_/g, " ");
  // Filter text -> lower-case terms: "CF, Q", "CF Q" and "[CF, Q]" all give ["cf", "q"].
  // A term starting with "=" matches only that exact name: "=Q" finds Q but not Q_200hpa.
  const filterTerms = q => String(q).toLowerCase().replace(/[\[\]"']/g, " ").split(/[\s,;]+/).filter(t => t && t !== "=");
  const matchesAny = (v, terms) => {
    const l = v.toLowerCase();
    return terms.some(t => (t[0] === "=" ? l === t.slice(1) : l.includes(t)));
  };
  // thumbnails fall back to the full plot if the thumbnail is missing
  const thumbImg = (p, alt) => `<img loading="lazy" src="${esc(p.thumb)}" data-full="${esc(p.img)}" alt="${esc(alt)}">`;
  document.addEventListener("error", e => {
    const im = e.target;
    if (im.tagName === "IMG" && im.dataset.full && !im.dataset.fell) { im.dataset.fell = "1"; im.src = im.dataset.full; }
  }, true);

  // ---------- favourite plots (fave_plots in the ADF config file) ----------
  // D.fave_plots: [{ptype, vars}], vars null = every plot of that type.
  // A plain variable name also matches each of its levels and displays
  // (U -> U_200hpa, U_logp), as adf_web_app.fave_matches does.
  const FAVES = Array.isArray(D.fave_plots) ? D.fave_plots : [];
  const ptKey = p => String(p).trim().toLowerCase().replace(/ /g, "_");
  const stripName = n => { n = String(n).toUpperCase(); for (let i = 0; i < 3; i++) n = n.replace(LEVEL_RE, "").replace(SUFFIX_RE, ""); return n; };
  const faveMatch = (v, w) => v.toUpperCase() === String(w).toUpperCase() || stripName(v) === String(w).toUpperCase();
  // [{pt, vars}] of one run, in config order; plot types the run lacks are left out
  function faveGroups(runId) {
    const out = [];
    for (const f of FAVES) {
      const pt = IDX[runId].ptypes.find(p => ptKey(p) === ptKey(f.ptype));
      if (!pt) continue;
      const all = varsOf(runId, pt);
      const vars = f.vars ? [...new Set(f.vars.flatMap(w => all.filter(v => faveMatch(v, w))))] : all;
      if (vars.length) out.push({ pt, vars });
    }
    return out;
  }

  // ---------- mosaic: plots the viewer collects to download together ----------
  // Kept per website (by page path) in localStorage; an entry is a plot's img path.
  const IMG = {}; // img -> {plot, run}
  for (const r of D.runs) for (const p of r.plots) IMG[p.img] = { plot: p, run: r.id };
  const MOS_KEY = "mosaic:" + location.pathname;
  let MOS = (() => { try { return JSON.parse(store.get(MOS_KEY, "[]")).filter(i => IMG[i]); } catch (e) { return []; } })();
  const mosSave = () => { store.set(MOS_KEY, JSON.stringify(MOS)); paintMosCount(); };
  const inMos = p => MOS.includes(p.img);
  const mosToggle = p => { MOS = inMos(p) ? MOS.filter(i => i !== p.img) : [...MOS, p.img]; mosSave(); return inMos(p); };
  // long CESM case names end in a short id (….wgx3.351 -> 351)
  const caseShort = runId => { const n = IDX[runId].run.test.name; return n.length > 24 ? n.split(".").pop() : n; };
  const mosLabel = img => { const { plot: p, run } = IMG[img]; return `${p.var} · ${ptl(p.ptype)} · ${p.season} · ${caseShort(run)}`; };
  function paintMosCount() {
    const b = document.querySelector('#nav [data-view="mosaic"]');
    if (b) b.innerHTML = `Mosaic${MOS.length ? `<span class="n">${MOS.length}</span>` : ""}`;
  }

  // ---------- state in the address bar ----------
  const H = Object.fromEntries(new URLSearchParams(location.hash.slice(1)));
  // Views not shown in the menu for now; their code stays so they can come back.
  const HIDDEN_VIEWS = ["gallery", "grid"];
  const okView = v => ["home", "explorer", "gallery", "grid", "compare", "mosaic", "info"].includes(v) && !HIDDEN_VIEWS.includes(v);
  // The Top plots tab of Explorer: the favourites, Explorer's first tab when there are any.
  const TOP = "Top plots";
  // The landing page: the site opens here, and the ADF name in the header leads back to it.
  const HOME = "home";
  const st = {
    view: okView(H.view) ? H.view : H.view === "top" ? "explorer" : HOME,
    run: RUN_IDS.includes(H.run) ? H.run : TEST_IDS[0],
    pt: H.view === "top" ? TOP : H.pt || (FAVES.length ? TOP : undefined), v: H.v, s: H.s, m: H.m || "season",
    a: H.a, b: H.b, cm: H.cm || "side", lv: H.lv !== "0", ls: H.ls !== "0",
    // log-pressure axis for plots that have both versions; the last choice is remembered
    lp: H.lp !== undefined ? H.lp === "1" : store.get("logp", "0") === "1",
  };
  const setLp = on => { st.lp = !!on; store.set("logp", st.lp ? "1" : "0"); };
  // Multi-case plots can come in three views: one row per case ("rows", the
  // plot itself), every case's field ("fields") and every case's difference
  // from the baseline ("diffs"), the last two from plot.views.  The last
  // choice is remembered; a plot without that view shows its rows.
  const MULTI_VIEWS = [["rows", "Each case"], ["fields", "All fields"], ["diffs", "All differences"]];
  const okMv = v => MULTI_VIEWS.some(([k]) => k === v);
  st.mv = okMv(H.mv) ? H.mv : okMv(store.get("multiview", "rows")) ? store.get("multiview", "rows") : "rows";
  const setMv = v => { st.mv = okMv(v) ? v : "rows"; store.set("multiview", st.mv); };
  // the views a plot has (always its rows), and the image of the one shown
  const viewsOf = pl => (pl && pl.views ? MULTI_VIEWS.filter(([k]) => k === "rows" || pl.views[k]) : []);
  const shownView = pl => (pl && pl.views && pl.views[st.mv] ? st.mv : "rows");
  const viewImg = pl => (shownView(pl) === "rows" ? pl.img : pl.views[st.mv]);
  // the name of the plot Explorer shows: st.v, or its _logp partner when the switch is on
  const shownV = () => (st.lp && logpOf(st.run, st.pt, st.v)) || st.v;
  function saveHash() {
    const keep = { view: st.view, run: st.run };
    if (["explorer", "gallery", "grid"].includes(st.view)) Object.assign(keep, { pt: st.pt, v: st.v, s: st.s });
    if (st.view === "explorer" && st.pt && logpOf(st.run, st.pt, st.v)) keep.lp = st.lp ? 1 : 0;
    if (st.view === "explorer" && st.pt && viewsOf(find(st.run, st.pt, shownV())?.[st.s]).length) keep.mv = st.mv;
    if (st.view === "grid") keep.m = st.m;
    if (st.view === "compare") Object.assign(keep, { a: st.a, b: st.b, cm: st.cm, lv: st.lv ? 1 : 0, ls: st.ls ? 1 : 0 });
    const q = new URLSearchParams(Object.entries(keep).filter(([, v]) => v !== undefined && v !== null && v !== ""));
    history.replaceState(null, "", "#" + q.toString());
  }

  // ---------- theme ----------
  const applyTheme = t => t === "system" ? document.documentElement.removeAttribute("data-theme") : document.documentElement.setAttribute("data-theme", t);
  applyTheme(store.get("theme", "system"));

  // ---------- header ----------
  const VIEWS = [["explorer", "Explorer"], ["gallery", "Gallery"], ["grid", "Grid"], ["compare", "Compare"], ["mosaic", "Mosaic"], ["info", "Run info"]]
    .filter(([k]) => okView(k));
  function header() {
    const el = $("hdr");
    el.className = "hdr";
    document.title = D.title;
    el.innerHTML = `
      <a class="brand" href="#view=home" id="home" title="Home: this run's cases and plot types"><b>ADF</b><span class="ti">${esc(String(D.title).replace(/^ADF\s+/, ""))}</span></a>
      <div class="cases" id="cases"></div>
      <div class="hdr-right">
        <nav class="nav" id="nav">${VIEWS.map(([k, n]) => `<button data-view="${k}">${n}</button>`).join("")}</nav>
        <details class="links"><summary class="btn">Links</summary><div class="menu">${D.links.map(l => `<a href="${esc(l.url)}">${esc(l.name)}</a>`).join("")}</div></details>
        <button class="btn" id="themebtn" title="Switch theme"></button>
      </div>`;
    const order = ["system", "light", "dark"];
    const paint = () => { $("themebtn").textContent = "Theme: " + { system: "auto", light: "light", dark: "dark" }[store.get("theme", "system")]; };
    $("themebtn").onclick = () => { const n = order[(order.indexOf(store.get("theme", "system")) + 1) % 3]; store.set("theme", n); applyTheme(n); paint(); };
    paint();
    $("nav").onclick = e => { const v = e.target.closest("[data-view]")?.dataset.view; if (v) { st.view = v; route(); } };
    $("home").onclick = e => { e.preventDefault(); st.view = HOME; route(); };
    paintMosCount();
    // the Test dropdown is redrawn with the header, so listen on its container
    $("cases").onchange = e => {
      if (e.target.id !== "testsel") return;
      st.run = e.target.value;
      if (st.view === "compare" && compare.A) compare.A.run = st.run; // the header follows pane A
      route();
    };
    new ResizeObserver(() => document.documentElement.style.setProperty("--hdrh", el.offsetHeight + "px")).observe(el);
  }
  function paintHeader(runId) {
    const r = IDX[runId].run;
    // with more than one test case the Test name is a dropdown of every test case
    const testName = TEST_IDS.length > 1
      ? `<select id="testsel" class="nm" aria-label="Test case">${TEST_IDS.map(id => `<option value="${esc(id)}" ${id === runId ? "selected" : ""}>${esc(IDX[id].run.test.name)}</option>`).join("")}</select>`
      : `<span class="nm">${esc(r.test.name)}</span>`;
    $("cases").innerHTML = `<span class="case test${TEST_IDS.length > 1 ? " pick" : ""}" title="${esc(r.test.name)}"><span class="tag">Test</span>${testName}${r.test.years ? `<span class="yr">yrs ${esc(r.test.years)}</span>` : ""}</span>
      <span class="case base" title="${esc(r.base.name)}"><span class="tag">Base</span><span class="nm">${esc(r.base.name)}</span>${r.base.years ? `<span class="yr">yrs ${esc(r.base.years)}</span>` : ""}</span>`;
    $("nav").querySelectorAll("button").forEach(b => b.setAttribute("aria-current", b.dataset.view === st.view ? "page" : "false"));
  }

  // ---------- zoom in the full-screen viewer ----------
  // The mouse wheel (or a trackpad pinch) zooms the plot in and out around the
  // pointer, dragging moves a zoomed plot, and a double-click goes back to the
  // whole plot.  The plot is drawn with object-fit: contain, so the limits are
  // worked out from the part of the box the picture fills, not the whole box.
  function zoomer(stage, img, badge) {
    const MAX = 8;
    let s = 1, tx = 0, ty = 0, drag = null, moved = false;
    // where the picture sits inside the img box, at zoom 1
    const fit = () => {
      const w = img.offsetWidth, h = img.offsetHeight;
      const r = img.naturalWidth && img.naturalHeight ? Math.min(w / img.naturalWidth, h / img.naturalHeight) : 1;
      const dw = img.naturalWidth ? img.naturalWidth * r : w, dh = img.naturalHeight ? img.naturalHeight * r : h;
      return { w, h, ox: (w - dw) / 2, oy: (h - dh) / 2, dw, dh };
    };
    // keep the picture over the box: a side smaller than the box is centred,
    // a larger one cannot be dragged past its edge
    const clamp = (t, size, off, d) => {
      const lo = off * s, len = d * s;
      if (len <= size) return (size - len) / 2 - lo;
      return Math.min(-lo, Math.max(size - lo - len, t));
    };
    const paint = () => {
      const f = fit();
      if (s <= 1.001) { s = 1; tx = ty = 0; }
      else { tx = clamp(tx, f.w, f.ox, f.dw); ty = clamp(ty, f.h, f.oy, f.dh); }
      img.style.transform = s === 1 ? "" : `translate(${tx}px, ${ty}px) scale(${s})`;
      img.style.cursor = s === 1 ? "zoom-in" : drag ? "grabbing" : "grab";
      badge.hidden = s === 1;
      badge.textContent = `${Math.round(s * 100)}% · reset`;
    };
    // zoom by a factor around a point given in the img box's own pixels
    const zoomAt = (f, cx, cy) => {
      const n = Math.min(MAX, Math.max(1, s * f));
      tx = cx - (cx - tx) * n / s; ty = cy - (cy - ty) * n / s; s = n;
      paint();
    };
    const local = e => {
      const r = stage.getBoundingClientRect();
      return [e.clientX - r.left - img.offsetLeft, e.clientY - r.top - img.offsetTop];
    };
    const wheel = e => {
      e.preventDefault();
      const dy = e.deltaY * (e.deltaMode === 1 ? 16 : e.deltaMode === 2 ? 400 : 1);
      zoomAt(Math.exp(-Math.max(-100, Math.min(100, dy)) * 0.0025), ...local(e));
    };
    const down = e => {
      if (s === 1 || e.button !== 0 || e.target !== img) return;
      e.preventDefault();
      drag = { x: e.clientX, y: e.clientY, tx, ty }; moved = false;
      img.setPointerCapture?.(e.pointerId); paint();
    };
    const move = e => {
      if (!drag) return;
      const dx = e.clientX - drag.x, dy = e.clientY - drag.y;
      if (Math.abs(dx) + Math.abs(dy) > 3) moved = true;
      tx = drag.tx + dx; ty = drag.ty + dy; paint();
    };
    const up = () => { if (drag) { drag = null; paint(); setTimeout(() => { moved = false; }, 0); } };
    const dbl = e => { if (s === 1) zoomAt(2.5, ...local(e)); else reset(); };
    const reset = () => { s = 1; tx = ty = 0; drag = null; paint(); };
    stage.addEventListener("wheel", wheel, { passive: false });
    img.addEventListener("pointerdown", down);
    window.addEventListener("pointermove", move);
    window.addEventListener("pointerup", up);
    img.addEventListener("dblclick", dbl);
    img.draggable = false;
    badge.onclick = () => reset();
    const resize = () => paint();
    window.addEventListener("resize", resize);
    return {
      reset,
      step: f => zoomAt(f, img.offsetWidth / 2, img.offsetHeight / 2),
      dragged: () => moved,
      off() {
        window.removeEventListener("pointermove", move);
        window.removeEventListener("pointerup", up);
        window.removeEventListener("resize", resize);
      },
    };
  }

  // ---------- full-screen viewer ----------
  // items: [{plot, title, sub}]
  function lightbox(items, i) {
    if (!items.length) return;
    let k = i;
    const lb = document.createElement("div");
    lb.className = "lb"; lb.setAttribute("role", "dialog"); lb.setAttribute("aria-modal", "true");
    lb.innerHTML = `
      <div class="lb-top"><div class="t" id="lbt"></div><div class="sp"></div>
        <button id="lbz" hidden title="Back to the whole plot (double-click or 0)"></button>
        <span style="font-size:12px;color:#9fb0c3" id="lbn"></span>
        <button id="lbmos" title="Add this plot to the mosaic, or take it out (m)"></button>
        <a class="lbbtn" id="lbfull" target="_blank" rel="noopener">Open image</a>
        <button id="lbx" aria-label="Close">Close (Esc)</button></div>
      <div class="lb-stage"><button class="lb-prev" aria-label="Previous">&#8249;</button>
        <img id="lbimg" alt=""><button class="lb-next" aria-label="Next">&#8250;</button></div>
      <div class="lb-strip" id="lbs">${items.map((it, j) => `<img loading="lazy" data-j="${j}" src="${esc(it.plot.thumb)}" data-full="${esc(it.plot.img)}" alt="${esc(it.title)}">`).join("")}</div>`;
    document.body.appendChild(lb);
    document.documentElement.classList.add("lb-open");
    const z = zoomer(lb.querySelector(".lb-stage"), $("lbimg"), $("lbz"));
    const show = () => {
      const it = items[k];
      z.reset();
      $("lbimg").src = it.plot.img; $("lbimg").alt = it.title;
      $("lbt").innerHTML = `${esc(it.title)}<small>${esc(it.sub || "")}</small>`;
      $("lbn").textContent = `${k + 1} / ${items.length}`;
      $("lbfull").href = it.plot.img;
      paintLbMos();
      lb.querySelectorAll("#lbs img").forEach(im => im.classList.toggle("on", +im.dataset.j === k));
      lb.querySelector(`#lbs img[data-j="${k}"]`)?.scrollIntoView({ block: "nearest", inline: "center" });
      if (items[k + 1]) new Image().src = items[k + 1].plot.img;
    };
    const paintLbMos = () => { const on = inMos(items[k].plot); $("lbmos").textContent = on ? "In mosaic ✓" : "+ Mosaic"; $("lbmos").setAttribute("aria-pressed", on); };
    $("lbmos").onclick = () => { mosToggle(items[k].plot); paintLbMos(); current?.mosChanged?.(); };
    const go = d => { k = (k + d + items.length) % items.length; show(); };
    const close = () => { z.off(); lb.remove(); document.documentElement.classList.remove("lb-open"); document.removeEventListener("keydown", key, true); };
    const key = e => {
      if (e.key === "Escape") close();
      else if (e.key === "ArrowRight") go(1);
      else if (e.key === "ArrowLeft") go(-1);
      else if (e.key === "m") $("lbmos").click();
      else if (e.key === "+" || e.key === "=") z.step(1.5);
      else if (e.key === "-") z.step(1 / 1.5);
      else if (e.key === "0") z.reset();
      else return;
      e.preventDefault(); e.stopPropagation();
    };
    lb.querySelector(".lb-prev").onclick = () => go(-1);
    lb.querySelector(".lb-next").onclick = () => go(1);
    $("lbx").onclick = close;
    $("lbs").onclick = e => { if (e.target.dataset.j) { k = +e.target.dataset.j; show(); } };
    // a click on the dark area closes the viewer, but not the end of a drag
    lb.querySelector(".lb-stage").onclick = e => { if (e.target.classList.contains("lb-stage") && !z.dragged()) close(); };
    document.addEventListener("keydown", key, true);
    show();
  }

  // ---------- sortable table ----------
  function table(t) {
    // A number, or the value of an all-case comparison cell "23.77   (-0.056)"
    // (the case's value and, in parentheses, its difference from the baseline)
    const NUM = "-?\\d+(?:\\.\\d+)?(?:e[-+]?\\d+)?";
    const withDiff = new RegExp(`^(${NUM})\\s*\\(\\s*(${NUM})\\s*\\)$`, "i");
    const num = s => {
      s = String(s).trim();
      const m = withDiff.exec(s);
      return m ? parseFloat(m[1]) : new RegExp(`^${NUM}$`, "i").test(s) ? parseFloat(s) : null;
    };
    const sign = v => (v > 0 ? "pos" : v < 0 ? "neg" : "");
    let sortCol = -1, dir = 1;
    const wrap = document.createElement("div");
    wrap.className = "tblwrap";
    const diffCol = t.columns.indexOf("diff");
    const draw = () => {
      const rows = [...t.rows];
      if (sortCol >= 0) rows.sort((a, b) => {
        const x = num(a[sortCol]), y = num(b[sortCol]);
        return (x !== null && y !== null ? x - y : String(a[sortCol]).localeCompare(String(b[sortCol]))) * dir;
      });
      wrap.innerHTML = `<table class="data"><thead><tr>${t.columns.map((c, j) =>
        `<th data-j="${j}">${esc(c)}${j === sortCol ? (dir > 0 ? " ▲" : " ▼") : ""}</th>`).join("")}</tr></thead>
        <tbody>${rows.map(r => `<tr>${r.map((c, j) => {
          // differences are colored by sign: the "diff" column, and the
          // parenthesized differences of the all-case comparison
          const m = withDiff.exec(String(c).trim());
          if (m) return `<td>${esc(m[1])} <span class="${sign(parseFloat(m[2]))}">(${esc(m[2])})</span></td>`;
          return `<td class="${j === diffCol ? sign(num(c)) : ""}">${esc(c)}</td>`;
        }).join("")}</tr>`).join("")}</tbody></table>`;
    };
    wrap.onclick = e => {
      const j = e.target.closest("th")?.dataset.j;
      if (j === undefined) return;
      dir = +j === sortCol ? -dir : 1; sortCol = +j; draw();
    };
    draw();
    return wrap;
  }

  // ---------- shared plot/season choice for Explorer, Gallery and Grid ----------
  const idx = () => IDX[st.run];
  // Explorer's tabs: Top plots (when this case has any favourites), the plot types, Tables
  const exTabs = () => [...(faveGroups(st.run).length ? [TOP] : []), ...idx().ptypes, ...(idx().run.tables.length ? ["Tables"] : [])];
  function fixPlot(allowTables) {
    const pts = allowTables ? exTabs() : idx().ptypes;
    // Top plots asked for in a case without favourites falls back to its first plot type
    if (!pts.includes(st.pt)) st.pt = st.pt === TOP ? pts.find(p => p !== TOP) : pts[0];
    if (!st.pt || st.pt === "Tables" || st.pt === TOP) return;
    // a _logp name (from a link, a search or a related plot) is shown as its
    // linear partner with the switch on
    const lin = linOf(st.run, st.pt, st.v);
    if (lin) { st.v = lin; setLp(true); }
    const vl = listVars(st.run, st.pt);
    if (!vl.includes(st.v)) st.v = vl[0];
    const seas = seasonOrder(Object.keys(find(st.run, st.pt, shownV())));
    if (!seas.includes(st.s)) st.s = seas[0];
  }
  const noPlots = el => { el.innerHTML = `<div class="wrap"><div class="empty">This run has no plots${idx().run.tables.length ? ". Its tables are under Explorer." : "."}</div></div>`; };

  // ======================= Explorer =======================
  // Sidebar categories start expanded and Top plots sections collapsed on every
  // visit; what the viewer opens or closes stays so while they move around the site.
  const CLOSED_CATS = new Set(), OPEN_TOP = new Set();
  const explorer = {
    render(el) {
      fixPlot(true);
      if (!st.pt) return noPlots(el);
      el.innerHTML = `<div class="ex">
        <aside class="ex-side" id="side"><input type="search" id="q" placeholder="Filter variables, e.g. CF, =Q  ( / )" aria-label="Filter variables in every plot type; separate several names with commas or spaces; start a name with = for an exact match" title="Searches every plot type. Separate several names with commas or spaces. Start a name with = to match it exactly, e.g. =Q."><div id="groups"></div></aside>
        <div class="ex-main">
          <div class="tabs" id="tabs" role="tablist"></div>
          <div id="plotview">
            <div class="row">
              <button class="btn sidetoggle" id="sidebtn">Variables</button>
              <div class="vt"><h1 id="vname"></h1><div class="crumbs" id="crumbs"></div></div>
              <div class="sp"></div>
              <div class="seg" id="mvseg" role="group" aria-label="Multi-case view" title="One row per case, every case's field, or every case's difference from the baseline (v)"></div>
              <div class="seg" id="lpseg" role="group" aria-label="Pressure axis" title="Linear or log pressure axis (l)"></div>
              <div class="seg" id="seas" role="group" aria-label="Season"></div>
              <button class="btn" id="mosbtn" title="Add this plot to the mosaic, or take it out (m)"></button>
              <button class="btn" id="prev" title="Previous variable (↑)">↑ Prev</button>
              <button class="btn" id="next" title="Next variable (↓)">↓ Next</button>
            </div>
            <div class="viewer" style="margin-top:12px"><img id="img" alt="" class="plot"></div>
            <div class="hint" style="margin-top:8px">
              <span><span class="kbd">↑</span> <span class="kbd">↓</span> variable</span>
              <span><span class="kbd">←</span> <span class="kbd">→</span> season</span>
              <span><span class="kbd">[</span> <span class="kbd">]</span> plot type</span>
              <span><span class="kbd">l</span> linear / log pressure</span>
              <span><span class="kbd">v</span> multi-case view</span>
              <span><span class="kbd">/</span> filter</span>
              <span>click the plot for full screen, then the mouse wheel zooms and dragging moves it; the address bar links to this exact plot</span>
            </div>
            <section style="margin-top:14px"><h2 class="label" style="margin:6px 0 8px" id="striph">Related plots</h2><div class="strip" id="strip"></div></section>
          </div>
          <div id="tableview" style="display:flex;flex-direction:column;gap:10px" hidden></div>
          <div id="topview" class="ga" hidden></div>
        </div></div>`;
      $("tabs").onclick = e => { const p = e.target.closest("[data-p]")?.dataset.p; if (p) { st.pt = p; fixPlot(true); this.draw(); } };
      $("seas").onclick = e => { const s = e.target.dataset.s; if (s && !e.target.disabled) { st.s = s; this.draw(); } };
      // data-p is set on search results, which can be in another plot type
      $("groups").onclick = e => {
        const b = e.target.closest("[data-v]"); if (!b) return;
        st.v = b.dataset.v;
        // a search result names one exact plot, so the switch follows it
        if (b.dataset.p) { st.pt = b.dataset.p; if (logpOf(st.run, st.pt, st.v)) setLp(false); }
        this.reveal = true; fixPlot(true); this.draw();
      };
      $("groups").addEventListener("toggle", e => {
        const d = e.target; if (!d.dataset?.c) return;
        if (d.open) CLOSED_CATS.delete(d.dataset.c); else CLOSED_CATS.add(d.dataset.c);
      }, true);
      $("strip").onclick = e => {
        const b = e.target.closest("[data-p]"); if (!b) return;
        st.pt = b.dataset.p; st.v = b.dataset.v; st.s = b.dataset.s;
        if (logpOf(st.run, st.pt, st.v)) setLp(false);
        this.reveal = true; fixPlot(true); this.draw();
      };
      $("lpseg").onclick = e => { const b = e.target.closest("[data-lp]"); if (b) { setLp(b.dataset.lp === "1"); fixPlot(true); this.draw(); } };
      $("mvseg").onclick = e => { const b = e.target.closest("[data-mv]"); if (b) { setMv(b.dataset.mv); this.draw(); } };
      $("topview").onclick = e => this.topClick(e);
      $("topview").addEventListener("toggle", e => {
        const d = e.target; if (!d.dataset?.t) return;
        if (d.open) OPEN_TOP.add(d.dataset.t); else OPEN_TOP.delete(d.dataset.t);
      }, true);
      $("q").oninput = () => this.side();
      $("sidebtn").onclick = () => $("side").classList.toggle("collapsed");
      $("prev").onclick = () => this.step(-1); $("next").onclick = () => this.step(1);
      $("mosbtn").onclick = () => { mosToggle(find(st.run, st.pt, shownV())[st.s]); this.mosChanged(); };
      $("img").onclick = () => {
        const v = shownV(), plots = find(st.run, st.pt, v), ss = seasonOrder(Object.keys(plots));
        // (in the multi-case view shown, where a season's plot has it)
        const label = pl => { const k = shownView(pl); return k === "rows" ? "" : " · " + MULTI_VIEWS.find(([m]) => m === k)[1]; };
        lightbox(ss.map(s => ({ plot: { ...plots[s], img: viewImg(plots[s]) }, title: v, sub: `${ptl(st.pt)} · ${s}${label(plots[s])}` })), ss.indexOf(st.s));
      };
      this.draw();
    },
    step(d) {
      const vl = listVars(st.run, st.pt), i = vl.indexOf(st.v);
      st.v = vl[(i + d + vl.length) % vl.length]; this.reveal = true; fixPlot(true); this.draw();
    },
    draw() {
      saveHash();
      $("tabs").innerHTML = exTabs().map(p => {
        if (p === TOP) {
          const n = faveGroups(st.run).reduce((a, g) => a + g.vars.length, 0);
          return `<button class="tab top" role="tab" aria-selected="${p === st.pt}" data-p="${esc(p)}" title="Your favourite plots (fave_plots in the ADF config file)">★ Top plots<span class="n">${n}</span></button>`;
        }
        const has = p === "Tables" || find(st.run, p, st.v);
        const n = p === "Tables" ? idx().run.tables.length : listVars(st.run, p).length;
        return `<button class="tab ${has ? "" : "dim"}" role="tab" aria-selected="${p === st.pt}" data-p="${esc(p)}" title="${has ? "" : esc("No " + ptl(p) + " plot of this variable")}">${esc(ptl(p))}<span class="n">${n}</span></button>`;
      }).join("");
      const isT = st.pt === "Tables", isTop = st.pt === TOP;
      $("plotview").hidden = isT || isTop; $("tableview").hidden = !isT; $("topview").hidden = !isTop;
      this.side();
      if (isT) return this.tables();
      if (isTop) return this.top();
      const sv = shownV(), plots = find(st.run, st.pt, sv);
      const hasLp = !!logpOf(st.run, st.pt, st.v), isLp = sv !== st.v;
      $("vname").textContent = st.v;
      $("crumbs").textContent = `${ptl(st.pt)} · ${categoryOf(st.run, st.pt, st.v)}${isLp ? " · log pressure" : ""}`;
      // the switch shows only for a variable with both versions in this plot type
      $("lpseg").hidden = !hasLp;
      $("lpseg").innerHTML = hasLp ? [["0", "Linear p"], ["1", "Log p"]].map(([k, t]) => `<button data-lp="${k}" aria-pressed="${(k === "1") === isLp}">${t}</button>`).join("") : "";
      // every season this plot type uses, so a missing one reads as missing
      const all = varSeasons(st.run, st.pt, plots);
      $("seas").innerHTML = all.length > 1 ? all.map(s => `<button data-s="${esc(s)}" aria-pressed="${s === st.s}" ${plots[s] ? "" : `disabled title="${esc("No " + s + " plot of this variable")}"`}>${esc(s)}</button>`).join("") : "";
      // the multi-case view switch shows only for a plot with other views
      const pl = plots[st.s], mvs = viewsOf(pl), mv = shownView(pl);
      $("mvseg").hidden = mvs.length < 2;
      $("mvseg").innerHTML = mvs.length > 1 ? mvs.map(([k, t]) => `<button data-mv="${k}" aria-pressed="${k === mv}">${t}</button>`).join("") : "";
      $("img").src = viewImg(pl); $("img").alt = `${sv} ${st.s} ${st.pt}${mv === "rows" ? "" : " " + mv}`;
      this.mosChanged();
      // every plot of the same variable: other plot types, levels and names
      const rel = relatedPlots(st.run, st.pt, st.v);
      const cells = rel.map(({ pt, v }) => {
        const f = find(st.run, pt, v);
        const s = f[st.s] ? st.s : seasonOrder(Object.keys(f))[0];
        const here = pt === st.pt && v === sv;
        return `<button class="thumb" data-p="${esc(pt)}" data-v="${esc(v)}" data-s="${esc(s)}" aria-current="${here}" title="${esc(ptl(pt) + " · " + v + " · " + s)}"><div class="ph">${thumbImg(f[s], pt + " " + v)}</div><div class="cap"><b>${esc(ptl(pt))}</b><span>${esc(v === sv ? s : v + " · " + s)}</span></div></button>`;
      });
      $("striph").textContent = `Related plots of ${[...baseVars(st.run, st.v)].join(", ")} (${cells.length})`;
      $("strip").innerHTML = cells.join("");
    },
    side() {
      const terms = filterTerms($("q").value);
      if (terms.length) return this.search(terms);
      if (st.pt === "Tables") { $("groups").innerHTML = `<div class="hint">Tables have no variable list. Type in the filter to find a variable's plots.</div>`; return; }
      // categories, each holding its variables; all start expanded.  Moving to
      // a variable some other way (arrow keys, a related plot, the sidebar)
      // opens its category again if it was closed, so the highlighted name shows.
      const catDetails = (cat, items) => `<details class="grp" data-c="${esc(cat)}" ${CLOSED_CATS.has(cat) ? "" : "open"}><summary><span class="l">${esc(cat)}</span><span class="n">${items.length}</span></summary>
          <div class="vars">${items.join("")}</div></details>`;
      if (st.pt === TOP) {
        // the favourites by category; a name in several favourite plot types
        // gets one button per plot type, labelled with it
        const cats = new Map();
        for (const { pt, vars } of faveGroups(st.run)) for (const v of vars) {
          const cat = categoryOf(st.run, pt, v) || "No category yet";
          (cats.get(cat) || cats.set(cat, []).get(cat)).push({ pt, v });
        }
        $("groups").innerHTML = `<div class="hint srch"><span>Your favourite plots (<code>fave_plots</code>), by category</span></div>` + [...cats].map(([cat, list]) =>
          catDetails(cat, list.map(({ pt, v }) => `<button data-v="${esc(v)}" data-p="${esc(pt)}" title="${esc(v + " · " + ptl(pt))}"><span class="vn">${esc(v)}</span><span class="pt">${esc(ptl(pt))}</span></button>`))).join("");
        return;
      }
      if (this.reveal) { const c = categoryOf(st.run, st.pt, st.v); if (c) CLOSED_CATS.delete(c); this.reveal = false; }
      $("groups").innerHTML = [...idx().tree[st.pt]].map(([cat, c]) =>
        catDetails(cat, [...c.keys()].filter(v => !linOf(st.run, st.pt, v)).map(v => `<button data-v="${esc(v)}" aria-current="${v === st.v}">${esc(v)}</button>`))).join("");
      $("groups").querySelector('details[open] [aria-current="true"]')?.scrollIntoView({ block: "nearest" });
    },
    // with filter text: matching variables from every plot type, grouped by plot type
    search(terms) {
      const termLabel = t => (t[0] === "=" ? `exactly <b>${esc(t.slice(1))}</b>` : `<b>${esc(t)}</b>`);
      let total = 0;
      const html = idx().ptypes.map(pt => {
        const vs = varsOf(st.run, pt).filter(v => matchesAny(v, terms));
        if (!vs.length) return "";
        total += vs.length;
        const here = pt === st.pt;
        return `<details class="grp${here ? " here" : ""}" open><summary><span class="l">${esc(ptl(pt))}</span><span class="n">${vs.length}</span></summary>
          <div class="vars">${vs.map(v => `<button data-v="${esc(v)}" data-p="${esc(pt)}" aria-current="${here && v === shownV()}" title="${esc(categoryOf(st.run, pt, v) || "")}">${esc(v)}</button>`).join("")}</div></details>`;
      }).join("");
      $("groups").innerHTML = total
        ? `<div class="hint srch">${total} plot${total === 1 ? "" : "s"} matching ${terms.map(termLabel).join(" or ")} in all plot types</div>` + html
        : `<div class="hint">No variable in any plot type matches ${terms.map(termLabel).join(" or ")}.</div>`;
      $("groups").querySelector('[aria-current="true"]')?.scrollIntoView({ block: "nearest" });
    },
    tables() {
      const tv = $("tableview"); tv.innerHTML = "";
      // ADF writes a table per case, a test minus baseline comparison per
      // test case (with a "diff" column) and, with several test cases, a
      // comparison of all of them.  The comparisons come first: all cases,
      // then each case's; only the first is open, the others are collapsed.
      const kind = t => (/^case[ _]comparison$/i.test(t.name) ? (t.columns.includes("diff") ? 1 : 0) : 2);
      const short = n => (n.length > 24 ? n.split(".").pop() : n);
      const base = idx().run.base?.name;
      const label = (t, k) => k === 0 ? "Case comparison: all cases"
        : k === 1 ? `Case comparison: ${t.case ? short(t.case) : "test"} minus baseline`
        : t.name + (t.name === base ? " (baseline)" : "");
      const list = idx().run.tables.map((t, i) => ({ t, i, k: kind(t) })).sort((a, b) => a.k - b.k || a.i - b.i);
      list.forEach(({ t, k }, n) => {
        const d = document.createElement("details");
        d.className = "tsec tbl";
        d.open = n === 0 && (k < 2 || list.length === 1);
        d.innerHTML = `<summary><h2>${esc(label(t, k))}</h2><span class="n">${t.rows.length} row${t.rows.length === 1 ? "" : "s"}</span></summary>`;
        d.append(table(t));
        tv.append(d);
      });
      const n = document.createElement("p"); n.className = "hint";
      n.textContent = "Click a table's name to show or hide it, a column header to sort.";
      tv.append(n);
    },
    // Top plots tab: one collapsible section per favourite plot type
    topSeasons() { return seasonOrder(new Set(faveGroups(st.run).flatMap(g => ptypeSeasons(st.run, g.pt)))); },
    top() {
      const groups = faveGroups(st.run), ss = this.topSeasons();
      if (!ss.includes(st.s)) st.s = ss.includes("ANN") ? "ANN" : ss[0];
      saveHash();
      document.documentElement.style.setProperty("--tw", store.get("tw", "260") + "px");
      this.shown = [];
      const secs = groups.map(({ pt, vars }) => {
        const cards = vars.map(v => {
          const f = find(st.run, pt, v), s = f[st.s] ? st.s : seasonOrder(Object.keys(f))[0], p = f[s], i = this.shown.length;
          this.shown.push({ plot: p, title: v, sub: `${ptl(pt)} · ${s}`, pt, v });
          return `<div class="tcard"><button class="thumb" data-i="${i}" title="Full screen"><div class="ph">${thumbImg(p, v + " " + s)}</div><div class="cap"><b>${esc(v)}</b><span>${esc(s)}</span></div></button>
            <button class="mos" data-m="${i}" aria-pressed="${inMos(p)}" title="Add to the mosaic, or take it out">${inMos(p) ? "✓" : "+"}</button></div>`;
        });
        return `<details class="tsec" data-t="${esc(pt)}" ${OPEN_TOP.has(pt) ? "open" : ""}><summary><h2>${esc(ptl(pt))}</h2><span class="n">${cards.length} plot${cards.length === 1 ? "" : "s"}</span><button class="btn tsec-go" data-go="${esc(pt)}" title="Open this plot type in Explorer">Open ${esc(ptl(pt))} →</button></summary>
          <div class="ga-grid">${cards.join("")}</div></details>`;
      });
      $("topview").innerHTML = `<div class="row">
          <button class="btn sidetoggle" data-act="side">Variables</button>
          <div class="vt"><h1>Top plots</h1><div class="crumbs">Your favourites, chosen in the ADF config file (<code>fave_plots</code>)</div></div>
          <div class="sp"></div>
          ${ss.length > 1 ? `<div class="seg" role="group" aria-label="Season">${ss.map(s => `<button data-ts="${esc(s)}" aria-pressed="${s === st.s}">${esc(s)}</button>`).join("")}</div>` : ""}
          <button class="btn" data-act="open">Expand all</button>
          <button class="btn" data-act="close">Collapse all</button>
          <button class="btn" data-act="addall"></button>
        </div>
        ${secs.join("")}
        <p class="hint">Click a plot type to show its plots. Click a plot for full screen, a name on the left to open it in Explorer, <span class="kbd">+</span> to add it to the mosaic. <span class="kbd">←</span> <span class="kbd">→</span> change season. Plots without the chosen season show the one they have.</p>`;
      this.mosChanged();
    },
    // true when every plot the Top plots tab shows is already in the mosaic
    allInMos() { return !!this.shown?.length && this.shown.every(it => inMos(it.plot)); },
    topClick(e) {
      const t = e.target;
      const ts = t.closest("[data-ts]")?.dataset.ts;
      if (ts) { st.s = ts; return this.top(); }
      const go = t.closest("[data-go]")?.dataset.go;
      if (go) { e.preventDefault(); st.pt = go; fixPlot(true); return this.draw(); }
      const act = t.closest("[data-act]")?.dataset.act;
      if (act === "side") return $("side").classList.toggle("collapsed");
      if (act === "open" || act === "close") {
        $("topview").querySelectorAll("details.tsec").forEach(d => { d.open = act === "open"; if (d.open) OPEN_TOP.add(d.dataset.t); else OPEN_TOP.delete(d.dataset.t); });
        return;
      }
      // one button: adds every plot shown here, or, once they all are in, takes them all out
      if (act === "addall") {
        if (this.allInMos()) { const out = new Set(this.shown.map(it => it.plot.img)); MOS = MOS.filter(i => !out.has(i)); }
        else for (const it of this.shown) if (!inMos(it.plot)) MOS.push(it.plot.img);
        mosSave(); return this.mosChanged();
      }
      const m = t.closest("[data-m]");
      if (m) { mosToggle(this.shown[+m.dataset.m].plot); return this.mosChanged(); }
      const b = t.closest("[data-i]");
      if (b) lightbox(this.shown, +b.dataset.i);
    },
    // the mosaic button follows the plot on screen
    mosChanged() {
      if (st.pt === TOP) {
        $("topview").querySelectorAll("[data-m]").forEach(b => { const on = inMos(this.shown[+b.dataset.m].plot); b.setAttribute("aria-pressed", on); b.textContent = on ? "✓" : "+"; });
        const all = this.allInMos(), b = $("topview").querySelector('[data-act="addall"]');
        if (b) {
          b.textContent = all ? "Remove all from mosaic" : "Add all to mosaic";
          b.title = all ? "Take every plot shown here out of the mosaic" : "Add every plot shown here to the mosaic";
          b.setAttribute("aria-pressed", all);
        }
        return;
      }
      const p = st.pt !== "Tables" && find(st.run, st.pt, shownV())?.[st.s];
      if (!p || !$("mosbtn")) return;
      const on = inMos(p);
      $("mosbtn").textContent = on ? "In mosaic ✓" : "+ Mosaic";
      $("mosbtn").setAttribute("aria-pressed", on);
    },
    key(e) {
      if (e.key === "/") { $("q").focus(); return true; }
      if (e.key === "m" && st.pt !== "Tables" && st.pt !== TOP) { $("mosbtn").click(); return true; }
      if (e.key === "]" || e.key === "[") {
        const p = exTabs();
        st.pt = p[(p.indexOf(st.pt) + (e.key === "]" ? 1 : -1) + p.length) % p.length]; fixPlot(true); this.draw(); return true;
      }
      if (st.pt === TOP && (e.key === "ArrowRight" || e.key === "ArrowLeft")) {
        const ss = this.topSeasons();
        if (ss.length < 2) return false;
        st.s = ss[(ss.indexOf(st.s) + (e.key === "ArrowRight" ? 1 : -1) + ss.length) % ss.length]; this.top(); return true;
      }
      if (st.pt === "Tables" || st.pt === TOP) return false;
      if (e.key === "l") {
        if (!logpOf(st.run, st.pt, st.v)) return false;
        setLp(!st.lp); fixPlot(true); this.draw(); return true;
      }
      if (e.key === "v") {
        const mvs = viewsOf(find(st.run, st.pt, shownV())?.[st.s]).map(([k]) => k);
        if (mvs.length < 2) return false;
        setMv(mvs[(mvs.indexOf(shownView(find(st.run, st.pt, shownV())[st.s])) + 1) % mvs.length]); this.draw(); return true;
      }
      if (e.key === "ArrowDown" || e.key === "j") this.step(1);
      else if (e.key === "ArrowUp" || e.key === "k") this.step(-1);
      else if (e.key === "ArrowRight" || e.key === "ArrowLeft") {
        const ss = seasonOrder(Object.keys(find(st.run, st.pt, shownV())));
        st.s = ss[(ss.indexOf(st.s) + (e.key === "ArrowRight" ? 1 : -1) + ss.length) % ss.length]; this.draw();
      } else return false;
      return true;
    },
  };

  // ======================= Gallery =======================
  const gallery = {
    render(el) {
      fixPlot(false);
      if (!st.pt) return noPlots(el);
      const tw = store.get("tw", "240");
      document.documentElement.style.setProperty("--tw", tw + "px");
      el.innerHTML = `<div class="wrap ga">
        <div class="ga-controls">
          <div class="tabs" id="tabs" role="tablist"></div>
          <div class="row">
            <div class="seg" id="seas" role="group" aria-label="Season"></div>
            <input type="search" id="q" placeholder="Filter variables" aria-label="Filter variables">
            <div class="sp"></div>
            <label class="size" for="tw">Thumbnail size <input type="range" id="tw" min="160" max="480" step="20" value="${tw}"></label>
            <span class="hint" id="count"></span>
          </div>
          <div class="jump" id="jump"></div>
        </div>
        <div id="body"></div>
        <p class="hint">Click a plot to open it full screen; <span class="kbd">←</span> <span class="kbd">→</span> step through every plot shown here.</p></div>`;
      $("tw").oninput = () => { document.documentElement.style.setProperty("--tw", $("tw").value + "px"); store.set("tw", $("tw").value); };
      $("tabs").onclick = e => { const p = e.target.closest("[data-p]")?.dataset.p; if (p) { st.pt = p; this.fixSeason(); this.draw(); } };
      $("seas").onclick = e => { const s = e.target.dataset.s; if (s) { st.s = s; this.draw(); } };
      $("q").oninput = () => this.draw();
      $("jump").onclick = e => { const t = e.target.dataset.to; if (t) { e.preventDefault(); $(t).scrollIntoView({ behavior: "smooth" }); } };
      $("body").onclick = e => { const b = e.target.closest("[data-i]"); if (b) lightbox(this.shown, +b.dataset.i); };
      this.fixSeason(); this.draw();
    },
    fixSeason() {
      const ss = allSeasons(st.run, st.pt);
      if (st.s !== "all" && !ss.includes(st.s)) st.s = ss.length > 1 ? ss[0] : "all";
    },
    draw() {
      saveHash();
      $("tabs").innerHTML = idx().ptypes.map(p => `<button class="tab" role="tab" aria-selected="${p === st.pt}" data-p="${esc(p)}">${esc(ptl(p))}<span class="n">${varsOf(st.run, p).length}</span></button>`).join("");
      const ss = allSeasons(st.run, st.pt);
      $("seas").innerHTML = (ss.length > 1 ? ss : []).map(s => `<button data-s="${esc(s)}" aria-pressed="${s === st.s}">${esc(s)}</button>`).join("")
        + `<button data-s="all" aria-pressed="${st.s === "all"}" style="font-family:var(--font)">All seasons</button>`;
      const q = $("q").value.trim().toLowerCase();
      this.shown = [];
      const secs = [], jumps = [];
      let ci = 0;
      for (const [cat, c] of idx().tree[st.pt]) {
        const cards = [];
        for (const [v, seas] of c) {
          if (q && !v.toLowerCase().includes(q)) continue;
          for (const s of st.s === "all" ? seasonOrder(Object.keys(seas)) : [st.s]) {
            const p = seas[s];
            if (!p) { cards.push(`<div><div class="missing">${esc(v)} · no ${esc(s)} plot</div></div>`); continue; }
            cards.push(`<button class="thumb" data-i="${this.shown.length}"><div class="ph">${thumbImg(p, v + " " + s)}</div><div class="cap"><b>${esc(v)}</b><span>${esc(s)}</span></div></button>`);
            this.shown.push({ plot: p, title: v, sub: `${ptl(st.pt)} · ${s} · ${cat}` });
          }
        }
        if (!cards.length) continue;
        const id = "c" + ci++;
        jumps.push(`<a href="#" data-to="${id}">${esc(cat)}</a>`);
        secs.push(`<section><h2 id="${id}">${esc(cat)}<span class="n">${cards.length} plot${cards.length === 1 ? "" : "s"}</span></h2><div class="ga-grid">${cards.join("")}</div></section>`);
      }
      $("jump").innerHTML = jumps.length > 1 ? jumps.join("") : "";
      $("body").innerHTML = secs.join("") || `<div class="empty">No variable matches “${esc(q)}”.</div>`;
      $("count").textContent = `${this.shown.length} plot${this.shown.length === 1 ? "" : "s"}`;
    },
  };

  // ======================= Grid =======================
  const grid = {
    seasonal: () => idx().ptypes.filter(p => ptypeSeasons(st.run, p).length > 1),
    render(el) {
      fixPlot(false);
      if (!st.pt) return noPlots(el);
      if (!this.seasonal().length) st.m = "ptype";
      const cw = store.get("cw", "180");
      document.documentElement.style.setProperty("--cw", cw + "px");
      el.innerHTML = `<div class="wrap">
        <div class="row">
          <div class="seg" id="mode" role="group" aria-label="Layout">
            <button data-m="season" style="font-family:var(--font)">Variables × seasons</button>
            <button data-m="ptype" style="font-family:var(--font)">Variables × plot types</button>
          </div>
          <label id="pick-l" class="size" for="pick"></label><select id="pick"></select>
          <input type="search" id="q" placeholder="Filter variables" aria-label="Filter variables">
          <div class="sp"></div>
          <label class="size" for="cw">Cell size <input type="range" id="cw" min="110" max="360" step="10" value="${cw}"></label>
        </div>
        <div class="mx" id="mx"></div>
        <p class="hint">Each row is one variable. Dashed cells are plots this run did not make. Click a cell for full screen; <span class="kbd">←</span> <span class="kbd">→</span> walk along the row.</p></div>`;
      $("cw").oninput = () => { document.documentElement.style.setProperty("--cw", $("cw").value + "px"); store.set("cw", $("cw").value); };
      $("mode").onclick = e => { const m = e.target.dataset.m; if (m && (m === "ptype" || this.seasonal().length)) { st.m = m; this.draw(); } };
      $("pick").onchange = () => { if (st.m === "season") st.pt = $("pick").value; else st.s = $("pick").value; this.draw(); };
      $("q").oninput = () => this.draw();
      $("mx").onclick = e => { const b = e.target.closest("[data-r]"); if (b) lightbox(this.rows[+b.dataset.r], +b.dataset.i); };
      this.draw();
    },
    draw() {
      if (st.m === "season" && !this.seasonal().includes(st.pt)) st.pt = this.seasonal()[0];
      if (st.m === "ptype" && !SEASONS.includes(st.s)) st.s = "ANN";
      saveHash();
      $("mode").querySelectorAll("button").forEach(b => b.setAttribute("aria-pressed", b.dataset.m === st.m));
      const q = $("q").value.trim().toLowerCase();
      let cols, groups;
      if (st.m === "season") {
        $("pick-l").textContent = "Plot type";
        $("pick").innerHTML = this.seasonal().map(p => `<option value="${esc(p)}" ${p === st.pt ? "selected" : ""}>${esc(ptl(p))}</option>`).join("");
        cols = ptypeSeasons(st.run, st.pt);
        groups = [...idx().tree[st.pt]].map(([cat, c]) => [cat, [...c.keys()]]);
      } else {
        $("pick-l").textContent = "Season";
        $("pick").innerHTML = SEASONS.map(s => `<option ${s === st.s ? "selected" : ""}>${s}</option>`).join("");
        cols = idx().ptypes;
        const g = new Map();
        for (const [v, cat] of idx().vars) (g.get(cat) || g.set(cat, []).get(cat)).push(v);
        groups = [...g];
      }
      // plot types without seasons (time series, regions) show their single plot in every season
      const cell = v => st.m === "season"
        ? (s => find(st.run, st.pt, v)?.[s])
        : (pt => { const f = find(st.run, pt, v); if (!f) return null; const k = Object.keys(f); return f[st.s] || (k.length === 1 ? f[k[0]] : null); });
      this.rows = [];
      let html = `<table><thead><tr><th>${esc(st.m === "season" ? ptl(st.pt) : st.s)}</th>${cols.map(c => `<th>${esc(st.m === "season" ? c : ptl(c))}</th>`).join("")}</tr></thead><tbody>`;
      for (const [cat, vs] of groups) {
        const keep = vs.filter(v => !q || v.toLowerCase().includes(q));
        if (!keep.length) continue;
        html += `<tr class="cat"><th>${esc(cat)}</th>${cols.map(() => "<td></td>").join("")}</tr>`;
        for (const v of keep) {
          const get = cell(v), r = this.rows.length, items = [];
          html += `<tr><th>${esc(v)}</th>` + cols.map(c => {
            const p = get(c);
            if (!p) return `<td class="cell"><div class="missing">none</div></td>`;
            items.push({ plot: p, title: v, sub: st.m === "season" ? `${ptl(st.pt)} · ${c}` : `${ptl(c)} · ${p.season}` });
            return `<td class="cell"><button class="thumb" data-r="${r}" data-i="${items.length - 1}" title="${esc(v + " · " + c)}"><div class="ph">${thumbImg(p, v + " " + c)}</div></button></td>`;
          }).join("") + `</tr>`;
          this.rows.push(items);
        }
      }
      $("mx").innerHTML = html + `</tbody></table>`;
    },
  };

  // ======================= Compare =======================
  const KEYS = ["run", "pt", "v", "s"];
  const compare = {
    presets() {
      // from "All cases", the presets start from the first test case
      const r0 = st.run === MULTI ? (TEST_IDS.find(id => id !== MULTI && IDX[id].ptypes.length) || st.run) : st.run;
      const out = [], sp = IDX[r0].ptypes.filter(p => ptypeSeasons(r0, p).length > 1);
      const firstVar = pt => varsOf(r0, pt)[0];
      if (D.runs.length > 1) {
        const other = TEST_IDS.find(id => id !== r0 && id !== MULTI && IDX[id].ptypes.length) || RUN_IDS.find(id => id !== r0 && IDX[id].ptypes.length);
        const pt = sp.find(p => IDX[other]?.tree[p]) || IDX[r0].ptypes[0];
        const v = varsOf(r0, pt).find(x => find(other, pt, x)) || firstVar(pt);
        if (other && pt) out.push({ n: "This case vs another case", a: [r0, pt, v, "ANN"], b: [other, pt, v, "ANN"], lv: true, ls: true, m: "side" });
      }
      if (sp.length) {
        const v = firstVar(sp[0]);
        out.push({ n: "Winter vs summer", a: [r0, sp[0], v, "DJF"], b: [r0, sp[0], v, "JJA"], lv: true, ls: false, m: "side" });
      }
      const two = sp.filter(p => find(r0, p, firstVar(sp[0])));
      if (two.length > 1) out.push({ n: "Two plot types", a: [r0, two[0], firstVar(sp[0]), "ANN"], b: [r0, two[1], firstVar(sp[0]), "ANN"], lv: true, ls: true, m: "side" });
      return out;
    },
    apply(p) {
      this.A = Object.fromEntries(KEYS.map((k, i) => [k, p.a[i]]));
      this.B = Object.fromEntries(KEYS.map((k, i) => [k, p.b[i]]));
      st.lv = p.lv; st.ls = p.ls; st.cm = p.m;
    },
    render(el) {
      if (!idx().ptypes.length) return noPlots(el);
      const pre = this.presets();
      if (st.a && st.b && !this.A) {
        this.A = Object.fromEntries(KEYS.map((k, i) => [k, st.a.split("|")[i]]));
        this.B = Object.fromEntries(KEYS.map((k, i) => [k, st.b.split("|")[i]]));
      } else if (!this.A) {
        if (pre.length) this.apply(pre[0]);
        else { const pt = idx().ptypes[0], v = varsOf(st.run, pt)[0]; this.apply({ a: [st.run, pt, v, ""], b: [st.run, pt, v, ""], lv: true, ls: true, m: "side" }); }
      }
      el.innerHTML = `<div class="wrap">
        ${pre.length ? `<div class="row"><span class="label">Try</span><div class="presets" id="presets">${pre.map((p, i) => `<button class="btn" data-i="${i}">${esc(p.n)}</button>`).join("")}</div></div>` : ""}
        <div class="row">
          <div class="seg" id="mode" role="group" aria-label="View">
            <button data-m="side" style="font-family:var(--font)">Side by side</button>
            <button data-m="swipe" style="font-family:var(--font)">Swipe</button>
            <button data-m="blink" style="font-family:var(--font)">Blink</button>
          </div>
          <button class="btn" id="lockv">Same variable</button>
          <button class="btn" id="locks">Same season</button>
          <button class="btn" id="swap">Swap A and B</button>
          <div class="sp"></div>
          <span class="hint"><span class="kbd">←</span> <span class="kbd">→</span> season · <span class="kbd">↑</span> <span class="kbd">↓</span> variable · <span class="kbd">Space</span> flip in blink</span>
        </div>
        <div class="panes" id="panes"></div>
        <div class="stage" id="stage" hidden></div></div>`;
      if (pre.length) $("presets").onclick = e => { const i = e.target.dataset.i; if (i !== undefined) { this.apply(pre[+i]); this.draw(); } };
      $("mode").onclick = e => { const m = e.target.dataset.m; if (m) { st.cm = m; this.draw(); } };
      $("lockv").onclick = () => { st.lv = !st.lv; if (st.lv) this.B.v = this.A.v; this.draw(); };
      $("locks").onclick = () => { st.ls = !st.ls; if (st.ls) this.B.s = this.A.s; this.draw(); };
      $("swap").onclick = () => { [this.A, this.B] = [this.B, this.A]; this.draw(); };
      $("panes").onchange = e => { const k = e.target.dataset.k; if (k) this.set(e.target.closest("[data-pane]").dataset.pane, k, e.target.value); };
      $("panes").onclick = e => {
        if (e.target.tagName !== "IMG") return;
        const items = [["A", this.A], ["B", this.B]].map(([n, p]) => ({ n, p, plot: this.plotOf(p) })).filter(x => x.plot)
          .map(x => ({ plot: x.plot, title: `${x.n}: ${x.p.v}`, sub: `${IDX[x.p.run].run.label} · ${ptl(x.p.pt)} · ${x.p.s}` }));
        lightbox(items, e.target.closest("[data-pane]").dataset.pane === "A" ? 0 : items.length - 1);
      };
      this.draw();
    },
    fixPane(p) {
      if (!RUN_IDS.includes(p.run)) p.run = st.run;
      if (!IDX[p.run].ptypes.includes(p.pt)) p.pt = IDX[p.run].ptypes[0];
      // keep the asked-for variable even when this pane lacks it, so the gap shows
      if (!p.v) p.v = varsOf(p.run, p.pt)[0];
      const ss = Object.keys(find(p.run, p.pt, p.v) || {});
      if (ss.length && !ss.includes(p.s) && (!p.s || ptypeSeasons(p.run, p.pt).length < 2 || !ss.some(k => SEASONS.includes(k)))) p.s = seasonOrder(ss)[0];
    },
    plotOf: p => find(p.run, p.pt, p.v)?.[p.s] || null,
    set(id, k, val) {
      const p = this[id], o = this[id === "A" ? "B" : "A"];
      p[k] = val;
      if (k === "v" && st.lv) o.v = val;
      if (k === "s" && st.ls) o.s = val;
      this.draw();
    },
    pane(id, p) {
      const vs = varsOf(p.run, p.pt);
      const seas = varSeasons(p.run, p.pt, find(p.run, p.pt, p.v));
      const opt = (list, cur, lab = x => x) => (list.includes(cur) ? list : [cur, ...list]).map(x => `<option value="${esc(x)}" ${x === cur ? "selected" : ""}>${esc(lab(x))}</option>`).join("");
      const pl = this.plotOf(p);
      return `<div class="pane" data-pane="${id}">
        <div class="sel"><span class="who ${id.toLowerCase()}">${id}</span>
          ${D.runs.length > 1 ? `<select data-k="run" aria-label="Case ${id}">${D.runs.map(r => `<option value="${esc(r.id)}" ${r.id === p.run ? "selected" : ""}>${esc(r.label)}</option>`).join("")}</select>` : `<span class="desc">${esc(IDX[p.run].run.label)}</span>`}</div>
        <div class="sel">
          <select data-k="pt" aria-label="Plot type ${id}">${opt(IDX[p.run].ptypes, p.pt, ptl)}</select>
          <select data-k="v" aria-label="Variable ${id}">${opt(vs, p.v)}</select>
          <select data-k="s" aria-label="Season ${id}">${opt(seas, p.s)}</select>
        </div>
        ${pl ? `<img class="plot" src="${esc(pl.img)}" alt="${esc(p.v + " " + p.s)}" style="cursor:zoom-in" ${st.cm === "side" ? "" : "hidden"}>`
             : `<div class="missing">No ${esc(ptl(p.pt))} plot of ${esc(p.v)} for ${esc(p.s)} in this case</div>`}
      </div>`;
    },
    draw() {
      this.fixPane(this.A); this.fixPane(this.B);
      st.a = KEYS.map(k => this.A[k]).join("|"); st.b = KEYS.map(k => this.B[k]).join("|");
      saveHash();
      paintHeader(this.A.run);
      $("mode").querySelectorAll("button").forEach(b => b.setAttribute("aria-pressed", b.dataset.m === st.cm));
      $("lockv").setAttribute("aria-pressed", st.lv); $("locks").setAttribute("aria-pressed", st.ls);
      $("panes").innerHTML = this.pane("A", this.A) + this.pane("B", this.B);
      clearInterval(this.timer); this.flip = null;
      const a = this.plotOf(this.A), b = this.plotOf(this.B), sg = $("stage");
      sg.hidden = st.cm === "side";
      if (st.cm === "side") return;
      if (!a || !b) { sg.innerHTML = `<div class="missing">Pick two plots that both exist to use ${st.cm}.</div>`; return; }
      if (st.cm === "swipe") {
        sg.innerHTML = `<div class="stack" id="stack"><img class="plot" src="${esc(b.img)}" alt="B">
          <img class="plot top" id="topimg" src="${esc(a.img)}" alt="A"><div class="bar" id="bar"></div>
          <span class="who a tagA">A</span><span class="who b tagB">B</span></div>
          <input type="range" class="swipe" id="swipe" min="0" max="100" value="${this.wipe ?? 50}" aria-label="Swipe position">
          <p class="hint" style="justify-content:center">Drag the plot or the slider. A is left of the line, B right. Works best when both plots share a layout.</p>`;
        const setW = w => { this.wipe = w; $("topimg").style.clipPath = `inset(0 ${100 - w}% 0 0)`; $("bar").style.left = w + "%"; $("swipe").value = w; };
        setW(this.wipe ?? 50);
        $("swipe").oninput = e => setW(+e.target.value);
        const stack = $("stack");
        const drag = e => { const r = stack.getBoundingClientRect(); setW(Math.max(0, Math.min(100, (e.clientX - r.left) / r.width * 100))); };
        stack.onpointerdown = e => { stack.setPointerCapture(e.pointerId); drag(e); stack.onpointermove = drag; };
        stack.onpointerup = () => { stack.onpointermove = null; };
      } else {
        let on = "A";
        sg.innerHTML = `<div class="stack"><img class="plot" id="bimg" src="${esc(a.img)}" alt="blink"></div>
          <div class="row" style="justify-content:center;margin-top:8px"><span id="bwho"></span>
            <button class="btn" id="bplay">Pause</button><button class="btn" id="bflip">Flip (Space)</button>
            <label class="size" for="bspd">Speed <input type="range" id="bspd" min="300" max="2000" step="100" value="${store.get("blink", "800")}"></label></div>`;
        new Image().src = b.img;
        const label = () => { $("bwho").innerHTML = `Showing <span class="who ${on.toLowerCase()}">${on}</span>`; };
        this.flip = () => { on = on === "A" ? "B" : "A"; $("bimg").src = (on === "A" ? a : b).img; label(); };
        label();
        let playing = !matchMedia("(prefers-reduced-motion: reduce)").matches;
        const start = () => { clearInterval(this.timer); this.timer = setInterval(this.flip, +$("bspd").value); };
        $("bplay").textContent = playing ? "Pause" : "Play";
        if (playing) start();
        $("bflip").onclick = this.flip;
        $("bplay").onclick = () => { playing = !playing; $("bplay").textContent = playing ? "Pause" : "Play"; if (playing) start(); else clearInterval(this.timer); };
        $("bspd").oninput = () => { store.set("blink", $("bspd").value); if (playing) start(); };
      }
    },
    key(e) {
      if (e.key === " " && st.cm === "blink" && this.flip) { this.flip(); return true; }
      if (e.key === "ArrowRight" || e.key === "ArrowLeft") {
        const ss = seasonOrder(Object.keys(find(this.A.run, this.A.pt, this.A.v) || {}));
        if (ss.length < 2) return false;
        const nx = ss[(ss.indexOf(this.A.s) + (e.key === "ArrowRight" ? 1 : -1) + ss.length) % ss.length];
        const d = SEASONS.indexOf(nx) - SEASONS.indexOf(this.A.s);
        this.A.s = nx;
        if (st.ls) this.B.s = nx;
        else { const sb = SEASONS.indexOf(this.B.s); if (sb >= 0 && d) this.B.s = SEASONS[(sb + d + 5) % 5]; }
        this.draw(); return true;
      }
      if (e.key === "ArrowDown" || e.key === "ArrowUp") {
        const vs = varsOf(this.A.run, this.A.pt), i = vs.indexOf(this.A.v);
        const nv = vs[(i + (e.key === "ArrowDown" ? 1 : -1) + vs.length) % vs.length];
        this.A.v = nv; if (st.lv) this.B.v = nv; this.draw(); return true;
      }
      return false;
    },
    leave() { clearInterval(this.timer); this.flip = null; },
  };

  // ======================= Mosaic =======================
  // Plots collected from any view; downloaded as a zip of the full-size PNGs
  // or drawn into one PNG.  Both read the image files back, which browsers
  // only allow when the site is served over http(s), not opened from disk.
  const CRC_T = (() => { const t = new Uint32Array(256); for (let n = 0; n < 256; n++) { let c = n; for (let k = 0; k < 8; k++) c = c & 1 ? 0xedb88320 ^ (c >>> 1) : c >>> 1; t[n] = c >>> 0; } return t; })();
  const crc32 = u8 => { let c = 0xffffffff; for (let i = 0; i < u8.length; i++) c = CRC_T[(c ^ u8[i]) & 255] ^ (c >>> 8); return (c ^ 0xffffffff) >>> 0; };
  // a "stored" (uncompressed) zip: PNGs are already compressed
  function makeZip(files) {
    const enc = new TextEncoder(), d = new Date(), parts = [], cen = [];
    const time = (d.getHours() << 11) | (d.getMinutes() << 5) | (d.getSeconds() >> 1);
    const date = ((d.getFullYear() - 1980) << 9) | ((d.getMonth() + 1) << 5) | d.getDate();
    let off = 0, cenSize = 0;
    for (const f of files) {
      const name = enc.encode(f.name), crc = crc32(f.data), n = f.data.length;
      const lh = new DataView(new ArrayBuffer(30));
      [[0, 0x04034b50, 4], [4, 20, 2], [6, 0x0800, 2], [8, 0, 2], [10, time, 2], [12, date, 2], [14, crc, 4], [18, n, 4], [22, n, 4], [26, name.length, 2], [28, 0, 2]]
        .forEach(([o, v, w]) => (w === 4 ? lh.setUint32(o, v, true) : lh.setUint16(o, v, true)));
      const ch = new DataView(new ArrayBuffer(46));
      [[0, 0x02014b50, 4], [4, 20, 2], [6, 20, 2], [8, 0x0800, 2], [10, 0, 2], [12, time, 2], [14, date, 2], [16, crc, 4], [20, n, 4], [24, n, 4], [28, name.length, 2], [30, 0, 2], [32, 0, 2], [34, 0, 2], [36, 0, 2], [38, 0, 4], [42, off, 4]]
        .forEach(([o, v, w]) => (w === 4 ? ch.setUint32(o, v, true) : ch.setUint16(o, v, true)));
      parts.push(lh, name, f.data); cen.push(ch, name);
      off += 30 + name.length + n; cenSize += 46 + name.length;
    }
    const end = new DataView(new ArrayBuffer(22));
    [[0, 0x06054b50, 4], [4, 0, 2], [6, 0, 2], [8, files.length, 2], [10, files.length, 2], [12, cenSize, 4], [16, off, 4], [20, 0, 2]]
      .forEach(([o, v, w]) => (w === 4 ? end.setUint32(o, v, true) : end.setUint16(o, v, true)));
    return new Blob([...parts, ...cen, end], { type: "application/zip" });
  }
  function download(blob, name) {
    const a = document.createElement("a");
    a.href = URL.createObjectURL(blob); a.download = name;
    document.body.appendChild(a); a.click(); a.remove();
    setTimeout(() => URL.revokeObjectURL(a.href), 60000);
  }
  const fetchBlob = async url => { const r = await fetch(url); if (!r.ok) throw new Error(`${url}: HTTP ${r.status}`); return r.blob(); };
  const stamp = () => { const d = new Date(), z = n => String(n).padStart(2, "0"); return `${d.getFullYear()}${z(d.getMonth() + 1)}${z(d.getDate())}-${z(d.getHours())}${z(d.getMinutes())}`; };
  const FROM_DISK = location.protocol === "file:";

  const mosaic = {
    render(el) {
      const cols = +store.get("mcols", "2"), labels = store.get("mlab", "1") === "1";
      el.innerHTML = `<div class="wrap">
        <div class="row">
          <div class="vt"><h1>Mosaic</h1><div class="crumbs" id="mcount"></div></div>
          <div class="sp"></div>
          <label class="size" for="mcols">Columns <input type="range" id="mcols" min="1" max="6" step="1" value="${cols}"> <b id="mcolsn">${cols}</b></label>
          <label class="size" for="mlab"><input type="checkbox" id="mlab" ${labels ? "checked" : ""}> Labels</label>
          <button class="btn" id="mzip">Download zip</button>
          <button class="btn primary" id="mpng">Save as one image</button>
          <button class="btn" id="mclear">Clear</button>
        </div>
        ${FROM_DISK ? `<p class="hint warnline">This page was opened from disk, so the downloads will not work: browsers do not let a page read its own image files back unless it is served from a web server. Picking and arranging plots still works.</p>` : ""}
        <p class="hint" id="mstatus" role="status"></p>
        <div class="mos-grid" id="mgrid"></div></div>`;
      $("mcols").oninput = () => { store.set("mcols", $("mcols").value); $("mcolsn").textContent = $("mcols").value; this.draw(); };
      $("mlab").onchange = () => { store.set("mlab", $("mlab").checked ? "1" : "0"); this.draw(); };
      $("mclear").onclick = () => { if (MOS.length) { this.undo = MOS; MOS = []; mosSave(); this.draw(); this.status(`Cleared. <button class="btn" id="mundo">Undo</button>`); $("mundo").onclick = () => { MOS = this.undo; mosSave(); this.draw(); this.status(""); }; } };
      $("mzip").onclick = () => this.zip();
      $("mpng").onclick = () => this.png();
      $("mgrid").onclick = e => {
        const b = e.target.closest("[data-a]");
        if (b) {
          const i = +b.dataset.i, a = b.dataset.a;
          if (a === "x") MOS.splice(i, 1);
          else { const j = i + (a === "l" ? -1 : 1); if (j < 0 || j >= MOS.length) return; [MOS[i], MOS[j]] = [MOS[j], MOS[i]]; }
          mosSave(); this.draw(); return;
        }
        const im = e.target.closest("[data-k]");
        if (im) lightbox(MOS.map(img => ({ plot: IMG[img].plot, title: IMG[img].plot.var, sub: mosLabel(img) })), +im.dataset.k);
      };
      saveHash(); this.draw();
    },
    status(html) { $("mstatus").innerHTML = html; },
    draw() {
      const cols = +store.get("mcols", "2"), labels = store.get("mlab", "1") === "1";
      $("mcount").textContent = MOS.length ? `${MOS.length} plot${MOS.length === 1 ? "" : "s"}, in order` : "";
      $("mzip").disabled = $("mpng").disabled = $("mclear").disabled = !MOS.length;
      $("mgrid").style.setProperty("--mc", cols);
      $("mgrid").innerHTML = MOS.length ? MOS.map((img, i) => `<figure class="mos-item">
          <img class="plot" loading="lazy" src="${esc(img)}" alt="${esc(mosLabel(img))}" data-k="${i}">
          ${labels ? `<figcaption>${esc(mosLabel(img))}</figcaption>` : ""}
          <div class="mos-ctl"><button class="btn" data-a="l" data-i="${i}" ${i ? "" : "disabled"} aria-label="Move earlier">←</button><button class="btn" data-a="r" data-i="${i}" ${i < MOS.length - 1 ? "" : "disabled"} aria-label="Move later">→</button><button class="btn" data-a="x" data-i="${i}" aria-label="Remove">Remove</button></div>
        </figure>`).join("")
        : `<div class="empty">No plots in the mosaic yet. Use <b>+ Mosaic</b> next to a plot in Explorer, in full screen (or press <span class="kbd">m</span>), or <b>+</b> on a card in the Top plots tab.</div>`;
    },
    async zip() {
      const btn = $("mzip"); btn.disabled = true;
      try {
        const files = [], used = new Set();
        for (const [i, img] of MOS.entries()) {
          this.status(`Reading plot ${i + 1} of ${MOS.length}…`);
          const data = new Uint8Array(await (await fetchBlob(img)).arrayBuffer());
          let name = `${String(i + 1).padStart(2, "0")}_${caseShort(IMG[img].run)}_${img.split("/").pop()}`.replace(/[^\w.-]+/g, "_");
          while (used.has(name)) name = "x" + name;
          used.add(name); files.push({ name, data });
        }
        download(makeZip(files), `adf_mosaic_${stamp()}.zip`);
        this.status(`Saved ${files.length} plots as a zip.`);
      } catch (err) {
        this.status(`Could not read the plots${FROM_DISK ? " (the page was opened from disk)" : ""}: ${esc(err.message)}`);
      } finally { btn.disabled = false; }
    },
    async png() {
      const btn = $("mpng"); btn.disabled = true;
      try {
        const cols = Math.min(+store.get("mcols", "2"), MOS.length), labels = store.get("mlab", "1") === "1";
        const bmps = [];
        for (const [i, img] of MOS.entries()) {
          this.status(`Reading plot ${i + 1} of ${MOS.length}…`);
          bmps.push(await createImageBitmap(await fetchBlob(img)));
        }
        // every plot is scaled to one cell width; a row is as tall as its tallest plot
        const PAD = 16, LAB = labels ? 34 : 0, MAXW = 6000, MAXH = 30000;
        let cw = Math.min(Math.max(...bmps.map(b => b.width)), Math.floor((MAXW - PAD) / cols) - PAD);
        const rowsH = w => { const hs = []; bmps.forEach((b, i) => { const r = Math.floor(i / cols); hs[r] = Math.max(hs[r] || 0, b.height * w / b.width); }); return hs; };
        let hs = rowsH(cw), H = PAD + hs.reduce((a, h) => a + h + LAB + PAD, 0);
        if (H > MAXH) { cw = Math.floor(cw * (MAXH - PAD) / H); hs = rowsH(cw); H = PAD + hs.reduce((a, h) => a + h + LAB + PAD, 0); }
        const cv = document.createElement("canvas");
        cv.width = PAD + cols * (cw + PAD); cv.height = Math.ceil(H);
        const g = cv.getContext("2d");
        g.fillStyle = "#fff"; g.fillRect(0, 0, cv.width, cv.height);
        g.fillStyle = "#111"; g.font = "20px 'IBM Plex Sans', system-ui, sans-serif"; g.textBaseline = "top";
        let y = PAD;
        hs.forEach((h, r) => {
          for (let c = 0; c < cols; c++) {
            const i = r * cols + c; if (i >= bmps.length) break;
            const b = bmps[i], x = PAD + c * (cw + PAD), bh = b.height * cw / b.width;
            g.drawImage(b, x, y, cw, bh);
            if (labels) g.fillText(mosLabel(MOS[i]), x, y + h + 8, cw);
          }
          y += h + LAB + PAD;
        });
        this.status("Drawing the image…");
        const blob = await new Promise((res, rej) => cv.toBlob(b => (b ? res(b) : rej(new Error("the image is too large to save"))), "image/png"));
        download(blob, `adf_mosaic_${stamp()}.png`);
        this.status(`Saved one ${cv.width} × ${cv.height} image of ${bmps.length} plots.`);
      } catch (err) {
        this.status(`Could not make the image${FROM_DISK ? " (the page was opened from disk)" : ""}: ${esc(err.message)}`);
      } finally { btn.disabled = false; }
    },
  };

  // ======================= Home (landing page) =======================
  // What this ADF run compared, then a way into every part of the site.
  // A multi-case site lists every test case; picking one (here or in the
  // header's Test dropdown) shows that case's plot types.
  const home = {
    render(el) {
      saveHash();
      const r = idx().run, tests = TEST_IDS.filter(id => id !== MULTI);
      const plural = (n, w) => `${n} ${w}${n === 1 ? "" : "s"}`;
      const yrs = c => (c.years ? `<span class="yr">${esc(c.years)}</span>` : "");
      // one card per test case (buttons on a multi-case site), then the baseline
      const caseCard = id => {
        const t = IDX[id].run.test, pick = TEST_IDS.length > 1;
        return `<${pick ? `button data-run="${esc(id)}" aria-current="${id === st.run}"` : "div"} class="hcase test">
          <span class="tag">Test</span><span class="nm">${esc(t.name)}</span>${yrs(t)}</${pick ? "button" : "div"}>`;
      };
      const base = r.base;
      const isObs = /^obs/i.test(base.name);
      const cards = [
        ...(RUN_IDS.includes(MULTI) ? [`<button data-run="${MULTI}" aria-current="${st.run === MULTI}" class="hcase all"><span class="tag">All</span><span class="nm">All cases together</span></button>`] : []),
        ...tests.map(caseCard),
        `<div class="hcase base"><span class="tag">Base</span><span class="nm">${esc(isObs ? "Observations / reanalysis" : base.name)}</span>${yrs(base)}</div>`,
      ];
      // a plot type's card shows its first plot, in ANN when it has one
      const ptCard = pt => {
        const f = find(st.run, pt, varsOf(st.run, pt)[0]) || {};
        const p = f.ANN || f[seasonOrder(Object.keys(f))[0]];
        const nv = varsOf(st.run, pt).length, nc = idx().tree[pt].size;
        return `<button class="thumb hpt" data-go="${esc(pt)}" title="Open ${esc(ptl(pt))} in Explorer"><div class="ph">${p ? thumbImg(p, ptl(pt)) : ""}</div>
          <div class="cap"><b>${esc(ptl(pt))}</b><span>${plural(nv, "variable")}${nc > 1 ? ` · ${nc} categories` : ""}</span></div></button>`;
      };
      const faves = faveGroups(st.run), nFave = faves.reduce((a, g) => a + g.vars.length, 0);
      const nTab = r.tables.length;
      el.innerHTML = `<div class="wrap home">
        <section class="hero">
          <div class="hero-txt">
            <div class="label">AMWG Diagnostics Framework</div>
            <h1>${esc(D.title)}</h1>
            <p class="lede">${tests.length > 1 ? `${tests.length} test cases compared with ` : "A test case compared with "}${isObs ? "observations" : "a baseline case"}.
              ${r.id === MULTI ? "Showing the plots of all cases together." : ""}
              ${plural(r.plots.length, "plot")} in ${plural(idx().ptypes.length, "plot type")}${nTab ? `, ${plural(nTab, "table")}` : ""}.</p>
          </div>
          <a class="logo" href="https://www.cgd.ucar.edu" target="_blank" rel="noopener" title="Climate and Global Dynamics Laboratory, NCAR">
            <img src="app/NCAR.gif" alt="NCAR, National Center for Atmospheric Research, Boulder, Colorado">
            <span>Climate &amp; Global Dynamics Laboratory</span></a>
        </section>
        <section><h2 class="label">Cases</h2><div class="hcases">${cards.join("")}</div></section>
        ${faves.length ? `<section><button class="htop" data-go="${esc(TOP)}">
            <span class="star" aria-hidden="true">★</span>
            <span><b>Top plots</b><span>${plural(nFave, "favourite plot")} in ${plural(faves.length, "plot type")}, chosen with <code>fave_plots</code></span></span>
            <span class="go" aria-hidden="true">→</span></button></section>` : ""}
        <section><h2 class="label">Plot types${TEST_IDS.length > 1 ? ` · ${esc(r.label)}` : ""}</h2>
          ${idx().ptypes.length || nTab
            ? `<div class="hpts">${idx().ptypes.map(ptCard).join("")}${nTab ? `<button class="thumb hpt tbl" data-go="Tables" title="Open the tables"><div class="ph"><span aria-hidden="true">▦</span></div><div class="cap"><b>Tables</b><span>${plural(nTab, "table")}</span></div></button>` : ""}</div>`
            : `<div class="empty">This case has no plots or tables.</div>`}
        </section>
        <section><h2 class="label">More</h2><div class="row">
          ${VIEWS.filter(([k]) => k !== "explorer").map(([k, n]) => `<button class="btn" data-view="${k}">${n}</button>`).join("")}
          ${D.links.map(l => `<a class="btn" href="${esc(l.url)}">${esc(l.name)}</a>`).join("")}
        </div></section>
      </div>`;
      el.querySelector(".home").onclick = e => {
        const t = e.target;
        const run = t.closest("[data-run]")?.dataset.run;
        if (run) { st.run = run; return route(); }
        const go = t.closest("[data-go]")?.dataset.go;
        if (go) { st.view = "explorer"; st.pt = go; return route(); }
        const v = t.closest("[data-view]")?.dataset.view;
        if (v) { st.view = v; route(); }
      };
    },
  };

  // ======================= Run info =======================
  const info = {
    render(el) {
      const r = idx().run;
      el.innerHTML = `<div class="wrap"><div class="info">${r.run_info || '<p class="hint">No run information was written for this run.</p>'}</div></div>`;
      saveHash();
    },
  };

  // ---------- routing ----------
  const VIEW = { home, explorer, gallery, grid, compare, mosaic, info };
  let current = null;
  function route() {
    if (!okView(st.view)) st.view = HOME;
    current?.leave?.();
    current = VIEW[st.view];
    paintHeader(st.run);
    current.render($("view"));
  }
  document.addEventListener("keydown", e => {
    if (document.querySelector(".lb") || e.metaKey || e.ctrlKey || e.altKey) return;
    if (e.target.matches("input, select, textarea")) { if (e.key === "Escape") e.target.blur(); return; }
    if (current?.key && current.key(e)) e.preventDefault();
  });
  header();
  route();
})();
