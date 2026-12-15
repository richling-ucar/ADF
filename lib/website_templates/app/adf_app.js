/* ADF website app.
   Reads window.ADF_DATA (app/manifest.js, written by lib/adf_web_app.py) and
   draws one of five views: Explorer, Gallery, Grid, Compare and Run info.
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
  // The Test dropdown lists the test cases first and "All cases" last.
  const MULTI = "multi-case";
  const TEST_IDS = [...RUN_IDS.filter(id => id !== MULTI), ...RUN_IDS.filter(id => id === MULTI)];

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
  function allSeasons(runId, ptype) {
    const s = new Set();
    for (const c of IDX[runId]?.tree[ptype]?.values() || []) for (const v of c.values()) Object.keys(v).forEach(k => s.add(k));
    return seasonOrder(s);
  }
  function varsOf(runId, ptype) {
    const t = IDX[runId]?.tree[ptype];
    return t ? [...t.values()].flatMap(c => [...c.keys()]) : [];
  }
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

  // ---------- state in the address bar ----------
  const H = Object.fromEntries(new URLSearchParams(location.hash.slice(1)));
  // Views not shown in the menu for now; their code stays so they can come back.
  const HIDDEN_VIEWS = ["gallery", "grid"];
  const okView = v => ["explorer", "gallery", "grid", "compare", "info"].includes(v) && !HIDDEN_VIEWS.includes(v);
  const st = {
    view: okView(H.view) ? H.view : okView(store.get("view", "")) ? store.get("view", "") : "explorer",
    run: RUN_IDS.includes(H.run) ? H.run : TEST_IDS[0],
    pt: H.pt, v: H.v, s: H.s, m: H.m || "season",
    a: H.a, b: H.b, cm: H.cm || "side", lv: H.lv !== "0", ls: H.ls !== "0",
  };
  function saveHash() {
    const keep = { view: st.view, run: st.run };
    if (["explorer", "gallery", "grid"].includes(st.view)) Object.assign(keep, { pt: st.pt, v: st.v, s: st.s });
    if (st.view === "grid") keep.m = st.m;
    if (st.view === "compare") Object.assign(keep, { a: st.a, b: st.b, cm: st.cm, lv: st.lv ? 1 : 0, ls: st.ls ? 1 : 0 });
    const q = new URLSearchParams(Object.entries(keep).filter(([, v]) => v !== undefined && v !== null && v !== ""));
    history.replaceState(null, "", "#" + q.toString());
  }

  // ---------- theme ----------
  const applyTheme = t => t === "system" ? document.documentElement.removeAttribute("data-theme") : document.documentElement.setAttribute("data-theme", t);
  applyTheme(store.get("theme", "system"));

  // ---------- header ----------
  const VIEWS = [["explorer", "Explorer"], ["gallery", "Gallery"], ["grid", "Grid"], ["compare", "Compare"], ["info", "Run info"]]
    .filter(([k]) => !HIDDEN_VIEWS.includes(k));
  function header() {
    const el = $("hdr");
    el.className = "hdr";
    document.title = D.title;
    el.innerHTML = `
      <a class="brand" href="#" id="home"><b>ADF</b><span class="ti">${esc(D.title)}</span></a>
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
    $("nav").onclick = e => { const v = e.target.dataset.view; if (v) { st.view = v; store.set("view", v); route(); } };
    $("home").onclick = e => { e.preventDefault(); st.view = "explorer"; route(); };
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

  // ---------- full-screen viewer ----------
  // items: [{plot, title, sub}]
  function lightbox(items, i) {
    if (!items.length) return;
    let k = i;
    const lb = document.createElement("div");
    lb.className = "lb"; lb.setAttribute("role", "dialog"); lb.setAttribute("aria-modal", "true");
    lb.innerHTML = `
      <div class="lb-top"><div class="t" id="lbt"></div><div class="sp"></div>
        <span style="font-size:12px;color:#9fb0c3" id="lbn"></span>
        <a class="lbbtn" id="lbfull" target="_blank" rel="noopener">Open image</a>
        <button id="lbx" aria-label="Close">Close (Esc)</button></div>
      <div class="lb-stage"><button class="lb-prev" aria-label="Previous">&#8249;</button>
        <img id="lbimg" alt=""><button class="lb-next" aria-label="Next">&#8250;</button></div>
      <div class="lb-strip" id="lbs">${items.map((it, j) => `<img loading="lazy" data-j="${j}" src="${esc(it.plot.thumb)}" data-full="${esc(it.plot.img)}" alt="${esc(it.title)}">`).join("")}</div>`;
    document.body.appendChild(lb);
    document.documentElement.classList.add("lb-open");
    const show = () => {
      const it = items[k];
      $("lbimg").src = it.plot.img; $("lbimg").alt = it.title;
      $("lbt").innerHTML = `${esc(it.title)}<small>${esc(it.sub || "")}</small>`;
      $("lbn").textContent = `${k + 1} / ${items.length}`;
      $("lbfull").href = it.plot.img;
      lb.querySelectorAll("#lbs img").forEach(im => im.classList.toggle("on", +im.dataset.j === k));
      lb.querySelector(`#lbs img[data-j="${k}"]`)?.scrollIntoView({ block: "nearest", inline: "center" });
      if (items[k + 1]) new Image().src = items[k + 1].plot.img;
    };
    const go = d => { k = (k + d + items.length) % items.length; show(); };
    const close = () => { lb.remove(); document.documentElement.classList.remove("lb-open"); document.removeEventListener("keydown", key, true); };
    const key = e => {
      if (e.key === "Escape") close();
      else if (e.key === "ArrowRight") go(1);
      else if (e.key === "ArrowLeft") go(-1);
      else return;
      e.preventDefault(); e.stopPropagation();
    };
    lb.querySelector(".lb-prev").onclick = () => go(-1);
    lb.querySelector(".lb-next").onclick = () => go(1);
    $("lbx").onclick = close;
    $("lbs").onclick = e => { if (e.target.dataset.j) { k = +e.target.dataset.j; show(); } };
    lb.querySelector(".lb-stage").onclick = e => { if (e.target.classList.contains("lb-stage")) close(); };
    // the wheel steps through the plots instead of scrolling anything
    let wheelAt = 0;
    lb.querySelector(".lb-stage").addEventListener("wheel", e => {
      e.preventDefault();
      const now = Date.now();
      if (now - wheelAt > 250 && Math.abs(e.deltaY) > 4) { wheelAt = now; go(e.deltaY > 0 ? 1 : -1); }
    }, { passive: false });
    document.addEventListener("keydown", key, true);
    show();
  }

  // ---------- sortable table ----------
  function table(t) {
    const num = s => (/^-?\d+(\.\d+)?(e[-+]?\d+)?$/i.test(String(s).trim()) ? parseFloat(s) : null);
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
          const v = num(c), cls = j === diffCol && v ? (v > 0 ? "pos" : "neg") : "";
          return `<td class="${cls}">${esc(c)}</td>`;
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
  function fixPlot(allowTables) {
    const pts = [...idx().ptypes, ...(allowTables && idx().run.tables.length ? ["Tables"] : [])];
    if (!pts.includes(st.pt)) st.pt = pts[0];
    if (!st.pt || st.pt === "Tables") return;
    const vl = varsOf(st.run, st.pt);
    if (!vl.includes(st.v)) st.v = vl[0];
    const seas = seasonOrder(Object.keys(find(st.run, st.pt, st.v)));
    if (!seas.includes(st.s)) st.s = seas[0];
  }
  const noPlots = el => { el.innerHTML = `<div class="wrap"><div class="empty">This run has no plots${idx().run.tables.length ? ". Its tables are under Explorer." : "."}</div></div>`; };

  // ======================= Explorer =======================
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
              <div class="seg" id="seas" role="group" aria-label="Season"></div>
              <button class="btn" id="prev" title="Previous variable (↑)">↑ Prev</button>
              <button class="btn" id="next" title="Next variable (↓)">↓ Next</button>
            </div>
            <div class="viewer" style="margin-top:12px"><img id="img" alt="" class="plot"></div>
            <div class="hint" style="margin-top:8px">
              <span><span class="kbd">↑</span> <span class="kbd">↓</span> variable</span>
              <span><span class="kbd">←</span> <span class="kbd">→</span> season</span>
              <span><span class="kbd">[</span> <span class="kbd">]</span> plot type</span>
              <span><span class="kbd">/</span> filter</span>
              <span>click the plot for full screen; the address bar links to this exact plot</span>
            </div>
            <section style="margin-top:14px"><h2 class="label" style="margin:6px 0 8px" id="striph">Related plots</h2><div class="strip" id="strip"></div></section>
          </div>
          <div id="tableview" style="display:flex;flex-direction:column;gap:10px" hidden></div>
        </div></div>`;
      $("tabs").onclick = e => { const p = e.target.closest("[data-p]")?.dataset.p; if (p) { st.pt = p; fixPlot(true); this.draw(); } };
      $("seas").onclick = e => { const s = e.target.dataset.s; if (s && !e.target.disabled) { st.s = s; this.draw(); } };
      // data-p is set on search results, which can be in another plot type
      $("groups").onclick = e => {
        const v = e.target.dataset.v; if (!v) return;
        if (e.target.dataset.p) st.pt = e.target.dataset.p;
        st.v = v; fixPlot(true); this.draw();
      };
      $("groups").addEventListener("toggle", e => {
        const d = e.target; if (!d.dataset?.c) return;
        const o = JSON.parse(store.get("closed", "{}")); o[d.dataset.c] = !d.open; store.set("closed", JSON.stringify(o));
      }, true);
      $("strip").onclick = e => { const b = e.target.closest("[data-p]"); if (b) { st.pt = b.dataset.p; st.v = b.dataset.v; st.s = b.dataset.s; fixPlot(true); this.draw(); } };
      $("q").oninput = () => this.side();
      $("sidebtn").onclick = () => $("side").classList.toggle("collapsed");
      $("prev").onclick = () => this.step(-1); $("next").onclick = () => this.step(1);
      $("img").onclick = () => {
        const plots = find(st.run, st.pt, st.v), ss = seasonOrder(Object.keys(plots));
        lightbox(ss.map(s => ({ plot: plots[s], title: st.v, sub: `${ptl(st.pt)} · ${s}` })), ss.indexOf(st.s));
      };
      this.draw();
    },
    step(d) {
      const vl = varsOf(st.run, st.pt), i = vl.indexOf(st.v);
      st.v = vl[(i + d + vl.length) % vl.length]; fixPlot(true); this.draw();
    },
    draw() {
      saveHash();
      const pts = [...idx().ptypes, ...(idx().run.tables.length ? ["Tables"] : [])];
      $("tabs").innerHTML = pts.map(p => {
        const has = p === "Tables" || find(st.run, p, st.v);
        const n = p === "Tables" ? idx().run.tables.length : varsOf(st.run, p).length;
        return `<button class="tab ${has ? "" : "dim"}" role="tab" aria-selected="${p === st.pt}" data-p="${esc(p)}" title="${has ? "" : esc("No " + ptl(p) + " plot of this variable")}">${esc(ptl(p))}<span class="n">${n}</span></button>`;
      }).join("");
      const isT = st.pt === "Tables";
      $("plotview").hidden = isT; $("tableview").hidden = !isT;
      this.side();
      if (isT) return this.tables();
      const plots = find(st.run, st.pt, st.v);
      $("vname").textContent = st.v;
      $("crumbs").textContent = `${ptl(st.pt)} · ${categoryOf(st.run, st.pt, st.v)}`;
      // every season this plot type uses, so a missing one reads as missing
      const all = seasonOrder(new Set([...ptypeSeasons(st.run, st.pt), ...Object.keys(plots)]));
      $("seas").innerHTML = all.length > 1 ? all.map(s => `<button data-s="${esc(s)}" aria-pressed="${s === st.s}" ${plots[s] ? "" : `disabled title="${esc("No " + s + " plot of this variable")}"`}>${esc(s)}</button>`).join("") : "";
      $("img").src = plots[st.s].img; $("img").alt = `${st.v} ${st.s} ${st.pt}`;
      // every plot of the same variable: other plot types, levels and names
      const rel = relatedPlots(st.run, st.pt, st.v);
      const cells = rel.map(({ pt, v }) => {
        const f = find(st.run, pt, v);
        const s = f[st.s] ? st.s : seasonOrder(Object.keys(f))[0];
        const here = pt === st.pt && v === st.v;
        return `<button class="thumb" data-p="${esc(pt)}" data-v="${esc(v)}" data-s="${esc(s)}" aria-current="${here}" title="${esc(ptl(pt) + " · " + v + " · " + s)}"><div class="ph">${thumbImg(f[s], pt + " " + v)}</div><div class="cap"><b>${esc(ptl(pt))}</b><span>${esc(v === st.v ? s : v + " · " + s)}</span></div></button>`;
      });
      $("striph").textContent = `Related plots of ${[...baseVars(st.run, st.v)].join(", ")} (${cells.length})`;
      $("strip").innerHTML = cells.join("");
    },
    side() {
      const terms = filterTerms($("q").value);
      if (terms.length) return this.search(terms);
      if (st.pt === "Tables") { $("groups").innerHTML = `<div class="hint">Tables have no variable list. Type in the filter to find a variable's plots.</div>`; return; }
      const closed = JSON.parse(store.get("closed", "{}"));
      $("groups").innerHTML = [...idx().tree[st.pt]].map(([cat, c]) => {
        const vs = [...c.keys()];
        const open = !closed[cat] || vs.includes(st.v);
        return `<details class="grp" data-c="${esc(cat)}" ${open ? "open" : ""}><summary><span class="l">${esc(cat)}</span><span class="n">${vs.length}</span></summary>
          <div class="vars">${vs.map(v => `<button data-v="${esc(v)}" aria-current="${v === st.v}">${esc(v)}</button>`).join("")}</div></details>`;
      }).join("");
      $("groups").querySelector('[aria-current="true"]')?.scrollIntoView({ block: "nearest" });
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
          <div class="vars">${vs.map(v => `<button data-v="${esc(v)}" data-p="${esc(pt)}" aria-current="${here && v === st.v}" title="${esc(categoryOf(st.run, pt, v) || "")}">${esc(v)}</button>`).join("")}</div></details>`;
      }).join("");
      $("groups").innerHTML = total
        ? `<div class="hint srch">${total} plot${total === 1 ? "" : "s"} matching ${terms.map(termLabel).join(" or ")} in all plot types</div>` + html
        : `<div class="hint">No variable in any plot type matches ${terms.map(termLabel).join(" or ")}.</div>`;
      $("groups").querySelector('[aria-current="true"]')?.scrollIntoView({ block: "nearest" });
    },
    tables() {
      const tv = $("tableview"); tv.innerHTML = "";
      for (const t of idx().run.tables) {
        const h = document.createElement("h2"); h.className = "label"; h.style.margin = "8px 0 0";
        h.textContent = t.name === "Case Comparison" ? "Case comparison (test minus baseline)" : t.name;
        tv.append(h, table(t));
      }
      const n = document.createElement("p"); n.className = "hint"; n.textContent = "Click a column header to sort.";
      tv.append(n);
    },
    key(e) {
      if (e.key === "/") { $("q").focus(); return true; }
      if (e.key === "]" || e.key === "[") {
        const p = [...idx().ptypes, ...(idx().run.tables.length ? ["Tables"] : [])];
        st.pt = p[(p.indexOf(st.pt) + (e.key === "]" ? 1 : -1) + p.length) % p.length]; fixPlot(true); this.draw(); return true;
      }
      if (st.pt === "Tables") return false;
      if (e.key === "ArrowDown" || e.key === "j") this.step(1);
      else if (e.key === "ArrowUp" || e.key === "k") this.step(-1);
      else if (e.key === "ArrowRight" || e.key === "ArrowLeft") {
        const ss = seasonOrder(Object.keys(find(st.run, st.pt, st.v)));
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
      const out = [], r0 = st.run, sp = idx().ptypes.filter(p => ptypeSeasons(r0, p).length > 1);
      const firstVar = pt => varsOf(r0, pt)[0];
      if (D.runs.length > 1) {
        const other = TEST_IDS.find(id => id !== r0 && id !== MULTI && IDX[id].ptypes.length) || RUN_IDS.find(id => id !== r0 && IDX[id].ptypes.length);
        const pt = sp.find(p => IDX[other]?.tree[p]) || idx().ptypes[0];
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
      if (ss.length && !ss.includes(p.s) && (!p.s || ptypeSeasons(p.run, p.pt).length < 2)) p.s = seasonOrder(ss)[0];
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
      const seas = seasonOrder(new Set([...ptypeSeasons(p.run, p.pt), ...Object.keys(find(p.run, p.pt, p.v) || {})]));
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

  // ======================= Run info =======================
  const info = {
    render(el) {
      const r = idx().run;
      el.innerHTML = `<div class="wrap"><div class="info">${r.run_info || '<p class="hint">No run information was written for this run.</p>'}</div></div>`;
      saveHash();
    },
  };

  // ---------- routing ----------
  const VIEW = { explorer, gallery, grid, compare, info };
  let current = null;
  function route() {
    if (!okView(st.view)) st.view = "explorer";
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
