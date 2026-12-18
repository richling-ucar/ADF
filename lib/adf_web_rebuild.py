"""
Rebuild the modern ADF website from an existing classic website.

An ADF website already holds everything the modern site needs: the plots
in ``assets/`` and, in its HTML pages, the plot type, category, variable
and season of each one.  This module reads that back, so the modern site
can be made for old runs without re-running the ADF or having the model
data.  It only needs the Python standard library (plus Pillow for
thumbnails, see :mod:`adf_web_app`, and PyYAML to link vector plots to
their components).

Used by the ``run_adf_web.py`` command-line tool.
"""

import re
import shutil
from html.parser import HTMLParser
from pathlib import Path

import adf_web_app

SEASONS = ["ANN", "DJF", "MAM", "JJA", "SON"]

#: Variable defaults read for the related-plot mapping when none is given.
DEFAULTS_FILE = Path(__file__).parent / "adf_variable_defaults.yaml"

#: Name the classic home page is kept under once the modern one replaces it.
CLASSIC_INDEX = "index_classic.html"


def built_by_adf(website_dir):
    """
    Return True if ADF itself wrote this website in the modern style.

    ADF run with ``website_style: modern`` writes ``app/manifest.js`` from
    the plots it registered, with categories, years and tables that the
    classic pages do not hold.  Rebuilding such a site from its pages
    would replace that manifest with a poorer one, so it is left alone.
    A site this module built from a classic one also has
    ``app/manifest.js``, but keeps its classic home page as
    :data:`CLASSIC_INDEX`, so it can be rebuilt again.

    Parameters
    ----------
    website_dir : str or pathlib.Path
        Website directory.

    Returns
    -------
    bool
        True when the site has ``app/manifest.js`` but no
        :data:`CLASSIC_INDEX`.
    """
    website_dir = Path(website_dir)
    return (website_dir / "app" / "manifest.js").is_file() and not (
        website_dir / CLASSIC_INDEX
    ).is_file()


class _Tokens(HTMLParser):
    """
    Flatten an HTML page into the few things the classic pages encode.

    ``items`` is an ordered list of ``(kind, value, extra)``:
    ``("h1"|"h2"|"h3", text, None)``, ``("a", href, (text, in_grid_item))``
    and ``("img", src, alt)``.  ``tables`` holds every
    ``<table class="dataframe">`` as a list of rows of cell strings.
    """

    def __init__(self):
        super().__init__(convert_charrefs=True)
        self.items = []
        self.tables = []
        self._heading = None
        self._link = None
        self._div_classes = []
        self._table = None
        self._cell = None

    def handle_starttag(self, tag, attrs):
        attrs = dict(attrs)
        if tag == "div":
            self._div_classes.append(attrs.get("class") or "")
        elif tag in ("h1", "h2", "h3"):
            self._heading = [tag, ""]
        elif tag == "a" and attrs.get("href"):
            in_grid = bool(self._div_classes) and self._div_classes[-1] == "grid-item"
            self._link = [attrs["href"], "", in_grid]
        elif tag == "img" and attrs.get("src"):
            self.items.append(("img", attrs["src"], attrs.get("alt", "")))
        elif tag == "table" and "dataframe" in (attrs.get("class") or ""):
            self._table = []
        elif tag == "tr" and self._table is not None:
            self._table.append([])
        elif tag in ("td", "th") and self._table is not None:
            self._cell = ""

    def handle_endtag(self, tag):
        if tag == "div" and self._div_classes:
            self._div_classes.pop()
        elif tag in ("h1", "h2", "h3") and self._heading and self._heading[0] == tag:
            self.items.append((tag, " ".join(self._heading[1].split()), None))
            self._heading = None
        elif tag == "a" and self._link:
            href, text, in_grid = self._link
            self.items.append(("a", href, (" ".join(text.split()), in_grid)))
            self._link = None
        elif tag in ("td", "th") and self._cell is not None:
            if self._table:
                self._table[-1].append(" ".join(self._cell.split()))
            self._cell = None
        elif tag == "table" and self._table is not None:
            self.tables.append([row for row in self._table if row])
            self._table = None

    def handle_data(self, data):
        if self._heading:
            self._heading[1] += data
        if self._link:
            self._link[1] += data
        if self._cell is not None:
            self._cell += data


def _parse(path):
    """Return the :class:`_Tokens` of one HTML file."""
    tok = _Tokens()
    with open(path, encoding="utf-8", errors="replace") as fil:
        tok.feed(fil.read())
    return tok


def read_header(website_dir):
    """
    Read the title and the test/baseline cases from a classic home page.

    Parameters
    ----------
    website_dir : pathlib.Path
        Classic website directory.

    Returns
    -------
    tuple
        ``(title, test, base, ptypes)`` where ``test`` and ``base`` are
        ``{"name", "years"}`` dicts and ``ptypes`` the plot types in the
        order the home page lists them.
    """
    index = website_dir / CLASSIC_INDEX
    if not index.is_file():
        index = website_dir / "index.html"
    test = {"name": website_dir.parent.name, "years": ""}
    base = {"name": "", "years": ""}
    title, ptypes = "ADF Diagnostics", []
    if not index.is_file():
        return title, test, base, ptypes
    tok = _parse(index)
    heads = [v for k, v, _ in tok.items if k == "h1"]
    if heads:
        title = heads[0]
    # h2 run: "Test Case:", name, "- years: ...", "Baseline Case:", name, "- years: ..."
    h2 = [v for k, v, _ in tok.items if k == "h2"]
    for i, text in enumerate(h2):
        target = test if text.startswith("Test Case") else base
        if text.startswith(("Test Case", "Baseline Case")) and i + 1 < len(h2):
            target["name"] = h2[i + 1]
            if i + 2 < len(h2) and "years" in h2[i + 2]:
                target["years"] = h2[i + 2].split("years:", 1)[-1].strip()
    for kind, href, _ in tok.items:
        mtch = re.search(r"mean_diag_(.+)\.html$", href) if kind == "a" else None
        if mtch and mtch.group(1) not in ptypes:
            ptypes.append(mtch.group(1))
    return title, test, base, ptypes


def _asset_of(page_dir, tok):
    """Return the plot image a classic plot page shows, or None."""
    for kind, src, _ in tok.items:
        if kind == "img" and not src.endswith(".gif"):
            return (page_dir / src).resolve()
    return None


def read_plots(website_dir, ptypes):
    """
    Read every plot from the classic plot-type pages.

    Parameters
    ----------
    website_dir : pathlib.Path
        Classic website directory.
    ptypes : list of str
        Plot types to read (``html_img/mean_diag_<ptype>.html``, or
        ``multi_case_mean_diag_<ptype>.html`` in a multi-case main website).

    Returns
    -------
    list of dict
        ``{"ptype", "category", "var", "season", "path"}`` with ``path``
        the absolute image path.  Missing pages and images are skipped.
    """
    img_dir = website_dir / "html_img"
    plots, cache = [], {}

    def page(name):
        if name not in cache:
            path = img_dir / name
            cache[name] = _parse(path) if path.is_file() else None
        return cache[name]

    for ptype in ptypes:
        top = page(f"mean_diag_{ptype}.html") or page(
            f"multi_case_mean_diag_{ptype}.html"
        )
        if top is None:
            continue
        category = "No category yet"
        for kind, value, extra in top.items:
            if kind == "h3":
                category = value
                continue
            if kind != "a" or "plot_page_" not in value:
                continue
            var = extra[0].removesuffix("_GlobalMean")
            first = page(Path(value).name)
            if first is None:
                continue
            # season links sit in <div class="grid-item">; extra = (text, in_grid)
            seasons = [
                (extra[0], Path(href).name)
                for k, href, extra in first.items
                if k == "a" and extra[1] and "plot_page_" in href
            ]
            if not seasons:  # one plot, no season links
                seasons = [("plot", Path(value).name)]
            for season, name in seasons:
                tok = page(name)
                asset = _asset_of(img_dir, tok) if tok else None
                if asset and asset.is_file():
                    plots.append(
                        dict(
                            ptype=ptype,
                            category=category,
                            var=var,
                            season=season,
                            path=asset,
                        )
                    )
    return plots


def plots_from_assets(website_dir):
    """
    Fallback when the classic pages are missing: read ``assets/`` file names.

    ADF names plots ``<var>_<season>_<ptype>_<ext>.png``, with
    ``_multi_plot`` added for multi-case plots; names that do not fit that
    pattern are listed under the "Other" plot type.

    Parameters
    ----------
    website_dir : pathlib.Path
        Website directory holding ``assets/``.

    Returns
    -------
    list of dict
        Same form as :func:`read_plots`.
    """
    plots = []
    for path in sorted((website_dir / "assets").glob("*.png")):
        parts = path.stem.removesuffix("_multi_plot").split("_")
        idx = next((i for i, p in enumerate(parts) if p in SEASONS), None)
        if idx and idx + 1 < len(parts):
            var, season = "_".join(parts[:idx]), parts[idx]
            ptype = "_".join(parts[idx + 1 : -1]) or parts[idx + 1]
            var = var.removesuffix("_GlobalMean")
        else:
            var, season, ptype = path.stem, "plot", "Other"
        plots.append(
            dict(
                ptype=ptype,
                category="No category yet",
                var=var,
                season=season,
                path=path.resolve(),
            )
        )
    return plots


def read_tables(website_dir):
    """
    Read the tables of a classic website (``html_table/*_table_*.html``).

    Parameters
    ----------
    website_dir : pathlib.Path
        Classic website directory.

    Returns
    -------
    list of dict
        Manifest table entries (``{"name", "columns", "rows"}``).
    """
    tables = []
    for path in sorted((website_dir / "html_table").glob("*_table_*.html")):
        tok = _parse(path)
        if not tok.tables or len(tok.tables[0]) < 1:
            continue
        rows = tok.tables[0]
        name = re.sub(r"^[a-z]+_table_", "", path.stem)
        tables.append({"name": name, "columns": rows[0], "rows": rows[1:]})
    return tables


def read_run_info(website_dir):
    """Return the run-info HTML ADF wrote (``ADF_run_info_*.md``), or ""."""
    files = sorted(website_dir.glob("ADF_run_info_*.md"))
    if not files:
        return ""
    # ADF writes HTML into this file despite the .md name:
    return files[-1].read_text(encoding="utf-8", errors="replace")


def read_site(website_dir, run_id=None):
    """
    Read one classic website into a manifest run entry.

    Parameters
    ----------
    website_dir : pathlib.Path
        Classic website directory.
    run_id : str, optional
        Run id; defaults to the test case name.

    Returns
    -------
    dict
        Manifest run.  Each plot carries a ``path`` (absolute source image)
        that :func:`build` turns into ``img``/``thumb`` entries.
    """
    title, test, base, ptypes = read_header(website_dir)
    if not ptypes:  # e.g. a multi-case home page, which links cases only
        ptypes = sorted(
            p.stem.removeprefix("mean_diag_")
            for p in (website_dir / "html_img").glob("mean_diag_*.html")
        )
    plots = read_plots(website_dir, ptypes) if ptypes else []
    # Images no page links (e.g. multi-case TaylorDiag plots) are added from
    # their file names; with no pages at all, every plot comes from there.
    # Classic ADF also copies the multi-case plots into the first case's
    # assets/; those belong to the multi-case site only.
    linked = {p["path"] for p in plots}
    multi_site = not plots or any(
        (website_dir / "html_img").glob("multi_case_mean_diag_*.html")
    )
    plots += [
        p
        for p in plots_from_assets(website_dir)
        if p["path"] not in linked
        and (multi_site or not p["path"].stem.endswith("_multi_plot"))
    ]
    for plot in plots:
        if plot["ptype"] not in ptypes:
            ptypes.append(plot["ptype"])
    return {
        "id": run_id or test["name"],
        "label": test["name"],
        "test": test,
        "base": base,
        "ptypes": [p for p in ptypes if p != "Tables"],
        "plots": plots,
        "tables": read_tables(website_dir),
        "run_info": read_run_info(website_dir),
        "_title": title,
    }


def case_sites(website_dir):
    """
    Return the per-case sub-websites of a multi-case ``main_website``.

    Parameters
    ----------
    website_dir : pathlib.Path
        Website directory.

    Returns
    -------
    list of pathlib.Path
        Case websites, in the order the multi-case home page links them;
        empty for a single-case site.

    Notes
    -----
    The home page links each case as ``<case>/index.html``.  Some ADF
    versions copy each case website into ``main_website/<case>/``; others
    leave it beside ``main_website`` as ``diag-plot/<case>/website/``.
    Both layouts are found.
    """
    index = website_dir / CLASSIC_INDEX
    if not index.is_file():
        index = website_dir / "index.html"
    found = []
    if index.is_file():
        for kind, href, _ in _parse(index).items:
            if kind != "a" or not href.rstrip("/").endswith("index.html"):
                continue
            sub = (website_dir / href).parent.resolve()
            # classic ADF also copies the multi-case pages into "multi-case/";
            # those are read from the main website itself
            if sub.name == "multi-case" or sub == website_dir.resolve():
                continue
            if not (sub / "html_img").is_dir():
                # case website left beside main_website, not copied into it
                sub = (website_dir.parent / sub.name / "website").resolve()
            if (sub / "html_img").is_dir() and sub not in found:
                found.append(sub)
    return found


def read_related(defaults_file=None, log=print):
    """
    Return the related-plot mapping from a variable-defaults file.

    Parameters
    ----------
    defaults_file : str or pathlib.Path, optional
        YAML variable-defaults file; defaults to :data:`DEFAULTS_FILE`.
    log : callable, optional
        Where warnings go.

    Returns
    -------
    dict
        See :func:`adf_web_app.related_from_defaults`; empty if the file
        or PyYAML is missing, in which case the site is still built.
    """
    defaults_file = Path(defaults_file or DEFAULTS_FILE)
    try:
        import yaml  # pylint: disable=import-outside-toplevel
    except ImportError:
        log("  WARNING: PyYAML not installed; vector plots are not linked.")
        return {}
    try:
        with open(defaults_file, "r", encoding="utf-8") as dfil:
            var_defaults = yaml.safe_load(dfil)
    except (OSError, yaml.YAMLError) as err:
        log(f"  WARNING: could not read {defaults_file}: {err}")
        return {}
    return adf_web_app.related_from_defaults(var_defaults)


def config_file_of(website_dir):
    """
    Return the config file path an ADF run recorded in its run info, or None.

    Parameters
    ----------
    website_dir : pathlib.Path
        Website directory holding ``ADF_run_info_*.md``.

    Returns
    -------
    pathlib.Path or None
        The "Config file used" path, which may no longer exist.
    """
    mtch = re.search(
        r"Config file used.*?>\s*([^<>]+?\.ya?ml)\s*<",
        read_run_info(Path(website_dir)),
        re.DOTALL,
    )
    return Path(mtch.group(1).strip()) if mtch else None


def read_fave_plots(website_dir, config_file=None, log=print):
    """
    Return the favourite-plots list for a rebuilt website.

    Parameters
    ----------
    website_dir : pathlib.Path
        Website directory, used to find the run's config file when
        ``config_file`` is not given.
    config_file : str or pathlib.Path, optional
        ADF config file whose ``diag_basic_info: fave_plots`` to use.
    log : callable, optional
        Where messages go.

    Returns
    -------
    list of dict
        See :func:`adf_web_app.fave_spec`; empty when there is no config
        file, no PyYAML or no ``fave_plots`` setting.
    """
    path = Path(config_file) if config_file else config_file_of(website_dir)
    if path is None or not path.is_file():
        if config_file:
            log(f"  WARNING: config file {config_file} not found; no Top plots.")
        return []
    try:
        import yaml  # pylint: disable=import-outside-toplevel
    except ImportError:
        log("  WARNING: PyYAML not installed; fave_plots not read.")
        return []
    try:
        with open(path, "r", encoding="utf-8") as cfil:
            config = yaml.safe_load(cfil) or {}
    except (OSError, yaml.YAMLError) as err:
        log(f"  WARNING: could not read {path}: {err}")
        return []
    basic = config.get("diag_basic_info") or {}
    fave, problems = adf_web_app.fave_spec(basic.get("fave_plots"))
    for problem in problems:
        log(f"  WARNING: fave_plots: {problem}; skipped.")
    if fave:
        log(f"  fave_plots from {path}")
    return fave


def build(
    website_dir,
    num_procs=1,
    thumbnails=True,
    log=print,
    defaults_file=None,
    config_file=None,
):
    """
    Write the modern website into an existing classic website directory.

    The classic pages stay in place; the classic home page is kept as
    ``index_classic.html`` and linked from the modern one.

    Parameters
    ----------
    website_dir : str or pathlib.Path
        Classic ``website`` (or multi-case ``main_website``) directory.
    num_procs : int, optional
        Processes used to make thumbnails.
    thumbnails : bool, optional
        Make thumbnails (otherwise the app shows the full plots).
    log : callable, optional
        Where progress messages go.
    defaults_file : str or pathlib.Path, optional
        Variable-defaults YAML whose vector pairs link vector plots to
        their components; defaults to :data:`DEFAULTS_FILE`.
    config_file : str or pathlib.Path, optional
        ADF config file to read ``fave_plots`` from; defaults to the one
        the run recorded in its run info, if it still exists.

    Returns
    -------
    dict
        The manifest that was written.

    Raises
    ------
    ValueError
        If ADF itself wrote the website in the modern style (see
        :func:`built_by_adf`); nothing is written.
    """
    website_dir = Path(website_dir).resolve()
    if built_by_adf(website_dir):
        raise ValueError(
            f"{website_dir} was written by ADF with website_style: modern;"
            " rebuilding it would replace its manifest with a poorer one."
        )
    index = website_dir / "index.html"
    if not (website_dir / "app" / "manifest.js").is_file() and index.is_file():
        # First rebuild: keep the classic home page.
        shutil.copyfile(index, website_dir / CLASSIC_INDEX)

    subs = case_sites(website_dir)
    multi = bool(subs) or website_dir.name == "main_website"
    runs = []
    top = read_site(website_dir, run_id="multi-case" if multi else None)
    if multi:
        top.update(label="All cases", test={"name": "All cases", "years": ""})
    if top["plots"] or top["tables"] or not subs:
        runs.append(top)
    for sub in subs:
        runs.append(read_site(sub))
    title = next((r["_title"] for r in runs if r["_title"]), "ADF Diagnostics")
    if subs and runs and runs[0]["id"] == "multi-case" and len(runs) > 1:
        runs[0]["base"] = runs[1]["base"]

    jobs = []
    for run in runs:
        for plot in run["plots"]:
            src = plot.pop("path")
            plot["img"] = adf_web_app.relpath(src, website_dir)
            # thumbs/ sits next to the image's assets/ folder:
            thumb_dir = src.parent.parent / "thumbs"
            thumb = thumb_dir / f"{src.stem}.jpg"
            plot["thumb"] = adf_web_app.relpath(thumb, website_dir)
            jobs.append((src, thumb))
        run.pop("_title")
        log(
            f"  {run['label']}: {len(run['plots'])} plots,"
            f" {len(run['ptypes'])} plot types, {len(run['tables'])} tables"
        )
    if thumbnails:
        failed = adf_web_app.make_thumbnails(jobs, num_procs)
        if failed:
            log(
                f"  WARNING: {len(failed)} thumbnail(s) could not be made;"
                " the site shows the full plot instead."
            )
    links = []
    if (website_dir / CLASSIC_INDEX).is_file():
        links.append({"name": "Classic website", "url": CLASSIC_INDEX})
    links += [
        {"name": "CESM", "url": "https://www.cesm.ucar.edu"},
        {"name": "ADF on GitHub", "url": "https://github.com/NCAR/ADF"},
        {"name": "Contact", "url": "https://github.com/NCAR/ADF/discussions"},
    ]
    manifest = {
        "title": title,
        "seasons": SEASONS,
        "links": links,
        "related": read_related(defaults_file, log),
        "fave_plots": read_fave_plots(website_dir, config_file, log),
        "runs": runs,
    }
    missing = adf_web_app.fave_unmatched(manifest["fave_plots"], runs)
    if missing:
        log("  WARNING: these fave_plots have no plots: " + ", ".join(missing))
    adf_web_app.write_app(website_dir, manifest)
    return manifest


def find_websites(path):
    """
    Return the website directories to rebuild under ``path``.

    ``path`` may be a website directory itself, an ADF ``diag-plot``
    folder, or any folder above them.  A multi-case ``main_website`` is
    returned instead of the case websites it holds.

    Parameters
    ----------
    path : str or pathlib.Path
        Where to look.

    Returns
    -------
    list of pathlib.Path
        Website directories, sorted.
    """
    path = Path(path).resolve()

    def is_site(p):
        return (p / "assets").is_dir() or (p / "html_img").is_dir()

    if is_site(path):
        return [path]
    found = sorted(
        {p for p in path.rglob("main_website") if p.is_dir()}
        | {p for p in path.rglob("website") if p.is_dir() and is_site(p)}
    )
    mains = [p for p in found if p.name == "main_website"]
    # case websites a main_website holds or links to are rebuilt with it:
    taken = {sub for m in mains for sub in case_sites(m)}
    return [
        p for p in found if p not in taken and not any(m in p.parents for m in mains)
    ]
