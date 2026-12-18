"""Tests for lib/adf_web_rebuild.py: reading classic ADF websites back."""

import importlib.util
import json
import os
import sys

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))

import adf_web_rebuild  # noqa: E402  pylint: disable=wrong-import-position,import-error

#: The command-line tool, at the top of the repository.
RUN_ADF_WEB = os.path.join(
    os.path.dirname(__file__), "..", "..", "..", "run_adf_web.py"
)

# Minimal pages with the markup the classic templates write.
INDEX = """<html><body><div class="header"><h1> CAM Diagnostics</h1>
<h2> Test Case: </h2><h2>caseA</h2><h2> - years: 1 - 5</h2><br>
<h2> Baseline Case: </h2><h2>caseB</h2><h2> - years: 6 - 10</h2></div>
<a href=html_img/mean_diag_LatLon.html> LatLon </a>
<a href=html_img/mean_diag_TimeSeries.html> TimeSeries </a></body></html>"""

MEAN_DIAG = """<html><body>
<div class="grid-item"><h3 class="block">{cat}</h3>
<div class="grid-item-diag"><a href="../html_img/{first}"> {var} </a><br></div></div>
</body></html>"""

PLOT_PAGE = """<html><body><div class="grid-container-template">
{links}
<div class="grid-item-blocked"><a-blocked>SON</a-blocked></div>
</div><div id="footer"><a href="../assets/{img}"><img src="../assets/{img}" alt="x"></img></a></div>
</body></html>"""

TABLE = """<html><body><h3> Case Comparison </h3>
<table border="1" class="dataframe"><thead><tr><th>variable</th><th>unit</th><th>diff</th></tr></thead>
<tbody><tr><td>TS</td><td>K</td><td>0.25</td></tr></tbody></table></body></html>"""


def _site(root):
    """Write a classic website with LatLon PRECT (ANN, DJF) and one time series."""
    web = root / "website"
    (web / "html_img").mkdir(parents=True)
    (web / "assets").mkdir()
    (web / "html_table").mkdir()
    (web / "index.html").write_text(INDEX)
    season_links = "\n".join(
        '<div class="grid-item">'
        f'<a href="../html_img/plot_page_PRECT_{s}_LatLon_Mean.html">{s}</a></div>'
        for s in ("ANN", "DJF")
    )
    for s in ("ANN", "DJF"):
        img = f"PRECT_{s}_LatLon_Mean.png"
        (web / "assets" / img).write_bytes(b"png")
        (web / "html_img" / f"plot_page_PRECT_{s}_LatLon_Mean.html").write_text(
            PLOT_PAGE.format(links=season_links, img=img)
        )
    (web / "html_img" / "mean_diag_LatLon.html").write_text(
        MEAN_DIAG.format(
            cat="Hydrologic cycle",
            first="plot_page_PRECT_ANN_LatLon_Mean.html",
            var="PRECT",
        )
    )
    ts_img = "TS_GlobalMean_ANN_TimeSeries_Mean.png"
    (web / "assets" / ts_img).write_bytes(b"png")
    (web / "html_img" / "plot_page_TS_GlobalMean_ANN_TimeSeries_Mean.html").write_text(
        PLOT_PAGE.format(
            links=(
                '<div class="grid-item"><a href="../html_img/'
                'plot_page_TS_GlobalMean_ANN_TimeSeries_Mean.html">ANN</a></div>'
            ),
            img=ts_img,
        )
    )
    (web / "html_img" / "mean_diag_TimeSeries.html").write_text(
        MEAN_DIAG.format(
            cat="Surface variables",
            first="plot_page_TS_GlobalMean_ANN_TimeSeries_Mean.html",
            var="TS_GlobalMean",
        )
    )
    (web / "html_table" / "amwg_table_Case Comparison.html").write_text(TABLE)
    return web


def test_read_site(tmp_path):
    """A classic website is read back into plots, tables and run info."""
    run = adf_web_rebuild.read_site(_site(tmp_path))
    assert run["test"] == {"name": "caseA", "years": "1 - 5"}
    assert run["base"] == {"name": "caseB", "years": "6 - 10"}
    assert run["_title"] == "CAM Diagnostics"
    assert run["ptypes"] == ["LatLon", "TimeSeries"]
    got = sorted(
        (p["ptype"], p["category"], p["var"], p["season"]) for p in run["plots"]
    )
    assert got == [
        ("LatLon", "Hydrologic cycle", "PRECT", "ANN"),
        ("LatLon", "Hydrologic cycle", "PRECT", "DJF"),
        # the "_GlobalMean" label is folded into the variable name
        ("TimeSeries", "Surface variables", "TS", "ANN"),
    ]
    assert run["tables"] == [
        {
            "name": "Case Comparison",
            "columns": ["variable", "unit", "diff"],
            "rows": [["TS", "K", "0.25"]],
        }
    ]


def test_plots_from_assets_fallback(tmp_path):
    """Without plot pages, plots are found from the asset file names."""
    web = _site(tmp_path)
    for page in (web / "html_img").glob("*.html"):
        page.unlink()
    (web / "assets" / "odd-name.png").write_bytes(b"png")
    got = sorted(
        (p["ptype"], p["var"], p["season"])
        for p in adf_web_rebuild.plots_from_assets(web)
    )
    assert got == [
        ("LatLon", "PRECT", "ANN"),
        ("LatLon", "PRECT", "DJF"),
        ("Other", "odd-name", "plot"),
        ("TimeSeries", "TS", "ANN"),
    ]


def test_build_keeps_classic_home_page(tmp_path):
    """Building keeps the classic home page, also on a second build."""
    web = _site(tmp_path)
    manifest = adf_web_rebuild.build(web, thumbnails=False, log=lambda *_: None)
    assert (web / adf_web_rebuild.CLASSIC_INDEX).read_text() == INDEX
    assert "app/adf_app.js" in (web / "index.html").read_text()
    assert manifest["links"][0] == {
        "name": "Classic website",
        "url": "index_classic.html",
    }
    plot = next(p for p in manifest["runs"][0]["plots"] if p["season"] == "DJF")
    assert plot["img"] == "assets/PRECT_DJF_LatLon_Mean.png"
    assert plot["thumb"] == "thumbs/PRECT_DJF_LatLon_Mean.jpg"
    text = (web / "app" / "manifest.js").read_text()
    assert (
        json.loads(text.split("= ", 1)[1].rstrip().rstrip(";"))["title"]
        == "CAM Diagnostics"
    )

    # a second run keeps the original classic page, not the modern one
    adf_web_rebuild.build(web, thumbnails=False, log=lambda *_: None)
    assert (web / adf_web_rebuild.CLASSIC_INDEX).read_text() == INDEX


def test_find_websites_skips_copies_inside_main_website(tmp_path):
    """Case website copies inside a main website are not listed twice."""
    single = _site(tmp_path / "run1")
    main = tmp_path / "multi" / "main_website"
    _site(main / "caseA")  # copy of a case website inside the main website
    (main / "assets").mkdir(parents=True)
    found = adf_web_rebuild.find_websites(tmp_path)
    assert found == sorted([single, main])


def test_case_websites_beside_main_website(tmp_path):
    # Layout where ADF leaves each case website beside main_website
    # (diag-plot/<case>/website) instead of copying it in.
    diag = tmp_path / "diag-plot"
    case_a = _site(diag / "caseA_vs_caseB")
    case_c = _site(diag / "caseC_vs_caseB")
    main = diag / "main_website"
    (main / "assets").mkdir(parents=True)
    (main / "index.html").write_text(
        "<html><body>"
        '<a href="./caseA_vs_caseB/index.html">A</a>'
        '<a href="./caseC_vs_caseB/index.html">C</a></body></html>'
    )
    assert adf_web_rebuild.case_sites(main) == [case_a, case_c]
    # the case websites are built with main_website, not on their own
    assert adf_web_rebuild.find_websites(tmp_path) == [main]
    manifest = adf_web_rebuild.build(main, thumbnails=False, log=lambda *_: None)
    plot = manifest["runs"][-1]["plots"][0]
    assert plot["img"].startswith("../caseC_vs_caseB/website/assets/")


def test_read_plots_multi_case_pages(tmp_path):
    # a multi-case main website names its plot-type pages multi_case_mean_diag_*
    web = _site(tmp_path)
    (web / "html_img" / "mean_diag_LatLon.html").rename(
        web / "html_img" / "multi_case_mean_diag_LatLon.html"
    )
    got = sorted(
        (p["ptype"], p["var"], p["season"])
        for p in adf_web_rebuild.read_plots(web, ["LatLon"])
    )
    assert got == [("LatLon", "PRECT", "ANN"), ("LatLon", "PRECT", "DJF")]


def test_read_site_adds_unlinked_multi_case_plots(tmp_path):
    # images no page links still reach the site, with "_multi_plot" understood
    web = _site(tmp_path)
    # a multi-case main website: its plot-type pages are multi_case_mean_diag_*
    (web / "html_img" / "mean_diag_LatLon.html").rename(
        web / "html_img" / "multi_case_mean_diag_LatLon.html"
    )
    (web / "assets" / "TaylorDiag_ANN_Special_Mean_multi_plot.png").write_bytes(b"png")
    run = adf_web_rebuild.read_site(web)
    got = sorted((p["ptype"], p["var"], p["season"]) for p in run["plots"])
    assert ("Special", "TaylorDiag", "ANN") in got
    assert ("LatLon", "PRECT", "DJF") in got
    assert len(got) == 4  # linked plots are not added twice
    assert "Special" in run["ptypes"]


def test_case_site_skips_multi_case_copies(tmp_path):
    # the first case's assets/ also holds the multi-case plots: not its own
    web = _site(tmp_path)
    (web / "assets" / "PRECT_ANN_LatLon_Mean_multi_plot.png").write_bytes(b"png")
    (web / "assets" / "PRECT_ANN_LatLon_Extra.png").write_bytes(b"png")
    names = {p["path"].name for p in adf_web_rebuild.read_site(web)["plots"]}
    assert "PRECT_ANN_LatLon_Mean_multi_plot.png" not in names
    assert "PRECT_ANN_LatLon_Extra.png" in names


def test_fave_plots_from_recorded_config(tmp_path):
    web = _site(tmp_path)
    config = tmp_path / "my_config.yaml"
    config.write_text(
        "diag_basic_info:\n  fave_plots:\n    - LatLon:\n        - PRECT\n    - Zonal\n"
    )
    (web / "ADF_run_info_2026-12-15-08:00:00.md").write_text(
        "<strong><a>Config file used</a></strong></u><br>&nbsp;"
        f"<a style='font-size:16px;'>{config}</a><br>"
    )
    assert adf_web_rebuild.config_file_of(web) == config
    msgs = []
    manifest = adf_web_rebuild.build(web, thumbnails=False, log=msgs.append)
    assert manifest["fave_plots"] == [
        {"ptype": "LatLon", "vars": ["PRECT"]},
        {"ptype": "Zonal", "vars": None},
    ]
    # Zonal is not in this site, so it is reported
    assert any("Zonal" in m for m in msgs if "WARNING" in m)
    # --config overrides; a missing file means no favourites
    assert (
        adf_web_rebuild.read_fave_plots(web, tmp_path / "nope.yaml", lambda *_: None)
        == []
    )


def _adf_modern_site(path):
    """A website as ADF writes it with website_style: modern."""
    (path / "app").mkdir(parents=True)
    (path / "assets").mkdir()
    (path / "index.html").write_text("<html>app/adf_app.js</html>")
    (path / "app" / "manifest.js").write_text("window.ADF_DATA = {};\n")
    return path


def test_built_by_adf(tmp_path):
    """Only a modern site without a kept classic home page counts."""
    web = _site(tmp_path / "classic")
    assert not adf_web_rebuild.built_by_adf(web)
    adf_web_rebuild.build(web, thumbnails=False, log=lambda *_: None)
    # rebuilt from classic pages: has a manifest, but keeps index_classic.html
    assert not adf_web_rebuild.built_by_adf(web)
    assert adf_web_rebuild.built_by_adf(_adf_modern_site(tmp_path / "modern"))


def test_build_refuses_site_written_by_adf(tmp_path):
    """build() leaves a site ADF wrote in the modern style untouched."""
    web = _adf_modern_site(tmp_path / "website")
    with pytest.raises(ValueError, match="website_style: modern"):
        adf_web_rebuild.build(web, thumbnails=False, log=lambda *_: None)
    assert (web / "app" / "manifest.js").read_text() == "window.ADF_DATA = {};\n"
    assert not (web / adf_web_rebuild.CLASSIC_INDEX).exists()


def test_run_adf_web_skips_sites_written_by_adf(tmp_path, capsys):
    """run_adf_web.py skips modern ADF sites and still builds classic ones."""
    spec = importlib.util.spec_from_file_location("run_adf_web", RUN_ADF_WEB)
    run_adf_web = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(run_adf_web)
    modern = _adf_modern_site(tmp_path / "runA" / "website")
    classic = _site(tmp_path / "runB")
    assert run_adf_web.main([str(tmp_path), "--no-thumbs"]) == 0
    out = capsys.readouterr().out
    assert "skipped: ADF already wrote this website" in out
    assert "1 of 2 website(s) built, 1 skipped" in out
    assert (modern / "app" / "manifest.js").read_text() == "window.ADF_DATA = {};\n"
    assert (classic / "app" / "manifest.js").is_file()
