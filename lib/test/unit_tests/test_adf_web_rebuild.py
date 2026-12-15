"""Tests for lib/adf_web_rebuild.py: reading classic ADF websites back."""

import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))

import adf_web_rebuild  # noqa: E402  pylint: disable=wrong-import-position,import-error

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
