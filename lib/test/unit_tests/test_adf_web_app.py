"""Tests for the modern-website helpers in lib/adf_web_app.py."""

import json
import os
import sys
import time

import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", ".."))

import adf_web_app  # noqa: E402  pylint: disable=wrong-import-position,import-error


def test_thumb_relpath():
    """Thumbnails are JPEG copies in the thumbs folder, spaces kept."""
    assert adf_web_app.thumb_relpath("PRECT_ANN_LatLon_Mean.png") == (
        "thumbs/PRECT_ANN_LatLon_Mean.jpg"
    )
    assert adf_web_app.thumb_relpath("Western US_plot_RegionalClimo_Mean.png") == (
        "thumbs/Western US_plot_RegionalClimo_Mean.jpg"
    )


def test_table_entry_formats_like_classic():
    """Table entries format numbers as the classic website does."""
    pd = pytest.importorskip("pandas")
    df = pd.DataFrame({"variable": ["TS", "PRECT"], "mean": [288.123456, 3.1e-08]})
    entry = adf_web_app.table_entry("Case Comparison", df)
    assert entry["name"] == "Case Comparison"
    assert entry["columns"] == ["variable", "mean"]
    assert entry["rows"] == [["TS", "288.123"], ["PRECT", "3.1e-08"]]
    assert "case" not in entry


def test_table_entry_keeps_case():
    """A test minus baseline table keeps its case, to tell it from the others."""
    pd = pytest.importorskip("pandas")
    df = pd.DataFrame({"variable": ["TS"], "diff": [0.5]})
    entry = adf_web_app.table_entry("case_comparison", df, case="case.351")
    assert entry["case"] == "case.351"


def test_prefix_run_does_not_modify_input():
    """Prefixing a run's paths returns a copy and leaves the input alone."""
    run = {"id": "c1", "plots": [{"img": "assets/a.png", "thumb": "thumbs/a.jpg"}]}
    new = adf_web_app.prefix_run(run, "c1")
    assert new["plots"][0] == {"img": "c1/assets/a.png", "thumb": "c1/thumbs/a.jpg"}
    assert run["plots"][0]["img"] == "assets/a.png"


def test_write_app_writes_loadable_manifest(tmp_path):
    """The app files are written, with a manifest that loads back as JSON."""
    manifest = {"title": "CAM Diagnostics", "runs": [], "links": [], "seasons": []}
    adf_web_app.write_app(tmp_path, manifest)
    assert (tmp_path / "index.html").is_file()
    assert (tmp_path / "app" / "adf_app.js").is_file()
    assert (tmp_path / "app" / "adf_app.css").is_file()
    assert (tmp_path / "app" / "NCAR.gif").is_file()  # landing-page logo
    text = (tmp_path / "app" / "manifest.js").read_text(encoding="utf-8")
    body = text.split("window.ADF_DATA = ", 1)[1].rstrip().rstrip(";")
    assert json.loads(body) == manifest


def test_make_thumbnails(tmp_path):
    """Thumbnails are scaled, flattened onto white, and not remade when current."""
    image = pytest.importorskip("PIL.Image")
    src = tmp_path / "plot.png"
    image.new("RGBA", (2000, 1000), (10, 20, 30, 0)).save(src)
    dst = tmp_path / "thumbs" / "plot.jpg"
    assert adf_web_app.make_thumbnails([(src, dst)]) == []
    with image.open(dst) as thumb:
        assert max(thumb.size) == adf_web_app.THUMB_SIZE
        # transparent pixels are flattened onto white, as plots are drawn on white
        assert thumb.convert("RGB").getpixel((5, 5)) == (255, 255, 255)

    # an up-to-date thumbnail is left alone
    mtime = dst.stat().st_mtime
    time.sleep(0.01)
    adf_web_app.make_thumbnails([(src, dst)])
    assert dst.stat().st_mtime == mtime


def test_make_thumbnails_reports_broken_images(tmp_path):
    """Images that can't be read are reported, not raised."""
    pytest.importorskip("PIL")
    bad = tmp_path / "bad.png"
    bad.write_text("not an image")
    assert adf_web_app.make_thumbnails([(bad, tmp_path / "bad.jpg")]) == [str(bad)]


def test_related_from_defaults():
    """Vector pairs in the variable defaults become related-variable groups."""
    defaults = {
        "U": {"vector_pair": "V", "vector_name": "Wind"},
        "V": {"vector_pair": "U", "vector_name": "Wind"},
        "TAUX": {"vector_pair": "TAUY", "vector_name": "Surface_Wind_Stress"},
        "PRECT": {"colormap": "Blues"},
        "BAD": {"vector_name": "Lonely"},  # no pair: skipped
        "default_ptypes": ["LatLon"],  # not a variable entry
    }
    assert adf_web_app.related_from_defaults(defaults) == {
        "Surface_Wind_Stress": ["TAUX", "TAUY"],
        "Wind": ["U", "V"],
    }
    assert adf_web_app.related_from_defaults(None) == {}


def test_fave_spec_nested_list():
    raw = [
        "LatLon",
        {"Zonal": ["SWCF", "LWCF"]},
        {"SHPolar": ["U_200hpa", "PRECT"]},
        "NHPolar",
    ]
    entries, problems = adf_web_app.fave_spec(raw)
    assert problems == []
    assert entries == [
        {"ptype": "LatLon", "vars": None},
        {"ptype": "Zonal", "vars": ["SWCF", "LWCF"]},
        {"ptype": "SHPolar", "vars": ["U_200hpa", "PRECT"]},
        {"ptype": "NHPolar", "vars": None},
    ]


def test_fave_spec_other_forms_and_problems():
    assert adf_web_app.fave_spec(None) == ([], [])
    assert adf_web_app.fave_spec("LatLon") == ([{"ptype": "LatLon", "vars": None}], [])
    entries, _ = adf_web_app.fave_spec({"LatLon": None, "Zonal": "SWCF"})
    assert entries == [
        {"ptype": "LatLon", "vars": None},
        {"ptype": "Zonal", "vars": ["SWCF"]},
    ]
    # the same plot type twice: variables merge, "all" wins
    entries, _ = adf_web_app.fave_spec(
        [{"Zonal": ["SWCF"]}, {"zonal": ["LWCF", "SWCF"]}, {"LatLon": ["Q"]}, "LatLon"]
    )
    assert entries == [
        {"ptype": "Zonal", "vars": ["SWCF", "LWCF"]},
        {"ptype": "LatLon", "vars": None},
    ]
    entries, problems = adf_web_app.fave_spec([7, {"Zonal": {"a": 1}}, "Polar"])
    assert entries == [{"ptype": "Polar", "vars": None}]
    assert len(problems) == 2
    assert adf_web_app.fave_spec(5)[0] == []


def test_fave_matches_levels():
    assert adf_web_app.fave_matches("U_200hpa", "U")
    assert adf_web_app.fave_matches("U_logp", "u")
    assert adf_web_app.fave_matches("U_200hpa", "U_200hpa")
    assert not adf_web_app.fave_matches("U_850hpa", "U_200hpa")
    assert not adf_web_app.fave_matches("UBOT", "U")
    assert not adf_web_app.fave_matches("Q_TapeRecorder", "Q")


def test_fave_unmatched():
    runs = [
        {
            "plots": [
                {"ptype": "Zonal", "var": "SWCF"},
                {"ptype": "LatLon", "var": "U_200hpa"},
            ]
        }
    ]
    entries, _ = adf_web_app.fave_spec(
        [{"Zonal": ["SWCF", "XYZ"]}, {"latlon": ["U"]}, "NHPolar"]
    )
    assert adf_web_app.fave_unmatched(entries, runs) == ["Zonal: XYZ", "NHPolar"]


def test_stamp_views(tmp_path):
    """A multi-case plot's postage-stamp images, where made, are its other
    views, relative to the website; other plots have none."""
    assets = tmp_path / "assets"
    assets.mkdir()
    plot = assets / "T_850hpa_ANN_LatLon_Mean_multi_plot.png"
    plot.touch()
    assert not adf_web_app.stamp_views(plot, tmp_path)
    (assets / "T_850hpa_ANN_LatLon_Mean_multi_stamps.png").touch()
    assert adf_web_app.stamp_views(plot, tmp_path) == {
        "fields": "assets/T_850hpa_ANN_LatLon_Mean_multi_stamps.png"
    }
    (assets / "T_850hpa_ANN_LatLon_Mean_multi_stamps_diff.png").touch()
    assert adf_web_app.stamp_views(plot, tmp_path) == {
        "fields": "assets/T_850hpa_ANN_LatLon_Mean_multi_stamps.png",
        "diffs": "assets/T_850hpa_ANN_LatLon_Mean_multi_stamps_diff.png",
    }
    single = assets / "T_850hpa_ANN_LatLon_Mean.png"
    single.touch()
    assert not adf_web_app.stamp_views(single, tmp_path)
