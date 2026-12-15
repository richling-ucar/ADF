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
