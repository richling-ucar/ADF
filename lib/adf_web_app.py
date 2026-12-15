"""
Helpers for the single-page ADF website ("website_style: modern").

The modern website is one static page (``index.html``) plus a small
JavaScript app that reads a manifest listing every plot and table.
:class:`AdfWeb` collects the entries; this module makes the thumbnails,
formats tables and writes the files.  It has no ADF imports so it can be
unit-tested on its own.
"""

import json
import os
import shutil
from multiprocessing import Pool
from pathlib import Path

#: Longest edge, in pixels, of the gallery/grid thumbnails.
THUMB_SIZE = 440

#: Static app files copied from ``website_templates/app``.
#: ``index.html`` goes to the website root, the rest under ``app/``.
APP_FILES = ("index.html", "adf_app.css", "adf_app.js")

_APP_TEMPLATE_DIR = Path(__file__).parent / "website_templates" / "app"


def thumb_relpath(asset_name):
    """
    Return the website-relative thumbnail path for an image file name.

    Parameters
    ----------
    asset_name : str
        File name of the full-size image, e.g. ``"PRECT_ANN_LatLon_Mean.png"``.

    Returns
    -------
    str
        Path such as ``"thumbs/PRECT_ANN_LatLon_Mean.jpg"``.
    """
    return f"thumbs/{Path(asset_name).stem}.jpg"


def _make_thumb(job):
    """Write one JPEG thumbnail; skip it when it is newer than its source."""
    src, dst = job
    src, dst = Path(src), Path(dst)
    if dst.is_file() and dst.stat().st_mtime >= src.stat().st_mtime:
        return True
    from PIL import Image  # pylint: disable=import-outside-toplevel

    with Image.open(src) as img:
        img.thumbnail((THUMB_SIZE, THUMB_SIZE), reducing_gap=2.0)
        if img.mode in ("RGBA", "LA", "P"):
            # Plots are drawn on white, so flatten any transparency onto white:
            rgba = img.convert("RGBA")
            img = Image.new("RGB", rgba.size, (255, 255, 255))
            img.paste(rgba, mask=rgba.getchannel("A"))
        dst.parent.mkdir(parents=True, exist_ok=True)
        img.convert("RGB").save(dst, quality=78, optimize=True)
    return True


def make_thumbnails(jobs, num_procs=1):
    """
    Make thumbnails for a list of images.

    Parameters
    ----------
    jobs : list of tuple
        ``(source_image, thumbnail_path)`` pairs.
    num_procs : int, optional
        Number of worker processes to use.

    Returns
    -------
    list of str
        Source images whose thumbnail could not be made.  The app shows
        the full-size image for those.
    """
    try:
        import PIL  # pylint: disable=import-outside-toplevel,unused-import
    except ImportError:
        return [str(src) for src, _ in jobs]
    if not jobs:
        return []
    procs = max(1, min(int(num_procs or 1), len(jobs)))
    if procs == 1:
        results = [_safe_thumb(job) for job in jobs]
    else:
        with Pool(procs) as pool:
            results = pool.map(_safe_thumb, jobs, chunksize=8)
    return [str(job[0]) for job, ok in zip(jobs, results) if not ok]


def _safe_thumb(job):
    """Run :func:`_make_thumb`, reporting failure instead of raising."""
    try:
        return _make_thumb(job)
    except Exception:  # pylint: disable=broad-exception-caught
        # A broken image must not stop the website; the app falls back
        # to the full-size image when the thumbnail is missing.
        return False


def _cell(value):
    """Format one table cell the way the classic tables do ("{:6g}")."""
    if isinstance(value, float):
        return f"{value:6g}".strip()
    return str(value)


def table_entry(name, data_frame):
    """
    Convert a pandas DataFrame into a manifest table entry.

    Parameters
    ----------
    name : str
        Table name, usually a case name or ``"Case Comparison"``.
    data_frame : pandas.DataFrame
        The table passed to :meth:`AdfWeb.add_website_data`.

    Returns
    -------
    dict
        ``{"name": ..., "columns": [...], "rows": [[...], ...]}``.
    """
    return {
        "name": name,
        "columns": [str(col) for col in data_frame.columns],
        "rows": [
            [_cell(val) for val in row]
            for row in data_frame.itertuples(index=False, name=None)
        ],
    }


def prefix_run(run, prefix):
    """
    Return a copy of a manifest run whose file paths start with ``prefix``.

    Used by multi-case runs, whose main website holds each case's
    website in a sub-directory.

    Parameters
    ----------
    run : dict
        Manifest run entry.
    prefix : str
        Directory prefix, e.g. the case name.

    Returns
    -------
    dict
        New run entry; ``run`` is not modified.
    """
    new = dict(run)
    new["plots"] = [
        dict(p, img=f"{prefix}/{p['img']}", thumb=f"{prefix}/{p['thumb']}")
        for p in run["plots"]
    ]
    return new


def related_from_defaults(var_defaults):
    """
    Return the website's related-plot mapping from the variable defaults.

    A vector plot is named after its vector (``vector_name``, e.g.
    ``Wind``) rather than its components, so the website cannot tell from
    the plot name that ``Wind_200hpa`` shows ``U`` and ``V``.  Each
    variable with a ``vector_name`` and a ``vector_pair`` links the vector
    to both components.

    Parameters
    ----------
    var_defaults : dict
        Variable defaults, as read from ``adf_variable_defaults.yaml``:
        variable name to its settings.

    Returns
    -------
    dict
        Vector name to the sorted list of its component variables, e.g.
        ``{"Wind": ["U", "V"]}``.  Entries missing either key are skipped.
    """
    related = {}
    for var, vres in (var_defaults or {}).items():
        if not isinstance(vres, dict):
            continue
        name, pair = vres.get("vector_name"), vres.get("vector_pair")
        if not name or not pair:
            continue
        related.setdefault(str(name), set()).update({str(var), str(pair)})
    return {name: sorted(comps) for name, comps in sorted(related.items())}


def write_app(website_dir, manifest):
    """
    Write the app files and manifest into a website directory.

    Parameters
    ----------
    website_dir : str or pathlib.Path
        The website directory (``.../website`` or ``.../main_website``).
    manifest : dict
        Everything the app shows: title, links and the list of runs.
    """
    website_dir = Path(website_dir)
    app_dir = website_dir / "app"
    app_dir.mkdir(parents=True, exist_ok=True)
    for name in APP_FILES:
        dst = website_dir / name if name == "index.html" else app_dir / name
        shutil.copyfile(_APP_TEMPLATE_DIR / name, dst)
    # A script file rather than JSON, so the site also opens from disk
    # (browsers block fetch() of local files):
    with open(app_dir / "manifest.js", "w", encoding="utf-8") as ofil:
        ofil.write("// Written by the ADF website generator.\n")
        ofil.write("window.ADF_DATA = ")
        json.dump(manifest, ofil, indent=1)
        ofil.write(";\n")


def relpath(path, start):
    """Return ``path`` relative to ``start`` with forward slashes."""
    return os.path.relpath(path, start=start).replace(os.sep, "/")
