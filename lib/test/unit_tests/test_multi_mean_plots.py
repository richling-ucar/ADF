"""The multi-case zonal and meridional mean plots of a variable with levels.

They are laid out as, and are the same size as, the multi-case lat/lon maps
(a row of test, baseline and difference panels per case, each with a global
map's 2:1 shape), on a linear and (like the single-case "<var>_logp" plot) a
log pressure axis, with the contour levels of the variable defaults'
"zonal_mean" (or "meridional_mean") section.
"""

import sys
from pathlib import Path

import pytest  # pylint: disable=import-error

np = pytest.importorskip("numpy")
xr = pytest.importorskip("xarray")
mpl = pytest.importorskip("matplotlib")
mpl.use("Agg")
plt = pytest.importorskip("matplotlib.pyplot")
pytest.importorskip("cartopy")

sys.path.append(str(Path(__file__).parents[2]))

# pylint: disable=import-error,wrong-import-position
import plotting_functions as pf  # noqa: E402

# pylint: enable=import-error,wrong-import-position

LAT = np.linspace(-88.5, 88.5, 60)
LON = np.linspace(0, 357.5, 72)
LEV = np.array([10.0, 100.0, 200.0, 500.0, 850.0, 1000.0])
CASES = ["case_a", "case_b"]
SEASON = "ANN"


class _Adf:
    """The bits of AdfDiag the multi-case plots use."""

    def __init__(self):
        self.web = []

    def debug_log(self, msg):
        """Ignore debug messages."""

    @staticmethod
    def get_basic_info(name):
        """No basic settings (so redo_plot is off)."""
        del name

    def add_website_data(self, plot_file, web_name, case_name, **kwargs):
        """Keep what is added to the website."""
        del case_name
        self.web.append((Path(plot_file).name, web_name, kwargs.get("multi_case")))


def _zonal(offset):
    """A lev/lat zonal mean, in K."""
    vals = 200 + offset + 80 * np.cos(np.deg2rad(LAT))[None] * (LEV[:, None] / 1000)
    return xr.DataArray(
        vals, dims=("lev", "lat"), coords={"lev": LEV, "lat": LAT}, attrs={"units": "K"}
    )


def _meridional(offset):
    """A lev/lon meridional mean, in K."""
    vals = 250 + offset + 10 * np.sin(np.deg2rad(LON))[None] * (LEV[:, None] / 1000)
    return xr.DataArray(
        vals, dims=("lev", "lon"), coords={"lev": LEV, "lon": LON}, attrs={"units": "K"}
    )


def _multi_dict(ptype="Zonal"):
    make, key, coord = {
        "Zonal": (_zonal, "lats", LAT),
        "Meridional": (_meridional, "lons", LON),
    }[ptype]
    base = make(0)
    out = {}
    for i, case in enumerate(CASES):
        test = make(1 + i)
        out[case] = {
            SEASON: {
                ptype: {
                    "m_data": {"da": test, key: coord},
                    "o_data": {"da": base, key: coord},
                    "diff_data": {"da": test - base, key: coord},
                }
            }
        }
    return out


@pytest.fixture(name="figs")
def _figs(monkeypatch):
    """Keep each row-per-case figure the plotting function closes, to look at
    afterwards (not the postage-stamp ones, see test_stamp_plots)."""
    kept = []
    close = plt.close

    def keep(fig):
        title = getattr(fig, "_suptitle", None)
        if title is None or "Comparison" in title.get_text():
            kept.append(fig)
        # End if

    monkeypatch.setattr(plt, "close", keep)
    yield kept
    close("all")


def _plot(tmp_path, ptype="Zonal", **vres):
    adf = _Adf()
    pf.multi_mean_plots(
        tmp_path,
        "T",
        ptype,
        CASES,
        [["A", "B"], "Base"],
        [[1, 1], [10, 10]],
        [1, 10],
        _multi_dict(ptype),
        "State",
        adf,
        seasons=[SEASON],
        **vres,
    )
    return adf


def _panels(fig):
    """The contour panels (not the colorbars), row by row."""
    return [a for a in fig.axes if a.get_box_aspect() == 0.5]


def test_linear_and_log_pressure_plots(tmp_path, figs):
    """Both plots are made and added to the website, the second on a log axis."""
    adf = _plot(tmp_path)
    assert (tmp_path / "T_ANN_Zonal_Mean_multi_plot.png").is_file()
    assert (tmp_path / "T_logp_ANN_Zonal_Mean_multi_plot.png").is_file()
    assert [w[1] for w in adf.web] == ["T", "T_logp"]
    assert all(w[2] for w in adf.web)
    # and the postage-stamp plots of both:
    for name in ("T", "T_logp"):
        for diff in (False, True):
            assert (
                tmp_path / pf.multi_stamp_file_name(name, SEASON, "Zonal", diff)
            ).is_file()
    linear, log = figs
    assert {a.get_yscale() for a in _panels(linear)} == {"linear"}
    assert {a.get_yscale() for a in _panels(log)} == {"log"}


def test_same_size_as_latlon_maps(tmp_path, figs):
    """The figure is the multi-case lat/lon maps' size, with one row of three
    2:1 panels per case."""
    _plot(tmp_path)
    fig = figs[0]
    assert len(_panels(fig)) == 3 * len(CASES)
    assert list(fig.get_size_inches()) == pytest.approx(
        [
            16,
            pf._multi_fig_height("LatLon", len(CASES)),
        ]  # pylint: disable=protected-access
    )
    # Two colorbars per row: the test and baseline share one:
    assert len(fig.axes) == 5 * len(CASES)


def test_levels_from_zonal_mean_section(tmp_path, figs):
    """The "zonal_mean" contour settings are used, as in the single-case plot,
    even if another plotting script left its own "plot_type" behind."""
    _plot(
        tmp_path,
        plot_type="global_latlon_map",
        contour_levels_range=[0, 400, 100],
        zonal_mean={
            "contour_levels_range": [180, 305, 5],
            "diff_contour_linspace": [-3, 3, 13],
        },
    )
    test_ax, _, diff_ax = _panels(figs[0])[:3]
    assert test_ax.collections[0].levels[0] == pytest.approx(180)
    assert test_ax.collections[0].levels[-1] == pytest.approx(300)
    assert list(diff_ax.collections[0].levels[[0, -1]]) == pytest.approx([-3, 3])


def test_existing_logp_plot_added_without_data(tmp_path):
    """A log-pressure plot made earlier is added to the website when no case
    kept data (its single-case plots already existed and were not redone)."""
    for name in ("T", "T_logp"):
        (tmp_path / f"{name}_ANN_Zonal_Mean_multi_plot.png").touch()
    adf = _Adf()
    pf.multi_mean_plots(
        tmp_path,
        "T",
        "Zonal",
        CASES,
        [["A", "B"], "Base"],
        [[1, 1], [10, 10]],
        [1, 10],
        {},
        "State",
        adf,
        seasons=[SEASON],
    )
    assert [w[1] for w in adf.web] == ["T", "T_logp"]


def test_meridional_plots(tmp_path, figs):
    """The multi-case meridional plots are made the same way, against
    longitude, and added to the website as meridional mean plots."""
    adf = _plot(tmp_path, ptype="Meridional")
    assert (tmp_path / "T_ANN_Meridional_Mean_multi_plot.png").is_file()
    assert (tmp_path / "T_logp_ANN_Meridional_Mean_multi_plot.png").is_file()
    assert [w[1] for w in adf.web] == ["T", "T_logp"]
    linear, log = figs
    assert list(linear.get_size_inches()) == pytest.approx(
        [
            16,
            pf._multi_fig_height("LatLon", len(CASES)),
        ]  # pylint: disable=protected-access
    )
    assert len(_panels(linear)) == 3 * len(CASES)
    assert {a.get_yscale() for a in _panels(log)} == {"log"}
    assert _panels(linear)[-1].get_xlabel() == "LONGITUDE"


def test_meridional_levels_from_meridional_mean_section(tmp_path, figs):
    """The meridional plots read the "meridional_mean" contour settings."""
    _plot(
        tmp_path,
        ptype="Meridional",
        plot_type="zonal_mean",
        zonal_mean={"contour_levels_range": [0, 400, 100]},
        meridional_mean={
            "contour_levels_range": [240, 262, 2],
            "diff_contour_linspace": [-4, 4, 9],
        },
    )
    test_ax, _, diff_ax = _panels(figs[0])[:3]
    assert test_ax.collections[0].levels[0] == pytest.approx(240)
    assert test_ax.collections[0].levels[-1] == pytest.approx(260)
    assert list(diff_ax.collections[0].levels[[0, -1]]) == pytest.approx([-4, 4])


def _line_dict():
    """Zonal means of a variable without levels (e.g. SWCF), in W/m2."""
    base = xr.DataArray(-50 * np.cos(np.deg2rad(LAT)), dims="lat", coords={"lat": LAT})
    out = {}
    for i, case in enumerate(CASES):
        test = base + 1 + i
        out[case] = {
            SEASON: {
                "Zonal": {
                    "m_data": {"da": test, "lats": LAT},
                    "o_data": {"da": base, "lats": LAT},
                    "diff_data": {"da": test - base, "lats": LAT},
                }
            }
        }
    return out


def test_line_plot_labels_and_legend(tmp_path, figs):
    """Without levels: the legend is beside the summary panel, the difference
    strips are labeled inside, and each case panel is titled with its case."""
    pf.multi_mean_plots(
        tmp_path,
        "SWCF",
        "Zonal",
        CASES,
        [["A", "B"], "Base"],
        [[1, 1], [10, 10]],
        [1, 10],
        _line_dict(),
        "TOA",
        _Adf(),
        seasons=[SEASON],
    )
    (fig,) = figs
    legend_axes = [ax for ax in fig.axes if ax.get_legend() is not None]
    assert len(legend_axes) == 1 and not legend_axes[0].axison
    labels = [t.get_text() for t in legend_axes[0].get_legend().get_texts()]
    assert labels[0].startswith(r"$\mathbf{Baseline}:$Base")
    assert [lab.split("\n")[0] for lab in labels[1:]] == [
        r"$\mathbf{Test}:$A",
        r"$\mathbf{Test}:$B",
    ]
    strips = [t.get_text() for ax in fig.axes for t in ax.texts]
    assert sum("Baseline" in t for t in strips) == 1 + len(CASES)
    titles = [ax.get_title(loc="left") for ax in fig.axes]
    assert sum(t.startswith(r"$\mathbf{Test}:$") for t in titles) == len(CASES)


def test_long_names_wrapped_in_legend(tmp_path, figs):
    """Case names longer than MULTI_LEGEND_WRAP characters are wrapped in the
    legend, at a "." or "_" where there is one; short names are not."""
    long_name = "b.e30_alpha09b.B1850C_MTso.ne30_t233_wgx3.351"
    pf.multi_mean_plots(
        tmp_path,
        "SWCF",
        "Zonal",
        CASES,
        [[long_name, "B"], "Base"],
        [[1, 1], [10, 10]],
        [1, 10],
        _line_dict(),
        "TOA",
        _Adf(),
        seasons=[SEASON],
    )
    (fig,) = figs
    (legend,) = [ax.get_legend() for ax in fig.axes if ax.get_legend() is not None]
    labels = [t.get_text() for t in legend.get_texts()]
    assert labels[1] == (
        r"$\mathbf{Test}:$b.e30_alpha09b.B1850C_MTso." + "\nne30_t233_wgx3.351"
        "\nyears: 1-10"
    )
    assert labels[2] == r"$\mathbf{Test}:$B" + "\nyears: 1-10"
    assert all(
        len(line) <= pf.MULTI_LEGEND_WRAP
        for line in labels[1].split("$", 2)[2].split("\n")
    )


def test_line_colors_distinct():
    """Each test case gets its own color, none the baseline's gray."""
    from matplotlib.colors import to_hex

    cols = [to_hex(c) for c in pf._multi_line_colors(6)]
    assert len(set(cols)) == 6
    assert "#7f7f7f" not in cols
    assert len(set(to_hex(c) for c in pf._multi_line_colors(12))) == 12


def _needs_adf(wks, case_names=("a", "b"), ref_vars=("T", "PRECT"), unstructured=False):
    """An ADF object for :func:`pf.multi_plot_data_needed`."""
    data = type(
        "Data", (), {"case_names": list(case_names), "ref_var_nam": list(ref_vars)}
    )
    adf = _Adf()
    adf.data = data
    adf.unstructured_plotting = unstructured
    adf.main_site_paths = {"main_site_assets_path": str(wks)}
    return adf


def _touch_stamps(wks, names, ptype):
    """Make empty postage-stamp plot files."""
    for name in names:
        for diff in (False, True):
            (wks / pf.multi_stamp_file_name(name, SEASON, ptype, diff)).touch()


@pytest.mark.parametrize("ptype", ["Zonal", "Meridional"])
def test_existing_plot_redone_for_missing_multi_plot(tmp_path, ptype):
    """With a multi-case plot missing, a case's existing plot is made again
    (for its data), and only while it is missing."""
    adf = _needs_adf(tmp_path)
    assert pf.multi_plot_data_needed(adf, "PRECT", SEASON, ptype)
    (tmp_path / pf.multi_plot_file_name("PRECT", SEASON, ptype)).touch()
    assert not pf.multi_plot_data_needed(adf, "PRECT", SEASON, ptype)

    # A variable with levels needs its log-pressure multi-case plot too, and
    # the postage-stamp plots of both:
    names = ["T", "T_logp"]
    (tmp_path / pf.multi_plot_file_name("T", SEASON, ptype)).touch()
    assert pf.multi_plot_data_needed(adf, "T", SEASON, ptype, names)
    (tmp_path / pf.multi_plot_file_name("T_logp", SEASON, ptype)).touch()
    assert pf.multi_plot_data_needed(adf, "T", SEASON, ptype, names)
    _touch_stamps(tmp_path, names, ptype)
    assert not pf.multi_plot_data_needed(adf, "T", SEASON, ptype, names)


@pytest.mark.parametrize("ptype", ["LatLon", "NHPolar", "SHPolar"])
def test_existing_map_redone_for_missing_multi_plot(tmp_path, ptype):
    """The same for maps, one multi-case plot per pressure level."""
    adf = _needs_adf(tmp_path)
    (tmp_path / pf.multi_plot_file_name("T", SEASON, ptype, 850)).touch()
    assert pf.multi_plot_data_needed(adf, "T", SEASON, ptype, ["T_850hpa"])
    _touch_stamps(tmp_path, ["T_850hpa"], ptype)
    assert not pf.multi_plot_data_needed(adf, "T", SEASON, ptype, ["T_850hpa"])
    assert pf.multi_plot_data_needed(adf, "T", SEASON, ptype, ["T_200hpa"])
    # (the other hemisphere's or plot type's plot is a different one):
    other = "LatLon" if ptype != "LatLon" else "NHPolar"
    assert pf.multi_plot_data_needed(adf, "T", SEASON, other, ["T_850hpa"])


def test_existing_plot_kept_when_no_multi_plot_can_be_made(tmp_path):
    """Nothing is made again when no multi-case plot could come of it."""
    args = ("PRECT", SEASON, "Zonal")
    assert not pf.multi_plot_data_needed(_needs_adf(tmp_path, ["a"]), *args)
    assert not pf.multi_plot_data_needed(_needs_adf(tmp_path, ref_vars=["T"]), *args)
    # (a native-grid run keeps its data for the multi-case plots, so it does
    # make the plot again; see test_multi_native_maps.py):
    assert pf.multi_plot_data_needed(_needs_adf(tmp_path, unstructured=True), *args)


@pytest.mark.parametrize("ptype", ["Zonal", "Meridional"])
def test_stamp_plots(tmp_path, ptype):
    """Two postage-stamp images (fields, differences), on a linear and a log
    pressure axis, every panel on the same contour levels."""
    adf = _needs_adf(tmp_path, ["a", "b", "c"])
    coord = pf.MULTI_MEAN_SETTINGS[ptype]["coord"]
    case_data = []
    dim = "lat" if ptype == "Zonal" else "lon"
    for offset in (1.0, -2.0, 3.0):
        # (a meridional mean is on longitudes:)
        test, base = (_zonal(x).rename(lat=dim) for x in (offset, 0.0))
        case_data.append(
            {
                "m_data": {"da": test, coord: test[dim]},
                "o_data": {"da": base, coord: base[dim]},
                "diff_data": {"da": test - base, coord: test[dim]},
            }
        )
    # End for
    headers = ([["a", "b", "c"], "base"], [[1, 1, 1], [10, 10, 10]], [1, 10])
    made = pf.multi_stamp_plots(adf, tmp_path, "T", ptype, SEASON, case_data, headers)
    made += pf.multi_stamp_plots(
        adf, tmp_path, "T_logp", ptype, SEASON, case_data, headers, log_p=True
    )
    assert sorted(p.name for p in made) == sorted(
        pf.multi_stamp_file_name(name, SEASON, ptype, diff)
        for name in ("T", "T_logp")
        for diff in (False, True)
    )
    assert all(p.stat().st_size > 0 for p in made)
    # Made once: a second call (redo_plot off) makes nothing:
    assert not pf.multi_stamp_plots(
        adf, tmp_path, "T", ptype, SEASON, case_data, headers
    )


def test_stamp_layout():
    """The reference sits above the grid, a short last row is centered, and
    every panel is the same size."""
    _, ref, panels, cbar = pf._stamp_layout(  # pylint: disable=protected-access
        "LatLon", 5
    )
    assert len(panels) == 5
    assert all(p[2:] == ref[2:] for p in panels)
    assert all(p[1] < ref[1] for p in panels)
    first_row = panels[:3]
    last_row = panels[3:]
    mid = lambda p: p[0] + p[2] / 2  # noqa: E731
    centre = (mid(first_row[0]) + mid(first_row[-1])) / 2
    assert abs((mid(last_row[0]) + mid(last_row[-1])) / 2 - centre) < 1e-9
    assert abs(mid(ref) - centre) < 1e-9
    assert cbar[1] < min(p[1] for p in panels)
