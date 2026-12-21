"""The multi-case lat/lon maps.

As on the single-case maps, values past the ends of the levels are drawn in
the end colors, with arrows on the colorbar (contourf's ``extend``); without
it they were left blank.  The panels have the single-case maps' headers
(bold Test/Baseline with the years, the statistics on the right, the RMSE
over the difference panel) and the colorbars their units.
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
import plotting_utils as pu  # noqa: E402

# pylint: enable=import-error,wrong-import-position

LAT = np.linspace(-88.5, 88.5, 60)
LON = np.linspace(0, 357.5, 72)
CASES = ["case_a", "case_b"]
SEASON = "JJA"


class _Adf:
    """The bits of AdfDiag the multi-case plots use."""

    def debug_log(self, msg):
        """Ignore debug messages."""

    @staticmethod
    def get_basic_info(name, required=False):
        """No basic settings (so redo_plot is off)."""
        del name, required

    def add_website_data(self, *args, **kwargs):
        """Ignore the website."""


def _field(offset):
    """T at 200 hPa in K, colder than the levels near the South Pole."""
    vals = 216 + offset - 18 * (LAT[:, None] < -65) + 0 * LON[None]
    return xr.DataArray(
        vals,
        dims=("lat", "lon"),
        coords={"lat": LAT, "lon": LON},
        name="T",
        attrs={"units": "K"},
    )


def _multi_dict(ptype="LatLon"):
    """The plot data each case keeps, as plot_map_and_save keeps it."""
    lons, lats = np.meshgrid(LON, LAT)
    base = _field(0)
    out = {}
    for i, case in enumerate(CASES):
        test = _field(1 + i)
        diff = test - base
        cp_info = pu.prep_contour_plot(
            test,
            base,
            diff,
            diff,
            plot_type="global_latlon_map",
            global_latlon_map={
                "contour_levels_range": [204, 230, 2],
                "diff_contour_linspace": [-3, 3, 7],
            },
            colormap="RdBu_r",
        )
        sim = {
            "lons": lons,
            "lats": lats,
            "levels": cp_info["levels_sim"],
            "cmap": cp_info["cmap_sim"],
            "norm": cp_info["norm_sim"],
            "contourf_opt": cp_info,
            "mean": 1.0,
            "max": 2.0,
            "min": 0.5,
        }
        out[case] = {
            SEASON: {
                ptype: {
                    "m_data": {**sim, "da": test.values},
                    "o_data": {**sim, "da": base.values},
                    "diff_data": {
                        **sim,
                        "da": diff.values,
                        "levels": cp_info["levels_diff"],
                        "cmap": cp_info["cmap_diff"],
                        "norm": cp_info["norm_diff"],
                        "d_rmse": 0.25,
                    },
                }
            }
        }
    return out


@pytest.fixture(name="figs")
def _figs(monkeypatch):
    """Keep each row-per-case figure the plotting function closes, to look at
    afterwards (not the postage-stamp ones, see test_stamp_maps)."""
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


def test_values_beyond_levels_extend(tmp_path, figs):
    """Case and baseline panels extend below the levels; differences do not."""
    pf.multi_map_plots(
        tmp_path,
        "T",
        "LatLon",
        CASES,
        [["A", "B"], "Base"],
        [[1, 1], [10, 10]],
        [1, 10],
        _multi_dict(),
        "State",
        _Adf(),
        seasons=[SEASON],
    )
    (fig,) = figs
    sets = [
        coll
        for ax in fig.axes
        for coll in ax.collections
        if isinstance(coll, mpl.contour.ContourSet)
    ]
    # two rows of test, baseline and difference panels:
    assert [cs.extend for cs in sets] == ["min", "min", "neither"] * 2


def _plot_one(tmp_path, figs, ptype="LatLon"):
    """Make one figure of two cases and return it."""
    pf.multi_map_plots(
        tmp_path,
        "T",
        ptype,
        CASES,
        [["A", "B"], "Base"],
        [[1, 2], [10, 20]],
        [3, 30],
        _multi_dict(ptype),
        "State",
        _Adf(),
        seasons=[SEASON],
    )
    (fig,) = figs
    return fig


def test_headers_as_single_case(tmp_path, figs):
    """Test and Baseline headers with years, stats on the right, RMSE above
    the difference panel."""
    fig = _plot_one(tmp_path, figs)
    maps = [ax for ax in fig.axes if hasattr(ax, "projection")][:3]
    left = [ax.get_title(loc="left") for ax in maps]
    assert left[0] == r"$\mathbf{Test}:$A" + "\nyears: 1-10"
    assert left[1] == r"$\mathbf{Baseline}:$Base" + "\nyears: 3-30"
    assert left[2] == r"$\mathbf{Test} - \mathbf{Baseline}$"
    assert maps[0].get_title(loc="right").startswith(r"$\mathbf{Mean:}$")
    assert maps[2].get_title(loc="center") == r"$\mathbf{RMSE:}$ 0.250"


def test_colorbars_have_units(tmp_path, figs):
    """Each colorbar has its units above it, as on the single-case maps."""
    fig = _plot_one(tmp_path, figs)
    cbars = [ax for ax in fig.axes if ax.get_title(loc="left") == "K"]
    assert len(cbars) == 2 * len(CASES)


def test_polar_text_placement(tmp_path, figs):
    """Polar maps have the header in the top-left corner, the stats at the
    lower left, and the RMSE at the lower right, level with the stats' last
    (Min) line, all in 10-point text."""
    fig = _plot_one(tmp_path, figs, "SHPolar")
    diff_ax = [ax for ax in fig.axes if hasattr(ax, "projection")][2]
    texts = {t.get_text(): t for t in diff_ax.texts}
    header = texts[r"$\mathbf{Test} - \mathbf{Baseline}$"]
    assert header.get_position() == (-0.02, 1.0)
    assert header.get_verticalalignment() == "top"
    rmse = texts[r"$\mathbf{RMSE:}$ 0.250"]
    stats = next(t for k, t in texts.items() if k.startswith(r"$\mathbf{Mean:}$"))
    assert rmse.xy == (1.0, 0.0) and stats.xy == (-0.05, 0.0)
    assert rmse.get_horizontalalignment() == "right"
    # the same offset and bottom alignment put their last lines level:
    assert rmse.xyann == stats.xyann
    assert rmse.get_verticalalignment() == stats.get_verticalalignment() == "bottom"
    assert {t.get_fontsize() for t in diff_ax.texts} == {10}


def test_face_area_rmse():
    """The native-grid RMSE weights by face area and leaves out missing faces."""
    rmse = pf._face_area_rmse(  # pylint: disable=protected-access
        [1.0, 3.0, np.nan], [0.0, 0.0, 1.0], [3.0, 1.0, 5.0]
    )
    assert rmse == pytest.approx(np.sqrt((3 * 1 + 1 * 9) / 4))
    # pylint: disable-next=protected-access
    assert np.isnan(pf._face_area_rmse([np.nan], [1.0], [1.0]))


@pytest.mark.parametrize("ptype", ["LatLon", "NHPolar", "SHPolar"])
def test_stamp_maps(tmp_path, ptype):
    """Every case's field and every case's difference, as postage stamps,
    alongside the row-per-case map."""
    pf.multi_map_plots(
        tmp_path,
        "T",
        ptype,
        CASES,
        [["A", "B"], "Base"],
        [[1, 1], [10, 10]],
        [1, 10],
        _multi_dict(ptype),
        "State",
        _Adf(),
        seasons=[SEASON],
    )
    for diff in (False, True):
        stamp = tmp_path / pf.multi_stamp_file_name("T", SEASON, ptype, diff)
        assert stamp.is_file() and stamp.stat().st_size > 0
    # End for
    assert (tmp_path / pf.multi_plot_file_name("T", SEASON, ptype)).is_file()
