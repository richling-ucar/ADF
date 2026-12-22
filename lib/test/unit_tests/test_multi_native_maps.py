"""The multi-case maps with native-grid cases.

The single-case lat/lon and polar maps of a native-grid case (drawn on its
mesh with 'unstructured_plotting') keep their fields for the multi-case
plots as uxarray fields on the mesh.  The multi-case maps and the
postage-stamp maps draw those as rasters of the cells, in the same colors per
level as the contoured lat/lon panels, so one figure can hold native and
lat/lon cases together.
"""

import sys
import types
from pathlib import Path

import pytest  # pylint: disable=import-error

np = pytest.importorskip("numpy")
xr = pytest.importorskip("xarray")
ux = pytest.importorskip("uxarray")
mpl = pytest.importorskip("matplotlib")
mpl.use("Agg")
plt = pytest.importorskip("matplotlib.pyplot")
pytest.importorskip("cartopy")

sys.path.append(str(Path(__file__).parents[2]))

# pylint: disable=import-error,wrong-import-position
import plotting_functions as pf  # noqa: E402

# pylint: enable=import-error,wrong-import-position

YRS = [1, 10]
SEASON = "ANN"
CASES = ["native_case", "latlon_case"]
NICKS = ["NAT", "LL"]
# A coarse mesh, from a 10-degree lat/lon grid of cells:
MESH_LAT = np.arange(-85.0, 90.0, 10.0)
MESH_LON = np.arange(5.0, 360.0, 10.0)
# The lat/lon case's grid:
LAT = np.linspace(-88.5, 88.5, 60)
LON = np.arange(0, 360, 6.0)
SETTINGS = {
    "var_name": "T",
    "season": SEASON,
    "contour_levels_range": [200, 300, 10],
    "diff_contour_linspace": [-3, 3, 7],
    "colormap": "RdBu_r",
}


class _Adf:
    """The bits of AdfDiag the plotting functions use."""

    def __init__(self, unstructured=True):
        self.unstructured_plotting = unstructured
        self.data = types.SimpleNamespace(case_names=CASES, ref_var_nam={"T": "T"})
        self.main_site_paths = {}

    def debug_log(self, msg):
        """Ignore debug messages."""

    @staticmethod
    def get_basic_info(name, required=False):
        """No basic settings (so redo_plot is off)."""
        del name, required

    def add_website_data(self, *args, **kwargs):
        """Ignore the website."""


def _mesh():
    return ux.Grid.from_structured(lon=MESH_LON, lat=MESH_LAT)


def _native(grid, offset):
    """A temperature field on the mesh's cells, warmest at the equator."""
    lat = np.asarray(grid.face_lat)
    vals = 250 + offset + 40 * np.cos(np.deg2rad(lat))
    return ux.UxDataArray(
        xr.DataArray(vals, dims=("n_face",), attrs={"units": "K"}, name="T"),
        uxgrid=grid,
    )


def _latlon(offset):
    vals = 250 + offset + 40 * np.cos(np.deg2rad(LAT))[:, None] * np.ones(LON.size)
    return xr.DataArray(
        vals,
        dims=("lat", "lon"),
        coords={"lat": LAT, "lon": LON},
        attrs={"units": "K"},
        name="T",
    )


@pytest.fixture(name="closed")
def _closed(monkeypatch):
    """Keep each figure the plotting functions close, to look at afterwards."""
    kept = []

    def _keep(fig=None):
        kept.append(fig if isinstance(fig, mpl.figure.Figure) else plt.gcf())

    monkeypatch.setattr(plt, "close", _keep)
    yield kept
    plt.close("all")


def _as_multi(result, nick):
    return {
        "m_data": result[f"{nick} - test"],
        "o_data": result[f"{nick} - base"],
        "diff_data": result[f"{nick} - diff"],
    }


def _single_case(tmp_path, ptype):
    """Each case's single-case map, as the plotting scripts make them; returns
    what each keeps for the multi-case plots."""
    grid = _mesh()
    test, ref = _native(grid, 2.0), _native(grid, 0.0)
    ltest, lref = _latlon(1.0), _latlon(0.0)
    kept = {}
    if ptype == "LatLon":
        wgt = xr.DataArray(np.asarray(grid.face_areas), dims=("n_face",))
        nat = pf.plot_map_and_save(
            _Adf(), tmp_path / "nat.png", NICKS[0], "Base", YRS, YRS,
            test, ref, test - ref, pf.utils.pct_change(test, ref),
            multi_plot_dict={"T": {}}, unstructured_plotting=True, wgt=wgt, **SETTINGS,
        )  # fmt: skip
        lat = pf.plot_map_and_save(
            _Adf(), tmp_path / "ll.png", NICKS[1], "Base", YRS, YRS,
            ltest, lref, ltest - lref, pf.utils.pct_change(ltest, lref),
            multi_plot_dict={"T": {}}, wgt=np.cos(np.deg2rad(LAT)), **SETTINGS,
        )  # fmt: skip
    else:
        hemi = ptype[:2]
        nat = pf.make_polar_plot(
            _Adf(), tmp_path / "nat.png", NICKS[0], "Base", YRS, YRS,
            test, ref, test - ref, hemisphere=hemi, unstructured=True,
            multi_plots=True, **SETTINGS,
        )  # fmt: skip
        lat = pf.make_polar_plot(
            _Adf(), tmp_path / "ll.png", NICKS[1], "Base", YRS, YRS,
            ltest, lref, ltest - lref, hemisphere=hemi, multi_plots=True,
            **SETTINGS,
        )  # fmt: skip
    # End if
    kept[CASES[0]] = {SEASON: {ptype: _as_multi(nat, NICKS[0])}}
    kept[CASES[1]] = {SEASON: {ptype: _as_multi(lat, NICKS[1])}}
    return kept


@pytest.mark.parametrize("ptype", ["LatLon", "NHPolar", "SHPolar"])
def test_native_fields_are_kept(tmp_path, closed, ptype):
    """A native case's single-case map keeps its fields, on the mesh."""
    del closed
    kept = _single_case(tmp_path, ptype)[CASES[0]][SEASON][ptype]
    for key in ("m_data", "o_data", "diff_data"):
        assert isinstance(kept[key]["da"], ux.UxDataArray)
        assert kept[key]["lons"] is None and kept[key]["lats"] is None
        assert np.isfinite(kept[key]["mean"])
    # End for
    assert np.isfinite(kept["diff_data"]["d_rmse"])
    assert np.nanmean(kept["diff_data"]["da"].values) == pytest.approx(2.0)


@pytest.mark.parametrize("ptype", ["LatLon", "NHPolar", "SHPolar"])
def test_mixed_multi_case_maps(tmp_path, closed, ptype):
    """A native and a lat/lon case on one multi-case map: the native row's
    panels are rasters, the lat/lon row's contours, and every panel pair
    gets its colorbar; the postage-stamp maps are made too."""
    multi = _single_case(tmp_path, ptype)
    closed.clear()
    pf.multi_map_plots(
        tmp_path,
        "T",
        ptype,
        CASES,
        [NICKS, "Base"],
        [[1, 1], [10, 10]],
        YRS,
        multi,
        "State",
        _Adf(),
        seasons=[SEASON],
        **{k: v for k, v in SETTINGS.items() if k not in ("season", "var_name")},
    )
    assert (tmp_path / pf.multi_plot_file_name("T", SEASON, ptype)).is_file()
    for diff in (False, True):
        stamp = tmp_path / pf.multi_stamp_file_name("T", SEASON, ptype, diff)
        assert stamp.is_file() and stamp.stat().st_size > 0
    # End for
    (fig,) = [f for f in closed if "Comparison" in f._suptitle.get_text()]
    maps = [ax for ax in fig.axes if hasattr(ax, "projection")]
    assert len(maps) == 6
    native_row, latlon_row = maps[:3], maps[3:]
    assert all(ax.images for ax in native_row)
    assert not any(ax.images for ax in latlon_row)
    assert all(
        isinstance(ax.collections[0], mpl.contour.ContourSet) for ax in latlon_row
    )
    # (test and baseline share one, and the difference has its own, per row):
    cbars = [ax for ax in fig.axes if ax.get_title(loc="left") == "K"]
    assert len(cbars) == 2 * len(CASES)


def test_panel_mappable_prefers_image():
    """A native stamp's colorbar comes from its raster, not the coastlines."""
    fig = plt.figure()
    ax = fig.add_subplot()
    ax.add_collection(mpl.collections.LineCollection([[(0, 0), (1, 1)]]))
    img = ax.imshow(np.ones((2, 2)))
    assert pf._panel_mappable(ax) is img  # pylint: disable=protected-access
    plt.close(fig)


def test_native_run_can_redraw_for_missing_multi_plot(tmp_path):
    """With 'unstructured_plotting' a missing multi-case plot still asks for
    the single-case plot to be made again (for its data)."""
    adf = _Adf(unstructured=True)
    adf.main_site_paths = {"main_site_assets_path": str(tmp_path)}
    assert pf.multi_plot_data_needed(adf, "T", SEASON, "LatLon")
    # but not for a variable the reference does not have:
    assert not pf.multi_plot_data_needed(adf, "Q", SEASON, "LatLon")


@pytest.mark.parametrize(
    "unstructured, native, expected",
    [
        # without 'unstructured_plotting' every case is compared on lat/lon:
        (False, {"native_case": True}, {"native_case": False, "latlon_case": False}),
        # with it, a native case on its mesh; a lat/lon case with a lat/lon
        # reference on lat/lon:
        (True, {"native_case": True}, {"native_case": True, "latlon_case": False}),
        # and a lat/lon case with a native reference on the reference's mesh:
        (
            True,
            {"native_case": True, "Base": True},
            {"native_case": True, "latlon_case": True},
        ),
    ],
)
def test_on_mesh(unstructured, native, expected):
    """Which cases are compared on a mesh, case by case."""
    # pylint: disable-next=import-error,import-outside-toplevel
    import plotting_utils as pu

    adf = _Adf(unstructured=unstructured)
    adf.native_grid = native
    adf.data.ref_case_label = "Base"
    assert {case: pu.on_mesh(adf, case) for case in CASES} == expected


@pytest.mark.parametrize("lev", [False, True])
def test_zonal_axis_pole_to_pole(lev):
    """A zonal plot of native data binned by latitude (bin centres at
    +-89) runs from -90 to 90, as one on a lat/lon grid does."""
    lat = np.arange(-89.0, 90.0, 2.0)
    if lev:
        levs = np.array([200.0, 500.0, 850.0])
        data = xr.DataArray(
            np.ones((levs.size, lat.size)) * lat,
            dims=("lev", "lat"),
            coords={"lev": levs, "lat": lat},
            attrs={"units": "K"},
        )
    else:
        data = xr.DataArray(lat, dims=("lat",), coords={"lat": lat})
    # End if
    fig, ax = plt.subplots()
    pf.zonal_plot(data["lat"], data, ax=ax)
    assert ax.get_xlim() == (-90.0, 90.0)
    plt.close(fig)
