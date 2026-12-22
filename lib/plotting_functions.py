"""
Generic computation and plotting helper functions

Functions
---------
make_polar_plot(adfobj, wks, case_nickname, base_nickname,
                case_climo_yrs, baseline_climo_yrs, d1, d2, difference=None,
                pctchange=None, domain=None, hemisphere=None, obs=False, **kwargs)
    Make a stereographic polar plot for the given data and hemisphere.
plot_map_and_save(adfobj, wks, case_nickname, base_nickname,
                  case_climo_yrs, baseline_climo_yrs,
                  mdlfld, obsfld, diffld, pctld, obs=False, **kwargs)
    Map plots of `mdlfld`, `obsfld`, and their difference, `diffld`.
    With ``vector=True`` in kwargs it plots a vector field instead
    (this replaces the old ``plot_map_vect_and_save``).
zonal_plot(lat, data, ax=None, color=None, **kwargs)
    Make a line plot or pressure-latitude plot of `data`.
meridional_plot(lon, data, ax=None, color=None, **kwargs)
    Make a line plot or pressure-longitude plot of `data`.
prep_contour_plot
    Preparation for making contour plots.
plot_zonal_mean_and_save(adfobj, wks, case_nickname, base_nickname,
                         case_climo_yrs, baseline_climo_yrs,
                         adata, bdata, has_lev, log_p, obs=False, **kwargs)
    zonal mean plot
plot_meridional_mean_and_save(adfobj, wks, case_nickname, base_nickname,
                              case_climo_yrs, baseline_climo_yrs, adata, bdata,
                              has_lev, log_p=False, latbounds=None, obs=False, **kwargs)
    meridional mean plot
square_contour_difference
    Produce filled contours of fld1, fld2, and their difference with square axes.
"""

# This module collects many plotting functions, so allow it to be long:
# pylint: disable=too-many-lines

# ++++++++++++++++++++++++++++++
# Import standard python modules
# ++++++++++++++++++++++++++++++

import inspect
from typing import Optional

import warnings  # use to warn user about missing files.

# +++++++++++++++++++++++++++++++++++++++++++++++++
# import non-standard python modules, including ADF
# +++++++++++++++++++++++++++++++++++++++++++++++++

from pathlib import Path
import numpy as np
from numpy import ma
import xarray as xr
import matplotlib as mpl
from matplotlib import gridspec
import cartopy.crs as ccrs

# nice formatting for tick labels
from cartopy.mpl.ticker import LongitudeFormatter, LatitudeFormatter
from cartopy.util import add_cyclic_point
from mpl_toolkits.axes_grid1.inset_locator import inset_axes
from matplotlib.lines import Line2D
from matplotlib.ticker import FuncFormatter
from matplotlib.ticker import MaxNLocator
from matplotlib.ticker import MultipleLocator
import uxarray as ux  # need npl 2024a or later

from adf_base import AdfError
import plotting_utils as plot_utils
import adf_utils as utils

# Format warning messages:
warnings.formatwarning = utils.my_formatwarning

# Set non-X-window backend for matplotlib:
mpl.use("Agg")

# Now import pyplot (must come after the backend is set above):
import matplotlib.pyplot as plt  # pylint: disable=wrong-import-order,ungrouped-imports

EMPTY_MESSAGE = "No Valid\nData Points"
props = {"boxstyle": "round", "facecolor": "wheat", "alpha": 0.9}


# Set seasonal ranges:
seasons = {
    "ANN": np.arange(1, 13, 1),
    "DJF": [12, 1, 2],
    "JJA": [6, 7, 8],
    "MAM": [3, 4, 5],
    "SON": [9, 10, 11],
}

CBAR_SIZE = 8
CBAR_LABELPAD = 5

# to_raster gained pixel_mapping / return_pixel_mapping after uxarray v2025.6.0
_RASTER_HAS_PIXEL_MAPPING = (
    "pixel_mapping"
    in inspect.signature(
        getattr(ux.UxDataArray, "to_raster", lambda self, ax: None)
    ).parameters
)

# pixel -> face mappings, reused across panels, seasons and variables
_PIXEL_MAPPINGS = {}

#################
# HELPER FUNCTIONS
#################


def _pixel_mapping_key(uxda, ax):
    """Key identifying when a pixel mapping can be reused.

    A mapping is only valid for the same grid, projection, axes extent and
    axes pixel size. Grids are reloaded for every variable, so the grid is
    identified by its size and a few node coordinates rather than object identity.
    """
    grid = uxda.uxgrid
    grid_id = (
        grid.n_face,
        grid.n_node,
        float(grid.node_lon[0]),
        float(grid.node_lat[0]),
        float(grid.node_lon[-1]),
        float(grid.node_lat[-1]),
    )
    return (
        grid_id,
        ax.projection.proj4_init,
        tuple(np.round(ax.get_xlim() + ax.get_ylim(), 6)),
        tuple(int(v) for v in ax.bbox.bounds[2:]),
    )


def raster_with_mapping(uxda, ax):
    """Rasterize unstructured data onto a GeoAxes, reusing a cached pixel mapping.

    Parameters
    ----------
    uxda : uxarray.UxDataArray
        Face-centered data to rasterize.
    ax : cartopy.mpl.geoaxes.GeoAxes
        Axes to rasterize onto; set its extent (e.g. ``set_global``) first.

    Returns
    -------
    numpy.ndarray
        Rasterized data, for use with ``ax.imshow``.

    Notes
    -----
    Mappings are cached in ``_PIXEL_MAPPINGS`` for the life of the process, keyed
    on grid, projection, extent and axes pixel size, so the pixel -> face search
    runs once per grid and panel layout for an entire ADF run. Falls back to a
    plain ``to_raster`` call when uxarray is too old to support mappings.
    """
    if not _RASTER_HAS_PIXEL_MAPPING:
        return uxda.to_raster(ax=ax)
    key = _pixel_mapping_key(uxda, ax)
    pixel_mapping = _PIXEL_MAPPINGS.get(key)
    if pixel_mapping is None:
        raster, _PIXEL_MAPPINGS[key] = uxda.to_raster(ax=ax, return_pixel_mapping=True)
        return raster
    return uxda.to_raster(ax=ax, pixel_mapping=pixel_mapping)


def _raster_colors(cmap, norm, contour_levs, extend="neither"):
    """Colormap and norm that color a native-grid raster as contourf colors lat/lon.

    Parameters
    ----------
    cmap : str or matplotlib.colors.Colormap
        the panel's colormap, as from :func:`plotting_utils.prep_contour_plot`
    norm : matplotlib.colors.Normalize or None
        the panel's norm, as given to ``contourf`` for a lat/lon field;
        ``None`` maps the levels linearly
    contour_levs : numpy.ndarray
        sorted, unique contour levels (at least two)
    extend : {"neither", "min", "max", "both"}, optional
        whether values beyond the first or last level get the colormap's
        under or over color, as for ``contourf``

    Returns
    -------
    tuple
        ``(cmap, norm)``: a colormap with one color per band between levels
        (plus the under/over colors) and the matching
        :class:`matplotlib.colors.BoundaryNorm`, which also gives the colorbar
        its extension arrows.

    Notes
    -----
    ``contourf`` colors each band with ``cmap(norm(midpoint))``.  A raster
    drawn with a plain linear norm instead spreads the colormap evenly over
    the range, which ignores the configured levels: the default % levels are
    packed near zero, so a 5-10% change came out almost white on the mesh
    while the lat/lon panel colored it clearly.
    """
    cmap_obj = mpl.colormaps[cmap] if isinstance(cmap, str) else cmap
    levels = np.asarray(contour_levs, dtype=float)
    if norm is None:
        norm = mpl.colors.Normalize(vmin=levels[0], vmax=levels[-1])
    colors = list(cmap_obj(norm(0.5 * (levels[:-1] + levels[1:]))))
    if extend in ("min", "both"):
        colors.insert(0, cmap_obj.get_under())
    if extend in ("max", "both"):
        colors.append(cmap_obj.get_over())
    return mpl.colors.from_levels_and_colors(levels, colors, extend=extend)


def _is_native(field):
    """Whether a field kept for the multi-case plots is on a native grid."""
    return isinstance(field, ux.UxDataArray)


# pylint: disable-next=too-many-arguments
def _draw_multi_field(ax, case, levels, cmap, norm, extend, proj_kw):
    """Draw one multi-case map panel and return what its colorbar is made from.

    ``case`` is a field kept for the multi-case plots (see
    :func:`plot_map_and_save` and :func:`make_polar_plot`).  A lat/lon field
    is contoured; a native-grid one (a :class:`uxarray.UxDataArray`, with no
    ``lons``/``lats``) is drawn as a raster of its cells in the same colors
    per level, as on its single-case plot, so one figure can mix the two.
    The axes' extent must already be set for a native field.  With fewer
    than two levels (e.g. a case identical to the baseline) the panel is
    left white with a note.
    """
    contour_levs = np.unique(np.asarray(levels))
    empty = len(contour_levs) < 2
    if _is_native(case["da"]):
        raster = raster_with_mapping(case["da"], ax)
        if empty:
            img = ax.imshow(
                raster,
                cmap=mpl.colors.ListedColormap(["w"]),
                origin="lower",
                extent=ax.get_xlim() + ax.get_ylim(),
            )
        else:
            rcmap, rnorm = _raster_colors(cmap, norm, contour_levs, extend)
            img = ax.imshow(
                raster,
                cmap=rcmap,
                norm=rnorm,
                origin="lower",
                extent=ax.get_xlim() + ax.get_ylim(),
            )
        # End if
    else:
        field = ma.masked_invalid(case["da"])
        if empty:
            img = ax.contourf(case["lons"], case["lats"], field, colors="w", **proj_kw)
        else:
            img = ax.contourf(
                case["lons"],
                case["lats"],
                field,
                levels=levels,
                cmap=cmap,
                norm=norm,
                extend=extend,
                **proj_kw,
            )
        # End if
    # End if
    if empty:
        ax.text(0.4, 0.4, EMPTY_MESSAGE, transform=ax.transAxes, bbox=props)
    # End if
    return img


def _show_pct_panel(kwargs):
    """Return whether to draw the percent-difference panel.

    Parameters
    ----------
    kwargs : dict
        the variable's settings from the variable defaults; ``pct_diff_panel``
        is looked up in the plot type's section first, then at the top level

    Returns
    -------
    bool
        ``True`` for ``pct_diff_panel: true``; ``False`` otherwise, including
        when ``pct_diff_panel`` is not set.

    Warns
    -----
    UserWarning
        When ``pct_diff_panel`` is neither true nor false.

    Notes
    -----
    The panel is off by default: a percent change is only meaningful for a
    field that does not change sign (precipitation, humidity, cloud amount,
    cloud forcing, aerosol).  For one that does (U, V, TAUX, TAUY, RESTOM) it
    is unbounded wherever the baseline crosses zero, and for temperature or
    pressure in absolute units it is ~0 everywhere.  ``true`` draws the panel
    whatever the values: a large percent change of a one-signed field is a
    real difference (a model's double ITCZ against GPCP), and the colour scale
    saturates.
    """
    section = kwargs.get(kwargs["plot_type"], {}) if "plot_type" in kwargs else {}
    if isinstance(section, dict) and "pct_diff_panel" in section:
        setting = section["pct_diff_panel"]
    else:
        setting = kwargs.get("pct_diff_panel", False)
    if setting is True:
        return True
    if setting not in (None, False):
        warnings.warn(
            f"\tWARNING: pct_diff_panel must be true or false, not {setting!r};"
            " leaving the percent difference panel out."
        )
    return False


def polar_domain(hemisphere, domain=None):
    """The region a polar map covers, ``[west, east, south, north]``.

    Parameters
    ----------
    hemisphere : str
        "NH", "SH", "Arctic" or "Antarctic"
    domain : list, optional
        returned as is when given

    Returns
    -------
    list
        45-90N for "NH", 50-90N for "Arctic", 45-90S otherwise
    """
    if domain is not None:
        return domain
    if hemisphere.upper() == "NH":
        return [-180, 180, 45, 90]
    if hemisphere.upper() == "ARCTIC":
        return [-180, 180, 50, 90]
    return [-180, 180, -90, -45]


def _header_stats(panel_stats, idx):
    """The (mean, max, min, native) given for a panel, or None.

    Parameters
    ----------
    panel_stats : dict or None
        as from :meth:`AdfData.header_stats`: the test (0) and reference (1)
        panels' numbers over the cells where both have data, from the native
        grid for a native case
    idx : int
        the panel

    Returns
    -------
    tuple or None
        ``(mean, max, min, native)``, or None to compute them from the field
    """
    if not panel_stats or idx not in panel_stats:
        return None
    return panel_stats[idx]


def _stats_text(mean, vmax, vmin, native=False):
    """Mean/Max/Min lines for a panel header, noting native-grid numbers."""
    text = f"Mean: {mean:5.2f}\nMax: {vmax:5.2f}\nMin: {vmin:5.2f}"
    return text + "\n(native grid)" if native else text


def _face_area_rmse(fld1, fld2, areas):
    """RMSE of two native-grid fields, weighted by the face areas.

    Faces where either field is missing are left out; NaN if none are left.
    """
    sq = (np.asarray(fld1, dtype=float) - np.asarray(fld2, dtype=float)) ** 2
    areas = np.broadcast_to(np.asarray(areas, dtype=float), sq.shape)
    good = np.isfinite(sq) & np.isfinite(areas)
    if not good.any() or areas[good].sum() <= 0:
        return np.nan
    return float(np.sqrt((areas[good] * sq[good]).sum() / areas[good].sum()))


# pylint: disable-next=too-many-arguments,too-many-positional-arguments,too-many-locals
def _pct_of_region_means(test, base, domain, unstructured=False):
    """Percent change of the regional area means of `test` and `base`.

    Over the cells where both have data, with the weights of
    `utils.domain_stats`; the headline number of a polar percent panel.
    """
    both = np.isfinite(test) & np.isfinite(base)
    if isinstance(test, ux.UxDataArray):
        test_both = ux.UxDataArray(test.where(both), uxgrid=test.uxgrid)
        base_both = ux.UxDataArray(base.where(both), uxgrid=base.uxgrid)
    else:
        test_both, base_both = test.where(both), base.where(both)
    mean_t = utils.domain_stats(test_both, domain, unstructured)[0]
    mean_b = utils.domain_stats(base_both, domain, unstructured)[0]
    if not np.isfinite(mean_b) or mean_b == 0:
        return np.nan
    return 100.0 * (mean_t - mean_b) / abs(mean_b)


def make_polar_plot(
    adfobj,
    wks,
    case_nickname,
    base_nickname,
    case_climo_yrs,
    baseline_climo_yrs,
    d1: xr.DataArray,
    d2: xr.DataArray,
    difference: Optional[xr.DataArray] = None,
    pctchange: Optional[xr.DataArray] = None,
    domain: Optional[list] = None,
    hemisphere: Optional[str] = None,
    obs=False,
    unstructured=False,
    **kwargs,
):
    """Make a stereographic polar plot for the given data and hemisphere.

    Parameters
    ----------
    wks : str or Path
        output file path
    case_nickname : str
        short case name for `d1`
    base_nickname : str
        short case name for `d2`
    case_climo_yrs : list
        years for case `d1`, used for annotation
    baseline_climo_yrs : list
        years for case `d2`, used for annotation
    d1, d2 : xr.DataArray
        input data, must contain dimensions `lat` and `lon`
    difference : xr.DataArray, optional
        data to use as the difference, otherwise `d2 - d1`
    pctchange : xr.DataArray, optional data to use as the percent change
    domain : list, optional
        the domain to plot, specified as
        [west_longitude, east_longitude, south_latitude, north_latitude]
        Defaults to pole to 45-degrees, all longitudes
    hemisphere : {'NH', 'SH', 'Arctic', 'Antarctic'}, optional
        Hemsiphere to plot ('Arctic'/'Antarctic' are the land diagnostics' names)
    unstructured : bool, optional
        True when `d1`, `d2` (and the difference fields) are on a native grid
        (uxarray), which is drawn as a raster instead of contoured.
    kwargs : dict, optional
        variable-dependent options for plots, See Notes.  A ``multi_plots``
        entry asks for the plotted fields to be returned.

    Returns
    -------
    dict
        The plotted fields, kept for the multi-case plots, keyed by
        ``"<case_nickname> - test"``, ``"... - base"`` and ``"... - diff"``.
        Empty unless ``multi_plots`` is in kwargs.  Native-grid fields are kept
        on the domain's cells, as :class:`uxarray.UxDataArray` with no coordinates.

    Notes
    -----
    - Uses contourf (a raster for native-grid data). No contour lines (yet).
    - kwargs is checked for:
        + `colormap`
        + `contour_levels`
        + `contour_levels_range`
        + `diff_contour_levels`
        + `diff_contour_range`
        + `diff_colormap`
        + `units`
    """
    if difference is None:
        dif = d2 - d1
    else:
        dif = difference

    if pctchange is None:
        # d1 is the test case and d2 the baseline:
        pct = utils.pct_change(d1, d2)
    else:
        pct = pctchange

    # Mask NaN's and Inf's (e.g. division by zero), so they are not plotted.
    # On a native grid as well: the raster leaves missing faces blank, as for
    # the other three panels, where 0 would draw the ocean of a land field as
    # "no change" (and pull the panel's mean towards 0).  Rebuilt on the same
    # grid, as xarray operations can hand back a plain DataArray:
    if isinstance(pct, ux.UxDataArray):
        pct = ux.UxDataArray(pct.where(np.isfinite(pct)), uxgrid=pct.uxgrid)
    else:
        pct = pct.where(np.isfinite(pct))

    # The land diagnostics name the hemispheres "Arctic" and "Antarctic":
    if hemisphere.upper() in ("NH", "ARCTIC"):
        proj = ccrs.NorthPolarStereo()
    elif hemisphere.upper() in ("SH", "ANTARCTIC"):
        proj = ccrs.SouthPolarStereo()
    else:
        raise AdfError(
            "[make_polar_plot] hemisphere not specified, must be NH, SH, "
            f"Arctic or Antarctic; hemisphere set as {hemisphere}"
        )

    domain = polar_domain(hemisphere, domain)

    if not unstructured:
        # statistics for annotation (these are scalars):
        d1_region_mean, d1_region_max, d1_region_min = utils.domain_stats(d1, domain)
        d2_region_mean, d2_region_max, d2_region_min = utils.domain_stats(d2, domain)
        dif_region_mean, dif_region_max, dif_region_min = utils.domain_stats(
            dif, domain
        )
        pct_region_mean, pct_region_max, pct_region_min = utils.domain_stats(
            pct, domain
        )
        pct_region_mean = _pct_of_region_means(d1, d2, domain)

        # downsize to the specified region; makes plotting/rendering/saving much faster
        d1 = d1.sel(lat=slice(domain[2], domain[3]))
        d2 = d2.sel(lat=slice(domain[2], domain[3]))
        dif = dif.sel(lat=slice(domain[2], domain[3]))
        pct = pct.sel(lat=slice(domain[2], domain[3]))
        # area-weighted RMSE over the region, for the difference panel:
        d_rmse = utils.wgt_rmse(d1, d2, np.cos(np.radians(d1.lat)))

        # add cyclic point to the data for better-looking plot
        d1_cyclic, lon_cyclic = add_cyclic_point(d1, coord=d1.lon)
        d2_cyclic, _ = add_cyclic_point(
            d2, coord=d2.lon
        )  # since we can take difference, assume same longitude coord.
        dif_cyclic, _ = add_cyclic_point(dif, coord=dif.lon)
        pct_cyclic, _ = add_cyclic_point(pct, coord=pct.lon)

        wrap_fields = (d1_cyclic, d2_cyclic, pct_cyclic, dif_cyclic)
    else:
        # Native grid: keep the cells whose centres are in the domain
        indices = np.where(
            (d1.uxgrid.face_lat.values >= domain[2])
            & (d1.uxgrid.face_lat.values <= domain[3])
        )[0]
        # area-weighted RMSE over the region, for the difference panel:
        d_rmse = _face_area_rmse(
            d1.values[..., indices],
            d2.values[..., indices],
            d1.uxgrid.face_areas.values[indices],
        )
        d1 = d1.isel(n_face=indices)
        d2 = d2.isel(n_face=indices)
        pct = pct.isel(n_face=indices)
        dif = dif.isel(n_face=indices)

        wrap_fields = (d1, d2, pct, dif)

        # statistics for annotation (these are scalars):
        d1_region_mean, d1_region_max, d1_region_min = utils.domain_stats(
            d1, domain, unstructured
        )
        d2_region_mean, d2_region_max, d2_region_min = utils.domain_stats(
            d2, domain, unstructured
        )
        dif_region_mean, dif_region_max, dif_region_min = utils.domain_stats(
            dif, domain, unstructured
        )
        pct_region_mean, pct_region_max, pct_region_min = utils.domain_stats(
            pct, domain, unstructured
        )
        pct_region_mean = _pct_of_region_means(d1, d2, domain, unstructured)

    # -- deal with optional plotting arguments that might provide variable-dependent choices
    kwargs["adfobj"] = adfobj
    cp_info = plot_utils.prep_contour_plot(d1, d2, dif, pct, **kwargs)
    units = cp_info["units_label"]
    diff_units = cp_info["diff_units_label"]
    pct_units = cp_info["pct_units_label"]

    if not unstructured:
        lons, lats = plot_utils.transform_coordinates_for_projection(
            proj, lon_cyclic, d1.lat
        )  # Explicit coordinate transform

    # controlling DPI improves raster plots for unstructured data, but it does slow things down
    fig = plt.figure(figsize=(10, 10), dpi=300)
    gs = mpl.gridspec.GridSpec(2, 4, wspace=0.9)

    # Whether the percent panel is drawn: only if pct_diff_panel turns it on:
    show_pct = _show_pct_panel(kwargs)

    # Test and baseline on the top row; below them the percent and difference
    # panels side by side, or the difference panel alone, centred:
    ax1 = plt.subplot(gs[0, :2], projection=proj)
    ax2 = plt.subplot(gs[0, 2:], projection=proj)
    if show_pct:
        ax3 = plt.subplot(gs[1, :2], projection=proj)
        ax4 = plt.subplot(gs[1, 2:], projection=proj)
    else:
        # No percent panel: its slot is None, so the field indices stay the same
        ax3 = None
        ax4 = plt.subplot(gs[1, 1:3], projection=proj)
    axs = [ax1, ax2, ax3, ax4]

    for a in (a for a in axs if a is not None):
        # __Follow the cartopy gallery example to make circular__:
        # Compute a circle in axes coordinates, which we can use as a boundary
        # for the map. We can pan/zoom as much as we like - the boundary will be
        # permanently circular.
        theta = np.linspace(0, 2 * np.pi, 100)
        center, radius = [0.5, 0.5], 0.5
        verts = np.vstack([np.sin(theta), np.cos(theta)]).T
        circle = mpl.path.Path(verts * radius + center)
        a.set_boundary(circle, transform=a.transAxes)
        # Set before plotting, so native-grid rasters cover only the domain
        a.set_extent(domain, ccrs.PlateCarree())
        a.coastlines()
        a.gridlines(
            draw_labels=False,
            crs=ccrs.PlateCarree(),
            lw=1,
            color="gray",
            y_inline=True,
            xlocs=range(-180, 180, 90),
            ylocs=range(-80, 90, 10),
        )

    means = []
    mins = []
    maxs = []

    means.extend([d1_region_mean, d2_region_mean, pct_region_mean, dif_region_mean])
    mins.extend([d1_region_min, d2_region_min, pct_region_min, dif_region_min])
    maxs.extend([d1_region_max, d2_region_max, pct_region_max, dif_region_max])
    # Given numbers (kwargs "panel_stats", see AdfData.header_stats) replace
    # the test and reference panels', and the % panel's Mean follows them:
    natives = [False] * 4
    panel_stats = kwargs.get("panel_stats")
    for idx in (0, 1):
        given = _header_stats(panel_stats, idx)
        if given is not None:
            means[idx], maxs[idx], mins[idx], natives[idx] = given
    if _header_stats(panel_stats, 0) and _header_stats(panel_stats, 1):
        means[2] = 100.0 * (means[0] - means[1]) / abs(means[1]) if means[1] else np.nan

    pctdiff_idx = 2
    diff_idx = 3
    imgs = []

    # Loop over data arrays to make plots
    for i, a in enumerate(wrap_fields):
        if axs[i] is None:  # the percent panel, left out
            imgs.append(None)
            continue
        if i == diff_idx:
            levels = cp_info["levels_diff"]
            cmap = cp_info["cmap_diff"]
            norm = cp_info["norm_diff"]
            extend = cp_info["extend_diff"]
        elif i == pctdiff_idx:
            levels = cp_info["levels_pctdiff"]
            cmap = cp_info["cmap_pctdiff"]
            norm = cp_info["norm_pctdiff"]
            extend = cp_info["extend_pctdiff"]
        else:
            levels = cp_info["levels_sim"]
            cmap = cp_info["cmap_sim"]
            norm = cp_info["norm_sim"]
            extend = cp_info["extend_sim"]

        contour_levs = np.unique(np.array(levels))
        if unstructured:
            # Native grid: draw a raster of the cells (extent is already set)
            raster = raster_with_mapping(a, axs[i])
            if len(contour_levs) < 2:
                # e.g. a field that is zero everywhere in the region (crop
                # variables near the poles): no levels to scale the colors by
                img = axs[i].imshow(
                    raster,
                    cmap=cmap,
                    origin="lower",
                    extent=axs[i].get_xlim() + axs[i].get_ylim(),
                )
                axs[i].text(
                    0.4, 0.4, EMPTY_MESSAGE, transform=axs[i].transAxes, bbox=props
                )
            else:
                # The same colors per level as the lat/lon (contourf) panels:
                rcmap, rnorm = _raster_colors(cmap, norm, contour_levs, extend)
                img = axs[i].imshow(
                    raster,
                    cmap=rcmap,
                    norm=rnorm,
                    origin="lower",
                    extent=axs[i].get_xlim() + axs[i].get_ylim(),
                )
            # End if
            imgs.append(img)
        elif len(contour_levs) < 2:
            imgs.append(axs[i].contourf(lons, lats, a, colors="w"))
            axs[i].text(0.4, 0.4, EMPTY_MESSAGE, transform=axs[i].transAxes, bbox=props)
        else:
            imgs.append(
                axs[i].contourf(
                    lons,
                    lats,
                    a,
                    levels=levels,
                    cmap=cmap,
                    norm=norm,
                    extend=extend,
                    **cp_info["contourf_opt"],
                )
            )

        # Set stats for title
        stats = _stats_text(means[i], maxs[i], mins[i], natives[i])
        axs[i].text(-0.05, 0.0, stats, transform=axs[i].transAxes, fontsize=CBAR_SIZE)
        if i == diff_idx and np.isfinite(d_rmse):
            axs[i].text(
                1.05,
                0.0,
                f"RMSE: {d_rmse:.3f}",
                transform=axs[i].transAxes,
                fontsize=CBAR_SIZE,
                ha="right",
            )
        # End if

    # End for

    # Set Main title for subplots:
    var_name = kwargs["var_name"]
    if "lev" in kwargs:
        vert_lev = kwargs["lev"]
        var_name = f"{var_name} at {vert_lev} hPa"
    st = fig.suptitle(
        f"{var_name}: {kwargs['season']}",
        fontsize=14,
        fontfamily=["DejaVu Sans", "Liberation Sans", "sans-serif"],
    )
    st.set_y(0.95)

    # Set plot titles
    case_title = (
        r"$\mathbf{Test}:$"
        + f"{case_nickname}\nyears: {case_climo_yrs[0]}-{case_climo_yrs[-1]}"
    )
    axs[0].set_title(case_title, loc="left", fontsize=8)  # fontsize=ti_font_size

    if obs:
        obs_var = kwargs["obs_var_name"]
        obs_title = kwargs["obs_file"][:-3]
        base_title = (
            r"$\mathbf{Baseline}:$"
            + obs_title
            + "\n"
            + r"$\mathbf{Variable}:$"
            + f"{obs_var}"
        )
        axs[1].set_title(base_title, loc="left", fontsize=8)  # fontsize=ti_font_size
    else:
        base_title = (
            r"$\mathbf{Baseline}:$"
            + f"{base_nickname}\nyears: {baseline_climo_yrs[0]}-{baseline_climo_yrs[-1]}"
        )
        axs[1].set_title(base_title, loc="left", fontsize=8)

    if show_pct:
        axs[2].set_title(
            "Test % Diff Baseline", loc="left", fontsize=8, fontweight="bold"
        )
    axs[3].set_title(r"$\mathbf{Test} - \mathbf{Baseline}$", loc="left", fontsize=8)

    # __COLORBARS__
    cb_mean_ax = inset_axes(
        axs[1],
        width="5%",
        height="90%",  # height : 90%
        loc="lower left",
        bbox_to_anchor=(1.05, 0.05, 1, 1),
        bbox_transform=ax2.transAxes,
        borderpad=0,
    )
    cbar = fig.colorbar(imgs[0], cax=cb_mean_ax, **cp_info["colorbar_opt"])
    cbar.ax.set_title(units, fontsize=CBAR_SIZE, pad=CBAR_LABELPAD, loc="left")
    cbar.ax.tick_params(labelsize=CBAR_SIZE)

    cb_diff_ax = inset_axes(
        axs[3],
        width="5%",
        height="90%",  # height : 90%
        loc="lower left",
        bbox_to_anchor=(1.05, 0.05, 1, 1),
        bbox_transform=ax4.transAxes,
        borderpad=0,
    )

    if show_pct:
        cb_pct_ax = inset_axes(
            axs[2],
            width="5%",
            height="90%",  # height : 90%
            loc="lower left",
            bbox_to_anchor=(1.05, 0.05, 1, 1),
            bbox_transform=ax3.transAxes,
            borderpad=0,
        )
        pctdiff_cbar = fig.colorbar(
            imgs[2], cax=cb_pct_ax, **cp_info["pct_colorbar_opt"]
        )
        pctdiff_cbar.ax.set_title(
            pct_units, fontsize=CBAR_SIZE, pad=CBAR_LABELPAD, loc="left"
        )
        pctdiff_cbar.ax.tick_params(labelsize=CBAR_SIZE)

    diff_cbar = fig.colorbar(imgs[3], cax=cb_diff_ax, **cp_info["diff_colorbar_opt"])
    diff_cbar.ax.set_title(
        diff_units, fontsize=CBAR_SIZE, pad=CBAR_LABELPAD, loc="left"
    )
    diff_cbar.ax.tick_params(labelsize=CBAR_SIZE)

    # Say why a percent panel that was asked for is not there:

    # Save files
    fig.savefig(wks, bbox_inches="tight", dpi=300)

    # Close figures to avoid memory issues:
    plt.close(fig)

    # Keep the plotted fields for the multi-case plots: projected lat/lon
    # coordinates, or for a native grid the fields on the domain's cells
    # (uxarray, with no coordinates), drawn as rasters there:
    multi = {}
    if "multi_plots" in kwargs:
        if unstructured:
            fields, lons, lats, wgt = (d1, d2, dif), None, None, None
        else:
            fields = (d1_cyclic, d2_cyclic, dif_cyclic)
            wgt = np.cos(np.radians(d1.lat))
        # End if
        sim_opts = {
            "levels": cp_info["levels_sim"],
            "cmap": cp_info["cmap_sim"],
            "norm": cp_info["norm_sim"],
        }
        diff_opts = {
            "levels": cp_info["levels_diff"],
            "cmap": cp_info["cmap_diff"],
            "norm": cp_info["norm_diff"],
            "d_rmse": d_rmse,
        }
        # (the numbers shown on this plot's headers, so the two plots agree):
        for label, fld, opts, idx in (
            ("test", fields[0], sim_opts, 0),
            ("base", fields[1], sim_opts, 1),
            ("diff", fields[2], diff_opts, diff_idx),
        ):
            multi[f"{case_nickname} - {label}"] = {
                "da": fld,
                "lons": lons,
                "lats": lats,
                **opts,
                "contourf_opt": cp_info,
                "wgt": wgt,
                "mean": means[idx],
                "max": maxs[idx],
                "min": mins[idx],
            }
        # End for
    # End if

    return multi


#######


# pylint: disable-next=too-many-arguments,too-many-positional-arguments,too-many-locals
def plot_map_and_save(
    adfobj,
    wks,
    case_nickname,
    base_nickname,
    case_climo_yrs,
    baseline_climo_yrs,
    mdlfld,
    obsfld,
    diffld,
    pctld,
    obs=False,
    *,
    vmdlfld=None,
    vobsfld=None,
    vdiffld=None,
    multi_plot_dict=None,
    **kwargs,
):
    """This plots mdlfld, obsfld, diffld in a 3-row panel plot of maps.

    Parameters
    ----------
    wks : str or Path
        output file path
    case_nickname : str
        short name for case
    base_nickname : str
        short name for base case
    case_climo_yrs : list
        list of years in case climatology, used for annotation
    baseline_climo_yrs : list
        list of years in base case climatology, used for annotation
    mdlfld : xarray.DataArray
        input data for case
    obsfld : xarray.DataArray
        input data for base case
    diffld : xarray.DataArray
        input difference data
    pctld : xarray.DataArray
        input percent difference data
    obs : bool, optional
        True when the baseline is observations
    vmdlfld, vobsfld, vdiffld : xarray.DataArray, optional
        meridional components of a vector field, for a vector plot. The zonal
        components are then ``mdlfld``, ``obsfld`` and ``diffld``.
        The percent difference panel is not drawn for vector plots.
    multi_plot_dict : dict, optional
        The multi-case plot data of the calling script; if given (and not
        empty), the plotted fields are returned for the multi-case plots.
    kwargs : dict, optional
        variable-specific options, See Notes

    Returns
    -------
    dict
        The plotted fields, kept for the multi-case plots, keyed by
        ``"<case_nickname> - test"``, ``"... - base"`` and ``"... - diff"``.
        Empty unless ``multi_plot_dict`` is given and the map is a scalar one
        (the multi-case plots do not support vector maps yet).  Native-grid
        fields are kept as :class:`uxarray.UxDataArray` with no coordinates.
        A ``"<case_nickname> - prctdiff"`` entry is kept as well.

    Notes
    -----
    kwargs expected to be a variable-specific section,
    possibly provided by an ADF Variable Defaults YAML file.
    Currently it is inspected for:
    - colormap -> str, name of matplotlib colormap
    - contour_levels -> list of explict values or a tuple: (min, max, step)
    - diff_colormap
    - diff_contour_levels
    - tiString -> str, Title String
    - tiFontSize -> int, Title Font Size
    - mpl -> dict, This should be any matplotlib kwargs that should be passed along.
      Keep reading:
        + Organize these by the mpl function. In this function (`plot_map_and_save`)
          we will check for an entry called `subplots`, `contourf`, and `colorbar`.
          So the YAML might looks something like:
          ```
           mpl:
             subplots:
               figsize: (3, 9)
             contourf:
               levels: 15
               cmap: Blues
             colorbar:
               shrink: 0.4
          ```
        + This is experimental, and if you find yourself doing much with this, you
          probably should write a new plotting script that does not rely on this module.
    When these are not provided, colormap is set to 'coolwarm' and limits/levels are
    set by data range.
    """

    kwargs["adfobj"] = adfobj
    vector = vmdlfld is not None

    # Native-grid (uxarray) fields are drawn as rasters, weighted by their
    # cell weights ('wgt', see adf_utils.cell_weights) -- see global_latlon_map:
    unstructured = kwargs.get("unstructured_plotting", False)
    # Only set for vector plots (when the V components are given):
    skip = sim_mags = diff_mag = None
    udif_wrap = vdif_wrap = umdl_wrap = vmdl_wrap = uobs_wrap = vobs_wrap = None
    mdl_mag = obs_mag = None

    if unstructured:
        wgt = kwargs["wgt"]
        if vector:
            # The grid the data are on (a lat/lon case put onto the
            # reference's mesh has no 'mesh_file' of its own):
            grid = getattr(mdlfld, "uxgrid", None)
            if grid is None:
                grid = ux.open_grid(kwargs["mesh_file"])
            # cell centres, for the vector arrows:
            lons = grid.face_lon.values
            lats = grid.face_lat.values
            umdl_wrap, vmdl_wrap = mdlfld, vmdlfld
            uobs_wrap, vobs_wrap = obsfld, vobsfld
            udif_wrap, vdif_wrap = diffld, vdiffld
            # Vector magnitudes (the difference from the model and baseline
            # magnitudes, to get the correct sign):
            mdl_mag = np.sqrt(mdlfld**2 + vmdlfld**2)
            obs_mag = np.sqrt(obsfld**2 + vobsfld**2)
            diff_mag = mdl_mag - obs_mag
            sim_mags = [mdl_mag, obs_mag]
            wrap_fields = (mdl_mag, obs_mag, diff_mag)
            stat_fields = {0: mdl_mag, 1: obs_mag, 2: diff_mag}
            d_rmse = utils.wgt_rmse(mdl_mag, obs_mag, wgt)
        else:
            fields = tuple(
                fld.reset_coords(drop=True) for fld in (mdlfld, obsfld, pctld, diffld)
            )
            wrap_fields = fields
            stat_fields = dict(enumerate(fields))
            d_rmse = utils.wgt_rmse(fields[0], fields[1], wgt)
        # End if
    elif vector:
        # too many vectors to see well, so prune by striding through data:
        skip = (slice(None, None, 5), slice(None, None, 8))

        lat = mdlfld["lat"]

        # add cyclic longitude:
        umdl_wrap, lon = add_cyclic_point(mdlfld, coord=mdlfld["lon"])
        vmdl_wrap, _ = add_cyclic_point(vmdlfld, coord=vmdlfld["lon"])
        uobs_wrap, _ = add_cyclic_point(obsfld, coord=obsfld["lon"])
        vobs_wrap, _ = add_cyclic_point(vobsfld, coord=vobsfld["lon"])
        udif_wrap, _ = add_cyclic_point(diffld, coord=diffld["lon"])
        vdif_wrap, _ = add_cyclic_point(vdiffld, coord=vdiffld["lon"])
        upct_wrap, _ = add_cyclic_point(pctld, coord=pctld["lon"])

        # create mesh for plots:
        lons, lats = np.meshgrid(lon, lat)

        # Calculate vector magnitudes.
        # Please note that the difference field needs
        # to be calculated from the model and obs fields
        # in order to get the correct sign:
        mdl_mag_ma = np.sqrt(umdl_wrap**2 + vmdl_wrap**2)
        obs_mag_ma = np.sqrt(uobs_wrap**2 + vobs_wrap**2)

        # Convert vector magnitudes to xarray DataArrays:
        mdl_mag = xr.DataArray(mdl_mag_ma)
        obs_mag = xr.DataArray(obs_mag_ma)
        sim_mags = [mdl_mag, obs_mag]
        diff_mag = mdl_mag - obs_mag

        wrap_fields = (umdl_wrap, uobs_wrap, udif_wrap, upct_wrap)

        # get statistics from the non-wrapped vector magnitudes, so the
        # cyclic point is not counted twice:
        wgt = np.cos(np.radians(lat))
        mdl_mag_nowrap = np.sqrt(mdlfld**2 + vmdlfld**2)
        obs_mag_nowrap = np.sqrt(obsfld**2 + vobsfld**2)
        stat_fields = {
            0: mdl_mag_nowrap,
            1: obs_mag_nowrap,
            2: mdl_mag_nowrap - obs_mag_nowrap,
        }
        d_rmse = utils.wgt_rmse(
            mdl_mag_nowrap, obs_mag_nowrap, wgt
        )  # correct weighted RMSE for (lat,lon) fields
    else:
        # preprocess
        # - assume all three fields have same lat/lon
        lat = obsfld["lat"]
        wgt = np.cos(np.radians(lat))
        mwrap, lon = add_cyclic_point(mdlfld, coord=mdlfld["lon"])
        owrap, _ = add_cyclic_point(obsfld, coord=obsfld["lon"])
        dwrap, _ = add_cyclic_point(diffld, coord=diffld["lon"])
        pwrap, _ = add_cyclic_point(pctld, coord=pctld["lon"])
        wrap_fields = (mwrap, owrap, pwrap, dwrap)
        # mesh for plots:
        lons, lats = np.meshgrid(lon, lat)

        # get statistics (from non-wrapped)
        stat_fields = {0: mdlfld, 1: obsfld, 2: pctld, 3: diffld}
        d_rmse = utils.wgt_rmse(
            mdlfld, obsfld, wgt
        )  # correct weighted RMSE for (lat,lon) fields.

    # We should think about how to do plot customization and defaults.
    if "tiFontSize" in kwargs:
        ti_font_size = kwargs.pop("tiFontSize")
    else:
        ti_font_size = 8
    # End if

    # generate dictionary of contour plot settings:
    cp_info = plot_utils.prep_contour_plot(mdlfld, obsfld, diffld, pctld, **kwargs)
    units = cp_info["units_label"]
    diff_units = cp_info["diff_units_label"]
    pct_units = cp_info["pct_units_label"]

    # specify the central longitude for the plot
    central_longitude = kwargs.get("central_longitude", 180)

    # create figure object
    # controlling DPI improves raster plots for unstructured data, but it does slow things down
    fig = plt.figure(figsize=(14, 8), dpi=300)

    # Whether the percent panel is drawn: only if pct_diff_panel turns it on.
    # Never for vectors.
    show_pct = not vector and _show_pct_panel(kwargs)

    # LAYOUT WITH GRIDSPEC
    # Test and baseline on the top row; below them the percent and difference
    # panels side by side, or the difference panel alone, centred.  Each map
    # spans 2 of 4 columns, so all are the same size and unstructured plots
    # share one pixel mapping.
    gs = mpl.gridspec.GridSpec(2, 4, wspace=0.7, hspace=0.2)
    proj = ccrs.PlateCarree(central_longitude=central_longitude)
    ax1 = plt.subplot(gs[0, :2], projection=proj, **cp_info["subplots_opt"])
    ax2 = plt.subplot(gs[0, 2:], projection=proj, **cp_info["subplots_opt"])

    if vector:
        ax3 = plt.subplot(gs[1, 1:3], projection=proj, **cp_info["subplots_opt"])
        ax = [ax1, ax2, ax3]
    elif show_pct:
        ax3 = plt.subplot(gs[1, :2], projection=proj, **cp_info["subplots_opt"])
        ax4 = plt.subplot(gs[1, 2:], projection=proj, **cp_info["subplots_opt"])
        ax = [ax1, ax2, ax3, ax4]
    else:
        # No percent panel: its slot is None, so the field indices stay the same
        ax4 = plt.subplot(gs[1, 1:3], projection=proj, **cp_info["subplots_opt"])
        ax = [ax1, ax2, None, ax4]

    img = []  # contour plots

    # formatting for tick labels
    lon_formatter = LongitudeFormatter(
        number_format="0.0f", degree_symbol="", dateline_direction_label=False
    )
    # The latitude formatter is wrapped in a FuncFormatter so cartopy never
    # attaches it to the axis: an attached cartopy formatter reprojects every
    # tick through PROJ, and PROJ >= 9.8 returns NaN for points near the poles
    # on a PlateCarree with a non-zero central longitude.  For PlateCarree
    # the projected y-coordinate already equals latitude, so no reprojection
    # is needed.
    lat_formatter = FuncFormatter(
        lambda lat, pos, fmt=LatitudeFormatter(
            number_format="0.0f", degree_symbol=""
        ): fmt(lat, pos)
    )

    if vector:  # no percent difference panel for vectors
        pctdiff_idx = None
        diff_idx = 2
    else:
        pctdiff_idx = 2 if show_pct else None
        diff_idx = 3

    levels = cmap = norm = extend = None
    # Only the fields that have a panel: a lat/lon vector plot also carries the
    # percent field, which it does not draw.
    for i, a in enumerate(wrap_fields[: len(ax)]):
        if ax[i] is None:  # the percent panel, left out
            img.append(None)
            continue
        if i == diff_idx:
            levels = cp_info["levels_diff"]
            cmap = cp_info["cmap_diff"]
            extend = cp_info["extend_diff"]
            if vector:
                # Get difference limits, in order to plot the correct range:
                min_diff_val = np.min(diff_mag)
                max_diff_val = np.max(diff_mag)

                # Color normalization for difference
                if min_diff_val < 0 < max_diff_val:
                    norm = mpl.colors.TwoSlopeNorm(
                        vmin=min_diff_val, vmax=max_diff_val, vcenter=0.0
                    )
                else:
                    norm = mpl.colors.Normalize(vmin=min_diff_val, vmax=max_diff_val)
                # End if
            else:
                norm = cp_info["norm_diff"]
        if (
            not vector
        ):  # non vector lat/lon gets percent diff as third (2) index For now, JR
            if i == pctdiff_idx:
                levels = cp_info["levels_pctdiff"]
                cmap = cp_info["cmap_pctdiff"]
                extend = cp_info["extend_pctdiff"]
                norm = cp_info["norm_pctdiff"]
        if i in [0, 1]:
            levels = cp_info["levels_sim"]
            cmap = cp_info["cmap_sim"]
            norm = cp_info["norm_sim"]
            extend = cp_info["extend_sim"]

        contour_levs = np.unique(np.array(levels))
        if unstructured:
            # Native grid: draw a raster of the cells (on the test case's grid)
            fld_ux = ux.UxDataArray(a, uxgrid=mdlfld.uxgrid)
            ax[i].set_global()
            raster = raster_with_mapping(fld_ux, ax[i])
            if len(contour_levs) < 2:
                # e.g. a field that is zero everywhere: no levels to scale by
                raster_img = ax[i].imshow(
                    raster,
                    cmap=cmap,
                    origin="lower",
                    extent=ax[i].get_xlim() + ax[i].get_ylim(),
                )
                ax[i].text(
                    0.4, 0.4, EMPTY_MESSAGE, transform=ax[i].transAxes, bbox=props
                )
            else:
                # The same colors per level as the lat/lon (contourf) panels:
                rcmap, rnorm = _raster_colors(cmap, norm, contour_levs, extend)
                raster_img = ax[i].imshow(
                    raster,
                    cmap=rcmap,
                    norm=rnorm,
                    origin="lower",
                    extent=ax[i].get_xlim() + ax[i].get_ylim(),
                )
            # End if
            img.append(raster_img)
            if vector:
                # Arrows at every 20th cell; test, baseline, difference vectors:
                ufld, vfld = (
                    (umdl_wrap, vmdl_wrap),
                    (uobs_wrap, vobs_wrap),
                    (udif_wrap, vdif_wrap),
                )[i]
                every = np.arange(0, ufld.sizes["n_face"], 20)
                ax[i].quiver(
                    lons[every],
                    lats[every],
                    ufld.isel(n_face=every),
                    vfld.isel(n_face=every),
                    transform=ccrs.PlateCarree(),
                    cmap="Reds",
                )
            # End if
        elif len(contour_levs) < 2:
            img.append(
                ax[i].contourf(
                    lons,
                    lats,
                    a,
                    colors="w",
                    transform=ccrs.PlateCarree(),
                    transform_first=True,
                )
            )
            ax[i].text(0.4, 0.4, EMPTY_MESSAGE, transform=ax[i].transAxes, bbox=props)
        else:
            if vector:
                if i == diff_idx:
                    img.append(
                        ax[i].contourf(
                            lons,
                            lats,
                            diff_mag,
                            transform=ccrs.PlateCarree(),
                            transform_first=True,
                            norm=norm,
                            cmap="PuOr",
                            alpha=0.5,
                            extend=extend,
                        )
                    )
                    ax[i].quiver(
                        lons[skip],
                        lats[skip],
                        udif_wrap[skip],
                        vdif_wrap[skip],
                        transform=ccrs.PlateCarree(),
                    )
                if i in [0, 1]:
                    img.append(
                        ax[i].contourf(
                            lons,
                            lats,
                            sim_mags[i],
                            cmap="Greys",
                            transform=ccrs.PlateCarree(),
                            transform_first=True,
                            extend=extend,
                        )
                    )
                    # Test vectors on the test panel, baseline vectors on the baseline one:
                    if i == 0:
                        ufld, vfld = umdl_wrap, vmdl_wrap
                    else:
                        ufld, vfld = uobs_wrap, vobs_wrap
                    ax[i].quiver(
                        lons[skip],
                        lats[skip],
                        ufld[skip],
                        vfld[skip],
                        sim_mags[i].values[skip],
                        transform=ccrs.PlateCarree(),
                        cmap="Reds",
                    )
            else:
                img.append(
                    ax[i].contourf(
                        lons,
                        lats,
                        a,
                        levels=levels,
                        cmap=cmap,
                        norm=norm,
                        transform=ccrs.PlateCarree(),
                        transform_first=True,
                        extend=extend,
                        **cp_info["contourf_opt"],
                    )
                )
        # End if

    var_name = kwargs["var_name"]
    if "lev" in kwargs:
        vert_lev = kwargs["lev"]
        var_name = f"{var_name} at {vert_lev} hPa"
    st = fig.suptitle(
        f"{var_name}: {kwargs['season']}",
        fontsize=14,
        fontfamily=["DejaVu Sans", "Liberation Sans", "sans-serif"],
    )
    st.set_y(0.98)

    # Set plot titles
    case_title = (
        r"$\mathbf{Test}:$"
        + f"{case_nickname}\nyears: {case_climo_yrs[0]}-{case_climo_yrs[-1]}"
    )
    ax[0].set_title(case_title, loc="left", fontsize=ti_font_size)

    if obs:
        obs_var = kwargs["obs_var_name"]
        obs_title = kwargs["obs_file"][:-3]
        base_title = (
            r"$\mathbf{Baseline}:$"
            + obs_title
            + "\n"
            + r"$\mathbf{Variable}:$"
            + f"{obs_var}"
        )
        ax[1].set_title(base_title, loc="left", fontsize=ti_font_size)
    else:
        base_title = (
            r"$\mathbf{Baseline}:$"
            + f"{base_nickname}\nyears: {baseline_climo_yrs[0]}-{baseline_climo_yrs[-1]}"
        )
        ax[1].set_title(base_title, loc="left", fontsize=ti_font_size)

    # Set stats: area-weighted (cos(lat)) mean, as for the other ADF plots.
    # Vector plots give the stats of the vector magnitudes:
    # The percent panel's Mean is the percent change of the area means, which
    # cells with a tiny baseline cannot swamp (see utils.pct_change_of_means):
    # Given numbers (kwargs "panel_stats", see AdfData.header_stats) replace
    # the test and reference panels': over the cells where both have data, and
    # from the native grid for a native case drawn on lat/lon.
    panel_stats = None if vector else kwargs.get("panel_stats")
    header_nums = {}  # (mean, max, min) shown on each panel, for the multi-case plots
    for i, fld in stat_fields.items():
        if ax[i] is None:
            continue
        given = _header_stats(panel_stats, i)
        if given is not None:
            text = _stats_text(*given)
            header_nums[i] = given[:3]
        else:
            if i == 2 and not vector:
                if _header_stats(panel_stats, 0) and _header_stats(panel_stats, 1):
                    m_test, m_ref = panel_stats[0][0], panel_stats[1][0]
                    mean = 100.0 * (m_test - m_ref) / abs(m_ref) if m_ref else np.nan
                else:
                    mean = utils.pct_change_of_means(
                        stat_fields[0], stat_fields[1], weights=wgt
                    )
            else:
                mean = utils.spatial_average(fld, weights=wgt).item()
            header_nums[i] = (mean, fld.max().item(), fld.min().item())
            text = _stats_text(*header_nums[i])
        ax[i].set_title(text, loc="right", fontsize=ti_font_size)

    if show_pct:
        ax[pctdiff_idx].set_title(
            "Test % Diff Baseline", loc="left", fontsize=ti_font_size, fontweight="bold"
        )
    ax[diff_idx].set_title(f"RMSE: {d_rmse:.3f}", fontsize=ti_font_size)
    ax[diff_idx].set_title(
        r"$\mathbf{Test} - \mathbf{Baseline}$", loc="left", fontsize=ti_font_size
    )

    for a in ax:
        if a is None:
            continue
        a.tick_params(axis="both", labelsize=8)
        a.spines["geo"].set_linewidth(1.5)  # cartopy's recommended method
        a.coastlines()
        a.set_xticks(np.linspace(-180, 120, 6), crs=ccrs.PlateCarree())
        # Latitude ticks are set in projected coordinates (equal to latitude
        # for PlateCarree) to avoid PROJ returning NaN at the poles:
        a.set_yticks(np.linspace(-90, 90, 7))
        a.tick_params("both", length=5, width=1.5, which="major")
        a.tick_params("both", length=5, width=1.5, which="minor")
        a.xaxis.set_major_formatter(lon_formatter)
        a.yaxis.set_major_formatter(lat_formatter)

    # __COLORBARS__
    cb_mean_ax = inset_axes(
        ax[1],
        width="5%",
        height="100%",
        loc="lower left",
        bbox_to_anchor=(1.02, 0, 1, 1),
        bbox_transform=ax2.transAxes,
        borderpad=0,
    )
    cbar = fig.colorbar(img[1], cax=cb_mean_ax, **cp_info["colorbar_opt"])
    cbar.ax.set_title(units, fontsize=CBAR_SIZE, pad=CBAR_LABELPAD, loc="left")
    cbar.ax.tick_params(labelsize=CBAR_SIZE)

    if show_pct:
        cb_pct_ax = inset_axes(
            ax[pctdiff_idx],
            width="5%",
            height="100%",
            loc="lower left",
            bbox_to_anchor=(1.02, 0, 1, 1),
            bbox_transform=ax3.transAxes,
            borderpad=0,
        )
        pctdiff_cbar = fig.colorbar(
            img[pctdiff_idx], cax=cb_pct_ax, **cp_info["pct_colorbar_opt"]
        )
        pctdiff_cbar.ax.set_title(
            pct_units, fontsize=CBAR_SIZE, pad=CBAR_LABELPAD, loc="left"
        )
        pctdiff_cbar.ax.tick_params(labelsize=CBAR_SIZE)

    cb_diff_ax = inset_axes(
        ax[diff_idx],
        width="5%",
        height="100%",
        loc="lower left",
        bbox_to_anchor=(1.02, 0, 1, 1),
        bbox_transform=ax[diff_idx].transAxes,
        borderpad=0,
    )
    diff_cbar = fig.colorbar(
        img[diff_idx], cax=cb_diff_ax, **cp_info["diff_colorbar_opt"]
    )
    diff_cbar.ax.set_title(
        diff_units, fontsize=CBAR_SIZE, pad=CBAR_LABELPAD, loc="left"
    )
    diff_cbar.ax.tick_params(labelsize=CBAR_SIZE)

    # Say why a percent panel that was asked for is not there:

    # Write final figure to file
    fig.savefig(wks, bbox_inches="tight", dpi=300)

    # Close plots:
    plt.close()

    # Keep the plotted fields for the multi-case plots (scalar maps only;
    # vector maps are not supported by them).  Native-grid fields are kept
    # on the test case's mesh (uxarray, with no coordinates), and drawn as
    # rasters there.
    # The panel numbers are those shown on this plot's headers, so that the
    # two plots agree (and are not worked out twice):
    multi = {}
    if multi_plot_dict and (not vector):
        panel_opts = {
            0: ("test", "levels_sim", "cmap_sim", "norm_sim"),
            1: ("base", "levels_sim", "cmap_sim", "norm_sim"),
            3: ("diff", "levels_diff", "cmap_diff", "norm_diff"),
        }
        for i, (label, lev_key, cmap_key, norm_key) in panel_opts.items():
            fld = stat_fields[i]
            if i in header_nums:
                mean, vmax, vmin = header_nums[i]
            else:
                mean = utils.spatial_average(fld, weights=wgt).item()
                vmax, vmin = fld.max().item(), fld.min().item()
            # End if
            multi[f"{case_nickname} - {label}"] = {
                "da": (
                    ux.UxDataArray(wrap_fields[i], uxgrid=mdlfld.uxgrid)
                    if unstructured
                    else wrap_fields[i]
                ),
                "lons": None if unstructured else lons,
                "lats": None if unstructured else lats,
                "levels": cp_info[lev_key],
                "cmap": cp_info[cmap_key],
                "norm": cp_info[norm_key],
                "contourf_opt": cp_info,
                "wgt": wgt,
                "mean": mean,
                "max": vmax,
                "min": vmin,
            }
        # End for
        multi[f"{case_nickname} - diff"]["d_rmse"] = d_rmse
    # End if

    return multi


#######
def ux_to_lat_binned(da, bins=2):
    """
    Spread native-grid (uxarray) data into latitude bins.

    Each cell's value goes into the bin of its centre latitude; everywhere
    else is NaN.  A zonal mean over the remaining cell dimension
    (``adf_utils.zonal_mean_xr``) then gives the mean of the cells in each bin.

    Parameters
    ----------
    da : uxarray.UxDataArray
        Data on the mesh, with the cell dimension last.
    bins : int or float, optional
        Bin width in degrees latitude (default 2).

    Returns
    -------
    xarray.DataArray
        With a ``lat`` dimension of bin centres before the cell dimension.
    """
    lat = np.asarray(da.uxgrid.face_lat)

    lat_bins = np.arange(-90, 90 + bins, bins)
    lat_mid = 0.5 * (lat_bins[:-1] + lat_bins[1:])

    bin_index = np.clip(np.digitize(lat, lat_bins) - 1, 0, len(lat_mid) - 1)

    face_dim = da.dims[-1]

    da_vals = da.values

    new_shape = (*da_vals.shape[:-1], len(lat_mid), da_vals.shape[-1])

    out = np.full(new_shape, np.nan, dtype=float)

    for i in range(len(lat_mid)):
        mask = bin_index == i
        out[..., i, mask] = da_vals[..., mask]

    new_dims = (*da.dims[:-1], "lat", face_dim)

    coords = {}

    for dim in da.dims[:-1]:
        coords[dim] = da.coords[dim]

    coords["lat"] = lat_mid
    coords[face_dim] = np.arange(len(lat))

    return xr.DataArray(out, dims=new_dims, coords=coords, name=da.name, attrs=da.attrs)


def ux_to_lon_binned(da, bins=2):
    """
    Spread native-grid (uxarray) data into longitude bins.

    As :func:`ux_to_lat_binned`, by centre longitude (0-360); a mean over the
    cell dimension (:func:`meridional_mean_xr`) then gives the mean of the
    cells in each bin.

    Parameters
    ----------
    da : uxarray.UxDataArray
        Data on the mesh: ``(n_face)`` or ``(lev, n_face)``.
    bins : int or float, optional
        Bin width in degrees longitude (default 2).

    Returns
    -------
    xarray.DataArray
        ``(lon, n_face)`` or ``(lev, lon, n_face)``.

    Raises
    ------
    ValueError
        For data with more than two dimensions.
    """
    da_vals = np.array(da)
    lon = np.array(da.uxgrid.face_lon)
    lon = (lon + 360) % 360  # converts -180→180 into 0→360

    lon_bins = np.arange(0, 360 + bins, bins)
    lon_mid = 0.5 * (lon_bins[:-1] + lon_bins[1:])
    bin_index = np.clip(np.digitize(lon, lon_bins) - 1, 0, len(lon_mid) - 1)

    # --- 1D case ---
    if da_vals.ndim == 1:
        out = np.full((len(lon_mid), len(lon)), np.nan)

        for i in range(len(lon_mid)):
            mask = bin_index == i
            out[i, mask] = da_vals[mask]

        dims = ["lon", "n_face"]
        coords = {"lon": lon_mid}

    # --- 2D case ---
    elif da_vals.ndim == 2:
        nlev = da_vals.shape[0]
        out = np.full((nlev, len(lon_mid), len(lon)), np.nan, dtype=float)

        for i in range(len(lon_mid)):
            mask = bin_index == i
            out[:, i, mask] = da_vals[:, mask]

        dims = ["lev", "lon", "n_face"]
        coords = {"lev": da["lev"].values, "lon": lon_mid}

    else:
        raise ValueError("Only 1D or 2D supported")

    coords["n_face"] = np.arange(len(lon))
    da_attrs = da.attrs.copy()
    da_attrs["lon_orig"] = np.array(da.uxgrid.face_lon)
    return xr.DataArray(out, dims=dims, coords=coords, name=da.name, attrs=da_attrs)


def meridional_mean_xr(fld):
    """Average over all dimensions except `lev` and `lon`.

    Parameters
    ----------
    fld : xarray.DataArray
        The data.

    Returns
    -------
    xarray.DataArray
        `fld` averaged over every other dimension.

    Raises
    ------
    IOError
        If `fld` is not an xarray DataArray.
    """
    if isinstance(fld, xr.DataArray):
        davgovr = [dim for dim in fld.dims if dim not in ("lev", "lon")]
    else:
        raise IOError("meridional_mean_xr requires Xarray DataArray input.")
    return fld.mean(dim=davgovr)


def _lat_band(fld, latbounds):
    """The part of `fld` within the latitudes of the slice `latbounds`.

    Parameters
    ----------
    fld : xarray.DataArray or uxarray.UxDataArray
        Data with a `lat` dimension, or on an unstructured mesh.
    latbounds : slice
        ``slice(south, north)``, in degrees.

    Returns
    -------
    xarray.DataArray or uxarray.UxDataArray
        `fld` restricted to the latitude band; on a mesh, to the cells whose
        centres lie within it.
    """
    south, north = sorted((latbounds.start, latbounds.stop))
    if hasattr(fld, "uxgrid"):
        face_lat = fld.uxgrid.face_lat.values
        return fld.isel(n_face=np.where((face_lat >= south) & (face_lat <= north))[0])
    # By value rather than with .sel, so either latitude ordering works:
    return fld.isel(lat=((fld.lat >= south) & (fld.lat <= north)).values)


def zonal_plot(lat, data, ax=None, color=None, **kwargs):
    """Make zonal plot

    Determine which kind of zonal plot is needed based
    on the input variable's dimensions.

    Parameters
    ----------
    lat
        latitude
    data
        input data
    ax : Axes, optional
        axes object to use
    color : str or mpl color specification
        color for the curve
    kwargs : dict, optional
        plotting options

    Notes
    -----
    Checks if there is a `lev` dimension to determine if
    it is a lat-pres plot or a line plot.
    """
    if ax is None:
        ax = plt.gca()
    if "lev" in data.dims:
        img, ax = plot_utils.zonal_plot_preslat(ax, lat, data["lev"], data, **kwargs)
        _pole_to_pole(ax, lat)
        return img, ax
    ax = plot_utils.zonal_plot_line(ax, lat, data, color, **kwargs)
    _pole_to_pole(ax, lat)
    return ax


def _pole_to_pole(ax, lat):
    """Run a global zonal plot's latitude axis from pole to pole.

    Native-grid data binned by latitude (see :func:`ux_to_lat_binned`) ends
    at the outermost bins' centres (89 degrees for 2-degree bins), while a
    lat/lon grid usually reaches 90, so without this their plots' axes (and
    the -90/90 tick labels) differ.  Data not reaching 80 degrees on both
    sides (e.g. a region) keeps its own range.
    """
    lats = np.asarray(lat, dtype=float)
    if lats.size and np.nanmin(lats) <= -80 and np.nanmax(lats) >= 80:
        ax.set_xlim(-90, 90)
    # End if


def meridional_plot(lon, data, ax=None, color=None, **kwargs):
    """Make meridional plot

    Determine which kind of meridional plot is needed based
    on the input variable's dimensions.


    Parameters
    ----------
    lon
        longitude
    data
        input data
    ax : Axes, optional
        axes object to use
    color : str or mpl color specification
        color for the curve
    kwargs : dict, optional
        plotting options

    Notes
    -----
    Checks if there is a `lev` dimension to determine if
    it is a lon-pres plot or a line plot.
    """
    if ax is None:
        ax = plt.gca()
    if "lev" in data.dims:
        img, ax = plot_utils.meridional_plot_preslon(
            ax, lon, data["lev"], data, **kwargs
        )
        return img, ax
    ax = plot_utils.meridional_plot_line(ax, lon, data, color, **kwargs)
    return ax


#######


# pylint: disable-next=too-many-arguments,too-many-positional-arguments
def plot_zonal_mean_and_save(
    adfobj,
    wks,
    case_nickname,
    base_nickname,
    case_climo_yrs,
    baseline_climo_yrs,
    adata,
    bdata,
    has_lev,
    log_p,
    obs=False,
    **kwargs,
):
    """This is the default zonal mean plot

    Parameters
    ----------
    adata : data to plot ([lev], lat, [lon]).
            The vertical coordinate (lev) must be pressure levels.
    bdata : baseline or observations to plot adata against.

        - For 2-d variables (reduced to (lat,)):
          + 2 panels: (top) zonal mean, (bottom) difference
        - For 3-D variables (reduced to (lev,lat)):
          + 3 panels: (top) zonal mean adata, (middle) zonal mean bdata, (bottom) difference
          + pcolormesh/contour plot
    kwargs -> optional dictionary of plotting options
             ** Expecting this to be variable-specific section, possibly provided by
             ADF Variable Defaults YAML file.**
    - colormap -> str, name of matplotlib colormap
    - contour_levels -> list of explict values or a tuple: (min, max, step)
    - diff_colormap
    - diff_contour_levels
    - tiString -> str, Title String
    - tiFontSize -> int, Title Font Size
    - mpl -> dict, This should be any matplotlib kwargs that should be passed along.
      Keep reading:
        + Organize these by the mpl function. In this function (`plot_map_and_save`)
          we will check for an entry called `subplots`, `contourf`, and `colorbar`.
          So the YAML might looks something like:
          ```
           mpl:
             subplots:
               figsize: (3, 9)
             contourf:
               levels: 15
               cmap: Blues
             colorbar:
               shrink: 0.4
          ```
    - multi_plots -> if present, the plotted zonal means are returned
      for the multi-case plots.

    Returns
    -------
    dict
        The plotted zonal means, kept for the multi-case plots, keyed by
        ``"<case_nickname> - test"``, ``"... - base"`` and ``"... - diff"``.
        Empty unless ``multi_plots`` is in kwargs.
    """
    kwargs["adfobj"] = adfobj

    multi = {}

    # style the plot:
    # We should think about how to do plot customization and defaults.
    # Here I'll just pop off a few custom ones, and then pass the rest into mpl.
    ti_font_size = kwargs.pop("tiFontSize", 8)

    # Native-grid data is binned by latitude first:
    if kwargs.get("unstructured_plotting", False):
        adata = ux_to_lat_binned(adata)
        bdata = ux_to_lat_binned(bdata)

    azm = utils.zonal_mean_xr(adata)
    bzm = utils.zonal_mean_xr(bdata)
    diff = azm - bzm

    # percent change, blank where the baseline is ~zero (see utils.pct_change):
    pct = utils.pct_change(azm, bzm)

    # generate dictionary of contour plot settings:
    cp_info = plot_utils.prep_contour_plot(azm, bzm, diff, pct, **kwargs)
    units = cp_info["units_label"]
    diff_units = cp_info["diff_units_label"]
    pct_units = cp_info["pct_units_label"]
    levels_diff = cp_info["levels_diff"]
    cmap_diff = cp_info["cmap_diff"]
    norm_diff = cp_info["norm_diff"]
    extend_diff = cp_info["extend_diff"]

    levels_pctdiff = cp_info["levels_pctdiff"]
    cmap_pctdiff = cp_info["cmap_pctdiff"]
    norm_pctdiff = cp_info["norm_pctdiff"]
    extend_pctdiff = cp_info["extend_pctdiff"]

    levels_sim = cp_info["levels_sim"]
    cmap_sim = cp_info["cmap_sim"]
    norm_sim = cp_info["norm_sim"]
    extend_sim = cp_info["extend_sim"]

    # Set plot titles
    case_title = (
        r"$\mathbf{Test}:$"
        + f"{case_nickname}\nyears: {case_climo_yrs[0]}-{case_climo_yrs[-1]}"
    )

    if obs:
        obs_var = kwargs["obs_var_name"]
        obs_title = kwargs["obs_file"][:-3]
        base_title = (
            r"$\mathbf{Baseline}:$"
            + obs_title
            + "\n"
            + r"$\mathbf{Variable}:$"
            + f"{obs_var}"
        )
    else:
        base_title = (
            r"$\mathbf{Baseline}:$"
            + f"{base_nickname}\nyears: {baseline_climo_yrs[0]}-{baseline_climo_yrs[-1]}"
        )
    if has_lev:
        # Generate zonal plot:
        # Whether the percent panel is drawn: only if pct_diff_panel turns it on:
        show_pct = _show_pct_panel(kwargs)
        fig, ax = plt.subplots(
            figsize=(8, 10 if show_pct else 7.5),
            nrows=4 if show_pct else 3,
            constrained_layout=True,
            sharey=True,
            **cp_info["subplots_opt"],
        )

        contour_levs = np.unique(np.array(levels_sim))
        alat = adata["lat"]
        blat = bdata["lat"]

        levs_diff = np.unique(np.array(levels_diff))
        levs_pct_diff = np.unique(np.array(levels_pctdiff))
        cbar_labelpad_zonal = 5
        if len(contour_levs) < 2:
            img0, ax[0] = zonal_plot(alat, azm, ax=ax[0])
            ax[0].text(0.4, 0.4, EMPTY_MESSAGE, transform=ax[0].transAxes, bbox=props)
            img1, ax[1] = zonal_plot(blat, bzm, ax=ax[1])
            ax[1].text(0.4, 0.4, EMPTY_MESSAGE, transform=ax[1].transAxes, bbox=props)
        else:
            img0, ax[0] = zonal_plot(
                alat,
                azm,
                ax=ax[0],
                norm=norm_sim,
                cmap=cmap_sim,
                levels=levels_sim,
                extend=extend_sim,
                **cp_info["contourf_opt"],
            )
            img1, ax[1] = zonal_plot(
                blat,
                bzm,
                ax=ax[1],
                norm=norm_sim,
                cmap=cmap_sim,
                levels=levels_sim,
                extend=extend_sim,
                **cp_info["contourf_opt"],
            )

            cb_mean_ax = inset_axes(
                ax[0],
                width="2%",
                height="100%",
                loc="lower left",
                bbox_to_anchor=(1.02, 0, 1, 1),
                bbox_transform=ax[0].transAxes,
                borderpad=0,
            )
            cbar0 = fig.colorbar(
                img0, cax=cb_mean_ax, location="right", **cp_info["colorbar_opt"]
            )
            cbar0.ax.set_title(
                units, fontsize=CBAR_SIZE, pad=cbar_labelpad_zonal, loc="left"
            )
            cbar0.ax.tick_params(labelsize=CBAR_SIZE)

            cb_mean_ax = inset_axes(
                ax[1],
                width="2%",
                height="100%",
                loc="lower left",
                bbox_to_anchor=(1.02, 0, 1, 1),
                bbox_transform=ax[1].transAxes,
                borderpad=0,
            )
            cbar1 = fig.colorbar(
                img1, cax=cb_mean_ax, location="right", **cp_info["colorbar_opt"]
            )
            cbar1.ax.set_title(
                units, fontsize=CBAR_SIZE, pad=cbar_labelpad_zonal, loc="left"
            )
            cbar1.ax.tick_params(labelsize=CBAR_SIZE)
        # End if

        if len(levs_diff) < 2:
            img2, ax[2] = zonal_plot(alat, diff, ax=ax[2])
            ax[2].text(0.4, 0.4, EMPTY_MESSAGE, transform=ax[2].transAxes, bbox=props)
        else:
            img2, ax[2] = zonal_plot(
                alat,
                diff,
                ax=ax[2],
                norm=norm_diff,
                cmap=cmap_diff,
                levels=levels_diff,
                extend=extend_diff,
                **cp_info["contourf_opt"],
            )
            diffcb_mean_ax = inset_axes(
                ax[2],
                width="2%",
                height="100%",
                loc="lower left",
                bbox_to_anchor=(1.02, 0, 1, 1),
                bbox_transform=ax[2].transAxes,
                borderpad=0,
            )
            diff_cbar = fig.colorbar(
                img2,
                cax=diffcb_mean_ax,
                location="right",
                **cp_info["diff_colorbar_opt"],
            )
            diff_cbar.ax.set_title(
                diff_units, fontsize=CBAR_SIZE, pad=cbar_labelpad_zonal, loc="left"
            )
            diff_cbar.ax.tick_params(labelsize=CBAR_SIZE)

        if show_pct:
            if len(levs_pct_diff) < 2:
                img3, ax[3] = zonal_plot(alat, pct, ax=ax[3])
                ax[3].text(
                    0.4, 0.4, EMPTY_MESSAGE, transform=ax[3].transAxes, bbox=props
                )
            else:
                img3, ax[3] = zonal_plot(
                    alat,
                    pct,
                    ax=ax[3],
                    norm=norm_pctdiff,
                    cmap=cmap_pctdiff,
                    levels=levels_pctdiff,
                    extend=extend_pctdiff,
                    **cp_info["contourf_opt"],
                )
                pctdiffcb_mean_ax = inset_axes(
                    ax[3],
                    width="2%",
                    height="100%",
                    loc="lower left",
                    bbox_to_anchor=(1.02, 0, 1, 1),
                    bbox_transform=ax[3].transAxes,
                    borderpad=0,
                )
                pctdiff_cbar = fig.colorbar(
                    img3,
                    cax=pctdiffcb_mean_ax,
                    location="right",
                    **cp_info["pct_colorbar_opt"],
                )
                pctdiff_cbar.ax.set_title(
                    pct_units, fontsize=CBAR_SIZE, pad=cbar_labelpad_zonal, loc="left"
                )
                pctdiff_cbar.ax.tick_params(labelsize=CBAR_SIZE)

        ax[0].set_title(case_title, loc="left", fontsize=ti_font_size)
        ax[1].set_title(base_title, loc="left", fontsize=ti_font_size)
        ax[2].set_title(
            r"$\mathbf{Test} - \mathbf{Baseline}$", loc="left", fontsize=ti_font_size
        )
        if show_pct:
            ax[3].set_title(
                "Test % Diff Baseline",
                loc="left",
                fontsize=ti_font_size,
                fontweight="bold",
            )

        # style the plot:
        # Set Main title for subplots:
        var_name = kwargs["var_name"]
        st = fig.suptitle(
            f"{var_name}: {kwargs['season']}",
            fontsize=14,
            fontfamily=["DejaVu Sans", "Liberation Sans", "sans-serif"],
        )
        st.set_y(0.85)
        ax[-1].set_xlabel("LATITUDE", fontsize=ti_font_size)

        for a in ax:
            a.tick_params("both", length=5, width=1.5, which="major")
            a.tick_params("both", length=5, width=1.5, which="minor")
            a.tick_params(axis="both", labelsize=7)
            a.xaxis.set_major_locator(MultipleLocator(20))  # every 20°
        if log_p:
            for a in ax:
                a.set_yscale("log")

        fig.text(-0.03, 0.5, "PRESSURE [hPa]", va="center", rotation="vertical")

        # Say why a percent panel that was asked for is not there:
    else:
        line = Line2D(
            [0], [0], label=r"$\mathbf{Test}:$" + case_nickname, color="#1f77b4"
        )  # #1f77b4 -> matplotlib standard blue
        line2 = Line2D(
            [0], [0], label=r"$\mathbf{Baseline}:$" + base_nickname, color="#ff7f0e"
        )  # #ff7f0e -> matplotlib standard orange
        byears = f"years: {baseline_climo_yrs[0]}-{baseline_climo_yrs[-1]}"
        tyears = f"years: {case_climo_yrs[0]}-{case_climo_yrs[-1]}"

        # Whether the percent panel is drawn: only if pct_diff_panel turns it on:
        show_pct = _show_pct_panel(kwargs)
        fig, ax = plt.subplots(nrows=3 if show_pct else 2)
        ax[0].set_title(f"{tyears}\n{byears}", loc="right", fontsize=6)

        # Set Main title for subplots:
        var_name = kwargs["var_name"]
        st = fig.suptitle(
            f"{var_name}: {kwargs['season']}",
            fontsize=12,
            fontfamily=["DejaVu Sans", "Liberation Sans", "sans-serif"],
        )
        st.set_y(1)

        zonal_plot(
            adata["lat"], azm, ax=ax[0], color="#1f77b4"
        )  # #1f77b4 -> matplotlib standard blue
        zonal_plot(
            bdata["lat"], bzm, ax=ax[0], color="#ff7f0e"
        )  # #ff7f0e -> matplotlib standard orange

        fig.legend(
            handles=[line, line2],
            bbox_to_anchor=(0.125, 0.84, 1.05, 0.102),
            loc="upper left",
            borderaxespad=0.0,
            fontsize=6,
            frameon=False,
            labelspacing=0.3,
        )

        use_cmap = kwargs.get("colormap_2d", False)
        # One copy of kwargs, shared by the difference and percent difference plots:
        line_kwargs = kwargs.copy()
        line_kwargs["colormap_2d"] = use_cmap
        line_kwargs.pop("norm", None)
        line_kwargs["type"] = "diff"
        zonal_plot(
            adata["lat"],
            diff,
            ax=ax[1],
            norm=norm_diff,
            **line_kwargs,
        )
        ax[1].set_title(r"$\mathbf{Test} - \mathbf{Baseline}$", loc="left", fontsize=6)
        ax[1].set_ylabel(units, fontsize=6)

        if show_pct:
            line_kwargs["type"] = "pctdiff"
            zonal_plot(
                adata["lat"],
                pct,
                ax=ax[2],
                norm=norm_pctdiff,
                **line_kwargs,
            )
            ax[2].set_title(
                "Test % Diff Baseline", loc="left", fontsize=6, fontweight="bold"
            )
            ax[2].set_ylabel(pct_units, fontsize=6)

        ax[-1].set_xlabel("LATITUDE", fontsize=6)

        for a in ax:
            a.tick_params("both", length=3, width=1, which="major")
            a.tick_params("both", length=3, width=1, which="minor")
            a.tick_params(axis="both", labelsize=6)
            a.xaxis.set_major_locator(MultipleLocator(20))  # every 20°
            a.yaxis.set_major_locator(MaxNLocator(nbins=6))
            a.grid(True)
        # End for

        plt.subplots_adjust(wspace=0.01, hspace=0.5, right=0.85)
        if use_cmap:
            # Colorbar axes beside the panels they go with (same width for both):
            def _cax(panel):
                pos = panel.get_position()
                return fig.add_axes([0.86, pos.y0, 0.02, pos.height])

            ax[1].set_facecolor("0.5")  # dark gray
            diff_cbar = fig.colorbar(
                ax[1].adf_linecollection,
                cax=_cax(ax[1]),
                **cp_info["diff_colorbar_opt"],
            )
            diff_cbar.ax.tick_params(labelsize=6)
            if show_pct:
                ax[2].set_facecolor("0.5")
                pctdiff_cbar = fig.colorbar(
                    ax[2].adf_linecollection,
                    cax=_cax(ax[2]),
                    **cp_info["pct_colorbar_opt"],
                )
                pctdiff_cbar.ax.tick_params(labelsize=6)

        # Say why a percent panel that was asked for is not there:
    # End if

    # Write the figure to provided workspace/file:
    fig.savefig(wks, bbox_inches="tight", dpi=300)

    # Close plots:
    plt.close()

    # Multi plots
    # Keep the plotted fields for the multi-case plots:
    if "multi_plots" in kwargs:
        multi[f"{case_nickname} - test"] = {
            "da": azm,
            "lons": None,
            "lats": adata["lat"],
            "levels": levels_sim,
            "cmap": cmap_sim,
            "norm": norm_sim,
            "contourf_opt": cp_info,
            "wgt": None,
            "mean": None,
            "max": None,
            "min": None,
        }
        multi[f"{case_nickname} - base"] = {
            "da": bzm,
            "lons": None,
            "lats": bdata["lat"],
            "levels": levels_sim,
            "cmap": cmap_sim,
            "norm": norm_sim,
            "contourf_opt": cp_info,
            "wgt": None,
            "mean": None,
            "max": None,
            "min": None,
        }
        multi[f"{case_nickname} - diff"] = {
            "da": diff,
            "lons": None,
            "lats": adata["lat"],
            "levels": levels_diff,
            "cmap": cmap_diff,
            "norm": norm_diff,
            "contourf_opt": cp_info,
            "d_rmse": None,
            "wgt": None,
            "mean": None,
            "max": None,
            "min": None,
        }
    # End if
    return multi


#######


# pylint: disable-next=too-many-arguments,too-many-positional-arguments,too-many-locals
def plot_single_case_and_save(
    adfobj,
    wks,
    kind,
    role,
    nickname,
    climo_yrs,
    data,
    has_lev,
    log_p=False,
    latbounds=None,
    **kwargs,
):
    """Zonal or meridional mean of one case, when the other has no data.

    The ADF plots whatever data there is: when only the test case or only the
    baseline has a variable, this draws that one on its own, reduced the same
    way as in :func:`plot_zonal_mean_and_save` and
    :func:`plot_meridional_mean_and_save` and with their colors and contour
    levels, so it can be told apart from a test-minus-baseline plot only by
    its title.

    Parameters
    ----------
    adfobj : AdfDiag
        The diagnostics object.
    wks : str or pathlib.Path
        The file to write.
    kind : str
        "zonal" or "meridional".
    role : str
        "Test" or "Baseline": which case `data` is.
    nickname : str
        The case's name on the plot.
    climo_yrs : list
        The case's first and last climatology years.
    data : xarray.DataArray or uxarray.UxDataArray
        The seasonal mean, ([lev], lat, lon) or on a native grid; the vertical
        coordinate (lev) must be pressure levels.
    has_lev : bool
        Whether `data` has a lev dimension (a pressure-latitude, or
        -longitude, panel rather than a line).
    log_p : bool, optional
        Use a log(pressure) vertical axis.
    latbounds : slice, optional
        The latitude band of a meridional mean, by default 5S-5N.
    **kwargs
        The variable defaults, as for the two-case plots.

    Returns
    -------
    None
        Writes `wks`.
    """
    kwargs["adfobj"] = adfobj
    ti_font_size = kwargs.pop("tiFontSize", 8)
    unstructured = kwargs.get("unstructured_plotting", False)

    if kind == "zonal":
        if unstructured:
            data = ux_to_lat_binned(data)
        # End if
        prof = utils.zonal_mean_xr(data)
        xdim, xlabel, xstep, pltfunc = "lat", "LATITUDE", 20, zonal_plot
    else:
        if latbounds is None:
            latbounds = slice(-5, 5)
        # End if
        if "time" in data.dims:
            data = data.mean(dim="time", keep_attrs=True)
        # End if
        if unstructured:
            prof = meridional_mean_xr(ux_to_lon_binned(_lat_band(data, latbounds)))
        else:
            data = _lat_band(data, latbounds)
            latweight = np.cos(np.radians(data.lat))
            prof = data.weighted(latweight).mean(dim="lat", keep_attrs=True)
        # End if
        xdim, xlabel, xstep, pltfunc = "lon", "LONGITUDE", 60, meridional_plot
    # End if

    # Contour settings as for the two-case plots (the difference settings,
    # made from zeros here, are not used):
    zeros = prof * 0
    cp_info = plot_utils.prep_contour_plot(prof, prof, zeros, zeros, **kwargs)
    units = cp_info["units_label"]
    other = "baseline" if role == "Test" else "test case"
    title = (
        rf"$\mathbf{{{role}}}:$"
        + f"{nickname}\nyears: {climo_yrs[0]}-{climo_yrs[-1]}"
        # The other case is missing, or on another grid or other levels:
        + f"\n(no comparable {other} data, so no difference)"
    )
    color = "#1f77b4" if role == "Test" else "#ff7f0e"  # as in the two-case plots

    if has_lev:
        fig, ax = plt.subplots(
            figsize=(8, 3.5), constrained_layout=True, **cp_info["subplots_opt"]
        )
        levels_sim = cp_info["levels_sim"]
        if len(np.unique(np.array(levels_sim))) < 2:
            pltfunc(prof[xdim], prof, ax=ax)
            ax.text(0.4, 0.4, EMPTY_MESSAGE, transform=ax.transAxes, bbox=props)
        else:
            img, ax = pltfunc(
                prof[xdim],
                prof,
                ax=ax,
                norm=cp_info["norm_sim"],
                cmap=cp_info["cmap_sim"],
                levels=levels_sim,
                extend=cp_info["extend_sim"],
                **cp_info["contourf_opt"],
            )
            cb_ax = inset_axes(
                ax,
                width="2%",
                height="100%",
                loc="lower left",
                bbox_to_anchor=(1.02, 0, 1, 1),
                bbox_transform=ax.transAxes,
                borderpad=0,
            )
            cbar = fig.colorbar(
                img, cax=cb_ax, location="right", **cp_info["colorbar_opt"]
            )
            cbar.ax.set_title(units, fontsize=CBAR_SIZE, pad=5, loc="left")
            cbar.ax.tick_params(labelsize=CBAR_SIZE)
        # End if
        if log_p:
            ax.set_yscale("log")
        # End if
        ax.set_ylabel("PRESSURE [hPa]", fontsize=ti_font_size)
    else:
        # constrained_layout keeps the figure title clear of the panel title:
        fig, ax = plt.subplots(constrained_layout=True)
        pltfunc(prof[xdim], prof, ax=ax, color=color)
        ax.set_ylabel(units, fontsize=ti_font_size)
        ax.grid(True)
    # End if

    ax.set_title(title, loc="left", fontsize=ti_font_size)
    fig.suptitle(
        f"{kwargs['var_name']}: {kwargs['season']}",
        fontsize=12,
        fontfamily=["DejaVu Sans", "Liberation Sans", "sans-serif"],
    )
    ax.set_xlabel(xlabel, fontsize=ti_font_size)
    ax.tick_params("both", length=3, width=1, which="major")
    ax.tick_params(axis="both", labelsize=7)
    ax.xaxis.set_major_locator(MultipleLocator(xstep))

    fig.savefig(wks, bbox_inches="tight", dpi=300)
    plt.close(fig)


#######


# pylint: disable-next=too-many-arguments,too-many-positional-arguments
def plot_meridional_mean_and_save(
    adfobj,
    wks,
    case_nickname,
    base_nickname,
    case_climo_yrs,
    baseline_climo_yrs,
    adata,
    bdata,
    has_lev,
    log_p=False,
    latbounds=None,
    obs=False,
    **kwargs,
):
    """Default meridional mean plot

    Parameters
    ----------
    wks :
        the figure object to plot in
    case_nickname : str
        short name of `adata` case, use for annotation
    base_nickname : str
        short name of `bdata` case, use for annotation
    case_climo_yrs : list
        years in the `adata` case, use for annotation
    baseline_climo_yrs : list:
        years in the `bdata` case, use for annotation
    adata : xarray.DataArray
        data to plot ([lev], [lat], lon).
        The vertical coordinate (lev) must be pressure levels.
    bdata : xarray.DataArray
        baseline or observations to plot adata against.
        It must have the same dimensions and vertical levels as adata.
    has_lev : bool
        whether lev dimension is present
    log_p : bool, optional
        use log(pressure) vertical axis
    latbounds : numbers.Number or slice, optional
        indicates latitude bounds to average over
        if it is a number, assume symmetric about equator,
        otherwise expects `slice(south, north)`
        defaults to `slice(-5,5)`
    kwargs : dict, optional
        optional dictionary of plotting options, See Notes

    Notes
    -----

    - For 2-d variables (reduced to (lon,)):
        + 2 panels: (top) meridional mean, (bottom) difference
    - For 3-D variables (reduced to (lev,lon)):
        + 3 panels: (top) meridonal mean adata, (middle) meridional mean bdata, (bottom) difference
        + pcolormesh/contour plot

    - kwargs -> optional dictionary of plotting options
        ** Expecting this to be variable-specific section, possibly
        provided by ADF Variable Defaults YAML file.**
        - colormap             -> str, name of matplotlib colormap
        - contour_levels       -> list of explicit values or a tuple: (min, max, step)
        - diff_colormap        -> str, name of matplotlib colormap used for different plot
        - diff_contour_levels  -> list of explicit values or a tuple: (min, max, step)
        - tiString             -> str, Title String
        - tiFontSize           -> int, Title Font Size
        - mpl -> dict, This should be any matplotlib kwargs that should be passed along.
          Keep reading:
            + Organize these by the mpl function. In this function
            (`plot_meridional_mean_and_save`)
            we will check for an entry called `subplots`, `contourf`, and `colorbar`.
            So the YAML might looks something like:
            ```
            mpl:
                subplots:
                figsize: (3, 9)
                contourf:
                levels: 15
                cmap: Blues
                colorbar:
                shrink: 0.4
            ```
    - multi_plots -> if present, the plotted meridional means are returned
      for the multi-case plots.

    Returns
    -------
    dict or None
        The plotted meridional means, kept for the multi-case plots, keyed by
        ``"<case_nickname> - test"``, ``"... - base"`` and ``"... - diff"``
        (empty unless ``multi_plots`` is in kwargs), or ``None`` if the data
        could not be averaged.
    """
    kwargs["adfobj"] = adfobj

    # apply averaging:
    import numbers  # built-in; just checking on the latbounds input

    if latbounds is None:
        latbounds = slice(-5, 5)
    elif isinstance(latbounds, numbers.Number):
        latbounds = slice(-1 * np.absolute(latbounds), np.absolute(latbounds))
    elif not isinstance(
        latbounds, slice
    ):  # If not a slice object, then quit this routine.
        print(
            "ERROR: plot_meridonal_mean_and_save - received an invalid value for "
            f"latbounds ({latbounds}). Must be a number or a slice."
        )
        return None
    # End if

    # style the plot:
    # We should think about how to do plot customization and defaults.
    # Here I'll just pop off a few custom ones, and then pass the rest into mpl.
    ti_font_size = kwargs.pop("tiFontSize", 8)

    # possible that the data has time, but usually it won't
    if len(adata.dims) > 4:
        print(
            f"ERROR: plot_meridonal_mean_and_save - too many dimensions: {adata.dims}"
        )
        return None

    if "time" in adata.dims:
        adata = adata.mean(dim="time", keep_attrs=True)
    if "lat" in adata.dims:
        adata = _lat_band(adata, latbounds)
        latweight = np.cos(np.radians(adata.lat))
        adata = adata.weighted(latweight).mean(dim="lat", keep_attrs=True)
    if "time" in bdata.dims:
        # bdata, not adata: this took the reference's time mean and put it in
        # the test case, throwing away the latitude weighting just applied to
        # it.  Latent, because seasonal_mean(is_climo=True) has already
        # removed 'time' by the time the ADF calls this.
        bdata = bdata.mean(dim="time", keep_attrs=True)
    if "lat" in bdata.dims:
        bdata = _lat_band(bdata, latbounds)
        latweight = np.cos(np.radians(bdata.lat))
        bdata = bdata.weighted(latweight).mean(dim="lat", keep_attrs=True)
    if kwargs.get("unstructured_plotting", False):
        # Native grid: the cells whose centres lie within the latitude band,
        # averaged into longitude bins:
        adata = meridional_mean_xr(ux_to_lon_binned(_lat_band(adata, latbounds)))
        bdata = meridional_mean_xr(ux_to_lon_binned(_lat_band(bdata, latbounds)))
    # If there are other dimensions, they are still going to be there:
    if len(adata.dims) > 2:
        print(
            "ERROR: plot_meridonal_mean_and_save - AFTER averaging, there are too "
            f"many dimensions: {adata.dims}"
        )
        return None

    # plot-controlling parameters:
    xdim = "lon"  # the name used for the x-axis dimension
    # the plotting function ... maybe we can generalize to get zonal/meridional
    # into one function (?)
    pltfunc = meridional_plot

    diff = adata - bdata

    # percent change, blank where the baseline is ~zero (see utils.pct_change):
    pct = utils.pct_change(adata, bdata)

    # generate dictionary of contour plot settings:
    cp_info = plot_utils.prep_contour_plot(adata, bdata, diff, pct, **kwargs)
    units = cp_info["units_label"]
    diff_units = cp_info["diff_units_label"]
    pct_units = cp_info["pct_units_label"]

    levels_diff = cp_info["levels_diff"]
    cmap_diff = cp_info["cmap_diff"]
    norm_diff = cp_info["norm_diff"]
    extend_diff = cp_info["extend_diff"]

    levels_pctdiff = cp_info["levels_pctdiff"]
    cmap_pctdiff = cp_info["cmap_pctdiff"]
    norm_pctdiff = cp_info["norm_pctdiff"]
    extend_pctdiff = cp_info["extend_pctdiff"]

    levels_sim = cp_info["levels_sim"]
    cmap_sim = cp_info["cmap_sim"]
    norm_sim = cp_info["norm_sim"]
    extend_sim = cp_info["extend_sim"]

    # Set plot titles
    case_title = (
        r"$\mathbf{Test}:$"
        + f"{case_nickname}\nyears: {case_climo_yrs[0]}-{case_climo_yrs[-1]}"
    )

    if obs:
        obs_var = kwargs["obs_var_name"]
        obs_title = kwargs["obs_file"][:-3]
        base_title = (
            r"$\mathbf{Baseline}:$"
            + obs_title
            + "\n"
            + r"$\mathbf{Variable}:$"
            + f"{obs_var}"
        )
    else:
        base_title = (
            r"$\mathbf{Baseline}:$"
            + f"{base_nickname}\nyears: {baseline_climo_yrs[0]}-{baseline_climo_yrs[-1]}"
        )
    if has_lev:

        # Generate meridional plot:
        # Whether the percent panel is drawn: only if pct_diff_panel turns it on:
        show_pct = _show_pct_panel(kwargs)
        fig, ax = plt.subplots(
            figsize=(8, 10 if show_pct else 7.5),
            nrows=4 if show_pct else 3,
            constrained_layout=True,
            sharey=True,
            **cp_info["subplots_opt"],
        )

        contour_levs = np.unique(np.array(levels_sim))
        levs_diff = np.unique(np.array(levels_diff))
        levs_pct_diff = np.unique(np.array(levels_pctdiff))
        cbar_labelpad_merd = 5
        if len(contour_levs) < 2:
            img0, ax[0] = pltfunc(adata[xdim], adata, ax=ax[0])
            ax[0].text(0.4, 0.4, EMPTY_MESSAGE, transform=ax[0].transAxes, bbox=props)
            img1, ax[1] = pltfunc(bdata[xdim], bdata, ax=ax[1])
            ax[1].text(0.4, 0.4, EMPTY_MESSAGE, transform=ax[1].transAxes, bbox=props)
        else:
            img0, ax[0] = pltfunc(
                adata[xdim],
                adata,
                ax=ax[0],
                norm=norm_sim,
                cmap=cmap_sim,
                levels=levels_sim,
                extend=extend_sim,
                **cp_info["contourf_opt"],
            )
            img1, ax[1] = pltfunc(
                bdata[xdim],
                bdata,
                ax=ax[1],
                norm=norm_sim,
                cmap=cmap_sim,
                levels=levels_sim,
                extend=extend_sim,
                **cp_info["contourf_opt"],
            )

            cb_mean_ax = inset_axes(
                ax[0],
                width="2%",
                height="100%",
                loc="lower left",
                bbox_to_anchor=(1.02, 0, 1, 1),
                bbox_transform=ax[0].transAxes,
                borderpad=0,
            )
            cbar0 = fig.colorbar(
                img0, cax=cb_mean_ax, location="right", **cp_info["colorbar_opt"]
            )
            cbar0.ax.set_title(
                units, fontsize=CBAR_SIZE, pad=cbar_labelpad_merd, loc="left"
            )
            cbar0.ax.tick_params(labelsize=CBAR_SIZE)

            cb_mean_ax = inset_axes(
                ax[1],
                width="2%",
                height="100%",
                loc="lower left",
                bbox_to_anchor=(1.02, 0, 1, 1),
                bbox_transform=ax[1].transAxes,
                borderpad=0,
            )
            cbar1 = fig.colorbar(
                img1, cax=cb_mean_ax, location="right", **cp_info["colorbar_opt"]
            )
            cbar1.ax.set_title(
                units, fontsize=CBAR_SIZE, pad=cbar_labelpad_merd, loc="left"
            )
            cbar1.ax.tick_params(labelsize=CBAR_SIZE)
        # End if

        if len(levs_diff) < 2:
            img2, ax[2] = pltfunc(adata[xdim], diff, ax=ax[2])
            ax[2].text(0.4, 0.4, EMPTY_MESSAGE, transform=ax[2].transAxes, bbox=props)
        else:
            img2, ax[2] = pltfunc(
                adata[xdim],
                diff,
                ax=ax[2],
                norm=norm_diff,
                cmap=cmap_diff,
                levels=levels_diff,
                extend=extend_diff,
                **cp_info["contourf_opt"],
            )
            diffcb_mean_ax = inset_axes(
                ax[2],
                width="2%",
                height="100%",
                loc="lower left",
                bbox_to_anchor=(1.02, 0, 1, 1),
                bbox_transform=ax[2].transAxes,
                borderpad=0,
            )
            diff_cbar = fig.colorbar(
                img2,
                cax=diffcb_mean_ax,
                location="right",
                **cp_info["diff_colorbar_opt"],
            )
            diff_cbar.ax.set_title(
                diff_units, fontsize=CBAR_SIZE, pad=cbar_labelpad_merd, loc="left"
            )
            diff_cbar.ax.tick_params(labelsize=CBAR_SIZE)

        if show_pct:
            if len(levs_pct_diff) < 2:
                img3, ax[3] = pltfunc(adata[xdim], pct, ax=ax[3])
                ax[3].text(
                    0.4, 0.4, EMPTY_MESSAGE, transform=ax[3].transAxes, bbox=props
                )
            else:
                img3, ax[3] = pltfunc(
                    adata[xdim],
                    pct,
                    ax=ax[3],
                    norm=norm_pctdiff,
                    cmap=cmap_pctdiff,
                    levels=levels_pctdiff,
                    extend=extend_pctdiff,
                    **cp_info["contourf_opt"],
                )
                pctdiffcb_mean_ax = inset_axes(
                    ax[3],
                    width="2%",
                    height="100%",
                    loc="lower left",
                    bbox_to_anchor=(1.02, 0, 1, 1),
                    bbox_transform=ax[3].transAxes,
                    borderpad=0,
                )
                pctdiff_cbar = fig.colorbar(
                    img3,
                    cax=pctdiffcb_mean_ax,
                    location="right",
                    **cp_info["pct_colorbar_opt"],
                )
                pctdiff_cbar.ax.set_title(
                    pct_units, fontsize=CBAR_SIZE, pad=cbar_labelpad_merd, loc="left"
                )
                pctdiff_cbar.ax.tick_params(labelsize=CBAR_SIZE)

        ax[0].set_title(case_title, loc="left", fontsize=ti_font_size)
        ax[1].set_title(base_title, loc="left", fontsize=ti_font_size)
        ax[2].set_title(
            r"$\mathbf{Test} - \mathbf{Baseline}$", loc="left", fontsize=ti_font_size
        )
        if show_pct:
            ax[3].set_title(
                "Test % Diff Baseline",
                loc="left",
                fontsize=ti_font_size,
                fontweight="bold",
            )

        # style the plot:
        # Set Main title for subplots:
        var_name = kwargs["var_name"]
        st = fig.suptitle(
            f"{var_name}: {kwargs['season']}",
            fontsize=14,
            fontfamily=["DejaVu Sans", "Liberation Sans", "sans-serif"],
        )
        st.set_y(0.85)
        ax[-1].set_xlabel("LONGITUDE", fontsize=ti_font_size)

        for a in ax:
            a.tick_params("both", length=5, width=1.5, which="major")
            a.tick_params("both", length=5, width=1.5, which="minor")
            a.tick_params(axis="both", labelsize=7)
            a.xaxis.set_major_locator(MultipleLocator(30))  # every 30°
        if log_p:
            for a in ax:
                a.set_yscale("log")

        fig.text(-0.03, 0.5, "PRESSURE [hPa]", va="center", rotation="vertical")

        # Say why a percent panel that was asked for is not there:
    else:
        line = Line2D(
            [0], [0], label=r"$\mathbf{Test}:$" + case_nickname, color="#1f77b4"
        )  # #1f77b4 -> matplotlib standard blue
        line2 = Line2D(
            [0], [0], label=r"$\mathbf{Baseline}:$" + base_nickname, color="#ff7f0e"
        )  # #ff7f0e -> matplotlib standard orange
        byears = f"years: {baseline_climo_yrs[0]}-{baseline_climo_yrs[-1]}"
        tyears = f"years: {case_climo_yrs[0]}-{case_climo_yrs[-1]}"

        # Whether the percent panel is drawn: only if pct_diff_panel turns it on:
        show_pct = _show_pct_panel(kwargs)
        fig, ax = plt.subplots(nrows=3 if show_pct else 2)
        ax[0].set_title(f"{tyears}\n{byears}", loc="right", fontsize=6)

        # Set Main title for subplots:
        var_name = kwargs["var_name"]
        st = fig.suptitle(
            f"{var_name}: {kwargs['season']}",
            fontsize=12,
            fontfamily=["DejaVu Sans", "Liberation Sans", "sans-serif"],
        )
        st.set_y(1)

        pltfunc(
            adata[xdim], adata, ax=ax[0], color="#1f77b4"
        )  # #1f77b4 -> matplotlib standard blue
        pltfunc(
            bdata[xdim], bdata, ax=ax[0], color="#ff7f0e"
        )  # #ff7f0e -> matplotlib standard orange

        fig.legend(
            handles=[line, line2],
            bbox_to_anchor=(0.125, 0.84, 1.05, 0.102),
            loc="upper left",
            borderaxespad=0.0,
            fontsize=6,
            frameon=False,
            labelspacing=0.3,
        )

        use_cmap = kwargs.get("colormap_2d", False)
        # One copy of kwargs, shared by the difference and percent difference plots:
        line_kwargs = kwargs.copy()
        line_kwargs["colormap_2d"] = use_cmap
        line_kwargs.pop("norm", None)
        line_kwargs["type"] = "diff"
        pltfunc(
            adata[xdim],
            diff,
            ax=ax[1],
            norm=norm_diff,
            **line_kwargs,
        )

        ax[1].set_title(r"$\mathbf{Test} - \mathbf{Baseline}$", loc="left", fontsize=6)
        ax[1].set_ylabel(units, fontsize=6)

        if show_pct:
            line_kwargs["type"] = "pctdiff"
            pltfunc(
                adata[xdim],
                pct,
                ax=ax[2],
                norm=norm_pctdiff,
                **line_kwargs,
            )

            ax[2].set_title(
                "Test % Diff Baseline", loc="left", fontsize=6, fontweight="bold"
            )
            ax[2].set_ylabel(pct_units, fontsize=6)

        ax[-1].set_xlabel("LONGITUDE", fontsize=6)

        for a in ax:
            a.tick_params("both", length=3, width=1, which="major")
            a.tick_params("both", length=3, width=1, which="minor")
            a.tick_params(axis="both", labelsize=6)
            a.xaxis.set_major_locator(MaxNLocator(nbins=12))
            a.yaxis.set_major_locator(MaxNLocator(nbins=6))
            a.grid(True)
        # End for

        plt.subplots_adjust(wspace=0.01, hspace=0.5, right=0.85)

        if use_cmap:
            # Colorbar axes beside the panels they go with (same width for both):
            def _cax(panel):
                pos = panel.get_position()
                return fig.add_axes([0.86, pos.y0, 0.02, pos.height])

            ax[1].set_facecolor("0.5")  # dark gray
            diff_cbar = fig.colorbar(
                ax[1].adf_linecollection,
                cax=_cax(ax[1]),
                **cp_info["diff_colorbar_opt"],
            )
            diff_cbar.ax.tick_params(labelsize=6)
            if show_pct:
                ax[2].set_facecolor("0.5")
                pctdiff_cbar = fig.colorbar(
                    ax[2].adf_linecollection,
                    cax=_cax(ax[2]),
                    **cp_info["pct_colorbar_opt"],
                )
                pctdiff_cbar.ax.tick_params(labelsize=6)

        # Say why a percent panel that was asked for is not there:
    # End if

    # Write the figure to provided workspace/file:
    fig.savefig(wks, bbox_inches="tight", dpi=300)

    # Close plots:
    plt.close()

    # Keep the plotted fields for the multi-case plots:
    multi = {}
    if "multi_plots" in kwargs:
        for label, fld, xs in (
            ("test", adata, adata[xdim]),
            ("base", bdata, bdata[xdim]),
            ("diff", diff, adata[xdim]),
        ):
            multi[f"{case_nickname} - {label}"] = {"da": fld, "lons": xs, "lats": None}
        # End for
    # End if
    return multi


#######


def square_contour_difference(fld1, fld2, **kwargs):
    """Produce filled contours of fld1, fld2, and their difference with square axes.

    Intended use is latitude-by-month to show the annual cycle.
    Example use case: use climo files to get data, take zonal averages,
    rename "time" to "month" if desired,
    and then provide resulting DataArrays to this function.

    Parameters
    ----------
        fld1, fld2 : xarray.DataArray
            2-dimensional DataArrays with same shape
        **kwargs : dict, optional
            optional keyword arguments
            this function _only checks_ `kwargs` for `case1name`, `case2name`

    Returns
    -------
    fig
        figure object

    Notes
    -----
    Assumes `fld1.shape == fld2.shape` and `len(fld1.shape) == 2`

    Will try to label the cases by looking for
    `case1name` and `case2name` in `kwargs`,
    and then `fld1['case']` and `fld2['case']` (i.e., attributes)
    If no case name is found proceeds with empty strings.
    **IF THERE IS A BETTER CONVENTION WE SHOULD USE IT.**

    Each panel also puts the Min/Max values into the title string.

    Axis labels are upper-cased names of the coordinates of `fld1`.
    Ticks are automatic with the exception that if the
    first coordinate is "month" and is length 12, use `np.arange(1,13)`.
    """

    assert (
        len(fld1.shape) == 2
    ), "Input fields must have exactly two dimensions."  # 2-Dimension => plot contourf
    assert (
        fld1.shape == fld2.shape
    ), "Input fields must have the same array shape."  # Same shape => allows difference

    if "case1name" in kwargs:
        case1name = kwargs.pop("case1name")
    elif hasattr(fld1, "case"):
        case1name = getattr(fld1, "case")
    else:
        case1name = ""

    if "case2name" in kwargs:
        case2name = kwargs.pop("case2name")
    elif hasattr(fld2, "case"):
        case2name = getattr(fld2, "case")
    else:
        case2name = ""

    # Geometry of the figure is hard-coded
    fig = plt.figure(figsize=(10, 10))

    rows = 5
    columns = 5
    grid = mpl.gridspec.GridSpec(
        rows,
        columns,
        wspace=1,
        hspace=1,
        width_ratios=[1, 1, 1, 1, 0.2],
        height_ratios=[1, 1, 1, 1, 0.2],
    )
    # plt.subplots_adjust(wspace= 0.01, hspace= 0.01)
    ax1 = plt.subplot(grid[0:2, 0:2])
    ax2 = plt.subplot(grid[0:2, 2:4])
    ax3 = plt.subplot(grid[0:2, 0:2])
    ax4 = plt.subplot(grid[0:2, 2:4])
    # color bars / means share top bar.
    cbax_top = plt.subplot(grid[0:2, -1])
    cbax_bot = plt.subplot(grid[-1, 1:3])

    coord1, coord2 = fld1.coords  # ASSUMES xarray WITH coords AND 2-dimensions
    xx, yy = np.meshgrid(fld1[coord2], fld1[coord1])

    img1 = ax1.contourf(xx, yy, fld1.transpose())
    if (coord1 == "month") and (fld1.shape[0] == 12):
        ax1.set_xticks(np.arange(1, 13))
    ax1.set_ylabel(coord2.upper())
    ax1.set_xlabel(coord1.upper())
    ax1.set_title(
        f"{case1name}\nMIN:{fld1.min().values:.2f}  MAX:{fld1.max().values:.2f}"
    )

    ax2.contourf(xx, yy, fld2.transpose())
    if (coord1 == "month") and (fld1.shape[0] == 12):
        ax2.set_xticks(np.arange(1, 13))
    ax2.set_xlabel(coord1.upper())
    ax2.set_title(
        f"{case2name}\nMIN:{fld2.min().values:.2f}  MAX:{fld2.max().values:.2f}"
    )

    diff = fld1 - fld2

    # percent change, blank where the baseline is ~zero (see utils.pct_change):
    pct = utils.pct_change(fld1, fld2)

    ## USE A DIVERGING COLORMAP CENTERED AT ZERO
    ## Special case is when min > 0 or max < 0
    dmin = diff.min()
    dmax = diff.max()
    if dmin > 0:
        dnorm = mpl.colors.Normalize(dmin, dmax)
        cmap = mpl.colormaps["OrRd"]
    elif dmax < 0:
        dnorm = mpl.colors.Normalize(dmin, dmax)
        cmap = mpl.colormaps["BuPu_r"]
    else:
        dnorm = mpl.colors.TwoSlopeNorm(vmin=dmin, vcenter=0, vmax=dmax)
        cmap = mpl.colormaps["RdBu_r"]

    img3 = ax3.contourf(xx, yy, diff.transpose(), cmap=cmap, norm=dnorm)
    if (coord1 == "month") and (fld1.shape[0] == 12):
        ax3.set_xticks(np.arange(1, 13))
    ax3.set_ylabel(coord2.upper())
    ax3.set_xlabel(coord1.upper())
    ax3.set_title(
        f"DIFFERENCE (= a - b)\nMIN:{diff.min().values:.2f}  MAX:{diff.max().values:.2f}"
    )

    ## USE A DIVERGING COLORMAP CENTERED AT ZERO
    ## Special case is when min > 0 or max < 0
    pmin = pct.min()
    pmax = pct.max()
    if pmin > 0:
        pnorm = mpl.colors.Normalize(pmin, pmax)
        cmap = mpl.colormaps["OrRd"]
    elif pmax < 0:
        pnorm = mpl.colors.Normalize(pmin, pmax)
        cmap = mpl.colormaps["BuPu_r"]
    else:
        pnorm = mpl.colors.TwoSlopeNorm(vmin=pmin, vcenter=0, vmax=pmax)
        cmap = mpl.colormaps["RdBu_r"]

    img4 = ax4.contourf(xx, yy, pct.transpose(), cmap=cmap, norm=pnorm)
    if (coord1 == "month") and (fld1.shape[0] == 12):
        ax4.set_xticks(np.arange(1, 13))
    ax4.set_ylabel(coord2.upper())
    ax4.set_xlabel(coord1.upper())
    ax4.set_title(
        f"PCT DIFFERENCE (= a % diff b)\nMIN:{pct.min().values:.2f}  MAX:{pct.max().values:.2f}"
    )

    # Try to construct the title:
    if hasattr(fld1, "long_name"):
        tstr = getattr(fld1, "long_name")
    elif hasattr(fld2, "long_name"):
        tstr = getattr(fld2, "long_name")
    elif hasattr(fld1, "short_name"):
        tstr = getattr(fld1, "short_name")
    elif hasattr(fld2, "short_name"):
        tstr = getattr(fld2, "short_name")
    elif hasattr(fld1, "name"):
        tstr = getattr(fld1, "name")
    elif hasattr(fld2, "name"):
        tstr = getattr(fld2, "name")
    else:
        tstr = ""
    if hasattr(fld1, "units"):
        tstr = tstr + f" [{getattr(fld1, 'units')}]"
    elif hasattr(fld2, "units"):
        tstr = tstr + f" [{getattr(fld2, 'units')}]"
    else:
        tstr = tstr + "[-]"

    fig.suptitle(tstr, fontsize=18)

    fig.colorbar(img1, cax=cbax_top)
    fig.colorbar(img3, cax=cbax_bot, orientation="horizontal")
    fig.colorbar(img4, cax=cbax_bot, orientation="horizontal")
    return fig


#####################
# END HELPER FUNCTIONS

###############################
# Multi-Case Multi-Plot Section
###############################

# The multi-case plot type ("multi_plot_ext") each plot type is listed
# under on the main (multi-case) website:
MULTI_PLOT_EXTS = {
    "LatLon": "global_latlon_map",
    "NHPolar": "nh_polar_map",
    "SHPolar": "sh_polar_map",
    "Zonal": "zonal_mean",
    "Meridional": "meridional_mean",
}


def multi_plot_file_name(var, season, ptype, lev=None):
    """Return the file name of a multi-case plot.

    Parameters
    ----------
    var : str
        Variable name.
    season : str
        Season name, e.g. ``"ANN"``.
    ptype : str
        Plot type, e.g. ``"LatLon"``, ``"NHPolar"`` or ``"Zonal"``.
    lev : int, optional
        Pressure level (hPa) of the plot, if any.

    Returns
    -------
    str
        The plot's file name.
    """
    name = f"{var}_{lev}hpa" if lev else var
    return f"{name}_{season}_{ptype}_Mean_multi_plot.png"


def multi_plot_data_needed(adfobj, var, season, ptype, names=None):
    """Whether a case's existing plot must be made again for a multi-case plot.

    With ``redo_plot`` false, the plotting scripts skip a plot that exists,
    and so keep none of its data for the multi-case plots.  If one of those
    multi-case plots is missing (e.g. it was deleted, or the run that made
    the single-case plots had one test case), the single-case plot is made
    again to keep its data.

    Only variables the reference has keep data for the multi-case plots;
    for others nothing would come of making the plot again.

    Parameters
    ----------
    adfobj : AdfDiag
        The ADF object.
    var : str
        Variable name.
    season : str
        Season name, e.g. ``"ANN"``.
    ptype : str
        Plot type, e.g. ``"LatLon"``, ``"NHPolar"``, ``"Zonal"``.
    names : list of str, optional
        Names of the multi-case plots made from the plot's data, as in
        :func:`multi_plot_file_name`: e.g. ``"T_850hpa"`` for a map at a
        pressure level, or ``["T", "T_logp"]`` for a zonal mean with levels.
        Default ``[var]``.

    Returns
    -------
    bool
        ``True`` if a multi-case plot (or postage-stamp plot, see
        :func:`multi_stamp_plots`) is missing and could be made.
    """
    if len(adfobj.data.case_names) < 2:
        return False
    if var not in adfobj.data.ref_var_nam:
        return False
    # End if
    wks = Path(adfobj.main_site_paths["main_site_assets_path"])
    names = names or [var]
    files = [multi_plot_file_name(name, season, ptype) for name in names]
    # The postage-stamp plots too: of every map, and of the zonal and
    # meridional means of variables with levels (those with a log-pressure
    # plot), not of the line plots of the others:
    if ptype not in ("Zonal", "Meridional") or f"{var}_logp" in names:
        files += [
            multi_stamp_file_name(name, season, ptype, diff)
            for name in names
            for diff in (False, True)
        ]
    # End if
    return any(not (wks / name).is_file() for name in files)


def _add_multi_plot_to_website(
    adfobj, plot_file, web_name, case_name, ptype, season, web_category
):
    """Add one multi-case plot to the main website."""
    adfobj.add_website_data(
        plot_file,
        web_name,
        case_name,
        multi_plot_ext=MULTI_PLOT_EXTS[ptype],
        category=web_category,
        season=season,
        plot_type=ptype,
        multi_case=True,
        script=__file__,
    )


def _multi_case_data(multi_dict_var, case_names, season, ptype, lev=None):
    """Return every case's kept plot data for one season (and level).

    Returns ``None`` if any case has none, e.g. because its single-case
    plots already existed and were not redone, so no data was kept.
    """
    case_data = []
    for case_name in case_names:
        data = multi_dict_var.get(case_name, {}).get(season, {}).get(ptype, {})
        if lev is not None:
            data = data.get(lev, {})
        # End if
        if not all(data.get(key) for key in ("m_data", "o_data", "diff_data")):
            return None
        # End if
        case_data.append(data)
    # End for
    return case_data


def _multi_plot_seasons(multi_dict_var, case_names, seasons=None):
    """Return the seasons to make multi-case plots for.

    These are ``seasons`` if given, otherwise the seasons that any case
    kept data for.
    """
    if seasons is not None:
        return list(seasons)
    # End if
    plot_seasons = []
    for case_name in case_names:
        for season in multi_dict_var.get(case_name, {}):
            if season not in plot_seasons:
                plot_seasons.append(season)
    # End for
    return plot_seasons


def _multi_plot_needed(
    adfobj, wks, var, ptype, season, case_names, web_category, lev=None
):
    """Check whether a multi-case plot has to be made.

    A plot that already exists is added to the website, and is only
    made again if "redo_plot" is set.

    Returns
    -------
    pathlib.Path or None
        The path of the plot to make, or ``None`` if it is not needed.
    """
    plot_file = Path(wks) / multi_plot_file_name(var, season, ptype, lev)
    web_name = f"{var}_{lev}hpa" if lev else var
    if plot_file.is_file() and not adfobj.get_basic_info("redo_plot"):
        adfobj.debug_log(f"'{plot_file}' exists and clobber is false.")
        _add_multi_plot_to_website(
            adfobj, plot_file, web_name, case_names[0], ptype, season, web_category
        )
        return None
    # End if
    return plot_file


def multi_map_plots(
    wks,
    var,
    ptype,
    case_names,
    nicknames,
    case_climo_yrs,
    baseline_climo_yrs,
    multi_dict_var,
    web_category,
    adfobj,
    seasons=None,
    **kwargs,
):
    """Plot every test case against the baseline in one figure of maps.

    Each row holds one test case, the baseline and their difference.
    The plotted data are the fields kept by :func:`plot_map_and_save`
    (lat/lon) or :func:`make_polar_plot` (polar) for each case.

    Parameters
    ----------
    wks : pathlib.Path
        Directory to save the plots in (the main website's assets).
    var : str
        Variable name.
    ptype : str
        Plot type: ``"LatLon"``, ``"NHPolar"`` or ``"SHPolar"``.
    case_names : list of str
        Test case names.
    nicknames : list
        The test case nicknames (a list) and the baseline nickname.
    case_climo_yrs : list
        The test cases' start years (a list) and end years (a list).
    baseline_climo_yrs : list
        The baseline start and end years (not shown when the baseline is
        observations).
    multi_dict_var : dict
        Kept plot data, as ``[case][season][ptype][key]`` or
        ``[case][season][ptype][lev][key]``, where key is "m_data",
        "o_data" or "diff_data".
    web_category : str or None
        Website category of the variable.
    adfobj : AdfDiag
        The diagnostics object.
    seasons : list of str, optional
        Seasons to plot.  If not given, the seasons any case kept data for;
        give them so that plots made by an earlier run are added to the
        website when no case kept any data.
    **kwargs
        Variable defaults; ``levs`` lists the pressure levels to plot.

    Returns
    -------
    None
        Saves the plots and adds them to the website.
    """
    # Panel headers as on the single-case plots (no years for observations):
    base_years = None if getattr(adfobj, "compare_obs", False) else baseline_climo_yrs

    # -----------------------------
    # Projection Setup
    # -----------------------------
    if ptype == "LatLon":
        central_longitude = plot_utils.get_central_longitude(adfobj)
        proj = ccrs.PlateCarree(central_longitude=central_longitude)

        lon_formatter = LongitudeFormatter(
            number_format="0.0f", degree_symbol="", dateline_direction_label=False
        )
        lat_formatter = LatitudeFormatter(number_format="0.0f", degree_symbol="")
        domain = None

    elif ptype == "NHPolar":
        proj = ccrs.NorthPolarStereo()
        domain = [-180, 180, 45, 90]
        lon_formatter = lat_formatter = None

    elif ptype == "SHPolar":
        proj = ccrs.SouthPolarStereo()
        domain = [-180, 180, -90, -45]
        lon_formatter = lat_formatter = None

    else:
        raise AdfError(f"ptype must be LatLon, NHPolar, or SHPolar (got {ptype})")

    plot_seasons = _multi_plot_seasons(multi_dict_var, case_names, seasons)

    lev_list = kwargs.get("levs") or [None]

    nrows = len(case_names)

    for lev in lev_list:
        title_var = f"{var}_{lev}hpa" if lev else var
        for season in plot_seasons:
            case_data = _multi_case_data(multi_dict_var, case_names, season, ptype, lev)
            # The postage-stamp plots (every case's field, and every case's
            # difference, on one image each):
            if case_data is not None:
                multi_stamp_plots(
                    adfobj,
                    wks,
                    title_var,
                    ptype,
                    season,
                    case_data,
                    (nicknames, case_climo_yrs, base_years),
                    **kwargs,
                )
            # End if
            plot_file = _multi_plot_needed(
                adfobj, wks, var, ptype, season, case_names, web_category, lev
            )
            if plot_file is None:
                continue
            # End if
            if case_data is None:
                print(
                    f"\t    Skipping multi-case {ptype} plot for {title_var}, {season}:"
                    " not every case kept data for it (a case that could not be plotted"
                    " keeps none)."
                )
                continue
            # End if

            fig, gs = _multi_figure(
                ptype, nrows, f"All Case Comparison for {title_var}: {season}"
            )

            # -----------------------------
            # Plot Panels
            # -----------------------------
            for r in range(nrows):
                titles = _multi_row_titles(nicknames, case_climo_yrs, base_years, r)
                for c, key in enumerate(["m_data", "o_data", "diff_data"]):
                    case = case_data[r][key]
                    ax = fig.add_subplot(gs[r, MULTI_GRID_COLS[c]], projection=proj)

                    # Polar coordinates are kept already projected
                    # (see make_polar_plot), lat/lon ones are not:
                    # Lat/lon panels are projected after contouring, as on the
                    # single-case maps (``transform_first``): projecting the
                    # contour polygons instead can fail in cartopy/shapely
                    # (e.g. CLDLIQ at 200 hPa, almost all in one level).
                    if ptype == "LatLon":
                        proj_kw = {
                            "transform": ccrs.PlateCarree(),
                            "transform_first": True,
                        }
                    else:
                        proj_kw = {}
                    # End if
                    # A native-grid panel is rasterized onto the axes as they
                    # are, so their extent is set first:
                    if _is_native(case["da"]):
                        if ptype == "LatLon":
                            ax.set_global()
                        else:
                            ax.set_extent(domain, ccrs.PlateCarree())
                        # End if
                    # End if
                    # Values beyond the levels are drawn in the end colors,
                    # with arrows on the colorbar, as on the single-case
                    # plots (without extend they are blank):
                    extend = case["contourf_opt"].get(
                        "extend_diff" if c == 2 else "extend_sim", "neither"
                    )
                    cf = _draw_multi_field(
                        ax,
                        case,
                        case["levels"],
                        case["cmap"],
                        case["norm"],
                        extend,
                        proj_kw,
                    )
                    ax.coastlines()

                    # Map formatting
                    if ptype == "LatLon":
                        ax.spines["geo"].set_linewidth(1.5)
                        ax.set_xticks(np.linspace(-180, 120, 6), crs=proj)
                        ax.set_yticks(np.linspace(-90, 90, 7), crs=proj)
                        ax.tick_params(labelsize=8)
                        ax.xaxis.set_major_formatter(lon_formatter)
                        ax.yaxis.set_major_formatter(lat_formatter)
                    else:
                        theta = np.linspace(0, 2 * np.pi, 100)
                        center, radius = [0.5, 0.5], 0.5
                        verts = np.vstack([np.sin(theta), np.cos(theta)]).T
                        circle = mpl.path.Path(verts * radius + center)
                        ax.set_boundary(circle, transform=ax.transAxes)
                        ax.set_extent(domain, ccrs.PlateCarree())

                    # Headers and statistics, as on the single-case plots:
                    _multi_map_panel_text(ax, ptype, case, titles[c], diff=c == 2)

                    # Colorbars (the test and baseline share one), skipped
                    # when there is nothing finite to show:
                    if c in (1, 2) and np.isfinite(cf.get_array()).any():
                        ax.apply_aspect()
                        pos = ax.get_position()
                        offset = 0.01 if ptype == "LatLon" else 0.015
                        cbar_ax = fig.add_axes(
                            [pos.x1 + offset, pos.y0, 0.015, pos.height]
                        )
                        cbar = fig.colorbar(
                            cf,
                            cax=cbar_ax,
                            orientation="vertical",
                            **case["contourf_opt"]["colorbar_opt"],
                        )
                        cbar.ax.tick_params(labelsize=_multi_font(ptype))
                        # Units above the colorbar, as on the single-case maps:
                        units = case["contourf_opt"].get(
                            "diff_units_label" if c == 2 else "units_label", ""
                        )
                        cbar.ax.set_title(
                            units,
                            fontsize=_multi_font(ptype),
                            pad=CBAR_LABELPAD,
                            loc="left",
                        )
                    # End if
                # End for (panels)
            # End for (rows)

            fig.savefig(plot_file, bbox_inches="tight", dpi=300)
            plt.close(fig)

            _add_multi_plot_to_website(
                adfobj, plot_file, title_var, case_names[0], ptype, season, web_category
            )
        # End for (seasons)
    # End for (levels)


# --------------------------------------------------------------------------
# CVDP-style "postage stamp" multi-case plots
# --------------------------------------------------------------------------
# Alongside each row-per-case multi-case plot, two more images: every test
# case's field ("_multi_stamps") and every test case's difference from the
# reference ("_multi_stamps_diff"), as small panels in a grid with one shared
# colorbar, and the reference itself on top of both.  Made for the lat/lon
# and polar maps, and the zonal and meridional means of variables with
# vertical levels (the line plots of the others already have every case on
# one set of axes).

# Panels per row of the grid:
STAMP_COLS = {"LatLon": 3, "Polar": 4, "Zonal": 3, "Meridional": 3}
# Panel height / width:
_STAMP_ASPECT = {"LatLon": 0.5, "Polar": 1.0, "Zonal": 0.5, "Meridional": 0.5}
# Room (inches) left of each panel (its tick labels), above it (its header
# and statistics) and below it (its tick labels and, on polar maps, the
# statistics), and between the reference and the grid:
_STAMP_LEFT = {"LatLon": 0.45, "Polar": 0.6, "Zonal": 0.6, "Meridional": 0.6}
_STAMP_HEAD = {"LatLon": 0.55, "Polar": 0.15, "Zonal": 0.55, "Meridional": 0.55}
_STAMP_FOOT = {"LatLon": 0.3, "Polar": 0.5, "Zonal": 0.45, "Meridional": 0.45}
_STAMP_WIDTH = 16
_STAMP_TITLE = 0.6
_STAMP_CBAR = 0.9  # the shared colorbar along the bottom
_STAMP_REF_GAP = 0.25


def multi_stamp_file_name(name, season, ptype, diff=False):
    """File name of a postage-stamp multi-case plot (see
    :func:`multi_plot_file_name`; ``name`` includes any pressure level,
    e.g. ``"T_850hpa"`` or ``"T_logp"``)."""
    kind = "multi_stamps_diff" if diff else "multi_stamps"
    return f"{name}_{season}_{ptype}_Mean_{kind}.png"


def _stamp_kind(ptype):
    """Layout kind of a plot type: polar maps share one."""
    return "Polar" if ptype in ("NHPolar", "SHPolar") else ptype


def _stamp_layout(ptype, ncases):
    """Figure size and panel positions of a postage-stamp plot.

    Returns the figure size (inches), the reference panel's and each test
    case panel's rectangle, and the shared colorbar's rectangle, all as
    figure fractions ``[left, bottom, width, height]``.
    """
    kind = _stamp_kind(ptype)
    ncols = min(STAMP_COLS[kind], ncases)
    nrows = int(np.ceil(ncases / ncols))
    left, head, foot = _STAMP_LEFT[kind], _STAMP_HEAD[kind], _STAMP_FOOT[kind]
    # (room on the right for the reference's own colorbar):
    right = 1.0
    pw = (_STAMP_WIDTH - right - ncols * left) / ncols
    ph = pw * _STAMP_ASPECT[kind]
    row = head + ph + foot
    height = _STAMP_TITLE + row + _STAMP_REF_GAP + nrows * row + _STAMP_CBAR
    fw, fh = _STAMP_WIDTH, height

    def rect(x, top):
        """Panel rectangle from its left edge and the top of its row (inches)."""
        return [x / fw, (fh - top - head - ph) / fh, pw / fw, ph / fh]

    # The reference, centered above the grid:
    ref = rect((_STAMP_WIDTH - right - pw + left) / 2, _STAMP_TITLE)
    panels = []
    for i in range(ncases):
        r, c = divmod(i, ncols)
        # (a last, shorter row is centered too):
        in_row = min(ncols, ncases - r * ncols)
        x0 = (_STAMP_WIDTH - right - in_row * (pw + left)) / 2
        top = _STAMP_TITLE + row + _STAMP_REF_GAP + r * row
        panels.append(rect(x0 + left + c * (pw + left), top))
    # End for
    cbar = [0.25, 0.45 * _STAMP_CBAR / fh, 0.5, 0.18 / fh]
    return (fw, fh), ref, panels, cbar


def _same_levels(cases, key, levels_key):
    """Whether every case's panel ``key`` has the same contour levels."""
    first = np.asarray(cases[0][key][levels_key])
    return all(
        np.array_equal(np.asarray(case[key][levels_key]), first) for case in cases
    )


def _stamp_contours(fields, ref, diffs, **kwargs):
    """Contour levels, colormaps and norms shared by every stamp.

    From :func:`plotting_utils.prep_contour_plot` with every test case's
    field, the reference and every difference together, so that the panels
    share one colorbar.  ``kwargs`` are the variable's plot settings, so
    levels set there are used as on the single-case plots.
    """

    def joined(das):
        """All the fields' values in one array, with the first one's units."""
        vals = np.concatenate([np.asarray(da).ravel() for da in das])
        return xr.DataArray(vals, attrs=getattr(das[0], "attrs", {}))

    return plot_utils.prep_contour_plot(
        joined(fields + [ref]), joined([ref]), joined(diffs), **kwargs
    )


def _stamp_extend(das, levels):
    """Colorbar extend for fields drawn on ``levels``: an arrow at each end
    that any of them goes beyond."""
    levels = np.asarray(levels)
    if len(np.unique(levels)) < 2:
        return "neither"
    # End if
    lows = [np.nanmin(np.asarray(da)) for da in das]
    highs = [np.nanmax(np.asarray(da)) for da in das]
    under = np.nanmin(lows) < levels.min()
    over = np.nanmax(highs) > levels.max()
    return {(True, True): "both", (True, False): "min", (False, True): "max"}.get(
        (bool(under), bool(over)), "neither"
    )


def _field_stats(da, diff_of=None, ptype="Zonal"):
    """Mean, max, min (and RMSE, for a difference) of a pressure section.

    The mean is weighted by cos(latitude) for a zonal mean and uniform for
    a meridional mean (and over pressure levels, as plotted).
    """
    vals = np.ma.masked_invalid(np.asarray(da))
    if ptype == "Zonal" and "lat" in getattr(da, "dims", ()):
        wgt = np.broadcast_to(np.cos(np.deg2rad(np.asarray(da["lat"]))), vals.shape)
    else:
        wgt = np.ones(vals.shape)
    # End if
    stats = {
        "mean": float(np.ma.average(vals, weights=wgt)),
        "max": float(vals.max()),
        "min": float(vals.min()),
    }
    if diff_of is not None:
        stats["d_rmse"] = float(np.sqrt(np.ma.average(vals**2, weights=wgt)))
    # End if
    return stats


def _stamp_titles(nicknames, case_climo_yrs, base_years, ncases, diff):
    """Headers of the reference panel and of each test case's stamp."""
    ref = _panel_title("Baseline", nicknames[1], base_years)
    tests = []
    for r in range(ncases):
        years = (case_climo_yrs[0][r], case_climo_yrs[-1][r])
        if diff:
            # (the baseline is named on the reference panel above):
            title = f"{nicknames[0][r]} \u2212 Baseline\nyears: {years[0]}-{years[-1]}"
        else:
            title = _panel_title("Test", nicknames[0][r], years)
        # End if
        tests.append(title)
    # End for
    return ref, tests


def _panel_mappable(ax):
    """What a stamp panel's colorbar is made from: its contours, or its image
    for a native-grid raster (None if it has neither)."""
    # (images first: cartopy's coastlines are a collection too)
    if ax.images:
        return ax.images[0]
    # End if
    return ax.collections[0] if ax.collections else None


# pylint: disable-next=too-many-arguments,too-many-positional-arguments,too-many-locals
def _stamp_figure(
    ptype, ref_panel, panels, titles, title, cp_info, diff, draw, log_p=False
):
    """Draw one postage-stamp figure.

    ``ref_panel`` and ``panels`` are the reference's and each test case's
    (data, statistics) as ``draw`` (a function of axes, data, levels, cmap,
    norm, extend) plots them; ``titles`` the reference's and the panels'
    headers; ``cp_info`` from :func:`_stamp_contours`.  On the field image
    the reference shares the grid's colorbar; on the difference image it
    keeps its own, to its right.
    """
    (fw, fh), ref_rect, rects, cbar_rect = _stamp_layout(ptype, len(panels))
    # (at the resolution it is saved at, which native-grid rasters are drawn at):
    fig = plt.figure(figsize=(fw, fh), dpi=200)
    fig.suptitle(title, fontsize=16, y=1 - 0.1 / fh, va="top")
    kind = "diff" if diff else "sim"
    sim = (
        cp_info["levels_sim"],
        cp_info["cmap_sim"],
        cp_info["norm_sim"],
        cp_info["extend_sim"],
    )
    grid = (
        cp_info[f"levels_{kind}"],
        cp_info[f"cmap_{kind}"],
        cp_info[f"norm_{kind}"],
        cp_info[f"extend_{kind}"],
    )
    text_ptype = ptype if ptype in ("NHPolar", "SHPolar") else "LatLon"

    def one(rect, data, stats, header, contours, is_diff):
        ax = draw(fig, rect, data, *contours, log_p=log_p)
        _multi_map_panel_text(ax, text_ptype, stats, header, diff=is_diff)
        return ax

    ref_ax = one(ref_rect, *ref_panel, titles[0], sim, False)
    img = None
    for rect, (data, stats), header in zip(rects, panels, titles[1]):
        ax = one(rect, data, stats, header, grid, diff)
        img = _panel_mappable(ax) or img
    # End for

    units_key = "diff_units_label" if diff else "units_label"
    cbar_opt = dict(cp_info["diff_colorbar_opt" if diff else "colorbar_opt"])
    cbar_opt.pop("orientation", None)
    if img is not None:
        cbar = fig.colorbar(
            img, cax=fig.add_axes(cbar_rect), orientation="horizontal", **cbar_opt
        )
        cbar.ax.tick_params(labelsize=10)
        cbar.set_label(cp_info.get(units_key, ""), fontsize=10)
    # End if
    if diff and _panel_mappable(ref_ax):
        # The reference's own colorbar, to its right:
        pos = ref_ax.get_position()
        offset = 0.01 if ptype == "LatLon" else 0.015
        ref_opt = dict(cp_info["colorbar_opt"])
        ref_opt.pop("orientation", None)
        cbar = fig.colorbar(
            _panel_mappable(ref_ax),
            cax=fig.add_axes([pos.x1 + offset, pos.y0, 0.012, pos.height]),
            orientation="vertical",
            **ref_opt,
        )
        cbar.ax.tick_params(labelsize=_multi_font(ptype))
        cbar.ax.set_title(
            cp_info.get("units_label", ""),
            fontsize=_multi_font(ptype),
            pad=CBAR_LABELPAD,
            loc="left",
        )
    # End if
    return fig


def _stamp_map_drawer(ptype, adfobj):
    """The panel-drawing function of a postage-stamp map (see
    :func:`_stamp_figure`)."""
    if ptype == "LatLon":
        proj = ccrs.PlateCarree(
            central_longitude=plot_utils.get_central_longitude(adfobj)
        )
        proj_kw = {"transform": ccrs.PlateCarree(), "transform_first": True}
    elif ptype == "NHPolar":
        proj, proj_kw = ccrs.NorthPolarStereo(), {}
    else:
        proj, proj_kw = ccrs.SouthPolarStereo(), {}
    # End if
    domain = {"NHPolar": [-180, 180, 45, 90], "SHPolar": [-180, 180, -90, -45]}

    # pylint: disable-next=too-many-arguments,too-many-positional-arguments
    def draw(fig, rect, case, levels, cmap, norm, extend, log_p=False):
        del log_p
        ax = fig.add_axes(rect, projection=proj)
        # A native-grid panel is rasterized onto the axes as they are, so
        # their extent is set first:
        if _is_native(case["da"]):
            if ptype == "LatLon":
                ax.set_global()
            else:
                ax.set_extent(domain[ptype], ccrs.PlateCarree())
            # End if
        # End if
        _draw_multi_field(ax, case, levels, cmap, norm, extend, proj_kw)
        ax.coastlines()
        if ptype == "LatLon":
            ax.spines["geo"].set_linewidth(1.2)
            ax.set_xticks(np.linspace(-180, 120, 6), crs=proj)
            ax.set_yticks(np.linspace(-90, 90, 7), crs=proj)
            ax.tick_params(labelsize=7)
            ax.xaxis.set_major_formatter(
                LongitudeFormatter(
                    number_format="0.0f",
                    degree_symbol="",
                    dateline_direction_label=False,
                )
            )
            ax.yaxis.set_major_formatter(
                LatitudeFormatter(number_format="0.0f", degree_symbol="")
            )
        else:
            theta = np.linspace(0, 2 * np.pi, 100)
            verts = np.vstack([np.sin(theta), np.cos(theta)]).T
            circle = mpl.path.Path(verts * 0.5 + [0.5, 0.5])
            ax.set_boundary(circle, transform=ax.transAxes)
            ax.set_extent(domain[ptype], ccrs.PlateCarree())
        # End if
        return ax

    return draw


def _stamp_lev_drawer(ptype):
    """The panel-drawing function of a postage-stamp pressure section (see
    :func:`_stamp_figure`)."""
    plot_func = _multi_mean_plot_func(ptype)
    settings = MULTI_MEAN_SETTINGS[ptype]

    # pylint: disable-next=too-many-arguments,too-many-positional-arguments
    def draw(fig, rect, data, levels, cmap, norm, extend, log_p=False):
        ax = fig.add_axes(rect)
        xs, fld = data
        if len(np.unique(np.asarray(levels))) < 2:
            plot_func(xs, fld, ax=ax)
            ax.text(0.4, 0.4, EMPTY_MESSAGE, transform=ax.transAxes, bbox=props)
        else:
            plot_func(
                xs, fld, ax=ax, norm=norm, cmap=cmap, levels=levels, extend=extend
            )
        # End if
        ax.tick_params(labelsize=7)
        ax.xaxis.set_major_locator(MultipleLocator(settings["xtick"]))
        ax.set_xlabel(settings["xlabel"], fontsize=7)
        ax.set_ylabel("PRESSURE [hPa]", fontsize=7)
        if log_p:
            ax.set_yscale("log")
        # End if
        return ax

    return draw


def _stamp_files_needed(adfobj, wks, name, ptype, season):
    """The postage-stamp files (field, difference) still to be made."""
    redo = adfobj.get_basic_info("redo_plot")
    files = {}
    for diff in (False, True):
        path = Path(wks) / multi_stamp_file_name(name, season, ptype, diff)
        if redo or not path.is_file():
            files[diff] = path
        # End if
    # End for
    return files


# pylint: disable-next=too-many-arguments,too-many-positional-arguments,too-many-locals
def multi_stamp_plots(
    adfobj,
    wks,
    name,
    ptype,
    season,
    case_data,
    headers,
    log_p=False,
    **kwargs,
):
    """Make the two postage-stamp plots of one variable, season (and level).

    Parameters
    ----------
    adfobj : AdfDiag
        The ADF object.
    wks : pathlib.Path
        Directory to save the plots in (the main website's assets).
    name : str
        Plot name: the variable, with any pressure level (``"T_850hpa"``) or
        log pressure (``"T_logp"``).
    ptype : str
        ``"LatLon"``, ``"NHPolar"``, ``"SHPolar"``, ``"Zonal"`` or
        ``"Meridional"``.
    season : str
        Season name.
    case_data : list of dict
        Every case's kept data, as from :func:`_multi_case_data`.
    headers : tuple
        The nicknames, the cases' climo years and the baseline's years (None
        for observations), as passed to the row-per-case plots.
    log_p : bool
        Pressure sections only: put the pressure axis on a log scale.
    **kwargs
        Variable defaults: the plot settings of the pressure sections (maps
        use the contours their single-case plots used, see below).

    Returns
    -------
    list of pathlib.Path
        The plots made.
    """
    files = _stamp_files_needed(adfobj, wks, name, ptype, season)
    if not files:
        return []
    # End if
    nicknames, case_climo_yrs, base_years = headers
    ncases = len(case_data)
    if ptype in ("Zonal", "Meridional"):
        coord = MULTI_MEAN_SETTINGS[ptype]["coord"]
        draw = _stamp_lev_drawer(ptype)

        def panel(data, is_diff=False):
            return (data[coord], data["da"]), _field_stats(
                data["da"], diff_of=True if is_diff else None, ptype=ptype
            )

        ref = case_data[0]["o_data"]
        cp_info = _stamp_contours(
            [c["m_data"]["da"] for c in case_data],
            ref["da"],
            [c["diff_data"]["da"] for c in case_data],
            **kwargs,
        )
    else:
        draw = _stamp_map_drawer(ptype, adfobj)

        def panel(data, is_diff=False):
            del is_diff
            return data, data

        ref = case_data[0]["o_data"]
        # The single-case maps' contours, where every case used the same
        # (set in the variable defaults); otherwise worked out from all of
        # them together:
        cp_info = _stamp_contours(
            [c["m_data"]["da"] for c in case_data],
            ref["da"],
            [c["diff_data"]["da"] for c in case_data],
            **{k: v for k, v in kwargs.items() if k in ("colormap", "diff_colormap")},
        )
        for kind, key in (("sim", "m_data"), ("diff", "diff_data")):
            if _same_levels(case_data, key, "levels"):
                first = case_data[0][key]
                cp_info[f"levels_{kind}"] = first["levels"]
                cp_info[f"cmap_{kind}"] = first["cmap"]
                cp_info[f"norm_{kind}"] = first["norm"]
                opt = first["contourf_opt"]
                cp_info[f"extend_{kind}"] = opt.get(
                    "extend_diff" if kind == "diff" else "extend_sim",
                    cp_info[f"extend_{kind}"],
                )
                cp_info["colorbar_opt" if kind == "sim" else "diff_colorbar_opt"] = (
                    opt.get("colorbar_opt", {})
                )
                label = "units_label" if kind == "sim" else "diff_units_label"
                cp_info[label] = opt.get(label, cp_info.get(label, ""))
            # End if
        # End for
    # End if

    # Arrows on the shared colorbars for whatever any panel goes beyond
    # (the reference shares the fields' colorbar):
    tests = [c["m_data"]["da"] for c in case_data]
    cp_info["extend_sim"] = _stamp_extend(tests + [ref["da"]], cp_info["levels_sim"])
    cp_info["extend_diff"] = _stamp_extend(
        [c["diff_data"]["da"] for c in case_data], cp_info["levels_diff"]
    )
    shown = name[: -len("_logp")] if log_p and name.endswith("_logp") else name

    made = []
    for diff, path in files.items():
        ref_title, test_titles = _stamp_titles(
            nicknames, case_climo_yrs, base_years, ncases, diff
        )
        key = "diff_data" if diff else "m_data"
        fig = _stamp_figure(
            ptype,
            panel(ref),
            [panel(c[key], diff) for c in case_data],
            (ref_title, test_titles),
            f"All Case {'Differences' if diff else 'Fields'} for {shown}: {season}"
            + (" (log pressure)" if log_p else ""),
            cp_info,
            diff,
            draw,
            log_p=log_p,
        )
        fig.savefig(path, bbox_inches="tight", dpi=200)
        plt.close(fig)
        made.append(path)
    # End for
    return made


# Layout of the multi-case maps, which the multi-case zonal and meridional
# plots of variables with vertical levels copy so that they are the same
# size.  Columns are test, spacer, baseline, spacer, difference: the test
# and baseline share the colorbar in the second spacer:
MULTI_FIG_WIDTH = 16
MULTI_LATLON_WIDTH_RATIOS = [1, 0.015, 1, 0.24, 1]
MULTI_GRID_COLS = {0: 0, 1: 2, 2: 4}
_MULTI_SIDES = {"left": 0.06, "right": 0.94, "wspace": 0.1}
# Room (inches) above each row of panels for its headers (the case name and
# years; on lat/lon maps also three lines of statistics), below each row
# for its tick labels, and above the first row for the figure title:
# (a polar map's headers sit in the empty top-left corner of its panel, so
# it needs little room above it):
_MULTI_HEAD = {"LatLon": 0.55, "Zonal": 0.55, "Meridional": 0.55, "Polar": 0.15}
# (a polar map's statistics hang below its panel, see _multi_map_panel_text):
_MULTI_FOOT = {"LatLon": 0.3, "Zonal": 0.3, "Meridional": 0.3, "Polar": 0.45}
_MULTI_TITLE = 0.45
# Size (points) of the text on the panels and colorbars (not the title):
_MULTI_FONT = {"Polar": 10}
_MULTI_FONT_DEFAULT = 8


def _multi_font(ptype):
    """Font size of the panel and colorbar text of a multi-case plot."""
    kind = "Polar" if ptype in ("NHPolar", "SHPolar") else ptype
    return _MULTI_FONT.get(kind, _MULTI_FONT_DEFAULT)


def _multi_layout(ptype, nrows):
    """Size and grid of a multi-case figure of ``nrows`` rows of panels.

    Each panel has the shape of a global lat/lon map (2:1), or is square
    for a polar map; the figure is just tall enough for the panels, their
    headers and tick labels, so it has no empty bands.

    Returns
    -------
    tuple
        ``(height, grid_kw)``: the figure height in inches (it is
        ``MULTI_FIG_WIDTH`` wide) and the GridSpec settings.
    """
    kind = "Polar" if ptype in ("NHPolar", "SHPolar") else ptype
    aspect = 1.0 if kind == "Polar" else 0.5
    ncols = len(MULTI_LATLON_WIDTH_RATIOS)
    width = MULTI_FIG_WIDTH * (_MULTI_SIDES["right"] - _MULTI_SIDES["left"])
    cell = width / (ncols + _MULTI_SIDES["wspace"] * (ncols - 1))
    panel_h = aspect * cell * ncols / sum(MULTI_LATLON_WIDTH_RATIOS)
    head, foot = _MULTI_HEAD[kind], _MULTI_FOOT[kind]
    height = _MULTI_TITLE + nrows * (head + panel_h + foot)
    grid_kw = {
        "nrows": nrows,
        "ncols": ncols,
        "width_ratios": MULTI_LATLON_WIDTH_RATIOS,
        "top": 1 - (_MULTI_TITLE + head) / height,
        "bottom": foot / height,
        "hspace": (head + foot) / panel_h,
        **_MULTI_SIDES,
    }
    return height, grid_kw


def _multi_fig_height(ptype, nrows):
    """Height (inches) of a multi-case figure of ``nrows`` cases."""
    return _multi_layout(ptype, nrows)[0]


def _multi_figure(ptype, nrows, title):
    """A multi-case figure with its title, and the grid for its panels."""
    height, grid_kw = _multi_layout(ptype, nrows)
    # (at the resolution it is saved at, which native-grid rasters are drawn at):
    fig = plt.figure(figsize=(MULTI_FIG_WIDTH, height), dpi=300)
    grid = gridspec.GridSpec(figure=fig, **grid_kw)
    fig.suptitle(title, fontsize=16, y=1 - 0.1 / height, va="top")
    return fig, grid


def _panel_title(role, name, years=None):
    """A panel header as on the single-case plots: bold role, name, years."""
    title = r"$\mathbf{" + role + r"}:$" + f"{name}"
    if years is not None and all(y is not None for y in years):
        title += f"\nyears: {years[0]}-{years[-1]}"
    # End if
    return title


def _multi_row_titles(nicknames, case_climo_yrs, base_years, row):
    """Headers of one case's test, baseline and difference panels.

    ``base_years`` is None when the baseline is observations.
    """
    case_years = (case_climo_yrs[0][row], case_climo_yrs[-1][row])
    return [
        _panel_title("Test", nicknames[0][row], case_years),
        _panel_title("Baseline", nicknames[1], base_years),
        r"$\mathbf{Test} - \mathbf{Baseline}$",
    ]


def _bold_stats_text(mean, vmax, vmin):
    """Mean/Max/Min lines, with the names in bold."""
    return "\n".join(
        rf"$\mathbf{{{name}:}}$ {val:5.2f}"
        for name, val in (("Mean", mean), ("Max", vmax), ("Min", vmin))
    )


def _multi_map_panel_text(ax, ptype, case, title, diff=False):
    """Header, statistics and (difference panels) RMSE of a multi-case map.

    As on the single-case plots: lat/lon maps have the statistics stacked
    at the top right and the RMSE above the middle; polar maps have the
    header in the top-left corner, the statistics at the lower left, and
    the RMSE at the lower right, level with the statistics' last line.
    """
    fs = _multi_font(ptype)
    stats = _bold_stats_text(case["mean"], case["max"], case["min"])
    rmse = case.get("d_rmse") if diff else None
    rmse = rf"$\mathbf{{RMSE:}}$ {rmse:.3f}" if rmse is not None else None
    if ptype == "LatLon":
        ax.set_title(title, loc="left", fontsize=fs)
        ax.set_title(stats, loc="right", fontsize=fs)
        if rmse:
            ax.set_title(rmse, loc="center", fontsize=fs)
        # End if
    else:
        # The header just inside the panel's top-left corner, beside the
        # circle rather than above it:
        ax.text(-0.02, 1.0, title, transform=ax.transAxes, fontsize=fs, va="top")
        # The statistics' first line is just above the bottom of the panel,
        # where the circle is narrow enough to leave the corners free, and
        # the rest below it (three lines of about 1.25 font sizes each).  The
        # RMSE's bottom is level with theirs (the Min line), as on the
        # single-case plots, and it ends at the panel's right edge:
        bottom = {
            "xycoords": "axes fraction",
            "xytext": (0, (1.6 - 3 * 1.25) * fs),
            "textcoords": "offset points",
            "fontsize": fs,
            "va": "bottom",
        }
        ax.annotate(stats, xy=(-0.05, 0.0), **bottom)
        if rmse:
            ax.annotate(rmse, xy=(1.0, 0.0), ha="right", **bottom)
        # End if
    # End if


# How the multi-case zonal and meridional mean plots differ: the plotting
# function, the coordinate kept with the data ("lats" or "lons"), the x-axis
# label and tick spacing (degrees), and the variable defaults' section that
# the contour settings are read from, as in the single-case plots:
MULTI_MEAN_SETTINGS = {
    "Zonal": {
        "plot": "zonal_plot",
        "coord": "lats",
        "xlabel": "LATITUDE",
        "xtick": 30,
        "plot_type": "zonal_mean",
    },
    "Meridional": {
        "plot": "meridional_plot",
        "coord": "lons",
        "xlabel": "LONGITUDE",
        "xtick": 60,
        "plot_type": "meridional_mean",
    },
}


def _multi_mean_plot_func(ptype):
    """The zonal or meridional plotting function of a multi-case plot."""
    return {"zonal_plot": zonal_plot, "meridional_plot": meridional_plot}[
        MULTI_MEAN_SETTINGS[ptype]["plot"]
    ]


# pylint: disable-next=too-many-arguments,too-many-positional-arguments
def _multi_mean_lev_row(
    fig, axes, fields, title_texts, ptype="Zonal", log_p=False, **kwargs
):
    """Draw one case's pressure panels in a multi-case zonal or meridional plot.

    The test, baseline and difference panels go side by side, as on the
    multi-case lat/lon maps: the test and baseline share the colorbar to
    the right of the baseline panel, and the difference has its own.
    ``fields`` are the (x coordinate, mean) of the test, baseline and
    difference, ``ptype`` is "Zonal" (latitude-pressure) or "Meridional"
    (longitude-pressure), and ``log_p`` puts the pressure axis on a log scale.
    """
    plot_func = _multi_mean_plot_func(ptype)
    (xs, azm), (bxs, bzm), (_, diff) = fields
    cp_info = plot_utils.prep_contour_plot(azm, bzm, diff, **kwargs)
    panels = [
        (xs, azm, "sim", "colorbar_opt"),
        (bxs, bzm, "sim", "colorbar_opt"),
        (xs, diff, "diff", "diff_colorbar_opt"),
    ]
    for c, (ax, (px, fld, kind, cbar_key)) in enumerate(zip(axes, panels)):
        levels = cp_info[f"levels_{kind}"]
        img = None
        if len(np.unique(np.array(levels))) < 2:
            plot_func(px, fld, ax=ax)
            ax.text(0.4, 0.4, EMPTY_MESSAGE, transform=ax.transAxes, bbox=props)
        else:
            img, _ = plot_func(
                px,
                fld,
                ax=ax,
                norm=cp_info[f"norm_{kind}"],
                cmap=cp_info[f"cmap_{kind}"],
                levels=levels,
                extend=cp_info[f"extend_{kind}"],
                **cp_info["contourf_opt"],
            )
        # End if
        ax.set_title(title_texts[c], loc="left", fontsize=8)
        ax.tick_params(labelsize=8)
        ax.xaxis.set_major_locator(MultipleLocator(MULTI_MEAN_SETTINGS[ptype]["xtick"]))
        if log_p:
            ax.set_yscale("log")
        # End if
        # Colorbars (the test and baseline share one), as on the lat/lon maps:
        if c in (1, 2) and img is not None:
            ax.apply_aspect()
            pos = ax.get_position()
            cbar_ax = fig.add_axes([pos.x1 + 0.01, pos.y0, 0.015, pos.height])
            cbar = fig.colorbar(
                img, cax=cbar_ax, orientation="vertical", **cp_info[cbar_key]
            )
            cbar.ax.tick_params(labelsize=CBAR_SIZE)
            units = cp_info["units_label" if kind == "sim" else "diff_units_label"]
            cbar.ax.set_title(units, fontsize=CBAR_SIZE, pad=CBAR_LABELPAD, loc="left")
        # End if
    # End for
    axes[0].set_ylabel("PRESSURE [hPa]", fontsize=8)


# pylint: disable-next=too-many-arguments,too-many-positional-arguments
def _multi_mean_lev_figure(
    case_data, titles, title, ptype="Zonal", log_p=False, **kwargs
):
    """Make the multi-case zonal or meridional plot of a variable with levels.

    It is laid out as the multi-case lat/lon maps are (one row of test,
    baseline and difference panels per case), and is the same size: each
    panel has a global map's 2:1 shape.  ``titles`` are each row's panel
    headers (see :func:`_multi_row_titles`).
    """
    nrows = len(case_data)
    settings = MULTI_MEAN_SETTINGS[ptype]
    fig, grid = _multi_figure(ptype, nrows, title)
    for r in range(nrows):
        axes = [fig.add_subplot(grid[r, MULTI_GRID_COLS[c]]) for c in range(3)]
        for ax in axes:
            ax.set_box_aspect(0.5)  # the shape of a global lat/lon map
        # End for
        _multi_mean_lev_row(
            fig,
            axes,
            [
                (case_data[r][key][settings["coord"]], case_data[r][key]["da"])
                for key in ("m_data", "o_data", "diff_data")
            ],
            titles[r],
            ptype=ptype,
            log_p=log_p,
            **kwargs,
        )
        if r == nrows - 1:
            for ax in axes:
                ax.set_xlabel(settings["xlabel"], fontsize=8)
            # End for
        # End if
    # End for
    return fig


def _strip_label(ax, text):
    """Label a difference strip in its top left corner, above its lines."""
    ax.text(
        0.005,
        0.95,
        text,
        transform=ax.transAxes,
        va="top",
        fontsize=9,
        zorder=200,
        bbox={"facecolor": "w", "alpha": 0.75, "edgecolor": "none", "pad": 1},
    )
    ax.margins(y=0.3)


# Longest line (characters) of a case name in the legend of the multi-case
# line plots; longer names are wrapped onto more lines:
MULTI_LEGEND_WRAP = 30


def _wrap_name(name, width=MULTI_LEGEND_WRAP):
    """Split ``name`` into lines of at most ``width`` characters.

    Lines break after a ".", "_", "-" or space where there is one (case
    names such as ``b.e30_alpha09b.B1850C_MTso.ne30_t233_wgx3.351`` have
    many), otherwise at ``width`` characters.
    """
    lines = []
    rest = str(name)
    while len(rest) > width:
        cut = max(rest.rfind(sep, 0, width) for sep in "._- ") + 1
        if cut <= 0:
            cut = width
        # End if
        lines.append(rest[:cut].rstrip())
        rest = rest[cut:]
    # End while
    return "\n".join(lines + [rest])


def _wrap_title_name(title, width=MULTI_LEGEND_WRAP):
    """Wrap the name in the first line of a panel header (see
    :func:`_panel_title`), after its bold "Test:" or "Baseline:"."""
    first, *rest = title.split("\n")
    start = first.find(":$") + 2 if first.startswith("$") else 0
    first = first[:start] + _wrap_name(first[start:], width)
    return "\n".join([first, *rest])


# tab10 without its gray (index 7), which would look like the dashed
# baseline line: nine clearly different colors for the test cases.
MULTI_LINE_COLORS = [plt.get_cmap("tab10")(i) for i in range(10) if i != 7]


def _multi_line_colors(ncases):
    """Line colors for ``ncases`` test cases, each clearly different.

    Up to nine cases get the colors of :data:`MULTI_LINE_COLORS`; more cases
    than that fall back to the twenty (paired) colors of ``tab20``.
    """
    if ncases <= len(MULTI_LINE_COLORS):
        return MULTI_LINE_COLORS[:ncases]
    return [plt.get_cmap("tab20")(i % 20) for i in range(ncases)]


def _multi_mean_line_figure(case_data, titles, title, ptype="Zonal"):
    """Make the multi-case zonal or meridional plot of a variable without levels.

    A summary panel has every case (each in its own color) and the baseline
    (dashed), with each case's difference from the baseline below it in the
    same colors, and the legend of the cases to its right, so long case
    names do not cover the lines (names longer than ``MULTI_LEGEND_WRAP``
    characters are wrapped there).  Then each case has its own panel and
    difference strip, two to a row.  ``titles`` are each row's panel
    headers (see :func:`_multi_row_titles`).
    """
    plot_func = _multi_mean_plot_func(ptype)
    xkey = MULTI_MEAN_SETTINGS[ptype]["coord"]
    nsim = len(case_data)
    ncols = 2
    nrows_bottom = int(np.ceil(nsim / ncols))
    colors = _multi_line_colors(nsim)
    height = 4 * (1 + nrows_bottom) + 0.15
    fig = plt.figure(figsize=(17, height))
    fig.suptitle(title, fontsize=16, y=1 - 0.1 / height, va="top")
    outer = fig.add_gridspec(
        nrows=1 + nrows_bottom,
        ncols=ncols,
        height_ratios=[1.3] + [1] * nrows_bottom,
        top=1 - 0.6 / height,
        bottom=0.4 / height,
        hspace=0.3,
        wspace=0.2,
    )
    summary = outer[0, :].subgridspec(
        2, 2, height_ratios=[3, 1], width_ratios=[4, 1], hspace=0.05, wspace=0.02
    )
    ax_sum = fig.add_subplot(summary[0, 0])
    ax_sum_diff = fig.add_subplot(summary[1, 0], sharex=ax_sum)
    ax_legend = fig.add_subplot(summary[:, 1])
    ax_legend.axis("off")

    o_data = case_data[0]["o_data"]
    base_style = {"color": "k", "linestyle": "dashed", "alpha": 0.55}
    plot_func(o_data[xkey], o_data["da"], ax=ax_sum, label=titles[0][1], **base_style)
    for r, data in enumerate(case_data):
        xs = data["m_data"][xkey]
        test, diff = data["m_data"]["da"], data["diff_data"]["da"]
        plot_func(xs, test, ax=ax_sum, color=colors[r], zorder=100, label=titles[r][0])
        plot_func(xs, diff, ax=ax_sum_diff, color=colors[r])

        # This case's panels, with its name and years above them:
        inner = outer[r // ncols + 1, r % ncols].subgridspec(
            nrows=2, ncols=1, height_ratios=[3, 1], hspace=0.05
        )
        ax_main = fig.add_subplot(inner[0])
        ax_diff = fig.add_subplot(inner[1], sharex=ax_main)
        plot_func(xs, test, ax=ax_main, color=colors[r], zorder=100)
        plot_func(o_data[xkey], o_data["da"], ax=ax_main, **base_style)
        plot_func(xs, diff, ax=ax_diff, color="k")
        ax_main.set_title(titles[r][0], loc="left", fontsize=10)
        _strip_label(ax_diff, r"$\mathbf{Test} - \mathbf{Baseline}$")
        ax_main.margins(y=0.15)
        for a in (ax_main, ax_diff):
            a.label_outer()
        # End for
    # End for
    _strip_label(
        ax_sum_diff,
        r"$\mathbf{Test} - \mathbf{Baseline}$ of each case (the colors above)",
    )
    ax_sum.label_outer()
    handles, labels = ax_sum.get_legend_handles_labels()
    labels = [_wrap_title_name(label) for label in labels]
    ax_legend.legend(handles, labels, loc="upper left", frameon=False, fontsize=9)
    return fig


def multi_mean_plots(
    wks,
    var,
    ptype,
    case_names,
    nicknames,
    case_climo_yrs,
    baseline_climo_yrs,
    multi_dict_var,
    web_category,
    adfobj,
    seasons=None,
    **kwargs,
):
    """Plot the zonal (or meridional) means of every test case against the
    baseline in one figure.

    For a variable without vertical levels, the figure has a summary panel
    with every case and the baseline (and their differences below it),
    then one panel per case.  For a variable with vertical levels, it has
    one row of latitude-pressure (or longitude-pressure) panels (test,
    baseline, difference) per case, laid out as the multi-case lat/lon maps
    are, on a linear and a log pressure axis.  The plotted data are those
    kept by :func:`plot_zonal_mean_and_save` (or
    :func:`plot_meridional_mean_and_save`) for each case.

    Parameters
    ----------
    wks : pathlib.Path
        Directory to save the plots in (the main website's assets).
    var : str
        Variable name.
    ptype : str
        Plot type, ``"Zonal"`` or ``"Meridional"``.
    case_names : list of str
        Test case names.
    nicknames : list
        The test case nicknames (a list) and the baseline nickname.
    case_climo_yrs : list
        The test cases' start years (a list) and end years (a list).
    baseline_climo_yrs : list
        The baseline start and end years.
    multi_dict_var : dict
        Kept plot data, as ``[case][season][ptype][key]``, where key is
        "m_data", "o_data" or "diff_data".
    web_category : str or None
        Website category of the variable.
    adfobj : AdfDiag
        The diagnostics object.
    seasons : list of str, optional
        Seasons to plot.  If not given, the seasons any case kept data for;
        give them so that plots made by an earlier run are added to the
        website when no case kept any data.
    **kwargs
        Variable defaults, passed on to
        :func:`plotting_utils.prep_contour_plot`.

    Returns
    -------
    None
        Saves the plots and adds them to the website.
    """
    # Only the variable defaults are wanted for the contour settings, read
    # as the single-case plots read them (from their "zonal_mean" or
    # "meridional_mean" section, if the variable has one):
    settings = MULTI_MEAN_SETTINGS[ptype]
    kwargs.pop("levs", None)
    kwargs["plot_type"] = settings["plot_type"]

    nsim = len(case_names)
    # Panel headers as on the single-case plots (no years for observations):
    base_years = None if getattr(adfobj, "compare_obs", False) else baseline_climo_yrs

    plot_seasons = _multi_plot_seasons(multi_dict_var, case_names, seasons)

    for season in plot_seasons:
        case_data = _multi_case_data(multi_dict_var, case_names, season, ptype)
        has_lev = case_data is not None and "lev" in case_data[0]["m_data"]["da"].dims

        # A variable with vertical levels also gets a log-pressure plot,
        # named like the single-case one ("<var>_logp").  Its earlier plot
        # is also added to the website when no case kept data this time:
        logp_name = f"{var}_logp"
        names = [var]
        if (
            has_lev
            or (Path(wks) / multi_plot_file_name(logp_name, season, ptype)).is_file()
        ):
            names.append(logp_name)
        # End if
        plot_files = {}
        for name in names:
            plot_file = _multi_plot_needed(
                adfobj, wks, name, ptype, season, case_names, web_category
            )
            if plot_file is not None:
                plot_files[name] = plot_file
            # End if
        # End for
        if has_lev and case_data is not None:
            # The postage-stamp plots, on a linear and a log pressure axis:
            for name in (var, logp_name):
                multi_stamp_plots(
                    adfobj,
                    wks,
                    name,
                    ptype,
                    season,
                    case_data,
                    (nicknames, case_climo_yrs, base_years),
                    log_p=name == logp_name,
                    **kwargs,
                )
            # End for
        # End if
        if not plot_files:
            continue
        # End if
        if case_data is None:
            print(
                f"\t    Skipping multi-case {ptype} plot for {var}, {season}:"
                " not every case kept data for it (a case that could not be plotted"
                " keeps none)."
            )
            continue
        # End if

        if has_lev:
            # One row of pressure panels (test, baseline, difference) for
            # each case, on a linear and a log pressure axis:
            for name, plot_file in plot_files.items():
                log_p = name == logp_name
                fig = _multi_mean_lev_figure(
                    case_data,
                    [
                        _multi_row_titles(nicknames, case_climo_yrs, base_years, r)
                        for r in range(nsim)
                    ],
                    f"All Case Comparison for {var}: {season}"
                    + (" (log pressure)" if log_p else ""),
                    ptype=ptype,
                    log_p=log_p,
                    **kwargs,
                )
                fig.savefig(plot_file, bbox_inches="tight", dpi=300)
                plt.close(fig)
                _add_multi_plot_to_website(
                    adfobj, plot_file, name, case_names[0], ptype, season, web_category
                )
            # End for
        elif var in plot_files:
            plot_file = plot_files[var]
            fig = _multi_mean_line_figure(
                case_data,
                [
                    _multi_row_titles(nicknames, case_climo_yrs, base_years, r)
                    for r in range(nsim)
                ],
                f"All Case Comparison for {var}: {season}",
                ptype=ptype,
            )
            fig.savefig(plot_file, bbox_inches="tight", dpi=300)
            plt.close(fig)

            _add_multi_plot_to_website(
                adfobj, plot_file, var, case_names[0], ptype, season, web_category
            )
        # End if
    # End for (seasons)
