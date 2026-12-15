import xarray as xr
import numpy as np
from pathlib import Path
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
import matplotlib as mpl

import adf_utils as utils
import warnings # use to warn user about missing files
warnings.formatwarning = utils.my_formatwarning

def qbo(adfobj):
    """
    This subroutine plots...

    (1)  the times series of the 5S to 5N zonal mean U (QBOts.png)
     - this uses the same record length for each dataset and compares
       with ERA5.

    (2) the Dunkerton and Delisi QBO amplitude (QBOamp.png)
     - this uses the full record length for each dataset and compares
       with ERA5.

    Isla Simpson (islas@ucar.edu) 22nd March 2022

    """
    #Notify user that script has started:
    msg = "\n  Generating qbo plots..."
    print(f"{msg}\n  {'-' * (len(msg)-3)}")

    #Cases run on pre-made climatologies alone have no time series to read;
    #they are left off the plots, which are skipped only if no case has any:
    if not adfobj.data.timeseries_available("qbo", any_case=True):
        return
    #End if

    #Extract relevant info from the ADF:
    case_names = adfobj.get_cam_info('cam_case_name', required=True)
    case_loc = adfobj.get_cam_info('cam_ts_loc') or [None] * len(case_names)
    base_name = adfobj.get_baseline_info('cam_case_name')
    base_loc = adfobj.get_baseline_info('cam_ts_loc')
    obsdir = adfobj.get_basic_info('obs_data_loc', required=True)
    plot_locations = adfobj.plot_location
    plot_type = adfobj.get_basic_info('plot_type')

    #Grab all case nickname(s)
    test_nicknames = adfobj.case_nicknames["test_nicknames"]
    base_nickname = adfobj.case_nicknames["base_nickname"]
    case_nicknames = test_nicknames + [base_nickname]

    #With more than one test case, the plot of all cases goes on the main
    #(multi-case) website, and each case also gets its own plots:
    multi_case = len(case_names) > 1
    #End if (check for multiple cases)

    # check if existing plots need to be redone
    redo_plot = adfobj.get_basic_info('redo_plot')
    print(f"\t NOTE: redo_plot is set to {redo_plot}")

    if not plot_type:
        plot_type = 'png'
    #End if

    #Check if zonal wind ("U") variable is present.  If not then skip
    #this script:
    if not ('U' in adfobj.diag_var_list):
        msg = "No zonal wind ('U') variable present"
        msg += " in 'diag_var_list', so QBO plots will"
        msg += " be skipped."
        print(msg)
        return
    #End if

    #Set path for QBO figures.  With one test case, the plots of all cases go
    #in its plot directory; with more, they go on the main website and each
    #test case also gets its own plots:
    if multi_case:
        main_site_assets_path = adfobj.main_site_paths["main_site_assets_path"]
        plot_loc_ts  = main_site_assets_path / f'QBO_TimeSeries_Special_Mean_multi_plot.{plot_type}'
        plot_loc_amp = main_site_assets_path / f'QBO_Amplitude_Special_Mean_multi_plot.{plot_type}'
    else:
        plot_loc_ts  = Path(plot_locations[0]) / f'QBO_TimeSeries_Special_Mean.{plot_type}'
        plot_loc_amp = Path(plot_locations[0]) / f'QBO_Amplitude_Special_Mean.{plot_type}'
    #End if

    #Each test case's own plots (multi-case only):
    case_plots = []
    if multi_case:
        for icase, case_name in enumerate(case_names):
            case_plots.append((case_name,
                               Path(plot_locations[icase]) / f'QBO_TimeSeries_Special_Mean.{plot_type}',
                               Path(plot_locations[icase]) / f'QBO_Amplitude_Special_Mean.{plot_type}'))
        #End for
    #End if
    all_plots = [plot_loc_ts, plot_loc_amp] + [p for _, ts, amp in case_plots for p in (ts, amp)]

    # Check redo_plot. If set to True: remove old plots, if they already exist:
    if (not redo_plot) and all(p.is_file() for p in all_plots):
        #Add already-existing plots to website (if enabled):
        adfobj.debug_log(f"QBO plots {[str(p) for p in all_plots]} exist and clobber is false.")
        _add_qbo_plot(adfobj, plot_loc_ts, None, "TimeSeries", multi_case)
        _add_qbo_plot(adfobj, plot_loc_amp, None, "Amplitude", multi_case)
        for case_name, ts_plot, amp_plot in case_plots:
            _add_qbo_plot(adfobj, ts_plot, case_name, "TimeSeries")
            _add_qbo_plot(adfobj, amp_plot, case_name, "Amplitude")
        #End for

        #Continue to next iteration:
        return
    elif (redo_plot):
        for plot_file in all_plots:
            if plot_file.is_file():
                plot_file.unlink()
    #End if

    #Check if model vs model run, and if so, append baseline to case lists:
    if not adfobj.compare_obs:
        case_loc.append(base_loc)
        case_names.append(base_name)
    #End if

    #----Read in the OBS (ERA5, 5S-5N average already
    obs = xr.open_dataset(obsdir+"/U_ERA5_5S_5N_1979_2019.nc").U_5S_5N

    #----Read in the case data and baseline, keeping each case that has a
    #----usable zonal wind; the others are left off the plots:
    case_nicknames = case_nicknames[:len(case_names)]
    casedat_5S_5N = []
    plot_names = []
    plot_nicknames = []
    plot_is_base = []   #whether each kept entry is the baseline
    plot_case_idx = []  #index of each kept entry in the test case lists
    for i in range(0, len(case_loc), 1):
        if not case_loc[i]:
            warnings.warn(f"\t    WARNING: Case {case_names[i]} has no time series location, skipping...")
            continue
        #End if
        #The baseline, when there is one, was appended last.  The data layer
        #reads the "gridded" copy of native-grid time series where the ADF
        #made one, and picks the files for the case's time series years:
        if (not adfobj.compare_obs) and (i == len(case_names) - 1):
            dat = adfobj.data.load_reference_timeseries_dataset('U')
        else:
            dat = adfobj.data.load_timeseries_dataset(case_names[i], 'U')
        #End if
        if (dat is None) or ('U' not in dat.variables):
            warnings.warn(f"\t    WARNING: Case {case_names[i]} contains no 'U' field, skipping...")
            continue
        #End if

        #----Calculate the 5S-5N average: from the zonal mean on a lat/lon grid, or
        #----directly from the cells in that band on a native (ncol) grid
        if 'ncol' in dat.U.dims:
            casedat_5S_5N.append(nativeweightlat(dat, -5, 5))
        elif not utils.validate_dims(dat.U, ['lon'])['has_lon']:
            print(f"\t    WARNING: Variable U is missing a lon dimension for '{case_names[i]}', skipping...")
            continue
        else:
            casedat_5S_5N.append(cosweightlat(dat.U.mean("lon"), -5, 5))
        #End if
        plot_names.append(case_names[i])
        plot_nicknames.append(case_nicknames[i])
        plot_is_base.append((not adfobj.compare_obs) and (i == len(case_names) - 1))
        plot_case_idx.append(i)
    #End for
    if len(casedat_5S_5N) == 0:
        print(f"\t  WARNING: No available cases found, exiting script.")
        exitmsg = "\tNo QBO plots will be made."
        print(exitmsg)
        return
    #End if
    case_names = plot_names
    case_nicknames = plot_nicknames
    ncases = len(casedat_5S_5N)

    #----Find the minimum number of years across dataset for plotting the timeseries.
    nyobs = np.floor(obs.time.size/12.)
    nycase = [ np.floor(casedat_5S_5N[i].time.size/12.) for i in range(0,ncases,1) ]
    nycase.append(nyobs)
    minny = int(np.min(nycase))

    #----QBO timeseries plots
    #The baseline's data, if it is plotted (it is the last entry):
    base_idx = plot_is_base.index(True) if any(plot_is_base) else None

    #ERA5, then every case (the baseline last):
    _plot_qbo_timeseries(plot_loc_ts, minny,
                         [(obs, 'ERA5')] + [(casedat_5S_5N[icase], case_nicknames[icase])
                                            for icase in range(0,ncases,1)])

    #Add plot to website (if enabled):
    _add_qbo_plot(adfobj, plot_loc_ts, None, "TimeSeries", multi_case)

    #Each test case on its own (with the baseline, if any), for its own website:
    if multi_case:
        for icase in range(0,ncases,1):
            if plot_is_base[icase]:
                continue
            #End if
            ts_plot = case_plots[plot_case_idx[icase]][1]
            panels = [(obs, 'ERA5'), (casedat_5S_5N[icase], case_nicknames[icase])]
            if base_idx is not None:
                panels.append((casedat_5S_5N[base_idx], case_nicknames[base_idx]))
            #End if
            _plot_qbo_timeseries(ts_plot, minny, panels)
            _add_qbo_plot(adfobj, ts_plot, case_names[icase], "TimeSeries")
        #End for
    #End if (multi-case)
    #-----------------

    #---Dunkerton and Delisi QBO amplitude
    obsamp = calcddamp(obs)
    modamp = [ calcddamp(casedat_5S_5N[i]) for i in range(0,ncases,1) ]

    #All cases, with the baseline (if any) dashed:
    fig = _qbo_amp_figure()
    ax = fig.axes[0]
    ax.plot(obsamp, -np.log10(obsamp.pre), color='black', linewidth=2, label='ERA5')
    for icase in range(0,ncases,1):
        ax.plot(modamp[icase], -np.log10(modamp[icase].lev), linewidth=2,
                linestyle="--" if plot_is_base[icase] else "-", label=case_nicknames[icase])
    #End for
    ax.legend(loc='upper left')
    fig.savefig(plot_loc_amp, bbox_inches='tight', facecolor='white')
    plt.close(fig)

    #Add plot to website (if enabled):
    _add_qbo_plot(adfobj, plot_loc_amp, None, "Amplitude", multi_case)

    #Each test case on its own (with the baseline, if any):
    if multi_case:
        for icase in range(0,ncases,1):
            if plot_is_base[icase]:
                continue
            #End if
            amp_plot = case_plots[plot_case_idx[icase]][2]

            fig = _qbo_amp_figure()
            ax = fig.axes[0]
            ax.plot(modamp[icase], -np.log10(modamp[icase].lev), linewidth=2, label=case_nicknames[icase])
            if base_idx is not None:
                ax.plot(modamp[base_idx], -np.log10(modamp[base_idx].lev), linewidth=2,
                        linestyle="--", label=case_nicknames[base_idx], zorder=100)
            #End if
            ax.plot(obsamp, -np.log10(obsamp.pre), color='black', linewidth=2, label='ERA5')
            ax.legend(loc='upper left')
            fig.savefig(amp_plot, bbox_inches='tight', facecolor='white')
            plt.close(fig)
            _add_qbo_plot(adfobj, amp_plot, case_names[icase], "Amplitude")
        #End for
    #End if (multi-case)
    #-------------------

    #Notify user that script has ended:
    print("  ...QBO plots have been generated successfully.")

    #End QBO plotting script:
    return

#-------------------For Plotting------------------------

def _add_qbo_plot(adfobj, plot_file, case_name, season, all_cases=False):
    """Add a QBO plot to the website.

    Parameters
    ----------
    adfobj : AdfDiag
        The diagnostics object.
    plot_file : pathlib.Path
        The plot.
    case_name : str or None
        The test case the plot belongs to, or ``None`` for the plot of all cases.
    season : str
        "TimeSeries" or "Amplitude".
    all_cases : bool, optional
        Whether this is the plot of all cases in a multi-case run, which goes
        on the main (multi-case) website.
    """
    if all_cases:
        adfobj.add_website_data(plot_file, "QBO", None, multi_plot_ext="qbo", category=None,
                                season=season, multi_case=True, plot_type="Special",
                                non_season=True, script=__file__)
    else:
        adfobj.add_website_data(plot_file, "QBO", case_name, category=None, season=season,
                                multi_case=True, plot_type="Special", non_season=True,
                                script=__file__)
    #End if


def _qbo_amp_figure():
    """Make the (empty) figure for a Dunkerton and Delisi QBO amplitude plot."""
    fig = plt.figure(figsize=(16,16))
    ax = fig.add_axes([0.05,0.6,0.4,0.4])
    ax.set_ylim(-np.log10(150),-np.log10(1))
    ax.set_yticks([-np.log10(100),-np.log10(30),-np.log10(10),-np.log10(3),-np.log10(1)])
    ax.set_yticklabels(['100','30','10','3','1'], fontsize=12)
    ax.set_ylabel('Pressure (hPa)', fontsize=12)
    ax.set_xlabel('Dunkerton and Delisi QBO amplitude (ms$^{-1}$)', fontsize=12)
    ax.set_title('Dunkerton and Delisi QBO amplitude', fontsize=14)
    return fig

#-----------------For Calculating-----------------------------

def cosweightlat(darray, lat1, lat2):
    """Calculate the weighted average for an [:,lat] array over the region
    lat1 to lat2
    """

    # flip latitudes if they are decreasing
    if (darray.lat[0] > darray.lat[darray.lat.size -1]):
        print("QBO: flipping latitudes")
        darray = darray.sortby('lat')

    region = darray.sel(lat=slice(lat1, lat2))
    weights=np.cos(np.deg2rad(region.lat))
    regionw = region.weighted(weights)
    regionm = regionw.mean("lat")

    return regionm

def nativeweightlat(dset, lat1, lat2):
    """Average U over the cells of a native (ncol) grid between lat1 and lat2.

    Weighted by the cells' areas, which the ADF adds to native-grid time series
    as 'area'; equally when there are none, which on a near-uniform SE grid is
    close (and closer than cos(latitude), which is only right for lat/lon).
    """
    lat = dset['lat']
    if 'time' in lat.dims:
        lat = lat.isel(time=0)
    inband = ((lat >= lat1) & (lat <= lat2)).values
    # Picking scattered columns out of the file directly is very slow, so read
    # whole, contiguous blocks of time and select the band from those:
    region = dset['U'].chunk({'time': 12}).isel(ncol=inband)
    if 'area' in dset:
        weights = dset['area']
        if 'time' in weights.dims:
            weights = weights.isel(time=0)
        weights = weights.isel(ncol=inband)
    else:
        weights = xr.ones_like(lat.isel(ncol=inband))
    # Computed once, here: the result is small (time, lev), and the plots
    # read it several times.
    return region.weighted(weights).mean('ncol').load()

def calcddamp(data):
    """Calculate the Dunkerton and Delisi QBO amplitude"""
    datseas = data.groupby('time.month').mean('time')
    datdeseas = data.groupby('time.month')-datseas
    ddamp = np.sqrt(2)*datdeseas.std(dim='time')
    return ddamp


#---------------------------------For Plotting------------------------------------------
def _qbo_grid(npanels, max_cols=3):
    """Rows and columns for ``npanels`` QBO time series panels.

    At most ``max_cols`` panels go in a row, and the rows are filled as
    evenly as possible (4 panels make 2 rows of 2, not a row of 3 and a
    row of 1).
    """
    nrows = int(np.ceil(npanels / max_cols))
    ncols = int(np.ceil(npanels / nrows))
    return nrows, ncols

def _plot_qbo_timeseries(plot_file, ny, panels):
    """Make one QBO time series plot, with one panel per (data, title).

    The grid, the figure size and the colorbar length all follow the
    number of panels, so any number of cases fits with no empty space.
    """
    nrows, ncols = _qbo_grid(len(panels))

    #Each panel is about 4.3 x 2.4 inches, as in the original 3x4 layout,
    #with a thin row at the bottom for the colorbar:
    #and 0.8 inches at the top for the title:
    panel_w, panel_h, cbar_h, title_h = 4.3, 2.4, 0.9, 0.8
    fig_h = nrows * panel_h * 1.4 + cbar_h + title_h
    fig = plt.figure(figsize=(ncols * panel_w * 1.2, fig_h))
    gs = fig.add_gridspec(nrows + 1, ncols,
                          height_ratios=[panel_h] * nrows + [cbar_h * 0.4],
                          hspace=0.4, wspace=0.25, top=1 - title_h / fig_h)
    fig.suptitle('QBO Time Series', fontsize=14, y=1 - 0.1 / fig_h, va='top')

    for i, (dat, title) in enumerate(panels):
        plotqbotimeseries(fig, dat, ny, gs[i // ncols, i % ncols], title)
    #End for

    #The colorbar spans the middle 80% of the columns' width:
    pos = gs[nrows, :].get_position(fig)
    width = pos.x1 - pos.x0
    y_mid = (pos.y0 + pos.y1) / 2
    bar_h = 0.25 / fig.get_figheight()  #a quarter-inch tall bar
    plotcolorbar(fig, pos.x0 + 0.1 * width, pos.x1 - 0.1 * width,
                 y_mid - bar_h / 2, y_mid + bar_h / 2)

    #Save figure to file:
    fig.savefig(plot_file, bbox_inches='tight', facecolor='white')
    plt.close(fig)

def plotqbotimeseries(fig, dat, ny, subplot_spec, title):
    """ Function for plotting each QBO time series panel

    Input:

    fig = the figure
    dat = the data to plot of the form (time, lev)
    ny = the number of years to plot
    subplot_spec = where in the figure's grid the panel goes
    title = the panel title

    """

    ax = fig.add_subplot(subplot_spec)
    datplot = dat.isel(time=slice(0,ny*12)).transpose()
    ci = 1 ; cmax=45
    nlevs = (cmax - (-1*cmax))/ci + 1
    clevs = np.arange(-1*cmax, cmax+ci, ci)
    mymap = blue2red_cmap(nlevs)

    if "lev" in datplot.dims:
        ax.contourf(datplot.time.dt.year + (datplot.time.dt.month/12.), -1.*np.log10(datplot.lev), datplot,
                levels = clevs, cmap=mymap, extent='both')
    elif "pre" in datplot.dims:
        ax.contourf(datplot.time.dt.year + (datplot.time.dt.month/12.), -1.*np.log10(datplot.pre), datplot,
                levels = clevs, cmap=mymap, extent='both')
    else:
        raise ValueError("Cannot find either 'lev' or 'pre' in datasets for QBO diagnostics")

    ax.set_ylim(-np.log10(1000.), -np.log10(1))
    ax.set_yticks([-np.log10(1000),-np.log10(300),-np.log10(100),-np.log10(30),-np.log10(10),
                   -np.log10(3),-np.log10(1)])
    ax.set_yticklabels(['1000','300','100','30','10','3','1'])
    ax.tick_params(labelsize=12)
    ax.set_ylabel('Pressure (hPa)', fontsize=12)
    ax.set_title(title, fontsize=14)

    return ax

def plotcolorbar(fig, x1, x2, y1, y2):
    """ Plotting the color bar at location [x1, y1, x2-x2, y2-y1 ] """
    ci = 1 ; cmax=45
    nlevs = (cmax - (-1*cmax))/ci + 1
    clevs = np.arange(-1.*cmax, cmax+ci, ci)
    mymap = blue2red_cmap(nlevs)

    ax = fig.add_axes([x1, y1, x2-x1, y2-y1])
    norm = mpl.colors.Normalize(vmin=-1.*cmax, vmax=cmax)

    clb = mpl.colorbar.ColorbarBase(ax, cmap=mymap,
           orientation='horizontal', norm=norm, values=clevs)

    clb.ax.tick_params(labelsize=12)
    clb.set_label('U (ms$^{-1}$)', fontsize=14)

    return ax

def blue2red_cmap(n, nowhite = False):
    """ combine two existing color maps to create a diverging color map with white in the middle
    n = the number of contour intervals
    """

    if (int(n/2) == n/2):
        # even number of contours
        nwhite=1
        nneg=n/2
        npos=n/2
    else:
        nwhite=2
        nneg = (n-1)/2
        npos = (n-1)/2

    if (nowhite):
        nwhite=0

    colors1 = plt.cm.Blues_r(np.linspace(0,1, int(nneg)))
    colors2 = plt.cm.YlOrRd(np.linspace(0,1, int(npos)))
    colorsw = np.ones((nwhite,4))

    colors = np.vstack((colors1, colorsw, colors2))
    mymap = mcolors.LinearSegmentedColormap.from_list('my_colormap', colors)

    return mymap
