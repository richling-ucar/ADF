# Import necessary packages for the new script
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
import matplotlib as mpl
import xarray as xr
import pandas as pd
from pathlib import Path
import adf_utils as utils


def tape_recorder(adfobj):
    """
    Calculate the weighted latitude average for the simulations and 
    plot the values of Q against two sets of obseravations, MLS and ERA5, for the tropics
    between 10S and 10N.

    MLS h2o data is for 09/2004-11/2021
    ERA5 Q data is for 01/1980-12/2020

    Optional built-in colormaps:
      - blue2red
      - precip
      - precip_nowhite -> default cmap
      - red2blue

    NOTE: If the baseline case is observations, it will be ignored
        since a defualt set of obs are already being compared against in the tape recorder.

    With more than one test case, the plot of all cases goes on the main
    (multi-case) website, and each test case also gets a plot of its own
    (with the baseline, if there is one) on its website.
    """
    #Notify user that script has started:
    msg = "\n  Generating tape recorder plots..."
    print(f"{msg}\n  {'-' * (len(msg)-3)}")

    #Special ADF variable which contains the output paths for plots:
    plot_location = adfobj.plot_location
    plot_loc = Path(plot_location[0])


    #Grab test case name(s)
    case_names = adfobj.get_cam_info('cam_case_name', required=True)
    multi_case = len(case_names) > 1

    #Cases run on pre-made climatologies alone have no time series to read;
    #they get no panel, and the plot is skipped only if no case has any:
    if not adfobj.data.timeseries_available("tape_recorder", any_case=True):
        return
    #End if

    #Grab test case time series locs(s)
    case_ts_locs = adfobj.get_cam_info("cam_ts_loc") or [None] * len(case_names)

    #Grab history strings:
    cam_hist_strs = adfobj.hist_string["test_hist_str"]

    # Filter the list to include only strings that are exactly in the possible h0 strings
    # - Search for either h0 or h0a
    substrings = {"cam.h0","cam.h0a"}
    # Exactly one entry per case, so that this list stays aligned with the
    # cases it is indexed by below.  A case with no h0 stream contributes an
    # empty string, which makes the search match whichever stream the files
    # are in rather than dropping the case and shifting the rest.
    case_hist_strs = [
        utils.pick_hist_str(cam_case_str, substrings) for cam_case_str in cam_hist_strs
    ]

    #Grab test case climo years
    start_years = adfobj.climo_yrs["syears"]
    end_years = adfobj.climo_yrs["eyears"]

    #Grab test case nickname(s)
    test_nicknames = adfobj.case_nicknames['test_nicknames']

    # CAUTION:
    # "data" here refers to either obs or a baseline simulation,
    # Until those are both treated the same (via intake-esm or similar)
    # we will do a simple check and switch options as needed:
    if not adfobj.get_basic_info("compare_obs"):

        #Append all baseline objects to test case lists
        data_name = adfobj.get_baseline_info("cam_case_name", required=True)
        case_names = case_names + [data_name]
        
        data_ts_loc = adfobj.get_baseline_info("cam_ts_loc")
        case_ts_locs = case_ts_locs+[data_ts_loc]

        base_nickname = adfobj.case_nicknames['base_nickname']
        test_nicknames = test_nicknames+[base_nickname]

        data_start_year = adfobj.climo_yrs["syear_baseline"]
        data_end_year = adfobj.climo_yrs["eyear_baseline"]
        start_years = start_years+[data_start_year]
        end_years = end_years+[data_end_year]

        #Grab history string:
        # The baseline stream is a string when one is configured, a list when
        # several are, and empty when the baseline runs on pre-made time series
        # with no stream given.  It contributes one entry in every case.
        hist_strs = case_hist_strs + [
            utils.pick_hist_str(adfobj.hist_string["base_hist_str"], substrings)
        ]
    else:
        hist_strs = case_hist_strs
    #End if

    if not case_ts_locs:
        exitmsg = "WARNING: No time series files in any case directory."
        exitmsg += " No tape recorder plots will be made."
        print(exitmsg)
        logmsg = "create tape recorder:"
        logmsg += f"\n Tape recorder plots require monthly mean h0 time series files."
        logmsg += f"\n None were found for any case. Please check the time series paths."
        adfobj.debug_log(logmsg)
        #End tape recorder plotting script:
        return

    # Default colormap
    cmap='precip_nowhite'

    #Set plot file type:
    # -- this should be set in basic_info_dict, but is not required
    # -- So check for it, and default to png
    basic_info_dict = adfobj.read_config_var("diag_basic_info")
    plot_type = basic_info_dict.get('plot_type', 'png')
    #print(f"\t NOTE: Plot type is set to {plot_type}")

    # check if existing plots need to be redone
    redo_plot = adfobj.get_basic_info('redo_plot')
    #print(f"\t NOTE: redo_plot is set to {redo_plot}")

    #Set location for observations
    obs_loc = Path(adfobj.get_basic_info("obs_data_loc"))
    #-----------------------------------------

    #Set var to Q for now
    #TODO: add option to look for H2O if Q is not available, and vice-versa
    var = "Q"

    #This may have to change if other variables are desired in this plot type?
    plot_file_name = f"{var}_TapeRecorder_ANN_Special_Mean.{plot_type}"
    if multi_case:
        main_site_assets_path = adfobj.main_site_paths["main_site_assets_path"]
        plot_name = main_site_assets_path / plot_file_name.replace("_Mean.", "_Mean_multi_plot.")
    else:
        plot_name = plot_loc / plot_file_name
    #End if

    #Each test case's own plot (multi-case only):
    case_plots = []
    if multi_case:
        case_plots = [Path(plot_location[i]) / plot_file_name
                      for i in range(len(adfobj.get_cam_info('cam_case_name')))]
    #End if
    all_plots = [plot_name] + case_plots

    print(f"\t - Plotting annual tape recorder for {var}")

    # Check redo_plot. If set to True: remove old plots, if they already exist:
    if (not redo_plot) and all(p.is_file() for p in all_plots):
        #Add already-existing plots to website (if enabled):
        adfobj.debug_log(f"Tape recorder plots {[str(p) for p in all_plots]} exist and clobber is false.")
        _add_tape_recorder_plot(adfobj, plot_name, var, None, multi_case)
        for idx, case_plot in enumerate(case_plots):
            _add_tape_recorder_plot(adfobj, case_plot, var, case_names[idx])
        #End for
        return

    elif redo_plot:
        for plot_file in all_plots:
            if plot_file.is_file():
                plot_file.unlink()
    #End if
    
    # Plotting
    #---------
    # MLS data
    mls = xr.open_dataset(obs_loc / "mls_h2o_latNpressNtime_3d_monthly_v5.nc")
    mls = mls.rename(x='lat', y='lev', t='time')
    # Monthly from September 2004, as many steps as the file holds.  'MS'
    # (month start) is used rather than the month-end alias, which pandas
    # renamed from 'M' to 'ME' in 2.2 and removed in 3.0; only the month of
    # each step matters, since the data are grouped by month below.
    time = pd.date_range("2004-09-01", periods=mls.sizes["time"], freq="MS")
    mls['time'] = time
    mls = cosweightlat(mls.H2O,-10,10)
    mls = mls.groupby('time.month').mean('time')
    # Convert mixing ratio values from ppmv to kg/kg
    mls = mls*18.015280/(1e6*28.964)

    # ERA5 data
    era5 = xr.open_dataset(obs_loc / "ERA5_Q_10Sto10N_1980to2020.nc")
    era5 = era5.groupby('time.month').mean('time')
    era5_data = era5.Q

    #Read each case's data, keeping (nickname, monthly tropical mean,
    #climo years, case index, whether it is the baseline):
    panels = []
    for idx,key in enumerate(test_nicknames):
        case_name = case_names[idx]

        # Search for files
        if not case_ts_locs[idx]:
            print(f"\t No time series location for {key}, it will be skipped.")
            continue
        ts_loc = Path(case_ts_locs[idx])
        hist_str = hist_strs[idx]
        #The "gridded" copy of native-grid time series, where the ADF made an
        #up-to-date one.  The baseline, when there is one, was appended last:
        is_baseline = (not adfobj.compare_obs) and (idx == len(case_names) - 1)
        ts_loc = adfobj.data.timeseries_dir(case_name, ts_loc, var, baseline=is_baseline)
        fils = sorted(ts_loc.glob(f'*{hist_str}.{var}.*.nc'))
        if not fils and hist_str:
            # A configured stream need not match the names of pre-made time
            # series files, so fall back to searching without it rather than
            # dropping the case out of the plot.  This is what
            # create_climo_files does for the same reason.
            fils = sorted(ts_loc.glob(f"*.{var}.*.nc"))
        # End if
        #A directory can hold more than one set of files for one variable, so
        #keep the set needed for this case's years:
        fils = utils.select_ts_files(fils, start_years[idx], end_years[idx])
        dat = adfobj.data.load_timeseries_files(fils)

        if not dat:
            dmsg = f"\t No data for `{var}` found in {ts_loc}, {key} will be skipped."
            print(dmsg)
            adfobj.debug_log(dmsg)
            continue

        #Grab time slice based on requested years (if applicable)
        dat = dat.sel(time=slice(str(start_years[idx]).zfill(4),str(end_years[idx]).zfill(4)))

        #Tropical average: from the zonal mean on a lat/lon grid, or directly
        #from the cells in that band on a native (ncol) grid:
        if 'ncol' in dat[var].dims:
            dat_tropics = nativeweightlat(dat, var, -10, 10)
        else:
            has_dims = utils.validate_dims(dat[var], ['lon'])
            if not has_dims['has_lon']:
                print(f"\t    WARNING: Variable {var} is missing a lat dimension for '{key}', cannot continue to plot.")
                continue
            #End if
            dat_tropics = cosweightlat(dat[var].mean('lon'), -10, 10)
        #End if
        dat_mon = dat_tropics.groupby('time.month').mean('time').load()
        panels.append((key, dat_mon, f"{start_years[idx]}-{end_years[idx]}", idx, is_baseline))
    #End for
    runname_LT = [panel[0] for panel in panels]

    #Check to see if any cases were successful
    if not runname_LT:
        msg = f"\t  WARNING: No cases seem to be available, please check time series files for {var}."
        msg += "\n\tNo tape recorder plots will be made."
        adfobj.debug_log(msg)
        #End tape recorder plotting script:
        return

    #All cases in one plot:
    _plot_tape_recorder(plot_name, var, mls, era5_data,
                        [panel[:3] for panel in panels], cmap)
    _add_tape_recorder_plot(adfobj, plot_name, var, None, multi_case)

    #Each test case on its own, with the baseline (if there is one):
    if multi_case:
        base_panels = [panel[:3] for panel in panels if panel[4]]
        for key, dat_mon, yrs, idx, is_baseline in panels:
            if is_baseline:
                continue
            #End if
            _plot_tape_recorder(case_plots[idx], var, mls, era5_data,
                                base_panels + [(key, dat_mon, yrs)], cmap)
            _add_tape_recorder_plot(adfobj, case_plots[idx], var, case_names[idx])
        #End for
    #End if

    #Notify user that script has ended:
    print("  ...Tape recorder plots have been generated successfully.")

    #End tape recorder plotting script:
    return


# Helper Functions
###################

def _add_tape_recorder_plot(adfobj, plot_file, var, case_name, all_cases=False):
    """Add a tape recorder plot to the website.

    Parameters
    ----------
    adfobj : AdfDiag
        The diagnostics object.
    plot_file : pathlib.Path
        The plot.
    var : str
        The plotted variable.
    case_name : str or None
        The test case the plot belongs to, or ``None`` for the plot of all cases.
    all_cases : bool, optional
        Whether this is the plot of all cases in a multi-case run, which goes
        on the main (multi-case) website.
    """
    if all_cases:
        adfobj.add_website_data(plot_file, f"{var}_TapeRecorder", None,
                                multi_plot_ext="tape_recorder", category=None, season="ANN",
                                multi_case=True, plot_type="Special", script=__file__)
    else:
        adfobj.add_website_data(plot_file, f"{var}_TapeRecorder", case_name, season="ANN",
                                multi_case=True, script=__file__)
    #End if


def _tape_recorder_grid(npanels, max_cols=5):
    """Rows and columns for ``npanels`` tape recorder panels.

    At most ``max_cols`` panels go in a row, and the rows are filled as
    evenly as possible, so that 6 panels make 2 rows of 3, not a row of 5
    and a row of 1.
    """
    nrows = int(np.ceil(npanels / max_cols))
    ncols = int(np.ceil(npanels / nrows))
    return nrows, ncols


def _plot_tape_recorder(plot_file, var, mls, era5_data, panels, cmap):
    """Make one tape recorder plot: MLS, ERA5, then one panel per case.

    The grid, the figure size and the colorbar length all follow the number
    of panels, so there is no empty space for any number of cases.

    Parameters
    ----------
    plot_file : pathlib.Path
        Where to save the plot.
    var : str
        The plotted variable.
    mls, era5_data : xarray.DataArray
        The MLS and ERA5 monthly means.
    panels : list of tuple
        (title, monthly mean, climo years string) of each case to plot.
    cmap : str
        Name of the colormap.
    """
    plot_step = 0.5e-7
    plot_min = 1.5e-6
    plot_max = 3.5e-6

    #(data, title, pressure coordinate, climo years) of every panel:
    all_panels = [(mls, "MLS", "lev", "2004-2021"),
                  (era5_data, "ERA5", "pre", "1980-2020")]
    all_panels += [(dat_mon, title, "lev", climo_yrs) for title, dat_mon, climo_yrs in panels]

    nrows, ncols = _tape_recorder_grid(len(all_panels))

    #Each panel is about 2.6 x 2.4 inches, as in the original 5x5 layout,
    #with room between rows for the titles and years, and a thin row at the
    #bottom for the colorbar:
    panel_w, panel_h, cbar_h = 2.6, 2.4, 0.9
    fig = plt.figure(figsize=(ncols * panel_w * 1.25, nrows * panel_h * 1.35 + cbar_h))
    gs = fig.add_gridspec(nrows + 1, ncols,
                          height_ratios=[panel_h] * nrows + [cbar_h * 0.4],
                          hspace=0.45, wspace=0.3)

    for i, (data, title, paxis, climo_yrs) in enumerate(all_panels):
        ax = fig.add_subplot(gs[i // ncols, i % ncols])
        plot_pre_mon(fig, data, plot_step, plot_min, plot_max, title,
                     oplot=True, ax=ax, cmap=cmap, paxis=paxis,
                     taxis='month', climo_yrs=climo_yrs)
    #End for

    #The colorbar spans the middle 80% of the columns' width:
    cbar_pos = gs[nrows, :].get_position(fig)
    width = cbar_pos.x1 - cbar_pos.x0
    x1_loc = cbar_pos.x0 + 0.1 * width
    x2_loc = cbar_pos.x1 - 0.1 * width
    y_mid = (cbar_pos.y0 + cbar_pos.y1) / 2
    bar_h = 0.25 / fig.get_figheight()  #a quarter-inch tall bar
    ax = plotcolorbar(fig, plot_step, plot_min, plot_max, f'{var} (kg/kg)',
                      x1_loc, x2_loc, y_mid - bar_h / 2, y_mid + bar_h / 2,
                      fsize=10, cmap=cmap)

    ax.tick_params('both', length=5, width=1.5, which='major')
    ax.tick_params('both', length=5, width=1.5, which='minor')

    #Save image
    fig.savefig(plot_file, bbox_inches='tight', facecolor='white')
    plt.close(fig)

###################

def blue2red_cmap(n, nowhite = False):
    """
    combine two existing color maps to create a diverging color map with white in the middle
    n = the number of contour intervals
    nowhite = choice of white separating the diverging colors or not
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

#########

def red2blue_cmap(n, nowhite = False):
    """ 
    combine two existing color maps to create a diverging color map with white in the middle
    n = the number of contour intervals
    nowhite = choice of white separating the diverging colors or not
    """

    if (int(n/2) == n/2):
        #even number of contours
        nwhite=1
        nneg = n/2
        npos = n/2
    else:
        nwhite=2
        nneg = (n-1)/2
        npos = (n-1)/2

    if (nowhite):
        nwhite=0

    colors1 = plt.cm.YlOrRd_r(np.linspace(0.1,1,int(npos)))
    colors2 = plt.cm.Blues(np.linspace(0.1,1,int(nneg)))
    colorsw = np.ones((nwhite,4))

    if (nowhite):
        colors = np.vstack( (colors1, colors2))
    else:
        colors = np.vstack((colors1, colorsw, colors2))
    mymap = mcolors.LinearSegmentedColormap.from_list('my_colormap', colors)
  
    return mymap

#########

def precip_cmap(n, nowhite=False):
    """
    combine two existing color maps to create a diverging color map with white in the middle.
    browns for negative, blues for positive
    n = the number of contour intervals
    nowhite = choice of white separating the diverging colors or not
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

    if nowhite:
        colors1 = plt.cm.YlOrBr_r(np.linspace(0,0.8, int(nneg)))
        colors2 = plt.cm.GnBu(np.linspace(0.2,1, int(npos)))
        colors = np.vstack((colors1, colors2))
    else:
        colors1 = plt.cm.YlOrBr_r(np.linspace(0,1, int(nneg)))
        colors2 = plt.cm.GnBu(np.linspace(0,1, int(npos)))
        colorsw = np.ones((nwhite,4))
        colors = np.vstack((colors1, colorsw, colors2))

    mymap = mcolors.LinearSegmentedColormap.from_list('my_colormap', colors)

    return mymap

#########

def plotcolorbar(fig, ci, cmin, cmax, titlestr, x1, x2, y1, y2, 
   cmap='blue2red', orient='horizontal', posneg='both', ticks=None, fsize=14, nowhite=False,
   contourlines=False, contourlinescale=1):
    """
    plot a color bar
       Input:
           fig = the figure identified
           ci = the contour interval for the color map
           cmin = the minimum extent of the contour range
           cmax = the maximum extent of the contour range
           titlestr = the label for the color bar
           x1 = the location of the left edge of the color bar
           x2 = the location of the right edge of the color bar
           y1 = the location of the bottom edge of the color bar
           y2 = the location of the top edge of the color bar
           cmap = the color map to be used (only set up for blue2red at the moment)
           orient = the orientation (horizontal or vertical)
           posneg = if "both", both positive and negative sides are plotted
                    if "pos", only the positive side is plotted
                    if "neg", only the negative side is plotted
           ticks = user specified ticklabels
           fsize = user specified font size
           contourlines = used to overplot contour lines
           contourlinescale = scale factor for contour lines to be overplotted
           nowhite = choice of white separating the diverging colors or not
    """

    # set up contour levels and color map
    nlevs = (cmax-cmin)/ci + 1
    clevs = ci * np.arange(cmin/ci, (cmax+ci)/ci, 1) 

    if (cmap == "blue2red"):
        mymap = blue2red_cmap(nlevs, nowhite)

    if (cmap == "precip"):
        mymap = precip_cmap(nlevs, nowhite)

    if (cmap == "precip_nowhite"):
        mymap = precip_cmap(nlevs, nowhite=True)

    if (cmap == 'red2blue'):
        mymap = red2blue_cmap(nlevs, nowhite)

    clevplot=clevs
    if (posneg == "pos"):
        clevplot = clevs[clevs >= 0]
    if (posneg == "neg"):
        clevplot = clevs[clevs <= 0]

    ax = fig.add_axes([x1, y1, x2-x1, y2-y1])
    norm = mcolors.Normalize(vmin=cmin, vmax=cmax)
    
    if (ticks):
        clb = mpl.colorbar.ColorbarBase(ax, cmap=mymap,
           orientation=orient, norm=norm, values=clevplot, ticks=ticks, extend='both')
    else:
        clb = mpl.colorbar.ColorbarBase(ax, cmap=mymap, 
           orientation=orient, norm=norm, values=clevplot, extend='both')

    clb.ax.tick_params(labelsize=fsize)
    clb.set_label(titlestr, fontsize=fsize+2)

    if (contourlines):
        clevlines = clevs*contourlinescale
        clevlines = clevlines[np.abs(clevlines) > ci/2.]
        if (orient=='horizontal'):
            ax.vlines(clevlines[clevlines > 0],-5,5, colors='black', linestyle='solid')
            ax.vlines(clevlines[clevlines < 0],-5,5, colors='black', linestyle='dashed')
        if (orient=='vertical'):
            ax.hlines(clevlines[clevlines > 0],-10,15, colors='black', linestyle='solid')
            ax.hlines(clevlines[clevlines < 0],-10,15, colors='black', linestyle='dashed')

    return ax

#########

def cosweightlat(darray, lat1, lat2):
    """
    Calculate the weighted average for an [:,lat] array over the region
    lat1 to lat2
    """

    # flip latitudes if they are decreasing
    if (darray.lat[0] > darray.lat[darray.lat.size -1]):
        print("flipping latitudes")
        darray = darray.sortby('lat')

    region = darray.sel(lat=slice(lat1, lat2))
    weights=np.cos(np.deg2rad(region.lat))
    regionw = region.weighted(weights)
    regionm = regionw.mean("lat")

    return regionm

#########

def plot_pre_mon(fig, data, ci, cmin, cmax, expname, x1=None, x2=None, y1=None, y2=None, 
                 oplot=False, ax=None, cmap='precip', taxis='time', paxis='lev', climo_yrs=None):
    """
    Plot seasonal cycle, pressure versus time.
    """

    # move the time axis to the first
    if (data.dims[1] != taxis):
        data = data.transpose(..., taxis)

    nlevs = (cmax - cmin)/ci + 1
    clevs = np.arange(cmin, cmax+ci, ci)

    if (cmap == "blue2red"):
        mymap = blue2red_cmap(nlevs)

    if (cmap == "precip"):
        mymap = precip_cmap(nlevs)

    if (cmap == "precip_nowhite"):
        mymap = precip_cmap(nlevs, nowhite=True)

    # if overplotting, check for axis input
    if (oplot and (not ax)):
        print("This isn't going to work.  If overplotting, specify axis")
        return

    monticks_temp = np.arange(0,12,1)
    monticks2_temp = np.arange(0,12,1)+0.5

    monticks = monticks_temp
    monticks2 = np.zeros([len(monticks2_temp)+2])
    monticks2[0] = -0.5 ; monticks2[len(monticks2)-1] = 12.5
    monticks2[1:len(monticks2)-1] = monticks2_temp

    dataplot = np.zeros([data[paxis].size,len(monticks2)])
    dataplot[:,0] = data[:,11]
    dataplot[:,len(monticks2)-1] = data[:,0]
    dataplot[:,1:len(monticks2)-1] = data[:,:]

    #Check for over plotting
    if not oplot:
        if (x1):
            ax = fig.add_axes([x1, y1, x2-x1, y2-y1])
        else:
            ax = fig.add_axes()

    #Set up axis
    ax.xaxis.set_label_position('top')
    if climo_yrs:
        ax.set_xlabel(f"{climo_yrs}", loc='center',
                           fontsize=8)
    ax.contourf(monticks2, -np.log10(data[paxis]), dataplot, levels=clevs, cmap=mymap, extend='both')
    ax.set_ylim(-np.log10(100),-np.log10(3))
    ax.set_yticks([-np.log10(100),-np.log10(30),-np.log10(10),-np.log10(3)])
    ax.set_yticklabels(['100','30','10','3'])
    ax.set_xlim([0,12])
    ax.tick_params(which='minor', length=0)
    ax.set_xticks(monticks)
    ax.set_xticklabels([])
    ax.set_xticks(monticks2[1:13], minor=True)
    ax.set_xticklabels(['J','F','M','A','M','J','J','A','S','O','N','D'], minor=True, fontsize=10)
    ax.set_title(expname, fontsize=10)

    return ax

#########


def nativeweightlat(dset, var, lat1, lat2):
    """Average `var` over the cells of a native (ncol) grid between lat1 and lat2.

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
    region = dset[var].chunk({'time': 12}).isel(ncol=inband)
    if 'area' in dset:
        weights = dset['area']
        if 'time' in weights.dims:
            weights = weights.isel(time=0)
        weights = weights.isel(ncol=inband)
    else:
        weights = xr.ones_like(lat.isel(ncol=inband))
    return region.weighted(weights).mean('ncol')
