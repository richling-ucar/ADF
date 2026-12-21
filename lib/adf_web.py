"""
Website (web) generation class for the
Atmospheric Diagnostics Framework (ADF).
This class inherits from the AdfObs class.

Currently this class does three things:

1.  Initializes an instance of AdfObs.

2.  Determines if a website will be generated.

3.  Sets website-related internal ADF variables.

This class also provides a method for generating
a website, as well as a method to add an image
file or pandas dataframe to the website.
"""

# ++++++++++++++++++++++++++++++
# Import standard python modules
# ++++++++++++++++++++++++++++++

import os
import os.path
from pathlib import Path

# +++++++++++++++++++++++++++++++++++++++++++++++++
# import non-standard python modules, including ADF
# +++++++++++++++++++++++++++++++++++++++++++++++++

import markdown

# ADF modules:
from adf_obs import AdfObs

# Try to import Pandas.  If not available
# then simply notify website generator that
# no pandas dataframes will be passed in.
_PANDAS_DF = True
try:
    import pandas as pd
except ImportError:
    _PANDAS_DF = False
# End except

# Website titles, names and working group links for each model component:
_SITE_INFO = {
    "atm": {
        "main_title": "CAM Diagnostics",
        "multi_case_title": "ADF Diagnostics",
        "site_name": "ADF",
        "tables_heading": "AMWG Tables",
        "table_prefix": "amwg_table",
        "wg_links": [
            ("AMWG", "https://www.cesm.ucar.edu/working_groups/Atmosphere/?ref=nav"),
            ("AMP", "https://www.cgd.ucar.edu/amp/"),
        ],
    },
    "lnd": {
        "main_title": "CLM Diagnostics",
        "multi_case_title": "CLM Diagnostics",
        "site_name": "LDF",
        "tables_heading": "LMWG Tables",
        "table_prefix": "lmwg_table",
        "wg_links": [
            ("LMWG", "https://www.cesm.ucar.edu/working-groups/land/"),
            ("TSS", "https://www.cgd.ucar.edu/tss/"),
        ],
    },
}


def _years_label(ts_syr, ts_eyr, climo_syr, climo_eyr):
    """Years for the page headers: the time series years, plus the
    climatology years when they are only a part of them."""
    label = f"{ts_syr} - {ts_eyr}"
    if (climo_syr, climo_eyr) != (ts_syr, ts_eyr):
        label += f" (climo: {climo_syr} - {climo_eyr})"
    return label


# ++++++++++++++++++++++++++++
# Define web data helper class
# ++++++++++++++++++++++++++++


class _WebData:
    """
    Class that stores all of
    the data and metadata from
    the "add_website_data" method
    needed by the website generator.
    """

    def __init__(
        self,
        web_data,
        web_name,
        case_name,
        ext="Mean",
        multi_plot_ext=None,
        category=None,
        season=None,
        non_season=False,
        plot_type="Special",
        data_frame=False,
        html_file=None,
        asset_path=None,
        multi_case=False,
        script=None,
    ):

        # Initialize relevant website variables:
        self.name = web_name
        self.data = web_data
        self.case = case_name
        self.category = category
        self.season = season
        self.non_season = non_season
        self.plot_type = plot_type
        self.ext = ext
        self.multi_plot_ext = multi_plot_ext
        self.data_frame = data_frame
        self.html_file = html_file
        self.asset_path = asset_path
        self.multi_case = multi_case
        self.script = script


# +++++++++++++++++++++
# Define main web class
# +++++++++++++++++++++


class AdfWeb(AdfObs):
    """
    Website class, which initializes
    an AdfObs object and provides
    additional variables and methods
    needed for website generation.
    """

    def __init__(self, config_file, debug=False):
        """
        Initalize ADF Web object.
        """

        # Initialize Obs attributes:
        super().__init__(config_file, debug=debug)

        # Initialize website mean plots dictionary:
        self.__website_data = []

        # Initialize website plot type order lists:
        self.__plot_type_order = []

        # Initialize another plot type list for multi-case plots:
        self.__plot_type_multi = []

        # Initialize website plot type

        # Set case website path dictionary:
        # --------------------------------
        self.__case_web_paths = {}

        # Extract needed variables from yaml file:
        case_names = self.get_cam_info("cam_case_name", required=True)
        # Also extract baseline case (if applicable), and append to case_names list:
        if not self.compare_obs:
            baseline_name = self.get_baseline_info("cam_case_name", required=True)
            # Append baseline to case list:
            case_names.append(baseline_name)
        # End if

        # Loop over model cases and generate relevant website directories:
        for case_idx, case_name in enumerate(case_names):

            # Create new path object from user-specified plot directory path:
            plot_path = Path(self.plot_location[case_idx])

            # Create directory path where the website will be built:
            website_dir = plot_path / "website"

            # Create a directory path that will hold just the html files for individual images:
            img_pages_dir = website_dir / "html_img"

            # Create a directory path that will hold copies of the actual images:
            assets_dir = website_dir / "assets"

            # Create a directory that will hold table html files:
            table_pages_dir = website_dir / "html_table"

            # Specify where CSS files will be stored:
            css_files_dir = website_dir / "templates"

            # Add links to external packages (if applicable)
            self.external_package_links = {}

            # MDTF puts directory under case[0]
            if self.get_mdtf_info("mdtf_run"):
                syear = self.ts_yrs["syears"]
                eyear = self.ts_yrs["eyears"]
                mdtf_path = f"../mdtf/MDTF_{case_name}"
                mdtf_path += f"_{syear[0]}_{eyear[0]}"
                self.external_package_links["MDTF"] = mdtf_path
            # End if

            # Add all relevant paths to dictionary for specific case:
            self.__case_web_paths[case_name] = {
                "website_dir": website_dir,
                "img_pages_dir": img_pages_dir,
                "assets_dir": assets_dir,
                "table_pages_dir": table_pages_dir,
                "css_files_dir": css_files_dir,
            }
        # End for
        # --------------------------------

        # Finally, if this is a multi-case run, then add a "multi-case" option as well:
        if self.num_cases > 1:
            website_dir = Path(self.get_basic_info("cam_diag_plot_loc", required=True))
            website_dir = website_dir / "main_website"
            img_pages_dir = website_dir / "html_img"
            assets_dir = website_dir / "assets"
            table_pages_dir = website_dir / "html_table"
            css_files_dir = website_dir / "templates"

            self.__case_web_paths["multi-case"] = {
                "website_dir": website_dir,
                "img_pages_dir": img_pages_dir,
                "assets_dir": assets_dir,
                "table_pages_dir": table_pages_dir,
                "css_files_dir": css_files_dir,
            }
        # End if

        # Gather ADF run env info
        active_env = self.get_active_conda_environment()
        if not active_env:
            active_env = "--"

        run_info = ""
        if self.debug_log:
            log_name = self.debug_fname
            run_info = f"{log_name}".replace("debug", "run_info").replace(".log", ".md")
            self.run_info = run_info
            self._write_run_info_to_log(config_file, active_env)
        # Do nothing if user is not requesting a website to be generated:
        if self.create_html and self.debug_log:
            # Write the run info into every website directory this run will build.
            # The content is the same for all of them, but "create_website" reads it
            # back from the directory belonging to each web_data's case -- including
            # the "multi-case" entry -- so writing only the first case's copy makes
            # a multi-case run die on the missing file.
            for web_paths in self.__case_web_paths.values():
                website_dir = Path(web_paths["website_dir"])
                website_dir.mkdir(parents=True, exist_ok=True)
                self._write_run_info_to_web(
                    f"{website_dir}/{run_info}", config_file, active_env
                )
            # End for

    #########

    # Create property needed to return "create_html" logical to user:
    @property
    def create_html(self):
        """Return the "create_html" logical to user if requested."""
        return self.get_basic_info("create_html")

    @property
    def website_style(self):
        """
        Return which website to build: "classic" (default) or "modern".

        "modern" is the single-page site with thumbnails, a full-screen
        viewer and side-by-side comparison (see :mod:`adf_web_app`).
        """
        style = self.get_basic_info("website_style")
        if not style:
            return "classic"
        style = str(style).strip().lower()
        if style not in ("classic", "modern"):
            print(
                f"WARNING: unknown 'website_style: {style}', expected 'classic'"
                " or 'modern'. Building the classic website."
            )
            return "classic"
        return style

    #########
    def _write_run_info_to_web(self, run_info, config_file, active_env):
        """
        If user requests webpage, then add run info to webpages table of contents
        """
        four_space = "&nbsp;&nbsp;&nbsp;&nbsp;"
        two_space = "&nbsp;&nbsp;"
        font_22 = "style='font-size:22px;'"
        font_18 = "style='font-size:18px;'"
        font_16 = "style='font-size:16px;'"

        with open(run_info, "w", encoding="utf-8") as f:

            # Gather config yaml file info
            f.write("<p style=color:black>")
            f.write(f"<strong><a {font_22}>Config file used</a></strong></u><br>")
            f.write(f"{two_space}<a {font_16}>{config_file}</a><br><br>")

            f.write(f"&nbsp;<u><a {font_18}>Config file options</a></u><br>")
            for key, val in self.config_dict().items():
                if isinstance(val, dict):
                    f.write(f"{two_space}<a {font_16}><strong>{key}:</strong></a><br>")
                    for key2, val2 in val.items():
                        f.write(
                            f"{four_space}<a {font_16}><strong>{key2}:</strong> {val2}</a><br>"
                        )
                elif isinstance(val, list):
                    f.write(f"{two_space}<a {font_16}><strong>{key}:</strong></a><br>")
                    for val2 in val:
                        f.write(f"{four_space}<a {font_16}>{val2}</a><br>")
                else:
                    f.write(
                        f"{two_space}<a {font_16}><strong>{key}:</strong> {val}</a><br>"
                    )

            # Gather Conda environment
            f.write("\n")
            f.write(f"<br><strong><a {font_22}>Conda env used</a></strong><br>")
            f.write(f"<a {font_16}>{two_space}{active_env}</a>")

            # Gather Git info
            git_info = self.get_git_info()
            if git_info is None:
                f.write("\n")
                f.write(
                    f"<br><br><strong><a {font_22}>No git info found</a></strong><br>"
                )
                f.write("</p>")
            else:
                f.write("\n")
                f.write(f"<br><br><strong><a {font_22}>Git Info</a></strong><br>")
                for key, val in git_info.items():
                    f.write(
                        f"{two_space}<a {font_16}><strong>{key}:</strong> {val}</a></><br>"
                    )
                f.write("</p>")

    def _write_run_info_to_log(self, config_file, active_env):

        log_msg = "adf_info: ADF run info:"

        # Gather config yaml file info
        config_file_msg = "\nConfig file used:"
        msg = f"{config_file_msg}\n{'-' * (len(config_file_msg))}\n  {config_file}\n"
        log_msg += msg

        config_msg = "\n  Config file options:"
        msg = f"{config_msg}\n  {'- ' * (int(len(config_msg)/2)-1)}"
        log_msg += msg

        for key, val in self.config_dict().items():
            if isinstance(val, dict):
                log_msg += f"\n  {key}:"
                for key2, val2 in val.items():
                    log_msg += f"\n    {key2}: {val2}"
            elif isinstance(val, list):
                log_msg += f"\n  {key}:"
                for val2 in val:
                    log_msg += f"\n    {val2}"
            else:
                log_msg += f"\n  {key}: {val}"

        # Gather Conda environment
        conda_msg = "\nConda env used:"
        msg = f"{conda_msg}\n{'-' * (len(conda_msg)-1)}\n"
        log_msg += f"\n  {msg}"
        log_msg += f"  {active_env}"

        # Gather Git info
        git_info = self.get_git_info()
        if git_info is None:
            msg = "No git info found"
            log_msg += f"\n  {msg}"
        else:
            git_msg = "\nGit Info:"
            msg = f"{git_msg}\n{'-' * (len(git_msg)-1)}\n"
            log_msg += f"\n  {msg}"

            for key, val in git_info.items():
                log_msg += f"  {key}: {val}\n"

        self.debug_log(log_msg)

    def add_website_data(
        self,
        web_data,
        web_name,
        case_name,
        ext="Mean",
        multi_plot_ext=None,
        category=None,
        season=None,
        non_season=False,
        plot_type="Special",
        multi_case=False,
        script=None,
    ):
        """
        Method that provides scripts a way to add an image file or
        Pandas dataframe to the website generator.

        Required Inputs:

        web_data  ->  Either a path to an image file, or a pandas dataframe.
        web_name  ->  The name of the plot or table (usually the plotted variable or case name).
        case_name ->  The name of the model case or dataset associated with the plot or table.

        Optional Inputs:

        category   -> Category for associated variable.  If not provided then generator will
                      attempt to grab it from the variable defaults file.  If no default is present
                      then it will default to "No category yet".
        season     -> What the season is for the plot.  If not provided it will assume the
                      plot does not need any seasonal seperation.

        non_season -> Are the plots NOT divided up by seaons, ANN, DJF, MAM, JJA, or SON?
                      - QBO is displayed as QBOts and QBOamp in the season argument above

        plot_type  -> Type of plot.  If not provided then plot type will be "Special".

        multi_case -> Logical which indicates whether the image or dataframe can contain
                      multiple cases (e.g. a line plot with one line for each case).

        """

        # Do nothing if user is not requesting a website to be generated:
        if not self.create_html:
            return
        # End if

        # Initialize Pandas data frame logical:
        data_frame = False

        html_file = []
        # Check that the web_data is either a path
        # or a pandas dataframe:
        try:
            web_data = Path(web_data)

            # Make sure the path is to an actual file:
            if not web_data.is_file():
                wmsg = f"The provided web data path '{web_data}'"
                wmsg += " either doesn't exist or is not a file."
                wmsg += "\nNot sure what to do, so will skip this"
                wmsg += " particular web entry."
                print(wmsg)
                return
            # End if

        except TypeError:
            bad_input = False
            if _PANDAS_DF:
                if not isinstance(web_data, pd.DataFrame):
                    bad_input = True
                else:
                    data_frame = True
                # End if
            else:
                bad_input = True
            # End if
            if bad_input:
                wmsg = "WARNING: Inputs to 'add_website_data' can currently"
                wmsg += " only be paths to files or Pandas Dataframes, not"
                wmsg += f" type '{type(web_data).__name__}'"
                wmsg += "\nSkipping this website data entry..."
                print(wmsg)
                return
            # End if
        # End except

        # If multi-case and more than one case in ADF run, then
        # set to "multi-case".  Otherwise set to first case:
        if multi_case and not case_name:
            if self.num_cases > 1:
                case_name = "multi-case"
            else:
                case_name = self.get_cam_info("cam_case_name")[0]
            # End if
        # End if

        # Create HTML file path variable,
        # which will be used in "create_website":
        if data_frame:
            # Use web data name instead of case name for tables, with the
            # component's table prefix (e.g. "amwg_table" or "lmwg_table"):
            site_info = _SITE_INFO.get(self.model_component, _SITE_INFO["atm"])
            html_name = f"{site_info['table_prefix']}_{web_name}.html"

            # If multi-case, then save under the "multi-case" directory:
            if self.num_cases > 1:
                multi_tbl_dir = self.__case_web_paths["multi-case"]["table_pages_dir"]
                # Avoid collecting individual case comparison tables
                # Hacky - could probably use an update eventually - JR
                if web_name != "case_comparison":
                    html_file.append(multi_tbl_dir / html_name)
                html_file.append(
                    self.__case_web_paths[case_name]["table_pages_dir"] / html_name
                )
            else:
                html_file = (
                    self.__case_web_paths[case_name]["table_pages_dir"] / html_name
                )
            # End if
            asset_path = None
        else:
            html_name = f"plot_page_{web_data.stem}.html"
            html_file = self.__case_web_paths[case_name]["img_pages_dir"] / html_name
            asset_path = self.__case_web_paths[case_name]["assets_dir"] / web_data.name
        # End if

        # Initialize web data object:
        web_data = _WebData(
            web_data,
            web_name,
            case_name,
            multi_plot_ext=multi_plot_ext,
            category=category,
            season=season,
            non_season=non_season,
            plot_type=plot_type,
            ext=ext,
            data_frame=data_frame,
            html_file=html_file,
            asset_path=asset_path,
            multi_case=multi_case,
            script=script,
        )

        # Add web data object to list:
        self.__website_data.append(web_data)

        # Add plot type to plot order list:
        if (multi_case or data_frame) and self.num_cases > 1:  # Actual multi-case
            if plot_type not in self.__plot_type_multi:
                self.__plot_type_multi.append(plot_type)
            # End if
            if plot_type not in self.__plot_type_order:
                self.__plot_type_order.append(plot_type)
            # End if
        else:  # single case plot/ADF run
            if plot_type not in self.__plot_type_order:
                self.__plot_type_order.append(plot_type)
            # End if
        # End if

    #########

    def create_website(self):
        """
        Generate webpages to display diagnostic results.
        """

        if self.website_style == "modern":
            self._create_modern_website()
            return
        # End if

        # import needed standard modules:
        import shutil
        from collections import OrderedDict

        # Import "special" modules:
        try:
            import jinja2
        except ImportError:
            emsg = "Jinja2 module does not exist in python path, but is needed for website."
            emsg += "\nPlease install module, e.g. 'pip install Jinja2'"
            self.end_diag_fail(emsg)
        # End except

        # Make jinja functions that mimics python functions.
        #  - This will allow for the use of 'list' in the html rendering.
        def jinja_list(seas_list):
            return list(seas_list)

        #   - This will allow for the use of 'enumerate' in the html rendering.
        def jinja_enumerate(arg):
            return enumerate(arg)

        # Notify user that script has started:
        print("\n  Generating Diagnostics webpages...")

        # Multi-case website paths, only set if there is more than one case:
        main_site_assets_path = None
        main_site_img_path = None
        case_sites = []

        # If there is more than one non-baseline case, then create new website directory:
        if self.num_cases > 1:
            # Grab all multi-case diagnostic directories
            main_site_path = self.main_site_paths["main_site_path"]
            main_site_assets_path = self.main_site_paths["main_site_assets_path"]
            main_site_img_path = self.main_site_paths["main_site_img_path"]

            case_sites = OrderedDict()
            multi_layout = True
        else:
            main_site_path = ""  # Set main_site_path to blank value
            multi_layout = False
        # End if

        # Access variable defaults yaml file
        res = self.variable_defaults

        # Extract needed variables from yaml file:
        case_names = self.get_cam_info("cam_case_name", required=True)

        # Grab case time series and climo years
        ts_yrs = self.ts_yrs
        climo_yrs = self.climo_yrs

        # Case climo years (used in the multi-case directory names):
        syear_cases = climo_yrs["syears"]
        eyear_cases = climo_yrs["eyears"]

        # Grab baseline years (which may be empty strings if using Obs):
        syear_baseline = climo_yrs["syear_baseline"]
        eyear_baseline = climo_yrs["eyear_baseline"]

        # Set name of comparison data, which depends on "compare_obs":
        if self.compare_obs:
            data_name = "Obs"
            baseline_yrs = ""
            syear_baseline = ""
            eyear_baseline = ""

        else:
            data_name = self.get_baseline_info("cam_case_name", required=True)

            baseline_yrs = _years_label(
                ts_yrs["syear_baseline"],
                ts_yrs["eyear_baseline"],
                climo_yrs["syear_baseline"],
                climo_yrs["eyear_baseline"],
            )
        # End if

        # Set years format for html file headers
        case_yrs = _years_label(
            ts_yrs["syears"][0],
            ts_yrs["eyears"][0],
            climo_yrs["syears"][0],
            climo_yrs["eyears"][0],
        )

        # Extract variable defaults dictionary (for categories):
        var_defaults_dict = self.variable_defaults

        # Create multi-case site:
        # Make a dictionary for plot type extensions for given plot type
        # This can probably be populated in the for-loops during html creation...
        # Or it should be declared somewhere higher up, like adf_info or something

        # Extract requested multi-case multi-plots.  The config file entry
        # can be a list of plot types or a dictionary keyed by plot type;
        # either way only the plot type names are needed here, as a list
        # that the plots actually made are added to below:
        multi_case_plots = self.multi_case_plots
        if not multi_case_plots:
            multi_case_plots = []
        elif isinstance(multi_case_plots, str):
            multi_case_plots = [multi_case_plots]
        else:
            multi_case_plots = list(multi_case_plots)
        # End if
        if "polar_map" in multi_case_plots:
            multi_case_plots.remove("polar_map")
            multi_case_plots.extend(["nh_polar_map", "sh_polar_map"])
        # End if

        multi_case_dict = {
            "global_latlon_map": "LatLon",
            "nh_polar_map": "NHPolar",
            "sh_polar_map": "SHPolar",
            "zonal_mean": "Zonal",
            "meridional": "Meridional",
            "meridional_mean": "Meridional",
            "global_latlon_vect_map": "LatLon_Vector",
            "tape_recorder": "Special",
            "cam_taylor_diagram": "Special",
            "qbo": "Special",
        }

        # Dictionary for multi-case website plot types
        multi_plots = {}
        # Render settings of each multi-case plot type's index page:
        multi_mean_pages = {}
        multi_ptypes = [
            "TimeSeries",
            "Special",
            "LatLon",
            "Zonal",
            "Meridional",
            "NHPolar",
            "SHPolar",
        ]

        # Set plot type html dictionary (for Jinja templating):
        plot_type_html = OrderedDict()
        for plot_type in self.__plot_type_order:
            if plot_type == "Tables":
                plot_type_html[plot_type] = os.path.join(
                    "html_table", "mean_tables.html"
                )
            else:
                plot_type_html[plot_type] = os.path.join(
                    "html_img", f"mean_diag_{plot_type}.html"
                )
            # End if
        # End for

        # Do the same for multi-case:
        if self.num_cases > 1:
            multi_plot_type_html = OrderedDict()
            for plot_type in self.__plot_type_multi:
                if plot_type == "Tables":
                    multi_plot_type_html[plot_type] = os.path.join(
                        "html_table", "mean_tables.html"
                    )
                else:
                    multi_plot_type_html[plot_type] = os.path.join(
                        "html_img", f"multi_case_mean_diag_{plot_type}.html"
                    )
                # End if
            # End for
        # End if

        # Set main title for website, and the names and links that depend on
        # the model component:
        site_info = _SITE_INFO.get(self.model_component, _SITE_INFO["atm"])
        main_title = site_info["main_title"]
        table_prefix = site_info["table_prefix"]

        # List of seasons
        seasons = ["ANN", "DJF", "MAM", "JJA", "SON"]

        # Determine local directory:
        adf_lib_dir = Path(__file__).parent

        # Set path to Jinja2 template files:
        jinja_template_dir = Path(adf_lib_dir, "website_templates")

        # Create the jinja Environment object:
        jinenv = jinja2.Environment(loader=jinja2.FileSystemLoader(jinja_template_dir))

        # Names and links shared by every page:
        jinenv.globals.update(
            site_name=site_info["site_name"],
            wg_links=site_info["wg_links"],
            tables_heading=site_info["tables_heading"],
        )

        # this is going to hold the data for building the mean
        # plots provisional structure:
        # key = variable_name
        # values -> dict w/ keys being "TYPE" of plots
        # w/ values being dict w/ keys being TEMPORAL sampling,
        # values being the URL
        # Note: It might be better if the "mean_html_info"
        # dictionary was created in the "add_website_data",
        # so that we only had to do the web_data loop once,
        # but for now this will do. -JN
        mean_html_info = OrderedDict()

        # Use this for multi-case diagnostic plots only
        multi_plot_html_info = OrderedDict()

        # Set up any non-traditonal season "seasons"
        non_seasons = OrderedDict()

        # Create another dictionary needed for HTML pages that render tables:
        table_html_info = OrderedDict()
        # Use this for multi-case diagnostic tables
        multi_table_html_info = OrderedDict()

        # If this is a multi-case instance, then copy website to "main" directory:
        if main_site_path:
            self.__case_web_paths["multi-case"]["img_pages_dir"].mkdir(exist_ok=True)

            # Create CSS templates file path:
            main_templates_path = main_site_path / "templates"

            # Also add path to case_sites dictionary:
            # loop over cases:
            for idx, case_name in enumerate(case_names):
                # Check if case name is present in plot
                if case_name in self.__case_web_paths:
                    # Add path to case_sites dictionary:
                    case_dir_ext = f"{case_name}_{syear_cases[idx]}_{eyear_cases[idx]}"
                    if self.compare_obs:
                        base_dir_ext = f"{data_name}"
                    else:
                        base_dir_ext = f"{data_name}_{syear_baseline}_{eyear_baseline}"

                    case_sites[case_name] = [
                        os.path.join(
                            os.curdir,
                            f"{case_dir_ext}_vs_{base_dir_ext}/",
                            "index.html",
                        ),
                        syear_cases[idx],
                        eyear_cases[idx],
                    ]

        # Loop over all web data objects:
        for web_data in self.__website_data:

            # Create the directory where the website will be built:
            self.__case_web_paths[web_data.case]["website_dir"].mkdir(exist_ok=True)

            # Create a directory where CSS files will be stored:
            css_files_dir = self.__case_web_paths[web_data.case]["css_files_dir"]
            css_files_dir.mkdir(exist_ok=True)

            # Copy CSS files over to output directory:
            for css_file in jinja_template_dir.glob("*.css"):
                shutil.copyfile(css_file, css_files_dir / css_file.name)
            # End for

            # Copy GIF files over to output directory as well:
            for gif_file in jinja_template_dir.glob("*.gif"):
                shutil.copyfile(gif_file, css_files_dir / gif_file.name)
            # End for

            # Check first for AMWG tables data frame
            if web_data.data_frame:

                # Create a directory that will hold table html files, if a table is present:
                if self.num_cases > 1:
                    self.__case_web_paths["multi-case"]["table_pages_dir"].mkdir(
                        exist_ok=True
                    )
                # End if

                self.__case_web_paths[web_data.case]["table_pages_dir"].mkdir(
                    exist_ok=True
                )

                # Add table HTML file to dictionary:
                # Note:  Need to use data name instead of case name for tables.
                if len(case_names) > 1:
                    if web_data.name != "case_comparison":
                        table_html_info[web_data.name] = web_data.html_file[0].name

                    multi_table_html_info[web_data.name] = web_data.html_file[0].name
                else:
                    table_html_info[web_data.name] = web_data.html_file.name

            # Now check all plot types
            if not web_data.data_frame:
                # Determine season value:
                if web_data.season:
                    season = web_data.season
                else:
                    season = "plot"  # Just have the link be labeled "plot".
                # End if

                # Extract web data name (usually the variable name):
                var = web_data.name

                # Extract whether plot has traditional seasons or not
                non_season = web_data.non_season

                # Extract plot_type:
                ptype = web_data.plot_type

                # Check if category has been provided for this web data:
                if web_data.category:
                    # If so, then just use directly:
                    category = web_data.category
                else:
                    # Check if variable in defaults dictionary:
                    if web_data.name in var_defaults_dict:
                        # If so, then extract category from dictionary:
                        category = var_defaults_dict[web_data.name].get(
                            "category", "No category yet"
                        )
                    else:
                        category = "No category yet"
                    # End if
                # End if

                # Every multi-case plot type that was made shows up on the
                # main website, whether or not it was listed in the config file:
                if (
                    web_data.multi_plot_ext
                    and web_data.multi_plot_ext not in multi_case_plots
                ):
                    multi_case_plots.append(web_data.multi_plot_ext)
                # End if

                # Check to see if there are multiple-cases
                if main_site_path:
                    # Check to see if the user has multi-plots enabled
                    if (
                        multi_case_plots
                        and (web_data.multi_plot_ext)
                        and (web_data.multi_plot_ext in multi_case_plots)
                        and (ptype in multi_ptypes)
                    ):
                        # Initialize Ordered Dictionary for multi case plot type:
                        if ptype not in multi_plot_html_info:
                            multi_plot_html_info[ptype] = OrderedDict()
                        # End if
                        # Initialize Ordered Dictionary for category:
                        if category not in multi_plot_html_info[ptype]:
                            multi_plot_html_info[ptype][category] = OrderedDict()
                        # End if
                        if var not in multi_plot_html_info[ptype][category]:
                            multi_plot_html_info[ptype][category][var] = OrderedDict()
                        # End if
                        p = f"plot_page_multi_case_{var}_{season}_{ptype}_Mean.html"

                        if season not in multi_plot_html_info[ptype][category][var]:
                            multi_plot_html_info[ptype][category][var][season] = p
                        # End if

                        # Initialize Ordered Dictionary for non season kwarg:
                        if ptype not in non_seasons:
                            non_seasons[ptype] = OrderedDict()
                        # End if
                        if category not in non_seasons[ptype]:
                            non_seasons[ptype][category] = OrderedDict()
                        # End if
                        if var not in non_seasons[ptype][category]:
                            non_seasons[ptype][category][var] = non_season
                    # End if (variable in multi-case plot variables)
                # End if (multi-case scenario)

                # Individual cases
                # This will be used if multi-case diagnostics as well
                # Create a directory that will hold just the html files for individual images:
                self.__case_web_paths[web_data.case]["img_pages_dir"].mkdir(
                    exist_ok=True
                )

                # Create a directory that will hold copies of the actual images:
                self.__case_web_paths[web_data.case]["assets_dir"].mkdir(exist_ok=True)

                # Move file to assets directory.  Multi-case plots are saved
                # straight to the assets directory, so they are there already:
                try:
                    shutil.copy(web_data.data, web_data.asset_path)
                except shutil.SameFileError:
                    pass

                # Initialize Ordered Dictionary for season:
                # Need to ignore plots that may be generated for multi-case diags
                # NOTE: There is probably a better way to do this - JR
                if "multi_plot" not in str(web_data.html_file.name):
                    # Initialize Ordered Dictionary for plot type:
                    if ptype not in mean_html_info:
                        mean_html_info[ptype] = OrderedDict()
                    # End if
                    if category not in mean_html_info[ptype]:
                        mean_html_info[ptype][category] = OrderedDict()
                    # End if
                    # Initialize Ordered Dictionary for variable:
                    if var not in mean_html_info[ptype][category]:
                        mean_html_info[ptype][category][var] = OrderedDict()
                    # End if
                    mean_html_info[ptype][category][var][
                        season
                    ] = web_data.html_file.name

                    # Initialize Ordered Dictionary for non season kwarg:
                    if ptype not in non_seasons:
                        non_seasons[ptype] = OrderedDict()
                    # End if
                    if category not in non_seasons[ptype]:
                        non_seasons[ptype][category] = OrderedDict()
                    # End if
                    if var not in non_seasons[ptype][category]:
                        non_seasons[ptype][category][var] = non_season
                    # End if
                # End if (check for multi_plot)
            # End if (data-frame check)
        # End for (web_data list loop)

        # Loop over all web data objects again:
        # NOTE: This will be for non multi-case diagnostics
        for idx, web_data in enumerate(self.__website_data):
            if web_data.data_frame:
                # Create output HTML file path:
                if self.num_cases > 1:
                    table_pages_dir = self.__case_web_paths["multi-case"][
                        "table_pages_dir"
                    ]
                    table_pages_dir_indv = self.__case_web_paths[web_data.case][
                        "table_pages_dir"
                    ]
                else:
                    table_pages_dir = self.__case_web_paths[web_data.case][
                        "table_pages_dir"
                    ]
                # End if

                # Check if plot image already handles multiple cases,
                # and if so change the case name:
                if web_data.multi_case:
                    case1 = "Listed in tables"
                else:
                    case1 = web_data.case
                # End if

                # Write table dataframe HTML as a string:
                # Note:  One could generate an image file here instead of raw HTML code,
                # which might be beneficial for colored tables and other more advance
                # formatting features.
                table_html = web_data.data.to_html(
                    index=False, border=1, justify="center", float_format="{:6g}".format
                )

                # Construct amwg_table.html
                rend_kwarg_dict = {
                    "title": main_title,
                    "case_name": case1,
                    "case_yrs": case_yrs,
                    "base_name": data_name,
                    "baseline_yrs": baseline_yrs,
                    "amwg_tables": table_html_info,
                    "table_name": web_data.name,
                    "table_html": table_html,
                    "multi_head": False,
                    "multi": multi_layout,
                    "case_sites": case_sites,
                }
                table_tmpl = jinenv.get_template("template_table.html")

                if main_site_path:
                    # Avoid single case comparison getting called here
                    # There might be a better way, but for now it works - JR
                    if web_data.name != "case_comparison":
                        rend_kwarg_dict["plot_types"] = multi_plot_type_html
                        rend_kwarg_dict["multi_head"] = "Table"

                        table_rndr = table_tmpl.render(rend_kwarg_dict)

                        # Write mean diagnostic tables HTML file:
                        html_file = web_data.html_file[0]
                        with open(html_file, "w", encoding="utf-8") as ofil:
                            ofil.write(table_rndr)

                else:
                    rend_kwarg_dict["plot_types"] = plot_type_html
                    if web_data.case == data_name:
                        rend_kwarg_dict["case_name"] = case_names[0]

                    table_rndr = table_tmpl.render(rend_kwarg_dict)

                    # Write mean diagnostic tables HTML file:
                    html_file = web_data.html_file
                    with open(html_file, "w", encoding="utf-8") as ofil:
                        ofil.write(table_rndr)

                # Check if the mean plot type page exists for this case (or for multi-case):
                mean_table_file = table_pages_dir / "mean_tables.html"
                if not mean_table_file.exists():

                    # Construct mean_table.html
                    mean_table_tmpl = jinenv.get_template("template_mean_tables.html")

                    # Reuse the rend_kwarg_dict, but ignore certain keys
                    # since all others are the same
                    new_dict = {
                        k: rend_kwarg_dict[k]
                        for k in rend_kwarg_dict.keys() - {"table_name", "table_html"}
                    }

                    if main_site_path:
                        plot_types = multi_plot_type_html
                        new_dict["multi_head"] = "Table"
                    else:
                        plot_types = plot_type_html

                    mean_table_rndr = mean_table_tmpl.render(new_dict)

                    # Write mean diagnostic tables HTML file:
                    with open(mean_table_file, "w", encoding="utf-8") as ofil:
                        ofil.write(mean_table_rndr)
                    # End with
                # End if
            # End if (tables)

            else:  # Plot image
                plot_types = plot_type_html

                # Ensure that these will ignore any multi-case pages if they exist
                if "main_website" not in str(web_data.html_file):
                    # Create output HTML file path:
                    img_pages_dir = self.__case_web_paths[web_data.case][
                        "img_pages_dir"
                    ]

                    img_data = [
                        os.path.relpath(web_data.asset_path, start=img_pages_dir),
                        web_data.asset_path.stem,
                    ]

                    rend_kwarg_dict = {
                        "title": main_title,
                        "var_title": web_data.name,
                        "ext": web_data.ext,
                        "season_title": web_data.season,
                        "case_name": web_data.case,
                        "case_yrs": case_yrs,
                        "base_name": data_name,
                        "baseline_yrs": baseline_yrs,
                        "plottype_title": web_data.plot_type,
                        "imgs": img_data,
                        "mydata": mean_html_info[web_data.plot_type],
                        "plot_types": plot_types,
                        "multi": multi_layout,
                        "seasons": seasons,
                        "non_seasons": non_seasons[web_data.plot_type],
                    }

                    tmpl = jinenv.get_template("template.html")  # Set template

                    rndr = tmpl.render(rend_kwarg_dict)  # The template rendered

                    # Write HTML file:
                    with open(web_data.html_file, "w", encoding="utf-8") as ofil:
                        ofil.write(rndr)
                    # End with

                    # Construct individual plot type mean_diag html files, if they don't
                    # already exist:
                    mean_ptype_file = (
                        img_pages_dir / f"mean_diag_{web_data.plot_type}.html"
                    )

                    # Construct individual plot type mean_diag html files
                    mean_tmpl = jinenv.get_template("template_mean_diag.html")

                    rend_kwarg_dict["enumerate"] = jinja_enumerate
                    rend_kwarg_dict["list"] = jinja_list
                    mean_rndr = mean_tmpl.render(rend_kwarg_dict)

                    # Write mean diagnostic plots HTML file:
                    with open(mean_ptype_file, "w", encoding="utf-8") as ofil:
                        ofil.write(mean_rndr)
                    # End with

                # End if (check for multi-case diags)

            # Re-et plot types list:
            if web_data.case == "multi-case":
                plot_types = multi_plot_type_html
            else:
                plot_types = plot_type_html
            plot_types = plot_type_html
            # End if

            # Also check if index page exists for this case:
            index_html_file = (
                self.__case_web_paths[web_data.case]["website_dir"] / "index.html"
            )

            # Create run info web page
            # If a main multi-case site path exists, treat this as a multi-case build
            if main_site_path:
                run_info_md_file = (
                    self.__case_web_paths[web_data.case]["website_dir"] / self.run_info
                )
                # For multi-case builds we may want to copy or handle differently;
                # no-op here to avoid undefined 'copy' import or accidental exceptions
                pass
            else:
                run_info_md_file = (
                    self.__case_web_paths[web_data.case]["website_dir"] / self.run_info
                )

            # Read the markdown file
            with open(run_info_md_file, "r", encoding="utf-8") as mdfile:
                md_text = mdfile.read()

            # Convert markdown to HTML
            run_info_html = markdown.markdown(md_text)
            index_title = main_title
            run_info_html_file = (
                self.__case_web_paths[web_data.case]["website_dir"] / "run_info.html"
            )
            run_info_tmpl = jinenv.get_template("template_run_info.html")
            run_info_rndr = run_info_tmpl.render(
                title=index_title,
                case_name=web_data.case,
                base_name=data_name,
                case_yrs=case_yrs,
                baseline_yrs=baseline_yrs,
                plot_types=plot_types,
                run_info=run_info_html,
            )

            with open(run_info_html_file, "w", encoding="utf-8") as htmlfile:
                htmlfile.write(run_info_rndr)

            # Re-et plot types list:
            if web_data.case == "multi-case":
                plot_types = multi_plot_type_html
            else:
                plot_types = plot_type_html
            plot_types = plot_type_html
            # End if

            # List of ADF default plot types
            # Note: this is a copy, as the list is appended to below and
            # "res" is re-used on every pass through this loop:
            avail_plot_types = list(res["default_ptypes"])

            # Check if current plot type is in ADF default.
            # If not, add it so the index.html file can include it
            for ptype in plot_types.keys():
                if ptype not in avail_plot_types:
                    avail_plot_types.append(ptype)

            # External packages that can be run through ADF
            avail_external_packages = {
                "MDTF": "mdtf_html_path",
                "CVDP": "cvdp_html_path",
            }

            # Construct index.html
            index_title = main_title
            index_tmpl = jinenv.get_template("template_index.html")

            index_rndr = index_tmpl.render(
                title=index_title,
                case_name=web_data.case,
                base_name=data_name,
                case_yrs=case_yrs,
                baseline_yrs=baseline_yrs,
                plot_types=plot_types,
                avail_plot_types=avail_plot_types,
                avail_external_packages=avail_external_packages,
                external_package_links=self.external_package_links,
                run_info=run_info_html,
                multi=multi_layout,
            )

            # Write Mean diagnostics index HTML file:
            with open(index_html_file, "w", encoding="utf-8") as ofil:
                ofil.write(index_rndr)
            # End with

            # End if (plot images)
        # End for (web data loop)

        # - - - - - - - - - - - - - - - - - - - - - -
        # --- End single-case diagnostics ---
        # - - - - - - - - - - - - - - - - - - - - - -

        # - - - - - - - - - - - - - - - - - - - - - -
        # --- Checking for multi-case diagnostics ---
        # - - - - - - - - - - - - - - - - - - - - - -

        if main_site_path:
            # Loop over all web data objects AGAIN:
            for web_data in self.__website_data:

                # Create CSS templates file path:
                main_templates_path = main_site_path / "templates"

                # loop over all cases and make website directories:
                for idx, case_name in enumerate(case_names):
                    # Check if case name is present in plot
                    if case_name in self.__case_web_paths:
                        # Extract website directory:
                        website_dir = self.__case_web_paths[case_name]["website_dir"]
                        if not website_dir.is_dir():
                            website_dir.mkdir(parents=True)
                            # Copy website directory to "main site" directory:
                            shutil.copytree(website_dir, main_site_path / case_name)

                # Starting multi-case tables if requested
                # - - - - - - - - - - - - - - - - - - -
                if web_data.data_frame:
                    multi_plots["Tables"] = "html_table/mean_tables.html"

                    # Create all individual tables for the individual websites

                    # Grab single case table path
                    table_pages_dir_indv = self.__case_web_paths[web_data.case][
                        "table_pages_dir"
                    ]

                    # Check if the mean plot type page exists for this case (or for multi-case):
                    mean_table_file = table_pages_dir_indv / "mean_tables.html"
                    table_keys = [web_data.case, data_name, "case_comparison"]

                    table_dict = {}
                    for key in table_keys:
                        if self.compare_obs:
                            if (key != "Obs") and (key != "case_comparison"):
                                table_dict[key] = multi_table_html_info[key]
                        else:
                            table_dict[key] = multi_table_html_info[key]
                    # End for

                    # Construct amwg_table.html
                    rend_kwarg_dict = {
                        "title": main_title,
                        "case_name": web_data.case,
                        "case_yrs": case_yrs,
                        "base_name": data_name,
                        "baseline_yrs": baseline_yrs,
                        "amwg_tables": table_dict,
                        "table_name": web_data.name,
                        "plot_types": plot_type_html,
                        "multi_head": True,
                        "multi": False,
                        "case_sites": case_sites,
                        "run_info": run_info_html,
                    }

                    # Construct mean_table.html
                    mean_table_tmpl = jinenv.get_template("template_mean_tables.html")

                    # Remove key from main dictionary for this html page
                    tmpl_rend_kwarg_dict = {
                        k: rend_kwarg_dict[k]
                        for k in rend_kwarg_dict.keys() - {"table_name"}
                    }

                    mean_table_rndr = mean_table_tmpl.render(tmpl_rend_kwarg_dict)

                    # Write mean diagnostic tables HTML file:
                    with open(mean_table_file, "w", encoding="utf-8") as ofil:
                        ofil.write(mean_table_rndr)
                    # End with

                    # Loop through all test cases (exclude baseline)
                    if web_data.case != data_name:
                        table_html = web_data.data.to_html(
                            index=False,
                            border=1,
                            justify="center",
                            float_format="{:6g}".format,
                        )

                        indv_html = (
                            table_pages_dir_indv
                            / f"{table_prefix}_{web_data.name}.html"
                        )

                        if not indv_html.exists():
                            table_tmpl = jinenv.get_template("template_table.html")

                            tmpl_rend_kwarg_dict = rend_kwarg_dict
                            rend_kwarg_dict["table_html"] = table_html

                            table_rndr = table_tmpl.render(rend_kwarg_dict)

                            # Write mean diagnostic tables HTML file:
                            with open(indv_html, "w", encoding="utf-8") as ofil:
                                ofil.write(table_rndr)
                        # end if (indv_html)

                    # Baseline case added to all test case directories
                    # - this block should only run once when web_data is the baseline case
                    else:
                        table_html = web_data.data.to_html(
                            index=False,
                            border=1,
                            justify="center",
                            float_format="{:6g}".format,
                        )

                        rend_kwarg_dict["table_html"] = table_html

                        for case_name in case_names:
                            table_pages_dir_sp = self.__case_web_paths[case_name][
                                "table_pages_dir"
                            ]
                            table_key = [case_name, data_name, "case_comparison"]

                            base_table_dict = {
                                key: multi_table_html_info[key] for key in table_key
                            }

                            rend_kwarg_dict["case_name"] = case_name
                            rend_kwarg_dict["amwg_tables"] = base_table_dict

                            sp_html = (
                                table_pages_dir_sp / f"{table_prefix}_{data_name}.html"
                            )
                            if not sp_html.exists():

                                table_tmpl = jinenv.get_template("template_table.html")

                                table_rndr = table_tmpl.render(rend_kwarg_dict)

                                with open(sp_html, "w", encoding="utf-8") as ofil:
                                    ofil.write(table_rndr)
                            # End if (sp_html)
                        # End for (case_names)
                    # End if (baseline_name)

                # Starting multi-case plots if requested
                # - - - - - - - - - - - - - - - - - - -
                if not web_data.data_frame:

                    # Extract plot details
                    season = web_data.season
                    ptype = web_data.plot_type
                    var = web_data.name
                    ext = web_data.ext
                    multi_case = web_data.multi_case

                    # Check if category has been provided for this web data:
                    if web_data.category:
                        # If so, then just use directly:
                        category = web_data.category
                    else:
                        # Check if variable in defaults dictionary:
                        if web_data.name in var_defaults_dict:
                            # If so, then extract category from dictionary:
                            category = var_defaults_dict[web_data.name].get(
                                "category", "No category yet"
                            )
                        else:
                            category = "No category yet"
                        # End if
                    # End if
                    if multi_case:
                        # Check for multi-case multi-plots
                        if multi_case_plots:
                            # This currently runs web_data.case for every case, but in reality
                            # it really only needs to run once since the plots are
                            # already made with all cases.
                            # So just grab the first test case:
                            case1 = self.get_cam_info("cam_case_name", required=True)[0]
                            if str(web_data.case) == str(case1):
                                # Create output HTML file path:
                                img_pages_dir = self.__case_web_paths["multi-case"][
                                    "img_pages_dir"
                                ]
                                multi_plot_page = (
                                    f"{var}_{season}_{ptype}_{ext}_multi_plot.png"
                                )

                                img_data = [
                                    os.path.relpath(
                                        main_site_assets_path / multi_plot_page,
                                        start=main_site_img_path,
                                    ),
                                    web_data.asset_path.stem,
                                ]
                                multi_plots[ptype] = (
                                    f"html_img/multi_case_mean_diag_{ptype}.html"
                                )
                                rend_kwarg_dict = {
                                    "title": main_title,
                                    "var_title": var,
                                    "season_title": season,
                                    "case_yrs": case_yrs,
                                    "base_name": data_name,
                                    "baseline_yrs": baseline_yrs,
                                    "plottype_title": ptype,
                                    "imgs": img_data,
                                    "mydata": multi_plot_html_info[ptype],
                                    "plot_types": multi_plot_type_html,
                                    "multi": multi_layout,
                                    "case_sites": case_sites,
                                    "seasons": seasons,
                                    "non_seasons": non_seasons[web_data.plot_type],
                                    "run_info": run_info_html,
                                }

                                multimean = f"plot_page_multi_case_{var}_{season}_{ptype}_Mean.html"

                                tmpl = jinenv.get_template("template_multi_case.html")

                                rndr = tmpl.render(rend_kwarg_dict)

                                # Write HTML file:
                                with open(
                                    img_pages_dir / multimean, "w", encoding="utf-8"
                                ) as ofil:
                                    ofil.write(rndr)

                                # The plot type's index page lists every plot of
                                # that type, so it is written once, after the loop:
                                multi_mean_pages[ptype] = rend_kwarg_dict
                            # End if (first test case)
                        # End if (multi_case_plots)
                    # End if (multi_case)
                # End if (web_data.data_frame)
            # End for (web_data)

            # Each multi-case plot type's index page, written once:
            mean_diag_tmpl = jinenv.get_template("template_multi_case_mean_diag.html")
            for ptype, rend_kwarg_dict in multi_mean_pages.items():
                rend_kwarg_dict["enumerate"] = jinja_enumerate
                rend_kwarg_dict["list"] = jinja_list
                mean_ptype_file = (
                    main_site_img_path / f"multi_case_mean_diag_{ptype}.html"
                )
                with open(mean_ptype_file, "w", encoding="utf-8") as ofil:
                    ofil.write(mean_diag_tmpl.render(rend_kwarg_dict))
                # End with
            # End for

            # Also make sure CSS template files have been copied over:
            if not main_templates_path.is_dir():
                # If not, just grab the files from the first test case directory
                css_files_dir = self.__case_web_paths[case_names[-1]]["css_files_dir"]
                shutil.copytree(css_files_dir, main_templates_path)
            # End if
            if multi_case_plots:
                for key in multi_case_plots:
                    # Link the plot types that have multi-case plots:
                    if key not in multi_case_dict:
                        print(f"\t WARNING: unknown multi-case plot type '{key}'.")
                        continue
                    # End if
                    if multi_case_dict[key] not in multi_plot_html_info:
                        continue
                    # End if
                    mcase_plot = (
                        f"html_img/multi_case_mean_diag_{multi_case_dict[key]}.html"
                    )
                    multi_plots[multi_case_dict[key]] = mcase_plot
                # End for
            # End if
            main_title = site_info["multi_case_title"]
            main_tmpl = jinenv.get_template("template_multi_case_index.html")
            main_rndr = main_tmpl.render(
                title=main_title,
                case_sites=case_sites,
                base_name=data_name,
                baseline_yrs=baseline_yrs,
                multi_plots=multi_plots,
                run_info=run_info_html,
            )

            # Write multi-case main HTML file:
            outputfile = main_site_path / "index.html"
            with open(outputfile, "w", encoding="utf-8") as ofil:
                ofil.write(main_rndr)
            # End with
        # End if (multi case)

        # Notify user that script has finishedd:
        print("  ...Webpages have been generated successfully.")

    #########

    @staticmethod
    def _web_category(web_data, var_defaults_dict):
        """
        Return the website category for a plot.

        Uses the category passed to :meth:`add_website_data`, then the
        variable defaults file, then "No category yet".
        """
        if web_data.category:
            return web_data.category
        if web_data.name in var_defaults_dict:
            return var_defaults_dict[web_data.name].get("category", "No category yet")
        return "No category yet"

    def _create_modern_website(self):
        """
        Generate the single-page website ("website_style: modern").

        Every case website gets ``index.html``, ``app/`` (the viewer and
        its manifest), ``assets/`` (full-size plots, as in the classic
        site) and ``thumbs/``.  A multi-case run also gets a main website
        that holds every case and the multi-case plots in one viewer.
        """
        import shutil  # pylint: disable=import-outside-toplevel

        import adf_web_app  # pylint: disable=import-outside-toplevel

        print("\n  Generating Diagnostics webpages (modern website)...")

        # Titles and links for this model component (CAM or CLM):
        site_info = _SITE_INFO.get(self.model_component, _SITE_INFO["atm"])

        case_names = self.get_cam_info("cam_case_name", required=True)
        ts_yrs = self.ts_yrs
        climo_yrs = self.climo_yrs

        def case_years(idx):
            return _years_label(
                ts_yrs["syears"][idx],
                ts_yrs["eyears"][idx],
                climo_yrs["syears"][idx],
                climo_yrs["eyears"][idx],
            )

        if self.compare_obs:
            base = {"name": "Obs", "years": ""}
        else:
            base = {
                "name": self.get_baseline_info("cam_case_name", required=True),
                "years": _years_label(
                    ts_yrs["syear_baseline"],
                    ts_yrs["eyear_baseline"],
                    climo_yrs["syear_baseline"],
                    climo_yrs["eyear_baseline"],
                ),
            }
        # End if

        def new_run(site):
            if site == "multi-case":
                test = {"name": "All cases", "years": ""}
                order = self.__plot_type_multi
            elif site in case_names:
                idx = case_names.index(site)
                test = {"name": site, "years": case_years(idx)}
                order = self.__plot_type_order
            else:  # baseline case
                test = dict(base)
                order = self.__plot_type_order
            return {
                "id": site,
                "label": test["name"],
                "test": test,
                "base": base,
                "ptypes": [p for p in order if p != "Tables"],
                "plots": [],
                "tables": [],
                "run_info": "",
            }

        # The baseline's website directory is the first case's, so anything
        # registered under the baseline belongs to that case's site:
        def site_of(case):
            website_dir = self.__case_web_paths[case]["website_dir"]
            for name, paths in self.__case_web_paths.items():
                if paths["website_dir"] == website_dir:
                    return name
            return case

        runs = {}
        thumb_jobs = []
        var_defaults_dict = self.variable_defaults
        for web_data in self.__website_data:
            if web_data.data_frame:
                site = "multi-case" if self.num_cases > 1 else site_of(web_data.case)
                run = runs.setdefault(site, new_run(site))
                run["tables"].append(
                    adf_web_app.table_entry(
                        web_data.name, web_data.data, case=web_data.case
                    )
                )
                continue
            # End if
            if web_data.multi_plot_ext and self.num_cases > 1:
                # Multi-case map plots are registered under the first case
                # (the classic site needs that), but they belong on the main
                # website, in whose assets they are already saved:
                site = "multi-case"
                paths = self.__case_web_paths[site]
                asset_path = Path(web_data.data)
            else:
                site = site_of(web_data.case)
                paths = self.__case_web_paths[web_data.case]
                asset_path = Path(web_data.asset_path)
            # End if
            run = runs.setdefault(site, new_run(site))
            paths["assets_dir"].mkdir(parents=True, exist_ok=True)
            # Multi-case plots are saved straight into the main website's
            # assets, so only copy plots that are somewhere else:
            if Path(web_data.data).resolve() != asset_path.resolve():
                shutil.copy(web_data.data, asset_path)
            # End if
            thumb = adf_web_app.thumb_relpath(asset_path.name)
            thumb_jobs.append((asset_path, Path(paths["website_dir"]) / thumb))
            if web_data.plot_type not in run["ptypes"]:
                run["ptypes"].append(web_data.plot_type)
            entry = {
                "ptype": web_data.plot_type,
                "category": self._web_category(web_data, var_defaults_dict),
                "var": web_data.name,
                "season": web_data.season or "plot",
                "img": adf_web_app.relpath(asset_path, paths["website_dir"]),
                "thumb": thumb,
            }
            # A multi-case plot's other views (every case's field, every
            # case's difference), which Explorer can switch to:
            if web_data.multi_plot_ext:
                views = adf_web_app.stamp_views(asset_path, paths["website_dir"])
                if views:
                    entry["views"] = views
                # End if
            # End if
            run["plots"].append(entry)
        # End for

        failed = adf_web_app.make_thumbnails(thumb_jobs, self.num_procs)
        if failed:
            print(
                f"  WARNING: {len(failed)} thumbnail(s) could not be made;"
                " the website shows the full-size plot instead."
            )
            self.debug_log("Thumbnails not made for:\n  " + "\n  ".join(failed))
        # End if

        # Run info (config, conda env, git) as written by __init__:
        run_info_name = getattr(self, "run_info", "")
        for site, run in runs.items():
            md_file = Path(self.__case_web_paths[site]["website_dir"]) / run_info_name
            if run_info_name and md_file.is_file():
                with open(md_file, "r", encoding="utf-8") as mdfile:
                    run["run_info"] = markdown.markdown(mdfile.read())
            # End if
        # End for

        links = [{"name": n, "url": u} for n, u in self.external_package_links.items()]
        links += [{"name": "CESM", "url": "https://www.cesm.ucar.edu"}]
        links += [{"name": n, "url": u} for n, u in site_info["wg_links"]]
        links += [
            {"name": "ADF on GitHub", "url": "https://github.com/NCAR/ADF"},
            {"name": "Contact", "url": "https://github.com/NCAR/ADF/discussions"},
        ]

        # Vector plots (Wind_200hpa, ...) are related to their components:
        related = adf_web_app.related_from_defaults(var_defaults_dict)

        # Favourite plots ("fave_plots"), shown on each website's Top plots page:
        fave, problems = adf_web_app.fave_spec(self.get_basic_info("fave_plots"))
        for problem in problems:
            print(f"  WARNING: fave_plots: {problem}; skipped.")
        missing = adf_web_app.fave_unmatched(fave, list(runs.values()))
        if missing:
            print(
                "  WARNING: these fave_plots have no plots in this run: "
                + ", ".join(missing)
            )

        def manifest(run_list, title):
            return {
                "title": title,
                "seasons": ["ANN", "DJF", "MAM", "JJA", "SON"],
                "links": links,
                "related": related,
                "fave_plots": fave,
                "runs": run_list,
            }

        # One website per case (and one for multi-case plots):
        for site, run in runs.items():
            website_dir = self.__case_web_paths[site]["website_dir"]
            title = (
                site_info["multi_case_title"]
                if site == "multi-case"
                else site_info["main_title"]
            )
            adf_web_app.write_app(website_dir, manifest([run], title))
        # End for

        # Multi-case: one main website holding every case.  Each case's
        # website is copied into a sub-directory, as in the classic site:
        if self.num_cases > 1:
            main_dir = Path(self.__case_web_paths["multi-case"]["website_dir"])
            main_runs = [runs["multi-case"]] if "multi-case" in runs else []
            for site, run in runs.items():
                if site == "multi-case":
                    continue
                shutil.copytree(
                    self.__case_web_paths[site]["website_dir"],
                    main_dir / site,
                    dirs_exist_ok=True,
                )
                main_runs.append(adf_web_app.prefix_run(run, site))
            # End for
            adf_web_app.write_app(
                main_dir, manifest(main_runs, site_info["multi_case_title"])
            )
        # End if

        print("  ...Webpages have been generated successfully.")


# ++++++++++++++++++++
# End Class definition
# ++++++++++++++++++++
