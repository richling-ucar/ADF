#!/usr/bin/env python
"""
Make the modern ADF website for runs that already have a classic website.

Reads the plots and tables out of an existing ADF ``website`` (or
multi-case ``main_website``) folder and writes the single-page site next
to them.  No model data and no ADF run are needed, only the website folder.

Websites that ADF itself wrote with ``website_style: modern`` are skipped:
they already are the new website, and their manifest holds more than the
pages do, so rebuilding them would lose information.

Examples::

    # one website, in place (the classic home page is kept as index_classic.html)
    ./run_adf_web.py /path/to/diag-plot/<run>/website

    # every website under a folder, written to copies instead
    ./run_adf_web.py /path/to/adf-output --out /path/to/new-sites

    # see what would be done
    ./run_adf_web.py /path/to/adf-output --dry-run
"""

import argparse
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "lib"))

import adf_web_rebuild  # noqa: E402  pylint: disable=wrong-import-position


def _parse_args(argv):
    parser = argparse.ArgumentParser(
        description="Make the modern ADF website from existing ADF websites.",
    )
    parser.add_argument(
        "paths",
        nargs="+",
        help="website or main_website folders, or folders to search for them",
    )
    parser.add_argument(
        "--out",
        help="copy each website into this folder and build there, leaving the original untouched",
    )
    parser.add_argument(
        "--num-procs",
        type=int,
        default=4,
        help="processes used to make thumbnails (default 4)",
    )
    parser.add_argument(
        "--no-thumbs",
        action="store_true",
        help="skip thumbnails; galleries then load the full-size plots",
    )
    parser.add_argument(
        "--defaults",
        help="variable-defaults YAML whose vector pairs link vector plots to their"
        " components (default: lib/adf_variable_defaults.yaml)",
    )
    parser.add_argument(
        "--config",
        help="ADF config file to read fave_plots (the Top plots page) from"
        " (default: the config file each run recorded in its run info)",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="list the websites and what they hold, write nothing",
    )
    return parser.parse_args(argv)


def _out_name(site):
    """Folder name for a copied website: the ADF run folder above it."""
    return site.parent.name or site.name


def main(argv=None):
    """Run the tool; returns the process exit code."""
    args = _parse_args(argv)
    sites = []
    for path in args.paths:
        if not Path(path).exists():
            print(f"ERROR: {path} does not exist.")
            return 1
        found = adf_web_rebuild.find_websites(path)
        if not found:
            print(f"WARNING: no ADF website found under {path}")
        sites += found
    if not sites:
        return 1

    failures = skipped = 0
    for site in sites:
        print(f"\n{site}")
        if adf_web_rebuild.built_by_adf(site):
            print(
                "  skipped: ADF already wrote this website in the new style"
                " (website_style: modern); open its index.html as it is."
            )
            skipped += 1
            continue
        if args.dry_run:
            subs = adf_web_rebuild.case_sites(site)
            for sub in [site] + subs:
                run = adf_web_rebuild.read_site(sub)
                print(
                    f"  {run['label']}: {len(run['plots'])} plots,"
                    f" {len(run['ptypes'])} plot types, {len(run['tables'])} tables"
                )
            continue
        target = site
        if args.out:
            # A main_website whose case websites sit beside it (not inside)
            # is copied with them, keeping the layout, so its links still work.
            outside = [
                sub
                for sub in adf_web_rebuild.case_sites(site)
                if site not in sub.parents
            ]
            if outside:
                root = Path(args.out).resolve() / site.parent.name
                target = root / site.name
                for sub in outside:
                    dest = root / sub.parent.name / sub.name
                    print(f"  copying case website to {dest}")
                    shutil.copytree(sub, dest, dirs_exist_ok=True)
            else:
                target = Path(args.out).resolve() / _out_name(site)
            print(f"  copying to {target}")
            shutil.copytree(site, target, dirs_exist_ok=True)
        try:
            adf_web_rebuild.build(
                target,
                num_procs=args.num_procs,
                thumbnails=not args.no_thumbs,
                defaults_file=args.defaults,
                config_file=args.config,
            )
            print(f"  wrote {target / 'index.html'}")
        except Exception as err:  # pylint: disable=broad-exception-caught
            # One unreadable website should not stop the others.
            print(f"  ERROR: {type(err).__name__}: {err}")
            failures += 1
    note = f", {skipped} skipped (already new style)" if skipped else ""
    if args.dry_run:
        print(f"\nDone: {len(sites)} website(s) checked{note}, nothing written.")
    else:
        built = len(sites) - failures - skipped
        print(f"\nDone: {built} of {len(sites)} website(s) built{note}.")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
