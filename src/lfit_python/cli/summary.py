"""Summarise an lfit MCMC chain: before/after lightcurves, corner plots and
the likelihood evolution.

Usage: lfit-summary chain_prod.h5 mcmc_input.dat [--figsize one-column]
"""

import argparse

from ..plotting import FIGSIZES, parse_figsize
from ..summary import fit_summary


def _figsize_arg(value):
    try:
        return parse_figsize(value)
    except ValueError as err:
        raise argparse.ArgumentTypeError(str(err)) from None


def main(argv=None):
    # CLI Arguments
    parser = argparse.ArgumentParser(
        description="""Takes a chain file and the input file that created it, and
        summarises the results.
        Plots the before and after lightcurves, and the corner plot of each eclipse.
        Plots the likelihood evolution."""
    )

    parser.add_argument(
        "chain_fname",
        help="The filename for the MCMC chain",
        type=str,
    )
    parser.add_argument(
        "input_fname",
        help="The input command file for the MCMC chain",
        type=str,
    )
    parser.add_argument(
        "--nskip",
        help="How many steps to cut off the front of the MCMC chain",
        type=int,
        default=0,
    )
    parser.add_argument(
        "--thin",
        help="I will only take every Nth step of the chain",
        type=int,
        default=1,
    )
    parser.add_argument(
        "--quiet",
        dest="quiet",
        action="store_true",
        help="If I'm being quiet, no figure will be shown, only saved to file.",
    )
    parser.add_argument(
        "--no-corners",
        dest="corners",
        action="store_false",
        help="Do not create the corner plots",
    )
    parser.add_argument(
        "--figsize",
        type=_figsize_arg,
        default="two-column",
        help="Size of the lightcurve figures: {} or WIDTH,HEIGHT in inches "
        "(default: two-column)".format(
            ", ".join("{} ({:g}x{:g})".format(k, *v) for k, v in FIGSIZES.items())
        ),
    )

    args = parser.parse_args(argv)

    chain_fname = args.chain_fname
    input_fname = args.input_fname

    nskip = args.nskip
    thin = args.thin

    automated = bool(args.quiet)
    corners = args.corners

    fit_summary(
        chain_fname,
        input_fname,
        nskip,
        thin,
        automated=automated,
        corners=corners,
        figsize=args.figsize,
    )


if __name__ == "__main__":
    main()
