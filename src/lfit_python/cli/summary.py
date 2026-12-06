"""Summarise an lfit MCMC chain: before/after lightcurves, corner plots and
the likelihood evolution.

Usage: lfit-summary chain_prod.h5 mcmc_input.dat
"""

import argparse

from ..summary import fit_summary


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
    )


if __name__ == "__main__":
    main()
