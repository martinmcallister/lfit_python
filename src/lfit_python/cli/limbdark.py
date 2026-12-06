"""Interactively compute WD limb darkening coefficients (Gianninas et al. 2013).

Usage: lfit-limbdark [LOGG E_LOGG TEFF E_TEFF]
"""

import argparse

import numpy as np

from ..limbdark import ld


def main(argv=None):
    parser = argparse.ArgumentParser(
        description="WD limb darkening coefficients in ugriz (Gianninas et al. 2013). "
        "Prompts for any values not given."
    )
    parser.add_argument("logg", type=float, nargs="?", help="log g")
    parser.add_argument("e_logg", type=float, nargs="?", help="error on log g")
    parser.add_argument("teff", type=float, nargs="?", help="effective temperature (K)")
    parser.add_argument("e_teff", type=float, nargs="?", help="error on temperature")
    args = parser.parse_args(argv)

    if args.logg is None or args.e_logg is None:
        args.logg, args.e_logg = map(float, input("> Give log g and error: ").split())
    if args.teff is None or args.e_teff is None:
        args.teff, args.e_teff = map(
            float, input("> Give eff. temp. and error: ").split()
        )
    logg, gerr, teff, terr = args.logg, args.e_logg, args.teff, args.e_teff

    gvals = np.random.normal(loc=logg, scale=gerr, size=100)
    tvals = np.random.normal(loc=teff, scale=terr, size=100)

    # ldvals = []
    # for g,t in zip(gvals,tvals):
    #    ldvals.extend( ld('i',g,t) )
    print("-------------------")
    for band in ["u", "g", "r", "i", "z"]:
        ldvals = [ld(band, g, t) for g, t in zip(gvals, tvals)]
        print(
            "%s band LD coeff = %f +/- %f" % (band, np.median(ldvals), np.std(ldvals))
        )

        ldvals = [ld(band, g, t, law="quad") for g, t in zip(gvals, tvals)]
        # unpack list of tuples into two lists
        a, b = list(
            zip(*ldvals)
        )  # use splat operator to expand list into positional arguments
        print("%s band quad coeff a = %f +/- %f" % (band, np.median(a), np.std(a)))
        print("%s band quad coeff b = %f +/- %f" % (band, np.median(b), np.std(b)))

        ldvals = [ld(band, g, t, law="sqr") for g, t in zip(gvals, tvals)]
        # unpack list of tuples into two lists
        a, b = list(
            zip(*ldvals)
        )  # use splat operator to expand list into positional arguments
        print("%s band sqr coeff d = %f +/- %f" % (band, np.median(a), np.std(a)))
        print("%s band sqr coeff f = %f +/- %f" % (band, np.median(b), np.std(b)))
        print("-------------------")


if __name__ == "__main__":
    main()
