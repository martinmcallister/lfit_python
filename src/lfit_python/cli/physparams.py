"""Compute physical system parameters from an lfit MCMC chain.

Usage: lfit-physparams chain_prod.h5 TWD E_TWD PERIOD E_PERIOD
"""

import argparse
import os
from functools import partial
from multiprocessing import Pool

import emcee
import h5py
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
from astropy import units
from astropy.table import Table
from tqdm import tqdm

from .. import DATA_DIR
from ..chains import flatchain, readchain_dask
from ..physical_params import solve
from ..plotting import thumbPlot


def main(argv=None):
    sns.set()
    parser = argparse.ArgumentParser(
        description="Calculate physical parameters from MCMC chain of LFIT parameters"
    )
    parser.add_argument("file", action="store", help="chain_prod file from mcmcfit run")
    parser.add_argument(
        "twd", action="store", type=float, help="white dwarf temperature (K)"
    )
    parser.add_argument("e_twd", action="store", type=float, help="error on wd temp")
    parser.add_argument("p", action="store", type=float, help="orbital period (days)")
    parser.add_argument("e_p", action="store", type=float, help="error on period")
    parser.add_argument(
        "--thin", "-t", type=int, help="amount to thin MCMC chain by", default=1
    )
    parser.add_argument(
        "--helium",
        "-e",
        action="store_true",
        help="use helium core models for WDs",
    )
    parser.add_argument(
        "--skip",
        "-s",
        type=int,
        help="number of steps to skip in MCMC chain",
        default=1,
    )
    parser.add_argument(
        "--nthreads", "-n", type=int, help="number of threads to run", default=6
    )
    parser.add_argument(
        "--dir",
        "-d",
        help="directory with WD models (default: the packaged copies)",
        default=None,
    )
    args = parser.parse_args(argv)
    fname = args.file
    thin = args.thin
    nthreads = args.nthreads
    skip = args.skip
    baseDir = args.dir

    if baseDir is None:
        print("Using the packaged WD model files")
        baseDir = DATA_DIR
    print("baseDir (must contain WD model directories): {}".format(baseDir))

    print("Reading chain file...")
    try:
        chain = readchain_dask(fname)
        nwalkers, nsteps, npars = chain.shape
        fchain = flatchain(chain, npars, nskip=skip, thin=thin)
        # grab param names from the file
        with open(fname, "r") as chain_file:
            nameList = chain_file.readline().strip().split(" ")[1:]
    except:
        reader = emcee.backends.HDFBackend(fname, read_only=True)
        fchain = reader.get_chain(discard=skip, thin=thin, flat=True)
        nwalkers, npars = reader.shape
        with h5py.File(fname, "r") as chain_file:
            nameList = list(chain_file["mcmc"].attrs["var_names"])
    print("Done!")

    # we need q, dphi, rw from the chain
    qVals = fchain[:, nameList.index("q_core")]
    dphiVals = fchain[:, nameList.index("dphi_core")]
    rwVals = fchain[:, nameList.index("rwd_core")]
    chainLength = len(qVals)
    print("The chain contains {} samples".format(chainLength))

    print("Means; ")
    print("  q: {:.3f}".format(np.mean(qVals)))
    print("  dphi: {:.3f}".format(np.mean(dphiVals)))
    print("  rwd: {:.3f}".format(np.mean(rwVals)))

    # white dwarf temp
    twdVals = (
        np.random.normal(loc=args.twd, scale=args.e_twd, size=chainLength) * units.K
    )

    # period
    pVals = np.random.normal(loc=args.p, scale=args.e_p, size=chainLength) * units.d

    # loop over the MCMC chain, calculating system parameters as we go

    # table for results
    results = Table(
        names=("q", "Mw", "Rw", "logg", "Mr", "Rr", "a", "Kw", "Kr", "incl")
    )
    # need to be a little careful about astropy versions here, since only
    # versions >=1.0 allow quantities in tables
    # function below extracts value from quantity and floats alike
    getval = lambda el: getattr(el, "value", el)

    print("Getting solutions for each step of the MCMC chain...")
    psolve = partial(solve, baseDir=baseDir, helium=args.helium)
    data = zip(qVals, dphiVals, rwVals, twdVals, pVals)
    with Pool(processes=args.nthreads) as pool:
        solvedParams = []
        for result in tqdm(pool.imap(psolve, data), total=len(qVals)):
            solvedParams.append(result)

    print("Writing out results...")
    # loop over these results and put all the solutions in our results table
    for thisResult in tqdm(solvedParams):
        if thisResult is not None:
            results.add_row(thisResult)

    print(
        "Found solutions for %d percent of samples in MCMC chain"
        % (100 * float(len(results)) / float(chainLength))
    )
    results.write("physicalparams.log", format="ascii", overwrite=True)

    data = results.to_pandas()

    with open("physicalparams_summary.log", "w") as f:
        for p, m, s in zip(data.columns, data.mean(), data.std()):
            f.write("{:>5s}: {:.5f} +/- {:.5f}\n".format(p, m, s))
            print("{:>5s}: {:.5f} +/- {:.5f}".format(p, m, s))

    fig = thumbPlot(data, data.columns)
    plt.savefig("physicalParams_corners.png")


if __name__ == "__main__":
    main()
