"""
Run the MCMC fit. Requires the input file, and the data files defined in it:

    lfit-mcmcfit mcmc_input.dat
"""

import argparse
import os
import sys
from pprint import pprint
from shutil import rmtree

import configobj
import h5py
import numpy as np

from ..cv_model import construct_model
from ..likelihood import ln_like, ln_prior, ln_prob, model_pool, worker_ln_prob
from ..plotting import nxdraw, plot_model
from ..sampling import run_emcee
from ..summary import fit_summary

CHAIN_FNAME = "chain_prod.h5"


def main(argv=None):
    # Set up the parser.
    parser = argparse.ArgumentParser(
        description="""Execute an MCMC fit to a dataset."""
    )

    parser.add_argument(
        "input",
        help="The filename for the MCMC parameters' input file.",
        type=str,
    )

    parser.add_argument(
        "--debug", help="Enable the debugging flag in the model", action="store_true"
    )

    parser.add_argument(
        "--quiet", help="Do not plot the initial conditions", action="store_true"
    )

    parser.add_argument(
        "-e", "--extend", help="extend a previous chain", action="store_true"
    )

    parser.add_argument(
        "-a",
        "--alt_moves",
        help="use alternative (differential evolution) moves",
        action="store_true",
    )

    args = parser.parse_args(argv)
    input_fname = args.input

    if args.debug:
        if os.path.isdir("DEBUGGING"):
            rmtree("DEBUGGING")

    # Build the model from the input file
    model = construct_model(input_fname, debug=args.debug)

    print("\nStructure:")
    pprint(model.structure)

    input_dict = configobj.ConfigObj(input_fname)

    # Read in information about mcmc
    nburn = int(input_dict["nburn"])
    nprod = int(input_dict["nprod"])
    nthreads = int(input_dict["nthread"])
    nwalkers = int(input_dict["nwalkers"])
    scatter_1 = float(input_dict["first_scatter"])
    scatter_2 = float(input_dict["second_scatter"])
    to_fit = int(input_dict["fit"])
    double_burnin = bool(int(input_dict["double_burnin"]))
    comp_scat = bool(int(input_dict["comp_scat"]))

    # Work out how many degrees of freedom we have in the model
    # How many data points do we have?
    dof = np.sum([ecl.lc.n_data for ecl in model.search_node_type("Eclipse")])
    # Subtract a DoF for each variable
    dof -= len(model.dynasty_par_names)
    # Subtract one DoF for the fit
    dof -= 1
    dof = int(dof)

    print(
        "\n\nInitial guess has a chisq of {:.3f} ({:d} D.o.F.).".format(
            model.chisq(), dof
        )
    )
    print("\nFrom the wrapper functions with the above parameters, we get;")
    pars = model.dynasty_par_vals
    print("a ln_prior of {:.3f}".format(ln_prior(pars, model)))
    print("a ln_like of {:.3f}".format(ln_like(pars, model)))
    print("a ln_prob of {:.3f}".format(ln_prob(pars, model)))
    print()
    if np.isinf(ln_prior(pars, model)):
        print("ERROR: Starting position violates priors!")
        print("Offending parameters are:")

        parameters, names = model.__get_descendant_params__()
        for par, name in zip(parameters, names):
            print("{:>15s}_{:<5s}: Valid?: {}".format(par.name, name, par.isValid))

            if not par.isValid:
                print("  -> {}_{}".format(par.name, name))

        print("If all params are valid; they may lead to invalid combinations.")
        print("Check the ln_prior methods of SimpleEclipse and ComplexEclipse")
        sys.exit(1)

    # If we're not running the fit, plot our stuff.
    if not args.quiet:
        nxdraw(model)
        plot_model(model, True, save=True, figsize=(11, 8), save_dir="Initial_figs/")
    if not to_fit:
        return

    # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # #
    #  MCMC Chain sampler, handled by emcee.                      #
    #  The below plugs the above into emcee's relevant functions  #
    # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # # #

    # How many parameters do I have to deal with?
    npars = len(model.dynasty_par_vals)

    print("\n\nThe MCMC has {:d} variables and {:d} walkers".format(npars, nwalkers))
    print("(It should have at least 2*npars, {:d} walkers)".format(2 * npars))
    if nwalkers < 2 * npars:
        sys.exit(1)

    # p_0 is the initial position vector of the MCMC walker
    p_0 = model.dynasty_par_vals

    # Run MCMC. Each process keeps its own copy of the model, so only walker
    # positions are sent to the workers: see the notes in likelihood.py
    with model_pool(nthreads, model) as pool:
        run_emcee(
            model,
            p_0,
            nwalkers,
            nburn,
            nprod,
            scatter_1,
            scatter_2,
            # If comp_scat is asked for, each parameter is scattered by a
            # different amount.
            per_parameter_scatter=comp_scat,
            double_burnin=double_burnin,
            pool=pool,
            alt_moves=args.alt_moves,
            extend=args.extend,
            chain_fname=CHAIN_FNAME,
            log_prob_fn=worker_ln_prob,
            log_prob_args=(),
        )
        # add parnames to chain file
        with h5py.File(CHAIN_FNAME, "r+") as f:
            f["mcmc"].attrs["var_names"] = model.dynasty_par_names
        fit_summary(CHAIN_FNAME, input_fname, automated=True)


if __name__ == "__main__":
    main()
