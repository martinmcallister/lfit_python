"""Summarise the result of an lfit MCMC run."""

import os
import warnings

import configobj
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from .chains import read_chain
from .cv_model import construct_model
from .likelihood import ln_like, ln_prior, ln_prob
from .plotting import plot_model, thumbPlot


def _skip_and_thin_walkers(df, colKeys, nskip, thin, automated):
    """Plot the likelihood evolution of an emcee chain, then drop the first
    ``nskip`` steps and keep every ``thin``-th step. If not ``automated``,
    asks the user to confirm ``nskip`` and ``thin``."""
    nwalkers = df["walker_no"].max() + 1
    df["step"] = df.index // nwalkers
    nsteps = df["step"].max() + 1

    print(
        "The chain file actually contains {} walkers, over {} steps.".format(
            nwalkers, nsteps
        )
    )

    # Plot an image of the walker likelihoods over time.

    print("Reading in the chain file for likelihoods...")
    walker_likes = df["ln_prob"]

    # Get a numpy array of likelihoods, shaped (nwalkers, nprod).
    walker_likes = np.asarray(
        [walker_likes.loc[df["walker_no"] == i] for i in range(nwalkers)]
    )

    # Plot the mean likelihood evolution
    std = np.std(walker_likes, axis=0)
    likes = np.mean(walker_likes, axis=0)

    steps = np.asarray(df["step"].loc[df["walker_no"] == 1])

    likes = likes[nskip::thin]
    std = std[nskip::thin]
    steps = steps[nskip::thin]

    # Make the likelihood plot
    fig, ax = plt.subplots(figsize=(11, 8))
    ax.fill_between(steps, likes - std, likes + std, color="red", alpha=0.4)
    ax.plot(steps, likes, color="green")

    ax.set_xlabel("Step")
    ax.set_ylabel("ln_prob")

    plt.tight_layout()

    oname = "Final_figs/ln_prob.pdf"

    plt.savefig(oname)
    print("Saved to {}".format(oname))
    if automated:
        plt.close()
    else:
        plt.show(block=False)

    # Check that the user is sure about not thinning or skipping, in light of the chain size.
    if not automated:
        if nskip == 0:
            nskip = input(
                "You opted not to skip any data, are you still sure? (default 0)\n-> nskip: "
            )
            try:
                nskip = int(nskip)
            except ValueError:
                nskip = 0
    data = df.loc[df["step"] >= nskip]
    print("First step is {}".format(steps.min()))
    ax.set_xlim(left=nskip + steps.min(), right=steps.max())
    fig.canvas.draw_idle()

    if not automated:
        if thin == 1:
            print("Thinning omits every Nth step of the chain.")
            thin = input(
                "You opted not to thin the data, are you sure? (defaults to no thinning)\n-> thin: "
            )
            try:
                thin = int(thin)
            except ValueError:
                thin = 1
    if thin > 1:
        data = data.loc[data.step % thin == 0]

    nwalkers = len(np.unique(data["walker_no"]))
    nsteps = len(np.unique(data["step"]))
    npars = len(colKeys)
    print(
        "After thinning and skipping: {} walkers, {} steps, {} params".format(
            nwalkers, nsteps, npars
        )
    )
    plt.close()
    return data


def fit_summary(
    chain_fname,
    input_fname,
    nskip=0,
    thin=1,
    automated=False,
    corners=True,
):
    """Takes the chain file made by mcmcfit.py and summarises the initial
    and final conditions. Uses the input filename normally supplied to
    mcmcfit.py to accurately reconstruct the model.

    Inputs:
    -------
      chain_fname: str
        The chain file to be read in: an emcee or pocoMC HDF5 chain, or an
        old-style chain_prod.txt that tracks which walker is doing what.
      input_fname: str
        The input file normally supplied to mcmcfit.py.
      nskip: int
        This many steps will be stripped from the front of the chain
      thin: int
        Only every 'thin'-th step will be used.
      automated: bool
        If this is True, no figures will actually show, and will only be
        saved to file.
      corners: bool
        If this is True, create and save corner plots of each eclipse's params
    """

    # Retrieve some info from the input dict.
    input_dict = configobj.ConfigObj(input_fname)

    nsteps = int(input_dict["nprod"])
    nwalkers = int(input_dict["nwalkers"])

    # Read in the data
    print("Reading in the data...")
    colKeys, df = read_chain(chain_fname)

    print("Done!\nData shape: {}".format(df.shape))
    print(
        "Expected a shape (nwalkers, nprod, npars+2): ({}, {}, {})".format(
            nwalkers, nsteps, len(colKeys) + 2
        )
    )

    # Create the Final_figs and Initial_figs directories.
    if not os.path.isdir("Final_figs"):
        os.mkdir("Final_figs")
    if not os.path.isdir("Initial_figs"):
        os.mkdir("Initial_figs")

    if "walker_no" in df.columns:
        data = _skip_and_thin_walkers(df, colKeys, nskip, thin, automated)
    else:
        # e.g. pocoMC: the chain is already independent posterior samples,
        # with no walkers or steps to skip or thin.
        print("Chain has no walkers or steps; using all samples.")
        data = df

    # Analyse the chain. Take the mean as the result, and 2 sigma as the error
    result = pd.DataFrame()
    result["median"] = data.quantile(0.50)
    result["84th percentile"] = data.quantile(0.84)
    result["16th percentile"] = data.quantile(0.16)

    # report. While we're doing that, make a dict of the values we want to assign
    # to the new version of the model.
    print("Result of the chain:")
    with pd.option_context("display.max_rows", None, "display.max_columns", None):
        print(result)
    modparams = result.loc[colKeys, :]
    modparams.to_csv("modparams.csv", header=True)

    # # # # # # # # # # # # # # # # # # # # # # # #
    # Use the input file to reconstruct the model #
    # # # # # # # # # # # # # # # # # # # # # # # #

    model = construct_model(input_fname)
    parDict = {k: v for k, v in result["median"].to_dict().items() if k in colKeys}

    # We want to know where we started, so we can evaluate improvements.
    # Wok out how many degrees of freedom we have in the model
    eclipses = model.search_node_type("Eclipse")
    # How many data points do we have?
    dof = np.sum([ecl.lc.x.size for ecl in eclipses])
    # Subtract a DoF for each variable
    dof -= len(model.dynasty_par_vals)
    # Subtract one DoF for the fit
    dof -= 1

    model_preport = "The following is the result of the MCMC fit running in:\n"
    model_preport += "  Machine name: {}\n  Directory: {}\n".format(
        os.uname().nodename, os.getcwd()
    )
    model_preport += "\n\nInitial guess has a chisq of {:.3f} ({:d} D.o.F.).\n".format(
        model.chisq(), dof
    )
    model_preport += "\nEvaluating the model, we get;\n"
    model_preport += "a ln_prior of {:.3f}\n".format(
        ln_prior(model.dynasty_par_vals, model)
    )
    model_preport += "a ln_like of {:.3f}\n".format(
        ln_like(model.dynasty_par_vals, model)
    )
    model_preport += "a ln_prob of {:.3f}\n".format(
        ln_prob(model.dynasty_par_vals, model)
    )
    print(model_preport)

    if not automated:
        print("Initial conditions being plotted now...")

    plot_model(
        model, not automated, save=True, figsize=(11, 8), save_dir="Initial_figs/"
    )

    # # # # # # # # # # # # # # # # #
    # The model is now fully built. #
    # # # # # # # # # # # # # # # # #

    model.dynasty_par_dict = parDict

    model_report = ""
    model_report += "\n\nMCMC result has a chisq of {:.3f} ({:d} D.o.F.).\n".format(
        model.chisq(), dof
    )
    model_report += "\nEvaluating the model, we get;\n"
    model_report += "a ln_prior of {:.3f}\n".format(
        ln_prior(model.dynasty_par_vals, model)
    )
    model_report += "a ln_like of {:.3f}\n".format(
        ln_like(model.dynasty_par_vals, model)
    )
    model_report += "a ln_prob of {:.3f}\n".format(
        ln_prob(model.dynasty_par_vals, model)
    )
    model_report += "\n\nThe final fits of this chain are attached below.\n\n"

    if not automated:
        print("Final conditions being plotted now...")
        input("> ")

    plot_model(model, not automated, save=True, figsize=(11, 8), save_dir="Final_figs/")

    if corners:
        # Corner plots. Collect the eclipses.
        eclipses = model.search_node_type("Eclipse")
        for eclipse in eclipses:
            # Get the par names from the eclipse.
            print("Doing the corner plot for eclipse {}".format(eclipse))

            # Sometimes, the walkers can fall into a phi0 == 0.0. When this happens,
            # the thumbplot gets confused and dies, since there's no range.
            # This parameter it typically only important if something goes badly
            # wrong anyway, so if it gets stuck here, just filter it out.

            # Eclipse-level variables
            par_labels = [
                "{}_{}".format(par, eclipse.label) for par in eclipse.node_par_names
            ]

            # Get the par names from the band
            band = eclipse.parent
            par_labels += [
                "{}_{}".format(par, band.label) for par in band.node_par_names
            ]

            # get the par names from the core part of the model
            my_model = band.parent
            par_labels += [
                "{}_{}".format(par, my_model.label) for par in my_model.node_par_names
            ]

            # Only plot parameters that are in the chain file.
            par_labels = list(set(par_labels).intersection(colKeys))
            print("\nMy corner plot labels are:")
            print(par_labels)

            # Get the indexes in the chain file, and gather those columns
            chain_slice = np.asarray(data[par_labels])
            print("chain_slice has the shape:", chain_slice.shape)

            # If I've nothing to plot, continue to the next thing.
            if par_labels == []:
                continue

            # skip immobile pars (with warning)
            dev = np.std(chain_slice, axis=0)
            if any(dev == 0):
                stationary_mask = np.where(dev == 0)[0]
                bad_params = ", ".join([par_labels[i] for i in stationary_mask])
                warnings.warn(f"chains for {bad_params} are stationary")
                dev[stationary_mask] = np.nan
                chain_slice = chain_slice[:, ~np.isnan(dev)]
                par_labels = [p for p, d in zip(par_labels, dev) if not np.isnan(d)]

            print(
                "\nAfter checking for immobile variables, my corner plot labels are:~"
            )
            print(par_labels)
            print("chain_slice has the shape:", chain_slice.shape)
            print("Par_labels has the shape: ", len(par_labels))

            fig = thumbPlot(chain_slice, par_labels)
            fname = os.path.split(eclipse.lc.fname)[1]
            fname = os.path.splitext(fname)[0]
            oname = "Final_figs/" + fname + "_corners.pdf"
            print("Saving to {}...".format(oname))
            plt.savefig(oname)
            plt.close("all")

            del chain_slice
            try:
                del fig
            except NameError:
                pass
