"""Fit white dwarf model atmosphere fluxes to the WD fluxes from an lfit chain.

Usage: lfit-wdparams wdinput.dat
"""

import argparse
import multiprocessing as mp

import configobj
import emcee
import h5py
import matplotlib.pyplot as plt
import numpy as np
from astropy.stats import sigma_clipped_stats

from ..chains import flatchain, read_chain
from ..model import Param
from ..plotting import thumbPlot
from ..wdparams import Flux, PhotometricSystem, WDModel, ln_prob, plotFluxes


def main(argv=None):
    parser = argparse.ArgumentParser(description="Fit WD Fluxes")
    parser.add_argument("file", action="store", help="input file")
    args = parser.parse_args(argv)

    LOGFILE = open("WDPARAMS.LOGS", "w")

    # Use parseInput function to read data from input file
    input_dict = configobj.ConfigObj(args.file)

    # Read information about mcmc, priors, neclipses, sys err
    nburn = int(input_dict["nburn"])
    nprod = int(input_dict["nprod"])
    nthread = int(input_dict["nthread"])
    nwalkers = int(input_dict["nwalkers"])
    scatter = float(input_dict["scatter"])
    thin = int(input_dict.get("thin", 1))
    skip = int(input_dict.get("skip", 0))
    toFit = int(input_dict["fit"])

    # Grab the variables
    teff = Param.fromString("teff", input_dict["teff"])
    logg = Param.fromString("logg", input_dict["logg"])
    plax = Param.fromString("plax", input_dict["plax"])
    ebv = Param.fromString("ebv", input_dict["ebv"])
    syserr = float(input_dict["syserr"])
    chain_file = input_dict.get("chain", None)

    # Logging
    LOGFILE.write("Fitting White Dwarf fluxes to model cooling tracks...\n")
    LOGFILE.write("Running fit from the following input file:\n")
    LOGFILE.write("#################################\n\n")
    LOGFILE.write(open(args.file, "r").read())
    LOGFILE.write("#################################\n\n")
    LOGFILE.write("Setting up fluxes...\n\n")

    # # # # # # # # # # # #
    # Load in chain file  #
    # # # # # # # # # # # #
    if chain_file is None:
        colKeys = []
        fluxes = []
    else:
        print("Reading in the chain file,", chain_file)
        colKeys, chain = read_chain(chain_file)
        print("Done!")

        # Extract the fluxes from the chain file, and create a list of Fux objects from that
        chain_bands = [
            key.lower().replace("wdflux_", "")
            for key in colKeys
            if "wdflux" in key.lower()
        ]
        print("I found the following bands in the chain file:")
        systems = input_dict["photometric_systems"]
        for band in chain_bands:
            print("\t{} ({})".format(band, systems.get(band, None)))
        print("\n\n\n")

        fluxes = []
        for band in chain_bands:
            # TODO: Add KG5 fluxes.
            if band == "kg5":
                LOGFILE.write("KG5 BANDS ARE CURRENTLY UNUSED. SKIPPING")
                print("KG5 BANDS ARE CURRENTLY UNUSED. SKIPPING")
                continue
            else:
                key = f"wdFlux_{band}"
                if band not in systems:
                    msg = f"No photometric system for {band}, skipping"
                    LOGFILE.write(msg + "\n")
                    print(msg)
                    continue

                system = PhotometricSystem(systems[band])
                # skip and thin the chain if requested

                mean, _, std = sigma_clipped_stats(chain[key][skip::thin])
                flx = Flux(mean, std, system, band, syserr=syserr)
                print(f"{band} = {flx}")
                LOGFILE.write(f"{band} = {flx}")
                fluxes.append(flx)

    while True:
        print("Would you like to add another flux?")
        cont = input("y/n: ")
        if cont.lower() == "y":
            print("Enter a band:")
            band = input("> ")
            print("Enter a photometric system:")
            system = input("> ")
            print("Enter a Flux, in mJy")
            flx = input("> ")
            print("Enter an error on flux, mJy")
            fle = input("> ")

            flx = float(flx)
            fle = float(fle)
            system = PhotometricSystem(system)

            flux = Flux(flx, fle, system, band, syserr=syserr)
            fluxes.append(flux)
        else:
            print("Done!")
            break

    # Create the model object
    myModel = WDModel(teff, logg, plax, ebv, fluxes)
    npars = myModel.npars

    if toFit:
        guessP = np.array(myModel)
        nameList = ["Teff", "log_g", "Parallax", "E(B-V)"]

        # mp.set_start_method("spawn")
        pool = mp.Pool(nthread)
        p0 = np.array(emcee.utils.sample_ball(guessP, scatter * guessP, size=nwalkers))

        backend = emcee.backends.HDFBackend("chain_wd.h5")

        sampler = emcee.EnsembleSampler(
            nwalkers,
            npars,
            ln_prob,
            args=(myModel,),
            pool=pool,
            backend=backend,
        )

        # burnIn
        print("\n\nExecuting the burn-in phase...")
        state = sampler.run_mcmc(p0, nburn, store=False, progress=True)
        skip_initial_state_check = False
        sampler.reset()

        # production
        sampler.reset()
        sampler.run_mcmc(
            state,
            nprod,
            store=True,
            progress=True,
            skip_initial_state_check=skip_initial_state_check,
        )
        pos = sampler.get_last_sample()
        col_names = "walker_no " + " ".join(nameList) + " ln_prob"
        with h5py.File("chain_wd.h5", "r+") as f:
            f["mcmc"].attrs["var_names"] = nameList

        # Collect results from all walkers
        colKeys, df = read_chain("chain_wd.h5")
        fchain = flatchain(sampler.chain, npars, thin=thin)

        # Plot the likelihoods
        likes = sampler.get_log_prob(flat=False).T

        # Plot the mean likelihood evolution
        like_mu = np.mean(likes, axis=0)
        like_std = np.std(likes, axis=0)
        steps = np.arange(likes.shape[1])
        std = np.std(likes)

        # Make the likelihood plot
        fig, ax = plt.subplots(figsize=(11, 8))
        ax.fill_between(
            steps, like_mu - like_std, like_mu + like_std, color="red", alpha=0.4
        )
        ax.plot(steps, like_mu, color="green")

        ax.set_xlabel("Step")
        ax.set_ylabel("ln_prob")

        plt.tight_layout()
        plt.savefig("wdparams_likelihoods.pdf")
        plt.close("all")

        bestPars = []
        print(fchain.shape)
        for i in range(npars):
            par = fchain[:, i]
            lolim, best, uplim = np.percentile(par, [16, 50, 84])
            myModel[i] = best

            print("%s = %f +%f -%f" % (nameList[i], best, uplim - best, best - lolim))
            bestPars.append(best)
        print("Creating corner plots...")
        fig = thumbPlot(fchain, nameList)
        fig.savefig("wdparams_cornerPlot.pdf")
        plt.close("all")
    else:
        bestPars = [par for par in myModel]

    print("Done!")
    print("Chisq = {:.3f}".format(myModel.chisq()))
    # Plot measured and model colors and fluxes
    plotFluxes(myModel)
    print("Model: {}".format(myModel))
    LOGFILE.close()


if __name__ == "__main__":
    main()
