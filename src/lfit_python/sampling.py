"""
Helper functions for the MCMC nuts and bolts: starting walkers, running the
emcee sampler, and convergence diagnostics.
"""

import emcee
import numpy as np

# lightweight progress bar
from tqdm import tqdm

from .likelihood import ln_prior, ln_prob
from .model import extract_par_and_key

TINY = -np.inf

# Relative scatter applied to each kind of parameter when starting walkers
# with ``per_parameter=True`` (the ``comp_scat`` option in the input file).
SCATTER_FACTORS = {
    "ln_ampin_gp": 5.0,
    "ln_ampout_gp": 5.0,
    "tau_gp": 5.0,
    "q": 1,
    "rwd": 1,
    "dphi": 0.2,
    "dFlux": 1,
    "sFlux": 1,
    "wdFlux": 1,
    "rsFlux": 1,
    "rdisc": 1,
    "ulimb": 1e-6,
    "scale": 1,
    "fis": 1,
    "dexp": 1,
    "phi0": 1,
    "az": 1,
    "exp1": 1,
    "exp2": 1,
    "yaw": 1,
    "tilt": 1,
}

# Parameters that are naturally close to zero are scattered by a fixed amount,
# ``scatter * scale``, instead of a fraction of their value (which would give
# no scatter at all for a starting value of 0). E.g. a scatter of 0.1 spreads
# az and yaw by 10 degrees and phi0 by 0.001 in phase.
ABSOLUTE_SCATTER_SCALES = {
    "az": 100.0,
    "yaw": 100.0,
    "phi0": 0.01,
}


def fracWithin(pdf, val):
    return pdf[pdf >= val].sum()


def initialise_walkers(p, scatter, nwalkers, ln_prob, model):
    """Start ``nwalkers`` walkers in a ball around ``p``.

    ``scatter`` is the standard deviation of the ball for each parameter
    (see ``walker_scatter``). Walkers where ``ln_prob(walker, model)`` is not
    finite are moved near randomly chosen valid walkers until all are valid.
    """
    print("\n\nInitialising walkers")

    # Create starting ball of walkers with a certain amount of scatter
    p0 = np.array(emcee.utils.sample_ball(p, scatter, size=nwalkers))

    print("Checking initial walker ball for invalid locations...")
    ln_probs = [ln_prob(p, model) for p in p0]
    print("Done!")
    isValid = np.isfinite(ln_probs)
    whereInvalid = np.where(~isValid)[0]  # Only take the 0th dimension
    numInvalid = np.sum(~isValid)

    print("My naiive walker ball has {} invalid walkers.".format(np.sum(~isValid)))

    # All invalid params need to be resampled
    while numInvalid > 0:
        # Create a mask of invalid params
        ## TODO: Thread this?
        print(
            "Getting priors and probs for {} previously bad walkers...".format(
                numInvalid
            )
        )

        # ln_prob = lnlike + lnprob. Only check walkers that are invalid
        # check walkers that were previously found to be bad, and update those.
        for i, loc in enumerate(whereInvalid):
            # print("getting ln_prob of value at location {}".format(loc))
            isValid[loc] = np.isfinite(ln_prob(p0[loc], model))
            print("  {}/{}".format(i + 1, numInvalid), end="\r")
        print()
        whereInvalid = np.where(~isValid)[0]

        # Determine the number of good and bad walkers
        numInvalid = np.sum(~isValid)
        ngood = len(p0[isValid])
        if numInvalid:
            print(
                "Now, I have {} bad walkers. Rescattering those...".format(numInvalid)
            )
        else:
            print("No more invalid walkers!")

        # Choose nbad random rows from ngood walker sample
        replacement_rows = np.random.randint(ngood, size=numInvalid)
        # Create replacement values from valid walkers
        replacements = p0[isValid][replacement_rows]
        # Add scatter to replacement values
        replacements += (
            0.5 * scatter * np.random.normal(size=replacements.shape)
        )
        # Replace invalid walkers with new values
        p0[~isValid] = replacements

        print()

    return p0


def walker_scatter(names, values, scatter, per_parameter=False):
    """Standard deviation of the starting ball for each parameter.

    Most parameters are scattered by ``scatter * |value|``. Those in
    ``ABSOLUTE_SCATTER_SCALES`` are scattered by ``scatter * scale`` instead,
    because they are naturally close to zero.

    If ``per_parameter`` is True (the ``comp_scat`` input option), the scatter
    is also multiplied by the factor for each kind of parameter in
    ``SCATTER_FACTORS``. GP parameters whose names start with "ln" are not.

    Inputs:
    -------
      names: list of str
        Parameter names, e.g. ``model.dynasty_par_names``.
      values: array
        Parameter values to scatter around.
      scatter: float
        Fractional scatter, e.g. ``first_scatter`` in the input file.
      per_parameter: bool
        Apply ``SCATTER_FACTORS``.
    """
    sigma = []
    for name, value in zip(names, values):
        # Get the parameter of this parName, striping off the node encoding
        key, _ = extract_par_and_key(name)
        if key in ABSOLUTE_SCATTER_SCALES:
            s = scatter * ABSOLUTE_SCATTER_SCALES[key]
        else:
            s = scatter * abs(value)
        # Skip the GP params
        if per_parameter and not key.startswith("ln"):
            s *= SCATTER_FACTORS.get(key, 1.0)
        sigma.append(s)
    return np.array(sigma)


def run_emcee(
    model,
    p_0,
    nwalkers,
    nburn,
    nprod,
    scatter_1,
    scatter_2=None,
    per_parameter_scatter=False,
    double_burnin=False,
    pool=None,
    alt_moves=False,
    extend=False,
    chain_fname="chain_prod.h5",
    log_prob_fn=ln_prob,
    log_prior_fn=ln_prior,
    log_prob_args=None,
):
    """Run burn-in and production phases of an emcee fit to ``model``.

    The production chain is written to the HDF5 file ``chain_fname``.

    Inputs:
    -------
      model: Node
        The model; passed as the only extra argument to ``log_prob_fn``
        unless ``log_prob_args`` is given, and to ``log_prior_fn``.
        Its ``dynasty_par_names`` name the parameters in ``p_0``.
      p_0: array
        Starting parameter vector.
      nwalkers, nburn, nprod: int
        Number of walkers, burn-in steps and production steps.
      scatter_1, scatter_2: float
        Fractional scatter of the starting ball for the first and (if
        ``double_burnin``) second burn-in phases. See ``walker_scatter``.
      per_parameter_scatter: bool
        Scale the scatter of each kind of parameter by ``SCATTER_FACTORS``.
      double_burnin: bool
        Run a second burn-in, restarted around the best walker of the first.
      pool: optional
        A pool with a ``map`` method, passed to emcee.
      alt_moves: bool
        Use differential evolution moves instead of the default stretch move.
      extend: bool
        Skip burn-in and continue the chain already in ``chain_fname``.
      log_prob_fn, log_prior_fn: callable
        The log probability sampled, and the log prior used to check the
        starting walkers, called as ``log_prior_fn(p, model)``.
      log_prob_args: tuple, optional
        The extra arguments for ``log_prob_fn`` (default: ``(model,)``). Use
        ``()`` with ``likelihood.worker_ln_prob`` and a pool from
        ``likelihood.model_pool``, so the model is not sent with every task.

    Returns:
    --------
      emcee.EnsembleSampler
    """
    npars = len(p_0)
    if double_burnin and not extend and scatter_2 is None:
        raise ValueError("double_burnin needs scatter_2")

    backend = emcee.backends.HDFBackend(chain_fname)
    if not extend:
        # reset backend, overwriting existing chain if needs be
        backend.reset(nwalkers, npars)

    # Create the sampler
    if alt_moves:
        # use the differential evolution moves
        moves = [
            (emcee.moves.DEMove(), 0.7),
            (emcee.moves.DESnookerMove(), 0.3),
        ]
    else:
        # used the default Goodman & Weare stretch move
        moves = None

    sampler = emcee.EnsembleSampler(
        nwalkers,
        npars,
        log_prob_fn,
        args=(model,) if log_prob_args is None else log_prob_args,
        pool=pool,
        backend=backend,
        moves=moves,
    )

    if not extend:
        # use the initial guess as the starting point
        p_0 = np.asarray(p_0, dtype=float)
        names = model.dynasty_par_names
        sigma = walker_scatter(names, p_0, scatter_1, per_parameter_scatter)
        p_0 = initialise_walkers(p_0, sigma, nwalkers, log_prior_fn, model)

        # Run the burnin phase
        print("\n\nExecuting the burn-in phase...")
        state = sampler.run_mcmc(p_0, nburn, store=False, progress=True)

        # Do we want to do that again?
        if double_burnin:
            # If we wanted to run a second burn-in phase, then do. Scatter the
            # position about the first burn
            print("Executing the second burn-in phase")
            p_0 = state.coords[np.argmax(state.log_prob)]
            sigma = walker_scatter(names, p_0, scatter_2, per_parameter_scatter)
            p_0 = initialise_walkers(p_0, sigma, nwalkers, log_prior_fn, model)

            # Run that burn-in
            state = sampler.run_mcmc(p_0, nburn, store=False, progress=True)

        # Now, reset the sampler. We'll use the result of the burn-in phase to
        # re-initialise it.
        sampler.reset()
        skip_initial_state_check = False
    else:
        # start from chain position
        state = None
        skip_initial_state_check = True

    print("Starting the main MCMC chain. Probably going to take a while!")
    sampler.run_mcmc(
        state,
        nprod,
        store=True,
        progress=True,
        skip_initial_state_check=skip_initial_state_check,
    )
    return sampler


def run_burnin(sampler, startPos, nSteps, storechain=False, progress=True):
    iStep = 0
    if progress:
        bar = tqdm(total=nSteps)

    # emcee irritatingly changed the keyword. This is very ugly.
    try:
        for pos, prob, state in sampler.sample(
            startPos, iterations=nSteps, store=storechain
        ):
            iStep += 1
            if progress:
                bar.update()
    except:
        for pos, prob, state in sampler.sample(
            startPos, iterations=nSteps, storechain=storechain
        ):
            iStep += 1
            if progress:
                bar.update()
    if progress:
        bar.close()
    return pos, prob, state


def run_mcmc_save(
    sampler, startPos, nSteps, rState, file, col_names="", progress=True, **kwargs
):
    """runs an MCMC chain with emcee, and saves steps to a file"""
    # open chain save file
    if file:
        with open(file, "w") as f:
            f.write(col_names)
            if col_names:
                f.write("\n")

    iStep = 0
    if progress:
        bar = tqdm(total=nSteps)

    ## TODO: Impliment this with kwrgs manipulation, currently it is dumb.
    try:
        for pos, prob, state in sampler.sample(
            startPos,
            iterations=nSteps,
            rstate0=rState,
            store=True,
            skip_initial_state_check=True,
            **kwargs
        ):
            iStep += 1
            if progress:
                bar.update()

            for k in range(pos.shape[0]):
                # loop over all walkers and append to file
                thisPos = pos[k]
                thisProb = prob[k]

                with open(file, "a") as f:
                    f.write(
                        "{0:4d} {1:s} {2:f}\n".format(
                            k, " ".join(map(str, thisPos)), thisProb
                        )
                    )
    except TypeError:
        for pos, prob, state in sampler.sample(
            startPos, iterations=nSteps, rstate0=rState, storechain=False, **kwargs
        ):
            iStep += 1
            if progress:
                bar.update()

            for k in range(pos.shape[0]):
                # loop over all walkers and append to file
                thisPos = pos[k]
                thisProb = prob[k]

                with open(file, "a") as f:
                    f.write(
                        "{0:4d} {1:s} {2:f}\n".format(
                            k, " ".join(map(str, thisPos)), thisProb
                        )
                    )

    if progress:
        bar.close()
    return sampler


def run_ptmcmc_save(
    sampler, startPos, nSteps, file, progress=True, col_names="", **kwargs
):
    """runs PT MCMC and saves zero temperature chain to a file"""
    if file:
        with open(file, "w") as f:
            f.write(col_names)
            if col_names:
                f.write("\n")

    iStep = 0
    if progress:
        bar = tqdm(total=nSteps)

    ## TODO: Impliment this with kwrgs manipulation, currently it is dumb.
    try:
        for pos, prob, like in sampler.sample(
            startPos, iterations=nSteps, store=False, **kwargs
        ):
            iStep += 1
            if progress:
                bar.update()
            # pos is shape (ntemps, nwalkers, npars)
            # prob is shape (ntemps, nwalkers)
            # loop over all walkers for first temp and append to file
            zpos = pos[0, ...]
            zprob = prob[0, ...]

            for k in range(zpos.shape[0]):
                thisPos = zpos[k]
                thisProb = zprob[k]

                with open(file, "a") as f:
                    f.write(
                        "{0:4d} {1:s} {2:f}\n".format(
                            k, " ".join(map(str, thisPos)), thisProb
                        )
                    )

    except TypeError:
        for pos, prob, like in sampler.sample(
            startPos, iterations=nSteps, storechain=True, **kwargs
        ):
            iStep += 1
            if progress:
                bar.update()
            # pos is shape (ntemps, nwalkers, npars)
            # prob is shape (ntemps, nwalkers)
            # loop over all walkers for first temp and append to file
            zpos = pos[0, ...]
            zprob = prob[0, ...]

            for k in range(zpos.shape[0]):
                thisPos = zpos[k]
                thisProb = zprob[k]

                with open(file, "a") as f:
                    f.write(
                        "{0:4d} {1:s} {2:f}\n".format(
                            k, " ".join(map(str, thisPos)), thisProb
                        )
                    )

    if progress:
        bar.close()
    return sampler


def GR_diagnostic(sampler_chain):
    """Gelman & Rubin check for convergence."""
    m, n, ndim = np.shape(sampler_chain)
    R_hats = np.zeros((ndim))
    samples = sampler_chain[:, :, :].reshape(-1, ndim)
    for i in range(ndim):  # iterate over parameters
        # Define variables
        chains = sampler_chain[:, :, i]

        flat_chain = samples[:, i]
        psi_dot_dot = np.mean(flat_chain)
        psi_j_dot = np.mean(chains, axis=1)
        psi_j_t = chains

        # Calculate between-chain variance
        between = sum((psi_j_dot - psi_dot_dot) ** 2) / (m - 1)

        # Calculate within-chain variance
        inner_sum = np.sum(
            np.array([(psi_j_t[j, :] - psi_j_dot[j]) ** 2 for j in range(m)]), axis=1
        )

        outer_sum = np.sum(inner_sum)
        W = outer_sum / (m * (n - 1))

        # Calculate sigma
        sigma2 = (n - 1) / n * W + between

        # Calculate convergence criterion (potential scale reduction factor)
        R_hats[i] = (m + 1) * sigma2 / (m * W) - (n - 1) / (m * n)
    return R_hats


