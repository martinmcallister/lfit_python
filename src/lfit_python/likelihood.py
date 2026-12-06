import multiprocessing as mp

import numpy as np


def ln_prior(param_vector, model):
    model.dynasty_par_vals = param_vector
    return np.sum([prior.logpdf(val) for prior, val in zip(model.priors, param_vector)])


def ln_prob(param_vector, model):
    model.dynasty_par_vals = param_vector
    lnprior = np.sum(
        [prior.logpdf(val) for prior, val in zip(model.priors, param_vector)]
    )
    if np.isinf(lnprior):
        return -np.inf
    ln_like = model.ln_like()
    val = lnprior + ln_like

    return val


def ln_like(param_vector, model):
    model.dynasty_par_vals = param_vector
    val = model.ln_like()

    return val


# Giving each worker process its own copy of the model
# ----------------------------------------------------
# A multiprocessing pool sends work to its processes by pickling it: the
# function to call, and the values to call it with. Samplers wrap the
# likelihood together with its extra arguments (emcee's args, pocoMC's
# likelihood_args), so passing the model that way pickles the whole model into
# every chunk of work sent to a worker, to be unpickled there. Unpickling a
# model rebuilds the lfit_rs CV of each eclipse, which takes ~0.1 s, a cost
# paid again for every chunk at every step.
#
# Instead, each process keeps the model in this module-level global:
#
# - model_pool() makes a "spawn" pool, so each worker is a fresh Python
#   process that imports this module and so has its own _model, starting as
#   None.
# - Pool(initializer=init_worker, initargs=(model,)) runs init_worker(model)
#   once in each worker as it starts. The model is pickled once per worker
#   for this, and is stored in that worker's _model.
# - The sampler is given worker_ln_prob or worker_ln_like, with no extra
#   arguments; they take only a parameter vector. Functions are pickled by
#   name (module and function name), so each task sends just that name and
#   the vector, and the worker calls its own copy of the function, which uses
#   the model already stored in its _model.
# - model_pool() also calls init_worker(model) in this process, so the
#   worker_* functions work here too, wherever a sampler calls them directly.
#
# Each process's model is a separate copy: changes made to the model in one
# process are not seen by the others. That is fine because ln_like and ln_prob
# set every variable parameter from the vector on each call.
_model = None


def init_worker(model):
    """Store the model used by worker_ln_like and worker_ln_prob in this
    process (see above)."""
    global _model
    _model = model


def worker_ln_like(param_vector):
    """ln_like of param_vector, using this process's model."""
    return ln_like(param_vector, _model)


def worker_ln_prob(param_vector):
    """ln_prob of param_vector, using this process's model."""
    return ln_prob(param_vector, _model)


def model_pool(nproc, model):
    """A pool of nproc processes for worker_ln_like and worker_ln_prob, each
    with its own copy of model. Also sets up this process (see above)."""
    init_worker(model)
    return mp.get_context("spawn").Pool(
        nproc, initializer=init_worker, initargs=(model,)
    )
