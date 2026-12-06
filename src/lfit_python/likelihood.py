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
