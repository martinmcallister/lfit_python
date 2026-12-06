"""
Reading and writing MCMC chain files (emcee HDF5, pocoMC HDF5 and legacy
whitespace-delimited text chains).
"""

import emcee
import h5py
import numpy as np
import pandas as pd

try:
    import dask.dataframe as dd

    use_dask = True
except ImportError:
    use_dask = False


def read_chain(chain_fname):
    """
    Reads an old style text chain, and emcee HDF5 chain or a new style pocoMC HDF5 chain

    Returns pandas DataFrame and list of variable names
    """
    try:
        df = pd.read_csv(chain_fname, sep=r"\s+")
        colKeys = list(df.columns.values)[1:-1]
    except UnicodeDecodeError:
        with h5py.File(chain_fname, "r") as f:
            pocoMC = "weights" in f

        if pocoMC:
            # pocoMC chain
            colKeys, df = read_pocoMC_chain(chain_fname)
        else:
            # emcee chain
            colKeys, df = read_emcee_chain(chain_fname)

    return colKeys, df


def read_pocoMC_chain(chain_fname):
    with h5py.File(chain_fname, "r") as f:
        colKeys = [n.decode() for n in f["var_names"]]
        samples = np.array(f["samples"])
        weights = np.array(f["weights"])
        # logp is the log prior; the posterior also needs the log likelihood
        ln_prob = np.array(f["logp"]) + np.array(f["logl"])

    # weight samples
    idx_resampled = np.random.choice(
        np.arange(len(weights)), size=len(samples), replace=True, p=weights
    )
    samples = samples[idx_resampled]
    ln_prob = ln_prob[idx_resampled]
    df = pd.DataFrame(samples, columns=colKeys)
    df["ln_prob"] = ln_prob
    return colKeys, df


def write_pocoMC_chain(chain_fname, model, sampler):
    samples, weights, logl, logp = sampler.posterior()
    # list of strings for parameter names
    names = model.dynasty_par_names
    with h5py.File(chain_fname, "w") as f:
        f.create_dataset("samples", data=samples)
        f.create_dataset("weights", data=weights)
        f.create_dataset("logp", data=logp)
        f.create_dataset("logl", data=logl)
        f.create_dataset("var_names", data=np.array(names, dtype="S"))
        logz, logz_err = sampler.evidence()
        if logz is not None:
            f.attrs["logz"] = logz
        if logz_err is not None:
            f.attrs["logz_err"] = logz_err


def read_emcee_chain(chain_fname):
    reader = emcee.backends.HDFBackend(chain_fname, read_only=True)
    samples = reader.get_chain(discard=0, flat=True, thin=1)
    nwalkers, npars = reader.shape
    nsamples = samples.size // npars // nwalkers
    with h5py.File(chain_fname, "r") as f:
        colKeys = list(f["mcmc"].attrs["var_names"])
        df = pd.DataFrame(samples, columns=colKeys)
        df["ln_prob"] = reader.get_log_prob(discard=0, flat=True, thin=1)
        nsamples = samples.size // npars // nwalkers
        df["walker_no"] = np.array(list(range(nwalkers)) * nsamples)
    return colKeys, df


def flatchain(chain, npars=None, nskip=0, thin=1):
    """flattens a chain (i.e collects results from all walkers),
    with options to skip the first nskip parameters, and thin the chain
    by only retrieving a point every thin steps - thinning can be useful when
    the steps of the chain are highly correlated"""
    if npars is None:
        npars = chain.shape[2]
    return chain[:, nskip::thin, :].reshape((-1, npars))


def readchain(file, **kwargs):
    """Reads in the chain file in a single thread.
    Returns the chain in the shape (nwalkers, nprod, npars)
    """
    data = pd.read_csv(file, sep=r"\s+", comment="#", **kwargs)
    data = np.array(data)

    # Figure out what shape the result should have.
    nwalkers = int(np.amax(data[:, 0]) + 1)
    nprod = int(data.shape[0] / nwalkers)
    npars = int(data.shape[1] - 1)

    # empty array to fill. Make it nans to be safe?
    chain = np.zeros((nwalkers, nprod, npars))
    chain[:, :, :] = np.nan

    for i in range(nwalkers):
        index = np.where(data[:, 0] == float(i))
        chain[i] = data[index, 1:]

    return chain


def readchain_dask(file, **kwargs):
    """Reads in the chain file using threading.
    Returns the chain in the shape (nwalkers, nprod, npars)."""

    if not use_dask:
        return readchain(file, **kwargs)

    data = dd.io.read_csv(
        file,
        engine="c",
        header=0,
        compression=None,
        na_filter=False,
        sep=r"\s+",
        **kwargs
    )
    data = data.compute()
    data = np.array(data)

    # Figure out what shape the result should have.
    nwalkers = int(np.amax(data[:, 0]) + 1)
    nprod = int(data.shape[0] / nwalkers)
    npars = int(data.shape[1] - 1)

    # empty array to fill. Make it nans to be safe?
    chain = np.zeros((nwalkers, nprod, npars))
    chain[:, :, :] = np.nan

    for i in range(nwalkers):
        index = np.where(data[:, 0] == float(i))
        chain[i] = data[index, 1:]

    return chain


def readflatchain(file):
    data = pd.read_csv(file, header=None, compression=None, sep=r"\s+")
    data = np.array(data)
    return data
