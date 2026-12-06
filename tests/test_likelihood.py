import multiprocessing as mp
import pickle

import emcee
import numpy as np
import pytest
from scipy.stats import norm

from lfit_python.likelihood import (
    ln_like,
    ln_prior,
    ln_prob,
    model_pool,
    worker_ln_like,
    worker_ln_prob,
)
from lfit_python.sampling import initialise_walkers, run_emcee


class SmallModel:
    def __init__(self):
        self.dynasty_par_vals = [1.0]
        self.dynasty_par_names = ["q_core"]
        self.priors = [norm()]

    def ln_like(self):
        return -self.dynasty_par_vals[0] ** 2


def test_wrappers_update_model_and_preserve_probability_calculation(model):
    vectors = [np.array(model.dynasty_par_vals), np.array(model.dynasty_par_vals)]
    vectors[1][0] *= 1.001

    for index, vector in enumerate(vectors):
        model.dynasty_par_vals = vector
        prior = np.sum([p.logpdf(v) for p, v in zip(model.priors, vector)])
        likelihood = model.ln_like()

        for func, expected in (
            (ln_prior, prior),
            (ln_like, likelihood),
            (ln_prob, prior + likelihood),
        ):
            model.dynasty_par_vals = vectors[1 - index]
            assert func(vector, model) == pytest.approx(expected)
            np.testing.assert_allclose(model.dynasty_par_vals, vector)


def test_spawned_sampler_receives_pickled_model(model):
    vector = np.array(model.dynasty_par_vals)
    positions = np.array([vector, vector.copy()])
    positions[1, 0] *= 1.001
    expected_model = pickle.loads(pickle.dumps(model))
    expected = [ln_prob(position, expected_model) for position in positions]

    with mp.get_context("spawn").Pool(2) as pool:
        sampler = emcee.EnsembleSampler(
            2, len(vector), ln_prob, args=(model,), pool=pool
        )
        actual, _ = sampler.compute_log_prob(positions)

    np.testing.assert_allclose(actual, expected)
    np.testing.assert_allclose(model.dynasty_par_vals, vector)


def test_walker_initialisation_passes_model_on_retry(monkeypatch):
    model = object()
    seen = []

    def prior(vector, received_model):
        seen.append((vector.copy(), received_model))
        return 0.0 if vector[0] > 0 else -np.inf

    monkeypatch.setattr(
        emcee.utils, "sample_ball", lambda *args, **kwargs: [[1.0], [-1.0]]
    )
    walkers = initialise_walkers(
        np.array([1.0]), np.array([0.0]), 2, prior, model
    )

    np.testing.assert_allclose(walkers, [[1.0], [1.0]])
    assert len(seen) > 2
    assert all(received is model for _, received in seen)


def test_run_uses_model_for_walker_initialisation_and_sampler(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    model = SmallModel()

    with mp.get_context("spawn").Pool(2) as pool:
        sampler = run_emcee(
            model,
            [1.0],
            nwalkers=4,
            nburn=2,
            nprod=2,
            scatter_1=0.1,
            scatter_2=0.05,
            double_burnin=True,
            pool=pool,
        )

    assert sampler.log_prob_fn.args == (model,)
    assert sampler.get_chain().shape == (2, 4, 1)
    assert not (tmp_path / "state.pkl").exists()


def test_run_double_burnin_requires_second_scatter(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    with pytest.raises(ValueError, match="scatter_2"):
        run_emcee(SmallModel(), [1.0], 4, 2, 2, 0.1, double_burnin=True)


def test_model_pool_workers_match_direct_calls(model):
    """Workers given their own copy of the model by model_pool compute the
    same likelihoods as calling ln_like and ln_prob with the model."""
    start = np.array(model.dynasty_par_vals)
    vectors = [start, start * 1.001, start * 0.999]
    expected_like = [ln_like(v, model) for v in vectors]
    expected_prob = [ln_prob(v, model) for v in vectors]

    with model_pool(2, model) as pool:
        assert pool.map(worker_ln_like, vectors) == expected_like
        assert pool.map(worker_ln_prob, vectors) == expected_prob
    # model_pool also sets up this process
    assert worker_ln_prob(vectors[1]) == expected_prob[1]


def test_run_emcee_with_model_pool(model, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    npars = len(model.dynasty_par_names)
    nwalkers = 2 * npars + 2

    with model_pool(2, model) as pool:
        sampler = run_emcee(
            model,
            model.dynasty_par_vals,
            nwalkers=nwalkers,
            nburn=1,
            nprod=2,
            scatter_1=1e-4,
            pool=pool,
            log_prob_fn=worker_ln_prob,
            log_prob_args=(),
        )

    assert not sampler.log_prob_fn.args  # the model is not sent with tasks
    assert sampler.get_chain().shape == (2, nwalkers, npars)
    assert np.all(np.isfinite(sampler.get_log_prob()))
