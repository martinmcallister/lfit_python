"""The pocoMC command, the joint prior it samples from and its chain files."""

import h5py
import numpy as np
import pytest


def test_prior_samples_are_valid(model):
    """CustomPrior.rvs used to return a fresh, unchecked draw instead of the
    one it had checked, so about a quarter of its samples were invalid."""
    from lfit_python.priors import CustomPrior

    samples = CustomPrior(model).rvs(40)
    assert samples.shape == (40, len(model.dynasty_par_names))
    for sample in samples:
        model.dynasty_par_vals = sample
        assert model.check_validity()


def test_pocomc_chain_ln_prob_is_posterior(tmp_path):
    """ln_prob read from a pocoMC chain is log prior + log likelihood."""
    from lfit_python.chains import read_pocoMC_chain

    fname = tmp_path / "chain.h5"
    with h5py.File(fname, "w") as f:
        f.create_dataset("samples", data=np.zeros((4, 1)))
        f.create_dataset("weights", data=np.full(4, 0.25))
        f.create_dataset("logp", data=np.full(4, -1.0))
        f.create_dataset("logl", data=np.full(4, -10.0))
        f.create_dataset("var_names", data=np.array(["q_core"], dtype="S"))

    _, df = read_pocoMC_chain(fname)
    assert np.allclose(df["ln_prob"], -11.0)


def test_latest_state(tmp_path):
    from lfit_python.cli.pocomc_fit import latest_state

    assert latest_state(tmp_path / "missing") is None
    for t in (2, 10, 4):
        (tmp_path / "pmc_{}.state".format(t)).touch()
    (tmp_path / "pmc_3.temp").touch()
    # by iteration, not alphabetically
    assert latest_state(tmp_path).name == "pmc_10.state"
    (tmp_path / "pmc_final.state").touch()
    assert latest_state(tmp_path).name == "pmc_final.state"


def test_new_run_will_not_mix_with_old_states(tmp_path, capsys):
    from lfit_python.cli.pocomc_fit import parse_args, resume_path

    states = tmp_path / "states"
    args = parse_args(["input.dat", "--states-dir", str(states)])
    assert resume_path(args) is None

    states.mkdir()
    (states / "pmc_6.state").touch()
    with pytest.raises(SystemExit, match="--resume"):
        resume_path(args)

    args = parse_args(["input.dat", "--states-dir", str(states), "--resume"])
    assert resume_path(args) == states / "pmc_6.state"
