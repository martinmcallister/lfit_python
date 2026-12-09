"""Packaging, data files, command line tools, and regression tests for bugs
fixed while turning the scripts into a package."""

import importlib

import h5py
import numpy as np
import pytest
from scipy import stats

from lfit_python import DATA_DIR

CLI_MODULES = [
    "mcmcfit",
    "pocomc_fit",
    "summary",
    "update_input",
    "wdparams",
    "physparams",
    "limbdark",
    "watch",
    "cvview",
]


@pytest.mark.parametrize("name", CLI_MODULES)
def test_cli_help(name, capsys, tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    cli = importlib.import_module(f"lfit_python.cli.{name}")
    with pytest.raises(SystemExit) as exc:
        cli.main(["--help"])
    assert exc.value.code == 0
    assert "usage:" in capsys.readouterr().out
    # --help must not leave log files behind
    assert not any(tmp_path.iterdir())


@pytest.mark.parametrize(
    "relpath",
    [
        "Bergeron/Table_DA",
        "Bergeron/Table_DA_sdss",
        "Hamada/mr_hamada.dat",
        "Panei/12C-MR-H-He/12C-MR-H-He.dat",
        "Panei/othercores/04He-MR-H.dat",
        "Gianninas13/ld_coeffs_g.txt",
        "Wood95/co060.2.04dt1",
    ],
)
def test_packaged_data_present(relpath):
    assert (DATA_DIR / relpath).is_file()


def test_photometric_system_tables_exist():
    from lfit_python.wdparams import PhotometricSystem

    for system in PhotometricSystem:
        assert system.bergeron_table.is_file()
        table, _ = system.color_correction_data("g")
        assert table is None or table.is_file()


def test_limb_darkening_from_packaged_tables():
    from lfit_python.limbdark import ld

    assert 0 < ld("g", 8.0, 15000) < 1


def test_wd_mass_radius_relations_load():
    from astropy import units

    from lfit_python import physical_params as pp

    teff = 15000 * units.K
    for func in (pp.panei_mr, pp.panei_he_mr, pp.wood_mr):
        assert callable(func(teff, DATA_DIR))
    assert callable(pp.hamada_mr(DATA_DIR))


@pytest.mark.parametrize(
    "data, helium, expected_mw",
    [
        # q, dphi, rwd/xl1, Twd (K), P (d). CO core: solved by the Wood models
        ((0.1, 0.04, 0.02, 12000, 0.07), False, 0.834),
        # low mass: solved by the Panei He-core models
        ((0.08, 0.04, 0.045, 10000, 0.06), True, 0.438),
    ],
)
def test_solve_physical_params(data, helium, expected_mw):
    """Wood and Panei models used to always fail on astropy units, and solve
    silently fell back to the zero-temperature Hamada relation."""
    from astropy import units

    from lfit_python.physical_params import solve

    q, dphi, rw, twd, p = data
    result = solve((q, dphi, rw, twd * units.K, p * units.d), DATA_DIR, helium=helium)
    assert result is not None
    _, mw, _, _, mr, _, _, _, _, inc = result
    assert mw.to_value(units.M_sun) == pytest.approx(expected_mw, abs=2e-3)
    assert mr.to_value(units.M_sun) == pytest.approx(q * mw.to_value(units.M_sun))
    assert 70 < inc < 90


def test_param_is_valid_uses_scipy_logpdf():
    from lfit_python.model import Param

    par = Param("q", 0.1, stats.uniform(0.0, 0.5))
    assert par.isValid
    par.currVal = 0.7
    assert not par.isValid


def test_construct_model_debug_does_not_replace_data(input_file, tmp_path, monkeypatch):
    from lfit_python.cv_model import construct_model

    monkeypatch.chdir(tmp_path)  # debug logs are written to ./DEBUGGING

    model = construct_model(input_file, debug=True)
    assert model.DEBUG
    eclipse = next(iter(model.search_node_type("Eclipse")))
    assert eclipse.DEBUG
    assert not eclipse.lc.name.startswith("Dummy_Data")


def test_walker_scatter(model):
    from lfit_python.model import extract_par_and_key
    from lfit_python.sampling import (
        ABSOLUTE_SCATTER_SCALES,
        SCATTER_FACTORS,
        walker_scatter,
    )

    names, values = model.dynasty_par_names, np.array(model.dynasty_par_vals)
    flat = walker_scatter(names, values, 0.1)
    scaled = walker_scatter(names, values, 0.1, per_parameter=True)
    for name, value, s_flat, s_scaled in zip(names, values, flat, scaled):
        key, _ = extract_par_and_key(name)
        if key in ABSOLUTE_SCATTER_SCALES:
            expected = 0.1 * ABSOLUTE_SCATTER_SCALES[key]
        else:
            expected = 0.1 * abs(value)
        assert s_flat == pytest.approx(expected)
        assert s_scaled == pytest.approx(expected * SCATTER_FACTORS[key])


def test_walkers_spread_in_parameters_starting_at_zero(model):
    """az, yaw and phi0 sit near zero; scatter proportional to their value
    left every walker at exactly the same place."""
    from lfit_python.likelihood import ln_prior
    from lfit_python.sampling import initialise_walkers, walker_scatter

    names = model.dynasty_par_names
    values = np.array(model.dynasty_par_vals)
    for key in ("az_0", "phi0_0"):
        values[names.index(key)] = 0.0
    model.dynasty_par_vals = values

    sigma = walker_scatter(names, values, 0.1)
    walkers = initialise_walkers(values, sigma, 40, ln_prior, model)
    for key in ("az_0", "phi0_0"):
        assert np.std(walkers[:, names.index(key)]) > 0


def test_fit_summary_reads_pocomc_chain(model, input_file, tmp_path, monkeypatch):
    """pocoMC chains have no walkers; fit_summary used to need them."""
    from lfit_python.summary import fit_summary

    monkeypatch.chdir(tmp_path)
    names = model.dynasty_par_names
    centre = np.array(model.dynasty_par_vals)
    rng = np.random.default_rng(42)
    samples = centre * (1 + 1e-4 * rng.standard_normal((50, len(centre))))
    with h5py.File("chain_poco.h5", "w") as f:
        f.create_dataset("samples", data=samples)
        f.create_dataset("weights", data=np.full(len(samples), 1 / len(samples)))
        f.create_dataset("logp", data=np.zeros(len(samples)))
        f.create_dataset("logl", data=np.zeros(len(samples)))
        f.create_dataset("var_names", data=np.array(names, dtype="S"))

    fit_summary("chain_poco.h5", input_file, automated=True, corners=False)

    assert (tmp_path / "modparams.csv").is_file()
    assert any((tmp_path / "Final_figs").iterdir())
