import os
from pathlib import Path

import configobj
import pytest

# Never open plot windows during tests, whatever the user's MPLBACKEND says
os.environ["MPLBACKEND"] = "Agg"

EXAMPLES = Path(__file__).resolve().parents[1] / "examples"


@pytest.fixture
def input_file(tmp_path):
    """The example mcmcfit input, without the GP, with absolute data paths."""
    config = configobj.ConfigObj(str(EXAMPLES / "mcmc_input.dat"), encoding="utf-8")
    config["useGP"] = "0"
    config["file_0"] = str(EXAMPLES / config["file_0"])
    config.filename = str(tmp_path / "input.dat")
    config.write()
    return config.filename


@pytest.fixture
def model(input_file):
    from lfit_python.cv_model import construct_model

    return construct_model(input_file)
