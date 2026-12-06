"""
lfit_python: hierarchical MCMC fitting of cataclysmic variable eclipse
lightcurves with lfit_rs.

Submodules are not imported here, so ``import lfit_python`` stays cheap:

- ``model``: generic ``Node``/``Param`` tree
- ``cv_model``: CV eclipse model nodes, ``Lightcurve`` and ``construct_model``
- ``likelihood``: ``ln_prior``, ``ln_like`` and ``ln_prob`` for samplers
- ``priors``: joint prior for pocoMC
- ``sampling``: walker initialisation and ``run_emcee``
- ``chains``: reading and writing chain files
- ``plotting``, ``summary``: figures and fit summaries
- ``wdparams``, ``physical_params``, ``limbdark``: white dwarf and system parameters
- ``cli``: the ``lfit-*`` command line tools
"""

from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

try:
    __version__ = version("lfit_python")
except PackageNotFoundError:  # pragma: no cover - running from a source tree
    __version__ = "unknown"

#: Directory holding the packaged white dwarf model and limb darkening tables.
DATA_DIR = Path(__file__).parent / "data"
