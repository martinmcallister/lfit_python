"""Start the bokeh app for inspecting a model and its starting parameters.

Needs the optional extras: pip install "lfit_python[watch]"

Usage: lfit-watch [--verbose] [mcmc_input.dat]
"""

import argparse
import subprocess
import sys
from importlib.util import find_spec
from pathlib import Path

APP = Path(__file__).resolve().parents[1] / "watch_app.py"


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "input",
        nargs="?",
        default="mcmc_input.dat",
        help="the mcmcfit input file (default: mcmc_input.dat)",
    )
    parser.add_argument("--port", type=int, help="port for the bokeh server")
    parser.add_argument(
        "-v", "--verbose", action="store_true", help="log what the app is doing"
    )
    args = parser.parse_args(argv)

    if find_spec("bokeh") is None:
        sys.exit('lfit-watch needs bokeh: pip install "lfit_python[watch]"')

    cmd = [sys.executable, "-m", "bokeh", "serve", "--show", str(APP)]
    if args.port is not None:
        cmd += ["--port", str(args.port)]
    cmd += ["--args", args.input]
    if args.verbose:
        cmd.append("--verbose")
    sys.exit(subprocess.call(cmd))


if __name__ == "__main__":
    main()
