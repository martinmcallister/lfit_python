"""Start the bokeh app for inspecting a model and its starting parameters.

Needs the optional extras: pip install "lfit_python[watch]"

Usage: lfit-watch [--verbose] [mcmc_input.dat]
"""

import argparse

from ._bokeh import serve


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
    serve("lfit-watch", "watch_app.py", [args.input], args.port, args.verbose)


if __name__ == "__main__":
    main()
