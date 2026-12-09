"""Start the bokeh app showing the CV model as seen from Earth, with sliders
for the model parameters and orbital phase.

Needs the optional extras: pip install "lfit_python[watch]"

Usage: lfit-cvview [--verbose] [mcmc_input.dat]
"""

import argparse

from ._bokeh import serve


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument(
        "input",
        nargs="?",
        help="an mcmcfit input file to take the starting values and slider "
        "ranges from (default: typical values)",
    )
    parser.add_argument("--port", type=int, help="port for the bokeh server")
    parser.add_argument(
        "-v", "--verbose", action="store_true", help="log what the app is doing"
    )
    args = parser.parse_args(argv)
    app_args = [] if args.input is None else [args.input]
    serve("lfit-cvview", "cvview_app.py", app_args, args.port, args.verbose)


if __name__ == "__main__":
    main()
