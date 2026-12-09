"""Start one of the package's bokeh apps in a bokeh server."""

import subprocess
import sys
from importlib.util import find_spec
from pathlib import Path

APP_DIR = Path(__file__).resolve().parents[1]


def serve(prog, app, app_args, port=None, verbose=False):
    """Run ``bokeh serve --show`` on ``app`` (a file name in the package),
    passing ``app_args`` to it, and exit with the server's exit code."""
    if find_spec("bokeh") is None:
        sys.exit('{} needs bokeh: pip install "lfit_python[watch]"'.format(prog))

    cmd = [sys.executable, "-m", "bokeh", "serve", "--show", str(APP_DIR / app)]
    if port is not None:
        cmd += ["--port", str(port)]
    cmd += ["--args", *app_args]
    if verbose:
        cmd.append("--verbose")
    sys.exit(subprocess.call(cmd))
