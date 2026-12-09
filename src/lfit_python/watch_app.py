"""
Bokeh app for inspecting an lfit model and adjusting its starting parameters.

Run it with ``lfit-watch [mcmc_input.dat]``, which starts a bokeh server.
``lfit-watch --verbose`` also logs what the app is doing to the terminal.
"""

import argparse
import logging
import sys

import configobj
import george as g
import numpy as np
from bokeh.layouts import Spacer, column, gridplot, row
from bokeh.models import Band, ColumnDataSource, Div, Span, TabPanel, Tabs
from bokeh.models.widgets import Dropdown, Slider
from bokeh.models.widgets.buttons import Button, Toggle
from bokeh.plotting import curdoc, figure
from pandas import DataFrame

import roche

# bokeh runs this file as a script, so imports must be absolute
from lfit_python.cv_model import construct_model

log = logging.getLogger("lfit_watch")

# Slider titles, by parameter name
SIMPLE_PARS = {
    "wdFlux": "White Dwarf Flux",
    "dFlux": "Disc Flux",
    "sFlux": "BS Flux",
    "rsFlux": "Donor Flux",
    "q": "Mass Ratio",
    "dphi": "WD Eclipse Width",
    "rdisc": "Disc Radius",
    "ulimb": "Limb Dark Coeff.",
    "rwd": "White Dwarf Radius",
    "scale": "BS Scale length",
    "az": "BS Azimuth",
    "fis": "BS Isotropic Fraction",
    "dexp": "Disc Exponent",
    "phi0": "Phase Offset",
}
COMPLEX_PARS = {
    "exp1": "BS Exponent 1",
    "exp2": "BS Exponent 2",
    "tilt": "BS Tilt",
    "yaw": "BS Yaw",
}
GP_PARS = {
    "tau_gp": "GP Timescale",
    "ln_ampin_gp": "GP intra-ecl amplitude",
    "ln_ampout_gp": "GP inter-ecl amplitude",
}

# (value, lower, upper) for the complex BS and GP sliders, used when the input
# file does not define those parameters
DEFAULT_PARS = {
    "exp1": (1.00, 0.001, 5.0),
    "exp2": (2.00, 0.001, 5.0),
    "tilt": (45.00, 0.001, 180),
    "yaw": (0.00, -90.0, 90.0),
    "ln_ampin_gp": (-9.99, -25.0, -1.0),
    "ln_ampout_gp": (-9.99, -25.0, -1.0),
    "tau_gp": (0.03, 0.006, 0.1),
}

# Model lightcurve components: (column, colour, alpha)
MODEL_LINES = [
    ("calc", "red", 1.0),
    ("sec", "brown", 0.5),
    ("wd", "blue", 0.5),
    ("bspot", "green", 0.5),
    ("disc", "magenta", 0.5),
]
MODEL_COLUMNS = ["calc", "res", "sec", "bspot", "wd", "disc", "GP_up", "GP_lo"]

NO_ERRORS = "Model errors will go here!"


def prior_spec(param):
    """The prior of a Param as written in mcmc_input.dat: (type, val1, val2)."""
    prior = param.prior
    name = prior.dist.name
    loc = prior.kwds.get("loc", 0)
    scale = prior.kwds.get("scale", 1)
    if name == "norm":
        return "gauss", loc, scale
    if name == "loguniform":
        return "log_uniform", prior.a, prior.b
    if name == "uniform":
        return "uniform", loc, loc + scale
    raise ValueError("Unknown prior type: {}".format(name))


def slider_range(param):
    """Slider limits for a Param: the prior's range, or +/- 3 sigma if gaussian."""
    prior_type, p1, p2 = prior_spec(param)
    if prior_type == "gauss":
        return p1 - 3.0 * p2, p1 + 3.0 * p2
    return p1, p2


class Watcher:
    """A bokeh page showing the lfit model of one eclipse, with a slider for
    each parameter, so starting values can be tuned and written back to the
    input file."""

    def __init__(self, mcmc_fname):
        self.mcmc_fname = mcmc_fname
        log.debug("Reading %s", mcmc_fname)
        input_dict = configobj.ConfigObj(mcmc_fname)
        self.complex = bool(int(input_dict["complex"]))
        self.GP = bool(int(input_dict["useGP"]))

        self.model = construct_model(mcmc_fname)
        self.eclipses = list(self.model.search_node_type("Eclipse"))
        self.current_eclipse = self.eclipses[0]

        # Parameters the GP changepoints were last calculated for: (dphi, q, rwd)
        self._cp_pars = np.full(3, np.inf)
        self._dist_cp = None

        self.update_par_ranges()
        self.lc_obs = ColumnDataSource(self._blank_obs())
        self.inspector_tab = self._build_inspector_tab()
        self.update_lc_model()

        doc = curdoc()
        doc.add_root(Tabs(tabs=[self.inspector_tab]))
        doc.title = "MCMC Chain Supervisor"
        log.debug("Dashboard ready")

    # ------------------------------------------------------------------
    # Page construction
    # ------------------------------------------------------------------

    def _make_sliders(self, titles, nsteps):
        sliders = []
        for name, title in titles.items():
            value, lo, hi = self.par_ranges[name]
            log.debug("Slider %s: value %s, range [%s, %s]", name, value, lo, hi)
            slider = Slider(
                name=name,
                title=title,
                start=lo,
                end=hi,
                value=value,
                step=(hi - lo) / nsteps,
                width=200,
                format="0.0000",
            )
            slider.on_change("value_throttled", self._on_slider)
            sliders.append(slider)
        return sliders

    def _build_inspector_tab(self):
        """The lightcurve plot with its buttons, and the parameter sliders.

        The complex BS sliders only change the model while the complex BS is
        switched on."""
        self.par_sliders = self._make_sliders(SIMPLE_PARS, 400)
        self.par_sliders_complex = self._make_sliders(COMPLEX_PARS, 200)
        self.par_sliders_GP = self._make_sliders(GP_PARS, 200)
        self.sliders = {
            s.name: s
            for s in self.par_sliders + self.par_sliders_complex + self.par_sliders_GP
        }

        menu = [(ecl.lc.fname, ecl.lc.fname) for ecl in self.eclipses]
        self.lc_change_fname_button = Dropdown(
            label="Choose Data", button_type="success", menu=menu, width=500
        )
        self.lc_change_fname_button.on_click(self.update_lc_obs)

        self.complex_button = Toggle(
            label="Complex BS?",
            width=120,
            button_type="success" if self.complex else "danger",
            active=self.complex,
        )
        self.complex_button.on_click(self.update_complex)

        # Not shown on the page at the moment; add it to the button row to use it
        self.GP_button = Toggle(
            label="Use GP?",
            width=120,
            button_type="success" if self.GP else "danger",
            active=self.GP,
        )
        self.GP_button.on_click(self.update_GP)

        # Turns red when the parameters are invalid; resets the sliders
        self.lc_isvalid = Button(label="Initial Parameters", width=150)
        self.lc_isvalid.on_click(self.reset_sliders)

        self.write2input_button = Button(label="Write current values", width=150)
        self.write2input_button.on_click(self.write2input)

        self.console_logs = Div(text=NO_ERRORS, width=1000, height=30)

        # Lightcurve and model
        self.lc_plot = figure(
            title=self._plot_title(),
            height=500,
            width=1200,
            toolbar_location="above",
            y_axis_location="left",
            x_axis_location=None,
        )
        self.lc_plot.scatter(
            x="phase", y="flux", source=self.lc_obs, size=5, color="black"
        )
        for col, colour, alpha in MODEL_LINES:
            self.lc_plot.line(
                x="phase", y=col, source=self.lc_obs, alpha=alpha, line_color=colour
            )

        # Residuals, with the GP over them
        self.lc_res_plot = figure(
            height=250,
            width=1200,
            toolbar_location=None,
            y_axis_location="left",
            x_range=self.lc_plot.x_range,
        )
        self.lc_res_plot.scatter(
            x="phase", y="res", source=self.lc_obs, size=5, color="red"
        )
        self.lc_res_plot.renderers += [
            Span(location=0, dimension="width", line_color="green", line_width=1)
        ]
        self.lc_res_plot.add_layout(
            Band(
                base="phase",
                lower="GP_lo",
                upper="GP_up",
                source=self.lc_obs,
                level="underlay",
                fill_alpha=0.3,
                line_width=0,
                line_color="black",
                fill_color="black",
            )
        )

        buttons = row(
            [
                self.lc_change_fname_button,
                self.complex_button,
                self.lc_isvalid,
                self.write2input_button,
            ]
        )
        controls = column(
            [
                self.console_logs,
                gridplot(self.par_sliders, ncols=2, toolbar_options={"logo": None}),
                Spacer(width=200, height=15, sizing_mode="scale_width"),
                gridplot(
                    self.par_sliders_complex, ncols=2, toolbar_options={"logo": None}
                ),
                Spacer(width=200, height=15, sizing_mode="scale_width"),
            ]
        )
        layout = row([column([buttons, self.lc_plot, self.lc_res_plot]), controls])
        return TabPanel(child=layout, title="Lightcurve Inspector")

    def _plot_title(self):
        ecl = self.current_eclipse
        return "{} --- Band: {}".format(ecl.lc.name, ecl.parent.label)

    def _blank_obs(self):
        """The current eclipse's data, with the model columns set to zero."""
        lc = self.current_eclipse.lc
        obs = DataFrame({"phase": lc.x, "flux": lc.y, "err": lc.ye})
        obs = obs.dropna(axis="index", how="any")
        for col in MODEL_COLUMNS:
            obs[col] = 0.0
        return obs

    # ------------------------------------------------------------------
    # Parameters
    # ------------------------------------------------------------------

    def update_par_ranges(self):
        """Set self.par_ranges, {name: (value, lower, upper)}, from the
        parameters of the current eclipse and those above it."""
        self.par_ranges = dict(DEFAULT_PARS)
        for name, param in self.current_eclipse.ancestor_param_dict.items():
            self.par_ranges[name] = (param.currVal, *slider_range(param))

    def reset_sliders(self):
        """Set the sliders back to the values and ranges in self.par_ranges."""
        log.debug("Resetting the sliders")
        for name, (value, lo, hi) in self.par_ranges.items():
            slider = self.sliders.get(name)
            if slider is not None:
                slider.value = value
                slider.start = lo
                slider.end = hi
        self.update_lc_model()

    def write2input(self):
        """Write the current parameter values back to the mcmc input file."""
        ecl = self.current_eclipse
        band = ecl.parent

        new_lines = {}
        for name, param in ecl.ancestor_param_dict.items():
            if name in ecl.node_par_names:
                key = "{}_{}".format(name, ecl.label)
            elif name in band.node_par_names:
                key = "{}_{}".format(name, band.label)
            else:
                key = name
            prior_type, p1, p2 = prior_spec(param)
            new_lines[key] = (
                "{:>10s} = {:>16.8f} {:>12} {:>16.8f} {:>16.8f} {:>12}\n".format(
                    key, param.currVal, prior_type, p1, p2, param.isVar
                )
            )

        with open(self.mcmc_fname, "r") as f:
            lines = f.readlines()

        with open(self.mcmc_fname, "w") as f:
            for line in lines:
                if not line.startswith("#"):
                    key = line.strip().split(" ")[0]
                    line = new_lines.get(key, line)
                    if key.lower() == "usegp":
                        line = "useGP = {}\n".format(int(self.GP_button.active))
                    elif key.lower() == "complex":
                        line = "complex = {}\n".format(int(self.complex))
                f.write(line)

        log.info("Wrote the current values for %s to %s", ecl.name, self.mcmc_fname)

    # ------------------------------------------------------------------
    # Callbacks
    # ------------------------------------------------------------------

    def _on_slider(self, attr, old, new):
        self.update_lc_model()

    def update_GP(self, active):
        self.GP = active
        self.GP_button.button_type = "success" if active else "danger"
        if active:
            self.recalc_GP_model()

    def update_complex(self, active):
        """Switch the complex BS sliders on or off."""
        log.debug("Complex BS %s", "on" if active else "off")
        self.complex = active
        self.complex_button.button_type = "success" if active else "danger"
        self.update_lc_model()

    def update_lc_obs(self, event):
        """Show the eclipse picked from the dropdown."""
        for ecl in self.eclipses:
            if ecl.lc.fname == event.item:
                self.current_eclipse = ecl
        log.debug("Showing %s", self.current_eclipse.lc.fname)

        self.lc_obs.data = self._blank_obs()
        self.update_par_ranges()
        self.lc_plot.title.text = self._plot_title()
        self.reset_sliders()

    def update_lc_model(self):
        """Copy the slider values into the model, and redraw it."""
        ecl = self.current_eclipse
        sliders = self.par_sliders + self.par_sliders_GP
        if self.complex:
            sliders = sliders + self.par_sliders_complex

        # Set the Params directly, rather than through the model's parameter
        # vector, which leaves out fixed parameters (isVar = 0)
        params = ecl.ancestor_param_dict
        old_vals = {name: param.currVal for name, param in params.items()}
        for slider in sliders:
            param = params.get(slider.name)
            if param is not None and param.currVal != slider.value:
                log.debug("%s: %.4f -> %.4f", slider.name, param.currVal, slider.value)
                param.currVal = slider.value

        try:
            components = ecl.calcComponents()
        except Exception as e:
            log.warning("Invalid model parameters: %s", e)
            self.console_logs.text = str(e)
            self.lc_change_fname_button.button_type = "danger"
            self.lc_isvalid.button_type = "danger"
            for name, val in old_vals.items():
                params[name].currVal = val
            return

        self.console_logs.text = NO_ERRORS
        self.lc_change_fname_button.button_type = "success"
        self.lc_isvalid.button_type = "success"

        obs = dict(self.lc_obs.data)
        obs["calc"], obs["wd"], obs["sec"], obs["bspot"], obs["disc"] = components[:5]
        obs["res"] = obs["flux"] - obs["calc"]
        self.lc_obs.data = obs

        if self.GP:
            self.recalc_GP_model()

    # ------------------------------------------------------------------
    # Gaussian process
    # ------------------------------------------------------------------

    def calcChangepoints(self):
        """Phases of the WD egress and ingress around each eclipse: where the
        extra GP amplitude switches off and on."""
        dphi, q, rwd, phi0 = (
            self.sliders[name].value for name in ("dphi", "q", "rwd", "phi0")
        )

        # Only recalculate the distance from mid-eclipse to the changepoints
        # when the parameters have changed significantly
        pars = np.array([dphi, q, rwd])
        if np.any(np.fabs(self._cp_pars - pars) / pars > 1.2):
            inc = roche.findi(q, dphi)
            phi3, phi4 = roche.wdphases(q, inc, rwd, ntheta=10)
            # half the eclipse width plus the length of the WD egress
            self._dist_cp = (dphi + phi4 - phi3) / 2.0
            self._cp_pars = pars
        dist_cp = self._dist_cp

        phase = np.asarray(self.lc_obs.data["phase"])
        eclipses = [
            e
            for e in range(int(np.floor(phase.min())), int(np.ceil(phase.max())) + 1)
            if phase.min() < e < 1 + phase.max()
        ]
        # [end of the previous eclipse, start of this one]
        return [[(e - 1) + dist_cp + phi0, e - dist_cp + phi0] for e in eclipses]

    def create_GP(self):
        """A GP whose kernel has extra amplitude outside the WD eclipses."""
        ampin_gp = np.exp(self.sliders["ln_ampin_gp"].value)
        ampout_gp = np.exp(self.sliders["ln_ampout_gp"].value)
        tau_gp = self.sliders["tau_gp"].value

        # Global flicker
        kernel = ampin_gp * g.kernels.Matern32Kernel(tau_gp**2)
        # inter-eclipse flicker
        for gap in self.calcChangepoints():
            kernel += ampout_gp * g.kernels.Matern32Kernel(tau_gp**2, block=gap)

        return g.GP(kernel, solver=g.HODLRSolver)

    def recalc_GP_model(self):
        """Draw the GP fitted to the residuals: mean +/- standard deviation."""
        obs = dict(self.lc_obs.data)
        phi = obs["phase"]

        gp = self.create_GP()
        gp.compute(phi)
        samples = gp.sample_conditional(obs["res"], phi, size=100)
        mu = np.mean(samples, axis=0)
        std = np.std(samples, axis=0)

        obs["GP_up"] = mu + std
        obs["GP_lo"] = mu - std
        self.lc_obs.data = obs


def parse_args(argv):
    """The arguments lfit-watch passes through ``bokeh serve --args``."""
    parser = argparse.ArgumentParser(prog="watch_app")
    parser.add_argument("input", nargs="?", default="mcmc_input.dat")
    parser.add_argument("--verbose", action="store_true")
    return parser.parse_args(argv)


if __name__ == "__main__":
    print("This app must be run within a bokeh server:")
    print("  lfit-watch mcmc_input.dat")
    print("Stopping!")
elif __name__.startswith("bokeh_app_"):
    # bokeh runs this file as a module named bokeh_app_<id>, and passes
    # `--args` through in sys.argv. Other apps import it for its helpers.
    args = parse_args(sys.argv[1:])
    if args.verbose:
        log.setLevel(logging.DEBUG)
    watcher = Watcher(args.input)
