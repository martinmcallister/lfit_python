"""
Bokeh app showing the lfit model of a CV as seen from Earth, with sliders for
the model parameters and for orbital phase.

Run it with ``lfit-cvview [mcmc_input.dat]``, which starts a bokeh server.
With an input file the sliders start at that file's values and span its
priors; without one they start at typical values.
"""

import argparse
import logging
import sys

import configobj
import lfit_rs as lfit
import numpy as np
from bokeh.events import Tap
from bokeh.layouts import column, gridplot, row
from bokeh.models import (
    BoxZoomTool,
    ColumnDataSource,
    Div,
    PanTool,
    Range1d,
    ResetTool,
    SaveTool,
    Span,
    WheelZoomTool,
)
from bokeh.models.widgets import Button, Dropdown, Slider, Toggle
from bokeh.plotting import curdoc, figure

# bokeh runs this file as a script, so imports must be absolute
from lfit_python.cv_scene import COMPLEX_PARNAMES, CV_PARNAMES, CVScene
from lfit_python.watch_app import (
    COMPLEX_PARS,
    DEFAULT_PARS,
    SIMPLE_PARS,
    slider_range,
)

log = logging.getLogger("lfit_cvview")

# (value, lower, upper) for each slider when there is no input file
CV_DEFAULTS = {
    "wdFlux": (0.05, 0.001, 0.2),
    "dFlux": (0.08, 0.001, 0.2),
    "sFlux": (0.06, 0.001, 0.2),
    "rsFlux": (0.01, 0.001, 0.2),
    "q": (0.1, 0.03, 0.5),
    "dphi": (0.04, 0.01, 0.1),
    "rdisc": (0.5, 0.2, 0.7),
    "ulimb": (0.28, 0.0, 1.0),
    "rwd": (0.02, 0.001, 0.1),
    "scale": (0.04, 0.001, 0.2),
    "az": (10.0, -90.0, 90.0),
    "fis": (0.1, 0.001, 1.0),
    "dexp": (1.0, 0.001, 2.0),
    "phi0": (0.0, -0.2, 0.2),
    **{name: DEFAULT_PARS[name] for name in COMPLEX_PARNAMES},
}

# Model lightcurve components: (column, label, colour, alpha), as in lfit-watch
LC_LINES = [
    ("total", "Total", "red", 1.0),
    ("wd", "White dwarf", "blue", 0.6),
    ("disc", "Disc", "magenta", 0.6),
    ("spot", "Bright spot", "green", 0.6),
    ("donor", "Donor", "brown", 0.6),
]
LC_PHASES = np.linspace(-0.5, 0.5, 1001)

# Shapes on the sky: (fill colour, line colour), in the colours of the
# lightcurve components
WD_STYLE = ("#7f9ee8", "blue")
DISC_STYLE = ("#f6d5f6", "magenta")
DONOR_STYLE = ("#d9b38c", "brown")
ECLIPSED_FILL = "#b8b8b8"  # eclipsed parts keep their outline colour
SPOT_COLOUR = "green"
STREAM_COLOUR = "#606060"
SEE_THROUGH_ALPHA = 0.3

PLAY_INTERVAL = 80  # ms between frames
PLAY_FRAMES = 200  # frames to cross the lightcurve plot's phase range

NO_ERRORS = "Model is valid."


class CVViewer:
    """A bokeh page showing the CV at one orbital phase, and its model
    lightcurve, with a slider for each model parameter and for phase."""

    def __init__(self, mcmc_fname=None):
        self.mcmc_fname = mcmc_fname
        self.eclipses = []
        self.complex = False
        self.phase_range = (-0.15, 0.15)
        if mcmc_fname is not None:
            self._read_input(mcmc_fname)
        self.update_par_ranges()

        self.scene = CVScene()
        self.lc_cv = None

        self.sky_shapes = ColumnDataSource(
            dict(xs=[], ys=[], fill=[], line=[], alpha=[])
        )
        self.sky_stream = ColumnDataSource(dict(x=[], y=[]))
        self.sky_spot = ColumnDataSource(dict(x=[], y=[]))
        self.lc = ColumnDataSource(
            dict(phase=LC_PHASES, **{col: np.zeros_like(LC_PHASES) for col, *_ in LC_LINES})
        )

        doc = curdoc()
        doc.add_root(self._build_page())
        doc.title = "CV Model Viewer"
        self._play_callback = None
        self.update_model()
        log.debug("Page ready")

    def _read_input(self, mcmc_fname):
        """Read the eclipses to take parameter values and ranges from."""
        # import here: it reads every lightcurve in the input file
        from lfit_python.cv_model import construct_model

        log.debug("Reading %s", mcmc_fname)
        input_dict = configobj.ConfigObj(mcmc_fname)
        self.complex = bool(int(input_dict.get("complex", 0)))
        self.phase_range = (
            float(input_dict.get("phi_start", self.phase_range[0])),
            float(input_dict.get("phi_end", self.phase_range[1])),
        )
        model = construct_model(mcmc_fname)
        self.eclipses = list(model.search_node_type("Eclipse"))

    # ------------------------------------------------------------------
    # Page construction
    # ------------------------------------------------------------------

    def _make_sliders(self, titles, nsteps):
        sliders = []
        for name, title in titles.items():
            value, lo, hi = self.par_ranges[name]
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
            slider.on_change("value_throttled", self._on_par_slider)
            sliders.append(slider)
        return sliders

    def _build_sky_plot(self):
        """The CV on the sky, in units of the binary separation."""
        # equal scales on both axes: 0.0035 separations per pixel
        width, height = 900, 340
        half_x, half_y = 0.0035 * width / 2, 0.0035 * height / 2
        plot = figure(
            title="The CV seen from Earth (colours as in the lightcurve; grey: eclipsed)",
            frame_width=width,
            frame_height=height,
            x_range=Range1d(-half_x, half_x),
            y_range=Range1d(-half_y, half_y),
            tools=[
                PanTool(),
                WheelZoomTool(),
                BoxZoomTool(match_aspect=True),
                ResetTool(),
                SaveTool(),
            ],
            toolbar_location="above",
        )
        plot.grid.visible = False
        plot.xaxis.axis_label = "separations"
        plot.patches(
            xs="xs",
            ys="ys",
            source=self.sky_shapes,
            fill_color="fill",
            fill_alpha="alpha",
            line_color="line",
            line_width=1.2,
        )
        plot.line(
            x="x",
            y="y",
            source=self.sky_stream,
            line_color=STREAM_COLOUR,
            line_width=1.2,
        )
        plot.line(
            x="x",
            y="y",
            source=self.sky_spot,
            line_color=SPOT_COLOUR,
            line_width=4,
            line_cap="round",
        )
        return plot

    def _build_lc_plot(self, x_range):
        plot = figure(
            title="Model lightcurve (click to set the phase)",
            frame_width=900,
            frame_height=260,
            x_range=x_range,
            tools="xpan,xwheel_zoom,box_zoom,reset,save",
            toolbar_location="above",
        )
        plot.xaxis.axis_label = "orbital phase"
        plot.yaxis.axis_label = "flux"
        for col, label, colour, alpha in LC_LINES:
            plot.line(
                x="phase",
                y=col,
                source=self.lc,
                line_color=colour,
                line_alpha=alpha,
                legend_label=label,
            )
        plot.legend.location = "bottom_right"
        plot.legend.click_policy = "hide"
        self.phase_marker = Span(
            location=0.0, dimension="height", line_color="black", line_dash="dashed"
        )
        plot.add_layout(self.phase_marker)
        plot.on_event(Tap, self._on_lc_tap)
        return plot

    def _build_page(self):
        self.par_sliders = self._make_sliders(SIMPLE_PARS, 400)
        self.par_sliders_complex = self._make_sliders(COMPLEX_PARS, 200)
        self.sliders = {s.name: s for s in self.par_sliders + self.par_sliders_complex}

        self.sky_plot = self._build_sky_plot()
        self.lc_x_range = Range1d(*self.phase_range)
        self.lc_plot = self._build_lc_plot(self.lc_x_range)

        self.phase_slider = Slider(
            title="Orbital phase",
            start=-0.5,
            end=0.5,
            value=0.0,
            step=0.0005,
            width=600,
            format="0.0000",
        )
        self.phase_slider.on_change("value", self._on_phase)

        self.play_button = Toggle(label="▶ Play", width=90, button_type="primary")
        self.play_button.on_click(self.toggle_play)

        self.see_through = Toggle(label="See-through donor", width=150)
        self.see_through.on_click(lambda active: self.redraw())

        self.complex_button = Toggle(
            label="Complex BS?",
            width=120,
            button_type="success" if self.complex else "danger",
            active=self.complex,
        )
        self.complex_button.on_click(self.update_complex)

        self.reset_button = Button(label="Initial Parameters", width=150)
        self.reset_button.on_click(self.reset_sliders)

        self.messages = Div(text=NO_ERRORS, width=420, height=40)

        buttons = [self.complex_button, self.reset_button]
        if len(self.eclipses) > 1:
            menu = [(ecl.lc.fname, ecl.lc.fname) for ecl in self.eclipses]
            self.eclipse_menu = Dropdown(
                label="Parameters from: " + self.current_eclipse.lc.fname,
                button_type="success",
                menu=menu,
                width=420,
            )
            self.eclipse_menu.on_click(self.choose_eclipse)
            buttons = [self.eclipse_menu, row(buttons)]
        else:
            buttons = [row(buttons)]

        phase_controls = row(
            [self.phase_slider, self.play_button, self.see_through]
        )
        views = column([self.sky_plot, phase_controls, self.lc_plot])
        controls = column(
            [
                *buttons,
                self.messages,
                gridplot(self.par_sliders, ncols=2, toolbar_options={"logo": None}),
                Div(text="<b>Complex bright spot</b>"),
                gridplot(
                    self.par_sliders_complex, ncols=2, toolbar_options={"logo": None}
                ),
            ]
        )
        return row([views, controls])

    # ------------------------------------------------------------------
    # Parameters
    # ------------------------------------------------------------------

    @property
    def current_eclipse(self):
        return self.eclipses[self._eclipse_idx] if self.eclipses else None

    def update_par_ranges(self, eclipse_idx=0):
        """Set self.par_ranges, {name: (value, lower, upper)}, from an eclipse
        in the input file, or from the defaults if there is none."""
        self._eclipse_idx = eclipse_idx
        self.par_ranges = dict(CV_DEFAULTS)
        if self.eclipses:
            params = self.current_eclipse.ancestor_param_dict
            for name, param in params.items():
                if name in self.par_ranges:
                    self.par_ranges[name] = (param.currVal, *slider_range(param))

    def reset_sliders(self):
        """Set the sliders back to the values and ranges in self.par_ranges."""
        for name, (value, lo, hi) in self.par_ranges.items():
            slider = self.sliders[name]
            slider.update(start=lo, end=hi, value=value)
        self.update_model()

    def model_pars(self):
        """The lfit parameter list from the sliders: 14, or 18 with the
        complex bright spot."""
        names = CV_PARNAMES + (COMPLEX_PARNAMES if self.complex else ())
        return [self.sliders[name].value for name in names]

    # ------------------------------------------------------------------
    # Callbacks
    # ------------------------------------------------------------------

    def _on_par_slider(self, attr, old, new):
        self.update_model()

    def _on_phase(self, attr, old, new):
        self.phase_marker.location = new
        self.redraw()

    def _on_lc_tap(self, event):
        if event.x is not None:
            self.phase_slider.value = float(np.clip(event.x, -0.5, 0.5))

    def update_complex(self, active):
        self.complex = active
        self.complex_button.button_type = "success" if active else "danger"
        self.update_model()

    def choose_eclipse(self, event):
        """Take the parameters from the eclipse picked from the dropdown."""
        names = [ecl.lc.fname for ecl in self.eclipses]
        self.update_par_ranges(names.index(event.item))
        self.eclipse_menu.label = "Parameters from: " + event.item
        self.reset_sliders()

    def toggle_play(self, active):
        """Step the phase across the lightcurve plot's range, repeatedly."""
        doc = curdoc()
        if active:
            self.play_button.label = "❚❚ Pause"
            self._play_callback = doc.add_periodic_callback(
                self._play_step, PLAY_INTERVAL
            )
        else:
            self.play_button.label = "▶ Play"
            if self._play_callback is not None:
                doc.remove_periodic_callback(self._play_callback)
                self._play_callback = None

    def _play_step(self):
        lo = max(self.lc_x_range.start, -0.5)
        hi = min(self.lc_x_range.end, 0.5)
        phase = self.phase_slider.value + (hi - lo) / PLAY_FRAMES
        if not lo <= phase <= hi:
            phase = lo
        self.phase_slider.value = phase

    # ------------------------------------------------------------------
    # Drawing
    # ------------------------------------------------------------------

    def update_model(self):
        """Rebuild the scene and the lightcurve from the sliders."""
        pars = self.model_pars()
        try:
            self.scene.update(pars)
            if self.lc_cv is None:
                self.lc_cv = lfit.CV(pars)
            width = np.full_like(LC_PHASES, LC_PHASES[1] - LC_PHASES[0])
            total = self.lc_cv.calcFlux(pars, LC_PHASES, width)
        except Exception as e:
            log.warning("Invalid model parameters: %s", e)
            self.messages.text = "<b style='color:#c0392b'>Invalid parameters:</b> {}".format(e)
            self.reset_button.button_type = "danger"
            return

        self.messages.text = NO_ERRORS + " Inclination {:.2f}°".format(self.scene.incl)
        self.reset_button.button_type = "success"
        cv = self.lc_cv
        self.lc.data = dict(
            phase=LC_PHASES,
            total=total,
            wd=cv.ywd,
            disc=cv.yd,
            spot=cv.ys,
            donor=cv.yrs,
        )
        self.redraw()

    def redraw(self):
        """Draw the scene at the phase on the slider."""
        if self.scene.pars is None:
            return
        view = self.scene.render(self.phase_slider.value)

        donor_alpha = SEE_THROUGH_ALPHA if self.see_through.active else 1.0
        donor = (view["donor"], DONOR_STYLE, donor_alpha)
        # far to near; the white dwarf goes over the disc, as in the model
        shapes = [
            (view["disc"], DISC_STYLE, 1.0),
            (view["disc_eclipsed"], (ECLIPSED_FILL, DISC_STYLE[1]), 1.0),
            (view["wd"], WD_STYLE, 1.0),
            (view["wd_eclipsed"], (ECLIPSED_FILL, WD_STYLE[1]), 1.0),
        ]
        shapes = shapes + [donor] if view["donor_in_front"] else [donor] + shapes
        shapes = [shape for shape in shapes if len(shape[0])]

        self.sky_shapes.data = dict(
            xs=[outline[:, 0] for outline, _, _ in shapes],
            ys=[outline[:, 1] for outline, _, _ in shapes],
            fill=[style[0] for _, style, _ in shapes],
            line=[style[1] for _, style, _ in shapes],
            alpha=[alpha for _, _, alpha in shapes],
        )
        self.sky_stream.data = dict(x=view["stream"][:, 0], y=view["stream"][:, 1])
        self.sky_spot.data = dict(x=view["spot"][:, 0], y=view["spot"][:, 1])

def parse_args(argv):
    """The arguments lfit-cvview passes through ``bokeh serve --args``."""
    parser = argparse.ArgumentParser(prog="cvview_app")
    parser.add_argument("input", nargs="?", default=None)
    parser.add_argument("--verbose", action="store_true")
    return parser.parse_args(argv)


if __name__ == "__main__":
    print("This app must be run within a bokeh server:")
    print("  lfit-cvview [mcmc_input.dat]")
    print("Stopping!")
elif __name__.startswith("bokeh_app_"):
    args = parse_args(sys.argv[1:])
    if args.verbose:
        log.setLevel(logging.DEBUG)
    viewer = CVViewer(args.input)
