"""
Plotting routines for lfit models and MCMC chains.
"""

import os
from random import choice

import corner
import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
import seaborn
from matplotlib.font_manager import FontProperties
from matplotlib.ticker import MaxNLocator

from .styles import STYLE

# Lightcurve figure sizes in inches, named after the journal page layout they
# fit. Widths are an MNRAS column (240pt) and the full text width (504pt).
FIGSIZES = {
    "one-column": (3.32, 4.0),
    "two-column": (7.0, 5.5),
}


def parse_figsize(value):
    """Turn a figure size into a (width, height) tuple in inches.

    value may be a name from FIGSIZES ("one-column" or "two-column"), a
    "WIDTH,HEIGHT" string, a (width, height) pair, or None (the style's
    default size, which is the two-column one).
    """
    if value is None:
        return None
    if isinstance(value, str):
        if value in FIGSIZES:
            return FIGSIZES[value]
        try:
            width, height = (float(v) for v in value.split(","))
        except ValueError:
            raise ValueError(
                "figsize must be one of {} or WIDTH,HEIGHT in inches, not {!r}".format(
                    ", ".join(FIGSIZES), value
                )
            ) from None
    else:
        width, height = value
    if width <= 0 or height <= 0:
        raise ValueError("figsize must be positive, not {!r}".format(value))
    return (float(width), float(height))


class EdgePrunedLocator(MaxNLocator):
    """A MaxNLocator that drops ticks too close to one edge of the axis.

    Used where two panels share an edge (hspace=0): a tick label sitting on
    that edge sticks out into the next panel and collides with its labels.
    Ticks are dropped if their label would cross ``edge`` ("lower" or
    "upper"), worked out from the tick label size and the axes height, so it
    keeps working when the figure is resized or zoomed.
    """

    def __init__(self, edge, nbins="auto", labelsize=None, **kwargs):
        if edge not in ("lower", "upper"):
            raise ValueError("edge must be 'lower' or 'upper'")
        self.edge = edge
        if labelsize is None:
            labelsize = plt.rcParams["ytick.labelsize"]
        # in points; "small" and the like are resolved against font.size
        self.labelsize = FontProperties(size=labelsize).get_size_in_points()
        super().__init__(nbins=nbins, **kwargs)

    def _edge_fraction(self):
        """Half a tick label's height, as a fraction of the axes height."""
        axis = self.axis
        if axis is None or axis.axes is None:
            return 0.05
        ax = axis.axes
        height_pts = ax.bbox.height * 72.0 / ax.figure.dpi
        if height_pts <= 0:
            return 0.05
        # half the label height, plus a little breathing room
        return 0.7 * self.labelsize / height_pts

    def tick_values(self, vmin, vmax):
        locs = super().tick_values(vmin, vmax)
        lo, hi = min(vmin, vmax), max(vmin, vmax)
        margin = self._edge_fraction() * (hi - lo)
        if self.edge == "lower":
            return locs[locs > lo + margin]
        return locs[locs < hi - margin]


def nxdraw(model):
    """Draw a hierarchical node map of a model."""

    # Build the network
    G = model.create_tree()
    pos = hierarchy_pos(G)

    # Figure has two inches of width per node
    figsize = (2 * float(G.number_of_nodes()), 8.0)
    print("Figure will be {}".format(figsize))

    _, ax = plt.subplots(figsize=figsize)
    nx.draw(G, ax=ax, pos=pos, with_labels=True, node_color="grey", font_weight="heavy")

    plt.show()


def hierarchy_pos(G, root=None, width=1.0, vert_gap=0.2, vert_loc=0, xcenter=0.5):
    """
    From Joel's answer at https://stackoverflow.com/a/29597209/2966723.
    Licensed under Creative Commons Attribution-Share Alike

    If the graph is a tree this will return the positions to plot this in a
    hierarchical layout.

    G: the graph (must be a tree)

    root: the root node of current branch
    - if the tree is directed and this is not given,
    the root will be found and used
    - if the tree is directed and this is given, then
    the positions will be just for the descendants of this node.
    - if the tree is undirected and not given,
    then a random choice will be used.

    width: horizontal space allocated for this branch - avoids overlap with
    other branches

    vert_gap: gap between levels of hierarchy

    vert_loc: vertical location of root

    xcenter: horizontal location of root
    """
    if not nx.is_tree(G):
        fail_msg = "cannot use hierarchy_pos on a graph that is not a tree"
        raise TypeError(fail_msg)

    if root is None:
        if isinstance(G, nx.DiGraph):
            # Allows back compatibility with nx version 1.11
            root = next(iter(nx.topological_sort(G)))
        else:
            root = choice(list(G.nodes))

    return _hierarchy_pos(G, root, width, vert_gap, vert_loc, xcenter)


def _hierarchy_pos(
    G, root, width=1.0, vert_gap=0.2, vert_loc=0, xcenter=0.5, pos=None, parent=None
):
    """
    see hierarchy_pos docstring for most arguments

    pos: a dict saying where all nodes go if they have been assigned
    parent: parent of this branch. - only affects it if non-directed

    """

    if pos is None:
        pos = {root: (xcenter, vert_loc)}
    else:
        pos[root] = (xcenter, vert_loc)

    children = list(G.neighbors(root))

    if not isinstance(G, nx.DiGraph) and parent is not None:
        children.remove(parent)

    if len(children) != 0:
        dx = width / len(children)
        nextx = xcenter - width / 2 - dx / 2
        for child in children:
            nextx += dx
            pos = _hierarchy_pos(
                G,
                child,
                width=dx,
                vert_gap=vert_gap,
                vert_loc=vert_loc - vert_gap,
                xcenter=nextx,
                pos=pos,
                parent=root,
            )

    return pos


def plot_eclipse(
    ecl_node, save=False, figsize=None, fname=None, save_dir=".", ext=".pdf"
):
    """Create a plot of the eclipse's data.

    If save is True, a copy of the figure is saved.

    If fname is defined, save the figure with that filename. Otherwise,
    infer one from the data filename.

    figsize is anything parse_figsize takes; it defaults to the size in the
    lfit_python style sheet.
    """
    # Generate the lightcurve of the total, and the components.
    flx = ecl_node.cv.calcFlux(ecl_node.cv_parlist, ecl_node.lc.x, ecl_node.lc.w)
    wd_flx = ecl_node.cv.ywd
    sec_flx = ecl_node.cv.yrs
    BS_flx = ecl_node.cv.ys
    disc_flx = ecl_node.cv.yd

    # Start the plotting area
    plt.style.use(STYLE)
    fig, axs = plt.subplots(
        2, sharex=True, figsize=parse_figsize(figsize), height_ratios=(2, 1)
    )

    # Plot the data first. Also do errors
    axs[0].errorbar(
        ecl_node.lc.x,
        ecl_node.lc.y,
        yerr=ecl_node.lc.ye,
        linestyle="none",
        ecolor="grey",
        zorder=1,
    )
    axs[0].step(ecl_node.lc.x, ecl_node.lc.y, where="mid", color="black")

    # Plot the model over the data
    axs[0].plot(ecl_node.lc.x, wd_flx, color="lightblue", label="WD")
    axs[0].plot(ecl_node.lc.x, sec_flx, color="magenta", label="Sec")
    axs[0].plot(ecl_node.lc.x, BS_flx, color="darkblue", label="BS")
    axs[0].plot(ecl_node.lc.x, disc_flx, color="brown", label="Disc")
    axs[0].plot(ecl_node.lc.x, flx, color="red")
    axs[0].legend(loc="lower right")

    # Plot the errorbars
    axs[1].errorbar(
        ecl_node.lc.x,
        ecl_node.lc.y - flx,
        yerr=ecl_node.lc.ye,
        linestyle="none",
        ecolor="grey",
        zorder=1,
    )
    axs[1].step(ecl_node.lc.x, ecl_node.lc.y - flx, where="mid", color="black")

    # 0 residuals line, to guide the eye
    axs[1].axhline(0.0, linestyle="--", color="black", alpha=0.7, zorder=0)

    # Labelling. Bottom one gets the x label
    axs[0].set_ylabel("Flux (mJy)")
    axs[1].set_xlabel("Orbital Phase")
    axs[1].set_ylabel("Residuals (mJy)")

    # The panels touch, so keep tick labels away from the shared edge,
    # where they would collide with the other panel's.
    axs[0].yaxis.set_major_locator(EdgePrunedLocator("lower"))
    axs[1].yaxis.set_major_locator(EdgePrunedLocator("upper", nbins=4))

    # Arrange the figure on the page
    plt.tight_layout()
    fig.subplots_adjust(hspace=0)
    fig.align_ylabels(axs)

    if save:
        # Check that save_dir exists
        if not os.path.isdir(save_dir):
            os.mkdir(save_dir)

        # If we didnt get told to use a certain fname, use this node's name
        if fname is None:
            fname = ecl_node.lc.name.replace(".calib", "")
            fname = fname.replace(".txt", "")
            fname += ext

        # Make the filename
        fname = "/".join([save_dir, fname])

        # If the user specified a path like './figs/', then the above could
        # return './figs//Eclipse_N.pdf'; I want to be robust against that.
        while "//" in fname:
            fname = fname.replace("//", "/")

        plt.savefig(fname)

    return fig, axs


def plot_GP_eclipse(
    ecl_node, save=False, figsize=None, fname=None, save_dir=".", ext=".pdf"
):
    """Plot my data. Returns fig, ax

    If save is True, save the figures.
    Figsize is passed to matplotlib.
    """

    # Get the figure and axes from the eclipse
    fig, ax = plot_eclipse(ecl_node, False, figsize, fname, save_dir, ext)

    # Get the residuals of the model
    residuals = ecl_node.lc.y - ecl_node.calcFlux()

    # Create the GP of this eclipse
    gp = ecl_node.create_GP()
    # Compute the GP
    gp.compute(ecl_node.lc.x, ecl_node.lc.ye)

    # Draw samples from the GP
    samples = gp.sample_conditional(residuals, ecl_node.lc.x, size=300)

    # Get the mean, mu, standard deviation, and
    mu = np.mean(samples, axis=0)
    std = np.std(samples, axis=0)

    ax[1].fill_between(
        ecl_node.lc.x,
        mu + (1.0 * std),
        mu - (1.0 * std),
        color="r",
        alpha=0.4,
        zorder=20,
    )

    if save:
        # Check that save_dir exists
        if not os.path.isdir(save_dir):
            os.mkdir(save_dir)

        # If we didnt get told to use a certain fname, use this node's name
        if fname is None:
            fname = ecl_node.lc.name.replace(".calib", "")
            fname = fname.replace(".txt", "")
            fname += ext

        # Make the filename
        fname = "/".join([save_dir, fname])

        # If the user specified a path like './figs/', then the above could
        # return './figs//Eclipse_N.pdf'; I want to be robust against that.
        while "//" in fname:
            fname = fname.replace("//", "/")

        plt.savefig(fname)

    return fig, ax


def plot_model(model, show, *args, **kwargs):
    """Calls the relevant plotter for each eclipse contained in the model.
    Passes *args and **kwargs to it.

    Inputs:
    -------
      model, Node:
        The model to be plotted. This will be queried for child Eclipse nodes,
        which will then be passed to the plot_eclipse and plot_GP_eclipse funcs
      show, Bool:
        If show is True, call plt.show(). Otherwise, just save the figures
      args, kwargs:
        Passed to the plot_eclipse and plot_GP_eclipse functions.

    Returns:
    --------
      None.
    """

    eclipses = model.search_node_type("Eclipse")
    for eclipse in eclipses:
        if str(eclipse.__class__.__name__) in ["SimpleEclipse", "ComplexEclipse"]:
            fig, ax = plot_eclipse(eclipse, *args, **kwargs)
        elif str(eclipse.__class__.__name__) in ["SimpleGPEclipse", "ComplexGPEclipse"]:
            fig, ax = plot_GP_eclipse(eclipse, *args, **kwargs)

        if show:
            plt.show()

        plt.close()
        del fig
        del ax


def thumbPlot(chain, labels, **kwargs):
    seaborn.set(style="ticks")
    seaborn.set_style({"xtick.direction": "in", "ytick.direction": "in"})
    fig = corner.corner(
        chain,
        labels=labels,
        bins=30,
        quantiles=[0.16, 0.5, 0.84],
        show_titles=True,
        title_fmt=".1e",
        label_kwargs=dict(fontsize=18),
        **kwargs,
    )
    return fig


def plot_pocomc_run(results, fname):
    """Plot how a pocoMC run progressed, one diagnostic per panel against
    iteration, and save the figure to fname.

    results is the sampler's ``results`` dict.
    """
    panels = [
        ("beta", r"$\beta$"),
        ("logz", r"$\ln Z$"),
        ("ess", "ESS"),
        ("accept", "acceptance"),
        ("steps", "MCMC steps"),
        ("calls", "likelihood calls"),
    ]
    panels = [(key, label) for key, label in panels if key in results]
    fig, axes = plt.subplots(
        len(panels), 1, sharex=True, figsize=(6, 1.6 * len(panels)), squeeze=False
    )
    for ax, (key, label) in zip(axes[:, 0], panels):
        values = np.ravel(results[key])
        ax.plot(np.arange(len(values)), values, color="k")
        ax.set_ylabel(label)
    axes[-1, 0].set_xlabel("iteration")
    fig.tight_layout()
    fig.savefig(fname)
    plt.close(fig)


def plotchains(chain, npar, alpha=0.2):
    nwalkers, nsteps, npars = chain.shape
    fig = plt.figure()
    for i in range(nwalkers):
        plt.plot(chain[i, :, npar], alpha=alpha, color="k")
    return fig


def rebin(xbins, x, y, e=None, weighted=True, errors_from_rms=False):
    digitized = np.digitize(x, xbins)
    xbin = []
    ybin = []
    ebin = []
    for i in range(0, len(xbins)):
        bin_y_vals = y[digitized == i]
        bin_x_vals = x[digitized == i]
        if e is not None:
            bin_e_vals = e[digitized == i]
        if weighted:
            if e is None:
                raise Exception("Cannot compute weighted mean without errors")
            weights = 1.0 / bin_e_vals**2
            xbin.append(np.sum(weights * bin_x_vals) / np.sum(weights))
            ybin.append(np.sum(weights * bin_y_vals) / np.sum(weights))
            if errors_from_rms:
                ebin.append(np.std(bin_y_vals))
            else:
                ebin.append(np.sqrt(1.0 / np.sum(weights)))
        else:
            xbin.append(bin_x_vals.mean())
            ybin.append(bin_y_vals.mean())
            if errors_from_rms:
                ebin.append(np.std(bin_y_vals))
            else:
                ebin.append(np.sqrt(np.sum(bin_e_vals**2)) / len(bin_e_vals))
    xbin = np.array(xbin)
    ybin = np.array(ybin)
    ebin = np.array(ebin)
    return (xbin, ybin, ebin)
