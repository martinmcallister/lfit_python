"""Uses the output fluxes of a White Dwarf from an MCMC chain, and uses them
to calculate the limb darkening coefficient that should be used when fitting
that body. Data is typically not sensitive enough to this to fit it
independantly, so a few iterations through this script should aid in the
science.
"""

import numpy as np
from scipy.interpolate import RectBivariateSpline

from . import DATA_DIR


def ld(band, logg, teff, law="linear"):
    assert band in ["u", "g", "r", "i", "z"]
    assert law in ["linear", "quad", "sqr"]

    filename = DATA_DIR / "Gianninas13" / f"ld_coeffs_{band}.txt"
    data = np.loadtxt(filename)
    x = data[
        :, 0
    ]  # logg (grid increments through all teffs at a single logg, then +logg)
    y = data[:, 1]  # teff
    t1 = np.unique(y)  # unique temps
    g1 = np.unique(x)  # unique loggs
    nt = len(t1)
    ng = len(g1)

    z0 = data[:, 2]  # linear ld coefficient
    z1 = data[:, 3]  # first quad term
    z2 = data[:, 4]  # 2nd quad term
    z3 = data[:, 5]  # first square-root term
    z4 = data[:, 6]  # second square-root term

    # func = SmoothBivariateSpline(x,y,z)
    # return func(logg,teff)[0]
    if law == "linear":
        func = RectBivariateSpline(g1, t1, z0.reshape((ng, nt)), kx=3, ky=3)
        return func(logg, teff)[0, 0]
    elif law == "quad":
        funca = RectBivariateSpline(g1, t1, z1.reshape((ng, nt)), kx=3, ky=3)
        funcb = RectBivariateSpline(g1, t1, z2.reshape((ng, nt)), kx=3, ky=3)
        return (funca(logg, teff)[0, 0], funcb(logg, teff)[0, 0])
    elif law == "sqr":
        funca = RectBivariateSpline(g1, t1, z3.reshape((ng, nt)), kx=3, ky=3)
        funcb = RectBivariateSpline(g1, t1, z4.reshape((ng, nt)), kx=3, ky=3)
        return (funca(logg, teff)[0, 0], funcb(logg, teff)[0, 0])
