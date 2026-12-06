"""
Convert lfit model parameters (q, dphi, rwd) into physical system parameters,
using white dwarf mass-radius relations.
"""

import os

import numpy as np
import roche
from astropy import constants as const
from astropy import units
from scipy import interpolate as interp
from scipy.optimize import brentq


def read_wood_file(filename):
    """The Wood 1995 thick H layer models (CO)
    returns temp and radius in K and solar units"""
    x, y = np.loadtxt(filename, usecols=(5, 6)).T
    temp = 10**y * units.K
    radius = 10**x * units.R_sun / const.R_sun.to(units.cm).value
    # must reverse so temp increases...
    return temp[::-1], radius[::-1]


def read_panei_file(filename):
    x, y = np.loadtxt(filename, usecols=(1, 2)).T
    temp = 10**y * units.K
    radius = 10**x * units.R_sun / const.R_sun.to(units.cm).value
    temp, mass, radius = np.loadtxt(filename).T
    temp = 1000 * temp * units.K
    mass = mass * units.M_sun
    radius = radius * units.R_sun / 100
    return temp, mass, radius


def hamada_mr(baseDir):
    """Hamada-Salpeter 0 Kelvin Mass-radius relation"""
    filename = os.path.join(baseDir, "Hamada/mr_hamada.dat")
    mass, radius = np.loadtxt(filename, usecols=(0, 5)).T
    # sort out units
    mass, radius = mass * units.M_sun, radius * units.R_sun / 100.0
    # return function which interpolates these points linearly
    return interp.interp1d(mass, radius, kind="linear")


def panei_mr(targetTemp, baseDir):
    """given a target temp, returns a function giving
    radius as a function of mass.
    function is derived from cubic interpolation of Panei models"""
    assert np.all(
        (targetTemp >= 5000.0 * units.K) & (targetTemp < 45000.0 * units.K)
    ), "Model invalid at temps less than 4000 or greater than 45,000 K"

    # read panei model grid in
    teffs, masses, radii = read_panei_file(
        os.path.join(baseDir, "Panei/12C-MR-H-He/12C-MR-H-He.dat")
    )

    # this function interpolates to give radius as function of temp, mass
    # (spline is fit to plain numbers: K, Msun and Rsun)
    func = interp.SmoothBivariateSpline(
        teffs.to_value(units.K),
        masses.to_value(units.M_sun),
        radii.to_value(units.R_sun),
    )

    # this function specifies the target temp to give just radius (Rsun)
    # as fn of mass (Msun)
    teff = targetTemp.to_value(units.K)
    f2 = lambda x: func(teff, x, grid=False)
    return f2


def panei_he_mr(targetTemp, baseDir):
    """given a target temp, returns a function giving
    radius as a function of mass.
    function is derived from cubic interpolation of Panei models"""
    assert np.all(
        (targetTemp >= 4000.0 * units.K) & (targetTemp < 20000.0 * units.K)
    ), "Model invalid at temps less than 4000 or greater than 45,000 K"

    # read panei model grid in
    teffs, masses, radii = read_panei_file(
        os.path.join(baseDir, "Panei/othercores/04He-MR-H.dat")
    )

    # this function interpolates to give radius as function of temp, mass
    # (spline is fit to plain numbers: K, Msun and Rsun)
    func = interp.SmoothBivariateSpline(
        teffs.to_value(units.K),
        masses.to_value(units.M_sun),
        radii.to_value(units.R_sun),
    )

    # this function specifies the target temp to give just radius (Rsun)
    # as fn of mass (Msun)
    teff = targetTemp.to_value(units.K)
    f2 = lambda x: func(teff, x, grid=False)
    return f2


def wood_mr(targetTemp, baseDir):
    """given a target temp, returns a function giving
    radius as a function of mass.

    function is derived from cubic interpolation of wood models"""
    files = [
        "Wood95/co040.2.04dt1",
        "Wood95/co050.2.04dt1",
        "Wood95/co060.2.04dt1",
        "Wood95/co070.2.04dt1",
        "Wood95/co080.2.04dt1",
        "Wood95/co090.2.04dt1",
        "Wood95/co100.2.04dt1",
    ]
    m = np.array([0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0]) * units.M_sun
    r = []
    for file in files:
        temp, rad = read_wood_file(os.path.join(baseDir, file))
        # linear interpolation to find radius at this mass, temp
        r.append(
            np.interp(
                targetTemp.to_value(units.K),
                temp.to_value(units.K),
                rad.to_value(units.R_sun),
            )
        )

    # fix units
    r = np.array(r) * units.R_sun

    # now return function which interpolates m,r arrays cubically
    return interp.interp1d(m, r, kind="cubic")


def geoFunc(mtest, scaled_mass, rw_a):
    """given a scaled mass thingy and rw/a, returns a radius in solar units"""
    a3 = scaled_mass * mtest * units.M_sun
    a = a3 ** (1.0 / 3.0)
    rtest = rw_a * a
    return rtest.to(units.R_sun).value


def find_wdmass(wdtemp, scaled_mass, rw_a, baseDir, model="hamada"):
    """for a given white dwarf mass we have two estimates of the white dwarf radius:
    one from WD theoretical models, and one from the scaled_mass (which gives a)
    and rw_a - this is the geometric mass.

    this routine finds the white dwarf mass where these estimates agree, if
    one exists."""
    assert model in ["hamada", "wood", "panei", "panei_he"], (
        "Model %s not recognised" % model
    )
    limits = {
        "hamada": [0.14, 1.44],
        "wood": [0.4, 1.0],
        "panei": [0.4, 1.2],
        "panei_he": [0.24, 0.505],
    }

    mlo, mhi = limits[model]

    if model == "hamada":
        rwdFunc = hamada_mr(baseDir)
    elif model == "wood":
        rwdFunc = wood_mr(wdtemp, baseDir)
    elif model == "panei_he":
        rwdFunc = panei_he_mr(wdtemp, baseDir)
    else:
        rwdFunc = panei_mr(wdtemp, baseDir)

    # scipys brentq finds the root of a function - in this case
    # a function which returns the difference in predicted radius at
    # a given mass.
    # geoFunc gives the geometric soln for WD radius at a given mass
    # this function = 0 when two estimates agree
    funcToSolve = lambda x: geoFunc(x, scaled_mass, rw_a) - rwdFunc(x)

    # first we'll check that it actually changes sign between the two
    # limits of our model. Otherwise it has no root!
    valAtLoLimit = funcToSolve(mlo)
    valAtHiLimit = funcToSolve(mhi)
    if np.sign(valAtLoLimit * valAtHiLimit) > 0:
        # get here only when they are the same sign
        raise Exception("No valid solution for this model")

    # OK, there should be a solution: return it
    return brentq(funcToSolve, mlo, mhi) * units.M_sun


def logg(m, r):
    MSUN = 1.9891e30
    RSUN = 6.95508e8
    G = 6.67384e-11 * 1000  # cgs units

    try:
        m = m.value * MSUN * 1000  # cgs units
        r = r.value * RSUN * 100  # cgs units
    except:
        m = m * MSUN * 1000  # cgs units
        r = r * RSUN * 100  # cgs units
    return np.log10(G * m / (r * r))


def solve(input_data, baseDir, helium=False):
    q, dphi, rw, twd, p = input_data

    # Kepler's law gives a quantity related to wd mass and separation, a
    # scaled_mass = a**3/M_wd. I call this the scaled mass.
    scaled_mass = const.G * (1 + q) * p**2 / 4.0 / np.pi**2

    # convert white dwarf radius to units of separation, rw/a
    xl1_a = roche.xl1(q)
    rw_a = rw * xl1_a

    solved = True
    if helium:
        try:
            # try helium models
            mw = find_wdmass(twd, scaled_mass, rw_a, baseDir, model="panei_he")
        except FileNotFoundError:
            raise
        except Exception:
            solved = False
    else:
        try:
            # try wood models
            mw = find_wdmass(twd, scaled_mass, rw_a, baseDir, model="wood")
        except FileNotFoundError:
            raise
        except Exception:
            # try panei models (usually for masses above 1 Msun)
            try:
                mw = find_wdmass(twd, scaled_mass, rw_a, baseDir, model="panei")
            except FileNotFoundError:
                raise
            except Exception:
                # try hamada models (for masses less than 0.4 or more than 1.2 Msun)
                try:
                    mw = find_wdmass(twd, scaled_mass, rw_a, baseDir, model="hamada")
                except FileNotFoundError:
                    raise
                except Exception:
                    solved = False

    # do nothing if none of the models yielded a solution
    # otherwise,
    if solved:
        # donor star mass
        mr = mw * q

        # from this wd mass and scaled mass, find a
        a3 = scaled_mass * mw
        a = a3 ** (1.0 / 3.0)
        a = a.to(units.R_sun)

        # inc
        inc = roche.findi(q, dphi)
        sini = np.sin(np.radians(inc))

        # radial velocities
        kw = (2.0 * np.pi * sini * q * a / (1 + q) / p).to(units.km / units.s)
        kr = kw / q

        # secondary radius
        # use from Warner 1995 (eggleton)
        # radius of sphere with same volume as Roche Lobe...
        r2 = 0.49 * a * q ** (2.0 / 3.0)
        r2 /= 0.6 * q ** (2.0 / 3.0) + np.log(1.0 + q ** (1.0 / 3.0))

        # logg from mass and radius of WD
        logg_wd = logg(mw, rw_a * a)

        # need to be a little careful here for different versions of astropy
        data = (q, mw, rw_a * a, logg_wd, mr, r2, a, kw, kr, inc)
        return data
    else:
        return None
