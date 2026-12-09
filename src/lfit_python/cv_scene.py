"""
The lfit model of a CV, as seen from Earth at a given orbital phase, drawn as
plain shapes.

`CVScene` takes the 14 (or 18) lfit parameters, and `render` projects the
system onto the plane of the sky at one orbital phase: the white dwarf is a
circle, the disc an ellipse, the donor the outline of its Roche lobe, and the
gas stream and bright spot are lines.

The donor's outline on the sky is the edge of its eclipse: whatever lies
behind the donor and inside its outline is eclipsed. `render` returns the
eclipsed parts of the white dwarf and disc as shapes of their own, and leaves
the eclipsed parts of the stream and bright spot out. As in the model, only
the donor eclipses anything: the disc never hides the white dwarf.

Lengths are in units of the binary separation, with the white dwarf at the
origin, the donor along +x and the orbital axis along +z, as in `roche`.
"""

import numpy as np
import roche
from scipy.spatial import ConvexHull

CV_PARNAMES = (
    "wdFlux",
    "dFlux",
    "sFlux",
    "rsFlux",
    "q",
    "dphi",
    "rdisc",
    "ulimb",
    "rwd",
    "scale",
    "az",
    "fis",
    "dexp",
    "phi0",
)
COMPLEX_PARNAMES = ("exp1", "exp2", "tilt", "yaw")

# Bright spot exponents of the simple model
SIMPLE_BS_EXPONENTS = (2.0, 1.0)
# The bright spot line covers the part of the strip at least this bright,
# relative to its peak
SPOT_THRESHOLD = 0.1

# Points around the white dwarf and disc outlines
NCIRCLE = 180
# Accuracy, in units of the separation, of the donor's surface
FACE_ACC = 1.0e-5


def sky_basis(incl, phase):
    """Unit vectors (right, up, towards Earth) for orbital inclination
    ``incl`` (degrees) and orbital ``phase``.

    "up" is the orbital axis projected onto the sky, and the three vectors
    form a right-handed set, so the picture is the sky as Earth sees it."""
    i = np.radians(incl)
    earth_vec = roche.set_earth(np.cos(i), np.sin(i), phase)
    earth = np.array([earth_vec.x, earth_vec.y, earth_vec.z])
    up = np.array([0.0, 0.0, 1.0]) - earth[2] * earth
    up /= np.linalg.norm(up)
    right = np.cross(up, earth)
    return right, up, earth


def donor_surface(q, ntheta=60, nphi=96):
    """Points on the surface of the Roche lobe filling donor: (n, 3).

    The directions are spaced around the line of centres, more closely
    towards the L1 point, where the lobe is pointed."""
    rref, pref = roche.ref_sphere(q, roche.Star.Secondary, 1.0, 1.0)
    # theta is the angle from the direction of L1 (-x), seen from the donor
    theta = np.pi * np.linspace(0, 1, ntheta + 1) ** 1.5
    phi = np.linspace(0, 2 * np.pi, nphi, endpoint=False)
    T, P = np.meshgrid(theta[1:], phi, indexing="ij")
    dirns = np.column_stack(
        [-np.cos(T.ravel()), np.sin(T.ravel()) * np.cos(P.ravel()), np.sin(T.ravel()) * np.sin(P.ravel())]
    )
    dirns = np.vstack([[-1.0, 0.0, 0.0], dirns])
    points = []
    for d in dirns:
        pvec = roche.face(
            q, roche.Star.Secondary, 1.0, roche.Vec3(*d), rref, pref, FACE_ACC
        )[0]
        points.append((pvec.x, pvec.y, pvec.z))
    return np.array(points)


def bright_spot_profile(exp1, exp2):
    """The brightness along the bright spot strip, u**exp1 * exp(-u**exp2),
    as a function of u = distance / scale, normalised to 1 at its peak, and
    the u where it peaks."""
    upeak = (exp1 / exp2) ** (1.0 / exp2)

    def profile(u):
        return (u / upeak) ** exp1 * np.exp(upeak**exp2 - u**exp2)

    return profile, upeak


def bright_spot_extent(exp1, exp2, threshold=SPOT_THRESHOLD):
    """The range of u = distance / scale over which the bright spot is at
    least ``threshold`` of its peak brightness."""
    profile, upeak = bright_spot_profile(exp1, exp2)
    u = np.linspace(0, upeak, 400)
    lo = u[np.argmax(profile(u) >= threshold)]
    u = upeak
    while profile(u) >= threshold:
        u += upeak / 100
    return lo, u


def clip_convex(subject, clip):
    """The part of polygon ``subject`` inside the convex polygon ``clip``
    (anticlockwise): Sutherland-Hodgman clipping. Both are (n, 2) arrays;
    returns an (m, 2) array, empty if they do not overlap."""
    output = np.asarray(subject, dtype=float)
    for a, b in zip(clip, np.roll(clip, -1, axis=0)):
        if len(output) == 0:
            break
        edge = b - a
        # > 0 on the inside (left) of the edge
        side = edge[0] * (output[:, 1] - a[1]) - edge[1] * (output[:, 0] - a[0])
        inside = side >= 0
        nxt = np.roll(output, -1, axis=0)
        side_nxt = np.roll(side, -1)
        crossing = inside != np.roll(inside, -1)
        t = side[crossing] / (side[crossing] - side_nxt[crossing])
        crossings = output[crossing] + t[:, None] * (nxt[crossing] - output[crossing])

        # each point if it is kept, followed by any crossing on its way to
        # the next point
        candidates = np.stack([output, np.zeros_like(output)], axis=1)
        candidates[crossing, 1] = crossings
        output = candidates[np.column_stack([inside, crossing])]
    return output


def inside_convex(points, poly):
    """Whether each of ``points`` (n, 2) lies inside the convex polygon
    ``poly`` (anticlockwise)."""
    inside = np.ones(len(points), dtype=bool)
    for a, b in zip(poly, np.roll(poly, -1, axis=0)):
        edge = b - a
        side = edge[0] * (points[:, 1] - a[1]) - edge[1] * (points[:, 0] - a[0])
        inside &= side >= 0
    return inside


class CVScene:
    """The lfit model of a CV, and its projection onto the sky.

    Call `update` with the model parameters, then `render` for each phase."""

    def __init__(self):
        # The donor depends only on q, and the stream on q and rdisc: they are
        # slow to calculate, so keep the last ones
        self._donor_cache = None  # (q, points)
        self._stream_cache = None  # ((q, rdisc), points)
        self.pars = None

    def update(self, pars):
        """Set the 14 (simple) or 18 (complex bright spot) lfit parameters, in
        the order of CV_PARNAMES then COMPLEX_PARNAMES.

        Raises ValueError, or the error from roche, if the parameters do not
        describe a valid CV; the scene is then unchanged."""
        pars = [float(p) for p in pars]
        if len(pars) not in (14, 18):
            raise ValueError("Need 14 or 18 parameters, got {}".format(len(pars)))
        named = dict(zip(CV_PARNAMES + COMPLEX_PARNAMES, pars))
        q, dphi = named["q"], named["dphi"]

        incl = roche.findi(q, dphi)
        if not 0 < incl <= 90:
            raise ValueError("No eclipse for q = {:.4f}, dphi = {:.4f}".format(q, dphi))
        xl1 = roche.xl1(q)

        donor = self._donor(q)
        stream = self._stream(q, named["rdisc"] * xl1)
        spot = self._spot_line(named, stream[-1], xl1)

        # All went well: keep the new scene
        self.pars = pars
        self.q = q
        self.incl = incl
        self.phi0 = named["phi0"]
        self.rwd = named["rwd"] * xl1
        self.rdisc = named["rdisc"] * xl1
        self.donor = donor
        self.donor_centre = donor.mean(axis=0)
        self.stream = stream
        self.spot = spot

    def _donor(self, q):
        if self._donor_cache is None or self._donor_cache[0] != q:
            self._donor_cache = (q, donor_surface(q))
        return self._donor_cache[1]

    def _stream(self, q, rdisc):
        """The gas stream from the L1 point to where it meets the disc rim,
        at radius ``rdisc`` (in separations): (n, 3) positions."""
        key = (q, rdisc)
        if self._stream_cache is None or self._stream_cache[0] != key:
            x, y = roche.streamr(q, rdisc, n_points=200)
            stream = np.column_stack([x, y, np.zeros_like(x)])
            self._stream_cache = (key, stream)
        return self._stream_cache[1]

    def _spot_line(self, named, impact, xl1):
        """The bright spot: the part of lfit_rs's strip that is at least
        SPOT_THRESHOLD of its peak brightness. The strip starts where the
        stream meets the disc (``impact``), at angle az to the disc rim."""
        if "exp1" in named:
            exp1, exp2 = named["exp1"], named["exp2"]
        else:
            exp1, exp2 = SIMPLE_BS_EXPONENTS
        lo, hi = bright_spot_extent(exp1, exp2)

        x0, y0 = impact[:2]
        angle = np.arctan2(y0, x0) + np.pi / 2 + np.radians(named["az"])
        along = np.array([np.cos(angle), np.sin(angle), 0.0])
        u = np.linspace(lo, hi, 30)
        return impact + named["scale"] * xl1 * u[:, None] * along

    def render(self, phase):
        """The scene at orbital ``phase`` (before the phi0 offset is applied).

        Returns a dict of (x, y) outlines on the sky, as (n, 2) arrays:

        donor, disc, wd
            the donor's outline (anticlockwise), the disc and the white dwarf
        disc_eclipsed, wd_eclipsed
            the parts of the disc and white dwarf eclipsed by the donor
            (empty arrays if none)
        stream, spot
            the gas stream and bright spot, with NaN where they are eclipsed

        and donor_in_front: whether the donor is nearer Earth than the white
        dwarf, and so is drawn over it.
        """
        if self.pars is None:
            raise RuntimeError("Call update() before render()")
        right, up, earth = sky_basis(self.incl, phase - self.phi0)

        def project(points):
            return np.column_stack([points @ right, points @ up])

        donor_sky = project(self.donor)
        # ConvexHull lists a 2D hull's vertices anticlockwise
        outline = donor_sky[ConvexHull(donor_sky).vertices]
        donor_depth = self.donor_centre @ earth
        donor_in_front = donor_depth > 0

        theta = np.linspace(0, 2 * np.pi, NCIRCLE, endpoint=False)
        circle = np.column_stack([np.cos(theta), np.sin(theta), np.zeros_like(theta)])
        disc = project(self.rdisc * circle)
        # a sphere seen from any direction is a circle
        wd = self.rwd * circle[:, :2]

        empty = np.empty((0, 2))
        if donor_in_front:
            disc_eclipsed = clip_convex(disc, outline)
            wd_eclipsed = clip_convex(wd, outline)
        else:
            disc_eclipsed = wd_eclipsed = empty

        def hide_eclipsed(points):
            sky = project(points)
            eclipsed = inside_convex(sky, outline) & (points @ earth < donor_depth)
            sky[eclipsed] = np.nan
            return sky

        return dict(
            donor=outline,
            disc=disc,
            wd=wd,
            disc_eclipsed=disc_eclipsed,
            wd_eclipsed=wd_eclipsed,
            stream=hide_eclipsed(self.stream),
            spot=hide_eclipsed(self.spot),
            donor_in_front=bool(donor_in_front),
        )
