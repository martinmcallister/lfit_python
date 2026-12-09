"""The CV model as seen from Earth, behind lfit-cvview."""

import numpy as np
import pytest

from lfit_python.cv_scene import (
    CVScene,
    bright_spot_extent,
    bright_spot_profile,
    clip_convex,
    inside_convex,
)

PARS = [0.05, 0.1, 0.05, 0.01, 0.1, 0.05, 0.6, 0.35, 0.02, 0.02, 10, 0.2, 1.0, 0.0]
ORIGIN = np.zeros((1, 2))


def area(poly):
    x, y = np.asarray(poly).T
    return 0.5 * abs(np.dot(x, np.roll(y, 1)) - np.dot(y, np.roll(x, 1)))


@pytest.fixture(scope="module")
def scene():
    scene = CVScene()
    scene.update(PARS)
    return scene


@pytest.mark.parametrize("q, dphi, phi0", [(0.1, 0.05, 0.0), (0.3, 0.07, 0.01), (0.06, 0.035, 0.0)])
def test_white_dwarf_eclipse_lasts_dphi(q, dphi, phi0):
    """dphi is the width of the white dwarf's eclipse, between the phases
    when its centre goes behind the donor and comes out again."""
    pars = list(PARS)
    pars[4], pars[5], pars[13] = q, dphi, phi0
    scene = CVScene()
    scene.update(pars)
    for sign in (-1, 1):
        inside = scene.render(phi0 + sign * 0.99 * dphi / 2)
        outside = scene.render(phi0 + sign * 1.01 * dphi / 2)
        assert inside_convex(ORIGIN, inside["donor"])[0]
        assert not inside_convex(ORIGIN, outside["donor"])[0]


def test_eclipsed_parts(scene):
    mid = scene.render(0.0)
    assert mid["donor_in_front"]
    # the white dwarf is wholly eclipsed, the disc partly
    assert area(mid["wd_eclipsed"]) == pytest.approx(area(mid["wd"]), rel=1e-6)
    assert 0 < area(mid["disc_eclipsed"]) < area(mid["disc"])
    for phase in (0.25, 0.5):
        view = scene.render(phase)
        assert len(view["wd_eclipsed"]) == len(view["disc_eclipsed"]) == 0
        assert not np.isnan(view["stream"]).any()
        assert not np.isnan(view["spot"]).any()
    assert not scene.render(0.5)["donor_in_front"]


def test_spot_eclipsed_after_white_dwarf(scene):
    """The bright spot trails the white dwarf: halfway through the white
    dwarf's ingress the spot is still in view, and it is (partly) eclipsed
    at mid-eclipse."""
    assert not np.isnan(scene.render(-0.5 * PARS[5])["spot"]).any()
    assert np.isnan(scene.render(0.0)["spot"]).any()


def test_donor_at_quadrature(scene):
    """At phase 0.25 the donor is a separation from the white dwarf on the sky."""
    x = scene.render(0.25)["donor"][:, 0]
    assert 0.6 < np.max(np.abs(x)) < 1.4


def test_complex_bright_spot():
    scene = CVScene()
    scene.update(PARS + [1.0, 2.0, 45.0, 0.0])
    assert len(scene.render(0.25)["spot"]) > 0


def test_invalid_parameters_leave_the_scene_unchanged():
    scene = CVScene()
    scene.update(PARS)
    bad = list(PARS)
    bad[5] = 0.5  # far too wide an eclipse for q = 0.1
    with pytest.raises(Exception):
        scene.update(bad)
    assert scene.pars == PARS


def test_clip_convex():
    square = np.array([[0, 0], [1, 0], [1, 1], [0, 1]], float)
    half_plane = np.array([[0.5, -1], [2, -1], [2, 2], [0.5, 2]], float)
    assert area(clip_convex(square, half_plane)) == pytest.approx(0.5)
    far = half_plane + 5
    assert len(clip_convex(square, far)) == 0
    assert area(clip_convex(square, square * 3 - 1)) == pytest.approx(1.0)


def test_bright_spot_profile():
    profile, upeak = bright_spot_profile(2.0, 1.0)
    assert profile(upeak) == pytest.approx(1.0)
    lo, hi = bright_spot_extent(2.0, 1.0)
    assert lo < upeak < hi
    assert profile(lo) == pytest.approx(0.1, abs=0.01)
    assert profile(hi) == pytest.approx(0.1, abs=0.01)
