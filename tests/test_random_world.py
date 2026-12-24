"""Random worlds: the same number gives the same land, and each becomes a whole world."""
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import geomaker as gm

AREA = np.cos(np.radians(90 - (np.arange(700) + .5) * 180 / 700))[:, None] * np.ones((1, 1400))


def biggest(land):
    lab, n = gm.label(land, True)
    size = np.bincount(lab.ravel(), AREA.ravel(), n + 1)[1:]
    return size.max() / size.sum(), n


def test_a_number_always_gives_the_same_land():
    a, b = gm.random_land(12), gm.random_land(12)
    assert a.shape == (700, 1400) and np.array_equal(a, b)
    assert (a != gm.random_land(15)).mean() > .05


@pytest.mark.parametrize("n", range(30, 45))
def test_kinds_have_the_right_look(n):
    land = gm.random_land(n)
    share, (top, count) = (land * AREA).sum() / AREA.sum(), biggest(land)
    low, high = [(.2, .4), (.2, .35), (.06, .2)][n % 3]
    assert low < share < high
    assert [count >= 2, top > .6, top < .6 and count >= 8][n % 3]
    assert (land[:, 0] != land[:, -1]).mean() < .06          # the left and right edges join


@pytest.mark.parametrize("n", (1, 7, 100, 999998))
def test_it_becomes_a_whole_world(n):
    a = gm.App()
    a.load({"random": n})
    a.make_world(dict(top=90, bottom=-90, projection="equirectangular", warming=0, tilt=23.4, wrap=True))
    faults = a.suggest({"seed": 0, "earth": False})["faults"]
    out = a.tectonics({"faults": faults, "islands": True})
    assert {f["type"] for f in faults} == {"converge", "diverge", "transform", "connect"}
    assert out["top"] > 1500 and len(out["world"]) >= 6


@pytest.mark.parametrize("n", (0, -4, 1000000, 2.5, "7", True, None))
def test_bad_numbers_are_refused(n):
    with pytest.raises(ValueError):
        gm.App().load({"random": n})
