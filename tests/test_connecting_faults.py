"""Connecting faults close the gaps, closed networks are plates, and flipping a fault always does something."""
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import drift
import geomaker as gm

ALL = {"converge", "diverge", "transform", "connect"}


def world(land=None, **kw):
    return gm.World(gm.rough_earth(700) if land is None else land, **dict(dict(top=90, bottom=-90, wrap=True), **kw))


def fault(kind, pts, side=1, **kw):
    x, y = zip(*pts)
    return dict(gm._fault(kind, side, 6, "active", x, y, ""), **kw)


def plates(w, faults):
    a = gm.App()
    a.world = w
    return drift.plates_from_faults(drift._elevation_of(w), a.fault_lines(faults))


def end(f, e):
    return np.array([f["pts"][e]["x"], f["pts"][e]["y"]])


TWO = [fault("converge", [(.3, .25), (.3, .7)]), fault("diverge", [(.6, .3), (.62, .75)])]


def test_two_separate_faults_become_two_plates():
    w = world()
    links = gm.connect_faults(w, TWO)
    assert len(links) == 2 and all(f["type"] == "connect" and f["auto"] for f in links)
    made, told = plates(w, TWO + links)
    assert len(made) == 2 and told == {"used": 2, "links": 2, "idle": 0, "off": 0}
    inside = next(p for p in made if p.mask[90, 162])            # the middle of the closed-in area
    assert inside.mask[80:110, 115:210].all() and not inside.mask[90, [60, 100, 230, 300]].any()
    assert gm.connect_faults(w, TWO + links) == []               # nothing is loose any more


def test_an_end_prefers_the_fault_it_points_at():
    w = world()
    a = fault("transform", [(.3, .5), (.4, .5)])                 # points east
    ahead, nearer = fault("transform", [(.52, .5), (.6, .5)]), fault("converge", [(.42, .68), (.42, .82)])
    links = gm.connect_faults(w, [a, ahead, nearer])
    link = next(f for f in links if min(np.abs(end(f, e) - end(a, -1)).max() for e in (0, -1)) < 1e-4)
    far = max((end(link, e) for e in (0, -1)), key=lambda p: np.abs(p - end(a, -1)).max())
    assert np.abs(far - end(ahead, 0)).max() < 1e-4
    assert np.ptp([p["y"] for p in link["pts"]]) < .01           # and runs straight on


def test_old_faults_and_lonely_faults_stay_alone():
    w = world()
    assert gm.connect_faults(w, [fault("converge", [(.3, .3), (.3, .6)])]) == []
    assert gm.connect_faults(w, [dict(f, age="ancient") for f in TWO]) == []


def test_regional_maps_run_off_the_edge():
    y, x = np.mgrid[:300, :400]
    w = world(np.hypot((x - 200) / 110, (y - 150) / 60) < 1, top=50, bottom=38, wrap=False)
    links = gm.connect_faults(w, [fault("diverge", [(.3, .5), (.7, .5)])])
    assert len(links) == 2
    for f in links:
        x, y = end(f, -1)
        assert min(x, 1 - x, y, 1 - y) < .03


def test_connecting_faults_raise_nothing():
    w = world()
    links = gm.connect_faults(w, TWO)
    a, b = (gm.Tectonics(w).run(f, True) for f in (TWO, TWO + links))
    assert np.array_equal(a["elev"], b["elev"]) and np.array_equal(a["land"], b["land"])


@pytest.mark.parametrize("seed", range(4))
def test_suggestions_have_every_type(seed):
    y, x = np.mgrid[:300, :400]
    island = np.hypot((x - 200) / 110, (y - 150) / 60) + (gm.noise(300, 400, 9, 3) - .5) < 1
    n = gm.noise(350, 700, 7, seed, 5)
    for w in (world(), world(n > np.quantile(n, .7)), world(island, top=50, bottom=38, wrap=False)):
        a = gm.App()
        a.world = w
        got = a._suggest({"seed": seed, "earth": False})["faults"]
        assert {f["type"] for f in got} == ALL
        assert all(-1 < p["x"] < 2 and 0 <= p["y"] <= 1 for f in got for p in f["pts"])


def test_earth_gets_connected():
    a = gm.App()
    a.world = w = world()
    got = a._suggest({"seed": 0, "earth": True})["faults"]
    assert {f["type"] for f in got} == ALL
    made, told = plates(w, got)
    at = lambda la, lo: next(p.id for p in made if p.mask[int(90 - la), int(lo + 180)])
    assert len({at(45, -100), at(55, 50), at(0, 20), at(-25, 135), at(0, -150), at(-20, -90)}) == 6
    assert told["off"] <= 4


FLIPS = {"coast": fault("converge", [(.285, .7), (.27, .6), (.285, .5)]), "rift": fault("diverge", [(.6, .35), (.6, .55)]),
         "bent": fault("transform", [(.5, .36), (.54, .42), (.55, .5)])}


@pytest.mark.parametrize("name", FLIPS)
def test_flipping_changes_the_ground(name):
    w, f = world(), FLIPS[name]
    a, b = (gm.Tectonics(w).run([dict(f, side=s)], True)["elev"] for s in (1, -1))
    assert (np.abs(a - b) > 150).sum() > 100
