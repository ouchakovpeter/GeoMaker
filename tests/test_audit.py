"""Numbers that used to be fixed now follow from the planet."""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from ecology import CROWD, GREEN, KINDS, room
from history import build
from planet import world


def land():
    e = np.full((90, 180), -4000., np.float32)
    e[25:65, 40:100] = 500
    e[2:20, 110:170] = 500
    return e


def test_more_living_ground_holds_more_kinds():
    grows = np.full((90, 180), GREEN)
    assert room(grows, None) == KINDS
    assert room(grows * .2, None) < KINDS < room(grows, {"inputs": {"radius": 2.}}) <= CROWD


def test_colours_air_and_sky_follow_the_star_and_the_planet():
    red, sun, big = world(star_mass=.3, distance=.1), world(), world(radius=1.5)
    assert sun["colours"]["sea"] == (34, 82, 138) and sun["colours"]["sky"] == (135, 190, 235)
    assert red["colours"]["vegetation"] == (58, 34, 40) and red["colours"]["sky"][2] < sun["colours"]["sky"][2]
    assert big["pressure"] > sun["pressure"] == 1 and "rock" in big["because"]["pressure"]
    assert sum(world(pressure=.05)["colours"]["sky"]) < sum(sun["colours"]["sky"]) / 2


def test_events_gases_and_founders_have_causes():
    h = build(land(), seed=2)
    now = h.state(h.age)
    assert now["atmosphere"]["gases"] == {"nitrogen": .78, "oxygen": .21, "other": .01}
    assert now["atmosphere"]["because"] in now["because"]
    assert h.activity(h.age) == 1 and h.activity(1) > 1 and h.activity(h.t_still) == 0
    assert not [e for e in h.events if e["kind"] == "volcano" and e["t"] >= h.t_still]
    heavy = build(land(), planet=world(radius=1.5), seed=2, age=1)
    assert heavy.t_solid > h.t_solid and heavy.t_ocean > h.t_ocean
