"""Animal classes and food chains."""
import json
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import history
from ecology import Classes, body, catches, starving
from planet import world
from species import check, simulate

from test_species import TWO, TWO_AT, frames, one

LEVELS = {"grazer", "hunter", "top hunter", "scavenger", "decomposer"}


def test_bodies_follow_from_the_planet():
    fly = {"movement": "fly", "size": 1.}
    assert body(fly, 20, 1000, world(atmosphere="thick co2"))["body"] == "gliders"
    lava = body({"movement": "walk", "size": 1.}, 900, 0, world("Lava world", life="silicon"))
    assert lava["name"] == "Silicate shellbacks" and "silicate" in lava["because"]
    assert body({"movement": "walk", "size": 1.}, -20, 1000, world())["warm"]
    assert not body({"movement": "walk", "size": 1.}, -20, 1000, world(atmosphere="no oxygen"))["warm"]


def test_who_eats_whom_and_energy():
    specs = [one(name="Grass eater", size=.5, **TWO_AT), one(name="Fang", diet="meat", size=1, **TWO_AT),
             one(name="Crumb", size=.01, **TWO_AT)]
    out = simulate(specs, frames(TWO), seed=1)
    rows = out["steps"][0]["web"]
    assert rows[0]["level"] == "grazer" and rows[2]["level"] == "decomposer" and rows[1]["level"] == "top hunter"
    assert 0 in rows[1]["eats"] and rows[0]["eaten_by"] == [1]
    assert 0 < rows[1]["energy"] < .2 * (rows[0]["energy"] + rows[2]["energy"])
    assert out["tree"][1]["class"] in {c["name"] for c in out["classes"]} and out["tree"][1]["because"]
    json.dumps(out)
    assert simulate(specs, frames(TWO), seed=1) == out


def test_prey_too_big_or_too_fast_is_not_caught():
    hunter, prey = check([one(diet="meat"), one()])
    assert catches(hunter, prey)
    assert not catches(hunter, dict(prey, size=5.)) and not catches(hunter, dict(prey, speed=1e6))
    assert not catches(hunter, dict(prey, movement="swim")) and not catches(prey, hunter)
    assert starving(hunter, {"eats": [1], "energy": 0.}) and not starving(hunter, {"eats": [], "energy": 0.})


def test_your_own_class_is_kept_and_checked():
    out = simulate([one(**TWO_AT, **{"class": {"name": "Sailbacks", "covering": "a sail of skin"}})], frames(TWO))
    assert out["tree"][0]["class"] == "Sailbacks" and out["classes"][0]["covering"] == "a sail of skin"
    assert out["classes"][0]["yours"] and out["classes"][0]["breathing"]
    for bad in (5, {"covering": "x"}, {"name": ""}, {"name": "a", "teeth": "many"}):
        with pytest.raises(ValueError):
            check([one(**{"class": bad})])


def test_new_classes_branch_after_two_generations():
    classes = Classes(world())
    walker = {"movement": "walk", "size": 1.}
    first = classes.assign(walker, 20, 1000, None, 1, 0)
    assert classes.assign(walker, -20, 1000, first, 2, 1) == first
    later = classes.assign(walker, -20, 1000, first, 3, 2)
    assert later != first and classes.list[later]["parent"] == first
    assert classes.assign(dict(walker, movement="swim"), 20, 1000, first, 2, 3) not in (first, later)


def test_history_has_classes_and_chains():
    lat, lon = 90 - (np.arange(90) + .5) * 2, np.arange(180) * 2 - 179.
    e = np.full((90, 180), -4000.)
    e[np.ix_(np.abs(lat) < 50, (lon > -100) & (lon < 60))] = 500
    h = history.build(e, planet=world("Earth"), seed=1)
    tree = h.tree()
    assert len(h.classes) > 1 and any(c["parent"] is not None for c in h.classes)
    assert LEVELS >= {k["level"] for k in tree if k["level"]} > {"grazer"}
    now = h.state(h.age)
    ids = {s["id"] for s in now["species"]}
    for s in now["species"]:
        assert s["level"] in LEVELS and set(s["eats"]) <= ids and s["class"] and s["because"]
    assert {s["class"] for s in now["species"]} <= {c["name"] for c in now["classes"]}
    json.dumps([tree, h.classes])
