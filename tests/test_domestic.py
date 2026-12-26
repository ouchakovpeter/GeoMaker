"""Which animals could be domesticated."""
import json
import os
import sys
import time

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import domestic
from history import build
from planet import world
from test_history import two_lands


@pytest.fixture(scope="module")
def earth():
    h = build(two_lands(), planet=world("Earth"), seed=3)
    return h, h.state(h.age)


def test_rows_and_same_again(earth):
    h, state = earth
    out = domestic.assess(h, state)
    assert [r["id"] for r in out["species"]] == [s["id"] for s in state["species"]]
    assert sum(out["counts"].values()) == len(out["species"]) > 0
    assert out["counts"]["yes"] < len(out["species"]) / 2
    for r in out["species"]:
        assert r["can"] in domestic.CAN and (r["for"] or r["against"])
        assert (r["can"] == "yes") == (not r["against"])
        assert r["can"] != "no" or not r["uses"]
        assert all(u["use"] in domestic.USES and u["because"] for u in r["uses"])
    assert json.dumps(out) == json.dumps(domestic.assess(h, state))


def test_fast(earth):
    h, state = earth
    domestic.assess(h, state)
    start = time.perf_counter()
    domestic.assess(h, state)
    assert time.perf_counter() - start < .05


def test_overrides(earth):
    h, state = earth
    a, b = (s["id"] for s in state["species"][:2])
    rows = {r["id"]: r for r in domestic.assess(h, state, {str(a): "no", b: {"can": "yes", "uses": ["Meat"]}})["species"]}
    assert rows[a]["can"] == "no" and rows[a]["yours"] and not rows[a]["uses"]
    assert rows[b]["can"] == "yes" and [u["use"] for u in rows[b]["uses"]] == ["Meat"]
    for bad in ({a: "maybe"}, {a: {"uses": ["Flying carpet"]}}, {"x": "no"}, [a]):
        with pytest.raises(ValueError):
            domestic.assess(h, state, bad)


def test_relatives_are_alike_and_keep_their_draw():
    parents = [None] + [0] * 400 + [None] * 400
    draws = domestic._inherited(5, parents)
    child, other = draws[1:401], draws[401:]
    assert np.abs(child - draws[0]).mean() < .6 * np.abs(other - draws[0]).mean() and child.std(0).min() > .2
    assert np.array_equal(domestic._inherited(5, parents[:50]), draws[:50])


BIG = {"size": 2.5, "diet": "plant", "rules": ["herds"]}
HIDE = {"warm": True, "armoured": False, "reproduction": "live young fed by a parent", "covering": "tough leathery hide"}
WALK = {"movement": "walk", "level": "grazer", "eaten_by": []}
CALM = [0., 0., -1., -1., -1., 0.]          # social, leader, nerves, temper, breeding, homing


def judge(kin=BIG, alive=WALK, draw=CALM, planet=None):
    can, _, _, temper, homing = domestic._kind(kin, HIDE, alive, draw, 15, True, False, planet or world("Earth"))
    return can, [u["use"] for u in domestic._uses(kin, HIDE, alive, temper, homing, planet or world("Earth"))]


def test_horse_and_zebra():
    can, uses = judge()
    assert can == "yes" and {"Riding and carrying", "Pulling (ploughs and carts)", "Meat"} <= set(uses)
    assert judge(draw=[0., 0., -1., 2., -1., 0.])[0] == "no"                    # the same body, vicious


def test_body_limits():
    assert "Riding and carrying" not in judge(dict(BIG, size=.3))[1]
    assert judge(dict(BIG, size=9.))[0] != "yes"                                # too slow to grow up
    silicon = dict(world("Earth"), life="silicon")
    assert not {"Meat", "Milk, eggs and honey"} & set(judge(planet=silicon)[1])
    assert "Riding and carrying" not in judge(alive=dict(WALK, movement="swim"))[1]
