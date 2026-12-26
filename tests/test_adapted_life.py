"""Life that fits any world: "adapted" starts from the conditions; "strict" (and no setting at all) is unchanged."""
import json
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from history import build, life_now
from planet import (BREATHES, EARTH_HEAT, ENERGY, FLUIDS, MATERIALS, PRESETS, SHELTERS, SURE, habitats, inner_heat,
                    lifeless, supply, world)

from test_history import MINE, two_lands

# worlds where strict rules find no life or only microbes
HARD = {
    "airless cold": dict(pressure=0, atmosphere="thin", liquid="none", distance=3),
    "airless hot locked": dict(pressure=0, atmosphere="thin", liquid="none", distance=.2, star_mass=.5),
    "dry hot thick air": dict(liquid="none", atmosphere="thick co2", distance=.72),
    "methane": dict(preset="Titan-like"),
    "frozen": dict(liquid="water", distance=2.5),
    "furnace": dict(liquid="none", atmosphere="thick co2", distance=.3, pressure=90),
}


@pytest.mark.parametrize("name", [*PRESETS, None])
def test_strict_is_what_no_setting_gives(name):
    a, b = world(name), world(name, life_rules="strict")
    assert a == b and not {"life_rules", "habitats", "surface_life"} & set(a)


def test_strict_history_is_identical():
    a, b = (build(two_lands(), planet=world(life_rules=r), species=MINE, seed=3) for r in (None, "strict"))
    assert json.dumps([a.events, a.tree(), a.notes]) == json.dumps([b.events, b.tree(), b.notes])


def test_a_bad_setting_is_refused():
    with pytest.raises(ValueError):
        world(life_rules="anything")


@pytest.mark.parametrize("name", list(HARD))
def test_hard_worlds_get_life_with_reasons(name):
    p = world(life_rules="adapted", **HARD[name])
    home = p["habitats"][0]
    assert life_now(p)["life"] == "yes" and p["creatures"][0]["name"] != "No life"
    for h in p["habitats"]:
        assert h["shelter"] in SHELTERS and h["fluid"] in FLUIDS and h["material"] in MATERIALS
        assert set(h["energy"]) <= set(ENERGY) and h["sure"] in SURE and h["because"]
        assert h["range"][0] <= h["temp"] <= h["range"][1] and (h["larger_sure"] in SURE) == h["larger"]
        assert h["source"] or h["sure"] != "possible"
        assert h["breathes"] and all(b["key"] in BREATHES and b["because"] for b in h["breathes"])
    assert p["lifeless"] is None
    assert p["life"] != "none" and p["life_range"] == home["range"]
    json.dumps(p)


def test_earth_keeps_its_record():
    strict, adapted = (build(two_lands(), planet=world(life_rules=r), seed=3) for r in ("strict", "adapted"))
    for step in ("t_life", "t_oxygen", "t_complex", "t_land"):
        assert getattr(adapted, step) == getattr(strict, step)
    names = lambda **kw: [c["name"] for c in world(**kw)["creatures"]]
    assert names(life_rules="adapted") == names()


@pytest.mark.parametrize("name", list(HARD))
def test_the_timeline_follows(name):
    h = build(two_lands(), planet=world(life_rules="adapted", **HARD[name]), species=MINE, seed=1)
    assert h.t_life <= h.age and any(e["kind"] == "life" for e in h.events), h.notes
    now = h.state(h.age)
    assert now["microbes"]
    if h.t_complex:
        assert now["species"], h.notes
    json.dumps([h.events, h.tree(), h.notes])


def test_a_young_world_has_had_time_unless_still_molten():
    p = world(life_rules="adapted", **HARD["frozen"])
    assert life_now(p, age=.5)["complex"] == "yes"
    assert "molten" in life_now(p, age=.01)["why"]


def test_a_lifeless_world_says_what_came_closest_and_what_would_change_it():
    p = world(life_rules="adapted", liquid="none", atmosphere="thin", distance=.004, pressure=0, rotation_hours=24)
    if p["tidally_locked"]:          # its edge of day still has a home
        assert p["habitats"][0]["shelter"] == "dusk"
        p = dict(p, tidally_locked=False)
    assert habitats(p) == []
    why = lifeless(p)
    assert set(why) == {"closest", "stopped", "change"} and "boils" in why["stopped"]
    assert any("boils" in n for n in build(two_lands(), planet=dict(p, life="carbon"), seed=1).notes)


def test_methane_and_heat_feed_adapted_life():
    strict, adapted = (world("Titan-like", life_rules=r) for r in (None, "adapted"))
    assert supply(strict, -180, 1) < .5 and supply(adapted, -180, 1) == 1
    assert any("heat" in h["energy"] for h in adapted["habitats"])


def test_what_is_taken_in_follows_the_air():
    def takes(**kw):
        return {b["key"] for b in world(life_rules="adapted", **kw)["habitats"][0]["breathes"]}

    assert "oxygen" in takes() and "oxygen" not in takes(atmosphere="no oxygen") and "co2" in takes(atmosphere="no oxygen")


def test_the_seed_draws_how_life_survives_and_only_from_what_works():
    cold = dict(life_rules="adapted", **HARD["frozen"])
    drawn = [world(life_seed=n, **cold) for n in range(10)]
    assert world(life_seed=3, **cold) == drawn[3]
    assert len({(p["habitats"][0]["shelter"], p["habitats"][0]["fluid"]) for p in drawn}) > 1
    for p in drawn:
        home = p["habitats"][0]
        assert home["lived"] and home["larger"] and home["range"][0] <= home["temp"] <= home["range"][1]
    assert all(world(life_rules="adapted", life_seed=n)["habitats"][0]["shelter"] == "sea" for n in range(10))


def test_cracks_close_deep_down():
    deep = dict(world(life_rules="adapted", **HARD["airless cold"]), mean_temp=-200.)
    under = [h for h in habitats(deep, age=9) if h["shelter"] == "underground" and h["fluid"] == "water"]
    assert under and not under[0]["larger"] and any("squeezed" in s for s in under[0]["because"])


def test_a_world_set_to_have_no_life_has_none():
    p = world(life_rules="adapted", life="none")
    assert p["habitats"] == [] and p["creatures"] == [] and life_now(p)["life"] == "no"


# a small, cold, far body: nothing melts within it
DEAD = dict(life_rules="adapted", liquid="none", atmosphere="thin", pressure=0, radius=.05, distance=60)


def best(age=4.5, **kw):
    """(energy of the richest home, the size of life: 0 none, 1 cells, 2 larger) of a cold, airless world."""
    p = world(**dict(dict(life_rules="adapted", liquid="none", atmosphere="thin", pressure=0, distance=6), **kw))
    homes = habitats(p, age)
    return max((h["power"] for h in homes), default=0), max((1 + h["larger"] for h in homes), default=0)


@pytest.mark.parametrize("name, values", [
    ("radius", (1, .5, .2, .05)),            # smaller: less inner heat
    ("age", (1, 4.5, 9, 14)),                # older: the inside cools
    ("distance", (6, 20, 60)),               # farther: less light and radiation, colder
    ("star_mass", (1, .7, .4)),              # dimmer star
])
def test_less_of_one_thing_never_gives_more_life(name, values):
    got = [best(radius=.5, **{name: v}) if name != "radius" else best(radius=v) for v in values]
    for i in (0, 1):
        assert [g[i] for g in got] == sorted((g[i] for g in got), reverse=True), got
    assert got[-1][0] < got[0][0]


def test_air_shields_from_radiation():
    def radiation(air):
        p = world(life_rules="adapted", liquid="none", atmosphere="thick co2" if air else "thin", pressure=air,
                  distance=1.5)
        return any("radiation" in h["energy"] for h in habitats(p))

    assert radiation(0) and not radiation(1)


def test_tides_heat_a_world_close_to_a_small_star():
    near, far = (inner_heat(world(star_mass=.3, distance=d))[1] for d in (.05, .5))
    assert near > EARTH_HEAT / 2 and far < EARTH_HEAT / 1000


def test_the_dead_body_is_dead_and_says_why():
    p = world(**DEAD)
    assert p["habitats"] == [] and "nothing melts" in p["lifeless"]["stopped"] and "radius" in p["lifeless"]["change"]
    assert p["life"] == "none" and not p["creatures"] and life_now(p)["life"] == "no"


def test_scarce_energy_shrinks_life_before_ending_it():
    p = world(life_rules="adapted", **HARD["airless cold"])
    assert any("few, small and slow" in s for h in p["habitats"] for s in h["because"])
    assert best(distance=3, age=14)[1] == 1


def test_energy_to_spare_does_not_decide_where_life_takes_hold():
    draws = [world(life_seed=n, **dict(life_rules="adapted", **HARD["airless cold"])) for n in range(10)]
    assert sum(h["larger"] for h in draws[0]["habitats"]) >= 3
    assert len({(p["habitats"][0]["shelter"], p["habitats"][0]["fluid"]) for p in draws}) >= 3
    # one bright home, the rest dim: they are still lived in, and only larger life is the main home
    titan = [world(life_seed=n, **dict(life_rules="adapted", **HARD["methane"])) for n in range(10)]
    assert all(p["habitats"][0]["larger"] for p in titan)
    assert sum(sum(h["lived"] for h in p["habitats"]) > 1 for p in titan) >= 8
