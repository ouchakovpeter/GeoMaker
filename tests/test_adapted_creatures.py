"""Creatures of adapted worlds: what they are like follows the conditions, and strict worlds and Earth are unchanged."""
import json
import os
import sys

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import domestic
from ecology import WAYS, body, draw_ways, own_way, size_cap
from history import build
from planet import world

from test_history import two_lands

WORLDS = {
    "lava": dict(preset="Lava world"),
    "methane": dict(preset="Titan-like"),
    "frozen": dict(liquid="water", distance=2.5),
    "furnace": dict(liquid="none", atmosphere="thick co2", distance=.3, pressure=90),
    "heavy": dict(radius=1.6, density=1.2),
}


@pytest.fixture(scope="module")
def histories():
    return {name: build(two_lands(), planet=world(life_rules="adapted", **kw), seed=1) for name, kw in WORLDS.items()}


def living(h):
    return h.state(h.age)["species"]


def test_earth_and_strict_keep_their_creatures():
    for seed in (1, 2):
        for kw in ({"life_rules": "adapted"}, {"preset": "Titan-like"}):
            h = build(two_lands(), planet=world(**kw), seed=seed)
            assert not h.own and "features" not in h.classes[0] if h.classes else not h.own
            assert all("home" not in row for row in h.tree())


def test_every_creature_says_how_it_survives(histories):
    for name, h in histories.items():
        alive = living(h)
        assert alive, name
        classes = {c["name"]: c for c in h.classes}
        for s in alive:
            c = classes[s["class"]]
            assert s["home"] and s["range"] and s["level"], name
            assert {"body", "covering", "breathing", "fluid", "moving", "senses", "reproduction", "rest"} <= set(c)
            assert all(f["text"] and f["because"] and f["sure"] for f in c["features"]), name


def test_different_worlds_make_different_creatures(histories):
    told = {name: {(c["body"], c["covering"], c["breathing"], c["fluid"]) for c in h.classes}
            for name, h in histories.items()}
    for a in told:
        for b in told:
            assert a == b or len(told[a] & told[b]) < .5 * min(len(told[a]), len(told[b])), (a, b)


def test_the_same_world_makes_the_same_creatures(histories):
    again = build(two_lands(), planet=world(life_rules="adapted", **WORLDS["frozen"]), seed=1)
    h = histories["frozen"]
    assert json.dumps([again.tree(), again.classes]) == json.dumps([h.tree(), h.classes])


@pytest.mark.parametrize("name", ["lava", "frozen", "heavy"])
def test_no_answer_is_drawn_that_cannot_work(name):
    p = world(life_rules="adapted", **WORLDS[name])
    home = p["habitats"][0]
    s = {"movement": "walk" if home["shelter"] in ("underground", "open") else "swim", "diet": "plant", "size": .3}
    drawn = [body(dict(s, ways=draw_ways(n)), home["temp"], 0, p) for n in range(40)]
    assert len({(d["body"], d["covering"], d["fluid"]) for d in drawn}) > 3      # several ways to live there
    for d in drawn:
        text = " ".join([d["covering"], d["fluid"], d["breathing"], d["senses"]])
        if home["temp"] > 100:
            assert "fuzz" not in text and "antifreeze" not in text and not d["warm"]
        if home["temp"] < 0:
            assert "heat-proof" not in text and "shed heat" not in text
        if home["shelter"] in ("underground", "under_ice"):
            assert "sight" not in d["senses"] and "eyes" not in d["senses"]
    assert set(draw_ways(1)) == set(WAYS)


def test_new_ways_of_life_have_their_own_ground(histories):
    h = histories["frozen"]
    assert h.own and all(place["kind"] != "surface" for place in h.places)
    for s in living(h):                                        # swimmers stay in their liquid, walkers on their rock
        place = next(i for i, p in enumerate(h.places) if p["kind"] == s["home"])
        ground = h._surroundings_of_life(h.age, place)["land"]
        ground = ~ground if s["movement"] == "swim" else ground
        assert set(s["range"]) <= set(ground.ravel().nonzero()[0].tolist()) and len(s["range"]) < 90 * 180
    assert any(sp["parent"] is not None for sp in h.species) and any(sp["died"] is not None for sp in h.species)
    assert any(s["eats"] for s in living(h)) or any(row["eats"] for row in h.tree())


def test_weight_and_food_set_size_and_speed():
    heavy, light = (world(life_rules="adapted", **kw) for kw in (dict(radius=1.6, density=1.2), dict(radius=.6, density=.9)))
    home = light["habitats"][0]
    assert size_cap(heavy, home) < size_cap(light, home)
    assert size_cap(light, dict(home, power=.02)) < size_cap(light, home)


def test_a_dry_adapted_world_gets_no_earth_rain(histories):
    assert histories["furnace"].climate(histories["furnace"].age)["rain"].max() == 0


def test_domestication_still_answers(histories):
    for name, h in histories.items():
        out = domestic.assess(h)
        assert out["species"] and all(r["can"] in domestic.CAN and (r["for"] or r["against"]) for r in out["species"]), name


def test_gravity_reaches_the_body():
    p = world(life_rules="adapted", radius=1.8, density=1.3)
    assert own_way(p)
    s = {"movement": "walk", "diet": "plant", "size": .5}
    for n in range(20):
        d = body(dict(s, ways=draw_ways(n)), 15, 800, p)
        assert d["body"] not in ("walkers", "leapers", "tall walkers on spindly stilts"), d["body"]


def test_each_living_kind_says_what_it_is_and_where(histories):
    facts = {"home", "material", "made_of", "fluid", "liquid", "home_temp", "light", "depth_km", "energy", "power",
             "base", "years_to_grow", "size", "level"}
    for name, h in histories.items():
        for row in living(h) + h.tree():
            assert facts - {"level", "size"} <= set(row), name
            assert row["years_to_grow"] > 0 and (row["home"] not in ("under_ice", "underground") or row["light"] == 0)


def test_single_cells_say_why():
    p = world(life_rules="adapted", **WORLDS["frozen"])
    home = next(h for h in p["habitats"] if not h["larger"] and h["fluid"] not in ("film", "none"))
    h = build(two_lands(), planet=p, seed=1)
    h.home, h.notes = home, []
    h._adapted_dates(__import__("numpy").random.default_rng(0))
    note = next(n for n in h.notes if n.startswith("Single cells"))
    assert "standing liquid" not in note and home["because"][0] in note
