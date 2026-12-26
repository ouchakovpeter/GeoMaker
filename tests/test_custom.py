"""The user's own materials and resources, and changes to the built-in ones."""
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import geomaker as kwb
from custom import RECIPES, REAL, builtins, check, rules
from minerals import MATERIALS, WAYS, material_map
from nature import KEYS, resource_map
from planet import world as planet_world

H, W = 150, 300
Y, X = np.mgrid[:H, :W]
WEST = (X > 60) & (X < 240) & (Y > 25) & (Y < 125)
FAULT = [{"type": "converge", "side": -1, "speed": 7, "age": "active",
          "pts": [{"x": .2, "y": y, "hx": None, "hy": None} for y in (.2, .5, .8)]}]


@pytest.fixture(scope="module")
def scene():
    w = kwb.World(WEST, 60, -30, wrap=False)
    elev = np.where(WEST, kwb.Tectonics(w).run(FAULT, False)["elev"] + 60, 0)
    sim = w.simulate(*kwb.terrain_cells(w, elev))
    return w, sim, elev, kwb.waters(w, sim, elev, False)[1], kwb.Tectonics(w), FAULT


def mat(key="custom-a", **kw):
    return {"type": "material", "key": key, "name": "A", "ways": {"arc": .9}, **kw}


def res(key="custom-r", **kw):
    return {"type": "resource", "key": key, "name": "R", **kw}


def same(a, b):
    assert a["key"] == b["key"] and a["deposits"] == b["deposits"] and a["share"] == b["share"], a["key"]
    for x, y in zip(a["layers"], b["layers"]):
        assert np.array_equal(x, y), a["key"]


def test_nothing_changes_without_entries_and_added_ones_come_last(scene):
    for make, extra in ((material_map, [mat()]), (resource_map, [res(temp=[0, 30], months=6)])):
        plain = make(*scene)
        for custom in (None, [], extra):
            out = make(*scene, custom=custom)
            assert np.array_equal(out["rock"], plain["rock"])
            for a, b in zip(plain["materials"], out["materials"]):
                same(a, b)
                assert set(a) == set(b)
        assert len(out["materials"]) == len(plain["materials"]) + 1
        last = out["materials"][-1]
        assert last["custom"] and set(plain["materials"][0]) <= set(last) and last["layers"][0].max() > .3 and last["deposits"]


def test_the_written_down_strengths_are_the_ones_in_the_recipes(scene):
    """Giving every built-in its own strengths (as fresh objects, past `check`'s difference) changes no layer."""
    plain = material_map(*scene)["materials"]
    assert set(RECIPES) == set(REAL) == {m[0] for m in MATERIALS}
    for m, p in zip(MATERIALS, plain):
        assert p["ways"] and {WAYS[k][0] for k in RECIPES[m[0]]} == set(p["ways"]), m[0]
    import custom as cu
    keep, cu._difference = cu._difference, lambda kind, key, entry: entry
    try:
        out = material_map(*scene, custom=[{"type": "material", "key": k, "ways": v} for k, v in RECIPES.items()])["materials"]
    finally:
        cu._difference = keep
    for a, b in zip(plain, out):
        for x, y in zip(a["layers"], b["layers"]):
            assert np.allclose(x, y), a["key"]


def test_changing_a_built_in_leaves_the_others_alone(scene):
    plain = material_map(*scene)["materials"]
    out = material_map(*scene, custom=[{"type": "material", "key": "copper", "name": "Red metal", "ways": {"arc": 0}}])["materials"]
    assert out[0]["name"] == "Red metal" and out[0]["changed"] == ["name", "ways"] and out[0]["layers"][0].sum() < plain[0]["layers"][0].sum()
    for a, b in zip(plain[1:], out[1:]):
        if a["key"] != "turquoise":
            same(a, b)


def test_properties_act_by_cause(scene):
    def one(**props):
        m = material_map(*scene, custom=[mat(ways={"arc": .9, "rift": .9, "lava": .9}, properties=props)])["materials"][-1]
        return m, {e["property"]: e for e in m["effects"]}
    base, _ = one()
    heavy, why = one(density=15, value=5)
    assert WAYS["placer"][0] in heavy["ways"] and why["density"]["used"] and not why["value"]["used"] and "information" in why["value"]["because"]
    assert WAYS["placer"][0] not in one(density=2.0)[0]["ways"]
    assert one(solubility=300)[0]["layers"][0].sum() < base["layers"][0].sum()
    assert one(melting_point=-100)[0]["layers"][0].max() == 0 and not one(melting_point=-100)[0]["deposits"]
    for a, b in zip(base["layers"], one(melting_point=2000)[0]["layers"]):
        assert np.array_equal(a, b)
    assert rules({"density": 19}, "gold")[0]["placer"] is None and rules({"density": 2}, "gold")[0]["placer"] is False


def test_resources_need_what_they_say(scene):
    def one(**kw):
        return resource_map(*scene, custom=[res(**kw)])["materials"][-1]
    every = one()["layers"][0]
    assert every.max() == 1 and one(temp=[60, 70])["layers"][0].max() == 0
    for need in (dict(rain=[50, 3000]), dict(river=True), dict(soil=True), dict(height=[0, 200])):
        assert one(**need)["layers"][0].sum() < every.sum(), need
    fish = one(where="sea")
    assert fish["sea"] and fish["of"] == "sea" and fish["layers"][0].max() == 1
    plain = resource_map(*scene)["materials"]
    narrow = resource_map(*scene, custom=[{"type": "resource", "key": "forest", "temp": [60, 70]}])["materials"]
    assert narrow[0]["layers"][0].max() == 0 and narrow[0]["changed"] == ["temp"]
    for a, b in zip(plain[1:], narrow[1:]):
        same(a, b)


def test_resources_can_fit_strange_worlds(scene):
    w, sim = scene[:2]
    lava, titan = res("custom-lava", temp=[700, 900]), res("custom-cold", temp=[-185, -170])
    plain = resource_map(*scene)["materials"]
    for name, mine in (("Earth", None), ("Lava world", lava), ("Titan-like", titan)):
        # The built scene, warmed or cooled as `World` does for that planet.
        T = sim["T"] + (planet_world(name)["mean_temp"] - 15 if mine else 0)
        out = resource_map(w, dict(sim, T=T), *scene[2:], custom=[lava, titan])["materials"]
        for e, got in zip((lava, titan), out[-2:]):
            assert bool(got["deposits"]) == (e is mine) and (got["layers"][0].max() > .5) == (e is mine), (name, e["key"])
        if not mine:
            for a, b in zip(plain, out):
                same(a, b)
    assert check([res(temp=[-273.15, 2000], height=[-12000, 25000])])
    for bad in (dict(temp=[-274, 0]), dict(temp=[0, 1e12]), dict(height=[0, 25001]), dict(height=[-12001, 0])):
        with pytest.raises(ValueError):
            check([res(**bad)])


def test_check_keeps_differences_and_unknown_fields():
    b = builtins()
    copper = next(m for m in b["materials"] if m["key"] == "copper")
    whole = {"type": "material", "key": "copper", **{k: copper[k] for k in ("name", "colour", "most", "ways")}, "later": 1,
             "properties": {"density": 2.0, "hardness": 3}}
    assert check([whole]) == [{"type": "material", "key": "copper", "later": 1, "properties": {"density": 2.0}}]
    once = check([mat(later=[1], properties={"density": 3, "smell": "x"}), res()])
    assert check(once) == once and once[0]["later"] == [1] and once[0]["properties"]["smell"] == "x"
    assert check(None) == [] and len(KEYS) > 0


@pytest.mark.parametrize("bad", [
    "x", [1], [mat()] * 2, [mat(f"custom-{i}") for i in range(41)], [mat("mine")], [mat(type="rock")], [mat(name="<b>")],
    [mat(name="")], [mat(name=5)], [mat(sign="abcd")], [mat(colour="red")], [mat(use="x" * 201)], [mat(group="Food")],
    [mat(most=2)], [mat(ease=True)], [mat(ease=float("nan"))], [mat(ways={"magic": 1})], [mat(ways={"arc": -1})], [mat(ways={})],
    [mat(ways={"placer": 1})], [mat(properties={"density": "heavy"})], [mat(properties=[])], [mat(junk="x" * 5000)], [mat(junk={1})],
    [res(temp=[5, 1])], [res(rain=5)], [res(months=13)], [res(months=1.5)], [res(river="yes")], [res(where="air")],
    [res("forest", where="sea")], [res(where="sea", soil=True)], [res("coal")]])
def test_nonsense_is_refused_in_words(bad):
    with pytest.raises(ValueError, match=r"\w+ \w+"):
        check(bad)
