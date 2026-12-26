"""If one thing about the planet changes, what changes with it: ground, materials, resources, sand, fossil fuels."""
import os
import sys
from types import SimpleNamespace

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")     # its threads make one small solve take seconds on a busy PC
import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import geomaker as gm
import planet as P
from fossils import past_climates, fossil_fuels
from minerals import causes, material_map, settings
from nature import COVER, resource_map
from routes import Ground
from sand import sands

H, W = 90, 180
Y, X = np.mgrid[:H, :W]
LAND = (X > 30) & (X < 150) & (Y > 15) & (Y < 75)


def fault(kind, x):
    return {"type": kind, "side": 1, "speed": 7, "age": "old", "pts": [{"x": x, "y": y, "hx": None, "hy": None} for y in (.2, .5, .8)]}


FAULTS = [fault("converge", .25), fault("diverge", .55), fault("converge", .75)]


@pytest.fixture(scope="module")
def scene():
    """One map, climate and rivers, the same for every planet, so that only the named input differs."""
    w = gm.World(LAND, 70, -50, wrap=False)
    elev = np.where(LAND, gm.Tectonics(w).run(FAULTS, False)["elev"] + 60, 0)
    sim = w.simulate(*gm.terrain_cells(w, elev))
    return w, sim, elev, gm.waters(w, sim, elev, False)[1]


EARTH = P.world("Earth")


def make(scene, **change):
    """material, resource and sand maps with the Earth planet, one value of it changed."""
    w, *rest = scene
    w.planet = {**EARTH, **change} if change else EARTH
    try:
        args = (w, *rest, gm.Tectonics(w), FAULTS)
        mat, nat = material_map(*args), resource_map(*args)
        mat["by"], nat["by"] = ({m["key"]: m for m in o["materials"]} for o in (mat, nat))
        return mat, nat, sands(*args)
    finally:
        w.planet = None


@pytest.fixture(scope="module")
def base(scene):
    return make(scene)


def amount(out, key, layer=0):
    return float(out["by"][key]["layers"][layer].sum())


def same(a, b, key, travel=False):
    """travel: the change also alters how people get about (routes.py), so only what is in the ground must match."""
    x, y = a["by"][key], b["by"][key]
    n = len(x["layers"]) - travel                             # the last layer is what people can reach
    spots = lambda m: [{k: v for k, v in d.items() if not (travel and k == "reach")} for d in m["deposits"]]
    assert all(np.array_equal(p, q) for p, q in zip(x["layers"][:n], y["layers"][:n])) and (travel and n == 1 or spots(x) == spots(y)), key      # where a resource is best also weighs reach


def gone(before, after, *keys):
    for k in keys:
        assert amount(before, k) > 0 == amount(after, k), k
        assert after["by"][k]["because"] and "On this world:" in after["by"][k]["use"], k


def test_earth_and_saved_worlds_like_it_are_unchanged(scene, base):
    w, *rest = scene                                       # no planet at all is how old saves and plain maps come in
    args = (w, *rest, gm.Tectonics(w), FAULTS)
    mat, nat, sand = material_map(*args), resource_map(*args), sands(*args)
    for new, old in ((base[0], mat), (base[1], nat)):
        assert np.array_equal(new["rock"], old["rock"])
        for a, b in zip(new["materials"], old["materials"]):
            assert set(a) == set(b) and "because" not in a and a["use"] == b["use"] and a["deposits"] == b["deposits"]
            assert all(np.array_equal(p, q) for p, q in zip(a["layers"], b["layers"]))
    assert np.array_equal(base[2]["colour"], sand["colour"]) and "because" not in base[2] and "because" not in sand


def test_gravity_brings_deep_rock_up_and_keeps_the_sand_down(scene, base):
    (mat, nat, sand), (m0, n0, s0) = make(scene, gravity=2.), base
    assert amount(mat, "tin", 2) > amount(m0, "tin", 2) and amount(mat, "lapis", 2) > amount(m0, "lapis", 2)
    assert np.array_equal(mat["by"]["tin"]["layers"][1], m0["by"]["tin"]["layers"][1])      # as much of it, only nearer
    for k in ("copper", "salt", "clay", "obsidian", "flint"):
        same(m0, mat, k, travel=True)
    assert amount(nat, "conifer") < amount(n0, "conifer") and amount(nat, "water") == amount(n0, "water")
    assert any("Gravity" in t or "gravity" in t for t in sand["because"])
    assert not np.array_equal(sand["colour"], s0["colour"])
    low = make(scene, gravity=.4)[0]
    assert amount(low, "tin", 2) < amount(m0, "tin", 2)


def test_thin_air_only_moves_less_sand(scene, base):
    (mat, nat, sand), (m0, n0, s0) = make(scene, pressure=.3), base
    for k in m0["by"]:
        same(m0, mat, k, travel=True)
    for k in n0["by"]:
        same(n0, nat, k, travel=True)
    assert "readily" in " ".join(sand["because"]) and not np.array_equal(sand["colour"], s0["colour"])
    assert amount(make(scene, pressure=.05)[1], "wheat") == 0


def test_no_liquid(scene, base):
    (mat, nat, sand), (m0, n0, _) = make(scene, liquid="none", liquid_present=False), base
    gone(m0, mat, "salt", "clay", "limestone", "gypsum", "borates", "bauxite")
    assert amount(mat, "gold") < amount(m0, "gold") and any("wind" in t for t in mat["by"]["gold"]["because"])
    for k in ("obsidian", "copper"):
        assert amount(mat, k) > 0, k
    same(m0, mat, "obsidian")
    gone(n0, nat, "forest", "farmland", "water", "fish", "wheat")
    assert set(np.unique(nat["rock"])) <= {len(COVER) - 2, len(COVER) - 1}
    assert any("damp" in t for t in sand["because"])
    for out in (mat, nat):                              # every loss says what takes its place, or that nothing does
        for m in out["materials"]:
            for text in m.get("because", []):
                assert any(w in text.lower() for w in ("instead", "substitute", "nothing", "gravity")), text


@pytest.mark.parametrize("liquid, salt, gypsum", [("methane", False, False), ("ammonia", True, False), ("sulfuric acid", False, True)])
def test_each_liquid_leaves_its_own_salts(scene, base, liquid, salt, gypsum):
    mat, nat, _ = make(scene, liquid=liquid)
    assert (amount(mat, "salt") > 0) == salt and (amount(mat, "gypsum") > 0) == gypsum
    assert amount(mat, "clay") == amount(mat, "limestone") == amount(nat, "forest") == 0
    assert amount(mat, "platinum") > 0 and "placer" not in mat["by"]["platinum"].get("because", [""])[0]
    if salt:
        assert amount(mat, "salt") < amount(base[0], "salt")


def test_no_oxygen(scene, base):
    (mat, nat, sand), (m0, n0, s0) = make(scene, atmosphere="no oxygen"), base
    assert amount(mat, "iron") < amount(m0, "iron") and amount(mat, "gypsum") < amount(m0, "gypsum")
    assert amount(mat, "uranium") > 0 and any("rivers" in t for t in mat["by"]["uranium"]["because"])
    for k in ("salt", "clay", "limestone", "copper", "obsidian"):
        same(m0, mat, k)
    gone(n0, nat, "forest", "wheat", "fish")
    same(n0, nat, "water", travel=True)
    redness = lambda s: float((s["colour"][..., 0] - s["colour"][..., 2])[s["land"]].mean())
    assert redness(sand) < redness(s0)


def test_no_life(scene, base):
    (mat, nat, _), (m0, n0, _) = make(scene, life="none"), base
    gone(m0, mat, "coal")
    assert 0 < amount(mat, "limestone") < amount(m0, "limestone") and amount(mat, "phosphate") < amount(m0, "phosphate")
    assert amount(mat, "graphite") > 0                  # deep carbon takes the place of buried life
    for k in ("salt", "clay", "copper"):
        same(m0, mat, k)
    gone(n0, nat, "forest", "farmland", "peat", "fish")
    same(n0, nat, "water", travel=True)


def test_long_days_and_slow_spin(scene, base):
    (mat, nat, sand), (m0, n0, s0) = make(scene, inputs={**EARTH["inputs"], "rotation_hours": 400}, wind_cells=1), base
    assert amount(nat, "wheat") < amount(n0, "wheat") and amount(nat, "forest") == amount(n0, "forest")
    for k in m0["by"]:
        same(m0, mat, k, travel=True)
    assert "wind belt" in " ".join(sand["because"]) and not np.array_equal(sand["colour"], s0["colour"])


def test_a_frozen_world_melts_its_water_from_ice():
    w = gm.World(LAND, 70, -50, wrap=False, warming=-60)
    elev = np.where(LAND, 300., 0)
    sim = w.simulate(*gm.terrain_cells(w, elev))
    w.planet = {**EARTH, "liquid_present": False, "mean_temp": -45.}
    out = resource_map(w, sim, elev, gm.waters(w, sim, elev, False)[1], gm.Tectonics(w), [])
    m = next(m for m in out["materials"] if m["key"] == "water")
    assert m["layers"][0].max() > .5 and "ice" in m["because"][0]


def test_custom_entries_follow_the_way_they_form(scene):
    w, *rest = scene
    mine = [{"type": "material", "key": "custom-x", "name": "X", "ways": {"saltlake": 1, "granite": .5}}]
    w.planet = {**EARTH, "liquid": "none", "liquid_present": False}
    try:
        m = material_map(w, *rest, gm.Tectonics(w), FAULTS, custom=mine, only="custom-x")["materials"][0]
    finally:
        w.planet = None
    assert len(m["ways"]) == 2 and m["layers"][0].max() > 0 and m["because"]


def test_fossil_fuels_need_their_living_things():
    w = gm.World(LAND, 90, -90, wrap=True)
    high = np.where(LAND, 300., 0)
    sim = w.simulate()
    g = Ground(w, sim, high, gm.waters(w, sim, high, False)[1], 240)
    env = {k: np.zeros((g.h, g.w)) for k in settings([], (4, 4), 100, 200)}
    land = np.zeros((180, 360), bool)
    land[60:120, 100:260] = True
    frames = [{"t": t, "elevation": np.where(land, 300., -4000.), "plate_id": np.zeros((180, 360), int), "angle": {0: 0.}} for t in range(0, 201, 10)]
    past = past_climates(frames, [SimpleNamespace(id=0, pole_lat=90, pole_lon=0)])
    def run(**change):
        w.planet = {**EARTH, **change}
        try:
            return {k: float(f["amount"].sum()) for k, f in fossil_fuels(g, w, env, past).items()}
        finally:
            w.planet = None
    earth, bare, dead, heavy = run(), run(atmosphere="no oxygen"), run(life="silicon"), run(gravity=2.)
    assert earth["coal"] > 0 and earth["oil"] > 0 and heavy == earth
    assert bare["coal"] == 0 and bare["oil"] == earth["oil"]
    assert not any(dead.values())
    seas = run(liquid="methane", life="none")
    assert seas["gas"] > 0 and seas["tar"] > 0 and seas["coal"] == seas["oil"] == 0
    assert causes(None).plants and causes(EARTH).plants
