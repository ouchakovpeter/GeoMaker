"""What a strange world's ground holds instead of Earth's: each entry comes and goes with one cause."""
import os
import sys

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")     # its threads make one small solve take seconds on a busy PC
import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import geomaker as gm
import planet as P
from minerals import MATERIALS, OTHER, material_map
from nature import OTHER as OTHER_NATURE, RESOURCES, resource_map

LAND = np.zeros((90, 180), bool)
LAND[5:85, 30:150] = True                              # from near one pole to near the other


def fault(kind, x):
    return {"type": kind, "side": 1, "speed": 7, "age": "active", "pts": [{"x": x, "y": y, "hx": None, "hy": None} for y in (.2, .5, .8)]}


FAULTS = [fault("converge", .25), fault("diverge", .55), fault("converge", .75)]
EARTH = P.world("Earth")


@pytest.fixture(scope="module")
def scene():
    """One map, climate and rivers, the same for every planet, so that only the named input differs."""
    w = gm.World(LAND, 85, -85, wrap=False)
    elev = np.where(LAND, gm.Tectonics(w).run(FAULTS, False)["elev"] + 60, 0)
    sim = w.simulate(*gm.terrain_cells(w, elev))
    return w, sim, elev, gm.waters(w, sim, elev, False)[1]


def make(scene, base=None, inputs=None, **change):
    """Materials and resources, by key, on the Earth planet with `base` and then `change` on top."""
    w, *rest = scene
    w.planet = {**EARTH, **(base or {}), **change}
    w.planet["inputs"] = {**w.planet["inputs"], **(inputs or {})}
    try:
        args = (w, *rest, gm.Tectonics(w), FAULTS)
        out = material_map(*args), resource_map(*args)
    finally:
        w.planet = None
    for o in out:
        assert all(0 <= m["group"] < len(o["groups"]) for m in o["materials"])
    return {m["key"]: m for o in out for m in o["materials"]}


def new(out):
    return set(out) & (set(OTHER) | set(OTHER_NATURE))


AIRLESS = {"atmosphere": "thin", "pressure": 0., "liquid": "none", "liquid_present": False, "heat_life": 1.}
DRY = {"liquid": "none", "liquid_present": False}


def test_earth_and_worlds_like_it_get_nothing_new(scene):
    w, *rest = scene
    args = (w, *rest, gm.Tectonics(w), FAULTS)
    plain = material_map(*args), resource_map(*args)       # no planet at all, as old saves come in
    for change in ({}, {"gravity": 2.}, {"pressure": .3}, {"atmosphere": "no oxygen"}, {"mean_temp": 30.}):
        out = make(scene, **change)
        assert not new(out), change
    out = make(scene)
    assert [m["key"] for m in plain[0]["materials"]] == [m[0] for m in MATERIALS]
    for m in plain[0]["materials"] + plain[1]["materials"]:
        a = out[m["key"]]
        assert set(a) == set(m) and a["use"] == m["use"] and a["deposits"] == m["deposits"], m["key"]
        assert all(np.array_equal(p, q) for p, q in zip(a["layers"], m["layers"])), m["key"]
    assert plain[0]["groups"] == make_groups(scene)


def make_groups(scene):
    w, *rest = scene
    w.planet = EARTH
    try:
        return material_map(w, *rest, gm.Tectonics(w), FAULTS)["groups"]
    finally:
        w.planet = None


def test_every_entry_says_why_how_sure_and_what_for(scene):
    out = make(scene, AIRLESS)
    assert new(out)
    for key in new(out):
        m = out[key]
        assert m["because"][0].startswith("Because") and ", so " in m["because"][0], key
        assert m["label"] in ("known", "possible", "imagined") and m["for"] and m["fixed"], key
        assert set(m["for"]) <= {"building", "tools", "fuel", "container", "energy"}, key
        assert m["because"][0] in m["use"] and m["layers"][0].max() > 0, key


def test_no_air_brings_what_impacts_and_the_stars_wind_leave(scene):
    air, thin, bare = make(scene, AIRLESS, pressure=1.), make(scene, AIRLESS, pressure=.01), make(scene, AIRLESS)
    for k in ("regolith", "impactglass"):                     # falling stones get through thin air too
        assert k in bare and k in thin and k not in air, k
    for k in ("windgas", "sunlight"):                         # the star's wind and light need no air at all
        assert k in bare and k not in thin and k not in air, k
    assert "meteoriron" in bare and bare["meteoriron"]["deposits"]


def test_a_magnetic_field_or_distance_keeps_the_stars_wind_away(scene):
    bare = make(scene, AIRLESS)
    assert "windgas" not in make(scene, AIRLESS, heat_life=9.)
    far = make(scene, AIRLESS, inputs={"distance": 2.})
    assert far["windgas"]["layers"][0].sum() < .5 * bare["windgas"]["layers"][0].sum()


def test_shadowed_craters_need_an_upright_axis(scene):
    assert "shadowice" not in make(scene, AIRLESS)
    out = make(scene, AIRLESS, inputs={"tilt": 1.5})
    ice = out["shadowice"]["layers"][0]
    assert ice[len(ice) // 3: -len(ice) // 3].max() == 0 < ice.max()      # only near the poles


def test_cold_and_distance_make_ice_the_rock(scene):
    cold = {**AIRLESS, "mean_temp": -100.}
    assert "ice" not in make(scene, cold) and "basalt" in make(scene, cold)
    out = make(scene, cold, inputs={"distance": 5.})
    assert "ice" in out and "basalt" not in out
    assert "dryice" not in out and "nitrogenice" not in out
    assert "dryice" in make(scene, cold, mean_temp=-190., inputs={"distance": 5.})
    assert "nitrogenice" in make(scene, cold, mean_temp=-225., inputs={"distance": 5.})


def test_methane_brings_ice_sand_tar_and_fuel(scene):
    cold = {"atmosphere": "no oxygen", "mean_temp": -175.}
    water, methane = make(scene, cold, liquid_present=False), make(scene, cold, liquid="methane")
    assert "ice" in water and "ice" in methane                # frozen water is rock too
    for k in ("tar", "localliquid"):
        assert k in methane and k not in water, k
    assert "organics" in methane and methane["localliquid"]["name"].startswith("Liquid methane")
    assert "organics" not in make(scene, cold, liquid_present=False, mean_temp=20.)
    assert "listed on its own" in methane["water"]["use"]


def test_each_liquid_leaves_its_own(scene):
    air = {"atmosphere": "no oxygen"}
    acid, ammonia = make(scene, air, liquid="sulfuric acid"), make(scene, air, liquid="ammonia")
    assert {"sulfates", "acidsilica", "vitriol", "localliquid"} <= new(acid) and "ammoniasalt" not in acid
    assert {"ammoniasalt", "localliquid"} <= new(ammonia) and not {"sulfates", "vitriol"} & set(ammonia)
    dry = make(scene, air, liquid="sulfuric acid", liquid_present=False)
    assert not {"sulfates", "vitriol", "localliquid"} & set(dry)


def test_heat_brings_salts_frost_and_heat_proof_crust(scene):
    air = {**DRY, "atmosphere": "thick co2", "pressure": 90., "lapse_rate": 8.}
    mild, hot = make(scene, air, mean_temp=40.), make(scene, air, mean_temp=450.)
    assert "chlorides" in hot and "chlorides" not in mild
    assert "metalfrost" in hot and "metalfrost" not in mild
    assert "metalfrost" not in make(scene, air, mean_temp=450., pressure=.01)
    lava = {**DRY, "liquid": "lava", "atmosphere": "thin", "pressure": .01}
    assert "basaltglass" in make(scene, lava, mean_temp=900.)
    assert "refractory" not in make(scene, lava, mean_temp=900.) and "refractory" in make(scene, lava, mean_temp=1500.)


def test_perchlorate_needs_thin_air(scene):
    thin = {**DRY, "atmosphere": "thin", "mean_temp": -60.}
    assert "perchlorate" in make(scene, thin, pressure=.01)
    assert "perchlorate" not in make(scene, thin, pressure=1.) and "perchlorate" not in make(scene, thin, pressure=0.)


def test_without_coal_or_wood_hot_ground_is_the_energy(scene):
    assert "groundheat" in make(scene, DRY) and "groundheat" not in make(scene, DRY, heat_life=2.)


def test_built_in_and_custom_entries_stay(scene):
    w, *rest = scene
    mine = [{"type": "material", "key": "custom-x", "name": "X", "ways": {"granite": 1}},
            {"type": "material", "key": "iron", "name": "My iron"}]
    w.planet = {**EARTH, **AIRLESS}
    try:
        args = (w, *rest, gm.Tectonics(w), FAULTS)
        full = material_map(*args, custom=mine)["materials"]
        one = material_map(*args, custom=mine, only="custom-x")["materials"]
        nat = resource_map(*args)["materials"]
    finally:
        w.planet = None
    keys = [m["key"] for m in full]
    assert keys[:len(MATERIALS)] == [m[0] for m in MATERIALS] and "custom-x" in keys and "regolith" in keys
    assert [m["key"] for m in one] == ["custom-x"]
    assert [m["key"] for m in nat][:len(RESOURCES)] == [r[0] for r in RESOURCES]
