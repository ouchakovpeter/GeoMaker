"""Changing and copying the ground and resources of strange worlds."""
import os
import sys

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from test_other_ground import EARTH, FAULTS, scene  # noqa: F401  (also puts the program on the path)

import custom
import geomaker as gm
import planet as P
from minerals import OTHER, material_map
from nature import OTHER as OTHER_NATURE, resource_map

COLD = dict(liquid="none", atmosphere="thin", pressure=0., mean_temp=-150., life="none")
METHANE = dict(liquid="methane", atmosphere="no oxygen", pressure=1.5, mean_temp=-179., life="none")


def run(scene, planet, mine=None, only=None, nature=False):
    w, *rest = scene
    w.planet = {**EARTH, **planet}
    try:
        f = resource_map if nature else material_map
        return {m["key"]: m for m in f(w, *rest, gm.Tectonics(w), FAULTS, custom=mine, only=only)["materials"]}
    finally:
        w.planet = None


def amount(m, layer=0):
    return float(np.sum(m["layers"][layer]))


def test_every_strange_one_is_accepted_and_has_values():
    for kind, table in (("material", OTHER), ("resource", OTHER_NATURE)):
        for key in table:
            assert custom.check([{"type": kind, "key": key, "name": "Mine"}])[0]["name"] == "Mine", key
            copy = {"type": kind, "key": "custom-a", "name": "A", "like": key}
            if kind == "material":
                copy["ways"] = {"icecrust": .5}
            assert custom.check([copy]), key
    assert set(custom.OTHER_REAL) <= set(OTHER)


@pytest.mark.parametrize("planet", [COLD, METHANE])
def test_change_copy_and_reset_a_material(scene, planet):
    plain = run(scene, planet)
    key = next(k for k in plain if k in OTHER)
    base = plain[key]["base"]
    assert plain[key]["because"] and base["ways"] and base["name"] == OTHER[key][0]
    change = {"type": "material", "key": key, "name": "Renamed", "most": .1, "properties": {"burns": 3}}
    got = run(scene, planet, [change])[key]
    assert got["name"] == "Renamed" and got["because"] and got["base"] == base and amount(got, 1) < amount(plain[key], 1)    # less common
    assert [e["used"] for e in got["effects"]] == [False]                       # nothing in the model burns it
    assert run(scene, planet, [change], only=key)[key]["name"] == "Renamed"
    way = next(iter(base["ways"]))
    copy = {"type": "material", "key": "custom-c", "name": "Copy", "like": key, "ways": base["ways"], "group": base["group"],
            "properties": base["properties"], "most": base["most"]}
    got = run(scene, planet, [copy])
    assert amount(got["custom-c"]) > 0 and way in custom.check([copy])[0]["ways"]
    # on a world that does not have it, the copy finds no ground, and nothing else fails
    assert amount(run(scene, {}, [copy, change])["custom-c"]) == 0
    again = run(scene, planet, [])[key]                                         # reset
    assert "changed" not in again and amount(again) == amount(plain[key])


def test_a_property_needs_something_to_act_on(scene):
    """No water and nothing flowing: dissolving and river grains stay information; melting still acts."""
    key = "regolith"
    plain = run(scene, COLD)[key]
    got = run(scene, COLD, [{"type": "material", "key": key, "properties": {"solubility": 500, "density": 12}}])[key]
    assert not any(e["used"] for e in got["effects"]) and amount(got) == amount(plain)
    got = run(scene, COLD, [{"type": "material", "key": key, "properties": {"melting_point": -270}}])[key]
    assert got["effects"][0]["used"] and amount(got) < amount(plain)


@pytest.mark.parametrize("planet", [COLD, METHANE])
def test_change_and_copy_a_resource(scene, planet):
    plain = run(scene, planet, nature=True)
    key = next(k for k in plain if k in OTHER_NATURE)
    assert plain[key]["base"]["name"] == plain[key]["name"]
    change = {"type": "resource", "key": key, "name": "Renamed", "temp": [500, 600]}
    got = run(scene, planet, [change], nature=True)[key]
    assert got["name"] == "Renamed" and "Renamed" != got["base"]["name"] and amount(got) == 0 < amount(plain[key])
    copy = {"type": "resource", "key": "custom-r", "name": "Copy", "like": key, "group": plain[key]["base"]["group"]}
    assert amount(run(scene, planet, [copy], nature=True)["custom-r"]) > 0
    assert amount(run(scene, {}, [copy], nature=True)["custom-r"]) == 0


def test_crushed_rock_needs_air_too_thin_to_stop_impacts(scene):
    lava = P.world("Lava world")
    assert "regolith" in run(scene, lava)                                       # its air is .01 of Earth's
    assert "regolith" not in run(scene, P.world("Lava world", atmosphere="thick co2", pressure=10.))
