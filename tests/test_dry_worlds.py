"""The climate and biome maps follow the planet's own air and liquid."""
import base64

import numpy as np
import pytest

import geomaker as G
import planet as P

LAND = G.rough_earth(360)
WETLESS = [G.IDX[c] for c in ("BWh", "BWk", "ET")]


def build(load):
    a = G.App()
    out = a.load(load)
    a.make_world({"top": 90, "bottom": -90, "projection": "equirectangular", "warming": out["warming"],
                  "tilt": out["tilt"], "wrap": True})
    faults = a.suggest({"seed": 0})["faults"]
    t = a.tectonics({"faults": faults, "islands": True, "zones": None, "land": out["land"], "ground": None, "currents": None})
    return a, out, t, faults


def pixels(text):
    import io
    from PIL import Image
    return np.asarray(Image.open(io.BytesIO(base64.b64decode(text))).convert("RGB"), int)


def plant_green(rgb):
    r, g, b = rgb[..., 0], rgb[..., 1], rgb[..., 2]
    return ((g > r + 20) & (g > b + 20)).mean()


def test_wet_world_is_untouched():
    plain, wet = G.World(LAND, 90, -90).simulate(), G.World(LAND, 90, -90, planet=P.world("Earth")).simulate()
    for key in ("T", "P", "K"):
        np.testing.assert_array_equal(plain[key], wet[key])
    assert G.biome_colours(P.world("Earth")) == [b[1] for b in G.BIOMES]
    assert not G.alien(P.world("Earth"))


def test_no_rain_means_desert_or_frozen_ground():
    T = np.array([30., 15., -30.])[None, :] * np.ones((12, 1))
    assert [G.CODES[k] for k in G.koppen(T, T * 0, np.array(True))] == ["BWh", "BWk", "ET"]


@pytest.fixture(scope="module")
def airless():
    return build({"generate": {"seed": 17, "surprise": True}})


def test_airless_world_has_no_water_anywhere(airless):
    a, load, t, faults = airless
    p = load["planet"]
    assert not p["liquid_present"] and p["rain_word"] is None
    assert P.AIRLESS in p["because"].values()
    sim = a.scenes[t["scene"]][1]
    assert not sim["P"].any()
    assert set(np.unique(sim["K"][sim["K"] >= 0])) <= set(WETLESS)
    assert not t["water"]["rivers"]
    assert not {n["name"] for n in t["water"]["names"]} & {"Lake", "Swamp", "Wetland", "Delta"}
    for name in ("biomes", "rain"):
        assert plant_green(pixels(t["images"][name])) == 0
    assert plant_green(pixels(a.satellite({"scene": t["scene"], "faults": faults})["image"])) == 0
    routes = a.routes({"scene": t["scene"]})
    assert not routes["streams"] and all(r["way"] != "sea" for r in routes["routes"])
    out = a.wb({"op": "add", "kind": "regions", "record": {"name": "R", "geometry": {"type": "Polygon", "coordinates":
                [[[-60, -40], [60, -40], [60, 40], [-60, 40], [-60, -40]]]}}})
    facts = a.wb({"op": "facts", "world": out["world"], "id": out["id"], "scene": t["scene"]})["facts"]
    assert "no rain or snow" in facts["climate"]["because"] and P.AIRLESS in facts["climate"]["because"]
    if facts["climate"]["value"].get("annual_rain_mm") is not None:
        assert facts["climate"]["value"]["annual_rain_mm"] == 0


def test_methane_rains_methane_and_nothing_green():
    p = P.world("Titan-like")
    assert p["rain_word"] == "methane rain"
    assert G.rain_says(p, 12) == "12 mm of methane rain"
    assert G.biome_colours(dict(p, life="none"))[0] != G.BIOMES[0][1]


def test_lifeless_world_takes_its_ground_colour():
    p = dict(P.world("Titan-like"), life="none")
    assert G.biome_colours(p)[-1] != G.BIOMES[-1][1]              # not water ice
    assert all(g <= r for r, g, b in G.biome_colours(p))
    assert G.ground_stops(p) != G.GROUND and G.ground_stops(P.world("Earth")) == G.GROUND
