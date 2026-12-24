"""Forests, soil, water and crops follow the climate, the rivers and the volcanoes."""
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import geomaker as gm
from nature import COVER, KEYS, resource_map

WHOLE = dict(top=90, bottom=-90, projection="equirectangular", warming=0, tilt=23.4, wrap=True)


@pytest.fixture(scope="module")
def earth():
    a, faults = gm.App(), gm.earth_faults()
    a.load({"sample": "earth"})
    a.make_world(dict(WHOLE))
    scene = a.tectonics({"faults": faults, "islands": False})["scene"]
    out = resource_map(*a.scenes[scene], gm.Tectonics(a.scenes[scene][0]), faults)
    out["by"] = {m["key"]: m for m in out["materials"]}
    return a, scene, faults, out


def at(out, key, lat, lon, layer=0, r=2):
    """Highest value around a place."""
    j, i = int((90 - lat) / 180 * out["h"]), int((lon + 180) / 360 * out["w"])
    return float(out["by"][key]["layers"][layer][max(0, j - r):j + r + 1, max(0, i - r):i + r + 1].max())


def test_layers_nest_and_everything_is_filled_in(earth):
    out = earth[3]
    assert [m["key"] for m in out["materials"]] == KEYS
    for m in out["materials"]:
        supply, reach = m["layers"]
        assert supply.shape == (out["h"], out["w"]) and np.isfinite(supply).all() and 0 <= supply.min() and supply.max() <= 1
        assert (reach <= supply + 1e-9).all() and reach.min() >= 0 and supply.max() > .3
        assert m["deposits"] and len(m["deposits"]) <= 10 and 0 <= m["group"] < len(out["groups"])
    assert out["rock"].max() < len(COVER)


AMAZON, CONGO, BORNEO, SAHARA, SIBERIA, FRANCE, KENYA = (-4, -62), (1, 21), (1, 114), (23, 10), (60, 100), (47, 2), (-1, 36)


@pytest.mark.parametrize("key, good, bad", [
    ("rubber", [AMAZON, BORNEO], [SAHARA, SIBERIA, FRANCE]), ("tropical", [AMAZON, CONGO], [SAHARA, SIBERIA, FRANCE]),
    ("conifer", [SIBERIA], [AMAZON, SAHARA]), ("broadleaf", [FRANCE], [AMAZON, SAHARA]), ("wheat", [FRANCE], [AMAZON, SAHARA]),
    ("coffee", [KENYA], [SIBERIA, FRANCE, SAHARA]), ("forest", [AMAZON, SIBERIA], [SAHARA]), ("cocoa", [AMAZON], [FRANCE, SIBERIA])])
def test_things_grow_where_they_do_on_earth(earth, key, good, bad):
    out = earth[3]
    assert min(at(out, key, *p) for p in good) > .3 > .1 > max(at(out, key, *p) for p in bad)


def test_ice_is_barren_and_fish_live_in_the_sea(earth):
    out = earth[3]
    for m in out["materials"]:
        if m["key"] != "fish":
            assert at(out, m["key"], -82, 60) < .1, m["key"]
    assert at(out, "fish", 56, 3) > .5 > .1 > at(out, "fish", 0, -135)


def test_rainforest_soil_is_poorer_than_grassland_soil(earth):
    out = earth[3]
    mean = lambda la, lo: float(out["by"]["farmland"]["layers"][0][int((90 - la - 4) / 180 * out["h"]):int((90 - la + 4) / 180 * out["h"]),
                                                                  int((lo + 176) / 360 * out["w"]):int((lo + 184) / 360 * out["w"])].mean())
    assert mean(49, 32) > mean(*AMAZON)


def test_the_page_gets_packed_grids(earth):
    a, scene, faults, _ = earth
    out = a.nature({"scene": scene, "faults": faults})
    assert out is a.nature({"scene": scene, "faults": faults})
    n = out["w"] * out["h"]
    assert len(gm.base64.b64decode(out["rock"])) == n
    for m in out["materials"]:
        assert [len(gm.base64.b64decode(v)) for v in m["layers"]] == [n, n] and min(m["full"]) >= .6
    with pytest.raises(ValueError):
        a.nature({"scene": 999})


def test_no_faults_small_and_mercator_worlds():
    y, x = np.mgrid[:150, :300]
    for land, world in (((abs(x - 150) < 5) & (abs(y - 75) < 5), dict(top=42, bottom=40, wrap=False)),
                        ((abs(x - 150) < 60) & (abs(y - 75) < 50), dict(top=85, bottom=-85, projection="mercator", wrap=True))):
        w = gm.World(land, **world)
        elev = np.where(land, 50., 0)
        sim = w.simulate()
        out = resource_map(w, sim, elev, gm.waters(w, sim, elev, False)[1], gm.Tectonics(w), [])
        assert all(np.isfinite(v).all() for m in out["materials"] for v in m["layers"])
