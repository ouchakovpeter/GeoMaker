"""Land that could feed many people follows from soil, water, crops and animals, and says why."""
import os
import sys
import time
from types import SimpleNamespace

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")       # as the app does; idle BLAS threads would skew the timing
import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import geomaker as gm
from homeland import homeland, place
from nature import resource_map, silt

WHOLE = dict(top=90, bottom=-90, projection="equirectangular", warming=0, tilt=23.4, wrap=True)


@pytest.fixture(scope="module")
def earth():
    a, faults = gm.App(), gm.earth_faults()
    a.load({"sample": "earth"})
    a.make_world(dict(WHOLE))
    world, sim, elev, flows = a.scenes[a.tectonics({"faults": faults, "islands": False})["scene"]]
    scene = (world, sim, elev, flows, gm.Tectonics(world), faults)
    start = time.time()
    out = homeland(*scene)
    return scene, out, time.time() - start


def at(out, lat, lon):
    return place(out, (lon + 180) / 360, (90 - lat) / 180)


def test_map_is_complete_and_quick(earth):
    _, out, seconds = earth
    assert out["reason"] is None and seconds < 4        # about 0.8 s alone; room for the other tests running beside it
    for k in ("feed", "fertile"):
        a = out[k]
        assert a.shape == (out["h"], out["w"]) and np.isfinite(a).all() and a.min() >= 0 and a.max() <= 1
        assert not a[~out["land"]].any()


def test_good_and_bad_land_on_earth(earth):
    out = earth[1]
    good = [at(out, *p) for p in ((35.5, 114), (30.5, 115), (49, 32), (47, 2))]        # China's two rivers, Ukraine, France
    bad = [at(out, *p) for p in ((23, 10), (65, 100), (72, -40))]                      # Sahara, Siberia, Greenland
    assert min(p["feed"] for p in good) > .4 > .1 > max(p["feed"] for p in bad)
    assert all(p["because"] for p in good)
    assert any("rain to farm" in s for s in bad[0]["held_back"])
    assert any("frozen" in s for s in bad[2]["held_back"])
    assert at(out, 0, -135)["held_back"] == ["This is sea."]


def test_animals_add_food_only_where_they_are_and_are_named(earth):
    scene, out, _ = earth
    west = np.zeros((10, 20))
    west[:, :10] = 1
    cow = {"name": "Grazer", "uses": ["Meat", "Milk, eggs and honey", "Pulling (ploughs and carts)", "Manure for fields and fuel"], "where": west}
    more = homeland(*scene, animals=[cow, {"name": "Zebra", "uses": ["Meat"], "can": "no"}])
    assert (more["feed"] >= out["feed"] - 1e-9).all()
    half = out["w"] // 2
    assert more["feed"][:, :half - 20].sum() > 1.05 * out["feed"][:, :half - 20].sum()
    assert np.allclose(more["feed"][:, half + 20:-20], out["feed"][:, half + 20:-20])
    said = " ".join(at(more, 41, -92)["because"])
    assert "Grazer" in said and "Zebra" not in said


def test_river_mud_grows_with_the_river_and_the_mountains_above_it():
    def mud(q, hill):
        g = SimpleNamespace(h=10, w=20, wrap=False, land=np.ones((10, 20), bool), rough=np.zeros((10, 20)), e=np.zeros((10, 20)))
        g.e[:, :5] = hill
        river = {"x": [(i + .5) / 20 for i in range(2, 18)], "y": [.55] * 16, "q": [q * (i + 1) / 16 for i in range(16)], "end": "sea"}
        return silt(g, {"rivers": [river]})[5, 17]
    assert mud(10000, 3000) > mud(300, 3000) > 0 == mud(10000, 0)


@pytest.mark.parametrize("planet, word", [
    ({"liquid": "none", "liquid_present": False, "life": "none"}, "no liquid water"),
    ({"liquid": "methane", "liquid_present": True, "life": "carbon"}, "no liquid water"),
    ({"liquid": "water", "liquid_present": True, "life": "none"}, "Nothing lives"),
    ({"liquid": "water", "liquid_present": True, "life": "carbon", "creatures": [{"name": "Microbes"}]}, "microbes")])
def test_worlds_without_water_or_life_are_empty_and_say_why(planet, word):
    land = np.zeros((150, 300), bool)
    land[40:110, 80:220] = True
    world = SimpleNamespace(land=land, land_hi=land, planet=planet)
    out = homeland(world, None, None, None, None, [])
    assert not out["feed"].any() and word.lower() in out["reason"].lower()
    assert place(out, .5, .5)["held_back"] == [out["reason"]]


def test_a_desert_river_from_wet_mountains_feeds_its_banks():
    land = np.zeros((200, 400), bool)
    land[60:140, 100:300] = True
    w = gm.World(land, 45, 5, wrap=False)
    x = np.mgrid[:200, :400][1]
    elev = np.where(land, 60 + (x - 100) * .5 + np.maximum(x - 240, 0) * 50., 0)     # a plain falling west from the hills
    sim = w.simulate()
    rain = np.where(np.arange(w.w) >= .6 * w.w, 250., 6.) * np.ones((w.h, 1))       # mm a month: wet only up in the hills
    sim = dict(sim, P=np.stack([rain] * len(sim["P"])), T=np.full_like(sim["T"], 22.))
    sim["high"] = sim["high"] * 0
    flows = gm.waters(w, sim, elev, False)[1]
    faults = []
    made = resource_map(w, sim, elev, flows, gm.Tectonics(w), faults, raw=True)
    out = homeland(w, sim, elev, flows, gm.Tectonics(w), faults)
    desert = out["land"] & (np.arange(out["w"]) < .55 * out["w"])
    on_river = desert & (made["g"].flow > 100)
    far = desert & (made["g"].flow == 0)
    assert on_river.any() and np.median(out["feed"][on_river]) > .3 > .1 > np.median(out["feed"][far])
    rj, ri = np.argwhere(on_river)[0]
    fj, fi = np.argwhere(far)[0]
    bank = place(out, (ri + .5) / out["w"], (rj + .5) / out["h"])
    away = place(out, (fi + .5) / out["w"], (fj + .5) / out["h"])
    assert any("river" in s.lower() or "mud" in s.lower() for s in bank["because"])
    assert any("rain" in s.lower() for s in away["held_back"])


def test_farmland_reasons_cover_climate_rivers_gravity_and_air(earth):
    out = earth[1]
    # Every land cell on Earth has at least one plain-language reason (helping or holding it back).
    has_why = np.max(np.stack(list(out["why"].values())), axis=0) >= .03
    has_held = np.max(np.stack(list(out["held"].values())), axis=0) > .4
    assert (has_why | has_held)[out["land"]].all()
    # River floodplain on Earth explains both climate/soil and river/floodplain help.
    river_plain = at(out, 35.5, 114)
    joined = " ".join(river_plain["because"]).lower()
    assert ("warmth and rain" in joined or "soil" in joined) and ("river" in joined or "floodplain" in joined)

    # Planet-level gravity and air pressure reasons appear in because (helping) or held_back (limiting).
    import planet as P
    land = np.zeros((90, 180), bool)
    land[20:70, 40:140] = True
    w = gm.World(land, 60, -40, wrap=False)
    elev = np.where(land, 150., 0)
    sim = w.simulate(*gm.terrain_cells(w, elev))
    flows = gm.waters(w, sim, elev, False)[1]
    base_planet = P.world("Earth")

    for chg, field, word in (
        ({"gravity": 2.0}, "held_back", "2.00 g"),
        ({"gravity": 0.5}, "because", "0.50 g"),
        ({"pressure": 0.25}, "held_back", "pressure"),
        ({"pressure": 0.0}, "held_back", "air pressure"),
    ):
        w.planet = {**base_planet, **chg}
        res = homeland(w, sim, elev, flows, gm.Tectonics(w), [])
        p = place(res, .5, .5)
        assert any(word in s.lower() for s in p[field]), (chg, p)

    # Even a marginal land cell below normal display thresholds still explains what limits or helps it.
    marginal = {
        "w": 1, "h": 1, "reason": None, "changes": [], "animals": {},
        "land": np.array([[True]]), "feed": np.array([[0.05]]), "fertile": np.array([[0.45]]),
        "why": {"rain": np.array([[0.01]])}, "held": {"soil": np.array([[0.25]])},
    }
    p = place(marginal, .5, .5)
    assert p["held_back"] == ["Poor soil."]
