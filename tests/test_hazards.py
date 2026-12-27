"""hazards.py on a made-up planet, changing one cause at a time, and on Sample Earth and every preset."""
import os
import sys
import time

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import geomaker as gm
import hazards as H
import worldbuilding as wb
from engine import Engine, Environment
from planet import PRESETS, world as planet_world

ROWS, COLS = 90, 180


def made(warming=0., faults=True, **change):
    """A continent across the tropics with mountains along its west coast, a trench off it and a rift inside."""
    planet = planet_world(**change)
    land = np.zeros((ROWS, COLS), bool)
    land[20:70, 60:130] = True
    w = gm.World(land, top=90, bottom=-90, wrap=True, planet=planet, warming=warming)
    x = np.arange(COLS)
    elev = np.where(land, 200 + 2500 * np.exp(-((x - 68) / 5.) ** 2) * (1 + .5 * np.sin(np.arange(ROWS) / 2))[:, None], 0.)
    flows = {"rivers": [], "levels": [], "map": np.zeros((ROWS, COLS), int)}
    lines = [gm._ll("converge", 1, 7, "active", [(-64, -40), (-64, 0), (-64, 40)], "trench"),
             gm._ll("diverge", 1, 3, "active", [(20, -30), (25, 30)], "rift")] if faults else []
    return w, w.simulate(), elev, flows, gm.Tectonics(w), lines


def maps(**change):
    return H.hazards(made(**change))["hazards"]


@pytest.fixture(scope="module")
def base():
    return H.hazards(made())


def check(h):
    cells = h["grid"]["w"] * h["grid"]["h"]
    assert set(h["hazards"]) == set(H.NAMES)
    for key, e in h["hazards"].items():
        for m in (e["rate"], e["strength"]):
            assert m.size == cells and np.isfinite(m).all() and (m >= 0).all(), key
        assert e["can"] == (e["reason"] is None) == bool(e["rate"].any()), key
        assert e["sure"] in ("known on Earth", "possible", "imagined") and e["because"], key
        assert (e["strength"][e["rate"] > 0] > 0).all(), key
        told = H.explain(h, key, int(e["rate"].argmax()))
        wb._check_causes(wb.World(), told["because"], None)


def test_maps_and_because(base):
    check(base)
    assert all(e["can"] for k, e in base["hazards"].items()), {k: e["reason"] for k, e in base["hazards"].items()}
    assert base["ash"].any() and base["soil"].any() and base["cooling"]["sizes"][7]["degrees"] > 0


def test_plates(base):
    quiet = H.hazards(made(faults=False))["hazards"]
    assert not quiet["quake"]["can"] and "No plates" in quiet["quake"]["reason"]
    assert not quiet["tsunami"]["can"]
    assert quiet["volcano"]["rate"].sum() < base["hazards"]["volcano"]["rate"].sum()       # hot spots stay
    old = H.hazards(made(), age=13.)["hazards"]                 # inner heat used up
    assert not old["quake"]["can"] and not old["volcano"]["can"] and "used up" in old["volcano"]["reason"]


def test_plate_speed_and_kind():
    scene = made()
    slow = scene[:5] + ([dict(f, speed=2) for f in scene[5]],)
    a, b = H.hazards(scene)["hazards"], H.hazards(slow)["hazards"]
    assert a["quake"]["rate"].sum() > 2 * b["quake"]["rate"].sum() > 0
    trench, rift = (H.hazards(scene[:5] + ([f],))["hazards"]["quake"]["strength"].max() for f in scene[5])
    assert trench > rift + 1


def test_air(base):
    none = maps(pressure=0.)
    for key in ("storm", "dust", "fire"):
        assert not none[key]["can"] and "air" in none[key]["reason"], (key, none[key]["reason"])
    assert not H.hazards(made(pressure=0.))["cooling"]["can"]
    assert not maps(atmosphere="no oxygen", pressure=1.)["fire"]["can"]


def test_no_sea_or_liquid():
    dry = maps(liquid="none")
    for key in ("storm", "tsunami", "flood", "drought"):
        assert not dry[key]["can"] and dry[key]["reason"], key
    assert dry["dust"]["can"] and dry["quake"]["can"]


def test_spin(base):
    storm = base["hazards"]["storm"]
    lat = np.abs(np.array(base["grid"]["lat"]))
    at_equator = storm["rate"][lat < 3].sum()
    assert at_equator < storm["rate"][(lat > 8) & (lat < 25)].sum() / 5
    born = lambda h: next(c["value"] for c in h["because"] if c["factor"] == "storms born on the whole planet")
    slow = maps(rotation_hours=240.)["storm"]
    assert born(slow) < .5 * born(storm)
    still = maps(rotation_hours=1e5)["storm"]
    assert not still["can"] and "slowly" in still["reason"]


def test_sea_warmth(base):
    born = lambda h: next(c["value"] for c in h["storm"]["because"] if c["factor"] == "storms born on the whole planet")
    warm, cold = maps(warming=5.), maps(warming=-8.)
    assert born(warm) > born(base["hazards"]) > born(cold)
    assert warm["storm"]["strength"].max() > base["hazards"]["storm"]["strength"].max()


def test_gravity():
    # same ground and air, only the pull changes
    scene = made()
    heavy = dict(scene[0].planet, gravity=2.)
    a = H.hazards(scene)["hazards"]
    scene[0].planet = heavy
    scene[0]._ocean = None
    b = H.hazards(scene)["hazards"]
    for key in ("rate", "strength"):
        assert b["slide"][key].sum() > a["slide"][key].sum()
    assert b["dust"]["rate"].sum() < a["dust"]["rate"].sum()


def test_events():
    scene = made()

    def run(draw, seed=1):
        saved = wb.World()
        saved.set_setting("hazards.draw", draw)
        eng = Engine(saved, [Environment(scene), H.Hazards(scene)], seed=seed, end=600)
        eng.run()
        return eng

    off = Engine(wb.World(), [Environment(scene), H.Hazards(scene)], end=50)
    off.run()
    assert not off.events and not off.at(50)["harm"].any()
    eng = run(True)
    what = {e["what"] for e in eng.events}
    assert {"a great earthquake", "a great storm", "a severe drought"} <= what
    assert [e["id"] for e in eng.events] == [e["id"] for e in run(True).events]
    assert [e["places"] for e in eng.events] != [e["places"] for e in run(True, seed=2).events]
    for e in eng.events[:50]:
        wb._check_event(eng, dict(e, because=list(e["because"])))
    year = eng.events[-1]["year"]
    harm = eng.at(year)["harm"]
    assert harm.any() and harm.max() <= 1
    for e in eng.events:
        if e["year"] == year:
            for cell in e["places"]:
                assert harm[0].flat[int(cell)] > 0 or harm[1].flat[int(cell)] > 0
    cooled = [e for e in eng.events if e["what"] == "cooler years"]
    if cooled:
        assert eng.trace(cooled[0]["id"])[1]["what"] == "a great eruption"


def test_wind_change_with_height_grows_with_spin():
    season = [6, 7, 8]
    day, fast = (H._shear(H._Planet(made(rotation_hours=r), 90, 4.5, 0), season) for r in (24., 20.))
    assert np.median(fast) > 1.1 * np.median(day) > 0                   # the same belts, a faster turn


def test_strongest_storm(base):
    assert 65 < base["hazards"]["storm"]["strength"].max() < 100        # what a warm sea allows, not a cell average
    assert maps(warming=4.)["storm"]["strength"].max() > base["hazards"]["storm"]["strength"].max() + 3


def test_cold_ground_needs_less():
    scene = made()
    cold = (scene[0], dict(scene[1], T=scene[1]["T"] - 15)) + scene[2:]       # same rain, colder ground
    a, b = (H.hazards(s)["hazards"]["drought"] for s in (scene, cold))
    assert b["rate"].sum() < a["rate"].sum() and b["local"]["dry months"].sum() < a["local"]["dry months"].sum()


def test_basins_collect_dust():
    scene = made()
    hollow = scene[2].copy()
    hollow[40:46, 92:98] = 0
    hollow[30:56, 82:108] += 600
    hollow[40:46, 92:98] -= 600
    fine = [H.hazards(scene[:2] + (e,) + scene[3:])["hazards"]["dust"]["local"]["loose fine ground (0 to 1)"][21, 47]      # the maps have half as many cells each way
            for e in (scene[2], hollow)]
    assert fine[1] > .9 > fine[0] + .5


def test_giant_waves(base):
    wave = base["hazards"]["tsunami"]
    assert 5 < wave["strength"].max() < 40 and wave["rate"].max() > .01       # a trench just off the coast


@pytest.mark.parametrize("name", PRESETS)
def test_every_preset(name):
    check(H.hazards(made(preset=name)))


def test_sample_earth():
    app, faults = gm.App(), gm.earth_faults()
    app.load({"sample": "earth"})
    app.make_world(dict(top=90, bottom=-90, projection="equirectangular", warming=0, tilt=23.4, wrap=True))
    w, sim, elev, flows = app.scenes[app.tectonics({"faults": faults, "islands": False})["scene"]]
    scene = (w, sim, elev, flows, gm.Tectonics(w), faults)
    began = time.time()
    h = H.hazards(scene)
    took = time.time() - began
    print(f"\nall maps {took:.2f} s")
    assert took < 2.5                               # about .9 s alone; room for a busy machine
    check(h)
    at = lambda key, lat, lon: h["hazards"][key]["rate"][np.argmin(np.abs(np.array(h["grid"]["lat"]) - lat)),
                                                         np.argmin(np.abs(np.array(h["grid"]["lon"]) - lon))]
    assert at("quake", 36, 140) > 0 and at("quake", -33, -71) > 0 and at("quake", 52, 0) == 0
    assert at("storm", 15, 121) > at("storm", 52, 0) == 0
    assert at("dust", 23, 12) > at("dust", 0, -62)
