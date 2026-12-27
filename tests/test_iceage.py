"""iceage.py on made-up planets, changing one cause at a time, and on Sample Earth."""
import os
import sys
import time
from types import SimpleNamespace

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import geomaker as gm
import iceage as I
import peoples as P
import planet as PL
import resources_sim as R
import worldbuilding as wb
from engine import Engine, Environment
from test_peoples import H, W, Planet, world

LAT = np.linspace(70, -70, H)
LAND = np.zeros((H, W), bool)
LAND[0:4, 1:12] = True              # a northern continent reaching into the cold
WARMEST = np.tile(np.array([4., 14, 25, 28, 28, 22, 14, 6])[:, None], (1, W))


def look(land=LAND, warmest=WARMEST, **given):
    return I.outlook(PL.world(**given), land, warmest, LAT)


def test_tilt_moves_the_sea():
    more, less, none = look(tilt=35), look(), look(tilt=0)
    assert more["drop_m"] > less["drop_m"] > none["drop_m"]
    loose = look(moons=[])                                  # no moon: the tilt is not held
    assert loose["drop_m"] > less["drop_m"] and loose["period_years"] > less["period_years"]
    assert "no strong pull" in loose["why"]


def test_gas_and_sunlight_decide_whether_there_is_ice():
    assert look(warmest=WARMEST + 25)["regime"] == "small"          # thick gas: no cold summers
    assert look(warmest=WARMEST - 40)["regime"] == "frozen"
    assert look()["regime"] in ("swinging", "big")


def test_polar_land():
    low = np.zeros((H, W), bool)
    low[3:5] = True                                                 # land on the equator only
    a, b = look(), look(land=low)
    assert b["regime"] == "small" and b["drop_m"] < a["drop_m"] and "little land" in b["why"]


def test_liquid():
    for liquid in ("none", "lava"):
        out = look(liquid=liquid, life="none")
        assert out["regime"] == "none" and out["drop_m"] == 0 and out["why"]
    cold = WARMEST - 180
    methane = I.outlook({"liquid": "methane", "liquid_present": True, "mean_temp": -175}, LAND, cold, LAT)
    assert methane["drop_m"] > 0 and methane["sign"] == 1
    hot = I.outlook({"mean_temp": 90, "liquid_range": [0, 100]}, LAND, WARMEST + 75, LAT)
    assert hot["regime"] == "drying" and hot["sign"] == -1


def islands(sill=60.):
    """Two lands 40 pixels apart over a shelf `sill` m down, and a third behind deep water."""
    e = np.full((100, 200), -3000.)
    e[30:70, 20:60] = e[30:70, 100:140] = e[30:70, 170:190] = 200.
    e[48:52, 60:100] = -sill
    return e


def shelf(sill=60.):
    return I.Shelf(islands(sill), np.linspace(70, -70, 100), (10, 20))


def test_shallow_sea_makes_a_bridge():
    s = shelf()
    a, b, c = (0, -110), (0, 35), (0, 144)
    assert not s.joined(a, b, 0) and not s.joined(a, b, -55) and s.joined(a, b, -65)
    assert s.level(a, b) == -60 and s.level(a, c) == -np.inf
    assert "5 m lower" in s.why_not(a, b, -55) and "Deep sea" in s.why_not(a, c, -120)
    assert "never falls more than 30" in s.why_not(a, b, 0, drop=30)
    assert [br["level"] for br in s.bridges] == [-60]
    assert not shelf(400).bridges                                   # a deeper sill alone: no bridge
    assert s.dry(-65).sum() > s.dry(0).sum()


def test_bridges_around_the_edge_and_low_land_drowns():
    e = np.full((100, 200), -3000.)
    e[40:60, 0:30] = e[40:60, 170:200] = 200.                       # one land, over the map's edge
    e[40:60, 100:120] = e[40:60, 130:150] = 200.
    e[48:52, 120:130] = 3.                                          # a low neck
    s = I.Shelf(e, np.linspace(70, -70, 100), (10, 20))
    assert s.level((0, -170), (0, 170)) == np.inf
    assert s.joined((0, 15), (0, 70), 0) and not s.joined((0, 15), (0, 70), 5)
    assert [br["level"] for br in s.bridges] == [3]


def run(end=3000, ice=True, settings=(), floor=None, more=(), **change):
    w = world()
    w.set_setting("ice.on", ice)
    for k, v in dict(settings).items():
        w.set_setting(k, v)
    eng = Engine(w, [Planet(**change), *I.modules(w, floor=floor), *more, P.Transport(), P.Population(),
                     P.Settlements()], seed=2, end=end)
    eng.run()
    return eng


def test_off_means_the_same_history():
    assert I.modules(wb.World()) == []
    a, b = run(ice=False), Engine(world(), [Planet(), P.Transport(), P.Population(), P.Settlements()], seed=2, end=3000)
    assert np.array_equal(a.at(3000)["people"], b.at(3000)["people"])
    assert "ice" not in a.at(3000)


def cold(**kw):
    kw.setdefault("colder", -16.)
    return run(**kw)


def test_start_strength_and_by_hand():
    now = lambda eng, y=0: eng.at(y)["ice"]["now"]
    today = cold()
    assert now(today)["sea_level"] == 0 and abs(now(today, 3000)["sea_level"]) < 1
    deep = cold(settings={"ice.start": "glacial maximum"})
    assert now(deep)["sea_level"] < -20
    melting = cold(end=20000, settings={"ice.start": "melting"})
    assert now(melting)["sea_level"] < now(melting, 20000)["sea_level"]
    env = deep.at(0)
    assert env["ice_warming"].mean() < -1 and env["ice_sheet"].sum() > today.at(0)["ice_sheet"].sum()
    assert env["ice_farm"].shape == (H, W) and env["ice_sea_ice"].dtype == bool
    weak = cold(settings={"ice.start": "glacial maximum", "ice.strength": .5})
    assert now(weak)["sea_level"] > now(deep)["sea_level"]
    assert now(cold(settings={"ice.sea_level": -75}))["sea_level"] == -75
    with pytest.raises(ValueError):
        cold(settings={"ice.start": "yesterday"})


def test_emissions_sea_is_added_once():
    class Warmed(I.Module):
        name, writes = "emissions", ("climate",)

        def start(self, state, rng):
            state["climate"] = {"now": {"sea_level": 2.}}

    w = world()
    w.set_setting("ice.on", True)
    w.set_setting("ice.sea_level", -10)
    eng = Engine(w, [Planet(), Warmed(), *I.modules(w)], end=200)
    for y in (0, 200):
        assert eng.at(y)["ice"]["now"] == dict(eng.at(y)["ice"]["now"], sea_level=-8., natural=-10.)


def test_events_say_why():
    floor = np.full((80, 160), -3000.)
    floor[10:70, 10:70] = floor[10:70, 80:110] = 200.
    floor[38:42, 70:80] = -30.
    eng = cold(end=20000, floor=floor, settings={"ice.start": "glacial maximum", "ice.strength": 2})
    drowned = [e for e in eng.events if "drowns a land bridge" in e["what"]]
    assert drowned and {"sea level against today", "the sea must be below"} <= {c["factor"] for c in drowned[0]["because"]}


def test_sample_earth():
    app, faults = gm.App(), gm.earth_faults()
    app.load({"sample": "earth"})
    app.make_world(dict(top=90, bottom=-90, projection="equirectangular", warming=0, tilt=23.4, wrap=True))
    w, sim, elev, flows = app.scenes[app.tectonics({"faults": faults, "islands": False})["scene"]]
    scene = (w, sim, elev, flows, gm.Tectonics(w), faults)
    saved = wb.World()
    saved.set_setting("ice.on", True)
    saved.set_setting("ice.start", 20_000)
    made = {}
    Environment(scene).start(made, None)

    class Same(Environment):                    # the planet already read, so only the ice is timed
        def start(self, view, rng):
            for name in self.writes:
                view[name] = made[name]

    began = time.time()
    ice = I.modules(saved, scene)[0]
    eng = Engine(saved, [Same(scene), ice], seed=1)
    eng.run()
    took = time.time() - began
    env = eng.at(0)
    now = env["ice"]["now"]
    print(f"\n5000 years of ice: {took:.2f} s; 20,000 years ago the sea stood at {now['sea_level']:.0f} m")
    assert took < 1.5                           # measured .45 s alone; room for a busy machine
    assert -135 < now["sea_level"] < -105
    assert now["steady"] == 0                   # under great ice sheets no harvest can be trusted: no farming
    s, sea = ice.shelf, now["sea_level"]
    siberia, alaska, france, britain = (66, 160), (65, -150), (47, 2), (53, -1.5)
    guinea, australia, asia = (-5, 141), (-25, 135), (35, 100)
    assert s.joined(siberia, alaska, sea) and not s.joined(siberia, alaska, 0)
    assert s.joined(france, britain, sea)
    assert s.joined(guinea, australia, sea) and not s.joined(guinea, australia, 0)
    assert not s.joined(australia, asia, sea) and "Deep sea" in s.why_not(australia, asia, sea)
    g = env["grid"]
    for lat, lon in ((66, -170), (64, -150)):
        assert env["ice_walk"].flat[P._cell(env, lat, lon)], (lat, lon)
    assert env["ice_sheet"].flat[P._cell(env, 62, -100)] and env["ice_sheet"].flat[P._cell(env, 66, 20)]
    later = Engine(saved, [Same(scene), ice], seed=1, end=20_000)
    assert later.at(20_000)["ice"]["now"]["sea_level"] > -5
    assert later.at(20_000)["ice"]["now"]["steady"] == 1
    assert any("drowns a land bridge near 64° N, 172° W" in e["what"] for e in later.events)


def test_gaps_narrow_as_the_sea_falls():
    e = np.full((100, 200), -3000.)
    e[30:70, 20:60] = e[30:70, 140:180] = 200.
    e[30:70, 60:90] = e[30:70, 110:140] = -60.              # a shelf off each shore, deep water between
    s = I.Shelf(e, np.linspace(70, -70, 100), (10, 20))
    at = SimpleNamespace(planet=None, row_lat=lambda f: 70 - 140 * np.asarray(f))
    g = {"h": 10, "w": 20, "wrap": False, "km_x": [100.] * 10, "km_y": [100.] * 10}
    sim = {"T": np.full((12, 10, 20), 15.)}
    gap = lambda sea: min(x[2] for x in s.hops(sea, at, sim, g, s.dry(sea) >= .4) if x[0] % 20 < 10 <= x[1] % 20)
    assert gap(-80) < .7 * gap(0)


def test_no_bridge_where_lands_are_not_apart_today():
    for gap, sill, spoken in ((40, 60., True), (1, 60., False), (40, 3., False)):
        e = np.full((100, 200), -3000.)
        e[30:70, 20:60] = e[30:70, 60 + gap:140] = 200.
        e[48:52, 60:60 + gap] = -sill
        s = I.Shelf(e, np.linspace(70, -70, 100), (10, 20))
        assert bool(s.bridges) == spoken, (gap, sill)
        assert s.level((0, -110), (0, 40)) == -sill             # walked either way


def icy(warmest, coldest, tilt):
    """Ice on a world of one land from pole to pole, at the coldest of the cycle: (rows' latitudes, (h, w) sheet)."""
    lat = np.linspace(85, -85, H)
    wave = np.sin(np.radians(lat))[:, None] ** 2 * np.ones((1, W))     # high tilt: the equator has the coolest summers
    dip = (np.abs(lat) < 10)[:, None] * 4.
    made = dict(grid={"h": H, "w": W, "lat": lat.tolist(), "lon": np.linspace(-180, 180, W).tolist(), "wrap": True},
                planet=PL.world(tilt=tilt), land=np.ones((H, W), bool), rain=np.full((H, W), 700.),
                warmest=warmest[0] + warmest[1] * wave - dip, coldest=coldest[0] + coldest[1] * wave,
                temperature=np.zeros((H, W)) + 10, walkable=np.ones((H, W), bool))

    class Given(Environment):
        writes = tuple(made)

        def start(self, view, rng):
            for name, value in made.items():
                view[name] = value

    saved = wb.World()
    saved.set_setting("ice.on", True)
    saved.set_setting("ice.start", "glacial maximum")
    ice = I.modules(saved)[0]
    return lat, Engine(saved, [Given(None), ice], seed=1, end=100).at(0)["ice_sheet"]


def test_no_ice_on_a_warm_equator():
    lat, sheet = icy(warmest=(16.5, 25), coldest=(19.5, -40), tilt=50)
    assert not sheet[np.abs(lat) < 25].any()


def test_a_wide_belt_on_a_cold_tilted_world():
    lat, sheet = icy(warmest=(-3, 25), coldest=(-30, -5), tilt=75)
    assert sheet[np.abs(lat) < 15].all() and not sheet[np.abs(lat) > 60].any()
