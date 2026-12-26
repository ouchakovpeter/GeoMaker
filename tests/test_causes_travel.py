"""If one thing about the planet changes, travel and food change with it, in the right direction, and say why."""
import os
import sys

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
import geomaker as gm
from homeland import homeland, place
from planet import world as planet_world
from routes import Ground, ocean, quickest, required_ice_thickness, sea_ice_thickness, travel_map, traits, winds

Y, X = np.mgrid[:120, :240]
LAT = 90 - (Y + .5) * 1.5
LAND = ((X > 20) & (X < 70) | (X > 150) & (X < 200)) & (np.abs(LAT) < 75)        # two continents, two oceans


def make():
    """One map with its climate. The planet is swapped afterwards, so that only what travel reads differs."""
    w = gm.World(LAND, 90, -90, wrap=True)
    elev = np.where(LAND, 100 + 1500 * np.clip(1 - np.abs(X - 45) / 20, 0, 1), 0)
    sim = w.simulate(*gm.terrain_cells(w, elev))
    return w, sim, elev, gm.waters(w, sim, elev, False)[1]


SCENE = make()
EARTH = planet_world()


def on(**changed):
    """The scene on Earth's planet dict with just these entries different."""
    w = SCENE[0]
    w.planet = dict(EARTH, **changed)
    w.__dict__.pop("_ocean", None)
    return SCENE


def day(hours):
    return {"inputs": dict(EARTH["inputs"], rotation_hours=float(hours)), "wind_cells": planet_world(rotation_hours=hours)["wind_cells"]}


def days(scene, a, b, ships="ocean"):
    """Earth days between two places, each (latitude, column of 240). ships="walk": on foot only."""
    g = Ground(*scene)
    a, b = (int(np.abs(g.lat - lat).argmin()) * g.w + int(x / 240 * g.w) for lat, x in (a, b))
    if ships == "walk":
        g.boats, ships = {}, "none"
    adj, total = g.ways(ships), 0.
    done, back = quickest(adj, a, [b])
    if b not in done:
        return None
    while back[b] >= 0:
        total, b = total + adj[back[b]][b], back[b]
    return total


FLAT = ((0, 155), (0, 195))
CLIMB = ((0, 25), (0, 65))
SEA = ((15, 75), (15, 145))


def test_earth_is_exactly_as_without_a_planet():
    w = SCENE[0]
    w.planet = None
    w.__dict__.pop("_ocean", None)
    bare = travel_map(*SCENE)
    food = homeland(*SCENE, gm.Tectonics(w), [])
    same = travel_map(*on())
    again = homeland(*SCENE, gm.Tectonics(w), [])
    assert "because" not in same and not again["changes"]
    for key in ("places", "routes", "trips", "streams"):
        assert bare[key] == same[key], key
    assert np.array_equal(bare["u"], same["u"]) and np.array_equal(bare["v"], same["v"])
    assert np.array_equal(food["feed"], again["feed"]) and np.array_equal(food["fertile"], again["fertile"])
    lat = np.linspace(-90, 90, 181)
    assert all(np.array_equal(a, b) for a, b in zip(winds(lat), winds(lat, 23.4, EARTH["wind_cells"])))


def test_gravity_slows_walkers_and_climbs_but_not_currents():
    flat, climb, u = days(on(), *FLAT, "walk"), days(on(), *CLIMB, "walk"), ocean(on()[0])[0]
    heavy = on(gravity=2.)
    slower = days(heavy, *FLAT, "walk") / flat
    assert slower > 1.8 and days(heavy, *CLIMB, "walk") / climb > slower          # a hilly way suffers most
    assert np.array_equal(ocean(heavy[0])[0], u)                  # gravity is not in the gyre equations
    assert days(on(gravity=.3), *FLAT, "walk") > flat                     # short slow strides
    assert any("2.00 g" in s for s in travel_map(*on(gravity=2.))["because"])


def test_thin_air_pushes_less_and_tires_walkers():
    sea, flat, u = days(on(), *SEA), days(on(), *FLAT), ocean(on()[0])[0]
    thin = on(pressure=.4)
    assert days(thin, *SEA) > 1.3 * sea and days(thin, *FLAT) > 1.5 * flat
    assert np.abs(ocean(thin[0])[0]).max() < np.abs(u).max()
    assert days(on(pressure=3.), *SEA) == pytest.approx(sea)      # thick air moves slower: no more push


def test_day_length_changes_wind_belts_currents_and_days_but_not_the_walk():
    base = travel_map(*on())
    flat, u = days(on(), *FLAT), ocean(on()[0])[0]
    slow = on(**day(60))
    assert days(slow, *FLAT) == flat                              # the same hours of walking
    assert not np.allclose(ocean(slow[0])[0], u)
    out = travel_map(*slow, own=[{"x": .65, "y": .5, "size": 1}, {"x": .8, "y": .5, "size": 1}], auto=False)
    plain = travel_map(*on(), own=[{"x": .65, "y": .5, "size": 1}, {"x": .8, "y": .5, "size": 1}], auto=False)
    assert out["trip"](0, 1)["out"]["days"] == pytest.approx(plain["trip"](0, 1)["out"]["days"] / 2.5, abs=.1)
    assert any("60 hours" in s for s in out["because"]) and "because" not in base
    at = lambda lat, cells: float(winds(lat, 0, cells)[0])       # towards the east
    assert at(40, 3) > 0 > at(40, 2) and at(60, 2) > 0            # fewer belts: the trades reach farther
    assert at(7, 7) < 0 < at(19, 7)                               # more belts: westerlies much nearer the equator
    assert not winds(np.array([15., 40.]), 0, 0)[0].any()


def test_a_frozen_sea_stops_ships_and_leaves_walking_alone():
    w, sim, elev, flows = on()
    flat = days((w, sim, elev, flows), *FLAT, "walk")
    cold = (w, dict(sim, T=np.where(w.land, sim["T"], -30.)), elev, flows)          # only the sea freezes
    warm = (w, dict(sim, T=np.full_like(sim["T"], 15.)), elev, flows)
    ice_days = days(cold, *SEA)
    sail_days = days(warm, *SEA)
    assert ice_days is not None and ice_days > sail_days
    # Rough sea ice is slower than easy flat land (pace > 1.0, i.e. slower than WALK = 30 km/day).
    g_cold = Ground(*cold)
    ice_pace = g_cold.pace()[g_cold.ice_walk]
    assert ice_pace.min() > 1.5 and ice_pace.max() > ice_pace.min()
    out = travel_map(*cold)
    assert "sea" not in {r["way"] for r in out["routes"]}
    assert any("frozen" in s and "sled" in s for s in out["because"])
    assert days(cold, *FLAT, "walk") == flat


def test_frozen_sea_crossing_depends_on_temperature_and_gravity():
    assert required_ice_thickness(4.) == pytest.approx(2 * required_ice_thickness(1.))
    assert sea_ice_thickness(-30., 0.) > sea_ice_thickness(-12., 0.) > sea_ice_thickness(-9.5, 0.) > 0
    assert sea_ice_thickness(-7., 0.) == 0.
    w, sim, elev, flows = on()
    # -9.5 C gives 0.15 m ice: too thin at 1 g (0.30 m needed), thick enough at 0.25 g (0.15 m needed).
    thin = (w, dict(sim, T=np.where(w.land, sim["T"], -9.5)), elev, flows)
    assert days(thin, *SEA) is None
    assert any("not stay thick enough" in s for s in travel_map(*thin)["because"])
    w_low, sim_low, elev_low, flows_low = on(gravity=.25)
    assert days((w_low, dict(sim_low, T=np.where(w_low.land, sim_low["T"], -9.5)), elev_low, flows_low), *SEA) is not None
    # -12 C gives 0.40 m ice: carries travellers at 1 g (0.30 m needed), fails at 2 g (0.42 m needed).
    mid_1g = (w, dict(sim, T=np.where(w.land, sim["T"], -12.)), elev, flows)
    assert days(mid_1g, *SEA) is not None
    w_hi, sim_hi, elev_hi, flows_hi = on(gravity=2.)
    mid_2g = (w_hi, dict(sim_hi, T=np.where(w_hi.land, sim_hi["T"], -12.)), elev_hi, flows_hi)
    assert days(mid_2g, *SEA) is None


def test_no_liquid_means_no_ships_or_currents():
    dry = on(liquid="none", liquid_present=False)
    out = travel_map(*dry)
    assert "sea" not in {r["way"] for r in out["routes"]} and "river" not in {r["way"] for r in out["routes"]}
    assert not out["u"].any() and any("no liquid" in s and "dry sea basins" in s for s in out["because"])
    # Travellers can walk across the dry basin floor between the two continents.
    assert days(dry, *SEA) is not None
    own = [{"x": .2, "y": .5, "size": 1.}, {"x": .75, "y": .5, "size": 1.}]
    cross = travel_map(*dry, own=own, auto=False)
    trip = cross["trip"](0, 1)
    assert trip is not None and trip["out"]["km"].get("land", 0) > 1000 and "sea" not in trip["out"]["km"]


def test_the_liquid_changes_ships():
    water = traits(on()[0])
    light = traits(on(liquid="methane", atmosphere="no oxygen")[0])
    assert light.port < water.port and light.draught > water.draught and light.sails > water.sails
    assert traits(on(liquid="sulfuric acid")[0]).sails < water.sails
    lava_scene = on(liquid="lava")
    lava = travel_map(*lava_scene)
    assert "sea" not in {r["way"] for r in lava["routes"]}
    assert any("molten" in s and "walked" in s for s in lava["because"])
    assert days(lava_scene, *SEA) is None
    own = [{"x": .2, "y": .5, "size": 1.}, {"x": .75, "y": .5, "size": 1.}]
    assert travel_map(*lava_scene, own=own, auto=False)["trip"](0, 1) is None


def test_earth_polar_routes_stay_unchanged():
    earth = on()
    g = Ground(*earth)
    assert not g.ice_walk.any() and not g.dry_walk.any()
    polar_own = [{"x": .2, "y": .09, "size": 1.}, {"x": .75, "y": .09, "size": 1.}]   # ~74 deg N on both continents
    no_ships = travel_map(*earth, ships="none", own=polar_own, auto=False)
    assert "because" not in no_ships and no_ships["trip"](0, 1) is None
    with_ships = travel_map(*earth, ships="ocean", own=polar_own, auto=False)
    assert "because" not in with_ships and with_ships["trip"](0, 1) is not None


def test_a_methane_sea_is_not_ice_at_its_own_temperatures():
    w, sim, elev, flows = on(liquid="methane", atmosphere="no oxygen")
    assert days((w, dict(sim, T=np.full_like(sim["T"], -175.)), elev, flows), *SEA)


def food(**changed):
    scene = on(**changed)
    return homeland(*scene, gm.Tectonics(scene[0]), [])


def test_the_same_ground_feeds_by_gravity_air_day_and_year():
    base = food()
    total = base["feed"].sum()
    assert total > 0
    year = {"inputs": dict(EARTH["inputs"], distance=.2, star_mass=.2)}
    for changed, word in (({"gravity": 2.}, "2.00 g"), ({"pressure": .25}, "pressure"), (day(60), "60 hour"), (year, "year lasts")):
        out = food(**changed)
        assert out["feed"].sum() < total, changed
        assert np.array_equal(out["fertile"], base["fertile"])     # the soil itself is the same
        j, i = np.unravel_index(out["feed"].argmax(), out["feed"].shape)
        assert any(word in s for s in place(out, (i + .5) / out["w"], (j + .5) / out["h"])["held_back"]), word
    assert food(gravity=.5)["feed"].sum() > total


@pytest.mark.parametrize("change", [{}, {"radius": 2}, {"radius": .5}, {"density": .6}, {"density": 1.5}, {"pressure": .3},
    {"pressure": 3}, {"rotation_hours": 10}, {"rotation_hours": 60}, {"tilt": 0}, {"tilt": 45}, {"star_mass": .6},
    {"star_mass": 1.3}, {"distance": .85}, {"distance": 1.2}, {"water_level": 2000}, {"liquid": "methane"},
    {"liquid": "ammonia"}, {"liquid": "none"}], ids=str)
def test_no_trip_is_faster_than_the_hull_and_current_or_slower_than_a_crawl(change):
    p = planet_world(**change)
    w = gm.World(LAND, 90, -90, wrap=True, warming=min(max(p["mean_temp"] - 15, -220), 2000), tilt=p["inputs"]["tilt"],
                 size=p["inputs"]["radius"], planet=p)
    _, sim, elev, flows = SCENE
    sim = w.simulate(*gm.terrain_cells(w, elev))
    own = [{"x": x / 240, "y": y, "size": 1.} for x, y in ((25, .5), (65, .4), (155, .5), (195, .6))]
    trip = travel_map(w, sim, elev, flows, own=own, auto=False, network=False)["trip"]
    g = trip.ground
    top = max(150 * g.t.hull, 90 + 45) + 86.4 * float(np.hypot(g.u, g.v).max())        # or a river boat going down
    for a in range(4):
        for b in range(4):
            best = a != b and trip.best(a, b)
            if best:
                speed = sum(best["km"].values()) / (best["days"] * g.t.day)     # km an Earth day
                assert 2 < speed <= top, (a, b, speed, top)


def test_a_ship_cannot_sail_up_a_current_faster_than_itself():
    g = Ground(*on())
    free = g.ways()
    g.u = np.where(g.land, 0., 5.)                      # 432 km a day towards the east
    held = g.ways()
    west = [(i, i - 1) for i, steps in enumerate(free) if i % g.w and i - 1 in steps
            and not g.walkable.flat[i] and not g.walkable.flat[i - 1]]
    assert west and not any(j in held[i] for i, j in west)
