"""ways.py on the made-up planet of test_peoples.py, changing one cause at a time, and against real cases on Sample Earth."""
import json
import math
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
import iceage
import peoples as P
import ways
import worldbuilding as wb
from engine import Engine, Environment, Module
from test_peoples_ui import ok
from test_peoples import H, W, Planet, cell, land_and_river, world

# real kinds: yearly °C where each is kept, weight, days without drinking, km a day (round figures from husbandry)
CAMEL = {"name": "dromedary", "temp": [10, 35], "rain": [0, 600], "kg": 500, "dry_days": 10, "km_day": 35}
LLAMA = {"name": "llama", "temp": [-2, 18], "kg": 130, "dry_days": 4, "km_day": 20}
REINDEER = {"name": "reindeer", "temp": [-20, 3], "kg": 150, "km_day": 35, "pull": True}
DOG = {"name": "sled dog team", "temp": [-45, 5], "kg": 180, "km_day": 60, "pull": True}


class Ground(Planet):
    """test_peoples' planet with any state replaced."""

    def __init__(self, put=(), **change):
        super().__init__(**change)
        self.put = dict(put)

    def start(self, state, rng):
        super().start(state, rng)
        for name, value in self.put.items():
            state[name] = value


def grid(value):
    return np.full((H, W), value, float)


DESERT = {"rain": grid(20), "river_flow": grid(0), "coldest": grid(15), "warmest": grid(35), "temperature": grid(25)}
ARCTIC = {"rain": grid(300), "coldest": grid(-30), "warmest": grid(8), "temperature": grid(-11)}


def run(put=(), beasts=(), settings=(), end=100, on=True, **change):
    w = world()
    w.set_setting("travel.on", on)
    for k, v in dict(settings).items():
        w.set_setting(k, v)
    mods = [Ground(put, **change), P.Transport(), P.Population(), *ways.modules(w, beasts=beasts), P.Settlements()]
    eng = Engine(w, mods, seed=2, end=end)
    eng.run()
    return eng, eng.at(end)


def links(env, way):
    return len(env["travel"][way]["src"])


def open_months(env, way):
    return {m for m in range(12) if (env["travel"][way]["season"] >> m & 1).any()}


def test_off_means_the_same_history():
    assert ways.modules(wb.World()) == []
    off, on = run(on=False, end=500)[1], run(end=500)[1]
    assert "travel" not in off
    for key in ("people", "farming", "band"):
        assert np.array_equal(off[key], on[key]), key


def test_same_seed_same_result():
    a, b = run(end=1000)[1], run(end=1000)[1]
    assert a["drifted"] == b["drifted"]
    for way, entry in a["travel"].items():
        assert np.array_equal(entry["src"], b["travel"][way]["src"]), way


def test_river_is_a_road_and_freezes():
    eng, env = run()
    assert links(env, "river") and open_months(env, "river") == set(range(12))
    cold = run(ARCTIC)[1]
    assert cold["travel"]["river"]["load"].max() > env["travel"]["river"]["load"].max()       # sledges on the ice
    dry = run({"river_flow": grid(0)})[0]
    assert "river" in " ".join(ways.why_not(dry, 100, "river", cell(3, 3)))


def test_animals_need_climate_keepers_and_to_be_alive():
    warm = run(beasts=[CAMEL], put={"temperature": grid(20)}, end=4000)     # once somebody herds or farms
    assert links(warm[1], "pack")
    assert not links(run(beasts=[CAMEL], put=ARCTIC)[1], "pack")
    lost = run(beasts=[CAMEL], settings={"travel.lost": ["dromedary"]})[1]
    assert lost["travel"]["pack"]["why_not"] == "The tamed animals have been lost."
    nobody = run(beasts=[CAMEL], settings={"population.peoples": []})[1]
    assert "Nobody herds" in nobody["travel"]["pack"]["why_not"]
    assert "No tamed animal" in run(put={"animals": {}})[1]["travel"]["pack"]["why_not"]


def test_desert_needs_water_or_a_beast_that_goes_long_without():
    walk = run(DESERT)[1]
    camel = run(DESERT, beasts=[CAMEL], settings={"population.peoples": []})[1]
    assert not links(walk, "desert")
    # without the population module a tamed kind is taken to be kept wherever it fits
    w = wb.World()
    w.set_setting("travel.on", True)
    eng = Engine(w, [Ground(DESERT), P.Transport(), *ways.modules(w, beasts=[dict(CAMEL, dry_days=20)])], end=0)
    env = eng.at(0)
    assert links(env, "desert") and (env["travel"]["desert"]["carrier"] == 1).all()
    assert not links(camel, "desert")
    basins = grid(0)
    basins[:, ::2] = 400
    near = {**DESERT, "rain": grid(210), "elevation": basins}       # only wells in the low ground bring water near enough
    dried = run(near, settings={"travel.dry": [cell(j, i) for j in range(H) for i in range(W)]})[1]
    assert not links(dried, "desert") and links(run(near)[1], "desert")
    wet = run({**DESERT, "rain": grid(230)})[1]
    assert links(wet, "desert")


def test_snow_needs_snow():
    cold = run(ARCTIC)[1]
    assert links(cold, "snow") and not links(run()[1], "snow")
    dogs = run(ARCTIC, beasts=[DOG], settings={"population.peoples": []})[1]
    assert dogs["travel"]["snow"]["load"].max() == cold["travel"]["snow"]["load"].max()      # nobody keeps dogs yet


def test_passes_close_in_winter():
    e = grid(300)
    ridge = e.copy()
    ridge[:, 3] = 3000
    put = {"coldest": grid(-2), "warmest": grid(20)}
    high = run({**put, "elevation": ridge})[1]
    got = high["travel"]["passes"]
    north = got["season"][got["src"] // W < H // 2]
    assert len(north) and (north >> 6 & 1).all() and not (north & 1).any()      # open in July, shut in January
    assert not links(run({**put, "elevation": e})[1], "passes")


def test_closures_give_the_reason():
    eng, env = run(settings={"travel.closed": [cell(3, 3)]})
    assert cell(3, 3) not in env["travel"]["river"]["src"]
    assert cell(3, 3) in env["travel"]["river"]["closed"]["closed by you"]
    assert "Closed: closed by you." in ways.why_not(eng, 100, "river", cell(3, 3))
    assert ways.why(eng, 100, "river", cell(3, 3))[0]["from"] == {"planet": "river_flow"}


def test_drift_goes_to_far_land_only_and_mostly_kills():
    env = run()[1]
    e = env["travel"]["drift"]
    assert len(e["src"]) and (e["risk"] > 0).all()
    assert all(a % W < 8 <= b % W or b % W < 8 <= a % W for a, b in zip(e["src"], e["dst"]))
    assert np.median(e["risk"]) > .5


def test_strange_worlds_from_their_own_numbers():
    earth = run()[1]
    for way in ("glide", "float", "dry_sea", "crust", "twilight", "under_ice"):
        assert not links(earth, way) and earth["travel"][way]["why_not"], way
    assert links(run(planet={"pressure": 10.})[1], "float")
    hills = grid(300)
    hills[:, ::2] = 900
    assert links(run({"elevation": hills}, planet={"flight_ease": 4.})[1], "glide")
    floor = {"walkable": np.ones((H, W), bool), "pace": grid(1)}
    assert links(run(floor, planet={"liquid": "none"})[1], "dry_sea")
    assert links(run(planet={"tidally_locked": True})[1], "twilight")
    assert links(run({"sea_ice": grid(1.) * ~land_and_river()[0]}, planet={"habitats": [{"shelter": "under_ice"}]})[1],
                 "under_ice")


def test_tide_needs_a_tide_and_a_known_depth():
    eng, env = run()
    assert "how deep it is" in " ".join(ways.why_not(eng, 100, "tide", cell(3, 6)))
    # two one-pixel islands with shallow water between: bared only when the low tide is lower than the floor
    land = np.zeros((1, 4), bool)
    land[0, [0, 3]] = True

    def bared(depth, p={}):
        c = SimpleNamespace(p=p, present=True, seafloor=np.full((1, 4), depth), scene=(SimpleNamespace(land_hi=land),),
                            scene_hops=[(0, 3)], land=land.ravel(), h=1, w=4, n=4, wrap=False, load=25.,
                            distance=lambda a, b: np.abs(a - b) * 10.)
        return ways.tide(c)

    low = bared(.2)                                         # Earth's spring tide, .79 m
    assert len(low.src) == 1 and 2 < low.extra["hours"][0] < 6
    assert not len(bared(2.).src)
    none = {"sky_system": {"tide": None}}
    assert not len(bared(.2, none).src)                     # no moon and a locked sun: no tide


def test_following_herds_and_the_seasons():
    put = {"coldest": grid(5) - np.linspace(45, 0, H)[:, None], "warmest": grid(20), "rain": grid(400),
           "resources": {"forest": grid(0)}}       # test_peoples' planet is wooded; herds graze open ground
    env = run(put)[1]
    for way in ("herds", "seasons"):
        assert links(env, way) and (env["travel"][way]["season"] != 4095).all(), way
    assert not links(run({**put, "coldest": grid(8)})[1], "seasons")
    assert not links(run({**put, "resources": {"forest": grid(1)}})[1], "herds")


def test_accidents_carry_a_few_to_empty_land():
    eng, env = run(settings={"transport.crossing_km": 0}, end=5000)
    assert env["drifted"] and any(e["what"].startswith("A few people were carried") and e["because"] for e in eng.events)


# -- how wide a sea crossing is --------------------------------------------------------------------------------------
def test_water_inside_a_cell_passed_through_is_counted():
    land = np.zeros((60, 120), bool)                    # full-size map: 10 km pixels, 10 to a cell
    land[:, :42] = land[:, 48:] = True                  # two coasts with 60 km of water inside the fifth column of cells
    walkable = np.ones((6, 12), bool)
    walkable[:, 4] = False
    at = SimpleNamespace(land_hi=land, planet=None, row_lat=lambda rows: 0 * rows)
    g = SimpleNamespace(h=6, w=12, wrap=False, km_x=np.full(6, 100.), km_y=np.full(6, 100.),
                        t=SimpleNamespace(wet=True), walkable=walkable)
    hops = P.island_hops(at, {"T": np.full((12, 60, 120), 20.)}, g)
    over = [x for x in hops if x[0] % 12 < 4 < x[1] % 12]
    assert min(x[2] for x in over) == 0                 # the old measure, kept for saves without the ways of travel
    assert abs(min(x[5] for x in over) - 60) <= 2
    old, true = (P._hops({"hops": over}, on) for on in (False, True))
    assert min(x[2] for x in old) == 0 and abs(min(x[2] for x in true) - 60) <= 2


def test_africa_to_madagascar_is_as_wide_as_the_water_between_them():
    app, faults = gm.App(), gm.earth_faults()
    app.load({"sample": "earth"})
    app.make_world(dict(top=90, bottom=-90, projection="equirectangular", warming=0, tilt=23.4, wrap=True))
    w, sim, elev, flows = app.scenes[app.tectonics({"faults": faults, "islands": False})["scene"]]
    made = {}
    Environment((w, sim, elev, flows, gm.Tectonics(w), faults)).start(made, None)
    g = made["grid"]
    H, W_ = w.land_hi.shape
    shelf = iceage.Shelf(iceage.seafloor(w, faults), w.row_lat((np.arange(H) + .5) / H), (g["h"], g["w"]), g["wrap"], 1., 360.)
    lat, lon = np.repeat(g["lat"], g["w"]), np.tile((np.arange(g["w"]) + .5) / g["w"] * 360 - 180, g["h"])
    africa, island = (-35, 5, 28, 41), (-27, -11, 43.2, 51)
    within = lambda c, box: box[0] <= lat[c] <= box[1] and box[2] <= lon[c] <= box[3]

    def shores(land, box):
        y, x = np.nonzero(land)
        la, lo = 90 - (y + .5) / H * 180, (x + .5) / W_ * 360 - 180
        use = (la >= box[0]) & (la <= box[1]) & (lo >= box[2]) & (lo <= box[3])
        la, lo = np.radians(la[use]), np.radians(lo[use])
        return np.stack([np.cos(la) * np.cos(lo), np.cos(la) * np.sin(lo), np.sin(la)], 1)

    for sea in (0, -120):                               # today, and the ice age's low sea
        land = shelf.heights > sea if sea else w.land_hi
        water = 6371 * math.acos(min((shores(land, africa) @ shores(land, island).T).max(), 1)) - 180 / H * 111.2
        hops = shelf.hops(sea, w, sim, g, made["walkable"] | (shelf.dry(sea) >= .4))
        link = min(x[5] for x in hops if within(x[0], africa) and within(x[1], island))
        assert abs(link - water) < 40, (sea, link, water)          # two pixels of the map
    assert 330 < link < 430                             # the real channel is about 400 km at its narrowest


# -- real cases ------------------------------------------------------------------------------------------------------
def test_sample_earth():
    app, faults = gm.App(), gm.earth_faults()
    app.load({"sample": "earth"})
    app.make_world(dict(top=90, bottom=-90, projection="equirectangular", warming=0, tilt=23.4, wrap=True))
    w, sim, elev, flows = app.scenes[app.tectonics({"faults": faults, "islands": False})["scene"]]
    scene = (w, sim, elev, flows, gm.Tectonics(w), faults)
    made = {}
    Environment(scene).start(made, None)

    class Made(Environment):            # read the planet once, for both runs
        def start(self, state, rng):
            for name in self.writes:
                state[name] = made[name]

    def go(on):
        saved = wb.World()
        saved.set_setting("population.peoples", [P.start(P.HUMAN, spread=True)])
        saved.set_setting("travel.on", True)     # both measure the seas the same way
        began = time.time()
        eng = Engine(saved, [Made(scene), P.Transport(), P.Population(),
                             *(ways.modules(saved, scene, [CAMEL, LLAMA, REINDEER, DOG]) if on else []), P.Settlements()], seed=1)
        eng.run()
        return eng, time.time() - began

    plain, without = go(False)
    eng, took = go(True)
    env = eng.at(5000)
    g, t = env["grid"], env["travel"]
    print(f"\n5000 years: {without:.1f} s without, {took:.1f} s with;",
          {k: len(v["src"]) for k, v in t.items()}, f"{len(env['drifted'])} drifts arrived")
    assert np.array_equal(env["people"], plain.at(5000)["people"])

    def at(way, lat0, lat1, lon0, lon1):
        e = t[way]
        lat, lon = np.array(g["lat"])[e["src"] // g["w"]], np.array(g["lon"])[e["src"] % g["w"]]
        return (lat >= lat0) & (lat <= lat1) & (lon >= lon0) & (lon <= lon1)

    def carriers(way, *box):
        return {(["on foot"] + [b["name"] for b in (CAMEL, LLAMA, REINDEER, DOG)])[int(k)]
                for k in t[way]["carrier"][at(way, *box)]}

    sahara = (18, 30, -5, 30)
    assert "dromedary" in carriers("desert", *sahara)
    assert "llama" in carriers("pack", -30, -8, -80, -62)
    assert {"reindeer", "sled dog team"} & carriers("snow", 62, 80, 20, 180)
    for box in ((43, 50, 3, 18), (26, 40, 68, 100)):             # Alps, Himalaya and Tibet
        season = t["passes"]["season"][at("passes", *box)]
        assert len(season), box
        assert (season >> 6 & 1).sum() > (season & 1).sum(), box            # more open in July than in January

    assert took - without < 2                   # .5 s asked; the room is for tests run side by side
    print(f"extra {took - without:.2f} s")


def test_looking_back_shows_that_year_and_disasters_close_ways():
    eng = run(beasts=[CAMEL], put={"temperature": grid(20)}, end=5000)[0]
    for year in (150, 155, 4050, 1050, 1060):
        fresh = run(beasts=[CAMEL], put={"temperature": grid(20)}, end=year)[1]
        for way in ("pack", "desert", "snow"):
            assert np.array_equal(eng.at(year)["travel"][way]["src"], fresh["travel"][way]["src"]), (year, way)

    class Struck(Module):               # as hazards.py writes it: (crops lost, people harmed) this year
        name, writes = "hazards", ("harm",)

        def start(self, state, rng):
            state["harm"] = np.zeros((2, H, W))
            state["harm"][1, 3, 3] = .1

    w = world()
    w.set_setting("travel.on", True)
    eng = Engine(w, [Ground(), P.Transport(), Struck(), *ways.modules(w)], end=0)
    assert "Closed: a disaster has cut the way." in ways.why_not(eng, 0, "river", cell(3, 3))


def test_a_world_with_no_liquid_has_no_water_anywhere_on_land():
    land = np.array([[True, True, False]])
    c = SimpleNamespace(land=land, rain=np.full(land.shape, 500.), e=np.zeros(land.shape), flow=np.zeros(land.shape),
                        present=False, around=lambda a, fill: np.stack([a] * 8))
    gap = ways.water_places(c, np.zeros(land.shape, bool), np.zeros(land.shape, bool))[0]
    assert np.array_equal(gap, [[ways.DRY_KM, ways.DRY_KM, 0]])


# -- on the histories as the Worldbuilding screen runs them, ice ages on ---------------------------------------------
def app_history(seed, end=None, start="glacial maximum", tilt=23.4, warming=0):
    """(app, the /api/wb request, world, engine) of the sample Earth's land under this tilt and warming."""
    app = gm.App()
    call = lambda path, q: json.loads(json.dumps(gm.answer(app, "/api/" + path, json.dumps(q))[1]))
    land = call("map", {"sample": "earth"})
    call("world", {"land": land["land"], "terrain": None, "full": False, "top": 90, "bottom": -90, "warming": warming,
                   "tilt": tilt, "projection": "equirectangular", "wrap": True})
    scene = call("solve", {"paint": gm.b64(bytes([255]) * (land["w"] * land["h"])), "smooth": False, "lenient": False})["scene"]
    ctx = {"scene": scene, "faults": call("suggest", {"seed": 0, "earth": True})["faults"]}
    new = ok(app, {"op": "new"})["world"]
    new["settings"]["ice.start"] = start
    kinds = ok(app, {"op": "kinds", "world": new, **ctx})
    chosen = ok(app, {"op": "choose", "world": new, "peoples": [{"kind": kinds["kinds"][0]["kind"]}], "seed": seed,
                      "end": end})["world"]
    q = {"op": "run", "world": chosen, **ctx}
    return app, q, kinds, app.history_of(wb.World(chosen), q)


@pytest.mark.parametrize("seed, tilt, warming", [(1, 23.4, 0), (2, 23.4, 0), (3, 23.4, 0), (1, 55, -4)])
def test_every_step_into_new_land_can_be_walked_or_sailed(seed, tilt, warming):
    eng = app_history(seed, 3500, tilt=tilt, warming=warming)[3]
    g = eng.fixed["grid"]
    w, n = g["w"], g["w"] * g["h"]
    lat, lon = np.repeat(g["lat"], w), np.tile((np.arange(w) + .5) / w * 360 - 180, g["h"])
    america = (lon > -170) & (lon < -30) & ~((lat > 58) & (lon > -75))          # without Greenland and Iceland
    shelf = next(m for m in eng.modules if m.name == "ice").shelf
    before, entered = eng.at(0), None
    for year in range(100, 3501, 100):
        env = eng.at(year)
        came, was = (np.asarray(e["came_from"])[0].ravel() for e in (env, before))
        new = np.flatnonzero((was == -2) & (came >= 0))
        open_ = set()
        for e in (before, env):
            links, sea = e["links"], e["links"]["sea"]
            use = P.open_sea(links, e["reach"][0])
            ways_ = [P._walking(links, n), {k: np.asarray(sea[k])[use] for k in ("src", "dst")},
                     *e.get("travel", {}).values()]
            for way in ways_:
                open_.update((np.asarray(way["src"]) * n + way["dst"]).tolist())
        open_.update(a * n + b for a, b in (map(int, k.split(">")) for k in env.get("drifted", {})))
        water, shored = np.zeros(n), np.zeros(n, bool)          # the ground moves every 100 years, people every 10
        for e in (before, env):
            sheet = np.asarray(e["ice_sheet"]).ravel() & e["links"]["shore"].ravel()
            water = np.maximum(water, (1 - shelf.dry(e["ice"]["now"]["sea_level"]).ravel()) * iceage.open_share(e).ravel())
            shored |= sheet
        for c in new.tolist():
            a = int(came[c])
            # pushed off ground that the ice or the sea took: up to three cells on foot
            pushed = not env["links"]["ground"].ravel()[a] and max(
                abs(a // w - c // w), min(abs(a % w - c % w), w - abs(a % w - c % w))) <= 3
            assert a * n + c in open_ or pushed, (year, a, c)
            if shored[c]:
                assert water[c] > 0, ("nothing to eat there", year, c)
        if entered is None and (new := new[america[new]]).size:
            c = int(new[0])
            while america[c] and came[c] >= 0:
                c = int(came[c])
            entered = year, float(lon[c])
        before = env
    if (tilt, warming) == (23.4, 0):
        assert entered and (entered[1] > 100 or entered[1] < -150), entered           # over Bering, from Siberia


def test_a_history_runs_to_the_ice_cycles_today_unless_the_user_says():
    for period, start, years in ((100_000, "glacial maximum", 21_000), (100_000, "today", 5000),
                                 (200_000, "glacial maximum", 42_000), (100_000, 8000, 8000),
                                 (100_000, "cooling", 70_000)):
        look = {"regime": "swinging", "period_years": period}
        assert iceage.history_years(look, start) == years, (period, start)
    assert iceage.history_years({"regime": "none", "period_years": 100_000}, "glacial maximum") == 5000
    app, q, kinds, eng = app_history(1)
    assert "history.end" not in q["world"]["settings"] and 20_000 <= eng.end <= 22_000
    assert kinds["years"]["glacial maximum"] == eng.end and kinds["years"]["today"] == 5000
    for change, end in (({"ice.start": "today"}, 5000), ({"history.end": 5000}, 5000), ({"ice.on": False}, 5000)):
        world = dict(q["world"], settings=dict(q["world"]["settings"], **change))       # as an old save keeps its own
        assert app.history_of(wb.World(world), dict(q, world=world)).end == end, change
