"""migration.py on made-up places, changing one cause at a time, with the real peoples.py, and on Sample Earth."""
import os
import sys
import time

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import geomaker as gm
import migration as M
import peoples as P
import worldbuilding as wb
from engine import Engine, Environment, Module

S = 20                                          # a square of cells 400 km wide, 3.6 degrees apart


def at(row, col):
    return row * S + col


class Land(Module):
    """Open flat land, wheat everywhere, warmth by latitude; `change` alters one state."""
    name = "environment"
    writes = Environment.writes

    def __init__(self, **change):
        self.change = change

    def start(self, state, rng):
        land = self.change.get("land", np.ones((S, S), bool))
        zero = np.zeros((S, S))
        lat = 60. - 3.6 * np.arange(S)
        temp = self.change.get("temperature", np.repeat((30 - .4 * lat)[:, None], S, 1))
        state["grid"] = {"w": S, "h": S, "wrap": False, "lat": lat.tolist(), "lon": (np.arange(S) * 3.6).tolist(),
                         "km_x": [400.] * S, "km_y": [400.] * S}
        state["planet"] = dict(self.change.get("planet", {}))
        for key in ("fertile", "gathered", "herded", "gathered_share", "herded_share", "sea_ice", "river_flow"):
            state[key] = zero
        state["land"], state["walkable"], state["pace"] = land, land.copy(), np.where(land, 1., np.inf)
        state["elevation"] = self.change.get("elevation", zero)
        state["temperature"], state["coldest"], state["warmest"] = temp, temp - 8, temp + 8
        state["rain"], state["water"] = np.where(land, 800., 0.), land * .6
        state["food"] = land * .5
        state["food_why"] = {"wheat": self.change.get("wheat", land * .5), "pasture": land * .1, "fish": zero}
        state["food_held"], state["food_note"] = {}, {"reason": None, "feeds": None, "changes": []}
        state["animals"] = self.change.get("animals", {"meat": np.ones((S, S))})
        state["resources"], state["materials"], state["ways"] = {"fish": zero}, {}, {}


class Folk(Module):
    """People put where the test says, who stay as they are."""
    name = "population"
    needs = ("environment",)
    writes = ("people", "farming", "worked", "crop", "shock", "shock_year", "groups", "band")

    def __init__(self, places, farm=2, shock=0, bodies=None):
        """places: [(cells, heads a cell)] one for each group; bodies: its kind number."""
        self.places, self.farm, self.shock = places, farm, shock
        self.kind_of = bodies or [0] * len(places)

    def start(self, state, rng):
        k = max(self.kind_of) + 1
        people, band = np.zeros((k, S * S)), np.zeros((k, S * S), int)
        groups = {}
        for n, ((cells, heads), i) in enumerate(zip(self.places, self.kind_of), 1):
            people[i, cells], band[i, cells] = heads, n
            body = {key: P.HUMAN[key] for key in ("size", "movement", "diet", "warm", "shelter")}
            groups[f"people_{n}"] = {"kind": i, "n": n, "body": body, "from": None}
        shape = (k, S, S)
        farm = np.broadcast_to(np.asarray(self.farm), (len(self.places),))
        mode = np.zeros((k, S * S), int)
        for n, (cells, _) in enumerate(self.places):
            mode[self.kind_of[n], cells] = farm[n]
        state["people"], state["band"], state["farming"] = people.reshape(shape), band.reshape(shape), mode.reshape(shape)
        state["worked"], state["crop"] = np.full(shape, .1), np.ones(shape)
        state["shock"], state["shock_year"] = np.full(shape, self.shock), np.full(shape, 50)
        state["groups"] = groups


def run(folk, end=100, land=None, settings=(), seed=1, kinds=1):
    w = wb.World()
    w.set_setting("migration.on", True)
    w.set_setting("population.peoples", [P.start(P.HUMAN, spread=True)] * kinds)
    for k, v in settings:
        w.set_setting(k, v)
    eng = Engine(w, [land or Land(), P.Transport(), folk, *M.modules(w)], seed=seed, end=end)
    eng.run()
    return eng, eng.at(end)


HOME = at(8, 8)


def one(heads=10_000., **more):
    return Folk([([HOME], heads)], **more)


def shares(env):
    """The largest move's causes."""
    return max(env["moves"].values(), key=lambda m: m["people"])["shares"]


def test_off_unless_switched_on():
    assert M.modules(wb.World()) == []


def test_each_push_shows_its_share_and_only_when_there():
    calm = run(one())[1]
    assert set(shares(calm)) <= {"curiosity", "empty good land", "kin already there"}
    assert abs(sum(shares(calm).values()) - 1) < 1e-9
    for code, name in ((1, "drought"), (2, "cold"), (3, "sickness"), (4, "eruption or other hazard")):
        env = run(one(shock=code))[1]
        assert name in shares(env), name
        m = max(env["moves"].values(), key=lambda m: m["people"])
        # what passes sends more of them home again, and more go than in calm years
        assert m["returned"] / (m["returned"] + m["people"]) > .3
        assert sum(x["people"] + x["returned"] for x in env["moves"].values()) > \
            sum(x["people"] + x["returned"] for x in calm["moves"].values())
        assert m["stayed"] > 0 and m["because"] and "No drought." in m["why_not"] or name == "drought"
    full = shares(run(one(1e6))[1])
    assert "crowding" in full and "hunger" not in full      # a full land is one push, not two


def test_the_other_pushes_and_pulls():
    class Soil(Module):
        name = "resources"
        writes = ("soil", "harm")

        def start(self, state, rng):
            state["soil"], state["harm"] = np.full((S, S), .5), np.zeros((2, S, S))

    w = wb.World()
    w.set_setting("migration.on", True)
    eng = Engine(w, [Land(), P.Transport(), one(), Soil(), *M.modules(w)], end=50)
    assert "worn soil" in shares(eng.at(50)) and "hunger" not in shares(eng.at(50))

    class Lost(Soil):
        def start(self, state, rng):
            super().start(state, rng)
            state["harm"] = np.stack([np.full((S, S), .5), np.zeros((S, S))])

    eng = Engine(w, [Land(), P.Transport(), one(), Lost(), *M.modules(w)], end=50)
    assert "hunger" in shares(eng.at(50))                   # a lost harvest
    fish = np.zeros((S, S))
    fish[8, 9] = .8

    class Sea(Land):
        def start(self, state, rng):
            super().start(state, rng)
            state["food_why"]["fish"] = fish
            state["materials"] = {"copper": {"name": "Copper", "potential": fish, "access": fish, "deposits": []}}

    env = run(one(), land=Sea())[1]
    east = next(m for m in env["moves"].values() if m["to"] == at(8, 9))
    assert east["shares"]["rich fishing"] > 0 and east["shares"]["materials"] > 0
    assert east["people"] == max(m["people"] for m in env["moves"].values())


def speed(rows, cols, end, seed=1):
    """km a year wheat gets from HOME to a far cell, with people everywhere."""
    everyone = Folk([(list(range(S * S)), 100.)])
    eng, _ = run(everyone, end=end, seed=seed, land=Land(wheat=np.full((S, S), .5)))
    wheat = lambda y, c: eng.at(y)["carried"][0].flat[c]
    year = lambda c: next(y for y in range(0, end + 1, 50) if wheat(y, c))
    first = next(e for e in eng.events if "worked out wheat" in e["what"])
    r, c = divmod(int(first["places"][0]), S)
    goal = at(r + rows if r + rows < S else r - rows, c + cols if c + cols < S else c - cols)
    return 400 * (abs(rows) + abs(cols)) / (year(goal) - first["year"])


def test_crops_go_east_at_the_pace_of_europe_and_slower_north():
    east, north = speed(0, 9, 6000), speed(9, 0, 12000)
    print(f"\ncrops east {east:.2f} km a year, north {north:.2f} km a year")
    assert .7 < east < 1.3          # farming crossed Europe at about 1 km a year
    assert .2 < north < .7 * east   # maize took far longer northwards


def test_a_crop_only_takes_where_the_climate_fits():
    wheat = np.zeros((S, S))
    wheat[:, :10] = .5
    env = run(Folk([(list(range(S * S)), 100.)]), end=16000, land=Land(wheat=wheat))[1]
    held = env["carried"][0]
    assert held[:, :10].mean() > .9 and not held[:, 10:].any()
    assert env["carried"][list(env["items"]).index("herd")][:, 10:].any()     # herds have pasture there
    env = run(Folk([([HOME], 1e5)]), end=4000, land=Land(wheat=wheat))[1]
    assert env["carried"][0].flat[HOME]
    assert any("wheat" in m["left_behind"] for m in env["moves"].values() if m["to"] % S >= 10) or \
        all(m["to"] % S < 10 for m in env["moves"].values())


def test_small_cut_off_groups_lose_know_how_and_large_ones_keep_it():
    held = lambda heads: run(one(heads), end=8000, land=Land(temperature=np.full((S, S), -5.)))[0]
    small, large = held(100.), held(1e5)
    assert any("cut-off people lost" in e["what"] for e in small.events)
    assert not any("cut-off people lost" in e["what"] for e in large.events)


def meeting(farm=(2, 0), heads=(3e5, 2e4), apart=False, **more):
    """A crowded farming people next to thin gatherers."""
    west = [at(r, c) for r in range(6, 10) for c in range(4, 8)]
    east = [at(r, c + (6 if apart else 0)) for r in range(6, 10) for c in range(8, 12)]
    return Folk([(west, heads[0] / 16), (east, heads[1] / 16)], farm=farm, **more)


def test_meeting_brings_sickness_both_ways_and_hardest_to_those_without():
    eng, env = run(meeting(), end=50)
    assert env["meetings"] and env["shift"]["year"] == 50
    # both start with nothing bred, so nothing is lost; give each its own past and let them meet
    def contact(a, b, across=False):
        folk = meeting(bodies=[0, 1] if across else None, apart=True)
        eng, _ = run(folk, end=2000, kinds=2 if across else 1)
        lines = eng.at(2000)["lines"]
        lines = {g: dict(lines[g]) for g in lines}
        for g, strength in (("people_1", a), ("people_2", b)):
            lines[g]["sick"] = {g: strength}
        module = eng.modules[-1]
        band = np.zeros((2 if across else 1, S * S), int)
        band[0, at(7, 7)], band[-1, at(7, 8)] = 1, 2
        N = (band > 0) * 1000.

        class Now:
            year = 2050
            state = {"meetings": {}, "farming": np.zeros((len(N), S, S), int), "groups": eng.at(2000)["groups"]}
            __getitem__ = lambda self, k: self.state[k]
            __setitem__ = lambda self, k, v: self.state.__setitem__(k, v)
            event = lambda self, *a, **k: None

        groups = {v["n"]: (gid, v) for gid, v in Now.state["groups"].items()}
        loss, _ = module._meet(Now(), 50, N, band, [np.zeros(S * S)] * len(N), np.zeros((len(module.items), S * S)),
                               groups, lines)
        got = {n: share for _, n, share in loss}
        return got.get(1, 0.), got.get(2, 0.)

    crowded, thin = contact(.9, .1)
    assert thin > .4 and crowded < .1           # the Americas: 50 to 95 % lost after contact, war and hunger included
    one_, two = contact(.6, .6)
    assert one_ == two > .3                     # different sicknesses: both ways
    assert contact(.9, .1, across=True)[1] < .5 * thin


def test_numbers_and_ways_of_life_decide_how_they_meet_not_who_they_are():
    how = lambda env: {m["how"] for m in env["meetings"].values()}
    assert how(run(meeting(farm=(0, 0), heads=(100., 100.)))[1]) == {"mixing"}
    assert how(run(meeting(farm=(2, 0), heads=(100., 100.)))[1]) == {"trading"}
    env = run(meeting(farm=(2, 2), heads=(3e8, 2e6)))[1]
    assert how(env) == {"pushing out"}
    swapped = run(meeting(farm=(2, 2), heads=(2e6, 3e8)))[1]
    assert how(swapped) == {"pushing out"}
    across = run(meeting(farm=(0, 0), heads=(100., 100.), bodies=[0, 1]), kinds=2)[1]
    assert "mixing" not in how(across)
    assert all(m["because"] and m["why_not"] for m in across["meetings"].values())


def body(env, trait, cell=HOME):
    return float(env["bodies"][M.TRAITS.index(trait), 0].flat[cell])


def test_bodies_change_slowly_to_the_place():
    """Each change alone, then the place is compared with the same one without it."""
    high = np.zeros((S, S))
    high[8, 8] = 4500                       # as high as Tibet and the Andes
    near, long = (run(one(), end=end, land=Land(elevation=high))[1] for end in (500, 10000))
    # they begin suited to where they are, so raise the land under them by moving them up
    low = run(Folk([([at(8, 7), HOME], 1000.)]), end=10000, land=Land(elevation=high))[1]
    assert body(low, "thin air") > body(low, "thin air", at(8, 7))
    assert body(long, "thin air") >= body(near, "thin air") > 0

    def after(years, land, start=HOME, trait="thin air", folk=None):
        eng, _ = run(folk or one(), end=50, land=land)
        module = eng.modules[-1]
        state = {"bodies": np.zeros((len(M.TRAITS), 1, S, S)), "people": np.zeros((1, S, S))}
        state["bodies"][M.TRAITS.index("size")] = 1
        N = np.zeros((1, S * S))
        N[0, start] = 1000
        state["lived"] = (N > 0).reshape(1, S, S)
        for _ in range(years // M.STEP):
            module._bodies(state, M.STEP, N)
        return float(state["bodies"][M.TRAITS.index(trait), 0].flat[start])

    heights = Land(elevation=high)
    rise = [after(y, heights) for y in (500, 5000, 20000)]
    full = (.85 - np.exp(-4500 / 8400)) / .4
    assert rise[0] < .2 * full and .55 < rise[1] / full < .7 and rise[2] > .95 * full     # 200 generations: 63 % of the way
    assert after(5000, Land()) == 0
    assert after(20000, Land(temperature=np.full((S, S), -15.)), trait="cold") > .7
    assert after(20000, Land(temperature=np.full((S, S), 30.)), trait="heat") > .7
    assert after(20000, Land(planet={"gravity": 1.6}), trait="gravity") > .45
    sunny, dim = (after(20000, Land(planet={"flux": f}), trait="dark skin or cover") for f in (1., .5))
    assert sunny > dim
    isle = np.zeros((S, S), bool)
    isle[8, 8:10] = True                    # 320,000 km2 of island
    assert after(30000, Land(land=isle), trait="size") < .8
    assert after(30000, Land(), trait="size") == pytest.approx(1, abs=.01)


def test_a_small_founding_group_may_die_out_and_varies_less():
    died = [seed for seed in range(12)
            if any("died out" in e["what"] for e in run(one(20.), end=1000, seed=seed)[0].events)]
    assert 0 < len(died) <= 12
    assert not any("died out" in e["what"] for e in run(one(5000.), end=1000)[0].events)
    small, large = (run(one(n), end=2000, seed=3)[1] for n in (300., 1e5))
    assert small["lines"]["people_1"]["variety"] < .9 < large["lines"]["people_1"]["variety"]


def test_long_apart_become_different_peoples_that_the_user_names():
    eng, env = run(meeting(apart=True), end=5000)
    assert list(env["lines"]["people_2"]["distinct"]) == ["people_1"]
    assert env["labels"]["people_1"] == "Group 1"
    together = run(meeting(), end=5000)[1]
    assert not together["lines"]["people_2"]["distinct"]
    eng.edit(5000, "labels", "people_1", "Hill folk")
    assert eng.at(5000)["labels"] == {"people_1": "Hill folk", "people_2": "Group 2"}


def test_the_user_removes_adds_and_locks_moves():
    eng, env = run(one(), end=500)
    mid = max(env["moves"], key=lambda k: env["moves"][k]["people"])
    a, b = env["moves"][mid]["from"], env["moves"][mid]["to"]
    eng.edit(100, "moves", mid, None)
    env = eng.at(500)
    assert mid not in env["moves"] and not any(x[1:3] == [a, b] for x in env["shift"]["moves"])
    eng.edit(100, "moves", "mine", {"kind": 0, "from": HOME, "to": at(0, 0), "people": 50})
    env = eng.at(500)
    assert [0, HOME, at(0, 0), .005] in [list(x) for x in env["shift"]["moves"]] and M.why(eng, 500, "mine") == ["You added this move."]
    other = max((k for k in env["moves"] if k.startswith("move_")), key=lambda k: env["moves"][k]["people"])
    eng.lock("moves", other, year=300)
    assert eng.at(500)["moves"][other]["last"] == 300
    assert M.why(eng, 500, other)[0].endswith("stayed behind.")
    assert M.why_not(eng, 500, 0, at(19, 19)) and M.why_not(eng, 500, 0, a)


def test_apply_moves_and_takes():
    people, band = np.array([[100., 0.]]), np.array([[3, 0]])
    shift = {"year": 40, "moves": [[0, 0, 1, .1]], "loss": [[0, 3, .5]]}
    M.apply(shift, 30, 0, people, band)
    assert people.tolist() == [[100., 0.]]
    M.apply(shift, 40, 0, people, band)
    assert people.tolist() == [[45., 5.]] and band.tolist() == [[3, 3]]


class Listening(P.Population):
    """Population as it is once it reads "shift": the lines the handover asks for."""
    uses = P.Population.uses + ("shift",)

    def step(self, state, years, rng):
        people, band = np.array(state["people"]), np.array(state["band"])
        for i in range(len(people)):
            M.apply(state.get("shift"), state.year - years, i, people[i], band[i])
        state["people"], state["band"] = people, band
        super().step(state, years, rng)


def peoples_run(on, listen=False, end=3000, seed=2):
    from test_peoples import Planet, world
    w = world()
    w.set_setting("migration.on", on)
    eng = Engine(w, [Planet(), P.Transport(), Listening() if listen else P.Population(), *M.modules(w), P.Settlements()],
                 seed=seed, end=end)
    eng.run()
    return eng, eng.at(end)


def plain(env):
    return {k: env[k] for k in ("moves", "meetings", "lines", "labels")}


def test_same_seed_same_history_and_off_changes_nothing():
    on, again, off = peoples_run(True), peoples_run(True), peoples_run(False)
    assert plain(on[1]) == plain(again[1]) and np.array_equal(on[1]["carried"], again[1]["carried"])
    assert "moves" not in off[1]
    assert np.array_equal(on[1]["people"], off[1]["people"])
    assert dict(on[1]["settlements"]) == dict(off[1]["settlements"])
    theirs = lambda eng: [(e["id"], e["what"]) for e in eng.events if e["module"] != "migration"]
    assert theirs(on[0]) == theirs(off[0])
    saved = Engine(wb.World(on[0].world.dumps()), on[0].modules, seed=2, end=3000).at(3000)
    assert plain(saved) == plain(on[1])
    other = peoples_run(True, seed=5)
    assert not np.array_equal(other[1]["carried"], on[1]["carried"]) or plain(other[1]) != plain(on[1])


def test_replayed_years_match_the_run():
    eng, _ = peoples_run(True, listen=True)
    first = eng.now.state["moves"]
    fresh = peoples_run(True, listen=True, end=2950)[1]        # the same year, never replayed
    assert eng.at(2950)["moves"] == fresh["moves"] and first
    assert np.array_equal(eng.at(2950)["bodies"], fresh["bodies"])
    assert np.isfinite(eng.at(3000)["people"]).all() and (eng.at(3000)["people"] >= 0).all()


def test_sample_earth():
    app, faults = gm.App(), gm.earth_faults()
    app.load({"sample": "earth"})
    app.make_world(dict(top=90, bottom=-90, projection="equirectangular", warming=0, tilt=23.4, wrap=True))
    w, sim, elev, flows = app.scenes[app.tectonics({"faults": faults, "islands": False})["scene"]]
    scene = (w, sim, elev, flows, gm.Tectonics(w), faults)
    made = {}
    Environment(scene).start(made, None)

    class Made(Environment):            # read the planet once
        def start(self, state, rng):
            for name in self.writes:
                state[name] = made[name]

    saved = wb.World()
    saved.set_setting("population.peoples", [P.start(P.HUMAN)])
    saved.set_setting("migration.on", True)
    eng = Engine(saved, [Made(scene), P.Transport(), Listening(), *M.modules(saved), P.Settlements()], seed=1)
    module = next(m for m in eng.modules if m.name == "migration")
    spent = [0.]
    for name in ("start", "step"):
        def timed(*a, f=getattr(module, name)):
            began = time.perf_counter()
            f(*a)
            spent[0] += time.perf_counter() - began
        setattr(module, name, timed)
    eng._begin()                        # again, so that start is timed too
    spent_start = spent[0]
    eng.run()
    env = eng.at(5000)
    items = list(env["items"])
    held = {k: int(env["carried"][n].sum()) for n, k in enumerate(items)}
    grid = env["grid"]
    lat, lon = np.asarray(grid["lat"]), np.asarray(grid["lon"])
    people = env["people"][0]

    def over(trait, lats, lons):
        box = (np.abs(lat - lats[0])[:, None] <= lats[1]) & (np.abs(lon - lons[0])[None, :] <= lons[1]) & (people > 0)
        values = env["bodies"][M.TRAITS.index(trait), 0][box]
        return float(values.max()) if values.size else None

    print(f"\nmigration took {spent[0]:.2f} s of 5000 years (start {spent_start:.2f}); {len(env['moves'])} moves, "
          f"{len(env['meetings'])} meetings, {len(env['lines'])} groups; cells holding {held}; "
          f"thin air Tibet {over('thin air', (33, 6), (88, 12))}, Andes {over('thin air', (-18, 8), (-68, 8))}, "
          f"Congo {over('thin air', (0, 8), (22, 10))}")
    assert spent[0] < 1.5               # under .5 s alone; the room is for tests run side by side
    assert env["moves"] and held["boats"]
    assert all(np.isfinite(v).all() for v in (env["bodies"], env["bred"]))
