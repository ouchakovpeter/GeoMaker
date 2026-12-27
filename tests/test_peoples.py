"""peoples.py on a made-up planet, changing one cause at a time, and on Sample Earth."""
import copy
import os
import sys
import time

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import geomaker as gm
import peoples as P
import worldbuilding as wb
from engine import Engine, Environment, Module

W, H = 16, 8


def land_and_river():
    land = np.zeros((H, W), bool)
    land[1:7, 1:7] = True           # a mainland
    land[1:7, 8:11] = True          # and one more across a strait one cell wide
    flow = np.where(np.arange(W) == 3, 5000., 0.) * land
    return land, flow


class Planet(Module):
    """A made-up planet with every state Environment writes; `change` alters one thing."""
    name = "environment"
    writes = Environment.writes

    def __init__(self, **change):
        self.change = change

    def start(self, state, rng):
        land, flow = land_and_river()
        zero = np.zeros((H, W))
        flow = self.change.get("flow", flow)
        river = (flow > 0) * 1.
        temp = np.full((H, W), 18.) + self.change.get("colder", 0.)
        mild = np.clip(temp / 18, 0, 1)
        grass = land * mild
        state["grid"] = {"w": W, "h": H, "wrap": True, "lat": np.linspace(70, -70, H).tolist(),
                         "lon": (((np.arange(W) + .5) / W - .5) * 360).tolist(), "km_x": [400.] * H, "km_y": [400.] * H}
        state["planet"] = dict(self.change.get("planet", {}))
        state["land"] = land
        state["walkable"] = land.copy()
        state["pace"] = np.where(land, 1., np.inf)
        state["elevation"], state["temperature"], state["coldest"], state["warmest"] = zero, temp, temp - 10, temp + 10
        state["rain"] = np.where(land, 450., 0.)
        state["water"] = np.where(land, .4 + .6 * river, 0.)
        state["river_flow"] = flow
        state["food"] = np.where(land, (.2 + .6 * river) * mild * self.change.get("crops", 1), 0.)
        state["food_why"] = {"wheat": state["food"], "rain": state["food"], "pasture": .12 * grass, "fish": zero}
        state["food_held"] = {}
        state["food_note"] = {"reason": None, "feeds": self.change.get("feeds"), "changes": []}
        for key in ("fertile", "gathered", "herded", "gathered_share", "herded_share", "sea_ice"):
            state[key] = zero
        state["animals"] = self.change.get("animals", {"meat": np.ones((H, W))})
        state["resources"], state["materials"], state["ways"] = {"fish": zero, "forest": land * 1.}, {}, {}


def cell(row, col):
    return row * W + col


def world(picked=None, **settings):
    out = wb.World()
    settings.setdefault("population_invent_years", 2000)        # a tiny world has few cells to try in
    lat, lon = np.linspace(70, -70, H)[3], (((3 + .5) / W - .5) * 360)
    out.set_setting("population.peoples", picked or [P.start(P.HUMAN, lat=lat, lon=lon)])
    for k, v in settings.items():
        out.set_setting(k.replace("_", ".", 1), v)
    return out


def run(w=None, end=4000, **change):
    eng = Engine(w or world(), [Planet(**change), P.Transport(), P.Population(), P.Settlements()], seed=2, end=end)
    eng.run()
    return eng, eng.at(end)


@pytest.fixture(scope="module")
def base():
    return run()


def total(env):
    return env["people"].sum()


def test_people_grow_along_the_river_cross_and_settle(base):
    eng, env = base
    people = env["people"][0]
    assert total(env) > 1e5 and people[:, 3].mean() > 1.5 * people[:, 1].mean() and not people[~env["land"]].any()
    assert people[:, 8:11].sum() > 0                       # over the strait
    assert env["farming"][0].max() == 2
    towns = P.summary(env)["settlements"]
    assert towns and towns[0]["name"].startswith("Settlement ") and "fresh water" in " ".join(P.why_here(towns[0])).lower()
    assert [g["name"] for g in P.summary(env)["groups"]][0] == "People 1"
    assert any("founded" in e["what"] for e in eng.events)


def test_no_river_means_fewer(base):
    assert total(run(flow=np.zeros((H, W)))[1]) < .9 * total(base[1])


def test_colder_means_fewer(base):
    eng, env = run(colder=-35.)
    assert total(env) < .5 * total(base[1])
    assert "°C" in " ".join(P.why_not(eng, 4000, 0, cell(1, 1)))


def test_more_gravity_means_fewer(base):
    assert total(run(planet={"gravity": 2.})[1]) < total(base[1])


def test_no_crossing_keeps_them_off_the_other_land(base):
    eng, env = run(world(transport_crossing_km=0.))
    assert not env["people"][0][:, 8:11].any()
    assert "No way leads here" in " ".join(P.why_not(eng, 4000, 0, cell(3, 9)))


def test_animals_removed_means_no_herding():
    with_ = run(crops=0)[1]
    without = run(crops=0, animals={})[1]
    assert (with_["farming"] == 1).any() and not (without["farming"] == 1).any()
    assert total(without) < .8 * total(with_)


def test_other_chemistry_and_no_food_say_what_is_missing():
    eng, env = run(end=100, feeds="This food feeds only nitrogen life.")
    assert total(env) == 0 and "would change that" in env["groups"]["people_1"]["note"]
    assert P.why_not(eng, 100, 0, 0) == [env["groups"]["people_1"]["note"]]


def test_strange_homes_have_peoples_and_places():
    share = np.where(land_and_river()[0], 0., .2)

    class Sea(Planet):
        def start(self, state, rng):
            super().start(state, rng)
            state["gathered_share"] = share
            state["food_note"] = {"reason": None, "feeds": "Only its own.", "changes": []}

    kind = dict(P.HUMAN, name="Swimmer", movement="swim", native=True, temp=None, size=.5, warm=False)
    eng = Engine(world([P.start(kind)]), [Sea(), P.Transport(), P.Population(), P.Settlements()], end=2000)
    env = eng.at(2000)
    towns = P.summary(env)["settlements"]
    assert total(env) > 0 and not env["people"][0][env["land"]].any()
    assert towns and towns[0]["type"] == P.PLACE["water"]


def test_none_and_several_peoples():
    eng = Engine(wb.World(), [Planet(), P.Transport(), P.Population(), P.Settlements()], end=200)
    assert eng.at(200)["people"].shape == (0, H, W) and eng.at(200)["settlements"] == {}
    eng, env = run(world([P.start(P.HUMAN, spread=True), P.start(dict(P.HUMAN, size=.5), lat=10, lon=-100)]), end=500)
    assert (env["people"].sum((1, 2)) > 0).all()


def test_the_users_edits_win_and_same_seed_same_history(base):
    eng, env = run()
    assert np.array_equal(env["people"], base[1]["people"]) and eng.events == base[0].events
    town = P.summary(env)["settlements"][0]["id"]
    eng.edit(1000, "people", str(cell(1, 1)), 123.)
    eng.edit(4000, "names", town, "Mine")
    assert eng.at(4000)["people"][0, 1, 1] == 123
    assert {t["id"]: t["name"] for t in P.summary(eng.at(4000))["settlements"]}[town] == "Mine"
    low = str(eng.at(4000)["settlements"][town]["cell"])
    eng.edit(2000, "people", low, 2000.)
    t = eng.at(4000)["settlements"][town]
    assert P.why_shrank(t)[0].startswith("Year 2") and len(P.why_shrank(t)) > 1
    eng.edit(1000, "settlements", town, None)
    assert town not in eng.at(4000)["settlements"]
    eng.edit(2000, "settlements", "settlement_mine", {"cell": cell(2, 2), "kind": 0})
    assert "settlement_mine" in eng.at(4000)["settlements"]
    again = Engine(wb.World(eng.world.dumps()), [Planet(), P.Transport(), P.Population(), P.Settlements()])
    assert np.array_equal(again.at(4000)["people"], eng.at(4000)["people"])


def test_sample_earth():
    app, faults = gm.App(), gm.earth_faults()
    app.load({"sample": "earth"})
    app.make_world(dict(top=90, bottom=-90, projection="equirectangular", warming=0, tilt=23.4, wrap=True))
    w, sim, elev, flows = app.scenes[app.tectonics({"faults": faults, "islands": False})["scene"]]
    saved = wb.World()
    saved.set_setting("population.peoples", [P.start(P.HUMAN, spread=True)])
    began = time.time()
    eng = Engine(saved, [Environment((w, sim, elev, flows, gm.Tectonics(w), faults)), P.Transport(), P.Population(),
                         P.Settlements()], seed=1)
    eng.run()
    took = time.time() - began
    env = eng.at(5000)
    g = env["grid"]
    dense = env["people"][0] / (np.array(g["km_x"]) * np.array(g["km_y"], float))[:, None]
    at = lambda lat, lon: dense.flat[P._cell(env, lat, lon)]
    print(f"\n5000 years {took:.1f} s, {total(env) / 1e6:.0f} M people, {len(P.summary(env)['settlements'])} settlements")
    assert at(30, 114) > 20 * max(at(23, 12), at(72, -40))              # Yangtze against Sahara and Greenland
    assert at(48, 8) > 10 * at(-24, 134)        # Europe against inland Australia; its fields are still young by 5000
    assert took < 20 and len(saved.dumps()) < 5000


# -- believable settlements (#105) ----------------------------------------------------------------------------------
def test_places_are_not_in_rows_and_never_share_a_spot(base):
    towns = list(base[1]["settlements"].values())
    spots = [(t["lat"], t["lon"]) for t in towns]
    assert len(set(spots)) == len(spots) > 3
    assert len({lat for lat, _ in spots}) == len(spots) and len({lon for _, lon in spots}) == len(spots)
    assert all(t["site"] and P.why_here(t)[0].lower().startswith(t["site"][:12].lower()) for t in towns)


def test_every_reason_has_what_holds_feeds_and_limits(base):
    said = " ".join(P.why_here(P.summary(base[1])["settlements"][0]))
    for part in ("who mostly", "from its own land", "carried in from farther", "next to it"):
        assert part in said or part == "next to it" and "neighbouring cell" in said


def test_a_river_port_outgrows_the_others_and_dearer_travel_shrinks_places(base):
    sizes = [t["people"] for t in P.summary(base[1])["settlements"]]
    assert sizes[0] > 3 * sizes[-1]
    carried = lambda env: sum(t["people"] for t in env["settlements"].values())
    assert carried(run(flow=np.zeros((H, W)))[1]) < carried(base[1])      # no river: nothing floats food in


def test_island_chains_and_winter_ice_carry_people(base):
    class Chain(Planet):
        ice = 0

        def start(self, state, rng):
            super().start(state, rng)
            state["grid"]["hops"] = [[cell(3, 6), cell(3, 9), 150 if self.ice else 300, 900, self.ice]]

    def there(planet, **settings):      # the strait itself is 400 km of sea, more than any boat below
        eng = Engine(world(**settings), [planet, P.Transport(), P.Population(), P.Settlements()], seed=2, end=1500)
        return eng, eng.at(1500)["people"][0][:, 8:11].sum()

    assert there(Chain(), transport_crossing_km=350.)[1] > 0                # by boat along the islands
    eng, none = there(Chain(), transport_crossing_km=100.)
    assert none == 0 and "about 300 km of open sea" in " ".join(P.why_not(eng, 1500, 0, cell(3, 9)))
    frozen = Chain()
    frozen.ice = 1
    assert there(frozen, transport_crossing_km=100.)[1] > 0                 # on winter sea ice, with no boats
    assert there(frozen, transport_crossing_km=100., transport_ice_km=0.)[1] == 0


def test_a_short_growing_season_means_fewer_gatherers():
    env = run(end=100)[1]
    short = dict(env, coldest=env["coldest"] - 20, warmest=env["warmest"], temperature=env["temperature"])
    assert P.capacity(short, P.HUMAN)["gather"].sum() < .9 * P.capacity(env, P.HUMAN)["gather"].sum()


def test_sizes_on_sample_earth_spread_widely_and_sit_off_the_grid():
    app, faults = gm.App(), gm.earth_faults()
    app.load({"sample": "earth"})
    app.make_world(dict(top=90, bottom=-90, projection="equirectangular", warming=0, tilt=23.4, wrap=True))
    w, sim, elev, flows = app.scenes[app.tectonics({"faults": faults, "islands": False})["scene"]]
    saved = wb.World()
    saved.set_setting("population.peoples", [P.start(P.HUMAN, spread=True)])
    eng = Engine(saved, [Environment((w, sim, elev, flows, gm.Tectonics(w), faults)), P.Transport(), P.Population(),
                         P.Settlements()], seed=1, end=2000)
    env = eng.at(2000)
    towns = P.summary(env)["settlements"]
    sizes = np.array([t["people"] for t in towns])
    assert sizes[0] > 5 * np.median(sizes) and np.median(sizes) > 2 * np.percentile(sizes, 10)
    step = env["grid"]["lat"][0] - env["grid"]["lat"][1]
    rows = {}
    for t in towns:
        rows.setdefault(t["cell"] // env["grid"]["w"], []).append(t["lat"])
    spread = [np.ptp(v) for v in rows.values() if len(v) >= 4]           # no rows along the grid
    assert spread and np.median(spread) > .4 * step
    assert len({(t["lat"], t["lon"]) for t in towns}) == len(towns)
    land = w.land_hi                                                    # none in the open sea
    tall, wide = land.shape
    lat = w.row_lat((np.arange(tall) + .5) / tall)
    assert all(land[np.abs(lat - t["lat"]).argmin(), int((t["lon"] / w.lon_span + .5) * wide) % wide] for t in towns)


# -- believable numbers (#114) --------------------------------------------------------------------------------------
def farmed(env):
    return env["farming"][0] == 2


def test_new_fields_feed_fewer_than_old_ones(base):
    old = run(end=12000)[1]
    young, worked = base[1]["worked"][0][farmed(base[1])], old["worked"][0][farmed(old)]
    assert young.min() >= P.FIRST_FIELDS and young.mean() < .6 < worked.mean() <= 1
    cap = P.capacity(base[1], P.HUMAN)
    assert np.allclose(P.fields(cap, P.FIRST_FIELDS), P.FIRST_FIELDS * cap["plain"])
    assert np.allclose(P.fields(cap, 1.), cap["farm"])
    assert "their fields give this share" in " ".join(P.why_here(P.summary(base[1])["settlements"][0])).lower()


def test_wild_plants_feed_little_more_than_gathering_until_they_are_crops(base):
    tame = run(world(population_domestication_years=0))
    wild = run(world(population_domestication_years=10 ** 6))
    assert total(wild[1]) < total(base[1]) < total(tame[1]) * 1.001
    assert np.all(wild[1]["worked"] == P.FIRST_FIELDS) and wild[1]["crop"].max() < .01     # no working harder yet
    assert base[1]["crop"].max() == 1 and any("first crops" in e["what"] for e in base[0].events)
    assert not any("first crops" in e["what"] for e in wild[0].events)
    assert "half wild" in " ".join(P.why_not(wild[0], 4000, 0, int((wild[1]["farming"][0] == 2).ravel().argmax())))


def test_plants_in_the_cold_take_longer_to_become_crops():
    env = moment()
    warm, cold = P.capacity(env, P.HUMAN), P.capacity(dict(env, temperature=env["temperature"] - 13), P.HUMAN)
    assert warm["plants"].max() == 1 and cold["plants"].max() < .5
    assert P.capacity(dict(env, planet={"liquid": "water", "life": "carbon"}), P.HUMAN)["plants"].max() == 1


def test_fields_nobody_learns_to_work_harder_feed_fewer(base, monkeypatch):
    old = total(run(world(transport_crossing_km=500.))[1])      # fixed boats: only the farming differs
    monkeypatch.setattr(P, "WORKED", 0.)
    env = run(world(transport_crossing_km=500.))[1]
    assert np.all(env["worked"] == P.FIRST_FIELDS) and total(env) < .7 * old


def test_farmers_with_room_to_spare_do_not_work_harder(monkeypatch):
    monkeypatch.setattr(P, "CROWDED", 1e9)
    env = run()[1]
    assert farmed(env).any() and np.all(env["worked"] == P.FIRST_FIELDS)


def test_slower_bodies_work_their_land_up_more_slowly(base):
    slow = dict(P.HUMAN, size=3.4)          # eight times as heavy, so generations come more slowly
    lat, lon = np.linspace(70, -70, H)[3], (((3 + .5) / W - .5) * 360)
    env = run(world([P.start(slow, lat=lat, lon=lon)]))[1]
    assert P.FIRST_FIELDS < env["worked"][0].max() < base[1]["worked"][0].max()


def test_rice_ground_carries_more_only_once_worked(base):
    env = base[1]
    plain = P.capacity(env, P.HUMAN)
    rice = P.capacity(dict(env, food_why=dict(env["food_why"], rice=env["food"])), P.HUMAN)
    assert rice["farm"].sum() > 1.9 * plain["farm"].sum()
    assert np.allclose(P.fields(rice, P.FIRST_FIELDS), P.fields(plain, P.FIRST_FIELDS))


# -- roaming where food is thin (#117) ------------------------------------------------------------------------------
ROAMER = dict(P.HUMAN, name="Roamer", native=True, temp=None)


THIN = .4 / P.FORAGE                        # the shares below were chosen with .4 gatherers a km2


class Poor(Planet):
    """Its own life, `share` of Earth's sunlit ground: at 2e-5 a cell feeds 1.3 of a band that needs 5."""
    def __init__(self, share):
        super().__init__(feeds="Only its own.")
        self.share = share

    def start(self, state, rng):
        super().start(state, rng)
        state["gathered_share"] = np.where(state["land"], self.share * THIN, 0.)


def poor(share, end=2000):
    lat, lon = np.linspace(70, -70, H)[3], (((3 + .5) / W - .5) * 360)
    eng = Engine(world([P.start(ROAMER, lat=lat, lon=lon)]),
                 [Poor(share), P.Transport(), P.Population(), P.Settlements()], seed=2, end=end)
    eng.run()
    return eng, eng.at(end)


def test_a_poor_world_supports_roamers_when_their_range_is_enough():
    eng, env = poor(2e-5)
    cap = P.capacity(env, ROAMER)
    assert cap["gather"].max() < P.BAND < P.fewest(cap)                    # no cell could hold a band by itself
    assert total(env) > P.fewest(cap) and not env["settlements"]
    assert total(env) <= cap["gather"].sum()                                # no food counted twice
    said = " ".join(P.why_not(eng, 2000, 0, cell(3, 3)))
    assert "they roam" in said and "km" in said
    assert "They roam" in P.summary(env)["groups"][0]["note"]
    start = P.suggest(env, ROAMER)
    assert start["fed"] >= P.fewest(cap) and start["roam_km"] > 0 and "they roam" in start["because"]
    assert np.array_equal(poor(2e-5)[1]["people"], env["people"])


def test_too_small_a_range_is_refused_with_the_numbers():
    eng, env = poor(5e-6)
    assert total(env) == 0
    start = P.suggest(env, ROAMER)
    assert start["fed"] < P.fewest(P.capacity(env, ROAMER))
    assert "would change that" in start["because"] and "a band needs 5" in start["because"]
    assert "too few to last" in " ".join(P.why_not(eng, 2000, 0, cell(3, 3)))


def test_poorer_land_means_a_wider_range_and_gravity_a_shorter_reach():
    env = poor(2e-5, end=100)[1]
    links, c = env["links"], cell(3, 3)

    def over(share, gravity=1.):
        cap = P.capacity(dict(env, gathered_share=np.where(env["land"], share * THIN, 0.), planet={"gravity": gravity}), ROAMER)
        return P.home_range(P._ways({"gravity": gravity}, ROAMER, cap, links), cap, c)

    assert over(2e-5)[1] > over(6e-5)[1] > 0
    assert len(P._reach(P._ways({}, ROAMER, P.capacity(env, ROAMER), links), c)) == 5        # the cells beside it
    assert len(over(2e-5, gravity=3.)[0]) == 1                              # too heavy to walk to the next one


def test_huge_head_counts_are_said_in_plain_words():
    assert P._about(111_911_013) == "110 million" and P._about(2_500_000) == "2.5 million" and P._about(287) == "287"


# -- speed (#118): work counted, not seconds, so a busy PC cannot fail it ------------------------------------------
def counting(monkeypatch, owner, name):
    calls, real = [], getattr(owner, name)
    monkeypatch.setattr(owner, name, lambda *a: calls.append(a) or real(*a))
    return calls


def test_a_run_does_no_work_twice_or_for_nobody(monkeypatch):
    told = counting(monkeypatch, P, "_why")
    catchments = counting(monkeypatch, P.Settlements, "_catchment")
    reached = counting(monkeypatch, P, "_reach")
    eng, env = run()
    towns = P.summary(env)["settlements"]
    steps = 4000 // P.Settlements.step_years
    assert towns and len(eng.events) > len(towns)
    assert not told                                             # no reasons are written out until somebody reads them
    assert len(catchments) < steps * len(towns) / 2             # asked again only when the settlements change
    assert P.why_here(towns[0]) and any(e["because"][0]["factor"] for e in eng.events) and told

    reached.clear()                                             # roamers: each cell's reach is walked once
    poor(2e-5)
    assert reached and len(reached) <= W * H


def test_neighbouring_settlements_are_looked_up_not_searched_for():
    taken = P._Taken()
    spots = [(float(a), float(b)) for a, b in np.random.default_rng(0).uniform((-80, -180), (80, 180), (3000, 2))]
    for lat, lon in spots:
        taken.add(lat, lon)
    assert max(len(v) for v in taken.bins.values()) < 5
    for lat, lon in [(0., 179.9), (10., -180.)] + [(a + .5, b) for a, b in spots[:300]]:
        near = any(abs(lat - a) + abs((lon - b + 180) % 360 - 180) <= P.APART for a, b in spots)
        assert taken.far(lat, lon) is not near


# -- ice, open sea and where they start (#119) ----------------------------------------------------------------------
def moment(**change):
    state = {}
    Planet(**change).start(state, None)
    return state


def test_nothing_grows_on_lasting_ice():
    env = moment()
    green = P.capacity(env, P.HUMAN)["gather"][env["land"]]
    env["warmest"] = np.full((H, W), -5.)
    assert green.min() > 0 and P.capacity(env, P.HUMAN)["gather"].max() == 0        # no fish on this planet either
    env["resources"], env["food_why"]["fish"] = {}, np.where(env["land"], .2, 0.)
    assert P.capacity(env, P.HUMAN)["gather"][env["land"]].min() > 0                 # a shore still has the sea


def test_open_sea_of_other_life_is_thin_and_has_no_beds():
    env = moment(feeds="Only this world's life.", planet={"habitats": [{"shelter": "sea", "power": .1, "lived": True}]})
    env["gathered_share"] = np.full((H, W), .05)
    cap = P.capacity(env, dict(P.HUMAN, native=True, movement="swim", shelter="sea", temp=None))
    by_shore, open_ = (0, 0), (0, 13)          # next to the mainland; far from both
    assert cap["gather"][by_shore] == pytest.approx(cap["gather"][open_] / P.OPEN_SEA)
    assert cap["farm"][by_shore] > 0 and cap["farm"][open_] == 0


def test_a_kind_starts_near_where_it_arose():
    env = moment()
    env["links"] = P._links(env)
    lat, lon = env["grid"]["lat"], env["grid"]["lon"]
    plain = P.suggest(env, P.HUMAN)
    there = [lat[5], lon[9]]
    near = P.suggest(env, dict(P.HUMAN, arose=there))
    assert "not a known first home" in plain["because"] and near["cell"] != plain["cell"]
    assert P._km(there, (near["lat"], near["lon"]), 6371.) <= P.NEAR and "arose" in near["because"]


def test_several_peoples_start_in_different_places():
    env = moment()
    env["links"] = P._links(env)
    kind = dict(P.HUMAN, apart=True)
    found = P.starts(env, [P.start(kind) for _ in range(6)])
    cells = [s["cell"] for s in found]
    assert len(set(cells)) == 6 and cells[0] == P.suggest(env, kind)["cell"]
    first, second = ((s["lat"], s["lon"]) for s in found[:2])
    assert P._km(first, second, 6371.) > P.APART_KM and "its own place" in found[1]["because"]
    old = P.starts(env, [P.start(P.HUMAN) for _ in range(2)])          # a save from before keeps its start
    assert old[0]["cell"] == old[1]["cell"]
    began = run(world([P.start(kind), P.start(kind)]), end=0)[1]["people"]
    assert not ((began[0] > 0) & (began[1] > 0)).all() and began[0].argmax() != began[1].argmax()


# -- boats: rafts come early, ocean boats need settled builders ----------------------------------------------------
@pytest.fixture(scope="module")
def earth():
    import geomaker as gm
    app = gm.App()
    app.load({"sample": "earth"})
    app.make_world(dict(top=90, bottom=-90, projection="equirectangular", warming=0, tilt=23.4, wrap=True))
    return app, app.tectonics({"faults": gm.earth_faults(), "islands": False})["scene"]


def earth_history(earth, seed, **settings):
    app, scene = earth
    saved = wb.World()
    saved.set_setting("population.peoples", [P.start(P.HUMAN, lat=5.4, lon=35.9)])
    saved.set_setting("history.seed", seed)
    for key, value in settings.items():
        saved.set_setting(key.replace("_", ".", 1), value)
    return app.history_of(saved, {"scene": scene})


def widest_open(env):
    """The widest open water anyone alive can put out across."""
    sea, people = env["links"]["sea"], np.asarray(env["people"][0]).ravel()
    use = P.open_sea(env["links"], env["reach"][0]) & ~np.asarray(sea["iced"]) & (people[np.asarray(sea["src"])] > 0)
    return float(np.asarray(sea["km"])[use].max(initial=0))


@pytest.mark.parametrize("seed", [1, 2, 3])
def test_no_ocean_crossing_from_the_glacial_maximum_before_farming(earth, seed):
    eng = earth_history(earth, seed, ice_on=True, ice_start="glacial maximum")
    for year in range(0, eng.end, 500):
        env = eng.at(year)
        if (env["farming"] == 2).any():
            break
        assert widest_open(env) <= 500 and not env["yards"].any()
    assert year >= 5000                                         # there was a long time before farming to look at


def test_a_history_from_today_still_gets_far_boats_within_5000_years(earth):
    env = earth_history(earth, 1).at(5000)
    reach = env["reach"][0][env["people"][0] > 0]
    assert np.percentile(reach, 90) > 1500 and env["yards"].max() > 1000       # as before the change (about 1,600 km)


def test_on_a_methane_sea_boats_wait_for_farmers_and_say_why():
    from test_boats import landed, run
    methane = {"liquid": "methane"}
    theirs = {"population.peoples": [P.start(dict(P.HUMAN, native=True, temp=[-10., 35.]), lat=10, lon=-20)]}
    without = run(planet=methane, settings={**theirs, "population.farming": False})
    assert without.at(5000)["reach"].max() <= 300 and landed(without)[600] is None
    eng = run(planet=methane, settings=theirs)
    assert eng.at(5000)["reach"].max() > 2 * without.at(5000)["reach"].max()
    said = [c["factor"] for e in eng.events if "first landed" in e["what"] for c in e["because"]]
    assert any("boat builders" in f for f in said)
