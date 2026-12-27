"""Boats that get better: a continent with islands on a made-up planet, changing one cause at a time."""
import os
import sys

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import peoples as P
import worldbuilding as wb
from engine import Engine, Environment, Module

W, H = 60, 12
KM = 100.
# islands (first column after the sea): the mainland ends at column 19, so the gaps are 300, 600 and 900 km
ISLANDS = {300: 23, 600: 34, 900: 48}


class Sea(Module):
    name = "environment"
    writes = Environment.writes

    def __init__(self, wood=True, planet=None, wider=0, dry=False):
        self.wood, self.planet, self.wider, self.dry = wood, planet or {}, wider, dry

    def start(self, state, rng):
        land = np.zeros((H, W), bool)
        land[2:10, 2:20] = True
        shift = self.wider // int(KM)                       # islands moved farther out
        for col in ISLANDS.values():
            land[4:8, col + shift:col + shift + 5] = True
        if self.dry:
            land[:] = True                                      # the sea floor lies open and grows things too
        zero = np.zeros((H, W))
        walk = land
        # no wrap: an island moved farther east must not come nearer the mainland's west shore the other way round
        state["grid"] = {"w": W, "h": H, "wrap": False, "lat": np.linspace(16, 5, H).tolist(),
                         "lon": (((np.arange(W) + .5) / W - .5) * 54).tolist(), "km_x": [KM] * H, "km_y": [KM] * H}
        # stepping stones are not on this map: each gap is one crossing, from the mainland's east shore
        state["grid"]["hops"] = [] if self.dry else [
            [row * W + 19, row * W + col + shift, gap + self.wider, gap + self.wider, 0]
            for row in (5, 6) for gap, col in ISLANDS.items()]
        state["planet"] = dict(self.planet)
        state["land"], state["walkable"] = land, walk
        state["pace"] = np.where(walk, 1., np.inf)
        temp = np.full((H, W), 20.)
        state["elevation"], state["temperature"], state["coldest"], state["warmest"] = zero, temp, temp - 5, temp + 5
        state["rain"] = np.where(land, 900., 0.)
        state["water"] = np.where(land, .7, 0.)
        state["river_flow"] = zero
        state["food"] = np.where(land, .4, 0.)
        state["food_why"] = {"wheat": state["food"], "rain": state["food"], "pasture": zero, "fish": land * .2}
        state["food_held"], state["food_note"] = {}, {"reason": None, "feeds": None, "changes": []}
        for key in ("fertile", "gathered", "herded", "gathered_share", "herded_share", "sea_ice"):
            state[key] = zero
        state["animals"] = {}
        state["resources"] = {"fish": land * .2, "forest": land * float(self.wood)}
        state["materials"], state["ways"] = {}, {}


def run(seed=1, end=5000, settings=(), **change):
    w = wb.World()
    w.set_setting("population.peoples", [P.start(P.HUMAN, lat=10, lon=-20)])
    early = {"population.invent_years": 20000}      # farmers soon: bigger boats need settled builders
    for key, value in {**early, **dict(settings)}.items():
        w.set_setting(key, value)
    eng = Engine(w, [Sea(**change), P.Transport(), P.Population()], seed=seed, end=end)
    eng.run()
    return eng


def landed(eng, shift=0):
    """{gap km: first year anyone lives on that island, or None}"""
    out = dict.fromkeys(ISLANDS)
    for year in range(0, eng.end + 1, 100):
        people = eng.at(year)["people"][0]
        for gap, col in ISLANDS.items():
            if out[gap] is None and people[4:8, col + shift:col + shift + 5].sum() > 0:
                out[gap] = year
    return out


@pytest.fixture(scope="module")
def base():
    return run()


@pytest.mark.parametrize("seed", [1, 2, 3])
def test_islands_300_to_900_km_away_are_settled_in_turn(seed):
    eng = run(seed)
    first = landed(eng)
    assert all(first.values()) and first[300] < first[600] < first[900]
    assert first[300] > 500                                  # not with the rafts they start with
    said = [e for e in eng.events if "first landed" in e["what"]]
    assert len(said) == 3 and "canoes of wood" in said[-1]["what"] and all(e["because"] for e in said)


def test_boats_get_better_gradually(base):
    reach = [float(base.at(y)["reach"].max()) for y in (0, 1000, 3000, 5000)]
    assert reach[0] == P.RAFT_KM and reach == sorted(reach) and 200 < reach[1] < 600 and reach[3] > 1000


def test_no_wood_slows_them_and_says_so(base):
    eng = run(wood=False)
    assert eng.at(5000)["reach"].max() < .5 * base.at(5000)["reach"].max()
    assert landed(eng)[900] is None
    cell = 5 * W + ISLANDS[900]
    said = " ".join(P.why_not(eng, 5000, 0, cell))
    assert "about 900 km of open sea" in said and "wood on their coast" in said


def test_stronger_wind_holds_them_back(base):
    windy = run(settings={"transport.wind": 4.})
    assert sum(y or 9999 for y in landed(windy).values()) > sum(y or 9999 for y in landed(base).values())


def test_a_wider_gap_takes_longer(base):
    wide = landed(run(wider=400), shift=4)
    assert all(wide[g] is None or wide[g] > landed(base)[g] for g in ISLANDS)


def test_no_sea_is_walked(base):
    first = landed(run(dry=True, end=2000))
    assert first[300] is not None and first[300] < landed(base)[300]


def test_nothing_to_float_on_in_lava():
    assert run(planet={"liquid": "lava"}, end=200).at(200)["reach"].max() == 0


def test_the_users_own_range_wins(base):
    eng = run(end=4000, settings={"transport.crossing_km": 350.})
    first = landed(eng)
    assert np.all(eng.at(4000)["reach"] == 350.) and first[300] < landed(base)[300] + 1000 and first[600] is None


def test_an_edit_in_the_past_gives_the_same_boats_as_a_new_run():
    eng = run(end=3000)
    eng.edit(1500, "people", str(5 * W + 19), [0.])
    again = Engine(wb.World(eng.world.dumps()), eng.modules, end=3000, seed=1)
    for name in ("people", "reach"):
        assert np.array_equal(eng.at(3000)[name], again.at(3000)[name])


def test_trade_crosses_only_as_far_as_boats_go(base):
    links = base.at(5000)["links"]
    assert P.open_sea(links, np.full((H, W), 350.)).sum() < P.open_sea(links, base.at(5000)["reach"].max(0)).sum()
