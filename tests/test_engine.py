"""engine.py proved with a made-up module: clock, one writer, random streams, settings, edits, locks, saves."""
import copy
import gc
import os
import sys
import time

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import geomaker as gm
import regions
import worldbuilding as wb
from engine import Causes, Engine, Environment, Module


class Ground(Module):
    """A made-up 4 x 8 planet."""
    name = "ground"
    writes = ("grid", "food")

    def start(self, state, rng):
        state["grid"] = {"w": 8, "h": 4, "lat": [67.5, 22.5, -22.5, -67.5], "lon": [-157.5 + 45 * i for i in range(8)]}
        state["food"] = np.linspace(0, 1, 32).reshape(4, 8)


class Moss(Module):
    """Made-up moss that grows where there is food; villages of moss gatherers appear."""
    name = "moss"
    step_years = 10
    reads = ("food", "grid")
    uses = ("luck",)
    writes = ("moss", "villages")
    settings = {"growth": .1}
    steps = 0                           # how often `step` ran, to see what an edit computes again

    def start(self, state, rng):
        state["moss"] = np.zeros((4, 8))
        state["villages"] = {}

    def step(self, state, years, rng):
        Moss.steps += 1
        rate = state.setting_grid("growth")
        luck = state.get("luck")
        state["moss"] = state["moss"] + years * rate * state["food"] * rng.uniform(.5, 1.5, (4, 8))
        if state.year % 100 == 0:
            village = f"village_{state.year}"
            state["villages"][village] = {"size": float(rng.integers(1, 100)), "luck": 0 if luck is None else luck["all"]}
            because = [{"factor": "food", "value": state["food"].max(), "needed": .5, "unit": "", "role": "required",
                        "from": {"planet": "food"}},
                       {"factor": "growth", "value": state.setting("growth"), "needed": 0, "unit": "a year",
                        "role": "helped", "from": {"setting": "moss.growth"}}]
            mine = state.source("moss", "31")
            if mine:
                because.append({"factor": "moss", "value": float(state["moss"][3, 7]), "needed": 0, "unit": "",
                                "role": "helped", "from": mine})
            earlier = f"sim_moss_{state.year - 100}_1"
            if state.year > 100:
                because.append({"factor": "village before", "value": 1, "needed": 1, "unit": "", "role": "helped",
                                "from": {"event": earlier}})
            state.event("a village is founded", "gatherers settle every century", because, subjects=[village])


class Luck(Module):
    name = "luck"
    step_years = 5
    writes = ("luck",)

    def start(self, state, rng):
        state["luck"] = {"all": 0.}

    def step(self, state, years, rng):
        state["luck"]["all"] = float(rng.uniform())


def make(world=None, modules=None, **given):
    world = world or wb.World()
    return Engine(world, modules or [Ground(), Luck(), Moss()], **{"seed": 3, "end": 1000, **given})


def same(a, b):
    assert a.keys() == b.keys()
    for k in a:
        if isinstance(a[k], np.ndarray):
            assert np.array_equal(a[k], b[k]), k
        else:
            assert a[k] == b[k], k


def test_same_seed_same_history_and_any_year_can_be_shown():
    a, b = make(), make()
    a.run()
    same(a.at(430), b.at(430))              # b only ever ran that far
    b.run()
    assert a.events == b.events and len(a.events) == 10
    same(a.at(1000), b.at(1000))
    same(a.at(434), a.at(430))              # the last step at or before the year
    assert not np.array_equal(a.at(1000)["moss"], make(seed=4).at(1000)["moss"])
    with pytest.raises(ValueError):
        a.at(1000)["moss"][0, 0] = 1
    with pytest.raises(TypeError):
        a.at(1000)["villages"]["x"] = 1


def test_switching_a_module_off_moves_nobody_elses_dice():
    on = make()
    world = wb.World()
    world.set_setting("luck.on", False)
    off = make(world)
    assert [m.name for m in off.modules] == ["ground", "moss"]
    assert np.array_equal(on.at(500)["moss"], off.at(500)["moss"])
    assert on.at(500)["villages"]["village_500"]["size"] == off.at(500)["villages"]["village_500"]["size"]


def test_contract_is_checked_at_the_start():
    class Other(Module):
        name = "other"
        writes = ("moss",)

    class Lost(Module):
        name = "lost"
        reads = ("gold",)

    class Needy(Module):
        name = "needy"
        needs = ("luck",)

    class Cheat(Module):
        name = "cheat"
        step_years = 1
        reads = ("moss",)

        def step(self, state, years, rng):
            state["moss"] = 1

    for bad, told in ((Other(), "written by both"), (Lost(), "no module writes"), (Needy(), "needs the module")):
        world = wb.World()
        with pytest.raises(ValueError, match=told):
            Engine(world, [Ground(), Moss(), bad])
    with pytest.raises(PermissionError):
        make(modules=[Ground(), Moss(), Cheat()]).run(1)


def test_settings_narrowest_wins():
    world = wb.World()
    ring = [[-180, 0], [0, 0], [0, 90], [-180, 90], [-180, 0]]
    small = [[-180, 45], [-90, 45], [-90, 90], [-180, 90], [-180, 45]]
    wide, narrow = (world.add("regions", regions.make_region("", geometry={"type": "Polygon", "coordinates": [c]}))
                    for c in (ring, small))
    world.set_setting("moss.growth", 0.)
    world.set_setting("moss.growth", 1., wide)
    world.set_setting("moss.growth", 0., narrow)
    moss = make(world).at(100)["moss"]
    assert moss[2:].sum() == 0 and moss[0, :2].sum() == 0 and moss[0, 2:4].min() > 0 and moss[1, :4].min() > 0


def test_edits_and_locks_win_and_only_later_years_are_computed_again():
    eng = make()
    eng.run()
    before, events = eng.at(400), list(eng.events)
    Moss.steps = 0
    eng.edit(655, "moss", "31", 5000.)
    assert Moss.steps == 40                                             # from the snapshot at 600 to 1000
    same(eng.at(400), before)
    assert eng.events[:6] == events[:6] and len(eng.events) == 10
    assert eng.at(650)["moss"][3, 7] < 5000 and eng.at(660)["moss"][3, 7] == eng.at(1000)["moss"][3, 7] == 5000
    said = eng.events[-1]["because"]
    assert any(c["from"].get("user") for c in said)
    chain = eng.trace(eng.events[-1]["id"])
    assert chain[-1]["year"] is not None and {c["from"].get("planet") for e in chain for c in e["because"]} >= {"food"}
    eng.edit(800, "moss", "31", 7.)                                     # a later edit; the earlier one still holds before it
    assert eng.at(700)["moss"][3, 7] == 5000 and eng.at(900)["moss"][3, 7] == 7
    eng.revert("moss", "31")
    assert eng.at(900)["moss"][3, 7] < 5000 and eng.events == events

    eng.lock("moss", "30", year=200)
    assert eng.at(200)["moss"][3, 6] == eng.at(1000)["moss"][3, 6] > 0
    eng.unlock("moss", "30")
    assert eng.at(1000)["moss"][3, 6] > eng.at(200)["moss"][3, 6]

    eng.edit(300, "villages", "village_100", None)                      # gone, and it stays gone
    assert "village_100" in eng.at(200)["villages"] and "village_100" not in eng.at(1000)["villages"]
    eng.edit(0, "villages", "camp", {"size": 1})
    assert eng.at(0)["villages"]["camp"] == eng.at(1000)["villages"]["camp"] == {"size": 1}
    with pytest.raises(ValueError):
        eng.edit(10, "food", "0", 1)                                    # read from the planet
    with pytest.raises(ValueError):
        eng.edit(10, "moss", "99", 1)

    eng.world.set_state("moss", "2", 4000., year=655.5)          # the World allows parts of a year
    eng = make(wb.World(eng.world.dumps()), seed=None, end=None)
    assert eng.at(650)["moss"][0, 2] < 4000 == eng.at(660)["moss"][0, 2]
    again = make(wb.World(eng.world.dumps()), seed=None, end=None)
    again.run()
    eng.run()
    assert again.events == eng.events
    same(again.at(1000), eng.at(1000))


def test_old_saves_open_and_unknown_things_are_kept():
    old = wb.World()
    old.add("species", {"id": "sp_1"})
    data = old.data
    data["sections"]["tides"] = {"version": 9, "records": [{"id": "t1"}]}
    world = wb.World(old.dumps())
    make(world)
    record = world.data["sections"]["history"]["records"][0]
    record["mood"] = "kept"
    again = wb.World(world.dumps())
    eng = make(again, seed=None, end=None)
    assert (eng.seed, eng.end) == (3, 1000) and again.data["sections"]["history"]["records"][0]["mood"] == "kept"
    assert again.data["sections"]["tides"] == data["sections"]["tides"]
    again.data["sections"]["history"]["version"] = 2
    with pytest.raises(ValueError, match="newer"):
        make(wb.World(again.dumps()))


@pytest.fixture(scope="module")
def earth():
    a, faults = gm.App(), gm.earth_faults()
    a.load({"sample": "earth"})
    a.make_world(dict(top=90, bottom=-90, projection="equirectangular", warming=0, tilt=23.4, wrap=True))
    world, sim, elev, flows = a.scenes[a.tectonics({"faults": faults, "islands": False})["scene"]]
    return world, sim, elev, flows, gm.Tectonics(world), faults


def planet_bytes(scene):
    world, sim, elev, flows = scene[:4]
    arrays = [world.land, world.land_hi, elev, flows["map"], *(sim[k] for k in sorted(sim))]
    return [np.asarray(a).tobytes() for a in arrays], repr((world.planet, flows["rivers"], scene[5]))


class Settlers(Module):
    """Made-up people who spread from the best land along the ways of the planet."""
    name = "settlers"
    needs = ("environment",)
    step_years = 10
    reads = ("food", "ways", "land")
    writes = ("people",)

    def start(self, state, rng):
        state["people"] = np.zeros(state["food"].shape)
        state["people"].flat[state["food"].argmax()] = 1

    def step(self, state, years, rng):
        food, p = state["food"], state["people"]
        around = sum(np.roll(p, s, a) for s in (1, -1) for a in (0, 1))
        state["people"] = p + .02 * years * (p + .1 * around) * np.clip(food - p / 1000, 0, 1) * rng.uniform(.8, 1.2, p.shape)
        if state.year % 500 == 0:
            state.event("people spread", "food nearby", [{"factor": "people", "value": p.sum(), "needed": 0, "unit": "",
                                                           "role": "helped", "from": {"planet": "food"}}])


def test_environment_and_5000_years(earth):
    before = planet_bytes(earth)
    world = wb.World()
    start = time.time()
    eng = Engine(world, [Environment(earth), Settlers()], seed=1, end=5000)
    built = time.time() - start
    eng.run()
    total = time.time() - start
    for y in (20, 2500, 4990):
        eng.at(y)
    env = eng.at(5000)
    shape = env["grid"]["h"], env["grid"]["w"]
    for k in ("land", "temperature", "rain", "water", "fertile", "food", "pace", "gathered", "herded", "sea_ice"):
        assert env[k].shape == shape and not env[k].flags.writeable, k
    assert env["materials"]["iron"]["access"].shape == shape and len(env["ways"]) == shape[0] * shape[1]
    assert env["food"].max() > .4 and env["people"].sum() > 100
    eng.edit(4000, "people", "0", 9.)
    assert planet_bytes(earth) == before
    kb = len(world.dumps().encode()) / 1024
    print(f"\n{shape[1]} x {shape[0]} cells: environment {built:.2f} s, 5000 years {total:.2f} s, save {kb:.1f} KB")
    assert total < 15 and kb < 5          # about 2 s alone here; room for tests running beside it


def test_environment_of_a_world_without_water(earth):
    world, sim, elev, flows, tectonics, faults = earth
    dry = copy.copy(world)
    dry.planet = {"liquid": "none", "liquid_present": False, "life": "none", "atmosphere": "none", "pressure": 0.,
                  "gravity": .4, "inputs": {}}
    dry._ocean = None
    env = Engine(wb.World(), [Environment((dry, sim, elev, flows, tectonics, faults))]).at(0)
    assert env["food"].max() == 0 and "no liquid water" in env["food_note"]["reason"]


class Told(Causes):
    """Causes that count how often they are put into words."""
    times = 0

    def tolist(self):
        Told.times += 1
        return [{"factor": "count", "value": 1, "needed": 0, "unit": "", "role": "helped", "from": {"planet": "food"}}]


class Ledger(Module):
    name = "ledger"
    step_years = 10
    writes = shares = ("ledger",)

    def start(self, state, rng):
        state["ledger"] = {"a": {"n": 0, "years": []}}

    def step(self, state, years, rng):
        entry = state["ledger"]["a"]
        entry["n"] += 1
        entry["years"] = entry["years"] + [state.year]      # made anew, so kept years can share the old list
        state.event("counted", "once a step", Told())


def test_kept_years_share_entries_and_causes_wait_to_be_read():
    eng = make(modules=[Ledger()], end=500)
    eng.run()
    assert gc.isenabled() and not Told.times and len(eng.events) == 50
    kept = eng.snapshots[200].state["ledger"]["a"]
    assert kept["n"] == 20 and len(kept["years"]) == 20 and kept is not eng.now.state["ledger"]["a"]
    shown = eng.at(200)["ledger"]
    assert shown["a"]["n"] == 20 and shown.get("a")["years"][-1] == 200 and shown.get("none") is None
    with pytest.raises(TypeError):
        shown["a"]["n"] = 1
    assert eng.at(230)["ledger"]["a"]["n"] == 23 and eng.snapshots[200].state["ledger"]["a"]["n"] == 20
    assert eng.events[0]["because"][0]["factor"] == "count" and Told.times
