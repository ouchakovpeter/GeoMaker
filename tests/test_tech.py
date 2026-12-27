"""tech.py and resources_sim.py on the made-up planet of test_peoples.py, changing one cause at a time, and on Sample Earth."""
import os
import sys
import time

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import geomaker as gm
import peoples as P
import resources_sim as R
import tech
import worldbuilding as wb
from engine import Engine, Environment
from test_peoples import H, W, Planet, cell, world

F = R.FUNCTIONS.index
HOME = cell(3, 3)


class Ground(Planet):
    """test_peoples' planet with things in its ground."""

    def __init__(self, ground=("flint", "clay", "limestone", "copper", "iron", "coal"), wood=.8, **change):
        super().__init__(**change)
        self.ground, self.wood = ground, wood

    def start(self, state, rng):
        super().start(state, rng)
        land = state["land"]
        state["materials"] = {k: {"name": k.title(), "potential": land * .8, "access": land * .1, "deposits": []}
                              for k in self.ground}
        state["resources"] = {"fish": land * 0., "forest": land * self.wood}


def run(end=3000, seed=2, gas=True, extra=None, custom=(), settings=(), **change):
    w = world()
    w.set_setting("technology.on", True)
    w.set_setting("emissions.on", gas)
    for k, v in dict(settings).items():
        w.set_setting(k, v)
    eng = Engine(w, [Ground(**change), P.Transport(), P.Population(), *tech.modules(w, extra, custom), P.Settlements()],
                 seed=seed, end=end)
    eng.run()
    return eng, eng.at(end)


def ways(env):
    return set(env["found"])


@pytest.fixture(scope="module")
def base():
    return run()


def test_off_unless_switched_on():
    assert tech.modules(wb.World()) == []
    w = wb.World()
    w.set_setting("technology.on", True)
    assert [m.name for m in tech.modules(w)] == ["resources", "technology"]


def test_tools_are_found_and_feed_back(base):
    eng, env = base
    assert {"stone_edge", "open_fire", "heaped_walls"} <= ways(env)
    assert env["tool_food"].max() > 1 and env["tool_town"].max() >= 1
    assert any(e["what"].startswith("A new way of") and e["because"] for e in eng.events)


def test_same_seed_same_history(base):
    again = run()[1]
    for key in ("tools", "stocks", "soil", "warming_map", "people"):
        assert np.array_equal(base[1][key], again[key]), key
    assert base[1]["found"] == again["found"]


def test_stocks_run_down_and_forests_and_fields_answer(base):
    env = base[1]
    keys = list(env["substances"])
    assert env["stocks"][keys.index("forest")].min() < 1 and env["soil"].min() < 1
    assert env["use"]["forest"]["total"] > 0 or env["use"]["coal"]["total"] > 0
    assert env["carbon"]["land_gtc"] > 0
    assert env["carbon"]["fuel_gtc"] == 0                       # wood lies at hand, so the coal stays in the ground
    bare = run(wood=0)[1]
    assert bare["carbon"]["fuel_gtc"] > 0 and bare["use"]["coal"]["total"] > 0
    said = " ".join(R.why_stock(env, "forest", HOME))
    assert "left" in said and "grows back" in said
    assert R.why_stock(env, "gold", HOME) == ["None of it forms on this world."]


def test_emissions_have_their_own_switch(base):
    env = base[1]
    assert env["climate"]["now"]["warming"] > 0 and env["climate"]["now"]["sea_level"] >= 0
    off = run(gas=False)[1]
    assert "climate" not in off and "farm_factor" not in off       # the peoples then feel no warming


def test_warming_uses_this_worlds_air():
    earth = {"pressure": 1., "gravity": 1., "inputs": {"radius": 1.}}
    assert R.carbon_in_air(earth) == pytest.approx(597, rel=.05)
    assert 1.2 < R.warming(earth, 1000) < 2.2                    # AR6: 1.0 to 2.3 °C for 1000 GtC
    assert R.warming(dict(earth, pressure=10.), 1000) < .5 * R.warming(earth, 1000)
    assert R.warming(dict(earth, inputs={"radius": .5}, gravity=.5), 1000) > R.warming(earth, 1000)
    assert R.warming(dict(earth, pressure=0.), 1000) == 0 and R.warming(earth, 0) == 0


def test_no_oxygen_no_fire():
    eng, env = run(planet={"atmosphere": "no oxygen"}, feeds=None)
    assert not {"open_fire", "furnace"} & ways(env) and env["carbon"]["fuel_gtc"] == 0
    living = dict(P.HUMAN, native=True)
    w = world([P.start(living, spread=True)])
    w.set_setting("technology.on", True)
    eng = Engine(w, [Ground(planet={"atmosphere": "no oxygen"}), P.Transport(), P.Population(), *tech.modules(w)],
                 seed=2, end=500)
    eng.run()
    at = int(eng.at(500)["people"][0].argmax())
    assert "no oxygen" in " ".join(tech.why_not(eng, 500, at, "heat"))


class Frozen(Ground):
    """A world as cold as Titan feeds only its own kind of life: ground that stays frozen grows nothing of Earth's."""

    def start(self, state, rng):
        super().start(state, rng)
        state["food_note"] = {"reason": None, "feeds": "This food feeds only the life of this world.", "changes": []}
        state["gathered_share"] = state["land"] * .5


def test_a_cold_world_cuts_with_ice():
    w = world([P.start(dict(P.HUMAN, native=True, temp=[-200., -50.]), spread=True)])
    w.set_setting("technology.on", True)
    eng = Engine(w, [Frozen(ground=("ice",), wood=0, colder=-100., planet={"liquid": "methane", "atmosphere": "no oxygen"}),
                     P.Transport(), P.Population(), *tech.modules(w)], seed=2, end=200)
    eng.run()
    cold = eng.at(200)
    assert "ice_edge" in ways(cold) and "stone_edge" not in ways(cold)
    assert cold["found"]["ice_edge"]["with"] == "Ice"
    assert not {"open_fire", "furnace"} & ways(cold)


def test_a_lava_world_takes_heat_from_the_rock():
    w = world([P.start(dict(P.HUMAN, native=True), spread=True)])
    w.set_setting("technology.on", True)
    eng = Engine(w, [Ground(ground=("refractory", "basalt", "flint"), wood=0, planet={"liquid": "lava", "atmosphere": "no oxygen"}),
                     P.Transport(), P.Population(), *tech.modules(w)], seed=2, end=4000)
    eng.run()
    env = eng.at(4000)
    assert "molten_rock" in ways(env) and "open_fire" not in ways(env)


def test_the_users_own_material_gets_its_own_way():
    mine = {"type": "material", "key": "custom-glassite", "name": "Glassite",
            "properties": {"hardness": 8, "density": 2.5}}
    land = np.zeros((H, W), bool)
    land[1:7, 1:11] = True
    env = run(ground=(), wood=0, end=200, custom=[mine],
              extra={"custom-glassite": {"name": "Glassite", "amount": land * 1., "access": 1.}})[1]
    assert env["found"]["stone_edge"]["with"] == "Glassite"
    assert env["substances"]["custom-glassite"]["user"]


def test_no_hard_material_no_stone_edges_and_why_not():
    eng, env = run(ground=("clay",), wood=0, end=500)
    assert "stone_edge" not in ways(env)
    at = int(env["people"][0].argmax())
    assert "lacks" in " ".join(tech.why_not(eng, 500, at, "cut"))
    assert tech.why_not(eng, 500, 0, "cut") == ["Nobody lives here."]


def test_why_says_what_it_rests_on(base):
    eng, env = base
    at = int(env["people"][0].argmax())
    said = " ".join(tech.why(eng, 3000, at, "cut"))
    assert "Here they have" in said and "within reach" in said


def test_a_way_is_lost_when_its_material_is_gone():
    eng, env = run(ground=("flint",), wood=0, end=3000)
    at = int(env["people"][0].argmax())
    assert env["tools"][F("cut")].flat[at]
    n = list(env["substances"]).index("flint")
    stocks = np.array(env["stocks"])
    stocks[:] = 0
    for c in range(H * W):
        eng.world.set_state("stocks", str(c), stocks.reshape(len(stocks), -1)[:, c].tolist(), year=1000)
    eng._redo(1000)
    later = eng.at(3000)
    assert later["stocks"][n].max() == 0 and not later["tools"][F("cut")].any()


def test_know_how_builds_up_with_numbers_and_fades_without_them(base):
    eng, env = base
    t = next(m for m in eng.modules if m.name == "technology")
    tools = np.array(env["tools"]).reshape(len(R.FUNCTIONS), -1)
    none = np.zeros(tools.shape)
    many, few = (t.practise(tools, np.full(H * W, n), none, 1000).max() for n in (1e5, 1e2))
    assert many > 100 * few > 0
    assert t.practise(tools, np.zeros(H * W), np.full(tools.shape, 1e6), 1000).max() < 1e6 * .01 * 100
    assert (t.practise(tools, np.zeros(H * W), np.full(tools.shape, 1e6), 1000) < 1e6).all()
    assert tech.knowhow_needed(tech.IDS.index("forged_metal")) > tech.knowhow_needed(tech.IDS.index("cast_metal"))
    assert tech.DEPTH[tech.IDS.index("fire_engines")] > tech.DEPTH[tech.IDS.index("forged_metal")]


def test_engines_need_something_that_holds_pressure():
    env = run(ground=("flint", "clay", "copper", "coal"), end=8000)[1]           # no iron or anything as tough
    assert not {"forged_metal", "fire_engines", "split_atoms"} & ways(env)


def test_too_little_know_how_is_said(base):
    eng, env = run(end=100)
    at = int(env["people"][0].argmax())
    assert "of 100" in " ".join(tech.why_not(eng, 100, at, "heat"))


def test_the_users_edits_and_locks_win(base):
    eng, env = run()
    none = [0] * len(R.FUNCTIONS)
    eng.edit(1000, "tools", str(HOME), none)
    eng.lock("tools", str(HOME), year=1000)
    assert not eng.at(3000)["tools"][:, 3, 3].any()
    again = Engine(wb.World(eng.world.dumps()), eng.modules, seed=2, end=3000)
    assert not again.at(3000)["tools"][:, 3, 3].any()


def test_power_without_burning_adds_less():
    burn, clean = run(end=8000)[1], run(end=8000, settings={"technology.avoid_burning": True})[1]
    assert clean["carbon"]["fuel_gtc"] <= burn["carbon"]["fuel_gtc"]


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
        saved.set_setting("technology.on", on)
        saved.set_setting("emissions.on", on)
        began = time.time()
        eng = Engine(saved, [Made(scene), P.Transport(), P.Population(), *tech.modules(saved), P.Settlements()], seed=1)
        eng.run()
        return eng, time.time() - began

    plain, without = go(False)
    eng, took = go(True)
    env = eng.at(5000)
    found = {k: v["year"] for k, v in env["found"].items()}
    print(f"\n5000 years: {without:.1f} s without, {took:.1f} s with; found {sorted(found.items(), key=lambda x: x[1])}")
    assert took - without < 6          # 2.2 s here alone; the room is for tests run side by side
    assert env["people"].sum() > plain.at(5000)["people"].sum()         # better tools feed more
    # the order, not the years: stone before metal, hammered copper before poured, no engines without metal and writing
    assert found["stone_edge"] < found["cold_metal"] <= found.get("cast_metal", 10**9)
    assert found.get("forged_metal", 10**9) >= found.get("cast_metal", 0)
    assert found.get("fire_engines", 10**9) >= found.get("forged_metal", 10**9)
    assert 0 <= env["climate"]["now"]["warming"] < .3              # little before industry
