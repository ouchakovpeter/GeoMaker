"""trade.py with made-up places on the planet of test_peoples.py, changing one cause at a time, and on Sample Earth."""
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
import tech
import trade
import worldbuilding as wb
from engine import Engine, Environment, Module
from test_peoples import H, W, Planet, cell, world

A, B = "settlement_a", "settlement_b"
RIVER_ROW = 3


class Ground(Planet):
    """Metal lies only under the west end of the mainland."""

    def __init__(self, metal=("copper",), river=False, **change):
        super().__init__(flow=np.zeros((H, W)), **change)
        self.metal, self.river = metal, river

    def start(self, state, rng):
        super().start(state, rng)
        if self.river:
            state["river_flow"] = np.where(np.arange(H)[:, None] == RIVER_ROW, 5000., 0.) * state["land"]
        at = np.zeros((H, W))
        at[RIVER_ROW, 1] = 1
        state["materials"] = {k: {"name": k.title(), "potential": at, "access": at * .1, "deposits": []} for k in self.metal}


class People(Module):
    name = "population"
    needs = ("environment",)
    writes = ("people", "farming", "shock", "shock_year", "groups")

    def __init__(self, sick=()):
        self.sick = sick

    def start(self, state, rng):
        state["people"] = np.full((1, H, W), 10000.)
        state["farming"] = np.full((1, H, W), 2)
        state["shock"], state["shock_year"] = np.zeros((1, H, W), int), np.zeros((1, H, W), int)
        for c in self.sick:
            state["shock"][0].flat[c], state["shock_year"][0].flat[c] = 3, 500
        state["groups"] = {"people_1": {"kind": 0, "body": {k: P.HUMAN.get(k) for k in
                                                              ("size", "movement", "diet", "warm", "shelter")}}}


class Towns(Module):
    name = "settlements"
    needs = ("environment", "population")
    writes = ("settlements",)

    def __init__(self, at):
        self.at = at

    def start(self, state, rng):
        state["settlements"] = {s: {"name": s, "cell": c, "kind": 0, "people": 200.} for s, c in self.at.items()}


class Boats(Module):
    name = "technology"
    needs = ("environment",)
    writes = ("tools",)

    def start(self, state, rng):
        state["tools"] = np.zeros((len(trade.FUNCTIONS), H, W), np.int8)
        state["tools"][trade.FUNCTIONS.index("move")] = tech.IDS.index("hulls") + 1


class Disaster(Module):
    name = "hazards"
    writes = ("harm",)
    step_years = 100

    def __init__(self, at):
        self.at = at

    def start(self, state, rng):
        state["harm"] = np.zeros((2, H, W))

    def step(self, state, years, rng):
        harm = np.zeros((2, H, W))
        if state.year >= 200:
            for c in self.at:
                harm[1].flat[c] = .02
        state["harm"] = harm


def run(at=None, end=500, boats=False, sick=(), disaster=(), settings=(), **change):
    w = wb.World()
    w.set_setting("economy.on", True)
    for k, v in dict(settings).items():
        w.set_setting(k, v)
    towns = Towns(at or {A: cell(RIVER_ROW, 1), B: cell(RIVER_ROW, 4)})
    mods = [Ground(**change), P.Transport(), People(sick), *([Disaster(disaster)] if disaster else []),
            *trade.modules(w), *([Boats()] if boats else []), towns]
    eng = Engine(w, mods, seed=1, end=end)
    eng.run()
    return eng, eng.at(end)


def metal(env, sid=B):
    return env["trade"][sid]["imports"].get("metal", {}).get("t", 0.)


def test_off_unless_switched_on():
    assert trade.modules(wb.World()) == []


def test_what_one_lacks_comes_from_the_one_who_has_it():
    eng, env = run()
    got = env["trade"][B]["imports"]["metal"]
    assert got["from"] == A and got["with"] == "Copper" and env["trade"][A]["exports"]["metal"] > 0
    assert env["trade"][B]["depends"]["metal"]["on"] == A
    assert env["trade"][B]["wealth"] > 0 and env["goods"]["metal"]["places"] == 1
    route = env["routes"][f"route_{A}__{B}"]
    assert route["open"] is False or route["traffic"] > 0
    assert any(e["what"].startswith(B) and "depend" in e["what"] and e["because"] for e in eng.events)
    assert {c["factor"] for c in route["because"]} and "tonnes" in " ".join(trade.why(eng, 500, f"route_{A}__{B}"))
    assert "It does" in trade.why_not(eng, 500, B, "metal")[0]
    assert "technology" in trade.why_not(eng, 500, B, "tools")[0]


def test_farther_off_less_comes():
    near = metal(run()[1])
    far = metal(run({A: cell(RIVER_ROW, 1), B: cell(RIVER_ROW, 6)})[1])
    assert near > far > 0


def test_a_river_carries_it_cheaper_but_only_with_boats():
    dry, wet = run(boats=True)[1], run(boats=True, river=True)[1]
    rid = f"route_{A}__{B}"
    assert wet["routes"][rid]["cost"] < dry["routes"][rid]["cost"] / 3 and list(wet["routes"][rid]["via"]) == ["river"]
    assert metal(wet) > metal(dry)
    afoot = run(river=True)[1]
    assert not afoot["routes"][rid]["via"] and metal(afoot) == pytest.approx(metal(run()[1]))


def test_without_the_material_no_trade_in_it():
    eng, env = run(metal=())
    assert metal(env) == 0 and env["goods"]["metal"]["t"] == 0
    assert "world" in trade.why_not(eng, 500, B, "metal")[0]


def test_a_hazard_closes_the_way():
    across = [cell(r, 3) for r in range(H)]                 # the whole width of the mainland
    eng, env = run(disaster=across)
    assert metal(env) == 0 and env["trade"][B]["lacks"]["metal"]["why"] == "no way leads to anyone who has it"
    assert any("was closed" in e["what"] for e in eng.events)
    shut = run(settings={"economy.closed": across})[1]
    assert metal(shut) == 0


def test_a_route_grows_with_use_and_fades_without():
    rid = f"route_{A}__{B}"
    early, late = run(end=50)[1], run(end=500)[1]
    assert 0 < early["routes"][rid]["traffic"] < late["routes"][rid]["traffic"]

    class Changing(Towns):
        step_years = 100

    w = wb.World()
    w.set_setting("economy.on", True)
    eng = Engine(w, [Ground(), P.Transport(), People(), *trade.modules(w),
                     Changing({A: cell(RIVER_ROW, 1), B: cell(RIVER_ROW, 4)})], seed=1, end=1500)
    used = eng.at(500)["routes"][rid]["traffic"]
    eng.edit(600, "settlements", B, {"name": B, "cell": cell(RIVER_ROW, 4), "kind": 0, "people": .001})   # wants next to nothing
    assert 0 < eng.at(700)["routes"][rid]["traffic"] < used
    assert not eng.at(1500)["routes"].get(rid, {"open": False})["open"]
    assert any("faded" in e["what"] for e in eng.events)


def test_sickness_goes_along_the_way():
    sick = [cell(RIVER_ROW, 1)]
    eng, env = run(sick=sick)
    assert env["trade"][A]["sickness"] == 1 and env["trade"][B]["sickness"] == pytest.approx(.6)
    assert any(e["what"] == f"Sickness reached {B} along the trade ways" for e in eng.events)
    assert run(sick=sick, metal=())[1]["trade"][B]["sickness"] == 0      # nothing to trade, nothing carried


@pytest.mark.parametrize("liquid,things", [("lava", ("refractory", "basalt")), ("methane", ("ice", "tholins")),
                                           ("water", ("ice",)), ("ammonia", ("shadowice",))])
def test_other_worlds_need_no_earth_goods(liquid, things):
    env = run(metal=things, boats=True, river=True, planet={"liquid": liquid, "atmosphere": "no oxygen"})[1]
    assert "stone" not in env["trade"][A]["lacks"]            # this world's own rock or ice counts as stone
    assert env["trade"][B]["lacks"]["stone"]["why"] == "too far for what it is worth"      # too heavy to go that far
    assert env["goods"]["food"]["t"] >= 0
    if liquid == "lava":
        assert not any(r["via"] for r in env["routes"].values())


def peoples_run(on, end=2000):
    w = world()
    w.set_setting("economy.on", on)
    eng = Engine(w, [Ground(), P.Transport(), P.Population(), *trade.modules(w), P.Settlements()], seed=2, end=end)
    eng.run()
    return eng, eng.at(end)


def test_same_seed_same_history_and_off_changes_nothing():
    on, again, off = peoples_run(True), peoples_run(True), peoples_run(False)
    assert on[1]["trade"] == again[1]["trade"] and on[1]["routes"] == again[1]["routes"]
    assert "trade" not in off[1]
    assert not any(e["module"] == "economy" for e in off[0].events)
    # food carried in feeds more people, so with trade on there are never fewer of them
    assert on[1]["people"].sum() >= off[1]["people"].sum()
    saved = Engine(wb.World(on[0].world.dumps()), on[0].modules, seed=2, end=2000).at(2000)
    assert saved["trade"] == on[1]["trade"]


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

    def go(tools):
        saved = wb.World()
        saved.set_setting("population.peoples", [P.start(P.HUMAN, spread=True)])
        saved.set_setting("economy.on", True)
        saved.set_setting("technology.on", tools)
        mine = tech.modules(saved)
        eng = Engine(saved, [Made(scene), P.Transport(), P.Population(), *mine[:1], *trade.modules(saved), *mine[1:],
                             P.Settlements()], seed=1)
        spent = [0.]
        economy = next(m for m in eng.modules if m.name == "economy")
        step = economy.step

        def timed(*a):
            began = time.perf_counter()
            step(*a)
            spent[0] += time.perf_counter() - began
        economy.step = timed
        eng.run()
        env = eng.at(5000)
        print(f"\ntechnology {tools}: trade took {spent[0]:.2f} s of 5000 years; {len(env['routes'])} routes, "
              f"{sum(r['open'] for r in env['routes'].values())} open, {len(eng.events)} events; { {k: round(v['t']) for k, v in env['goods'].items()} }")
        return eng, env, spent[0]

    for tools in (False, True):
        eng, env, took = go(tools)
        assert took < 2.5           # about 1 s alone at most; the room is for tests run side by side
        assert sum(r["open"] for r in env["routes"].values()) > 10
        if tools:
            assert any(r["via"] for r in env["routes"].values())
