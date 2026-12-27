"""Independent single-variable cause-and-effect tests for trade.py and politics.py."""
from collections.abc import Mapping
import os
import re
import sys

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import peoples as P
import politics as G
import tech
import trade
import worldbuilding as wb
from engine import Engine, Module
from test_peoples import H, W, Planet, cell, world

ROW = 3
S_WEST, S_MID, S_EAST = "settlement_1_1", "settlement_2_1", "settlement_3_1"


# -- minimal test fixtures for isolated single-variable runs ---------------------------------------------------------
class TradeGround(Planet):
    """Mainland with copper at (ROW, 1) and adjustable terrain pace and pack animals."""

    def __init__(self, pace=1.0, pack=False, **change):
        super().__init__(flow=np.zeros((H, W)), **change)
        self.pace_val = pace
        self.pack = pack

    def start(self, state, rng):
        super().start(state, rng)
        state["pace"] = np.where(state["land"], float(self.pace_val), np.inf)
        at = np.zeros((H, W))
        at[ROW, 1] = 1.0
        state["materials"] = {"copper": {"name": "Copper", "potential": at, "access": at * 0.1, "deposits": []}}
        if self.pack:
            state["animals"] = dict(state["animals"], carry=np.ones((H, W)))


class StaticPeople(Module):
    name = "population"
    needs = ("environment",)
    writes = ("people", "farming", "shock", "shock_year", "groups")

    def start(self, state, rng):
        state["people"] = np.full((1, H, W), 10000.0)
        state["farming"] = np.full((1, H, W), 2)
        state["shock"] = np.zeros((1, H, W), int)
        state["shock_year"] = np.zeros((1, H, W), int)
        state["groups"] = {
            "people_1": {
                "kind": 0,
                "body": {k: P.HUMAN.get(k) for k in ("size", "movement", "diet", "warm", "shelter")},
            }
        }


class StaticTowns(Module):
    name = "settlements"
    needs = ("environment", "population")
    writes = ("settlements",)

    def __init__(self, at):
        self.at = at

    def start(self, state, rng):
        state["settlements"] = {
            sid: {"n": i + 1, "name": f"Settlement {i + 1}", "cell": c, "kind": 0, "people": 200.0}
            for i, (sid, c) in enumerate(self.at.items())
        }


class Carriers(Module):
    name = "technology"
    needs = ("environment",)
    writes = ("tools",)

    def __init__(self, way="rolling"):
        self.way = way

    def start(self, state, rng):
        state["tools"] = np.zeros((len(trade.FUNCTIONS), H, W), np.int8)
        state["tools"][trade.FUNCTIONS.index("move")] = tech.IDS.index(self.way) + 1


def run_trade(at=None, pace=1.0, carrier=None, pack=False, end=500, seed=1):
    w = wb.World()
    w.set_setting("economy.on", True)
    towns = StaticTowns(at or {S_WEST: cell(ROW, 1), S_MID: cell(ROW, 4)})
    mods = [
        TradeGround(pace=pace, pack=pack),
        P.Transport(),
        StaticPeople(),
        *trade.modules(w),
        *([Carriers(carrier)] if carrier else []),
        towns,
    ]
    eng = Engine(w, mods, seed=seed, end=end)
    eng.run()
    return eng, eng.at(end)


class PoliticsGround(Planet):
    """Planet with 200 km cells and optional overrides for single-variable politics tests."""

    def __init__(self, water=None, food=None, ore_cells=(), **change):
        change.setdefault("flow", np.zeros((H, W)))
        super().__init__(**change)
        self._water = water
        self._food = food
        self._ore_cells = ore_cells

    def start(self, state, rng):
        super().start(state, rng)
        state["grid"] = dict(state["grid"], km_x=[200.0] * H, km_y=[200.0] * H)
        if self._water is not None:
            state["water"] = np.where(state["land"], float(self._water), 0.0)
        if self._food is not None:
            state["food"] = np.where(state["land"], float(self._food), 0.0)
        if self._ore_cells:
            pot = np.zeros((H, W))
            for c in self._ore_cells:
                pot.flat[c] = 1.0
            state["materials"] = {"copper": {"name": "Copper", "potential": pot, "access": pot, "deposits": []}}


class PoliticsPeople(Module):
    """Fixed settlements with optional per-cell drought or population thinning."""
    name = "population"
    needs = ("environment", "transport")
    step_years = 100
    reads = ("grid",)
    writes = ("people", "band", "farming", "shock", "shock_year", "groups")

    def __init__(self, at, background=(), dry=(), thinning=()):
        self.at = at
        self.background = background
        self.dry = dry
        self.thinning = thinning

    def start(self, state, rng):
        n = 1 + max(k for _, k in self.at.values())
        people = np.zeros((n, H, W))
        for c, (heads, k) in self.background:
            people[k].flat[c] = heads
        for c, (heads, k) in self.at.items():
            people[k].flat[c] = heads
        state["people"] = people
        state["band"] = (people > 0) * 1
        state["farming"] = (people > 0) * 2
        state["shock"] = np.zeros((n, H, W), int)
        state["shock_year"] = np.zeros((n, H, W), int)
        state["groups"] = {
            f"people_{k + 1}": {"n": k + 1, "kind": k, "species": f"Kind {k + 1}", "body": dict(P.HUMAN)}
            for k in range(n)
        }

    def step(self, state, years, rng):
        for c in self.dry:
            state["shock"].reshape(len(state["shock"]), -1)[:, c] = 1
            state["shock_year"].reshape(len(state["shock"]), -1)[:, c] = state.year
        for c in self.thinning:
            state["people"].reshape(len(state["people"]), -1)[:, c] *= 0.7


class PoliticsPlaces(Module):
    name = "settlements"
    needs = ("environment", "population")
    reads = ("people",)
    writes = ("settlements",)

    def __init__(self, at):
        self.at = at

    def start(self, state, rng):
        state["settlements"] = {
            f"settlement_{i + 1}_1": {
                "n": i + 1,
                "name": f"Settlement {i + 1}",
                "cell": c,
                "kind": k,
                "people": heads,
                "left": None,
            }
            for i, (c, (heads, k)) in enumerate(self.at.items())
        }


def run_politics(at, background=(), dry=(), thinning=(), water=None, food=None, ore_cells=(),
                 end=100, seed=2, settings=()):
    w = wb.World()
    w.set_setting("politics.on", True)
    for k, v in dict(settings).items():
        w.set_setting(k, v)
    mods = [
        PoliticsGround(water=water, food=food, ore_cells=ore_cells),
        P.Transport(),
        PoliticsPeople(at, background=background, dry=dry, thinning=thinning),
        PoliticsPlaces(at),
        *G.modules(w),
    ]
    eng = Engine(w, mods, seed=seed, end=end)
    eng.run()
    return eng, eng.at(end)


def first_relation(env):
    return next(iter(env["relations"].values()), {})


# -- (1) Higher carriage cost reduces trade volume and routes --------------------------------------------------------
def test_higher_carriage_cost_reduces_trade_volume():
    rid = f"route_{S_WEST}__{S_MID}"
    _, easy = run_trade(pace=1.0)
    _, rough = run_trade(pace=2.2)
    _, extreme = run_trade(pace=6.0)

    easy_vol = easy["trade"][S_MID]["imports"]["metal"]["t"]
    rough_vol = rough["trade"][S_MID]["imports"]["metal"]["t"]
    extreme_vol = extreme["trade"][S_MID]["imports"].get("metal", {}).get("t", 0.0)

    assert easy["routes"][rid]["cost"] < rough["routes"][rid]["cost"]
    assert easy_vol > rough_vol > extreme_vol == 0.0
    assert easy["goods"]["metal"]["t"] > rough["goods"]["metal"]["t"] > extreme["goods"]["metal"]["t"] == 0.0
    assert extreme["trade"][S_MID]["lacks"]["metal"]["why"] in (
        "too far for what it is worth",
        "no way leads to anyone who has it",
    )


def test_higher_carriage_cost_reduces_open_routes():
    towns = {
        S_WEST: cell(ROW, 1),
        S_MID: cell(ROW, 3),
        S_EAST: cell(ROW, 6),
    }
    _, easy = run_trade(at=towns, pace=1.0)
    _, steep = run_trade(at=towns, pace=2.8)

    open_easy = sum(1 for r in easy["routes"].values() if r["open"])
    open_steep = sum(1 for r in steep["routes"].values() if r["open"])
    assert open_easy > open_steep
    assert easy["goods"]["metal"]["t"] > steep["goods"]["metal"]["t"]
    assert easy["goods"]["metal"]["places"] > steep["goods"]["metal"]["places"]


def test_cheaper_carriage_from_carriers_and_pack_animals_raises_volume():
    rid = f"route_{S_WEST}__{S_MID}"
    _, foot = run_trade(pace=1.5)
    _, carts = run_trade(pace=1.5, carrier="rolling")
    _, pack_carts = run_trade(pace=1.5, carrier="rolling", pack=True)

    assert pack_carts["routes"][rid]["cost"] < carts["routes"][rid]["cost"] < foot["routes"][rid]["cost"]
    assert (
        pack_carts["trade"][S_MID]["imports"]["metal"]["t"]
        > carts["trade"][S_MID]["imports"]["metal"]["t"]
        > foot["trade"][S_MID]["imports"]["metal"]["t"]
    )


# -- (2) Scarcity/crowding raises tension; abundance/kinship holds conflict back -------------------------------------
def test_resource_and_food_scarcity_raise_tension_while_abundance_keeps_peace():
    c_a, c_b = cell(3, 2), cell(3, 3)
    pair = {c_a: (30000, 0), c_b: (30000, 1)}
    no_war = {"politics.conflict": 1e-9}

    # Abundant baseline: plentiful water, no drought, no thinning, no material asymmetry
    abundant_eng, abundant_env = run_politics(pair, water=1.0, end=2000)
    assert not abundant_env["relations"]
    assert not [e for e in abundant_eng.events if "War between" in e["what"]]

    # Water scarcity alone raises water factor and chance
    _, dry_env = run_politics(pair, water=0.05, settings=no_war)
    dry_rel = first_relation(dry_env)
    assert dry_rel["factors"]["water"] > 0.8
    assert G.chance(dry_rel["factors"])[1] > 0

    # Food/population thinning alone raises hunger factor and chance
    _, hungry_env = run_politics(pair, water=1.0, thinning=(c_a, c_b), settings=no_war)
    hungry_rel = first_relation(hungry_env)
    assert hungry_rel["factors"]["hunger"] > 0.5
    assert G.chance(hungry_rel["factors"])[1] > 0

    # Material asymmetry alone raises materials factor
    _, ore_env = run_politics(pair, water=1.0, ore_cells=(c_a,), settings=no_war)
    ore_rel = first_relation(ore_env)
    assert ore_rel["factors"]["materials"] > 0.5
    assert G.chance(ore_rel["factors"])[1] > 0

    # Combined drought + water scarcity produces actual wars where abundance produced none
    scarce_wars = sum(
        len([e for e in run_politics(pair, water=0.05, dry=(c_a, c_b), end=2000, seed=s)[0].events
             if "War between" in e["what"]])
        for s in range(6)
    )
    assert scarce_wars > 0


def test_crowding_increases_tension_and_conflict_chance():
    c_a, c_b = cell(3, 2), cell(3, 3)
    # Background cells establish the world's usual population-to-food load
    bg = [(cell(r, 5), (5000, 0)) for r in range(1, 6)]
    no_war = {"politics.conflict": 1e-9}

    _, uncrowded = run_politics({c_a: (5000, 0), c_b: (5000, 1)}, background=bg, water=0.2, settings=no_war)
    _, crowded = run_politics({c_a: (50000, 0), c_b: (50000, 1)}, background=bg, water=0.2, settings=no_war)

    f_low = first_relation(uncrowded).get("factors", {})
    f_high = first_relation(crowded).get("factors", {})
    assert f_high.get("crowding", 0.0) > 0.5
    assert f_high.get("crowding", 0.0) > f_low.get("crowding", 0.0)
    assert G.chance(f_high)[1] > G.chance(f_low)[1]


def test_kinship_holds_conflict_back_under_identical_scarcity():
    c_a, c_b = cell(3, 2), cell(3, 3)
    no_war = {"politics.conflict": 1e-9}
    # Large populations so same-kind neighbours exceed HOLDS[1] and remain separate units
    big = int(G.HOLDS[1])

    _, strangers_env = run_politics({c_a: (big, 0), c_b: (big, 1)}, water=0.05, dry=(c_a, c_b), settings=no_war)
    _, kin_env = run_politics({c_a: (big, 0), c_b: (big, 0)}, water=0.05, dry=(c_a, c_b), settings=no_war)

    f_strangers = first_relation(strangers_env)["factors"]
    f_kin = first_relation(kin_env)["factors"]
    assert f_kin.get("kinship", 0.0) > 0.5
    assert f_strangers.get("kinship", 0.0) == 0.0
    assert G.chance(f_kin)[1] < G.chance(f_strangers)[1]

    # Over multiple seeds, kinship produces strictly fewer wars under identical drought/water stress
    stranger_wars = sum(
        len([e for e in run_politics({c_a: (big, 0), c_b: (big, 1)}, water=0.05, dry=(c_a, c_b), end=2000, seed=s)[0].events
             if "War between" in e["what"]])
        for s in range(10)
    )
    kin_wars = sum(
        len([e for e in run_politics({c_a: (big, 0), c_b: (big, 0)}, water=0.05, dry=(c_a, c_b), end=2000, seed=s)[0].events
             if "War between" in e["what"]])
        for s in range(10)
    )
    assert stranger_wars > kin_wars
    # Plain-language description explicitly names kinship as holding conflict back
    text = " ".join(G.describe(first_relation(kin_env)))
    assert "kin" in text.lower()


# -- (3) Deterministic per seed with no invented names ---------------------------------------------------------------
def _combined_run(seed=7, end=2500, economy=True, politics=True):
    w = world([P.start(P.HUMAN, spread=True), P.start(dict(P.HUMAN, size=0.6), spread=True)])
    if economy is not None:
        w.set_setting("economy.on", economy)
    if politics is not None:
        w.set_setting("politics.on", politics)
    mods = [
        TradeGround(pace=1.0),
        P.Transport(),
        P.Population(),
        *trade.modules(w),
        P.Settlements(),
        *G.modules(w),
    ]
    eng = Engine(w, mods, seed=seed, end=end)
    eng.run()
    return eng, eng.at(end)


def test_deterministic_per_seed_and_no_invented_names():
    eng1, env1 = _combined_run(seed=7)
    eng2, env2 = _combined_run(seed=7)
    _, env_other = _combined_run(seed=19)

    assert eng1.events == eng2.events
    for key in ("routes", "trade", "goods", "polities", "leagues", "relations"):
        assert env1[key] == env2[key], key
    for arr_key in ("culture", "territory", "strife", "people"):
        assert np.array_equal(env1[arr_key], env2[arr_key]), arr_key

    # Different seed produces distinct stochastic state
    assert not np.array_equal(env1["culture"], env_other["culture"])

    # Neutral IDs / names only — no AI-invented place, polity, league, or route names
    assert env1["settlements"]
    for sid, s in env1["settlements"].items():
        assert re.fullmatch(r"settlement_\d+_\d+", sid), sid
        assert re.fullmatch(r"Settlement \d+|Settlement \(yours\)", s["name"]), s["name"]
    for pid, p in env1["polities"].items():
        assert re.fullmatch(r"polity_\d+", pid), pid
        assert re.fullmatch(r"Polity \d+", p["name"]), p["name"]
    for lid, lg in env1["leagues"].items():
        assert re.fullmatch(r"league_\d+", lid), lid
        assert re.fullmatch(r"League \d+", lg["name"]), lg["name"]
    for rid in env1["routes"]:
        assert re.fullmatch(r"route_settlement_\d+_\d+__settlement_\d+_\d+", rid), rid


# -- (4) Off-by-default leaves histories bit-identical ---------------------------------------------------------------
def _assert_states_bit_identical(a, b, path=""):
    if isinstance(a, np.ndarray):
        assert isinstance(b, np.ndarray) and a.dtype == b.dtype and np.array_equal(a, b), path
    elif isinstance(a, Mapping):
        assert isinstance(b, Mapping) and set(a.keys()) == set(b.keys()), path
        for k in a:
            _assert_states_bit_identical(a[k], b[k], f"{path}.{k}" if path else str(k))
    elif isinstance(a, (list, tuple)):
        assert type(a) is type(b) and len(a) == len(b), path
        for i, (xa, xb) in enumerate(zip(a, b)):
            _assert_states_bit_identical(xa, xb, f"{path}[{i}]")
    else:
        assert a == b, path


def test_off_by_default_leaves_histories_bit_identical():
    default_world = wb.World()
    assert trade.modules(default_world) == []
    assert G.modules(default_world) == []

    # Baseline engine without trade or politics modules at all
    w_base = world([P.start(P.HUMAN, spread=True)])
    base_eng = Engine(w_base, [TradeGround(), P.Transport(), P.Population(), P.Settlements()], seed=4, end=2000)
    base_eng.run()
    base_env = base_eng.at(2000)

    # Engine with trade.modules(w) and politics.modules(w) included, settings untouched (off by default)
    w_default = world([P.start(P.HUMAN, spread=True)])
    default_eng = Engine(
        w_default,
        [TradeGround(), P.Transport(), P.Population(), *trade.modules(w_default), P.Settlements(), *G.modules(w_default)],
        seed=4,
        end=2000,
    )
    default_eng.run()
    default_env = default_eng.at(2000)

    # Engine with economy.on=False and politics.on=False explicitly
    w_false = world([P.start(P.HUMAN, spread=True)])
    w_false.set_setting("economy.on", False)
    w_false.set_setting("politics.on", False)
    false_eng = Engine(
        w_false,
        [TradeGround(), P.Transport(), P.Population(), *trade.modules(w_false), P.Settlements(), *G.modules(w_false)],
        seed=4,
        end=2000,
    )
    false_eng.run()
    false_env = false_eng.at(2000)

    assert base_eng.events == default_eng.events == false_eng.events
    _assert_states_bit_identical(base_env, default_env)
    _assert_states_bit_identical(base_env, false_env)

    forbidden = {"routes", "trade", "goods", "culture", "territory", "polities", "leagues", "relations", "strife", "politics_memory"}
    assert not (forbidden & set(default_env.keys()))
    assert not any(e["module"] in ("economy", "politics") for e in default_eng.events)
