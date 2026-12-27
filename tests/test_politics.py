"""politics.py with every cause set by hand on the made-up planet of test_peoples.py, then with the real peoples."""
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
import politics as G
import tech
import worldbuilding as wb
from engine import Engine, Environment, Module
from test_peoples import H, W, Planet, cell, land_and_river, world

A, B, C = cell(3, 2), cell(3, 3), cell(3, 4)
ONE, TWO, THREE = "settlement_1_1", "settlement_2_1", "settlement_3_1"


class Flat(Planet):
    """test_peoples' planet with cells 200 km wide, so that neighbours are within a week's walk."""

    def start(self, state, rng):
        super().start(state, rng)
        state["grid"] = dict(state["grid"], km_x=[200.] * H, km_y=[200.] * H)
        for name, value in self.change.get("set", {}).items():
            state[name] = value


class Still(Module):
    """Peoples who stay as they are put: at = {cell: (heads, kind)}. `dry` cells had a drought every century."""
    name = "population"
    needs = ("environment", "transport")
    step_years = 100
    reads = ("grid",)
    writes = ("people", "band", "farming", "shock", "shock_year", "groups")

    def __init__(self, at, dry=(), thinning=()):
        self.at, self.dry, self.thinning = at, dry, thinning

    def start(self, state, rng):
        n = 1 + max(k for _, k in self.at.values())
        people = np.zeros((n, H, W))
        for c, (heads, k) in self.at.items():
            people[k].flat[c] = heads
        state["people"], state["band"] = people, (people > 0) * 1
        state["farming"] = (people > 0) * 2
        state["shock"], state["shock_year"] = np.zeros((n, H, W), int), np.zeros((n, H, W), int)
        state["groups"] = {f"people_{k + 1}": {"n": k + 1, "kind": k, "species": f"Kind {k + 1}", "body": dict(P.HUMAN)}
                           for k in range(n)}

    def step(self, state, years, rng):
        for c in self.dry:
            state["shock"].reshape(len(state["shock"]), -1)[:, c] = 1
            state["shock_year"].reshape(len(state["shock"]), -1)[:, c] = state.year
        for c in self.thinning:
            state["people"].reshape(len(state["people"]), -1)[:, c] *= .7


class Places(Module):
    name = "settlements"
    needs = ("environment", "population")
    reads = ("people",)
    writes = ("settlements",)

    def __init__(self, at):
        self.at = at

    def start(self, state, rng):
        state["settlements"] = {f"settlement_{i + 1}_1": {"n": i + 1, "name": f"Settlement {i + 1}", "cell": c,
                                                              "kind": k, "people": heads, "left": None}
                                for i, (c, (heads, k)) in enumerate(self.at.items())}


class Routes(Module):
    name = "economy"
    writes = ("routes",)

    def start(self, state, rng):
        state["routes"] = {"r": {"a": ONE, "b": TWO, "traffic": 100., "open": True}}


def run(at=None, end=2000, seed=2, dry=(), thinning=(), extra=(), settings=(), **change):
    at = at or {A: (20000, 0), B: (20000, 0)}
    w = wb.World()
    w.set_setting("politics.on", True)
    for k, v in dict(settings).items():
        w.set_setting(k, v)
    eng = Engine(w, [Flat(**change), P.Transport(), Still(at, dry, thinning), Places(at), *extra, *G.modules(w)],
                 seed=seed, end=end)
    eng.run()
    return eng, eng.at(end)


def said(eng, words):
    return [e for e in eng.events if words in e["what"]]


def seeds(words, n=12, **kw):
    """How often something happens over n seeds."""
    return sum(len(said(run(seed=s, **kw)[0], words)) for s in range(n))


def relation(**kw):
    """The first factors between two neighbours that are not joined (they are of different kinds)."""
    at = kw.pop("at", {A: (30000, 0), B: (30000, 1)})
    settings = {"politics.conflict": 1e-9, **kw.pop("settings", {})}     # measure the tension, start no war
    rel = run(at, end=100, settings=settings, **kw)[1]["relations"]
    return next(iter(rel.values()), {}).get("factors", {}) if rel else {}


@pytest.fixture(scope="module")
def strain():
    """Two kinds side by side in dry, drought-struck land."""
    return run({A: (30000, 0), B: (30000, 1)}, end=4000, dry=(A, B), set={"water": np.full((H, W), .05)})


def test_off_unless_switched_on():
    assert G.modules(wb.World()) == []


def test_each_cause_raises_and_each_tie_lowers_the_chance():
    base = {"drought": .5, "water": .5}
    score, p = G.chance(base)
    assert G.chance({})[1] == 0 and 0 < p < G.WAR
    for k in G.RAISE:
        assert G.chance(dict(base, **{k: 1.}))[0] > score, k
    for k in G.LOWER:
        assert G.chance(dict(base, **{k: 1.}))[0] < score and G.chance(dict(base, **{k: 1.}))[1] < p, k
    # kind is not a cause: with nothing to quarrel over, different peoples do not fight
    assert not said(run({A: (20000, 0), B: (20000, 1)}, end=4000)[0], "War between")


def test_causes_come_from_the_world_one_at_a_time():
    dry = np.full((H, W), .05)
    assert relation(set={"water": dry})["water"] > .5
    assert .4 < relation(dry=(A, B))["drought"] <= relation(dry=(A, B), set={"water": np.zeros((H, W))})["drought"] == 1
    assert relation(thinning=(A, B))["hunger"] > .5
    ten = relation(at={A: (60000, 0), B: (6000, 1)})["strong beside weak"]          # by ratios: 100 to 1 is more again
    assert .5 < ten < relation(at={A: (600000, 0), B: (6000, 1)})["strong beside weak"] < 1
    coast = {A: (30000, 0), cell(3, 1): (30000, 1)}             # column 1 is on the sea, column 2 is not
    assert relation(at=coast)["blocked routes"] == 1
    rough = np.where(np.arange(W) < 16, 3., 1.) * np.ones((H, W))
    assert relation(set={"pace": rough, "water": dry})["hard ground"] == 1
    same = relation(at={A: (2e6, 0), B: (2e6, 0)}, set={"water": dry})
    assert same["kinship"] > relation(set={"water": dry}).get("kinship", 0) == 0


def test_trade_is_read_if_there_and_lowers_tension():
    dry = {"water": np.full((H, W), .05)}
    with_ = relation(extra=[Routes()], set=dry)
    assert with_["trade"] == 1 and G.chance(with_)[1] < G.chance(relation(set=dry))[1]


def test_drought_brings_war_and_most_tension_ends_without_it(strain):
    eng, env = strain
    wars, peace = said(eng, "War between"), said(eng, "made a treaty")
    assert wars and len(peace) + len(wars) < 40 and len(wars) < 4000 / G.STEP / 2
    because = {c["factor"]: c for c in wars[0]["because"]}
    assert G.WORDS["drought"] in because and because["people lost"]["value"] > 0 and because["people fled"]["value"] > 0
    assert any(c["role"] == "held back" for e in peace + wars for c in e["because"])
    assert eng.trace(wars[0]["id"])
    calm = run({A: (30000, 0), B: (30000, 1)}, end=4000)[0]
    assert not said(calm, "War between")
    assert seeds("War between", at={A: (30000, 0), B: (30000, 1)}, dry=(A, B),
                 settings={"politics.conflict": 0}) == 0


def test_war_harms_the_border():
    eng, env = run({A: (30000, 0), B: (30000, 1)}, end=100, set={"water": np.full((H, W), .05)},
                   dry=(A, B), settings={"politics.conflict": 100.})
    lost, killed, fled = env["strife"]
    assert said(eng, "War between") and 0 < killed.flat[A] < fled.flat[A] < lost.flat[A] < .1


def test_no_people_is_warlike_until_the_user_says_so():
    kw = dict(at={A: (30000, 0), B: (30000, 1)}, set={"water": np.full((H, W), .2)}, end=1000)
    assert seeds("War between", **kw, settings={"politics.warlike": {"Kind 1": 8.}}) > 2 * seeds("War between", **kw)


def test_neighbours_join_when_it_pays_and_reach_sets_the_border():
    eng, env = run()
    realm = G.summary(env)["polities"]
    assert realm[0]["name"] == "Polity 1" and sorted(realm[0]["settlements"]) == [ONE, TWO] and realm[0]["km2"] > 0
    assert env["territory"].flat[A] == env["territory"].flat[B] == 1
    assert said(eng, "was formed")[0]["because"]
    far = run({A: (20000, 0), cell(3, 9): (20000, 0)})[1]                 # over the sea, far off
    assert not far["polities"] and far["territory"].flat[A] < 0


def test_too_large_splits():
    big = G.HOLDS[1]
    eng, env = run(end=1000)
    eng.edit(500, "polities", "polity_9", {"settlements": [ONE, TWO]})
    assert "polity_9" in eng.at(600)["polities"] and G.summary(eng.at(600))["polities"][0]["km2"] > 0
    assert not run({A: (big, 0), B: (big, 0)}, end=1000)[1]["polities"]      # more than one rule can hold


def test_culture_drifts_apart_and_contact_brings_it_together():
    apart = {A: (20000, 0), cell(3, 9): (20000, 0)}
    near = {A: (20000, 0), B: (20000, 0)}
    gap = lambda env, a, b: np.linalg.norm(env["culture"].reshape(3, -1)[:, a] - env["culture"].reshape(3, -1)[:, b])
    far = np.mean([gap(run(apart, end=3000, seed=s)[1], A, cell(3, 9)) for s in range(8)])
    close = np.mean([gap(run(near, end=3000, seed=s)[1], A, B) for s in range(8)])
    assert close < far / 2


def test_leagues_form_against_a_threat_and_end_with_it():
    mine = lambda sid: {"settlements": [sid], "name": sid}
    eng = run({A: (5000, 0), B: (90000, 1), C: (5000, 2)}, end=1500, settings={"politics.conflict": 0})[0]
    for pid, sid in (("small", ONE), ("big", TWO), ("other", THREE)):
        eng.edit(0, "polities", pid, mine(sid))
    lg = next(iter(eng.at(1500)["leagues"].values()))
    assert lg["reason"] == "threat" and lg["against"] == "big" and sorted(lg["members"]) == ["other", "small"]
    eng.edit(1400, "polities", "big", None)
    assert not eng.at(1500)["leagues"] and said(eng, "ended")


def test_the_user_can_decide_a_pair_and_take_things_away():
    at = {A: (30000, 0), B: (30000, 1)}
    dry = {"water": np.full((H, W), .05)}
    eng, env = run(at, dry=(A, B), set=dry, settings={"politics.conflict": 100.})
    assert said(eng, "War between")
    key = f"{ONE}|{TWO}"
    eng.edit(0, "relations", key, {"a": ONE, "b": TWO, "force": "peace"})
    assert not said(eng, "War between")
    calm, _ = run(at, end=1000)
    calm.edit(500, "relations", f"{ONE}|{TWO}", {"a": ONE, "b": TWO, "force": "war"})
    assert said(calm, "War between") and "Chance of war" in G.why_not(calm, 1000, ONE, TWO)[0]
    eng, env = run()
    pid = next(iter(env["polities"]))
    eng.edit(2000, "polities", pid, None)
    assert pid not in eng.at(2000)["polities"]


def test_same_seed_same_history_and_seeds_vary(strain):
    kw = dict(at={A: (30000, 0), B: (30000, 1)}, dry=(A, B), end=4000, set={"water": np.full((H, W), .05)})
    again = run(**kw)
    assert again[0].events == strain[0].events and np.array_equal(again[1]["culture"], strain[1]["culture"])
    assert [e["year"] for e in said(run(seed=5, **kw)[0], "War")] != [e["year"] for e in said(strain[0], "War")]
    saved = wb.World(strain[0].world.dumps())
    assert saved.data["settings"]["politics.on"] is True


def real(on, seed=2, end=3000, **settings):
    w = world([P.start(P.HUMAN, spread=True), P.start(dict(P.HUMAN, size=.6), spread=True)])
    w.set_setting("politics.on", on)
    eng = Engine(w, [Planet(), P.Transport(), P.Population(), P.Settlements(), *G.modules(w)], seed=seed, end=end)
    eng.run()
    return eng, eng.at(end)


def test_with_the_real_peoples_and_off_changes_nothing():
    off, on = real(False), real(True)
    # off leaves nothing behind; on, its wars and unrest reach the people (peoples.py reads "strife")
    assert "polities" not in off[1] and not any(e["module"] == "politics" for e in off[0].events)
    assert off[0].events == real(False)[0].events
    assert any(e["module"] == "politics" for e in on[0].events)


def test_nobody_at_all():
    w = wb.World()
    w.set_setting("politics.on", True)
    eng = Engine(w, [Planet(), P.Transport(), P.Population(), P.Settlements(), *G.modules(w)], end=200)
    assert eng.at(200)["polities"] == {} and eng.at(200)["relations"] == {}


def test_sample_earth():
    app, faults = gm.App(), gm.earth_faults()
    app.load({"sample": "earth"})
    app.make_world(dict(top=90, bottom=-90, projection="equirectangular", warming=0, tilt=23.4, wrap=True))
    w, sim, elev, flows = app.scenes[app.tectonics({"faults": faults, "islands": False})["scene"]]
    scene = (w, sim, elev, flows, gm.Tectonics(w), faults)
    made = {}
    Environment(scene).start(made, None)

    class Made(Environment):
        def start(self, state, rng):
            for name in self.writes:
                state[name] = made[name]

    spent, step = [0.], G.Politics.step

    def timed(self, *a):
        began = time.perf_counter()
        step(self, *a)
        spent[0] += time.perf_counter() - began

    saved = wb.World()
    saved.set_setting("population.peoples", [P.start(P.HUMAN, spread=True)])
    for on in ("technology.on", "politics.on"):
        saved.set_setting(on, True)
    G.Politics.step = timed
    try:
        eng = Engine(saved, [Made(scene), P.Transport(), P.Population(), *tech.modules(saved), P.Settlements(),
                             *G.modules(saved)], seed=1)
        eng.run()
    finally:
        G.Politics.step = step
    for year in (500, 2000, 5000):
        got = G.summary(eng.at(year))["polities"]
        print(f"\nyear {year}: {len(got)} polities, largest {max(p['km2'] for p in got) / 1e6:.2f} M km2")
    print(f"politics took {spent[0]:.2f} s")
    assert spent[0] < 1 and len(got) > 5 and max(p["km2"] for p in got) < 2e7


def test_peoples_of_the_sea_have_neighbours_too():
    share = np.where(land_and_river()[0], 0., .2)
    kind = dict(P.HUMAN, name="Swimmer", movement="swim", native=True, temp=None, size=.5, warm=False)

    class Sea(Flat):
        def start(self, state, rng):
            super().start(state, rng)
            state["gathered_share"] = share
            state["food_note"] = {"reason": None, "feeds": "Only its own.", "changes": []}

    w = world([P.start(kind, spread=True)])
    w.set_setting("politics.on", True)
    eng = Engine(w, [Sea(), P.Transport(), P.Population(), P.Settlements(), *G.modules(w)], seed=2, end=3000)
    env = eng.at(3000)
    assert env["polities"] and not env["territory"][env["land"]].any()


# -- states of the sea, of herders and of rich shores (peoples.py "surplus") -------------------------------------------
class Iced(Module):
    """A climate as steady as `steady` for the settlements that judge it (peoples.IceSettlements)."""
    name = "ice"
    writes = ("ice",)

    def __init__(self, steady):
        self.steady = steady

    def start(self, state, rng):
        state["ice"] = {"now": {"steady": self.steady}}


class Water(Flat):
    """Flat, under water except column 0, with fishing grounds `fish` in all of it."""

    def __init__(self, fish, **change):
        super().__init__(**change)
        self.fish = fish

    def start(self, state, rng):
        super().start(state, rng)
        land = np.zeros((H, W), bool)
        land[:, 0] = land[4, :] = True
        state["land"], state["walkable"] = land, land.copy()
        state["pace"] = np.where(land, 1., np.inf)
        state["resources"] = {"fish": np.where(land, 0., self.fish)}


class Keyed(P.Transport):
    """IceSettlements asks which sea level and ice the ways are of."""

    def start(self, state, rng):
        super().start(state, rng)
        state["links"] = dict(state["links"], key=0)


SWIMMER = dict(P.HUMAN, name="Swimmer", movement="swim", native=True, temp=None, size=1.7)


def sea(fish, seed, steady=1., end=5000):
    w = world([P.start(SWIMMER, spread=True)])
    w.set_setting("politics.on", True)
    eng = Engine(w, [Water(fish), Iced(steady), Keyed(), P.Population(), P.IceSettlements(), *P.ice_follows(G.modules(w))],
                 seed=seed, end=end)
    eng.run()
    return eng, eng.at(end)


def formed(eng):
    return said(eng, "was formed")


def test_a_rich_sea_forms_states_on_the_water_and_a_thin_one_none():
    rich = [sea(.7, s) for s in range(3)]
    assert sum(bool(formed(e)) for e, _ in rich) >= 2
    eng, env = max(rich, key=lambda r: len(r[1]["polities"]))
    assert (env["territory"][~env["land"]] > 0).any() and not env["territory"][env["land"]].any()
    assert any("tend beds" in e["what"] or "herd fish" in e["what"] for e in eng.events)
    poor, env = sea(.03, 0)
    assert not formed(poor) and not env["polities"] and G.why_none(env).startswith("No states")


def towns_of(kind, mode, crop, steady, year, **kept):
    """One settlement judged by IceSettlements: (surplus, ripe)."""
    class Now(dict):
        pass
    state = Now(temperature=np.full((H, W), 18.), planet={})
    state.year = year
    t = dict(kept)
    P.IceSettlements()._surplus(state, t, 0, mode, crop, P.medium(kind), steady, kind.get("fish", 0.))
    return t


def test_ripe_follows_from_what_can_be_kept_not_from_fields():
    for mode, crop, where, name in ((2, 1., P.HUMAN, "grain"), (2, 1., SWIMMER, "beds")):
        t = towns_of(where, mode, crop, True, 0)
        assert (t["surplus"], t["ripe"]) == (name, True)
    young = towns_of(P.HUMAN, 1, 0., True, 100)
    old = towns_of(P.HUMAN, 1, 0., True, 100 + P.DOMESTICATE, kept_since=100)
    assert (young["surplus"], young["ripe"], old["ripe"]) == ("herds", False, True)
    # a rich catch is dried on land; under water it cannot be
    assert towns_of(dict(P.HUMAN, fish=.35), 0, 0., True, 9000, kept_since=0)["surplus"] == "catch"
    assert towns_of(dict(SWIMMER, fish=.35), 0, 0., True, 9000, kept_since=0)["surplus"] is None
    # an ice age camp stores nothing, whatever it lives by
    for mode in (0, 1, 2):
        assert towns_of(dict(P.HUMAN, fish=.35), mode, 1., False, 9000, kept_since=0)["ripe"] is False


def test_herders_can_form_a_state_and_hold_the_water_off_their_harbours():
    class Herded(Still):
        def start(self, state, rng):
            super().start(state, rng)
            state["farming"] = (state["people"] > 0) * 1

    class Kept(Places):
        def start(self, state, rng):
            super().start(state, rng)
            state["settlements"] = {k: dict(t, surplus="herds", ripe=True) for k, t in state["settlements"].items()}

    w = wb.World()
    w.set_setting("politics.on", True)
    at = {cell(3, 1): (20000, 0), cell(3, 2): (20000, 0)}               # column 1 is a coast
    eng = Engine(w, [Flat(), P.Transport(), Herded(at), Kept(at), *G.modules(w)], seed=2, end=2000)
    eng.run()
    realm = formed(eng)
    assert realm
    env = eng.at(realm[0]["year"])
    assert env["territory"].flat[cell(3, 1)] > 0 and (env["waters"] & ~env["land"]).any()
    assert not env["waters"][env["land"]].any() and (env["territory"][env["waters"]] > 0).all()
