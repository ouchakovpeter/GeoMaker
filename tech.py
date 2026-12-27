"""Technology as functions, not ages: what a people can do, with whatever their own ground has.

A function (cut, hold things, build, high heat, move goods, store energy, make power, seal a shelter, count and record)
is reached by a "way": it needs some material or energy with the right properties, other functions first, enough
know-how in those, enough free workers, and either luck in finding it or contact with those who have it.

Know-how is kept for every function and place. It grows with the specialists who practise the function there and in the
places they are in touch with, and fades when too few do: skills need a large enough group of learners to be passed on
(Henrich 2004, American Antiquity 69:197), and more people make more discoveries (Kremer 1993, Quarterly Journal of
Economics 108:681). Records make it last longer. The sizes are assumptions of this model. There is no order of ages: a way is open as
soon as its own needs are met. Ways are lost again when the material runs out or too few can be spared to keep them.

    mods = [Environment(scene), Transport(), Population(), *modules(world), Settlements()]
    now["tools"]        (functions, h, w)  0 none, else 1 + the number of the way in WAYS
    now["tool_food"], now["tool_reach"], now["tool_town"]   (h, w) 1 = no better than the first tools
    now["knowhow"]      (functions, h, w) worker-years of practice still remembered
    now["found"][way]   {"year", "cell", "with"}
    why(eng, year, cell, "cut"), why_not(eng, year, cell, "power")

The user changes a place with eng.edit(year, "tools", str(cell), [one number a function]) and holds it with eng.lock.
Every threshold not given a source is an assumption of this model.

Known gaps, from Sample Earth (the two citations above were checked for details and main claim, not re-read in full):
furnaces and poured copper come early whatever the headcount. Luck alone moves a date by 1,300 to 2,800 years between
seeds. Iron, writing and engines come early mostly because peoples.py has too many people early on.
"""
import numpy as np

from engine import Module
from resources_sim import (FUNCTIONS, READY, Emissions, Resources, _because, _ease, gather, heads, neighbours)

NAMES = dict(zip(FUNCTIONS, ("cutting", "holding things", "building", "high heat", "moving goods", "storing energy",
                             "making power", "sealing a shelter", "counting and recording")))
# The one speed of learning, the same on every world: free-worker-years it takes to hit on a way with no other function
# under it, ten times as many for each step of others it stands on. A way one step up also needs this much know-how in
# each function under it, ten times as much for each further step. An assumption, not fitted to any history.
TRY = 1e6
MEMORY = (1., 3., 10.)  # times FORGET years that know-how lasts: nothing written down, tallies, writing (assumption)
SPREAD = 1.             # km a year, as peoples.SPREAD (Ammerman & Cavalli-Sforza 1971)
FORGET = 200.           # years a way lasts on average once it can no longer be kept up (Henrich 2004 for how it is lost)
PRESENT = .1            # a thing counts as there when a cell or its neighbour has this much in reach, of 1
PREFER = .5             # how much a way that burns nothing gains when the user asks to avoid burning


def ice_hardness(T):
    """Water ice on the Mohs scale: about 1.5 at 0 °C, 4 at -44 °C and 6 at -78 °C, as hard as feldspar."""
    return np.interp(T, [-180., -78., -44., 0.], [6.5, 6., 4., 1.5])


def _way(id, fn, name, q, uses=None, needs=(), workers=0., heat=0., env=None, burns=False, level=0., also=None, hard=0):
    """uses(substance) -> which things will do (None: no material needed). needs: ((function, how good), ...).
    level: the heat in °C that a way of the function "heat" reaches. also: a second thing that must be in reach.
    hard: further steps of difficulty beyond what its needs give."""
    return {"id": id, "fn": fn, "name": name, "q": q, "uses": uses, "needs": dict(needs), "workers": workers,
            "heat": heat, "env": env, "burns": burns, "level": level, "also": also, "hard": hard}


def _tag(*tags):
    return lambda s: bool(set(tags) & set(s["tags"]))


def _fuel(s):
    return s["burns"] >= 5


def _hot_fuel(s):
    return s["burns"] >= 14                             # charred, it can take a furnace past 1200 °C


def _metal(s):
    return s["metal"] is not None


def _edge_metal(s):
    return s["metal"] is not None and s["metal"][0] >= 2.8


def _solid(s):
    return "rock" in s["tags"]


def _pressure(s):
    """Holds steam or burning gas: a metal (or the user's like) that is hard and stays stiff well above a fire's heat."""
    return s["metal"] is not None and s["metal"][0] >= 4 and s["metal"][2] >= 1300


def _shaped(s):
    return s["metal"] is not None and s["metal"][0] >= 3


WAYS = [
    _way("stone_edge", "cut", "edges broken from {}", 1.,
         lambda s: (s["hardness"] or 0) >= 5.5 and not s["metal"] and not s["soluble"] and "ice" not in s["tags"]
         and s["key"] != "silica"),                             # loose sand breaks into nothing
    _way("ice_edge", "cut", "edges ground from deep-cold {}", .9, _tag("ice"), env="deep_cold"),
    _way("soft_edge", "cut", "points and scrapers of {}", .5, _tag("frame", "hide")),
    _way("cold_metal", "cut", "blades hammered cold from {}", 1.2,
         lambda s: s["key"] in READY and _edge_metal(s), workers=5),
    _way("cast_metal", "cut", "tools poured and shaped from {}", 0., _edge_metal, [("hold", .5), ("heat", 1.8)], 20, heat=1),
    # freed but never molten: it cannot be poured, only hammered hot again and again, which is harder to learn
    _way("forged_metal", "cut", "tools hammered hot from {}", 0., _edge_metal, [("cut", .9), ("heat", 1.8)], 100, heat=1, hard=1),
    _way("fibre_vessel", "hold", "vessels and bags of {}", .7, _tag("fibre", "hide")),
    _way("carved_vessel", "hold", "vessels carved from {}", .6,
         lambda s: _solid(s) and (s["hardness"] or 9) <= 3 and not s["soluble"]),
    _way("fired_vessel", "hold", "vessels fired from {}", 1.3, _tag("bake"), [("heat", 1.)], 5, heat=600),
    _way("cast_vessel", "hold", "vessels cast from melted {}", 1.6,
         lambda s: "casts" in s["tags"] or _metal(s), [("heat", 1.8)], 20, heat=1),
    _way("heaped_walls", "build", "walls heaped and stacked from {}", 1., _solid),
    _way("frames", "build", "frames of {}", 1., _tag("frame")),
    _way("cut_walls", "build", "walls of {} cut to fit", 1.5, _solid, [("cut", .9)], 20),
    _way("baked_walls", "build", "walls of baked {}", 1.7, _tag("bake"), [("heat", 1.)], 50, heat=600),
    _way("open_fire", "heat", "open fires of {}", 1., _fuel, env="air_burns", burns=True, level=700.),
    _way("furnace", "heat", "closed furnaces with forced air, fed with {}", 2., _hot_fuel, [("hold", .6), ("build", 1.)], 10,
         env="air_burns", burns=True, level=1250.),
    _way("molten_rock", "heat", "crucibles dipped in molten rock, lined with {}", 1.8,
         lambda s: (s["melting_point"] or 0) >= 1300 or "vessel" in s["tags"] and _solid(s), workers=5,
         env="lava", level=1150.),
    _way("mirrors", "heat", "sunlight gathered by mirrors", 2., _tag("sun"), [("hold", .6), ("cut", .9)], 20, level=1100.),
    _way("power_heat", "heat", "heat made with power", 3., None, [("power", 1.8)], 1000, level=2000.),
    _way("sledges", "move", "loads dragged on sledges of {}", 1.2, _tag("frame", "hide", "ice")),
    _way("hulls", "move", "hollow hulls on the water and other liquid", 1.5, None, [("hold", .6), ("cut", .9)], 10,
         env="shore"),
    _way("rolling", "move", "rolling carriers of {}", 1.5, _tag("frame", "rock"), [("cut", 1.2), ("build", 1.)], 50,
         env="land"),
    _way("engine_carriers", "move", "engines that carry loads", 3., None, [("power", 1.8), ("cut", 1.6)], 2000),
    _way("fuel_store", "store", "stores of {} laid by", 1., _fuel, [("hold", .6)], 2),
    _way("warm_stone", "store", "heat held in {}", .8, _solid, [("build", 1.)], 2),
    _way("raised_water", "store", "liquid raised behind walls", 1.2, None, [("build", 1.5)], 200, env="river"),
    _way("cells", "store", "charge held between two metals such as {}", 2., _metal,
         [("record", 2.), ("hold", 1.3), ("heat", 2.)], 2000, heat=1),
    _way("flow_wheels", "power", "wheels turned by flowing liquid, built with {}", 1.2, _tag("frame", "rock"),
         [("cut", 1.2), ("build", 1.)], 50, env="river"),
    _way("wind_wheels", "power", "wheels and sails turned by wind, of {}", 1.1, _tag("frame", "fibre", "hide"),
         [("cut", 1.2), ("build", 1.)], 50, env="wind"),
    _way("fire_engines", "power", "engines driven by burning {}", 2., _fuel,
         [("heat", 2.), ("cut", 1.7), ("record", 1.)], 2000, env="air_burns", burns=True, also=_pressure),
    _way("ground_engines", "power", "engines driven by hot ground", 1.8, _tag("groundheat"),
         [("cut", 1.7), ("hold", 1.3), ("record", 1.)], 1000, also=_pressure),
    _way("cold_engines", "power", "engines working between the air and {}", 1.6,
         lambda s: s["key"] in ("nitrogenice", "dryice"), [("cut", 1.6), ("hold", 1.3), ("record", 1.)], 1000,
         also=_shaped),                                                 # cold gas: copper will hold it
    _way("sun_cells", "power", "power straight from sunlight, with {}", 2.4,
         lambda s: s["key"] in ("silica", "regolith", "acidsilica"),
         [("power", 1.8), ("heat", 3.), ("record", 2.)], 20000),
    _way("split_atoms", "power", "power from splitting {}", 2.5, lambda s: s["key"] in ("uranium", "thorium"),
         [("power", 1.8), ("cut", 1.7), ("record", 2.)], 20000, also=_pressure),
    _way("sealed_walls", "seal", "walls made tight with {}", 1., _tag("sealant", "hide", "ice"), [("build", 1.)], 0),
    _way("sealed_rooms", "seal", "airtight rooms of {}", 2., lambda s: _metal(s) or "casts" in s["tags"],
         [("heat", 2.), ("build", 1.5)], 100, heat=1),
    _way("tallies", "record", "marks and tallies on {}", 1., lambda s: _solid(s) or "frame" in s["tags"],
         [("hold", .5)], 200),
    _way("writing", "record", "written records", 2., None, [("record", 1.)], 2000),
]
IDS = [w["id"] for w in WAYS]
_FN = np.array([FUNCTIONS.index(w["fn"]) for w in WAYS])


def _metal_quality(s):
    return 1 + s["metal"][0] / 5            # copper 1.6, iron 1.8, a harder metal of the user's more


def _least(w):
    """How good a way is at the least: what another way's needs are measured against. Metal goes by what it is made of."""
    return w["q"] or (1.8 if w["id"] == "forged_metal" else 1.6)


def _depth():
    """How many functions deep each way stands, by the shallowest ways that satisfy its needs."""
    depth = [None if w["needs"] else w["hard"] for w in WAYS]
    for _ in WAYS:
        for n, w in enumerate(WAYS):
            under = []
            for fn, q in w["needs"].items():
                have = [depth[m] for m, o in enumerate(WAYS) if o["fn"] == fn and depth[m] is not None and _least(o) >= q]
                under.append(min(have) if have else None)
            if w["needs"] and all(d is not None for d in under):
                depth[n] = 1 + max(under) + w["hard"]
    return [4 if d is None else d for d in depth]


DEPTH = _depth()
# the first tools: nothing under them and nobody set aside for them, so every people has them where the ground allows
FIRST = [not w["needs"] and not w["workers"] for w in WAYS]
_Q = np.array([0.] + [_least(w) for w in WAYS])           # 0 in "tools" is none
_BURNS = np.array([False] + [w["burns"] for w in WAYS])


def knowhow_needed(n):
    """Worker-years of know-how that way number n needs in each function under it."""
    return TRY * 10. ** (DEPTH[n] - 1) if WAYS[n]["needs"] else 0.


def quality(tools):
    """(functions, h, w): how good what is held is, 0 none."""
    return _Q[np.asarray(tools, int)]


def burning(tools):
    """(h, w): where power comes from burning."""
    return _BURNS[np.asarray(tools[FUNCTIONS.index("power")], int)]


def modules(world, extra=None, custom=()):
    """The modules to add to an Engine for what this world has switched on; none unless "technology.on" or
    "emissions.on" is True. extra, custom: see resources_sim.Resources."""
    settings = world.data["settings"]
    tech, gas = settings.get("technology.on") is True, settings.get("emissions.on") is True
    if not (tech or gas):
        return []
    resources = Resources(extra, custom)
    return [resources, Technology(resources)] + ([Emissions()] if gas else [])


class Technology(Module):
    name = "technology"
    needs = ("environment", "population", "resources")
    step_years = 100
    reads = ("grid", "planet", "land", "temperature", "coldest", "warmest", "river_flow", "links", "people", "farming",
             "groups", "substances", "stocks", "resources")
    writes = ("tools", "knowhow", "tool_food", "tool_reach", "tool_town", "found")
    shares = ("found",)
    # avoid_burning: power that burns nothing is taken up first where it can be
    settings = {"avoid_burning": False}

    def __init__(self, resources):
        """resources: the Resources module, for where each thing lies."""
        self.resources = resources

    def start(self, state, rng):
        g, p = state["grid"], dict(state["planet"] or {})
        h, w = g["h"], g["w"]
        cells = h * w
        self.subs = list(state["substances"].values())
        self.keys = list(state["substances"])
        ref = self.setup(state)
        self.table, self.kept = ref["table"], ref
        ref["ease"] = np.array([_ease(s) for s in self.subs])
        ref["uses"] = [None if w["uses"] is None else self.usable(w) for w in WAYS]
        ref["also"] = [[m for m, s in enumerate(self.subs) if w["also"] and w["also"](s)] for w in WAYS]
        state["tools"] = np.zeros((len(FUNCTIONS), h, w), np.int8)
        state["tool_food"], state["tool_reach"], state["tool_town"] = np.ones((h, w)), np.ones((h, w)), np.ones((h, w))
        state["found"] = {}
        H, _, free = heads(state)
        tools = np.zeros((len(FUNCTIONS), cells), np.int8)
        known = np.zeros((len(FUNCTIONS), cells))
        for _ in range(2):
            open_, q, _ = self.open_ways(state, tools, free, known)
            for n in np.flatnonzero(FIRST):
                f = _FN[n]
                take = open_[n] & (H > 0) & (q[n] > _Q_of(tools[f], q))
                tools[f][take] = n + 1
        state["tools"] = tools.reshape(len(FUNCTIONS), h, w)
        known = self.practise(tools, free, known, np.inf)          # they have done this for longer than anyone recalls
        state["knowhow"] = known.reshape(len(FUNCTIONS), h, w).astype(np.float32)
        _, _, made = self.open_ways(state, tools, free, known)
        for n in np.unique(tools[tools > 0]).astype(int) - 1:       # what they came with
            c = int(np.flatnonzero(tools[_FN[n]] == n + 1)[0])
            state["found"][WAYS[n]["id"]] = self.first(state.year, c, int(made[n][c]))

    def first(self, year, cell, m):
        return {"year": year, "cell": cell, "with": self.subs[m]["name"] if m >= 0 else None,
                "sure": self.subs[m]["sure"] if m >= 0 else "possible"}

    def setup(self, state):
        g, p = state["grid"], dict(state["planet"] or {})
        h, w = g["h"], g["w"]
        T = np.asarray(state["temperature"], float).ravel()
        land = np.asarray(state["land"], bool)
        wet = np.pad(~land, 1, mode="wrap")
        liquid = p.get("liquid", "water")
        flowing = liquid not in ("none", "lava") and p.get("liquid_present", True)
        coast = (land & (wet[:-2, 1:-1] | wet[2:, 1:-1] | wet[1:-1, :-2] | wet[1:-1, 2:])).ravel()
        shore = coast & flowing
        river = np.asarray(state["river_flow"], float).ravel() >= 50
        table = neighbours(state["links"], h * w)
        self.amounts = self.resources.amount * self.resources.access
        warmest = np.asarray(state["warmest"], float).ravel()
        oxygen = p.get("atmosphere", "oxygen") == "oxygen" and p.get("pressure", 1.) >= .1
        oxidiser = np.zeros(h * w, bool)
        for n, s in enumerate(self.subs):
            if "oxidiser" in s["tags"]:
                oxidiser |= self.amounts[n] > PRESENT
        lava = (coast | river) & (liquid == "lava")          # walking links stop at the shore, so the map says who is beside it
        env = {"deep_cold": warmest < -44, "air_burns": np.ones(h * w, bool) if oxygen else oxidiser,
               "lava": lava, "shore": shore | river & flowing, "river": river & (flowing | (liquid == "lava")),
               "wind": np.full(h * w, p.get("pressure", 1.) >= .1), "land": land.ravel()}
        need_seal = (p.get("atmosphere", "oxygen") != "oxygen") | (p.get("pressure", 1.) < .5) | (T < -10) | (T > 40)
        km = float(np.mean(g["km_y"]))
        return {"table": table, "env": env, "need_seal": need_seal, "km": km, "T": T, "warmest": warmest}

    def practise(self, tools, free, known, years):
        """Know-how (functions, cells) after `years` more: what is practised here and within reach is learned, what
        nobody renews fades. Specialists divide their time over the functions they have."""
        held = tools > 0
        hands = gather(held * (free / np.maximum(held.sum(0), 1)), self.table)
        record = _Q[tools[FUNCTIONS.index("record")].astype(int)].astype(int)
        lasts = FORGET * np.array(MEMORY)[record]
        kept = np.exp(-years / lasts)
        return known * kept + hands * lasts * (1 - kept)

    def open_ways(self, state, tools, free, known=None):
        """For every way: where its needs are met but for the workers (ways, cells); how good it would be there; and the
        thing it would be made with (-1: none needed)."""
        kept = self.kept
        cells = tools.shape[1]
        level = _Q[tools.astype(int)]
        hot = np.array([0.] + [w["level"] for w in WAYS])[tools[FUNCTIONS.index("heat")].astype(int)]
        left = np.asarray(state["stocks"]).reshape(len(self.subs), cells)
        near = gather(self.amounts * left > PRESENT, self.table, np.logical_or)
        if known is None:
            known = np.asarray(state["knowhow"], float).reshape(len(FUNCTIONS), cells)
        taught = gather(known, self.table, np.maximum)      # a neighbour can show how
        open_ = np.zeros((len(WAYS), cells), bool)
        good = np.zeros((len(WAYS), cells))
        made = np.full((len(WAYS), cells), -1)
        for n, way in enumerate(WAYS):
            ok = np.ones(cells, bool)
            for fn, q in way["needs"].items():
                ok &= level[FUNCTIONS.index(fn)] >= q - 1e-9
                ok &= taught[FUNCTIONS.index(fn)] >= knowhow_needed(n)
            if way["also"]:
                ok &= near[kept["also"][n]].any(0)
            if way["env"]:
                ok &= kept["env"][way["env"]]
            if way["fn"] == "seal":
                ok &= kept["need_seal"]
            good[n] = way["q"]
            if way["uses"] is not None:
                which, q, lo, hi, solid = kept["uses"][n]
                if not len(which):
                    continue
                there = near[which] & (hot >= lo[:, None]) & (hot < hi[:, None]) & (kept["warmest"] < solid[:, None])
                q = q[:, None] * (ice_hardness(kept["warmest"]) / 6 if way["id"] == "ice_edge" else 1)
                value = there * (q + .001 * kept["ease"][which][:, None])
                best = value.argmax(0)
                got = value[best, np.arange(cells)] > 0
                made[n] = np.where(got, which[best], -1)
                good[n] = np.where(got, np.broadcast_to(q, value.shape)[best, np.arange(cells)], way["q"])
                ok &= got
            open_[n] = ok
        return open_, good, made

    def usable(self, way):
        """(the things that will do, how good each is, the heat that works it (from, below), the warmth it stays solid to)."""
        which = [m for m, s in enumerate(self.subs) if way["uses"](s)]
        q, lo, hi, solid = [], [], [], []
        for m in which:
            s, a, b, c = self.subs[m], float(way["heat"]), np.inf, np.inf
            if way["heat"] == 1:                        # the fire has to reach it
                if way["id"] == "cast_metal":           # hot enough to free and to pour
                    a = max(s["metal"][1], s["metal"][2])
                elif way["id"] == "forged_metal":       # freed, but never molten
                    a, b = s["metal"][1], s["metal"][2]
                else:
                    a = max(s["metal"][1], s["metal"][2]) if s["metal"] else s["melting_point"] or 1700.
            elif not way["heat"] and s["melting_point"] is not None and not _fuel(s):
                c = s["melting_point"]                  # used as it lies: it must be solid here
            # a harder stone holds a slightly better edge
            q.append(.86 + s["hardness"] / 50 if way["id"] == "stone_edge" else way["q"] or _metal_quality(s))
            lo.append(a)
            hi.append(b)
            solid.append(c)
        return np.array(which, int), np.array(q, float), np.array(lo), np.array(hi), np.array(solid)

    def step(self, state, years, rng):
        g = state["grid"]
        h, w = g["h"], g["w"]
        cells = h * w
        H, _, free = heads(state)
        draws = rng.random((2, len(WAYS), cells))           # always drawn, so one change does not shuffle the rest
        tools = np.array(state["tools"], np.int8).reshape(len(FUNCTIONS), cells)
        before = tools.copy()
        known = np.array(state["knowhow"], float).reshape(len(FUNCTIONS), cells)
        known = self.practise(before, free, known, years)
        state["knowhow"] = known.reshape(len(FUNCTIONS), h, w).astype(np.float32)
        open_, good, made = self.open_ways(state, before, free, known)
        avoid = bool(state.setting("avoid_burning"))
        liked = good + PREFER * (avoid & np.array([not w["burns"] for w in WAYS]))[:, None] * (_FN == 6)[:, None]
        rank = np.zeros((len(FUNCTIONS), cells))
        for f in range(len(FUNCTIONS)):
            n = np.maximum(before[f].astype(int) - 1, 0), np.arange(cells)
            rank[f] = np.where((before[f] > 0) & open_[n], liked[n], 0)     # what cannot be done any more holds no rank
        # lost: nobody left, the thing is gone, or too few can be spared
        for f in range(len(FUNCTIONS)):
            held = tools[f].astype(int)
            n = np.maximum(held - 1, 0)
            keep = open_[n, np.arange(cells)] & (free >= np.array([x["workers"] for x in WAYS])[n] / 2)
            lose = (held > 0) & ~keep & (draws[1][n, np.arange(cells)] < 1 - np.exp(-years / FORGET))
            lose |= (held > 0) & (H == 0)
            tools[f][lose] = 0
            rank[f][lose] = 0
        meet = 1 - np.exp(-SPREAD * years / self.kept["km"])
        found = dict(state["found"])
        for n, way in enumerate(WAYS):
            f = _FN[n]
            better = open_[n] & (H > 0) & (free >= way["workers"]) & (liked[n] > rank[f])
            if not better.any():
                continue
            holds = (before[f] == n + 1) * 1.
            met = gather(holds, self.table) > 0
            alone = 1 - np.exp(-years * free / (TRY * 10. ** DEPTH[n]))
            chance = np.where(met, meet, alone)
            if FIRST[n]:
                chance = np.ones(cells)
            take = better & (draws[0][n] < chance)
            if not take.any():
                continue
            tools[f][take] = n + 1
            rank[f][take] = liked[n][take]
            if way["id"] not in found:
                at = np.flatnonzero(take)
                c = int(at[free[at].argmax()])
                m = int(made[n][c])
                found[way["id"]] = self.first(state.year, c, m)
                with_ = found[way["id"]]["with"]
                if not FIRST[n]:
                    because = [_because("free workers there", free[c], way["workers"], "people", {"planet": "food"}, "required")]
                    if m >= 0:
                        because.append(_because(f"{with_.lower()} within reach", 1, 0, "fact", {"planet": self.keys[m]}, "required"))
                    because += [_because(f"they could already manage {NAMES[fn]}", _Q[before[FUNCTIONS.index(fn)][c]], q,
                                         "", {"planet": "tools"}, "required") for fn, q in way["needs"].items()]
                    because += [_because(f"know-how of {NAMES[fn]}", known[FUNCTIONS.index(fn)][c], knowhow_needed(n),
                                         "worker-years", {"planet": "tools"}, "required") for fn in way["needs"]]
                    state.event(f"A new way of {NAMES[way['fn']]}: {way['name'].format(with_.lower() if with_ else '')}",
                                "its needs were met and someone hit on it", because, places=[str(c)])
        state["found"] = found
        state["tools"] = tools.reshape(len(FUNCTIONS), h, w)
        state.engine._pin(state.run, ("tools",))     # the user's tools win before food, reach and towns are read off them
        q = dict(zip(FUNCTIONS, quality(state["tools"])))
        over = lambda fn: np.maximum(q[fn] - 1, 0)
        # How much better food, reach and towns get. Modest, because peoples.py already lets fields gain for long under
        # crowding; engines are the large step (wheat yields about tripled 1900 to 2000, FAO). Sizes are assumptions.
        state["tool_food"] = (1 + .15 * over("cut")) * (1 + .15 * over("hold")) * (1 + .4 * q["power"]) * (1 + .05 * q["record"])
        state["tool_reach"] = np.maximum(q["move"], 1.)
        state["tool_town"] = (1 + .1 * over("hold")) * (1 + .1 * over("build")) * (1 + .2 * q["record"])


def _Q_of(held, q):
    cells = np.arange(held.size)
    n = np.maximum(held.astype(int) - 1, 0)
    return np.where(held > 0, q[n, cells], 0)


# -- answers ---------------------------------------------------------------------------------------------------------
def _of(engine, name):
    return next(m for m in engine.modules if m.name == name)


def why(engine, year, cell, function):
    """How the people in a cell do `function` in `year`, and what it rests on."""
    now = engine.at(year)
    f = FUNCTIONS.index(function)
    held = int(np.asarray(now["tools"][f]).flat[cell])
    if not held:
        return [f"Nobody here has a way of {NAMES[function]}."] + why_not(engine, year, cell, function)
    tech = _of(engine, "technology")
    way = WAYS[held - 1]
    tools = np.array(now["tools"]).reshape(len(FUNCTIONS), -1)
    H, _, free = heads(now)
    _, _, made = tech.open_ways(now, tools, free)
    m = int(made[held - 1][cell])
    thing = tech.subs[m] if m >= 0 else None
    out = [f"Here they have {way['name'].format(thing['name'].lower() if thing else 'what they have')}"
           f" ({thing['sure'] if thing else 'possible'})."]
    if thing:
        left = float(np.asarray(now["stocks"][m]).flat[cell])
        out.append(f"It is made with {thing['name'].lower()}, within reach; {left:.0%} is left in this cell.")
    known = gather(np.asarray(now["knowhow"], float).reshape(len(FUNCTIONS), -1), tech.table, np.maximum)
    out += [f"It stands on {NAMES[fn]}: know-how {min(known[FUNCTIONS.index(fn)][cell] / knowhow_needed(held - 1), 1) * 100:.0f}"
            " of 100 needed." for fn in way["needs"]]
    if way["workers"]:
        out.append(f"About {free[cell]:,.0f} people here are free of food work; it takes {way['workers']:,.0f}.")
    first = now["found"].get(way["id"])
    if first:
        out.append(f"First found in year {first['year']}" + (" here." if first["cell"] == cell else " elsewhere and passed on."))
    return out


def why_not(engine, year, cell, function):
    """What each way of `function` still lacks in a cell."""
    now = engine.at(year)
    tech = _of(engine, "technology")
    tools = np.array(now["tools"]).reshape(len(FUNCTIONS), -1)
    H, _, free = heads(now)
    if not H[cell]:
        return ["Nobody lives here."]
    f = FUNCTIONS.index(function)
    held = _Q[int(tools[f][cell])]
    open_, good, made = tech.open_ways(now, tools, free)
    kept = tech.kept
    known = gather(np.asarray(now["knowhow"], float).reshape(len(FUNCTIONS), -1), tech.table, np.maximum)
    words = {"deep_cold": "cold hard enough to make ice a stone",
             "air_burns": "anything to burn with: this air has no oxygen and nothing else here gives it",
             "lava": "molten rock", "shore": "a sea or river of liquid", "river": "a large river",
             "wind": "air thick enough to push anything", "land": "dry land"}
    out = []
    for n, way in enumerate(WAYS):
        if way["fn"] != function or good[n][cell] <= held and open_[n][cell]:
            continue
        lacks = []
        for fn, q in way["needs"].items():
            have = _Q[int(tools[FUNCTIONS.index(fn)][cell])]
            if have < q:
                lacks.append(f"{NAMES[fn]} good enough (they have {have:.1f} of {q:.1f})")
            part = known[FUNCTIONS.index(fn)][cell] / knowhow_needed(n)
            if part < 1:
                lacks.append(f"know-how of {NAMES[fn]}, {part * 100:.0f} of 100: too few practise it here and nearby, "
                             "or not for long enough")
        if way["also"] and not any(float(np.asarray(now["stocks"][m]).flat[cell]) * tech.amounts[m][cell] > PRESENT
                                   for m in kept["also"][n]):
            names = [tech.subs[m]["name"].lower() for m in kept["also"][n]]
            lacks.append("something in this cell that holds pressure and heat"
                         + (f" (on this world: {', '.join(names[:4])})" if names else ": this world has nothing that would"))
        if way["env"] and not kept["env"][way["env"]][cell]:
            lacks.append(words[way["env"]])
        if way["fn"] == "seal" and not kept["need_seal"][cell]:
            lacks.append("any need: the air and weather can be lived in as they are")
        if way["uses"] is not None and not open_[n][cell]:
            names = [s["name"].lower() for s in tech.subs if way["uses"](s)]
            lacks.append(f"a usable material within reach (on this world: {', '.join(names[:4])})" if names else
                         "any material with the right properties: this world has none")
            if way["heat"]:
                hot = WAYS[int(tools[FUNCTIONS.index("heat")][cell]) - 1]["level"] if tools[FUNCTIONS.index("heat")][cell] else 0
                lacks[-1] += f", and heat to work it (their fires reach {hot:.0f} °C)"
        if free[cell] < way["workers"]:
            lacks.append(f"free workers ({free[cell]:,.0f} of {way['workers']:,.0f})")
        name = way["name"].format("a fitting material")
        out.append(f"{name[0].upper()}{name[1:]}: lacks " + ("; ".join(lacks) if lacks else
                   "only the luck of finding it, or contact with someone who has it") + ".")
    return out or [f"They already have the best way of {NAMES[function]} this model knows."]
