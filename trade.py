"""Trade: settlements swap what they have to spare for what they lack, when the gain is worth the carriage.

    mods = [Environment(scene), Transport(), Population(), *tech's Resources, *trade.modules(world), Technology, Settlements()]
    now["routes"][rid]  {"a", "b" (settlement ids), "cost", "via", "traffic" (t a year), "goods", "open", "since", "cells", "because"}
    now["trade"][sid]   {"imports": {good: {"t", "from", "with"}}, "exports": {good: t}, "depends": {good: {"on", "share"}},
                         "lacks": {good: {"why", "cost", "worth"}}, "wealth", "contact", "ideas": [[way, sid]], "sickness"}
    now["goods"][good]  {"t": tonnes moved a year, "places": how many settlements get it}
    why(eng, year, rid), why_not(eng, year, sid, good)

The module is "economy", off unless the setting "economy.on" is True. It only writes its own states, so no other
history changes unless a later module reads them. The setting "economy.closed" is a list of cell numbers nothing passes.

How it works, every 50 years:
* Carriage is measured in km of foot track: one tonne over one km of easy ground is 1. Slopes and hard country cost
  more (the travel map's days). Carrying by water costs a fifth on rivers and coasts and a tenth over open sea, but only
  where the technology module has boats; carriers and pack animals only where it has a way of moving goods.
* A place that has a good to spare offers it to its neighbours, who pass it on (down-the-line exchange, Renfrew 1975).
  It moves only while its worth where it arrives, less the carriage, beats what that place has of its own: goods flow
  only when the price gap is larger than the cost of carrying (Samuelson 1952, American Economic Review 42:283).

Compared with real carriage: Diocletian's price edict puts sea : river : cart at about 1 : 5 : 28 (Duncan-Jones 1974),
so a load by water goes many times as far; by cart, wheat doubled in price within a few hundred km (A.H.M. Jones 1964,
The Later Roman Empire), while tin and obsidian crossed hundreds to thousands of km (Renfrew 1975). Those orderings set
WORTH. The works named are cited from memory for their main claim, not re-read.

Assumptions (ours, not measured): the tonnes a person wants (NEED), how far a load of each good is worth carrying
(WORTH), how much an old route and pack animals save, how fast routes, wealth and sickness fade. Sickness, ideas and
wealth are recorded here and change nothing by themselves.
"""
import numpy as np

from engine import Causes, Module
from peoples import HAUL_COAST, HAUL_RIVER, HAUL_SEA, KM_DAY, KM_DAY_AIR, KM_DAY_BOAT, SPARE, cause, medium, open_sea, scale
from resources_sim import FUNCTIONS, HEARTH_GJ, METAL_T, STONE_T, _mined, gather, neighbours, substance
from tech import IDS, WAYS, quality

GOODS = ("food", "stone", "metal", "fuel", "fibre", "tools")
TEST = {"stone": lambda s: "rock" in s["tags"], "metal": lambda s: s["metal"] is not None, "fuel": lambda s: s["burns"] >= 5,
        "fibre": lambda s: bool({"fibre", "hide", "frame"} & set(s["tags"]))}
# tonnes a human-sized head wants a year; food about 2,100 kcal a day as grain (FAO), fuel and metal as resources_sim
NEED = {"food": .2, "stone": STONE_T, "metal": METAL_T, "fuel": HEARTH_GJ / 16, "fibre": .005, "tools": .002}
# km of foot track a load is worth carrying from where it is plentiful to where there is none
WORTH = {"food": 500., "stone": 150., "metal": 4000., "fuel": 250., "fibre": 1500., "tools": 3000.}
CARRIERS = {"sledges": 1.2, "rolling": 1.5, "engine_carriers": 3.}
BOATS = ("hulls", "engine_carriers")
PACK = 1.5              # pack animals move a load this much cheaper
RIVER = 150.            # m3/s: a river that carries boats (as routes.py)
LIMIT = 6000.           # no two neighbours trade over more than this
OLD_ROUTE = .8          # a way others already use has paths and halts (as routes.REUSE)
BUSY = .05              # t a year from which a route counts as in use
FADE = 100.             # years: how fast a route's traffic, and wealth, follow what really moves
DEPEND = .25            # share of what a place wants that makes it depend on a source
SELLS = 10.             # a place can send out this many times its own use of a material
VIA = ("river", "coast", "sea")


class _Why(Causes):
    """Causes kept as arguments of `cause` until somebody reads them."""
    __slots__ = ("of",)

    def __init__(self, *of):
        self.of = of

    def tolist(self):
        return [cause(*c) for c in self.of]


def modules(world):
    """The module to add to an Engine (after Resources, before Technology); none unless "economy.on" is True."""
    return [Economy()] if world.data["settings"].get("economy.on") is True else []


class Economy(Module):
    name = "economy"
    needs = ("environment", "population", "settlements")
    step_years = 50
    reads = ("grid", "planet", "land", "food", "river_flow", "sea_ice", "gathered_share", "materials", "resources",
             "animals", "links", "farming", "people", "shock", "shock_year", "groups", "settlements")
    uses = ("tools", "substances", "stocks", "harm", "reach", "strife")
    writes = ("routes", "trade", "goods")
    shares = writes                 # every entry is made anew
    settings = {"closed": []}

    def start(self, state, rng):
        for name in self.writes:
            state[name] = {}
        self.ground = None          # worked out from the planet, once
        self.supplied = None        # (stocks it was worked out from, what _supply gave)
        self.kept = {}              # medium -> (what it was made from, the neighbour network)

    # -- the planet, once ---------------------------------------------------
    def _ground(self, state):
        g = state["grid"]
        h, w = g["h"], g["w"]
        land = np.asarray(state["land"], bool)
        p = dict(state["planet"] or {})
        wet = np.pad(~land, 1, mode="wrap")
        coast = (land & (np.asarray(state["sea_ice"]) == 0)
                 & (wet[:-2, 1:-1] | wet[2:, 1:-1] | wet[1:-1, :-2] | wet[1:-1, 2:])).ravel()
        floats = p.get("liquid", "water") not in ("none", "lava") and p.get("liquid_present", True)
        own = np.asarray(state["gathered_share"], float)
        rich = own if own.any() else np.asarray(state["food"], float) + .2 * (np.asarray(state["river_flow"]) >= RIVER)
        table = neighbours(state["links"], h * w)
        # every thing that could be traded: {key: (name, within reach 0 to 1)}
        things = {k: (m["name"], _mined(m["access"]).ravel()) for k, m in state["materials"].items()}
        for k, grid in state["resources"].items():
            things.setdefault(k, (None, np.clip(np.asarray(grid, float), 0, 1).ravel()))
        return {"coast": coast & floats, "river": (np.asarray(state["river_flow"]).ravel() >= RIVER) & floats,
                "floats": floats, "rich": np.clip(rich, 0, 1).ravel(), "table": table, "things": things,
                "liquid": p.get("liquid", "water")}

    def _supply(self, state):
        """For each worked material: (within reach of every cell, 0 to 1; the name of what gives it there)."""
        g, made = self.ground, state.get("substances")
        # a thing only counts for less when under a fifth of it is left, so this is rarely worked out again
        left = None if made is None else np.minimum(np.asarray(state["stocks"], float) * 5, 1)
        key_ = None if left is None else (tuple(made), left.tobytes())
        if self.supplied and self.supplied[0] == key_:
            return self.supplied[1]
        out = {}
        subs = {}
        for key, (name, within) in g["things"].items():
            s = made[key] if made is not None and key in made else substance(key, name or key, 0, 0)
            if key == "localliquid" and g["liquid"] == "methane":
                s = dict(s, burns=50., tags=["fuel"])
            subs[key] = s
        for n, key in enumerate(made or ()):
            if key in g["things"]:
                subs[key] = dict(made[key], left=left[n].ravel())
        for good, test in TEST.items():
            keys = [k for k, s in subs.items() if test(s)]
            if not keys:
                continue
            a = np.array([g["things"][k][1] * subs[k].get("left", 1.) for k in keys])
            a = gather(a, g["table"], np.maximum)
            out[good] = a.max(0), np.array([subs[k]["name"] for k in keys])[a.argmax(0)]
        self.supplied = key_, out
        return out

    # -- the travel map -----------------------------------------------------
    def _costs(self, state, where):
        """(src, dst, cost in km of foot track, bits of VIA) of every step of the travel map that is open."""
        links, g = state["links"][where], self.ground
        reach = state.get("reach")
        if where == "land" and reach is not None and len(reach):     # as far over the sea as anyone's boats go today
            crossing = state["links"]["sea"]
            use = open_sea(state["links"], np.max(reach, 0))
            add = dict(crossing, sea=np.ones(len(use), int))
            dry = np.asarray(links["sea"]) == 0
            links = {k: np.concatenate([np.asarray(links[k])[dry], np.asarray(add[k])[use]]) for k in ("src", "dst", "days", "sea")}
        src, dst, sea = (np.asarray(links[k]).astype(int) for k in ("src", "dst", "sea"))
        cost = np.asarray(links["days"], float) * np.where(sea == 1, KM_DAY_BOAT, KM_DAY_AIR if where == "air" else KM_DAY)
        via = np.zeros(len(src), np.int8)
        tools = state.get("tools")
        if where == "land" and tools is not None:
            held = np.asarray(tools[FUNCTIONS.index("move")], int).ravel()
            boat = np.isin(held, [IDS.index(x) + 1 for x in BOATS]) & g["floats"]
            boats = boat[src] | boat[dst]
            carry = np.array([1.] + [CARRIERS.get(x, 1.) for x in IDS])[held]
            beast = state["animals"].get("carry")
            if beast is not None:
                carry = carry * np.where((held > 0) & (np.asarray(beast).ravel() > .5), PACK, 1.)
            cost = np.where(sea == 1, cost, cost / np.maximum(carry[src], carry[dst]))
            water = [(boats & (sea == 0) & g["river"][src] & g["river"][dst], HAUL_RIVER),
                     (boats & (sea == 0) & g["coast"][src] & g["coast"][dst], HAUL_COAST),
                     (boats & (sea == 1), HAUL_SEA)]
            easy = np.ones(len(src))
            for bit, (mask, times) in enumerate(water):
                easy = np.where(mask, np.maximum(easy, times), easy)
                via |= (mask << bit).astype(np.int8)
            cost = cost / easy
        shut = np.zeros(g["coast"].size, bool)
        closed = [c for c in state.setting("closed") or () if 0 <= c < shut.size]
        shut[closed] = True
        harm = state.get("harm")
        if harm is not None:            # a disaster that hurt people cuts the ways through that cell
            shut |= np.asarray(harm[1]).ravel() > .005
        strife = state.get("strife")
        if strife is not None:          # nor through a war or unrest
            shut |= np.asarray(strife[1]).ravel() > 0
        keep = ~(shut[src] | shut[dst]) & np.isfinite(cost)
        return src[keep], dst[keep], cost[keep], via[keep], shut

    def _network(self, state, where, centres):
        """Which centre cells are neighbours on the travel map: every cell goes to the centre cheapest to reach it, and
        two centres are neighbours where their ground meets. ({(cell, cell): (cost, via bits, cells passed)}, shut)."""
        src, dst, cost, via, shut = self._costs(state, where)
        made_from = (centres.tobytes(), src.tobytes(), dst.tobytes(), cost.tobytes(), via.tobytes())
        kept = self.kept.get(where)
        if kept and kept[0] == made_from:
            return kept[1], shut
        n = shut.size
        order = np.argsort(dst, kind="stable")
        src, dst, cost, via = src[order], dst[order], cost[order], via[order]
        dist, home, parent, bits = np.full(n, np.inf), np.full(n, -1), np.full(n, -1), np.zeros(n, np.int8)
        start = centres[~shut[centres]]
        dist[start], home[start] = 0, start
        heads, first = np.unique(dst, return_index=True)
        while len(src):
            through = dist[src] + cost
            best = np.full(n, np.inf)
            best[heads] = np.minimum.reduceat(through, first)
            better = best < np.minimum(dist, LIMIT) - 1e-9
            if not better.any():
                break
            win = np.flatnonzero(better[dst] & (through == best[dst]))
            at, pick = np.unique(dst[win], return_index=True)
            win = win[pick]
            dist[at], parent[at] = best[at], src[win]
            home[at], bits[at] = home[src[win]], bits[src[win]] | via[win]
        meet = np.flatnonzero((home[src] >= 0) & (home[dst] >= 0) & (home[src] < home[dst]))
        total = dist[src[meet]] + cost[meet] + dist[dst[meet]]
        meet, total = meet[total <= LIMIT], total[total <= LIMIT]
        order = np.lexsort((total, home[dst[meet]], home[src[meet]]))
        meet, total = meet[order], total[order]
        _, pick = np.unique(home[src[meet]] * n + home[dst[meet]], return_index=True)
        out = {}
        for e, c in zip(meet[pick].tolist(), total[pick].tolist()):
            a, b = int(src[e]), int(dst[e])
            halves = []
            for cell in (a, b):
                halves.append([])
                while cell >= 0:
                    halves[-1].append(cell)
                    cell = int(parent[cell])
            path = halves[0][::-1] + halves[1]        # in order, from one settlement to the other
            out[int(home[a]), int(home[b])] = c, int(bits[a] | bits[b] | via[e]), path
        self.kept[where] = made_from, out
        return out, shut

    # -- the step -------------------------------------------------------------
    def step(self, state, years, rng):
        self.ground = self.ground or self._ground(state)
        g = self.ground
        towns = state.read("settlements")
        kinds = {v["kind"]: v["body"] for v in state.read("groups").values() if v["body"]}
        live = [(sid, t) for sid, t in towns.items() if t.get("people", 0) > 0 and t.get("kind") in kinds]
        old_routes, old = state["routes"], state["trade"]
        ids = [sid for sid, _ in live]
        n = len(live)
        cell = np.array([t["cell"] for _, t in live], int)
        kind = np.array([t["kind"] for _, t in live], int)
        heads = np.array([t["people"] / scale(kinds[t["kind"]]) for _, t in live])
        name = [t.get("name", "Settlement (yours)") for _, t in live]
        follow = 1 - np.exp(-years / FADE)

        # who is next to whom
        pairs = {}                      # (node, node) -> (cost, via bits, cells)
        shut = np.zeros(g["coast"].size, bool)
        for where in ("land", "water", "air"):
            mine = [k for k in range(n) if medium(kinds[kind[k]]) == where]
            if not mine:
                continue
            hub = {}
            for k in mine:
                first = hub.setdefault(int(cell[k]), k)
                if first != k:
                    pairs[first, k] = 10., 0, [int(cell[k])]
            net, shut = self._network(state, where, np.array(sorted(hub), int))
            for (a, b), found in net.items():
                pairs[hub[a], hub[b]] = found
        keys, edges = [], []
        for (a, b), (c, bits, path) in pairs.items():
            a, b = (a, b) if ids[a] < ids[b] else (b, a)
            rid = f"route_{ids[a]}__{ids[b]}"
            was = old_routes.get(rid)
            if was is not None and was["traffic"] >= BUSY:
                c *= OLD_ROUTE
            keys.append((rid, a, b, c, bits, path))
            edges += [(a, b, c), (b, a, c)]
        src = np.array([e[0] for e in edges], int)
        dst = np.array([e[1] for e in edges], int)
        cost = np.array([e[2] for e in edges])

        # what each place has: 0 to 1, over a half is to spare
        have, what, spare_t = {}, {}, {}
        if n:
            food = np.zeros(n)
            now = state.year
            harm = state.get("harm")
            for i, body in kinds.items():
                mine = kind == i
                if not mine.any():
                    continue
                at = cell[mine]
                mode = np.asarray(state["farming"][i]).ravel()[at]
                grown = (np.asarray(state["people"][i]).ravel()[at] / scale(body) * np.asarray(SPARE)[mode]
                         * np.where(mode == 2, .4 + 1.2 * g["rich"][at], 1.))
                bad = np.asarray(state["shock"][i]).ravel()[at]
                fresh = now - np.asarray(state["shock_year"][i]).ravel()[at] <= years
                grown = grown * np.where(fresh & np.isin(bad, (1, 2, 4)), .5, 1.)
                if harm is not None:
                    grown = grown * (1 - np.asarray(harm[0]).ravel()[at])
                if state.get("strife") is not None:
                    grown = grown * (1 - np.asarray(state["strife"][0]).ravel()[at])
                food[mine] = grown
            have["food"] = food / np.maximum(food + heads, 1e-30)
            spare_t["food"] = np.maximum(food - heads, 0) * NEED["food"]
            for good, (grid, names) in self._supply(state).items():
                have[good], what[good] = grid[cell], names[cell]
            tools = state.get("tools")
            if tools is not None:
                q = quality(tools).reshape(len(FUNCTIONS), -1)[[FUNCTIONS.index(f) for f in ("cut", "hold", "build")]]
                have["tools"] = np.clip(q.mean(0)[cell] - .5, 0, 1)

        traffic = np.zeros(len(keys))
        carried = [{} for _ in keys]
        imports, exports = [{} for _ in range(n)], [{} for _ in range(n)]
        lacks, depends = [{} for _ in range(n)], [{} for _ in range(n)]
        gain = np.zeros(n)
        for good in GOODS:
            h = have.get(good)
            if h is None:
                if n:
                    for k in range(n):
                        lacks[k][good] = {"why": "no technology" if good == "tools" else "none on this world",
                                          "cost": 0., "worth": WORTH[good]}
                continue
            worth, need = WORTH[good], NEED[good]
            source = h > .5
            value, origin, last = _spread(np.where(source, worth * h, -np.inf), src, dst, cost)
            margin = value - worth * h
            takes = np.flatnonzero((h < .5) & (margin > 0))
            amount = need * heads[takes] * margin[takes] / worth
            if len(takes):
                cap = spare_t.get(good)
                cap = SELLS * need * heads * h if cap is None else cap
                asked = np.bincount(origin[takes], amount, n)
                amount = amount * np.minimum(1, cap / np.maximum(asked, 1e-30))[origin[takes]]
            for k, t in zip(takes.tolist(), amount.tolist()):
                if t <= 1e-6:
                    continue
                o = int(origin[k])
                imports[k][good] = {"t": t, "from": ids[o], "with": str(what[good][o]) if good in what else None}
                exports[o][good] = exports[o].get(good, 0.) + t
                share = min(t / max(need * heads[k], 1e-30), 1.)
                if share >= DEPEND:
                    depends[k][good] = {"on": ids[o], "share": share}
                gain[k] += t * margin[k]
                gain[o] += t * margin[k] / 2
                at = k
                while at != o:
                    e = int(last[at])
                    traffic[e // 2] += t
                    carried[e // 2][good] = carried[e // 2].get(good, 0.) + t
                    at = int(src[e])
            unmet = [k for k in np.flatnonzero(h < .5).tolist() if good not in imports[k]]
            if unmet:           # the cheapest way to anyone with some to spare, however far
                near = -_spread(np.where(source, 0., -np.inf), src, dst, cost)[0]
                for k in unmet:
                    far = float(near[k])
                    reason = ("nobody has it to spare" if not source.any() else
                              "no way leads to anyone who has it" if not np.isfinite(far) else
                              "too far for what it is worth" if margin[k] <= 0 else
                              "those who have it have none left over")
                    lacks[k][good] = {"why": reason, "cost": far if np.isfinite(far) else 0., "worth": worth}

        self._routes(state, keys, traffic, carried, shut, follow, ids, name)
        self._places(state, years, follow, ids, name, cell, heads, kinds, kind, keys, traffic,
                     imports, exports, depends, lacks, gain, old)
        moved = {}
        for good in GOODS:
            got = [x[good]["t"] for x in imports if good in x]
            moved[good] = {"t": float(sum(got)), "places": len(got)}
        state["goods"] = moved

    def _routes(self, state, keys, traffic, carried, shut, follow, ids, name):
        old, routes = state["routes"], {}
        for (rid, a, b, cost, bits, path), t, goods in zip(keys, traffic.tolist(), carried):
            was = old.get(rid)
            if was is None and t <= 0:
                continue
            kept = 0. if was is None else was["traffic"]
            flow = kept + (t - kept) * follow
            open_ = flow >= BUSY
            since = None if was is None else was["since"]
            was_open = was is not None and was["open"]
            via = [v for bit, v in enumerate(VIA) if bits >> bit & 1]
            most = max(goods, key=goods.get) if goods else None
            # why it is there: made anew only when what it mostly carries, or how, changes
            because = [] if was is None else was["because"]
            if most and (was is None or not because or was["via"] != via or max(was["goods"], key=was["goods"].get,
                                                                               default=None) != most):
                because = [cause(f"mostly {most}, tonnes a year", goods[most], 0, "t", "required", {"planet": most}),
                           cause("cost of carrying a load, against km of foot track", cost, LIMIT, "km", "required",
                                 {"planet": "travel"}),
                           cause(f"carried by {' and '.join(via) or ('land' if np.asarray(state['land']).flat[path[0]] else 'water')}", 1, 0, "fact", "helped", {"planet": "travel"})]
            if open_ and not was_open:
                since = state.year
                state.event(f"{name[a]} and {name[b]} began to trade", "the gain was worth the carriage", because,
                            subjects=[ids[a], ids[b]], places=[str(c) for c in path[:1]])
            elif was_open and not open_:
                state.event(f"Trade between {name[a]} and {name[b]} faded", "too little moved to keep the way",
                            _Why(("tonnes a year now", flow, BUSY, "t", "required", {"planet": "travel"})),
                            subjects=[ids[a], ids[b]])
            if flow < .01:
                continue
            routes[rid] = {"a": ids[a], "b": ids[b], "cost": float(cost), "via": via, "traffic": float(flow),
                           "goods": {k: float(v) for k, v in goods.items()}, "open": open_, "since": since, "cells": path,
                           "because": because}
        # ways that are gone: shut by a disaster or the user, or one end left
        names = dict(zip(ids, name))
        for rid, was in old.items():
            if rid in routes or not was["open"]:
                continue
            cut = [c for c in was["cells"] if shut[c]]
            a, b = was["a"], was["b"]
            if not cut and any(k[0] == rid for k in keys):
                continue                        # still there and it faded above
            flow = was["traffic"] * (1 - follow)
            state.event(f"The way between {names.get(a, a)} and {names.get(b, b)} {'was closed' if cut else 'was given up'}",
                        "nothing can pass" if cut else "one end was left, or others now lie between",
                        _Why(("cells on the way that are shut" if cut else "tonnes a year it carried",
                              len(cut) if cut else flow, 0, "", "required", {"planet": "hazard" if cut else "travel"})),
                        subjects=[a, b], places=[str(c) for c in cut[:1]])
        state["routes"] = routes

    def _places(self, state, years, follow, ids, name, cell, heads, kinds, kind, keys, traffic, imports, exports,
                depends, lacks, gain, old):
        n = len(ids)
        year = state.year
        sick = np.zeros(n)
        for i, _ in kinds.items():
            mine = kind == i
            bad = np.asarray(state["shock"][i]).ravel()[cell[mine]]
            when = np.asarray(state["shock_year"][i]).ravel()[cell[mine]]
            sick[mine] = (bad == 3) & (year - when <= years)
        open_ = [(a, b) for (_, a, b, *_), t in zip(keys, traffic) if t >= BUSY]
        near = [[] for _ in range(n)]
        for a, b in open_:
            near[a].append(b)
            near[b].append(a)
        source = np.where(sick > 0, np.arange(n), -1)
        for _ in range(4):                      # sickness goes on from place to place, weaker each time
            for a, b in open_ + [(b, a) for a, b in open_]:
                if sick[a] * .6 > sick[b]:
                    sick[b], source[b] = sick[a] * .6, source[a]
        tools = state.get("tools")
        if tools is not None:
            held = np.asarray(tools, int).reshape(len(FUNCTIONS), -1)[:, cell]
            good = quality(tools).reshape(len(FUNCTIONS), -1)[:, cell]
        through = np.zeros(n)
        for (_, a, b, *_), t in zip(keys, traffic):
            through[a] += t
            through[b] += t
        out = {}
        for k, sid in enumerate(ids):
            was = old.get(sid)
            wealth = (0. if was is None else was["wealth"]) * (1 - follow) + follow * float(gain[k] / max(heads[k], 1e-30))
            ideas = []
            if tools is not None and near[k]:
                for f in range(len(FUNCTIONS)):
                    best = max(near[k], key=lambda j: good[f, j])
                    if good[f, best] > good[f, k]:
                        ideas.append([WAYS[held[f, best] - 1]["id"], ids[best]])
            for g, d in depends[k].items():
                if was is None or g not in was["depends"]:
                    j = ids.index(d["on"])
                    state.event(f"{name[k]} came to depend on {name[j]} for {g}", "a large share of it is brought in",
                                _Why((f"share of the {g} it wants that comes from there", d["share"], DEPEND, "0 to 1",
                                      "required", {"planet": g})), subjects=[sid, ids[j]], places=[str(int(cell[k]))])
            caught = sick[k] > 0 and source[k] != k
            if caught and not (was and was["sickness"]):
                j = int(source[k])
                state.event(f"Sickness reached {name[k]} along the trade ways", "people who trade meet",
                            _Why((f"sickness from crowding at {name[j]}", 1, 0, "fact", "required", {"planet": "crowding"}),
                                 ("strength after the way here, of 1", sick[k], 0, "0 to 1", "helped", {"planet": "travel"})),
                            subjects=[sid, ids[j]], places=[str(int(cell[k]))])
            out[sid] = {"imports": imports[k], "exports": exports[k], "depends": depends[k], "lacks": lacks[k],
                        "wealth": wealth, "contact": float(1 - np.exp(-through[k] / 100)), "ideas": ideas,
                        "sickness": float(sick[k])}
        state["trade"] = out


def _spread(value, src, dst, cost):
    """Each place's best offer: max(its own value, a neighbour's offer less the carriage). Returns (value, the place it
    began at, the edge it came by; -1: its own)."""
    n = len(value)
    value = value.copy()
    origin, last = np.arange(n), np.full(n, -1)
    for _ in range(n):
        offer = value[src] - cost
        win = np.flatnonzero(offer > value[dst] + 1e-9)
        if not len(win):
            break
        win = win[np.argsort(-offer[win], kind="stable")]
        at, pick = np.unique(dst[win], return_index=True)
        win = win[pick]
        value[at], origin[at], last[at] = offer[win], origin[src[win]], win
    return value, origin, last


# -- answers ---------------------------------------------------------------------------------------------------------
def why(engine, year, rid):
    """What a route carries and why it is there."""
    now = engine.at(year)
    r = now["routes"].get(rid)
    if r is None:
        return ["No goods have moved directly between these two."]
    names = {k: v["name"] for k, v in now["settlements"].items()}
    out = [f"{names[r['a']]} and {names[r['b']]}: {r['traffic']:,.0f} tonnes a year, by {' and '.join(r['via']) or 'land'}."]
    out.append(f"Carrying a load costs as much as {r['cost']:,.0f} km of foot track.")
    out += [f"{good.capitalize()}: {t:,.1f} tonnes a year, worth carrying up to {WORTH[good]:,.0f} km of foot track."
            for good, t in sorted(r["goods"].items(), key=lambda x: -x[1])]
    if not r["open"]:
        out.append("Too little moves for it to count as a route now.")
    return out


def why_not(engine, year, sid, good):
    """Why a settlement does not get a good from elsewhere."""
    now = engine.at(year)
    t = now["trade"].get(sid)
    if t is None:
        return ["Nobody lives there, or trade has not started."]
    if good in t["imports"]:
        got = t["imports"][good]
        return [f"It does: {got['t']:,.1f} tonnes of {good} a year, from {now['settlements'][got['from']]['name']}."]
    lack = t["lacks"].get(good)
    if lack is None:
        return [f"It has enough {good} of its own."]
    said = {"no technology": "Tools are not told apart while the technology module is off.",
            "none on this world": f"Nothing on this world gives {good}.",
            "nobody has it to spare": f"No settlement has {good} to spare.",
            "no way leads to anyone who has it": "No way leads from here to anyone who has it: a sea too wide, "
                                                 "a closed way, or no neighbour in reach.",
            "too far for what it is worth": f"The nearest to spare is {lack['cost']:,.0f} km of foot track away in carriage; "
                                            f"a load is worth carrying {lack['worth']:,.0f}. A river, a coast with boats "
                                            "or a nearer source would change that.",
            "those who have it have none left over": "Those with some to spare have none left over."}
    return [said[lack["why"]]]
