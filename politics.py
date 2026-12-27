"""Politics and conflict at large scale: cultures, polities, leagues and wars between them. No battles, no units.

    mods = [Environment(scene), Transport(), Population(), Settlements(), *modules(world)]
    now["culture"]      (3, h, w) where each place's ways stand; near numbers are kin
    now["territory"]    (h, w) > 0 polity number, < 0 settlement number of an independent place, 0 nobody's;
                        sea peoples hold the water their rule reaches
    now["waters"]       (h, w) bool: coastal water a state of land people holds, fished and sailed from its harbours
    now["polities"]     {"polity_3": {...}}   now["leagues"] {"league_1": {...}}
    now["relations"]    {"polity_1|settlement_9_1": {"chance", "factors", "grievance", "truce_until"}}
    now["strife"]       (3, h, w) shares each 10 years: harvest lost, people killed, people who flee
    modules(world) gives [Politics()]; put it last. It reads trade.py's "routes" when that is on and works without it.
    summary(now), why_not(eng, year, a, b), describe(relation), why_none(now)

It is off unless "politics.on" is True. Settings: "politics.conflict" (0: never) and "politics.warlike"
({species name or unit id: factor}); every factor is 1 until the user changes it: no people is warlike by nature.
The user changes anything with eng.edit(year, "polities" | "leagues" | "relations", id, record or None) and holds it
with eng.lock. A relation with "force": "war" or "peace" decides that pair.

Outside work this leans on: states rise where rule reaches beyond a day's journey (Spencer 2010, PNAS); large polities
need ways of keeping records (Turchin et al. 2018, PNAS; Shin et al. 2020, Nature Communications); empires spread
where neighbours press hard on each other (Turchin et al. 2013, PNAS); groups out of touch drift apart (Boyd &
Richerson 1985). All sizes and weights below are assumptions of this model, not fitted to any history.
"""
import zlib

import numpy as np

from engine import Module
from peoples import KM_DAY, KM_DAY_BOAT, Searches, _near, currents, medium, scale
from resources_sim import FUNCTIONS
from tech import quality

STEP = 100
# by how records are kept (nothing, tallies, writing): days of travel rule reaches, and people (human-sized heads)
# one rule can hold together
REACH_DAYS = (8., 12., 25.)
HOLDS = (2e5, 2e6, 3e7)
MOST_DAYS = 40.
DRIFT = .1          # how far a place's ways wander on their own in a century
CONTACT = .5        # share of the gap to the neighbours closed in a century of easy contact
KIN = 1.            # culture distance at which two places are strangers
JOIN = .35          # most chance a century that two that gain by it join
WAR = .6            # most chance a century that tension becomes war
TENSE = 3.          # score at which that chance is half of WAR
# Rule over herders is looser, wider and less lasting: their wealth walks with them (Barfield 1989, The Perilous
# Frontier). All three sizes are assumptions.
HERD_WIDE = 1.5     # times as far one rule reaches
HERD_HOLD = .5      # share of the people it can hold together
HERD_LEAVE = .15    # chance a century that the farthest place walks away with its herds
# Open water is travelled at the speed of a boat, not of a walker (swimmers too: assumption). Days of rule over it count this many times over deep water, and again under ice (assumptions)
DEEP = ICED = 2.
TRUCE = 200         # years a treaty holds
GRUDGE = 100.       # years for a grievance to halve
RAISE = {"hunger": 2., "crowding": 1.7, "drought": 2.5, "water": 1., "materials": .9, "blocked routes": .6,
         "strong beside weak": 1.9, "old grievance": 2.}
LOWER = {"trade": 1.5, "kinship": 1.2, "distance": 1., "hard ground": .8}
WORDS = {"hunger": "hard times have thinned the people", "crowding": "the land is crowded", "drought": "drought or other hazards",
         "water": "water is scarce", "materials": "one side lacks materials the other has",
         "blocked routes": "one side is cut off from the water ways the other holds",
         "strong beside weak": "one side is far stronger", "old grievance": "old wrongs are remembered",
         "trade": "they trade", "kinship": "they are kin", "distance": "they are far apart",
         "hard ground": "the ground between them is hard to cross"}
# for each kind of event: what the causes that pushed are called, and what the ones against are called
HEADINGS = {"war": ("What pushed them to war", "What held them back"),
            "treaty": ("What pushed them towards war", "What held them back"),
            "union": ("What drew them together", "What stood against it"),
            "league": ("What drew them together", "What stood against it"),
            "split": ("What pushed them apart", "What held them together"),
            "unrest": ("What stirred the unrest", "What held it down"),
            "other": ("What brought it about", "What stood against it")}
# the same causes between two peoples of the sea
SEA_WORDS = dict(WORDS, **{"crowding": "the waters are crowded", "drought": "bad years or other hazards",
                           "hard ground": "the water between them is hard to cross"})
_BACK = {v: k for words in (WORDS, SEA_WORDS) for k, v in words.items()}
_SPAN = 4096        # draws kept per step, so one more entry does not shuffle everyone else's luck


def modules(world):
    """The modules to add to an Engine: none unless "politics.on" is True."""
    return [Politics()] if world.data["settings"].get("politics.on") is True else []


def chance(factors):
    """(score, chance a century of war) from {factor: 0 to 1 (number or array)}. No cause, no war."""
    up = sum(w * np.asarray(factors.get(k, 0.), float) for k, w in RAISE.items())
    score = up - sum(w * np.asarray(factors.get(k, 0.), float) for k, w in LOWER.items())
    return score, np.where(up > .2, WAR / (1 + np.exp(-2 * (score - TENSE))), 0.)


def _because(factor, value, needed=0, unit="0 to 1", role="helped", frm=None):
    return {"factor": factor, "value": round(float(value), 4), "needed": round(float(needed), 4), "unit": unit,
            "role": role, "from": frm or {"planet": factor}}


def _causes(factors, extra=(), words=WORDS):
    """The causes for and against, as an event keeps them: those that weigh at all."""
    out = [_because(words[k], factors[k], role="helped") for k in RAISE if factors.get(k, 0) > .05]
    out += [_because(words[k], factors[k], role="held back") for k in LOWER if factors.get(k, 0) > .05]
    return out + list(extra)


def number(pid, polity):
    """A polity's number on the map: its own, or for one the user added, one made from its id."""
    return polity.get("n") or 10 ** 6 + zlib.crc32(pid.encode()) % 10 ** 6


def degree(value):
    """How much of a cause there is, in words, from 0 to 1."""
    return "a little" if value < .34 else "much" if value < .67 else "very much"


def sides(causes):
    """(for, against) from an event's causes, strongest first: [[words, degree or None, number or None]]."""
    out = ([], [])
    for c in causes:
        words, value, unit = c["factor"], c["value"], c["unit"]
        k = _BACK.get(words)
        word, number, weight = None, None, 100.          # a plain fact outweighs any matter of degree
        if unit == "0 to 1":
            weight = value                      # the number shown, so the list reads strongest first
            if k != "blocked routes":                   # that one is so or not so
                word, number = degree(value), f"{value:.2f}"
        elif unit == "people":
            number = f"{value:,.0f} of {c['needed']:,.0f}" if c.get("needed") else f"{value:,.0f}"
        elif unit == "places":
            number = f"{value:,.0f} " + ("place" if value == 1 else "places")
        elif unit == "times":
            number = f"{value:,.1f} times"
        out[c["role"] == "held back"].append((weight, [words[0].upper() + words[1:], word, number]))
    return tuple([row for _, row in sorted(side, key=lambda x: -x[0])] for side in out)


def groups(kind, causes):
    """[[heading, rows]] for the page: both sides of a war or a treaty always, else only those that have any."""
    heads = HEADINGS.get(kind, HEADINGS["other"])
    return [[h, rows] for h, rows in zip(heads, sides(causes)) if rows or kind in ("war", "treaty")]


def pressures(relation):
    """The same two sides for two neighbours as they stand."""
    f = relation.get("factors", {})
    words = SEA_WORDS if relation.get("sea") else WORDS
    return groups("treaty", [_because(words[k], f[k], role="held back" if k in LOWER else "helped")
                             for k in (*RAISE, *LOWER) if f.get(k, 0) > .05])


def describe(relation):
    """A relation in plain words: what pushes toward war and why not."""
    said = lambda rows: ", ".join(w[0].lower() + w[1:] + (f" ({d})" if d else "") for w, d, _ in rows)
    up, down = (rows for _, rows in pressures(relation))
    return [f"Chance of war in a century: {relation.get('chance', 0):.0%}.",
            "Pushing toward it: " + (said(up) or "nothing") + ".",
            "Why not: " + (said(down) or "nothing holds it back" if up else "no cause for it") + "."]


def why_not(engine, year, a, b):
    rel = engine.at(year)["relations"]
    r = rel.get(f"{a}|{b}") or rel.get(f"{b}|{a}")
    return describe(r) if r else [f"{a} and {b} are not neighbours and have no quarrel."]


def why_none(env):
    """Why there is no state at all in a moment, in a sentence or two; None if there is one."""
    if env.get("polities"):
        return None
    towns = [t for t in env["settlements"].values() if t.get("left") is None and t.get("people", 0) > 0]
    if not towns:
        return "No states: nobody has settled in one place yet, so there is nothing to rule."
    if any(t.get("ripe", True) for t in towns):
        return ("No states yet: the places that could be ruled have not joined. They need to be within reach of one "
                "another and to gain by it.")
    if "ice" in env and env["ice"]["now"]["steady"] < .5:
        return ("No states: in this climate harvests and catches swing too much to be stored, so there is nothing for a "
                "ruler to collect. A steadier climate would change that.")
    if any(t.get("surplus") for t in towns):
        return "No states yet: herds or a kept catch are there, but not for long enough to build rule on."
    out = ("No states: nobody here has a surplus that can be stored, kept or driven along, so there is nothing for a "
           "ruler to collect. Harvests, tended beds, herds or a rich catch that can be dried would change that.")
    if any("surface" in t.get("type", "") for t in towns):
        out += " Under the sea that takes a lit, shallow floor by a shore, or rich fishing grounds."
    return out


def summary(env):
    g = env["grid"]
    area = (np.asarray(g["km_x"])[:, None] * np.broadcast_to(np.asarray(g["km_y"], float), (g["h"],))[:, None]
            * np.ones((1, g["w"])))
    held = np.where(env["waters"], 0, env["territory"])        # a land state's area leaves out its coastal water
    out = []
    for pid, p in env["polities"].items():
        n = number(pid, p)
        out.append({"name": f"Polity {n}", **{k: p[k] for k in p}, "id": pid, "km2": float(area[held == n].sum())})
    return {"polities": sorted(out, key=lambda p: (-p.get("people", 0), p["id"])),
            "leagues": [{"id": k, **v} for k, v in env["leagues"].items()]}


def _trade(state, sids):
    """{(settlement, settlement): 0 to 1} from trade.py's "routes", if it is on."""
    routes = state.read("routes") or {}
    out = {}
    for r in routes.values():
        a, b = r.get("a"), r.get("b")
        v = float(r.get("traffic", 0))
        if a in sids and b in sids and v > 0 and r.get("open", True):
            out[a, b] = v
    top = max(out.values(), default=0)
    return {k: (v / top) ** .5 for k, v in out.items()}


class Politics(Module):
    name = "politics"
    needs = ("environment", "population", "settlements")
    step_years = STEP
    reads = ("grid", "planet", "land", "sea_ice", "water", "river_flow", "food", "pace", "materials", "links", "people", "band", "farming",
             "shock", "shock_year", "groups", "settlements")
    uses = ("tools", "tool_food", "tool_reach", "stocks", "harm", "routes")     # tech.py, hazards and trade
    writes = ("culture", "territory", "waters", "polities", "leagues", "relations", "strife", "politics_memory")
    shares = ("polities", "leagues", "relations")
    settings = {"conflict": 1., "warlike": {}}

    def start(self, state, rng):
        g = state["grid"]
        h, w = g["h"], g["w"]
        cells = h * w
        self.ways = Searches(MOST_DAYS, cells, lambda got, days: (got, days))
        land = np.asarray(state["land"], bool)
        wet = np.pad(~land, 1, mode="wrap")
        coast = land & (wet[:-2, 1:-1] | wet[2:, 1:-1] | wet[1:-1, :-2] | wet[1:-1, 2:])
        self.river = (np.asarray(state["river_flow"], float) >= 150).ravel() & land.ravel()
        self.way_out = self.river | coast.ravel()
        self.water = np.where(land, np.asarray(state["water"], float), 1.).ravel()     # the sea's own never run dry
        self.rough = np.clip(np.nan_to_num(np.asarray(state["pace"], float).ravel(), posinf=3.) - 1, 0, 1)
        self.follow_ways(state)
        self.area = (np.asarray(g["km_x"])[:, None] * np.broadcast_to(np.asarray(g["km_y"], float), (h,))[:, None]
                     * np.ones((1, w))).ravel()
        self.food = np.asarray(state["food"], float).ravel()
        ore = [np.asarray(m["potential"], float) * np.asarray(m["access"], float) for m in state["materials"].values()]
        self.ore = (np.max(ore, axis=0) if ore else np.zeros((h, w))).ravel()
        people = self._heads(state)[0]
        kind = (np.asarray(state["people"]).reshape(len(state["people"]), cells).argmax(0) if len(state["people"])
                else np.zeros(cells, int))
        origin = rng.normal(0, .5, (32, 3))             # each kind starts with ways of its own
        state["culture"] = np.where(people > 0, origin[np.asarray(kind) % 32].T, 0.).reshape(3, h, w).astype(np.float32)
        state["territory"] = np.zeros((h, w), np.int32)
        state["waters"] = np.zeros((h, w), bool)
        state["strife"] = np.zeros((3, h, w), np.float32)
        state["polities"], state["leagues"], state["relations"] = {}, {}, {}
        state["politics_memory"] = {"polity": 0, "league": 0, "heads": people.astype(np.float32)}

    def follow_ways(self, state):
        """The ways as rule travels them, read again when the sea or the ice has moved (peoples.ice_follows). Over water,
        depth, ice and currents count as hills do on land."""
        g = state["grid"]
        land = np.asarray(state["land"], bool)
        self.shore = np.logical_or.reduce([_near(land, a, b, g["wrap"], False) for a in (-1, 0, 1) for b in (-1, 0, 1)])
        iced = np.asarray(state["sea_ice"], float) > 0
        self.wet = (~land).ravel()
        self.harbour = (land & np.logical_or.reduce([_near(~land & ~iced, a, b, g["wrap"], False)
                                                     for a in (-1, 0, 1) for b in (-1, 0, 1)])).ravel()
        self.open_water = (~land & ~iced).ravel()
        deep, iced = (~self.shore).ravel(), iced.ravel()
        # no depth is known on this grid: deep is water with no land next to it
        self.rough = np.where(self.wet, .5 * deep + .5 * iced, self.rough)
        self.costs = {}
        for m in ("land", "water", "air"):
            src, dst, days = (np.asarray(state["links"][m][k]) for k in ("src", "dst", "days"))
            if m == "water" and len(src):
                src, dst = src.astype(int), dst.astype(int)
                days = (days * KM_DAY / KM_DAY_BOAT * np.where(deep[src] | deep[dst], DEEP, 1.) * np.where(iced[src] | iced[dst], ICED, 1.)
                        / currents(dict(state["planet"] or {}), g, src, dst))
            self.costs[m] = src, dst, days
        # neighbours are whoever these peoples can reach: on foot and by water, or through the sky for those who live there
        used = {"land", "water"} | {medium(v["body"]) for v in state["groups"].values() if v.get("body")}
        used = [m for m in ("land", "water", "air") if m in used]
        self.src, self.dst = (np.concatenate([self.costs[m][k] for m in used]).astype(int) for k in (0, 1))
        self.days = np.concatenate([self.costs[m][2] for m in used]).astype(float)
        for where in list(self.ways.steps):
            self.ways.put(where, *self.costs[where])

    # -- what is in the cells ----------------------------------------------------------------------------------------
    def _heads(self, state):
        """(human-sized heads a cell, the same by kind)."""
        people = np.asarray(state["people"], float)
        n = len(people)
        units = {v["kind"]: scale(v["body"]) for v in state["groups"].values() if v.get("body")}
        by = np.array([people[i].ravel() / units[i] if i in units else np.zeros(people[i].size) for i in range(n)])
        g = state["grid"]
        by = by.reshape(n, g["h"] * g["w"])
        return by.sum(0), by

    def _within(self, state, where, c):
        """(cells, days) reachable from cell c in MOST_DAYS, kept until a way there changes (peoples.ice_follows)."""
        if where not in self.ways.steps:
            self.ways.put(where, *self.costs[where])
        return self.ways(where, c)

    def _culture(self, state, heads, rng, pairs):
        cells = len(heads)
        cul = np.array(state["culture"], float).reshape(3, cells)
        noise = rng.normal(0, DRIFT, (3, cells))
        alive = heads > 0
        had = (cul != 0).any(0)
        ease = 1 / (1 + self.days / 10)
        for _ in range(2):              # newcomers bring the ways of where they came from
            weight = np.where(had & alive, heads, 0.)[self.src] * ease
            total = np.bincount(self.dst, weight, cells)
            mean = np.array([np.bincount(self.dst, weight * cul[k][self.src], cells) for k in range(3)])
            mean /= np.maximum(total, 1e-12)
            new = alive & ~had & (total > 0)
            cul[:, new] = mean[:, new]
            had = had | new
        weight = np.where(had & alive, heads, 0.)[self.src] * ease
        total = np.bincount(self.dst, weight, cells)
        mean = np.array([np.bincount(self.dst, weight * cul[k][self.src], cells) for k in range(3)])
        mean /= np.maximum(total, 1e-12)
        # contact counts for as much as the others weigh beside one's own
        pull = CONTACT * total / np.maximum(total + heads, 1e-12)
        cul = np.where(alive, cul + pull * np.where(total > 0, mean - cul, 0) + noise, 0.)
        for (a, b), v in pairs.items():                     # trade is contact too
            gap = cul[:, b] - cul[:, a]
            cul[:, a] += .25 * v * gap
            cul[:, b] -= .25 * v * gap
        return cul

    # -- the step ----------------------------------------------------------------------------------------------------
    def step(self, state, years, rng):
        g = state["grid"]
        h, w = g["h"], g["w"]
        cells = h * w
        year = state.year
        draws = rng.random((8, _SPAN))
        heads, by_kind = self._heads(state)
        towns = {sid: t for sid, t in state.read("settlements").items()
                 if t.get("left") is None and t.get("people", 0) > 0 and 0 <= t.get("cell", -1) < cells}
        sids = sorted(towns, key=lambda s: (towns[s].get("n", 0), s))
        trade = _trade(state, set(sids))
        at_trade = {(towns[a]["cell"], towns[b]["cell"]): v for (a, b), v in trade.items()}
        cul = self._culture(state, heads, rng, at_trade)
        state["culture"] = cul.reshape(3, h, w).astype(np.float32)

        memory = dict(state["politics_memory"])
        before = np.asarray(memory["heads"], float)
        memory["heads"] = heads.astype(np.float32)
        polities = dict(state["polities"])
        leagues = dict(state["leagues"])
        relations = dict(state["relations"])
        held = lambda name, key: state.source(name, key) is not None      # the user's: left as it is
        kinds = [b for _, b in sorted({v["kind"]: v["body"] for v in state["groups"].values() if v.get("body")}.items())]
        names = {v["kind"]: v.get("species") for v in state["groups"].values()}
        tools = state.get("tools")
        records = (quality(tools)[FUNCTIONS.index("record")].ravel() if tools is not None else np.ones(cells))
        records = np.clip(np.round(records), 0, 2).astype(int)
        carry = state.get("tool_reach")
        carry = np.ones(cells) if carry is None else np.asarray(carry, float).ravel()
        better = state.get("tool_food")
        better = np.ones(cells) if better is None else np.asarray(better, float).ravel()

        def reach(sid):
            c = towns[sid]["cell"]
            wide = HERD_WIDE if towns[sid].get("surplus") == "herds" else 1
            return min(REACH_DAYS[records[c]] * max(carry[c], 1) * wide, MOST_DAYS)

        def around(sid):
            t = towns[sid]
            i = t.get("kind", 0)
            return self._within(state, medium(kinds[i]) if i < len(kinds) else "land", t["cell"])

        # who belongs to whom: the polities' own lists are the truth, so the user's changes hold
        owner = {}
        for pid in sorted(polities, key=lambda p: (not held("polities", p), polities[p].get("n", 0), p)):
            p = dict(polities[pid])
            p["n"] = number(pid, p)
            if p["n"] < 10 ** 6:
                memory["polity"] = max(memory["polity"], p["n"])
            p.setdefault("name", f"Polity {p['n']}")
            p.setdefault("founded", year)
            p["settlements"] = [s for s in p.get("settlements", []) if s in towns and s not in owner]
            for s in p["settlements"]:
                owner[s] = pid
            polities[pid] = p
            if not p["settlements"] and not held("polities", pid):
                del polities[pid]
        unit_of = {s: owner.get(s, s) for s in sids}
        size = lambda s: towns[s]["people"]

        # what each cell suffers. No measure here tops out early, or every quarrel would look alike.
        dry = np.clip((.4 - self.water) / .4, 0, 1)
        shock = np.zeros(cells)
        if len(by_kind):
            codes = np.asarray(state["shock"]).reshape(len(by_kind), cells)
            age = year - np.asarray(state["shock_year"]).reshape(len(by_kind), cells)
            # a drought takes up to twice what a hard winter does, more the drier the land; its memory halves in 50 years
            bad = np.select([codes == 1, (codes == 2) | (codes == 4)], [.5 + .5 * dry, .5], 0.)
            shock = np.where((age < STEP) & (by_kind > 0), bad * .5 ** (age / 50), 0.).max(0)
        harm = state.get("harm")
        if harm is not None:        # all a harvest peoples.py can lose (.6), or one person in twenty, is as bad as it gets
            harm = np.asarray(harm, float)
            shock = np.maximum(shock, np.clip(np.maximum(harm[0] / .6, harm[1] / .05), 0, 1).ravel())
        hungry = np.clip((before - heads) / np.maximum(before, 1) / .3, 0, 1)
        load = heads / (self.area * np.maximum(self.food, .05))
        usual = np.ones(cells)          # the usual load, the sea against the sea and the land against the land
        for part in (self.wet, ~self.wet):
            if (heads[part] > 0).any():
                usual[part] = np.median(load[part & (heads > 0)])
        # the share of a cell's load beyond twice the usual: a half at four times it, never quite all
        crowd = np.clip(1 - 2 * np.maximum(usual, 1e-12) / np.maximum(load, 1e-12), 0, 1)
        stocks = state.get("stocks")
        ore = self.ore
        if stocks is not None and len(stocks):
            ore = ore * np.asarray(stocks, float).reshape(len(stocks), cells).min(0)

        def seat(uid, members):
            old = polities.get(uid, {}).get("centre")
            top = max(members, key=size)
            return old if old in members and size(top) < 2 * size(old) else top

        def territory(units):
            """(unit index a cell, -1 nobody): polities by the reach of their centre, others their own cell."""
            lab = np.full(cells, -1)
            best = np.full(cells, np.inf)
            for u, (uid, members) in enumerate(units):
                if uid not in polities:
                    continue
                centre = seat(uid, members)
                far = reach(centre)
                for s in members:               # its own places, and what the centre's rule reaches
                    lab[towns[s]["cell"]], best[towns[s]["cell"]] = u, 0
                got, days = around(centre)
                take = (days <= far) & (days < best[got]) & (heads[got] > 0)
                lab[got[take]], best[got[take]] = u, days[take]
            for u, (uid, members) in enumerate(units):
                if uid not in polities:
                    c = towns[uid]["cell"]
                    if lab[c] < 0 or best[c] > 0:
                        lab[c], best[c] = u, 0
            return lab

        def grouped():
            out = {}
            for s in sids:
                out.setdefault(unit_of[s], []).append(s)
            return list(out.items())

        units = grouped()
        lab = territory(units)
        U = len(units)
        where = lab >= 0
        L, hw = lab[where], np.maximum(heads[where], 1e-9)
        n_heads = np.bincount(L, hw, U)
        mean = lambda a: np.bincount(L, a[where] * hw, U) / np.maximum(n_heads, 1e-9)
        u_hunger, u_crowd, u_shock = mean(hungry), mean(crowd), mean(shock)
        u_dry, u_ore = mean(dry), np.bincount(L, ore[where], U) / np.maximum(np.bincount(L, None, U), 1)
        u_out = np.bincount(L, self.way_out[where] * 1., U) > 0
        u_river = np.bincount(L, self.river[where] * 1., U) > 0
        u_cul = np.array([mean(cul[k]) for k in range(3)]).reshape(3, U)
        u_differ = np.sqrt(sum(np.maximum(mean(cul[k] ** 2) - u_cul[k] ** 2, 0) for k in range(3)))
        u_kind = np.array([towns[max(m, key=size)].get("kind", 0) for _, m in units], int).reshape(U)
        u_record = np.array([records[towns[max(m, key=size)]["cell"]] for _, m in units], int).reshape(U)
        u_strength = np.bincount(L, (heads * better)[where], U)
        top = [towns[max(m, key=size)] for _, m in units]
        u_sea = np.array([medium(kinds[t["kind"]]) == "water" if t.get("kind", 0) < len(kinds) else False
                          for t in top], bool)
        u_herds = np.array([t.get("surplus") == "herds" for t in top], bool)
        u_holds = np.array(HOLDS)[u_record] * np.where(u_herds, HERD_HOLD, 1)

        # neighbours: units whose lands touch
        a, b = lab[self.src], lab[self.dst]
        touch = (a >= 0) & (b >= 0) & (a < b)
        key = a[touch] * U + b[touch]
        order = np.argsort(key, kind="stable")
        key, days, rough = key[order], self.days[touch][order], np.maximum(self.rough[self.src], self.rough[self.dst])[touch][order]
        first = np.flatnonzero(np.r_[True, key[1:] != key[:-1]]) if len(key) else np.zeros(0, int)
        A, B = np.divmod(key[first], max(U, 1))
        d_min = np.minimum.reduceat(days, first) if len(first) else np.zeros(0)
        d_rough = np.minimum.reduceat(rough, first) if len(first) else np.zeros(0)
        P = len(A)

        index = {uid: u for u, (uid, _) in enumerate(units)}
        allies = {}
        for lg in leagues.values():
            for m in lg.get("members", []):
                allies.setdefault(m, set()).update(x for x in lg["members"] if x != m)
        t_pair = np.zeros(P)
        flows = {}
        for (x, y), v in trade.items():
            i, j = sorted((index[unit_of[x]], index[unit_of[y]]))
            if i != j:
                flows[i, j] = max(flows.get((i, j), 0), v)
        grudge, truce, force = np.zeros(P), np.zeros(P, bool), [None] * P
        ids = [u[0] for u in units]
        called = {uid: polities[uid]["name"] if uid in polities else towns[uid].get("name", uid) for uid in ids}
        pair_keys = []
        for n, (i, j) in enumerate(zip(A.tolist(), B.tolist())):
            k = f"{ids[i]}|{ids[j]}"
            if k not in relations and f"{ids[j]}|{ids[i]}" in relations:
                k = f"{ids[j]}|{ids[i]}"
            pair_keys.append(k)
            r = relations.get(k)
            if r:
                grudge[n] = r.get("grievance", 0) * .5 ** (STEP / GRUDGE)
                truce[n] = r.get("truce_until", 0) > year
                force[n] = r.get("force")
            t_pair[n] = flows.get((i, j), 0)
        strong = np.maximum(u_strength[A], u_strength[B])
        weak = np.minimum(u_strength[A], u_strength[B])
        gap = np.sqrt(((u_cul[:, A] - u_cul[:, B]) ** 2).sum(0))
        other = u_kind[A] != u_kind[B]
        unequal = np.log(np.maximum(strong / np.maximum(weak, 1) / 1.5, 1))      # by ratios: 10 to 1, then 100 to 1
        factors = {
            "hunger": np.maximum(u_hunger[A], u_hunger[B]),
            "crowding": np.maximum(u_crowd[A], u_crowd[B]),
            "drought": np.maximum(u_shock[A], u_shock[B]),
            "water": np.maximum(u_dry[A], u_dry[B]),
            "materials": 1 - np.exp(-np.abs(u_ore[A] - u_ore[B]) / .3),
            "blocked routes": (u_out[A] != u_out[B]) * 1.,
            "strong beside weak": unequal / (1 + unequal),
            "old grievance": np.clip(grudge, 0, 1),
            "trade": t_pair,
            "kinship": np.where(other, 0, np.clip(1 - gap / KIN, 0, 1)),
            "distance": np.clip(d_min / MOST_DAYS, 0, 1),
            "hard ground": d_rough,
        }
        _, tension = chance(factors)       # what the situation alone holds, whatever the user's settings make of it
        warlike = state.setting("warlike") or {}
        temper = np.array([warlike.get(uid, warlike.get(names.get(int(u_kind[u])), 1.)) for u, uid in enumerate(ids)], float)
        p_war = np.minimum(tension * float(state.setting("conflict")) * temper.reshape(U)[A] * temper.reshape(U)[B], 1)
        for n in range(P):
            if ids[B[n]] in allies.get(ids[A[n]], ()):
                p_war[n] *= .2

        strife = np.zeros((3, cells))
        used = set()        # units already changed this step

        def hurt(mask, lost, killed, fled):
            """Shares over the century, as shares each 10 years."""
            for k, share in enumerate((lost, killed, fled)):
                strife[k][mask] = np.maximum(strife[k][mask], 1 - (1 - share) ** (10 / STEP))

        def places(u):
            return [str(towns[max(units[u][1], key=size)]["cell"])]

        def new_polity(members, why, what):
            n = memory["polity"] + 1
            while f"polity_{n}" in polities or held("polities", f"polity_{n}"):     # the user may have taken an id
                n += 1
            memory["polity"], pid = n, f"polity_{n}"
            polities[pid] = {"n": n, "name": f"Polity {n}", "founded": year, "settlements": list(members)}
            for s in members:
                unit_of[s] = pid
            state.event(f"Polity {n} {what}", "joining paid more than standing alone", why, subjects=[pid],
                        places=[str(towns[members[0]]["cell"])])
            return pid

        # -- war, or the settling of it -----------------------------------------------------------------------------
        facts = lambda n: {k: float(v[n]) for k, v in factors.items()}
        at_sea = u_sea[A] & u_sea[B]
        words = lambda n: SEA_WORDS if at_sea[n] else WORDS
        fought = {}
        for n in np.argsort(-p_war, kind="stable").tolist():
            i, j = int(A[n]), int(B[n])
            k = pair_keys[n]
            draw = draws[0][(i * 7919 + j) % _SPAN]
            war = force[n] == "war" or (force[n] != "peace" and not truce[n] and draw < p_war[n])
            if not war or i in used or j in used:
                if not war and not truce[n] and force[n] != "peace" and p_war[n] >= .15 and draws[1][(i * 7919 + j) % _SPAN] < .5:
                    fought[n] = {"truce_until": year + TRUCE, "grievance": grudge[n] / 2}
                    state.event(f"{called[ids[i]]} and {called[ids[j]]} made a treaty",
                                "the tension was settled without war", _causes(facts(n), words=words(n)), subjects=[ids[i], ids[j]],
                                places=places(i))
                continue
            used.update((i, j))
            rough = factors["hard ground"][n]
            sa, sb = (u_strength[x] + .5 * sum(u_strength[index[m]] for m in allies.get(ids[x], ()) if m in index)
                      for x in (i, j))
            hi, lo = (i, j) if sa >= sb else (j, i)
            s_hi, s_lo = max(sa, sb), min(sa, sb) * (1 + rough)
            wins = draws[2][(i * 7919 + j) % _SPAN] < s_hi / max(s_hi + s_lo, 1e-9)
            winner, loser = (hi, lo) if wins else (lo, hi)
            u = draws[3][(i * 7919 + j) % _SPAN]
            border = np.zeros(cells, bool)
            for one, two in ((winner, loser), (loser, winner)):
                m = (lab[self.src] == one) & (lab[self.dst] == two)
                border[self.src[m]] = True
            lost_side, won_side = border & (lab == loser), border & (lab == winner)
            killed, fled = .02 + .06 * u, .05 + .15 * u
            hurt(lost_side, .3 + .3 * u, killed, fled)
            hurt(won_side, .15, killed / 3, fled / 4)
            fought[n] = {"truce_until": year + TRUCE // 2, "grievance": 1., "last_war": year}
            dead = (heads * killed)[lost_side].sum() + (heads * killed / 3)[won_side].sum()
            gone = (heads * fled)[lost_side].sum() + (heads * fled / 4)[won_side].sum()
            results = [_because("people lost", dead, unit="people"), _because("people fled", gone, unit="people")]
            names_ = called[ids[i]], called[ids[j]]
            state.event(f"War between {names_[0]} and {names_[1]}", "the causes outweighed what held them back",
                        _causes(facts(n), results, words(n)), subjects=[ids[i], ids[j]], places=places(loser))
            if t_pair[n] > 0:
                state.event(f"Trade between {names_[0]} and {names_[1]} was cut", "war",
                            [_because("war", 1, unit="fact", frm={"planet": "war"})], subjects=[ids[i], ids[j]])
            # borders: the loser's places beside the winner, within its reach, change hands
            wid, lid = ids[winner], ids[loser]
            mine = units[winner][1]
            centre = seat(ids[winner], mine)
            got, far = around(centre)
            near = set(got[far <= reach(centre)].tolist())
            taken = [s for s in units[loser][1] if towns[s]["cell"] in near
                     and (border[towns[s]["cell"]] or sa > 3 * sb or sb > 3 * sa)]
            if not taken or held("polities", lid) or held("polities", wid):
                continue
            if wid not in polities:
                wid = new_polity(mine, _causes(facts(n), words=words(n)), "was formed by conquest")
            else:
                polities[wid] = {**polities[wid], "settlements": list(polities[wid]["settlements"])}
            for s in taken:
                unit_of[s] = wid
            polities[wid]["settlements"] += taken
            whole = len(taken) == len(units[loser][1])
            if lid in polities:
                if whole:
                    del polities[lid]
                else:
                    polities[lid] = {**polities[lid], "settlements": [s for s in units[loser][1] if s not in taken]}
            state.event(f"{polities[wid]['name']} took "
                        + (f"all of {names_[0] if loser == i else names_[1]}" if whole else
                           f"{len(taken)} of the places of {names_[0] if loser == i else names_[1]}"),
                        "the border moved after war", [_because("stronger side's strength over weaker", max(sa, sb) / max(min(sa, sb), 1),
                                                              1, "times", frm={"planet": "people"})],
                        subjects=[wid, lid], places=[str(towns[taken[0]]["cell"])])

        # -- joining -----------------------------------------------------------------------------------------------
        threat = np.zeros(U)        # how much stronger the strongest neighbour is
        for x, y in ((A, B), (B, A)):
            np.maximum.at(threat, x, np.clip((u_strength[y] / np.maximum(u_strength[x], 1) - 1) / 2, 0, 1))
        shared = u_river[A] & u_river[B]
        store = np.maximum(u_dry[A] + u_shock[A], u_dry[B] + u_shock[B])
        ease = 1 - np.clip(d_min / np.minimum(np.array(REACH_DAYS)[np.maximum(u_record[A], u_record[B])], MOST_DAYS), 0, 1)
        gain = (.6 + .8 * ease + .6 * shared + .8 * np.maximum(threat[A], threat[B]) + .6 * np.minimum(store, 1)
                - 1.5 * np.clip(gap / KIN, 0, 1) - 1.5 * other - 1.0 * factors["old grievance"] - .5 * factors["hard ground"])
        together = n_heads[A] + n_heads[B]
        holds = np.maximum(u_holds[A], u_holds[B])
        p_join = np.where((together <= holds) & (ease > 0), JOIN / (1 + np.exp(-3 * (gain - 1.2))), 0)
        for n in np.argsort(-p_join, kind="stable").tolist():
            i, j = int(A[n]), int(B[n])
            if i in used or j in used or n in fought or draws[4][(i * 7919 + j) % _SPAN] >= p_join[n]:
                continue
            big, small = (i, j) if (ids[i] in polities, n_heads[i]) >= (ids[j] in polities, n_heads[j]) else (j, i)
            bid, sid_ = ids[big], ids[small]
            if held("polities", bid) or held("polities", sid_):
                continue
            # the joined must lie within reach of the new centre
            centre = seat(bid, units[big][1] + units[small][1])
            got, far = around(centre)
            near = set(got[far <= reach(centre)].tolist())
            if any(towns[s]["cell"] not in near for s in units[big][1] + units[small][1]):
                continue
            used.update((i, j))
            why = [_because("they are within easy reach", ease[n])]
            if shared[n]:
                why.append(_because("they share a river", 1, unit="fact"))
            for label, value in (("a stronger neighbour threatens", max(threat[i], threat[j])),
                                 ("pooled food stores carry them through bad years", min(store[n], 1))):
                if value > .05:
                    why.append(_because(label, value))
            why += [_because(words(n)[k], v, role="helped" if k == "kinship" else "held back")
                    for k, v in facts(n).items() if k in ("kinship", "distance", "hard ground") and v > .05]
            if bid not in polities:
                new_polity(units[big][1] + units[small][1], why, "was formed")
                continue
            polities[bid] = {**polities[bid], "settlements": polities[bid]["settlements"] + units[small][1]}
            for s in units[small][1]:
                unit_of[s] = bid
            if sid_ in polities:
                old = polities.pop(sid_)["name"]
                state.event(f"{old} and {polities[bid]['name']} united", "joining paid more than standing alone", why,
                            subjects=[bid, sid_], places=places(small))

        # -- inside a polity: splits and unrest ----------------------------------------------------------------------
        for u, (pid, members) in enumerate(units):
            if pid not in polities or u in used or held("polities", pid) or len(polities[pid]["settlements"]) < 2:
                continue
            members = polities[pid]["settlements"]
            centre = seat(pid, members)
            got, far = around(centre)
            days_to = dict(zip(got.tolist(), far.tolist()))
            limit = reach(centre)
            over = n_heads[u] / u_holds[u]
            mixed = np.mean([towns[s].get("kind", 0) != towns[centre].get("kind", 0) for s in members])
            differ = min(u_differ[u] / KIN + mixed, 1)
            inner = {"hunger": float(u_hunger[u]), "crowding": float(u_crowd[u]), "drought": float(u_shock[u]),
                     "water": float(u_dry[u])}
            trouble = dict(inner, **{"strong beside weak": 0., "old grievance": float(min(differ + max(over - 1, 0), 1)),
                                     "kinship": float(max(1 - differ, 0)) * .5})
            p_in = float(chance(trouble)[1]) * float(state.setting("conflict")) * float(temper[u])
            unrest = draws[5][(u * 7919) % _SPAN] < p_in
            gone = [s for s in members if s != centre and days_to.get(towns[s]["cell"], np.inf) > limit]
            why = []
            if gone:
                why.append(_because("they lie beyond the reach of its centre", len(gone), unit="places",
                                    frm={"planet": "travel"}))
            if over > 1:
                why.append(_because("more people than its records can manage", n_heads[u], u_holds[u], "people"))
            if differ > .7:
                why.append(_because("its parts have grown unlike each other", differ))
            if unrest or over > 1 or differ > .7:
                if unrest:
                    cell_mask = lab == u
                    share = draws[3][(u * 7919) % _SPAN]
                    hurt(cell_mask, .1 + .2 * share, .01 + .03 * share, .02 + .05 * share)
                    state.event(f"Unrest inside {polities[pid]['name']}", "hardship or difference within one rule",
                                _causes({k: v for k, v in inner.items()}, why
                                        + [_because("people lost", (heads * (.01 + .03 * share))[cell_mask].sum(), unit="people")],
                                        SEA_WORDS if u_sea[u] else WORDS),
                                subjects=[pid], places=places(u))
                if over > 1 or differ > .7 or draws[6][(u * 7919) % _SPAN] < .5:
                    rest = sorted((s for s in members if s != centre),
                                  key=lambda s: (-days_to.get(towns[s]["cell"], np.inf), s))
                    gone = list(dict.fromkeys(gone + rest[:max(len(members) // 2, 1)]))
            # herders need not rebel to be gone: the farthest place just drives its herds off
            if u_herds[u] and draws[6][(u * 7919 + 1) % _SPAN] < HERD_LEAVE:
                far_first = sorted((s for s in members if s != centre),
                                   key=lambda s: (-days_to.get(towns[s]["cell"], np.inf), s))
                gone = list(dict.fromkeys(gone + far_first[:1]))
                why.append(_because("their herds walk with them, so they can leave", 1, unit="fact",
                                    frm={"planet": "food"}))
            if not gone:
                continue
            why = why or [_because("unrest", 1, unit="fact", frm={"planet": "war"})]
            keep = [s for s in members if s not in gone]
            polities[pid] = {**polities[pid], "settlements": keep}
            for s in gone:
                unit_of[s] = s
            if len(gone) > 1:
                made = new_polity(gone, why, f"split from {polities[pid]['name']}")
                relations[f"{pid}|{made}"] = {"a": pid, "b": made, "grievance": .7 if unrest else .2,
                                              "truce_until": year + STEP, "chance": 0., "factors": {}}
            else:
                state.event(f"A place left {polities[pid]['name']}", "it could not be held", why, subjects=[pid, gone[0]],
                            places=[str(towns[gone[0]]["cell"])])
        for pid in list(polities):
            if len(polities[pid]["settlements"]) < 2 and not held("polities", pid):
                for s in polities[pid]["settlements"]:
                    unit_of[s] = s
                state.event(f"{polities[pid]['name']} came apart", "too few places were left under it",
                            [_because("places left", len(polities[pid]["settlements"]), 2, "places")], subjects=[pid])
                del polities[pid]

        # -- what stands now ---------------------------------------------------------------------------------------
        units = grouped()
        lab2 = territory(units)
        shown = np.array([polities[uid]["n"] if uid in polities else -towns[uid].get("n", 0) for uid, _ in units] + [0])
        terr, waters = shown[lab2], np.zeros(cells, bool)
        for u, (uid, members) in enumerate(units):
            if uid not in polities:
                continue
            for s in members:           # a land people with boats also holds the water off its harbours
                c, i = towns[s]["cell"], towns[s].get("kind", 0)
                if not self.harbour[c] or (i < len(kinds) and medium(kinds[i]) != "land"):
                    continue
                j, x = divmod(c, w)
                for d in (b * w + a % w for b in range(max(j - 1, 0), min(j + 2, h)) for a in (x - 1, x, x + 1)
                          if g["wrap"] or 0 <= a < w):
                    if self.open_water[d] and lab2[d] < 0:
                        terr[d], waters[d] = shown[u], True
        state["territory"] = terr.reshape(h, w).astype(np.int32)
        state["waters"] = waters.reshape(h, w)
        where2 = lab2 >= 0
        ppl = np.bincount(lab2[where2], heads[where2], len(units))
        strength = {}
        for u, (uid, members) in enumerate(units):
            strength[uid] = float(np.sum((heads * better)[lab2 == u])) if uid in polities else float(sum(map(size, members)))
            if uid in polities and not held("polities", uid):
                centre = seat(uid, members)
                polities[uid] = {**polities[uid], "settlements": members, "centre": centre, "people": float(ppl[u]),
                                 "kinds": sorted({towns[s].get("kind", 0) for s in members})}

        # relations: kept while there is something to remember or to fear
        kept = {k: r for k, r in relations.items()
                if held("relations", k) or r.get("force") or r.get("truce_until", 0) > year
                or r.get("grievance", 0) * .5 ** (STEP / GRUDGE) > .05 and r.get("a") in strength and r.get("b") in strength}
        kept = {k: dict(r, grievance=r.get("grievance", 0) if held("relations", k) else
                        r.get("grievance", 0) * .5 ** (STEP / GRUDGE)) for k, r in kept.items()}
        live = set(strength)
        for n in range(P):
            i, j, k = ids[A[n]], ids[B[n]], pair_keys[n]
            if held("relations", k) or i not in live or j not in live:
                continue
            if n not in fought and k not in kept and not tension[n] > 0:     # nothing to quarrel over: not kept
                continue
            r = dict(kept.get(k) or {"grievance": 0., "truce_until": 0})
            if at_sea[n]:
                r["sea"] = True
            r.update(a=i, b=j, chance=round(float(p_war[n]), 4),
                     factors={x: round(float(v[n]), 3) for x, v in factors.items() if v[n] > .005})
            r.update({x: float(y) for x, y in fought.get(n, {}).items()})
            kept[k] = r
        state["relations"] = kept

        self._leagues(state, leagues, memory, polities, strength, A, B, ids, u_out, u_river, flows, kept, draws, held)
        state["leagues"] = leagues
        state["polities"] = polities
        state["politics_memory"] = memory
        state["strife"] = strife.reshape(3, h, w).astype(np.float32)

    def _leagues(self, state, leagues, memory, polities, strength, A, B, ids, u_out, u_river, flows, relations, draws, held):
        year = state.year
        near = {}
        water = {uid: (bool(u_out[u]), bool(u_river[u])) for u, uid in enumerate(ids)}
        trade = {frozenset((ids[i], ids[j])): v for (i, j), v in flows.items()}
        for x, y in zip(A.tolist(), B.tolist()):
            a, b = ids[x], ids[y]
            if a in polities and b in polities:
                near.setdefault(a, set()).add(b)
                near.setdefault(b, set()).add(a)
        threatens = lambda t, m: t in polities and m in near.get(t, ()) and strength[t] > 1.5 * strength[m]
        warring = lambda a, b: any(r and r.get("last_war") == year for r in (relations.get(f"{a}|{b}"), relations.get(f"{b}|{a}")))
        taken = set()
        for lid in sorted(leagues, key=lambda k: (leagues[k].get("n", 0), k)):
            lg = dict(leagues[lid])
            memory["league"] = max(memory["league"], lg.get("n", 0))
            if held("leagues", lid):
                taken.update(lg.get("members", []))
                continue
            members = [m for m in lg.get("members", []) if m in polities and m not in taken]
            why, factor = None, None
            if any(warring(a, b) for a in members for b in members if a < b):
                why, factor = "its members went to war", "war between members"
            elif lg.get("reason") == "threat":
                if not any(threatens(lg.get("against"), m) for m in members):
                    why, factor = "the threat it was made against is gone", "threat left"
            elif trade and not any(trade.get(frozenset((a, b))) for a in members for b in members if a < b):
                why, factor = "its members no longer trade", "trade left"
            if why is None and len(members) < 2:
                why, factor = "too few members were left", "members left"
            if why:
                del leagues[lid]
                state.event(f"{lg.get('name', lid)} ended", why, [_because(factor, 0, 1, "fact", frm={"planet": "politics"})],
                            subjects=[lid, *members])
                continue
            lg["members"] = members
            leagues[lid] = lg
            taken.update(members)

        def form(members, reason, why, against=None):
            n = memory["league"] + 1
            while f"league_{n}" in leagues or held("leagues", f"league_{n}"):
                n += 1
            memory["league"], lid = n, f"league_{n}"
            leagues[lid] = {"n": n, "name": f"League {n}", "members": members, "reason": reason, "against": against,
                            "founded": year}
            taken.update(members)
            state.event(f"League {n} was formed", "against a shared threat" if reason == "threat" else "for shared trade",
                        why, subjects=[lid, *members])

        for t in sorted(near, key=lambda p: -strength[p]):
            weak = sorted(m for m in near[t] if m not in taken and threatens(t, m))
            if len(weak) > 1 and draws[7][polities[t]["n"] % _SPAN] < .5:
                form(weak, "threat", [_because(f"{polities[t]['name']} is this many times as strong as the strongest of them",
                                               strength[t] / max(max(strength[m] for m in weak), 1), 1.5, "times",
                                               frm={"planet": "politics"})],
                     against=t)
        for a in sorted(near):
            for b in sorted(near[a]):
                if a >= b or a in taken or b in taken:
                    continue
                v = trade.get(frozenset((a, b)), 0)
                r = relations.get(f"{a}|{b}") or relations.get(f"{b}|{a}") or {}
                # with no trade module, a shared river is what they have to trade along
                if r.get("chance", 0) < .1 and (v > .3 or not trade and water[a][1] and water[b][1]) and \
                        draws[7][(polities[a]["n"] * 31 + polities[b]["n"]) % _SPAN] < .2:
                    form([a, b], "trade", [_because("they trade much", v) if v else _because("they share a river", 1, unit="fact")])
