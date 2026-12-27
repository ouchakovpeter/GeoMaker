"""Why people move and what they bring: a module for engine.py, after Population (and hazards, tools), before Settlements.

    mods = [Environment(scene), Transport(), Population(), *migration.modules(world), Settlements()]
    now["moves"][mid]    {"kind", "from", "to" (cells), "people", "returned", "stayed", "total", "since", "last",
                          "shares": {cause: share of this move}, "carried", "left_behind": {item: why}, "because", "why_not"}
    now["meetings"][id]  {"a", "b" (group ids), "since", "last", "how", "shares": {how: 0 to 1}, "because", "why_not"}
    now["lines"][gid]    {"kind", "born", "heads", "variety" (0 to 1), "sick": {pool: 0 to 1}, "met", "apart": {gid: years},
                          "distinct", "body": {trait: value}}
    now["labels"][gid]   a neutral name for a group; only the user changes it once given
    now["items"]         {key: {"name", "sort": "crop" | "animal" | "skill"}}, in the order of the next two
    now["carried"]       (items, h, w) 1 where it is held        now["bred"] (2, items, h, w) °C and latitude it is bred for
    now["bodies"]        (TRAITS, kinds, h, w)                    now["shift"] what Population should do next
    why(eng, year, mid), why_not(eng, year, kind_number, cell)

The module is "migration", off unless the setting "migration.on" is True. It only writes its own states, so no history
changes until peoples.py reads "shift" (see apply). The user edits any entry with eng.edit (None removes it), locks it
with eng.lock, and adds a standing move with eng.edit(year, "moves", "mine", {"kind": 0, "from": c, "to": d, "people": n}).

Every number below without a source is an assumption of this model. Nothing here ranks peoples: what happens between two
follows from how many they are, how crowded, how they live and what each has lived with.
Known gaps: cells are hundreds of km wide, so only large islands count and a highland is its cell's mean height; floods and
eruptions are told apart from other hazards only by whether a large river runs there; bodies and carried things change
nothing about how many the land feeds. Sources are cited from memory for their main claim, not re-read.
"""
import numpy as np

from engine import Module
from peoples import HUMAN, SPREAD, _groups_of, _walking, capacity, cause, mass, open_sea, scale, sourced, tended

STEP = 50
# -- moving ----------------------------------------------------------------------------------------------------------
# how strongly each push drives people out, 0 to 1 when it is at its worst
PUSH = {"hunger": .8, "crowding": .5, "worn soil": .4, "drought": .6, "flood": .5, "eruption or other hazard": .6,
        "cold": .4, "conflict": .5, "sickness": .3}
PULL = {"rich fishing": .5, "empty good land": .5, "materials": .3, "kin already there": .3}
CURIOUS = .03           # some go anyway
MOVING = .15            # the most of a cell's people who leave in one step
# about a quarter to a third of Europe's emigrants to America came back (Wyman 1993, Round-Trip to America); more do
# when what drove them out passes
RETURN, RETURN_PASSING = .2, .4
PASSING = ("drought", "flood", "eruption or other hazard", "cold", "sickness")
BY_PEOPLES = "crowding"     # peoples.py already moves the crowded, so "shift" leaves this share to it
KEPT = 40               # moves recorded for a kind each step, the largest
NOTED = 3               # of those, new ones told as events
FORGOTTEN = 500         # years after which a move nobody makes leaves the list
# -- carrying --------------------------------------------------------------------------------------------------------
# A crop must be bred anew for another warmth or day length, so it goes slower north to south than east to west
# (Diamond 1997). Maize took some 3,000 years from Mexico to the north-east of America (Smith 1989); farming crossed
# Europe at about 1 km a year (Ammerman & Cavalli-Sforza 1971). The years a degree are chosen to sit between.
BREED_DEGREE, BREED_LAT = 100., 100.
ARISE = 1000.           # years for something to be worked out somewhere, if nowhere has it
AGAIN = 5_000_000.      # years a cell, to work it out again on its own
# Small cut-off groups lose skills (Henrich 2004; Tasmania, some 4,000 people, gave up bone tools and fishing)
CUT_OFF, FORGET = 5000., 2000.      # human heads; years on average before a thing is lost
# -- meeting and sickness --------------------------------------------------------------------------------------------
DENSE = 1.              # human-sized heads a km2 at which crowd sickness is at its worst
BREEDS = 1000.          # years of crowding and tamed animals for such sicknesses to build up
# 50 to 95 % died within 150 years of contact in the Americas, from sickness together with war and hunger (Koch et al.
# 2019, Quaternary Science Reviews). This is the sickness part when one side has lived with none of it.
DEADLY = .6
ACROSS_KINDS = .3       # most sicknesses keep to their own species
# -- bodies ----------------------------------------------------------------------------------------------------------
TRAITS = ("thin air", "cold", "heat", "dark skin or cover", "gravity", "size")
# generations for about two thirds of the change. Tibetan and Andean highlanders: thousands of years (Huerta-Sanchez et
# al. 2014, Nature); skin colour: some thousands (Wilde et al. 2014, PNAS); red deer on Jersey fell to a sixth of their
# weight within 6,000 years (Lister 1989, Nature)
TAU = np.array([200., 500., 500., 300., 500., 500.])
GENERATION = 25.        # years at 60 kg; other bodies by mass^.25
FLOW = .002             # share of a cell's makeup that comes from its neighbours each step; more would swamp any adaptation
ISLAND_KM2 = 500_000.   # land smaller than this is an island (Foster 1964; Van Valen 1973: large shrink, small grow)
# -- small groups and long parting -----------------------------------------------------------------------------------
FRAGILE = 200.          # heads under which a whole group may die out
DISTINCT = 100.         # generations apart before two peoples of a kind are clearly different
HOW = ("mixing", "trading", "living side by side", "pushing out")


def modules(world):
    """The module to add to an Engine; none unless "migration.on" is True."""
    return [Migration()] if world.data["settings"].get("migration.on") is True else []


def apply(shift, year, i, people, band, source=None, fed=None):
    """For Population: move kind i's `people` (h, w) and `band`, in place, as `shift` says, if it was made in `year`.
    `source`, when kept, takes where the people of newly entered cells came from (peoples.sourced). `fed`: cells with
    anything to eat as Population sees them now (ice on the way): nobody moves to the others."""
    if not shift or shift["year"] != year:
        return
    n, b = people.ravel(), band.ravel()         # views: the arrays are whole
    for k, group, share in shift["loss"]:
        if k == i:
            n[b == group] *= 1 - share
    moves = [m for m in shift["moves"] if m[0] == i and n[m[1]] > 0 and (fed is None or fed[m[2]])]
    if moves:
        src, dst = (np.array([m[c] for m in moves], int) for c in (1, 2))
        gone = n[src] * np.array([m[3] for m in moves])
        new = b[dst] == 0
        b[dst[new]] = b[src[new]]
        np.subtract.at(n, src, gone)
        np.add.at(n, dst, gone)
        np.maximum(n, 0, out=n)
        if source is not None:
            sourced(source, src, dst, gone)


class Migration(Module):
    name = "migration"
    needs = ("environment", "transport", "population")
    step_years = STEP
    reads = ("grid", "planet", "land", "elevation", "temperature", "coldest", "warmest", "rain", "water", "river_flow",
             "food", "food_why", "food_note", "food_held", "gathered_share", "herded_share", "animals", "resources",
             "materials", "links", "people", "farming", "band", "groups", "worked", "crop", "shock", "shock_year",
             "sea_ice")
    uses = ("harm", "cooling", "soil", "tool_food", "farm_factor", "reach")
    writes = ("moves", "meetings", "lines", "labels", "items", "carried", "bred", "progress", "bodies", "lived", "shift")
    shares = ("moves", "meetings", "lines", "shift")     # every entry is made anew, never changed in place

    # -- the planet, once ---------------------------------------------------
    def start(self, state, rng):
        g = state["grid"]
        h, w = g["h"], g["w"]
        land = np.asarray(state["land"], bool)
        picked = state.engine.world.data["settings"].get("population.peoples") or []
        self.kinds = [dict(x["kind"]) for x in picked] or [dict(HUMAN)]
        self.cap = [capacity(state, k) for k in self.kinds]
        p = dict(state["planet"] or {})
        lat = np.repeat(np.asarray(g["lat"], float)[:, None], w, 1)
        temp = np.asarray(state["temperature"], float)
        why, zero = state["food_why"], np.zeros((h, w))
        at = lambda d, k: np.asarray(d.get(k, zero), float)
        flow = np.asarray(state["river_flow"], float)
        fish = np.maximum(at(why, "fish"), np.asarray(state["resources"].get("fish", zero), float))
        coast = land & np.logical_or.reduce([np.roll(~land, s, a) for s in (1, -1) for a in (0, 1)])
        pot = zero
        for m in state["materials"].values():
            pot = np.maximum(pot, np.asarray(m["potential"], float) * np.asarray(m["access"], float))

        # things to carry: (key, name, sort, where the climate fits it, where it can first be got)
        items = [(k, k, "crop", at(why, k) > .02, at(why, k) > .02) for k in ("wheat", "rice", "maize") if at(why, k).any()]
        if not items and at(state, "food").any():
            items = [("crop", "local crops", "crop", at(state, "food") > .05, at(state, "food") > .05)]
        beasts = state["animals"]
        for key, name, uses in (("herd", "herd animals", ("meat", "milk")), ("mount", "carrying animals", ("carry",))):
            native = np.maximum.reduce([at(beasts, u) for u in uses]) > .3
            if native.any():                    # a tamed animal lives where there is grazing, or near its wild home
                items.append((key, name, "animal", native | (at(why, "pasture") > .02), native))
        everywhere = np.ones((h, w), bool)
        items += [("boats", "boats", "skill", coast | (flow >= 150) | ~land, coast | (flow >= 150)),
                  ("fishing", "fishing gear", "skill", everywhere, fish > .05),
                  ("clothing", "sewn warm clothing", "skill", everywhere,
                   np.asarray(state["coldest"], float) < 0)]
        self.items = [(k, n, s) for k, n, s, _, _ in items]
        self.fit = np.array([f for *_, f, _ in items]).reshape(len(items), -1)
        self.native = np.array([x for *_, x in items]).reshape(len(items), -1)
        state["items"] = {k: {"name": n, "sort": s} for k, n, s in self.items}

        links = {m: state["links"][m] for m in {c["where"] for c in self.cap}}
        self.links = {m: tuple(np.asarray(v[k]) for k in ("src", "dst", "days")) for m, v in links.items()}
        self.src = np.concatenate([v[0] for v in self.links.values()]).astype(int)
        self.dst = np.concatenate([v[1] for v in self.links.values()]).astype(int)
        km_x, km_y = np.asarray(g["km_x"], float), np.broadcast_to(np.asarray(g["km_y"], float), (h,))
        sr, sc, dr, dc = *np.divmod(self.src, w), *np.divmod(self.dst, w)
        dx = np.abs(sc - dc)
        dx = np.minimum(dx, w - dx) if g["wrap"] else dx
        self.km = np.hypot(dx * (km_x[sr] + km_x[dr]) / 2, (sr - dr) * km_y[sr])
        self.area = (km_x[:, None] * km_y[:, None] * np.ones((h, w))).ravel()
        self.temp, self.lat = temp.ravel(), lat.ravel()
        self.days_of_year = p.get("tilt", p.get("axial_tilt", 23.4)) / 23.4     # how much day length differs by latitude
        self.fish, self.pot, self.river = fish.ravel(), pot.ravel(), flow.ravel() >= 150

        # what bodies would suit each cell
        gravity, air = float(p.get("gravity", 1.)), float(p.get("pressure", 1.))
        high = np.maximum(np.asarray(state["elevation"], float), 0) * land
        breath = air * np.exp(-high * gravity / 8400.)          # air pressure against Earth's at the sea
        sun = float(p.get("flux", 1.)) * np.cos(np.radians(lat)) ** 2 * np.clip(2 - air, .5, 1.5)
        label = _groups_of(land.ravel(), {"src": self.src, "dst": self.dst}).reshape(h, w)
        label = self._islands(land, g["wrap"])
        size = np.bincount(label.ravel(), self.area * land.ravel(), h * w)[label]
        island = land & (size < ISLAND_KM2)
        self.targets = []
        for kind, cap in zip(self.kinds, self.cap):
            kg = mass(kind)
            scaled = np.where(island, .75 if kg > 10 else 1.3 if kg < 1 else 1., 1.)
            dry = cap["where"] == "land"
            self.targets.append(np.array([
                np.clip((.85 - breath) / .4, 0, 1) if dry else zero, np.clip((10 - temp) / 25, 0, 1),
                np.clip((temp - 18) / 10, 0, 1), np.clip(sun, 0, 1) if dry else zero,
                np.full((h, w), np.clip(gravity - 1, -1, 1)), scaled if dry else np.ones((h, w))]))
        self.gen = np.array([GENERATION * (mass(k) / 60.) ** .25 for k in self.kinds])

        n = len(self.items)
        state["carried"] = np.zeros((n, h, w), np.int8)
        state["progress"] = np.zeros((n, h, w))
        state["bred"] = np.array([np.broadcast_to(temp, (n, h, w)), np.broadcast_to(lat, (n, h, w))])
        people = np.asarray(state["people"])
        bodies = np.zeros((len(TRAITS), len(people), h, w))
        for i in range(len(people)):
            if people[i].any():                 # they begin as suited to where they mostly are
                weight = people[i] / people[i].sum()
                bodies[:, i] = (self.targets[i] * weight).sum((1, 2))[:, None, None]
        state["bodies"] = bodies
        state["lived"] = (people > 0).astype(np.int8)     # where each kind was at the last step
        for name in ("moves", "meetings", "lines", "labels"):
            state[name] = {}
        state["shift"] = {"year": state.year, "moves": [], "loss": []}

    def _islands(self, land, wrap):
        h, w = land.shape
        cells = np.arange(h * w).reshape(h, w)
        pairs = [(cells[:, :-1], cells[:, 1:]), (cells[:-1], cells[1:])] + ([(cells[:, -1], cells[:, 0])] if wrap else [])
        a, b = (np.concatenate([p[k].ravel() for p in pairs]) for k in (0, 1))
        ok = land.ravel()[a] & land.ravel()[b]
        return _groups_of(land.ravel(), {"src": a[ok], "dst": b[ok]}).reshape(h, w)

    # -- the step -------------------------------------------------------------
    def step(self, state, years, rng):
        people = np.asarray(state["people"])
        if not len(people):
            return
        band = np.asarray(state["band"]).reshape(len(people), -1)
        N = people.reshape(len(people), -1)
        dice = rng.random((2, len(self.items), N.shape[1]))     # always the same draws, whatever happens
        fate = np.random.default_rng(rng.integers(2 ** 63))
        K = [self._feeds(state, i) for i in range(len(N))]
        crowd = [np.where(k > 0, n / np.maximum(k, 1e-12), 0) for n, k in zip(N, K)]
        carried = np.array(state["carried"]).reshape(len(self.items), -1)
        self._carry(state, years, N, carried, dice)
        groups = {v["n"]: (gid, v) for gid, v in state["groups"].items()}
        lines = self._lines(state, years, N, band, carried, groups)
        loss, conflict = self._meet(state, years, N, band, crowd, carried, groups, lines)
        loss += self._small(state, years, lines, groups, fate)
        moves = self._move(state, N, K, band, crowd, carried, conflict, groups)
        state["lines"] = lines
        state["shift"] = {"year": state.year, "moves": moves, "loss": loss}
        self._bodies(state, years, N)

    def _feeds(self, state, i):
        """What the land feeds kind i now, as Population reckons it."""
        cap = self.cap[i]
        if cap["reason"]:
            return np.zeros(self.temp.size)
        mode = np.asarray(state["farming"])[i]
        K = np.where(mode == 2, tended(cap, np.asarray(state["worked"])[i], np.asarray(state["crop"])[i]),
                     np.where(mode == 1, np.maximum(cap["herd"], cap["gather"]), cap["gather"]))
        for name in ("tool_food", "farm_factor"):
            if state.get(name) is not None:
                K = K * np.asarray(state[name])
        return K.ravel()

    # -- what they carry ------------------------------------------------------
    def _carry(self, state, years, N, carried, dice):
        lived = N.sum(0) > 0
        farms = np.asarray(state["farming"]).reshape(len(N), -1)
        crops, herds = ((farms == 2) & (N > 0)).any(0), ((farms >= 1) & (N > 0)).any(0)
        bred = np.array(state["bred"]).reshape(2, len(self.items), -1)
        progress = np.array(state["progress"]).reshape(len(self.items), -1)
        use = lived[self.src] & lived[self.dst]
        src, dst, km = self.src[use], self.dst[use], self.km[use]
        label = _groups_of(lived, {"src": src, "dst": dst})
        heads = np.zeros(lived.size)
        for i, kind in enumerate(self.kinds[:len(N)]):
            heads += np.bincount(label, N[i] / scale(kind), lived.size)
        for n, (key, name, sort) in enumerate(self.items):
            has = carried[n] > 0
            ready = {"crop": crops, "animal": herds, "skill": lived}[sort]
            new = ready & self.native[n] & ~has & lived
            if new.any():
                at = np.flatnonzero(new)
                if not has.any():
                    took = at[[int(dice[0, n, 0] * len(at))]] if dice[1, n, 0] < years / ARISE else at[:0]
                else:
                    took = at[dice[0, n, at] < years / AGAIN]
                if len(took):
                    carried[n][took], bred[0, n, took], bred[1, n, took] = 1, self.temp[took], self.lat[took]
                    if not has.any():
                        state.event(f"People here worked out {name}", "it can be got here and somebody found how",
                                    [cause(f"{name} can be got here", 1, 0, "fact", "required", {"planet": "food"})],
                                    places=[str(int(took[0]))])
            # passed on from neighbour to neighbour: walking time, and the breeding a new climate asks for
            can = (carried[n][src] > 0) & (carried[n][dst] == 0) & self.fit[n][dst]
            if can.any():
                a, b = src[can], dst[can]
                breed = 0.
                if sort != "skill":
                    breed = np.maximum(np.abs(self.temp[b] - bred[0, n, a]) * BREED_DEGREE,
                                       np.abs(self.lat[b] - bred[1, n, a]) * BREED_LAT * self.days_of_year)
                    breed = breed * (1. if sort == "crop" else .5)
                rate = years / np.maximum(km[can] / SPREAD + breed, years)
                best = np.zeros(lived.size)
                np.maximum.at(best, b, rate)
                progress[n] += best
                got = (progress[n] >= 1 - 1e-9) & (carried[n] == 0)
                if got.any():
                    carried[n][got], bred[0, n, got], bred[1, n, got] = 1, self.temp[got], self.lat[got]
                    progress[n][got] = 0
            # lost by the few and cut off
            small = (carried[n] > 0) & lived & (heads[label] < CUT_OFF)
            if small.any():
                lost = small & (dice[1, n][label] < years / FORGET * (1 - heads[label] / CUT_OFF))
                if lost.any():
                    c = int(np.flatnonzero(lost)[0])
                    carried[n][lost] = 0
                    state.event(f"A cut-off people lost {name}", "too few, out of touch, to keep and pass it on",
                                [cause("people still in touch with one another", heads[label[c]], CUT_OFF, "people",
                                       "required", {"planet": "travel"})], places=[str(c)])
        shape = np.asarray(state["carried"]).shape
        state["carried"], state["progress"] = carried.reshape(shape).astype(np.int8), progress.reshape(shape)
        state["bred"] = bred.reshape(2, *shape)

    # -- groups ---------------------------------------------------------------
    def _lines(self, state, years, N, band, carried, groups):
        old, lines, labels = state["lines"], {}, dict(state["labels"])
        herd = [n for n, x in enumerate(self.items) if x[2] == "animal"]
        tame = carried[herd].max(0) > 0 if herd else np.zeros(N.shape[1], bool)
        size = max(groups, default=0) + 1
        bodies = np.asarray(state["bodies"]).reshape(len(TRAITS), len(N), -1)
        total = [np.bincount(band[i], N[i], size) for i in range(len(N))]
        room = [np.bincount(band[i], (N[i] > 0) * self.area, size) for i in range(len(N))]
        beside = [np.bincount(band[i], N[i] * tame, size) for i in range(len(N))]
        sums = [[np.bincount(band[i], N[i] * bodies[t, i], size) for t in range(len(TRAITS))] for i in range(len(N))]
        for n in sorted(groups):
            gid, group = groups[n]
            i = group["kind"]
            heads = float(total[i][n])
            if heads <= 0:
                continue
            was = old.get(gid)
            if was is None:                     # new: a split takes after the people it came from
                parent = old.get(group.get("from"))
                ne = max(heads / 3, 1.)
                was = {"born": state.year, "variety": 1. if parent is None else parent["variety"] * (1 - 1 / (2 * ne)),
                       "sick": {} if parent is None else dict(parent["sick"]),
                       "met": [] if parent is None else sorted({*parent["met"], group["from"]}),
                       "apart": {} if parent is None else {group["from"]: 0}, "distinct": []}
                labels.setdefault(gid, f"Group {n}")
            gens = years / self.gen[i]
            variety = was["variety"] * (1 - 1 / (2 * max(heads / 3, 1.))) ** gens         # drift in few breeders
            crowded = min(heads / scale(self.kinds[i]) / max(float(room[i][n]), 1.) / DENSE, 1.)
            breeds = .6 * crowded + .4 * float(beside[i][n]) / heads
            sick = dict(was["sick"])
            own = sick.get(gid, 0.)
            sick[gid] = own + max(breeds - own, 0) * min(years / BREEDS, 1)
            lines[gid] = {**was, "kind": i, "heads": heads, "variety": float(variety), "sick": sick,
                          "body": {name: float(sums[i][t][n] / heads) for t, name in enumerate(TRAITS)}}
        state["labels"] = labels
        return lines

    # -- meeting --------------------------------------------------------------
    def _meet(self, state, years, N, band, crowd, carried, groups, lines):
        """(losses for Population, {kind: cells whose people are being pushed})."""
        k, cells = len(N), N.shape[1]
        size = max(groups, default=0) + 1
        found = []
        for i in range(k):
            for j in range(k):
                if j > i:
                    c = np.flatnonzero((band[i] > 0) & (band[j] > 0))
                    found.append((i, j, c, c))
                if j >= i:
                    src, dst, _ = self.links[self.cap[i]["where"]]
                    use = (band[i][src] > 0) & (band[j][dst] > 0) & (band[i][src] != band[j][dst])
                    found.append((i, j, src[use], dst[use]))
        ci = np.concatenate([x[2] for x in found]).astype(int)
        cj = np.concatenate([x[3] for x in found]).astype(int)
        ki = np.concatenate([np.full(len(x[2]), x[0]) for x in found]).astype(int)
        kj = np.concatenate([np.full(len(x[2]), x[1]) for x in found]).astype(int)
        a, b = band[ki, ci], band[kj, cj]
        swap = a > b
        a, b, ci, cj, ki, kj = (np.where(swap, x, y) for x, y in ((b, a), (a, b), (cj, ci), (ci, cj), (kj, ki), (ki, kj)))
        order = np.lexsort((b, a))
        code, first = np.unique((a * size + b)[order], return_index=True)
        old, meetings = state["meetings"], {}
        loss, conflict = [], {i: np.zeros(cells) for i in range(k)}
        pressure, mode = np.array(crowd), np.asarray(state["farming"]).reshape(k, -1)
        deaths = {}
        for key, start, end in zip(code.tolist(), first.tolist(), [*first[1:].tolist(), len(order)]):
            at = order[start:end]
            na, nb = divmod(key, size)
            if na not in groups or nb not in groups:
                continue
            ga, gb = groups[na][0], groups[nb][0]
            if ga not in lines or gb not in lines:
                continue
            i, j, x, y = int(ki[at[0]]), int(kj[at[0]]), ci[at], cj[at]
            press = float(np.minimum((pressure[i, x] + pressure[j, y]) / 2, 1.5).mean())
            unlike = float((mode[i, x] != mode[j, y]).mean())
            goods = float((carried[:, x] != carried[:, y]).any(0).mean()) if len(carried) else 0.
            few, many = sorted((float(N[i, x].sum()), float(N[j, y].sum())))
            uneven = 1 - few / max(many, 1e-12)
            full = min(max((press - .7) / .4, 0), 1)
            same = i == j
            shares = {"mixing": (.6 if same else 0.) * (1 - full) * (1 - unlike / 2),
                      "trading": .7 * max(unlike, goods) * (1 - full / 2),
                      "living side by side": .3 + (0. if same else .3) * (1 - full),
                      "pushing out": full * (.3 + .7 * uneven)}
            how = max(HOW, key=shares.get)
            mid = f"meet_{ga}__{gb}"
            was = old.get(mid)
            because = [cause("how full the land they share is, 1 is all it feeds", press, .7, "0 to 1",
                             "required" if how == "pushing out" else "helped", {"planet": "food"}),
                       cause("share of the places where one farms or herds and the other not", unlike, 0, "0 to 1",
                             "helped", {"planet": "food"}),
                       cause("share of the places where each has things the other lacks", goods, 0, "0 to 1", "helped",
                             {"planet": "travel"}),
                       cause("how unequal their numbers are there", uneven, 0, "0 to 1", "helped", {"planet": "people"})]
            not_ = []
            if not full:
                not_.append("Neither is pushed out: the land there still has room.")
            if not same:
                not_.append("They do not mix: they are different species.")
            if not (unlike or goods):
                not_.append("Little to trade: both live the same way and have the same things.")
            meetings[mid] = {"a": ga, "b": gb, "since": was["since"] if was else state.year, "last": state.year,
                             "how": how, "shares": {h: float(v) for h, v in shares.items()}, "because": because,
                             "why_not": not_}
            if how == "pushing out":            # the fewer are pushed, whoever they are
                side, cell_ = (i, x) if N[i, x].sum() <= N[j, y].sum() else (j, y)
                conflict[side][cell_] = np.maximum(conflict[side][cell_], shares["pushing out"])
            if was is None or was["how"] != how:
                state.event(f"{ga} and {gb}: {how}", "what two neighbouring peoples do follows from room, numbers and ways "
                            "of life", because, subjects=[ga, gb], places=[str(int(x[0]))])
            if gb not in lines[ga]["met"]:      # first meeting: each may catch what only the other has lived with
                for me, other, mine, theirs in ((ga, gb, i, j), (gb, ga, j, i)):
                    have, bring = lines[me]["sick"], lines[other]["sick"]
                    spare = 1.
                    for pool, strength in bring.items():
                        new = max(strength - have.get(pool, 0.), 0)
                        spare *= 1 - DEADLY * new * (1 if mine == theirs else ACROSS_KINDS)
                    if spare < .99:
                        deaths.setdefault(me, []).append((other, 1 - spare))
                both = {p: max(lines[ga]["sick"].get(p, 0.), lines[gb]["sick"].get(p, 0.))
                        for p in {*lines[ga]["sick"], *lines[gb]["sick"]}}
                for me, other in ((ga, gb), (gb, ga)):
                    lines[me] = {**lines[me], "sick": dict(both), "met": sorted({*lines[me]["met"], other})}
        for gid, caught in sorted(deaths.items()):
            share = 1 - float(np.prod([1 - s for _, s in caught]))
            group = state["groups"][gid]
            loss.append([group["kind"], group["n"], share])
            state.event(f"A sickness new to {gid} took many", "they met people who had long lived with it",
                        [cause(f"share of {gid} lost", share, 0, "share", "required", {"planet": "crowding"})]
                        + [cause(f"strength of what {o} brought", s, 0, "0 to 1", "helped", {"planet": "animals"})
                           for o, s in caught], subjects=[gid, *(o for o, _ in caught)])
        state["meetings"] = meetings
        return loss, conflict

    # -- the few and the long parted ------------------------------------------
    def _small(self, state, years, lines, groups, fate):
        loss = []
        met = {(m["a"], m["b"]) for m in state["meetings"].values()}
        ids = [g for _, (g, _) in sorted(groups.items()) if g in lines]
        kinds = {}
        for gid in ids:
            line = lines[gid]
            draw = fate.random()
            if line["heads"] < FRAGILE and draw < (1 - line["heads"] / FRAGILE) * years / FRAGILE:
                loss.append([line["kind"], state["groups"][gid]["n"], 1.])
                state.event(f"{gid} died out", "too few to ride out chance",
                            [cause("people left", line["heads"], FRAGILE, "people", "required", {"planet": "people"})],
                            subjects=[gid])
            kinds.setdefault(line["kind"], []).append(gid)
        for i, mine in kinds.items():
            gens = years / self.gen[i]
            apart = {g: dict(lines[g]["apart"]) for g in mine}
            done = {g: list(lines[g]["distinct"]) for g in mine}
            variety = {g: lines[g]["variety"] for g in mine}
            for n, a in enumerate(mine):
                for b in mine[n + 1:]:
                    if (a, b) in met or (b, a) in met:
                        t = max(apart[a].get(b, 0) - 4 * years, 0)
                        top = max(variety[a], variety[b])          # newcomers bring back variety
                        for g in (a, b):
                            variety[g] += (top - variety[g]) * .2
                    else:
                        t = apart[a].get(b, 0) + years
                    apart[a][b] = apart[b][a] = t
                    if t / self.gen[i] >= DISTINCT and b not in done[a]:
                        done[a].append(b)
                        done[b].append(a)
                        state.event(f"{a} and {b} became clearly different peoples", "long apart, each changes its own way",
                                    [cause("generations apart", t / self.gen[i], DISTINCT, "", "required",
                                           {"planet": "travel"}),
                                     cause("years in a generation", self.gen[i], 0, "years", "helped", {"planet": "body"})],
                                    subjects=[a, b])
            for g in mine:
                lines[g] = {**lines[g], "apart": apart[g], "distinct": done[g], "variety": float(variety[g])}
        return loss

    # -- who goes -------------------------------------------------------------
    def _ways(self, state, i, N):
        """(src, dst, days) kind i can move along now. On foot and by boat as Population does it: only boats that make
        the crossing, and empty shores over water are left to a party that sets out (Population._voyage)."""
        where = self.cap[i]["where"]
        if where != "land" or state.get("reach") is None:
            return self.links[where]
        links = state["links"]
        walk, sea = _walking(links, len(N)), links["sea"]
        use = open_sea(links, state["reach"][i]) & (N[np.asarray(sea["dst"])] > 0)
        return tuple(np.concatenate([walk[k], np.asarray(sea[k])[use]]) for k in ("src", "dst", "days"))

    def _move(self, state, N, K, band, crowd, carried, conflict, groups):
        year, old = state.year, state["moves"]
        cells = N.shape[1]
        zero = np.zeros(cells)
        flat = lambda name: zero if state.get(name) is None else np.asarray(state[name], float).ravel()
        soil = state.get("soil")
        harm = state.get("harm")
        lost = zero if harm is None else np.asarray(harm, float)[0].ravel()
        cooled = bool(state.get("cooling"))
        moves, out, noted = dict(), [], 0
        for i in range(len(N)):
            if self.cap[i]["reason"] or not N[i].any():
                continue
            shock = np.asarray(state["shock"])[i].ravel()
            recent = year - np.asarray(state["shock_year"])[i].ravel() <= STEP
            struck = (recent & (shock == 4)) | (lost > .1)
            over = crowd[i]
            push = {"hunger": np.clip(lost * 2, 0, 1),      # lost harvests only: a full land is "crowding"
                    "crowding": np.clip((over - .5) / .5, 0, 1),
                    "worn soil": zero if soil is None else np.clip(1 - flat("soil"), 0, 1),
                    "drought": (recent & (shock == 1)) * 1.,
                    "flood": (struck & self.river) * 1.,
                    "eruption or other hazard": np.maximum((struck & ~self.river) * 1., (lost > 0) * .5 * cooled),
                    "cold": (recent & (shock == 2)) * 1.,
                    "conflict": conflict[i],
                    "sickness": (recent & (shock == 3)) * 1.}
            push = {name: PUSH[name] * v for name, v in push.items()}
            pushed = 1 - np.prod([1 - v for v in push.values()], 0)
            src, dst, days = self._ways(state, i, N[i])
            use = (N[i][src] > 0) & (K[i][dst] > 0)
            src, dst, days = src[use].astype(int), dst[use].astype(int), days[use]
            if not len(src):
                continue
            free = np.clip(1 - crowd[i], 0, 1)
            better = np.clip(K[i][dst] / np.maximum(K[i][src], 1e-12), 0, 2) / 2
            pull = {"rich fishing": np.clip((self.fish[dst] - self.fish[src]) * 3, 0, 1),
                    "empty good land": free[dst] * better,
                    "materials": np.clip(self.pot[dst] - self.pot[src], 0, 1),
                    "kin already there": (band[i][dst] == band[i][src]) * N[i][dst] / (N[i][dst] + N[i][src])}
            pull = {name: PULL[name] * v for name, v in pull.items()}
            drawn = sum(pull.values())
            liking = (CURIOUS + drawn) * (.05 + free[dst]) / (1 + days / 10)
            all_ = np.bincount(src, liking, cells)
            best = np.zeros(cells)
            np.maximum.at(best, src, drawn)
            leaving = MOVING * np.clip(pushed + .3 * best + CURIOUS, 0, 1)
            share = leaving[src] * liking / np.maximum(all_[src], 1e-300)
            sums = sum(v[src] for v in push.values())
            passing = sum(push[n][src] for n in PASSING) / np.maximum(sums, 1e-300)
            back = np.where(passing > .5, RETURN_PASSING, RETURN)
            net = share * (1 - back)
            total = sums + drawn + CURIOUS
            own = push[BY_PEOPLES][src] / total
            heads = N[i][src] * share

            blocked = set()                     # moves the user took out
            for what, mid in state.engine.edits:
                edit = state.engine.edit_at(what, mid, year) if what == "moves" else None
                parts = mid.split("_")
                if edit is not None and edit[1] is None and len(parts) == 4 and parts[1] == str(i):
                    blocked.add((int(parts[2]), int(parts[3])))
            moving = net * (1 - own)
            for a, b in blocked:
                moving[(src == a) & (dst == b)] = 0
            use = np.flatnonzero(moving * N[i][src] >= 1)
            out += [[i, a, b, s] for a, b, s in zip(src[use].tolist(), dst[use].tolist(), moving[use].tolist())]

            big = np.flatnonzero(heads >= scale(self.kinds[i]))
            for e in big[np.argsort(-heads[big], kind="stable")[:KEPT]].tolist():
                a, b = int(src[e]), int(dst[e])
                if (a, b) in blocked:
                    continue
                mid = f"move_{i}_{a}_{b}"
                was = old.get(mid)
                part = {**{n: float(v[a] / total[e]) for n, v in push.items() if v[a] > 0},
                        **{n: float(v[e] / total[e]) for n, v in pull.items() if v[e] > 0},
                        "curiosity": float(CURIOUS / total[e])}
                takes, not_taken = [], {}
                for n, (key, name, sort) in enumerate(self.items):
                    if carried[n, a]:
                        if self.fit[n, b]:
                            takes.append(key)
                        else:
                            not_taken[key] = f"the climate there does not fit {name}"
                top = sorted(part.items(), key=lambda x: -x[1])
                not_ = [f"No {n}." for n in ("drought", "conflict", "flood") if n not in part]
                not_.append(f"{(1 - share[e]) * 100:.0f}% of the people there stayed.")
                gone = float(heads[e] * (1 - back[e]))
                moves[mid] = {"kind": i, "from": a, "to": b, "group": groups.get(int(band[i][a]), (None,))[0],
                              "people": gone, "returned": float(heads[e] * back[e]), "stayed": float(N[i][a] - heads[e]),
                              "total": gone + (was.get("total", 0.) if was else 0.),
                              "since": was["since"] if was and "since" in was else year, "last": year, "shares": part,
                              "carried": takes, "left_behind": not_taken,
                              "because": [cause(n, v, 0, "share", "helped", {"planet": "people"}) for n, v in top],
                              "why_not": not_}
                if was is None and noted < NOTED and not N[i][b]:
                    noted += 1
                    state.event("People moved into empty land", f"mostly {top[0][0]}", moves[mid]["because"],
                                subjects=[moves[mid]["group"]] if moves[mid]["group"] else [], places=[str(a), str(b)])
        for mid, was in old.items():
            if mid not in moves and year - was.get("last", year) < FORGOTTEN:
                moves[mid] = was
        for mid, m in moves.items():            # the user's own and held streams
            mine = state.source("moves", mid)
            if mine and ("shares" not in m or state.engine.locks.get(("moves", mid)) is not None):
                i, a, b = m["kind"], m["from"], m["to"]
                if 0 <= i < len(N) and 0 <= a < cells and 0 <= b < cells and N[i][a] > 0:
                    out = [x for x in out if x[:3] != [i, a, b]]
                    out.append([i, a, b, float(min(m.get("people", 0) / N[i][a], MOVING))])
        state["moves"] = moves
        return out

    # -- bodies ---------------------------------------------------------------
    def _bodies(self, state, years, N):
        bodies = np.array(state["bodies"])
        flat = bodies.reshape(len(TRAITS), len(N), -1)
        for i in range(len(N)):
            src, dst, _ = self.links[self.cap[i]["where"]]
            lived, was = N[i] > 0, np.asarray(state["lived"])[i].ravel() > 0
            if not lived.any():
                continue
            # what neighbours and newcomers bring
            weight = np.bincount(dst, N[i][src] * was[src], lived.size)
            near = np.array([np.bincount(dst, N[i][src] * was[src] * flat[t, i][src], lived.size)
                             for t in range(len(TRAITS))]) / np.maximum(weight, 1e-12)
            has = lived & (weight > 0)
            mix = np.where(has, np.where(was, FLOW, 1.), 0.)
            flat[:, i] += (near - flat[:, i]) * mix
            # slow change toward what suits the place, and back again once they leave it
            step = 1 - np.exp(-years / self.gen[i] / TAU)
            flat[:, i] += (self.targets[i].reshape(len(TRAITS), -1) - flat[:, i]) * step[:, None] * lived
        state["lived"] = (N > 0).reshape(np.asarray(state["people"]).shape).astype(np.int8)
        state["bodies"] = bodies


# -- answers -------------------------------------------------------------------------------------------------------------
def why(engine, year, mid):
    """One move in words."""
    m = engine.at(year)["moves"].get(mid)
    if m is None:
        return ["Nobody is moving that way."]
    if "shares" not in m:
        return ["You added this move."]
    out = [f"{m['people']:,.0f} moved and {m['returned']:,.0f} went back; {m['stayed']:,.0f} stayed behind."]
    out += [f"{name.capitalize()}: {share:.0%}." for name, share in sorted(m["shares"].items(), key=lambda x: -x[1])]
    out += [f"Not taken: {reason}." for reason in m["left_behind"].values()]
    return out + list(m["why_not"])


def why_not(engine, year, i, cell):
    """Why few of kind i move into a cell."""
    env = engine.at(year)
    module = next(m for m in engine.modules if m.name == "migration")
    cap = module.cap[i]
    if cap["reason"]:
        return [cap["reason"]]
    feeds = float(module._feeds(env, i)[cell])
    src, dst, _ = module.links[cap["where"]]
    near = src[dst == cell]
    N = np.asarray(env["people"])[i].ravel()
    if feeds <= 0:
        return ["They cannot live there: nothing there feeds them."]
    if not N[near].any():
        return ["None of them live next to it, and no way leads there from farther in one step."]
    out = []
    if N[cell] >= .9 * feeds:
        out.append("It is already full.")
    if feeds < float(module._feeds(env, i)[near[N[near] > 0]].max()):
        out.append("It feeds fewer than where they are now.")
    return out or ["Nothing stops them: some are on the way."]
