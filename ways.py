"""Ways to travel besides walking and boats: each is a function of what the world has, and gives links between cells.

    mods = [Environment(scene), Transport(), Population(), *ways.modules(world, scene, beasts), Settlements()]
    now["travel"][way]   {"src", "dst" cells, "days", "load" kg a traveller (or its animal) carries, "risk" share lost on
                         one crossing, "season" bit m set: open in month m (0 January), "with": [carrier],
                         "closed": {reason: [cells]}, "why_not": str or None}; "tide" also has "hours" bared each tide
    now["drifted"]["from>to"]   {"year", "days"}: the first time a few people were carried off and lived
    why(eng, year, way, cell)       structured causes (worldbuilding.py's format)
    why_not(eng, year, way, cell)   what is still lacking there, in words

The ways: ice and river roads ("river"), "pack" animals, following wild "herds", "desert" from water to water, mountain
"passes", "snow", low "tide" causeways, "drift" by accident, "seasons", and on strange worlds "glide", "float",
"dry_sea", "crust" (over lava), "twilight" ring and "under_ice". Boats are not here (tech.py and trade.py).

Off unless the setting "travel.on" is True; it only writes its own states, so no other history changes.
The user: "travel.closed" (cells nothing passes), "travel.dry" (cells whose springs and wells are dry), "travel.lost"
(names of tamed animals lost).

beasts: the tamed kinds, [{"name", "temp": [lo, hi] yearly °C, "size" m or "kg", "dry_days", "km_day", "pull" (bool),
"rain": [lo, hi] mm, "where": grid over the whole map}]; all but the name may be left out (from domestic.assess and the
history's tree, or the user's). With none given, the environment's "carry" animal map stands for one unnamed kind.

Against real cases (checked on Sample Earth, tests/test_ways.py): camels open the Sahara that walkers cannot; llamas fit
the Andes; reindeer and dogs haul on Arctic snow; Alpine and Himalayan passes close in winter. What is off: cells are
about 450 km wide, so single oases, valleys and causeways cannot be seen (where water lies is judged from rain, low
ground and higher wetter land nearby); a pass is the lowest straight way over, not a winding valley; rivers carry no
direction; Sample Earth's Sahara gets about 200 mm of rain (really under 100), so walkers are stopped by less than
the real desert would; the sea's depth is only known where `seafloor` is given; the tide is the open sea's, and real coasts raise it
up to twenty times. Every number without a source is an assumption of this model.
"""
import math

import numpy as np
from PIL import Image

from engine import Module
from peoples import _groups_of, _hops, _near, cause, mass
from rivers import LIQUIDS, resize
from routes import ocean, required_ice_thickness, winds

WALK = 30.              # km a day, as peoples.KM_DAY
LOAD = 25.              # kg a walker carries for days (assumption)
PACK = .25              # of its own weight an animal carries (dromedary 150-250 kg of 500, llama 25-35 of 130)
HAUL = 1.               # of its own weight an animal pulls on a sled over snow
THIRST = 3.             # days a walker's water skins last (assumption)
DRY_KM = 600.           # widest stretch with no water at all, where no rain falls (the Libyan desert and Rub' al Khali)
ARID = 250.             # mm a year: arid land, where water has to be looked for (the usual line)
MONTHS = 4095           # every month


class Way:
    """What one way needs and the links it could have. needs: [(factor, value per cell, least, unit, planet key)];
    every need must be met at both ends (at one, with either=True)."""

    def __init__(self, needs, src, dst, days, load, risk, months, with_="on foot", either=False, extra=None):
        ok = np.logical_and.reduce([np.asarray(v, float) >= least for _, v, least, _, _ in needs])
        keep = (ok[src] | ok[dst]) if either else (ok[src] & ok[dst])
        season = (months * (1 << np.arange(12))[:, None]).sum(0) if np.ndim(months) == 2 else np.full(len(src), months)
        keep &= season > 0
        some = lambda x, t: np.broadcast_to(np.asarray(x, t), src.shape)[keep]
        self.needs, self.either = needs, either
        self.src, self.dst = src[keep].astype(np.int32), dst[keep].astype(np.int32)
        self.days, self.load = some(days, np.float32), some(load, np.float32)
        self.risk, self.season = some(risk, np.float32), some(season, np.uint16)
        self.extra = {k: some(v, np.float32) for k, v in (extra or {}).items()}
        self.with_ = [with_]

    def entry(self, shut):
        """The way as it stands, without the links through shut cells. shut: {reason: bool per cell}."""
        out = {"src": self.src, "dst": self.dst, "days": self.days, "load": self.load, "risk": self.risk,
               "season": self.season, **self.extra}
        closed, gone = {}, np.zeros(len(self.src), bool)
        for reason, cells in shut.items():
            hit = cells[self.src] | cells[self.dst]
            if hit.any():
                ends = np.r_[self.src[hit], self.dst[hit]]
                closed[reason] = np.unique(ends[cells[ends]]).tolist()
                gone |= hit
        if gone.any():
            out = {k: v[~gone] for k, v in out.items()}
        said = None
        if not len(out["src"]):
            lack = [f for f, v, least, _, _ in self.needs if not (np.asarray(v) >= least).any()]
            said = (f"Nowhere on this world has: {', '.join(lack)}." if lack else
                    "; ".join(closed) + "." if closed else "Its needs are never met at two neighbouring places at once.")
        out.update({"with": self.with_, "closed": closed, "why_not": said})
        return out


class Ground:
    """Everything the ways read from the planet, worked out once."""

    def __init__(self, state, scene, seafloor):
        g = state["grid"]
        self.h, self.w = h, w = g["h"], g["w"]
        self.n = n = h * w
        self.wrap = g["wrap"]
        p = self.p = dict(state["planet"] or {})
        flat = lambda name: np.asarray(state[name], float).ravel()
        self.land = flat("land") > 0
        self.e, self.T, self.cold, self.warm = map(flat, ("elevation", "temperature", "coldest", "warmest"))
        self.rain, self.flow, self.ice = map(flat, ("rain", "river_flow", "sea_ice"))
        self.lat = np.repeat(np.asarray(g["lat"], float), w)
        self.km_x = np.repeat(np.asarray(g["km_x"], float), w)
        self.km_y = np.repeat(np.broadcast_to(np.asarray(g["km_y"], float), (h,)), w)
        self.gravity, self.air = p.get("gravity", 1.), p.get("pressure", 1.)
        self.liquid = p.get("liquid", "water")
        self.present = self.liquid != "none" and p.get("liquid_present", True)
        self.alive = p.get("life") != "none" and not p.get("bare")
        self.load = LOAD * min(max(1 / max(self.gravity, .05), .25), 3)
        forest = state["resources"].get("forest")
        self.forest = np.zeros(n) if forest is None else np.asarray(forest, float).ravel()

        month = np.arange(12)[:, None]
        coldest_month = np.where(self.lat >= 0, 0, 6)
        self.Tm = (self.cold + self.warm) / 2 - (self.warm - self.cold) / 2 * np.cos(2 * math.pi * (month - coldest_month) / 12)
        liq = LIQUIDS.get(self.liquid)
        self.melt = liq.get("melt", 0.) if liq and self.liquid != "water" else 0.
        # ice grows with the cold summed over the months before (Stefan's law: about .027 m a root of degree-days)
        frost = np.zeros(n)
        thick = np.zeros((12, n))
        for m in range(24):
            below = self.melt - self.Tm[m % 12]
            frost = np.where(below > 0, frost + np.maximum(below, 0) * 30.4, 0.)
            thick[m % 12] = .027 * np.sqrt(np.minimum(frost, 4000))
        self.bears = (thick >= required_ice_thickness(self.gravity)) & self.present & (self.liquid != "lava")
        self.liquid_month = (self.Tm > self.melt) & self.present
        self.snow = (self.Tm < -1) & (self.rain >= 100)

        links = state["links"]["land"]
        step = np.asarray(links["sea"]) == 0
        self.src, self.dst = np.asarray(links["src"])[step], np.asarray(links["dst"])[step]
        self.days = np.asarray(links["days"], float)[step]
        water = state["links"]["water"]
        self.ws, self.wd, self.wdays = (np.asarray(water[k]) for k in ("src", "dst", "days"))
        self.km = self.distance(self.src, self.dst)
        self.scene, self.seafloor = scene, seafloor

    def distance(self, a, b):
        dx = np.abs(a % self.w - b % self.w)
        if self.wrap:
            dx = np.minimum(dx, self.w - dx)
        return np.hypot(dx * (self.km_x[a] + self.km_x[b]) / 2, (a // self.w - b // self.w) * self.km_y[a])

    def around(self, a, fill):
        """a at the 8 neighbours of every cell, (8, cells)."""
        grid = np.asarray(a).reshape(self.h, self.w)
        return np.stack([_near(grid, dy, dx, self.wrap, fill).ravel() for dy in (-1, 0, 1) for dx in (-1, 0, 1) if dy or dx])


# -- the ways -------------------------------------------------------------------------------------------------------
def river(c):
    """Rivers as roads: banks and rafts while they flow, sledges on the ice; frozen lakes are crossed."""
    big = ((c.flow >= 150) & c.land).astype(float)
    a, b = c.src, c.dst
    months_open = c.liquid_month[:, a] & c.liquid_month[:, b]
    ice = c.bears[:, a] & c.bears[:, b]
    hard = ice.sum(0) > 0
    # lakes: small bodies of liquid that the map holds inside land
    label = _groups_of(~c.land, {"src": c.ws, "dst": c.wd})
    lake = ~c.land & (np.bincount(label, minlength=c.n)[label] <= max(c.n // 200, 3))
    pairs = {}
    for at in np.flatnonzero(lake):
        shore = c.ws[(c.wd == at) & c.land[c.ws]].tolist()
        shore += c.src[(c.dst == at) & c.land[c.src]].tolist()
        ice_months = c.bears[:, at]
        if ice_months.any():
            for x in set(shore):
                for y in set(shore):
                    if x != y:
                        pairs[x, y] = ice_months
    x, y = (np.array([k[i] for k in pairs], int) for i in (0, 1))
    lake_ice = np.array(list(pairs.values()), bool).reshape(len(pairs), 12).T
    near_lake = np.zeros(c.n)
    near_lake[x] = 1
    src, dst = np.r_[a, x], np.r_[b, y]
    days = np.r_[c.days * np.where(hard, .6, .8), c.distance(x, y) / WALK]
    return Way([("a large river or a frozen lake", np.maximum(big, near_lake), 1, "", "river_flow")], src, dst, days,
              np.r_[np.where(hard, 4 * c.load, 2 * c.load), np.full(len(x), 4 * c.load)],
              np.r_[np.where(hard, .02, .005), np.full(len(x), .02)],
              np.concatenate([months_open | ice, lake_ice], 1), "rafts and banks, or sledges on ice")


def herds(c):
    """Grazing herds move between a summer and a winter ground; people who follow them go where they go."""
    open_ground = c.land & (c.rain >= 100) & (c.rain <= 900) & (c.warm > 5) & (c.forest < .5) & c.alive
    a, b = c.src, c.dst
    swing = c.cold[b] - c.cold[a]
    on = np.abs(swing) >= 3
    a, b, days = a[on], b[on], c.days[on]
    warmer = c.cold[b] > c.cold[a]
    months = np.where(warmer, c.Tm[:, a] < 5, c.Tm[:, a] > 5)     # south or down when it gets cold, back when it greens
    return Way([("open grazing with wild herds", open_ground, 1, "", "rain")], a, b, days * 1.5, c.load, .01, months,
               "following wild herds")


def seasons(c):
    """Up or poleward for the summer's food, back for the winter."""
    lives = c.land & c.alive & (c.warm > 5) & (c.rain >= ARID)
    a, b = c.src, c.dst
    on = (np.abs(c.cold[b] - c.cold[a]) >= 5) & (c.days <= 30)
    a, b, days = a[on], b[on], c.days[on]
    up = c.cold[b] < c.cold[a]                                      # towards the colder ground
    far = np.where(up, b, a)
    good = c.Tm[:, far] > 8                                         # when the colder ground is worth it
    months = np.where(up, good & ~np.roll(good, 1, 0), ~good & np.roll(good, 1, 0))      # go as it opens, leave as it shuts
    return Way([("growth that comes and goes with the seasons", lives, 1, "", "warmest")], a, b, days, c.load * 1.2, .005,
               months, "households moving out and back")


def water_places(c, dug, dry):
    """(waterless km a traveller faces in every cell, springs, wells)."""
    desert = c.land & (c.rain < ARID)
    base = DRY_KM * np.clip(1 - c.rain / ARID, 0, 1) * desert
    low = c.e < c.around(c.e, 0.).mean(0) - 50
    # water soaks in on higher, wetter ground and comes up again lower down
    fed = c.land & (c.rain >= 250)
    high = np.where(fed, c.e, -np.inf)
    for _ in range(3):
        high = np.maximum(high, c.around(high, -np.inf).max(0))
    spring = desert & (high > c.e + 200) & c.present
    spring |= desert & low & (c.around(fed, False).any(0)) & c.present
    well = desert & (low | c.around(c.flow >= 20, False).any(0)) & dug & c.present
    out = base * np.where(spring & ~dry, .5, 1) * np.where(well & ~dry, .5, 1)
    out[(c.flow >= 20) & c.present & ~dry] = 0
    if not c.present:
        out[c.land] = DRY_KM
    return out, spring, well


def desert(c, beasts, fits, dug, dry):
    """From water to water: each link by whoever carries enough for its longest dry stretch."""
    gap, spring, well = water_places(c, dug, dry)
    a, b = c.src, c.dst
    on = (c.land & (c.rain < ARID))
    on = (on[a] | on[b]) & c.land[a] & c.land[b]
    a, b, days, km = a[on], b[on], c.days[on], c.km[on]
    stretch = np.minimum(np.maximum(gap[a], gap[b]), km)
    reach = np.full(len(a), WALK * THIRST)
    load, days_out, by = np.full(len(a), c.load), days.copy(), np.zeros(len(a), int)
    for k, (beast, fit) in enumerate(zip(beasts, fits), 1):
        r = beast["km_day"] * beast["dry_days"]
        better = fit[a] & fit[b] & (r > reach)
        reach, by = np.where(better, r, reach), np.where(better, k, by)
        load = np.where(better, beast["pack"], load)
        days_out = np.where(better, days * WALK / beast["km_day"], days_out)
    out = Way([("desert", (c.land & (c.rain < ARID)).astype(float), 1, "", "rain")], a, b, days_out, load,
              .01 + .15 * np.clip(stretch / reach, 0, 1) ** 2, np.where(stretch <= reach, MONTHS, 0), "water carried",
              either=True, extra={"dry_km": stretch, "carrier": by})
    out.with_ = ["on foot"] + [x["name"] for x in beasts]
    out.water = {"spring": spring, "well": well, "gap": gap}
    return out


def pack(c, beasts, fits):
    """Tamed animals that carry or pull, where one of them can live."""
    a, b = c.src, c.dst
    load, days, by = np.zeros(len(a)), c.days.copy(), np.zeros(len(a), int)
    for k, (beast, fit) in enumerate(zip(beasts, fits), 1):
        better = fit[a] & fit[b] & (beast["pack"] > load)
        load, by = np.where(better, beast["pack"], load), np.where(better, k, by)
        days = np.where(better, c.days * WALK / beast["km_day"], days)
    any_fit = np.logical_or.reduce(fits) if fits else np.zeros(c.n, bool)
    out = Way([("a tamed kind that fits the climate and is kept", any_fit, 1, "", "animals")], a, b, days, load, .005,
              np.where(by > 0, MONTHS, 0), extra={"carrier": by})
    out.with_ = ["on foot"] + [x["name"] for x in beasts]
    return out


def snow(c, beasts, fits):
    """Sleds, skis and snowshoes while snow lies on both ends."""
    a, b = c.src, c.dst
    months = c.snow[:, a] & c.snow[:, b]
    stuff = (c.forest >= .05) | c.alive
    load, days, by = np.full(len(a), 2 * c.load), c.days * WALK / 25, np.zeros(len(a), int)
    for k, (beast, fit) in enumerate(zip(beasts, fits), 1):
        better = fit[a] & fit[b] & beast["pull"] & (beast["haul"] > load)
        load, by = np.where(better, beast["haul"], load), np.where(better, k, by)
        days = np.where(better, c.days * WALK / beast["km_day"], days)
    out = Way([("snow that lies", c.snow.any(0), 1, "", "coldest"),
               ("wood, bone or hide for runners and frames", stuff, 1, "", "forest")], a, b, days, load, .02, months,
              extra={"carrier": by})
    out.with_ = ["hand sleds, skis or snowshoes"] + [x["name"] for x in beasts]
    return out


def passes(c):
    """Over mountains by the lowest way between two cells, while it is free of snow."""
    h, w = c.h, c.w
    land_e = c.e.reshape(h, w)
    k = 16
    if c.scene is not None:
        world, elev = c.scene[0], c.scene[2]
        H, W = world.land_hi.shape
        e = np.where(world.land_hi, elev, 0)[((np.arange(h * k) + .5) * H / (h * k)).astype(int)][
            :, ((np.arange(w * k) + .5) * W / (w * k)).astype(int)]
    else:
        e = np.repeat(np.repeat(land_e, k, 0), k, 1)
    number = np.arange(c.n).reshape(h, w)
    # the highest point of each straight line from one middle to the next, then the line where that is lowest
    east = np.roll(e, -(k // 2), 1).reshape(h, k, w, k).max(3).min(1)
    south = np.roll(e, -(k // 2), 0).reshape(h, k, w, k).max(1).min(2)
    a = np.r_[number.ravel(), number[:-1].ravel()]
    b = np.r_[np.roll(number, -1, 1).ravel(), number[1:].ravel()]
    crest = np.r_[east.ravel(), south[:-1].ravel()]
    if not c.wrap:
        keep = ~((a % w == w - 1) & (b % w == 0))
        a, b, crest = a[keep], b[keep], crest[keep]
    base = np.minimum(c.e[a], c.e[b])
    keep = (crest >= 1500) & (crest - base >= 700) & c.land[a] & c.land[b]
    a, b, crest, base = a[keep], b[keep], crest[keep], base[keep]
    lapse = c.p.get("lapse_rate", 6.5)
    top = (c.Tm[:, a] + c.Tm[:, b]) / 2 - lapse * np.maximum(crest - (c.e[a] + c.e[b]) / 2, 0) / 1000
    months = (top > 0) | (c.rain[a] + c.rain[b] < 200)             # free of snow, or too dry for any to lie
    air = c.air * np.exp(-crest * c.gravity / 8400)                 # Earth's scale height
    climb = np.maximum(crest - base, 0)
    out = Way([("mountains between two places", np.ones(c.n), 1, "", "elevation")], a, b,
              c.distance(a, b) / WALK * 1.5 + climb / 600 / 8, c.load,             # Naismith: an hour more for 600 m up
              .01 + .04 * (air < .6) + .1 * (air < .4), months, extra={"height_m": crest})
    ok = np.zeros(c.n)
    ok[out.src] = ok[out.dst] = 1
    out.needs = [("a mountain with a way over", ok, 1, "", "elevation")]
    return out


def tide(c):
    """Sea floor that low water bares between two shores, for some hours of each tide."""
    system = (c.p.get("sky_system") or {}).get("tide")
    if not c.p:                                     # Earth: moons.py gives the Moon .54 m and the Sun .25 m
        system = {"spring_m": .79, "high_tides_every_hours": 12.42}
    amp = system["spring_m"] / 2 if system and c.present else 0.
    a, b, depth = [], [], []
    if c.seafloor is not None and c.scene is not None:
        H, W = c.scene[0].land_hi.shape
        deep = np.where(c.scene[0].land_hi, 0., np.asarray(c.seafloor, float))
        hops = c.scene_hops
        y = lambda cell: (cell // c.w + .5) * H / c.h
        x = lambda cell: (cell % c.w + .5) * W / c.w
        for i, j in ((i, j) for i, j in hops if c.land[i] and c.land[j]):
            dx = x(j) - x(i)
            if c.wrap and abs(dx) > W / 2:
                dx -= math.copysign(W, dx)
            t = np.linspace(0, 1, 40)
            row = np.clip((y(i) + (y(j) - y(i)) * t).astype(int), 0, H - 1)
            col = (x(i) + dx * t).astype(int) % W
            worst = float(deep[row, col].max())
            if worst > 0:
                a.append(i), b.append(j), depth.append(worst)
    a, b, depth = np.array(a, int), np.array(b, int), np.array(depth, float)
    low = np.full(c.n, np.inf)
    np.minimum.at(low, np.r_[a, b], np.r_[depth, depth])
    period = system["high_tides_every_hours"] if system else 0
    hours = period * np.arccos(np.clip(depth / max(amp, 1e-9), -1, 1)) / math.pi
    words = ("known sea depth and ground within reach of low water" if c.seafloor is not None else
             "a known depth of the sea (this map does not say how deep it is)")
    return Way([("a tide", np.full(c.n, amp), .05, "m", "sky_system"), (words, -low, -amp, "m", "elevation")], a, b,
               c.distance(a, b) / WALK, c.load, .05, np.where(depth < amp, MONTHS, 0), "on foot between tides",
               extra={"hours": hours, "depth_m": depth})


def drift(c):
    """Carried off: where the sea's current and the wind take a raft from each shore. Rare, and mostly fatal."""
    n, h, w = c.n, c.h, c.w
    wind_u, wind_v = winds(c.lat[::w], c.p.get("inputs", {}).get("tilt", 23.4))
    u = np.repeat(np.asarray(wind_u, float), w) * .2                # plus a few % of the wind
    v = np.repeat(np.asarray(wind_v, float), w) * .2
    if c.scene is not None:
        cu, cv = ocean(c.scene[0])
        u, v = u + resize(cu, h, w).ravel(), v + resize(cv, h, w).ravel()
    speed = np.hypot(u, v)
    dx = np.rint(u / np.maximum(speed, 1e-9)).astype(int)
    dy = -np.rint(v / np.maximum(speed, 1e-9)).astype(int)          # v is northwards, rows run south
    row, col = np.divmod(np.arange(n), w)
    nr, nc = np.clip(row + dy, 0, h - 1), col + dx
    nc = nc % w if c.wrap else np.clip(nc, 0, w - 1)
    nxt = nr * w + nc
    km = c.distance(np.arange(n), nxt)
    step_days = km / np.maximum(speed * 86.4, 2.)
    mass_of = _groups_of(c.land, {"src": c.src, "dst": c.dst})     # places walkers already reach are not far land
    starts = np.flatnonzero(c.land & c.around(~c.land, False).any(0)) if c.present and c.liquid != "lava" else \
        np.zeros(0, int)
    out = {}
    for start in starts:
        at = [x for x in c.wd[c.ws == start].tolist()] + [x for x in c.dst[c.src == start].tolist()]
        at += [int(y) for y in c.around(np.arange(n), -1)[:, start] if y >= 0]
        for first in dict.fromkeys(at):                             # a storm can take it out any way there is sea
            if c.land[first]:
                continue
            here, days = first, c.distance(np.array(start), np.array(first)) / 50.
            for _ in range(60):
                here_next = int(nxt[here])
                if here_next == here:
                    break
                days += step_days[here]
                here = here_next
                if c.land[here]:
                    if mass_of[here] != mass_of[start]:
                        out[int(start), here] = min(days, out.get((int(start), here), np.inf))
                    break
    a = np.array([k[0] for k in out], int)
    b = np.array([k[1] for k in out], int)
    days = np.array(list(out.values()), float)
    alive = np.exp(-days / 10)                                      # people without water; rafts of plants last longer
    return Way([("a shore on a sea, with far land downstream", np.isin(np.arange(n), a), 1, "", "liquid")], a, b, days, 0.,
               1 - alive, MONTHS, "adrift, a few people or a raft of plants", either=True,
               extra={"plants_live": np.exp(-days / 60)})


def strange(c):
    """Ways that only some worlds have; each is there when the world's own numbers give it."""
    p, a, b = c.p, c.src, c.dst
    one = np.ones(c.n)
    out = {}
    ease = p.get("flight_ease", 1.)
    down = c.e[a] - c.e[b] >= 300
    out["glide"] = Way([("air and gravity that make flying easy", one * ease, 2.5, "times Earth", "pressure")], a[down],
                       b[down], c.km[down] / 200, 10., .1, MONTHS, "gliding from height to height", either=True)
    u, _ = winds(c.lat[::c.w], p.get("inputs", {}).get("tilt", 23.4))
    u = np.repeat(np.asarray(u, float), c.w)
    x = c.dst % c.w - c.src % c.w
    x = (x + c.w // 2) % c.w - c.w // 2 if c.wrap else x
    lee = (np.sign(x) == np.sign(u[a])) & (x != 0)
    out["float"] = Way([("air thick enough to float in", one * c.air, 5., "times Earth", "pressure")], a[lee], b[lee],
                       c.km[lee] / 400, 20., .2, MONTHS, "drifting on the wind under a gas bag")
    dry = (~c.land) & (not c.present)
    on = dry[a] | dry[b]
    out["dry_sea"] = Way([("a dry sea floor", dry.astype(float), 1, "", "liquid")], a[on], b[on], c.days[on], c.load, .03,
                         MONTHS, either=True)
    lava = (~c.land) & (c.liquid == "lava")
    s, d = c.ws, c.wd
    out["crust"] = Way([("a lava sea cold enough to crust over", (lava & (c.cold < 700)).astype(float), 1, "", "temperature")],
                       s, d, c.wdays, c.load, .3, (c.Tm[:, s] < 700) & (c.Tm[:, d] < 700), "over the crust on the lava")
    ring = bool(p.get("tidally_locked")) & (c.T > -10) & (c.T < 40)
    out["twilight"] = Way([("a world with one side always to its sun", one * bool(p.get("tidally_locked")), 1, "", "tidally_locked"),
                           ("air between freezing dark and burning day", ring.astype(float), 1, "", "temperature")],
                          a, b, c.days, c.load, .005, MONTHS, "along the twilight ring")
    under = any(x.get("shelter") == "under_ice" for x in p.get("habitats", ()))
    iced = (~c.land) & c.present & ((c.ice > 0) | under & (c.warm < c.melt))
    out["under_ice"] = Way([("liquid under a lid of ice", iced.astype(float), 1, "", "sea_ice")], s, d, c.wdays, 0., .02,
                           MONTHS, "swimming under the ice")
    return out


# -- the module -----------------------------------------------------------------------------------------------------
def _beasts(state, given):
    """The tamed kinds, filled out, and the cells whose climate each fits."""
    g = state["grid"]
    h, w = g["h"], g["w"]
    if not given:
        carry = state["animals"].get("carry")
        given = [{"name": "a tamed carrying animal", "kg": 250., "where": carry, "pull": True}] \
            if carry is not None and np.any(carry) else []
    p = state["planet"] or {}
    gravity = min(max(1 / max(p.get("gravity", 1.), .05), .25), 3)
    T, rain = np.asarray(state["temperature"], float).ravel(), np.asarray(state["rain"], float).ravel()
    land = np.asarray(state["land"], bool).ravel()
    out, fits = [], []
    for x in given:
        kg = float(x.get("kg") or mass({"size": x.get("size", 3.)}))
        out.append({"name": str(x.get("name", "a tamed animal")), "pack": PACK * kg * gravity, "haul": HAUL * kg * gravity,
                    "km_day": float(x.get("km_day", WALK)), "dry_days": float(x.get("dry_days", 2)),
                    "pull": bool(x.get("pull", False))})
        fit = land.copy()
        if x.get("temp"):
            fit &= (T >= x["temp"][0]) & (T <= x["temp"][1])
        if x.get("rain"):
            fit &= (rain >= x["rain"][0]) & (rain <= x["rain"][1])
        if x.get("where") is not None:
            fit &= resize(np.asarray(x["where"], float), h, w, Image.Resampling.BILINEAR).ravel() > .3
        fits.append(fit)
    return out, fits


def modules(world, scene=None, beasts=(), seafloor=None):
    """The module to add to an Engine (after Population); none unless "travel.on" is True."""
    return [Ways(scene, beasts, seafloor)] if world.data["settings"].get("travel.on") is True else []


class Ways(Module):
    name = "travel"
    needs = ("environment", "transport")
    step_years = 50
    reads = ("grid", "planet", "land", "elevation", "temperature", "coldest", "warmest", "rain", "river_flow", "sea_ice",
             "animals", "resources", "links")
    uses = ("people", "farming", "harm", "tools")
    writes = ("travel", "drifted")
    shares = writes
    settings = {"closed": [], "dry": [], "lost": []}

    def __init__(self, scene=None, beasts=(), seafloor=None):
        """scene: as engine.Environment takes it (full-size heights and the sea's currents). seafloor: full-size depth of
        the sea in m, positive down, where it is known."""
        self.scene, self.given, self.seafloor = scene, list(beasts), seafloor

    def start(self, state, rng):
        c = self.ground = Ground(state, self.scene, self.seafloor)
        g = state["grid"]
        c.scene_hops = list(dict.fromkeys((int(x[0]), int(x[1])) for x in _hops(g, True)))
        self.beasts, self.fits = _beasts(state, self.given)
        fixed = {"river": river(c), "herds": herds(c), "seasons": seasons(c), "passes": passes(c), "tide": tide(c),
                 "drift": drift(c), **strange(c)}
        self.fixed = fixed
        self.made, self.last = {}, None
        state["travel"], state["drifted"] = {}, {}
        self.update(state)

    def update(self, state):
        """The ways as they stand now; nothing is redone while nothing they rest on has changed."""
        c = self.ground
        people, farming, harm, tools = (state.get(k) for k in ("people", "farming", "harm", "tools"))
        def cells(name):
            out = np.zeros(c.n, bool)
            out[[x for x in state.setting(name) or () if 0 <= x < c.n]] = True
            return out
        shut = {"closed by you": cells("closed")}
        dry = cells("dry")
        if harm is not None:                        # this year's disasters, as trade.py takes them
            harm = np.asarray(harm)
            shut["a disaster has cut the way"] = harm[1].ravel() > .005
            dry |= harm[0].ravel() >= .3            # a severe drought
        lived = farms = None
        if people is not None:
            lived = np.asarray(people).sum(0).ravel() > 0
            farms = (np.asarray(farming) > 0).any(0).ravel() if farming is not None and len(farming) else lived & False
        tooled = None if tools is None else np.asarray(tools[0]).ravel() > 0
        lost = set(state.setting("lost") or ())
        # wells are dug by people who live there or next to it, and have something to cut with where tools are modelled
        dug = np.ones(c.n, bool) if lived is None else lived | c.around(lived, False).any(0)
        if tooled is not None:
            dug = dug & tooled
        # a tamed kind is kept where it fits and can be driven from somebody who herds or farms
        kept = []
        for beast, fit in zip(self.beasts, self.fits):
            if beast["name"] in lost:
                fit = fit & False
            elif farms is not None:
                joined = fit[c.src] & fit[c.dst]
                label = _groups_of(fit, {"src": c.src[joined], "dst": c.dst[joined]})
                fit = fit & np.isin(label, label[fit & farms])
            kept.append(fit)
        # the links are only worked out again when something they rest on has changed
        key = (b"".join(x.tobytes() for x in [*shut.values(), dry, dug, *kept]), tuple(sorted(lost)))
        if key == self.last:
            state["travel"] = dict(self.out)        # a year replayed from a snapshot holds older links
            return
        self.last = key
        made = dict(self.fixed)
        made["pack"] = pack(c, self.beasts, kept)
        made["desert"] = desert(c, self.beasts, kept, dug, dry)
        made["snow"] = snow(c, self.beasts, kept)
        self.made = made
        out = {name: way.entry(shut) for name, way in made.items()}
        entry = out["pack"]
        if not len(entry["src"]):
            fitting = any(f.any() for f in self.fits)
            entry["why_not"] = ("No tamed animal that carries or pulls is known." if not self.beasts else
                                "The tamed animals have been lost." if {b["name"] for b in self.beasts} <= lost else
                                "No tamed kind fits any climate here." if not fitting else
                                entry["why_not"] if any(f.any() for f in kept) else
                                "Nobody herds or farms where a tamed kind could live, so none is kept.")
        if dry.any():
            water = made["desert"].water
            failed = np.flatnonzero(dry & (water["spring"] | water["well"]))
            if failed.size:
                out["desert"]["closed"]["springs and wells have run dry"] = failed.tolist()
        self.out = out
        state["travel"] = dict(out)

    def step(self, state, years, rng):
        draws = rng.random(self.ground.n)                  # always drawn, so one change does not shuffle the rest
        self.update(state)
        people = state.get("people")
        if people is None:
            return
        e = state["travel"]["drift"]
        here = np.asarray(people).sum(0).ravel()
        found = dict(state["drifted"])
        for a, b, days, risk in zip(e["src"].tolist(), e["dst"].tolist(), e["days"].tolist(), e["risk"].tolist()):
            key = f"{a}>{b}"
            # a raft carried off from an inhabited shore once in 1,000 years (assumption), and someone on it lives
            if key in found or not here[a] or here[b] or draws[a] >= 1 - math.exp(-years / 1000 * (1 - risk)):
                continue
            found[key] = {"year": state.year, "days": round(days, 1)}
            state.event("A few people were carried off to far land", "storms and currents, rare and mostly fatal",
                        [cause("days adrift", days, 10, "days", "required", {"planet": "liquid"}),
                         cause("chance to live", 1 - risk, 0, "share", "helped", {"planet": "liquid"})],
                        places=[str(a), str(b)])
        state["drifted"] = found


# -- answers ---------------------------------------------------------------------------------------------------------
def _way(engine, year, way):
    now = engine.at(year)
    module = next(m for m in engine.modules if m.name == "travel")
    if way not in now["travel"]:
        raise ValueError(f"the ways are: {', '.join(now['travel'])}")
    return now["travel"][way], module.made[way]     # module.made: as last worked out, for the needs only


def why(engine, year, way, cell):
    """The causes of a way at a cell, met and unmet."""
    _, made = _way(engine, year, way)
    return [cause(factor, np.clip(np.asarray(v, float)[cell], -1e12, 1e12), least, unit, "required", {"planet": key})
            for factor, v, least, unit, key in made.needs]


def why_not(engine, year, way, cell):
    """Why this way does not lead from a cell; empty when it does."""
    entry, made = _way(engine, year, way)
    if cell in entry["src"] or cell in entry["dst"]:
        return []
    out = [f"It needs {factor}, which is lacking here." for factor, v, least, _, _ in made.needs
           if np.asarray(v, float)[cell] < least]
    out += [f"Closed: {reason}." for reason, cells in entry["closed"].items() if cell in cells]
    if way == "desert" and not out:
        out.append("The next water is farther than anyone here can carry enough for.")
    return out or ([entry["why_not"]] if entry["why_not"] else
                   ["No neighbouring place also meets its needs in any month."])
