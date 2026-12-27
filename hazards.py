"""Natural hazards from the planet's own causes. The world is only read; a worldbuilding-grade model, not a forecast.

    h = hazards((world, sim, elev, flows, tectonics, faults))      # the scene engine.Environment takes
    h["grid"]                      w, h, lat, lon (the same cells as engine.Environment at the same size)
    h["hazards"][key]              name, can, reason (why it cannot happen), rate (times a year, per cell), what (what is
                                   counted), strength and unit, because (causes with values), sure
    h["ash"], h["soil"]            how often ash falls (a year), and 0 to 1 how much richer ash makes the soil later
    h["cooling"]                   what the largest eruptions do to the whole planet's temperature
    explain(h, key, cell)          the same for one cell, with the local values

    Engine(world, [Environment(scene), Hazards(scene)])            # single events, only with "hazards.draw": True
    now["harm"]  (2, h, w): share of crops lost and of people harmed this year; now["cooling"]: the cool spells in force

Constants are Earth measurements with their source, or marked as assumptions; the same rules run on every planet.

Known gaps: faults missing from the list make no quakes (Anatolia, the Caribbean on Sample Earth); hot spots are drawn
by seed; no upper winds are simulated (see `_shear`); the sea has no upwelling, so cold coasts are too mild.
"""
import math

import numpy as np
from PIL import Image

from engine import Causes, Module
from minerals import ramp
from peoples import cause
from planet import EARTH_HEAT, LIQUIDS, inner_heat, plate_haste
from planet import world as planet_world
from rivers import evaporation_limit, resize
from routes import Ground, ocean

EARTH_KM = 6371.
# -- earthquakes: the rock's strength times fault area times slip rate is the energy that builds up each year
RIGID = 4e10                # Pa, shear strength of rock
# kind: (width that breaks km, share of the slip that comes as quakes, longest single break km). Widths and shares are
# typical ranges, the longest breaks those seen (Chile 1960, Tibet 1950, San Andreas 1857); picking them is assumption.
QUAKE = {"subduction": (150., .5, 1000.), "collision": (80., .5, 500.), "transform": (15., .7, 400.),
         "rift": (15., .5, 100.), "ridge": (8., .2, 100.)}
MOVING = {"active": 1., "recent": .3, "old": .03, "ancient": 0.}        # assumption: share of the drawn speed still moving
# -- volcanoes
# Eruptions of size (VEI) 4 or more: about .6 a year on Earth, each step up about 7 times rarer (Newhall & Self 1982;
# Newhall, Self & Robock 2018 give 1 to 2 of size 7 in 1,000 years). Over some 35,000 km of arcs at about 6 cm a year.
ARC_RATE = .6 / 35_000      # a year per km of arc
RIFT_RATE = ARC_RATE / 3    # assumption
SPOTS = 45                  # hot spots on Earth (Courtillot et al. 2003 list 49); where they sit here is drawn by seed
SPOT_RATE = .005            # size 4+ a year per hot spot (assumption)
STEP_RARER = 7.
ARC_KM = 170.               # trench to volcanoes, as geomaker.ARC_OFFSET
ASH_KM = 400.               # how far ash is mostly carried at 1 g (assumption); higher plumes under weaker gravity
# Summer cooling after Pinatubo (size 6) was about .5 °C, after Tambora (size 7) .4 to .7 °C on average.
COOL = {6: .4, 7: .8}
CROPS_PER_DEGREE = .06      # share of the harvest lost per °C (Zhao et al. 2017, PNAS 114:9326: 3 to 7 %)
# -- storms
# A great storm is fed by vapour from the sea: heat of vaporization / R times vapour's share of the air. Earth's
# hurricanes need a 26.5 °C sea (Gray 1968); that value of this number is the line for every liquid (assumption).
FUEL = LIQUIDS["water"]["k"] * math.exp(-LIQUIDS["water"]["k"] * (1 / 299.65 - 1 / 373.15))
OMEGA = 7.292e-5            # Earth's spin, 1/s
STORMS = 45 / 1e8           # storms of hurricane strength a year (about 45) per km2 of sea that can start them (about 1e8)
HURRICANE = 33.             # m/s
SEA_MEMORY = 90 * 86400     # s the top of the sea keeps a current's heat (Frankignoul & Hasselmann 1977: 2 to 6 months)
EDDIES = .3                 # real upper winds against the frictionless limit (Earth's subtropical jet: 40 of 130 m/s)
HUMID = .8                  # relative humidity of the air just over a sea (Emanuel 1986)
# -- tsunamis
LIFT_SHARE = .3             # sea floor raised per metre of slip on a fault dipping about 17 degrees
SHOALING = (4000 / 10) ** .25   # Green's law: a wave grows from 4 km deep water to 10 m at the shore
# -- ground and weather
GUST = 6.                   # m/s: scale of strong winds over open ground on Earth (assumption)
LIFT = 7.                   # m/s: wind that starts lifting dry sand on Earth (Bagnold 1941)
FIRE_OXYGEN = "oxygen"      # fire needs at least about 16 % oxygen (Belcher & McElwain 2008)

NAMES = {"quake": "Earthquakes", "volcano": "Volcanoes", "tsunami": "Tsunamis", "storm": "Great storms",
         "flood": "Floods", "drought": "Droughts", "dust": "Dust storms", "fire": "Wildfires", "slide": "Landslides"}


class _Planet:
    """The grid and the numbers every hazard reads."""

    def __init__(self, scene, size, age, seed):
        world, sim, elev, flows, tectonics, faults = scene
        self.world, self.tec, self.faults, self.age, self.seed = world, tectonics, faults, age, seed
        self.p = p = world.planet or planet_world()
        g = self.g = Ground(world, sim, elev, flows, size)
        h, w = self.shape = g.h, g.w
        self.lat, self.lon = g.lat, ((np.arange(w) + .5) / w - .5) * world.lon_span
        self.km = EARTH_KM * world.size
        self.xyz = _xyz(self.lat[:, None] + 0 * self.lon, self.lon + 0 * self.lat[:, None]).reshape(-1, 3)
        self.cell_km = np.sqrt(g.km_x * g.km_y)[:, None] + np.zeros((h, w))
        self.liquid = p.get("liquid", "water")
        self.wet = self.liquid != "none" and p.get("liquid_present", True)
        self.rains = self.wet and self.liquid != "lava"
        self.sea = ~g.land if self.wet else np.zeros(self.shape, bool)
        self.air = p["pressure"]
        self.atm = p.get("atmosphere", "oxygen")
        self.density = self.air * 288.15 / (p["mean_temp"] + 273.15) * (44 / 29 if self.atm == "thick co2" else 1)
        self.grav = p["gravity"]
        self.day = p["inputs"]["rotation_hours"]
        self.moving = plate_haste(p, age) > 0
        own, tides = inner_heat(p, age)
        self.heat = (own + tides) / EARTH_HEAT
        self.hot = age < p["heat_life"] or tides >= EARTH_HEAT
        earthly = self.liquid == "water" and self.atm == "oxygen"
        self.sure = "known on Earth" if earthly else "possible"
        months = lambda a: np.stack([resize(m, h, w, Image.Resampling.BILINEAR) for m in a])
        self.rain = np.maximum(months(sim["P"]), 0) if self.rains else np.zeros((12, h, w))
        self.temp = months(sim["T"])
        melt = LIQUIDS.get(self.liquid, {}).get("melt", 0)
        self.thaw = ramp(self.temp.max(0) - melt, 0, 8)      # 0 where the ground stays frozen all year
        liquid = self.temp > melt
        # water reaching the ground: snow waits, then half of what lies there runs off each thawed month (assumption)
        lying, self.water = np.zeros((h, w)), np.zeros_like(self.rain)
        for m in range(36):
            lying += np.where(liquid[m % 12], 0, self.rain[m % 12])
            off = np.where(liquid[m % 12], lying / 2, 0)
            lying -= off
            self.water[m % 12] = np.where(liquid[m % 12], self.rain[m % 12], 0) + off
        # what the air could evaporate from thawed ground in a year (mm)
        self.demand = (np.where(liquid, evaporation_limit(self.temp, self.liquid), 0).sum(0) / 12 if self.rains
                       else np.zeros((h, w)))
        self.drift = _drift(world, sim["T"].mean(0), h, w) if self.wet else np.zeros((h, w))

    def row_col(self, lat, lon):
        """Cell of each place, and whether it is on the map."""
        h, w = self.shape
        row = np.rint(np.interp(-lat, -self.lat, np.arange(h))).astype(int)
        col = np.floor((lon / self.world.lon_span + .5) * w).astype(int)
        on = (lat <= self.lat[0] + 5) & (lat >= self.lat[-1] - 5)
        if self.world.wrap:
            col %= w
        else:
            on &= (col >= 0) & (col < w)
        return row, np.clip(col, 0, w - 1), on


def _xyz(lat, lon):
    a, b = np.radians(lat), np.radians(lon)
    return np.stack([np.cos(a) * np.cos(b), np.cos(a) * np.sin(b), np.sin(a)], -1)


def _dist(P, a, b):
    """km between every row of unit vectors a and b."""
    return np.arccos(np.clip(a @ b.T, -1, 1)) * P.km


def _drift(world, t, h, w):
    """How much warmer or colder the currents make the sea (°C): the model's climate leaves them out on open water."""
    u, v = ocean(world)
    sea = ~world.land
    H, W = t.shape
    dt = 5 * 86400
    J, I = np.mgrid[0:H, 0:W].astype(float)
    y = np.clip(J + v * dt / (world.dy * 1000)[:, None], 0, H - 1)          # where the water came from; row 0 is north
    x = I - u * dt / (world.dx * 1000)[:, None]
    x = x % W if world.wrap else np.clip(x, 0, W - 1)
    j, i = np.floor(y).astype(int), np.floor(x).astype(int)
    fy, fx = y - j, x - i
    j1, i1 = np.minimum(j + 1, H - 1), (i + 1) % W
    from_ = [(a, b, f * sea[a, b]) for a, b, f in ((j, i, (1 - fy) * (1 - fx)), (j, i1, (1 - fy) * fx),
                                                   (j1, i, fy * (1 - fx)), (j1, i1, fy * fx))]
    total = sum(f for *_, f in from_)
    keep = math.exp(-dt / SEA_MEMORY)
    now = t
    for _ in range(int(3 * SEA_MEMORY / dt)):
        came = np.where(total > 0, sum(f * now[a, b] for a, b, f in from_) / np.maximum(total, 1e-9), now)
        now = np.where(sea, keep * came + (1 - keep) * t, t)
    share = resize(sea.astype(float), h, w, Image.Resampling.BILINEAR)
    return resize((now - t) * sea, h, w, Image.Resampling.BILINEAR) / np.maximum(share, .2)


def _carry(P, lat, lon, amount, u, v, reach_km, step_km, poleward=0., over_land=1.):
    """What the model's winds carry from the places, summed per cell. Each place's amount reaches a cell it passes once,
    less the farther it has come (e-fold `reach_km`); `over_land` is how much survives each step over land."""
    out = np.zeros(P.shape)
    world = P.world
    lat, lon, left = lat.copy(), lon.copy(), amount.astype(float).copy()
    steps = 1 + int(min(2.5 * reach_km / step_km, 40))
    for k in range(steps):
        row, col, on = P.row_col(lat, lon)
        left = np.where(on, left, 0)
        share = np.minimum(1, step_km / P.cell_km[row, col]) if k else 1.
        np.add.at(out, (row, col), left * share)
        wr = np.clip(np.rint(np.interp(-lat, -world.lat, np.arange(world.h))).astype(int), 0, world.h - 1)
        wc = np.floor((lon / world.lon_span + .5) * world.w).astype(int) % world.w
        du, dv = u[wr, wc] - poleward * .5, v[wr, wc] + poleward * np.sign(lat)
        n = np.maximum(np.hypot(du, dv), .2)
        lat = np.clip(lat + dv / n * step_km / P.km * 57.3, -89, 89)
        lon = (lon + du / n * step_km / P.km * 57.3 / np.cos(np.radians(lat)) + 180) % 360 - 180
        left = left * math.exp(-step_km / max(reach_km, 1)) * np.where(P.g.land[row, col], over_land, 1)
    return out


def _entry(P, rate, strength, what, unit, because, reason=None, sure=None, local=None):
    rate = np.where(rate > 1e-5, rate, 0.) if reason is None else np.zeros(P.shape)
    if reason is None and not rate.any():
        reason = "Nowhere on this world do the conditions for it come together."
    return {"can": reason is None, "reason": reason, "rate": rate, "strength": np.where(rate > 0, strength, 0.),
            "what": what, "unit": unit, "because": because, "sure": sure or P.sure, "local": local or {}}


# -- plate edges ----------------------------------------------------------------------------------------------------
def _edges(P):
    """Every sample along every moving fault: place, kind, yearly moment a (quakes of m or more: a (10^(max-m) - 1)),
    largest magnitude, arc length that feeds volcanoes, and where those volcanoes stand."""
    keys = ("lat", "lon", "a", "big", "kind", "speed", "arc", "rift", "vlat", "vlon", "tlat", "tlon", "wide", "long")
    out = {k: [] for k in keys}
    if P.moving:
        P.tec.find_continents()
        for f in P.faults:
            if f["type"] == "connect" or not MOVING.get(f["age"], 1.):
                continue
            L = P.tec.line(f)
            if L is None:
                continue
            n = len(L["s"])
            ds = np.full(n, L["len"] * P.world.size / n)
            speed = float(np.clip(f["speed"], 0, 12)) * MOVING.get(f["age"], 1.)     # cm a year
            over, under = L["over"] > .5, L["under"] > .5
            if f["type"] == "converge":
                kind = np.where(over & under, "collision", "subduction")
            elif f["type"] == "diverge":
                kind = np.where(over | under, "rift", "ridge")
            else:
                kind = np.full(n, "transform")
            W, coupled, longest = (np.array([QUAKE[k][i] for k in kind]) for i in range(3))
            area = np.minimum(longest, L["len"] * P.world.size) * W
            big = 4.07 + .98 * np.log10(np.maximum(area, 1))             # Wells & Coppersmith 1994
            moment = RIGID * ds * 1e3 * W * 1e3 * speed / 100 * coupled
            lat = -L["Y"] / 111.2
            lon = (L["xy"][:, 0] - .5) * P.world.lon_span
            # the surface that breaks under a trench or a collision dips under the plate on top: shaking is over it
            dip = np.isin(kind, ("subduction", "collision")) * W / 2 / P.world.size / 111.2
            qlat = np.clip(lat - dip * L["ny"], -89, 89)
            qlon = lon + dip * L["nx"] / np.cos(np.radians(lat)).clip(.1)
            arc = kind == "subduction"
            vlat = np.clip(lat - arc * L["ny"] * ARC_KM / P.world.size / 111.2, -89, 89)
            vlon = lon + arc * L["nx"] * ARC_KM / P.world.size / 111.2 / np.cos(np.radians(lat)).clip(.1)
            for k, v in zip(keys, (qlat, qlon, moment / (2 * 10 ** (1.5 * big + 9.1)), big, kind, np.full(n, speed),
                                   np.where(arc, ds * speed / 6, 0),       # melt comes with the ocean floor that sinks
                                   np.where(kind == "rift", ds * speed / 6, 0), vlat, vlon, lat, lon, W,
                                   area / W)):
                out[k].append(v)
    return {k: np.concatenate(v) if v else np.zeros(0, "<U10" if k == "kind" else float) for k, v in out.items()}


def _quakes(P, E):
    h, w = P.shape
    reach = np.maximum(100., .6 * P.cell_km).ravel()
    n = len(E["lat"])
    rate, big, fastest = np.zeros(h * w), np.zeros(h * w), np.zeros(h * w)
    if n:
        d = _dist(P, P.xyz, _xyz(E["lat"], E["lon"]))
        near = np.exp(-(d / reach[:, None]) ** 2)
        six = E["a"] * np.maximum(10 ** (E["big"] - 6) - 1, 0)          # a year of magnitude 6 or more from each sample
        rate = np.where((d < 2 * reach[:, None]), near, 0) @ six
        close = d < 2 * reach[:, None]
        big = np.where(close, E["big"], 0).max(1)
        fastest = np.where(close, E["speed"], 0).max(1)
    total = float((E["a"] * np.maximum(10 ** (E["big"] - 7) - 1, 0)).sum())
    why = [cause("plate speed", float(E["speed"].mean()) if n else 0, 0, "cm a year", "required", {"planet": "plates"}),
           cause("quakes of magnitude 7 or more on the whole planet", total, 0, "a year"),
           cause("largest possible magnitude", float(E["big"].max()) if n else 0, 0, "")]
    reason = None if n else ("No plates are moving: the planet's inner heat is used up." if not P.moving else
                             "No plates are moving: no fault on this world is still active.")
    return _entry(P, rate.reshape(h, w), big.reshape(h, w), "quakes of magnitude 6 or more within about 100 km",
                  "largest magnitude", why, reason, local={"plate speed (cm a year)": fastest.reshape(h, w)})


# -- volcanoes, ash, soil, cooling ------------------------------------------------------------------------------------
def _volcanoes(P, E):
    water = P.liquid == "water" and P.wet and P.sea.any()
    lat, lon = E["vlat"], E["vlon"]
    arc, rift = E["arc"] * ARC_RATE, E["rift"] * RIFT_RATE
    rate = arc + rift                                                   # a year of size 4 or more
    # water carried down with sinking sea floor makes melt that bursts into ash; without it, mostly lava
    ashy = np.where(arc > 0, .9 if water else .2, .25)
    spots = 0
    if P.hot:
        spots = int(round(SPOTS * min(P.heat, 10) * P.world.size ** 2))
        rng = np.random.default_rng([P.seed, 7])
        slat = np.degrees(np.arcsin(rng.uniform(-1, 1, spots)))
        slon = rng.uniform(-180, 180, spots)
        lat, lon = np.concatenate([lat, slat]), np.concatenate([lon, slon])
        rate = np.concatenate([rate, np.full(spots, SPOT_RATE)])
        ashy = np.concatenate([ashy, np.full(spots, .1)])
    else:
        rate = rate * 0
    row, col, on = P.row_col(lat, lon)
    here, ash_src = np.zeros(P.shape), np.zeros(P.shape)
    np.add.at(here, (row[on], col[on]), rate[on])
    np.add.at(ash_src, (row[on], col[on]), (rate * ashy)[on])
    ash = np.zeros(P.shape)
    u, v = ((P.world.season[0][k] + P.world.season[1][k]) / 2 for k in "uv")
    reach = ASH_KM / P.grav if P.air > .001 else 0.
    at = np.flatnonzero(ash_src)
    if len(at):
        r, c = np.divmod(at, P.shape[1])
        step = max(.6 * float(np.median(P.cell_km)), 1)
        ash = (_carry(P, P.lat[r], P.lon[c], ash_src.ravel()[at], u, v, reach, step) if reach
               else ash_src.copy())
    share = np.divide(ash_src, here, out=np.zeros(P.shape), where=here > 0)
    # size reached about once in a thousand years somewhere on the planet
    total = float(rate.sum())
    biggest = min(8, 4 + max(0, math.floor(math.log(max(total * 1000, 1), STEP_RARER)))) if total else 0
    reason = (None if total else "The planet's inner heat is used up, so nothing melts to erupt." if not P.hot else
              "No plate edge or hot spot on this world erupts.")
    why = [cause("inner heat against Earth's", P.heat, 0, "times", "required", {"planet": "inner heat"}),
           cause("hot spots", spots, 0, "", "helped", {"planet": "inner heat"}),
           cause("eruptions of size 4 or more on the whole planet", total, 0, "a year"),
           cause("eruptions that burst into ash", float((rate * ashy).sum() / total) if total else 0, 0, "share",
                 "helped", {"planet": "water in the melt"}),
           cause("how far the winds carry ash", reach, 0, "km", "helped", {"planet": "winds"})]
    out = _entry(P, here, np.where(here > 0, biggest, 0), "eruptions of size (VEI) 4 or more in this cell",
                 "largest size (VEI) in about 1,000 years", why, reason, sure="possible",      # hot spot places are drawn
                 local={"share that is ash (the rest lava)": share})
    if reason:
        ash = np.zeros(P.shape)
    wet_enough = ramp(P.rain.sum(0), 200, 800)
    soil = np.clip(ash / .002, 0, 1) * wet_enough * P.g.land      # assumption: ash every 500 years keeps soil young
    return out, ash, soil, _cooling(P, total * float((rate * ashy).sum() / total) if total else 0.)


def _cooling(P, ashy_rate):
    """The whole planet's cooling after its largest ash eruptions, by its own air and gravity."""
    air = min(P.air / .1, 1) / (1 + max(P.air - 1, 0) / 2)          # assumption: thin air drops it, thick hides it already
    out = {"can": bool(ashy_rate) and air > 0, "years": 0, "sizes": {}, "reason": None, "sure": P.sure}
    if not out["can"]:
        out["reason"] = ("There is no air to hold a haze that would shade the ground." if not P.air else
                         "No eruption here throws ash and gas high.")
        return out
    out["years"] = max(1, round(1.5 / P.grav))                       # haze falls faster under stronger gravity
    out["sizes"] = {size: {"degrees": round(c * air, 2), "rate": ashy_rate / STEP_RARER ** (size - 4)}
                    for size, c in COOL.items()}
    return out


# -- tsunamis ---------------------------------------------------------------------------------------------------------
def _tsunami(P, E):
    h, w = P.shape
    land = P.g.land
    rate, tall, hours = np.zeros(h * w), np.zeros(h * w), np.zeros(h * w)
    sea = P.sea
    near_sea = np.zeros(P.shape, bool)
    for dy, dx in ((-1, 0), (1, 0), (0, -1), (0, 1)):
        near_sea |= np.roll(sea, (dy, dx), (0, 1))
    coast = np.flatnonzero(land & near_sea)
    src = np.flatnonzero(np.isin(E["kind"], ("subduction", "collision")))
    # the floor jumps up along the trench, on the seaward side of the break, not under the land where its middle is
    if len(src):                                        # only under the sea does the floor's jolt lift water
        row, col, on = P.row_col(E["tlat"][src], E["tlon"][src])
        wet = np.zeros(len(src), bool)
        for dy, dx in ((0, 0), (-1, 0), (1, 0), (0, -1), (0, 1)):
            wet |= sea[np.clip(row + dy, 0, h - 1), (col + dx) % w]
        src = src[wet & on]
    if len(src) and len(coast):
        a, b = P.xyz[coast], _xyz(E["tlat"][src], E["tlon"][src])
        d = _dist(P, a, b)
        blocked = np.zeros(d.shape, np.int8)
        for t in (.2, .35, .5, .65, .8):                # land in the way stops the wave
            m = a[:, None, :] * (1 - t) + b[None, :, :] * t
            lat = np.degrees(np.arcsin(m[..., 2] / np.linalg.norm(m, axis=-1)))
            row, col, _ = P.row_col(lat, np.degrees(np.arctan2(m[..., 1], m[..., 0])))
            blocked += land[row, col]
        clear = blocked <= 1
        d = np.maximum(d - P.cell_km.ravel()[coast][:, None] / 2, 1)        # the coast is half a cell from the middle
        big, wide, long = (E[k][src] for k in ("big", "wide", "long"))
        # slip from the quake's moment over the area that breaks, then the floor it raises
        lift = LIFT_SHARE * 10 ** (1.5 * big + 9.1) / (RIGID * wide * long * 1e6)
        # the long crest spreads slowly near the fault and in all directions farther than the fault is long
        tallest = lift * SHOALING * np.sqrt(np.minimum(1, wide / d) * np.minimum(1, long / d))
        # slip grows 10^0.5 times per step of magnitude, so this size still brings 1 m here
        need = np.maximum(7., big - 2 * np.log10(np.maximum(tallest, 1e-9)))
        often = E["a"][src] * np.maximum(10 ** (big - need) - 1, 0) * clear
        height = np.where(often > 0, tallest, 0)
        rate[coast] = often.sum(1)
        best = height.argmax(1)
        tall[coast] = height[np.arange(len(coast)), best]
        speed = math.sqrt(9.81 * P.grav * 4000) * 3.6   # km/h over 4 km deep sea
        hours[coast] = d[np.arange(len(coast)), best] / speed * (tall[coast] > 0)
    reason = ("There is no sea: nothing is liquid at the surface." if not sea.any() else
              "No plates are moving, so no quake lifts the sea floor." if not len(E["lat"]) else
              "No fault under the sea breaks in a way that lifts the water." if not len(src) else None)
    why = [cause("sea floor faults that can lift the water", len(src) > 0, 1, "", "required", {"planet": "plates"}),
           cause("wave speed in deep sea", math.sqrt(9.81 * P.grav * 4000) * 3.6, 0, "km/h", "helped",
                 {"planet": "gravity"})]
    return _entry(P, rate.reshape(h, w), tall.reshape(h, w), "waves of 1 m or more reaching this coast",
                  "tallest wave, m", why, reason, local={"hours of warning for the tallest": hours.reshape(h, w)})


# -- great storms -----------------------------------------------------------------------------------------------------
def _shear(P, months):
    """How much the wind changes from the ground to high up (m/s), per cell, in the season of `months`.

    Assumption: no upper winds are simulated. Air rising over the warmest sea and moving poleward keeps its spin
    (Held & Hou 1980), so high winds grow with the distance from that rising belt and with the planet's spin. Each
    longitude has its own belt, over the warmest sea within 30 degrees of it."""
    t = P.temp[months].mean(0) + P.drift
    tropic = P.sea & (np.abs(P.lat) < 90 / P.world.cells)[:, None]
    warm = np.where(tropic, t, -np.inf)
    w = P.shape[1]
    near = max(1, round(w * 30 / P.world.lon_span))
    top = np.max([np.roll(warm, k, 1).max(0) for k in range(-near, near + 1)], axis=0)
    weight = np.where(tropic, np.exp(np.minimum(t - np.where(np.isfinite(top), top, 0), 0) / .5), 0)
    total, moment = weight.sum(0), (weight * P.lat[:, None]).sum(0)
    belt = sum(np.roll(moment, k) for k in range(-near, near + 1)) / np.maximum(
        sum(np.roll(total, k) for k in range(-near, near + 1)), 1e-9)
    c = np.cos(np.radians(P.lat))[:, None]
    return EDDIES * OMEGA * 24 / P.day * P.km * 1000 * np.abs(np.cos(np.radians(belt)) ** 2 - c ** 2) / c


def _strongest(P, warm, liq):
    """The strongest wind (m/s) a sea this warm can drive (Emanuel 1986; Bister & Emanuel 1998): the heat the sea can
    still give the air, turned into wind by the drop from the sea's temperature to that at the top of the storm."""
    sun = P.p["inputs"]["brightness"] / P.p["inputs"]["distance"] ** 2
    top = 255.15 * sun ** .25 / 2 ** .25                        # the thin upper air (Pierrehumbert 2010)
    molar = .044 if P.atm == "thick co2" else .029
    heat = liq["k"] * 8.314 * np.minimum(np.exp(-liq["k"] * (1 / warm - 1 / (liq["boil"] + 273.15))) / P.air, 1) / molar
    wind2 = np.zeros(P.shape)
    for _ in range(4):                                          # low pressure in the eye lets the sea give off more
        low = np.minimum(wind2 / (8.314 / molar * warm), .2)
        wind2 = .9 * np.maximum(warm - top, 0) / top * (heat * (1 / (1 - low) - HUMID) + 1000)
    return np.sqrt(wind2)


def _storms(P):
    g = P.g
    sea_warm = g.T_warm + P.drift
    spin = 24 / P.day
    f = 2 * OMEGA * spin * np.abs(np.sin(np.radians(P.lat)))[:, None] + 0 * P.lon
    least = 2 * OMEGA * math.sin(math.radians(5))           # none within 5 degrees of Earth's equator (Gray 1968)
    liq = LIQUIDS.get(P.liquid)
    fuel = np.zeros(P.shape)
    if P.rains and P.air > 0:
        warm = np.maximum(sea_warm + 273.15, 1)
        vapour = np.minimum(np.exp(-liq["k"] * (1 / warm - 1 / (liq["boil"] + 273.15))) / P.air, 1)
        fuel = liq["k"] * vapour / FUEL * P.sea
    # summer in each half; storms need the wind to change little with height (DeMaria et al. 2001: under 10 to 20 m/s)
    north = (P.lat >= 0)[:, None]
    shear = np.where(north, _shear(P, [6, 7, 8]), _shear(P, [0, 1, 2]))
    start = (ramp(fuel, .94, 1.06) * ramp(f / least, .6, 2.) * ramp(-shear, -20, -10) * min(spin, 1) ** .5 * P.sea)
    area = (g.km_x * g.km_y)[:, None]
    born = start * area * STORMS
    wind = (_strongest(P, np.maximum(sea_warm + 273.15, 1), liq) * P.sea if P.rains and P.air > 0
            else np.zeros(P.shape)) * math.sqrt(min(P.density, 4))              # the same push as this wind on Earth
    rate, top = np.zeros(P.shape), np.zeros(P.shape)
    for season, half in ((1, P.lat >= 0), (0, P.lat < 0)):              # each half's storms ride its summer winds
        at = np.flatnonzero(born * half[:, None])
        if not len(at):
            continue
        r, c = np.divmod(at, P.shape[1])
        step = max(.6 * float(np.median(P.cell_km)), 1)
        u, v = (P.world.season[season][k] for k in "uv")
        go = lambda amount: _carry(P, P.lat[r], P.lon[c], amount, u, v, 2500, step, poleward=.4 * min(spin, 2),
                                   over_land=.4)
        here = go(born.ravel()[at])
        rate += here
        np.maximum(top, np.divide(go((born * wind).ravel()[at]), here, out=np.zeros(P.shape), where=here > 0), out=top)
    top = np.maximum(top, wind * (rate > 0))            # over a warmer sea on the way, a storm grows to what that allows
    reason = ("There is no air, so no wind." if not P.air else
              "There is no sea to feed a storm: nothing is liquid." if not P.sea.any() else
              "Molten rock gives off too little vapour to feed a storm." if P.liquid == "lava" else
              f"The seas give off too little {P.liquid} vapour into this air to feed one." if not (fuel > .9).any() else
              "The planet turns too slowly to set a storm spinning." if not born.any() else None)
    hottest = float(sea_warm[P.sea].max()) if P.sea.any() else 0.
    why = [cause("warmest sea", hottest, 0, "°C", "required", {"planet": "temperature"}),
           cause("vapour fuel against what Earth's hurricanes need", float(fuel.max()), 1, "times", "required",
                 {"planet": "liquid"}),
           cause("day length", P.day, 0, "hours", "required", {"planet": "rotation"}),
           cause("air at the ground", P.air, 0, "times Earth's", "required", {"planet": "pressure"}),
           cause("change of wind with height that ends a storm", 20, 0, "m/s", "required", {"planet": "rotation"}),
           cause("storms born on the whole planet", float(born.sum()), 0, "a year")]
    return _entry(P, rate, np.maximum(top, HURRICANE * (rate > 0)), "great storms passing", "wind as it would push on Earth, m/s",
                  why, reason, local={"vapour fuel": fuel, "warmest sea with currents (°C)": sea_warm * P.sea,
                                      "change of wind with height (m/s)": shear * P.sea})


# -- floods, droughts, dust, fire, landslides -----------------------------------------------------------------------
def _floods(P):
    g = P.g
    total = P.rain.sum(0)
    swing = P.water.max(0) / np.maximum(total / 12, 10)         # wettest month against the average month
    river = ramp(np.log10(np.maximum(g.flow, 1)), 1.5, 4)
    flat = np.exp(-g.rough / 300)
    by_river = river * (.3 + .7 * ramp(swing, 1.3, 3.5))
    by_rain = ramp(P.water.max(0), 120, 500)
    # warm air holds more, so its downpours are heavier (Clausius-Clapeyron; Trenberth et al. 2003)
    downpour = np.ones(P.shape)
    if P.rains:
        wettest = np.maximum(np.take_along_axis(P.temp, P.water.argmax(0)[None], 0)[0] + 273.15, 1)
        usual = float(np.average(wettest[g.land], weights=total[g.land] + 1e-9))      # where the rain falls
        downpour = np.clip(np.exp(LIQUIDS[P.liquid]["k"] * (1 / usual - 1 / wettest)), .2, 1.5)
    # rivers overtop their banks about every 1.5 years (Leopold et al. 1964); a damaging flood is taken as rarer
    rate = .2 * np.maximum(by_river, .6 * by_rain) * (.3 + .7 * flat) * downpour * g.land * (total > 20) * P.thaw
    # depth of a full river, .27 Q^.39 (Moody & Troutman 2002), times how far the wet season swells it
    depth = np.maximum(.27 * np.maximum(g.flow, 0) ** .39 * np.maximum(swing, 1) ** .39, 3 * by_rain)
    reason = None if P.rains else "Nothing falls as rain here, so no river rises."
    why = [cause("most water in a month, rain and melt", float(P.water.max(0)[g.land].mean()), 0, "mm", "required",
                 {"planet": "rain"}),
           cause("largest river", float(g.flow.max()), 0, "m³/s", "helped", {"planet": "rivers"})]
    return _entry(P, rate, depth, "damaging floods", "water depth, m", why, reason,
                  local={"wettest month against the average": swing, "river flow (m³/s)": g.flow,
                         "downpours against the usual": downpour})


def _droughts(P):
    g = P.g
    total = P.rain.sum(0)
    spread = np.clip(.12 + 4 / np.sqrt(total + 20), .12, .7)         # dry places swing more (Conrad 1941; fit assumed)
    # chance that a year brings under three quarters of the usual rain AND under what could evaporate (where less than
    # that is all the ground can use, there is water to spare), taking the years as a bell curve
    short = np.maximum(total - np.minimum(.75 * total, P.demand), 0) / np.maximum(spread * total, 1e-9)
    rate = .5 * (1 - np.vectorize(math.erf)(short / math.sqrt(2))) * g.land * ramp(total, 80, 200) * P.thaw
    # a dry month is one with thawed ground and less rain than it could evaporate, at most 30 mm
    melt = LIQUIDS.get(P.liquid, {}).get("melt", 0)
    dry = ((P.temp > melt) & (P.rain < np.minimum(30, evaporation_limit(P.temp, P.liquid) / 12))).sum(0) \
        if P.rains else np.zeros(P.shape)
    reason = None if P.rains else "Nothing falls as rain here: the ground is always dry, so there is no drought."
    why = [cause("yearly rain on land", float(total[g.land].mean()), 0, "mm", "required", {"planet": "rain"}),
           cause("how much a year's rain swings", float(spread[g.land].mean()), 0, "share", "helped", {"planet": "rain"}),
           cause("what could evaporate in a year", float(P.demand[g.land].mean()), 0, "mm", "helped",
                 {"planet": "temperature"})]
    return _entry(P, rate, np.clip(spread * 100 * (1 + dry / 12), 0, 100), "years with under three quarters of the usual rain",
                  "rain missing in a bad one, %", why, reason,
                  local={"yearly rain (mm)": total, "could evaporate (mm)": P.demand, "dry months": dry})


def _sediment(P):
    """Where loose fine ground collects, 0 to 1: the floors of basins (Ginoux et al. 2001) and the mud that rivers and
    lakes leave behind."""
    g = P.g
    r = max(1, round(600 / float(np.median(P.cell_km))))
    around = [np.roll(g.e, k, 1) for k in range(-r, r + 1)]
    low, high = (f.reduce(around) for f in (np.minimum, np.maximum))
    pad = lambda a: np.pad(a, ((r, r), (0, 0)), mode="edge")
    low, high = (f.reduce([pad(a)[k:k + P.shape[0]] for k in range(2 * r + 1)])
                 for f, a in ((np.minimum, low), (np.maximum, high)))
    basin = (np.divide(high - g.e, high - low, out=np.zeros(P.shape), where=high - low > 50)) ** 5
    mud = np.maximum(ramp(np.log10(np.maximum(g.flow, 1)), 1, 3), ramp(g.lake, 0, .2))
    for axis in (0, 1):                                      # flood plains and old shores reach a cell to each side
        mud = np.maximum.reduce([mud, .5 * np.roll(mud, 1, axis), .5 * np.roll(mud, -1, axis)])
    return np.maximum(basin, mud)


def _dust(P):
    g = P.g
    total = P.rain.sum(0)
    wind = np.hypot(*[(P.world.season[0][k] + P.world.season[1][k]) / 2 for k in "uv"])
    wind = resize(wind, *P.shape, Image.Resampling.BILINEAR)
    density = max(P.density, 1e-9)
    need = LIFT * math.sqrt(P.grav / density)                       # Bagnold: heavier ground and thinner air need more
    gust = GUST * (.5 + .5 * wind) * min(density ** (-1 / 3), 6)    # the same sunlight drives thin air faster (assumption)
    # rain against what could evaporate: under .2 is desert, over .5 keeps a plant cover (UNEP 1992)
    arid = np.divide(total, P.demand, out=np.where(total > 0, 9., 0.), where=P.demand > 0)
    dry = 1 - ramp(arid, .2, .5)
    fine = _sediment(P)
    bare = np.exp(-g.rough / 400)
    # Earth's dust bowls: tens of days a year; plain ground gives a fifth of what a basin floor does (assumption)
    rate = 100 * np.exp(-(need / gust) ** 2) * dry * bare * (.2 + .8 * fine) * g.land * P.thaw
    reason = ("There is no air to lift dust." if not P.air else
              f"The air is too thin: it would take winds of {need:.0f} m/s to lift sand." if need > 3 * GUST * min(density ** (-1 / 3), 6)
              else "Rain keeps the ground damp and covered everywhere." if not (dry * g.land).any() else None)
    why = [cause("wind needed to lift sand", need, 0, "m/s", "required", {"planet": "pressure"}),
           cause("gravity", P.grav, 0, "g", "helped", {"planet": "gravity"}),
           cause("dry share of the land", float((dry > .5)[g.land].mean()), 0, "share", "required", {"planet": "rain"})]
    return _entry(P, rate, np.maximum(gust * 2, need), "days of blowing dust", "wind, m/s", why, reason,
                  local={"yearly rain (mm)": total, "loose fine ground (0 to 1)": fine})


def _fires(P):
    g, p = P.g, P.p
    total = P.rain.sum(0)
    grows = p.get("surface_life", True) and p.get("life", "carbon") == "carbon"
    fuel = ramp(total, 200, 900) * ramp(P.temp.mean(0), -8, 8) * g.land * bool(grows)
    dry = ((P.rain < 50) & (P.temp > 10)).sum(0) / 12
    # savanna burns every few years, wet forest every few hundred
    rate = fuel * (.005 + .6 * dry)
    load = fuel * (3 + 27 * ramp(total, 400, 1800))
    reason = ("Nothing that burns grows here." if not grows else
              "The air holds no free oxygen, so nothing can burn." if P.atm != FIRE_OXYGEN or not P.air else
              "Nothing that burns grows here." if not fuel.any() else None)
    why = [cause("free oxygen in the air", P.atm == FIRE_OXYGEN and P.air > 0, 1, "", "required", {"planet": "atmosphere"}),
           cause("land with plants to burn", float((fuel > .2)[g.land].mean()), 0, "share", "required", {"planet": "life"})]
    return _entry(P, rate, load, "fires passing over", "fuel burnt, tonnes a hectare", why, reason,
                  local={"warm dry months": dry * 12, "yearly rain (mm)": total})


def _slides(P, quakes):
    g = P.g
    steep = ramp(g.rough, 100, 800)
    soaked = ramp(P.rain.max(0), 50, 400)
    # heavier ground pulls harder against what holds it together, so slopes fail more often (assumed: with sqrt g)
    rate = steep * math.sqrt(P.grav) * (.002 + .15 * soaked + quakes["rate"]) * g.land
    speed = np.sqrt(9.81 * P.grav * g.rough)       # a fall of the height differences, half its energy lost to rubbing
    reason = None if steep[g.land].any() else "The land has no slopes steep enough."
    why = [cause("gravity", P.grav, 0, "g", "helped", {"planet": "gravity"}),
           cause("steep share of the land", float((steep > .2)[g.land].mean()), 0, "share", "required", {"planet": "relief"}),
           cause("wettest month", float(P.rain.max(0)[g.land].mean()), 0, "mm", "helped", {"planet": "rain"})]
    return _entry(P, rate, speed, "large landslides", "speed, m/s", why, reason,
                  local={"height differences (m)": g.rough, "wettest month (mm)": P.rain.max(0),
                         "quakes a year": quakes["rate"]})


def hazards(scene, size=90, age=4.5, seed=0):
    """Every hazard of a finished world. `age` in billion years; `seed` only places the hot spots."""
    P = _Planet(scene, size, age, seed)
    E = _edges(P)
    out = {"quake": _quakes(P, E)}
    out["volcano"], ash, soil, cooling = _volcanoes(P, E)
    out.update(tsunami=_tsunami(P, E), storm=_storms(P), flood=_floods(P), drought=_droughts(P), dust=_dust(P),
               fire=_fires(P), slide=_slides(P, out["quake"]))
    for key, entry in out.items():
        entry["name"] = NAMES[key]
    return {"grid": {"w": P.shape[1], "h": P.shape[0], "lat": P.lat.tolist(), "lon": P.lon.tolist()},
            "land": P.g.land, "hazards": out, "ash": ash, "soil": soil, "cooling": cooling}


def explain(h, key, cell):
    """One hazard in one cell, ready to show."""
    e = h["hazards"][key]
    rate = float(e["rate"].flat[cell])
    local = [cause(name, float(m.flat[cell]), 0, "", "helped", {"planet": name}) for name, m in e["local"].items()]
    return {"name": e["name"], "can": e["can"], "reason": e["reason"], "rate": rate, "what": e["what"],
            "every_years": round(1 / rate, 1) if rate else None, "strength": float(e["strength"].flat[cell]),
            "unit": e["unit"], "because": local + e["because"], "sure": e["sure"]}


# -- single events ----------------------------------------------------------------------------------------------------
# kind: (share of the mapped rate that is a great one, crops lost, people harmed). Assumptions.
GREAT = {"quake": (None, 0., .03), "volcano": (1 / STEP_RARER, .6, .05), "tsunami": (.1, .2, .1),
         "storm": (.02, .25, .01), "flood": (.02, .3, .01), "drought": (.008, .5, .005), "fire": (.002, .2, .003),
         "slide": (.005, .05, .01), "dust": (.00003, .15, .001)}
WHAT = {"quake": "a great earthquake", "volcano": "a great eruption", "tsunami": "a great wave", "storm": "a great storm",
        "flood": "a great flood", "drought": "a severe drought", "fire": "a great fire", "slide": "a great landslide",
        "dust": "a great dust storm"}


class _Why(Causes):
    """A drawn event's causes, put into words only when read: a long run has thousands."""
    __slots__ = ("of",)

    def __init__(self, *of):
        self.of = of

    def tolist(self):
        key, name, unit, rate, strength = self.of
        frm = {"planet": key}
        return [cause(name, rate, 0, "a year", "required", frm), cause(unit, strength, 0, "", "helped", frm),
                cause("crops lost", GREAT[key][1], 0, "share", "helped", frm),
                cause("people harmed", GREAT[key][2], 0, "share", "helped", frm)]


class Hazards(Module):
    """Draws single events, one year at a time, when the setting "hazards.draw" is on (it is off unless switched on).
    With people on the map (peoples.py), only events where somebody lives are told. Nothing of theirs is changed: they
    may read "harm" and "cooling"."""
    name = "hazards"
    step_years = 1
    needs = ("environment",)
    reads = ("grid",)
    uses = ("people",)
    writes = ("harm", "cooling")
    settings = {"draw": False}

    def __init__(self, scene, size=90, age=4.5, seed=0):
        self.scene, self.size, self.age, self.spot_seed = scene, size, age, seed
        self.maps = None

    def start(self, state, rng):
        grid = state["grid"]
        state["harm"] = np.zeros((2, grid["h"], grid["w"]))
        state["cooling"] = {}
        if not state.setting("draw"):
            return
        if self.maps is None:
            self.maps = hazards(self.scene, self.size, self.age, self.spot_seed)
        if (self.maps["grid"]["h"], self.maps["grid"]["w"]) != (grid["h"], grid["w"]):
            raise ValueError("hazards and environment need the same grid size")
        self.table = {}
        for key, (share, _, _) in GREAT.items():
            e = self.maps["hazards"][key]
            rate = e["rate"].ravel()
            if key == "quake":          # magnitude 7.5 or more among those of 6 or more (ten times rarer per step up)
                share = np.maximum(10 ** (e["strength"].ravel() - 7.5) - 1, 0) / np.maximum(
                    10 ** (e["strength"].ravel() - 6) - 1, 1)
            rate = rate * share
            at = np.flatnonzero(rate > 0)
            if len(at):
                self.table[key] = at, np.cumsum(rate[at])
        self.yearly = np.array([c[-1] for _, c in self.table.values()])

    def step(self, state, years, rng):
        if not state.setting("draw"):
            return
        harm = np.zeros_like(state["harm"])
        flat = harm.reshape(2, -1)
        people = state.get("people")
        lived = None if people is None else np.asarray(people).sum(0).ravel() > 0
        cold = {k: v for k, v in state["cooling"].items() if v["until"] >= state.year}

        # Poisson draw: how many of each kind this year anywhere, then where, each cell by its share of the chance
        for (key, (at, upto)), count in zip(self.table.items(), rng.poisson(self.yearly * years)):
            if not count:
                continue
            e, (_, crops, hurt) = self.maps["hazards"][key], GREAT[key]
            for cell in at[np.minimum(np.searchsorted(upto, rng.random(count) * upto[-1]), len(at) - 1)]:
                cell = int(cell)
                if lived is not None and not lived[cell] and key != "volcano":
                    continue
                flat[0, cell] = 1 - (1 - flat[0, cell]) * (1 - crops)
                flat[1, cell] = 1 - (1 - flat[1, cell]) * (1 - hurt)
                because = _Why(key, e["name"].lower() + " here", e["unit"], float(e["rate"].flat[cell]),
                               float(e["strength"].flat[cell]))
                eid = state.event(WHAT[key], "hazard drawn from its yearly chance", because, places=[str(cell)])
                if key == "volcano":
                    self._shade(state, cold, flat, eid, rng)
        for s in cold.values():                        # a cool year takes a share of every harvest
            flat[0] = 1 - (1 - flat[0]) * (1 - CROPS_PER_DEGREE * s["degrees"])
        state["harm"] = harm
        state["cooling"] = cold

    def _shade(self, state, cold, flat, eid, rng):
        cool = self.maps["cooling"]
        if not cool["can"]:
            return
        # a great eruption is size 5 or more; 6 and 7 are each STEP_RARER times rarer
        x = rng.random()
        size = 7 if x < STEP_RARER ** -2 else 6 if x < STEP_RARER ** -1 else 5
        if size not in cool["sizes"]:
            return
        degrees = cool["sizes"][size]["degrees"]
        because = [cause("eruption size", size, 6, "VEI", "required", {"event": eid}),
                   cause("cooling", degrees, 0, "°C", "helped", {"planet": "atmosphere"}),
                   cause("crops lost", CROPS_PER_DEGREE * degrees, 0, "share", "helped", {"planet": "temperature"})]
        cooled = state.event("cooler years", "haze from a great eruption shades the ground", because)
        cold[cooled] = {"degrees": degrees, "until": state.year + cool["years"] - 1}
