"""What the peoples of a worldbuilding history take from the ground, and what burning and clearing do to the climate.

    mods = [Environment(scene), Transport(), Population(), *tech.modules(world), Settlements()]     # off unless switched on
    now["substances"][key]   what each thing is like      now["stocks"]  (things, h, w) share still there
    now["soil"]              share of the soil's fertility left
    now["use"][key]          tonnes taken                 now["carbon"]  what was burned and cleared
    now["climate"], now["warming_map"], now["sea_level_flooded"], now["farm_factor"], now["rain_change"], now["ice_gone"]

Two engine modules: Resources and Emissions (its own switch, "emissions.on"). The planet is only read: a warmer climate
exists in these states alone. The user's own materials, and the fossil fuels, come in through `extras`.
"""
import math

import numpy as np

from custom import REALS
from engine import Module
from minerals import OTHER
from peoples import SPARE, scale

# how each thing is used up: "finite" never comes back, "forest" grows back, "flow" is never used up
# Tonnes per km2 of good ground. World reserves (USGS Mineral Commodity Summaries 2023; Energy Institute 2023) over
# 150 million km2 of land, rounded to a power of ten: an order of magnitude, not a survey. Rock is not short anywhere.
RESERVE = {"iron": 1e3, "bauxite": 2e2, "copper": 1e1, "lead": 1e1, "nickel": 1., "titanium": 1e1, "tin": .1, "tungsten": .1,
           "gold": 1e-3, "silver": 1e-2, "platinum": 1e-3, "uranium": .1, "thorium": .1, "coal": 1e4, "oil": 2e3,
           "gas": 1e3, "shale": 2e3, "tar": 1e3, "peat": 5e3}
ROCK = 1e6
OTHERS = 1e2            # assumption: anything not listed, the user's own included
# The metals themselves, not their ores: hardness (Mohs), the heat that frees them from the ore and the heat that melts
# them, °C (CRC Handbook). A metal freed below its melting point comes out as a lump that has to be hammered into shape
# (iron near 1200); tin and lead ores need more heat than the metal takes to melt. Aluminium ore needs electricity.
METALS = {"copper": (3, 1085, 1085), "tin": (1.5, 1000, 232), "lead": (1.5, 800, 327), "iron": (4, 1200, 1538),
          "gold": (2.5, 1064, 1064), "silver": (2.5, 962, 962), "nickel": (4, 1300, 1455), "titanium": (6, 1700, 1668),
          "tungsten": (7.5, 1900, 3422), "platinum": (3.5, 1768, 1768), "meteoriron": (4, 800, 1500),
          "cobalt": (5, 1300, 1495), "bauxite": (2.8, 1800, 660)}
READY = ("copper", "gold", "meteoriron")    # found as metal: can be hammered cold
# kg of CO2 a GJ (IPCC 2006 Guidelines, vol. 2, default factors). Sulfur and metals burn without making CO2.
CO2 = {"coal": 94.6, "oil": 73.3, "gas": 56.1, "shale": 107., "tar": 80.7, "peat": 106., "wood": 112., "sulfur": 0.}
ROCKY = ("limestone", "clay", "gypsum", "basalt", "regolith", "sulfates", "refractory", "ice", "shadowice", "flint",
         "obsidian", "basaltglass", "impactglass", "acidsilica")
CASTS = ("silica", "basalt", "basaltglass", "acidsilica", "impactglass", "obsidian")

# -- living things and energy that Environment's "resources" give, by key
LIVING = {
    "forest": dict(name="Wood", tags=("frame", "fibre"), hardness=2.5, density=.6, burns=16., co2=CO2["wood"], kind="forest"),
    "peat": dict(name="Peat", burns=15., co2=CO2["peat"], kind="finite"),
    "pasture": dict(name="Grass and hides of grazers", tags=("fibre", "hide"), kind="flow"),
    "lifefibre": dict(name="Fibre from local life", tags=("fibre",), kind="flow", sure="imagined"),
    "lifeframe": dict(name="Stiff stuff from local life", tags=("frame",), hardness=2.5, kind="flow", sure="imagined"),
    "lifefuel": dict(name="Fuel from local life", burns=15., co2=0., kind="flow", sure="imagined"),
    "lifehide": dict(name="Hide and shell of local life", tags=("hide",), kind="flow", sure="imagined"),
    "sunlight": dict(name="Undimmed sunlight", tags=("sun",), kind="flow"),
    "groundheat": dict(name="Hot ground", tags=("groundheat",), kind="flow"),
    "localliquid": dict(name="The liquid here", tags=("liquid",), kind="flow"),
}
WOOD_T = 2e4            # t of dry wood a km2 of full forest: about 100 t of carbon a hectare (IPCC 2006, vol. 4)
# A second growth has 90% of an old forest's mass back after 66 years (Poorter et al. 2016)
REGROWTH = math.log(10) / 66
FIELD_KM2 = .01         # cleared ground a farming person: 1 ha (Kaplan et al. 2011 give several early, under 1 later)
FARM_DENSITY = 30.      # farmers a km2 on good land, as peoples.FARM
WEAR, MEND = .0005, .002    # a year: soil lost under full crowding, and won back (assumptions)
# What a person uses in a year. Energy: Smil 2017, Energy and Civilization: fire-using societies 10 to 30 GJ, industrial
# ones 100 and more. Iron and copper before industry about 1.5 kg a head, today about 100 times that.
HEARTH_GJ, ENGINE_GJ, METAL_T, ENGINE_METAL = 15., 100., .0015, 100.
STONE_T = .5            # stone, clay and the like (assumption)
MINED = 100.            # t a worker can win in a year by hand, ten times that with engines (assumption)
WITHIN = .05            # assumption, see _mined; a tenth of it is enough to work a thing at all (tech.PRESENT)
LOW = .1                # share left at which a place counts as used up
FUNCTIONS = ("cut", "hold", "build", "heat", "move", "store", "power", "seal", "record")     # tech.py's rows of "tools"


def substance(key, name, amount, access, own=None, user=False):
    """What one thing is like, from the sourced tables, the user's entry `own` over them."""
    base = dict(LIVING.get(key, {}))
    like = str((own or {}).get("like", key))
    for prop, v in REALS.get(like, {}).items():
        base[prop] = v["value"]
    given = {p: v for p, v in ((own or {}).get("properties") or {}).items() if v is not None}
    base.update(given)
    tags = set(base.get("tags", ()))
    other = OTHER.get(like)
    if other:
        tags |= {{"building": "rock", "container": "vessel", "fuel": "fuel", "energy": "energy",
                  "tools": "tool"}.get(u, u) for u in other[5]}
        base.setdefault("sure", other[6])
        if "fuel" in other[5] and like in ("organics", "tar"):
            base.setdefault("burns", 30.)               # assumption: hydrocarbons burn about like tar
        if like in ("perchlorate", "ammoniasalt"):
            tags.add("oxidiser")
        if like in ("ice", "shadowice"):
            tags.add("ice")
    metal = METALS.get(like)
    if metal is None and user and base.get("density", 0) >= 4.5 and base.get("melting_point") is not None:
        metal = (base.get("hardness", 3), base["melting_point"], base["melting_point"])        # assumption: heavy and meltable acts as a metal
    hard, melt, burns = base.get("hardness"), base.get("melting_point"), base.get("burns", 0.)
    soluble = base.get("solubility", 0) >= 1
    if like in ROCKY or user and hard and hard >= 1.5 and not burns and not soluble and not metal:
        tags.add("rock")
    if like in CASTS or user and melt is not None and hard and hard >= 5 and not metal:
        tags.add("casts")
    if like in ("clay", "regolith"):
        tags.add("bake")
    if like in ("tar", "clay"):
        tags.add("sealant")
    co2 = base.get("co2", CO2.get(like, CO2["coal"]))          # assumption: an unknown fuel is taken to be carbon
    return {"name": (own or {}).get("name") or base.get("name") or name, "hardness": hard, "melting_point": melt,
            "density": base.get("density"), "burns": burns, "co2": co2 if burns else 0., "soluble": soluble,
            "metal": None if metal is None else [float(v) for v in metal], "tags": sorted(tags),
            "kind": base.get("kind", "finite"), "reserve": RESERVE.get(like, ROCK if like in ROCKY or like == "silica" else OTHERS),
            "drill": like in ("oil", "gas", "shale"), "sure": base.get("sure", "possible" if other or user else "known"),
            "user": user, "key": key}


def extras(scene, faults=(), custom=None, past=None, size=90, seed=0):
    """What `Environment` does not read: the user's materials and resources (`custom`, see custom.py) and the fossil
    fuels (`past`: fossils.past_climates). For Resources(extra=...). scene: as Environment takes it."""
    from minerals import material_map
    from nature import resource_map
    out = {}
    if custom:
        made = material_map(*scene, seed=seed, size=size, custom=custom)
        for m in made["materials"]:
            if m.get("custom") or m.get("changed"):
                out[m["key"]] = {"name": m["name"], "within": m["layers"][2]}
    if custom or past is not None:
        made = resource_map(*scene, size=size, past=past, seed=seed, custom=custom)
        for m in made["materials"]:
            if m.get("custom") or m.get("changed") or past is not None and "past" in m or m["key"] in ("oil", "gas", "shale", "tar"):
                out[m["key"]] = {"name": m["name"], "amount": m["layers"][0],
                                 "access": m["layers"][1] / np.maximum(m["layers"][0], 1e-9)}
    return out


def _mined(within):
    """0 to 1 from "within reach" of minerals.material_map, which is the chance of a deposit in the cell times how easily
    it is got at, and so small: from WITHIN up, a cell counts as well supplied."""
    return np.clip(np.asarray(within, float) / WITHIN, 0, 1)


def neighbours(links, cells):
    """(cells next to each cell and itself, end to end; where each cell's start)."""
    a = np.concatenate([np.arange(cells), *(links[m][k] for m in ("land", "water") for k in ("src", "dst"))]).astype(int)
    b = np.concatenate([np.arange(cells), *(links[m][k] for m in ("land", "water") for k in ("dst", "src"))]).astype(int)
    pairs = np.sort(a * cells + b)         # sort and drop repeats: np.unique's hashing is slower
    a, b = np.divmod(pairs[np.r_[True, pairs[1:] != pairs[:-1]]], cells)
    return b, np.searchsorted(a, np.arange(cells))


def gather(a, table, how=np.add):
    """a (..., cells) summed (or `how`) over each cell's neighbourhood."""
    cells, starts = table
    return how.reduceat(np.take(a, cells, axis=-1), starts, axis=-1)      # take: contiguous, far quicker than a[..., cells]


def heads(state):
    """(human-sized heads, those who farm, free workers) in every cell, flat. None before there are peoples."""
    people, farming = state["people"], state["farming"]
    cells = people.shape[1] * people.shape[2]
    kinds = {v["kind"]: v["body"] for v in state["groups"].values() if v["body"]}
    H, farmers, free = np.zeros(cells), np.zeros(cells), np.zeros(cells)
    for i in range(len(people)):
        if i in kinds:
            n = np.asarray(people[i], float).ravel() / scale(kinds[i])
            mode = np.asarray(farming[i]).ravel()
            H += n
            farmers += np.where(mode == 2, n, 0)
            free += n * np.asarray(SPARE)[mode]
    return H, farmers, free


DUG = .05               # assumption: how readily a fuel that must be dug is used while wood can still be had


def _ease(s):
    return 1. if s["kind"] != "finite" else .5 if s["key"] == "peat" else DUG


def _because(factor, value, needed, unit, frm, role="helped"):
    return {"factor": factor, "value": round(float(value), 4), "needed": round(float(needed), 4), "unit": unit,
            "role": role, "from": frm}


class Resources(Module):
    name = "resources"
    needs = ("environment", "population")
    step_years = 100
    reads = ("grid", "planet", "land", "materials", "resources", "links", "people", "farming", "groups")
    uses = ("tools",)
    writes = ("substances", "stocks", "soil", "use", "carbon")
    shares = ("substances",)

    def __init__(self, extra=None, custom=()):
        """extra: from `extras`. custom: the user's list (custom.py), for the properties of their own materials."""
        self.extra = extra or {}
        self.custom = {e["key"]: e for e in custom or ()}

    def start(self, state, rng):
        g = state["grid"]
        h, w = g["h"], g["w"]
        found = {}
        for key, m in state["materials"].items():
            found[key] = m["name"], _mined(m["access"]), 1.
        for key, grid in state["resources"].items():
            if key in LIVING or key in self.custom or key in RESERVE:
                found.setdefault(key, (key, grid, 1.))
        for key, m in self.extra.items():
            found[key] = m["name"], _mined(m["within"]) if "within" in m else m["amount"], m.get("access", 1.)
        liquid = dict(state["planet"] or {}).get("liquid", "water")
        subs, amount, access = {}, [], []
        for key, (name, grid, reach) in found.items():
            own = self.custom.get(key)
            s = substance(key, name, grid, reach, own, key.startswith("custom-"))
            if key == "localliquid" and liquid == "methane":
                s.update(burns=50., co2=CO2["gas"], tags=["fuel", "liquid"])
            a = np.broadcast_to(np.asarray(grid, float), (h, w))
            if a.max() <= .05:
                continue
            subs[key] = s
            amount.append(a.ravel())
            access.append(np.broadcast_to(np.clip(np.asarray(reach, float), 0, 1), (h, w)).ravel())
        self.keys = list(subs)
        self.amount = np.array(amount).reshape(len(subs), h * w)
        self.access = np.array(access).reshape(len(subs), h * w)
        self.area = (np.asarray(g["km_x"])[:, None] * np.broadcast_to(np.asarray(g["km_y"], float), (h,))[:, None]
                     * np.ones((h, w))).ravel()
        self.tonnes = self.amount * self.area * np.array(
            [WOOD_T if s["kind"] == "forest" else s["reserve"] for s in subs.values()]).reshape(-1, 1)
        self.table = neighbours(state["links"], h * w)
        state["substances"] = self.subs = subs
        state["stocks"] = np.ones((len(subs), h, w), np.float32)
        state["soil"] = np.ones((h, w))
        state["use"] = {k: {"total": 0., "year": 0., "low": None} for k in subs}
        state["carbon"] = {"fuel_gtc": 0., "land_gtc": 0., "by": {}}

    def step(self, state, years, rng):
        g = state["grid"]
        h, w = g["h"], g["w"]
        H, farmers, free = heads(state)
        subs = self.subs
        tools = state.get("tools")
        q = np.zeros((len(FUNCTIONS), h * w)) if tools is None else _quality(tools, state.year).reshape(len(FUNCTIONS), -1)
        level = dict(zip(FUNCTIONS, q))
        engines = level["power"] >= 1.8                         # not mere wheels
        left = np.array(state["stocks"], float).reshape(len(subs), h * w)
        # fields take the place of forest; fallow ground grows back
        cleared = np.clip(farmers * FIELD_KM2 / self.area, 0, .9)
        for n, key in enumerate(self.keys):
            if subs[key]["kind"] == "forest":
                left[n] += (1 - left[n]) * (1 - math.exp(-REGROWTH * years))
                left[n] = np.minimum(left[n], 1 - cleared)
        have = self.tonnes * left * self.access
        have[[subs[k]["kind"] == "flow" for k in self.keys]] = 0
        reach = np.zeros_like(have)                             # tonnes within a neighbourhood
        some = have.any(1)
        reach[some] = gather(have[some], self.table)
        burner = level["heat"] > 0
        engine_burns = np.asarray(state.get("tools") is not None and _burning(tools).ravel(), bool) \
            if tools is not None else np.zeros(h * w, bool)
        wanted = np.zeros_like(have)
        # fuel: each cell burns what gives it the most heat within reach; oil and gas need engines to be drilled
        fuels = [n for n, k in enumerate(self.keys) if subs[k]["burns"] >= 5]
        gj = H * (HEARTH_GJ * burner + ENGINE_GJ * engine_burns)
        if fuels and gj.any():
            # what lies or grows on the ground is taken before what must be dug, until engines do the digging
            worth = np.array([reach[n] * subs[self.keys[n]]["burns"] * (engines | (not subs[self.keys[n]]["drill"]))
                              * np.where(engines, 1, _ease(subs[self.keys[n]])) for n in fuels])
            pick = worth.argmax(0)
            for m, n in enumerate(fuels):
                mine = (pick == m) & (worth[m] > 0)
                wanted[n] += np.where(mine, gj / subs[self.keys[n]]["burns"], 0)
        # metal for tools, stone for walls
        for test, demand in ((lambda s: s["metal"] is not None, H * METAL_T * (level["cut"] > 1) *
                              np.where(engines, ENGINE_METAL, 1)),
                             (lambda s: "rock" in s["tags"], H * STONE_T * (level["build"] > 0))):
            which = [n for n, k in enumerate(self.keys) if test(subs[k])]
            if which and demand.any():
                pick = reach[which].argmax(0)
                for m, n in enumerate(which):
                    wanted[n] += np.where(pick == m, demand, 0)
        # no more than the free hands can win
        most = free * MINED * np.where(engines, 10, 1) + H * HEARTH_GJ / 16      # everyone gathers their own firewood
        asked = wanted.sum(0)
        wanted *= np.minimum(1, most / np.maximum(asked, 1e-30))
        share = np.where(reach > 0, wanted * years / np.maximum(reach, 1e-30), 0)     # of all that is in reach
        asked = share.any(1)
        taken = np.zeros_like(have)
        taken[asked] = np.minimum(1, gather(share[asked], self.table)) * have[asked]
        left = left - np.where(self.tonnes > 0, taken / np.maximum(self.tonnes, 1e-30), 0)
        left = np.clip(left, 0, 1)
        # carbon: fuel out of the ground for good; forest and fields as they stand now
        carbon = state["carbon"]
        fuel, by = carbon["fuel_gtc"], dict(carbon["by"])
        land = 0.
        for n, key in enumerate(self.keys):
            s, t = subs[key], float(taken[n].sum())
            if s["kind"] == "forest":
                land += float((self.tonnes[n] * (1 - left[n])).sum()) / 2 / 1e9        # half of dry wood is carbon
            elif t and s["co2"]:
                gtc = t * s["burns"] * s["co2"] * 12 / 44 / 1e12
                fuel += gtc
                by[key] = by.get(key, 0.) + gtc
        state["carbon"] = {"fuel_gtc": fuel, "land_gtc": land, "by": by}
        crowd = np.clip(farmers / (FARM_DENSITY * self.area), 0, 1).reshape(h, w)
        soil = np.asarray(state["soil"], float)
        state["soil"] = np.clip(soil + years * (MEND * (1 - soil) - WEAR * crowd * soil), 0, 1)
        state["stocks"] = left.reshape(len(subs), h, w).astype(np.float32)
        use = {}
        for n, key in enumerate(self.keys):
            old, t = state["use"][key], float(taken[n].sum())
            low = old["low"]
            out = np.flatnonzero((left[n] < LOW) & (taken[n] > 0))
            if low is None and len(out):
                c = int(out[taken[n][out].argmax()])
                low = state.year
                state.event(f"{subs[key]['name']} ran short", "more was taken than comes back",
                            [_because("share still there", left[n][c], LOW, "0 to 1", {"planet": key}, "held back"),
                             _because("people within this cell", H[c], 0, "people", {"planet": "food"}),
                             _because("tonnes taken in these years, everywhere", t, 0, "tonnes", {"planet": key})],
                            places=[str(c)])
            use[key] = {"total": old["total"] + t, "year": t / years, "low": low}
        state["use"] = use


def _quality(tools, year):
    from tech import quality
    return quality(tools)


def _burning(tools):
    from tech import burning
    return burning(tools)


def why_stock(now, key, cell):
    """What a thing is and how much of it is left in a cell, with values."""
    subs = now["substances"]
    if key not in subs:
        return ["None of it forms on this world."]
    n, s = list(subs).index(key), subs[key]
    left = float(np.asarray(now["stocks"][n]).flat[cell])
    out = [f"{s['name']} ({s['sure']}): {left:.0%} of what was here is left."]
    out.append({"finite": "It does not grow back.", "forest": f"Cut wood grows back: most of it in about {math.log(10) / REGROWTH:.0f} years.",
                "flow": "It comes back as fast as it is used."}[s["kind"]])
    use = now["use"][key]
    out.append(f"Everywhere together {use['total']:,.0f} tonnes have been taken, {use['year']:,.0f} a year lately.")
    if use["low"] is not None:
        out.append(f"It first ran short somewhere in year {use['low']}.")
    return out


# -- what burning and clearing do ------------------------------------------------------------------------------------
TCR = 1.8               # °C for twice the CO2, as it happens (IPCC AR6 WG1, transient climate response)
AIRBORNE = .44          # share of added carbon that stays in the air (Global Carbon Budget 2023); a sea of water takes the rest
CO2_EARTH = 280e-6      # of the air's molecules before industry
SEA_WARM, SEA_ICE = .4, 1.9     # m of sea level for each °C, from water swelling and from land ice (Levermann et al. 2013)
SEA_YEARS = 1000.       # how long the sea takes to follow (assumption)
RAIN = .02              # more rain everywhere for each °C (AR6: 1 to 3%); dry belts lose, wet ones gain more
CROP = .05              # of harvest for each °C where it is warm (Zhao et al. 2017: 3 to 7%), gained where it is cold (assumption)
LOW_COAST = .01         # share of a coast's people and fields below 1 m of rise (McGranahan et al. 2007: 10% below 10 m)


def carbon_in_air(planet):
    """GtC of carbon dioxide this world's air holds to begin with, from its own pressure, size and gravity."""
    p = planet or {}
    radius = (p.get("inputs") or {}).get("radius", 1.) * 6.371e6
    air = p.get("pressure", 1.) * 101325 * 4 * math.pi * radius ** 2 / (9.81 * p.get("gravity", 1.))     # kg
    thick = p.get("atmosphere") in ("thick co2", "thin")
    return air * (.95 if thick else CO2_EARTH) * 12 / (44 if thick else 29) / 1e12


def warming(planet, gtc):
    """°C from `gtc` of added carbon. On Earth this gives about AR6's 1.65 °C for 1000 GtC."""
    p = planet or {}
    if p.get("pressure", 1.) < .001:
        return 0.
    stays = AIRBORNE if p.get("liquid", "water") == "water" and p.get("liquid_present", True) else 1.
    return TCR * math.log2(max(1 + stays * gtc / carbon_in_air(p), .5))


class Emissions(Module):
    name = "emissions"
    needs = ("environment", "resources")
    step_years = 100
    reads = ("grid", "planet", "land", "elevation", "temperature", "coldest", "sea_ice", "carbon")
    writes = ("climate", "warming_map", "rain_change", "sea_level_flooded", "farm_factor", "ice_gone")

    def start(self, state, rng):
        g = state["grid"]
        shape = g["h"], g["w"]
        state["climate"] = {"now": {"gtc": 0., "warming": 0., "sea_level": 0., "noted": 0.}}
        state["warming_map"], state["rain_change"] = np.zeros(shape), np.zeros(shape)
        state["sea_level_flooded"], state["farm_factor"] = np.zeros(shape), np.ones(shape)
        state["ice_gone"] = np.zeros(shape, bool)

    def step(self, state, years, rng):
        g, p = state["grid"], dict(state["planet"] or {})
        h, w = g["h"], g["w"]
        old, c = state["climate"]["now"], state["carbon"]
        gtc = c["fuel_gtc"] + c["land_gtc"]
        dT = warming(p, gtc)
        lat = np.radians(np.asarray(g["lat"]))[:, None] * np.ones((h, w))
        # the poles warm about 2.5 times as much as the equator, the mean over the globe staying dT (AR6: 2 to 4)
        local = dT * (1 + 1.5 * np.sin(lat) ** 2) / 1.5
        land = np.asarray(state["land"], bool)
        cold = np.asarray(state["coldest"], float)
        water = p.get("liquid", "water") == "water" and p.get("liquid_present", True)
        ice = water and bool((land & (np.asarray(state["temperature"]) < -5)).any())
        target = max(dT, 0) * (SEA_WARM + SEA_ICE * ice) if water else 0.
        sea = old["sea_level"] + (target - old["sea_level"]) * (1 - math.exp(-years / SEA_YEARS))
        beside = np.pad(~land, 1, mode="wrap")
        coast = land & (beside[:-2, 1:-1] | beside[2:, 1:-1] | beside[1:-1, :-2] | beside[1:-1, 2:])
        low = np.where(np.asarray(state["elevation"], float) < 100, 3, 1)
        flooded = np.clip(coast * sea * LOW_COAST * low, 0, 1)
        dry_belt = np.abs(np.abs(np.degrees(lat)) - 25) < 10
        rain = local * np.where(dry_belt, -.03, RAIN)
        T = np.asarray(state["temperature"], float)
        heat = np.clip((10 - T) / 5, -1, 1)                     # 1 cold: gains; -1 warm: loses
        farm = np.clip(1 + CROP * heat * local + rain, .1, 2) * (1 - flooded)
        noted = old["noted"]
        if dT - noted >= .5:
            noted = math.floor(dT * 2) / 2
            state.event(f"The world is {noted:g} °C warmer", "gas added to the air traps more heat",
                        [_because("carbon burned as fuel", c["fuel_gtc"], 0, "GtC", {"planet": "fuel"}),
                         _because("carbon from cleared forest", c["land_gtc"], 0, "GtC", {"planet": "forest"}),
                         _because("carbon this air held before", carbon_in_air(p), 0, "GtC", {"planet": "air"}),
                         _because("sea level above where it was", sea, 0, "m", {"planet": "sea"})])
        state["climate"] = {"now": {"gtc": gtc, "warming": dT, "sea_level": sea, "noted": noted}}
        state["warming_map"], state["rain_change"] = local, rain
        state["sea_level_flooded"], state["farm_factor"] = flooded, farm
        freeze = -1.8                                           # sea water sets (°C)
        state["ice_gone"] = water & (np.asarray(state["sea_ice"]) > 0) & (cold + local > freeze)
