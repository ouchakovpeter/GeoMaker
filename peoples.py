"""Peoples and settlements: three modules for engine.py. Every number is a model result, nothing is certain.

    offers = offer(history, state)          # living kinds as peoples-to-be, with reasons for and against
    world.set_setting("population.peoples", [start(offers[0]["kind"]), start(HUMAN, lat=30, lon=31)])
    eng = Engine(world, [Environment(scene, animals), Transport(), Population(), Settlements()])
    now = eng.at(3000)
    now["people"]       (kinds, h, w) head counts     now["farming"]  0 gathers, 1 herds, 2 farms
    now["worked"]       (kinds, h, w) share of their full harvest the fields give so far
    now["crop"]         (kinds, h, w) how far the plants sown there have gone from wild to crops, 0 to 1
    now["reach"]        (kinds, h, w) km of sea their boats cross from a cell; "boats": years of work at sea behind it,
                        "yards": years settled boat builders have had there (weighted by what shores show)
    now["band"]         group number per cell          now["groups"]["people_1"]
    now["settlements"]  now["names"]                   names: the user's own, the simulation never writes it
    why_here(s), why_shrank(s), why_not(eng, year, kind_number, cell), suggest(now, kind), summary(now)

The user changes numbers with eng.edit(year, "people", str(cell), count), names with eng.edit(year, "names", id, text),
and adds or removes settlements with eng.edit(year, "settlements", id, {"cell": c, "kind": i} or None).
"""
import hashlib
import heapq
import math

import numpy as np

from PIL import Image

from engine import Causes, Module
from minerals import ramp
from planet import pace

HUMAN = {"name": "Humans (Earth's own)", "size": 1.7, "movement": "walk", "diet": "omnivore", "warm": True,
         "native": False, "temp": [-12., 30.], "shelter": None, "cells": None}

# -- sourced numbers and assumptions -------------------------------------------------------------------------------
BODY_KG = 60.           # a 1.7 m body; other sizes scale by length cubed (assumption)
# Growth with room to spare, a year, for a 60 kg warm body: founding human groups doubled in about 25 years
# (Birdsell 1957). Across species it goes as mass^-0.25 and with the pace of body chemistry (Savage et al. 2004).
GROWTH = .03
# People per km2. Gatherers mostly live at .01 to 1 (Binford 2001). Of 339 recorded groups the typical (median) one
# held .12 and the mean is .3, pulled up by a few, mostly fishing, ones (Marlowe 2005, from Binford's numbers); fish
# are counted apart here, so FORAGE is set for the median cell of Sample Earth to hold .12 by gathering. Early farmers at 10 to 100 on good land
# (Butzer 1976, the Nile), herders at about 1 to 5. Which value inside each range is an assumption.
FORAGE, FISHING, SEA, HERD, FARM = .18, .5, .1, 3., 30.
# Early fields fed far fewer than the same ground did later: people used about ten times as much land each in the
# mid Holocene as before industry (Ruddiman & Ellis 2009), about seven times as much when farming began as 8,000
# years on (Lemmen 2009; both as given by Kaplan et al. 2011). People work land harder when crowding pushes them
# (Boserup 1965). So fields start at a tenth and, while their farmers are crowded, gain at that seven-in-8,000 rate.
# Other bodies gain at their own pace of growth, not at Earth's years.
FIRST_FIELDS = .1
WORKED = math.log(7) / 8000     # a year, for a 60 kg warm body
CROWDED = .5                    # share of what the land feeds now at which farmers push it harder (assumption)
# A wild plant is not a crop: sown and reaped, cereals took 2,000 to 3,000 years to keep their seed and grow it large
# (Tanno & Willcox 2006, Science; Purugganan & Fuller 2009, Nature; Fuller et al. 2014, PNAS). The low end is used.
# Until then tending feeds only part of what it will. Where plants live more slowly, in the cold, it takes longer.
DOMESTICATE = 2000
# A bed of shellfish or weed is built up, not bred: walled clam gardens give up to four times the wild shellfish
# (Groesbeck et al. 2014, PLoS ONE). So it takes a tenth of the time a crop does (the tenth: assumption)
BEDS = .1
# Beds cover only the shallows of a cell, so a full one feeds this share of what SEA gives farmed ground; and a built bed
# gives much of its yield at once, without the long hard working that fields need (both assumptions)
BED_AREA, BED_FIRST = .3, .5
# In the end rice ground feeds about twice what other fields do, beyond what `food` already gives rice: paddy gives
# about twice wheat's food a hectare (Devereaux 2020), Braudel 1979 puts it higher. Taking the low figure is our choice.
RICE_MORE = 2.
COLD_BLOOD = 10.        # a cold body eats about a tenth of a warm one's food (Nagy 2005)
MEAT_ONLY = 10.         # living on meat alone takes about ten times the ground (trophic tenth)
KM_DAY, KM_DAY_BOAT, KM_DAY_AIR = 30., 60., 100.            # assumption: a travelling group
SPREAD = 1.             # km a year: how fast farming and farmers spread (Ammerman & Cavalli-Sforza 1971)
INVENT = 1 / 200_000    # a year, per crowded cell fit for farming with no farming neighbour (assumption)
BAND = 2.               # fewer human-sized heads than this in a cell cannot last (assumption)
CAMP = 500.             # human-sized heads: the most that stay in one place with no harvest to store (Natufian and
                        # Jomon villages held a few hundred, Bar-Yosef 1998); up to twice that on a rich fishing shore
FOUND = 500.            # human-sized heads in a cell before some settle in one place (assumption)
# Settlement sizes. Real ones follow a steep curve, a few large and many small (the rank-size rule: Auerbach 1913,
# Zipf 1949, Gabaix 1999). No curve is used here: the unevenness comes from who can be fed from how far.
SPARE = (.005, .02, .06)    # share of gatherers', herders', farmers' food that can feed others (Bairoch 1988: towns ~5%)
# Carrying a load costs about 1 by sea, 5 by river and 28 by cart (Diocletian's price edict, Duncan-Jones 1974).
# Coasting with its calls is taken as 5 and a crossing as 10 (assumption).
HAUL_RIVER, HAUL_COAST, HAUL_SEA = 5., 5., 10.
REACH = 700.            # km overland at which about a third of a load still arrives (assumption)
FARTHEST = 900.         # km overland beyond which nothing is sent
MARKET = 3.              # how much more than its share a larger market draws
DISEASE = 10_000_000.    # human-sized heads at which crowding sickness takes half (towns killed more than were born
                        # in them, Wrigley 1967; the number is our assumption)
TROPICAL = .5           # share of what warm, wet-all-year land could feed that sickness takes (assumption;
                        # pathogens lower densities: Tallavaara et al. 2018)
ICE_KM = 200.           # winter sea ice that can be walked in a few days (assumption)
# Where food is thin, gatherers do not stay put: they move farther and more often the less a land grows (Kelly 1983 and
# 2013, The Lifeways of Hunter-Gatherers; Binford 2001), and a people that lasts is a network of a few hundred who meet
# over very wide land (Wobst 1974). How far a band can get from the middle of its year's range is our assumption: 15
# days of travel (450 km on easy ground at 30 km a day), less for walkers under heavy gravity, along the ways it can go.
ROAM = 15.
# The sea's catch comes mostly from shallows and shelves (Pauly & Christensen 1995, Nature). Life of another chemistry
# that lives on light is taken the same way: a tenth as much in open water, as the Earth-kind swimmers get, and beds
# only where a shore is in reach. A cell is "by a shore" when land is in it or next to it.
OPEN_SEA = .1
SMALL = .3              # m: a shorter body has little room for a large brain (assumption)
APART_KM = 1500.        # suggested starts of several peoples keep this far apart where they can (assumption)
# Where people are first known to have lived: Omo Kibish, Ethiopia, about 230,000 years old (Vidal et al. 2022, Nature);
# genetic diversity also falls with distance from Africa (Ramachandran et al. 2005, PNAS).
EAST_AFRICA = [5.4, 35.9]
NEAR = 1000.            # km from where a kind arose that still counts as the same country (assumption)
# Boats. A raft of what floats crosses about RAFT_KM: people reached Australia over some 90 km of sea about 50,000
# years ago. Each further thing a boat can do multiplies that: (how much more it gets, years after which it is about two
# thirds learned). Sizes are assumptions. Anyone working a coast learns a hull by practice, so rafts and simple canoes
# reach a few hundred km. Keeping upright, sails and finding the way out of sight of land take builders fed by others,
# so only years lived there by settled farmers count for them ("yards"); with them boats reach about 2,000 km after
# 3,000 to 5,000 years (Fiji, 900 km, about 3,000 years ago; east Polynesia, over 2,000 km, about 1,000 years ago).
RAFT_KM = 100.
BOATS = {"hull": (1.5, 3000), "upright": (1.5, 1200), "sail": (2., 1600), "find": (2., 2000)}
BUILDERS = ("upright", "sail", "find")     # what practice alone does not teach
UNSEEN = .5             # how fast they are learned where no other shore is in sight to try them on (assumption)
# how good a boat each material makes for floating, a hull, keeping upright and a sail (assumption)
STUFF = {"wood": (1., 1., 1., 0.), "reeds": (.7, .4, .4, 0.), "hide": (.6, .8, 0., .8), "fibre": (0., 0., 0., 1.)}
DRIFT = .25             # a float of driftwood or blown-up skins where nothing better grows (assumption)
CARRY_KM = 500.         # the widest water goods and neighbourhood reach across (assumption)
FLY_KM = 300.           # over open sea, for a flyer of an Earth-like world (assumption; many birds cross more)
FLOATS = {"water": 1025., "methane": 450., "ammonia": 680., "sulfuric acid": 1830.}     # kg/m3
ASSUMPTIONS = (
    "Cells are hundreds of kilometres wide, so a settlement is the chief settled place of its cell.",
    "Bad years are drawn by chance: drought is likelier in dry land without a large river, hard winters where it is "
    "very cold, disease where people are crowded. How often and how hard are our assumptions.",
    "A settlement is its own villagers plus those fed by food spared around it and carried in; how much is spared, "
    "how far it travels and what sickness takes are our assumptions.",
)
DOING = ("gather", "herd", "farm")
DOING_WATER = ("gather", "herd fish", "tend beds")
# A rich yearly catch that is dried or smoked and kept, on the food_why "fish" grid (at most .35): assumption
RICH_CATCH = .3
SHOCKS = (None, "drought", "a hard winter", "disease from crowding", "a natural hazard", "war or unrest")
PLACE = {"land": "settlement", "water": "settlement under the surface", "air": "drifting gathering"}
_GRIP = ("arm", "hand", "tentacle", "finger", "claw", "trunk", "grip", "grasp")


# What people bring and how their bodies suit a place (migration.py), as shares of the food. All are assumptions.
MANURE = 1.1            # farmers with herd animals: dung on the fields, animals to plough with
CLOTHES = 1.1           # gathering and herding where it freezes, with sewn warm clothing
GEAR = 1.1              # gathering from a fishing water, with fishing gear
TWO_CROPS = .7          # what a drought still takes where a second crop that fits is held
UNSUITED = (("thin air", .2), ("cold", .1), ("heat", .1))      # lost by a body not yet used to it, at the worst
OVER = ("river", "pack", "passes", "tide", "dry_sea", "crust", "twilight", "glide", "float", "under_ice")
FOOD_T = .2              # tonnes of food a human-sized head eats in a year, as trade.NEED


def cause(factor, value, needed=0, unit="", role="helped", frm=None):
    return {"factor": factor, "value": round(float(value), 4), "needed": round(float(needed), 4), "unit": unit,
            "role": role, "from": frm or {"planet": factor}}


def medium(kind):
    """Where its people live. In the rock under the land, or in the clouds, even a swimmer is not bound to a sea."""
    home = kind.get("shelter")
    return "land" if home == "underground" else "air" if home == "clouds" else "water" if kind["movement"] == "swim" else "land"


def doing(mode, where):
    return (DOING_WATER if where == "water" else DOING)[mode]


def mass(kind):
    return BODY_KG * (kind["size"] / 1.7) ** 3


def scale(kind):
    """How many of this kind the food of one human feeds (Kleiber: food goes as mass^.75)."""
    n = (mass(kind) / BODY_KG) ** -.75
    n *= COLD_BLOOD if not kind.get("warm", True) else 1
    return n / (MEAT_ONLY if kind["diet"] == "meat" else 1)


# -- which kinds could be a people ----------------------------------------------------------------------------------
def offer(history, state=None):
    """Every living kind of a moment of a Timeline: {"kind", "for", "against", "suits"}. The user picks; all can be."""
    import domestic
    if state is None:
        state = history.state(min(history.age, history.end))
    rows = {r["id"]: r for r in domestic.assess(history, state)["species"]}
    tree, classes = history.tree(), {c["name"]: c for c in history.classes}
    homes = (history.planet or {}).get("habitats") or []
    shelter = homes[0]["shelter"] if homes else None
    out = []
    for alive in state["species"]:
        i = alive["id"]
        k, c = tree[i], classes[alive["class"]]
        kind = {"name": alive["name"], "size": k["size"], "movement": alive["movement"], "diet": k["diet"],
                "warm": bool(c.get("warm")), "native": True, "temp": list(k["temp"]), "shelter": shelter,
                "cells": [int(n) for n in alive["range"]]}
        good, bad = [], []
        words = " ".join(str(c.get(p, "")) for p in ("body", "covering", "senses", "reproduction")).lower()
        grips = [w for w in _GRIP if w in words]
        (good if grips else bad).append(f"Its build has something that could hold things ({grips[0]})." if grips else
                                        "Nothing in its description could hold and shape things.")
        group = rows[i]["temper"]["group"]
        (good if group in ("follows a leader", "loose herds") else bad).append(f"Group life: it {group}."
            if group != "loose herds" else "Group life: it gathers in loose herds.")
        learns = kind["warm"] and kind["diet"] != "plant"
        (good if learns else bad).append(
            "Warm and not a pure grazer, the sort of animal that learns most on Earth (the model has no minds)." if learns
            else "Little suggests it learns much: cold bodies and pure grazers learn least on Earth (the model has no minds).")
        if SMALL <= k["size"] <= 5:
            good.append(f"At {k['size']:.2g} m it has room for a large brain and can handle tools.")
        else:
            bad.append(f"At {k['size']:.2g} m it is {'very small for a large brain' if k['size'] < SMALL else 'too big to feed in large groups'}.")
        (bad if kind["diet"] == "meat" else good).append(
            "It eats only meat, so the same land feeds about a tenth as many." if kind["diet"] == "meat"
            else "It eats what grows, so many can live on the same land.")
        born = history.species[i]
        at = int((90 - born["s"]["lat"]) // 2) * 180 + int((born["s"]["lon"] + 180) // 2) % 180
        now = np.flatnonzero(history.carried(born["born"], state["t"]) == at)      # where that crust lies now
        y, x = divmod(int(now[len(now) // 2]) if len(now) else at, 180)
        kind["arose"] = [89. - 2 * y, 2. * x - 179]
        out.append({"kind": kind, "for": good, "against": bad, "suits": len(bad) <= 1})
    return out


def start(kind, lat=None, lon=None, count=None, spread=False):
    """One entry of the setting "population.peoples". spread: already living all over its range."""
    return {"kind": kind, "lat": lat, "lon": lon, "count": count, "spread": bool(spread)}


# -- Transport ------------------------------------------------------------------------------------------------------
_PAIRS = {}


def _pairs(h, w, wrap, reach, km_x, km_y):
    """For every offset up to `reach` cells: (cells apart, from, to, km, the cells passed over)."""
    r, c = np.divmod(np.arange(h * w), w)
    out = []
    for dy in range(-reach, reach + 1):
        for dx in range(-reach, reach + 1):
            n = max(abs(dy), abs(dx))
            if not n:
                continue
            y, x = r + dy, c + dx
            a = np.flatnonzero((y >= 0) & (y < h) & (wrap | ((x >= 0) & (x < w))))
            b = y[a] * w + x[a] % w
            km = np.hypot(dx * (km_x[r[a]] + km_x[y[a]]) / 2, dy * km_y[r[a]])
            mids = [(r[a] + round(dy * s / n)) * w + (c[a] + round(dx * s / n)) % w for s in range(1, n)]
            for kept in (a, b, km, *mids):
                kept.flags.writeable = False
            out.append((n, a, b, km, mids))
    return out


class Transport(Module):
    """Who is in contact with whom: single steps between cells for walkers, swimmers and drifters, in days."""
    name = "transport"
    needs = ("environment",)
    reads = ("grid", "planet", "land", "elevation", "walkable", "pace", "sea_ice")
    writes = ("links",)
    # crossing_km: left out, boats grow with the years (see boats below); set, every people crosses just that far.
    # wind: how hard winds and currents run, times Earth's. ice_km: the widest winter ice walked (assumption)
    settings = {"crossing_km": None, "wind": 1., "ice_km": ICE_KM}

    def start(self, state, rng):
        g = state["grid"]
        h, w, land = g["h"], g["w"], np.asarray(state["land"], bool)
        walk, slow = np.asarray(state["walkable"], bool), np.asarray(state["pace"], float)
        km_x, km_y = np.asarray(g["km_x"]), np.broadcast_to(np.asarray(g["km_y"], float), (h,))
        own = state.setting("crossing_km")
        far = CARRY_KM if own is None else float(own)
        reach = 1 + min(int(math.ceil(far / max(float(km_y.min()), 1))), 3) if far > 0 else 1
        # ways of travel on: seas are measured shore to shore wherever the full-size map could, not between middles
        engine = getattr(state, "engine", None)
        on = bool(engine and engine.world.data["settings"].get("travel.on"))
        known = np.zeros(h * w, bool)
        if on:
            known[[c for x in g.get("hops", ()) if len(x) > 5 and x[5] < math.inf for c in x[:2]]] = True
        made = {m: [] for m in ("land", "water", "air")}
        seas = [(np.zeros(0, int), np.zeros(0, int), np.zeros(0), np.zeros(0), np.zeros(0, bool))]
        key = h, w, bool(g["wrap"]), reach, km_x.tobytes(), km_y.tobytes()
        if key not in _PAIRS:
            if len(_PAIRS) > 4:
                _PAIRS.clear()
            _PAIRS[key] = _pairs(h, w, g["wrap"], reach, km_x, km_y)
        for n, a, b, km, mids in _PAIRS[key]:
                if n == 1:
                    for m, can in (("water", ~land), ("air", np.ones_like(land))):
                        use = can.ravel()[a] & can.ravel()[b]
                        made[m].append((a[use], b[use], km[use] / (KM_DAY_AIR if m == "air" else KM_DAY), 0))
                    use = walk.ravel()[a] & walk.ravel()[b]
                    days = km[use] * (slow.ravel()[a[use]] + slow.ravel()[b[use]]) / 2 / KM_DAY
                    made["land"].append((a[use], b[use], days, 0))
                else:                       # over open water: everything in between cannot be walked
                    use = walk.ravel()[a] & walk.ravel()[b]
                    for mid in mids:
                        use &= ~walk.ravel()[mid]
                    use &= ~(known[a] & known[b])
                    gap = km * (1 - 1 / n)
                    seas.append((a[use], b[use], gap[use], km[use] / KM_DAY_BOAT, np.zeros(use.sum(), bool)))
                    use &= gap <= far
                    made["land"].append((a[use], b[use], km[use] / KM_DAY_BOAT, 1))
        # islands and straits too small for the map's cells, measured on the full-size map
        ice = float(state.setting("ice_km"))
        hops = _hops(g, on)
        over = [x for x in hops if x[2] <= far or x[4] and x[2] <= ice]
        if over:
            a, b, _, km, _ = (np.array(v) for v in zip(*over))
            made["land"].append((a.astype(int), b.astype(int), km / KM_DAY_BOAT, 1))
        if hops:
            a, b, gap, km, iced = (np.array(v) for v in zip(*hops))
            seas.append((a.astype(int), b.astype(int), gap.astype(float), km / KM_DAY_BOAT, iced.astype(bool) & (gap <= ice)))
        out = {m: {"src": np.concatenate([p[0] for p in parts]), "dst": np.concatenate([p[1] for p in parts]),
                   "days": np.concatenate([p[2] for p in parts]),
                   "sea": np.concatenate([np.full(len(p[0]), p[3]) for p in parts])}
               for m, parts in made.items()}
        # every crossing of water, however wide: which are open depends on the boats of the year
        src, dst, gap, days, iced = (np.concatenate(v) for v in zip(*seas))
        out["sea"] = {"src": src, "dst": dst, "km": gap, "days": days, "iced": iced,
                      "easy": _sailing(state, g, src, dst, gap), "own": None if own is None else float(own)}
        state["links"] = out


_HOPS = {}


def _hops(g, on):
    """g["hops"] as [from, to, sea km, whole way km, iced]: island_hops' true widths with the ways of travel on, else as
    measured before them, so that a save without them keeps its history."""
    hops = g.get("hops", ())
    kept = _HOPS.get((id(hops), bool(on)))          # a history asks for the same list every time the sea moves
    if kept is None or kept[0] is not hops or len(hops) != kept[1]:
        if len(_HOPS) > 64:
            _HOPS.clear()
        rows = (x[:2] + x[5:] if on and len(x) > 5 else x[:5] for x in hops)
        kept = _HOPS[id(hops), bool(on)] = hops, len(hops), [x for x in rows if x[2] < math.inf]
    return kept[2]


def _sailing(state, g, src, dst, gap):
    """For every crossing: how many times farther (or less far) the same boat gets on it than on a calm Earth sea."""
    p, w = dict(state["planet"] or {}), g["w"]
    if state.setting("crossing_km") is not None:          # the user's own range is what is crossed, whatever the weather
        return np.ones(len(src))
    easy = currents(p, g, src, dst, float(state.setting("wind")))
    # a thick liquid bears a heavier boat; heavy gravity makes it harder to work one
    easy *= math.sqrt(FLOATS.get(p.get("liquid", "water"), 1025.) / 1025.) * max(p.get("gravity", 1.), .05) ** -.25
    # land that shows from the other shore is an easy aim, and birds flying home point to land a little farther
    high = np.maximum(np.asarray(state["elevation"], float).ravel()[dst], 50.)
    seen = 3.57 * np.sqrt(high * max(p.get("radius", 1.), .01))
    birds = p.get("life", "carbon") != "none"
    return easy * np.where(gap <= seen, 1.5, np.where(birds & (gap <= 3 * seen), 1.15, 1.))


def currents(p, g, src, dst, wind=1.):
    """For every step from src to dst: how much winds and currents help (over 1) or hinder (under 1) on the way."""
    w = g["w"]
    lat = np.asarray(g["lat"], float)[src // w]
    dx = (dst % w - src % w + w // 2) % w - w // 2 if g["wrap"] else dst % w - src % w
    east = dx * np.asarray(g["km_x"], float)[src // w]
    north = (src // w - dst // w) * float(np.mean(g["km_y"]))
    along = east / np.maximum(np.hypot(east, north), 1)
    # winds and the currents they drive blow west in the first belt from the equator, east in the next, and so on
    belts = max(int(p.get("wind_cells", 3)), 1)
    blows = np.where((np.abs(lat) / (90 / belts)).astype(int) % 2 == 0, -1., 1.) * (-1 if p.get("tilt", 0) > 90 else 1)
    return np.clip(1 + .25 * wind * blows * along, .3, 2) / (1 + .4 * max(wind - 1, 0))      # storms


# -- boats ----------------------------------------------------------------------------------------------------------
# Not a ladder of ages: a boat floats, has a hull, is kept upright (outrigger or keel), sails and finds its way, each
# from what grows where it is built. Rafts and paddles are there from the start.
def _shore(state):
    """Land cells with open water beside them."""
    g, walk = state["grid"], np.asarray(state["walkable"], bool)
    return walk & np.logical_or.reduce([_near(~walk, dy, dx, g["wrap"], False) for dy, dx in ((0, 1), (1, 0), (0, -1), (-1, 0))])


def boat_stuff(state):
    """{"wood" | "reeds" | "hide" | "fibre": (h, w) bool}: what is within a cell of each cell."""
    g, land = state["grid"], np.asarray(state["land"], bool)
    res, zero = state["resources"], np.zeros(land.shape)
    most = lambda *keys: np.maximum.reduce([np.asarray(res.get(k, zero), float) for k in keys])
    wet = land & (np.asarray(state["temperature"], float) > 5) & (
        (np.asarray(state["river_flow"], float) >= 50) | (most("mangrove") > .1))
    have = {"wood": most("forest", "bamboo", "mangrove", "lifeframe") > .1, "reeds": wet,
            "hide": np.maximum.reduce([most("pasture", "lifehide"),
                                       np.asarray(state["animals"].get("meat", zero), float)]) > .1,
            "fibre": most("cotton", "lifefibre", "forest") > .1}
    have["fibre"] = have["fibre"] | have["reeds"]
    return {k: np.logical_or.reduce([_near(v, dy, dx, g["wrap"], False) for dy in (-1, 0, 1) for dx in (-1, 0, 1)])
            for k, v in have.items()}


def _parts(stuff, planet):
    """(how good the float is, {function: how good the things for it are}), each (h, w)."""
    best = [np.maximum.reduce([stuff[k] * STUFF[k][n] for k in STUFF]) for n in range(4)]
    find = .5 if (planet or {}).get("rotation_hours", 24) > 240 else 1.      # stars show too seldom or never set
    return np.maximum(best[0], DRIFT), {"hull": best[1], "upright": best[2], "sail": best[3],
                                        "find": find * np.ones(best[0].shape)}


def _sight(state, links):
    """(h, w) 1 where another shore shows from this one across the water, else UNSEEN."""
    sea, p = links["sea"], state["planet"] or {}
    src, dst, km = (np.asarray(sea[k]) for k in ("src", "dst", "km"))
    high = np.sqrt(np.maximum(np.asarray(state["elevation"], float), 50.)).ravel()
    seen = (km > 0) & (km <= 3.57 * math.sqrt(max(p.get("radius", 1.), .01)) * (high[src] + high[dst]))
    out = np.full(high.size, UNSEEN)
    out[src[seen]] = 1.
    return out.reshape(np.asarray(state["elevation"]).shape)


def boat_reach(kind, planet, stuff, practised, yards, tools=None):
    """(h, w) km of open sea a boat setting out from each cell crosses, after `practised` years of work at sea and
    `yards` years of settled boat builders."""
    p = planet or {}
    shape = practised.shape
    if p.get("liquid", "water") in ("lava", "none") or not p.get("liquid_present", True):
        return np.zeros(shape)                                  # nothing to float on, or nothing that stands it
    if kind.get("movement") == "fly":
        return np.full(shape, FLY_KM * min(p.get("flight_ease", 1.), 3))
    float_, parts = _parts(stuff, p)
    out = RAFT_KM * float_
    for name, (gain, years) in BOATS.items():
        out = out * (1 + gain * parts[name] * (1 - np.exp(-(yards if name in BUILDERS else practised) / years)))
    if tools is not None:                                       # tech.py, when switched on: better edges, real hulls
        from tech import IDS, quality
        q = quality(tools)
        move = np.asarray(tools[4], int)
        better = (1 + .15 * np.maximum(q[0] - 1, 0)) * np.where(move == IDS.index("hulls") + 1, 1.2, 1.) \
            * np.where(move == IDS.index("engine_carriers") + 1, 3., 1.)
        out = out * np.where(yards > 0, better, 1.)             # only yards put them into boats
    return out


def boat_name(stuff, practised, yards, c):
    """What they put to sea in from cell c, in words."""
    at = lambda k: bool(stuff[k].flat[c])
    made = next((k for k in ("wood", "reeds", "hide") if at(k)), None)
    learned = lambda f: 1 - math.exp(-(yards if f in BUILDERS else practised) / BOATS[f][1]) > .3
    word = ("sailing canoes" if learned("sail") and (at("fibre") or at("hide")) else
            "outrigger canoes" if learned("upright") and made in ("wood", "reeds") else
            "boats with hulls" if learned("hull") and made else "rafts and simple canoes" if made else
            "floats of driftwood and skins")
    return f"{word} of {made}" if made else word


def _lacks(stuff, c):
    out = []
    if not stuff["wood"].flat[c]:
        out.append("wood on their coast (reeds or hides do, but not as far)")
    if not (stuff["fibre"].flat[c] or stuff["hide"].flat[c]):
        out.append("fibre or hide for sails")
    return out


def open_sea(links, reach):
    """Which of links["sea"] can be crossed with `reach` km (h, w) of boat from each cell."""
    sea = links["sea"]
    src = np.asarray(sea["src"])
    return np.asarray(sea["iced"]) | (np.asarray(sea["km"]) <= np.asarray(reach).ravel()[src] * np.asarray(sea["easy"]))


def sourced(source, src, dst, heads_):
    """Note in `source` (one per cell; -2 nobody has lived there, -1 where a people began) where the first people of
    each cell of `dst` came from: the largest arrival. Called where they move in, so no way in goes unrecorded."""
    src, dst, heads_ = np.atleast_1d(src), np.atleast_1d(dst), np.atleast_1d(heads_)
    order = np.argsort(heads_, kind="stable")
    order = order[(heads_[order] > 0) & (source[dst[order]] == -2)]
    source[dst[order]] = src[order]                     # the last one written wins


def _isin(a, b):
    """np.isin for whole numbers, by searching the sorted b: several times quicker on the lists of ways between cells."""
    b = np.sort(b, axis=None)
    if not len(b):
        return np.zeros(np.shape(a), bool)
    return b[np.minimum(np.searchsorted(b, a), len(b) - 1)] == a


def _walking(links, cells):
    """links["land"] without its water: also without steps between neighbour cells that a strait parts."""
    land, sea = links["land"], links["sea"]
    keep = np.asarray(land["sea"]) == 0
    strait = np.asarray(sea["km"]) > 0
    keep &= ~_isin(np.asarray(land["src"]) * cells + np.asarray(land["dst"]),
                     np.asarray(sea["src"])[strait] * cells + np.asarray(sea["dst"])[strait])
    return {k: np.asarray(land[k])[keep] for k in ("src", "dst", "days", "sea")}


def _with_sea(walk, links, use):
    sea = links["sea"]
    add = {"src": sea["src"], "dst": sea["dst"], "days": sea["days"], "sea": np.ones(len(use), int)}
    return {k: np.concatenate([walk[k], np.asarray(add[k])[use]]) for k in walk}


# -- Population -----------------------------------------------------------------------------------------------------
def capacity(env, kind):
    """What `kind` could live on: {"gather", "herd", "farm"} (h, w) head counts a cell ("farm": fields fully worked,
    "plain": the same without what only long work gets out of rice ground), "temp" 0 to 1, "home" bool,
    "rate" growth a year (grid), "reason" (why nowhere at all, or None) and "notes"."""
    g, p = env["grid"], dict(env["planet"] or {})
    h, w = g["h"], g["w"]
    zero = np.zeros((h, w))
    land, T = np.asarray(env["land"], bool), np.asarray(env["temperature"], float)
    where = medium(kind)
    home = {"land": land, "water": ~land, "air": np.ones((h, w), bool)}[where]
    note, notes = env["food_note"], []
    own = bool(note.get("feeds"))
    area = np.asarray(g["km_x"])[:, None] * np.broadcast_to(np.asarray(g["km_y"], float), (h,))[:, None] * np.ones((h, w))
    need = (1 + .75 * p.get("gravity", 1.)) / 1.75          # FAO/WHO/UNU 2004, as homeland.planet_limits
    out = {"gather": zero, "herd": zero, "farm": zero, "temp": np.ones((h, w)), "home": home, "need": need,
           "where": where, "notes": notes, "reason": None, "rate": zero}
    if kind.get("native") and p.get("life") == "none":
        out["reason"] = "Nothing lives on this world. A liquid, warmth and time for life would change that."
    elif not kind.get("native") and own:
        out["reason"] = f"{note['feeds']} A kind of this world, or a world with Earth's kind of life, would change that."
    elif not kind.get("native") and p and (p.get("liquid") != "water" or p.get("life") in ("none", "silicon")):
        out["reason"] = note.get("reason") or "There is no water-based life here to eat. Liquid water and time for life would change that."
    elif not kind.get("native") and p and p.get("atmosphere", "oxygen") != "oxygen":
        out["reason"] = "The air cannot be breathed. An oxygen atmosphere would change that."
    elif not kind.get("native") and p.get("bare"):
        out["reason"] = ("Nothing grows on the open ground here, so there is nothing to gather or farm. A time with life "
                         "on land would change that.")
    elif not home.any():
        out["reason"] = f"There is no {'sea' if where == 'water' else 'land'} for it to live in."
    if out["reason"]:
        return out

    wet = .3 + .7 * ramp(np.asarray(env["water"], float), 0, .4) if where == "land" else 1.
    flow = np.maximum(np.asarray(env["river_flow"], float), 1)
    river = ramp(np.log10(flow), 2, 3.5)
    why = env["food_why"]
    thin, rice = 1., 1.
    shore = np.logical_or.reduce([_near(land, dy, dx, g["wrap"], False) for dy in (-1, 0, 1) for dx in (-1, 0, 1)])
    if own:
        share = np.asarray(env["gathered_share"], float) + .1 * np.asarray(env["herded_share"], float)
        homes = [x for x in p.get("habitats", ()) if x.get("lived")]
        if not share[home].any() and homes:     # life out of the reach of the ground, as in clouds or deep down
            share = np.full((h, w), min(max(x["power"] for x in homes), 1.))
            notes.append("The food of this home is not mapped, so it is taken to be spread evenly through it.")
        open_water = where == "water" and kind.get("shelter") in (None, "open", "sea", "dusk")
        rich = np.where(shore, 1., OPEN_SEA) if open_water else 1.
        gather = FORAGE * share * rich
        herd = HERD * ramp(np.asarray(env["herded_share"], float), 0, .1) if np.any(env["herded_share"]) else zero
        herd = herd * rich                  # herds graze the same thin water
        tended = any(x["shelter"] in ("open", "sea", "dusk") and x["power"] >= .05 for x in homes)
        farm = FARM * share / need * (shore if open_water else 1) if tended else zero
        if not tended:
            notes.append("Nothing here can be tended in beds, so they only gather and catch.")
    elif where == "water":
        fish = np.asarray(env["resources"].get("fish", zero), float)
        gather = SEA * fish + SEA * .1
        herd, farm = _sea_tending(env, kind, p, fish, shore)
        if not (np.any(herd[home]) or np.any(farm[home])):
            notes.append("Nothing in this water can be herded or tended in beds: it is too deep, dark or thin. Shallow, "
                         "lit water by a shore or richer fishing grounds would change that.")
    else:
        rain = np.asarray(env["rain"], float) + 1000 * river          # a river waters its plain, whatever the sky does
        npp = np.minimum(3000 / (1 + np.exp(1.315 - .119 * T)), 3000 * (1 - np.exp(-.000664 * rain)))   # Lieth 1975
        fish = np.asarray(why.get("fish", zero), float)
        thin = float(ramp(p.get("pressure", 1.), .1, .5))
        # where plants stop for part of the year, the lean season sets how many can live on what grows (Kelly 1995)
        season = growing_season(env)
        sick = ramp(np.asarray(env["coldest"], float), 14, 22) * ramp(np.asarray(env["rain"], float), 600, 1500)
        well = 1 - TROPICAL * sick
        green = 1 - ice_cover(env)            # nothing grows on lasting ice; its coasts still have the sea
        gather = (FORAGE * npp / 1000 * thin * (.2 + .8 * season) * green + FISHING * fish / .35) * wet * well
        # farming needs a plant that really suits the cell: a grain, or ground that rain or a river can farm
        suits = np.zeros((h, w))
        for key in ("rice", "maize", "wheat", "rain", "irrigation", "silt", "plain"):
            if key in why:
                suits = np.maximum(suits, np.asarray(why[key], float))
        # washed-out tropical soils carry fewer farmers than their rain suggests (homeland.HELD; the half is an assumption)
        leached = np.asarray(env["food_held"].get("leached", zero), float)
        farm = FARM * np.asarray(env["food"], float) * ramp(suits, .02, .15) * (1 - .5 * leached) * well * green
        rice = 1 + (RICE_MORE - 1) * ramp(np.asarray(why.get("rice", zero), float), 0, .2)
        beasts = env["animals"]
        reach = np.maximum(np.asarray(beasts.get("meat", zero)), np.asarray(beasts.get("milk", zero)))
        pasture = np.clip(np.asarray(why.get("pasture", zero), float) / .12, 0, 1)
        herd = HERD * pasture * reach * wet * (.3 + .7 * season) * well * green / need
        out.update(season=season, sick=sick)
    n = area * scale(kind)
    # the temperatures a kind of a sheltered home stands are its home's, not those of the open ground
    if kind.get("temp") and where != "water" and kind.get("shelter") not in ("underground", "under_ice", "vents", "clouds"):
        lo, hi = kind["temp"]
        out["temp"] = np.clip(1 - np.maximum(np.maximum(lo - T, T - hi), 0) / 10, 0, 1)
    fit = out["temp"] * home
    # fields() gives FIRST_FIELDS of "plain" to a beginner
    first = BED_FIRST / FIRST_FIELDS if where == "water" and not own else 1.
    out.update(gather=gather / need * n * fit, herd=herd * n * fit, farm=farm * rice * n * fit, plain=farm * first * n * fit,
               unit=scale(kind), area=area, wet=wet, river=river, thin=thin)
    cold = 1. if kind.get("warm", True) else np.vectorize(lambda t: pace(p, t))(np.round(T))
    out["rate"] = GROWTH * (mass(kind) / BODY_KG) ** -.25 * np.minimum(cold, 3) * np.ones((h, w))
    # how fast the plants they sow live: never more than the one harvest a year that 2,000 years stands for
    world = p if "mean_temp" in p else None                # a made-up planet with no mean heat: judged as Earth
    out["plants"] = np.minimum(np.vectorize(lambda t: pace(world, t))(np.round(T)), 1.)
    return out


def _sea_tending(env, kind, p, fish, shore):
    """(herd, farm) people per km2 for swimmers of Earth's kind of life: grazers and fish kept where the water is rich,
    shellfish and weed beds on the floor by a shore (the grid has no sea depth, so that is taken as the lit shallows),
    mats at vents for those who live there. Nothing in the thin open sea. Sizes are assumptions."""
    zero = np.zeros(fish.shape)
    shelter = kind.get("shelter")
    if shelter == "vents":
        vent = max((x["power"] for x in p.get("habitats", ()) if x["shelter"] == "vents" and x["lived"]), default=0.)
        return zero, zero + FARM * vent
    if shelter not in (None, "open", "sea", "dusk"):     # in the dark nothing grows that could be tended
        return zero, zero
    lit = np.asarray(env["sea_ice"], float) == 0
    return HERD * SEA * ramp(fish, .15, .5) * lit, FARM * SEA * BED_AREA * ramp(fish, .15, .6) * shore * lit


def fields(cap, worked):
    """What farming feeds a cell now: worked is the share of the full harvest, FIRST_FIELDS to 1."""
    more = (cap["farm"] - cap["plain"]) * (worked - FIRST_FIELDS) / (1 - FIRST_FIELDS)
    return cap["plain"] * worked + more


def tended(cap, worked, crop):
    """What a farming cell feeds: gathering, and as much of what fields add as its plants have become crops (0 to 1)."""
    return cap["gather"] + crop * np.maximum(fields(cap, worked) - cap["gather"], 0)


def ice_cover(env):
    """Share of each cell under lasting ice, by the rule the map paints it with (geomaker.satellite): where summer stays
    near freezing, and on cold ground next to that, which the ice flows out over."""
    warmest, land = np.asarray(env["warmest"], float), np.asarray(env["land"], bool)
    lasting = ramp(-warmest, -4, .5) * land
    round_ = lambda a: sum(_near(a, dy, dx, env["grid"]["wrap"], 0) for dy in (-1, 0, 1) for dx in (-1, 0, 1))
    spread = round_(lasting) / np.maximum(round_(land * 1.), 1)
    return np.maximum(lasting, ramp(spread, .16, .34) * ramp(-warmest, -9.5, -7.5) * land)


def growing_season(env):
    """The share of the year warm enough (5 °C) for plants to grow, from the coldest and warmest months."""
    low, high = np.asarray(env["coldest"], float), np.asarray(env["warmest"], float)
    return np.arccos(np.clip((5 - (low + high) / 2) / np.maximum((high - low) / 2, .1), -1, 1)) / np.pi


def _cell(env, lat, lon):
    g = env["grid"]
    j = int(np.abs(np.asarray(g["lat"]) - lat).argmin())
    i = int(np.abs((np.asarray(g["lon"]) - lon + 180) % 360 - 180).argmin())
    return j * g["w"] + i


def _range(env, kind):
    """The cells where the species lives today (on its own 90 x 180 grid), or everywhere."""
    g = env["grid"]
    if not kind.get("cells"):
        return np.ones((g["h"], g["w"]), bool)
    own = np.zeros(90 * 180, bool)
    own[list(kind["cells"])] = True
    row = np.clip(((90 - np.asarray(g["lat"])) / 2).astype(int), 0, 89)
    col = ((np.asarray(g["lon"]) + 180) / 2).astype(int) % 180
    return own.reshape(90, 180)[row[:, None], col[None, :]]


# -- roaming --------------------------------------------------------------------------------------------------------
# Head counts stay where they are and never exceed what their own cell feeds, so no food is counted twice. Roaming only
# says that the thinly spread people within reach of each other are one band, which lasts where one cell's alone die.
def fewest(cap):
    """The fewest that last, with room for movers, sickness and on land the worst drought."""
    return (2.5 if cap["where"] == "land" else 1.5) * BAND * cap["unit"]


def _about(n):
    """A head count in plain words: large ones rounded."""
    for size, word in ((1e12, "trillion"), (1e9, "billion"), (1e6, "million")):
        if n >= size:
            return f"{float(f'{n / size:.2g}'):,.0f} {word}" if n >= 10 * size else f"{n / size:.2g} {word}"
    return f"{n:,.0f}"


def _ways(planet, kind, cap, links):
    """({cell: [(next, days)]}, days a band can go from the middle of its year's range), by how this kind moves."""
    p = planet or {}
    air, limit, where = p.get("pressure", 1.), ROAM, cap["where"]
    if where == "land" and kind.get("movement") == "fly" and air > .1:
        # flight takes more power under heavy gravity and in thin air (Pennycuick 2008, Modelling the Flying Bird)
        where, limit = "air", ROAM * min(math.sqrt(air) / max(p.get("gravity", 1.), .1) ** 1.5, 3)
    elif where == "land":
        limit = ROAM / cap["need"]
    stands = np.asarray(cap["temp"]).ravel() > 0
    graph = {}
    for a, b, days in zip(*(np.asarray(links[where][k]).tolist() for k in ("src", "dst", "days"))):
        if stands[a] and stands[b]:
            graph.setdefault(a, []).append((b, days))
    return graph, limit


def _search(steps, c, limit):
    """{cell: cost} of every cell within `limit` of c, nearest first (equals by cell number). steps(cell): [(next, cost)].
    A step no cheaper than one already queued for the same cell is not queued: it could never be taken."""
    done, best, queue = {}, {c: 0.}, [(0., c)]
    push, pop, seen = heapq.heappush, heapq.heappop, best.get
    while queue:
        cost, at = pop(queue)
        if at in done:
            continue
        done[at] = cost
        for nxt, more in steps(at):
            new = cost + more
            if new <= limit and new < seen(nxt, math.inf):
                best[nxt] = new
                push(queue, (new, nxt))
    return done


def _reach(ways, c):
    """The cells a band at c can get to and back from in a year, nearest first."""
    graph, limit = ways
    done = _search(lambda at: graph.get(at, ()), c, limit)
    return np.fromiter(done, int, len(done))


class Searches:
    """Shortest ways out from cells over the steps of each medium, kept until a step that changed could change what one
    found. So a sea that moves one coast does not have every search on the planet made again."""

    def __init__(self, limit, cells, value):
        self.limit, self.n, self.value = limit, cells, value        # value(cells, costs): what a search gives back
        self.steps, self.graph, self.kept = {}, {}, {}              # per medium: (pairs, costs); lists; {cell: found}
        self.free = {}                                              # per medium: whether some step costs nothing
        self._cost = np.full(cells, np.inf)                         # scratch

    def put(self, where, src, dst, cost):
        """The steps of medium `where` as they are now."""
        n = self.n
        pair = np.asarray(src, np.int64) * n + np.asarray(dst)
        order = np.lexsort((cost, pair))
        pair, cost = pair[order], np.asarray(cost, float)[order]
        first = np.flatnonzero(np.r_[True, pair[1:] != pair[:-1]]) if len(pair) else np.zeros(0, int)
        pair, cost = pair[first], cost[first]                       # the cheapest of each pair is the only one taken
        # with free steps, equals need not come out by cell number, so nothing kept can be judged: all is dropped
        free = bool((cost <= 0).any())
        old = None if free or self.free.get(where) else self.steps.get(where)
        self.steps[where], self.free[where] = (pair, cost), free
        bounds = np.searchsorted(pair, np.arange(n + 1) * n)
        if old is None:
            every = list(zip((pair % n).tolist(), cost.tolist()))
            ends = bounds.tolist()
            self.graph[where] = [every[a:b] for a, b in zip(ends, ends[1:])]
            self.kept[where] = {}
            return
        both = np.union1d(old[0], pair)
        was, now = np.full(len(both), np.inf), np.full(len(both), np.inf)
        was[np.searchsorted(both, old[0])] = old[1]
        now[np.searchsorted(both, pair)] = cost
        changed = np.flatnonzero(was != now)
        if not len(changed):
            return
        u, v = np.divmod(both[changed], n)
        was, now = was[changed], now[changed]
        count = np.bincount(u, minlength=n)
        start = np.cumsum(count) - count
        graph = self.graph[where]
        for a in np.flatnonzero(count).tolist():
            lo, hi = int(bounds[a]), int(bounds[a + 1])
            graph[a] = list(zip((pair[lo:hi] % n).tolist(), cost[lo:hi].tolist()))
        kept = self.kept[where]
        for c in [c for c, x in kept.items() if self._stale(x[0], x[1], start, count, v, was, now)]:
            del kept[c]

    def _stale(self, cells, costs, start, count, v, was, now):
        many = count[cells]
        at = np.flatnonzero(many)
        if not len(at):
            return False
        many = many[at]
        each = np.repeat(start[cells[at]] - (np.cumsum(many) - many), many) + np.arange(int(many.sum()))
        here, v, was, now = np.repeat(costs[at], many), v[each], was[each], now[each]
        self._cost[cells] = costs
        there = self._cost[v]
        self._cost[cells] = np.inf
        # a step that got dearer mattered only if a cheapest way used it; one that got cheaper only if it now makes one
        new = here + now
        return bool(((now > was) & (here + was == there)).any()
                    or ((now < was) & (new <= self.limit) & (new < there)).any())

    def __call__(self, where, c):
        kept = self.kept[where]
        found = kept.get(c)
        if found is None:
            done = _search(self.graph[where].__getitem__, c, self.limit)
            cells = np.fromiter(done, int, len(done))
            costs = np.fromiter(done.values(), float, len(done))
            found = kept[c] = cells, costs, self.value(cells, costs)
        return found[2]


def home_range(ways, cap, c, least=None):
    """(cells, km from middle to edge, what gathering feeds in them): the nearest land that feeds a band, so the range
    is wider the poorer the land; all it can reach where even that is too little."""
    cells = _reach(ways, c)
    got = np.cumsum(np.asarray(cap["gather"]).ravel()[cells])
    n = min(int(np.searchsorted(got, least or fewest(cap))), len(cells) - 1)
    cells = cells[:n + 1]
    return cells, math.sqrt(float(np.asarray(cap["area"]).ravel()[cells].sum()) / math.pi), float(got[n])


def _links(env):
    """The ways between cells, for a moment that only has its land (before a run)."""
    class State(dict):
        setting = staticmethod(Transport.settings.get)
    state = State(env)
    Transport().start(state, None)
    return state["links"]


def _from(g, at):
    """km from (lat, lon) to the middle of every cell."""
    return np.array([[_km(at, (la, lo), 6371.) for lo in g["lon"]] for la in g["lat"]])


def starts(env, picked):
    """suggest() for each entry of "population.peoples" that was given no place (None for the others), each keeping
    away from the places the others have."""
    taken = [_cell(env, x["lat"], x["lon"]) for x in picked if x.get("lat") is not None and not x.get("spread")]
    out = []
    for x in picked:
        s = None
        if not x.get("spread") and x.get("lat") is None:
            # "apart" marks kinds offered since this rule, so a saved run keeps the start it had
            s = suggest(env, x["kind"], taken if x["kind"].get("apart") else ())
            if s["cell"] is not None:
                taken.append(s["cell"])
        out.append(s)
    return out


def suggest(env, kind, taken=(), cap=None, need=0.):
    """A starting place with its reason: {"cell", "lat", "lon", "because", "fed": what gathering feeds there, or in the
    whole home range where one cell is too little, then with "roam_km"}, or {"cell": None, "because"}.
    `taken`: cells where other peoples start, kept clear of while other good places are left.
    `cap`: capacity(env, kind) where the caller has a truer one (the ground of an ice age). `need`: heads the start
    must feed where that is more than a band."""
    cap = cap or capacity(env, kind)
    best = cap["gather"] * _range(env, kind)
    if not best.any():
        best = cap["gather"]
    if not best.any():
        return {"cell": None, "because": cap["reason"] or "Nothing to gather anywhere it can live."}
    g, unit, least, more = env["grid"], cap["unit"], max(fewest(cap), need), {}
    if taken:
        clear = np.min([_from(g, (g["lat"][t // g["w"]], g["lon"][t % g["w"]])) for t in taken], axis=0)
        good = best >= least if (best >= least).any() else best > 0
        for free in (clear > APART_KM, clear > 0):
            if (good & free).any():
                best = best * free
                break
    c, arose, far = int(best.argmax()), kind.get("arose"), None
    if arose:
        # the richest ground near where it arose, else the nearest that feeds a band
        far = _from(g, arose)
        near = best * (far <= NEAR)
        if near.max() >= least:
            c = int(near.argmax())
        elif best.max() >= least:
            c = int(np.where(best >= least, far, np.inf).argmin())
    fed = float(best.flat[c])
    here = f"about {_about(fed)} could live in this cell."
    if not arose:
        because = f"Only the best place to gather food, not a known first home: {here}"
    elif kind.get("known") and far.flat[c] <= NEAR:
        because = ("Our species arose in Africa (the oldest remains in East Africa, at Omo Kibish in Ethiopia, are about "
                   "230,000 years old: Vidal et al. 2022; genes point the same way: Ramachandran et al. 2005), so they "
                   f"start in East Africa: {here}")
    elif far.flat[c] <= NEAR:
        because = f"Where the Timeline says it arose: {here}"
    else:
        where = "our species arose" if kind.get("known") else "the Timeline says it arose"
        because = f"As near as it can get to where {where}, {far.flat[c]:,.0f} km off: {here}"
    if unit > 3:
        because += (f" That many because they are small or cold-bodied: the food of one human feeds about "
                    f"{_about(unit)} of them.")
    if fed < least:
        ways = _ways(env["planet"], kind, cap, env.get("links") or _links(env))
        # shortcut: only the 200 richest cells are tried as the middle of a range; try all if a refusal looks wrong
        tried = [(home_range(ways, cap, int(n), least), int(n)) for n in np.argsort(best, axis=None)[::-1][:200]
                 if best.flat[n] > 0]
        # the smallest range that feeds a band, else the one that comes closest
        (_, km, got), c = min(tried, key=lambda t: (t[0][2] < least, -t[0][2] if t[0][2] < least else
                                                    far.flat[t[1]] if arose else t[0][1]))
        because = (f"No one cell feeds a band (the best feeds {_about(fed)}; a band needs {_about(least)}), ")
        because += (f"but they roam: about {km:,.0f} km around here gathers enough for one, thinly spread and always "
                    "moving." if got >= least else
                    f"and all that a band can cover in a year, about {km:,.0f} km around, feeds only {_about(got)}. "
                    "Richer life, lighter gravity or a faster way of moving would change that.")
        fed, more = got, {"roam_km": round(km)}
    if taken:
        because += (f" Each people starts in its own place: the nearest other start is {clear.flat[c]:,.0f} km away."
                    if clear.flat[c] else " No other good place is left, so it shares a start with another people.")
    j, i = divmod(c, g["w"])
    return {"cell": c, "lat": g["lat"][j], "lon": g["lon"][i], "because": because, "fed": fed, **more}


def heads(env, kind):
    """How many wild food would feed if they filled the ground where they live, in words."""
    cap = capacity(env, kind)
    return _about(float((cap["gather"] * _range(env, kind)).sum()))


def _groups_of(occupied, links):
    """A label for every occupied cell: the same for cells that can reach each other through occupied cells."""
    label = np.arange(occupied.size)
    use = occupied[links["src"]] & occupied[links["dst"]]
    a, b = links["src"][use], links["dst"][use]
    while True:
        before = label.copy()
        np.minimum.at(label, b, label[a])
        np.minimum.at(label, a, label[b])
        label = label[label]
        if np.array_equal(before, label):
            return label


def _enough(people, table, at, least):
    """Whether the people within reach of each cell of `at` number `least`. Nearest first: most ranges show it in their
    first cells, and only the rest are counted to the end (no one is fewer than none, so the answer is the same)."""
    out = people[table[at, :24]].sum(1) >= least
    rest = np.flatnonzero(~out)
    if table.shape[1] > 24 and len(rest):
        out[rest] = people[table[at[rest]]].sum(1) >= least
    return out


class Population(Module):
    name = "population"
    needs = ("environment", "transport")
    step_years = 10
    reads = ("grid", "planet", "land", "walkable", "temperature", "coldest", "warmest", "rain", "water", "river_flow", "food",
             "food_why", "food_note", "food_held", "gathered_share", "herded_share", "animals", "resources", "links",
             "elevation", "sea_ice")
    # boats: years each place's people have worked the sea; reach: km their boats cross from there
    writes = ("people", "band", "farming", "worked", "crop", "apart", "shock", "shock_year", "groups", "boats", "yards",
              "reach", "landed",
              "came_from")      # only with `follows`: (kinds, cells) where each cell's first people came from (sourced)
    shares = ("groups",)
    # whether people go and eat by what ways.py and migration.py say; without it those two only write their own states
    follows = False
    # tech.py, resources_sim.py and hazards, when switched on
    uses = ("tool_food", "farm_factor", "soil", "harm", "richer", "tools", "materials",
            "strife", "trade", "settlements",      # politics.py and trade.py, when switched on
            "shift", "carried", "items", "bodies", "travel", "drifted")     # migration.py and ways.py, when switched on
    # invent_years: how long one crowded, suitable cell takes on average to begin farming or herding by itself
    # domestication_years: how long tending takes to turn wild plants into crops
    settings = {"peoples": [], "split_years": 500, "farming": True, "invent_years": round(1 / INVENT),
                "domestication_years": DOMESTICATE}

    def start(self, state, rng):
        picked = state.setting("peoples") or []
        self.kinds = [dict(x["kind"]) for x in picked]
        self.cap = [capacity(state, k) for k in self.kinds]
        self.moves, self.ranges = {}, {}    # per kind: its ways; per (kind, cell): its home range
        self.reached, self.fed = {}, {}     # per way of moving: the cells within reach; per kind: what they feed
        g = state["grid"]
        self._harbours(state)
        n, h, w = len(picked), g["h"], g["w"]
        people, band = np.zeros((n, h, w)), np.zeros((n, h, w), np.int32)
        groups, suggested = {}, starts(state, picked)
        state["boats"] = np.zeros((n, *self.stuff["wood"].shape), np.float32)
        state["yards"] = np.zeros(state["boats"].shape, np.float32)
        state["reach"] = np.zeros(state["boats"].shape, np.float32)
        self._sail(state, 0)
        # bands roam their year's round with the boats they began with
        self.near = [dict(state["links"], land=self._open(state, i)[1]) for i in range(n)]
        for i, (x, kind, cap) in enumerate(zip(picked, self.kinds, self.cap)):
            gid = f"people_{i + 1}"
            entry = {"name": f"People {i + 1}", "n": i + 1, "kind": i, "species": kind["name"], "born": state.year,
                     "from": None, "total": 0., "note": cap["reason"], "start": None,
                     "body": {k: kind.get(k) for k in ("size", "movement", "diet", "warm", "shelter")}}
            groups[gid] = entry
            if cap["reason"]:
                c = None                        # they cannot live on this world at all
            elif x.get("spread"):
                people[i] = .2 * cap["gather"] * _range(state, kind)
                entry["start"] = "Already living across its range."
            else:
                if x.get("lat") is not None:
                    c, entry["start"] = _cell(state, x["lat"], x["lon"]), "You put them here."
                else:
                    s = self._first(state, i, suggested)
                    c, entry["start"] = s["cell"], s["because"]
                    if c is None:
                        entry["note"] = s["because"] + " More liquid, warmth or richer life there would change that."
                if c is not None:
                    need = self._need(cap)
                    people[i].flat[c] = x.get("count") or max(500 * scale(kind), need if self.follows else 0)
                    cells, _, fed = home_range(self.ways(state, i), cap, c, need)
                    if len(cells) > 1 and fed >= fewest(cap):     # a band that roams is already all over its range
                        share = cap["gather"].ravel()[cells]
                        people[i].flat[cells] = share * min(1, (x.get("count") or fed) / fed)
            band[i][people[i] > 0] = i + 1
            entry["total"] = float(people[i].sum())
        state["people"], state["band"] = people, band
        state["came_from"] = np.where(people > 0, -1, -2).astype(np.int32).reshape(n, h * w) if self.follows \
            else np.zeros(0, np.int32)          # nobody reads it, so it costs nothing
        state["farming"] = np.zeros((n, h, w), np.int8)
        state["worked"] = np.full((n, h, w), FIRST_FIELDS)
        state["crop"] = np.zeros((n, h, w))
        state["apart"] = np.zeros((n, h, w), np.int32)
        state["shock"] = np.zeros((n, h, w), np.int8)
        state["shock_year"] = np.zeros((n, h, w), np.int32)
        state["groups"] = groups
        state["landed"] = {}
        for i in range(n):                      # land they begin on is not a landing later
            for m in np.unique(self.mass[people[i].ravel() > 0]):
                state["landed"][f"{i}:{m}"] = state.year

    def _need(self, cap):
        """Heads a start must feed: a band, and where small groups can die out by chance (migration.py), twice that
        many (the double: an assumption, room for sickness and drought)."""
        if not self.follows:
            return fewest(cap)
        from migration import FRAGILE
        return max(fewest(cap), 2 * FRAGILE)

    def _first(self, state, i, suggested):
        """Where kind i really starts, given starts()' places: picked again where that place cannot feed them."""
        return self._again(state, i, suggested) if self.follows else suggested[i]

    def _again(self, state, i, suggested):
        s, cap = suggested[i], self.cap[i]
        c, need = s["cell"], self._need(cap)
        if c is None:
            return s
        fed = lambda c: home_range(self.ways(state, i), cap, c, need)[2] if cap["gather"].flat[c] > 0 else 0.
        had = fed(c)
        if had >= need:
            return s
        taken = [x["cell"] for j, x in enumerate(suggested) if j != i and x and x["cell"] is not None]
        again = suggest(state, self.kinds[i], taken, cap, need)
        if again["cell"] is None or fed(again["cell"]) <= had:
            return s
        suggested[i] = again
        return again

    def _harbours(self, state):
        """What never changes: what boats are made of where, and which cells walking joins."""
        g, links = state["grid"], state["links"]
        cells = g["w"] * g["h"]
        self.stuff = boat_stuff(state)
        self.walk = _walking(links, cells)
        walk = np.asarray(state["walkable"], bool).ravel()
        self.mass = _groups_of(walk, self.walk)
        fish = np.asarray(state["resources"].get("fish", np.zeros((g["h"], g["w"]))), float)
        # how much of their year people in each cell spend afloat: most where they fish from a coast (assumption)
        self.afloat = np.where(_shore(state), np.where(fish > .1, 1., .6),
                               np.where(np.asarray(state["river_flow"], float) >= 150, .3, 0.))
        self.sight = _sight(state, links)
        self.kept = {}

    def _open(self, state, i):
        """(which sea crossings are open to kind i now, the ways it moves by). Read off the state, so that a year
        computed again after an edit sees the boats of that year."""
        links, kind = state["links"], self.kinds[i]
        use = open_sea(links, state["reach"][i])
        if medium(kind) != "land":
            return use, links[medium(kind)]
        if i not in self.kept or not np.array_equal(use, self.kept[i][0]):
            self.kept[i] = use, _with_sea(self.walk, links, use)
        return self.kept[i]

    def _sail(self, state, years):
        """Boats get better where people work the water and are learned from the neighbours; the sea ways that opens."""
        people, boats = state["people"] if years else None, np.array(state["boats"])
        yards = np.array(state["yards"])
        reach = np.array(state["reach"])
        sea = state["links"]["sea"]
        tools = state.get("tools")
        for i, kind in enumerate(self.kinds):
            if years:
                lived = people[i] > 0
                P = (boats[i] + years * self.afloat * lived).ravel()
                ways = self._open(state, i)[1]
                src, dst = ways["src"], ways["dst"]
                told = np.where(lived.ravel()[src], .9 * P[src], 0.)
                np.maximum.at(P, dst, told.astype(P.dtype))
                boats[i] = P.reshape(boats[i].shape)
                # settled: farmers with a store, many enough that some are fed to build; with technology on they also
                # need edges and frames for planks and something that holds (fibre or hide) for rope
                settled = lived & (state["farming"][i] == 2) & (people[i] >= FOUND * scale(kind))
                if tools is not None:
                    from tech import FUNCTIONS
                    settled = settled & np.logical_and.reduce(
                        [np.asarray(tools[FUNCTIONS.index(f)]) > 0 for f in ("cut", "hold", "build")])
                Y = (yards[i] + years * self.afloat * self.sight * settled).ravel()
                told = np.where(lived.ravel()[src], .9 * Y[src], 0.) * settled.ravel()[dst]
                np.maximum.at(Y, dst, told.astype(Y.dtype))
                yards[i] = Y.reshape(yards[i].shape)
            if sea["own"] is None:
                reach[i] = boat_reach(kind, state["planet"], self.stuff, boats[i], yards[i], tools)
            else:
                reach[i] = sea["own"]
        state["boats"], state["yards"], state["reach"] = boats, yards, reach

    def _voyage(self, state, i, cap, N, b, K, years, source=None):
        """Parties set out over water for land where none of them live yet. N, b, K: flat; changed in place."""
        if cap["where"] != "land":
            return
        sea, use, unit = state["links"]["sea"], self._open(state, i)[0], cap["unit"]
        src, dst = np.asarray(sea["src"])[use], np.asarray(sea["dst"])[use]
        gather = np.asarray(cap["gather"]).ravel()
        ok = (N[src] >= 4 * BAND * unit) & (N[dst] == 0) & (gather[dst] >= BAND * unit)
        if not ok.any():
            return
        src, dst, gap, easy = src[ok], dst[ok], np.asarray(sea["km"])[use][ok], np.asarray(sea["easy"])[use][ok]
        iced = np.asarray(sea["iced"])[use][ok]
        reach = np.asarray(state["reach"][i], float).ravel()
        hard = np.where(iced, 0., np.minimum(gap / np.maximum(reach[src] * easy, 1), 1))
        # why go: crowding, a bad year, strangers next door, fish, something worth fetching, and plain curiosity
        crowd = np.clip(N[src] / np.maximum(K[src], 1e-9) - .4, 0, 1)
        hungry = (np.asarray(state["shock"][i]).ravel()[src] > 0) & \
            (state.year - np.asarray(state["shock_year"][i]).ravel()[src] <= 100)
        others = (np.asarray(state["people"]).sum(0).ravel() - np.asarray(state["people"][i]).ravel())[src] > 0
        fish = self.afloat.ravel()[dst] >= 1
        goods = state.get("materials") or {}
        worth = np.zeros(self.afloat.size)
        for m in goods.values():
            worth = np.maximum(worth, np.asarray(m["potential"], float).ravel())
        worth = worth[dst] > .3
        pushes = {"crowding at home": crowd / 100, "a bad year at home": hungry / 200, "strangers close by": others / 300,
                  "good fishing there": fish / 500, "something worth fetching there": worth / 1000,
                  "curiosity": np.full(len(src), 1 / 500)}
        rate = sum(pushes.values()) * (1 - .7 * hard)
        order = np.lexsort((rate, dst))                         # the likeliest way to each shore
        best = order[np.r_[dst[order][1:] != dst[order][:-1], True]]
        rng = np.random.default_rng([state.engine.seed, 148, state.year, i])
        draws = rng.random((2, self.afloat.size))
        best = best[draws[0][dst[best]] < 1 - np.exp(-rate[best] * years)]
        landed = None
        for k in best.tolist():
            a, c = int(src[k]), int(dst[k])
            party = min(max(3 * BAND * unit, .02 * N[a]), .3 * N[a], gather[c])
            if party < BAND * unit:
                continue
            N[a] -= party
            # lost at sea, or too few to make a go of it
            if draws[1][c] >= (1 - .6 * hard[k] ** 2) * (.9 if gather[c] >= 3 * fewest(cap) else .6):
                continue
            N[c] += party
            b[c] = b[a]
            if source is not None:
                sourced(source, a, c, party)
            for known in ("boats", "yards"):        # those who land keep what their builders knew
                state[known][i].flat[c] = max(state[known][i].flat[c], state[known][i].flat[a])
            key = f"{i}:{self.mass[c]}"
            if key not in (landed if landed is not None else state["landed"]):
                landed = dict(landed if landed is not None else state["landed"])
                landed[key] = state.year
                built = float(state["yards"][i].flat[a])
                name = boat_name(self.stuff, float(state["boats"][i].flat[a]), built, a)
                why = max(pushes, key=lambda x: pushes[x][k])
                state.event(f"People {i + 1} first landed across {gap[k]:,.0f} km of sea, in {name}" if not iced[k] else
                            f"People {i + 1} first crossed {gap[k]:,.0f} km of winter ice",
                            "a way their boats or the ice could take them, and a reason to go",
                            [cause("sea to cross", gap[k], reach[a] * easy[k], "km", "required", {"planet": "land"}),
                             cause(why, N[a], 0, "people", "helped", {"planet": "food"}),
                             cause("years their people had worked the sea", state["boats"][i].flat[a], 0, "years",
                                   "helped", {"planet": "land"})]
                            + ([] if iced[k] else [cause(
                                "years of boat builders fed by settled farmers: outriggers, sails, finding the way" if built
                                else "no settled farmers yet to feed boat builders, so rafts and simple canoes", built,
                                0, "years", "helped" if built else "held back", {"planet": "food"})]), places=[str(c)])
        if landed is not None:
            state["landed"] = landed

    def step(self, state, years, rng):
        g = state["grid"]
        h, w = g["h"], g["w"]
        people, band = np.array(state["people"]), np.array(state["band"])
        farming, shock, when = state["farming"], state["shock"], state["shock_year"]
        worked, crop = state["worked"], state["crop"]
        seeds = np.where(farming == 2, crop, 0.).max(0).ravel() if len(people) else np.zeros(h * w)
        km_cell = float(np.mean(g["km_y"]))
        rain, coldest = np.asarray(state["rain"]), np.asarray(state["coldest"])
        farmers = (farming == 2).any(0).ravel() if len(people) else np.zeros(h * w, bool)
        tools, warmed, soil = state.get("tool_food"), state.get("farm_factor"), state.get("soil")
        herders = (farming == 1).any(0).ravel() if len(people) else farmers
        harm, richer = state.get("harm"), state.get("richer")    # (crops lost, people harmed) since the last step
        # war and unrest: (harvest lost, killed, fled) each step; food that trade carries in: tonnes a year
        strife, trade = state.get("strife"), state.get("trade") or {}
        shift, told = state.get("shift") if self.follows else None, None
        source = np.array(state["came_from"]) if self.follows else None
        # the module's own dict, read only: handing out a copy of its thousands of moves every step costs a second a run
        shift = state.run.state["shift"] if shift and shift["year"] == state.year - years else None
        towns = state.get("settlements") or {}
        if trade:
            trade, towns = state.read("trade"), state.read("settlements") or {}
        carried = [(towns[s]["kind"], towns[s]["cell"], x["imports"]["food"]["t"]) for s, x in trade.items()
                   if "food" in x["imports"] and s in towns]
        for i, cap in enumerate(self.cap):
            draws = rng.random((4, h, w))                   # always drawn, so one change does not shuffle the rest
            blocks = rng.random((h // 4 + 1, w // 4 + 1))
            if cap["reason"]:
                continue
            if source is not None:          # anyone not moved in by this history was put there by the user: a home
                source[i][(people[i].ravel() > 0) & (source[i] == -2)] = -1
            if shift:       # those who chose to move, and those a new sickness took (migration.py)
                import migration
                fed = (cap["gather"] + cap["herd"] + cap["farm"]).ravel() > 0
                migration.apply(shift, state.year - years, i, people[i], band[i], None if source is None else source[i], fed)
            N, kind = people[i], self.kinds[i]
            links = self._by_way(state, i, self._open(state, i)[1])
            src, dst, unit = links["src"], links["dst"], cap["unit"]
            mode = farming[i]
            K = np.where(mode == 2, tended(cap, worked[i], crop[i]),
                         np.where(mode == 1, np.maximum(cap["herd"], cap["gather"]), cap["gather"]))
            for factor in (tools, warmed):              # better tools, and a climate that has moved
                if factor is not None:
                    K = K * factor
            if soil is not None:
                K = np.where(mode == 2, K * soil, K)
            if richer is not None:                      # old ash weathers into good soil
                K = np.where(mode == 2, K * richer, K)
            # bad years
            dry = (1 - ramp(rain, 250, 1000)) * (1 - cap["river"]) if cap["where"] == "land" else np.zeros((h, w))
            drought = (np.kron(blocks, np.ones((4, 4)))[:h, :w] < .02 + .1 * dry) & (dry > .05)
            winter = (draws[0] < .03) & (coldest < -15) & (cap["where"] == "land")
            ease = 1.
            if self.follows and state.get("carried") is not None:
                more, ease, told = self._brought(state, i, cap, mode, N, told)
                K = K * more
            K = K * np.where(drought, 1 - .6 * dry * ease, 1) * np.where(winter, .7, 1)
            sick = (draws[1] < .05 * ramp(N / cap["area"] / unit, 5, 50)) & (N > 0)
            N = N * np.where(sick, .8, 1)
            struck = False
            if harm is not None:
                # a lost harvest weighs as a drought does (above), so the crowded move on
                K = K * (1 - .6 * harm[0])
                struck = ((harm[0] > .1) | (harm[1] > .005)) & (N > 0)
                N = N * (1 - harm[1])
            if strife is not None:
                K = K * (1 - .6 * strife[0])
                N = N * (1 - strife[1])
            if carried:
                K = np.array(K, float)
                for kind_i, c, t in carried:
                    if kind_i == i and K.flat[c] > 0:
                        K.flat[c] += t / FOOD_T * unit
            # logistic growth, solved exactly so that quick breeders cannot overshoot
            grow = np.exp(np.minimum(cap["rate"] * years, 30))
            N = np.where(K > 0, K * N * grow / np.maximum(K + N * (grow - 1), 1e-12), N * math.exp(-years / 20))
            # crowded farmers work their land harder; how to is learned at the pace of their generations
            pushed = (mode == 2) & (crop[i] >= 1) & (N >= CROWDED * K) & (N > 0)
            gain = np.exp(WORKED * years * cap["rate"] / GROWTH)
            worked[i] = np.where(pushed, np.minimum(worked[i] * gain, 1), worked[i])
            hit = np.where(struck, 4, np.where(sick, 3, np.where(winter, 2, np.where(drought, 1, 0))))
            if strife is not None:
                hit = np.where((strife[1] > 0) & (N > 0), 5, hit)
            shock[i] = np.where(hit, hit, shock[i])
            when[i] = np.where(hit, state.year, when[i])
            # moving: the crowded leave at the pace farmers are known to have spread
            flat, Kf = N.ravel(), K.ravel()
            crowd = np.clip(np.where(Kf > 0, flat / np.maximum(Kf, 1e-12) - .4, 1), 0, 1)
            leave = flat * crowd * min(SPREAD * years / km_cell * 4, .5)
            if strife is not None:      # people flee war, to wherever there is room
                leave = np.minimum(leave + flat * strife[2].ravel(), flat)
            go = np.flatnonzero(leave[src] > 0)     # only steps out of cells that somebody leaves move anyone
            a, z = src[go], dst[go]
            room = np.maximum(Kf - flat, 0)[z] / (1 + links["days"][go] / 10)
            if cap["where"] == "land":      # over water, empty shores are only reached by a party that sets out (_voyage)
                room = room * ((links["sea"][go] == 0) | (flat[z] > 0))
            total = np.bincount(a, room, h * w)
            flow = leave[a] * room / np.maximum(total[a], 1e-12)
            flat = flat - np.bincount(a, flow, h * w) + np.bincount(z, flow, h * w)
            # too few for one cell to hold: they last as part of a band that ranges over the cells within reach
            small = flat < BAND * unit
            roam = np.flatnonzero(small & (flat >= BAND * unit / 100) & (Kf > 0) & (Kf < fewest(cap)))
            if len(roam):
                table, fed = self._within(state, i, roam)
                roam = roam[fed >= fewest(cap)]
                if len(roam):
                    small[roam[_enough(np.append(flat, 0.), table, roam, BAND * unit)]] = False
            flat[small] = 0
            if source is not None:
                kept = flat[z] > 0
                sourced(source[i], a[kept], z[kept], flow[kept])
            b = band[i].ravel()
            new = np.flatnonzero((flow > 0) & (b[z] == 0))
            new = new[np.argsort(flow[new], kind="stable")]             # the largest arrival names the newcomers
            b[z[new]] = b[a[new]]
            b[flat == 0] = 0
            b[(b == 0) & (flat > 0)] = i + 1            # put there by the user
            self._voyage(state, i, cap, flat, b, Kf, years, None if source is None else source[i])
            if self.follows and state.get("drifted"):
                self._adrift(state, i, cap, flat, b, source[i])
            people[i] = flat.reshape(h, w)
            if state.setting("farming"):
                self._tend(state, i, cap, people[i], mode, crop[i], seeds, src, dst, km_cell, draws, years)
                self._learn(state, i, cap, people[i], mode, farmers, herders, src, dst, km_cell, draws, years)
            if state.year % 100 == 0:
                self._split(state, i, b, flat, links)
        state["people"], state["band"] = people, band
        if source is not None:
            state["came_from"] = source
        if told:
            state["landed"] = told
        if state.year % 100 == 0:
            self._sail(state, 100)
        for gid, entry in state["groups"].items():
            i = entry["kind"]
            mine = np.where(band[i] == entry["n"], people[i], 0)
            entry["total"] = float(mine.sum())
            entry.pop("roam", None)
            if entry["total"] and mine.max() < fewest(self.cap[i]):
                entry["roam"] = round(self.home(state, i, int(mine.argmax()))[1])

    def _by_way(self, state, i, links):
        """`links` with the other ways of travel (ways.py) kind i can take; a day's way lost to danger counts longer."""
        if not (self.follows and state.get("travel")):
            return links
        travel = state.run.state["travel"]      # read only: handing out a copy every step is slow
        extra = [travel[k] for k in way_names(medium(self.kinds[i])) if k in travel and len(travel[k]["src"])]
        if not extra:
            return links
        mark = i, tuple(id(e["src"]) for e in extra)
        done = self.__dict__.setdefault("joined_ways", {}).get(mark)
        if done and done[0] is links:
            return done[2]
        add = {"src": np.concatenate([e["src"] for e in extra]), "dst": np.concatenate([e["dst"] for e in extra]),
               "days": np.concatenate([e["days"] / np.maximum(1 - e["risk"], .05) for e in extra])}
        n = state["grid"]["w"] * state["grid"]["h"]
        have = np.asarray(links["src"], np.int64) * n + np.asarray(links["dst"])
        key, at = np.unique(np.asarray(add["src"], np.int64) * n + add["dst"], return_inverse=True)
        best = np.full(len(key), np.inf)
        np.minimum.at(best, at, add["days"])
        days = np.array(links["days"], float)
        order = np.argsort(have, kind="stable")
        where = np.searchsorted(have, key, sorter=order).clip(0, max(len(have) - 1, 0))
        known = have[order[where]] == key if len(have) else np.zeros(len(key), bool)
        hit = order[where[known]]
        days[hit] = np.minimum(days[hit], best[known])           # a quicker way between two cells already joined
        src, dst = np.divmod(key[~known], n)
        new = {"src": src, "dst": dst, "days": best[~known], "sea": np.zeros(len(src), int)}
        old = dict(links, days=days)
        out = {k: np.concatenate([np.asarray(old[k]), new[k]]) for k in ("src", "dst", "days", "sea")}
        self.joined_ways[mark] = links, extra, out              # what was joined is kept so its id stays its own
        return out

    def _brought(self, state, i, cap, mode, N, told):
        """(food factor, what a drought still takes, "landed" if anything new was told) from what kind i holds where it
        lives and from how its bodies suit the place. Technology, when on, already counts clothes and fishing gear."""
        carried, items = state["carried"], state.get("items") or {}
        held = {k: np.asarray(carried[n]) > 0 for n, k in enumerate(items)}
        no = np.zeros(N.shape, bool)
        more = np.ones(N.shape)
        gains = []
        farm, wild = mode == 2, mode != 2
        gains.append(("herd animals", held.get("herd", no) & farm, MANURE, "animals",
                      "their dung feeds the fields and they pull the plough"))
        if state.get("tool_food") is None:
            gains.append(("sewn warm clothing", held.get("clothing", no) & wild & (np.asarray(state["coldest"]) < 0),
                          CLOTHES, "climate", "they can work outside in the cold"))
            fish = np.asarray(state["food_why"].get("fish", np.zeros(N.shape)))
            gains.append(("fishing gear", held.get("fishing", no) & wild & (fish > .15), GEAR, "food",
                          "nets and hooks take more fish"))
        crops = sum((held[k] for k, x in items.items() if x["sort"] == "crop"), np.zeros(N.shape, int))
        two = (np.asarray(crops) > 1) & farm
        ease = np.where(two, TWO_CROPS, 1.)
        for name, where, gain, planet, how in gains:
            more = np.where(where, more * gain, more)
            told = self._told(state, i, name, where & (N > 0), told,
                              f"People {i + 1} are fed better where they hold {name}", how,
                              cause(f"about {gain - 1:.0%} more food where they hold it", gain - 1, 0, "fact", "helped", {"planet": planet}))
        told = self._told(state, i, "two crops", two & (N > 0), told,
                          f"People {i + 1} lose less to drought with a second crop",
                          "when one crop fails in a dry year the other often does not",
                          cause(f"about {1 - TWO_CROPS:.0%} less of the harvest lost in a drought", 1 - TWO_CROPS, 0, "fact",
                                "helped", {"planet": "food"}))
        mig = next((m for m in state.engine.modules if m.name == "migration"), None)
        if mig is not None and state.get("bodies") is not None:
            import migration
            bodies = np.asarray(state["bodies"])
            for trait, worst in UNSUITED:
                t = migration.TRAITS.index(trait)
                short = np.clip(mig.targets[i][t] - bodies[t, i], 0, 1)
                more = more * (1 - worst * short)
                told = self._told(state, i, trait, (short > .5) & (N > 0), told,
                                  f"People {i + 1} are held back by {trait} they are not yet used to",
                                  "a body new to it does less work and raises fewer children",
                                  cause(f"up to {worst:.0%} less food won there until their bodies suit it", worst, 0, "fact",
                                        "held back", {"planet": "body"}))
        return more, ease, told

    def _told(self, state, i, what, where, told, title, rule, because):
        """Note the first time something brought (or a body) matters for a kind."""
        key = f"brought:{i}:{what}"
        if key in (told if told is not None else state["landed"]) or not where.any():
            return told
        told = dict(told if told is not None else state["landed"])
        told[key] = state.year
        state.event(title, rule, [because], places=[str(int(np.flatnonzero(where)[0]))])
        return told

    def _adrift(self, state, i, cap, N, b, source):
        """A few carried off on the sea's current who lived (ways.py) begin again where they came ashore."""
        if cap["where"] != "land":
            return
        unit, gather, done = cap["unit"], np.asarray(cap["gather"]).ravel(), None
        for key, x in state["drifted"].items():
            mark = f"adrift:{i}:{key}"
            a, c = map(int, key.split(">"))
            if mark in (done or state["landed"]) or N[a] < 8 * BAND * unit or N[c] > 0 or gather[c] < BAND * unit:
                continue
            party = min(3 * BAND * unit, gather[c])
            N[a] -= party
            N[c] += party
            b[c] = b[a]
            sourced(source, a, c, party)
            done = dict(done or state["landed"])
            done[mark] = state.year
        if done:
            state["landed"] = done

    def ways(self, state, i):
        if i not in self.moves:
            self.moves[i] = _ways(state["planet"], self.kinds[i], self.cap[i], self.near[i])
        return self.moves[i]

    def home(self, state, i, c):
        """home_range of kind i at cell c, kept."""
        if (i, c) not in self.ranges:
            self.ranges[i, c] = home_range(self.ways(state, i), self.cap[i], c)
        return self.ranges[i, c]

    def _within(self, state, i, at):
        """(the cells within reach of every cell asked so far, a row each, nearest first, padded with the number of
        cells; what those of the cells `at` feed)."""
        ways, cap = self.ways(state, i), self.cap[i]
        n = cap["gather"].size
        key = (cap["where"], self.kinds[i].get("movement") == "fly", ways[1], (np.asarray(cap["temp"]) > 0).tobytes())
        known, table = self.reached.get(key) or (np.zeros(n, bool), np.full((n, 1), n))
        for c in at[~known[at]].tolist():
            cells = _reach(ways, c)
            if len(cells) > table.shape[1]:
                table = np.pad(table, ((0, 0), (0, len(cells) - table.shape[1])), constant_values=n)
            table[c, :len(cells)] = cells
            known[c] = True
        self.reached[key] = known, table
        fed = self.fed.setdefault(i, np.full(n, np.nan))
        new = at[np.isnan(fed[at])]
        fed[new] = np.append(cap["gather"], 0.)[table[new]].sum(1)
        return table, fed[at]

    def _learn(self, state, i, cap, N, mode, farmers, herders, src, dst, km_cell, draws, years):
        h, w = N.shape
        first_fields = fields(cap, FIRST_FIELDS)      # what a beginner gets, not what the land could give in the end
        for value, key, known, draw in ((2, "farm", farmers, draws[2]), (1, "herd", herders, draws[3])):
            could = first_fields if key == "farm" else cap[key]
            better = (could > 1.3 * cap["gather"]) & (N > .3 * cap["gather"]) & (N > 0) & (mode < value)
            if not better.any():
                continue
            met = (np.bincount(dst, known[src], h * w) > 0).reshape(h, w) | known.reshape(h, w)
            alone = years / state.setting("invent_years")
            if cap["where"] == "water":
                # a sea has few cells that can be tended but many live on each, and the more there are the sooner one of
                # them finds out how (Kremer 1993, QJE 108:681). Land keeps the rate its histories were made with.
                alone = alone * np.maximum(N / (FOUND * cap["unit"]), 1)
            took = better & (draw < np.where(met, SPREAD * years / km_cell, alone))
            if not took.any():
                continue
            first = not (mode == value).any()
            mode[took] = value
            if first:
                c = int(np.flatnonzero(took.ravel())[0])
                what = ("beds" if cap["where"] == "water" else "crops") if value == 2 else "animals"
                state.event(
                    f"People {i + 1} {'learned' if met.flat[c] else 'began'} to {doing(value, cap['where'])}",
                    f"suitable {what} and more people than gathering feeds well",
                    [cause(f"people the cell could feed by " + (f"{DOING[value]}ing" if cap["where"] != "water" else
                                                                 ("herding fish" if value == 1 else "tending beds")), could.flat[c], cap["gather"].flat[c],
                           "people", "required"),
                     cause("people there already", N.flat[c], .3 * cap["gather"].flat[c], "people", "required",
                           {"planet": "food"})], places=[str(c)])

    def _tend(self, state, i, cap, N, mode, crop, seeds, src, dst, km_cell, draws, years):
        """Sowing and reaping turns wild plants into crops; next to people who have crops, seed is passed on."""
        sown = (mode == 2) & (N > 0) & (crop < 1)
        if not sown.any():
            return
        beds = cap["where"] == "water"
        span = state.setting("domestication_years") * (BEDS if beds else 1)
        was = crop.max()
        grown = crop + (years * cap["plants"] / span if span > 0 else 1.)
        near = seeds.copy()
        has = seeds[src] > 0                                # few links start where seed is, early on
        np.maximum.at(near, dst[has], seeds[src[has]])
        given = draws[2] < SPREAD * years / km_cell        # a draw _learn does not use for cells that already farm
        crop[:] = np.where(sown, np.minimum(np.maximum(grown, np.where(given, near.reshape(crop.shape), 0)), 1), crop)
        if was < 1 <= crop.max():
            c = int(np.flatnonzero(crop.ravel() >= 1)[0])
            state.event(f"People {i + 1} have their first {'full beds' if beds else 'crops'}",
                        "wild shellfish and weed tended long enough give far more" if beds else
                        "wild plants sown and reaped long enough become crops",
                        [cause("years of tending that takes", span / max(cap["plants"].flat[c], 1e-9), 0, "years",
                               "required", {"setting": "population.domestication_years"})], places=[str(c)])

    def _split(self, state, i, b, flat, links):
        """Groups that have been out of touch for long become groups of their own."""
        label = _groups_of(flat > 0, links)
        apart = state["apart"][i].ravel()
        together = np.zeros(flat.size, bool)
        groups = state["groups"]
        for n in np.unique(b[b > 0]):
            mine = b == n
            parts = np.unique(label[mine])
            if len(parts) == 1:
                together |= mine
                continue
            sizes = [flat[mine & (label == p)].sum() for p in parts]
            main = parts[int(np.argmax(sizes))]
            together |= mine & (label == main)
            for part in parts:
                cells = mine & (label == part)
                if part == main:
                    continue
                apart[cells] += 100
                if apart[cells].max() < state.setting("split_years"):
                    continue
                m = max(v["n"] for v in groups.values()) + 1
                b[cells], apart[cells] = m, 0
                old = next((v for v in groups.values() if v["n"] == n), None)
                groups[f"people_{m}"] = {"name": f"People {m}", "n": m, "kind": i, "species": self.kinds[i]["name"],
                                         "born": state.year, "from": old and f"people_{old['n']}", "total": 0.,
                                         "body": old and old["body"],
                                         "note": None, "start": "Split off after long out of touch."}
                state.event(f"People {m} became a group of their own", "out of touch for long",
                            [cause("years without contact", state.setting("split_years"), state.setting("split_years"),
                                   "years", "required", {"setting": "population.split_years"})],
                            places=[str(int(np.flatnonzero(cells)[0]))])
        apart[together] = 0


# -- the ways people took ---------------------------------------------------------------------------------------------
# Only with "migration.on": it reads the history and writes its own record, so it changes no number.
PATH_CELLS = 14             # a way goes this far back, then on to the next stretch already told of
HOW = {"drift": "adrift", "sea": "by canoe", "swim": "swimming", "fly": "flying", "bridge": "on foot over a land bridge",
       "herds": "with herds", "river": "along a river", "passes": "over a mountain pass", "tide": "on foot between tides",
       "dry_sea": "over a dry sea floor", "crust": "over crusted lava", "twilight": "along the twilight ring",
       "glide": "gliding", "float": "drifting on the wind", "under_ice": "under the ice", "desert": "from water to water",
       "snow": "over the snow", "ice": "over the winter ice", "foot": "on foot"}


def way_names(where):
    """The ways of ways.py that add to where kinds of a medium can go."""
    return {"land": OVER[:-1], "water": ("under_ice",), "air": ("float", "glide")}[where]


class Paths(Module):
    """How each people reached each stretch of country first: now["paths"][id] = {"kind", "group", "year", "cells"
    (oldest first), "how", "after" (the way before it, or None), "why" [causes], "brought" [words], "people"}. The user
    edits, adds and removes them with eng.edit(year, "paths", id, record or None)."""
    name = "paths"
    needs = ("environment", "transport", "population")
    step_years = 50
    reads = Population.reads + ("people", "band", "farming", "reach", "yards", "shock", "shock_year", "came_from")
    uses = ("carried", "items", "moves", "travel", "drifted")
    writes = ("paths", "trod")
    shares = ("paths",)             # a way once written is never changed in place

    def start(self, state, rng):
        g = state["grid"]
        h, w = g["h"], g["w"]
        self.n = n = h * w
        picked = state.engine.world.data["settings"].get("population.peoples") or []
        self.kinds = [dict(x["kind"]) for x in picked] or [dict(HUMAN)]
        self.cap = [capacity(state, k) for k in self.kinds]
        land = np.asarray(state["land"], bool).ravel()
        walk = _walking(state["links"], n)
        mass_ = _groups_of(np.asarray(state["walkable"], bool).ravel(), walk)
        side = max(h // 6, 2)                                   # a stretch of country: a sixth of the way pole to pole
        row, col = np.divmod(np.arange(n), w)
        self.mass, self.firm = mass_, np.asarray(state["walkable"], bool).ravel()
        self.region = [f"{m}:{a}:{b}" for m, a, b in zip(mass_.tolist(), (row // side).tolist(), (col // side).tolist())]
        self.land = land
        self.river = np.asarray(state["river_flow"], float).ravel() >= 150
        k = len(state["people"])
        lived = (np.asarray(state["people"]) > 0).reshape(k, n)
        state["paths"] = {}
        # per kind and cell: 1 once lived in; "found": the stretches reached (Population keeps where each came from)
        state["trod"] = {"lived": lived.copy(),
                         "found": {f"{i}:{self.region[c]}": "" for i in range(k) for c in np.flatnonzero(lived[i]).tolist()}}

    def step(self, state, years, rng):
        people = np.asarray(state["people"])
        k = len(people)
        if not k:
            return
        trod = state["trod"]
        lived, found = np.array(trod["lived"]), dict(trod["found"])
        source = np.asarray(state["came_from"])
        paths = state["paths"]
        for i in range(k):
            N, came = people[i].ravel(), source[i]
            new = np.flatnonzero((N > 0) & ~lived[i])
            if not len(new):
                continue
            lived[i][new] = True
            ways_ = self._links(state, i)
            depth = {}

            def steps(c):
                """How many moves cell c is from where its people began."""
                chain = []
                while c not in depth and came[c] >= 0:
                    chain.append(c)
                    c = int(came[c])
                d = depth.setdefault(c, 0)
                for x in reversed(chain):
                    depth[x] = d = d + 1
                return d

            for c in sorted(new.tolist(), key=lambda c: (steps(c), c)):     # earlier stretches first, to hang on
                key = f"{i}:{self.region[c]}"
                if came[c] < 0:
                    found.setdefault(key, "")           # a home
                    continue
                if key in found or medium(self.kinds[i]) == "land" and not self.firm[c]:
                    continue
                pid = f"path_{i}_{c}"
                way = [c]
                ends = {p["cells"][-1]: q for q, p in paths.items() if p["kind"] == i}
                # back to the end of an earlier way or to home; a long one stops only in a stretch already told of
                while came[way[-1]] >= 0 and (len(way) < PATH_CELLS or f"{i}:{self.region[way[-1]]}" not in found):
                    way.append(int(came[way[-1]]))
                    if way[-1] in ends:
                        break
                way = way[::-1]
                found[key] = pid
                after = ends.get(way[0]) or found.get(f"{i}:{self.region[way[0]]}") or None
                if pid not in paths:
                    paths[pid] = self._record(state, i, way, after, float(N[c]), ways_)
        state["paths"] = paths
        state["trod"] = {"lived": lived, "found": found}

    def _links(self, state, i):
        """[(how, src, dst, days)] of everything kind i can travel by now; the plainest first."""
        links, where = state["links"], medium(self.kinds[i])
        out = []
        if where == "land":
            raw = state.run.state.get("links", state.engine.fixed.get("links"))     # fixed unless ice moves it
            if getattr(self, "walked", (None,))[0] is not raw:
                self.walked = raw, _walking(raw, self.n)
            walk = self.walked[1]
            out.append(("foot", walk["src"], walk["dst"], walk["days"]))
            sea, use = links["sea"], open_sea(links, state["reach"][i])
            out.append(("sea", np.asarray(sea["src"])[use], np.asarray(sea["dst"])[use], np.asarray(sea["days"])[use]))
        else:
            v = links[where]
            out.append(("fly" if where == "air" else "swim", v["src"], v["dst"], v["days"]))
        travel = state.get("travel") or {}
        for name in ("herds", "desert", "snow", *way_names(where)):
            e = travel.get(name)
            if e is not None and len(e["src"]):
                out.append((name, e["src"], e["dst"], e["days"]))
        return out

    def _crossing(self, state, i, pairs):
        """(how, the widest sea leg) among steps nobody can walk, or None. A sea link also joins cells with ground
        between them: it is a crossing only to another land."""
        sea = state["links"]["sea"]
        code = np.asarray(sea["src"], np.int64) * self.n + np.asarray(sea["dst"])
        boat, ice = [], False
        for a, b in pairs:
            at = np.flatnonzero(code == a * self.n + b)
            if not len(at) or self.mass[a] == self.mass[b]:
                continue
            reach = float(np.asarray(state["reach"])[i].ravel()[a])
            # two cells can be joined over more than one water: they went by the narrowest their boats make
            km = [float(sea["km"][e]) for e in at if sea["km"][e] <= reach * float(sea["easy"][e])]
            if not km:
                ice = ice or bool(np.asarray(sea["iced"])[at].any())
            elif min(km) > 0:                           # 0 km: no water between them
                boat.append((min(km), reach, bool(np.asarray(state["yards"])[i].ravel()[a])))
        if boat:
            return HOW["sea"], max(boat)
        return (HOW["ice"], None) if ice else None

    def _how(self, state, i, way, ways_):
        """(the word for how the way was gone: the rarest thing that any of its steps needed; for a sea crossing the
        widest one, (km, km their boats cross on a calm sea from that shore), else None)."""
        pairs = list(zip(way, way[1:]))
        drifted = state.get("drifted") or {}
        if any(f"{a}>{b}" in drifted for a, b in pairs):
            return HOW["drift"], None
        by = {}
        for name, src, dst, _ in ways_:
            src, dst = np.asarray(src), np.asarray(dst)
            near = _isin(src, way)
            codes = set((src[near].astype(np.int64) * self.n + dst[near]).tolist())
            by[name] = [a * self.n + b in codes for a, b in pairs]
        foot = by.get("foot")
        if foot is not None:
            for name in ("passes", "tide", "crust", "twilight", "dry_sea", "glide", "float"):
                if any(x and not f for x, f in zip(by.get(name, ()), foot)):
                    return HOW[name], None
            leg = self._crossing(state, i, [p for p, f in zip(pairs, foot) if not f])
            if leg:
                return leg
        for name in ("swim", "fly"):
            if name in by:
                return HOW[name], None
        firm = [c for c in way if self.firm[c]]
        if any(not self.land[c] for c in way) and len({int(self.mass[c]) for c in firm}) > 1:
            return HOW["bridge"], None
        farming = np.asarray(state["farming"])[i].ravel()
        if farming[way[0]] == 1:
            return HOW["herds"], None
        if sum(bool(self.river[a] and self.river[b]) for a, b in pairs) * 2 > len(pairs):
            return HOW["river"], None
        for name in ("desert", "snow"):
            if by.get(name) and sum(by[name]) * 2 > len(pairs):
                return HOW[name], None
        return HOW["foot"], None

    def _record(self, state, i, way, after, heads_, ways_):
        start, (how, leg) = way[0], self._how(state, i, way, ways_)
        N = np.asarray(state["people"])[i].ravel()
        band = int(np.asarray(state["band"])[i].ravel()[way[-1]]) or i + 1
        cap = self.cap[i]
        mode = int(np.asarray(state["farming"])[i].ravel()[start])
        K = 0. if cap["reason"] else float(np.asarray(
            cap["farm"] * FIRST_FIELDS if mode == 2 else np.maximum(cap["herd"], cap["gather"]) if mode else cap["gather"]
        ).ravel()[start])
        why = []

        def because(text, value, planet, role="helped"):
            why.append(cause(text, value, 0, "fact", role, {"planet": planet}))

        if K > 0 and N[start] >= .4 * K:        # as Population: the crowded leave from this share on
            full = N[start] / K
            because("home was crowded: " + (f"{full:.0%} of the people its land could feed lived there" if full < 2 else
                    "far more lived there than its land could feed"), full, "food", "required")
        shock = int(np.asarray(state["shock"])[i].ravel()[start])
        when = int(np.asarray(state["shock_year"])[i].ravel()[start])
        if shock and state.year - when <= 200:
            because(f"{SHOCKS[shock]} struck home in year {when:,}", state.year - when, "climate")
        if not self.land[way].all():
            because("the sea was lower, so there was dry ground where there is water today", 1, "ice")
        for m in (state.get("moves") or {}).values():
            if m.get("kind") == i and m.get("from") == start and "shares" in m:
                top = sorted(m["shares"].items(), key=lambda x: -x[1])[:3]
                for name, v in top:
                    because(f"{name}: about {v:.0%} of why people there moved", v, "people")
                break
        others = np.asarray(state["people"]).sum(0).ravel()[start] - N[start]
        if others > 0:
            because("another kind of people lived at home too", others, "people")
        because("none of their kind lived where the way ends, so there was room", 0, "land")
        brought = [{0: "how to live on wild food", 1: "herding", 2: "farming"}[mode]]
        items, carried = state.get("items") or {}, state.get("carried")
        if carried is not None:
            brought += [x["name"] for n, x in enumerate(items.values()) if np.asarray(carried[n]).ravel()[start]]
        if leg:             # the boats of the shore they set out from, and what carried them farther than those alone
            km, reach, built = leg
            brought.append(f"boats that cross about {reach:,.0f} km" if km <= reach else
                           f"boats that crossed {km:.0f} km here with the winds ({reach:.0f} km on a calm sea)")
            brought.append("boat builders fed by settled farmers" if built else "rafts and canoes learned by practice")
        return {"kind": i, "group": f"people_{band}", "year": state.year, "cells": way, "how": how, "after": after,
                "why": why, "brought": brought, "people": round(heads_)}


# -- ice ages ---------------------------------------------------------------------------------------------------------
# Used only with iceage.py switched on; without it none of this runs and histories are what they were. The sea's level and
# the ice come from IceAge every 100 years; the ways between cells, the ground and its food are made again from them.
ICY = ("ice", "ice_walk", "ice_sheet", "ice_food", "ice_farm", "ice_sea_ice", "ice_ways", "ice_warming")
BRIDGE = 5.             # m: the sea this much lower than today before a walk counts as one over a bridge
SPOKEN = 4              # cells: smaller lands are reached without an event


def _beside(a, wrap):
    """Whether any of the eight cells round each cell is True."""
    return np.logical_or.reduce([_near(a, dy, dx, wrap, False) for dy in (-1, 0, 1) for dx in (-1, 0, 1) if dy or dx])


class IceTransport(Transport):
    """Transport again whenever the sea or the ice moved: dry sea floor is walked, straits narrow or widen, ice sheets
    are passed only along their shore."""
    needs = ("environment", "ice")
    step_years = 100
    reads = Transport.reads + ICY + ("coldest", "warmest")
    shares = ("links",)

    def __init__(self, ice):
        self.ice, self.built = ice, {}

    def start(self, state, rng):
        self._set(state)

    def step(self, state, years, rng):
        self._set(state)

    def _set(self, state):
        g, shelf = state["grid"], self.ice.shelf
        sea = state["ice"]["now"]["sea_level"]
        was, now = shelf.dry(0.), shelf.dry(sea)
        walk0 = np.asarray(state["walkable"], bool)
        ground = (walk0 & ((now > .03) | (was <= .03))) | (now >= .4)          # as IceAge takes it
        sheet = np.asarray(state["ice_sheet"], bool)
        walk = np.asarray(state["ice_walk"], bool)
        # assumption: where ice sheets reach the sea, a strip of shore can still be walked and paddled along
        # only a cell with water in it has a shore: the middle of an ice sheet has nothing to eat, so nobody crosses it
        shore = ground & sheet & ~walk & (now <= .97) & _beside(~ground, g["wrap"])
        frozen = np.asarray(state["ice_sea_ice"], bool)
        from iceage import open_share
        solid = ~ground & (open_share(state) <= 0)             # sea that never thaws: no boat gets through
        ways = state["ice_ways"]["now"]
        joined, cut = [list(p) for p in ways["joined"]], [list(p) for p in ways["cut"]]
        level = int(round(sea / 40.)) * 40                     # island chains are measured again every 40 m
        key = hashlib.sha1(b"".join([np.packbits(walk | shore).tobytes(), np.packbits(shore).tobytes(),
                                     np.packbits(frozen).tobytes(), np.packbits(solid).tobytes(), repr((level, joined, cut)).encode()])).hexdigest()
        if key not in self.built:
            if len(self.built) > 8:
                self.built.pop(next(iter(self.built)))
            self.built[key] = self._links(state, level, walk | shore, shore, ground, frozen, solid, joined, cut)
        state["links"] = dict(self.built[key], key=key)

    def _links(self, state, level, walk, shore, ground, frozen, solid, joined, cut):
        g = state["grid"]
        h, w = g["h"], g["w"]
        grid = dict(g)
        if level and self.ice.scene:
            dry = np.asarray(state["walkable"], bool) | (self.ice.shelf.dry(level) >= .4)
            grid["hops"] = self.ice.shelf.hops(level, self.ice.scene[0], self.ice.scene[1], g, dry)
        pace = np.array(state["pace"], float)
        pace[walk & ~np.isfinite(pace)] = 1.                    # dry sea floor is flat, easy ground
        pace[shore] = 2.

        class Moment(dict):
            setting = staticmethod(state.setting)
            engine = state.engine
        made = Moment(grid=grid, planet=state["planet"], land=np.asarray(state["land"], bool) | ground,
                      elevation=state["elevation"], walkable=walk, pace=pace, sea_ice=state["sea_ice"])
        Transport.start(self, made, None)
        links, cells = made["links"], h * w
        of = lambda pairs: np.array([a * cells + b for p in pairs for a, b in (p, p[::-1])], int)
        open_, shut = of([p for p in joined if walk.flat[p[0]] and walk.flat[p[1]]]), of(cut)
        sea = links["sea"]
        keep = ~_isin(sea["src"] * cells + sea["dst"], open_)
        links["sea"] = sea = {k: (v[keep] if isinstance(v, np.ndarray) else v) for k, v in sea.items()}
        a, b = np.divmod(sea["src"], w), np.divmod(sea["dst"], w)
        step = (b[1] - a[1] + w // 2) % w - w // 2 if g["wrap"] else b[1] - a[1]
        mid = (a[0] + b[0]) // 2 * w + (a[1] + step // 2) % w
        short = sea["km"] <= float(state.setting("ice_km"))
        sea["iced"] = sea["iced"] | (frozen.ravel()[mid] & short)
        keep = short | ~solid.ravel()[mid]     # wider than ice can be walked, and never open: nobody gets over
        shut_water = sea["src"][~keep] * cells + sea["dst"][~keep]
        links["sea"] = sea = {k: (v[keep] if isinstance(v, np.ndarray) else v) for k, v in sea.items()}
        land = links["land"]
        step_ = land["src"] * cells + land["dst"]
        keep = ~((land["sea"] == 0) & _isin(step_, shut)) & ~_isin(step_, open_)
        src, dst = np.divmod(open_, cells)
        ay, ax, by, bx = src // w, src % w, dst // w, dst % w
        dx = np.abs(ax - bx)
        dx = np.minimum(dx, w - dx) if g["wrap"] else dx
        km_x = np.asarray(g["km_x"], float)
        km = np.hypot(dx * (km_x[ay] + km_x[by]) / 2, (ay - by) * np.broadcast_to(np.asarray(g["km_y"], float), (h,))[ay])
        more = {"src": src, "dst": dst, "days": km * (pace.ravel()[src] + pace.ravel()[dst]) / 2 / KM_DAY,
                "sea": np.zeros(len(src), int)}
        links["land"] = {k: np.concatenate([land[k][keep], more[k]]) for k in land}
        # a jump of a few cells is a way over water: ice-covered ground between two places is not water to paddle
        iced_over = (ground & ~walk).ravel()
        hops = [x[0] * cells + x[1] for x in _hops(grid, state.engine.world.data["settings"].get("travel.on"))]
        for k in ("sea", "land"):
            src, dst = links[k]["src"], links[k]["dst"]
            (ay, ax), (by, bx) = np.divmod(src, w), np.divmod(dst, w)
            dy, dx = by - ay, (bx - ax + w // 2) % w - w // 2 if g["wrap"] else bx - ax
            n = np.maximum(np.abs(dy), np.abs(dx))
            over = np.zeros(len(src), bool)
            for m in range(2, 5):
                for s in range(1, m):
                    mid = (ay + np.rint(dy * s / m).astype(int)) * w + (ax + np.rint(dx * s / m).astype(int)) % w
                    over |= (n == m) & iced_over[np.clip(mid, 0, cells - 1)]
            over &= ~_isin(src * cells + dst, hops)      # island chains are measured over real water
            links[k] = {name: (v[~over] if isinstance(v, np.ndarray) else v) for name, v in links[k].items()}
        land = links["land"]
        keep = ~((land["sea"] == 1) & _isin(land["src"] * cells + land["dst"], shut_water))
        links["land"] = {k: v[keep] for k, v in land.items()}
        links["ground"], links["shore"] = walk, shore
        return links


class IcePopulation(Population):
    """Population on ground that moves: people walk onto dry sea floor, are pushed out by ice and water, and remember
    how their forebears came."""
    reads = Population.reads + ICY + ("pace", "sea_ice")
    # came: the land of today their forebears last stood on; walked: the sea (m) when they walked over to this one;
    # shored: their way led along the shore past the ice
    writes = Population.writes + ("came", "walked", "shored")

    def __init__(self, ice):
        self.ice = ice

    def _learn(self, state, *args):
        if state["ice"]["now"]["steady"] >= .5:      # no one lives by sowing while most harvests fail (iceage.FLICKER)
            super()._learn(state, *args)

    def start(self, state, rng):
        g = state["grid"]
        today = {k: state[k] for k in Transport.reads if k != "links"}
        walk = np.asarray(today["walkable"], bool).ravel()
        self.today = _groups_of(walk, _walking(_links(today), g["h"] * g["w"]))
        self.walk0 = walk
        self.area = np.bincount(self.today[walk], (np.asarray(g["km_x"])[:, None] * np.ones((1, g["w"]))
                                                   * np.asarray(g["km_y"], float).reshape(-1, 1)).ravel()[walk], walk.size)
        self.count = np.bincount(self.today[walk], None, walk.size)
        self.base = None
        super().start(state, rng)
        self._ground(state)
        self._push(state, tell=False)
        people = np.asarray(state["people"])
        state["came"] = np.where(people > 0, self.today.reshape(people.shape[1:]), -1)
        state["walked"] = np.zeros(people.shape, np.float32)
        state["shored"] = np.zeros(people.shape, bool)

    def _ground(self, state):
        """Once: what each kind can live on as the ground is in the first year."""
        if self.base is not None:
            return
        self.base, self.seen = self.cap, None
        self.boats0 = np.array(state["reach"])          # bands roam with the boats they began with
        land = np.asarray(state["land"], bool)
        self.fill = [None if c["reason"] else self._spread(state, c, land) for c in self.base]
        self.follow(state)

    def _first(self, state, i, suggested):
        """A place picked on today's coasts may be dry sea floor or under ice now."""
        self._ground(state)
        return self._again(state, i, suggested)

    def _spread(self, state, cap, land):
        """Food on a square km of land, carried out over the sea floor beside it: what dry shelf grows like."""
        wrap, out = state["grid"]["wrap"], {}
        for k in ("gather", "herd", "farm", "plain"):
            v, known = np.where(land, cap[k] / cap["area"], 0.), land.copy()
            for _ in range(12):
                total = sum(_near(np.where(known, v, 0.), dy, dx, wrap, 0.) for dy in (-1, 0, 1) for dx in (-1, 0, 1))
                n = sum(_near(known * 1., dy, dx, wrap, 0.) for dy in (-1, 0, 1) for dx in (-1, 0, 1))
                new = ~known & (n > 0)
                v = np.where(new, total / np.maximum(n, 1), v)
                known = known | new
            out[k] = v
        return out

    def _cap(self, state, i):
        cap, fill = self.base[i], self.fill[i]
        if cap["reason"]:
            return cap
        links, shelf = state["links"], self.ice.shelf
        ground, shore = links["ground"], links["shore"]
        land = np.asarray(state["land"], bool)
        food, farm = np.asarray(state["ice_food"], float), np.asarray(state["ice_farm"], float)
        out = dict(cap)
        if cap["where"] != "land":                       # the sea is smaller while its floor is dry
            keep = food if cap["where"] == "air" else food * ~(ground & ~land)
            for k in ("gather", "herd", "farm", "plain"):
                out[k] = cap[k] * keep
            out["home"] = cap["home"] & ~(ground & ~land) if cap["where"] == "water" else cap["home"]
            return out
        was, now = shelf.dry(0.), shelf.dry(state["ice"]["now"]["sea_level"])
        grown = np.where(was > .03, np.clip(now / np.maximum(was, .03), 0, 1.5), 1.)
        new = ground & ~land
        for k in ("gather", "herd", "farm", "plain"):
            v = np.where(new, fill[k] * cap["area"] * np.maximum(now, .4), cap[k] * grown)
            out[k] = v * (food if k == "gather" else farm) * ground
        # under the ice by the sea only the sea feeds: seals, fish, shellfish
        fish = np.asarray(state["resources"].get("fish", np.zeros(land.shape)), float)
        from iceage import open_share
        water = np.clip(1 - now, 0, 1) * open_share(state)      # only the water in the cell, and only while it is open
        out["gather"] = np.where(shore, np.maximum(FISHING * fish / .35, SEA) * cap["area"] * water
                                 * cap["unit"] / cap["need"], out["gather"])
        out["home"] = ground
        out["temp"] = np.where(new | shore, 1., cap["temp"])
        return out

    def follow(self, state):
        """Take up the ground of the moment in `state`. Everything kept here is read off it."""
        key = state["links"]["key"], state["ice"]["now"]["volume"], state["ice"]["now"]["sea_level"]
        if key == self.seen:
            return
        self.seen = key
        g, links = state["grid"], state["links"]
        self.walk = _walking(links, g["w"] * g["h"])
        fish = np.asarray(state["resources"].get("fish", np.zeros((g["h"], g["w"]))), float)
        self.afloat = np.where(_shore({"grid": g, "walkable": links["ground"]}), np.where(fish > .1, 1., .6),
                               np.where(np.asarray(state["river_flow"], float) >= 150, .3, 0.))
        self.sight = _sight(state, links)
        self.cap = [self._cap(state, i) for i in range(len(self.kinds))]
        self.kept, self.moves, self.ranges, self.reached, self.fed = {}, {}, {}, {}, {}
        self.near = [dict(links, land=_with_sea(self.walk, links, open_sea(links, self.boats0[i])))
                     for i in range(len(self.kinds))]

    def _push(self, state, tell=True):
        """Those whose ground (or water) the sea or the ice took go to the nearest that is left, or die."""
        g = state["grid"]
        h, w = g["h"], g["w"]
        people, band = np.array(state["people"]), np.array(state["band"])
        sheet = np.asarray(state["ice_sheet"]).ravel()
        source = np.array(state["came_from"]) if self.follows else None
        for i, cap in enumerate(self.cap):
            if cap["reason"]:
                continue
            N, b = people[i].ravel(), band[i].ravel()
            ground, food = cap["home"].ravel(), cap["gather"].ravel()
            lost = np.flatnonzero((N > 0) & ~ground)
            if not len(lost):
                continue
            iced, total = float(N[lost][sheet[lost]].sum()), float(N[lost].sum())
            at = int(lost[N[lost].argmax()])
            passable = ground | (N > 0)          # ground left, or lived on until now: nothing is jumped over
            for c in lost.tolist():
                seen, edge = {c}, [c]
                for _ in range(3):                   # a retreat of up to three cells, a cell at a time
                    edge = sorted({j * w + k % w for y, x in (divmod(e, w) for e in edge)
                                   for j in range(max(y - 1, 0), min(y + 2, h)) for k in (x - 1, x, x + 1)
                                   if g["wrap"] or 0 <= k < w} - seen)
                    seen.update(edge)
                    near = np.array([e for e in edge if ground[e] and food[e] > 0], int)
                    edge = [e for e in edge if passable[e]]
                    if len(near):
                        N[near] += N[c] * food[near] / food[near].sum()
                        if source is not None:
                            if source[i][c] == -2:
                                source[i][c] = -1
                            sourced(source[i], np.full(len(near), c), near, N[c] * food[near])
                        b[near[b[near] == 0]] = b[c]
                        break
                N[c], b[c] = 0, 0
            key = f"pushed:{i}"
            if tell and total >= 100 * cap["unit"] and state.year - state["landed"].get(key, -10**9) >= 1000:
                state["landed"] = {**state["landed"], key: state.year}
                what = "were pushed out by the ice" if iced > total / 2 else \
                    "lost ground to the rising sea" if cap["where"] == "land" else "lost water as the sea fell"
                state.event(f"People {i + 1} {what}",
                            "ground under an ice sheet or the sea cannot be lived on" if cap["where"] == "land" else
                            "where the sea floor lies dry there is no water to live in",
                            [cause("people who had to move or die", total, 0, "people", "required", {"planet": "ice"}),
                             cause("sea level against today", state["ice"]["now"]["sea_level"], 0, "m", "helped",
                                   {"planet": "ice"})], places=[str(at)])
        state["people"], state["band"] = people, band
        if source is not None:
            state["came_from"] = source

    def step(self, state, years, rng):
        self.follow(state)
        before = np.asarray(state["people"]) > 0
        heads_ = np.array(state["people"])
        self._push(state)
        super().step(state, years, rng)
        self._trace(state, before, heads_)

    def _trace(self, state, before, heads_):
        """Hand down where newcomers' forebears came from, and tell of the first walk onto each land."""
        people = np.asarray(state["people"])
        sea = state["ice"]["now"]["sea_level"]
        came, walked, shored = (np.array(state[k]) for k in ("came", "walked", "shored"))
        shore, mass = state["links"]["shore"].ravel(), self.today
        landed = None
        for i in range(len(people)):
            new = (people[i].ravel() > 0) & ~before[i].ravel()
            if not new.any():
                continue
            links, old, N = self._open(state, i)[1], before[i].ravel(), heads_[i].ravel()
            src, dst, wet = links["src"], links["dst"], np.asarray(links["sea"])
            edge = np.flatnonzero(old[src] & new[dst])
            edge = edge[np.lexsort((N[src[edge]], -wet[edge]))]        # the last one written wins: on foot, most people
            a, b = src[edge], dst[edge]
            c, v, s = came[i].ravel(), walked[i].ravel(), shored[i].ravel()
            foot = np.zeros(new.size, bool)
            c[b], v[b], s[b], foot[b] = c[a], v[a], s[a] | shore[b], wet[edge] == 0
            over = new & self.walk0 & (c >= 0) & (c != mass)
            for x in np.flatnonzero(over & foot).tolist():
                m, home = int(mass[x]), int(c[x])
                if sea > -BRIDGE and not s[x] or self.count[m] < SPOKEN:
                    continue
                v[x] = min(sea, 0.)
                key = f"walk:{i}:{m}"
                if key in (landed if landed is not None else state["landed"]) or self.count[home] < SPOKEN:
                    continue
                landed = dict(landed if landed is not None else state["landed"])
                landed[key] = landed[f"{i}:{m}"] = state.year
                how = "along the shore past the ice" if s[x] else "over a land bridge"
                state.event(f"People {i + 1} walked {how} to {_about(self.area[m])} km² of land",
                            "dry sea floor and open shore let people walk where there is sea today",
                            [cause("sea level against today", sea, 0, "m", "required", {"planet": "ice"}),
                             cause("ice locked on land, against the glacial maximum",
                                   100 * state["ice"]["now"]["volume"], 0, "%", "helped", {"planet": "ice"}),
                             cause("km² of land they came from", self.area[home], 0, "places", "helped", {"planet": "land"})],
                            places=[str(x)])
            c[over | (new & self.walk0)] = mass[over | (new & self.walk0)]
            c[new & (c < 0)] = mass[new & (c < 0)]
        state["came"], state["walked"], state["shored"] = came, walked, shored
        if landed is not None:
            state["landed"] = landed


# -- the full-size maps ---------------------------------------------------------------------------------------------
def _pixels(world, g):
    """(cell of every full-size pixel, lat of every row, km a pixel is wide in every row, km high)."""
    H, W = world.land_hi.shape
    rows = (np.arange(H) + .5) / H
    cell = (np.arange(H) * g.h // H)[:, None] * g.w + (np.arange(W) * g.w // W)[None, :]
    wide = np.interp(rows * g.h - .5, np.arange(g.h), g.km_x) * g.w / W
    high = float(np.mean(g.km_y)) * g.h / H
    return cell, world.row_lat(rows), wide, high


def _near(a, dy, dx, wrap, fill):
    """a[y + dy, x + dx], `fill` beyond an edge."""
    out = np.roll(a, (-dy, -dx), (0, 1))
    if dy:
        out[slice(-dy, None) if dy > 0 else slice(None, -dy)] = fill
    if dx and not wrap:
        out[:, slice(-dx, None) if dx > 0 else slice(None, -dx)] = fill
    return out


def island_hops(world, sim, g):
    """Ways over water between walkable cells that the map's cells are too coarse to show: island chains, straits and
    necks of land. [[from, to, longest stretch of sea km, whole way km, 1 where that sea freezes in winter,
    then those three measured truly, for the ways of travel (see _hops); math.inf where one measure finds no way]]

    The first measure takes a cell as one point, so water inside a cell passed through is not counted. The true one
    takes each separate piece of land in a cell as its own stop, and goes from and to the piece that holds most of it."""
    from rivers import frozen_below, resize
    from rivers import resize
    H, W = world.land_hi.shape
    half = (max(4, H // 2), max(8, W // 2))
    share = resize(world.land_hi, *half)
    land = share >= .2
    if not land.any() or not g.t.wet:
        return []
    h, w = half
    rows = (np.arange(h) + .5) / h
    wide = np.interp(rows * g.h - .5, np.arange(g.h), g.km_x) * g.w / w
    high = float(np.mean(g.km_y)) * g.h / h
    cell = ((np.arange(h) * g.h // h)[:, None] * g.w + (np.arange(w) * g.w // w)[None, :]).ravel()
    yy, xx = np.mgrid[0:h, 0:w]
    seed = np.where(land, yy * w + xx, -1)

    def apart(a, b):                                # km between two pixels
        ay, ax, by, bx = a // w, a % w, b // w, b % w
        dx = np.abs(ax - bx)
        dx = np.minimum(dx, w - dx) if g.wrap else dx
        return np.hypot(dx * (wide[ay] + wide[by]) / 2, (ay - by) * high)

    here = yy * w + xx
    best = np.where(land, 0., np.inf)
    for step in (32, 16, 8, 4, 2, 1, 1):            # jump flooding: every pixel learns its nearest shore
        for dy in (-step, 0, step):
            for dx in (-step, 0, step):
                if dy or dx:
                    other = _near(seed, dy, dx, g.wrap, -1)
                    km = np.where(other >= 0, apart(here, np.maximum(other, 0)), np.inf)
                    closer = km < best
                    seed, best = np.where(closer, other, seed), np.where(closer, km, best)
    winter = resize(sim["T"].min(0), h, w, Image.Resampling.BILINEAR)
    freezes = frozen_below(world.planet["liquid"] if world.planet else "water") - 2
    walk = g.walkable.ravel()

    def shore_water(a, b):
        """km of water between the land in two pixels, on the full-size map: the pixels here are two of its own wide."""
        corners = [(i, j) for i in (0, 1) for j in (0, 1)]
        at = [[(np.minimum(2 * (p // w) + i, H - 1), np.minimum(2 * (p % w) + j, W - 1)) for i, j in corners]
              for p in (a, b)]
        wide_f, high_f = wide * w / W, high * h / H
        best = np.full(len(a), np.inf)
        for ay, ax in at[0]:
            for by, bx in at[1]:
                dx = np.abs(ax - bx)
                dx = np.minimum(dx, W - dx) if g.wrap else dx
                half_row = np.minimum(ay // 2, h - 1), np.minimum(by // 2, h - 1)
                km = np.hypot(dx * (wide_f[half_row[0]] + wide_f[half_row[1]]) / 2, (ay - by) * high_f)
                best = np.where(world.land_hi[ay, ax] & world.land_hi[by, bx], np.minimum(best, km), best)
        px = np.maximum(high_f, wide_f[a // w])
        return np.maximum(np.where(best < np.inf, best, apart(a, b)) - px, 0)

    def ways_over(node, ends, fine=False):
        """{(from cell, to cell): [longest sea km, whole km, iced]} over the stops `node` (of every pixel), between the
        stops in `ends`, and the pairs of cells whose land touches."""
        pairs = []
        for dy, dx in ((0, 1), (1, 0), (1, 1), (1, -1)):
            other = _near(seed, dy, dx, g.wrap, -1)
            ok = (seed >= 0) & (other >= 0)
            a, b = seed[ok], other[ok]
            use = node[a] != node[b]
            pairs.append(np.stack([a[use], b[use]], 1))
        a, b = np.concatenate(pairs).T
        km = apart(a, b)
        leg = np.maximum(km - 1.5 * np.maximum(high, wide[a // w]), 0)          # shores that touch are not apart
        if fine:
            leg = np.where(leg > 0, shore_water(a, b), 0)
        ax, bx = a % w, b % w
        mx = (ax + (((bx - ax + w // 2) % w - w // 2) if g.wrap else bx - ax) // 2) % w
        iced = winter[(a // w + b // w) // 2, mx] < freezes
        A, B = node[a], node[b]
        touch = {p for x, y in zip(cell[a][leg == 0].tolist(), cell[b][leg == 0].tolist()) for p in ((x, y), (y, x))}
        order = np.lexsort((leg, B, A))
        A, B, km, leg, iced = A[order], B[order], km[order], leg[order], iced[order]
        first = np.r_[True, (A[1:] != A[:-1]) | (B[1:] != B[:-1])] if len(A) else np.zeros(0, bool)
        graph = {}
        for i, j, k, l, c in zip(*(v[first].tolist() for v in (A, B, km, leg, iced))):
            graph.setdefault(i, {})[j] = graph.setdefault(j, {})[i] = (l, k, c)
        out = {}
        for start in graph:
            if start not in ends:
                continue
            seen, queue = set(), [(0., 0., 0, start)]   # longest stretch first, so islands are used when they help
            while queue:
                worst, total, ice, at = heapq.heappop(queue)
                if at in seen:
                    continue
                seen.add(at)
                if at != start and at in ends:
                    p, q = ends[start], ends[at]
                    dy, dx = abs(q // g.w - p // g.w), abs(q % g.w - p % g.w)
                    if not (worst == 0 and dy <= 1 and min(dx, g.w - dx) <= 1):
                        out[p, q] = [round(worst), round(total), ice]
                    continue
                for nxt, (l, k, c) in graph[at].items():
                    if nxt not in seen and l <= 2500 and total + k <= 5000:
                        # the way counts as iced only if every real stretch of sea on it freezes
                        frozen = int(c) if not worst else ice if not l else int(ice and c)
                        heapq.heappush(queue, (max(worst, l), total + k, frozen, nxt))
        return out, touch

    # the separate pieces of land inside each cell, and for each walkable cell the biggest one
    flat = land.ravel()
    links = []
    for dy, dx in ((0, 1), (1, 0), (1, 1), (1, -1)):
        other = _near(here, dy, dx, g.wrap, -1).ravel()
        ok = flat & (other >= 0)
        a, b = here.ravel()[ok], other[ok]
        use = flat[b] & (cell[a] == cell[b])
        links.append((a[use], b[use]))
    piece = _groups_of(flat, {k: np.concatenate([x[i] for x in links]) for i, k in enumerate(("src", "dst"))})
    size = np.bincount(piece[flat], minlength=flat.size)
    main = np.flatnonzero(size)
    main = main[np.lexsort((-size[main], cell[main]))]
    main = main[np.r_[True, cell[main][1:] != cell[main][:-1]]]

    old = ways_over(cell, {c: c for c in np.flatnonzero(walk).tolist()})[0]
    true, touch = ways_over(piece, {i: c for i, c in zip(main.tolist(), cell[main].tolist()) if walk[c]}, fine=True)
    for p, q in list(true):                     # neighbours whose land touches are walked, as before
        dy, dx = abs(q // g.w - p // g.w), abs(q % g.w - p % g.w)
        if (p, q) in touch and dy <= 1 and min(dx, g.w - dx) <= 1:
            del true[p, q]
    none = [math.inf] * 3
    return [[*k, *v, *true.get(k, none)] for k, v in old.items()] \
        + [[*k, *none, *v] for k, v in true.items() if k not in old]


def town_spots(world, sim, elev, flows, g, state):
    """The best real places to live inside every cell, read from the full-size maps:
    {"land": {cell: [[lat, lon, what is there, score]]}, "water": the same for life in the sea}."""
    from rivers import resize
    land = np.asarray(world.land_hi, bool)
    H, W = land.shape
    cell, lat, _, _ = _pixels(world, g)
    lon = ((np.arange(W) + .5) / W - .5) * world.lon_span
    around = lambda a, fill=False: [_near(a, dy, dx, world.wrap, fill) for dy in (-1, 0, 1) for dx in (-1, 0, 1) if dy or dx]
    beside = lambda a: np.logical_or.reduce(around(a))
    flow, mouth, meet = np.zeros((H, W)), np.zeros((H, W), bool), np.zeros((H, W), bool)
    for r in flows["rivers"]:
        if max(r["q"]) < 5:
            continue
        x, y, q = np.array(r["x"]) * W, np.array(r["y"]) * H, np.array(r["q"], float)
        t = np.linspace(0, len(x) - 1, 4 * len(x))
        i = np.arange(len(x))
        px = np.floor(np.interp(t, i, x)).astype(int) % W
        py = np.clip(np.interp(t, i, y).astype(int), 0, H - 1)
        ok = land[py, px]
        np.maximum.at(flow, (py[ok], px[ok]), np.interp(t, i, q)[ok])
        if ok.any():
            last = np.flatnonzero(ok)[-1]
            if r["end"] == "sea":
                mouth[py[last], px[last]] = True
            elif r["end"] == "river":
                meet[py[last], px[last]] = True
    e = np.where(land, elev, 0).astype(float)
    steep = np.maximum.reduce([np.abs(e - n) for n in around(e, 0.)])
    kinds = np.asarray(flows["map"])
    lake = (kinds == 5) | (kinds == 6)
    coast = land & beside(~land)
    enclosed = sum(_near(land, dy, dx, world.wrap, False) * 1. for dy in range(-3, 4) for dx in range(-3, 4)) / 49
    winter = resize(sim["T"].min(0), H, W, Image.Resampling.BILINEAR)
    harbour = coast & (enclosed > .55) & (winter > -8)
    shore = land & ~lake & beside(lake)
    bank = land & (flow > 0)
    ford = bank & (flow >= 20) & (flow < 200) & (steep < 60)
    big = ramp(np.log10(np.maximum(flow, 1)), .7, 3.5)
    food = resize(np.asarray(state["food"], float), H, W, Image.Resampling.BILINEAR)
    edge = land & (food > .2) & (steep < 40) & beside(steep > 90)
    dug = np.zeros((H, W))
    names = np.full((H, W), -1)
    deposits = [(d["size"], d["x"], d["y"], m["name"]) for m in state["materials"].values() for d in m.get("deposits", ())[:40]]
    labels = sorted({d[3] for d in deposits})
    for size, x, y, name in sorted(deposits, key=lambda d: d[0]):
        j, i = min(int(y * H), H - 1), int(x * W) % W
        dug[max(j - 1, 0):j + 2, max(i - 1, 0):i + 2] = size
        names[max(j - 1, 0):j + 2, max(i - 1, 0):i + 2] = labels.index(name)
    # a mountain top: far above the rest of its cell
    n = g.h * g.w
    mean = np.bincount(cell[land], e[land], n) / np.maximum(np.bincount(cell[land], None, n), 1)
    peak = land & (e - mean[cell] > 700) & (dug == 0)
    noise = np.random.default_rng(11).random((H, W))
    what = [(mouth, "at the mouth of a river, by the sea", .9), (meet, "where two rivers meet", .45),
            (harbour, "on a sheltered bay that makes a natural harbour", .5), (ford, "at a river crossing shallow enough to wade", .2),
            (bank & ~mouth & ~ford, "on a river bank", .15), (shore, "on a lake shore", .4),
            (edge, "where good flat farmland meets rougher ground", .2), (coast & ~harbour, "on the sea shore", .1)]
    score = sum(weight * mask for mask, _, weight in what) + .7 * big + .35 * dug - .5 * ramp(steep, 100, 600) \
        - 1.5 * peak + .08 * noise

    def best(ok, score, describe):
        at = np.flatnonzero(ok.ravel())
        order = at[np.lexsort((-score.ravel()[at], cell.ravel()[at]))]
        c = cell.ravel()[order]
        starts = np.flatnonzero(np.r_[True, c[1:] != c[:-1]]) if len(c) else []
        out = {}
        for s, e_ in zip(starts, list(starts[1:]) + [len(c)]):
            picked = []
            for p in order[s:min(e_, s + 60)].tolist():
                j, i = divmod(p, W)
                if all(abs(j - a) + abs(i - b) > 3 for a, b, _ in picked):
                    picked.append((j, i, p))
                    if len(picked) == 6:
                        break
            out[str(int(c[s]))] = [[round(float(lat[j]), 3), round(float(lon[i]), 3), describe(j, i),
                                    round(float(score[j, i]), 3)] for j, i, _ in picked]
        return out

    def on_land(j, i):
        said = [text for mask, text, _ in what if mask[j, i]][:2]
        if flow[j, i] > 0:
            said = [f"{t} carrying {flow[j, i]:,.0f} m³ a second" if "river" in t and "bank" in t else t for t in said]
        if names[j, i] >= 0:
            said.append(f"beside a deposit of {labels[names[j, i]].lower()}")
        return " and ".join(said) or ("on high ground" if peak[j, i] else "on open ground away from river and shore")

    sea = ~land
    shallows = sea & beside(land)
    offshore = sea & beside(beside(mouth))
    return {"land": best(land, score, on_land),
            "water": best(sea, .6 * shallows + .5 * offshore + .05 * noise, lambda j, i:
                          "off a river mouth, where food washes in" if offshore[j, i] else
                          "in shallow water by the shore" if shallows[j, i] else "in open water")}


APART = .6              # degrees of lat plus lon that two settlements keep between them
_BIN = .75              # degrees: wider than APART, so a place too close is in this bin or the next


class _Taken:
    """The places already settled, in bins, so a new one is only compared with those next to it."""

    def __init__(self):
        self.bins = {}

    def add(self, lat, lon):
        self.bins.setdefault((math.floor(lat / _BIN), math.floor(lon % 360 / _BIN)), []).append((lat, lon))

    def far(self, lat, lon):
        j, i, round_ = math.floor(lat / _BIN), math.floor(lon % 360 / _BIN), round(360 / _BIN)
        return all(abs(lat - a) + abs((lon - b + 180) % 360 - 180) > APART
                   for y in (j - 1, j, j + 1) for x in (i - 1, i, i + 1) for a, b in self.bins.get((y, x % round_), ()))


def _spot(g, c, where, taken):
    """(lat, lon, what is there) for a settlement in cell c, kept apart from the places already taken."""
    got = g.get("spots", {}).get("water" if where == "water" else "land", {}).get(str(c), ())
    j, x = divmod(c, g["w"])
    for lat, lon, what, _ in got:
        if taken.far(lat, lon):
            return lat, lon, what
    # no full-size map (a made-up planet) or no place left: somewhere inside the cell, never the same spot twice
    step_y = abs(g["lat"][0] - g["lat"][1]) if len(g["lat"]) > 1 else 1.
    step_x = abs(g["lon"][1] - g["lon"][0]) if g["w"] > 1 else 1.
    k = c * 2654435761 % 4294967296
    lat = g["lat"][j] + ((k >> 8 & 1023) / 1023 - .5) * .7 * step_y
    lon = g["lon"][x] + ((k >> 20 & 1023) / 1023 - .5) * .7 * step_x
    return round(float(lat), 3), round(float(lon), 3), got[0][2] if got else "on open ground"


# -- Settlements ----------------------------------------------------------------------------------------------------
class _Why(Causes):
    """The causes of a settlement's size, as the numbers: every settlement has new ones every step and few are ever
    read. `first` is the cause() of a fall, put ahead of them, or None."""
    __slots__ = ("first", "numbers")

    def __init__(self, numbers, first=None):
        self.numbers, self.first = numbers, first

    def tolist(self):
        why = _why(*self.numbers)
        return [cause(*self.first)] + why if self.first else why


class _Camp(_Why):
    """The causes of a camp's size where nothing is stored: `numbers` are the cause() arguments themselves."""
    __slots__ = ()

    def tolist(self):
        return [cause(*c) for c in ((self.first,) if self.first else ()) + self.numbers]


def _why(site, held, N, mode, worked, crop, unit, own, far, served, sick, rival, share, fullest, density,
         town=1., reach=1., where="land"):
    water = where == "water"
    why = [cause(site, 1, 0, "fact")]
    if town > 1.005:
        why.append(cause("their tools and records let a town hold this many times as many", town, 0, "",
                         "helped", {"planet": "tools"}))
    if reach > 1.005:
        why.append(cause("their carriers bring a load this many times as far", reach, 0, "", "helped",
                         {"planet": "tools"}))
    why += [cause(word, value, 0, "0 to 1") for word, value in held]
    why.append(cause(f"people in this cell, who mostly {doing(mode, where)}", N, FOUND * unit, "people", "required",
                     {"planet": "food"}))
    if mode == 2 and crop < 1:
        why.append(cause("held back: what they tend is still half wild; this share of the way to full beds" if water else
                         "held back: their plants are still half wild; this share of the way to crops", crop, 1, "0 to 1",
                         "held back", {"planet": "food"}))
    if mode == 2:
        why.append(cause(f"their {'beds' if water else 'fields'} give this share of what the "
                         f"{'water' if water else 'ground'} can once crowding has had them worked harder for long", worked, 1, "0 to 1", "held back", {"planet": "food"}))
    why += [cause(f"spare food around it feeds, from its own {'waters' if water else 'land'}", own, 0, "people", "helped", {"planet": "food"}),
            cause("food carried in from farther off feeds", far, 0, "people", "helped", {"planet": "travel"}),
            cause("districts that send it food", served, 0, "places", "helped", {"planet": "travel"})]
    if sick:
        why.append(cause("held back: sickness from crowding takes this many", sick, 0, "people", "held back",
                         {"planet": "crowding"}))
    if rival:
        name, here, there, ring = rival
        why.append(cause(f"held back: the larger {name} draws food from the same {'water' if water else 'land'}, this far off",
                         _km(here, there, ring), 0, "km", "held back", {"planet": "travel"}))
    if unit > 3 or unit < .33:
        why.append(cause("for their size and warmth, the food of one human feeds this many of them", unit, 0, "",
                         "helped", {"planet": "food"}))
    if share is not None:                       # a world fed by its own life: say how much grows here
        why.append(cause(f"food growing {'in this water' if water else 'on this ground'}, against Earth's sunlit ground "
                         "(1 is the same)", share, 0, "",
                         "helped", {"planet": "food"}))
    if far < .1 * max(own, 1):
        why.append(cause(f"held back: {'open water' if water else 'hard country'} or distance keeps other food from "
                         "reaching it", 1, 0, "fact",
                         "held back", {"planet": "travel"}))
    why.append(cause("more live here than in any neighbouring cell, the fullest of which holds", fullest, 0, "people",
                     "helped", {"planet": "food"})
               if N >= fullest else
               cause(f"a neighbouring cell is fuller, so this place lives on its own {'waters' if water else 'land'} and "
                     "market; that cell holds",
                     fullest, 0, "people", "helped", {"planet": "food"}))
    why.append(cause("people on each square km here", density, 0, "", "helped", {"planet": "food"}))
    return why


class Settlements(Module):
    name = "settlements"
    needs = ("environment", "population")
    step_years = 50
    reads = ("grid", "land", "water", "river_flow", "food", "food_why", "gathered_share", "materials", "sea_ice", "links", "people",
             "band", "farming", "worked", "crop", "shock", "shock_year", "groups")
    writes = ("settlements", "names", "markets")
    shares = writes                 # a settlement's lists are made anew, never added to in place
    uses = ("tool_reach", "tool_town", "trade")

    def start(self, state, rng):
        state["settlements"], state["names"], state["markets"] = {}, {}, {}
        self.held = None            # _holds: the ground does not change with the years, so worked out once
        g = state["grid"]           # per centre: (cells food can come from, share of a load that arrives)
        self.far = Searches(FARTHEST, g["w"] * g["h"], lambda cells, cost: (cells, np.exp(-cost / REACH)))
        self.joined = {}            # (medium, kind, which) -> (centres, their catchments end to end)

    def _holds(self, state):
        """What keeps people at a place: [(word, grid of 0 to 1, sentence factor)]."""
        g = state["grid"]
        h, w = g["h"], g["w"]
        land = np.asarray(state["land"], bool)
        links = state["links"]["land"]
        crossing = (np.bincount(links["src"], links["sea"], h * w) > 0).reshape(h, w)
        sea = np.pad(~land, 1, mode="wrap")
        coast = land & np.logical_or.reduce([sea[1 + a:h + 1 + a, 1 + b:w + 1 + b]
                                             for a, b in ((0, 1), (1, 0), (0, -1), (-1, 0))])
        harbour = coast & (np.asarray(state["sea_ice"]) == 0)
        deposit = np.zeros((h, w))
        for m in state["materials"].values():
            deposit = np.maximum(deposit, np.asarray(m["potential"]) * np.asarray(m["access"]))
        return [("fresh water", ramp(np.asarray(state["water"], float), .2, .6), .5),
                ("a crossing over the water", crossing * 1., .3),
                ("a harbour", harbour * 1., .3),
                ("a deposit worth digging", ramp(deposit, .3, .7), .2)]

    def _haul(self, state, where):
        """The cost of carrying a load between neighbouring cells, in km of cart road: (from, to, cost)."""
        links = state["links"][where]
        src, dst, sea = links["src"], links["dst"], links["sea"]
        cost = links["days"] * np.where(sea == 1, KM_DAY_BOAT / HAUL_SEA, KM_DAY_AIR if where == "air" else KM_DAY)
        if where == "land":
            land = np.asarray(state["land"], bool)
            g = state["grid"]
            wet = np.pad(~land, 1, mode="wrap")
            coast = (land & (np.asarray(state["sea_ice"]) == 0) & np.logical_or.reduce(
                [wet[1 + a:g["h"] + 1 + a, 1 + b:g["w"] + 1 + b] for a, b in ((0, 1), (1, 0), (0, -1), (-1, 0))])).ravel()
            river = np.asarray(state["river_flow"], float).ravel() >= 150
            cheap = np.where(river[src] & river[dst], HAUL_RIVER, np.where(coast[src] & coast[dst], HAUL_COAST, 1.))
            cost = np.where(sea == 1, cost, cost / cheap)
        return src, dst, cost

    def _catchment(self, state, where, c):
        """The cells whose spare food can reach cell c and the share of a load that arrives."""
        if where not in self.far.steps:
            self.far.put(where, *self._haul(state, where))
        return self.far(where, c)

    def _catchments(self, state, where, centres, key):
        """(cells, shares, which centre, where each centre starts and ends): the catchments of `centres` end to end,
        kept under `key` while the centres stay the same."""
        kept = self.joined.get((where, key))
        if kept and kept[0] == centres:
            return kept[1]
        reach = [self._catchment(state, where, c) for c in centres]
        sizes = [len(cells) for cells, _ in reach]
        out = (np.concatenate([np.zeros(0, int), *(cells for cells, _ in reach)]),
               np.concatenate([np.zeros(0), *(shares for _, shares in reach)]),
               np.repeat(np.arange(len(reach)), sizes), np.concatenate([[0], np.cumsum(sizes, dtype=int)]))
        self.joined[where, key] = centres, out
        return out

    def step(self, state, years, rng):
        people, farming, shock, when = state["people"], state["farming"], state["shock"], state["shock_year"]
        g = state["grid"]
        towns = state["settlements"]
        kinds = [b for _, b in sorted({v["kind"]: v["body"] for v in state["groups"].values()}.items())]
        self.held = holds = self.held or self._holds(state)
        fish = np.asarray(state["food_why"].get("fish", np.zeros((g["h"], g["w"]))))
        area = np.asarray(g["km_x"])[:, None] * np.asarray(g["km_y"], float).reshape(-1, 1)
        pull = sum((weight * grid for _, grid, weight in holds), np.zeros(fish.shape))
        last = max((t.get("n", 0) for t in towns.values()), default=0)
        for i, kind in enumerate(kinds[:len(people)]):
            unit, where = scale(kind), medium(kind)
            dense = people[i] / area
            if not dense.any():
                continue
            # a place holds people who farm it, fish it richly or find far more there than is usual for them
            held = (farming[i] == 2) | (fish > .15) | (dense > 1.3 * dense[dense > 0].mean())
            if where == "water":                        # those who keep herds of fish stay with them
                held = held | (farming[i] == 1)
            worth = np.where((people[i] > FOUND * unit) & held, people[i] * (1 + (pull if where == "land" else 0)), 0)
            around = np.pad(worth, 1, mode="wrap")
            best = np.max([around[a:a + g["h"], b:b + g["w"]] for a in range(3) for b in range(3)], axis=0)
            for c in np.flatnonzero(((worth > 0) & (worth == best)).ravel()):
                sid = f"settlement_{c}_{i + 1}"
                # shortcut: the places the land supports, which the user's changes do not move; so removing or adding
                # one leaves the others' food as it was, and locked sizes stay true. Share it out again if that is wanted.
                state["markets"][sid] = [int(c), i]
                if sid not in towns:
                    last = n = last + 1
                    towns[sid] = {"n": n, "name": f"Settlement {n}", "cell": int(c), "kind": i, "founded": state.year,
                                  "left": None, "people": 0., "changes": []}
        live, taken = [], _Taken()
        for sid, t in towns.items():
            i, c = t.setdefault("kind", 0), t.get("cell")
            if i >= len(people) or i >= len(kinds) or not isinstance(c, int) or not 0 <= c < g["w"] * g["h"]:
                continue
            t.setdefault("n", 0)
            t.setdefault("name", "Settlement (yours)")
            t.setdefault("founded", state.year)
            t.setdefault("left", None)
            t.setdefault("changes", [])
            where = medium(kinds[i])
            if t.get("at") != c:            # new, or moved by the user
                t["lat"], t["lon"], t["site"] = _spot(g, c, where, taken)
                t["at"] = c
            taken.add(t["lat"], t["lon"])
            t["type"] = PLACE[where]
            live.append((sid, t, i, c))
        sizes = self._sizes(state, live, kinds, pull, holds)
        for (sid, t, i, c), (size, why) in zip(live, sizes):
            unit = scale(kinds[i])
            N = float(people[i].flat[c])
            before = t.get("people", 0.)
            gone = N < .5 * FOUND * unit
            fresh = not before and not t["left"] and t["founded"] == state.year and "noted" not in t
            if gone:
                size = 0.
            t["people"] = size
            if not gone and (fresh or "noted" not in t):
                t.update(noted=size, holds=why, left=None)
                self._note(state, t, sid, f"{t['name']} was founded", "people stay where food and a reason hold them", why)
                continue
            if gone and "noted" not in t:       # put by the user where too few live: nothing has happened to it yet
                continue
            if gone and t["left"] is None:
                what = f"{t['name']} was left"
            elif not gone and t["left"] is not None:
                what = f"{t['name']} was lived in again"
            elif not gone and size < .7 * t["noted"]:
                what = f"{t['name']} shrank"
            elif not gone and size > 1.5 * t["noted"]:
                what = f"{t['name']} grew"
            else:
                if not gone:
                    t["holds"] = why
                continue
            t["left"] = state.year if gone else None
            because = why
            code = int(shock[i].flat[c])
            if size < t["noted"] and code and state.year - int(when[i].flat[c]) <= 2 * years:
                because = type(why)(why.numbers, (SHOCKS[code], int(when[i].flat[c]), 0, "year", "held back", {"planet": "climate"}))
            elif size < t["noted"]:
                because = type(why)(why.numbers, ("people in the cell fell: they moved where there was more to eat, or food "
                                             "no longer fed them all", N, t["noted"], "people", "held back",
                                             {"planet": "food"}))
            got = (state.get("trade") or {}).get(sid)
            if got and "food" in got["imports"] and size > t["noted"]:
                fed = got["imports"]["food"]["t"] / FOOD_T
                because = [*because, cause("food carried in by trade feeds this many more", fed, 0, "people",
                                           "helped", {"planet": "food"})]
            self._note(state, t, sid, what, "the number of people changed much", because)
            t["noted"] = size
            if not gone:
                t["holds"] = why

    def _sizes(self, state, live, kinds, pull, holds):
        """For each settlement: (people, causes). The spare food of every cell is shared between the places it can
        reach, more going to the nearer and to the larger market (more people on better-placed ground)."""
        g = state["grid"]
        people, farming = state["people"], state["farming"]
        cells = g["w"] * g["h"]
        food = np.asarray(state["food"], float).ravel()
        flow = np.asarray(state["river_flow"], float).ravel()
        out = [(0., None)] * len(live)
        own_life = np.any(state["gathered_share"])
        share = np.asarray(state["gathered_share"], float).ravel()
        high = np.broadcast_to(np.asarray(g["km_y"], float), (g["h"],))
        reach, town = state.get("tool_reach"), state.get("tool_town")
        reach, town = (None if a is None else np.asarray(a, float).ravel() for a in (reach, town))
        ring = float(np.mean(g["km_y"])) * g["h"] / math.pi       # radius from the height of the rows
        for i in range(len(people)):
            mine = [k for k, x in enumerate(live) if x[2] == i]
            if not mine:
                continue
            unit, where = scale(kinds[i]), medium(kinds[i])
            N, mode = people[i].ravel(), farming[i].ravel()
            # good land spares more beyond what its growers eat
            spare = N * np.asarray(SPARE)[mode] * np.where(mode == 2, .4 + 1.2 * np.clip(food + .2 * (flow >= 150), 0, 1), 1.)
            # a larger market draws more than its share: increasing returns (Krugman 1991; the power is assumed)
            market = np.where(N >= .5 * FOUND * unit, N * (1 + (pull.ravel() if where == "land" else 0)), 0) ** MARKET
            sites = [(sid, c) for sid, (c, kind) in state["markets"].items() if kind == i]
            # every market's catchment end to end, so all are shared out at once
            frm, arrives, owner, _ = self._catchments(state, where, [c for _, c in sites], (i, "markets"))
            if reach is not None:       # a share e^(-d / REACH) arrives, so carriers r times as good carry it r times as far
                arrives = arrives ** (1 / reach[np.array([c for _, c in sites], int)][owner])
            drawn = market[np.array([c for _, c in sites], int)][owner] * arrives
            total, top, holder = np.bincount(frm, drawn, cells), np.zeros(cells), np.full(cells, -1)
            np.maximum.at(top, frm, drawn)                              # holder: who takes the most, the first of equals
            lead = (drawn == top[frm]) & (drawn > 0)
            holder[frm[lead][::-1]] = owner[lead][::-1]
            # the same for the settlements there are, which the user may have added, moved or removed
            number = {site: n for n, site in enumerate(sites)}
            at = np.array([live[k][3] for k in mine])
            ns = np.array([number.get((live[k][0], live[k][3]), -1) for k in mine])     # -1: put or moved by the user
            frm, arrives, owner, ends = self._catchments(state, where, at.tolist(), (i, "towns"))
            if reach is not None:
                arrives = arrives ** (1 / reach[at][owner])
            drawn = market[at][owner] * arrives
            around = np.maximum(total[frm] + np.where(ns[owner] < 0, drawn, 0), 1e-300)
            brought = spare[frm] * arrives * (drawn / around)
            local, M = frm == at[owner], len(mine)
            from_own = np.bincount(owner[local], brought[local], M)
            from_far = np.bincount(owner[~local], brought[~local], M)
            districts = np.bincount(owner[~local & (brought >= 100)], minlength=M)
            # what each other market takes of the land this one can reach
            holds_it = holder[frm]
            other = (holds_it >= 0) & (holds_it != ns[owner])
            taken = spare[frm] * arrives * top[frm] / around
            all_taken = np.bincount(owner[other], taken[other], M)
            beside = np.pad(N.reshape(g["h"], g["w"]), ((1, 1), (0, 0)))                # no one beyond the poles
            fullest = np.max([np.roll(beside, (a, b), (0, 1)) for a in (-1, 0, 1) for b in (-1, 0, 1) if a or b],
                             axis=0)[1:-1].ravel()
            worked, crop = state["worked"][i].ravel(), state["crop"][i].ravel()
            grown = [(word, grid.ravel()) for word, grid, _ in holds] if where == "land" else []
            for m, k in enumerate(mine):
                sid, t, _, c = live[k]
                n = ns[m]
                own, far, served = float(from_own[m]), float(from_far[m]), int(districts[m])
                fed = own + far
                lost = fed / (fed + DISEASE * unit) if fed else 0.
                here = float(N[c])
                size = min(.005 * here + fed * (1 - lost), .5 * here)
                bigger, farther = 1. if town is None else float(town[c]), 1. if reach is None else float(reach[c])
                size = min(size * bigger, .5 * here)
                # the other market that takes most from the land this one can reach; one can only take half if all do
                told = None
                if all_taken[m] > .49 * fed:
                    cut = slice(ends[m], ends[m + 1])
                    lose = np.bincount(holds_it[cut][other[cut]], taken[cut][other[cut]])
                    if lose.size and lose.max() > .5 * fed:
                        rsid, rc = sites[int(lose.argmax())]
                        rival = state["settlements"].get(rsid)
                        if rival is not None and "lat" in rival and market[rc] > market[c]:
                            told = rival["name"], (t["lat"], t["lon"]), (rival["lat"], rival["lon"]), ring
                j = c // g["w"]
                out[k] = (float(size), _Why((
                    t["site"], tuple((word, float(grid[c])) for word, grid in grown if grid[c] > 0), here, int(mode[c]),
                    float(worked[c]), float(crop[c]), unit, own, far, served, fed * lost if lost > .05 else 0., told,
                    float(share[c]) if own_life else None, float(fullest[c]), here / (g["km_x"][j] * float(high[j])),
                    bigger, farther, where)))
        return out

    def _note(self, state, t, sid, what, rule, because):
        state.event(what, rule, because, subjects=[sid], places=[str(t["cell"])])
        t["changes"] = (t["changes"] + [{"year": state.year, "what": what, "because": because}])[-6:]


class IceSettlements(Settlements):
    """Settlements, with the roads and waterways of the moment. Where harvests cannot be trusted there is no store to
    live on or to send: only camps and rich shores hold, and none of them is ruled from another."""
    reads = Settlements.reads + ("ice", "planet", "temperature")

    def _sizes(self, state, live, kinds, pull, holds):
        steady = state["ice"]["now"]["steady"]
        trust = float(ramp(steady, .5, .9))             # how much of what is reaped can be counted on and stored
        g = state["grid"]
        fish = np.asarray(state["food_why"].get("fish", np.zeros(state["land"].shape)), float).ravel()
        # with nothing stored there is nothing to send, so the far search for food is not even made
        out = super()._sizes(state, live, kinds, pull, holds) if trust else [None] * len(live)
        for k, (sid, t, i, c) in enumerate(live):
            mode, crop = int(state["farming"][i].flat[c]), float(state["crop"][i].flat[c])
            self._surplus(state, t, c, mode, crop, medium(kinds[i]), steady >= .5, float(fish[c]))
            if trust == 1:
                continue
            here, unit = float(state["people"][i].flat[c]), scale(kinds[i])
            held = .4 + .6 * min(float(pull.flat[c]), 1.) + float(ramp(fish[c], .15, .5))     # more stay where more holds them
            most = min(CAMP * unit * held, .5 * here)
            size, why = out[k] or (most, None)
            if size > most or why is None:
                unsure = ("harvests swing too much to store food, so only as many stay all year as the ground at hand feeds",
                          steady, .9, "0 to 1", "held back", {"planet": "ice"})
                if why is None:
                    grown = tuple((word, float(grid.flat[c]), 0, "0 to 1") for word, grid, _ in holds
                                  if medium(kinds[i]) == "land" and grid.flat[c] > 0)
                    why = _Camp(((t["site"], 1, 0, "fact"), *grown,
                                 (f"people in this cell, who mostly {doing(mode, medium(kinds[i]))}", here, FOUND * unit, "people",
                                  "required", {"planet": "food"}), unsure))
                else:
                    why = _Why(why.numbers, unsure)
                out[k] = (trust * size + (1 - trust) * most, why)
        return out

    def _surplus(self, state, t, c, mode, crop, where, steady, fish):
        """t["surplus"]: what a ruler could collect there ("grain", "beds", "herds", "catch" or None); t["ripe"]: it has
        been there long enough to build rule on. A state needs a store to tax (Mayshar, Moav & Pascali 2022, J.
        Political Economy 130:1091); herds and dried fish serving as one is this model's assumption."""
        kept = None
        if steady and mode == 2 and crop >= 1:
            kept = "beds" if where == "water" else "grain"
        elif steady and mode == 1:
            kept = "herds"
        elif steady and mode == 0 and where != "water" and fish >= RICH_CATCH:     # nothing dries under water
            kept = "catch"
        t["surplus"] = kept
        if kept not in ("herds", "catch"):
            t.pop("kept_since", None)
            t["ripe"] = kept is not None
            return
        # tamed herds and the craft of keeping a catch take as long as crops do (tending has already made those)
        p = dict(state["planet"] or {})
        lives = min(float(pace(p if "mean_temp" in p else None, round(float(state["temperature"].flat[c])))), 1.)
        t["ripe"] = bool(state.year - t.setdefault("kept_since", state.year) >= DOMESTICATE / max(lives, .05))

    def step(self, state, years, rng):
        key = state["links"]["key"]
        if key != getattr(self, "key", None):
            self.key, self.held, self.joined = key, None, {}
            for where in list(self.far.steps):     # only the catchments a changed way could alter are walked again
                self.far.put(where, *self._haul(state, where))
        super().step(state, years, rng)


class _Ruled:
    """The state as politics.py sees it on a world with ice ages: only places that can be ruled, and those already."""
    def __init__(self, state):
        self._state = state

    def __getattr__(self, name):
        return getattr(self._state, name)

    def __getitem__(self, key):
        return self._state[key]

    def __setitem__(self, key, value):
        self._state[key] = value

    def read(self, key):                # how politics.py reads the settlements
        value = self._state.read(key)
        if key != "settlements":
            return value
        held = {s for p in self._state["polities"].values() for s in p.get("settlements", ())}
        return {sid: t for sid, t in value.items() if t.get("ripe", True) or sid in held}


def ice_follows(modules):
    """trade.py and politics.py read the ways once, when a history starts: make them read them again when the sea or the
    ice has moved them, so that trade and contact stop where the water returns."""
    from resources_sim import neighbours
    def follow(m):
        step, kept = m.step, {}

        def again(state, years, rng):
            key = state["links"]["key"]
            if key != kept.get("key"):
                kept["key"] = key
                if m.name == "politics":
                    m.follow_ways(state)
                elif m.ground is not None:        # only who is beside whom comes from the links
                    g = state["grid"]
                    table = neighbours(state["links"], g["w"] * g["h"])
                    if not all(map(np.array_equal, table, m.ground["table"])):
                        m.ground, m.supplied = dict(m.ground, table=table), None
            step(_Ruled(state) if m.name == "politics" else state, years, rng)
        m.step = again
        return m
    return [follow(m) if m.name in ("politics", "economy") else m for m in modules]


def _km(a, b, ring):
    """Between two (lat, lon)."""
    lat1, lat2 = math.radians(a[0]), math.radians(b[0])
    dlon = math.radians((a[1] - b[1] + 180) % 360 - 180)
    cos = math.sin(lat1) * math.sin(lat2) + math.cos(lat1) * math.cos(lat2) * math.cos(dlon)
    return ring * math.acos(min(max(cos, -1), 1))


# -- Answers --------------------------------------------------------------------------------------------------------
def _say(c):
    if c["unit"] == "fact":
        return f"{c['factor'][0].upper()}{c['factor'][1:]}."
    value = _about(c["value"]) if c["unit"] == "people" else f"{c['value']:,.0f}" if c["unit"] in ("people", "year", "years", "km", "places", "times") else f"{c['value']:.2f}"
    unit = {"people": " people", "years": " years", "0 to 1": " of 1", "year": "", "km": " km", "places": "",
            "times": " times as many"}.get(c["unit"], "")
    if c["unit"] == "year":
        return f"{c['factor'][0].upper()}{c['factor'][1:]} in year {c['value']:.0f}."
    return f"{c['factor'][0].upper()}{c['factor'][1:]}: {value}{unit}."


def why_here(t):
    return [_say(c) for c in t.get("holds", [])] or ["You put it here."]


def why_shrank(t):
    for change in reversed(t.get("changes", [])):
        if change["what"].endswith(("shrank", "was left")):
            return [f"Year {change['year']}: {change['what']}."] + [_say(c) for c in change["because"]]
    return ["It has not shrunk."]


def why_not(engine, year, i, cell):
    """Why the people of kind number i are few or missing in a cell, from the values the model used."""
    env = engine.at(year)
    pop = next(m for m in engine.modules if m.name == "population")
    if "ice" in env:
        pop.follow(env)
    cap, N = pop.cap[i], float(env["people"][i].flat[cell])
    if cap["reason"]:
        return [cap["reason"]]
    g = env["grid"]
    at = lambda k: float(np.asarray(k).flat[cell])
    out = []
    if not at(cap["home"]):
        if "ice" in env and at(env["ice_sheet"]):
            return ["It is under an ice sheet: nothing grows and there is no way over it. A warmer time would change that."]
        out.append({"land": "This is open water; they live on land. An island smaller than a map cell (about "
                            f"{float(np.mean(g['km_y'])):,.0f} km across) is not lived on in this model.",
                    "water": "This is land; they live in the sea.", "air": ""}[cap["where"]])
        return out
    feeds, unit = at(cap["gather"]), cap["unit"]
    if cap["where"] == "land" and "season" in cap:
        if at(cap["season"]) < .6:
            out.append(f"Plants grow only {at(cap['season']):.0%} of the year here, so the lean season limits how many last.")
        if at(cap["sick"]) > .3:
            out.append("It is warm and wet all year, so sickness holds numbers down.")
    if at(cap["temp"]) < 1:
        lo, hi = pop.kinds[i]["temp"]
        out.append(f"It averages {at(env['temperature']):.0f} °C here; they are fit for {lo:.0f} to {hi:.0f} °C.")
    least = fewest(cap)
    if feeds < least:
        _, km, got = pop.home(env, i, cell)
        if got >= least:
            out.append(f"Alone this cell feeds only {_about(feeds)} and a band needs {_about(least)}, so they roam: a band "
                       f"ranges about {km:,.0f} km to gather {_about(got)}, thinly spread and always moving.")
        else:
            out.append(f"Gathering feeds only {_about(feeds)} here, and all that a band can cover in a year (about "
                       f"{km:,.0f} km around) only {_about(got)}, too few to last: a band needs {_about(least)}. "
                       "More rain, a river, warmth or richer local life would change that.")
    elif cap["where"] == "land" and at(env["water"]) < .1:
        out.append("There is little fresh water.")
    if cap["where"] == "water" and not at(cap["herd"]) and not at(cap["farm"]):
        out.append("Nothing can be herded or tended in beds here: the water is too deep, dark or thin, so no surplus can "
                   "be kept. Shallow, lit water by a shore or richer fishing grounds would change that.")
    if env["farming"][i].flat[cell] == 2 and env["crop"][i].flat[cell] < 1:
        share = env['crop'][i].flat[cell]
        out.append(f"What they tend is still half wild, {share:.0%} of the way to full beds: tending it longer would "
                   "change that." if cap["where"] == "water" else
                   f"Their plants are still half wild, {share:.0%} of the way to crops: sowing and reaping them longer "
                   "would change that.")
    if env["farming"][i].flat[cell] == 2 and env["worked"][i].flat[cell] < 1:
        beds, ground = ("beds", "water") if cap["where"] == "water" else ("fields", "ground")
        out.append(f"Their {beds} are young: they give {env['worked'][i].flat[cell]:.0%} of what this {ground} can once "
                   "worked harder for long.")
    if not N:
        cells = g["w"] * g["h"]
        walk = _walking(env["links"], cells)
        ground = env["links"].get("ground")
        links = env["links"][cap["where"]]
        if cap["where"] == "land":
            links = _with_sea(walk, env["links"], open_sea(env["links"], env["reach"][i]))
        lived = env["people"][i].ravel() > 0
        can = np.asarray(cap["gather"]).ravel() > (BAND * unit if feeds >= least else 0)
        can[cell] = True
        label = _groups_of(can, links)
        mass = _groups_of(np.asarray(env["walkable"] if ground is None else ground, bool).ravel(), walk)
        over = cap["where"] == "land" and lived.any() and not (mass[lived] == mass[cell]).any()
        if not lived.any():
            out.append("None of them are left anywhere.")
        elif label[cell] not in label[lived]:
            out.append("No way leads here through places that can feed them: the sea or bare land between is too wide. "
                       "Better boats (a wider crossing) or land between would change that.")
            if over:
                out += _crossing(engine, env, i, walk, lived, cell)
        elif over:
            out += _crossing(engine, env, i, walk, lived, cell)
        elif not out:
            out.append("They have not reached it yet: they move on only as places fill up.")
        if over and feeds < BAND * unit:
            out.append(f"This cell feeds only {_about(feeds)}, too few for a party that lands to live on: more rain, warmth "
                       "or richer life would change that.")
    out = out or [f"{_about(N)} live here; the {'water' if cap['where'] == 'water' else 'land'} could feed about "
                  f"{_about(feeds)} by gathering."]
    if "walked" in env and N:
        low, past = -at(env["walked"][i]), at(env["shored"][i])
        if low >= BRIDGE:
            out.insert(0, f"Their ancestors walked here when the sea was {low:.0f} m lower"
                          + (", along the shore past the ice." if past else "."))
        elif past:
            out.insert(0, "Their ancestors came here along the shore past the ice.")
    for key, text in (("tool_food", "Better tools: this ground feeds {:.2f} times as many."),
                      ("farm_factor", "The changed climate: harvests here are {:.2f} times what they were."),
                      ("soil", "Worn soil: farmed ground here gives {:.2f} of what it did.")):
        if key in env and abs(at(env[key]) - 1) > .005 and (key != "soil" or env["farming"][i].flat[cell] == 2):
            out.append(text.format(at(env[key])))
    return out


def _crossing(engine, env, i, walk, lived, cell):
    """The narrowest sea that would have to be crossed to get from where they live to here, and their boats today."""
    sea, pop = env["links"]["sea"], next(m for m in engine.modules if m.name == "population")
    km, src = np.asarray(sea["km"], float), np.asarray(sea["src"])
    legs = np.unique(km)
    everywhere = np.ones(lived.size, bool)

    def joins(leg):
        label = _groups_of(everywhere, _with_sea(walk, env["links"], km <= leg))
        return label[cell] in label[lived]

    if not len(legs) or not joins(legs[-1]):
        return ["No island chain leads here from where they live: the open sea is wider than any boat of this model "
                "crosses in one go (about 2,500 km)."]
    low, high = 0, len(legs) - 1
    while low < high:
        mid = (low + high) // 2
        low, high = (low, mid) if joins(legs[mid]) else (mid + 1, high)
    leg = float(legs[low])
    facing = src[(km == leg) & lived[src]]                  # the shores they would set out from, else their best coast
    at_coast = facing if len(facing) else np.flatnonzero(lived & (pop.afloat.ravel() > 0))
    reach = np.asarray(env["reach"][i], float).ravel()
    a = int(at_coast[reach[at_coast].argmax()]) if len(at_coast) else int(np.flatnonzero(lived)[0])
    easy = float(np.median(np.asarray(sea["easy"])[km == leg]))
    own, ice = sea["own"], engine.world.data["settings"].get("transport.ice_km", ICE_KM)
    boats = "Their boats" if own is not None else \
        f"Their boats ({boat_name(pop.stuff, float(env['boats'][i].flat[a]), float(env['yards'][i].flat[a]), a)})"
    out = [f"The nearest way here needs a crossing of about {leg:,.0f} km of open sea. {boats} cross "
           f"{own if own is not None else reach[a]:,.0f} km now, and winter sea ice carries walkers up to "
           f"{float(ice):,.0f} km where the sea freezes."]
    if own is not None:
        return out
    if easy < .9:
        out.append("Winds, currents, storms, the liquid or the gravity make this crossing harder than on a calm Earth sea.")
    if open_sea(env["links"], env["reach"][i])[km == leg].any():
        out.append("Their boats can make it, but no party has set out and lasted yet: it is a matter of time.")
    else:
        build = "more years of settled boat builders" if env["yards"][i].flat[a] else \
            "settled farmers, many enough to feed builders of outriggers and sails"
        more = [*_lacks(pop.stuff, a), build, "land in between"]
        out.append(f"What would change it: {', or '.join(more)}.")
    return out


def summary(env):
    """Totals by group and the settlements lived in, largest first. The user's names win."""
    names = env.get("names", {})
    towns = sorted((dict(t, id=k, name=names.get(k, t.get("name"))) for k, t in env.get("settlements", {}).items()
                    if t.get("people")), key=lambda t: -t["people"])
    return {"groups": group_rows(env), "settlements": towns}


def group_rows(env):
    """summary's groups alone: all the page takes, and copying thousands of settlements for it is slow."""
    names = env.get("names", {})
    groups = [{"id": k, "name": names.get(k, v["name"]), "species": v["species"], "people": v["total"], "note": v["note"]}
              for k, v in env["groups"].items()]
    settled = {t["kind"] for t in env.get("settlements", {}).values() if t.get("people")}
    for row in groups:
        v = env["groups"][row["id"]]
        if not row["note"] and row["people"] and v["kind"] not in settled:
            most = float(np.max(env["people"][v["kind"]]))
            row["note"] = (f"No settlements: at most {_about(most)} live in one cell and a settled place needs "
                           f"{_about(FOUND * scale(v['body']))} who farm, fish richly or crowd there. More food would change that.")
            if v.get("roam"):
                row["note"] = (f"They roam: no cell feeds a band of its own, so bands range about {v['roam']:,} km, thinly "
                               "spread and always moving, with no fixed settlements. Richer life would let them settle.")
    return groups
