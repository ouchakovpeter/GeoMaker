"""Peoples and settlements: three modules for engine.py. Every number is a model result, nothing is certain.

    offers = offer(history, state)          # living kinds as peoples-to-be, with reasons for and against
    world.set_setting("population.peoples", [start(offers[0]["kind"]), start(HUMAN, lat=30, lon=31)])
    eng = Engine(world, [Environment(scene, animals), Transport(), Population(), Settlements()])
    now = eng.at(3000)
    now["people"]       (kinds, h, w) head counts     now["farming"]  0 gathers, 1 herds, 2 farms
    now["worked"]       (kinds, h, w) share of their full harvest the fields give so far
    now["band"]         group number per cell          now["groups"]["people_1"]
    now["settlements"]  now["names"]                   names: the user's own, the simulation never writes it
    why_here(s), why_shrank(s), why_not(eng, year, kind_number, cell), suggest(now, kind), summary(now)

The user changes numbers with eng.edit(year, "people", str(cell), count), names with eng.edit(year, "names", id, text),
and adds or removes settlements with eng.edit(year, "settlements", id, {"cell": c, "kind": i} or None).
"""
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
# People per km2. Gatherers mostly live at .01 to 1 (Binford 2001), early farmers at 10 to 100 on good land
# (Butzer 1976, the Nile), herders at about 1 to 5. Which value inside each range is an assumption.
FORAGE, FISHING, SEA, HERD, FARM = .4, .5, .1, 3., 30.
# Early fields fed far fewer than the same ground did later: people used about ten times as much land each in the
# mid Holocene as before industry (Ruddiman & Ellis 2009), about seven times as much when farming began as 8,000
# years on (Lemmen 2009; both as given by Kaplan et al. 2011). People work land harder when crowding pushes them
# (Boserup 1965). So fields start at a tenth and, while their farmers are crowded, gain at that seven-in-8,000 rate.
# Other bodies gain at their own pace of growth, not at Earth's years.
FIRST_FIELDS = .1
WORKED = math.log(7) / 8000     # a year, for a 60 kg warm body
CROWDED = .5                    # share of what the land feeds now at which farmers push it harder (assumption)
# In the end rice ground feeds about twice what other fields do, beyond what `food` already gives rice: paddy gives
# about twice wheat's food a hectare (Devereaux 2020), Braudel 1979 puts it higher. Taking the low figure is our choice.
RICE_MORE = 2.
COLD_BLOOD = 10.        # a cold body eats about a tenth of a warm one's food (Nagy 2005)
MEAT_ONLY = 10.         # living on meat alone takes about ten times the ground (trophic tenth)
KM_DAY, KM_DAY_BOAT, KM_DAY_AIR = 30., 60., 100.            # assumption: a travelling group
SPREAD = 1.             # km a year: how fast farming and farmers spread (Ammerman & Cavalli-Sforza 1971)
INVENT = 1 / 200_000    # a year, per crowded cell fit for farming with no farming neighbour (assumption)
BAND = 2.               # fewer human-sized heads than this in a cell cannot last (assumption)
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
ASSUMPTIONS = (
    "Cells are hundreds of kilometres wide, so a settlement is the chief settled place of its cell.",
    "Bad years are drawn by chance: drought is likelier in dry land without a large river, hard winters where it is "
    "very cold, disease where people are crowded. How often and how hard are our assumptions.",
    "A settlement is its own villagers plus those fed by food spared around it and carried in; how much is spared, "
    "how far it travels and what sickness takes are our assumptions.",
)
DOING = ("gather", "herd", "farm")
SHOCKS = (None, "drought", "a hard winter", "disease from crowding")
PLACE = {"land": "settlement", "water": "settlement under the surface", "air": "drifting gathering"}
_GRIP = ("arm", "hand", "tentacle", "finger", "claw", "trunk", "grip", "grasp")


def cause(factor, value, needed=0, unit="", role="helped", frm=None):
    return {"factor": factor, "value": round(float(value), 4), "needed": round(float(needed), 4), "unit": unit,
            "role": role, "from": frm or {"planet": factor}}


def medium(kind):
    """Where its people live. In the rock under the land, or in the clouds, even a swimmer is not bound to a sea."""
    home = kind.get("shelter")
    return "land" if home == "underground" else "air" if home == "clouds" else "water" if kind["movement"] == "swim" else "land"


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
        if .3 <= k["size"] <= 5:
            good.append(f"At {k['size']:.2g} m it has room for a large brain and can handle tools.")
        else:
            bad.append(f"At {k['size']:.2g} m it is {'very small for a large brain' if k['size'] < .3 else 'too big to feed in large groups'}.")
        (bad if kind["diet"] == "meat" else good).append(
            "It eats only meat, so the same land feeds about a tenth as many." if kind["diet"] == "meat"
            else "It eats what grows, so many can live on the same land.")
        out.append({"kind": kind, "for": good, "against": bad, "suits": len(bad) <= 1})
    return out


def start(kind, lat=None, lon=None, count=None, spread=False):
    """One entry of the setting "population.peoples". spread: already living all over its range."""
    return {"kind": kind, "lat": lat, "lon": lon, "count": count, "spread": bool(spread)}


# -- Transport ------------------------------------------------------------------------------------------------------
class Transport(Module):
    """Who is in contact with whom: single steps between cells for walkers, swimmers and drifters, in days."""
    name = "transport"
    needs = ("environment",)
    reads = ("grid", "land", "walkable", "pace", "sea_ice")
    writes = ("links",)
    # assumptions: the widest open sea that rafts and simple boats cross, and the widest winter ice walked
    settings = {"crossing_km": 500., "ice_km": ICE_KM}

    def start(self, state, rng):
        g = state["grid"]
        h, w, land = g["h"], g["w"], np.asarray(state["land"], bool)
        walk, slow = np.asarray(state["walkable"], bool), np.asarray(state["pace"], float)
        km_x, km_y = np.asarray(g["km_x"]), np.broadcast_to(np.asarray(g["km_y"], float), (h,))
        far = float(state.setting("crossing_km"))
        reach = 1 + min(int(math.ceil(far / max(float(km_y.min()), 1))), 3) if far > 0 else 1
        r, c = np.divmod(np.arange(h * w), w)
        made = {m: [] for m in ("land", "water", "air")}
        for dy in range(-reach, reach + 1):
            for dx in range(-reach, reach + 1):
                n = max(abs(dy), abs(dx))
                if not n:
                    continue
                y, x = r + dy, c + dx
                ok = (y >= 0) & (y < h) & (g["wrap"] | ((x >= 0) & (x < w)))
                a = np.flatnonzero(ok)
                b = y[a] * w + x[a] % w
                km = np.hypot(dx * (km_x[r[a]] + km_x[y[a]]) / 2, dy * km_y[r[a]])
                if n == 1:
                    for m, can in (("water", ~land), ("air", np.ones_like(land))):
                        use = can.ravel()[a] & can.ravel()[b]
                        made[m].append((a[use], b[use], km[use] / (KM_DAY_AIR if m == "air" else KM_DAY), 0))
                    use = walk.ravel()[a] & walk.ravel()[b]
                    days = km[use] * (slow.ravel()[a[use]] + slow.ravel()[b[use]]) / 2 / KM_DAY
                    made["land"].append((a[use], b[use], days, 0))
                else:                       # over open water: everything in between cannot be walked
                    use = walk.ravel()[a] & walk.ravel()[b] & (km * (1 - 1 / n) <= far)
                    for s in range(1, n):
                        mid = (r[a] + round(dy * s / n)) * w + (c[a] + round(dx * s / n)) % w
                        use &= ~walk.ravel()[mid]
                    made["land"].append((a[use], b[use], km[use] / KM_DAY_BOAT, 1))
        # islands and straits too small for the map's cells, measured on the full-size map
        over = [x for x in g.get("hops", ()) if x[2] <= far or x[4] and x[2] <= float(state.setting("ice_km"))]
        if over:
            a, b, _, km, _ = (np.array(v) for v in zip(*over))
            made["land"].append((a.astype(int), b.astype(int), km / KM_DAY_BOAT, 1))
        state["links"] = {m: {"src": np.concatenate([p[0] for p in parts]), "dst": np.concatenate([p[1] for p in parts]),
                              "days": np.concatenate([p[2] for p in parts]),
                              "sea": np.concatenate([np.full(len(p[0]), p[3]) for p in parts])}
                          for m, parts in made.items()}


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
    if own:
        share = np.asarray(env["gathered_share"], float) + .1 * np.asarray(env["herded_share"], float)
        homes = [x for x in p.get("habitats", ()) if x.get("lived")]
        if not share[home].any() and homes:     # life out of the reach of the ground, as in clouds or deep down
            share = np.full((h, w), min(max(x["power"] for x in homes), 1.))
            notes.append("The food of this home is not mapped, so it is taken to be spread evenly through it.")
        gather = FORAGE * share
        herd = HERD * ramp(np.asarray(env["herded_share"], float), 0, .1) if np.any(env["herded_share"]) else zero
        tended = any(x["shelter"] in ("open", "sea", "dusk") and x["power"] >= .05 for x in homes)
        farm = FARM * share / need if tended else zero
        if not tended:
            notes.append("Nothing here can be tended in beds, so they only gather and catch.")
    elif where == "water":
        gather = SEA * np.asarray(env["resources"].get("fish", zero), float) + SEA * .1
        herd = farm = zero
    else:
        rain = np.asarray(env["rain"], float) + 1000 * river          # a river waters its plain, whatever the sky does
        npp = np.minimum(3000 / (1 + np.exp(1.315 - .119 * T)), 3000 * (1 - np.exp(-.000664 * rain)))   # Lieth 1975
        fish = np.asarray(why.get("fish", zero), float)
        thin = float(ramp(p.get("pressure", 1.), .1, .5))
        # where plants stop for part of the year, the lean season sets how many can live on what grows (Kelly 1995)
        season = growing_season(env)
        sick = ramp(np.asarray(env["coldest"], float), 14, 22) * ramp(np.asarray(env["rain"], float), 600, 1500)
        well = 1 - TROPICAL * sick
        gather = (FORAGE * npp / 1000 * thin * (.2 + .8 * season) + FISHING * fish / .35) * wet * well
        # farming needs a plant that really suits the cell: a grain, or ground that rain or a river can farm
        suits = np.zeros((h, w))
        for key in ("rice", "maize", "wheat", "rain", "irrigation", "silt", "plain"):
            if key in why:
                suits = np.maximum(suits, np.asarray(why[key], float))
        # washed-out tropical soils carry fewer farmers than their rain suggests (homeland.HELD; the half is an assumption)
        leached = np.asarray(env["food_held"].get("leached", zero), float)
        farm = FARM * np.asarray(env["food"], float) * ramp(suits, .02, .15) * (1 - .5 * leached) * well
        rice = 1 + (RICE_MORE - 1) * ramp(np.asarray(why.get("rice", zero), float), 0, .2)
        beasts = env["animals"]
        reach = np.maximum(np.asarray(beasts.get("meat", zero)), np.asarray(beasts.get("milk", zero)))
        pasture = np.clip(np.asarray(why.get("pasture", zero), float) / .12, 0, 1)
        herd = HERD * pasture * reach * wet * (.3 + .7 * season) * well / need
        out.update(season=season, sick=sick)
    n = area * scale(kind)
    # the temperatures a kind of a sheltered home stands are its home's, not those of the open ground
    if kind.get("temp") and where != "water" and kind.get("shelter") not in ("underground", "under_ice", "vents", "clouds"):
        lo, hi = kind["temp"]
        out["temp"] = np.clip(1 - np.maximum(np.maximum(lo - T, T - hi), 0) / 10, 0, 1)
    fit = out["temp"] * home
    out.update(gather=gather / need * n * fit, herd=herd * n * fit, farm=farm * rice * n * fit, plain=farm * n * fit,
               unit=scale(kind), area=area, wet=wet, river=river, thin=thin)
    cold = 1. if kind.get("warm", True) else np.vectorize(lambda t: pace(p, t))(np.round(T))
    out["rate"] = GROWTH * (mass(kind) / BODY_KG) ** -.25 * np.minimum(cold, 3) * np.ones((h, w))
    return out


def fields(cap, worked):
    """What farming feeds a cell now: worked is the share of the full harvest, FIRST_FIELDS to 1."""
    more = (cap["farm"] - cap["plain"]) * (worked - FIRST_FIELDS) / (1 - FIRST_FIELDS)
    return cap["plain"] * worked + more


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


def _reach(ways, c):
    """The cells a band at c can get to and back from in a year, nearest first."""
    graph, limit = ways
    done, queue = {}, [(0., c)]
    while queue:
        days, at = heapq.heappop(queue)
        if at in done:
            continue
        done[at] = days
        for nxt, more in graph.get(at, ()):
            if nxt not in done and days + more <= limit:
                heapq.heappush(queue, (days + more, nxt))
    return np.fromiter(done, int, len(done))


def home_range(ways, cap, c):
    """(cells, km from middle to edge, what gathering feeds in them): the nearest land that feeds a band, so the range
    is wider the poorer the land; all it can reach where even that is too little."""
    cells = _reach(ways, c)
    got = np.cumsum(np.asarray(cap["gather"]).ravel()[cells])
    n = min(int(np.searchsorted(got, fewest(cap))), len(cells) - 1)
    cells = cells[:n + 1]
    return cells, math.sqrt(float(np.asarray(cap["area"]).ravel()[cells].sum()) / math.pi), float(got[n])


def _links(env):
    """The ways between cells, for a moment that only has its land (before a run)."""
    class State(dict):
        setting = staticmethod(Transport.settings.get)
    state = State(env)
    Transport().start(state, None)
    return state["links"]


def suggest(env, kind):
    """A starting place with its reason: {"cell", "lat", "lon", "because", "fed": what gathering feeds there, or in the
    whole home range where one cell is too little, then with "roam_km"}, or {"cell": None, "because"}."""
    cap = capacity(env, kind)
    best = cap["gather"] * _range(env, kind)
    if not best.any():
        best = cap["gather"]
    if not best.any():
        return {"cell": None, "because": cap["reason"] or "Nothing to gather anywhere it can live."}
    c = int(best.argmax())
    fed, least, more = float(best.flat[c]), fewest(cap), {}
    g, unit = env["grid"], cap["unit"]
    because = f"The most to gather where it lives: about {_about(fed)} could live in this cell."
    if unit > 3:
        because += (f" That many because they are small or cold-bodied: the food of one human feeds about "
                    f"{_about(unit)} of them.")
    if fed < least:
        ways = _ways(env["planet"], kind, cap, env.get("links") or _links(env))
        # shortcut: only the 200 richest cells are tried as the middle of a range; try all if a refusal looks wrong
        tried = [(home_range(ways, cap, int(n)), int(n)) for n in np.argsort(best, axis=None)[::-1][:200]
                 if best.flat[n] > 0]
        # the smallest range that feeds a band, else the one that comes closest
        (_, km, got), c = min(tried, key=lambda t: (t[0][2] < least, t[0][1] if t[0][2] >= least else -t[0][2]))
        because = (f"No one cell feeds a band (the best feeds {_about(fed)}; a band needs {_about(least)}), ")
        because += (f"but they roam: about {km:,.0f} km around here gathers enough for one, thinly spread and always "
                    "moving." if got >= least else
                    f"and all that a band can cover in a year, about {km:,.0f} km around, feeds only {_about(got)}. "
                    "Richer life, lighter gravity or a faster way of moving would change that.")
        fed, more = got, {"roam_km": round(km)}
    j, i = divmod(c, g["w"])
    return {"cell": c, "lat": g["lat"][j], "lon": g["lon"][i], "because": because, "fed": fed, **more}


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
    reads = ("grid", "planet", "land", "temperature", "coldest", "warmest", "rain", "water", "river_flow", "food", "food_why",
             "food_note", "food_held", "gathered_share", "herded_share", "animals", "resources", "links")
    writes = ("people", "band", "farming", "worked", "apart", "shock", "shock_year", "groups")
    shares = ("groups",)
    # invent_years: how long one crowded, suitable cell takes on average to begin farming or herding by itself
    settings = {"peoples": [], "split_years": 500, "farming": True, "invent_years": round(1 / INVENT)}

    def start(self, state, rng):
        picked = state.setting("peoples") or []
        self.kinds = [dict(x["kind"]) for x in picked]
        self.cap = [capacity(state, k) for k in self.kinds]
        self.moves, self.ranges = {}, {}    # per kind: its ways; per (kind, cell): its home range
        self.reached, self.fed = {}, {}     # per way of moving: the cells within reach; per kind: what they feed
        g = state["grid"]
        n, h, w = len(picked), g["h"], g["w"]
        people, band = np.zeros((n, h, w)), np.zeros((n, h, w), np.int32)
        groups = {}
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
                    s = suggest(state, kind)
                    c, entry["start"] = s["cell"], s["because"]
                    if c is None:
                        entry["note"] = s["because"] + " More liquid, warmth or richer life there would change that."
                if c is not None:
                    people[i].flat[c] = x.get("count") or 500 * scale(kind)
                    cells, _, fed = self.home(state, i, c)
                    if len(cells) > 1 and fed >= fewest(cap):     # a band that roams is already all over its range
                        share = cap["gather"].ravel()[cells]
                        people[i].flat[cells] = share * min(1, (x.get("count") or fed) / fed)
            band[i][people[i] > 0] = i + 1
            entry["total"] = float(people[i].sum())
        state["people"], state["band"] = people, band
        state["farming"] = np.zeros((n, h, w), np.int8)
        state["worked"] = np.full((n, h, w), FIRST_FIELDS)
        state["apart"] = np.zeros((n, h, w), np.int32)
        state["shock"] = np.zeros((n, h, w), np.int8)
        state["shock_year"] = np.zeros((n, h, w), np.int32)
        state["groups"] = groups

    def step(self, state, years, rng):
        g = state["grid"]
        h, w = g["h"], g["w"]
        people, band = np.array(state["people"]), np.array(state["band"])
        farming, shock, when = state["farming"], state["shock"], state["shock_year"]
        worked = state["worked"]
        km_cell = float(np.mean(g["km_y"]))
        rain, coldest = np.asarray(state["rain"]), np.asarray(state["coldest"])
        farmers = (farming == 2).any(0).ravel() if len(people) else np.zeros(h * w, bool)
        herders = (farming == 1).any(0).ravel() if len(people) else farmers
        for i, cap in enumerate(self.cap):
            draws = rng.random((4, h, w))                   # always drawn, so one change does not shuffle the rest
            blocks = rng.random((h // 4 + 1, w // 4 + 1))
            if cap["reason"]:
                continue
            N, kind = people[i], self.kinds[i]
            links = state["links"][cap["where"]]
            src, dst, unit = links["src"], links["dst"], cap["unit"]
            mode = farming[i]
            K = np.where(mode == 2, np.maximum(fields(cap, worked[i]), cap["gather"]),
                         np.where(mode == 1, np.maximum(cap["herd"], cap["gather"]), cap["gather"]))
            # bad years
            dry = (1 - ramp(rain, 250, 1000)) * (1 - cap["river"]) if cap["where"] == "land" else np.zeros((h, w))
            drought = (np.kron(blocks, np.ones((4, 4)))[:h, :w] < .02 + .1 * dry) & (dry > .05)
            winter = (draws[0] < .03) & (coldest < -15) & (cap["where"] == "land")
            K = K * np.where(drought, 1 - .6 * dry, 1) * np.where(winter, .7, 1)
            sick = (draws[1] < .05 * ramp(N / cap["area"] / unit, 5, 50)) & (N > 0)
            N = N * np.where(sick, .8, 1)
            # logistic growth, solved exactly so that quick breeders cannot overshoot
            grow = np.exp(np.minimum(cap["rate"] * years, 30))
            N = np.where(K > 0, K * N * grow / np.maximum(K + N * (grow - 1), 1e-12), N * math.exp(-years / 20))
            # crowded farmers work their land harder; how to is learned at the pace of their generations
            pushed = (mode == 2) & (N >= CROWDED * K) & (N > 0)
            gain = np.exp(WORKED * years * cap["rate"] / GROWTH)
            worked[i] = np.where(pushed, np.minimum(worked[i] * gain, 1), worked[i])
            hit = np.where(sick, 3, np.where(winter, 2, np.where(drought, 1, 0)))
            shock[i] = np.where(hit, hit, shock[i])
            when[i] = np.where(hit, state.year, when[i])
            # moving: the crowded leave at the pace farmers are known to have spread
            flat, Kf = N.ravel(), K.ravel()
            crowd = np.clip(np.where(Kf > 0, flat / np.maximum(Kf, 1e-12) - .4, 1), 0, 1)
            leave = flat * crowd * min(SPREAD * years / km_cell * 4, .5)
            room = np.maximum(Kf - flat, 0)[dst] / (1 + links["days"] / 10)
            total = np.bincount(src, room, h * w)
            flow = leave[src] * room / np.maximum(total[src], 1e-12)
            flat = flat - np.bincount(src, flow, h * w) + np.bincount(dst, flow, h * w)
            # too few for one cell to hold: they last as part of a band that ranges over the cells within reach
            small = flat < BAND * unit
            roam = np.flatnonzero(small & (flat >= BAND * unit / 100) & (Kf > 0) & (Kf < fewest(cap)))
            if len(roam):
                table, fed = self._within(state, i, roam)
                roam = roam[fed >= fewest(cap)]
                if len(roam):
                    small[roam[_enough(np.append(flat, 0.), table, roam, BAND * unit)]] = False
            flat[small] = 0
            b = band[i].ravel()
            new = np.flatnonzero((flow > 0) & (b[dst] == 0))
            new = new[np.argsort(flow[new], kind="stable")]             # the largest arrival names the newcomers
            b[dst[new]] = b[src[new]]
            b[flat == 0] = 0
            b[(b == 0) & (flat > 0)] = i + 1            # put there by the user
            people[i] = flat.reshape(h, w)
            if state.setting("farming"):
                self._learn(state, i, cap, people[i], mode, farmers, herders, src, dst, km_cell, draws, years)
            if state.year % 100 == 0:
                self._split(state, i, b, flat, links)
        state["people"], state["band"] = people, band
        for gid, entry in state["groups"].items():
            i = entry["kind"]
            mine = np.where(band[i] == entry["n"], people[i], 0)
            entry["total"] = float(mine.sum())
            entry.pop("roam", None)
            if entry["total"] and mine.max() < fewest(self.cap[i]):
                entry["roam"] = round(self.home(state, i, int(mine.argmax()))[1])

    def ways(self, state, i):
        if i not in self.moves:
            self.moves[i] = _ways(state["planet"], self.kinds[i], self.cap[i], state["links"])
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
            took = better & (draw < np.where(met, SPREAD * years / km_cell, years / state.setting("invent_years")))
            if not took.any():
                continue
            first = not (mode == value).any()
            mode[took] = value
            if first:
                c = int(np.flatnonzero(took.ravel())[0])
                what = "crops" if value == 2 else "animals"
                state.event(
                    f"People {i + 1} {'learned' if met.flat[c] else 'began'} to {DOING[value]}",
                    f"suitable {what} and more people than gathering feeds well",
                    [cause(f"people the cell could feed by {DOING[value]}ing", could.flat[c], cap["gather"].flat[c],
                           "people", "required"),
                     cause("people there already", N.flat[c], .3 * cap["gather"].flat[c], "people", "required",
                           {"planet": "food"})], places=[str(c)])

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
    necks of land. [[from, to, longest stretch of sea km, whole way km, 1 where that sea freezes in winter]]"""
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
    pairs = []
    for dy, dx in ((0, 1), (1, 0), (1, 1), (1, -1)):
        other = _near(seed, dy, dx, g.wrap, -1)
        ok = (seed >= 0) & (other >= 0)
        a, b = seed[ok], other[ok]
        use = cell[a] != cell[b]
        pairs.append(np.stack([a[use], b[use]], 1))
    a, b = np.concatenate(pairs).T
    km = apart(a, b)
    leg = np.maximum(km - 1.5 * np.maximum(high, wide[a // w]), 0)          # shores that touch are not apart
    winter = resize(sim["T"].min(0), h, w, Image.Resampling.BILINEAR)
    ax, bx = a % w, b % w
    mx = (ax + (((bx - ax + w // 2) % w - w // 2) if g.wrap else bx - ax) // 2) % w
    iced = winter[(a // w + b // w) // 2, mx] < frozen_below(world.planet["liquid"] if world.planet else "water") - 2
    A, B = cell[a], cell[b]
    order = np.lexsort((leg, B, A))
    A, B, km, leg, iced = A[order], B[order], km[order], leg[order], iced[order]
    first = np.r_[True, (A[1:] != A[:-1]) | (B[1:] != B[:-1])] if len(A) else np.zeros(0, bool)
    graph = {}
    for i, j, k, l, c in zip(*(v[first].tolist() for v in (A, B, km, leg, iced))):
        graph.setdefault(i, {})[j] = graph.setdefault(j, {})[i] = (l, k, c)
    walk = g.walkable.ravel()
    out = []
    for start in graph:
        if not walk[start]:
            continue
        seen, queue = set(), [(0., 0., 0, start)]   # longest stretch first, so islands are used when they help
        while queue:
            worst, total, ice, at = heapq.heappop(queue)
            if at in seen:
                continue
            seen.add(at)
            if at != start and walk[at]:
                dy, dx = abs(at // g.w - start // g.w), abs(at % g.w - start % g.w)
                if not (worst == 0 and dy <= 1 and min(dx, g.w - dx) <= 1):
                    out.append([start, at, round(worst), round(total), ice])
                continue
            for nxt, (l, k, c) in graph[at].items():
                if nxt not in seen and l <= 1800 and total + k <= 4000:
                    # the way counts as iced only if every real stretch of sea on it freezes
                    frozen = int(c) if not worst else ice if not l else int(ice and c)
                    heapq.heappush(queue, (max(worst, l), total + k, frozen, nxt))
    return out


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


def _why(site, held, N, mode, worked, unit, own, far, served, sick, rival, share, fullest, density):
    why = [cause(site, 1, 0, "fact")]
    why += [cause(word, value, 0, "0 to 1") for word, value in held]
    why.append(cause(f"people in this cell, who mostly {DOING[mode]}", N, FOUND * unit, "people", "required",
                     {"planet": "food"}))
    if mode == 2:
        why.append(cause("their fields give this share of what the ground can once crowding has had them worked "
                         "harder for long", worked, 1, "0 to 1", "held back", {"planet": "food"}))
    why += [cause("spare food around it feeds, from its own land", own, 0, "people", "helped", {"planet": "food"}),
            cause("food carried in from farther off feeds", far, 0, "people", "helped", {"planet": "travel"}),
            cause("districts that send it food", served, 0, "places", "helped", {"planet": "travel"})]
    if sick:
        why.append(cause("held back: sickness from crowding takes this many", sick, 0, "people", "held back",
                         {"planet": "crowding"}))
    if rival:
        name, here, there, ring = rival
        why.append(cause(f"held back: the larger {name} draws food from the same land, this far off",
                         _km(here, there, ring), 0, "km", "held back", {"planet": "travel"}))
    if unit > 3 or unit < .33:
        why.append(cause("for their size and warmth, the food of one human feeds this many of them", unit, 0, "",
                         "helped", {"planet": "food"}))
    if share is not None:                       # a world fed by its own life: say how much grows here
        why.append(cause("food growing on this ground, against Earth's sunlit ground (1 is the same)", share, 0, "",
                         "helped", {"planet": "food"}))
    if far < .1 * max(own, 1):
        why.append(cause("held back: hard country or distance keeps other food from reaching it", 1, 0, "fact",
                         "held back", {"planet": "travel"}))
    why.append(cause("more live here than in any neighbouring cell, the fullest of which holds", fullest, 0, "people",
                     "helped", {"planet": "food"})
               if N >= fullest else
               cause("a neighbouring cell is fuller, so this place lives on its own land and market; that cell holds",
                     fullest, 0, "people", "helped", {"planet": "food"}))
    why.append(cause("people on each square km here", density, 0, "", "helped", {"planet": "food"}))
    return why


class Settlements(Module):
    name = "settlements"
    needs = ("environment", "population")
    step_years = 50
    reads = ("grid", "land", "water", "river_flow", "food", "food_why", "gathered_share", "materials", "sea_ice", "links", "people",
             "band", "farming", "worked", "shock", "shock_year", "groups")
    writes = ("settlements", "names", "markets")
    shares = writes                 # a settlement's lists are made anew, never added to in place

    def start(self, state, rng):
        state["settlements"], state["names"], state["markets"] = {}, {}, {}
        self.reach = {}             # (medium, cell) -> (cells food can come from, share of a load that arrives)
        self.joined = {}            # (medium, kind, which) -> (centres, their catchments end to end)
        self.graph = {}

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
        """The cost of carrying a load between neighbouring cells, in km of cart road: {cell: [(next, cost)]}."""
        if where not in self.graph:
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
            out = {}
            for a, b, c in zip(src.tolist(), dst.tolist(), cost.tolist()):
                out.setdefault(a, []).append((b, c))
            self.graph[where] = out
        return self.graph[where]

    def _catchment(self, state, where, c):
        """The cells whose spare food can reach cell c and the share of a load that arrives."""
        if (where, c) not in self.reach:
            graph, done, queue = self._haul(state, where), {}, [(0., c)]
            while queue:
                cost, at = heapq.heappop(queue)
                if at in done:
                    continue
                done[at] = cost
                for nxt, more in graph.get(at, ()):
                    if nxt not in done and cost + more <= FARTHEST:
                        heapq.heappush(queue, (cost + more, nxt))
            cells = np.fromiter(done, int, len(done))
            self.reach[where, c] = cells, np.exp(-np.fromiter(done.values(), float, len(done)) / REACH)
        return self.reach[where, c]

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
        holds = self._holds(state)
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
                because = _Why(why.numbers, (SHOCKS[code], int(when[i].flat[c]), 0, "year", "held back", {"planet": "climate"}))
            elif size < t["noted"]:
                because = _Why(why.numbers, ("people in the cell fell: they moved where there was more to eat, or food "
                                             "no longer fed them all", N, t["noted"], "people", "held back",
                                             {"planet": "food"}))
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
            worked = state["worked"][i].ravel()
            grown = [(word, grid.ravel()) for word, grid, _ in holds] if where == "land" else []
            for m, k in enumerate(mine):
                sid, t, _, c = live[k]
                n = ns[m]
                own, far, served = float(from_own[m]), float(from_far[m]), int(districts[m])
                fed = own + far
                lost = fed / (fed + DISEASE * unit) if fed else 0.
                here = float(N[c])
                size = min(.005 * here + fed * (1 - lost), .5 * here)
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
                    float(worked[c]), unit, own, far, served, fed * lost if lost > .05 else 0., told,
                    float(share[c]) if own_life else None, float(fullest[c]), here / (g["km_x"][j] * float(high[j])))))
        return out

    def _note(self, state, t, sid, what, rule, because):
        state.event(what, rule, because, subjects=[sid], places=[str(t["cell"])])
        t["changes"] = (t["changes"] + [{"year": state.year, "what": what, "because": because}])[-6:]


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
    cap, N = pop.cap[i], float(env["people"][i].flat[cell])
    if cap["reason"]:
        return [cap["reason"]]
    g = env["grid"]
    at = lambda k: float(np.asarray(k).flat[cell])
    out = []
    if not at(cap["home"]):
        out.append({"land": "This is open water; they live on land.", "water": "This is land; they live in the sea.",
                    "air": ""}[cap["where"]])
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
    if env["farming"][i].flat[cell] == 2 and env["worked"][i].flat[cell] < 1:
        out.append(f"Their fields are young: they give {env['worked'][i].flat[cell]:.0%} of what this ground can once "
                   "worked harder for long.")
    if not N and not out:
        links = env["links"][cap["where"]]
        lived = env["people"][i].ravel() > 0
        label = _groups_of(np.asarray(cap["gather"]).ravel() > (BAND * unit if feeds >= least else 0), links)
        if not lived.any():
            out.append("None of them are left anywhere.")
        elif label[cell] not in label[lived]:
            out.append("No way leads here through places that can feed them: the sea or bare land between is too wide. "
                       "Better boats (a wider crossing) or land between would change that.")
            out += _crossing(engine, env, label, lived, cell)
        else:
            out.append("They have not reached it yet: they move on only as places fill up.")
    return out or [f"{_about(N)} live here; the land could feed about {_about(feeds)} by gathering."]


def _crossing(engine, env, label, lived, cell):
    """The narrowest sea that would have to be crossed to get from where they live to here."""
    hops = env["grid"].get("hops", ())
    have = {int(x) for x in label[lived]}
    for leg in sorted({x[2] for x in hops}):
        joined = set(have)
        more = [(int(label[a]), int(label[b])) for a, b, km, _, _ in hops if km <= leg]
        while True:
            new = {b for a, b in more if a in joined} - joined
            if not new:
                break
            joined |= new
        if int(label[cell]) in joined:
            boats = next(m for m in engine.modules if m.name == "transport")
            far = engine.world.data["settings"].get("transport.crossing_km", boats.settings["crossing_km"])
            ice = engine.world.data["settings"].get("transport.ice_km", boats.settings["ice_km"])
            return [f"The nearest way here needs a crossing of about {leg:,.0f} km of open sea. Their boats cross "
                    f"{float(far):,.0f} km, and winter sea ice carries walkers up to {float(ice):,.0f} km where the sea freezes."]
    return []


def summary(env):
    """Totals by group and the settlements lived in, largest first. The user's names win."""
    names = env.get("names", {})
    groups = [{"id": k, "name": names.get(k, v["name"]), "species": v["species"], "people": v["total"], "note": v["note"]}
              for k, v in env["groups"].items()]
    towns = sorted((dict(t, id=k, name=names.get(k, t.get("name"))) for k, t in env.get("settlements", {}).items()
                    if t.get("people")), key=lambda t: -t["people"])
    for row in groups:
        v = env["groups"][row["id"]]
        if not row["note"] and row["people"] and not any(t["kind"] == v["kind"] for t in towns):
            most = float(np.max(env["people"][v["kind"]]))
            row["note"] = (f"No settlements: at most {_about(most)} live in one cell and a settled place needs "
                           f"{_about(FOUND * scale(v['body']))} who farm, fish richly or crowd there. More food would change that.")
            if v.get("roam"):
                row["note"] = (f"They roam: no cell feeds a band of its own, so bands range about {v['roam']:,} km, thinly "
                               "spread and always moving, with no fixed settlements. Richer life would let them settle.")
    return {"groups": groups, "settlements": towns}
