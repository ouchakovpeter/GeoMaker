"""Where the land could feed many people.

A potential, not a prediction: it reads the ground, the water and the climate of a finished world and says how much food
could be had from each place and how easily food and new crops could get about. It puts no people, towns or cultures
anywhere. Worldbuilding-grade: the weights below are judgement, not measured yields.

* Food: rain-fed farmland and irrigated land, each worth more where a grain that grows there feeds many (rice, then maize,
  then wheat; other ground still counts at half, for roots, pulses and hardier grains); pasture; fishing. Irrigating dry,
  flat ground leaves salt behind unless a large river flushes it.
* Without fresh water the rest counts for half. Much good land around a place counts for more than one good spot.
* Movement: boats on rivers, coasts, flat ground, and land of the same climate to the east and west, along which crops
  and animals can spread without having to adapt (Diamond, Guns, Germs, and Steel, 1997).

The planet changes what the same ground feeds (`planet_limits`): its gravity (how much a working person has to eat),
its air pressure, the length of its day and of its year. On Earth none of these changes anything.

A world whose own life gives food (nature.living) is judged by that food alone: it feeds only life of the same
chemistry, "feeds" says which, and Earth's crops and domestic animals play no part.

Domestic animals are optional, as a plain list of {"name", "uses", "can", "where"}: `uses` are words like "Meat",
"Milk, eggs and honey", "Pulling (ploughs and carts)", "Manure for fields and fuel", "Riding and carrying"; an entry
with "can": "no" is left out; `where` is a grid of any size over the whole map (true or 0 to 1 where the animal is
within reach), or missing for everywhere.

    out = homeland(world, sim, elev, flows, tectonics, faults, animals)
        {"w", "h", "feed", "fertile" (grids 0 to 1, row 0 north), "reason" (None, or why the map is empty),
         "changes": [(more food than Earth?, sentence)] for what differs from Earth}
    place(out, x, y)        x, y: map fractions
        {"feed", "fertile", "because": [plain sentences, strongest first], "held_back": [the same]}
"""
import math

import numpy as np
from PIL import Image

from minerals import either, ramp
from nature import living, resource_map
from rivers import resize
from routes import spread

WHY = {
    "rain": "Good soil with enough warmth and rain to farm",
    "silt": "Rivers lay down rich mud here, more of it for coming from mountains upstream",
    "plain": "A floodplain or delta, the richest ground there is",
    "ash": "Volcanic ash has made the soil rich",
    "irrigation": "A river can water this dry, warm, flat land",
    "rice": "Rice grows here, which feeds more people for its area than other grains",
    "maize": "Maize grows well here",
    "wheat": "Wheat grows well here, and keeps and travels well",
    "fish": "Fish from the sea, rivers or lakes",
    "pasture": "Grassland for grazing animals",
    "water": "Plenty of fresh water",
    "meat": "Domestic animals give meat",
    "milk": "Domestic animals give milk, eggs or honey",
    "plough": "Domestic animals can pull ploughs",
    "manure": "Domestic animals give manure for the fields",
    "carry": "Domestic animals can carry and pull goods",
    "boats": "Boats can move goods on the rivers",
    "coast": "Boats can move goods along the coast",
    "level": "Flat ground is easy to cross",
    "eastwest": "The same climate reaches far east and west, so crops and animals can spread",
    "mats": "Local mats and growths can be gathered or grown",
    "herd": "Local animals can be caught or herded",
}
HELD = {
    "frozen": "The ground is frozen much of the year",
    "cold": "The growing season is too short or too cool for most crops",
    "dry": "Too little rain to farm without irrigation",
    "salt": "Irrigation or salt lakes would leave salt in the soil",
    "leached": "Heavy warm rain washes the goodness out of the soil",
    "steep": "Steep or rocky ground",
    "swamp": "Waterlogged ground that would need draining",
    "water": "Little fresh water",
    "soil": "Poor soil",
}
USES = {"meat": ("meat",), "milk": ("milk",), "plough": ("plough", "pulling"), "manure": ("manure",), "carry": ("riding", "carrying", "pulling")}


def empty_reason(world, land):
    """Why nothing could be grown or caught anywhere, or None."""
    p = getattr(world, "planet", None)
    if p:
        if p.get("liquid") != "water" or not p.get("liquid_present", True):
            return "There is no liquid water on this world, so nothing can be farmed, herded or fished."
        alive = [c["name"] for c in p.get("creatures", [])]
        if p.get("life") == "none" or alive == ["No life"]:
            return "Nothing lives on this world, so there is nothing to farm, herd or fish."
        if p.get("life") != "carbon":
            return "Life here is not carbon-based, so it is no food for people."
        if alive == ["Microbes"]:
            return "Only microbes live on this world so far: there are no plants or animals to farm, herd or fish."
        if p.get("bare"):
            return "Nothing grows on the open ground yet, so there is nothing to farm or herd."
    if not land.any():
        return "There is no land to live on."
    return None


def planet_limits(world, sim, g):
    """(need, crops, changes): how much food a person needs (Earth 1), what part of Earth's harvest the same ground
    gives (a number or a grid), and (better, sentence) for each difference."""
    p = getattr(world, "planet", None) or {}
    given, changes = p.get("inputs", {}), []
    gravity, air, day = p.get("gravity", 1.), p.get("pressure", 1.), given.get("rotation_hours", 24.)

    # Assumption: of a hard-working person's 1.75 times resting energy (FAO/WHO/UNU 2004), the .75 spent moving goes
    # with weight.
    need = (1 + .75 * gravity) / 1.75
    if need != 1:
        changes.append((need < 1, f"At {gravity:.2f} g a working person needs {need:.2f} times as much food (assumption)."))
    # Plants still grow at a quarter of Earth's pressure and struggle near a tenth (Paul & Ferl 2006).
    thin = float(ramp(air, .1, .5))
    if thin < 1:
        changes.append((False, "Without air pressure, crops cannot grow." if air <= 0 else
                        f"At {air:.3g} times Earth's pressure crops lose water too fast and give {thin:.2f} times as much."))
    # Plants grow best when their 24 hour clock matches the day (Dodd et al. 2005). Assumption: how much is lost at
    # other lengths, after breeding. A locked planet's steady light does no such harm (assumption).
    clock = 1. if p.get("tidally_locked") else 1 - .3 * min(abs(math.log2(day / 24)) / 2, 1)
    if clock < 1:
        changes.append((False, f"A {day:g} hour day is out of step with plants' inner clock, so they give {clock:.2f} times "
                               "as much (assumption)."))
    crops = thin * clock
    # Kepler's third law. A year shorter than Earth's cuts short the season wherever part of the year is too cold.
    year = math.sqrt(given.get("distance", 1.) ** 3 / given.get("star_mass", 1.))
    if year < .999:
        months = resize(ramp(sim["T"], 3, 7).sum(0), g.h, g.w, Image.Resampling.BILINEAR)
        # Assumption: the quickest grains need 60 to 100 days to ripen.
        ripe = np.where(months < 11.5, ramp(months * 30.4 * year, 60, 100), 1.)
        crops = crops * ripe
        changes.append((False, f"A year lasts {year * 365:.0f} days, so where part of it is cold the warm season may be "
                               "too short to ripen a crop."))
    return need, crops, changes


def animal_maps(animals, h, w):
    """For every use: where an animal with it is within reach (0 to 1), and the names."""
    got = {k: (np.zeros((h, w)), []) for k in USES}
    for a in animals or ():
        if str(a.get("can", "yes")).lower() == "no":
            continue
        where = a.get("where")
        reach = np.ones((h, w)) if where is None else np.clip(resize(np.asarray(where, float), h, w, Image.Resampling.BILINEAR), 0, 1)
        uses = " ".join(a.get("uses", ())).lower()
        for key, words in USES.items():
            if any(x in uses for x in words):
                grid, names = got[key]
                np.maximum(grid, reach, out=grid)
                names.append((str(a.get("name", "an animal")), reach))
    return got


def homeland(world, sim, elev, flows, tectonics, faults, animals=(), size=400, memo=None):
    """See the top of this file. memo: the same dict as for `resource_map`, to reuse its ground."""
    gives, note = living(getattr(world, "planet", None))
    food = gives.get("lifefood")
    reason = note or (None if food and world.land.any() else empty_reason(world, world.land))
    if reason:
        H, W = world.land_hi.shape
        w = min(W, size)
        h = max(4, round(H * w / W))
        z = np.zeros((h, w))
        return {"w": w, "h": h, "feed": z, "fertile": z, "reason": reason, "changes": []}
    r = resource_map(world, sim, elev, flows, tectonics, faults, size, memo=memo, raw=True)
    g, f = r["g"], r["found"]
    h, w, land = g.h, g.w, g.land
    near = lambda a, km: spread(a, km, g.km_x, g.km_y, g.wrap)
    if food:
        return _own_food(r, food, near)
    beasts = animal_maps(animals, h, w)
    has = {k: v[0] for k, v in beasts.items()}
    wet, mean, rain, flat = r["wet"], r["mean"], r["rain"], r["flat"]
    need, crops, changes = planet_limits(world, sim, g)

    # -- food
    grains = np.stack([f["rice"], .85 * f["maize"], .7 * f["wheat"]])
    staple = np.maximum(.5, grains.max(0))
    big = ramp(np.log10(np.maximum(g.flow, 1)), 2, 3.5)
    salt = np.clip(.45 * ramp(-wet, -.35, -.1) * flat * (1 - .6 * big) + .5 * r["salted"], 0, 1) * land
    watered = f["irrigable"] * (.75 + .35 * r["silt"]) * (1 - salt) * np.maximum(staple, .75)
    rainfed = f["farmland"] * staple
    farm = either(rainfed, np.clip(watered, 0, 1))
    farm = np.clip(farm * (1 + .2 * has["plough"] + .15 * has["manure"]), 0, 1)
    graze = f["pasture"] * (.12 + .1 * has["meat"] + .13 * has["milk"])
    offshore = near(f["fish"] * ~land, 100)
    catch = .35 * np.clip(np.maximum(f["fish"] * land * 2, 2.5 * offshore), 0, 1) * ramp(mean, -12, -2)
    fresh = .5 + .5 * ramp(f["water"], 0, .4)
    local = either(farm * crops, graze * crops, catch) * fresh * land

    # -- movement
    boat = np.zeros((h, w))
    for cell, _ in g.boats:
        boat.ravel()[cell] = 1
    boat = np.clip(3 * near(boat, 80), 0, 1) * land
    coast = np.clip(3 * near(~land * 1., 100), 0, 1) * land
    if g.icebound:
        coast = coast * 0
        changes.append((False, "The whole sea is frozen, so no boats move goods along the coast."))
    if g.t.g != 1:
        changes.append((g.t.g < 1, f"At {g.t.g:.2f} g rivers carry boats differently: a boat needs a river of "
                                   f"{g.boat_flow:.0f} m3 a second or more, instead of Earth's 150."))
    belt = np.array([0 if k < 0 else k + 1 for k in range(-1, int(g.k.max()) + 1)])[g.k + 1]        # 0 = sea
    step = max(1, int(round(400 / float(np.median(g.km_x)))))
    same = sum(((g.shift(belt, 0, s * n * step, 0) == belt) & land) * 1. for n in (1, 2, 3, 4) for s in (1, -1)) / 8
    level = r["gentle"] * land
    move = np.clip(.35 * boat + .25 * coast + .2 * level + .2 * same + .2 * has["carry"], 0, 1)

    around = ramp(near(local, 200), 0, .35)
    feed = np.clip(local * (.7 + .3 * around) * (.8 + .3 * move) / need, 0, 1) * land

    # -- the reasons, each as strong as what it adds
    top = grains.argmax(0)
    grain = lambda n: np.where((top == n) & (grains.max(0) > .5), grains[n] * farm, 0)
    why = {
        "rain": rainfed, "silt": r["silt"] * farm * flat, "plain": r["plain"] * farm, "ash": r["ash"] * rainfed,
        "irrigation": watered, "rice": grain(0), "maize": grain(1), "wheat": grain(2),
        "fish": catch, "pasture": f["pasture"] * .12, "water": .2 * ramp(f["water"], .3, .9) * ramp(local, 0, .2),
        "meat": .1 * f["pasture"] * has["meat"], "milk": .13 * f["pasture"] * has["milk"],
        "plough": .2 * farm * has["plough"], "manure": .15 * farm * has["manure"], "carry": .06 * move * has["carry"],
        "boats": .1 * boat, "coast": .08 * coast, "level": .05 * level, "eastwest": .08 * ramp(same, .25, .75),
    }
    held = {
        "frozen": ramp(-mean, -1, 5), "cold": (1 - ramp(r["warmth"], 0, .8)) * ramp(wet, .1, .4),
        "dry": (1 - ramp(wet, .2, .55)) * (1 - np.clip(2 * f["irrigable"], 0, 1)), "salt": salt * ramp(f["irrigable"], .05, .3),
        "leached": ramp(rain, 900, 1800) * ramp(mean, 20, 25) * (1 - r["fertile"]), "steep": 1 - r["gentle"],
        "swamp": r["swamp"], "water": 1 - ramp(f["water"], 0, .4), "soil": 1 - ramp(r["fertile"], .2, .6),
    }
    return {"w": w, "h": h, "feed": feed, "fertile": r["fertile"], "reason": None, "land": land, "why": why, "held": held,
            "changes": changes,
            "animals": {k: v[1] for k, v in beasts.items()}}


def _own_food(r, food, near):
    """homeland() for a world fed by its own life. food: the rows of nature.living's "lifefood"."""
    g, land = r["g"], r["g"].land
    zero = np.zeros(land.shape)
    mats, fertile = r["harvest"]["lifefood"][1], r["harvest"]["lifefood"][0] * land
    herd = .1 * r["harvest"]["lifeherd"][1] if "lifeherd" in r["harvest"] else zero      # a tenth passes up a step
    local = either(mats, herd)
    feed = np.clip(either(local * land, near(local * ~land, 100)), 0, 1) * land
    kinds = sorted({f"{home['material']} life in {home['fluid'].replace('_', ' ')}" for home, _, _ in food})
    feeds = f"This food feeds only {' and '.join(kinds)}, the same chemistry as what grows it."
    return {"w": g.w, "h": g.h, "feed": feed, "fertile": fertile, "reason": None, "land": land, "feeds": feeds,
            "why": {"mats": mats * land, "herd": herd * land},
            "held": {"cold": zero}, "changes": [(True, feeds)], "animals": {}}


def place(out, x, y):
    """What makes one place good or poor, in plain words."""
    j = min(max(int(y * out["h"]), 0), out["h"] - 1)
    i = min(max(int(x % 1 * out["w"]), 0), out["w"] - 1)
    found = {"feed": round(float(out["feed"][j, i]), 3), "fertile": round(float(out["fertile"][j, i]), 3), "because": [], "held_back": []}
    if out["reason"] or not out["land"][j, i]:
        found["held_back"] = [out["reason"] or "This is sea."]
        return found
    for key, grid in sorted(out["why"].items(), key=lambda kv: -kv[1][j, i]):
        if grid[j, i] < (1e-4 if "feeds" in out else .03):          # thin food is still the reason
            break
        names = sorted({n for n, reach in out["animals"].get(key, ()) if reach[j, i] > .3})
        found["because"].append(WHY[key] + (f" ({', '.join(names)})" if names else "") + ".")
    found["held_back"] = [HELD[k] + "." for k, grid in sorted(out["held"].items(), key=lambda kv: -kv[1][j, i]) if grid[j, i] > .4]
    for better, sentence in out.get("changes", ()):
        found["because" if better else "held_back"].append(sentence)
    if not found["because"] and not found["held_back"]:
        k_held, g_held = max(out["held"].items(), key=lambda kv: kv[1][j, i])
        k_why, g_why = max(out["why"].items(), key=lambda kv: kv[1][j, i])
        if g_held[j, i] > 0:
            found["held_back"].append(HELD[k_held] + ".")
        elif g_why[j, i] > 0:
            found["because"].append(WHY[k_why] + ".")
    return found
